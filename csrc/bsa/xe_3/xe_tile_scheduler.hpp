/***************************************************************************************************
 * Copyright (c) 2024 - 2025 Codeplay Software Ltd. All rights reserved.
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/


#pragma once


#include "cutlass/cutlass.h"
#include "cutlass/fast_math.h"
#include "cutlass/kernel_hardware_info.h"
#include "cute/layout.hpp"

namespace cutlass::bsa64::kernel {
namespace detail {
struct EmptyDivmod {};

// BSA-local FastDivmod: LLVM may lower the generic 64-bit multiply/shift
// sequence to llvm.umulh.i32, which llvm-spirv does not translate. Use the
// SYCL high-multiply builtin instead, matching the CUDA __umulhi path.
struct BsaFastDivmod {
  using value_div_type = int;
  using value_mod_type = int64_t;
  int32_t divisor = 1;
  uint32_t multiplier = 0u;
  uint32_t shift_right = 0u;

  CUTLASS_HOST_DEVICE
  void fast_divmod(int& quotient, int& remainder, int dividend) const {
#if defined(__SYCL_DEVICE_ONLY__)
    quotient = (divisor != 1)
        ? int(sycl::mul_hi(uint32_t(dividend), multiplier) >> shift_right)
        : dividend;
#else
    quotient = int((divisor != 1)
        ? int(((int64_t)dividend * multiplier) >> 32) >> shift_right
        : dividend);
#endif
    remainder = dividend - quotient * divisor;
  }

  constexpr BsaFastDivmod() = default;

  // The divisor is an internal invariant: every call site derives it from a
  // grid extent or a head count and it is >= 1. There is deliberately no
  // assert() here -- it would be compiled out under NDEBUG and would not
  // guard anything at runtime (CPP.EH.1).
  CUTLASS_HOST_DEVICE
  BsaFastDivmod(int divisor_) : divisor(divisor_) {
    if (divisor != 1) {
      unsigned int p = 31 + find_log2(divisor);
      unsigned m = unsigned(
          ((1ull << p) + unsigned(divisor) - 1) / unsigned(divisor));
      multiplier = m;
      shift_right = p - 32;
    }
  }

  CUTLASS_HOST_DEVICE
  void operator()(int& quotient, int& remainder, int dividend) const {
    fast_divmod(quotient, remainder, dividend);
  }

  CUTLASS_HOST_DEVICE
  int div(int dividend) const {
    int quotient, remainder;
    fast_divmod(quotient, remainder, dividend);
    return quotient;
  }

  CUTLASS_HOST_DEVICE
  int divide(int dividend) const { return div(dividend); }

  CUTLASS_HOST_DEVICE
  int rem(int dividend) const {
    int quotient, remainder;
    fast_divmod(quotient, remainder, dividend);
    return remainder;
  }

  CUTLASS_HOST_DEVICE
  int remainder(int dividend) const { return rem(dividend); }

  CUTLASS_HOST_DEVICE
  int divmod(int& remainder, int dividend) const {
    int quotient;
    fast_divmod(quotient, remainder, dividend);
    return quotient;
  }

  CUTLASS_HOST_DEVICE
  operator int() const { return divisor; }
};
}

#ifndef BSA_SATURATION_CORES
#define BSA_SATURATION_CORES 0   // 0 => use the caller-provided fallback
#endif

template <int DefaultCores = BSA_SATURATION_CORES>
inline int bsa_split_saturation_cores(int fallback_cores) {
  // //TODO: remove this after we tuned the saturation cores
  // static const int env_cores = [] {
  //   const char* env = std::getenv("BSA_SATURATION_CORES");
  //   if (env == nullptr) { return -1; }
  //   int v = std::atoi(env);
  //   return v > 0 ? v : -1;
  // }();
  // if (env_cores > 0) { return env_cores; }
  if constexpr (DefaultCores > 0) { return DefaultCores; }
  return fallback_cores;
}

inline int bsa_dynamic_num_partitions(
    int saturation_cores, int num_batch_heads, int local_k_blocks,
    int max_num_partitions) {
  if (num_batch_heads <= 0 || local_k_blocks <= 0) {
    return 1;
  }

  int target_partitions = cute::max(1, saturation_cores / num_batch_heads);
  target_partitions = cute::min(target_partitions, max_num_partitions);
  target_partitions = cute::min(target_partitions, local_k_blocks);

  int blocks_per_partition = cute::ceil_div(local_k_blocks, target_partitions);
  return cute::ceil_div(local_k_blocks, blocks_per_partition);
}

// Split-K saturation core count ladder
inline int estimate_saturation_cores(int base_units, int kv_blocks) {
  int total = cute::max(1, base_units) * cute::max(1, kv_blocks);
  if      (total < 16)  { return 8;  }
  else if (total < 60)  { return 16; }
  else if (total < 150) { return 22; }
  else if (total < 400) { return 26; }
  else                  { return 32; }
}

// TODO: Need to refine new saturation core estimation strategy for split-K, currently using a simple heuristic based on total.
inline int estimate_saturation_cores_for_shape(
    int batch, int num_heads_kv, int seq_len_qo, int seq_len_kv,
    int seq_len_kv_cache, int kv_tile_size) {
  int base_units = batch * num_heads_kv;
  // For small kv length, we will split workgroup across q rows
  if (seq_len_qo <= 8 && seq_len_kv == seq_len_qo &&
      seq_len_kv_cache > 0 && seq_len_kv_cache <= 1024) {
    return base_units;
  }
  int kv_blocks = cute::ceil_div(seq_len_kv_cache + seq_len_kv, kv_tile_size);
  return estimate_saturation_cores(base_units, kv_blocks);
}

// Minimum packed-Q rows (head_group_q * seq_len_qo) for KV prefetch to pay off on
// the GQA-fusion path: on CRI, prefetch loses below 24 rows and wins from 24 up.
inline constexpr int kBsaGqaKVPrefetchMinRows = 24;

// TODO:
// There is only one heuristic for prefetch switch in previous implementation, 
// but the existing heuristic mainly tuned over hdim128 cases, which can't be 
// benefited by hdim64 decode cases. So we add another different heuristic for 
// hdim64 decode cases, we will do more experiments and unify the heuristic for 
//prefetch switch in the future.
template <class TileShapeQK = void, class... KVBlocks>
CUTLASS_HOST_DEVICE constexpr bool bsa_gqa_disable_kv_prefetch(KVBlocks... kv_blocks) {
  constexpr bool use_runtime_kv_blocks = cute::is_void_v<TileShapeQK>;
  static_assert(use_runtime_kv_blocks ? sizeof...(KVBlocks) == 1 : sizeof...(KVBlocks) == 0,
      "Pass either one kv_blocks argument or one TileShapeQK template argument");

  if constexpr (use_runtime_kv_blocks) {
    // Three KV blocks amortize prefetch overhead on the measured hdim64 path.
    return ((int(kv_blocks) < 3) && ...);
  } else {
    // BLK_Q is the compile-time proxy for the packed-Q row count.
    return int(cute::get<0>(TileShapeQK{})) < kBsaGqaKVPrefetchMinRows;
  }
}

template <bool OneBatch = false, bool NoGQA = false, bool CausalMask = false,
          bool GqaFusion = false, bool DisablePrefetchV = false,
          bool DisableKVPrefetch = true,
          bool InterleaveCausalQTiles = DisablePrefetchV>
struct XeFHMAIndividualTileScheduler {
  static constexpr bool kGqaFusion = GqaFusion;
  static constexpr bool kDisablePrefetchV = DisablePrefetchV;
  static constexpr bool kDisableKVPrefetch = DisableKVPrefetch;
  static constexpr bool kInterleaveCausalQTiles = InterleaveCausalQTiles;
  using NumHeadsDivmod   = cute::conditional_t<OneBatch, detail::EmptyDivmod, detail::BsaFastDivmod>;
  using HeadGroupDivmod  = cute::conditional_t<NoGQA || GqaFusion, detail::EmptyDivmod, detail::BsaFastDivmod>;

  struct Params {
    dim3 grid;
    NumHeadsDivmod  divmod_num_heads;
    HeadGroupDivmod divmod_head_group_q;
    int gqa_group_size;
  };

  bool valid_ = true;
  Params params;

  CUTLASS_DEVICE
  XeFHMAIndividualTileScheduler(Params const& params) : params(params) {}

  template <class ProblemShape, class TileShape>
  static Params to_underlying_arguments(
      ProblemShape const& shape, KernelHardwareInfo hw_info,
      TileShape const& tile_shape)
  {
    using namespace cute;

    int heads_in_grid = GqaFusion ? shape.num_heads_kv : shape.num_heads_q;
    int gqa_group_size = shape.num_heads_q / shape.num_heads_kv;
    int q_rows_in_grid = int(shape.seq_len_qo);
    if constexpr (GqaFusion) {
      q_rows_in_grid *= gqa_group_size;
    }

    dim3 grid;
    if constexpr (CausalMask) {
      // Causal: grid layout (V, batch*heads, Q) groups all heads for the same
      // Q tile adjacent, enabling wave-level load balancing under causal mask.
      grid = dim3(size(ceil_div(shape.head_size_vo, get<1>(tile_shape))),   // V
            size(shape.batch * heads_in_grid),                         // (h,b)
                  size(ceil_div(q_rows_in_grid,     get<0>(tile_shape))));  // Q
    } else {
      // Non-causal: original grid layout (V, Q, batch*heads).
      grid = dim3(size(ceil_div(shape.head_size_vo, get<1>(tile_shape))),   // V
                  size(ceil_div(q_rows_in_grid,     get<0>(tile_shape))),   // Q
            size(shape.batch * heads_in_grid));                        // (h,b)
    }
    Params p{};
    p.grid = grid;
    p.gqa_group_size = gqa_group_size;
    if constexpr (!OneBatch) {
      p.divmod_num_heads = detail::BsaFastDivmod(heads_in_grid);
    }
    if constexpr (!NoGQA && !GqaFusion) {
      p.divmod_head_group_q =
          detail::BsaFastDivmod(shape.num_heads_q / shape.num_heads_kv);
    }
    return p;
  }

  template <int Num_SGs>
  static dim3 get_grid_shape(Params const& params) {
    return params.grid;
  }

  CUTLASS_DEVICE
  bool is_valid() {
    return valid_;
  }

  CUTLASS_DEVICE
  auto get_block_coord() {
    using namespace cute;
    int head;
    int idx_b;
    if constexpr (CausalMask) {
      // Causal grid layout: (V, batch*heads, Q).
      if constexpr (OneBatch) {
        // Single batch: grid.y == num_heads_q. No divmod needed.
        head  = BlockIdxY();
        idx_b = 0;
      } else {
        idx_b = BlockIdxY();
        params.divmod_num_heads(idx_b, head, idx_b);
      }

      if constexpr (InterleaveCausalQTiles) {
        // Interleave heavy and light Q tiles.
        int const q_idx = int(BlockIdxZ());
        int const num_q_tiles = params.grid.z;
        int q_tile = 0;
        if ((q_idx & 1) == 0) {
          q_tile = num_q_tiles - 1 - (q_idx >> 1);
        } else {
          q_tile = (q_idx >> 1);
        }
        return make_coord(q_tile, int(BlockIdxX()), head, idx_b);
      } else {
        // Restore the previous causal dispatch
        int q_tile = params.grid.z - 1 - BlockIdxZ();
        return make_coord(q_tile, BlockIdxX(), head, idx_b);
      }
    } else {
      // Non-causal grid layout: (V, Q, batch*heads).
      if constexpr (OneBatch) {
        // Single batch: grid.z == num_heads_q. No divmod needed.
        head  = BlockIdxZ();
        idx_b = 0;
      } else {
        idx_b = BlockIdxZ();
        params.divmod_num_heads(idx_b, head, idx_b);
      }
      int q_tile = BlockIdxY();
      return make_coord(q_tile, BlockIdxX(), head, idx_b);
    }
  }

  CUTLASS_DEVICE
  int divide_head_group(int head_q) const {
    if constexpr (NoGQA || GqaFusion) {
      return head_q;
    } else {
      return params.divmod_head_group_q.div(head_q);
    }
  }

  CUTLASS_DEVICE
  int get_gqa_group_size() const { return params.gqa_group_size; }

  CUTLASS_DEVICE
  XeFHMAIndividualTileScheduler& operator++() {
    valid_ = false;
    return *this;
  }
};

struct XeFHMAHeadMajorTileScheduler
    : XeFHMAIndividualTileScheduler<> {
  using Base = XeFHMAIndividualTileScheduler<>;

  struct Params {
    Base::Params logical;
    detail::BsaFastDivmod divmod_qv;
    detail::BsaFastDivmod divmod_v;
  };

  Params flat_params;

  CUTLASS_DEVICE
  XeFHMAHeadMajorTileScheduler(Params const& params)
      : Base(params.logical), flat_params(params) {}

  template <class ProblemShape, class TileShape>
  static Params to_underlying_arguments(
      ProblemShape const& shape, KernelHardwareInfo hw_info,
      TileShape const& tile_shape) {
    auto logical = Base::to_underlying_arguments(shape, hw_info, tile_shape);
    return {
        logical,
        detail::BsaFastDivmod(logical.grid.x * logical.grid.y),
        detail::BsaFastDivmod(logical.grid.x),
    };
  }

  template <int Num_SGs>
  static dim3 get_grid_shape(Params const& params) {
    auto const grid = params.logical.grid;
    return dim3(grid.x * grid.y * grid.z, 1, 1);
  }

  CUTLASS_DEVICE
  auto get_block_coord() {
    using namespace cute;
    int batch_head;
    int qv;
    int q;
    int v;
    int batch;
    int head;
    flat_params.divmod_qv(batch_head, qv, int(BlockIdxX()));
    flat_params.divmod_v(q, v, qv);
    Base::params.divmod_num_heads(batch, head, batch_head);
    return make_coord(q, v, head, batch);
  }
};

// Same flat head-major walk as XeFHMAHeadMajorTileScheduler, but keeps the
// K/V tile prefetch pipeline enabled (the base scheduler disables it).
struct XeFHMAHeadMajorTileSchedulerKVPrefetch
    : XeFHMAHeadMajorTileScheduler {
  static constexpr bool kDisableKVPrefetch = false;
};

// K tiles only: the V prefetch is skipped.
struct XeFHMAHeadMajorTileSchedulerKPrefetch
    : XeFHMAHeadMajorTileScheduler {
  static constexpr bool kDisableKVPrefetch = false;
  static constexpr bool kDisablePrefetchV = true;
};

struct XeFHMAIndividualPersistentTileScheduler {

  struct Params {
    dim3 grid;
    detail::BsaFastDivmod divmod_num_partitions;
    int num_partitions;
  };

  bool valid_ = true;
  Params params;

  CUTLASS_DEVICE
  XeFHMAIndividualPersistentTileScheduler(Params const& params) : params(params) {}

  template <class ProblemShape, class TileShape>
  static Params to_underlying_arguments(
      ProblemShape const& shape, KernelHardwareInfo hw_info,
      TileShape const& tile_shape, int saturation_cores_hint,
      int local_k_blocks, int max_num_partitions)
  {
    using namespace cute;

    int head_group_q = shape.num_heads_q / shape.num_heads_kv;
    int packed_q_rows = int(shape.seq_len_qo) * head_group_q;
    int num_batch_heads = shape.batch * shape.num_heads_kv;
    int saturation_cores = bsa_split_saturation_cores(
      saturation_cores_hint > 0 ? saturation_cores_hint : hw_info.sm_count);
    int num_partitions = bsa_dynamic_num_partitions(
        saturation_cores, num_batch_heads, local_k_blocks, max_num_partitions);
    dim3 grid(size(ceil_div(shape.head_size_vo, get<1>(tile_shape))),     // V
              size(ceil_div(packed_q_rows,      get<0>(tile_shape))),     // packed Q
              size(num_batch_heads * num_partitions));                    // (batch_head, partition)

    return Params{grid, {num_partitions}, num_partitions};
  }

  template <int Num_SGs>
  static dim3 get_grid_shape(Params const& params) {
    return params.grid;
  }

  CUTLASS_DEVICE
  bool is_valid() {
    return valid_;
  }

  CUTLASS_DEVICE
  auto get_block_coord() {
    using namespace cute;
    int linear_idx = BlockIdxZ();
    int batch_head_id;
    int partition_id;
    params.divmod_num_partitions(batch_head_id, partition_id, linear_idx);
    return make_coord(BlockIdxY(), BlockIdxX(), batch_head_id, partition_id);
  }

  CUTLASS_DEVICE
  XeFHMAIndividualPersistentTileScheduler& operator++() {
    valid_ = false;
    return *this;
  }
};

}  // namespace cutlass::bsa64::kernel
