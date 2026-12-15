/***************************************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation, All rights reserved.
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

#include <array>
#include <cstddef>

#include "cutlass/cutlass.h"
#include "cutlass/fast_math.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/gemm.h"
#include "cutlass/kernel_hardware_info.hpp"

#include "sparge/mha/sparge_mha_mainloop.hpp"
#include "mha/xe_3/collective/mha_fwd_epilogue.hpp"
#include "cute/util/type_traits.hpp"
#include "cute/util/xe_split_barrier.hpp"
#include "sparge/mha/sparge_mha_varlen.hpp"
#include "mha/xe_3/kernel/mha_fwd_tile_scheduler.hpp"

#include "sparge/mha/sparge_mha_port.hpp"

// Leading "::" on SPARGE_MHA_NAMESPACE below: the inline namespace 'deepklox' would otherwise shadow the global 'deepklox'.
namespace SPARGE_MHA_NAMESPACE::kernel {
inline namespace deepklox {

using namespace cute;

///////////////////////////////////////////////////////////////////////////////
template <bool IsVarLen_ = false>
struct FMHAProblemShape {
  using SeqLenType = cute::conditional_t<IsVarLen_, ::SPARGE_MHA_NAMESPACE::collective::VariableLength, int>;
  int batch;
  int num_heads_q, num_heads_kv;
  SeqLenType seq_len_qo, seq_len_kv, seq_len_kv_cache;
  int head_size_qk, head_size_vo;
};

static constexpr int kBlockScaleRowAlign = 64;

CUTLASS_HOST_DEVICE
int fmha_scaleq_rows(bool packs_gqa_q, int seq_len_qo, int head_group_q) {
  return packs_gqa_q ? cutlass::round_up(head_group_q * seq_len_qo, kBlockScaleRowAlign)
                     : seq_len_qo;
}

CUTLASS_HOST_DEVICE
int fmha_scale_kv_rows(int kv_rows) {
  return cutlass::round_up(kv_rows, kBlockScaleRowAlign);
}

template <class TensorScaleQ, class TensorScaleK, class TensorScaleV>
struct FMHABlockScaleTensors {
  TensorScaleQ Q;
  TensorScaleK K;
  TensorScaleV V;

  CUTLASS_DEVICE static FMHABlockScaleTensors make_null() {
    auto null_ptr = make_gmem_ptr(static_cast<typename TensorScaleQ::element_type*>(nullptr));
    auto null_shape = make_shape(0, 0, 0, 0);
    auto null_k = make_tensor(null_ptr, make_layout(null_shape, decltype(stride(TensorScaleK{})){}));
    auto null_v = make_tensor(null_ptr, make_layout(null_shape, decltype(stride(TensorScaleV{})){}));
    return {make_tensor(null_ptr, make_layout(null_shape, decltype(stride(TensorScaleQ{})){})),
            null_k, null_v};
  }
};

template <bool PackedStrides = false, class KernelParams>
CUTLASS_DEVICE auto
make_blockscale_tensors(KernelParams const& p, int rows_q, int heads_q,
                        int kv_rows, int batch_dim,
                        int offset_q = 0, int offset_k = 0, int offset_v = 0)
{
  using ElementScale = cute::remove_const_t<cute::remove_pointer_t<decltype(p.scaleQ)>>;
  using StrideScaleQ = cute::remove_cvref_t<decltype(p.dScaleQ)>;
  using StrideScaleK = cute::remove_cvref_t<decltype(p.dScaleK)>;
  using StrideScaleV = cute::remove_cvref_t<decltype(p.dScaleV)>;

  auto const& s = p.shape;
  int groups_qk = cute::ceil_div(s.head_size_qk, p.group_size);
  int groups_v  = cute::ceil_div(kv_rows, p.group_size);

  auto shape_Q = make_shape(rows_q, groups_qk, heads_q, batch_dim);
  auto shape_K = make_shape(kv_rows, groups_qk, s.num_heads_kv, batch_dim);
  auto shape_V = make_shape(s.head_size_vo, groups_v, s.num_heads_kv, batch_dim);

  StrideScaleQ stride_Q = p.dScaleQ;
  StrideScaleK stride_K = p.dScaleK;
  StrideScaleV stride_V = p.dScaleV;
  if constexpr (PackedStrides) {
    stride_Q = cutlass::make_cute_packed_stride(StrideScaleQ{}, shape_Q);
    stride_K = cutlass::make_cute_packed_stride(StrideScaleK{}, shape_K);
    stride_V = cutlass::make_cute_packed_stride(StrideScaleV{}, shape_V);
  }

  Tensor ScaleQ = make_tensor(make_gmem_ptr(const_cast<ElementScale*>(p.scaleQ + offset_q)),
                              make_layout(shape_Q, stride_Q));
  Tensor ScaleK = make_tensor(make_gmem_ptr(const_cast<ElementScale*>(p.scaleK + offset_k)),
                              make_layout(shape_K, stride_K));
  Tensor ScaleV = make_tensor(make_gmem_ptr(const_cast<ElementScale*>(p.scaleV + offset_v)),
                              make_layout(shape_V, stride_V));

  return FMHABlockScaleTensors<decltype(ScaleQ), decltype(ScaleK), decltype(ScaleV)>{
      ScaleQ, ScaleK, ScaleV};
}

///////////////////////////////////////////////////////////////////////////////

CUTLASS_HOST_DEVICE
int paged_kv_rows(int seq_len_kv, int page_size) {
  return cute::ceil_div(seq_len_kv, page_size) * page_size;
}

// Rows the paged K/V load surface must span. A global page pool is addressed by
// pool-wide page ids, so it needs the whole pool rather than one sequence's rows.
template <class MainloopParams>
CUTLASS_HOST_DEVICE
int paged_kv_surface_rows(MainloopParams const& mainloop, int kv_rows) {
  return mainloop.page_pool_rows > 0 ? mainloop.page_pool_rows : kv_rows;
}

// Same result as T(_,_,i2,i3), but the head/batch offset is accumulated in 64 bits. The packed
// strides are 32-bit, so i3 * stride<3> wraps once a K/V/O tensor exceeds 2^31 elements.
template <class Tensor>
CUTLASS_HOST_DEVICE
auto slice_2d_wide(Tensor const &T, int i2, int i3) {
  using namespace cute;
  auto [sliced_layout, unused_offset] = slice_and_offset(make_coord(_, _, 0, 0), T.layout());
  int64_t const offset = static_cast<int64_t>(i2) * static_cast<int64_t>(stride<2>(T.layout()))
                       + static_cast<int64_t>(i3) * static_cast<int64_t>(stride<3>(T.layout()));
  return make_tensor(T.data() + offset, sliced_layout);
}

// cute::make_subbyte_aware_ptr with a 64-bit offset: a varlen sequence offset is
// cu_seqlens[b] * stride_seq, which overflows 32 bits on a large packed batch.
template <class Element>
CUTLASS_HOST_DEVICE
auto subbyte_aware_ptr64(Element const* base, int64_t offset) {
  if constexpr (cute::sizeof_bits_v<Element> < 8) {
    return cute::recast_ptr<Element>(const_cast<Element*>(base)) + offset;
  } else {
    return const_cast<Element*>(base) + offset;
  }
}

template <class ProblemShape_, class CollectiveMainloop_, class CollectiveEpilogue_, class TileScheduler_,
          bool SoftmaxLSE_ = false>
class XeFMHAFwdKernel {

public:
  //
  // Type Aliases
  //
  using ProblemShape = ProblemShape_;
  static constexpr bool SoftmaxLSE = SoftmaxLSE_;
  using VariableLength = ::SPARGE_MHA_NAMESPACE::collective::VariableLength;
  static constexpr bool is_var_len = ::SPARGE_MHA_NAMESPACE::collective::is_variable_length_v<typename ProblemShape::SeqLenType>;
  // Mainloop derived types
  using CollectiveMainloop = CollectiveMainloop_;
  using MainloopArguments = typename CollectiveMainloop::Arguments;
  using MainloopParams = typename CollectiveMainloop::Params;

  using TiledMMAQK = typename CollectiveMainloop::TiledMMAQK;
  using TiledMMAPV = typename CollectiveMainloop::TiledMMAPV;
  using TileShapeQK = typename CollectiveMainloop::TileShapeQK;
  using TileShapePV = typename CollectiveMainloop::TileShapePV;
  using SubgroupLayoutQK = typename CollectiveMainloop::SubgroupLayoutQK;
  using ElementQ = typename CollectiveMainloop::TensorQ::element_type;
  using ElementK = typename CollectiveMainloop::TensorK::element_type;
  using ElementV = typename CollectiveMainloop::TensorV::element_type;
  using ElementScale = typename CollectiveMainloop::TensorScaleQ::element_type;
  using StrideScaleQ = decltype(stride(typename CollectiveMainloop::TensorScaleQ{}));
  using StrideScaleK = decltype(stride(typename CollectiveMainloop::TensorScaleK{}));
  using StrideScaleV = decltype(stride(typename CollectiveMainloop::TensorScaleV{}));
  using StrideQ = decltype(stride(typename CollectiveMainloop::TensorQ{}));
  using StrideK = decltype(stride(typename CollectiveMainloop::TensorK{}));
  using StrideV = decltype(stride(typename CollectiveMainloop::TensorV{}));
  static constexpr bool BlockScale = CollectiveMainloop::BlockScale;
  using ScaleTensors = FMHABlockScaleTensors<typename CollectiveMainloop::TensorScaleQ,
                                             typename CollectiveMainloop::TensorScaleK,
                                             typename CollectiveMainloop::TensorScaleV>;

  using SGPerWG = typename CollectiveMainloop::SGPerWG;

  using FragA = typename CollectiveMainloop::FragA;
  using FragARow = typename CollectiveMainloop::FragARow;
  using FragSPartialRow = typename CollectiveMainloop::FragSPartialRow;

  // Tile scheduler derived types
  using TileScheduler = TileScheduler_;
  using TileSchedulerParams = typename TileScheduler::Params;

  static constexpr bool kPacksGqaQ = TileScheduler::kGqaFusion;

  static_assert(!(BlockScale && kPacksGqaQ && is_var_len),
                "BlockScale with GQA-fused Q rows does not support variable-length sequences");

  // Block-sparse route metadata is per (b, h_q, q_block), which the GQA-fused
  // scheduler never enumerates.
  static_assert(!(CollectiveMainloop::SparseKV && kPacksGqaQ),
                "block-sparse K does not support GQA fusion");

  // Epilogue derived types
  using CollectiveEpilogue = CollectiveEpilogue_;
  using EpilogueArguments = typename CollectiveEpilogue::Arguments;
  using EpilogueParams = typename CollectiveEpilogue::Params;

  using TileShapeO = typename CollectiveEpilogue::TileShapeO;
  using ElementO = typename CollectiveEpilogue::TensorO::element_type;
  using StrideO = decltype(stride(typename CollectiveEpilogue::TensorO{}));
  static constexpr bool kReducePhaseSeparate = false;

  using ElementLSE = void;

  // Kernel level shared memory storage
  using MainloopSharedStorage = typename CollectiveMainloop::SharedStorage;
  using EpilogueSharedStorage = typename CollectiveEpilogue::SharedStorage;
  union SharedStorage {
    MainloopSharedStorage mainloop;
    EpilogueSharedStorage epilogue;
  };

  static constexpr int SharedStorageSize = is_empty_v<SharedStorage> ? size_t(0)
                                                                     : sizeof(SharedStorage);

  // Device side arguments
  struct KernelArguments {
    ProblemShape shape;
    const ElementQ *Q;
    StrideQ dQ;
    const ElementK *K;
    StrideK dK;
    const ElementV *V;
    StrideV dV;
    ElementO *O;
    StrideO dO;
    // Arguments order affects kernel-entry payload layout and instruction
    // pipeline, keep hot arguments at the front to improve performance.
    float scale_k = 1.f;
    float scale_v = 1.f;
    float scale_q = 1.f;
    const ElementScale *scaleQ = nullptr;
    StrideScaleQ dScaleQ{};
    const ElementScale *scaleK = nullptr;
    StrideScaleK dScaleK{};
    const ElementScale *scaleV = nullptr;
    StrideScaleV dScaleV{};
    int group_size = 32;
    // Optional softmax LSE sink, [total_q, lse_stride] float32. Null unless
    // the block-sparse fork asks for it.
    float *softmax_lse = nullptr;
    int lse_stride = 0;
  };
  using KernelParams = KernelArguments;

  struct Arguments {
    KernelArguments kernel{};
    MainloopArguments mainloop{};
    EpilogueArguments epilogue{};
    cutlass::KernelHardwareInfo hw_info{};
  };

  // Kernel entry point API
  struct Params {
    KernelParams kernel;
    MainloopParams mainloop;
    EpilogueParams epilogue;
    TileSchedulerParams scheduler;
  };

  //
  // Methods
  //

  static Params to_underlying_arguments(Arguments const &args, void *workspace) {
    return {args.kernel,
            CollectiveMainloop::to_underlying_arguments(args.mainloop, workspace),
            CollectiveEpilogue::to_underlying_arguments(args.epilogue, workspace),
            TileScheduler::to_underlying_arguments(args.kernel.shape, args.hw_info, TileShapeO{})};
  }

  static bool can_implement(Arguments const &args) {
    int const seq_len_kv = int(args.kernel.shape.seq_len_kv);
    int const seq_len_kv_cache = int(args.kernel.shape.seq_len_kv_cache);
    return seq_len_kv >= 0
        && seq_len_kv_cache >= 0
        && seq_len_kv + seq_len_kv_cache > 0
        && CollectiveMainloop::can_implement(args.mainloop)
        && CollectiveEpilogue::can_implement(args.epilogue);
  }

  static int get_workspace_size(Arguments const &args) { return 0; }

  static cutlass::Status initialize_workspace(Arguments const &args, void *workspace = nullptr,
                                              cutlass::cudaStream_t stream = nullptr, cutlass::CudaHostAdapter *cuda_adapter = nullptr) {
    return cutlass::Status::kSuccess;
  }

  static dim3 get_grid_shape(Params const &params) {
    return TileScheduler::template get_grid_shape<SGPerWG::value>(params.scheduler);
  }

  static dim3 get_block_shape() { return dim3(SGPerWG::value * intel::sg_size, 1, 1); }

  CUTLASS_DEVICE
  Shape<int, int, int> get_sequence_length_shape(ProblemShape const& problem_shape, int const& batch) {
    if constexpr (is_var_len) {
      // A block-sparse call has no KV cache, and the mainloop's dense shape
      // helper would dereference the (deliberately null) cache cu_seqlens.
      // Apply the variable-length lookup to the Q and KV lengths only.
      if constexpr (CollectiveMainloop::SparseKV) {
        auto sequence_lengths = ::SPARGE_MHA_NAMESPACE::collective::apply_variable_length(
            Shape<VariableLength, VariableLength>{problem_shape.seq_len_qo,
                                                  problem_shape.seq_len_kv}, batch);
        return Shape<int, int, int>{get<0>(sequence_lengths),
                                    get<1>(sequence_lengths), 0};
      }
      auto sequence_lengths = ::SPARGE_MHA_NAMESPACE::collective::apply_variable_length(
          Shape<VariableLength, VariableLength, VariableLength>{
              problem_shape.seq_len_qo, problem_shape.seq_len_kv, problem_shape.seq_len_kv_cache}, batch);
          return Shape<int, int, int>{get<0>(sequence_lengths), get<1>(sequence_lengths), get<2>(sequence_lengths)};
    } else {
      return Shape<int, int, int>{problem_shape.seq_len_qo, problem_shape.seq_len_kv, problem_shape.seq_len_kv_cache};
    }
  }

  CUTLASS_DEVICE
  void operator()(Params const &params, char *smem_buf)
  {
    using namespace sycl::ext::oneapi::this_work_item;

    SharedStorage& shared_storage = *reinterpret_cast<SharedStorage *>(smem_buf);

    auto &p = params.kernel;
    ProblemShape const& s = p.shape;
    int head_group_q = s.num_heads_q / s.num_heads_kv;

    int thr_id = int(ThreadIdxX());

    TileScheduler tile_scheduler{params.scheduler};

    CUTLASS_PRAGMA_NO_UNROLL
    for (; tile_scheduler.is_valid(); ++tile_scheduler) {
      auto [blk_q, blk_v, head_q, idx_b] = tile_scheduler.get_block_coord(); // (Q,V,h,b)
      auto blk_qv = make_coord(blk_q, blk_v);
      int head = tile_scheduler.divide_head_group(head_q);

      auto sequence_length_shape = get_sequence_length_shape(s, idx_b);
      auto [seq_len_qo, seq_len_kv, seq_len_kv_cache] = sequence_length_shape;
      int q_rows = seq_len_qo;
      if constexpr (TileScheduler::kGqaFusion) {
        q_rows *= head_group_q;
      }
      if (blk_q * get<0>(TileShapeQK{}) >= q_rows) continue;

      int discard_seq_coord = 0;
      int full_tile_offset = 0;
      int seq_len_new = seq_len_kv;
      int seq_len_new_wg = seq_len_kv;

#if INTEL_TARGET_XE35
      constexpr bool kIndependentSubgroups =
          is_empty_v<MainloopSharedStorage> && is_empty_v<EpilogueSharedStorage>
          && !TileScheduler::kGqaFusion;
#else
      constexpr bool kIndependentSubgroups = false;
#endif
      int q_offset_sg = 0;
      if constexpr ((CollectiveMainloop::CausalMask && !TileScheduler::kGqaFusion)
                    || kIndependentSubgroups) {
        auto cS = make_identity_tensor(take<0,2>(TiledMMAQK{}.tile_mnk()));
        auto tScS = TiledMMAQK{}.get_slice(thr_id).partition_C(cS);
        auto q_offset_wi = get<0>(tScS(0));
        q_offset_sg = group_broadcast(sycl::ext::oneapi::this_work_item::get_sub_group(), q_offset_wi, 0);
      }
      bool compute_sg_active = true;
#if INTEL_TARGET_XE35
      if constexpr (kIndependentSubgroups) {
        compute_sg_active = blk_q * get<0>(TileShapeQK{}) + q_offset_sg < seq_len_qo;
      }
#endif

      if constexpr (CollectiveMainloop::CausalMask && !TileScheduler::kGqaFusion) {
        if (seq_len_kv > 0) {
          int q_sg_tile = get<0>(shape_div(TileShapeQK{}, shape(SubgroupLayoutQK{})));
          int offset = cute::min(seq_len_qo, seq_len_kv);
          discard_seq_coord = seq_len_qo - offset;
          full_tile_offset = seq_len_kv - offset;
          int seq_coord = cute::min(seq_len_qo, (blk_q * get<0>(TileShapeQK{}) + q_offset_sg));
          if constexpr (!CollectiveMainloop::SparseKV) {
            // Skip only when the whole subgroup Q-tile lies below the causal
            // cutoff. Comparing the subgroup's first row alone would drop a
            // subgroup that straddles discard_seq_coord, zeroing its valid rows.
            if (seq_coord + q_sg_tile <= discard_seq_coord) continue;
          }
          // A block-sparse subgroup is never skipped, even with no visible key:
          // its route row still gives the K loop one tile, the per-element causal
          // mask makes every score -inf, tA_sum stays 0, and the epilogue stores
          // zero O with a -inf LSE. Skipping instead would leave that row of the
          // torch.empty() buffers uninitialized, which is exactly what Sq > Sk
          // produces for its leading Sq - Sk query rows. seq_len_new is unused on
          // the sparse path (the K loop walks the route row), so it keeps the
          // dense extent.
          seq_len_new = cute::min(seq_len_kv,
              full_tile_offset + cute::min(seq_len_kv, seq_coord - discard_seq_coord) + q_sg_tile);

          int q_offset_sg_max = get<0>(TileShapeQK{}) - q_sg_tile;
          int seq_coord_wg = cute::min(seq_len_qo, (blk_q * get<0>(TileShapeQK{}) + q_offset_sg_max));
          seq_len_new_wg = cute::min(seq_len_kv,
              full_tile_offset + cute::min(seq_len_kv, seq_coord_wg - discard_seq_coord) + q_sg_tile);
        }
      }
      const int seq_len = seq_len_new + seq_len_kv_cache;
      int k_blocks = cute::ceil_div(seq_len, get<1>(TileShapeQK{}));
      int k_blocks_prefetch = cute::ceil_div(seq_len_new_wg + seq_len_kv_cache, get<1>(TileShapeQK{}));

      // Block-sparse: the K loop walks the route list of this (b, h_q, q_block)
      // row, so it starts at logical tile 0 and ends at the route length. The
      // causal/remainder masks still need the dense K extent, so the value the
      // mainloop receives as its mask bound stays the logical one.
      // The route row is bound to the mainloop object, which is constructed
      // further down, so only the dense tile count is computed here.
      int seq_len_masked = seq_len;
      int dense_k_tiles = 0;
      if constexpr (CollectiveMainloop::SparseKV) {
        dense_k_tiles = cute::ceil_div(seq_len_kv_cache + seq_len_kv,
                                      int(get<1>(TileShapeQK{})));
        seq_len_masked = seq_len_kv_cache + seq_len_kv;
      }
      int kv_rows;
      if constexpr (is_var_len) {
        // Packed varlen K/V: the surface spans exactly this sequence's rows.
        // This kernel is only instantiated for packed varlen, so the paged
        // helper's ceil_div by the (zero) page size never applies.
        kv_rows = seq_len_kv_cache + seq_len_kv;
      } else {
        kv_rows = paged_kv_rows(seq_len_kv_cache + seq_len_kv, params.mainloop.page_size);
      }
      int64_t offset_q = 0, offset_k = 0, offset_v = 0, offset_o = 0;
      int batch_dim = s.batch;
      int l_coord = idx_b;
      if constexpr (is_var_len) {
        batch_dim = 1;
        l_coord = 0;
        auto qo_cumulative = s.seq_len_qo.cumulative_length;
        // Packed varlen rows, so a sequence's offset is its cumulative length
        // times the caller's row stride. The strides come from the tensors, not
        // from H * D: a caller may hand over a strided view.
        int const rows_before_q = qo_cumulative[idx_b];
        offset_q = int64_t(rows_before_q) * int64_t(get<0>(p.dQ));
        offset_o = int64_t(rows_before_q) * int64_t(get<0>(p.dO));
        int rows_before_batch;
        if constexpr (CollectiveMainloop::SparseKV) {
          // Block-sparse K/V are packed varlen rows, so the sequence offset is the
          // cumulative KV length itself. The paged dense path instead walks a page
          // pool, which would need every sequence page-aligned.
          rows_before_batch = s.seq_len_kv.cumulative_length[idx_b];
        } else {
          rows_before_batch = params.mainloop.sequence_page_offsets[idx_b] * params.mainloop.page_size;
        }
        offset_k = int64_t(rows_before_batch) * int64_t(get<0>(p.dK));
        offset_v = int64_t(rows_before_batch) * int64_t(get<1>(p.dV));
      }

      auto shape_Q = make_shape(seq_len_qo, s.head_size_qk, s.num_heads_q, batch_dim);
      int const kv_surface_rows = paged_kv_surface_rows(params.mainloop, kv_rows);
      auto shape_K = make_shape(kv_surface_rows, s.head_size_qk, s.num_heads_kv, batch_dim);
      auto shape_V = make_shape(s.head_size_vo, kv_surface_rows, s.num_heads_kv, batch_dim);
      auto shape_O = make_shape(seq_len_qo, s.head_size_vo, s.num_heads_q, batch_dim);

      // 64-bit: a packed varlen offset exceeds 2^31 elements at ~1M rows of a
      // 2048-wide head.
      auto dcQ = subbyte_aware_ptr64<ElementQ>(p.Q, offset_q);
      auto dcK = subbyte_aware_ptr64<ElementK>(p.K, offset_k);
      auto dcV = subbyte_aware_ptr64<ElementV>(p.V, offset_v);
      auto ptrO = subbyte_aware_ptr64<ElementO>(p.O, offset_o);

      StrideQ stride_q = p.dQ;
      StrideK stride_k = p.dK;
      StrideV stride_v = p.dV;
      StrideO stride_o = p.dO;
      // Dense varlen packs every sequence into a page-aligned surface and can
      // therefore rebuild the strides from the shape. A block-sparse call takes
      // packed [total, H, D] tensors, whose row stride spans all heads, so it
      // must keep the caller's strides.
      if constexpr (is_var_len && !CollectiveMainloop::SparseKV) {
        stride_q = cutlass::make_cute_packed_stride(StrideQ{}, shape_Q);
        stride_k = cutlass::make_cute_packed_stride(StrideK{}, shape_K);
        stride_v = cutlass::make_cute_packed_stride(StrideV{}, shape_V);
        stride_o = cutlass::make_cute_packed_stride(StrideO{}, shape_O);
      }

      Tensor Q = make_tensor(make_gmem_ptr(dcQ), make_layout(shape_Q, stride_q));
      Tensor K = make_tensor(make_gmem_ptr(dcK), make_layout(shape_K, stride_k));
      Tensor V = make_tensor(make_gmem_ptr(dcV), make_layout(shape_V, stride_v));
      Tensor O = make_tensor(make_gmem_ptr(ptrO), make_layout(shape_O, stride_o));

      // O accumulator types
      FragA tArA;
      FragARow tA_max;
      FragSPartialRow tA_sum;

      // Main loop
      CollectiveMainloop mainloop(params.mainloop, shared_storage.mainloop);
      CollectiveEpilogue epilogue{params.epilogue, shared_storage.epilogue};
      constexpr bool kGqaFusion = TileScheduler::kGqaFusion;
      constexpr bool kDisablePrefetchV = TileScheduler::kDisablePrefetchV;
      constexpr bool kDisableKVPrefetch = TileScheduler::kDisableKVPrefetch;

      // Bind this work-group's route row now that the mainloop exists; the K
      // loop then runs over the route length instead of the dense tile count.
      if constexpr (CollectiveMainloop::SparseKV) {
        k_blocks = mainloop.bind_sparse_row(idx_b, head_q, s.num_heads_q, blk_q,
                                           dense_k_tiles);
        k_blocks_prefetch = k_blocks;
      }

      [[maybe_unused]] ScaleTensors scales = ScaleTensors::make_null();
      if constexpr (BlockScale) {
        int offset_scaleQ = 0, offset_scaleK = 0, offset_scaleV = 0;
        if constexpr (is_var_len) {
          int scale_d = cute::ceil_div(s.head_size_qk, p.group_size);
          offset_scaleQ = s.num_heads_q  * scale_d * s.seq_len_qo.cumulative_length[idx_b];
          int rows_before_batch = params.mainloop.sequence_page_offsets[idx_b] * params.mainloop.page_size;
          offset_scaleK = s.num_heads_kv * scale_d * rows_before_batch;
          offset_scaleV = s.num_heads_kv * s.head_size_vo * cute::ceil_div(rows_before_batch, p.group_size);
        }
        scales = make_blockscale_tensors<is_var_len>(
            p,
            fmha_scaleq_rows(kGqaFusion, int(seq_len_qo), head_group_q),
            kGqaFusion ? s.num_heads_kv : s.num_heads_q,
            fmha_scale_kv_rows(kv_rows), batch_dim,
            offset_scaleQ, offset_scaleK, offset_scaleV);
      }

      if constexpr (kGqaFusion) {
        const int head_kv = head;
        const int g = tile_scheduler.get_gqa_group_size();

        const int q_len = seq_len_qo;
        const int total_rows = g * q_len;

        int fusion_seq_len          = seq_len;
        int fusion_k_blocks         = k_blocks;
        int fusion_full_tile_offset = full_tile_offset;
        int fusion_discard          = discard_seq_coord;
        int gqa_fusion_q_per_head   = 0;
        if constexpr (CollectiveMainloop::CausalMask) {
          gqa_fusion_q_per_head   = q_len;
          fusion_seq_len          = seq_len_kv_cache + seq_len_kv;
          fusion_full_tile_offset = seq_len_kv - cute::min(q_len, seq_len_kv);
          fusion_discard          = 0;
          fusion_k_blocks = cute::ceil_div(fusion_seq_len, get<1>(TileShapeQK{}));
        }

        const int idx_b_l = idx_b;
        const int64_t q_group_off = int64_t(head_kv) * g * stride<2>(Q.layout());
        const int64_t o_group_off = int64_t(head_kv) * g * stride<2>(O.layout());
        const int64_t q_offset = int64_t(idx_b_l) * stride<3>(Q.layout()) + q_group_off;
        auto q_view = make_tensor(
            Q.data() + q_offset,
            make_layout(make_shape(total_rows, int(s.head_size_qk)),
                        make_stride(int(stride<0>(Q.layout())), stride<1>(Q.layout()))));
        const int64_t o_offset = int64_t(idx_b_l) * stride<3>(O.layout()) + o_group_off;
        auto o_view = make_tensor(
            O.data() + o_offset,
            make_layout(make_shape(total_rows, int(s.head_size_vo)),
                        make_stride(int(stride<0>(O.layout())), stride<1>(O.layout()))));

        mainloop.template operator()<kDisableKVPrefetch, kDisablePrefetchV>(
                q_view,
                slice_2d_wide(K, head_kv, idx_b),
                slice_2d_wide(V, head_kv, idx_b),
                tArA, tA_max, tA_sum,
                blk_qv, 0, fusion_k_blocks, fusion_k_blocks, fusion_k_blocks,
                thr_id,
                fusion_seq_len, seq_len_kv_cache, idx_b,
                fusion_full_tile_offset, fusion_discard,
                0, gqa_fusion_q_per_head,
                p.scale_k, p.scale_v, p.scale_q,
                scales.Q(_,_,head_kv,idx_b_l),
                scales.K(_,_,head_kv,idx_b_l),
                scales.V(_,_,head_kv,idx_b_l));

        if constexpr (!is_empty_v<MainloopSharedStorage> && !is_empty_v<EpilogueSharedStorage>) {
          sycl::group_barrier(get_work_group<3>());
        }

        epilogue(o_view,
                tArA, tA_max, tA_sum,
                blk_qv, thr_id, head_kv * g, idx_b_l, p.scale_v);
        return;
      }

      mainloop.template operator()<false, kDisablePrefetchV>(slice_2d_wide(Q, head_q, l_coord),
        slice_2d_wide(K, head, l_coord),
        slice_2d_wide(V, head, l_coord),
               tArA, tA_max, tA_sum,
               blk_qv, 0, k_blocks, k_blocks, k_blocks_prefetch,
               thr_id, seq_len_masked, seq_len_kv_cache, idx_b,
               full_tile_offset, discard_seq_coord,
               0,0,
               p.scale_k, p.scale_v, p.scale_q,
               scales.Q(_,_,head_q,l_coord),
               scales.K(_,_,head,l_coord),
               scales.V(_,_,head,l_coord),
               compute_sg_active);

      if constexpr (kIndependentSubgroups) {
        if (!compute_sg_active) continue;
      }

      // Softmax LSE, written straight from the per-row max/sum the mainloop left
      // in registers. Prefill tiles keep ReduceK == 1, so each row lives in
      // exactly one subgroup and no cross-subgroup reduction is needed.
      //
      // A fragment element's index is NOT its row: the horizontally reduced
      // partial sums have an identity subgroup layout, so local element `i` of
      // lane `L` is the row at coordinate `16 * i + L`. Mirror the dense
      // epilogue's store_lse instead of assuming a lane mapping: build the LSE
      // in accumulator order, reorder it into the O copy's ordering, and write
      // the (q, v == 0) element of each row, which exactly one work-item owns.
      // A fully masked row has sum == 0, so sycl::log yields the -inf LSE.
      if constexpr (SoftmaxLSE) {
        if (p.softmax_lse != nullptr && get<1>(blk_qv) == 0) {
          static_assert(size<3>(typename TiledMMAPV::ThrLayoutVMNK{}) == 1,
                        "softmax_lse requires ReduceK == 1 in TiledMMAPV");
          auto O_tile = slice_2d_wide(O, head_q, l_coord);
          typename CollectiveEpilogue::TiledCopyO copy_o{O_tile};
          auto thr_copy_o = copy_o.get_slice(thr_id);
          auto gO = local_tile(make_identity_tensor(O_tile.shape()), TileShapeO{}, blk_qv);
          auto tOrO = thr_copy_o.partition_sg_fragment_S(gO);
          auto tOgO = thr_copy_o.partition_D(gO);

          auto tA_sum_full =
              reduce<0, ReduceMode::Horizontal>(tA_sum, sycl::plus<void>{});
          // rA_max/rA_sum live in the log2 domain the mainloop works in;
          // report the natural-log LSE the reference implementation uses.
          auto rA_lse = make_subgroup_tensor(
              make_fragment_like<float>(tArA.tensor()), tArA.tv_layout());
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < tArA.size(); i++) {
            float const max_log2 = static_cast<float>(broadcast<0>(tA_max, tArA, i));
            float const sum = static_cast<float>(broadcast<0>(tA_sum_full, tArA, i));
            rA_lse(i) = max_log2 * 0.6931471805599453f + sycl::log(sum);
          }
          auto tO_lse = make_subgroup_tensor(
              make_fragment_like<float>(tOrO.tensor()), tOrO.tv_layout());
          cute::reorder(rA_lse, tO_lse);

          int64_t q_base = 0;
          if constexpr (is_var_len) {
            q_base = s.seq_len_qo.cumulative_length[idx_b];
          }
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < tO_lse.size(); i++) {
            auto coord = tOgO(i);
            int const q_in_batch = int(get<0>(coord));
            if (int(get<1>(coord)) == 0 && q_in_batch < seq_len_qo) {
              p.softmax_lse[(q_base + q_in_batch) * p.lse_stride + head_q] =
                  tO_lse(i);
            }
          }
        }
      }
      if constexpr (!is_empty_v<MainloopSharedStorage> && !is_empty_v<EpilogueSharedStorage>) {
        sycl::group_barrier(get_work_group<3>());
      }

      // Epilogue
      epilogue(slice_2d_wide(O, head_q, l_coord),
               tArA, tA_max, tA_sum,
               blk_qv, thr_id, head_q, idx_b, p.scale_v);
    }
  }
};

} // inline namespace deepklox
} // namespace SPARGE_MHA_NAMESPACE::kernel
