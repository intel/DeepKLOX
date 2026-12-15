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

#include "cutlass/cutlass.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/gemm.h"
#include "cutlass/kernel_hardware_info.hpp"
#include "cutlass/util/packed_stride.hpp"

#include "mha/xe_3/collective/mha_fwd_mainloop.hpp"
#include "sageattn_v3_hybrid_epilogue.hpp"
#include "cute/util/type_traits.hpp"
#include "mha/xe_3/utils/mha_varlen.hpp"
#include "mha/xe_3/kernel/mha_fwd_tile_scheduler.hpp"

namespace cutlass::fmha::kernel {

using namespace cute;

///////////////////////////////////////////////////////////////////////////////
template <bool IsVarLen_ = false>
struct HybridFMHAProblemShape {
  using SeqLenType = cute::conditional_t<IsVarLen_, MHA_NAMESPACE::VariableLength, int>;
  int batch;
  int num_heads_q, num_heads_kv;
  SeqLenType seq_len_qo, seq_len_kv, seq_len_kv_cache;
  int head_size_qk, head_size_vo;
};

///////////////////////////////////////////////////////////////////////////////

template <class ProblemShape_, class CollectiveMainloop_, class CollectiveEpilogue_, class TileScheduler_>
class HybridXeFMHAFwdKernel {

public:
  //
  // Type Aliases
  //
  using ProblemShape = ProblemShape_;
  using VariableLength = MHA_NAMESPACE::VariableLength;
  static constexpr bool is_var_len = MHA_NAMESPACE::is_variable_length_v<typename ProblemShape::SeqLenType>;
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

  using SGPerWG = typename CollectiveMainloop::SGPerWG;

  using FragA = typename CollectiveMainloop::FragA;
  using FragARow = typename CollectiveMainloop::FragARow;
  using FragSPartialRow = typename CollectiveMainloop::FragSPartialRow;

  // Tile scheduler derived types
  using TileScheduler = TileScheduler_;
  using TileSchedulerParams = typename TileScheduler::Params;

  // Epilogue derived types
  using CollectiveEpilogue = CollectiveEpilogue_;
  using EpilogueArguments = typename CollectiveEpilogue::Arguments;
  using EpilogueParams = typename CollectiveEpilogue::Params;

  using TileShapeO = typename CollectiveEpilogue::TileShapeO;
  using ElementO = typename CollectiveEpilogue::TensorO::element_type;
  using StrideO = decltype(stride(typename CollectiveEpilogue::TensorO{}));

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
    const ElementScale *scaleQ = nullptr;
    StrideScaleQ dScaleQ{};
    const ElementScale *scaleK = nullptr;
    StrideScaleK dScaleK{};
    const ElementScale *scaleV = nullptr;
    StrideScaleV dScaleV{};
    float scale_k = 1.f;
    float scale_v = 1.f;
    float scale_q = 1.f;
    int group_size = 32;
    const ElementK *K_cache;
    StrideK dK_cache{};
    const ElementV *V_cache;
    StrideV dV_cache{};
    const int *head_map = nullptr;
  };
  using KernelParams = KernelArguments;

  struct Arguments {
    KernelArguments kernel{};
    MainloopArguments mainloop{};
    EpilogueArguments epilogue{};
    KernelHardwareInfo hw_info{};
  };

  // Kernel entry point API
  struct Params {
    KernelParams kernel;
    MainloopParams mainloop;
    EpilogueParams epilogue;
    TileSchedulerParams scheduler;
    const int *head_map;
  };

  //
  // Methods
  //

  static Params to_underlying_arguments(Arguments const &args, void *workspace) {
    return {args.kernel,
            CollectiveMainloop::to_underlying_arguments(args.mainloop, workspace),
            CollectiveEpilogue::to_underlying_arguments(args.epilogue, workspace),
            TileScheduler::to_underlying_arguments(args.kernel.shape, args.hw_info, TileShapeO{}),
            args.kernel.head_map};
  }

  static bool can_implement(Arguments const &args) {
    // The tile shapes are compile-time and the problem shape is runtime;
    // nothing else ties them together. Without these equalities a config
    // whose tiles do not cover the problem's head dim would COMPUTE AND
    // RUN, silently truncating the QK dot product to the tiles it does
    // cover (half-summed softmax) or dropping V columns. Fail instead:
    //   * QK: the d-tiles swept per row block must span head_size_qk exactly.
    //   * PV: one work group's V coverage must equal its output tile width.
    //   * Output: the scheduler tiles head_size_vo by TileShapeO.N exactly.
    auto const& shape = args.kernel.shape;
    constexpr int d_extent =
        CollectiveMainloop::DTiles * decltype(get<2>(TileShapeQK{}))::value;
    constexpr int v_coverage =
        CollectiveMainloop::VTiles * decltype(get<1>(TileShapePV{}))::value;
    constexpr int out_extent = decltype(get<1>(TileShapeO{}))::value;
    bool const tile_invariant =
        shape.head_size_qk == d_extent &&
        v_coverage == out_extent &&
        shape.head_size_vo % out_extent == 0;
    return tile_invariant && CollectiveMainloop::can_implement(args.mainloop)
        && CollectiveEpilogue::can_implement(args.epilogue);
  }

  static int get_workspace_size(Arguments const &args) { return 0; }

  static cutlass::Status initialize_workspace(Arguments const &args, void *workspace = nullptr,
                                              cudaStream_t stream = nullptr, CudaHostAdapter *cuda_adapter = nullptr) {
    return Status::kSuccess;
  }

  static dim3 get_grid_shape(Params const &params) {
    return TileScheduler::template get_grid_shape<SGPerWG::value>(params.scheduler);
  }

  static dim3 get_block_shape() { return dim3(SGPerWG::value * intel::sg_size, 1, 1); }

  CUTLASS_DEVICE
  Shape<int, int, int> get_sequence_length_shape(ProblemShape const& problem_shape, int const& batch) {
    if constexpr (is_var_len) {
      return MHA_NAMESPACE::apply_variable_length(Shape<VariableLength, VariableLength, VariableLength>{problem_shape.seq_len_qo, problem_shape.seq_len_kv, problem_shape.seq_len_kv_cache}, batch);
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
      if (blk_q * get<0>(TileShapeQK{}) >= seq_len_qo) continue;

      int discard_seq_coord = 0;
      int full_tile_offset = 0;
      int seq_len_new = seq_len_kv;
      if constexpr (CollectiveMainloop::CausalMask) {
        int q_sg_tile = get<0>(shape_div(TileShapeQK{}, shape(SubgroupLayoutQK{})));
        auto cS = make_identity_tensor(take<0,2>(TiledMMAQK{}.tile_mnk()));
        auto tScS = TiledMMAQK{}.get_slice(thr_id).partition_C(cS);
        auto q_offset_wi = get<0>(tScS(0));
        auto q_offset_sg = group_broadcast(
            sycl::ext::oneapi::this_work_item::get_sub_group(), q_offset_wi, 0);

        int offset = cute::min(seq_len_qo, seq_len_kv);
        discard_seq_coord = seq_len_qo - offset;
        full_tile_offset = seq_len_kv - offset;
        int seq_coord = cute::min(seq_len_qo, (blk_q * get<0>(TileShapeQK{}) + q_offset_sg));
        if (seq_coord < discard_seq_coord) continue;
        seq_len_new = full_tile_offset + cute::min(seq_len_kv, seq_coord - discard_seq_coord) + q_sg_tile;
      }
      const int seq_len = seq_len_new + seq_len_kv_cache;
      // Compute k_blocks as sum of cache tiles + new tiles to avoid losing new data
      // when seq_len_kv_cache is not a multiple of the tile size.
      int k_blocks;
      if constexpr (CollectiveMainloop::CausalMask || CollectiveMainloop::CachedKV) {
        const int kblocks_cache = CollectiveMainloop::CachedKV ? cute::ceil_div(seq_len_kv_cache, get<1>(TileShapeQK{})) : 0;
        const int kblocks_new = cute::ceil_div(seq_len_new, get<1>(TileShapeQK{}));
        k_blocks = kblocks_cache + kblocks_new;
      } else {
        // The Torch interface pads storage to a complete K tile while keeping
        // the logical sequence length for remainder masking.
        k_blocks = cute::ceil_div(seq_len, get<1>(TileShapeQK{}));
      }

      int offset_q = 0, offset_k = 0, offset_v = 0, offset_o = 0;
      int offset_k_cache = 0, offset_v_cache = 0;
      int batch_dim = s.batch;
      int l_coord = idx_b;
      if constexpr (is_var_len) {
        batch_dim = 1;
        l_coord = 0;
        auto qo_cumulative = s.seq_len_qo.cumulative_length;
        auto kv_cumulative = s.seq_len_kv.cumulative_length;
        offset_q = s.num_heads_q * s.head_size_qk * qo_cumulative[idx_b];
        offset_k = s.num_heads_kv * s.head_size_qk * kv_cumulative[idx_b];
        offset_v = s.num_heads_kv * s.head_size_vo * kv_cumulative[idx_b];
        offset_o = s.num_heads_q * s.head_size_vo * qo_cumulative[idx_b];
        if (s.seq_len_kv_cache.cumulative_length) {
          auto kv_cumulative_cache = s.seq_len_kv_cache.cumulative_length;
          offset_k_cache = s.num_heads_kv * s.head_size_qk * kv_cumulative_cache[idx_b];
          offset_v_cache = s.num_heads_kv * s.head_size_vo * kv_cumulative_cache[idx_b];
        }
      }

      // Torch stores MXFP4 Q/K in byte tensors. Advancing an ElementQ raw
      // pointer by a head stride would advance by bytes rather than packed
      // 4-bit elements, so select the head with an explicit byte offset and
      // expose a one-head tensor to this workgroup.
      auto shape_Q = make_shape(seq_len_qo, s.head_size_qk, 1, batch_dim);
      auto shape_K = make_shape(seq_len_kv, s.head_size_qk, 1, batch_dim);
      auto shape_V = make_shape(s.head_size_vo, seq_len_kv, 1, batch_dim);
      auto shape_O = make_shape(seq_len_qo, s.head_size_vo, 1, batch_dim);

      auto shape_K_cache = make_shape(seq_len_kv_cache, s.head_size_qk, s.num_heads_kv, batch_dim);
      auto shape_V_cache = make_shape(s.head_size_vo, seq_len_kv_cache, s.num_heads_kv, batch_dim);

      auto dcQ = const_cast<ElementQ*>(reinterpret_cast<ElementQ const*>(
          reinterpret_cast<uint8_t const*>(p.Q) +
          (int64_t(offset_q) +
           int64_t(head_q) * int64_t(get<2>(p.dQ))) *
              sizeof_bits_v<ElementQ> / 8));
      auto dcK = const_cast<ElementK*>(reinterpret_cast<ElementK const*>(
          reinterpret_cast<uint8_t const*>(p.K) +
          (int64_t(offset_k) +
           int64_t(head) * int64_t(get<2>(p.dK))) *
              sizeof_bits_v<ElementK> / 8));
      auto dcV = const_cast<ElementV*>(reinterpret_cast<ElementV const*>(
          reinterpret_cast<uint8_t const*>(p.V) +
          (int64_t(offset_v) +
           int64_t(head) * int64_t(get<2>(p.dV))) *
              sizeof_bits_v<ElementV> / 8));
      auto dcK_cache = const_cast<ElementK*>(p.K_cache + offset_k_cache);
      auto dcV_cache = const_cast<ElementV*>(p.V_cache + offset_v_cache);
      int const o_head = p.head_map ? p.head_map[head_q] : head_q;
      auto ptrO = p.O + (int64_t(offset_o) +
                         int64_t(o_head) * int64_t(get<2>(p.dO)));

      StrideQ stride_q = p.dQ;
      StrideK stride_k = p.dK;
      StrideV stride_v = p.dV;
      StrideO stride_o = p.dO;
      StrideK stride_k_cache = p.dK_cache;
      StrideV stride_v_cache = p.dV_cache;
      if constexpr (is_var_len) {
        stride_q = cutlass::make_cute_packed_stride(StrideQ{}, shape_Q);
        stride_k = cutlass::make_cute_packed_stride(StrideK{}, shape_K);
        stride_v = cutlass::make_cute_packed_stride(StrideV{}, shape_V);
        stride_o = cutlass::make_cute_packed_stride(StrideO{}, shape_O);
        stride_k_cache = cutlass::make_cute_packed_stride(StrideK{}, shape_K_cache);
        stride_v_cache = cutlass::make_cute_packed_stride(StrideV{}, shape_V_cache);
      }

      Tensor Q = make_tensor(make_gmem_ptr(dcQ), make_layout(shape_Q, stride_q));
      Tensor K = make_tensor(make_gmem_ptr(dcK), make_layout(shape_K, stride_k));
      Tensor V = make_tensor(make_gmem_ptr(dcV), make_layout(shape_V, stride_v));
      Tensor K_cache = make_tensor(make_gmem_ptr(dcK_cache), make_layout(shape_K_cache, stride_k_cache));
      Tensor V_cache = make_tensor(make_gmem_ptr(dcV_cache), make_layout(shape_V_cache, stride_v_cache));
      Tensor O = make_tensor(make_gmem_ptr(ptrO), make_layout(shape_O, stride_o));

      // O accumulator types
      FragA tArA;
      FragARow tA_max;
      FragSPartialRow tA_sum;

      // Main loop
      CollectiveMainloop mainloop(params.mainloop, shared_storage.mainloop);
      if constexpr (BlockScale) {
        auto scale_q = cute::ceil_div(s.head_size_qk, p.group_size);
        auto scale_k = cute::ceil_div(s.head_size_qk, p.group_size);
        int scale_v = cute::ceil_div(seq_len_kv, p.group_size);

        auto shape_scale_Q = make_shape(seq_len_qo, scale_q, 1, batch_dim);
        auto shape_scale_K = make_shape(seq_len_kv, scale_k, 1, batch_dim);
        auto shape_scale_V = make_shape(s.head_size_vo, scale_v, 1, batch_dim);
        int offset_scaleQ = 0; int offset_scaleK = 0; int offset_scaleV = 0;
        StrideScaleQ stride_scaleQ = p.dScaleQ;
        StrideScaleK stride_scaleK = p.dScaleK;
        StrideScaleV stride_scaleV = p.dScaleV;
        if constexpr (is_var_len) {
          auto qo_cumulative = s.seq_len_qo.cumulative_length;
          auto kv_cumulative = s.seq_len_kv.cumulative_length;
          auto kv_scale_cumulative = s.seq_len_kv.cumulative_scale_length;
          offset_scaleQ = s.num_heads_q * scale_q * qo_cumulative[idx_b];
          offset_scaleK = s.num_heads_kv * scale_k * kv_cumulative[idx_b];
          offset_scaleV = s.num_heads_kv * kv_scale_cumulative[idx_b];
          stride_scaleQ = cutlass::make_cute_packed_stride(StrideScaleQ{}, shape_scale_Q);
          stride_scaleK = cutlass::make_cute_packed_stride(StrideScaleK{}, shape_scale_K);
          stride_scaleV = cutlass::make_cute_packed_stride(StrideScaleV{}, shape_scale_V);
        }

        auto dcScaleQ = const_cast<ElementScale*>(
            p.scaleQ + (int64_t(offset_scaleQ) +
                        int64_t(head_q) * int64_t(get<2>(p.dScaleQ))));
        auto dcScaleK = const_cast<ElementScale*>(
            p.scaleK + (int64_t(offset_scaleK) +
                        int64_t(head) * int64_t(get<2>(p.dScaleK))));
        auto dcScaleV = const_cast<ElementScale*>(
            p.scaleV + (int64_t(offset_scaleV) +
                        int64_t(head) * int64_t(get<2>(p.dScaleV))));

        Tensor ScaleQ = make_tensor(make_gmem_ptr(dcScaleQ), make_layout(shape_scale_Q, stride_scaleQ));
        Tensor ScaleK = make_tensor(make_gmem_ptr(dcScaleK), make_layout(shape_scale_K, stride_scaleK));
        Tensor ScaleV = make_tensor(make_gmem_ptr(dcScaleV), make_layout(shape_scale_V, stride_scaleV));

        auto ScaleQ_head = ScaleQ(_, _, 0, l_coord);
        auto ScaleK_head = ScaleK(_, _, 0, l_coord);
        auto ScaleV_head = ScaleV(_, _, 0, l_coord);

        mainloop(Q(_,_,0,l_coord),
                 K(_,_,0,l_coord),
                 V(_,_,0,l_coord),
                 tArA, tA_max, tA_sum,
                 blk_qv, 0, k_blocks, k_blocks,
                 thr_id, seq_len, 0, l_coord,
                 full_tile_offset, discard_seq_coord,
                 K_cache(_,_,head,l_coord),
                 V_cache(_,_,head,l_coord),
                 p.scale_k, p.scale_v, p.scale_q,
                 ScaleQ_head,
                 ScaleK_head,
                 ScaleV_head);
      } else {
        mainloop(Q(_,_,0,l_coord),
                 K(_,_,0,l_coord),
                 V(_,_,0,l_coord),
                 tArA, tA_max, tA_sum,
                 blk_qv, 0, k_blocks, k_blocks,
                 thr_id, seq_len, seq_len_kv_cache, idx_b,
                 full_tile_offset, discard_seq_coord,
                 K_cache(_,_,head,l_coord),
                 V_cache(_,_,head,l_coord),
                 p.scale_k, p.scale_v, p.scale_q);
      }
      if constexpr (!is_empty_v<MainloopSharedStorage> && !is_empty_v<EpilogueSharedStorage>) {
        sycl::group_barrier(get_work_group<3>());
      }

      // Epilogue
      CollectiveEpilogue epilogue{params.epilogue, shared_storage.epilogue};
      epilogue(O(_,_,0,l_coord),
               tArA, tA_max, tA_sum,
               blk_qv, thr_id, p.scale_v, head_q, idx_b, p.head_map);
    }
  }
};

} // namespace cutlass::fmha::kernel
