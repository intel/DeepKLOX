/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * SageAttention V2 MXFP8 forward kernel.
 *
 * Thin fork of sycl-tla's XeFMHAFwdKernel: everything (argument
 * structs, grid/block shapes, tile scheduling) is inherited. The mapped-output
 * specialization extends the upstream params without changing compact input
 * scheduling; operator() also supplies the compact V-smooth correction slice.
 **************************************************************************************************/

#pragma once

#include <cstdint>

#include "cutlass/cutlass.h"
#include "cutlass/kernel_hardware_info.hpp"
#include "cute/tensor.hpp"
#include "cutlass/util/packed_stride.hpp"

#include "mha/xe_3/kernel/mha_fwd_kernel.hpp"

namespace sageattn::detail {

using namespace cute;

template <class ProblemShape_, class CollectiveMainloop_,
          class CollectiveEpilogue_, class TileScheduler_,
          bool MappedOutput = false, bool InterleavePV = false,
          bool PackedK = false, bool PackedV = false>
class XeSageMXFwdKernel : public MHA_NAMESPACE::kernel::XeFMHAFwdKernel<
                              ProblemShape_, CollectiveMainloop_,
                              CollectiveEpilogue_, TileScheduler_> {
  using Base = MHA_NAMESPACE::kernel::XeFMHAFwdKernel<ProblemShape_, CollectiveMainloop_,
                                                      CollectiveEpilogue_, TileScheduler_>;

 public:
  using typename Base::ProblemShape;
  using typename Base::VariableLength;
  using typename Base::CollectiveMainloop;
  using typename Base::CollectiveEpilogue;
  using typename Base::TileScheduler;
  using typename Base::TiledMMAQK;
  using typename Base::TileShapeQK;
  using typename Base::SubgroupLayoutQK;
  using typename Base::ElementQ;
  using typename Base::ElementK;
  using typename Base::ElementV;
  using typename Base::ElementO;
  using typename Base::ElementScale;
  using typename Base::StrideQ;
  using typename Base::StrideK;
  using typename Base::StrideV;
  using typename Base::StrideO;
  using typename Base::StrideScaleQ;
  using typename Base::StrideScaleK;
  using typename Base::StrideScaleV;
  using typename Base::FragA;
  using typename Base::FragARow;
  using typename Base::SharedStorage;
  using typename Base::MainloopSharedStorage;
  using typename Base::EpilogueSharedStorage;
  using typename Base::Arguments;
  using Base::is_var_len;

  static constexpr bool UseScale = CollectiveMainloop::UseScale;
  static constexpr bool kMappedOutput = MappedOutput;

  struct MappedParams : Base::Params {
    const int32_t *head_map = nullptr;
    int original_num_heads_q = 0;
  };
  using Params =
      cute::conditional_t<MappedOutput, MappedParams, typename Base::Params>;

  // Preserve SageAttention's LSE epilogue without the base kernel's
  // MHA-specific gating, then attach the mapped-output metadata when needed.
  static Params to_underlying_arguments(Arguments const &args, void *workspace,
                                        const int32_t *head_map = nullptr,
                                        int original_num_heads_q = 0) {
    typename Base::Params params{
        args.kernel,
        CollectiveMainloop::to_underlying_arguments(args.mainloop, workspace),
        CollectiveEpilogue::to_underlying_arguments(args.epilogue, workspace),
        TileScheduler::to_underlying_arguments(args.kernel.shape, args.hw_info,
                                               typename Base::TileShapeO{})};
    if constexpr (MappedOutput) {
      return {params, head_map, original_num_heads_q};
    } else {
      return params;
    }
  }

  static_assert(UseScale, "XeSageMXFwdKernel is the block-scaled (MXFP8) kernel");
  static_assert(!is_var_len, "XeSageMXFwdKernel supports fixed-length sequences only");

  static bool can_implement(Arguments const& args) {
    int const seq_len_kv = int(args.kernel.shape.seq_len_kv);
    int const seq_len_kv_cache = int(args.kernel.shape.seq_len_kv_cache);
    return seq_len_kv >= 0
        && seq_len_kv_cache >= 0
        && seq_len_kv + seq_len_kv_cache > 0
        && CollectiveMainloop::can_implement(args.mainloop)
        && CollectiveEpilogue::can_implement(args.epilogue);
  }

  CUTLASS_DEVICE
  void operator()(Params const& params, char* smem_buf) {
    using namespace sycl::ext::oneapi::this_work_item;

    SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(smem_buf);

    auto& p = params.kernel;
    ProblemShape const& s = p.shape;
    int head_group_q = s.num_heads_q / s.num_heads_kv;

    int thr_id = int(ThreadIdxX());

    TileScheduler tile_scheduler{params.scheduler};

    CUTLASS_PRAGMA_NO_UNROLL
    for (; tile_scheduler.is_valid(); ++tile_scheduler) {
      auto [blk_q, blk_v, head_q, idx_b] = tile_scheduler.get_block_coord();
      auto blk_qv = make_coord(blk_q, blk_v);
      int head = head_q / head_group_q;

      auto sequence_length_shape = this->get_sequence_length_shape(s, idx_b);
      auto [seq_len_qo, seq_len_kv, seq_len_kv_cache] = sequence_length_shape;
      if (blk_q * get<0>(TileShapeQK{}) >= seq_len_qo) continue;

    #if defined(SYCL_TARGET_INTEL_GPU_CRI)
      constexpr bool kIndependentSubgroups =
          is_empty_v<MainloopSharedStorage> && is_empty_v<EpilogueSharedStorage>
          && !TileScheduler::kGqaFusion;
    #else
      constexpr bool kIndependentSubgroups = false;
    #endif
      int q_offset_sg = 0;
      if constexpr (CollectiveMainloop::CausalMask || kIndependentSubgroups) {
        auto cS = make_identity_tensor(take<0, 2>(TiledMMAQK{}.tile_mnk()));
        auto tScS = TiledMMAQK{}.get_slice(thr_id).partition_C(cS);
        auto q_offset_wi = get<0>(tScS(0));
        q_offset_sg = group_broadcast(get_sub_group(), q_offset_wi, 0);
      }
      bool compute_sg_active = true;
    #if defined(SYCL_TARGET_INTEL_GPU_CRI)
      if constexpr (kIndependentSubgroups) {
        compute_sg_active = blk_q * get<0>(TileShapeQK{}) + q_offset_sg < seq_len_qo;
      }
    #endif

      int discard_seq_coord = 0;
      int full_tile_offset = 0;
      int seq_len_new = seq_len_kv;
      int seq_len_new_wg = seq_len_kv;
      if constexpr (CollectiveMainloop::CausalMask) {
        int q_sg_tile = get<0>(shape_div(TileShapeQK{}, shape(SubgroupLayoutQK{})));
        int offset = cute::min(seq_len_qo, seq_len_kv);
        discard_seq_coord = seq_len_qo - offset;
        full_tile_offset = seq_len_kv - offset;
        int seq_coord = cute::min(seq_len_qo, blk_q * get<0>(TileShapeQK{}) + q_offset_sg);
        if (seq_coord < discard_seq_coord) continue;
        seq_len_new = full_tile_offset + cute::min(seq_len_kv, seq_coord - discard_seq_coord) + q_sg_tile;

        int q_offset_sg_max = get<0>(TileShapeQK{}) - q_sg_tile;
        int seq_coord_wg = cute::min(seq_len_qo, blk_q * get<0>(TileShapeQK{}) + q_offset_sg_max);
        seq_len_new_wg = full_tile_offset
               + cute::min(seq_len_kv, seq_coord_wg - discard_seq_coord) + q_sg_tile;
      }
      const int seq_len = seq_len_new + seq_len_kv_cache;
      const int kblocks_cache =
          CollectiveMainloop::CachedKV ? cute::ceil_div(seq_len_kv_cache, get<1>(TileShapeQK{})) : 0;
      const int k_blocks = kblocks_cache + cute::ceil_div(seq_len_new, get<1>(TileShapeQK{}));
      const int k_blocks_prefetch =
          kblocks_cache + cute::ceil_div(seq_len_new_wg, get<1>(TileShapeQK{}));

      auto batch_dim = is_var_len ? 1 : s.batch;
      auto shape_Q = make_shape(seq_len_qo, s.head_size_qk, s.num_heads_q, batch_dim);
      auto shape_K = make_shape(seq_len_kv, s.head_size_qk, s.num_heads_kv, batch_dim);
      auto shape_V = make_shape(s.head_size_vo, seq_len_kv, s.num_heads_kv, batch_dim);
      int output_heads = s.num_heads_q;
      if constexpr (MappedOutput) {
        output_heads = params.original_num_heads_q;
      }
      auto shape_O =
          make_shape(seq_len_qo, s.head_size_vo, output_heads, batch_dim);
      auto shape_K_cache = make_shape(seq_len_kv_cache, s.head_size_qk, s.num_heads_kv, batch_dim);
      auto shape_V_cache = make_shape(s.head_size_vo, seq_len_kv_cache, s.num_heads_kv, batch_dim);

      Tensor Q = make_tensor(make_gmem_ptr(const_cast<ElementQ*>(p.Q)), make_layout(shape_Q, p.dQ));
      Tensor K = make_tensor(make_gmem_ptr(const_cast<ElementK*>(p.K)), make_layout(shape_K, p.dK));
      Tensor V = make_tensor(make_gmem_ptr(const_cast<ElementV*>(p.V)), make_layout(shape_V, p.dV));
      // Upstream KernelArguments dropped K_cache/V_cache. MX never uses a KV cache
      // (seq_len_kv_cache == 0), so these are null placeholders with the K/V strides.
      Tensor K_cache =
          make_tensor(make_gmem_ptr(static_cast<ElementK*>(nullptr)), make_layout(shape_K_cache, p.dK));
      Tensor V_cache =
          make_tensor(make_gmem_ptr(static_cast<ElementV*>(nullptr)), make_layout(shape_V_cache, p.dV));
      Tensor O = make_tensor(make_gmem_ptr(p.O), make_layout(shape_O, p.dO));

      auto scale_q = cute::ceil_div(s.head_size_qk, p.group_size);
      auto scale_k = cute::ceil_div(s.head_size_qk, p.group_size);
      int scale_v = cute::ceil_div(seq_len_kv, p.group_size);
      // Describe physical scale storage, not the logical attention sequence.
      // The mainloop still masks Q/K using the unpadded problem shape.
      auto shape_scale_Q =
          make_shape(get<1>(p.dScaleQ), scale_q, s.num_heads_q, batch_dim);
      auto shape_scale_K =
          make_shape(get<1>(p.dScaleK), scale_k, s.num_heads_kv, batch_dim);
      auto shape_scale_V = make_shape(s.head_size_vo, scale_v, s.num_heads_kv, batch_dim);

      Tensor ScaleQ = make_tensor(make_gmem_ptr(const_cast<ElementScale*>(p.scaleQ)),
                                  make_layout(shape_scale_Q, p.dScaleQ));
      Tensor ScaleK = make_tensor(make_gmem_ptr(const_cast<ElementScale*>(p.scaleK)),
                                  make_layout(shape_scale_K, p.dScaleK));
      Tensor ScaleV = make_tensor(make_gmem_ptr(const_cast<ElementScale*>(p.scaleV)),
                                  make_layout(shape_scale_V, p.dScaleV));
      // Dummy P-scale buffer: same shape/strides as ScaleV, contents are uniform
      // UE8M0 ones (host-filled). GEMM2 loads it once through the scaled-copy so the
      // compiler keeps scale P non-uniform (see SageMXFwdMainloop::scaleP_ctx).
      // P-scale shares V's layout/strides; pointer lives in the mainloop params.
      Tensor ScaleP = make_tensor(make_gmem_ptr(const_cast<ElementScale*>(params.mainloop.scaleP)),
                                  make_layout(shape_scale_V, p.dScaleV));

      FragA tArA;
      FragARow tA_max;
      typename CollectiveMainloop::FragSPartialRow tA_sum;

      int l_coord = idx_b;
      CollectiveMainloop mainloop(params.mainloop, shared_storage.mainloop);
      mainloop.template operator()<false, false, InterleavePV && !MappedOutput,
                                   PackedK && !MappedOutput,
                                   PackedV && !MappedOutput>(
          Q(_, _, head_q, l_coord), K(_, _, head, l_coord),
          V(_, _, head, l_coord), tArA, tA_max, tA_sum, blk_qv, 0, k_blocks,
          k_blocks, k_blocks_prefetch, thr_id, seq_len, 0, l_coord,
          full_tile_offset, discard_seq_coord, 0 /*q_pos_base*/,
          0 /*gqa_fusion_q_per_head*/, K_cache(_, _, head, l_coord),
          V_cache(_, _, head, l_coord),
          MHA_NAMESPACE::kernel::fmha_load_descale(p.descale_k),
          MHA_NAMESPACE::kernel::fmha_load_descale(p.descale_v),
          1.0f /*scale_q*/, ScaleQ(_, _, head_q, l_coord),
          ScaleK(_, _, head, l_coord), ScaleV(_, _, head, l_coord),
          ScaleP(_, _, head, l_coord), // dummy P-scale (UE8M0 ones)
          typename CollectiveMainloop::
              TensorScaleK2D{}, // scaleK_cache (unused: no KV cache)
          typename CollectiveMainloop::
              TensorScaleV2D{}, // scaleV_cache (unused: no KV cache)
          compute_sg_active);

      if constexpr (kIndependentSubgroups) {
        if (!compute_sg_active) continue;
      }

      if constexpr (!is_empty_v<MainloopSharedStorage> && !is_empty_v<EpilogueSharedStorage>) {
        sycl::group_barrier(get_work_group<3>());
      }

      // V smooth correction for this (batch, kv head). The epilogue adds it
      // after the softmax-sum divide, since sum(softmax) == 1.
      float const* v_mean = nullptr;
      if (params.epilogue.v_mean != nullptr) {
        v_mean = params.epilogue.v_mean
                 + (size_t(idx_b) * s.num_heads_kv + head) * size_t(s.head_size_vo);
      }

      CollectiveEpilogue epilogue{params.epilogue, shared_storage.epilogue};
      int output_head = head_q;
      if constexpr (MappedOutput) {
        output_head = params.head_map[head_q];
      }
      epilogue(O(_, _, output_head, l_coord), tArA, tA_max, tA_sum, blk_qv,
               thr_id, head_q, idx_b, v_mean);
    }
  }
};

}  // namespace sageattn::detail
