/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * SageAttention V1 kernel: fixed-length, non-paged, non-cached forward pass over
 * INT8 Q/K and MXFP8 V operands produced by sageattn_v1_quantize.
 **************************************************************************************************/

#pragma once

#include <cmath>

#include "cutlass/cutlass.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/gemm.h"
#include "cutlass/kernel_hardware_info.hpp"

#include "cute/util/type_traits.hpp"
#include "mha/xe_3/kernel/mha_fwd_tile_scheduler.hpp"
#include "mha/xe_3/utils/mha_varlen.hpp"
#include "sageattn/xe_fmha_fwd_epilogue.hpp"
#include "sageattn_mainloop.hpp"

namespace cutlass::fmha::kernel {

using namespace cute;

struct SageV1ProblemShape {
  int batch;
  int num_heads_q, num_heads_kv;
  int seq_len_qo, seq_len_kv;
  int head_size_qk, head_size_vo;
};

template <class ProblemShape_, class CollectiveMainloop_, class CollectiveEpilogue_, class TileScheduler_>
class XeSageV1Kernel {
 public:
  using ProblemShape = ProblemShape_;
  using CollectiveMainloop = CollectiveMainloop_;
  using MainloopArguments = typename CollectiveMainloop::Arguments;
  using MainloopParams = typename CollectiveMainloop::Params;

  using TiledMMAQK = typename CollectiveMainloop::TiledMMAQK;
  using TiledMMAPV = typename CollectiveMainloop::TiledMMAPV;
  using TileShapeQK = typename CollectiveMainloop::TileShapeQK;
  using TileShapePV = typename CollectiveMainloop::TileShapePV;
  using SubgroupLayoutQK = typename CollectiveMainloop::SubgroupLayoutQK;
  using ElementQ = typename CollectiveMainloop::TensorQ::value_type;
  using ElementK = typename CollectiveMainloop::TensorK::value_type;
  using ElementV = typename CollectiveMainloop::TensorV::value_type;
  using ElementScaleV = typename CollectiveMainloop::TensorScaleV::value_type;

  using StrideQ = decltype(stride(typename CollectiveMainloop::TensorQ{}));
  using StrideK = decltype(stride(typename CollectiveMainloop::TensorK{}));
  using StrideV = decltype(stride(typename CollectiveMainloop::TensorV{}));

  using SGPerWG = typename CollectiveMainloop::SGPerWG;
  using FragA = typename CollectiveMainloop::FragA;
  using FragARow = typename CollectiveMainloop::FragARow;
  using FragSPartialRow = typename CollectiveMainloop::FragSPartialRow;

  using TileScheduler = TileScheduler_;
  using TileSchedulerParams = typename TileScheduler::Params;

  using CollectiveEpilogue = CollectiveEpilogue_;
  using EpilogueArguments = typename CollectiveEpilogue::Arguments;
  using EpilogueParams = typename CollectiveEpilogue::Params;

  using TileShapeO = typename CollectiveEpilogue::TileShapeO;
  using ElementO = typename CollectiveEpilogue::TensorO::value_type;
  using StrideO = decltype(stride(typename CollectiveEpilogue::TensorO{}));

  using MainloopSharedStorage = typename CollectiveMainloop::SharedStorage;
  using EpilogueSharedStorage = typename CollectiveEpilogue::SharedStorage;
  union SharedStorage {
    MainloopSharedStorage mainloop;
    EpilogueSharedStorage epilogue;
  };

  static constexpr int SharedStorageSize = is_empty_v<SharedStorage> ? size_t(0) : sizeof(SharedStorage);

  // V scale is [B, Hkv, head_dim, ceil(seq_kv/32)] UE8M0, channel-fastest, so
  // one channel's group scales are contiguous for the block-2D scale loads.
  // The outer pitches are 64-bit to match the Q/K/V/O strides the launcher
  // builds; this one is declared here rather than derived from a tensor type,
  // so it does not widen on its own.
  using StrideScaleV = cute::Stride<_1, int64_t, int64_t, int64_t>;

  struct KernelArguments {
    ProblemShape shape;
    const ElementQ* Q;
    StrideQ dQ;
    const ElementK* K;
    StrideK dK;
    const ElementV* V;
    StrideV dV;
    ElementO* O;
    StrideO dO;
    const ElementScaleV* ScaleV;
    StrideScaleV dScaleV;
    int q_scale_nblk;
    int k_scale_nblk;
    int scale_v_groups;
  };
  using KernelParams = KernelArguments;

  struct Arguments {
    KernelArguments kernel{};
    MainloopArguments mainloop{};
    EpilogueArguments epilogue{};
    KernelHardwareInfo hw_info{};
  };

  struct Params {
    KernelParams kernel;
    MainloopParams mainloop;
    EpilogueParams epilogue;
    TileSchedulerParams scheduler;
  };

  static Params to_underlying_arguments(Arguments const& args, void* workspace) {
    return {args.kernel, CollectiveMainloop::to_underlying_arguments(args.mainloop, workspace),
            CollectiveEpilogue::to_underlying_arguments(args.epilogue, workspace),
            TileScheduler::to_underlying_arguments(args.kernel.shape, args.hw_info, TileShapeO{})};
  }

  static bool can_implement(Arguments const& args) {
    return CollectiveMainloop::can_implement(args.mainloop) &&
           CollectiveEpilogue::can_implement(args.epilogue);
  }

  static int get_workspace_size(Arguments const&) { return 0; }

  static cutlass::Status initialize_workspace(Arguments const&, void* = nullptr,
                                              cudaStream_t = nullptr,
                                              CudaHostAdapter* = nullptr) {
    return Status::kSuccess;
  }

  static dim3 get_grid_shape(Params const& params) {
    return TileScheduler::template get_grid_shape<SGPerWG::value>(params.scheduler);
  }

  static dim3 get_block_shape() { return dim3(SGPerWG::value * intel::sg_size, 1, 1); }

  CUTLASS_DEVICE
  void operator()(Params const& params, char* smem_buf) {
    using namespace sycl::ext::oneapi::this_work_item;

    SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(smem_buf);

    auto& p = params.kernel;
    ProblemShape const& s = p.shape;
    const int head_group_q = s.num_heads_q / s.num_heads_kv;
    const int thr_id = int(ThreadIdxX());
    const int q_sg_tile = get<0>(shape_div(TileShapeQK{}, shape(SubgroupLayoutQK{})));

    auto cS = make_identity_tensor(take<0, 2>(TiledMMAQK{}.tile_mnk()));
    auto tScS = TiledMMAQK{}.get_slice(thr_id).partition_C(cS);
    auto q_offset_wi = get<0>(tScS(0));
    auto q_offset_sg = group_broadcast(get_sub_group(), q_offset_wi, 0);

    TileScheduler tile_scheduler{params.scheduler};

    CUTLASS_PRAGMA_NO_UNROLL
    for (; tile_scheduler.is_valid(); ++tile_scheduler) {
      auto [blk_q, blk_v, head_q, idx_b] = tile_scheduler.get_block_coord();
      auto blk_qv = make_coord(blk_q, blk_v);
      const int head = head_q / head_group_q;

      const int seq_len_qo = s.seq_len_qo;
      const int seq_len_kv = s.seq_len_kv;
      if (blk_q * get<0>(TileShapeQK{}) >= seq_len_qo) continue;

      const int offset = cute::min(seq_len_qo, seq_len_kv);
      const int discard_seq_coord = seq_len_qo - offset;
      const int full_tile_offset = seq_len_kv - offset;
      const int seq_coord = cute::min(seq_len_qo, blk_q * get<0>(TileShapeQK{}) + q_offset_sg);

      if (CollectiveMainloop::CausalMask && seq_coord < discard_seq_coord) continue;
      const int seq_len_new = CollectiveMainloop::CausalMask
                                  ? full_tile_offset +
                                        cute::min(seq_len_kv, seq_coord - discard_seq_coord) +
                                        q_sg_tile
                                  : seq_len_kv;
      const int k_blocks = cute::ceil_div(seq_len_new, get<1>(TileShapeQK{}));

      const float* scaleQ = static_cast<const float*>(params.mainloop.qscale) +
                            (int64_t(idx_b) * s.num_heads_q + head_q) * p.q_scale_nblk;
      const float* scaleK = static_cast<const float*>(params.mainloop.kscale) +
                            (int64_t(idx_b) * s.num_heads_kv + head) * p.k_scale_nblk;

      auto shape_scale_V =
          make_shape(s.head_size_vo, p.scale_v_groups, s.num_heads_kv, s.batch);

      // Offsets use the physical (padded) head/batch pitches from the runner:
      // the payloads are padded to whole tiles even though the logical shapes
      // stay unpadded.
      auto dcQ = const_cast<ElementQ*>(p.Q) + int64_t(idx_b) * int64_t(get<3>(p.dQ)) +
                 int64_t(head_q) * int64_t(get<2>(p.dQ));
      auto dcK = const_cast<ElementK*>(p.K) + int64_t(idx_b) * int64_t(get<3>(p.dK)) +
                 int64_t(head) * int64_t(get<2>(p.dK));
      auto dcV = const_cast<ElementV*>(p.V) + int64_t(idx_b) * int64_t(get<3>(p.dV)) +
                 int64_t(head) * int64_t(get<2>(p.dV));
      auto ptrO = p.O + int64_t(idx_b) * int64_t(get<3>(p.dO)) +
                  int64_t(head_q) * int64_t(get<2>(p.dO));

      // The tile pitches inside a head are formed in 64-bit: the mainloop's
      // TensorQ/K/V now carry int64_t strides (matching the launcher's 64-bit
      // outer pitches), so an int here would not convert.
      Tensor Q = make_tensor(make_gmem_ptr(dcQ),
                             make_layout(make_shape(seq_len_qo, s.head_size_qk),
                                         make_stride(int64_t(s.head_size_qk), _1{})));
      Tensor K = make_tensor(make_gmem_ptr(dcK),
                             make_layout(make_shape(seq_len_kv, s.head_size_qk),
                                         make_stride(int64_t(s.head_size_qk), _1{})));
      Tensor V = make_tensor(make_gmem_ptr(dcV),
                             make_layout(make_shape(s.head_size_vo, seq_len_kv),
                                         make_stride(_1{}, int64_t(s.head_size_vo))));
      // O's pitch comes from dO, not from head_size_vo. The epilogue writes
      // through this layout, so honoring dO is what lets an NHD caller get its
      // [B, S, H, D] buffer filled directly -- with the hardcoded
      // (head_size_vo, 1) stride, NHD output was silently written HND.
      Tensor O = make_tensor(make_gmem_ptr(ptrO),
                             make_layout(make_shape(seq_len_qo, s.head_size_vo),
                                         make_stride(get<0>(p.dO), get<1>(p.dO))));
      Tensor ScaleV = make_tensor(make_gmem_ptr(const_cast<ElementScaleV*>(p.ScaleV)),
                                  make_layout(shape_scale_V, p.dScaleV));

      FragA tArA;
      FragARow tA_max;
      FragSPartialRow tA_sum;

      CollectiveMainloop mainloop(params.mainloop, shared_storage.mainloop);
      mainloop(Q, K, V, ScaleV(_, _, head, idx_b), tArA, tA_max, tA_sum, blk_qv, 0, k_blocks,
               k_blocks, thr_id, seq_len_new, scaleQ, scaleK, full_tile_offset,
               discard_seq_coord);

      CollectiveEpilogue epilogue{params.epilogue, shared_storage.epilogue};
      epilogue(O, tArA, tA_max, tA_sum, blk_qv, thr_id, head_q, idx_b);
    }
  }
};

}  // namespace cutlass::fmha::kernel
