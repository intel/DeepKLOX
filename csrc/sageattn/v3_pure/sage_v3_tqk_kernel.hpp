// Copyright (C) 2026 Intel Corporation, All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Forward kernel and tile scheduler of the transposed-QK dense Sage V3 FMHA
// (sage_v3_tqk_mainloop.hpp): batch 1, no GQA, non-causal, one work-group per
// tile, quantized Q / K / V with UE8M0 group scales.
#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/kernel_hardware_info.hpp"

#include "sage_v3_tqk_epilogue.hpp"
#include "sageattn_v3_pure_kernel.hpp" // PureFMHAProblemShape

namespace cutlass::fmha::kernel {

using namespace cute;

// Tile scheduler of the dense pure FMHA (batch 1, no GQA), one work-group per
// tile. Tiles run in groups of `group` heads, Q-tile-major inside a group (Q
// tiles last first), so a wave spreads over several heads' K/V instead of many
// work-groups reading the same panels, while the group's K/V stays resident in
// the LLC. The group holds as many heads as fit kGroupKVBytes of quantized
// K/V; below kMinGroup heads the order stays head-major.
struct TqkGroupedTileScheduler {
  static constexpr double kGroupKVBytes = 8.0 * 1024 * 1024;
  static constexpr int kKVBytesPerRow = 136; // E2M1 K + V codes + UE8M0 scales
  static constexpr int kMinGroup = 4;
  // All heads' quantized K/V fit the last-level cache: one group, so the WGs
  // in flight store whole rows of an NHD output.
  static constexpr double kAllHeadsKVBytes = 16.0 * 1024 * 1024;

  struct Params {
    dim3 grid;
    int q_tiles;
    int heads;
    int group;
  };
  Params params;
  bool valid_ = true;

  CUTLASS_DEVICE
  TqkGroupedTileScheduler(Params const &p) : params(p) {}

  template <class ProblemShape, class TileShape>
  static Params to_underlying_arguments(ProblemShape const &shape,
                                        KernelHardwareInfo,
                                        TileShape const &tile_shape) {
    int const q_tiles =
        cute::ceil_div(int(shape.seq_len_qo), int(cute::get<0>(tile_shape)));
    int const heads = shape.num_heads_q;
    double const kv_bytes = double(shape.seq_len_kv) * kKVBytesPerRow;
    int group = int(cute::min(double(heads), kGroupKVBytes / kv_bytes));
    if (group < kMinGroup)
      group = 1;
    if (heads * kv_bytes <= kAllHeadsKVBytes)
      group = heads;
    return {dim3(q_tiles * heads, 1, 1), q_tiles, heads, group};
  }

  template <int Num_SGs> static dim3 get_grid_shape(Params const &params) {
    return params.grid;
  }

  CUTLASS_DEVICE bool is_valid() const { return valid_; }

  CUTLASS_DEVICE auto get_block_coord() const {
    int const tile = int(BlockIdxX());
    int const g = params.group;
    int const base = tile / (g * params.q_tiles) * g;
    int const r = tile - base * params.q_tiles;
    int const gc = cute::min(g, params.heads - base);
    int const qt = r / gc;
    return cute::make_coord(params.q_tiles - 1 - qt, 0, base + (r - qt * gc),
                            0);
  }

  CUTLASS_DEVICE int divide_head_group(int head_q) const { return head_q; }

  CUTLASS_DEVICE TqkGroupedTileScheduler &operator++() {
    valid_ = false;
    return *this;
  }
};

template <class ProblemShape_, class CollectiveMainloop_,
          class CollectiveEpilogue_, class TileScheduler_>
class TqkXeFMHAFwdKernel {

public:
  using ProblemShape = ProblemShape_;
  using CollectiveMainloop = CollectiveMainloop_;
  using MainloopArguments = typename CollectiveMainloop::Arguments;
  using MainloopParams = typename CollectiveMainloop::Params;

  using TileShapeQK = typename CollectiveMainloop::TileShapeQK;
  using ElementQ = typename CollectiveMainloop::TensorQ::element_type;
  using ElementK = typename CollectiveMainloop::TensorK::element_type;
  using ElementV = typename CollectiveMainloop::TensorV::element_type;
  using ElementScale = typename CollectiveMainloop::TensorScaleQ::element_type;
  using StrideScaleQ =
      decltype(stride(typename CollectiveMainloop::TensorScaleQ{}));
  using StrideScaleK =
      decltype(stride(typename CollectiveMainloop::TensorScaleK{}));
  using StrideScaleV =
      decltype(stride(typename CollectiveMainloop::TensorScaleV{}));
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
  using ElementO = typename CollectiveEpilogue::TensorO::element_type;
  using StrideO = decltype(stride(typename CollectiveEpilogue::TensorO{}));

  using MainloopSharedStorage = typename CollectiveMainloop::SharedStorage;
  using EpilogueSharedStorage = typename CollectiveEpilogue::SharedStorage;
  union SharedStorage {
    MainloopSharedStorage mainloop;
    EpilogueSharedStorage epilogue;
  };

  static constexpr int SharedStorageSize =
      is_empty_v<SharedStorage> ? size_t(0) : sizeof(SharedStorage);

  // Operands are the padded HND grids the quantizers write: Q [Sq, D], K / V^T
  // panels, per-head strides in elements.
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
    int group_size = 32;
  };

  struct Arguments {
    KernelArguments kernel{};
    MainloopArguments mainloop{};
    EpilogueArguments epilogue{};
    KernelHardwareInfo hw_info{};
  };

  struct Params {
    KernelArguments kernel;
    MainloopParams mainloop;
    EpilogueParams epilogue;
    TileSchedulerParams scheduler;
  };

  static Params to_underlying_arguments(Arguments const &args,
                                        void *workspace) {
    return {
        args.kernel,
        CollectiveMainloop::to_underlying_arguments(args.mainloop, workspace),
        CollectiveEpilogue::to_underlying_arguments(args.epilogue, workspace),
        TileScheduler::to_underlying_arguments(args.kernel.shape, args.hw_info,
                                               TileShapeO{})};
  }

  static bool can_implement(Arguments const &args) {
    return CollectiveMainloop::can_implement(args.mainloop) &&
           CollectiveEpilogue::can_implement(args.epilogue);
  }

  static dim3 get_grid_shape(Params const &params) {
    return TileScheduler::template get_grid_shape<SGPerWG::value>(
        params.scheduler);
  }

  static dim3 get_block_shape() {
    return dim3(SGPerWG::value * intel::sg_size, 1, 1);
  }

  CUTLASS_DEVICE
  void operator()(Params const &params, char *smem_buf) {
    using namespace sycl::ext::oneapi::this_work_item;

    SharedStorage &shared_storage =
        *reinterpret_cast<SharedStorage *>(smem_buf);

    auto &p = params.kernel;
    ProblemShape const &s = p.shape;
    TileScheduler tile_scheduler{params.scheduler};

    // FoldPass 1 lists each sub-group whose scores left the folded window
    // under its head (fold_list[head][i] = Q block * SGPerWG + sub-group, i <
    // fold_count[head]). FoldPass 2 (Q quantized without the fold multiplier,
    // the same grid) recomputes them: the work-group of tile (q block i, head
    // h) in the tile scheduler's order takes the entries i * SGPerWG.. of head
    // h, one per sub-group; the sub-groups past the last entry repeat one of
    // the work-group's entries without storing it, so that the whole
    // work-group issues its prefetches.
    constexpr int kFoldPass = CollectiveMainloop::FoldPass;
    int thr_id = int(ThreadIdxX());
    [[maybe_unused]] int fold_q_block = 0, fold_head = 0;
    [[maybe_unused]] bool fold_repeat = false;
    if constexpr (kFoldPass == 2) {
      auto const slot_block = tile_scheduler.get_block_coord();
      int const first = int(get<0>(slot_block)) * SGPerWG::value;
      fold_head = int(get<2>(slot_block));
      int const count = params.mainloop.fold_count[fold_head];
      if (first >= count)
        return;
      int slot = first + thr_id / intel::sg_size;
      fold_repeat = slot >= count;
      if (fold_repeat)
        slot = first + (slot - first) % (count - first);
      int const e =
          params.mainloop
              .fold_list[int64_t(fold_head) * params.scheduler.q_tiles *
                             SGPerWG::value +
                         slot];
      fold_q_block = e / SGPerWG::value;
      thr_id = (e % SGPerWG::value) * intel::sg_size + thr_id % intel::sg_size;
    }
    // FoldPass 1: a head the fold pre-pass flagged is computed by FoldPass 2
    // only (its sub-groups are listed already). Work-group uniform; the
    // barrier ahead of the check keeps pass 1 at its speed.
    if constexpr (kFoldPass == 1) {
      sycl::group_barrier(get_work_group<3>());
      if (params.mainloop
              .fold_skip[int(get<2>(tile_scheduler.get_block_coord()))])
        return;
    }
    CUTLASS_PRAGMA_NO_UNROLL
    for (; tile_scheduler.is_valid(); ++tile_scheduler) {
      auto coord = tile_scheduler.get_block_coord();
      if constexpr (kFoldPass == 2)
        coord = make_coord(fold_q_block, 0, fold_head, 0);
      auto [blk_q, blk_v, head_q, idx_b] = coord; // (Q,V,h,b)
      auto blk_qv = make_coord(blk_q, blk_v);
      int const seq_len_qo = s.seq_len_qo;
      int const seq_len = s.seq_len_kv;
      if (blk_q * get<0>(TileShapeQK{}) >= seq_len_qo)
        continue;

      // The quantizers write K / V and their scales into storage padded to a
      // whole K panel; the mainloop loads whole panels, so the K / V extents
      // are rounded up to the panel count. The logical seq_len still masks the
      // last panel's scores.
      int const k_blocks = cute::ceil_div(seq_len, get<1>(TileShapeQK{}));
      int const kv_extent = k_blocks * get<1>(TileShapeQK{});

      auto shape_Q = make_shape(seq_len_qo, s.head_size_qk, 1, 1);
      auto shape_K = make_shape(kv_extent, s.head_size_qk, 1, 1);
      auto shape_V = make_shape(s.head_size_vo, kv_extent, 1, 1);
      auto shape_O = make_shape(seq_len_qo, s.head_size_vo, 1, 1);

      // Q / K / V are byte tensors of packed 4-bit elements: select the head by
      // an explicit byte offset.
      auto dcQ = const_cast<ElementQ *>(reinterpret_cast<ElementQ const *>(
          reinterpret_cast<uint8_t const *>(p.Q) +
          int64_t(head_q) * int64_t(get<2>(p.dQ)) * sizeof_bits_v<ElementQ> /
              8));
      auto dcK = const_cast<ElementK *>(reinterpret_cast<ElementK const *>(
          reinterpret_cast<uint8_t const *>(p.K) +
          int64_t(head_q) * int64_t(get<2>(p.dK)) * sizeof_bits_v<ElementK> /
              8));
      auto dcV = const_cast<ElementV *>(reinterpret_cast<ElementV const *>(
          reinterpret_cast<uint8_t const *>(p.V) +
          int64_t(head_q) * int64_t(get<2>(p.dV)) * sizeof_bits_v<ElementV> /
              8));
      auto ptrO = p.O + int64_t(head_q) * int64_t(get<2>(p.dO));

      Tensor Q = make_tensor(make_gmem_ptr(dcQ), make_layout(shape_Q, p.dQ));
      Tensor K = make_tensor(make_gmem_ptr(dcK), make_layout(shape_K, p.dK));
      Tensor V = make_tensor(make_gmem_ptr(dcV), make_layout(shape_V, p.dV));
      Tensor O = make_tensor(make_gmem_ptr(ptrO), make_layout(shape_O, p.dO));

      FragA tArA;
      FragARow tA_max;
      FragSPartialRow tA_sum;

      CollectiveEpilogue epilogue{params.epilogue, shared_storage.epilogue};
      auto O_head = O(_, _, 0, 0);
      bool const direct_o = epilogue.can_store_rows(O_head) && !fold_repeat;
      cutlass::fmha::collective::TqkMainloopHook<CollectiveEpilogue,
                                                 decltype(O_head)>
          panel_hook{&epilogue, O_head, direct_o};

      CollectiveMainloop mainloop(params.mainloop, shared_storage.mainloop);
      auto scale_q = cute::ceil_div(s.head_size_qk, p.group_size);
      auto scale_k = cute::ceil_div(s.head_size_qk, p.group_size);
      int const scale_v = cute::ceil_div(kv_extent, p.group_size);
      auto shape_scale_Q = make_shape(seq_len_qo, scale_q, 1, 1);
      auto shape_scale_K = make_shape(kv_extent, scale_k, 1, 1);
      auto shape_scale_V = make_shape(s.head_size_vo, scale_v, 1, 1);

      auto dcScaleQ =
          const_cast<ElementScale *>(p.scaleQ + head_q * get<2>(p.dScaleQ));
      auto dcScaleK =
          const_cast<ElementScale *>(p.scaleK + head_q * get<2>(p.dScaleK));
      auto dcScaleV =
          const_cast<ElementScale *>(p.scaleV + head_q * get<2>(p.dScaleV));
      Tensor ScaleQ = make_tensor(make_gmem_ptr(dcScaleQ),
                                  make_layout(shape_scale_Q, p.dScaleQ));
      Tensor ScaleK = make_tensor(make_gmem_ptr(dcScaleK),
                                  make_layout(shape_scale_K, p.dScaleK));
      Tensor ScaleV = make_tensor(make_gmem_ptr(dcScaleV),
                                  make_layout(shape_scale_V, p.dScaleV));

#define TQK_MAINLOOP_ARGS                                                      \
  Q(_, _, 0, 0), K(_, _, 0, 0), V(_, _, 0, 0), tArA, tA_max, tA_sum, blk_qv,   \
      k_blocks, thr_id, seq_len, ScaleQ(_, _, 0, 0), ScaleK(_, _, 0, 0),       \
      ScaleV(_, _, 0, 0), panel_hook
      bool run_epilogue = !direct_o && !fold_repeat;
      if constexpr (CollectiveMainloop::Fold) {
        if (mainloop.template operator()<1>(TQK_MAINLOOP_ARGS)) {
          run_epilogue = false;
          if (thr_id % intel::sg_size == 0) {
            sycl::atomic_ref<int, sycl::memory_order::relaxed,
                             sycl::memory_scope::device,
                             sycl::access::address_space::global_space>
                count(params.mainloop.fold_count[head_q]),
                listed(params.mainloop.fold_count[s.num_heads_q + head_q]);
            params.mainloop
                .fold_list[int64_t(head_q) * params.scheduler.q_tiles *
                               SGPerWG::value +
                           count.fetch_add(1)] =
                blk_q * SGPerWG::value + thr_id / intel::sg_size;
            listed.fetch_add(1);
          }
        }
      } else {
        mainloop(TQK_MAINLOOP_ARGS);
      }
#undef TQK_MAINLOOP_ARGS
      if constexpr (!is_empty_v<MainloopSharedStorage> &&
                    !is_empty_v<EpilogueSharedStorage>) {
        sycl::group_barrier(get_work_group<3>());
      }

      // The mainloop has stored O itself when direct_o.
      if (run_epilogue) {
        epilogue(O(_, _, 0, 0), tArA, tA_max, tA_sum, blk_qv, thr_id, head_q,
                 idx_b);
      }
    }
  }
};

} // namespace cutlass::fmha::kernel
