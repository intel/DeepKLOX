/***************************************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
/*! \file
    \brief The MoE greedy grouped-GEMM kernel: the tile scheduler's loop, the expert's tensors,
           and one mainloop call per tile, picked by the tile's id.
*/
#pragma once

#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/layout/matrix.h"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/collective/greedy_tile_scheduler.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/collective/moe_b_operand.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/collective/moe_mainloop.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/collective/moe_dtype_mma.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/collective/moe_store_epilogue.hpp"
#include <cute/util/compat.hpp>

#pragma clang diagnostic ignored "-Wpass-failed"
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

namespace deepklox::moe::kernel {
using namespace cute;

// Operand-layout tensor builder. B inverts A/D because it is stored (N,K) with operand shape
// KxN. A/D: Row->(c,1), Col->(1,r); B: Row->(1,r), Col->(c,1).
template <class T, class Layout, bool IsBOperand = false>
CUTE_DEVICE auto make_greedy_tensor(T *ptr, int r, int c) {
  auto shape = make_shape(r, c);
  constexpr bool is_row = cute::is_same_v<Layout, cutlass::layout::RowMajor>;
  constexpr bool unit_first = IsBOperand ? is_row : !is_row;
  if constexpr (cute::is_subbyte_v<T>) {
    // Sub-byte types (mxfp4) need const pointers for 2D block loads.
    auto const_ptr = const_cast<T const *>(ptr);
    if constexpr (unit_first)
      return make_tensor(make_gmem_ptr(const_ptr),
                         make_layout(shape, make_stride(_1{}, r)));
    else
      return make_tensor(make_gmem_ptr(const_ptr),
                         make_layout(shape, make_stride(c, _1{})));
  } else {
    if constexpr (unit_first)
      return make_tensor(make_gmem_ptr<T>(ptr),
                         make_layout(shape, make_stride(_1{}, r)));
    else
      return make_tensor(make_gmem_ptr<T>(ptr),
                         make_layout(shape, make_stride(c, _1{})));
  }
}

// A bucket as a compile-time value: the kernel's switch hands it to its run.
// A GmemTiledCopyD wrapped in MoeTinyExpertDefaultStore: tiny-expert tiles store D with the
// default cache policy, every other tile with Base.
template <class Base> struct MoeTinyExpertDefaultStore {};
template <class CopyD, bool kTiny> struct MoeTileCopyD { using type = CopyD; };
template <class Base, bool kTiny> struct MoeTileCopyD<MoeTinyExpertDefaultStore<Base>, kTiny> {
  using type = std::conditional_t<kTiny, cute::C<cute::XeStoreCachePolicy::kDefault>, Base>;
};

template <TileId Id>
using GreedyBucket = std::integral_constant<TileId, Id>;

///////////////////////////////////////////////////////////////////////////////
// The greedy MoE GEMM. KKind: the kernel variant (GreedyKind). Mainloop: MoePlainMainloop or
// MoeScaledMainloop. DeferStore: the host's D store policy (MoeStorePolicy: enabled, in_place,
// scales_ahead, peel_first_ktile). WorkStealing: the atomic tile handout (All only). Tiles: the
// launch's GreedyTiles. weights_k: B's K as stored (stored_b_k(K)). M_uniform: the shared M of a
// uniform-M launch. kBias adds the [num_experts, N] Bias (MoeBias: fp32, bf16 or fp16) to
// every output in the fp32 epilogue; without it Bias is not read. MoeSiluMxQuantActivation
// stores D MX quantized to quant_args (MoeGateUpQuantArgs). The element types come from
// the pointers.
template <GreedyKind KKind, bool NoMid, int32_t TallMidM, bool WorkStealing, bool kBias, class Mainloop, class DeferStore,
          class GmemTiledCopyA, class GmemTiledCopyB, class GmemTiledCopyD,
          class LayoutA, class LayoutB, class LayoutD, class Tiles, class Activation = MoeNoActivation,
          typename ElementA, typename ElementB, typename ElementS, typename ElementD>
CUTE_DEVICE void
MoEGEMMGreedy(const ElementA *Activations, const ElementB *Weights,
              const ElementS *ScalesA, const ElementS *ScalesB,
              ElementD *Outputs, const int32_t *M_per_expert,
              const int32_t num_experts, const int32_t N, const int32_t K,
              const int32_t weights_k, const int32_t GroupN, const int32_t GroupK,
              const int32_t M_uniform, const int32_t mid_max_m,
              const bool use_decode_plan, int32_t *scratch,
              const GreedyDivmods host_divmods, const GreedySchedule schedule,
              const bool fp16_scales,     // INT4 x INT8: see MoeScaleSource
              const MoeBias Bias = {}, const MoeGateUpQuantArgs quant_args = {}) {
  constexpr bool kScaled = !kMoePlainMainloop<Mainloop>;
  using Grid = GreedyGrid<KKind, NoMid, TallMidM, kGreedyEqualSplitFor<ElementA, ElementB>, Tiles>;
  // The Tiny kernel sizes the scale surfaces from the tiny tile (its BLK_N, BLK_K or SG layout
  // may differ from the large tile's, e.g. tiny N=256 SG_4x8 or BigK tiny K=256); every other
  // kernel from the large.
  using ScaleMma = typename Tiles::template Mma<KKind == GreedyKind::Tiny ? TileId::TinyExpertLargeBucket
                                                                         : TileId::NormalExpertLargeBucket>;
  using Scales = MoeLaunchScales<Mainloop, ScaleMma, ElementA, ElementS>;
  // Trust the host's FastDivmods for the scaled kernels only.
  using Scheduler = GreedyTileScheduler<Grid, WorkStealing, greedy_steals_with_decode_plan(kScaled),
                                        /*TrustHostDivmods=*/kScaled>;

  const Scales expert_scales(ScalesA, ScalesB, N, K, GroupN, GroupK, fp16_scales);
  Scheduler scheduler(M_per_expert, num_experts, N, K, M_uniform, mid_max_m, use_decode_plan, scratch,
                      host_divmods, schedule, expert_scales.a_block);

  // The current expert's operands.
  auto make_A = [&](int64_t row_offset, int32_t rows) {
    const int64_t bytes = row_offset * K * static_cast<int64_t>(cute::sizeof_bits_v<ElementA>) / 8;
    return make_greedy_tensor<ElementA, LayoutA>(
        const_cast<ElementA *>(reinterpret_cast<const ElementA *>(
            reinterpret_cast<const uint8_t *>(Activations) + bytes)),
        rows, K);
  };
  auto make_B = [&](int64_t expert) {
    const int64_t bytes = expert * weights_k * N * static_cast<int64_t>(cute::sizeof_bits_v<ElementB>) / 8;
    return make_greedy_tensor<ElementB, LayoutB, /*IsBOperand=*/true>(
        const_cast<ElementB *>(reinterpret_cast<const ElementB *>(
            reinterpret_cast<const uint8_t *>(Weights) + bytes)),
        N, weights_k);
  };
  // Gate/up (Activation): D = activation(gate, up) is N/2 wide; the schedule tiles the GEMM's N.
  constexpr bool kGateUp = kMoeGateUp<Activation>;
  // Which scales gate/up takes (none, or any kind but fp8_block) is moe_mainloop's static_assert.
  static_assert(!kGateUp || (!kBias && !DeferStore::enabled && !DeferStore::in_place),
                "gate/up: no bias, store policy 0 (MoeDeferStoreOff)");
  const int32_t output_n = kGateUp ? N / 2 : N;
  auto make_D = [&](int64_t row_offset, int32_t rows) {
    return make_greedy_tensor<ElementD, LayoutD>(Outputs + row_offset * output_n, rows, output_n);
  };
  // Only to give A / B / D / scales their types before the tile loop: current_expert_ starts at
  // -1 (GreedyTileScheduler), so the first tile's work.expert_changed is always true and these
  // get overwritten, for the real expert and row offset, before anything reads them.
  auto A = make_A(0, M_uniform);
  auto B = make_B(0);
  auto D = make_D(0, M_uniform);
  auto scales = expert_scales.operands(0, 0, M_uniform, 0);
  cute::conditional_t<kBias, MoeBias, MoeNoBias> bias{};
  MoeGateUpQuant quant{};
  if constexpr (kMoeQuantOut<Activation> && Tiles::kQuantStageWords > 0) {
    quant.stage = reinterpret_cast<float *>(
        scratch + greedy_quant_stage_offset(greedy_scratch_words(
                      num_experts, use_decode_plan, use_decode_plan && schedule.mix_hot_rows > 0, WorkStealing)));
  }
  // A bias kernel stores D after its epilogue, where the bias is added: the host runs it as
  // MoeDeferStoreOff (select_kernel, launch_kernel_kind).
  static_assert(!kBias || (!DeferStore::enabled && !DeferStore::in_place && !DeferStore::scales_ahead),
                "a bias kernel runs D store policy 0 as MoeDeferStoreOff");

  // Deferred D store, Normal kernels only: every tile accumulates in one shared storage, so the
  // large tile's accumulator stays parked across the tile boundary without a second live
  // accumulator. The next large tile stores it as it starts; a tile of any other height flushes
  // it first.
  constexpr bool kDeferLargeTile = DeferStore::enabled && KKind == GreedyKind::Normal;
  cute::conditional_t<kDeferLargeTile,
                      MoeDeferredStore<decltype(D), DeferStore,
                                       typename Tiles::template Mma<TileId::NormalExpertLargeBucket>,
                                       typename Tiles::template Mma<TileId::NormalExpertMediumBucket>,
                                       typename Tiles::template Mma<TileId::NormalExpertSmallBucket>,
                                       typename Tiles::template Mma<TileId::TinyExpertSmallBucket>>,
                      MoeNoDefer>
      store{};

  for (GreedyWork work = scheduler.initial_work(); work.valid; work = scheduler.next_work()) {
    if (work.expert_changed) {
      A = make_A(work.row_offset, work.rows);
      B = make_B(work.expert);
      D = make_D(work.row_offset, work.rows);
      scales = expert_scales.operands(work.expert, work.scale_a_offset, work.rows, work.row_offset);
      if constexpr (kBias) {
        bias = Bias.row(work.expert, N);
      }
      if constexpr (kMoeQuantOut<Activation>) {
        quant.select_expert<ElementA>(quant_args, num_experts, work.expert, work.row_offset, output_n);
      }
    }

    const auto tile_coord = make_coord(work.m_offset, work.n_tile, _, 0);
    // One tile of a bucket, with that bucket's MMA. Only the large normal tile defers its store.
    auto run = [&](auto bucket) {
      constexpr TileId kId = decltype(bucket)::value;
      using TileMma = typename Tiles::template Mma<kId>;
      using TileCopyD = typename MoeTileCopyD<
          GmemTiledCopyD, kId == TileId::TinyExpertTinyBucket || kId == TileId::TinyExpertSmallBucket ||
                              kId == TileId::TinyExpertMediumBucket || kId == TileId::TinyExpertLargeBucket ||
                              kId == TileId::TinyExpertHugeBucket>::type;
      // Tested by MMA TYPE, not kId: a NarrowN / SmallK Config's floor (TinyExpertSmallBucket) is
      // the same Mma as its NormalExpertSmallBucket twin, so a kId test would wrongly deny the
      // floor tile the policy its twin gets.
      constexpr bool kPolicyTile =
          KKind == GreedyKind::Tiny || KKind == GreedyKind::Mid ||
          (KKind == GreedyKind::Normal &&
           (cute::is_same_v<TileMma, typename Tiles::template Mma<TileId::NormalExpertLargeBucket>> ||
            cute::is_same_v<TileMma, typename Tiles::template Mma<TileId::NormalExpertMediumBucket>> ||
            cute::is_same_v<TileMma, typename Tiles::template Mma<TileId::NormalExpertSmallBucket>>));
      constexpr bool kDefer = kDeferLargeTile && kId == TileId::NormalExpertLargeBucket;
      using TilePolicy = MoeTilePolicy<kPolicyTile && DeferStore::in_place,
                                       kPolicyTile && DeferStore::scales_ahead, kDefer>;
      if constexpr (Grid::template kRuns<kId>) {
        // bf16 / fp16, mxfp4 and W4A8 tiny tiles read a full tile of A rows (clamped to A),
        // the rows past the expert's discarded by the D store.
        constexpr bool kFullTileA =
            (!kScaled || cute::is_same_v<ElementA, cutlass::float_e2m1_t> ||
             cute::is_same_v<ElementB, cutlass::float_e2m1_t>) &&
            (kId == TileId::TinyExpertTinyBucket || kId == TileId::TinyExpertSmallBucket ||
             kId == TileId::TinyExpertMediumBucket || kId == TileId::TinyExpertLargeBucket ||
             kId == TileId::TinyExpertHugeBucket);
        if constexpr (kFullTileA) {
          constexpr int32_t kTileM = MoeTileShape<TileMma>::BLK_M;
          const int32_t a_rows =
              cute::min(work.m_offset + kTileM, schedule.a_rows - static_cast<int32_t>(work.row_offset));
          if (a_rows > work.rows) {
            moe_mainloop<GmemTiledCopyA, GmemTiledCopyB, TileCopyD, Mainloop, TilePolicy, Activation>(
                make_A(work.row_offset, a_rows), B, scales, D, tile_coord, TileMma{}, store, bias,
                schedule.store_spins, {}, quant);
            return;
          }
        }
        moe_mainloop<GmemTiledCopyA, GmemTiledCopyB, TileCopyD, Mainloop, TilePolicy, Activation>(
            A, B, scales, D, tile_coord, TileMma{}, store, bias, schedule.store_spins, {}, quant);
      }
    };

    if constexpr (kDeferLargeTile) {
      if (work.tile_id != TileId::NormalExpertLargeBucket) {
        store.template flush<typename MoeTileCopyD<GmemTiledCopyD, false>::type>(typename Tiles::template Mma<TileId::NormalExpertLargeBucket>{});
      }
    }
    // A kernel compiles only the buckets it can run (Grid::kRuns); the other ids never occur in it.
    switch (work.tile_id) {
    case TileId::TinyExpertTinyBucket:     run(GreedyBucket<TileId::TinyExpertTinyBucket>{}); break;
    case TileId::TinyExpertSmallBucket:    run(GreedyBucket<TileId::TinyExpertSmallBucket>{}); break;
    case TileId::TinyExpertMediumBucket:   run(GreedyBucket<TileId::TinyExpertMediumBucket>{}); break;
    case TileId::TinyExpertLargeBucket:    run(GreedyBucket<TileId::TinyExpertLargeBucket>{}); break;
    case TileId::TinyExpertHugeBucket:     run(GreedyBucket<TileId::TinyExpertHugeBucket>{}); break;
    case TileId::MidExpertLargeBucket:     run(GreedyBucket<TileId::MidExpertLargeBucket>{}); break;
    case TileId::MidExpertMediumBucket:    run(GreedyBucket<TileId::MidExpertMediumBucket>{}); break;
    case TileId::MidExpertSmallBucket:     run(GreedyBucket<TileId::MidExpertSmallBucket>{}); break;
    case TileId::NormalExpertLargeBucket:  run(GreedyBucket<TileId::NormalExpertLargeBucket>{}); break;
    case TileId::NormalExpertMediumBucket: run(GreedyBucket<TileId::NormalExpertMediumBucket>{}); break;
    case TileId::NormalExpertSmallBucket:  run(GreedyBucket<TileId::NormalExpertSmallBucket>{}); break;
    }
  }
  scheduler.release_tile_counter();
  if constexpr (kDeferLargeTile) {   // the last parked tile
    store.template flush<typename MoeTileCopyD<GmemTiledCopyD, false>::type>(typename Tiles::template Mma<TileId::NormalExpertLargeBucket>{});
  }
}

} // namespace deepklox::moe::kernel
