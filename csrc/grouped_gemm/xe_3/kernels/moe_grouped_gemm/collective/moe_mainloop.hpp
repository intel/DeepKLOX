/***************************************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *this list of conditions and the following disclaimer.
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
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 *ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 *LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 *CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 *SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 *INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 *CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 *ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 *POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/
// The per-tile K loop of the MoE greedy kernel, for every dtype: moe_mainloop loads A
// (here), B (MoeBOperand) and the scales (make_moe_dtype_mma) per K-tile, runs the DPAS, and
// stores D (moe_store_epilogue.hpp).
#pragma once

#include <type_traits>

#include <sycl/sycl.hpp>

#include <cute/tensor.hpp>

#include "cutlass/cutlass.h"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/collective/moe_activation.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/collective/moe_b_operand.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/collective/moe_dtype_mma.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/collective/moe_store_epilogue.hpp"

namespace deepklox::moe::kernel {

using namespace cute;

// ---------------------------------------------------------------------------
// Kernel configuration.

// Every tile prefetches A and B this many K-tiles ahead, except the mxfp4 BigK tiles.
inline constexpr int kMoeBasePrefetchDistance = 2;

// The BigK tiles' BLK_K: the only tiles with this K (mxfp4 BigK tiny-expert tiles).
inline constexpr int kMoeBigKBlockK = 256;

// bf16: no scales. PrefetchDistance: K-tiles prefetched ahead (the decode kernel's tiles take
// 1 or 4, xe_moe_gemm_decode.hpp).
template <int PrefetchDistance = kMoeBasePrefetchDistance>
struct MoePlainMainloop {
  static constexpr int kGroupN = 0;
  static constexpr int kGroupK = 0;
  static constexpr bool kBlockFp8 = false;
  static constexpr int prefetch_distance(int) { return PrefetchDistance; }
};

// Scaled dtypes. GroupK == 0 is the tensor scale; BlockFp8 the fp32 block scale (and
// INT4 x INT8); otherwise MX block scales. The mxfp4 BigK tiny-expert tiles (BLK_K =
// kMoeBigKBlockK, the only K = kMoeBigKBlockK tiles) take BigKPrefetchDistance, 0 or 2,
// picked host-side; 0 also turns off the in-loop prefetch. Every other tile takes
// PrefetchDistance.
template <int GroupN, int GroupK, bool BlockFp8, int BigKPrefetchDistance,
          int PrefetchDistance = kMoeBasePrefetchDistance>
struct MoeScaledMainloop {
  static constexpr int kGroupN = GroupN;
  static constexpr int kGroupK = GroupK;
  static constexpr bool kBlockFp8 = BlockFp8;
  static constexpr int prefetch_distance(int tile_k) {
    return tile_k == kMoeBigKBlockK ? BigKPrefetchDistance : PrefetchDistance;
  }
};

// Per-tile store policy, from the host's MoeStorePolicy: InPlace = the MX (mxfp4 / mxfp8) last
// K-tile writes bf16 D in place, ScalesAhead = MX scales prefetched one K-tile ahead, Defer =
// this tile parks its accumulator (MoeDeferredStore).
template <bool InPlace, bool ScalesAhead, bool Defer>
struct MoeTilePolicy {
  static constexpr bool kInPlace = InPlace;
  static constexpr bool kScalesAhead = ScalesAhead;
  static constexpr bool kDefer = Defer;
};
using MoeDefaultTilePolicy = MoeTilePolicy<false, false, false>;

// The tile's K loop split over Groups subgroup groups of the workgroup, each a full TiledMMA on
// an equal share of the K tiles (the K-tile count must divide by Groups); the groups' sums meet in
// `partials` (SLM, (Groups - 1) x the tile's accumulator floats) and group 0 stores D.
template <int Groups>
struct MoeKSplit {
  static constexpr int kGroups = Groups;
  float *partials = nullptr;
};
using MoeNoKSplit = MoeKSplit<1>;

// A TiledMMA wrapped in MoeNoKloopBarrier runs the K loop without the per-K-tile
// workgroup barrier (selected host-side, mxfp4_kloop_barrier, fp8_block_kloop_barrier); plain TiledMMAs keep it.
template <class TiledMMA> struct MoeNoKloopBarrier : TiledMMA {};
template <class T> inline constexpr bool kMoeNoKloopBarrier = false;
template <class T> inline constexpr bool kMoeNoKloopBarrier<MoeNoKloopBarrier<T>> = true;
template <class TiledMMA>
struct MoeOutputMmaFor<MoeNoKloopBarrier<TiledMMA>, true> : MoeOutputMmaFor<TiledMMA, true> {};

// ---------------------------------------------------------------------------
// Operand A. When the 2D load already leaves A in the MMA order, or in an order that only
// permutes values inside each work-item, the MMA reads the load registers directly and the
// reorder is skipped. The deferred tile's K-tile-0 peel needs this: otherwise IGC
// materialises the peeled tile's A reorder byte by byte.

// Work-item value map of a same-type subgroup reorder LoadFrag -> MmaFrag: MMA value -> load value.
template <class LoadFrag, class MmaFrag>
CUTE_HOST_DEVICE constexpr auto moe_value_map() {
  using SType = typename LoadFrag::element_type;
  using DType = typename MmaFrag::element_type;
  using SL = decltype(cute::detail::subbyte_sg_tv_swizzle<SType>(
      project_strides(cute::declval<LoadFrag>().tv_layout())));
  using DL = decltype(cute::detail::subbyte_sg_tv_swizzle<DType>(
      project_strides(cute::declval<MmaFrag>().tv_layout())));
  using SG = intel::_SGSize;
  constexpr int kValues = decltype(size(SL{}))::value / SG::value;
  using RL = decltype(coalesce(composition(right_inverse(SL{}), DL{})));   // dst idx -> src idx
  return layout<1>(composition(composition(Layout<Shape<SG, Int<kValues>>, Stride<_0, _1>>{}, RL{}),
                               Layout<Shape<_1, Int<kValues>>, Stride<_0, SG>>{}));
}

template <int SG, class Strides, int... I>
CUTE_HOST_DEVICE constexpr bool moe_lane_multiples(Strides, cute::int_sequence<I...>) {
  return ((int(get<I>(Strides{})) % SG == 0) && ...);
}

// True when the reorder only permutes values within each work-item (same type and size).
template <class LoadFrag, class MmaFrag>
CUTE_HOST_DEVICE constexpr bool moe_view_order() {
  using SType = typename LoadFrag::element_type;
  using DType = typename MmaFrag::element_type;
  if constexpr (!cute::is_same_v<SType, DType> ||
                decltype(size(cute::declval<LoadFrag>().layout()))::value !=
                    decltype(size(cute::declval<MmaFrag>().layout()))::value) {
    return false;
  } else {
    using SL = decltype(cute::detail::subbyte_sg_tv_swizzle<SType>(
        project_strides(cute::declval<LoadFrag>().tv_layout())));
    using DL = decltype(cute::detail::subbyte_sg_tv_swizzle<DType>(
        project_strides(cute::declval<MmaFrag>().tv_layout())));
    using SG = intel::_SGSize;
    if constexpr (!is_static_v<SL> || !is_static_v<DL> ||
                  decltype(size(SL{}))::value != decltype(size(DL{}))::value) {
      return false;
    } else {
      using RL = decltype(coalesce(composition(right_inverse(SL{}), DL{})));
      using Div = decltype(logical_divide(RL{}, Layout<SG>{}));             // (lane, value)
      using Lane = decltype(coalesce(layout<0>(Div{})));
      using Val = decltype(flatten(layout<1>(Div{})));
      using ValStrides = decltype(wrap(stride(Val{})));
      if constexpr (decltype(rank(Lane{}))::value != 1 ||
                    decltype(size(Lane{}))::value != SG::value) {
        return false;
      } else {
        return is_constant_v<1, decltype(stride<0>(Lane{}))> &&
               moe_lane_multiples<SG::value>(
                   ValStrides{}, make_int_sequence<cute::tuple_size<ValStrides>::value>{});
      }
    }
  }
}

template <class LoadFrag, class MmaFrag>
inline constexpr bool moe_needs_reorder_v =
    !moe_same_order<LoadFrag, MmaFrag>() && !moe_view_order<LoadFrag, MmaFrag>();

// The A operand the MMA reads: a view of the load registers, or the reordered MMA fragment.
template <class LoadFrag, class MmaFrag>
CUTE_DEVICE auto moe_mma_operand(LoadFrag &load, MmaFrag &mma_frag) {
  if constexpr (moe_same_order<LoadFrag, MmaFrag>()) {
    return make_tensor(load.data(), mma_frag.layout());
  } else if constexpr (moe_view_order<LoadFrag, MmaFrag>()) {
    return make_tensor(load.data(),
                       composition(moe_value_map<LoadFrag, MmaFrag>(), mma_frag.layout()));
  } else {
    return make_tensor(mma_frag.data(), mma_frag.layout());
  }
}

// ---------------------------------------------------------------------------
// One tile of the greedy schedule. blk_coord get<0> is the tile's M-row origin (m_off),
// not a tile index: the greedy split mixes tile heights per expert, so A and D are
// domain_offset by m_off and B is untouched. `scale_operands` is MoeExpertScales or
// MoeNoExpertScales; `store` is MoeNoDefer or the kernel's MoeDeferredStore; `bias` is
// MoeNoBias or the expert's MoeBias, added in fp32 before the store. Activation is
// MoeNoActivation, or the gate/up GEMM's: B is the gate/up image (prepack_b<..., GateUp>),
// N wide, D N/2 wide, D = activation(gate, up). MoeSiluMxQuantActivation stores D MX quantized
// to `quant` instead (moe_store_gate_up_mx); D's extent still gives rows and columns.
template <class GmemTiledCopyA, class GmemTiledCopyB, class GmemTiledCopyD, class Mainloop, class TilePolicy,
          class Activation = MoeNoActivation, class KSplit = MoeNoKSplit, class ATensor, class BTensor,
          class Scales, class DTensor, class TiledMMA, class Store, class Bias>
CUTE_DEVICE void moe_mainloop(ATensor const &A,   // (M,K)
                              BTensor const &B,   // (N,K)
                              Scales const &scale_operands, DTensor &D,   // (M,N)
                              cute::Coord<int, int, cute::Underscore, int> blk_coord,
                              TiledMMA const &mma, Store &store, Bias const &bias,
                              int32_t store_spins = 0, KSplit ksplit = {}, MoeGateUpQuant const &quant = {}) {
  using Tile = MoeTileShape<TiledMMA>;
  using ElementA = std::remove_cv_t<typename ATensor::value_type>;
  constexpr int kKGroups = KSplit::kGroups;
  constexpr int kGroupThreads = Tile::SG_NUMS_M * Tile::SG_NUMS_N * Tile::SG_NUMS_K * cute::intel::_SGSize::value;
  const int wg_local_id = int(sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_local_linear_id());
  const int k_group = kKGroups > 1 ? wg_local_id / kGroupThreads : 0;
  const int local_id = kKGroups > 1 ? wg_local_id - k_group * kGroupThreads : wg_local_id;
  const int m_off = get<0>(blk_coord);
  const int wg_n = get<1>(blk_coord);
  const int sg_id = kKGroups > 1 ? local_id / cute::intel::_SGSize::value : int(cutlass::get_sub_group_id());
  const int subgroup_m = sg_id / Tile::SG_NUMS_N;
  const int m_coord = m_off + subgroup_m * Tile::SG_M;   // A-scale row: absolute M row
  const int n_coord = wg_n * Tile::BLK_N + (sg_id % Tile::SG_NUMS_N) * Tile::SG_N;   // B column
  constexpr bool kGateUp = kMoeGateUp<Activation>;
  const int k_tile_count = ceil_div(shape<1>(A), Tile::BLK_K);

  auto wg_tile = mma.tile_mnk();
  Tensor cA = domain_offset(make_coord(m_off, 0), make_identity_tensor(A.shape()));
  Tensor cB = make_identity_tensor(B.shape());
  Tensor cD = domain_offset(make_coord(m_off, 0), make_identity_tensor(D.shape()));
  Tensor gA = local_tile(cA, select<0, 2>(wg_tile), make_coord(_0{}, _));
  Tensor gB = local_tile(cB, select<1, 2>(wg_tile), make_coord(wg_n, _));
  Tensor gD = local_tile(cD, wg_tile, make_coord(_0{}, wg_n, 0), Step<_1, _1, X>{});
  auto thr_mma = mma.get_slice(local_id);

  auto tiled_copy_a = get_block_2d_copy_A<GmemTiledCopyA>(mma, A);
  auto thr_copy_a = tiled_copy_a.get_slice(local_id);
  Tensor tAgA = thr_copy_a.partition_S(gA);
  auto tArA = thr_copy_a.partition_sg_fragment_D(gA(_, _, 0));
  auto tCrA = thr_mma.partition_sg_fragment_A(gA(_, _, 0));
  auto prefetch_a = make_block_2d_prefetch(tiled_copy_a);
  auto pAgA = prefetch_a.get_slice(local_id).partition_S(gA);

  using BOperand = MoeBOperand<GmemTiledCopyB, ElementA, TiledMMA, BTensor, decltype(gB)>;
  BOperand b(mma, B, gB, local_id, n_coord, subgroup_m);

  // D is stored through OutputMma: the tile's TiledMMA, or for gate/up its half-N twin. The
  // accumulator keeps the full tile (gD).
  using OutputMma = typename MoeOutputMmaFor<TiledMMA, kGateUp>::type;
  Tensor gD_output = local_tile(cD, OutputMma{}.tile_mnk(), make_coord(_0{}, wg_n, 0), Step<_1, _1, X>{});
  auto tiled_copy_d = get_block_2d_copy_D<GmemTiledCopyD>(OutputMma{}, D);
  auto thr_copy_d = tiled_copy_d.get_slice(local_id);
  auto tCrD_final = thr_copy_d.partition_sg_fragment_S(gD_output);
  auto tCgD = thr_copy_d.partition_D(gD_output);
  auto tCrD = moe_make_accumulator(store, thr_mma, gD);

  constexpr bool kScaled = !std::is_same_v<Scales, MoeNoExpertScales>;
  constexpr bool kInteger = std::is_integral_v<ElementA>;
  constexpr bool kMx = kScaled && !kInteger && !Mainloop::kBlockFp8 && Mainloop::kGroupK != 0;
  // One fp32 D scale per expert: fused into the bf16 convert with a bias, else a pass before the store.
  constexpr bool kTensorFp32 =
      kMoeDtypeMmaKind<Mainloop, ElementA, typename Scales::element_type> == MoeDtypeMmaKind::kTensorFp32;
  // The one scale kind the gate/up epilogue cannot read a final value from: fp8_block's
  // 128x128 scale folds in software per K group, and its B scale would need a gate/up-aware
  // index once the weight's N rows are interleaved.
  // Mainloop::kBlockFp8 also covers INT4 x INT8 (split out by kInteger, handled below).
  constexpr bool kFp8Block = kScaled && !kInteger && Mainloop::kBlockFp8;
  constexpr bool kSharedAccumulator = !std::is_same_v<Store, MoeNoDefer>;
  constexpr bool kDefer = kSharedAccumulator && TilePolicy::kDefer;
  constexpr bool kBias = kMoeBias<Bias>;
  // The deferring tile runs K-tile 0 without accumulation (null accumulator source) instead
  // of zero-filling the accumulator.
  constexpr bool kPeel = kDefer && Store::kPeelFirstKTile;
  constexpr bool kInPlace =
      TilePolicy::kInPlace && !kDefer && kMx && kMoeMxStoreElement<ElementA> &&
      std::is_same_v<typename TiledMMA::Atom::MMA_Op, XE_BDPAS_TT<8, float, ElementA>> &&
      std::is_same_v<typename DTensor::element_type, bfloat16_t> &&
      moe_same_order<decltype(tCrD), decltype(tCrD_final)>();
  // fp8 block tiles of 192+ rows (128+ in the MoeNoKloopBarrier kernel) run the K loop without
  // the workgroup barrier; other MoeNoKloopBarrier tiles run without it at any BLK_M.
  constexpr bool kKLoopBarrier =
      kFp8Block ? Tile::BLK_M < (kMoeNoKloopBarrier<TiledMMA> ? 128 : 192) : !kMoeNoKloopBarrier<TiledMMA>;
  constexpr int kPrefetchDistance = Mainloop::prefetch_distance(Tile::BLK_K);
  static_assert(!kPeel || kMx, "the K-tile-0 peel replaces the zero-fill only on the MX block-scale path");
  static_assert(!kSharedAccumulator || !kInteger, "INT4 x INT8 has no shared accumulator");
  static_assert(!kDefer || !BOperand::kNarrow, "deferred D store skips the W4A8 accumulator rescale");
  static_assert(!kBias || (!kSharedAccumulator && !TilePolicy::kInPlace),
                "a bias tile stores D after its fp32 epilogue (MoeDeferStoreOff)");
  static_assert(!kTensorFp32 || !kSharedAccumulator,
                "an fp32 tensor-scale tile stores D after its fp32 epilogue (MoeDeferStoreOff)");
  static_assert(!kGateUp || (!kFp8Block && !kTensorFp32 && !kBias && !kSharedAccumulator &&
                             !TilePolicy::kInPlace),
                "gate/up: every scale kind but fp8_block (128x128 software block scales) and "
                "fp32 tensor scales, without bias at store policy 0 (MoeDeferStoreOff)");
  static_assert(kKGroups == 1 || (kMx && !TilePolicy::kInPlace && !kDefer && !kGateUp && !kBias),
                "K split: MX tiles at store policy 0, without bias or gate/up");
  // This K group's share of the K tiles.
  const int k_begin = k_group * (k_tile_count / kKGroups);
  const int k_end = kKGroups > 1 ? k_begin + k_tile_count / kKGroups : k_tile_count;

  // A parked tile of this kind is stored before the accumulator is reused; its own basic
  // block (runtime `valid`) keeps the stores out of this tile's DPAS chain.
  if constexpr (kDefer) {
    if (store.parked.valid) {
      store.template store_parked<GmemTiledCopyD>(mma);
    }
    moe_spin(store_spins);
  }
  constexpr bool kFirstKTileNoAcc = kPeel || kInPlace;
  if constexpr (!kFirstKTileNoAcc) {
    clear(tCrD);
  }

  auto dtype_mma = make_moe_dtype_mma<Mainloop, TilePolicy, TiledMMA, ElementA>(
      scale_operands, thr_mma, gD, tCrA, b.fragment(), size<0>(A), m_coord, n_coord, k_tile_count);

  int prefetch_k = k_begin;
  CUTE_UNROLL
  for (; prefetch_k < k_begin + kPrefetchDistance; ++prefetch_k) {
    prefetch(prefetch_a, pAgA(_, _, _, prefetch_k));
    b.prefetch(prefetch_k);
    dtype_mma.prologue_prefetch(prefetch_k);
  }

  // One K-tile. no_acc: the DPAS ignores the accumulator. last_in_place: the MX last
  // K-tile, which also stores D (no prefetch past it).
  auto k_step = [&](int k_tile, auto no_acc, auto last_in_place) {
    if constexpr (kKLoopBarrier) {
      barrier_arrive(ScopeWorkgroup);
    }
    copy(tiled_copy_a, tAgA(_, _, _, k_tile), tArA);
    b.load(k_tile);
    dtype_mma.load(k_tile);
    if constexpr (!decltype(last_in_place)::value) {
      if (kPrefetchDistance > 0 && prefetch_k < k_end) {
        prefetch(prefetch_a, pAgA(_, _, _, prefetch_k));
        b.prefetch(prefetch_k);
      }
      dtype_mma.prefetch(prefetch_k, k_end);
    }
    if constexpr (moe_needs_reorder_v<decltype(tArA), decltype(tCrA)>) {
      reorder(tArA, tCrA);
    }
    b.to_mma();
    auto a = moe_mma_operand(tArA, tCrA);
    // zip_a / zip_b exist on MxMma only: the outer kInPlace test is what drops this branch from every
    // other kernel (a condition on last_in_place alone is still checked against Bf16Mma etc.).
    if constexpr (kInPlace) {
      if constexpr (decltype(last_in_place)::value) {
        moe_last_ktile_bf16_inplace<true>(mma, dtype_mma.zip_a(a), dtype_mma.zip_b(b.fragment()), tCrD,
                                          tiled_copy_d, tCrD_final, tCgD);
      }
    }
    if constexpr (!(kInPlace && decltype(last_in_place)::value)) {
      dtype_mma.mma(mma, a, b.fragment(), tCrD, k_tile, k_end, no_acc);
    }
    if constexpr (kKLoopBarrier) {
      barrier_wait(ScopeWorkgroup);
    }
  };

  // The in-place tile runs its last K-tile after the loop.
  const int loop_end = kInPlace ? k_tile_count - 1 : k_tile_count;
  if constexpr (kFirstKTileNoAcc) {
    if (loop_end > 0) {
      k_step(0, true_type{}, false_type{});
      ++prefetch_k;
      for (int k_tile = 1; k_tile < loop_end; ++k_tile, ++prefetch_k) k_step(k_tile, false_type{}, false_type{});
    } else {
      clear(tCrD);
    }
  } else {
    for (int k_tile = k_begin; k_tile < (kKGroups > 1 ? k_end : loop_end); ++k_tile, ++prefetch_k) {
      k_step(k_tile, false_type{}, false_type{});
    }
  }

  // K split: groups 1.. hand their sums to group 0 through SLM, then leave the store to it.
  if constexpr (kKGroups > 1) {
    constexpr int kAcc = decltype(cute::size(tCrD.layout()))::value;
    auto wg = sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_group();
    if (k_group > 0) {
      CUTE_UNROLL
      for (int i = 0; i < kAcc; ++i) {
        ksplit.partials[((k_group - 1) * kAcc + i) * kGroupThreads + local_id] = tCrD(i);
      }
    }
    sycl::group_barrier(wg);
    if (k_group == 0) {
      CUTE_UNROLL
      for (int g = 1; g < kKGroups; ++g) {
        CUTE_UNROLL
        for (int i = 0; i < kAcc; ++i) {
          tCrD(i) += ksplit.partials[((g - 1) * kAcc + i) * kGroupThreads + local_id];
        }
      }
    }
    sycl::group_barrier(wg);   // partials free for the next tile
    if (k_group > 0) {
      return;
    }
  }

  if constexpr (kDefer) {
    store.park(m_off, wg_n, D);
  } else if constexpr (kInPlace) {
    if (k_tile_count > 0) {
      k_step(k_tile_count - 1, false_type{}, true_type{});
    } else {   // no K-tile: store the cleared accumulator
      moe_last_ktile_bf16_inplace<false>(mma, nullptr, nullptr, tCrD, tiled_copy_d, tCrD_final, tCgD);
    }
  } else if constexpr (kGateUp) {
    // Gate and up atoms straight from the accumulator: activation, bf16, store (no fp32 copy).
    // kMx and kTensor (TensorScaledMma) fold their scale into the accumulator during the K
    // loop, so tCrD is already the final value; kInteger and a narrow B (W4A8) still need
    // their rescale first, same as the plain store below, so the activation reads the final
    // value and never an unscaled one.
    using OutputFragment = decltype(OutputMma{}.get_slice(local_id).partition_sg_fragment_C(gD_output));
    static_assert(Tile::SG_N % 32 == 0 || kMoeQuantOut<Activation>,
                  "gate/up: SG_N must be whole 16-wide gate and up block pairs");
    static_assert(std::is_same_v<typename DTensor::element_type, bfloat16_t> &&
                      moe_same_order<OutputFragment, decltype(tCrD_final)>(),
                  "gate/up: bf16 D in the accumulator's order");
    if constexpr (kInteger) {
      auto tCrF = dtype_mma.rescale(tCrD, thr_mma, gD, BOperand::kAccumulatorScale);
      moe_store_gate_up_tile<Activation>(tiled_copy_d, tCrF, tCrD_final, tCgD);
    } else {
      if constexpr (BOperand::kNarrow) {
        moe_scale_accumulator(tCrD, BOperand::kAccumulatorScale);
      }
      if constexpr (kMoeQuantOut<Activation>) {
        static_assert(kMx, "a quantized gate/up output needs MX scales");
        auto store = [&](auto ocp) {
          if constexpr (Tile::SG_N < 2 * kMxGroup) {   // a subgroup holds less than one group's gate and up
            moe_store_gate_up_mx_staged<ElementA, Activation, Tile, decltype(ocp)::value>(
                tCrD, thr_mma.partition_C(gD), quant, int(size<0>(D)), int(size<1>(D)), m_off, wg_n, int(local_id));
          } else {
            moe_store_gate_up_mx<ElementA, Activation, Tile, decltype(ocp)::value>(
                tCrD, OutputMma{}.get_slice(local_id).partition_C(gD_output), quant, int(size<0>(D)),
                int(size<1>(D)), m_off, wg_n, int(local_id));
          }
        };
        if constexpr (cute::is_same_v<ElementA, cutlass::float_e2m1_t>) {   // the OCP rule is MXFP4 only
          if (quant.ocp) {
            store(cute::true_type{});
          } else {
            store(cute::false_type{});
          }
        } else {
          store(cute::false_type{});
        }
      } else {
        moe_store_gate_up_tile<Activation>(tiled_copy_d, tCrD, tCrD_final, tCgD);
      }
    }
  } else if constexpr (kInteger) {
    auto tCrF = dtype_mma.rescale(tCrD, thr_mma, gD, BOperand::kAccumulatorScale);
    if constexpr (kBias) {
      moe_add_bias(tCrF, thr_mma.partition_C(gD), bias, int(size<1>(D)));
    }
    moe_store_tile(tiled_copy_d, tCrF, tCrD_final, tCgD);
  } else if constexpr (kBias && kScaled && !kFp8Block && !BOperand::kNarrow &&
                       std::is_same_v<typename DTensor::element_type, bfloat16_t> &&
                       moe_same_order<decltype(tCrD), decltype(tCrD_final)>()) {
    // The bias (and the fp32 tensor scale) are applied as the store converts, not in a pass of their own.
    constexpr int kAccN = decltype(size<2>(tCrD.shape()))::value;
    float bias_cols[kAccN];
    moe_bias_columns<kAccN>(thr_mma.partition_C(gD), bias, int(size<1>(D)), bias_cols);
    float d_scale = 1.f;
    if constexpr (kTensorFp32) {
      d_scale = dtype_mma.scale;
    }
    moe_store_acc_ring<kMoeDeferRing, true, kTensorFp32>(tiled_copy_d, tCrD, tCrD_final, tCgD,
                                                          bias_cols, d_scale);
  } else {
    // Every other bias or scale kernel (plain bf16, W4A8, fp8_block, a non-bf16 D or a reordered
    // store fragment) applies them in a pass of its own; with a narrow B (W4A8) the pass folds in
    // the accumulator scale. fp8_block: the store-time bias stops IGC folding its K groups into the
    // accumulator in place (a full accumulator copy per fold).
    float acc_scale = BOperand::kAccumulatorScale;
    if constexpr (kTensorFp32) {
      acc_scale = dtype_mma.scale;
    }
    if constexpr (kBias) {
      moe_add_bias(tCrD, thr_mma.partition_C(gD), bias, int(size<1>(D)), acc_scale);
    } else if constexpr (BOperand::kNarrow || kTensorFp32) {
      moe_scale_accumulator(tCrD, acc_scale);
    }
    moe_store_tile(tiled_copy_d, tCrD, tCrD_final, tCgD);
  }
  if constexpr (!kDefer) {
    moe_spin(store_spins);
  }
}

} // namespace deepklox::moe::kernel
