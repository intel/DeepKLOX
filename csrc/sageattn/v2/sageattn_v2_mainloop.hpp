/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * SageAttention V2 FP8 forward mainloop.
 *
 * Structurally a fork of the upstream CUTLASS-SYCL FMHA mainloop
 * (applications/flash_attention_v2/collective/xe_fmha_fwd_mainloop.hpp): same
 * Q register preload, 2D-block multi-payload load/prefetch pipeline, fused
 * softmax (subgroup_any_less-based conditional rescale), preload_k +
 * gemm_qk_wide_b wide-B-vector DPAS issuance for GEMM1, preload_v software
 * pipelining for GEMM2, IsLastBlock remainder-tile peeling, causal
 * barrier_scope (ScopeSubgroup instead of disabling split barriers), and the
 * paged-KV power-of-two tile fast path. Re-synced against 2026-09-03 code.
 * NOT ported: the BlockScale/F8kvF16mma HardwareBlockScale infra
 * (SA uses its own lighter per-token-block scalar scale mechanism, see below)
 * and prefetch_sg_active (confirmed a no-op at SA's real tile shapes, whose
 * SGPerWG is always a power of two). On top of the upstream skeleton this
 * adds the SageAttention-specific pieces:
 *
 *   1. Per-token-block FP8 dequant scales for Q/K (scale_block_size > 0) and a
 *      per-channel FP8 dequant scale for V. Q*K scales are folded into the
 *      softmax scale; the V scale depends only on the output channel, so it is
 *      applied once to the O accumulator (see apply_v_dequant).
 *      logits (mu_Q is the per-(batch,head,dim) Q sequence mean). K/V smoothing
 *      is absorbed into quantization on the host; the V mean is re-added to the
 *      output by the kernel epilogue (see sageattn_v2_kernel.hpp).
 *   3. P is rescaled by kPScale = 448 before FP8 quantization; the scale is
 *      folded into the softmax exponent bias (as in the reference kernel's
 *      S_FP8_OFFSET = log2(448)) by biasing the running row max, and it then
 *      cancels itself in the epilogue because the row sum carries the same
 *      factor as the O accumulator.
 *   4. Optional full additive attention-bias mask (FullMask), not present
 *      upstream.
 *
 * Targets Xe3P/CRI and uses the native E4M3 DPAS atom.
 *
 * Reference: SageAttention2 (ICML 2025).
 **************************************************************************************************/

#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/gemm/dispatch_policy.hpp"

#include "cute/algorithm/functional.hpp"
#include "cute/algorithm/gemm.hpp"
#include "cute/algorithm/subgroup_algorithms.hpp"
#include "cute/atom/mma_atom.hpp"
#include "mha/xe_3/utils/mha_varlen.hpp"
#include "mha/xe_3/collective/mha_fwd_mainloop.hpp"
#include <array>
#include <cmath>
#include <type_traits>
#include <cute/util/xe_split_barrier.hpp>

namespace cutlass::sage {

template <int Stages>
class XeSageFP8 {};  // SageAttention V2 FP8 mainloop, P in registers.

}  // namespace cutlass::sage

namespace cutlass::fmha::collective {

using namespace cute;

template <class DispatchPolicy_, bool CausalMask_, bool FullMask_, bool CachedKV_, bool PagedKV_,
          class TiledMMAQK_,  // Tiling for Q*K GEMM (FP8 DPAS on CRI)
          class TiledMMAPV_,  // Tiling for P*V GEMM
          int VTiles_,        // # of tiles in V dimension
          class TensorQ_,     // Global Q/K/V tensors (FP8 E4M3)
          class TensorK_, class TensorV_,
          class TensorK_cache_, class TensorV_cache_,
          class TiledCopyQ_ = void,
          class TiledCopyK_ = void,
          class TiledCopyV_ = void,
          class TiledCopyK_cache_ = void,
          class TiledCopyV_cache_ = void>
struct SAGEFP8FwdMainloop {
  static_assert(cutlass::detail::dependent_false<DispatchPolicy_>,
                "Could not find a SAGEFP8FwdMainloop specialization.");
};

template <int Stages, bool CausalMask_, bool FullMask_, bool CachedKV_, bool PagedKV_,
          class TiledMMAQK_, class TiledMMAPV_, int VTiles_,
          class TensorQ_, class TensorK_, class TensorV_,
          class TensorK_cache_, class TensorV_cache_,
          class TiledCopyQ_, class TiledCopyK_, class TiledCopyV_,
          class TiledCopyK_cache_, class TiledCopyV_cache_>
struct SAGEFP8FwdMainloop<sage::XeSageFP8<Stages>, CausalMask_, FullMask_, CachedKV_, PagedKV_,
                          TiledMMAQK_, TiledMMAPV_, VTiles_, TensorQ_, TensorK_, TensorV_,
                          TensorK_cache_, TensorV_cache_, TiledCopyQ_, TiledCopyK_, TiledCopyV_,
                          TiledCopyK_cache_, TiledCopyV_cache_> {

  using TiledMMAQK = TiledMMAQK_;
  using TiledMMAPV = TiledMMAPV_;
  using TileShapeQK = decltype(TiledMMAQK{}.tile_mnk());
  using TileShapePV = decltype(TiledMMAPV{}.tile_mnk());
  static constexpr int VTiles = VTiles_;
  static_assert((VTiles * decltype(get<1>(TileShapePV{}))::value)
                        % decltype(get<2>(TileShapeQK{}))::value == 0,
                "Head size (VTiles * PV N-tile) must be divisible by the QK K-tile");
  static constexpr int DTiles = VTiles * decltype(get<1>(TileShapePV{}))::value
                              / decltype(get<2>(TileShapeQK{}))::value;
  using SubgroupLayoutQK = decltype(TiledMMAQK{}.get_atom_layout_mnk());
  using SubgroupLayoutPV = decltype(TiledMMAPV{}.get_atom_layout_mnk());
  using SGPerWG = decltype(product(take<1, 4>(shape(typename TiledMMAQK::ThrLayoutVMNK{}))));

  using TensorQ = TensorQ_;
  using TensorK = TensorK_;
  using TensorV = TensorV_;

  using TensorQ2D = decltype(TensorQ_{}(append<rank_v<TensorQ_>>(make_coord(_, _), 0)));
  using TensorK2D = decltype(TensorK_{}(append<rank_v<TensorK_>>(make_coord(_, _), 0)));
  using TensorV2D = decltype(TensorV_{}(append<rank_v<TensorV_>>(make_coord(_, _), 0)));

  using TiledCopyQ =
      conditional_t<is_void_v<TiledCopyQ_>, decltype(make_block_2d_copy_A(TiledMMAQK{}, TensorQ2D{})), TiledCopyQ_>;
  using TiledCopyK =
      conditional_t<is_void_v<TiledCopyK_>, decltype(make_block_2d_copy_B(TiledMMAQK{}, TensorK2D{})), TiledCopyK_>;
  using TiledCopyV =
      conditional_t<is_void_v<TiledCopyV_>, decltype(make_block_2d_copy_B(TiledMMAPV{}, TensorV2D{})), TiledCopyV_>;
  using TensorK_cache = TensorK_cache_;
  using TensorV_cache = TensorV_cache_;
  using TensorK_cache2D = decltype(TensorK_cache_{}(append<rank_v<TensorK_cache_>>(make_coord(_, _), 0)));
  using TensorV_cache2D = decltype(TensorV_cache_{}(append<rank_v<TensorV_cache_>>(make_coord(_, _), 0)));
  using TiledCopyK_cache =
      conditional_t<is_void_v<TiledCopyK_cache_>, decltype(make_block_2d_copy_B(TiledMMAQK{}, TensorK_cache2D{})),
                    TiledCopyK_cache_>;
  using TiledCopyV_cache =
      conditional_t<is_void_v<TiledCopyV_cache_>, decltype(make_block_2d_copy_B(TiledMMAPV{}, TensorV_cache2D{})),
                    TiledCopyV_cache_>;

  template <typename TiledMMA>
  using FragC = decltype(TiledMMA{}.get_slice(0).partition_sg_fragment_C(
      make_identity_tensor(select<0, 1>(TiledMMA{}.tile_mnk()))));

  using FragS = FragC<TiledMMAQK>;  // QK accumulator (FP32)
  using FragSRow = decltype(reduce<1>(FragS{}, sycl::plus<void>{}));
  using FragSCol = decltype(reduce<0>(FragS{}, sycl::plus<void>{}));
  // Per-lane vertical partial of the row sum; the horizontal reduction is
  // deferred to the epilogue so the K loop stays free of subgroup shuffles.
  using FragSPartialRow = decltype(reduce<1, ReduceMode::Vertical>(FragS{}, sycl::plus<void>{}));
  using ElementS = typename TiledMMAQK::ValTypeD;  // float
  using ElementP = typename TiledMMAPV::ValTypeA;  // e4m3 on CRI

  using SingleFragPV = FragC<TiledMMAPV>;                       // (atom val,q',v')
  using FragA = expand_sg_fragment_t<SingleFragPV, 1, VTiles>;  // (atom val,q',v',VV)
  using FragARow = decltype(reduce<1>(FragA{}, sycl::plus<void>{}));
  using ElementA = typename SingleFragPV::value_type;           // float

  static constexpr bool kQuantP = sizeof_bits_v<ElementP> <= 8;
  // Reference SageAttention2 scales P by the E4M3 max before the FP8 PV GEMM
  // (S_FP8_OFFSET = log2(448) folded into the softmax exponent bias).
  static constexpr float kPScale = 448.0f;             // E4M3 max
  static constexpr float kLog2PScale = 8.8073549221f;  // log2(448)

  // Perf-isolation only (WRONG results). SAGE_V2_NO_QUANT_OVERHEAD is the
  // master switch; the three sub-flags below can be enabled individually to
  // attribute the measured ~19% quant cost to a specific component:
  //   *_NO_QK_SCALE      - per-K-tile Q*K dequant scale lookup (in the K loop)
  //   *_NO_P_QUANT_FOLD  - P-quant exponent bias in softmax (kLog2PScale)
  //   *_NO_V_DEQUANT     - per-channel V dequant pass (once per output tile)
#ifndef SAGE_V2_NO_QUANT_OVERHEAD
#define SAGE_V2_NO_QUANT_OVERHEAD 0
#endif
#ifndef SAGE_V2_NO_QK_SCALE
#define SAGE_V2_NO_QK_SCALE SAGE_V2_NO_QUANT_OVERHEAD
#endif
#ifndef SAGE_V2_NO_P_QUANT_FOLD
#define SAGE_V2_NO_P_QUANT_FOLD SAGE_V2_NO_QUANT_OVERHEAD
#endif
#ifndef SAGE_V2_NO_V_DEQUANT
#define SAGE_V2_NO_V_DEQUANT SAGE_V2_NO_QUANT_OVERHEAD
#endif
  static constexpr bool kQuantSoftmax = kQuantP && !SAGE_V2_NO_P_QUANT_FOLD;

  static constexpr int kAtomsPerD = decltype(get<2>(TileShapeQK{}))::value
                                  / decltype(get<2>(typename TiledMMAQK::AtomShape_MNK{}))::value;
  // Upstream's preload_k gate: skips the per-D reorder() and issues GEMM1
  // directly on raw (un-reordered) K registers via the wide-B-vector DPAS
  // trick (gemm_qk_wide_b), only valid when the whole head dim fits in one
  // QK tile (DTiles==1) split into 2, 4 or 8 K-atoms. 8 atoms only occurs at
  // head_dim=256 with a 256-wide QK tile (E4M3 atom K=32); gemm_qk_wide_b packs
  // two atoms per instruction, so the raw-K register block is just twice as
  // wide there and the same `Owner = NAtoms * (KAtom / 2)` indexing applies.
  static constexpr bool preload_k = is_void_v<TiledCopyK_>
                                  && (!PagedKV_ || is_void_v<TiledCopyK_cache_>)
                                  && sizeof_bits_v<typename TiledMMAQK::ValTypeB> == 8
                                  && DTiles == 1
                                  && (kAtomsPerD == 2 || kAtomsPerD == 4 || kAtomsPerD == 8);

  static constexpr bool CausalMask = CausalMask_;
  static constexpr bool CachedKV = CachedKV_;
  static constexpr bool PagedKV = PagedKV_;
  static constexpr bool FullMask = FullMask_;

  struct Arguments {
    float const scale;
    float const* mask = nullptr;
    int scale_block_size = 0;        // >0 => per-token-block Q/K scales (block size)
    float const* qscale = nullptr;   // [1] per-tensor, or [B,Hq,ceil(Sq/blk)] per-block
    float const* kscale = nullptr;   // [1] per-tensor, or [B,Hkv,ceil(Skv/blk)] per-block
    float const* vscale = nullptr;   // [B,Hkv,D] per-channel V dequant scale
    int const* ptr_page_table = nullptr;
    int page_size = 0;
    int const* num_pages_per_seq = nullptr;
  };

  using Params = Arguments;
  struct SharedStorage {};
  Params params;

  // Per-(batch, head) scale base pointers, set by the kernel per tile.
  // scaleV_base is the [D] per-channel V dequant scale row.
  float const* scaleQ_base = nullptr;
  float const* scaleK_base = nullptr;
  float const* scaleV_base = nullptr;

  SAGEFP8FwdMainloop(Params const& params_, SharedStorage&) : params(params_) {}

  CUTLASS_DEVICE void set_scale_base(float const* scaleQ, float const* scaleK,
                                     float const* scaleV = nullptr) {
    scaleQ_base = scaleQ;
    scaleK_base = scaleK;
    scaleV_base = scaleV;
  }

  static constexpr Params to_underlying_arguments(Arguments const& args, void* /* workspace */) {
    constexpr double kLog2e = 1.4426950408889634074;  // log_2(e)
    float val = args.scale * static_cast<float>(kLog2e);
    return Params{val, args.mask, args.scale_block_size, args.qscale, args.kscale, args.vscale,
                  args.ptr_page_table, args.page_size, args.num_pages_per_seq};
  }

  CUTLASS_HOST_DEVICE static bool can_implement(Arguments const&) { return true; }

  // Wide-B-vector DPAS issuance: feeds raw (un-reordered) K registers to the
  // MMA atom directly, packing 2 K-atoms per instruction. Generic over the
  // shared XE_DPAS_TT atom traits; not SA-specific. See preload_k.
  template <bool NoAcc, int KAtom, class ATensor, class BTensor, class CTensor>
  CUTE_DEVICE static constexpr void gemm_qk_wide_b(ATensor const& A, BTensor const& B, CTensor& C) {
    using MMAOp = typename TiledMMAQK::MMA_Op;
    using DVector = typename remove_extent<typename MMAOp::DRegisters>::type;
    using AVector = typename remove_extent<typename MMAOp::ARegisters>::type;
    using BVector = typename remove_extent<typename MMAOp::BRegisters>::type;
    using BWideVector = typename MMAOp::BWideVector;
    using CVector = typename remove_extent<typename MMAOp::CRegisters>::type;

    constexpr int MAtoms = decltype(size<1>(typename CTensor::layout_type{}))::value;
    constexpr int NAtoms = decltype(size<2>(typename CTensor::layout_type{}))::value;
    constexpr int Owner = NAtoms * (KAtom / 2);
    constexpr int BByteOffset = (KAtom % 2) * sizeof(BVector);

    static_assert(sizeof(BWideVector) == 2 * sizeof(BVector));

    auto rB = recast<BWideVector>(B);
    for_each(make_seq<NAtoms>{}, [&](auto n) {
      for_each(make_seq<MAtoms>{}, [&](auto m) {
        auto rD = recast<DVector>(C(_, m, n));
        auto rA = recast<AVector>(A(_, m));
        auto rC = recast<CVector>(C(_, m, n));
        if constexpr (NoAcc) {
          MMAOp::template fma<BByteOffset>(rD[0], rA[0], rB[Owner + decltype(n)::value]);
        } else {
          MMAOp::template fma<BByteOffset>(rD[0], rA[0], rB[Owner + decltype(n)::value], rC[0]);
        }
      });
    });
  }

  // Fast path for power-of-two tiles_per_page (e.g. page_size=512, BLK_K=128
  // => tiles_per_page=4), avoiding integer division on the common case.
  CUTLASS_DEVICE
  int get_physical_k_tile(int K, int batch_offset, int tiles_per_page) {
    int page_idx;
    int tile_in_page;
    if (tiles_per_page > 0 && (tiles_per_page & (tiles_per_page - 1)) == 0) {
      unsigned shift = static_cast<unsigned>(__builtin_ctz(static_cast<unsigned>(tiles_per_page)));
      page_idx = K >> shift;
      tile_in_page = K & (tiles_per_page - 1);
    } else {
      page_idx = K / tiles_per_page;
      tile_in_page = K % tiles_per_page;
    }
    return params.ptr_page_table[batch_offset + page_idx] * tiles_per_page + tile_in_page;
  }

  template <typename QVCoord>
  CUTLASS_DEVICE void operator()(TensorQ2D const& Q_2D,  // (q,d)
                                 TensorK2D const& K_2D,  // (k,d)
                                 TensorV2D const& V_2D,  // (d,k)
                                 FragA& tArA,            // Output accumulator (q,v)
                                 FragARow& tA_max,       // Softmax row-wise max accumulator
                                 FragSPartialRow& tA_sum,  // Softmax row-wise partial sum (per-lane)
                                 QVCoord blk_qv,         // WG tile indices: (Q,V)
                                 int blk_k0,             // K block range: [K0,K1)
                                 int blk_k1,
                                 int total_blk,  // Total # of K blocks
                                 int thr_id, int seq_len, int seq_len_kv_cache, int l_coord,
                                 int full_tile_offset, int discard_seq_coord,
                                 TensorK_cache2D const& K_cache_2D = TensorK_cache2D{},
                                 TensorV_cache2D const& V_cache_2D = TensorV_cache2D{}) {
    using namespace sycl::ext::oneapi::this_work_item;

    auto tile_shape_v = make_shape(get<1>(TileShapePV{}) * C<VTiles>{}, get<2>(TileShapePV{}));
    auto tile_shape_k = make_shape(get<1>(TileShapeQK{}), get<2>(TileShapeQK{}) * C<DTiles>{});

    /* Create proxy coordinate tensors for Q/K/P/V */
    Tensor cQ = make_identity_tensor(Q_2D.shape());
    Tensor cK = make_identity_tensor(K_2D.shape());
    Tensor cV = make_identity_tensor(V_2D.shape());
    Tensor cK_cache = make_identity_tensor(K_cache_2D.shape());
    Tensor cV_cache = make_identity_tensor(V_cache_2D.shape());
    Tensor cP = make_identity_tensor(take<0, 2>(TileShapeQK{}));

    /* Partition global tensors into workgroup tiles */
    Tensor gQ = local_tile(cQ, TileShapeQK{}, append(blk_qv, _), Step<_1, X, _1>{});
    Tensor gK = local_tile(cK, TileShapeQK{}, make_coord(_, _, _), Step<X, _1, _1>{});
    Tensor gK_prefetch = local_tile(cK, tile_shape_k, make_coord(_, 0));
    Tensor gV = local_tile(cV, tile_shape_v, make_coord(get<1>(blk_qv), _));
    Tensor gV_split = local_tile(gV, TileShapePV{}, make_coord(_, _, 0), Step<X, _1, _1>{});
    Tensor gK_cache = local_tile(cK_cache, TileShapeQK{}, make_coord(_, _, _), Step<X, _1, _1>{});
    Tensor gV_cache = local_tile(cV_cache, tile_shape_v, make_coord(get<1>(blk_qv), _));
    Tensor gV_cache_split = local_tile(gV_cache, TileShapePV{}, make_coord(_, _, 0), Step<X, _1, _1>{});

    /* Create global -> register copies */
    TiledCopyQ copy_q{Q_2D};
    TiledCopyK copy_k{K_2D};
    TiledCopyV copy_v{V_2D};
    TiledCopyK_cache copy_k_cache{K_cache_2D};
    TiledCopyV_cache copy_v_cache{V_cache_2D};

    /* Create MMAs */
    TiledMMAQK mma_qk{};
    TiledMMAPV mma_pv{};

    /* Slice TiledCopy/TiledMMA operations down to work-item level */
    auto thr_copy_q = copy_q.get_slice(thr_id);
    auto thr_copy_k = copy_k.get_slice(thr_id);
    auto thr_copy_v = copy_v.get_slice(thr_id);
    auto thr_copy_k_cache = copy_k_cache.get_slice(thr_id);
    auto thr_copy_v_cache = copy_v_cache.get_slice(thr_id);
    auto thr_mma_qk = mma_qk.get_slice(thr_id);
    auto thr_mma_pv = mma_pv.get_slice(thr_id);

    /* Partition coordinate tensors for copy */
    auto tQgQ = thr_copy_q.partition_S(gQ);
    auto tKgK = thr_copy_k.partition_S(gK);
    auto tVgV = thr_copy_v.partition_S(gV_split);
    auto tKgK_cache = thr_copy_k_cache.partition_S(gK_cache);
    auto tVgV_cache = thr_copy_v_cache.partition_S(gV_cache_split);

    /* Create register fragments for MMA and copies */
    auto tQrQ = thr_copy_q.partition_sg_fragment_D(gQ(_, _, 0));
    [[maybe_unused]] auto tSrQ = thr_mma_qk.partition_sg_fragment_A(gQ(_, _, 0));
    std::array<decltype(tSrQ), DTiles> tSrQ_arr;

    auto tKrK = thr_copy_k.partition_sg_fragment_D(gK(_, _, 0, 0));
    auto tSrK = thr_mma_qk.partition_sg_fragment_B(gK(_, _, 0, 0));
    auto tSrS = thr_mma_qk.partition_sg_fragment_C(cP);
    auto tArP = thr_mma_pv.partition_sg_fragment_A(cP);
    auto tVrV = thr_copy_v.partition_sg_fragment_D(gV_split(_, _, 0, 0));
    auto tArV = thr_mma_pv.partition_sg_fragment_B(gV_split(_, _, 0, 0));

    /* Create TiledCopy objects for prefetches */
    auto prefetch_k = make_block_2d_prefetch<SGPerWG{}>(tile_shape_k, K_2D);
    auto prefetch_v = make_block_2d_prefetch<SGPerWG{}>(tile_shape_v, V_2D);
    auto prefetch_k_cache = make_block_2d_prefetch(copy_k_cache);
    auto prefetch_v_cache = make_block_2d_prefetch(copy_v_cache);

    auto pKgK = prefetch_k.get_slice(thr_id).partition_S(gK_prefetch);
    auto pVgV = prefetch_v.get_slice(thr_id).partition_S(gV);
    auto pKgK_cache = prefetch_k_cache.get_slice(thr_id).partition_S(gK_cache);
    auto pVgV_cache = prefetch_v_cache.get_slice(thr_id).partition_S(gV_cache_split);

    int kblocks_cache = ceil_div(seq_len_kv_cache, get<1>(TileShapeQK{}));
    constexpr int kv_stride = get<1>(TileShapeQK{});
    [[maybe_unused]] int const tiles_per_page = PagedKV ? params.page_size / kv_stride : 0;
    [[maybe_unused]] int const batch_offset = PagedKV
        ? (params.num_pages_per_seq ? params.num_pages_per_seq[l_coord]
                                     : l_coord * (seq_len_kv_cache / params.page_size))
        : 0;

    if (blk_k0 == 0) {
      clear(tArA);
      fill(tA_max, cutlass::platform::numeric_limits<ElementA>::lowest());
      clear(tA_sum);
    }

    /* Preload + reorder Q once; reused across all K iterations. */
    CUTLASS_PRAGMA_UNROLL
    for (int D = 0; D < DTiles; D++) {
      copy(copy_q, tQgQ(_, _, _, D), tQrQ);
      reorder(tQrQ, tSrQ_arr[D]);
    }

    /* 2D block descriptors for the K/V load + prefetch pipelines: the payloads
       are stepped by one KV tile per iteration instead of recomputing the
       addresses from the coordinate tensors. The deltas are logical tile
       coordinates; the copy traits map them onto the 2D block X/Y axes. */
    auto k_seq_delta = [](auto n) { return make_coord(n, _0{}); };
    auto v_seq_delta = [](auto n) { return make_coord(_0{}, n); };

    using PreparedK_t = decltype(prepare_payloads(copy_k, tKgK(_, _, _, 0, 0)));
    using PreparedV_t = decltype(prepare_payloads(copy_v, tVgV(_, _, _, 0, 0)));
    std::array<PreparedK_t, DTiles> prepared_k;
    std::array<PreparedV_t, VTiles> prepared_v;
    CUTLASS_PRAGMA_UNROLL
    for (int D = 0; D < DTiles; D++) {
      prepared_k[D] = prepare_payloads(copy_k, tKgK(_, _, _, 0, D));
    }
    CUTLASS_PRAGMA_UNROLL
    for (int VV = 0; VV < VTiles; VV++) {
      prepared_v[VV] = prepare_payloads(copy_v, tVgV(_, _, _, VV, 0));
    }
    auto prepared_pk = prepare_payloads(prefetch_k, pKgK(_, _, _, 0));
    auto prepared_pv = prepare_payloads(prefetch_v, pVgV(_, _, _, 0));

    using PreparedK_cache_t = decltype(prepare_payloads(copy_k_cache, tKgK_cache(_, _, _, 0, 0)));
    using PreparedV_cache_t = decltype(prepare_payloads(copy_v_cache, tVgV_cache(_, _, _, 0, 0)));
    std::array<PreparedK_cache_t, DTiles> prepared_k_cache;
    std::array<PreparedV_cache_t, VTiles> prepared_v_cache;
    if constexpr (CachedKV && !PagedKV) {
      CUTLASS_PRAGMA_UNROLL
      for (int D = 0; D < DTiles; D++) {
        prepared_k_cache[D] = prepare_payloads(copy_k_cache, tKgK_cache(_, _, _, 0, D));
      }
      CUTLASS_PRAGMA_UNROLL
      for (int VV = 0; VV < VTiles; VV++) {
        prepared_v_cache[VV] = prepare_payloads(copy_v_cache, tVgV_cache(_, _, _, VV, 0));
      }
      if (blk_k0 > 0) {
        int const delta = blk_k0 * kv_stride;
        CUTLASS_PRAGMA_UNROLL
        for (int D = 0; D < DTiles; D++) prepared_k_cache[D] += k_seq_delta(delta);
        CUTLASS_PRAGMA_UNROLL
        for (int VV = 0; VV < VTiles; VV++) prepared_v_cache[VV] += v_seq_delta(delta);
      }
    }

    int const k_start = (blk_k0 > kblocks_cache ? blk_k0 : kblocks_cache) - kblocks_cache;
    if (k_start > 0) {
      int const delta = k_start * kv_stride;
      CUTLASS_PRAGMA_UNROLL
      for (int D = 0; D < DTiles; D++) prepared_k[D] += k_seq_delta(delta);
      CUTLASS_PRAGMA_UNROLL
      for (int VV = 0; VV < VTiles; VV++) prepared_v[VV] += v_seq_delta(delta);
      prepared_pk += k_seq_delta(delta);
      prepared_pv += v_seq_delta(delta);
    }

    /* Upfront K/V prefetch for the new-KV segment. */
    CUTLASS_PRAGMA_UNROLL
    for (int K = 0; K < Stages; K++) {
      prefetch(prefetch_k, prepared_pk);
      prepared_pk += k_seq_delta(kv_stride);
    }
    CUTLASS_PRAGMA_UNROLL
    for (int K = 0; K < Stages; K++) {
      prefetch(prefetch_v, prepared_pv);
      prepared_pv += v_seq_delta(kv_stride);
    }
    if constexpr (CachedKV) {
      for (int D = 0; D < size<4>(pKgK_cache); D++) {
        CUTLASS_PRAGMA_UNROLL
        for (int K = 0; K < Stages; K++) {
          int logical_k = blk_k0 + K;
          if (logical_k < kblocks_cache) {
            if constexpr (PagedKV) {
              prefetch(prefetch_k_cache,
                       pKgK_cache(_, _, _, get_physical_k_tile(logical_k, batch_offset, tiles_per_page), D));
            } else {
              prefetch(prefetch_k_cache, pKgK_cache(_, _, _, logical_k, D));
            }
          }
        }
      }
    }

    bool check_remainder_k = (seq_len % get<1>(TileShapeQK{}) != 0);
    int q_sg_tile = get<0>(shape_div(TileShapeQK{}, shape(SubgroupLayoutQK{})));

    // Loop-invariant part of the Q*K dequant scale: this subgroup's Q token-block
    // scale, or the bare per-tensor Q scale (the K half is then carried by the
    // unconditional per-tile load below).
    int const k_scale_bsz = params.scale_block_size;
    float const dq_scale_q =
        k_scale_bsz
            ? scaleQ_base[(get<0>(blk_qv) * get<0>(TileShapeQK{}) + get_sub_group_id() * q_sg_tile) / k_scale_bsz]
            : params.qscale[0];

    // Strength-reduce the per-K-tile K-scale index to two loop-invariant shifts,
    //   index(K) = (K << ksc_lsh) >> ksc_rsh
    // so the loop body carries no branch at all. Selecting between the
    // index-is-K / shift / divide forms inside the body cost three branches per
    // tile. Power-of-two block sizes only (static_assert'd at the launch sites).
    int const kTileKShift = __builtin_ctz(unsigned(int(get<1>(TileShapeQK{}))));
    int const k_scale_shift = k_scale_bsz ? __builtin_ctz(unsigned(k_scale_bsz)) : 0;
    int const ksc_lsh = k_scale_shift < kTileKShift ? kTileKShift - k_scale_shift : 0;
    // rsh = 31 pins the index at 0 for the per-tensor case.
    int const ksc_rsh = k_scale_bsz ? (k_scale_shift > kTileKShift ? k_scale_shift - kTileKShift : 0) : 31;
    // Per-tensor mode redirects the pointer at the scalar K scale so the load
    // still needs no guard; dq_scale_q above dropped its kscale factor for it.
    // __restrict__ lets the compiler hoist the pointer and reorder the scale load
    // clear of the GEMM/accumulator stores.
    float const* __restrict__ k_scale_ptr = k_scale_bsz ? scaleK_base : params.kscale;
    // Pre-multiplied so the load -> qk_scale chain is a single multiply.
    float const dq_qk_scale = dq_scale_q * params.scale;

    // The per-K K-scale load is a fresh L1/L2 miss every iteration (1181
    // distinct scales, no reuse within a workgroup), and GEMM1 is far too short
    // to hide ~200 cycles of L2 latency, so a load issued at the top of the body
    // stalls the softmax's qk_scale. Software-pipeline it instead: hold the
    // *next* tile's scale in a register, loaded right after the current scale is
    // consumed so its latency overlaps softmax + GEMM2 + the split barrier.
    auto k_scale_load = [=](int K) -> float { return k_scale_ptr[(K << ksc_lsh) >> ksc_rsh]; };
    float k_scale_curr = (blk_k0 < blk_k1) ? k_scale_load(blk_k0) : 1.0f;

    // Preload the first K tile's raw (un-reordered) registers for the
    // wide-B-vector GEMM1 path; subsequent tiles are loaded at the end of
    // each mainloop_body call (see below).
    if constexpr (preload_k) {
      if constexpr (CachedKV) {
        if (blk_k0 < kblocks_cache) {
          if constexpr (!PagedKV) {
            copy(copy_k_cache, prepared_k_cache[0], tKrK);
          } else {
            copy(copy_k_cache, tKgK_cache(_, _, _, get_physical_k_tile(blk_k0, batch_offset, tiles_per_page), 0),
                 tKrK);
          }
        } else if (blk_k1 > kblocks_cache) {
          copy(copy_k, prepared_k[0], tKrK);
          prepared_k[0] += k_seq_delta(kv_stride);
        }
      } else if (blk_k1 > kblocks_cache) {
        copy(copy_k, prepared_k[0], tKrK);
        prepared_k[0] += k_seq_delta(kv_stride);
      }
    }

    // Matches upstream's is_any_of_v<ElementQ, e4m3, e5m2> gate: P and V share
    // the same quantized operand format on this path (kQuantP), so reuse it.
    constexpr bool preload_v = kQuantP;

    /* Main loop body */
    auto mainloop_body = [&](auto cached_k, auto is_last_block, int K, auto& copy_k_cur,
                             auto& copy_v_cur, auto& prefetch_v_cur, auto& tKgK_cur, auto& tVgV_cur,
                             auto& pVgV_cur) {
      /* Split barrier to keep threads together; causal K-block counts are
         subgroup-divergent, so only sync within the subgroup then. */
      constexpr auto barrier_scope = CausalMask ? ScopeSubgroup : ScopeWorkgroup;
      barrier_arrive(barrier_scope);
      constexpr bool is_cache = decltype(cached_k)::value;
      constexpr bool IsLastBlock = decltype(is_last_block)::value;

      int k_idx;
      if constexpr (is_cache) {
        k_idx = K;
        if constexpr (PagedKV) {
          k_idx = get_physical_k_tile(K, batch_offset, tiles_per_page);
        }
      } else {
        k_idx = K - kblocks_cache;
      }

      /* Load+reorder V[vv] into tArV; shared by the preload_v pipeline (issued
         ahead of the softmax) and the non-preload in-loop path below. */
      auto load_v = [&](int vv) {
        if constexpr (is_cache) {
          if constexpr (!PagedKV) {
            copy(copy_v_cache, prepared_v_cache[vv], tVrV);
            prepared_v_cache[vv] += v_seq_delta(kv_stride);
          } else {
            copy(copy_v_cur, tVgV_cur(_, _, _, vv, k_idx), tVrV);
          }
        } else {
          copy(copy_v, prepared_v[vv], tVrV);
          prepared_v[vv] += v_seq_delta(kv_stride);
        }
        reorder(tVrV, tArV);
      };

      /* V prefetch for a later iteration */
      if constexpr (!is_cache) {
        prefetch(prefetch_v, prepared_pv);
        prepared_pv += v_seq_delta(kv_stride);
      }

      /* Q/K dequant scales are folded into the softmax scale; the additive terms
         further down are pre-divided by them so S itself stays unscaled. The
         scale itself was software-pipelined: k_scale_curr was loaded during the
         previous iteration, so no global-load latency lands here. */
      float const k_scale =
#if SAGE_V2_NO_QK_SCALE
          1.0f;
#else
          k_scale_curr;
#endif
      // Preload the NEXT tile's scale now (before GEMM1) so its ~200-cycle
      // L2-miss latency hides behind this iteration's softmax + GEMM2 + barrier
      // instead of stalling the next softmax. The guard is only false on the
      // peeled final tile (and in the cache loop when there is no new-KV
      // segment), where no next scale is ever consumed.
#if !SAGE_V2_NO_QK_SCALE
      // The non-peeled new-KV body only ever runs with K <= blk_k1-2, so the
      // guard is dead there and only costs a branch in the hot loop.
      // One load, one condition: the two arms were identical
      // (bugprone-branch-clone). The constexpr case preloads unconditionally,
      // the peeled/cache case only while a next tile exists.
      if ((!is_cache && !IsLastBlock) || (K + 1 < blk_k1)) {
        k_scale_curr = k_scale_load(K + 1);
      }
#endif
      float const dq_qk = dq_scale_q * k_scale;
      ElementS qk_scale = dq_qk_scale * k_scale;

      // Preload V[0] ahead of GEMM 1 so its load+reorder latency hides behind the
      // whole DPAS chain. Moving it down to just before the softmax (where
      // upstream puts it) measured -2.9%.
      if constexpr (preload_v) {
        load_v(0);
      }

      /* GEMM 1: S = Q(FP8) * K(FP8)^T -> FP32. When preload_k, tKrK already
         holds this iteration's raw K (see the initial preload above and the
         end-of-iteration reload below), and the wide-B-vector DPAS path
         consumes it directly, skipping the per-D reorder(). */
      CUTLASS_PRAGMA_UNROLL
      for (int D = 0; D < DTiles; D++) {
        if constexpr (!preload_k) {
          if constexpr (is_cache) {
            if constexpr (!PagedKV) {
              copy(copy_k_cache, prepared_k_cache[D], tKrK);
              prepared_k_cache[D] += k_seq_delta(kv_stride);
            } else {
              copy(copy_k_cur, tKgK_cur(_, _, _, k_idx, D), tKrK);
            }
          } else {
            copy(copy_k, prepared_k[D], tKrK);
            prepared_k[D] += k_seq_delta(kv_stride);
          }
          reorder(tKrK, tSrK);
        }

        auto const& tSrQ_d = tSrQ_arr[D];
        if constexpr (preload_k) {
          for_each(make_seq<kAtomsPerD>{}, [&](auto k) {
            constexpr int KAtom = decltype(k)::value;
            gemm_qk_wide_b<KAtom == 0, KAtom>(tSrQ_d(_, _, k), tKrK, tSrS);
          });
        } else if (D == 0) {
          cute::gemm(mma_qk.without_acc(), tSrQ_d(_, _, 0), tSrK(_, _, 0), tSrS);
          CUTLASS_PRAGMA_UNROLL
          for (int k = 1; k < kAtomsPerD; k++) {
            cute::gemm(mma_qk, tSrQ_d(_, _, k), tSrK(_, _, k), tSrS);
          }
        } else {
          cute::gemm(mma_qk, tSrQ_d, tSrK, tSrS);
        }
      }

      /* K prefetch for a later iteration */
      if constexpr (is_cache) {
        CUTLASS_PRAGMA_UNROLL
        for (int VV = 0; VV < VTiles; VV++) {
          prefetch(prefetch_v_cur, pVgV_cur(_, _, _, VV, k_idx));
        }
      } else {
        prefetch(prefetch_k, prepared_pk);
        prepared_pk += k_seq_delta(kv_stride);
      }

      /* Causal masking - only in non-cache mode; only possible on this
         invocation's last K tile, so IsLastBlock compiles it out elsewhere.
         Nested (not folded into the outer condition) so CausalMask still
         exclusively selects this branch over FullMask below, as before. */
      if constexpr (!is_cache && CausalMask) {
        if constexpr (IsLastBlock) {
        if (K == total_blk - 1) {
          Tensor cPgP = make_identity_tensor(make_shape(seq_len, seq_len));
          Tensor gP = local_tile(cPgP, take<0, 2>(TileShapeQK{}), make_coord(get<0>(blk_qv), K));
          auto cS_thread = thr_mma_qk.partition_C(gP);
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < tSrS.size(); ++i) {
            int row_idx = get<0>(cS_thread(i));
            int col_idx = get<1>(cS_thread(i));
            if (col_idx - seq_len_kv_cache - full_tile_offset > row_idx - discard_seq_coord) {
              tSrS(i) = ElementS(-INFINITY);
            }
          }
        }
        }
      } else {
        if constexpr (FullMask) {
          float const inv_qk_scale = 1.0f / qk_scale;
          Tensor cPgP = make_identity_tensor(make_shape(seq_len, seq_len));
          Tensor gP = local_tile(cPgP, take<0, 2>(TileShapeQK{}), make_coord(get<0>(blk_qv), K));
          auto cS_thread = thr_mma_qk.partition_C(gP);
          int row_idx_begin = get<0>(cS_thread(0));
          int row_idx_end = row_idx_begin + q_sg_tile;
          int col_idx_begin = get<1>(cS_thread(0));
          int col_idx_end = col_idx_begin + get<1>(TileShapeQK{});
          if (row_idx_end <= seq_len && col_idx_end <= seq_len) {
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < tSrS.size(); ++i) {
              int row_idx = get<0>(cS_thread(i));
              int col_idx = get<1>(cS_thread(i));
              tSrS(i) += ElementS(params.mask[col_idx + row_idx * seq_len] * inv_qk_scale);
            }
          } else {
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < tSrS.size(); ++i) {
              int row_idx = get<0>(cS_thread(i));
              int col_idx = get<1>(cS_thread(i));
              tSrS(i) += (row_idx < seq_len && col_idx < seq_len)
                             ? ElementS(params.mask[col_idx + row_idx * seq_len] * inv_qk_scale)
                             : ElementS(-INFINITY);
            }
          }
        }
      }

      /* k masking for remainder tiles; only possible on this invocation's last
         K tile, so IsLastBlock compiles it out elsewhere. */
      if constexpr (!is_cache && IsLastBlock) {
        if (check_remainder_k && K == total_blk - 1) {
          FragSCol k_rem_mask;
          int k_val = get<0>(tKgK_cur(0, 0, 0, k_idx, 0)) + kblocks_cache * get<1>(TileShapeQK{});
          int k = k_val + get_sub_group().get_local_id()[0];
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < k_rem_mask.size(); i++, k += intel::sg_size) {
            k_rem_mask(i) = (k < seq_len) ? ElementS(sycl::nan(0u)) : ElementS(-INFINITY);
          }
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < tSrS.size(); i++) {
            tSrS(i) = sycl::fmin(tSrS(i), broadcast<1>(k_rem_mask, tSrS, i));
          }
        }
      }

      /* Softmax. tArA rescaling is fused into the GEMM2 VTile loop below. */
      auto [rescale, subgroup_needs_rescale, tS_partial_sum] = softmax(tSrS, tA_max, qk_scale);
      // Skipping the rescale once the row max has settled is worth ~16%: it elides a
      // read-modify-write of the whole O accumulator ahead of the GEMM 2 DPAS chain,
      // and the skipped factor is exactly 1.0 so the result is unchanged. Only the
      // very first tile of a fresh accumulator is exempt; when blk_k0 > 0 the
      // accumulators carry over from a previous call and must still rescale.
      bool const rescale_A = !(blk_k0 == 0 && K == 0) && subgroup_needs_rescale;
      auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
      constexpr int kSumSize = decltype(tA_sum.size())::value;
      constexpr bool kSumDivVT = (kSumSize % VTiles == 0);
      constexpr int kSumPerVT = kSumDivVT ? (kSumSize / VTiles) : 0;
      // Unconditional (as upstream): when no lane raised its max, rescale is
      // exactly 1.0, so a select would only cost an extra instruction per row.
      // The tArA rescale below stays guarded - there it spans 128 floats.
      if constexpr (!kSumDivVT) {
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < kSumSize; i++) {
          tA_sum(i) = tA_sum(i) * group_broadcast(sg, rescale(0), i) + tS_partial_sum(i);
        }
      }

      /* Convert P to the GEMM2 A operand. */
      reorder(tSrS, tArP);

      // Load the raw K registers for K+1 now, so tKrK is ready when the next
      // mainloop_body call's GEMM1 (wide-B-vector path) needs it.
      if constexpr (preload_k) {
        if constexpr (is_cache) {
          if (K + 1 < kblocks_cache) {
            if constexpr (!PagedKV) {
              copy(copy_k_cache, prepared_k_cache[0], tKrK);
              prepared_k_cache[0] += k_seq_delta(kv_stride);
            } else {
              int const k_idx_next = get_physical_k_tile(K + 1, batch_offset, tiles_per_page);
              copy(copy_k_cache, tKgK_cache(_, _, _, k_idx_next, 0), tKrK);
            }
          } else if (blk_k1 > kblocks_cache) {
            copy(copy_k, prepared_k[0], tKrK);
            prepared_k[0] += k_seq_delta(kv_stride);
          }
        } else if constexpr (!IsLastBlock) {
          copy(copy_k, prepared_k[0], tKrK);
          prepared_k[0] += k_seq_delta(kv_stride);
        }
      }

      /* GEMM 2: A += P * V, split in v dimension. The V dequant scale is
         per-channel, so it is applied once in apply_v_dequant() instead of
         here. */
      // for_each (not a pragma-unrolled loop) so VV is a constant expression and
      // the V-preload pipeline guard below is compiled out instead of branching.
      for_each(make_seq<VTiles>{}, [&](auto vv) {
        constexpr int VV = decltype(vv)::value;
        if constexpr (!preload_v) {
          load_v(VV);
        }

        if (rescale_A) {
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < tArA.size() / VTiles; i++) tArA(_, _, _, VV)(i) *= broadcast<0>(rescale, tArA, i);
        }
        if constexpr (kSumDivVT) {
          CUTLASS_PRAGMA_UNROLL
          for (int j = 0; j < kSumPerVT; j++) {
            int const i = VV * kSumPerVT + j;
            tA_sum(i) = tA_sum(i) * group_broadcast(sg, rescale(0), i) + tS_partial_sum(i);
          }
        }
        // Accumulating straight into tArA rather than through a short-chain
        // temporary is ~20% faster, and still measures cos 0.9974 at 1181 K tiles.
        cute::gemm(mma_pv, tArP, tArV, tArA(_, _, _, VV));

        // Pipeline: load the next VTile's V while this VTile's GEMM2 DPAS
        // chain is still in flight, instead of loading it up front serially.
        if constexpr (preload_v && VV + 1 < VTiles) {
          load_v(VV + 1);
        }
      });

      /* Cache K prefetch (still on the legacy coordinate path) */
      if constexpr (is_cache) {
        int K_next = K + Stages;
        if (K_next < kblocks_cache) {
          int physical_K_next = K_next;
          if constexpr (PagedKV) {
            physical_K_next = get_physical_k_tile(K_next, batch_offset, tiles_per_page);
          }
          for (int D = 0; D < size<4>(pKgK_cache); D++) {
            prefetch(prefetch_k_cache, pKgK_cache(_, _, _, physical_K_next, D));
          }
        }
      }

      barrier_wait(barrier_scope);
    };

    /* Main loop, blocked in k. The new-KV loop peels its last iteration so the
       causal/remainder masking (IsLastBlock) is compiled out everywhere else. */
    if constexpr (CachedKV) {
      for (int K = blk_k0; K < kblocks_cache; K++) {
        mainloop_body(std::bool_constant<true>{}, std::bool_constant<false>{}, K,
                      copy_k_cache, copy_v_cache, prefetch_v_cache, tKgK_cache, tVgV_cache, pVgV_cache);
      }
    }

    {
      int const new_start = (blk_k0 > kblocks_cache ? blk_k0 : kblocks_cache);
      int K = new_start;
      for (; K < blk_k1 - 1; K++) {
        mainloop_body(std::bool_constant<false>{}, std::bool_constant<false>{}, K, copy_k, copy_v,
                      prefetch_v, tKgK, tVgV, pVgV);
      }
      if (K < blk_k1) {
        mainloop_body(std::bool_constant<false>{}, std::bool_constant<true>{}, K, copy_k, copy_v,
                      prefetch_v, tKgK, tVgV, pVgV);
      }
    }
  }

  // Per-channel V dequantization (SageAttention2 `per_channel_fp8`): the V
  // scale depends only on the head-dim channel, so the whole K loop can run
  // unscaled and the accumulator is scaled once here. Must be called after the
  // last mainloop invocation for this output tile and before the epilogue.
  CUTLASS_DEVICE void apply_v_dequant(FragA& tArA, int blk_v, int thr_id) const {
#if SAGE_V2_NO_V_DEQUANT
    return;
#endif
    // No 1/kPScale here: tA_sum carries the same kPScale factor (see softmax),
    // so the two cancel exactly in the epilogue's O/sum divide.
    if (scaleV_base == nullptr) return;

    constexpr int kNPV = decltype(get<1>(TileShapePV{}))::value;

    TiledMMAPV mma_pv{};
    auto thr_mma_pv = mma_pv.get_slice(thr_id);
    Tensor cPV = make_identity_tensor(select<0, 1>(TileShapePV{}));
    auto tAcA = thr_mma_pv.partition_C(cPV);

    int const d_base = blk_v * kNPV * VTiles;
    CUTLASS_PRAGMA_UNROLL
    for (int VV = 0; VV < VTiles; VV++) {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < tArA.size() / VTiles; i++) {
        int const d = d_base + VV * kNPV + get<1>(tAcA(i));
        tArA(_, _, _, VV)(i) *= ElementA(scaleV_base[d]);
      }
    }
  }

  // Single step of blocked softmax. The Q*K scale and the P quantization scale
  // are folded into the exponent, so S never needs a separate scaling pass.
  // Returns the accumulator rescale factors, a subgroup-uniform flag that is
  // false when no lane produced a new row maximum, and the per-lane vertical
  // partial sum (the caller folds it into tA_sum).
  CUTLASS_DEVICE
  auto softmax(FragS& tS,
               FragARow& tS_max,
               ElementS qk_scale) {
    auto tS_bmax = reduce<1, ReduceMode::Full, /*EnableFast64Rows=*/!CausalMask>(tS, sycl::maximum<void>{});

    FragARow rescale;
    // subgroup_any_less() fuses the compare + cross-lane "any" into a single hardware
    // instruction (see upstream xe_fmha_fwd_mainloop.hpp), cheaper than a scalar OR
    // followed by a separate sycl::any_of_group() reduction.
    uint32_t subgroup_needs_rescale = 0;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS_max.size(); i++) {
      // tS_max is carried biased by -log2(kPScale): the P quantization scale then
      // rides in the exponent for free (one mad here instead of a mul plus a whole
      // second max_adj vector). Every consumer of tS_max sees only differences of
      // maxima, so the bias cancels - including the epilogue's LSE, where it is
      // offset exactly by tA_sum coming out kPScale times larger.
      ElementA scaled_bmax = kQuantSoftmax ? ElementA(qk_scale * tS_bmax(i) - kLog2PScale)
                                           : ElementA(qk_scale * tS_bmax(i));
      ElementA new_max = sycl::max(tS_max(i), scaled_bmax);
      subgroup_needs_rescale |= MHA_NAMESPACE::collective::subgroup_any_less(tS_max(i), new_max);
      // exp2 deferred: this difference is exactly 0 in every lane when no row
      // max moved (the common case once the max settles), so the extended-math
      // op can be skipped outright below.
      rescale(i) = tS_max(i) - new_max;
      tS_max(i) = new_max;
    }
    if (subgroup_needs_rescale) {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < rescale.size(); i++) {
        rescale(i) = sycl::native::exp2(rescale(i));
      }
    } else {
      fill(rescale, ElementA(1));
    }

    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS.size(); i++) {
      tS(i) = qk_scale * tS(i) - broadcast<0>(tS_max, tS, i);
    }
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS.size(); i++) {
      tS(i) = sycl::native::exp2(tS(i));
    }

    // Left scaled by kPScale on purpose; it cancels against the accumulator in
    // the epilogue's O/sum divide (see apply_v_dequant).
    auto tS_partial_sum = reduce<1, ReduceMode::Vertical>(tS, sycl::plus<void>{});

    return cute::make_tuple(rescale, subgroup_needs_rescale, tS_partial_sum);
  }
};
}  // namespace cutlass::fmha::collective
