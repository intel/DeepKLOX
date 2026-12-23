// Copyright (C) 2026 Intel Corporation, All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Dense BF16-score Sage V3 FMHA mainloop with transposed QK (S^T = K Q^T, O^T =
// V^T P^T; building blocks in sage_v3_tqk.hpp). Expects K / V^T panels and
// their scales stored by the quantizers of sage_v3_tqk_quant.hpp.
#pragma once

#include <type_traits>

#include "cute/algorithm/functional.hpp"
#include "cute/algorithm/gemm.hpp"
#include "cute/algorithm/subgroup_algorithms.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cute/util/sycl_vec.hpp"
#include "cutlass/cutlass.h"
#include "sage_v3_tqk.hpp"

namespace sage_v3_tqk::collective {

using namespace cute;

// Lazy-rescale threshold: a row moves its running max once a panel max exceeds
// it by more than this (log2 units).
constexpr int kLazyTau = 8;
// Folded producer (Fold): the QK accumulator starts at da = 0.5 + (wm + delta)
// / 2W per row (wm: the running max of the row's scores at the last refresh,
// W = kFoldW), so the window u in [0.5, 1) covers scores [wm + delta - W, wm +
// delta]. The one-op producer is exact while every panel's row min u is in
// [kWinLo, kWinHi] (its max in the window, its E2M1-visible keys too); a
// sub-group with a panel outside is recomputed unfolded (FoldPass 2).
constexpr float kWinDelta = 10.f;
// Window top above the running max at a refresh (wm is then the max of many
// panels).
constexpr float kWinDelta1 = 4.f;
constexpr int kFoldW = sage_v3_online_p_mxfp4::tqk::kFoldW;
constexpr float kFold2W = float(2 * kFoldW);
constexpr float kWinLo = 0.5f, kWinHi = 1.f - 4.8f / kFold2W;
// Fold: rows whose softmax mass sits on fewer than this many keys (row sum /
// largest P) are recomputed unfolded.
constexpr float kFoldMinKeys = 32.f;
// Fold: the first running max is put on a quarter-log2 grid plus this / 128
// (kFoldPhaseB on lanes 4i + 3), so the P of a row keep their offsets from the
// E2M1 rounding thresholds.
constexpr float kFoldPhase = 20.f, kFoldPhaseB = 24.f;
// Fold tail panels: lazy-rescale threshold (above the window top).
constexpr float kFoldTau =
    kWinDelta + 1.f > float(kLazyTau) ? kWinDelta + 1.f : float(kLazyTau);

// Stages: K / V prefetch depth in panels. 64-key panels, head dim 128, 16 query
// rows per sub-group.
// Fold: Q was quantized as -(CA / 2^fold_exponent) Q (fused sageattn_v3 call,
// quantize_qk_rows with fold_multiplier), CA = qk / 32; the kernel applies
// 2^fold_exponent through the Q scales and forms P without the mad.sat.
template <int Stages_, bool AssumeAlignedK_, class TiledMMAQK_,
          class TiledMMAPV_, class TensorQ_, class TensorK_, class TensorV_,
          class TensorScaleQ_, class TensorScaleK_, class TensorScaleV_,
          int FoldPass_ = 0>
struct FMHAFwdMainloop {
  // FoldPass 1: the folded loop (Fold), listing the sub-groups it cannot
  // finish; 2: the unfolded loop over those sub-groups (unscaled Q); 0: plain.
  static constexpr int FoldPass = FoldPass_;
  static constexpr bool Fold = FoldPass_ == 1;
  static constexpr int Stages = Stages_;
  using TiledMMAQK = TiledMMAQK_;
  using TiledMMAPV = TiledMMAPV_;
  using TileShapeQK = decltype(TiledMMAQK{}.tile_mnk());
  using TileShapePV = decltype(TiledMMAPV{}.tile_mnk());
  static constexpr int VTiles = 1;
  static constexpr int DTiles = VTiles *
                                decltype(get<1>(TileShapePV{}))::value /
                                decltype(get<2>(TileShapeQK{}))::value;
  using SubgroupLayoutQK = decltype(TiledMMAQK{}.get_atom_layout_mnk());
  using SGPerWG = decltype(product(
      take<1, 4>(shape(typename TiledMMAQK::ThrLayoutVMNK{}))));

  using TensorQ = TensorQ_;
  using TensorK = TensorK_;
  using TensorV = TensorV_;
  using TensorScaleQ = TensorScaleQ_;
  using TensorScaleK = TensorScaleK_;
  using TensorScaleV = TensorScaleV_;
  using TensorQ2D =
      decltype(TensorQ_{}(append<rank_v<TensorQ_>>(make_coord(_, _), 0)));
  using TensorK2D =
      decltype(TensorK_{}(append<rank_v<TensorK_>>(make_coord(_, _), 0)));
  using TensorV2D =
      decltype(TensorV_{}(append<rank_v<TensorV_>>(make_coord(_, _), 0)));
  using TensorScaleQ2D = decltype(TensorScaleQ_{}(
      append<rank_v<TensorScaleQ_>>(make_coord(_, _), 0)));
  using TensorScaleK2D = decltype(TensorScaleK_{}(
      append<rank_v<TensorScaleK_>>(make_coord(_, _), 0)));
  using TensorScaleV2D = decltype(TensorScaleV_{}(
      append<rank_v<TensorScaleV_>>(make_coord(_, _), 0)));
  using ElementScaleQ = typename TensorScaleQ::element_type;

  template <typename TiledMMA>
  using FragC = decltype(TiledMMA{}.get_slice(0).partition_sg_fragment_C(
      make_identity_tensor(select<0, 1>(TiledMMA{}.tile_mnk()))));
  using FragS = FragC<TiledMMAQK>;
  using FragSPartialRow =
      decltype(reduce<1, ReduceMode::Vertical>(FragS{}, sycl::plus<void>{}));
  using ElementS = typename TiledMMAQK::ValTypeD;
  using SingleFragA = FragC<TiledMMAPV>;
  using FragA = expand_sg_fragment_t<SingleFragA, 1, VTiles>;
  using FragARow = decltype(reduce<1>(FragA{}, sycl::plus<void>{}));
  using ElementA = typename TiledMMAPV::ValTypeD;

  static constexpr bool AssumeAlignedK = AssumeAlignedK_;
  static constexpr int BLK_Q = get<0>(TileShapeQK{});
  static constexpr int BLK_K = get<1>(TileShapeQK{});
  static constexpr int BLK_QK_D = get<2>(TileShapeQK{});
  static constexpr int ATOM_Q =
      get<1>(typename TiledMMAQK::ThrLayoutVMNK{}.shape());
  static constexpr int ATOM_K =
      get<2>(typename TiledMMAQK::ThrLayoutVMNK{}.shape());
  static constexpr int SG_Q = ceil_div(BLK_Q, ATOM_Q);
  static_assert(SG_Q == 16 && DTiles == 1 && BLK_K == 64 && BLK_QK_D == 128 &&
                VTiles == 1);

  struct Arguments {
    ElementS const scale;
    // FoldPass 1 / 2: the sub-groups to recompute, per head (heads x q tiles
    // x SGPerWG, see TqkXeFMHAFwdKernel), and their count per head (zero
    // before pass 1), followed by heads more counts that only the pre-pass
    // and pass 1 add to (read by fold_wrap_guard).
    int *fold_list = nullptr;
    int *fold_count = nullptr;
    // FoldPass 1: heads with a nonzero entry are skipped (their sub-groups are
    // listed already, see fold_predict).
    int const *fold_skip = nullptr;
  };
  using Params = Arguments;
  struct SharedStorage {};

  Params params;

  FMHAFwdMainloop(Params const &params_, SharedStorage &) : params(params_) {}

  static constexpr Params to_underlying_arguments(Arguments const &args,
                                                  void * /* workspace */) {
    constexpr double kLog2e = 1.4426950408889634074;
    return Params{args.scale * static_cast<ElementS>(kLog2e), args.fold_list,
                  args.fold_count, args.fold_skip};
  }

  CUTLASS_HOST_DEVICE static bool can_implement(Arguments const &) {
    return true;
  }

  // Mode 0: the unfolded loop. Mode 1 (Fold): the folded loop, one-op
  // producer; returns true, without storing anything, when a panel left its
  // window (the sub-group's rows are then recomputed in Mode 0).
  template <int Mode = 0, typename QVCoord, typename PanelHook>
  CUTLASS_DEVICE bool operator()(
      TensorQ2D const &Q_2D, // (q,d)
      TensorK2D const &K_2D, // (k,d)
      TensorV2D const &V_2D, // (d,k)
      FragA &tArA, // O^T handed to the epilogue in its (q,v) fragment layout
      FragARow &tA_max,        // row max (log2 domain)
      FragSPartialRow &tA_sum, // row sum, lane 0 of each row's partial
      QVCoord blk_qv,
      int blk_k1, // number of K panels
      int thr_id,
      int seq_len, // logical K / V length
      TensorScaleQ2D const &scaleQ, TensorScaleK2D const &scaleK,
      TensorScaleV2D const &scaleV,
      PanelHook const
          &panel_hook) { // called with each trip index of the K loop
    constexpr int blk_k0 = 0;
    int const total_blk =
        blk_k1; // the panels of this work-group are [0, total_blk)
    auto tile_shape_v =
        make_shape(get<1>(TileShapePV{}) * C<VTiles>{}, get<2>(TileShapePV{}));
    Tensor cK = make_identity_tensor(K_2D.shape()); // (k,d)
    Tensor cV = make_identity_tensor(V_2D.shape()); // (v,k)
    Tensor gV =
        local_tile(cV, tile_shape_v, make_coord(get<1>(blk_qv), _)); // (v,k,K)
    auto tile_shape_k =
        make_shape(get<1>(TileShapeQK{}), get<2>(TileShapeQK{}) * C<DTiles>{});
    Tensor gK_prefetch =
        local_tile(cK, tile_shape_k, make_coord(_, 0)); // (k,d,K)

    static_assert(Mode == 0 || Fold);
    constexpr bool kFast = Mode == 1;
    bool bad = false;
    auto prefetch_k = make_block_2d_prefetch<SGPerWG{}>(tile_shape_k, K_2D);
    auto prefetch_v = make_block_2d_prefetch<SGPerWG{}>(tile_shape_v, V_2D);
    // FoldPass 2 remaps thr_id to the listed rows: the work-group's prefetch
    // shares go by the hardware work-item instead.
    int const pf_id = FoldPass == 2 ? int(ThreadIdxX()) : thr_id;
    auto pKgK = prefetch_k.get_slice(pf_id).partition_S(gK_prefetch);
    auto pVgV = prefetch_v.get_slice(pf_id).partition_S(gV);
    // Two-panel prefetches of the trip: K of panels K + Stages, + 1 in its
    // first step, V in its second.
    auto tile_shape_k2 = make_shape(get<1>(TileShapeQK{}) * _2{},
                                    get<2>(TileShapeQK{}) * C<DTiles>{});
    auto tile_shape_v2 = make_shape(get<1>(TileShapePV{}) * C<VTiles>{},
                                    get<2>(TileShapePV{}) * _2{});
    auto prefetch_k2 = make_block_2d_prefetch<SGPerWG{}>(tile_shape_k2, K_2D);
    auto prefetch_v2 = make_block_2d_prefetch<SGPerWG{}>(tile_shape_v2, V_2D);
    auto pKgK2 = prefetch_k2.get_slice(pf_id).partition_S(
        local_tile(cK, tile_shape_k2, make_coord(_, 0)));
    auto pVgV2 = prefetch_v2.get_slice(pf_id).partition_S(
        local_tile(cV, tile_shape_v2, make_coord(get<1>(blk_qv), _)));
    const auto subgroup_id = thr_id / intel::sg_size;

    // Submodule payload advancement is coordinate-form: K operands walk mode0 =
    // sequence, V walks mode1.
    auto k_seq_delta = [](auto n) { return make_coord(n, _0{}); };
    auto v_seq_delta = [](auto n) { return make_coord(_0{}, n); };

    auto prepared_pk = prepare_payloads(prefetch_k, pKgK(_, _, _, 0));
    auto prepared_pv = prepare_payloads(prefetch_v, pVgV(_, _, _, 0));
    auto prepared_pk2 = prepare_payloads(prefetch_k2, pKgK2(_, _, _, 0));
    auto prepared_pv2 = prepare_payloads(prefetch_v2, pVgV2(_, _, _, 0));
    constexpr int kv_stride = get<1>(TileShapeQK{});
    int const k_rows = int(size<0>(K_2D));
    constexpr int k_start = blk_k0;

    prepared_pk2 += k_seq_delta((k_start + Stages) * kv_stride);
    prepared_pv2 += v_seq_delta((k_start + Stages) * kv_stride);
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

    fill(tA_max, cutlass::platform::numeric_limits<ElementA>::lowest());
    clear(tA_sum);
    static_assert(decltype(tA_sum.size())::value == 16);
    int const k_first = blk_k0;
    {
      // S^T = K Q^T, O^T = V^T P^T (layouts: sage_v3_tqk.hpp; K / V / scale
      // prepacks: tqk_* in the device header).
      namespace tq = sage_v3_online_p_mxfp4::tqk;
      auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
      int const lane = int(sg.get_local_id()[0]);
      int const sg_q0 = get<0>(blk_qv) * BLK_Q + (subgroup_id / ATOM_K) * SG_Q;
      // Q^T (B operand, GRF w lane n = word w of row n) and its B scales, once
      // per tile.
      tq::U32x16 qt;
      {
        int const q_rows = int(size<0>(Q_2D));
        auto qt_2d = make_tensor(
            make_gmem_ptr(reinterpret_cast<uint32_t const *>(
                raw_pointer_cast(Q_2D.data()))),
            make_layout(make_shape(q_rows, Int<16>{}),
                        make_stride(int64_t(stride<0>(Q_2D)) / 8, Int<1>{})));
        auto copy_qt =
            make_block_2d_copy(XE_LOAD_2D_TRANSPOSE<32, 16, 16>{}, qt_2d);
        Tensor c_qt = make_identity_tensor(make_shape(q_rows, Int<16>{}));
        auto pq = prepare_payloads(
            copy_qt, copy_qt.get_slice(0).partition_S(local_tile(
                         c_qt, Shape<_16, _16>{}, make_coord(sg_q0 / 16, 0))));
        auto qtt = make_tensor(make_rmem_ptr(reinterpret_cast<uint32_t *>(&qt)),
                               make_layout(Int<16>{}));
        copy(copy_qt, pq, qtt);
      }
      tq::ScaleB qs[2];
      {
        auto const *qsb =
            reinterpret_cast<uint8_t const *>(raw_pointer_cast(scaleQ.data()));
        int const row = sg_q0 + lane;
        bool const ok = row < int(size<0>(scaleQ));
        int64_t const gs = int64_t(stride<1>(scaleQ));
        int const qe = kFast ? tq::fold_exponent(float(params.scale)) : 0;
        auto qsc = [&](int g) {
          int const e = (ok ? int(qsb[row + g * gs]) : 127) + qe;
          return uint8_t(e < 0 ? 0 : e);
        };
        CUTLASS_PRAGMA_UNROLL
        for (int h = 0; h < 2; ++h) {
          qs[h][0] = qsc(2 * h);
          qs[h][1] = 127;
          qs[h][2] = qsc(2 * h + 1);
          qs[h][3] = 127;
        }
      }
      // K / V scales: 256 B per panel (4 rows of 64 B).
      int const s_rows = k_rows / 16;
      auto ks_2d = make_tensor(make_gmem_ptr(reinterpret_cast<uint32_t const *>(
                                   raw_pointer_cast(scaleK.data()))),
                               make_layout(make_shape(s_rows, Int<16>{}),
                                           make_stride(Int<16>{}, Int<1>{})));
      auto vs_2d = make_tensor(make_gmem_ptr(reinterpret_cast<uint32_t const *>(
                                   raw_pointer_cast(scaleV.data()))),
                               make_layout(make_shape(s_rows, Int<16>{}),
                                           make_stride(Int<16>{}, Int<1>{})));
      auto copy_ks = make_block_2d_copy(XE_LOAD_2D<32, 8, 16>{},
                                        ks_2d); // K scales of two panels
      auto copy_vs = make_block_2d_copy(XE_LOAD_2D<32, 8, 16>{},
                                        vs_2d); // V scales of two panels
      Tensor c_s = make_identity_tensor(make_shape(s_rows, Int<16>{}));
      auto pks = prepare_payloads(
          copy_ks, copy_ks.get_slice(0).partition_S(
                       local_tile(c_s, Shape<_8, _16>{}, make_coord(0, 0))));
      pks += k_seq_delta(4 * k_start);
      auto pvs = prepare_payloads(
          copy_vs, copy_vs.get_slice(0).partition_S(
                       local_tile(c_s, Shape<_8, _16>{}, make_coord(0, 0))));
      pvs += k_seq_delta(4 * k_start);
      // K / V^T panels: one 64 B x 64-row VNNI load each (rows of 64 B, panel p
      // = rows 64p..64p+63).
      int const v_rows = int(size<1>(V_2D));
      int *pkw = __builtin_IB_subgroup_createBlock2DAddressPayload(
          reinterpret_cast<long>(raw_pointer_cast(K_2D.data())), 63, k_rows - 1,
          63, 0, 64 * k_start, 64, 64, 1);
      int *pvw = __builtin_IB_subgroup_createBlock2DAddressPayload(
          reinterpret_cast<long>(raw_pointer_cast(V_2D.data())), 63, v_rows - 1,
          63, 0, 64 * k_start, 64, 64, 1);

      tq::U32x4 ones;
      cute::intel::uint ones_scale;
      tq::init_ones(ones, ones_scale);
      tq::F32x8 ot[16];
      CUTLASS_PRAGMA_UNROLL
      for (int m = 0; m < 16; ++m)
        ot[m] = tq::F32x8(0.f);
      tq::F32x8 den(0.f);
      tq::U32x8 ks; // K scales of the next two panels (loaded by a mode-1 step
                    // and the prologue)
      tq::U32x8 vs; // V scales of panels a (bytes 0-255) and b (256-511) of a
                    // trip; a mode-0 step uses a
      tq::U32x64 kw, vw, vw2;
      tq::U32x64 kw2; // fold pass 1: K of the next trip's panel a
      tq::U32x8 pt_a; // P^T and its B scale of the first panel of a pair,
                      // consumed by the second step
      // P scales of panels a / b of a trip (write_pscale).
      tq::ScaleB ps_a(uint8_t(127)), ps_b(uint8_t(127));

      // K words of the next panel; with scales, also the K scales of it and the
      // panel after (8 rows, advance `adv` rows: 4 after the prologue's panel,
      // 8 per trip). The panel is `yo` rows below pkw, which then advances
      // `kadv` rows (the two panels of a pair: (0, 0), then (64, 128)).
      auto load_k = [&](bool scales, int adv, auto yo, int kadv) {
        tq::load_panel<decltype(yo)::value>(kw, pkw);
        if (kadv)
          __builtin_IB_subgroup_addBlock2DAddressPayloadBlockY(pkw, kadv);
        if (scales) {
          auto kst =
              make_tensor(make_rmem_ptr(reinterpret_cast<uint32_t *>(&ks)),
                          make_layout(Int<8>{}));
          copy(copy_ks, pks, kst);
          pks += k_seq_delta(adv);
        }
      };
      using Atoms = sage_v3_online_p_mxfp4::BF16ScoreAtoms;
      // Pass 1 keeps one S buffer: S(next) is written over the consumed S.
      Atoms s_a, s_b0;
      Atoms &s_b = kFast ? s_a : s_b0;
      // Centred scores: S^T of a panel is s - c (lane = row), -c held in cn
      // (the QK src0). center = BF16(running max / qk) follows the rescales; cn
      // = -c_q is rebuilt from it only between trips, after a trip that
      // rescaled (outer loop), so it is invariant in the trip loop. The refresh
      // re-centres the pending panel a (QK'd with the old centre) in place.
      // Panel 0 is centred by a subtract.
      // Fold: cn = +da (the window base), refreshed the same way.
      tq::U32x4 cn;
      float c_q = 0.f;
      float da = 0.f, k0u = 0.f, wm = 0.f;
      // Fold: peaky-row threshold kFoldMinKeys 2^(wm - M), set where wm is.
      float pthr = kFoldMinKeys;
      // Fast run: the row min / max of the panel row mins u since the last
      // refresh (window check).
      // Pass 1 tracks them as BF16 bits (fold_rowstats).
      int16_t umn = 0x7F7F, umx = int16_t(0xFF7F);
      auto bf_bits = [](int16_t b) {
        return sycl::bit_cast<float>(uint32_t(uint16_t(b)) << 16);
      };
      // Pass-1 rowstats constants (fold_rowstats): 32 H and C.
      cute::intel::uint f_hc, f_c;

      float const qk_s = float(params.scale);
      // A masked key: -inf; folded u = 64 (P underflows, never the min).
      constexpr uint16_t kMaskedKey =
          kFast ? (kFoldW > 16 ? 0x4080 : 0x4280) : 0xFF80;
      float const inv_qk_scale = 1.f / qk_s;
      // Per-row softmax constants of the centre c_q and the running max M (lane
      // = row): K1 = qk c - M - log2 3, K0 = 152/256 + (M - qk c) / 32. Set
      // after a centre refresh, moved with M in the rescale branches.
      constexpr float kLog2_3 = 1.5849625f;
      float k1 = 0.f, k0 = 0.f;
      // Fold: t = -32 u_min + K1 with K1 = 32 da - M - log2 3; K0 = 152/256 +
      // M / 32 - da is DA' - da of the two-op producer (applied to u); the
      // one-op addend cr = K0U - 128 (et + w) with K0U = 0x3100 - 4096 K0 (+0.5
      // to round the conversion to nearest).
      auto set_consts = [&]() {
        float const m = float(tA_max(0));
        if constexpr (kFast) {
          k1 = (kFold2W * da - m) - kLog2_3;
          k0 = float(3 + kFoldW) / kFold2W + (m / kFold2W - da);
          k0u = (float(tq::fold_cw(kFoldW)) + 0.5f) - 128.f * kFold2W * k0;
          // fold_rowstats: 127 + et = (H - D) >> (log2 W - 1) = floor(t) + 127
          // for the row min u = 0.5 + (D - 0x3F00) / 256; cr = trunc(k0u) - 128
          // et.
          constexpr int kRsF = 128 / kFoldW;
          int const h =
              int(sycl::floor(float(kRsF) * k1)) - 128 + 0x3F00 + kRsF * 127;
          tq::set_dup_uw(f_hc, (2 * kFoldW * h) & 0xffff);
          tq::set_dup_uw(f_c, (int(k0u) + 128 * 127) & 0xffff);
        } else {
          float const qc = qk_s * c_q;
          k1 = (qc - m) - kLog2_3;
          k0 = 152.f / 256.f + (m - qc) / 32.f;
        }
      };
      auto window_base = [&](float delta) {
        return float(cutlass::bfloat16_t(0.5f + (wm + delta) / kFold2W));
      };
      auto window_bad = [&]() {
        return sycl::any_of_group(sg, bf_bits(umn) < kWinLo ||
                                          bf_bits(umx) > kWinHi);
      };
      auto mma_qk = [&](Atoms &S, auto soff, auto const &k) {
        constexpr int SO = decltype(soff)::value;
        cute::for_each(cute::make_seq<8>{}, [&](auto j) {
          constexpr int J = decltype(j)::value;
          tq::qk_atom<false, J, 0, SO, kFast>(S[J], k, qt, qs[0], ks, &cn);
          tq::qk_atom<true, J, 1, SO>(S[J], k, qt, qs[1], ks);
        });
      };
      auto load_v = [&](tq::U32x64 &w, bool scales, auto yo, int vadv) {
        tq::load_panel<decltype(yo)::value>(w, pvw);
        if (vadv)
          __builtin_IB_subgroup_addBlock2DAddressPayloadBlockY(pvw, vadv);
        if (scales) {
          auto vst =
              make_tensor(make_rmem_ptr(reinterpret_cast<uint32_t *>(&vs)),
                          make_layout(Int<8>{}));
          copy(copy_vs, pvs, vst);
          pvs += k_seq_delta(8);
        }
      };
      // Mode 0: one panel. Mode 1 / 2: first / second panel of a pair; the
      // second issues both panels' PV as same-accumulator bdpas pairs (O += V_a
      // P_a, then O += V_b P_b, the order of two single steps). Both panels'
      // V^T are loaded at the start of the first step (load_v advances the V^T
      // pointers: a, then b).
      uint32_t brk_keep = 0; // chain_break's loop-carried dummy
      auto step = [&](int K, auto &cur, auto &next, auto has_next, auto pf,
                      auto mode) {
        constexpr int kPf = decltype(pf)::value;
        constexpr bool kNext = decltype(has_next)::value;
        constexpr int kMode = decltype(mode)::value;
#if not defined(CUTLASS_TEST_FOR_CRI)
        barrier_arrive(ScopeWorkgroup);
#endif
        if constexpr (kPf == 2) {
          prefetch(prefetch_v, prepared_pv);
          prepared_pv += v_seq_delta(kv_stride);
        } else if constexpr (kPf == 1) {
          prefetch(prefetch_v2, prepared_pv2);
        }
        // The mode-1 step loads the K scales of its next panel (b) and of the
        // panel after (the next trip's a).
        // Fold pass 1 loads K of both panels it QKs next in step a: b, and the
        // next trip's a into kw2 (after the V^T panels).
        constexpr bool kKw2 = kFast && kPf != 3 && kNext;
        if constexpr (kNext) {
          if constexpr (kMode == 1)
            load_k(true, 8, Int<0>{}, 0);
          else if constexpr (kMode == 2 && !kKw2)
            load_k(false, 8, Int<64>{}, 0);
          else if constexpr (kMode == 0)
            load_k(false, 8, Int<0>{}, 64);
        }
        // K(b) heads the step-a load burst (ahead of both V^T panels).
        if constexpr (kFast && kMode == 1 && kPf != 3)
          tq::sched_fence();
        if constexpr (kPf == 2) {
          prefetch(prefetch_k, prepared_pk);
          prepared_pk += k_seq_delta(kv_stride);
        } else if constexpr (kPf == 0) {
          prefetch(prefetch_k2, prepared_pk2);
          prepared_pk2 += k_seq_delta(2 * kv_stride);
        }
        // Key padding of the last panel: S^T element e (lane = row) is key 64 K
        // + e.
        if constexpr (!AssumeAlignedK && !kNext) {
          if ((seq_len % BLK_K) != 0 && K == total_blk - 1) {
            int const valid = seq_len - K * BLK_K;
            CUTLASS_PRAGMA_UNROLL
            for (int e = 0; e < 64; ++e)
              if (e >= valid)
                cur[e / 8][e % 8] = uint16_t(kMaskedKey);
          }
        }
        float const qk_scale = qk_s;
        if constexpr (kMode == 0)
          load_v(vw, true, Int<0>{}, 64);
        if constexpr (kMode == 1) {
          load_v(vw, true, Int<0>{}, 0);
          load_v(vw2, false, Int<64>{}, 128);
        }
        if constexpr (kKw2 && kMode == 1)
          tq::load_panel<64>(kw2, pkw);
        if constexpr (kNext)
          tq::sched_fence();
        // Softmax step: the F2 BF16-score arithmetic with lane = row.
        Atoms const &S = cur;
        tq::ScaleB &ps = kMode == 2 ? ps_b : ps_a;
        tq::U32x8 pt;
        uint32_t needs_rescale = 0;
        float w = 0.f;
        if constexpr (kFast && kPf != 3) {
          // Pass 1 has no lazy rescale: a panel max above M + tau is above the
          // window top, so the sub-group is listed anyway.
          cute::intel::uint cr;
          int16_t d;
          tq::fold_rowstats<kFoldW>(S, f_hc, f_c, cr, ps, d);
          umn = sycl::min(umn, d);
          umx = sycl::max(umx, d);
          tq::exp_pack_u<kFoldW>(S, cr, pt);
        } else {
          float row_max;
          tq::row_max<Mode != 0>(row_max, S);
          // t = x - log2 3 with x = panel max - M. A row moves (M += w = x)
          // when x > tau; then x = 0 for this panel.
          float const t = kFast ? sycl::fma(row_max, -kFold2W, k1)
                                : sycl::fma(row_max, qk_scale, k1);
          float tc;
          needs_rescale = tq::lazy_test(
              tc, t, (kFast ? kFoldTau : float(kLazyTau)) - kLog2_3, -kLog2_3,
              ones_scale);
          w = t - tc;
          // P scale 2^et puts this panel's largest payload in [3, 6): et =
          // floor(x - log2 3) relative to the new M, clamped to -100; DA' =
          // 152/256 + (et + M_new - qk c) / 32 = K0 + (et + w) / 32.
          float const et = sycl::floor(sycl::fmax(tc, -100.f));
          tq::ScaleB ps_f;
          tq::write_pscale(ps_f, et);
          ps = ps_f;
          if constexpr (kFast) {
            // The last one or two panels (a masked one among them): the
            // two-op producer on u, right for any u.
            tq::exp_pack_c<false, kFoldW>(
                S, sycl::fma(et + w, 1.f / kFold2W, k0),
                cutlass::bfloat16_t(-1.f).storage, pt);
          } else {
            tq::exp_pack_c(S, sycl::fma(et + w, 1.f / 32.f, k0),
                           cutlass::bfloat16_t(qk_scale / 32.f).storage, pt);
          }
        }
        auto den_pv = [&](tq::U32x8 const &p, tq::ScaleB const &sp,
                          tq::U32x64 const &w, auto soff) {
          tq::den_atom(den, ones, p, sp, ones_scale);
          cute::for_each(cute::make_seq<16>{}, [&](auto m) {
            constexpr int M = decltype(m)::value;
            tq::pv_atom<M, decltype(soff)::value>(ot[M], w, p, sp, vs);
          });
        };
        auto do_rescale = [&]() {
          float const rescale = sycl::native::exp2(-w);
          tA_max(0) = float(tA_max(0)) + w;
          k1 -= w;
          k0 += w / (kFast ? kFold2W : 32.f);
          k0u -= 128.f * w;
          CUTLASS_PRAGMA_UNROLL
          for (int m = 15; m >= 0; --m)
            tq::rescale_atom(ot[m], rescale);
          tq::rescale_row0(den, rescale);
        };
        if constexpr (kMode == 2) {
          if (needs_rescale != 0u) {
            // PV(a) before den(a): keeps den(a) from being hoisted above the
            // branch into the softmax of b.
            cute::for_each(cute::make_seq<16>{}, [&](auto m) {
              constexpr int M = decltype(m)::value;
              tq::pv_atom<M>(ot[M], vw, pt_a, ps_a, vs);
            });
            tq::den_atom(den, ones, pt_a, ps_a, ones_scale);
            do_rescale();
            den_pv(pt, ps, vw2, Int<256>{});
          } else {
            tq::den_atom(den, ones, pt_a, ps_a, ones_scale);
            tq::den_atom(den, ones, pt, ps, ones_scale);
            cute::for_each(cute::make_seq<16>{}, [&](auto m) {
              constexpr int M = decltype(m)::value;
              tq::pv_atom<M>(ot[M], vw, pt_a, ps_a, vs);
              tq::pv_atom<M, 256>(ot[M], vw2, pt, ps, vs);
            });
          }
        } else {
          if (needs_rescale != 0u)
            do_rescale();
          if constexpr (kMode == 0) {
            den_pv(pt, ps, vw, Int<0>{});
          } else {
            pt_a = pt;
          }
        }
        // Pass 1 has no rescale branch to keep the next QK behind the
        // producer (and away from its K load); step a also ends the bdpas
        // chain before QK(b).
        if constexpr (kFast && kNext && kPf != 3) {
          tq::sched_fence();
          if constexpr (kMode == 1)
            tq::chain_break(brk_keep);
        }
        if constexpr (kNext)
          mma_qk(next, Int < kMode == 2 ? 256 : 0 > {},
                 kKw2 && kMode == 2 ? kw2 : kw);
        if constexpr (kFast && kNext)
          tq::sched_fence();
        // The second step advances its payloads after its QK: an add right
        // after a send waits for the send to read its payload, ahead of the
        // softmax.
        if constexpr (kPf == 1)
          prepared_pv2 += v_seq_delta(2 * kv_stride);
        if constexpr (kMode == 2 && kNext)
          __builtin_IB_subgroup_addBlock2DAddressPayloadBlockY(pkw, 128);
#if not defined(CUTLASS_TEST_FOR_CRI)
        barrier_wait(ScopeWorkgroup);
#endif
        return needs_rescale;
      };

      int K = k_first;
      if (K < blk_k1) {
        load_k(true, 4, Int<0>{}, 64);
        cute::for_each(cute::make_seq<8>{}, [&](auto j) {
          constexpr int J = decltype(j)::value;
          tq::qk_atom<false, J, 0>(s_a[J], kw, qt, qs[0], ks);
          tq::qk_atom<true, J, 1>(s_a[J], kw, qt, qs[1], ks);
        });
        // A padded single panel: the centre (and M = qk c) comes from the valid
        // keys only.
        if constexpr (!AssumeAlignedK) {
          if ((seq_len % BLK_K) != 0 && K == total_blk - 1) {
            int const valid = seq_len - K * BLK_K;
            CUTLASS_PRAGMA_UNROLL
            for (int e = 0; e < 64; ++e)
              if (e >= valid)
                s_a[e / 8][e % 8] = uint16_t(kMaskedKey);
          }
        }
        float rm0;
        tq::row_max<Mode != 0>(rm0, s_a);
        if constexpr (kFast) {
          // s_a = -CA s: M = -2W min, on a quarter-log2 grid + kFoldPhase /
          // 128.
          float const m0 = -kFold2W * rm0;
          tA_max(0) = sycl::floor(m0 * 4.f + 0.5f) * 0.25f +
                      ((lane & 3) == 3 ? kFoldPhaseB : kFoldPhase) / 128.f;
          wm = float(tA_max(0));
          da = window_base(kWinDelta);
          tq::set_center(cn, -da);
        } else {
          c_q = rm0;
          tA_max(0) = qk_s * c_q;
          tq::set_center(cn, c_q);
        }
        set_consts();
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < 8; ++j)
          tq::center_atom(s_a[j], cn);
      }
      // Outer loop: refresh cn after a trip that rescaled (rare), then re-enter
      // the trip loop.
      for (int trip = 0; K + 2 < blk_k1;) {
        uint32_t moved;
        do {
          panel_hook(trip);
          int const k_next = K + 2;
          moved = step(K, s_a, s_b, std::true_type{}, Int<0>{}, Int<1>{});
          moved |= step(K + 1, s_b, s_a, std::true_type{}, Int<1>{}, Int<2>{});
          K = k_next;
          ++trip;
        } while (K + 2 < blk_k1 && moved == 0u);
        // Refresh: the pending panel a (QK'd with the old centre) is re-centred
        // in place.
        tq::U32x4 cd;
        if constexpr (kFast) {
          bad |= window_bad();
          wm = sycl::fmax(wm, kFold2W * (da - bf_bits(umn)));
          pthr = kFoldMinKeys * sycl::native::exp2(wm - float(tA_max(0)));
          umn = 0x7F7F;
          umx = int16_t(0xFF7F);
          // A trip loop that ended without a rescale keeps its window.
          float const da_new = moved != 0u ? window_base(kWinDelta1) : da;
          tq::set_center(cd, da - da_new);
          da = da_new;
          tq::set_center(cn, -da);
        } else {
          float const c_new =
              float(cutlass::bfloat16_t(float(tA_max(0)) * inv_qk_scale));
          tq::set_center(cd, c_new - c_q);
          c_q = c_new;
          tq::set_center(cn, c_q);
        }
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < 8; ++j)
          tq::center_atom(s_a[j], cd);
        set_consts();
      }
      if (K + 1 < blk_k1) {
        step(K, s_a, s_b, std::true_type{}, Int<3>{}, Int<1>{});
        step(K + 1, s_b, s_a, std::false_type{}, Int<3>{}, Int<2>{});
      } else if (K < blk_k1) {
        step(K, s_a, s_b, std::false_type{}, Int<3>{}, Int<0>{});
      }
      if constexpr (kFast) {
        // Rows whose softmax mass sits on fewer than kFoldMinKeys keys are
        // recomputed unfolded; NaN sums are listed too.
        bad |= sycl::any_of_group(sg, bf_bits(umn) < kWinLo ||
                                          bf_bits(umx) > kWinHi ||
                                          !(den[0] >= pthr));
        if (bad)
          return true;
      }
      // A hook with store_rows stores the rows itself when its `direct` flag is
      // set (the kernel then skips the epilogue); den[0] lane l is row l's sum.
      if constexpr (requires { panel_hook.store_rows(ot, 0.f, 0); }) {
        if (panel_hook.direct) {
          panel_hook.store_rows(ot, den[0], sg_q0 + lane);
          return bad;
        }
      }
      // Hand O and l to the F2-layout epilogue: tArA atom (mt, nt) = elements 8
      // (mt + 2 nt).., tA_sum(i) lane 0 = l_i.
      cute::for_each(cute::make_seq<8>{}, [&](auto nt) {
        cute::for_each(cute::make_seq<2>{}, [&](auto mt) {
          constexpr int NT = decltype(nt)::value, MT = decltype(mt)::value;
          tq::F32x8 d;
          tq::to_f2_atom<MT>(d, ot[2 * NT], ot[2 * NT + 1]);
          CUTLASS_PRAGMA_UNROLL
          for (int r = 0; r < 8; ++r)
            tArA(r + 8 * (MT + 2 * NT)) = d[r];
        });
      });
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < 16; ++i) {
        float const l = sycl::select_from_group(sg, den[0], i);
        tA_sum(i) = lane == 0 ? l : 0.f;
      }
    }
    return bad;
  }
};

} // namespace sage_v3_tqk::collective
