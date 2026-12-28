/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include "../../../register_policy.h"
#include "../../../sycl_launch.h"
#include "../cute_ext/pipeline_xe.hpp"
#include "roles.hpp"

#include <cstdint>
#include <limits>
#include <sycl/sycl.hpp>
#include <type_traits>

// H-split BF16-SLM single-pass-dequant BF16 prefill Sparse MLA kernel
// (selected for non-dsplit Xe3P devices and narrow/576/BF16 regimes).
// Preconditions: Xe3P, 64 heads per unit, d_qk in {512, 576}, d_v == 512,
// 64-byte aligned contiguous q and out, positive scale, s_q, s_kv and topk.

namespace FLASH_NAMESPACE {
namespace bf16_hsplit {

template <bool WideKv, bool IntraCore32, common::KvKind Kind, bool PrefetchKV>
HSPLIT_INLINE void hsplit_kernel_body(const common::PersistentArgs &a,
                                      sycl::nd_item<1> it, uint32_t slm_wg) {
  constexpr uint32_t kChunksK = common::kv_chunks(Kind);
  constexpr uint32_t kDQk = common::kv_d_qk(Kind);
  constexpr bool kIsV32 = common::kv_is_v32(Kind);
  static_assert(!PrefetchKV || (kIsV32 && !IntraCore32 && !WideKv));
  using L = HSplitLayout<IntraCore32, 64u, kChunksK, false, kIsV32>;
  using Off = std::conditional_t<WideKv, uint64_t, uint32_t>;

  const auto sub = it.get_sub_group();
  const uint32_t half_id = IntraCore32 ? (sub.get_group_id()[0] >> 4) : 0u;
  const uint32_t sg = sub.get_group_id()[0] & 15u;
  const uint32_t lane = sub.get_local_id()[0];
  const uint32_t wg = uint32_t(it.get_group(0));
  const uint32_t groups = a.num_wgs;
  const uint32_t tokens = a.s_q;
  if (wg >= tokens)
    return;

  // Deterministic second-wave role flip across XeCores: WGs 0..cores-1 use
  // flip=0 and WGs cores..2*cores-1 use flip=1 so every paired core carries
  // 2 PV + 1 LD + 1 QK per EU without sr0 or a work-group barrier.
  const uint32_t flip = IntraCore32 ? half_id : ((wg >= a.cores) ? 1u : 0u);

  constexpr bool kIsBf16_576 = (Kind == common::KvKind::kBf16_576);
  constexpr bool kIsBf16 = (Kind == common::KvKind::kBf16_512) || kIsBf16_576;
  constexpr bool kCanHaveExtra = !kIsBf16;
  const uint32_t main_tiles = (a.topk + kTile - 1u) / kTile;
  const uint32_t tiles =
      kCanHaveExtra ? (main_tiles + (a.extra_topk + kTile - 1u) / kTile)
                    : main_tiles;
  const float sm2 = a.sm_scale_log2;

  enum : uint32_t { kPV, kLD, kQK };
  const uint32_t rs = (sg >= 8u) ? (sg ^ (flip << 2)) : sg;
  const uint32_t role = (rs < 8u) ? kPV : (rs < 12u ? kLD : kQK);
  const uint32_t ri = (rs < 8u) ? rs : (rs < 12u ? rs - 8u : rs - 12u);

  const uint32_t slm0 = slm_wg + half_id * L::kHalfBytes;
  const uint32_t bar = half_id * L::kHalfBarIds;

  const uint32_t wg_tokens = (tokens - wg + groups - 1u) / groups;
  const uint32_t whole = IntraCore32 ? (wg_tokens >> 1) : wg_tokens;
  const bool split = IntraCore32 && ((wg_tokens & 1u) != 0u);
  const uint32_t jobs = whole + (split ? 1u : 0u);
  const uint32_t sp_begin = half_id ? (tiles >> 1) : 0u;
  const uint32_t sp_end = half_id ? tiles : (tiles >> 1);

  const auto job_tok = [=](uint32_t jb) {
    return wg + ((jb == whole) ? (wg_tokens - 1u)
                               : (half_id + jb * (IntraCore32 ? 2u : 1u))) *
                    groups;
  };
  const bool has_len = (!kCanHaveExtra || a.extra_topk == 0u)
                           ? (a.topk_length != nullptr)
                           : (a.extra_topk_length != nullptr);
  const auto len_row = [=](uint32_t tok) -> uint32_t {
    return a.div_length_rows(tok);
  };
  // Clamp per-token active tiles from device topk_length / extra_topk_length
  // so partial-length prefill/decode skips trailing empty tiles across QK, LD,
  // and PV in lockstep.
  const auto tok_active_tiles = [=](uint32_t tok) -> uint32_t {
    if (!has_len)
      return tiles;
    const uint32_t lrow = len_row(tok);
    if (!kCanHaveExtra || a.extra_topk == 0u) {
      const int32_t v = a.topk_length[lrow];
      const uint32_t eff =
          (v <= 0) ? 0u : ((uint32_t(v) < a.topk) ? uint32_t(v) : a.topk);
      const uint32_t t = (eff + kTile - 1u) / kTile;
      return (t > 0u) ? t : 1u;
    }
    const int32_t ev = a.extra_topk_length[lrow];
    const uint32_t eeff =
        (ev <= 0)
            ? 0u
            : ((uint32_t(ev) < a.extra_topk) ? uint32_t(ev) : a.extra_topk);
    const uint32_t t = main_tiles + (eeff + kTile - 1u) / kTile;
    return (t > 0u) ? t : 1u;
  };
  const auto job_range = [=](uint32_t jb, uint32_t &p_begin, uint32_t &p_end) {
    if (!has_len) {
      p_begin = (jb == whole) ? sp_begin : 0u;
      p_end = (jb == whole) ? sp_end : tiles;
      return;
    }
    const uint32_t act = tok_active_tiles(job_tok(jb));
    if (IntraCore32 && jb == whole) {
      const uint32_t act2 = (act >= 2u) ? act : 2u;
      const uint32_t mid = act2 >> 1;
      p_begin = half_id ? mid : 0u;
      p_end = half_id ? act2 : mid;
    } else {
      p_begin = 0u;
      p_end = act;
    }
  };
  const auto q_addr = [=](uint32_t tok, uint32_t j) {
    return reinterpret_cast<uint64_t>(a.q) +
           (uint64_t(tok) * kHeads + uint64_t(j) * 16u) * uint64_t(kDQk) * 2ull;
  };

  const float neg_inf = -std::numeric_limits<float>::infinity();

  if (role == kQK) {
    const uint32_t j = ri;
    QkThread<kChunksK> t;
    uint32_t slot = 0u;
    const float tau = common::smx_tau_for_tiles(a.total_blocks);
    for (uint32_t jb = 0u; jb < jobs; ++jb) {
      uint32_t p_begin = 0u, p_end = 0u;
      job_range(jb, p_begin, p_end);
      q_load<kChunksK>(t, q_addr(job_tok(jb), j));
      float ref = std::numeric_limits<float>::lowest();
      float tmax = neg_inf;
      const uint32_t pf_tile = (p_end - p_begin > 4u) ? (p_end - 4u) : p_begin;
      for (uint32_t p = p_begin; p < p_end; ++p) {
        if (p == pf_tile && jb + 1u < jobs)
          XE_GMEM_PREFETCH_BLOCK512<kChunksK * 2>::copy(
              q_addr(job_tok(jb + 1u), j));
        XeRuntimeNamedBarrier::arrive_and_wait(bar + L::kKReady + slot,
                                               XeBarrierRole::Consumer, 4u, 4u);
        const uint32_t kbase = slm0 + slot * L::kKSlotBytesC;
        const uint32_t kbase_p = pin_slm_addr(kbase);
        u32x4 bias{};
        XE_SLM_LOAD_BLOCK<256, L::kBiasOffC>::copy(kbase_p, bias);
        Bf16x16 k0{}, k1{}, k2{}, k3{};
        XE_SLM_LOAD_BLOCK<512, 0>::copy(kbase_p, k0);
        XE_SLM_LOAD_BLOCK<512, 512>::copy(kbase_p, k1);
        XE_SLM_LOAD_BLOCK<512, 1024>::copy(kbase_p, k2);
        XE_SLM_LOAD_BLOCK<512, 1536>::copy(kbase_p, k3);
        if constexpr (kIsV32) {
          f32x8 tmp[4];
          const uint32_t kscale_p = pin_slm_addr(kbase + L::kScaleOffC);
          qk_chunk_v32<0, true>(t, tmp, kbase_p, kscale_p, k0, k1, k2, k3);
        } else {
          qk_chunk<0, kChunksK>(t, kbase_p, k0, k1, k2, k3);
        }
        XE_ADD_ROW_BIAS_F32x8<0>::apply(t.s[0], bias);
        XE_ADD_ROW_BIAS_F32x8<1>::apply(t.s[1], bias);
        XE_ADD_ROW_BIAS_F32x8<2>::apply(t.s[2], bias);
        XE_ADD_ROW_BIAS_F32x8<3>::apply(t.s[3], bias);
        qk_handoff(t.s, ref, tmax, sm2, tau, p == p_begin,
                   slm0 + L::kPOff + slot * L::kPBytesH + L::kPMetaOff, j);
        fence_slm();
        XeRuntimeNamedBarrier::signal(bar + L::kPReady + slot,
                                      XeBarrierRole::Producer, 4u, 8u);
        slot = (slot + 1u == L::kSlots) ? 0u : (slot + 1u);
      }
    }
  } else if (role == kLD) {
    const uint32_t j = ri;
    constexpr bool kHasScales = (Kind == common::KvKind::kV41Mxfp8) ||
                                (Kind == common::KvKind::kV41ExtraMxfp4);
    constexpr bool kExtraMxfp4 = (Kind == common::KvKind::kV41ExtraMxfp4);
    Fp8DequantSelectors sel{};
    if constexpr (!kIsBf16) {
      sel = make_fp8_selectors(lane);
      sel.unit_scale = pin_grf<true>(sel.unit_scale);
    }
    Mxfp4DequantSelectors sel4{};
    if constexpr (kExtraMxfp4) {
      sel4 = make_mxfp4_selectors(lane);
      sel4.unit_scale = sel.unit_scale;
    }
    uint32_t total = 0u;
    if (!has_len) {
      total = whole * tiles + (split ? (sp_end - sp_begin) : 0u);
    } else {
      for (uint32_t jb = 0u; jb < jobs; ++jb) {
        uint32_t pb = 0u, pe = 0u;
        job_range(jb, pb, pe);
        total += pe - pb;
      }
    }
    uint32_t a_job = 0u;
    uint32_t a_tok = 0u;
    uint32_t a_idx_tok = 0u;
    uint32_t a_p = 0u, a_end = 0u;
    uint32_t len = 0u;
    uint32_t elen = 0u;

    const auto load_ld_job = [&](uint32_t jb) {
      a_tok = job_tok(jb);
      a_idx_tok = a_tok >> a.hg_shift();
      const uint32_t lrow = len_row(a_tok);
      const int32_t v =
          (a.topk_length != nullptr) ? a.topk_length[lrow] : INT32_MAX;
      len = (v <= 0) ? 0u : ((uint32_t(v) < a.topk) ? uint32_t(v) : a.topk);
      if constexpr (kCanHaveExtra) {
        const int32_t ev = (a.extra_topk_length != nullptr)
                               ? a.extra_topk_length[lrow]
                               : INT32_MAX;
        elen = (ev <= 0) ? 0u
                         : ((uint32_t(ev) < a.extra_topk) ? uint32_t(ev)
                                                          : a.extra_topk);
      }
      if (!has_len) {
        a_p = (jb == whole) ? sp_begin : 0u;
        a_end = (jb == whole) ? sp_end : tiles;
        return;
      }
      uint32_t act;
      if (!kCanHaveExtra || a.extra_topk == 0u) {
        const uint32_t t = (len + kTile - 1u) / kTile;
        act = (t > 0u) ? t : 1u;
      } else {
        const uint32_t t = main_tiles + (elen + kTile - 1u) / kTile;
        act = (t > 0u) ? t : 1u;
      }
      if (IntraCore32 && jb == whole) {
        const uint32_t act2 = (act >= 2u) ? act : 2u;
        const uint32_t mid = act2 >> 1;
        a_p = half_id ? mid : 0u;
        a_end = half_id ? act2 : mid;
      } else {
        a_p = 0u;
        a_end = act;
      }
    };
    load_ld_job(0u);

    struct Key {
      const uint8_t *base;
      Off stride;
      uint32_t id;
      uint32_t skv;
      bool in_range;
      bool is_ex;
    };
    const auto read_key = [&]() {
      const bool ex = kCanHaveExtra && (a_p >= main_tiles);
      const uint32_t pos =
          (ex ? (a_p - main_tiles) : a_p) * kTile + j * 8u + (lane & 7u);
      const uint32_t limit = ex ? elen : len;
      const int32_t *ip =
          ex ? (a.extra_indices +
                int64_t(a_idx_tok) * a.stride_extra_indices_s_q)
             : (a.indices + int64_t(a_idx_tok) * a.stride_indices_s_q);
      Key k;
      k.skv = ex ? a.extra_s_kv : a.s_kv;
      k.stride = Off(ex ? a.stride_extra_kv_block : a.stride_kv_block);
      k.base = ex ? a.extra_kv : a.kv;
      k.in_range = (pos < limit);
      k.is_ex = ex;
      k.id = uint32_t(ip[k.in_range ? pos : 0u]);
      return k;
    };
    const auto advance_key = [&]() {
      if (a_p + 1u < a_end) {
        ++a_p;
      } else if (a_job + 1u < jobs) {
        ++a_job;
        load_ld_job(a_job);
      }
    };
    const auto next_key = [&]() {
      Key k = read_key();
      advance_key();
      return k;
    };

    uint32_t n = 0u;
    uint32_t slot = 0u;
    if constexpr (kIsBf16) {
      // Half-tile double buffering (128 GRFs + optional 16-GRF RoPE tail):
      // while lo is packed into SLM, hi (+ rope) is ready and next lo issues.
      u32x8 lo[8], hi[8];
      u32x2 rope[8];
      constexpr uint32_t kBf16RowB =
          kIsBf16_576 ? kBf16_576RowBytes : kBf16RowBytes;
      Key cur = read_key();
      advance_key();
      const uint32_t ps = a.page_shift();
      const uint32_t pm = (1u << ps) - 1u;
      auto key_off = [&](const Key &k, bool &valid) -> Off {
        valid = k.in_range && (k.id < k.skv);
        const uint32_t safe_id = valid ? k.id : 0u;
        return Off(safe_id >> ps) * k.stride +
               Off(safe_id & pm) * Off(kBf16RowB);
      };
      bool cur_valid = false;
      const Off cur_off = key_off(cur, cur_valid);
      uint32_t cur_mask = cur_valid ? ~0u : 0u;
      float cur_bias = cur_valid ? 0.0f : neg_inf;
      ld_load_bf16_half(cur.base, cur_off, lo);
      ld_load_bf16_half(cur.base + 512, cur_off, hi);
      if constexpr (kIsBf16_576) {
        ld_load_bf16_rope(cur.base + 1024, cur_off, rope);
      }
      Key nxt = next_key();
      while (n < total) {
        bool nxt_valid = false;
        const Off nxt_off = key_off(nxt, nxt_valid);
        if (n >= L::kSlots) {
          XeRuntimeNamedBarrier::arrive_and_wait(
              bar + L::kKDone + slot, XeBarrierRole::Consumer, 8u, 4u);
        }
        const uint32_t kbase = slm0 + slot * L::kKSlotBytesC;
        fence_sw();
        ld_bf16_half_to_slm<0, 0, 8>(lo, cur_mask, kbase + j * 512u);
        ld_load_bf16_half(a.kv, nxt_off, lo);
        ld_bf16_half_to_slm<8, 0, 8>(hi, cur_mask, kbase + j * 512u);
        if constexpr (kIsBf16_576) {
          ld_bf16_half_to_slm<16, 0, 2>(rope, cur_mask, kbase + j * 512u);
        }
        XE_SLM_STORE_BLOCK<64>::copy(cur_bias, kbase + L::kBiasOffC + j * 64u);
        fence_slm();
        XeRuntimeNamedBarrier::signal(bar + L::kKReady + slot,
                                      XeBarrierRole::Producer, 4u, 4u);
        ld_load_bf16_half(a.kv + 512, nxt_off, hi);
        if constexpr (kIsBf16_576) {
          ld_load_bf16_rope(a.kv + 1024, nxt_off, rope);
        }
        cur_mask = nxt_valid ? ~0u : 0u;
        cur_bias = nxt_valid ? 0.0f : neg_inf;
        nxt = next_key();
        ++n;
        slot = (slot + 1u == L::kSlots) ? 0u : (slot + 1u);
      }
    } else if constexpr (kIsV32) {
      using TileT = LdTile<common::KvKind::kFp8V32_576>;
      const u32x2 unit_sct = pin_grf_u32x2(0x7F7F7F7Fu);
      const auto row_offset = [&](const Key &k) -> Off {
        const bool valid = k.in_range && (k.id < k.skv);
        const uint32_t ps = k.is_ex ? a.extra_page_shift() : a.page_shift();
        const uint32_t pm = (1u << ps) - 1u;
        const uint32_t safe_id = valid ? k.id : 0u;
        return Off(safe_id >> ps) * k.stride +
               Off(safe_id & pm) * Off(kFp8V32RowBytes);
      };
      const auto fill = [&](const Key &k, Off off, TileT &t) {
        const bool valid = k.in_range && (k.id < k.skv);
        ld_load_tile_v32(k.base, off, t);
        t.mask = valid ? ~0u : 0u;
        t.bias = valid ? 0.0f : neg_inf;
      };
      TileT buf_a, buf_b;
      Key key = next_key();
      fill(key, row_offset(key), buf_a);
      key = next_key();
      Off off = row_offset(key);
      Key ahead{};
      if constexpr (PrefetchKV)
        ahead = next_key();

      const auto step = [&](const TileT &use, TileT &next) {
        fill(key, off, next);
        if constexpr (PrefetchKV) {
          // While publishing tile n, prefetch NoPE for n+2. Its validated
          // offset becomes the demand-load offset on the next iteration.
          key = ahead;
          off = row_offset(key);
          CUTE_UNROLL
          for (uint32_t l = 0; l < 8; ++l)
            XE_GMEM_PREFETCH_BLOCK512<1>::copy(
                reinterpret_cast<uint64_t>(key.base) +
                sycl::select_from_group(sub, off, l));
          ahead = next_key();
        } else {
          key = next_key();
          off = row_offset(key);
        }
        if (n >= L::kSlots) {
          XeRuntimeNamedBarrier::arrive_and_wait(
              bar + L::kKDone + slot, XeBarrierRole::Consumer, 8u, 4u);
        }
        const uint32_t kbase = slm0 + slot * L::kKSlotBytesC;
        fence_sw();
        ld_bdpas_all<0>(use.r, unit_sct, sel, use.mask, kbase + j * 512u);
        ld_bf16_half_to_slm<16, 0, 2>(use.rope, use.mask, kbase + j * 512u);
        CUTE_UNROLL
        for (uint32_t g = 0u; g < 4u; ++g) {
          const uint32_t sc_u = use.sc[g] & use.mask;
          XE_SLM_STORE_BLOCK<64>::copy(sc_u, kbase + L::kScaleOffC + g * 256u +
                                                 j * 64u);
        }
        XE_SLM_STORE_BLOCK<64>::copy(use.bias, kbase + L::kBiasOffC + j * 64u);
        fence_slm();
        XeRuntimeNamedBarrier::signal(bar + L::kKReady + slot,
                                      XeBarrierRole::Producer, 4u, 4u);
        ++n;
        slot = (slot + 1u == L::kSlots) ? 0u : (slot + 1u);
      };
      while (n < total) {
        step(buf_a, buf_b);
        if (n >= total)
          break;
        step(buf_b, buf_a);
      }
    } else {
      using TileT = LdTile<Kind>;
      constexpr uint32_t kRowB = kHasScales ? kRowBytes : kRaw512RowBytes;
      const auto fill = [&](const Key &k, TileT &t) {
        const bool valid = k.in_range && (k.id < k.skv);
        const uint32_t ps = k.is_ex ? a.extra_page_shift() : a.page_shift();
        const uint32_t pm = (1u << ps) - 1u;
        if constexpr (kExtraMxfp4) {
          t.is_mxfp4 = k.is_ex;
          if (k.is_ex) {
            const Off pg_off = Off(k.id >> ps) * k.stride;
            const Off sl = Off(k.id & pm);
            const Off data_off =
                valid ? (pg_off + sl * Off(kMxfp4DataBytes)) : Off(0);
            const Off scale_off =
                valid ? (pg_off + Off(pm + 1u) * Off(kMxfp4DataBytes) +
                         sl * Off(16u))
                      : Off(0);
            ld_load_mxfp4_tile(k.base, data_off, scale_off, t.r, t.sc);
          } else {
            const uint32_t safe_id = valid ? k.id : 0u;
            const Off off =
                Off(safe_id >> ps) * k.stride + Off(safe_id & pm) * Off(kRowB);
            ld_load_tile<true>(k.base, off, t);
          }
        } else {
          const uint32_t safe_id = valid ? k.id : 0u;
          const Off off =
              Off(safe_id >> ps) * k.stride + Off(safe_id & pm) * Off(kRowB);
          ld_load_tile<kHasScales>(k.base, off, t);
        }
        t.mask = valid ? ~0u : 0u;
        t.bias = valid ? 0.0f : neg_inf;
      };

      TileT buf_a, buf_b;
      u32x2 unit_sct{};
      if constexpr (!kHasScales)
        unit_sct = pin_grf_u32x2(0x7F7F7F7Fu);
      Key key = next_key();
      fill(key, buf_a);
      key = next_key();

      const auto step = [&](const TileT &use, TileT &next) {
        fill(key, next);
        key = next_key();
        if (n >= L::kSlots) {
          XeRuntimeNamedBarrier::arrive_and_wait(
              bar + L::kKDone + slot, XeBarrierRole::Consumer, 8u, 4u);
        }
        const uint32_t kbase = slm0 + slot * kKSlotBytes;
        u32x2 sct;
        if constexpr (kHasScales) {
          sct = ld_scales_by_chunk(use.sc, use.mask);
        } else {
          sct = unit_sct;
        }
        fence_sw();
        if constexpr (kExtraMxfp4) {
          if (use.is_mxfp4) {
            ld_bdpas_mxfp4_all(use.r, sct, sel4, use.mask, kbase + j * 512u);
          } else {
            ld_bdpas_all<0>(use.r, sct, sel, use.mask, kbase + j * 512u);
          }
        } else {
          ld_bdpas_all<0>(use.r, sct, sel, use.mask, kbase + j * 512u);
        }
        XE_SLM_STORE_BLOCK<64>::copy(use.bias, kbase + kBiasOff + j * 64u);
        fence_slm();
        XeRuntimeNamedBarrier::signal(bar + L::kKReady + slot,
                                      XeBarrierRole::Producer, 4u, 4u);
        ++n;
        slot = (slot + 1u == L::kSlots) ? 0u : (slot + 1u);
      };

      while (n < total) {
        step(buf_a, buf_b);
        if (n >= total)
          break;
        step(buf_b, buf_a);
      }
    }
    for (uint32_t m = (n < L::kSlots) ? 0u : (n - L::kSlots); m < n; ++m) {
      XeRuntimeNamedBarrier::arrive_and_wait(bar + L::kKDone + (m % L::kSlots),
                                             XeBarrierRole::Consumer, 8u, 4u);
    }
  } else {
    const uint32_t i = ri;
    PvThread t;
    // num_wgs is a multiple of head_groups (power-of-2), so (tok & hg_mask)
    // equals (wg & hg_mask) for every whole and split unit owned by this WG.
    const uint32_t sink_off = (wg & a.hg_mask()) * kHeads + lane;
    f32x4 sink;
    for (int g = 0; g < 4; ++g) {
      sink[g] =
          (a.attn_sink != nullptr) ? a.attn_sink[sink_off + g * 16u] : neg_inf;
    }

    uint32_t slot = 0u;
    uint32_t ps_par = 0u;
    for (uint32_t jb = 0u; jb < jobs; ++jb) {
      pv_zero(t);
      const uint32_t tok = job_tok(jb);
      uint32_t p_begin = 0u, p_end = 0u;
      job_range(jb, p_begin, p_end);
      const bool half = IntraCore32 && (jb == whole);
      const uint64_t tok_obase =
          reinterpret_cast<uint64_t>(a.out) +
          uint64_t(tok) * uint64_t(kHeads) * uint64_t(kD) * 2u;
      float l = 0.0f;
      for (uint32_t p = p_begin; p < p_end; ++p) {
        const bool last = (p + 1u == p_end);
        bool done = false;
        XeRuntimeNamedBarrier::arrive_and_wait(bar + L::kPReady + slot,
                                               XeBarrierRole::Consumer, 4u, 8u);
        const uint32_t kslot_base = slm0 + slot * L::kKSlotBytesC;
        const uint32_t kbase = kslot_base + i * 4096u;
        const uint32_t pbase = slm0 + L::kPOff + slot * L::kPBytesH;
        const uint32_t pmeta = pbase + L::kPMetaOff;
        if constexpr (kIsV32) {
          pv_softmax_v32<64u, true>(l, sm2, last, pbase, pmeta,
                                    kslot_base + L::kScaleOffC, i, lane, sub);
        } else {
          pv_softmax(l, sm2, last, pbase, i, lane);
        }
        fence_slm();
        // Overlap P_SHARED barrier wait with loading the first 32-D of V^T
        // (V in kbase is already valid since P_READY).
        const uint32_t ps_id = bar + L::kPShared + ps_par;
        XeRuntimeNamedBarrier::signal_all(ps_id, 8u);
        u32x8 fb{};
        const uint32_t pmeta_p = pin_slm_addr(pmeta);
        // QK publishes the rescale factors at P_READY, before PV shares P.
        if constexpr (kIsV32)
          XE_SLM_LOAD_BLOCK<512, kFacOff>::copy(pmeta_p, fb);
        const uint32_t kbase_p = pin_slm_addr(kbase);
        vt_load<0, 512>(kbase_p, t.vt[0][0]);
        vt_load<1024, 1536>(kbase_p, t.vt[1][0]);
        XeRuntimeNamedBarrier::wait(ps_id);
        ps_par ^= 1u;

        if constexpr (!kIsV32)
          XE_SLM_LOAD_BLOCK<512, kFacOff>::copy(pmeta_p, fb);
        const uint32_t pk_base_p =
            pin_slm_addr(kIsV32 ? (pbase + (i >> 1) * L::kPCopyBytes) : pbase);
        XE_SLM_LOAD_BLOCK<512, 0>::copy(pk_base_p, t.pk[0][0]);
        XE_SLM_LOAD_BLOCK<512, 512>::copy(pk_base_p, t.pk[0][1]);
        XE_SLM_LOAD_BLOCK<512, 1024>::copy(pk_base_p, t.pk[0][2]);
        XE_SLM_LOAD_BLOCK<512, 1536>::copy(pk_base_p, t.pk[0][3]);
        XE_SLM_LOAD_BLOCK<512, 2048>::copy(pk_base_p, t.pk[1][0]);
        XE_SLM_LOAD_BLOCK<512, 2560>::copy(pk_base_p, t.pk[1][1]);
        XE_SLM_LOAD_BLOCK<512, 3072>::copy(pk_base_p, t.pk[1][2]);
        XE_SLM_LOAD_BLOCK<512, 3584>::copy(pk_base_p, t.pk[1][3]);

        const uint32_t moved = fb[4] | fb[5] | fb[6] | fb[7];
        if (sycl::any_of_group(sub, moved != 0u))
          pv_rescale(t, fb);

        if (last && !IntraCore32) {
          vt_load<2048, 2048 + 512>(kbase_p, t.vt[0][1]);
          vt_load<2048 + 1024, 2048 + 1536>(kbase_p, t.vt[1][1]);
          u32x8 lb{};
          u32x4 rb{}, mb{};
          XE_SLM_LOAD_BLOCK<512, kInvOff>::copy(pmeta_p, lb);
          XE_SLM_LOAD_BLOCK<256, kRefOff>::copy(pmeta_p, rb);
          XE_SLM_LOAD_BLOCK<256, kMaxOff>::copy(pmeta_p, mb);
          // All SLM reads from kbase/pbase for this slot are complete; release
          // the slot before the final tile's PV DPAS + pipelined O epilogue.
          XeRuntimeNamedBarrier::signal(bar + L::kKDone + slot,
                                        XeBarrierRole::Producer, 8u, 4u);
          done = true;
          f32x4 lsum, ref, mx, inv;
          const float pos_inf = std::numeric_limits<float>::infinity();
          for (int g = 0; g < 4; ++g) {
            lsum[g] = sycl::bit_cast<float>(lb[2 * g]) +
                      sycl::bit_cast<float>(lb[2 * g + 1]);
            ref[g] = sycl::bit_cast<float>(rb[g]);
            mx[g] = sycl::bit_cast<float>(mb[g]);
            inv[g] =
                common::compute_merge_inv_den<true>(ref[g], lsum[g], sink[g]);
          }
          if ((i & 1u) == 0u) {
            const uint32_t g = i >> 1;
            const float l_own = lsum[g];
            const float r_own = ref[g];
            const float m_own = mx[g];
            const int64_t o =
                int64_t(tok) * int64_t(kHeads) + int64_t(g * 16u + lane);
            if (a.lse != nullptr) {
              a.lse[o] = (l_own > 0.0f)
                             ? ((r_own + sycl::native::log2(l_own)) * LOG_E_2)
                             : pos_inf;
            }
            if (a.max_logits != nullptr) {
              a.max_logits[o] = (l_own > 0.0f) ? (m_own * LOG_E_2) : neg_inf;
            }
          }
          pv_all_and_finish_b2d<PrefetchKV>(t, inv, tok_obase, 64u * i);
        } else {
          // Run first-half PV DPAS on t.vt[*][0] (loaded during P_SHARED
          // wait), then load second-half V^T, release SLM slot early on
          // non-last tiles (last tile in IntraCore32 still reads pmeta below),
          // and run second-half PV DPAS.
          pv_all_half<0>(t);
          vt_load<2048, 2048 + 512>(kbase_p, t.vt[0][1]);
          vt_load<2048 + 1024, 2048 + 1536>(kbase_p, t.vt[1][1]);
          if (!last) {
            XeRuntimeNamedBarrier::signal(bar + L::kKDone + slot,
                                          XeBarrierRole::Producer, 8u, 4u);
            done = true;
          }
          pv_all_half<1>(t);
          if (last && half && half_id == 1u) {
            // Sync all 8 Half-1 PV SGs so kbase/pbase reads finish before
            // overlaying the 128 KiB merge buffer onto Half 1's finished SLM.
            XeRuntimeNamedBarrier::sync(bar + L::kPShared + ps_par, 8u);
            ps_par ^= 1u;
            if (i == 0u) {
              // kMergeMetaOff (+128 KiB..+129 KiB) is disjoint from every
              // slot's pmeta stats region, so copying to mbase before the
              // barrier naturally drains the lb1/rb1/mb1 SLM loads before
              // pv_publish overwrites pmeta.
              u32x8 lb1{};
              u32x4 rb1{}, mb1{};
              XE_SLM_LOAD_BLOCK<512, kInvOff>::copy(pmeta, lb1);
              XE_SLM_LOAD_BLOCK<256, kRefOff>::copy(pmeta, rb1);
              XE_SLM_LOAD_BLOCK<256, kMaxOff>::copy(pmeta, mb1);
              const uint32_t mbase = slm_wg + L::kMergeMetaOff;
              XE_SLM_STORE_BLOCK<512>::copy(lb1, mbase);
              XE_SLM_STORE_BLOCK<256>::copy(rb1, mbase + 512u);
              XE_SLM_STORE_BLOCK<256>::copy(mb1, mbase + 768u);
            }
            XeRuntimeNamedBarrier::sync(bar + L::kPShared + ps_par, 8u);
            ps_par ^= 1u;
            pv_publish(t, slm_wg + L::kMergeOff + i * 16384u);
            fence_slm();
            XeRuntimeNamedBarrier::signal(L::kMergeBar, XeBarrierRole::Producer,
                                          8u, 8u);
          } else if (last) {
            u32x8 lb{};
            u32x4 rb{}, mb{};
            XE_SLM_LOAD_BLOCK<512, kInvOff>::copy(pmeta, lb);
            XE_SLM_LOAD_BLOCK<256, kRefOff>::copy(pmeta, rb);
            XE_SLM_LOAD_BLOCK<256, kMaxOff>::copy(pmeta, mb);
            XeRuntimeNamedBarrier::signal(bar + L::kKDone + slot,
                                          XeBarrierRole::Producer, 8u, 4u);
            done = true;
            f32x4 lsum, ref, mx, inv;
            for (int g = 0; g < 4; ++g) {
              lsum[g] = sycl::bit_cast<float>(lb[2 * g]) +
                        sycl::bit_cast<float>(lb[2 * g + 1]);
              ref[g] = sycl::bit_cast<float>(rb[g]);
              mx[g] = sycl::bit_cast<float>(mb[g]);
            }
            if (half) {
              XeRuntimeNamedBarrier::arrive_and_wait(
                  L::kMergeBar, XeBarrierRole::Consumer, 8u, 8u);
              const uint32_t mbase = slm_wg + L::kMergeMetaOff;
              u32x8 lb1{};
              u32x4 rb1{}, mb1{};
              XE_SLM_LOAD_BLOCK<512, 0>::copy(mbase, lb1);
              XE_SLM_LOAD_BLOCK<256, 512>::copy(mbase, rb1);
              XE_SLM_LOAD_BLOCK<256, 768>::copy(mbase, mb1);
              f32x4 f0, f1;
              for (int g = 0; g < 4; ++g) {
                const float l1 = sycl::bit_cast<float>(lb1[2 * g]) +
                                 sycl::bit_cast<float>(lb1[2 * g + 1]);
                const float r1 = sycl::bit_cast<float>(rb1[g]);
                const float rm = sycl::fmax(ref[g], r1);
                f0[g] =
                    (lsum[g] > 0.0f) ? sycl::native::exp2(ref[g] - rm) : 0.0f;
                f1[g] = (l1 > 0.0f) ? sycl::native::exp2(r1 - rm) : 0.0f;
                lsum[g] = lsum[g] * f0[g] + l1 * f1[g];
                ref[g] = rm;
                mx[g] = sycl::fmax(mx[g], sycl::bit_cast<float>(mb1[g]));
              }
              pv_merge(t, slm_wg + L::kMergeOff + i * 16384u, f0, f1);
            }
            const float pos_inf = std::numeric_limits<float>::infinity();
            for (int g = 0; g < 4; ++g) {
              inv[g] =
                  common::compute_merge_inv_den<true>(ref[g], lsum[g], sink[g]);
            }
            if ((i & 1u) == 0u) {
              const uint32_t g = i >> 1;
              const float l_own = lsum[g];
              const float r_own = ref[g];
              const float m_own = mx[g];
              const int64_t o =
                  int64_t(tok) * int64_t(kHeads) + int64_t(g * 16u + lane);
              if (a.lse != nullptr) {
                a.lse[o] = (l_own > 0.0f)
                               ? ((r_own + sycl::native::log2(l_own)) * LOG_E_2)
                               : pos_inf;
              }
              if (a.max_logits != nullptr) {
                a.max_logits[o] = (l_own > 0.0f) ? (m_own * LOG_E_2) : neg_inf;
              }
            }
            pv_finish_b2d(t, inv, tok_obase, 64u * i);
          }
        }
        if (!done) {
          XeRuntimeNamedBarrier::signal(bar + L::kKDone + slot,
                                        XeBarrierRole::Producer, 8u, 4u);
        }
        slot = (slot + 1u == L::kSlots) ? 0u : (slot + 1u);
      }
    }
  }
}

// Extended persistent args for narrow-head (Heads in {16, 32}) H-split kernels,
// supporting both single-launch unsplit (split_wgs == 1) and Split-K + K2
// reduction (split_wgs > 1, writing BF16 o_part and FP32 lse/sum_part).
struct HSplitNarrowArgs : common::PersistentArgs {
  uint8_t *__restrict__ o_part;
  float *__restrict__ sum_part;
  uint32_t split_wgs;
  uint32_t split_wgs_mul;
  uint32_t split_wgs_shift;
  uint32_t pad;

  CUTLASS_DEVICE uint32_t div_split_wgs(uint32_t x) const {
    return uint32_t((uint64_t(x) * uint64_t(split_wgs_mul)) >> split_wgs_shift);
  }
};
static_assert(std::is_trivially_copyable_v<HSplitNarrowArgs>);

template <bool WideKv, uint32_t Heads, common::KvKind Kind, bool SplitK,
          bool BypassL2 = false>
HSPLIT_INLINE void hsplit_narrow_kernel_body(const HSplitNarrowArgs &a,
                                             sycl::nd_item<1> it,
                                             uint32_t slm0) {
  static_assert(Heads == 16u || Heads == 32u || (Heads == 64u && SplitK),
                "hsplit_narrow_kernel_body supports Heads in {16, 32} or "
                "(Heads == 64 && SplitK)");
  static_assert(Kind != common::KvKind::kV41ExtraMxfp4 ||
                    (Heads == 64u && SplitK),
                "MXFP4 extra_kv in narrow/SplitK requires Heads == 64 && "
                "SplitK");
  constexpr uint32_t kChunksK = common::kv_chunks(Kind);
  constexpr uint32_t kDQk = common::kv_d_qk(Kind);
  constexpr bool kIsV32 = common::kv_is_v32(Kind);
  using L = HSplitLayout<false, Heads, kChunksK, SplitK, kIsV32>;
  using KPipe = cute_ext::XePipelineAsync<L::kSlots, L::kKReady, L::kKDone,
                                          L::kLdSgs, L::kQkSgs, L::kPvSgs>;
  using PReadyRing =
      cute_ext::XeNamedBarrierRing<L::kSlots, L::kPReady, L::kQkSgs, L::kPvSgs>;
  using Off = std::conditional_t<WideKv, uint64_t, uint32_t>;
  constexpr uint32_t kHBlocks = Heads / 16u;
  constexpr uint32_t kDStrips = 64u / Heads;
  constexpr int64_t kOPartStrideBytes =
      common::splitk_opart_stride_bytes(int(kHBlocks));

  const auto sub = it.get_sub_group();
  const uint32_t sg = sub.get_group_id()[0];
  const uint32_t lane = sub.get_local_id()[0];
  const uint32_t wg = uint32_t(it.get_group(0));
  const uint32_t groups = a.num_wgs;
  const uint32_t split_wgs = SplitK ? a.split_wgs : 1u;
  const uint32_t total_jobs = SplitK ? (a.s_q * split_wgs) : a.s_q;
  if (wg >= total_jobs)
    return;

  constexpr bool kIsBf16_576 = (Kind == common::KvKind::kBf16_576);
  constexpr bool kIsBf16 = (Kind == common::KvKind::kBf16_512) || kIsBf16_576;
  constexpr bool kCanHaveExtra = !kIsBf16;
  const uint32_t main_tiles = (a.topk + kTile - 1u) / kTile;
  const uint32_t tiles =
      kCanHaveExtra ? (main_tiles + (a.extra_topk + kTile - 1u) / kTile)
                    : main_tiles;
  const float sm2 = a.sm_scale_log2;

  enum : uint32_t { kPV, kLD, kQK };
  // Second-wave role flip for Heads == 64 (2 WGs/core): swap LD and QK
  // sub-group ranges on the second wave so co-resident WGs interleave LD and
  // QK across execution units.
  const uint32_t flip = (Heads == 64u && wg >= a.cores) ? 1u : 0u;
  const uint32_t rs = (Heads == 64u && sg >= 8u) ? (sg ^ (flip << 2)) : sg;
  const uint32_t role =
      (rs < L::kPvSgs) ? kPV : ((rs < L::kPvSgs + L::kLdSgs) ? kLD : kQK);
  const uint32_t ri = (rs < L::kPvSgs) ? rs
                                       : ((rs < L::kPvSgs + L::kLdSgs)
                                              ? (rs - L::kPvSgs)
                                              : (rs - L::kPvSgs - L::kLdSgs));

  const uint32_t jobs = (total_jobs - wg + groups - 1u) / groups;
  const auto job_id = [=](uint32_t jb) { return wg + jb * groups; };
  const auto job_tok = [=](uint32_t jb) {
    const uint32_t jid = job_id(jb);
    if constexpr (SplitK)
      return a.div_split_wgs(jid);
    else
      return jid;
  };
  const auto job_sp = [=](uint32_t jb) {
    if constexpr (SplitK) {
      const uint32_t jid = job_id(jb);
      return jid - a.div_split_wgs(jid) * split_wgs;
    } else {
      (void)jb;
      return 0u;
    }
  };
  const bool has_len = (!kCanHaveExtra || a.extra_topk == 0u)
                           ? (a.topk_length != nullptr)
                           : (a.extra_topk_length != nullptr);
  const auto g_topk_len =
      sycl::address_space_cast<sycl::access::address_space::global_space,
                               sycl::access::decorated::no>(a.topk_length);
  const auto g_extra_topk_len =
      sycl::address_space_cast<sycl::access::address_space::global_space,
                               sycl::access::decorated::no>(
          a.extra_topk_length);
  const auto g_indices =
      sycl::address_space_cast<sycl::access::address_space::global_space,
                               sycl::access::decorated::no>(a.indices);
  const auto g_extra_indices =
      sycl::address_space_cast<sycl::access::address_space::global_space,
                               sycl::access::decorated::no>(a.extra_indices);
  // Clamp per-token active tiles from device topk_length / extra_topk_length
  // so short-context requests inside a wide topk buffer skip trailing empty
  // tiles across QK, LD, and PV in lockstep.
  const auto tok_active_tiles = [=](uint32_t tok) -> uint32_t {
    if (!has_len)
      return tiles;
    const uint32_t lrow = a.div_length_rows(tok);
    if (!kCanHaveExtra || a.extra_topk == 0u) {
      const int32_t v = g_topk_len[lrow];
      const uint32_t eff =
          (v <= 0) ? 0u : ((uint32_t(v) < a.topk) ? uint32_t(v) : a.topk);
      const uint32_t t = (eff + kTile - 1u) / kTile;
      return SplitK ? t : ((t > 0u) ? t : 1u);
    }
    const int32_t ev = g_extra_topk_len[lrow];
    const uint32_t eeff =
        (ev <= 0)
            ? 0u
            : ((uint32_t(ev) < a.extra_topk) ? uint32_t(ev) : a.extra_topk);
    const uint32_t t = main_tiles + (eeff + kTile - 1u) / kTile;
    return SplitK ? t : ((t > 0u) ? t : 1u);
  };
  const uint32_t full_tps =
      SplitK ? a.div_split_wgs(tiles + split_wgs - 1u) : tiles;
  const auto job_range = [=](uint32_t jb, uint32_t &p_begin, uint32_t &p_end) {
    const uint32_t act = tok_active_tiles(job_tok(jb));
    if constexpr (SplitK) {
      const uint32_t tok_tps =
          has_len ? a.div_split_wgs(act + split_wgs - 1u) : full_tps;
      const uint32_t sp = job_sp(jb);
      const uint32_t b = sp * tok_tps;
      const uint32_t e = b + tok_tps;
      p_begin = (b < act) ? b : act;
      p_end = (e < act) ? e : act;
    } else {
      p_begin = 0u;
      p_end = act;
    }
  };
  const auto q_addr = [=](uint32_t tok, uint32_t j) {
    return reinterpret_cast<uint64_t>(a.q) +
           (uint64_t(tok) * uint64_t(Heads) + uint64_t(j) * 16u) *
               uint64_t(kDQk) * 2ull;
  };

  const float neg_inf = -std::numeric_limits<float>::infinity();

  if (role == kQK) {
    const uint32_t j = ri;
    QkThread<kChunksK> t;
    uint32_t slot = 0u;
    for (uint32_t jb = 0u; jb < jobs; ++jb) {
      uint32_t p_begin = 0u, p_end = 0u;
      job_range(jb, p_begin, p_end);
      if (p_begin >= p_end)
        continue;
      q_load<kChunksK>(t, q_addr(job_tok(jb), j));
      const float tau = common::smx_tau_for_tiles(a.total_blocks);
      float ref = std::numeric_limits<float>::lowest();
      float tmax = neg_inf;
      const uint32_t pf_tile = (p_end - p_begin > 4u) ? (p_end - 4u) : p_begin;
      for (uint32_t p = p_begin; p < p_end; ++p) {
        if (p == pf_tile && jb + 1u < jobs)
          XE_GMEM_PREFETCH_BLOCK512<kChunksK * 2>::copy(
              q_addr(job_tok(jb + 1u), j));
        KPipe::Ready::arrive_and_wait(slot);
        const uint32_t kbase = slm0 + slot * L::kKSlotBytesC;
        const uint32_t kbase_p = pin_slm_addr(kbase);
        u32x4 bias{};
        XE_SLM_LOAD_BLOCK<256, L::kBiasOffC>::copy(kbase_p, bias);
        Bf16x16 k0{}, k1{}, k2{}, k3{};
        XE_SLM_LOAD_BLOCK<512, 0>::copy(kbase_p, k0);
        XE_SLM_LOAD_BLOCK<512, 512>::copy(kbase_p, k1);
        XE_SLM_LOAD_BLOCK<512, 1024>::copy(kbase_p, k2);
        XE_SLM_LOAD_BLOCK<512, 1536>::copy(kbase_p, k3);
        if constexpr (kIsV32) {
          f32x8 tmp[4];
          const uint32_t kscale_p = pin_slm_addr(kbase + L::kScaleOffC);
          qk_chunk_v32<0>(t, tmp, kbase_p, kscale_p, k0, k1, k2, k3);
        } else {
          qk_chunk<0, kChunksK>(t, kbase_p, k0, k1, k2, k3);
        }
        XE_ADD_ROW_BIAS_F32x8<0>::apply(t.s[0], bias);
        XE_ADD_ROW_BIAS_F32x8<1>::apply(t.s[1], bias);
        XE_ADD_ROW_BIAS_F32x8<2>::apply(t.s[2], bias);
        XE_ADD_ROW_BIAS_F32x8<3>::apply(t.s[3], bias);
        qk_handoff(t.s, ref, tmax, sm2, tau, p == p_begin,
                   slm0 + L::kPOff + slot * L::kPBytesH + L::kPMetaOff, j);
        PReadyRing::fence_and_signal(slot);
        slot = (slot + 1u == L::kSlots) ? 0u : (slot + 1u);
      }
    }
  } else if (role == kLD) {
    const uint32_t j = ri;
    constexpr bool kHasScales = (Kind == common::KvKind::kV41Mxfp8) ||
                                (Kind == common::KvKind::kV41ExtraMxfp4);
    constexpr bool kExtraMxfp4 = (Kind == common::KvKind::kV41ExtraMxfp4);
    Fp8DequantSelectors sel{};
    if constexpr (!kIsBf16) {
      sel = make_fp8_selectors(lane);
      sel.unit_scale = pin_grf<true>(sel.unit_scale);
    }
    Mxfp4DequantSelectors sel4{};
    if constexpr (kExtraMxfp4) {
      sel4 = make_mxfp4_selectors(lane);
      sel4.unit_scale = sel.unit_scale;
    }

    uint32_t total = 0u;
    if (!has_len && !SplitK) {
      total = jobs * tiles;
    } else {
      for (uint32_t jb = 0u; jb < jobs; ++jb) {
        uint32_t pb = 0u, pe = 0u;
        job_range(jb, pb, pe);
        if (pe > pb)
          total += pe - pb;
      }
      if (total == 0u)
        return;
    }

    uint32_t a_job = 0u;
    uint32_t a_tok = 0u;
    uint32_t a_idx_tok = 0u;
    uint32_t a_p = 0u, a_end = 0u;
    uint32_t len = 0u;
    uint32_t elen = 0u;

    const auto load_ld_job = [&](uint32_t jb, uint32_t &nb, uint32_t &ne,
                                 uint32_t &nlen, uint32_t &nelen) {
      const uint32_t tok = job_tok(jb);
      const uint32_t lrow = a.div_length_rows(tok);
      const int32_t v =
          (a.topk_length != nullptr) ? g_topk_len[lrow] : INT32_MAX;
      nlen = (v <= 0) ? 0u : ((uint32_t(v) < a.topk) ? uint32_t(v) : a.topk);
      if constexpr (kCanHaveExtra) {
        const int32_t ev = (a.extra_topk_length != nullptr)
                               ? g_extra_topk_len[lrow]
                               : INT32_MAX;
        nelen = (ev <= 0) ? 0u
                          : ((uint32_t(ev) < a.extra_topk) ? uint32_t(ev)
                                                           : a.extra_topk);
      } else {
        nelen = 0u;
      }
      uint32_t act = tiles;
      if (has_len) {
        if (!kCanHaveExtra || a.extra_topk == 0u) {
          const uint32_t t = (nlen + kTile - 1u) / kTile;
          act = SplitK ? t : ((t > 0u) ? t : 1u);
        } else {
          const uint32_t t = main_tiles + (nelen + kTile - 1u) / kTile;
          act = SplitK ? t : ((t > 0u) ? t : 1u);
        }
      }
      if constexpr (SplitK) {
        const uint32_t tok_tps =
            has_len ? a.div_split_wgs(act + split_wgs - 1u) : full_tps;
        const uint32_t sp = job_sp(jb);
        const uint32_t b = sp * tok_tps;
        const uint32_t e = b + tok_tps;
        nb = (b < act) ? b : act;
        ne = (e < act) ? e : act;
      } else {
        nb = 0u;
        ne = act;
      }
    };

    load_ld_job(a_job, a_p, a_end, len, elen);
    while (a_job + 1u < jobs && a_p >= a_end) {
      ++a_job;
      load_ld_job(a_job, a_p, a_end, len, elen);
    }
    a_tok = job_tok(a_job);
    a_idx_tok = a_tok >> a.hg_shift();

    struct Key {
      const uint8_t *base;
      Off stride;
      uint32_t id;
      uint32_t skv;
      bool in_range;
      bool is_ex;
    };
    const auto read_key = [&]() {
      const uint32_t ap_u = sycl::group_broadcast(sub, a_p, 0);
      const bool ex = kCanHaveExtra && (ap_u >= main_tiles);
      const uint32_t pos =
          (ex ? (ap_u - main_tiles) : ap_u) * kTile + j * 8u + (lane & 7u);
      const uint32_t limit = ex ? elen : len;
      const auto ip =
          ex ? (g_extra_indices +
                int64_t(a_idx_tok) * a.stride_extra_indices_s_q)
             : (g_indices + int64_t(a_idx_tok) * a.stride_indices_s_q);
      Key k;
      k.skv = ex ? a.extra_s_kv : a.s_kv;
      k.stride = Off(ex ? a.stride_extra_kv_block : a.stride_kv_block);
      k.base = ex ? a.extra_kv : a.kv;
      k.in_range = (pos < limit);
      k.is_ex = ex;
      uint32_t id = uint32_t(ip[k.in_range ? pos : 0u]);
#if defined(__SYCL_DEVICE_ONLY__)
      asm volatile("" : "+rw"(id));
#endif
      k.id = id;
      return k;
    };
    const auto advance_key = [&]() {
      if (a_p + 1u < a_end) {
        ++a_p;
      } else {
        while (a_job + 1u < jobs) {
          ++a_job;
          uint32_t nb = 0u, ne = 0u, nlen = 0u, nelen = 0u;
          load_ld_job(a_job, nb, ne, nlen, nelen);
          if (ne > nb) {
            a_tok = job_tok(a_job);
            a_idx_tok = a_tok >> a.hg_shift();
            a_p = nb;
            a_end = ne;
            len = nlen;
            elen = nelen;
            break;
          }
        }
      }
    };
    const auto next_key = [&]() {
      advance_key();
      return read_key();
    };

    typename KPipe::State k_state{};
    if constexpr (kIsBf16) {
      u32x8 lo[8], hi[8];
      u32x2 rope[8];
      constexpr uint32_t kBf16RowB =
          kIsBf16_576 ? kBf16_576RowBytes : kBf16RowBytes;
      Key cur = read_key();
      const uint32_t ps = a.page_shift();
      const uint32_t pm = (1u << ps) - 1u;
      auto key_off = [&](const Key &k, bool &valid) -> Off {
        valid = k.in_range && (k.id < k.skv);
        const uint32_t safe_id = valid ? k.id : 0u;
        return Off(safe_id >> ps) * k.stride +
               Off(safe_id & pm) * Off(kBf16RowB);
      };
      bool cur_valid = false;
      const Off cur_off = key_off(cur, cur_valid);
      uint32_t cur_mask = cur_valid ? ~0u : 0u;
      float cur_bias = cur_valid ? 0.0f : neg_inf;
      ld_load_bf16_half(cur.base, cur_off, lo);
      ld_load_bf16_half(cur.base + 512, cur_off, hi);
      if constexpr (kIsBf16_576) {
        ld_load_bf16_rope(cur.base + 1024, cur_off, rope);
      }
      Key nxt = next_key();
      while (k_state.count() < total) {
        bool nxt_valid = false;
        const Off nxt_off = key_off(nxt, nxt_valid);
        nxt = next_key();
        KPipe::producer_acquire(k_state);
        const uint32_t kbase = slm0 + k_state.index() * L::kKSlotBytesC;
        fence_sw();
        ld_bf16_half_to_slm<0, 0, 8>(lo, cur_mask, kbase + j * 512u);
        ld_load_bf16_half(a.kv, nxt_off, lo);
        ld_bf16_half_to_slm<8, 0, 8>(hi, cur_mask, kbase + j * 512u);
        if constexpr (kIsBf16_576) {
          ld_bf16_half_to_slm<16, 0, 2>(rope, cur_mask, kbase + j * 512u);
        }
        XE_SLM_STORE_BLOCK<64>::copy(cur_bias, kbase + L::kBiasOffC + j * 64u);
        KPipe::producer_commit(k_state);
        ld_load_bf16_half(a.kv + 512, nxt_off, hi);
        if constexpr (kIsBf16_576) {
          ld_load_bf16_rope(a.kv + 1024, nxt_off, rope);
        }
        cur_mask = nxt_valid ? ~0u : 0u;
        cur_bias = nxt_valid ? 0.0f : neg_inf;
        ++k_state;
      }
    } else if constexpr (kIsV32) {
      using TileT = LdTile<common::KvKind::kFp8V32_576>;
      const u32x2 unit_sct = pin_grf_u32x2(0x7F7F7F7Fu);
      const auto fill = [&](const Key &k, TileT &t) {
        const bool valid = k.in_range && (k.id < k.skv);
        const uint32_t ps = k.is_ex ? a.extra_page_shift() : a.page_shift();
        const uint32_t pm = (1u << ps) - 1u;
        const uint32_t safe_id = valid ? k.id : 0u;
        const Off off = Off(safe_id >> ps) * k.stride +
                        Off(safe_id & pm) * Off(kFp8V32RowBytes);
        ld_load_tile_v32(k.base, off, t);
        t.mask = valid ? ~0u : 0u;
        t.bias = valid ? 0.0f : neg_inf;
      };
      TileT buf_a;
      Key key = read_key();
      fill(key, buf_a);
      key = next_key();

      const auto step = [&](const TileT &use, TileT &next) {
        fill(key, next);
        key = next_key();
        KPipe::producer_acquire(k_state);
        const uint32_t kbase = slm0 + k_state.index() * L::kKSlotBytesC;
        fence_sw();
        ld_bdpas_all<0>(use.r, unit_sct, sel, use.mask, kbase + j * 512u);
        ld_bf16_half_to_slm<16, 0, 2>(use.rope, use.mask, kbase + j * 512u);
        CUTE_UNROLL
        for (uint32_t g = 0u; g < 4u; ++g) {
          const uint32_t sc_u = use.sc[g] & use.mask;
          XE_SLM_STORE_BLOCK<64>::copy(sc_u, kbase + L::kScaleOffC + g * 256u +
                                                 j * 64u);
        }
        XE_SLM_STORE_BLOCK<64>::copy(use.bias, kbase + L::kBiasOffC + j * 64u);
        KPipe::producer_commit(k_state);
        ++k_state;
      };
      while (k_state.count() < total) {
        TileT nxt;
        step(buf_a, nxt);
        buf_a = nxt;
      }
    } else {
      using TileT = LdTile<Kind>;
      constexpr uint32_t kRowB = kHasScales ? kRowBytes : kRaw512RowBytes;
      const auto fill = [&](const Key &k, TileT &t) {
        const bool valid = k.in_range && (k.id < k.skv);
        const uint32_t ps = k.is_ex ? a.extra_page_shift() : a.page_shift();
        const uint32_t pm = (1u << ps) - 1u;
        if constexpr (kExtraMxfp4) {
          t.is_mxfp4 = k.is_ex;
          if (k.is_ex) {
            const Off pg_off = Off(k.id >> ps) * k.stride;
            const Off sl = Off(k.id & pm);
            const Off data_off =
                valid ? (pg_off + sl * Off(kMxfp4DataBytes)) : Off(0);
            const Off scale_off =
                valid ? (pg_off + Off(pm + 1u) * Off(kMxfp4DataBytes) +
                         sl * Off(16u))
                      : Off(0);
            ld_load_mxfp4_tile(k.base, data_off, scale_off, t.r, t.sc);
          } else {
            const uint32_t safe_id = valid ? k.id : 0u;
            const Off off =
                Off(safe_id >> ps) * k.stride + Off(safe_id & pm) * Off(kRowB);
            ld_load_tile<true>(k.base, off, t);
          }
        } else {
          const uint32_t safe_id = valid ? k.id : 0u;
          const Off off =
              Off(safe_id >> ps) * k.stride + Off(safe_id & pm) * Off(kRowB);
          ld_load_tile<kHasScales, BypassL2 && !kHasScales>(k.base, off, t);
        }
        t.mask = valid ? ~0u : 0u;
        t.bias = valid ? 0.0f : neg_inf;
      };

      TileT buf_a;
      u32x2 unit_sct{};
      if constexpr (!kHasScales)
        unit_sct = pin_grf_u32x2(0x7F7F7F7Fu);
      Key key = read_key();
      fill(key, buf_a);
      key = next_key();

      const auto step = [&](const TileT &use, TileT &next) {
        if constexpr (BypassL2 && !kHasScales && !kExtraMxfp4) {
          Key cur_key = key;
          key = next_key();
          KPipe::producer_acquire(k_state);
          const uint32_t kbase = slm0 + k_state.index() * kKSlotBytes;
          fence_sw();
          ld_bdpas_all<0, 12>(use.r, unit_sct, sel, use.mask, kbase + j * 512u);
          fill(cur_key, next);
          ld_bdpas_all<12, 16>(use.r, unit_sct, sel, use.mask,
                               kbase + j * 512u);
          XE_SLM_STORE_BLOCK<64>::copy(use.bias, kbase + kBiasOff + j * 64u);
          KPipe::producer_commit(k_state);
          ++k_state;
          return;
        }
        fill(key, next);
        key = next_key();
        KPipe::producer_acquire(k_state);
        const uint32_t kbase = slm0 + k_state.index() * kKSlotBytes;
        u32x2 sct;
        if constexpr (kHasScales) {
          sct = ld_scales_by_chunk(use.sc, use.mask);
        } else {
          sct = unit_sct;
        }
        fence_sw();
        if constexpr (kExtraMxfp4) {
          if (use.is_mxfp4) {
            ld_bdpas_mxfp4_all(use.r, sct, sel4, use.mask, kbase + j * 512u);
          } else {
            ld_bdpas_all<0>(use.r, sct, sel, use.mask, kbase + j * 512u);
          }
        } else {
          ld_bdpas_all<0>(use.r, sct, sel, use.mask, kbase + j * 512u);
        }
        XE_SLM_STORE_BLOCK<64>::copy(use.bias, kbase + kBiasOff + j * 64u);
        KPipe::producer_commit(k_state);
        ++k_state;
      };

      while (k_state.count() < total) {
        TileT nxt;
        step(buf_a, nxt);
        buf_a = nxt;
      }
    }
    KPipe::producer_tail(k_state);
  } else {
    const uint32_t i = ri;
    PvThread t;
    f32x4 sink{};
    CUTE_UNROLL
    for (uint32_t g = 0u; g < kHBlocks; ++g) {
      sink[g] =
          (a.attn_sink != nullptr) ? a.attn_sink[lane + g * 16u] : neg_inf;
    }

    uint32_t slot = 0u;
    for (uint32_t jb = 0u; jb < jobs; ++jb) {
      const uint32_t tok = job_tok(jb);
      const uint32_t sp = job_sp(jb);
      uint32_t p_begin = 0u, p_end = 0u;
      job_range(jb, p_begin, p_end);
      // Empty splits (p_begin >= p_end) skip the tile loop and fall through to
      // the single SplitK epilogue with zeroed t.acc and lb, writing neg_inf
      // lse/max_logits, 0.0f sum_part, and 0.0f o_part (no NaN * 0.0f in K2).
      pv_zero(t);
      float l = 0.0f;
      u32x8 lb{};
      u32x4 rb{}, mb{};
      for (uint32_t p = p_begin; p < p_end; ++p) {
        const bool last = (p + 1u == p_end);
        PReadyRing::arrive_and_wait(slot);
        const uint32_t kslot_base = slm0 + slot * L::kKSlotBytesC;
        const uint32_t kbase0 = kslot_base + i * kDStrips * 4096u;
        const uint32_t pbase = slm0 + L::kPOff + slot * L::kPBytesH;
        const uint32_t pmeta = pbase + L::kPMetaOff;
        if constexpr (kIsV32) {
          pv_softmax_v32<Heads>(l, sm2, last, pbase, pmeta,
                                kslot_base + L::kScaleOffC, i, lane, sub);
        } else {
          pv_softmax(l, sm2, last, pbase, i, lane);
        }
        fence_slm();
        const uint32_t kbase0_p = pin_slm_addr(kbase0);
        if constexpr (Heads >= 32u) {
          // Overlap P_SHARED barrier wait with loading the first 32-D of V^T
          // (V in kbase0 is already valid since P_READY).
          nbarrier_signal_all_imm<L::kPShared, L::kPvSgs>();
          vt_load<0, 512>(kbase0_p, t.vt[0][0]);
          vt_load<1024, 1536>(kbase0_p, t.vt[1][0]);
          nbarrier_wait_imm<L::kPShared>();
        } else {
          nbarrier_sync_imm<L::kPShared, L::kPvSgs>();
        }

        u32x8 fb{};
        const uint32_t pmeta_p = pin_slm_addr(pmeta);
        XE_SLM_LOAD_BLOCK<512, kFacOff>::copy(pmeta_p, fb);
        const uint32_t pk_base0_p = pin_slm_addr(
            kIsV32 ? (pbase + (Heads == 64u ? (i >> 1)
                                            : (Heads == 32u ? i : (2u * i))) *
                                  L::kPCopyBytes)
                   : pbase);
        cute::for_each(cute::make_int_sequence<kHBlocks>{}, [&](auto g_c) {
          constexpr uint32_t g = uint32_t(decltype(g_c)::value);
          XE_SLM_LOAD_BLOCK<512, g * 512u>::copy(pk_base0_p, t.pk[0][g]);
          XE_SLM_LOAD_BLOCK<512, L::kPKhStride + g * 512u>::copy(pk_base0_p,
                                                                 t.pk[1][g]);
        });

        if constexpr (Heads < 32u) {
          vt_load<0, 512>(kbase0_p, t.vt[0][0]);
          vt_load<1024, 1536>(kbase0_p, t.vt[1][0]);
        }

        uint32_t moved = fb[4];
        if constexpr (kHBlocks >= 2u)
          moved |= fb[5];
        if constexpr (kHBlocks >= 4u)
          moved |= fb[6] | fb[7];
        if (sycl::any_of_group(sub, moved != 0u))
          pv_rescale_narrow<Heads>(t, fb);

        cute::for_each(cute::make_int_sequence<kDStrips>{}, [&](auto ds_c) {
          constexpr uint32_t ds = uint32_t(decltype(ds_c)::value);
          const uint32_t kb_p =
              (ds == 0u) ? kbase0_p : pin_slm_addr(kbase0 + ds * 4096u);
          if constexpr (kIsV32 && Heads == 16u && ds == 2u) {
            const uint32_t pk_base1_p =
                pin_slm_addr(pbase + (2u * i + 1u) * L::kPCopyBytes);
            XE_SLM_LOAD_BLOCK<512, 0>::copy(pk_base1_p, t.pk[0][0]);
            XE_SLM_LOAD_BLOCK<512, L::kPKhStride>::copy(pk_base1_p, t.pk[1][0]);
          }
          if constexpr (Heads >= 32u) {
            if constexpr (ds > 0u) {
              vt_load<0, 512>(kb_p, t.vt[0][0]);
              vt_load<1024, 1536>(kb_p, t.vt[1][0]);
            }
            pv_strip_narrow_half<Heads, int(ds), 0>(t);
            vt_load<2048, 2048 + 512>(kb_p, t.vt[0][1]);
            vt_load<2048 + 1024, 2048 + 1536>(kb_p, t.vt[1][1]);
            if constexpr (ds + 1u == kDStrips) {
              if (last) {
                XE_SLM_LOAD_BLOCK<512, kInvOff>::copy(pmeta_p, lb);
                XE_SLM_LOAD_BLOCK<256, kRefOff>::copy(pmeta_p, rb);
                XE_SLM_LOAD_BLOCK<256, kMaxOff>::copy(pmeta_p, mb);
              }
              KPipe::Free::signal(slot);
            }
            pv_strip_narrow_half<Heads, int(ds), 1>(t);
          } else {
            vt_load<2048, 2048 + 512>(kb_p, t.vt[0][1]);
            vt_load<2048 + 1024, 2048 + 1536>(kb_p, t.vt[1][1]);
            pv_strip_narrow_half<Heads, int(ds), 0>(t);
            if constexpr (ds + 1u < kDStrips) {
              const uint32_t kb_nxt_p =
                  pin_slm_addr(kbase0 + (ds + 1u) * 4096u);
              vt_load<0, 512>(kb_nxt_p, t.vt[0][0]);
              vt_load<1024, 1536>(kb_nxt_p, t.vt[1][0]);
            } else {
              if (last) {
                XE_SLM_LOAD_BLOCK<512, kInvOff>::copy(pmeta_p, lb);
                XE_SLM_LOAD_BLOCK<256, kRefOff>::copy(pmeta_p, rb);
                XE_SLM_LOAD_BLOCK<256, kMaxOff>::copy(pmeta_p, mb);
              }
              KPipe::Free::signal(slot);
            }
            pv_strip_narrow_half<Heads, int(ds), 1>(t);
          }
        });
        slot = (slot + 1u == L::kSlots) ? 0u : (slot + 1u);
      }

      // Epilogue outside the tile loop so t.vt/t.pk/fb are dead and store
      // addresses cannot be hoisted across the hot loop.
      f32x4 lsum{}, ref{}, mx{}, inv{};
      const float pos_inf = std::numeric_limits<float>::infinity();
      CUTE_UNROLL
      for (uint32_t g = 0u; g < kHBlocks; ++g) {
        lsum[g] = sycl::bit_cast<float>(lb[2u * g]) +
                  sycl::bit_cast<float>(lb[2u * g + 1u]);
        ref[g] = sycl::bit_cast<float>(rb[g]);
        mx[g] = sycl::bit_cast<float>(mb[g]);
      }
      if constexpr (SplitK) {
        CUTE_UNROLL
        for (uint32_t g = 0u; g < kHBlocks; ++g) {
          inv[g] = (lsum[g] > 0.0f) ? sycl::native::recip(lsum[g]) : 0.0f;
        }
        if ((i & 1u) == 0u) {
          const uint32_t g = i >> 1;
          const float l_own = lsum[g];
          const float r_own = ref[g];
          const float m_own = mx[g];
          const int64_t mo_base =
              (int64_t(tok) * int64_t(split_wgs) + int64_t(sp)) *
                  int64_t(Heads) +
              int64_t(g * 16u);
          XE_GMEM_STORE_BLOCK<64, false>::copy(
              (l_own > 0.0f) ? r_own : neg_inf,
              reinterpret_cast<uint64_t>(a.lse + mo_base));
          XE_GMEM_STORE_BLOCK<64, false>::copy(
              l_own, reinterpret_cast<uint64_t>(a.sum_part + mo_base));
          if (a.max_logits != nullptr) {
            XE_GMEM_STORE_BLOCK<64, false>::copy(
                (l_own > 0.0f) ? (m_own * LOG_E_2) : neg_inf,
                reinterpret_cast<uint64_t>(a.max_logits + mo_base));
          }
        }
        const uint64_t opart_slot =
            reinterpret_cast<uint64_t>(a.o_part) +
            uint64_t((int64_t(tok) * int64_t(split_wgs) + int64_t(sp)) *
                     kOPartStrideBytes);
        pv_finish_splitk_narrow<Heads>(t, inv, opart_slot, i);
      } else {
        const uint64_t tok_obase =
            reinterpret_cast<uint64_t>(a.out) +
            uint64_t(tok) * uint64_t(Heads) * uint64_t(kD) * 2ull;
        CUTE_UNROLL
        for (uint32_t g = 0u; g < kHBlocks; ++g) {
          inv[g] =
              common::compute_merge_inv_den<true>(ref[g], lsum[g], sink[g]);
        }
        if ((i & 1u) == 0u) {
          const uint32_t g = i >> 1;
          const float l_own = lsum[g];
          const float r_own = ref[g];
          const float m_own = mx[g];
          const int64_t o_base =
              int64_t(tok) * int64_t(Heads) + int64_t(g * 16u);
          if (a.lse != nullptr) {
            XE_GMEM_STORE_BLOCK<64, false>::copy(
                (l_own > 0.0f) ? ((r_own + sycl::native::log2(l_own)) * LOG_E_2)
                               : pos_inf,
                reinterpret_cast<uint64_t>(a.lse + o_base));
          }
          if (a.max_logits != nullptr) {
            XE_GMEM_STORE_BLOCK<64, false>::copy(
                (l_own > 0.0f) ? (m_own * LOG_E_2) : neg_inf,
                reinterpret_cast<uint64_t>(a.max_logits + o_base));
          }
        }
        pv_finish_b2d_narrow<Heads>(t, inv, tok_obase, i);
      }
    }
  }
}

template <bool WideKv, uint32_t Heads, common::KvKind Kind, bool SplitK,
          bool BypassL2 = false>
struct FlashMlaBf16HSplitNarrowKernel {
  HSplitNarrowArgs a;

  void operator()(sycl::nd_item<1> it) const {
    const uint32_t slm_raw =
        uint32_t(reinterpret_cast<uintptr_t>(deepklox::scratch_ptr<void>()));
    hsplit_narrow_kernel_body<WideKv, Heads, Kind, SplitK, BypassL2>(
        a, it, (slm_raw + 63u) & ~63u);
  }

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<kSubgroupSize>,
        DEEPKLOX_GRF_PROP(512),
        sycl::ext::oneapi::experimental::work_group_scratch_size(
            HSplitLayout<false, Heads, common::kv_chunks(Kind), SplitK,
                         common::kv_is_v32(Kind)>::kScratchBytes)};
  }
};

template <bool WideKv, bool IntraCore32, common::KvKind Kind,
          bool PrefetchKV = false>
struct FlashMlaBf16HSplitKernel {
  common::PersistentArgs a;

  void operator()(sycl::nd_item<1> it) const {
    const uint32_t slm_raw =
        uint32_t(reinterpret_cast<uintptr_t>(deepklox::scratch_ptr<void>()));
    hsplit_kernel_body<WideKv, IntraCore32, Kind, PrefetchKV>(
        a, it, (slm_raw + 63u) & ~63u);
  }

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<kSubgroupSize>,
        DEEPKLOX_GRF_PROP(512),
        sycl::ext::oneapi::experimental::work_group_scratch_size(
            HSplitLayout<IntraCore32, 64u, common::kv_chunks(Kind), false,
                         common::kv_is_v32(Kind)>::kScratchBytes)};
  }
};

} // namespace bf16_hsplit
} // namespace FLASH_NAMESPACE
