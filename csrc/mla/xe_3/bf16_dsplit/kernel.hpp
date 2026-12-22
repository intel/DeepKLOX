/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include "../../../namespace_config.h"
#include "../../../register_policy.h"
#include "../../../sycl_launch.h"
#include "../common/launch.hpp"
#include "roles.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>

// D-split FP8-SLM BF16 prefill kernel (4 LD+SMX / 4 D-split QK / 8 PV):
//   - Keeps KV in SLM as 16 KiB MXFP8 + 512 B scales; QK partitions D=512
//     (128 D/SG), dequantizes K in-register, and computes exact BF16 Q x K
//     with FP32 accumulation; PV dequantizes V in-register.
//   - Dispatches 16-SG WholeTok (2 WGs/XeCore) or 32-SG IntraCore32 (1
//   WG/core).

namespace FLASH_NAMESPACE {
namespace bf16_dsplit {

namespace syclex = sycl::ext::oneapi::experimental;

template <bool WideKv, bool IntraCore32, bool ExtraMxfp4 = false>
struct FlashMlaBf16DSplitKernel {
  using Traits = DSplitTraits<IntraCore32>;
  using SharedStorage = typename Traits::SharedStorage;
  static constexpr size_t SharedStorageSize = Traits::SharedStorageSize;
  static constexpr uint32_t kMaxSegs = Traits::kMaxSegs;
  static constexpr float kLowS = -std::numeric_limits<float>::infinity();

  using Pipe = Bf16Pipeline<IntraCore32>;
  using LdSmxRole = Bf16LdSmxCollective<WideKv, IntraCore32, ExtraMxfp4>;
  using QkRole = Bf16QkCollective<IntraCore32>;

  common::PersistentArgs a;

  auto get(syclex::properties_tag) const {
    return syclex::properties{
        syclex::sub_group_size<Traits::SUBGROUP_SIZE>,
        DEEPKLOX_GRF_PROP(512),
        syclex::work_group_scratch_size(SharedStorageSize),
    };
  }

  CUTLASS_DEVICE uint32_t len_row_for(uint32_t tok) const {
    return a.div_length_rows(tok);
  }

  // Clamp per-token active tiles from device topk_length / extra_topk_length
  // so partial-length prefill/decode skips trailing empty tiles in lockstep.
  CUTLASS_DEVICE uint32_t active_blocks_for(uint32_t len_idx) const {
    if (a.extra_topk == 0u) {
      if (a.topk_length == nullptr)
        return a.total_blocks;
      const int32_t v = a.topk_length[len_idx];
      const uint32_t eff =
          (v <= 0) ? 0u : ((uint32_t(v) < a.topk) ? uint32_t(v) : a.topk);
      const uint32_t t = (eff + kTile - 1u) >> 5;
      return (t > 0u) ? t : 1u;
    }
    if (a.extra_topk_length == nullptr)
      return a.total_blocks;
    const uint32_t main_blocks = (a.topk + kTile - 1u) >> 5;
    const int32_t ev = a.extra_topk_length[len_idx];
    const uint32_t eeff =
        (ev <= 0)
            ? 0u
            : ((uint32_t(ev) < a.extra_topk) ? uint32_t(ev) : a.extra_topk);
    const uint32_t t = main_blocks + ((eeff + kTile - 1u) >> 5);
    return (t > 0u) ? t : 1u;
  }

  CUTLASS_DEVICE void plan_segments_prologue(const DSplitSlmTensors &slm,
                                             uint32_t wg_id,
                                             uint32_t half_id) const {
    SegDesc *seg_tab = slm.seg_tab();
    PrologueHdr *hdr = slm.prologue_hdr();

    if constexpr (IntraCore32) {
      const uint32_t q_tok = a.s_q / a.cores;
      const uint32_t r_tok = a.s_q % a.cores;
      const uint32_t tok_base = wg_id * q_tok + (wg_id < r_tok ? wg_id : r_tok);
      const uint32_t my_toks = q_tok + (wg_id < r_tok ? 1u : 0u);
      const uint32_t n_pairs = my_toks >> 1;
      uint32_t has_odd = my_toks & 1u;
      if (n_pairs >= kMaxSegs) {
        has_odd = (half_id == 0u) ? has_odd : 0u;
      }
      const uint32_t seg_end = n_pairs + has_odd;
      const uint32_t k_max = (seg_end > kMaxSegs) ? kMaxSegs : seg_end;

      for (uint32_t k = 0; k < k_max; ++k) {
        SegDesc d{};
        if (k < n_pairs) {
          d.tok = tok_base + (k << 1) + half_id;
          d.len_idx = len_row_for(d.tok);
          d.t_begin = 0u;
          d.t_end = active_blocks_for(d.len_idx);
          d.slot = kUnsplitSlot;
        } else {
          d.tok = tok_base + (n_pairs << 1);
          d.len_idx = len_row_for(d.tok);
          const uint32_t act = active_blocks_for(d.len_idx);
          const uint32_t act2 = (act >= 2u) ? act : 2u;
          const uint32_t mid = act2 >> 1;
          d.t_begin = half_id ? mid : 0u;
          d.t_end = half_id ? act2 : mid;
          d.slot = half_id;
        }
        seg_tab[k] = d;
      }
      hdr->sr0_bit = 0u;
      hdr->seg_end = seg_end;
    } else {
      const uint32_t sr0_bit = read_sr0() & 4u;
      uint32_t pair_cnt = 0u;
      if (a.num_wgs > a.cores && a.num_wgs <= (a.cores << 1)) {
        pair_cnt = a.num_wgs - a.cores;
      }
      uint32_t tok0 = wg_id;
      if (pair_cnt > 0u) {
        if (wg_id < pair_cnt) {
          tok0 = wg_id << 1;
        } else if (wg_id >= a.cores) {
          tok0 = ((wg_id - a.cores) << 1) + 1u;
        } else {
          tok0 = pair_cnt + wg_id;
        }
      }
      const uint32_t seg_end =
          (tok0 < a.s_q) ? (((a.s_q - 1u - tok0) / a.num_wgs) + 1u) : 0u;
      const uint32_t k_max = (seg_end > kMaxSegs) ? kMaxSegs : seg_end;
      for (uint32_t k = 0; k < k_max; ++k) {
        SegDesc d{};
        d.tok = tok0 + k * a.num_wgs;
        d.len_idx = len_row_for(d.tok);
        d.t_begin = 0u;
        d.t_end = active_blocks_for(d.len_idx);
        d.slot = kUnsplitSlot;
        seg_tab[k] = d;
      }
      hdr->sr0_bit = sr0_bit;
      hdr->seg_end = seg_end;
    }
  }

  CUTLASS_DEVICE void load_seg_desc(const DSplitSlmTensors &slm,
                                    uint32_t seg_cur, SegDesc &cur) const {
    if (seg_cur < kMaxSegs) {
      cur = slm.seg_tab()[seg_cur];
    } else {
      cur.tok += IntraCore32 ? 2u : a.num_wgs;
      cur.len_idx = len_row_for(cur.tok);
      cur.t_begin = 0u;
      cur.t_end = active_blocks_for(cur.len_idx);
      cur.slot = kUnsplitSlot;
    }
  }

  [[intel::kernel_args_restrict]] CUTLASS_DEVICE void
  operator()(sycl::nd_item<1> item) const {
    const uint32_t wg_id = uint32_t(item.get_group(0));
    const auto sg = item.get_sub_group();
    const uint32_t raw_sg = uint32_t(sg.get_group_linear_id());
    const uint32_t lane = uint32_t(sg.get_local_linear_id());
    const uint32_t half_id = IntraCore32 ? (raw_sg >> 4) : 0u;
    uint32_t sg_id = IntraCore32 ? (raw_sg & 15u) : raw_sg;
    const bool is_hi = IntraCore32 && (half_id != 0u);

    auto slm_ptr = syclex::get_work_group_scratch_memory();
    uint8_t *slm_base = reinterpret_cast<uint8_t *>(slm_ptr);
    const DSplitSlmTensors slm(slm_base, half_id);

    if (sg_id == 0u) {
      if (lane == 0u) {
        plan_segments_prologue(slm, wg_id, half_id);
      }
    }
    sycl::group_barrier(item.get_group());

    const PrologueHdr hdr = *slm.prologue_hdr();
    const uint32_t seg_end = hdr.seg_end;
    if (seg_end == 0u)
      return;

    const uint32_t orig_sg = sg_id;
    if constexpr (IntraCore32) {
      if (is_hi && sg_id >= 8u) {
        sg_id ^= 4u;
      }
    } else {
      if (hdr.sr0_bit != 0u && sg_id >= 8u) {
        sg_id ^= 4u;
      }
    }

    const auto gQ_all = make_gmem_qo_tensor(a.q, a.s_q);
    const auto gO_all = make_gmem_qo_tensor(a.out, a.s_q);
    const uint32_t main_blocks = (a.topk + kTile - 1u) >> 5;
    const float sm_s = pin_grf<true>(a.sm_scale_log2);
    const float tau_over_sm =
        pin_grf<true>(smx_tau_for_tiles(a.total_blocks) / a.sm_scale_log2);
    const float neg_sm = pin_grf<true>(-a.sm_scale_log2);
    const float neg_big = pin_grf<true>(kLowS);

    // -------------------------------------------------------------------------
    // Role 0: 8 PV SGs (sg 0..7, 1/EU — 16 KiB FP8 V + 16 bdpas + 64 DPAS)
    // -------------------------------------------------------------------------
    if (sg_id < 8u) {
      const uint32_t pv_id = sg_id;
      const auto pv_bar = Pipe::PvTokens::make(is_hi);
      const auto pv_addrs = Bf16PvCollective::PvAddrs::make(slm, pv_id, lane);
      const auto bar_n_c = Pipe::BarNReadyC::make_token(is_hi);
      const auto bar_sd_p = Pipe::BarSegDoneP::make_token(is_hi);

      MmaVDeq::AVector sel_v[4];
      detail::init_vdeq_selectors(lane, sel_v);
      MmaVDeq4::AVector sel_v4[8];
      PingPong<uint32_t> vaddr4{};
      if constexpr (ExtraMxfp4) {
        detail::init_vdeq_mxfp4_selectors(lane, sel_v4);
        auto sKV = slm.kv_fp8();
        vaddr4 = {smem_addr(sKV(0, int(pv_id), 0, cute::_)) + (lane << 5),
                  smem_addr(sKV(1, int(pv_id), 0, cute::_)) + (lane << 5)};
      }

      MmaPV::DVector o_acc[8][4];
      u32x2 n2_split[4];
      SegDesc sd{};
      bool has_split = false;
      uint32_t split_tok = 0u;

      const uint32_t pv_qp_x0 = (pv_id & 3u) << 6;
      const uint32_t pv_qp_y0 = (pv_id >> 2) << 5;

      for (uint32_t seg = 0u; seg < seg_end; ++seg) {
        load_seg_desc(slm, seg, sd);
        const uint32_t tok = sd.tok;
        const uint32_t n_tiles = sd.t_end - sd.t_begin;
        const bool is_split = IntraCore32 && (sd.slot != kUnsplitSlot);
        const uint32_t pv_sig_end = (n_tiles >= 2u) ? (n_tiles - 2u) : 0u;

        uint32_t next_q_tok = 0u;
        const bool do_pv_qpref =
            (!is_split) && (seg + 1u < seg_end) && (n_tiles >= 5u);
        if (do_pv_qpref) {
          SegDesc nsd = sd;
          load_seg_desc(slm, seg + 1u, nsd);
          next_q_tok = nsd.tok;
        }
        const uint32_t pv_qp_lo =
            do_pv_qpref ? ((n_tiles >= 7u) ? (n_tiles - 7u) : (n_tiles - 5u))
                        : 0xFFFFFFFFu;
        const uint32_t pv_qp_hi = do_pv_qpref ? (pv_qp_lo + 4u) : 0u;

        Bf16PvCollective::clear_acc(o_acc);

        if constexpr (ExtraMxfp4) {
          const uint32_t main_end =
              (main_blocks < n_tiles) ? main_blocks : n_tiles;
#pragma nounroll
          for (uint32_t t_local = 0u; t_local < main_end; ++t_local) {
            if (__builtin_expect(t_local >= pv_qp_lo && t_local < pv_qp_hi,
                                 0)) {
              const uint32_t step = t_local - pv_qp_lo;
              prefetch_2d_q<cute::XeLoadCachePolicy::kCA_UC_UC>(
                  gQ_all(int64_t(next_q_tok), cute::_, cute::_),
                  pv_qp_x0 + (step << 4), pv_qp_y0);
            }
            const int slot = int(t_local & 1u);
            pv_bar.wait_kv(slot, is_hi);
            Bf16PvCollective::run_tile<IntraCore32>(slot, t_local, pv_sig_end,
                                                    is_hi, pv_bar, pv_addrs,
                                                    slm, sel_v, o_acc);
          }
#pragma nounroll
          for (uint32_t t_local = main_end; t_local < n_tiles; ++t_local) {
            if (__builtin_expect(t_local >= pv_qp_lo && t_local < pv_qp_hi,
                                 0)) {
              const uint32_t step = t_local - pv_qp_lo;
              prefetch_2d_q<cute::XeLoadCachePolicy::kCA_UC_UC>(
                  gQ_all(int64_t(next_q_tok), cute::_, cute::_),
                  pv_qp_x0 + (step << 4), pv_qp_y0);
            }
            const int slot = int(t_local & 1u);
            pv_bar.wait_kv(slot, is_hi);
            Bf16PvCollective::run_tile_body<IntraCore32>(
                slot, t_local, pv_sig_end, pv_bar, slm, o_acc,
                [&](MmaPV::AVector(&vt0)[8], MmaPV::AVector(&vt1)[8],
                    uint32_t &fflag_reg, MmaPV::BVector(&p_lo)[4],
                    MmaPV::BVector(&p_hi)[4]) {
                  DSplitFp8KvPolicy::load_v_and_p_mxfp4(
                      slot, t_local, pv_sig_end, is_hi, pv_bar, pv_addrs,
                      vaddr4(slot), sel_v4, vt0, vt1, fflag_reg, p_lo, p_hi);
                });
          }
        } else {
#pragma nounroll
          for (uint32_t t_local = 0u; t_local < n_tiles; ++t_local) {
            if (__builtin_expect(t_local >= pv_qp_lo && t_local < pv_qp_hi,
                                 0)) {
              const uint32_t step = t_local - pv_qp_lo;
              prefetch_2d_q<cute::XeLoadCachePolicy::kCA_UC_UC>(
                  gQ_all(int64_t(next_q_tok), cute::_, cute::_),
                  pv_qp_x0 + (step << 4), pv_qp_y0);
            }
            const int slot = int(t_local & 1u);
            pv_bar.wait_kv(slot, is_hi);
            Bf16PvCollective::run_tile<IntraCore32>(slot, t_local, pv_sig_end,
                                                    is_hi, pv_bar, pv_addrs,
                                                    slm, sel_v, o_acc);
          }
        }

        if constexpr (IntraCore32) {
          bar_n_c.arrive_and_wait_dynamic();
        } else {
          bar_n_c.arrive();
          Pipe::BarNReadyC::wait(is_hi);
        }

        if (is_split) {
          has_split = true;
          split_tok = tok;
          f32x4 n_all{};
          XE_SLM_LOAD_BLOCK<256>::copy(slm.nsplit()(0, cute::_), n_all);
          CUTE_UNROLL
          for (int hb = 0; hb < 4; ++hb) {
            n2_split[hb] = dup_f32_grf2(n_all[hb]);
          }
          Bf16PvCollective::stage_f32_hb_pair(slm, pv_id, lane, 0u, n2_split,
                                              o_acc);
          fence_slm();
        } else {
          f32x4 n_all{};
          XE_SLM_LOAD_BLOCK<256>::copy(slm.n_inv_den()(0, cute::_), n_all);
          u32x2 n2_all[4];
          CUTE_UNROLL
          for (int hb = 0; hb < 4; ++hb) {
            n2_all[hb] = dup_f32_grf2(n_all[hb]);
          }
          // Release LD+SMX before the O epilogue: EpiPriv is disjoint from all
          // mainloop SLM buffers, and drain_regs_4 drains n_all's load.
          if (seg + 1u < seg_end) {
            drain_regs_4(n2_all[0], n2_all[1], n2_all[2], n2_all[3]);
            bar_sd_p.arrive();
          }

          const auto gO_tok = gO_all(int64_t(tok), cute::_, cute::_);
          const int x_base = int(pv_id << 6);
          const XeStore2DO<true> o_st(gO_tok, x_base, 0);
          auto sEpi = slm.epi_priv();
          const uint32_t epi_base = smem_addr(sEpi(int(pv_id), cute::_));
          const uint32_t epi_sad_bf16 = epi_base + (lane << 6);

          // 2-stage overlapped O epilogue: pack hb+1 while hb SLM loads run.
          u32x8 pk0{}, pk1{}, pk2{}, pk3{};
          XE_SCALE_PACK_2xF32x8_TO_BF16_VNNI::copy(o_acc[0][0], o_acc[1][0],
                                                   n2_all[0], pk0);
          XE_SCALE_PACK_2xF32x8_TO_BF16_VNNI::copy(o_acc[2][0], o_acc[3][0],
                                                   n2_all[0], pk1);
          XE_SCALE_PACK_2xF32x8_TO_BF16_VNNI::copy(o_acc[4][0], o_acc[5][0],
                                                   n2_all[0], pk2);
          XE_SCALE_PACK_2xF32x8_TO_BF16_VNNI::copy(o_acc[6][0], o_acc[7][0],
                                                   n2_all[0], pk3);
          cute::for_each(cute::make_int_sequence<4>{}, [&](auto hb_c) {
            constexpr int hb = decltype(hb_c)::value;
            XE_SLM_STORE_SCATTERED<32, 0>::copy(pk0, epi_sad_bf16);
            XE_SLM_STORE_SCATTERED<32, 32>::copy(pk1, epi_sad_bf16);
            XE_SLM_STORE_SCATTERED<32, 0>::copy(pk2, epi_sad_bf16 + 1024u);
            XE_SLM_STORE_SCATTERED<32, 32>::copy(pk3, epi_sad_bf16 + 1024u);
            fence_slm();
            u32x8 r0{}, r1{}, r2{}, r3{};
            XE_SLM_LOAD_BLOCK<512, 0>::copy(epi_base, r0);
            XE_SLM_LOAD_BLOCK<512, 512>::copy(epi_base, r1);
            XE_SLM_LOAD_BLOCK<512, 1024>::copy(epi_base, r2);
            XE_SLM_LOAD_BLOCK<512, 1536>::copy(epi_base, r3);
            if constexpr (hb + 1 < 4) {
              XE_SCALE_PACK_2xF32x8_TO_BF16_VNNI::copy(
                  o_acc[0][hb + 1], o_acc[1][hb + 1], n2_all[hb + 1], pk0);
              XE_SCALE_PACK_2xF32x8_TO_BF16_VNNI::copy(
                  o_acc[2][hb + 1], o_acc[3][hb + 1], n2_all[hb + 1], pk1);
              XE_SCALE_PACK_2xF32x8_TO_BF16_VNNI::copy(
                  o_acc[4][hb + 1], o_acc[5][hb + 1], n2_all[hb + 1], pk2);
              XE_SCALE_PACK_2xF32x8_TO_BF16_VNNI::copy(
                  o_acc[6][hb + 1], o_acc[7][hb + 1], n2_all[hb + 1], pk3);
            }
            o_st.template store_16x32<0, hb << 4>(r0, r1);
            o_st.template store_16x32<32, hb << 4>(r2, r3);
          });
        }
      }

      if constexpr (IntraCore32) {
        if (has_split) {
          const auto slm0 = DSplitSlmTensors(slm_base, 0u);
          const auto slm1 = DSplitSlmTensors(slm_base, 1u);
          const uint32_t full_sg = (half_id << 4) | orig_sg;
          const float *split_sink =
              (a.attn_sink != nullptr)
                  ? (a.attn_sink +
                     int64_t(split_tok & a.hg_mask()) * int64_t(kHeads))
                  : nullptr;
          run_intracore32_pass<true>(item, slm0, slm1, full_sg, split_tok,
                                     a.s_q, 0u, a.out, a.lse, a.max_logits,
                                     split_sink);
          Bf16PvCollective::stage_f32_hb_pair(slm, pv_id, lane, 1u, n2_split,
                                              o_acc);
          fence_slm();
          run_intracore32_pass<true>(item, slm0, slm1, full_sg, split_tok,
                                     a.s_q, 1u, a.out, a.lse, a.max_logits,
                                     split_sink);
        }
      }
      return;
    }

    // -------------------------------------------------------------------------
    // Role 1: 4 LD+SMX SGs (sg 8..11 -> sr0-rotated, ZERO bdpas!)
    // -------------------------------------------------------------------------
    SegDesc last_sd{};
    bool has_split = false;
    uint32_t split_tok = 0u;
    if (sg_id < 12u) {
      const uint32_t smx_id = sg_id - 8u;
      const auto ld_bar = Pipe::LdSmxTokens::make(is_hi);
      const auto ld_addrs = LdSmxRole::LdSmxAddrs::make(slm, smx_id, lane);
      const auto bar_n_p = Pipe::BarNReadyP::make_token(is_hi);
      const auto bar_sd_c = Pipe::BarSegDoneC::make_token(is_hi);
      const LdSmxRole ld_smx{
          {a.kv, a.extra_kv, a.s_kv, a.extra_s_kv, a.stride_kv_block,
           a.stride_extra_kv_block, a.page_shift(), a.page_mask(),
           a.extra_page_shift(), a.extra_page_mask(), a.row_bytes()}};

      for (uint32_t seg = 0u; seg < seg_end; ++seg) {
        load_seg_desc(slm, seg, last_sd);
        const uint32_t tok = last_sd.tok;
        const uint32_t len_idx = last_sd.len_idx;
        const uint32_t t0 = last_sd.t_begin;
        const uint32_t n_tiles = last_sd.t_end - last_sd.t_begin;
        const bool is_split = IntraCore32 && (last_sd.slot != kUnsplitSlot);
        if (is_split) {
          has_split = true;
          split_tok = tok;
        }

        uint32_t main_len = a.topk;
        if (a.topk_length != nullptr) {
          const int32_t l = a.topk_length[len_idx];
          main_len =
              (l <= 0) ? 0u : (uint32_t(l) < a.topk ? uint32_t(l) : a.topk);
        }
        uint32_t ex_len = a.extra_topk;
        if (a.extra_topk_length != nullptr) {
          const int32_t l = a.extra_topk_length[len_idx];
          ex_len = (l <= 0) ? 0u
                            : (uint32_t(l) < a.extra_topk ? uint32_t(l)
                                                          : a.extra_topk);
        }
        const uint32_t idx_tok = tok >> a.hg_shift();
        const int32_t *idx_main_row =
            a.indices + int64_t(idx_tok) * a.stride_indices_s_q;
        const int32_t *idx_ex_row =
            a.extra_indices + int64_t(idx_tok) * a.stride_extra_indices_s_q;

        float m_ref = neg_big;
        float m_true = neg_big;
        float l_sum = 0.0f;

        // Pre-launch tile-0 KV gather into registers before waiting on
        // BarSegDoneC, hiding global memory latency behind the previous
        // segment.
        if (__builtin_expect(n_tiles > 0u, 1)) {
          KvTileFragment kv_buf;
          u32x4 mxfp4_raw[8];
          bool buf_is_mxfp4 = false;
          const bool has_extra = ExtraMxfp4 || (ex_len > 0u);
          typename LdSmxRole::IdxCursor idx_cursor{};
          idx_cursor.init(t0, main_blocks, main_len, ex_len, idx_main_row,
                          idx_ex_row, smx_id, has_extra);
          const uint32_t idx0 = idx_cursor.next(smx_id, lane, has_extra);
          uint32_t idx_cur = 0xFFFFFFFFu;
          if (__builtin_expect(n_tiles > 1u, 1)) {
            idx_cur = idx_cursor.next(smx_id, lane, has_extra);
          }
          ld_smx.gather_tile_auto(t0, main_blocks, idx0, lane, kv_buf,
                                  mxfp4_raw, buf_is_mxfp4);
          if (seg > 0u) {
            if constexpr (IntraCore32) {
              bar_sd_c.arrive_and_wait_dynamic();
            } else {
              bar_sd_c.arrive();
              Pipe::BarSegDoneC::wait(is_hi);
            }
          }
          ld_smx.run_segment(ld_addrs, smx_id, lane, is_hi, t0, n_tiles,
                             main_blocks, ex_len, sm_s, tau_over_sm, neg_sm,
                             neg_big, ld_bar, kv_buf, mxfp4_raw, buf_is_mxfp4,
                             idx_cursor, idx_cur, m_ref, m_true, l_sum);
        } else if (seg > 0u) {
          if constexpr (IntraCore32) {
            bar_sd_c.arrive_and_wait_dynamic();
          } else {
            bar_sd_c.arrive();
            Pipe::BarSegDoneC::wait(is_hi);
          }
        }

        if (is_split) {
          const float m_ref_l2 = (l_sum > 0.0f) ? (m_ref * sm_s) : neg_big;
          const float m_max_nat =
              (l_sum > 0.0f) ? (m_true * sm_s * LOG_E_2) : neg_big;
          XE_SLM_STORE_BLOCK<64>::copy(l_sum, slm.psum()(int(smx_id), cute::_));
          XE_SLM_STORE_BLOCK<64>::copy(m_ref_l2,
                                       slm.pmref()(int(smx_id), cute::_));
          XE_SLM_STORE_BLOCK<64>::copy(m_max_nat,
                                       slm.pmax()(int(smx_id), cute::_));
          const float n_split =
              (l_sum > 0.0f) ? sycl::native::recip(l_sum) : 0.0f;
          XE_SLM_STORE_BLOCK<64>::copy(n_split,
                                       slm.nsplit()(int(smx_id), cute::_));
          bar_n_p.fence_slm_and_arrive();
        } else {
          const float m_ref_log2 = m_ref * sm_s;
          const float m_true_log2 = m_true * sm_s;
          float inv_den = 0.0f;
          if (a.attn_sink != nullptr) {
            const float *tok_sink =
                a.attn_sink + int64_t(tok & a.hg_mask()) * int64_t(kHeads);
            const auto gSink = make_gmem_sink_tensor(tok_sink);
            float snk = 0.0f;
            XE_GMEM_LOAD_BLOCK<64>::copy(gSink(int(smx_id), cute::_), snk);
            inv_den = compute_merge_inv_den<true>(m_ref_log2, l_sum, snk);
          } else {
            inv_den = compute_merge_inv_den<false>(m_ref_log2, l_sum, 0.0f);
          }
          XE_SLM_STORE_BLOCK<64>::copy(inv_den,
                                       slm.n_inv_den()(int(smx_id), cute::_));
          bar_n_p.fence_slm_and_arrive();

          if (a.max_logits != nullptr) {
            const auto gMax =
                make_gmem_head_meta_tensor(a.max_logits, tok + 1u);
            const float m_out =
                (l_sum > 0.0f) ? (m_true_log2 * LOG_E_2) : neg_big;
            XE_GMEM_STORE_BLOCK<64, true>::copy(
                m_out, gMax(int64_t(tok), int(smx_id), cute::_));
          }
          if (a.lse != nullptr) {
            const auto gLse = make_gmem_head_meta_tensor(a.lse, tok + 1u);
            const float pos_inf = std::numeric_limits<float>::infinity();
            const float lse_out =
                (l_sum > 0.0f)
                    ? ((m_ref_log2 + sycl::native::log2(l_sum)) * LOG_E_2)
                    : pos_inf;
            XE_GMEM_STORE_BLOCK<64, true>::copy(
                lse_out, gLse(int64_t(tok), int(smx_id), cute::_));
          }
        }
      }
    } else {
      // -----------------------------------------------------------------------
      // Role 2: 4 D-split QK SGs (sg 12..15 -> sr0-rotated, 4 KiB FP8 K/SG)
      // -----------------------------------------------------------------------
      const uint32_t d_id = sg_id - 12u;
      const auto qk_bar = Pipe::QkTokens::make(is_hi);
      const auto qa = QkRole::QkAddrs::make(slm, d_id);
      if constexpr (ExtraMxfp4) {
        for (uint32_t seg = 0u; seg < seg_end; ++seg) {
          load_seg_desc(slm, seg, last_sd);
          const uint32_t tok = last_sd.tok;
          const uint32_t n_tiles = last_sd.t_end - last_sd.t_begin;
          const auto gQ_tok = gQ_all(int64_t(tok), cute::_, cute::_);
          QkRole::run_segment_mxfp4(gQ_tok, d_id, lane, n_tiles, main_blocks,
                                    is_hi, qk_bar, qa);
        }
      } else {
        const auto kv_sel = make_fp8_selectors(lane);
        const uint32_t one_ub = pin_grf<true>(kv_sel.unit_scale);
        u32x8 sel_lo = kv_sel.lo;
        u32x8 sel_hi = kv_sel.hi;
        keep_in_grf(sel_lo);
        keep_in_grf(sel_hi);

        for (uint32_t seg = 0u; seg < seg_end; ++seg) {
          load_seg_desc(slm, seg, last_sd);
          const uint32_t tok = last_sd.tok;
          const uint32_t n_tiles = last_sd.t_end - last_sd.t_begin;
          const bool is_split = IntraCore32 && (last_sd.slot != kUnsplitSlot);
          if (is_split) {
            has_split = true;
            split_tok = tok;
          }
          const auto gQ_tok = gQ_all(int64_t(tok), cute::_, cute::_);

          QkRole::run_segment(gQ_tok, d_id, n_tiles, is_hi, qk_bar, qa, sel_lo,
                              sel_hi, one_ub);
        }
      }
    }

    if constexpr (IntraCore32) {
      if (has_split) {
        const auto slm0 = DSplitSlmTensors(slm_base, 0u);
        const auto slm1 = DSplitSlmTensors(slm_base, 1u);
        const uint32_t full_sg = (half_id << 4) | orig_sg;
        const float *split_sink =
            (a.attn_sink != nullptr)
                ? (a.attn_sink +
                   int64_t(split_tok & a.hg_mask()) * int64_t(kHeads))
                : nullptr;
        run_intracore32_pass<true>(item, slm0, slm1, full_sg, split_tok, a.s_q,
                                   0u, a.out, a.lse, a.max_logits, split_sink);
        run_intracore32_pass<true>(item, slm0, slm1, full_sg, split_tok, a.s_q,
                                   1u, a.out, a.lse, a.max_logits, split_sink);
      }
    }
  }
};

} // namespace bf16_dsplit
} // namespace FLASH_NAMESPACE
