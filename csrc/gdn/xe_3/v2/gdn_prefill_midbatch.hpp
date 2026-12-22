/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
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
 * contributors may be used to endorse or promote products derived from this
 * software without specific prior written permission.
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
#pragma once

/*! \file
 *  \brief Hybrid 24-consumer / 8-producer mid-batch GDN prefill kernel for
 * Xe3P.
 *
 *  Phase A overlaps 24 consumers (chunk c) with 8 producers (K^T/Q^T/Gram/gates
 *  for chunk c+1). Phase B uses all 32 sub-groups cooperatively for the 64x64
 *  WY inversion and K_VNNI load. Uses symmetric work-group SLM barriers only.
 */

#include <cstdint>
#include <type_traits>

#include <sycl/sycl.hpp>

#include "gdn/xe_3/v2/gdn_prefill_common.hpp"
#include "register_policy.h"
#include "sycl_launch.h"

namespace deepklox::gdn::prefill_mb {

using namespace deepklox::gdn::prefill_common;

struct MidBatchLayout : GdnSlotLayout {
  // Ping-pong K^T / Q^T / K_VNNI (2 x 48 KiB = 96 KiB)
  static constexpr size_t kBufKT = 0;        // 16,384 B
  static constexpr size_t kBufQT = 16384;    // 16,384 B
  static constexpr size_t kBufKV = 32768;    // 16,384 B
  static constexpr size_t kBufBytes = 49152; // 48.0 KiB

  // Global SLM layout (<= 192 KiB)
  static constexpr size_t kSlmBuf0 = 0;                        // 49,152 B
  static constexpr size_t kSlmBuf1 = kBufBytes;                // 49,152 B
  static constexpr size_t kSlmSlots = 2 * kBufBytes;           // 98,304 B
  static constexpr size_t kSlmKK = kSlmSlots + 3 * kSlotBytes; // 131,520 B
  static constexpr size_t kSlmKQ = kSlmKK + 10240;             // 141,760 B
  static constexpr size_t kSlmInv = kSlmKQ + 10240;            // 152,000 B
  static constexpr size_t kSlmRK = kSlmInv + 30720;            // 182,720 B
  static constexpr size_t kSlmRQ = kSlmRK + 256;               // 182,976 B
  static constexpr size_t kSlmGCum = kSlmRQ + 256;             // 183,232 B
  static constexpr size_t kSlmBeta = kSlmGCum + 768;           // 184,000 B
  static constexpr size_t kSlmExpG = kSlmBeta + 768;           // 184,768 B
  static constexpr size_t kSlmExpNG = kSlmExpG + 768;          // 185,536 B
  static constexpr size_t kSlmSpan = kSlmExpNG + 768;          // 186,304 B
  static constexpr size_t kSlmTotal = kSlmSpan + 64; // 186,368 B <= 192 KiB
};

static_assert(MidBatchLayout::kSlmTotal <= 192 * 1024,
              "MidBatch SLM must fit in 192 KiB bucket");

struct MidBatchParams : GdnPrefillParamsBase {
  int grid_wgs;
};

template <typename StateT, int G = 3, int VSplits = 2>
struct GdnPrefillMidBatchKernel {
  static_assert(G == 3, "GdnPrefillMidBatchKernel requires G == 3");
  static_assert(VSplits == 1 || VSplits == 2, "VSplits must be 1 or 2");
  static constexpr int kDV_wg = kHeadDim / VSplits; // 64 (VS=2) or 128 (VS=1)
  static constexpr int kM =
      (VSplits == 1) ? 2 : 1;                    // 8-row strips per Consumer SG
  static constexpr int kConsPerHead = 8;         // 8 Consumers per V-head
  static constexpr int kCons = G * kConsPerHead; // 24 Consumers (sg 0..23)
  static constexpr int kProds = 8;               // 8 Producers  (sg 24..31)
  static constexpr int kTotalSGs = kCons + kProds;    // 32 SGs
  static constexpr int kWGSize = kTotalSGs * kSGSize; // 512 WI
  static constexpr bool kStateBf16 = std::is_same_v<StateT, Bf16>;

  MidBatchParams p;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    namespace syclex = sycl::ext::oneapi::experimental;
    return syclex::properties{syclex::sub_group_size<kSGSize>,
                              syclex::work_group_size<kWGSize>,
                              DEEPKLOX_GRF_PROP(512)};
  }

  void operator()(sycl::nd_item<1> item) const {
#ifdef __SYCL_DEVICE_ONLY__
    using namespace cute;
    auto sg = item.get_sub_group();
    const int wg_id = static_cast<int>(item.get_group(0));
    const int sg_id = static_cast<int>(sg.get_group_linear_id());
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const bool is_prod = (sg_id >= kCons);
    const int p_id = sg_id - kCons;       // 0..7 for Producers
    const int c_h = sg_id / kConsPerHead; // 0..2 for Consumers
    const int c_s = sg_id % kConsPerHead; // 0..7 for Consumers

    auto slm_mem = sycl::ext::oneapi::group_local_memory_for_overwrite<
        uint8_t[MidBatchLayout::kSlmTotal]>(item.get_group());
    auto *slm_base = reinterpret_cast<uint8_t *>(slm_mem.get());
    auto *slm_slots = slm_base + MidBatchLayout::kSlmSlots;
    auto *slm_kk = reinterpret_cast<float *>(slm_base + MidBatchLayout::kSlmKK);
    auto *slm_kq = reinterpret_cast<float *>(slm_base + MidBatchLayout::kSlmKQ);
    auto *slm_inv =
        reinterpret_cast<float *>(slm_base + MidBatchLayout::kSlmInv);
    auto *slm_rk = reinterpret_cast<float *>(slm_base + MidBatchLayout::kSlmRK);
    auto *slm_rq = reinterpret_cast<float *>(slm_base + MidBatchLayout::kSlmRQ);
    auto *slm_gcum =
        reinterpret_cast<float *>(slm_base + MidBatchLayout::kSlmGCum);
    auto *slm_beta =
        reinterpret_cast<float *>(slm_base + MidBatchLayout::kSlmBeta);
    auto *slm_expg =
        reinterpret_cast<float *>(slm_base + MidBatchLayout::kSlmExpG);
    auto *slm_expng =
        reinterpret_cast<float *>(slm_base + MidBatchLayout::kSlmExpNG);
    auto *slm_span =
        reinterpret_cast<float *>(slm_base + MidBatchLayout::kSlmSpan);

    const int qk_pitch_b = p.num_k_heads * kHeadDim * int(sizeof(Bf16));
    const int v_pitch_b = p.num_v_heads * kHeadDim * int(sizeof(Bf16));
    const int total_units = p.batch_size * p.num_k_heads * VSplits;
    const int64_t head_state_size = static_cast<int64_t>(kHeadDim) * kHeadDim;

    // 8P Producer Phase A: K_row loaded once per SG, no inner producer barrier.
    auto run_8p_phase_a = [&](int hk, int c_bos, int c_len, uint8_t *prod_buf) {
      const Bf16 *k_chunk =
          p.k + (static_cast<int64_t>(c_bos) * p.num_k_heads + hk) * kHeadDim;
      const Bf16 *q_chunk =
          p.q + (static_cast<int64_t>(c_bos) * p.num_k_heads + hk) * kHeadDim;

      {
        const int px = (p_id & 3) * 64;
        const int py = (p_id >> 2) * 32;
        prefetch_2d_bytes<32, 64>(k_chunk, kHeadDim * int(sizeof(Bf16)), c_len,
                                  qk_pitch_b, px, py);
        prefetch_2d_bytes<32, 64>(q_chunk, kHeadDim * int(sizeof(Bf16)), c_len,
                                  qk_pitch_b, px, py);
      }

      // 0) Pre-issue g/beta global loads on p_id 4, 5, 7 BEFORE K_row/Gram DPAS
      // (100% latency hidden!)
      float rg0 = 0.0f, rg1 = 0.0f, rg2 = 0.0f, rg3 = 0.0f;
      float rb0 = 0.0f, rb1 = 0.0f, rb2 = 0.0f, rb3 = 0.0f;
      if (p_id == 4 || p_id == 5 || p_id == 7) {
        const int h = (p_id == 7) ? 2 : (p_id - 4);
        const int hv = hk * G + h;
        const int t0 = lane * 4 + 0, t1 = lane * 4 + 1, t2 = lane * 4 + 2,
                  t3 = lane * 4 + 3;
        const int c0 = (t0 < c_len) ? t0 : 0;
        const int c1 = (t1 < c_len) ? t1 : 0;
        const int c2 = (t2 < c_len) ? t2 : 0;
        const int c3 = (t3 < c_len) ? t3 : 0;
        const int64_t idx0 =
            static_cast<int64_t>(c_bos + c0) * p.num_v_heads + hv;
        const int64_t idx1 =
            static_cast<int64_t>(c_bos + c1) * p.num_v_heads + hv;
        const int64_t idx2 =
            static_cast<int64_t>(c_bos + c2) * p.num_v_heads + hv;
        const int64_t idx3 =
            static_cast<int64_t>(c_bos + c3) * p.num_v_heads + hv;
        rg0 = p.g[idx0];
        rg1 = p.g[idx1];
        rg2 = p.g[idx2];
        rg3 = p.g[idx3];
        rb0 = p.beta[idx0];
        rb1 = p.beta[idx1];
        rb2 = p.beta[idx2];
        rb3 = p.beta[idx3];
      }

      const int kb_a =
          (p_id < 4) ? 0 : ((p_id < 6) ? 1 : ((p_id == 6) ? 2 : 3));
      DpasA a0[8], a1[8];
      {
        int *pl_a = cute::intel::block_2d_payload(
            k_chunk, kHeadDim * int(sizeof(Bf16)), c_len, qk_pitch_b, 8, 16, 2,
            0, kb_a * 16);
        DpasA4 A_all[4];
        XE_LOAD_2D_OFF<32, 16, 16, 8>::copy<0, 0>(pl_a, A_all[0]);
        XE_LOAD_2D_OFF<32, 16, 16, 8>::copy<16, 0>(pl_a, A_all[1]);
        XE_LOAD_2D_OFF<32, 16, 16, 8>::copy<32, 0>(pl_a, A_all[2]);
        XE_LOAD_2D_OFF<32, 16, 16, 8>::copy<48, 0>(pl_a, A_all[3]);
        CUTE_UNROLL
        for (int g = 0; g < 4; ++g) {
          CUTE_UNROLL
          for (int i = 0; i < 8; ++i) {
            a0[2 * g + 0][i] = A_all[g][i];
            a1[2 * g + 0][i] = A_all[g][8 + i];
            a0[2 * g + 1][i] = A_all[g][16 + i];
            a1[2 * g + 1][i] = A_all[g][24 + i];
          }
        }
      }

      auto run_gram_blk = [&](bool is_q, int kb, int nb_col, bool dump_slm,
                              bool write_rk, bool write_rq) {
        const Bf16 *src_base = is_q ? q_chunk : k_chunk;
        Vec16U32 B_tiles[4];
        int *pl_b = cute::intel::block_2d_payload(
            src_base, kHeadDim * int(sizeof(Bf16)), c_len, qk_pitch_b, 16, 16,
            1, 0, nb_col * 16);
        XE_LOAD_2D_TRANSPOSE_OFF<32, 16, 16>::copy<0, 0>(pl_b, B_tiles[0]);
        XE_LOAD_2D_TRANSPOSE_OFF<32, 16, 16>::copy<16, 0>(pl_b, B_tiles[1]);
        XE_LOAD_2D_TRANSPOSE_OFF<32, 16, 16>::copy<32, 0>(pl_b, B_tiles[2]);
        XE_LOAD_2D_TRANSPOSE_OFF<32, 16, 16>::copy<48, 0>(pl_b, B_tiles[3]);

        if (dump_slm) {
          uint8_t *dst_buf =
              prod_buf +
              (is_q ? MidBatchLayout::kBufQT : MidBatchLayout::kBufKT) +
              static_cast<size_t>(nb_col) * 4096;
          const uint32_t db_grf = pin_slm_base(dst_buf);
          auto dump_g = [&](auto g_c) {
            constexpr int g = g_c;
            Vec8U32 lo, hi;
            CUTE_UNROLL
            for (int i = 0; i < 8; ++i) {
              lo[i] = B_tiles[g][i];
              hi[i] = B_tiles[g][8 + i];
            }
            XE_SLM_BLOCK_STORE<512>::copy<g * 1024 + 0>(db_grf, lo);
            XE_SLM_BLOCK_STORE<512>::copy<g * 1024 + 512>(db_grf, hi);
          };
          dump_g(std::integral_constant<int, 0>{});
          dump_g(std::integral_constant<int, 1>{});
          dump_g(std::integral_constant<int, 2>{});
          dump_g(std::integral_constant<int, 3>{});
        }

        Vec8F32 c0, c1;
        DpasAtom::fma<0>(c0, a0[0], B_tiles[0]);
        DpasAtom::fma<sizeof(DpasAtom::BVector)>(c0, a0[1], B_tiles[0], c0);
        DpasAtom::fma<0>(c0, a0[2], B_tiles[1], c0);
        DpasAtom::fma<sizeof(DpasAtom::BVector)>(c0, a0[3], B_tiles[1], c0);
        DpasAtom::fma<0>(c0, a0[4], B_tiles[2], c0);
        DpasAtom::fma<sizeof(DpasAtom::BVector)>(c0, a0[5], B_tiles[2], c0);
        DpasAtom::fma<0>(c0, a0[6], B_tiles[3], c0);
        DpasAtom::fma<sizeof(DpasAtom::BVector)>(c0, a0[7], B_tiles[3], c0);

        DpasAtom::fma<0>(c1, a1[0], B_tiles[0]);
        DpasAtom::fma<sizeof(DpasAtom::BVector)>(c1, a1[1], B_tiles[0], c1);
        DpasAtom::fma<0>(c1, a1[2], B_tiles[1], c1);
        DpasAtom::fma<sizeof(DpasAtom::BVector)>(c1, a1[3], B_tiles[1], c1);
        DpasAtom::fma<0>(c1, a1[4], B_tiles[2], c1);
        DpasAtom::fma<sizeof(DpasAtom::BVector)>(c1, a1[5], B_tiles[2], c1);
        DpasAtom::fma<0>(c1, a1[6], B_tiles[3], c1);
        DpasAtom::fma<sizeof(DpasAtom::BVector)>(c1, a1[7], B_tiles[3], c1);

        const int u = upper_idx(kb, nb_col);
        const uint32_t d_grf = pin_slm_base((is_q ? slm_kq : slm_kk) + u * 256);
        XE_SLM_BLOCK_STORE<512>::copy<0>(d_grf, c0);
        XE_SLM_BLOCK_STORE<512>::copy<512>(d_grf, c1);

        if (write_rk) {
          float sum_sq = 0.0f;
          CUTE_UNROLL
          for (int r = 0; r < 8; ++r) {
            if (lane == r)
              sum_sq = c0[r];
            if (lane == 8 + r)
              sum_sq = c1[r];
          }
          const int tok = nb_col * 16 + lane;
          const float rk_v =
              p.use_qk_l2norm ? gate_math::inv_l2norm(sum_sq) : 1.0f;
          slm_rk[tok] = (tok < c_len) ? rk_v : 0.0f;
        }
        if (write_rq) {
          float rq_v = p.scale;
          if (p.use_qk_l2norm) {
            const float s0 = sum_sq_bf16x2_16grf(B_tiles[0]);
            const float s1 = sum_sq_bf16x2_16grf(B_tiles[1]);
            const float s2 = sum_sq_bf16x2_16grf(B_tiles[2]);
            const float s3 = sum_sq_bf16x2_16grf(B_tiles[3]);
            rq_v = gate_math::inv_l2norm((s0 + s1) + (s2 + s3)) * p.scale;
          }
          const int tok = nb_col * 16 + lane;
          slm_rq[tok] = (tok < c_len) ? rq_v : 0.0f;
        }
      };

      if (p_id < 4) {
        run_gram_blk(false, 0, p_id, true, p_id == 0, false);
        run_gram_blk(true, 0, p_id, true, false, true);
      } else if (p_id == 4) {
        run_gram_blk(false, 1, 1, false, true, false);
        run_gram_blk(true, 1, 1, false, false, false);
        run_gram_blk(false, 1, 2, false, false, false);
      } else if (p_id == 5) {
        run_gram_blk(true, 1, 2, false, false, false);
        run_gram_blk(false, 1, 3, false, false, false);
        run_gram_blk(true, 1, 3, false, false, false);
      } else if (p_id == 6) {
        run_gram_blk(false, 2, 2, false, true, false);
        run_gram_blk(true, 2, 2, false, false, false);
        run_gram_blk(false, 2, 3, false, false, false);
        run_gram_blk(true, 2, 3, false, false, false);
      } else {
        run_gram_blk(false, 3, 3, false, true, false);
        run_gram_blk(true, 3, 3, false, false, false);
      }

      // 3) Finish g/beta cumsum on p_id 4, 5, 7 (rg0..3 / rb0..3 already loaded
      // in step 0!)
      if (p_id == 4 || p_id == 5 || p_id == 7) {
        const int h = (p_id == 7) ? 2 : (p_id - 4);
        finalize_head_gates_slm(sg, lane, p, hk * G + h, h, c_len, rg0, rg1,
                                rg2, rg3, rb0, rb1, rb2, rb3, slm_gcum,
                                slm_beta, slm_expg, slm_expng, slm_span);
      }
    };

    // ---- 32-SG Cooperative Phase B: WY 64x64 inversion + M^T/B_T/f1/f2/f3 +
    // K_VNNI ----
    auto run_32sg_phase_b = [&](int hk, int c_bos, int c_len,
                                uint8_t *prod_buf) {
      const Bf16 *k_chunk =
          p.k + (static_cast<int64_t>(c_bos) * p.num_k_heads + hk) * kHeadDim;

      if (sg_id < 18) {
        const int h = sg_id / 6;
        const int oi = sg_id % 6;
        int kb, nb, u;
        offdiag_coords(oi, kb, nb, u);
        uint8_t *slm_slot =
            slm_slots + static_cast<size_t>(h) * MidBatchLayout::kSlotBytes;
        uint8_t *inv_hd = slm_base + MidBatchLayout::kSlmInv +
                          static_cast<size_t>(h) * (16 * 512);
        mask_wy_offdiag_block_slm(sg, lane, h, kb, nb, u, c_len, slm_kk,
                                  slm_gcum, slm_beta, slm_expng, slm_rk,
                                  slm_span, slm_slot,
                                  inv_hd + static_cast<size_t>(u) * 512);
      } else if (sg_id < 30) {
        const int d_idx = sg_id - 18;
        const int h = d_idx >> 2;
        const int kb = (d_idx & 3) ^ (h >> 1);
        const int u = (kb == 0) ? 0 : ((kb == 1) ? 2 : ((kb == 2) ? 5 : 9));
        uint8_t *slm_slot =
            slm_slots + static_cast<size_t>(h) * MidBatchLayout::kSlotBytes;
        uint8_t *inv_hd = slm_base + MidBatchLayout::kSlmInv +
                          static_cast<size_t>(h) * (16 * 512);
        mask_and_invert_wy_diag_block_slm(sg, lane, h, kb, u, c_len, slm_kk,
                                          slm_gcum, slm_rk, slm_span, slm_slot,
                                          inv_hd);
      } else {
        auto run_fin_f = [&](int h) {
          compute_slot_f123_slm<
              MidBatchLayout::kSlotF1, MidBatchLayout::kSlotF2,
              MidBatchLayout::kSlotF3, MidBatchLayout::kSlotMisc>(
              lane, c_len, slm_gcum + h * kChunkSize, slm_expg + h * kChunkSize,
              slm_rk, slm_rq,
              slm_slots + static_cast<size_t>(h) * MidBatchLayout::kSlotBytes);
        };
        if (sg_id == 30) {
          run_fin_f(0);
          run_fin_f(1);
        } else {
          run_fin_f(2);
        }
      }

      item.barrier(sycl::access::fence_space::local_space);

      // Step B2+B3 fused (sg 0..11) + K_VNNI load (sg 24..31).
      if (sg_id < 4 * G) {
        const int h = sg_id / 4;
        const int q_idx = sg_id % 4;
        const uint8_t *inv_hd = slm_base + MidBatchLayout::kSlmInv +
                                static_cast<size_t>(h) * (16 * 512);
        uint8_t *slm_slot =
            slm_slots + static_cast<size_t>(h) * MidBatchLayout::kSlotBytes;

        auto write_bt = [&](int row_blk, int u_out, Vec8F32 const &q0,
                            Vec8F32 const &q1) {
          float beta_row_v;
          XE_SLM_BLOCK_LOAD<64>::copy(slm_beta + h * kChunkSize + row_blk * 16,
                                      beta_row_v);
          Vec8F32 bt0, bt1;
          CUTE_UNROLL
          for (int r = 0; r < 8; ++r) {
            bt0[r] = q0[r] * sycl::group_broadcast(sg, beta_row_v, r);
            bt1[r] = q1[r] * sycl::group_broadcast(sg, beta_row_v, 8 + r);
          }
          store_vnni_slm(slm_slot, MidBatchLayout::kSlotBT, u_out, bt0, bt1);
        };
        compute_wy_offdiag_quadrant(q_idx, inv_hd, write_bt);
      } else if (sg_id >= kCons) {
        const int nb_kv = p_id;
        uint8_t *dst_kv = prod_buf + MidBatchLayout::kBufKV +
                          static_cast<size_t>(nb_kv) * 2048;
        int *pl_kv = cute::intel::block_2d_payload(
            k_chunk, kHeadDim * int(sizeof(Bf16)), c_len, qk_pitch_b, 16, 32, 1,
            nb_kv * 16, 0);
        Vec16U32 kv0, kv1;
        XE_LOAD_2D_VNNI_OFF<16, 32, 16>::copy<0, 0>(pl_kv, kv0);
        XE_LOAD_2D_VNNI_OFF<16, 32, 16>::copy<0, 32>(pl_kv, kv1);
        Vec8U32 lo0, hi0, lo1, hi1;
        CUTE_UNROLL
        for (int i = 0; i < 8; ++i) {
          lo0[i] = kv0[i];
          hi0[i] = kv0[8 + i];
          lo1[i] = kv1[i];
          hi1[i] = kv1[8 + i];
        }
        XE_SLM_BLOCK_STORE<512>::copy(dst_kv + 0, lo0);
        XE_SLM_BLOCK_STORE<512>::copy(dst_kv + 512, hi0);
        XE_SLM_BLOCK_STORE<512>::copy(dst_kv + 1024, lo1);
        XE_SLM_BLOCK_STORE<512>::copy(dst_kv + 1536, hi1);
      }
    };

    // ---- Persistent Work-Unit Loop across (seq, hk, v_split) ----
    for (int unit = wg_id; unit < total_units; unit += p.grid_wgs) {
      const int v_split = unit % VSplits;
      const int hk_seq = unit / VSplits;
      const int seq = hk_seq / p.num_k_heads;
      const int hk = hk_seq % p.num_k_heads;
      int bos, eos;
      get_seq_bounds(p, seq, bos, eos);
      const int seq_len = eos - bos;
      const int hv = hk * G + c_h;
      const int v_base_sg = v_split * kDV_wg + c_s * (kM * 8);
      const int n_chunks =
          (seq_len > 0) ? ((seq_len + kChunkSize - 1) / kChunkSize) : 0;

      // Persistent FP32 H_f[kM][8] state in registers.
      Vec8F32 H_f[kM][8];

      // Prolog: Consumers load initial H while 8 Producers run Phase A on chunk
      // 0.
      if (!is_prod) {
        const int c_len0 = (seq_len < kChunkSize) ? seq_len : kChunkSize;
        if (c_len0 > 0) {
          const Bf16 *v0 =
              p.v + (static_cast<int64_t>(bos) * p.num_v_heads + hv) * kHeadDim;
          prefetch_2d_bytes<32, kM * 16>(v0, kHeadDim * int(sizeof(Bf16)),
                                         c_len0, v_pitch_b, v_base_sg * 2, 0);
          if (c_len0 > 32) {
            prefetch_2d_bytes<32, kM * 16>(v0, kHeadDim * int(sizeof(Bf16)),
                                           c_len0, v_pitch_b, v_base_sg * 2,
                                           32);
          }
        }
        if (p.carries_state) {
          const void *const state_src =
              (p.state_in != nullptr) ? p.state_in : p.state_out;
          if constexpr (kStateBf16 && kM == 2) {
            const auto *base_b0 = reinterpret_cast<const uint8_t *>(
                reinterpret_cast<const StateT *>(state_src) +
                static_cast<int64_t>(seq) * p.state_stride_0 +
                static_cast<int64_t>(hv) * head_state_size +
                static_cast<int64_t>(v_base_sg) * kHeadDim);
            const uint64_t s_grf = pin_ugm_base(base_b0);
            Vec8U32 blk0[4], blk1[4];
            XE_BLOCK_1D_LOAD<512, XeLoadCachePolicy::kST_CA_UC>::copy<0>(
                s_grf, blk0[0]);
            XE_BLOCK_1D_LOAD<512, XeLoadCachePolicy::kST_CA_UC>::copy<512>(
                s_grf, blk0[1]);
            XE_BLOCK_1D_LOAD<512, XeLoadCachePolicy::kST_CA_UC>::copy<1024>(
                s_grf, blk0[2]);
            XE_BLOCK_1D_LOAD<512, XeLoadCachePolicy::kST_CA_UC>::copy<1536>(
                s_grf, blk0[3]);
            XE_BLOCK_1D_LOAD<512, XeLoadCachePolicy::kST_CA_UC>::copy<2048>(
                s_grf, blk1[0]);
            XE_BLOCK_1D_LOAD<512, XeLoadCachePolicy::kST_CA_UC>::copy<2560>(
                s_grf, blk1[1]);
            XE_BLOCK_1D_LOAD<512, XeLoadCachePolicy::kST_CA_UC>::copy<3072>(
                s_grf, blk1[2]);
            XE_BLOCK_1D_LOAD<512, XeLoadCachePolicy::kST_CA_UC>::copy<3584>(
                s_grf, blk1[3]);
            CUTE_UNROLL
            for (int p_i = 0; p_i < 4; ++p_i) {
              CUTE_UNROLL
              for (int ci = 0; ci < 4; ++ci) {
                float lo0, hi0, lo1, hi1;
                unpack_bf16_32_to_2f32(blk0[p_i][ci], lo0, hi0);
                unpack_bf16_32_to_2f32(blk0[p_i][4 + ci], lo1, hi1);
                H_f[0][2 * ci + 0][2 * p_i + 0] = lo0;
                H_f[0][2 * ci + 1][2 * p_i + 0] = hi0;
                H_f[0][2 * ci + 0][2 * p_i + 1] = lo1;
                H_f[0][2 * ci + 1][2 * p_i + 1] = hi1;
              }
            }
            CUTE_UNROLL
            for (int p_i = 0; p_i < 4; ++p_i) {
              CUTE_UNROLL
              for (int ci = 0; ci < 4; ++ci) {
                float lo0, hi0, lo1, hi1;
                unpack_bf16_32_to_2f32(blk1[p_i][ci], lo0, hi0);
                unpack_bf16_32_to_2f32(blk1[p_i][4 + ci], lo1, hi1);
                H_f[1][2 * ci + 0][2 * p_i + 0] = lo0;
                H_f[1][2 * ci + 1][2 * p_i + 0] = hi0;
                H_f[1][2 * ci + 0][2 * p_i + 1] = lo1;
                H_f[1][2 * ci + 1][2 * p_i + 1] = hi1;
              }
            }
          } else {
            CUTE_UNROLL
            for (int m = 0; m < kM; ++m) {
              const auto *state_ptr =
                  reinterpret_cast<const StateT *>(state_src) +
                  static_cast<int64_t>(seq) * p.state_stride_0 +
                  static_cast<int64_t>(hv) * head_state_size +
                  static_cast<int64_t>(v_base_sg + m * 8) * kHeadDim;
              load_state_tile_8x128<StateT>(state_ptr, H_f[m]);
            }
          }
        } else {
          CUTE_UNROLL
          for (int m = 0; m < kM; ++m) {
            CUTE_UNROLL
            for (int nb = 0; nb < 8; ++nb) {
              H_f[m][nb] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            }
          }
        }
      } else if (n_chunks > 0) {
        const int c_len0 = (seq_len < kChunkSize) ? seq_len : kChunkSize;
        run_8p_phase_a(hk, bos, c_len0, slm_base + MidBatchLayout::kSlmBuf0);
      }

      item.barrier(sycl::access::fence_space::local_space);

      // Main chunk loop (single copy of Phase B).
      for (int c = 0; c < n_chunks; ++c) {
        const int c_bos = bos + c * kChunkSize;
        const int c_len =
            (eos - c_bos < kChunkSize) ? (eos - c_bos) : kChunkSize;
        uint8_t *cur_buf = slm_base + ((c & 1) ? MidBatchLayout::kSlmBuf1
                                               : MidBatchLayout::kSlmBuf0);

        run_32sg_phase_b(hk, c_bos, c_len, cur_buf);
        item.barrier(sycl::access::fence_space::local_space);

        if (is_prod) {
          if (c + 1 < n_chunks) {
            const int next_bos = bos + (c + 1) * kChunkSize;
            const int next_len =
                (eos - next_bos < kChunkSize) ? (eos - next_bos) : kChunkSize;
            uint8_t *prod_buf =
                slm_base + (((c + 1) & 1) ? MidBatchLayout::kSlmBuf1
                                          : MidBatchLayout::kSlmBuf0);
            run_8p_phase_a(hk, next_bos, next_len, prod_buf);
          }
        } else {
          // 24C consume chunk c from cur_buf + slm_slots[c_h]!
          const uint8_t *cons_buf = cur_buf;
          const uint8_t *slm_slot =
              slm_slots + static_cast<size_t>(c_h) * MidBatchLayout::kSlotBytes;
          // Pin read-only SLM base addresses once per chunk for
          // immediate-offset loads.
          const uint32_t buf_grf = pin_slm_base(cons_buf);
          const uint32_t slot_grf = pin_slm_base(slm_slot);

          const Bf16 *v_chunk_head =
              p.v +
              (static_cast<int64_t>(c_bos) * p.num_v_heads + hv) * kHeadDim;
          int *pl_v = cute::intel::block_2d_payload(
              v_chunk_head, kHeadDim * int(sizeof(Bf16)), c_len, v_pitch_b,
              kM * 4, 16, 1, v_base_sg / 2, 0);

          DpasA H_bf[kM][8];
          Vec4U32 v_raw_1[4];
          Vec8U32 v_raw_2[4];
          Vec8F32 G1[kM][4], G2[kM][4];
          {
            Vec8U32 B0[4], B1[4];
            XE_SLM_BLOCK_LOAD<512>::copy_x4_seq<int(MidBatchLayout::kBufKT) +
                                                0>(buf_grf, B0[0], B0[1], B0[2],
                                                   B0[3]);
            CUTE_UNROLL
            for (int kt = 0; kt < 8; ++kt)
              pack_8x16_to_dpas_a_rn(H_bf[0][kt], H_f[0][kt]);

            auto load_v_nb = [&](auto nb_c) {
              constexpr int nb = decltype(nb_c)::value;
              if constexpr (kM == 1) {
                XE_LOAD_2D_TRANSPOSE_OFF<32, 16, 4>::copy<0, nb * 16>(
                    pl_v, v_raw_1[nb]);
              } else {
                XE_LOAD_2D_TRANSPOSE_OFF<32, 16, 8>::copy<0, nb * 16>(
                    pl_v, v_raw_2[nb]);
              }
            };
            auto run_kt_nb = [&](auto nb_c, auto next_off_c) {
              constexpr int nb = decltype(nb_c)::value;
              constexpr int off = int(MidBatchLayout::kBufKT) + nb * 4096;
              load_v_nb(nb_c);
              XE_SLM_BLOCK_LOAD<512>::copy_x4_seq<off + 2048>(
                  buf_grf, B1[0], B1[1], B1[2], B1[3]);
              dpas_k<4, false>(G1[0][nb], &H_bf[0][0], B0);
              if constexpr (kM == 2) {
                if constexpr (nb == 0) {
                  CUTE_UNROLL
                  for (int kt = 0; kt < 8; ++kt)
                    pack_8x16_to_dpas_a_rn(H_bf[1][kt], H_f[1][kt]);
                }
                dpas_k<4, false>(G1[1][nb], &H_bf[1][0], B0);
              }
              XE_SLM_BLOCK_LOAD<512>::copy_x4_seq<int(next_off_c)>(
                  buf_grf, B0[0], B0[1], B0[2], B0[3]);
              CUTE_UNROLL for (int m = 0; m < kM; ++m)
                  dpas_k<4, true>(G1[m][nb], &H_bf[m][4], B1);
            };
            run_kt_nb(std::integral_constant<int, 0>{},
                      std::integral_constant<int, int(MidBatchLayout::kBufKT) +
                                                      1 * 4096>{});
            run_kt_nb(std::integral_constant<int, 1>{},
                      std::integral_constant<int, int(MidBatchLayout::kBufKT) +
                                                      2 * 4096>{});
            run_kt_nb(std::integral_constant<int, 2>{},
                      std::integral_constant<int, int(MidBatchLayout::kBufKT) +
                                                      3 * 4096>{});
            run_kt_nb(std::integral_constant<int, 3>{},
                      std::integral_constant<int, int(MidBatchLayout::kBufQT) +
                                                      0 * 4096>{});
            auto run_qt_nb = [&](auto nb_c, auto next_off_c) {
              constexpr int nb = decltype(nb_c)::value;
              constexpr int off = int(MidBatchLayout::kBufQT) + nb * 4096;
              XE_SLM_BLOCK_LOAD<512>::copy_x4_seq<off + 2048>(
                  buf_grf, B1[0], B1[1], B1[2], B1[3]);
              CUTE_UNROLL for (int m = 0; m < kM; ++m)
                  dpas_k<4, false>(G2[m][nb], &H_bf[m][0], B0);
              if constexpr (int(next_off_c) >= 0) {
                XE_SLM_BLOCK_LOAD<512>::copy_x4_seq<int(next_off_c)>(
                    buf_grf, B0[0], B0[1], B0[2], B0[3]);
              }
              CUTE_UNROLL for (int m = 0; m < kM; ++m)
                  dpas_k<4, true>(G2[m][nb], &H_bf[m][4], B1);
            };
            run_qt_nb(std::integral_constant<int, 0>{},
                      std::integral_constant<int, int(MidBatchLayout::kBufQT) +
                                                      1 * 4096>{});
            run_qt_nb(std::integral_constant<int, 1>{},
                      std::integral_constant<int, int(MidBatchLayout::kBufQT) +
                                                      2 * 4096>{});
            run_qt_nb(std::integral_constant<int, 2>{},
                      std::integral_constant<int, int(MidBatchLayout::kBufQT) +
                                                      3 * 4096>{});
            run_qt_nb(std::integral_constant<int, 3>{},
                      std::integral_constant<int, -1>{});
          }

          Vec4F32 f1_vec, f2_vec, f3_vec;
          XE_SLM_BLOCK_LOAD<256>::copy_x3<int(MidBatchLayout::kSlotF1),
                                          int(MidBatchLayout::kSlotF2),
                                          int(MidBatchLayout::kSlotF3)>(
              slot_grf, f1_vec, f2_vec, f3_vec);
          const float exp_g_last = *reinterpret_cast<const float *>(
              slm_slot + MidBatchLayout::kSlotMisc);

          if constexpr (kM == 1) {
            // Pre-issue ALL 10 B_T SLM loads via pinned slot_grf BEFORE V_adj +
            // G2*=f2!
            Vec8U32 bt_all[10];
            XE_SLM_BLOCK_LOAD<512>::copy_x4_seq<int(MidBatchLayout::kSlotBT)>(
                slot_grf, bt_all[0], bt_all[1], bt_all[2], bt_all[3]);
            XE_SLM_BLOCK_LOAD<512>::copy_x4_seq<int(MidBatchLayout::kSlotBT) +
                                                2048>(
                slot_grf, bt_all[4], bt_all[5], bt_all[6], bt_all[7]);
            XE_SLM_BLOCK_LOAD<512>::copy_x2<int(MidBatchLayout::kSlotBT) + 4096,
                                            int(MidBatchLayout::kSlotBT) +
                                                4608>(slot_grf, bt_all[8],
                                                      bt_all[9]);

            CUTE_UNROLL
            for (int nb = 0; nb < 4; ++nb) {
              v_adj_pack_8x16(H_bf[0][nb], v_raw_1[nb], G1[0][nb], f1_vec[nb]);
              const float f2_v = f2_vec[nb];
              CUTE_UNROLL for (int r = 0; r < 8; ++r) G2[0][nb][r] *= f2_v;
            }
            CUTE_UNROLL
            for (int nb = 0; nb < 4; ++nb) {
              DpasAtom::fma(G1[0][nb], H_bf[0][0], bt_all[upper_idx(0, nb)]);
              CUTE_UNROLL
              for (int kb = 1; kb <= nb; ++kb) {
                DpasAtom::fma(G1[0][nb], H_bf[0][kb], bt_all[upper_idx(kb, nb)],
                              G1[0][nb]);
              }
            }
            XE_SLM_BLOCK_LOAD<512>::copy_x4_seq<int(MidBatchLayout::kSlotMT)>(
                slot_grf, bt_all[0], bt_all[1], bt_all[2], bt_all[3]);
            XE_SLM_BLOCK_LOAD<512>::copy_x4_seq<int(MidBatchLayout::kSlotMT) +
                                                2048>(
                slot_grf, bt_all[4], bt_all[5], bt_all[6], bt_all[7]);
            XE_SLM_BLOCK_LOAD<512>::copy_x2<int(MidBatchLayout::kSlotMT) + 4096,
                                            int(MidBatchLayout::kSlotMT) +
                                                4608>(slot_grf, bt_all[8],
                                                      bt_all[9]);
            CUTE_UNROLL
            for (int nb = 0; nb < 4; ++nb)
              pack_8x16_to_dpas_a_rn(H_bf[0][4 + nb], G1[0][nb]);
            CUTE_UNROLL
            for (int nb = 0; nb < 4; ++nb) {
              const float f3_v = f3_vec[nb];
              CUTE_UNROLL for (int r = 0; r < 8; ++r) G1[0][nb][r] *= f3_v;
            }
            CUTE_UNROLL
            for (int nb = 0; nb < 4; ++nb)
              pack_8x16_to_dpas_a_rn(H_bf[0][nb], G1[0][nb]);
            CUTE_UNROLL
            for (int nb = 0; nb < 4; ++nb) {
              CUTE_UNROLL
              for (int kb = 0; kb <= nb; ++kb) {
                DpasAtom::fma(G2[0][nb], H_bf[0][4 + kb],
                              bt_all[upper_idx(kb, nb)], G2[0][nb]);
              }
            }
          } else {
            // kM==2 (VS=1): double-buffered V_adj + GEMM 3/4 + f3 scaling over
            // b0[4]/b1[4].
            auto vadj_nt = [&](int nt) {
              Vec4U32 v0 = {v_raw_2[nt][0], v_raw_2[nt][1], v_raw_2[nt][2],
                            v_raw_2[nt][3]};
              Vec4U32 v1 = {v_raw_2[nt][4], v_raw_2[nt][5], v_raw_2[nt][6],
                            v_raw_2[nt][7]};
              v_adj_pack_8x16(H_bf[0][nt], v0, G1[0][nt], f1_vec[nt]);
              v_adj_pack_8x16(H_bf[1][nt], v1, G1[1][nt], f1_vec[nt]);
            };
            auto scale_g2_nt = [&](int nt) {
              const float f2_v = f2_vec[nt];
              CUTE_UNROLL for (int r = 0; r < 8; ++r) {
                G2[0][nt][r] *= f2_v;
                G2[1][nt][r] *= f2_v;
              }
            };
            auto pack_u_nt = [&](int nt) {
              pack_8x16_to_dpas_a_rn(H_bf[0][4 + nt], G1[0][nt]);
              pack_8x16_to_dpas_a_rn(H_bf[1][4 + nt], G1[1][nt]);
            };
            auto scale_f3_pack_us_nt = [&](int nt) {
              const float f3_v = f3_vec[nt];
              CUTE_UNROLL for (int r = 0; r < 8; ++r) {
                G1[0][nt][r] *= f3_v;
                G1[1][nt][r] *= f3_v;
              }
              pack_8x16_to_dpas_a_rn(H_bf[0][nt], G1[0][nt]);
              pack_8x16_to_dpas_a_rn(H_bf[1][nt], G1[1][nt]);
            };

            Vec8U32 b0[4], b1[4];
            // Prime B_T(0) into b0[0] and B_T(1) into b1[0..1]
            XE_SLM_BLOCK_LOAD<512>::copy_x3<
                int(MidBatchLayout::kSlotBT) + 0 * 512,
                int(MidBatchLayout::kSlotBT) + 1 * 512,
                int(MidBatchLayout::kSlotBT) + 2 * 512>(slot_grf, b0[0], b1[0],
                                                        b1[1]);
            vadj_nt(0);
            CUTE_UNROLL for (int m = 0; m < 2; ++m)
                DpasAtom::fma(G1[m][0], H_bf[m][0], b0[0]);

            // Load B_T(2) into b0[0..2] hidden behind vadj(1) + scale_g2(0) +
            // GEMM 3(1)!
            XE_SLM_BLOCK_LOAD<512>::copy_x3<
                int(MidBatchLayout::kSlotBT) + 3 * 512,
                int(MidBatchLayout::kSlotBT) + 4 * 512,
                int(MidBatchLayout::kSlotBT) + 5 * 512>(slot_grf, b0[0], b0[1],
                                                        b0[2]);
            vadj_nt(1);
            scale_g2_nt(0);
            CUTE_UNROLL for (int m = 0; m < 2; ++m) {
              DpasAtom::fma(G1[m][1], H_bf[m][0], b1[0]);
              DpasAtom::fma(G1[m][1], H_bf[m][1], b1[1], G1[m][1]);
            }

            // Load B_T(3) into b1[0..3] hidden behind vadj(2) + pack_u(0) +
            // scale_g2(1) + GEMM 3(2)!
            XE_SLM_BLOCK_LOAD<512>::copy_x4_seq<int(MidBatchLayout::kSlotBT) +
                                                6 * 512>(slot_grf, b1[0], b1[1],
                                                         b1[2], b1[3]);
            vadj_nt(2);
            pack_u_nt(0);
            scale_g2_nt(1);
            CUTE_UNROLL for (int m = 0; m < 2; ++m) {
              DpasAtom::fma(G1[m][2], H_bf[m][0], b0[0]);
              DpasAtom::fma(G1[m][2], H_bf[m][1], b0[1], G1[m][2]);
              DpasAtom::fma(G1[m][2], H_bf[m][2], b0[2], G1[m][2]);
            }

            // Prime M_T(0) + M_T(1) into b0[0..2] hidden behind vadj(3) +
            // pack_u(1) + scale_g2(2) + GEMM 3(3)!
            XE_SLM_BLOCK_LOAD<512>::copy_x3<
                int(MidBatchLayout::kSlotMT) + 0 * 512,
                int(MidBatchLayout::kSlotMT) + 1 * 512,
                int(MidBatchLayout::kSlotMT) + 2 * 512>(slot_grf, b0[0], b0[1],
                                                        b0[2]);
            vadj_nt(3);
            pack_u_nt(1);
            scale_g2_nt(2);
            CUTE_UNROLL for (int m = 0; m < 2; ++m) {
              DpasAtom::fma(G1[m][3], H_bf[m][0], b1[0]);
              DpasAtom::fma(G1[m][3], H_bf[m][1], b1[1], G1[m][3]);
              DpasAtom::fma(G1[m][3], H_bf[m][2], b1[2], G1[m][3]);
              DpasAtom::fma(G1[m][3], H_bf[m][3], b1[3], G1[m][3]);
            }

            // Load M_T(2) into b1[0..2] hidden behind pack_u(2) + scale_g2(3) +
            // GEMM 4(0,1)!
            XE_SLM_BLOCK_LOAD<512>::copy_x3<
                int(MidBatchLayout::kSlotMT) + 3 * 512,
                int(MidBatchLayout::kSlotMT) + 4 * 512,
                int(MidBatchLayout::kSlotMT) + 5 * 512>(slot_grf, b1[0], b1[1],
                                                        b1[2]);
            pack_u_nt(2);
            scale_g2_nt(3);
            CUTE_UNROLL for (int m = 0; m < 2; ++m) {
              DpasAtom::fma(G2[m][0], H_bf[m][4 + 0], b0[0], G2[m][0]);
              DpasAtom::fma(G2[m][1], H_bf[m][4 + 0], b0[1], G2[m][1]);
              DpasAtom::fma(G2[m][1], H_bf[m][4 + 1], b0[2], G2[m][1]);
            }

            // Load M_T(3) into b0[0..3] hidden behind pack_u(3) +
            // scale_f3_pack_us(0,1) + GEMM 4(2)!
            XE_SLM_BLOCK_LOAD<512>::copy_x4_seq<int(MidBatchLayout::kSlotMT) +
                                                6 * 512>(slot_grf, b0[0], b0[1],
                                                         b0[2], b0[3]);
            pack_u_nt(3);
            scale_f3_pack_us_nt(0);
            scale_f3_pack_us_nt(1);
            CUTE_UNROLL for (int m = 0; m < 2; ++m) {
              DpasAtom::fma(G2[m][2], H_bf[m][4 + 0], b1[0], G2[m][2]);
              DpasAtom::fma(G2[m][2], H_bf[m][4 + 1], b1[1], G2[m][2]);
              DpasAtom::fma(G2[m][2], H_bf[m][4 + 2], b1[2], G2[m][2]);
            }

            scale_f3_pack_us_nt(2);
            scale_f3_pack_us_nt(3);
            CUTE_UNROLL for (int m = 0; m < 2; ++m) {
              DpasAtom::fma(G2[m][3], H_bf[m][4 + 0], b0[0], G2[m][3]);
              DpasAtom::fma(G2[m][3], H_bf[m][4 + 1], b0[1], G2[m][3]);
              DpasAtom::fma(G2[m][3], H_bf[m][4 + 2], b0[2], G2[m][3]);
              DpasAtom::fma(G2[m][3], H_bf[m][4 + 3], b0[3], G2[m][3]);
            }
          }

          Vec8U32 kv0[4], kv1[4];
          XE_SLM_BLOCK_LOAD<512>::copy_x4_seq<int(MidBatchLayout::kBufKV) + 0>(
              buf_grf, kv0[0], kv0[1], kv0[2], kv0[3]);
          Vec4U32 o_pack[kM][4];
          CUTE_UNROLL
          for (int m = 0; m < kM; ++m) {
            CUTE_UNROLL
            for (int nb = 0; nb < 4; ++nb)
              pack_8x16_to_bf16x2(o_pack[m][nb], G2[m][nb]);
          }

          // GEMM 5 (H_f[m] = exp_g_last * H_f[m] + Us_bf[m] @ K_VNNI).
          Bf16 *o_chunk_base =
              p.out +
              (static_cast<int64_t>(c_bos) * p.num_v_heads + hv) * kHeadDim +
              v_base_sg;
          const int64_t o_row_stride =
              static_cast<int64_t>(p.num_v_heads) * kHeadDim;
          Bf16 *o_ptrs[4] = {
              o_chunk_base + static_cast<int64_t>(0 * 16 + lane) * o_row_stride,
              o_chunk_base + static_cast<int64_t>(1 * 16 + lane) * o_row_stride,
              o_chunk_base + static_cast<int64_t>(2 * 16 + lane) * o_row_stride,
              o_chunk_base +
                  static_cast<int64_t>(3 * 16 + lane) * o_row_stride};
          CUTE_UNROLL
          for (int m = 0; m < kM; ++m)
            scale_vec8f32_simd32(H_f[m][0], exp_g_last);
          auto run_g5_nb = [&](auto nb_c) {
            constexpr int nb = decltype(nb_c)::value;
            auto &cur = (nb & 1) ? kv1 : kv0;
            auto &nxt = (nb & 1) ? kv0 : kv1;
            if constexpr (kM == 1) {
              if constexpr (nb + 1 < 8) {
                XE_SLM_BLOCK_LOAD<512>::copy_x4_seq<
                    int(MidBatchLayout::kBufKV) + (nb + 1) * 2048>(
                    buf_grf, nxt[0], nxt[1], nxt[2], nxt[3]);
              }
              if constexpr ((nb & 1) == 0) {
                constexpr int o_nb = nb >> 1;
                const int tok = o_nb * 16 + lane;
                if (c_len == kChunkSize || tok < c_len) {
                  XE_STORE<Vec4U32, Vec4U32, XeStoreCachePolicy::kWB_WB_UC>::
                      copy(o_pack[0][o_nb],
                           *reinterpret_cast<Vec4U32 *>(o_ptrs[o_nb]));
                }
              }
              if constexpr (nb + 1 < 8)
                scale_vec8f32_simd32(H_f[0][nb + 1], exp_g_last);
              dpas_k<4, true>(H_f[0][nb], H_bf[0], cur);
            } else {
              dpas_k<4, true>(H_f[0][nb], H_bf[0], cur);
              if constexpr (nb + 1 < 8) {
                XE_SLM_BLOCK_LOAD<512>::copy_x4_seq<
                    int(MidBatchLayout::kBufKV) + (nb + 1) * 2048>(
                    buf_grf, nxt[0], nxt[1], nxt[2], nxt[3]);
              }
              if constexpr ((nb & 1) == 0) {
                constexpr int o_nb = nb >> 1;
                const int tok = o_nb * 16 + lane;
                if (c_len == kChunkSize || tok < c_len) {
                  Vec8U32 o_pack8 = {o_pack[0][o_nb][0], o_pack[0][o_nb][1],
                                     o_pack[0][o_nb][2], o_pack[0][o_nb][3],
                                     o_pack[1][o_nb][0], o_pack[1][o_nb][1],
                                     o_pack[1][o_nb][2], o_pack[1][o_nb][3]};
                  XE_STORE<Vec8U32, Vec8U32, XeStoreCachePolicy::kWB_WB_UC>::
                      copy(o_pack8, *reinterpret_cast<Vec8U32 *>(o_ptrs[o_nb]));
                }
              }
              if constexpr (nb + 1 < 8) {
                scale_vec8f32_simd32(H_f[0][nb + 1], exp_g_last);
                scale_vec8f32_simd32(H_f[1][nb + 1], exp_g_last);
              }
              dpas_k<4, true>(H_f[1][nb], H_bf[1], cur);
            }
          };
          cute::for_each(make_int_sequence<4>{}, run_g5_nb);
          if (c + 1 < n_chunks) {
            const int next_bos = bos + (c + 1) * kChunkSize;
            const int next_len =
                (eos - next_bos < kChunkSize) ? (eos - next_bos) : kChunkSize;
            const Bf16 *v_nxt =
                p.v + (static_cast<int64_t>(next_bos) * p.num_v_heads + hv) *
                          kHeadDim;
            prefetch_2d_bytes<32, kM * 16>(v_nxt, kHeadDim * int(sizeof(Bf16)),
                                           next_len, v_pitch_b, v_base_sg * 2,
                                           0);
            if (next_len > 32) {
              prefetch_2d_bytes<32, kM * 16>(
                  v_nxt, kHeadDim * int(sizeof(Bf16)), next_len, v_pitch_b,
                  v_base_sg * 2, 32);
            }
          }
          run_g5_nb(std::integral_constant<int, 4>{});
          run_g5_nb(std::integral_constant<int, 5>{});
          run_g5_nb(std::integral_constant<int, 6>{});
          run_g5_nb(std::integral_constant<int, 7>{});
        }

        item.barrier(sycl::access::fence_space::local_space);
      }

      if (!is_prod) {
        CUTE_UNROLL
        for (int m = 0; m < kM; ++m) {
          const int v_start = v_base_sg + m * 8;
          auto *dst_ptr = reinterpret_cast<StateT *>(p.state_out) +
                          static_cast<int64_t>(seq) * p.state_stride_0 +
                          static_cast<int64_t>(hv) * head_state_size +
                          static_cast<int64_t>(v_start) * kHeadDim;
          store_state_tile_8x128<StateT>(dst_ptr, H_f[m]);
        }
      }

      if (unit + p.grid_wgs < total_units) {
        item.barrier(sycl::access::fence_space::local_space);
      }
    }
#endif
  }
};

template <typename StateT, int G = 3, int VSplits = 2>
void launch_prefill_midbatch(sycl::queue &queue, MidBatchParams const &p) {
  using K = GdnPrefillMidBatchKernel<StateT, G, VSplits>;
  sycl::range<1> local(K::kWGSize);
  sycl::range<1> global(static_cast<size_t>(p.grid_wgs) * K::kWGSize);
  deepklox::nd_launch(queue, global, local, K{p});
}

} // namespace deepklox::gdn::prefill_mb
