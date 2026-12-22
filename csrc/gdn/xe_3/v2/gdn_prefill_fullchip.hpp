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
 *  \brief Persistent 16-consumer / 16-producer warp-specialized GDN prefill
 *  kernel for Xe3P (B * HK >= 3X/4 for X Xe-cores, L >= 1024, G = 3,
 *  D = 128).
 *
 *  Uses two ping-pong SLM buffers (214.5 KiB total) synchronized by one
 *  work-group SLM barrier per chunk and a hardware named barrier across the
 *  16 producers. Consumers hold all G = 3 heads' FP32 state tiles in registers.
 */

#include <cstdint>
#include <type_traits>

#include <sycl/sycl.hpp>

#include "gdn/xe_3/v2/gdn_prefill_common.hpp"
#include "register_policy.h"
#include "sycl_launch.h"

namespace deepklox::gdn::prefill_fc {

using namespace deepklox::gdn::prefill_common;

template <int G> struct FullChipLayoutT : GdnSlotLayout {
  static_assert(G == 2 || G == 3, "FullChipLayoutT supports G == 2 or 3");
  // Ping-pong buffer (2 copies: buf0, buf1)
  static constexpr size_t kBufSlots = 0; // G x 11,072 B
  static constexpr size_t kBufKT =
      size_t(G) * kSlotBytes; // 16,384 B (4 nb x 4 g x 1024 B)
  static constexpr size_t kBufQT =
      kBufKT + 16384; // 16,384 B (4 nb x 4 g x 1024 B)
  static constexpr size_t kBufKV =
      kBufQT + 16384; // 16,384 B (8 nb x 2 p x 1024 B)
  static constexpr size_t kBufBytes = kBufKV + 16384;

  // Producer-private scratch (owned exclusively by sg 16..31)
  static constexpr size_t kSlmBuf0 = 0;
  static constexpr size_t kSlmBuf1 = kBufBytes;
  static constexpr size_t kSlmKK = 2 * kBufBytes;
  static constexpr size_t kSlmKQ = kSlmKK + 10240;
  static constexpr size_t kSlmInv = kSlmKQ + 10240;
  static constexpr size_t kSlmInvBytes =
      (size_t(G) * 15 * 512 > 16384) ? (size_t(G) * 15 * 512) : 16384;
  static constexpr size_t kSlmRK = kSlmInv + kSlmInvBytes;
  static constexpr size_t kSlmRQ = kSlmRK + 256;
  static constexpr size_t kSlmGCum = kSlmRQ + 256;
  // Keep 768 B stride between gate arrays (matches prefill_common copy_x2/x4).
  static constexpr size_t kSlmBeta = kSlmGCum + 768;
  static constexpr size_t kSlmExpG = kSlmBeta + 768;
  static constexpr size_t kSlmExpNG = kSlmExpG + 768;
  static constexpr size_t kSlmSpan = kSlmExpNG + 768;
  static constexpr size_t kSlmPBar = kSlmSpan + 64;
  static constexpr size_t kSlmTotal = kSlmPBar + 64;
};

using FullChipLayout = FullChipLayoutT<3>;

static_assert(FullChipLayoutT<2>::kSlmTotal <= 192 * 1024,
              "FullChip G=2 SLM must fit in 192 KiB bucket");
static_assert(FullChipLayoutT<3>::kSlmTotal <= 256 * 1024,
              "FullChip G=3 SLM must fit in 256 KiB bucket");

struct FullChipParams : GdnPrefillParamsBase {
  int grid_wgs;
};

template <typename StateT, int G = 3, int VSplits = 1>
struct GdnPrefillFullChipKernel {
  static_assert(G == 2 || G == 3,
                "GdnPrefillFullChipKernel requires G == 2 or G == 3");
  static_assert(VSplits == 1 || (G == 2 && VSplits == 2),
                "VSplits == 2 is supported for G == 2 only");
  using Layout = FullChipLayoutT<G>;
  static constexpr int kChunkSize = prefill_common::kChunkSize;
  static constexpr int kM = (G == 3) ? 3 : (2 / VSplits); // 8-row tiles per SG
  static constexpr int kCons = 16;
  static constexpr int kProds = 16;
  static constexpr int kTotalSGs = kCons + kProds;
  static constexpr int kWGSize = kTotalSGs * kSGSize; // 512
  static constexpr bool kStateBf16 = std::is_same_v<StateT, Bf16>;

  FullChipParams p;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    namespace syclex = sycl::ext::oneapi::experimental;
    return syclex::properties{syclex::sub_group_size<kSGSize>,
                              syclex::work_group_size<kWGSize>,
                              DEEPKLOX_GRF_PROP(512)};
  }

  void operator()(sycl::nd_item<1> item) const {
#ifdef __SYCL_DEVICE_ONLY__
    using namespace cute;
    cute::named_barrier_init<1>();
    auto sg = item.get_sub_group();
    const int wg_id = static_cast<int>(item.get_group(0));
    const int sg_id = static_cast<int>(sg.get_group_linear_id());
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const bool is_prod = (sg_id >= kCons);
    const int p_id = sg_id - kCons; // 0..15 for Producers

    auto slm_mem = sycl::ext::oneapi::group_local_memory_for_overwrite<
        uint8_t[Layout::kSlmTotal]>(item.get_group());
    auto *slm_base = reinterpret_cast<uint8_t *>(slm_mem.get());
    const int qk_pitch_b = p.num_k_heads * kHeadDim * int(sizeof(Bf16));
    const int v_pitch_b = p.num_v_heads * kHeadDim * int(sizeof(Bf16));
    const int n_vgroups = p.num_v_heads / (p.num_k_heads * G);
    const int total_units = p.batch_size * p.num_k_heads * n_vgroups * VSplits;
    const int64_t head_state_size = static_cast<int64_t>(kHeadDim) * kHeadDim;

    auto prod_barrier = [&]() {
      cute::named_barrier_arrive_and_wait(1, kProds * 16);
    };

    // ---- Producer function: computes 1 chunk into slm_buf ----
    auto produce_chunk = [&](int seq, int hk, int hv_base, int c_bos, int c_len,
                             uint8_t *slm_buf) {
      auto *slm_kk = reinterpret_cast<float *>(slm_base + Layout::kSlmKK);
      auto *slm_kq = reinterpret_cast<float *>(slm_base + Layout::kSlmKQ);
      auto *slm_inv = reinterpret_cast<float *>(slm_base + Layout::kSlmInv);
      auto *slm_rk = reinterpret_cast<float *>(slm_base + Layout::kSlmRK);
      auto *slm_rq = reinterpret_cast<float *>(slm_base + Layout::kSlmRQ);
      auto *slm_gcum = reinterpret_cast<float *>(slm_base + Layout::kSlmGCum);
      auto *slm_beta = reinterpret_cast<float *>(slm_base + Layout::kSlmBeta);
      auto *slm_expg = reinterpret_cast<float *>(slm_base + Layout::kSlmExpG);
      auto *slm_expng = reinterpret_cast<float *>(slm_base + Layout::kSlmExpNG);
      auto *slm_span = reinterpret_cast<float *>(slm_base + Layout::kSlmSpan);

      const Bf16 *k_chunk =
          p.k + (static_cast<int64_t>(c_bos) * p.num_k_heads + hk) * kHeadDim;
      const Bf16 *q_chunk =
          p.q + (static_cast<int64_t>(c_bos) * p.num_k_heads + hk) * kHeadDim;

      // Phase P0 (16 Producer SGs in parallel! 0 redundant global K loads in
      // P1!):
      //   p_id  0..3 : load K^T[nb=p_id, g=0..3] -> slm_buf + kBufKT (rK
      //   extracted from KK^T diag in P1!) p_id  4..7 : load Q^T[nb=p_id-4,
      //   g=0..3] -> slm_buf + kBufQT + compute rQ! p_id  8..11: load
      //   K_row[kb=p_id-8, g=0..3] -> slm_inv (reused 16 KiB scratch!) for P1!
      //   p_id 12..14: load g/beta, cumsum, exp(g), exp(-g), span for h = 0, 1,
      //   2!
      if (p_id < 8) {
        const bool is_q = (p_id >= 4);
        const int nb = is_q ? (p_id - 4) : p_id;
        const Bf16 *src_base = is_q ? q_chunk : k_chunk;
        uint8_t *dst_buf = slm_buf + (is_q ? Layout::kBufQT : Layout::kBufKT) +
                           static_cast<size_t>(nb) * 4096;
        Vec16U32 B_tiles[4];
        int *pl = cute::intel::block_2d_payload(
            src_base, kHeadDim * int(sizeof(Bf16)), c_len, qk_pitch_b, 16, 16,
            1, 0, nb * 16);
        XE_LOAD_2D_TRANSPOSE_OFF<32, 16, 16>::copy<0, 0>(pl, B_tiles[0]);
        XE_LOAD_2D_TRANSPOSE_OFF<32, 16, 16>::copy<16, 0>(pl, B_tiles[1]);
        XE_LOAD_2D_TRANSPOSE_OFF<32, 16, 16>::copy<32, 0>(pl, B_tiles[2]);
        XE_LOAD_2D_TRANSPOSE_OFF<32, 16, 16>::copy<48, 0>(pl, B_tiles[3]);

        const uint32_t db_grf = pin_slm_base(dst_buf);
        cute::for_each(make_int_sequence<4>{}, [&](auto g_c) {
          constexpr int g = decltype(g_c)::value;
          Vec8U32 lo, hi;
          CUTE_UNROLL
          for (int i = 0; i < 8; ++i) {
            lo[i] = B_tiles[g][i];
            hi[i] = B_tiles[g][8 + i];
          }
          XE_SLM_BLOCK_STORE<512>::copy<g * 1024 + 0>(db_grf, lo);
          XE_SLM_BLOCK_STORE<512>::copy<g * 1024 + 512>(db_grf, hi);
        });

        if (is_q) {
          const int tok = nb * 16 + lane;
          float val = p.scale;
          if (p.use_qk_l2norm) {
            const float s0 = sum_sq_bf16x2_16grf(B_tiles[0]);
            const float s1 = sum_sq_bf16x2_16grf(B_tiles[1]);
            const float s2 = sum_sq_bf16x2_16grf(B_tiles[2]);
            const float s3 = sum_sq_bf16x2_16grf(B_tiles[3]);
            val = gate_math::inv_l2norm((s0 + s1) + (s2 + s3)) * p.scale;
          }
          slm_rq[tok] = (tok < c_len) ? val : 0.0f;
        }
      } else if (p_id < 12) {
        const int kb = p_id - 8;
        int *pl_a = cute::intel::block_2d_payload(
            k_chunk, kHeadDim * int(sizeof(Bf16)), c_len, qk_pitch_b, 8, 16, 2,
            0, kb * 16);
        Vec16U32 A_all[4];
        XE_LOAD_2D_OFF<32, 16, 16, 8>::copy<0, 0>(pl_a, A_all[0]);
        XE_LOAD_2D_OFF<32, 16, 16, 8>::copy<16, 0>(pl_a, A_all[1]);
        XE_LOAD_2D_OFF<32, 16, 16, 8>::copy<32, 0>(pl_a, A_all[2]);
        XE_LOAD_2D_OFF<32, 16, 16, 8>::copy<48, 0>(pl_a, A_all[3]);
        uint8_t *dst_krow =
            slm_base + Layout::kSlmInv + static_cast<size_t>(kb) * 4096;
        const uint32_t dk_grf = pin_slm_base(dst_krow);
        auto dump_k = [&](auto g_c) {
          constexpr int g = g_c;
          Vec8U32 lo, hi;
          CUTE_UNROLL
          for (int i = 0; i < 8; ++i) {
            lo[i] = A_all[g][i];
            hi[i] = A_all[g][8 + i];
          }
          XE_SLM_BLOCK_STORE<512>::copy<g * 1024 + 0>(dk_grf, lo);
          XE_SLM_BLOCK_STORE<512>::copy<g * 1024 + 512>(dk_grf, hi);
        };
        dump_k(std::integral_constant<int, 0>{});
        dump_k(std::integral_constant<int, 1>{});
        dump_k(std::integral_constant<int, 2>{});
        dump_k(std::integral_constant<int, 3>{});
      } else if (p_id < 12 + G) {
        const int h = p_id - 12;
        const int hv = hv_base + h;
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
        const float rg0 = p.g[idx0], rg1 = p.g[idx1], rg2 = p.g[idx2],
                    rg3 = p.g[idx3];
        const float rb0 = p.beta[idx0], rb1 = p.beta[idx1], rb2 = p.beta[idx2],
                    rb3 = p.beta[idx3];
        finalize_head_gates_slm(sg, lane, p, hv, h, c_len, rg0, rg1, rg2, rg3,
                                rb0, rb1, rb2, rb3, slm_gcum, slm_beta,
                                slm_expg, slm_expng, slm_span);
      }

      prod_barrier();

      // Phase P1: 10 KK^T + 10 KQ^T blocks from SLM K_row and K^T/Q^T.
      auto compute_gram_blk = [&](int blk) {
        const bool is_q = (blk >= 10);
        const int u = is_q ? (blk - 10) : blk;
        int kb, nb;
        upper_coords(u, kb, nb);

        const uint8_t *a_slm =
            slm_base + Layout::kSlmInv + static_cast<size_t>(kb) * 4096;
        const uint8_t *b_slm = slm_buf +
                               (is_q ? Layout::kBufQT : Layout::kBufKT) +
                               static_cast<size_t>(nb) * 4096;
        const uint32_t a_grf = pin_slm_base(a_slm);
        const uint32_t b_grf = pin_slm_base(b_slm);
        DpasA2 A_blk[4];
        Vec8U32 B_all[4];
        DpasA a0[4], a1[4];
        Vec8F32 c0, c1;
        XE_SLM_BLOCK_LOAD<512>::copy_x4_seq<0>(a_grf, A_blk[0], A_blk[1],
                                               A_blk[2], A_blk[3]);
        XE_SLM_BLOCK_LOAD<512>::copy_x4_seq<0>(b_grf, B_all[0], B_all[1],
                                               B_all[2], B_all[3]);
        CUTE_UNROLL
        for (int g = 0; g < 4; ++g)
          split_dpas_a2(A_blk[g], a0[g], a1[g]);
        dpas_k<4, false>(c0, a0, B_all);
        dpas_k<4, false>(c1, a1, B_all);

        XE_SLM_BLOCK_LOAD<512>::copy_x4_seq<2048>(a_grf, A_blk[0], A_blk[1],
                                                  A_blk[2], A_blk[3]);
        XE_SLM_BLOCK_LOAD<512>::copy_x4_seq<2048>(b_grf, B_all[0], B_all[1],
                                                  B_all[2], B_all[3]);
        CUTE_UNROLL
        for (int g = 0; g < 4; ++g)
          split_dpas_a2(A_blk[g], a0[g], a1[g]);
        dpas_k<4, true>(c0, a0, B_all);
        dpas_k<4, true>(c1, a1, B_all);
        const uint32_t d_grf = pin_slm_base((is_q ? slm_kq : slm_kk) + u * 256);
        XE_SLM_BLOCK_STORE<512>::copy<0>(d_grf, c0);
        XE_SLM_BLOCK_STORE<512>::copy<512>(d_grf, c1);
        // Extract rK directly from diagonal KK^T blocks (u = 0, 2, 5, 9)!
        if (!is_q && kb == nb) {
          float diag = 0.0f;
          CUTE_UNROLL
          for (int r = 0; r < 8; ++r) {
            if (lane == r)
              diag = c0[r];
            if (lane == 8 + r)
              diag = c1[r];
          }
          const int tok = nb * 16 + lane;
          const float rk_val =
              p.use_qk_l2norm ? gate_math::inv_l2norm(diag) : 1.0f;
          slm_rk[tok] = (tok < c_len) ? rk_val : 0.0f;
        }
      };

      compute_gram_blk(p_id);
      if (p_id < 4) {
        compute_gram_blk(16 + p_id);
      } else if (p_id >= 12) {
        // Load K_VNNI on p_id 12..15 in parallel with p_id 0..3's second Gram
        // block.
        const int pair_idx = p_id - 12;
        const int x_base = pair_idx * 32;
        uint8_t *dst_buf =
            slm_buf + Layout::kBufKV + static_cast<size_t>(pair_idx) * 4096;
        int *pl_kv = cute::intel::block_2d_payload(
            k_chunk, kHeadDim * int(sizeof(Bf16)), c_len, qk_pitch_b, 16, 32, 1,
            x_base, 0);
        Vec16U32 kv[4];
        XE_LOAD_2D_VNNI_OFF<16, 32, 16>::copy<0, 0>(pl_kv, kv[0]);
        XE_LOAD_2D_VNNI_OFF<16, 32, 16>::copy<0, 32>(pl_kv, kv[1]);
        XE_LOAD_2D_VNNI_OFF<16, 32, 16>::copy<16, 0>(pl_kv, kv[2]);
        XE_LOAD_2D_VNNI_OFF<16, 32, 16>::copy<16, 32>(pl_kv, kv[3]);
        const uint32_t dkv_grf = pin_slm_base(dst_buf);
        auto dump_kv = [&](auto t_c) {
          constexpr int t = t_c;
          Vec8U32 lo, hi;
          CUTE_UNROLL
          for (int i = 0; i < 8; ++i) {
            lo[i] = kv[t][i];
            hi[i] = kv[t][8 + i];
          }
          XE_SLM_BLOCK_STORE<512>::copy<t * 1024 + 0>(dkv_grf, lo);
          XE_SLM_BLOCK_STORE<512>::copy<t * 1024 + 512>(dkv_grf, hi);
        };
        dump_kv(std::integral_constant<int, 0>{});
        dump_kv(std::integral_constant<int, 1>{});
        dump_kv(std::integral_constant<int, 2>{});
        dump_kv(std::integral_constant<int, 3>{});
      }

      prod_barrier();

      auto slm_inv_ptr = [&](int h, int slot) -> uint8_t * {
        return reinterpret_cast<uint8_t *>(slm_inv) +
               static_cast<size_t>(h * 15 + slot) * 512;
      };

      // Phase P2a: Balanced 4*G diagonal + 6*G off-diagonal across 16 Producer
      // SGs (max 1 diag/SG)
      auto run_p2a_diag = [&](int d_idx) {
        const int h = d_idx >> 2;
        const int kb = d_idx & 3;
        const int u = (kb == 0) ? 0 : ((kb == 1) ? 2 : ((kb == 2) ? 5 : 9));
        uint8_t *slm_slot =
            slm_buf + static_cast<size_t>(h) * Layout::kSlotBytes;
        mask_and_invert_wy_diag_block_slm(sg, lane, h, kb, u, c_len, slm_kk,
                                          slm_gcum, slm_rk, slm_span, slm_slot,
                                          slm_inv_ptr(h, 0));
      };

      auto run_p2a_off = [&](int o_idx) {
        const int h = o_idx / 6;
        const int oi = o_idx % 6;
        int kb, nb, u;
        offdiag_coords(oi, kb, nb, u);
        uint8_t *slm_slot =
            slm_buf + static_cast<size_t>(h) * Layout::kSlotBytes;
        mask_wy_offdiag_block_slm(sg, lane, h, kb, nb, u, c_len, slm_kk,
                                  slm_gcum, slm_beta, slm_expng, slm_rk,
                                  slm_span, slm_slot, slm_inv_ptr(h, u));
      };

      if constexpr (G == 3) {
        if (p_id < 12) {
          run_p2a_diag(p_id);
          if (p_id < 10)
            run_p2a_off(p_id);
        } else {
          const int base_o = 10 + (p_id - 12) * 2;
          run_p2a_off(base_o);
          run_p2a_off(base_o + 1);
        }
      } else {
        // G == 2: 8 diags (p_id 0..7) + 12 off-diags (p_id 0..3 and 8..15)
        if (p_id < 8) {
          run_p2a_diag(p_id);
          if (p_id < 4)
            run_p2a_off(p_id);
        } else {
          run_p2a_off(4 + (p_id - 8));
        }
      }

      prod_barrier();

      if (p_id < 4 * G) {
        const int h = p_id / 4;
        const int q_idx = p_id % 4;
        const uint8_t *inv_hd = slm_inv_ptr(h, 0);
        uint8_t *slm_slot =
            slm_buf + static_cast<size_t>(h) * Layout::kSlotBytes;
        auto write_bt = [&](int row_b, int u_out, Vec8F32 const &q0,
                            Vec8F32 const &q1) {
          float beta_row_v;
          XE_SLM_BLOCK_LOAD<64>::copy(slm_beta + h * kChunkSize + row_b * 16,
                                      beta_row_v);
          Vec8F32 bt0, bt1;
          CUTE_UNROLL
          for (int r = 0; r < 8; ++r) {
            bt0[r] = q0[r] * sycl::group_broadcast(sg, beta_row_v, r);
            bt1[r] = q1[r] * sycl::group_broadcast(sg, beta_row_v, 8 + r);
          }
          store_vnni_slm(slm_slot, Layout::kSlotBT, u_out, bt0, bt1);
        };
        compute_wy_offdiag_quadrant(q_idx, inv_hd, write_bt);
      } else if (p_id >= 12 && p_id < 12 + G) {
        const int h = p_id - 12;
        compute_slot_f123_slm<Layout::kSlotF1, Layout::kSlotF2, Layout::kSlotF3,
                              Layout::kSlotMisc>(
            lane, c_len, slm_gcum + h * kChunkSize, slm_expg + h * kChunkSize,
            slm_rk, slm_rq,
            slm_buf + static_cast<size_t>(h) * Layout::kSlotBytes);
      }
    };

    // ---- Persistent Work-Unit Loop across (seq, hk, vgroup, v_split) ----
    for (int unit = wg_id; unit < total_units; unit += p.grid_wgs) {
      const int v_split = (VSplits == 2) ? (unit & 1) : 0;
      const int base_unit = (VSplits == 2) ? (unit >> 1) : unit;
      const int units_per_seq = p.num_k_heads * n_vgroups;
      const int seq = base_unit / units_per_seq;
      const int rem = base_unit % units_per_seq;
      const int hk = rem / n_vgroups;
      const int hv_base = (hk * n_vgroups + (rem % n_vgroups)) * G;
      int bos, eos;
      get_seq_bounds(p, seq, bos, eos);
      const int seq_len = eos - bos;
      static constexpr int kHA[16] = {0, 0, 0, 0, 0, 0, 1, 1,
                                      1, 1, 1, 1, 2, 2, 2, 2};
      static constexpr int kVA[16] = {0,  16, 32, 48, 64, 80, 0,  16,
                                      32, 48, 64, 80, 0,  16, 32, 48};
      static constexpr int kHB[16] = {0, 0, 0, 0, 1, 1, 1, 1,
                                      2, 2, 2, 2, 2, 2, 2, 2};
      static constexpr int kVB[16] = {96, 104, 112, 120, 96, 104, 112, 120,
                                      64, 72,  80,  88,  96, 104, 112, 120};
      const int c_sg = sg_id & 15;
      const int hA = (G == 3) ? kHA[c_sg] : (c_sg >> 3);
      const int vA = (G == 3)
                         ? kVA[c_sg]
                         : ((VSplits == 2) ? (v_split * 64 + (c_sg & 7) * 8)
                                           : ((c_sg & 7) * 16));
      const int hB = (G == 3) ? kHB[c_sg] : 0;
      const int vB = (G == 3) ? kVB[c_sg] : 0;
      int mb_h[kM];
      int mb_v[kM];
      mb_h[0] = hA;
      mb_v[0] = vA;
      if constexpr (kM >= 2) {
        mb_h[1] = hA;
        mb_v[1] = vA + 8;
      }
      if constexpr (G == 3) {
        mb_h[2] = hB;
        mb_v[2] = vB;
      }
      const int n_chunks =
          (seq_len > 0) ? ((seq_len + kChunkSize - 1) / kChunkSize) : 0;

      // Persistent FP32 H[kM][8] owned by Consumers (sg_id 0..15).
      Vec8F32 H_f[kM][8];

      // 2-stage ping-pong loop: c = -1 loads initial H while producing chunk 0;
      // c >= 0 consumes chunk c while producing chunk c + 1.
      for (int c = -1; c < n_chunks; ++c) {
        if (is_prod) {
          if (c + 1 < n_chunks) {
            const int next_bos = bos + (c + 1) * kChunkSize;
            const int next_len =
                (eos - next_bos < kChunkSize) ? (eos - next_bos) : kChunkSize;
            uint8_t *prod_buf = slm_base + (((c + 1) & 1) ? Layout::kSlmBuf1
                                                          : Layout::kSlmBuf0);
            produce_chunk(seq, hk, hv_base, next_bos, next_len, prod_buf);
          }
          // Cross-bar-0 collective K+Q and g/beta prefetch for chunk c+2.
          if (c + 2 < n_chunks) {
            const int pf_bos = bos + (c + 2) * kChunkSize;
            const int pf_len =
                (eos - pf_bos < kChunkSize) ? (eos - pf_bos) : kChunkSize;
            const int64_t qk_off =
                (static_cast<int64_t>(pf_bos) * p.num_k_heads + hk) * kHeadDim;
            const void *pf_ptr = (p_id >= 8)
                                     ? static_cast<const void *>(p.q + qk_off)
                                     : static_cast<const void *>(p.k + qk_off);
            const int tid = p_id & 7;
            const int px = (tid & 3) * 64;
            const int py = (tid >> 2) * 32;
            prefetch_2d_bytes<32, 64>(pf_ptr, kHeadDim * int(sizeof(Bf16)),
                                      pf_len, qk_pitch_b, px, py);
            if (p_id == 12 || p_id == 13) {
              const int gb_pitch_b = p.num_v_heads * int(sizeof(float));
              const int64_t gb_off =
                  static_cast<int64_t>(pf_bos) * p.num_v_heads;
              const void *gb_ptr =
                  (p_id == 12) ? static_cast<const void *>(p.g + gb_off)
                               : static_cast<const void *>(p.beta + gb_off);
              if ((reinterpret_cast<uintptr_t>(gb_ptr) & 63u) == 0) {
                if (gb_pitch_b >= 64 && (gb_pitch_b & 15) == 0) {
                  prefetch_2d_bytes<32, 16>(gb_ptr, gb_pitch_b, pf_len,
                                            gb_pitch_b,
                                            hv_base * int(sizeof(float)), 0);
                  if (pf_len > 32) {
                    prefetch_2d_bytes<32, 16>(gb_ptr, gb_pitch_b, pf_len,
                                              gb_pitch_b,
                                              hv_base * int(sizeof(float)), 32);
                  }
                } else {
                  const int n_lines = (pf_len * gb_pitch_b + 63) >> 6;
                  prefetch_2d_bytes<32, 64>(gb_ptr, 64, n_lines, 64, 0, 0);
                  if (n_lines > 32) {
                    prefetch_2d_bytes<32, 64>(gb_ptr, 64, n_lines, 64, 0, 32);
                  }
                }
              }
            }
          }
        } else if (c < 0) {
          const int c_len0 = (seq_len < kChunkSize) ? seq_len : kChunkSize;
          if (c_len0 > 0) {
            const Bf16 *vA0 = p.v + (static_cast<int64_t>(bos) * p.num_v_heads +
                                     (hv_base + hA)) *
                                        kHeadDim;
            constexpr int kVA_pf_b = (kM == 1) ? 16 : 32;
            prefetch_2d_bytes<32, kVA_pf_b>(vA0, kHeadDim * int(sizeof(Bf16)),
                                            c_len0, v_pitch_b, vA * 2, 0);
            if (c_len0 > 32) {
              prefetch_2d_bytes<32, kVA_pf_b>(vA0, kHeadDim * int(sizeof(Bf16)),
                                              c_len0, v_pitch_b, vA * 2, 32);
            }
            if constexpr (G == 3) {
              const Bf16 *vB0 =
                  p.v +
                  (static_cast<int64_t>(bos) * p.num_v_heads + (hv_base + hB)) *
                      kHeadDim;
              prefetch_2d_bytes<32, 16>(vB0, kHeadDim * int(sizeof(Bf16)),
                                        c_len0, v_pitch_b, vB * 2, 0);
              if (c_len0 > 32) {
                prefetch_2d_bytes<32, 16>(vB0, kHeadDim * int(sizeof(Bf16)),
                                          c_len0, v_pitch_b, vB * 2, 32);
              }
            }
          }
          if (p.carries_state) {
            const void *const state_src =
                (p.state_in != nullptr) ? p.state_in : p.state_out;
            CUTE_UNROLL
            for (int mb = 0; mb < kM; ++mb) {
              const int hv = hv_base + mb_h[mb];
              const auto *state_ptr =
                  reinterpret_cast<const StateT *>(state_src) +
                  static_cast<int64_t>(seq) * p.state_stride_0 +
                  static_cast<int64_t>(hv) * head_state_size +
                  static_cast<int64_t>(mb_v[mb]) * kHeadDim;
              load_state_tile_8x128<StateT>(state_ptr, H_f[mb]);
            }
          } else {
            CUTE_UNROLL
            for (int mb = 0; mb < kM; ++mb) {
              CUTE_UNROLL
              for (int nb = 0; nb < 8; ++nb) {
                H_f[mb][nb] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
              }
            }
          }
        } else {
          // Consumer: process kM 8-row V-tiles on chunk c from slm_buf.
          const int c_bos = bos + c * kChunkSize;
          const int c_len =
              (eos - c_bos < kChunkSize) ? (eos - c_bos) : kChunkSize;
          const uint8_t *cons_buf =
              slm_base + ((c & 1) ? Layout::kSlmBuf1 : Layout::kSlmBuf0);
          const uint8_t *slm_slot_A =
              cons_buf + static_cast<size_t>(hA) * Layout::kSlotBytes;
          const uint8_t *slm_slot_B =
              cons_buf + static_cast<size_t>(hB) * Layout::kSlotBytes;
          const uint32_t buf_grf = pin_slm_base(cons_buf);
          const uint32_t slotA_grf = pin_slm_base(slm_slot_A);
          const uint32_t slotB_grf =
              (G == 3) ? pin_slm_base(slm_slot_B) : uint32_t(0);

          // Step A + V_adj fused: Pack H_bf + GEMM 1 + immediate V_adj ->
          // U_bf[kM][4]
          DpasA H_bf0[8], H_bf1[8], H_bf2[8];
          CUTE_UNROLL
          for (int i = 0; i < 8; ++i) {
            pack_8x16_to_dpas_a_rn(H_bf0[i], H_f[0][i]);
            if constexpr (kM >= 2)
              pack_8x16_to_dpas_a_rn(H_bf1[i], H_f[1][i]);
          }

          DpasA U_bf[kM][4];
          {
            Vec4F32 f1_vec_A, f1_vec_B;
            XE_SLM_BLOCK_LOAD<256>::copy<int(Layout::kSlotF1)>(slotA_grf,
                                                               f1_vec_A);
            if constexpr (G == 3) {
              XE_SLM_BLOCK_LOAD<256>::copy<int(Layout::kSlotF1)>(slotB_grf,
                                                                 f1_vec_B);
            }
            const Bf16 *v_hA =
                p.v +
                (static_cast<int64_t>(c_bos) * p.num_v_heads + (hv_base + hA)) *
                    kHeadDim;
            constexpr int kVA_dw = (kM == 1) ? 4 : 8;
            int *pl_vA = cute::intel::block_2d_payload(
                v_hA, kHeadDim * int(sizeof(Bf16)), c_len, v_pitch_b, kVA_dw,
                16, 1, vA / 2, 0);
            int *pl_vB = nullptr;
            if constexpr (G == 3) {
              const Bf16 *v_hB =
                  p.v + (static_cast<int64_t>(c_bos) * p.num_v_heads +
                         (hv_base + hB)) *
                            kHeadDim;
              pl_vB = cute::intel::block_2d_payload(
                  v_hB, kHeadDim * int(sizeof(Bf16)), c_len, v_pitch_b, 4, 16,
                  1, vB / 2, 0);
            }

            // Double-buffered K^T loads across nb = 0..3; prime nb = 0 before
            // packing H_bf2.
            Vec8U32 bk0[4], bk1[4];
            XE_SLM_BLOCK_LOAD<512>::copy_x4_seq<int(Layout::kBufKT) + 0>(
                buf_grf, bk0[0], bk0[1], bk0[2], bk0[3]);
            if constexpr (G == 3) {
              CUTE_UNROLL
              for (int i = 0; i < 8; ++i)
                pack_8x16_to_dpas_a_rn(H_bf2[i], H_f[2][i]);
            }

            auto gemm1_nb = [&](auto nb_c) {
              constexpr int nb = decltype(nb_c)::value;
              constexpr int off = int(Layout::kBufKT) + nb * 4096;
              Vec8U32 v_raw_A_cur;
              Vec4U32 v_raw_A1_cur;
              Vec4U32 v_raw_B_cur;
              if constexpr (kM == 1) {
                XE_LOAD_2D_TRANSPOSE_OFF<32, 16, 4>::copy<0, nb * 16>(
                    pl_vA, v_raw_A1_cur);
              } else {
                XE_LOAD_2D_TRANSPOSE_OFF<32, 16, 8>::copy<0, nb * 16>(
                    pl_vA, v_raw_A_cur);
              }
              if constexpr (G == 3) {
                XE_LOAD_2D_TRANSPOSE_OFF<32, 16, 4>::copy<0, nb * 16>(
                    pl_vB, v_raw_B_cur);
              }
              Vec8F32 g0, g1, g2;
              dpas_k<4, false>(g0, H_bf0, bk0);
              XE_SLM_BLOCK_LOAD<512>::copy_x4_seq<off + 2048>(
                  buf_grf, bk1[0], bk1[1], bk1[2], bk1[3]);
              if constexpr (kM >= 2)
                dpas_k<4, false>(g1, H_bf1, bk0);
              if constexpr (G == 3)
                dpas_k<4, false>(g2, H_bf2, bk0);
              dpas_k<4, true>(g0, H_bf0 + 4, bk1);
              if constexpr (nb < 3) {
                XE_SLM_BLOCK_LOAD<512>::copy_x4_seq<off + 4096>(
                    buf_grf, bk0[0], bk0[1], bk0[2], bk0[3]);
              }
              if constexpr (kM >= 2)
                dpas_k<4, true>(g1, H_bf1 + 4, bk1);
              if constexpr (G == 3)
                dpas_k<4, true>(g2, H_bf2 + 4, bk1);
              if constexpr (kM == 1) {
                v_adj_pack_8x16(U_bf[0][nb], v_raw_A1_cur, g0, f1_vec_A[nb]);
              } else {
                Vec4U32 v0 = {v_raw_A_cur[0], v_raw_A_cur[1], v_raw_A_cur[2],
                              v_raw_A_cur[3]};
                Vec4U32 v1 = {v_raw_A_cur[4], v_raw_A_cur[5], v_raw_A_cur[6],
                              v_raw_A_cur[7]};
                v_adj_pack_8x16(U_bf[0][nb], v0, g0, f1_vec_A[nb]);
                v_adj_pack_8x16(U_bf[1][nb], v1, g1, f1_vec_A[nb]);
              }
              if constexpr (G == 3)
                v_adj_pack_8x16(U_bf[2][nb], v_raw_B_cur, g2, f1_vec_B[nb]);
            };
            cute::for_each(make_int_sequence<4>{}, gemm1_nb);
          }

          // Step B: Backwards GEMM 3 with pinned slotA_grf (/ slotB_grf).
          {
            auto run_gemm3_pass = [&](uint32_t slot_grf, auto mb_count_c,
                                      int mb0) {
              constexpr int kM = decltype(mb_count_c)::value;
              Vec8U32 bt0[4], bt1[3];
              XE_SLM_BLOCK_LOAD<512>::copy_x4_seq<int(Layout::kSlotBT) +
                                                  6 * 512>(
                  slot_grf, bt0[0], bt0[1], bt0[2], bt0[3]);
              XE_SLM_BLOCK_LOAD<512>::copy_x3<int(Layout::kSlotBT) + 3 * 512,
                                              int(Layout::kSlotBT) + 4 * 512,
                                              int(Layout::kSlotBT) + 5 * 512>(
                  slot_grf, bt1[0], bt1[1], bt1[2]);
              Vec8F32 acc[kM];
              CUTE_UNROLL for (int m = 0; m < kM; ++m)
                  dpas_k<4, false>(acc[m], U_bf[mb0 + m], bt0);
              XE_SLM_BLOCK_LOAD<512>::copy_x3<int(Layout::kSlotBT) + 0 * 512,
                                              int(Layout::kSlotBT) + 1 * 512,
                                              int(Layout::kSlotBT) + 2 * 512>(
                  slot_grf, bt0[0], bt0[1], bt0[2]);
              CUTE_UNROLL for (int m = 0; m < kM; ++m)
                  pack_8x16_to_dpas_a_rn(U_bf[mb0 + m][3], acc[m]);

              CUTE_UNROLL for (int m = 0; m < kM; ++m)
                  dpas_k<3, false>(acc[m], U_bf[mb0 + m], bt1);
              CUTE_UNROLL for (int m = 0; m < kM; ++m)
                  pack_8x16_to_dpas_a_rn(U_bf[mb0 + m][2], acc[m]);

              CUTE_UNROLL for (int m = 0; m < kM; ++m)
                  dpas_k<2, false>(acc[m], U_bf[mb0 + m], bt0 + 1);
              CUTE_UNROLL for (int m = 0; m < kM; ++m)
                  pack_8x16_to_dpas_a_rn(U_bf[mb0 + m][1], acc[m]);

              CUTE_UNROLL for (int m = 0; m < kM; ++m)
                  DpasAtom::fma(acc[m], U_bf[mb0 + m][0], bt0[0]);
              CUTE_UNROLL for (int m = 0; m < kM; ++m)
                  pack_8x16_to_dpas_a_rn(U_bf[mb0 + m][0], acc[m]);
            };
            constexpr int kMA = (kM == 1) ? 1 : 2;
            run_gemm3_pass(slotA_grf, Int<kMA>{}, 0);
            if constexpr (G == 3)
              run_gemm3_pass(slotB_grf, Int<1>{}, 2);
          }

          // Step C: nb-outer GEMM 2 + GEMM 4 + branchless predicated O-stores.
          const int64_t o_row_stride =
              static_cast<int64_t>(p.num_v_heads) * kHeadDim;
          Bf16 *o_chunk_A =
              p.out +
              (static_cast<int64_t>(c_bos) * p.num_v_heads + (hv_base + hA)) *
                  kHeadDim +
              vA;
          Bf16 *o_chunk_B =
              (G == 3) ? (p.out +
                          (static_cast<int64_t>(c_bos) * p.num_v_heads +
                           (hv_base + hB)) *
                              kHeadDim +
                          vB)
                       : nullptr;
          {
            Vec8U32 bq0[4];
            XE_SLM_BLOCK_LOAD<512>::copy_x4_seq<int(Layout::kBufQT) + 0>(
                buf_grf, bq0[0], bq0[1], bq0[2], bq0[3]);
            auto run_step_c_nb = [&](auto nb_c) {
              constexpr int nb = decltype(nb_c)::value;
              constexpr int qt_off = int(Layout::kBufQT) + nb * 4096;
              Vec8F32 G2_nb[kM];
              float f2_A, f2_B;
              {
                Vec8U32 bq1[4];
                dpas_k<4, false>(G2_nb[0], H_bf0, bq0);
                XE_SLM_BLOCK_LOAD<512>::copy_x4_seq<qt_off + 2048>(
                    buf_grf, bq1[0], bq1[1], bq1[2], bq1[3]);
                if constexpr (kM >= 2)
                  dpas_k<4, false>(G2_nb[1], H_bf1, bq0);
                if constexpr (G == 3)
                  dpas_k<4, false>(G2_nb[2], H_bf2, bq0);
                dpas_k<4, true>(G2_nb[0], H_bf0 + 4, bq1);
                if constexpr (kM >= 2)
                  dpas_k<4, true>(G2_nb[1], H_bf1 + 4, bq1);
                if constexpr (G == 3)
                  dpas_k<4, true>(G2_nb[2], H_bf2 + 4, bq1);
              }
              XE_SLM_BLOCK_LOAD<64>::copy<int(Layout::kSlotF2) + nb * 64>(
                  slotA_grf, f2_A);
              if constexpr (G == 3) {
                XE_SLM_BLOCK_LOAD<64>::copy<int(Layout::kSlotF2) + nb * 64>(
                    slotB_grf, f2_B);
              }

              auto run_gemm4_pass = [&](uint32_t slot_grf, float f2,
                                        auto mb_count_c, int mb0) {
                constexpr int kM = decltype(mb_count_c)::value;
                Vec8U32 mt[nb + 1];
                if constexpr (nb == 0) {
                  XE_SLM_BLOCK_LOAD<512>::copy<int(Layout::kSlotMT)>(slot_grf,
                                                                     mt[0]);
                } else if constexpr (nb == 1) {
                  XE_SLM_BLOCK_LOAD<512>::copy_x2<
                      int(Layout::kSlotMT) + 1 * 512,
                      int(Layout::kSlotMT) + 2 * 512>(slot_grf, mt[0], mt[1]);
                } else if constexpr (nb == 2) {
                  XE_SLM_BLOCK_LOAD<512>::copy_x3<
                      int(Layout::kSlotMT) + 3 * 512,
                      int(Layout::kSlotMT) + 4 * 512,
                      int(Layout::kSlotMT) + 5 * 512>(slot_grf, mt[0], mt[1],
                                                      mt[2]);
                } else {
                  XE_SLM_BLOCK_LOAD<512>::copy_x4_seq<int(Layout::kSlotMT) +
                                                      6 * 512>(
                      slot_grf, mt[0], mt[1], mt[2], mt[3]);
                }
                CUTE_UNROLL
                for (int r = 0; r < 8; ++r) {
                  CUTE_UNROLL for (int m = 0; m < kM; ++m) G2_nb[mb0 + m][r] *=
                      f2;
                }
                CUTE_UNROLL
                for (int m = 0; m < kM; ++m)
                  dpas_k<nb + 1, true>(G2_nb[mb0 + m], U_bf[mb0 + m], mt);
              };

              const int tok = nb * 16 + lane;
              const int active = (tok < c_len) ? 1 : 0;
              constexpr int kMA = (kM == 1) ? 1 : 2;
              run_gemm4_pass(slotA_grf, f2_A, Int<kMA>{}, 0);
              {
                if constexpr (kM == 1) {
                  Vec4U32 oa1;
                  pack_8x16_to_bf16x2(oa1, G2_nb[0]);
                  XE_STORE_PRED<Vec4U32>::copy(
                      oa1,
                      *reinterpret_cast<Vec4U32 *>(
                          o_chunk_A + static_cast<int64_t>(tok) * o_row_stride),
                      active);
                } else {
                  const Vec8U32 oa = pack_2x8x16_to_vnni(G2_nb[0], G2_nb[1]);
                  XE_STORE_PRED<Vec8U32>::copy(
                      oa,
                      *reinterpret_cast<Vec8U32 *>(
                          o_chunk_A + static_cast<int64_t>(tok) * o_row_stride),
                      active);
                }
                if constexpr (nb + 1 < 4) {
                  XE_SLM_BLOCK_LOAD<512>::copy_x4_seq<qt_off + 4096>(
                      buf_grf, bq0[0], bq0[1], bq0[2], bq0[3]);
                }
              }
              if constexpr (G == 3) {
                run_gemm4_pass(slotB_grf, f2_B, Int<1>{}, 2);
                {
                  Vec4U32 ob;
                  pack_8x16_to_bf16x2(ob, G2_nb[2]);
                  XE_STORE_PRED<Vec4U32>::copy(
                      ob,
                      *reinterpret_cast<Vec4U32 *>(
                          o_chunk_B + static_cast<int64_t>(tok) * o_row_stride),
                      active);
                }
              }
            };
            cute::for_each(make_int_sequence<4>{}, run_step_c_nb);
          }

          // Step D: GEMM 5 + overlapped H_f decay.
          Vec8U32 kv0[4], kv1[4];
          XE_SLM_BLOCK_LOAD<512>::copy_x4_seq<int(Layout::kBufKV) + 0>(
              buf_grf, kv0[0], kv0[1], kv0[2], kv0[3]);
          float eg_A, eg_B;
          {
            Vec4F32 f3_A, f3_B;
            XE_SLM_BLOCK_LOAD<256>::copy<int(Layout::kSlotF3)>(slotA_grf, f3_A);
            eg_A = *reinterpret_cast<const float *>(slm_slot_A +
                                                    Layout::kSlotMisc);
            if constexpr (G == 3) {
              XE_SLM_BLOCK_LOAD<256>::copy<int(Layout::kSlotF3)>(slotB_grf,
                                                                 f3_B);
              eg_B = *reinterpret_cast<const float *>(slm_slot_B +
                                                      Layout::kSlotMisc);
            }
            CUTE_UNROLL
            for (int nb = 0; nb < 4; ++nb) {
              scale_dpas_a_by_f32(U_bf[0][nb], U_bf[0][nb], f3_A[nb]);
              if constexpr (kM >= 2)
                scale_dpas_a_by_f32(U_bf[1][nb], U_bf[1][nb], f3_A[nb]);
              if constexpr (G == 3)
                scale_dpas_a_by_f32(U_bf[2][nb], U_bf[2][nb], f3_B[nb]);
            }
          }
          scale_vec8f32_simd32(H_f[0][0], eg_A);
          if constexpr (kM >= 2)
            scale_vec8f32_simd32(H_f[1][0], eg_A);
          if constexpr (G == 3)
            scale_vec8f32_simd32(H_f[2][0], eg_B);
          auto run_g5_nb = [&](auto nb_c) {
            constexpr int nb = decltype(nb_c)::value;
            auto &cur = (nb & 1) ? kv1 : kv0;
            auto &nxt = (nb & 1) ? kv0 : kv1;
            dpas_k<4, true>(H_f[0][nb], U_bf[0], cur);
            if constexpr (nb + 1 < 8) {
              XE_SLM_BLOCK_LOAD<512>::copy_x4_seq<int(Layout::kBufKV) +
                                                  (nb + 1) * 2048>(
                  buf_grf, nxt[0], nxt[1], nxt[2], nxt[3]);
            }
            if constexpr (kM >= 2)
              dpas_k<4, true>(H_f[1][nb], U_bf[1], cur);
            if constexpr (nb + 1 < 8) {
              scale_vec8f32_simd32(H_f[0][nb + 1], eg_A);
              if constexpr (kM >= 2)
                scale_vec8f32_simd32(H_f[1][nb + 1], eg_A);
              if constexpr (G == 3)
                scale_vec8f32_simd32(H_f[2][nb + 1], eg_B);
            }
            if constexpr (G == 3)
              dpas_k<4, true>(H_f[2][nb], U_bf[2], cur);
          };
          cute::for_each(make_int_sequence<4>{}, run_g5_nb);
          if (c + 1 < n_chunks) {
            const int next_bos = bos + (c + 1) * kChunkSize;
            const int next_len =
                (eos - next_bos < kChunkSize) ? (eos - next_bos) : kChunkSize;
            const Bf16 *vA_n =
                p.v + (static_cast<int64_t>(next_bos) * p.num_v_heads +
                       (hv_base + hA)) *
                          kHeadDim;
            constexpr int kVA_pf_b = (kM == 1) ? 16 : 32;
            prefetch_2d_bytes<32, kVA_pf_b>(vA_n, kHeadDim * int(sizeof(Bf16)),
                                            next_len, v_pitch_b, vA * 2, 0);
            if (next_len > 32) {
              prefetch_2d_bytes<32, kVA_pf_b>(vA_n,
                                              kHeadDim * int(sizeof(Bf16)),
                                              next_len, v_pitch_b, vA * 2, 32);
            }
            if constexpr (G == 3) {
              const Bf16 *vB_n =
                  p.v + (static_cast<int64_t>(next_bos) * p.num_v_heads +
                         (hv_base + hB)) *
                            kHeadDim;
              prefetch_2d_bytes<32, 16>(vB_n, kHeadDim * int(sizeof(Bf16)),
                                        next_len, v_pitch_b, vB * 2, 0);
              if (next_len > 32) {
                prefetch_2d_bytes<32, 16>(vB_n, kHeadDim * int(sizeof(Bf16)),
                                          next_len, v_pitch_b, vB * 2, 32);
              }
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
        for (int mb = 0; mb < kM; ++mb) {
          const int hv = hv_base + mb_h[mb];
          auto *dst_ptr = reinterpret_cast<StateT *>(p.state_out) +
                          static_cast<int64_t>(seq) * p.state_stride_0 +
                          static_cast<int64_t>(hv) * head_state_size +
                          static_cast<int64_t>(mb_v[mb]) * kHeadDim;
          store_state_tile_8x128<StateT>(dst_ptr, H_f[mb]);
        }
      }

      if (unit + p.grid_wgs < total_units) {
        item.barrier(sycl::access::fence_space::local_space);
      }
    }
#endif
  }
};

template <typename StateT, int G = 3, int VSplits = 1>
void launch_prefill_fullchip(sycl::queue &queue, FullChipParams const &p) {
  using K = GdnPrefillFullChipKernel<StateT, G, VSplits>;
  sycl::range<1> local(K::kWGSize);
  sycl::range<1> global(static_cast<size_t>(p.grid_wgs) * K::kWGSize);
  deepklox::nd_launch(queue, global, local, K{p});
}

} // namespace deepklox::gdn::prefill_fc
