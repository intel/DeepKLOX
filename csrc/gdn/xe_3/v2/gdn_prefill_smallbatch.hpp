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
 *  \brief Two-launch compact L2-resident small-batch GDN prefill for Xe3P
 *  (B * HK < X/2 for X Xe-cores, L >= 256, K = V = 128, G = HV / HK).
 *
 *  GdnPrefillSmallBatchP1Kernel: chunk-parallel Stage-1 WY representation
 *    (grid (B, HK, win_chunks), 32 SGs/WG, 512 GRF) writing a 11,072 B slot
 *    per (hv, chunk) into workspace.
 *  GdnPrefillSmallBatchP2Kernel: barrier-free, SLM-free Stage-2 recurrence
 *    (grid (B, HV, VSplits=2), 8 SGs/WG, 512 GRF) holding 8x128 FP32 state in
 *    registers across chunks in each window.
 */

#include <cstdint>
#include <type_traits>

#include <sycl/sycl.hpp>

#include "gdn/xe_3/v2/gdn_prefill_common.hpp"
#include "register_policy.h"
#include "sycl_launch.h"

namespace deepklox::gdn::prefill_sb {

using namespace deepklox::gdn::prefill_common;

using SmallBatchLayout = GdnSlotLayout;

struct SmallBatchParams : GdnPrefillParamsBase {
  uint8_t *ws;
  int chunk_off;
  int win_chunks;
  int max_chunks;
};

struct SmallBatchCkptParams : SmallBatchParams {
  void *ckpt_state;
  const int64_t *ckpt_cu_starts;
  int64_t ckpt_rows;
  int64_t ckpt_stride; // checkpoint_every_n_tokens / kChunkSize (>= 1)
};

// =============================================================================
// Kernel 1: GdnPrefillSmallBatchP1Kernel (100% Chunk-Parallel Stage-1 WY)
//   Grid:  (B, HK, win_chunks)
//   Local: (1, 1, 512) = 32 SGs, 512-GRF
// =============================================================================
template <int G> struct GdnPrefillSmallBatchP1Kernel {
  static constexpr int kSGs = 32;
  static constexpr int kWGSize = kSGs * kSGSize; // 512

  // SLM layout (~57 KiB <= 64 KiB -> 448 KiB L1$, ZERO slm_k/slm_q!):
  //   slm_inv[G][10][16][16] f32 = 30,720 B
  //   slm_kk[10][16][16] f32     = 10,240 B  (upper-tri K@K^T; reused for P_tmp
  //   in Step 6) slm_kq[10][16][16] f32     = 10,240 B  (upper-tri K@Q^T)
  //   slm_rk[64] f32             =    256 B
  //   slm_rq[64] f32             =    256 B
  //   slm_gcum[G][64] f32        =  256*G B
  //   slm_beta[G][64] f32        =  256*G B
  //   slm_expg[G][64] f32        =  256*G B  (exp(g_cum) for rank-1 fast path)
  //   slm_expng[G][64] f32       =  256*G B  (exp(-g_cum) for rank-1 fast path)
  //   slm_span[G] f32            =   64*G B  (g_cum[0] - g_cum[c_len-1])
  static constexpr size_t kSlmInvOff = 0;      // 30,720 B
  static constexpr size_t kSlmKKOff = 32768;   // 10,240 B
  static constexpr size_t kSlmKQOff = 43008;   // 10,240 B
  static constexpr size_t kSlmRKOff = 53248;   //    256 B
  static constexpr size_t kSlmRQOff = 53504;   //    256 B
  static constexpr size_t kSlmGCumOff = 53760; //  256*G B
  static constexpr size_t kSlmBetaOff =
      kSlmGCumOff + size_t(G) * 256; //  256*G B
  static constexpr size_t kSlmExpGOff =
      kSlmBetaOff + size_t(G) * 256; //  256*G B
  static constexpr size_t kSlmExpNGOff =
      kSlmExpGOff + size_t(G) * 256; //  256*G B
  static constexpr size_t kSlmSpanOff =
      kSlmExpNGOff + size_t(G) * 256; //   64*G B
  static constexpr size_t kSlmBytes =
      kSlmSpanOff + size_t(G) * 64; // ~57 KiB <= 64 KiB!

  static_assert(kSlmBytes <= 64 * 1024, "SmallBatchP1 SLM must fit in 64 KiB");

  SmallBatchParams p;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    namespace syclex = sycl::ext::oneapi::experimental;
    return syclex::properties{syclex::sub_group_size<kSGSize>,
                              syclex::work_group_size<1, 1, kWGSize>,
                              DEEPKLOX_GRF_PROP(512)};
  }

  void operator()(sycl::nd_item<3> item) const {
#ifdef __SYCL_DEVICE_ONLY__
    using namespace cute;
    auto sg = item.get_sub_group();
    const int seq = static_cast<int>(item.get_group(0));
    const int hk = static_cast<int>(item.get_group(1));
    const int win_c = static_cast<int>(item.get_group(2));
    const int sg_id = static_cast<int>(sg.get_group_linear_id());
    const int lane = static_cast<int>(sg.get_local_linear_id());

    int bos, eos;
    get_seq_bounds(p, seq, bos, eos);
    const int chunk_idx = p.chunk_off + win_c;
    const int c_bos = bos + chunk_idx * kChunkSize;
    if (c_bos >= eos)
      return;
    const int c_len = (eos - c_bos < kChunkSize) ? (eos - c_bos) : kChunkSize;

    auto slm_mem =
        sycl::ext::oneapi::group_local_memory_for_overwrite<uint8_t[kSlmBytes]>(
            item.get_group());
    auto *slm_base = reinterpret_cast<uint8_t *>(slm_mem.get());
    auto *slm_inv = reinterpret_cast<float *>(slm_base + kSlmInvOff);
    auto *slm_kk = reinterpret_cast<float *>(slm_base + kSlmKKOff);
    auto *slm_kq = reinterpret_cast<float *>(slm_base + kSlmKQOff);
    auto *slm_rk = reinterpret_cast<float *>(slm_base + kSlmRKOff);
    auto *slm_rq = reinterpret_cast<float *>(slm_base + kSlmRQOff);
    auto *slm_gcum = reinterpret_cast<float *>(slm_base + kSlmGCumOff);
    auto *slm_beta = reinterpret_cast<float *>(slm_base + kSlmBetaOff);
    auto *slm_expg = reinterpret_cast<float *>(slm_base + kSlmExpGOff);
    auto *slm_expng = reinterpret_cast<float *>(slm_base + kSlmExpNGOff);
    auto *slm_span = reinterpret_cast<float *>(slm_base + kSlmSpanOff);

    const int qk_pitch_b = p.num_k_heads * kHeadDim * int(sizeof(Bf16));
    const Bf16 *k_chunk =
        p.k + (static_cast<int64_t>(c_bos) * p.num_k_heads + hk) * kHeadDim;
    const Bf16 *q_chunk =
        p.q + (static_cast<int64_t>(c_bos) * p.num_k_heads + hk) * kHeadDim;

    // ---- PHASE A (ZERO slm_k / slm_q!):
    //   SGs  0..19: Compute 10 KK^T + 10 KQ^T directly from global K/Q via
    //   block2d + rK/rQ! SGs 20..22: Compute g_cum, beta, exp(g), exp(-g), span
    //   for h = 0..G-1!
    if (sg_id < 20) {
      const bool is_q = (sg_id >= 10);
      const int u = is_q ? (sg_id - 10) : sg_id;
      int kb, nb;
      upper_coords(u, kb, nb);

      const Bf16 *b_base = is_q ? q_chunk : k_chunk;
      Vec16U32 B_tiles[4];
      int *pl_b = cute::intel::block_2d_payload(
          b_base, kHeadDim * int(sizeof(Bf16)), c_len, qk_pitch_b, 16, 16, 1, 0,
          nb * 16);
      XE_LOAD_2D_TRANSPOSE_OFF<32, 16, 16>::copy<0, 0>(pl_b, B_tiles[0]);
      XE_LOAD_2D_TRANSPOSE_OFF<32, 16, 16>::copy<16, 0>(pl_b, B_tiles[1]);
      XE_LOAD_2D_TRANSPOSE_OFF<32, 16, 16>::copy<32, 0>(pl_b, B_tiles[2]);
      XE_LOAD_2D_TRANSPOSE_OFF<32, 16, 16>::copy<48, 0>(pl_b, B_tiles[3]);

      int *pl_a = cute::intel::block_2d_payload(
          k_chunk, kHeadDim * int(sizeof(Bf16)), c_len, qk_pitch_b, 8, 16, 2, 0,
          kb * 16);
      DpasA4 A_all[4];
      XE_LOAD_2D_OFF<32, 16, 16, 8>::copy<0, 0>(pl_a, A_all[0]);
      XE_LOAD_2D_OFF<32, 16, 16, 8>::copy<16, 0>(pl_a, A_all[1]);
      XE_LOAD_2D_OFF<32, 16, 16, 8>::copy<32, 0>(pl_a, A_all[2]);
      XE_LOAD_2D_OFF<32, 16, 16, 8>::copy<48, 0>(pl_a, A_all[3]);
      DpasA a0[8], a1[8];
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

      float *dst = (is_q ? slm_kq : slm_kk) + u * 256;
      XE_SLM_BLOCK_STORE<512>::copy(dst, c0);
      XE_SLM_BLOCK_STORE<512>::copy(dst + 128, c1);

      if ((!is_q && kb == nb) || (is_q && kb == 0)) {
        const int tok = nb * 16 + lane;
        float val = is_q ? p.scale : 1.0f;
        if (p.use_qk_l2norm) {
          float sum_sq = 0.0f;
          if (!is_q) {
            // Diagonal of K @ K^T is ||K_tok||^2 (0 extra FMA/bit-ops!)
            CUTE_UNROLL
            for (int r = 0; r < 8; ++r) {
              if (lane == r)
                sum_sq = c0[r];
              if (lane == 8 + r)
                sum_sq = c1[r];
            }
          } else {
            // 4-way independent accumulators break the 128-deep FMA dependency
            // chain!
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            CUTE_UNROLL
            for (int i = 0; i < 16; ++i) {
              const float a0 =
                  sycl::bit_cast<float>((B_tiles[0][i] & 0xFFFFu) << 16);
              const float a1 =
                  sycl::bit_cast<float>(B_tiles[0][i] & 0xFFFF0000u);
              const float b0 =
                  sycl::bit_cast<float>((B_tiles[1][i] & 0xFFFFu) << 16);
              const float b1 =
                  sycl::bit_cast<float>(B_tiles[1][i] & 0xFFFF0000u);
              const float d0 =
                  sycl::bit_cast<float>((B_tiles[2][i] & 0xFFFFu) << 16);
              const float d1 =
                  sycl::bit_cast<float>(B_tiles[2][i] & 0xFFFF0000u);
              const float e0 =
                  sycl::bit_cast<float>((B_tiles[3][i] & 0xFFFFu) << 16);
              const float e1 =
                  sycl::bit_cast<float>(B_tiles[3][i] & 0xFFFF0000u);
              s0 = sycl::fma(a0, a0, sycl::fma(a1, a1, s0));
              s1 = sycl::fma(b0, b0, sycl::fma(b1, b1, s1));
              s2 = sycl::fma(d0, d0, sycl::fma(d1, d1, s2));
              s3 = sycl::fma(e0, e0, sycl::fma(e1, e1, s3));
            }
            sum_sq = (s0 + s1) + (s2 + s3);
          }
          val = gate_math::inv_l2norm(sum_sq) * (is_q ? p.scale : 1.0f);
        }
        if (is_q) {
          slm_rq[tok] = (tok < c_len) ? val : 0.0f;
        } else {
          slm_rk[tok] = (tok < c_len) ? val : 0.0f;
        }
      }
    } else if (sg_id < 20 + G) {
      const int h = sg_id - 20;
      const int hv = hk * G + h;
      float rg[4] = {0.0f, 0.0f, 0.0f, 0.0f}, rb[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      CUTE_UNROLL
      for (int i = 0; i < 4; ++i) {
        const int t = lane * 4 + i;
        if (t < c_len) {
          const int64_t g_idx =
              static_cast<int64_t>(c_bos + t) * p.num_v_heads + hv;
          rg[i] = p.g[g_idx];
          rb[i] = p.beta[g_idx];
        }
      }
      finalize_head_gates_slm(sg, lane, p, hv, h, c_len, rg[0], rg[1], rg[2],
                              rg[3], rb[0], rb[1], rb[2], rb[3], slm_gcum,
                              slm_beta, slm_expg, slm_expng, slm_span);
    }

    item.barrier(sycl::access::fence_space::local_space);

    // ---- PHASE B: Per-V-head masking + M^T VNNI write + f1/f2/f3 write +
    // 64x64 WY inverse ----
    if (sg_id < 10 * G) {
      const int h = sg_id / 10;
      const int u = sg_id % 10;
      const int hv = hk * G + h;
      const size_t slot_idx =
          (static_cast<size_t>(seq) * p.num_v_heads + hv) * p.win_chunks +
          win_c;
      uint8_t *ws_slot = p.ws + slot_idx * SmallBatchLayout::kSlotBytes;

      if (u == 0) {
        compute_slot_f123_slm<SmallBatchLayout::kSlotF1,
                              SmallBatchLayout::kSlotF2,
                              SmallBatchLayout::kSlotF3,
                              SmallBatchLayout::kSlotMisc, /*SlotInSlm=*/false>(
            lane, c_len, slm_gcum + h * kChunkSize, slm_expg + h * kChunkSize,
            slm_rk, slm_rq, ws_slot);
      }

      int kb, nb;
      upper_coords(u, kb, nb);
      uint8_t *inv_hd =
          slm_base + kSlmInvOff + static_cast<size_t>(h) * (16 * 512);
      if (kb == nb) {
        mask_and_invert_wy_diag_block_slm</*SlotInSlm=*/false>(
            sg, lane, h, kb, u, c_len, slm_kk, slm_gcum, slm_rk, slm_span,
            ws_slot, inv_hd);
      } else {
        mask_wy_offdiag_block_slm</*SlotInSlm=*/false>(
            sg, lane, h, kb, nb, u, c_len, slm_kk, slm_gcum, slm_beta,
            slm_expng, slm_rk, slm_span, ws_slot,
            inv_hd + static_cast<size_t>(u) * 512);
      }
    }

    item.barrier(sycl::access::fence_space::local_space);

    // Off-diagonal 64x64 WY inversion (sg 0..4*G-1).
    if (sg_id < 4 * G) {
      const int h = sg_id / 4;
      const int q_idx = sg_id % 4;
      const uint8_t *inv_hd =
          slm_base + kSlmInvOff + static_cast<size_t>(h) * (16 * 512);
      const int hv = hk * G + h;
      const size_t slot_idx =
          (static_cast<size_t>(seq) * p.num_v_heads + hv) * p.win_chunks +
          win_c;
      uint8_t *ws_slot = p.ws + slot_idx * SmallBatchLayout::kSlotBytes;
      auto write_bt = [&](int row_blk, int u_out, Vec8F32 const &q0,
                          Vec8F32 const &q1) {
        const float beta_row_v = slm_beta[h * kChunkSize + row_blk * 16 + lane];
        Vec8F32 bt0, bt1;
        CUTE_UNROLL
        for (int r = 0; r < 8; ++r) {
          bt0[r] = q0[r] * sycl::group_broadcast(sg, beta_row_v, r);
          bt1[r] = q1[r] * sycl::group_broadcast(sg, beta_row_v, 8 + r);
        }
        store_vnni_slot</*SlotInSlm=*/false>(ws_slot, SmallBatchLayout::kSlotBT,
                                             u_out, bt0, bt1);
      };
      compute_wy_offdiag_quadrant(q_idx, inv_hd, write_bt);
    }
#endif
  }
};

// =============================================================================
// Kernel 2: GdnPrefillSmallBatchP2Kernel (Zero-Barrier, Zero-SLM, Full-K=128
// Persistent-H)
//   Grid:  (B, HV, VSplits)  [default VSplits = 2]
//   Local: (1, 1, (128/VSplits/8) * 16) = 8 SGs (128 WI), 512-GRF, 0 SLM!
// =============================================================================
template <typename StateT, int VSplits = 2, bool Ckpt = false,
          typename CkptT = float>
struct GdnPrefillSmallBatchP2Kernel {
  using Params =
      std::conditional_t<Ckpt, SmallBatchCkptParams, SmallBatchParams>;
  static constexpr bool kStateBf16 = std::is_same_v<StateT, Bf16>;
  static constexpr int kRowsPerSG = 8;
  static constexpr int kSGsPerWG =
      (kHeadDim / VSplits) / kRowsPerSG;              // 8 for VSplits=2
  static constexpr int kWGSize = kSGsPerWG * kSGSize; // 128

  Params p;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    namespace syclex = sycl::ext::oneapi::experimental;
    return syclex::properties{syclex::sub_group_size<kSGSize>,
                              syclex::work_group_size<1, 1, kWGSize>,
                              DEEPKLOX_GRF_PROP(512)};
  }

  void operator()(sycl::nd_item<3> item) const {
#ifdef __SYCL_DEVICE_ONLY__
    using namespace cute;
    auto sg = item.get_sub_group();
    const int seq = static_cast<int>(item.get_group(0));
    const int hv = static_cast<int>(item.get_group(1));
    const int v_split = static_cast<int>(item.get_group(2));
    const int sg_id = static_cast<int>(sg.get_group_linear_id());
    const int lane = static_cast<int>(sg.get_local_linear_id());

    const int hk = hv / (p.num_v_heads / p.num_k_heads);
    const int v_start = v_split * (kHeadDim / VSplits) + sg_id * kRowsPerSG;

    int bos, eos;
    get_seq_bounds(p, seq, bos, eos);
    const int seq_chunks = (eos - bos + kChunkSize - 1) / kChunkSize;
    const int64_t head_state_size = static_cast<int64_t>(kHeadDim) * kHeadDim;
    StateT *const S_out_base = reinterpret_cast<StateT *>(p.state_out) +
                               static_cast<int64_t>(seq) * p.state_stride_0 +
                               static_cast<int64_t>(hv) * head_state_size +
                               static_cast<int64_t>(v_start) * kHeadDim;
    if (seq_chunks <= 0) {
      if (p.chunk_off == 0 && (!p.carries_state || p.state_in != nullptr)) {
        Vec8F32 H_empty[8];
        if (p.carries_state) {
          const StateT *const S_in_empty =
              reinterpret_cast<const StateT *>(p.state_in) +
              static_cast<int64_t>(seq) * p.state_stride_0 +
              static_cast<int64_t>(hv) * head_state_size +
              static_cast<int64_t>(v_start) * kHeadDim;
          load_state_tile_8x128<StateT, XeLoadCachePolicy::kCA_CA_UC>(
              S_in_empty, H_empty);
        } else {
          CUTE_UNROLL
          for (int nb = 0; nb < 8; ++nb) {
            H_empty[nb] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
          }
        }
        store_state_tile_8x128<StateT>(S_out_base, H_empty);
      }
      return;
    }
    if (p.chunk_off >= seq_chunks)
      return;
    const int cur_chunks = (seq_chunks - p.chunk_off < p.win_chunks)
                               ? (seq_chunks - p.chunk_off)
                               : p.win_chunks;

    // Persistent H[8 x 128] FP32 state in registers (H_f[nb][r] on lane l = col
    // 16 * nb + l).
    Vec8F32 H_f[8];
    const StateT *const S_in_base =
        (p.chunk_off > 0)
            ? S_out_base
            : ((p.state_in != nullptr)
                   ? (reinterpret_cast<const StateT *>(p.state_in) +
                      static_cast<int64_t>(seq) * p.state_stride_0 +
                      static_cast<int64_t>(hv) * head_state_size +
                      static_cast<int64_t>(v_start) * kHeadDim)
                   : S_out_base);

    const bool load_state = (p.chunk_off > 0) || p.carries_state;
    if (load_state) {
      load_state_tile_8x128<StateT, XeLoadCachePolicy::kCA_CA_UC>(S_in_base,
                                                                  H_f);
    } else {
      CUTE_UNROLL
      for (int nb = 0; nb < 8; ++nb) {
        H_f[nb] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      }
    }

    const int qk_pitch_b = p.num_k_heads * kHeadDim * int(sizeof(Bf16));
    const int v_pitch_b = p.num_v_heads * kHeadDim * int(sizeof(Bf16));

    auto load_qk_ring_off = [&](const int *pl, auto y_tag, Vec16U32 dst[4]) {
      constexpr int Y = decltype(y_tag)::value;
      XE_LOAD_2D_TRANSPOSE_OFF<32, 16, 16>::copy<0, Y>(pl, dst[0]);
      XE_LOAD_2D_TRANSPOSE_OFF<32, 16, 16>::copy<16, Y>(pl, dst[1]);
      XE_LOAD_2D_TRANSPOSE_OFF<32, 16, 16>::copy<32, Y>(pl, dst[2]);
      XE_LOAD_2D_TRANSPOSE_OFF<32, 16, 16>::copy<48, Y>(pl, dst[3]);
    };

    auto load_kvnni_pair_off = [&](const int *pl, auto x_tag, Vec16U32 dst[4]) {
      constexpr int X = decltype(x_tag)::value;
      XE_LOAD_2D_VNNI_OFF<16, 32, 16>::copy<X, 0>(pl, dst[0]);
      XE_LOAD_2D_VNNI_OFF<16, 32, 16>::copy<X, 32>(pl, dst[1]);
      XE_LOAD_2D_VNNI_OFF<16, 32, 16>::copy<X + 16, 0>(pl, dst[2]);
      XE_LOAD_2D_VNNI_OFF<16, 32, 16>::copy<X + 16, 32>(pl, dst[3]);
    };

    auto dpas8_from_ring = [&](Vec8F32 &acc, DpasA const H_bf[8],
                               Vec16U32 const B[4]) {
      DpasAtom::fma<0>(acc, H_bf[0], B[0]);
      DpasAtom::fma<sizeof(DpasAtom::BVector)>(acc, H_bf[1], B[0], acc);
      DpasAtom::fma<0>(acc, H_bf[2], B[1], acc);
      DpasAtom::fma<sizeof(DpasAtom::BVector)>(acc, H_bf[3], B[1], acc);
      DpasAtom::fma<0>(acc, H_bf[4], B[2], acc);
      DpasAtom::fma<sizeof(DpasAtom::BVector)>(acc, H_bf[5], B[2], acc);
      DpasAtom::fma<0>(acc, H_bf[6], B[3], acc);
      DpasAtom::fma<sizeof(DpasAtom::BVector)>(acc, H_bf[7], B[3], acc);
    };

    // ---- 2. Zero-Barrier Chunk Loop (2x64 GRF Ping-Pong B0/B1 Rings + 1
    // Payload/Matrix!) ----
    int64_t ck_next = 0;
    uint64_t ck_row = 0;
    uint64_t ck_end = 0;
    if constexpr (Ckpt) {
      const int64_t j0 = static_cast<int64_t>(p.chunk_off) / p.ckpt_stride;
      ck_next = (j0 + 1) * p.ckpt_stride - 1;
      ck_row = static_cast<uint64_t>(p.ckpt_cu_starts[seq]) +
               static_cast<uint64_t>(j0);
      ck_end = static_cast<uint64_t>(sycl::max(
          int64_t{0}, sycl::min(p.ckpt_cu_starts[seq + 1], p.ckpt_rows)));
    }
    for (int wc = 0; wc < cur_chunks; ++wc) {
      const int chunk_idx = p.chunk_off + wc;
      const int c_bos = bos + chunk_idx * kChunkSize;
      const int c_len = (eos - c_bos < kChunkSize) ? (eos - c_bos) : kChunkSize;

      const size_t slot_idx =
          (static_cast<size_t>(seq) * p.num_v_heads + hv) * p.win_chunks + wc;
      const uint8_t *ws_slot = p.ws + slot_idx * SmallBatchLayout::kSlotBytes;

      const Bf16 *k_chunk =
          p.k + (static_cast<int64_t>(c_bos) * p.num_k_heads + hk) * kHeadDim;
      const Bf16 *q_chunk =
          p.q + (static_cast<int64_t>(c_bos) * p.num_k_heads + hk) * kHeadDim;
      const Bf16 *v_chunk_head =
          p.v + (static_cast<int64_t>(c_bos) * p.num_v_heads + hv) * kHeadDim;
      Bf16 *o_chunk =
          p.out +
          (static_cast<int64_t>(c_bos) * p.num_v_heads + hv) * kHeadDim +
          v_start;

      int *pl_k =
          cute::intel::block_2d_payload(k_chunk, kHeadDim * int(sizeof(Bf16)),
                                        c_len, qk_pitch_b, 16, 16, 1, 0, 0);
      int *pl_q =
          cute::intel::block_2d_payload(q_chunk, kHeadDim * int(sizeof(Bf16)),
                                        c_len, qk_pitch_b, 16, 16, 1, 0, 0);
      int *pl_v = cute::intel::block_2d_payload(
          v_chunk_head, kHeadDim * int(sizeof(Bf16)), c_len, v_pitch_b, 4, 16,
          1, v_start / 2, 0);

      // Burst-1: Pre-issue B0=K[nb=0], B1=K[nb=1], V[0..3], f1/f2/f3/exp BEFORE
      // H_bf packing!
      Vec16U32 B0[4], B1[4];
      load_qk_ring_off(pl_k, std::integral_constant<int, 0>{}, B0);
      load_qk_ring_off(pl_k, std::integral_constant<int, 16>{}, B1);

      Vec4U32 v_raw_all[4];
      XE_LOAD_2D_TRANSPOSE_OFF<32, 16, 4>::copy<0, 0>(pl_v, v_raw_all[0]);
      XE_LOAD_2D_TRANSPOSE_OFF<32, 16, 4>::copy<0, 16>(pl_v, v_raw_all[1]);
      XE_LOAD_2D_TRANSPOSE_OFF<32, 16, 4>::copy<0, 32>(pl_v, v_raw_all[2]);
      XE_LOAD_2D_TRANSPOSE_OFF<32, 16, 4>::copy<0, 48>(pl_v, v_raw_all[3]);

      const uint64_t ws_grf = pin_ugm_base(ws_slot);
      Vec4F32 f1_vec, f2_vec, f3_vec;
      XE_BLOCK_1D_LOAD<256, XeLoadCachePolicy::kCA_CA_UC>::copy_x3<
          int(SmallBatchLayout::kSlotF1), int(SmallBatchLayout::kSlotF2),
          int(SmallBatchLayout::kSlotF3)>(ws_grf, f1_vec, f2_vec, f3_vec);
      const float exp_g_last = *reinterpret_cast<const float *>(
          ws_slot + SmallBatchLayout::kSlotMisc);

      DpasA H_bf[8];
      CUTE_UNROLL
      for (int kt = 0; kt < 8; ++kt) {
        pack_8x16_to_dpas_a_rn(H_bf[kt], H_f[kt]);
      }

      // GEMM 1 (G1 = H @ K^T) + paced B_T[0..9] + ping-pong K^T -> Q^T!
      Vec8F32 G1[4], G2[4];
      Vec8U32 bt_all[10];

      dpas8_from_ring(G1[0], H_bf, B0);
      load_qk_ring_off(pl_k, std::integral_constant<int, 32>{}, B0);
      XE_BLOCK_1D_LOAD<512, XeLoadCachePolicy::kCA_CA_UC>::copy<
          int(SmallBatchLayout::kSlotBT) + 0 * 512>(ws_grf, bt_all[0]);
      XE_BLOCK_1D_LOAD<512, XeLoadCachePolicy::kCA_CA_UC>::copy<
          int(SmallBatchLayout::kSlotBT) + 1 * 512>(ws_grf, bt_all[1]);
      XE_BLOCK_1D_LOAD<512, XeLoadCachePolicy::kCA_CA_UC>::copy<
          int(SmallBatchLayout::kSlotBT) + 2 * 512>(ws_grf, bt_all[2]);

      dpas8_from_ring(G1[1], H_bf, B1);
      load_qk_ring_off(pl_k, std::integral_constant<int, 48>{}, B1);
      XE_BLOCK_1D_LOAD<512, XeLoadCachePolicy::kCA_CA_UC>::copy<
          int(SmallBatchLayout::kSlotBT) + 3 * 512>(ws_grf, bt_all[3]);
      XE_BLOCK_1D_LOAD<512, XeLoadCachePolicy::kCA_CA_UC>::copy<
          int(SmallBatchLayout::kSlotBT) + 4 * 512>(ws_grf, bt_all[4]);
      XE_BLOCK_1D_LOAD<512, XeLoadCachePolicy::kCA_CA_UC>::copy<
          int(SmallBatchLayout::kSlotBT) + 5 * 512>(ws_grf, bt_all[5]);

      dpas8_from_ring(G1[2], H_bf, B0);
      load_qk_ring_off(pl_q, std::integral_constant<int, 0>{}, B0);
      XE_BLOCK_1D_LOAD<512, XeLoadCachePolicy::kCA_CA_UC>::copy<
          int(SmallBatchLayout::kSlotBT) + 6 * 512>(ws_grf, bt_all[6]);
      XE_BLOCK_1D_LOAD<512, XeLoadCachePolicy::kCA_CA_UC>::copy<
          int(SmallBatchLayout::kSlotBT) + 7 * 512>(ws_grf, bt_all[7]);
      XE_BLOCK_1D_LOAD<512, XeLoadCachePolicy::kCA_CA_UC>::copy<
          int(SmallBatchLayout::kSlotBT) + 8 * 512>(ws_grf, bt_all[8]);
      XE_BLOCK_1D_LOAD<512, XeLoadCachePolicy::kCA_CA_UC>::copy<
          int(SmallBatchLayout::kSlotBT) + 9 * 512>(ws_grf, bt_all[9]);

      dpas8_from_ring(G1[3], H_bf, B1);
      load_qk_ring_off(pl_q, std::integral_constant<int, 16>{}, B1);

      // Build 1 K_VNNI payload ONCE for all 16 GEMM 5 K_VNNI loads!
      int *pl_kv =
          cute::intel::block_2d_payload(k_chunk, kHeadDim * int(sizeof(Bf16)),
                                        c_len, qk_pitch_b, 16, 32, 1, 0, 0);

      // GEMM 2 (G2 = H @ Q^T) + ping-pong Q^T -> K_VNNI[0..3] + paced
      // M^T[0..5].
      Vec8U32 mt_early[6];
      dpas8_from_ring(G2[0], H_bf, B0);
      load_qk_ring_off(pl_q, std::integral_constant<int, 32>{}, B0);
      XE_BLOCK_1D_LOAD<512, XeLoadCachePolicy::kCA_CA_UC>::copy<
          int(SmallBatchLayout::kSlotMT) + 0 * 512>(ws_grf, mt_early[0]);
      XE_BLOCK_1D_LOAD<512, XeLoadCachePolicy::kCA_CA_UC>::copy<
          int(SmallBatchLayout::kSlotMT) + 1 * 512>(ws_grf, mt_early[1]);

      dpas8_from_ring(G2[1], H_bf, B1);
      load_qk_ring_off(pl_q, std::integral_constant<int, 48>{}, B1);
      XE_BLOCK_1D_LOAD<512, XeLoadCachePolicy::kCA_CA_UC>::copy<
          int(SmallBatchLayout::kSlotMT) + 2 * 512>(ws_grf, mt_early[2]);
      XE_BLOCK_1D_LOAD<512, XeLoadCachePolicy::kCA_CA_UC>::copy<
          int(SmallBatchLayout::kSlotMT) + 3 * 512>(ws_grf, mt_early[3]);

      dpas8_from_ring(G2[2], H_bf, B0);
      load_kvnni_pair_off(pl_kv, std::integral_constant<int, 0>{}, B0);
      XE_BLOCK_1D_LOAD<512, XeLoadCachePolicy::kCA_CA_UC>::copy<
          int(SmallBatchLayout::kSlotMT) + 4 * 512>(ws_grf, mt_early[4]);
      XE_BLOCK_1D_LOAD<512, XeLoadCachePolicy::kCA_CA_UC>::copy<
          int(SmallBatchLayout::kSlotMT) + 5 * 512>(ws_grf, mt_early[5]);

      dpas8_from_ring(G2[3], H_bf, B1);
      load_kvnni_pair_off(pl_kv, std::integral_constant<int, 32>{}, B1);

      // Form V_adj = V - G1 * f1 via 24-inst VISA v_adj_pack_8x16 + scale G2 *=
      // f2
      CUTE_UNROLL
      for (int nb = 0; nb < 4; ++nb) {
        v_adj_pack_8x16(H_bf[nb], v_raw_all[nb], G1[nb], f1_vec[nb]);
        const float f2_v = f2_vec[nb];
        CUTE_UNROLL
        for (int r = 0; r < 8; ++r)
          G2[nb][r] *= f2_v;
      }

      // GEMM 3: U[8 x 64] = Vadj_bf[8 x 64] @ B_T[64 x 64] -> reuse G1[0..3]!
      DpasAtom::fma(G1[0], H_bf[0], bt_all[0]);
      XE_BLOCK_1D_LOAD<512, XeLoadCachePolicy::kCA_CA_UC>::copy<
          int(SmallBatchLayout::kSlotMT) + 6 * 512>(ws_grf, bt_all[0]);

      DpasAtom::fma(G1[1], H_bf[0], bt_all[1]);
      DpasAtom::fma(G1[1], H_bf[1], bt_all[2], G1[1]);
      XE_BLOCK_1D_LOAD<512, XeLoadCachePolicy::kCA_CA_UC>::copy<
          int(SmallBatchLayout::kSlotMT) + 7 * 512>(ws_grf, bt_all[1]);
      XE_BLOCK_1D_LOAD<512, XeLoadCachePolicy::kCA_CA_UC>::copy<
          int(SmallBatchLayout::kSlotMT) + 8 * 512>(ws_grf, bt_all[2]);

      DpasAtom::fma(G1[2], H_bf[0], bt_all[3]);
      DpasAtom::fma(G1[2], H_bf[1], bt_all[4], G1[2]);
      DpasAtom::fma(G1[2], H_bf[2], bt_all[5], G1[2]);
      XE_BLOCK_1D_LOAD<512, XeLoadCachePolicy::kCA_CA_UC>::copy<
          int(SmallBatchLayout::kSlotMT) + 9 * 512>(ws_grf, bt_all[3]);

      DpasAtom::fma(G1[3], H_bf[0], bt_all[6]);
      DpasAtom::fma(G1[3], H_bf[1], bt_all[7], G1[3]);
      DpasAtom::fma(G1[3], H_bf[2], bt_all[8], G1[3]);
      DpasAtom::fma(G1[3], H_bf[3], bt_all[9], G1[3]);

      // Pack U_bf -> H_bf[4..7] (for GEMM 4), scale G1 *= f3, pack Us_bf ->
      // H_bf[0..3] (for GEMM 5)
      CUTE_UNROLL
      for (int nb = 0; nb < 4; ++nb) {
        pack_8x16_to_dpas_a_rn(H_bf[4 + nb], G1[nb]);
      }
      CUTE_UNROLL
      for (int nb = 0; nb < 4; ++nb) {
        const float f3_v = f3_vec[nb];
        CUTE_UNROLL
        for (int r = 0; r < 8; ++r)
          G1[nb][r] *= f3_v;
      }
      CUTE_UNROLL
      for (int nb = 0; nb < 4; ++nb) {
        pack_8x16_to_dpas_a_rn(H_bf[nb], G1[nb]);
      }

      // GEMM 4: O = G2 * f2 + U_bf @ M^T (mt_early[0..5] + bt_all[0..3] ALL
      // resident in registers!)
      DpasAtom::fma(G2[0], H_bf[4 + 0], mt_early[0], G2[0]);

      DpasAtom::fma(G2[1], H_bf[4 + 0], mt_early[1], G2[1]);
      DpasAtom::fma(G2[1], H_bf[4 + 1], mt_early[2], G2[1]);

      DpasAtom::fma(G2[2], H_bf[4 + 0], mt_early[3], G2[2]);
      DpasAtom::fma(G2[2], H_bf[4 + 1], mt_early[4], G2[2]);
      DpasAtom::fma(G2[2], H_bf[4 + 2], mt_early[5], G2[2]);

      DpasAtom::fma(G2[3], H_bf[4 + 0], bt_all[0], G2[3]);
      DpasAtom::fma(G2[3], H_bf[4 + 1], bt_all[1], G2[3]);
      DpasAtom::fma(G2[3], H_bf[4 + 2], bt_all[2], G2[3]);
      DpasAtom::fma(G2[3], H_bf[4 + 3], bt_all[3], G2[3]);

      Vec4U32 o_pack[4];
      CUTE_UNROLL
      for (int nb = 0; nb < 4; ++nb) {
        pack_8x16_to_bf16x2(o_pack[nb], G2[nb]);
      }

      // GEMM 5: H = expGlast * H + Us_bf[8 x 64] @ K[64 x 128]
      auto store_o_nb = [&](int nb) {
        const int tok = nb * 16 + lane;
        if (c_len == kChunkSize || tok < c_len) {
          XE_STORE<Vec4U32, Vec4U32, XeStoreCachePolicy::kWB_WB_UC>::copy(
              o_pack[nb], *reinterpret_cast<Vec4U32 *>(
                              o_chunk + static_cast<int64_t>(tok) *
                                            p.num_v_heads * kHeadDim));
        }
      };

      auto dpas4_kvnni_pair = [&](int nb_base, Vec16U32 const B[4]) {
        DpasAtom::fma<0>(H_f[nb_base + 0], H_bf[0], B[0], H_f[nb_base + 0]);
        DpasAtom::fma<sizeof(DpasAtom::BVector)>(H_f[nb_base + 0], H_bf[1],
                                                 B[0], H_f[nb_base + 0]);
        DpasAtom::fma<0>(H_f[nb_base + 0], H_bf[2], B[1], H_f[nb_base + 0]);
        DpasAtom::fma<sizeof(DpasAtom::BVector)>(H_f[nb_base + 0], H_bf[3],
                                                 B[1], H_f[nb_base + 0]);
        DpasAtom::fma<0>(H_f[nb_base + 1], H_bf[0], B[2], H_f[nb_base + 1]);
        DpasAtom::fma<sizeof(DpasAtom::BVector)>(H_f[nb_base + 1], H_bf[1],
                                                 B[2], H_f[nb_base + 1]);
        DpasAtom::fma<0>(H_f[nb_base + 1], H_bf[2], B[3], H_f[nb_base + 1]);
        DpasAtom::fma<sizeof(DpasAtom::BVector)>(H_f[nb_base + 1], H_bf[3],
                                                 B[3], H_f[nb_base + 1]);
      };

      scale_vec8f32_simd32(H_f[0], exp_g_last);
      scale_vec8f32_simd32(H_f[1], exp_g_last);
      dpas4_kvnni_pair(0, B0);
      load_kvnni_pair_off(pl_kv, std::integral_constant<int, 64>{}, B0);
      store_o_nb(0);
      scale_vec8f32_simd32(H_f[2], exp_g_last);
      scale_vec8f32_simd32(H_f[3], exp_g_last);

      dpas4_kvnni_pair(2, B1);
      load_kvnni_pair_off(pl_kv, std::integral_constant<int, 96>{}, B1);
      store_o_nb(1);
      scale_vec8f32_simd32(H_f[4], exp_g_last);
      scale_vec8f32_simd32(H_f[5], exp_g_last);

      if (wc + 1 < cur_chunks) {
        const int next_bos = c_bos + kChunkSize;
        const int next_len =
            (eos - next_bos < kChunkSize) ? (eos - next_bos) : kChunkSize;
        const Bf16 *k_next =
            p.k +
            (static_cast<int64_t>(next_bos) * p.num_k_heads + hk) * kHeadDim;
        const Bf16 *q_next =
            p.q +
            (static_cast<int64_t>(next_bos) * p.num_k_heads + hk) * kHeadDim;
        const int tiles_per_sg = 8 / kSGsPerWG;
        CUTE_UNROLL
        for (int t = 0; t < tiles_per_sg; ++t) {
          const int tid = sg_id * tiles_per_sg + t;
          const int px = (tid & 3) * 64;
          const int py = (tid >> 2) * 32;
          prefetch_2d_bytes<32, 64>(k_next, kHeadDim * int(sizeof(Bf16)),
                                    next_len, qk_pitch_b, px, py);
          prefetch_2d_bytes<32, 64>(q_next, kHeadDim * int(sizeof(Bf16)),
                                    next_len, qk_pitch_b, px, py);
        }
        const uint8_t *ws_next = ws_slot + SmallBatchLayout::kSlotBytes;
        const size_t pf_base = static_cast<size_t>(sg_id) * 1536;
        if (pf_base < SmallBatchLayout::kSlotBytes) {
          XE_BLOCK_1D_LOAD<512>::prefetch(ws_next + pf_base);
          if (pf_base + 512 < SmallBatchLayout::kSlotBytes)
            XE_BLOCK_1D_LOAD<512>::prefetch(ws_next + pf_base + 512);
          if (pf_base + 1024 < SmallBatchLayout::kSlotBytes)
            XE_BLOCK_1D_LOAD<512>::prefetch(ws_next + pf_base + 1024);
        }
        const Bf16 *v_next =
            p.v +
            (static_cast<int64_t>(next_bos) * p.num_v_heads + hv) * kHeadDim;
        prefetch_2d_bytes<32, 16>(v_next, kHeadDim * int(sizeof(Bf16)),
                                  next_len, v_pitch_b, v_start * 2, 0);
        prefetch_2d_bytes<32, 16>(v_next, kHeadDim * int(sizeof(Bf16)),
                                  next_len, v_pitch_b, v_start * 2, 32);
      }

      dpas4_kvnni_pair(4, B0);
      store_o_nb(2);
      scale_vec8f32_simd32(H_f[6], exp_g_last);
      scale_vec8f32_simd32(H_f[7], exp_g_last);
      dpas4_kvnni_pair(6, B1);
      store_o_nb(3);

      if constexpr (Ckpt) {
        if (static_cast<int64_t>(chunk_idx) == ck_next) {
          // Only full chunks end on a checkpoint_every_n_tokens boundary.
          if (c_len == kChunkSize && ck_row < ck_end) {
            const int64_t ckpt_row_stride =
                static_cast<int64_t>(p.num_v_heads) * head_state_size;
            CkptT *ckpt_ptr = reinterpret_cast<CkptT *>(p.ckpt_state) +
                              static_cast<int64_t>(ck_row) * ckpt_row_stride +
                              static_cast<int64_t>(hv) * head_state_size +
                              static_cast<int64_t>(v_start) * kHeadDim;
            store_state_tile_8x128<CkptT>(ckpt_ptr, H_f);
          }
          ck_next += p.ckpt_stride;
          ++ck_row;
        }
      }
    }

    // Store updated H[8 x 128] to state_out.
    store_state_tile_8x128<StateT>(const_cast<StateT *>(S_out_base), H_f);
#endif
  }
};

template <int G = 3>
void launch_prefill_smallbatch_p1(sycl::queue &queue,
                                  SmallBatchParams const &p) {
  using K1 = GdnPrefillSmallBatchP1Kernel<G>;
  sycl::range<3> local(1, 1, K1::kWGSize);
  sycl::range<3> global(static_cast<size_t>(p.batch_size),
                        static_cast<size_t>(p.num_k_heads),
                        static_cast<size_t>(p.win_chunks));
  deepklox::nd_launch(queue, global * local, local, K1{p});
}

template <typename StateT, int G = 3, int VSplits = 2>
void launch_prefill_smallbatch_window(sycl::queue &queue,
                                      SmallBatchParams const &p) {
  launch_prefill_smallbatch_p1<G>(queue, p);
  {
    using K2 = GdnPrefillSmallBatchP2Kernel<StateT, VSplits>;
    sycl::range<3> local(1, 1, K2::kWGSize);
    sycl::range<3> global(static_cast<size_t>(p.batch_size),
                          static_cast<size_t>(p.num_v_heads),
                          static_cast<size_t>(VSplits));
    deepklox::nd_launch(queue, global * local, local, K2{p});
  }
}

// Defined in gdn_prefill_smallbatch_ckpt_xe3.cpp so the checkpointed P2
// instances compile in their own IGC device module.
void launch_prefill_smallbatch_p2_ckpt(sycl::queue &queue,
                                       SmallBatchCkptParams const &p,
                                       bool bf16_state, bool bf16_ckpt);

} // namespace deepklox::gdn::prefill_sb
