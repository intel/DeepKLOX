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
 *  \brief Unified multi-step DPAS GDN kernel for speculative Verify and MTP on
 * Xe3P.
 *
 *  192 GRF, 16 SGs x 8 V-rows = 128 V-rows per WG, K = V = 128.
 *  - IsVerify = false (MTP, Steps in {2, 3, 4, 8}): single state read, DPAS
 *    projection of [K, Q], recurrence, rank-T state writeback, coalesced O
 * store.
 *  - IsVerify = true (Verify, Steps in {4, 8}): replay of prior log entries,
 *    state writeback, replay log write, coalesced O store. A BF16 state folds
 *    the entries into the DPAS projection + small Gram and writes them back by
 *    fp32 rank-1 updates, rounding the state once at the store.
 *    An FP32 state applies them one by one to the loaded state before its
 *    tokens run, with the checkpoint loop's own arithmetic, so the replay
 *    reproduces the checkpoint after the accepted prefix bit for bit.
 *  - BF16 state uses native BF16 XE_DPAS_TT; FP32 state defaults to exact FP32
 *    BF16 state uses BF16 XE_DPAS_TT projection; FP32 state uses exact IEEE
 *    FP32 FMA projection.
 */

#include <cstdint>
#include <cstdlib>
#include <type_traits>

#include <sycl/sycl.hpp>

#include <cute/arch/copy_xe_2d.hpp>
#include <cute/arch/mma_xe.hpp>
#include <cute/atom/copy_traits_xe_load_store.hpp>
#include <cute/config.hpp>
#include <cute/util/sycl_vec.hpp>

#include "cutlass/bfloat16.h"
#include "cutlass/tfloat32.h"
#include "gdn/kernels/xe35_device_info.hpp"
#include "gdn/xe_3/v2/cute_ext/copy_xe_block.hpp"
#include "gdn/xe_3/v2/cute_ext/mma_xe_u32.hpp"
#include "gdn/xe_3/v2/cute_ext/reorder_xe_bf16.hpp"
#include "gdn/xe_3/v2/gdn_gate_math.hpp"
#include "register_policy.h"
#include "sycl_launch.h"

namespace deepklox::gdn::step_dpas {

namespace gate_math = deepklox::gdn::detail::gate_math;
using namespace deepklox::gdn::cute_ext;
using Bf16 = cutlass::bfloat16_t;
using DpasBf16 = cute::XE_DPAS_TT<8, float, Bf16>;
using DpasBf16A = DpasBf16::AVector;

static constexpr int kHeadDim = 128;
static constexpr int kSGSize = 16;
static constexpr int kSGsPerWG = 16;
static constexpr int kRowsPerSG = 8;
static constexpr int kWorkgroupSize = kSGsPerWG * kSGSize; // 256
/* The working set up to which the state stores write back into L2 rather than
 * bypass it: half the device's L2. */
static constexpr int64_t kWrL2WbDivisor = 2;

using gate_math::fast_expf;
using gate_math::fast_logf;
using gate_math::fast_sigmoid;
using gate_math::sg16_reduce_sum;

struct StepDpasParams {
  const Bf16 *q; // [B * Steps, Hk, 128]
  const Bf16 *k; // [B * Steps, Hk, 128]
  const Bf16 *v; // [B * Steps, Hv, 128]
  const void *a; // [B * Steps, Hv] bf16 (fused) or fp32 (precomputed/fp32-raw)
  const void *b; // [B * Steps, Hv] bf16 (fused) or fp32 (precomputed/fp32-raw)
  const float *A_log;   // [Hv] fp32 or nullptr (precomputed)
  const float *dt_bias; // [Hv] fp32 or nullptr (precomputed)
  void *state;          // [pool, Hv, 128, 128] bf16 or fp32
  const void *
      state_in; // optional separate read pool (MTP); nullptr => read from state
  int64_t state_stride;    // elements between pool slots
  int64_t state_in_stride; // elements between read-pool slots
  const int *slots;        // Verify: [B, Steps]; MTP: cache_indices [B]
  const int *out_slots;    // MTP: out_cache_indices [B] or nullptr
  float *log;              // Verify: [log_pool, >= 193*Hv] fp32 or nullptr
  int64_t log_stride;      // Verify: floats between log slots
  const int *log_slots;    // Verify: [B, Steps - 1] int32 or nullptr
  const int *num_replay;   // Verify: [B] int32 or nullptr
  const int *cu_seqlens;   // optional [B + 1] int32 varlen offsets; nullptr =>
                           // Steps per seq
  Bf16 *out;               // [total_tokens, Hv, 128]
  int num_k_heads;
  int num_v_heads;
  float q_scale;
  bool use_qk_l2norm;
  bool disable_state_update; // MTP only
};

template <typename StateT, bool IsVerify, int Steps, bool PrecomputedGates,
          bool Fp32RawGates, cute::XeLoadCachePolicy RdPolicy,
          cute::XeStoreCachePolicy WrPolicy>
struct GdnStepDpasKernel {
  static constexpr bool kStateBf16 = std::is_same_v<StateT, Bf16>;
  static constexpr int kMaxReplay = IsVerify ? (Steps - 1) : 0;
  // Verify replay: folded into the projection and the writeback (BF16 state),
  // or applied entry by entry to the loaded state (FP32 state, bit exact with
  // the checkpoints).
  static constexpr bool kFoldReplay = IsVerify && kStateBf16;
  static constexpr bool kSequentialReplay = IsVerify && !kStateBf16;

  static_assert(Steps >= 2 && Steps <= 8);
  static_assert(!IsVerify || (Steps == 4 || Steps == 8));

  // 64 B-aligned SLM layout (kSlmO aliases kSlmQ on BF16 DPAS since slm_q is
  // consumed before Barrier 2; exact FP32 reads slm_q in Step 6a so kSlmO uses
  // a separate slice).
  static constexpr bool kAliasOWithQ = kStateBf16;
  static constexpr size_t kSlmQOff = 0; // float [Steps][128] = 512*Steps B
  static constexpr size_t kSlmKOff = kSlmQOff + size_t(Steps) * 512;
  static constexpr size_t kSlmRKOff = kSlmKOff + size_t(Steps) * 512;
  static constexpr size_t kSlmRWOff = kSlmRKOff + size_t(kMaxReplay) * 512;
  static constexpr size_t kSlmUOff = kSlmRWOff + size_t(kMaxReplay) * 512;
  static constexpr size_t kSlmRawKOff = kSlmUOff + size_t(kMaxReplay) * 512;
  static constexpr size_t kSlmBOff = kSlmRawKOff + size_t(kMaxReplay) * 256;
  static constexpr size_t kSlmBBytes = kStateBf16 ? 4096 : 0;
  static constexpr size_t kSlmRawQkOff = kSlmBOff + kSlmBBytes;
  static constexpr size_t kSlmRawQkBytes = kStateBf16 ? size_t(Steps) * 512 : 0;
  static constexpr size_t kSlmMetaOff = kSlmRawQkOff + kSlmRawQkBytes; // 256 B
  static constexpr size_t kSlmRMetaOff = kSlmMetaOff + 256; // 256 B (Verify)
  static constexpr size_t kSlmGramOff = kSlmRMetaOff + (IsVerify ? 256 : 0);
  static constexpr size_t kSlmRGramOff = kSlmGramOff + 512;
  static constexpr size_t kSlmVOff = kSlmRGramOff + (IsVerify ? 512 : 0);
  static constexpr size_t kSlmOOff =
      kAliasOWithQ ? 0 : (kSlmVOff + size_t(Steps) * 256);
  static constexpr size_t kSlmBytes =
      kSlmVOff + size_t(Steps) * (kAliasOWithQ ? 256 : 512);

  StepDpasParams p;

  // maximum_registers<192> requires DPC++ 2026.4; older toolchains take 128.
#if defined(__INTEL_LLVM_COMPILER) && __INTEL_LLVM_COMPILER >= 20260400
  static constexpr int kGrf = 192;
#else
  static constexpr int kGrf = 128;
#endif

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    namespace syclex = sycl::ext::oneapi::experimental;
    return syclex::properties{syclex::sub_group_size<kSGSize>,
                              DEEPKLOX_GRF_PROP(kGrf),
                              syclex::work_group_scratch_size(kSlmBytes)};
  }

  void operator()(sycl::nd_item<3> item) const {
#ifdef __SYCL_DEVICE_ONLY__
    using namespace cute;
    auto sg = item.get_sub_group();
    const int seq = static_cast<int>(item.get_group(0));
    const int vh = static_cast<int>(item.get_group(1));
    const int sg_id = static_cast<int>(sg.get_group_linear_id());
    const int lane = static_cast<int>(sg.get_local_linear_id());

    const int num_v_heads = p.num_v_heads;
    const int kh = vh / (num_v_heads / p.num_k_heads);
    const int v_start = sg_id * kRowsPerSG;
    const int tok_base =
        (p.cu_seqlens != nullptr) ? p.cu_seqlens[seq] : (seq * Steps);
    const int raw_seq_len =
        (p.cu_seqlens != nullptr) ? (p.cu_seqlens[seq + 1] - tok_base) : Steps;
    if (raw_seq_len <= 0)
      return;
    const int seq_len = (raw_seq_len < Steps) ? raw_seq_len : Steps;
    // Verify: first entry of this sequence's slots and log_slots rows, int64
    // so the products cannot pass the int range at large batches.
    [[maybe_unused]] const int64_t slot_row = static_cast<int64_t>(seq) * Steps;
    [[maybe_unused]] const int64_t log_row =
        static_cast<int64_t>(seq) * kMaxReplay;

    // ---- 0. Uniform slot check BEFORE any barrier ----
    int in_slot = -1;
    int out_slot = -1;
    int raw_rep = 0;

    if constexpr (IsVerify) {
      in_slot = p.slots[slot_row];
      out_slot = in_slot;
      if (in_slot >= 0 && p.log != nullptr && p.log_slots != nullptr &&
          p.num_replay != nullptr) {
        raw_rep = p.num_replay[seq];
        if (raw_rep < 0)
          raw_rep = 0;
        if (raw_rep > kMaxReplay)
          raw_rep = kMaxReplay;
      }
    } else {
      in_slot = p.slots[seq];
      out_slot = (p.out_slots != nullptr) ? p.out_slots[seq] : in_slot;
    }

    // Pad-slot (-1) fast path: zero OUT[seq, 0..seq_len-1, hv, :], touch ZERO
    // state/log.
    if (in_slot < 0) {
      if (sg_id < seq_len) {
        using ZeroStore =
            XE_STORE<intel::vector_t<uint32_t, 4>, intel::vector_t<uint32_t, 4>,
                     XeStoreCachePolicy::kUC_WB_WB>;
        intel::vector_t<uint32_t, 4> z = {0u, 0u, 0u, 0u};
        const int64_t out_off =
            (static_cast<int64_t>(tok_base + sg_id) * num_v_heads + vh) *
                kHeadDim +
            lane * 8;
        ZeroStore::copy(z, *reinterpret_cast<intel::vector_t<uint32_t, 4> *>(
                               p.out + out_off));
      }
      return;
    }

    // SLM pointers
    auto *slm_base = deepklox::scratch_ptr<uint8_t>();
    auto *slm_q = reinterpret_cast<float *>(slm_base + kSlmQOff);
    auto *slm_o = reinterpret_cast<uint16_t *>(slm_base + kSlmOOff);
    auto *slm_k = reinterpret_cast<float *>(slm_base + kSlmKOff);
    auto *slm_rk = reinterpret_cast<float *>(slm_base + kSlmRKOff);
    auto *slm_rw = reinterpret_cast<float *>(slm_base + kSlmRWOff);
    auto *slm_u = reinterpret_cast<float *>(slm_base + kSlmUOff);
    auto *slm_raw_k = reinterpret_cast<uint16_t *>(slm_base + kSlmRawKOff);
    auto *slm_b_u32 = reinterpret_cast<uint32_t *>(slm_base + kSlmBOff);
    auto *slm_raw_qk_u32 = reinterpret_cast<uint32_t *>(slm_base + kSlmRawQkOff);
    auto *slm_meta = reinterpret_cast<float *>(slm_base + kSlmMetaOff);
    auto *slm_rmeta = reinterpret_cast<float *>(slm_base + kSlmRMetaOff);
    auto *slm_gram = reinterpret_cast<float *>(slm_base + kSlmGramOff);
    auto *slm_rgram = reinterpret_cast<float *>(slm_base + kSlmRGramOff);
    auto *slm_v = reinterpret_cast<uint16_t *>(slm_base + kSlmVOff);

    using Vec4U32 = intel::vector_t<uint32_t, 4>;
    using Vec8F32 = intel::vector_t<float, 8>;

    auto sg_reduce_sum = [&](float x) { return sg16_reduce_sum(sg, x); };

    // Inverse L2 norm of a row from its sum of squares sq and the sum of
    // squares of the row times 2^-96, sq_lo (both over the whole row). A sum
    // past the float range (row norm of about 2^64 or more) takes
    // 2^-96 rsqrt(sq_lo): the scaled row's norm stays in [2^-32, 2^35.5] up
    // to the bf16 maximum, so sq_lo neither overflows nor underflows, eps
    // 2^-192 is below the smallest float, and the squares the scaling sends
    // below it add nothing to a sum of 2^128 or more. The norm stays finite
    // and nonzero, as in the chunk form's rescaled pass; rows in range keep
    // the plain norm bit for bit. The inverse norm of a row past 2^126 is a
    // float denormal, which the FP32 operands take as is; the BF16 operands
    // take 2^-96 and the power of 2 of rsqrt(sq_lo) as two exact factors.
    // No branch: a cold rescaled pass at the replay load cost the bf16
    // verify step about 3%.
    constexpr float kNormDown = 0x1p-96f;
    auto row_inv_l2norm = [](float sq, float sq_lo) -> float {
      return sycl::isinf(sq) ? kNormDown * sycl::rsqrt(sq_lo)
                             : gate_math::inv_l2norm(sq);
    };

    // =========================================================================
    // PHASE 1 (PARALLEL):
    //   - SGs 0..Steps-1: load Q, K, V, a, b, A_log, dt_bias -> SLM
    //   - Verify SGs 8..8+n_rep-1: load replay (w_rep, raw_k_rep, alpha_rep) ->
    //   SLM
    // =========================================================================
    int my_log_slot = -1;
    Vec8F32 q_p1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    Vec8F32 k_p1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (sg_id < Steps) {
      if (sg_id < seq_len) {
        const int tok = tok_base + sg_id;
        const int64_t qk_off =
            (static_cast<int64_t>(tok) * p.num_k_heads + kh) * kHeadDim;
        const int64_t v_off =
            (static_cast<int64_t>(tok) * num_v_heads + vh) * kHeadDim;

        Vec4U32 q_raw, k_raw, v_raw;
        XE_BLOCK_1D_LOAD<256, XeLoadCachePolicy::kCA_CA_UC>::copy(p.q + qk_off,
                                                                  q_raw);
        XE_BLOCK_1D_LOAD<256, XeLoadCachePolicy::kCA_CA_UC>::copy(p.k + qk_off,
                                                                  k_raw);
        XE_BLOCK_1D_LOAD<256, XeLoadCachePolicy::kCA_CA_UC>::copy(p.v + v_off,
                                                                  v_raw);

        XE_SLM_BLOCK_STORE<256>::copy(slm_v + sg_id * kHeadDim, v_raw);

        if constexpr (IsVerify) {
          if (sg_id >= 1 && p.log != nullptr && p.log_slots != nullptr) {
            int slot = p.log_slots[log_row + (sg_id - 1)];
            CUTE_UNROLL
            for (int e = 0; e < kMaxReplay; ++e) {
              if (e < sg_id - 1 && p.log_slots[log_row + e] < 0) {
                slot = -1;
              }
            }
            my_log_slot = slot;
            if (my_log_slot >= 0) {
              XE_SLM_BLOCK_STORE<256>::copy(slm_raw_k + (sg_id - 1) * kHeadDim,
                                            k_raw);
            }
          }
          // Compute exact n_rep & any_ckpt ONCE on SG 0 (eliminates 224
          // redundant global loads/WG!)
          if (sg_id == 0 && lane == 0) {
            int valid_rep = 0;
            if (raw_rep > 0) {
              CUTE_UNROLL
              for (int e = 0; e < kMaxReplay; ++e) {
                if (e == valid_rep && e < raw_rep &&
                    p.log_slots[log_row + e] >= 0) {
                  ++valid_rep;
                }
              }
            }
            int ck = 0;
            CUTE_UNROLL
            for (int t = 1; t < Steps; ++t) {
              if (t < seq_len && p.slots[slot_row + t] >= 0)
                ck = 1;
            }
            slm_rmeta[17] = static_cast<float>(valid_rep);
            slm_rmeta[18] = static_cast<float>(ck);
          }
        }

        unpack_bf16_256b_to_row_f32(q_p1, q_raw);
        unpack_bf16_256b_to_row_f32(k_p1, k_raw);

        float inv_q = p.q_scale;
        float inv_k = 1.0f;
        float down_q = 1.0f, down_k = 1.0f, up_q = p.q_scale, up_k = 1.0f;
        if (p.use_qk_l2norm) {
          float sq_q = 0.0f, sq_k = 0.0f, lo_q = 0.0f, lo_k = 0.0f;
          CUTE_UNROLL
          for (int c = 0; c < 8; ++c) {
            sq_q = sycl::fma(q_p1[c], q_p1[c], sq_q);
            sq_k = sycl::fma(k_p1[c], k_p1[c], sq_k);
            const float qs = q_p1[c] * kNormDown, ks = k_p1[c] * kNormDown;
            lo_q = sycl::fma(qs, qs, lo_q);
            lo_k = sycl::fma(ks, ks, lo_k);
          }
          sq_q = sg_reduce_sum(sq_q);
          sq_k = sg_reduce_sum(sq_k);
          lo_q = sg_reduce_sum(lo_q);
          lo_k = sg_reduce_sum(lo_k);
          inv_q = row_inv_l2norm(sq_q, lo_q) * p.q_scale;
          inv_k = row_inv_l2norm(sq_k, lo_k);
          if constexpr (kStateBf16) {
            // Rows past the float range: the BF16 operands take 2^-96 and the
            // power of 2 of rsqrt(sq_lo) as two factors, since their product
            // (the row's inverse norm) can be denormal.
            down_q = sycl::isinf(sq_q) ? kNormDown : 1.0f;
            down_k = sycl::isinf(sq_k) ? kNormDown : 1.0f;
            up_q = sycl::isinf(sq_q) ? sycl::rsqrt(lo_q) * p.q_scale : inv_q;
            up_k = sycl::isinf(sq_k) ? sycl::rsqrt(lo_k) : inv_k;
          }
        }
        if constexpr (kStateBf16) {
          // Pure power-of-2 pre-scale shifts only exponents (zero BF16 mantissa
          // rounding) while keeping DPAS operands O(1); apply the [1, 2)
          // residual scale in FP32 after DPAS to preserve exact cancellation.
          auto pow2_scale = [](float s) -> float {
            const uint32_t u = sycl::bit_cast<uint32_t>(s) & 0x7F800000u;
            return (u == 0u || u == 0x7F800000u) ? 1.0f
                                                 : sycl::bit_cast<float>(u);
          };
          const float p2_k = pow2_scale(up_k);
          const float p2_q = pow2_scale(up_q);
          Vec4U32 k_p2, q_p2;
          CUTE_UNROLL
          for (int i = 0; i < 4; ++i) {
            const float lk =
                sycl::bit_cast<float>((k_raw[i] & 0xFFFFu) << 16) * down_k *
                p2_k;
            const float hk =
                sycl::bit_cast<float>(k_raw[i] & 0xFFFF0000u) * down_k *
                p2_k;
            k_p2[i] = pack_pair_f32_to_bf16x2(lk, hk);
            const float lq =
                sycl::bit_cast<float>((q_raw[i] & 0xFFFFu) << 16) * down_q *
                p2_q;
            const float hq =
                sycl::bit_cast<float>(q_raw[i] & 0xFFFF0000u) * down_q *
                p2_q;
            q_p2[i] = pack_pair_f32_to_bf16x2(lq, hq);
          }
          XE_SLM_BLOCK_STORE<256>::copy(slm_raw_qk_u32 + sg_id * 64, k_p2);
          XE_SLM_BLOCK_STORE<256>::copy(slm_raw_qk_u32 + (Steps + sg_id) * 64,
                                        q_p2);
          if (lane == 0) {
            slm_meta[32 + sg_id] = up_k / p2_k;
            slm_meta[32 + Steps + sg_id] = up_q / p2_q;
          }
        }
        CUTE_UNROLL
        for (int c = 0; c < 8; ++c) {
          q_p1[c] *= inv_q;
          k_p1[c] *= inv_k;
        }

        XE_SLM_BLOCK_STORE<512>::copy(slm_q + sg_id * kHeadDim, q_p1);
        XE_SLM_BLOCK_STORE<512>::copy(slm_k + sg_id * kHeadDim, k_p1);

        if (lane == 0) {
          const int64_t g_idx = static_cast<int64_t>(tok) * num_v_heads + vh;
          float g_log, beta_val, alpha_val;
          if constexpr (PrecomputedGates) {
            alpha_val =
                sycl::fmax(static_cast<const float *>(p.a)[g_idx], 1e-30f);
            g_log = fast_logf(alpha_val);
            beta_val = static_cast<const float *>(p.b)[g_idx];
          } else {
            float a_val, b_val;
            if constexpr (Fp32RawGates) {
              a_val = static_cast<const float *>(p.a)[g_idx];
              b_val = static_cast<const float *>(p.b)[g_idx];
            } else {
              a_val = static_cast<float>(static_cast<const Bf16 *>(p.a)[g_idx]);
              b_val = static_cast<float>(static_cast<const Bf16 *>(p.b)[g_idx]);
            }
            const float a_neg = gate_math::decay_rate(p.A_log[vh]);
            const float dt_b = p.dt_bias[vh];
            const float x = a_val + dt_b;
            const float sp = gate_math::act_softplus(x);
            g_log = sp * a_neg;
            alpha_val = fast_expf(g_log);
            beta_val = fast_sigmoid(b_val);
          }
          slm_meta[sg_id * 4 + 0] = g_log;
          slm_meta[sg_id * 4 + 1] = beta_val;
          slm_meta[sg_id * 4 + 2] = 0.0f;
          slm_meta[sg_id * 4 + 3] = alpha_val;
        }
      } else {
        // Varlen tail padding token (seq_len <= sg_id < Steps): identity step
        // (alpha=1, beta=0).
        const Vec4U32 z4 = {0u, 0u, 0u, 0u};
        *reinterpret_cast<Vec4U32 *>(slm_v + sg_id * kHeadDim + lane * 8) = z4;
        *reinterpret_cast<Vec8F32 *>(slm_q + sg_id * kHeadDim + lane * 8) =
            q_p1;
        *reinterpret_cast<Vec8F32 *>(slm_k + sg_id * kHeadDim + lane * 8) =
            k_p1;
        if constexpr (kStateBf16) {
          XE_SLM_BLOCK_STORE<256>::copy(slm_raw_qk_u32 + sg_id * 64, z4);
          XE_SLM_BLOCK_STORE<256>::copy(slm_raw_qk_u32 + (Steps + sg_id) * 64,
                                        z4);
        }
        if (lane == 0) {
          slm_meta[sg_id * 4 + 0] = 0.0f;
          slm_meta[sg_id * 4 + 1] = 0.0f;
          slm_meta[sg_id * 4 + 2] = 0.0f;
          slm_meta[sg_id * 4 + 3] = 1.0f;
          if constexpr (kStateBf16) {
            slm_meta[32 + sg_id] = 0.0f;
            slm_meta[32 + Steps + sg_id] = 0.0f;
          }
        }
      }
    } else if constexpr (IsVerify) {
      const int rep_idx = sg_id - 8;
      if (rep_idx >= 0 && rep_idx < raw_rep) {
        const int rslot = p.log_slots[log_row + rep_idx];
        if (rslot >= 0) {
          const float *ent = p.log + static_cast<int64_t>(rslot) * p.log_stride;
          // 1) w_rep[vh, 0..127] fp32 via 1D 512 B block load + 1D 512 B SLM
          // store!
          Vec8F32 w_rep;
          XE_BLOCK_1D_LOAD<512, XeLoadCachePolicy::kCA_CA_UC>::copy(
              ent + static_cast<int64_t>(vh) * kHeadDim, w_rep);
          XE_SLM_BLOCK_STORE<512>::copy(slm_rw + rep_idx * kHeadDim, w_rep);

          // 2) raw_k_rep[vh, 0..127] bf16 via 1D 256 B block load + 8-mov
          // unpack + 1D 512 B SLM store!
          const auto *k_ent =
              reinterpret_cast<const Bf16 *>(
                  ent + static_cast<int64_t>(num_v_heads) * kHeadDim) +
              static_cast<int64_t>(vh) * kHeadDim;
          Vec4U32 rk_raw;
          XE_BLOCK_1D_LOAD<256, XeLoadCachePolicy::kCA_CA_UC>::copy(k_ent,
                                                                    rk_raw);
          Vec8F32 rk_f;
          unpack_bf16_256b_to_row_f32(rk_f, rk_raw);
          if (p.use_qk_l2norm) {
            // The same norm as the token's key in Phase 1.
            float sq = 0.0f, sq_lo = 0.0f;
            CUTE_UNROLL
            for (int c = 0; c < 8; ++c) {
              sq = sycl::fma(rk_f[c], rk_f[c], sq);
              const float xs = rk_f[c] * kNormDown;
              sq_lo = sycl::fma(xs, xs, sq_lo);
            }
            const float inv_n =
                row_inv_l2norm(sg_reduce_sum(sq), sg_reduce_sum(sq_lo));
            CUTE_UNROLL
            for (int c = 0; c < 8; ++c)
              rk_f[c] *= inv_n;
          }
          XE_SLM_BLOCK_STORE<512>::copy(slm_rk + rep_idx * kHeadDim, rk_f);

          // 3) alpha_rep[vh] fp32 at float offset num_v_heads * 192 + vh
          if (lane == 0) {
            slm_rmeta[rep_idx] =
                ent[static_cast<int64_t>(num_v_heads) * 192 + vh];
          }
        }
      }
    }

    // Barrier 1 (local_space only — zero UGM fence!)
    item.barrier(sycl::access::fence_space::local_space);

    const int n_rep = IsVerify ? static_cast<int>(slm_rmeta[17]) : 0;
    // The entries the projection and the writeback fold in. An FP32 state
    // applies its entries to the loaded state instead (after Barrier 2).
    const int n_fold = kFoldReplay ? n_rep : 0;
    const bool any_ckpt_flag = IsVerify ? (slm_rmeta[18] != 0.0f) : false;

    // =========================================================================
    // PHASE 2 (PARALLEL):
    //   - SGs 0..Steps-1: prefix-sum decays, Gram A_kk/A_qk (+ Verify
    //   R_kk/R_qk)
    //   - SGs 8..15:      pack DPAS B-tiles [K_0..K_{Steps-1},
    //   Q_0..Q_{Steps-1}] -> SLM
    // =========================================================================
    if (sg_id < Steps) {
      float g_tok[Steps];
      CUTE_UNROLL
      for (int m = 0; m < Steps; ++m)
        g_tok[m] = slm_meta[m * 4 + 0];
      float g_cur = g_tok[0];
      CUTE_UNROLL
      for (int m = 1; m < Steps; ++m) {
        if (m <= sg_id)
          g_cur += g_tok[m];
      }
      const float exp_g_cur = fast_expf(g_cur);

      float alpha_tot = 1.0f;
      float gamma_r[kMaxReplay > 0 ? kMaxReplay : 1];
      if constexpr (IsVerify) {
        if (n_fold > 0) {
          float suffix = 1.0f;
          for (int r = n_fold - 1; r >= 0; --r) {
            gamma_r[r] = suffix;
            suffix *= slm_rmeta[r];
          }
          alpha_tot = suffix;
        }
        if (sg_id == 0 && lane == 0) {
          for (int r = 0; r < n_fold; ++r)
            slm_rmeta[8 + r] = gamma_r[r];
          slm_rmeta[16] = alpha_tot;
        }
        if (lane == 0) {
          slm_meta[sg_id * 4 + 2] = exp_g_cur * alpha_tot;
        }
      } else {
        if (lane == 0) {
          slm_meta[sg_id * 4 + 2] = exp_g_cur;
          float tail_sum = 0.0f;
          CUTE_UNROLL
          for (int m = 1; m < Steps; ++m) {
            if (m > sg_id)
              tail_sum += g_tok[m];
          }
          slm_meta[sg_id * 4 + 3] = fast_expf(sycl::fmin(tail_sum, 0.0f));
        }
      }

      // Intra-step Gram row t = sg_id
      float akk_row[8] = {0.0f};
      float aqk_row[8] = {0.0f};
      CUTE_UNROLL
      for (int j = 0; j < Steps; ++j) {
        if (j <= sg_id) {
          Vec8F32 kj;
          XE_SLM_BLOCK_LOAD<512>::copy(slm_k + j * kHeadDim, kj);
          float dk = 0.0f, dq = 0.0f;
          CUTE_UNROLL
          for (int c = 0; c < 8; ++c) {
            dk = sycl::fma(k_p1[c], kj[c], dk);
            dq = sycl::fma(q_p1[c], kj[c], dq);
          }
          dk = sg_reduce_sum(dk);
          dq = sg_reduce_sum(dq);
          float diff_sum = 0.0f;
          CUTE_UNROLL
          for (int m = 1; m < Steps; ++m) {
            if (m > j && m <= sg_id)
              diff_sum += g_tok[m];
          }
          const float d_tj = fast_expf(sycl::fmin(diff_sum, 0.0f));
          akk_row[j] = d_tj * dk;
          aqk_row[j] = d_tj * dq;
        }
      }
      if (lane == 0) {
        CUTE_UNROLL
        for (int j = 0; j < 8; ++j) {
          slm_gram[sg_id * 16 + j] = akk_row[j];
          slm_gram[sg_id * 16 + 8 + j] = aqk_row[j];
        }
      }

      // Verify replay cross-Gram row t = sg_id
      if constexpr (IsVerify) {
        if (n_fold > 0) {
          float rkk_row[8] = {0.0f};
          float rqk_row[8] = {0.0f};
          for (int r = 0; r < n_fold; ++r) {
            Vec8F32 kr;
            XE_SLM_BLOCK_LOAD<512>::copy(slm_rk + r * kHeadDim, kr);
            float dk = 0.0f, dq = 0.0f;
            CUTE_UNROLL
            for (int c = 0; c < 8; ++c) {
              dk = sycl::fma(k_p1[c], kr[c], dk);
              dq = sycl::fma(q_p1[c], kr[c], dq);
            }
            dk = sg_reduce_sum(dk);
            dq = sg_reduce_sum(dq);
            const float factor = exp_g_cur * gamma_r[r];
            rkk_row[r] = factor * dk;
            rqk_row[r] = factor * dq;
          }
          if (lane == 0) {
            CUTE_UNROLL
            for (int r = 0; r < 8; ++r) {
              slm_rgram[sg_id * 16 + r] = rkk_row[r];
              slm_rgram[sg_id * 16 + 8 + r] = rqk_row[r];
            }
          }
        }
      }
    } else if (sg_id >= 8) {
      // SGs 8..15 pack kt = sg_id - 8 in parallel: lane n in [0..15] packs
      // column n using 1 coalesced 32 B/lane (512 B/SG) SLM vector store per
      // tile!
      const int kt = sg_id - 8;
      if constexpr (kStateBf16) {
        intel::vector_t<uint32_t, 8> b_pack = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        if (lane < 2 * Steps) {
          b_pack = *reinterpret_cast<const intel::vector_t<uint32_t, 8> *>(
              slm_raw_qk_u32 + lane * 64 + kt * 8);
        }
        *reinterpret_cast<intel::vector_t<uint32_t, 8> *>(slm_b_u32 + kt * 128 +
                                                          lane * 8) = b_pack;
      }
    }

    // ---- Issue ALL 1D 512 B block State DRAM reads NOW (BEFORE Barrier 2!)
    // ---- Issue 1D state read before the prolog barrier to overlap memory
    // latency.
    //   BF16: 4 x 512 B block loads (2 rows per 512 B block, s_blk[p][0..3]=row
    //   2p, [4..7]=row 2p+1) FP32: 8 x 512 B block loads (1 row per 512 B
    //   block, s_raw[r][c] = col 16*c + lane)
    const int64_t head_state_size = static_cast<int64_t>(kHeadDim) * kHeadDim;
    const StateT *const S_write_head =
        reinterpret_cast<const StateT *>(p.state) +
        static_cast<int64_t>(in_slot) * p.state_stride +
        static_cast<int64_t>(vh) * head_state_size +
        static_cast<int64_t>(v_start) * kHeadDim;
    const StateT *const S_read_head =
        (p.state_in == nullptr)
            ? S_write_head
            : reinterpret_cast<const StateT *>(p.state_in) +
                  static_cast<int64_t>(in_slot) * p.state_in_stride +
                  static_cast<int64_t>(vh) * head_state_size +
                  static_cast<int64_t>(v_start) * kHeadDim;

    using CVec = intel::vector_t<float, 8>;
    using Vec8U32 = intel::vector_t<uint32_t, 8>;

    Vec8U32 s_bf16_blk[kStateBf16 ? 4 : 1];
    Vec8F32 s_fp32_row[kStateBf16 ? 1 : 8];

    if constexpr (kStateBf16) {
      const auto *base_b = reinterpret_cast<const uint8_t *>(S_read_head);
      CUTE_UNROLL
      for (int p_i = 0; p_i < 4; ++p_i) {
        XE_BLOCK_1D_LOAD<512, RdPolicy>::copy(
            base_b + static_cast<int64_t>(p_i) * 512, s_bf16_blk[p_i]);
      }
    } else {
      const auto *base_b = reinterpret_cast<const uint8_t *>(S_read_head);
      CUTE_UNROLL
      for (int r = 0; r < 8; ++r) {
        XE_BLOCK_1D_LOAD<512, RdPolicy>::copy(
            base_b + static_cast<int64_t>(r) * 512, s_fp32_row[r]);
      }
    }

    // Barrier 2 (local_space only — overlaps ALL 4/8 512 B state DRAM reads!)
    item.barrier(sycl::access::fence_space::local_space);

    // FP32 Verify replay: entry r decays the loaded state and adds w_r k_r^T,
    // the operations and the order of the checkpoint loop in 6c, so the state
    // the tokens start from equals the checkpoint after the accepted prefix
    // bit for bit.
    if constexpr (kSequentialReplay) {
#pragma nounroll
      for (int rep = 0; rep < n_rep; ++rep) {
        const float a_r = slm_rmeta[rep];
        CUTE_UNROLL
        for (int r = 0; r < 8; ++r) {
          CUTE_UNROLL
          for (int c = 0; c < 8; ++c)
            s_fp32_row[r][c] *= a_r;
        }
        Vec8F32 k_vec;
        XE_SLM_BLOCK_LOAD<512>::copy(slm_rk + rep * kHeadDim, k_vec);
        CUTE_UNROLL
        for (int r = 0; r < 8; ++r) {
          const float w_r = slm_rw[rep * kHeadDim + v_start + r];
          CUTE_UNROLL
          for (int c = 0; c < 8; ++c) {
            s_fp32_row[r][c] = sycl::fma(w_r, k_vec[c], s_fp32_row[r][c]);
          }
        }
      }
    }

    // =========================================================================
    // 6a. 2xDPAS PROJECTION: C[8 x 16] = S_init[8 x 128] @ [K, Q]
    // =========================================================================
    CVec acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (kStateBf16) {
      // s_bf16_blk[p][c] = Row 2p cols [32*c .. 32*c+31] (lanes 0..7 = kt 2c,
      // lanes 8..15 = kt 2c+1) s_bf16_blk[p][4+c] = Row 2p+1 cols [32*c ..
      // 32*c+31]
      CUTE_UNROLL
      for (int c = 0; c < 4; ++c) {
        Vec4U32 a_even, a_odd;
        CUTE_UNROLL
        for (int p_i = 0; p_i < 4; ++p_i) {
          const uint32_t ev = s_bf16_blk[p_i][c];
          const uint32_t od = s_bf16_blk[p_i][4 + c];
          const uint32_t od_x = sycl::permute_group_by_xor(sg, od, 8u);
          const uint32_t ev_x = sycl::permute_group_by_xor(sg, ev, 8u);
          a_even[p_i] = (lane < 8) ? ev : od_x;
          a_odd[p_i] = (lane < 8) ? ev_x : od;
        }
        const auto b0 = *reinterpret_cast<const Vec8U32 *>(
            slm_b_u32 + (2 * c + 0) * 128 + lane * 8);
        const auto b1 = *reinterpret_cast<const Vec8U32 *>(
            slm_b_u32 + (2 * c + 1) * 128 + lane * 8);
        if (c == 0) {
          XE_DPAS_TT_BF16_U32A::fma(acc, a_even, b0);
        } else {
          XE_DPAS_TT_BF16_U32A::fma(acc, a_even, b0, acc);
        }
        XE_DPAS_TT_BF16_U32A::fma(acc, a_odd, b1, acc);
      }
      const float proj_scale = (lane < 2 * Steps) ? slm_meta[32 + lane] : 0.0f;
      CUTE_UNROLL
      for (int r = 0; r < 8; ++r)
        acc[r] *= proj_scale;
    } else {
      // Exact IEEE FP32 FMA projection.
      CUTE_UNROLL
      for (int t = 0; t < Steps; ++t) {
        Vec8F32 kv, qv;
        XE_SLM_BLOCK_LOAD<512>::copy(slm_k + t * kHeadDim, kv);
        XE_SLM_BLOCK_LOAD<512>::copy(slm_q + t * kHeadDim, qv);
        CUTE_UNROLL
        for (int r = 0; r < 8; ++r) {
          float dk = 0.0f, dq = 0.0f;
          CUTE_UNROLL
          for (int c = 0; c < 8; ++c) {
            dk = sycl::fma(s_fp32_row[r][c], kv[c], dk);
            dq = sycl::fma(s_fp32_row[r][c], qv[c], dq);
          }
          dk = sg_reduce_sum(dk);
          dq = sg_reduce_sum(dq);
          if (lane == t)
            acc[r] = dk;
          if (lane == Steps + t)
            acc[r] = dq;
        }
      }
    }

    // =========================================================================
    // 6b. EXACT FP32 8-ROW RECURRENCE (+ VERIFY LINEAR REPLAY FOLDING)
    //     Lane m = (lane & 7) owns V-row m of this SG's 8 rows!
    // =========================================================================
    const int my_row = lane & 7;
    float exp_g_vec[Steps];
    float beta_vec[Steps];
    float tail_or_alpha[Steps];
    CUTE_UNROLL
    for (int t = 0; t < Steps; ++t) {
      beta_vec[t] = slm_meta[t * 4 + 1];
      exp_g_vec[t] = slm_meta[t * 4 + 2];
      tail_or_alpha[t] = slm_meta[t * 4 + 3];
    }

    float u_row[Steps];
    float o_row[Steps];
    CUTE_UNROLL
    for (int t = 0; t < Steps; ++t) {
      float ck = 0.0f, cq = 0.0f;
      CUTE_UNROLL
      for (int m = 0; m < 8; ++m) {
        const float bk = sycl::group_broadcast(sg, acc[m], t);
        const float bq = sycl::group_broadcast(sg, acc[m], Steps + t);
        if (my_row == m) {
          ck = bk;
          cq = bq;
        }
      }
      u_row[t] = ck * exp_g_vec[t];
      o_row[t] = cq * exp_g_vec[t];
    }

    // Load intra-step Gram [Steps x 16] once from SLM into registers.
    // Lane l in [0..15] holds column l of row t: lanes 0..7 = A_kk[t, 0..7],
    // lanes 8..15 = A_qk[t, 0..7].
    float gram_row[Steps];
    CUTE_UNROLL
    for (int t = 0; t < Steps; ++t)
      gram_row[t] = slm_gram[t * 16 + lane];

    // Verify linear replay folding contribution (compile-time unrolled r ->
    // ZERO r[a0.0] shuffles!)
    if constexpr (IsVerify) {
      if (n_fold > 0) {
        float rgram_row[Steps];
        CUTE_UNROLL
        for (int t = 0; t < Steps; ++t)
          rgram_row[t] = slm_rgram[t * 16 + lane];
        CUTE_UNROLL
        for (int r = 0; r < kMaxReplay; ++r) {
          if (r < n_fold) {
            const float rw_m = slm_rw[r * kHeadDim + v_start + my_row];
            CUTE_UNROLL
            for (int t = 0; t < Steps; ++t) {
              const float rkk = sycl::group_broadcast(sg, rgram_row[t], r);
              const float rqk = sycl::group_broadcast(sg, rgram_row[t], 8 + r);
              u_row[t] = sycl::fma(rw_m, rkk, u_row[t]);
              o_row[t] = sycl::fma(rw_m, rqk, o_row[t]);
            }
          }
        }
      }
    }

    // Lower-triangular T-step solve for w_t and o_t (using register-cached
    // gram_row!)
    CUTE_UNROLL
    for (int t = 0; t < Steps; ++t) {
      float pred = u_row[t];
      CUTE_UNROLL
      for (int j = 0; j < t; ++j) {
        pred = sycl::fma(u_row[j], sycl::group_broadcast(sg, gram_row[t], j),
                         pred);
      }
      const uint16_t v_bits = slm_v[t * kHeadDim + v_start + my_row];
      const float v_m =
          sycl::bit_cast<float>(static_cast<uint32_t>(v_bits) << 16);
      u_row[t] = beta_vec[t] * (v_m - pred);
    }

    CUTE_UNROLL
    for (int j = 0; j < Steps; ++j) {
      CUTE_UNROLL
      for (int t = j; t < Steps; ++t) {
        o_row[t] = sycl::fma(
            u_row[j], sycl::group_broadcast(sg, gram_row[t], 8 + j), o_row[t]);
      }
    }

    // Stage BF16 OUT[0..Steps-1] -> kSlmO (+ Verify FP32 w_1..w_{T-1} -> kSlmU)
    if (lane < 8) {
      CUTE_UNROLL
      for (int t = 0; t < Steps; ++t) {
        slm_o[t * kHeadDim + v_start + lane] =
            sycl::bit_cast<uint16_t>(Bf16(o_row[t]));
      }
      if constexpr (IsVerify) {
        CUTE_UNROLL
        for (int t = 1; t < Steps; ++t) {
          slm_u[(t - 1) * kHeadDim + v_start + lane] = u_row[t];
        }
      }
    }

    if constexpr (!IsVerify) {
      CUTE_UNROLL
      for (int t = 0; t < Steps - 1; ++t)
        u_row[t] *= tail_or_alpha[t];
    }

    // =========================================================================
    // 6c. EXACT FP32 STATE COMMIT — 100% ZERO-SHUFFLE 1D 512 B BLOCK STORES!
    // =========================================================================
    const bool do_state_write =
        IsVerify || (!p.disable_state_update && out_slot >= 0);
    if (do_state_write) {
      const float alpha_tot = IsVerify ? ((n_fold > 0) ? slm_rmeta[16] : 1.0f)
                                       : exp_g_vec[Steps - 1];
      const float decay_scale =
          IsVerify ? (tail_or_alpha[0] * alpha_tot) : alpha_tot;

      // For Verify, broadcast only w0[8] (t=0); optional checkpoints read w_t
      // from slm_u and alpha_t from slm_meta.
      float w0[8];
      CUTE_UNROLL
      for (int r = 0; r < 8; ++r) {
        w0[r] = sycl::group_broadcast(sg, u_row[0], r);
      }

      uint8_t *dst_base_0 = reinterpret_cast<uint8_t *>(
          reinterpret_cast<StateT *>(p.state) +
          static_cast<int64_t>(IsVerify ? in_slot : out_slot) * p.state_stride +
          static_cast<int64_t>(vh) * head_state_size +
          static_cast<int64_t>(v_start) * kHeadDim);

      if constexpr (kStateBf16) {
        const bool any_ckpt = any_ckpt_flag;

        Vec8F32 st_t[8];
        auto unpack_state_scaled = [&]() {
          CUTE_UNROLL
          for (int p_i = 0; p_i < 4; ++p_i) {
            Vec8F32 r0, r1;
            unpack_bf16_512b_to_2rows_f32(r0, r1, s_bf16_blk[p_i]);
            CUTE_UNROLL
            for (int nb = 0; nb < 8; ++nb) {
              st_t[nb][2 * p_i + 0] = r0[nb] * decay_scale;
              st_t[nb][2 * p_i + 1] = r1[nb] * decay_scale;
            }
          }
        };

        auto pack_and_store_all = [&](uint8_t *dst_b) {
          Vec8U32 out_blk[2];
          CUTE_UNROLL
          for (int p_i = 0; p_i < 4; ++p_i) {
            Vec8F32 r0, r1;
            CUTE_UNROLL
            for (int nb = 0; nb < 8; ++nb) {
              r0[nb] = st_t[nb][2 * p_i + 0];
              r1[nb] = st_t[nb][2 * p_i + 1];
            }
            auto &cur = out_blk[p_i & 1];
            pack_2rows_f32_to_bf16_512b(cur, r0, r1);
            XE_BLOCK_1D_STORE<512, WrPolicy>::copy(
                dst_b + static_cast<int64_t>(p_i) * 512, cur);
          }
        };

        auto add_rank1_bf16 = [&](const float *k_slm, float const(&w8)[8]) {
          Vec8F32 k_vec;
          XE_SLM_BLOCK_LOAD<512>::copy(k_slm, k_vec);
          CUTE_UNROLL
          for (int nb = 0; nb < 8; ++nb) {
            CUTE_UNROLL
            for (int r = 0; r < 8; ++r) {
              st_t[nb][r] = sycl::fma(w8[r], k_vec[nb], st_t[nb][r]);
            }
          }
        };

        // MTP only: verify updates its fp32-normalized keys by rank-1 FMAs.
        auto apply_bf16_dpas_update = [&](Vec8F32 const &w_mat, int total_k,
                                          auto &&k_ptr_fn) {
          // w = hi + lo, both bf16, so the update keeps 16 bits of w and not 8:
          // hi is w's upper word (exact), lo = w - hi rounded to nearest.
          DpasBf16A A_w, A_w_lo;
          pack_8x16_to_dpas_a(A_w, w_mat);
          Vec8F32 w_lo;
          CUTE_UNROLL
          for (int r = 0; r < 8; ++r) {
            w_lo[r] = w_mat[r] -
                      sycl::bit_cast<float>(sycl::bit_cast<uint32_t>(w_mat[r]) &
                                            0xFFFF0000u);
          }
          pack_8x16_to_dpas_a_rn(A_w_lo, w_lo);
          Vec4U32 B_k[8];
          CUTE_UNROLL
          for (int nb = 0; nb < 8; ++nb)
            B_k[nb] = {0u, 0u, 0u, 0u};
          constexpr int kMaxPairs = (Steps + 1) / 2;
          CUTE_UNROLL
          for (int p_k = 0; p_k < kMaxPairs; ++p_k) {
            const int k0 = 2 * p_k;
            const int k1 = k0 + 1;
            if (k0 < total_k) {
              Vec8F32 kv0, kv1;
              XE_SLM_BLOCK_LOAD<512>::copy(k_ptr_fn(k0), kv0);
              if (k1 < total_k) {
                XE_SLM_BLOCK_LOAD<512>::copy(k_ptr_fn(k1), kv1);
              } else {
                kv1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
              }
              // The SLM k rows are raw k times its norm factor in fp32. With
              // the factor's [1, 2) residual divided out they are raw k times
              // a power of two, which the bf16 pack holds exactly; the residual
              // goes into w (fp32) instead. A padded token has a zero residual
              // and zero k.
              const float res0 = slm_meta[32 + k0];
              const float res1 = (k1 < total_k) ? slm_meta[32 + k1] : 0.0f;
              const float c0 = (res0 > 0.0f) ? (1.0f / res0) : 0.0f;
              const float c1 = (res1 > 0.0f) ? (1.0f / res1) : 0.0f;
              CUTE_UNROLL
              for (int nb = 0; nb < 8; ++nb) {
                kv0[nb] *= c0;
                kv1[nb] *= c1;
              }
              CUTE_UNROLL
              for (int nb = 0; nb < 8; ++nb) {
                B_k[nb][p_k] = pack_pair_f32_to_bf16x2(kv0[nb], kv1[nb]);
              }
            }
          }
          unpack_state_scaled();
          CUTE_UNROLL
          for (int nb = 0; nb < 8; ++nb) {
            Vec8U32 b8 = {B_k[nb][0], B_k[nb][1], B_k[nb][2], B_k[nb][3],
                          0u,         0u,         0u,         0u};
            DpasBf16::fma(st_t[nb], A_w, b8, st_t[nb]);
            DpasBf16::fma(st_t[nb], A_w_lo, b8, st_t[nb]);
          }
        };

        if constexpr (IsVerify) {
          // Replayed and current keys are l2-normalized in fp32. A bf16 DPAS
          // operand would round them to bf16 and lose the cancellation of
          // S - (S k) k^T, so they update the state by fp32 rank-1 FMAs; the
          // state rounds once, at the store.
          unpack_state_scaled();
          if (n_rep > 0) {
            const float alpha0 = tail_or_alpha[0];
            for (int rep = 0; rep < n_rep; ++rep) {
              const float scale_r = alpha0 * slm_rmeta[8 + rep];
              float wr[8];
              CUTE_UNROLL
              for (int r = 0; r < 8; ++r)
                wr[r] = slm_rw[rep * kHeadDim + v_start + r] * scale_r;
              add_rank1_bf16(slm_rk + rep * kHeadDim, wr);
            }
          }
          add_rank1_bf16(slm_k, w0);
          pack_and_store_all(dst_base_0);

          if (any_ckpt) {
#pragma nounroll
            for (int t = 1; t < seq_len; ++t) {
              const float a_t = slm_meta[t * 4 + 3];
              CUTE_UNROLL
              for (int nb = 0; nb < 8; ++nb) {
                CUTE_UNROLL
                for (int r = 0; r < 8; ++r)
                  st_t[nb][r] *= a_t;
              }
              float wt[8];
              CUTE_UNROLL
              for (int r = 0; r < 8; ++r)
                wt[r] = slm_u[(t - 1) * kHeadDim + v_start + r];
              add_rank1_bf16(slm_k + t * kHeadDim, wt);
              const int cp_slot = p.slots[slot_row + t];
              if (cp_slot >= 0) {
                uint8_t *cp_b = reinterpret_cast<uint8_t *>(
                    reinterpret_cast<Bf16 *>(p.state) +
                    static_cast<int64_t>(cp_slot) * p.state_stride +
                    static_cast<int64_t>(vh) * head_state_size +
                    static_cast<int64_t>(v_start) * kHeadDim);
                pack_and_store_all(cp_b);
              }
            }
          }
        } else {
          Vec8F32 w_mat = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
          // Token t's k norm residual: the update's k operand leaves it out.
          const float k_res = (lane < Steps) ? slm_meta[32 + lane] : 0.0f;
          CUTE_UNROLL
          for (int t = 0; t < Steps; ++t) {
            CUTE_UNROLL
            for (int r = 0; r < 8; ++r) {
              const float w_tr = sycl::group_broadcast(sg, u_row[t], r);
              if (lane == t)
                w_mat[r] = w_tr * k_res;
            }
          }
          apply_bf16_dpas_update(w_mat, Steps, [&](int k_idx) {
            return slm_k + k_idx * kHeadDim;
          });
          pack_and_store_all(dst_base_0);
        }
      } else {
        // FP32: s_fp32_row[r][c] on lane l = col 16*c + l -> 100% IN-PLACE, 8 x
        // 512 B block stores!
        const bool any_ckpt = any_ckpt_flag;

        CUTE_UNROLL
        for (int r = 0; r < 8; ++r) {
          CUTE_UNROLL
          for (int c = 0; c < 8; ++c)
            s_fp32_row[r][c] *= decay_scale;
        }

        auto add_rank1_fp32 = [&](const float *k_slm, float const(&w8)[8]) {
          Vec8F32 k_vec;
          XE_SLM_BLOCK_LOAD<512>::copy(k_slm, k_vec);
          CUTE_UNROLL
          for (int r = 0; r < 8; ++r) {
            CUTE_UNROLL
            for (int c = 0; c < 8; ++c) {
              s_fp32_row[r][c] = sycl::fma(w8[r], k_vec[c], s_fp32_row[r][c]);
            }
          }
        };

        auto store_all_fp32 = [&](uint8_t *dst_b) {
          CUTE_UNROLL
          for (int r = 0; r < 8; ++r) {
            XE_BLOCK_1D_STORE<512, WrPolicy>::copy(
                dst_b + static_cast<int64_t>(r) * 512, s_fp32_row[r]);
          }
        };

        if constexpr (IsVerify) {
          // The replayed entries are in the state already (before 6a).
          add_rank1_fp32(slm_k, w0);
          store_all_fp32(dst_base_0);

          if (any_ckpt) {
#pragma nounroll
            for (int t = 1; t < seq_len; ++t) {
              const float a_t = slm_meta[t * 4 + 3];
              CUTE_UNROLL
              for (int r = 0; r < 8; ++r) {
                CUTE_UNROLL
                for (int c = 0; c < 8; ++c)
                  s_fp32_row[r][c] *= a_t;
              }
              float wt[8];
              CUTE_UNROLL
              for (int r = 0; r < 8; ++r)
                wt[r] = slm_u[(t - 1) * kHeadDim + v_start + r];
              add_rank1_fp32(slm_k + t * kHeadDim, wt);
              const int cp_slot = p.slots[slot_row + t];
              if (cp_slot >= 0) {
                uint8_t *cp_b = reinterpret_cast<uint8_t *>(
                    reinterpret_cast<float *>(p.state) +
                    static_cast<int64_t>(cp_slot) * p.state_stride +
                    static_cast<int64_t>(vh) * head_state_size +
                    static_cast<int64_t>(v_start) * kHeadDim);
                store_all_fp32(cp_b);
              }
            }
          }
        } else {
          add_rank1_fp32(slm_k, w0);
          CUTE_UNROLL
          for (int t = 1; t < Steps; ++t) {
            float wt[8];
            CUTE_UNROLL
            for (int r = 0; r < 8; ++r)
              wt[r] = sycl::group_broadcast(sg, u_row[t], r);
            add_rank1_fp32(slm_k + t * kHeadDim, wt);
          }
          store_all_fp32(dst_base_0);
        }
      }
    }

    // =========================================================================
    // 7. EPILOG: Barrier 3 (local_space only!) + Coalesced OUT (+ Verify 193*HV
    // Log)
    // =========================================================================
    item.barrier(sycl::access::fence_space::local_space);

    if (sg_id < seq_len) {
      Vec4U32 o_vec;
      XE_SLM_BLOCK_LOAD<256>::copy(slm_o + sg_id * kHeadDim, o_vec);
      const int64_t out_off =
          (static_cast<int64_t>(tok_base + sg_id) * num_v_heads + vh) *
          kHeadDim;
      XE_BLOCK_1D_STORE<256, XeStoreCachePolicy::kUC_WB_WB>::copy(
          p.out + out_off, o_vec);

      if constexpr (IsVerify) {
        if (sg_id >= 1 && my_log_slot >= 0) {
          float *ent = p.log + static_cast<int64_t>(my_log_slot) * p.log_stride;
          // 1) w_t (512 B fp32 at vh * 128) — 1D block load + 1D block store!
          Vec8F32 w_vec;
          XE_SLM_BLOCK_LOAD<512>::copy(slm_u + (sg_id - 1) * kHeadDim, w_vec);
          XE_BLOCK_1D_STORE<512, XeStoreCachePolicy::kUC_WB_WB>::copy(
              ent + static_cast<int64_t>(vh) * kHeadDim, w_vec);

          // 2) raw_k_t (256 B bf16 at num_v_heads * 128 floats + vh * 128 bf16)
          Vec4U32 rk_vec;
          XE_SLM_BLOCK_LOAD<256>::copy(slm_raw_k + (sg_id - 1) * kHeadDim,
                                       rk_vec);
          auto *k_dst =
              reinterpret_cast<Bf16 *>(ent + static_cast<int64_t>(num_v_heads) *
                                                 kHeadDim) +
              static_cast<int64_t>(vh) * kHeadDim;
          XE_BLOCK_1D_STORE<256, XeStoreCachePolicy::kUC_WB_WB>::copy(k_dst,
                                                                      rk_vec);

          // 3) alpha_t (4 B fp32 at num_v_heads * 192 + vh)
          if (lane == 0) {
            ent[static_cast<int64_t>(num_v_heads) * 192 + vh] =
                slm_meta[sg_id * 4 + 3];
          }
        }
      }
    }
#endif
  }
};

template <typename StateT, bool IsVerify, int Steps, bool PrecomputedGates,
          bool Fp32RawGates>
void launch_step_dpas(sycl::queue &queue, StepDpasParams const &p,
                      int batch_size) {
  const int64_t ws_bytes = static_cast<int64_t>(batch_size) * p.num_v_heads *
                           kHeadDim * kHeadDim *
                           static_cast<int64_t>(sizeof(StateT));
  const bool wr_l2wb =
      (ws_bytes <=
       deepklox::gdn::detail::l2_bytes_of(queue.get_device()) / kWrL2WbDivisor);
  sycl::range<3> local(1, 1, kWorkgroupSize);
  sycl::range<3> global(static_cast<size_t>(batch_size),
                        static_cast<size_t>(p.num_v_heads), 1);

  // State read uses st.uc.uc; writeback selects L2WB (kUC_WB_WB, ws <= L2 / 2)
  // vs L2 bypass (kUC_UC_UC, ws > L2 / 2) by working-set size.
  if (wr_l2wb) {
    using K =
        GdnStepDpasKernel<StateT, IsVerify, Steps, PrecomputedGates,
                          Fp32RawGates, cute::XeLoadCachePolicy::kST_UC_UC,
                          cute::XeStoreCachePolicy::kUC_WB_WB>;
    deepklox::nd_launch(queue, global * local, local, K{p});
  } else {
    using K =
        GdnStepDpasKernel<StateT, IsVerify, Steps, PrecomputedGates,
                          Fp32RawGates, cute::XeLoadCachePolicy::kST_UC_UC,
                          cute::XeStoreCachePolicy::kUC_UC_UC>;
    deepklox::nd_launch(queue, global * local, local, K{p});
  }
}

template <typename StateT>
bool try_launch_verify_dpas(sycl::queue &queue, StepDpasParams const &p,
                            int batch_size, int width) {
  if (width != 4 && width != 8)
    return false;
  auto aligned = [](const void *ptr, size_t a) {
    return ptr == nullptr || reinterpret_cast<uintptr_t>(ptr) % a == 0;
  };
  const bool ok =
      aligned(p.state, 64) &&
      (static_cast<size_t>(p.state_stride) * sizeof(StateT)) % 64 == 0 &&
      (p.log == nullptr ||
       (aligned(p.log, 8) &&
        (static_cast<size_t>(p.log_stride) * sizeof(float)) % 8 == 0)) &&
      aligned(p.q, 16) && aligned(p.k, 16) && aligned(p.v, 16) &&
      aligned(p.out, 16);
  if (!ok || deepklox::gdn::detail::l2_bytes_of(queue.get_device()) <= 0)
    return false;
  if (width == 4) {
    launch_step_dpas<StateT, true, 4, false, false>(queue, p, batch_size);
  } else {
    launch_step_dpas<StateT, true, 8, false, false>(queue, p, batch_size);
  }
  return true;
}

template <typename StateT, bool PrecomputedGates, bool Fp32RawGates>
bool try_launch_mtp_dpas(sycl::queue &queue, StepDpasParams const &p,
                         int batch_size, int steps) {
  if (steps != 2 && steps != 3 && steps != 4 && steps != 8)
    return false;
  auto aligned = [](const void *ptr, size_t a) {
    return ptr == nullptr || reinterpret_cast<uintptr_t>(ptr) % a == 0;
  };
  const bool ok =
      aligned(p.state, 64) && aligned(p.state_in, 64) &&
      (static_cast<size_t>(p.state_stride) * sizeof(StateT)) % 64 == 0 &&
      (p.state_in == nullptr ||
       (static_cast<size_t>(p.state_in_stride) * sizeof(StateT)) % 64 == 0) &&
      aligned(p.q, 16) && aligned(p.k, 16) && aligned(p.v, 16) &&
      aligned(p.out, 16);
  if (!ok || deepklox::gdn::detail::l2_bytes_of(queue.get_device()) <= 0)
    return false;
  switch (steps) {
  case 2:
    launch_step_dpas<StateT, false, 2, PrecomputedGates, Fp32RawGates>(
        queue, p, batch_size);
    return true;
  case 3:
    launch_step_dpas<StateT, false, 3, PrecomputedGates, Fp32RawGates>(
        queue, p, batch_size);
    return true;
  case 4:
    launch_step_dpas<StateT, false, 4, PrecomputedGates, Fp32RawGates>(
        queue, p, batch_size);
    return true;
  case 8:
    launch_step_dpas<StateT, false, 8, PrecomputedGates, Fp32RawGates>(
        queue, p, batch_size);
    return true;
  default:
    return false;
  }
}

} // namespace deepklox::gdn::step_dpas
