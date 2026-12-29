/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

/*!
  \file xe35_recurrent_gated_delta_rule_mtp_chunk.hpp
  \brief GDN MTP over a bf16 or fp32 state in chunk form: up to kChunk tokens of a (sequence,
         v-head) between one state read and one state write, the state products on DPAS.

  With S0 the state [V][K], raw bf16 k_t / q_t, rk_t / rq_t their norm and scale factors,
  a_t = prod_{j<=t} alpha_j and D(t, i) = prod_{i<j<=t} alpha_j:
    P = [k; q] S0^T,  G = [k; q] [k; q]^T                      (DPAS, fp32 accumulate)
    w_t = beta_t (v_t - a_t rk_t Pk_t - sum_{i<t} D(t, i) rk_i rk_t Gkk(i, t) w_i)
    o_t = a_t rq_t Pq_t + sum_{i<=t} D(t, i) rk_i rq_t Gkq(i, t) w_i
    S   = a_T S0 + sum_i D(T, i) rk_i w_i k_i^T                 (DPAS, w as bf16 hi + lo)
  Lane = V row: P and S arrive with a row per lane, so w and o run per lane in fp32.
  A sequence longer than kChunk walks chunks, carrying the state between them as bf16 (an fp32
  state in fp32).

  An fp32 state stays fp32 in registers: P takes each 16 K values of a row as bf16 hi + lo
  operands (two DPAS, ~15 bits; q / k are bf16 already, so the Gram stays exact), and the update
  is a_T S0 in fp32 plus K^T W on DPAS with w as hi + lo + lo2 (~24 bits), accumulated in fp32
  into the slices. P's ~15-bit S0 reaches the committed state through w.
*/

#include <type_traits>

#include <sycl/sycl.hpp>

#include <cute/config.hpp>
#include <cute/arch/copy_xe_2d.hpp>
#include <cute/arch/mma_xe.hpp>
#include <cute/atom/copy_traits_xe_load_store.hpp>
#include <cute/util/sycl_vec.hpp>

#include "cutlass/bfloat16.h"
#include "gdn/kernels/xe35_bf16.hpp"
#include "gdn/kernels/gdn_decode/xe35_gdn_gate_math.hpp"

namespace deepklox::gdn::detail::recurrent {

// The one head_k_dim (and head_v_dim row length) of the chunk form.
static constexpr int kMtpChunkHeadDim = 128;
// bf16 DPAS: fp32 D = A B + C, and the same with a bf16 D (exact for 0/1 selections).
template <int M>
using MtpChunkDpas = cute::XE_DPAS_TT<M, float, cutlass::bfloat16_t>;
using MtpChunkDpasBf16 =
    cute::XE_DPAS_TT<8, cutlass::bfloat16_t, cutlass::bfloat16_t, cutlass::bfloat16_t, float>;
// K values per DPAS step; a lane holds them as dword pairs (the B operand layout).
static constexpr int kMtpChunkDepth = MtpChunkDpas<8>::K;
static constexpr int kMtpChunkKSteps = kMtpChunkHeadDim / kMtpChunkDepth;
// Whole-line state stores pair K steps (s - 1, s).
static_assert(kMtpChunkKSteps % 2 == 0, "K steps come in 64 B line pairs");
// State rows per DPAS N block: one per lane.
static constexpr int kMtpChunkRowBlock = cute::intel::sg_size;
// k and q rows of a chunk share one B operand of the Gram, one per lane.
static constexpr int kMtpChunkMaxTokens = kMtpChunkRowBlock / 2;
// The shorter chunk, for up to this many tokens.
static constexpr int kMtpChunkShortTokens = kMtpChunkMaxTokens / 2;
// State update M block: K values of a row per lane per DPAS.
static constexpr int kMtpChunkUpdateRows = 8;
// Block-2D q / k loads and the state pools need this base alignment.
static constexpr size_t kMtpChunkBaseAlign = 64;
// Largest q / k row pitch of the block-2D loads: the message holds pitch - 1 in 24 bits.
static constexpr int64_t kMtpChunkMaxQkPitchBytes = int64_t(1) << 24;
/* A chunk whose raw products overflow redoes them. Under use_qk_l2norm every q / k row is
 * scaled by a power of two to a largest |value| below 2^kMtpChunkRescaledMaxExp: the row's
 * norm then stays below 1, so no product exceeds its normalized one. Otherwise (fp32 state) the
 * q rows are scaled to a largest |value| below 2^kMtpChunkQRescaledMaxExp: the kMtpChunkHeadDim
 * terms of a q product then sum to less than the state's largest |value|. */
static constexpr int kMtpChunkRescaledMaxExp = -4;
static constexpr int kMtpChunkQRescaledMaxExp = -7;
static_assert((1 << -kMtpChunkQRescaledMaxExp) >= kMtpChunkHeadDim);

using MtpChunkPairs = cute::intel::vector_t<uint32_t, kMtpChunkDepth / 2>;
using MtpChunkPairsLoad = cute::XE_LOAD<MtpChunkPairs, MtpChunkPairs>;
using MtpChunkPairsStore = cute::XE_STORE<MtpChunkPairs, MtpChunkPairs>;

// An fp32 state row slice per message: a DPAS D block of the update (8 K values per lane).
using MtpChunkF32Slice = cute::intel::vector_t<float, kMtpChunkUpdateRows>;
static constexpr int kMtpChunkF32SlicesPerStep = kMtpChunkDepth / kMtpChunkUpdateRows;

/* Work-group shape: GroupSize work-items, RowBlocks 16-row state blocks per sub-group; the
 * cache policy of the state loads. */
template <int GroupSize, int RowBlocks, int GrfSize,
          cute::XeLoadCachePolicy StateLoadPolicy = cute::XeLoadCachePolicy::kDefault>
struct MtpChunkTile {
  static constexpr cute::XeLoadCachePolicy state_load_policy = StateLoadPolicy;
  static constexpr int group_size = GroupSize;
  static constexpr int sgs_per_group = GroupSize / cute::intel::sg_size;
  static constexpr int row_blocks = RowBlocks;
  static constexpr int v_dim_per_sg = RowBlocks * kMtpChunkRowBlock;
  static constexpr int v_dim_per_group = sgs_per_group * v_dim_per_sg;
  static constexpr int grf_size = GrfSize;
};

// bf16 bits x times s, a power of two: exact while the result stays normal.
CUTE_DEVICE uint16_t mtp_chunk_scale_bf16(uint16_t x, float s) {
  return cutlass::bfloat16_t(sycl::bit_cast<float>(uint32_t(x) << 16) * s).raw();
}

// Both bf16 halves of every dword times s, a power of two.
CUTE_DEVICE MtpChunkPairs mtp_chunk_scale_pairs(MtpChunkPairs b, float s) {
  CUTE_UNROLL
  for (int d = 0; d < kMtpChunkDepth / 2; ++d) {
    const uint32_t lo = mtp_chunk_scale_bf16(uint16_t(b[d] & 0xffffu), s);
    const uint32_t hi = mtp_chunk_scale_bf16(uint16_t(b[d] >> 16), s);
    b[d] = lo | (hi << 16);
  }
  return b;
}

/* The power of two at most 1 that takes a row whose largest |value| has bf16 bits max_abs
 * below 2^MaxExp, floored at the smallest normal float. */
template <int MaxExp>
CUTE_DEVICE float mtp_chunk_row_scale(uint32_t max_abs) {
  constexpr int kBf16MantissaBits = 7;
  constexpr int kFloatMantissaBits = 23;
  constexpr int kFloatExpBias = 127;
  // max_abs < 2^(e - bias + 1) for its biased exponent e.
  const int e = static_cast<int>(max_abs >> kBf16MantissaBits);
  const int scale_exp = MaxExp - 1 - (e - kFloatExpBias);
  const int biased = sycl::clamp(scale_exp + kFloatExpBias, 1, kFloatExpBias);
  return sycl::bit_cast<float>(static_cast<uint32_t>(biased) << kFloatMantissaBits);
}

// The two bf16 halves of 16 floats, each as a B operand: x = hi + lo to ~15 bits.
CUTE_DEVICE void mtp_chunk_split_hi_lo(MtpChunkF32Slice const& x0, MtpChunkF32Slice const& x1,
                                       MtpChunkPairs& hi, MtpChunkPairs& lo) {
  // hi and lo truncate toward zero, so |hi + lo| <= |x|: finite for every finite x.
  auto split = [](float x, uint32_t& h, uint32_t& l) {
    const uint32_t bits = sycl::bit_cast<uint32_t>(x);
    h = bits >> 16;
    l = sycl::bit_cast<uint32_t>(x - sycl::bit_cast<float>(bits & 0xffff0000u)) >> 16;
  };
  CUTE_UNROLL
  for (int d = 0; d < kMtpChunkDepth / 2; ++d) {
    const MtpChunkF32Slice& x = d < kMtpChunkDepth / 4 ? x0 : x1;
    const int e = 2 * (d % (kMtpChunkDepth / 4));
    uint32_t h0, l0, h1, l1;
    split(x[e], h0, l0);
    split(x[e + 1], h1, l1);
    hi[d] = h0 | (h1 << 16);
    lo[d] = l0 | (l1 << 16);
  }
}

/* kStateStorePolicy: kDefault stores each lane's row one K step (half a 64 B line) per message;
 * any other policy stores whole 64 B lines per message (lane pairs swap the halves of a K step
 * pair), so it needs 64 B aligned state slots. */
template <typename GatePolicy, int kChunk, class Tile, bool kIdentitySlots, bool kZeroInit,
          cute::XeStoreCachePolicy kStateStorePolicy = cute::XeStoreCachePolicy::kDefault,
          class Params>
CUTE_DEVICE void mtp_chunk_kernel(Params const p, const int batch_size,
                                  const int block_batches_log2) {
  // Device pass only: the operand vectors are ext_vector types there, marrays on the host.
#ifdef __SYCL_DEVICE_ONLY__
  using namespace cute;
  using bf16 = cutlass::bfloat16_t;
  using StateT = std::remove_cv_t<std::remove_pointer_t<decltype(p.ssm_state)>>;
  constexpr bool kF32State = std::is_same_v<StateT, float>;
  static_assert(kF32State || std::is_same_v<StateT, bf16>, "bf16 or fp32 state");
  static_assert(!kF32State || kStateStorePolicy == cute::XeStoreCachePolicy::kDefault,
                "an fp32 state is stored per K slice");
  static_assert(kChunk == kMtpChunkShortTokens || kChunk == kMtpChunkMaxTokens,
                "kChunk is 4 or 8 tokens");
  constexpr int kRowBlocks = Tile::row_blocks;
  constexpr int kHeadDim = kMtpChunkHeadDim;
  using Dpas = MtpChunkDpas<kChunk>;
  using RowsVec = intel::vector_t<bf16, kChunk>;  // A operand: a token row per element
  using AccVec = intel::vector_t<float, kChunk>;   // D: a token per element, a state row per lane
  using UpdateA = intel::vector_t<bf16, kMtpChunkUpdateRows>;
  using UpdateAcc = intel::vector_t<float, kMtpChunkUpdateRows>;
  using QkLoad = XE_LOAD_2D<16, kChunk, kMtpChunkDepth>;
  using F32Load = XE_LOAD<MtpChunkF32Slice, MtpChunkF32Slice, Tile::state_load_policy>;
  using F32Store = XE_STORE<MtpChunkF32Slice, MtpChunkF32Slice>;
  constexpr uint16_t kBf16One = 0x3f80;

  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  auto sg = item.get_sub_group();
  // Grid dim 2 = (v bucket, batch in block), batch fastest: consecutive work-groups cover
  // 2^block_batches_log2 batches of one v-head.
  const int group_2 = static_cast<int>(item.get_group(2));
  const int batch_idx = (static_cast<int>(item.get_group(0)) << block_batches_log2) |
                        (group_2 & ((1 << block_batches_log2) - 1));
  if (batch_idx >= batch_size) return;
  const int vh = static_cast<int>(item.get_group(1));
  const int lane = static_cast<int>(sg.get_local_linear_id());
  const int row_base =
      (group_2 >> block_batches_log2) * Tile::v_dim_per_group +
      sg.get_group_linear_id() * Tile::v_dim_per_sg;
  const int head_v_dim = p.head_v_dim;
  // The launcher takes head_v_dim as a multiple of v_dim_per_sg: whole sub-groups only.
  if (row_base >= head_v_dim) return;

  const int num_v_heads = p.num_v_heads;
  const int num_k_heads = p.num_k_heads;
  const int kh = vh / (num_v_heads / num_k_heads);
  const size_t head_state_size = static_cast<size_t>(head_v_dim) * kHeadDim;
  auto out_index = [&](int token, int row) {
    return static_cast<int64_t>(token) * num_v_heads * head_v_dim +
           static_cast<int64_t>(vh) * head_v_dim + row;
  };

  int seq_bos = 0, seq_len = 0;
  if (p.query_start_loc != nullptr) {
    seq_bos = p.query_start_loc[batch_idx];
    seq_len = p.query_start_loc[batch_idx + 1] - seq_bos;
  } else {
    seq_bos = batch_idx * p.num_spec_tokens;
    seq_len = p.num_spec_tokens;
  }

  const int init_slot = kIdentitySlots ? batch_idx : p.cache_indices[batch_idx];
  // Negative slot = inactive sequence: zero outputs, no state write.
  if (init_slot < 0) {
    for (int t = 0; t < seq_len; ++t) {
      CUTE_UNROLL
      for (int rb = 0; rb < kRowBlocks; ++rb) {
        p.core_attn_out[out_index(seq_bos + t, row_base + rb * kMtpChunkRowBlock + lane)] =
            bf16(0.0f);
      }
    }
    return;
  }
  // Empty sequence writes nothing, not even the final commit.
  if (seq_len <= 0) return;

  StateT* const S_base = p.ssm_state + static_cast<size_t>(init_slot) * p.ssm_state_stride_0 +
                       static_cast<size_t>(vh) * head_state_size;
  const StateT* const S_load =
      p.ssm_state_in == nullptr
          ? S_base
          : p.ssm_state_in + static_cast<size_t>(init_slot) * p.ssm_state_in_stride_0 +
                static_cast<size_t>(vh) * head_state_size;
  const bool init =
      !kZeroInit && ((p.has_initial_state == nullptr) || p.has_initial_state[batch_idx]);

  /* The state as DPAS B operands: S[rb][s] is lane l's row row_base + 16 rb + l, K values
   * [16 s, 16 s + 16) in dword pairs. An fp32 state is held as Sf[rb][2 s + e], K values
   * [16 s + 8 e, 16 s + 8 e + 8), and turned into operands where used. An uninitialized slot
   * is never read (pools may hold NaN). */
  constexpr int kStateOperands = kF32State ? 1 : kMtpChunkKSteps;
  constexpr int kF32Slices = kF32State ? kMtpChunkKSteps * kMtpChunkF32SlicesPerStep : 1;
  MtpChunkPairs S[kRowBlocks][kStateOperands];
  MtpChunkF32Slice Sf[kRowBlocks][kF32Slices];
  if constexpr (kF32State) {
    CUTE_UNROLL
    for (int rb = 0; rb < kRowBlocks; ++rb) {
      const size_t row_off =
          static_cast<size_t>(row_base + rb * kMtpChunkRowBlock + lane) * kHeadDim;
      CUTE_UNROLL
      for (int j = 0; j < kF32Slices; ++j) {
        if (init) {
          F32Load::copy(*reinterpret_cast<MtpChunkF32Slice const*>(
                            S_load + row_off + static_cast<int64_t>(j * kMtpChunkUpdateRows)),
                        Sf[rb][j]);
        } else {
          Sf[rb][j] = 0.0f;
        }
      }
    }
  } else if (init) {
    CUTE_UNROLL
    for (int rb = 0; rb < kRowBlocks; ++rb) {
      const size_t row_off =
          static_cast<size_t>(row_base + rb * kMtpChunkRowBlock + lane) * kHeadDim;
      CUTE_UNROLL
      for (int s = 0; s < kMtpChunkKSteps; ++s) {
        cute::XE_LOAD<MtpChunkPairs, MtpChunkPairs, Tile::state_load_policy>::copy(
            *reinterpret_cast<MtpChunkPairs const*>(S_load + row_off + static_cast<int64_t>(s * kMtpChunkDepth)),
            S[rb][s]);
      }
    }
  } else {
    CUTE_UNROLL
    for (int rb = 0; rb < kRowBlocks; ++rb) {
      CUTE_UNROLL
      for (int s = 0; s < kMtpChunkKSteps; ++s) S[rb][s] = 0u;
    }
  }

  // Operands of the state's K values [16 s, 16 s + 16) of row block rb: hi, and lo if fp32.
  auto state_operands = [&](int rb, int s, MtpChunkPairs& hi, MtpChunkPairs& lo) {
    if constexpr (kF32State) {
      mtp_chunk_split_hi_lo(Sf[rb][2 * s], Sf[rb][2 * s + 1], hi, lo);
    } else {
      hi = S[rb][s];
      lo = 0u;
    }
  };

  StateT* write_base = S_base;
  if (p.out_cache_indices != nullptr) {
    const int out_slot = p.out_cache_indices[batch_idx];
    write_base = out_slot < 0 ? nullptr
                              : p.ssm_state + static_cast<size_t>(out_slot) * p.ssm_state_stride_0 +
                                    static_cast<size_t>(vh) * head_state_size;
  }
  if (p.disable_state_update) write_base = nullptr;

  const bool use_qk_l2norm = p.use_qk_l2norm;
  const float q_scale =
      (p.q_scale != 0.0f) ? p.q_scale : sycl::rsqrt(static_cast<float>(kHeadDim));
  float A_neg_h = 0.0f;
  float dt_bias_h = 0.0f;
  if constexpr (!GatePolicy::kPrecomputed) {
    A_neg_h = gate_math::decay_rate(p.A_log[vh]);
    dt_bias_h = to_float(p.dt_bias[vh]);
  }
  auto gate_index = [&](int token) -> int64_t {
    if constexpr (GatePolicy::kTokenMajorGates) {
      return static_cast<int64_t>(token) * num_v_heads + vh;
    } else {
      return static_cast<int64_t>(vh) * p.total_seqlen + token;
    }
  };

  /* Selections of the rows [8 e, 8 e + 8) of a B operand, scaled by c: a DPAS by one turns
   * the k rows of the Gram's B operand into the update's A operand (c = 1), or picks 8 K
   * values of every state row times c. */
  auto select_rows = [&](int e, uint16_t c) {
    UpdateA sel;
    CUTE_UNROLL
    for (int m = 0; m < kMtpChunkUpdateRows; ++m) {
      sel[m] = lane == kMtpChunkUpdateRows * e + m ? c : uint16_t(0);
    }
    return sel;
  };
  const UpdateA select[2] = {select_rows(0, kBf16One), select_rows(1, kBf16One)};

  const int qk_pitch = num_k_heads * kHeadDim * static_cast<int>(sizeof(bf16));
  for (int c0 = 0; c0 < seq_len; c0 += kChunk) {
    const int tok0 = seq_bos + c0;
    const int len = sycl::min(kChunk, seq_len - c0);
    const bool last = c0 + kChunk >= seq_len;

    /* q / k rows of the chunk as A operands: a block-2D surface of len rows, so the rows
     * past the sequence read as zeros. */
    const bf16* const k_rows = p.k + (static_cast<int64_t>(tok0) * num_k_heads + kh) * kHeadDim;
    const bf16* const q_rows = p.q + (static_cast<int64_t>(tok0) * num_k_heads + kh) * kHeadDim;
    int* const k_payload = __builtin_IB_subgroup_createBlock2DAddressPayload(
        reinterpret_cast<long>(k_rows), kHeadDim * int(sizeof(bf16)) - 1, len - 1, qk_pitch - 1,
        0, 0, kMtpChunkDepth, kChunk, 1);
    int* const q_payload = __builtin_IB_subgroup_createBlock2DAddressPayload(
        reinterpret_cast<long>(q_rows), kHeadDim * int(sizeof(bf16)) - 1, len - 1, qk_pitch - 1,
        0, 0, kMtpChunkDepth, kChunk, 1);
    /* The Gram's B operand: lane n < kChunk holds k row n, kChunk <= n < 2 kChunk q row
     * n - kChunk. Other lanes repeat the chunk's last row: their Gram entries belong to
     * tokens past it (beta 0, no output), and in the update they meet zero w rows. */
    const int x_row = sycl::min(lane % kChunk, len - 1);
    const bf16* const x_ptr = ((lane / kChunk) % 2 == 0 ? k_rows : q_rows) +
                              static_cast<int64_t>(x_row) * num_k_heads * kHeadDim;
    auto load_x_pairs = [&](int s) {
      MtpChunkPairs b;
      MtpChunkPairsLoad::copy(*reinterpret_cast<MtpChunkPairs const*>(x_ptr + static_cast<int64_t>(s * kMtpChunkDepth)),
                              b);
      return b;
    };

    /* Gates of the chunk, one gather per sub-group (per-token uniform loads hold up the state
     * loads): lane t < kChunk holds token t's a, lane kChunk + t its b, and broadcasts give every
     * lane all of them. Tokens past the chunk decay by 1 and add nothing. */
    const bool gate_lane = lane < 2 * kChunk && lane % kChunk < len;
    float gate_raw = 0.0f;
    if (!GatePolicy::kPrecomputed && gate_lane) {
      gate_raw = gate_math::gather_gate<kChunk>(lane, p.a, p.b, gate_index(tok0 + lane % kChunk));
    }

    float alpha[kChunk], beta[kChunk];
    // Fused gating: the loading lane makes its gate, then every lane takes each by broadcast.
    auto make_gates = [&]() {
      float gate = 0.0f;
      if (gate_lane) {
        if (lane < kChunk) {
          gate = gate_math::decay(gate_raw, dt_bias_h, A_neg_h);
        } else {
          gate = gate_math::act_sigmoid(gate_raw);
        }
      }
      gate_math::broadcast_gates<kChunk>(sg, gate, len, alpha, beta);
    };

    /* P and the Gram. A rescaled pass multiplies each A operand row (token m) by its row's
     * scale and the B operand by its lane's row scale x_scale: powers of two, so exact. */
    AccVec Pk[kRowBlocks], Pq[kRowBlocks];
    AccVec Gk, Gq;
    float x_scale = 1.0f;
    float k_row_scale[kChunk], q_row_scale[kChunk];
    CUTE_UNROLL
    for (int t = 0; t < kChunk; ++t) k_row_scale[t] = q_row_scale[t] = 1.0f;
    auto products = [&](auto scaled_tag) {
      Gk = 0.0f;
      Gq = 0.0f;
      CUTE_UNROLL
      for (int rb = 0; rb < kRowBlocks; ++rb) {
        Pk[rb] = 0.0f;
        Pq[rb] = 0.0f;
      }
      CUTE_UNROLL
      for (int s = 0; s < kMtpChunkKSteps; ++s) {
        RowsVec ak, aq;
        __builtin_IB_subgroup_setBlock2DAddressPayloadBlockX(k_payload, s * kMtpChunkDepth);
        __builtin_IB_subgroup_setBlock2DAddressPayloadBlockX(q_payload, s * kMtpChunkDepth);
        QkLoad::copy(k_payload, reinterpret_cast<uint16_t*>(&ak));
        QkLoad::copy(q_payload, reinterpret_cast<uint16_t*>(&aq));
        MtpChunkPairs bx = load_x_pairs(s);
        if constexpr (decltype(scaled_tag)::value) {
          CUTE_UNROLL
          for (int m = 0; m < kChunk; ++m) {
            ak[m] = mtp_chunk_scale_bf16(ak[m], k_row_scale[m]);
            aq[m] = mtp_chunk_scale_bf16(aq[m], q_row_scale[m]);
          }
          bx = mtp_chunk_scale_pairs(bx, x_scale);
        }
        Dpas::fma(Gk, ak, bx, Gk);
        if (use_qk_l2norm) Dpas::fma(Gq, aq, bx, Gq);
        CUTE_UNROLL
        for (int rb = 0; rb < kRowBlocks; ++rb) {
          MtpChunkPairs sh, sl;
          state_operands(rb, s, sh, sl);
          Dpas::fma(Pk[rb], ak, sh, Pk[rb]);
          Dpas::fma(Pq[rb], aq, sh, Pq[rb]);
          if constexpr (kF32State) {
            Dpas::fma(Pk[rb], ak, sl, Pk[rb]);
            Dpas::fma(Pq[rb], aq, sl, Pq[rb]);
          }
        }
      }
    };
    /* Fused gates are made after the products, so their loads and math hide behind them;
     * precomputed gates have nothing to make and are broadcast before. */
    if constexpr (GatePolicy::kPrecomputed) {
      float gate = 0.0f;
      if (gate_lane) {
        const int64_t gi = gate_index(tok0 + lane % kChunk);
        // Still one load per lane; a branch per array measured faster than gather_gate here.
        if (lane < kChunk) {
          gate = sycl::fmax(to_float(p.a[gi]), 1e-30f);
        } else {
          gate = to_float(p.b[gi]);
        }
      }
      gate_math::broadcast_gates<kChunk>(sg, gate, len, alpha, beta);
    }
    products(std::false_type{});
    if constexpr (!GatePolicy::kPrecomputed) make_gates();

    // Uniform coefficients from the Gram (row i of Gk is k_i against lane n's k / q row).
    float rk[kChunk], rq[kChunk];
    CUTE_UNROLL
    for (int t = 0; t < kChunk; ++t) {
      rk[t] = 1.0f;
      rq[t] = q_scale;
    }
    // Any inf or NaN among the products (a finite sum that overflows only costs the redo).
    auto products_overflowed = [&]() {
      AccVec sum = Gk + Gq;
      CUTE_UNROLL
      for (int rb = 0; rb < kRowBlocks; ++rb) sum += Pk[rb] + Pq[rb];
      float probe = 0.0f;
      CUTE_UNROLL
      for (int t = 0; t < kChunk; ++t) probe += sum[t];
      return sycl::any_of_group(sg, !sycl::isfinite(probe));
    };
    const bool may_redo = use_qk_l2norm || kF32State;
    if (may_redo && products_overflowed()) {
      uint32_t max_abs = 0;  // |x| bits of the lane's row, ordered as the values
      CUTE_UNROLL
      for (int s = 0; s < kMtpChunkKSteps; ++s) {
        const MtpChunkPairs b = load_x_pairs(s);
        CUTE_UNROLL
        for (int d = 0; d < kMtpChunkDepth / 2; ++d) {
          max_abs = sycl::max(max_abs, sycl::max(b[d] & 0x7fffu, (b[d] >> 16) & 0x7fffu));
        }
      }
      if (use_qk_l2norm) {
        x_scale = mtp_chunk_row_scale<kMtpChunkRescaledMaxExp>(max_abs);
      } else {
        // Only the q rows (lanes kChunk + t of the Gram's B operand too); rq takes q_scale / c.
        x_scale = (lane / kChunk) % 2 == 0
                      ? 1.0f
                      : mtp_chunk_row_scale<kMtpChunkQRescaledMaxExp>(max_abs);
      }
      CUTE_UNROLL
      for (int t = 0; t < kChunk; ++t) {
        k_row_scale[t] = sycl::group_broadcast(sg, x_scale, t);
        q_row_scale[t] = sycl::group_broadcast(sg, x_scale, kChunk + t);
        if (!use_qk_l2norm) rq[t] = q_scale / q_row_scale[t];
      }
      products(std::true_type{});
    }
    if (use_qk_l2norm) {
      /* With row scale c (1 unless rescaled), rsqrt(|c x|^2 + eps c^2) = rsqrt(|x|^2 + eps) / c:
       * the scaled rows times these factors are the normalized rows. */
      CUTE_UNROLL
      for (int t = 0; t < kChunk; ++t) {
        const float k_eps = gate_math::eps * k_row_scale[t] * k_row_scale[t];
        const float q_eps = gate_math::eps * q_row_scale[t] * q_row_scale[t];
        rk[t] = sycl::rsqrt(sycl::group_broadcast(sg, Gk[t], t) + k_eps);
        rq[t] = q_scale * sycl::rsqrt(sycl::group_broadcast(sg, Gq[t], kChunk + t) + q_eps);
        // Padded rows (t >= len) have a zero Gram diagonal: a rescaled eps can underflow and
        // rsqrt gives inf, which beta = 0 does not cancel.
        if (t >= len) rk[t] = rq[t] = 0.0f;
      }
    }
    float decay_to[kChunk][kChunk];  // D(t, i), i <= t
    float a_cum[kChunk];
    CUTE_UNROLL
    for (int t = 0; t < kChunk; ++t) {
      a_cum[t] = (t == 0 ? 1.0f : a_cum[t - 1]) * alpha[t];
      decay_to[t][t] = 1.0f;
      CUTE_UNROLL
      for (int i = t - 1; i >= 0; --i) decay_to[t][i] = decay_to[t][i + 1] * alpha[i + 1];
    }
    float pred_coef[kChunk], out_coef[kChunk], commit_coef[kChunk];
    float pred_mix[kChunk][kChunk], out_mix[kChunk][kChunk];
    CUTE_UNROLL
    for (int t = 0; t < kChunk; ++t) {
      pred_coef[t] = a_cum[t] * rk[t];
      out_coef[t] = a_cum[t] * rq[t];
      // The update takes the raw k rows: their norm factor is the scaled rows' times the scale.
      commit_coef[t] = decay_to[kChunk - 1][t] * rk[t] * k_row_scale[t];
      CUTE_UNROLL
      for (int i = 0; i <= t; ++i) {
        const float d_rk = decay_to[t][i] * rk[i];
        if (i < t) pred_mix[t][i] = d_rk * rk[t] * sycl::group_broadcast(sg, Gk[i], t);
        out_mix[t][i] = d_rk * rq[t] * sycl::group_broadcast(sg, Gk[i], kChunk + t);
      }
    }
    // bf16 state: a_T S0 as two exact DPAS, a_T = hi + lo, both bf16. fp32 state: in fp32.
    const float a_T = a_cum[kChunk - 1];
    UpdateA decay_select[2][2];
    if constexpr (!kF32State) {
      const bf16 a_hi(a_T);
      const bf16 a_lo(a_T - to_float(a_hi));
      CUTE_UNROLL
      for (int e = 0; e < 2; ++e) {
        decay_select[e][0] = select_rows(e, a_hi.raw());
        decay_select[e][1] = select_rows(e, a_lo.raw());
      }
    }

    /* Per state row (lane): w and o in fp32, then w scaled for the update, split hi + lo; an
     * fp32 state also takes the residual of lo (w_lo2), so the update's W carries ~24 bits. */
    MtpChunkPairs w_hi[kRowBlocks], w_lo[kRowBlocks];
    MtpChunkPairs w_lo2[kF32State ? kRowBlocks : 1];
    CUTE_UNROLL
    for (int rb = 0; rb < kRowBlocks; ++rb) {
      const int row = row_base + rb * kMtpChunkRowBlock + lane;
      float v[kChunk];
      CUTE_UNROLL
      for (int t = 0; t < kChunk; ++t) {
        const float v_t = to_float(p.v[out_index(tok0 + sycl::min(t, len - 1), row)]);
        v[t] = t < len ? v_t : 0.0f;
      }
      float w[kChunk];
      w_hi[rb] = 0u;
      w_lo[rb] = 0u;
      if constexpr (kF32State) w_lo2[rb] = 0u;
      CUTE_UNROLL
      for (int t = 0; t < kChunk; ++t) {
        float pred = pred_coef[t] * Pk[rb][t];
        CUTE_UNROLL
        for (int i = 0; i < t; ++i) pred += pred_mix[t][i] * w[i];
        // A padded token's (beta 0) w is 0 even when its prediction overflows.
        w[t] = t < len ? beta[t] * (v[t] - pred) : 0.0f;
        float o = out_coef[t] * Pq[rb][t];
        CUTE_UNROLL
        for (int i = 0; i <= t; ++i) o += out_mix[t][i] * w[i];
        if (t < len) p.core_attn_out[out_index(tok0 + t, row)] = static_cast<bf16>(o);

        const float u = commit_coef[t] * w[t];
        // fp32: hi and lo truncated as the state's (finite for every finite u); bf16: rounded.
        const uint32_t hi = kF32State ? sycl::bit_cast<uint32_t>(u) >> 16 : bf16(u).raw();
        const float r = u - to_float(bf16::bitcast(uint16_t(hi)));
        const uint32_t lo = kF32State ? sycl::bit_cast<uint32_t>(r) >> 16 : bf16(r).raw();
        w_hi[rb][t / 2] |= hi << (16 * (t % 2));
        w_lo[rb][t / 2] |= lo << (16 * (t % 2));
        if constexpr (kF32State) {
          const uint32_t lo2 = bf16(r - to_float(bf16::bitcast(uint16_t(lo)))).raw();
          w_lo2[rb][t / 2] |= lo2 << (16 * (t % 2));
        }
      }
    }

    /* S = a_T S0 + K^T W, per 8 K values of a row. bf16 state: a_T S0 (hi, lo), + K^T W (hi,
     * lo -> bf16). fp32 state: a_T S0 in fp32, + K^T W (hi, lo, lo2). */
    if (!last || write_base != nullptr) {
      CUTE_UNROLL
      for (int s = 0; s < kMtpChunkKSteps; ++s) {
        const MtpChunkPairs bx = load_x_pairs(s);
        UpdateA k_t[2];
        CUTE_UNROLL
        for (int e = 0; e < 2; ++e) MtpChunkDpasBf16::fma(k_t[e], select[e], bx);
        CUTE_UNROLL
        for (int rb = 0; rb < kRowBlocks; ++rb) {
          using UpdateDpas = MtpChunkDpas<kMtpChunkUpdateRows>;
          const size_t row_off =
              static_cast<size_t>(row_base + rb * kMtpChunkRowBlock + lane) * kHeadDim;
          if constexpr (kF32State) {
            // D block e is the lane's K values [16 s + 8 e, 16 s + 8 e + 8): a state slice.
            CUTE_UNROLL
            for (int e = 0; e < 2; ++e) {
              MtpChunkF32Slice& acc = Sf[rb][2 * s + e];
              acc *= a_T;
              UpdateDpas::fma(acc, k_t[e], w_hi[rb], acc);
              UpdateDpas::fma(acc, k_t[e], w_lo[rb], acc);
              UpdateDpas::fma(acc, k_t[e], w_lo2[rb], acc);
              if (last) {
                F32Store::copy(
                    acc, *reinterpret_cast<MtpChunkF32Slice*>(
                             write_base + row_off +
                             static_cast<int64_t>((2 * s + e) * kMtpChunkUpdateRows)));
              }
            }
          } else {
            UpdateA rows[2];
            CUTE_UNROLL
            for (int e = 0; e < 2; ++e) {
              UpdateAcc acc;
              UpdateDpas::fma(acc, decay_select[e][0], S[rb][s]);
              UpdateDpas::fma(acc, decay_select[e][1], S[rb][s], acc);
              UpdateDpas::fma(acc, k_t[e], w_hi[rb], acc);
              MtpChunkDpasBf16::fma(rows[e], k_t[e], w_lo[rb], acc);
            }
            // Per lane, the two blocks' 16 K values in order are the B operand's dword pairs.
            S[rb][s] = sycl::bit_cast<MtpChunkPairs>(__builtin_shufflevector(
                rows[0], rows[1], 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
            if constexpr (kStateStorePolicy == cute::XeStoreCachePolicy::kDefault) {
              if (last) {
                MtpChunkPairsStore::copy(
                    S[rb][s], *reinterpret_cast<MtpChunkPairs*>(
                                  write_base + row_off + static_cast<int64_t>(s * kMtpChunkDepth)));
              }
            } else if (last && s % 2 == 1) {
              // Line = K steps s - 1 (lo) and s of one row. Even lanes send hi, odd lanes lo.
              using LineStore = cute::XE_STORE<MtpChunkPairs, MtpChunkPairs, kStateStorePolicy>;
              const bool odd = (lane & 1) != 0;
              const MtpChunkPairs lo = S[rb][s - 1];
              const MtpChunkPairs hi = S[rb][s];
              const MtpChunkPairs send = odd ? lo : hi;
              MtpChunkPairs recv;
              CUTE_UNROLL
              for (int d = 0; d < kMtpChunkDepth / 2; ++d) {
                recv[d] = sycl::permute_group_by_xor(sg, static_cast<uint32_t>(send[d]), 1);
              }
              const int even_row = row_base + rb * kMtpChunkRowBlock + (lane & ~1);
              const int64_t k_off = (odd ? s : s - 1) * kMtpChunkDepth;
              // The even row's line (even lane: its lo, odd lane: the even lane's hi), then the
              // odd row's (even lane: the odd lane's lo, odd lane: its hi).
              LineStore::copy(odd ? recv : lo,
                              *reinterpret_cast<MtpChunkPairs*>(
                                  write_base + static_cast<size_t>(even_row) * kHeadDim + k_off));
              LineStore::copy(odd ? hi : recv,
                              *reinterpret_cast<MtpChunkPairs*>(
                                  write_base + static_cast<size_t>(even_row + 1) * kHeadDim +
                                  k_off));
            }
          }
        }
      }
    }
  }
#endif
}

}  // namespace deepklox::gdn::detail::recurrent
