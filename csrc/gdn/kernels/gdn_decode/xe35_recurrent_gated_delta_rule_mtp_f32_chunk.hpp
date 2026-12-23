/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

/*!
  \file xe35_recurrent_gated_delta_rule_mtp_f32_chunk.hpp
  \brief GDN MTP over an fp32 state in chunk form: kTokens tokens of a (sequence, v-head)
         between one state read and one state write, on the vector engines.

  With S0 the fp32 state [V][K], normalized k_t / q_t (q scaled), a_t = prod_{j<=t} alpha_j and
  D(t, i) = prod_{i<j<=t} alpha_j (the algebra of xe35_recurrent_gated_delta_rule_mtp_chunk.hpp):
    Pk_t = S0 k_t,  Pq_t = S0 q_t,  Gkk(i, t) = k_i . k_t,  Gkq(i, t) = k_i . q_t
    w_t = beta_t (v_t - a_t Pk_t - sum_{i<t} D(t, i) Gkk(i, t) w_i)
    o_t = a_t Pq_t + sum_{i<=t} D(t, i) Gkq(i, t) w_i
    S   = a_T S0 + sum_i D(T, i) w_i k_i^T
  Lane = V row: a lane holds its row's 128 / KSplit K values, so P and the update are per-lane
  FMAs against q / k values broadcast from the sub-group (no reduction across lanes), and w / o
  run per lane. Only the Gram and the q / k norms reduce across the sub-group. With KSplit 2 the
  two sub-groups of a row block add their halves of P through work-group scratch memory after a
  work-group barrier, so every sub-group of the work-group must reach it.
*/

#include <type_traits>

#include <sycl/sycl.hpp>

#include <cute/config.hpp>
#include <cute/atom/copy_traits_xe_load_store.hpp>
#include <cute/util/sycl_vec.hpp>

#include "cutlass/bfloat16.h"

#include "gdn/kernels/gdn_decode/xe35_gdn_gate_math.hpp"
#include "gdn/kernels/xe35_bf16.hpp"
#include "sycl_launch.h"

namespace deepklox::gdn::detail::recurrent {

// The one head_k_dim (and head_v_dim) of the fp32 chunk form.
static constexpr int kMtpChunkF32HeadDim = 128;
// K values per lane per state message (one d32x8), and per lane of a q / k row.
static constexpr int kMtpChunkF32SliceFloats = 8;
static constexpr int kMtpChunkF32Slices = kMtpChunkF32HeadDim / kMtpChunkF32SliceFloats;
static_assert(kMtpChunkF32Slices == cute::intel::sg_size, "a q / k row spans the sub-group");

/* Work-group shape: GroupSize work-items, a 16-row state block (a row per lane) per KSplit
 * sub-groups, each holding 128 / KSplit of the K values of its rows; the state messages' cache
 * policies. With KSplit 2 the two sub-groups of a block add their partial products with the state
 * through work-group scratch memory. With LineStores, lanes 2i and 2i + 1 swap state slices so
 * that each store message writes whole 64 B lines: the committed slots must be 64 B aligned. */
template <int GroupSize, int GrfSize,
          cute::XeLoadCachePolicy LoadPolicy = cute::XeLoadCachePolicy::kDefault,
          cute::XeStoreCachePolicy StorePolicy = cute::XeStoreCachePolicy::kDefault,
          int KSplit = 1, bool LineStores = false>
struct MtpChunkF32Tile {
  static_assert(KSplit == 1 || KSplit == 2, "a block's K values split over 1 or 2 sub-groups");
  static_assert(!LineStores || KSplit == 1, "line stores pair the slices of whole rows");
  static constexpr bool line_stores = LineStores;
  static constexpr cute::XeLoadCachePolicy load_policy = LoadPolicy;
  static constexpr cute::XeStoreCachePolicy store_policy = StorePolicy;
  static constexpr int group_size = GroupSize;
  static constexpr int sgs_per_group = GroupSize / cute::intel::sg_size;
  static_assert(sgs_per_group % KSplit == 0, "whole blocks per work-group");
  static constexpr int k_split = KSplit;
  static constexpr int v_dim_per_sg = cute::intel::sg_size;
  static constexpr int v_dim_per_group = sgs_per_group / KSplit * v_dim_per_sg;
  static constexpr int grf_size = GrfSize;
};

using MtpChunkF32Slice = cute::intel::vector_t<float, kMtpChunkF32SliceFloats>;

// Work-group scratch bytes of mtp_chunk_f32_kernel: every sub-group's partial Pk / Pq.
template <int kTokens, class Tile>
constexpr size_t mtp_chunk_f32_scratch_bytes() {
  return Tile::k_split > 1
             ? size_t{Tile::sgs_per_group} * 2 * kTokens * cute::intel::sg_size * sizeof(float)
             : 0;
}

/* The launcher guarantees: head_k_dim = head_v_dim = 128, num_spec_tokens == kTokens with no
 * varlen offsets, no capture, a slot table, every slot carried over, bf16 q / k 16 B aligned,
 * state slots 32 B aligned (committed slots 64 B aligned with Tile::line_stores). */
template <typename GatePolicy, int kTokens, class Tile, class Params>
CUTE_DEVICE void mtp_chunk_f32_kernel(Params const p) {
  // Device pass only: the slice vectors are ext_vector types there, marrays on the host.
#ifdef __SYCL_DEVICE_ONLY__
  using namespace cute;
  using T = std::remove_cv_t<std::remove_pointer_t<decltype(p.q)>>;
  static_assert(std::is_same_v<T, cutlass::bfloat16_t>, "packed q / k loads need bf16");
  static_assert(kTokens >= 1 && 2 * kTokens <= intel::sg_size, "a lane per gate value");
  constexpr int kDim = kMtpChunkF32HeadDim;
  constexpr int kF = kMtpChunkF32SliceFloats;
  using MtpChunkF32Load = XE_LOAD<MtpChunkF32Slice, MtpChunkF32Slice, Tile::load_policy>;
  using MtpChunkF32Store = XE_STORE<MtpChunkF32Slice, MtpChunkF32Slice, Tile::store_policy>;

  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  auto sg = item.get_sub_group();
  const int batch_idx = item.get_group(0);
  const int vh = item.get_group(1);
  const int lane = sg.get_local_linear_id();
  constexpr int kSplit = Tile::k_split;
  // The sub-group's K slices: [k_half * kOwnSlices, (k_half + 1) * kOwnSlices).
  constexpr int kOwnSlices = kMtpChunkF32Slices / kSplit;
  const int sg_id = sg.get_group_linear_id();
  const int k_half = sg_id % kSplit;
  const int slice0 = k_half * kOwnSlices;
  const int row = item.get_group(2) * Tile::v_dim_per_group +
                  sg_id / kSplit * Tile::v_dim_per_sg + lane;
  const int num_v_heads = p.num_v_heads;
  const int head_v_dim = p.head_v_dim;
  const int kh = vh / (num_v_heads / p.num_k_heads);
  const size_t head_state_size = static_cast<size_t>(head_v_dim) * kDim;
  const int seq_bos = batch_idx * kTokens;
  auto out_index = [&](int token) {
    return static_cast<int64_t>(token) * num_v_heads * head_v_dim +
           static_cast<int64_t>(vh) * head_v_dim + row;
  };

  const int init_slot = p.cache_indices[batch_idx];
  // Negative slot = inactive sequence: zero outputs, no state write.
  if (init_slot < 0) {  // uniform over the work-group: no sub-group reaches the barrier
    if (k_half == 0) {
      CUTE_UNROLL
      for (int t = 0; t < kTokens; ++t) p.core_attn_out[out_index(seq_bos + t)] = T(0.0f);
    }
    return;
  }

  float* const S_base = p.ssm_state + static_cast<size_t>(init_slot) * p.ssm_state_stride_0 +
                        static_cast<size_t>(vh) * head_state_size;
  const float* const S_load =
      p.ssm_state_in == nullptr
          ? S_base
          : p.ssm_state_in + static_cast<size_t>(init_slot) * p.ssm_state_in_stride_0 +
                static_cast<size_t>(vh) * head_state_size;
  // The commit target: the read slot, another slot, or none.
  float* out_base = S_base;
  if (p.out_cache_indices != nullptr) {
    const int out_slot = p.out_cache_indices[batch_idx];
    out_base = out_slot < 0 ? nullptr
                            : p.ssm_state + static_cast<size_t>(out_slot) * p.ssm_state_stride_0 +
                                  static_cast<size_t>(vh) * head_state_size;
  }
  if (p.disable_state_update) out_base = nullptr;

  // The lane's state row (its share of K), first: s[j] holds K values [8 (slice0 + j), + 8).
  const size_t row_off = static_cast<size_t>(row) * kDim + static_cast<size_t>(slice0) * kF;
  MtpChunkF32Slice s[kOwnSlices];
  CUTE_UNROLL
  for (int j = 0; j < kOwnSlices; ++j) {
    MtpChunkF32Load::copy(*reinterpret_cast<MtpChunkF32Slice const*>(S_load + row_off + j * kF),
                          s[j]);
  }

  float v_row[kTokens];
  CUTE_UNROLL
  for (int t = 0; t < kTokens; ++t) v_row[t] = to_float(p.v[out_index(seq_bos + t)]);

  // q / k of every token: lane l holds K values [8 l, 8 l + 8), normalized in fp32.
  const float q_scale =
      (p.q_scale != 0.0f) ? p.q_scale : sycl::rsqrt(static_cast<float>(kDim));
  float q_reg[kTokens][kF];
  float k_reg[kTokens][kF];
  CUTE_UNROLL
  for (int t = 0; t < kTokens; ++t) {
    using PackedSlice = intel::vector_t<uint32_t, kF / 2>;
    using PackedLoadAtom = Copy_Atom<XE_LOAD<PackedSlice>, uint32_t>;
    const int64_t qk_row = (static_cast<int64_t>(seq_bos + t) * p.num_k_heads + kh) * kDim;
    PackedSlice q_packed, k_packed;
    copy(PackedLoadAtom{},
         make_tensor(make_gmem_ptr(reinterpret_cast<const uint32_t*>(p.q + qk_row + lane * kF)),
                     Layout<Int<kF / 2>>{}),
         make_tensor(make_rmem_ptr(reinterpret_cast<uint32_t*>(&q_packed)),
                     Layout<Int<kF / 2>>{}));
    copy(PackedLoadAtom{},
         make_tensor(make_gmem_ptr(reinterpret_cast<const uint32_t*>(p.k + qk_row + lane * kF)),
                     Layout<Int<kF / 2>>{}),
         make_tensor(make_rmem_ptr(reinterpret_cast<uint32_t*>(&k_packed)),
                     Layout<Int<kF / 2>>{}));
    CUTE_UNROLL
    for (int pair = 0; pair < kF / 2; ++pair) {
      q_reg[t][2 * pair] = to_float(T::bitcast(static_cast<uint16_t>(q_packed[pair])));
      q_reg[t][2 * pair + 1] =
          to_float(T::bitcast(static_cast<uint16_t>(q_packed[pair] >> 16)));
      k_reg[t][2 * pair] = to_float(T::bitcast(static_cast<uint16_t>(k_packed[pair])));
      k_reg[t][2 * pair + 1] =
          to_float(T::bitcast(static_cast<uint16_t>(k_packed[pair] >> 16)));
    }
  }

  // Gates of every token, the same value on every lane (as the row-major kernel).
  float alpha[kTokens];
  float beta[kTokens];
  {
    auto gate_index = [&](int t) -> int64_t {
      return GatePolicy::kTokenMajorGates
                 ? static_cast<int64_t>(seq_bos + t) * num_v_heads + vh
                 : static_cast<int64_t>(vh) * p.total_seqlen + seq_bos + t;
    };
    if constexpr (GatePolicy::kPrecomputed) {
      CUTE_UNROLL
      for (int t = 0; t < kTokens; ++t) {
        // Match the chunk kernels' decay floor.
        alpha[t] = sycl::fmax(to_float(p.a[gate_index(t)]), 1e-30f);
        beta[t] = to_float(p.b[gate_index(t)]);
      }
    } else {
      // One gather per sub-group: lane t < kTokens makes token t's decay, kTokens + t its beta.
      const float A_neg_h = gate_math::decay_rate(p.A_log[vh]);
      const float dt_bias_h = to_float(p.dt_bias[vh]);
      float gate = 0.0f;
      if (lane < 2 * kTokens) {
        const float raw =
            gate_math::gather_gate<kTokens>(lane, p.a, p.b, gate_index(lane % kTokens));
        gate = lane < kTokens ? gate_math::decay(raw, dt_bias_h, A_neg_h)
                              : gate_math::act_sigmoid(raw);
      }
      gate_math::broadcast_gates<kTokens>(sg, gate, kTokens, alpha, beta);
    }
  }

  if (p.use_qk_l2norm) {
    CUTE_UNROLL
    for (int t = 0; t < kTokens; ++t) {
      float q_ss = 0.0f;
      float k_ss = 0.0f;
      CUTE_UNROLL
      for (int e = 0; e < kF; ++e) {
        q_ss += q_reg[t][e] * q_reg[t][e];
        k_ss += k_reg[t][e] * k_reg[t][e];
      }
      const float q_rnorm =
          q_scale * gate_math::inv_l2norm(sycl::reduce_over_group(sg, q_ss, sycl::plus<>()));
      const float k_rnorm =
          gate_math::inv_l2norm(sycl::reduce_over_group(sg, k_ss, sycl::plus<>()));
      CUTE_UNROLL
      for (int e = 0; e < kF; ++e) {
        q_reg[t][e] *= q_rnorm;
        k_reg[t][e] *= k_rnorm;
      }
    }
  } else {
    CUTE_UNROLL
    for (int t = 0; t < kTokens; ++t) {
      CUTE_UNROLL
      for (int e = 0; e < kF; ++e) q_reg[t][e] *= q_scale;
    }
  }

  // The Gram, uniform: gkk[t][i] = k_i . k_t (i < t), gkq[t][i] = k_i . q_t (i <= t).
  float gkk[kTokens][kTokens];
  float gkq[kTokens][kTokens];
  CUTE_UNROLL
  for (int t = 0; t < kTokens; ++t) {
    CUTE_UNROLL
    for (int i = 0; i <= t; ++i) {
      float kk = 0.0f;
      float kq = 0.0f;
      CUTE_UNROLL
      for (int e = 0; e < kF; ++e) {
        kk += k_reg[i][e] * k_reg[t][e];
        kq += k_reg[i][e] * q_reg[t][e];
      }
      if (i < t) gkk[t][i] = sycl::reduce_over_group(sg, kk, sycl::plus<>());
      gkq[t][i] = sycl::reduce_over_group(sg, kq, sycl::plus<>());
    }
  }

  // P: K value 8 j + e of every q / k row sits on lane j, element e.
  float pk[kTokens];
  float pq[kTokens];
  CUTE_UNROLL
  for (int t = 0; t < kTokens; ++t) pk[t] = pq[t] = 0.0f;
  // The half as a constant, so every broadcast reads a fixed lane.
  auto on_half = [&](auto body) {
    if constexpr (kSplit == 1) {
      body(std::integral_constant<int, 0>{});
    } else if (k_half == 0) {
      body(std::integral_constant<int, 0>{});
    } else {
      body(std::integral_constant<int, kOwnSlices>{});
    }
  };
  on_half([&](auto first_slice) {
    constexpr int kSlice0 = decltype(first_slice)::value;
    CUTE_UNROLL
    for (int j = 0; j < kOwnSlices; ++j) {
      CUTE_UNROLL
      for (int e = 0; e < kF; ++e) {
        const float x = s[j][e];
        CUTE_UNROLL
        for (int t = 0; t < kTokens; ++t) {
          pk[t] = sycl::fma(x, sycl::group_broadcast(sg, k_reg[t][e], kSlice0 + j), pk[t]);
          pq[t] = sycl::fma(x, sycl::group_broadcast(sg, q_reg[t][e], kSlice0 + j), pq[t]);
        }
      }
    }
  });
  if constexpr (kSplit > 1) {
    // Both sub-groups of a block add the two halves in the same order, so their w agree.
    constexpr int kPartFloats = 2 * kTokens * intel::sg_size;
    static_assert(mtp_chunk_f32_scratch_bytes<kTokens, Tile>() ==
                  Tile::sgs_per_group * kPartFloats * sizeof(float));
    float* const part = deepklox::scratch_ptr<float>();
    float* mine = part + sg_id * kPartFloats;
    const float* lo = part + (sg_id - k_half) * kPartFloats;
    const float* hi = lo + kPartFloats;
    CUTE_UNROLL
    for (int t = 0; t < kTokens; ++t) {
      mine[(2 * t) * intel::sg_size + lane] = pk[t];
      mine[(2 * t + 1) * intel::sg_size + lane] = pq[t];
    }
    sycl::group_barrier(item.get_group());
    CUTE_UNROLL
    for (int t = 0; t < kTokens; ++t) {
      pk[t] = lo[(2 * t) * intel::sg_size + lane] + hi[(2 * t) * intel::sg_size + lane];
      pq[t] = lo[(2 * t + 1) * intel::sg_size + lane] + hi[(2 * t + 1) * intel::sg_size + lane];
    }
  }

  float a_cum[kTokens];
  float decay_to[kTokens][kTokens];  // D(t, i), i <= t
  CUTE_UNROLL
  for (int t = 0; t < kTokens; ++t) {
    a_cum[t] = (t == 0 ? 1.0f : a_cum[t - 1]) * alpha[t];
    decay_to[t][t] = 1.0f;
    CUTE_UNROLL
    for (int i = t - 1; i >= 0; --i) decay_to[t][i] = decay_to[t][i + 1] * alpha[i + 1];
  }

  // Per state row (lane): w and o in fp32.
  float w[kTokens];
  CUTE_UNROLL
  for (int t = 0; t < kTokens; ++t) {
    float pred = a_cum[t] * pk[t];
    CUTE_UNROLL
    for (int i = 0; i < t; ++i) pred += decay_to[t][i] * gkk[t][i] * w[i];
    w[t] = beta[t] * (v_row[t] - pred);
    float o = a_cum[t] * pq[t];
    CUTE_UNROLL
    for (int i = 0; i <= t; ++i) o += decay_to[t][i] * gkq[t][i] * w[i];
    if (k_half == 0) p.core_attn_out[out_index(seq_bos + t)] = static_cast<T>(o);
  }

  // S = a_T S0 + sum_t D(T, t) w_t k_t^T, a slice at a time.
  if (out_base != nullptr) {
    const float a_T = a_cum[kTokens - 1];
    float c[kTokens];
    CUTE_UNROLL
    for (int t = 0; t < kTokens; ++t) c[t] = decay_to[kTokens - 1][t] * w[t];
    on_half([&](auto first_slice) {
      constexpr int kSlice0 = decltype(first_slice)::value;
      CUTE_UNROLL
      for (int j = 0; j < kOwnSlices; ++j) {
        CUTE_UNROLL
        for (int e = 0; e < kF; ++e) {
          float x = a_T * s[j][e];
          CUTE_UNROLL
          for (int t = 0; t < kTokens; ++t) {
            x = sycl::fma(c[t], sycl::group_broadcast(sg, k_reg[t][e], kSlice0 + j), x);
          }
          s[j][e] = x;
        }
        if constexpr (!Tile::line_stores) {
          MtpChunkF32Store::copy(s[j],
                                 *reinterpret_cast<MtpChunkF32Slice*>(out_base + row_off + j * kF));
        } else if (j % 2 == 1) {
          // Slices j - 1 and j of a row are one 64 B line. The first message writes the even
          // lane's row (its slice j - 1, its partner's copy of slice j), the second the odd lane's.
          const bool odd = (lane & 1) != 0;
          MtpChunkF32Slice x;
          CUTE_UNROLL
          for (int e = 0; e < kF; ++e)
            x[e] = sycl::permute_group_by_xor(sg, odd ? s[j - 1][e] : s[j][e], 1);
          const size_t line = static_cast<size_t>(slice0 + j - 1 + (odd ? 1 : 0)) * kF;
          const size_t row_a = static_cast<size_t>(odd ? row - 1 : row) * kDim;
          const size_t row_b = static_cast<size_t>(odd ? row : row + 1) * kDim;
          MtpChunkF32Store::copy(odd ? x : s[j - 1],
                                 *reinterpret_cast<MtpChunkF32Slice*>(out_base + row_a + line));
          MtpChunkF32Store::copy(odd ? s[j] : x,
                                 *reinterpret_cast<MtpChunkF32Slice*>(out_base + row_b + line));
        }
      }
    });
  }
#endif
}

}  // namespace deepklox::gdn::detail::recurrent
