/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Xe3p device kernel of gated_delta_rule_verify: the speculative-decode verify
 * step of the gated delta rule with a replay log instead of per-token state
 * checkpoints. See gdn/xe_3/gdn_verify_xe3.h for the contract.
 *
 * Two kernels. Up to 4 tokens (2 to 4 on an fp32 pool) on at least
 * kRowMajorMinHeads heads, verify_rows_kernel (row by row, see there);
 * otherwise verify_kernel:
 *
 * Mapping. One work-group per (sequence, v-head) covers all V rows of the head:
 * sub-group s owns rows [R s, R s + R), lane l owns columns [8 l, 8 l + 8) of
 * each (head_k_dim 128), so every fp32 state message is one full-line d32x8
 * per lane (a bf16 pool halves it). The state is read once and written once
 * (the state after the
 * first token); all token inputs, gates and log entries are loaded up front,
 * except that launches for more than 4 tokens read q, k and the logged keys
 * again where they are used.
 *
 * Per token the sub-group needs one dot product per row for the prediction and
 * one for the output. Both use the same state (token t's output and token
 * t+1's prediction), so one pass takes both, and a transposed reduction leaves
 * the sum of row j in lanes [j * 16 / R, (j + 1) * 16 / R). Gates (one lane
 * per token) and q/k norms (one transposed reduction for all vectors) are
 * lane-parallel.
 *
 * Replay. Log entry e of a sequence, in log slot log_slots[s, e], holds token
 * e + 1 of that sequence's previous verify: the decay alpha, the per-row
 * update w = beta (v - alpha S k) and the raw bf16 key. Applying entries
 * 0..n-1 to the stored state with the token loop's own arithmetic
 * (rank1_update, the same normalization) reproduces bit for bit the state the
 * previous launch had after token n, i.e. after n + 1 accepted tokens. With a
 * bf16 pool the stored state is rounded, so the replay reproduces it only to
 * bf16 rounding, as a bf16 decode step does.
 **************************************************************************************************/
#pragma once

#include <sycl/sycl.hpp>

#include <cute/config.hpp>
#include <cute/tensor.hpp>

#include <type_traits>
#include <utility>

#include <cute/atom/copy_traits_xe_load_store.hpp>

#include "cutlass/bfloat16.h"

#include "gdn/kernels/gdn_decode/xe35_gdn_gate_math.hpp"
#include "register_policy.h"
#include "gdn/kernels/xe35_bf16.hpp"
#include "sycl_launch.h"

namespace deepklox::gdn::verify {

using ::deepklox::gdn::detail::to_float;

constexpr int kSubGroup = 16;
constexpr int kHeadKDim = 128;
constexpr int kColsPerLane = kHeadKDim / kSubGroup;
constexpr int kRowsPerSubGroup = 8;

using bf16 = cutlass::bfloat16_t;

/* How the pool moves each lane's 8-value row slice: element accesses, or one
 * message per slice (d32x8 for fp32, d32x4 for bf16) from slots aligned to the
 * slice (32 B or 16 B). A sub-group's 16 slices are contiguous (512 B or
 * 256 B), whole 64 B lines only from a 64 B aligned slot, which L2-uncached
 * stores need; other slots store write-back. */
enum class StateMsg { kScalar, kWriteBack, kL2Bypass };

struct Params {
  const bf16 *q; // [tokens, Hk, K]
  const bf16 *k; // [tokens, Hk, K]
  const bf16 *v; // [tokens, HV, V]
  // Fused gates: a, b, A_log and dt_bias, with g and beta nullptr. Precomputed
  // gates: g and beta, the other four unused.
  const bf16 *a;          // [tokens, HV] raw decay logits
  const bf16 *b;          // [tokens, HV] raw beta logits
  const float *A_log;     // [HV]
  const float *dt_bias;   // [HV]
  const float *g;         // [tokens, HV] decay (exp space)
  const float *beta;      // [tokens, HV] post-sigmoid update gate
  const int *cu_seqlens;  // [B + 1], or nullptr: `width` tokens per sequence
  const int *state_slots; // [B, width]
  int width;
  void *state;           // [pool, HV, V, K] float32 or bfloat16
  int64_t state_stride;  // elements between pool slots
  float *log;            // replay log pool, or nullptr
  int64_t log_stride;    // floats between log slots
  const int *log_slots;  // [B, width - 1], or nullptr
  const int *num_replay; // [B], or nullptr
  bf16 *out;             // [tokens, HV, V]
  int num_k_heads;
  int num_v_heads;
  int head_v_dim;
  float q_scale;
  bool use_qk_l2norm;
};

/// Floats one log slot (one entry) holds: per v-head, V updates, K bf16 keys,
/// one decay.
inline int64_t log_floats(int num_v_heads, int head_v_dim) {
  return static_cast<int64_t>(num_v_heads) * (head_v_dim + kHeadKDim / 2 + 1);
}

// Gate and norm math shared with the decode / MTP kernel.
using deepklox::gdn::detail::gate_math::act_sigmoid;
using deepklox::gdn::detail::gate_math::decay;
using deepklox::gdn::detail::gate_math::decay_rate;
using deepklox::gdn::detail::gate_math::inv_l2norm;

// The state update of the token loop and of the replay; one definition keeps
// them bit-equal.
CUTE_DEVICE float rank1_update(float s, float alpha, float w, float k) {
  return sycl::fma(w, k, alpha * s);
}

// Lane l receives the sub-group sum of x[l / (16 / N)] (reduce-scatter by
// butterflies).
template <int N, class SG>
CUTE_DEVICE float transpose_reduce(SG const &sg, int lane, float (&x)[N]) {
  static_assert(N >= 1 && N <= kSubGroup && (N & (N - 1)) == 0);
  int n = N;
  CUTE_UNROLL
  for (int d = kSubGroup / 2; d >= 1; d /= 2) {
    if (n > 1) {
      const int half = n / 2;
      const bool upper = (lane & d) != 0;
      CUTE_UNROLL
      for (int i = 0; i < N / 2; ++i) {
        if (i < half) {
          const float lo = x[i], hi = x[i + half];
          x[i] = (upper ? hi : lo) +
                 sycl::permute_group_by_xor(sg, upper ? lo : hi, d);
        }
      }
      n = half;
    } else {
      x[0] += sycl::permute_group_by_xor(sg, x[0], d);
    }
  }
  return x[0];
}

/* Moves this lane's 8-value slice of one state row between the pool and fp32
 * registers, as kMsg says. Reads stay out of L2 (a verify never re-reads its
 * state); stores write through from 64 B aligned slots and write back from the
 * others. */
template <typename StateT, StateMsg kMsg>
CUTE_DEVICE void load_state_slice(const StateT *src,
                                  float (&dst)[kColsPerLane]) {
  static_assert(kMsg == StateMsg::kScalar || kColsPerLane == 8);
  if constexpr (std::is_same_v<StateT, float> && kMsg != StateMsg::kScalar) {
    using namespace cute;
    using Slice = intel::vector_t<float, 8>;
    using LoadAtom =
        Copy_Atom<XE_LOAD<Slice, Slice, XeLoadCachePolicy::kCA_UC_UC>, float>;
    copy(LoadAtom{}, make_tensor(make_gmem_ptr(src), Layout<_8>{}),
         make_tensor(make_rmem_ptr(dst), Layout<_8>{}));
  } else if constexpr (kMsg != StateMsg::kScalar) {
    using Bf16Slice = cute::intel::vector_t<uint32_t, 4>;
    Bf16Slice packed;
    cute::XE_LOAD<Bf16Slice, Bf16Slice, cute::XeLoadCachePolicy::kCA_UC_UC>::
        copy(*reinterpret_cast<Bf16Slice const *>(src), packed);
    CUTE_UNROLL
    for (int i = 0; i < 4; ++i) {
      dst[2 * i] = sycl::bit_cast<float>(packed[i] << 16);
      dst[2 * i + 1] = sycl::bit_cast<float>(packed[i] & 0xffff0000u);
    }
  } else {
    CUTE_UNROLL
    for (int i = 0; i < kColsPerLane; ++i)
      dst[i] = to_float(src[i]);
  }
}

template <typename StateT, StateMsg kMsg>
CUTE_DEVICE void store_state_slice(StateT *dst, float (&src)[kColsPerLane]) {
  static_assert(kMsg == StateMsg::kScalar || kColsPerLane == 8);
  constexpr auto kStorePolicy = kMsg == StateMsg::kL2Bypass
                                    ? cute::XeStoreCachePolicy::kWT_UC_UC
                                    : cute::XeStoreCachePolicy::kUC_WB_UC;
  if constexpr (std::is_same_v<StateT, float> && kMsg != StateMsg::kScalar) {
    using namespace cute;
    using Slice = intel::vector_t<float, 8>;
    using StoreAtom = Copy_Atom<XE_STORE<Slice, Slice, kStorePolicy>, float>;
    copy(StoreAtom{}, make_tensor(make_rmem_ptr(src), Layout<_8>{}),
         make_tensor(make_gmem_ptr(dst), Layout<_8>{}));
  } else if constexpr (kMsg != StateMsg::kScalar) {
    using Bf16Slice = cute::intel::vector_t<uint32_t, 4>;
    Bf16Slice packed;
    CUTE_UNROLL
    for (int i = 0; i < 4; ++i) {
      const uint32_t lo = StateT(src[2 * i]).raw();
      const uint32_t hi = StateT(src[2 * i + 1]).raw();
      packed[i] = lo | (hi << 16);
    }
    cute::XE_STORE<Bf16Slice, Bf16Slice, kStorePolicy>::copy(
        packed, *reinterpret_cast<Bf16Slice *>(dst));
  } else {
    CUTE_UNROLL
    for (int i = 0; i < kColsPerLane; ++i)
      dst[i] = static_cast<StateT>(src[i]);
  }
}

/* Replay log slot layout (one entry): w [HV, V] fp32, keys [HV, K] bf16,
 * alpha [HV] fp32; entry points to the slot, vh is the v-head. */
CUTE_DEVICE float *log_w(float *entry, int vh, int V) {
  return entry + static_cast<int64_t>(vh) * V;
}
CUTE_DEVICE bf16 *log_key(float *entry, int vh, int HV, int V) {
  return reinterpret_cast<bf16 *>(entry + static_cast<int64_t>(HV) * V) +
         static_cast<int64_t>(vh) * kHeadKDim;
}
CUTE_DEVICE float *log_alpha(float *entry, int vh, int HV, int V) {
  return entry + static_cast<int64_t>(HV) * (V + kHeadKDim / 2) + vh;
}

CUTE_DEVICE float sum_sq(bf16 const (&x)[kColsPerLane]) {
  float s = 0.0f;
  CUTE_UNROLL
  for (int i = 0; i < kColsPerLane; ++i) {
    const float f = to_float(x[i]);
    s = sycl::fma(f, f, s);
  }
  return s;
}

/* Inverse norms of vectors 16 g.. 16 g + 15 of [k_0.., q_0.., replayed k_0..]
 * (MT keys, MT queries, then the replayed keys): lane i returns vector
 * 16 g + i's, a query's times q_scale. ss[i] is this lane's sum of squares of
 * vector 16 g + i over its columns. */
template <int MT, class SG>
CUTE_DEVICE float inv_norm_group(SG const &sg, int lane, Params const &p, int g,
                                 float (&ss)[kSubGroup]) {
  float rn = transpose_reduce<kSubGroup>(sg, lane, ss);
  rn = p.use_qk_l2norm ? inv_l2norm(rn) : 1.0f;
  const int idx = g * kSubGroup + lane;
  if (idx >= MT && idx < 2 * MT)
    rn *= p.q_scale;
  return rn;
}

/* MT: tokens per sequence the registers are sized for (width <= MT).
 * StateT: dtype of the recurrent-state pool, float or bf16. The arithmetic is
 * fp32 either way; a bf16 pool only rounds the state on every store.
 * kMsg: how the pool moves each lane row slice (StateMsg). */
template <int MT, typename StateT, StateMsg kMsg>
CUTE_DEVICE void verify_kernel(Params const &p) {
  constexpr int K = kHeadKDim;
  constexpr int KB = kColsPerLane;
  constexpr int R = kRowsPerSubGroup;
  constexpr int ME = MT - 1; // log entries
  constexpr int MEA = ME > 0 ? ME : 1;
  constexpr int LPR = kSubGroup / R; // lanes per reduced row
  constexpr int NS = 2 * MT + ME;    // squared norms: k_t, q_t, replayed k_e
  constexpr int NG = (NS + kSubGroup - 1) / kSubGroup;
  // Up to 4 tokens, every token's q/k and every replayed key stay in registers
  // from the up-front loads. With more they do not fit in the 256 GRF next to
  // the state (the compiler spills), so wider launches read each of those
  // vectors again where it is used; the norm pass has read each one already.
  // The arithmetic is the same.
  constexpr bool kHold = MT <= 4;
  constexpr int MTH = kHold ? MT : 1;
  constexpr int MEH = kHold ? MEA : 1;

  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  auto sg = item.get_sub_group();
  const int seq = static_cast<int>(item.get_group(0));
  const int vh = static_cast<int>(item.get_group(1));
  const int sg_id = static_cast<int>(sg.get_group_linear_id());
  const int lane = static_cast<int>(sg.get_local_linear_id());
  const int HV = p.num_v_heads;
  const int V = p.head_v_dim;
  const int kh = vh / (HV / p.num_k_heads);
  const int row0 = sg_id * R;
  const int my_row =
      row0 + lane / LPR; // the row whose reduced sums this lane holds
  const bool row_writer = lane % LPR == 0;
  const int col0 = lane * KB;
  const int64_t head_state = static_cast<int64_t>(V) * K;

  int bos = seq * p.width;
  int len = p.width;
  if (p.cu_seqlens != nullptr) {
    bos = p.cu_seqlens[seq];
    len = sycl::min(p.cu_seqlens[seq + 1] - bos, p.width);
  }
  const int *slots = p.state_slots + static_cast<int64_t>(seq) * p.width;
  const int base = slots[0];
  auto out_ptr = [&](int token) {
    return p.out + (static_cast<int64_t>(token) * HV + vh) * V + my_row;
  };
  // Offset of this lane's columns of token t's q and k.
  auto qk_offset = [&](int t) {
    return (static_cast<int64_t>(bos + t) * p.num_k_heads + kh) * K + col0;
  };
  // Reads this lane's columns of token t's q or k (x = p.q or p.k), or of a log
  // key.
  auto load_qk = [&](const bf16 *x, int t, bf16(&dst)[KB]) {
    const int64_t qk = qk_offset(t);
    CUTE_UNROLL
    for (int i = 0; i < KB; ++i)
      dst[i] = x[qk + i];
  };
  auto load_key = [&](const bf16 *ke, bf16(&dst)[KB]) {
    CUTE_UNROLL
    for (int i = 0; i < KB; ++i)
      dst[i] = ke[col0 + i];
  };
  // Both returns are uniform per work-group and precede its barrier.
  if (base < 0) {
    for (int t = 0; t < len; ++t) {
      if (row_writer)
        *out_ptr(bos + t) = bf16(0.0f);
    }
    return;
  }
  if (len <= 0)
    return;

  // ---- every global read up front ----
  StateT *const S_base = static_cast<StateT *>(p.state) +
                         static_cast<int64_t>(base) * p.state_stride +
                         vh * head_state;
  float S[R][KB];
  CUTE_UNROLL
  for (int j = 0; j < R; ++j)
    load_state_slice<StateT, kMsg>(S_base + (row0 + j) * K + col0, S[j]);
  // The log of a sequence ends at its first negative log slot.
  const int E = p.width - 1;
  const int *lslots = p.log_slots + static_cast<int64_t>(seq) * E;
  int entries = 0;
  if (p.log != nullptr && p.log_slots != nullptr) {
    while (entries < E && lslots[entries] >= 0)
      ++entries;
  }
  const bool logged = entries > 0;
  auto entry = [&](int e) {
    return p.log + static_cast<int64_t>(lslots[e]) * p.log_stride;
  };
  auto entry_w = [&](int e) { return log_w(entry(e), vh, V); };
  auto entry_k = [&](int e) { return log_key(entry(e), vh, HV, V); };
  auto entry_alpha = [&](int e) { return log_alpha(entry(e), vh, HV, V); };
  int replay = 0;
  if (logged && p.num_replay != nullptr)
    replay = sycl::clamp(p.num_replay[seq], 0, entries);
  // Lane-parallel scalars: lane e holds replayed entry e's decay, lane t token
  // t's gate logits, the lanes of row j its value and its replayed updates.
  float l_ralpha = 1.0f;
  if (lane < replay)
    l_ralpha = *entry_alpha(lane);
  float l_rw[MEA];
  bf16 r_k[MEH][KB];
  CUTE_UNROLL
  for (int e = 0; e < MEA; ++e) {
    l_rw[e] = 0.0f;
    if constexpr (kHold) {
      CUTE_UNROLL
      for (int i = 0; i < KB; ++i)
        r_k[e][i] = bf16(0.0f);
    }
    if (e < replay) {
      l_rw[e] = entry_w(e)[my_row];
      if constexpr (kHold)
        load_key(entry_k(e), r_k[e]);
    }
  }
  bf16 t_q[MTH][KB], t_k[MTH][KB];
  float l_v[MT];
  CUTE_UNROLL
  for (int t = 0; t < MT; ++t) {
    if constexpr (kHold) {
      CUTE_UNROLL
      for (int i = 0; i < KB; ++i)
        t_q[t][i] = t_k[t][i] = bf16(0.0f);
    }
    l_v[t] = 0.0f;
    if (t < len) {
      if constexpr (kHold) {
        // q and k loads interleaved: two load_qk calls in a row spill more
        // at MT = 4.
        const int64_t qk = qk_offset(t);
        CUTE_UNROLL
        for (int i = 0; i < KB; ++i) {
          t_q[t][i] = p.q[qk + i];
          t_k[t][i] = p.k[qk + i];
        }
      }
      l_v[t] = to_float(
          p.v[(static_cast<int64_t>(bos + t) * HV + vh) * V + my_row]);
    }
  }
  const bool gates_precomputed = p.g != nullptr;
  float l_a = 0.0f, l_b = 0.0f;
  if (lane < len) {
    const int64_t gi = static_cast<int64_t>(bos + lane) * HV + vh;
    if (gates_precomputed) {
      l_a = sycl::fmax(p.g[gi], 1e-30f); // floored as in decode and MTP
      l_b = p.beta[gi];
    } else {
      l_a = to_float(p.a[gi]);
      l_b = to_float(p.b[gi]);
    }
  }

  auto bcast = [&](float x, int src) {
    return sycl::select_from_group(sg, x, src);
  };

  // ---- gates: lane t computes token t's ----
  float l_alpha = l_a, l_beta = l_b;
  if (!gates_precomputed) {
    l_alpha = decay(l_a, p.dt_bias[vh], decay_rate(p.A_log[vh]));
    l_beta = act_sigmoid(l_b);
  }

  // ---- inverse norms: [k_0.., q_0.., replayed k_0..], lane-parallel per group
  // of 16 ----
  float l_rn[NG];
  CUTE_UNROLL
  for (int g = 0; g < NG; ++g) {
    float ss[kSubGroup];
    CUTE_UNROLL
    for (int i = 0; i < kSubGroup; ++i) {
      const int idx = g * kSubGroup + i;
      float s = 0.0f;
      if constexpr (kHold) {
        if (idx < MT) {
          s = sum_sq(t_k[idx]);
        } else if (idx < 2 * MT) {
          s = sum_sq(t_q[idx - MT]);
        } else if (idx < NS) {
          s = sum_sq(r_k[idx - 2 * MT]);
        }
      } else {
        // A vector past len or replay is not read; it sums to 0, as its zeros
        // do above.
        bf16 x[KB];
        if (idx < MT) {
          if (idx < len) {
            load_qk(p.k, idx, x);
            s = sum_sq(x);
          }
        } else if (idx < 2 * MT) {
          if (idx - MT < len) {
            load_qk(p.q, idx - MT, x);
            s = sum_sq(x);
          }
        } else if (idx < NS) {
          if (idx - 2 * MT < replay) {
            load_key(entry_k(idx - 2 * MT), x);
            s = sum_sq(x);
          }
        }
      }
      ss[i] = s;
    }
    l_rn[g] = inv_norm_group<MT>(sg, lane, p, g, ss);
  }
  auto inv_norm = [&](int idx) {
    return bcast(l_rn[idx / kSubGroup], idx % kSubGroup);
  };
  // This lane's bf16 columns of token t's q or k (x = p.q or p.k, held = t_q or
  // t_k), or of replayed key e: the up-front registers when kHold, else read
  // again into the caller's buf. With scaled, one definition of the load and
  // scale keeps the replay and the token loop bit-equal.
  auto qk_cols = [&](const bf16 *x, bf16 const(&held)[MTH][KB], int t,
                     bf16(&buf)[KB]) -> bf16 const(&)[KB] {
    if constexpr (kHold) {
      return held[t];
    } else {
      load_qk(x, t, buf);
      return buf;
    }
  };
  auto key_cols = [&](int e, bf16(&buf)[KB]) -> bf16 const(&)[KB] {
    if constexpr (kHold) {
      return r_k[e];
    } else {
      load_key(entry_k(e), buf);
      return buf;
    }
  };
  auto scaled = [&](bf16 const(&x)[KB], float rn, float(&dst)[KB]) {
    CUTE_UNROLL
    for (int i = 0; i < KB; ++i)
      dst[i] = to_float(x[i]) * rn;
  };

  // ---- replay the accepted tail of the previous verify ----
  CUTE_UNROLL
  for (int e = 0; e < ME; ++e) {
    if (e < replay) {
      const float rn = inv_norm(2 * MT + e);
      const float alpha = bcast(l_ralpha, e);
      float kd[KB];
      bf16 buf[KB];
      scaled(key_cols(e, buf), rn, kd);
      CUTE_UNROLL
      for (int j = 0; j < R; ++j) {
        const float wj = bcast(l_rw[e], j * LPR);
        CUTE_UNROLL
        for (int i = 0; i < KB; ++i)
          S[j][i] = rank1_update(S[j][i], alpha, wj, kd[i]);
      }
    }
  }

  // The replayed keys and decays are consumed: the log writes below cannot race
  // them.
  if (logged)
    sycl::group_barrier(item.get_group());

  auto store_state = [&](StateT *dst) {
    CUTE_UNROLL
    for (int j = 0; j < R; ++j)
      store_state_slice<StateT, kMsg>(dst + (row0 + j) * K + col0, S[j]);
  };

  // ---- tokens ----
  float w_log[MT];
  float kd[KB];
  {
    const float rn = inv_norm(0);
    bf16 buf[KB];
    scaled(qk_cols(p.k, t_k, 0, buf), rn, kd);
  }
  float pk[R];
  CUTE_UNROLL
  for (int j = 0; j < R; ++j) {
    float acc = 0.0f;
    CUTE_UNROLL
    for (int i = 0; i < KB; ++i)
      acc = sycl::fma(S[j][i], kd[i], acc);
    pk[j] = acc;
  }
  float l_pred = transpose_reduce<R>(sg, lane, pk);
  CUTE_UNROLL
  for (int t = 0; t < MT; ++t) {
    w_log[t] = 0.0f;
    if (t < len) {
      const float alpha = bcast(l_alpha, t);
      const float l_w = bcast(l_beta, t) * (l_v[t] - alpha * l_pred);
      w_log[t] = l_w;
      CUTE_UNROLL
      for (int j = 0; j < R; ++j) {
        const float wj = bcast(l_w, j * LPR);
        CUTE_UNROLL
        for (int i = 0; i < KB; ++i)
          S[j][i] = rank1_update(S[j][i], alpha, wj, kd[i]);
      }
      if (t == 0) {
        store_state(S_base);
      } else if (const int slot = slots[t]; slot >= 0) {
        store_state(static_cast<StateT *>(p.state) +
                    static_cast<int64_t>(slot) * p.state_stride +
                    vh * head_state);
      }
      // One pass over the state: token t's output and token t + 1's prediction.
      float qd[KB];
      const float qrn = inv_norm(MT + t);
      {
        bf16 buf[KB];
        scaled(qk_cols(p.q, t_q, t, buf), qrn, qd);
      }
      const bool next = t + 1 < MT && t + 1 < len;
      if (next) {
        const float rn = inv_norm(t + 1);
        bf16 buf[KB];
        scaled(qk_cols(p.k, t_k, t + 1, buf), rn, kd);
      }
      float po[R];
      CUTE_UNROLL
      for (int j = 0; j < R; ++j) {
        float o = 0.0f, pr = 0.0f;
        CUTE_UNROLL
        for (int i = 0; i < KB; ++i) {
          o = sycl::fma(S[j][i], qd[i], o);
          pr = sycl::fma(S[j][i], kd[i], pr);
        }
        po[j] = o;
        pk[j] = pr;
      }
      const float l_o = transpose_reduce<R>(sg, lane, po);
      if (row_writer)
        *out_ptr(bos + t) = bf16(l_o);
      if (next)
        l_pred = transpose_reduce<R>(sg, lane, pk);
    }
  }

  if (logged) {
    CUTE_UNROLL
    for (int t = 1; t < MT; ++t) {
      if (t < len && t <= entries) {
        const int e = t - 1;
        if (row_writer)
          entry_w(e)[my_row] = w_log[t];
        if (sg_id == 0) {
          bf16 *ke = entry_k(e);
          if constexpr (kHold) {
            CUTE_UNROLL
            for (int i = 0; i < KB; ++i)
              ke[col0 + i] = t_k[t][i];
          } else {
            bf16 x[KB];
            load_qk(p.k, t, x);
            CUTE_UNROLL
            for (int i = 0; i < KB; ++i)
              ke[col0 + i] = x[i];
          }
        }
      }
    }
    if (sg_id == 0 && lane >= 1 && lane < len && lane <= entries)
      *entry_alpha(lane - 1) = l_alpha;
  }
}

/* Row-major verify, up to 4 tokens: sub-group s owns Rows rows, lane l
 * columns [8 l, 8 l + 8). Groups of Group rows take the replay and every token
 * in turn and are stored; rows are independent straight-line chains the
 * compiler can overlap. The arithmetic is verify_kernel's (rank1_update, the
 * same dot order, the xor 8/4/2/1 reduction tree); the compiler may still
 * contract the two differently, so results can differ from it in the last
 * bit. */
template <int Window, int Group, int Rows> struct RowTile {
  // State rows held in registers. A finished group's slots load the rows one
  // window on: with two groups per window the next group's rows load while a
  // group computes, with one group only after the previous group is done.
  static constexpr int window = Window;
  // Rows per transposed reduction: fewer shuffles per row than one sum each.
  static constexpr int group = Group;
  // State rows per sub-group (lane l holds the scalars of rows l + 16 h).
  static constexpr int rows = Rows;
};
using RowTile16 = RowTile<8, 4, 16>;
// fp32 pools at 3-4 tokens on many heads: half the sub-groups, so half their
// fixed q / k, gate and norm work.
using RowTile32 = RowTile<8, 8, 32>;
constexpr int kRowMajorMaxTokens = 4;
// Fewer heads (B * HV) keep verify_kernel: twice the sub-groups per head.
constexpr int64_t kRowMajorMinHeads = 96;
constexpr int64_t kRowMajor32MinHeads = 4096;

template <int MT, typename StateT, StateMsg kMsg, class Tile>
CUTE_DEVICE void verify_rows_kernel(Params const &p) {
  static_assert(MT <= kRowMajorMaxTokens);
  constexpr int K = kHeadKDim;
  constexpr int KB = kColsPerLane;
  constexpr int R = Tile::rows;
  constexpr int RPL = R / kSubGroup; // rows per lane for per-row scalars
  static_assert(R % kSubGroup == 0);
  constexpr int W = Tile::window;
  constexpr int ME = MT - 1; // log entries
  constexpr int MEA = ME > 0 ? ME : 1;
  constexpr int NS = 2 * MT + ME; // squared norms: k_t, q_t, replayed k_e
  constexpr int NG = (NS + kSubGroup - 1) / kSubGroup;

  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  auto sg = item.get_sub_group();
  const int seq = item.get_group(0);
  const int vh = item.get_group(1);
  const int sg_id = sg.get_group_linear_id();
  const int lane = sg.get_local_linear_id();
  const int HV = p.num_v_heads;
  const int V = p.head_v_dim;
  const int kh = vh / (HV / p.num_k_heads);
  const int row0 = sg_id * R;
  // Per-row scalars: lane l holds rows row0 + l + 16 h, h < RPL.
  auto my_row = [&](int h) { return row0 + h * kSubGroup + lane; };
  const int col0 = lane * KB;
  const int64_t head_state = static_cast<int64_t>(V) * K;

  int bos = seq * p.width;
  int len = p.width;
  if (p.cu_seqlens != nullptr) {
    bos = p.cu_seqlens[seq];
    len = sycl::min(p.cu_seqlens[seq + 1] - bos, p.width);
  }
  const int *slots = p.state_slots + static_cast<int64_t>(seq) * p.width;
  const int base = slots[0];
  auto out_ptr = [&](int token, int h) {
    return p.out + (static_cast<int64_t>(token) * HV + vh) * V + my_row(h);
  };
  auto qk_offset = [&](int t) {
    return (static_cast<int64_t>(bos + t) * p.num_k_heads + kh) * K + col0;
  };
  // Both returns are uniform per work-group and precede its barrier.
  if (base < 0) {
    for (int t = 0; t < len; ++t) {
      CUTE_UNROLL
      for (int h = 0; h < RPL; ++h)
        *out_ptr(bos + t, h) = bf16(0.0f);
    }
    return;
  }
  if (len <= 0)
    return;

  StateT *const S_base = static_cast<StateT *>(p.state) +
                         static_cast<int64_t>(base) * p.state_stride +
                         vh * head_state;
  auto row_offset = [&](int row) {
    return static_cast<int64_t>(row) * K + col0;
  };

  // The first Window rows go out first: the input loads and norms hide them.
  float S_win[W][KB];
  CUTE_UNROLL
  for (int j = 0; j < W; ++j)
    load_state_slice<StateT, kMsg>(S_base + row_offset(row0 + j), S_win[j]);

  // The log of a sequence ends at its first negative log slot.
  const int E = p.width - 1;
  const int *lslots = p.log_slots + static_cast<int64_t>(seq) * E;
  int entries = 0;
  if (p.log != nullptr && p.log_slots != nullptr) {
    while (entries < E && lslots[entries] >= 0)
      ++entries;
  }
  const bool logged = entries > 0;
  auto entry = [&](int e) {
    return p.log + static_cast<int64_t>(lslots[e]) * p.log_stride;
  };
  auto entry_w = [&](int e) { return log_w(entry(e), vh, V); };
  auto entry_k = [&](int e) { return log_key(entry(e), vh, HV, V); };
  auto entry_alpha = [&](int e) { return log_alpha(entry(e), vh, HV, V); };
  int replay = 0;
  if (logged && p.num_replay != nullptr)
    replay = sycl::clamp(p.num_replay[seq], 0, entries);
  // Lane-parallel scalars: lane e holds replayed entry e's decay, lane t token
  // t's gate logits, lane l row row0 + l's value and replayed updates.
  float l_ralpha = 1.0f;
  if (lane < replay)
    l_ralpha = *entry_alpha(lane);
  float l_rw[MEA][RPL];
  bf16 r_k[MEA][KB];
  CUTE_UNROLL
  for (int e = 0; e < MEA; ++e) {
    CUTE_UNROLL
    for (int h = 0; h < RPL; ++h)
      l_rw[e][h] = 0.0f;
    CUTE_UNROLL
    for (int i = 0; i < KB; ++i)
      r_k[e][i] = bf16(0.0f);
    if (e < replay) {
      CUTE_UNROLL
      for (int h = 0; h < RPL; ++h)
        l_rw[e][h] = entry_w(e)[my_row(h)];
      const bf16 *ke = entry_k(e);
      CUTE_UNROLL
      for (int i = 0; i < KB; ++i)
        r_k[e][i] = ke[col0 + i];
    }
  }
  bf16 t_q[MT][KB], t_k[MT][KB];
  float l_v[MT][RPL];
  CUTE_UNROLL
  for (int t = 0; t < MT; ++t) {
    CUTE_UNROLL
    for (int i = 0; i < KB; ++i)
      t_q[t][i] = t_k[t][i] = bf16(0.0f);
    CUTE_UNROLL
    for (int h = 0; h < RPL; ++h)
      l_v[t][h] = 0.0f;
    if (t < len) {
      const int64_t qk = qk_offset(t);
      CUTE_UNROLL
      for (int i = 0; i < KB; ++i) {
        t_q[t][i] = p.q[qk + i];
        t_k[t][i] = p.k[qk + i];
      }
      CUTE_UNROLL
      for (int h = 0; h < RPL; ++h)
        l_v[t][h] = to_float(
            p.v[(static_cast<int64_t>(bos + t) * HV + vh) * V + my_row(h)]);
    }
  }
  const bool gates_precomputed = p.g != nullptr;
  float l_a = 0.0f, l_b = 0.0f;
  if (lane < len) {
    const int64_t gi = static_cast<int64_t>(bos + lane) * HV + vh;
    if (gates_precomputed) {
      l_a = sycl::fmax(p.g[gi], 1e-30f); // floored as in decode and MTP
      l_b = p.beta[gi];
    } else {
      l_a = to_float(p.a[gi]);
      l_b = to_float(p.b[gi]);
    }
  }
  auto bcast = [&](float x, int src) {
    return sycl::select_from_group(sg, x, src);
  };

  float l_alpha = l_a, l_beta = l_b;
  if (!gates_precomputed) {
    l_alpha = decay(l_a, p.dt_bias[vh], decay_rate(p.A_log[vh]));
    l_beta = act_sigmoid(l_b);
  }

  // Inverse norms: [k_0.., q_0.., replayed k_0..].
  float l_rn[NG];
  CUTE_UNROLL
  for (int g = 0; g < NG; ++g) {
    float ss[kSubGroup];
    CUTE_UNROLL
    for (int i = 0; i < kSubGroup; ++i) {
      const int idx = g * kSubGroup + i;
      float s = 0.0f;
      if (idx < MT) {
        s = sum_sq(t_k[idx]);
      } else if (idx < 2 * MT) {
        s = sum_sq(t_q[idx - MT]);
      } else if (idx < NS) {
        s = sum_sq(r_k[idx - 2 * MT]);
      }
      ss[i] = s;
    }
    l_rn[g] = inv_norm_group<MT>(sg, lane, p, g, ss);
  }
  auto inv_norm = [&](int idx) {
    return bcast(l_rn[idx / kSubGroup], idx % kSubGroup);
  };
  // Scaled fp32 keys and queries, shared by every row.
  float kd[MT][KB], qd[MT][KB], kr[MEA][KB];
  float alpha[MT], beta[MT], ralpha[MEA];
  CUTE_UNROLL
  for (int t = 0; t < MT; ++t) {
    const float krn = inv_norm(t), qrn = inv_norm(MT + t);
    CUTE_UNROLL
    for (int i = 0; i < KB; ++i) {
      kd[t][i] = to_float(t_k[t][i]) * krn;
      qd[t][i] = to_float(t_q[t][i]) * qrn;
    }
    alpha[t] = bcast(l_alpha, t);
    beta[t] = bcast(l_beta, t);
  }
  CUTE_UNROLL
  for (int e = 0; e < MEA; ++e) {
    const float rn = inv_norm(2 * MT + e);
    CUTE_UNROLL
    for (int i = 0; i < KB; ++i)
      kr[e][i] = to_float(r_k[e][i]) * rn;
    ralpha[e] = bcast(l_ralpha, e);
  }
  /* Branch-free rows: a token past len decays by 1 and adds nothing (beta 0),
   * an entry past replay too (its decay lane holds 1, its w and key are 0), so
   * every row runs the same straight-line code and the compiler can overlap the
   * independent rows; a branch per row and token splits them apart. The
   * identity update fma(0, 0, 1 * s) leaves the value of s unchanged (-0
   * becomes +0). */
  CUTE_UNROLL
  for (int t = 0; t < MT; ++t) {
    if (t >= len) {
      alpha[t] = 1.0f;
      beta[t] = 0.0f;
    }
  }
  // Checkpoint slots of tokens 1.., uniform per work-group.
  int ckpt[MT];
  bool any_ckpt = false;
  CUTE_UNROLL
  for (int t = 0; t < MT; ++t) {
    ckpt[t] = (t >= 1 && t < len) ? slots[t] : -1;
    any_ckpt = any_ckpt || ckpt[t] >= 0;
  }

  float o_mine[MT][RPL], w_mine[MT][RPL];
  CUTE_UNROLL
  for (int t = 0; t < MT; ++t) {
    CUTE_UNROLL
    for (int h = 0; h < RPL; ++h)
      o_mine[t][h] = w_mine[t][h] = 0.0f;
  }
  /* Tile::group rows at a time, one instance per group (pack expansion: a
   * run-time row index would move the window out of registers). G rows share
   * a transposed reduction that leaves row r's sum on lanes
   * [16 r / G, 16 (r + 1) / G). */
  constexpr int G = Tile::group;
  static_assert(G > 1 && W % G == 0 && R % G == 0 && W <= R);
  auto update_group = [&](auto group_tag, auto ckpt_tag) {
    constexpr int j0 = decltype(group_tag)::value * G;
    constexpr bool kCkpt = decltype(ckpt_tag)::value;
    constexpr int LPR = kSubGroup / G;
    auto row = [&](int r) -> float(&)[KB] { return S_win[(j0 + r) % W]; };
    CUTE_UNROLL
    for (int e = 0; e < ME; ++e) {
      CUTE_UNROLL
      for (int r = 0; r < G; ++r) {
        const float wj = sycl::group_broadcast(
            sg, l_rw[e][(j0 + r) / kSubGroup], (j0 + r) % kSubGroup);
        CUTE_UNROLL
        for (int i = 0; i < KB; ++i)
          row(r)[i] = rank1_update(row(r)[i], ralpha[e], wj, kr[e][i]);
      }
    }
    CUTE_UNROLL
    for (int t = 0; t < MT; ++t) {
      float pk[G];
      CUTE_UNROLL
      for (int r = 0; r < G; ++r) {
        float pr = 0.0f;
        CUTE_UNROLL
        for (int i = 0; i < KB; ++i)
          pr = sycl::fma(row(r)[i], kd[t][i], pr);
        pk[r] = pr;
      }
      const float l_pred = transpose_reduce<G>(sg, lane, pk);
      CUTE_UNROLL
      for (int r = 0; r < G; ++r) {
        float(&s)[KB] = row(r);
        const float pred = bcast(l_pred, r * LPR);
        const float vj = sycl::group_broadcast(sg, l_v[t][(j0 + r) / kSubGroup],
                                               (j0 + r) % kSubGroup);
        const float w = beta[t] * (vj - alpha[t] * pred);
        if (lane == (j0 + r) % kSubGroup)
          w_mine[t][(j0 + r) / kSubGroup] = w;
        CUTE_UNROLL
        for (int i = 0; i < KB; ++i)
          s[i] = rank1_update(s[i], alpha[t], w, kd[t][i]);
        if (t == 0) {
          store_state_slice<StateT, kMsg>(S_base + row_offset(row0 + j0 + r),
                                          s);
        } else if constexpr (kCkpt) {
          if (ckpt[t] >= 0)
            store_state_slice<StateT, kMsg>(
                static_cast<StateT *>(p.state) +
                    static_cast<int64_t>(ckpt[t]) * p.state_stride +
                    vh * head_state + row_offset(row0 + j0 + r),
                s);
        }
      }
      float po[G];
      CUTE_UNROLL
      for (int r = 0; r < G; ++r) {
        float o = 0.0f;
        CUTE_UNROLL
        for (int i = 0; i < KB; ++i)
          o = sycl::fma(row(r)[i], qd[t][i], o);
        po[r] = o;
      }
      const float l_o = transpose_reduce<G>(sg, lane, po);
      CUTE_UNROLL
      for (int r = 0; r < G; ++r) {
        const float o = bcast(l_o, r * LPR);
        if (lane == (j0 + r) % kSubGroup)
          o_mine[t][(j0 + r) / kSubGroup] = o;
      }
    }
    if constexpr (j0 + W < R) {
      CUTE_UNROLL
      for (int r = 0; r < G; ++r)
        load_state_slice<StateT, kMsg>(S_base + row_offset(row0 + j0 + r + W),
                                       row(r));
    }
  };
  auto run_rows = [&](auto ckpt_tag) {
    [&]<int... kGroups>(std::integer_sequence<int, kGroups...>) {
      (update_group(std::integral_constant<int, kGroups>{}, ckpt_tag), ...);
    }(std::make_integer_sequence<int, R / G>{});
  };
  // Checkpoints are rare: only their copy of the rows carries the branches.
  if (any_ckpt)
    run_rows(std::true_type{});
  else
    run_rows(std::false_type{});

  CUTE_UNROLL
  for (int t = 0; t < MT; ++t) {
    if (t < len) {
      CUTE_UNROLL
      for (int h = 0; h < RPL; ++h)
        *out_ptr(bos + t, h) = bf16(o_mine[t][h]);
    }
  }
  if (logged) {
    // A lane rewrites only the w rows it read itself.
    CUTE_UNROLL
    for (int t = 1; t < MT; ++t) {
      if (t < len && t <= entries) {
        CUTE_UNROLL
        for (int h = 0; h < RPL; ++h)
          entry_w(t - 1)[my_row(h)] = w_mine[t][h];
      }
    }
    // Every sub-group has read the replayed keys and decays before they change.
    sycl::group_barrier(item.get_group());
    if (sg_id == 0) {
      CUTE_UNROLL
      for (int t = 1; t < MT; ++t) {
        if (t < len && t <= entries) {
          // Read again: holding the raw keys through the row loop costs
          // registers the window needs.
          bf16 *ke = entry_k(t - 1);
          const int64_t qk = qk_offset(t);
          CUTE_UNROLL
          for (int i = 0; i < KB; ++i)
            ke[col0 + i] = p.k[qk + i];
        }
      }
      if (lane >= 1 && lane < len && lane <= entries)
        *entry_alpha(lane - 1) = l_alpha;
    }
  }
}

template <typename Props, typename Fn> struct KernelWithProps {
  Props props;
  Fn fn;
  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return props;
  }
  void operator()(sycl::nd_item<3> it) const { fn(it); }
};
template <typename Props, typename Fn>
KernelWithProps(Props, Fn) -> KernelWithProps<Props, Fn>;

// Runs kernel on one work-group per (sequence, v-head), Rows state rows per
// sub-group.
template <class Name, int Rows, class Grf, class Fn>
void launch_heads(sycl::queue &queue, Params const &p, int batch, Grf grf,
                  Fn kernel) {
  namespace syclex = sycl::ext::oneapi::experimental;
  syclex::properties props{syclex::sub_group_size<kSubGroup>, grf};
  sycl::range<3> local(1, 1, p.head_v_dim / Rows * kSubGroup);
  sycl::range<3> global(batch, p.num_v_heads, 1);
  deepklox::nd_launch<Name>(queue, sycl::nd_range<3>{global * local, local},
                            KernelWithProps{props, kernel});
}

template <int MT, typename StateT, StateMsg kMsg> class GdnVerifyKernel;

template <int MT, typename StateT, StateMsg kMsg = StateMsg::kScalar>
void launch(sycl::queue &queue, Params const &p, int batch) {
  // The state rows and every token's inputs stay resident; only bf16 pools of
  // up to 4 tokens run faster at 256 than at 512.
  constexpr int kGrf = std::is_same_v<StateT, bf16> && MT <= 4 ? 256 : 512;
  launch_heads<GdnVerifyKernel<MT, StateT, kMsg>, kRowsPerSubGroup>(
      queue, p, batch, DEEPKLOX_GRF_PROP(kGrf),
      [=](auto) { verify_kernel<MT, StateT, kMsg>(p); });
}

template <int MT, typename StateT, StateMsg kMsg, class Tile>
class GdnVerifyKernelRowMajor;

template <int MT, typename StateT, StateMsg kMsg, class Tile>
void launch_rows(sycl::queue &queue, Params const &p, int batch) {
  // 512 registers speed up bf16 pools at 3-4 tokens; the other launches are
  // as fast or faster with 256.
  constexpr int kGrf = std::is_same_v<StateT, bf16> && MT > 2 ? 512 : 256;
  launch_heads<GdnVerifyKernelRowMajor<MT, StateT, kMsg, Tile>, Tile::rows>(
      queue, p, batch, DEEPKLOX_GRF_PROP(kGrf),
      [=](auto) { verify_rows_kernel<MT, StateT, kMsg, Tile>(p); });
}

} // namespace deepklox::gdn::verify
