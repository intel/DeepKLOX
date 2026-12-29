/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// MegaMOE token preparation and in-kernel top-k.
#pragma once

#include "megamoe_dense.hpp"

namespace megamoe {

// Token t before routing: MXFP4 x (unless given), the shared expert gate (1
// without a gate weight), a zeroed FP32 row.
template <class T>
inline void prepare_token(const Args &a, const Sync &q, Slm<T> &slm,
                          const sycl::nd_item<1> &it, int t) {
  namespace mx = megamoe::mxfp4;
  const int tid = int(it.get_local_linear_id());
  const int sg_id = int(it.get_sub_group().get_group_linear_id());
  const int lane = int(it.get_sub_group().get_local_linear_id());
  const sycl::sub_group sg = it.get_sub_group();
  uint32_t *xq = xq_of<T>(a, t);
  uint8_t *xs = xs_of<T>(a, t);
  // MXFP8 x: four work-items a 32-group, as per-token-group fp8 quant.
  if constexpr (T::kRoutedMx8)
    quant_rows_mx8<T::kSubgroups>(
        it, 1, a.H,
        [&](int, int c) {
          const sycl::vec<uint32_t, 4> u =
              *reinterpret_cast<const sycl::vec<uint32_t, 4> *>(
                  a.x + int64_t(t) * a.H + c);
          sycl::vec<float, 8> o;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            o[2 * j] = sycl::bit_cast<float>(u[j] << 16);
            o[2 * j + 1] = sycl::bit_cast<float>(u[j] & 0xFFFF0000u);
          }
          return o;
        },
        reinterpret_cast<uint8_t *>(xq), a.H, xs, a.H / 32);
  for (int g = T::kGivenX || T::kW16 || T::kRoutedMx8 ? a.H : tid; g < a.H / 32;
       g += T::kThreads) {
    vec_n_t<uint32_t, 4> o;
    const float y_s = mx::quant_group32<T::kPairOut>(
        reinterpret_cast<const vec_n_t<bf16, 8> *>(a.x + int64_t(t) * a.H +
                                                   g * 32),
        1e-10f, o);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      xq[g * 4 + i] = o.val[i];
    xs[g] = e8m0_of(y_s);
  }
  if constexpr (!T::kSharedMx8) {
    if (a.sh13 && a.shg) {
      float acc = 0.0f;
      for (int k = tid; k < a.H; k += T::kThreads)
        acc += float(a.x[int64_t(t) * a.H + k]) * float(a.shg[k]);
      acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
      if (lane == 0)
        slm.rd[0][sg_id / kSG][sg_id % kSG] = acc;
    }
  }
  for (int n = tid; n < output_cols<T>(a); n += T::kThreads)
    a.y[int64_t(t) * output_cols<T>(a) + n] = 0.0f;
  sycl::group_barrier(it.get_group());
  if (a.sh13 && tid == 0) {
    float gate = 1.0f;
    if constexpr (!T::kSharedMx8) {
      if (a.shg) {
        float acc = 0.0f;
        for (int s2 = 0; s2 < T::kSubgroups; ++s2)
          acc += slm.rd[0][s2 / kSG][s2 % kSG];
        gate = 1.0f / (1.0f + sycl::exp(-acc));
      }
    }
    q.sh_gate[t] = gate;
  }
}

// Pair (e, w) of token t: one token to the pair arrays, else the weight at
// [e][t] and bit t of the expert's mask.
inline void add_pair(const Args &a, const Sync &q, int t, int k, int e,
                     float w) {
  if (a.M == 1) {
    q.pair_e[k] = e;
    q.pair_w[k] = w;
    return;
  }
  q.wt[e * kMaxRows + t] = w;
  dev_atomic(q.mask[e]).fetch_or(1 << t);
}

// Router policy: softmax over the expert logits, top kTopK, renormalized.
struct SoftmaxTopK {
  using KeyT = uint32_t;
  // Every work-item takes part; sub-group 0 ends with the picks in descending
  // order, one a lane. Bitonic sort of 16 keys a sub-group, pairwise merges.
  template <class T>
  static inline uint32_t select(const Args &a, Slm<T> &slm,
                                const sycl::nd_item<1> &it, int t) {
    using Key = OrderedKey16;
    const int sg_id = int(it.get_sub_group().get_group_linear_id());
    const int lane = int(it.get_sub_group().get_local_linear_id());
    const sycl::sub_group sg = it.get_sub_group();
    uint32_t key = 0u;
    if (sg_id < T::kRouteSG) {
      const int idx = sg_id * kSG + lane;
      bool live = true;
      if constexpr (T::kRouteSG * kSG != T::kExperts)
        live = idx < T::kExperts;
      if (live) {
        bf16 v;
        if (a.router_w) {
          v = bf16(router_partials<T>(a)[t * T::kExperts + idx]);
          if constexpr (!T::kSharedMx8)
            a.logits[int64_t(t) * T::kExperts + idx] = v;
        } else if constexpr (!T::kSharedMx8) {
          v = a.logits[int64_t(t) * T::kExperts + idx];
        } else {
          v = bf16(0.0f);
        }
        key = Key::pack(v, idx);
      }
#pragma unroll
      for (int k = 2; k <= kSG; k *= 2) {
#pragma unroll
        for (int j = k / 2; j > 0; j /= 2) {
          const uint32_t o = sycl::permute_group_by_xor(sg, key, j);
          const bool desc = (lane & k) == 0 || k == kSG;
          const bool lo = (lane & j) == 0;
          key = (lo == desc) ? sycl::max(key, o) : sycl::min(key, o);
        }
      }
      slm.lists[0][sg_id][lane] = key;
    }
    sycl::group_barrier(it.get_group());
    int src = 0;
#pragma unroll
    for (int n = T::kRouteSG / 2; n >= 1; n /= 2) {
      if (sg_id < n) {
        const uint32_t x = slm.lists[src][2 * sg_id][lane],
                       y = slm.lists[src][2 * sg_id + 1][kSG - 1 - lane];
        key = sycl::max(x, y);
#pragma unroll
        for (int j = kSG / 2; j > 0; j /= 2) {
          const uint32_t o = sycl::permute_group_by_xor(sg, key, j);
          key = (lane & j) == 0 ? sycl::max(key, o) : sycl::min(key, o);
        }
        slm.lists[src ^ 1][sg_id][lane] = key;
      }
      src ^= 1;
      sycl::group_barrier(it.get_group());
    }
    return key;
  }

  // Sub-group 0: expert and renormalized weight of each pick.
  template <class T>
  static inline void publish(const Args &a, const Sync &q,
                             const sycl::sub_group &sg, uint32_t key, int t) {
    using Key = OrderedKey16;
    const int lane = int(sg.get_local_linear_id());
    const float row_max = Key::value(sycl::select_from_group(sg, key, 0));
    const float num = sycl::native::exp(Key::value(key) - row_max);
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < T::kTopK; ++k)
      sum += sycl::select_from_group(sg, num, k);
    const float scale =
        ieee_div(a.routed_scaling_factor, sum > 0.0f ? sum : 1.0f);
    if (lane < T::kTopK)
      add_pair(a, q, t, lane, Key::index(key), num * scale);
  }
};

// Router policy of GLM-5.x: top kTopK of sigmoid(logit) + bias (the
// e_score_correction_bias), weights the unbiased sigmoid of the picks
// renormalized and scaled by routed_scaling_factor. Selection compares
// fixed-point keys, not bf16, which cannot tell the 8th and 9th scores apart.
// The bias enters as its difference to bias[0]: only the order matters, and a
// layer's biases lie within a few tenths of each other while their level
// would overflow the key.
struct SigmoidBiasTopK {
  using KeyT = uint32_t;
  static inline float sigmoid(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }

  // As SoftmaxTopK::select, on fixed-point keys.
  template <class T>
  static inline uint32_t select(const Args &a, Slm<T> &slm,
                                const sycl::nd_item<1> &it, int t) {
    using Key = OrderedKey24;
    static_assert(T::kExperts <= 256);
    const int sg_id = int(it.get_sub_group().get_group_linear_id());
    const int lane = int(it.get_sub_group().get_local_linear_id());
    const sycl::sub_group sg = it.get_sub_group();
    uint32_t key = 0u;
    if (sg_id < T::kRouteSG) {
      const int idx = sg_id * kSG + lane;
      bool live = true;
      if constexpr (T::kRouteSG * kSG != T::kExperts)
        live = idx < T::kExperts;
      if (live)
        key = Key::pack(sigmoid(router_partials<T>(a)[t * T::kExperts + idx]) +
                            (a.router_bias[idx] - a.router_bias[0]),
                        idx);
#pragma unroll
      for (int k = 2; k <= kSG; k *= 2) {
#pragma unroll
        for (int j = k / 2; j > 0; j /= 2) {
          const uint32_t o = sycl::permute_group_by_xor(sg, key, j);
          const bool desc = (lane & k) == 0 || k == kSG;
          const bool lo = (lane & j) == 0;
          key = (lo == desc) ? sycl::max(key, o) : sycl::min(key, o);
        }
      }
      slm.lists[0][sg_id][lane] = key;
    }
    sycl::group_barrier(it.get_group());
    int src = 0;
#pragma unroll
    for (int n = T::kRouteSG / 2; n >= 1; n /= 2) {
      if (sg_id < n) {
        const uint32_t x = slm.lists[src][2 * sg_id][lane],
                       y = slm.lists[src][2 * sg_id + 1][kSG - 1 - lane];
        key = sycl::max(x, y);
#pragma unroll
        for (int j = kSG / 2; j > 0; j /= 2) {
          const uint32_t o = sycl::permute_group_by_xor(sg, key, j);
          key = (lane & j) == 0 ? sycl::max(key, o) : sycl::min(key, o);
        }
        slm.lists[src ^ 1][sg_id][lane] = key;
      }
      src ^= 1;
      sycl::group_barrier(it.get_group());
    }
    return key;
  }

  // Sub-group 0: the picks of this rank with their renormalized weights
  // (the sum runs over all picks); returns how many. The picks of other
  // ranks count as done; for one token the local picks take consecutive pair
  // slots and their count plus 1 goes to Sync::picks. With Args::shared_sel the
  // shared expert (table entry n_local) is one more pick, weight 1, on the
  // tokens that select this rank; on the others it counts as done.
  template <class T>
  static inline int publish(const Args &a, const Sync &q,
                            const sycl::sub_group &sg, uint32_t key, int t) {
    using Key = OrderedKey24;
    const int lane = int(sg.get_local_linear_id());
    const int idx = Key::index(key);
    const bool pick = lane < T::kTopK;
    const float s =
        pick ? sigmoid(router_partials<T>(a)[t * T::kExperts + idx]) : 0.0f;
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < T::kTopK; ++k)
      sum += sycl::select_from_group(sg, s, k);
    const float scale =
        ieee_div(a.routed_scaling_factor, sum > 0.0f ? sum : 1.0f);
    const int local_idx = idx - a.expert_start;
    const bool local = pick && local_idx >= 0 && local_idx < a.n_local;
    const uint32_t lm = sycl::reduce_over_group(sg, local ? 1u << lane : 0u,
                                                sycl::bit_or<uint32_t>());
    int n = sycl::popcount(lm);
    if (local)
      add_pair(a, q, t, sycl::popcount(lm & ((1u << lane) - 1u)), local_idx,
               s * scale);
    else if (pick)
      dev_atomic(q.done[t]).fetch_add(a.I / T::kSlice);
    // The shared expert, the table entry past the local ones, on one rank of
    // every token.
    if (a.shared_sel) {
      const bool mine = t % (a.shared_sel >> 16) == (a.shared_sel & 0xffff);
      if (mine) {
        if (lane == 0)
          add_pair(a, q, t, n, a.n_local, 1.0f);
        ++n;
      } else if (lane == 0) {
        dev_atomic(q.done[t]).fetch_add(a.I / T::kSlice);
      }
    }
    if (lane == 0 && a.M == 1)
      dev_atomic(*q.picks).store(n + 1);
    return n;
  }
};

// Router policy of DSv4.1: top kTopK of sqrt(softplus(logit)) + bias,
// mixture weights from unbiased sqrt(softplus(logit)) renormalized and
// multiplied by routed_scaling_factor. Full fp32 key order via uint64_t.
struct SqrtSoftplusBiasTopK {
  using KeyT = uint64_t;

  static inline float sqrtsoftplus(float x) {
    const float sp = x > 20.0f ? x : sycl::log1p(sycl::exp(x));
    return sycl::sqrt(sp);
  }

  template <class T>
  static inline uint64_t select(const Args &a, Slm<T> &slm,
                                const sycl::nd_item<1> &it, int t) {
    using Key = OrderedKeyF32;
    const int sg_id = int(it.get_sub_group().get_group_linear_id());
    const int lane = int(it.get_sub_group().get_local_linear_id());
    const sycl::sub_group sg = it.get_sub_group();
    uint64_t key = 0ull;
    if (sg_id < T::kRouteSG) {
      const int idx = sg_id * kSG + lane;
      bool live = true;
      if constexpr (T::kRouteSG * kSG != T::kExperts)
        live = idx < T::kExperts;
      if (live) {
        const float s =
            sqrtsoftplus(router_partials<T>(a)[t * T::kExperts + idx]);
        key = Key::pack(s + a.router_bias[idx], idx);
      }
#pragma unroll
      for (int k = 2; k <= kSG; k *= 2) {
#pragma unroll
        for (int j = k / 2; j > 0; j /= 2) {
          const uint64_t o = sycl::permute_group_by_xor(sg, key, j);
          const bool desc = (lane & k) == 0 || k == kSG;
          const bool lo = (lane & j) == 0;
          key = (lo == desc) ? sycl::max(key, o) : sycl::min(key, o);
        }
      }
      slm.lists[0][sg_id][lane] = key;
    }
    sycl::group_barrier(it.get_group());
    int src = 0;
#pragma unroll
    for (int n = T::kRouteSG / 2; n >= 1; n /= 2) {
      if (sg_id < n) {
        const uint64_t x = slm.lists[src][2 * sg_id][lane],
                       y = slm.lists[src][2 * sg_id + 1][kSG - 1 - lane];
        key = sycl::max(x, y);
#pragma unroll
        for (int j = kSG / 2; j > 0; j /= 2) {
          const uint64_t o = sycl::permute_group_by_xor(sg, key, j);
          key = (lane & j) == 0 ? sycl::max(key, o) : sycl::min(key, o);
        }
        slm.lists[src ^ 1][sg_id][lane] = key;
      }
      src ^= 1;
      sycl::group_barrier(it.get_group());
    }
    return key;
  }

  template <class T>
  static inline void publish(const Args &a, const Sync &q,
                             const sycl::sub_group &sg, uint64_t key, int t) {
    using Key = OrderedKeyF32;
    const int lane = int(sg.get_local_linear_id());
    const int idx = Key::index(key);
    const bool pick = lane < T::kTopK;
    const float s =
        pick ? sqrtsoftplus(router_partials<T>(a)[t * T::kExperts + idx])
             : 0.0f;
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < T::kTopK; ++k)
      sum += sycl::select_from_group(sg, s, k);
    const float scale =
        ieee_div(a.routed_scaling_factor, sum > 0.0f ? sum : 1.0f);
    if (pick)
      add_pair(a, q, t, lane, idx, s * scale);
  }
};

// Caller-given top-k ids and weights. An id < 0 (another rank's expert) is
// no task: its units count as done (before ready[t], so before any task's).
// With pairs read from the ids (one token, x ready) only those are counted.
template <class T>
inline void publish_given(const Args &a, const Sync &q, int lane, int t,
                          int units_per_pair, bool count_only) {
  if (lane < a.topk) {
    const int e = a.ids[t * a.topk + lane];
    const float w = T::kPairOut
                        ? float(lane)
                        : a.wts[t * a.topk + lane] * a.routed_scaling_factor;
    if (e < 0)
      dev_atomic(q.done[t]).fetch_add(units_per_pair);
    else if (!count_only)
      add_pair(a, q, t, lane, e, w);
  }
}

// Token t: prepare, route (in-kernel router policy or given ids), ready[t].
template <class T>
inline void route_token(const Args &a, const Sync &q, Slm<T> &slm,
                        const sycl::nd_item<1> &it, int t) {
  using Router = typename T::Router;
  static_assert(T::kRouteSG * kSG >= T::kExperts && T::kTopK <= kSG &&
                T::kSubgroups >= T::kRouteSG);
  const int tid = int(it.get_local_linear_id());
  const int sg_id = int(it.get_sub_group().get_group_linear_id());
  const int lane = int(it.get_sub_group().get_local_linear_id());
  if (is_pad_token<T>(a, t)) {
    // Padded token: skip MXFP4 quant and routed selection; zero its output row
    // and pre-credit its routed completion count so shared2_task finishes it
    // cleanly when a shared expert is present.
    if (a.sh13) {
      for (int n = tid; n < output_cols<T>(a); n += T::kThreads)
        a.y[int64_t(t) * output_cols<T>(a) + n] = 0.0f;
      if (tid == 0) {
        q.sh_gate[t] = 0.0f;
        dev_atomic(q.done[t]).fetch_add(pairs_of<T>(a) * (a.I / T::kSlice));
      }
      sycl::atomic_fence(sycl::memory_order::release,
                         sycl::memory_scope::device);
      sycl::group_barrier(it.get_group());
      if (tid == 0) {
        dev_atomic(q.ready[t]).store(1);
        if (a.M > 1)
          dev_atomic(*q.rt_done).fetch_add(1);
      }
    } else {
      for (int n = tid; n < output_cols<T>(a); n += T::kThreads)
        store_out<T>(a, int64_t(t) * output_cols<T>(a) + n, 0.0f);
      sycl::atomic_fence(sycl::memory_order::release,
                         sycl::memory_scope::device);
      sycl::group_barrier(it.get_group());
      if (tid == 0 && a.M > 1)
        dev_atomic(*q.rt_done).fetch_add(1);
    }
    return;
  }
  prepare_token(a, q, slm, it, t);
  if (a.router_w) {
    if (tid == 0)
      wait_at_least(q.router_done, T::kExperts / kSG / T::kRouterBlk,
                    kRoutePollTicks);
    sycl::group_barrier(it.get_group());
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
  }
  typename Router::KeyT key = 0;
  if (!a.ids)
    key = Router::template select<T>(a, slm, it, t);
  else
    sycl::group_barrier(it.get_group());
  if (sg_id == 0) {
    if (a.ids) {
      // MXFP8 builds its expert groups from the ids in each work-group.
      publish_given<T>(a, q, lane, t, a.I / T::kSlice,
                       (kXReady<T> && a.M == 1) || T::kRoutedMx8);
      // The shared pair of a token another rank owns counts as done.
      if constexpr (kSharedPair<T>)
        if (lane == 0 && !shared_mine(a, t))
          dev_atomic(q.done[t]).fetch_add(a.I / T::kSlice);
    } else if constexpr (kRouterEP<T>) {
      const int n =
          Router::template publish<T>(a, q, it.get_sub_group(), key, t);
      if (lane == 0)
        slm.n_lp = n;
    } else {
      Router::template publish<T>(a, q, it.get_sub_group(), key, t);
    }
  }
  sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
  sycl::group_barrier(it.get_group());
  if (tid == 0) {
    dev_atomic(q.ready[t]).store(1);
    if (a.M > 1)
      dev_atomic(*q.rt_done).fetch_add(1);
  }
  // No task completes a token whose picks are all of other ranks (more than
  // one token: one token is completed by the routed loop): its output is zero.
  if constexpr (kRouterEP<T>) {
    if (a.M > 1 && slm.n_lp == 0) {
      for (int n = tid; n < output_cols<T>(a); n += T::kThreads)
        store_out<T>(a, int64_t(t) * output_cols<T>(a) + n, 0.0f);
      if (tid == 0)
        reset_token(q, t);
    }
  }
  // No task completes a token whose ids are all of other ranks, and without a
  // shared expert nothing else does either: its output is zero.
  if (a.ids && !a.sh13 && !(kSharedPair<T> && shared_mine(a, t))) {
    bool mine = false;
    for (int j = 0; j < a.topk; ++j)
      mine |= a.ids[t * a.topk + j] >= 0;
    if (!mine) {
      for (int n = tid; n < output_cols<T>(a); n += T::kThreads)
        store_out<T>(a, int64_t(t) * output_cols<T>(a) + n, 0.0f);
      if (tid == 0)
        reset_token(q, t);
    }
  }
}

} // namespace megamoe
