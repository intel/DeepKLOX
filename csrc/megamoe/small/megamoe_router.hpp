/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// MegaMOE token preparation and in-kernel top-k.
#pragma once

#include "megamoe_common.hpp"

namespace megamoe_small {

// Token t before routing: MXFP4 x (unless given), the shared expert gate (1
// without a gate weight), a zeroed FP32 row.
template <class T>
inline void prepare_token(const Args &a, const Sync &q, Slm<T> &slm,
                          const sycl::nd_item<1> &it, int t) {
  namespace mx = megamoe_small::mxfp4;
  const int tid = int(it.get_local_linear_id());
  const int sg_id = int(it.get_sub_group().get_group_linear_id());
  const int lane = int(it.get_sub_group().get_local_linear_id());
  const sycl::sub_group sg = it.get_sub_group();
  uint32_t *xq = xq_of<T>(a, t);
  uint8_t *xs = xs_of<T>(a, t);
  for (int g = T::kGivenX ? a.H : tid; g < a.H / 32; g += kThreads) {
    vec_n_t<uint32_t, 4> o;
    const float y_s =
        mx::quant_group32(reinterpret_cast<const vec_n_t<bf16, 8> *>(
                              a.x + int64_t(t) * a.H + g * 32),
                          1e-10f, o);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      xq[g * 4 + i] = o.val[i];
    xs[g] = e8m0_of(y_s);
  }
  if (a.sh13 && a.shg) {
    float acc = 0.0f;
    for (int k = tid; k < a.H; k += kThreads)
      acc += float(a.x[int64_t(t) * a.H + k]) * float(a.shg[k]);
    acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
    if (lane == 0)
      slm.rd[0][sg_id / kSG][sg_id % kSG] = acc;
  }
  for (int n = tid; n < a.H; n += kThreads)
    a.y[int64_t(t) * a.H + n] = 0.0f;
  sycl::group_barrier(it.get_group());
  if (a.sh13 && tid == 0) {
    float gate = 1.0f;
    if (a.shg) {
      float acc = 0.0f;
      for (int s2 = 0; s2 < kSubgroups; ++s2)
        acc += slm.rd[0][s2 / kSG][s2 % kSG];
      gate = 1.0f / (1.0f + sycl::exp(-acc));
    }
    q.sh_gate[t] = gate;
  }
}

// Router policy: softmax over the expert logits, top kTopK, renormalized.
struct SoftmaxTopK {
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
          a.logits[int64_t(t) * T::kExperts + idx] = v;
        } else {
          v = a.logits[int64_t(t) * T::kExperts + idx];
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
    if (lane < T::kTopK) {
      q.pair_e[t * T::kTopK + lane] = Key::index(key);
      q.pair_w[t * T::kTopK + lane] = num * scale;
    }
  }
};

// Caller-given top-k ids and weights. An id < 0 (another rank's expert) adds
// nothing: it is computed as expert 0 with weight 0.
inline void publish_given(const Args &a, const Sync &q, int lane, int t) {
  if (lane < a.topk) {
    const int e = a.ids[t * a.topk + lane];
    q.pair_e[t * a.topk + lane] = e < 0 ? 0 : e;
    q.pair_w[t * a.topk + lane] =
        e < 0 ? 0.0f : a.wts[t * a.topk + lane] * a.routed_scaling_factor;
  }
}

// Token t: prepare, route (in-kernel router policy or given ids), ready[t].
template <class T>
inline void route_token(const Args &a, const Sync &q, Slm<T> &slm,
                        const sycl::nd_item<1> &it, int t) {
  using Router = typename T::Router;
  static_assert(T::kRouteSG * kSG >= T::kExperts && T::kTopK <= kSG &&
                kSubgroups >= T::kRouteSG);
  const int tid = int(it.get_local_linear_id());
  const int sg_id = int(it.get_sub_group().get_group_linear_id());
  const int lane = int(it.get_sub_group().get_local_linear_id());
  prepare_token(a, q, slm, it, t);
  if (!T::kSharedMx8 && a.router_w) {
    if (tid == 0)
      wait_at_least(q.router_done, T::kExperts / kSG / T::kDenseBlk);
    sycl::group_barrier(it.get_group());
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
  }
  uint32_t key = 0u;
  if (!a.ids)
    key = Router::template select<T>(a, slm, it, t);
  else
    sycl::group_barrier(it.get_group());
  if (sg_id == 0) {
    if (a.ids)
      publish_given(a, q, lane, t);
    else
      Router::template publish<T>(a, q, it.get_sub_group(), key, t);
  }
  sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
  sycl::group_barrier(it.get_group());
  if (tid == 0)
    dev_atomic(q.ready[t]).store(1);
}

} // namespace megamoe_small
