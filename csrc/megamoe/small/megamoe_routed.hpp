/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// MegaMOE routed expert tasks.
#pragma once

#include "megamoe_common.hpp"

namespace megamoe_small {

// Routed unit as pair << 16 | slice.
template <class T> inline int unit_of(const Args &a, int task, int which) {
  const int S = a.I / T::kSlice;
  const int u = sycl::min(2 * task + which, a.M * a.topk * S - 1);
  return (u / S) << 16 | u % S;
}

// Routed task: two units, one on each half of the sub-groups.
template <class T>
inline void routed_task(const Args &a, Slm<T> &slm, const sycl::nd_item<1> &it,
                        int task) {
  namespace mx = megamoe_small::mxfp4;
  const int tid = int(it.get_local_linear_id());
  const int sg_id = int(it.get_sub_group().get_group_linear_id());
  const int lane = int(it.get_sub_group().get_local_linear_id());
  const int uA = unit_of<T>(a, task, 0), uB = unit_of<T>(a, task, 1);
  const int pA = uA >> 16, cA = uA & 0xffff, pB = uB >> 16, cB = uB & 0xffff;
  const int tA = pA / a.topk, tB = pB / a.topk;
  const int half = sg_id / kHalfSG, hs = sg_id % kHalfSG;

  constexpr int groups = T::kSliceBlocks / T::kBL13;
  constexpr int kparts = kHalfSG / groups;
  {
    const int c = half ? cB : cA, t = half ? tB : tA;
    const int e = slm.pe[half];
    constexpr int hb = T::kSliceBlocks / 2;
    const int gi = hs % groups, ks = hs / groups;
    const int cb0 = gi * T::kBL13;
    const int col_block =
        cb0 < hb ? c * hb + cb0 : a.I / kSG + c * hb + (cb0 - hb);
    const int n_blocks = 2 * a.I / kSG;
    const uint32_t *w = a.w13 + int64_t(e) * (2 * a.I) * (a.k13 / 8);
    const uint8_t *s_col = a.s13 + int64_t(e) * a.s13_e +
                           int64_t(col_block * kSG + lane) * a.s13_n;
    const uint32_t *xq = xq_of<T>(a, t);
    const uint8_t *xs = xs_of<T>(a, t);
    f32x8 d[T::kBL13];
#pragma unroll
    for (int b = 0; b < T::kBL13; ++b)
      d[b] = 0.0f;
    const int nkb = a.H / 64;
    for (int kb = ks * nkb / kparts; kb < (ks + 1) * nkb / kparts; ++kb) {
      u32x8 bt[T::kBL13];
      load_tiles<T::kBL13>(w + (int64_t(kb) * n_blocks + col_block) * 128, bt);
      u32x4 av = 0u;
      av[0] = lane < 8 ? xq[kb * 8 + lane] : 0u;
      u8x4 sa = 127;
      sa[0] = xs[2 * kb];
      sa[2] = xs[2 * kb + 1];
#pragma unroll
      for (int b = 0; b < T::kBL13; ++b) {
        u8x4 sb = 127;
        sb[0] = s_col[int64_t(b) * kSG * a.s13_n + int64_t(2 * kb) * a.s13_g];
        sb[2] =
            s_col[int64_t(b) * kSG * a.s13_n + int64_t(2 * kb + 1) * a.s13_g];
        bdpas(d[b], av, bt[b], sa, sb);
      }
    }
#pragma unroll
    for (int b = 0; b < T::kBL13; ++b)
      slm.gu[half * kparts + ks][cb0 + b][lane] = d[b][0];
  }
  sycl::group_barrier(it.get_group());
  if (tid < 2 * T::kSlice) {
    const int h = tid / T::kSlice, col = tid % T::kSlice;
    float g = 0.0f, u = 0.0f;
#pragma unroll
    for (int k = 0; k < kparts; ++k) {
      g += slm.gu[h * kparts + k][col / kSG][col % kSG];
      u += slm.gu[h * kparts + k][T::kSliceBlocks / 2 + col / kSG][col % kSG];
    }
    slm.act[tid] = silu_mul<T::kSwigluClamp>(g, u, a.swiglu_limit);
  }
  sycl::group_barrier(it.get_group());
  if (tid < 2 * T::kSlice / 8) {
    const int h = tid / (T::kSlice / 8), l = tid % (T::kSlice / 8);
    const int g = l / 4;
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i)
      amax = sycl::max(amax, sycl::fabs(slm.act[h * T::kSlice + g * 32 + i]));
    float inv;
    const float y_s = mx::pow2_scale(amax, 1e-10f, inv);
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      v[i] = slm.act[h * T::kSlice + l * 8 + i];
    slm.act_q[tid] = mx::pack8(v, inv);
    if (l % 4 == 0)
      slm.act_s[h * 2 + g] = e8m0_of(y_s);
  }
  sycl::group_barrier(it.get_group());

  {
    // Unconditional read: the masked SLM read miscompiles.
    const uint32_t qa = slm.act_q[lane & 7], qb = slm.act_q[8 + (lane & 7)];
    u32x4 avA = 0u, avB = 0u;
    avA[0] = lane < 8 ? qa : 0u;
    avB[0] = lane < 8 ? qb : 0u;
    u8x4 saA = 127, saB = 127;
    saA[0] = slm.act_s[0];
    saA[2] = slm.act_s[1];
    saB[0] = slm.act_s[2];
    saB[2] = slm.act_s[3];
    const int eA = slm.pe[0], eB = slm.pe[1];
    const float wA = slm.pw[0], wB = slm.pw[1];
    const int n_blocks = a.H / kSG;
    const uint32_t *wa = a.w2 + int64_t(eA) * a.H * (a.k2 / 8);
    const uint32_t *wb = a.w2 + int64_t(eB) * a.H * (a.k2 / 8);
    const uint8_t *sA = a.s2 + int64_t(eA) * a.s2_e;
    const uint8_t *sB = a.s2 + int64_t(eB) * a.s2_e;
    float *rowA = a.y + int64_t(tA) * a.H;
    float *rowB = a.y + int64_t(tB) * a.H;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const uint32_t *wu = u ? wb : wa;
      const uint8_t *su = u ? sB : sA;
      const int cu = u ? cB : cA;
      float *row = u ? rowB : rowA;
      const float wu_t = u ? wB : wA;
      // Given ids: an other rank's expert adds nothing.
      if (T::kGivenIds && wu_t == 0.0f)
        continue;
      const int jobs = n_blocks / T::kBL2;
      for (int j = ((sg_id - u * jobs) % kSubgroups + kSubgroups) % kSubgroups;
           j < jobs; j += kSubgroups) {
        u32x8 bt[T::kBL2];
        if (j + kSubgroups < jobs)
          prefetch_tiles2(
              wu + (int64_t(cu) * n_blocks + (j + kSubgroups) * T::kBL2) * 128);
        load_tiles<T::kBL2>(wu + (int64_t(cu) * n_blocks + j * T::kBL2) * 128,
                            bt);
#pragma unroll
        for (int b = 0; b < T::kBL2; ++b) {
          const int n = (j * T::kBL2 + b) * kSG + lane;
          u8x4 sb = 127;
          sb[0] = su[int64_t(n) * a.s2_n + int64_t(2 * cu) * a.s2_g];
          sb[2] = su[int64_t(n) * a.s2_n + int64_t(2 * cu + 1) * a.s2_g];
          f32x8 d = 0.0f;
          bdpas(d, u ? avB : avA, bt[b], u ? saB : saA, sb);
          atomic_add(row[n], wu_t * d[0]);
        }
      }
    }
  }
  sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
  sycl::group_barrier(it.get_group());
}

// Routed tasks; thread 0 publishes done[] and claims the next task.
template <class T>
inline void routed_loop(const Args &a, const Sync &q, Slm<T> &slm,
                        const sycl::nd_item<1> &it) {
  const int tid = int(it.get_local_linear_id());
  const int units = a.M * a.topk * (a.I / T::kSlice), n_tasks = (units + 1) / 2;
  const int per_token =
      a.topk * (a.I / T::kSlice) + (a.sh13 ? a.H / T::kSh2Cols : 0);
  int prevA = -1, prevB = -1;
  for (;;) {
    if (tid == 0) {
      const int nt = dev_atomic(*q.claim).fetch_add(1);
      int last = 0;
      if (prevA >= 0) {
        if (prevB < 0) {
          last = dev_atomic(q.done[prevA]).fetch_add(1) == per_token - 1;
        } else if (prevA == prevB) {
          last = dev_atomic(q.done[prevA]).fetch_add(2) == per_token - 2;
        } else {
          last =
              (dev_atomic(q.done[prevA]).fetch_add(1) == per_token - 1) |
              ((dev_atomic(q.done[prevB]).fetch_add(1) == per_token - 1) << 1);
        }
      }
      slm.task = nt;
      slm.last = last;
      if (nt < n_tasks) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int pp = (unit_of<T>(a, nt, h) >> 16), t = pp / a.topk;
          if (!((slm.ready_mask >> t) & 1)) {
            wait_at_least(q.ready + t, 1);
            slm.ready_mask |= 1 << t;
          }
          slm.pe[h] = dev_atomic(q.pair_e[pp]).load();
          slm.pw[h] = 2 * nt + h < units ? q.pair_w[pp] : 0.0f;
        }
      }
    }
    sycl::group_barrier(it.get_group());
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
    const int nt = slm.task, last = slm.last;
    if (last & 1)
      for (int n = tid; n < a.H; n += kThreads)
        a.out[int64_t(prevA) * a.H + n] = bf16(a.y[int64_t(prevA) * a.H + n]);
    if (last & 2)
      for (int n = tid; n < a.H; n += kThreads)
        a.out[int64_t(prevB) * a.H + n] = bf16(a.y[int64_t(prevB) * a.H + n]);
    if (nt >= n_tasks)
      break;
    // Given ids: a task whose units are both other ranks' experts adds
    // nothing.
    if (!T::kGivenIds || slm.pw[0] != 0.0f || slm.pw[1] != 0.0f)
      routed_task(a, slm, it, nt);
    else
      sycl::group_barrier(it.get_group());
    prevA = (unit_of<T>(a, nt, 0) >> 16) / a.topk;
    prevB = 2 * nt + 1 < units ? (unit_of<T>(a, nt, 1) >> 16) / a.topk : -1;
  }
  sycl::group_barrier(it.get_group());
}

} // namespace megamoe_small
