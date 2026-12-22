/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// MegaMOE shared down tasks and per-token completion.
#pragma once

#include "megamoe_dense.hpp"

namespace megamoe {

// The last contribution to token t writes its row out.
template <class T>
inline void finish_token(const Args &a, const Sync &q, Slm<T> &slm,
                         const sycl::nd_item<1> &it, int t) {
  const int tid = int(it.get_local_linear_id());
  const int tasks =
      a.topk * (a.I / T::kSlice) + (a.sh13 ? a.H / T::kSh2Cols : 0);
  if (tid == 0)
    slm.last = dev_atomic(q.done[t]).fetch_add(1) == tasks - 1;
  sycl::group_barrier(it.get_group());
  if (!slm.last)
    return;
  sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
  for (int n = tid; n < a.H; n += T::kThreads)
    store_out<T>(a, int64_t(t) * a.H + n, a.y[int64_t(t) * a.H + n]);
  if (tid == 0)
    reset_token(q, t);
}

// Shared down task: 256 output columns of every token.
template <class T>
inline void shared2_task(const Args &a, const Sync &q, Slm<T> &slm,
                         const sycl::nd_item<1> &it, int cb) {
  const int tid = int(it.get_local_linear_id());
  const int sg_id = int(it.get_sub_group().get_group_linear_id());
  if (tid == 0) {
    wait_at_least(q.sh13_done, 2 * a.Is / kSG / T::kDenseBlk);
    for (int t = 0; t < a.M; ++t)
      wait_at_least(q.ready + t, 1);
  }
  sycl::group_barrier(it.get_group());
  sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
  bf16 *act = shared_act<T>(a, cb);
  const float *gu = shared_gu<T>(a);
  // MXFP8 act: e4m3 [kMaxTokens][Is], then e8m0 [kMaxTokens][Is / 32].
  uint8_t *act_q = reinterpret_cast<uint8_t *>(act);
  uint8_t *act_s = act_q + T::kMaxTokens * a.Is;
  if constexpr (T::kSharedMx8)
    quant_rows_mx8<T::kSubgroups>(
        it, a.M, a.Is,
        [&](int r, int c) {
          const float *g = gu + int64_t(r) * 2 * a.Is + c;
          sycl::vec<float, 8> o;
#pragma unroll
          for (int j = 0; j < 8; ++j)
            o[j] = silu_mul<T::kSwigluClamp>(g[j], g[a.Is + j], a.shared_limit);
          return o;
        },
        act_q, a.Is, act_s, a.Is / 32);
  else
    for (int i = tid; i < a.M * a.Is; i += T::kThreads) {
      const int r = i / a.Is, c = i % a.Is;
      act[i] = bf16(silu_mul<T::kSwigluClamp>(
          gu[int64_t(r) * 2 * a.Is + c], gu[int64_t(r) * 2 * a.Is + a.Is + c],
          a.shared_limit));
    }
  sycl::group_barrier(it.get_group());
  const int blk = sg_id % T::kSh2Blk, kp = sg_id / T::kSh2Blk;
  if constexpr (T::kSharedMx8) {
    const bool k_major = a.sh2_kn & 2;
    const int sh2_ld = a.sh2_kn >> 2;
    dense_cols16_mx8<true>(a, slm, it, reinterpret_cast<const uint8_t *>(a.sh2),
                           sh2_ld, a.sh2_s, k_major ? 1 : a.Is / 32,
                           k_major ? a.H : 1, (cb * T::kSh2Blk + blk) * kSG,
                           a.Is, act_q, a.Is, act_s, a.Is / 32, kp, a.Is / 32,
                           T::kSh2Parts);
  } else if (a.sh2_kn & 1)
    dense_cols16_kn(a, slm, it, a.sh2, a.H, (cb * T::kSh2Blk + blk) * kSG, a.Is,
                    act, a.Is, kp, a.Is / 32, T::kSh2Parts);
  else
    dense_rows16(a, slm, it,
                 a.sh2 + int64_t((cb * T::kSh2Blk + blk) * kSG) * a.Is, a.Is,
                 act, a.Is, kp, a.Is / 32, T::kSh2Parts);
  sycl::group_barrier(it.get_group());
  for (int i = tid; i < a.M * T::kSh2Cols; i += T::kThreads) {
    const int r = i / T::kSh2Cols, c = i % T::kSh2Cols;
    float v = 0.0f;
#pragma unroll
    for (int p = 0; p < T::kSh2Parts; ++p)
      v += slm.rd[c / kSG + T::kSh2Blk * p][r][c % kSG];
    // Padded rows have a zero gate; skip them so NaN/Inf never reaches y.
    const float g = q.sh_gate[r];
    if (g != 0.0f)
      atomic_add(a.y[int64_t(r) * a.H + cb * T::kSh2Cols + c], g * v);
  }
  sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
  sycl::group_barrier(it.get_group());
  for (int t = 0; t < a.M; ++t)
    finish_token(a, q, slm, it, t);
}

} // namespace megamoe
