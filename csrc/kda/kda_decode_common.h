/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

// Per-token q/k normalization and gate decay shared by the KDA decode (T=1)
// and MTP kernels.

#include <sycl/sycl.hpp>

// exp of the gate activation: lower_bound * sigmoid(a x) with a lower bound,
// else -a * softplus(x). Each branch returns its own exp so that only one
// form is evaluated.
inline float kda_decode_decay(float a, float x, bool has_lower_bound,
                              float lower_bound) {
  if (has_lower_bound) {
    return sycl::native::exp(lower_bound /
                             (1.0f + sycl::native::exp(-a * x)));
  }
  return sycl::native::exp(
      -a * (sycl::fmax(x, 0.0f) +
            sycl::native::log(1.0f + sycl::native::exp(-sycl::fabs(x)))));
}

// l2norm multipliers for one token, with q and k held as N elements per
// work-item: scale * q / |q| is q * q_mul and k / |k| is k * k_mul.
// reduce(q_sq, k_sq) must replace both per-item partial sums with their totals
// over the group. The sums are clamped at 1e-12.
template <int N, typename Reduce>
inline void kda_l2norm_qk_mul(const float (&q)[N], const float (&k)[N],
                              float scale, Reduce&& reduce, float& q_mul,
                              float& k_mul) {
  float q_sq = 0.0f;
  float k_sq = 0.0f;
  #pragma unroll
  for (int e = 0; e < N; ++e) {
    q_sq = sycl::fma(q[e], q[e], q_sq);
    k_sq = sycl::fma(k[e], k[e], k_sq);
  }
  reduce(q_sq, k_sq);
  q_mul = scale * sycl::rsqrt(sycl::fmax(q_sq, 1e-12f));
  k_mul = sycl::rsqrt(sycl::fmax(k_sq, 1e-12f));
}

// Returns x unchanged; the empty asm keeps fast-math from re-associating the
// multiplications around it.
inline float kda_no_fold(float x) {
#ifdef __SYCL_DEVICE_ONLY__
  asm("" : "+rw"(x));
#endif
  return x;
}

// Scales q to scale * q / |q| and k to k / |k| in place. q is normalized before
// scale is applied: q * inv_norm is at most about 1 in magnitude, so neither
// scale * inv_norm (tiny q) nor q * scale (large q) can overflow first.
template <int N, typename Reduce>
inline void kda_l2norm_qk(float (&q)[N], float (&k)[N], float scale,
                          Reduce&& reduce) {
  float q_inv;
  float k_inv;
  kda_l2norm_qk_mul(q, k, 1.0f, reduce, q_inv, k_inv);
  #pragma unroll
  for (int e = 0; e < N; ++e) {
    q[e] = kda_no_fold(q[e] * q_inv) * scale;
    k[e] *= k_inv;
  }
}
