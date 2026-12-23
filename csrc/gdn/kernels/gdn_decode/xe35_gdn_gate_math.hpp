/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Gate and q/k norm math of the recurrent GDN kernels: the decode / MTP kernels
 * (xe35_recurrent_gated_delta_rule_kernels.hpp and the MTP chunk forms) and
 * gated_delta_rule_verify (xe35_gated_delta_rule_verify_kernels.hpp). One definition, so a
 * fix lands in all of them.
 **************************************************************************************************/
#pragma once

#include <sycl/sycl.hpp>
#include "gdn/kernels/xe35_bf16.hpp"

#include <cute/config.hpp>

namespace deepklox::gdn::detail::gate_math {

// L2-norm epsilon.
static constexpr float eps = 1e-6f;
// Above this the linear branch is exact in FP32 and avoids exp() overflow.
static constexpr float softplus_linear_threshold = 20.0f;
CUTE_DEVICE float act_softplus(float x) {
  if (x < softplus_linear_threshold) {
    // Precise exp: exp(A_log) may amplify a tiny softplus value to O(1).
    return sycl::log1p(sycl::exp(x));
  }
  return x;
}

// Stable sigmoid: exp's argument is never positive, so it cannot overflow.
CUTE_DEVICE float act_sigmoid(float x) {
  const float z = sycl::exp(-sycl::fabs(x));
  // One reciprocal for both signs of x.
  return (x >= 0.0f ? 1.0f : z) * sycl::native::recip(1.0f + z);
}

// -exp(A_log) of a v-head; the kernels compute it once, outside the tokens.
CUTE_DEVICE float decay_rate(float A_log) { return -sycl::native::exp(A_log); }

// A token's decay alpha from its raw logit a, for A_neg = decay_rate(A_log).
CUTE_DEVICE float decay(float a, float dt_bias, float A_neg) {
  return sycl::native::exp(act_softplus(a + dt_bias) * A_neg);
}

// Inverse L2 norm of a q or k vector from its sum of squares.
CUTE_DEVICE float inv_l2norm(float sum_sq) { return sycl::rsqrt(sum_sq + eps); }

/* MTP gates by one gather per sub-group: lane t < kTokens loads token t's a, lane kTokens + t
 * its b, at that token's index. One load per lane: select the array, not two loads and their
 * values. */
template <int kTokens, class GateT>
CUTE_DEVICE float gather_gate(int lane, GateT const* a, GateT const* b, int64_t index) {
  GateT const* const src = lane < kTokens ? a : b;
  return to_float(src[index]);
}

/* Every lane takes the alpha and beta of each token from the lanes of gather_gate's layout;
 * tokens at or past len decay by 1 and add nothing. */
template <int kTokens, class SubGroup>
CUTE_DEVICE void broadcast_gates(SubGroup sg, float gate, int len, float (&alpha)[kTokens],
                                 float (&beta)[kTokens]) {
  CUTE_UNROLL
  for (int t = 0; t < kTokens; ++t) {
    alpha[t] = 1.0f;
    beta[t] = 0.0f;
    if (t < len) {
      alpha[t] = sycl::group_broadcast(sg, gate, t);
      beta[t] = sycl::group_broadcast(sg, gate, kTokens + t);
    }
  }
}

} // namespace deepklox::gdn::detail::gate_math
