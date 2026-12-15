/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

// KDA gate and beta activations shared by the fast prefill kernels in
// kda_optimized.cpp and the Xe3P FlashKDA kernels.

#include <sycl/sycl.hpp>

#include <cute/config.hpp>

#ifndef DEEPKLOX_KDA_FACTOR_SIGMOID_APPROX
#define DEEPKLOX_KDA_FACTOR_SIGMOID_APPROX 0
#endif

#if DEEPKLOX_KDA_FACTOR_SIGMOID_APPROX != 0 && \
  DEEPKLOX_KDA_FACTOR_SIGMOID_APPROX != 1
#error "DEEPKLOX_KDA_FACTOR_SIGMOID_APPROX must be 0 or 1"
#endif

namespace kda_gate {

CUTE_DEVICE float kda_factor_sigmoid(float value) {
#if DEEPKLOX_KDA_FACTOR_SIGMOID_APPROX == 1
  if (sycl::fabs(value) <= 8.0f) {
    const float half_value = 0.5f * value;
    const float square = half_value * half_value;
    const float tanh_approx = half_value * (27.0f + square) *
        sycl::native::recip(27.0f + 9.0f * square);
    return sycl::fmin(1.0f, sycl::fmax(0.0f, 0.5f + 0.5f * tanh_approx));
  }
#endif
  constexpr float kLog2E = 1.4426950408889634f;
  return sycl::native::recip(
      1.0f + sycl::native::exp2(-value * kLog2E));
}

CUTE_DEVICE float kda_factor_gate_log(
    float a, float x, float lower_bound, bool has_lower_bound) {
  constexpr float kLog2E = 1.4426950408889634f;
  constexpr float kLn2 = 0.6931471805599453f;
  return has_lower_bound
      ? lower_bound * kda_factor_sigmoid(a * x)
      : -a * (sycl::fmax(x, 0.0f) +
          kLn2 * sycl::native::log2(
              1.0f + sycl::native::exp2(-sycl::fabs(x) * kLog2E)));
}

} // namespace kda_gate
