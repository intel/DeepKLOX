/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/

// MX output quantization of moe_gemm's A operand, one e8m0 scale per kMxGroup columns:
// MXFP8: e4m3 values, the scale the power of two at or above max(amax / 448, 1 / (448 * 512)).
// MXFP4: e2m1 values, the power of two at or above max(max(amax, 1e-10) / 6, 1e-10), or (OCP)
// 2^(floor(log2(max(amax, 1e-10))) - 2) with the values clamped to +-6.

#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>

namespace deepklox::moe {

constexpr int kMxGroup = 32;
constexpr float kE4m3Max = 448.0f;

// e8m0 byte of the scale of a group whose |value| max is amax.
inline uint8_t mxfp8_scale_e8m0(float amax) {
  const float s = sycl::fmax(amax / kE4m3Max, 1.0f / (kE4m3Max * 512.0f));
  const uint32_t bits = sycl::bit_cast<uint32_t>(s);
  return static_cast<uint8_t>((bits >> 23) + ((bits & 0x7FFFFFu) != 0u));
}

// 1 / scale of an e8m0 byte (exact: a power of two).
inline float mxfp8_inverse_scale(uint8_t e8m0) {
  return sycl::bit_cast<float>(static_cast<uint32_t>(254 - e8m0) << 23);
}

constexpr float kE2m1Max = 6.0f;
constexpr float kMxfp4Eps = 1e-10f;

// e8m0 byte of the MXFP4 scale of a group whose |value| max is amax.
inline uint8_t mxfp4_scale_e8m0(float amax) {
  const float s = sycl::fmax(sycl::fmax(amax, kMxfp4Eps) / kE2m1Max, kMxfp4Eps);
  const uint32_t bits = sycl::bit_cast<uint32_t>(s);
  return static_cast<uint8_t>((bits >> 23) + ((bits & 0x7FFFFFu) != 0u));
}

inline uint8_t mxfp4_scale_e8m0(float amax, bool ocp) {
  if (ocp) return static_cast<uint8_t>((sycl::bit_cast<uint32_t>(sycl::fmax(amax, kMxfp4Eps)) >> 23) - 2);
  return mxfp4_scale_e8m0(amax);
}

// value * inverse scale as an e2m1 input: clamped to +-6 under the OCP rule (it can reach 8).
inline float mxfp4_scaled(float value, float inv, bool ocp) {
  const float x = value * inv;
  return ocp ? sycl::fmax(-kE2m1Max, sycl::fmin(x, kE2m1Max)) : x;
}

}  // namespace deepklox::moe
