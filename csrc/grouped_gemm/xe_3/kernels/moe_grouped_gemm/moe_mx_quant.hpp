/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/

// MXFP8 output quantization of moe_gemm's A operand: e4m3 values, one e8m0 scale per kMxGroup
// columns, the power of two at or above max(amax / 448, 1 / (448 * 512)).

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

}  // namespace deepklox::moe
