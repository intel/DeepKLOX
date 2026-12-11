/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/

#pragma once

#include <cmath>
#include <cstdint>

#include "cutlass/float8.h"

namespace sage_v3_online_p_mxfp4 {

struct DirectUE8M0Scale {
  uint8_t scale;
  uint8_t reciprocal;
};

// Constructs UE8M0(exp2(score_max - running_max) / max(E2M1)) directly.
// E2M1's finite maximum is 6, so upward UE8M0 rounding changes exponent at
// the fractional threshold log2(6) - 2.
CUTLASS_HOST_DEVICE
DirectUE8M0Scale direct_e2m1_ue8m0_scale(float x, bool has_score) {
  using Scale = cutlass::float_ue8m0_t;
  using Bits = typename Scale::Base::BitRepresentation;
  static_assert(Bits::EXP_BIAS == 127);
  static_assert(Bits::MIN_EXP == -127);
  static_assert(Bits::MAX_EXP == 127);
  static_assert(Bits::MAX_VALUE == 0xfe);

  constexpr uint8_t kOne = 127;
  constexpr float kExp2UnderflowToZero = -150.0f;
  constexpr float kLog2E2M1MaxFraction = 0x1.2b8036p-1f;

  // This mirrors the reference `amax > 0 ? UE8M0(amax / 6) : 1` behavior,
  // including masked groups, non-finite values, and FP32 exp2 underflow.
  if (!has_score || !(x > kExp2UnderflowToZero)) {
    return {kOne, kOne};
  }
  if (x >= 130.0f) {
    return {Bits::MAX_VALUE, 0};
  }

  float const floor_x = CUTLASS_CMATH_NAMESPACE::floor(x);
  float const fraction = x - floor_x;
  int exponent = static_cast<int>(floor_x) - 2 +
      (fraction > kLog2E2M1MaxFraction ? 1 : 0);
  exponent = exponent < Bits::MIN_EXP ? Bits::MIN_EXP : exponent;
  exponent = exponent > Bits::MAX_EXP ? Bits::MAX_EXP : exponent;

  uint8_t const biased = static_cast<uint8_t>(exponent + Bits::EXP_BIAS);
  return {biased, static_cast<uint8_t>(254u - biased)};
}

CUTLASS_HOST_DEVICE
DirectUE8M0Scale fast_fixed_reference_e2m1_scale(float x) {
  constexpr float kLog2E2M1Max = 0x1.4ae00ep+1f;
  int const exponent =
      static_cast<int>(CUTLASS_CMATH_NAMESPACE::ceil(x - kLog2E2M1Max));
  uint8_t const biased = static_cast<uint8_t>(exponent + 127);
  return {biased, static_cast<uint8_t>(254u - biased)};
}

CUTLASS_HOST_DEVICE
DirectUE8M0Scale fast_e2m1_scale_clamped(float x) {
  using Scale = cutlass::float_ue8m0_t;
  using Bits = typename Scale::Base::BitRepresentation;
  constexpr float kLog2E2M1Max = 0x1.4ae00ep+1f;
  int exponent =
      static_cast<int>(CUTLASS_CMATH_NAMESPACE::ceil(x - kLog2E2M1Max));
  exponent = exponent < Bits::MIN_EXP ? Bits::MIN_EXP : exponent;
  exponent = exponent > Bits::MAX_EXP ? Bits::MAX_EXP : exponent;
  uint8_t const biased = static_cast<uint8_t>(exponent + Bits::EXP_BIAS);
  return {biased, static_cast<uint8_t>(254u - biased)};
}

CUTLASS_HOST_DEVICE
DirectUE8M0Scale fast_fixed_reference_e2m1_scale_clamped(float x) {
  return fast_e2m1_scale_clamped(x);
}

CUTLASS_HOST_DEVICE
DirectUE8M0Scale fast_fixed_reference_e2m1_scale_safe(float x) {
  using Scale = cutlass::float_ue8m0_t;
  using Bits = typename Scale::Base::BitRepresentation;
  constexpr uint8_t kOne = 127;
  constexpr float kLog2E2M1Max = 0x1.4ae00ep+1f;
  if (!(x > -150.0f)) {
    return {kOne, kOne};
  }
  if (x >= 130.0f) {
    return {Bits::MAX_VALUE, 0};
  }
  int exponent =
      static_cast<int>(CUTLASS_CMATH_NAMESPACE::ceil(x - kLog2E2M1Max));
  exponent = exponent < Bits::MIN_EXP ? Bits::MIN_EXP : exponent;
  exponent = exponent > Bits::MAX_EXP ? Bits::MAX_EXP : exponent;
  uint8_t const biased = static_cast<uint8_t>(exponent + Bits::EXP_BIAS);
  return {biased, static_cast<uint8_t>(254u - biased)};
}

} // namespace sage_v3_online_p_mxfp4
