/*
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */
// Qwen sparse attention (QSA) -- output gate rounded like the unfused kernels.

#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>

#include "../../namespace_config.h"

#ifdef __SYCL_DEVICE_ONLY__
// SPV_INTEL_sigmoid: what Triton emits on Xe for 1 / (1 + exp(-x)).
extern SYCL_EXTERNAL float __spirv_FSigmoidINTEL(float);
#endif

namespace FLASH_NAMESPACE {

namespace qsa_attn {

// bf16(bf16(out) * bf16(sigmoid(gate))) as bf16 bits: the bits of storing the
// bf16 attention output and gating it in a separate bf16 kernel.
inline uint16_t rounded_gate_bf16(float out, uint16_t gate) {
  using bf16 = sycl::ext::oneapi::bfloat16;
  float sig = 0.f;
#ifdef __SYCL_DEVICE_ONLY__
  sig = float(bf16(__spirv_FSigmoidINTEL(float(sycl::bit_cast<bf16>(gate)))));
#endif
  return sycl::bit_cast<uint16_t>(bf16(float(bf16(out)) * sig));
}

} // namespace qsa_attn

} // namespace FLASH_NAMESPACE
