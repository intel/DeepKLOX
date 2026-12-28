/*
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */
// Qwen sparse attention (QSA) -- output gate rounded like the unfused kernels.

#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>

#include "../../namespace_config.h"

namespace FLASH_NAMESPACE {

namespace qsa_attn {

// bf16(bf16(out) * bf16(sigmoid(gate))) as bf16 bits: the bits of storing the
// bf16 attention output and gating it in a separate bf16 kernel.
inline uint16_t rounded_gate_bf16(float out, uint16_t gate) {
  using bf16 = sycl::ext::oneapi::bfloat16;
  constexpr float kNegLog2E = -1.4426950408889634f; // -log2(e) (0xbfb8aa3b)
  const float g = float(sycl::bit_cast<bf16>(gate));
  const float sig = float(bf16(1.0f / (1.0f + sycl::native::exp2(g * kNegLog2E))));
  return sycl::bit_cast<uint16_t>(bf16(float(bf16(out)) * sig));
}

} // namespace qsa_attn

} // namespace FLASH_NAMESPACE
