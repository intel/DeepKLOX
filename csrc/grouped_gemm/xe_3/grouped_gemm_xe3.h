/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// Xe3p backend of the MoE grouped-GEMM op. The platform-neutral argument
// checks live in ../grouped_gemm.cpp (FLASH_NAMESPACE::moe_gemm /
// moe_prepack_b), which dispatches here by device architecture.

#include <cstdint>

#include <torch/all.h>
#include "namespace_config.h"

namespace FLASH_NAMESPACE::moe_xe3 {

torch::Tensor moe_gemm(
    torch::Tensor A,
    torch::Tensor B,
    const c10::optional<at::Tensor>& a_scale,
    const c10::optional<at::Tensor>& b_scale,
    const c10::optional<at::Tensor>& bias,  // fp32, bf16 or fp16 [num_experts, N], or none
    torch::Tensor output,
    torch::Tensor m_counts,
    int64_t N,
    int64_t K,
    int64_t num_experts,
    int64_t uniform_m,
    int64_t mid_tiling,  // deepklox.moe_probe.MidTiling: AUTO=0, FORCE_ON=1, FORCE_OFF=2
    int64_t memory_config,  // deepklox.moe_probe.MemoryConfig: AUTO=0, SMALL=1, LARGE=2
    int64_t activation,  // 0 = none, 1 = silu(gate) * up (gate/up GEMM)
    int64_t num_tokens,  // tokens routed into A (speed only), or -1
    int64_t decode,  // decode hint (speed only): -1 none, 0 prefill, 1 decode
    const c10::optional<at::Tensor>& out_scale,        // gate/up MX: quantized output's scales
    const c10::optional<at::Tensor>& out_scale_desc,  // and their layout (moe_a_scale_desc)
    int64_t out_scale_rule);  // MXFP4 scale exponent: 0 ceil, 1 OCP floor


torch::Tensor moe_prepack_b(torch::Tensor b, bool e4m3_activations, bool int8_activations,
                            bool gate_up);

// Test hook: the memory configuration (deepklox.moe_probe.MemoryConfig.SMALL or LARGE) moe_gemm
// detected for torch's current queue on XPU device `device_index`, before any override
// (tests/test_moe_memory_config.py).
int64_t moe_memory_config(int64_t device_index);

} // namespace FLASH_NAMESPACE::moe_xe3
