/******************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 ******************************************************************************/

#pragma once

#include <torch/all.h>
#include "../namespace_config.h"

// MoE grouped-GEMM torch entry points, defined in grouped_gemm.cpp: argument
// checks, then the Xe3p backend (xe_3/grouped_gemm_xe3.h, namespace moe_xe3).

namespace FLASH_NAMESPACE {

// Block-2D copies (A, B and D loads / stores) take a 24-bit surface width in
// bytes and a 24-bit height in rows (SPV_INTEL_2d_block_io "Restrictions");
// past that the field wraps and the copy reads or writes the wrong addresses.
inline constexpr int64_t kBlock2dMaxExtent = int64_t{1} << 24;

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
    int64_t activation,   // 0 = none, 1 = silu(gate) * up (gate/up GEMM: bf16, mxfp8, fp8 tensor-scaled,
                          // mxfp4, W4A8 or INT4 x INT8, not fp8_block; output N/2 wide)
    int64_t num_tokens,   // tokens routed into A (speed only), or -1
    int64_t decode,  // decode hint (speed only): -1 none, 0 prefill, 1 decode
    // Gate/up MX only: output MX quantized in A's format (e4m3 [Total_M, N/2] or packed e2m1
    // [Total_M, N/4]) and its e8m0 scales written to out_scale, laid out by out_scale_desc
    // (moe_a_scale_desc of m_counts, scale_k N/64); both or neither.
    const c10::optional<at::Tensor>& out_scale,
    const c10::optional<at::Tensor>& out_scale_desc,
    // MXFP4 out_scale exponent: 0 ceil(log2(amax / 6)), 1 OCP floor(log2(amax)) - 2.
    int64_t out_scale_rule);

// The kernel's own device B prepack.
torch::Tensor moe_prepack_b(torch::Tensor b, bool e4m3_activations, bool int8_activations,
                            bool gate_up);

} // namespace FLASH_NAMESPACE
