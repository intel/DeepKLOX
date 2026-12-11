// Copyright (C) 2026 Intel Corporation, All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// Algorithm based on FlashKDA (https://github.com/MoonshotAI/FlashKDA).
#pragma once

#include <ATen/ATen.h>

#include <cstdint>
#include <sycl/sycl.hpp>

#include "namespace_config.h"

namespace FLASH_NAMESPACE {

enum class FlashKdaMode { kAuto, kFused, kDecomp };

// In-kernel prefix-cache checkpoints (FlashInfer-compatible layout). For each
// sequence b and j >= 1 with j * every <= len_b, the state after the first
// j * every tokens goes to state[indices[cu_starts[b] + j - 1]] when that
// entry lies before cu_starts[b + 1] and is in [0, N); -1 skips it.
struct FlashKdaCheckpoints {
  at::Tensor state;      // [N, H, V, K], typed like recurrent_state
  at::Tensor cu_starts;  // [B + 1] int32
  at::Tensor indices;    // [M] int32
  int64_t every;         // tokens, a positive multiple of 16
};

// Runs the FlashKDA-style C=16 prefill on Xe3P. kFused runs one fused
// kernel, kDecomp the two-stage K1' + K2' kernels, kAuto picks per shape.
// With `strict`, an ineligible call raises "flashkda unavailable:" for
// static reasons (build, dtype, head_dim, gate) and
// "flashkda declined:" for per-batch reasons; otherwise it returns false
// without touching any tensor. Returns true when the kernels ran.
//
// The kernels always apply Q/K L2 normalization, the default D**-0.5 scale,
// an in-kernel sigmoid on `raw_beta`, and the bounded sigmoid gate; the
// caller must only dispatch here when those match the request.
bool flash_kda_xe3(
    sycl::queue& queue,
    at::Tensor& output,               // [T, H, D] bf16
    const at::Tensor& q,              // [T, H, D] bf16, contiguous
    const at::Tensor& k,              // [T, H, D] bf16, contiguous
    const at::Tensor& v,              // [T, H, D] bf16, contiguous
    const at::Tensor& raw_gate,       // [T, H, D] bf16, contiguous
    const at::Tensor& raw_beta,       // [T, H] fp32 logits
    at::Tensor& recurrent_state,      // [pool, H, V, K] fp32/bf16
    const at::Tensor& a_log,          // [H] fp32
    const at::Tensor& dt_bias,        // [H, D] fp32
    float lower_bound,                // eligible when -5 <= lower_bound < 0
    const at::Tensor& cu_seqlens,     // [B + 1] int32
    const at::Tensor& state_indices,  // [B] int32, -1 skips the sequence
    int64_t batch_size,
    int64_t num_tokens,
    int64_t num_heads,
    int64_t head_dim,
    FlashKdaMode mode,
    bool strict = true,
    const FlashKdaCheckpoints* checkpoints = nullptr);

}  // namespace FLASH_NAMESPACE
