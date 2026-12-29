// Copyright (C) 2026 Intel Corporation, All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// Algorithm based on FlashKDA (https://github.com/MoonshotAI/FlashKDA).
#pragma once

#include <ATen/ATen.h>

#include <cstdint>
#include <limits>
#include <sycl/sycl.hpp>

#include "namespace_config.h"

namespace FLASH_NAMESPACE {

// raw_beta [T, H] read in place by the fused conv path: heads unit-stride,
// rows at least H and at most INT32_MAX elements apart (size-1 dims may have
// any stride).
inline bool beta_rows_readable(const at::Tensor& beta) {
  return beta.dim() == 2 && (beta.size(1) <= 1 || beta.stride(1) == 1) &&
         (beta.size(0) <= 1 ||
          (beta.stride(0) >= beta.size(1) &&
           beta.stride(0) <= std::numeric_limits<int32_t>::max()));
}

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

// Fused 4-tap SiLU short conv of q/k inside K1 (q/k are then the raw
// projections). The conv state is only read; kda_prefill_with_conv
// commits it.
struct FlashKdaConvParams {
  const void* weight = nullptr;  // [4, w_stride] bf16 tap-major
  int64_t w_stride = 0;
  int64_t q_off = 0;  // q channel 0 in weight / state
  int64_t k_off = 0;
  const void* state = nullptr;  // [slots, 3, *] bf16
  int64_t slot_stride = 0;
  int64_t tap_stride = 0;
  int64_t x_stride = 0;  // q/k row stride in elements
  const bool* has_init = nullptr;
  int64_t num_slots = 0;  // conv_state.size(0); bounds the valid slots too
};

// Runs the FlashKDA-style C=16 prefill on Xe3P. kFused runs one fused
// kernel, kDecomp the two-stage K1' + K2' kernels, kAuto picks per shape.
// With `strict`, an ineligible call raises "flashkda unavailable:" for
// static reasons (build, dtype, head_dim, gate) and
// "flashkda declined:" for per-batch reasons; otherwise it returns false
// without touching any tensor. Returns true when the kernels ran.
//
// With `conv_params`, K1 convolves q/k inline over the raw projections and
// reads the conv state (the caller commits it afterwards). kAuto runs the
// persistent fused kernel, or the two-stage kernels for batches with fewer
// (sequence, head) items than Xe-cores or at most 128 tokens per sequence on
// average.
//
// The kernels always apply Q/K L2 normalization, the default D**-0.5 scale,
// an in-kernel sigmoid on `raw_beta`, and the bounded sigmoid gate; the
// caller must only dispatch here when those match the request.
//
// `decline_reason_out` receives the decline reason even when `strict` is
// false, where the call would otherwise be silent about it.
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
    const FlashKdaCheckpoints* checkpoints = nullptr,
    const FlashKdaConvParams* conv_params = nullptr,
    std::string* decline_reason_out = nullptr);

// Raises unless `checkpoints` is a valid grid for these arguments (shapes,
// dtypes, layout, alignment, overlap); flash_kda_xe3 runs the same checks.
void flash_kda_check_checkpoints(
    const FlashKdaCheckpoints& checkpoints,
    const at::Tensor& output,
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& raw_gate,
    const at::Tensor& raw_beta,
    const at::Tensor& a_log,
    const at::Tensor& dt_bias,
    const at::Tensor& cu_seqlens,
    const at::Tensor& state_indices,
    const at::Tensor& recurrent_state,
    int64_t batch_size,
    int64_t num_heads,
    int64_t head_dim);

// Checks these arguments against FlashKDA without launching a kernel or
// writing any tensor, and returns the decline reason (empty when eligible).
// With `conv_params` the fused q/k conv is checked, so the caller can pick a
// route before the v conv writes conv_state.
std::string flash_kda_decline_reason(
    sycl::queue& queue,
    const at::Tensor& output,
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& raw_gate,
    const at::Tensor& raw_beta,
    const at::Tensor& recurrent_state,
    const at::Tensor& dt_bias,
    float lower_bound,
    const at::Tensor& cu_seqlens,
    const at::Tensor& state_indices,
    int64_t batch_size,
    int64_t num_tokens,
    int64_t num_heads,
    int64_t head_dim,
    FlashKdaMode mode,
    const FlashKdaConvParams* conv_params = nullptr);

}  // namespace FLASH_NAMESPACE
