/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include <vector>

#include <torch/all.h>
#include "namespace_config.h"

namespace FLASH_NAMESPACE {

// Standalone depthwise causal conv1d (+ optional SiLU) over token-major
// activations, Xe3P/CRI only.
//
//   y[t][c] = act(bias[c] + sum_k w[k][c] * x[t - (W-1) + k][c])
//
// where the taps before a sequence's first token come from its conv state (or
// are zero). The channel dimension may be split across up to three tensors
// ("segments", e.g. KDA's separate q/k/v projections); segment i covers the
// next x[i].size(1) channels. x and out are segmented independently, and
// segments that are adjacent slices of one buffer are merged into one.
//
// Constraints (checked): bf16 activations and weights, bf16 or fp32 state; every segment
// has a multiple of 32 channels, a 64 B-aligned base and a row stride that is
// a multiple of 8 elements. An `out` row stride that is a multiple of 32
// elements (64 B) takes the streaming store.

// [dim, W] fp32/bf16 -> tap-major [W, dim] bf16. Run once at weight load.
void causal_conv1d_prepare_weight(
    const at::Tensor& weight,             // [dim, W] fp32 or bf16, contiguous
    at::Tensor& weight_tap_major);        // [W, dim] bf16, contiguous

// Prefill / varlen. Writes out rows [0, query_start_loc[-1]); with
// conv_states it also reads each sequence's history (has_initial_state) and
// writes back its last W-1 inputs.
void causal_conv1d_varlen_fwd(
    const std::vector<at::Tensor>& x,     // segments, each [>= num_tokens, c_i] bf16
    const std::vector<at::Tensor>& out,   // segments, each [>= num_tokens, c_i] bf16
    const at::Tensor& weight_tap_major,   // [W, dim] bf16
    const c10::optional<at::Tensor>& bias,               // [dim] bf16
    const c10::optional<at::Tensor>& conv_states,        // [slots, W-1, dim] bf16 or fp32, channels stride-1
    const at::Tensor& query_start_loc,                   // [batch + 1] int32
    const c10::optional<at::Tensor>& cache_indices,      // [batch] int32
    const c10::optional<at::Tensor>& has_initial_state,  // [batch] bool
    int64_t num_tokens,                   // >= query_start_loc[-1]; sizes the grid
    bool silu,
    int64_t pad_slot_id);

// Decode: one token per sequence, conv_state rolled in place.
void causal_conv1d_varlen_update(
    const std::vector<at::Tensor>& x,     // segments, each [batch, c_i] bf16
    const std::vector<at::Tensor>& out,   // segments, each [batch, c_i] bf16
    const at::Tensor& weight_tap_major,   // [W, dim] bf16
    const c10::optional<at::Tensor>& bias,               // [dim] bf16
    const at::Tensor& conv_state,                        // [slots, W-1, dim] bf16 or fp32, channels stride-1
    const c10::optional<at::Tensor>& conv_state_indices, // [batch] int32
    bool silu,
    int64_t pad_slot_id);

} // namespace FLASH_NAMESPACE
