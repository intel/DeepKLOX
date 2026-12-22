/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include <ATen/ATen.h>

#include <optional>

#include "namespace_config.h"

namespace FLASH_NAMESPACE {

// Single-pass streaming recurrent KDA prefill for head_dim == 128.
// Reads each (sequence, head) state once into fp32 registers, streams tokens
// [cu_seqlens[b], cu_seqlens[b + 1]), and writes the final state once.
//
// In pool mode (state_indices provided), updates state_in_out in place at
// valid slots and zeroes outputs for out-of-range slots without touching state.
// In non-pool mode, reads initial_state (or starts from zero when absent) and
// writes the final state to final_state.
at::Tensor kda_short_prefill_fwd(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& g,
    const at::Tensor& beta,
    const at::Tensor& cu_seqlens,
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    std::optional<float> lower_bound,
    float scale,
    bool use_qk_l2norm,
    bool pool_mode,
    const std::optional<at::Tensor>& initial_state,
    const at::Tensor& state_indices,
    at::Tensor& final_state,
    const std::optional<at::Tensor>& out);

// Returns true when tensor pointers and strides satisfy the alignment
// required by kda_short_prefill_fwd.
bool kda_short_prefill_aligned(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& g,
    const at::Tensor& dt_bias,
    const std::optional<at::Tensor>& initial_state,
    const at::Tensor& final_state,
    const std::optional<at::Tensor>& out);

}  // namespace FLASH_NAMESPACE
