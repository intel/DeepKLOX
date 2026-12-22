/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include <torch/all.h>

#include "namespace_config.h"

namespace FLASH_NAMESPACE {

// MXFP4 / MXFP8 MoE block decode (M <= 16); y and sync must start zeroed.
void megamoe_decode(const torch::Tensor &x, const torch::Tensor &logits,
                    const torch::Tensor &w13, const torch::Tensor &w13_scale,
                    const torch::Tensor &w2, const torch::Tensor &w2_scale,
                    torch::Tensor &out, torch::Tensor &act, torch::Tensor &y,
                    torch::Tensor &sync, bool renormalize,
                    double routed_scaling_factor, int64_t workers,
                    const std::optional<at::Tensor> &router_w,
                    const std::optional<at::Tensor> &shared_w13,
                    const std::optional<at::Tensor> &shared_w2,
                    const std::optional<at::Tensor> &shared_gate,
                    const std::optional<at::Tensor> &topk_ids,
                    const std::optional<at::Tensor> &topk_weights,
                    const std::optional<at::Tensor> &x_scale,
                    const std::optional<double> &swiglu_limit,
                    const std::optional<at::Tensor> &shared_w13_scale,
                    const std::optional<at::Tensor> &shared_w2_scale,
                    const std::optional<at::Tensor> &router_bias,
                    int64_t expert_start,
                    const std::optional<at::Tensor> &router_x,
                    int64_t shared_mod, int64_t shared_rem,
                    const std::optional<at::Tensor> &shared_expert,
                    int64_t router_scoring = -1, bool clamp_shared = true,
                    const std::optional<at::Tensor> &is_padding = std::nullopt,
                    const std::optional<at::Tensor> &bias13 = std::nullopt,
                    const std::optional<at::Tensor> &bias2 = std::nullopt,
                    bool is_per_expert = false);

// Every MegaMOE kernel instance: (name, spill bytes, largest work-group,
// work-group size, fixed GRF or 0 for the compiler's pick).
std::vector<std::tuple<std::string, int64_t, int64_t, int64_t, int64_t>>
megamoe_kernel_check();

} // namespace FLASH_NAMESPACE
