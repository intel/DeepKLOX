// Copyright (C) 2026 Intel Corporation, All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <ATen/ATen.h>
#include <optional>
#include <tuple>

at::Tensor hc_silu(const at::Tensor &input, int64_t hc_count);

at::Tensor hc_gate_mix(const at::Tensor &input, const at::Tensor &gate,
                       int64_t hc_count);

at::Tensor hc_combine(const at::Tensor &residual,
                      const at::Tensor &block_output,
                      const std::optional<at::Tensor> &injection,
                      int64_t hc_count);

std::tuple<at::Tensor, at::Tensor>
hc_combine_norm(const at::Tensor &residual, const at::Tensor &block_output,
                const std::optional<at::Tensor> &injection,
                const at::Tensor &weight, double epsilon, int64_t hc_count);

at::Tensor hc_up_gate_mix(const at::Tensor &lora, const at::Tensor &up_weight,
                          const at::Tensor &combined, const at::Tensor &rstd,
                          const at::Tensor &norm_weight, int64_t hc_count);

std::tuple<at::Tensor, at::Tensor, at::Tensor>
hc_combine_down(const at::Tensor &residual, const at::Tensor &block_output,
                const std::optional<at::Tensor> &injection,
                const at::Tensor &weight_t, double epsilon, int64_t hc_count,
                const std::optional<at::Tensor> &block_output2, int64_t k_split,
                int64_t row_groups);
