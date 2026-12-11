// Copyright (C) 2026 Intel Corporation, All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <ATen/ATen.h>
#include <optional>
#include <tuple>

at::Tensor grouped_gemma_rmsnorm(const at::Tensor &input,
                                 const at::Tensor &weight, double epsilon,
                                 int64_t num_groups);
