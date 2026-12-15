// Copyright (C) 2026 Intel Corporation, All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <ATen/ATen.h>
#include <optional>
#include <tuple>

std::tuple<at::Tensor, at::Tensor>
ple_gate(const at::Tensor &key, const at::Tensor &value,
         const at::Tensor &hidden, const at::Tensor &norm_key,
         const at::Tensor &norm_query, const at::Tensor &norm_conv,
         double epsilon);
