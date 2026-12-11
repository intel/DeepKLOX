/***************************************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include <torch/all.h>
#include "namespace_config.h"

namespace FLASH_NAMESPACE {

// D = A * B_high + (A * B_low) * scale  -- FP32-precision GEMM emulated with
// two BF16 DPAS passes over a high/low split of the FP32 weight.
at::Tensor router_gemm_bf16x2(
    at::Tensor A,       // [M, K] bf16
    at::Tensor B_high,  // [K, N] bf16
    at::Tensor B_low,   // [K, N] bf16
    double scale);

} // namespace FLASH_NAMESPACE
