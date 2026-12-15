/***************************************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#include <torch/all.h>

#include "utils.h"
#include "router_gemm.h"
#include "router_gemm_bf16x2_impl.hpp"

namespace FLASH_NAMESPACE {

at::Tensor router_gemm_bf16x2(
    at::Tensor A, at::Tensor B_high, at::Tensor B_low, double scale) {
  TORCH_CHECK(A.is_xpu(), "router_gemm_bf16x2: A must be on XPU");
  TORCH_CHECK(
      is_xe3p_arch(A.device().index()),
      "router_gemm_bf16x2: unsupported architecture, requires XE3P (CRI/NVL-P)");
  return router_gemm_kernel::router_gemm_bf16x2_impl(A, B_high, B_low, scale);
}

} // namespace FLASH_NAMESPACE
