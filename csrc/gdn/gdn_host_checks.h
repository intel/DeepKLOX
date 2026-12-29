/******************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Host-side argument checks shared by the GDN ops.
 ******************************************************************************/

#pragma once

#include <cstdint>
#include <limits>

#include <torch/all.h>

#include "../namespace_config.h"

namespace FLASH_NAMESPACE {

// Narrows an int64 size, stride or count to int for a kernel argument.
inline int gdn_dim_i32(int64_t v, const char *what) {
  TORCH_CHECK(v >= 0 && v <= std::numeric_limits<int32_t>::max(), "gdn: ",
              what, " exceeds int32 range or is negative, got ", v);
  return static_cast<int>(v);
}

// a * b narrowed to int (kernel index math), checked without overflow.
inline int gdn_dim_i32_product(int64_t a, int64_t b, const char *what) {
  TORCH_CHECK(a >= 0 && b >= 0 &&
                  (b == 0 || a <= std::numeric_limits<int32_t>::max() / b),
              "gdn: ", what, " = ", a, " * ", b, " exceeds int32 range");
  return static_cast<int>(a * b);
}

// A_log / dt_bias are per-head vectors, upcast to float32 by the ops.
inline void check_gate_param_dtype(const at::Tensor &t, const char *name) {
  TORCH_CHECK(t.scalar_type() == at::kFloat || t.scalar_type() == at::kHalf ||
                  t.scalar_type() == at::kBFloat16,
              name, " must be float32, float16, or bfloat16");
}

} // namespace FLASH_NAMESPACE
