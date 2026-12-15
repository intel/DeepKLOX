// Copyright (C) 2026 Intel Corporation, All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <ATen/ATen.h>
#include <sycl/sycl.hpp>

#include "../sycl_launch.h"

namespace hc_utils {

using bf16 = sycl::ext::oneapi::bfloat16;

constexpr int kWorkGroupSize = 256;

inline int64_t round_up(int64_t value, int64_t multiple) {
  return (value + multiple - 1) / multiple * multiple;
}

inline float sigmoid(float value) { return 1.0f / (1.0f + sycl::exp(-value)); }

inline void check_bf16_xpu(const at::Tensor &tensor, const char *name) {
  TORCH_CHECK(tensor.is_xpu(), name, " must be on XPU");
  TORCH_CHECK(tensor.scalar_type() == at::kBFloat16, name, " must be bfloat16");
}

inline void check_bf16_xpu(const at::Tensor &tensor, const char *name,
                           const at::Tensor &input) {
  check_bf16_xpu(tensor, name);
  TORCH_CHECK(tensor.device() == input.device(), name,
              " must be on the same XPU device as the input");
}

template <typename Kernel>
void launch_elementwise(sycl::queue &queue, int64_t elements,
                        const Kernel &kernel) {
  deepklox::nd_launch_1d<Kernel>(queue, size_t(elements), kernel,
                                 kWorkGroupSize);
}

} // namespace hc_utils
