/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// MHC (Manifold-Constrained Hyper-Connections) common utilities for deepklox integration.
//
// This header provides the utility types and functions used by the MHC kernels

#pragma once

#include <ATen/ATen.h>
#include <ATen/DeviceGuard.h>
#include <cstdint>
#include <initializer_list>
#include <c10/xpu/XPUStream.h>
#include <c10/xpu/XPUFunctions.h>
#include <sycl/sycl.hpp>

namespace deepklox {
namespace mhc {

inline void check_hc_inputs(const at::Tensor &reference,
                            std::initializer_list<const at::Tensor *> tensors,
                            const at::Tensor &scale, const at::Tensor &base) {
  TORCH_CHECK(reference.is_xpu(), "input must be on XPU");
  TORCH_CHECK(
      reference.dim() >= 2 && reference.size(-1) > 0,
      "input must have at least two dimensions and positive hidden size");
  TORCH_CHECK(
      reference.size(-2) == 4 && reference.size(-1) <= INT32_MAX / 4,
      "input must use hc_mult=4 and flattened hidden size must fit int32");
  TORCH_CHECK(reference.numel() <= INT32_MAX, "input size must fit int32");
  for (const auto *tensor : tensors) {
    TORCH_CHECK(tensor->device() == reference.device(),
                "all tensors must be on the same XPU device");
    TORCH_CHECK(tensor->numel() <= INT32_MAX, "tensor size must fit int32");
  }
  TORCH_CHECK(scale.is_contiguous() && base.is_contiguous(),
              "hc_scale and hc_base must be contiguous");
}

static inline sycl::queue& getQueue(at::DeviceIndex device_index = -1) {
  auto current_stream = c10::xpu::getCurrentXPUStream(device_index);
  auto& queue = current_stream.queue();
  return queue;
}

// aligned vector generates vectorized load/store on XPU
template <typename scalar_t, int vec_size>
struct alignas(sizeof(scalar_t) * vec_size) aligned_vec {
  scalar_t val[vec_size];

  scalar_t& operator[](int index) { return val[index]; }
  scalar_t const& operator[](int index) const { return val[index]; }
};

// Validates the carried pre-mix of a delayed mHC pre and returns it as a
// contiguous tensor, or an undefined tensor when none is carried.
static inline at::Tensor check_delayed_pre_mix(
    const char* op,
    const c10::optional<at::Tensor>& pre_mix,
    const at::Tensor& residual,
    int64_t num_tokens,
    int64_t hc) {
  if (!pre_mix.has_value() || !pre_mix->defined())
    return at::Tensor();
  TORCH_CHECK(pre_mix->device() == residual.device(),
              op, ": pre_mix must be on the same device as residual");
  TORCH_CHECK(pre_mix->scalar_type() == at::kFloat,
              op, ": pre_mix must be float32");
  TORCH_CHECK(pre_mix->numel() == num_tokens * hc &&
                  pre_mix->size(-1) == hc,
              op, ": pre_mix must have shape [num_tokens, ", hc, "]");
  return pre_mix->contiguous();
}

}  // namespace mhc
}  // namespace deepklox
