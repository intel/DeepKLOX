// Copyright (C) 2026 Intel Corporation, All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include "grouped_gemma_rmsnorm.h"

#include <ATen/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/sycl.hpp>

#include "../hc/hc_row_norm.hpp"
#include "../sycl_launch.h"

using hc_utils::bf16;
using hc_utils::check_bf16_xpu;
using hc_utils::kWorkGroupSize;
using hc_utils::launch_row_norm_vec;

namespace {

class GroupedGemmaRmsNormKernel {
public:
  GroupedGemmaRmsNormKernel(const bf16 *input, const bf16 *weight, bf16 *output,
                            int64_t group_dim, int64_t num_groups,
                            bool shared_weight, float epsilon)
      : input_(input), weight_(weight), output_(output), group_dim_(group_dim),
        num_groups_(num_groups), shared_weight_(shared_weight),
        epsilon_(epsilon) {}

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::work_group_scratch_size(
            sizeof(float))};
  }

  void operator()(const sycl::nd_item<1> &item) const {
    float *scratch_ = deepklox::scratch_ptr<float>();
    const int64_t row_group = item.get_group(0);
    const int64_t group = row_group % num_groups_;
    const int64_t base = row_group * group_dim_;
    float sum_sq = 0.0f;
    for (int64_t dim = item.get_local_id(0); dim < group_dim_;
         dim += item.get_local_range(0)) {
      const float value = static_cast<float>(input_[base + dim]);
      sum_sq += value * value;
    }
    sum_sq =
        sycl::reduce_over_group(item.get_group(), sum_sq, sycl::plus<float>());
    if (item.get_local_id(0) == 0) {
      scratch_[0] =
          sycl::rsqrt(sum_sq / static_cast<float>(group_dim_) + epsilon_);
    }
    sycl::group_barrier(item.get_group());
    const int64_t weight_base = shared_weight_ ? 0 : group * group_dim_;
    for (int64_t dim = item.get_local_id(0); dim < group_dim_;
         dim += item.get_local_range(0)) {
      const float value = static_cast<float>(input_[base + dim]);
      const float weight = static_cast<float>(weight_[weight_base + dim]);
      output_[base + dim] =
          static_cast<bf16>(value * scratch_[0] * (1.0f + weight));
    }
  }

private:
  const bf16 *input_;
  const bf16 *weight_;
  bf16 *output_;
  int64_t group_dim_;
  int64_t num_groups_;
  bool shared_weight_;
  float epsilon_;
};

} // namespace

at::Tensor grouped_gemma_rmsnorm(const at::Tensor &input,
                                 const at::Tensor &weight, double epsilon,
                                 int64_t num_groups) {
  check_bf16_xpu(input, "input");
  check_bf16_xpu(weight, "weight", input);
  TORCH_CHECK(input.dim() == 2, "input must be [tokens, hidden]");
  TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
  TORCH_CHECK(weight.is_contiguous(), "weight must be contiguous");
  TORCH_CHECK(num_groups > 0, "num_groups must be positive");
  TORCH_CHECK(input.size(1) % num_groups == 0,
              "hidden size must be divisible by num_groups");
  const int64_t group_dim = input.size(1) / num_groups;
  TORCH_CHECK(weight.numel() == group_dim || weight.numel() == input.size(1),
              "weight must contain group_dim or hidden elements");
  auto output = at::empty_like(input);
  if (input.numel() == 0) {
    return output;
  }
  at::DeviceGuard guard(input.device());
  auto &queue = c10::xpu::getCurrentXPUStream().queue();
  if (launch_row_norm_vec<false>(
          queue, input, nullptr, nullptr, weight, nullptr,
          reinterpret_cast<bf16 *>(output.data_ptr()), num_groups, group_dim,
          weight.numel() == group_dim, static_cast<float>(epsilon))) {
    return output;
  }
  const int64_t workgroups = input.size(0) * num_groups;
    deepklox::nd_launch(
        queue,
        sycl::nd_range<1>(sycl::range<1>(workgroups * kWorkGroupSize),
                          sycl::range<1>(kWorkGroupSize)),
        GroupedGemmaRmsNormKernel(
            reinterpret_cast<const bf16 *>(input.data_ptr()),
            reinterpret_cast<const bf16 *>(weight.data_ptr()),
            reinterpret_cast<bf16 *>(output.data_ptr()), group_dim, num_groups,
            weight.numel() == group_dim, static_cast<float>(epsilon)));
  return output;
}
