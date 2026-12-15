// Copyright (C) 2026 Intel Corporation, All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include "hc_interface.h"

#include <ATen/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/sycl.hpp>

#include "../hc/hc_row_norm.hpp"

using hc_utils::bf16;
using hc_utils::check_bf16_xpu;
using hc_utils::kCombineFewTokens;
using hc_utils::kSiluVecMinValues;
using hc_utils::kWorkGroupSize;
using hc_utils::launch_elementwise;
using hc_utils::launch_row_chunks;
using hc_utils::launch_row_norm_vec;
using hc_utils::sigmoid;
namespace hc = hc_kernels;

namespace {

class HcSiluKernel {
public:
  HcSiluKernel(const bf16 *input, bf16 *output, int64_t elements, float divisor)
      : input_(input), output_(output), elements_(elements), divisor_(divisor) {
  }

  void operator()(const sycl::nd_item<1> &item) const {
    const int64_t index = item.get_global_id(0);
    if (index >= elements_) {
      return;
    }
    const float value = static_cast<float>(input_[index]) / divisor_;
    output_[index] = static_cast<bf16>(value * sigmoid(value));
  }

private:
  const bf16 *input_;
  bf16 *output_;
  int64_t elements_;
  float divisor_;
};

class HcGateMixKernel {
public:
  HcGateMixKernel(const bf16 *input, const bf16 *gate, bf16 *output,
                  int64_t elements, int64_t hidden_size, int64_t hc_count)
      : input_(input), gate_(gate), output_(output), elements_(elements),
        hidden_size_(hidden_size), hc_count_(hc_count) {}

  void operator()(const sycl::nd_item<1> &item) const {
    const int64_t index = item.get_global_id(0);
    if (index >= elements_) {
      return;
    }
    const int64_t row = index / hidden_size_;
    const int64_t dim = index % hidden_size_;
    const int64_t row_base = row * hidden_size_ * hc_count_;
    float result = 0.0f;
    for (int64_t stream = 0; stream < hc_count_; ++stream) {
      const int64_t offset = row_base + stream * hidden_size_ + dim;
      result += sigmoid(static_cast<float>(gate_[offset])) *
                static_cast<float>(input_[offset]);
    }
    output_[index] = static_cast<bf16>(result / static_cast<float>(hc_count_));
  }

private:
  const bf16 *input_;
  const bf16 *gate_;
  bf16 *output_;
  int64_t elements_;
  int64_t hidden_size_;
  int64_t hc_count_;
};

class HcCombineKernel {
public:
  HcCombineKernel(const bf16 *residual, const bf16 *block_output,
                  const bf16 *injection, bf16 *output, int64_t elements,
                  int64_t hidden_size, int64_t hc_count)
      : residual_(residual), block_output_(block_output), injection_(injection),
        output_(output), elements_(elements), hidden_size_(hidden_size),
        hc_count_(hc_count) {}

  void operator()(const sycl::nd_item<1> &item) const {
    const int64_t index = item.get_global_id(0);
    if (index >= elements_) {
      return;
    }
    const int64_t row_width = hidden_size_ * hc_count_;
    const int64_t row = index / row_width;
    const int64_t row_offset = index % row_width;
    const int64_t stream = row_offset / hidden_size_;
    const int64_t dim = row_offset % hidden_size_;
    const float injection_weight =
        injection_ == nullptr
            ? 1.0f
            : 2.0f * sigmoid(static_cast<float>(
                                 injection_[row * hc_count_ + stream]) /
                             static_cast<float>(hc_count_));
    output_[index] = static_cast<bf16>(
        static_cast<float>(residual_[index]) +
        static_cast<float>(block_output_[row * hidden_size_ + dim]) *
            injection_weight);
  }

private:
  const bf16 *residual_;
  const bf16 *block_output_;
  const bf16 *injection_;
  bf16 *output_;
  int64_t elements_;
  int64_t hidden_size_;
  int64_t hc_count_;
};

class HcCombineNormKernel {
public:
  HcCombineNormKernel(const bf16 *residual, const bf16 *block_output,
                      const bf16 *injection, const bf16 *weight, bf16 *combined,
                      bf16 *normalized, int64_t hidden_size, int64_t hc_count,
                      bool shared_weight, float epsilon)
      : residual_(residual), block_output_(block_output), injection_(injection),
        weight_(weight), combined_(combined), normalized_(normalized),
        hidden_size_(hidden_size), hc_count_(hc_count),
        shared_weight_(shared_weight), epsilon_(epsilon) {}

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::work_group_scratch_size(
            sizeof(float))};
  }

  void operator()(const sycl::nd_item<1> &item) const {
    float *scratch = deepklox::scratch_ptr<float>();
    const int64_t row_stream = item.get_group(0);
    const int64_t row = row_stream / hc_count_;
    const int64_t stream = row_stream % hc_count_;
    const int64_t base = row_stream * hidden_size_;
    const float injection_weight =
        injection_ == nullptr
            ? 1.0f
            : 2.0f * sigmoid(static_cast<float>(
                                 injection_[row * hc_count_ + stream]) /
                             static_cast<float>(hc_count_));
    float sum_sq = 0.0f;
    for (int64_t dim = item.get_local_id(0); dim < hidden_size_;
         dim += item.get_local_range(0)) {
      const bf16 value = static_cast<bf16>(
          static_cast<float>(residual_[base + dim]) +
          static_cast<float>(block_output_[row * hidden_size_ + dim]) *
              injection_weight);
      combined_[base + dim] = value;
      const float materialized = static_cast<float>(value);
      sum_sq += materialized * materialized;
    }
    sum_sq =
        sycl::reduce_over_group(item.get_group(), sum_sq, sycl::plus<float>());
    if (item.get_local_id(0) == 0) {
      scratch[0] =
          sycl::rsqrt(sum_sq / static_cast<float>(hidden_size_) + epsilon_);
    }
    sycl::group_barrier(item.get_group());
    const int64_t weight_base = shared_weight_ ? 0 : stream * hidden_size_;
    for (int64_t dim = item.get_local_id(0); dim < hidden_size_;
         dim += item.get_local_range(0)) {
      const float value = static_cast<float>(combined_[base + dim]);
      const float weight = static_cast<float>(weight_[weight_base + dim]);
      normalized_[base + dim] =
          static_cast<bf16>(value * scratch[0] * (1.0f + weight));
    }
  }

private:
  const bf16 *residual_;
  const bf16 *block_output_;
  const bf16 *injection_;
  const bf16 *weight_;
  bf16 *combined_;
  bf16 *normalized_;
  int64_t hidden_size_;
  int64_t hc_count_;
  bool shared_weight_;
  float epsilon_;
};

} // namespace

at::Tensor hc_silu(const at::Tensor &input, int64_t hc_count) {
  check_bf16_xpu(input, "input");
  TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
  TORCH_CHECK(hc_count > 0, "hc_count must be positive");
  auto output = at::empty_like(input);
  at::DeviceGuard guard(input.device());
  auto &queue = c10::xpu::getCurrentXPUStream().queue();
  if (input.numel() >= kSiluVecMinValues &&
      input.numel() % hc::kChunkValues == 0 &&
      hc::aligned16(input.data_ptr()) && hc::aligned16(output.data_ptr())) {
    const int64_t items = input.numel() / hc::kChunkValues;
    launch_elementwise(
        queue, items,
        hc::HcSiluVecKernel<128>(
            reinterpret_cast<const hc::Chunk *>(input.data_ptr()),
            reinterpret_cast<hc::Chunk *>(output.data_ptr()), items,
            static_cast<float>(hc_count)));
    return output;
  }
  launch_elementwise(
      queue, input.numel(),
      HcSiluKernel(reinterpret_cast<const bf16 *>(input.data_ptr()),
                   reinterpret_cast<bf16 *>(output.data_ptr()), input.numel(),
                   static_cast<float>(hc_count)));
  return output;
}

at::Tensor hc_gate_mix(const at::Tensor &input, const at::Tensor &gate,
                       int64_t hc_count) {
  check_bf16_xpu(input, "input");
  check_bf16_xpu(gate, "gate", input);
  TORCH_CHECK(input.dim() == 2 && gate.sizes() == input.sizes(),
              "input and gate must have the same [tokens, HC * hidden] shape");
  TORCH_CHECK(input.is_contiguous() && gate.is_contiguous(),
              "input and gate must be contiguous");
  TORCH_CHECK(hc_count > 0 && input.size(1) % hc_count == 0,
              "hidden size must be divisible by hc_count");
  const int64_t hidden_size = input.size(1) / hc_count;
  auto output = at::empty({input.size(0), hidden_size}, input.options());
  at::DeviceGuard guard(input.device());
  auto &queue = c10::xpu::getCurrentXPUStream().queue();
  if (hc_count == 4 && hidden_size % hc::kChunkValues == 0 &&
      hc::aligned16(input.data_ptr()) && hc::aligned16(gate.data_ptr()) &&
      hc::aligned16(output.data_ptr())) {
    const int hidden_chunks = hidden_size / hc::kChunkValues;
    using Kernel = hc::HcGateMixVecKernel<4, 1, 256>;
    launch_row_chunks(
        queue, input.size(0), hidden_chunks, Kernel::kItems, 64,
        Kernel(reinterpret_cast<const hc::Chunk *>(input.data_ptr()),
               reinterpret_cast<const hc::Chunk *>(gate.data_ptr()),
               reinterpret_cast<hc::Chunk *>(output.data_ptr()),
               hidden_chunks));
    return output;
  }
  launch_elementwise(
      queue, output.numel(),
      HcGateMixKernel(reinterpret_cast<const bf16 *>(input.data_ptr()),
                      reinterpret_cast<const bf16 *>(gate.data_ptr()),
                      reinterpret_cast<bf16 *>(output.data_ptr()),
                      output.numel(), hidden_size, hc_count));
  return output;
}

at::Tensor hc_combine(const at::Tensor &residual,
                      const at::Tensor &block_output,
                      const std::optional<at::Tensor> &injection,
                      int64_t hc_count) {
  check_bf16_xpu(residual, "residual");
  check_bf16_xpu(block_output, "block_output", residual);
  TORCH_CHECK(residual.dim() == 2 && block_output.dim() == 2,
              "residual and block_output must be 2D");
  TORCH_CHECK(residual.is_contiguous() && block_output.is_contiguous(),
              "residual and block_output must be contiguous");
  TORCH_CHECK(hc_count > 0 && residual.size(1) % hc_count == 0,
              "residual hidden size must be divisible by hc_count");
  const int64_t hidden_size = residual.size(1) / hc_count;
  TORCH_CHECK(block_output.size(0) == residual.size(0) &&
                  block_output.size(1) == hidden_size,
              "block_output must be [tokens, hidden]");
  const bf16 *injection_ptr = nullptr;
  if (injection.has_value()) {
    check_bf16_xpu(*injection, "injection", residual);
    TORCH_CHECK(injection->dim() == 2 &&
                    injection->size(0) == residual.size(0) &&
                    injection->size(1) == hc_count,
                "injection must be [tokens, hc_count]");
    TORCH_CHECK(injection->is_contiguous(), "injection must be contiguous");
    injection_ptr = reinterpret_cast<const bf16 *>(injection->data_ptr());
  }
  auto output = at::empty_like(residual);
  at::DeviceGuard guard(residual.device());
  auto &queue = c10::xpu::getCurrentXPUStream().queue();
  if (hc_count == 4 && hidden_size % hc::kChunkValues == 0 &&
      hc::aligned16(residual.data_ptr()) &&
      hc::aligned16(block_output.data_ptr()) &&
      hc::aligned16(output.data_ptr())) {
    const int hidden_chunks = hidden_size / hc::kChunkValues;
    auto launch = [&](auto tag, int group_size) {
      using Kernel = typename decltype(tag)::type;
      launch_row_chunks(
          queue, residual.size(0) * hc_count, hidden_chunks, Kernel::kItems,
          group_size,
          Kernel(reinterpret_cast<const hc::Chunk *>(residual.data_ptr()),
                 reinterpret_cast<const hc::Chunk *>(block_output.data_ptr()),
                 injection_ptr,
                 reinterpret_cast<hc::Chunk *>(output.data_ptr()),
                 hidden_chunks));
    };
    if (residual.size(0) < kCombineFewTokens) {
      launch(hc::Tag<hc::HcCombineVecKernel<4, 1, 128>>{}, 128);
    } else {
      launch(hc::Tag<hc::HcCombineVecKernel<4, 2, 128>>{}, 64);
    }
    return output;
  }
  launch_elementwise(
      queue, residual.numel(),
      HcCombineKernel(reinterpret_cast<const bf16 *>(residual.data_ptr()),
                      reinterpret_cast<const bf16 *>(block_output.data_ptr()),
                      injection_ptr,
                      reinterpret_cast<bf16 *>(output.data_ptr()),
                      residual.numel(), hidden_size, hc_count));
  return output;
}

std::tuple<at::Tensor, at::Tensor>
hc_combine_norm(const at::Tensor &residual, const at::Tensor &block_output,
                const std::optional<at::Tensor> &injection,
                const at::Tensor &weight, double epsilon, int64_t hc_count) {
  check_bf16_xpu(residual, "residual");
  check_bf16_xpu(block_output, "block_output", residual);
  check_bf16_xpu(weight, "weight", residual);
  TORCH_CHECK(residual.dim() == 2 && block_output.dim() == 2,
              "residual and block_output must be 2D");
  TORCH_CHECK(residual.is_contiguous() && block_output.is_contiguous() &&
                  weight.is_contiguous(),
              "residual, block_output, and weight must be contiguous");
  TORCH_CHECK(hc_count > 0 && residual.size(1) % hc_count == 0,
              "residual hidden size must be divisible by hc_count");
  const int64_t hidden_size = residual.size(1) / hc_count;
  TORCH_CHECK(block_output.size(0) == residual.size(0) &&
                  block_output.size(1) == hidden_size,
              "block_output must be [tokens, hidden]");
  TORCH_CHECK(weight.numel() == hidden_size ||
                  weight.numel() == residual.size(1),
              "weight must contain hidden or HC * hidden elements");
  const bf16 *injection_ptr = nullptr;
  if (injection.has_value()) {
    check_bf16_xpu(*injection, "injection", residual);
    TORCH_CHECK(injection->dim() == 2 &&
                    injection->size(0) == residual.size(0) &&
                    injection->size(1) == hc_count,
                "injection must be [tokens, hc_count]");
    TORCH_CHECK(injection->is_contiguous(), "injection must be contiguous");
    injection_ptr = reinterpret_cast<const bf16 *>(injection->data_ptr());
  }
  auto combined = at::empty_like(residual);
  auto normalized = at::empty_like(residual);
  if (residual.numel() == 0) {
    return {combined, normalized};
  }
  at::DeviceGuard guard(residual.device());
  auto &queue = c10::xpu::getCurrentXPUStream().queue();
  if (launch_row_norm_vec<true>(
          queue, residual,
          reinterpret_cast<const bf16 *>(block_output.data_ptr()),
          injection_ptr, weight, reinterpret_cast<bf16 *>(combined.data_ptr()),
          reinterpret_cast<bf16 *>(normalized.data_ptr()), hc_count,
          hidden_size, weight.numel() == hidden_size,
          static_cast<float>(epsilon))) {
    return {combined, normalized};
  }
  const int64_t workgroups = residual.size(0) * hc_count;
  deepklox::nd_launch<HcCombineNormKernel>(
      queue,
      sycl::nd_range<1>(sycl::range<1>(workgroups * kWorkGroupSize),
                        sycl::range<1>(kWorkGroupSize)),
      HcCombineNormKernel(
          reinterpret_cast<const bf16 *>(residual.data_ptr()),
          reinterpret_cast<const bf16 *>(block_output.data_ptr()),
          injection_ptr, reinterpret_cast<const bf16 *>(weight.data_ptr()),
          reinterpret_cast<bf16 *>(combined.data_ptr()),
          reinterpret_cast<bf16 *>(normalized.data_ptr()), hidden_size,
          hc_count, weight.numel() == hidden_size,
          static_cast<float>(epsilon)));
  return {combined, normalized};
}
