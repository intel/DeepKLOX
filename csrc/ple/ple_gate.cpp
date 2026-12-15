// Copyright (C) 2026 Intel Corporation, All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include "ple_interface.h"

#include <ATen/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/sycl.hpp>

#include "../hc/hc_utils.hpp"
#include "../sycl_launch.h"

using hc_utils::bf16;
using hc_utils::check_bf16_xpu;
using hc_utils::kWorkGroupSize;
using hc_utils::sigmoid;

namespace {

class PleGateKernel {
public:
  PleGateKernel(const bf16 *key, const bf16 *value, const bf16 *hidden,
                const bf16 *norm_key, const bf16 *norm_query,
                const bf16 *norm_conv, bf16 *gated, bf16 *normalized,
                int64_t key_stride, int64_t value_stride, int64_t hidden_size,
                int64_t hc_count, float epsilon)
      : key_(key), value_(value), hidden_(hidden), norm_key_(norm_key),
        norm_query_(norm_query), norm_conv_(norm_conv), gated_(gated),
        normalized_(normalized), key_stride_(key_stride),
        value_stride_(value_stride), hidden_size_(hidden_size),
        hc_count_(hc_count), epsilon_(epsilon) {}

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::work_group_scratch_size(
            4 * sizeof(float))};
  }

  void operator()(const sycl::nd_item<1> &item) const {
    float *scratch_ = deepklox::scratch_ptr<float>();
    const int64_t row_stream = item.get_group(0);
    const int64_t row = row_stream / hc_count_;
    const int64_t stream = row_stream % hc_count_;
    const int64_t stream_offset = stream * hidden_size_;
    const int64_t key_base = row * key_stride_ + stream_offset;
    const int64_t hidden_base = row * hidden_size_ * hc_count_ + stream_offset;

    float key_sum_sq = 0.0f;
    float query_sum_sq = 0.0f;
    for (int64_t dim = item.get_local_id(0); dim < hidden_size_;
         dim += item.get_local_range(0)) {
      const float key = static_cast<float>(key_[key_base + dim]);
      const float query = static_cast<float>(hidden_[hidden_base + dim]);
      key_sum_sq += key * key;
      query_sum_sq += query * query;
    }
    key_sum_sq = sycl::reduce_over_group(item.get_group(), key_sum_sq,
                                         sycl::plus<float>());
    query_sum_sq = sycl::reduce_over_group(item.get_group(), query_sum_sq,
                                           sycl::plus<float>());
    if (item.get_local_id(0) == 0) {
      scratch_[0] =
          sycl::rsqrt(key_sum_sq / static_cast<float>(hidden_size_) + epsilon_);
      scratch_[1] = sycl::rsqrt(
          query_sum_sq / static_cast<float>(hidden_size_) + epsilon_);
    }
    sycl::group_barrier(item.get_group());

    float dot = 0.0f;
    for (int64_t dim = item.get_local_id(0); dim < hidden_size_;
         dim += item.get_local_range(0)) {
      const int64_t weight_offset = stream_offset + dim;
      const bf16 key_normalized = static_cast<bf16>(
          static_cast<float>(key_[key_base + dim]) * scratch_[0] *
          (1.0f + static_cast<float>(norm_key_[weight_offset])));
      const bf16 query_normalized = static_cast<bf16>(
          static_cast<float>(hidden_[hidden_base + dim]) * scratch_[1] *
          (1.0f + static_cast<float>(norm_query_[weight_offset])));
      const bf16 product =
          static_cast<bf16>(static_cast<float>(key_normalized) *
                            static_cast<float>(query_normalized));
      dot += static_cast<float>(product);
    }
    dot = sycl::reduce_over_group(item.get_group(), dot, sycl::plus<float>());
    if (item.get_local_id(0) == 0) {
      const bf16 rounded_dot = static_cast<bf16>(dot);
      const bf16 rounded_scaled =
          static_cast<bf16>(static_cast<float>(rounded_dot) /
                            sycl::sqrt(static_cast<float>(hidden_size_)));
      const float scaled = static_cast<float>(rounded_scaled);
      const float sign = scaled > 0.0f ? 1.0f : (scaled < 0.0f ? -1.0f : 0.0f);
      const bf16 magnitude = static_cast<bf16>(
          sycl::sqrt(sycl::fmax(sycl::fabs(scaled), 1.0e-6f)));
      scratch_[2] = static_cast<float>(
          static_cast<bf16>(sigmoid(sign * static_cast<float>(magnitude))));
    }
    sycl::group_barrier(item.get_group());

    float gated_sum_sq = 0.0f;
    for (int64_t dim = item.get_local_id(0); dim < hidden_size_;
         dim += item.get_local_range(0)) {
      const bf16 value = static_cast<bf16>(
          scratch_[2] * static_cast<float>(value_[row * value_stride_ + dim]));
      gated_[hidden_base + dim] = value;
      const float materialized = static_cast<float>(value);
      gated_sum_sq += materialized * materialized;
    }
    gated_sum_sq = sycl::reduce_over_group(item.get_group(), gated_sum_sq,
                                           sycl::plus<float>());
    if (item.get_local_id(0) == 0) {
      scratch_[3] = sycl::rsqrt(
          gated_sum_sq / static_cast<float>(hidden_size_) + epsilon_);
    }
    sycl::group_barrier(item.get_group());
    for (int64_t dim = item.get_local_id(0); dim < hidden_size_;
         dim += item.get_local_range(0)) {
      const int64_t weight_offset = stream_offset + dim;
      normalized_[hidden_base + dim] = static_cast<bf16>(
          static_cast<float>(gated_[hidden_base + dim]) * scratch_[3] *
          (1.0f + static_cast<float>(norm_conv_[weight_offset])));
    }
  }

private:
  const bf16 *key_;
  const bf16 *value_;
  const bf16 *hidden_;
  const bf16 *norm_key_;
  const bf16 *norm_query_;
  const bf16 *norm_conv_;
  bf16 *gated_;
  bf16 *normalized_;
  int64_t key_stride_;
  int64_t value_stride_;
  int64_t hidden_size_;
  int64_t hc_count_;
  float epsilon_;
};

} // namespace

std::tuple<at::Tensor, at::Tensor>
ple_gate(const at::Tensor &key, const at::Tensor &value,
         const at::Tensor &hidden, const at::Tensor &norm_key,
         const at::Tensor &norm_query, const at::Tensor &norm_conv,
         double epsilon) {
  check_bf16_xpu(hidden, "hidden");
  check_bf16_xpu(key, "key", hidden);
  check_bf16_xpu(value, "value", hidden);
  check_bf16_xpu(norm_key, "norm_key", hidden);
  check_bf16_xpu(norm_query, "norm_query", hidden);
  check_bf16_xpu(norm_conv, "norm_conv", hidden);
  TORCH_CHECK(key.dim() == 2 && value.dim() == 2 && hidden.dim() == 2,
              "key, value, and hidden must be 2D");
  TORCH_CHECK(key.stride(1) == 1 && value.stride(1) == 1 &&
                  hidden.is_contiguous(),
              "key/value need unit inner stride and hidden must be contiguous");
  TORCH_CHECK(norm_key.is_contiguous() && norm_query.is_contiguous() &&
                  norm_conv.is_contiguous(),
              "PLE norm weights must be contiguous");
  TORCH_CHECK(key.size(0) == hidden.size(0) && value.size(0) == hidden.size(0),
              "PLE gate token counts must match");
  const int64_t hidden_size = value.size(1);
  TORCH_CHECK(hidden_size > 0 && hidden.size(1) % hidden_size == 0,
              "hidden width must be a multiple of value width");
  const int64_t hc_count = hidden.size(1) / hidden_size;
  TORCH_CHECK(key.size(1) == hidden.size(1),
              "key and hidden widths must match");
  TORCH_CHECK(norm_key.numel() == hidden.size(1) &&
                  norm_query.numel() == hidden.size(1) &&
                  norm_conv.numel() == hidden.size(1),
              "PLE norm weights must have HC * hidden elements");
  auto gated = at::empty_like(hidden);
  auto normalized = at::empty_like(hidden);
  if (hidden.numel() == 0) {
    return {gated, normalized};
  }
  at::DeviceGuard guard(hidden.device());
  auto &queue = c10::xpu::getCurrentXPUStream().queue();
  const int64_t workgroups = hidden.size(0) * hc_count;
    deepklox::nd_launch(
        queue,
        sycl::nd_range<1>(sycl::range<1>(workgroups * kWorkGroupSize),
                          sycl::range<1>(kWorkGroupSize)),
        PleGateKernel(reinterpret_cast<const bf16 *>(key.data_ptr()),
                      reinterpret_cast<const bf16 *>(value.data_ptr()),
                      reinterpret_cast<const bf16 *>(hidden.data_ptr()),
                      reinterpret_cast<const bf16 *>(norm_key.data_ptr()),
                      reinterpret_cast<const bf16 *>(norm_query.data_ptr()),
                      reinterpret_cast<const bf16 *>(norm_conv.data_ptr()),
                      reinterpret_cast<bf16 *>(gated.data_ptr()),
                      reinterpret_cast<bf16 *>(normalized.data_ptr()),
                      key.stride(0), value.stride(0), hidden_size, hc_count,
                      static_cast<float>(epsilon)));
  return {gated, normalized};
}
