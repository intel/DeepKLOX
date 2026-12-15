/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// Head RMS Norm + Smooth Scale + Per-Token Dynamic Quant (int8/fp8).

#include "namespace_config.h"
#include <ATen/DeviceGuard.h>
#include "../register_policy.h"
#include "../sycl_launch.h"
#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <c10/util/Float8_e4m3fn.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/sycl.hpp>
#include <torch/extension.h>

#include <array>
#include <cstdint>
#include <tuple>
#include <type_traits>

namespace {

template <typename In, typename Out, int HeadNum>
class HeadRmsNormDynamicQuantHd8Kernel;
template <typename Out> class HeadRmsNormDynamicQuantHd96Kernel;

constexpr int kSubGroupSize = 32;
constexpr int kHd96WorkGroupSize = 1024;
constexpr int kHd96SubGroupCount = kHd96WorkGroupSize / kSubGroupSize;

#if defined(__SYCL_DEVICE_ONLY__)

inline uint8_t fcvt_half_e4m3(sycl::half h) {
  uint8_t dst;
  asm("{\n"
      ".decl IN_HF v_type=G type=HF num_elts=32 alias=<%1,0>\n"
      ".decl OUT_B v_type=G type=B  num_elts=32 alias=<%0,0>\n"
      "fcvt (M1_NM, 32) OUT_B(0,0)<1>  IN_HF(0,0)<1;1,0>\n"
      "}\n"
      : "=rw"(dst)
      : "rw"(h));
  return dst;
}

inline uint8_t fcvt_half_e5m2(sycl::half h) {
  uint8_t dst;
  asm("{\n"
      ".decl IN_HF  v_type=G type=HF num_elts=32 alias=<%1,0>\n"
      ".decl OUT_UB v_type=G type=UB num_elts=32 alias=<%0,0>\n"
      "fcvt (M1_NM, 32) OUT_UB(0,0)<1>  IN_HF(0,0)<1;1,0>\n"
      "}\n"
      : "=rw"(dst)
      : "rw"(h));
  return dst;
}
#endif

template <typename Tout>
inline Tout quant_convert(float value) {
  if constexpr (std::is_same_v<Tout, int8_t>) {
    return static_cast<int8_t>(static_cast<int>(sycl::round(value)));
  } else {
#if defined(__SYCL_DEVICE_ONLY__)
    const sycl::half half_value = static_cast<sycl::half>(value);
    uint8_t bits;
    if constexpr (std::is_same_v<Tout, at::Float8_e4m3fn>) {
      bits = fcvt_half_e4m3(half_value);
    } else {
      bits = fcvt_half_e5m2(half_value);
    }
    return sycl::bit_cast<Tout>(bits);
#else
    return sycl::bit_cast<Tout>(static_cast<Tout>(value));
#endif
  }
}

// head_dim=8 assigns one complete head to each work-item.
template <typename In, typename Out, int HeadNum>
void launch_kernel_hd8(int num_tokens, float eps, float max_dtype_val,
                       const In* input, const float* norm_weight,
                       const float* smooth_scale, Out* quant_out,
                       float* per_token_scale) {
  static_assert(sizeof(Out) == sizeof(uint8_t));
  constexpr int head_dim = 8;
  constexpr int work_group_size = 128;
  constexpr int total_elements = HeadNum * head_dim;
  if constexpr (work_group_size < HeadNum || work_group_size % HeadNum != 0) {
    TORCH_CHECK(false, "work_group_size must be a multiple of head_num and not "
                       "smaller than head_num for head_dim=8, got work_group_size=",
                work_group_size, " and head_num=", HeadNum, ".");
    return;
  }
  constexpr int tokens_per_group =
      work_group_size >= HeadNum ? work_group_size / HeadNum : 1;
  constexpr int subgroups_per_token = HeadNum / kSubGroupSize;
  static_assert(HeadNum % kSubGroupSize == 0);
  static_assert(work_group_size % kSubGroupSize == 0);
  auto& queue = c10::xpu::getCurrentXPUStream().queue();
    static constexpr int SUBGROUP_MAXIMA_SIZE =
        work_group_size / kSubGroupSize;
    const size_t group_count =
        (static_cast<size_t>(num_tokens) + tokens_per_group - 1) /
        tokens_per_group;
    struct Kernel {
      int num_tokens;
      float eps;
      float max_dtype_val;
      const In* input;
      const float* norm_weight;
      const float* smooth_scale;
      Out* quant_out;
      float* per_token_scale;

      auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::sub_group_size<kSubGroupSize>,
            DEEPKLOX_GRF_PROP(128),
            sycl::ext::oneapi::experimental::work_group_scratch_size(
                SUBGROUP_MAXIMA_SIZE * sizeof(float))};
      }

      void operator()(sycl::nd_item<1> item) const {
        float* subgroup_maxima = deepklox::scratch_ptr<float>();
        constexpr int kernel_tokens_per_group =
              HeadNum <= 128 ? 128 / HeadNum : 1;
          const int lane = static_cast<int>(item.get_local_id(0));
          const int token_in_group = lane / HeadNum;
          const int head = lane - token_in_group * HeadNum;
          const auto subgroup = item.get_sub_group();
          const int subgroup_lane =
              static_cast<int>(subgroup.get_local_linear_id());
          const int subgroup_id = lane / kSubGroupSize;
          const int subgroup_in_token = head / kSubGroupSize;
          const int token = static_cast<int>(item.get_group(0)) *
              kernel_tokens_per_group + token_in_group;
          const bool active = token < num_tokens;
          std::array<float, head_dim> smoothed_cache{};
          float head_abs_max = 0.0f;

          if (active) {
            const In* row = input + static_cast<int64_t>(token) * total_elements;
            const In* head_input = row + head * head_dim;
            float sum_squares = 0.0f;
#pragma unroll
            for (int dim = 0; dim < head_dim; ++dim) {
              const float value = static_cast<float>(head_input[dim]);
              sum_squares += value * value;
            }
            const float head_denom = sycl::rsqrt(sum_squares / head_dim + eps);
#pragma unroll
            for (int dim = 0; dim < head_dim; ++dim) {
              const int offset = head * head_dim + dim;
              const float smoothed = static_cast<float>(head_input[dim]) *
                  head_denom * norm_weight[dim] * smooth_scale[offset];
              smoothed_cache[dim] = smoothed;
              head_abs_max = sycl::fmax(head_abs_max, sycl::fabs(smoothed));
            }
          }
          const float subgroup_abs_max = sycl::reduce_over_group(
              subgroup, head_abs_max, sycl::maximum<float>());
          if (subgroup_lane == 0) {
            subgroup_maxima[subgroup_id] = subgroup_abs_max;
          }
          sycl::group_barrier(item.get_group());

          if (subgroup_in_token == 0) {
            const float partial_max = subgroup_lane < subgroups_per_token
                ? subgroup_maxima[token_in_group * subgroups_per_token +
                                   subgroup_lane]
                : 0.0f;
            const float token_abs_max = sycl::reduce_over_group(
                subgroup, partial_max, sycl::maximum<float>());
            if (subgroup_lane == 0) {
              subgroup_maxima[token_in_group * subgroups_per_token] =
                  token_abs_max;
            }
          }
          sycl::group_barrier(item.get_group());

          const float abs_max =
              subgroup_maxima[token_in_group * subgroups_per_token];
          const float inv_scale = abs_max > 0.0f ? max_dtype_val / abs_max : 0.0f;
          if (active && head == 0) {
            per_token_scale[token] = abs_max / max_dtype_val;
          }

          if (active) {
            Out* head_output = quant_out +
                static_cast<int64_t>(token) * total_elements + head * head_dim;
            uint32_t packed_output[2] = {};
#pragma unroll
            for (int dim = 0; dim < head_dim; ++dim) {
              const float quantized = sycl::clamp(smoothed_cache[dim] * inv_scale,
                                                  -max_dtype_val, max_dtype_val);
              const uint8_t quantized_byte =
                  sycl::bit_cast<uint8_t>(quant_convert<Out>(quantized));
              packed_output[dim / sizeof(uint32_t)] |=
                  static_cast<uint32_t>(quantized_byte)
                  << ((dim % sizeof(uint32_t)) * 8);
            }
            auto* packed_head_output = reinterpret_cast<uint32_t*>(head_output);
            packed_head_output[0] = packed_output[0];
            packed_head_output[1] = packed_output[1];
          }
      }
    };
    deepklox::nd_launch<HeadRmsNormDynamicQuantHd8Kernel<In, Out, HeadNum>>(
        queue,
        sycl::nd_range<1>(sycl::range<1>(group_count * work_group_size),
                          sycl::range<1>(work_group_size)),
        Kernel{num_tokens, eps, max_dtype_val, input, norm_weight, smooth_scale,
               quant_out, per_token_scale});
}

// head_dim=96 caches each lane's input elements in private memory.
template <typename Out>
void launch_kernel_hd96(int num_tokens, float eps, float max_dtype_val,
                        const c10::BFloat16* input, const float* norm_weight,
                        const float* smooth_scale, Out* quant_out,
                        float* per_token_scale) {
  constexpr int head_dim = 96;
  constexpr int head_num = 128;
  constexpr int work_group_size = kHd96WorkGroupSize;
  constexpr int subgroup_count = kHd96SubGroupCount;
  constexpr int iterations = head_num / subgroup_count;
  constexpr int total_elements = head_num * head_dim;
  constexpr int values_per_lane = head_dim / kSubGroupSize;
  constexpr int cached_values_per_lane = iterations * values_per_lane;
  static_assert(work_group_size % kSubGroupSize == 0);
  static_assert(subgroup_count == kSubGroupSize);
  static_assert(iterations * subgroup_count == head_num);
  static_assert(values_per_lane * kSubGroupSize == head_dim);
  auto& queue = c10::xpu::getCurrentXPUStream().queue();
    static constexpr int SUBGROUP_ABS_MAXIMA_SIZE = subgroup_count;
    struct Kernel {
      float eps;
      float max_dtype_val;
      const c10::BFloat16* input;
      const float* norm_weight;
      const float* smooth_scale;
      Out* quant_out;
      float* per_token_scale;

      auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::sub_group_size<kSubGroupSize>,
            DEEPKLOX_GRF_PROP(128),
            sycl::ext::oneapi::experimental::work_group_scratch_size(
                SUBGROUP_ABS_MAXIMA_SIZE * sizeof(float))};
      }

      void operator()(sycl::nd_item<1> item) const {
        float* subgroup_abs_maxima = deepklox::scratch_ptr<float>();
          const int token = static_cast<int>(item.get_group(0));
          const int lane = static_cast<int>(item.get_local_id(0));
          const auto subgroup = item.get_sub_group();
          const int subgroup_lane = static_cast<int>(subgroup.get_local_linear_id());
          const int subgroup_id = lane / kSubGroupSize;
          const c10::BFloat16* row = input + static_cast<int64_t>(token) * total_elements;
          Out* output_row = quant_out + static_cast<int64_t>(token) * total_elements;
          std::array<c10::BFloat16, cached_values_per_lane> input_cache;
          std::array<float, values_per_lane> norm_weight_cache;
          std::array<float, cached_values_per_lane> smoothed_cache;
          std::array<float, iterations> denom_cache;

#pragma unroll
          for (int value_index = 0; value_index < values_per_lane;
               ++value_index) {
            const int dim = subgroup_lane + value_index * kSubGroupSize;
            norm_weight_cache[value_index] = norm_weight[dim];
          }

#pragma unroll
          for (int iteration = 0; iteration < iterations; ++iteration) {
            const int head = iteration * kHd96SubGroupCount + subgroup_id;
            const c10::BFloat16* head_input = row + head * head_dim;
#pragma unroll
            for (int value_index = 0; value_index < values_per_lane; ++value_index) {
                const int dim =
                  subgroup_lane + value_index * kSubGroupSize;
              const int cache_index = iteration * values_per_lane + value_index;
              input_cache[cache_index] = head_input[dim];
            }
          }

          float subgroup_abs_max = 0.0f;
#pragma unroll
          for (int iteration = 0; iteration < iterations; ++iteration) {
            const int head = iteration * kHd96SubGroupCount + subgroup_id;
            float sum_squares = 0.0f;
#pragma unroll
            for (int value_index = 0; value_index < values_per_lane; ++value_index) {
                const int dim =
                  subgroup_lane + value_index * kSubGroupSize;
              const int cache_index = iteration * values_per_lane + value_index;
              const float value = static_cast<float>(input_cache[cache_index]);
              sum_squares += value * value;
              smoothed_cache[cache_index] =
                  value * norm_weight_cache[value_index] *
                  smooth_scale[head * head_dim + dim];
            }
            const float head_sum = sycl::reduce_over_group(
                subgroup, sum_squares, sycl::plus<float>());
            const float head_denom = sycl::rsqrt(head_sum / head_dim + eps);
            denom_cache[iteration] = head_denom;
            float lane_abs_max = 0.0f;
#pragma unroll
            for (int value_index = 0; value_index < values_per_lane; ++value_index) {
              const int cache_index = iteration * values_per_lane + value_index;
              const float smoothed = smoothed_cache[cache_index] * head_denom;
              lane_abs_max = sycl::fmax(lane_abs_max, sycl::fabs(smoothed));
            }
            const float head_abs_max = sycl::reduce_over_group(
                subgroup, lane_abs_max, sycl::maximum<float>());
            subgroup_abs_max = sycl::fmax(subgroup_abs_max, head_abs_max);
          }
          if (subgroup_lane == 0) {
            subgroup_abs_maxima[subgroup_id] = subgroup_abs_max;
          }
          sycl::group_barrier(item.get_group());

          if (subgroup_id == 0) {
            const float abs_max = sycl::reduce_over_group(
                subgroup, subgroup_abs_maxima[subgroup_lane],
                sycl::maximum<float>());
            if (subgroup_lane == 0) subgroup_abs_maxima[0] = abs_max;
          }
          sycl::group_barrier(item.get_group());

          const float abs_max = subgroup_abs_maxima[0];
          const float inv_scale = abs_max > 0.0f ? max_dtype_val / abs_max : 0.0f;
          if (lane == 0) per_token_scale[token] = abs_max / max_dtype_val;

#pragma unroll
          for (int iteration = 0; iteration < iterations; ++iteration) {
            const int head = iteration * kHd96SubGroupCount + subgroup_id;
#pragma unroll
            for (int value_index = 0; value_index < values_per_lane; ++value_index) {
                const int dim = subgroup_lane + value_index * kSubGroupSize;
              const int element = head * head_dim + dim;
              const int cache_index = iteration * values_per_lane + value_index;
              const float smoothed =
                  smoothed_cache[cache_index] * denom_cache[iteration];
              const float quantized = sycl::clamp(smoothed * inv_scale,
                                                  -max_dtype_val, max_dtype_val);
              output_row[element] = quant_convert<Out>(quantized);
            }
          }
      }
    };
    deepklox::nd_launch<HeadRmsNormDynamicQuantHd96Kernel<Out>>(
        queue,
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_tokens) * work_group_size),
                           sycl::range<1>(work_group_size)),
        Kernel{eps, max_dtype_val, input, norm_weight, smooth_scale, quant_out,
               per_token_scale});
}

template <typename In, typename Out>
void launch_kernel_sycl(int num_tokens, int head_num, int head_dim, float eps,
                        float max_dtype_val, const In* input,
                        const float* norm_weight, const float* smooth_scale,
                        Out* quant_out, float* per_token_scale) {
  TORCH_CHECK(head_dim == 8 || head_dim == 96,
              "Only head_dim values 8 and 96 are supported, got ", head_dim, ".");
  if (head_dim == 96) {
    TORCH_CHECK(head_num == 128, "head_dim=96 only supports head_num=128, got ",
                head_num, ".");
    launch_kernel_hd96<Out>(num_tokens, eps, max_dtype_val,
                            reinterpret_cast<const c10::BFloat16*>(input),
                            norm_weight, smooth_scale, quant_out, per_token_scale);
    return;
  }
#define DISPATCH_HEAD_NUM(HEAD_NUM) \
  launch_kernel_hd8<In, Out, HEAD_NUM>(num_tokens, eps, max_dtype_val, input, norm_weight, smooth_scale, quant_out, per_token_scale); \
  return
  switch (head_num) {
    case 32: DISPATCH_HEAD_NUM(32);
    case 64: DISPATCH_HEAD_NUM(64);
    case 128: DISPATCH_HEAD_NUM(128);
    case 256: DISPATCH_HEAD_NUM(256);
    default:
      TORCH_CHECK(false, "Unsupported head_num. Only {32, 64, 128, 256} are supported, got ", head_num, ".");
  }
#undef DISPATCH_HEAD_NUM
}

std::tuple<torch::Tensor, torch::Tensor> head_rms_norm_dynamic_quant_forward(
    const torch::Tensor& token_data, const torch::Tensor& norm_weight,
    const torch::Tensor& smooth_scale, double eps, at::ScalarType out_dtype) {
  TORCH_CHECK(token_data.is_xpu(), "token_data must be an XPU tensor");
  TORCH_CHECK(norm_weight.is_xpu(), "norm_weight must be an XPU tensor");
  TORCH_CHECK(smooth_scale.is_xpu(), "smooth_scale must be an XPU tensor");
  TORCH_CHECK(norm_weight.device() == token_data.device() &&
                  smooth_scale.device() == token_data.device(),
              "all tensors must be on the same XPU device");
  const at::DeviceGuard device_guard(token_data.device());
  TORCH_CHECK(token_data.dim() == 3, "token_data must be 3D [num_tokens, head_num, head_dim]");
  TORCH_CHECK(norm_weight.dim() == 1, "norm_weight must be 1D [head_dim]");
  TORCH_CHECK(smooth_scale.dim() == 1, "smooth_scale must be 1D [head_num * head_dim]");
  TORCH_CHECK(norm_weight.scalar_type() == at::ScalarType::Float, "norm_weight must be float32");
  TORCH_CHECK(smooth_scale.scalar_type() == at::ScalarType::Float, "smooth_scale must be float32");
  const auto input = token_data.contiguous();
  const auto weight = norm_weight.contiguous();
  const auto scale = smooth_scale.contiguous();
  const int num_tokens = static_cast<int>(input.size(0));
  const int head_num = static_cast<int>(input.size(1));
  const int head_dim = static_cast<int>(input.size(2));
  TORCH_CHECK(head_dim != 96 || input.scalar_type() == at::ScalarType::BFloat16,
              "head_dim=96 only supports bfloat16 input");
  TORCH_CHECK(weight.size(0) == head_dim, "norm_weight size must equal head_dim");
  TORCH_CHECK(scale.size(0) == head_num * head_dim, "smooth_scale size must equal head_num * head_dim");
  float max_dtype_val;
  if (out_dtype == at::ScalarType::Char) max_dtype_val = 127.0f;
  else if (out_dtype == at::ScalarType::Float8_e4m3fn) max_dtype_val = 448.0f;
  else TORCH_CHECK(false, "Unsupported out_dtype. Use torch.int8 or torch.float8_e4m3fn.");
  auto quant_tokens = torch::empty({num_tokens, head_num * head_dim}, input.options().dtype(out_dtype));
  auto per_token_scale = torch::empty({num_tokens}, input.options().dtype(at::ScalarType::Float));
  if (num_tokens == 0) return {quant_tokens, per_token_scale};
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16, input.scalar_type(),
      "head_rms_norm_dynamic_quant_sycl", [&] {
        if (out_dtype == at::ScalarType::Char) {
          launch_kernel_sycl<scalar_t, int8_t>(num_tokens, head_num, head_dim, static_cast<float>(eps), max_dtype_val, input.const_data_ptr<scalar_t>(), weight.data_ptr<float>(), scale.data_ptr<float>(), quant_tokens.data_ptr<int8_t>(), per_token_scale.data_ptr<float>());
        } else {
          launch_kernel_sycl<scalar_t, c10::Float8_e4m3fn>(num_tokens, head_num, head_dim, static_cast<float>(eps), max_dtype_val, input.const_data_ptr<scalar_t>(), weight.data_ptr<float>(), scale.data_ptr<float>(), quant_tokens.data_ptr<c10::Float8_e4m3fn>(), per_token_scale.data_ptr<float>());
        }
      });
  return {quant_tokens, per_token_scale};
}
}  // namespace

namespace FLASH_NAMESPACE {
std::tuple<torch::Tensor, torch::Tensor> head_rms_norm_dynamic_quant_forward(
    const torch::Tensor& token_data, const torch::Tensor& norm_weight,
    const torch::Tensor& smooth_scale, double eps, at::ScalarType out_dtype) {
  return ::head_rms_norm_dynamic_quant_forward(
      token_data, norm_weight, smooth_scale, eps, out_dtype);
}
}  // namespace FLASH_NAMESPACE

