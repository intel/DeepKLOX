/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// Fused add-residual + RMS norm + smooth-scale dynamic quantization.
//
// Per token (row m, hidden dimension k):
//   after_res[m,k] = hidden_states[m,k] + residual[m,k]
//   after_norm[m,k] = after_res[m,k] * rsqrt(mean(after_res^2) + eps)
//                     * norm_weight[k]
//   scaled[m,k] = after_norm[m,k] * smooth_scale[k]
//   per_token_scale[m] = max(abs(scaled[m,:])) / quant_max

#include "namespace_config.h"
#include "../register_policy.h"
#include "../sycl_launch.h"
#include <ATen/ATen.h>
#include <ATen/core/Tensor.h>
#include <c10/core/DeviceGuard.h>
#include <c10/util/Float8_e4m3fn.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/sycl.hpp>
#include <torch/extension.h>

#include <array>
#include <cstdint>
#include <type_traits>

namespace {

template <typename Tin, typename Tout, int HiddenSize>
class AddRmsNormDynamicQuantKernel;

// User-tunable work-group size. It must be a supported multiple of SG_SIZE.
constexpr int SG_SIZE = 32;
constexpr int WORK_GROUP_SIZE = 1024;
static_assert(WORK_GROUP_SIZE >= SG_SIZE && WORK_GROUP_SIZE <= 1024);
static_assert(WORK_GROUP_SIZE % SG_SIZE == 0);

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
    if constexpr (std::is_same_v<Tout, c10::Float8_e4m3fn>) {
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

template <typename Tin>
inline Tin unpack_16(uint32_t packed, int index) {
  const uint16_t bits = static_cast<uint16_t>(packed >> ((index & 1) * 16));
  return sycl::bit_cast<Tin>(bits);
}

template <typename Tin>
inline uint32_t pack_16(Tin low, Tin high) {
  return static_cast<uint32_t>(sycl::bit_cast<uint16_t>(low)) |
         (static_cast<uint32_t>(sycl::bit_cast<uint16_t>(high)) << 16);
}

template <typename Tout>
struct QuantMax;

template <>
struct QuantMax<int8_t> {
  static constexpr float value = 127.0f;
};

template <>
struct QuantMax<c10::Float8_e4m3fn> {
  static constexpr float value = 448.0f;
};

template <typename Tin, typename Tout, int HiddenSize>
void launch_add_rms_norm_dynamic_quant(
    int num_tokens, int hidden_size, bool has_residual, float eps,
    const Tin* hidden_states, const Tin* residual, const float* norm_weight,
    const float* smooth_scale, Tin* after_res, Tin* after_norm, Tout* quant_out,
    float* per_token_scale) {
    constexpr int elements_per_block = 256 / sizeof(Tin);
    constexpr int words_per_block = 256 / sizeof(uint32_t);
    constexpr int subgroup_count = WORK_GROUP_SIZE / SG_SIZE;
    constexpr int block_count = HiddenSize / elements_per_block;
    constexpr int blocks_per_subgroup =
      (block_count + subgroup_count - 1) / subgroup_count;
    constexpr int values_per_lane =
      blocks_per_subgroup * elements_per_block / SG_SIZE;
  static constexpr float quant_max = QuantMax<Tout>::value;
    static_assert(sizeof(Tin) == 2);
    static_assert(HiddenSize % elements_per_block == 0);
    static_assert(words_per_block == 2 * SG_SIZE);
  auto& queue = c10::xpu::getCurrentXPUStream().queue();

    struct Kernel {
      int hidden_size;
      bool has_residual;
      float eps;
      const Tin* hidden_states;
      const Tin* residual;
      const float* norm_weight;
      const float* smooth_scale;
      Tin* after_res;
      Tin* after_norm;
      Tout* quant_out;
      float* per_token_scale;

      auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>,
            DEEPKLOX_GRF_PROP(128)};
      }

      void operator()(sycl::nd_item<2> item) const {
          const int token = static_cast<int>(item.get_group(0));
          const int local_id = static_cast<int>(item.get_local_id(1));
          const auto subgroup = item.get_sub_group();
          const int lane = static_cast<int>(subgroup.get_local_linear_id());
          const int subgroup_id = local_id / SG_SIZE;
          const int64_t row_offset =
              static_cast<int64_t>(token) * hidden_size;
          std::array<float, values_per_lane> value_cache{};
          float local_sum_squares = 0.0f;

#pragma unroll
          for (int block_slot = 0; block_slot < blocks_per_subgroup;
               ++block_slot) {
            const int block = subgroup_id + block_slot * subgroup_count;
            if (block >= block_count) {
              continue;
            }
            const int block_offset = block * elements_per_block;
            const int lane_offset = block_offset + lane * 4;
            const auto* hidden_words = reinterpret_cast<const uint32_t*>(
              hidden_states + row_offset + lane_offset);
            const uint32_t hidden_word0 = hidden_words[0];
            const uint32_t hidden_word1 = hidden_words[1];
            uint32_t residual_word0 = 0;
            uint32_t residual_word1 = 0;
            if (has_residual) {
              const auto* residual_words = reinterpret_cast<const uint32_t*>(
                residual + row_offset + lane_offset);
              residual_word0 = residual_words[0];
              residual_word1 = residual_words[1];
            }
            Tin residual_values[4];
#pragma unroll
            for (int index = 0; index < 4; ++index) {
              const uint32_t hidden_word =
                index < 2 ? hidden_word0 : hidden_word1;
              float value = static_cast<float>(unpack_16<Tin>(
                hidden_word, index));
              if (has_residual) {
              const uint32_t residual_word =
                index < 2 ? residual_word0 : residual_word1;
              value += static_cast<float>(unpack_16<Tin>(
                residual_word, index));
              }
              const Tin residual_value = static_cast<Tin>(value);
              residual_values[index] = residual_value;
              const float residual_float = static_cast<float>(residual_value);
              value_cache[block_slot * elements_per_block / SG_SIZE + index] =
                  residual_float;
              local_sum_squares += residual_float * residual_float;
            }
            auto* after_res_words = reinterpret_cast<uint32_t*>(
              after_res + row_offset + lane_offset);
            after_res_words[0] = pack_16(residual_values[0], residual_values[1]);
            after_res_words[1] = pack_16(residual_values[2], residual_values[3]);
          }

          const float sum_squares = sycl::reduce_over_group(
              item.get_group(), local_sum_squares, sycl::plus<float>());
          const float rms_scale =
              sycl::rsqrt(sum_squares / static_cast<float>(hidden_size) + eps);
          float local_abs_max = 0.0f;

#pragma unroll
      for (int block_slot = 0; block_slot < blocks_per_subgroup;
         ++block_slot) {
        const int block = subgroup_id + block_slot * subgroup_count;
        if (block >= block_count) {
          continue;
        }
        const int lane_offset = block * elements_per_block + lane * 4;
        const auto* weight_words = reinterpret_cast<const uint32_t*>(
            norm_weight + lane_offset);
        const auto* smooth_words = reinterpret_cast<const uint32_t*>(
            smooth_scale + lane_offset);
        Tin norm_values[4];
#pragma unroll
        for (int index = 0; index < 4; ++index) {
          const int cache_index =
            block_slot * elements_per_block / SG_SIZE + index;
          const Tin norm_value = static_cast<Tin>(
            value_cache[cache_index] * rms_scale *
            sycl::bit_cast<float>(weight_words[index]));
          norm_values[index] = norm_value;
          const float smoothed = static_cast<float>(norm_value) *
            sycl::bit_cast<float>(smooth_words[index]);
          value_cache[cache_index] = smoothed;
          local_abs_max =
            sycl::fmax(local_abs_max, sycl::fabs(smoothed));
        }
        auto* after_norm_words = reinterpret_cast<uint32_t*>(
            after_norm + row_offset + lane_offset);
        after_norm_words[0] = pack_16(norm_values[0], norm_values[1]);
        after_norm_words[1] = pack_16(norm_values[2], norm_values[3]);
      }

          const float token_abs_max = sycl::reduce_over_group(
              item.get_group(), local_abs_max, sycl::maximum<float>());
          const float token_scale = token_abs_max / quant_max;
          const float inv_scale =
              token_abs_max > 0.0f ? quant_max / token_abs_max : 0.0f;
          if (local_id == 0) {
            per_token_scale[token] = token_scale;
          }

#pragma unroll
          for (int block_slot = 0; block_slot < blocks_per_subgroup;
               ++block_slot) {
            const int block = subgroup_id + block_slot * subgroup_count;
            if (block >= block_count) {
              continue;
            }
            uint32_t packed_quant = 0;
#pragma unroll
            for (int index = 0; index < 4; ++index) {
              const int cache_index =
                  block_slot * elements_per_block / SG_SIZE + index;
              const float quantized = sycl::clamp(
                  value_cache[cache_index] * inv_scale, -quant_max, quant_max);
              const uint8_t bits = sycl::bit_cast<uint8_t>(
                  quant_convert<Tout>(quantized));
              packed_quant |= static_cast<uint32_t>(bits) << (index * 8);
            }
            const int lane_offset =
                block * elements_per_block + lane * 4;
            *reinterpret_cast<uint32_t*>(
                quant_out + row_offset + lane_offset) = packed_quant;
          }
      }
    };
    deepklox::nd_launch<AddRmsNormDynamicQuantKernel<Tin, Tout, HiddenSize>>(
        queue,
        sycl::nd_range<2>(
            sycl::range<2>(static_cast<size_t>(num_tokens), WORK_GROUP_SIZE),
            sycl::range<2>(1, WORK_GROUP_SIZE)),
        Kernel{hidden_size, has_residual, eps, hidden_states, residual,
               norm_weight, smooth_scale, after_res, after_norm, quant_out,
               per_token_scale});
}

template <typename Tin, typename Tout>
void dispatch_hidden_size(
    int num_tokens, int hidden_size, bool has_residual, float eps,
    const Tin* hidden_states, const Tin* residual, const float* norm_weight,
    const float* smooth_scale, Tin* after_res, Tin* after_norm, Tout* quant_out,
    float* per_token_scale) {
#define LAUNCH_FOR_HIDDEN_SIZE(HiddenSize)                                   \
  case HiddenSize:                                                          \
    return launch_add_rms_norm_dynamic_quant<                               \
        Tin, Tout, HiddenSize>(                                             \
        num_tokens, hidden_size, has_residual, eps, hidden_states, residual, \
        norm_weight, smooth_scale, after_res, after_norm, quant_out,         \
        per_token_scale)

  switch (hidden_size) {
    LAUNCH_FOR_HIDDEN_SIZE(256);
    LAUNCH_FOR_HIDDEN_SIZE(512);
    LAUNCH_FOR_HIDDEN_SIZE(768);
    LAUNCH_FOR_HIDDEN_SIZE(1024);
    LAUNCH_FOR_HIDDEN_SIZE(1280);
    LAUNCH_FOR_HIDDEN_SIZE(1536);
    LAUNCH_FOR_HIDDEN_SIZE(1792);
    LAUNCH_FOR_HIDDEN_SIZE(2048);
    LAUNCH_FOR_HIDDEN_SIZE(2304);
    LAUNCH_FOR_HIDDEN_SIZE(2560);
    LAUNCH_FOR_HIDDEN_SIZE(2816);
    LAUNCH_FOR_HIDDEN_SIZE(3072);
    LAUNCH_FOR_HIDDEN_SIZE(3328);
    LAUNCH_FOR_HIDDEN_SIZE(3584);
    LAUNCH_FOR_HIDDEN_SIZE(3840);
    LAUNCH_FOR_HIDDEN_SIZE(4096);
    LAUNCH_FOR_HIDDEN_SIZE(4352);
    LAUNCH_FOR_HIDDEN_SIZE(4608);
    LAUNCH_FOR_HIDDEN_SIZE(4864);
    LAUNCH_FOR_HIDDEN_SIZE(5120);
    LAUNCH_FOR_HIDDEN_SIZE(5376);
    LAUNCH_FOR_HIDDEN_SIZE(5632);
    LAUNCH_FOR_HIDDEN_SIZE(5888);
    LAUNCH_FOR_HIDDEN_SIZE(6144);
    LAUNCH_FOR_HIDDEN_SIZE(6400);
    LAUNCH_FOR_HIDDEN_SIZE(6656);
    LAUNCH_FOR_HIDDEN_SIZE(6912);
    LAUNCH_FOR_HIDDEN_SIZE(7168);
    LAUNCH_FOR_HIDDEN_SIZE(7424);
    LAUNCH_FOR_HIDDEN_SIZE(7680);
    LAUNCH_FOR_HIDDEN_SIZE(7936);
    LAUNCH_FOR_HIDDEN_SIZE(8192);
    default:
      TORCH_CHECK(false, "Unsupported hidden_size: ", hidden_size);
  }

#undef LAUNCH_FOR_HIDDEN_SIZE
}

template <typename Tin, typename Tout>
void launch_typed(
    const at::Tensor& hidden_states, const at::Tensor& residual,
    const at::Tensor& norm_weight, const at::Tensor& smooth_scale,
    at::Tensor& quant_out, at::Tensor& per_token_scale, at::Tensor& after_res,
    at::Tensor& after_norm, bool has_residual, float eps) {
  const int num_tokens = static_cast<int>(hidden_states.size(0));
  const int hidden_size = static_cast<int>(hidden_states.size(1));
  dispatch_hidden_size<Tin, Tout>(
      num_tokens, hidden_size, has_residual, eps,
      hidden_states.const_data_ptr<Tin>(),
      has_residual ? residual.const_data_ptr<Tin>() : nullptr,
      norm_weight.const_data_ptr<float>(), smooth_scale.const_data_ptr<float>(),
      after_res.data_ptr<Tin>(), after_norm.data_ptr<Tin>(),
      quant_out.data_ptr<Tout>(), per_token_scale.data_ptr<float>());
}

void add_rms_norm_dynamic_quant_forward(
    const at::Tensor& hidden_states, const at::Tensor& residual,
    const at::Tensor& norm_weight, const at::Tensor& smooth_scale,
    at::Tensor& quant_out, at::Tensor& per_token_scale, at::Tensor& after_res,
    at::Tensor& after_norm, double eps) {
  at::DeviceGuard guard(hidden_states.device());

  TORCH_CHECK(hidden_states.is_xpu(), "hidden_states must be an XPU tensor");
  TORCH_CHECK(norm_weight.is_xpu(), "norm_weight must be an XPU tensor");
  TORCH_CHECK(smooth_scale.is_xpu(), "smooth_scale must be an XPU tensor");
  TORCH_CHECK(quant_out.is_xpu(), "quant_out must be an XPU tensor");
  TORCH_CHECK(per_token_scale.is_xpu(),
              "per_token_scale must be an XPU tensor");
  TORCH_CHECK(after_res.is_xpu(), "after_res must be an XPU tensor");
  TORCH_CHECK(after_norm.is_xpu(), "after_norm must be an XPU tensor");
  TORCH_CHECK(norm_weight.device() == hidden_states.device() &&
                  smooth_scale.device() == hidden_states.device() &&
                  quant_out.device() == hidden_states.device() &&
                  per_token_scale.device() == hidden_states.device() &&
                  after_res.device() == hidden_states.device() &&
                  after_norm.device() == hidden_states.device(),
              "all tensors must be on the same device");

  TORCH_CHECK(hidden_states.is_contiguous(),
              "hidden_states must be contiguous");
  TORCH_CHECK(norm_weight.is_contiguous(),
              "norm_weight must be contiguous");
  TORCH_CHECK(smooth_scale.is_contiguous(),
              "smooth_scale must be contiguous");
  TORCH_CHECK(quant_out.is_contiguous(), "quant_out must be contiguous");
  TORCH_CHECK(per_token_scale.is_contiguous(),
              "per_token_scale must be contiguous");
  TORCH_CHECK(after_res.is_contiguous(), "after_res must be contiguous");
  TORCH_CHECK(after_norm.is_contiguous(), "after_norm must be contiguous");
  TORCH_CHECK(hidden_states.dim() == 2, "hidden_states must be 2-D");
  TORCH_CHECK(hidden_states.scalar_type() == at::ScalarType::Half ||
                  hidden_states.scalar_type() == at::ScalarType::BFloat16,
              "hidden_states must be float16 or bfloat16");
  TORCH_CHECK(quant_out.scalar_type() == at::ScalarType::Char ||
                  quant_out.scalar_type() == at::ScalarType::Float8_e4m3fn,
              "quant_out must be int8 or float8_e4m3fn");
  TORCH_CHECK(norm_weight.scalar_type() == at::ScalarType::Float,
              "norm_weight must be float32");
  TORCH_CHECK(smooth_scale.scalar_type() == at::ScalarType::Float,
              "smooth_scale must be float32");
  TORCH_CHECK(per_token_scale.scalar_type() == at::ScalarType::Float,
              "per_token_scale must be float32");
  TORCH_CHECK(after_res.scalar_type() == hidden_states.scalar_type(),
              "after_res dtype must match hidden_states");
  TORCH_CHECK(after_norm.scalar_type() == hidden_states.scalar_type(),
              "after_norm dtype must match hidden_states");

  const int num_tokens = static_cast<int>(hidden_states.size(0));
  const int hidden_size = static_cast<int>(hidden_states.size(1));
  TORCH_CHECK(hidden_size >= 256 && hidden_size % 256 == 0,
              "hidden_size must be a positive multiple of 256, got ",
              hidden_size);
  TORCH_CHECK(hidden_size <= 8192,
              "hidden_size must be <= 8192, got ", hidden_size);
  TORCH_CHECK(quant_out.sizes() == hidden_states.sizes(),
              "quant_out shape must match hidden_states");
  TORCH_CHECK(after_res.sizes() == hidden_states.sizes(),
              "after_res shape must match hidden_states");
  TORCH_CHECK(after_norm.sizes() == hidden_states.sizes(),
              "after_norm shape must match hidden_states");
  TORCH_CHECK(norm_weight.numel() == hidden_size,
              "norm_weight numel must equal hidden_size");
  TORCH_CHECK(smooth_scale.numel() == hidden_size,
              "smooth_scale numel must equal hidden_size");
  TORCH_CHECK(per_token_scale.numel() == num_tokens,
              "per_token_scale numel must equal num_tokens");

  const bool has_residual = residual.numel() != 0;
  if (has_residual) {
    TORCH_CHECK(residual.is_xpu(), "residual must be an XPU tensor");
    TORCH_CHECK(residual.device() == hidden_states.device(),
                "residual must be on the same device as hidden_states");
    TORCH_CHECK(residual.is_contiguous(), "residual must be contiguous");
    TORCH_CHECK(residual.sizes() == hidden_states.sizes(),
                "residual shape must match hidden_states");
    TORCH_CHECK(residual.scalar_type() == hidden_states.scalar_type(),
                "residual dtype must match hidden_states");
  }
  if (num_tokens == 0) {
    return;
  }

  const auto in_dtype = hidden_states.scalar_type();
  const auto out_dtype = quant_out.scalar_type();
  if (in_dtype == at::ScalarType::BFloat16 &&
      out_dtype == at::ScalarType::Char) {
    launch_typed<c10::BFloat16, int8_t>(
        hidden_states, residual, norm_weight, smooth_scale, quant_out,
        per_token_scale, after_res, after_norm, has_residual,
        static_cast<float>(eps));
  } else if (in_dtype == at::ScalarType::BFloat16 &&
             out_dtype == at::ScalarType::Float8_e4m3fn) {
    launch_typed<c10::BFloat16, c10::Float8_e4m3fn>(
        hidden_states, residual, norm_weight, smooth_scale, quant_out,
        per_token_scale, after_res, after_norm, has_residual,
        static_cast<float>(eps));
  } else if (in_dtype == at::ScalarType::Half &&
             out_dtype == at::ScalarType::Char) {
    launch_typed<c10::Half, int8_t>(
        hidden_states, residual, norm_weight, smooth_scale, quant_out,
        per_token_scale, after_res, after_norm, has_residual,
        static_cast<float>(eps));
  } else if (in_dtype == at::ScalarType::Half &&
             out_dtype == at::ScalarType::Float8_e4m3fn) {
    launch_typed<c10::Half, c10::Float8_e4m3fn>(
        hidden_states, residual, norm_weight, smooth_scale, quant_out,
        per_token_scale, after_res, after_norm, has_residual,
        static_cast<float>(eps));
  } else {
    TORCH_CHECK(false, "Unsupported input/output dtype combination");
  }
}

}  // namespace

namespace FLASH_NAMESPACE {
void add_rms_norm_dynamic_quant_forward(
    const at::Tensor& hidden_states, const at::Tensor& residual,
    const at::Tensor& norm_weight, const at::Tensor& smooth_scale,
    at::Tensor& quant_out, at::Tensor& per_token_scale, at::Tensor& after_res,
    at::Tensor& after_norm, double eps) {
  ::add_rms_norm_dynamic_quant_forward(
      hidden_states, residual, norm_weight, smooth_scale, quant_out,
      per_token_scale, after_res, after_norm, eps);
}
}  // namespace FLASH_NAMESPACE