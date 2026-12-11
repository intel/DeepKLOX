/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// Symmetric per-token dynamic quantization with a per-channel
// `smooth_scale` pre-multiplier.

#include "namespace_config.h"
#include <cstdint>
#include "../register_policy.h"
#include "../sycl_launch.h"

#include <sycl/sycl.hpp>
#include <ATen/ATen.h>
#include <ATen/core/Tensor.h>

#include <torch/extension.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <c10/core/DeviceGuard.h>

namespace FLASH_NAMESPACE {

using bf16 = sycl::ext::oneapi::bfloat16;
using fp16 = sycl::half;

template <typename decl_tag> struct QuantMax;
template <> struct QuantMax<int8_t> { static constexpr float value = 127.0f; };
template <> struct QuantMax<uint8_t> { static constexpr float value = 448.0f; };

inline uint8_t fast_cvt_float_to_e4m3fn(float x) {
    uint32_t bits = sycl::bit_cast<uint32_t>(x);
    uint32_t sign = (bits >> 24) & 0x80u;
    uint32_t abs_bits = bits & 0x7FFFFFFFu;
    uint32_t rounded = abs_bits + 0x00080000u;

    int32_t exp = static_cast<int32_t>(rounded >> 23) - 127 + 7;
    uint32_t mantissa = (rounded & 0x7FFFFFu) >> 20;

    if (exp >= 16) return static_cast<uint8_t>(sign | 0x7Eu);
    if (exp <= 0) return static_cast<uint8_t>(sign);
    return static_cast<uint8_t>(sign | (static_cast<uint32_t>(exp) << 3) | mantissa);
}

inline uint8_t cvt_float_to_e4m3fn(float x) {
#ifdef __SYCL_DEVICE_ONLY__
    const uint32_t bits = sycl::bit_cast<uint32_t>(x);
    const uint32_t odd =
        (bits & 0xFFFFE000u) | ((bits & 0x00001FFFu) != 0u ? 0x00002000u : 0u);
    sycl::half h = static_cast<sycl::half>(sycl::bit_cast<float>(odd));
    uint8_t dst;
    asm("{\n"
        ".decl IN_HF v_type=G type=HF num_elts=32 alias=<%1,0>\n"
        ".decl OUT_B v_type=G type=B  num_elts=32 alias=<%0,0>\n"
        "fcvt (M1_NM, 32) OUT_B(0,0)<1>  IN_HF(0,0)<1;1,0>\n"
        "}\n"
        : "=rw"(dst)
        : "rw"(h));
    return dst;
#else
    return fast_cvt_float_to_e4m3fn(x);
#endif
}

constexpr int kVec = 8;
constexpr int kSubGroupSize = 32;
constexpr int kPreferredWgSize = 128;
constexpr int kMaxWgSize = 1024;

template <typename T, int N>
struct alignas(sizeof(T) * N) WideVec {
    T v[N];
};

template <typename T_in, typename T_out, int Items>
class ScaleDynamicQuantKernel;

template <typename T_in, typename T_out>
void scale_dynamic_quant_sycl_impl(
    torch::Tensor const& input,
    torch::Tensor const& smooth_scale,
    torch::Tensor& out,
    torch::Tensor& per_token_scale) {

    auto& queue = c10::xpu::getCurrentXPUStream(input.device().index()).queue();

    auto input_ptr = reinterpret_cast<const T_in*>(input.data_ptr());
    auto smooth_scale_ptr = smooth_scale.data_ptr<float>();
    auto out_ptr = reinterpret_cast<T_out*>(out.data_ptr());
    auto per_token_scale_ptr = per_token_scale.data_ptr<float>();

    const int hidden_size = input.size(-1);
    const int num_tokens = input.numel() / hidden_size;

    auto launch = [&]<int ITEMS>() {
        constexpr int CACHE = kVec * ITEMS;

        const int wg_size = hidden_size / CACHE;

        sycl::range<1> GlobalRange(static_cast<size_t>(num_tokens) * wg_size);
        sycl::range<1> LocalRange(wg_size);

        struct Kernel {
            const T_in* input_ptr;
            float* smooth_scale_ptr;
            T_out* out_ptr;
            float* per_token_scale_ptr;
            int hidden_size;
            int wg_size;

            auto get(sycl::ext::oneapi::experimental::properties_tag) const {
                // The global large-GRF mode halves resident threads; ITEMS=1 rows need them for MLP.
                return sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::sub_group_size<kSubGroupSize>,
                    DEEPKLOX_GRF_PROP(128)};
            }

            [[intel::kernel_args_restrict]] void operator()(
                sycl::nd_item<1> item) const {
                constexpr float quant_max = QuantMax<T_out>::value;
                const int token_idx = static_cast<int>(item.get_group(0));
                const int lid = static_cast<int>(item.get_local_id(0));

                const T_in* in_row =
                    input_ptr + static_cast<size_t>(token_idx) * hidden_size;
                T_out* out_row =
                    out_ptr + static_cast<size_t>(token_idx) * hidden_size;

                using InWide = WideVec<T_in, kVec>;
                using ScaleWide = WideVec<float, kVec>;
                using OutVec = sycl::vec<uint8_t, kVec>;

                float cache[kVec * ITEMS];
                float thread_max = 0.0f;

#pragma unroll
                for (int j = 0; j < ITEMS; ++j) {
                    const int base = (lid + j * wg_size) * kVec;
                    const InWide xin = *reinterpret_cast<const InWide*>(in_row + base);
                    const ScaleWide ss =
                        *reinterpret_cast<const ScaleWide*>(smooth_scale_ptr + base);
#pragma unroll
                    for (int v = 0; v < kVec; ++v) {
                        const float s = static_cast<float>(xin.v[v]) * ss.v[v];
                        cache[j * kVec + v] = s;
                        thread_max = sycl::fmax(thread_max, sycl::fabs(s));
                    }
                }

                const float token_max = sycl::reduce_over_group(
                    item.get_group(), thread_max, sycl::maximum<float>());

                if (lid == 0) {
                    per_token_scale_ptr[token_idx] = token_max / quant_max;
                }
                const float inv_scale =
                    (token_max == 0.0f) ? 0.0f : (quant_max / token_max);

#pragma unroll
                for (int j = 0; j < ITEMS; ++j) {
                    const int base = (lid + j * wg_size) * kVec;
                    if constexpr (std::is_same_v<T_out, int8_t>) {
#pragma unroll
                        for (int v = 0; v < kVec; ++v) {
                            out_row[base + v] = static_cast<int8_t>(
                                sycl::rint(cache[j * kVec + v] * inv_scale));
                        }
                    } else {
                        OutVec ov;
#pragma unroll
                        for (int v = 0; v < kVec; ++v) {
                            ov[v] = cvt_float_to_e4m3fn(cache[j * kVec + v] * inv_scale);
                        }
                        *reinterpret_cast<OutVec*>(out_row + base) = ov;
                    }
                }
            }
        };
        deepklox::nd_launch<ScaleDynamicQuantKernel<T_in, T_out, ITEMS>>(
            queue, sycl::nd_range<1>(GlobalRange, LocalRange),
            Kernel{input_ptr, smooth_scale_ptr, out_ptr, per_token_scale_ptr,
                   hidden_size, wg_size});
    };

    int best_items = 0;
    for (int c : {1, 2, 4}) {
        if (hidden_size % (kVec * c) != 0) continue;
        const int wg = hidden_size / (kVec * c);
        if (wg > kMaxWgSize) continue;
        best_items = c;
        if (wg <= kPreferredWgSize) break;
    }
    TORCH_CHECK(best_items != 0,
                "sdq: no valid work-group size for hidden_size=", hidden_size);

    switch (best_items) {
        case 1:  return launch.template operator()<1>();
        case 2:  return launch.template operator()<2>();
        default: return launch.template operator()<4>();
    }
}

#define DISPATCH_SDQ_IMPL(FUNC_NAME, ...) \
    if (in_dtype == at::ScalarType::BFloat16 && out_dtype == at::ScalarType::Char) { \
        FUNC_NAME<bf16, int8_t>(__VA_ARGS__); \
    } else if (in_dtype == at::ScalarType::Half && out_dtype == at::ScalarType::Char) { \
        FUNC_NAME<fp16, int8_t>(__VA_ARGS__); \
    } else if (in_dtype == at::ScalarType::Float && out_dtype == at::ScalarType::Char) { \
        FUNC_NAME<float, int8_t>(__VA_ARGS__); \
    } else if (in_dtype == at::ScalarType::BFloat16 && out_dtype == at::ScalarType::Float8_e4m3fn) { \
        FUNC_NAME<bf16, uint8_t>(__VA_ARGS__); \
    } else if (in_dtype == at::ScalarType::Half && out_dtype == at::ScalarType::Float8_e4m3fn) { \
        FUNC_NAME<fp16, uint8_t>(__VA_ARGS__); \
    } else if (in_dtype == at::ScalarType::Float && out_dtype == at::ScalarType::Float8_e4m3fn) { \
        FUNC_NAME<float, uint8_t>(__VA_ARGS__); \
    } else { \
        TORCH_CHECK(false, "Unsupported in_dtype/out_dtype combination."); \
    }

void scale_dynamic_quant_forward(
    at::Tensor const& input,
    at::Tensor const& smooth_scale,
    at::Tensor& out,
    at::Tensor& per_token_scale) {

    TORCH_CHECK(input.is_xpu(), "input must be on XPU");
    TORCH_CHECK(smooth_scale.device() == input.device() &&
                    out.device() == input.device() &&
                    per_token_scale.device() == input.device(),
                "all tensors must be on the same XPU device");
    at::DeviceGuard guard(input.device());

    TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
    TORCH_CHECK(out.is_contiguous(), "out must be contiguous");
    TORCH_CHECK(smooth_scale.is_contiguous(), "smooth_scale must be contiguous");
    TORCH_CHECK(per_token_scale.is_contiguous(),
                "per_token_scale must be contiguous");
    TORCH_CHECK(input.dim() >= 1, "input must have at least 1 dim");
    TORCH_CHECK(out.sizes() == input.sizes(), "out shape must match input");

    auto in_dtype = input.scalar_type();
    auto out_dtype = out.scalar_type();
    TORCH_CHECK(
        out_dtype == at::kChar || out_dtype == at::kFloat8_e4m3fn,
        "out must be int8 / float8_e4m3fn");
    TORCH_CHECK(smooth_scale.scalar_type() == at::kFloat, "smooth_scale must be fp32");
    TORCH_CHECK(per_token_scale.scalar_type() == at::kFloat, "per_token_scale must be fp32");

    const int64_t hidden_size = input.size(-1);
    TORCH_CHECK(hidden_size >= 64 && hidden_size % 64 == 0,
                "hidden_size must be a positive multiple of 64, got ",
                hidden_size);
    TORCH_CHECK(hidden_size <= 32768,
                "hidden_size exceeds current limit of 32768, got ", hidden_size);
    const int64_t num_tokens = input.numel() / hidden_size;
    TORCH_CHECK(num_tokens <= INT32_MAX, "num_tokens must fit int32");
    TORCH_CHECK(smooth_scale.numel() == hidden_size, "smooth_scale numel mismatch");
    TORCH_CHECK(per_token_scale.numel() == num_tokens, "per_token_scale numel mismatch");

    if (num_tokens == 0) return;

    DISPATCH_SDQ_IMPL(scale_dynamic_quant_sycl_impl,
                      input, smooth_scale, out, per_token_scale);
}

} // namespace FLASH_NAMESPACE