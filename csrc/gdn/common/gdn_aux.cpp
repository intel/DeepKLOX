/******************************************************************************
 * Copyright (c) 2026 Intel Corporation. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Auxiliary GDN kernels for XPU.
 ******************************************************************************/

#include <ATen/xpu/XPUContext.h>
#include <torch/extension.h>

#include "gdn_interface.h"
#include "../../flash_common_xpu.hpp"
#include "../../namespace_config.h"
#include "../../sycl_launch.h"
#include "../../utils.h"

namespace FLASH_NAMESPACE {

namespace {

template <typename scalar_t>
class FusedGdnGatingKernel;

template <typename scalar_t>
void launch_fused_gdn_gating(
    sycl::queue &queue,
    at::Tensor &g,
    at::Tensor &beta_out,
    const at::Tensor &A_log,
    const at::Tensor &a,
    const at::Tensor &b,
    const at::Tensor &dt_bias,
    float softplus_beta,
    float softplus_threshold) {
    const auto numel = a.numel();
    const auto num_heads = a.size(1);
    constexpr int local_size = 256;
    const auto global_size =
        ((numel + local_size - 1) / local_size) * local_size;

    const auto *A_log_ptr = A_log.data_ptr<float>();
    const auto *a_ptr = reinterpret_cast<const scalar_t *>(a.data_ptr());
    const auto *b_ptr = reinterpret_cast<const scalar_t *>(b.data_ptr());
    const auto *dt_bias_ptr = dt_bias.data_ptr<float>();
    auto *g_ptr = g.data_ptr<float>();
    auto *beta_ptr = beta_out.data_ptr<float>();

        struct Kernel {
            int64_t numel;
            int64_t num_heads;
            const scalar_t *a_ptr;
            const float *dt_bias_ptr;
            float softplus_beta;
            float softplus_threshold;
            const float *A_log_ptr;
            float *g_ptr;
            float *beta_ptr;
            const scalar_t *b_ptr;

            void operator()(sycl::nd_item<1> item) const {
                const auto idx = item.get_global_linear_id();
                if (idx >= numel) {
                    return;
                }

                const auto head = idx % num_heads;
                const float x = static_cast<float>(a_ptr[idx]) +
                                dt_bias_ptr[head];
                const float scaled_x = softplus_beta * x;
                const float softplus = scaled_x > softplus_threshold
                    ? x
                    : sycl::log1p(sycl::exp(scaled_x)) / softplus_beta;
                const float g_log =
                    -sycl::exp(A_log_ptr[head]) * softplus;

                g_ptr[idx] = sycl::exp(g_log);
                beta_ptr[idx] =
                    1.0f / (1.0f + sycl::exp(-static_cast<float>(b_ptr[idx])));
            }
        };
        deepklox::nd_launch<FusedGdnGatingKernel<scalar_t>>(
            queue,
            sycl::nd_range<1>(sycl::range<1>(global_size),
                              sycl::range<1>(local_size)),
            Kernel{numel, num_heads, a_ptr, dt_bias_ptr, softplus_beta,
                   softplus_threshold, A_log_ptr, g_ptr, beta_ptr, b_ptr});
}

} // namespace

std::vector<at::Tensor>
fused_gdn_gating(
    const at::Tensor &A_log,
    const at::Tensor &a,
    const at::Tensor &b,
    const at::Tensor &dt_bias,
    float softplus_beta,
    float softplus_threshold) {
    TORCH_CHECK(a.is_xpu() && is_xe3p_arch(a.device().index()),
                "fused_gdn_gating: requires an Xe3P (CRI) device");
    TORCH_CHECK(a.dim() == 2, "a must be 2D [total_seq_len, num_heads]");
    TORCH_CHECK(b.dim() == 2, "b must be 2D [total_seq_len, num_heads]");
    TORCH_CHECK(A_log.dim() == 1, "A_log must be 1D [num_heads]");
    TORCH_CHECK(dt_bias.dim() == 1, "dt_bias must be 1D [num_heads]");
    CHECK_DEVICE(A_log);
    CHECK_DEVICE(a);
    CHECK_DEVICE(b);
    CHECK_DEVICE(dt_bias);
    CHECK_CONTIGUOUS(a);
    CHECK_CONTIGUOUS(b);
    // A_log / dt_bias are tiny per-head vectors ([num_heads]); accept float32,
    // float16 or bfloat16 and upcast to float32 internally so the caller does
    // not have to pre-cast them every step.
    TORCH_CHECK(A_log.scalar_type() == at::kFloat ||
                    A_log.scalar_type() == at::kHalf ||
                    A_log.scalar_type() == at::kBFloat16,
                "A_log must be float32, float16, or bfloat16");
    TORCH_CHECK(dt_bias.scalar_type() == at::kFloat ||
                    dt_bias.scalar_type() == at::kHalf ||
                    dt_bias.scalar_type() == at::kBFloat16,
                "dt_bias must be float32, float16, or bfloat16");
    TORCH_CHECK(a.scalar_type() == at::kFloat ||
                    a.scalar_type() == at::kHalf ||
                    a.scalar_type() == at::kBFloat16,
                "a must be float32, float16, or bfloat16");
    TORCH_CHECK(b.scalar_type() == a.scalar_type(),
                "b must have the same dtype as a");
    TORCH_CHECK(b.sizes() == a.sizes(), "b must have the same shape as a");
    TORCH_CHECK(A_log.size(0) == a.size(1),
                "A_log size must match the number of heads");
    TORCH_CHECK(dt_bias.size(0) == a.size(1),
                "dt_bias size must match the number of heads");
    TORCH_CHECK(softplus_beta > 0.0f, "softplus_beta must be positive");
    TORCH_CHECK(a.numel() > 0 && b.device() == a.device() &&
                    A_log.device() == a.device() &&
                    dt_bias.device() == a.device(),
                "fused_gdn_gating: a must be non-empty and all tensors must be "
                "on the same device");

    const c10::DeviceGuard device_guard(a.device());
    // Upcast the tiny per-head vectors to a contiguous float32 copy when needed
    // (no-op when already float32). The kernel reads them as float*.
    const auto A_log_f = A_log.scalar_type() == at::kFloat
        ? A_log.contiguous()
        : A_log.to(at::kFloat);
    const auto dt_bias_f = dt_bias.scalar_type() == at::kFloat
        ? dt_bias.contiguous()
        : dt_bias.to(at::kFloat);
    auto output_options = a.options().dtype(at::kFloat);
    auto g = torch::empty(a.sizes(), output_options);
    auto beta_out = torch::empty(a.sizes(), output_options);
    auto &queue = at::xpu::getCurrentXPUStream().queue();

    if (a.scalar_type() == at::kFloat) {
        launch_fused_gdn_gating<float>(
            queue, g, beta_out, A_log_f, a, b, dt_bias_f,
            softplus_beta, softplus_threshold);
    } else if (a.scalar_type() == at::kHalf) {
        launch_fused_gdn_gating<sycl::half>(
            queue, g, beta_out, A_log_f, a, b, dt_bias_f,
            softplus_beta, softplus_threshold);
    } else {
        launch_fused_gdn_gating<sycl::ext::oneapi::bfloat16>(
            queue, g, beta_out, A_log_f, a, b, dt_bias_f,
            softplus_beta, softplus_threshold);
    }

    return {g, beta_out};
}

} // namespace FLASH_NAMESPACE
