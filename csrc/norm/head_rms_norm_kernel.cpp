/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#include "namespace_config.h"
#include <ATen/DeviceGuard.h>
#include <cstdint>
#include "../register_policy.h"
#include "../sycl_launch.h"
#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/sycl.hpp>
#include <torch/extension.h>

namespace {

    template <typename T> class HeadRmsNormKernel;

    constexpr int kWorkGroupSize = 128;
    constexpr int kSubGroupSize = 16;
    constexpr int kHeadDim = 128;
    constexpr int kElemsPerLane = kHeadDim / kSubGroupSize;

    struct HeadSelection {
        int use_head_selection;
        int64_t total_heads;
        int64_t head_dim;
        int64_t norm_head_start;
        int64_t norm_head_num;
    };
    inline int64_t head_row_offset(int64_t row_idx, const HeadSelection& selection) {
        if (!selection.use_head_selection) {
            return row_idx * selection.head_dim;
        }

        const int64_t token_idx = row_idx / selection.norm_head_num;
        const int64_t head_idx = row_idx - token_idx * selection.norm_head_num;
        return ((token_idx * selection.total_heads) +
                selection.norm_head_start +
                head_idx) * selection.head_dim;
    }

    template <typename T>
    void launch_kernel_sycl(
            int rows,
            float epsilon,
            T* __restrict__ x,
            const T* __restrict__ gamma,
            HeadSelection selection) {
        if (rows == 0) return;
        const int threads = rows * kSubGroupSize;
        const int global = ((threads + kWorkGroupSize - 1) / kWorkGroupSize) *
                           kWorkGroupSize;
        auto& queue = c10::xpu::getCurrentXPUStream().queue();

            struct Kernel {
                int rows;
                float epsilon;
                T* __restrict__ x;
                const T* __restrict__ gamma;
                HeadSelection selection;

                auto get(sycl::ext::oneapi::experimental::properties_tag) const {
                    return sycl::ext::oneapi::experimental::properties{
                        sycl::ext::oneapi::experimental::sub_group_size<kSubGroupSize>,
                        DEEPKLOX_GRF_PROP(128)};
                }

                void operator()(sycl::nd_item<1> item) const {
                    auto subgroup = item.get_sub_group();
                    const int row =
                        static_cast<int>(item.get_global_id(0)) /
                        kSubGroupSize;
                    if (row >= rows) return;

                    const int lane =
                        static_cast<int>(subgroup.get_local_linear_id());
                    T* row_data = x + head_row_offset(row, selection);
                    T values[kElemsPerLane];
                    T gamma_values[kElemsPerLane];
                    float sum_sq = 0.0f;
#pragma unroll
                    for (int i = 0; i < kElemsPerLane; ++i) {
                        const int offset = i * kSubGroupSize + lane;
                        values[i] = row_data[offset];
                        gamma_values[i] = gamma[offset];
                        const float value = static_cast<float>(values[i]);
                        sum_sq += value * value;
                    }
                    sum_sq = sycl::reduce_over_group(
                        subgroup, sum_sq, sycl::plus<float>());
                    const float scale =
                        sycl::rsqrt(sum_sq / kHeadDim + epsilon);
#pragma unroll
                    for (int i = 0; i < kElemsPerLane; ++i) {
                        const int offset = i * kSubGroupSize + lane;
                        row_data[offset] = static_cast<T>(
                            static_cast<float>(values[i]) * scale *
                            static_cast<float>(gamma_values[i]));
                    }
                }
            };
            deepklox::nd_launch<HeadRmsNormKernel<T>>(
                queue, sycl::nd_range<1>(global, kWorkGroupSize),
                Kernel{rows, epsilon, x, gamma, selection});
    }

    torch::Tensor head_rms_norm_forward(
            torch::Tensor X,
            const torch::Tensor& gamma,
            int64_t norm_head_start,
            int64_t norm_head_num,
            double eps) {
        TORCH_CHECK(X.is_xpu(), "X must be an XPU tensor");
        TORCH_CHECK(gamma.is_xpu(), "gamma must be an XPU tensor");
        TORCH_CHECK(gamma.device() == X.device(),
              "gamma must be on the same XPU device as X");
  const at::DeviceGuard guard(X.device());
        TORCH_CHECK(X.is_contiguous(), "X must be contiguous");
        TORCH_CHECK(gamma.is_contiguous(), "gamma must be contiguous");
        TORCH_CHECK(X.dim() == 2 || X.dim() == 3, "X must be 2D or 3D");
        TORCH_CHECK(gamma.dim() == 1, "gamma must be 1D");
        TORCH_CHECK(
                X.scalar_type() == at::ScalarType::Half ||
                X.scalar_type() == at::ScalarType::BFloat16,
                "X must be float16 or bfloat16");

        const torch::Tensor gamma_cast =
            (gamma.scalar_type() == X.scalar_type())
            ? gamma
            : gamma.to(X.scalar_type());

        HeadSelection selection{0, 1, 0, 0, 1};
        int64_t M = 0;
        int64_t N = 0;

        if (X.dim() == 2) {
            TORCH_CHECK(norm_head_start == 0, "2D X only supports norm_head_start == 0");
            TORCH_CHECK(norm_head_num == 1, "2D X only supports norm_head_num == 1");
            M = X.size(0);
            N = X.size(1);
            selection.head_dim = N;
        } else {
            const int64_t total_heads = X.size(1);
            TORCH_CHECK(norm_head_start >= 0 && norm_head_start <= total_heads,
                "norm_head_start must be in [0, total_heads]");
    TORCH_CHECK(norm_head_num >= 0, "norm_head_num must be nonnegative");
            N = X.size(2);
            const int64_t max_norm_head_num = total_heads - norm_head_start;
            const int64_t effective_norm_head_num =
                (norm_head_num < max_norm_head_num) ? norm_head_num : max_norm_head_num;

            if (effective_norm_head_num == 0) return X;

            M = X.size(0) * effective_norm_head_num;
            selection.use_head_selection = 1;
            selection.total_heads = total_heads;
            selection.head_dim = N;
            selection.norm_head_start = norm_head_start;
            selection.norm_head_num = effective_norm_head_num;
        }

        TORCH_CHECK(gamma_cast.size(0) == N, "gamma size must match head_dim of X");
        TORCH_CHECK(N == kHeadDim, "Only head_dim == 128 is supported");
  TORCH_CHECK(M <= (INT32_MAX - kWorkGroupSize) / kSubGroupSize,
              "selected row count exceeds the launch index range");

        AT_DISPATCH_SWITCH(
                X.scalar_type(),
                "head_rms_norm_sycl_ext",
                AT_DISPATCH_CASE(
                    at::ScalarType::Half,
                    [&]() {
                        launch_kernel_sycl(
                            static_cast<int>(M), static_cast<float>(eps),
                            X.data_ptr<scalar_t>(),
                            gamma_cast.const_data_ptr<scalar_t>(), selection);
                    })
                AT_DISPATCH_CASE(
                    at::ScalarType::BFloat16,
                    [&]() {
                        launch_kernel_sycl(
                            static_cast<int>(M), static_cast<float>(eps),
                            X.data_ptr<scalar_t>(),
                            gamma_cast.const_data_ptr<scalar_t>(), selection);
                    }));

        return X;
    }

} // namespace

namespace FLASH_NAMESPACE {
torch::Tensor head_rms_norm_forward(
        torch::Tensor X, const torch::Tensor& gamma,
        int64_t norm_head_start, int64_t norm_head_num, double eps) {
    return ::head_rms_norm_forward(X, gamma, norm_head_start, norm_head_num, eps);
}
} // namespace FLASH_NAMESPACE

