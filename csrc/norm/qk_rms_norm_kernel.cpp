/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// Q/K RMS Norm SYCL extension. One subgroup processes one head.

#include "namespace_config.h"
#include "../register_policy.h"
#include "../sycl_launch.h"
#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/sycl.hpp>
#include <torch/extension.h>

#include <cstdint>

using namespace sycl;

#define SG_SIZE 32

class QkRmsNormKernel;

template <int N> inline void ld_flat(const uint32_t *p, int lane, uint32_t *d) {
#pragma unroll
    for (int i=0; i<N; i++) {
        d[i] = p[i * SG_SIZE + lane];
    }
}
template <int N> inline void st_flat(uint32_t *p, int lane, const uint32_t *s) {
#pragma unroll
    for (int i=0; i<N; i++) {
        p[i * SG_SIZE + lane] = s[i];
    }
}


void rmsnorm_run(sycl::queue &q, uint8_t *d_buf,
                 const float *q_weight, const float *k_weight,
                 int num_token, int q_head_num, int k_head_num,
                 int head_dim, int token_stride, float eps)
{
    constexpr int LARGE_WG = 512;
    static constexpr int HEADS_PER_BLOCK = 1;
    constexpr int HEAD_DIM = 128;
    constexpr int PACKED_PER_HEAD = HEAD_DIM / (SG_SIZE * 2);
    constexpr int NU = HEADS_PER_BLOCK * PACKED_PER_HEAD;
    static_assert(HEAD_DIM % (SG_SIZE * 2) == 0,
                  "SG_SIZE must evenly cover one head");
    static_assert(LARGE_WG % SG_SIZE == 0,
                  "work-group size must be divisible by SG_SIZE");
    const int q_blocks = (q_head_num + HEADS_PER_BLOCK - 1) / HEADS_PER_BLOCK;
    const int k_blocks = (k_head_num + HEADS_PER_BLOCK - 1) / HEADS_PER_BLOCK;
    const int blocks_per_token = q_blocks + k_blocks;
    int64_t total_sgs = (int64_t)num_token * blocks_per_token;
    const int WG = total_sgs < 1024 ? 256 : LARGE_WG;
    int tt = WG * (int)((total_sgs + WG / SG_SIZE - 1) / (WG / SG_SIZE));

        struct Kernel {
            uint8_t *d_buf;
            const float *q_weight;
            const float *k_weight;
            int q_head_num;
            int k_head_num;
            int head_dim;
            int token_stride;
            float eps;
            int q_blocks;
            int blocks_per_token;
            int64_t total_sgs;

            auto get(sycl::ext::oneapi::experimental::properties_tag) const {
                return sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>,
                    DEEPKLOX_GRF_PROP(128)};
            }

            [[intel::kernel_args_restrict]] void operator()(nd_item<1> it) const {
            int gsg = it.get_group_linear_id()*(it.get_local_range(0)/SG_SIZE)
                    + it.get_sub_group().get_group_linear_id();
#ifdef __SYCL_DEVICE_ONLY__
            if (gsg >= total_sgs) return;
            auto sg = it.get_sub_group();
            int lane = sg.get_local_linear_id();
            int token = gsg / blocks_per_token;
            int token_block = gsg - token * blocks_per_token;
            bool is_q = token_block < q_blocks;
            int head_block = is_q ? token_block : token_block - q_blocks;
            int head_num = is_q ? q_head_num : k_head_num;
            int head_start = is_q ? 0 : q_head_num * head_dim;
            const float *weight = is_q ? q_weight : k_weight;
            int valid_heads = sycl::min(HEADS_PER_BLOCK,
                                        head_num - head_block * HEADS_PER_BLOCK);
            uint8_t *block_bytes = d_buf
                                 + ((int64_t)token * token_stride + head_start
                                    + head_block * HEADS_PER_BLOCK * head_dim) * 2;
            uint32_t *block = reinterpret_cast<uint32_t*>(block_bytes);
            uint32_t blk[NU];
            uint32_t sd[NU];
            ld_flat<NU>(block, lane, blk);

            float weight_lo[PACKED_PER_HEAD];
            float weight_hi[PACKED_PER_HEAD];
#pragma unroll
            for (int i=0; i<PACKED_PER_HEAD; i++) {
                int dim = i * SG_SIZE * 2 + lane * 2;
                weight_lo[i] = weight[dim];
                weight_hi[i] = weight[dim + 1];
            }

            float sum_sq[HEADS_PER_BLOCK] = {};
#pragma unroll
            for (int head=0; head<HEADS_PER_BLOCK; head++) {
                int base = head * PACKED_PER_HEAD;
#pragma unroll
                for (int i=0; i<PACKED_PER_HEAD; i++) {
                    uint32_t v = blk[base + i];
                    uint16_t lo = (uint16_t)(v & 0xFFFF);
                    uint16_t hi = (uint16_t)(v >> 16);
                    float f_lo = sycl::bit_cast<sycl::ext::oneapi::bfloat16>(lo);
                    float f_hi = sycl::bit_cast<sycl::ext::oneapi::bfloat16>(hi);
                    sum_sq[head] += f_lo * f_lo + f_hi * f_hi;
                }
            }
#pragma unroll
            for (int head=0; head<HEADS_PER_BLOCK; head++) {
                sum_sq[head] = sycl::reduce_over_group(
                    sg, sum_sq[head], sycl::plus<float>());
            }

#pragma unroll
            for (int head=0; head<HEADS_PER_BLOCK; head++) {
                int base = head * PACKED_PER_HEAD;
                float rms_inv = sycl::rsqrt(sum_sq[head] / (float)head_dim + eps);
#pragma unroll
                for (int i=0; i<PACKED_PER_HEAD; i++) {
                    uint32_t v = blk[base + i];
                    uint16_t lo = (uint16_t)(v & 0xFFFF);
                    uint16_t hi = (uint16_t)(v >> 16);
                    float f_lo = sycl::bit_cast<sycl::ext::oneapi::bfloat16>(lo)
                               * rms_inv * weight_lo[i];
                    float f_hi = sycl::bit_cast<sycl::ext::oneapi::bfloat16>(hi)
                               * rms_inv * weight_hi[i];
                    uint16_t r_lo = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(f_lo));
                    uint16_t r_hi = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(f_hi));
                    sd[base + i] = (uint32_t)r_lo | ((uint32_t)r_hi << 16);
                }
            }

            if (valid_heads == HEADS_PER_BLOCK) {
                st_flat<NU>(block, lane, sd);
            } else {
                st_flat<PACKED_PER_HEAD>(block, lane, sd);
            }
#endif
            }
        };
        deepklox::nd_launch<QkRmsNormKernel>(
            q, nd_range<1>(tt, WG),
            Kernel{d_buf, q_weight, k_weight, q_head_num, k_head_num, head_dim,
                   token_stride, eps, q_blocks, blocks_per_token, total_sgs});
}


torch::Tensor qk_rms_norm_forward(
    torch::Tensor token_data,
    const torch::Tensor& q_norm_weight,
    const torch::Tensor& k_norm_weight,
    int64_t q_head_num,
    int64_t kv_head_num,
    int64_t qk_head_dim,
    int64_t v_head_dim,
    double eps) {
    TORCH_CHECK(token_data.is_xpu(), "token_data must be an XPU tensor");
    TORCH_CHECK(token_data.scalar_type() == at::ScalarType::BFloat16,
                "token_data must be bfloat16");
    TORCH_CHECK(token_data.dim() == 2, "token_data must be 2D");
    TORCH_CHECK(token_data.is_contiguous(), "token_data must be contiguous");
    TORCH_CHECK(qk_head_dim == 128, "Only qk_head_dim=128 is supported");
    TORCH_CHECK(q_norm_weight.is_xpu() && k_norm_weight.is_xpu(),
                "weights must be XPU tensors");
    TORCH_CHECK(q_norm_weight.device() == token_data.device() &&
                k_norm_weight.device() == token_data.device(),
                "weights and token_data must be on the same XPU device");
    TORCH_CHECK(q_norm_weight.scalar_type() == at::ScalarType::Float &&
                k_norm_weight.scalar_type() == at::ScalarType::Float,
                "weights must be float32");
    TORCH_CHECK(q_norm_weight.is_contiguous() && k_norm_weight.is_contiguous(),
                "weights must be contiguous");
    TORCH_CHECK(q_norm_weight.numel() == qk_head_dim &&
                k_norm_weight.numel() == qk_head_dim,
                "weight size must equal qk_head_dim");

    int64_t num_tokens = token_data.size(0);
    int64_t total_dim = token_data.size(1);
    int64_t expected_total_dim =
        (q_head_num + kv_head_num) * qk_head_dim + kv_head_num * v_head_dim;
    TORCH_CHECK(total_dim == expected_total_dim, "total_dim mismatch");

    auto stream = c10::xpu::getCurrentXPUStream(token_data.device().index());
    sycl::queue &q = stream.queue();
    uint8_t *d_buf = reinterpret_cast<uint8_t*>(token_data.data_ptr());
    rmsnorm_run(q, d_buf,
                q_norm_weight.const_data_ptr<float>(),
                k_norm_weight.const_data_ptr<float>(),
                static_cast<int>(num_tokens),
                static_cast<int>(q_head_num),
                static_cast<int>(kv_head_num),
                static_cast<int>(qk_head_dim),
                static_cast<int>(total_dim),
                static_cast<float>(eps));
    return token_data;
}

namespace FLASH_NAMESPACE {
torch::Tensor qk_rms_norm_forward(
    torch::Tensor token_data, const torch::Tensor& q_norm_weight,
    const torch::Tensor& k_norm_weight, int64_t q_head_num,
    int64_t kv_head_num, int64_t qk_head_dim, int64_t v_head_dim,
    double eps) {
    return ::qk_rms_norm_forward(token_data, q_norm_weight, k_norm_weight,
                                 q_head_num, kv_head_num, qk_head_dim,
                                 v_head_dim, eps);
}
}  // namespace FLASH_NAMESPACE
