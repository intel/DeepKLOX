/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// iHC (identity Hyper-Connections) head kernel.
//
// Computes, per token:
//   x_flat = x.reshape(HC * H)                       (fp32)
//   r      = rsqrt(mean(x_flat^2) + rms_eps)
//   mixes  = (w @ x_flat) * r                         (w: [HC, HC*H])
//   H_pre  = sigmoid(hc_scale[0] * mixes + hc_base) + hc_eps
//   y      = sum_i H_pre[i] * x[i, :]                 (bf16)
//
// This is structurally identical to the MHC hc_head_fused kernel (no comb /
// post gate); it merges the HC residual channels before the final output norm.

#include <ATen/ATen.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/oneapi/experimental/prefetch.hpp>

#include "../mhc/mhc_common.h"
#include "../register_policy.h"
#include "../sycl_launch.h"
#include "../utils.h"
#include "ihc_split.h"

#if defined(__clang__)
  #pragma clang diagnostic ignored "-Wpass-failed"
#endif

namespace {

using bf16 = sycl::ext::oneapi::bfloat16;
static constexpr int HC = 4;

using deepklox::mhc::aligned_vec;

static inline float sigmoid(float x) {
    return 1.f / (1.f + sycl::native::exp(-x));
}

template <int GrfSize>
class IhcHeadOptKernel;

template <int GrfSize>
void launch_ihc_head_opt(
    sycl::queue& q,
    const bf16* x,
    const float* fn,
    const float* hc_scale,
    const float* hc_base,
    bf16* out,
    int N,
    int H,
    float rms_eps,
    float hc_eps) {
    // Swept 1/2/4/8 on Xe3P: monotonically worse as it grows, and 1 beats 2 by
    // ~21%. ihc_pre prefers 2, so the two kernels do not share this value.
    static constexpr int BLOCK_M = 1;
    static constexpr int VEC_DOT = 8;   // 16B/lane; 8B/lane costs ~30% on Xe3P
    static constexpr int VEC_OUT = 8;
    static constexpr int SG_SIZE = 16;
    static constexpr int WG_SIZE = 256;
    static constexpr int NUM_SG = WG_SIZE / SG_SIZE;
    static constexpr int NUM_RED = HC + 1;
    static constexpr int PF_DIST = 2;   // K-loop is only 4-6 chunks; 3 is too far
    const int hc_h = HC * H;

    namespace syclex = sycl::ext::oneapi::experimental;

    const size_t num_wgs = static_cast<size_t>((N + BLOCK_M - 1) / BLOCK_M);
    sycl::range<1> global(num_wgs * WG_SIZE);
    sycl::range<1> local(WG_SIZE);

        using vec_bf16_dot_t = aligned_vec<bf16, VEC_DOT>;
        using vec_f32_dot_t = aligned_vec<float, VEC_DOT>;
        using vec_bf16_out_t = aligned_vec<bf16, VEC_OUT>;

        static constexpr int RED_SCRATCH_SIZE = NUM_RED * NUM_SG * BLOCK_M;
        static constexpr int PRE_S_SIZE = HC * BLOCK_M;

        struct Kernel {
            const bf16* x;
            const float* fn;
            const float* hc_scale;
            const float* hc_base;
            bf16* out;
            int N;
            int H;
            int hc_h;
            float rms_eps;
            float hc_eps;

            auto get(syclex::properties_tag) const {
                return syclex::properties{
                    syclex::sub_group_size<SG_SIZE>,
                    DEEPKLOX_GRF_PROP(GrfSize),
                    syclex::work_group_scratch_size(
                        (RED_SCRATCH_SIZE + PRE_S_SIZE) * sizeof(float))};
            }

            void operator()(sycl::nd_item<1> it) const {
                float* red_scratch = deepklox::scratch_ptr<float>();
                float* pre_s = red_scratch + RED_SCRATCH_SIZE;
                const int wg_id = it.get_group(0);
                const int tid = it.get_local_id(0);
                auto sg = it.get_sub_group();
                const int sg_id = sg.get_group_id()[0];
                const int sg_lane = sg.get_local_id()[0];
                const int tok_base = wg_id * BLOCK_M;

                float local_mix[BLOCK_M][HC];
                float local_sq[BLOCK_M];
                #pragma unroll
                for (int t = 0; t < BLOCK_M; ++t) {
                    local_sq[t] = 0.f;
                    #pragma unroll
                    for (int j = 0; j < HC; ++j)
                        local_mix[t][j] = 0.f;
                }

                for (int k = tid * VEC_DOT; k < hc_h; k += WG_SIZE * VEC_DOT) {
                    // Only `x` is worth prefetching; `fn` stays cache-resident.
                    {
                        constexpr auto pf = syclex::properties{syclex::prefetch_hint_L1};
                        const int kp = k + PF_DIST * WG_SIZE * VEC_DOT;
                        if (kp < hc_h) {
                            #pragma unroll
                            for (int t = 0; t < BLOCK_M; ++t) {
                                if (tok_base + t >= N)
                                    break;
                                syclex::prefetch(x + (tok_base + t) * hc_h + kp, VEC_DOT, pf);
                            }
                        }
                    }

                    vec_f32_dot_t fn_tile[HC];
                    #pragma unroll
                    for (int j = 0; j < HC; ++j)
                        fn_tile[j] = *reinterpret_cast<const vec_f32_dot_t*>(fn + j * hc_h + k);

                    #pragma unroll
                    for (int t = 0; t < BLOCK_M; ++t) {
                        int tok = tok_base + t;
                        if (tok >= N)
                            break;
                        auto xv = *reinterpret_cast<const vec_bf16_dot_t*>(x + tok * hc_h + k);
                        float xf[VEC_DOT];
                        #pragma unroll
                        for (int v = 0; v < VEC_DOT; ++v)
                            xf[v] = float(xv.val[v]);
                        #pragma unroll
                        for (int v = 0; v < VEC_DOT; ++v)
                            local_sq[t] += xf[v] * xf[v];
                        #pragma unroll
                        for (int j = 0; j < HC; ++j) {
                            float acc = 0.f;
                            #pragma unroll
                            for (int v = 0; v < VEC_DOT; ++v)
                                acc += xf[v] * fn_tile[j].val[v];
                            local_mix[t][j] += acc;
                        }
                    }
                }

                #pragma unroll
                for (int t = 0; t < BLOCK_M; ++t) {
                    int tok = tok_base + t;
                    if (tok >= N)
                        break;
                    float* tok_scratch = &red_scratch[t * NUM_RED * NUM_SG];
                    float sg_sq = sycl::reduce_over_group(sg, local_sq[t], sycl::plus<float>());
                    if (sg_lane == 0)
                        tok_scratch[sg_id * NUM_RED] = sg_sq;
                    #pragma unroll
                    for (int j = 0; j < HC; ++j) {
                        float sg_mix = sycl::reduce_over_group(sg, local_mix[t][j], sycl::plus<float>());
                        if (sg_lane == 0)
                            tok_scratch[sg_id * NUM_RED + j + 1] = sg_mix;
                    }
                    sycl::group_barrier(it.get_group());

                    if (sg_id == 0 && sg_lane < NUM_RED) {
                        float s = 0.f;
                        #pragma unroll
                        for (int si = 0; si < NUM_SG; ++si)
                            s += tok_scratch[si * NUM_RED + sg_lane];
                        tok_scratch[sg_lane] = s;
                    }
                    sycl::group_barrier(it.get_group());

                    float rrms = sycl::native::rsqrt(tok_scratch[0] / static_cast<float>(hc_h) + rms_eps);
                    if (tid < HC) {
                        float mix_val = tok_scratch[tid + 1] * rrms;
                        pre_s[t * HC + tid] = sigmoid(sycl::fma(mix_val, hc_scale[0], hc_base[tid])) + hc_eps;
                    }
                }
                sycl::group_barrier(it.get_group());

                #pragma unroll
                for (int t = 0; t < BLOCK_M; ++t) {
                    int tok = tok_base + t;
                    if (tok >= N)
                        break;

                    float pre_reg[HC];
                    #pragma unroll
                    for (int m = 0; m < HC; ++m)
                        pre_reg[m] = pre_s[t * HC + m];

                    for (int k = tid * VEC_OUT; k < H; k += WG_SIZE * VEC_OUT) {
                        float acc[VEC_OUT];
                        #pragma unroll
                        for (int v = 0; v < VEC_OUT; ++v)
                            acc[v] = 0.f;
                        #pragma unroll
                        for (int m = 0; m < HC; ++m) {
                            auto rv = *reinterpret_cast<const vec_bf16_out_t*>(x + (tok * HC + m) * H + k);
                            #pragma unroll
                            for (int v = 0; v < VEC_OUT; ++v)
                                acc[v] += pre_reg[m] * float(rv.val[v]);
                        }
                        vec_bf16_out_t ov;
                        #pragma unroll
                        for (int v = 0; v < VEC_OUT; ++v)
                            ov.val[v] = static_cast<bf16>(acc[v]);
                        *reinterpret_cast<vec_bf16_out_t*>(out + tok * H + k) = ov;
                    }
                }
            }
        };
        deepklox::nd_launch<IhcHeadOptKernel<GrfSize>>(
            q, sycl::nd_range<1>(global, local),
            Kernel{x, fn, hc_scale, hc_base, out, N, H, hc_h, rms_eps, hc_eps});
}

}  // namespace

at::Tensor ihc_head(
    const at::Tensor& x,
    const at::Tensor& w,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    double rms_eps,
    double hc_eps) {
    deepklox::mhc::check_hc_inputs(x, {&w, &hc_scale, &hc_base}, hc_scale,
                                 hc_base);
    const at::DeviceGuard device_guard(x.device());
    TORCH_CHECK(x.is_xpu() && w.is_xpu() && hc_scale.is_xpu() && hc_base.is_xpu(),
                "ihc_head: tensors must be on XPU");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16, "x must be bfloat16");
    TORCH_CHECK(w.scalar_type() == at::kFloat, "w must be float32");
    TORCH_CHECK(hc_scale.scalar_type() == at::kFloat, "hc_scale must be float32");
    TORCH_CHECK(hc_base.scalar_type() == at::kFloat, "hc_base must be float32");

    TORCH_CHECK(x.dim() == 3, "ihc_head: x must be [N, HC, H]");
    TORCH_CHECK(x.size(1) == HC, "ihc_head: x dim1 must be HC=4");

    const int64_t N = x.size(0);
    const int64_t H = x.size(2);
    TORCH_CHECK(H % 8 == 0, "ihc_head: hidden_size must be a multiple of 8 for vectorized loads/stores");
    TORCH_CHECK(w.size(0) == HC && w.size(1) == HC * H, "ihc_head: w shape mismatch");
    TORCH_CHECK(hc_scale.numel() == 1, "ihc_head: hc_scale must have 1 element");
    TORCH_CHECK(hc_base.numel() == HC, "ihc_head: hc_base size mismatch");

    auto x_c = x.contiguous();
    auto w_c = w.contiguous();
    auto out = at::empty({N, H}, x_c.options());
    if (N == 0)
        return out;

    auto& q = deepklox::mhc::getQueue();

    const int split = deepklox::ihc::split_factor(
        static_cast<int>(N), static_cast<int>(H), deepklox::ihc::kMaxWgsHead);
    if (split > 1) {
        TORCH_CHECK(is_xe3p_arch(), "ihc_head: unsupported GPU architecture for split-K dispatch");
        auto partial = at::empty({N, split, HC + 1}, x_c.options().dtype(at::kFloat));
        deepklox::ihc::launch_splitk<128, HC, false>(
            q, reinterpret_cast<const bf16*>(x_c.data_ptr()),
            /*xa=*/nullptr, /*H_post_in=*/nullptr, /*y_out=*/nullptr,
            w_c.data_ptr<float>(), hc_scale.data_ptr<float>(),
            hc_base.data_ptr<float>(), /*H_post_out=*/nullptr,
            reinterpret_cast<bf16*>(out.data_ptr()), partial.data_ptr<float>(),
            static_cast<int>(N), static_cast<int>(H), split,
            static_cast<float>(rms_eps), static_cast<float>(hc_eps),
            /*magnitude=*/0.f);
        return out;
    }

#define RUN_IHC_HEAD(GRF_SIZE)                                                         \
    launch_ihc_head_opt<GRF_SIZE>(                                                     \
        q,                                                                             \
        reinterpret_cast<const bf16*>(x_c.data_ptr()),                                \
        w_c.data_ptr<float>(),                                                         \
        hc_scale.data_ptr<float>(),                                                    \
        hc_base.data_ptr<float>(),                                                     \
        reinterpret_cast<bf16*>(out.data_ptr()),                                       \
        static_cast<int>(N),                                                           \
        static_cast<int>(H),                                                           \
        static_cast<float>(rms_eps),                                                   \
        static_cast<float>(hc_eps))

    if (is_xe3p_arch()) {
        RUN_IHC_HEAD(128);
    } else {
        TORCH_CHECK(false, "ihc_head: unsupported GPU architecture for runtime dispatch");
    }

#undef RUN_IHC_HEAD

    return out;
}
