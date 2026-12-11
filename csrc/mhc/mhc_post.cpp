/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// DeepSeek V4 MHC post-processing kernel — optimized implementation.
//
// Computes:
//   out[tok, o, h] = sum_i(comb_res_mix[tok, i, o] * residual[tok, i, h])
//                  + post_layer_mix[tok, o] * x[tok, h]

#include <ATen/ATen.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>

#include "mhc_common.h"
#include "../register_policy.h"
#include "../sycl_launch.h"
#include "../utils.h"

#if defined(__clang__)
  #pragma clang diagnostic ignored "-Wpass-failed"
#endif

namespace {

using bf16 = sycl::ext::oneapi::bfloat16;
static constexpr int HC = 4;

using deepklox::mhc::aligned_vec;

template <int GrfSize, int WgSize, bool StreamIn>
class MhcPostOptKernel;

typedef uint32_t lsc_u4 __attribute__((ext_vector_type(4)));

// StreamIn loads with L1 cached / L2 (LLC) uncached, so the read-once post
// inputs do not evict the freshly written residual stream that the following
// GEMM and Stage2 re-read. SYCL annotated_ptr read hints are dropped by the
// compiler here, hence inline vISA (SIMD16 to match the kernel sub-group).
template <bool StreamIn, typename T>
static inline T post_load(const T* p) {
#ifdef __SYCL_DEVICE_ONLY__
    if constexpr (StreamIn) {
        static_assert(sizeof(T) == sizeof(lsc_u4));
        lsc_u4 v;
        asm(
            "lsc_load.ugm.ca.uc (M1, 16) %0:d32x4 flat[%1]:a64"
            : "=rw"(v)
            : "rw"(reinterpret_cast<uintptr_t>(p)));
        return sycl::bit_cast<T>(v);
    }
#endif
    return *p;
}

}  // namespace


template <int GrfSize, int WgSize, bool StreamIn>
void launch_mhc_post_opt_impl(
    sycl::queue& q,
    const float* __restrict comb_res_mix,
    const bf16* __restrict residual,
    const float* __restrict post_layer_mix,
    const bf16* __restrict x,
    bf16* __restrict out,
    int N,
    int H) {
    static constexpr int BLOCK_M = 1;
    static constexpr int VEC = 8;
    static constexpr int SG_SIZE = 16;
    static constexpr int WG_SIZE = WgSize;
    static constexpr int THREADS_PER_TOK = WG_SIZE / BLOCK_M;

    namespace syclex = sycl::ext::oneapi::experimental;

    const size_t num_wgs = static_cast<size_t>((N + BLOCK_M - 1) / BLOCK_M);
    sycl::range<1> global(num_wgs * WG_SIZE);
    sycl::range<1> local(WG_SIZE);

        using vec_bf16_t = aligned_vec<bf16, VEC>;

        struct Kernel {
            const float* __restrict comb_res_mix;
            const bf16* __restrict residual;
            const float* __restrict post_layer_mix;
            const bf16* __restrict x;
            bf16* __restrict out;
            int N;
            int H;

            auto get(syclex::properties_tag) const {
                return syclex::properties{
                    syclex::sub_group_size<SG_SIZE>,
                    DEEPKLOX_GRF_PROP(GrfSize)};
            }

            void operator()(sycl::nd_item<1> it) const {
                const int wg_id = it.get_group(0);
                const int tid = it.get_local_id(0);
                const int tok_base = wg_id * BLOCK_M;
                const int t = tid / THREADS_PER_TOK;
                const int local_k = tid % THREADS_PER_TOK;
                const int64_t tok = tok_base + t;
                if (tok >= N)
                    return;

                float a_reg[HC][HC];
                float c_reg[HC];
                #pragma unroll
                for (int i = 0; i < HC; ++i) {
                    #pragma unroll
                    for (int j = 0; j < HC; ++j)
                        a_reg[i][j] = comb_res_mix[tok * HC * HC + i * HC + j];
                    c_reg[i] = post_layer_mix[tok * HC + i];
                }

                for (int k = local_k * VEC; k < H; k += THREADS_PER_TOK * VEC) {
                    auto xv = post_load<StreamIn>(
                        reinterpret_cast<const vec_bf16_t*>(x + tok * H + k));
                    float acc[HC][VEC];
                    #pragma unroll
                    for (int o = 0; o < HC; ++o)
                        #pragma unroll
                        for (int v = 0; v < VEC; ++v)
                            acc[o][v] = c_reg[o] * float(xv.val[v]);

                    #pragma unroll
                    for (int i = 0; i < HC; ++i) {
                        auto rv = post_load<StreamIn>(reinterpret_cast<const vec_bf16_t*>(
                            residual + (tok * HC + i) * H + k));
                        #pragma unroll
                        for (int o = 0; o < HC; ++o) {
                            float a_val = a_reg[i][o];
                            #pragma unroll
                            for (int v = 0; v < VEC; ++v)
                                acc[o][v] += a_val * float(rv.val[v]);
                        }
                    }

                    #pragma unroll
                    for (int o = 0; o < HC; ++o) {
                        vec_bf16_t ov;
                        #pragma unroll
                        for (int v = 0; v < VEC; ++v)
                            ov.val[v] = static_cast<bf16>(acc[o][v]);
                        *reinterpret_cast<vec_bf16_t*>(out + (tok * HC + o) * H + k) = ov;
                    }
                }
            }
        };
        deepklox::nd_launch<MhcPostOptKernel<GrfSize, WgSize, StreamIn>>(
            q, sycl::nd_range<1>(global, local),
            Kernel{comb_res_mix, residual, post_layer_mix, x, out, N, H});
}

// WG512 gives each thread exactly one VEC8 slice per token when H is a
// multiple of 4096, which keeps more loads in flight (~4% faster on GLM-5.3
// fused post+pre, H=4096); other H keep WG256.
template <int GrfSize, bool StreamIn = false>
void launch_mhc_post_opt(
    sycl::queue& q,
    const float* __restrict comb_res_mix,
    const bf16* __restrict residual,
    const float* __restrict post_layer_mix,
    const bf16* __restrict x,
    bf16* __restrict out,
    int N,
    int H) {
    if (H % 4096 == 0)
        return launch_mhc_post_opt_impl<GrfSize, 512, StreamIn>(
            q, comb_res_mix, residual, post_layer_mix, x, out, N, H);
    return launch_mhc_post_opt_impl<GrfSize, 256, StreamIn>(
        q, comb_res_mix, residual, post_layer_mix, x, out, N, H);
}

at::Tensor mhc_post(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& post_layer_mix,
    const at::Tensor& comb_res_mix) {
    TORCH_CHECK(x.device() == residual.device() &&
                    post_layer_mix.device() == residual.device() &&
                    comb_res_mix.device() == residual.device(),
                "all tensors must be on the same XPU device");
    TORCH_CHECK(residual.numel() <= INT32_MAX, "input size must fit int32");
    const at::DeviceGuard device_guard(residual.device());
    TORCH_CHECK(x.is_xpu() && residual.is_xpu() && post_layer_mix.is_xpu() && comb_res_mix.is_xpu(),
                "mhc_post: tensors must be on XPU");
    TORCH_CHECK(residual.scalar_type() == at::kBFloat16, "residual must be bfloat16");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16, "x must be bfloat16");
    TORCH_CHECK(post_layer_mix.scalar_type() == at::kFloat, "post_layer_mix must be float32");
    TORCH_CHECK(comb_res_mix.scalar_type() == at::kFloat, "comb_res_mix must be float32");

    auto residual_c = residual.contiguous();
    auto x_c = x.contiguous();
    auto a_c = comb_res_mix.contiguous();
    auto c_c = post_layer_mix.squeeze(-1).contiguous();

    TORCH_CHECK(residual_c.dim() == 3, "mhc_post: residual must be [N, HC, H]");
    TORCH_CHECK(x_c.dim() == 2, "mhc_post: x must be [N, H]");
    TORCH_CHECK(c_c.dim() == 2, "mhc_post: post_layer_mix must be [N, HC] or [N, HC, 1]");
    TORCH_CHECK(a_c.dim() == 3, "mhc_post: comb_res_mix must be [N, HC, HC]");
    TORCH_CHECK(residual_c.size(0) == x_c.size(0), "mhc_post: batch mismatch");
    TORCH_CHECK(residual_c.size(0) == c_c.size(0), "mhc_post: post_layer_mix batch mismatch");
    TORCH_CHECK(residual_c.size(0) == a_c.size(0), "mhc_post: comb_res_mix batch mismatch");
    TORCH_CHECK(residual_c.size(1) == HC, "mhc_post: residual dim -2 must be HC=4");
    TORCH_CHECK(c_c.size(1) == HC, "mhc_post: post_layer_mix shape mismatch");
    TORCH_CHECK(a_c.size(1) == HC && a_c.size(2) == HC, "mhc_post: comb_res_mix shape mismatch");
    TORCH_CHECK(residual_c.size(2) == x_c.size(1), "mhc_post: hidden size mismatch");

    const int64_t N = residual_c.size(0);
    const int64_t H = residual_c.size(2);
    TORCH_CHECK(H % 8 == 0, "mhc_post: hidden_size must be a multiple of 8 for vectorized loads/stores");
    auto out = at::empty_like(residual_c);
    if (N == 0)
        return out;

    auto& q = deepklox::mhc::getQueue();

#define RUN_MHC_POST(GRF_SIZE)                                                          \
    launch_mhc_post_opt<GRF_SIZE>(                                                      \
        q,                                                                              \
        a_c.data_ptr<float>(),                                                          \
        reinterpret_cast<const bf16*>(residual_c.data_ptr()),                          \
        c_c.data_ptr<float>(),                                                          \
        reinterpret_cast<const bf16*>(x_c.data_ptr()),                                 \
        reinterpret_cast<bf16*>(out.data_ptr()),                                       \
        static_cast<int>(N),                                                            \
        static_cast<int>(H))

    if (is_xe3p_arch()) {
        RUN_MHC_POST(256);
    } else {
        TORCH_CHECK(false, "mhc_post: unsupported GPU architecture for runtime dispatch");
    }

#undef RUN_MHC_POST

    return out;
}


template void launch_mhc_post_opt<256>(
    sycl::queue& q,
    const float* __restrict comb_res_mix,
    const bf16* __restrict residual,
    const float* __restrict post_layer_mix,
    const bf16* __restrict x,
    bf16* __restrict out,
    int N,
    int H);
template void launch_mhc_post_opt<256, true>(
    sycl::queue& q,
    const float* __restrict comb_res_mix,
    const bf16* __restrict residual,
    const float* __restrict post_layer_mix,
    const bf16* __restrict x,
    bf16* __restrict out,
    int N,
    int H);
