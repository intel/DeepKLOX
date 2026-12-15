/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// iHC (identity Hyper-Connections) post kernel.
//
// Computes:
//   out[tok, i, h] = H_post[tok, i] * x[tok, h] + residual[tok, i, h]
//
// Unlike mhc_post there is NO comb-matrix residual mixing: each of the HC
// channels is an independent per-channel FMA.

#include <ATen/ATen.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>

#include "../mhc/mhc_common.h"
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

template <int GrfSize>
class IhcPostOptKernel;

}  // namespace

// Use one work group per (token, channel) so each group walks one contiguous
// residual/output row instead of interleaving all HC channels.
template <int GrfSize>
void launch_ihc_post_opt(
    sycl::queue& q,
    const bf16* __restrict x,
    const bf16* __restrict residual,
    const float* __restrict H_post,
    bf16* __restrict out,
    int N,
    int H) {
    static constexpr int VEC = 8;
    static constexpr int SG_SIZE = 16;
    static constexpr int WG_SIZE = 256;

    namespace syclex = sycl::ext::oneapi::experimental;

    const size_t num_wgs = static_cast<size_t>(N) * HC;
    sycl::range<1> global(num_wgs * WG_SIZE);
    sycl::range<1> local(WG_SIZE);

        using vec_bf16_t = aligned_vec<bf16, VEC>;

        struct Kernel {
            const bf16* __restrict x;
            const bf16* __restrict residual;
            const float* __restrict H_post;
            bf16* __restrict out;
            int H;

            auto get(syclex::properties_tag) const {
                return syclex::properties{
                    syclex::sub_group_size<SG_SIZE>,
                    DEEPKLOX_GRF_PROP(GrfSize)};
            }

            void operator()(sycl::nd_item<1> it) const {
                const int wg_id = it.get_group(0);
                const int tid = it.get_local_id(0);
                const int tok = wg_id / HC;
                const int i = wg_id % HC;

                const float h_reg = H_post[tok * HC + i];
                const bf16* __restrict r_row = residual + (size_t)(tok * HC + i) * H;
                bf16* __restrict o_row = out + (size_t)(tok * HC + i) * H;
                const bf16* __restrict x_row = x + (size_t)tok * H;

                for (int k = tid * VEC; k < H; k += WG_SIZE * VEC) {
                    auto xv = *reinterpret_cast<const vec_bf16_t*>(x_row + k);
                    auto rv = *reinterpret_cast<const vec_bf16_t*>(r_row + k);
                    vec_bf16_t ov;
                    #pragma unroll
                    for (int v = 0; v < VEC; ++v)
                        ov.val[v] = static_cast<bf16>(
                            h_reg * float(xv.val[v]) + float(rv.val[v]));
                    *reinterpret_cast<vec_bf16_t*>(o_row + k) = ov;
                }
            }
        };
        deepklox::nd_launch<IhcPostOptKernel<GrfSize>>(
            q, sycl::nd_range<1>(global, local),
            Kernel{x, residual, H_post, out, H});
}

at::Tensor ihc_post(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& H_post) {
    TORCH_CHECK(x.device() == residual.device() &&
                    H_post.device() == residual.device(),
                "all tensors must be on the same XPU device");
    TORCH_CHECK(residual.numel() <= INT32_MAX, "input size must fit int32");
    const at::DeviceGuard device_guard(residual.device());
    TORCH_CHECK(x.is_xpu() && residual.is_xpu() && H_post.is_xpu(),
                "ihc_post: tensors must be on XPU");
    TORCH_CHECK(residual.scalar_type() == at::kBFloat16, "residual must be bfloat16");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16, "x must be bfloat16");
    TORCH_CHECK(H_post.scalar_type() == at::kFloat, "H_post must be float32");

    auto residual_c = residual.contiguous();
    auto x_c = x.contiguous();
    auto hp_c = H_post.squeeze(-1).contiguous();

    TORCH_CHECK(residual_c.dim() == 3, "ihc_post: residual must be [N, HC, H]");
    TORCH_CHECK(x_c.dim() == 2, "ihc_post: x must be [N, H]");
    TORCH_CHECK(hp_c.dim() == 2, "ihc_post: H_post must be [N, HC] or [N, HC, 1]");
    TORCH_CHECK(residual_c.size(0) == x_c.size(0), "ihc_post: batch mismatch");
    TORCH_CHECK(residual_c.size(0) == hp_c.size(0), "ihc_post: H_post batch mismatch");
    TORCH_CHECK(residual_c.size(1) == HC, "ihc_post: residual dim-2 must be HC=4");
    TORCH_CHECK(hp_c.size(1) == HC, "ihc_post: H_post shape mismatch");
    TORCH_CHECK(residual_c.size(2) == x_c.size(1), "ihc_post: hidden size mismatch");

    const int64_t N = residual_c.size(0);
    const int64_t H = residual_c.size(2);
    TORCH_CHECK(H % 8 == 0, "ihc_post: hidden_size must be a multiple of 8 for vectorized loads/stores");
    auto out = at::empty_like(residual_c);
    if (N == 0)
        return out;

    auto& q = deepklox::mhc::getQueue();

#define RUN_IHC_POST(GRF_SIZE)                                                          \
    launch_ihc_post_opt<GRF_SIZE>(                                                      \
        q,                                                                              \
        reinterpret_cast<const bf16*>(x_c.data_ptr()),                                 \
        reinterpret_cast<const bf16*>(residual_c.data_ptr()),                          \
        hp_c.data_ptr<float>(),                                                         \
        reinterpret_cast<bf16*>(out.data_ptr()),                                       \
        static_cast<int>(N),                                                            \
        static_cast<int>(H))

    if (is_xe3p_arch()) {
        RUN_IHC_POST(128);
    } else {
        TORCH_CHECK(false, "ihc_post: unsupported GPU architecture for runtime dispatch");
    }

#undef RUN_IHC_POST

    return out;
}


template void launch_ihc_post_opt<256>(
    sycl::queue& q,
    const bf16* __restrict x,
    const bf16* __restrict residual,
    const float* __restrict H_post,
    bf16* __restrict out,
    int N,
    int H);
