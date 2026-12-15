/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// iHC (identity Hyper-Connections) fused post+pre kernel.
//
// Fuses one segment's post with the next segment's pre in a single kernel:
//   y = ihc_post(xa, residual, H_post_in)            [N, HC, H] bf16
//   z, H_post_out = ihc_pre(y, w, hc_scale, hc_base) [N, H] bf16, [N, HC] fp32
//
// The kernel computes y = H_post_in * xa + residual inline (Phase A) and
// immediately projects/reduces it, avoiding the intermediate y HBM
// write+read-back round trip of a two-kernel composition. y is still
// materialized to global for downstream consumers. This is a self-contained
// kernel; it does not depend on the standalone ihc_pre TU.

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
#include "ihc_split.h"

#if defined(__clang__)
  #pragma clang diagnostic ignored "-Wpass-failed"
#endif

using bf16 = sycl::ext::oneapi::bfloat16;

static constexpr int IHC_HC = 4;

namespace {

using deepklox::mhc::aligned_vec;

static inline float ihc_fpp_sigmoid(float x) {
    return 1.f / (1.f + sycl::native::exp(-x));
}

template <int GrfSize, int SgSize, int JChunk>
class IhcFusedPostPre;

}  // namespace

// ===========================================================================
// Fused post+pre kernel. Phase A computes post inline and materializes y;
// Phase B generates the gates; Phase C computes the pre output from y.
//
// Post adds a large streaming footprint, so one token per work group keeps the
// working set small. Channels run outermost to hoist the post gate and row
// offsets out of the vector loop. Xe3P pairs a wider subgroup with GRF256,
// which cuts reduction overhead at an unchanged per-lane register budget.
// ===========================================================================
template <int GrfSize, int SgSize, int JChunk>
void launch_ihc_fused_post_pre_kernel(
    sycl::queue& q,
    const bf16* __restrict xa,           // [N, H]
    const bf16* __restrict residual,     // [N, HC, H]
    const float* __restrict H_post_in,   // [N, HC]
    bf16* __restrict y_out,              // [N, HC, H]  post output (materialized)
    const float* __restrict fn,          // [2*HC, HC*H]
    const float* __restrict hc_scale,
    const float* __restrict hc_base,
    float* __restrict H_post,            // [N, HC]     post gate for next segment
    bf16* __restrict layer_input,        // [N, H]      pre output z
    const bf16* __restrict rms_weight,   // nullptr -> no RMSNorm fold
    int num_tokens,
    int hidden_size,
    float rms_eps,
    float hc_eps,
    float magnitude,
    float post_rms_eps) {
    static constexpr int HC = 4;
    static constexpr int IHC_N = 2 * HC;
    static constexpr int SG_SIZE = SgSize;
    static constexpr int WG_THREADS = 256;
    static constexpr int NUM_SG = WG_THREADS / SG_SIZE;
    static constexpr int BLOCK_M = 1;   // >1 amortizes fn but costs more in lost MLP
    static constexpr int J_CHUNK = JChunk;   // fn rows in registers at once
    static constexpr int VEC_K = 8;     // 16B/lane; 8B/lane costs ~30% on Xe3P
    static constexpr int VEC_H = 8;     // reduction (H-loop) vector width
    static constexpr int RED_STRIDE = IHC_N + 1;   // 8 dot products + 1 sqsum
    const int k_size = HC * hidden_size;
    using vec_bf16_k = aligned_vec<bf16, VEC_K>;
    using vec_f32_k = aligned_vec<float, VEC_K>;
    using vec_bf16_h = aligned_vec<bf16, VEC_H>;

    sycl::range<1> global(
        static_cast<size_t>((num_tokens + BLOCK_M - 1) / BLOCK_M) * WG_THREADS);
    sycl::range<1> local(WG_THREADS);

    namespace syclex = sycl::ext::oneapi::experimental;

        // per-token, per-SG partial dots+sqsum: [BLOCK_M][NUM_SG][RED_STRIDE]
        static constexpr int RED_SLM_SIZE = BLOCK_M * NUM_SG * RED_STRIDE;
        static constexpr int MIXES_SLM_SIZE = BLOCK_M * HC;   // pre gate values
        // [0 .. NUM_SG-1] partial sumsq, [NUM_SG] broadcast rrms (reused per token)
        static constexpr int FOLD_SLM_SIZE = NUM_SG + 1;

        struct Kernel {
            const bf16* __restrict xa;
            const bf16* __restrict residual;
            const float* __restrict H_post_in;
            bf16* __restrict y_out;
            const float* __restrict fn;
            const float* __restrict hc_scale;
            const float* __restrict hc_base;
            float* __restrict H_post;
            bf16* __restrict layer_input;
            const bf16* __restrict rms_weight;
            int num_tokens;
            int hidden_size;
            float rms_eps;
            float hc_eps;
            float magnitude;
            float post_rms_eps;
            int k_size;

            auto get(syclex::properties_tag) const {
                return syclex::properties{
                    syclex::sub_group_size<SG_SIZE>,
                    DEEPKLOX_GRF_PROP(GrfSize),
                    syclex::work_group_scratch_size(
                        (RED_SLM_SIZE + MIXES_SLM_SIZE + FOLD_SLM_SIZE) * sizeof(float))};
            }

            void operator()(sycl::nd_item<1> item) const {
                float* red_slm = deepklox::scratch_ptr<float>();
                float* mixes_slm = red_slm + RED_SLM_SIZE;
                float* fold_slm = mixes_slm + MIXES_SLM_SIZE;
                const int wg_id = item.get_group(0);
                const int tid = item.get_local_id(0);
                auto sg = item.get_sub_group();
                const int sg_id = sg.get_group_id()[0];
                const int sg_lane = sg.get_local_id()[0];
                const int token_base = wg_id * BLOCK_M;
                const int num_valid = sycl::min(BLOCK_M, num_tokens - token_base);

                // -------- Phase A: inline post, projection, and sqsum --------
                float acc_dot[BLOCK_M][IHC_N];
                float acc_sqsum[BLOCK_M];
                #pragma unroll
                for (int t = 0; t < BLOCK_M; ++t) {
                    acc_sqsum[t] = 0.f;
                    #pragma unroll
                    for (int j = 0; j < IHC_N; ++j)
                        acc_dot[t][j] = 0.f;
                }

                // A residual prefetch costs 5% here: the y_out store already
                // saturates the memory pipeline.
                for (int m = 0; m < HC; ++m) {
                    const int m_off = m * hidden_size;
                    float hp[BLOCK_M];
                    #pragma unroll
                    for (int t = 0; t < BLOCK_M; ++t)
                        hp[t] = (t < num_valid) ? H_post_in[(token_base + t) * HC + m] : 0.f;

                    for (int hoff = tid * VEC_K; hoff < hidden_size;
                         hoff += WG_THREADS * VEC_K) {
                        const int k = m_off + hoff;

                        // Issue the fn loads before y so their latency hides
                        // behind the post math. Deferring them to shorten the
                        // tile live range is not faster and miscompiles into a
                        // CCS page fault.
                        vec_f32_k fn_tile[J_CHUNK];
                        #pragma unroll
                        for (int jj = 0; jj < J_CHUNK; ++jj)
                            fn_tile[jj] = *reinterpret_cast<const vec_f32_k*>(
                                fn + jj * k_size + k);

                        float x_vec[BLOCK_M][VEC_K];
                        #pragma unroll
                        for (int t = 0; t < BLOCK_M; ++t) {
                            if (t >= num_valid)
                                break;
                            const int tok = token_base + t;

                            // inline ihc_post: y = H_post_in[m]*xa + residual, to bf16.
                            auto xav = *reinterpret_cast<const vec_bf16_k*>(
                                xa + tok * hidden_size + hoff);
                            auto resv = *reinterpret_cast<const vec_bf16_k*>(
                                residual + tok * k_size + k);
                            vec_bf16_k yv;
                            #pragma unroll
                            for (int v = 0; v < VEC_K; ++v) {
                                bf16 yb = static_cast<bf16>(
                                    hp[t] * float(xav.val[v]) + float(resv.val[v]));
                                yv.val[v] = yb;
                                x_vec[t][v] = float(yb);
                            }
                            *reinterpret_cast<vec_bf16_k*>(y_out + tok * k_size + k) = yv;

                            #pragma unroll
                            for (int v = 0; v < VEC_K; ++v)
                                acc_sqsum[t] += x_vec[t][v] * x_vec[t][v];
                        }

                        #pragma unroll
                        for (int j0 = 0; j0 < IHC_N; j0 += J_CHUNK) {
                            if (j0 > 0) {
                                #pragma unroll
                                for (int jj = 0; jj < J_CHUNK; ++jj)
                                    fn_tile[jj] = *reinterpret_cast<const vec_f32_k*>(
                                        fn + (j0 + jj) * k_size + k);
                            }
                            #pragma unroll
                            for (int t = 0; t < BLOCK_M; ++t) {
                                if (t >= num_valid)
                                    break;
                                #pragma unroll
                                for (int jj = 0; jj < J_CHUNK; ++jj) {
                                    float acc = 0.f;
                                    #pragma unroll
                                    for (int v = 0; v < VEC_K; ++v)
                                        acc += x_vec[t][v] * fn_tile[jj].val[v];
                                    acc_dot[t][j0 + jj] += acc;
                                }
                            }
                        }
                    }
                }

                #pragma unroll
                for (int t = 0; t < BLOCK_M; ++t) {
                    if (t >= num_valid)
                        break;
                    const int base = t * NUM_SG * RED_STRIDE;
                    #pragma unroll
                    for (int j = 0; j < IHC_N; ++j) {
                        float s = sycl::reduce_over_group(sg, acc_dot[t][j], sycl::plus<float>());
                        if (sg_lane == 0)
                            red_slm[base + sg_id * RED_STRIDE + j] = s;
                    }
                    float s = sycl::reduce_over_group(sg, acc_sqsum[t], sycl::plus<float>());
                    if (sg_lane == 0)
                        red_slm[base + sg_id * RED_STRIDE + IHC_N] = s;
                }
                sycl::group_barrier(item.get_group());

                // -------- Phase B: cross-SG reduce + RMS + gating (SG0, per token) --------
                // Dropping the second barrier by having every subgroup redo this
                // is performance neutral: the barrier wait is already hidden by
                // the other resident work groups.
                if (sg_id == 0) {
                    for (int t = 0; t < num_valid; ++t) {
                        const int base = t * NUM_SG * RED_STRIDE;
                        float col = 0.f;
                        if (sg_lane < RED_STRIDE) {
                            #pragma unroll
                            for (int g = 0; g < NUM_SG; ++g)
                                col += red_slm[base + g * RED_STRIDE + sg_lane];
                        }
                        float sqsum = sycl::group_broadcast(sg, col, IHC_N);
                        float inv_rms = sycl::native::rsqrt(sqsum / k_size + rms_eps);
                        if (sg_lane < HC) {
                            float pre_logits = col * inv_rms * hc_scale[0] + hc_base[sg_lane];
                            mixes_slm[t * HC + sg_lane] = ihc_fpp_sigmoid(pre_logits) + hc_eps;
                        } else if (sg_lane < IHC_N) {
                            float post_logits = col * inv_rms * hc_scale[1] + hc_base[sg_lane];
                            H_post[(token_base + t) * HC + (sg_lane - HC)] =
                                magnitude * ihc_fpp_sigmoid(post_logits) + hc_eps;
                        }
                    }
                }
                sycl::group_barrier(item.get_group());

                // -------- Phase C: per-token weighted reduction over H (+ optional fold) --------
                //          reads back the bf16 y written to y_out in Phase A.
                for (int t = 0; t < num_valid; ++t) {
                    const int tok = token_base + t;
                    float pre_mix[HC];
                    #pragma unroll
                    for (int m = 0; m < HC; ++m)
                        pre_mix[m] = mixes_slm[t * HC + m];

                    float local_sumsq = 0.f;
                    for (int k = tid * VEC_H; k < hidden_size; k += WG_THREADS * VEC_H) {
                        float acc[VEC_H];
                        #pragma unroll
                        for (int v = 0; v < VEC_H; ++v)
                            acc[v] = 0.f;

                        #pragma unroll
                        for (int m = 0; m < HC; ++m) {
                            auto rv = *reinterpret_cast<const vec_bf16_h*>(
                                y_out + (tok * HC + m) * hidden_size + k);
                            #pragma unroll
                            for (int v = 0; v < VEC_H; ++v)
                                acc[v] += pre_mix[m] * float(rv.val[v]);
                        }

                        vec_bf16_h ov;
                        #pragma unroll
                        for (int v = 0; v < VEC_H; ++v)
                            ov.val[v] = static_cast<bf16>(acc[v]);
                        *reinterpret_cast<vec_bf16_h*>(layer_input + tok * hidden_size + k) = ov;

                        // Uniform, so this is one scalar branch per K-iteration, not divergence.
                        if (rms_weight != nullptr) {
                            #pragma unroll
                            for (int v = 0; v < VEC_H; ++v) {
                                float bf = float(ov.val[v]);
                                local_sumsq += bf * bf;
                            }
                        }
                    }

                    if (rms_weight == nullptr)
                        continue;

                    // -------- folded RMSNorm on the bf16 output --------
                    float sg_sumsq = sycl::reduce_over_group(sg, local_sumsq, sycl::plus<float>());
                    if (sg_lane == 0)
                        fold_slm[sg_id] = sg_sumsq;
                    sycl::group_barrier(item.get_group());

                    if (tid == 0) {
                        float total = 0.f;
                        #pragma unroll
                        for (int s = 0; s < NUM_SG; ++s)
                            total += fold_slm[s];
                        fold_slm[NUM_SG] = sycl::native::rsqrt(
                            total / static_cast<float>(hidden_size) + post_rms_eps);
                    }
                    sycl::group_barrier(item.get_group());

                    float rrms = fold_slm[NUM_SG];
                    for (int k = tid * VEC_H; k < hidden_size; k += WG_THREADS * VEC_H) {
                        auto yv = *reinterpret_cast<const vec_bf16_h*>(layer_input + tok * hidden_size + k);
                        auto wv = *reinterpret_cast<const vec_bf16_h*>(rms_weight + k);
                        vec_bf16_h ov;
                        #pragma unroll
                        for (int v = 0; v < VEC_H; ++v)
                            ov.val[v] = static_cast<bf16>(float(yv.val[v]) * rrms * float(wv.val[v]));
                        *reinterpret_cast<vec_bf16_h*>(layer_input + tok * hidden_size + k) = ov;
                    }
                    // barrier so fold_slm can be safely reused by the next token
                    sycl::group_barrier(item.get_group());
                }
            }
        };
        deepklox::nd_launch<IhcFusedPostPre<GrfSize, SgSize, JChunk>>(
            q, sycl::nd_range<1>(global, local),
            Kernel{xa, residual, H_post_in, y_out, fn, hc_scale, hc_base,
                   H_post, layer_input, rms_weight, num_tokens, hidden_size,
                   rms_eps, hc_eps, magnitude, post_rms_eps, k_size});
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> ihc_fused_post_pre(
    const at::Tensor& xa,
    const at::Tensor& residual,
    const at::Tensor& H_post_in,
    const at::Tensor& w,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    double rms_eps,
    double hc_eps,
    double magnitude,
    const c10::optional<at::Tensor>& rms_weight,
    double post_rms_eps) {
    TORCH_CHECK(xa.is_xpu() && residual.is_xpu() && H_post_in.is_xpu()
                    && w.is_xpu() && hc_scale.is_xpu() && hc_base.is_xpu(),
                "ihc_fused_post_pre: tensors must be on XPU");
    TORCH_CHECK(residual.scalar_type() == at::kBFloat16, "residual must be bfloat16");
    TORCH_CHECK(xa.scalar_type() == at::kBFloat16, "xa must be bfloat16");
    TORCH_CHECK(H_post_in.scalar_type() == at::kFloat, "H_post_in must be float32");
    TORCH_CHECK(w.scalar_type() == at::kFloat, "w must be float32");
    TORCH_CHECK(hc_scale.scalar_type() == at::kFloat, "hc_scale must be float32");
    TORCH_CHECK(hc_base.scalar_type() == at::kFloat, "hc_base must be float32");

    constexpr int64_t HC = IHC_HC;
    constexpr int64_t IHC_N = 2 * HC;

    auto residual_c = residual.contiguous();
    auto xa_c = xa.contiguous();
    auto hp_c = H_post_in.squeeze(-1).contiguous();
    auto w_c = w.contiguous();

    TORCH_CHECK(residual_c.dim() == 3, "ihc_fused_post_pre: residual must be [N, HC, H]");
    TORCH_CHECK(xa_c.dim() == 2, "ihc_fused_post_pre: xa must be [N, H]");
    TORCH_CHECK(hp_c.dim() == 2, "ihc_fused_post_pre: H_post_in must be [N, HC] or [N, HC, 1]");
    TORCH_CHECK(residual_c.size(0) == xa_c.size(0), "ihc_fused_post_pre: batch mismatch");
    TORCH_CHECK(residual_c.size(0) == hp_c.size(0), "ihc_fused_post_pre: H_post_in batch mismatch");
    TORCH_CHECK(residual_c.size(1) == HC, "ihc_fused_post_pre: residual dim-2 must be HC=4");
    TORCH_CHECK(hp_c.size(1) == HC, "ihc_fused_post_pre: H_post_in shape mismatch");

    const int64_t N = residual_c.size(0);
    const int64_t H = residual_c.size(2);
    TORCH_CHECK(residual_c.size(2) == xa_c.size(1), "ihc_fused_post_pre: hidden size mismatch");
    TORCH_CHECK(H % 8 == 0, "ihc_fused_post_pre: hidden_size must be a multiple of 8 for vectorized loads/stores");
    TORCH_CHECK(w_c.size(0) == IHC_N && w_c.size(1) == HC * H, "ihc_fused_post_pre: w shape mismatch");
    deepklox::mhc::check_hc_inputs(
        residual, {&xa, &H_post_in, &w, &hc_scale, &hc_base}, hc_scale, hc_base);
    const at::DeviceGuard device_guard(residual.device());
    TORCH_CHECK(!rms_weight.has_value() || !rms_weight->defined() ||
                    rms_weight->device() == residual.device(),
                "rms_weight must be on the same XPU device as input");
    TORCH_CHECK(hc_scale.numel() == 2, "ihc_fused_post_pre: hc_scale must have 2 elements");
    TORCH_CHECK(hc_base.numel() == IHC_N, "ihc_fused_post_pre: hc_base must have 2*HC elements");

    const bf16* rms_weight_ptr = nullptr;
    if (rms_weight.has_value() && rms_weight->defined()) {
        TORCH_CHECK(rms_weight->is_xpu(), "ihc_fused_post_pre: rms_weight must be on XPU");
        TORCH_CHECK(rms_weight->scalar_type() == at::kBFloat16, "ihc_fused_post_pre: rms_weight must be bfloat16");
        TORCH_CHECK(rms_weight->numel() == H, "ihc_fused_post_pre: rms_weight must have H elements");
    }

    auto opts_f32 = residual_c.options().dtype(at::kFloat);
    auto opts_bf16 = residual_c.options().dtype(at::kBFloat16);

    auto y = at::empty_like(residual_c);          // ihc_post output [N, HC, H]
    auto H_post_out = at::empty({N, HC}, opts_f32);
    auto z = at::empty({N, H}, opts_bf16);         // ihc_pre output [N, H]

    if (N == 0)
        return {y, z, H_post_out};

    at::Tensor rms_weight_c;
    if (rms_weight.has_value() && rms_weight->defined()) {
        rms_weight_c = rms_weight->contiguous();
        rms_weight_ptr = reinterpret_cast<const bf16*>(rms_weight_c.data_ptr());
    }

    auto& queue = deepklox::mhc::getQueue();
    const int M = static_cast<int>(N);

    // A wider fn tile raises ILP but keeps more registers live, leaving fewer
    // for loads in flight.
    const int j_chunk = M <= 2048 ? 8 : 4;

#define RUN_IHC_FUSED_POST_PRE(GRF_SIZE, SG_SIZE, J_CHUNK) \
    launch_ihc_fused_post_pre_kernel<GRF_SIZE, SG_SIZE, J_CHUNK>( \
        queue, \
        reinterpret_cast<const bf16*>(xa_c.data_ptr()), \
        reinterpret_cast<const bf16*>(residual_c.data_ptr()), \
        hp_c.data_ptr<float>(), \
        reinterpret_cast<bf16*>(y.data_ptr()), \
        w_c.data_ptr<float>(), \
        hc_scale.data_ptr<float>(), \
        hc_base.data_ptr<float>(), \
        H_post_out.data_ptr<float>(), \
        reinterpret_cast<bf16*>(z.data_ptr()), \
        rms_weight_ptr, \
        M, \
        static_cast<int>(H), \
        static_cast<float>(rms_eps), \
        static_cast<float>(hc_eps), \
        static_cast<float>(magnitude), \
        static_cast<float>(post_rms_eps))

#define RUN_IHC_FUSED_POST_PRE_J(GRF_SIZE, SG_SIZE) \
    do { \
        if (j_chunk == 8) { \
            RUN_IHC_FUSED_POST_PRE(GRF_SIZE, SG_SIZE, 8); \
        } else { \
            RUN_IHC_FUSED_POST_PRE(GRF_SIZE, SG_SIZE, 4); \
        } \
    } while (0)

    const int split =
        deepklox::ihc::split_factor(M, static_cast<int>(H), deepklox::ihc::kMaxWgsPre);
    if (split > 1) {
        auto partial = at::empty({N, split, IHC_N + 1}, opts_f32);
        auto run_split = [&](auto grf) {
            constexpr int G = decltype(grf)::value;
            deepklox::ihc::launch_splitk<G, IHC_N, true>(
                queue, reinterpret_cast<const bf16*>(residual_c.data_ptr()),
                reinterpret_cast<const bf16*>(xa_c.data_ptr()),
                hp_c.data_ptr<float>(), reinterpret_cast<bf16*>(y.data_ptr()),
                w_c.data_ptr<float>(), hc_scale.data_ptr<float>(),
                hc_base.data_ptr<float>(), H_post_out.data_ptr<float>(),
                reinterpret_cast<bf16*>(z.data_ptr()), partial.data_ptr<float>(),
                M, static_cast<int>(H), split, static_cast<float>(rms_eps),
                static_cast<float>(hc_eps), static_cast<float>(magnitude),
                rms_weight_ptr, static_cast<float>(post_rms_eps));
        };
        if (is_xe3p_arch()) {
            run_split(std::integral_constant<int, 256>{});
        } else {
            TORCH_CHECK(false, "ihc_fused_post_pre: unsupported GPU architecture for split-K dispatch");
        }
        return {y, z, H_post_out};
    }

    if (is_xe3p_arch()) {
        RUN_IHC_FUSED_POST_PRE_J(256, 32);
    } else {
        TORCH_CHECK(false, "ihc_fused_post_pre: unsupported GPU architecture for runtime dispatch");
    }

#undef RUN_IHC_FUSED_POST_PRE_J
#undef RUN_IHC_FUSED_POST_PRE

    return {y, z, H_post_out};
}
