/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// iHC (identity Hyper-Connections) pre kernel.
//
// Computes, per token:
//   x_flat = residual.reshape(HC * H)                (fp32)
//   r      = rsqrt(mean(x_flat^2) + rms_eps)
//   mixes  = (w @ x_flat) * r                          (w: [2*HC, HC*H])
//   H_pre  = sigmoid(hc_scale[0] * mixes[:HC]   + hc_base[:HC])   + hc_eps
//   H_post = magnitude * sigmoid(hc_scale[1] * mixes[HC:] + hc_base[HC:]) + hc_eps
//   y      = sum_i H_pre[i] * residual[i, :]           (bf16)
//   if rms_weight given:
//     y    = y * rsqrt(mean(y^2) + post_rms_eps) * rms_weight   (folded RMSNorm)
//
// Unlike mhc_pre there is NO comb matrix and NO Sinkhorn: the projection width
// is 2*HC (=8) instead of 24, and the post gate has magnitude + hc_eps.
//
// This implementation uses a single fused kernel (1 WG per token, vector
// dot-product path for all M): projection + RMS + gating + weighted reduction
// happen in one launch with no intermediate global buffer. A Split-K DPAS path
// mirroring mhc_pre was tried and is slower: it needs BLOCK_M=8, which pushes
// the residual re-read out of LLC (see below), and that traffic alone costs
// more than DPAS can save.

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

using deepklox::mhc::aligned_vec;

static inline float sigmoid(float x) {
    return 1.f / (1.f + sycl::native::exp(-x));
}

template <int GrfSize, int JChunk>
class IhcPre;

template <int GrfSize, int NRows, bool Fused>
class IhcSplitKPartial;

template <int GrfSize, int NRows, int WgThreads>
class IhcSplitKReduce;

}  // namespace

// ===========================================================================
// Single fused kernel: 1 WG per BLOCK_M tokens, WG_THREADS threads.
//   Phase A: K-loop loads each fn tile once and reuses it across BLOCK_M tokens,
//            computing per-token sqsum(x_flat) + projection mixes[2*HC] = w @ x_flat.
//   Phase B: cross-SG reduce + RMS-normalize + sigmoid gating
//            (pre -> SLM, post -> H_post) for each token.
//   Phase C: per token (serial), y = sum_i H_pre[i] * residual[i,:] over the
//            full WG, optional folded RMSNorm.
// Mirrors hpc-ops fuse_ihc_pre_or_head_kernel (kRowsPerBlock); no intermediate
// global buffer. Phase C's residual re-read is free only while every in-flight
// WG's residual tile fits in LLC, which caps BLOCK_M at 2 for H>=4096; 1 is
// also worse (+7% at N=1024, +31% at N=16384) for reasons not established.
// ===========================================================================
template <int GrfSize, int JChunk>
void launch_ihc_pre(
    sycl::queue& q,
    const bf16* residual,
    const float* fn,
    const float* hc_scale,
    const float* hc_base,
    float* H_post,
    bf16* layer_input,
    const bf16* rms_weight,   // nullptr -> no RMSNorm fold
    int num_tokens,
    int hidden_size,
    float rms_eps,
    float hc_eps,
    float magnitude,
    float post_rms_eps) {
    static constexpr int HC = 4;
    static constexpr int IHC_N = 2 * HC;
    static constexpr int SG_SIZE = 16;
    static constexpr int WG_THREADS = 256;
    static constexpr int NUM_SG = WG_THREADS / SG_SIZE;
    static constexpr int BLOCK_M = 2;   // tokens per WG; LLC-capped, see above
    static constexpr int VEC_K = 8;     // 16B/lane; 8B/lane costs ~30% on Xe3P
    static constexpr int VEC_H = 8;     // reduction (H-loop) vector width
    static constexpr int J_CHUNK = JChunk;   // fn rows in registers at once
    static constexpr int PF_DIST = 2;   // K-loop is only 4-6 chunks; 3 is too far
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
            const bf16* residual;
            const float* fn;
            const float* hc_scale;
            const float* hc_base;
            float* H_post;
            bf16* layer_input;
            const bf16* rms_weight;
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
                    // 128-GRF tuning: higher occupancy without spills (~20%).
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

                // -------- Phase A: projection + sqsum over K (fn reused across tokens) --------
                float acc_dot[BLOCK_M][IHC_N];
                float acc_sqsum[BLOCK_M];
                #pragma unroll
                for (int t = 0; t < BLOCK_M; ++t) {
                    acc_sqsum[t] = 0.f;
                    #pragma unroll
                    for (int j = 0; j < IHC_N; ++j)
                        acc_dot[t][j] = 0.f;
                }

                for (int k = tid * VEC_K; k < k_size; k += WG_THREADS * VEC_K) {
                    // Only `residual` is worth prefetching -- `fn` stays cache-resident
                    // and prefetching it as well costs ~15%.
                    {
                        constexpr auto pf = syclex::properties{syclex::prefetch_hint_L1};
                        const int kp = k + PF_DIST * WG_THREADS * VEC_K;
                        if (kp < k_size) {
                            #pragma unroll
                            for (int t = 0; t < BLOCK_M; ++t) {
                                if (t >= num_valid)
                                    break;
                                syclex::prefetch(
                                    residual + (token_base + t) * k_size + kp, VEC_K, pf);
                            }
                        }
                    }

                    #pragma unroll
                    for (int j0 = 0; j0 < IHC_N; j0 += J_CHUNK) {
                        vec_f32_k fn_tile[J_CHUNK];
                        #pragma unroll
                        for (int jj = 0; jj < J_CHUNK; ++jj)
                            fn_tile[jj] = *reinterpret_cast<const vec_f32_k*>(
                                fn + (j0 + jj) * k_size + k);

                        #pragma unroll
                        for (int t = 0; t < BLOCK_M; ++t) {
                            if (t >= num_valid)
                                break;
                            // x is re-read once per fn chunk. It is L1-hot by then,
                            // and the GRF this frees is worth far more than the reload.
                            float x_vec[VEC_K];
                            auto xv = *reinterpret_cast<const vec_bf16_k*>(
                                residual + (token_base + t) * k_size + k);
                            #pragma unroll
                            for (int v = 0; v < VEC_K; ++v) {
                                x_vec[v] = float(xv.val[v]);
                                if (j0 == 0)
                                    acc_sqsum[t] += x_vec[v] * x_vec[v];
                            }
                            #pragma unroll
                            for (int jj = 0; jj < J_CHUNK; ++jj) {
                                float acc = 0.f;
                                #pragma unroll
                                for (int v = 0; v < VEC_K; ++v)
                                    acc += x_vec[v] * fn_tile[jj].val[v];
                                acc_dot[t][j0 + jj] += acc;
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
                            mixes_slm[t * HC + sg_lane] = sigmoid(pre_logits) + hc_eps;
                        } else if (sg_lane < IHC_N) {
                            float post_logits = col * inv_rms * hc_scale[1] + hc_base[sg_lane];
                            H_post[(token_base + t) * HC + (sg_lane - HC)] =
                                magnitude * sigmoid(post_logits) + hc_eps;
                        }
                    }
                }
                sycl::group_barrier(item.get_group());

                // -------- Phase C: per-token weighted reduction over H (+ optional fold) --------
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
                                residual + (tok * HC + m) * hidden_size + k);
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
        deepklox::nd_launch<IhcPre<GrfSize, JChunk>>(
            q, sycl::nd_range<1>(global, local),
            Kernel{residual, fn, hc_scale, hc_base, H_post, layer_input,
                   rms_weight, num_tokens, hidden_size, rms_eps, hc_eps,
                   magnitude, post_rms_eps, k_size});
}

// ===========================================================================
// Split-K decode path; see ihc_split.h. Stage 1 is Phase A over a slice of K,
// stage 2 is Phase B + Phase C over a slice of H.
// ===========================================================================

namespace deepklox {
namespace ihc {

using ::deepklox::mhc::aligned_vec;

template <int GrfSize, int NRows, bool Fused>
void launch_splitk_partial(
    sycl::queue& q,
    const bf16* __restrict src,
    const bf16* __restrict xa,
    const float* __restrict H_post_in,
    bf16* __restrict y_out,
    const float* __restrict fn,
    float* __restrict partial,
    int num_tokens,
    int hidden_size,
    int split) {
    static constexpr int kNumSg = kWgThreads / kSgSize;
    static constexpr int kRedStride = NRows + 1;   // dot products + 1 sqsum
    // Slice h rather than the flattened k, so that one work group holds every
    // kHC row at the same h. kHStep h-values across kHC rows is still kChunk
    // elements per iteration, so the slice count and the work per work group
    // are unchanged.
    static constexpr int kHVec = kWgThreads / kHC;
    static constexpr int kHStep = kHVec * kVecSize;
    const int k_size = kHC * hidden_size;
    const int chunks_per_wg =
        ((hidden_size + kHStep - 1) / kHStep + split - 1) / split;
    using vec_bf16_k = aligned_vec<bf16, kVecSize>;
    using vec_f32_k = aligned_vec<float, kVecSize>;

    sycl::range<1> global(static_cast<size_t>(num_tokens) * split * kWgThreads);
    sycl::range<1> local(kWgThreads);

    namespace syclex = sycl::ext::oneapi::experimental;
    namespace intelex = sycl::ext::intel::experimental;

        static constexpr int RED_SLM_SIZE = kNumSg * kRedStride;

        struct Kernel {
            const bf16* __restrict src;
            const bf16* __restrict xa;
            const float* __restrict H_post_in;
            bf16* __restrict y_out;
            const float* __restrict fn;
            float* __restrict partial;
            int hidden_size;
            int split;
            int k_size;
            int chunks_per_wg;

            auto get(syclex::properties_tag) const {
                return syclex::properties{
                    syclex::sub_group_size<kSgSize>,
                    DEEPKLOX_GRF_PROP(GrfSize),
                    syclex::work_group_scratch_size(RED_SLM_SIZE * sizeof(float))};
            }

            void operator()(sycl::nd_item<1> item) const {
                float* red_slm = deepklox::scratch_ptr<float>();
                const int wg_id = item.get_group(0);
                const int tid = item.get_local_id(0);
                auto sg = item.get_sub_group();
                const int sg_id = sg.get_group_id()[0];
                const int sg_lane = sg.get_local_id()[0];
                const int tok = wg_id / split;
                const int slice = wg_id % split;
                const int m = tid / kHVec;
                const int h_lane = (tid % kHVec) * kVecSize;
                const int h_begin = slice * chunks_per_wg * kHStep;
                const int h_end =
                    sycl::min(h_begin + chunks_per_wg * kHStep, hidden_size);

                float acc_dot[NRows];
                float acc_sqsum = 0.f;
                #pragma unroll
                for (int j = 0; j < NRows; ++j)
                    acc_dot[j] = 0.f;

                for (int h = h_begin + h_lane; h < h_end; h += kHStep) {
                    const int k = m * hidden_size + h;
                    float x_vec[kVecSize];
                    // Plain if keeps the original codegen; if constexpr would
                    // also be valid now that the kernel is a named functor.
                    if (Fused) {
                        const float hp = H_post_in[tok * kHC + m];
                        auto xav = *reinterpret_cast<const vec_bf16_k*>(
                            xa + tok * hidden_size + h);
                        auto rv = *reinterpret_cast<const vec_bf16_k*>(
                            src + tok * k_size + k);
                        vec_bf16_k yv;
                        #pragma unroll
                        for (int v = 0; v < kVecSize; ++v) {
                            bf16 yb = static_cast<bf16>(
                                hp * float(xav.val[v]) + float(rv.val[v]));
                            yv.val[v] = yb;
                            x_vec[v] = float(yb);
                            acc_sqsum += x_vec[v] * x_vec[v];
                        }
                        *reinterpret_cast<vec_bf16_k*>(y_out + tok * k_size + k) = yv;
                    } else {
                        auto sv = *reinterpret_cast<const vec_bf16_k*>(
                            src + tok * k_size + k);
                        #pragma unroll
                        for (int v = 0; v < kVecSize; ++v) {
                            x_vec[v] = float(sv.val[v]);
                            acc_sqsum += x_vec[v] * x_vec[v];
                        }
                    }

                    #pragma unroll
                    for (int j = 0; j < NRows; ++j) {
                        auto fv = *reinterpret_cast<const vec_f32_k*>(fn + j * k_size + k);
                        float acc = 0.f;
                        #pragma unroll
                        for (int v = 0; v < kVecSize; ++v)
                            acc += x_vec[v] * fv.val[v];
                        acc_dot[j] += acc;
                    }
                }

                #pragma unroll
                for (int j = 0; j < NRows; ++j) {
                    float r = sycl::reduce_over_group(sg, acc_dot[j], sycl::plus<float>());
                    if (sg_lane == 0)
                        red_slm[sg_id * kRedStride + j] = r;
                }
                float rs = sycl::reduce_over_group(sg, acc_sqsum, sycl::plus<float>());
                if (sg_lane == 0)
                    red_slm[sg_id * kRedStride + NRows] = rs;
                sycl::group_barrier(item.get_group());

                if (sg_id == 0 && sg_lane < kRedStride) {
                    float col = 0.f;
                    #pragma unroll
                    for (int g = 0; g < kNumSg; ++g)
                        col += red_slm[g * kRedStride + sg_lane];
                    partial[(tok * split + slice) * kRedStride + sg_lane] = col;
                }
            }
        };
        deepklox::nd_launch<IhcSplitKPartial<GrfSize, NRows, Fused>>(
            q, sycl::nd_range<1>(global, local),
            Kernel{src, xa, H_post_in, y_out, fn, partial, hidden_size, split,
                   k_size, chunks_per_wg});
}

// Every work group redoes the reduction and the gates: a few hundred flops
// against a full H slice of streaming, and it saves a third launch.
template <int GrfSize, int NRows, int WgThreads>
void launch_splitk_reduce(
    sycl::queue& q,
    const bf16* __restrict src,
    const float* __restrict partial,
    const float* __restrict hc_scale,
    const float* __restrict hc_base,
    float* __restrict H_post,
    bf16* __restrict out,
    int num_tokens,
    int hidden_size,
    int split,
    float rms_eps,
    float hc_eps,
    float magnitude,
    const bf16* __restrict rms_weight,
    float post_rms_eps) {
    static constexpr int kRedStride = NRows + 1;
    static constexpr bool kHasPostGate = NRows == 2 * kHC;
    static constexpr int kNumSg = WgThreads / kSgSize;
    static constexpr int kWgChunk = WgThreads * kVecSize;
    const int k_size = kHC * hidden_size;
    // Slicing H, not HC*H, so this stage saturates sooner than stage 1.
    const int h_chunks = (hidden_size + kWgChunk - 1) / kWgChunk;
    const int h_slices = rms_weight != nullptr ? 1 : std::min(split, h_chunks);
    const int chunks_per_wg = (h_chunks + h_slices - 1) / h_slices;
    using vec_bf16_h = aligned_vec<bf16, kVecSize>;

    sycl::range<1> global(static_cast<size_t>(num_tokens) * h_slices * WgThreads);
    sycl::range<1> local(WgThreads);

    namespace syclex = sycl::ext::oneapi::experimental;
    namespace intelex = sycl::ext::intel::experimental;

        static constexpr int MIXES_SLM_SIZE = kHC;
        static constexpr int FOLD_SLM_SIZE = kNumSg;

        struct Kernel {
            const bf16* __restrict src;
            const float* __restrict partial;
            const float* __restrict hc_scale;
            const float* __restrict hc_base;
            float* __restrict H_post;
            bf16* __restrict out;
            int hidden_size;
            int split;
            float rms_eps;
            float hc_eps;
            float magnitude;
            const bf16* __restrict rms_weight;
            float post_rms_eps;
            int k_size;
            int h_slices;
            int chunks_per_wg;

            auto get(syclex::properties_tag) const {
                return syclex::properties{
                    syclex::sub_group_size<kSgSize>,
                    DEEPKLOX_GRF_PROP(GrfSize),
                    syclex::work_group_scratch_size(
                        (MIXES_SLM_SIZE + FOLD_SLM_SIZE) * sizeof(float))};
            }

            void operator()(sycl::nd_item<1> item) const {
                float* mixes_slm = deepklox::scratch_ptr<float>();
                float* fold_slm = mixes_slm + MIXES_SLM_SIZE;
                const int wg_id = item.get_group(0);
                const int tid = item.get_local_id(0);
                auto sg = item.get_sub_group();
                const int sg_id = sg.get_group_id()[0];
                const int sg_lane = sg.get_local_id()[0];
                const int tok = wg_id / h_slices;
                const int slice = wg_id % h_slices;

                if (sg_id == 0) {
                    float col = 0.f;
                    if (sg_lane < kRedStride) {
                        for (int p = 0; p < split; ++p)
                            col += partial[(tok * split + p) * kRedStride + sg_lane];
                    }
                    // Lane NRows holds the sqsum, lanes below it the dot products.
                    float sqsum = sycl::group_broadcast(sg, col, NRows);
                    float mix = col * sycl::native::rsqrt(sqsum / k_size + rms_eps);
                    if (sg_lane < kHC) {
                        mixes_slm[sg_lane] =
                            sigmoid(mix * hc_scale[0] + hc_base[sg_lane]) + hc_eps;
                    } else if (kHasPostGate && sg_lane < NRows && slice == 0) {
                        H_post[tok * kHC + (sg_lane - kHC)] =
                            magnitude * sigmoid(mix * hc_scale[1] + hc_base[sg_lane]) +
                            hc_eps;
                    }
                }
                sycl::group_barrier(item.get_group());

                float pre_mix[kHC];
                #pragma unroll
                for (int m = 0; m < kHC; ++m)
                    pre_mix[m] = mixes_slm[m];

                const int h_begin = slice * chunks_per_wg * kWgChunk;
                const int h_end = sycl::min(h_begin + chunks_per_wg * kWgChunk, hidden_size);
                float local_sumsq = 0.f;
                for (int k = h_begin + tid * kVecSize; k < h_end; k += kWgChunk) {
                    float acc[kVecSize];
                    #pragma unroll
                    for (int v = 0; v < kVecSize; ++v)
                        acc[v] = 0.f;

                    #pragma unroll
                    for (int m = 0; m < kHC; ++m) {
                        auto rv = *reinterpret_cast<const vec_bf16_h*>(
                            src + (tok * kHC + m) * hidden_size + k);
                        #pragma unroll
                        for (int v = 0; v < kVecSize; ++v)
                            acc[v] += pre_mix[m] * float(rv.val[v]);
                    }

                    vec_bf16_h ov;
                    #pragma unroll
                    for (int v = 0; v < kVecSize; ++v)
                        ov.val[v] = static_cast<bf16>(acc[v]);
                    *reinterpret_cast<vec_bf16_h*>(out + tok * hidden_size + k) = ov;

                    // Uniform, so this is one scalar branch per K-iteration, not divergence.
                    if (rms_weight != nullptr) {
                        #pragma unroll
                        for (int v = 0; v < kVecSize; ++v) {
                            float bf = float(ov.val[v]);
                            local_sumsq += bf * bf;
                        }
                    }
                }

                if (rms_weight != nullptr) {
                    // -------- folded RMSNorm on the bf16 output --------
                    // Every thread redoes the kNumSg-wide sum and the rsqrt so that
                    // one barrier suffices; routing it through a single lane costs a
                    // second barrier and stalls the group on a serial section.
                    float sg_sumsq =
                        sycl::reduce_over_group(sg, local_sumsq, sycl::plus<float>());
                    if (sg_lane == 0)
                        fold_slm[sg_id] = sg_sumsq;
                    sycl::group_barrier(item.get_group());

                    float total = 0.f;
                    #pragma unroll
                    for (int s = 0; s < kNumSg; ++s)
                        total += fold_slm[s];
                    const float rrms = sycl::native::rsqrt(
                        total / static_cast<float>(hidden_size) + post_rms_eps);

                    for (int k = h_begin + tid * kVecSize; k < h_end; k += kWgChunk) {
                        auto yv = *reinterpret_cast<const vec_bf16_h*>(
                            out + tok * hidden_size + k);
                        auto wv = *reinterpret_cast<const vec_bf16_h*>(rms_weight + k);
                        vec_bf16_h ov;
                        #pragma unroll
                        for (int v = 0; v < kVecSize; ++v)
                            ov.val[v] = static_cast<bf16>(
                                float(yv.val[v]) * rrms * float(wv.val[v]));
                        *reinterpret_cast<vec_bf16_h*>(out + tok * hidden_size + k) = ov;
                    }
                }
            }
        };
        deepklox::nd_launch<IhcSplitKReduce<GrfSize, NRows, WgThreads>>(
            q, sycl::nd_range<1>(global, local),
            Kernel{src, partial, hc_scale, hc_base, H_post, out, hidden_size,
                   split, rms_eps, hc_eps, magnitude, rms_weight, post_rms_eps,
                   k_size, h_slices, chunks_per_wg});
}

template <int GrfSize, int NRows, bool Fused>
void launch_splitk(
    sycl::queue& q,
    const bf16* __restrict src,
    const bf16* __restrict xa,
    const float* __restrict H_post_in,
    bf16* __restrict y_out,
    const float* __restrict fn,
    const float* __restrict hc_scale,
    const float* __restrict hc_base,
    float* __restrict H_post_out,
    bf16* __restrict out,
    float* __restrict partial,
    int num_tokens,
    int hidden_size,
    int split,
    float rms_eps,
    float hc_eps,
    float magnitude,
    const bf16* __restrict rms_weight,
    float post_rms_eps) {
    launch_splitk_partial<GrfSize, NRows, Fused>(
        q, src, xa, H_post_in, y_out, fn, partial, num_tokens, hidden_size, split);
    // Only measured on Xe3P; fall back where the device cannot take the wide group.
    // 4 * kWgThreads at kSgSize lands exactly on this part's 64 sub-group limit,
    // so that limit, not the work group size, is the one that actually binds.
    const auto& dev = q.get_device();
    const bool wide_wg_ok =
        dev.get_info<sycl::info::device::max_work_group_size>() >=
            static_cast<size_t>(4 * kWgThreads) &&
        dev.get_info<sycl::info::device::max_num_sub_groups>() >=
            static_cast<uint32_t>(4 * kWgThreads / kSgSize);
    if (rms_weight != nullptr && wide_wg_ok) {
        return launch_splitk_reduce<128, NRows, 4 * kWgThreads>(
            q, Fused ? y_out : src, partial, hc_scale, hc_base, H_post_out, out,
            num_tokens, hidden_size, split, rms_eps, hc_eps, magnitude,
            rms_weight, post_rms_eps);
    }
    return launch_splitk_reduce<GrfSize, NRows, kWgThreads>(
        q, Fused ? y_out : src, partial, hc_scale, hc_base, H_post_out, out,
        num_tokens, hidden_size, split, rms_eps, hc_eps, magnitude,
        rms_weight, post_rms_eps);
}

// Explicit instantiations for cross-TU calls. ihc_head is the NRows == kHC one
// and stays on GRF128, matching its single-launch kernel.
#define INSTANTIATE_IHC_SPLITK(GRF, ROWS, FUSED)                              \
    template void launch_splitk<GRF, ROWS, FUSED>(                            \
        sycl::queue&, const bf16*, const bf16*, const float*, bf16*,          \
        const float*, const float*, const float*, float*, bf16*, float*,      \
        int, int, int, float, float, float, const bf16*, float)

INSTANTIATE_IHC_SPLITK(128, kHC, false);
INSTANTIATE_IHC_SPLITK(256, 2 * kHC, false);
INSTANTIATE_IHC_SPLITK(256, 2 * kHC, true);

#undef INSTANTIATE_IHC_SPLITK

}  // namespace ihc
}  // namespace deepklox

// Explicit instantiations for cross-TU calls.

template void launch_ihc_pre<256, 4>(
    sycl::queue&, const bf16*, const float*, const float*, const float*,
    float*, bf16*, const bf16*, int, int, float, float, float, float);
template void launch_ihc_pre<256, 8>(
    sycl::queue&, const bf16*, const float*, const float*, const float*,
    float*, bf16*, const bf16*, int, int, float, float, float, float);

std::tuple<at::Tensor, at::Tensor> ihc_pre(
    const at::Tensor& x,
    const at::Tensor& w,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    double rms_eps,
    double hc_eps,
    double magnitude,
    const c10::optional<at::Tensor>& rms_weight,
    double post_rms_eps) {
    TORCH_CHECK(x.is_xpu() && w.is_xpu() && hc_scale.is_xpu() && hc_base.is_xpu(),
                "ihc_pre: tensors must be on XPU");
    deepklox::mhc::check_hc_inputs(x, {&w, &hc_scale, &hc_base}, hc_scale,
                                 hc_base);
    const at::DeviceGuard device_guard(x.device());
    TORCH_CHECK(!rms_weight.has_value() || !rms_weight->defined() ||
                    rms_weight->device() == x.device(),
                "rms_weight must be on the same XPU device as input");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16, "x must be bfloat16");
    TORCH_CHECK(w.scalar_type() == at::kFloat, "w must be float32");
    TORCH_CHECK(hc_scale.scalar_type() == at::kFloat, "hc_scale must be float32");
    TORCH_CHECK(hc_base.scalar_type() == at::kFloat, "hc_base must be float32");

    constexpr int64_t HC = 4;
    constexpr int64_t IHC_N = 2 * HC;

    auto x_c = x.contiguous();
    auto w_c = w.contiguous();

    TORCH_CHECK(x_c.dim() == 3, "ihc_pre: x must be [N, HC, H]");
    TORCH_CHECK(x_c.size(-2) == HC, "ihc_pre: only hc_mult=4 is supported");
    const int64_t H = x_c.size(-1);
    TORCH_CHECK(H % 8 == 0, "ihc_pre: hidden_size must be a multiple of 8 for vectorized loads/stores");
    TORCH_CHECK(w_c.size(0) == IHC_N && w_c.size(1) == HC * H, "ihc_pre: w shape mismatch");
    TORCH_CHECK(hc_scale.numel() == 2, "ihc_pre: hc_scale must have 2 elements");
    TORCH_CHECK(hc_base.numel() == IHC_N, "ihc_pre: hc_base must have 2*HC elements");

    const bf16* rms_weight_ptr = nullptr;
    if (rms_weight.has_value() && rms_weight->defined()) {
        TORCH_CHECK(rms_weight->is_xpu(), "ihc_pre: rms_weight must be on XPU");
        TORCH_CHECK(rms_weight->scalar_type() == at::kBFloat16, "ihc_pre: rms_weight must be bfloat16");
        TORCH_CHECK(rms_weight->numel() == H, "ihc_pre: rms_weight must have H elements");
    }

    const int64_t N = x_c.size(0);
    auto opts_f32 = x_c.options().dtype(at::kFloat);
    auto opts_bf16 = x_c.options().dtype(at::kBFloat16);

    auto H_post = at::empty({N, HC}, opts_f32);
    auto layer_input = at::empty({N, H}, opts_bf16);
    if (N == 0)
        return {layer_input, H_post};

    at::Tensor rms_weight_c;
    if (rms_weight.has_value() && rms_weight->defined()) {
        rms_weight_c = rms_weight->contiguous();
        rms_weight_ptr = reinterpret_cast<const bf16*>(rms_weight_c.data_ptr());
    }

    auto& queue = deepklox::mhc::getQueue();
    const int M = static_cast<int>(N);
    // See the JChunk note on launch_ihc_pre.
    const int j_chunk = M <= 4096 ? 8 : 4;

#define RUN_IHC_PRE(GRF_SIZE) \
    launch_ihc_pre<GRF_SIZE, J_CHUNK_V>( \
        queue, \
        reinterpret_cast<const bf16*>(x_c.data_ptr()), \
        w_c.data_ptr<float>(), \
        hc_scale.data_ptr<float>(), \
        hc_base.data_ptr<float>(), \
        H_post.data_ptr<float>(), \
        reinterpret_cast<bf16*>(layer_input.data_ptr()), \
        rms_weight_ptr, \
        M, \
        static_cast<int>(H), \
        static_cast<float>(rms_eps), \
        static_cast<float>(hc_eps), \
        static_cast<float>(magnitude), \
        static_cast<float>(post_rms_eps))

#define RUN_IHC_PRE_J(GRF_SIZE)      \
    do {                             \
        if (j_chunk == 8) {          \
            constexpr int J_CHUNK_V = 8; \
            RUN_IHC_PRE(GRF_SIZE);   \
        } else {                     \
            constexpr int J_CHUNK_V = 4; \
            RUN_IHC_PRE(GRF_SIZE);   \
        }                            \
    } while (0)

    const int split =
        deepklox::ihc::split_factor(M, static_cast<int>(H), deepklox::ihc::kMaxWgsPre);
    if (split > 1) {
        auto partial = at::empty({N, split, IHC_N + 1}, opts_f32);
        auto run_split = [&](auto grf) {
            constexpr int G = decltype(grf)::value;
            deepklox::ihc::launch_splitk<G, IHC_N, false>(
                queue, reinterpret_cast<const bf16*>(x_c.data_ptr()),
                /*xa=*/nullptr, /*H_post_in=*/nullptr, /*y_out=*/nullptr,
                w_c.data_ptr<float>(), hc_scale.data_ptr<float>(),
                hc_base.data_ptr<float>(), H_post.data_ptr<float>(),
                reinterpret_cast<bf16*>(layer_input.data_ptr()),
                partial.data_ptr<float>(), M, static_cast<int>(H), split,
                static_cast<float>(rms_eps), static_cast<float>(hc_eps),
                static_cast<float>(magnitude), rms_weight_ptr,
                static_cast<float>(post_rms_eps));
        };
        if (is_xe3p_arch()) {
            run_split(std::integral_constant<int, 256>{});
        } else {
            TORCH_CHECK(false, "ihc_pre: unsupported GPU architecture for split-K dispatch");
        }
        return {layer_input, H_post};
    }

    if (is_xe3p_arch()) {
        RUN_IHC_PRE_J(128);
    } else {
        TORCH_CHECK(false, "ihc_pre: unsupported GPU architecture for runtime dispatch");
    }

#undef RUN_IHC_PRE_J
#undef RUN_IHC_PRE

    return {layer_input, H_post};
}
