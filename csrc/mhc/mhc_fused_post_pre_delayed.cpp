/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// DeepSeek V4.1 delayed-mHC fused post+pre kernels (XE3P only).
//
// Delayed mHC collapses the post-mapped residual with the pre-mix carried from
// the previous sublayer (residual stream 0 when none is carried), so the layer
// input no longer depends on this block's GEMM/Sinkhorn. The collapse is moved
// into the kernel that produces residual_cur, and Stage 2 only reduces the
// mixes and runs sigmoid/Sinkhorn:
//
// Small M (< DISPATCH_THRESHOLD):
//   Stage 1  fused post mapping + vector GEMM (split over H). The block-0
//            workgroups, which own all HC streams of an H slice, also write
//            layer_input = sum(pre_mix_in * bf16(residual_cur)). With RMSNorm
//            the un-normalized bf16 value is written together with per-split
//            partial sums of squares.
//   Stage 2  split reduce + sigmoid + Sinkhorn on SG0. With RMSNorm the other
//            subgroups rescale layer_input in place concurrently.
//
// Large M (>= DISPATCH_THRESHOLD):
//   Post     one workgroup per token: post mapping + collapse (+ full RMSNorm,
//            the token row fits in one workgroup) → residual_cur, layer_input
//   GEMM     split-K DPAS on residual_cur (shared with mhc_pre)
//   Stage 2  split reduce + sigmoid + Sinkhorn only, one subgroup per token
//            (several tokens per workgroup, no WG barriers)
//
// post_mix / comb_mix / residual_cur use the same arithmetic as
// mhc_fused_post_pre, so they are bitwise identical to the non-delayed op.

#include <ATen/ATen.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/util/Optional.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>

#include "mhc_common.h"
#include "mhc_pre_policy.h"
#include "../register_policy.h"
#include "../sycl_launch.h"
#include "../utils.h"

using bf16 = sycl::ext::oneapi::bfloat16;
using deepklox::mhc::GemmAlgo;
using deepklox::mhc::MhcPrePolicy;
using deepklox::mhc::aligned_vec;

// ---- extern declarations (defined in mhc_pre_delayed.cpp) ----
// Delayed mHC links against its own copy of the original split-K GEMM, not
// the Xe3P-retuned one in mhc_pre.cpp, so its outputs stay bitwise stable.
namespace mhc_pre_delayed_detail {

std::tuple<int, int, int, int> mhc_pre_splitk_params(int M, int H);

template <int BSplitGrfSize, int Bf16x2GrfSize, int Tf32GrfSize>
void launch_mhc_pre_splitk_gemm(
    sycl::queue& queue,
    const bf16* residual,
    const at::Tensor& fn,
    float* ws_c,
    float* ws_sqr,
    int M, int H,
    int n_splits, int M_padded,
    GemmAlgo algo);

}  // namespace mhc_pre_delayed_detail
using mhc_pre_delayed_detail::launch_mhc_pre_splitk_gemm;
using mhc_pre_delayed_detail::mhc_pre_splitk_params;

namespace {

constexpr int HC = 4;
constexpr int HC2 = HC * HC;
constexpr int HC3 = HC * 2 + HC2;   // 24
constexpr int HC3_PLUS1 = HC3 + 1;  // 24 mixes + 1 sqrsum
constexpr int DISPATCH_THRESHOLD = 24;
constexpr int FUSED_NORM_MAX_HIDDEN = 7168;

template <int GrfSize, int BlockN, int NSplits, int VecSize, int SgSize,
          int WgSize, bool HasNorm>
class MhcDelayedSmallStage1;

template <int GrfSize, bool HasNorm>
class MhcDelayedPostCollapse;

template <int GrfSize, int WgThreads, bool HasNormScale>
class MhcDelayedStage2;

template <int GrfSize, int TokensPerWg, int NSplits>
class MhcDelayedStage2SgPerToken;

static inline float sigmoid(float x) {
    return 1.f / (1.f + sycl::native::exp(-x));
}

// ===========================================================================
// Small M Stage 1: post mapping + vector GEMM + delayed collapse
//
// Same tiling as launch_mhc_fused_post_pre_stage1_vector: one workgroup per
// (token, 24/BlockN output tile, H split). Block-0 workgroups additionally
// write the collapsed layer input (un-normalized when HasNorm) and, with
// HasNorm, li_sqsum[split, token] = sum(bf16(layer_input)^2) over the slice.
// ===========================================================================
template <int GrfSize, int BlockN, int NSplits, int VecSize, int SgSize,
          int WgSize, bool HasNorm>
void launch_delayed_small_stage1(
    sycl::queue& q,
    const float* comb_res_mix,
    const bf16* residual,
    const float* post_layer_mix,
    const bf16* x,
    const float* fn,
    const float* pre_mix_in,   // [N, HC] or nullptr (select stream 0)
    bf16* residual_cur,
    bf16* layer_input,
    float* raw_mixes,          // [NSplits * N, HC3]
    float* sqrsum,             // [NSplits * N]
    float* li_sqsum,           // [NSplits * N], HasNorm only
    int N,
    int H) {
    static constexpr int BLOCK_N = BlockN;
    static constexpr int N_SPLITS = NSplits;
    static constexpr int VEC_SIZE = VecSize;
    static constexpr int SG_SIZE = SgSize;
    static constexpr int WG_SIZE = WgSize;
    static_assert(VEC_SIZE == 1 || VEC_SIZE == 2 || VEC_SIZE == 4 || VEC_SIZE == 8,
                  "VEC_SIZE must be 1, 2, 4, or 8");
    static_assert(WG_SIZE > 0 && WG_SIZE % SG_SIZE == 0,
                  "WG_SIZE must be a positive multiple of SG_SIZE");
    static constexpr int NUM_SG = WG_SIZE / SG_SIZE;
    static constexpr int NUM_N_BLOCKS = HC3 / BLOCK_N;
    // Slot 0: residual sqrsum, 1..BLOCK_N: mixes, BLOCK_N+1: layer-input sumsq.
    static constexpr int LI_SLOT = BLOCK_N + 1;
    static constexpr int NUM_REDUCE_VALUES = BLOCK_N + 1 + (HasNorm ? 1 : 0);
    static_assert(NUM_REDUCE_VALUES <= SG_SIZE,
                  "one subgroup lane per reduced value is required");
    static constexpr int COMB_OFF = HC;
    static constexpr int COLLAPSE_OFF = HC + HC2;
    static constexpr int NUM_COEFFS = HC + HC2 + HC;
    static_assert(HC3 % BLOCK_N == 0);
    static_assert(WG_SIZE >= NUM_COEFFS, "WG_SIZE must cover all coefficients");
    TORCH_CHECK(H % (N_SPLITS * VEC_SIZE) == 0,
                "mhc_fused_post_pre_delayed: hidden_size must be divisible by "
                "NSplits * VecSize");

    const int h_per_split = H / N_SPLITS;
    sycl::range<1> global(
        static_cast<size_t>(N) * NUM_N_BLOCKS * N_SPLITS * WG_SIZE);
    sycl::range<1> local(WG_SIZE);

    namespace syclex = sycl::ext::oneapi::experimental;
    namespace intelex = sycl::ext::intel::experimental;

        using vec_bf16_t = aligned_vec<bf16, VEC_SIZE>;
        using vec_f32_t = aligned_vec<float, VEC_SIZE>;
        static constexpr int RED_SCRATCH_SIZE = NUM_REDUCE_VALUES * NUM_SG;
        static constexpr int COEFF_SCRATCH_SIZE = NUM_COEFFS;

        struct Kernel {
            const float* comb_res_mix;
            const bf16* residual;
            const float* post_layer_mix;
            const bf16* x;
            const float* fn;
            const float* pre_mix_in;
            bf16* residual_cur;
            bf16* layer_input;
            float* raw_mixes;
            float* sqrsum;
            float* li_sqsum;
            int N;
            int H;
            int h_per_split;

            auto get(syclex::properties_tag) const {
                return syclex::properties{
                    syclex::sub_group_size<SG_SIZE>,
                    DEEPKLOX_GRF_PROP(GrfSize),
                    syclex::work_group_scratch_size(
                        (RED_SCRATCH_SIZE + COEFF_SCRATCH_SIZE) * sizeof(float))};
            }

            void operator()(sycl::nd_item<1> item) const {
                float* red_scratch = deepklox::scratch_ptr<float>();
                float* coeff_scratch = red_scratch + RED_SCRATCH_SIZE;
                const int wg_id = item.get_group(0);
                const int tid = item.get_local_id(0);
                auto sg = item.get_sub_group();
                const int sg_id = sg.get_group_id()[0];
                const int sg_lane_id = sg.get_local_id()[0];
                const int split_id = wg_id % N_SPLITS;
                const int tile_wg_id = wg_id / N_SPLITS;
                const int block_idx = tile_wg_id % NUM_N_BLOCKS;
                const int token_idx = tile_wg_id / NUM_N_BLOCKS;
                const int h_start = split_id * h_per_split;
                const int h_end = h_start + h_per_split;
                const int k_size = HC * H;

                if (tid < COMB_OFF) {
                    coeff_scratch[tid] = post_layer_mix[token_idx * HC + tid];
                } else if (tid < COLLAPSE_OFF) {
                    coeff_scratch[tid] =
                        comb_res_mix[token_idx * HC2 + (tid - COMB_OFF)];
                } else if (tid < NUM_COEFFS) {
                    const int m = tid - COLLAPSE_OFF;
                    coeff_scratch[tid] = pre_mix_in != nullptr
                        ? pre_mix_in[token_idx * HC + m]
                        : (m == 0 ? 1.f : 0.f);
                }
                sycl::group_barrier(item.get_group());

                float post_coeff[HC];
                float comb_coeff[HC][HC];
                float collapse_coeff[HC];
                #pragma unroll
                for (int o = 0; o < HC; ++o) {
                    post_coeff[o] = coeff_scratch[o];
                    collapse_coeff[o] = coeff_scratch[COLLAPSE_OFF + o];
                    #pragma unroll
                    for (int i = 0; i < HC; ++i)
                        comb_coeff[i][o] = coeff_scratch[COMB_OFF + i * HC + o];
                }

                float local_mixes[BLOCK_N];
                float local_sqrsum = 0.f;
                float local_li_sqsum = 0.f;
                #pragma unroll
                for (int j = 0; j < BLOCK_N; ++j)
                    local_mixes[j] = 0.f;

                for (int h_idx = h_start + tid * VEC_SIZE;
                     h_idx < h_end;
                     h_idx += WG_SIZE * VEC_SIZE) {
                    auto x_vec = *reinterpret_cast<const vec_bf16_t*>(
                        x + token_idx * H + h_idx);
                    float new_r_fp32[HC][VEC_SIZE];

                    #pragma unroll
                    for (int o = 0; o < HC; ++o) {
                        #pragma unroll
                        for (int v = 0; v < VEC_SIZE; ++v)
                            new_r_fp32[o][v] = post_coeff[o] * float(x_vec.val[v]);
                    }

                    #pragma unroll
                    for (int i = 0; i < HC; ++i) {
                        auto residual_vec = *reinterpret_cast<const vec_bf16_t*>(
                            residual + (token_idx * HC + i) * H + h_idx);
                        #pragma unroll
                        for (int o = 0; o < HC; ++o) {
                            const float coeff = comb_coeff[i][o];
                            #pragma unroll
                            for (int v = 0; v < VEC_SIZE; ++v)
                                new_r_fp32[o][v] += coeff * float(residual_vec.val[v]);
                        }
                    }

                    if (block_idx == 0) {
                        vec_bf16_t new_r[HC];
                        #pragma unroll
                        for (int o = 0; o < HC; ++o) {
                            #pragma unroll
                            for (int v = 0; v < VEC_SIZE; ++v)
                                new_r[o].val[v] = static_cast<bf16>(new_r_fp32[o][v]);
                            *reinterpret_cast<vec_bf16_t*>(
                                residual_cur + (token_idx * HC + o) * H + h_idx) =
                                new_r[o];
                        }

                        // Delayed collapse of the bf16 residual_cur.
                        float li[VEC_SIZE];
                        #pragma unroll
                        for (int v = 0; v < VEC_SIZE; ++v)
                            li[v] = 0.f;
                        #pragma unroll
                        for (int o = 0; o < HC; ++o) {
                            #pragma unroll
                            for (int v = 0; v < VEC_SIZE; ++v)
                                li[v] += collapse_coeff[o] * float(new_r[o].val[v]);
                        }
                        vec_bf16_t li_out;
                        #pragma unroll
                        for (int v = 0; v < VEC_SIZE; ++v) {
                            li_out.val[v] = static_cast<bf16>(li[v]);
                            if constexpr (HasNorm) {
                                const float rounded = static_cast<float>(li_out.val[v]);
                                local_li_sqsum += rounded * rounded;
                            }
                        }
                        *reinterpret_cast<vec_bf16_t*>(
                            layer_input + token_idx * H + h_idx) = li_out;

                        #pragma unroll
                        for (int o = 0; o < HC; ++o) {
                            #pragma unroll
                            for (int v = 0; v < VEC_SIZE; ++v) {
                                const float value = new_r_fp32[o][v];
                                local_sqrsum += value * value;
                            }
                        }
                    }

                    #pragma unroll
                    for (int j = 0; j < BLOCK_N; ++j) {
                        float acc = 0.f;
                        #pragma unroll
                        for (int o = 0; o < HC; ++o) {
                            auto fn_vec = *reinterpret_cast<const vec_f32_t*>(
                                fn + (block_idx * BLOCK_N + j) * k_size
                                    + o * H + h_idx);
                            #pragma unroll
                            for (int v = 0; v < VEC_SIZE; ++v)
                                acc += new_r_fp32[o][v] * fn_vec.val[v];
                        }
                        local_mixes[j] += acc;
                    }
                }

                if (block_idx == 0) {
                    float sg_sum = sycl::reduce_over_group(
                        sg, local_sqrsum, sycl::plus<float>());
                    if (sg_lane_id == 0)
                        red_scratch[sg_id * NUM_REDUCE_VALUES] = sg_sum;
                    if constexpr (HasNorm) {
                        float sg_li = sycl::reduce_over_group(
                            sg, local_li_sqsum, sycl::plus<float>());
                        if (sg_lane_id == 0)
                            red_scratch[sg_id * NUM_REDUCE_VALUES + LI_SLOT] = sg_li;
                    }
                }

                #pragma unroll
                for (int j = 0; j < BLOCK_N; ++j) {
                    float sg_mix = sycl::reduce_over_group(
                        sg, local_mixes[j], sycl::plus<float>());
                    if (sg_lane_id == 0)
                        red_scratch[sg_id * NUM_REDUCE_VALUES + (j + 1)] = sg_mix;
                }
                sycl::group_barrier(item.get_group());

                if (sg_id == 0 && sg_lane_id < BLOCK_N) {
                    float sum = 0.f;
                    #pragma unroll
                    for (int sg_idx = 0; sg_idx < NUM_SG; ++sg_idx)
                        sum += red_scratch[sg_idx * NUM_REDUCE_VALUES + (sg_lane_id + 1)];
                    raw_mixes[(split_id * N + token_idx) * HC3
                              + block_idx * BLOCK_N + sg_lane_id] = sum;
                }

                if (block_idx == 0 && sg_id == 0 && sg_lane_id == BLOCK_N) {
                    float sum = 0.f;
                    #pragma unroll
                    for (int sg_idx = 0; sg_idx < NUM_SG; ++sg_idx)
                        sum += red_scratch[sg_idx * NUM_REDUCE_VALUES];
                    sqrsum[split_id * N + token_idx] = sum;
                }

                if constexpr (HasNorm) {
                    if (block_idx == 0 && sg_id == 0 && sg_lane_id == LI_SLOT) {
                        float sum = 0.f;
                        #pragma unroll
                        for (int sg_idx = 0; sg_idx < NUM_SG; ++sg_idx)
                            sum += red_scratch[sg_idx * NUM_REDUCE_VALUES + LI_SLOT];
                        li_sqsum[split_id * N + token_idx] = sum;
                    }
                }
            }
        };
        deepklox::nd_launch<MhcDelayedSmallStage1<
            GrfSize, BlockN, NSplits, VecSize, SgSize, WgSize, HasNorm>>(
            q, sycl::nd_range<1>(global, local),
            Kernel{comb_res_mix, residual, post_layer_mix, x, fn, pre_mix_in,
                   residual_cur, layer_input, raw_mixes, sqrsum, li_sqsum,
                   N, H, h_per_split});
}

// ===========================================================================
// Large M post: post mapping + delayed collapse (+ RMSNorm)
//
// Same mapping as launch_mhc_post_opt: one WG256 per token covering the whole
// hidden row, so the optional RMSNorm is reduced inside the workgroup and
// layer_input is final.
// ===========================================================================
template <int GrfSize, bool HasNorm>
void launch_delayed_post_collapse(
    sycl::queue& q,
    const float* comb_res_mix,
    const bf16* residual,
    const float* post_layer_mix,
    const bf16* x,
    const float* pre_mix_in,   // [N, HC] or nullptr (select stream 0)
    const bf16* norm_weight,   // [H], HasNorm only
    float norm_eps,
    bf16* residual_cur,
    bf16* layer_input,
    int N,
    int H) {
    static constexpr int VEC = 8;
    static constexpr int SG_SIZE = 16;
    static constexpr int WG_SIZE = 256;
    static constexpr int NUM_SG = WG_SIZE / SG_SIZE;
    static constexpr int STRIDE = WG_SIZE * VEC;
    static constexpr int MAX_TILES = (FUSED_NORM_MAX_HIDDEN + STRIDE - 1) / STRIDE;

    namespace syclex = sycl::ext::oneapi::experimental;
    namespace intelex = sycl::ext::intel::experimental;

    sycl::range<1> global(static_cast<size_t>(N) * WG_SIZE);
    sycl::range<1> local(WG_SIZE);

        using vec_bf16_t = aligned_vec<bf16, VEC>;
        static constexpr int NORM_RED_SIZE = NUM_SG;

        struct Kernel {
            const float* comb_res_mix;
            const bf16* residual;
            const float* post_layer_mix;
            const bf16* x;
            const float* pre_mix_in;
            const bf16* norm_weight;
            float norm_eps;
            bf16* residual_cur;
            bf16* layer_input;
            int H;

            auto get(syclex::properties_tag) const {
                return syclex::properties{
                    syclex::sub_group_size<SG_SIZE>,
                    DEEPKLOX_GRF_PROP(GrfSize),
                    syclex::work_group_scratch_size(
                        NORM_RED_SIZE * sizeof(float))};
            }

            void operator()(sycl::nd_item<1> it) const {
                const int64_t tok = it.get_group(0);
                const int tid = it.get_local_id(0);
                auto sg = it.get_sub_group();
                const int sg_id = sg.get_group_id()[0];
                const int lane = sg.get_local_id()[0];

                float a_reg[HC][HC];
                float c_reg[HC];
                float collapse_coeff[HC];
                #pragma unroll
                for (int i = 0; i < HC; ++i) {
                    #pragma unroll
                    for (int j = 0; j < HC; ++j)
                        a_reg[i][j] = comb_res_mix[tok * HC2 + i * HC + j];
                    c_reg[i] = post_layer_mix[tok * HC + i];
                    collapse_coeff[i] = pre_mix_in != nullptr
                        ? pre_mix_in[tok * HC + i]
                        : (i == 0 ? 1.f : 0.f);
                }

                // Writes residual_cur at k and returns the bf16 collapse.
                auto post_and_collapse = [&](int k) {
                    auto xv = *reinterpret_cast<const vec_bf16_t*>(x + tok * H + k);
                    float acc[HC][VEC];
                    #pragma unroll
                    for (int o = 0; o < HC; ++o)
                        #pragma unroll
                        for (int v = 0; v < VEC; ++v)
                            acc[o][v] = c_reg[o] * float(xv.val[v]);

                    #pragma unroll
                    for (int i = 0; i < HC; ++i) {
                        auto rv = *reinterpret_cast<const vec_bf16_t*>(
                            residual + (tok * HC + i) * H + k);
                        #pragma unroll
                        for (int o = 0; o < HC; ++o) {
                            float a_val = a_reg[i][o];
                            #pragma unroll
                            for (int v = 0; v < VEC; ++v)
                                acc[o][v] += a_val * float(rv.val[v]);
                        }
                    }

                    float li[VEC];
                    #pragma unroll
                    for (int v = 0; v < VEC; ++v)
                        li[v] = 0.f;
                    #pragma unroll
                    for (int o = 0; o < HC; ++o) {
                        vec_bf16_t ov;
                        #pragma unroll
                        for (int v = 0; v < VEC; ++v)
                            ov.val[v] = static_cast<bf16>(acc[o][v]);
                        *reinterpret_cast<vec_bf16_t*>(
                            residual_cur + (tok * HC + o) * H + k) = ov;
                        #pragma unroll
                        for (int v = 0; v < VEC; ++v)
                            li[v] += collapse_coeff[o] * float(ov.val[v]);
                    }

                    vec_bf16_t li_out;
                    #pragma unroll
                    for (int v = 0; v < VEC; ++v)
                        li_out.val[v] = static_cast<bf16>(li[v]);
                    return li_out;
                };

                if constexpr (!HasNorm) {
                    for (int k = tid * VEC; k < H; k += STRIDE) {
                        *reinterpret_cast<vec_bf16_t*>(layer_input + tok * H + k) =
                            post_and_collapse(k);
                    }
                } else {
                    float* norm_red = deepklox::scratch_ptr<float>();
                    bf16 stash[MAX_TILES * VEC];
                    float partial_sumsq = 0.f;
                    #pragma unroll
                    for (int tile = 0; tile < MAX_TILES; ++tile) {
                        const int k = tid * VEC + tile * STRIDE;
                        if (k >= H)
                            break;
                        const vec_bf16_t li = post_and_collapse(k);
                        #pragma unroll
                        for (int v = 0; v < VEC; ++v) {
                            stash[tile * VEC + v] = li.val[v];
                            const float rounded = static_cast<float>(li.val[v]);
                            partial_sumsq += rounded * rounded;
                        }
                    }

                    const float sg_sum = sycl::reduce_over_group(
                        sg, partial_sumsq, sycl::plus<float>());
                    if (lane == 0)
                        norm_red[sg_id] = sg_sum;
                    sycl::group_barrier(it.get_group());

                    float total_sumsq = 0.f;
                    #pragma unroll
                    for (int i = 0; i < NUM_SG; ++i)
                        total_sumsq += norm_red[i];
                    const float inv_rms = sycl::native::rsqrt(
                        total_sumsq / static_cast<float>(H) + norm_eps);

                    #pragma unroll
                    for (int tile = 0; tile < MAX_TILES; ++tile) {
                        const int k = tid * VEC + tile * STRIDE;
                        if (k >= H)
                            break;
                        const auto weight =
                            *reinterpret_cast<const vec_bf16_t*>(norm_weight + k);
                        vec_bf16_t out;
                        #pragma unroll
                        for (int v = 0; v < VEC; ++v) {
                            out.val[v] = static_cast<bf16>(
                                static_cast<float>(stash[tile * VEC + v]) * inv_rms *
                                static_cast<float>(weight.val[v]));
                        }
                        *reinterpret_cast<vec_bf16_t*>(layer_input + tok * H + k) = out;
                    }
                }
            }
        };
        deepklox::nd_launch<MhcDelayedPostCollapse<GrfSize, HasNorm>>(
            q, sycl::nd_range<1>(global, local),
            Kernel{comb_res_mix, residual, post_layer_mix, x, pre_mix_in,
                   norm_weight, norm_eps, residual_cur, layer_input, H});
}

// ===========================================================================
// Stage 2: split reduce + RMS + sigmoid/Sinkhorn (+ in-place RMSNorm scale)
//
// One workgroup per token. Phase 0 matches launch_mhc_pre_fused_reduce_stage2;
// SG0 then produces next_pre_mix/post_mix/comb_mix. With HasNormScale the
// remaining subgroups concurrently rescale the un-normalized layer_input
// written by the small Stage 1, using its per-split sums of squares.
// ===========================================================================
template <int GrfSize, int WgThreads, bool HasNormScale>
void launch_delayed_stage2(
    sycl::queue& q,
    const float* ws_c,          // [n_splits * M_padded, HC3]
    const float* ws_sqr,        // [n_splits * M_padded]
    int n_splits, int M_padded, int K,
    const float* hc_scale,
    const float* hc_base,
    float* post_mix,            // [N, HC]
    float* comb_mix,            // [N, HC2]
    float* next_pre_mix,        // [N, HC]
    int num_tokens,
    float rms_eps,
    float hc_pre_eps, float hc_sinkhorn_eps,
    float hc_post_mult_value, int sinkhorn_repeat,
    const float* li_sqsum,      // [li_splits * N], HasNormScale only
    int li_splits,
    const bf16* norm_weight,    // [H], HasNormScale only
    bf16* layer_input,          // [N, H], rescaled in place
    int hidden_size,
    float norm_eps) {
    static constexpr int SG_SIZE = 16;
    static constexpr int VEC = 8;
    static constexpr int MAX_SPLITS = 32;
    static constexpr int WG_THREADS = WgThreads;
    static constexpr int SCALE_THREADS = WG_THREADS - SG_SIZE;
    static_assert(WG_THREADS >= HC3_PLUS1 && WG_THREADS % SG_SIZE == 0,
                  "WG_THREADS must cover the 25 reducers and contain full subgroups");
    static_assert(!HasNormScale || SCALE_THREADS > 0,
                  "norm scaling needs subgroups besides SG0");
    TORCH_CHECK(n_splits <= MAX_SPLITS,
                "mhc_fused_post_pre_delayed: too many GEMM splits");

    sycl::range<1> global(static_cast<size_t>(num_tokens) * WG_THREADS);
    sycl::range<1> local(WG_THREADS);

    namespace syclex = sycl::ext::oneapi::experimental;
    namespace intelex = sycl::ext::intel::experimental;

        using vec_bf16_t = aligned_vec<bf16, VEC>;
        // [0, HC3]: mixes + rms coefficient; then the per-split reduce buffer.
        static constexpr int SLM_SIZE = HC3_PLUS1 + MAX_SPLITS * HC3_PLUS1;

        struct Kernel {
            const float* ws_c;
            const float* ws_sqr;
            int n_splits;
            int M_padded;
            int K;
            const float* hc_scale;
            const float* hc_base;
            float* post_mix;
            float* comb_mix;
            float* next_pre_mix;
            int num_tokens;
            float rms_eps;
            float hc_pre_eps;
            float hc_sinkhorn_eps;
            float hc_post_mult_value;
            int sinkhorn_repeat;
            const float* li_sqsum;
            int li_splits;
            const bf16* norm_weight;
            bf16* layer_input;
            int hidden_size;
            float norm_eps;

            auto get(syclex::properties_tag) const {
                return syclex::properties{
                    syclex::sub_group_size<SG_SIZE>,
                    DEEPKLOX_GRF_PROP(GrfSize),
                    syclex::work_group_scratch_size(
                        SLM_SIZE * sizeof(float))};
            }

            void operator()(sycl::nd_item<1> item) const {
                float* slm = deepklox::scratch_ptr<float>();
                const int tok = item.get_group(0);
                const int tid = item.get_local_id(0);
                auto sg = item.get_sub_group();
                const int sg_id = sg.get_group_id()[0];

                constexpr int REDUCE_BUF_OFF = HC3_PLUS1;

                // Phase 0: load split partials, reduce, apply RMS coefficient.
                const int total_items = n_splits * HC3_PLUS1;
                for (int i = tid; i < total_items; i += WG_THREADS) {
                    const int s = i / HC3_PLUS1;
                    const int c = i % HC3_PLUS1;
                    slm[REDUCE_BUF_OFF + i] = c < HC3
                        ? ws_c[(s * M_padded + tok) * HC3 + c]
                        : ws_sqr[s * M_padded + tok];
                }
                sycl::group_barrier(item.get_group());

                float my_reduce_sum = 0.f;
                if (tid < HC3_PLUS1) {
                    for (int s = 0; s < n_splits; s++)
                        my_reduce_sum += slm[REDUCE_BUF_OFF + s * HC3_PLUS1 + tid];
                    if (tid == HC3) {
                        slm[HC3] = sycl::native::rsqrt(
                            my_reduce_sum / static_cast<float>(K) + rms_eps);
                    }
                }
                sycl::group_barrier(item.get_group());

                if (tid < HC3)
                    slm[tid] = my_reduce_sum * slm[HC3];
                sycl::group_barrier(item.get_group());

                // Phase 1 (SG0): next_pre_mix, post_mix, Sinkhorn comb_mix.
                if (sg_id == 0) {
                    const int lane = sg.get_local_id()[0];

                    if (lane < HC) {
                        float pre_logits = slm[lane] * hc_scale[0] + hc_base[lane];
                        next_pre_mix[tok * HC + lane] = sigmoid(pre_logits) + hc_pre_eps;

                        float post_logits = slm[lane + HC] * hc_scale[1] + hc_base[lane + HC];
                        post_mix[tok * HC + lane] = sigmoid(post_logits) * hc_post_mult_value;
                    }

                    int comb_idx = lane % HC2;
                    float comb_logits = slm[comb_idx + 2 * HC] * hc_scale[2]
                                        + hc_base[comb_idx + 2 * HC];

                    float vmax = comb_logits;
                    #pragma unroll
                    for (int off = 1; off < HC; off <<= 1) {
                        float tmp = sycl::permute_group_by_xor(sg, vmax, off);
                        vmax = sycl::max(vmax, tmp);
                    }
                    float comb_val = sycl::native::exp(comb_logits - vmax);

                    float rsum = comb_val;
                    #pragma unroll
                    for (int off = 1; off < HC; off <<= 1)
                        rsum += sycl::permute_group_by_xor(sg, rsum, off);
                    comb_val *= sycl::native::recip(rsum);
                    comb_val += hc_sinkhorn_eps;

                    #pragma unroll
                    for (int it_sk = 0; it_sk < sinkhorn_repeat; ++it_sk) {
                        float col_sum = comb_val;
                        #pragma unroll
                        for (int off = HC; off < HC2; off <<= 1)
                            col_sum += sycl::permute_group_by_xor(sg, col_sum, off);
                        comb_val *= sycl::native::recip(col_sum + hc_sinkhorn_eps);

                        if (it_sk < sinkhorn_repeat - 1) {
                            float row_sum = comb_val;
                            #pragma unroll
                            for (int off = 1; off < HC; off <<= 1)
                                row_sum += sycl::permute_group_by_xor(sg, row_sum, off);
                            comb_val *= sycl::native::recip(row_sum + hc_sinkhorn_eps);
                        }
                    }

                    if (lane < HC2)
                        comb_mix[tok * HC2 + lane] = comb_val;
                    return;
                }

                // Other subgroups: in-place RMSNorm of the collapsed input,
                // independent of (and concurrent with) the Sinkhorn above.
                if constexpr (HasNormScale) {
                    const int scale_tid = tid - SG_SIZE;
                    float total_sumsq = 0.f;
                    for (int s = 0; s < li_splits; ++s)
                        total_sumsq += li_sqsum[s * num_tokens + tok];
                    const float inv_rms = sycl::native::rsqrt(
                        total_sumsq / static_cast<float>(hidden_size) + norm_eps);

                    for (int k = scale_tid * VEC; k < hidden_size;
                         k += SCALE_THREADS * VEC) {
                        auto* ptr = reinterpret_cast<vec_bf16_t*>(
                            layer_input + tok * hidden_size + k);
                        const vec_bf16_t li = *ptr;
                        const auto weight =
                            *reinterpret_cast<const vec_bf16_t*>(norm_weight + k);
                        vec_bf16_t out;
                        #pragma unroll
                        for (int v = 0; v < VEC; ++v) {
                            out.val[v] = static_cast<bf16>(
                                static_cast<float>(li.val[v]) * inv_rms *
                                static_cast<float>(weight.val[v]));
                        }
                        *ptr = out;
                    }
                }
            }
        };
        deepklox::nd_launch<MhcDelayedStage2<GrfSize, WgThreads, HasNormScale>>(
            q, sycl::nd_range<1>(global, local),
            Kernel{ws_c, ws_sqr, n_splits, M_padded, K, hc_scale, hc_base,
                   post_mix, comb_mix, next_pre_mix, num_tokens, rms_eps,
                   hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value,
                   sinkhorn_repeat, li_sqsum, li_splits, norm_weight,
                   layer_input, hidden_size, norm_eps});
}

// ===========================================================================
// Large-M Stage 2: one subgroup per token, TokensPerWg tokens per workgroup.
//
// The per-token work (25 split reductions + a serial Sinkhorn chain) is tiny,
// so a workgroup per token leaves most subgroups idle and pays WG barriers.
// Here each subgroup handles one token independently; lane l owns comb entry l
// (SG_SIZE == HC2).
//
// Split partials are loaded with lane = split: each lane reads its contiguous
// 24-float row with 8-wide vector loads (all splits in flight at once) into a
// per-subgroup SLM tile, then lane c sums column c over s = 0..NSplits-1 in
// order. Summation order and formulas match launch_delayed_stage2, so outputs
// are bitwise identical.
// ===========================================================================
template <int GrfSize, int TokensPerWg, int NSplits>
void launch_delayed_stage2_sg_per_token(
    sycl::queue& q,
    const float* ws_c,          // [NSplits * M_padded, HC3]
    const float* ws_sqr,        // [NSplits * M_padded]
    int M_padded, int K,
    const float* hc_scale,
    const float* hc_base,
    float* post_mix,            // [N, HC]
    float* comb_mix,            // [N, HC2]
    float* next_pre_mix,        // [N, HC]
    int num_tokens,
    float rms_eps,
    float hc_pre_eps, float hc_sinkhorn_eps,
    float hc_post_mult_value, int sinkhorn_repeat) {
    static constexpr int SG_SIZE = 16;
    static_assert(SG_SIZE == HC2, "one lane per comb entry");
    static constexpr int LOAD_VEC = 8;
    static_assert(HC3 % LOAD_VEC == 0, "mix row must split into vector loads");
    static constexpr int ROW_VECS = HC3 / LOAD_VEC;
    // Mixes [0, SG_SIZE) are reduced into `lo`; mixes [SG_SIZE, HC3) and the
    // residual sqrsum (column HC3) into `hi` lanes [0, HI_COLS).
    static constexpr int HI_COLS = HC3_PLUS1 - SG_SIZE;
    static_assert(HI_COLS <= SG_SIZE, "hi vector must hold the remaining columns");
    static constexpr int COMB_OFF = 2 * HC;
    static constexpr int WG_THREADS = TokensPerWg * SG_SIZE;
    static constexpr int SG_TILE = NSplits * HC3_PLUS1;

    const int num_wgs = (num_tokens + TokensPerWg - 1) / TokensPerWg;
    sycl::range<1> global(static_cast<size_t>(num_wgs) * WG_THREADS);
    sycl::range<1> local(WG_THREADS);

    namespace syclex = sycl::ext::oneapi::experimental;
    namespace intelex = sycl::ext::intel::experimental;

        using vec_f32_t = aligned_vec<float, LOAD_VEC>;
        // Per-subgroup [NSplits][HC3 + 1] tile of split partials.
        static constexpr int SLM_SIZE = TokensPerWg * SG_TILE;

        struct Kernel {
            const float* ws_c;
            const float* ws_sqr;
            int M_padded;
            int K;
            const float* hc_scale;
            const float* hc_base;
            float* post_mix;
            float* comb_mix;
            float* next_pre_mix;
            int num_tokens;
            float rms_eps;
            float hc_pre_eps;
            float hc_sinkhorn_eps;
            float hc_post_mult_value;
            int sinkhorn_repeat;

            auto get(syclex::properties_tag) const {
                return syclex::properties{
                    syclex::sub_group_size<SG_SIZE>,
                    DEEPKLOX_GRF_PROP(GrfSize),
                    syclex::work_group_scratch_size(
                        SLM_SIZE * sizeof(float))};
            }

            void operator()(sycl::nd_item<1> item) const {
                float* slm = deepklox::scratch_ptr<float>();
                auto sg = item.get_sub_group();
                const int lane = sg.get_local_id()[0];
                const int sg_id = sg.get_group_id()[0];
                const int tok = item.get_group(0) * TokensPerWg + sg_id;
                if (tok >= num_tokens)
                    return;  // uniform per subgroup

                const int tile = sg_id * SG_TILE;

                #pragma unroll
                for (int s = lane; s < NSplits; s += SG_SIZE) {
                    const int64_t row = s * M_padded + tok;
                    const vec_f32_t* src =
                        reinterpret_cast<const vec_f32_t*>(ws_c + row * HC3);
                    vec_f32_t chunk[ROW_VECS];
                    #pragma unroll
                    for (int v = 0; v < ROW_VECS; ++v)
                        chunk[v] = src[v];
                    const float sqr = ws_sqr[row];
                    const int dst = tile + s * HC3_PLUS1;
                    #pragma unroll
                    for (int v = 0; v < ROW_VECS; ++v)
                        #pragma unroll
                        for (int e = 0; e < LOAD_VEC; ++e)
                            slm[dst + v * LOAD_VEC + e] = chunk[v].val[e];
                    slm[dst + HC3] = sqr;
                }
                sycl::group_barrier(sg);

                float lo = 0.f;
                float hi = 0.f;
                #pragma unroll
                for (int s = 0; s < NSplits; ++s) {
                    lo += slm[tile + s * HC3_PLUS1 + lane];
                    if (lane < HI_COLS)
                        hi += slm[tile + s * HC3_PLUS1 + SG_SIZE + lane];
                }
                // Column HC3 (sqrsum) lives in hi lane HC3 - SG_SIZE.
                const float sqrsum = sycl::group_broadcast(sg, hi, HC3 - SG_SIZE);
                const float rms = sycl::native::rsqrt(
                    sqrsum / static_cast<float>(K) + rms_eps);
                lo *= rms;
                hi *= rms;

                // mix[HC + lane] for the post logits (lanes < HC).
                const float post_raw =
                    sycl::select_from_group(sg, lo, (lane + HC) % SG_SIZE);
                // mix[COMB_OFF + lane]: from lo for lane < SG_SIZE - COMB_OFF,
                // otherwise from hi lane (COMB_OFF + lane - SG_SIZE).
                const int comb_src = (lane + COMB_OFF) % SG_SIZE;
                const float comb_lo = sycl::select_from_group(sg, lo, comb_src);
                const float comb_hi = sycl::select_from_group(sg, hi, comb_src);
                const float comb_raw =
                    lane < SG_SIZE - COMB_OFF ? comb_lo : comb_hi;

                if (lane < HC) {
                    float pre_logits = lo * hc_scale[0] + hc_base[lane];
                    next_pre_mix[tok * HC + lane] = sigmoid(pre_logits) + hc_pre_eps;

                    float post_logits = post_raw * hc_scale[1] + hc_base[lane + HC];
                    post_mix[tok * HC + lane] = sigmoid(post_logits) * hc_post_mult_value;
                }

                float comb_logits = comb_raw * hc_scale[2] + hc_base[lane + COMB_OFF];

                float vmax = comb_logits;
                #pragma unroll
                for (int off = 1; off < HC; off <<= 1) {
                    float tmp = sycl::permute_group_by_xor(sg, vmax, off);
                    vmax = sycl::max(vmax, tmp);
                }
                float comb_val = sycl::native::exp(comb_logits - vmax);

                float rsum = comb_val;
                #pragma unroll
                for (int off = 1; off < HC; off <<= 1)
                    rsum += sycl::permute_group_by_xor(sg, rsum, off);
                comb_val *= sycl::native::recip(rsum);
                comb_val += hc_sinkhorn_eps;

                #pragma unroll
                for (int it_sk = 0; it_sk < sinkhorn_repeat; ++it_sk) {
                    float col_sum = comb_val;
                    #pragma unroll
                    for (int off = HC; off < HC2; off <<= 1)
                        col_sum += sycl::permute_group_by_xor(sg, col_sum, off);
                    comb_val *= sycl::native::recip(col_sum + hc_sinkhorn_eps);

                    if (it_sk < sinkhorn_repeat - 1) {
                        float row_sum = comb_val;
                        #pragma unroll
                        for (int off = 1; off < HC; off <<= 1)
                            row_sum += sycl::permute_group_by_xor(sg, row_sum, off);
                        comb_val *= sycl::native::recip(row_sum + hc_sinkhorn_eps);
                    }
                }

                comb_mix[tok * HC2 + lane] = comb_val;
            }
        };
        deepklox::nd_launch<MhcDelayedStage2SgPerToken<GrfSize, TokensPerWg, NSplits>>(
            q, sycl::nd_range<1>(global, local),
            Kernel{ws_c, ws_sqr, M_padded, K, hc_scale, hc_base, post_mix,
                   comb_mix, next_pre_mix, num_tokens, rms_eps, hc_pre_eps,
                   hc_sinkhorn_eps, hc_post_mult_value, sinkhorn_repeat});
}

struct DelayedFusedArgs {
    const float* comb_res_mix;
    const bf16* residual;
    const float* post_layer_mix;
    const bf16* x;
    const at::Tensor* fn;
    const float* hc_scale;
    const float* hc_base;
    const float* pre_mix_in;
    const bf16* norm_weight;
    bf16* residual_cur;
    float* post_mix;
    float* comb_mix;
    bf16* layer_input;
    float* next_pre_mix;
    int M;
    int H;
    float rms_eps;
    float hc_pre_eps;
    float hc_sinkhorn_eps;
    float hc_post_mult_value;
    int sinkhorn_repeat;
    float norm_eps;
};

template <int BlockN, int NSplits, int Vec, bool HasNorm>
void run_delayed_small(sycl::queue& queue, const DelayedFusedArgs& a) {
    static constexpr int STAGE1_GRF = 128;
    static constexpr int STAGE2_GRF = 128;
    // SG0 runs Sinkhorn; with norm, 15 more subgroups rescale layer_input.
    static constexpr int STAGE2_WG = HasNorm ? 256 : 32;

    auto opts_f32 = a.fn->options().dtype(at::kFloat);
    auto raw_mixes = at::empty({NSplits * a.M, HC3}, opts_f32);
    auto sqrsum = at::empty({NSplits * a.M}, opts_f32);
    at::Tensor li_sqsum;
    if constexpr (HasNorm)
        li_sqsum = at::empty({NSplits * a.M}, opts_f32);
    float* li_sqsum_ptr = HasNorm ? li_sqsum.data_ptr<float>() : nullptr;

    launch_delayed_small_stage1<STAGE1_GRF, BlockN, NSplits, Vec, 16, 256, HasNorm>(
        queue, a.comb_res_mix, a.residual, a.post_layer_mix, a.x,
        a.fn->data_ptr<float>(), a.pre_mix_in,
        a.residual_cur, a.layer_input,
        raw_mixes.data_ptr<float>(), sqrsum.data_ptr<float>(), li_sqsum_ptr,
        a.M, a.H);

    launch_delayed_stage2<STAGE2_GRF, STAGE2_WG, HasNorm>(
        queue, raw_mixes.data_ptr<float>(), sqrsum.data_ptr<float>(),
        NSplits, a.M, HC * a.H,
        a.hc_scale, a.hc_base, a.post_mix, a.comb_mix, a.next_pre_mix,
        a.M, a.rms_eps, a.hc_pre_eps, a.hc_sinkhorn_eps,
        a.hc_post_mult_value, a.sinkhorn_repeat,
        li_sqsum_ptr, NSplits, a.norm_weight, a.layer_input, a.H, a.norm_eps);
}

template <bool HasNorm>
void run_delayed_large(sycl::queue& queue, const DelayedFusedArgs& a) {
    static constexpr int POST_GRF = 256;
    static constexpr int STAGE2_GRF = 128;
    static constexpr int STAGE2_TOKENS_PER_WG = 8;

    launch_delayed_post_collapse<POST_GRF, HasNorm>(
        queue, a.comb_res_mix, a.residual, a.post_layer_mix, a.x, a.pre_mix_in,
        a.norm_weight, a.norm_eps, a.residual_cur, a.layer_input, a.M, a.H);

    auto [n_splits, M_padded, K_val, N_g] = mhc_pre_splitk_params(a.M, a.H);
    auto opts_f32 = a.fn->options().dtype(at::kFloat);
    auto workspace_c = at::empty({n_splits * M_padded, N_g}, opts_f32);
    auto workspace_sqr = at::empty({n_splits * M_padded}, opts_f32);

    launch_mhc_pre_splitk_gemm<128, 256, 512>(
        queue, a.residual_cur, *a.fn,
        workspace_c.data_ptr<float>(), workspace_sqr.data_ptr<float>(),
        a.M, a.H, n_splits, M_padded, MhcPrePolicy::gemm_algo);

    static constexpr int STAGE2_SPLITS = MhcPrePolicy::gemm_default_n_splits;
    TORCH_CHECK(n_splits == STAGE2_SPLITS,
                "mhc_fused_post_pre_delayed: unexpected split-K count");
    launch_delayed_stage2_sg_per_token<STAGE2_GRF, STAGE2_TOKENS_PER_WG, STAGE2_SPLITS>(
        queue, workspace_c.data_ptr<float>(), workspace_sqr.data_ptr<float>(),
        M_padded, K_val,
        a.hc_scale, a.hc_base, a.post_mix, a.comb_mix, a.next_pre_mix,
        a.M, a.rms_eps, a.hc_pre_eps, a.hc_sinkhorn_eps,
        a.hc_post_mult_value, a.sinkhorn_repeat);
}

template <bool HasNorm>
void run_delayed_xe3p(sycl::queue& queue, const DelayedFusedArgs& a) {
    if (a.M < DISPATCH_THRESHOLD) {
        if (a.M < 8 && a.H % (8 * 8) == 0)
            run_delayed_small<4, 8, 2, HasNorm>(queue, a);
        else
            run_delayed_small<4, 1, 8, HasNorm>(queue, a);
    } else {
        run_delayed_large<HasNorm>(queue, a);
    }
}

}  // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
mhc_fused_post_pre_delayed(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& post_layer_mix,
    const at::Tensor& comb_res_mix,
    const at::Tensor& fn,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    double rms_eps,
    double hc_pre_eps,
    double hc_sinkhorn_eps,
    double hc_post_mult_value,
    int64_t sinkhorn_repeat,
    const c10::optional<at::Tensor>& pre_mix,
    const c10::optional<at::Tensor>& norm_weight,
    double norm_eps) {
    constexpr const char* op = "mhc_fused_post_pre_delayed";
    deepklox::mhc::check_hc_inputs(
        residual, {&x, &post_layer_mix, &comb_res_mix, &fn, &hc_scale, &hc_base},
        hc_scale, hc_base);
    const at::DeviceGuard device_guard(residual.device());
    TORCH_CHECK(!norm_weight.has_value() || !norm_weight->defined() ||
                    norm_weight->device() == residual.device(),
                "norm_weight must be on the same XPU device as input");
    TORCH_CHECK(x.is_xpu() && residual.is_xpu() && post_layer_mix.is_xpu() &&
                    comb_res_mix.is_xpu() && fn.is_xpu() && hc_scale.is_xpu() &&
                    hc_base.is_xpu(),
                op, ": tensors must be on XPU");
    TORCH_CHECK(residual.scalar_type() == at::kBFloat16, op, ": residual must be bfloat16");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16, op, ": x must be bfloat16");
    TORCH_CHECK(post_layer_mix.scalar_type() == at::kFloat, op, ": post_layer_mix must be float32");
    TORCH_CHECK(comb_res_mix.scalar_type() == at::kFloat, op, ": comb_res_mix must be float32");
    TORCH_CHECK(fn.scalar_type() == at::kFloat, op, ": fn must be float32");
    TORCH_CHECK(hc_scale.scalar_type() == at::kFloat, op, ": hc_scale must be float32");
    TORCH_CHECK(hc_base.scalar_type() == at::kFloat, op, ": hc_base must be float32");

    auto residual_c = residual.contiguous();
    auto x_c = x.contiguous();
    auto a_c = comb_res_mix.contiguous();
    auto c_c = post_layer_mix.squeeze(-1).contiguous();
    auto fn_c = fn.contiguous();

    TORCH_CHECK(residual_c.dim() == 3, op, ": residual must be [N, HC, H]");
    TORCH_CHECK(x_c.dim() == 2, op, ": x must be [N, H]");
    TORCH_CHECK(c_c.dim() == 2, op, ": post_layer_mix must be [N, HC] or [N, HC, 1]");
    TORCH_CHECK(a_c.dim() == 3, op, ": comb_res_mix must be [N, HC, HC]");
    TORCH_CHECK(residual_c.size(0) == x_c.size(0), op, ": batch mismatch");
    TORCH_CHECK(residual_c.size(0) == c_c.size(0), op, ": post_layer_mix batch mismatch");
    TORCH_CHECK(residual_c.size(0) == a_c.size(0), op, ": comb_res_mix batch mismatch");
    TORCH_CHECK(residual_c.size(1) == HC, op, ": residual dim-2 must be HC=4");
    TORCH_CHECK(c_c.size(1) == HC, op, ": post_layer_mix shape mismatch");
    TORCH_CHECK(a_c.size(1) == HC && a_c.size(2) == HC, op, ": comb_res_mix shape mismatch");
    TORCH_CHECK(residual_c.size(2) == x_c.size(1), op, ": hidden size mismatch");

    const int64_t N = residual_c.size(0);
    const int64_t H = residual_c.size(2);
    TORCH_CHECK(H % 8 == 0, op, ": hidden_size must be a multiple of 8");
    TORCH_CHECK(fn_c.size(0) == HC3 && fn_c.size(1) == HC * H, op, ": fn shape mismatch");
    TORCH_CHECK(hc_scale.numel() == 3, op, ": hc_scale must have 3 elements");
    TORCH_CHECK(hc_base.numel() == HC3, op, ": hc_base must have HC3 elements");

    const bf16* norm_weight_ptr = nullptr;
    at::Tensor norm_weight_c;
    if (norm_weight.has_value() && norm_weight->defined()) {
        TORCH_CHECK(norm_weight->is_xpu(), op, ": norm_weight must be on XPU");
        norm_weight_c = norm_weight->contiguous();
        TORCH_CHECK(norm_weight_c.scalar_type() == at::kBFloat16,
                    op, ": norm_weight must be bfloat16");
        TORCH_CHECK(norm_weight_c.numel() == H,
                    op, ": norm_weight must have hidden_size elements");
        TORCH_CHECK(H <= FUSED_NORM_MAX_HIDDEN,
                    op, ": fused norm supports hidden_size <= ", FUSED_NORM_MAX_HIDDEN);
        norm_weight_ptr = reinterpret_cast<const bf16*>(norm_weight_c.data_ptr());
    }

    const at::Tensor pre_mix_c = deepklox::mhc::check_delayed_pre_mix(
        op, pre_mix, residual_c, N, HC);

    auto opts_f32 = residual_c.options().dtype(at::kFloat);
    auto opts_bf16 = residual_c.options().dtype(at::kBFloat16);
    auto residual_cur = at::empty_like(residual_c);
    auto post_mix_cur = at::empty({N, HC}, opts_f32);
    auto comb_mix_cur = at::empty({N, HC2}, opts_f32);
    auto layer_input_cur = at::empty({N, H}, opts_bf16);
    auto next_pre_mix = at::empty({N, HC}, opts_f32);

    auto outputs = [&]()
        -> std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> {
        return {residual_cur,
                post_mix_cur.view({N, HC, 1}),
                comb_mix_cur.view({N, HC, HC}),
                layer_input_cur,
                next_pre_mix};
    };
    if (N == 0)
        return outputs();

    const DelayedFusedArgs args{
        a_c.data_ptr<float>(),
        reinterpret_cast<const bf16*>(residual_c.data_ptr()),
        c_c.data_ptr<float>(),
        reinterpret_cast<const bf16*>(x_c.data_ptr()),
        &fn_c,
        hc_scale.data_ptr<float>(),
        hc_base.data_ptr<float>(),
        pre_mix_c.defined() ? pre_mix_c.data_ptr<float>() : nullptr,
        norm_weight_ptr,
        reinterpret_cast<bf16*>(residual_cur.data_ptr()),
        post_mix_cur.data_ptr<float>(),
        comb_mix_cur.data_ptr<float>(),
        reinterpret_cast<bf16*>(layer_input_cur.data_ptr()),
        next_pre_mix.data_ptr<float>(),
        static_cast<int>(N),
        static_cast<int>(H),
        static_cast<float>(rms_eps),
        static_cast<float>(hc_pre_eps),
        static_cast<float>(hc_sinkhorn_eps),
        static_cast<float>(hc_post_mult_value),
        static_cast<int>(sinkhorn_repeat),
        static_cast<float>(norm_eps),
    };

    if (is_xe3p_arch()) {
        auto& queue = deepklox::mhc::getQueue();
        if (norm_weight_ptr != nullptr)
            run_delayed_xe3p<true>(queue, args);
        else
            run_delayed_xe3p<false>(queue, args);
    } else {
        TORCH_CHECK_NOT_IMPLEMENTED(
            false, op, ": unsupported GPU architecture; only XE3P is supported");
    }

    return outputs();
}
