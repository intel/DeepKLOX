/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// DeepSeek V4 MHC fused post+pre kernel.
//
// Small M: fused post mapping + vector Stage 1, then Stage 2.
// Large M: composed launch_mhc_post_opt + split-K DPAS + fused Stage 2.
//
// Data flow:
//   x[N,H] bf16 + residual[N,HC,H] bf16 + post_layer_mix[N,HC,1] fp32
//      + comb_res_mix[N,HC,HC] fp32
//             |
//             v
//      mhc_post  -->  residual_cur[N,HC,H] bf16
//             |
//             v
//      mhc_pre   -->  post_mix_cur[N,HC,1] fp32
//                      comb_mix_cur[N,HC,HC] fp32
//                      layer_input_cur[N,H] bf16

#include <algorithm>
#include <memory>
#include <cstdlib>

#include <ATen/ATen.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/util/Optional.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>

#include "mhc_common.h"
#include "mhc_pre_policy.h"
#include "../utils.h"
#include "../register_policy.h"
#include "../sycl_launch.h"

using bf16 = sycl::ext::oneapi::bfloat16;
using deepklox::mhc::GemmAlgo;
using deepklox::mhc::MhcPrePolicy;
using deepklox::mhc::aligned_vec;

static constexpr int HC = 4;
static constexpr int DISPATCH_THRESHOLD = 24;

namespace {

template <int GrfSize, int BlockN, int NSplits, int VecSize, int SgSize, int WgSize>
class MhcFusedPostPreStage1Vector;

// Small-M Stage 1 partials (raw_mixes + sqrsum) for up to 8 splits.
static constexpr int MHC_SMALL_MAX_SPLITS = 8;
static constexpr int MHC_SMALL_WS_FLOATS =
    MHC_SMALL_MAX_SPLITS * DISPATCH_THRESHOLD * (HC * (2 + HC) + 1);

}  // namespace

// ---- extern declarations for launch functions (defined in sibling TUs) ----

// from mhc_post.cpp
template <int GrfSize, bool StreamIn = false>
void launch_mhc_post_opt(
    sycl::queue& q,
    const float* comb_res_mix,
    const bf16* residual,
    const float* post_layer_mix,
    const bf16* x,
    bf16* out,
    int N,
    int H);

// from mhc_pre.cpp
extern std::tuple<int, int, int, int> mhc_pre_splitk_params(
    int M, int H);

template <int BSplitGrfSize, int Bf16x2GrfSize, int Tf32GrfSize>
void launch_mhc_pre_splitk_gemm(
    sycl::queue& queue,
    const bf16* residual,
    const at::Tensor& fn,
    float* ws_c,
    float* ws_sqr,
    int M, int H,
    int n_splits, int M_padded,
    GemmAlgo algo,
    const at::Tensor& fn_split);

template <int BSplitGrfSize>
at::Tensor mhc_pre_fn_bf16x2_split(sycl::queue& queue, const at::Tensor& fn);
void check_mhc_fn_split(const c10::optional<at::Tensor>& fn_split,
                        const at::Tensor& fn);

template <int GrfSize, int WgThreads = 256, int SgSize = 16>
void launch_mhc_pre_fused_reduce_stage2(
    sycl::queue& q,
    const float* ws_c,
    const float* ws_sqr,
    const bf16*  residual,
    const float* hc_scale,
    const float* hc_base,
    float*       post_mix,
    float*       comb_mix,
    bf16*        layer_input,
    int num_tokens, int hidden_size,
    int n_splits, int M_padded, int K,
    float rms_eps,
    float hc_pre_eps, float hc_sinkhorn_eps,
    float hc_post_mult_value, int sinkhorn_repeat,
    const bf16* norm_weight, float norm_eps);

template <int GrfSize>
void launch_mhc_pre_stage2(
    sycl::queue& q,
    const float* raw_mixes,
    const float* sqrsum,
    const bf16* residual,
    const float* hc_scale,
    const float* hc_base,
    float* post_mix,
    float* comb_mix,
    bf16* layer_input,
    int num_tokens,
    int hidden_size,
    float rms_eps,
    float hc_pre_eps,
    float hc_sinkhorn_eps,
    float hc_post_mult_value,
    int sinkhorn_repeat,
    const bf16* norm_weight,
    float norm_eps);

template <int GrfSize, int BlockN, int NSplits,
          int VecSize = 8, int SgSize = 16, int WgSize = 256>
void launch_mhc_fused_post_pre_stage1_vector(
    sycl::queue& q,
    const float* comb_res_mix,
    const bf16* residual,
    const float* post_layer_mix,
    const bf16* x,
    const float* fn,
    bf16* residual_cur,
    float* raw_mixes,
    float* sqrsum,
    int N,
    int H) {
    static constexpr int BLOCK_N = BlockN;
    static constexpr int N_SPLITS = NSplits;
    static constexpr int VEC_SIZE = VecSize;
    static constexpr int SG_SIZE = SgSize;
    static constexpr int WG_SIZE = WgSize;
    static_assert(VEC_SIZE == 1 || VEC_SIZE == 2 || VEC_SIZE == 4 || VEC_SIZE == 8,
                  "VEC_SIZE must be 1, 2, 4, or 8");
    static_assert(SG_SIZE == 16 || SG_SIZE == 32,
                  "SG_SIZE must be 16 or 32");
    static_assert(WG_SIZE > 0 && WG_SIZE % SG_SIZE == 0,
                  "WG_SIZE must be a positive multiple of SG_SIZE");
    static_assert(BLOCK_N > 0 && BLOCK_N < SG_SIZE,
                  "BLOCK_N must leave a subgroup lane for sqrsum");
    static constexpr int NUM_SG = WG_SIZE / SG_SIZE;
    static constexpr int HC_MULT3 = HC * (2 + HC);
    static constexpr int NUM_N_BLOCKS = HC_MULT3 / BLOCK_N;
    static constexpr int NUM_REDUCE_VALUES = BLOCK_N + 1;
    static constexpr int NUM_POST_COEFFS = HC + HC * HC;
    static_assert(HC_MULT3 % BLOCK_N == 0);
    static_assert(N_SPLITS > 0);
    static_assert(WG_SIZE >= NUM_POST_COEFFS,
                  "WG_SIZE must cover all post coefficients");
    TORCH_CHECK(H % (N_SPLITS * VEC_SIZE) == 0,
                "mhc_fused_post_pre: hidden_size must be divisible by NSplits * VecSize");

    // Split H rather than flattened HC*H so every workgroup can construct all
    // four post-mapped residual values for one hidden index. Output tiles
    // intentionally recompute this small HC=4 mapping: workgroups cannot
    // synchronize through residual_cur inside a single kernel launch.
    const int h_per_split = H / N_SPLITS;
    sycl::range<1> global(
        static_cast<size_t>(N) * NUM_N_BLOCKS * N_SPLITS * WG_SIZE);
    sycl::range<1> local(WG_SIZE);

    namespace syclex = sycl::ext::oneapi::experimental;

        using vec_bf16_t = aligned_vec<bf16, VEC_SIZE>;
        using vec_f32_t = aligned_vec<float, VEC_SIZE>;
        static constexpr int RED_SCRATCH_SIZE = NUM_REDUCE_VALUES * NUM_SG;
        static constexpr int POST_COEFF_SCRATCH_SIZE = NUM_POST_COEFFS;

        struct Kernel {
            const float* comb_res_mix;
            const bf16* residual;
            const float* post_layer_mix;
            const bf16* x;
            const float* fn;
            bf16* residual_cur;
            float* raw_mixes;
            float* sqrsum;
            int N;
            int H;
            int h_per_split;

            auto get(syclex::properties_tag) const {
                return syclex::properties{
                    syclex::sub_group_size<SG_SIZE>,
                    DEEPKLOX_GRF_PROP(GrfSize),
                    syclex::work_group_scratch_size(
                        (RED_SCRATCH_SIZE + POST_COEFF_SCRATCH_SIZE) * sizeof(float))};
            }

            void operator()(sycl::nd_item<1> item) const {
                float* red_scratch = deepklox::scratch_ptr<float>();
                float* post_coeff_scratch = red_scratch + RED_SCRATCH_SIZE;
                const int wg_id = item.get_group(0);
                const int tid = item.get_local_id(0);
                auto sg = item.get_sub_group();
                const int sg_id = sg.get_group_id()[0];
                const int sg_lane_id = sg.get_local_id()[0];
                const int split_id = wg_id % N_SPLITS;
                const int tile_wg_id = wg_id / N_SPLITS;
                const int block_idx = tile_wg_id % NUM_N_BLOCKS;
                const int64_t token_idx = tile_wg_id / NUM_N_BLOCKS;
                const int h_start = split_id * h_per_split;
                const int h_end = h_start + h_per_split;
                const int k_size = HC * H;

                if (tid < HC) {
                    post_coeff_scratch[tid] =
                        post_layer_mix[token_idx * HC + tid];
                } else if (tid < NUM_POST_COEFFS) {
                    const int coeff_idx = tid - HC;
                    post_coeff_scratch[tid] =
                        comb_res_mix[token_idx * HC * HC + coeff_idx];
                }
                sycl::group_barrier(item.get_group());

                float post_coeff[HC];
                float comb_coeff[HC][HC];
                #pragma unroll
                for (int o = 0; o < HC; ++o) {
                    post_coeff[o] = post_coeff_scratch[o];
                    #pragma unroll
                    for (int i = 0; i < HC; ++i) {
                        comb_coeff[i][o] =
                            post_coeff_scratch[HC + i * HC + o];
                    }
                }

                float local_mixes[BLOCK_N];
                float local_sqrsum = 0.f;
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
                        for (int v = 0; v < VEC_SIZE; ++v) {
                            new_r_fp32[o][v] =
                                post_coeff[o] * float(x_vec.val[v]);
                        }
                    }

                    #pragma unroll
                    for (int i = 0; i < HC; ++i) {
                        auto residual_vec =
                            *reinterpret_cast<const vec_bf16_t*>(
                                residual + (token_idx * HC + i) * H + h_idx);
                        #pragma unroll
                        for (int o = 0; o < HC; ++o) {
                            const float coeff = comb_coeff[i][o];
                            #pragma unroll
                            for (int v = 0; v < VEC_SIZE; ++v) {
                                new_r_fp32[o][v] +=
                                    coeff * float(residual_vec.val[v]);
                            }
                        }
                    }

                    if (block_idx == 0) {
                        #pragma unroll
                        for (int o = 0; o < HC; ++o) {
                            vec_bf16_t new_r;
                            #pragma unroll
                            for (int v = 0; v < VEC_SIZE; ++v)
                                new_r.val[v] = static_cast<bf16>(new_r_fp32[o][v]);
                            *reinterpret_cast<vec_bf16_t*>(
                                residual_cur + (token_idx * HC + o) * H + h_idx) =
                                new_r;
                        }
                    }

                    if (block_idx == 0) {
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
                }

                #pragma unroll
                for (int j = 0; j < BLOCK_N; ++j) {
                    float sg_mix = sycl::reduce_over_group(
                        sg, local_mixes[j], sycl::plus<float>());
                    if (sg_lane_id == 0) {
                        red_scratch[sg_id * NUM_REDUCE_VALUES + (j + 1)] =
                            sg_mix;
                    }
                }
                sycl::group_barrier(item.get_group());

                if (sg_id == 0 && sg_lane_id < BLOCK_N) {
                    float sum = 0.f;
                    #pragma unroll
                    for (int sg_idx = 0; sg_idx < NUM_SG; ++sg_idx) {
                        sum += red_scratch[
                            sg_idx * NUM_REDUCE_VALUES + (sg_lane_id + 1)];
                    }
                    raw_mixes[(split_id * N + token_idx) * HC_MULT3
                               + block_idx * BLOCK_N + sg_lane_id] = sum;
                }

                if (block_idx == 0 && sg_id == 0 && sg_lane_id == BLOCK_N) {
                    float sum = 0.f;
                    #pragma unroll
                    for (int sg_idx = 0; sg_idx < NUM_SG; ++sg_idx)
                        sum += red_scratch[sg_idx * NUM_REDUCE_VALUES];
                    sqrsum[split_id * N + token_idx] = sum;
                }
            }
        };
        deepklox::nd_launch<MhcFusedPostPreStage1Vector<
            GrfSize, BlockN, NSplits, VecSize, SgSize, WgSize>>(
            q, sycl::nd_range<1>(global, local),
            Kernel{comb_res_mix, residual, post_layer_mix, x, fn, residual_cur,
                   raw_mixes, sqrsum, N, H, h_per_split});
}

// ---- fused op implementation ----

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
mhc_fused_post_pre(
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
    const c10::optional<at::Tensor>& norm_weight,
    double norm_eps,
    const c10::optional<at::Tensor>& fn_split) {

    TORCH_CHECK(x.is_xpu() && residual.is_xpu() && post_layer_mix.is_xpu() && comb_res_mix.is_xpu()
                    && fn.is_xpu() && hc_scale.is_xpu() && hc_base.is_xpu(),
                "mhc_fused_post_pre: tensors must be on XPU");
    TORCH_CHECK(residual.scalar_type() == at::kBFloat16, "residual must be bfloat16");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16, "x must be bfloat16");
    TORCH_CHECK(post_layer_mix.scalar_type() == at::kFloat, "post_layer_mix must be float32");
    TORCH_CHECK(comb_res_mix.scalar_type() == at::kFloat, "comb_res_mix must be float32");
    TORCH_CHECK(fn.scalar_type() == at::kFloat, "fn must be float32");
    TORCH_CHECK(hc_scale.scalar_type() == at::kFloat, "hc_scale must be float32");
    TORCH_CHECK(hc_base.scalar_type() == at::kFloat, "hc_base must be float32");

    auto residual_c = residual.contiguous();
    auto x_c = x.contiguous();
    auto a_c = comb_res_mix.contiguous();
    auto c_c = post_layer_mix.contiguous();
    auto fn_c = fn.contiguous();

    TORCH_CHECK(residual_c.dim() == 3, "mhc_fused_post_pre: residual must be [N, HC, H]");
    TORCH_CHECK(x_c.dim() == 2, "mhc_fused_post_pre: x must be [N, H]");
    TORCH_CHECK(c_c.dim() == 2 || (c_c.dim() == 3 && c_c.size(2) == 1),
                "mhc_fused_post_pre: post_layer_mix must be [N, HC] or [N, HC, 1]");
    TORCH_CHECK(a_c.dim() == 3, "mhc_fused_post_pre: comb_res_mix must be [N, HC, HC]");
    TORCH_CHECK(residual_c.size(0) == x_c.size(0), "mhc_fused_post_pre: batch mismatch");
    TORCH_CHECK(residual_c.size(0) == c_c.size(0), "mhc_fused_post_pre: post_layer_mix batch mismatch");
    TORCH_CHECK(residual_c.size(0) == a_c.size(0), "mhc_fused_post_pre: comb_res_mix batch mismatch");
    TORCH_CHECK(residual_c.size(1) == HC, "mhc_fused_post_pre: residual dim-2 must be HC=4");
    TORCH_CHECK(c_c.size(1) == HC, "mhc_fused_post_pre: post_layer_mix shape mismatch");
    TORCH_CHECK(a_c.size(1) == HC && a_c.size(2) == HC, "mhc_fused_post_pre: comb_res_mix shape mismatch");
    TORCH_CHECK(residual_c.size(2) == x_c.size(1), "mhc_fused_post_pre: hidden size mismatch");

    const int64_t N = residual_c.size(0);
    const int64_t H = residual_c.size(2);
    TORCH_CHECK(H > 0 && H % 8 == 0, "mhc_fused_post_pre: hidden_size must be a positive multiple of 8 for vectorized loads/stores");
    const int64_t HC2 = HC * HC;
    const int64_t HC3 = HC * 2 + HC2;
    TORCH_CHECK(fn_c.size(0) == HC3 && fn_c.size(1) == HC * H, "mhc_fused_post_pre: fn shape mismatch");
    check_mhc_fn_split(fn_split, fn_c);
    deepklox::mhc::check_hc_inputs(
        residual, {&x, &post_layer_mix, &comb_res_mix, &fn, &hc_scale, &hc_base},
        hc_scale, hc_base);
    const at::DeviceGuard device_guard(residual.device());
    TORCH_CHECK(!norm_weight.has_value() || !norm_weight->defined() ||
                    norm_weight->device() == residual.device(),
                "norm_weight must be on the same XPU device as input");
    TORCH_CHECK(hc_scale.numel() == 3, "mhc_fused_post_pre: hc_scale must have 3 elements");
    TORCH_CHECK(hc_base.numel() == HC3, "mhc_fused_post_pre: hc_base must have HC3 elements");

    const bf16* norm_weight_ptr = nullptr;
    at::Tensor norm_weight_c;
    if (norm_weight.has_value() && norm_weight->defined()) {
        TORCH_CHECK(norm_weight->is_xpu(),
                    "mhc_fused_post_pre: norm_weight must be on XPU");
        norm_weight_c = norm_weight->contiguous();
        TORCH_CHECK(norm_weight_c.scalar_type() == at::kBFloat16,
                    "mhc_fused_post_pre: norm_weight must be bfloat16");
        TORCH_CHECK(norm_weight_c.numel() == H,
                    "mhc_fused_post_pre: norm_weight must have hidden_size elements");
        TORCH_CHECK(H <= 7168,
                "mhc_fused_post_pre: fused norm supports hidden_size <= 7168");
        norm_weight_ptr = reinterpret_cast<const bf16*>(norm_weight_c.data_ptr());
    }
    const int M = static_cast<int>(N);
    const int K = static_cast<int>(HC * H);
    const int N_gemm = static_cast<int>(HC3);

    auto opts_f32 = residual_c.options().dtype(at::kFloat);
    auto opts_bf16 = residual_c.options().dtype(at::kBFloat16);

    auto residual_cur = at::empty_like(residual_c);
    auto post_mix_cur = at::empty({N, HC, 1}, opts_f32);
    auto comb_mix_cur = at::empty({N, HC, HC}, opts_f32);
    auto layer_input_cur = at::empty({N, H}, opts_bf16);

    if (N == 0) {
        return {residual_cur, post_mix_cur, comb_mix_cur, layer_input_cur};
    }

    auto& queue = deepklox::mhc::getQueue();

#define RUN_MHC_FUSED_POST(GRF_SIZE, STREAM_IN)                                         \
    launch_mhc_post_opt<GRF_SIZE, STREAM_IN>(                                           \
        queue,                                                                          \
        a_c.data_ptr<float>() + chunk_start * HC2,                                      \
        reinterpret_cast<const bf16*>(residual_c.data_ptr()) + chunk_start * HC * H,   \
        c_c.data_ptr<float>() + chunk_start * HC,                                       \
        reinterpret_cast<const bf16*>(x_c.data_ptr()) + chunk_start * H,               \
        chunk_residual_cur,                                                             \
        chunk_m,                                                                        \
        static_cast<int>(H))

#define RUN_MHC_FUSED_PRE_SMALL(                                                      \
    STAGE1_GRF_SIZE, STAGE2_GRF_SIZE, TILE_N, N_SPLITS, VEC, SG, WG)                  \
    do {                                                                               \
        static_assert(N_SPLITS <= MHC_SMALL_MAX_SPLITS);                               \
        auto small_ws = at::empty({MHC_SMALL_WS_FLOATS},                              \
                                  x_c.options().dtype(at::kFloat));                    \
        float* raw_mixes_ptr = small_ws.data_ptr<float>();                             \
        float* sqrsum_ptr = raw_mixes_ptr + N_SPLITS * M * N_gemm;                     \
        launch_mhc_fused_post_pre_stage1_vector<                                      \
            STAGE1_GRF_SIZE, TILE_N, N_SPLITS, VEC, SG, WG>(                            \
            queue,                                                                      \
            a_c.data_ptr<float>(),                                                      \
            reinterpret_cast<const bf16*>(residual_c.data_ptr()),                     \
            c_c.data_ptr<float>(),                                                      \
            reinterpret_cast<const bf16*>(x_c.data_ptr()),                            \
            fn_c.data_ptr<float>(),                                                     \
            reinterpret_cast<bf16*>(residual_cur.data_ptr()),                          \
            raw_mixes_ptr,                                                              \
            sqrsum_ptr,                                                                 \
            M,                                                                          \
            static_cast<int>(H));                                                       \
                                                                                       \
        if constexpr (N_SPLITS == 1) {                                                  \
            launch_mhc_pre_stage2<STAGE2_GRF_SIZE>(                                    \
                queue, raw_mixes_ptr, sqrsum_ptr,           \
                reinterpret_cast<const bf16*>(residual_cur.data_ptr()),                \
                hc_scale.data_ptr<float>(), hc_base.data_ptr<float>(),                  \
                post_mix_cur.data_ptr<float>(), comb_mix_cur.data_ptr<float>(),         \
                reinterpret_cast<bf16*>(layer_input_cur.data_ptr()),                   \
                M, static_cast<int>(H), static_cast<float>(rms_eps),                    \
                static_cast<float>(hc_pre_eps),                                         \
                static_cast<float>(hc_sinkhorn_eps),                                    \
                static_cast<float>(hc_post_mult_value),                                 \
                static_cast<int>(sinkhorn_repeat),                                      \
                norm_weight_ptr, static_cast<float>(norm_eps));                         \
        } else if (STAGE2_GRF_SIZE == 128 && is_xe3p_arch()) {                          \
            launch_mhc_pre_fused_reduce_stage2<128, 128>(                              \
                queue, raw_mixes_ptr, sqrsum_ptr,           \
                reinterpret_cast<const bf16*>(residual_cur.data_ptr()),                \
                hc_scale.data_ptr<float>(), hc_base.data_ptr<float>(),                  \
                post_mix_cur.data_ptr<float>(), comb_mix_cur.data_ptr<float>(),         \
                reinterpret_cast<bf16*>(layer_input_cur.data_ptr()),                   \
                M, static_cast<int>(H), N_SPLITS, M, K,                                \
                static_cast<float>(rms_eps), static_cast<float>(hc_pre_eps),            \
                static_cast<float>(hc_sinkhorn_eps),                                    \
                static_cast<float>(hc_post_mult_value),                                 \
                static_cast<int>(sinkhorn_repeat),                                      \
                norm_weight_ptr, static_cast<float>(norm_eps));                         \
        } else {                                                                        \
            launch_mhc_pre_fused_reduce_stage2<STAGE2_GRF_SIZE>(                       \
                queue, raw_mixes_ptr, sqrsum_ptr,           \
                reinterpret_cast<const bf16*>(residual_cur.data_ptr()),                \
                hc_scale.data_ptr<float>(), hc_base.data_ptr<float>(),                  \
                post_mix_cur.data_ptr<float>(), comb_mix_cur.data_ptr<float>(),         \
                reinterpret_cast<bf16*>(layer_input_cur.data_ptr()),                   \
                M, static_cast<int>(H), N_SPLITS, M, K,                                \
                static_cast<float>(rms_eps), static_cast<float>(hc_pre_eps),            \
                static_cast<float>(hc_sinkhorn_eps),                                    \
                static_cast<float>(hc_post_mult_value),                                 \
                static_cast<int>(sinkhorn_repeat),                                      \
                norm_weight_ptr, static_cast<float>(norm_eps));                         \
        }                                                                               \
    } while (0)

#define RUN_MHC_FUSED_PRE_LARGE(                                                       \
    B_SPLIT_GRF_SIZE, BF16X2_GRF_SIZE, TF32_GRF_SIZE, REDUCE_GRF_SIZE, REDUCE_WG_SIZE, \
    ...)                                                                               \
    do {                                                                               \
        launch_mhc_pre_splitk_gemm<                                                     \
            B_SPLIT_GRF_SIZE, BF16X2_GRF_SIZE, TF32_GRF_SIZE>(                         \
            queue, chunk_residual_cur, fn_c,                                            \
            workspace_c.data_ptr<float>(), workspace_sqr.data_ptr<float>(),            \
            chunk_m, static_cast<int>(H), n_splits, M_padded,                          \
            MhcPrePolicy::gemm_algo, fn_split_t);                                         \
                                                                                       \
        launch_mhc_pre_fused_reduce_stage2<REDUCE_GRF_SIZE, REDUCE_WG_SIZE __VA_ARGS__>( \
            queue,                                                                      \
            workspace_c.data_ptr<float>(),                                              \
            workspace_sqr.data_ptr<float>(),                                            \
            chunk_residual_cur,                                                         \
            hc_scale.data_ptr<float>(),                                                 \
            hc_base.data_ptr<float>(),                                                  \
            post_mix_cur.data_ptr<float>() + chunk_start * HC,                          \
            comb_mix_cur.data_ptr<float>() + chunk_start * HC2,                         \
            reinterpret_cast<bf16*>(layer_input_cur.data_ptr()) + chunk_start * H,     \
            chunk_m, static_cast<int>(H),                                               \
            n_splits, M_padded, K_val,                                                  \
            static_cast<float>(rms_eps),                                                \
            static_cast<float>(hc_pre_eps),                                             \
            static_cast<float>(hc_sinkhorn_eps),                                        \
            static_cast<float>(hc_post_mult_value),                                     \
            static_cast<int>(sinkhorn_repeat),                                          \
            norm_weight_ptr, static_cast<float>(norm_eps));                             \
    } while (0)

    // ---- Small M: fused post mapping + vector Stage 1 ----
    // On Xe3P, split Stage 1 uses the WG128 Stage 2, which overlaps Sinkhorn
    // with layer_input.
    if (N < DISPATCH_THRESHOLD) {
        if (is_xe3p_arch()) {
            if (M < 8 && H % (8 * 8) == 0)
                RUN_MHC_FUSED_PRE_SMALL(128, 128, 4, 8, 2, 16, 256);
            else
                RUN_MHC_FUSED_PRE_SMALL(128, 128, 4, 1, 8, 16, 256);
        } else {
            TORCH_CHECK(false, "mhc_fused_post_pre: unsupported GPU architecture for small-M mhc_pre dispatch");
        }
    } else {
        // --- Large M: post → Split-K DPAS → Fused Reduce+Stage2 per chunk ---
        // Chunking lets the GEMM and Stage2 re-read residual_cur from the LLC
        // instead of global memory.
        TORCH_CHECK(is_xe3p_arch(), "mhc_fused_post_pre: unsupported GPU architecture for large-M mhc_pre dispatch");
        // See MhcPrePolicy::fused_chunk_size for the measured thresholds.
        const int chunk_size = MhcPrePolicy::fused_chunk_size(M, H);
        auto [n_splits, M_padded, K_val, N_g] =
            mhc_pre_splitk_params(chunk_size, static_cast<int>(H));
        auto workspace_c   = at::empty({n_splits * M_padded, N_g}, opts_f32);
        auto workspace_sqr = at::empty({n_splits * M_padded}, opts_f32);
        const at::Tensor fn_split_t = MhcPrePolicy::gemm_algo != GemmAlgo::Bf16x2
            ? at::Tensor()
            : fn_split.has_value() ? *fn_split
            : mhc_pre_fn_bf16x2_split<128>(queue, fn_c);

        for (int chunk_start = 0; chunk_start < M; chunk_start += chunk_size) {
            const int chunk_m = std::min(chunk_size, M - chunk_start);
            bf16* chunk_residual_cur =
                reinterpret_cast<bf16*>(residual_cur.data_ptr()) +
                static_cast<int64_t>(chunk_start) * HC * H;
            RUN_MHC_FUSED_POST(256, true);
            // SIMD32 halves the HW threads per Stage2 WG, so twice as many
            // tokens are resident and a 512-token chunk runs in one wave.
            // Up to 256-token chunks everything is resident either way and
            // the SIMD16 Stage2 has the shorter per-token latency chain.
            // Decided per call (chunk_size), so a short tail chunk of a
            // SIMD32 prefill call stays SIMD32.
            if (chunk_size <= 256)
                RUN_MHC_FUSED_PRE_LARGE(128, 256, 512, 128, 128);
            else
                RUN_MHC_FUSED_PRE_LARGE(128, 256, 512, 128, 128, , 32);
        }
    }

#undef RUN_MHC_FUSED_POST
#undef RUN_MHC_FUSED_PRE_SMALL
#undef RUN_MHC_FUSED_PRE_LARGE

    return {residual_cur, post_mix_cur, comb_mix_cur, layer_input_cur};
}
