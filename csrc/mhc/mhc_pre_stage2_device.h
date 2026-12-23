/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// Device-side MHC pre Stage 2 helpers used by the fused reduce+Stage2 kernel.
#pragma once

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>

#include "mhc_common.h"

namespace deepklox {
namespace mhc {
namespace detail {

using stage2_bf16 = sycl::ext::oneapi::bfloat16;

static constexpr int MHC_PRE_FUSED_NORM_MAX_HIDDEN = 7168;

// Same layer_input as mhc_pre_write_layer_input_norm<HC, VEC, 128, SG_SIZE,
// *, true>, for a workgroup wider than 128 threads. The residual collapse is
// spread over every non-SG0 thread; the rounded outputs go to SLM and the
// first 128 threads re-accumulate the sum of squares in the 128-thread order,
// so the result stays bitwise identical to the narrow kernel.
// rounded_slm must hold hidden_size floats.
template <int HC, int VEC, int WG_THREADS, int SG_SIZE, int MAX_TILES>
static inline void mhc_pre_write_layer_input_norm_wide(
    const sycl::nd_item<1>& item,
    const sycl::sub_group& sg,
    const stage2_bf16* residual,
    const stage2_bf16* norm_weight,
    stage2_bf16* layer_input,
    float* norm_red,
    float* rounded_slm,
    const float (&pre_mix)[HC],
    int64_t tok,
    int hidden_size,
    float norm_eps) {
    using vec_bf16_t = aligned_vec<stage2_bf16, VEC>;
    constexpr int REF_THREADS = 128;
    static_assert(WG_THREADS > REF_THREADS && REF_THREADS % SG_SIZE == 0);
    constexpr int STRIDE = (WG_THREADS - SG_SIZE) * VEC;
    constexpr int REF_STRIDE = (REF_THREADS - SG_SIZE) * VEC;
    constexpr int REF_SGS = REF_THREADS / SG_SIZE;

    const int tid = item.get_local_id(0);
    const int sg_id = sg.get_group_id()[0];
    const int lane = sg.get_local_id()[0];
    // SG0 skips the tile loops, as in the narrow kernel.
    const int worker_tid =
        sg_id == 0 ? (hidden_size + VEC - 1) / VEC : tid - SG_SIZE;
    stage2_bf16 stash[MAX_TILES * VEC];

    #pragma unroll
    for (int tile = 0; tile < MAX_TILES; ++tile) {
        const int k = worker_tid * VEC + tile * STRIDE;
        if (k >= hidden_size)
            break;

        float acc[VEC];
        #pragma unroll
        for (int v = 0; v < VEC; ++v)
            acc[v] = 0.f;

        #pragma unroll
        for (int m = 0; m < HC; ++m) {
            auto rv = *reinterpret_cast<const vec_bf16_t*>(
                residual + (tok * HC + m) * hidden_size + k);
            #pragma unroll
            for (int v = 0; v < VEC; ++v)
                acc[v] += pre_mix[m] * float(rv.val[v]);
        }

        #pragma unroll
        for (int v = 0; v < VEC; ++v) {
            const stage2_bf16 value = static_cast<stage2_bf16>(acc[v]);
            stash[tile * VEC + v] = value;
            rounded_slm[k + v] = static_cast<float>(value);
        }
    }
    sycl::group_barrier(item.get_group());

    if (tid < REF_THREADS) {
        float partial_sumsq = 0.f;
        if (sg_id != 0) {
            for (int k = (tid - SG_SIZE) * VEC; k < hidden_size;
                 k += REF_STRIDE) {
                #pragma unroll
                for (int v = 0; v < VEC; ++v) {
                    const float rounded = rounded_slm[k + v];
                    partial_sumsq += rounded * rounded;
                }
            }
        }
        const float sg_sum = sycl::reduce_over_group(
            sg, partial_sumsq, sycl::plus<float>());
        if (lane == 0)
            norm_red[sg_id] = sg_sum;
    }
    sycl::group_barrier(item.get_group());

    float total_sumsq = 0.f;
    #pragma unroll
    for (int i = 0; i < REF_SGS; ++i)
        total_sumsq += norm_red[i];
    const float inv_rms = sycl::native::rsqrt(
        total_sumsq / static_cast<float>(hidden_size) + norm_eps);

    #pragma unroll
    for (int tile = 0; tile < MAX_TILES; ++tile) {
        const int k = worker_tid * VEC + tile * STRIDE;
        if (k >= hidden_size)
            break;
        const auto weight = *reinterpret_cast<const vec_bf16_t*>(norm_weight + k);
        vec_bf16_t output;
        #pragma unroll
        for (int v = 0; v < VEC; ++v) {
            output.val[v] = static_cast<stage2_bf16>(
                static_cast<float>(stash[tile * VEC + v]) * inv_rms *
                static_cast<float>(weight.val[v]));
        }
        *reinterpret_cast<vec_bf16_t*>(layer_input + tok * hidden_size + k) = output;
    }
}

static inline float stage2_sigmoid(float x) {
    return 1.f / (1.f + sycl::native::exp(-x));
}

template <int HC, int VEC, int WG_THREADS, int SG_SIZE, int MAX_TILES,
          bool EXCLUDE_SG0 = false>
static inline void mhc_pre_write_layer_input_norm(
    const sycl::nd_item<1>& item,
    const sycl::sub_group& sg,
    const stage2_bf16* residual,
    const stage2_bf16* norm_weight,
    stage2_bf16* layer_input,
    float* norm_red,
    const float (&pre_mix)[HC],
    int64_t tok,
    int hidden_size,
    float norm_eps) {
    using vec_bf16_t = aligned_vec<stage2_bf16, VEC>;
    constexpr int NUM_SG = WG_THREADS / SG_SIZE;
    constexpr int WORKER_THREADS =
        EXCLUDE_SG0 ? WG_THREADS - SG_SIZE : WG_THREADS;
    constexpr int STRIDE = WORKER_THREADS * VEC;

    const int tid = item.get_local_id(0);
    const int sg_id = sg.get_group_id()[0];
    const int lane = sg.get_local_id()[0];
    // An out-of-range worker index makes SG0 skip both tile loops while it
    // still contributes zero to, and synchronizes at, the norm reduction.
    const int worker_tid = EXCLUDE_SG0 && sg_id == 0
        ? (hidden_size + VEC - 1) / VEC
        : (EXCLUDE_SG0 ? tid - SG_SIZE : tid);
    stage2_bf16 stash[MAX_TILES * VEC];
    float partial_sumsq = 0.f;

    #pragma unroll
    for (int tile = 0; tile < MAX_TILES; ++tile) {
        const int k = worker_tid * VEC + tile * STRIDE;
        if (k >= hidden_size)
            break;

        float acc[VEC];
        #pragma unroll
        for (int v = 0; v < VEC; ++v)
            acc[v] = 0.f;

        #pragma unroll
        for (int m = 0; m < HC; ++m) {
            auto rv = *reinterpret_cast<const vec_bf16_t*>(
                residual + (tok * HC + m) * hidden_size + k);
            #pragma unroll
            for (int v = 0; v < VEC; ++v)
                acc[v] += pre_mix[m] * float(rv.val[v]);
        }

        #pragma unroll
        for (int v = 0; v < VEC; ++v) {
            const stage2_bf16 value = static_cast<stage2_bf16>(acc[v]);
            stash[tile * VEC + v] = value;
            const float rounded = static_cast<float>(value);
            partial_sumsq += rounded * rounded;
        }
    }

    const float sg_sum = sycl::reduce_over_group(
        sg, partial_sumsq, sycl::plus<float>());
    if (lane == 0)
        norm_red[sg_id] = sg_sum;
    sycl::group_barrier(item.get_group());

    float total_sumsq = 0.f;
    #pragma unroll
    for (int i = 0; i < NUM_SG; ++i)
        total_sumsq += norm_red[i];
    const float inv_rms = sycl::native::rsqrt(
        total_sumsq / static_cast<float>(hidden_size) + norm_eps);

    #pragma unroll
    for (int tile = 0; tile < MAX_TILES; ++tile) {
        const int k = worker_tid * VEC + tile * STRIDE;
        if (k >= hidden_size)
            break;
        const auto weight = *reinterpret_cast<const vec_bf16_t*>(norm_weight + k);
        vec_bf16_t output;
        #pragma unroll
        for (int v = 0; v < VEC; ++v) {
            output.val[v] = static_cast<stage2_bf16>(
                static_cast<float>(stash[tile * VEC + v]) * inv_rms *
                static_cast<float>(weight.val[v]));
        }
        *reinterpret_cast<vec_bf16_t*>(layer_input + tok * hidden_size + k) = output;
    }
}

// Stage 2 for one token, executed by one whole workgroup:
//   Phase 0: reduce split-K partial mixes/sqrsum, apply RMS-norm
//   Phase 1: sigmoid + Sinkhorn (SG0 only)
//   Phase 2: layer_input = sum(pre_mix * residual, dim=HC) (+ optional norm)
// slm must hold 25 + max(WG_THREADS, n_splits * 25) floats and norm_red
// WG_THREADS / SG_SIZE.
template <int WG_THREADS, int SG_SIZE = 16>
static inline void mhc_pre_reduce_stage2_token(
    const sycl::nd_item<1>& item,
    float* slm,
    float* norm_red,
    int64_t tok,
    const float* ws_c,          // [n_splits * M_padded, HC3] fp32
    const float* ws_sqr,        // [n_splits * M_padded] fp32
    const stage2_bf16* residual,  // [N, HC, H] bf16
    const float* hc_scale,      // [3]
    const float* hc_base,       // [HC3]
    float* post_mix,            // [N, HC]
    float* comb_mix,            // [N, HC*HC]
    stage2_bf16* layer_input,   // [N, H]
    int hidden_size,
    int n_splits, int M_padded, int K,
    float rms_eps,
    float hc_pre_eps, float hc_sinkhorn_eps,
    float hc_post_mult_value, int sinkhorn_repeat,
    const stage2_bf16* norm_weight, float norm_eps) {
    static constexpr int VEC        = 8;
    static constexpr int HC         = 4;
    static constexpr int HC3        = HC * (2 + HC);   // 24
    static constexpr int HC3_PLUS1  = HC3 + 1;         // 25 (24 mixes + 1 sqrsum)
    static constexpr int COMB_LANES = HC * HC;          // 16
    // WG128 is used by the Xe3P large-token reduce+Stage2 paths (SIMD32 in
    // mhc_fused_post_pre) and by the Xe3P split small-M Stage2 in mhc_fused_post_pre.
    // SIMD32 workgroups wider than 128 (few-token norm path) also overlap,
    // and reproduce the 128-thread reduction orders bitwise; their norm_red
    // must also hold MHC_PRE_FUSED_NORM_MAX_HIDDEN floats.
    static constexpr bool OVERLAP_LAYER_INPUT =
        WG_THREADS == 128 || SG_SIZE == 32;
    static constexpr bool WIDE = OVERLAP_LAYER_INPUT && WG_THREADS > 128;
    static constexpr int LAYER_THREADS =
        OVERLAP_LAYER_INPUT ? WG_THREADS - SG_SIZE : WG_THREADS;
    static constexpr int NORM_MAX_TILES =
        (MHC_PRE_FUSED_NORM_MAX_HIDDEN + LAYER_THREADS * VEC - 1) /
        (LAYER_THREADS * VEC);
    static_assert(WG_THREADS >= HC3_PLUS1 && WG_THREADS % SG_SIZE == 0,
                  "WG_THREADS must cover the 25 reducers and contain full subgroups");
    using vec_bf16_t = aligned_vec<stage2_bf16, VEC>;

    const int tid = item.get_local_id(0);
    auto sg = item.get_sub_group();
    const int sg_id = sg.get_group_id()[0];

    constexpr int REDUCE_BUF_OFF = HC3_PLUS1;

    // Issue the tiny hc_scale/hc_base loads before the split reduction so
    // their latency is off the Sinkhorn critical path.
    float scale_pre = 0.f, scale_post = 0.f, scale_comb = 0.f;
    float base_pre = 0.f, base_post = 0.f, base_comb = 0.f;
    if (sg_id == 0) {
        const int lane = sg.get_local_id()[0];
        scale_pre = hc_scale[0];
        scale_post = hc_scale[1];
        scale_comb = hc_scale[2];
        base_pre = hc_base[lane % HC];
        base_post = hc_base[HC + lane % HC];
        base_comb = hc_base[2 * HC + lane % COMB_LANES];
    }

    if constexpr (OVERLAP_LAYER_INPUT) {
        // Large-token path (~32 splits): thread (g, c) sums column c over
        // splits g, g + GROUPS, ... with coalesced loads, so no thread runs a
        // serial chain over all splits.
        constexpr int COLS = 32;
        constexpr int GROUPS = 128 / COLS;
        static_assert(COLS > HC3, "one column per lane group");
        if (tid < GROUPS * COLS) {
            const int c = tid % COLS;
            const int g = tid / COLS;
            float partial = 0.f;
            if (c <= HC3) {
                for (int s = g; s < n_splits; s += GROUPS)
                    partial += c < HC3 ? ws_c[(s * M_padded + tok) * HC3 + c]
                                       : ws_sqr[s * M_padded + tok];
            }
            slm[REDUCE_BUF_OFF + g * COLS + c] = partial;
        }
        sycl::group_barrier(item.get_group());

        if (tid < HC3) {
            float col = 0.f, sqr = 0.f;
            #pragma unroll
            for (int g = 0; g < GROUPS; ++g) {
                col += slm[REDUCE_BUF_OFF + g * COLS + tid];
                sqr += slm[REDUCE_BUF_OFF + g * COLS + HC3];
            }
            slm[tid] = col * sycl::native::rsqrt(
                sqr / static_cast<float>(K) + rms_eps);
        }
        sycl::group_barrier(item.get_group());
    } else {
        // Phase 0, Step 1: All WG threads load workspace → SLM
        const int total_items = n_splits * HC3_PLUS1;
        for (int i = tid; i < total_items; i += WG_THREADS) {
            int s = i / HC3_PLUS1;
            int c = i % HC3_PLUS1;
            float val;
            if (c < HC3) {
                val = ws_c[(s * M_padded + tok) * HC3 + c];
            } else {
                val = ws_sqr[s * M_padded + tok];
            }
            slm[REDUCE_BUF_OFF + i] = val;
        }
        sycl::group_barrier(item.get_group());

        // Phase 0, Step 2: Reduce across splits + apply RMS-norm
        float my_reduce_sum = 0.f;
        if (tid < HC3_PLUS1) {
            for (int s = 0; s < n_splits; s++) {
                my_reduce_sum += slm[REDUCE_BUF_OFF + s * HC3_PLUS1 + tid];
            }
            if (tid == HC3) {
                // Thread 24: sqrsum → rms_coeff
                slm[HC3] = sycl::native::rsqrt(
                    my_reduce_sum / static_cast<float>(K) + rms_eps);
            }
        }
        sycl::group_barrier(item.get_group());

        if (tid < HC3) {
            slm[tid] = my_reduce_sum * slm[HC3];
        }
        sycl::group_barrier(item.get_group());
    }

    // Phase 1: sigmoid + Sinkhorn (SG0 only)
    if (sg_id == 0) {
        const int lane = sg.get_local_id()[0];

        if (lane < HC) {
            float pre_logits = slm[lane] * scale_pre + base_pre;
            slm[lane] = stage2_sigmoid(pre_logits) + hc_pre_eps;

            float post_logits = slm[lane + HC] * scale_post + base_post;
            post_mix[tok * HC + lane] =
                stage2_sigmoid(post_logits) * hc_post_mult_value;
        }
    }

    if constexpr (OVERLAP_LAYER_INPUT) {
        // Publish pre_mix before splitting work between subgroups.
        // SG0 only reads SLM from here on; layer_input does not depend
        // on comb_mix, so no barrier is needed after Sinkhorn.
        sycl::group_barrier(item.get_group());
    }

    if (sg_id == 0) {
        const int lane = sg.get_local_id()[0];

        int comb_idx = lane % COMB_LANES;
        float comb_logits = slm[comb_idx + 2 * HC] * scale_comb + base_comb;

        float vmax = comb_logits;
        #pragma unroll
        for (int off = 1; off < HC; off <<= 1) {
            float tmp = sycl::permute_group_by_xor(sg, vmax, off);
            vmax = sycl::max(vmax, tmp);
        }
        float comb_val = sycl::native::exp(comb_logits - vmax);

        float rsum = comb_val;
        #pragma unroll
        for (int off = 1; off < HC; off <<= 1) {
            rsum += sycl::permute_group_by_xor(sg, rsum, off);
        }
        comb_val *= sycl::native::recip(rsum);
        comb_val += hc_sinkhorn_eps;

        #pragma unroll
        for (int it_sk = 0; it_sk < sinkhorn_repeat; ++it_sk) {
            float col_sum = comb_val;
            #pragma unroll
            for (int off = HC; off < COMB_LANES; off <<= 1) {
                col_sum += sycl::permute_group_by_xor(sg, col_sum, off);
            }
            comb_val *= sycl::native::recip(col_sum + hc_sinkhorn_eps);

            if (it_sk < sinkhorn_repeat - 1) {
                float row_sum = comb_val;
                #pragma unroll
                for (int off = 1; off < HC; off <<= 1) {
                    row_sum += sycl::permute_group_by_xor(sg, row_sum, off);
                }
                comb_val *= sycl::native::recip(row_sum + hc_sinkhorn_eps);
            }
        }

        if (lane < COMB_LANES) {
            comb_mix[tok * COMB_LANES + lane] = comb_val;
        }
    }

    if constexpr (OVERLAP_LAYER_INPUT) {
        // WG128 published pre_mix above. Without norm, SG0 is done;
        // with norm, it joins the other subgroups at the reduction.
        if (norm_weight == nullptr && sg_id == 0)
            return;
    } else {
        // WG256 must publish pre_mix before all subgroups consume it.
        sycl::group_barrier(item.get_group());
    }

    // Phase 2: layer_input = sum(pre_mix * residual, dim=HC)
    float pre_mix[HC];
    #pragma unroll
    for (int m = 0; m < HC; ++m)
        pre_mix[m] = slm[m];

    if constexpr (WIDE) {
        if (norm_weight != nullptr) {
            mhc_pre_write_layer_input_norm_wide<
                HC, VEC, WG_THREADS, SG_SIZE, NORM_MAX_TILES>(
                item, sg, residual, norm_weight, layer_input, norm_red,
                norm_red + WG_THREADS / SG_SIZE, pre_mix, tok, hidden_size,
                norm_eps);
            return;
        }
    } else if (norm_weight != nullptr) {
        mhc_pre_write_layer_input_norm<
            HC, VEC, WG_THREADS, SG_SIZE, NORM_MAX_TILES,
            OVERLAP_LAYER_INPUT>(
            item, sg, residual, norm_weight, layer_input, norm_red,
            pre_mix, tok, hidden_size, norm_eps);
        return;
    }

    const int layer_tid = OVERLAP_LAYER_INPUT ? tid - SG_SIZE : tid;
    for (int k = layer_tid * VEC; k < hidden_size; k += LAYER_THREADS * VEC) {
        float acc[VEC];
        #pragma unroll
        for (int v = 0; v < VEC; ++v)
            acc[v] = 0.f;

        #pragma unroll
        for (int m = 0; m < HC; ++m) {
            auto rv = *reinterpret_cast<const vec_bf16_t*>(
                residual + (tok * HC + m) * hidden_size + k);
            #pragma unroll
            for (int v = 0; v < VEC; ++v)
                acc[v] += pre_mix[m] * float(rv.val[v]);
        }

        vec_bf16_t ov;
        #pragma unroll
        for (int v = 0; v < VEC; ++v)
            ov.val[v] = static_cast<stage2_bf16>(acc[v]);
        *reinterpret_cast<vec_bf16_t*>(layer_input + tok * hidden_size + k) = ov;
    }
}

}  // namespace detail
}  // namespace mhc
}  // namespace deepklox
