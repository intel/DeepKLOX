/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// Split-K decode path shared by ihc_pre, ihc_head and ihc_fused_post_pre,
// implemented in ihc_pre.cpp.
//
// The single-launch kernels map one work group onto BLOCK_M tokens, so at small
// token counts a handful of Xe-cores read the whole [NRows, HC*H] fn matrix
// while the rest of the machine idles. This path splits the K loop over `split`
// work groups per token: stage 1 writes per-slice dot products + sqsum into a
// scratch buffer, stage 2 reduces it and takes one H slice of the weighted
// reduction. With the folded RMSNorm stage 2 drops to a single H slice, because
// its sumsq spans all of H; the fn read still gets split, which is the win.

#pragma once

#include <algorithm>

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>

namespace deepklox {
namespace ihc {

using bf16 = sycl::ext::oneapi::bfloat16;

// Kernel shape, shared by both stages and by split_factor().
inline constexpr int kHC = 4;
inline constexpr int kSgSize = 16;
inline constexpr int kWgThreads = 256;
inline constexpr int kVecSize = 8;
inline constexpr int kChunk = kWgThreads * kVecSize;  // elements per WG step

// Work-group budget for the whole launch. Splitting past it stops paying: it
// drops the fn amortization across BLOCK_M and adds a launch. Head reads half
// the fn rows of pre, so it needs twice as many groups to fill the machine.
// Tuned on Xe3P.
inline constexpr int kMaxWgsPre = 64;
inline constexpr int kMaxWgsHead = 128;

// K slices per token; 1 means the caller should stay on its single-launch path.
inline int split_factor(int num_tokens, int hidden_size, int max_wgs) {
    const int k_chunks = std::max(1, kHC * hidden_size / kChunk);
    return std::max(1, std::min(k_chunks, max_wgs / std::max(num_tokens, 1)));
}

// Runs both stages.
//   src        [N, HC, H] residual when Fused, x otherwise
//   xa         [N, H], H_post_in [N, HC], y_out [N, HC, H]: Fused only, and
//              y_out is then also the stage 2 input
//   fn         [NRows, HC*H]
//   H_post_out [N, HC], written only when NRows == 2 * kHC, else pass nullptr
//   out        [N, H]
//   partial    [num_tokens, split, NRows + 1] fp32 scratch
//   rms_weight [H] or nullptr; when given, stage 2 folds RMSNorm into `out`
// `split` must come from split_factor() so that `partial` is sized to match.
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
    const bf16* __restrict rms_weight = nullptr,
    float post_rms_eps = 0.f);

}  // namespace ihc
}  // namespace deepklox
