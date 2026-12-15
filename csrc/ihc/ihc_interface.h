/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// iHC (identity Hyper-Connections) interface declarations for deepklox.
//
// These functions are implemented in ihc_pre.cpp, ihc_post.cpp,
// ihc_head.cpp, and ihc_fused_post_pre.cpp.
//
// Unlike MHC, iHC has NO comb matrix and NO Sinkhorn normalization:
//   - pre projects to 2*HC gate logits (HC pre-gates + HC post-gates)
//   - post is a per-channel FMA: y[n,i,:] = H_post[n,i] * x[n,:] + residual[n,i,:]
//   - head projects to HC gate logits (same structure as pre, no post-gate)

#pragma once

#include <ATen/ATen.h>
#include <tuple>

// ihc_pre: RMS-norm projection -> sigmoid pre/post gating -> weighted reduction.
//   x:        [N, HC, H] bf16
//   w:        [2*HC, HC*H] fp32
//   hc_scale: [2] fp32
//   hc_base:  [2*HC] fp32
//   rms_weight (optional): [H] bf16 -- when given, the output y is folded through
//                          y = y * rsqrt(mean(y^2) + post_rms_eps) * rms_weight
// Returns {y [N, H] bf16, H_post [N, HC] fp32}.
std::tuple<at::Tensor, at::Tensor> ihc_pre(
    const at::Tensor& x,
    const at::Tensor& w,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    double rms_eps,
    double hc_eps,
    double magnitude,
    const c10::optional<at::Tensor>& rms_weight,
    double post_rms_eps);

// ihc_post: per-channel FMA scatter.
//   x:        [N, H] bf16
//   residual: [N, HC, H] bf16
//   H_post:   [N, HC] fp32
// Returns y [N, HC, H] bf16 = H_post[n,i] * x[n,:] + residual[n,i,:].
at::Tensor ihc_post(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& H_post);

// ihc_head: fused projection + RMS-norm + sigmoid + weighted reduction.
//   x:        [N, HC, H] bf16
//   w:        [HC, HC*H] fp32
//   hc_scale: [1] fp32
//   hc_base:  [HC] fp32
// Returns y [N, H] bf16.
at::Tensor ihc_head(
    const at::Tensor& x,
    const at::Tensor& w,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    double rms_eps,
    double hc_eps);

// ihc_fused_post_pre: composed post -> pre in one call.
//   xa:        [N, H] bf16
//   residual:  [N, HC, H] bf16
//   H_post_in: [N, HC] fp32
//   w:         [2*HC, HC*H] fp32
//   hc_scale:  [2] fp32
//   hc_base:   [2*HC] fp32
//   rms_weight (optional): [H] bf16 folded RMSNorm on z, as in ihc_pre.
// Returns {y [N, HC, H] bf16, z [N, H] bf16, H_post_out [N, HC] fp32}.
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
    double post_rms_eps);
