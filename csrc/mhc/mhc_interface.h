/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// MHC (Manifold-Constrained Hyper-Connections) interface declarations for deepklox.
//
// These functions are implemented in mhc_pre.cpp, mhc_post.cpp,
// hc_head_fused.cpp, and mhc_fused_post_pre.cpp.

#pragma once

#include <ATen/ATen.h>
#include <c10/util/Optional.h>
#include <string>
#include <tuple>

// mhc_pre: RMS-norm projection → sigmoid/Sinkhorn gating → weighted reduction
std::tuple<at::Tensor, at::Tensor, at::Tensor> mhc_pre(
    const at::Tensor& residual,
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
    const c10::optional<at::Tensor>& fn_split);

// mhc_pre_delayed: mhc_pre for DeepSeek V4.1 delayed mHC. The stream collapse
// uses the fp32 pre_mix [N, HC] carried from the previous sublayer (residual
// stream 0 when pre_mix is absent), and this block's own pre-mix is returned
// as the 4th output (next_pre_mix). post_mix/comb_mix match mhc_pre.
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> mhc_pre_delayed(
    const at::Tensor& residual,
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
    double norm_eps);

// mhc_pre_gemm: standalone GEMM + sqrsum, without reduce/Stage2
std::tuple<at::Tensor, at::Tensor> mhc_pre_gemm(
    const at::Tensor& residual,
    const at::Tensor& fn,
    int64_t n_splits,
    const c10::optional<at::Tensor>& c,
    const c10::optional<at::Tensor>& sqrsum,
    const std::string& algo);

// mhc_post: einsum-based residual mixing + post-layer scaling
at::Tensor mhc_post(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& post_layer_mix,
    const at::Tensor& comb_res_mix);

// hc_head_fused: fused projection + RMS-norm + sigmoid + weighted reduction
void hc_head_fused(
    const at::Tensor& hs_flat,
    const at::Tensor& fn,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    at::Tensor& out,
    double rms_eps,
    double hc_eps);

// mhc_prepare_fn: split the fp32 fn weight into the BF16 hi/lo [2, HC3, HC*H]
// operand used by the large-M GEMM. Callers may compute it once per weight
// (and again after any weight update) and pass it as fn_split to mhc_pre /
// mhc_fused_post_pre to skip the per-call split.
at::Tensor mhc_prepare_fn(const at::Tensor& fn);

// mhc_fused_post_pre: composed post→pre in one call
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
    const c10::optional<at::Tensor>& fn_split);

// mhc_fused_post_pre_delayed: mhc_fused_post_pre whose pre half follows
// mhc_pre_delayed; next_pre_mix is returned as the 5th output.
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
    double norm_eps);
