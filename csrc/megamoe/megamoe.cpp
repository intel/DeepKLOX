/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// MegaMOE: one MXFP4 or MXFP8 MoE block's decode (M <= 16) in one persistent
// kernel.
#include <cmath>
#include <cstdint>
#include <limits>

#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include "megamoe.h"
#include "megamoe_launch.hpp"
#include "small/megamoe_small.h"
#include "utils.h"

namespace FLASH_NAMESPACE {

void megamoe_decode(
    const torch::Tensor &x, const torch::Tensor &logits,
    const torch::Tensor &w13, const torch::Tensor &w13_scale,
    const torch::Tensor &w2, const torch::Tensor &w2_scale, torch::Tensor &out,
    torch::Tensor &act, torch::Tensor &y, torch::Tensor &sync, bool renormalize,
    double routed_scaling_factor, int64_t workers,
    const std::optional<at::Tensor> &router_w,
    const std::optional<at::Tensor> &shared_w13,
    const std::optional<at::Tensor> &shared_w2,
    const std::optional<at::Tensor> &shared_gate,
    const std::optional<at::Tensor> &topk_ids,
    const std::optional<at::Tensor> &topk_weights,
    const std::optional<at::Tensor> &x_scale,
    const std::optional<double> &swiglu_limit,
    const std::optional<at::Tensor> &shared_w13_scale,
    const std::optional<at::Tensor> &shared_w2_scale,
    const std::optional<at::Tensor> &router_bias, int64_t expert_start,
    const std::optional<at::Tensor> &router_x, int64_t shared_mod,
    int64_t shared_rem, const std::optional<at::Tensor> &shared_expert,
    int64_t router_scoring, bool clamp_shared,
    const std::optional<at::Tensor> &is_padding,
    const std::optional<at::Tensor> &bias13,
    const std::optional<at::Tensor> &bias2, bool is_per_expert) {
  namespace fd = megamoe;
  // Model-level constants; the launch picks the smallest token capacity.
  using Large = fd::Mxfp4Moe<16>;
  TORCH_CHECK(x.is_xpu(), "x must be an XPU tensor");
  TORCH_CHECK(is_xe3p_arch(x.device().index()),
              "megamoe_decode needs Xe3P (CRI)");
  TORCH_CHECK(bias13.has_value() == bias2.has_value(),
              "bias13 and bias2 must be given together or both omitted");
  const bool biased = bias13.has_value();
  TORCH_CHECK(!is_per_expert || biased,
              "is_per_expert requires bias13 and bias2");
  // Pair rows: caller routing, plain MXFP4 weights, OCP W4A4, no combine.
  const bool pair_output = out.dim() == 3;
  if (pair_output) {
    TORCH_CHECK(!biased, "pair output does not support expert bias");
    TORCH_CHECK(topk_ids && topk_weights && !router_w && !router_bias &&
                    !router_x && !shared_w13 && !shared_w2 && !shared_gate &&
                    !shared_w13_scale && !shared_w2_scale && !shared_expert &&
                    !is_padding && shared_mod == 0 && expert_start == 0 &&
                    !x_scale && !swiglu_limit && router_scoring == -1,
                "pair output requires given top-k, no router, shared expert, "
                "x_scale, is_padding or swiglu_limit");
    TORCH_CHECK(x.dim() == 2 && w13.dim() == 3 && w2.dim() == 3 &&
                    topk_ids->dim() == 2 && w13.scalar_type() == at::kByte &&
                    w2.scalar_type() == at::kByte,
                "pair output requires plain uint8 MXFP4 weights");
    const auto e8m0 = [](const torch::Tensor &s) {
      return s.scalar_type() == at::kByte ||
             s.scalar_type() == at::kFloat8_e8m0fnu;
    };
    TORCH_CHECK(e8m0(w13_scale) && e8m0(w2_scale),
                "pair output requires uint8 or float8_e8m0fnu weight scales");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(w13.data_ptr()) % 64 == 0 &&
                    reinterpret_cast<uintptr_t>(w2.data_ptr()) % 64 == 0 &&
                    reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
                    reinterpret_cast<uintptr_t>(act.data_ptr()) % 4 == 0,
                "pair output requires 64-byte aligned weights, "
                "16-byte aligned x and 4-byte aligned act");
    TORCH_CHECK(x.size(1) >= 64 && x.size(1) <= (1 << 20) &&
                    w13.size(1) >= 128 && w13.size(1) <= (1 << 21) &&
                    w13.size(0) >= 1 && w13.size(2) == x.size(1) / 2 &&
                    w2.size(2) == w13.size(1) / 4,
                "pair output requires exact checkpoint K extents, "
                "64 <= H, I <= 2^20");
  }
  for (const torch::Tensor *t : std::initializer_list<const torch::Tensor *>{
           &logits, &w13, &w13_scale, &w2, &w2_scale, &out, &act, &y, &sync})
    TORCH_CHECK(t->device() == x.device(), "all tensors must be on x's device");
  for (const auto *t :
       {&router_w, &shared_w13, &shared_w2, &shared_gate, &topk_ids,
        &topk_weights, &x_scale, &shared_w13_scale, &shared_w2_scale,
        &router_bias, &router_x, &shared_expert, &is_padding, &bias13, &bias2})
    TORCH_CHECK(!t->has_value() || (*t)->device() == x.device(),
                "all tensors must be on x's device");
  const bool quantized_x = x_scale.has_value();
  TORCH_CHECK(!is_padding ||
                  (!quantized_x && is_padding->scalar_type() == at::kBool &&
                   is_padding->is_contiguous() && is_padding->dim() == 1 &&
                   is_padding->size(0) == x.size(0)),
              "is_padding must be a contiguous bool [M] tensor with "
              "unquantized x");
  TORCH_CHECK(!swiglu_limit ||
                  (*swiglu_limit >= 0.0 && !std::isnan(*swiglu_limit)),
              "swiglu_limit must be non-negative");
  TORCH_CHECK(!quantized_x || !swiglu_limit || *swiglu_limit == 0.0,
              "swiglu_limit takes bf16 x");
  // BF16 / FP16 / MXFP8 routed experts: the grouped GEMM's B image, [E, K, N]
  // shaped; MXFP4: packed e2m1 [E, N, K / 2].
  const bool w16 =
      w13.scalar_type() == at::kBFloat16 || w13.scalar_type() == at::kHalf;
  const bool fp16 = w13.scalar_type() == at::kHalf;
  const bool mx8w = w13.scalar_type() == at::kFloat8_e4m3fn;
  const bool kn = w16 || mx8w;
  // None or 0 disables the limit; the clamp compares against it in the type of
  // the gate and up values.
  const double requested_limit =
      swiglu_limit.value_or(is_per_expert ? 7.0 : 0.0);
  const float limit = requested_limit == 0.0f
                          ? std::numeric_limits<float>::infinity()
                      : is_per_expert ? float(requested_limit)
                      : fp16 ? float(sycl::half(float(requested_limit)))
                             : float(fd::bf16(float(requested_limit)));
  const int64_t M = x.size(0), H = kn ? w2.size(2) : w2.size(1);
  const int64_t I = (kn ? w13.size(2) : w13.size(1)) / 2;
  const int64_t Is = shared_w13 ? shared_w13->size(0) / 2 : 0;
  const bool given = topk_ids.has_value();
  // router_scoring: -1 auto (infer from router_bias), 0 softmax, 1 sigmoid,
  // 2 sqrtsoftplus. Explicit router_scoring disambiguates E=256 (sigmoid
  // top-8 vs sqrtsoftplus top-6).
  TORCH_CHECK(router_scoring >= -1 && router_scoring <= 2,
              "router_scoring must be -1 (auto), 0 (softmax), 1 (sigmoid), "
              "or 2 (sqrtsoftplus)");
  using Glm = fd::SigmoidBiasRouter<Large>;
  using SqrtSp256 = fd::SqrtSoftplusBiasRouter<Large, 256>;
  using SqrtSp384 = fd::SqrtSoftplusBiasRouter<Large, 384>;
  using Softmax256 = fd::SoftmaxRouter256<Large>;
  const bool sqrtsp =
      router_scoring == 2 || (router_scoring == -1 && router_bias.has_value() &&
                              router_bias->numel() == SqrtSp384::kExperts);
  const bool sigmoid =
      router_scoring == 1 ||
      (router_scoring == -1 && router_bias.has_value() && !sqrtsp);
  const bool softmax256 =
      !given && !sigmoid && !sqrtsp &&
      (router_w
           ? (router_w->dim() == 2 && router_w->size(0) == Softmax256::kExperts)
           : (logits.dim() == 2 && logits.size(1) == Softmax256::kExperts));
  TORCH_CHECK(router_scoring != 0 || !router_bias,
              "softmax router takes no router_bias");
  TORCH_CHECK(!sigmoid || router_bias.has_value(),
              "sigmoid router requires router_bias");
  TORCH_CHECK(!sqrtsp || router_bias.has_value(),
              "sqrtsoftplus router requires router_bias");
  const int64_t routed_experts =
      sigmoid ? Glm::kExperts
      : sqrtsp
          ? (router_bias->numel() == SqrtSp256::kExperts ? SqrtSp256::kExperts
                                                         : SqrtSp384::kExperts)
      : softmax256 ? Softmax256::kExperts
                   : Large::kExperts;
  if (quantized_x) {
    TORCH_CHECK(x.element_size() == 1 && x.dim() == 2 && x.is_contiguous() &&
                    x.size(1) == H / 2 && x_scale->element_size() == 1 &&
                    x_scale->is_contiguous() && x_scale->dim() == 2 &&
                    x_scale->size(0) == M && x_scale->size(1) == H / 32,
                "quantized x must be contiguous packed e2m1 [M, H/2] with e8m0 "
                "x_scale [M, H/32]");
    TORCH_CHECK(
        (topk_ids && !router_w && !shared_w13) ||
            (sigmoid && router_x && !topk_ids && !shared_w13),
        "quantized x takes given top-k ids and no router, or the sigmoid "
        "router with router_x, and no shared expert");
  } else {
    TORCH_CHECK(x.scalar_type() == (fp16 ? at::kHalf : at::kBFloat16) &&
                    x.is_contiguous() && x.dim() == 2 && x.size(1) == H,
                "x must be contiguous [M, H] in the routed weights' type "
                "(bf16 for MXFP4)");
  }
  if (w16) {
    TORCH_CHECK(!quantized_x &&
                    !(shared_w13 && shared_w13->element_size() == 1),
                "BF16 / FP16 routed experts take unquantized x and no MXFP8 "
                "shared expert");
    TORCH_CHECK(!fp16 || (!router_w && !shared_w13),
                "FP16 routed experts take given top-k and no shared expert");
    TORCH_CHECK(M <= fd::kW16MaxTokens, "BF16 / FP16 routed experts take 1..",
                fd::kW16MaxTokens, " tokens");
  }
  TORCH_CHECK(M >= 1 && M <= Large::kMaxTokens, "fused decode takes 1..",
              Large::kMaxTokens, " tokens");
  TORCH_CHECK(H % 64 == 0 && I % (w16 ? 32 : Large::kSlice) == 0,
              "H must be a multiple of 64, I of 64 (32 for BF16 / FP16)");
  if (w16) {
    TORCH_CHECK(w2.scalar_type() == w13.scalar_type() && w13.dim() == 3 &&
                    w2.dim() == 3 && w13.is_contiguous() &&
                    w2.is_contiguous() && w2.size(0) == w13.size(0) &&
                    w13.size(1) >= H && w13.size(1) % 32 == 0 &&
                    w13.size(2) % 2 == 0 && w2.size(1) >= I &&
                    w2.size(1) % 32 == 0,
                "BF16 / FP16 w13 / w2 must be the grouped GEMM's prepacked "
                "[E, K, 2I] / [E, K, H]");
  } else if (mx8w) {
    TORCH_CHECK(w2.scalar_type() == at::kFloat8_e4m3fn && w13.dim() == 3 &&
                    w2.dim() == 3 && w13.is_contiguous() &&
                    w2.is_contiguous() && w13.size(2) % 2 == 0 &&
                    w2.size(0) == w13.size(0) && w13.size(1) >= H &&
                    w13.size(1) % 64 == 0 && w2.size(1) >= I &&
                    w2.size(1) % 64 == 0,
                "MXFP8 w13 / w2 must be the grouped GEMM's prepacked e4m3 "
                "[E, K, 2I] / [E, K, H]");
    TORCH_CHECK(!quantized_x && !sqrtsp &&
                    (given ? !router_w && !sigmoid : sigmoid) &&
                    (!shared_w13 || shared_w13->element_size() == 1),
                "MXFP8 routed experts take bf16 x, given top-k ids or the "
                "sigmoid router, and no shared expert or an MXFP8 one");
  } else {
    TORCH_CHECK(
        w13.scalar_type() == at::kByte && w2.scalar_type() == at::kByte &&
            w13.dim() == 3 && w2.dim() == 3 && w13.is_contiguous() &&
            w2.is_contiguous() && w13.size(1) % 2 == 0 &&
            w2.size(0) == w13.size(0) && w2.size(1) == H,
        "w13 / w2 must be contiguous packed e2m1 [E, 2I, K/2] / [E, H, K/2] "
        "(uint8), or e4m3 for MXFP8 routed experts");
  }
  // A packed shared expert (the MXFP4 one of MXFP4 routed experts with the
  // sigmoid router, or the MXFP8 one of MXFP8 routed experts) is one buffer of
  // its own (shared_expert), added to the tokens t % shared_mod == shared_rem.
  const bool has_shared = shared_mod > 0;
  TORCH_CHECK(
      !has_shared ||
          (shared_expert && !shared_w13 && shared_mod < 32768 &&
           shared_rem >= 0 && shared_rem < shared_mod &&
           ((sigmoid && !mx8w && x_scale.has_value() &&
             (!swiglu_limit || *swiglu_limit == 0.0)) ||
            (mx8w &&
             (sigmoid || (given && topk_ids->size(1) + 1 <= Large::kMaxTopK)) &&
             w13.size(0) + 1 <= fd::kMaxExperts))),
      "shared_mod > 0 takes shared_expert with MXFP4 routed experts and "
      "the sigmoid router (quantized x, no swiglu_limit) or with MXFP8 "
      "routed experts (the sigmoid router, or caller ids with "
      "top_k <= 15; at most 1023 experts), and "
      "0 <= shared_rem < shared_mod < 32768");
  TORCH_CHECK(has_shared || !shared_expert,
              "shared_expert needs shared_mod > 0");
  const int64_t E = w13.size(0);
  const int64_t E_local = E;
  TORCH_CHECK(E <= fd::kMaxExperts, "at most ", fd::kMaxExperts, " experts");
  TORCH_CHECK(w16 || (w13_scale.element_size() == 1 &&
                      w2_scale.element_size() == 1 && w13_scale.dim() == 3 &&
                      w2_scale.dim() == 3 && w13_scale.size(0) == E &&
                      w13_scale.size(1) == 2 * I &&
                      w13_scale.size(2) >= H / 32 && w2_scale.size(0) == E &&
                      w2_scale.size(1) == H && w2_scale.size(2) >= I / 32),
              "e8m0 scales must be [E, 2I, >= H/32] and [E, H, >= I/32]");
  // A 1-byte shared gate_up is an MXFP8 shared expert (e4m3 or a view of it).
  const bool mx8_shared = shared_w13 && shared_w13->element_size() == 1;
  if (given) {
    TORCH_CHECK(
        topk_weights && topk_ids->scalar_type() == at::kInt &&
            topk_ids->is_contiguous() &&
            topk_weights->scalar_type() == at::kFloat &&
            topk_weights->is_contiguous() && topk_ids->size(0) == M &&
            topk_weights->sizes() == topk_ids->sizes() &&
            topk_ids->size(1) >= 1 && topk_ids->size(1) <= Large::kMaxTopK &&
            !router_w,
        "topk_ids int32 / topk_weights fp32 [M, topk <= 16], without router_w");
  } else {
    TORCH_CHECK(renormalize, "the in-kernel top-k takes renormalize only");
    // The sigmoid and sqrtsoftplus routers return nothing: logits is unused.
    TORCH_CHECK(
        (sigmoid ? (expert_start >= 0 && E_local >= 1 &&
                    expert_start + E_local <= routed_experts)
                 : w13.size(0) == routed_experts) &&
            (sigmoid || sqrtsp ||
             (softmax256 && mx8_shared && logits.numel() == 0) ||
             (logits.scalar_type() == at::kBFloat16 && logits.is_contiguous() &&
              logits.size(0) == M && logits.size(1) == routed_experts)),
        "the in-kernel top-k takes 512 or 256 experts and bf16 logits "
        "[M, experts], 256 experts with the sigmoid router, or 256 / 384 "
        "experts with the sqrtsoftplus router");
  }
  TORCH_CHECK(!(softmax256 && mx8_shared) || logits.numel() == 0,
              "the 256-expert softmax router with an MXFP8 shared expert does "
              "not write logits; pass an empty logits tensor");
  TORCH_CHECK(!router_w || (router_w->scalar_type() == at::kBFloat16 &&
                            router_w->is_contiguous() && router_w->dim() == 2 &&
                            router_w->size(0) == routed_experts &&
                            router_w->size(1) == H),
              "router_w must be contiguous bf16 [experts, H]");
  if (softmax256) {
    TORCH_CHECK(!w16 && !mx8w && !quantized_x && !router_x && !has_shared &&
                    !biased && !pair_output && expert_start == 0,
                "the 256-expert softmax router takes MXFP4 routed experts, "
                "bf16 x, expert_start == 0, and no packed shared expert, "
                "expert bias or pair_out");
  }
  if (sigmoid) {
    TORCH_CHECK(
        router_w && !given && !w16 && !shared_w13 &&
            (quantized_x == router_x.has_value()) &&
            !(quantized_x && swiglu_limit && *swiglu_limit != 0.0) &&
            router_bias->scalar_type() == at::kFloat &&
            router_bias->is_contiguous() &&
            router_bias->numel() == routed_experts &&
            (shared_mod == 0 || (shared_mod < 32768 && shared_rem >= 0 &&
                                 shared_rem < shared_mod)),
        "the sigmoid router takes router_w, MXFP4 or MXFP8 experts, no "
        "given top-k, no dense shared expert, fp32 router_bias [256], and "
        "router_x exactly with quantized x (no swiglu_limit)");
  }
  if (sqrtsp) {
    TORCH_CHECK(router_w && !given && !w16 && !mx8w && !quantized_x &&
                    !router_x && !has_shared && expert_start == 0 &&
                    (!shared_w13 || shared_w13->element_size() == 1) &&
                    router_bias->scalar_type() == at::kFloat &&
                    router_bias->is_contiguous() &&
                    (router_bias->numel() == SqrtSp256::kExperts ||
                     router_bias->numel() == SqrtSp384::kExperts),
                "the sqrtsoftplus router takes router_w, MXFP4 experts, "
                "bf16 x, no given top-k, fp32 router_bias [256] or [384], "
                "and no shared expert or an MXFP8 one");
  }
  TORCH_CHECK(
      !router_x ||
          (sigmoid && quantized_x && router_x->scalar_type() == at::kBFloat16 &&
           router_x->is_contiguous() && router_x->dim() == 2 &&
           router_x->size(0) == M && router_x->size(1) == H),
      "router_x is for the sigmoid router with quantized x, contiguous bf16 "
      "[M, H]");
  // MXFP8 shared expert: e4m3 weights, e8m0 scales [N, K/32] row- or K-major.
  const bool mx8 = mx8_shared;
  bool mx8_k_major = false;
  if (mx8) {
    TORCH_CHECK(((given && !router_w) || sqrtsp || (softmax256 && router_w)) &&
                    !quantized_x && !shared_gate,
                "an MXFP8 shared expert takes bf16 x, no shared_gate, and "
                "given top-k, the sqrtsoftplus router, or the 256-expert "
                "softmax router with router_w");
    TORCH_CHECK(
        shared_w2 && shared_w2->element_size() == 1 && shared_w13->dim() == 2 &&
            shared_w2->dim() == 2 && shared_w13->is_contiguous() &&
            shared_w2->stride(1) == 1 && shared_w2->stride(0) >= Is &&
            shared_w2->stride(0) % 64 == 0 &&
            shared_w2->stride(0) <= (1 << 29) &&
            reinterpret_cast<uintptr_t>(shared_w2->data_ptr()) % 64 == 0 &&
            shared_w13->size(1) == H && shared_w2->size(0) == H &&
            shared_w2->size(1) == Is && Is % 64 == 0 &&
            H % Large::kSh2Cols == 0 && H <= fd::kMx8MaxH,
        "MXFP8 shared weights must be e4m3 [2 Is, H] (contiguous) and "
        "[H, Is] (row-major, 64-byte aligned base and row stride)");
    TORCH_CHECK(shared_w13_scale && shared_w2_scale,
                "an MXFP8 shared expert needs both weight scales");
    const auto layout = [](const at::Tensor &s, int64_t n, int64_t k) {
      TORCH_CHECK(s.element_size() == 1 && s.dim() == 2 && s.size(0) == n &&
                      s.size(1) == k / 32,
                  "MXFP8 scales must be e8m0 [N, K/32]");
      if (s.is_contiguous())
        return false;
      TORCH_CHECK(s.stride(0) == 1 && s.stride(1) == n,
                  "MXFP8 scales must be row-major or K-major [N, K/32]");
      return true;
    };
    mx8_k_major = layout(*shared_w13_scale, 2 * Is, H);
    TORCH_CHECK(layout(*shared_w2_scale, H, Is) == mx8_k_major,
                "both MXFP8 scales must share one layout");
  } else {
    TORCH_CHECK(!shared_w13_scale && !shared_w2_scale,
                "weight scales are for an MXFP8 shared expert");
  }
  TORCH_CHECK(!shared_w13 || mx8 ||
                  (shared_w2 && shared_w13->scalar_type() == at::kBFloat16 &&
                   shared_w2->scalar_type() == at::kBFloat16 &&
                   shared_w2->dim() == 2 && shared_w13->is_contiguous() &&
                   shared_w13->size(1) == H &&
                   (shared_w2->is_contiguous() ||
                    (shared_w2->stride(0) == 1 && shared_w2->stride(1) == H)) &&
                   shared_w2->size(0) == H && shared_w2->size(1) == Is &&
                   Is % 32 == 0 && H % Large::kSh2Cols == 0),
              "shared expert weights must be bf16 [2 Is, H] and [H, Is] (row- "
              "or column-major)");
  TORCH_CHECK(!shared_gate ||
                  (shared_w13 && shared_gate->scalar_type() == at::kBFloat16 &&
                   shared_gate->is_contiguous() && shared_gate->numel() == H),
              "shared_gate must be contiguous bf16 [H] with the shared expert");
  if (pair_output) {
    TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.is_contiguous() &&
                    out.dim() == 3 && out.size(0) == M &&
                    out.size(1) == topk_ids->size(1) && out.size(2) == H,
                "pair output must be contiguous bf16 [M, topk, H]");
  } else {
    TORCH_CHECK(out.scalar_type() == (fp16 ? at::kHalf : at::kBFloat16) &&
                    out.is_contiguous() && out.size(0) == M && out.size(1) == H,
                "out must be contiguous [M, H] in x's type");
  }
  const int64_t act_bytes = Large::kMaxTokens * ((mx8w ? H : H / 2) + H / 32) +
                            (H / Large::kSh2Cols) * Large::kMaxTokens * Is * 2;
  TORCH_CHECK(act.is_contiguous() &&
                  act.numel() * act.element_size() >= act_bytes,
              "act too small");
  const int64_t y_len =
      pair_output ? Large::kMaxTokens * topk_ids->size(1) * H
                  : Large::kMaxTokens * (H + Large::kExperts + 2 * Is);
  TORCH_CHECK(y.scalar_type() == at::kFloat && y.is_contiguous() &&
                  y.numel() >= y_len,
              "y too small");
  TORCH_CHECK(sync.scalar_type() == at::kInt && sync.is_contiguous() &&
                  sync.numel() >= fd::kTableBase + fd::kTableLen,
              "sync too small");
  fd::Args a{
      reinterpret_cast<const fd::bf16 *>(x.data_ptr()),
      reinterpret_cast<fd::bf16 *>(logits.data_ptr()),
      router_w ? reinterpret_cast<const fd::bf16 *>(router_w->data_ptr())
               : nullptr,
      shared_w13 ? reinterpret_cast<const fd::bf16 *>(shared_w13->data_ptr())
                 : nullptr,
      shared_w2 ? reinterpret_cast<const fd::bf16 *>(shared_w2->data_ptr())
                : nullptr,
      shared_gate ? reinterpret_cast<const fd::bf16 *>(shared_gate->data_ptr())
                  : nullptr,
      reinterpret_cast<const uint32_t *>(w13.data_ptr()),
      reinterpret_cast<const uint8_t *>(w13_scale.data_ptr()),
      reinterpret_cast<const uint32_t *>(w2.data_ptr()),
      reinterpret_cast<const uint8_t *>(w2_scale.data_ptr()),
      reinterpret_cast<fd::bf16 *>(out.data_ptr()),
      reinterpret_cast<uint8_t *>(act.data_ptr()),
      y.data_ptr<float>(),
      sync.data_ptr<int>(),
      w13_scale.stride(0),
      w13_scale.stride(1),
      w13_scale.stride(2),
      w2_scale.stride(0),
      w2_scale.stride(1),
      w2_scale.stride(2),
      int(M),
      int(H),
      int(I),
      int(kn ? w13.size(1) : 2 * w13.size(2)),
      int(kn ? w2.size(1) : 2 * w2.size(2)),
      int(Is),
      float(routed_scaling_factor),
      clamp_shared ? limit : std::numeric_limits<float>::infinity(),
      given ? topk_ids->data_ptr<int>() : nullptr,
      given ? topk_weights->data_ptr<float>() : nullptr,
      given        ? int(topk_ids->size(1))
      : sigmoid    ? Glm::kTopK + (has_shared ? 1 : 0)
      : sqrtsp     ? SqrtSp384::kTopK
      : softmax256 ? Softmax256::kTopK
                   : Large::kTopK,
      shared_w2 && !shared_w2->is_contiguous() ? 1 : 0,
      0,
      quantized_x ? reinterpret_cast<const uint32_t *>(x.data_ptr()) : nullptr,
      quantized_x ? reinterpret_cast<const uint8_t *>(x_scale->data_ptr())
                  : nullptr};
  if (!quantized_x) {
    a.swiglu_limit = limit;
    if (is_padding)
      a.is_padding = is_padding->data_ptr<bool>();
  }
  if (router_x)
    a.x = reinterpret_cast<const fd::bf16 *>(router_x->data_ptr());
  // The packed shared expert: one routed entry (mx8: e4m3) in one buffer.
  const auto take_shared_expert = [&](bool mx8_entry) {
    int64_t bytes = 0;
    for (int i = 0; i < 4; ++i)
      bytes += fd::shared_expert_bytes(a, i, mx8_entry);
    TORCH_CHECK(
        shared_expert->scalar_type() == at::kByte &&
            shared_expert->is_contiguous() && shared_expert->numel() == bytes &&
            reinterpret_cast<uintptr_t>(shared_expert->data_ptr()) % 64 == 0,
        "shared_expert must be a contiguous uint8 buffer of ", bytes,
        " bytes, 64-byte aligned: w13, s13, w2, s2 of one entry "
        "(megamoe_pack_shared_expert)");
    a.shared_expert = shared_expert->data_ptr<uint8_t>();
  };
  if (sigmoid) {
    a.router_bias = router_bias->data_ptr<float>();
    // The routed experts are this rank's: [expert_start, expert_start +
    // n_local).
    a.n_local = int(E_local);
    a.expert_start = int(expert_start);
    if (has_shared)
      take_shared_expert(mx8w);
  } else if (sqrtsp) {
    a.router_bias = router_bias->data_ptr<float>();
  }
  if (mx8w && has_shared && !sigmoid) {
    // The packed MXFP8 shared expert is table entry n_local.
    a.n_local = int(E_local);
    take_shared_expert(true);
  }
  if (mx8) {
    a.sh13_s = reinterpret_cast<const uint8_t *>(shared_w13_scale->data_ptr());
    a.sh2_s = reinterpret_cast<const uint8_t *>(shared_w2_scale->data_ptr());
    a.sh2_kn = (int(shared_w2->stride(0)) << 2) | (mx8_k_major ? 2 : 0);
  }
  TORCH_CHECK(a.k13 % (w16 ? 32 : 64) == 0 && a.k2 % (w16 ? 32 : 64) == 0 &&
                  a.k13 >= H && a.k2 >= I,
              "prepacked K extent");
  // Expert bias takes BF16 x, MXFP4 weights and caller top-k without a shared
  // expert.
  if (biased) {
    TORCH_CHECK(!w16 && !mx8w && !quantized_x,
                "bias13 / bias2 take MXFP4 routed experts with bf16 x (no "
                "BF16 / FP16 / MXFP8 routed experts, no quantized x)");
    TORCH_CHECK(given && !router_w && !sigmoid && !sqrtsp,
                "bias13 / bias2 take caller-given topk_ids / topk_weights, "
                "no in-kernel, sigmoid or sqrtsoftplus router");
    TORCH_CHECK(!shared_w13 && !shared_gate && !has_shared,
                "bias13 / bias2 take no shared expert");
    TORCH_CHECK(bias13->scalar_type() == at::kFloat &&
                    bias13->is_contiguous() && bias13->dim() == 2 &&
                    bias13->size(0) == E && bias13->size(1) == 2 * I,
                "bias13 must be contiguous fp32 [E, 2I]");
    TORCH_CHECK(bias2->scalar_type() == at::kFloat && bias2->is_contiguous() &&
                    bias2->dim() == 2 && bias2->size(0) == E &&
                    bias2->size(1) == H,
                "bias2 must be contiguous fp32 [E, H]");
    a.bias13 = bias13->data_ptr<float>();
    a.bias2 = bias2->data_ptr<float>();
    a.is_per_expert = is_per_expert;
  }
  const at::DeviceGuard device_guard(x.device());
  auto &queue = at::xpu::getCurrentXPUStream(x.device().index()).queue();
  // One work-group a Xe-core.
  if (workers <= 0)
    workers = fd::xe_cores(queue.get_device());
  TORCH_CHECK(workers > M || (workers == M && !router_w && !shared_w13),
              "workers must exceed M (and M when router or shared weights are "
              "given)");
  using Small = fd::Mxfp4Moe<8>;
  static_assert(Small::kSyncLen <= Large::kSyncLen);
  const bool small = M <= Small::kMaxTokens;
  const bool clamp = limit < std::numeric_limits<float>::infinity();
  // Task layout by the task count: BF16 / FP16 units are 32 (or 16) columns.
  // MXFP4 units are 64 columns, one a task only with few tasks (M <= 8) and
  // no shared expert, whose down takes the work-groups left without a task.
  // MXFP8 takes one unit a task unless there are many rounds of tasks.
  const int64_t pairs = int64_t(a.M) * a.topk;
  const int slice =
      w16 ? 32 : (pair_output ? fd::pair_slice(a.I) : Large::kSlice);
  int mode = w16    ? fd::task_mode(pairs, a.I, slice, workers, 2, true)
             : mx8w ? int(pairs * (a.I / slice) <= 32 * workers)
             : small && !a.sh13 && !biased
                 ? fd::task_mode(pairs, a.I, slice, workers, 1, false)
                 : 0;
  // Keep gate/up K parallelism when each MXFP4 unit spans more columns.
  if (pair_output && slice == fd::kPairWideSlice)
    mode = 1;
  // The sigmoid router with MXFP8 experts: two units a task when that fits
  // one round and one unit a task does not.
  if (sigmoid && mx8w) {
    const int64_t units = pairs * (a.I / slice);
    if (units > workers && (units + 1) / 2 <= workers)
      mode = 0;
  }
  // The 256-expert softmax router has no OneUnitTasks<SwigluClamp<...>>
  // instance; clamp calls take the TailSplit+clamp kernel.
  if (softmax256 && clamp)
    mode = 0;
  // Work-groups without a routed task take the shared down; for an MXFP8
  // shared expert, keep token-routing work-groups (wg < M) off the sh13_done
  // barrier and give shared down enough work-groups to run in one round.
  const int64_t routed_tasks = fd::routed_task_count(pairs, a.I, slice, mode);
  const int64_t sh2_tasks = a.sh13 ? a.H / Large::kSh2Cols : 0;
  a.sh2_from = mx8 ? int(std::max<int64_t>(a.M, workers - sh2_tasks))
                   : (routed_tasks < workers ? int(routed_tasks) : 0);
  // Shares a union with sh2_from: set after it.
  if (sigmoid || mx8w)
    a.shared_sel = has_shared ? int(shared_mod << 16 | shared_rem) : 0;
  // Few tokens with in-kernel routing, or two tokens with given ids: the
  // few-token kernel.
  const bool few =
      !w16 && !mx8w && !quantized_x && !mx8 && !clamp && !is_padding;
  if (pair_output)
    fd::launch_pair(queue, a, workers, small, mode, slice, E);
  else if (few && M <= megamoe_small::kMaxTokens && router_w && !sigmoid &&
           !sqrtsp)
    megamoe_small::launch(queue, a, workers, softmax256);
  else if (few && M == 2 && given && !shared_w13 && !biased)
    megamoe_small::launch_ids(queue, a, workers);
  else if (sigmoid && mx8w)
    fd::launch_sigmoid_mx8(queue, a, workers, small, clamp, has_shared, mode);
  else if (sigmoid)
    fd::launch_sigmoid(queue, a, workers, small, clamp, quantized_x,
                       has_shared);
  else if (sqrtsp)
    fd::launch_sqrtsoftplus(queue, a, workers, small, clamp, mx8,
                            routed_experts);
  else if (softmax256)
    fd::launch_softmax256(queue, a, workers, small, clamp, mx8, mode != 0);
  else if (w16)
    fd::launch_w16(queue, a, workers, fp16, clamp, mode);
  else if (mx8w)
    fd::launch_routed_mx8(queue, a, workers, small, clamp, mx8, mode,
                          has_shared);
  else if (biased)
    small ? fd::launch<fd::BiasedRouted<fd::SwigluClamp<Small>>>(queue, a,
                                                                 workers)
          : fd::launch<fd::BiasedRouted<fd::SwigluClamp<Large>>>(queue, a,
                                                                 workers);
  else if (mode)
    fd::launch_one(queue, a, workers, quantized_x, clamp);
  else if (quantized_x)
    small ? fd::launch<fd::GivenX<Small>>(queue, a, workers)
          : fd::launch<fd::GivenX<Large>>(queue, a, workers);
  else if (mx8)
    fd::launch_mx8(queue, a, workers, small, clamp);
  else if (clamp)
    small ? fd::launch<fd::SwigluClamp<Small>>(queue, a, workers)
          : fd::launch<fd::SwigluClamp<Large>>(queue, a, workers);
  else
    small ? fd::launch<Small>(queue, a, workers)
          : fd::launch<Large>(queue, a, workers);
}

std::vector<std::tuple<std::string, int64_t, int64_t, int64_t, int64_t>>
megamoe_kernel_check() {
  namespace fd = megamoe;
  auto &queue = at::xpu::getCurrentXPUStream().queue();
  using Small = fd::Mxfp4Moe<8>;
  using Large = fd::Mxfp4Moe<16>;
  std::vector<fd::KernelCheck> v;
  fd::check_kernel<Small>(queue, "mxfp4_8", v);
  fd::check_kernel<Large>(queue, "mxfp4_16", v);
  fd::check_kernel<fd::GivenX<Small>>(queue, "mxfp4_givenx_8", v);
  fd::check_kernel<fd::GivenX<Large>>(queue, "mxfp4_givenx_16", v);
  fd::check_kernel<fd::SwigluClamp<Small>>(queue, "mxfp4_clamp_8", v);
  fd::check_kernel<fd::SwigluClamp<Large>>(queue, "mxfp4_clamp_16", v);
  fd::check_kernel<fd::BiasedRouted<fd::SwigluClamp<Small>>>(
      queue, "mxfp4_biased_8", v);
  fd::check_kernel<fd::BiasedRouted<fd::SwigluClamp<Large>>>(
      queue, "mxfp4_biased_16", v);
  fd::check_mx8(queue, v);
  fd::check_routed_mx8(queue, v);
  fd::check_sigmoid(queue, v);
  fd::check_sqrtsoftplus(queue, v);
  fd::check_softmax256(queue, v);
  fd::check_sigmoid_mx8(queue, v);
  fd::check_one(queue, v);
  fd::check_pair(queue, v);
  fd::check_w16(queue, v);
  megamoe_small::check(queue, v);
  std::vector<std::tuple<std::string, int64_t, int64_t, int64_t, int64_t>> r;
  for (const auto &k : v)
    r.emplace_back(k.name, k.spill, k.max_wg, k.threads, k.grf);
  return r;
}

} // namespace FLASH_NAMESPACE
