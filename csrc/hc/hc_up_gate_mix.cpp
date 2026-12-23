// Copyright (C) 2026 Intel Corporation, All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include "hc_interface.h"

#include <ATen/DeviceGuard.h>
#include <torch/all.h>

#include "../utils.h"
#include "hc_utils.hpp"
#include "xe_3/hc_up_gate_mix_kernel.hpp"

using hc_utils::check_bf16_xpu;

at::Tensor hc_up_gate_mix(const at::Tensor &lora, const at::Tensor &up_weight,
                          const at::Tensor &combined, const at::Tensor &rstd,
                          const at::Tensor &norm_weight, int64_t hc_count) {
  check_bf16_xpu(combined, "combined");
  check_bf16_xpu(lora, "lora", combined);
  check_bf16_xpu(up_weight, "up_weight", combined);
  check_bf16_xpu(norm_weight, "norm_weight", combined);
  TORCH_CHECK(rstd.is_xpu() && rstd.device() == combined.device() &&
                  rstd.scalar_type() == at::kFloat,
              "rstd must be float32 on the same XPU device as combined");
  at::DeviceGuard guard(combined.device());
  TORCH_CHECK(is_xe3p_arch(combined.device().index()),
              "hc_up_gate_mix requires an Xe3P device");
  TORCH_CHECK(lora.dim() == 2 && up_weight.dim() == 2 && combined.dim() == 2 &&
                  rstd.dim() == 2,
              "lora, up_weight, combined, and rstd must be 2D");
  TORCH_CHECK(lora.is_contiguous() && up_weight.is_contiguous() &&
                  combined.is_contiguous() && rstd.is_contiguous() &&
                  norm_weight.is_contiguous(),
              "hc_up_gate_mix inputs must be contiguous");
  const int64_t rows = combined.size(0);
  const int64_t width = combined.size(1);
  const int64_t rank = lora.size(1);
  TORCH_CHECK(hc_count > 0 && width % hc_count == 0,
              "combined width must be divisible by hc_count");
  const int64_t hidden = width / hc_count;
  TORCH_CHECK(lora.size(0) == rows, "lora must be [tokens, rank]");
  TORCH_CHECK(up_weight.size(0) == width && up_weight.size(1) == rank,
              "up_weight must be [hc_count * hidden, rank]");
  TORCH_CHECK(rstd.size(0) == rows && rstd.size(1) == hc_count,
              "rstd must be [tokens, hc_count]");
  TORCH_CHECK(norm_weight.numel() == width,
              "norm_weight must have hc_count * hidden elements");
  const bool qwen4 = hidden == 2048 && hc_count == 4 && rank == 256;
  TORCH_CHECK(
      (hidden == 2560 && hc_count == 4 && rank == 320) || qwen4,
      "hc_up_gate_mix supports hidden 2560 / rank 320 and hidden 2048 / "
      "rank 256 with hc_count 4; "
      "got hidden ",
      hidden, ", hc_count ", hc_count, ", rank ", rank);
  TORCH_CHECK(rows <= std::numeric_limits<int>::max(),
              "hc_up_gate_mix supports at most INT_MAX tokens");
  // Block 2D messages need 64-byte aligned surface bases.
  for (const at::Tensor *t : {&lora, &up_weight, &combined}) {
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t->data_ptr()) % 64 == 0,
                "lora, up_weight, and combined must be 64-byte aligned");
  }

  auto out = at::empty({rows, hidden}, combined.options());
  if (rows == 0) {
    return out;
  }
  using bf16_t = hc_up_xe3::bf16_t;
  hc_up_xe3::Params params{
      reinterpret_cast<const bf16_t *>(lora.data_ptr()),
      reinterpret_cast<const bf16_t *>(up_weight.data_ptr()),
      reinterpret_cast<const bf16_t *>(combined.data_ptr()),
      rstd.data_ptr<float>(),
      reinterpret_cast<const bf16_t *>(norm_weight.data_ptr()),
      reinterpret_cast<bf16_t *>(out.data_ptr()),
      static_cast<int>(rows)};
  if (qwen4) {
    hc_up_xe3::launch<hc_up_xe3::HcUpGateMixKernel<2048, 4, 256>>(params);
  } else {
    hc_up_xe3::launch<hc_up_xe3::HcUpGateMixKernel<2560, 4, 320>>(params);
  }
  return out;
}
