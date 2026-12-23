/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include <torch/all.h>
#include "namespace_config.h"

namespace FLASH_NAMESPACE {

// Fused SwiGLU + smooth scale + per-token dynamic quantization.
//
//   s[r][k]            = silu(gate[r][k]) * up[r][k] * smooth[r][k]
//   per_token_scale[r] = max_k |s[r][k]| / quant_max
//   quant_tokens[r][k] = quant(s[r][k] / per_token_scale[r])
//
// quant_max is 127 for int8 or 448 for float8_e4m3fn.
//
// Without expert_ids every row shares the same [hidden_size] smooth vector.
// With expert_ids, smooth_scale is [num_experts, hidden_size] and row r uses
// vector expert_ids[r]; rows whose id falls outside [0, num_experts) are left
// untouched, so the caller must pre-fill the outputs if it reads them back.
// With expert_scale_desc too, per_token_scale is moe_gemm's padded A-scale surface
// (moe_a_scale_desc with scale_k 1, fp32) and row r is grouped row r of expert_ids[r].
// group_size 32 writes MXFP8: e4m3 values and one e8m0 scale per 32 columns, [num_rows,
// hidden_size / 32] or the padded surface of scale_k hidden_size / 32, float8_e8m0fnu.
void swiglu_dynamic_quant(
    const at::Tensor& tokens,                     // [num_rows, 2 * hidden_size] bf16/fp16
    const at::Tensor& smooth_scale,               // [hidden_size] or [num_experts, hidden_size] fp32
    const c10::optional<at::Tensor>& expert_ids,  // [num_rows] int32, optional
    at::Tensor& quant_tokens,                     // [num_rows, hidden_size] int8/fp8_e4m3fn
    at::Tensor& per_token_scale,                  // [num_rows] fp32, or the padded surface
    const c10::optional<at::Tensor>& expert_scale_desc,  // [2, num_experts + 1] int32, optional
    int64_t group_size);                          // 0 per-token, 32 MXFP8

} // namespace FLASH_NAMESPACE
