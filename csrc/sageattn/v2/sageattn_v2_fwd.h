// Copyright (C) 2026 Intel Corporation, All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <ATen/ATen.h>
#include <cstdint>
#include <optional>
#include <vector>

#include "../../namespace_config.h"

namespace FLASH_NAMESPACE {

// Internal B=1, D=128, noncausal BF16 path. Q/K/V and O are full canonical
// HND/NHD tensors; only mapped heads are read/written. head_map is a device
// int32 array of num_mapped_heads unique, in-range original head indices,
// owned by the caller and valid on the current stream. No LSE is produced.
void sageattn_v2_mxfp8_forward_packed(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
    at::Tensor &o, int layout_code, float softmax_scale, bool smooth_v,
    const at::Tensor &qk_rotation_signs, const at::Tensor &qk_rotation_mask,
    const int32_t *head_map, int64_t num_mapped_heads);

// Per-tensor MXFP8 quantization. kind 0 = Q, 1 = K, 2 = V, 3 = Q and K fused.
// Returns {payload, scale, v_mean} for one operand (v_mean empty for Q/K), or
// {q_payload, q_scale, k_payload, k_scale} for kind 3.
std::vector<at::Tensor> sageattn_mxfp8_quantize(
    const at::Tensor& x, int64_t kind, bool nhd, int64_t batch, int64_t heads,
    int64_t seq_len, int64_t head_dim, bool rotate,
    const at::Tensor& qk_rotation_signs, const at::Tensor& qk_rotation_mask,
    bool smooth_v, int64_t pad_to, const std::optional<at::Tensor>& partner,
    int64_t partner_heads, int64_t partner_seq_len);

// Attention over the six buffers the entry above produced: no quantizer.
void sageattn_v2_mxfp8_attend_fwd(
    const at::Tensor& q_data, const at::Tensor& q_scale,
    const at::Tensor& k_data, const at::Tensor& k_scale,
    const at::Tensor& v_data, const at::Tensor& v_scale,
    const at::Tensor& v_mean, at::Tensor& o, int64_t layout_code,
    int64_t heads_kv, int64_t kv_seq_len, bool is_causal,
    float softmax_scale, bool smooth_v, bool bf16_scores, at::Tensor lse);

} // namespace FLASH_NAMESPACE
