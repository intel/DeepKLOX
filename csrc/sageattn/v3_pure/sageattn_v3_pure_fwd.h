/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once
#if defined(DEEPKLOX_ENABLED_SAGEATTN_V3)
#include <cstdint>
#include <ATen/core/Tensor.h>
#include "../../namespace_config.h"

namespace FLASH_NAMESPACE {
namespace sageattn_v3_pure {
// ONE FMHA launch over the packed main heads (Hm). q/k/v = [1,Hm,S,128] bf16
// (NHD or HND); element h reads source head head_map[h]. o = full-H output the
// epilogue scatters into. lse_ptr null ok; lse_heads = full H for [B,H,S] LSE.
void pure_forward_packed(const at::Tensor& q, const at::Tensor& k,
                         const at::Tensor& v, at::Tensor& o, bool nhd,
                         float* lse_ptr, int const* head_map,
                         int num_main_heads, int lse_heads, bool hmt = false,
                         bool bf16_scores = false);
}  // namespace sageattn_v3_pure

// Quant/compute split, compute half: attention over the six buffers
// sageattn_v3_quantize returned, writing BF16 `o` directly (HND or NHD) with no
// quantizer and no FP32 staging. Runs the same body the fused entry runs, so
// the split matches it kernel for kernel instead of adding a merge pass.
void sageattn_v3_pure_attend_fwd(
    const at::Tensor& q_quant, const at::Tensor& q_scale,
    const at::Tensor& k_quant, const at::Tensor& k_scale,
    const at::Tensor& v_quant, const at::Tensor& v_scale, at::Tensor& o,
    bool nhd, const at::Tensor& lse, int64_t kv_seq_len,
    bool bf16_scores = false);
}  // namespace FLASH_NAMESPACE
#endif
