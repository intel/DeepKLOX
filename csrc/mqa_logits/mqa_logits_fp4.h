/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include <torch/all.h>

#include "../namespace_config.h"

namespace FLASH_NAMESPACE {

torch::Tensor mqa_logits_fp4_xe3p(
    const torch::Tensor& q,
    const torch::Tensor& q_scale,
    const torch::Tensor& kv,
    const torch::Tensor& kv_scale,
    const torch::Tensor& weights,
    const torch::Tensor& cu_seqlen_ks,
    const torch::Tensor& cu_seqlen_ke,
    bool clean_logits,
    int64_t seq_len,
    int64_t heads,
    int64_t index_dim,
    int64_t seq_len_kv);

torch::Tensor paged_mqa_logits_fp4_xe3p(
    const torch::Tensor& q,
    const torch::Tensor& q_scales,
    const torch::Tensor& kv,
    const torch::Tensor& kv_scales,
    const torch::Tensor& weights,
    const torch::Tensor& context_lens,
    const torch::Tensor& block_tables,
    bool clean_logits,
    int64_t batch_size,
    int64_t next_n,
    int64_t heads,
    int64_t index_dim,
    int64_t num_blocks,
    int64_t block_size,
    int64_t max_blocks,
    int64_t max_model_len);

} // namespace FLASH_NAMESPACE