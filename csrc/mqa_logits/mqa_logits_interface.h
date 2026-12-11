/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include <torch/all.h>

#include "../namespace_config.h"

namespace FLASH_NAMESPACE {

torch::Tensor fp8_fp4_mqa_logits(
    const std::tuple<torch::Tensor, c10::optional<at::Tensor>>& q,
    const std::tuple<torch::Tensor, torch::Tensor>& kv,
    const torch::Tensor& weights,
    const torch::Tensor& cu_seqlen_ks,
    const torch::Tensor& cu_seqlen_ke,
    bool clean_logits = true,
    int64_t max_seqlen_k = 0,
    at::ScalarType logits_dtype = at::kFloat);

torch::Tensor get_paged_mqa_logits_metadata(
    const torch::Tensor& context_lens,
    int64_t block_kv,
    int64_t num_sms,
    const c10::optional<at::Tensor>& indices);

torch::Tensor fp8_fp4_paged_mqa_logits(
    const std::tuple<torch::Tensor, c10::optional<at::Tensor>>& q,
    const torch::Tensor& kv_cache,
    const torch::Tensor& weights,
    const torch::Tensor& context_lens,
    const torch::Tensor& block_tables,
    const torch::Tensor& schedule_metadata,
    int64_t max_model_len,
    bool clean_logits = true,
    at::ScalarType logits_dtype = at::kFloat,
    const c10::optional<at::Tensor>& indices = c10::nullopt);

torch::Tensor fp8_mqa_logits(
    const torch::Tensor& q,
    const torch::Tensor& kv,
    const torch::Tensor& kv_scales,
    const torch::Tensor& weights,
    const torch::Tensor& cu_seqlen_ks,
    const torch::Tensor& cu_seqlen_ke);

torch::Tensor fp8_paged_mqa_logits(
    const torch::Tensor& q_fp8,
    const torch::Tensor& kv_cache_fp8,
    const torch::Tensor& weights,
    const torch::Tensor& context_lens,
    const torch::Tensor& block_tables,
    const c10::optional<at::Tensor>& schedule_metadata,
    int64_t max_model_len);

torch::Tensor get_sparse_mqa_logits_metadata(
    const torch::Tensor& cu_seqlen_ks,
    const torch::Tensor& cu_seqlen_ke,
    int64_t num_kv_tokens,
    const torch::Tensor& sparse_kv_block_indices,
    at::ScalarType qk_dtype,
    int64_t sparse_block_kv,
    bool use_unaligned_ks = false);

torch::Tensor fp8_fp4_sparse_mqa_logits(
    const std::tuple<torch::Tensor, c10::optional<at::Tensor>>& q,
    const std::tuple<torch::Tensor, torch::Tensor>& kv,
    const torch::Tensor& weights,
    const torch::Tensor& metadata,
    int64_t num_max_sparse_blocks,
    int64_t sparse_block_kv,
    bool use_unaligned_ks = false);

torch::Tensor get_paged_sparse_mqa_logits_metadata(
    const torch::Tensor& context_lens,
    const torch::Tensor& block_table,
    const torch::Tensor& indices,
    int64_t page_kv,
    const torch::Tensor& sparse_kv_block_indices,
    at::ScalarType qk_dtype,
    int64_t sparse_block_kv);

torch::Tensor fp8_fp4_paged_sparse_mqa_logits(
    const std::tuple<torch::Tensor, c10::optional<at::Tensor>>& q,
    const torch::Tensor& fused_kv_cache,
    const torch::Tensor& weights,
    const torch::Tensor& metadata,
    int64_t num_max_sparse_blocks,
    int64_t sparse_block_kv);

} // namespace FLASH_NAMESPACE
