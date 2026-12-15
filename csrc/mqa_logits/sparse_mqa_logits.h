/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include <torch/all.h>

#include "../namespace_config.h"

namespace FLASH_NAMESPACE {

// Metadata int32 [rows, kSparseMqaMetaHeader + S]: row r = {n_valid_blocks, token_offset, base_tile, tag,
// sparse block indices...}. Built once per step and shared by all indexer layers.
constexpr int64_t kSparseMqaMetaHeader = 4;

// Header column 3: the build configuration. The kernel compares it with the call's
// configuration on device (no host sync) and writes NaN rows on a mismatch.
inline int32_t sparse_mqa_meta_tag(int64_t sparse_block_kv, bool use_unaligned_ks, bool is_paged) {
    return int32_t(0x53510000) | int32_t(sparse_block_kv) | (use_unaligned_ks ? 0x100 : 0) | (is_paged ? 0x200 : 0);
}

torch::Tensor get_sparse_mqa_logits_metadata_xe3p(
    const torch::Tensor& cu_seqlen_ks,
    const torch::Tensor& cu_seqlen_ke,
    int64_t num_kv_tokens,
    const torch::Tensor& sparse_kv_block_indices,  // [rows, S] int32
    int64_t sparse_block_kv,
    bool use_unaligned_ks);

// Paged metadata int32 [rows, kSparseMqaMetaHeader + 2 * S]: row r = {n_valid_blocks, 0, 0, tag,
// (page, row-in-page) per sparse block...}, resolved through the block table. Blocks past the
// end of the table get page -1, which the kernel reports as NaN.
torch::Tensor get_paged_sparse_mqa_logits_metadata_xe3p(
    const torch::Tensor& context_lens,       // [rows] int32
    const torch::Tensor& block_table,        // [rows, max_pages] int32
    int64_t page_kv,
    const torch::Tensor& sparse_kv_block_indices,  // [rows, S] int32, context-relative
    int64_t sparse_block_kv);

// is_paged: kv is the fused cache uint8 [pages, page_kv, 1, D + 4] and kv_sf is unused.
torch::Tensor sparse_mqa_logits_xe3p(
    const torch::Tensor& q,        // [rows, 32, 64] packed MXFP4 or [rows, 32, 128] e4m3
    const torch::Tensor& q_sf,     // [rows, 32] int32 packed UE8M0
    const torch::Tensor& kv,       // [num_kv, 64] packed MXFP4 or [num_kv, 128] e4m3
    const torch::Tensor& kv_sf,    // [num_kv] int32 packed UE8M0
    const torch::Tensor& weights,  // [rows, 32] bf16, stride(1) == 1
    const torch::Tensor& metadata,
    bool is_fp4,
    int64_t num_max_sparse_blocks,
    int64_t sparse_block_kv,
    bool use_unaligned_ks,
    bool is_paged = false);

} // namespace FLASH_NAMESPACE
