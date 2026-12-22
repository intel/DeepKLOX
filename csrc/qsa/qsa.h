/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include <optional>
#include <tuple>
#include <vector>

#include <torch/all.h>

#include "../namespace_config.h"
#include "qsa_mqa_paged_params.h"
#include "qsa_sparse_attn_params.h"

namespace FLASH_NAMESPACE {

std::vector<torch::Tensor> qsa_prepare_xpu(
    const torch::Tensor &, const torch::Tensor &, const torch::Tensor &,
    const torch::Tensor &, const torch::Tensor &, const torch::Tensor &, double,
    torch::Tensor, torch::Tensor, const torch::Tensor &, const torch::Tensor &,
    const torch::Tensor &, const torch::Tensor &, torch::Tensor,
    const torch::Tensor &, const torch::Tensor &, int64_t,
    std::optional<std::vector<int64_t>>, std::optional<int64_t>,
    const torch::Tensor &, const torch::Tensor &, const torch::Tensor &, double,
    torch::Tensor, const torch::Tensor &, double, double);

at::Tensor qsa_mqa_paged_fp8(
    const at::Tensor &, const at::Tensor &, const at::Tensor &,
    const at::Tensor &, const at::Tensor &, int64_t,
    std::optional<int64_t>, std::optional<double>);

// Stage 4 attention kernels (Xe3P only), defined in xe_3/qsa_prefill_kernel.hpp
// and xe_3/qsa_decode_kernel.hpp and instantiated per HEAD_GROUP_NUM by
// generate_qsa_kernels.py:
//
//   run_qsa_prefill_bf16 : bf16 KV, one pass per row (n_splits == 1)
//   run_qsa_prefill_fp8  : float8_e4m3fn KV, one pass per row
//   run_qsa_decode       : bf16 KV, split-KV over params.n_splits work-groups
//                          per row, then launch_qsa_merge_splitkv
//   run_qsa_decode_fp8   : the same decode kernel over a float8_e4m3fn KV
//
// qsa_sparse_attn_interface.cpp picks one; see select_qsa_kernel there.
template <class KERNEL_TRAITS>
void run_qsa_prefill_bf16(const QsaSparseAttnParams &p);
template <class KERNEL_TRAITS>
void run_qsa_prefill_fp8(const QsaSparseAttnParams &p);
template <class KERNEL_TRAITS>
void run_qsa_prefill_mxfp4(const QsaSparseAttnParams &p);
template <class KERNEL_TRAITS>
void run_qsa_decode(const QsaSparseAttnParams &p);
template <class KERNEL_TRAITS>
void run_qsa_decode_fp8(const QsaSparseAttnParams &p);
template <class KERNEL_TRAITS>
void run_qsa_decode_mxfp4(const QsaSparseAttnParams &p);

// Split-KV merge (xe_3/qsa_merge_kernel.hpp, instantiated in qsa_merge.cpp);
// independent of HEAD_GROUP_NUM.
template <int HeadDim>
void launch_qsa_merge_splitkv(const QsaSparseAttnParams &p);

// Public entry point (registered in csrc/flash_api.cpp).  Mirrors the upstream
// Triton wrapper qsa_sparse_paged_attention() one-for-one, including argument
// order and the [num_rows, topk_width] (KV-head-shared) index tensor.  K/V are
// bf16, or float8_e4m3fn with the per-tensor host dequant scales k_scale /
// v_scale (default 1).
at::Tensor qsa_sparse_paged_attention(
    const at::Tensor &q, const at::Tensor &k_cache, const at::Tensor &v_cache,
    const at::Tensor &logical_indices, const at::Tensor &block_table,
    const at::Tensor &token_to_req, std::optional<double> sm_scale,
    std::optional<at::Tensor> out, std::optional<double> k_scale,
    std::optional<double> v_scale, std::optional<double> q_scale,
    const std::optional<at::Tensor> &output_gate = std::nullopt,
    bool round_before_gate = false);

// qsa_sparse_paged_attention over vLLM's selected compression blocks
// [num_rows, block_topk], which the kernels expand to token ids in their
// index read exactly as vLLM's qsa_expand_mask_block_indices does (masked by
// a negative slot_mapping entry), so no expanded index tensor is written.
at::Tensor qsa_sparse_paged_attention_blocks(
    const at::Tensor &q, const at::Tensor &k_cache, const at::Tensor &v_cache,
    const at::Tensor &selected_blocks, const at::Tensor &query_positions,
    const at::Tensor &seq_lens, const at::Tensor &slot_mapping,
    int64_t compress_ratio, const at::Tensor &block_table,
    const at::Tensor &token_to_req, std::optional<double> sm_scale,
    std::optional<at::Tensor> out, std::optional<double> k_scale,
    std::optional<double> v_scale,
    const std::optional<at::Tensor> &output_gate = std::nullopt,
    bool round_before_gate = false, bool blocks_ascending = false);

// Public entry point (registered in csrc/flash_api.cpp).  Mirrors the upstream
// Triton wrapper qsa_mqa_paged() one-for-one, returning the logits.
// `visible_blocks` is an int32 [rows] input: the populated compressed length
// per row, which the attention-metadata builder already computes.
at::Tensor qsa_mqa_paged(const at::Tensor &q, const at::Tensor &k_cache,
                         const at::Tensor &page_table,
                         const at::Tensor &token_to_req,
                         const at::Tensor &visible_blocks,
                         std::optional<int64_t> num_columns,
                         std::optional<double> score_scale);

} // namespace FLASH_NAMESPACE
