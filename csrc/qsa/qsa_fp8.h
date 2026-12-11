/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include <cstdint>
#include <optional>

#include <torch/all.h>

#include "../namespace_config.h"

namespace FLASH_NAMESPACE {

// FP8 fused prefill parameters.  K and V are read in place from the paged
// E4M3 cache, [num_pages, page_size, num_kv_heads, head_dim] with contiguous
// pages, so a physical token index addresses both.
struct QsaFp8Params {
  const void *q_ptr;
  const void *k_cache;
  const void *v_cache;
  const int32_t *idx_ptr;
  const int32_t *bt_ptr;
  const int32_t *t2r_ptr;
  void *o_ptr;

  // Element strides; for the E4M3 operands an element is a byte.
  int64_t sq_n, sq_h, so_n, so_h, sidx_r, sbt_r;
  int64_t skv_p, skv_h; // cache token / kv-head strides
  // ceil(2^40 / page_size): page = (token * page_magic) >> 40, exact for
  // token < 2^24 and page_size <= 2^16.
  uint64_t page_magic;
  float sm_scale_log2, q_scale, k_scale, v_scale;
  int num_tokens, page_size, num_kv_heads, topk, rows;
  // Upstream validity contract: a row whose request is outside
  // [0, num_requests) (e.g. cudagraph padding, token_to_req == -1) and a
  // token whose page is outside the page table or maps to a physical page
  // outside the cache are "not selected".
  int num_requests, page_table_width, num_pages;
};

template <class KERNEL_TRAITS>
void run_qsa_fp8_sparse_prefill(const QsaFp8Params &p);

at::Tensor qsa_full_fp8_paged_attention(
    const at::Tensor &q, const at::Tensor &k_cache, const at::Tensor &v_cache,
    const at::Tensor &logical_indices, const at::Tensor &block_table,
    const at::Tensor &token_to_req, std::optional<double> sm_scale,
    std::optional<at::Tensor> out, std::optional<double> q_scale,
    std::optional<double> k_scale, std::optional<double> v_scale);

} // namespace FLASH_NAMESPACE
