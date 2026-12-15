/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
/******************************************************************************
 * Parameters for the QSA MQA paged scoring kernel.
 *
 * Plain POD only: this header is included by both host interface code and
 * device kernels, so it must not pull in SYCL / CuTe types.
 ******************************************************************************/
#pragma once

#include <cstdint>

#include "../namespace_config.h"

namespace FLASH_NAMESPACE {

// FP8 prefill scoring uses packed per-request query ranges.
struct QsaMqaPagedFp8Params {
  // Inputs (all FP8 E4M3 for q/k_cache).
  const void *q_ptr;          // [rows, num_heads, head_dim]
  const void *k_cache_ptr;    // [num_pages, page_size, 1, head_dim]
  const int32_t *page_table_ptr;     // [num_requests, page_table_width]
  const int32_t *query_start_loc_ptr; // [num_requests + 1], packed row offsets
  const int32_t *visible_blocks_ptr; // [rows], precomputed visible columns
  const uint64_t *compact_tile_map_ptr; // [compact_row_tiles] packed (req | tile<<32), null for rect

  // Output.
  float *logits_ptr;          // [rows, num_columns], fp32

  // Strides in elements.
  int64_t q_row_stride;
  int64_t q_head_stride;
  int64_t k_page_stride;
  int64_t k_pos_stride;
  int64_t page_table_stride;
  int64_t logits_row_stride;

  float inv_score_divisor;

  int rows;
  int num_columns;
  int num_pages;
  int num_requests;
  int max_query_len;
  int page_size;
  int page_table_width;
};

// Scores every compressed KV column of a request against the indexer queries of
// a row: logits[row, col] = sum_h relu(dot(K[col], Q[row, h])) / score_divisor,
// masked to -inf past the row's visible compressed length.
struct QsaMqaPagedParams {
  // Inputs.
  const void *q_ptr;          // [rows, num_heads, head_dim], bf16
  const void *k_cache_ptr;    // [num_pages, page_size, 1, head_dim], bf16
  const int32_t *page_table_ptr;   // [num_requests, page_table_width]
  const int32_t *token_to_req_ptr; // [rows]
  // Populated compressed columns per row, computed by the caller. Values past
  // num_columns are clamped here; negative values score nothing.
  const int32_t *visible_ptr;      // [rows], int32

  // Outputs.
  float *logits_ptr;          // [rows, num_columns], fp32

  // Strides in elements.
  int64_t q_row_stride;
  int64_t q_head_stride;
  int64_t k_page_stride;
  int64_t k_pos_stride;
  int64_t page_table_stride;
  int64_t logits_row_stride;

  float inv_score_divisor;

  int rows;
  int num_columns;
  int num_pages;
  int num_requests;
  int page_size;
  int page_shift;        // log2(page_size), or -1 when page_size is not 2^n.
  int page_table_width;

  // Set when every K row this kernel touches is naturally aligned for the
  // widened (vector) load path.
  int k_vector_aligned;

  // Xe3P DPAS kernel: load K L2-uncached (streamed) because the footprint it
  // may touch exceeds the L2; otherwise keep it L2-cached for reuse across
  // rows sharing pages.
  int k_stream;

  // Xe3P DPAS kernel: query rows one work-group scores together, so that one
  // gather of a K column feeds that many rows (the DPAS repeat count).  1 when
  // rows do not share requests (decode).
  int rows_per_block;

  // Xe3P DPAS kernel: 16-column groups one sub-group walks, which is how often
  // it re-reads Q and the row metadata.
  int col_groups;

  // Xe3P DPAS kernel: store the logits with a non-allocating cache policy, so
  // that the (write-only, far larger than the L2) output does not evict the K
  // and Q every sub-group re-reads.
  int logits_stream;
};

} // namespace FLASH_NAMESPACE
