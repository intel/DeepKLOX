/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include <cstdint>

#include "../namespace_config.h"

// Plain-old-data launch parameters for the QSA (Qwen sparse attention) stage 4
// kernels: prefill bf16, prefill fp8, decode and its split-KV merge.
// Deliberately free of SYCL/CUTLASS/CuTe types (raw void* data pointers) so
// the dispatch site (qsa_sparse_attn_interface.cpp) can hand it to the
// per-HEAD_GROUP_NUM kernel instantiations without pulling in the kernel
// bodies.  Strides are in elements.

namespace FLASH_NAMESPACE {

// Shared by the host dispatch and the kernels.
// Tokens per attention tile: one DPAS N, one token per lane.
inline constexpr int kQsaTileTokens = 16;
// Upper bound on n_splits (the merge kernel keeps one weight per split in SLM).
inline constexpr int kQsaMaxSplits = 64;
// Largest block_topk whose full rows the prefill kernels walk in sorted block
// order (sort_blocks).
inline constexpr int kQsaSortMaxBlocks = 512;

struct QsaSparseAttnParams {
  // ---- inputs -----------------------------------------------------------
  const void *q_ptr; // [rows, num_heads, head_dim] bf16
  // [num_pages, page_size, num_kv_heads, head_dim] bf16 or float8_e4m3fn;
  // the kernel instantiation fixes the element type.
  const void *k_cache;
  const void *v_cache;
  // [rows, topk] int32 token ids produced by expand_qsa_block_indices, -1
  // padded.  Shared across KV heads (QSA scores with a single indexer head
  // group).
  const int32_t *idx_ptr;
  const int32_t *bt_ptr;  // [num_requests, page_table_width] block_table
  const int32_t *t2r_ptr; // [rows] token_to_req

  // ---- outputs ----------------------------------------------------------
  void *o_ptr; // [rows, num_heads, head_dim] bf16
  const void *g_ptr; // [rows, num_heads, head_dim] bf16 optional output_gate
  // Decode only: split-KV partials, each normalised by its own split.
  float *po_ptr;   // [n_splits, rows, num_heads, head_dim] f32
  float *plse_ptr; // [n_splits, rows, num_heads] f32 (log2-space)

  int64_t sq_n, sq_h;          // q row / head strides
  int64_t skv_b, skv_p, skv_h; // k/v cache block / position / kv-head strides
  int64_t sidx_r;              // idx_ptr row stride
  int64_t sbt_r;               // block_table request stride
  int64_t so_n, so_h;          // out row / head strides
  int64_t sg_n, sg_h;          // output_gate row / head strides

  float sm_scale_log2; // sm_scale * log2(e), with the fp8 K dequant folded in
  float o_scale;       // fp8 V dequant scale applied to the output; 1 for bf16

  int rows;
  int num_heads;
  int num_kv_heads;
  int topk; // index width (2051 for Qwen3.8)
  int num_pages;
  int num_requests;
  int page_size;
  int page_shift; // log2(page_size), or -1 when page_size is not 2^n
  int page_mask;  // page_size - 1; only valid when page_shift >= 0
  int page_table_width;
  int n_splits;     // decode: work-groups per (row, kv head); 1 otherwise
  int local_splits; // decode: partitions inside each of those work-groups
  // output_gate on the bf16-rounded output with a bf16-rounded sigmoid
  // (rounded_gate_bf16) instead of on the fp32 output.
  bool round_before_gate;
  bool forced_override = false;
  // The params are a QsaSparseAttnBlockParams (block selections).
  bool blocks;
  bool short_k; // decode: 4 K loads in flight at immediate offsets
  bool wide_k;  // bf16 decode: issue all 16 K loads of a tile at once
  bool single_slice; // bf16 decode: 12 heads in one sub-group (LOCAL == 8)
};

// Extra arguments only for the measured 40-row decode specialization.
// The original parameter layout remains unchanged for every fallback kernel.
struct QsaSparseAttnFastDivParams : QsaSparseAttnParams {
  uint32_t page_multiplier;
  uint32_t page_divisor_shift;
};

// qsa_sparse_paged_attention_blocks: idx_ptr holds [rows, block_topk] selected
// compression blocks, which the index read expands to token ids as vLLM's
// qsa_expand_mask_block_indices would.  The token-id kernels keep the smaller
// structs above.
struct QsaSparseAttnBlockParams : QsaSparseAttnFastDivParams {
  const int64_t *qpos_ptr;    // [rows] query positions
  const int32_t *seq_len_ptr; // [num_seqs] sequence lengths
  const int64_t *slot_ptr;    // [rows] slot mapping; a negative slot masks
  int block_topk;
  int ratio_shift; // log2(compress_ratio)
  int num_seqs;
  // prefill: [num_kv_heads, rows, block_topk] scratch for the rows
  // walked in sorted block order, a slice per (KV head, row); null: no row is.
  int32_t *sorted_ptr;
};

} // namespace FLASH_NAMESPACE
