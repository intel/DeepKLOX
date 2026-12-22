/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include "../../namespace_config.h"

#include <sycl/sycl.hpp>

#include <cstdint>
#include <cstdlib>

namespace FLASH_NAMESPACE {

inline bool sparse_mla_v4_enabled() {
  static const bool enabled = [] {
    const char *env = std::getenv("DEEPKLOX_SPARSE_PREFILL_V4");
    return env == nullptr || env[0] != '0';
  }();
  return enabled;
}

inline bool sparse_mla_v4_splitk_enabled() {
  static const bool enabled = [] {
    const char *env = std::getenv("DEEPKLOX_SPARSE_PREFILL_V4_SPLITK");
    return env == nullptr || env[0] != '0';
  }();
  return enabled;
}

struct FlashMlaPersistentParams {
  sycl::queue &queue;
  const void *q;
  const uint8_t *kv;
  const int32_t *indices;
  const int32_t *topk_length;
  const float *attn_sink;
  void *out;
  float *max_logits;
  float *lse;
  const uint8_t *extra_kv;
  const int32_t *extra_indices;
  const int32_t *extra_topk_length;
  int s_q;
  int s_kv;
  int extra_s_kv;
  int topk;
  int extra_topk;
  int length_rows;
  int64_t stride_indices_s_q;
  int64_t stride_extra_indices_s_q;
  int64_t stride_kv_block;
  int64_t stride_extra_kv_block;
  float sm_scale_div_log2;
  void *splitk_workspace = nullptr;
  int64_t splitk_workspace_bytes = 0;
  int splitk_wgs = 1;
  int head_groups = 1;
  int heads_per_unit = 64;
  uint32_t page_shift = 6;
  uint32_t page_mask = 63;
  uint32_t extra_page_shift = 6;
  uint32_t extra_page_mask = 63;
  uint32_t row_bytes = 528;
  bool extra_kv_mxfp4 = false;
  bool is_prefill = false;
};

struct FlashMlaSplitKPlan {
  int split_wgs = 1;
  int64_t workspace_bytes = 0;
};

// Host-known Split-K planner (100% XPUGraph compatible). Returns split_wgs > 1
// and required torch-allocated workspace size when s_q * head_groups is small
// enough to leave XeCores idle and splitting saves enough tiles to beat K2.
FlashMlaSplitKPlan plan_flash_mla_splitk(const sycl::queue &q, int s_q_units,
                                         int topk, int extra_topk,
                                         bool need_max_logits,
                                         int heads_per_unit = 64,
                                         bool use_hsplit_splitk = false);

// Stateless single-launch (or 2-kernel Split-K for tiny s_q * head_groups)
// persistent warp-specialized MXFP8 / raw512 / bf16_512 sparse MLA kernels for
// Intel Xe3P (CRI).
// Preconditions (checked by caller in sparse_mla_fwd.cpp):
//   - Xe3P device; either h_q in {16, 32} (heads_per_unit = h_q, head_groups =
//     1) or h_q = 64 * head_groups where head_groups is a power of 2 in [1, 32]
//     (heads_per_unit = 64); d_qk == 512, d_v == 512, power-of-2
//     page_block_size <= 65536 (page_shift <= 16; flat caches use shift=0)
//   - q: contiguous [s_q, h_q, 512] bfloat16; out: contiguous [s_q, h_q, 512]
//     bfloat16
//   - kv (and optional extra_kv): V4.1 paged MXFP8 (row_bytes == 528, optional
//     V4.1 MXFP8 or V4.1 MXFP4 272 B extra_kv for h_q >= 64), V32_NO_ROPE_RAW
//     unscaled FP8 (row_bytes == 512), or flat BF16 (row_bytes == 1024), 16 B
//     aligned
//   - indices (and optional extra_indices): int32 with contiguous last dim
//   - s_q > 0, s_kv > 0, topk > 0; max_logits and lse may be nullptr

// Persistent pure-BF16 sparse MLA kernels (all run on every Xe3P device):
//   - bf16_dsplit        : exact BF16 QK, D-split (FP8/MXFP4 SLM, h>=64)
//   - bf16_hsplit        : exact BF16 QK, H-split (BF16 SLM, h>=64)
//   - bf16_hsplit_narrow : exact BF16 QK, H-split (BF16 SLM, h_q in {16, 32},
//                          unsplit or Split-K + K2 reduction)
//   - bf16_splitk        : exact BF16 QK cross-XeCore Split-K (tiny s_q, h>=64)
void launch_flash_mla_bf16_dsplit(const FlashMlaPersistentParams &params);
void launch_flash_mla_bf16_hsplit(const FlashMlaPersistentParams &params);
void launch_flash_mla_bf16_hsplit_narrow(
    const FlashMlaPersistentParams &params);
void launch_flash_mla_bf16_hsplit_576(const FlashMlaPersistentParams &params);
void launch_flash_mla_bf16_hsplit_v32(const FlashMlaPersistentParams &params);
void launch_flash_mla_bf16_splitk(const FlashMlaPersistentParams &params);
void launch_flash_mla_bf16_splitk2(const FlashMlaPersistentParams &params);

} // namespace FLASH_NAMESPACE
