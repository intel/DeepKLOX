/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include "../../flash.h"
#include "../../utils.h"
#include "flash_mla_persistent.h"

#include <ATen/ATen.h>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace FLASH_NAMESPACE::mla_v4e {

// Cap power-of-2 page_block_size at 2^16 = 65,536 rows so within-page byte
// offsets ((id & page_mask) * row_bytes <= 34.6 MiB) never wrap uint32_t.
inline constexpr int kMaxV4ePageShift = 16;

inline int v4e_topk_tiles(int topk, int extra_topk) {
  constexpr int tile = SPARSE_MLA_DECODE_FUSED_B_TOPK;
  const int main_tiles =
      topk > 0 ? static_cast<int>((int64_t(topk) + tile - 1) / tile) : 0;
  const int extra_tiles =
      extra_topk > 0 ? static_cast<int>((int64_t(extra_topk) + tile - 1) / tile)
                     : 0;
  return main_tiles + extra_tiles;
}

inline uint32_t v4e_row_bytes(const XPUSparseAttnFwdParams &p) {
  if (p.kv_v41)
    return uint32_t(KVCacheFormat<ModelType::V41>::kHeadBytes);
  if (p.kv_fp8) {
    return (p.d_qk == 576)
               ? uint32_t(KVCacheFormat<ModelType::V32>::kHeadBytes)
               : uint32_t(
                     KVCacheFormat<ModelType::V32_NO_ROPE_RAW>::kHeadBytes);
  }
  return uint32_t(p.d_qk * 2);
}

// V4E divides dynamic softmax headroom smx_tau_for_tiles (>= 8.0f) by
// (sm_scale * LOG_2_E) in FP32; gate out nonpositive, tiny (< 1e-6), or
// overflow-prone scales so the reciprocal stays well within normal FP32 range.
inline bool v4e_sm_scale_valid(float sm_scale) {
  constexpr float kMinV4eSmScale = 1e-6f;
  return sm_scale >= kMinV4eSmScale && std::isfinite(sm_scale * LOG_2_E);
}

// Persistent / Split-K kernels keep softmax weights P <= 1 via dynamic
// smx_tau_for_tiles (>= 8.0f) and accumulate P V in FP32: values up to 2^110
// fit over 2^17 key slots a token.
inline bool v4e_key_slots_valid(int topk, int extra_topk) {
  constexpr int64_t kMaxV4eKeySlots = int64_t{1} << 17;
  return static_cast<int64_t>(topk) + extra_topk <= kMaxV4eKeySlots;
}

inline bool v4e_hq_ok(int h_q, bool active_extra_mxfp4) {
  if (h_q == 16 || h_q == 32)
    return !active_extra_mxfp4;
  if (h_q < 64 || (h_q % 64) != 0)
    return false;
  const int hg = h_q / 64;
  return hg <= 32 && ((hg & (hg - 1)) == 0);
}

// Self-contained V4E precondition check on XPUSparseAttnFwdParams.
// `allow_fused` honors DEEPKLOX_SPARSE_PREFILL_DISABLE_FUSED without blocking
// padded BF16 KV views (kv.stride(0) > d_qk) that set p.fused_prefill=false.
inline bool sparse_mla_v4e_supports(const XPUSparseAttnFwdParams &p,
                                    bool is_prefill, bool allow_fused = true) {
  if (!allow_fused || p.fused_persistent)
    return false;
  if (p.kv_v41 && p.kv_fp8)
    return false;
  if (p.h_kv != 1 || (p.d_qk != 512 && p.d_qk != 576) || p.d_v != 512)
    return false;
  if (p.d_qk == 576 && p.kv_v41)
    return false;
  if (p.s_q <= 0 || p.s_kv <= 0 || p.topk <= 0 || p.extra_topk < 0)
    return false;
  if (p.length_rows < 1 || (p.s_q % p.length_rows) != 0)
    return false;
  if (p.stride_q_h_q != p.d_qk || p.stride_q_s_q != p.h_q * p.d_qk)
    return false;
  if (!p.q || !p.kv || !p.indices || !p.out)
    return false;
  if (reinterpret_cast<std::uintptr_t>(p.q) % 64 != 0 ||
      reinterpret_cast<std::uintptr_t>(p.out) % 64 != 0 ||
      reinterpret_cast<std::uintptr_t>(p.kv) % 16 != 0)
    return false;
  if (p.stride_indices_s_q < p.topk)
    return false;
  if (!v4e_sm_scale_valid(p.sm_scale) ||
      !v4e_key_slots_valid(p.topk, p.extra_topk))
    return false;
  const bool active_extra_mxfp4 = p.extra_kv_mxfp4 && p.extra_topk > 0;
  if (!v4e_hq_ok(p.h_q, active_extra_mxfp4))
    return false;
  const int hg = (p.h_q >= 64) ? (p.h_q / 64) : 1;
  if (static_cast<int64_t>(p.s_q) * static_cast<int64_t>(hg) >
      std::numeric_limits<int>::max())
    return false;

  const uint32_t row_bytes = v4e_row_bytes(p);
  const bool is_bf16 = !p.kv_v41 && !p.kv_fp8;
  if (is_bf16 && p.d_qk == 576 && p.h_q >= 64)
    return false;
  const bool paged = !is_bf16 && (p.page_block_size > 0);
  if (p.kv_v41) {
    if (!paged || (p.page_block_size & (p.page_block_size - 1)) != 0 ||
        p.page_block_shift < 0 || p.page_block_shift > kMaxV4ePageShift ||
        p.stride_kv_block <
            static_cast<int64_t>(p.page_block_size) * row_bytes ||
        p.stride_kv_block % 16 != 0)
      return false;
  } else if (p.kv_fp8) {
    if (paged) {
      const bool flat_raw = p.stride_kv_block ==
                            static_cast<int64_t>(p.page_block_size) * row_bytes;
      if ((p.page_block_size & (p.page_block_size - 1)) != 0 ||
          p.stride_kv_block <
              static_cast<int64_t>(p.page_block_size) * row_bytes ||
          p.stride_kv_block % 16 != 0 ||
          (!flat_raw &&
           (p.page_block_shift < 0 || p.page_block_shift > kMaxV4ePageShift)))
        return false;
    } else if (p.stride_kv_s_kv != static_cast<int>(row_bytes)) {
      return false;
    }
  } else {
    if (p.page_block_size > 1 || p.stride_kv_s_kv < p.d_qk ||
        (static_cast<int64_t>(p.stride_kv_s_kv) * 2) % 16 != 0)
      return false;
  }

  if (p.extra_topk > 0) {
    if (is_bf16 || (p.extra_kv_mxfp4 && !p.kv_v41) || !p.extra_kv ||
        !p.extra_indices || p.extra_s_kv <= 0 || p.extra_page_block_size <= 0 ||
        (p.extra_page_block_size & (p.extra_page_block_size - 1)) != 0 ||
        p.extra_page_block_shift < 0 ||
        p.extra_page_block_shift > kMaxV4ePageShift)
      return false;
    const uint32_t extra_rb =
        p.extra_kv_mxfp4 ? uint32_t(SparseMxfp4Layout::kHeadBytes) : row_bytes;
    if (reinterpret_cast<std::uintptr_t>(p.extra_kv) % 16 != 0 ||
        p.stride_extra_kv_block <
            static_cast<int64_t>(p.extra_page_block_size) * extra_rb ||
        p.stride_extra_kv_block % 16 != 0 ||
        p.stride_extra_indices_s_q < p.extra_topk ||
        p.stride_extra_indices_s_q > 0x7FFFFFFF)
      return false;
  }
  if (!is_prefill && p.h_q == 16) {
    const int cores = std::max(1, query_sm_count(p.queue));
    const int topk_blocks = v4e_topk_tiles(p.topk, p.extra_topk);
    if (static_cast<int64_t>(p.s_q) * static_cast<int64_t>(topk_blocks) <=
        cores)
      return false;
  }
  if (!sparse_mla_v4_splitk_enabled()) {
    const int units = p.s_q * hg;
    const int tiles = v4e_topk_tiles(p.topk, p.extra_topk);
    const int cores = p.num_sm > 0 ? p.num_sm : 32;
    if (4 * units < 3 * cores && tiles > 4 * std::max(units - 1, 1))
      return false;
  }
  return true;
}

inline void sparse_mla_v4e_launch(const XPUSparseAttnFwdParams &p,
                                  const at::TensorOptions &opts,
                                  bool is_prefill) {
  const uint32_t row_bytes = v4e_row_bytes(p);
  const bool is_bf16 = !p.kv_v41 && !p.kv_fp8;
  const bool paged = !is_bf16 && (p.page_block_size > 0);
  const bool flat_raw =
      paged && p.kv_fp8 &&
      p.stride_kv_block == static_cast<int64_t>(p.page_block_size) * row_bytes;
  const uint32_t p_shift =
      (paged && !flat_raw) ? uint32_t(p.page_block_shift) : 0u;
  const uint32_t p_mask =
      (paged && !flat_raw) ? uint32_t(p.page_block_size - 1) : 0u;
  const int64_t kv_blk_stride =
      (paged && !flat_raw)
          ? p.stride_kv_block
          : (is_bf16 ? static_cast<int64_t>(p.stride_kv_s_kv) * 2
                     : static_cast<int64_t>(row_bytes));
  const bool has_extra = (p.extra_topk > 0);
  const uint32_t ep_shift =
      has_extra ? uint32_t(p.extra_page_block_shift) : p_shift;
  const uint32_t ep_mask =
      has_extra ? uint32_t(p.extra_page_block_size - 1) : p_mask;
  const int64_t extra_blk_stride = has_extra ? p.stride_extra_kv_block : 0;

  const int heads_per_unit = (p.h_q >= 64) ? 64 : p.h_q;
  const int head_groups = (p.h_q >= 64) ? (p.h_q / 64) : 1;
  const int total_units = p.s_q * head_groups;
  const int cores = std::max(1, query_sm_count(p.queue));
  const int total_blocks = v4e_topk_tiles(p.topk, p.extra_topk);
  const bool use_hsplit_splitk =
      (heads_per_unit < 64 || row_bytes == 1152u || row_bytes == 656u ||
       (total_units > cores / 4 && total_units <= cores / 2) ||
       (static_cast<int64_t>(total_units) * total_blocks <= cores));
  const FlashMlaSplitKPlan sk_plan =
      plan_flash_mla_splitk(p.queue, total_units, p.topk, p.extra_topk,
                            /*need_max_logits=*/p.max_logits != nullptr,
                            heads_per_unit, use_hsplit_splitk);
  at::Tensor splitk_ws;
  if (sk_plan.split_wgs > 1 && sk_plan.workspace_bytes > 0) {
    splitk_ws =
        torch::empty({sk_plan.workspace_bytes}, opts.dtype(torch::kUInt8));
  }
  FlashMlaPersistentParams vp{
      p.queue,
      p.q,
      reinterpret_cast<const uint8_t *>(p.kv),
      p.indices,
      p.topk_length,
      p.attn_sink,
      p.out,
      p.max_logits,
      p.lse,
      has_extra ? p.extra_kv : nullptr,
      has_extra ? p.extra_indices : nullptr,
      has_extra ? p.extra_topk_length : nullptr,
      p.s_q,
      p.s_kv,
      has_extra ? p.extra_s_kv : 0,
      p.topk,
      p.extra_topk,
      p.length_rows,
      static_cast<int64_t>(p.stride_indices_s_q),
      has_extra ? p.stride_extra_indices_s_q : 0,
      kv_blk_stride,
      extra_blk_stride,
      p.sm_scale_div_log2,
      splitk_ws.defined() ? splitk_ws.data_ptr() : nullptr,
      sk_plan.workspace_bytes,
      sk_plan.split_wgs,
      head_groups,
      heads_per_unit,
      p_shift,
      p_mask,
      ep_shift,
      ep_mask,
      row_bytes,
      has_extra && p.extra_kv_mxfp4,
      is_prefill,
  };
  if (row_bytes == 1152u) {
    launch_flash_mla_bf16_hsplit_576(vp);
  } else if (row_bytes == 656u) {
    launch_flash_mla_bf16_hsplit_v32(vp);
  } else if (heads_per_unit < 64 ||
             (use_hsplit_splitk && sk_plan.split_wgs > 1 &&
              splitk_ws.defined())) {
    launch_flash_mla_bf16_hsplit_narrow(vp);
  } else if (sk_plan.split_wgs > 1 && splitk_ws.defined()) {
    launch_flash_mla_bf16_splitk(vp);
  } else if (row_bytes != 1024u && is_cri_sku1(p.queue)) {
    launch_flash_mla_bf16_dsplit(vp);
  } else {
    launch_flash_mla_bf16_hsplit(vp);
  }
}

} // namespace FLASH_NAMESPACE::mla_v4e
