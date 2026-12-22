/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include "../../../namespace_config.h"
#include "../../../sycl_launch.h"
#include "../../../utils.h"
#include "../flash_mla_persistent.h"
#include "slm.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace FLASH_NAMESPACE {
namespace common {
namespace detail {

// DEEPKLOX_SPARSE_PREFILL_V4_TEAMS=0 disables 2-team (32-SG IntraCore32)
// scheduling and keeps 1 team per work-group. Read once.
inline bool sparse_v4_teams_enabled() {
  static const bool enabled = [] {
    const char *env = std::getenv("DEEPKLOX_SPARSE_PREFILL_V4_TEAMS");
    return env == nullptr || env[0] != '0';
  }();
  return enabled;
}

// Overflow-safe int64 ceil_div returning int (guards topk near INT_MAX).
inline int ceil_div_i64(int a, int b) {
  return a > 0 ? static_cast<int>(cute::ceil_div(int64_t(a), int64_t(b))) : 0;
}

// Overflow-safe check that max byte offset across all power-of-2 pages
// (or flat rows when page_shift == 0, page_mask == 0) fits u32; larger caches
// use the 64-bit WideKv variant.
inline bool page_offsets_fit_u32(int64_t s_kv, int64_t stride,
                                 uint32_t page_shift, uint32_t page_mask,
                                 uint32_t row_bytes) {
  if (s_kv <= 0)
    return true;
  if (stride < 0 || uint64_t(stride) > 0xFFFFFFFFull)
    return false;
  const uint64_t pages = uint64_t(s_kv - 1) >> page_shift;
  const uint64_t tail =
      uint64_t(page_mask) * uint64_t(row_bytes) + uint64_t(row_bytes);
  if (tail > 0xFFFFFFFFull)
    return false;
  if (pages > 0 && uint64_t(stride) > (0xFFFFFFFFull - tail) / pages) {
    return false;
  }
  return pages * uint64_t(stride) + tail <= 0xFFFFFFFFull;
}

struct LaunchFlags {
  bool wide_kv;
};

inline void validate_params(const FlashMlaPersistentParams &p) {
  const bool is_bf16_row =
      (p.row_bytes == kBf16RowBytes || p.row_bytes == kBf16_576RowBytes);
  TORCH_CHECK(p.row_bytes == kRowBytes || p.row_bytes == kRaw512RowBytes ||
                  p.row_bytes == kFp8V32RowBytes || is_bf16_row,
              "flash_mla_persistent: row_bytes must be 528 (V4.1 MXFP8), 512 "
              "(V32_NO_ROPE_RAW), 656 (V3.2 fp8_ds_mla), 1024 (bf16_512), or "
              "1152 (bf16_576)");
  TORCH_CHECK(!p.extra_kv_mxfp4 || p.row_bytes == kRowBytes,
              "flash_mla_persistent: extra_kv_mxfp4 requires V4.1 MXFP8 main "
              "cache");
  TORCH_CHECK(!is_bf16_row || p.extra_topk == 0,
              "flash_mla_persistent: bf16_512/bf16_576 do not support "
              "extra_kv");
  TORCH_CHECK(p.heads_per_unit == 64 || p.heads_per_unit == 32 ||
                  p.heads_per_unit == 16,
              "flash_mla_persistent: heads_per_unit must be 16, 32, or 64");
  TORCH_CHECK(
      p.heads_per_unit == 64 ||
          (p.head_groups == 1 && (!p.extra_kv_mxfp4 || p.extra_topk == 0)),
      "flash_mla_persistent: h_q < 64 requires head_groups == 1 and "
      "non-MXFP4 extra_kv");
  TORCH_CHECK(p.head_groups >= 1 && (p.head_groups & (p.head_groups - 1)) == 0,
              "flash_mla_persistent: head_groups must be a power of 2");
  TORCH_CHECK(int64_t(p.s_q) * int64_t(p.head_groups) <=
                  std::numeric_limits<int>::max(),
              "flash_mla_persistent: s_q * head_groups exceeds int32 range");
  TORCH_CHECK(p.page_shift <= kMaxPageShift &&
                  p.page_mask == ((1u << p.page_shift) - 1u),
              "flash_mla_persistent: page_shift must be <= 16 (page_size <= "
              "65536) and power-of-2");
  const int64_t min_page_stride =
      int64_t(p.page_mask + 1u) * int64_t(p.row_bytes);
  TORCH_CHECK(p.s_kv > 0, "flash_mla_persistent: s_kv must be > 0");
  TORCH_CHECK(p.q != nullptr && p.kv != nullptr && p.indices != nullptr &&
                  p.out != nullptr,
              "flash_mla_persistent: q, kv, indices, and out must be non-null");
  TORCH_CHECK(reinterpret_cast<std::uintptr_t>(p.q) % 64 == 0 &&
                  reinterpret_cast<std::uintptr_t>(p.out) % 64 == 0,
              "flash_mla_persistent: q and out must be 64-byte aligned");
  TORCH_CHECK(reinterpret_cast<std::uintptr_t>(p.kv) % 16 == 0 &&
                  p.stride_kv_block >= min_page_stride &&
                  p.stride_kv_block % 16 == 0,
              "flash_mla_persistent: kv must be 16-byte aligned with valid "
              "page stride");
  if (p.extra_topk > 0) {
    TORCH_CHECK(p.extra_page_shift <= kMaxPageShift &&
                    p.extra_page_mask == ((1u << p.extra_page_shift) - 1u),
                "flash_mla_persistent: extra_page_shift must be <= 16 "
                "(extra_page_size <= 65536) and power-of-2");
    const uint32_t extra_rb = p.extra_kv_mxfp4 ? kMxfp4RowBytes : p.row_bytes;
    const int64_t min_extra_stride =
        int64_t(p.extra_page_mask + 1u) * int64_t(extra_rb);
    TORCH_CHECK(p.extra_kv != nullptr && p.extra_indices != nullptr &&
                    p.extra_s_kv > 0,
                "flash_mla_persistent: extra_kv/extra_indices/extra_s_kv "
                "required when extra_topk > 0");
    TORCH_CHECK(reinterpret_cast<std::uintptr_t>(p.extra_kv) % 16 == 0 &&
                    p.stride_extra_kv_block >= min_extra_stride &&
                    p.stride_extra_kv_block % 16 == 0,
                "flash_mla_persistent: extra_kv must be 16-byte aligned with "
                "valid page stride");
  }
  TORCH_CHECK(p.sm_scale_div_log2 > 0.0f && std::isfinite(p.sm_scale_div_log2),
              "flash_mla_persistent: sm_scale_div_log2 must be finite and > 0");
}

// Use L1C_L2UC (.ca.uc.uc) for streaming single-token decode when KV rows are
// 64 B cache-line aligned without sub-CL scale loads, total reads and KV pool
// both exceed 2x L2, and average pool reuse is <= 2x (below the dirty-L2
// L2C-vs-L2UC crossover). Prefill, MTP/verify (length_rows > 1), multi-head-
// group reuse, dual-cache SWA, and misaligned/scaled layouts stay on L2C.
inline bool should_bypass_kv_l2(const FlashMlaPersistentParams &p) {
  constexpr uintptr_t kCacheLineBytes = 64;
  const bool cl_aligned_unscaled =
      p.row_bytes == kRaw512RowBytes && (p.row_bytes % kCacheLineBytes) == 0 &&
      (reinterpret_cast<uintptr_t>(p.kv) % kCacheLineBytes) == 0 &&
      (p.stride_kv_block % int64_t(kCacheLineBytes)) == 0;
  if (p.is_prefill || p.length_rows > 1 || p.head_groups > 1 ||
      p.extra_topk > 0 || !cl_aligned_unscaled)
    return false;
  const int64_t l2_bytes = static_cast<int64_t>(
      p.queue.get_device()
          .get_info<sycl::info::device::global_mem_cache_size>());
  if (l2_bytes <= 0)
    return false;
  const int64_t pool_bytes = int64_t(p.s_kv) * int64_t(p.row_bytes);
  const int64_t read_bytes =
      int64_t(p.s_q) * int64_t(p.topk) * int64_t(p.row_bytes);
  return pool_bytes >= 2ll * l2_bytes && read_bytes >= 2ll * l2_bytes &&
         read_bytes <= 2ll * pool_bytes;
}

inline LaunchFlags compute_launch_flags(const FlashMlaPersistentParams &p) {
  const uint32_t extra_rb = p.extra_kv_mxfp4 ? kMxfp4RowBytes : p.row_bytes;
  const bool wide_kv =
      !page_offsets_fit_u32(p.s_kv, p.stride_kv_block, p.page_shift,
                            p.page_mask, p.row_bytes) ||
      (p.extra_topk > 0 &&
       !page_offsets_fit_u32(p.extra_s_kv, p.stride_extra_kv_block,
                             p.extra_page_shift, p.extra_page_mask, extra_rb));
  return LaunchFlags{wide_kv};
}

// Precompute exact branchless unsigned division constants `(x * mul) >> shift`
// for `0 <= x < 2^31` and `d >= 1`.
inline void init_fast_udiv32(uint32_t d, uint32_t &mul, uint32_t &shift) {
  if (d <= 1u) {
    mul = 1u;
    shift = 0u;
    return;
  }
  const uint32_t l = 31u - uint32_t(__builtin_clz(d - 1u));
  const uint32_t sh = 32u + l;
  mul = uint32_t(((uint64_t(1) << sh) + uint64_t(d - 1u)) / d);
  shift = sh;
}

inline void populate_problem_args(ProblemArgs &a,
                                  const FlashMlaPersistentParams &p,
                                  int total_blocks) {
  const uint32_t hg = uint32_t(p.head_groups > 0 ? p.head_groups : 1);
  const uint32_t lr = uint32_t(p.length_rows > 0 ? p.length_rows : 1);
  a.q = reinterpret_cast<const cutlass::bfloat16_t *>(p.q);
  a.kv = reinterpret_cast<const uint8_t *>(p.kv);
  a.extra_kv = p.extra_topk > 0 ? reinterpret_cast<const uint8_t *>(p.extra_kv)
                                : reinterpret_cast<const uint8_t *>(p.kv);
  a.indices = p.indices;
  a.extra_indices = p.extra_topk > 0 ? p.extra_indices : p.indices;
  a.topk_length = p.topk_length;
  a.extra_topk_length = p.extra_topk > 0 ? p.extra_topk_length : nullptr;
  a.s_kv = uint32_t(p.s_kv);
  a.extra_s_kv = p.extra_topk > 0 ? uint32_t(p.extra_s_kv) : uint32_t(p.s_kv);
  a.topk = uint32_t(p.topk);
  a.extra_topk = uint32_t(p.extra_topk);
  a.stride_indices_s_q = int64_t(p.stride_indices_s_q);
  a.stride_extra_indices_s_q = p.extra_topk > 0
                                   ? int64_t(p.stride_extra_indices_s_q)
                                   : int64_t(p.stride_indices_s_q);
  a.sm_scale_log2 = p.sm_scale_div_log2;
  uint32_t hg_shift = 0u;
  for (uint32_t v = hg; v > 1u; v >>= 1) {
    ++hg_shift;
  }
  TORCH_CHECK(total_blocks >= 0 && total_blocks <= 65535,
              "flash_mla_persistent: total_blocks exceeds uint16 range");
  TORCH_CHECK(hg_shift <= 5u, "flash_mla_persistent: head_groups exceeds 32");
  const uint32_t extra_ps =
      p.extra_topk > 0 ? p.extra_page_shift : p.page_shift;
  const uint32_t has_sc = (p.row_bytes == kRowBytes) ? 1u : 0u;
  const uint32_t ex_fp4 = (p.extra_kv_mxfp4 && p.extra_topk > 0) ? 1u : 0u;
  const uint32_t is_bf16 = (p.row_bytes == kBf16RowBytes) ? 1u : 0u;
  a.s_q = uint32_t(p.s_q) * hg;
  a.total_blocks = uint16_t(total_blocks);
  a.layout_bits = uint16_t((hg_shift & 7u) | ((p.page_shift & 31u) << 3) |
                           ((extra_ps & 31u) << 8) | (has_sc << 13) |
                           (ex_fp4 << 14) | (is_bf16 << 15));
  const uint32_t lr_eff = lr * hg;
  if (lr_eff >= a.s_q && lr_eff > 1u) {
    a.length_rows_mul = 0u;
    a.length_rows_shift = 0u;
  } else {
    init_fast_udiv32(lr_eff, a.length_rows_mul, a.length_rows_shift);
  }
  a.stride_kv_block = p.stride_kv_block;
  a.stride_extra_kv_block =
      p.extra_topk > 0 ? p.stride_extra_kv_block : p.stride_kv_block;
}

inline void populate_persistent_args(PersistentArgs &a,
                                     const FlashMlaPersistentParams &p,
                                     int total_blocks, uint32_t num_wgs,
                                     uint32_t cores) {
  populate_problem_args(a, p, total_blocks);
  a.out = reinterpret_cast<cutlass::bfloat16_t *>(p.out);
  a.max_logits = p.max_logits;
  a.lse = p.lse;
  a.attn_sink = p.attn_sink;
  a.num_wgs = num_wgs;
  a.cores = cores;
}

// Choose 32-SG IntraCore32 mode on odd per_core when eliminating the solo tail
// beats the 3-slot per-tile cost and final SLM merge overhead.
inline bool select_hsplit_intracore32(const sycl::queue &q,
                                      uint32_t total_units, uint32_t cores,
                                      uint32_t hg, uint32_t tiles,
                                      bool is_bf16_kv, size_t required_slm) {
  const uint32_t per_core = (total_units + cores - 1u) / cores;
  const bool sku1 = is_cri_sku1(q);
  const uint64_t solo_tail = is_bf16_kv ? (sku1 ? 650ull : 630ull) : 750ull;
  const uint64_t intra32_tile =
      is_bf16_kv ? (sku1 ? 1070ull : 1090ull) : 1012ull;
  const uint64_t merge_oh = (is_bf16_kv && !sku1) ? 1000ull : 1500ull;
  const uint32_t paired = per_core / 2u;
  const uint64_t cost_two_wg =
      (1000ull * uint64_t(paired) + solo_tail) * uint64_t(tiles) +
      (paired > 0u ? 1000ull : 0ull);
  const uint64_t cost_intra32 =
      intra32_tile *
          (uint64_t(paired) * uint64_t(tiles) + uint64_t((tiles + 1u) / 2u)) +
      merge_oh;
  const size_t slm_cap =
      q.get_device().get_info<sycl::info::device::local_mem_size>();
  return sparse_v4_teams_enabled() && ((per_core & 1u) != 0u) &&
         ((cores % hg) == 0u) && (tiles >= 4u) &&
         (cost_intra32 < cost_two_wg) && (slm_cap >= required_slm);
}

} // namespace detail
} // namespace common
} // namespace FLASH_NAMESPACE
