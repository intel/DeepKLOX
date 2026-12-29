/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#include "sparse_mla_prefill_v4.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <optional>

#include "../../utils.h"
#include "sparse_mla_prefill_v4.hpp"
#include "sparse_mla_splitkv.h"

namespace FLASH_NAMESPACE {

namespace {

inline int ceil_div(int a, int b) { return a > 0 ? (a + b - 1) / b : 0; }

inline int pow2_shift(int n) {
  if (n <= 0 || (n & (n - 1)) != 0)
    return -1;
  return __builtin_ctz(static_cast<uint32_t>(n));
}

inline sparse_mla_v4::KvFmt detect_kv_fmt(const XPUSparseAttnFwdParams &p) {
  using namespace sparse_mla_v4;
  if (p.d_qk == 576) {
    return p.kv_fp8 ? KvFmt::kFp8V32_576 : KvFmt::kBf16_576;
  }
  if (p.kv_v41) {
    return (p.extra_topk > 0 && p.extra_kv_mxfp4) ? KvFmt::kV41Mxfp8Mxfp4
                                                  : KvFmt::kV41Mxfp8;
  }
  if (p.kv_fp8)
    return KvFmt::kRaw512;
  return KvFmt::kBf16_512;
}

inline int select_heads_per_unit(int h_q) {
  if (h_q >= 64 && h_q % 64 == 0)
    return 64;
  if (h_q == 32)
    return 32;
  if (h_q == 16)
    return 16;
  return 0;
}

inline int slots_per_core_for(int heads_per_unit) {
  return heads_per_unit == 64 ? 2 : heads_per_unit == 32 ? 3 : 4;
}

inline bool v4_splitk_enabled() {
  static const bool enabled = [] {
    const char *env = std::getenv("DEEPKLOX_SPARSE_PREFILL_V4_SPLITK");
    return env == nullptr || env[0] != '0';
  }();
  return enabled;
}

struct DeviceCaps {
  size_t local_mem_size;
  uint64_t l2_bytes;
  bool is_variant1;
};

inline DeviceCaps query_device_caps(const sycl::queue &q) {
  thread_local bool init = false;
  thread_local sycl::device cached_dev;
  thread_local DeviceCaps cached_caps{};
  const sycl::device dev = q.get_device();
  if (!init || dev != cached_dev) {
    cached_dev = dev;
    cached_caps.local_mem_size =
        dev.get_info<sycl::info::device::local_mem_size>();
    cached_caps.l2_bytes = static_cast<uint64_t>(
        dev.get_info<sycl::info::device::global_mem_cache_size>());
    cached_caps.is_variant1 = is_cri_variant1(q);
    init = true;
  }
  return cached_caps;
}

} // namespace

bool sparse_mla_prefill_v4_enabled() {
  static const bool enabled = [] {
    const char *env = std::getenv("DEEPKLOX_SPARSE_PREFILL_V4");
    return env == nullptr || env[0] != '0';
  }();
  return enabled;
}

bool sparse_mla_prefill_v4_supports(const XPUSparseAttnFwdParams &p) {
  using namespace sparse_mla_v4;
  if (!p.fused_prefill || p.fused_persistent)
    return false;
  if (p.kv_v41 && p.kv_fp8)
    return false;
  const int hpu = select_heads_per_unit(p.h_q);
  if (hpu == 0 || p.h_kv != 1 || (p.d_qk != kD && p.d_qk != 576) ||
      p.d_v != kD)
    return false;
  if (p.d_qk == 576 && p.kv_v41)
    return false;
  // The kernel scales the -inf bias of invalid keys with the logits.
  if (!(p.sm_scale_div_log2 > 0.0f))
    return false;
  if (p.s_q <= 0 || p.s_kv <= 0 || p.topk < 0 || p.extra_topk < 0 ||
      p.topk + p.extra_topk == 0)
    return false;
  if (p.length_rows < 1 || p.s_q % p.length_rows)
    return false;
  if (p.stride_q_h_q != p.d_qk || p.stride_q_s_q != p.h_q * p.d_qk)
    return false;
  if (!p.q || !p.kv || !p.indices || !p.out)
    return false;
  // Q is loaded with 2D block messages from a 64-byte aligned surface base.
  if (reinterpret_cast<uintptr_t>(p.q) % 64 != 0)
    return false;
  if (reinterpret_cast<uintptr_t>(p.kv) % 16 != 0)
    return false;
  const KvFmt fmt = detect_kv_fmt(p);
  if (hpu == 16 && fmt == KvFmt::kBf16_576)
    return false;
  if (fmt == KvFmt::kV41Mxfp8 || fmt == KvFmt::kV41Mxfp8Mxfp4) {
    if (pow2_shift(p.page_block_size) < 0 || p.stride_kv_block <= 0 ||
        p.stride_kv_block % 16 != 0)
      return false;
  } else if (fmt == KvFmt::kRaw512 || fmt == KvFmt::kFp8V32_576) {
    const int row_b = int(kv_row_bytes(fmt));
    if (p.page_block_size > 0) {
      if (pow2_shift(p.page_block_size) < 0 || p.stride_kv_block <= 0 ||
          p.stride_kv_block % 16 != 0)
        return false;
    } else if (p.stride_kv_s_kv != row_b) {
      return false;
    }
  } else {
    // BF16 flat [s_kv, 1, d_qk]
    if (p.page_block_size > 1 || p.stride_kv_s_kv < p.d_qk ||
        (static_cast<int64_t>(p.stride_kv_s_kv) * 2) % 16 != 0)
      return false;
  }
  if (p.stride_indices_s_q < std::max(p.topk, 1))
    return false;
  if (p.extra_topk > 0) {
    if ((fmt != KvFmt::kV41Mxfp8 && fmt != KvFmt::kV41Mxfp8Mxfp4) ||
        !p.extra_kv || !p.extra_indices ||
        reinterpret_cast<uintptr_t>(p.extra_kv) % 16 != 0 ||
        pow2_shift(p.extra_page_block_size) < 0 || p.extra_s_kv <= 0 ||
        p.stride_extra_kv_block <= 0 || p.stride_extra_kv_block % 16 != 0)
      return false;
    if (p.stride_extra_indices_s_q < p.extra_topk ||
        p.stride_extra_indices_s_q > 0x7FFFFFFF)
      return false;
  }
  // When Split-K is disabled, few units with long key lists stay on the
  // generic kernels because the unsplit V4 kernel only splits over two teams.
  if (!v4_splitk_enabled()) {
    const int units = p.s_q * (p.h_q / hpu);
    const int tiles = ceil_div(p.topk, kTile) + ceil_div(p.extra_topk, kTile);
    const int cores = p.num_sm > 0 ? p.num_sm : 32;
    if (4 * units < 3 * cores && tiles > 4 * std::max(units - 1, 1))
      return false;
  }
  return true;
}

int sparse_mla_prefill_v4_num_splits(const XPUSparseAttnFwdParams &p) {
  using namespace sparse_mla_v4;
  if (!v4_splitk_enabled())
    return 1;
  const int hpu = select_heads_per_unit(p.h_q);
  if (hpu == 0)
    return 1;
  const int tiles = ceil_div(p.topk, kTile) + ceil_div(p.extra_topk, kTile);
  static const int forced_splits = [] {
    const char *env = std::getenv("DEEPKLOX_SPARSE_PREFILL_V4_SPLITS");
    return env ? std::atoi(env) : 0;
  }();
  if (forced_splits > 0) {
    const int s = std::min(forced_splits, std::min(std::max(tiles, 1), 64));
    const int bps = ceil_div(tiles, s);
    return bps > 0 ? ceil_div(tiles, bps) : 1;
  }
  if (tiles < 6)
    return 1;
  const int cores = p.num_sm > 0 ? p.num_sm : 32;
  const int slots = slots_per_core_for(hpu) * cores;
  const int units = p.s_q * (p.h_q / hpu);
  const bool variant1 = query_device_caps(p.queue).is_variant1;
  // Tile-equivalent overhead model for Split-K cost estimation: each job pays
  // Q load + pipeline fill/drain + pv_finish, and Split-K additionally pays
  // the reducer launch plus o_accum traffic.
  const int kJobOverheadTiles = variant1 ? 2 : 3;
  const int kReduceLaunchTiles = variant1 ? 2 : 3;
  const int max_jobs_no_split = ceil_div(units, slots);
  int best_cost = max_jobs_no_split * (tiles + kJobOverheadTiles);
  if (hpu == 64) {
    const Plan pl = plan(uint32_t(units), uint32_t(tiles), uint32_t(cores));
    if (pl.teams) {
      const int per_core = ceil_div(units, cores);
      const int teams_cost = (per_core / 2) * (tiles + kJobOverheadTiles) +
                             ceil_div(tiles, 2) + kJobOverheadTiles + 2;
      best_cost = std::min(best_cost, teams_cost);
    }
  }
  // Stay within LeanReduceKernel's 8 splits whenever s_q * h_q >= 512.
  const int max_s = std::min(tiles, p.s_q * p.h_q < 512 ? 16 : 8);
  int best_splits = 1;
  for (int s = 2; s <= max_s; ++s) {
    const int bps = ceil_div(tiles, s);
    const int act = ceil_div(tiles, bps);
    if (act != s)
      continue;
    const int total_jobs = units * act;
    const int groups = std::min(total_jobs, slots);
    const int max_jobs = ceil_div(total_jobs, groups);
    const int reduce_bw_tiles = (total_jobs * 2) / slots;
    const int cost = max_jobs * (bps + kJobOverheadTiles) + kReduceLaunchTiles +
                     reduce_bw_tiles;
    if (cost < best_cost) {
      best_cost = cost;
      best_splits = act;
    }
  }
  return best_splits;
}

void sparse_mla_prefill_v4_launch(const XPUSparseAttnFwdParams &p) {
  using namespace sparse_mla_v4;
  const KvFmt fmt = detect_kv_fmt(p);
  const int hpu = select_heads_per_unit(p.h_q);
  const bool split_k = p.o_accum != nullptr && p.num_kv_splits > 1;
  Params P{};
  P.q = reinterpret_cast<const uint16_t *>(p.q);
  P.kv = reinterpret_cast<const uint8_t *>(p.kv);
  P.indices = p.indices;
  P.topk_length = p.topk_length;
  P.attn_sink = split_k ? nullptr : p.attn_sink;
  P.out = reinterpret_cast<uint16_t *>(split_k ? p.o_accum : p.out);
  P.lse = split_k ? p.lse_accum : p.lse;
  P.max_logits = split_k ? p.max_logits_accum : p.max_logits;
  P.s_q = uint32_t(p.s_q);
  P.s_kv = uint32_t(p.s_kv);
  P.topk = uint32_t(p.topk);
  P.stride_indices = uint32_t(p.stride_indices_s_q);
  if (fmt == KvFmt::kBf16_512 || fmt == KvFmt::kBf16_576) {
    P.page_shift = 0u;
    P.page_mask = 0u;
    P.stride_kv_block = uint64_t(p.stride_kv_s_kv) * 2u;
  } else if ((fmt == KvFmt::kRaw512 || fmt == KvFmt::kFp8V32_576) &&
             p.page_block_size == 0) {
    P.page_shift = 0u;
    P.page_mask = 0u;
    P.stride_kv_block = uint64_t(kv_row_bytes(fmt));
  } else {
    P.page_shift = uint32_t(pow2_shift(p.page_block_size));
    P.page_mask = uint32_t(p.page_block_size - 1);
    P.stride_kv_block = uint64_t(p.stride_kv_block);
  }
  P.head_groups = uint32_t(p.h_q / hpu);
  P.length_rows = uint32_t(p.length_rows);
  P.num_splits = split_k ? uint32_t(p.num_kv_splits) : 1u;
  P.sm_scale_div_log2 = p.sm_scale_div_log2;
  if (p.extra_topk > 0) {
    P.extra_kv = p.extra_kv;
    P.extra_indices = p.extra_indices;
    P.extra_topk_length = p.extra_topk_length;
    P.extra_s_kv = uint32_t(p.extra_s_kv);
    P.extra_topk = uint32_t(p.extra_topk);
    P.stride_extra_indices = uint32_t(p.stride_extra_indices_s_q);
    P.stride_extra_kv_block = uint64_t(p.stride_extra_kv_block);
    P.extra_page_shift = uint32_t(pow2_shift(p.extra_page_block_size));
    P.extra_page_mask = uint32_t(p.extra_page_block_size - 1);
  }
  const DeviceCaps caps = query_device_caps(p.queue);
  const uint64_t main_kv_bytes = uint64_t(p.s_kv) * uint64_t(kv_row_bytes(fmt));
  const uint64_t extra_row_b =
      (fmt == KvFmt::kV41Mxfp8Mxfp4) ? 272ull : uint64_t(kv_row_bytes(fmt));
  const uint64_t extra_kv_bytes =
      p.extra_topk > 0 ? uint64_t(p.extra_s_kv) * extra_row_b : 0ull;
  const uint64_t kv_bytes = main_kv_bytes + extra_kv_bytes;
  const uint64_t max_kv_bytes = std::max(main_kv_bytes, extra_kv_bytes);
  const uint64_t out_bytes =
      uint64_t(p.s_q) * uint64_t(p.h_q) * uint64_t(p.d_v) * 2ull;
  const bool is_bf16_fmt =
      (fmt == KvFmt::kBf16_512 || fmt == KvFmt::kBf16_576);
  P.out_uc = (caps.is_variant1 && !split_k && !is_bf16_fmt &&
              caps.l2_bytes > 0 && kv_bytes + out_bytes > caps.l2_bytes)
                 ? 1u
                 : 0u;
  const uint32_t cores = uint32_t(p.num_sm > 0 ? p.num_sm : 32);
  const uint32_t slots = uint32_t(slots_per_core_for(hpu)) * cores;
  const uint32_t units = P.s_q * P.head_groups;
  P.kv_prefetch = (!split_k && caps.l2_bytes > 0 &&
                   max_kv_bytes * 2ull > 3ull * caps.l2_bytes &&
                   units >= 4u * slots)
                      ? 1u
                      : 0u;
  if (split_k) {
    P.groups = std::min(units * P.num_splits, slots);
    launch(p.queue, P, fmt, uint32_t(hpu), /*teams=*/false);
    sparse_mla_splitkv::submit_reduce(p, std::nullopt);
    return;
  }
  if (hpu < 64) {
    P.groups = std::min(units, slots);
    launch(p.queue, P, fmt, uint32_t(hpu), /*teams=*/false);
    return;
  }
  static const bool allow_teams = [] {
    const char *env = std::getenv("DEEPKLOX_SPARSE_PREFILL_V4_TEAMS");
    return env == nullptr || env[0] != '0';
  }();
  const size_t teams_scratch =
      fmt == KvFmt::kFp8V32_576
          ? Layout<true, 18, 64, true>::scratch_bytes
          : (kv_chunks(fmt) == 18u ? Layout<true, 18>::scratch_bytes
                                   : Layout<true, 16>::scratch_bytes);
  const uint32_t tiles =
      uint32_t(ceil_div(p.topk, kTile) + ceil_div(p.extra_topk, kTile));
  const Plan pl = plan(units, tiles, cores);
  // The two-team work-group needs more SLM than the one-team one.
  const bool teams =
      pl.teams && allow_teams && caps.local_mem_size >= teams_scratch;
  P.groups = teams ? pl.groups : std::min(units, slots);
  launch(p.queue, P, fmt, 64u, teams, /*force_wide=*/-1,
         /*variant1_opt=*/caps.is_variant1);
}

} // namespace FLASH_NAMESPACE
