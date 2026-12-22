/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/

#include "common/launch.hpp"

#include "flash_mla_persistent.h"
#include "splitk/kernel.hpp"

#include <algorithm>
#include <cstdint>

namespace FLASH_NAMESPACE {

namespace {

template <bool WideKv, splitk::SplitKKvMode Mode>
inline void dispatch_splitk1(sycl::queue &q, uint32_t num_wgs,
                             const splitk::SplitK1Args &args) {
  using Kernel = splitk::FlashMlaSplitK1Kernel<WideKv, Mode>;
  const size_t wg = size_t(Kernel::Traits::NUM_THREADS);
  const sycl::nd_range<1> range(sycl::range<1>(size_t(num_wgs) * wg),
                                sycl::range<1>(wg));
  deepklox::nd_launch<Kernel>(q, range, Kernel{args});
}

template <int ChunksPerSg>
inline void dispatch_splitk2(sycl::queue &q, uint32_t num_wgs,
                             const splitk::SplitK2Args &args) {
  using Kernel = splitk::FlashMlaSplitK2Kernel<ChunksPerSg>;
  const size_t wg = size_t(Kernel::Traits::NUM_THREADS);
  const sycl::nd_range<1> range(sycl::range<1>(size_t(num_wgs) * wg),
                                sycl::range<1>(wg));
  deepklox::nd_launch<Kernel>(q, range, Kernel{args});
}

} // namespace

FlashMlaSplitKPlan plan_flash_mla_splitk(const sycl::queue &q, int s_q,
                                         int topk, int extra_topk,
                                         bool need_max_logits,
                                         int heads_per_unit,
                                         bool use_hsplit_splitk) {
  FlashMlaSplitKPlan plan{};
  if (s_q <= 0 || !sparse_mla_v4_splitk_enabled())
    return plan;
  const int cores = std::max(1, query_sm_count(q));
  const int total_blocks =
      common::detail::ceil_div_i64(topk, int(common::kTile)) +
      common::detail::ceil_div_i64(extra_topk, int(common::kTile));

  if (heads_per_unit < 64 || use_hsplit_splitk) {
    // H-split Split-K runs 2 (H64), 3 (H32), or 4 (H16) WGs/core in
    // bf16_hsplit. Split keys across WGs when s_q underfills active WG slots
    // and splitting pays back K2 reduction latency.
    const int h_blocks = heads_per_unit / 16;
    const int slots_per_core =
        (heads_per_unit == 64) ? 2 : ((heads_per_unit == 32) ? 3 : 4);
    const int slots = slots_per_core * cores;
    if (s_q >= slots || total_blocks < 4)
      return plan;

    const bool sku1 = is_cri_sku1(q);
    const int64_t kJobOh = sku1 ? 2ll : 3ll;
    const int64_t kReduceOh = sku1 ? 2ll : 3ll;
    int64_t best_cost = int64_t(total_blocks) + kJobOh;
    int best_s = 1;
    const int max_s = std::min({total_blocks, splitk::kMaxSplitKWgs});
    for (int s = 2; s <= max_s; ++s) {
      const int tps = common::detail::ceil_div_i64(total_blocks, s);
      const int act = common::detail::ceil_div_i64(total_blocks, tps);
      if (act != s)
        continue;
      const int64_t total_jobs = int64_t(s_q) * int64_t(act);
      const int64_t waves =
          (total_jobs + int64_t(slots) - 1ll) / int64_t(slots);
      const int64_t cost = waves * (int64_t(tps) + kJobOh) + kReduceOh;
      if (cost < best_cost) {
        best_cost = cost;
        best_s = act;
      }
    }
    if (best_s < 2)
      return plan;

    const int64_t num_slots = int64_t(s_q) * int64_t(best_s);
    const int64_t o_part_bytes =
        num_slots * splitk::splitk_opart_stride_bytes(h_blocks);
    const int64_t meta_part_bytes =
        num_slots * splitk::splitk_meta_stride_bytes(h_blocks);
    const int64_t meta_buffers = need_max_logits ? 3ll : 2ll;
    plan.split_wgs = best_s;
    plan.workspace_bytes = o_part_bytes + meta_buffers * meta_part_bytes;
    return plan;
  }

  if (s_q > cores / 2)
    return plan;

  // Split-K1 launches 32-SG WGs (2 halves/WG), so each split WG needs >= 2
  // tiles (1/half). Require >= 4 tiles total so splitting across >= 2 WGs
  // stays non-empty and pays back K2 reduction latency.
  if (total_blocks < 4)
    return plan;

  const int max_s_cores = cores / s_q;
  const int max_s_tiles = total_blocks / 2;
  const int s = std::min({max_s_cores, max_s_tiles, splitk::kMaxSplitKWgs});
  if (s < 2)
    return plan;

  // Compare single-launch IntraCore32 cost (2 halves/token = ceil(T/2) tiles)
  // against Split-K1 (ceil(T / (2*S)) tiles) + K2 reduction overhead.
  const int64_t t_single = cute::ceil_div(int64_t(total_blocks), int64_t(2));
  const int64_t t_split = cute::ceil_div(int64_t(total_blocks), int64_t(2 * s));
  constexpr int64_t kSplitK2OverheadTiles = 4;
  if (t_split + kSplitK2OverheadTiles >= t_single)
    return plan;

  const int64_t num_slots = int64_t(s_q) * int64_t(s);
  const int64_t o_part_bytes = num_slots * splitk::kSplitKOPartStrideBytes;
  const int64_t meta_part_bytes = num_slots * splitk::kSplitKMetaStrideBytes;
  const int64_t meta_buffers = need_max_logits ? 3ll : 2ll;

  plan.split_wgs = s;
  plan.workspace_bytes = o_part_bytes + meta_buffers * meta_part_bytes;
  return plan;
}

void launch_flash_mla_bf16_splitk2(const FlashMlaPersistentParams &p) {
  const int split_wgs = p.splitk_wgs;
  const int hg = std::max(1, p.head_groups);
  const int h_blocks = p.heads_per_unit / 16;
  const int total_units = p.s_q * hg;
  const int64_t num_slots = int64_t(total_units) * int64_t(split_wgs);
  const int64_t o_part_bytes =
      num_slots * splitk::splitk_opart_stride_bytes(h_blocks);
  const int64_t meta_part_bytes =
      num_slots * splitk::splitk_meta_stride_bytes(h_blocks);
  const bool need_max = (p.max_logits != nullptr);
  const int64_t req_bytes =
      o_part_bytes + (need_max ? 3ll : 2ll) * meta_part_bytes;
  TORCH_CHECK(p.splitk_workspace != nullptr &&
                  p.splitk_workspace_bytes >= req_bytes,
              "flash_mla splitk2: workspace buffer is missing or too small");

  auto *ws = reinterpret_cast<uint8_t *>(p.splitk_workspace);
  uint8_t *o_part = ws;
  float *lse_part = reinterpret_cast<float *>(ws + o_part_bytes);
  float *sum_part =
      reinterpret_cast<float *>(ws + o_part_bytes + meta_part_bytes);
  float *max_part =
      need_max
          ? reinterpret_cast<float *>(ws + o_part_bytes + 2ll * meta_part_bytes)
          : nullptr;

  const int chunks_per_sg = (total_units * h_blocks <= 16)
                                ? 2
                                : ((total_units * h_blocks <= 32) ? 4 : 8);
  const uint32_t db_wgs = uint32_t(16 / chunks_per_sg);
  const uint32_t k2_wgs = uint32_t(total_units) * uint32_t(h_blocks) * db_wgs;

  splitk::SplitK2Args a2{};
  a2.o_part = o_part;
  a2.lse_part = lse_part;
  a2.sum_part = sum_part;
  a2.max_part = max_part;
  a2.attn_sink = p.attn_sink;
  a2.out = reinterpret_cast<cutlass::bfloat16_t *>(p.out);
  a2.lse = p.lse;
  a2.max_logits = p.max_logits;
  a2.s_q = uint32_t(total_units);
  a2.split_wgs = uint32_t(split_wgs);
  a2.db_wgs = db_wgs;
  a2.hg_mask = uint32_t(hg - 1);
  a2.h_blocks = uint32_t(h_blocks);

  if (chunks_per_sg == 2) {
    dispatch_splitk2<2>(p.queue, k2_wgs, a2);
  } else if (chunks_per_sg == 4) {
    dispatch_splitk2<4>(p.queue, k2_wgs, a2);
  } else {
    dispatch_splitk2<8>(p.queue, k2_wgs, a2);
  }
}

void launch_flash_mla_bf16_splitk(const FlashMlaPersistentParams &p) {
  sycl::queue &q = p.queue;
  if (p.s_q <= 0)
    return;
  common::detail::validate_params(p);

  const int split_wgs = p.splitk_wgs;
  void *workspace = p.splitk_workspace;
  const int64_t workspace_bytes = p.splitk_workspace_bytes;

  const int total_blocks =
      common::detail::ceil_div_i64(p.topk, int(common::kTile)) +
      common::detail::ceil_div_i64(p.extra_topk, int(common::kTile));
  TORCH_CHECK(split_wgs >= 2 && split_wgs <= splitk::kMaxSplitKWgs,
              "flash_mla splitk: split_wgs must be in [2, 32]");
  TORCH_CHECK(2 * split_wgs <= total_blocks,
              "flash_mla splitk: split_wgs exceeds total_blocks / 2");

  const int hg = std::max(1, p.head_groups);
  const int total_units = p.s_q * hg;
  const int64_t num_slots = int64_t(total_units) * int64_t(split_wgs);
  const int64_t o_part_bytes = num_slots * splitk::kSplitKOPartStrideBytes;
  const int64_t meta_part_bytes = num_slots * splitk::kSplitKMetaStrideBytes;
  const bool need_max = (p.max_logits != nullptr);
  const int64_t req_bytes =
      o_part_bytes + 2ll * meta_part_bytes + (need_max ? meta_part_bytes : 0ll);
  TORCH_CHECK(workspace != nullptr && workspace_bytes >= req_bytes,
              "flash_mla splitk: workspace buffer is missing or too small");

  auto *ws = reinterpret_cast<uint8_t *>(workspace);
  uint8_t *o_part = ws;
  float *lse_part = reinterpret_cast<float *>(ws + o_part_bytes);
  float *sum_part =
      reinterpret_cast<float *>(ws + o_part_bytes + meta_part_bytes);
  float *max_part =
      need_max
          ? reinterpret_cast<float *>(ws + o_part_bytes + 2ll * meta_part_bytes)
          : nullptr;

  const auto flags = common::detail::compute_launch_flags(p);

  splitk::SplitK1Args a1{};
  common::detail::populate_problem_args(a1, p, total_blocks);
  a1.o_part = o_part;
  a1.lse_part = lse_part;
  a1.sum_part = sum_part;
  a1.max_part = max_part;
  a1.split_wgs = uint32_t(split_wgs);

  const uint32_t k1_wgs = uint32_t(total_units) * uint32_t(split_wgs);
  auto launch_k1_mode = [&](auto mode_c) {
    constexpr splitk::SplitKKvMode M = decltype(mode_c)::value;
    DISPATCH_BOOLEAN_FLAG(flags.wide_kv, WIDE_KV,
                          [&] { dispatch_splitk1<WIDE_KV, M>(q, k1_wgs, a1); });
  };
  if (p.row_bytes == common::kBf16RowBytes) {
    launch_k1_mode(std::integral_constant<splitk::SplitKKvMode,
                                          splitk::SplitKKvMode::kBf16_512>{});
  } else if (p.extra_kv_mxfp4 && p.extra_topk > 0) {
    launch_k1_mode(
        std::integral_constant<splitk::SplitKKvMode,
                               splitk::SplitKKvMode::kV41ExtraMxfp4>{});
  } else {
    launch_k1_mode(std::integral_constant<splitk::SplitKKvMode,
                                          splitk::SplitKKvMode::kFp8>{});
  }

  const int chunks_per_sg = (total_units <= 4) ? 2 : 4;
  const uint32_t db_wgs = uint32_t(16 / chunks_per_sg);
  const uint32_t k2_wgs = uint32_t(total_units) * 4u * db_wgs;

  splitk::SplitK2Args a2{};
  a2.o_part = o_part;
  a2.lse_part = lse_part;
  a2.sum_part = sum_part;
  a2.max_part = max_part;
  a2.attn_sink = p.attn_sink;
  a2.out = reinterpret_cast<cutlass::bfloat16_t *>(p.out);
  a2.lse = p.lse;
  a2.max_logits = p.max_logits;
  a2.s_q = uint32_t(total_units);
  a2.split_wgs = uint32_t(split_wgs);
  a2.db_wgs = db_wgs;
  a2.hg_mask = uint32_t(hg - 1);
  a2.h_blocks = uint32_t(common::kHeadBlocks);

  if (chunks_per_sg == 2) {
    dispatch_splitk2<2>(q, k2_wgs, a2);
  } else {
    dispatch_splitk2<4>(q, k2_wgs, a2);
  }
}

} // namespace FLASH_NAMESPACE
