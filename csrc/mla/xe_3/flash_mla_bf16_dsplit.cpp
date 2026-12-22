/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/

#include "common/launch.hpp"

#include "bf16_dsplit/kernel.hpp"
#include "flash_mla_persistent.h"

namespace FLASH_NAMESPACE {

namespace {

struct DSplitSchedulePlan {
  bool intracore32 = false;
  uint32_t num_wgs = 0;
  uint32_t cores = 0;
};

inline DSplitSchedulePlan plan_dsplit_schedule(int s_q, int total_blocks,
                                               int target_wgs, int cores,
                                               uint32_t max_slm_segs_i32) {
  DSplitSchedulePlan plan;
  if (s_q <= 0 || total_blocks <= 0)
    return plan;
  if (target_wgs <= 0)
    target_wgs = 64;
  if (cores <= 0)
    cores = std::max(1, target_wgs / 2);

  bool use_i32 = false;
  if (total_blocks > 1 && common::detail::sparse_v4_teams_enabled()) {
    constexpr int64_t kIntraMergeCost2 = 6;
    constexpr int64_t kInfCost2 = int64_t(1) << 60;

    const int64_t whole_toks =
        cute::ceil_div(int64_t(s_q), int64_t(target_wgs));
    const int64_t cost_whole =
        (s_q <= cores ? 3 : 2) * whole_toks * int64_t(total_blocks);

    const int64_t i32_toks = cute::ceil_div(int64_t(s_q), int64_t(cores));
    const bool i32_ok =
        ((i32_toks & 1) != 0) && ((i32_toks / 2) < int64_t(max_slm_segs_i32));
    const int64_t i32_tiles = (i32_toks / 2) * int64_t(total_blocks) +
                              cute::ceil_div(int64_t(total_blocks), int64_t(2));
    const int64_t cost_i32 =
        i32_ok ? (2 * i32_tiles + kIntraMergeCost2) : kInfCost2;

    use_i32 = (cost_i32 < cost_whole);
  }

  plan.intracore32 = use_i32;
  plan.cores = uint32_t(cores);
  plan.num_wgs = uint32_t(std::min(use_i32 ? cores : target_wgs, s_q));
  return plan;
}

} // namespace

void launch_flash_mla_bf16_dsplit(const FlashMlaPersistentParams &p) {
  sycl::queue &q = p.queue;
  const int cores = std::max(1, query_sm_count(q));
  const int target_wgs = 2 * cores;

  const int total_blocks =
      common::detail::ceil_div_i64(p.topk, int(common::kTile)) +
      common::detail::ceil_div_i64(p.extra_topk, int(common::kTile));

  const int total_units = p.s_q * std::max(1, p.head_groups);
  const DSplitSchedulePlan plan =
      plan_dsplit_schedule(total_units, total_blocks, target_wgs, cores,
                           bf16_dsplit::kBf16MaxSlmSegsI32);
  if (plan.num_wgs == 0)
    return;
  common::detail::validate_params(p);

  const bool extra_mxfp4 = p.extra_kv_mxfp4 && (p.extra_topk > 0);
  if (extra_mxfp4 && (plan.intracore32 || p.topk_length != nullptr ||
                      p.extra_topk_length != nullptr)) {
    // Raw MXFP4-in-SLM dsplit targets full-length WholeTok; odd per_core
    // IntraCore32 and length-clamped MXFP4 shapes route to bf16_hsplit.
    launch_flash_mla_bf16_hsplit(p);
    return;
  }

  const auto flags = common::detail::compute_launch_flags(p);
  common::PersistentArgs args{};
  common::detail::populate_persistent_args(args, p, total_blocks, plan.num_wgs,
                                           plan.cores);

  DISPATCH_BOOLEAN_FLAG(flags.wide_kv, WIDE_KV, [&] {
    if (extra_mxfp4) {
      using Kernel =
          bf16_dsplit::FlashMlaBf16DSplitKernel<WIDE_KV, false, true>;
      const size_t wg = size_t(Kernel::Traits::NUM_THREADS);
      const sycl::nd_range<1> range(sycl::range<1>(size_t(plan.num_wgs) * wg),
                                    sycl::range<1>(wg));
      deepklox::nd_launch<Kernel>(q, range, Kernel{args});
    } else {
      DISPATCH_BOOLEAN_FLAG(plan.intracore32, INTRACORE32, [&] {
        using Kernel =
            bf16_dsplit::FlashMlaBf16DSplitKernel<WIDE_KV, INTRACORE32, false>;
        const size_t wg = size_t(Kernel::Traits::NUM_THREADS);
        const sycl::nd_range<1> range(sycl::range<1>(size_t(plan.num_wgs) * wg),
                                      sycl::range<1>(wg));
        deepklox::nd_launch<Kernel>(q, range, Kernel{args});
      });
    }
  });
}

} // namespace FLASH_NAMESPACE
