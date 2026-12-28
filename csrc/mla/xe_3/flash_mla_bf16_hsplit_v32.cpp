/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/

#include "common/launch.hpp"

#include "bf16_hsplit/kernel.hpp"
#include "flash_mla_persistent.h"
#include "splitk/kernel.hpp"

#include <algorithm>
#include <cstdint>

namespace FLASH_NAMESPACE {

void launch_flash_mla_bf16_hsplit_v32(const FlashMlaPersistentParams &p) {
  if (p.s_q <= 0 || p.topk <= 0)
    return;

  const int total_blocks =
      common::detail::ceil_div_i64(p.topk, int(common::kTile)) +
      common::detail::ceil_div_i64(p.extra_topk, int(common::kTile));
  if (total_blocks <= 0)
    return;
  common::detail::validate_params(p);
  TORCH_CHECK(p.row_bytes == common::kFp8V32RowBytes,
              "flash_mla_bf16_hsplit_v32: requires row_bytes == 656 "
              "(fp8_ds_mla V3.2)");

  const uint32_t tiles = uint32_t(total_blocks);
  const uint32_t cores = uint32_t(std::max(1, query_sm_count(p.queue)));
  const uint32_t hg = uint32_t(std::max(1, p.head_groups));
  const uint32_t total_units = uint32_t(p.s_q) * hg;
  const int split_wgs = std::max(1, p.splitk_wgs);
  const bool use_splitk = (split_wgs > 1 && p.splitk_workspace != nullptr);
  const auto flags = common::detail::compute_launch_flags(p);

  if (p.heads_per_unit == 64 && !use_splitk) {
    const bool intracore32 = common::detail::select_hsplit_intracore32(
        p.queue, total_units, cores, hg, tiles, /*is_bf16_kv=*/false,
        bf16_hsplit::HSplitLayout<true, 64u, common::kChunks576, false,
                                  true>::kScratchBytes);
    const uint32_t max_wgs = intracore32 ? cores : (2u * cores);
    TORCH_CHECK(
        hg <= max_wgs,
        "flash_mla_bf16_hsplit_v32: head_groups exceeds active WG slots");
    const uint32_t num_wgs = (std::min(total_units, max_wgs) / hg) * hg;

    common::PersistentArgs args{};
    common::detail::populate_persistent_args(args, p, total_blocks, num_wgs,
                                             cores);
    const size_t local = (intracore32 ? 2u : 1u) * bf16_hsplit::kWgSize;
    const sycl::nd_range<1> range(sycl::range<1>(size_t(num_wgs) * local),
                                  sycl::range<1>(local));
    // Prefetch only for sustained work on a single cache. Small pools already
    // hit L2; very large pools cannot amortize the extra memory requests.
    if (!intracore32 && !flags.wide_kv && p.extra_topk == 0 &&
        total_units >= 4u * num_wgs && tiles >= 32u) {
      const auto l2 =
          p.queue.get_device()
              .get_info<sycl::info::device::global_mem_cache_size>();
      const uint64_t bytes = uint64_t(p.s_kv) * common::kFp8V32RowBytes;
      if (l2 && bytes >= 2 * l2 && bytes <= 4 * l2) {
        using Kernel = bf16_hsplit::FlashMlaBf16HSplitKernel<
            false, false, common::KvKind::kFp8V32_576, true>;
        deepklox::nd_launch<Kernel>(p.queue, range, Kernel{args});
        return;
      }
    }
    DISPATCH_BOOLEAN_FLAG(flags.wide_kv, WIDE_KV, [&] {
      DISPATCH_BOOLEAN_FLAG(intracore32, INTRACORE32, [&] {
        using Kernel =
            bf16_hsplit::FlashMlaBf16HSplitKernel<WIDE_KV, INTRACORE32,
                                                  common::KvKind::kFp8V32_576>;
        deepklox::nd_launch<Kernel>(p.queue, range, Kernel{args});
      });
    });
    return;
  }

  const int h_blocks = p.heads_per_unit / 16;
  const uint32_t wgs_per_core =
      (p.heads_per_unit == 64) ? 2u : ((p.heads_per_unit == 32) ? 3u : 4u);
  const uint32_t total_jobs =
      use_splitk ? (total_units * uint32_t(split_wgs)) : total_units;
  const uint32_t num_wgs = std::min(total_jobs, wgs_per_core * cores);

  bf16_hsplit::HSplitNarrowArgs args{};
  common::detail::populate_persistent_args(args, p, total_blocks, num_wgs,
                                           cores);
  args.split_wgs = uint32_t(use_splitk ? split_wgs : 1);
  common::detail::init_fast_udiv32(args.split_wgs, args.split_wgs_mul,
                                   args.split_wgs_shift);
  args.pad = 0u;
  args.o_part = nullptr;
  args.sum_part = nullptr;

  if (use_splitk) {
    const int64_t num_slots = int64_t(total_units) * int64_t(split_wgs);
    const int64_t o_part_bytes =
        num_slots * splitk::splitk_opart_stride_bytes(h_blocks);
    const int64_t meta_part_bytes =
        num_slots * splitk::splitk_meta_stride_bytes(h_blocks);
    const bool need_max = (p.max_logits != nullptr);
    const int64_t req_bytes =
        o_part_bytes + (need_max ? 3ll : 2ll) * meta_part_bytes;
    TORCH_CHECK(p.splitk_workspace_bytes >= req_bytes,
                "flash_mla_bf16_hsplit_v32: splitk workspace is too small");
    auto *ws = reinterpret_cast<uint8_t *>(p.splitk_workspace);
    args.o_part = ws;
    args.lse = reinterpret_cast<float *>(ws + o_part_bytes);
    args.sum_part =
        reinterpret_cast<float *>(ws + o_part_bytes + meta_part_bytes);
    args.max_logits = need_max ? reinterpret_cast<float *>(
                                     ws + o_part_bytes + 2ll * meta_part_bytes)
                               : nullptr;
  }

  auto launch_h = [&](auto heads_c) {
    constexpr uint32_t H = uint32_t(decltype(heads_c)::value);
    if constexpr (H == 64u) {
      DISPATCH_BOOLEAN_FLAG(flags.wide_kv, WIDE_KV, [&] {
        using Kernel = bf16_hsplit::FlashMlaBf16HSplitNarrowKernel<
            WIDE_KV, 64u, common::KvKind::kFp8V32_576, true>;
        constexpr size_t local =
            bf16_hsplit::HSplitLayout<false, 64u, common::kChunks576, true,
                                      true>::kWgThreads;
        const sycl::nd_range<1> range(sycl::range<1>(size_t(num_wgs) * local),
                                      sycl::range<1>(local));
        deepklox::nd_launch<Kernel>(p.queue, range, Kernel{args});
      });
    } else {
      DISPATCH_BOOLEAN_FLAG(flags.wide_kv, WIDE_KV, [&] {
        DISPATCH_BOOLEAN_FLAG(use_splitk, SPLIT_K, [&] {
          using Kernel = bf16_hsplit::FlashMlaBf16HSplitNarrowKernel<
              WIDE_KV, H, common::KvKind::kFp8V32_576, SPLIT_K>;
          constexpr size_t local =
              bf16_hsplit::HSplitLayout<false, H, common::kChunks576, SPLIT_K,
                                        true>::kWgThreads;
          const sycl::nd_range<1> range(sycl::range<1>(size_t(num_wgs) * local),
                                        sycl::range<1>(local));
          deepklox::nd_launch<Kernel>(p.queue, range, Kernel{args});
        });
      });
    }
  };

  if (p.heads_per_unit == 64) {
    launch_h(std::integral_constant<uint32_t, 64u>{});
  } else if (p.heads_per_unit == 32) {
    launch_h(std::integral_constant<uint32_t, 32u>{});
  } else {
    launch_h(std::integral_constant<uint32_t, 16u>{});
  }

  if (use_splitk) {
    launch_flash_mla_bf16_splitk2(p);
  }
}

} // namespace FLASH_NAMESPACE
