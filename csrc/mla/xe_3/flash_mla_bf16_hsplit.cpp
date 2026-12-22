/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/

#include "common/launch.hpp"

#include "bf16_hsplit/kernel.hpp"
#include "flash_mla_persistent.h"

namespace FLASH_NAMESPACE {

void launch_flash_mla_bf16_hsplit(const FlashMlaPersistentParams &p) {
  if (p.s_q <= 0 || p.topk <= 0)
    return;

  const int total_blocks =
      common::detail::ceil_div_i64(p.topk, int(common::kTile)) +
      common::detail::ceil_div_i64(p.extra_topk, int(common::kTile));
  if (total_blocks <= 0)
    return;
  common::detail::validate_params(p);

  const uint32_t tiles = uint32_t(total_blocks);
  const uint32_t cores = uint32_t(std::max(1, query_sm_count(p.queue)));
  const uint32_t hg = uint32_t(std::max(1, p.head_groups));
  const uint32_t total_units = uint32_t(p.s_q) * hg;
  const bool intracore32 = common::detail::select_hsplit_intracore32(
      p.queue, total_units, cores, hg, tiles,
      /*is_bf16_kv=*/p.row_bytes == common::kBf16RowBytes,
      bf16_hsplit::HSplitLayout<true>::kScratchBytes);
  const uint32_t max_wgs = intracore32 ? cores : (2u * cores);
  TORCH_CHECK(hg <= max_wgs,
              "flash_mla_bf16_hsplit: head_groups exceeds active WG slots");
  const uint32_t num_wgs = (std::min(total_units, max_wgs) / hg) * hg;

  const auto flags = common::detail::compute_launch_flags(p);
  common::PersistentArgs args{};
  common::detail::populate_persistent_args(args, p, total_blocks, num_wgs,
                                           cores);

  auto launch_kind = [&](auto kind_c) {
    constexpr common::KvKind K = decltype(kind_c)::value;
    DISPATCH_BOOLEAN_FLAG(flags.wide_kv, WIDE_KV, [&] {
      DISPATCH_BOOLEAN_FLAG(intracore32, INTRACORE32, [&] {
        using Kernel =
            bf16_hsplit::FlashMlaBf16HSplitKernel<WIDE_KV, INTRACORE32, K>;
        const size_t local =
            INTRACORE32 ? (2u * bf16_hsplit::kWgSize) : bf16_hsplit::kWgSize;
        const sycl::nd_range<1> range(sycl::range<1>(size_t(num_wgs) * local),
                                      sycl::range<1>(local));
        deepklox::nd_launch<Kernel>(p.queue, range, Kernel{args});
      });
    });
  };

  if (p.row_bytes == common::kBf16RowBytes) {
    launch_kind(
        std::integral_constant<common::KvKind, common::KvKind::kBf16_512>{});
  } else if (p.extra_kv_mxfp4 && p.extra_topk > 0) {
    launch_kind(std::integral_constant<common::KvKind,
                                       common::KvKind::kV41ExtraMxfp4>{});
  } else if (p.row_bytes == common::kRowBytes) {
    launch_kind(
        std::integral_constant<common::KvKind, common::KvKind::kV41Mxfp8>{});
  } else {
    launch_kind(
        std::integral_constant<common::KvKind, common::KvKind::kRaw512>{});
  }
}

} // namespace FLASH_NAMESPACE
