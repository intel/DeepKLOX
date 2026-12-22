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

void launch_flash_mla_bf16_hsplit_narrow(const FlashMlaPersistentParams &p) {
  if (p.s_q <= 0 || p.topk <= 0)
    return;

  const int total_blocks =
      common::detail::ceil_div_i64(p.topk, int(common::kTile)) +
      common::detail::ceil_div_i64(p.extra_topk, int(common::kTile));
  if (total_blocks <= 0)
    return;
  common::detail::validate_params(p);
  const uint32_t split_wgs = uint32_t(std::max(1, p.splitk_wgs));
  TORCH_CHECK(p.heads_per_unit == 16 || p.heads_per_unit == 32 ||
                  (p.heads_per_unit == 64 && split_wgs > 1u),
              "flash_mla_bf16_hsplit_narrow: heads_per_unit must be 16, 32, "
              "or 64 (Split-K)");

  const uint32_t cores = uint32_t(std::max(1, query_sm_count(p.queue)));
  const uint32_t hg = uint32_t(std::max(1, p.head_groups));
  const uint32_t total_units = uint32_t(p.s_q) * hg;
  const uint32_t slots_per_core =
      (p.heads_per_unit == 64) ? 2u : ((p.heads_per_unit == 32) ? 3u : 4u);
  const uint32_t max_wgs = slots_per_core * cores;
  const uint64_t total_jobs_64 = uint64_t(total_units) * uint64_t(split_wgs);
  TORCH_CHECK(total_jobs_64 <= uint64_t(std::numeric_limits<uint32_t>::max()),
              "flash_mla_bf16_hsplit_narrow: s_q * split_wgs exceeds uint32");
  const uint32_t num_wgs =
      uint32_t(std::min<uint64_t>(total_jobs_64, uint64_t(max_wgs)));

  const auto flags = common::detail::compute_launch_flags(p);
  bf16_hsplit::HSplitNarrowArgs args{};
  common::detail::populate_persistent_args(args, p, total_blocks, num_wgs,
                                           cores);
  args.split_wgs = split_wgs;
  common::detail::init_fast_udiv32(args.split_wgs, args.split_wgs_mul,
                                   args.split_wgs_shift);
  args.pad = 0u;
  args.o_part = nullptr;
  args.sum_part = nullptr;

  if (split_wgs > 1u) {
    const int h_blocks = p.heads_per_unit / 16;
    const int64_t num_slots = int64_t(total_units) * int64_t(split_wgs);
    const int64_t o_part_bytes =
        num_slots * splitk::splitk_opart_stride_bytes(h_blocks);
    const int64_t meta_part_bytes =
        num_slots * splitk::splitk_meta_stride_bytes(h_blocks);
    const bool need_max = (p.max_logits != nullptr);
    const int64_t req_bytes =
        o_part_bytes + (need_max ? 3ll : 2ll) * meta_part_bytes;
    TORCH_CHECK(
        p.splitk_workspace != nullptr && p.splitk_workspace_bytes >= req_bytes,
        "flash_mla_bf16_hsplit_narrow: splitk workspace missing or too small");
    auto *ws = reinterpret_cast<uint8_t *>(p.splitk_workspace);
    args.o_part = ws;
    args.lse = reinterpret_cast<float *>(ws + o_part_bytes);
    args.sum_part =
        reinterpret_cast<float *>(ws + o_part_bytes + meta_part_bytes);
    args.max_logits = need_max ? reinterpret_cast<float *>(
                                     ws + o_part_bytes + 2ll * meta_part_bytes)
                               : nullptr;
  }

  const bool is_splitk = (split_wgs > 1u);
  if (p.heads_per_unit == 64) {
    auto launch_h64_sk = [&](auto kind_c) {
      constexpr common::KvKind K = decltype(kind_c)::value;
      DISPATCH_BOOLEAN_FLAG(flags.wide_kv, WIDE_KV, [&] {
        using Kernel =
            bf16_hsplit::FlashMlaBf16HSplitNarrowKernel<WIDE_KV, 64u, K, true>;
        constexpr size_t local =
            bf16_hsplit::HSplitLayout<false, 64u, common::kChunks,
                                      true>::kWgThreads;
        const sycl::nd_range<1> range(sycl::range<1>(size_t(num_wgs) * local),
                                      sycl::range<1>(local));
        deepklox::nd_launch<Kernel>(p.queue, range, Kernel{args});
      });
    };
    if (p.row_bytes == common::kBf16RowBytes) {
      launch_h64_sk(
          std::integral_constant<common::KvKind, common::KvKind::kBf16_512>{});
    } else if (p.extra_kv_mxfp4 && p.extra_topk > 0) {
      launch_h64_sk(std::integral_constant<common::KvKind,
                                           common::KvKind::kV41ExtraMxfp4>{});
    } else if (p.row_bytes == common::kRowBytes) {
      launch_h64_sk(
          std::integral_constant<common::KvKind, common::KvKind::kV41Mxfp8>{});
    } else {
      launch_h64_sk(
          std::integral_constant<common::KvKind, common::KvKind::kRaw512>{});
    }
    launch_flash_mla_bf16_splitk2(p);
    return;
  }
  const bool bypass_l2 = common::detail::should_bypass_kv_l2(p);
  auto launch_heads_kind = [&](auto heads_c, auto kind_c) {
    constexpr uint32_t H = decltype(heads_c)::value;
    constexpr common::KvKind K = decltype(kind_c)::value;
    DISPATCH_BOOLEAN_FLAG(flags.wide_kv, WIDE_KV, [&] {
      DISPATCH_BOOLEAN_FLAG(is_splitk, SPLIT_K, [&] {
        const size_t local = bf16_hsplit::HSplitLayout<false, H>::kWgThreads;
        const sycl::nd_range<1> range(sycl::range<1>(size_t(num_wgs) * local),
                                      sycl::range<1>(local));
        if constexpr (K == common::KvKind::kRaw512) {
          DISPATCH_BOOLEAN_FLAG(bypass_l2, BYPASS_L2, [&] {
            using Kernel =
                bf16_hsplit::FlashMlaBf16HSplitNarrowKernel<WIDE_KV, H, K,
                                                            SPLIT_K, BYPASS_L2>;
            deepklox::nd_launch<Kernel>(p.queue, range, Kernel{args});
          });
        } else {
          using Kernel =
              bf16_hsplit::FlashMlaBf16HSplitNarrowKernel<WIDE_KV, H, K,
                                                          SPLIT_K>;
          deepklox::nd_launch<Kernel>(p.queue, range, Kernel{args});
        }
      });
    });
  };

  auto launch_kind = [&](auto kind_c) {
    if (p.heads_per_unit == 32) {
      launch_heads_kind(std::integral_constant<uint32_t, 32u>{}, kind_c);
    } else {
      launch_heads_kind(std::integral_constant<uint32_t, 16u>{}, kind_c);
    }
  };

  if (p.row_bytes == common::kBf16RowBytes) {
    launch_kind(
        std::integral_constant<common::KvKind, common::KvKind::kBf16_512>{});
  } else if (p.row_bytes == common::kRowBytes) {
    launch_kind(
        std::integral_constant<common::KvKind, common::KvKind::kV41Mxfp8>{});
  } else {
    launch_kind(
        std::integral_constant<common::KvKind, common::KvKind::kRaw512>{});
  }

  if (split_wgs > 1u) {
    launch_flash_mla_bf16_splitk2(p);
  }
}

} // namespace FLASH_NAMESPACE
