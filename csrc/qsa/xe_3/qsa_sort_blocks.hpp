/******************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Qwen sparse attention (QSA) -- ascending block order for the bf16 prefill
 * kernel (Xe3P).
 *
 * sort_blocks sorts a row's selected block ids ascending as unsigned (negative
 * ids, which BlockSelection masks, go last).  One sub-group sorts its own row
 * in registers and writes the ids to its (KV head, row) slice of the scratch,
 * which no other sub-group reads; no work-group barrier.
 ******************************************************************************/

#pragma once

#include "qsa_attn_common.hpp"

namespace FLASH_NAMESPACE {

namespace qsa_attn {

// Sorts the 16 * NJ keys of a sub-group ascending, key e = NJ * lane + j being
// v[j] of that lane.  Bitonic network whose compare-exchanges all put the
// smaller key at the lower index: each merge of two runs of k / 2 keys pairs
// key e with e ^ (k - 1) first, then runs half-cleaners (e with e ^ d).
// Partners closer than NJ keys are registers of one lane; the others sit in
// lane ^ (distance / NJ).
template <int NJ> CUTLASS_DEVICE void sort_keys(uint32_t (&v)[NJ]) {
#ifdef __SYCL_DEVICE_ONLY__
  auto sgrp = sycl::ext::oneapi::this_work_item::get_sub_group();
  const int lane = int(sgrp.get_local_linear_id());
  CUTE_UNROLL
  for (int k = 2; k <= NJ * kSubgroupSize; k <<= 1) {
    CUTE_UNROLL
    for (int d = k >> 1; d > 0; d >>= 1) {
      const bool flip = d == (k >> 1);
      const int m = flip ? k - 1 : d; // keys e and e ^ m are compared
      if (m < NJ) {
        CUTE_UNROLL
        for (int j = 0; j < NJ; ++j) {
          if ((j ^ m) > j) {
            const uint32_t lo = sycl::min(v[j], v[j ^ m]);
            const uint32_t hi = sycl::max(v[j], v[j ^ m]);
            v[j] = lo;
            v[j ^ m] = hi;
          }
        }
      } else {
        // A flip pairs register j with NJ - 1 - j of the partner lane.  The
        // lane without the highest bit of the lane mask holds the lower keys.
        const int lane_mask = m / NJ;
        const int low_bit = flip ? (k / NJ) >> 1 : lane_mask;
        const bool keep_min = (lane & low_bit) == 0;
        uint32_t w[NJ];
        CUTE_UNROLL
        for (int j = 0; j < NJ; ++j)
          w[j] = sycl::permute_group_by_xor(sgrp, v[flip ? NJ - 1 - j : j],
                                            lane_mask);
        CUTE_UNROLL
        for (int j = 0; j < NJ; ++j)
          v[j] = keep_min ? sycl::min(v[j], w[j]) : sycl::max(v[j], w[j]);
      }
    }
  }
#endif
}

// Writes ids[0, n) ascending as unsigned to out[0, n); n <= kQsaSortMaxBlocks.
// Every lane of the sub-group calls it with the same arguments.
CUTLASS_DEVICE void sort_blocks(const int32_t *ids, int n, int32_t *out) {
#ifdef __SYCL_DEVICE_ONLY__
  constexpr int NJ = kQsaSortMaxBlocks / kSubgroupSize;
  auto sgrp = sycl::ext::oneapi::this_work_item::get_sub_group();
  const int lane = int(sgrp.get_local_linear_id());
  uint32_t v[NJ];
  CUTE_UNROLL
  for (int j = 0; j < NJ; ++j) {
    const int e = kSubgroupSize * j + lane;
    v[j] = e < n ? uint32_t(ids[e]) : 0xffffffffu;
  }
  sort_keys<NJ>(v);
  CUTE_UNROLL
  for (int j = 0; j < NJ; ++j) {
    const int e = NJ * lane + j;
    if (e < n)
      out[e] = int32_t(v[j]);
  }
  // The sub-group is one hardware thread: the stores above are ordered before
  // the loads that follow.
  sycl::group_barrier(sgrp);
#endif
}

} // namespace qsa_attn

} // namespace FLASH_NAMESPACE
