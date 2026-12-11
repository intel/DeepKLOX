/******************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 ******************************************************************************/
#pragma once

// Sub-group reductions shared by the KDA decode (kda_optimized.cpp) and MTP
// (kda_mtp.cpp) kernels.

#include <sycl/sycl.hpp>

namespace kda_reduce {

// Transposed sub-group sum of Count values: each xor stage halves the values a
// lane carries, so Count values take Count - 1 + log2(16 / Count) shuffles
// instead of 4 * Count, with a dependency chain about a third as long as
// Count independent reduce_over_group calls. Off is the first xor distance
// (sub-group size / 2). Lane l returns the total of x[l / (16 / Count)].
template <int Count, int Off, typename Sg>
inline float sg_transpose_sum(const Sg& sg, int lane, float* x) {
  if constexpr (Off == 0) {
    return x[0];
  } else if constexpr (Count > 1) {
    constexpr int kHalf = Count / 2;
    const bool upper = (lane & Off) != 0;
    #pragma unroll
    for (int j = 0; j < kHalf; ++j) {
      const float keep = upper ? x[j + kHalf] : x[j];
      const float send = upper ? x[j] : x[j + kHalf];
      x[j] = keep + sycl::permute_group_by_xor(sg, send, Off);
    }
    return sg_transpose_sum<kHalf, Off / 2>(sg, lane, x);
  } else {
    x[0] += sycl::permute_group_by_xor(sg, x[0], Off);
    return sg_transpose_sum<1, Off / 2>(sg, lane, x);
  }
}

// Sub-group totals of q.q and k.k (per-lane partial sums in qq and kk) for the
// l2norm of one token, returned in every lane: one transposed sum (lanes below
// SgSize / 2 end with q, the rest with k), then one exchange between halves.
template <int SgSize, typename Sg>
inline void qk_norm_sums(const Sg& sg, int lane, float& qq, float& kk) {
  float x[2] = {qq, kk};
  const float mine = sg_transpose_sum<2, SgSize / 2>(sg, lane, x);
  const float other =
      sycl::permute_group_by_xor(sg, mine, static_cast<unsigned>(SgSize / 2));
  const bool lower = (lane & (SgSize / 2)) == 0;
  qq = lower ? mine : other;
  kk = lower ? other : mine;
}

}  // namespace kda_reduce
