/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#include "megamoe_launch.hpp"

namespace megamoe {

void launch_pair(sycl::queue &queue, const Args &a, int64_t workers, bool small,
                 int mode, int slice, int64_t experts) {
  if (a.H == kPairFixedHidden && slice == kPairWideSlice) {
    const int64_t tasks = int64_t(a.topk) * (a.I / kPairLargeSlice);
    // Full checkpoint top-8: retain complete waves for repeated experts.
    if (experts == 256 && a.topk == 8 && a.I % kPairLargeSlice == 0 &&
        tasks >= workers && tasks % workers == 0)
      launch_composed<LargeSlicePairRows, OneUnitTasks>(queue, a, workers,
                                                        small);
    else
      launch_composed<FixedHiddenPairRows, OneUnitTasks>(queue, a, workers,
                                                         small);
  } else if (slice == kPairWideSlice)
    launch_composed<WidePairRows, OneUnitTasks>(queue, a, workers, small);
  else if (mode)
    launch_composed<PairRows, OneUnitTasks>(queue, a, workers, small);
  else
    launch_composed<PairRows>(queue, a, workers, small);
}

void check_pair(sycl::queue &queue, std::vector<KernelCheck> &out) {
  check_composed<PairRows>(queue, "mxfp4_pair_8", "mxfp4_pair_16", out);
  check_composed<PairRows, OneUnitTasks>(queue, "mxfp4_pair_one_8",
                                         "mxfp4_pair_one_16", out);
  check_composed<WidePairRows, OneUnitTasks>(queue, "mxfp4_pair_wide_one_8",
                                             "mxfp4_pair_wide_one_16", out);
  check_composed<FixedHiddenPairRows, OneUnitTasks>(
      queue, "mxfp4_pair_fixed_one_8", "mxfp4_pair_fixed_one_16", out);
  check_composed<LargeSlicePairRows, OneUnitTasks>(
      queue, "mxfp4_pair_large_one_8", "mxfp4_pair_large_one_16", out);
}

} // namespace megamoe
