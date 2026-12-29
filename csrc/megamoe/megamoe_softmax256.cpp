/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// MegaMOE instances with the 256-expert top-8 softmax router.
#include "megamoe_launch.hpp"

namespace megamoe {

void launch_softmax256(sycl::queue &queue, const Args &a, int64_t workers,
                       bool small, bool clamp, bool shared_mx8, bool one_unit) {
  if (one_unit) {
    launch<OneUnitTasks<SoftmaxRouter256<Mxfp4Moe<8>>>>(queue, a, workers);
  } else if (shared_mx8) {
    if (clamp)
      launch_composed<SwigluClamp, SharedMxfp8, TailSplit, SoftmaxRouter256>(
          queue, a, workers, small);
    else
      launch_composed<SharedMxfp8, TailSplit, SoftmaxRouter256>(queue, a,
                                                                workers, small);
  } else if (clamp) {
    launch_composed<SwigluClamp, TailSplit, SoftmaxRouter256>(queue, a, workers,
                                                              small);
  } else {
    launch_composed<TailSplit, SoftmaxRouter256>(queue, a, workers, small);
  }
}

void check_softmax256(sycl::queue &queue, std::vector<KernelCheck> &out) {
  check_kernel<OneUnitTasks<SoftmaxRouter256<Mxfp4Moe<8>>>>(
      queue, "mxfp4_softmax256_one_8", out);
  check_composed<TailSplit, SoftmaxRouter256>(queue, "mxfp4_softmax256_8",
                                              "mxfp4_softmax256_16", out);
  check_composed<SwigluClamp, TailSplit, SoftmaxRouter256>(
      queue, "mxfp4_softmax256_clamp_8", "mxfp4_softmax256_clamp_16", out);
  check_composed<SharedMxfp8, TailSplit, SoftmaxRouter256>(
      queue, "mxfp4_softmax256_mx8_8", "mxfp4_softmax256_mx8_16", out);
  check_composed<SwigluClamp, SharedMxfp8, TailSplit, SoftmaxRouter256>(
      queue, "mxfp4_softmax256_mx8_clamp_8", "mxfp4_softmax256_mx8_clamp_16",
      out);
}

} // namespace megamoe
