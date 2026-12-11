/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// MegaMOE instances with the GLM-5.x sigmoid + bias router.
#include "megamoe_launch.hpp"

namespace megamoe {

void launch_sigmoid(sycl::queue &queue, const Args &a, int64_t workers,
                    bool small, bool clamp, bool given_x, bool apart) {
  if (apart)
    launch_composed<GivenX, SharedApart, TailSplit, SigmoidBiasRouter>(
        queue, a, workers, small);
  else if (given_x)
    launch_composed<GivenX, SigmoidBiasRouter>(queue, a, workers, small);
  else if (clamp)
    launch_composed<SwigluClamp, SigmoidBiasRouter>(queue, a, workers, small);
  else
    launch_composed<SigmoidBiasRouter>(queue, a, workers, small);
}

void check_sigmoid(sycl::queue &queue, std::vector<KernelCheck> &out) {
  check_composed<SigmoidBiasRouter>(queue, "mxfp4_sigmoid_8",
                                    "mxfp4_sigmoid_16", out);
  check_composed<GivenX, SigmoidBiasRouter>(queue, "mxfp4_sigmoid_givenx_8",
                                            "mxfp4_sigmoid_givenx_16", out);
  check_composed<SwigluClamp, SigmoidBiasRouter>(queue, "mxfp4_sigmoid_clamp_8",
                                                 "mxfp4_sigmoid_clamp_16", out);
  check_composed<GivenX, SharedApart, TailSplit, SigmoidBiasRouter>(
      queue, "mxfp4_sigmoid_apart_8", "mxfp4_sigmoid_apart_16", out);
}

} // namespace megamoe
