/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// MXFP4 MegaMOE instances with one unit a routed task (few tasks, no shared
// expert).
#include "megamoe_launch.hpp"

namespace megamoe {

void launch_one(sycl::queue &queue, const Args &a, int64_t workers,
                bool given_x, bool clamp) {
  using Small = Mxfp4Moe<8>;
  if (given_x)
    launch<OneUnitTasks<GivenX<Small>>>(queue, a, workers);
  else if (clamp)
    launch<OneUnitTasks<SwigluClamp<Small>>>(queue, a, workers);
  else
    launch<OneUnitTasks<Small>>(queue, a, workers);
}

void check_one(sycl::queue &queue, std::vector<KernelCheck> &out) {
  using Small = Mxfp4Moe<8>;
  check_kernel<OneUnitTasks<Small>>(queue, "mxfp4_one_8", out);
  check_kernel<OneUnitTasks<SwigluClamp<Small>>>(queue, "mxfp4_one_clamp_8",
                                                 out);
  check_kernel<OneUnitTasks<GivenX<Small>>>(queue, "mxfp4_one_givenx_8", out);
}

} // namespace megamoe
