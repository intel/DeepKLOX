/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// Few-token MegaMOE instance: in-kernel router, MXFP4 routed experts, BF16
// (or no) shared expert.
#include "megamoe_small_instance.hpp"

namespace megamoe_small {

using Instance = Qwen38Mxfp4<8>;
using Instance256 = SoftmaxRouter256<Qwen38Mxfp4<8>>;

void launch(sycl::queue &queue, const megamoe::Args &args, int64_t workers,
            bool softmax256) {
  if (softmax256)
    launch_instance<Instance256>(queue, args, workers);
  else
    launch_instance<Instance>(queue, args, workers);
}

void check(sycl::queue &queue, std::vector<megamoe::KernelCheck> &out) {
  check_instance<Instance>(queue, out, "mxfp4_small_8");
  check_instance<Instance256>(queue, out, "mxfp4_small_256_8");
  check_ids(queue, out);
}

} // namespace megamoe_small
