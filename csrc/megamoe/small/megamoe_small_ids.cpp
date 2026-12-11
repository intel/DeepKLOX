/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// Few-token MegaMOE instance: caller-given top-k ids, MXFP4 routed experts, no
// shared expert. A separate translation unit, so that it does not change the
// code of the router instance.
#include "megamoe_small_instance.hpp"

namespace megamoe_small {

using IdsInstance = GivenIds<Qwen38Mxfp4<8>>;

void launch_ids(sycl::queue &queue, const megamoe::Args &args,
                int64_t workers) {
  launch_instance<IdsInstance>(queue, args, workers);
}

void check_ids(sycl::queue &queue, std::vector<megamoe::KernelCheck> &out) {
  check_instance<IdsInstance>(queue, out, "mxfp4_small_ids_8");
}

} // namespace megamoe_small
