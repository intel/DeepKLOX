/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// MegaMOE instances with an MXFP8 shared expert.
#include "megamoe_launch.hpp"

namespace megamoe {

void launch_mx8(sycl::queue &queue, const Args &a, int64_t workers, bool small,
                bool clamp) {
  using Small = Mxfp4Moe<8>;
  using Large = Mxfp4Moe<16>;
  if (clamp)
    small ? launch<SwigluClamp<SharedMxfp8<Small>>>(queue, a, workers)
          : launch<SwigluClamp<SharedMxfp8<Large>>>(queue, a, workers);
  else
    small ? launch<SharedMxfp8<Small>>(queue, a, workers)
          : launch<SharedMxfp8<Large>>(queue, a, workers);
}

void check_mx8(sycl::queue &queue, std::vector<KernelCheck> &out) {
  using Small = Mxfp4Moe<8>;
  using Large = Mxfp4Moe<16>;
  check_kernel<SharedMxfp8<Small>>(queue, "mxfp4_mx8_8", out);
  check_kernel<SharedMxfp8<Large>>(queue, "mxfp4_mx8_16", out);
  check_kernel<SwigluClamp<SharedMxfp8<Small>>>(queue, "mxfp4_mx8_clamp_8",
                                                out);
  check_kernel<SwigluClamp<SharedMxfp8<Large>>>(queue, "mxfp4_mx8_clamp_16",
                                                out);
}

} // namespace megamoe
