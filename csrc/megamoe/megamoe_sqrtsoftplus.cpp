/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// MegaMOE instances with the sqrtsoftplus + bias router (256 or 384 experts).
#include "megamoe_launch.hpp"

namespace megamoe {

namespace {

template <template <class> class RouterW>
void launch_sqrtsp_router(sycl::queue &queue, const Args &a, int64_t workers,
                          bool small, bool clamp, bool shared_mx8) {
  if (shared_mx8) {
    if (clamp)
      launch_composed<SwigluClamp, SharedMxfp8, TailSplit, RouterW>(
          queue, a, workers, small);
    else
      launch_composed<SharedMxfp8, TailSplit, RouterW>(queue, a, workers,
                                                       small);
  } else {
    if (clamp)
      launch_composed<SwigluClamp, TailSplit, RouterW>(queue, a, workers,
                                                       small);
    else
      launch_composed<TailSplit, RouterW>(queue, a, workers, small);
  }
}

} // namespace

void launch_sqrtsoftplus(sycl::queue &queue, const Args &a, int64_t workers,
                         bool small, bool clamp, bool shared_mx8,
                         int64_t n_experts) {
  if (n_experts == 256)
    launch_sqrtsp_router<SqrtSoftplusBiasRouter256>(queue, a, workers, small,
                                                    clamp, shared_mx8);
  else
    launch_sqrtsp_router<SqrtSoftplusBiasRouter384>(queue, a, workers, small,
                                                    clamp, shared_mx8);
}

void check_sqrtsoftplus(sycl::queue &queue, std::vector<KernelCheck> &out) {
  check_composed<TailSplit, SqrtSoftplusBiasRouter256>(
      queue, "mxfp4_sqrtsp256_8", "mxfp4_sqrtsp256_16", out);
  check_composed<SwigluClamp, TailSplit, SqrtSoftplusBiasRouter256>(
      queue, "mxfp4_sqrtsp256_clamp_8", "mxfp4_sqrtsp256_clamp_16", out);
  check_composed<SharedMxfp8, TailSplit, SqrtSoftplusBiasRouter256>(
      queue, "mxfp4_sqrtsp256_mx8_8", "mxfp4_sqrtsp256_mx8_16", out);
  check_composed<SwigluClamp, SharedMxfp8, TailSplit,
                 SqrtSoftplusBiasRouter256>(
      queue, "mxfp4_sqrtsp256_mx8_clamp_8", "mxfp4_sqrtsp256_mx8_clamp_16",
      out);

  check_composed<TailSplit, SqrtSoftplusBiasRouter384>(queue, "mxfp4_sqrtsp_8",
                                                       "mxfp4_sqrtsp_16", out);
  check_composed<SwigluClamp, TailSplit, SqrtSoftplusBiasRouter384>(
      queue, "mxfp4_sqrtsp_clamp_8", "mxfp4_sqrtsp_clamp_16", out);
  check_composed<SharedMxfp8, TailSplit, SqrtSoftplusBiasRouter384>(
      queue, "mxfp4_sqrtsp_mx8_8", "mxfp4_sqrtsp_mx8_16", out);
  check_composed<SwigluClamp, SharedMxfp8, TailSplit,
                 SqrtSoftplusBiasRouter384>(queue, "mxfp4_sqrtsp_mx8_clamp_8",
                                            "mxfp4_sqrtsp_mx8_clamp_16", out);
}

} // namespace megamoe
