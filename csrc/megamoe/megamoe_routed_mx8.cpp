/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// MegaMOE instances with MXFP8 (W8A8) routed experts, optionally with an MXFP8
// shared expert.
#include <string>

#include "megamoe_launch.hpp"

namespace megamoe {

// Compose<Ws..., RoutedMxfp8> with or without the SwiGLU clamp.
template <template <class> class... Ws>
static void launch_clamped(sycl::queue &queue, const Args &a, int64_t workers,
                           bool small, bool clamp) {
  clamp ? launch_composed<Ws..., SwigluClamp, RoutedMxfp8>(queue, a, workers,
                                                           small)
        : launch_composed<Ws..., RoutedMxfp8>(queue, a, workers, small);
}
template <template <class> class... Ws>
static void check_clamped(sycl::queue &queue, const std::string &name,
                          std::vector<KernelCheck> &out) {
  check_composed<Ws..., RoutedMxfp8>(queue, (name + "_8").c_str(),
                                     (name + "_16").c_str(), out);
  check_composed<Ws..., SwigluClamp, RoutedMxfp8>(
      queue, (name + "_clamp_8").c_str(), (name + "_clamp_16").c_str(), out);
}

// mode (task_mode) 1: one unit a task. shared: the MXFP8 shared expert as
// dense tasks; packed_shared: as one more routed expert (SharedApart).
void launch_routed_mx8(sycl::queue &queue, const Args &a, int64_t workers,
                       bool small, bool clamp, bool shared, int mode,
                       bool packed_shared) {
  if (packed_shared)
    mode ? launch_clamped<OneUnitTasks, SharedApart>(queue, a, workers, small,
                                                     clamp)
         : launch_clamped<SharedApart>(queue, a, workers, small, clamp);
  else if (shared)
    mode ? launch_clamped<OneUnitTasks, SharedMxfp8>(queue, a, workers, small,
                                                     clamp)
         : launch_clamped<SharedMxfp8>(queue, a, workers, small, clamp);
  else
    mode ? launch_clamped<OneUnitTasks>(queue, a, workers, small, clamp)
         : launch_clamped<>(queue, a, workers, small, clamp);
}

void check_routed_mx8(sycl::queue &queue, std::vector<KernelCheck> &out) {
  check_clamped<>(queue, "mxfp8", out);
  check_clamped<SharedMxfp8>(queue, "mxfp8_mx8", out);
  check_clamped<SharedApart>(queue, "mxfp8_packed", out);
  check_clamped<OneUnitTasks>(queue, "mxfp8_one", out);
  check_clamped<OneUnitTasks, SharedMxfp8>(queue, "mxfp8_one_mx8", out);
  check_clamped<OneUnitTasks, SharedApart>(queue, "mxfp8_one_packed", out);
}

} // namespace megamoe
