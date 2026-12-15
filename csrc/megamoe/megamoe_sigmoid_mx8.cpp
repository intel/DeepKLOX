/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// MegaMOE instances with the sigmoid + bias router and MXFP8 (W8A8) routed
// experts, optionally with the packed MXFP8 shared expert.
#include <string>

#include "megamoe_launch.hpp"

namespace megamoe {

template <template <class> class... Ws>
static void launch_clamped(sycl::queue &queue, const Args &a, int64_t workers,
                           bool small, bool clamp) {
  clamp ? launch_composed<Ws..., SwigluClamp, SigmoidBiasRouter, RoutedMxfp8>(
              queue, a, workers, small)
        : launch_composed<Ws..., SigmoidBiasRouter, RoutedMxfp8>(
              queue, a, workers, small);
}
template <template <class> class... Ws>
static void check_clamped(sycl::queue &queue, const std::string &name,
                          std::vector<KernelCheck> &out) {
  check_composed<Ws..., SigmoidBiasRouter, RoutedMxfp8>(
      queue, (name + "_8").c_str(), (name + "_16").c_str(), out);
  check_composed<Ws..., SwigluClamp, SigmoidBiasRouter, RoutedMxfp8>(
      queue, (name + "_clamp_8").c_str(), (name + "_clamp_16").c_str(), out);
}

// mode (task_mode) 1: one unit a task; apart: the packed shared expert.
void launch_sigmoid_mx8(sycl::queue &queue, const Args &a, int64_t workers,
                        bool small, bool clamp, bool apart, int mode) {
  if (apart)
    mode ? launch_clamped<OneUnitTasks, SharedApart>(queue, a, workers, small,
                                                     clamp)
         : launch_clamped<SharedApart>(queue, a, workers, small, clamp);
  else
    mode ? launch_clamped<OneUnitTasks>(queue, a, workers, small, clamp)
         : launch_clamped<>(queue, a, workers, small, clamp);
}

void check_sigmoid_mx8(sycl::queue &queue, std::vector<KernelCheck> &out) {
  check_clamped<>(queue, "mxfp8_sigmoid", out);
  check_clamped<SharedApart>(queue, "mxfp8_sigmoid_packed", out);
  check_clamped<OneUnitTasks>(queue, "mxfp8_sigmoid_one", out);
  check_clamped<OneUnitTasks, SharedApart>(queue, "mxfp8_sigmoid_one_packed",
                                           out);
}

} // namespace megamoe
