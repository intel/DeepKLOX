/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// MegaMOE instances with BF16 or FP16 routed experts.
#include "megamoe_launch.hpp"

namespace megamoe {

template <bool kFp16, int kSliceCols, bool kOneUnit>
static void launch_w16_t(sycl::queue &queue, const Args &a, int64_t workers,
                         bool clamp) {
  using Base = RoutedW16<Mxfp4Moe<8>, kFp16, kSliceCols, kOneUnit>;
  clamp ? launch<SwigluClamp<Base>>(queue, a, workers)
        : launch<Base>(queue, a, workers);
}

// Task layouts of task_mode.
void launch_w16(sycl::queue &queue, const Args &a, int64_t workers, bool fp16,
                bool clamp, int mode) {
  switch (mode) {
  case 0:
    fp16 ? launch_w16_t<true, 32, false>(queue, a, workers, clamp)
         : launch_w16_t<false, 32, false>(queue, a, workers, clamp);
    break;
  case 1:
    fp16 ? launch_w16_t<true, 32, true>(queue, a, workers, clamp)
         : launch_w16_t<false, 32, true>(queue, a, workers, clamp);
    break;
  default:
    fp16 ? launch_w16_t<true, 16, true>(queue, a, workers, clamp)
         : launch_w16_t<false, 16, true>(queue, a, workers, clamp);
  }
}

template <bool kFp16, int kSliceCols, bool kOneUnit>
static void check_w16_t(sycl::queue &queue, std::vector<KernelCheck> &out,
                        const char *name, const char *clamped) {
  using Base = RoutedW16<Mxfp4Moe<8>, kFp16, kSliceCols, kOneUnit>;
  check_kernel<Base>(queue, name, out);
  check_kernel<SwigluClamp<Base>>(queue, clamped, out);
}

void check_w16(sycl::queue &queue, std::vector<KernelCheck> &out) {
  check_w16_t<false, 32, false>(queue, out, "bf16", "bf16_clamp");
  check_w16_t<false, 32, true>(queue, out, "bf16_one32", "bf16_one32_clamp");
  check_w16_t<false, 16, true>(queue, out, "bf16_one16", "bf16_one16_clamp");
  check_w16_t<true, 32, false>(queue, out, "fp16", "fp16_clamp");
  check_w16_t<true, 32, true>(queue, out, "fp16_one32", "fp16_one32_clamp");
  check_w16_t<true, 16, true>(queue, out, "fp16_one16", "fp16_one16_clamp");
}

} // namespace megamoe
