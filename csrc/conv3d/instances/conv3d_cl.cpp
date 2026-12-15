/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#include "conv3d/conv3d_instances.h"
#include "conv3d/kernels/conv3d_cl_kernel.hpp"

namespace deepklox::conv3d_cl {

// Sub-group tile and input prefetch per config: Cout <= 16 (NT = 16) 64 pixels
// with prefetch; blocks up to 128 columns 32 pixels, prefetch when KD = 3;
// wider blocks 40 pixels, no prefetch.
template <int NT, int NS, int KD> void run(sycl::queue &q, const Args &a) {
  constexpr bool kNarrow = NT == 16, kWide = NT * NS > 128;
  launch<NT, NS, KD, kNarrow ? 64 : (kWide ? 40 : 32),
         kNarrow || (!kWide && KD == 3)>(q, a);
}

#define CONV3D_CL_INSTANCE(NT, NS, KD)                                         \
  template void run<NT, NS, KD>(sycl::queue &, const Args &);
CONV3D_CL_CONFIGS(CONV3D_CL_INSTANCE)
#undef CONV3D_CL_INSTANCE

} // namespace deepklox::conv3d_cl
