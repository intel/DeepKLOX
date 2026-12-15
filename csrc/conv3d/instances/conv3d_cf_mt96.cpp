/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#include "conv3d/conv3d_instances.h"
#include "conv3d/kernels/conv3d_cf_kernel.hpp"

namespace deepklox::conv3d_cf {

// 96 output channels x 32 pixels per sub-group; 32 output channels for Cout
// <= 32.
template <int KD>
void run_cf(sycl::queue &q, const conv3d_cl::Args &a, const CfStrides &st) {
  if (a.Cout <= 32)
    launch<32, 32, KD>(q, a, st);
  else
    launch<96, 32, KD>(q, a, st);
}

template void run_cf<1>(sycl::queue &, const conv3d_cl::Args &,
                        const CfStrides &);
template void run_cf<3>(sycl::queue &, const conv3d_cl::Args &,
                        const CfStrides &);

} // namespace deepklox::conv3d_cf
