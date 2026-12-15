/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include <cute/numeric/numeric_types.hpp>
#include <sycl/sycl.hpp>

namespace deepklox::conv3d_cl {

// Launch arguments; see launch() in kernels/conv3d_cl_kernel.hpp for the
// layouts.
struct Args {
  const cute::bfloat16_t *x;  // last frames of the input
  const cute::bfloat16_t *xp; // first Tp frames of the input (after Z zero
                              // frames), or nullptr when Tp == 0
  const cute::bfloat16_t *w;
  const float *bias;         // [Cout] or nullptr
  const cute::bfloat16_t *r; // residual [D, H, W, Cout] or nullptr
  cute::bfloat16_t *y;
  int D, Hin, Win, P, Cin, Cout, ldw, Z, Tp;
};

// One launcher per (NT, NS, KD) of CONV3D_CL_CONFIGS, all defined in
// instances/conv3d_cl.cpp.
template <int NT, int NS, int KD> void run(sycl::queue &q, const Args &a);

// Every compiled (NT columns, NS sub-groups across columns, KD) config;
// pick_block() in conv3d_xe3.cpp chooses among them.
#define CONV3D_CL_CONFIGS(X)                                                   \
  X(16, 1, 1)                                                                  \
  X(16, 1, 3)                                                                  \
  X(64, 1, 1)                                                                  \
  X(64, 2, 1)                                                                  \
  X(64, 4, 1)                                                                  \
  X(64, 1, 3)                                                                  \
  X(64, 2, 3)                                                                  \
  X(64, 4, 3)                                                                  \
  X(96, 1, 1)                                                                  \
  X(96, 2, 1)                                                                  \
  X(96, 4, 1)                                                                  \
  X(96, 1, 3)                                                                  \
  X(96, 2, 3)                                                                  \
  X(96, 4, 3)

} // namespace deepklox::conv3d_cl

namespace deepklox::conv3d_cf {

// Channel (cs) and frame (fs) strides in elements of x, xp and y; rows of a
// frame are W elements apart.
struct CfStrides {
  int64_t x_cs, x_fs, xp_cs, xp_fs, y_cs, y_fs;
};

// Channels-first launcher per KD.
template <int KD>
void run_cf(sycl::queue &q, const conv3d_cl::Args &a, const CfStrides &st);

} // namespace deepklox::conv3d_cf
