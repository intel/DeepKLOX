/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
/*! \file
    \brief Hinted uniform-M flavor (UniformMConfig, mid BLK_N=384). */

#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_kernel_instantiate.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_launch.hpp"

CUTLASS_MOE_REGISTER_FLAVOR(mxfp4_moe, GreedyMoE_MxFp4_uniform_mid384, deepklox::moe::MxFp4Greedy_UniformMid384)
