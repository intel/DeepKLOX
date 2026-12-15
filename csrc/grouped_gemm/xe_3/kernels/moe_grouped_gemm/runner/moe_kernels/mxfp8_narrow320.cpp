/***************************************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
/*! \file
    \brief One MoE kernel flavor per TU; Narrow-N bucket, BLK_N=320 (SG_8x4), selected for N=640. */
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_kernel_instantiate.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_launch.hpp"
CUTLASS_MOE_REGISTER_FLAVOR(mxfp8_e4m3_moe, GreedyMoE_MxFp8_narrow320, deepklox::moe::MxFp8Greedy_Narrow320)
