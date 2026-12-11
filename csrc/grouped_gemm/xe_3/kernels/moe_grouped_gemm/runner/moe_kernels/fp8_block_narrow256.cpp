/***************************************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
/*! \file
    \brief One MoE kernel flavor per TU; fp8 block-scale Narrow-N bucket, BLK_N=256 (no 384: SG_N 48 doesn't divide the 128-wide block scale). */
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_kernel_instantiate.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_launch.hpp"
CUTLASS_MOE_REGISTER_FLAVOR(fp8_block_moe, GreedyMoE_Fp8BlockFp32_narrow256, deepklox::moe::Fp8BlockGreedy_Narrow256)
