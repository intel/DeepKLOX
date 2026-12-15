/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
/*! \file
    \brief One MoE kernel flavor per TU; BLK_N=512 bucket, registered at static init for run_moe to dispatch. */
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_kernel_instantiate.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_launch.hpp"
CUTLASS_MOE_REGISTER_FLAVOR(int4_int8_moe, GreedyMoE_Int4Int8_256_512_64, deepklox::moe::Int4Int8Greedy_N512)
CUTLASS_MOE_REGISTER_GATE_UP_FLAVOR(int4_int8_moe, GreedyMoE_Int4Int8_256_512_64, deepklox::moe::Int4Int8Greedy_N512)
