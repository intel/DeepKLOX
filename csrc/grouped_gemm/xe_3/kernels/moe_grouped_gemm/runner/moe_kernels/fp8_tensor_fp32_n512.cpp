/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
/*! \file
    \brief One MoE kernel flavor per TU; fp32 tensor-scaled fp8, BLK_N=512
   bucket, registered at static init for run_moe to dispatch. */
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_kernel_instantiate.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_launch.hpp"
CUTLASS_MOE_REGISTER_FLAVOR(fp8_tensor_fp32_moe,
                            GreedyMoE_Fp8TensorFp32_256_512_64,
                            deepklox::moe::Fp8TensorFp32Greedy_N512)
