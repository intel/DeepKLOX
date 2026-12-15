/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
/*! \file
    \brief The fp8_tensor_fp32_moe decode kernel (moe_launch.hpp), registered at
   static init. */
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_kernel_instantiate.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_launch.hpp"

CUTLASS_MOE_REGISTER_DECODE(fp8_tensor_fp32_moe, MoeDecode_Fp8TensorFp32,
                            deepklox::moe::Fp8TensorFp32Greedy)
