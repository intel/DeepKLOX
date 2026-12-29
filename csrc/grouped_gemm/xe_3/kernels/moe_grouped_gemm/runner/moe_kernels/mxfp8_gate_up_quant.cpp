/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
/*! \file
    \brief The gate/up kernel with the MX quantized output (moe_gemm out_scale), registered at static init. */
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_kernel_instantiate.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_launch.hpp"
CUTLASS_MOE_REGISTER_GATE_UP_QUANT_FLAVOR(mxfp8_e4m3_moe, GreedyMoE_MxFp8_256_512_64, deepklox::moe::MxFp8GateUpQuant)
CUTLASS_MOE_REGISTER_GATE_UP_QUANT_DECODE(mxfp8_e4m3_moe, MoeDecode_MxFp8, deepklox::moe::MxFp8Greedy)
