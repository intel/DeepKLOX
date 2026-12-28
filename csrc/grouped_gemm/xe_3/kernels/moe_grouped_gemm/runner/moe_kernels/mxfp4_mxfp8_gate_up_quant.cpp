/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
/*! \file
    \brief The gate/up kernel with the MX quantized output (moe_gemm out_scale), registered at static init. */
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_kernel_instantiate.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_launch.hpp"
CUTLASS_MOE_REGISTER_GATE_UP_QUANT_FLAVOR(mxfp4_mxfp8_moe, GreedyMoE_MxFp4MxFp8_256_512_64, deepklox::moe::MxFp4MxFp8GateUpQuant)
CUTLASS_MOE_REGISTER_GATE_UP_QUANT_DECODE(mxfp4_mxfp8_moe, MoeDecode_MxFp4MxFp8, deepklox::moe::MxFp4MxFp8Greedy)
