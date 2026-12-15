/***************************************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
/*! \file
    \brief One MoE kernel flavor per TU; Narrow-N bucket, BLK_N=256, selected below kNarrowNMax (pick_narrow_n). */
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_kernel_instantiate.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_launch.hpp"
CUTLASS_MOE_REGISTER_FLAVOR(fp8_tensor_moe, GreedyMoE_Fp8Tensor_narrow256, deepklox::moe::Fp8TensorGreedy_Narrow256)
CUTLASS_MOE_REGISTER_GATE_UP_FLAVOR(fp8_tensor_moe, GreedyMoE_Fp8Tensor_narrow256, deepklox::moe::Fp8TensorGreedy_Narrow256)
