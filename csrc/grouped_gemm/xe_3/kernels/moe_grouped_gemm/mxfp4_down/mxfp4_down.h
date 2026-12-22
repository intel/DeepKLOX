// Copyright (C) 2026 Intel Corporation, All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <torch/all.h>

#include "../runner/moe_api.hpp"

namespace deepklox::moe::mxfp4_down {

// MXFP4 down-projection MoE GEMM (no bias) on the DeepKLOX operands and packed
// scale surfaces: A scales one [K/32][round_up(m_e, 4)] slice per expert, B
// scales [E][K/32][sb_pitch]. Returns false, launching nothing, when the B scale
// pitch is not N or K > N (a gate/up shape). `device` is the queue's MoeSetup::device.
bool run(const MoeDevice& device, const at::Tensor& A, const at::Tensor& B, const at::Tensor& a_scale,
         const at::Tensor& b_scale, at::Tensor& output, const at::Tensor& counts,
         int64_t N, int64_t K, int64_t num_experts, int64_t num_tokens, int sb_pitch);

}  // namespace deepklox::moe::mxfp4_down
