/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include <optional>

#include "namespace_config.h"
#include <torch/all.h>

namespace FLASH_NAMESPACE {

// BF16 conv3d forward on channels-last activations, stride 1, dilation 1,
// spatial zero padding P (0 or 1) done inside the op. The temporal input is
// [zero_frames zeros | x_prev | x] (the caller's causal frames without a copy);
// there is no other temporal padding.
//
//   x, x_prev  [1, Cin, T, Hin, Win] bf16, channels_last_3d contiguous, Cin %
//   32 == 0; x_prev optional w          [KD*9*Cin, max(32, Cout rounded up to
//   8)] bf16 contiguous, from conv3d_cl_prepare_weight
//              (row = (kd*9 + kh*3 + kw)*Cin + ci, zero columns past Cout)
//   bias       [Cout] bf16 or fp32, or None
//   residual   optional, out's shape and layout, added before the rounding
//   out        [1, Cout, D, Hin + 2P - 2, Win + 2P - 2] bf16, channels_last_3d
//   contiguous,
//              D = zero_frames + T(x_prev) + T(x) - (KD - 1)
// KD (the temporal kernel size) is 3 or 1; the spatial kernel is 3x3. FP32
// accumulation, one rounding to bf16.
void conv3d_cl_fwd(const at::Tensor &x, const at::Tensor &w,
                   const std::optional<at::Tensor> &bias, at::Tensor &out,
                   int64_t kd, int64_t padding,
                   const std::optional<at::Tensor> &x_prev, int64_t zero_frames,
                   const std::optional<at::Tensor> &residual);

// Channels-first variant (bit-exact with the 16-channel-block summation order
// cb, kd, kh, kw; see kernels/conv3d_cf_kernel.hpp): x, x_prev [1, Cin, T, Hin,
// Win] contiguous, Cin % 16 == 0; w [Cout, kd*9*Cin] from
// conv3d_cf_prepare_weight; out [1, Cout, D, H, W] contiguous. With padding 1,
// W * 2 bytes and the input bases are 64-byte aligned.
void conv3d_cf_fwd(const at::Tensor &x, const at::Tensor &w,
                   const std::optional<at::Tensor> &bias, at::Tensor &out,
                   int64_t kd, int64_t padding,
                   const std::optional<at::Tensor> &x_prev,
                   int64_t zero_frames);

} // namespace FLASH_NAMESPACE
