/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * SageAttention V2 instantiation entry points (generated launcher functions).
 **************************************************************************************************/

#pragma once

#include "sageattn_v2_launcher.hpp"

namespace sageattn::detail {

// FP8 (per-tensor E4M3, fp16-DPAS). head_dim 64/128/256, output fp16/bf16, smooth_v on/off.
int launch_sage_v2_fp8_64_fp16(V2Options const& options, bool smooth_v);
int launch_sage_v2_fp8_64_bf16(V2Options const& options, bool smooth_v);
int launch_sage_v2_fp8_128_fp16(V2Options const& options, bool smooth_v);
int launch_sage_v2_fp8_128_bf16(V2Options const& options, bool smooth_v);
int launch_sage_v2_fp8_256_fp16(V2Options const& options, bool smooth_v);
int launch_sage_v2_fp8_256_bf16(V2Options const& options, bool smooth_v);

// MXFP8 (E4M3 + UE8M0 block scale), Xe3P/CRI. Output fp16/bf16.
int launch_sage_v2_mxfp8_64_fp16(V2Options const& options);
int launch_sage_v2_mxfp8_64_bf16(V2Options const& options);
int launch_sage_v2_mxfp8_128_fp16(V2Options const& options);
int launch_sage_v2_mxfp8_128_bf16(V2Options const& options);
int launch_sage_v2_mxfp8_256_fp16(V2Options const& options);
int launch_sage_v2_mxfp8_256_bf16(V2Options const& options);

}  // namespace sageattn::detail
