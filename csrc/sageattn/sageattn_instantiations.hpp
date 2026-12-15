/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * SageAttention V1 instantiation entry points (generated launcher functions).
 **************************************************************************************************/

#pragma once

#include <sycl/sycl.hpp>
#include "v1/sageattn_launcher.hpp"

namespace sageattn::detail {

int launch_sage_fp16_64(V1Options const& options);
int launch_sage_fp16_128(V1Options const& options);
int launch_sage_fp16_256(V1Options const& options);
int launch_sage_bf16_64(V1Options const& options);
int launch_sage_bf16_128(V1Options const& options);
int launch_sage_bf16_256(V1Options const& options);

}  // namespace sageattn::detail
