/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// Few-token MegaMOE kernel for calls that route in the kernel (M <= 4, MXFP4
// routed experts, BF16 or no shared expert) or pass top-k ids (M = 2): the
// routed tasks are the pairs, without the expert groups of the main kernel.
#pragma once

#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>

namespace megamoe {
struct Args;
struct KernelCheck;
} // namespace megamoe

namespace megamoe_small {
constexpr int kMaxTokens = 4;
void launch(sycl::queue &queue, const megamoe::Args &a, int64_t workers,
            bool softmax256 = false);
// Caller-given top-k ids (no router weight).
void launch_ids(sycl::queue &queue, const megamoe::Args &a, int64_t workers);
void check(sycl::queue &queue, std::vector<megamoe::KernelCheck> &out);
void check_ids(sycl::queue &queue, std::vector<megamoe::KernelCheck> &out);
} // namespace megamoe_small
