// Copyright (C) 2026 Intel Corporation, All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// MXFP4 w2 decode launcher.
#include "greedy_mxfp4_traits.hpp"
#include "../kernel/xe_moe_decode_mxfp4.hpp"

namespace deepklox::moe::mxfp4_down {
template bool launch_mxfp4_decode<GreedyDtype::MXFP4W2>(
    sycl::queue&, GreedyArguments const&, int);
}  // namespace deepklox::moe::mxfp4_down
