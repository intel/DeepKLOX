// Copyright (C) 2026 Intel Corporation, All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#include "greedy_mxfp4_traits.hpp"
#include "../kernel/xe_moe_gemm_greedy.hpp"

namespace deepklox::moe::mxfp4_down {
template void launch_greedy_config<
    GreedyDtype::MXFP4W2,
    GreedyTraits<GreedyDtype::MXFP4W2>::MidN,
    GreedyTraits<GreedyDtype::MXFP4W2>::TileK,
    GreedyStore::NativeNoBias>(sycl::queue&, GreedyArguments, int);
}  // namespace deepklox::moe::mxfp4_down
