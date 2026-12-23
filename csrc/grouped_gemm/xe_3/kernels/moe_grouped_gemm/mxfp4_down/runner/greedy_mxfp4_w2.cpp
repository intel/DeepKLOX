// Copyright (C) 2026 Intel Corporation, All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// MXFP4 w2 entry.
#include "greedy_mxfp4_traits.hpp"
#include "../kernel/xe_moe_gemm_greedy.hpp"

namespace deepklox::moe::mxfp4_down {
extern template void launch_greedy_config<
    GreedyDtype::MXFP4W2,
    GreedyTraits<GreedyDtype::MXFP4W2>::MidN,
    GreedyTraits<GreedyDtype::MXFP4W2>::TileK,
    GreedyStore::NativeNoBias>(sycl::queue&, GreedyArguments, int);

template void
launch_greedy<GreedyDtype::MXFP4W2>(sycl::queue&, GreedyArguments, int);
template bool greedy_wants_dynamic<GreedyDtype::MXFP4W2>(
    MoeDevice const&, int, int, int, int64_t, int);
}  // namespace deepklox::moe::mxfp4_down
