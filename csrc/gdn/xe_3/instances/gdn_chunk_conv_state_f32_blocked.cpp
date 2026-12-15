/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#include "../gdn_instances_xe3.hpp"

template void
deepklox::gdn::detail::launch_stage_conv_tiled_by_width<cutlass::bfloat16_t,
                                                        float, true, true>(
    sycl::queue &, deepklox::gdn::GDNConvArguments const &);
template void
deepklox::gdn::detail::launch_stage_conv_tiled_by_width<cutlass::bfloat16_t,
                                                        float, false, true>(
    sycl::queue &, deepklox::gdn::GDNConvArguments const &);
