/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#include "../gdn_instances_xe3.hpp"

// The chunk-blocked output kernels are in gdn_chunk_conv_state_f32_blocked.cpp.
extern template void
deepklox::gdn::detail::launch_stage_conv_tiled_by_width<cutlass::bfloat16_t,
                                                        float, true, true>(
    sycl::queue &, deepklox::gdn::GDNConvArguments const &);
extern template void
deepklox::gdn::detail::launch_stage_conv_tiled_by_width<cutlass::bfloat16_t,
                                                        float, false, true>(
    sycl::queue &, deepklox::gdn::GDNConvArguments const &);

namespace FLASH_NAMESPACE::gdn_xe3 {

template cutlass::Status chunk_causal_conv1d_launch<cutlass::bfloat16_t, float>(
    sycl::queue &, deepklox::gdn::GDNConvArguments const &);

} // namespace FLASH_NAMESPACE::gdn_xe3
