/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#include "../gdn_instances_xe3.hpp"

namespace FLASH_NAMESPACE::gdn_xe3 {

template cutlass::Status
chunk_gdn_with_conv_in_chunk_kernels_launch<cutlass::bfloat16_t, float,
                                            cutlass::bfloat16_t>(
    sycl::queue &, deepklox::gdn::GDNConvArguments const &,
    deepklox::gdn::GDNArguments const &);

} // namespace FLASH_NAMESPACE::gdn_xe3
