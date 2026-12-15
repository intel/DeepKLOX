/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#include "../gdn_instances_xe3.hpp"

namespace FLASH_NAMESPACE::gdn_xe3 {

template cutlass::Status
causal_conv1d_mtp_launch<cutlass::bfloat16_t, cutlass::bfloat16_t>(
    sycl::queue &, deepklox::gdn::GDNConvMTPArguments<cutlass::bfloat16_t,
                                                      cutlass::bfloat16_t>);

} // namespace FLASH_NAMESPACE::gdn_xe3
