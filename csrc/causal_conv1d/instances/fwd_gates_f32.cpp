/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#include "../causal_conv1d_instances.hpp"

namespace FLASH_NAMESPACE::causal_conv1d_xe3 {

template cutlass::Status
causal_conv1d_fwd_launch<deepklox::causal_conv1d::YStore::kAligned64,
                         cutlass::bfloat16_t, float>(
    sycl::queue &,
    deepklox::causal_conv1d::CausalConv1dFwdArguments<cutlass::bfloat16_t,
                                                      float> const &,
    deepklox::causal_conv1d::GateCopy<cutlass::bfloat16_t> const &);

} // namespace FLASH_NAMESPACE::causal_conv1d_xe3
