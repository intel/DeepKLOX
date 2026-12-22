/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

/* Definition of the launch declared in causal_conv1d_instances.h. Include only
 * from the files under instances/. */

#include "causal_conv1d_instances.h"

#include "causal_conv1d/kernels/causal_conv1d_kernels.hpp"

namespace FLASH_NAMESPACE::causal_conv1d_xe3 {

template <deepklox::causal_conv1d::YStore kY, class T, class TS>
cutlass::Status causal_conv1d_fwd_launch(
    sycl::queue &queue,
    deepklox::causal_conv1d::CausalConv1dFwdArguments<T, TS> const &args) {
  return deepklox::causal_conv1d::causal_conv1d_fwd<kY>(queue, args);
}

template <deepklox::causal_conv1d::YStore kY, class T, class TS>
cutlass::Status causal_conv1d_fwd_launch(
    sycl::queue &queue,
    deepklox::causal_conv1d::CausalConv1dFwdArguments<T, TS> const &args,
    deepklox::causal_conv1d::GateCopy<T> const &gates) {
  return deepklox::causal_conv1d::causal_conv1d_fwd<kY>(queue, args, gates);
}

} // namespace FLASH_NAMESPACE::causal_conv1d_xe3
