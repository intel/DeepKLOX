/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

/* The forward launch causal_conv1d_xe3.cpp and gdn/xe_3/gdn_conv_xe3.cpp
 * call, declared only. It forwards to
 * deepklox::causal_conv1d::causal_conv1d_fwd; the definition is in
 * causal_conv1d_instances.hpp, and each specialization is explicitly
 * instantiated in its own file under instances/. */

#include <sycl/sycl.hpp>

#include "cutlass/cutlass.h"

#include "../namespace_config.h"
#include "causal_conv1d/kernels/causal_conv1d.hpp"

namespace FLASH_NAMESPACE::causal_conv1d_xe3 {

template <deepklox::causal_conv1d::YStore kY, class T, class TS>
cutlass::Status causal_conv1d_fwd_launch(
    sycl::queue &queue,
    deepklox::causal_conv1d::CausalConv1dFwdArguments<T, TS> const &args);

template <deepklox::causal_conv1d::YStore kY, class T, class TS>
cutlass::Status causal_conv1d_fwd_launch(
    sycl::queue &queue,
    deepklox::causal_conv1d::CausalConv1dFwdArguments<T, TS> const &args,
    deepklox::causal_conv1d::GateCopy<T> const &gates);

} // namespace FLASH_NAMESPACE::causal_conv1d_xe3
