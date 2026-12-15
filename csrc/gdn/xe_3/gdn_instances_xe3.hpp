/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

/* Definitions of the launches declared in gdn_instances_xe3.h. Include only
 * from the files under instances/. */

#include "gdn_instances_xe3.h"

#include "gdn/kernels/gdn_attention/xe35_causal_conv1d_mtp_kernels.hpp"
#include "gdn/kernels/gdn_attention/xe35_chunk_causal_conv1d_kernels.hpp"
#include "gdn/kernels/gdn_attention/xe35_chunk_gated_delta_rule_kernels.hpp"

namespace FLASH_NAMESPACE::gdn_xe3 {

template <typename T, typename StateT>
cutlass::Status
chunk_gated_delta_rule_launch(sycl::queue &queue,
                              deepklox::gdn::GDNArguments const &args) {
  return deepklox::gdn::chunk_gated_delta_rule_launch<T, StateT>(queue, args);
}

template <typename T, typename StateT, typename ConvStateT>
cutlass::Status chunk_gdn_with_conv_in_chunk_kernels_launch(
    sycl::queue &queue, deepklox::gdn::GDNConvArguments const &conv_args,
    deepklox::gdn::GDNArguments const &gdn_args) {
  return deepklox::gdn::detail::chunk_gdn_with_conv_in_chunk_kernels<
      T, StateT, ConvStateT>(queue, conv_args, gdn_args);
}

template <typename T, typename ConvStateT>
cutlass::Status
chunk_causal_conv1d_launch(sycl::queue &queue,
                           deepklox::gdn::GDNConvArguments const &args) {
  return deepklox::gdn::chunk_causal_conv1d_launch<T, ConvStateT>(queue, args);
}

template <class T, class TS>
cutlass::Status
causal_conv1d_mtp_launch(sycl::queue &queue,
                         deepklox::gdn::GDNConvMTPArguments<T, TS> args) {
  return deepklox::gdn::causal_conv1d_mtp_launch<T, TS>(queue, args);
}

} // namespace FLASH_NAMESPACE::gdn_xe3
