/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

/* Kernel launches the Xe3p GDN adapters call, declared only. Each one forwards
 * to the launcher of the same name in deepklox::gdn.
 * The definitions are in gdn_instances_xe3.hpp, and each specialization is
 * explicitly instantiated in its own file under instances/. Call them qualified
 * (FLASH_NAMESPACE::gdn_xe3::...): the launchers with the same names are found
 * by argument-dependent lookup. */

#include <sycl/sycl.hpp>

#include "cutlass/cutlass.h"

#include "../../namespace_config.h"
#include "gdn/kernels/gdn_attention/xe35_causal_conv1d_mtp_kernels.hpp"
#include "gdn/kernels/gdn_attention/xe35_chunk_causal_conv1d.hpp"
#include "gdn/kernels/gdn_attention/xe35_chunk_gated_delta_rule.hpp"

namespace FLASH_NAMESPACE::gdn_xe3 {

template <typename T, typename StateT>
cutlass::Status
chunk_gated_delta_rule_launch(sycl::queue &queue,
                              deepklox::gdn::GDNArguments const &args);

template <typename T, typename StateT, typename ConvStateT>
cutlass::Status chunk_gdn_with_conv_in_chunk_kernels_launch(
    sycl::queue &queue, deepklox::gdn::GDNConvArguments const &conv_args,
    deepklox::gdn::GDNArguments const &gdn_args);

template <typename T, typename ConvStateT>
cutlass::Status
chunk_causal_conv1d_launch(sycl::queue &queue,
                           deepklox::gdn::GDNConvArguments const &args);

template <class T, class TS>
cutlass::Status
causal_conv1d_mtp_launch(sycl::queue &queue,
                         deepklox::gdn::GDNConvMTPArguments<T, TS> args);

/* The stages of deepklox::gdn::chunk_gdn_with_conv_launch, run through the
 * launches above. */
template <typename T, typename StateT, typename ConvStateT>
struct ChunkGdnWithConvInstanceStages {
  static cutlass::Status
  in_chunk_kernels(sycl::queue &queue,
                   deepklox::gdn::GDNConvArguments const &conv_args,
                   deepklox::gdn::GDNArguments const &gdn_args) {
    return FLASH_NAMESPACE::gdn_xe3::
        chunk_gdn_with_conv_in_chunk_kernels_launch<T, StateT, ConvStateT>(
            queue, conv_args, gdn_args);
  }
  static cutlass::Status
  conv(sycl::queue &queue, deepklox::gdn::GDNConvArguments const &conv_args) {
    return FLASH_NAMESPACE::gdn_xe3::chunk_causal_conv1d_launch<T, ConvStateT>(
        queue, conv_args);
  }
  static cutlass::Status chunk(sycl::queue &queue,
                               deepklox::gdn::GDNArguments const &gdn_args) {
    return FLASH_NAMESPACE::gdn_xe3::chunk_gated_delta_rule_launch<T, StateT>(
        queue, gdn_args);
  }
};

} // namespace FLASH_NAMESPACE::gdn_xe3
