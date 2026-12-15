/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Expand paired route-block metadata into native compute-block metadata.
 **************************************************************************************************/
#pragma once

#include <ATen/ATen.h>
#include <sycl/sycl.hpp>

#include <algorithm>

#include "namespace_config.h"

namespace FLASH_NAMESPACE::bsa {

template <int Factor>
class BsaExpandRouteMetadataKernel;

template <int Factor>
std::pair<at::Tensor, at::Tensor> expand_route_metadata(
    const at::Tensor& counts, const at::Tensor& indices,
    int route_q_blocks, int compute_q_blocks, int compute_kv_blocks,
    sycl::queue& queue) {
  TORCH_CHECK(counts.is_xpu() && indices.is_xpu() &&
                  counts.device() == indices.device() &&
                  counts.scalar_type() == at::kInt &&
                  indices.scalar_type() == at::kInt &&
                  counts.is_contiguous() && indices.is_contiguous() &&
                  counts.dim() == 1 && indices.dim() == 2,
              "route metadata expansion requires contiguous int32 XPU counts "
              "and indices");
  TORCH_CHECK(indices.size(0) == counts.numel() && indices.size(1) > 0,
              "route metadata expansion requires indices [len(counts), Kmax]");
  TORCH_CHECK(route_q_blocks > 0 && compute_q_blocks > 0 &&
                  compute_kv_blocks > 0 && counts.numel() % route_q_blocks == 0,
              "route metadata expansion requires consistent positive shapes");

  int64_t const heads = counts.numel() / route_q_blocks;
  int64_t const capacity = indices.size(1);
  int64_t const expanded_rows = heads * compute_q_blocks;
  int64_t const expanded_capacity = std::min<int64_t>(
      capacity * Factor, compute_kv_blocks);
  auto expanded_counts = at::empty({expanded_rows}, counts.options());
  auto expanded_indices =
      at::empty({expanded_rows, expanded_capacity}, indices.options());

  int const* source_counts = counts.data_ptr<int>();
  int const* source_indices = indices.data_ptr<int>();
  int* destination_counts = expanded_counts.data_ptr<int>();
  int* destination_indices = expanded_indices.data_ptr<int>();
  int const source_capacity = int(capacity);
  int const destination_capacity = int(expanded_capacity);
  queue.submit([&](sycl::handler& handler) {
    handler.parallel_for<BsaExpandRouteMetadataKernel<Factor>>(
        sycl::range<1>(size_t(expanded_rows) * 32),
        [=](sycl::id<1> id) {
          int const row = int(id[0]) / 32;
          int const lane = int(id[0]) % 32;
          int const head = row / compute_q_blocks;
          int const compute_q_block = row % compute_q_blocks;
          int const route_row =
              head * route_q_blocks + compute_q_block / Factor;
          int const count = source_counts[route_row];
          int valid = count * Factor;
          if (count > 0) {
            int const last =
                source_indices[size_t(route_row) * source_capacity + count - 1];
            int const tail = compute_kv_blocks - last * Factor;
            if (tail <= 0) {
              valid = 0;
            } else if (tail < Factor) {
              valid -= Factor - tail;
            }
          }
          if (lane == 0) destination_counts[row] = valid;
          for (int slot = lane; slot < valid; slot += 32) {
            int const route_slot = slot / Factor;
            int const factor_slot = slot % Factor;
            int const route_block =
                source_indices[size_t(route_row) * source_capacity +
                               route_slot];
            destination_indices[size_t(row) * destination_capacity + slot] =
                route_block * Factor + factor_slot;
          }
        });
  });
  return {expanded_counts, expanded_indices};
}

}  // namespace FLASH_NAMESPACE::bsa
