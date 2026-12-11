/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include <algorithm>
#include <cstdint>

#include <ATen/ATen.h>
#include <c10/util/Exception.h>
#include <sycl/sycl.hpp>

#include "../namespace_config.h"
#include "../sycl_launch.h"

namespace FLASH_NAMESPACE::bsa {

template <class KernelName>
void validate_sparse_metadata(sycl::queue& queue,
                              at::Tensor const& indices,
                              at::Tensor const& counts,
                              int capacity,
                              int kv_blocks,
                              char const* operation) {
  int64_t const rows = counts.numel();
  TORCH_CHECK(rows > 0 && capacity > 0 && kv_blocks > 0 &&
                  capacity <= kv_blocks,
              operation, ": invalid sparse metadata dimensions");
  TORCH_CHECK(queue.has_property<sycl::property::queue::in_order>(),
              operation, ": metadata validation requires an in-order queue");

  constexpr int64_t kBitmapBudgetBytes = int64_t(64) * 1024 * 1024;
  int64_t const words_per_row = (int64_t(kv_blocks) + 31) / 32;
  int64_t const chunk_rows = std::min(
      rows, std::max<int64_t>(
                1, kBitmapBudgetBytes / (words_per_row * sizeof(uint32_t))));

  auto status = at::zeros({1}, counts.options());
  auto bitmap = at::empty(
      {chunk_rows * words_per_row}, counts.options());
  int const* indices_ptr = indices.data_ptr<int>();
  int const* counts_ptr = counts.data_ptr<int>();
  int* status_ptr = status.data_ptr<int>();
  auto* bitmap_ptr =
      reinterpret_cast<uint32_t*>(bitmap.data_ptr<int>());

  for (int64_t first_row = 0; first_row < rows;
       first_row += chunk_rows) {
    int64_t const current_rows = std::min(chunk_rows, rows - first_row);
    queue.memset(
        bitmap_ptr, 0,
        size_t(current_rows * words_per_row) * sizeof(int));
    size_t const items = size_t(current_rows) * size_t(capacity);
    struct Kernel {
      int capacity;
      int kv_blocks;
      int64_t first_row;
      int64_t words_per_row;
      int const* indices_ptr;
      int const* counts_ptr;
      int* status_ptr;
      uint32_t* bitmap_ptr;
      size_t items;
      void operator()(sycl::nd_item<1> item) const {
          if (item.get_global_id(0) >= items) return;
          sycl::id<1> const id = item.get_global_id();
          size_t const linear = id[0];
          int64_t const row = int64_t(linear / size_t(capacity));
          int const slot = int(linear % size_t(capacity));
          int const count = counts_ptr[first_row + row];
          auto invalid = [&] {
            sycl::atomic_ref<
                int, sycl::memory_order::relaxed,
                sycl::memory_scope::device,
                sycl::access::address_space::global_space> flag(*status_ptr);
            flag.fetch_or(1);
          };
          if (count <= 0 || count > capacity) {
            if (slot == 0) invalid();
            return;
          }
          if (slot >= count) return;

          int const index =
              indices_ptr[(first_row + row) * int64_t(capacity) + slot];
          if (index < 0 || index >= kv_blocks) {
            invalid();
            return;
          }
          uint32_t* word = bitmap_ptr + row * words_per_row + index / 32;
          sycl::atomic_ref<
              uint32_t, sycl::memory_order::relaxed,
              sycl::memory_scope::device,
              sycl::access::address_space::global_space> bits(*word);
          uint32_t const mask = uint32_t(1) << (index % 32);
          if (bits.fetch_or(mask) & mask) invalid();
      }
    };
    deepklox::nd_launch_1d<KernelName>(
        queue, items,
        Kernel{capacity, kv_blocks, first_row, words_per_row, indices_ptr,
               counts_ptr, status_ptr, bitmap_ptr, items});
  }

  int const invalid = status.to(at::kCPU).item<int>();
  TORCH_CHECK(
      invalid == 0, operation,
      ": invalid sparse metadata: active IDs must be unique and in range");
}

}  // namespace FLASH_NAMESPACE::bsa
