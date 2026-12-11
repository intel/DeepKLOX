/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// Few-token MegaMOE instance launch and resource check.
#pragma once

#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../megamoe_launch.hpp"
#include "megamoe_launch.hpp"
#include "megamoe_small.h"

namespace megamoe_small {

// The two kernels share the argument and workspace layouts.
static_assert(sizeof(Args) == sizeof(megamoe::Args));

template <class I> size_t max_work_group(sycl::queue &queue) {
  const sycl::device dev = queue.get_device();
  const auto id = sycl::get_kernel_id<SmallKernel<I>>();
  return sycl::get_kernel_bundle<sycl::bundle_state::executable>(
             queue.get_context(), {dev}, {id})
      .get_kernel(id)
      .template get_info<sycl::info::kernel_device_specific::work_group_size>(
          dev);
}

// Persistent work-groups that can run at the same time.
template <class I> int64_t persistent_workgroups(sycl::queue &queue) {
  static std::mutex mutex;
  static std::vector<std::pair<sycl::device, int64_t>> cache;
  const sycl::device dev = queue.get_device();
  std::lock_guard<std::mutex> lock(mutex);
  for (const auto &[d, n] : cache)
    if (d == dev)
      return n;
  cache.emplace_back(dev, megamoe::xe_cores(dev) *
                              (int64_t(max_work_group<I>(queue)) / kThreads));
  return cache.back().second;
}

template <class I>
void launch_instance(sycl::queue &queue, const megamoe::Args &args,
                     int64_t workers) {
  // The work-groups wait on each other, so all of them must run at the same
  // time; otherwise the kernel hangs.
  const int64_t persistent = persistent_workgroups<I>(queue);
  if (workers > persistent)
    throw std::runtime_error(
        "MegaMOE: " + std::to_string(workers) +
        " persistent work-groups cannot all run at the same time (limit " +
        std::to_string(persistent) + "); not launched");
  launch<I>(queue, sycl::bit_cast<Args>(args), workers);
}

template <class I>
void check_instance(sycl::queue &queue, std::vector<megamoe::KernelCheck> &out,
                    const char *name) {
  const sycl::device dev = queue.get_device();
  const auto id = sycl::get_kernel_id<SmallKernel<I>>();
  auto k = sycl::get_kernel_bundle<sycl::bundle_state::executable>(
               queue.get_context(), {dev}, {id})
               .get_kernel(id);
  const int64_t spill = int64_t(
      k.template get_info<
          sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(
          dev));
  out.push_back({name, spill, int64_t(max_work_group<I>(queue)), kThreads, 0});
}

} // namespace megamoe_small
