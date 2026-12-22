/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 * this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/

#pragma once

/*! \file
 *  \brief Device queries the GDN kernels size their launches by. */

#include <cstdint>
#include <optional>

#include <sycl/sycl.hpp>

namespace deepklox::gdn::detail {

/* The XeCore count of `device`, by the formula of
 * KernelHardwareInfo::query_device_multiprocessor_count. That helper takes a
 * compat device index, which need not be the queue's device -- a framework's
 * device order can differ -- and would size a launch for another part. The
 * two queries cost host time on every call, so the last device's count is
 * kept. */
inline int xe_core_count_of(const sycl::device& device) {
  /* optional: a default-constructed sycl::device runs the default selector. */
  static thread_local std::optional<sycl::device> cached_device;
  static thread_local int cached_count = 0;
  if (!cached_device || *cached_device != device) {
    cached_count = static_cast<int>(
        device.get_info<sycl::ext::intel::info::device::gpu_slices>() *
        device.get_info<sycl::ext::intel::info::device::gpu_subslices_per_slice>());
    cached_device = device;
  }
  return cached_count;
}

/* The last-level (L2) cache size of `device` in bytes
 * (sycl::info::device::global_mem_cache_size), cached for the last device. */
inline int64_t l2_bytes_of(const sycl::device &device) {
  static thread_local std::optional<sycl::device> cached_device;
  static thread_local int64_t cached_bytes = 0;
  if (!cached_device || *cached_device != device) {
    cached_bytes = static_cast<int64_t>(
        device.get_info<sycl::info::device::global_mem_cache_size>());
    cached_device = device;
  }
  return cached_bytes;
}

}  // namespace deepklox::gdn::detail
