/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// Porting adapter for the XE3 MHA kernels: collects the framework-specific
// definitions they depend on. When porting to another framework, adapt or add
// definitions here rather than in the kernel sources.
#pragma once

#include "../../../register_policy.h"
// query_sm_count(queue): Xe core count of the device a queue targets.
#include "../../../utils.h"

// Namespace the MHA kernels are compiled into; keeps symbols distinct from other copies.
#define MHA_NAMESPACE deepklox::mha

// Keep fixed GRF size and maximum-register launch properties distinct where supported.
#define MHA_GRF_SIZE(N) sycl::ext::intel::experimental::grf_size<N>
#if defined(__INTEL_LLVM_COMPILER) && __INTEL_LLVM_COMPILER >= 20260300
#define MHA_MAX_REGISTERS(N) sycl::ext::intel::experimental::maximum_registers<N>
#else
#define MHA_MAX_REGISTERS(N) MHA_GRF_SIZE(N)
#endif

// Optimizer hint that `cond` holds; a no-op on host compilers without __builtin_assume (e.g. g++).
#if defined(__has_builtin)
#  if __has_builtin(__builtin_assume)
#    define MHA_ASSUME(cond) __builtin_assume(cond)
#  endif
#endif
#ifndef MHA_ASSUME
#  define MHA_ASSUME(cond) ((void)0)
#endif

namespace MHA_NAMESPACE {

inline c10::DeviceIndex queue_device_index(sycl::queue const& queue) {
  sycl::device const device = queue.get_device();
  for (c10::DeviceIndex index = 0; index < c10::xpu::device_count(); ++index) {
    if (c10::xpu::get_raw_device(index) == device) {
      return index;
    }
  }
  return -1;
}

// Uninitialized device memory for `count` elements of T on the device `queue` targets, taken
// from the framework allocator (PyTorch: at::empty on the XPU caching allocator). Released on
// the next reset() or on destruction without waiting: the caching allocator only hands the block
// to work enqueued later on the same stream, so `queue` must be the current stream's queue.
template <class T>
class DeviceBuffer {
public:
  void reset(sycl::queue const& queue, size_t count) {
    auto const index = queue_device_index(queue);
    TORCH_CHECK(index >= 0, "MHA: the queue's device is not a PyTorch XPU device");
    storage_ = at::empty({static_cast<int64_t>(count * sizeof(T))},
                         at::TensorOptions().dtype(at::kByte).device(at::kXPU, index));
  }

  // Copies `count` host elements to the start of the buffer; returns once `src` may be reused.
  void copy_from_host(T const* src, size_t count) {
    if (count != 0) {
      at::Tensor const host = at::from_blob(const_cast<T*>(src),
                                            {static_cast<int64_t>(count * sizeof(T))},
                                            at::TensorOptions().dtype(at::kByte));
      storage_.narrow(0, 0, host.numel()).copy_(host);
    }
  }

  T* get() const {
    return storage_.defined() && storage_.numel() != 0 ? static_cast<T*>(storage_.data_ptr())
                                                       : nullptr;
  }

  // Zero-fills the buffer on the device, ordered like copy_from_host; no host data involved.
  void zero() {
    if (storage_.defined()) {
      storage_.zero_();
    }
  }

  size_t size() const { return storage_.defined() ? storage_.numel() / sizeof(T) : 0; }

private:
  at::Tensor storage_;
};

// Called after an entry point enqueued its kernels on `queue`, before their DeviceBuffers are
// released: no wait, the caching allocator reuses the memory only for later work on the stream,
// and a call may be captured in an XPU graph.
inline void sync_after_launch(sycl::queue&) {}

} // namespace MHA_NAMESPACE
