/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// MegaMOE kernel launch: the few-token kernel (routed tasks are the pairs).
#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>

#include "../../sycl_launch.h"
#include "../../register_policy.h"
#include "megamoe_kernel.hpp"

namespace megamoe_small {

template <class C> struct SmallKernel {
  Args a;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    namespace syclex = sycl::ext::oneapi::experimental;
#if defined(__INTEL_LLVM_COMPILER) && __INTEL_LLVM_COMPILER >= 20260300
    return syclex::properties{syclex::sub_group_size<kSG>,
                              syclex::work_group_scratch_size(sizeof(Slm<C>))};
#else
    // The 512-GRF legacy link mode cannot hold the 1024-item work-group.
    return syclex::properties{syclex::sub_group_size<kSG>, DEEPKLOX_GRF_PROP(128),
                              syclex::work_group_scratch_size(sizeof(Slm<C>))};
#endif
  }

  void operator()(sycl::nd_item<1> it) const {
    fused_kernel(a, *deepklox::scratch_ptr<Slm<C>>(), it);
  }
};

template <class C>
void launch(sycl::queue &queue, const Args &a, int64_t workers) {
  deepklox::nd_launch(queue,
                      sycl::nd_range<1>(size_t(workers) * kThreads, kThreads),
                      SmallKernel<C>{a});
}

} // namespace megamoe_small
