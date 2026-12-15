/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include <sycl/sycl.hpp>
#include <type_traits>

// Selects how kernels reach the device, mainly to A/B host launch overhead:
//   1  handler-free enqueue functions, no event is created
//   0  classic queue::submit() with a command-group handler
// Defaults to the compiler's enqueue-functions support. setup.py forwards
// DEEPKLOX_USE_ENQUEUE_FUNCTIONS=0|1 from the environment to override it.
#if !defined(DEEPKLOX_USE_ENQUEUE_FUNCTIONS)
#if defined(SYCL_EXT_ONEAPI_ENQUEUE_FUNCTIONS)
#define DEEPKLOX_USE_ENQUEUE_FUNCTIONS 1
#else
#define DEEPKLOX_USE_ENQUEUE_FUNCTIONS 0
#endif
#endif

#if DEEPKLOX_USE_ENQUEUE_FUNCTIONS
#if !defined(SYCL_EXT_ONEAPI_ENQUEUE_FUNCTIONS)
#error "DEEPKLOX_USE_ENQUEUE_FUNCTIONS=1 requires sycl_ext_oneapi_enqueue_functions"
#endif
#include <sycl/ext/oneapi/experimental/enqueue_functions.hpp>
#endif

#if !defined(SYCL_EXT_ONEAPI_WORK_GROUP_SCRATCH_MEMORY)
#error "deepklox kernels require sycl_ext_oneapi_work_group_scratch_memory"
#endif

namespace deepklox {

// Submit an ND-range kernel functor. The functor states its own properties
// (sub-group size, GRF, work-group scratch size) through
// get(sycl::ext::oneapi::experimental::properties_tag). It is passed
// unwrapped and keeps its pointers as direct members, so the compiler passes
// each pointer as a separate global-memory kernel argument, exactly as for
// lambda captures. KernelName may be omitted, as for an unnamed lambda.
template <class KernelName = void, int Dimensions, class Kernel>
void nd_launch(sycl::queue& q, const sycl::nd_range<Dimensions>& range,
               const Kernel& kernel) {
#if DEEPKLOX_USE_ENQUEUE_FUNCTIONS
    if constexpr (std::is_void_v<KernelName>)
        sycl::ext::oneapi::experimental::nd_launch(q, range, kernel);
    else
        sycl::ext::oneapi::experimental::nd_launch<KernelName>(q, range, kernel);
#else
    // queue::parallel_for() may bypass the handler itself; submit explicitly
    // so this path measures the classic command-group submission.
    q.submit([&](sycl::handler& h) {
        if constexpr (std::is_void_v<KernelName>)
            h.parallel_for(range, kernel);
        else
            h.parallel_for<KernelName>(range, kernel);
    });
#endif
}

// Same, over an nd_range built from separate global and local ranges. global
// is the total number of work items, not the number of work groups, and must
// be a multiple of local in every dimension.
template <class KernelName = void, int Dimensions, class Kernel>
void nd_launch(sycl::queue& q, const sycl::range<Dimensions>& global,
               const sycl::range<Dimensions>& local, const Kernel& kernel) {
    nd_launch<KernelName>(q, sycl::nd_range<Dimensions>(global, local), kernel);
}

// 1D launch over n work items: the global size is rounded up to a multiple of
// local, so the kernel must still return early when get_global_id(0) >= n.
// Nothing is submitted when n == 0.
template <class KernelName = void, class Kernel>
void nd_launch_1d(sycl::queue& q, size_t n, const Kernel& kernel,
                  size_t local = 256) {
    if (n == 0) return;
    nd_launch<KernelName>(q, sycl::range<1>((n + local - 1) / local * local),
                          sycl::range<1>(local), kernel);
}

// This work-group's scratch memory, sized by the kernel's
// work_group_scratch_size property.
template <class T>
inline T* scratch_ptr() {
    return static_cast<T*>(
        sycl::ext::oneapi::experimental::get_work_group_scratch_memory());
}

}  // namespace deepklox
