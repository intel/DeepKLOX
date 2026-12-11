/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

// Use legacy GRF mode before DPC++ 2026.3. Keep this version check
// in sync with setup.py's device-link policy.
#if defined(__INTEL_LLVM_COMPILER) && __INTEL_LLVM_COMPILER >= 20260300
#include <sycl/ext/intel/experimental/maximum_registers_properties.hpp>
#define DEEPKLOX_GRF_PROP(N) sycl::ext::intel::experimental::maximum_registers<N>
#else
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define DEEPKLOX_GRF_PROP(N) sycl::ext::intel::experimental::grf_size<N>
#endif
