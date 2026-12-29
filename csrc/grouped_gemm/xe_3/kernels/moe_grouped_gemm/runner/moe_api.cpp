/***************************************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/

/*! \file
    \brief Implements moe_pre_setup and moe_prepare_kernel (moe_api.hpp). */

#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_api.hpp"

#include <cstdint>
#include <iostream>
#include <string>

#include <cute/util/compat.hpp>

#include "utils.h"  // query_sm_count and the device variant check

#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_kernel_flavor_select.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_setup_inputs.hpp"

namespace deepklox::moe {

MoeSetup moe_pre_setup(sycl::queue &queue, int32_t *tile_counter) {
  MoeSetup setup;
  setup.device.sm_count = query_sm_count(queue);
  setup.device.memory_config = query_memory_config(queue.get_device());
  setup.device.device_class = ::is_cri_sku1(queue) ? DeviceClass::kVariant1 : DeviceClass::kDefault;
  setup.device.local_mem_bytes =
      static_cast<int64_t>(queue.get_device().get_info<sycl::info::device::local_mem_size>());
  setup.device.llc_bytes =
      static_cast<int64_t>(queue.get_device().get_info<sycl::info::device::global_mem_cache_size>());
  // tile_counter is caller-owned (e.g. a torch tensor the caller keeps alive alongside this
  // MoeSetup) and already zeroed; nothing to allocate or memset here.
  setup.tile_counter = tile_counter;
  return setup;
}

bool moe_prepare_kernel(MoeSetup const &setup, const void *vendor_tm, const char *dtype,
                        MoeOptions const &options, MoePreparedKernel *prepared, std::string *error) {
  // Leading fields are at identical offsets in every instantiation.
  auto const &dims = *static_cast<VendorTensorMapping<char, char, char> const *>(vendor_tm);
  const MoeRowStats rows = moe_row_stats(dims.experts_token_count, dims.num_experts);
  return moe_prepare_kernel(setup, vendor_tm, dtype, rows, options, prepared, error);
}

bool moe_prepare_kernel(MoeSetup const &setup, const void *vendor_tm, const char *dtype,
                        MoeRowStats const &rows, MoeOptions const &options,
                        MoePreparedKernel *prepared, std::string *error) {
  // Process-global probing overrides, read by the kernel selection.
  g_force_mid_expert = options.force_mid;
  g_disable_mid_expert = options.force_no_mid;
  g_memory_config_override = options.memory_config;
  // Leading fields are at identical offsets in every instantiation.
  auto const &dims = *static_cast<VendorTensorMapping<char, char, char> const *>(vendor_tm);
  const int N = dims.N, K = dims.K, num_experts = dims.num_experts;

  // Log MOE_DEBUG_PRINT selection lines once per distinct key, not once per timing iteration.
  #ifdef MOE_DEBUG_PRINT
  {
    static std::string last_key;
    std::string key = std::string(dtype) + "|" + std::to_string(N) + "|" +
                      std::to_string(K) + "|" + std::to_string(num_experts) + "|" +
                      std::to_string(rows.uniform_m) + "|" + std::to_string(int(rows.is_dynamic_m)) + "|" +
                      std::to_string(int(options.force_mid)) + std::to_string(int(options.force_no_mid)) +
                      "|" + std::to_string(options.memory_config);
    g_moe_quiet = (key == last_key);
    last_key = key;
  }
  #endif

  const MemoryConfig memory_config = resolve_memory_config(setup.device.memory_config);
  const DeviceClass device_class = setup.device.device_class;
  // This call's memory configuration may differ from setup.device's pre-setup detection: the
  // memory_config probe override (g_memory_config_override) is resolved fresh above.
  MoeDevice device = setup.device;
  device.memory_config = memory_config;
  if (const DecodePrepareFn decode = find_decode(dtype);
      decode && !options.force_mid && !options.force_no_mid && decode(setup, vendor_tm, rows, device, prepared)) {
    return true;
  }
  GreedyKernel kernel;
  const Flavor *flavor = select_flavor(dtype, num_experts, N, K, rows, device, dims.bias.data != nullptr, &kernel, error);
  if (!flavor) {
    return false;
  }
  #ifdef MOE_DEBUG_PRINT
  if (!g_moe_quiet) {
  // Greedy picks its M-tile per expert on-device; the host only fixes the flavor and kernel.
  std::cerr << "[MoE tile-select] dtype='" << dtype << "' N=" << N << " K=" << K
            << " experts=" << num_experts << " -> ";
  std::cerr << "GREEDY '" << flavor->geom.name << "' ("
            << (memory_config == MemoryConfig::kSmall ? "small" : "large")
            << " memory tuning; device variant " << (device_class == DeviceClass::kVariant1 ? "1" : "default")
            << "; per-expert kind chosen in "
            << "kernel; mid_n=" << flavor->geom.mid_n
            << (flavor->geom.is_bigk ? ", BigK" : "")
            << (options.force_mid ? ", FORCE-MID (Mid where the K rule gives none)" : "")
            << (options.force_no_mid ? ", DISABLE-MID (no mid, baseline)" : "") << ")";
  std::cerr << std::endl;
  }
  #endif
  return flavor->prepare(setup, vendor_tm, rows, kernel, prepared, error);
}

} // namespace deepklox::moe
