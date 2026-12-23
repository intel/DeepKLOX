/***************************************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/

/*! \file
    \brief Implements moe_pre_setup and moe_prepare_kernel (moe_api.hpp), and
   mid_mask_from_mlp (moe_kernel_flavor_select_mid_mlp.hpp), the one TU that
   holds the mid-mask MLP weights. */

#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_api.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <iterator>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

#include <cute/util/compat.hpp>

#include "utils.h"  // query_sm_count and the device variant check

#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_kernel_flavor_select.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_kernel_flavor_select_mid_mlp.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_kernel_flavor_select_mid_mlp_weights.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_kernel_flavor_select_mid_tables.hpp" // kMidFormulaClasses
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_setup_inputs.hpp"

namespace deepklox::moe {

namespace mid_mlp {

// bf16, fp8 tensor, fp8 block, mxfp8, mxfp4, mxfp4 B with mxfp8 A
inline constexpr int kDtypes = 6;
inline constexpr int kLastBit =
    kMidFormulaClasses[std::size(kMidFormulaClasses) - 1].last_bit;
static_assert(kClsCount == int(std::size(kMidFormulaClasses)),
              "mid-mask MLP weights out of step with kMidFormulaClasses");

struct MidDtype {
  int index; // the feature's dtype one-hot position, -1 = not covered
  double a_bytes, b_bytes;
};

inline MidDtype mid_dtype(ScaleKind scale_kind, int a_bits, int b_bits) {
  if (scale_kind == ScaleKind::Plain && a_bits == 16 && b_bits == 16)
    return {0, 2.0, 2.0};
  if (scale_kind == ScaleKind::Tensor && a_bits == 8 && b_bits == 8)
    return {1, 1.0, 1.0};
  if (scale_kind == ScaleKind::BlockFp8 && a_bits == 8 && b_bits == 8)
    return {2, 1.0, 1.0};
  if (scale_kind == ScaleKind::Block && a_bits == 8 && b_bits == 8)
    return {3, 1.0, 1.0};
  if (scale_kind == ScaleKind::Block && a_bits == 4 && b_bits == 4)
    return {4, 0.5, 0.5};
  if (scale_kind == ScaleKind::Block && a_bits == 8 && b_bits == 4)
    return {5, 1.0, 0.5};
  return {-1, 0.0, 0.0};
}

inline int mid_bit_class(int bit) {
  for (size_t c = 0; c < std::size(kMidFormulaClasses); ++c)
    if (bit >= kMidFormulaClasses[c].first_bit &&
        bit <= kMidFormulaClasses[c].last_bit)
      return int(c);
  return int(std::size(kMidFormulaClasses));
}

// The MLP's inputs for one expert of M rows (mask bit `bit`) of Config `config`
// on a device of `cores` Xe-cores. Computed in double, stored as float.
inline std::array<float, kD> mid_features(bool small_memory, MidDtype const &dt,
                                          MidMlpConfigView const &config,
                                          int cores, int E, int N, int K, int M,
                                          int bit) {
  MidMlpTiles normal, mid;
  config.tiles(E, N, K, M, normal, mid);
  const int normal_count = normal.count, mid_count = mid.count,
            normal_rows = normal.rows, mid_rows = mid.rows,
            normal_min = normal.min_rows, mid_min = mid.min_rows,
            normal_small = normal.below_medium;
  const double m = M, n = N, ab = dt.a_bytes, bb = dt.b_bytes;
  const int normal_n = config.normal_n, mid_n = config.mid_n;
  const double n_tiles_normal = std::ceil(n / normal_n),
               n_tiles_mid = std::ceil(n / mid_n);
  const double wgs_normal = double(E) * normal_count * n_tiles_normal,
               wgs_mid = double(E) * mid_count * n_tiles_mid;
  const double waves_normal = std::ceil(wgs_normal / cores),
               waves_mid = std::ceil(wgs_mid / cores);

  std::array<float, kD> x{};
  int i = 0;
  x[i++] = small_memory ? 1.0f : 0.0f;
  for (int d = 0; d < kDtypes; ++d)
    x[i++] = d == dt.index ? 1.0f : 0.0f;
  x[i++] = float(ab);
  x[i++] = float(bb);
  x[i++] = float(std::log2(double(E)));
  x[i++] = float(std::log2(n));
  x[i++] = float(std::log2(double(K)));
  x[i++] = float(m / 256.0);
  x[i++] = float(normal_count);
  x[i++] = float(mid_count);
  x[i++] = float((normal_rows - m) / 64.0);
  x[i++] = float((mid_rows - m) / 64.0);
  x[i++] = float(m / normal_rows);
  x[i++] = float(m / mid_rows);
  x[i++] = float(normal_small);
  x[i++] = float(normal_min / 256.0);
  x[i++] = float(mid_min / 256.0);
  x[i++] = float(std::log2(n_tiles_normal));
  x[i++] = float(std::log2(n_tiles_mid));
  x[i++] = float(std::log2(wgs_normal));
  x[i++] = float(std::log2(wgs_mid));
  x[i++] = float(wgs_normal / (waves_normal * cores));
  x[i++] = float(wgs_mid / (waves_mid * cores));
  x[i++] = float(std::log2(waves_mid / waves_normal));
  x[i++] = float(std::log2((mid_count * n * bb + n_tiles_mid * m * ab) /
                           (normal_count * n * bb + n_tiles_normal * m * ab)));
  x[i++] = float(std::log2((mid_rows * n_tiles_mid * mid_n) /
                           (normal_rows * n_tiles_normal * normal_n)));
  x[i++] = float(std::log2(m * n / (m * ab + n * bb)));
  x[i++] =
      float(std::log2(double(E) * m) + std::log2(n) + std::log2(double(K)));
  x[i++] = float(double(N % normal_n) / normal_n);
  x[i++] = mid_n == 384 ? 1.0f : 0.0f;
  const int cls = mid_bit_class(bit);
  for (int c = 0; c < kClsCount; ++c)
    x[i++] = kClsIdx[c] == cls ? 1.0f : 0.0f;
  assert(i == kD);
  return x;
}

} // namespace mid_mlp

// mid_mask_from_mlp (moe_kernel_flavor_select_mid_mlp.hpp).
bool mid_mask_from_mlp(kernel::MidMask &mask, MemoryConfig memory_config, ScaleKind scale_kind,
                       int a_bits, int b_bits, MidMlpConfigView const &config,
                       int cores, int N, int K, int E) {
  const mid_mlp::MidDtype dt = mid_mlp::mid_dtype(scale_kind, a_bits, b_bits);
  if (dt.index < 0 || cores <= 0) {
    return false;
  }
  // The Config's tiles function names the Config.
  using Key = std::array<std::uintptr_t, 7>;
  static std::mutex cache_mutex;
  static std::map<Key, kernel::MidMask> cache;
  const Key key = {reinterpret_cast<std::uintptr_t>(config.tiles),
                   std::uintptr_t(memory_config),
                   std::uintptr_t(dt.index),
                   std::uintptr_t(N),
                   std::uintptr_t(K),
                   std::uintptr_t(E),
                   std::uintptr_t(cores)};
  {
    std::lock_guard<std::mutex> lock(cache_mutex);
    if (auto it = cache.find(key); it != cache.end()) {
      mask = it->second;
      return true;
    }
  }
  constexpr int kBits = mid_mlp::kLastBit + 1;
  static_assert(kBits <= mid_mlp::kMaxBatch, "one batch scores every bit");
  std::array<std::array<float, mid_mlp::kD>, kBits> x;
  for (int bit = 0; bit < kBits; ++bit) {
    const int M = kernel::kMidMaskFirstM +
                  kernel::kMidMaskRowsPerBit * (bit + 1) -
                  1; // the bit's last row
    x[bit] = mid_mlp::mid_features(memory_config == MemoryConfig::kSmall, dt, config, cores, E, N, K, M,
                                    bit);
  }
  float score[kBits];
  mid_mlp::mlp_predict_batch(x.data(), kBits, score);
  uint64_t half[2] = {0, 0};
  for (int bit = 0; bit < kBits; ++bit) {
    if (score[bit] > 0.0f) {
      half[bit / 64] |= uint64_t{1} << (bit % 64);
    }
  }
  mask = kernel::MidMask{half[0], half[1]};
  std::lock_guard<std::mutex> lock(cache_mutex);
  cache.emplace(key, mask);
  return true;
}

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
            << (options.force_mid ? ", FORCE-MID (K-gate off, widened M-range)" : "")
            << (options.force_no_mid ? ", DISABLE-MID (no mid, baseline)" : "") << ")";
  std::cerr << std::endl;
  }
  #endif
  return flavor->prepare(setup, vendor_tm, rows, kernel, prepared, error);
}

} // namespace deepklox::moe
