/***************************************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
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
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/

/*! \file
    \brief The MoE grouped-GEMM's public API: no kernel header included, so a caller that
           only calls these three functions parses no device codegen. Per launch, in order:
           moe_pre_setup (once per queue), moe_prepare_kernel (picks the flavor/kernel and
           builds its arguments), moe_launch_kernel (submits it). grouped_gemm_xe3_interface.hpp
           is the torch caller.

    Tile-counter contract (kernel.schedule.tile_counter, work-stealing dynamic-M kernel only):
      - Must point to 2 int32 on the queue's device, zeroed before first use.
      - The last workgroup of each launch zeroes it again.
      - At most one work-stealing launch may be in flight per counter.
      - After an aborted or failed launch, the caller must zero it again (a 2-int32 memset).

    vendor_tm contract: a host-side VendorTensorMapping<ElementA, float, ElementD>
    (moe_setup_inputs.hpp), type-erased, with every device buffer already allocated and
    filled. moe_prepare_kernel allocates no device memory itself.
*/

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>

#include <sycl/sycl.hpp>

#include <cute/int_tuple.hpp>  // cute::ceil_div

namespace deepklox::moe {

// What the host selection reads from the per-expert row counts, in one scan (moe_row_stats).
// Null counts: uniform M 0, kPlanUnknownRows for the rest (keeps the plan and handout off).
constexpr int kPlanUnknownRows = std::numeric_limits<int>::max();
// A dynamic-M launch with no expert above this many rows is a decode launch (is_decode_launch).
constexpr int kDecodePlanMaxRows = 128;

struct MoeRowStats {
  static constexpr int kTileRows = 256;
  bool is_dynamic_m = false;
  int32_t uniform_m = 0;
  int max_rows = kPlanUnknownRows;
  int total_rows = kPlanUnknownRows;
  int row_tiles = kPlanUnknownRows;
};

// True iff some expert's row count differs from the first expert's (a dynamic-M launch);
// false for zero experts.
inline bool is_dynamic_m(const int *rows_per_expert, int num_experts) {
  for (int e = 1; e < num_experts; ++e)
    if (rows_per_expert[e] != rows_per_expert[0]) {
      return true;
    }
  return false;
}

inline MoeRowStats moe_row_stats(const int *rows_per_expert, int num_experts) {
  MoeRowStats st;
  if (!rows_per_expert) {
    return st;
  }
  st.uniform_m = num_experts > 0 ? rows_per_expert[0] : 0;
  st.is_dynamic_m = is_dynamic_m(rows_per_expert, num_experts);
  st.max_rows = st.total_rows = st.row_tiles = 0;
  for (int e = 0; e < num_experts; ++e) {
    const int m = rows_per_expert[e];
    st.max_rows = std::max(st.max_rows, m);
    st.total_rows += m;
    st.row_tiles += cute::ceil_div(m, MoeRowStats::kTileRows);
  }
  return st;
}

// Memory configuration the MoE host tuning is keyed by: CRI cards come in a small and a large
// memory configuration; tile and mid-window choices tuned on one do not carry over to the other.
enum class MemoryConfig { kLarge, kSmall };

// Device class the MoE host tuning is keyed by where two devices of one MemoryConfig need
// different choices, from the device variant check in csrc/utils.h: kVariant1 has its own tuning, kDefault is every
// other device.
enum class DeviceClass { kDefault, kVariant1 };

// The device a kernel is selected for and launched on: one workgroup per Xe core, and the
// memory configuration and device class that key the host tuning (moe_pre_setup's
// query_memory_config probe and the csrc/utils.h device variant check; moe_prepare_kernel's
// resolve_memory_config override layer).
struct MoeDevice {
  int sm_count = 0;
  MemoryConfig memory_config = MemoryConfig::kLarge;
  int64_t local_mem_bytes = 0;  // sycl::info::device::local_mem_size, queried once in moe_pre_setup
  // sycl::info::device::global_mem_cache_size (the LLC), queried once in moe_pre_setup. Drives
  // moe_kernel_flavor_select.hpp's greedy_decode_per_core: the plan-free decode launch's persistent grid
  // takes a second workgroup a core while the launch's active weight bytes still fit the cache.
  int64_t llc_bytes = 0;
  DeviceClass device_class = DeviceClass::kDefault;
};

// What can be set up once per queue: MoeDevice plus that queue's work-stealing tile counter
// (2 int32 on the device, zeroed) -- see moe_pre_setup.
struct MoeSetup {
  MoeDevice device;
  int32_t *tile_counter = nullptr;
};

// Queries queue's device; `tile_counter` must point to 2 int32 already allocated and zeroed
// on queue's device, and must outlive every launch that might read it (the caller owns the
// allocation, e.g. a torch tensor kept alive alongside this MoeSetup).
// One call per queue, before any launch on it.
MoeSetup moe_pre_setup(sycl::queue &queue, int32_t *tile_counter);

// The probing options moe_prepare_kernel takes:
//   force_mid    : force mid tiling for every mid-sized expert, ignoring the K-gate.
//   force_no_mid : force mid OFF for every expert (the clean no-mid baseline); wins over
//                  force_mid if both are set.
//   memory_config: kMemoryConfigSmall / kMemoryConfigLarge picks that memory configuration's
//                  host tuning; kMemoryConfigDetect detects it from the device.
inline constexpr int kMemoryConfigDetect = 0;  // deepklox.moe_probe.MemoryConfig.AUTO
inline constexpr int kMemoryConfigSmall = 1;   // deepklox.moe_probe.MemoryConfig.SMALL
inline constexpr int kMemoryConfigLarge = 2;   // deepklox.moe_probe.MemoryConfig.LARGE
struct MoeOptions {
  bool force_mid = false;
  bool force_no_mid = false;
  int memory_config = kMemoryConfigDetect;
};

// Must hold any Config's PreparedKernel<Config> (moe_launch.hpp); prepare_kernel
// static_asserts the fit.
inline constexpr size_t kMoePreparedKernelBytes = 512;

// The kernel moe_prepare_kernel picked and its arguments, ready to launch: an opaque,
// trivially copyable blob, so the runner can hold and pass one without naming its Config.
struct MoePreparedKernel {
  using LaunchFn = void (*)(sycl::queue &, MoePreparedKernel const &);
  LaunchFn launch = nullptr;
  alignas(64) std::byte storage[kMoePreparedKernelBytes];
};

// Picks the flavor and kernel for this problem and builds its arguments into *prepared,
// with no device access of its own. Returns false with *error set on failure.
bool moe_prepare_kernel(MoeSetup const &setup, const void *vendor_tm, const char *dtype,
                        MoeOptions const &options, MoePreparedKernel *prepared, std::string *error);

// Same, for a caller that already has rows (a MoeRowStats it built itself) instead of a host
// row-count array to scan.
bool moe_prepare_kernel(MoeSetup const &setup, const void *vendor_tm, const char *dtype,
                        MoeRowStats const &rows, MoeOptions const &options,
                        MoePreparedKernel *prepared, std::string *error);

// Submits prepared's kernel to queue: exactly ONE kernel, not waited for.
inline void moe_launch_kernel(sycl::queue &queue, MoePreparedKernel const &prepared) {
  prepared.launch(queue, prepared);
}

} // namespace deepklox::moe
