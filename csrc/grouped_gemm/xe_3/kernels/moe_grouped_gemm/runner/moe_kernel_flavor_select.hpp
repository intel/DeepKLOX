/***************************************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/

/*! \file
    \brief Host selection of the MoE kernel flavor (select_flavor) and, within it, the
           compile-time kernel variant and launch-time policy (select_kernel). */

#ifndef CUTLASS_MOE_KERNEL_FLAVOR_SELECT_HPP
#define CUTLASS_MOE_KERNEL_FLAVOR_SELECT_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <cute/tensor.hpp>
#include <cute/atom/mma_atom.hpp>
#include <cute/util/compat.hpp>
#include <sycl/sycl.hpp>
#include "cutlass/kernel_hardware_info.h"  // query_device_memory_channel_count

#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_api.hpp"                  // MemoryConfig, MoeDevice, MoeSetup, MoePreparedKernel
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_setup_inputs.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_kernel_instantiate.hpp"   // the Configs and their kernel types
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_kernel_flavor_select_mid_tables.hpp"  // mid formula + swept table
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_kernel_flavor_select_mid_mlp.hpp"     // mid_mask_from_mlp, mid_tile_n
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_mid_variant1_fit.hpp"  // device variant 1's own mid fit

#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/collective/greedy_tile_rules.hpp"

namespace deepklox::moe {

///////////////////////////////////////////////////////////////////////////////////////////////////
// Mid-expert probing flags: --override_mid_expert_always forces mid ON everywhere
// (effective_mid_mask); --disable_mid_expert forces it OFF and wins if both are set.
inline thread_local bool g_force_mid_expert = false;
inline thread_local bool g_disable_mid_expert = false;
inline bool g_moe_quiet = false;  // suppress MOE_DEBUG_PRINT to once per launch, not per iter
// Per-thread memory configuration override (MoeOptions::memory_config: kMemoryConfigSmall /
// kMemoryConfigLarge, kMemoryConfigDetect = detect). MOE_MEMORY_CONFIG=small|large does the same
// from the environment; this flag wins. thread_local: moe_prepare_kernel sets it on the
// calling thread right before selection reads it, so concurrent callers on different
// threads (e.g. different torch XPU streams) do not race.
inline thread_local int g_memory_config_override = kMemoryConfigDetect;
///////////////////////////////////////////////////////////////////////////////////////////////////

// MoeRowStats and moe_row_stats (what the selection reads from the row counts): moe_api.hpp.

///////////////////////////////////////////////////////////////////////////////////////////////////
// 1. KERNEL FLAVOR: which compiled Config runs the launch. Every shape runs the greedy kernel;
//    pick_flavor() only picks between its compiled flavors, with no efficiency ranking.
///////////////////////////////////////////////////////////////////////////////////////////////////
// One compiled flavor's geometry. `name` is for diagnostics only. blk_m/sml_m are the
// LARGE/SMALL bucket M the on-device split peels normal experts between; blk_n is BLK_N.
struct FlavorGeom {
  int blk_m;
  int blk_n;
  int blk_k;
  const char *name;
  bool is_bigk = false;  // mxfp4 wider-K tiny-expert greedy variant (large-K)
  int sml_m = 0;         // greedy SMALL bucket M (diagnostics only)
  int mid_n = 256;       // mid-expert BLK_N (host picks a wider variant for some N)
  // True when this kernel runs a uniform-M expert of M rows as a NORMAL expert (not Tiny, not Mid) at (N,K):
  // the kernel's own classify_expert over its effective mid mask. nullptr = always Normal.
  bool (*runs_normal_expert)(int M, int N, int K, int E, MoeDevice const &device) = nullptr;
  bool is_small_k = false;  // small-K flavor (SmallKConfig): picked by want_small_k
};

// Small-K flavor (SmallKConfig, moe_kernel_instantiate.hpp): runs for K below kSmallKMaxK when its
// experts run as Normal (`runs_normal`: the flavor's own kind for the uniform M) or under dynamic M.
// Uniform Tiny experts stay on the family.
inline constexpr int kSmallKMaxK = 1024;
inline bool want_small_k(int K, bool dynamic_m, bool runs_normal) {
  return K < kSmallKMaxK && (dynamic_m || runs_normal);
}

// The memory configuration of a CRI device: from the driver's memory channel count when it
// reports one, else the device memory size against the midpoint of the two classes' nominal
// sizes (the driver reports a little under nominal, so rounding the size down misclassifies).
// `device_id` is only for cutlass::KernelHardwareInfo::query_device_memory_channel_count,
// whose signature takes an int (third-party, not ours to change); every other fact comes
// straight off `device`, not a fresh global lookup. A negative `device_id` (compat does not
// list `device`) skips the channel count and goes straight to the memory size.
inline MemoryConfig query_device_memory_config(const sycl::device &device, int device_id) {
  const int channel_count =
      device_id >= 0 ? cutlass::KernelHardwareInfo::query_device_memory_channel_count(device_id) : 0;
  if (channel_count > 0 && channel_count % 4 == 0) {
    return channel_count / 4 == 16 ? MemoryConfig::kSmall : MemoryConfig::kLarge;
  }
  const double memory_gib = double(device.get_info<sycl::info::device::global_mem_size>()) /
                            double(int64_t(1) << 30);
  constexpr double kSmallToLargeMidpointGib = (128.0 + 160.0) / 2.0;
  return memory_gib < kSmallToLargeMidpointGib ? MemoryConfig::kSmall : MemoryConfig::kLarge;
}

// Detects `device`'s MemoryConfig. No override applied: moe_pre_setup is
// the only caller, once per queue; see resolve_memory_config for the per-launch override layer
// that moe_prepare_kernel applies on top of the detected value it caches in MoeSetup.
inline MemoryConfig query_memory_config(const sycl::device &device) {
  // Feeds the third-party call above only. compat::get_device_id throws for a device its list
  // does not hold (the list can be filtered, compat::filter_device); that device still gets
  // its own memory-size answer instead of failing the moe_gemm call.
  int device_id = -1;
  try {
    device_id = static_cast<int>(compat::get_device_id(device));
  } catch (const std::runtime_error &) {
  }
  return query_device_memory_config(device, device_id);
}

// Whether a launch takes device variant 1's own host tuning (its mid fit and store rules): kVariant1 in
// the large memory configuration.
inline constexpr bool variant1_tuning(MemoryConfig memory_config, DeviceClass device_class) {
  return device_class == DeviceClass::kVariant1 && memory_config == MemoryConfig::kLarge;
}

// MOE_MEMORY_CONFIG=small|large as a MoeOptions::memory_config value; unset or any other value
// is kMemoryConfigDetect.
inline int memory_config_from_env() {
  const char *v = std::getenv("MOE_MEMORY_CONFIG");
  if (v && std::strcmp(v, "small") == 0) return kMemoryConfigSmall;
  if (v && std::strcmp(v, "large") == 0) return kMemoryConfigLarge;
  return kMemoryConfigDetect;
}

// g_memory_config_override or MOE_MEMORY_CONFIG wins over `detected` if set, else `detected` (the
// device's MemoryConfig from moe_pre_setup, MoeSetup::device::memory_config). Checked fresh on
// every call since the override can change from one moe_prepare_kernel call to the next.
inline MemoryConfig resolve_memory_config(MemoryConfig detected) {
  static const int env_config = memory_config_from_env();
  const int config = g_memory_config_override != kMemoryConfigDetect ? g_memory_config_override : env_config;
  if (config == kMemoryConfigSmall) return MemoryConfig::kSmall;
  if (config == kMemoryConfigLarge) return MemoryConfig::kLarge;
  return detected;
}

// NARROW-N flavors: separate compiled kernels whose every bucket is one BLK_N below the family's
// 512, with no Mid kind. A narrow width runs only when it pads strictly less than 512; between
// narrow widths a tie goes to the narrower one. Enabled only for N < kNarrowNMax and N == kNarrowNWide.
inline constexpr int kFamilyBlkN = 512;   // the default family's BLK_N
inline constexpr int kNarrowNMax = 1024;
inline constexpr int kNarrowNWide = 1280;

inline constexpr bool in_narrow_n_window(int N) {
  return (N > 0 && N < kNarrowNMax) || N == kNarrowNWide;
}

inline constexpr int pick_narrow_n(int N, const int *widths, int count) {
  if (!in_narrow_n_window(N)) {
    return 0;
  }
  auto padded = [N](int w) { return cute::round_up(N, w); };
  int best = 0, best_padded = padded(kFamilyBlkN);
  for (int i = 0; i < count; ++i) {
    const int w = widths[i], p = padded(w);
    if (p < best_padded || (best != 0 && p == best_padded && w < best)) {
      best = w;
      best_padded = p;
    }
  }
  return best;
}

namespace detail {
inline constexpr int kW3[] = {256, 320, 384};   // bf16, mxfp8, mxfp4
inline constexpr int kW2[] = {256, 384};        // fp8 tensor
inline constexpr int kW1[] = {256};             // fp8 block
static_assert(pick_narrow_n(256, kW3, 3) == 256);
static_assert(pick_narrow_n(320, kW3, 3) == 320);
static_assert(pick_narrow_n(320, kW2, 2) == 384);
static_assert(pick_narrow_n(320, kW1, 1) == 0);
static_assert(pick_narrow_n(352, kW3, 3) == 384);
static_assert(pick_narrow_n(384, kW3, 3) == 384);
static_assert(pick_narrow_n(448, kW3, 3) == 0);
static_assert(pick_narrow_n(512, kW3, 3) == 0);
static_assert(pick_narrow_n(640, kW3, 3) == 320);
static_assert(pick_narrow_n(640, kW2, 2) == 256);
static_assert(pick_narrow_n(640, kW1, 1) == 256);
static_assert(pick_narrow_n(704, kW3, 3) == 256);
static_assert(pick_narrow_n(768, kW3, 3) == 256);
static_assert(pick_narrow_n(960, kW3, 3) == 320);
static_assert(pick_narrow_n(960, kW2, 2) == 0);
static_assert(pick_narrow_n(1024, kW3, 3) == 0);
static_assert(pick_narrow_n(1152, kW3, 3) == 0);
static_assert(pick_narrow_n(1280, kW3, 3) == 256);
static_assert(pick_narrow_n(1280, kW1, 1) == 256);
static_assert(pick_narrow_n(1536, kW3, 3) == 0);
}  // namespace detail

// Index of the first flavor whose geometry satisfies `match`, or -1. `kernels` is
// the registry's flavor list (read by reference, no copy) and `geom_of` projects a
// flavor to its FlavorGeom. The scan is a handful of flavors, once per launch.
template <class Entry, class GeomOf, class Match>
inline int find_flavor(std::vector<Entry> const &kernels, GeomOf geom_of, Match match) {
  for (size_t i = 0; i < kernels.size(); ++i)
    if (match(geom_of(kernels[i]))) {
      return int(i);
    }
  return -1;
}

// mxfp4 tiny-expert tile: BigK (N512 K256) or the base N256 K128, from the grid alone (no M).
// Counted in N256 tiles (E * ceil(N/256)), BigK wins only while the grid's work is small,
// tiles * K <= 2^18 (it halves the K-loop trips) and the tile count is enough to fill the card.
// The small memory configuration additionally requires a short K loop (K <= kBigKNoPrefetchMaxK).
inline constexpr int64_t kBigKMinTiles = 48;
inline constexpr int64_t kBigKMaxTilesTimesK = int64_t(1) << 18;
inline constexpr int64_t kBigKMinTilesSmallMemory = 64;
inline constexpr int kBigKMaxKSmallMemory = 768;
inline bool want_mxfp4_bigk(int E, int N, int K, MemoryConfig memory_config = MemoryConfig::kLarge) {
  const int64_t tiles = int64_t(E) * ((N + 255) / 256);
  if (memory_config == MemoryConfig::kSmall) {
    return tiles >= kBigKMinTilesSmallMemory && tiles * K <= kBigKMaxTilesTimesK && K <= kBigKMaxKSmallMemory;
  }
  return tiles >= kBigKMinTiles && tiles * K <= kBigKMaxTilesTimesK;
}

// Pick the compiled flavor to run for this problem, as an index into `kernels`.
// `geom_of(flavor) -> FlavorGeom const&` projects each flavor to its geometry.
//
// The small-K and narrow-N flavors depend on whether the uniform M runs as a Normal
// expert; the family's variants on the mxfp4 BigK and mid-expert BLK_N choices. Falls
// back to a nearby variant if the ideal one wasn't compiled in.
template <class Entry, class GeomOf>
inline int pick_flavor(std::vector<Entry> const &kernels, GeomOf geom_of,
                       std::string_view dtype, int E, int N, int K, MoeRowStats const &rows,
                       MoeDevice const &device) {
  const MemoryConfig memory_config = device.memory_config;
  const int M = rows.uniform_m;
  const bool dynamic_m = rows.is_dynamic_m;
  if (kernels.empty()) {
    // No kernels registered for this dtype -- returning 0 indexes an empty list,
    // so the caller must not dereference it. Should never happen (select_flavor
    // already rejects empty registries), but flag it if it does.
    std::cerr << "[MoE tile-select] ERROR: no compiled kernels for dtype='" << dtype
              << "' (N=" << N << " K=" << K << ") -- cannot select a tile.\n";
    return 0;
  }

  // The greedy kernel handles uniform + dynamic M and decides N per expert
  // internally. The host picks between greedy variants by two discriminators:
  //   * mxfp4 BigK (N512 K256 tiny tiles instead of N256 K128) on a small-work grid.
  //   * mid-expert BLK_N: a wider mid variant for N that divide it evenly,
  //     else the standard variant.
  // Small-K flavor first, before narrow-N.
  const int small_k = find_flavor(kernels, geom_of, [](FlavorGeom const &k) { return k.is_small_k; });
  if (small_k >= 0) {
    FlavorGeom const &geom = geom_of(kernels[small_k]);
    if (want_small_k(K, dynamic_m, geom.runs_normal_expert(M, N, K, E, device))) {
      #ifdef MOE_DEBUG_PRINT
      if (!g_moe_quiet) {
        std::cerr << "[MoE tile-select] dtype='" << dtype << "' M=" << M << " N=" << N << " K=" << K
                  << " -> GREEDY small-K flavor BLK_K=" << geom.blk_k << " (no Mid)\n";
      }
      #endif
      return small_k;
    }
  }
  // Narrow-N flavor next: N in the narrow window where a narrower-BLK_N kernel pads less than 512.
  int widths[8];
  int count = 0;
  for (size_t i = 0; i < kernels.size(); ++i) {
    const int w = geom_of(kernels[i]).blk_n;
    if (!geom_of(kernels[i]).is_small_k && w != kFamilyBlkN && count < 8 && std::find(widths, widths + count, w) == widths + count) {
      widths[count++] = w;
    }
  }
  // The narrow flavors only replace the family's 512-wide Normal tile: the family's Tiny and Mid
  // kinds already run 256 wide, so a uniform M running as Tiny or Mid gains nothing from narrow-N.
  // Dynamic M keeps the narrow flavor since its experts span every kind.
  const int family = find_flavor(kernels, geom_of, [](FlavorGeom const &k) { return k.blk_n == kFamilyBlkN; });
  const decltype(FlavorGeom::runs_normal_expert) family_normal = family >= 0 ? geom_of(kernels[family]).runs_normal_expert : nullptr;
  const bool family_runs_normal = dynamic_m || !family_normal || family_normal(M, N, K, E, device);
  const int want_narrow = family_runs_normal ? pick_narrow_n(N, widths, count) : 0;
  if (want_narrow) {
    const int idx = find_flavor(kernels, geom_of, [&](FlavorGeom const &k) { return !k.is_small_k && k.blk_n == want_narrow; });
    if (idx >= 0) {
      #ifdef MOE_DEBUG_PRINT
      if (!g_moe_quiet) {
        std::cerr << "[MoE tile-select] dtype='" << dtype << "' M=" << M << " N=" << N << " K=" << K
                  << " -> GREEDY narrow-N flavor BLK_N=" << want_narrow << " (no Mid)\n";
      }
      #endif
      return idx;
    }
  }
  const bool want_bigk = (dtype == "mxfp4_moe") && want_mxfp4_bigk(E, N, K, memory_config);
  // Mid-expert BLK_N (mid_tile_n). If the 384 variant isn't compiled in this binary, the
  // match below falls back to bigk-only.
  const int  want_mid_n = mid_tile_n(N);
  int chosen = find_flavor(kernels, geom_of, [&](FlavorGeom const &k) {
    return k.blk_n == kFamilyBlkN && k.is_bigk == want_bigk && k.mid_n == want_mid_n;
  });
  if (chosen < 0) {   // ideal mid-N variant not compiled: match on bigk only
    chosen = find_flavor(kernels, geom_of, [&](FlavorGeom const &k) {
      return k.blk_n == kFamilyBlkN && k.is_bigk == want_bigk;
    });
  }
  // Neither the ideal variant nor its BigK-ness is compiled in (e.g. only the BigK
  // tiles of a dtype). Run kernels[0] rather than fail the launch; say so in debug builds.
  if (chosen < 0) {
    #ifdef MOE_DEBUG_PRINT
    std::cerr << "[MoE tile-select] WARNING: no kernel matched dtype='" << dtype
              << "' M=" << M << " N=" << N << " K=" << K
              << " dynamic_m=" << (dynamic_m ? 1 : 0) << " ("
              << kernels.size() << " registered) -- falling back to kernels[0].\n";
    #endif
    chosen = 0;
  }

  #ifdef MOE_DEBUG_PRINT
  if (!g_moe_quiet) {
  FlavorGeom const &g = geom_of(kernels[chosen]);
  std::cerr << "[MoE tile-select] dtype='" << dtype << "' M=" << M
            << " N=" << N << " K=" << K << " dynamic_m=" << (dynamic_m ? 1 : 0)
            << " -> ";
  // Greedy classifies each expert (tiny/mid/normal) on device. The host fixes the
  // variant: BigK-ness and the mid-expert BLK_N. tiny/normal tile at family width.
  std::cerr << "GREEDY (" << (dynamic_m ? "dynamic-M" : "uniform-M")
            << ", per-expert kind chosen in kernel; mid_n=" << g.mid_n
            << (g.is_bigk ? ", BigK" : "") << ")\n";
  }
  #endif
  return chosen;
}

///////////////////////////////////////////////////////////////////////////////////////////////////
// 2. KERNEL: which of the flavor's compiled kernels runs the launch, and its launch-time
//    choices. The rules first, then select_kernel, which applies them.
///////////////////////////////////////////////////////////////////////////////////////////////////

// The mid-expert mask: which M/e run the Mid expert kind. In the large memory configuration
// on the default device class the mid-mask MLP decides (moe_kernel_flavor_select_mid_mlp.hpp); elsewhere the
// layers below: the fitted formula, the (N,K) override tables, the generic sweep
// table (moe_kernel_flavor_select_mid_tables.hpp) and device variant 1's own fit.
struct MidMaskDefault {
  ScaleKind scale_kind;
  int elem_bits;
  int weight_bits;
  int min_k;           // K gate: below it mid's per-tile overhead does not amortize, mid OFF
  deepklox::moe::kernel::MidMask mask;
};
// One bit of deepklox::moe::kernel::MidMask covers an 8-row M bucket starting at M=129 (kMidMaskFirstM,
// kMidMaskRowsPerBit, greedy_tile_rules.hpp): bit b is set for M in [129 + 8*b, 129 + 8*(b+1)).
// The masks below come from the mid-tiling tuning sweep; each row's trailing `// [a,b)`
// comment is the M range the row's bits set.
// The dtypes without a formula (kMidFormulas).
inline constexpr MidMaskDefault kMidMaskDefaults[] = {
    {ScaleKind::BlockFp8, 8, 8, 2048, {0x0000000000ffffff, 0}}, // [129,321), the pre-sweep window
};
struct MidMaskOverride {
  ScaleKind scale_kind;
  int elem_bits;
  int N;
  int K;
  deepklox::moe::kernel::MidMask mask;   // the comment after each row says which M/e it covers
};
// One table per memory configuration: the masks do not carry over between the two.
// Per (N,K) a window [min,max) is stored as a mask, one bit per 8 M/e, each bit taking the
// window's answer at its last row.
inline constexpr MidMaskOverride kMidMaskOverridesLargeMemory[] = {
    // bf16
    {ScaleKind::Plain, 16, 1536, 1536, {0xffffffffffffffff, 0x7fff}},   // [129,761)
    {ScaleKind::Plain, 16, 1536, 4096, {0xffffffffffffffff, 0x7fff}},   // [129,761)
    {ScaleKind::Plain, 16, 2048, 4096, {0xff807fffffffffff, 0x001f}},   // [129,681) minus [505,569)
    {ScaleKind::Plain, 16, 2560, 3584, {0xffffffffffffffff, 0x001f}},   // [129,681)
    {ScaleKind::Plain, 16, 3072, 1536, {0xff8000007fffffff, 0x7fff}},   // [129,761) minus [377,569)
    {ScaleKind::Plain, 16, 3072, 4096, {0xffffff807fffffff, 0x7fff}},   // [129,761) minus [377,441)
    {ScaleKind::Plain, 16, 3584, 1280, {0xffffffffffffffff, 0x007f}},   // [129,697)
    {ScaleKind::Plain, 16, 4096, 1536, {0x7ffffffe7fffffff, 0x0000}},   // [129,633) minus [377,393)
    {ScaleKind::Plain, 16, 4096, 2048, {0x7f807fffffffffff, 0x0000}},   // [129,633) minus [505,569)
    {ScaleKind::Plain, 16, 4096, 4096, {0xff807fffffffffff, 0x001f}},   // [129,681) minus [505,569)
    // fp8_tensor
    {ScaleKind::Tensor, 8, 1536, 1536, {0x7fffffffffffffff, 0x7f80}},   // [129,761) minus [633,697)
    {ScaleKind::Tensor, 8, 1536, 4096, {0xffffffffffffffff, 0x001f}},   // [129,681)
    {ScaleKind::Tensor, 8, 2048, 4096, {0x7f807fffffffffff, 0x0000}},   // [129,633) minus [505,569)
    {ScaleKind::Tensor, 8, 2560, 1536, {0xffffffffffffffff, 0x7fff}},   // [129,761)
    {ScaleKind::Tensor, 8, 2560, 3584, {0xffffffffffffffff, 0x001f}},   // [129,681)
    {ScaleKind::Tensor, 8, 2560, 4096, {0xffffffffff807fff, 0x001f}},   // [129,681) minus [249,313)
    {ScaleKind::Tensor, 8, 3072, 1536, {0xff8000007fffffff, 0x7fff}},   // [129,761) minus [377,569)
    {ScaleKind::Tensor, 8, 3072, 4096, {0xff8000007fffffff, 0x7fff}},   // [129,761) minus [377,569)
    {ScaleKind::Tensor, 8, 3584, 1280, {0x7fffff9fffffffff, 0x0000}},   // [129,633) minus [425,441)
    {ScaleKind::Tensor, 8, 4096, 1536, {0x7f8000007fffffff, 0x0000}},   // [129,633) minus [377,569)
    {ScaleKind::Tensor, 8, 4096, 2048, {0x7fffffff7fffffff, 0x0000}},   // [129,633) minus [377,385)
    {ScaleKind::Tensor, 8, 4096, 4096, {0x7f807fffffffffff, 0x0000}},   // [129,633) minus [505,569)
};
inline constexpr MidMaskOverride kMidMaskOverridesSmallMemory[] = {
    // bf16
    {ScaleKind::Plain, 16, 1536, 1536, {0x7fffffffffffffff, 0x7fc0}},   // [129,761) minus [633,689)
    {ScaleKind::Plain, 16, 1536, 4096, {0xffffffff807fffff, 0x001f}},   // [129,681) minus [313,377)
    {ScaleKind::Plain, 16, 2048, 4096, {0xffffffff7fffffff, 0x001f}},   // [129,681) minus [377,385)
    {ScaleKind::Plain, 16, 2560, 3584, {0xffffffffffffffff, 0x7fff}},   // [129,761)
    {ScaleKind::Plain, 16, 3072, 1536, {0xffff8000ffffffff, 0x7fff}},   // [129,761) minus [385,505)
    {ScaleKind::Plain, 16, 3072, 4096, {0xffff8000ffffffff, 0x001f}},   // [129,681) minus [385,505)
    {ScaleKind::Plain, 16, 3584, 1280, {0xffffffffffffffff, 0x001f}},   // [129,681)
    {ScaleKind::Plain, 16, 4096, 1536, {0x7f807fffffffffff, 0x0000}},   // [129,633) minus [505,569)
    {ScaleKind::Plain, 16, 4096, 2048, {0x7f807fffffffffff, 0x0000}},   // [129,633) minus [505,569)
    {ScaleKind::Plain, 16, 4096, 4096, {0xff807fffffffffff, 0x001f}},   // [129,681) minus [505,569)
    // fp8_tensor
    {ScaleKind::Tensor, 8, 1536, 1536, {0x7fffffffffffffff, 0x7fc0}},   // [129,761) minus [633,689)
    {ScaleKind::Tensor, 8, 1536, 4096, {0xffffffffffffffff, 0x001f}},   // [129,681)
    {ScaleKind::Tensor, 8, 2048, 4096, {0x7fffffffffffffff, 0x0000}},   // [129,633)
    {ScaleKind::Tensor, 8, 2560, 1536, {0x7fffffffffffffff, 0x7fc0}},   // [129,761) minus [633,689)
    {ScaleKind::Tensor, 8, 2560, 3584, {0xffffffffffffffff, 0x001f}},   // [129,681)
    {ScaleKind::Tensor, 8, 2560, 4096, {0xffffffffffffffff, 0x001f}},   // [129,681)
    {ScaleKind::Tensor, 8, 3072, 1536, {0xffffffff807fffff, 0x7fff}},   // [129,761) minus [313,377)
    {ScaleKind::Tensor, 8, 3072, 4096, {0xffff8000ffffffff, 0x7fff}},   // [129,761) minus [385,505)
    {ScaleKind::Tensor, 8, 3584, 1280, {0x7fffffff807fffff, 0x0000}},   // [129,633) minus [313,377)
    {ScaleKind::Tensor, 8, 4096, 1536, {0x7f8000007fffffff, 0x0000}},   // [129,633) minus [377,569)
    {ScaleKind::Tensor, 8, 4096, 2048, {0x7f807fffffffffff, 0x0000}},   // [129,633) minus [505,569)
    {ScaleKind::Tensor, 8, 4096, 4096, {0x7f807fffffffffff, 0x0000}},   // [129,633) minus [505,569)
};

// The formula's terms at N with v = {log2 E, log2 N, log2 K}, in the order of the fitted coefficients.
inline void mid_formula_terms(float (&term)[kMidFormulaTerms], int N, float const (&v)[3]) {
  static_assert(kMidFormulaTerms == 11, "the terms below must match the kMidFormulaTerms list");
  const float e = v[0] - 5.0f, n = v[1] - 11.5f, k = v[2] - 11.5f;
  term[0] = 1.0f;
  term[1] = e;
  term[2] = n;
  term[3] = k;
  term[4] = e * e;
  term[5] = e * n;
  term[6] = e * k;
  term[7] = n * n;
  term[8] = n * k;
  term[9] = k * k;
  term[10] = mid_tile_n(N) == 384 ? 1.0f : 0.0f;
}

// A class's polynomial at term: its bits are mid iff this is > 0.
inline float mid_formula_score(float const (&coefficients)[kMidFormulaTerms],
                               float const (&term)[kMidFormulaTerms]) {
  float score = 0.0f;
  for (int t = 0; t < kMidFormulaTerms; ++t) score += coefficients[t] * term[t];
  return score;
}

// Sets a class's bits in half (a MidMask's low and high half).
inline void set_mid_formula_class(uint64_t (&half)[2], MidFormulaClass const &bits) {
  for (int bit = bits.first_bit; bit <= bits.last_bit; ++bit)
    half[bit / 64] |= uint64_t{1} << (bit % 64);
}

// Layer 1 from the formula of this (memory configuration, dtype tag, B bits), if any (else false, mask untouched):
// per kMidFormulaClasses class, its bits are mid iff the class's polynomial is > 0.
inline bool mid_mask_from_formula(deepklox::moe::kernel::MidMask &mask, MemoryConfig memory_config, ScaleKind scale_kind, int a_bits, int b_bits,
                                  int N, int K, int E) {
  for (MidFormula const &f : kMidFormulas) {
    if (f.memory_config != memory_config || f.scale_kind != scale_kind || f.a_bits != a_bits || f.b_bits != b_bits) {
      continue;
    }
    float v[3] = {std::log2(float(E)), std::log2(float(N)), std::log2(float(K))};
    for (int i = 0; i < 3; ++i) v[i] = std::clamp(v[i], f.log2_min[i], f.log2_max[i]);
    float term[kMidFormulaTerms];
    mid_formula_terms(term, N, v);
    uint64_t half[2] = {0, 0};
    for (size_t c = 0; c < std::size(kMidFormulaClasses); ++c) {
      if (mid_formula_score(f.coefficients[c], term) > 0.0f) {
        set_mid_formula_class(half, kMidFormulaClasses[c]);
      }
    }
    mask = deepklox::moe::kernel::MidMask{half[0], half[1]};
    return true;
  }
  return false;
}

// mask with the bits of mid set and the bits of normal cleared (a sweep cell's two masks).
inline deepklox::moe::kernel::MidMask apply_mid_cell(deepklox::moe::kernel::MidMask mask, uint64_t const (&mid)[2], uint64_t const (&normal)[2]) {
  return deepklox::moe::kernel::MidMask{(mask.low_half() | mid[0]) & ~normal[0],
                      (mask.high_half() | mid[1]) & ~normal[1]};
}

// The corner rule on top of mask: bit i of mid (normal) where every swept (N, K, E) corner around the launch in
// the values Ns, Ks, Es says mid (normal) at the bit's M/e; cell_at(n, k, e) is the cell at those value indices,
// nullptr where not swept. A launch outside the values' range, or an M/e outside the swept M range, keeps mask.
template <size_t NCount, size_t KCount, size_t ECount, class CellAt>
inline deepklox::moe::kernel::MidMask mid_mask_from_corners(deepklox::moe::kernel::MidMask mask, int const (&Ns)[NCount], int const (&Ks)[KCount],
                                          int const (&Es)[ECount], int N, int K, int E, CellAt cell_at) {
  // The swept values around v: indices lo of the largest <= v and hi of the smallest >= v
  // (lo == hi on a grid point); false outside the swept range.
  auto bracket = [](auto const &values, int v, int &lo, int &hi) {
    const int count = int(std::size(values));
    if (v < values[0] || v > values[count - 1]) {
      return false;
    }
    for (lo = 0; lo + 1 < count && values[lo + 1] <= v; ++lo) {}
    hi = values[lo] == v ? lo : lo + 1;
    return true;
  };
  int n_lo, n_hi, k_lo, k_hi, e_lo, e_hi;
  if (!bracket(Ns, N, n_lo, n_hi) || !bracket(Ks, K, k_lo, k_hi) || !bracket(Es, E, e_lo, e_hi)) {
    return mask;
  }
  uint64_t mid[2] = {~0ull, ~0ull}, normal[2] = {~0ull, ~0ull};
  bool swept = false;
  for (int n = n_lo; n <= n_hi; ++n)
    for (int k = k_lo; k <= k_hi; ++k)
      for (int e = e_lo; e <= e_hi; ++e) {
        MidSweepCell const *cell = cell_at(n, k, e);
        if (cell == nullptr) {
          continue;
        }
        for (int half = 0; half < 2; ++half) {
          mid[half] &= cell->mid[half];
          normal[half] &= cell->normal[half];
        }
        swept = true;
      }
  if (!swept) {
    return mask;
  }
  return apply_mid_cell(mask, mid, normal);
}

// mask with the table of this (memory configuration, A bits, B bits) in tables, swept on the values Ns, Ks, Es, applied
// by the corner rule; mask unchanged without one.
template <size_t NCount, size_t KCount, size_t ECount, size_t TableCount>
inline deepklox::moe::kernel::MidMask mid_mask_with_sweep(deepklox::moe::kernel::MidMask mask,
                                        MidSweepGrid<NCount, KCount, ECount> const (&tables)[TableCount],
                                        int const (&Ns)[NCount], int const (&Ks)[KCount], int const (&Es)[ECount],
                                        MemoryConfig memory_config, int a_bits, int b_bits, int N, int K, int E) {
  for (MidSweepGrid<NCount, KCount, ECount> const &table : tables) {
    if (table.memory_config != memory_config || table.a_bits != a_bits || table.b_bits != b_bits) {
      continue;
    }
    return mid_mask_from_corners(mask, Ns, Ks, Es, N, K, E,
                                 [&](int n, int k, int e) -> MidSweepCell const * {
                                   MidSweepCell const &cell = table.cells[n][k][e];
                                   const bool missing = cell.mid[0] == ~0ull && cell.normal[0] == ~0ull;
                                   return missing ? nullptr : &cell;  // kMidSweepMissing
                                 });
  }
  return mask;
}

// Layer 4 on top of mask, DeviceClass::kVariant1 only (moe_mid_variant1_fit.hpp): inside variant 1's sweep box (the range
// of kMidVariant1GridN/K/E; K above it too, where the formula takes the box's largest K), the bits of the classes
// variant 1 has its own fit for take variant 1's formula, then variant 1's own sweep cells by the corner rule; every
// other bit keeps mask. Outside that, or a dtype without a variant 1 fit, keeps mask.
inline deepklox::moe::kernel::MidMask mid_mask_with_variant1_fit(deepklox::moe::kernel::MidMask mask, int a_bits, int b_bits, int N, int K, int E) {
  auto inside = [](auto const &values, int v) { return v >= values[0] && v <= values[std::size(values) - 1]; };
  // log2 E, N, K clamped to the box, the range the variant 1 fit covers.
  auto log2_in_box = [](auto const &values, int v) {
    return std::clamp(std::log2(float(v)), std::log2(float(values[0])),
                      std::log2(float(values[std::size(values) - 1])));
  };
  if (!inside(kMidVariant1GridN, N) || K < kMidVariant1GridK[0] || !inside(kMidVariant1GridE, E)) {
    return mask;
  }
  for (MidVariant1Formula const &f : kMidVariant1Formulas) {
    if (f.a_bits != a_bits || f.b_bits != b_bits) {
      continue;
    }
    const float v[3] = {log2_in_box(kMidVariant1GridE, E), log2_in_box(kMidVariant1GridN, N), log2_in_box(kMidVariant1GridK, K)};
    float term[kMidFormulaTerms];
    mid_formula_terms(term, N, v);
    uint64_t fitted[2] = {0, 0}, mid[2] = {0, 0};
    for (int c = 0; c < f.class_count; ++c) {
      set_mid_formula_class(fitted, f.classes[c].bits);
      if (mid_formula_score(f.classes[c].coefficients, term) > 0.0f) {
        set_mid_formula_class(mid, f.classes[c].bits);
      }
    }
    const deepklox::moe::kernel::MidMask variant1 =
        mid_mask_with_sweep(deepklox::moe::kernel::MidMask{mid[0], mid[1]}, kMidVariant1SweepTables, kMidVariant1GridN,
                            kMidVariant1GridK, kMidVariant1GridE, MemoryConfig::kLarge, a_bits, b_bits, N, K, E);
    return deepklox::moe::kernel::MidMask{(mask.low_half() & ~fitted[0]) | (variant1.low_half() & fitted[0]),
                        (mask.high_half() & ~fitted[1]) | (variant1.high_half() & fitted[1])};
  }
  return mask;
}

// The mid mask for this Config at N, K and E experts on memory_config and device_class from
// the layers above (layer 4 on device variant 1 in the large memory configuration only).
template <class Config>
inline deepklox::moe::kernel::MidMask layered_mid_mask_for(int N, int K, int E, MemoryConfig memory_config,
                                                           DeviceClass device_class) {
  constexpr ScaleKind sk = Config::scale_kind;
  constexpr int bits = cute::sizeof_bits_v<typename Config::Element>;
  constexpr int weight_bits = cute::sizeof_bits_v<WeightFor<Config>>;
  const bool small_memory = memory_config == MemoryConfig::kSmall;
  deepklox::moe::kernel::MidMask mask{};
  if (!mid_mask_from_formula(mask, memory_config, sk, bits, weight_bits, N, K, E)) {
    for (MidMaskDefault const &d : kMidMaskDefaults)
      if (d.scale_kind == sk && d.elem_bits == bits && d.weight_bits == weight_bits && K >= d.min_k) {
        mask = d.mask;
      }
  }
  // The two tables differ in length, so pick a [first, last) range (a ternary of the arrays
  // themselves would decay to a pointer).
  MidMaskOverride const *first = small_memory ? std::begin(kMidMaskOverridesSmallMemory) : std::begin(kMidMaskOverridesLargeMemory);
  MidMaskOverride const *last  = small_memory ? std::end(kMidMaskOverridesSmallMemory) : std::end(kMidMaskOverridesLargeMemory);
  for (MidMaskOverride const *it = first; it != last; ++it)
    if (it->scale_kind == sk && it->elem_bits == bits && it->N == N && it->K == K) {
      mask = it->mask;
      break;
    }
  if constexpr (sk != ScaleKind::Block) {
    return mask;
  } else {
    mask = mid_mask_with_sweep(mask, kMidSweepTables, kMidSweepN, kMidSweepK, kMidSweepE, memory_config, bits,
                               weight_bits, N, K, E);
    if (variant1_tuning(memory_config, device_class)) {
      mask = mid_mask_with_variant1_fit(mask, bits, weight_bits, N, K, E);
    }
    return mask;
  }
}

// Whether the mid-mask MLP decides the mask: the default device class in the large memory configuration.
inline constexpr bool mid_mlp_decides(MemoryConfig memory_config, DeviceClass device_class) {
  return device_class == DeviceClass::kDefault && memory_config == MemoryConfig::kLarge;
}

// MidMlpConfigView::tiles for Config: its kernel's own NORMAL and MID tiles of one expert at M
// rows in an E-expert launch at N, K (GreedyGrid::m_plan + tiles_from_plan, so the equal split and
// the equal mid tail are the kernel's own).
template <class Config>
void mid_mlp_tiles(int E, int N, int K, int M, MidMlpTiles &normal, MidMlpTiles &mid) {
  using deepklox::moe::kernel::ExpertKind;
  using deepklox::moe::kernel::TileId;
  using Tiles = GreedyTilesFor<Config>;
  constexpr auto bucket_m = []<size_t... I>(std::index_sequence<I...>) {
    return std::array<int32_t, sizeof...(I)>{Tiles::template kBucketM<static_cast<TileId>(I)>...};
  }(std::make_index_sequence<11>{});
  const GreedyGridFor<deepklox::moe::kernel::GreedyKind::All, Tiles, Config> grid(E, N, K,
                                                                                deepklox::moe::kernel::MidMask{});
  auto fill = [&](ExpertKind kind, int32_t medium_m, MidMlpTiles &out) {
    const deepklox::moe::kernel::GreedyExpertTiles tiles = grid.tiles_from_plan(kind, grid.m_plan(kind, M));
    out = MidMlpTiles{};
    out.count = tiles.m_tiles;
    for (int32_t t = 0; t < tiles.m_tiles; ++t) {
      int32_t offset = 0;
      TileId id = TileId::NormalExpertLargeBucket;
      tiles.m_tile(t, offset, id);
      const int32_t rows = bucket_m[static_cast<int>(id)];
      out.rows += rows;
      out.min_rows = t == 0 ? rows : std::min(out.min_rows, rows);
      out.below_medium += rows < medium_m;
    }
  };
  fill(ExpertKind::Normal, Tiles::template kBucketM<TileId::NormalExpertMediumBucket>, normal);
  fill(ExpertKind::Mid, Tiles::template kBucketM<TileId::MidExpertMediumBucket>, mid);
}

// Config as the mid-mask MLP's features see it: its NORMAL and MID tile widths and its tiles.
template <class Config>
inline MidMlpConfigView mid_mlp_view() {
  return MidMlpConfigView{static_cast<int>(get<1>(typename Config::LargeBucketTile{})),
                          static_cast<int>(get<1>(typename Config::MidLargeBucketTile{})), &mid_mlp_tiles<Config>};
}

// The mid mask for this Config at N, K and E experts on device: the MLP's mask (mid OFF for a
// dtype it does not cover) where mid_mlp_decides, else layered_mid_mask_for.
template <class Config>
inline deepklox::moe::kernel::MidMask mid_mask_for(int N, int K, int E, MoeDevice const &device) {
  if constexpr (Config::no_mid) {
    return deepklox::moe::kernel::MidMask{};   // narrow-N flavor: no Mid kind
  } else {
    if (!mid_mlp_decides(device.memory_config, device.device_class)) {
      return layered_mid_mask_for<Config>(N, K, E, device.memory_config, device.device_class);
    }
    deepklox::moe::kernel::MidMask mask{};
    mid_mask_from_mlp(mask, MemoryConfig::kLarge, Config::scale_kind, cute::sizeof_bits_v<typename Config::Element>,
                      cute::sizeof_bits_v<WeightFor<Config>>, mid_mlp_view<Config>(), device.sm_count, N, K, E);
    return mask;
  }
}

// --override_mid_expert_always: mid at every M/e in (128, 760], the width the mid sweeps probe.
inline constexpr deepklox::moe::kernel::MidMask kMidMaskForced{0xffffffffffffffff, 0x7fff};

// The mid mask a launch runs with: --disable_mid_expert forces mid OFF (baseline);
// --override_mid_expert_always forces kMidMaskForced. --disable wins over
// --override; else mid_mask_for.
template <class Config>
inline deepklox::moe::kernel::MidMask effective_mid_mask(int N, int K, int E, MoeDevice const &device) {
  return (Config::no_mid || g_disable_mid_expert) ? deepklox::moe::kernel::MidMask{}
         : g_force_mid_expert ? kMidMaskForced
                              : mid_mask_for<Config>(N, K, E, device);
}

// Prefetch distance for the mxfp4 BigK tiny-expert tiles (BLK_K=256, the only K=256 tiles) is
// compile-time (MoeScaledMainloop): 0 or 2. Only the two BigK Configs compile both variants;
// every other config/bucket is only instantiated at the base distance (2). This picks which
// compiled variant to launch, host-side: a wide grid or a short K loop is bandwidth-bound and
// gains with no prefetch; a narrower, longer-K grid is latency-bound and needs it.
inline constexpr int kBigKNoPrefetchMinTiles = 96;
inline constexpr int kBigKNoPrefetchMaxK = 768;
inline bool want_bigk_zero_prefetch(int num_experts, int N, int K, int tiny_blk_n) {
  const int tiny_tiles = num_experts * cute::ceil_div(N, tiny_blk_n);
  return tiny_tiles >= kBigKNoPrefetchMinTiles || K <= kBigKNoPrefetchMaxK;
}

// The mxfp4 per-k-tile WG barrier keeps a WG's subgroups in lockstep so their A/B loads
// coalesce in L1. Without it, uniform-M experts with 768 < M <= 2048, K >= 2048 and at most
// 12 large tiles per Xe core run faster; shorter K or more waves lose. Those launches use a
// compile-time no-barrier kernel; every other launch, and every small-memory launch, keeps the
// barrier.
inline constexpr int kMxfp4NoBarrierMinM = 768;
inline constexpr int kMxfp4NoBarrierMaxM = 2048;
inline constexpr int kMxfp4NoBarrierMinK = 2048;
inline constexpr long kMxfp4NoBarrierMaxWaves = 12;

// The all-large-tile count these mxfp4 thresholds were fit to (uniform M, every tile
// large_m x large_n), deliberately not GreedyGrid::tile_count.
inline long uniform_large_tile_count(int num_experts, int uniform_m, int N, int large_m,
                                     int large_n) {
  return long(num_experts) * cute::ceil_div(uniform_m, large_m) *
         cute::ceil_div(N, large_n);
}

inline bool want_mxfp4_kloop_barrier(int num_experts, int N, int K, int uniform_m,
                                     bool is_dynamic_m, int sm_count,
                                     int large_m, int large_n,
                                     MemoryConfig memory_config = MemoryConfig::kLarge) {
  if (memory_config == MemoryConfig::kSmall) {
    return true;
  }
  if (is_dynamic_m || uniform_m <= kMxfp4NoBarrierMinM || uniform_m > kMxfp4NoBarrierMaxM ||
      K < kMxfp4NoBarrierMinK) {
    return true;
  }
  const long tiles = uniform_large_tile_count(num_experts, uniform_m, N, large_m, large_n);
  return tiles > kMxfp4NoBarrierMaxWaves * sm_count;
}

// D store policies of the mxfp4 Normal kernel with the k-loop barrier, of the mxfp4 Tiny and
// Mid kernels and of the mxfp8 Normal, Tiny and Mid kernels (MoeStorePolicy, see the greedy
// collective). 0 is the MX configs' DeferStore, which the mxfp4 no-barrier kernel keeps; in the
// Tiny and Mid kernels it stores D after the epilogue.
using MxStorePolicies = std::tuple<
    MoeStorePolicy<true, false, false>,   // 0: the full-M tile's D store deferred
    MoeStorePolicy<false, true, false>,   // 1: bf16 written in place from the last K-tile
    MoeStorePolicy<false, true, true>>;   // 2: 1 with the block scales one K-tile ahead
inline constexpr int kMxStorePolicies = std::tuple_size_v<MxStorePolicies>;

// The policy of a launch on the barrier kernel. At K <= 2048, in place (1) is faster than the
// deferred store when the experts have a partial-M tile or the launch is under 32 waves of
// the grid, except at N < 4096 with fewer than 4 full-M tiles per expert, where it runs in
// place with the scales one K-tile ahead (2) instead. Every other launch, and every small-memory
// launch, keeps the deferred store.
// Device variant 1 in the large memory configuration runs in place with the scales one K-tile
// ahead (2) at N 2560-3584, K 1024; every other shape and device class keeps the rule above.
inline constexpr int kMxfp4InPlaceMaxK = 2048;
inline constexpr int kMxfp4InPlaceMinN = 4096;
inline constexpr int kMxfp4InPlaceMinFullTiles = 4;
inline constexpr long kMxfp4InPlaceMaxWaves = 32;
inline constexpr int kMxfp4Variant1ScalesAheadMinN = 2560;
inline constexpr int kMxfp4Variant1ScalesAheadMaxN = 3584;
inline constexpr int kMxfp4Variant1ScalesAheadMinK = 1024;
inline constexpr int kMxfp4Variant1ScalesAheadMaxK = 1024;
inline int want_mxfp4_normal_store(int num_experts, int N, int K, int uniform_m, int sm_count,
                                   int large_m, int large_n,
                                   MemoryConfig memory_config = MemoryConfig::kLarge,
                                   DeviceClass device_class = DeviceClass::kDefault) {
  if (memory_config != MemoryConfig::kLarge) {
    return 0;
  }
  if (variant1_tuning(memory_config, device_class) && N >= kMxfp4Variant1ScalesAheadMinN &&
      N <= kMxfp4Variant1ScalesAheadMaxN && K >= kMxfp4Variant1ScalesAheadMinK && K <= kMxfp4Variant1ScalesAheadMaxK) {
    return 2;
  }
  const bool partial_m = uniform_m % large_m != 0;
  const bool few_full = uniform_m < kMxfp4InPlaceMinFullTiles * large_m;
  const long tiles = uniform_large_tile_count(num_experts, uniform_m, N, large_m, large_n);
  if (K <= kMxfp4InPlaceMaxK && (N >= kMxfp4InPlaceMinN || !few_full) &&
      (partial_m || tiles < kMxfp4InPlaceMaxWaves * sm_count)) {
    return 1;
  }
  return partial_m && few_full ? 2 : 0;
}

// The policy of a Tiny or Mid launch, in the large memory configuration only (the small one keeps
// the epilogue store). The small-memory small-M ladder's Tiny kernel (small_m_ladder_tiles: the expert's band tile
// count, 0 for every other kernel) is its own case: a one-tile band runs in place with the
// scales ahead, a two-tile band in place without.
inline constexpr int kMxfp4TinyScalesAheadMinK = 4096;
inline constexpr int kMxfp4MidScalesAheadMinN = 384;
inline constexpr int kMxfp4MidInPlaceMinK = 2048;
inline int want_mxfp4_tiny_mid_store(bool mid_kind, int K, int uniform_m, bool big_k_tiny_tile,
                                     int tiny_small_m, int tiny_medium_m, int mid_medium_m,
                                     int mid_n, int small_m_ladder_tiles,
                                     MemoryConfig memory_config = MemoryConfig::kLarge) {
  if (small_m_ladder_tiles > 0) {
    return small_m_ladder_tiles == 1 ? 2 : 1;
  }
  if (memory_config != MemoryConfig::kLarge) {
    return 0;
  }
  if (mid_kind) {
    if (uniform_m < mid_medium_m || mid_n >= kMxfp4MidScalesAheadMinN) {
      return 2;
    }
    return uniform_m == mid_medium_m && K < kMxfp4MidInPlaceMinK ? 0 : 1;
  }
  if (uniform_m <= tiny_small_m) {
    return 0;
  }
  if (big_k_tiny_tile) {
    return uniform_m > tiny_medium_m ? 1 : 0;
  }
  return K >= kMxfp4TinyScalesAheadMinK ? 2 : 1;
}

// The policy of an mxfp8 launch: the deferred store (0) on every device but device variant 1 in the large
// memory configuration, where
// - Normal runs in place (1) at K <= 640, and in place with the scales one K-tile ahead (2) at
//   K > 640 with 160+ experts and N >= 1536;
// - Mid runs policy 2 at N >= 4608;
// - Tiny runs policy 2 at K >= 7168;
// every other shape keeps policy 0.
inline constexpr int kMxfp8Variant1InPlaceMaxK = 640;
inline constexpr int kMxfp8Variant1ScalesAheadMinExperts = 160;
inline constexpr int kMxfp8Variant1ScalesAheadMinN = 1536;
inline constexpr int kMxfp8Variant1MidScalesAheadMinN = 4608;
inline constexpr int kMxfp8Variant1TinyScalesAheadMinK = 7168;
inline int want_mxfp8_store(deepklox::moe::kernel::GreedyKind kind, int num_experts, int N, int K,
                            MemoryConfig memory_config = MemoryConfig::kLarge,
                            DeviceClass device_class = DeviceClass::kDefault) {
  if (!variant1_tuning(memory_config, device_class)) {
    return 0;
  }
  const bool normal_kind = kind == deepklox::moe::kernel::GreedyKind::Normal;
  if (normal_kind) {
    if (K <= kMxfp8Variant1InPlaceMaxK) {
      return 1;
    }
    return num_experts >= kMxfp8Variant1ScalesAheadMinExperts && N >= kMxfp8Variant1ScalesAheadMinN ? 2 : 0;
  }
  if (kind == deepklox::moe::kernel::GreedyKind::Mid) {
    return N >= kMxfp8Variant1MidScalesAheadMinN ? 2 : 0;
  }
  if (kind == deepklox::moe::kernel::GreedyKind::Tiny) {
    return K >= kMxfp8Variant1TinyScalesAheadMinK ? 2 : 0;
  }
  return 0;   // All: the dynamic-M kernel compiles policy 0 only
}

// Whether Config compiles its kind kernel (ladder: on its small-memory small-M ladder) for D store
// policy: a non-mx Config compiles only policy 0; mxfp4 and mxfp8 compile every policy
// want_mxfp4_tiny_mid_store / want_mxfp4_normal_store / want_mxfp8_store can return for that
// kind on that Config (asserts below). kernel_compiled, below, is the one list of a Config's compiled
// kernels; this function is its store-policy axis.
template <class Config>
inline constexpr bool store_policy_compiled(deepklox::moe::kernel::GreedyKind kind, bool ladder, int policy) {
  using deepklox::moe::kernel::GreedyKind;
  if (policy < 0 || policy >= kMxStorePolicies) {
    return false;
  }
  if constexpr (kHasMxfp4Variants<Config>) {
    if (kind == GreedyKind::All) {
      return policy == 0;
    }
    if (kind == GreedyKind::Tiny && ladder) {
      return policy == 1 || policy == 2;
    }
    if (kind == GreedyKind::Tiny) {
      return policy == 0 || policy == 1 || (policy == 2 && !kHasBigKTinyTile<Config>);
    }
    if (kind == GreedyKind::Mid) {
      constexpr bool kMidWide =
          decltype(cute::get<1>(typename Config::MidLargeBucketTile{}))::value >= kMxfp4MidScalesAheadMinN;
      return policy == 0 || policy == 2 || (policy == 1 && !kMidWide);
    }
    return true;   // Normal: every policy
  } else if constexpr (kHasMxfp8StoreVariants<Config>) {
    if (policy == 0) {
      return true;
    }
    if (kind == GreedyKind::All) {
      return false;
    }
    constexpr bool kSmallK = Config::small_k;
    constexpr bool kNarrowN = Config::no_mid && !Config::small_k;
    constexpr bool kMid384 = decltype(cute::get<1>(typename Config::MidLargeBucketTile{}))::value == 384;
    switch (kind) {
    case GreedyKind::Normal: return kSmallK || (!kNarrowN && policy == 2);
    case GreedyKind::Tiny:   return !ladder && !kSmallK && !kNarrowN && policy == 2;
    case GreedyKind::Mid:    return !Config::no_mid && !kMid384 && policy == 2;
    default:                 return false;
    }
  } else {
    return policy == 0;
  }
}

// The single list of which kernels Config compiles: launch_kernel_kind's `if constexpr`
// guards and prepare_kernel's reject both read this instead of re-deriving the same rule.
// Must exactly match visit_kernel's dispatch (moe_launch.hpp): the kernel visit_kernel maps
// any GreedyKernel to is always one this returns true for.
template <class Config>
inline constexpr bool kernel_compiled(deepklox::moe::kernel::GreedyKind kind, bool ladder, int prefetch_distance,
                               bool work_stealing, bool kloop_barrier, int store_policy, bool bias) {
  using deepklox::moe::kernel::GreedyKind;
  // ladder is meaningful only for Tiny on a Config with a small-memory small-M ladder.
  if (ladder && !(kind == GreedyKind::Tiny && kHasSmallMemoryLadder<Config>)) {
    return false;
  }
  if (prefetch_distance != 0 && prefetch_distance != 2) {
    return false;
  }
  // Distance 0 exists only on a BigK Config's All kernel, or its non-ladder Tiny kernel.
  if (prefetch_distance == 0 &&
      !(kHasBigKTinyTile<Config> && (kind == GreedyKind::All || (kind == GreedyKind::Tiny && !ladder)))) {
    return false;
  }
  // The tile handout is dynamic-M only, and never on the small-K flavor (its K is below
  // kWorkStealingMinK).
  if (work_stealing && !(kind == GreedyKind::All && !Config::small_k)) {
    return false;
  }
  // A no_mid Config (narrow-N, small-K) never runs Tiny or Mid for a uniform M (the
  // static_asserts below prove it for narrow-N; small-K's own runs_normal_expert check
  // proves it for small-K).
  if ((kind == GreedyKind::Mid || kind == GreedyKind::Tiny) && Config::no_mid) {
    return false;
  }
  // The no-k-loop-barrier kernel exists only for mxfp4 Normal, never small-K, at store policy 0.
  if (!kloop_barrier &&
      !(kHasMxfp4Variants<Config> && kind == GreedyKind::Normal && !Config::small_k && store_policy == 0)) {
    return false;
  }
  // Every kernel above also has an epilogue-bias twin and a gate/up twin, at store policy 0
  // only (select_kernel): bias is true for either.
  return bias ? store_policy == 0 : store_policy_compiled<Config>(kind, ladder, store_policy);
}

namespace detail {
// True if no N in [min_n, 32768) takes the 384-wide mid tile.
inline constexpr bool no_mid384_from(int min_n) {
  for (int n = min_n; n < 32768; ++n)
    if (mid_tile_n(n) == 384) return false;
  return true;
}
template <class Config>
inline constexpr int kTinyMax = Config::SmallMBands::tiny_max;
}  // namespace detail
// want_mxfp8_store returns only policies the selected Config compiles: the small-memory ladder and All
// get 0, no_mid Configs (narrow-N, small-K) never run Tiny or Mid, and the asserts below cover
// Normal 1, Normal 2 and Mid 2. prepare_kernel rejects any other (kernel_compiled).
static_assert(kMxfp8Variant1InPlaceMaxK < kSmallKMaxK &&
                  detail::kTinyMax<MxFp8Greedy_SmallK> <= detail::kTinyMax<MxFp8Greedy_N512> &&
                  detail::kTinyMax<MxFp8Greedy_SmallK> <= detail::kTinyMax<MxFp8Greedy_Mid384>,
              "mxfp8 Normal store 1 runs on small-K only");
static_assert(kNarrowNMax <= kMxfp8Variant1ScalesAheadMinN && kNarrowNWide < kMxfp8Variant1ScalesAheadMinN,
              "mxfp8 Normal store 2 never runs on narrow-N");
static_assert(detail::no_mid384_from(kMxfp8Variant1MidScalesAheadMinN), "mxfp8 Mid store 2 never runs on mid384");

// Every narrow-N flavor's tiny cut is at or below its dtype's 512-wide families', so
// pick_flavor only ever selects a narrow-N flavor's uniform M as Normal (it is picked when
// the family itself would run Normal, at the same M), never Tiny: kernel_compiled's no_mid
// rejection of narrow-N's Tiny kernel never rejects one selection could pick.
static_assert(detail::kTinyMax<Bf16Greedy_Narrow256> <= detail::kTinyMax<Bf16Greedy_N512> &&
                  detail::kTinyMax<Bf16Greedy_Narrow320> <= detail::kTinyMax<Bf16Greedy_N512> &&
                  detail::kTinyMax<Bf16Greedy_Narrow384> <= detail::kTinyMax<Bf16Greedy_N512> &&
                  detail::kTinyMax<Bf16Greedy_Narrow256> <= detail::kTinyMax<Bf16Greedy_Mid384> &&
                  detail::kTinyMax<Bf16Greedy_Narrow320> <= detail::kTinyMax<Bf16Greedy_Mid384> &&
                  detail::kTinyMax<Bf16Greedy_Narrow384> <= detail::kTinyMax<Bf16Greedy_Mid384>,
              "bf16 narrow-N runs no Tiny expert for a uniform M");
static_assert(detail::kTinyMax<MxFp8Greedy_Narrow256> <= detail::kTinyMax<MxFp8Greedy_N512> &&
                  detail::kTinyMax<MxFp8Greedy_Narrow320> <= detail::kTinyMax<MxFp8Greedy_N512> &&
                  detail::kTinyMax<MxFp8Greedy_Narrow384> <= detail::kTinyMax<MxFp8Greedy_N512> &&
                  detail::kTinyMax<MxFp8Greedy_Narrow256> <= detail::kTinyMax<MxFp8Greedy_Mid384> &&
                  detail::kTinyMax<MxFp8Greedy_Narrow320> <= detail::kTinyMax<MxFp8Greedy_Mid384> &&
                  detail::kTinyMax<MxFp8Greedy_Narrow384> <= detail::kTinyMax<MxFp8Greedy_Mid384>,
              "mxfp8 narrow-N runs no Tiny expert for a uniform M");
static_assert(detail::kTinyMax<Fp8TensorGreedy_Narrow256> <= detail::kTinyMax<Fp8TensorGreedy_N512> &&
                  detail::kTinyMax<Fp8TensorGreedy_Narrow384> <= detail::kTinyMax<Fp8TensorGreedy_N512> &&
                  detail::kTinyMax<Fp8TensorGreedy_Narrow256> <= detail::kTinyMax<Fp8TensorGreedy_Mid384> &&
                  detail::kTinyMax<Fp8TensorGreedy_Narrow384> <= detail::kTinyMax<Fp8TensorGreedy_Mid384>,
              "fp8_tensor narrow-N runs no Tiny expert for a uniform M");
static_assert(detail::kTinyMax<Fp8BlockGreedy_Narrow256> <= detail::kTinyMax<Fp8BlockGreedy>,
              "fp8_block narrow-N runs no Tiny expert for a uniform M");
static_assert(detail::kTinyMax<MxFp4Greedy_Narrow256> <= detail::kTinyMax<MxFp4Greedy_N512> &&
                  detail::kTinyMax<MxFp4Greedy_Narrow320> <= detail::kTinyMax<MxFp4Greedy_N512> &&
                  detail::kTinyMax<MxFp4Greedy_Narrow384> <= detail::kTinyMax<MxFp4Greedy_N512> &&
                  detail::kTinyMax<MxFp4Greedy_Narrow256> <= detail::kTinyMax<MxFp4Greedy_Mid384> &&
                  detail::kTinyMax<MxFp4Greedy_Narrow320> <= detail::kTinyMax<MxFp4Greedy_Mid384> &&
                  detail::kTinyMax<MxFp4Greedy_Narrow384> <= detail::kTinyMax<MxFp4Greedy_Mid384> &&
                  detail::kTinyMax<MxFp4Greedy_Narrow256> <= detail::kTinyMax<MxFp4GreedyBigK_N512> &&
                  detail::kTinyMax<MxFp4Greedy_Narrow320> <= detail::kTinyMax<MxFp4GreedyBigK_N512> &&
                  detail::kTinyMax<MxFp4Greedy_Narrow384> <= detail::kTinyMax<MxFp4GreedyBigK_N512> &&
                  detail::kTinyMax<MxFp4Greedy_Narrow256> <= detail::kTinyMax<MxFp4GreedyBigK_Mid384> &&
                  detail::kTinyMax<MxFp4Greedy_Narrow320> <= detail::kTinyMax<MxFp4GreedyBigK_Mid384> &&
                  detail::kTinyMax<MxFp4Greedy_Narrow384> <= detail::kTinyMax<MxFp4GreedyBigK_Mid384>,
              "mxfp4 narrow-N runs no Tiny expert for a uniform M");

// Dynamic-M expert lookup: decode plan (deepklox::moe::kernel::build_greedy_decode_plan) vs the serial scan over
// M_per_expert. The plan is used with at least kDecodePlanMinExperts experts (below that the walk
// is cheaper than the plan build), a plan that fits in half the device's SLM, and either
//   - decode: no expert above kDecodePlanMaxRows (moe_api.hpp) rows, or
//   - N <= kDecodePlanSmallNMaxN and K <= kDecodePlanSmallNMaxK, in a kernel that compiles the
//     plan with stealing (greedy_steals_with_decode_plan).
// Uniform-M launches never build the plan, so they do not reserve its SLM either. Callers that
// do not know the per-expert row counts pass kPlanUnknownRows, which keeps the plan off.
constexpr int kDecodePlanMinExperts = 32;
constexpr int kDecodePlanSmallNMaxN = 1024;
constexpr int kDecodePlanSmallNMaxK = 4096;

inline bool is_decode_launch(int num_experts, int max_rows_per_expert) {
  return num_experts >= kDecodePlanMinExperts && max_rows_per_expert <= kDecodePlanMaxRows;
}

inline bool want_decode_plan(int num_experts, int N, int K, int max_rows_per_expert, bool is_dynamic_m,
                              bool steals_with_plan, int64_t local_mem_bytes) {
  if (!is_dynamic_m || num_experts < kDecodePlanMinExperts) {
    return false;
  }
  if (!is_decode_launch(num_experts, max_rows_per_expert) &&
      (!steals_with_plan || N > kDecodePlanSmallNMaxN || K > kDecodePlanSmallNMaxK)) {
    return false;
  }
  return int64_t(deepklox::moe::kernel::greedy_decode_plan_words(num_experts)) * int64_t(sizeof(int32_t)) <=
         local_mem_bytes / 2;
}

// Dynamic-M atomic tile handout (work stealing, deepklox::moe::kernel::next_greedy_tile) vs the grid stride.
// The handout pays when the static stride's tail (cores idle while one finishes its heavy
// experts) is a large part of the launch, i.e. a few tiles per Xe core, and the K loop is
// long enough to hide the claim's atomic and barrier: kWorkStealingMinTiles < tiles <=
// kWorkStealingMaxTiles and K > kWorkStealingMinK. Decode keeps the stride too (<=
// kDecodePlanMaxRows rows, or a decode launch's plan: nothing to steal), and uniform M always
// (the mid-run core-ID flip needs it).
constexpr int kWorkStealingMinTiles = 64;
constexpr int kWorkStealingMaxTiles = 2048;
constexpr int kWorkStealingMinK = 1536;

// The small-K flavor's K range sits entirely below the thresholds that gate the dynamic-M
// work-stealing kernel and the mxfp4 no-k-loop-barrier kernel, so kernel_compiled never needs
// to compile either on the small-K Config.
static_assert(kSmallKMaxK <= kWorkStealingMinK, "small-K never runs the work-stealing kernel");
static_assert(kSmallKMaxK <= kMxfp4NoBarrierMinK, "small-K never runs the mxfp4 no-barrier kernel");

inline int64_t greedy_tile_estimate(MoeRowStats const &rows, int N) {
  return int64_t(rows.row_tiles) * cute::ceil_div(N, MoeRowStats::kTileRows);
}

inline bool want_work_stealing(MoeRowStats const &rows, int N, int K, bool decode_plan) {
  if (!rows.is_dynamic_m) {
    return false;
  }
  if (decode_plan || rows.total_rows == kPlanUnknownRows ||
      rows.total_rows <= kDecodePlanMaxRows) {
    return false;
  }
  const int64_t tiles = greedy_tile_estimate(rows, N);
  return K > kWorkStealingMinK && tiles > kWorkStealingMinTiles && tiles <= kWorkStealingMaxTiles;
}

// Which of a flavor's compiled kernels a launch runs, with its launch-time choices: the
// output of select_kernel, the input of prepare_kernel and launch_prepared (moe_launch.hpp).
struct GreedyKernel {
  MoeDevice device;
  // All: dynamic M, every expert classified on the device. Tiny, Mid, Normal: the kind of a
  // uniform-M launch's one expert M, so only that kind's buckets compile into it.
  deepklox::moe::kernel::GreedyKind kind = deepklox::moe::kernel::GreedyKind::Normal;
  bool small_m_ladder = false;     // Tiny: the kernel on Config's small-memory small-M ladder
  int32_t prefetch_distance = 2;   // BigK Configs' Tiny and All kernels: 0 or 2
  bool kloop_barrier = true;       // mxfp4 Normal: false runs the kernel without the k-loop barrier
  int store_policy = 0;            // mxfp4 Normal (with the barrier), Tiny, Mid, and mxfp8
                                   // Normal, Tiny, Mid: MxStorePolicies index
  bool gate_up = false;            // the gate/up (activation) kernel: store_policy 0
  deepklox::moe::kernel::MidMask mid_mask;           // the M/e that run as Mid experts (mid_mask_has)
  bool use_decode_plan = false;     // All: the decode plan for the expert lookup
  // All: the atomic tile handout (work stealing). select_kernel sets work_stealing; prepare_kernel
  // points tile_counter at the caller's MoeSetup::tile_counter.
  deepklox::moe::kernel::GreedySchedule schedule;
};

// kernel_compiled's runtime form (the template above takes kernel's fields apart): maps a
// GreedyKernel's fields the same way visit_kernel does; bias is whether the launch has one
// (PreparedKernel::bias).
template <class Config>
inline bool kernel_compiled(GreedyKernel const &kernel, bool bias) {
  const bool work_stealing = kernel.schedule.work_stealing && kernel.schedule.tile_counter != nullptr;
  return kernel_compiled<Config>(kernel.kind, kernel.small_m_ladder, kernel.prefetch_distance,
                                 work_stealing, kernel.kloop_barrier, kernel.store_policy,
                                 bias || kernel.gate_up);
}

// The kind of a uniform-M launch's expert M: the kernel's own decision (deepklox::moe::kernel::classify_expert);
// an empty launch (M 0) runs the Tiny kernel, and a flavor without a Mid kind never runs Mid.
template <class Config>
inline deepklox::moe::kernel::GreedyKind uniform_expert_kind(int32_t M, deepklox::moe::kernel::MidMask mid_mask) {
  switch (deepklox::moe::kernel::classify_expert(M, Config::SmallMBands::tiny_max, Config::no_mid ? deepklox::moe::kernel::MidMask{} : mid_mask)) {
  case deepklox::moe::kernel::ExpertKind::Empty:
  case deepklox::moe::kernel::ExpertKind::Tiny: return deepklox::moe::kernel::GreedyKind::Tiny;
  case deepklox::moe::kernel::ExpertKind::Mid:  return Config::no_mid ? deepklox::moe::kernel::GreedyKind::Normal : deepklox::moe::kernel::GreedyKind::Mid;
  default:                    return deepklox::moe::kernel::GreedyKind::Normal;
  }
}

// The mid mask a uniform-M launch at M needs. Only the dynamic-M kernel reads the mask on device
// (GreedyGrid::kReadsMidMask); a uniform launch uses it only to classify M, so an M that is Tiny or
// outside the mask's M/e range skips mid_mask_for (and its MLP) and gets the empty mask.
template <class Config>
inline deepklox::moe::kernel::MidMask uniform_mid_mask(int32_t M, int N, int K, int E, MoeDevice const &device) {
  const bool can_be_mid = M > Config::SmallMBands::tiny_max && M >= deepklox::moe::kernel::kMidMaskFirstM &&
                          M < deepklox::moe::kernel::kMidMaskEndM;
  return can_be_mid ? effective_mid_mask<Config>(N, K, E, device)
                    : deepklox::moe::kernel::MidMask{};
}

// FlavorGeom::runs_normal_expert for Config: whether a uniform M runs as a Normal expert.
template <class Config>
bool runs_normal_expert(int M, int N, int K, int E, MoeDevice const &device) {
  return uniform_expert_kind<Config>(M, uniform_mid_mask<Config>(M, N, K, E, device)) ==
         deepklox::moe::kernel::GreedyKind::Normal;
}

// True when this launch runs a BigK Config's distance-0 kernel (want_bigk_zero_prefetch
// at the tiny tile's BLK_N); always false for every other Config.
template <class Config>
inline bool bigk_zero_prefetch_for(int num_experts, int N, int K) {
  if constexpr (kHasBigKTinyTile<Config>) {
    return want_bigk_zero_prefetch(num_experts, N, K,
                                   get<1>(typename Config::TinyExpertLargeBucketTile{}));
  } else {
    return false;
  }
}

// The D store policy of an mxfp4 Tiny or Mid kernel (want_mxfp4_tiny_mid_store), on Config's
// tiny tiles or its small-M ladder's (TinyTiles).
template <class Config, class TinyTiles>
inline int mxfp4_tiny_mid_store(deepklox::moe::kernel::GreedyKind kind, int num_experts, int N, int K, int32_t M,
                                deepklox::moe::kernel::MidMask mid_mask, MemoryConfig memory_config) {
  int small_m_ladder_tiles = 0;
  if constexpr (!cute::is_same_v<TinyTiles, Config>) {
    small_m_ladder_tiles =
        GreedyGridFor<deepklox::moe::kernel::GreedyKind::Tiny, GreedyTilesFor<Config, TinyTiles>, Config>(num_experts, N, K, mid_mask)
            .band_tile(M)
            .m_tiles;
  }
  return want_mxfp4_tiny_mid_store(kind == deepklox::moe::kernel::GreedyKind::Mid, K, M, kHasBigKTinyTile<Config>,
                                   get<0>(typename TinyTiles::TinyExpertSmallBucketTile{}),
                                   get<0>(typename TinyTiles::TinyExpertMediumBucketTile{}),
                                   get<0>(typename Config::MidMediumBucketTile{}),
                                   get<1>(typename Config::MidLargeBucketTile{}), small_m_ladder_tiles,
                                   memory_config);
}

#ifdef MOE_DEBUG_PRINT
inline void print_mid_mask(int N, int K, int E, deepklox::moe::kernel::MidMask mid_mask) {
  if (g_moe_quiet) {
    return;
  }
  std::cerr << "[MoE mid-gate] N=" << N << " K=" << K << " E=" << E << " -> mid M/e";
  for (int M = deepklox::moe::kernel::kMidMaskFirstM; M < deepklox::moe::kernel::kMidMaskEndM; M += deepklox::moe::kernel::kMidMaskRowsPerBit)
    if (deepklox::moe::kernel::mid_mask_has(mid_mask, M) && !deepklox::moe::kernel::mid_mask_has(mid_mask, M - 1)) {
      int end = M;
      while (deepklox::moe::kernel::mid_mask_has(mid_mask, end)) end += deepklox::moe::kernel::kMidMaskRowsPerBit;
      std::cerr << " [" << M << "," << end << ")";
    }
  std::cerr << (g_force_mid_expert ? " [FORCE-MID override]" : "")
            << (g_disable_mid_expert ? " [DISABLE-MID override]" : "") << "\n";
}
#endif

// The no-bias kernel of flavor Config that runs E experts of rows (moe_row_stats) at N, K on device.
// COMPILE-TIME expert-kind split: dynamic M runs the all-buckets kernel (GreedyKind::All); a
// uniform-M launch the single kind of its M (uniform_expert_kind), so only that kind's
// buckets compile into it. A BigK Config's Tiny/All kernels exist at prefetch distance 0 and 2
// (bigk_zero_prefetch_for picks); every other kernel only at 2.
template <class Config>
GreedyKernel select_no_bias_kernel(int num_experts, int N, int K, MoeRowStats const &rows, MoeDevice device) {
  using deepklox::moe::kernel::GreedyKind;
  const MemoryConfig memory_config = device.memory_config;
  const int32_t M = rows.uniform_m;
  GreedyKernel kernel;
  kernel.device = device;
  kernel.mid_mask = rows.is_dynamic_m
                        ? effective_mid_mask<Config>(N, K, num_experts, device)
                        : uniform_mid_mask<Config>(M, N, K, num_experts, device);
  kernel.prefetch_distance = bigk_zero_prefetch_for<Config>(num_experts, N, K) ? 0 : 2;
  // A decode launch's plan keeps the grid stride; the small-N plan of a prefill launch can steal.
  kernel.use_decode_plan = want_decode_plan(
      num_experts, N, K, rows.max_rows, rows.is_dynamic_m,
      deepklox::moe::kernel::greedy_steals_with_decode_plan(kIsScaled<Config>),
      device.local_mem_bytes);
  kernel.schedule.work_stealing = want_work_stealing(
      rows, N, K, kernel.use_decode_plan && is_decode_launch(num_experts, rows.max_rows));
#ifdef MOE_DEBUG_PRINT
  print_mid_mask(N, K, num_experts, effective_mid_mask<Config>(N, K, num_experts, device));
  if (!g_moe_quiet) {
    std::cerr << "[MoE schedule] "
              << (kernel.schedule.work_stealing ? "work stealing" : "grid stride") << " tiles~"
              << greedy_tile_estimate(rows, N) << " K=" << K << " sm_count=" << device.sm_count << "\n";
    if constexpr (kIsScaled<Config>) {
      std::cerr << "[MoE prefetch] E=" << num_experts << " N=" << N
                << " -> BigK (BLK_K=" << deepklox::moe::kernel::kMoeBigKBlockK << ") tile: " << (kHasBigKTinyTile<Config> ? "yes" : "no")
                << ", prefetch_dist " << kernel.prefetch_distance << "\n";
    }
  }
#endif
  if (rows.is_dynamic_m) {
    kernel.kind = GreedyKind::All;
    return kernel;
  }
  // A uniform-M launch on a small-memory device runs the Config's small-M ladder, if it has one, above
  // Config's Small tile and up to the ladder's tiny cut; every other launch runs Config's own
  // one-tile tiny schedule (which runs the Small tile faster than the ladder does).
  if constexpr (kHasSmallMemoryLadder<Config>) {
    using Ladder = typename Config::SmallMemoryLadder;
    static_assert(cute::is_same_v<typename Ladder::TinyExpertTinyBucketTile,
                                  typename Config::TinyExpertTinyBucketTile> &&
                  cute::is_same_v<typename Ladder::TinyExpertSmallBucketTile,
                                  typename Config::TinyExpertSmallBucketTile> &&
                  cute::is_same_v<typename Ladder::TinyExpertTinySGLayout,
                                  typename Config::TinyExpertTinySGLayout> &&
                  cute::is_same_v<typename Ladder::TinyExpertSmallSGLayout,
                                  typename Config::TinyExpertSmallSGLayout>,
                  "a ladder keeps Config's Tiny and Small tiles, which Config's Tiny kernel runs");
    constexpr int32_t kLadderMinM = get<0>(typename Config::TinyExpertSmallBucketTile{}) + 1;
    if (memory_config == MemoryConfig::kSmall && M >= kLadderMinM && M <= Ladder::SmallMBands::tiny_max) {
      kernel.kind = GreedyKind::Tiny;
      kernel.small_m_ladder = true;
      kernel.prefetch_distance = 2;
      if constexpr (kHasMxfp4Variants<Config>) {
        kernel.store_policy = mxfp4_tiny_mid_store<Config, Ladder>(kernel.kind, num_experts, N, K, M,
                                                                   kernel.mid_mask, memory_config);
      }
      if constexpr (kHasMxfp8StoreVariants<Config>) {
        kernel.store_policy = want_mxfp8_store(kernel.kind, num_experts, N, K, memory_config, device.device_class);
      }
      return kernel;
    }
  }
  kernel.kind = uniform_expert_kind<Config>(M, kernel.mid_mask);
  if (kernel.kind != GreedyKind::Tiny) {
    kernel.prefetch_distance = 2;
  }
  if constexpr (kHasMxfp4Variants<Config>) {
    using LargeBucketTile = typename Config::LargeBucketTile;
    if (kernel.kind == GreedyKind::Normal) {
      kernel.kloop_barrier = want_mxfp4_kloop_barrier(num_experts, N, K, M, /*is_dynamic_m=*/false,
                                                      device.sm_count, get<0>(LargeBucketTile{}),
                                                      get<1>(LargeBucketTile{}), memory_config);
      if (kernel.kloop_barrier) {
        kernel.store_policy = want_mxfp4_normal_store(num_experts, N, K, M, device.sm_count,
                                                      get<0>(LargeBucketTile{}), get<1>(LargeBucketTile{}),
                                                      memory_config, device.device_class);
      }
    } else {
      kernel.store_policy = mxfp4_tiny_mid_store<Config, Config>(kernel.kind, num_experts, N, K, M,
                                                                 kernel.mid_mask, memory_config);
    }
  }
  if constexpr (kHasMxfp8StoreVariants<Config>) {
    kernel.store_policy = want_mxfp8_store(kernel.kind, num_experts, N, K, memory_config, device.device_class);
  }
  return kernel;
}

// The kernel of flavor Config that runs E experts of rows (moe_row_stats) at N, K on device,
// with the epilogue bias when bias is set. A bias launch runs the no-bias launch's kernel at D
// store policy 0: policies 1 and 2 store bf16 from the last K-tile, with no fp32 epilogue to
// add the bias in. This is the one place a bias sets the store policy; kernel_compiled builds
// the bias kernels at policy 0 only, and launch_kernel_kind runs them as MoeDeferStoreOff. A
// gate/up launch (gate_up) runs at store policy 0 for the same reason, on the same kernels.
template <class Config>
GreedyKernel select_kernel(int num_experts, int N, int K, MoeRowStats const &rows, MoeDevice device,
                           bool bias = false, bool gate_up = false) {
  GreedyKernel kernel = select_no_bias_kernel<Config>(num_experts, N, K, rows, device);
  kernel.gate_up = gate_up;
  if (bias || gate_up) {
    kernel.store_policy = 0;
  }
  return kernel;
}

///////////////////////////////////////////////////////////////////////////////////////////////////
// FLAVOR REGISTRY. Each per-flavor TU in moe_kernels/ registers its Config here at static init
// (CUTLASS_MOE_REGISTER_FLAVOR, moe_kernel_instantiate.hpp); select_flavor() looks the dtype up and
// pick_flavor() picks. The same dtype entry optionally holds a decode prepare fn
// (CUTLASS_MOE_REGISTER_DECODE, moe_launch.hpp; see DECODE GATE / DECODE REGISTRY below), tried
// first by find_decode. Prepare fns are type-erased, so no Config type crosses into the runner.
///////////////////////////////////////////////////////////////////////////////////////////////////

// Per-flavor prepare fn (prepare_kernel<Config>, moe_launch.hpp): selects the flavor's
// kernel, builds its arguments (no device access), and returns false with *error set on
// failure. The exact Config is baked in at registration: it can't be recovered from the
// dtype string.
using FlavorPrepareFn = bool (*)(MoeSetup const &setup, const void *vendor_tm,
                                 MoeRowStats const &rows, MoeDevice device,
                                 MoePreparedKernel *prepared, std::string *error);

// Decode prepare fn (prepare_decode_kernel<Config>, moe_launch.hpp): same inputs as
// FlavorPrepareFn, minus the error (a decode decline is routine: the flavor path runs the
// problem instead), minus the device-side prepare.
using DecodePrepareFn = bool (*)(MoeSetup const &setup, const void *vendor_tm, MoeRowStats const &rows,
                                 MoeDevice device, MoePreparedKernel *prepared);

struct Flavor {
  FlavorGeom      geom;
  FlavorPrepareFn prepare;
};

// One dtype's registered kernels: every flavor (pushed one at a time, as its TU registers) and
// the dtype's at-most-one decode prepare fn (set once, nullptr until CUTLASS_MOE_REGISTER_DECODE
// runs for that dtype).
struct DtypeKernels {
  std::vector<Flavor> flavors;
  DecodePrepareFn      decode = nullptr;
};

// std::less<> lets find() take the caller's const char* without building a
// std::string on every launch.
inline std::map<std::string, DtypeKernels, std::less<>> &moe_flavor_registry() {
  static std::map<std::string, DtypeKernels, std::less<>> r;
  return r;
}

// Called at static-init time by the per-flavor device TUs (one per compiled flavor).
inline void moe_register_flavor(const char *dtype, FlavorGeom geom, FlavorPrepareFn prepare) {
  moe_flavor_registry()[std::string(dtype)].flavors.push_back({geom, prepare});
}

// Registry lookup + pick_flavor() for `dtype`, this problem shape and device: its memory
// configuration (query_memory_config + resolve_memory_config), device class
// (moe_pre_setup) and Xe-core count. Returns the chosen Flavor, or nullptr if the
// dtype has no registered flavors (sets *error).
inline const Flavor *select_flavor(const char *dtype, int E, int N, int K, MoeRowStats const &rows,
                                   MoeDevice const &device, std::string *error) {
  auto &registry = moe_flavor_registry();
  auto it = registry.find(std::string_view(dtype));
  if (it == registry.end() || it->second.flavors.empty()) {
    if (error) {
      *error = std::string("no registered flavor for dtype '") + dtype + "'";
    }
    return nullptr;
  }
  auto const &flavors = it->second.flavors;
  // Read the flavors in place; project each to its geom (no copy of the list).
  const int index = pick_flavor(
      flavors, [](Flavor const &f) -> FlavorGeom const & { return f.geom; },
      dtype, E, N, K, rows, device);
  return &flavors[index];
}

///////////////////////////////////////////////////////////////////////////////////////////////////
// DECODE GATE. The decode kernel's launch choice (xe_moe_gemm_decode.hpp, moe_launch.hpp),
// host-only: vLLM's try_launch_decode_tile (xe_moe_gemm_greedy.hpp) decision tree, minus its
// MXFP4 shared-plan read-in and dynamic scheduler, which this repository has neither of.
///////////////////////////////////////////////////////////////////////////////////////////////////

// The per-dtype constants of the choice (vLLM GreedyTraits' Decode* members).
struct MoeDecodeTraits {
  int k_tile = 0;                     // DecodeK: the dtype's tile K
  int b_bits = 0;                     // bits of one B element
  bool mx = false;                    // MX block scales (mxfp8, mxfp4): one ue8m0 per 32 B elements
  bool mxfp4 = false;
  bool mx_wide = false;               // the MX one-tile-a-core grid (mxfp8, mxfp4)
  bool long_k_eligible = true;        // the long-K pack rule (block FP8 and INT4 x INT8 skip it)
  int long_k_min_tiles = 16;          // DecodeRotateMinKTiles: the long-K grid's minimum K-tile count
  int64_t narrow_max_rows_320 = 0;    // DecodeNarrowMaxRows320: direct grid, N in (256, 320]
  int64_t narrow_max_rows_384 = 0;    // DecodeNarrowMaxRows384: direct grid, N in (320, 384]
  int64_t narrow_tail_max_rows = 0;   // DecodeNarrowTailMaxRows: direct grid, ragged last tile
  int min_per_core = 1;                // workgroups a core the packed grid keeps over a spilled LLC
  int short_k_max_k = 1024;           // the short-K rule's largest K
};

// One decode launch: tile width, grid kind, prefetch distance, workgroups.
struct MoeDecodeChoice {
  int n = 0;           // kMoeDecodeN or kMoeDecodeNarrowN
  bool direct = false;
  int prefetch = 0;    // K tiles: kMoeDecodePrefetch, kMoeDecodeNarrowPrefetch or kMoeDecodeWidePrefetch
  int64_t grid = 0;
};

inline constexpr int kMoeDecodeN = 256;
inline constexpr int kMoeDecodeNarrowN = kMoeDecodeN / 2;
inline constexpr int kMoeDecodePrefetch = 2;
inline constexpr int kMoeDecodeNarrowPrefetch = 4;   // the half-width tile keeps the full tile's bytes in flight
inline constexpr int kMoeDecodeWidePrefetch = 1;     // the MX one-tile-a-core grid
inline constexpr int kMoeDecodeMinKTiles = 16;
inline constexpr int64_t kMoeDecodeMaxRows = 128;    // is_decode_shape
inline constexpr int kMxfp4GenericMaxExperts = 8;
// Short K (k <= short_k_max_k) over many experts: the half-width planned tile, when no expert can
// hold more than kMoeDecodeMaxRows rows (max_rows).
inline constexpr int kMoeDecodeShortKMinExperts = 128;

// Plan-free decode: more than kNoPlanMinRows rows, at most kNoPlanRowsPerExpert a group.
inline constexpr int kNoPlanMinRows = 12;
inline constexpr int kNoPlanRowsPerExpert = 8;
inline constexpr int kNoPlanExpertsPerKTile = 32;
inline constexpr int kNoPlanTilesPerKTile = 512;
inline constexpr int kNoPlanPackTilesPerKTile = 4;
inline constexpr int kNoPlanPackMinRows = 32;
inline constexpr int kNoPlanShortGridMinPerWorker = 2;
inline constexpr int kNoPlanShortGridPerWorker = 8;
inline constexpr int64_t kNoPlanHeavyTileBytes = int64_t(3) << 19;
// Over kMoeDecodeMaxRows rows, each workgroup of the plan-free grid streams one expert's whole K
// for its columns. Past 2 KiB of weight per column that is plain weight streaming, which the
// generic kernel's one-workgroup-a-core grid reads faster.
inline constexpr int64_t kNoPlanMaxColumnBytes = 2048;

constexpr bool is_noplan_decode(int64_t total_rows, int groups, int64_t n_tiles, int64_t k_tiles) {
  return total_rows > kNoPlanMinRows && total_rows <= int64_t(groups) * kNoPlanRowsPerExpert &&
         groups <= kNoPlanExpertsPerKTile * k_tiles && groups * n_tiles <= kNoPlanTilesPerKTile * k_tiles;
}

// The weight bytes the launch's live experts stream (at most total_rows of them).
constexpr int64_t decode_weight_bytes(MoeDecodeTraits const &t, int groups, int64_t total_rows, int n, int k) {
  const int64_t bits_per_32 = int64_t(t.b_bits) * 32 + (t.mx ? 8 : 0);
  return std::min<int64_t>(groups, total_rows) * n * k * bits_per_32 / (32 * 8);
}

// Workgroups a core: two of a 256-thread tile while the weights fit three quarters of the LLC.
constexpr int decode_per_core(int64_t llc_bytes, int64_t weight_bytes, int threads) {
  return weight_bytes * 4 <= llc_bytes * 3 ? std::max(1, 512 / threads) : 1;
}

constexpr int decode_workers(int cores, int64_t tiles, int per_core) {
  return int(std::min<int64_t>(int64_t(cores) * per_core, std::max<int64_t>(1, tiles)));
}

// The launch for `groups` experts holding `total_rows` rows (`uniform_m`: the same count each) of an N x K GEMM on `cores` Xe cores
// with an `llc_bytes` LLC, or none: the generic kernel runs it. `max_rows`: the most rows one expert
// can hold (MoeRowStats::max_rows), -1 when unknown.
inline std::optional<MoeDecodeChoice> moe_decode_choice(MoeDecodeTraits const &t, int groups,
                                                        int64_t total_rows, bool uniform_m, int n, int k,
                                                        int cores, int64_t llc_bytes, int64_t max_rows = -1) {
  const int64_t k_tiles = (k + t.k_tile - 1) / t.k_tile;
  const int64_t n_tiles = (n + kMoeDecodeN - 1) / kMoeDecodeN;
  const int64_t live = std::min<int64_t>(groups, total_rows);
  const int64_t weight_bytes = decode_weight_bytes(t, groups, total_rows, n, k);
  const bool spills = weight_bytes > llc_bytes;
  const bool long_k = t.long_k_eligible && k_tiles >= t.long_k_min_tiles;
  if (total_rows <= 0) {
    return std::nullopt;
  }
  // Even M only: a K loop shorter than the prefetch, or MXFP4 over few experts, runs faster on the
  // generic kernel. With uneven M the decode kernel skips the empty experts and wins.
  if (uniform_m && (k < kMoeDecodePrefetch * t.k_tile || (t.mxfp4 && groups <= kMxfp4GenericMaxExperts))) {
    return std::nullopt;
  }

  if (is_noplan_decode(total_rows, groups, n_tiles, k_tiles)) {
    if (total_rows > kMoeDecodeMaxRows && decode_weight_bytes(t, 1, 1, 1, k) > kNoPlanMaxColumnBytes) {
      return std::nullopt;
    }
    // A long, spilled K loop favors a tighter K-tile pack (fewer tiles grouped together) over
    // doubling it.
    const bool long_spilling_k = long_k && spills;
    const int64_t pack_k_tiles =
        !long_spilling_k && t.k_tile >= 64 && total_rows >= kNoPlanPackMinRows ? 2 * k_tiles : k_tiles;
    if (groups * n_tiles > kNoPlanPackTilesPerKTile * pack_k_tiles) {
      const int tail = n % kMoeDecodeN;
      const int64_t narrow_max_rows = n <= 256 ? 0
                                      : n <= 320 ? t.narrow_max_rows_320
                                      : n <= 384 ? t.narrow_max_rows_384
                                                 : 0;
      const bool narrow = (total_rows <= t.narrow_tail_max_rows && n > 2 * kMoeDecodeN && tail > 0 &&
                           tail <= kMoeDecodeN / 2) ||
                          total_rows <= narrow_max_rows;
      const int tile_n = narrow ? kMoeDecodeNarrowN : kMoeDecodeN;
      return MoeDecodeChoice{tile_n, true, kMoeDecodePrefetch, int64_t(groups) * ((n + tile_n - 1) / tile_n)};
    }
    // Heavy tiles over a spilled LLC: one persistent workgroup a core.
    const int64_t packed = live * n_tiles;
    const bool short_heavy = packed >= int64_t(kNoPlanShortGridMinPerWorker) * cores &&
                             packed <= int64_t(kNoPlanShortGridPerWorker) * cores &&
                             weight_bytes >= kNoPlanHeavyTileBytes * packed;
    const bool persistent = short_heavy && decode_per_core(llc_bytes, weight_bytes, kMoeDecodeN) == 1;
    return MoeDecodeChoice{kMoeDecodeN, false, kMoeDecodePrefetch,
                           persistent ? std::min<int64_t>(cores, packed) : packed};
  }
  if (total_rows > kMoeDecodeMaxRows) {
    if (!uniform_m && k <= t.short_k_max_k && groups >= kMoeDecodeShortKMinExperts &&
        max_rows >= 0 && max_rows <= kMoeDecodeMaxRows) {
      const int64_t narrow_tiles = live * ((n + kMoeDecodeNarrowN - 1) / kMoeDecodeNarrowN);
      return MoeDecodeChoice{kMoeDecodeNarrowN, false, kMoeDecodeNarrowPrefetch,
                             int64_t(decode_workers(cores, narrow_tiles, 512 / kMoeDecodeNarrowN))};
    }
    return std::nullopt;
  }

  const int64_t tiles = live * n_tiles;
  // MX: a grid of one full-width tile a core, one K tile of prefetch.
  if (t.mx_wide && n % kMoeDecodeN == 0 && (t.mxfp4 || k >= 4096) &&
      k_tiles >= t.long_k_min_tiles) {
    const bool fills = t.mxfp4 ? tiles == cores : 4 * tiles >= 3 * int64_t(cores);
    const bool prefers_heavy_tile_grid = tiles == cores && spills && weight_bytes >= kNoPlanHeavyTileBytes * tiles;
    if (tiles <= cores && fills && !prefers_heavy_tile_grid) {
      return MoeDecodeChoice{kMoeDecodeN, false, kMoeDecodeWidePrefetch, tiles};
    }
  }
  const int per_core = decode_per_core(llc_bytes, weight_bytes, kMoeDecodeN);
  const int workers = decode_workers(cores, tiles, std::max(per_core, t.min_per_core));
  // One workgroup a core: the decode tile has to earn the half-empty core with a long enough K loop.
  if (per_core == 1 && k < kMoeDecodeMinKTiles * t.k_tile) {
    return std::nullopt;
  }
  // Fewer tiles than cores: the half-width tile spreads the same subgroups over twice the cores
  // (weights read once a launch come from DRAM).
  if (tiles < cores) {
    const int64_t narrow_tiles = live * ((n + kMoeDecodeNarrowN - 1) / kMoeDecodeNarrowN);
    const int narrow_workers =
        decode_workers(cores, narrow_tiles, decode_per_core(llc_bytes, weight_bytes, kMoeDecodeNarrowN));
    return MoeDecodeChoice{kMoeDecodeNarrowN, false, kMoeDecodeNarrowPrefetch, narrow_workers};
  }
  return MoeDecodeChoice{kMoeDecodeN, false, kMoeDecodePrefetch, workers};
}

// DECODE REGISTRY. One decode prepare fn per dtype (CUTLASS_MOE_REGISTER_DECODE, moe_launch.hpp),
// tried before the flavors: it prepares the decode kernel, or returns false and the flavor path
// runs the problem. Shares moe_flavor_registry's per-dtype entry (DtypeKernels above): the decode
// fn is optional and set once, the flavors are pushed one at a time as their TUs register.

// Called at static-init time by the per-dtype decode TU (at most one per dtype).
inline void moe_register_decode(const char *dtype, DecodePrepareFn prepare) {
  moe_flavor_registry()[std::string(dtype)].decode = prepare;
}

// The dtype's decode fn, or nullptr.
inline DecodePrepareFn find_decode(const char *dtype) {
  auto &registry = moe_flavor_registry();
  auto it = registry.find(std::string_view(dtype));
  return it == registry.end() ? nullptr : it->second.decode;
}

}  // namespace deepklox::moe

#endif  // CUTLASS_MOE_KERNEL_FLAVOR_SELECT_HPP
