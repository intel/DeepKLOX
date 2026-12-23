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

// Probing options, set per call by moe_prepare_kernel on the calling thread before selection
// reads them. --disable_mid_expert forces mid OFF and wins over --override_mid_expert_always,
// which forces it ON (mid_mask). g_memory_config_override (MoeOptions::memory_config): kMemoryConfigSmall /
// kMemoryConfigLarge, kMemoryConfigDetect = the detected value.
inline thread_local bool g_force_mid_expert = false;
inline thread_local bool g_disable_mid_expert = false;
inline thread_local int g_memory_config_override = kMemoryConfigDetect;
inline bool g_moe_quiet = false;  // suppress MOE_DEBUG_PRINT to once per launch, not per iter

// Named limits: kDecodeMaxRows (moe_api.hpp, the most rows an expert or a launch holds in
// decode), the small-K flavor's K bound, the family's BLK_N, and the tile side of the host's
// tile-count estimates.
inline constexpr int kSmallKMaxK = 1024;
inline constexpr int kFamilyBlkN = 512;
inline constexpr int kEstTile = MoeRowStats::kTileRows;

// groups * ceil(M / tile_m) * ceil(N / tile_n).
inline int64_t tile_count(int64_t groups, int64_t M, int N, int tile_m, int tile_n) {
  return groups * cute::ceil_div(M, int64_t(tile_m)) * cute::ceil_div(int64_t(N), int64_t(tile_n));
}

// Whether a plan of `words` int32 fits in half the device's local memory.
inline bool plan_fits(int64_t words, MoeDevice const &device) {
  return words * int64_t(sizeof(int32_t)) <= device.local_mem_bytes / 2;
}

///////////////////////////////////////////////////////////////////////////////////////////////////
// DEVICE FACTS: the memory configuration and device class the tuning is keyed by.
///////////////////////////////////////////////////////////////////////////////////////////////////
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

// g_memory_config_override if set, else `detected` (moe_pre_setup's MoeSetup::device::memory_config).
inline MemoryConfig resolve_memory_config(MemoryConfig detected) {
  if (g_memory_config_override == kMemoryConfigSmall) return MemoryConfig::kSmall;
  if (g_memory_config_override == kMemoryConfigLarge) return MemoryConfig::kLarge;
  return detected;
}

// Whether the mid-mask MLP decides the mask: the default device class in the large memory configuration.
inline constexpr bool mid_mlp_decides(MemoryConfig memory_config, DeviceClass device_class) {
  return device_class == DeviceClass::kDefault && memory_config == MemoryConfig::kLarge;
}

///////////////////////////////////////////////////////////////////////////////////////////////////
// 1. FLAVOR RULES: the conditions under which a flavor takes the problem (pick_flavor, below).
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
  bool is_half = false;     // half-width flavor (HalfWidthConfig): picked by want_half_width
  bool is_whole_n = false;  // whole-N flavor (WholeNConfig): picked by want_whole_n
};

// Small-K flavor (SmallKConfig, moe_kernel_instantiate.hpp) of large tile blk_m x blk_k, for K below
// kSmallKMaxK. A uniform M runs it when its experts run as Normal (`runs_normal`); uniform Tiny
// experts stay on the family. Dynamic M runs it when K is one small-K block (blk_k / 4 < K <= blk_k),
// or a whole number of blocks with at most blk_m rows per expert on average (`total_rows`, the
// rows of A, or kPlanUnknownRows), or N is not a multiple of the family's kFamilyBlkN.
inline bool want_small_k(int N, int K, int blk_m, int blk_k, int E, bool dynamic_m, bool runs_normal, int total_rows) {
  if (K >= kSmallKMaxK) {
    return false;
  }
  if (!dynamic_m) {
    return runs_normal;
  }
  return N % kFamilyBlkN != 0 || (4 * K > blk_k && K <= blk_k) ||
         (K % blk_k == 0 && total_rows != kPlanUnknownRows && int64_t(total_rows) <= int64_t(E) * blk_m);
}

// Half-width flavor (HalfWidthConfig): K up to max_k with at least min_rows rows an expert on
// average, three (K, rows) steps; the long step only for N in (192, 1536) off SKU1, and its K
// bound is padded_max_k when N is not a multiple of 512. mxfp8 at K <= 384 runs it at
// every row count.
struct HalfWidthRule {
  int max_k, min_rows, mid_max_k, mid_min_rows, long_max_k, long_padded_max_k, long_min_rows;
};
inline constexpr HalfWidthRule kHalfWidthBf16{512, 24, 1024, 48, 2048, 4096, 256};
inline constexpr HalfWidthRule kHalfWidthMxfp8{512, 16, 1024, 48, 4096, 4096, 256};
inline constexpr HalfWidthRule kHalfWidthFp8Tensor{512, 1, 768, 48, 0, 0, 256};
inline constexpr int kHalfWidthMxfp8ShortMaxK = 384;
// mxfp4 runs it at K <= kHalfWidthMxfp4ShortMaxK, and at K <= kHalfWidthMxfp4PrefillMaxK with at
// least kHalfWidthMxfp4PrefillMinRows rows an expert on average; not at N >= kHalfWidthMxfp4WideN
// with K a multiple of the small-K flavor's BLK_K (256) and kHalfWidthMxfp4WideMinRows+ rows an expert.
inline constexpr int kHalfWidthMxfp4ShortMaxK = 512;
inline constexpr int kHalfWidthMxfp4PrefillMaxK = 1024;
inline constexpr int kHalfWidthMxfp4PrefillMinRows = 128;
inline constexpr int kHalfWidthMxfp4WideN = 4096;
inline constexpr int kHalfWidthMxfp4WideMinRows = 64;
// K > 1024: from kHalfWidthMxfp4LongKMinRows rows an expert.
inline constexpr int kHalfWidthMxfp4LongKMinRows = 32;
// Uniform M at K > 1024: none at kHalfWidthMxfp4LongKMaxExperts+ experts with N >=
// kHalfWidthMxfp4LongKWideN.
inline constexpr int kHalfWidthMxfp4LongKMaxExperts = 192;
inline constexpr int kHalfWidthMxfp4LongKWideN = 1024;
// Uniform M, bf16, mxfp8, fp8 tensor: none at K <= max_k with kHalfWidthShortKMaxRows+ rows an expert.
inline constexpr int kHalfWidthShortKMaxRows = 128;
// SKU1: none at kHalfWidthSku1MaxExperts+ experts with kHalfWidthSku1MaxRows+ rows an expert.
inline constexpr int kHalfWidthSku1MaxExperts = 24;
inline constexpr int kHalfWidthSku1MaxRows = 64;
// mxfp4 half-width launches at K > 1024 run the 128-wide flavor at N not a multiple of 256 or
// under kHalfWidthNarrowMaxRows rows an expert on average.
inline constexpr int kHalfWidthNarrowBlkN = 128;
inline constexpr int kHalfWidthNarrowMaxRows = 192;
inline bool want_half_width_128(std::string_view dtype, int E, int N, int K, int64_t total_rows) {
  return dtype == "mxfp4_moe" && K > kSmallKMaxK &&
         (N % 256 != 0 || total_rows < int64_t(E) * kHalfWidthNarrowMaxRows);
}

inline bool want_half_width(std::string_view dtype, int E, int N, int K, int64_t total_rows, bool sku1,
                            bool dynamic_m) {
  if (dtype == "mxfp4_moe") {
    if (N >= kHalfWidthMxfp4WideN && K % 256 == 0 && total_rows >= int64_t(E) * kHalfWidthMxfp4WideMinRows) {
      return false;
    }
    if (!dynamic_m && K > kSmallKMaxK && E >= kHalfWidthMxfp4LongKMaxExperts && N >= kHalfWidthMxfp4LongKWideN) {
      return false;
    }
    const int min_rows = K > kSmallKMaxK ? kHalfWidthMxfp4LongKMinRows : kHalfWidthMxfp4PrefillMinRows;
    return E > 0 && (K <= kHalfWidthMxfp4ShortMaxK || total_rows >= int64_t(E) * min_rows);
  }
  const HalfWidthRule *rule = dtype == "bf16_moe"         ? &kHalfWidthBf16
                              : dtype == "mxfp8_e4m3_moe" ? &kHalfWidthMxfp8
                              : dtype == "fp8_tensor_moe" ? &kHalfWidthFp8Tensor
                                                          : nullptr;
  if (rule == nullptr || E <= 0) {
    return false;
  }
  if (sku1 && E >= kHalfWidthSku1MaxExperts && total_rows >= int64_t(E) * kHalfWidthSku1MaxRows) {
    return false;
  }
  if (!dynamic_m && K <= rule->max_k && total_rows >= int64_t(E) * kHalfWidthShortKMaxRows) {
    return false;
  }
  const bool mxfp8 = rule == &kHalfWidthMxfp8;
  if (mxfp8 && K <= kHalfWidthMxfp8ShortMaxK) {
    return true;
  }
  if (K <= rule->max_k && total_rows >= int64_t(E) * rule->min_rows) {
    return true;
  }
  if (K <= rule->mid_max_k && total_rows >= int64_t(E) * rule->mid_min_rows) {
    return true;
  }
  if (!sku1 && N >= 1536) {
    return false;
  }
  if (mxfp8 && sku1 && K >= 4096 && E <= 32) {
    return false;
  }
  const int max_k = N % 512 ? rule->long_padded_max_k : rule->long_max_k;
  return K <= max_k && N > 192 && total_rows >= int64_t(E) * rule->long_min_rows;
}

// Whole-N flavor (WholeNConfig): N in (320, 384], at most 160 experts, off SKU1, at least
// 128 rows an expert on average (bf16: 256).
inline bool want_whole_n(std::string_view dtype, int E, int N, int64_t total_rows, bool sku1) {
  const int min_rows = dtype == "bf16_moe" ? 256 : (dtype == "mxfp8_e4m3_moe" || dtype == "fp8_tensor_moe") ? 128 : 0;
  return min_rows > 0 && !sku1 && N > 320 && N <= 384 && E > 0 && E <= 160 &&
         total_rows >= int64_t(E) * min_rows;
}

// NARROW-N flavors: separate compiled kernels whose every bucket is one BLK_N below the family's
// 512, with no Mid kind. A narrow width runs only when it pads strictly less than 512; between
// narrow widths a tie goes to the narrower one. Enabled only for N < kNarrowNMax and N == kNarrowNWide.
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

// Underfilled launch (bf16, mxfp8, fp8 tensor; N <= kNarrowUnderfilledMaxN, K >= kSmallKMaxK, over
// kNarrowUnderfilledMinRows rows, fewer 256-row x 512-wide tiles than min(sm_count,
// kNarrowUnderfilledMaxTiles)): the 256-wide narrow flavor even where it pads as much as 512.
inline constexpr int kNarrowUnderfilledMaxN = 768;
inline constexpr int kNarrowUnderfilledMaxTiles = 32;
inline constexpr int64_t kNarrowUnderfilledMinRows = 128;
inline constexpr int kNarrowUnderfilledN = 256;
inline bool narrow_underfilled(std::string_view dtype, int N, int K, int64_t total_rows, int sm_count) {
  return (dtype == "bf16_moe" || dtype == "mxfp8_e4m3_moe" || dtype == "fp8_tensor_moe") && N > 0 &&
         N <= kNarrowUnderfilledMaxN && K >= kSmallKMaxK && total_rows != kPlanUnknownRows &&
         total_rows > kNarrowUnderfilledMinRows &&
         tile_count(1, total_rows, N, kEstTile, kFamilyBlkN) < std::min(sm_count, kNarrowUnderfilledMaxTiles);
}

// mxfp4 tiny-expert tile: BigK (N512 K256) or the base N256 K128, from the grid alone (no M).
// Counted in N256 tiles (E * ceil(N/256)), BigK wins only while the grid's work is small,
// tiles * K <= 2^18 (it halves the K-loop trips) and the tile count is enough to fill the card.
// The small memory configuration additionally requires a short K loop (K <= kBigKMaxKSmallMemory).
inline constexpr int64_t kBigKMinTiles = 48;
inline constexpr int64_t kBigKMaxTilesTimesK = int64_t(1) << 18;
inline constexpr int64_t kBigKMinTilesSmallMemory = 64;
inline constexpr int kBigKMaxKSmallMemory = 768;
inline bool want_mxfp4_bigk(int E, int N, int K, MemoryConfig memory_config = MemoryConfig::kLarge) {
  const int64_t tiles = tile_count(E, 1, N, 1, kEstTile);
  if (memory_config == MemoryConfig::kSmall) {
    return tiles >= kBigKMinTilesSmallMemory && tiles * K <= kBigKMaxTilesTimesK && K <= kBigKMaxKSmallMemory;
  }
  return tiles >= kBigKMinTiles && tiles * K <= kBigKMaxTilesTimesK;
}

///////////////////////////////////////////////////////////////////////////////////////////////////
// 2. MID MASK: which uniform M/e run the Mid expert kind.
///////////////////////////////////////////////////////////////////////////////////////////////////
// The mid-expert mask: which M/e run the Mid expert kind. In the large memory configuration off SKU1 the
// mid-mask MLP decides (moe_kernel_flavor_select_mid_mlp.hpp); elsewhere the
// layers below: the fitted formula, the (N,K) override tables, the generic sweep
// table and SKU1's own fit (moe_kernel_flavor_select_mid_tables.hpp).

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

// --override_mid_expert_always: mid at every M/e in (128, 760], the width the mid sweeps probe.
inline constexpr deepklox::moe::kernel::MidMask kMidMaskForced{0xffffffffffffffff, 0x7fff};

// Dynamic-M launches in the large memory configuration off SKU1, K > kSmallKMaxK: an (N,K) override row, else the dtype's
// row from K >= min_k; no row (lower K, another dtype): the MLP. Same bit layout as
// kMidMaskOverridesLargeMemory.
inline constexpr MidMaskDefault kDynamicMidMasksLargeMemory[] = {
    {ScaleKind::Plain, 16, 16, 0, {0xffffffffffffffff, 0x7fff}},      // [129,761)
    {ScaleKind::Tensor, 8, 8, 1024, {0x7fffffffffffffff, 0}},         // [129,633)
    {ScaleKind::Block, 4, 4, 1280, {0xffffffffffffffff, 0x7fff}},     // [129,761)
};
inline constexpr MidMaskOverride kDynamicMidMaskOverridesLargeMemory[] = {
    {ScaleKind::Plain, 16, 1536, 1536, {0x007fffffffffffff, 0}},      // [129,569)
    {ScaleKind::Tensor, 8, 1536, 1536, {0x007fffffffffffff, 0}},      // [129,569)
    {ScaleKind::Block, 4, 1536, 1536, {0x007fffffffffffff, 0}},       // [129,569)
};

template <class Config>
inline std::optional<deepklox::moe::kernel::MidMask> dynamic_table_mask(int N, int K, MoeDevice const &device) {
  constexpr ScaleKind sk = Config::scale_kind;
  constexpr int bits = cute::sizeof_bits_v<typename Config::Element>;
  constexpr int weight_bits = cute::sizeof_bits_v<WeightFor<Config>>;
  if (std::is_integral_v<typename Config::Element> || K <= kSmallKMaxK ||
      !mid_mlp_decides(device.memory_config, device.device_class)) {
    return std::nullopt;
  }
  for (MidMaskOverride const &o : kDynamicMidMaskOverridesLargeMemory)
    if (o.scale_kind == sk && o.elem_bits == bits && o.N == N && o.K == K) {
      return o.mask;
    }
  for (MidMaskDefault const &d : kDynamicMidMasksLargeMemory)
    if (d.scale_kind == sk && d.elem_bits == bits && d.weight_bits == weight_bits && K >= d.min_k) {
      return d.mask;
    }
  return std::nullopt;
}

// The mid mask of Config at N, K and E experts. Only the dynamic-M kernel reads it on the device;
// a uniform M outside the mask's M/e range gets the empty mask (and skips the MLP). The probing
// flags come first, then the dynamic-M tables, then the MLP where it decides, else the layers.
template <class Config>
inline deepklox::moe::kernel::MidMask mid_mask(int N, int K, int E, MoeRowStats const &rows, MoeDevice const &device) {
  const int32_t M = rows.uniform_m;
  if (Config::no_mid || g_disable_mid_expert ||
      (!rows.is_dynamic_m && (M < deepklox::moe::kernel::kMidMaskFirstM || M >= deepklox::moe::kernel::kMidMaskEndM))) {
    return {};
  }
  if (g_force_mid_expert) {
    return kMidMaskForced;
  }
  if (rows.is_dynamic_m) {
    if (const auto table = dynamic_table_mask<Config>(N, K, device)) {
      return *table;
    }
  }
  if (!mid_mlp_decides(device.memory_config, device.device_class)) {
    return layered_mid_mask_for<Config>(N, K, E, device.memory_config, device.device_class);
  }
  deepklox::moe::kernel::MidMask mask{};
  mid_mask_from_mlp(mask, MemoryConfig::kLarge, Config::scale_kind, cute::sizeof_bits_v<typename Config::Element>,
                    cute::sizeof_bits_v<WeightFor<Config>>, mid_mlp_view<Config>(), device.sm_count, N, K, E);
  return mask;
}

// The kind of a uniform-M launch's expert M: the kernel's own decision (classify_expert); an
// empty launch (M 0) runs the Tiny kernel.
template <class Config>
inline deepklox::moe::kernel::GreedyKind uniform_kind(int32_t M, deepklox::moe::kernel::MidMask mask) {
  using deepklox::moe::kernel::ExpertKind;
  using deepklox::moe::kernel::GreedyKind;
  static_assert(Config::SmallMBands::tiny_max < deepklox::moe::kernel::kMidMaskFirstM,
                "mid_mask leaves out the M the kernel runs as Tiny");
  switch (deepklox::moe::kernel::classify_expert(M, Config::SmallMBands::tiny_max, mask)) {
  case ExpertKind::Empty:
  case ExpertKind::Tiny: return GreedyKind::Tiny;
  case ExpertKind::Mid:  return GreedyKind::Mid;
  default:               return GreedyKind::Normal;
  }
}

// FlavorGeom::runs_normal_expert for Config: whether a uniform M runs as a Normal expert.
template <class Config>
bool runs_normal_expert(int M, int N, int K, int E, MoeDevice const &device) {
  MoeRowStats rows;
  rows.uniform_m = M;
  return uniform_kind<Config>(M, mid_mask<Config>(N, K, E, rows, device)) == deepklox::moe::kernel::GreedyKind::Normal;
}

///////////////////////////////////////////////////////////////////////////////////////////////////
// 3. KERNEL: which of a flavor's compiled kernels runs the launch, and its launch-time choices.
//    select_kernel: mid_mask, then schedule, kernel_kind, the k-loop barrier and store_policy.
///////////////////////////////////////////////////////////////////////////////////////////////////
// Which of a flavor's compiled kernels a launch runs, with its launch-time choices: the
// output of select_kernel, the input of prepare_kernel and launch_prepared (moe_launch.hpp).
struct GreedyKernel {
  MoeDevice device;
  // All: dynamic M, every expert classified on the device. Tiny, Mid, Normal: the kind of a
  // uniform-M launch's one expert M, so only that kind's buckets compile into it.
  deepklox::moe::kernel::GreedyKind kind = deepklox::moe::kernel::GreedyKind::Normal;
  bool small_m_ladder = false;     // Tiny: the kernel on Config's small memory small-M ladder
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

// Dynamic-M expert lookup: decode plan (deepklox::moe::kernel::build_greedy_decode_plan) vs the
// serial scan over M_per_expert. The plan is used with at least kDecodePlanMinExperts experts
// (below that the walk is cheaper than the plan build), a plan that fits (plan_fits), and either
//   - decode: no expert above kDecodeMaxRows rows, or
//   - N <= kDecodePlanSmallNMaxN and K <= kDecodePlanSmallNMaxK, in a kernel that compiles the
//     plan with stealing (greedy_steals_with_decode_plan).
// Uniform-M launches never build the plan. kPlanUnknownRows keeps it off.
constexpr int kDecodePlanMinExperts = 32;
constexpr int kDecodePlanSmallNMaxN = 1024;
constexpr int kDecodePlanSmallNMaxK = 4096;

inline bool is_decode_launch(int num_experts, int max_rows_per_expert) {
  return num_experts >= kDecodePlanMinExperts && max_rows_per_expert <= kDecodeMaxRows;
}

inline bool want_decode_plan(int num_experts, int N, int K, MoeRowStats const &rows, bool steals_with_plan,
                             MoeDevice const &device) {
  if (!rows.is_dynamic_m || num_experts < kDecodePlanMinExperts) {
    return false;
  }
  if (!is_decode_launch(num_experts, rows.max_rows) &&
      (!steals_with_plan || N > kDecodePlanSmallNMaxN || K > kDecodePlanSmallNMaxK)) {
    return false;
  }
  return plan_fits(deepklox::moe::kernel::greedy_decode_plan_words(num_experts), device);
}

// Dynamic-M atomic tile handout (work stealing, deepklox::moe::kernel::next_greedy_tile) vs the
// grid stride. The handout pays when the static stride's tail is a large part of the launch (a
// few tiles per Xe core) and the K loop hides the claim's atomic and barrier:
// kWorkStealingMinTiles < tiles <= kWorkStealingMaxTiles and K > kWorkStealingMinK; from
// kWorkStealingAnyTilesMinK at any tile count. Decode keeps the stride (nothing to steal), and
// uniform M always (the mid-run core-ID flip needs it). short_k_steals: the handout at every
// dynamic-M size at K <= kSmallKMaxK.
constexpr int kWorkStealingMinTiles = 64;
constexpr int kWorkStealingMaxTiles = 2048;
constexpr int kWorkStealingMinK = 1536;
constexpr int kWorkStealingAnyTilesMinK = 2048;

inline bool want_work_stealing(MoeRowStats const &rows, int N, int K, bool decode_plan, bool short_k_steals) {
  if (!rows.is_dynamic_m || decode_plan || rows.total_rows == kPlanUnknownRows) {
    return false;
  }
  if (short_k_steals && K <= kSmallKMaxK) {
    return true;
  }
  if (rows.total_rows <= kDecodeMaxRows) {
    return false;
  }
  if (K > kWorkStealingAnyTilesMinK) {
    return true;
  }
  const int64_t tiles = tile_count(rows.row_tiles, 1, N, 1, kEstTile);
  return K > kWorkStealingMinK && tiles > kWorkStealingMinTiles &&
         (tiles <= kWorkStealingMaxTiles || K >= kWorkStealingAnyTilesMinK);
}

// The mixed tile order on the half-width bf16 / mxfp8 (K >= 512) flavors: 128+ rows an expert
// on average and an expert over kMixHotRows. It reads the decode plan.
inline constexpr int kMixHotRows = 256;
template <class Config>
inline bool want_mixed_order(int num_experts, int K, MoeRowStats const &rows, MoeDevice const &device) {
  constexpr bool kMx = Config::scale_kind == ScaleKind::Block;
  constexpr bool kTakes = Config::half_width && (Config::scale_kind == ScaleKind::Plain || kMx);
  const int64_t words = int64_t(deepklox::moe::kernel::greedy_decode_plan_words(num_experts)) +
                        deepklox::moe::kernel::greedy_mix_plan_words(num_experts) +
                        deepklox::moe::kernel::kGreedyClaimWords;
  return kTakes && rows.is_dynamic_m && rows.total_rows != kPlanUnknownRows && rows.max_rows > kMixHotRows &&
         (!kMx || K >= 512) && int64_t(rows.total_rows) >= int64_t(num_experts) * 128 && plan_fits(words, device);
}

// The decode plan, the tile handout and the mixed tile order of a launch.
template <class Config>
inline void schedule(GreedyKernel &kernel, int num_experts, int N, int K, MoeRowStats const &rows) {
  constexpr ScaleKind sk = Config::scale_kind;
  constexpr bool kHalf = Config::half_width;
  kernel.use_decode_plan = want_decode_plan(
      num_experts, N, K, rows, deepklox::moe::kernel::greedy_steals_with_decode_plan(kIsScaled<Config>), kernel.device);
  // mxfp4 half-width: the handout only from kMxfp4HalfStealMinRowsPerExpert rows an expert.
  constexpr int kMxfp4HalfStealMinRowsPerExpert = 64;
  const bool short_k_steals =
      sk == ScaleKind::Plain || sk == ScaleKind::Tensor || (kHasMxfp8StoreVariants<Config> && kHalf) ||
      (kHasMxfp4Variants<Config> && kHalf &&
       int64_t(rows.total_rows) >= int64_t(kMxfp4HalfStealMinRowsPerExpert) * num_experts);
  // A decode launch's plan keeps the grid stride; the small-N plan of a prefill launch can steal.
  kernel.schedule.work_stealing = want_work_stealing(
      rows, N, K, kernel.use_decode_plan && is_decode_launch(num_experts, rows.max_rows), short_k_steals);
  if (want_mixed_order<Config>(num_experts, K, rows, kernel.device)) {
    kernel.use_decode_plan = true;
    kernel.schedule.mix_hot_rows = kMixHotRows;
    return;
  }
  // Full-width bf16 and half-width mxfp8 / fp8 tensor under the handout, many experts, short K:
  // the plan finds a tile's expert.
  constexpr bool kPlanFindsExpert =
      (!kHalf && sk == ScaleKind::Plain) || (kHalf && sk == ScaleKind::Tensor) ||
      (kHalf && sk == ScaleKind::Block && cute::is_same_v<typename Config::Element, cutlass::float_e4m3_t>);
  if (kPlanFindsExpert && kernel.schedule.work_stealing && !kernel.use_decode_plan && num_experts >= 128 && K <= 512 &&
      plan_fits(deepklox::moe::kernel::greedy_decode_plan_words(num_experts) + deepklox::moe::kernel::kGreedyClaimWords,
                kernel.device)) {
    kernel.use_decode_plan = true;
  }
}

// Prefetch distance of the mxfp4 BigK tiny-expert tiles (BLK_K=256): 0 or 2, compile-time
// (MoeScaledMainloop); only the BigK Configs compile both. A wide grid or a short K loop is
// bandwidth-bound and gains with no prefetch; a narrower, longer-K grid needs it.
inline constexpr int kBigKNoPrefetchMinTiles = 96;
inline constexpr int kBigKNoPrefetchMaxK = 768;
template <class Config>
inline bool bigk_zero_prefetch(int num_experts, int N, int K) {
  if constexpr (kHasBigKTinyTile<Config>) {
    const int tiny_n = get<1>(typename Config::TinyExpertLargeBucketTile{});
    return tile_count(num_experts, 1, N, 1, tiny_n) >= kBigKNoPrefetchMinTiles || K <= kBigKNoPrefetchMaxK;
  } else {
    return false;
  }
}

// A uniform M in the small memory configuration runs Config's small-M ladder, if it has one, above Config's Small
// tile and up to the ladder's tiny cut; every other launch runs Config's own one-tile tiny
// schedule (which runs the Small tile faster than the ladder does).
template <class Config>
inline bool runs_small_m_ladder(int32_t M, MoeDevice const &device) {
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
    return device.memory_config == MemoryConfig::kSmall && M >= kLadderMinM && M <= Ladder::SmallMBands::tiny_max;
  } else {
    return false;
  }
}

// The kernel's kind, small-M ladder and prefetch distance. Dynamic M runs the all-buckets kernel
// (All); a uniform M the single kind of its M, so only that kind's buckets compile into it.
template <class Config>
inline void kernel_kind(GreedyKernel &kernel, int num_experts, int N, int K, MoeRowStats const &rows) {
  using deepklox::moe::kernel::GreedyKind;
  kernel.prefetch_distance = bigk_zero_prefetch<Config>(num_experts, N, K) ? 0 : 2;
  if (rows.is_dynamic_m) {
    kernel.kind = GreedyKind::All;
    return;
  }
  if (runs_small_m_ladder<Config>(rows.uniform_m, kernel.device)) {
    kernel.kind = GreedyKind::Tiny;
    kernel.small_m_ladder = true;
    kernel.prefetch_distance = 2;
    return;
  }
  kernel.kind = uniform_kind<Config>(rows.uniform_m, kernel.mid_mask);
  if (kernel.kind != GreedyKind::Tiny) {
    kernel.prefetch_distance = 2;
  }
}

// The mxfp4 per-k-tile WG barrier keeps a WG's subgroups in lockstep so their A/B loads
// coalesce in L1. Without it, uniform-M Normal experts with 768 < M <= 2048, K >= 2048 and at
// most 12 large tiles per Xe core run faster. Every other launch, every small memory launch and every
// other dtype but fp8 block (fp8_block_kloop_barrier) keeps the barrier.
inline constexpr int kMxfp4NoBarrierMinM = 768;
inline constexpr int kMxfp4NoBarrierMaxM = 2048;
inline constexpr int kMxfp4NoBarrierMinK = 2048;
inline constexpr long kMxfp4NoBarrierMaxWaves = 12;
template <class Config>
inline bool mxfp4_kloop_barrier(deepklox::moe::kernel::GreedyKind kind, int num_experts, int N, int K, int32_t M,
                                MoeDevice const &device) {
  if constexpr (kHasMxfp4Variants<Config>) {
    using Large = typename Config::LargeBucketTile;
    if (kind != deepklox::moe::kernel::GreedyKind::Normal || device.memory_config == MemoryConfig::kSmall ||
        M <= kMxfp4NoBarrierMinM || M > kMxfp4NoBarrierMaxM || K < kMxfp4NoBarrierMinK) {
      return true;
    }
    return tile_count(num_experts, M, N, get<0>(Large{}), get<1>(Large{})) > kMxfp4NoBarrierMaxWaves * device.sm_count;
  } else {
    return true;
  }
}

// fp8 block (not INT4 x INT8, which shares its scale kind).
template <class Config>
inline constexpr bool kIsFp8Block =
    Config::scale_kind == ScaleKind::BlockFp8 && !std::is_integral_v<typename Config::Element>;

// fp8 block Normal and dynamic-M launches run the kernel whose 128-row tiles drop the k-loop barrier,
// except over kFp8BlockBarrierMinWork multiply-adds (total rows x N x K) with known rows.
inline constexpr int64_t kFp8BlockBarrierMinWork = 500'000'000'000;
template <class Config>
inline bool fp8_block_kloop_barrier(deepklox::moe::kernel::GreedyKind kind, int N, int K, MoeRowStats const &rows) {
  using deepklox::moe::kernel::GreedyKind;
  if constexpr (kIsFp8Block<Config> && !Config::small_k) {
    if (kind != GreedyKind::Normal && kind != GreedyKind::All) {
      return true;
    }
    return rows.total_rows != kPlanUnknownRows && int64_t(rows.total_rows) * N * K > kFp8BlockBarrierMinWork;
  } else {
    return true;
  }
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

// The policy of an mxfp4 Normal launch on the barrier kernel. At K <= 2048, in place (1) is
// faster than the deferred store when the experts have a partial-M tile or the launch is under 32
// waves of the grid, except at N < 4096 with fewer than 4 full-M tiles per expert, where it runs
// in place with the scales one K-tile ahead (2) instead. SKU1 in the large memory configuration runs 2 at N 2560-3584,
// K 1024. Every other launch, and every small memory launch, keeps the deferred store.
inline constexpr int kMxfp4InPlaceMaxK = 2048;
inline constexpr int kMxfp4InPlaceMinN = 4096;
inline constexpr int kMxfp4InPlaceMinFullTiles = 4;
inline constexpr long kMxfp4InPlaceMaxWaves = 32;
inline constexpr int kMxfp4Variant1ScalesAheadMinN = 2560;
inline constexpr int kMxfp4Variant1ScalesAheadMaxN = 3584;
inline constexpr int kMxfp4Variant1ScalesAheadMinK = 1024;
inline constexpr int kMxfp4Variant1ScalesAheadMaxK = 1024;
template <class Config>
inline int mxfp4_normal_store(int num_experts, int N, int K, int32_t M, MoeDevice const &device) {
  constexpr int large_m = get<0>(typename Config::LargeBucketTile{});
  constexpr int large_n = get<1>(typename Config::LargeBucketTile{});
  if (device.memory_config != MemoryConfig::kLarge) {
    return 0;
  }
  if (variant1_tuning(device.memory_config, device.device_class) && N >= kMxfp4Variant1ScalesAheadMinN &&
      N <= kMxfp4Variant1ScalesAheadMaxN && K >= kMxfp4Variant1ScalesAheadMinK && K <= kMxfp4Variant1ScalesAheadMaxK) {
    return 2;
  }
  const bool partial_m = M % large_m != 0;
  const bool few_full = M < kMxfp4InPlaceMinFullTiles * large_m;
  const int64_t tiles = tile_count(num_experts, M, N, large_m, large_n);
  if (K <= kMxfp4InPlaceMaxK && (N >= kMxfp4InPlaceMinN || !few_full) &&
      (partial_m || tiles < kMxfp4InPlaceMaxWaves * device.sm_count)) {
    return 1;
  }
  return partial_m && few_full ? 2 : 0;
}

// The policy of an mxfp4 Tiny or Mid launch, in the large memory configuration only (the small one keeps the epilogue store).
// The small memory small-M ladder's Tiny kernel is its own case: a one-tile band runs in place with
// the scales ahead, a two-tile band in place without.
inline constexpr int kMxfp4TinyScalesAheadMinK = 4096;
inline constexpr int kMxfp4MidScalesAheadMinN = 384;
inline constexpr int kMxfp4MidInPlaceMinK = 2048;
template <class Config>
inline int mxfp4_tiny_mid_store(GreedyKernel const &kernel, int num_experts, int N, int K, int32_t M) {
  using deepklox::moe::kernel::GreedyKind;
  if constexpr (kHasSmallMemoryLadder<Config>) {
    if (kernel.small_m_ladder) {
      using Tiles = GreedyTilesFor<Config, typename Config::SmallMemoryLadder>;
      const int band_tiles =
          GreedyGridFor<GreedyKind::Tiny, Tiles, Config>(num_experts, N, K, kernel.mid_mask).band_tile(M).m_tiles;
      return band_tiles == 1 ? 2 : 1;
    }
  }
  if (kernel.device.memory_config != MemoryConfig::kLarge) {
    return 0;
  }
  if (kernel.kind == GreedyKind::Mid) {
    constexpr int mid_medium_m = get<0>(typename Config::MidMediumBucketTile{});
    constexpr int mid_n = get<1>(typename Config::MidLargeBucketTile{});
    if (M < mid_medium_m || mid_n >= kMxfp4MidScalesAheadMinN) {
      return 2;
    }
    return M == mid_medium_m && K < kMxfp4MidInPlaceMinK ? 0 : 1;
  }
  if (M <= get<0>(typename Config::TinyExpertSmallBucketTile{})) {
    return 0;
  }
  if constexpr (kHasBigKTinyTile<Config>) {
    return M > get<0>(typename Config::TinyExpertMediumBucketTile{}) ? 1 : 0;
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
inline int mxfp8_store(deepklox::moe::kernel::GreedyKind kind, int num_experts, int N, int K, MoeDevice const &device) {
  using deepklox::moe::kernel::GreedyKind;
  if (!variant1_tuning(device.memory_config, device.device_class)) {
    return 0;
  }
  switch (kind) {
  case GreedyKind::Normal:
    if (K <= kMxfp8Variant1InPlaceMaxK) {
      return 1;
    }
    return num_experts >= kMxfp8Variant1ScalesAheadMinExperts && N >= kMxfp8Variant1ScalesAheadMinN ? 2 : 0;
  case GreedyKind::Mid:  return N >= kMxfp8Variant1MidScalesAheadMinN ? 2 : 0;
  case GreedyKind::Tiny: return K >= kMxfp8Variant1TinyScalesAheadMinK ? 2 : 0;
  default:               return 0;
  }
}

// The one place that sets a no-bias launch's D store policy (MxStorePolicies index). The
// dynamic-M kernel and every dtype without store variants run policy 0.
template <class Config>
inline int store_policy(GreedyKernel const &kernel, int num_experts, int N, int K, int32_t M) {
  using deepklox::moe::kernel::GreedyKind;
  if (kernel.kind == GreedyKind::All) {
    return 0;
  }
  if constexpr (kHasMxfp8StoreVariants<Config>) {
    return mxfp8_store(kernel.kind, num_experts, N, K, kernel.device);
  } else if constexpr (kHasMxfp4Variants<Config>) {
    if (kernel.kind == GreedyKind::Normal) {
      return kernel.kloop_barrier ? mxfp4_normal_store<Config>(num_experts, N, K, M, kernel.device) : 0;
    }
    return mxfp4_tiny_mid_store<Config>(kernel, num_experts, N, K, M);
  } else {
    return 0;
  }
}

// Whether Config compiles its kind kernel (ladder: on its small-memory small-M ladder) for D store
// policy: a non-mx Config compiles only policy 0; mxfp4 and mxfp8 compile every policy
// store_policy can return for that kind on that Config (asserts below). kernel_compiled, below,
// is the one list of a Config's compiled kernels; this function is its store-policy axis.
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
// visit_kernel (moe_launch.hpp) dispatches exactly the kernels this returns true for.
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
  // The tile handout is dynamic-M only.
  if (work_stealing && kind != GreedyKind::All) {
    return false;
  }
  // A no_mid Config (narrow-N, small-K) never runs Tiny or Mid for a uniform M (the
  // static_asserts below prove it for narrow-N; small-K's own runs_normal_expert check
  // proves it for small-K).
  if ((kind == GreedyKind::Mid || kind == GreedyKind::Tiny) && Config::no_mid) {
    return false;
  }
  // The no-k-loop-barrier kernel exists only for mxfp4 Normal and fp8 block Normal and All, never
  // small-K or the ladder, at store policy 0.
  const bool no_barrier_kind =
      kind == GreedyKind::Normal || (kIsFp8Block<Config> && kind == GreedyKind::All);
  if (!kloop_barrier && !((kHasMxfp4Variants<Config> || kIsFp8Block<Config>) &&
                          no_barrier_kind && !ladder && !Config::small_k && store_policy == 0)) {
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
// mxfp8_store returns only policies the selected Config compiles: the small memory ladder and All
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

// The small-K flavor's K range sits entirely below the mxfp4 no-k-loop-barrier kernel's K, so
// kernel_compiled never needs to compile it on the small-K Config.
static_assert(kSmallKMaxK <= kMxfp4NoBarrierMinK, "small-K never runs the mxfp4 no-barrier kernel");

// kernel_compiled's runtime form: maps a GreedyKernel's fields the same way visit_kernel does;
// bias is whether the launch has one (PreparedKernel::bias).
template <class Config>
inline bool kernel_compiled(GreedyKernel const &kernel, bool bias) {
  const bool work_stealing = kernel.schedule.work_stealing && kernel.schedule.tile_counter != nullptr;
  return kernel_compiled<Config>(kernel.kind, kernel.small_m_ladder, kernel.prefetch_distance,
                                 work_stealing, kernel.kloop_barrier, kernel.store_policy,
                                 bias || kernel.gate_up);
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

// The kernel of flavor Config that runs E experts of rows (moe_row_stats) at N, K on device. A
// bias or gate/up launch runs at D store policy 0: policies 1 and 2 store bf16 from the last
// K-tile, with no fp32 epilogue to add the bias or the activation in.
template <class Config>
GreedyKernel select_kernel(int num_experts, int N, int K, MoeRowStats const &rows, MoeDevice device,
                           bool bias = false, bool gate_up = false) {
  GreedyKernel kernel;
  kernel.device = device;
  kernel.mid_mask = mid_mask<Config>(N, K, num_experts, rows, device);
  schedule<Config>(kernel, num_experts, N, K, rows);
  kernel_kind<Config>(kernel, num_experts, N, K, rows);
  kernel.kloop_barrier = mxfp4_kloop_barrier<Config>(kernel.kind, num_experts, N, K, rows.uniform_m, device) &&
                         fp8_block_kloop_barrier<Config>(kernel.kind, N, K, rows);
  kernel.gate_up = gate_up;
  kernel.store_policy = bias || gate_up ? 0 : store_policy<Config>(kernel, num_experts, N, K, rows.uniform_m);
#ifdef MOE_DEBUG_PRINT
  print_mid_mask(N, K, num_experts, kernel.mid_mask);
  if (!g_moe_quiet) {
    std::cerr << "[MoE schedule] " << (kernel.schedule.work_stealing ? "work stealing" : "grid stride")
              << " K=" << K << " sm_count=" << device.sm_count << " prefetch_dist " << kernel.prefetch_distance << "\n";
  }
#endif
  return kernel;
}

// FlavorSelectFn for Config: select_kernel, and whether Config compiles the kernel it picked.
template <class Config, bool GateUp>
bool select_compiled_kernel(int E, int N, int K, MoeRowStats const &rows, MoeDevice const &device, bool bias,
                            GreedyKernel *kernel) {
  *kernel = select_kernel<Config>(E, N, K, rows, device, bias, GateUp);
  return kernel_compiled<Config>(kernel->kind, kernel->small_m_ladder, kernel->prefetch_distance,
                                 kernel->schedule.work_stealing, kernel->kloop_barrier, kernel->store_policy,
                                 bias || GateUp);
}

///////////////////////////////////////////////////////////////////////////////////////////////////
// FLAVOR REGISTRY. Each per-flavor TU in moe_kernels/ registers its Config here at static init
// (CUTLASS_MOE_REGISTER_FLAVOR, moe_kernel_instantiate.hpp); select_flavor() looks the dtype up and
// pick_flavor() picks. The same dtype entry optionally holds a decode prepare fn
// (CUTLASS_MOE_REGISTER_DECODE, moe_launch.hpp; see DECODE GATE / DECODE REGISTRY below), tried
// first by find_decode. Prepare fns are type-erased, so no Config type crosses into the runner.
///////////////////////////////////////////////////////////////////////////////////////////////////

// Per-flavor prepare fn (prepare_kernel<Config>, moe_launch.hpp): builds the arguments of the
// flavor's kernel (no device access), and returns false with *error set on failure. The exact
// Config is baked in at registration: it can't be recovered from the dtype string.
using FlavorPrepareFn = bool (*)(MoeSetup const &setup, const void *vendor_tm,
                                 MoeRowStats const &rows, GreedyKernel const &kernel,
                                 MoePreparedKernel *prepared, std::string *error);

// Per-flavor select fn (select_compiled_kernel<Config, GateUp>): sets *kernel to the flavor's
// kernel for the problem and returns whether that kernel is compiled.
using FlavorSelectFn = bool (*)(int E, int N, int K, MoeRowStats const &rows, MoeDevice const &device,
                                bool bias, GreedyKernel *kernel);

// Decode prepare fn (prepare_decode_kernel<Config>, moe_launch.hpp): same inputs as
// FlavorPrepareFn, minus the error (a decode decline is routine: the flavor path runs the
// problem instead), minus the device-side prepare.
using DecodePrepareFn = bool (*)(MoeSetup const &setup, const void *vendor_tm, MoeRowStats const &rows,
                                 MoeDevice device, MoePreparedKernel *prepared);

struct Flavor {
  FlavorGeom      geom;
  FlavorPrepareFn prepare;
  FlavorSelectFn  select;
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
inline void moe_register_flavor(const char *dtype, FlavorGeom geom, FlavorPrepareFn prepare, FlavorSelectFn select) {
  moe_flavor_registry()[std::string(dtype)].flavors.push_back({geom, prepare, select});
}

// What the flavor rules read about one problem.
struct FlavorProblem {
  std::vector<Flavor> const &flavors;
  std::string_view dtype;
  int E, N, K;
  MoeRowStats const &rows;
  MoeDevice const &device;

  // Index of the first flavor whose geometry satisfies match, or -1.
  template <class Match>
  int find(Match match) const {
    for (size_t i = 0; i < flavors.size(); ++i)
      if (match(flavors[i].geom)) {
        return int(i);
      }
    return -1;
  }
  // Whether flavor i runs the experts as Normal: always under dynamic M or with no flavor (-1).
  bool runs_normal(int i) const {
    auto const runs = i >= 0 ? flavors[i].geom.runs_normal_expert : nullptr;
    return rows.is_dynamic_m || runs == nullptr || runs(rows.uniform_m, N, K, E, device);
  }
  bool rows_known() const { return rows.total_rows != kPlanUnknownRows; }
  bool sku1() const { return device.device_class == DeviceClass::kVariant1; }
};

// The rules: each returns the index of the flavor it takes the problem to, or -1.
inline int rule_whole_n(FlavorProblem const &p) {
  const int i = p.find([](FlavorGeom const &g) { return g.is_whole_n; });
  return i >= 0 && p.rows_known() && want_whole_n(p.dtype, p.E, p.N, p.rows.total_rows, p.sku1()) &&
                 p.runs_normal(i)
             ? i
             : -1;
}

inline int rule_half(FlavorProblem const &p) {
  int i = -1;
  if (want_half_width_128(p.dtype, p.E, p.N, p.K, p.rows.total_rows)) {
    i = p.find([](FlavorGeom const &g) { return g.is_half && g.blk_n == kHalfWidthNarrowBlkN; });
  }
  if (i < 0) {
    i = p.find([](FlavorGeom const &g) { return g.is_half && g.blk_n != kHalfWidthNarrowBlkN; });
  }
  return i >= 0 && p.rows_known() &&
                 want_half_width(p.dtype, p.E, p.N, p.K, p.rows.total_rows, p.sku1(), p.rows.is_dynamic_m) &&
                 p.runs_normal(i)
             ? i
             : -1;
}

inline int rule_small_k(FlavorProblem const &p) {
  const int i = p.find([](FlavorGeom const &g) { return g.is_small_k; });
  if (i < 0) {
    return -1;
  }
  FlavorGeom const &g = p.flavors[i].geom;
  const bool take =
      want_small_k(p.N, p.K, g.blk_m, g.blk_k, p.E, p.rows.is_dynamic_m, p.runs_normal(i), p.rows.total_rows);
  return take ? i : -1;
}

inline bool is_narrow_flavor(FlavorGeom const &g) {
  return !g.is_small_k && !g.is_half && !g.is_whole_n && g.blk_n != kFamilyBlkN;
}

// The narrow flavor's BLK_N for the problem, or 0. They only replace the family's 512-wide Normal
// tile (the family's Tiny and Mid kinds already run 256 wide), so a uniform M the family runs as
// Tiny or Mid keeps the family. fp8 block: 256 wide, except at N >= 2048, K <= 1024 and 64+ rows
// an expert, and over kFp8BlockNarrowMaxWork multiply-adds (total rows x N x K).
inline constexpr int64_t kFp8BlockNarrowMaxWork = 250'000'000'000;
inline int narrow_width(FlavorProblem const &p) {
  if (p.dtype == "fp8_block_moe") {
    const bool known = p.rows_known();
    const bool wide = (p.N >= 2048 && p.K <= 1024 && known && p.rows.total_rows >= int64_t(p.E) * 64) ||
                      (known && p.rows.total_rows * int64_t(p.N) * p.K > kFp8BlockNarrowMaxWork);
    return wide ? 0 : kNarrowUnderfilledN;
  }
  if (!p.runs_normal(p.find([](FlavorGeom const &g) { return g.blk_n == kFamilyBlkN; }))) {
    return 0;
  }
  int widths[8];
  int count = 0;
  for (Flavor const &f : p.flavors)
    if (is_narrow_flavor(f.geom) && count < 8 && std::find(widths, widths + count, f.geom.blk_n) == widths + count) {
      widths[count++] = f.geom.blk_n;
    }
  const int width = pick_narrow_n(p.N, widths, count);
  if (width == 0 && narrow_underfilled(p.dtype, p.N, p.K, p.rows.total_rows, p.device.sm_count)) {
    return kNarrowUnderfilledN;
  }
  return width;
}

inline int rule_narrow(FlavorProblem const &p) {
  const int width = narrow_width(p);
  return width ? p.find([&](FlavorGeom const &g) { return is_narrow_flavor(g) && g.blk_n == width; }) : -1;
}

using FlavorRule = int (*)(FlavorProblem const &);
inline constexpr FlavorRule kFlavorRules[] = {rule_whole_n, rule_half, rule_small_k, rule_narrow};

// The 512-wide family: the mxfp4 BigK variant on a small-work grid, and the mid BLK_N
// (mid_tile_n) when compiled; else the first flavor.
inline int family_flavor(FlavorProblem const &p) {
  const bool bigk = p.dtype == "mxfp4_moe" && want_mxfp4_bigk(p.E, p.N, p.K, p.device.memory_config);
  const int mid_n = mid_tile_n(p.N);
  int i = p.find([&](FlavorGeom const &g) { return g.blk_n == kFamilyBlkN && g.is_bigk == bigk && g.mid_n == mid_n; });
  if (i < 0) {
    i = p.find([&](FlavorGeom const &g) { return g.blk_n == kFamilyBlkN && g.is_bigk == bigk; });
  }
  return std::max(i, 0);
}

// The flavor for this problem, as an index into a non-empty `flavors`, with its kernel in *kernel:
// the first rule's flavor whose kernel is compiled, else the family's (prepare_kernel rejects it
// if not compiled).
inline int pick_flavor(std::vector<Flavor> const &flavors, std::string_view dtype, int E, int N, int K,
                       MoeRowStats const &rows, MoeDevice const &device, bool bias, GreedyKernel *kernel) {
  const FlavorProblem p{flavors, dtype, E, N, K, rows, device};
  for (FlavorRule rule : kFlavorRules) {
    if (const int i = rule(p); i >= 0 && flavors[i].select(E, N, K, rows, device, bias, kernel)) {
      return i;
    }
  }
  const int i = family_flavor(p);
  flavors[i].select(E, N, K, rows, device, bias, kernel);
  return i;
}

// Registry lookup + pick_flavor for `dtype`, this problem shape, device and bias. Returns the
// chosen Flavor with its kernel in *kernel, or nullptr if the dtype has no registered flavors
// (sets *error).
inline const Flavor *select_flavor(const char *dtype, int E, int N, int K, MoeRowStats const &rows,
                                   MoeDevice const &device, bool bias, GreedyKernel *kernel, std::string *error) {
  auto &registry = moe_flavor_registry();
  auto it = registry.find(std::string_view(dtype));
  if (it == registry.end() || it->second.flavors.empty()) {
    if (error) {
      *error = std::string("no registered flavor for dtype '") + dtype + "'";
    }
    return nullptr;
  }
  auto const &flavors = it->second.flavors;
  return &flavors[pick_flavor(flavors, dtype, E, N, K, rows, device, bias, kernel)];
}

///////////////////////////////////////////////////////////////////////////////////////////////////
// 4. DECODE GATE. Whether a launch takes the decode kernel (xe_moe_gemm_decode.hpp,
// moe_launch.hpp) and with which grid, tile width and K split; decided on the host.
///////////////////////////////////////////////////////////////////////////////////////////////////

// The decode dtypes with rules of their own (kDecodeRules). W4A8 (mxfp4 x mxfp8) is kOther.
enum class DecodeDtype { kTensor, kMxfp8, kMxfp4, kFp8Block, kOther };

// One decode dtype's numbers.
struct DecodeRule {
  int long_k_min_tiles;          // DecodeRotateMinKTiles: the long-K grid's minimum K-tile count
  int64_t narrow_max_rows_320;   // DecodeNarrowMaxRows320: direct grid, N in (256, 320]
  int64_t narrow_max_rows_384;   // DecodeNarrowMaxRows384: direct grid, N in (320, 384]
  int64_t narrow_tail_max_rows;  // DecodeNarrowTailMaxRows: direct grid, ragged last tile
  int min_per_core;              // workgroups a core the packed grid keeps over a spilled LLC
  int short_k_max_k;             // the short-K rule's largest K
};
inline constexpr DecodeRule kDecodeRules[] = {
    {32, std::numeric_limits<int64_t>::max(), 80, 0, 1, 1024},   // kTensor
    {16, 160, 80, 0, 1, 384},                                    // kMxfp8
    {16, 0, 0, 320, 1, 1024},                                    // kMxfp4
    {16, 0, 0, 0, 2, 384},                                       // kFp8Block
    {16, 0, 0, 0, 1, 1024},                                      // kOther
};

// A Config's decode facts (decode_traits_for, moe_launch.hpp).
struct MoeDecodeTraits {
  DecodeDtype dtype = DecodeDtype::kOther;
  int k_tile = 0;                // DecodeK: the dtype's tile K
  int b_bits = 0;                // bits of one B element
  bool mx = false;               // MX block scales: one ue8m0 per 32 B elements
  bool long_k_eligible = true;   // the long-K pack rule (block FP8 and INT4 x INT8 skip it)
  constexpr DecodeRule const &rule() const { return kDecodeRules[int(dtype)]; }
  constexpr bool is(DecodeDtype d) const { return dtype == d; }
  // The MX one-tile-a-core grid.
  constexpr bool mx_wide() const { return is(DecodeDtype::kMxfp4) || is(DecodeDtype::kMxfp8); }
};

// One decode launch: tile width, grid kind, prefetch distance, workgroups.
struct MoeDecodeChoice {
  int n = 0;           // kMoeDecodeN or kMoeDecodeNarrowN
  bool direct = false;
  int prefetch = 0;    // K tiles: kMoeDecodePrefetch, kMoeDecodeNarrowPrefetch or kMoeDecodeWidePrefetch
  int64_t grid = 0;
  bool chunked = false;  // direct grid of (kMoeDecodeChunkRows-row chunk, N tile) workgroups
  bool wide = false;  // packed grid of kMoeDecodeWideN tiles, at most kMoeDecodeWideMaxRows rows
  int k_groups = 1;    // subgroup groups splitting the K loop (kMxfp4KSplitGroups)
  bool steal = false;  // packed persistent grid: tiles past the grid from the atomic tile counter
};

inline constexpr int kMoeDecodeN = 256;
inline constexpr int kMoeDecodeNarrowN = kMoeDecodeN / 2;
inline constexpr int kMoeDecodePrefetch = 2;
inline constexpr int kMoeDecodeNarrowPrefetch = 4;   // the half-width tile keeps the full tile's bytes in flight
inline constexpr int kMoeDecodeWidePrefetch = 1;     // the MX one-tile-a-core grid
inline constexpr int kMoeDecodeMinKTiles = 16;
inline constexpr int kMxfp4GenericMaxExperts = 8;
// MXFP4 over many experts and a short K loop: the half-width tile, kMoeDecodeN * 2 / kMoeDecodeNarrowN
// workgroups a core, where the one-workgroup-a-core grid declines.
inline constexpr int kMxfp4ShortKDecodeMinExperts = 256;
inline constexpr int kMxfp4ShortKDecodeMaxKTiles = 4;

// The chunked short-K grid: up to 128 experts and 128 rows, K a multiple of 64 up to 256, or up
// to 768 at 16 rows and 16 x 768 row-K elements.
inline constexpr int kMoeDecodeChunkRows = 32;
inline constexpr int kMoeDecodeChunkSubgroups = 4;
inline constexpr int kMoeDecodeChunkMaxExperts = 128;
inline constexpr int kMoeDecodeChunkMaxK = 256;
inline constexpr int kMoeDecodeChunkMidMaxK = 768;
inline constexpr int64_t kMoeDecodeChunkMidMaxRows = 16;

// MXFP4 at most 32 rows, K a multiple of 128 up to 4 K tiles, N a multiple of 512 and at least 64
// 512-wide tiles: a persistent packed grid of 512-wide tiles, two workgroups a core.
inline constexpr int kMoeDecodeWideN = 512;
inline constexpr int kMoeDecodeWideSubgroups = 16;
inline constexpr int kMoeDecodeWideMaxRows = 32;
inline constexpr int kMoeDecodeWideMaxKTiles = 4;
inline constexpr int64_t kMoeDecodeWideMinTiles = 64;

// MXFP4 K split: at most 16 rows over at most 128 experts, a K loop of 32+ tiles splitting evenly,
// N a multiple of the 128-wide tile up to 1024. Two groups of 8 subgroups each run half the K loop.
inline constexpr int kMxfp4KSplitGroups = 2;
inline constexpr int64_t kMxfp4KSplitMaxRows = 16;
inline constexpr int kMxfp4KSplitMaxExperts = 128;
inline constexpr int kMxfp4KSplitMinKTiles = 32;
inline constexpr int kMxfp4KSplitMaxN = 1024;
// Short K (k <= short_k_max_k) over many experts: the half-width planned tile, when no expert can
// hold more than kDecodeMaxRows rows (max_rows).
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

// One decode launch's sizes: `groups` experts holding `total_rows` rows of an n x k GEMM on `cores`
// Xe cores with an `llc_bytes` LLC.
struct DecodeProblem {
  int groups;
  int64_t total_rows;
  int n, k, cores;
  int64_t llc_bytes;
  int64_t live = 0, k_tiles = 0, n_tiles = 0, weight_bytes = 0;
  bool spills = false;
};

inline DecodeProblem decode_problem(MoeDecodeTraits const &t, int groups, int64_t total_rows, int n, int k, int cores,
                                    int64_t llc_bytes) {
  DecodeProblem p{groups, total_rows, n, k, cores, llc_bytes};
  p.live = std::min<int64_t>(groups, total_rows);
  p.k_tiles = (k + t.k_tile - 1) / t.k_tile;
  p.n_tiles = (n + kMoeDecodeN - 1) / kMoeDecodeN;
  p.weight_bytes = decode_weight_bytes(t, groups, total_rows, n, k);
  p.spills = p.weight_bytes > llc_bytes;
  return p;
}

// The half-width packed grid over the live experts, per_core workgroups a core.
inline MoeDecodeChoice decode_narrow_grid(DecodeProblem const &p, int per_core) {
  const int64_t tiles = p.live * ((p.n + kMoeDecodeNarrowN - 1) / kMoeDecodeNarrowN);
  return MoeDecodeChoice{kMoeDecodeNarrowN, false, kMoeDecodeNarrowPrefetch, decode_workers(p.cores, tiles, per_core)};
}

// mxfp8's chunked direct grid and mxfp4's 512-wide grid.
inline std::optional<MoeDecodeChoice> decode_short_k(MoeDecodeTraits const &t, DecodeProblem const &p) {
  const int n = p.n, k = p.k;
  const int64_t total_rows = p.total_rows;
  if (t.is(DecodeDtype::kMxfp8) && p.groups <= kMoeDecodeChunkMaxExperts && k % 64 == 0 && n % kMoeDecodeN == 0 &&
      total_rows <= kDecodeMaxRows &&
      (k <= kMoeDecodeChunkMaxK || (k <= kMoeDecodeChunkMidMaxK && total_rows <= kMoeDecodeChunkMidMaxRows &&
                                    total_rows * k <= kMoeDecodeChunkMidMaxRows * kMoeDecodeChunkMidMaxK))) {
    // live experts hold at most live + (total_rows - live) / kMoeDecodeChunkRows chunks
    const int64_t slots = p.live + (total_rows - p.live) / kMoeDecodeChunkRows;
    return MoeDecodeChoice{kMoeDecodeN, true, kMoeDecodePrefetch, slots * p.n_tiles, true};
  }
  if (t.is(DecodeDtype::kMxfp4) && total_rows <= kMoeDecodeWideMaxRows && k % t.k_tile == 0 &&
      p.k_tiles <= kMoeDecodeWideMaxKTiles && n % kMoeDecodeWideN == 0 &&
      p.live * (n / kMoeDecodeWideN) >= kMoeDecodeWideMinTiles) {
    return MoeDecodeChoice{kMoeDecodeWideN, false, kMoeDecodePrefetch, 2 * int64_t(p.cores), false, true};
  }
  return std::nullopt;
}

// The mxfp4 K split: the packed grid over the live experts while they are at most an eighth of
// the experts, else the direct grid over all of them. It has no bias epilogue.
inline std::optional<MoeDecodeChoice> decode_k_split(MoeDecodeTraits const &t, DecodeProblem const &p) {
  if (!t.is(DecodeDtype::kMxfp4) || p.total_rows > kMxfp4KSplitMaxRows || p.groups > kMxfp4KSplitMaxExperts ||
      p.k % (kMxfp4KSplitGroups * t.k_tile) != 0 || p.k_tiles < kMxfp4KSplitMinKTiles ||
      p.n % kMoeDecodeNarrowN != 0 || p.n > kMxfp4KSplitMaxN) {
    return std::nullopt;
  }
  const bool packed = 8 * p.live <= p.groups;
  return MoeDecodeChoice{kMoeDecodeNarrowN, !packed, kMoeDecodePrefetch,
                         (packed ? p.live : p.groups) * (p.n / kMoeDecodeNarrowN), false, false, kMxfp4KSplitGroups};
}

// The plan-free grid (is_noplan_decode).
inline MoeDecodeChoice decode_no_plan(MoeDecodeTraits const &t, DecodeProblem const &p) {
  const DecodeRule &r = t.rule();
  const int n = p.n;
  // A long, spilled K loop favors a tighter K-tile pack (fewer tiles grouped together) over
  // doubling it.
  const bool long_spilling_k = t.long_k_eligible && p.k_tiles >= r.long_k_min_tiles && p.spills;
  const int64_t pack_k_tiles =
      !long_spilling_k && t.k_tile >= 64 && p.total_rows >= kNoPlanPackMinRows ? 2 * p.k_tiles : p.k_tiles;
  if (p.groups * p.n_tiles > kNoPlanPackTilesPerKTile * pack_k_tiles) {
    const int tail = n % kMoeDecodeN;
    const int64_t narrow_max_rows = n <= 256   ? 0
                                    : n <= 320 ? r.narrow_max_rows_320
                                    : n <= 384 ? r.narrow_max_rows_384
                                               : 0;
    const bool narrow = (p.total_rows <= r.narrow_tail_max_rows && n > 2 * kMoeDecodeN && tail > 0 &&
                         tail <= kMoeDecodeN / 2) ||
                        p.total_rows <= narrow_max_rows;
    const int tile_n = narrow ? kMoeDecodeNarrowN : kMoeDecodeN;
    return MoeDecodeChoice{tile_n, true, kMoeDecodePrefetch, int64_t(p.groups) * ((n + tile_n - 1) / tile_n)};
  }
  // fp8 block: the half-width tile, twice the workgroups (the 256-wide tile underfills the cores).
  if (t.is(DecodeDtype::kFp8Block)) {
    return MoeDecodeChoice{kMoeDecodeNarrowN, false, kMoeDecodeNarrowPrefetch,
                           p.live * ((n + kMoeDecodeNarrowN - 1) / kMoeDecodeNarrowN)};
  }
  // Heavy tiles, or an expert that may hold many more rows than the rest, over a spilled LLC:
  // one persistent workgroup a core, the tiles past the grid handed out by the tile counter.
  const int64_t packed = p.live * p.n_tiles;
  const bool short_heavy = packed >= int64_t(kNoPlanShortGridMinPerWorker) * p.cores &&
                           packed <= int64_t(kNoPlanShortGridPerWorker) * p.cores &&
                           p.weight_bytes >= kNoPlanHeavyTileBytes * packed;
  const bool heavy_expert = p.total_rows > 64 && p.total_rows > int64_t(p.groups) * 4;
  const bool persistent =
      (short_heavy || heavy_expert) && decode_per_core(p.llc_bytes, p.weight_bytes, kMoeDecodeN) == 1;
  const int64_t grid = persistent ? std::min<int64_t>(p.cores, packed) : packed;
  return MoeDecodeChoice{kMoeDecodeN, false, kMoeDecodePrefetch, grid, false, false, 1, grid < packed};
}

// A dynamic-M launch over kDecodeMaxRows rows whose experts hold at most kDecodeMaxRows rows each
// (MoeRowStats::max_rows): the packed kernel over the live experts' N tiles. mxfp4 / mxfp8 at
// K <= kBoundedDecodeMxNoneMaxK with one workgroup a core and a K loop under kMoeDecodeMinKTiles
// take the half-width tile at short K over many experts, else none.
inline constexpr int kBoundedDecodeMxNoneMaxK = 512;
// Two workgroups a core at K <= this: bf16 / fp16 to 256, fp8 tensor to 512.
inline constexpr int kBoundedDecodeTwoPerCoreMaxK16 = 256;
inline constexpr int kBoundedDecodeTwoPerCoreMaxK8 = 512;
inline std::optional<MoeDecodeChoice> decode_bounded(MoeDecodeTraits const &t, DecodeProblem const &p) {
  const int two_per_core_max_k = t.b_bits == 16            ? kBoundedDecodeTwoPerCoreMaxK16
                                 : !t.mx && t.b_bits == 8 ? kBoundedDecodeTwoPerCoreMaxK8
                                                          : 0;
  const int per_core = std::max({decode_per_core(p.llc_bytes, p.weight_bytes, kMoeDecodeN), t.rule().min_per_core,
                                 p.k <= two_per_core_max_k ? 2 : 1});
  if (!(t.mx_wide() && p.k <= kBoundedDecodeMxNoneMaxK && per_core == 1 && p.k < kMoeDecodeMinKTiles * t.k_tile)) {
    return MoeDecodeChoice{kMoeDecodeN, false, kMoeDecodePrefetch,
                           decode_workers(p.cores, p.live * p.n_tiles, per_core)};
  }
  if (p.k <= t.rule().short_k_max_k && p.groups >= kMoeDecodeShortKMinExperts) {
    return decode_narrow_grid(p, 512 / kMoeDecodeNarrowN);
  }
  return std::nullopt;
}

// At most kDecodeMaxRows rows: the packed grid over the live experts' N tiles.
inline std::optional<MoeDecodeChoice> decode_packed(MoeDecodeTraits const &t, DecodeProblem const &p) {
  const int n = p.n, k = p.k, cores = p.cores;
  const bool mxfp4 = t.is(DecodeDtype::kMxfp4);
  const int64_t tiles = p.live * p.n_tiles;
  // MX: a grid of one full-width tile a core, one K tile of prefetch.
  if (t.mx_wide() && n % kMoeDecodeN == 0 && (mxfp4 || k >= 4096) && p.k_tiles >= t.rule().long_k_min_tiles) {
    const bool fills = mxfp4 ? tiles == cores : 4 * tiles >= 3 * int64_t(cores);
    const bool prefers_heavy_tile_grid =
        tiles == cores && p.spills && p.weight_bytes >= kNoPlanHeavyTileBytes * tiles;
    if (tiles <= cores && fills && !prefers_heavy_tile_grid) {
      return MoeDecodeChoice{kMoeDecodeN, false, kMoeDecodeWidePrefetch, tiles};
    }
  }
  // bf16 / fp8 tensor at K <= 512: two workgroups a core.
  const int per_core = std::max(decode_per_core(p.llc_bytes, p.weight_bytes, kMoeDecodeN),
                                !t.mx && t.b_bits >= 8 && k <= 512 ? 2 : 1);
  // One workgroup a core: the decode tile has to earn the half-empty core with a long enough K loop.
  if (per_core == 1 && k < kMoeDecodeMinKTiles * t.k_tile) {
    if (mxfp4 && p.groups >= kMxfp4ShortKDecodeMinExperts && p.k_tiles <= kMxfp4ShortKDecodeMaxKTiles) {
      return decode_narrow_grid(p, 2 * kMoeDecodeN / kMoeDecodeNarrowN);
    }
    return std::nullopt;
  }
  // Fewer tiles than cores: the half-width tile spreads the same subgroups over twice the cores
  // (weights read once a launch come from DRAM).
  if (tiles < cores) {
    return decode_narrow_grid(p, decode_per_core(p.llc_bytes, p.weight_bytes, kMoeDecodeNarrowN));
  }
  return MoeDecodeChoice{kMoeDecodeN, false, kMoeDecodePrefetch,
                         decode_workers(cores, tiles, std::max(per_core, t.rule().min_per_core))};
}

// The launch for `groups` experts holding `total_rows` rows (`uniform_m`: the same count each) of
// an N x K GEMM on `cores` Xe cores with an `llc_bytes` LLC, or none: the generic kernel runs it.
// `bias`: the launch adds an epilogue bias. `max_rows`: the most rows one expert can hold
// (MoeRowStats::max_rows), -1 when unknown.
inline std::optional<MoeDecodeChoice> moe_decode_choice(MoeDecodeTraits const &t, int groups,
                                                        int64_t total_rows, bool uniform_m, int n, int k,
                                                        int cores, int64_t llc_bytes, bool bias,
                                                        int64_t max_rows = -1) {
  if (total_rows <= 0) {
    return std::nullopt;
  }
  const DecodeProblem p = decode_problem(t, groups, total_rows, n, k, cores, llc_bytes);
  if (auto choice = decode_short_k(t, p)) {
    return choice;
  }
  // Even M only: a K loop shorter than the prefetch, or MXFP4 over few experts, runs faster on the
  // generic kernel. With uneven M the decode kernel skips the empty experts and wins.
  if (uniform_m &&
      (k < kMoeDecodePrefetch * t.k_tile || (t.is(DecodeDtype::kMxfp4) && groups <= kMxfp4GenericMaxExperts))) {
    return std::nullopt;
  }
  if (!bias) {
    if (auto choice = decode_k_split(t, p)) {
      return choice;
    }
  }
  if (is_noplan_decode(total_rows, groups, p.n_tiles, p.k_tiles)) {
    return decode_no_plan(t, p);
  }
  if (total_rows > kDecodeMaxRows) {
    if (uniform_m || max_rows < 0 || max_rows > kDecodeMaxRows) {
      return std::nullopt;
    }
    return decode_bounded(t, p);
  }
  return decode_packed(t, p);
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
