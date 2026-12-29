/***************************************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/

/*! \file
    \brief Instantiates each flavor's kernel Config and kernel types, and registers it into
           the flavor registry (moe_kernel_flavor_select.hpp). */

#pragma once

#include <cute/tensor.hpp>
#include <cute/atom/mma_atom.hpp>
#include "cutlass/numeric_types.h"
#include "cutlass/layout/matrix.h"

#include <type_traits>

#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_setup_inputs.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/collective/greedy_tile_rules.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/collective/moe_mainloop.hpp"   // kMoeBigKBlockK

namespace deepklox::moe {

using namespace cute;

// D store policy for a Config's tiles. Opt in with `using DeferStore = ...`; default is
// MoeDeferStoreOff. The mxfp8 launches pick a policy by shape on SKU1 in the large memory configuration
// (mxfp8_store) and keep policy 0 elsewhere.
//   DeferLarge:  the full-M tile parks its fp32 accumulator for the next tile to store.
//   InPlace:     non-deferring tiles write bf16 in place on their last K-tile.
//   ScalesAhead: tiles prefetch their MX block scales one K-tile ahead.
template <bool DeferLarge, bool InPlace, bool ScalesAhead>
struct MoeStorePolicy {
  static constexpr bool enabled = DeferLarge;
  static constexpr bool peel_first_ktile = DeferLarge;
  static constexpr bool in_place = InPlace;
  static constexpr bool scales_ahead = ScalesAhead;
};
using MoeDeferStoreOff = MoeStorePolicy<false, false, false>;
using MoeDeferStoreOn = MoeStorePolicy<true, false, false>;
// The K-tile-0 peel is MX block-scale only; tensor- and fp32-block-scaled kernels defer without it.
struct MoeDeferStoreNoPeel {
  static constexpr bool enabled = true;
  static constexpr bool peel_first_ktile = false;
  static constexpr bool in_place = false;
  static constexpr bool scales_ahead = false;
};

// fp32 tensor scales (TScale float) store D at each tile's end: no deferred store.
template <ScaleKind Kind, class TScale>
using LowpDeferStore = cute::conditional_t<
    Kind == ScaleKind::Block, MoeDeferStoreOn,
    cute::conditional_t<Kind == ScaleKind::Tensor && cute::is_same_v<TScale, float>, MoeDeferStoreOff,
                        MoeDeferStoreNoPeel>>;

template <class Config, class = void>
struct ConfigDeferStore { using type = MoeDeferStoreOff; };

template <class Config>
struct ConfigDeferStore<Config, cute::void_t<typename Config::DeferStore>> {
  using type = typename Config::DeferStore;
};

template <class Config>
using DeferStoreFor = typename ConfigDeferStore<Config>::type;

///////////////////////////////////////////////////////////////////////////////////////////////////
// GREEDY configs. Each carries the WG-tile variants the on-device greedy split dispatches
// to; the tiny tile shares the same WG thread count. Uniform-M vs dynamic-M is a runtime
// kernel arg, not a config member -- one greedy instantiation per dtype handles both.
///////////////////////////////////////////////////////////////////////////////////////////////////

using SG_4x8 = Layout<Shape<_4, _8, _1>, Stride<_8, _1, _0>>;
// 8 subgroups along M, 4 along N: for M-heavy tiles. Per-SG N (BLK_N / 4) must stay <= 64
// for a TENSOR-scaled dtype (kScaleAlign, collective/moe_dtype_mma.hpp).
using SG_8x4 = Layout<Shape<_8, _4, _1>, Stride<_4, _1, _0>>;
using SG_1x32 = Layout<Shape<_1, cute::Int<32>, _1>, Stride<cute::Int<32>, _1, _0>>;
// 16 subgroups: the half-width flavors (HalfWidthConfig), two workgroups a core.
using SG_4x4 = Layout<Shape<_4, _4, _1>, Stride<_4, _1, _0>>;
// 16 subgroups, 48 columns each on a 384-wide tile: the tensor-scaled whole-N flavor (SG_N <= kScaleAlign).
using SG_2x8 = Layout<Shape<_2, _8, _1>, Stride<_8, _1, _0>>;
using SG_2x16 = Layout<Shape<_2, cute::Int<16>, _1>, Stride<cute::Int<16>, _1, _0>>;
using SG_1x16 = Layout<Shape<_1, cute::Int<16>, _1>, Stride<cute::Int<16>, _1, _0>>;

// Named MoeTile_<M>_<N>_<K> tile shapes. The config below picks all six greedy
// buckets (large/small + the four tiny_expert buckets) from these.
using MoeTile_256_512_32  = Shape<_256, _512, _32>;
using MoeTile_192_512_32  = Shape<cute::Int<192>, _512, _32>;
using MoeTile_128_512_32  = Shape<cute::Int<128>, _512, _32>;
using MoeTile_64_512_32   = Shape<cute::Int<64>, _512, _32>;
using MoeTile_32_512_32   = Shape<cute::Int<32>, _512, _32>;
using MoeTile_16_512_32   = Shape<cute::Int<16>, _512, _32>;
using MoeTile_8_512_32    = Shape<cute::Int<8>, _512, _32>;
using MoeTile_256_512_64  = Shape<_256, _512, _64>;
using MoeTile_192_512_64  = Shape<cute::Int<192>, _512, _64>;
using MoeTile_128_512_64  = Shape<cute::Int<128>, _512, _64>;
using MoeTile_64_512_64   = Shape<cute::Int<64>, _512, _64>;
using MoeTile_32_512_64   = Shape<cute::Int<32>, _512, _64>;
using MoeTile_16_512_64   = Shape<cute::Int<16>, _512, _64>;
using MoeTile_8_512_64    = Shape<cute::Int<8>, _512, _64>;
using MoeTile_256_512_128 = Shape<_256, _512, _128>;
using MoeTile_192_512_128 = Shape<cute::Int<192>, _512, _128>;
using MoeTile_128_512_128 = Shape<cute::Int<128>, _512, _128>;
using MoeTile_64_512_128  = Shape<cute::Int<64>, _512, _128>;
using MoeTile_32_512_128  = Shape<cute::Int<32>, _512, _128>;
using MoeTile_8_512_128   = Shape<cute::Int<8>, _512, _128>;
// mxfp4 BigK tiny-expert tiles: 4-bit is byte-cheap, so a wider K amortizes
// dequant/scale overhead and wins at large K.
using MoeTile_128_512_256 = Shape<cute::Int<128>, _512, cute::Int<deepklox::moe::kernel::kMoeBigKBlockK>>;
using MoeTile_64_512_256  = Shape<cute::Int<64>, _512, cute::Int<deepklox::moe::kernel::kMoeBigKBlockK>>;
using MoeTile_32_512_256  = Shape<cute::Int<32>, _512, cute::Int<deepklox::moe::kernel::kMoeBigKBlockK>>;
using MoeTile_8_512_256   = Shape<cute::Int<8>, _512, cute::Int<deepklox::moe::kernel::kMoeBigKBlockK>>;

// Extra BLK_N tile shapes for the mid-expert kind and tiny-expert buckets; the kernel
// picks BLK_N per expert (tiny/normal at the family width, mid at kMidN).
using MoeTile_256_384_32  = Shape<_256, cute::Int<384>, _32>;
using MoeTile_192_384_32  = Shape<cute::Int<192>, cute::Int<384>, _32>;
using MoeTile_32_384_32   = Shape<cute::Int<32>, cute::Int<384>, _32>;
using MoeTile_8_384_32    = Shape<cute::Int<8>, cute::Int<384>, _32>;
using MoeTile_256_384_64  = Shape<_256, cute::Int<384>, _64>;
using MoeTile_192_384_64  = Shape<cute::Int<192>, cute::Int<384>, _64>;
using MoeTile_256_384_128 = Shape<_256, cute::Int<384>, _128>;
using MoeTile_192_384_128 = Shape<cute::Int<192>, cute::Int<384>, _128>;
using MoeTile_64_384_128  = Shape<cute::Int<64>, cute::Int<384>, _128>;
using MoeTile_32_384_128  = Shape<cute::Int<32>, cute::Int<384>, _128>;
using MoeTile_8_384_128   = Shape<cute::Int<8>, cute::Int<384>, _128>;
// Remaining BLK_N=384 shapes for the narrow-N flavors (NarrowNConfig below): the 32-row
// normal-small bucket and the full tiny ladder {128,64,32,8} per K.
using MoeTile_128_384_32  = Shape<cute::Int<128>, cute::Int<384>, _32>;
using MoeTile_64_384_32   = Shape<cute::Int<64>, cute::Int<384>, _32>;
using MoeTile_128_384_64  = Shape<cute::Int<128>, cute::Int<384>, _64>;
using MoeTile_64_384_64   = Shape<cute::Int<64>, cute::Int<384>, _64>;
using MoeTile_32_384_64   = Shape<cute::Int<32>, cute::Int<384>, _64>;
using MoeTile_8_384_64    = Shape<cute::Int<8>, cute::Int<384>, _64>;
using MoeTile_128_384_128 = Shape<cute::Int<128>, cute::Int<384>, _128>;
// BLK_N=320 shapes (N = 640 = 2 x 320, no padding). 320 = 20 DPAS columns, so only SG_8x4
// tiles it (80 per subgroup = 5 atoms); SG_4x8 gives 40, not a multiple of 16.
using MoeTile_256_320_32 = Shape<_256, cute::Int<320>, _32>;
using MoeTile_192_320_32 = Shape<cute::Int<192>, cute::Int<320>, _32>;
using MoeTile_128_320_32 = Shape<cute::Int<128>, cute::Int<320>, _32>;
using MoeTile_64_320_32 = Shape<cute::Int<64>, cute::Int<320>, _32>;
using MoeTile_32_320_32 = Shape<cute::Int<32>, cute::Int<320>, _32>;
using MoeTile_8_320_32 = Shape<cute::Int<8>, cute::Int<320>, _32>;
using MoeTile_256_320_64 = Shape<_256, cute::Int<320>, _64>;
using MoeTile_192_320_64 = Shape<cute::Int<192>, cute::Int<320>, _64>;
using MoeTile_128_320_64 = Shape<cute::Int<128>, cute::Int<320>, _64>;
using MoeTile_64_320_64 = Shape<cute::Int<64>, cute::Int<320>, _64>;
using MoeTile_32_320_64 = Shape<cute::Int<32>, cute::Int<320>, _64>;
using MoeTile_8_320_64 = Shape<cute::Int<8>, cute::Int<320>, _64>;
using MoeTile_256_320_128 = Shape<_256, cute::Int<320>, _128>;
using MoeTile_192_320_128 = Shape<cute::Int<192>, cute::Int<320>, _128>;
using MoeTile_128_320_128 = Shape<cute::Int<128>, cute::Int<320>, _128>;
using MoeTile_64_320_128 = Shape<cute::Int<64>, cute::Int<320>, _128>;
using MoeTile_32_320_128 = Shape<cute::Int<32>, cute::Int<320>, _128>;
using MoeTile_8_320_128 = Shape<cute::Int<8>, cute::Int<320>, _128>;

// mxfp4 BigK (K=256) tiny-expert tiles for the per-N BLK_N families.
using MoeTile_64_384_256  = Shape<cute::Int<64>, cute::Int<384>, cute::Int<deepklox::moe::kernel::kMoeBigKBlockK>>;
using MoeTile_32_384_256  = Shape<cute::Int<32>, cute::Int<384>, cute::Int<deepklox::moe::kernel::kMoeBigKBlockK>>;
using MoeTile_8_384_256   = Shape<cute::Int<8>, cute::Int<384>, cute::Int<deepklox::moe::kernel::kMoeBigKBlockK>>;

// Enlarged LARGE M-bucket for the narrow-N family: as BLK_N drops, grow the large
// M-bucket to hold tile area ~constant. LARGE M need not be a power of two; the
// greedy split uses div/mul (collective/greedy_tile_rules.hpp).
using MoeTile_320_384_32  = Shape<cute::Int<320>, cute::Int<384>, _32>;
using MoeTile_320_384_64  = Shape<cute::Int<320>, cute::Int<384>, _64>;
using MoeTile_320_384_128 = Shape<cute::Int<320>, cute::Int<384>, _128>;

// MID-expert tiles: a mid expert (M/e in the mid window; see classify_expert) runs a greedy
// split over the mid M-buckets at BLK_N=kMidN, with its own N-divmod inside the greedy
// kernel. These are fallback shapes; the compiled configs pass the mid tiles explicitly.
using MoeTile_320_256_32  = Shape<cute::Int<320>, cute::Int<256>, _32>;
using MoeTile_256_256_32  = Shape<_256,            cute::Int<256>, _32>;
using MoeTile_192_256_32  = Shape<cute::Int<192>, cute::Int<256>, _32>;
using MoeTile_320_256_64  = Shape<cute::Int<320>, cute::Int<256>, _64>;
using MoeTile_256_256_64  = Shape<_256,            cute::Int<256>, _64>;
using MoeTile_192_256_64  = Shape<cute::Int<192>, cute::Int<256>, _64>;
using MoeTile_320_256_128 = Shape<cute::Int<320>, cute::Int<256>, _128>;
using MoeTile_256_256_128 = Shape<_256,            cute::Int<256>, _128>;
using MoeTile_192_256_128 = Shape<cute::Int<192>, cute::Int<256>, _128>;
using MoeTile_256_128_128 = Shape<_256,            cute::Int<128>, _128>;
using MoeTile_192_128_128 = Shape<cute::Int<192>, cute::Int<128>, _128>;
using MoeTile_128_128_128 = Shape<cute::Int<128>, cute::Int<128>, _128>;
using MoeTile_64_128_128  = Shape<cute::Int<64>,  cute::Int<128>, _128>;
using MoeTile_32_128_128  = Shape<cute::Int<32>,  cute::Int<128>, _128>;
using MoeTile_8_128_128   = Shape<cute::Int<8>,   cute::Int<128>, _128>;

// TINY-expert tiles, M-ladder {128,64,32,8}, SG_4x8. BLK_N is per-dtype: bf16, mxfp8, mxfp4
// base and fp8-tensor tile tiny at BLK_N=256 (per-SG N = 32); mxfp4 BigK and fp8-block tile
// tiny at BLK_N=512 (per-SG N = 64). The kernel's per-kind N-grid (kTinyN / n_tiles_tiny)
// follows each config's tiny tile, so both widths grid N correctly in the one kernel.
using MoeTile_128_256_32  = Shape<cute::Int<128>, cute::Int<256>, _32>;
using MoeTile_64_256_32   = Shape<cute::Int<64>,  cute::Int<256>, _32>;
using MoeTile_32_256_32   = Shape<cute::Int<32>,  cute::Int<256>, _32>;
using MoeTile_8_256_32    = Shape<cute::Int<8>,   cute::Int<256>, _32>;
using MoeTile_16_256_32   = Shape<cute::Int<16>,  cute::Int<256>, _32>;
using MoeTile_128_256_64  = Shape<cute::Int<128>, cute::Int<256>, _64>;
using MoeTile_96_256_64   = Shape<cute::Int<96>,  cute::Int<256>, _64>;
using MoeTile_96_384_32   = Shape<cute::Int<96>,  cute::Int<384>, _32>;
using MoeTile_96_384_64   = Shape<cute::Int<96>,  cute::Int<384>, _64>;
using MoeTile_64_256_64   = Shape<cute::Int<64>,  cute::Int<256>, _64>;
using MoeTile_32_256_64   = Shape<cute::Int<32>,  cute::Int<256>, _64>;
using MoeTile_8_256_64    = Shape<cute::Int<8>,   cute::Int<256>, _64>;
using MoeTile_16_256_64   = Shape<cute::Int<16>,  cute::Int<256>, _64>;
using MoeTile_128_256_128 = Shape<cute::Int<128>, cute::Int<256>, _128>;
using MoeTile_96_256_128  = Shape<cute::Int<96>,  cute::Int<256>, _128>;
using MoeTile_64_256_128  = Shape<cute::Int<64>,  cute::Int<256>, _128>;
using MoeTile_32_256_128  = Shape<cute::Int<32>,  cute::Int<256>, _128>;
using MoeTile_8_256_128   = Shape<cute::Int<8>,   cute::Int<256>, _128>;
// mxfp4 BigK (K=256) tiny-expert tiles at BLK_N=256.
using MoeTile_128_256_256 = Shape<cute::Int<128>, cute::Int<256>, cute::Int<deepklox::moe::kernel::kMoeBigKBlockK>>;
using MoeTile_64_256_256  = Shape<cute::Int<64>,  cute::Int<256>, cute::Int<deepklox::moe::kernel::kMoeBigKBlockK>>;
using MoeTile_32_256_256  = Shape<cute::Int<32>,  cute::Int<256>, cute::Int<deepklox::moe::kernel::kMoeBigKBlockK>>;
using MoeTile_8_256_256   = Shape<cute::Int<8>,   cute::Int<256>, cute::Int<deepklox::moe::kernel::kMoeBigKBlockK>>;

// Small-M bands of a greedy config (deepklox::moe::kernel::GreedyGrid::band_tile): an expert with M between
// the previous band's top and this band's top runs ceil(M / bucket M) tiles of the band's
// tiny bucket. A launch of at most FewExpertsMax experts uses FewExpertsSlot's bucket
// instead. The last band's top is the tiny cut; tops ascend.
enum class GreedyTinySlot : int { kTiny = 0, kSmall = 1, kMedium = 2, kLarge = 3, kHuge = 4 };
template <int32_t TopM, GreedyTinySlot Slot, GreedyTinySlot FewExpertsSlot = Slot,
          int32_t FewExpertsMax = 0>
struct GreedyBand {
  static constexpr int32_t top_m = TopM;
  static constexpr int slot = static_cast<int>(Slot);
  static constexpr int few_experts_slot = static_cast<int>(FewExpertsSlot);
  static constexpr int32_t few_experts_max = FewExpertsMax;
};
template <class... Bands>
struct GreedySmallMBands {
  static constexpr int count = sizeof...(Bands);
  static constexpr int32_t top_m[] = {Bands::top_m...};
  static constexpr int slot[] = {Bands::slot...};
  static constexpr int few_experts_slot[] = {Bands::few_experts_slot...};
  static constexpr int32_t few_experts_max[] = {Bands::few_experts_max...};
  static constexpr int32_t tiny_max = top_m[count - 1];   // the tiny cut
};
// The one-tile tiny schedule: each tiny bucket covers M up to its own height.
template <class TTiny, class TSmall, class TMedium, class TLarge>
using GreedyOneTileBands = GreedySmallMBands<
    GreedyBand<decltype(cute::get<0>(TTiny{}))::value, GreedyTinySlot::kTiny>,
    GreedyBand<decltype(cute::get<0>(TSmall{}))::value, GreedyTinySlot::kSmall>,
    GreedyBand<decltype(cute::get<0>(TMedium{}))::value, GreedyTinySlot::kMedium>,
    GreedyBand<decltype(cute::get<0>(TLarge{}))::value, GreedyTinySlot::kLarge>>;

// Six greedy M-buckets: large/small for normal experts, and the four tiny_expert buckets
// for the tiny-expert single-tile schedule. tiny_expert uses SG_1x32 so all six MMAs
// share one workgroup thread count.
template <class TLarge, class TMedium, class TSmall, class TSG,
          class TTinyExpertLarge = MoeTile_128_512_32,
          class TTinyExpertMedium = MoeTile_64_512_32,
          class TTinyExpertSmall = MoeTile_32_512_32,
          class TTinyExpertTiny = MoeTile_8_512_32,
          class TTinySG = SG_1x32,
          class TMidLarge = MoeTile_320_256_32,
          class TMidMedium = MoeTile_256_256_32,
          class TMidSmall = MoeTile_192_256_32>
struct Bf16GreedyConfig {
  using Element = cutlass::bfloat16_t;
  using ElementScale = void;
  using ElementOutput = cutlass::bfloat16_t;
  using LargeBucketTile = TLarge;
  using MediumBucketTile = TMedium;
  using SmallBucketTile = TSmall;
  using TinyExpertLargeBucketTile  = TTinyExpertLarge;
  using TinyExpertMediumBucketTile = TTinyExpertMedium;
  using TinyExpertSmallBucketTile  = TTinyExpertSmall;
  using TinyExpertTinyBucketTile   = TTinyExpertTiny;
  using MidLargeBucketTile  = TMidLarge;   // mid-expert greedy buckets (at BLK_N=kMidN)
  using MidMediumBucketTile = TMidMedium;
  using MidSmallBucketTile  = TMidSmall;
  using SGLayout = TSG;
  using MidSGLayout = TSG;   // the mid buckets' (GateUpQuantConfig overrides it)
  using TinyExpertHugeBucketTile = TTinyExpertLarge;   // no huge band by default
  using TinyExpertHugeSGLayout   = TTinySG;   // one SG layout per tiny bucket
  using TinyExpertLargeSGLayout  = TTinySG;
  using TinyExpertMediumSGLayout = TTinySG;
  using TinyExpertSmallSGLayout  = TTinySG;
  using TinyExpertTinySGLayout   = TTinySG;
  using SmallMBands = GreedyOneTileBands<TTinyExpertTiny, TTinyExpertSmall, TTinyExpertMedium,
                                         TTinyExpertLarge>;
  using LayoutA = cutlass::layout::RowMajor;
  using LayoutB = cutlass::layout::RowMajor;
  using LayoutD = cutlass::layout::RowMajor;
  static constexpr int group_k = 0;
  static constexpr int group_n = 0;
  static constexpr ScaleKind scale_kind = ScaleKind::Plain;
  static constexpr bool no_mid = false;                     // NarrowNConfig: no Mid kind at all
  static constexpr bool small_k = false;                    // SmallKConfig: the small-K flavor
  static constexpr bool half_width = false;                 // HalfWidthConfig: two workgroups a core
  static constexpr bool whole_n = false;                    // WholeNConfig: one 384-wide N tile
  static constexpr bool uniform_only = false;               // UniformMConfig: hinted uniform M only
  static constexpr bool dynamic_only = false;               // DynamicMConfig: dynamic M only
};

template <class TElement, class TScale, int GroupK, int GroupN,
          ScaleKind Kind, class TLarge, class TMedium, class TSmall, class TSG,
          class TTinyExpertLarge, class TTinyExpertMedium,
          class TTinyExpertSmall, class TTinyExpertTiny,
          class TTinySG,
          class TMidLarge, class TMidMedium, class TMidSmall,
          class TOut = cutlass::bfloat16_t>
struct LowpGreedyConfig {
  using Element = TElement;
  using ElementScale = TScale;
  using ElementOutput = TOut;
  using LargeBucketTile = TLarge;
  using MediumBucketTile = TMedium;
  using SmallBucketTile = TSmall;
  using TinyExpertLargeBucketTile  = TTinyExpertLarge;
  using TinyExpertMediumBucketTile = TTinyExpertMedium;
  using TinyExpertSmallBucketTile  = TTinyExpertSmall;
  using TinyExpertTinyBucketTile   = TTinyExpertTiny;
  using MidLargeBucketTile  = TMidLarge;   // mid-expert greedy buckets (at BLK_N=kMidN)
  using MidMediumBucketTile = TMidMedium;
  using MidSmallBucketTile  = TMidSmall;
  using SGLayout = TSG;
  using MidSGLayout = TSG;   // the mid buckets' (GateUpQuantConfig overrides it)
  using TinyExpertHugeBucketTile = TTinyExpertLarge;   // no huge band by default
  using TinyExpertHugeSGLayout   = TTinySG;   // one SG layout per tiny bucket
  using TinyExpertLargeSGLayout  = TTinySG;
  using TinyExpertMediumSGLayout = TTinySG;
  using TinyExpertSmallSGLayout  = TTinySG;
  using TinyExpertTinySGLayout   = TTinySG;
  using SmallMBands = GreedyOneTileBands<TTinyExpertTiny, TTinyExpertSmall, TTinyExpertMedium,
                                         TTinyExpertLarge>;
  using LayoutA = cutlass::layout::RowMajor;
  using LayoutB = cutlass::layout::RowMajor;   // mxfp4 unprepacked overrides to ColumnMajor
  using LayoutD = cutlass::layout::RowMajor;
  static constexpr int group_k = GroupK;
  static constexpr int group_n = GroupN;
  static constexpr ScaleKind scale_kind = Kind;
  static constexpr bool no_mid = false;                     // NarrowNConfig: no Mid kind at all
  static constexpr bool small_k = false;                    // SmallKConfig: the small-K flavor
  static constexpr bool half_width = false;                 // HalfWidthConfig: two workgroups a core
  static constexpr bool whole_n = false;                    // WholeNConfig: one 384-wide N tile
  static constexpr bool uniform_only = false;               // UniformMConfig: hinted uniform M only
  static constexpr bool dynamic_only = false;               // DynamicMConfig: dynamic M only
  using DeferStore = LowpDeferStore<Kind, TScale>;
};

template <class TElement, class TScale, int GroupK, int GroupN,
          ScaleKind Kind, class TLarge, class TMedium, class TSmall, class TSG,
          class TTinyExpertLarge, class TTinyExpertMedium,
          class TTinyExpertSmall, class TTinyExpertTiny,
          class TTinySG,
          class TMidLarge, class TMidMedium, class TMidSmall,
          class TOut = cutlass::bfloat16_t>
struct MxFp4GreedyConfig
    : LowpGreedyConfig<TElement, TScale, GroupK, GroupN, Kind, TLarge,
                       TMedium, TSmall, TSG, TTinyExpertLarge, TTinyExpertMedium,
                       TTinyExpertSmall, TTinyExpertTiny, TTinySG,
                       TMidLarge, TMidMedium, TMidSmall, TOut> {
  // Prepacked: N-contiguous (RRR) like every dtype. Unprepacked: K-contiguous (RCR).
  using LayoutB = cute::conditional_t<bool(MOE_PREPACKED_B_LOAD_MXFP4), cutlass::layout::RowMajor,
                                      cutlass::layout::ColumnMajor>;
  using DeferStore = MoeDeferStoreOn;
};

// W4A8: 8-bit activations (Element) x 4-bit weights (ElementB): mxfp8 x mxfp4 (e4m3 x
// e2m1, UE8M0 scales per 32 K) or INT8 x INT4 (int8 x s4, see Int4Int8Greedy). The kernel
// converts the 4-bit B to the 8-bit DPAS operand in registers.
template <class TElement, class TElementB, class TScale, int GroupK, int GroupN,
          ScaleKind Kind, class TLarge, class TMedium, class TSmall, class TSG,
          class TTinyExpertLarge, class TTinyExpertMedium,
          class TTinyExpertSmall, class TTinyExpertTiny,
          class TTinySG,
          class TMidLarge, class TMidMedium, class TMidSmall,
          class TOut = cutlass::bfloat16_t>
struct W4A8GreedyConfig
    : LowpGreedyConfig<TElement, TScale, GroupK, GroupN, Kind, TLarge,
                       TMedium, TSmall, TSG, TTinyExpertLarge, TTinyExpertMedium,
                       TTinyExpertSmall, TTinyExpertTiny, TTinySG,
                       TMidLarge, TMidMedium, TMidSmall, TOut> {
  using ElementB = TElementB;
  using DeferStore = MoeDeferStoreOff;   // the converted-B rescale runs before the store
  // The 4-bit B follows mxfp4: prepacked N-contiguous (RRR), unprepacked K-contiguous (RCR).
  using LayoutB = cute::conditional_t<bool(MOE_PREPACKED_B_LOAD_MXFP4), cutlass::layout::RowMajor,
                                      cutlass::layout::ColumnMajor>;
};

// Small-M ladders: tiny tiles and bands for a uniform-M Tiny kernel on a small-memory device
// (select_kernel), each its base config with the tiny tiles overridden. Large-memory and
// dynamic-M use the base config's one-tile schedule instead.

// mxfp8 small-memory small-M ladder: M <= 8 one 8x256, <= 32 one 32x256, <= 64 one 128x256,
// <= 128 one 256x256, <= 192 two 96x256, <= 256 two 128x256 (128/256 tiles on SG_8x4).
// The tiny cut moves to 256, so mxfp8 runs no mid tiles at M <= 256.
template <class Base>
struct MxFp8SmallMemoryLadder : Base {
  using TinyExpertMediumBucketTile = MoeTile_96_256_64;
  using TinyExpertLargeBucketTile  = MoeTile_128_256_64;
  using TinyExpertLargeSGLayout    = SG_8x4;
  using TinyExpertHugeBucketTile   = MoeTile_256_256_64;
  using TinyExpertHugeSGLayout     = SG_8x4;
  using SmallMBands = GreedySmallMBands<GreedyBand<8, GreedyTinySlot::kTiny>,
                                        GreedyBand<32, GreedyTinySlot::kSmall>,
                                        GreedyBand<64, GreedyTinySlot::kLarge>,
                                        GreedyBand<128, GreedyTinySlot::kHuge>,
                                        GreedyBand<192, GreedyTinySlot::kMedium>,
                                        GreedyBand<256, GreedyTinySlot::kLarge>>;
};

// mxfp4 small-memory small-M ladder on the base (N256 K128) tiny tiles: M <= 8 one 8x256,
// <= 32 one 32x256, <= 64 one 128x256, <= 96 one 256x256, <= 128 two 64x256, <= 256 two
// 128x256 (64/128/256 tiles on SG_8x4). A launch of at most 16 experts runs M 65..128 as
// one 128x256 instead. The BigK configs keep the one-tile schedule.
template <class Base>
struct MxFp4SmallMemoryLadder : Base {
  using TinyExpertMediumSGLayout = SG_8x4;
  using TinyExpertLargeSGLayout  = SG_8x4;
  using TinyExpertHugeBucketTile = MoeTile_256_256_128;
  using TinyExpertHugeSGLayout   = SG_8x4;
  using SmallMBands = GreedySmallMBands<GreedyBand<8, GreedyTinySlot::kTiny>,
                                        GreedyBand<32, GreedyTinySlot::kSmall>,
                                        GreedyBand<64, GreedyTinySlot::kLarge>,
                                        GreedyBand<96, GreedyTinySlot::kHuge,
                                                   GreedyTinySlot::kLarge, 16>,
                                        GreedyBand<128, GreedyTinySlot::kMedium,
                                                   GreedyTinySlot::kLarge, 16>,
                                        GreedyBand<256, GreedyTinySlot::kLarge>>;
};

// A greedy config whose uniform-M Tiny kernel runs Ladder on a small-memory device. Every other
// kernel of it is Base's, compiled once.
template <class Base, template <class> class Ladder>
struct GreedyWithSmallMemoryLadder : Base {
  using SmallMemoryLadder = Ladder<Base>;
};

// The tiny-expert buckets' subgroup layouts: TinySG on the smallest bucket, TallSG on the others.
template <class Base, class TinySG, class TallSG>
struct TinyBucketSG : Base {
  using TinyExpertHugeSGLayout   = TallSG;
  using TinyExpertLargeSGLayout  = TallSG;
  using TinyExpertMediumSGLayout = TallSG;
  using TinyExpertSmallSGLayout  = TallSG;
  using TinyExpertTinySGLayout   = TinySG;
};

// Runs only hinted uniform M; family_flavor picks it over the family for a uniform M.
template <class Base>
struct UniformMConfig : Base {
  static constexpr bool uniform_only = true;
};

// Runs only dynamic M: the family of a dtype that has a UniformMConfig flavor.
template <class Base>
struct DynamicMConfig : Base {
  static constexpr bool dynamic_only = true;
};

// ONE greedy config per dtype (uniform-M vs dynamic-M is a runtime kernel arg). mxfp4
// keeps two configs differing by tiny-expert TILE (base + BigK), not by M-mode. Tile args
// in order: large_bucket, medium_bucket, small_bucket, SG, the four tiny_expert buckets
// (large..tiny), TINY_SG, then the 3 MID buckets (large/medium/small M) at this dtype's K.
using Bf16Greedy      = TinyBucketSG<Bf16GreedyConfig<MoeTile_256_512_32, MoeTile_192_512_32, MoeTile_192_512_32, SG_4x8, MoeTile_128_512_32, MoeTile_64_512_32, MoeTile_32_512_32, MoeTile_16_512_32, SG_4x8, MoeTile_320_256_32, MoeTile_256_256_32, MoeTile_192_256_32>, SG_2x16, SG_4x8>;
using MxFp8Greedy = GreedyWithSmallMemoryLadder<TinyBucketSG<LowpGreedyConfig<cutlass::float_e4m3_t, cutlass::float_ue8m0_t, 32, 1, ScaleKind::Block, MoeTile_256_512_64, MoeTile_192_512_64, MoeTile_192_512_64, SG_4x8, MoeTile_128_256_64, MoeTile_64_256_64, MoeTile_32_256_64, MoeTile_16_256_64, SG_4x8, MoeTile_320_256_64, MoeTile_256_256_64, MoeTile_192_256_64>, SG_2x16, SG_4x8>, MxFp8SmallMemoryLadder>;
using MxFp4Greedy = MxFp4GreedyConfig<cutlass::float_e2m1_t, cutlass::float_ue8m0_t, 32, 1, ScaleKind::Block, MoeTile_256_512_128, MoeTile_192_512_128, MoeTile_192_512_128, SG_4x8, MoeTile_128_512_128, MoeTile_64_512_128, MoeTile_32_512_128, MoeTile_8_512_128, SG_1x32, MoeTile_320_256_128, MoeTile_256_256_128, MoeTile_192_256_128>;
// mxfp4 BigK variant: identical to MxFp4Greedy except the tiny-expert tiles use the
// wider-K MoeTile_*_512_256 shapes. Host selects this for mxfp4 at large K (K>1536);
// base above for small K. Mid tiles are the same as base (mid isn't tiny).
using MxFp4GreedyBigK = MxFp4GreedyConfig<cutlass::float_e2m1_t, cutlass::float_ue8m0_t, 32, 1, ScaleKind::Block, MoeTile_256_512_128, MoeTile_192_512_128, MoeTile_192_512_128, SG_4x8, MoeTile_128_512_256, MoeTile_64_512_256, MoeTile_32_512_256, MoeTile_8_512_256, SG_4x8, MoeTile_320_256_128, MoeTile_256_256_128, MoeTile_192_256_128>;
// W4A8 on the mxfp8 tile family. BLK_K=64 is also one whole 4-bit DPAS atom of B.
using MxFp4MxFp8Greedy = W4A8GreedyConfig<cutlass::float_e4m3_t, cutlass::float_e2m1_t, cutlass::float_ue8m0_t, 32, 1, ScaleKind::Block, MoeTile_256_512_64, MoeTile_192_512_64, MoeTile_192_512_64, SG_4x8, MoeTile_128_512_64, MoeTile_64_512_64, MoeTile_32_512_64, MoeTile_8_512_64, SG_4x8, MoeTile_320_256_64, MoeTile_256_256_64, MoeTile_192_256_64>;
// INT4 x INT8 (s4 weights, int8 activations) on mxfp4 x mxfp8's tiles, with fp32 scales
// per token on A ([M]) and per expert and channel on B ([E, N]): the BlockFp8 surface with
// group_n 1 and one K group (kInt4Int8ScaleGroupK covers every K). Both scales are constant
// along K, so the kernel applies them once to the finished int32 accumulator (int8 DPAS).
using Int4Int8Greedy = W4A8GreedyConfig<int8_t, cutlass::int4b_t, float, kInt4Int8ScaleGroupK, 1, ScaleKind::BlockFp8, MoeTile_256_512_64, MoeTile_192_512_64, MoeTile_192_512_64, SG_4x8, MoeTile_128_512_64, MoeTile_64_512_64, MoeTile_32_512_64, MoeTile_8_512_64, SG_4x8, MoeTile_320_256_64, MoeTile_256_256_64, MoeTile_192_256_64>;
using Fp8TensorGreedy = TinyBucketSG<LowpGreedyConfig<cutlass::float_e4m3_t, cutlass::float_ue8m0_t, 0, 0, ScaleKind::Tensor, MoeTile_256_512_64, MoeTile_192_512_64, MoeTile_192_512_64, SG_4x8, MoeTile_128_512_64, MoeTile_64_512_64, MoeTile_32_512_64, MoeTile_16_512_64, SG_4x8, MoeTile_320_256_64, MoeTile_256_256_64, MoeTile_192_256_64>, SG_1x32, SG_1x32>;
// fp32 tensor scales: one fp32 A scalar times an fp32 B scale per expert, plain DPAS
// (TensorFp32Mma).
template <class TScale = cutlass::float_ue8m0_t>
using Fp8TensorGreedyT = LowpGreedyConfig<cutlass::float_e4m3_t, TScale, 0, 0, ScaleKind::Tensor, MoeTile_256_512_64, MoeTile_192_512_64, MoeTile_192_512_64, SG_4x8, MoeTile_128_256_64, MoeTile_64_256_64, MoeTile_32_256_64, MoeTile_8_256_64, SG_4x8, MoeTile_320_256_64, MoeTile_256_256_64, MoeTile_192_256_64>;
using Fp8TensorFp32Greedy = Fp8TensorGreedyT<float>;
// FP8 with BLOCK scales on a [kFp8BlockScaleN x kFp8BlockScaleK] grid (DeepSeek-style `weight_block_size: [128, 128]`).
// ElementScale is FLOAT, the standard CUTLASS blockwise convention; the scale is applied
// in software after a plain DPAS, not via the BDPAS ue8m0 operand.
//
// Tiles are reused from the fp8 tensor family to keep SG_N | 128 in every bucket, which
// the software scale fold needs: normal/tiny SG_4x8 @ BLK_N=512 -> SG_N=64, mid SG_4x8 @
// BLK_N=256 -> SG_N=32. There is deliberately no Mid384 sibling: BLK_N=384 / 8 = SG_N=48
// does not divide 128, so the per-subgroup B scale would not be a single scalar.
//
// The halving comes out of BLK_M, not BLK_N; GreedyGrid sizes each kind's own N-tile grid
// independently (collective/greedy_tile_rules.hpp).
template <class TScale = float, int GroupK = kFp8BlockScaleK, int GroupN = kFp8BlockScaleN>
using Fp8BlockGreedyT = TinyBucketSG<LowpGreedyConfig<cutlass::float_e4m3_t, TScale, GroupK, GroupN, ScaleKind::BlockFp8, MoeTile_128_512_64, MoeTile_64_512_64, MoeTile_32_512_64, SG_4x8, MoeTile_128_512_64, MoeTile_64_512_64, MoeTile_32_512_64, MoeTile_8_512_64, SG_4x8, MoeTile_256_256_64, MoeTile_192_256_64, MoeTile_192_256_64>, SG_1x32, SG_2x16>;

// The single compiled fp8_block device config: FP32 scale on the square 128x128 grid
// (Fp8BlockGreedyT<float, 128, 128>). Its host twin Fp8BlockE4m3Config (moe_setup_inputs.hpp)
// must match or the packed scale surface and the kernel's strides silently disagree
// (static_assert'd below).
using Fp8BlockGreedy = Fp8BlockGreedyT<float>;

// Mid-384 variants: identical to the base configs except the mid-expert buckets tile the
// wider BLK_N=384. The host selects these for GEMM-N that divides evenly by 384
// (N∈{1536,3072}); the base (mid BLK_N=256) serves every other N.
using Bf16Greedy384      = TinyBucketSG<Bf16GreedyConfig<MoeTile_256_512_32, MoeTile_192_512_32, MoeTile_192_512_32, SG_4x8, MoeTile_128_512_32, MoeTile_64_512_32, MoeTile_32_512_32, MoeTile_16_512_32, SG_4x8, MoeTile_320_384_32, MoeTile_256_384_32, MoeTile_192_384_32>, SG_2x16, SG_4x8>;
using MxFp8Greedy384 = GreedyWithSmallMemoryLadder<TinyBucketSG<LowpGreedyConfig<cutlass::float_e4m3_t, cutlass::float_ue8m0_t, 32, 1, ScaleKind::Block, MoeTile_256_512_64, MoeTile_192_512_64, MoeTile_192_512_64, SG_4x8, MoeTile_128_256_64, MoeTile_64_256_64, MoeTile_32_256_64, MoeTile_16_256_64, SG_4x8, MoeTile_320_384_64, MoeTile_256_384_64, MoeTile_192_384_64>, SG_2x16, SG_4x8>, MxFp8SmallMemoryLadder>;
using MxFp4Greedy384 = MxFp4GreedyConfig<cutlass::float_e2m1_t, cutlass::float_ue8m0_t, 32, 1, ScaleKind::Block, MoeTile_256_512_128, MoeTile_192_512_128, MoeTile_192_512_128, SG_4x8, MoeTile_128_512_128, MoeTile_64_512_128, MoeTile_32_512_128, MoeTile_8_512_128, SG_1x32, MoeTile_320_384_128, MoeTile_256_384_128, MoeTile_192_384_128>;
using MxFp4GreedyBigK384 = MxFp4GreedyConfig<cutlass::float_e2m1_t, cutlass::float_ue8m0_t, 32, 1, ScaleKind::Block, MoeTile_256_512_128, MoeTile_192_512_128, MoeTile_192_512_128, SG_4x8, MoeTile_128_512_256, MoeTile_64_512_256, MoeTile_32_512_256, MoeTile_8_512_256, SG_4x8, MoeTile_320_384_128, MoeTile_256_384_128, MoeTile_192_384_128>;
using Fp8TensorGreedy384 = TinyBucketSG<LowpGreedyConfig<cutlass::float_e4m3_t, cutlass::float_ue8m0_t, 0, 0, ScaleKind::Tensor, MoeTile_256_512_64, MoeTile_192_512_64, MoeTile_192_512_64, SG_4x8, MoeTile_128_512_64, MoeTile_64_512_64, MoeTile_32_512_64, MoeTile_16_512_64, SG_4x8, MoeTile_320_384_64, MoeTile_256_384_64, MoeTile_192_384_64>, SG_2x16, SG_4x8>;
template <class TScale = cutlass::float_ue8m0_t>
using Fp8TensorGreedy384T = LowpGreedyConfig<cutlass::float_e4m3_t, TScale, 0, 0, ScaleKind::Tensor, MoeTile_256_512_64, MoeTile_192_512_64, MoeTile_192_512_64, SG_4x8, MoeTile_128_256_64, MoeTile_64_256_64, MoeTile_32_256_64, MoeTile_8_256_64, SG_4x8, MoeTile_320_384_64, MoeTile_256_384_64, MoeTile_192_384_64>;

// Greedy config aliases. Per dtype the base family tiles mid at BLK_N=256; a Mid384
// sibling tiles mid at BLK_N=384 (host selects it for N∈{1536,3072}). TINY + NORMAL
// always tile at the family width; only the mid-expert BLK_N differs. fp8_block has no
// Mid384 sibling and registers Fp8BlockGreedy directly, so there is no _N512 alias.
// The gate/up kernels keep the 4x8 tiny tiles: gate/up needs SG_N % 32 == 0 in every bucket.
// Uniform-M tile lists; NormalN is the BLK_N of the three normal-expert tiles.
template <int NormalN>
using Bf16GreedyUniformT = Bf16GreedyConfig<MoeTile_256_512_32, MoeTile_192_512_32, MoeTile_192_512_32, SG_4x8, MoeTile_128_256_32, MoeTile_64_256_32, MoeTile_32_256_32, MoeTile_8_256_32, SG_4x8, Shape<cute::Int<320>, cute::Int<NormalN>, _32>, Shape<cute::Int<256>, cute::Int<NormalN>, _32>, Shape<cute::Int<192>, cute::Int<NormalN>, _32>>;
template <int NormalN>
using MxFp8GreedyUniformT = GreedyWithSmallMemoryLadder<LowpGreedyConfig<cutlass::float_e4m3_t, cutlass::float_ue8m0_t, 32, 1, ScaleKind::Block, MoeTile_256_512_64, MoeTile_192_512_64, MoeTile_192_512_64, SG_4x8, MoeTile_128_256_64, MoeTile_64_256_64, MoeTile_32_256_64, MoeTile_8_256_64, SG_4x8, Shape<cute::Int<320>, cute::Int<NormalN>, _64>, Shape<cute::Int<256>, cute::Int<NormalN>, _64>, Shape<cute::Int<192>, cute::Int<NormalN>, _64>>, MxFp8SmallMemoryLadder>;
template <int NormalN>
using MxFp4GreedyUniformT = GreedyWithSmallMemoryLadder<MxFp4GreedyConfig<cutlass::float_e2m1_t, cutlass::float_ue8m0_t, 32, 1, ScaleKind::Block, MoeTile_256_512_128, MoeTile_192_512_128, MoeTile_192_512_128, SG_4x8, MoeTile_128_256_128, MoeTile_64_256_128, MoeTile_32_256_128, MoeTile_8_256_128, SG_4x8, Shape<cute::Int<320>, cute::Int<NormalN>, _128>, Shape<cute::Int<256>, cute::Int<NormalN>, _128>, Shape<cute::Int<192>, cute::Int<NormalN>, _128>>, MxFp4SmallMemoryLadder>;
using Bf16GreedyGateUp_N512 = Bf16GreedyUniformT<256>;
using MxFp8GreedyGateUp_N512 = MxFp8GreedyUniformT<256>;
using MxFp4GreedyGateUp_N512 = MxFp4GreedyUniformT<256>;
using Fp8TensorGreedyGateUp_N512 = LowpGreedyConfig<cutlass::float_e4m3_t, cutlass::float_ue8m0_t, 0, 0, ScaleKind::Tensor, MoeTile_256_512_64, MoeTile_192_512_64, MoeTile_192_512_64, SG_4x8, MoeTile_128_256_64, MoeTile_64_256_64, MoeTile_32_256_64, MoeTile_8_256_64, SG_4x8, MoeTile_320_256_64, MoeTile_256_256_64, MoeTile_192_256_64>;
using Bf16Greedy_UniformM      = UniformMConfig<Bf16GreedyGateUp_N512>;
using MxFp8Greedy_UniformM     = UniformMConfig<MxFp8GreedyGateUp_N512>;
using MxFp4Greedy_UniformM     = UniformMConfig<MxFp4GreedyGateUp_N512>;
using Fp8TensorGreedy_UniformM = UniformMConfig<Fp8TensorGreedyGateUp_N512>;
using Bf16Greedy_UniformMid384      = UniformMConfig<Bf16GreedyUniformT<384>>;
using MxFp8Greedy_UniformMid384     = UniformMConfig<MxFp8GreedyUniformT<384>>;
using MxFp4Greedy_UniformMid384     = UniformMConfig<MxFp4GreedyUniformT<384>>;
using Fp8TensorGreedy_UniformMid384 = UniformMConfig<Fp8TensorGreedy384T<>>;
using Bf16Greedy_N512       = DynamicMConfig<Bf16Greedy>;
using MxFp8Greedy_N512      = DynamicMConfig<MxFp8Greedy>;
using MxFp4Greedy_N512      = DynamicMConfig<MxFp4Greedy>;
using MxFp4GreedyBigK_N512  = MxFp4GreedyBigK;
using MxFp4MxFp8Greedy_N512 = MxFp4MxFp8Greedy;
using Int4Int8Greedy_N512   = Int4Int8Greedy;
using Fp8TensorGreedy_N512  = DynamicMConfig<Fp8TensorGreedy>;
using Fp8TensorFp32Greedy_N512 = Fp8TensorFp32Greedy;
using Bf16Greedy_Mid384       = DynamicMConfig<Bf16Greedy384>;
using MxFp8Greedy_Mid384      = DynamicMConfig<MxFp8Greedy384>;
using MxFp4Greedy_Mid384      = DynamicMConfig<MxFp4Greedy384>;
using MxFp4GreedyBigK_Mid384  = MxFp4GreedyBigK384;
using Fp8TensorGreedy_Mid384  = DynamicMConfig<Fp8TensorGreedy384>;
using Fp8TensorFp32Greedy_Mid384 = Fp8TensorGreedy384T<float>;

// The gate/up_quant flavors (MoeSiluMxQuantActivation): a subgroup with SG_N >= 64 stores whole
// 32-column MX groups of the output; a narrower one stages its tile in SLM. Mid tiles run on SG_8x4.

// Base without its small-M ladder (GreedyWithSmallMemoryLadder).
template <class Config>
struct WithoutSmallMemoryLadder { using type = Config; };
template <class Base, template <class> class Ladder>
struct WithoutSmallMemoryLadder<GreedyWithSmallMemoryLadder<Base, Ladder>> { using type = Base; };

template <class Base>
struct GateUpQuantConfig : WithoutSmallMemoryLadder<Base>::type {
  using MidSGLayout = SG_8x4;
};
template <class Base, class TTinyLarge, class TTinySmall>
struct GateUpQuantTinyConfig : GateUpQuantConfig<Base> {
  using TinyExpertLargeBucketTile  = TTinyLarge;
  using TinyExpertMediumBucketTile = TTinySmall;
  using TinyExpertSmallBucketTile  = TTinySmall;
  using TinyExpertTinyBucketTile   = TTinySmall;
  using TinyExpertHugeBucketTile   = TTinyLarge;
  using TinyExpertHugeSGLayout     = SG_8x4;
  using TinyExpertLargeSGLayout    = SG_8x4;
  using TinyExpertMediumSGLayout   = SG_8x4;
  using TinyExpertSmallSGLayout    = SG_8x4;
  using TinyExpertTinySGLayout     = SG_8x4;
  using SmallMBands = GreedySmallMBands<GreedyBand<64, GreedyTinySlot::kTiny>,
                                        GreedyBand<128, GreedyTinySlot::kLarge>>;
};
using MxFp8GateUpQuant = GateUpQuantTinyConfig<MxFp8Greedy, MoeTile_128_256_64, MoeTile_64_256_64>;
// MXFP4 tiny tiles 512 wide as MxFp4Greedy's: M <= 8 one 8x512 on SG_1x32 (the staged store),
// <= 32 / 64 / 128 one 32x512 / 64x512 / 128x512 on SG_4x8.
struct MxFp4GateUpQuant : GateUpQuantTinyConfig<MxFp4Greedy, MoeTile_128_512_128, MoeTile_64_512_128> {
  using TinyExpertTinyBucketTile  = MoeTile_8_512_128;
  using TinyExpertTinySGLayout    = SG_1x32;
  using TinyExpertSmallBucketTile = MoeTile_32_512_128;
  using TinyExpertHugeSGLayout    = SG_4x8;
  using TinyExpertLargeSGLayout   = SG_4x8;
  using TinyExpertMediumSGLayout  = SG_4x8;
  using TinyExpertSmallSGLayout   = SG_4x8;
  using SmallMBands = GreedySmallMBands<GreedyBand<8, GreedyTinySlot::kTiny>, GreedyBand<32, GreedyTinySlot::kSmall>,
                                        GreedyBand<64, GreedyTinySlot::kMedium>,
                                        GreedyBand<128, GreedyTinySlot::kLarge>>;
};
// W4A8's tiny tiles are 512 wide (SG_N 64 on SG_4x8) already.
using MxFp4MxFp8GateUpQuant = GateUpQuantConfig<MxFp4MxFp8Greedy>;

// NARROW-N flavors (pick_narrow_n in moe_kernel_flavor_select.hpp): one BLK_N for every
// bucket (normal 256/192/32, tiny 128/64/32/8) and no Mid kind. A Config is one compiled
// kernel, so the width is a Config property, not a runtime choice. The Mid slots take the
// normal tile types so no extra Mid mainloop is instantiated; no_mid keeps the mid range empty.
template <class Base, int NarrowN>
struct NarrowNConfig : Base {
  static constexpr bool no_mid = true;
  static_assert(decltype(cute::get<1>(typename Base::LargeBucketTile{}))::value == NarrowN,
                "a narrow-N flavor's normal tile is NarrowN wide");
};

using Bf16Greedy_Narrow256 = NarrowNConfig<Bf16GreedyConfig<
    MoeTile_256_256_32, MoeTile_192_256_32, MoeTile_32_256_32, SG_4x8,
    MoeTile_128_256_32, MoeTile_64_256_32, MoeTile_32_256_32, MoeTile_8_256_32, SG_4x8,
    MoeTile_256_256_32, MoeTile_192_256_32, MoeTile_32_256_32>, 256>;
using Bf16Greedy_Narrow384 = NarrowNConfig<Bf16GreedyConfig<
    MoeTile_256_384_32, MoeTile_192_384_32, MoeTile_32_384_32, SG_4x8,
    MoeTile_128_384_32, MoeTile_64_384_32, MoeTile_32_384_32, MoeTile_8_384_32, SG_4x8,
    MoeTile_256_384_32, MoeTile_192_384_32, MoeTile_32_384_32>, 384>;

using MxFp8Greedy_Narrow256 = NarrowNConfig<LowpGreedyConfig<
    cutlass::float_e4m3_t, cutlass::float_ue8m0_t, 32, 1, ScaleKind::Block,
    MoeTile_256_256_64, MoeTile_192_256_64, MoeTile_32_256_64, SG_4x8,
    MoeTile_128_256_64, MoeTile_64_256_64, MoeTile_32_256_64, MoeTile_8_256_64, SG_4x8,
    MoeTile_256_256_64, MoeTile_192_256_64, MoeTile_32_256_64>, 256>;
using MxFp8Greedy_Narrow384 = NarrowNConfig<LowpGreedyConfig<
    cutlass::float_e4m3_t, cutlass::float_ue8m0_t, 32, 1, ScaleKind::Block,
    MoeTile_256_384_64, MoeTile_192_384_64, MoeTile_32_384_64, SG_4x8,
    MoeTile_128_384_64, MoeTile_64_384_64, MoeTile_32_384_64, MoeTile_8_384_64, SG_4x8,
    MoeTile_256_384_64, MoeTile_192_384_64, MoeTile_32_384_64>, 384>;

template <class TScale = cutlass::float_ue8m0_t>
using Fp8TensorGreedy_Narrow256T = NarrowNConfig<LowpGreedyConfig<
    cutlass::float_e4m3_t, TScale, 0, 0, ScaleKind::Tensor,
    MoeTile_256_256_64, MoeTile_192_256_64, MoeTile_32_256_64, SG_4x8,
    MoeTile_128_256_64, MoeTile_64_256_64, MoeTile_32_256_64, MoeTile_8_256_64, SG_4x8,
    MoeTile_256_256_64, MoeTile_192_256_64, MoeTile_32_256_64>, 256>;
template <class TScale = cutlass::float_ue8m0_t>
using Fp8TensorGreedy_Narrow384T = NarrowNConfig<LowpGreedyConfig<
    cutlass::float_e4m3_t, TScale, 0, 0, ScaleKind::Tensor,
    MoeTile_256_384_64, MoeTile_192_384_64, MoeTile_32_384_64, SG_4x8,
    MoeTile_128_384_64, MoeTile_64_384_64, MoeTile_32_384_64, MoeTile_8_384_64, SG_4x8,
    MoeTile_256_384_64, MoeTile_192_384_64, MoeTile_32_384_64>, 384>;
using Fp8TensorGreedy_Narrow256 = Fp8TensorGreedy_Narrow256T<>;
using Fp8TensorGreedy_Narrow384 = Fp8TensorGreedy_Narrow384T<>;
using Fp8TensorFp32Greedy_Narrow256 = Fp8TensorGreedy_Narrow256T<float>;
using Fp8TensorFp32Greedy_Narrow384 = Fp8TensorGreedy_Narrow384T<float>;

// mxfp4: the base (K128 tiny) family only; the BigK tiny variant is not built for narrow N.
using MxFp4Greedy_Narrow256 = NarrowNConfig<MxFp4GreedyConfig<
    cutlass::float_e2m1_t, cutlass::float_ue8m0_t, 32, 1, ScaleKind::Block,
    MoeTile_256_256_128, MoeTile_192_256_128, MoeTile_32_256_128, SG_4x8,
    MoeTile_128_256_128, MoeTile_64_256_128, MoeTile_32_256_128, MoeTile_8_256_128, SG_4x8,
    MoeTile_256_256_128, MoeTile_192_256_128, MoeTile_32_256_128>, 256>;
using MxFp4Greedy_Narrow384 = NarrowNConfig<MxFp4GreedyConfig<
    cutlass::float_e2m1_t, cutlass::float_ue8m0_t, 32, 1, ScaleKind::Block,
    MoeTile_256_384_128, MoeTile_192_384_128, MoeTile_32_384_128, SG_4x8,
    MoeTile_128_384_128, MoeTile_64_384_128, MoeTile_32_384_128, MoeTile_8_384_128, SG_4x8,
    MoeTile_256_384_128, MoeTile_192_384_128, MoeTile_32_384_128>, 384>;

// 320 wide: one flavor for N = 640 (two tiles, no padding) on the dtypes that can tile it.
// SG_8x4 for every bucket (SG_4x8 cannot: 40 columns per subgroup). Not for fp8 tensor
// (per-SG N 80 > kScaleAlign 64) nor fp8 block (128 % 80 != 0); those keep the 256 flavor.
using Bf16Greedy_Narrow320 = NarrowNConfig<Bf16GreedyConfig<
    MoeTile_256_320_32, MoeTile_192_320_32, MoeTile_32_320_32, SG_8x4,
    MoeTile_128_320_32, MoeTile_64_320_32, MoeTile_32_320_32, MoeTile_8_320_32, SG_8x4,
    MoeTile_256_320_32, MoeTile_192_320_32, MoeTile_32_320_32>, 320>;
using MxFp8Greedy_Narrow320 = NarrowNConfig<LowpGreedyConfig<
    cutlass::float_e4m3_t, cutlass::float_ue8m0_t, 32, 1, ScaleKind::Block,
    MoeTile_256_320_64, MoeTile_192_320_64, MoeTile_32_320_64, SG_8x4,
    MoeTile_128_320_64, MoeTile_64_320_64, MoeTile_32_320_64, MoeTile_8_320_64, SG_8x4,
    MoeTile_256_320_64, MoeTile_192_320_64, MoeTile_32_320_64>, 320>;
using MxFp4Greedy_Narrow320 = NarrowNConfig<MxFp4GreedyConfig<
    cutlass::float_e2m1_t, cutlass::float_ue8m0_t, 32, 1, ScaleKind::Block,
    MoeTile_256_320_128, MoeTile_192_320_128, MoeTile_32_320_128, SG_8x4,
    MoeTile_128_320_128, MoeTile_64_320_128, MoeTile_32_320_128, MoeTile_8_320_128, SG_8x4,
    MoeTile_256_320_128, MoeTile_192_320_128, MoeTile_32_320_128>, 320>;

// fp8 block: 256 only. BLK_N=384 / SG_N 8 = 48 does not divide the 128-wide block scale.
// The 256-wide flavor: Normal tiles 256 wide; Tiny and Mid tiles are the family's.
using Fp8BlockGreedy_Narrow256 = TinyBucketSG<LowpGreedyConfig<
    cutlass::float_e4m3_t, float, kFp8BlockScaleK, kFp8BlockScaleN, ScaleKind::BlockFp8,
    MoeTile_256_256_64, MoeTile_192_256_64, MoeTile_32_256_64, SG_4x8,
    MoeTile_128_512_64, MoeTile_64_512_64, MoeTile_32_512_64, MoeTile_8_512_64, SG_4x8,
    MoeTile_256_256_64, MoeTile_192_256_64, MoeTile_192_256_64>, SG_1x32, SG_2x16>;

// SMALL-K flavors (want_small_k in moe_kernel_flavor_select.hpp): at small K a family's K
// loop is only a few BLK_K trips, so smaller MxN tiles at twice the family's BLK_K (mxfp8
// 64 -> 128, mxfp4 128 -> 256) put more work-groups on the card and halve the trips. One
// BLK_N (256) for every bucket and no Mid kind, as NarrowNConfig. K below BLK_K or with a
// K tail reads zeros past K.
template <class Base>
struct SmallKConfig : Base {
  static constexpr bool no_mid = true;
  static constexpr bool small_k = true;
};

using MxFp8Greedy_SmallK = SmallKConfig<LowpGreedyConfig<
    cutlass::float_e4m3_t, cutlass::float_ue8m0_t, 32, 1, ScaleKind::Block,
    MoeTile_128_256_128, MoeTile_64_256_128, MoeTile_32_256_128, SG_4x8,
    MoeTile_128_256_128, MoeTile_64_256_128, MoeTile_32_256_128, MoeTile_8_256_128, SG_4x8,
    MoeTile_128_256_128, MoeTile_64_256_128, MoeTile_32_256_128>>;
using MxFp4Greedy_SmallK = SmallKConfig<MxFp4GreedyConfig<
    cutlass::float_e2m1_t, cutlass::float_ue8m0_t, 32, 1, ScaleKind::Block,
    MoeTile_128_256_256, MoeTile_64_256_256, MoeTile_32_256_256, SG_4x8,
    MoeTile_128_256_256, MoeTile_64_256_256, MoeTile_32_256_256, MoeTile_8_256_256, SG_4x8,
    MoeTile_128_256_256, MoeTile_64_256_256, MoeTile_32_256_256>>;

// HALF-WIDTH flavors (want_half_width in moe_kernel_flavor_select.hpp): every bucket 256 wide on
// 16 subgroups (the per-subgroup tile of the 512-wide family), two workgroups a core. No Mid kind;
// picked like a narrow-N flavor, only when the uniform M runs Normal or under dynamic M.
template <class Base>
struct HalfWidthConfig : Base {
  static constexpr bool no_mid = true;
  static constexpr bool half_width = true;
};

using Bf16Greedy_Half = HalfWidthConfig<Bf16GreedyConfig<
    MoeTile_256_256_32, MoeTile_192_256_32, MoeTile_32_256_32, SG_4x4,
    MoeTile_128_256_32, MoeTile_64_256_32, MoeTile_32_256_32, MoeTile_8_256_32, SG_4x4,
    MoeTile_256_256_32, MoeTile_192_256_32, MoeTile_32_256_32>>;
using MxFp8Greedy_Half = HalfWidthConfig<LowpGreedyConfig<
    cutlass::float_e4m3_t, cutlass::float_ue8m0_t, 32, 1, ScaleKind::Block,
    MoeTile_256_256_64, MoeTile_192_256_64, MoeTile_32_256_64, SG_4x4,
    MoeTile_128_256_64, MoeTile_64_256_64, MoeTile_32_256_64, MoeTile_8_256_64, SG_1x16,
    MoeTile_256_256_64, MoeTile_192_256_64, MoeTile_32_256_64>>;
using MxFp4Greedy_Half = HalfWidthConfig<MxFp4GreedyConfig<
    cutlass::float_e2m1_t, cutlass::float_ue8m0_t, 32, 1, ScaleKind::Block,
    MoeTile_256_256_128, MoeTile_192_256_128, MoeTile_32_256_128, SG_4x4,
    MoeTile_128_256_128, MoeTile_64_256_128, MoeTile_32_256_128, MoeTile_8_256_128, SG_1x16,
    MoeTile_256_256_128, MoeTile_192_256_128, MoeTile_32_256_128>>;
// mxfp4 half-width at 128 wide, picked by want_half_width_128.
using MxFp4Greedy_Half128 = HalfWidthConfig<MxFp4GreedyConfig<
    cutlass::float_e2m1_t, cutlass::float_ue8m0_t, 32, 1, ScaleKind::Block,
    MoeTile_256_128_128, MoeTile_192_128_128, MoeTile_32_128_128, SG_4x4,
    MoeTile_128_128_128, MoeTile_64_128_128, MoeTile_32_128_128, MoeTile_8_128_128, SG_4x4,
    MoeTile_256_128_128, MoeTile_192_128_128, MoeTile_32_128_128>>;
using Fp8TensorGreedy_Half = HalfWidthConfig<LowpGreedyConfig<
    cutlass::float_e4m3_t, cutlass::float_ue8m0_t, 0, 0, ScaleKind::Tensor,
    MoeTile_256_256_64, MoeTile_192_256_64, MoeTile_32_256_64, SG_4x4,
    MoeTile_128_256_64, MoeTile_64_256_64, MoeTile_32_256_64, MoeTile_8_256_64, SG_4x4,
    MoeTile_256_256_64, MoeTile_192_256_64, MoeTile_32_256_64>>;

// WHOLE-N flavors (want_whole_n in moe_kernel_flavor_select.hpp): N in (320, 384] as one 384-wide
// N tile, rows in tiles of at most 128 on 16 subgroups, two workgroups a core. No Mid kind.
template <class Base>
struct WholeNConfig : Base {
  static constexpr bool no_mid = true;
  static constexpr bool whole_n = true;
};

using Bf16Greedy_Whole384 = WholeNConfig<Bf16GreedyConfig<
    MoeTile_128_384_32, MoeTile_96_384_32, MoeTile_32_384_32, SG_4x4,
    MoeTile_128_384_32, MoeTile_64_384_32, MoeTile_32_384_32, MoeTile_8_384_32, SG_4x4,
    MoeTile_128_384_32, MoeTile_96_384_32, MoeTile_32_384_32>>;
using MxFp8Greedy_Whole384 = WholeNConfig<LowpGreedyConfig<
    cutlass::float_e4m3_t, cutlass::float_ue8m0_t, 32, 1, ScaleKind::Block,
    MoeTile_128_384_64, MoeTile_96_384_64, MoeTile_32_384_64, SG_4x4,
    MoeTile_128_384_64, MoeTile_64_384_64, MoeTile_32_384_64, MoeTile_8_384_64, SG_4x4,
    MoeTile_128_384_64, MoeTile_96_384_64, MoeTile_32_384_64>>;
using Fp8TensorGreedy_Whole384 = WholeNConfig<LowpGreedyConfig<
    cutlass::float_e4m3_t, cutlass::float_ue8m0_t, 0, 0, ScaleKind::Tensor,
    MoeTile_128_384_64, MoeTile_96_384_64, MoeTile_32_384_64, SG_2x8,
    MoeTile_128_384_64, MoeTile_64_384_64, MoeTile_32_384_64, MoeTile_8_384_64, SG_2x8,
    MoeTile_128_384_64, MoeTile_96_384_64, MoeTile_32_384_64>>;

// Cross-side agreement: the host packs the scale surface and the device kernel reads it,
// so a mismatch in scale dtype or group extents is silently wrong. GroupK/GroupN are
// shaped by the bucket SG geometry: GroupK is the accumulator fold period
// (k_tiles_per_group = GroupK/64), and GroupN must cover a whole subgroup N extent
// (largest bucket SG_N = 64) or the per-subgroup B scale stops being a single scalar.
static_assert(cutlass::platform::is_same<
                  typename Fp8BlockE4m3Config::ElementScale,
                  typename Fp8BlockGreedy::ElementScale>::value,
              "fp8_block: host and device ElementScale differ.");
static_assert(Fp8BlockE4m3Config::group_k == Fp8BlockGreedy::group_k &&
                  Fp8BlockE4m3Config::group_n == Fp8BlockGreedy::group_n,
              "fp8_block: host and device group extents differ.");
static_assert(Fp8BlockGreedy::group_k % 64 == 0,
              "fp8_block: GroupK must be a multiple of the bucket SG_K (64).");
static_assert(Fp8BlockGreedy::group_n % 64 == 0,
              "fp8_block: GroupN must be a multiple of 64 (largest bucket SG_N).");

///////////////////////////////////////////////////////////////////////////////////////////////////
// The kernel types of a Config.
///////////////////////////////////////////////////////////////////////////////////////////////////

// Only the mxfp4 BigK Configs carry a BLK_K=256 tiny-expert tile.
template <class Config>
inline constexpr bool kHasBigKTinyTile =
    decltype(get<2>(typename Config::TinyExpertLargeBucketTile{}))::value == 256;

// A Config with a small-memory small-M ladder (Config::SmallMemoryLadder, above).
template <class Config, class = void>
inline constexpr bool kHasSmallMemoryLadder = false;
template <class Config>
inline constexpr bool kHasSmallMemoryLadder<Config, std::void_t<typename Config::SmallMemoryLadder>> =
    true;

// The mxfp4 kernels: Normal also compiles a kernel without the k-loop barrier; Normal
// (with the barrier), Tiny and Mid each compile one per D store policy. Exactly which of
// these a Config compiles (not every kind/policy combination) is kernel_compiled's one list
// (moe_kernel_flavor_select.hpp).
template <class Config>
inline constexpr bool kHasMxfp4Variants =
    kIsScaled<Config> &&
    cute::is_same_v<cutlass::platform::remove_cv_t<typename Config::Element>, cutlass::float_e2m1_t>;

// The mxfp8 kernels (e4m3 A and B with block scales: not W4A8, fp8 tensor-scaled or BlockFp8):
// their Normal, Tiny and Mid kinds compile one kernel per D store policy, per kernel_compiled.
template <class Config>
inline constexpr bool kHasMxfp8StoreVariants =
    Config::scale_kind == ScaleKind::Block &&
    cute::is_same_v<cutlass::platform::remove_cv_t<typename Config::Element>, cutlass::float_e4m3_t> &&
    cute::is_same_v<cutlass::platform::remove_cv_t<WeightFor<Config>>, cutlass::float_e4m3_t>;

// Config's MMA atom. The BDPAS scaling operand takes E8M0 scales only, so the fp32-scale paths
// (BlockFp8, fp32 tensor) apply the scale in software and need the PLAIN DPAS atom; the E8M0
// paths use BDPAS. INT4 x INT8 uses the int8 DPAS (int32 result).
template <class Config, class ElementA = cutlass::platform::remove_cv_t<typename Config::Element>>
using GreedyDpasOp = cute::conditional_t<
    std::is_integral_v<ElementA>,
    XE_DPAS_TT<8, int32_t, int8_t, int8_t>,
    cute::conditional_t<kIsScaled<Config> && std::is_same_v<ScaleStoreFor<Config>, cutlass::float_ue8m0_t>,
                        XE_BDPAS_TT<8, float, ElementA>,
                        XE_DPAS_TT<8, float, ElementA, ElementA>>>;

template <class Config, class Tile, class SubgroupLayout>
using GreedyMma =
    typename TiledMMAHelper<MMA_Atom<GreedyDpasOp<Config>>, Layout<Tile>, SubgroupLayout>::TiledMMA;

template <class TiledMma>
using WithKloopBarrier = TiledMma;

// The MMAs of a Config's kernel, one per bucket in TileId order (deepklox::moe::kernel::GreedyTiles). The
// tiny tiles and small-M bands are Config's own, or its small-M ladder's (TinyTiles). The
// normal buckets use Config's subgroup layout, the mid and tiny buckets their own. Barrier
// wraps each MMA: deepklox::moe::kernel::MoeNoKloopBarrier gives the mxfp4 kernel without the k-loop barrier.
template <class Config, class TinyTiles = Config, template <class> class Barrier = WithKloopBarrier>
using GreedyTilesFor = deepklox::moe::kernel::GreedyTiles<
    typename TinyTiles::SmallMBands,
    Barrier<GreedyMma<Config, typename Config::LargeBucketTile, typename Config::SGLayout>>,
    Barrier<GreedyMma<Config, typename Config::MediumBucketTile, typename Config::SGLayout>>,
    Barrier<GreedyMma<Config, typename Config::SmallBucketTile, typename Config::SGLayout>>,
    Barrier<GreedyMma<Config, typename TinyTiles::TinyExpertLargeBucketTile, typename TinyTiles::TinyExpertLargeSGLayout>>,
    Barrier<GreedyMma<Config, typename TinyTiles::TinyExpertMediumBucketTile, typename TinyTiles::TinyExpertMediumSGLayout>>,
    Barrier<GreedyMma<Config, typename TinyTiles::TinyExpertSmallBucketTile, typename TinyTiles::TinyExpertSmallSGLayout>>,
    Barrier<GreedyMma<Config, typename TinyTiles::TinyExpertTinyBucketTile, typename TinyTiles::TinyExpertTinySGLayout>>,
    Barrier<GreedyMma<Config, typename Config::MidLargeBucketTile, typename Config::MidSGLayout>>,
    Barrier<GreedyMma<Config, typename Config::MidMediumBucketTile, typename Config::MidSGLayout>>,
    Barrier<GreedyMma<Config, typename Config::MidSmallBucketTile, typename Config::MidSGLayout>>,
    Barrier<GreedyMma<Config, typename TinyTiles::TinyExpertHugeBucketTile, typename TinyTiles::TinyExpertHugeSGLayout>>>;

// The tallest Mid limit the host's mid rule (mid_max_m) sends for Config's dtype; 0 = the rule never
// sends more than the grid's kMidMaxM.
template <class Config>
inline constexpr int32_t kGreedyTallMidMFor =
    std::is_integral_v<typename Config::Element> ? 760   // int8 activations
    : cute::is_same_v<typename Config::Element, cutlass::float_e4m3_t> &&
            cute::is_same_v<WeightFor<Config>, cutlass::float_e2m1_t>
        ? 1152  // mxfp4 weights with fp8 activations
    : cute::is_same_v<typename Config::Element, cutlass::float_e4m3_t> && Config::scale_kind == ScaleKind::Block
        ? 760   // mxfp8
        : 0;

// The kernel's tile grid (deepklox::moe::kernel::GreedyGrid) for Config's kernel of kind KKind with Tiles.
template <deepklox::moe::kernel::GreedyKind KKind, class Tiles, class Config>
using GreedyGridFor = deepklox::moe::kernel::GreedyGrid<KKind, Config::no_mid, kGreedyTallMidMFor<Config>,
                                      deepklox::moe::kernel::kGreedyEqualSplitFor<typename Config::Element, WeightFor<Config>>, Tiles>;

} // namespace deepklox::moe

// Instantiates flavor CONFIG and registers it for DTYPE under NAME: prepare_kernel<CONFIG>
// (moe_launch.hpp) instantiates every kernel CONFIG can pick, and the flavor registry
// (moe_kernel_flavor_select.hpp) records its geometry (normal large bucket blk_m/n/k,
// small bucket M, mid BLK_N). IS_BIGK flags the mxfp4 BigK flavor (want_mxfp4_bigk picks it).
// Registers PREPARE (a prepare_kernel instantiation of CONFIG) and SELECT (its
// select_compiled_kernel) for DTYPE under NAME; VAR is the TU-unique static it runs from.
#define CUTLASS_MOE_REGISTER_FLAVOR_PREPARE(DTYPE, NAME, VAR, CONFIG, IS_BIGK, PREPARE, SELECT) \
  static const bool VAR = (deepklox::moe::moe_register_flavor(                                 \
      #DTYPE,                                                                                  \
      deepklox::moe::FlavorGeom{                                                                \
          static_cast<int>(cute::get<0>(CONFIG::LargeBucketTile{})),                           \
          static_cast<int>(cute::get<1>(CONFIG::LargeBucketTile{})),                           \
          static_cast<int>(cute::get<2>(CONFIG::LargeBucketTile{})), NAME,                     \
          /*is_bigk=*/IS_BIGK,                                                                 \
          /*sml_m=*/static_cast<int>(cute::get<0>(CONFIG::SmallBucketTile{})),                 \
          /*mid_n=*/static_cast<int>(cute::get<1>(CONFIG::MidLargeBucketTile{})),              \
          /*runs_normal_expert=*/&deepklox::moe::runs_normal_expert<CONFIG>,                    \
          /*is_small_k=*/CONFIG::small_k,                                                      \
          /*is_half=*/CONFIG::half_width,                                                      \
          /*is_whole_n=*/CONFIG::whole_n,                                                      \
          /*is_uniform=*/CONFIG::uniform_only},                                                \
      &PREPARE, &SELECT), true);

#define CUTLASS_MOE_REGISTER_FLAVOR_WITH(DTYPE, NAME, CONFIG, IS_BIGK) \
  CUTLASS_MOE_REGISTER_FLAVOR_PREPARE(DTYPE, #NAME, moe_registered_##NAME, CONFIG, IS_BIGK, deepklox::moe::prepare_kernel<CONFIG>, \
                                      (deepklox::moe::select_compiled_kernel<CONFIG, false>))
#define CUTLASS_MOE_REGISTER_FLAVOR(DTYPE, NAME, CONFIG) CUTLASS_MOE_REGISTER_FLAVOR_WITH(DTYPE, NAME, CONFIG, false)
#define CUTLASS_MOE_REGISTER_FLAVOR_BIGK(DTYPE, NAME, CONFIG) CUTLASS_MOE_REGISTER_FLAVOR_WITH(DTYPE, NAME, CONFIG, true)
// CONFIG's fused gate/up kernel (silu(gate) * up), registered for DTYPE_gate_up. Every tile
// of CONFIG needs SG_N % 32 == 0 (MoeOutputMmaFor's static_assert).
#define CUTLASS_MOE_REGISTER_GATE_UP_FLAVOR(DTYPE, NAME, CONFIG)                              \
  CUTLASS_MOE_REGISTER_FLAVOR_PREPARE(DTYPE##_gate_up, #NAME "_gate_up", moe_registered_gate_up_##NAME, CONFIG, false, \
      (deepklox::moe::prepare_kernel<CONFIG, deepklox::moe::kernel::MoeSiluActivation>),                     \
      (deepklox::moe::select_compiled_kernel<CONFIG, true>))
// CONFIG's gate/up kernel with the MX quantized output (MoeSiluMxQuantActivation), registered
// for DTYPE_gate_up_quant.
#define CUTLASS_MOE_REGISTER_GATE_UP_QUANT_FLAVOR(DTYPE, NAME, CONFIG)                        \
  CUTLASS_MOE_REGISTER_FLAVOR_PREPARE(DTYPE##_gate_up_quant, #NAME "_gate_up_quant", moe_registered_gate_up_quant_##NAME, \
      CONFIG, false, (deepklox::moe::prepare_kernel<CONFIG, deepklox::moe::kernel::MoeSiluMxQuantActivation>), \
      (deepklox::moe::select_compiled_kernel<CONFIG, true>))
