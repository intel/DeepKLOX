/***************************************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
/*! \file
    \brief How an expert's M becomes greedy tiles: the rules the host and the kernel share.
*/
#pragma once

#include <tuple>
#include <utility>

#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"

namespace deepklox::moe::kernel {
using namespace cute;

// A tile's bucket; selects its mainloop MMA (GreedyTiles::Mma). NormalExpert* for the normal
// split, TinyExpert* for the small-M bands (TinyExpertSmallBucket is also the normal split's
// floor), MidExpert* for the mid split. Bucket heights come from the MMA types.
enum class TileId : int32_t {
  NormalExpertLargeBucket = 0,
  NormalExpertMediumBucket = 1,
  NormalExpertSmallBucket = 2,
  TinyExpertLargeBucket = 3,
  TinyExpertMediumBucket = 4,
  TinyExpertSmallBucket = 5,
  TinyExpertTinyBucket = 6,
  MidExpertLargeBucket = 7,
  MidExpertMediumBucket = 8,
  MidExpertSmallBucket = 9,
  TinyExpertHugeBucket = 10
};

// An expert's kind, decided once from its M (classify_expert). Empty = 0 tokens.
enum class ExpertKind : int8_t { Empty, Tiny, Mid, Normal };

// The kernel variant. All: every kind, classified per expert at run time; the dynamic-M kernel.
// Tiny / Mid / Normal: uniform-M kernels; the host classified the shared M, so only that kind's
// tiles compile in (a smaller, faster kernel per launch).
enum class GreedyKind { Tiny, Mid, Normal, All };

// FastDivmods the host builds once per launch, instead of a 64-bit division per work-group on
// device. Each kind's N-tile count, and the tiles per expert of a uniform-M launch.
struct GreedyDivmods {
  cutlass::FastDivmod normal_n_tiles, mid_n_tiles, tiny_n_tiles, tiles_per_expert;
};

// MID MASK: the host's mid decision per M/e, one bit per kMidMaskRowsPerBit rows from
// kMidMaskFirstM: bit b set = an expert with M in [first + b * rows, first + (b + 1) * rows)
// runs MID. 128 bits cover M/e 129 to 1152; outside that, never mid. All zero = mid OFF.
// Four plain uint32 words, not an array, so the mask stays in registers; built from the two
// 64-bit halves the tables write, avoiding a uint64 member whose alignment would pad the struct.
inline constexpr int32_t kMidMaskFirstM = 129;
inline constexpr int32_t kMidMaskRowsPerBit = 8;
inline constexpr int32_t kMidMaskEndM = kMidMaskFirstM + 128 * kMidMaskRowsPerBit;
struct MidMask {
  uint32_t bits_0_to_31 = 0, bits_32_to_63 = 0, bits_64_to_95 = 0, bits_96_to_127 = 0;
  constexpr MidMask() = default;
  constexpr MidMask(uint64_t low_half, uint64_t high_half)
      : bits_0_to_31(static_cast<uint32_t>(low_half)),
        bits_32_to_63(static_cast<uint32_t>(low_half >> 32)),
        bits_64_to_95(static_cast<uint32_t>(high_half)),
        bits_96_to_127(static_cast<uint32_t>(high_half >> 32)) {}
  constexpr uint64_t low_half() const { return uint64_t{bits_32_to_63} << 32 | bits_0_to_31; }
  constexpr uint64_t high_half() const { return uint64_t{bits_96_to_127} << 32 | bits_64_to_95; }
};
// Unsigned compare also covers M below the first row (M - first wraps). The range check is
// ANDed in rather than short-circuited, to avoid a branch in the dynamic-M scan.
CUTE_HOST_DEVICE constexpr bool mid_mask_has(MidMask const &mid_mask, int32_t M) {
  const uint32_t bit = static_cast<uint32_t>(M - kMidMaskFirstM) / uint32_t{kMidMaskRowsPerBit};
  const uint32_t low_word = (bit & 32u) ? mid_mask.bits_32_to_63 : mid_mask.bits_0_to_31;
  const uint32_t high_word = (bit & 32u) ? mid_mask.bits_96_to_127 : mid_mask.bits_64_to_95;
  const uint32_t word = (bit & 64u) ? high_word : low_word;
  return ((word >> (bit & 31u)) & static_cast<uint32_t>(bit < 128u)) != 0u;
}

// Stands in for GreedyGrid::mid_mask on a grid that never reads it (a fixed Tiny / Mid / Normal
// kind, or a NoMid flavor): converts from MidMask and drops it.
struct EmptyMidMask {
  constexpr EmptyMidMask() = default;
  constexpr EmptyMidMask(MidMask const &) {}
};

// The kind decision, host and device: Tiny up to tiny_max, else Mid if the mask has M, else Normal.
CUTE_HOST_DEVICE ExpertKind
classify_expert(int32_t M, int32_t tiny_max, MidMask const &mid_mask) {
  if (M <= 0) {
    return ExpertKind::Empty;
  }
  if (M <= tiny_max) {
    return ExpertKind::Tiny;
  }
  return mid_mask_has(mid_mask, M) ? ExpertKind::Mid : ExpertKind::Normal;
}

// A TINY expert's small-M band tile: its bucket slot (GreedyGrid::tiny_bucket_of_slot) and the tile count.
struct GreedyBandTile {
  int32_t slot;
  int32_t m_tiles;
};

// A single leftover rounded up the normal ladder: tiny_small floor, small, medium, else large.
// Compile-time bucket M's, so a degenerate ladder (medium == small) folds away.
template <int32_t LargeM, int32_t MediumM, int32_t SmallM, int32_t TinySmallM>
CUTE_HOST_DEVICE int32_t greedy_single_leftover(int32_t rem) {
  if (rem <= TinySmallM) {
    return TinySmallM;
  }
  if (rem <= SmallM) {
    return SmallM;
  }
  if (rem <= MediumM) {
    return MediumM;
  }
  return LargeM;
}

// The LOOK-2 tail: the last two tiles of an expert with num_full >= 1 and tail_rem > 0 take the
// least-padding plan that covers LargeM + tail_rem rows:
//   A = [LargeM, single_leftover(tail_rem)]
//   B = the least-total pair [a, b], a >= b, of {Large, Medium, Small}; a tie takes the smaller b.
// Returns the two tail heights in increasing row order (the second tile starts at first_m).
struct GreedyTailPlan { int32_t first_m; int32_t second_m; };
template <int32_t LargeM, int32_t MediumM, int32_t SmallM, int32_t TinySmallM>
CUTE_HOST_DEVICE GreedyTailPlan greedy_tail_plan(int32_t tail_rem) {
  // Needs 0 < tail_rem < LargeM, so rows to cover stay below 2 * LargeM and the LL pair always covers.
  const int32_t min_cover_rows = LargeM + tail_rem;
  const int32_t leftover =
      greedy_single_leftover<LargeM, MediumM, SmallM, TinySmallM>(tail_rem);
  // a >= b pairs in increasing sum: SS, MS, MM, LS, LM, LL; the first that covers wins, breaking
  // ties toward the smaller second tile.
  int32_t a = LargeM, b = LargeM;
  if (LargeM + MediumM >= min_cover_rows)  { a = LargeM;  b = MediumM; }
  if (LargeM + SmallM >= min_cover_rows)   { a = LargeM;  b = SmallM; }
  if (MediumM + MediumM >= min_cover_rows) { a = MediumM; b = MediumM; }
  if (MediumM + SmallM >= min_cover_rows)  { a = MediumM; b = SmallM; }
  if (SmallM + SmallM >= min_cover_rows)   { a = SmallM;  b = SmallM; }
  // Strict `<`, not `<=`: on a tie the balanced pair schedules better across XeCores.
  if (LargeM + leftover < a + b) {
    return {LargeM, leftover};
  }
  return {a, b};
}

// A NORMAL expert's M-tiles all at one height (large or medium, whichever pads less; a tie keeps
// large), the last one partial. Avoids a lopsided split where one expert's tiles drift apart and
// its B slice is read from HBM again.
struct GreedyEqualSplit { int32_t tile_m; int32_t m_tiles; };
CUTE_HOST_DEVICE constexpr GreedyEqualSplit greedy_equal_split(int32_t M, int32_t large_m,
                                                               int32_t medium_m) {
  const int32_t large_tiles  = cute::ceil_div(M, large_m);
  const int32_t medium_tiles = cute::ceil_div(M, medium_m);
  if (medium_tiles * medium_m < large_tiles * large_m) {
    return {medium_m, medium_tiles};
  }
  return {large_m, large_tiles};
}

// The equal split replaces the LOOK-2 tail when the launch has many experts and it pads no more
// rows than the tail pair. Only for the 256/192 ladder, and not for W4A8 (4-bit weights under
// 8-bit activations), where it loses.
inline constexpr int32_t kEqualSplitMinExperts = 128;
inline constexpr int32_t kEqualSplitLargeM = 256;
template <class ElementA, class ElementB>
inline constexpr bool kGreedyEqualSplitFor =
    !(cute::sizeof_bits_v<ElementB> < cute::sizeof_bits_v<ElementA>);

// MID-expert tail. Mixed Mid heights in one expert (LOOK-2's [256, 192]) let its M-tiles drift
// apart over a long K loop; once the weights no longer stay in L2 the shared B slice is read
// twice. Above this weight size the least-total EQUAL pair covering LargeM + tail_rem (SS, MM,
// LL) wins instead; below it, the extra padding loses.
constexpr int64_t kEqualMidTailMinWeights = int64_t(1) << 31;   // num_experts * N * K, in elements

CUTE_HOST_DEVICE constexpr bool equal_mid_tail(int32_t num_experts, int32_t N, int32_t K) {
  return int64_t(num_experts) * N * K >= kEqualMidTailMinWeights;
}

// The equal pair of a MID expert's tail: the least-total equal pair covering LargeM + tail_rem.
template <int32_t LargeM, int32_t MediumM, int32_t SmallM>
CUTE_HOST_DEVICE GreedyTailPlan greedy_equal_tail(int32_t tail_rem) {
  const int32_t min_cover_rows = LargeM + tail_rem;
  if (SmallM + SmallM >= min_cover_rows) {
    return {SmallM, SmallM};
  }
  if (MediumM + MediumM >= min_cover_rows) {
    return {MediumM, MediumM};
  }
  return {LargeM, LargeM};
}

// A launch's tiles: one TiledMMA per bucket, given in TileId order, and the Config's small-M bands
// (deepklox::moe::GreedySmallMBands). A bucket's height and width are its MMA's: kBucketM<Id>,
// kBucketN<Id>. The kernel runs a tile with Mma<its TileId>.
template <class Bands, class... MmasInTileIdOrder>
struct GreedyTiles {
  static_assert(sizeof...(MmasInTileIdOrder) == 11, "one MMA per TileId");
  using SmallMBands = Bands;
  template <TileId Id>
  using Mma = std::tuple_element_t<static_cast<int>(Id), std::tuple<MmasInTileIdOrder...>>;
  template <TileId Id>
  static constexpr int32_t kBucketM = get<0>(decltype(Mma<Id>{}.tile_mnk()){});
  template <TileId Id>
  static constexpr int32_t kBucketN = get<1>(decltype(Mma<Id>{}.tile_mnk()){});
  static constexpr bool every_bucket_n_multiple_of(int64_t elements) {
    return []<size_t... I>(std::index_sequence<I...>, int64_t e) {
      return ((kBucketN<static_cast<TileId>(I)> % e == 0) && ...);
    }(std::make_index_sequence<sizeof...(MmasInTileIdOrder)>{}, elements);
  }
  // The workgroup's thread count, the same for every bucket.
  static constexpr int kThreads = int(cute::size(Mma<TileId::NormalExpertLargeBucket>{}.get_thr_layout_vmnk()));
};

// One expert's tiles, decided once from its M (GreedyGrid::expert_tiles): its kind, its grid
// (m_tiles x n_tiles) and the bucket of each M-tile. The M-tiles before tail_start are full tiles
// of full_tile_m rows; from tail_start on come the tail tiles, one or two (a single-tile expert
// is a tail of one at row 0). tail_start == m_tiles: no tail.
struct GreedyExpertTiles {
  ExpertKind kind = ExpertKind::Empty;
  int32_t m_tiles = 0;
  int32_t n_tiles = 0;
  TileId full_tile_id = TileId::NormalExpertLargeBucket;
  int32_t full_tile_m = 0;
  int32_t tail_start = 0;
  TileId tail_first_id = TileId::NormalExpertLargeBucket;
  TileId tail_second_id = TileId::NormalExpertLargeBucket;
  int32_t tail_first_m = 0;   // the second tail tile starts this many rows after the first

  static CUTE_HOST_DEVICE uint32_t tiles_of(int32_t m_tiles, int32_t n_tiles) {
    return static_cast<uint32_t>(m_tiles) * static_cast<uint32_t>(n_tiles);
  }
  CUTE_HOST_DEVICE uint32_t tiles() const { return tiles_of(m_tiles, n_tiles); }
  // M-tile m_tile's first row within the expert, and its bucket.
  CUTE_HOST_DEVICE void m_tile(int32_t m_tile, int32_t &m_offset, TileId &tile_id) const {
    if (m_tile < tail_start) {
      m_offset = m_tile * full_tile_m;
      tile_id = full_tile_id;
      return;
    }
    const bool second = m_tile > tail_start;
    m_offset = tail_start * full_tile_m + (second ? tail_first_m : 0);
    tile_id = second ? tail_second_id : tail_first_id;
  }
};

// One expert's M-tile decision, below the bucket step: the M-tile count, from GreedyGrid::m_plan.
// NORMAL / MID leave their tail height undecided (tail_rem) for fill_peeled_buckets to name.
// Every field here is exactly what pack_m_plan stores (GreedyGrid), so the packed SLM word is a
// plain bit-split of this struct.
struct GreedyMPlan {
  int32_t m_tiles = 0;
  int32_t full_tile_m = 0;    // NORMAL equal_split only: its one tile_m, covering the whole expert
  bool equal_split = false;   // NORMAL only: full_tile_m covers the whole expert, no tail
  int32_t tail_rem = 0;       // NORMAL / MID peeled only. 0: no tail (tail_start() == m_tiles).
                              // m_tiles == 1: the whole M (no full tile exists). else: the rows
                              // past the last full tile, for fill_peeled_buckets's LOOK-2 pair.
  int32_t tiny_slot = 0;      // TINY only: the small-M band's bucket (GreedyGrid::tiny_bucket_of_slot)

  // The M-tile index the tail starts at (m_tiles: no tail). The one rule every producer of this
  // plan (tiny_m_plan, peeled_m_plan's equal split / exact multiple / single leftover / LOOK-2
  // tail) agrees with, so it is derived here once instead of re-decided downstream.
  CUTE_HOST_DEVICE int32_t tail_start() const {
    if (tail_rem == 0) {
      return m_tiles;   // TINY, equal_split, or exactly num_full large tiles
    }
    return m_tiles == 1 ? 0 : m_tiles - 2;   // a single leftover tile, or a two-tile LOOK-2 tail
  }
};

// A launch's tile rules, for the kernel and the host: the expert kind of an M, and an expert's
// tiles (expert_tiles). A uniform-M kernel (KKind Tiny / Mid / Normal) knows the kind at compile
// time, so only that kind's rules compile in. Each kind tiles N at its large bucket's width; a
// NORMAL expert's floor (TinyExpertSmallBucket) is narrower and runs its normal-width N tile as
// tiny-width sub-tiles (GreedyTileScheduler). NoMid (Config::no_mid): a narrow-N flavor without
// the Mid kind. EqualSplit (kGreedyEqualSplitFor): whether NORMAL experts may take the equal split.
template <GreedyKind KKind, bool NoMid, bool EqualSplit, class Tiles>
struct GreedyGrid {
  static constexpr GreedyKind kKind = KKind;
  static constexpr bool kHasTinyExperts = KKind == GreedyKind::All || KKind == GreedyKind::Tiny;
  static constexpr bool kHasMidExperts = (KKind == GreedyKind::All || KKind == GreedyKind::Mid) && !NoMid;
  static constexpr bool kHasNormalExperts = KKind == GreedyKind::All || KKind == GreedyKind::Normal;

  using Bands = typename Tiles::SmallMBands;
  // The workgroup's thread count (build_greedy_decode_plan's subgroup split).
  static constexpr int kThreads = Tiles::kThreads;
  // Only a config whose bands use the huge slot instantiates its tile.
  static constexpr bool kUsesTinyExpertHugeBucket = [] {
    for (int band = 0; band < Bands::count; ++band)
      if (Bands::slot[band] == 4 || Bands::few_experts_slot[band] == 4) {
        return true;
      }
    return false;
  }();

  // Whether this kernel can run a tile of bucket Id (the kernel compiles only those).
  template <TileId Id>
  static constexpr bool kRuns =
      (Id == TileId::TinyExpertTinyBucket || Id == TileId::TinyExpertMediumBucket ||
       Id == TileId::TinyExpertLargeBucket)                ? kHasTinyExperts
    : (Id == TileId::TinyExpertHugeBucket)                 ? kHasTinyExperts && kUsesTinyExpertHugeBucket
    : (Id == TileId::TinyExpertSmallBucket)                ? kHasTinyExperts || kHasNormalExperts
    : (Id == TileId::MidExpertLargeBucket || Id == TileId::MidExpertMediumBucket ||
       Id == TileId::MidExpertSmallBucket)                 ? kHasMidExperts
                                                           : kHasNormalExperts;

  static_assert(Tiles::template kBucketN<TileId::NormalExpertMediumBucket> == Tiles::template kBucketN<TileId::NormalExpertLargeBucket> &&
                Tiles::template kBucketN<TileId::NormalExpertSmallBucket> == Tiles::template kBucketN<TileId::NormalExpertLargeBucket>,
                "the normal buckets share one N grid");
  static_assert(Tiles::template kBucketN<TileId::MidExpertMediumBucket> == Tiles::template kBucketN<TileId::MidExpertLargeBucket> &&
                Tiles::template kBucketN<TileId::MidExpertSmallBucket> == Tiles::template kBucketN<TileId::MidExpertLargeBucket>,
                "the mid buckets share one N grid");
  static_assert(Tiles::template kBucketN<TileId::TinyExpertTinyBucket> == Tiles::template kBucketN<TileId::TinyExpertLargeBucket> &&
                Tiles::template kBucketN<TileId::TinyExpertSmallBucket> == Tiles::template kBucketN<TileId::TinyExpertLargeBucket> &&
                Tiles::template kBucketN<TileId::TinyExpertMediumBucket> == Tiles::template kBucketN<TileId::TinyExpertLargeBucket>,
                "the tiny buckets share one N grid");
  // A NORMAL expert takes the floor only when it is shorter than its small bucket (bucket_of picks
  // Small at equal heights), so a Normal N tile narrower than the Tiny one needs a floor no shorter.
  static constexpr bool kNormalUsesFloor =
      Tiles::template kBucketM<TileId::TinyExpertSmallBucket> < Tiles::template kBucketM<TileId::NormalExpertSmallBucket>;
  static_assert(!kNormalUsesFloor ||
                    Tiles::template kBucketN<TileId::NormalExpertLargeBucket> %
                            Tiles::template kBucketN<TileId::TinyExpertSmallBucket> == 0,
                "a normal N tile is a whole number of the floor's tiny-width sub-tiles");
  // A NORMAL expert's floor tile runs its normal-width N tile as this many tiny-width sub-tiles.
  static constexpr int32_t kFloorSubtilesN =
      kNormalUsesFloor ? Tiles::template kBucketN<TileId::NormalExpertLargeBucket> /
                             Tiles::template kBucketN<TileId::TinyExpertSmallBucket>
                       : 1;
  static_assert(!NoMid || (cute::is_same_v<typename Tiles::template Mma<TileId::MidExpertLargeBucket>,
                                           typename Tiles::template Mma<TileId::NormalExpertLargeBucket>> &&
                           cute::is_same_v<typename Tiles::template Mma<TileId::MidExpertMediumBucket>,
                                           typename Tiles::template Mma<TileId::NormalExpertMediumBucket>> &&
                           cute::is_same_v<typename Tiles::template Mma<TileId::MidExpertSmallBucket>,
                                           typename Tiles::template Mma<TileId::NormalExpertSmallBucket>>),
                "a flavor without a Mid kind fills its Mid buckets with the normal tiles");
  static_assert(!NoMid || KKind != GreedyKind::Mid, "a flavor without a Mid kind has no Mid-kind kernel");

  // Only a grid that actually classifies at run time (the All kind, with a Mid kind to classify
  // into) reads its mid mask; every other grid's member is the empty stand-in (EmptyMidMask), so
  // there is nothing to copy in by value.
  static constexpr bool kReadsMidMask = KKind == GreedyKind::All && !NoMid;
  using MidMaskMember = cute::conditional_t<kReadsMidMask, MidMask, EmptyMidMask>;

  int32_t num_experts;
  int32_t normal_n_tiles, mid_n_tiles, tiny_n_tiles;   // each kind's N-tile count
  bool equal_mid_tail;                                 // MID tails take the equal pair
  MidMaskMember mid_mask;   // by value: four words in registers, only when kReadsMidMask

  CUTE_HOST_DEVICE GreedyGrid(int32_t experts, int32_t N, int32_t K, MidMask const &mask)
      : num_experts(experts),
        normal_n_tiles(n_tiles_of<TileId::NormalExpertLargeBucket>(N)),
        mid_n_tiles(n_tiles_of<TileId::MidExpertLargeBucket>(N)),
        tiny_n_tiles(n_tiles_of<TileId::TinyExpertLargeBucket>(N)),
        equal_mid_tail(deepklox::moe::kernel::equal_mid_tail(experts, N, K)),
        mid_mask(mask) {}

  // The expert kind of M. A uniform-M kernel's kind is fixed at compile time.
  CUTE_HOST_DEVICE ExpertKind kind_of(int32_t M) const {
    if constexpr (KKind == GreedyKind::Tiny) {
      return (M <= 0) ? ExpertKind::Empty : ExpertKind::Tiny;
    } else if constexpr (KKind == GreedyKind::Mid) {
      return (M <= 0) ? ExpertKind::Empty : ExpertKind::Mid;
    } else if constexpr (KKind == GreedyKind::Normal) {
      return (M <= 0) ? ExpertKind::Empty : ExpertKind::Normal;
    } else if constexpr (NoMid) {
      return classify_expert(M, Bands::tiny_max, MidMask{});
    } else {
      return classify_expert(M, Bands::tiny_max, mid_mask);
    }
  }

  // kind's N-tile count, already cached from N (distinct from the private n_tiles_of<Id> below).
  CUTE_HOST_DEVICE int32_t cached_n_tiles(ExpertKind kind) const {
    if constexpr (kHasTinyExperts) {
      if (kind == ExpertKind::Tiny) {
        return tiny_n_tiles;
      }
    }
    if constexpr (kHasMidExperts) {
      if (kind == ExpertKind::Mid) {
        return mid_n_tiles;
      }
    }
    return normal_n_tiles;
  }

  // The expert's M-tile decision (GreedyMPlan): kind -> num_full / tail_rem -> m_tiles. The one
  // rule expert_tiles and the decode plan build share (tile_count(M) counts its m_tiles directly).
  CUTE_HOST_DEVICE GreedyMPlan m_plan(ExpertKind kind, int32_t M) const {
    if (kind == ExpertKind::Empty) {
      return GreedyMPlan{};
    }
    if constexpr (kHasTinyExperts) {
      if (kind == ExpertKind::Tiny) {
        return tiny_m_plan(M);
      }
    }
    if constexpr (kHasMidExperts) {
      if (kind == ExpertKind::Mid) {
        return peeled_m_plan<TileId::MidExpertLargeBucket, TileId::MidExpertMediumBucket,
                             TileId::MidExpertSmallBucket, TileId::MidExpertSmallBucket>(M);
      }
    }
    if constexpr (kHasNormalExperts) {
      return peeled_m_plan<TileId::NormalExpertLargeBucket, TileId::NormalExpertMediumBucket,
                           TileId::NormalExpertSmallBucket, TileId::TinyExpertSmallBucket>(M);
    }
    return GreedyMPlan{};
  }

  // kind and m_plan turned into the full GreedyExpertTiles: bucket_of runs here, the one place it does.
  CUTE_HOST_DEVICE GreedyExpertTiles tiles_from_plan(ExpertKind kind, GreedyMPlan const &plan) const {
    GreedyExpertTiles tiles;
    tiles.kind = kind;
    if (kind == ExpertKind::Empty) {
      return tiles;
    }
    tiles.n_tiles = cached_n_tiles(kind);
    tiles.m_tiles = plan.m_tiles;
    tiles.tail_start = plan.tail_start();
    if constexpr (kHasTinyExperts) {
      if (kind == ExpertKind::Tiny) {
        const GreedyTinyBucket bucket = tiny_bucket_of_slot(plan.tiny_slot);
        tiles.full_tile_id = bucket.tile_id;
        tiles.full_tile_m = bucket.tile_m;
        return tiles;
      }
    }
    if constexpr (kHasMidExperts) {
      if (kind == ExpertKind::Mid) {
        fill_peeled_buckets<TileId::MidExpertLargeBucket, TileId::MidExpertMediumBucket,
                            TileId::MidExpertSmallBucket, TileId::MidExpertSmallBucket>(tiles, plan);
        return tiles;
      }
    }
    fill_peeled_buckets<TileId::NormalExpertLargeBucket, TileId::NormalExpertMediumBucket,
                       TileId::NormalExpertSmallBucket, TileId::TinyExpertSmallBucket>(tiles, plan);
    return tiles;
  }

  // PACKED PLAN: an expert's kind and GreedyMPlan in one 32-bit SLM word, so find_work's
  // expert-change branch reads back what the plan build already decided instead of calling
  // kind_of / m_plan again. Layout, low to high bit: kind (2 bits) | equal_split (1 bit) |
  // value (kPlanValueBits bits) | m_tiles (the rest). value holds whichever of tail_rem (NORMAL /
  // MID), equal-split full_tile_m (NORMAL), or tiny_slot (TINY) applies, since no kind needs more
  // than one at once.
  static constexpr int32_t kPlanValueBits = 9;
  static constexpr int32_t kPlanValueShift = 3;
  static constexpr int32_t kPlanMTilesShift = kPlanValueShift + kPlanValueBits;
  static_assert(kPlanMTilesShift + 20 == 32, "the packed plan word must use all 32 bits");
  // The largest NORMAL/MID large-bucket M this launch's Tiles can have: a tail_rem or an
  // equal-split full_tile_m is always below it.
  static constexpr int32_t kMaxPeeledLargeM =
      Tiles::template kBucketM<TileId::NormalExpertLargeBucket> >
              Tiles::template kBucketM<TileId::MidExpertLargeBucket>
          ? Tiles::template kBucketM<TileId::NormalExpertLargeBucket>
          : Tiles::template kBucketM<TileId::MidExpertLargeBucket>;
  static_assert(kMaxPeeledLargeM - 1 < (1 << kPlanValueBits),
                "raise kPlanValueBits: a NORMAL/MID tail_rem does not fit the packed plan's value field");
  // tiny_bucket_of_slot's slot count: every TINY tiny_slot is below it, whatever this launch's
  // band count.
  static constexpr int32_t kTinySlots = 5;
  static_assert(kTinySlots - 1 < (1 << kPlanValueBits),
                "raise kPlanValueBits: a TINY tiny_slot does not fit the packed plan's value field");

  // kind + plan -> one SLM word (build_greedy_decode_plan, once per expert).
  CUTE_HOST_DEVICE uint32_t pack_m_plan(ExpertKind kind, GreedyMPlan const &plan) const {
    const uint32_t value = kind == ExpertKind::Tiny
        ? static_cast<uint32_t>(plan.tiny_slot)
        : static_cast<uint32_t>(plan.equal_split ? plan.full_tile_m : plan.tail_rem);
    return static_cast<uint32_t>(kind) |
           (static_cast<uint32_t>(plan.equal_split) << 2) |
           (value << kPlanValueShift) |
           (static_cast<uint32_t>(plan.m_tiles) << kPlanMTilesShift);
  }

  // The SLM word -> kind + plan (find_work's expert-change branch, once per landed expert).
  CUTE_HOST_DEVICE void unpack_m_plan(uint32_t word, ExpertKind &kind, GreedyMPlan &plan) const {
    kind = static_cast<ExpertKind>(word & 0x3u);
    const bool equal_split = ((word >> 2) & 0x1u) != 0;
    const uint32_t value = (word >> kPlanValueShift) & ((1u << kPlanValueBits) - 1u);
    plan = GreedyMPlan{};
    plan.m_tiles = static_cast<int32_t>(word >> kPlanMTilesShift);
    plan.equal_split = equal_split;
    if (kind == ExpertKind::Tiny) {
      plan.tiny_slot = static_cast<int32_t>(value);
    } else if (equal_split) {
      plan.full_tile_m = static_cast<int32_t>(value);
    } else {
      plan.tail_rem = static_cast<int32_t>(value);
    }
  }

  // The expert's tiles: M -> kind -> plan -> buckets. Empty (M <= 0) has none.
  CUTE_HOST_DEVICE GreedyExpertTiles expert_tiles(int32_t M) const {
    const ExpertKind kind = kind_of(M);
    return tiles_from_plan(kind, m_plan(kind, M));
  }

  // kind + plan -> tile count, with no bucket_of or tail rule: the one place that reads
  // GreedyMPlan::m_tiles into a tile count, so tile_count(M) and the dynamic-M plan build
  // (build_greedy_decode_plan's PlanOfM callback) take it from the very m_plan call they
  // already made.
  CUTE_HOST_DEVICE uint32_t tile_count(ExpertKind kind, GreedyMPlan const &plan) const {
    if (kind == ExpertKind::Empty) {
      return 0;
    }
    return GreedyExpertTiles::tiles_of(plan.m_tiles, cached_n_tiles(kind));
  }

  // expert_tiles(M).tiles() without deciding the buckets: the dynamic-M scan's step, run for every
  // expert the scan passes. Counts m_tiles straight from M instead of building the GreedyMPlan,
  // which costs more on dynamic-M rows that scan many experts. test_greedy_tile_rules checks it
  // equals expert_tiles(M).tiles() for every M.
  CUTE_HOST_DEVICE uint32_t tile_count(int32_t M) const {
    const ExpertKind kind = kind_of(M);
    if (kind == ExpertKind::Empty) {
      return 0;
    }
    if constexpr (kHasTinyExperts) {
      if (kind == ExpertKind::Tiny) {
        return GreedyExpertTiles::tiles_of(band_tile(M).m_tiles, tiny_n_tiles);
      }
    }
    if constexpr (kHasMidExperts) {
      if (kind == ExpertKind::Mid) {
        return GreedyExpertTiles::tiles_of(peeled_m_tiles<TileId::MidExpertLargeBucket>(M), mid_n_tiles);
      }
    }
    if constexpr (kHasNormalExperts) {
      constexpr int32_t large_m = Tiles::template kBucketM<TileId::NormalExpertLargeBucket>;
      const int32_t num_full = M / large_m;
      const int32_t tail_rem = M - num_full * large_m;
      GreedyEqualSplit split{};
      const int32_t m_tiles = num_full > 0 && takes_equal_split(M, num_full, tail_rem, split)
                                  ? split.m_tiles
                                  : peeled_m_tiles<TileId::NormalExpertLargeBucket>(M);
      return GreedyExpertTiles::tiles_of(m_tiles, normal_n_tiles);
    }
    return 0;
  }

  // A FastDivmod divisor for a tile count that may be 0 (an empty uniform launch).
  static CUTE_HOST_DEVICE int32_t divisor_of(int32_t tile_count) {
    return tile_count > 0 ? tile_count : 1;
  }

 private:
  template <TileId Id>
  static CUTE_HOST_DEVICE int32_t n_tiles_of(int32_t N) {
    return cute::ceil_div(N, Tiles::template kBucketN<Id>);
  }

  // NORMAL / MID M-tile count without the equal split: the full tiles of the Large bucket, then one
  // for the rest (peeled_m_plan's m_tiles when it takes no equal split).
  template <TileId Large>
  static CUTE_HOST_DEVICE int32_t peeled_m_tiles(int32_t M) {
    constexpr int32_t large_m = Tiles::template kBucketM<Large>;
    const int32_t num_full = M / large_m;
    return num_full + (M - num_full * large_m > 0 ? 1 : 0);
  }

  // TINY: m_tiles full tiles of the bucket of its small-M band (band_tile already names it).
  CUTE_HOST_DEVICE GreedyMPlan tiny_m_plan(int32_t M) const {
    const GreedyBandTile band = band_tile(M);
    GreedyMPlan plan;
    plan.m_tiles = band.m_tiles;
    plan.tiny_slot = band.slot;
    return plan;
  }

  // NORMAL and MID M-tile count: full tiles of the kind's large bucket, then one more for the
  // rest, unless a NORMAL expert's tail takes the equal split instead. Leaves the tail height (if
  // any) undecided, for fill_peeled_buckets.
  template <TileId Large, TileId Medium, TileId Small, TileId Floor>
  CUTE_HOST_DEVICE GreedyMPlan peeled_m_plan(int32_t M) const {
    constexpr int32_t large_m = Tiles::template kBucketM<Large>;
    GreedyMPlan plan;
    const int32_t num_full = M / large_m;
    const int32_t tail_rem = M - num_full * large_m;
    if (num_full == 0) {
      plan.m_tiles = 1;
      plan.tail_rem = M;   // no full tile at all: the single leftover's input, decided later
      return plan;
    }
    plan.m_tiles = num_full;
    if (tail_rem == 0) {
      return plan;   // tail_rem stays 0: tail_start() == m_tiles, no tail
    }
    if constexpr (Large == TileId::NormalExpertLargeBucket) {
      GreedyEqualSplit split{};
      if (takes_equal_split(M, num_full, tail_rem, split)) {
        plan.equal_split = true;
        plan.full_tile_m = split.tile_m;
        plan.m_tiles = split.m_tiles;
        return plan;
      }
    }
    plan.m_tiles = num_full + 1;
    plan.tail_rem = tail_rem;   // the LOOK-2 (or equal-mid) pair's input, decided later
    return plan;
  }

  // NORMAL / MID: names plan.tail_rem's height(s) as buckets, running greedy_single_leftover or
  // the tail pair here, once, for the landed expert only.
  template <TileId Large, TileId Medium, TileId Small, TileId Floor>
  CUTE_HOST_DEVICE void fill_peeled_buckets(GreedyExpertTiles &tiles, GreedyMPlan const &plan) const {
    constexpr int32_t large_m = Tiles::template kBucketM<Large>;
    constexpr int32_t medium_m = Tiles::template kBucketM<Medium>;
    constexpr int32_t small_m = Tiles::template kBucketM<Small>;
    constexpr int32_t floor_m = Tiles::template kBucketM<Floor>;
    if (plan.equal_split) {
      tiles.full_tile_id = bucket_of<Large, Medium, Small, Floor>(plan.full_tile_m);
      tiles.full_tile_m = plan.full_tile_m;
      return;
    }
    tiles.full_tile_id = Large;
    tiles.full_tile_m = large_m;
    if (plan.tail_rem == 0) {
      return;   // M a whole number of Large tiles: no tail
    }
    if (plan.m_tiles == 1) {
      // num_full was 0: a single tile, the whole M as one leftover height (no full tile exists).
      const int32_t leftover = greedy_single_leftover<large_m, medium_m, small_m, floor_m>(plan.tail_rem);
      tiles.tail_first_id = bucket_of<Large, Medium, Small, Floor>(leftover);
      tiles.tail_first_m = leftover;
      return;
    }
    GreedyTailPlan tail;
    if constexpr (Large == TileId::MidExpertLargeBucket) {
      tail = equal_mid_tail ? greedy_equal_tail<large_m, medium_m, small_m>(plan.tail_rem)
                            : greedy_tail_plan<large_m, medium_m, small_m, floor_m>(plan.tail_rem);
    } else {
      tail = greedy_tail_plan<large_m, medium_m, small_m, floor_m>(plan.tail_rem);
    }
    tiles.tail_first_id = bucket_of<Large, Medium, Small, Floor>(tail.first_m);
    tiles.tail_first_m = tail.first_m;
    tiles.tail_second_id = bucket_of<Large, Medium, Small, Floor>(tail.second_m);
  }

  // Whether a NORMAL expert takes the equal split (kEqualSplitMinExperts experts or more, a tail,
  // and the split pads no more rows than the LOOK-2 tail), and the split. num_full / tail_rem come
  // from the caller (peeled_m_plan already divided M by the Large bucket; this does not redo it).
  CUTE_HOST_DEVICE bool takes_equal_split(int32_t M, int32_t num_full, int32_t tail_rem,
                                         GreedyEqualSplit &split) const {
    constexpr int32_t large_m = Tiles::template kBucketM<TileId::NormalExpertLargeBucket>;
    if constexpr (EqualSplit && large_m == kEqualSplitLargeM) {
      constexpr int32_t medium_m = Tiles::template kBucketM<TileId::NormalExpertMediumBucket>;
      constexpr int32_t small_m = Tiles::template kBucketM<TileId::NormalExpertSmallBucket>;
      constexpr int32_t floor_m = Tiles::template kBucketM<TileId::TinyExpertSmallBucket>;
      if (num_experts < kEqualSplitMinExperts || tail_rem == 0) {
        return false;
      }
      const GreedyTailPlan tail = greedy_tail_plan<large_m, medium_m, small_m, floor_m>(tail_rem);
      split = greedy_equal_split(M, large_m, medium_m);
      return split.tile_m * split.m_tiles <= (num_full - 1) * large_m + tail.first_m + tail.second_m;
    } else {
      return false;
    }
  }

  // A bucket height -> its bucket. When two heights coincide (medium == small) the tile shapes
  // are identical, so either bucket is correct.
  template <TileId Large, TileId Medium, TileId Small, TileId Floor>
  static CUTE_HOST_DEVICE TileId bucket_of(int32_t bucket_m) {
    if (bucket_m >= Tiles::template kBucketM<Large>) {
      return Large;
    }
    if (bucket_m >= Tiles::template kBucketM<Medium>) {
      return Medium;
    }
    if (bucket_m >= Tiles::template kBucketM<Small>) {
      return Small;
    }
    return Floor;
  }

  // SMALL-M BANDS: a TINY expert's bucket is that of the first band whose top covers M (Bands:
  // each band's top M, ascending, the slot of its tiny bucket, 0 = tiny .. 4 = huge, and the slot
  // a launch of few experts runs instead). A band whose top is at most its bucket's M runs one tile.
  // kTinySlots (above) is this mapping's slot count.
  // The slot -> (TileId, bucket M) mapping is a switch, not a table, so every case's TileId and
  // bucket M stay compile-time constants; tiles_from_plan's TINY case reads it with a run-time
  // slot (a packed plan carries only the slot), and tile_of_slot below folds the same switch at
  // compile time since its Slot is a template parameter.
  struct GreedyTinyBucket { TileId tile_id; int32_t tile_m; };
  static CUTE_HOST_DEVICE constexpr GreedyTinyBucket tiny_bucket_of_slot(int32_t slot) {
    switch (slot) {
      case 0:  return {TileId::TinyExpertTinyBucket, Tiles::template kBucketM<TileId::TinyExpertTinyBucket>};
      case 1:  return {TileId::TinyExpertSmallBucket, Tiles::template kBucketM<TileId::TinyExpertSmallBucket>};
      case 2:  return {TileId::TinyExpertMediumBucket, Tiles::template kBucketM<TileId::TinyExpertMediumBucket>};
      case 3:  return {TileId::TinyExpertLargeBucket, Tiles::template kBucketM<TileId::TinyExpertLargeBucket>};
      default: return {TileId::TinyExpertHugeBucket, Tiles::template kBucketM<TileId::TinyExpertHugeBucket>};
    }
  }
  template <int Band, int Slot>
  static CUTE_HOST_DEVICE GreedyBandTile tile_of_slot(int32_t M) {
    constexpr int32_t tile_m = tiny_bucket_of_slot(Slot).tile_m;
    const int32_t m_tiles = (Bands::top_m[Band] <= tile_m) ? 1 : cute::ceil_div(M, tile_m);
    return {Slot, m_tiles};
  }
  template <int Band>
  CUTE_HOST_DEVICE GreedyBandTile tile_of_band(int32_t M) const {
    if constexpr (Bands::few_experts_slot[Band] == Bands::slot[Band]) {
      return tile_of_slot<Band, Bands::slot[Band]>(M);
    } else {
      return (num_experts <= Bands::few_experts_max[Band])
                    ? tile_of_slot<Band, Bands::few_experts_slot[Band]>(M)
                    : tile_of_slot<Band, Bands::slot[Band]>(M);
    }
  }

 public:
  // The band tile of a TINY expert (0 < M <= Bands::tiny_max).
  template <int Band = 0>
  CUTE_HOST_DEVICE GreedyBandTile band_tile(int32_t M) const {
    if constexpr (Band + 1 == Bands::count) {
      return tile_of_band<Band>(M);
    } else {
      return (M <= Bands::top_m[Band]) ? tile_of_band<Band>(M) : band_tile<Band + 1>(M);
    }
  }
};

// DYNAMIC-M plan in SLM: tile, A/D-row and padded-scale-row exclusive prefix sums over the
// experts (num_experts + 1 entries each), one packed kind_plan word per expert (num_experts
// entries, GreedyGrid::pack_m_plan -- every expert classified and M-planned once, at the plan
// build, instead of again at its expert change), plus one subgroup-chunk total per prefix-sum
// array (build_greedy_decode_plan, greedy_tile_scheduler.hpp). A tile finds its expert by binary
// search instead of a serial walk over every expert.
// Every greedy Config's workgroup is 32 subgroups; raise this if a Config ever uses more.
inline constexpr int32_t kGreedyDecodePlanMaxSubgroups = 32;
CUTE_HOST_DEVICE constexpr int32_t greedy_decode_plan_words(int32_t num_experts) {
  return 4 * num_experts + 3 + 3 * kGreedyDecodePlanMaxSubgroups;
}
// The mixed order needs at least 1/kMixMinHotShareInv of the tiles hot.
inline constexpr uint32_t kMixMinHotShareInv = 3;
// The mixed tile order's hot-tile prefix, after the plan: E + 1 words plus one chunk total a subgroup.
CUTE_HOST_DEVICE constexpr int32_t greedy_mix_plan_words(int32_t num_experts) {
  return num_experts + 1 + kGreedyDecodePlanMaxSubgroups;
}

// Work stealing: work-item 0 claims the next tile from counter[0] and hands it to the workgroup
// through two SLM slots used in turn, so a slot is rewritten only after the barrier of the claim
// in between (one slot races; sycl::group_broadcast goes through private memory).
inline constexpr int32_t kGreedyClaimWords = 2;

// Whether a work-stealing kernel also compiles the decode plan, and so whether the host picks the
// small-N plan (want_decode_plan): the scaled kernels only.
CUTE_HOST_DEVICE constexpr bool greedy_steals_with_decode_plan(bool scaled) { return scaled; }

// tile_counter is {next tile, workgroups done}, two device ints zeroed once and reset by each
// launch's last workgroup. Only the kernels built with WorkStealing = true read it.
struct GreedySchedule {
  int32_t *tile_counter = nullptr;
  bool work_stealing = false;
  int32_t store_spins = 0;   // delay after each D store (greedy_store_spins)
  int32_t a_rows = 0;        // rows of A; > 0 lets tiny tiles read a full tile of A rows
  // Mixed tile order: experts over this many rows are hot, their tiles spread evenly through the
  // claim order when they are at least a third of the tiles. 0: expert order. Needs the plan.
  int32_t mix_hot_rows = 0;
};

} // namespace deepklox::moe::kernel
