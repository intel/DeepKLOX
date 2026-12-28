/***************************************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
/*! \file
    \brief The MoE greedy kernel's tile scheduler: which tile runs next (device only).
*/
#pragma once

#include <sycl/sycl.hpp>
#include <cute/util/compat.hpp>
#include <cute/int_tuple.hpp>  // cute::ceil_div

#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/collective/greedy_tile_rules.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/moe_scale_layout.hpp"

namespace deepklox::moe::kernel {
using namespace cute;

// The host value when it was built for this divisor, else the kernel's own. kTrust skips the
// runtime check and takes the host value as is (set per kernel flavor).
template <bool kTrust = false>
CUTE_DEVICE cutlass::FastDivmod greedy_divmod(cutlass::FastDivmod const &pre, int32_t divisor) {
  if constexpr (kTrust) {
    return pre;
  } else {
    return pre.divisor == divisor ? pre : cutlass::FastDivmod(divisor);
  }
}

// Stands in for a fixed-kind kernel's two other kinds' N divmod: n_divmod_for never returns them,
// so greedy_divmod never builds one (no math.inv, no SIMD broadcast) and it holds no register.
struct EmptyNDivmod {
  CUTE_DEVICE constexpr EmptyNDivmod() = default;
  CUTE_DEVICE constexpr EmptyNDivmod(cutlass::FastDivmod const &) {}
};

// The decode plan's three prefix sums plus the packed kind_plan word per expert
// (greedy_decode_plan_words, greedy_tile_rules.hpp).
struct GreedyDecodePlan {
  uint32_t *tiles = nullptr;
  int32_t *rows = nullptr;
  int32_t *scale_a = nullptr;      // scale-A element offsets (ScaleABlock)
  uint32_t *kind_plan = nullptr;   // one GreedyGrid::pack_m_plan word per expert, no sentinel
  uint32_t *hot = nullptr;         // mixed order: hot experts' tile prefix (nullptr: not built)
};

// One expert's tile count and its kind + GreedyMPlan packed into one SLM word
// (GreedyGrid::pack_m_plan): build_greedy_decode_plan's PlanOfM callback returns both from the
// one kind_of / m_plan call, so the plan build and the expert change never run them twice.
struct GreedyDecodePlanExpert {
  uint32_t tiles = 0;
  uint32_t pack = 0;
};

// Every subgroup builds its own contiguous chunk of ceil(E / kSubgroups) experts, one pass of
// `lanes` experts at a time: an exclusive scan per pass gives each expert's prefix within its
// chunk (plan.tiles / plan.rows / plan.scale_a); plan.kind_plan needs no scan, each valid lane
// writes its own pack word straight through. Lane 0 of each subgroup then writes its chunk's
// three totals to SLM, a barrier, and every subgroup adds the sum of the earlier chunks' totals
// to its own entries, turning the per-chunk prefixes into the one plan over all experts. The last
// subgroup also writes plan.*[num_experts] (covers E == 0 and empty chunks). Every work-item must
// call it (it ends on a workgroup barrier). kSubgroups is the workgroup's subgroup count, known
// at compile time from the kernel's Tiles.
template <int32_t kSubgroups, class PlanOfM>
CUTE_DEVICE GreedyDecodePlan build_greedy_decode_plan(int32_t *smem, const int32_t *M_per_expert,
                                                       int32_t num_experts,
                                                       deepklox::moe::ScaleABlock scale_a_block,
                                                       PlanOfM plan_of_m, int32_t hot_rows = 0) {
  static_assert(kSubgroups > 0 && kSubgroups <= kGreedyDecodePlanMaxSubgroups,
                "raise kGreedyDecodePlanMaxSubgroups (greedy_tile_rules.hpp)");
  uint32_t *const hot_words =
      hot_rows > 0 ? reinterpret_cast<uint32_t *>(smem + greedy_decode_plan_words(num_experts)) : nullptr;
  const GreedyDecodePlan plan{reinterpret_cast<uint32_t *>(smem), smem + (num_experts + 1),
                              smem + 2 * (num_experts + 1),
                              reinterpret_cast<uint32_t *>(smem + 3 * (num_experts + 1)), hot_words};
  int32_t *const chunk_totals = smem + 3 * (num_experts + 1) + num_experts;   // 3 * kSubgroups words
  uint32_t *const hot_totals = hot_words != nullptr ? hot_words + num_experts + 1 : nullptr;
  auto item = compat::get_nd_item<3>();
  auto sg = item.get_sub_group();
  const int32_t sg_id = static_cast<int32_t>(sg.get_group_linear_id());
  const int32_t lane = static_cast<int32_t>(sg.get_local_linear_id());
  const int32_t lanes = static_cast<int32_t>(sg.get_local_linear_range());
  const int32_t chunk = cute::ceil_div(num_experts, kSubgroups);
  const int32_t begin = sg_id * chunk < num_experts ? sg_id * chunk : num_experts;
  const int32_t end = begin + chunk < num_experts ? begin + chunk : num_experts;
  uint32_t tiles = 0, hot = 0;
  int32_t rows = 0, scale_a = 0;
  for (int32_t pass_base = begin; pass_base < end; pass_base += lanes) {
    const int32_t e = pass_base + lane;
    const bool valid = e < end;
    const int32_t m = valid ? M_per_expert[e] : 0;
    const GreedyDecodePlanExpert planned = valid ? plan_of_m(m) : GreedyDecodePlanExpert{};
    const uint32_t expert_tiles = planned.tiles;
    const int32_t expert_rows = valid ? m : 0;
    const int32_t expert_scale_a = valid ? scale_a_block.elems(m) : 0;
    const uint32_t tile_prefix = tiles + sycl::exclusive_scan_over_group(sg, expert_tiles, sycl::plus<uint32_t>());
    const int32_t row_prefix = rows + sycl::exclusive_scan_over_group(sg, expert_rows, sycl::plus<int32_t>());
    const int32_t scale_prefix = scale_a + sycl::exclusive_scan_over_group(sg, expert_scale_a, sycl::plus<int32_t>());
    if (valid) {
      plan.tiles[e] = tile_prefix;
      plan.rows[e] = row_prefix;
      plan.scale_a[e] = scale_prefix;
      plan.kind_plan[e] = planned.pack;
    }
    if (hot_words != nullptr) {
      const uint32_t expert_hot = m > hot_rows ? expert_tiles : 0;
      const uint32_t hot_prefix = hot + sycl::exclusive_scan_over_group(sg, expert_hot, sycl::plus<uint32_t>());
      if (valid) {
        plan.hot[e] = hot_prefix;
      }
      hot += sycl::reduce_over_group(sg, expert_hot, sycl::plus<uint32_t>());
    }
    tiles += sycl::reduce_over_group(sg, expert_tiles, sycl::plus<uint32_t>());
    rows += sycl::reduce_over_group(sg, expert_rows, sycl::plus<int32_t>());
    scale_a += sycl::reduce_over_group(sg, expert_scale_a, sycl::plus<int32_t>());
  }
  if (lane == 0) {
    chunk_totals[sg_id] = static_cast<int32_t>(tiles);
    chunk_totals[kSubgroups + sg_id] = rows;
    chunk_totals[2 * kSubgroups + sg_id] = scale_a;
    if (hot_totals != nullptr) {
      hot_totals[sg_id] = hot;
    }
  }
  sycl::group_barrier(item.get_group());
  uint32_t tiles_offset = 0, hot_offset = 0;
  int32_t rows_offset = 0, scale_a_offset = 0;
  if (sg_id > 0) {
    uint32_t t = 0, h = 0;
    int32_t r = 0, sr = 0;
    for (int32_t i = lane; i < sg_id; i += lanes) {
      t += static_cast<uint32_t>(chunk_totals[i]);
      r += chunk_totals[kSubgroups + i];
      sr += chunk_totals[2 * kSubgroups + i];
      h += hot_totals != nullptr ? hot_totals[i] : 0u;
    }
    tiles_offset = sycl::reduce_over_group(sg, t, sycl::plus<uint32_t>());
    rows_offset = sycl::reduce_over_group(sg, r, sycl::plus<int32_t>());
    scale_a_offset = sycl::reduce_over_group(sg, sr, sycl::plus<int32_t>());
    hot_offset = sycl::reduce_over_group(sg, h, sycl::plus<uint32_t>());
  }
  for (int32_t pass_base = begin; pass_base < end; pass_base += lanes) {
    const int32_t e = pass_base + lane;
    if (e < end) {
      plan.tiles[e] += tiles_offset;
      plan.rows[e] += rows_offset;
      plan.scale_a[e] += scale_a_offset;
      if (hot_words != nullptr) {
        plan.hot[e] += hot_offset;
      }
    }
  }
  if (sg_id == kSubgroups - 1) {
    plan.tiles[num_experts] = tiles_offset + tiles;
    plan.rows[num_experts] = rows_offset + rows;
    plan.scale_a[num_experts] = scale_a_offset + scale_a;
    if (hot_words != nullptr) {
      plan.hot[num_experts] = hot_offset + hot;
    }
  }
  sycl::group_barrier(item.get_group());
  return plan;
}

// Expert owning flat tile `idx` (< plan.tiles[num_experts]), searching forward from the previous
// owner `from`: the last e with plan.tiles[e] <= idx, which skips empty experts.
CUTE_DEVICE int32_t greedy_decode_plan_expert(const GreedyDecodePlan &plan, int32_t num_experts,
                                              int32_t from, uint32_t idx) {
  if (idx < plan.tiles[from + 1]) {
    return from;
  }
  int32_t lo = from + 1, hi = num_experts;
  while (lo + 1 < hi) {
    const int32_t mid = (lo + hi) >> 1;
    if (plan.tiles[mid] <= idx) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo;
}

// The work-stealing claim (kGreedyClaimWords, greedy_tile_rules.hpp). The claim slots follow the
// decode plan in the scratch (at the base when there is no plan). Only uniform values: a
// per-work-item leader flag made IGC read the claimed tile per lane, diverging the whole tile loop.
struct GreedyTileClaim {
  int32_t *slots = nullptr;   // kGreedyClaimWords SLM words
  int phase = 0;              // slot of the next claim
};

// Next tile of this workgroup: the grid stride, or (work stealing) grid_size + the claim count,
// so the first grid_size tiles stay statically assigned and every workgroup's indices only grow
// (the plan and scan cursors rely on that). Every work-item must call it.
CUTE_DEVICE uint32_t next_greedy_tile(uint32_t current, uint32_t grid_size, int32_t *counter,
                                      bool work_stealing, GreedyTileClaim &claim) {
  if (!work_stealing) {
    return current + grid_size;
  }
  int32_t *slot = claim.slots + claim.phase;
  claim.phase ^= 1;
  if (compat::get_nd_item<3>().get_local_linear_id() == 0) {   // work-item 0 does the atomic
    *slot = int32_t(grid_size) + cutlass::atomicAdd(counter, int32_t(1));
  }
  sycl::group_barrier(compat::get_nd_item<3>().get_group());
  return uint32_t(*slot);
}

// Called once per workgroup after its tile loop. Every workgroup leaves on a claim past the end,
// so when the last one is out nothing reads counter[0] again: it zeroes both words for the next
// launch on the queue (no per-launch memset, graph-replay safe).
CUTE_DEVICE void release_greedy_tile_counter(int32_t *counter, uint32_t grid_size) {
  if (compat::get_nd_item<3>().get_local_linear_id() != 0) {
    return;
  }
  using AcqRelRef = sycl::atomic_ref<int32_t, sycl::memory_order::acq_rel,
                                     sycl::memory_scope::device,
                                     sycl::access::address_space::global_space>;
  using RelaxedRef = sycl::atomic_ref<int32_t, sycl::memory_order::relaxed,
                                      sycl::memory_scope::device,
                                      sycl::access::address_space::global_space>;
  if (AcqRelRef(counter[1]).fetch_add(1) == int32_t(grid_size) - 1) {
    RelaxedRef(counter[0]).store(0);
    RelaxedRef(counter[1]).store(0);
  }
}

// One tile for the kernel to run.
struct GreedyWork {
  bool valid = false;
  bool expert_changed = false;    // the kernel sets up the expert's tensors
  int32_t expert = 0;
  int32_t rows = 0;               // M of the expert
  int32_t row_offset = 0;         // the expert's first A / D row
  int32_t scale_a_offset = 0;     // the expert's first scale-A element (ScaleABlock)
  int32_t m_offset = 0;           // the tile's first row within the expert
  int32_t n_tile = 0;
  TileId tile_id = TileId::NormalExpertLargeBucket;
};


// The greedy kernel's tile scheduler. The flat tile index walks experts, then M-tiles, then
// N-tiles. An expert's tiles (Grid::expert_tiles) are decided once, at its first tile; the
// dynamic-M scan steps over experts on their tile count alone (Grid::tile_count).
// Per launch:
//   uniform M (Grid::kKind != All)   index -> expert by tiles per expert; mid-run core-ID flip
//   dynamic M (Grid::kKind == All)
//     static         grid stride; forward scan over the experts
//     work stealing  (WorkStealing) atomic claim through the SLM slots; forward scan, or the
//                    decode plan when use_decode_plan and (StealsWithPlan or the mixed order)
//     decode plan    (use_decode_plan) grid stride; decode plan, binary search
// A NORMAL expert's floor tile (TinyExpertSmallBucket) spans one normal-width N tile; the
// scheduler hands out its tiny-width N sub-tiles one by one, and they are not grid tiles.
// StealsWithPlan: greedy_steals_with_decode_plan. TrustHostDivmods: greedy_divmod<kTrust>.
template <class Grid, bool WorkStealing, bool StealsWithPlan, bool TrustHostDivmods>
struct GreedyTileScheduler {
  static constexpr bool kUniformM = Grid::kKind != GreedyKind::All;
  static constexpr bool kSplitsFloorTile = Grid::kHasNormalExperts && Grid::kFloorSubtilesN > 1;

  static_assert(!WorkStealing || !kUniformM, "work stealing is dynamic-M only");

  // A fixed-kind kernel keeps only its own kind's N divmod real (EmptyNDivmod above); the
  // dynamic-M (All) kind keeps all three, one per expert kind.
  static constexpr bool kKeepsNormalNDivmod = !kUniformM || Grid::kKind == GreedyKind::Normal;
  static constexpr bool kKeepsMidNDivmod    = !kUniformM || Grid::kKind == GreedyKind::Mid;
  static constexpr bool kKeepsTinyNDivmod   = !kUniformM || Grid::kKind == GreedyKind::Tiny;
  template <bool kKeep>
  using NDivmodMember = cute::conditional_t<kKeep, cutlass::FastDivmod, EmptyNDivmod>;

  // Skips greedy_divmod (and the FastDivmod it would build) for a member this kernel's kind
  // never reads.
  template <bool kKeep>
  CUTE_DEVICE static NDivmodMember<kKeep> build_n_divmod(cutlass::FastDivmod const &pre, int32_t divisor) {
    if constexpr (kKeep) {
      return greedy_divmod<TrustHostDivmods>(pre, divisor);
    } else {
      return EmptyNDivmod{};
    }
  }

  CUTE_DEVICE GreedyTileScheduler(const int32_t *M_per_expert, int32_t num_experts, int32_t N,
                                  int32_t K, int32_t uniform_m, int32_t mid_max_m,
                                  bool use_decode_plan, int32_t *scratch,
                                  GreedyDivmods const &host_divmods, GreedySchedule const &schedule,
                                  deepklox::moe::ScaleABlock scale_a_block)
      : grid_(num_experts, N, K, mid_max_m),
        normal_n_divmod_(build_n_divmod<kKeepsNormalNDivmod>(host_divmods.normal_n_tiles, grid_.normal_n_tiles)),
        mid_n_divmod_(build_n_divmod<kKeepsMidNDivmod>(host_divmods.mid_n_tiles, grid_.mid_n_tiles)),
        tiny_n_divmod_(build_n_divmod<kKeepsTinyNDivmod>(host_divmods.tiny_n_tiles, grid_.tiny_n_tiles)),
        M_per_expert_(M_per_expert),
        num_experts_(num_experts),
        tile_counter_(schedule.tile_counter),
        scale_a_block_(scale_a_block) {
    const uint32_t wg_id =
        static_cast<uint32_t>(BlockIdxX()) +
        static_cast<uint32_t>(BlockIdxY()) * static_cast<uint32_t>(GridDimX()) +
        static_cast<uint32_t>(BlockIdxZ()) * static_cast<uint32_t>(GridDimX()) *
            static_cast<uint32_t>(GridDimY());
    grid_size_ = static_cast<uint32_t>(GridDimX()) *
                 static_cast<uint32_t>(GridDimY()) *
                 static_cast<uint32_t>(GridDimZ());
    tile_index_ = wg_id;
    if constexpr (kUniformM) {
      // Every expert has the same tiles: decided here, once.
      rows_ = uniform_m;
      expert_ = grid_.expert_tiles(uniform_m);
      n_divmod_ = n_divmod_for(expert_.kind);
      const int32_t tiles_per_expert = static_cast<int32_t>(expert_.tiles());
      tiles_per_expert_divmod_ =
          greedy_divmod<TrustHostDivmods>(host_divmods.tiles_per_expert, Grid::divisor_of(tiles_per_expert));
      // Tile counts stay in the low millions, so 32 bits; both factors fit 16 bits.
      total_tiles_ = static_cast<uint16_t>(num_experts) * static_cast<uint16_t>(tiles_per_expert);
      uniform_scale_a_ = scale_a_block.elems(uniform_m);
      // The flip covers only the waves where every core has a tile, so the mirror tile always
      // exists. tile_index - wg_id is wave * grid_size, so the mirror (grid - 1 - wg_id) is one
      // loop-invariant add (uint32 wraparound is exact for the upper-half wg_id).
      flip_full_waves_ = grid_size_ > 0 ? total_tiles_ / grid_size_ : 0;
      flip_start_wave_ = flip_full_waves_ / 2;
      flip_offset_ = grid_size_ - 1 - 2 * wg_id;
    } else {
      use_decode_plan_ = use_decode_plan;  // the host sets it under the handout only where the plan pays
      if (use_decode_plan_) {
        decode_plan_ = build_greedy_decode_plan<Grid::kThreads / intel::_SGSize::value>(
            scratch, M_per_expert, num_experts, scale_a_block,
            [&](int32_t m) -> GreedyDecodePlanExpert {
              const ExpertKind kind = grid_.kind_of(m);
              const GreedyMPlan m_plan = grid_.m_plan(kind, m);
              return {grid_.tile_count(kind, m_plan), grid_.pack_m_plan(kind, m_plan)};
            },
            schedule.mix_hot_rows);
        if (decode_plan_.hot != nullptr) {
          mix_total_ = decode_plan_.tiles[num_experts];
          mix_hot_ = decode_plan_.hot[num_experts];
          mixed_ = mix_hot_ < mix_total_ && mix_hot_ * kMixMinHotShareInv >= mix_total_;
        }
      } else if (num_experts > 0) {
        scan_to_expert(0);   // the scan cursor's expert, counted before its first tile
      }
      if constexpr (WorkStealing) {
        claim_.slots = scratch + (use_decode_plan_ ? greedy_decode_plan_words(num_experts) +
                                                         (schedule.mix_hot_rows > 0 ? greedy_mix_plan_words(num_experts) : 0)
                                                   : 0);
      }
    }
  }

  CUTE_DEVICE GreedyWork initial_work() { return current_work(); }

  // Every work-item must call it (the claim is a workgroup barrier). A floor tile's next
  // sub-tile comes first: the claim runs once per grid tile, not per sub-tile.
  CUTE_DEVICE GreedyWork next_work() {
    if constexpr (kSplitsFloorTile) {
      if (work_.n_tile + 1 < floor_end_n_tile_) {
        ++work_.n_tile;
        work_.expert_changed = false;
        return work_;
      }
    }
    tile_index_ = next_greedy_tile(tile_index_, grid_size_, tile_counter_, WorkStealing, claim_);
    if constexpr (kUniformM) {
      ++wave_;
    }
    return current_work();
  }

  // After the tile loop.
  CUTE_DEVICE void release_tile_counter() const {
    if constexpr (WorkStealing) {
      release_greedy_tile_counter(tile_counter_, grid_size_);
    }
  }

 private:
  CUTE_DEVICE GreedyWork current_work() {
    work_ = find_work();
    if constexpr (kSplitsFloorTile) {
      start_floor_tile();
    }
    return work_;
  }

  // The grid tile at tile_index_ (valid = false past the last): its expert, then its M-tile and
  // N-tile within the expert's tiles.
  CUTE_DEVICE GreedyWork find_work() {
    GreedyWork work;
    int32_t within;   // the tile's index within its expert
    if constexpr (kUniformM) {
      work.valid = find_uniform_expert(work, within);
    } else if (use_decode_plan_) {
      work.valid = find_planned_expert(work, within);
    } else {
      work.valid = find_scanned_expert(work, within);
    }
    if (!work.valid) {
      return work;
    }
    work.expert_changed = work.expert != current_expert_;
    if constexpr (!kUniformM) {
      if (work.expert_changed) {
        if (use_decode_plan_) {
          // The plan build already classified and planned this expert (pack_m_plan): read its
          // rows off the plan's row prefix and unpack its kind + GreedyMPlan, no M_per_expert_
          // reload and no second kind_of / m_plan call.
          rows_ = decode_plan_.rows[work.expert + 1] - decode_plan_.rows[work.expert];
          ExpertKind kind;
          GreedyMPlan m_plan;
          grid_.unpack_m_plan(decode_plan_.kind_plan[work.expert], kind, m_plan);
          expert_ = grid_.tiles_from_plan(kind, m_plan);
          n_divmod_ = n_divmod_for(expert_.kind);
        } else {
          // The scan path only kept the tile count (scan_to_expert, see its doc comment):
          // recompute the buckets here rather than caching the plan too.
          land_scanned_expert();
        }
      }
    }
    current_expert_ = work.expert;
    work.rows = rows_;
    int32_t m_tile;
    n_divmod_(m_tile, work.n_tile, within);
    expert_.m_tile(m_tile, work.m_offset, work.tile_id);
    return work;
  }

  // The N divmod of a kind's N-tile count. By value: a reference to a member takes the
  // scheduler's address, and IGC then keeps the whole scheduler in per-lane private memory.
  CUTE_DEVICE cutlass::FastDivmod n_divmod_for(ExpertKind kind) const {
    (void)kind;   // unread below for a fixed kind: the kind is Grid::kKind, known without it
    if constexpr (kUniformM) {
      // This kernel's only kind: no runtime compare, and its two EmptyNDivmod siblings never
      // get touched.
      if constexpr (Grid::kKind == GreedyKind::Tiny) {
        return tiny_n_divmod_;
      } else if constexpr (Grid::kKind == GreedyKind::Mid) {
        return mid_n_divmod_;
      } else {
        return normal_n_divmod_;
      }
    } else {
      if constexpr (Grid::kHasTinyExperts) {
        if (kind == ExpertKind::Tiny) {
          return tiny_n_divmod_;
        }
      }
      if constexpr (Grid::kHasMidExperts) {
        if (kind == ExpertKind::Mid) {
          return mid_n_divmod_;
        }
      }
      return normal_n_divmod_;
    }
  }

  // The scan path's landed expert (rows_ > 0): its tiles and its kind's N divmod.
  CUTE_DEVICE void land_scanned_expert() {
    expert_ = grid_.expert_tiles(rows_);
    n_divmod_ = n_divmod_for(expert_.kind);
  }

  // A NORMAL expert's floor tile starts on its first tiny-width N sub-tile; the sub-tiles past
  // N are skipped (the first never is: the normal N tile starts inside N).
  CUTE_DEVICE void start_floor_tile() {
    floor_end_n_tile_ = 0;
    if (work_.valid && expert_.kind == ExpertKind::Normal && work_.tile_id == TileId::TinyExpertSmallBucket) {
      work_.n_tile *= Grid::kFloorSubtilesN;
      const int32_t stripe_end = work_.n_tile + Grid::kFloorSubtilesN;
      floor_end_n_tile_ = stripe_end < grid_.tiny_n_tiles ? stripe_end : grid_.tiny_n_tiles;
    }
  }

  // Uniform M: in the middle waves run the mirror core's tile, so the cores that start on the
  // same experts do not also finish together.
  CUTE_DEVICE bool find_uniform_expert(GreedyWork &work, int32_t &within) const {
    if (tile_index_ >= total_tiles_) {
      return false;
    }
    const bool flip = (wave_ >= flip_start_wave_) & (wave_ < flip_full_waves_);
    const uint32_t source = flip ? (tile_index_ + flip_offset_) : tile_index_;
    tiles_per_expert_divmod_(work.expert, within, static_cast<int32_t>(source));
    work.row_offset = work.expert * rows_;
    work.scale_a_offset = work.expert * uniform_scale_a_;
    return true;
  }

  CUTE_DEVICE bool find_planned_expert(GreedyWork &work, int32_t &within) {
    if (tile_index_ >= decode_plan_.tiles[num_experts_]) {
      return false;
    }
    if (mixed_) {
      // Hot tiles spread evenly over the claim order, the rest in expert order between them.
      const uint64_t g = tile_index_;
      const uint32_t hot_before = static_cast<uint32_t>(g * mix_hot_ / mix_total_);
      const bool hot = static_cast<uint32_t>((g + 1) * mix_hot_ / mix_total_) > hot_before;
      const uint32_t index = hot ? hot_before : tile_index_ - hot_before;
      int32_t lo = 0, hi = num_experts_;
      while (lo + 1 < hi) {
        const int32_t mid = (lo + hi) >> 1;
        if (mix_prefix(hot, mid) <= index) {
          lo = mid;
        } else {
          hi = mid;
        }
      }
      work.expert = lo;
      within = static_cast<int32_t>(index - mix_prefix(hot, lo));
      work.row_offset = decode_plan_.rows[lo];
      work.scale_a_offset = decode_plan_.scale_a[lo];
      return true;
    }
    scan_expert_ = greedy_decode_plan_expert(decode_plan_, num_experts_, scan_expert_, tile_index_);
    work.expert = scan_expert_;
    within = static_cast<int32_t>(tile_index_ - decode_plan_.tiles[work.expert]);
    work.row_offset = decode_plan_.rows[work.expert];
    work.scale_a_offset = decode_plan_.scale_a[work.expert];
    return true;
  }

  // Expert e's first tile in the hot (or the cold) sequence of the mixed order.
  CUTE_DEVICE uint32_t mix_prefix(bool hot, int32_t e) const {
    return hot ? decode_plan_.hot[e] : decode_plan_.tiles[e] - decode_plan_.hot[e];
  }

  // Walks the cursor past every expert whose tiles end before the tile index (it only grows).
  CUTE_DEVICE bool find_scanned_expert(GreedyWork &work, int32_t &within) {
    while (scan_expert_ < num_experts_ && tile_index_ >= scan_tiles_ + scan_expert_tiles_) {
      scan_tiles_ += scan_expert_tiles_;
      scan_rows_ += rows_;
      scan_scale_a_ += scale_a_block_.elems(rows_);
      if (scan_expert_ + 1 < num_experts_) {
        scan_to_expert(scan_expert_ + 1);
      } else {
        ++scan_expert_;
      }
    }
    if (scan_expert_ >= num_experts_) {
      return false;
    }
    work.expert = scan_expert_;
    within = static_cast<int32_t>(tile_index_ - scan_tiles_);
    work.row_offset = scan_rows_;
    work.scale_a_offset = scan_scale_a_;
    return true;
  }

  // Moves the scan cursor to expert e: only its tile count (Grid::tile_count), not its kind or
  // M-plan, so the scan carries one number per expert it passes; find_work's expert_changed
  // branch builds the buckets (grid_.expert_tiles) once it lands on an expert.
  CUTE_DEVICE void scan_to_expert(int32_t e) {
    scan_expert_ = e;
    rows_ = M_per_expert_[e];
    scan_expert_tiles_ = grid_.tile_count(rows_);
  }

  Grid const grid_;
  NDivmodMember<kKeepsNormalNDivmod> const normal_n_divmod_;
  NDivmodMember<kKeepsMidNDivmod> const mid_n_divmod_;
  NDivmodMember<kKeepsTinyNDivmod> const tiny_n_divmod_;
  const int32_t *M_per_expert_;
  int32_t num_experts_;
  int32_t *tile_counter_;
  deepklox::moe::ScaleABlock scale_a_block_;
  uint32_t grid_size_ = 0;
  uint32_t tile_index_ = 0;
  // The current expert (dynamic M: the scan cursor's): its M, its tiles and its kind's N divmod.
  int32_t current_expert_ = -1;
  int32_t rows_ = 0;
  GreedyExpertTiles expert_;
  cutlass::FastDivmod n_divmod_;
  GreedyWork work_;
  int32_t floor_end_n_tile_ = 0;   // one past the floor tile's last sub-tile (kSplitsFloorTile)
  // Uniform M.
  cutlass::FastDivmod tiles_per_expert_divmod_;
  uint32_t total_tiles_ = 0;
  int32_t uniform_scale_a_ = 0;
  uint32_t flip_full_waves_ = 0, flip_start_wave_ = 0, flip_offset_ = 0;
  uint32_t wave_ = 0;
  // Dynamic M.
  bool use_decode_plan_ = false;
  GreedyDecodePlan decode_plan_;
  bool mixed_ = false;
  uint32_t mix_hot_ = 0, mix_total_ = 0;
  int32_t scan_expert_ = 0;
  uint32_t scan_expert_tiles_ = 0;   // the cursor expert's tile count
  uint32_t scan_tiles_ = 0;
  int32_t scan_rows_ = 0;
  int32_t scan_scale_a_ = 0;
  GreedyTileClaim claim_;
};

} // namespace deepklox::moe::kernel
