// Copyright (C) 2026 Intel Corporation, All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <algorithm>
#include <cstdint>
#include <sycl/sycl.hpp>

#include "../../runner/moe_api.hpp"

namespace deepklox::moe::mxfp4_down {

// MXFP4W2: the mxfp4 down entry. MXFP4: its wide prefill tiles
// (greedy_mxfp4_aligned.cpp).
enum class GreedyDtype { MXFP4, MXFP4W2 };

constexpr bool is_mxfp4(GreedyDtype dtype) {
  return dtype == GreedyDtype::MXFP4 || dtype == GreedyDtype::MXFP4W2;
}

// Prepacked B (see mainloop/xe_moe_prepacked_b.hpp): the weights are stored as the DPAS B register image and land in the
// MMA fragment with plain 2D loads, without the VNNI/transpose load and the
// register reorder. Gated by B element width; each gate changes the weight
// layout the kernel expects, so it must match the host prepack, which asks
// greedy_b_prepack_group() through xe3_grouped_gemm_b_prepack_group.
#ifndef MOE_PREPACKED_B_LOAD_MXFP4
  #define MOE_PREPACKED_B_LOAD_MXFP4 1
#endif
// K atoms per prepack group, stored back to back per 16-wide N block; must
// divide the dtype's K tile in DPAS atoms.
#ifndef MOE_PREPACKED_B_ATOM_GROUP_MXFP4
  #define MOE_PREPACKED_B_ATOM_GROUP_MXFP4 1
#endif

// K atoms per prepack group of the weights, 0 when the kernel reads B
// unpacked.
constexpr int greedy_b_prepack_group(GreedyDtype) {
  return MOE_PREPACKED_B_LOAD_MXFP4 ? MOE_PREPACKED_B_ATOM_GROUP_MXFP4 : 0;
}

// How the caller picks between the two tile handouts. Default dispatches per
// shape; the other two pin one schedule.
enum class GreedyScheduler { Default, Static, Dynamic };

// What every greedy kernel captures.
struct GreedyKernelArguments {
  const void* a;
  const void* sa;
  const void* b;
  const void* sb;
  const float* bias;
  void* d;
  const int* counts;
  int n, k, groups;
  // Per-expert counts stay on the device, but the packed row total is known
  // on the host and bounds the largest possible uniform expert.
  int64_t total_rows;
  // A single device int32, zero-initialized before every launch, used as the
  // shared atomic work-stealing counter that drives cross-core (dynamic) tile
  // scheduling on top of the greedy row-bucketed tile-shape selection.
  int32_t* tile_counter;
  // Selects how absolute tile indices are handed out across workgroups:
  // dynamic atomic work-stealing (true) or a fixed grid stride (false). The
  // greedy row-bucketed tile shapes are identical either way.
  bool dynamic_scheduler;
  bool stream_d;
  // K extent of each expert's B. Equals k, except for prepacked weights whose
  // K is not a whole prepack group: their image is zero-padded to one.
  int b_k;
  // A-scale elements a row (K groups) and the element alignment of each
  // expert block of the A-scale surface (DeepKLOX: 64 bytes).
  int scale_k = 1;
  int scale_align = 1;
};

// Which kernel of an MXFP4 split launch runs the tiles (see launch_greedy).
enum class GreedyDecodeGate : int {
  None,     // not split
  Prefill,  // prefill kernel: exits when every expert fits one Tiny row tile
  Decode    // general kernel: runs only its decode schedule
};

// A launch's arguments: the kernels' plus what only some of them capture.
struct GreedyArguments : GreedyKernelArguments {
  // Byte offset from counts to the layer's compacted decode plan in device
  // memory, 0 for none (see shares_decode_plan): the MXFP4 w13 launch writes
  // the plan, the w2 launch of the same layer reads it instead of building
  // its own. Only the MXFP4 kernels capture it, so no other dtype's kernel
  // arguments change; and as 4 bytes, not a pointer, theirs keep their size.
  int plan_offset = 0;
  // The caller asked for "static" or "dynamic": the device keeps that handout.
  bool scheduler_pinned = false;
  // The plan was written before the launch (remap_hidden_states).
  bool plan_ready = false;
  // MXFP4 split launch half; captured by the MXFP4 kernels only.
  GreedyDecodeGate decode_gate = GreedyDecodeGate::None;
  // Device facts (moe_pre_setup); host-side only.
  MoeDevice device;
};

// The decode plan a GreedyArguments::plan_offset locates.
inline int* shared_plan(const int* counts, int plan_offset) {
  return reinterpret_cast<int*>(
      reinterpret_cast<std::uintptr_t>(counts) + std::intptr_t(plan_offset));
}

// The w2 launch's tile counter, in the shared plan after the active count:
// the w13 launch zeroes it with the plan, so w2 needs no counter fill.
constexpr int shared_plan_counter(int groups) { return 4 * groups + 1; }

// Whether a layer's w13 and w2 launches share the compacted decode plan
// (greedy::PlanRecord per active expert, then the active count). Both see
// the same counts, so the plan is the same; it is only defined when every
// expert fits one Tiny row tile, which the host knows from a decode-sized row
// total or from the token count (a token routes to an expert at most once).
// A w13 launch sharing the plan never splits, so it always writes the plan.
constexpr bool
shares_decode_plan(int64_t total_rows, int groups, int64_t num_tokens) {
  return total_rows > 0 && total_rows < int64_t(groups) * kDecodeMaxRows &&
         (total_rows <= kDecodeMaxRows ||
          (num_tokens > 0 && num_tokens <= kDecodeMaxRows));
}

// Rows an expert may hold on the MXFP4 decode launchers.
constexpr int kMxfp4DecodeMaxRows = 32;
constexpr int kMxfp4DecodeW2MaxKTiles = 4;
constexpr int64_t kMxfp4DecodeW2MinTiles = 64;

// Whether an MXFP4 launch runs on kernel/xe_moe_decode_mxfp4.hpp.
inline bool mxfp4_decode_takes(
    GreedyDtype dtype,
    int n,
    int k,
    int groups,
    int64_t total_rows,
    int num_tokens,
    bool bias,
    bool plan_ready) {
  // The launchers need prepacked B (MOE_PREPACKED_B_LOAD_MXFP4).
  if (!MOE_PREPACKED_B_LOAD_MXFP4 || !is_mxfp4(dtype) || bias ||
      total_rows <= 0)
    return false;
  const int64_t max_rows =
      num_tokens > 0 ? std::min<int64_t>(total_rows, num_tokens) : total_rows;
  if (max_rows > kMxfp4DecodeMaxRows) return false;
  // 512-wide tiles.
  return k % 128 == 0 && k / 128 <= kMxfp4DecodeW2MaxKTiles && n % 512 == 0 &&
         std::min<int64_t>(groups, total_rows) * (n / 512) >=
             kMxfp4DecodeW2MinTiles;
}

// num_tokens: as in greedy_wants_dynamic(). Host-side only.
template <GreedyDtype Dtype>
void launch_greedy(sycl::queue& stream, GreedyArguments args, int num_tokens);

// Whether GreedyScheduler::Default resolves to the dynamic handout. Needs the
// dtype's tile geometry, so it is instantiated alongside launch_greedy(); the
// caller runs it first so a static launch never allocates the tile counter.
// num_tokens is the routed token count before the topk expansion, 0 when the
// caller does not know it.
template <GreedyDtype Dtype>
bool greedy_wants_dynamic(
    MoeDevice const& device,
    int n,
    int k,
    int groups,
    int64_t total_rows,
    int num_tokens);

}  // namespace deepklox::moe::mxfp4_down
