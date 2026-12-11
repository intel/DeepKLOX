// Copyright (C) 2026 Intel Corporation, All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// Algorithm based on FlashKDA (https://github.com/MoonshotAI/FlashKDA).
#pragma once

#include <cstdint>

namespace kda_flashkda_xe3 {

// Fused but non-persistent: one work-group per (sequence, head) item
// when the item count already fills the Xe-cores, else `Parts`
// work-groups per head so few-item shapes do not leave cores idle.
//
// `launch_fused_parts<Parts>` launches
//     batch_size * num_heads * Parts
// work-groups. Each work-group owns kHeadDim / Parts / kSliceRows8
// recurrence sub-groups and handles 128 / Parts value rows of one
// head. Every work-group also runs its own K1 producer sub-groups,
// so Parts > 1 recomputes K1 once per part for the same head; that
// is the price of filling idle cores, and it only pays off while the
// grid is still below the core count.
//
//    items  Parts  grid = items * Parts   per-head value rows/WG
//    <= 8     4    <= 32                 32
//    <= 16    2    <= 32                 64
//    > 16     1    > 16                 128
//
// The thresholds target grid ~= 32 (the XVE count). With items <= 8
// the grid would otherwise be <= 8 and 24+ cores idle, so paying 4x
// K1 is cheaper than idling. With items > 16 the grid is already
// >= 17 and approaches 32, so Parts > 1 would only duplicate K1
// without filling more cores.
// Fill idle Xe-cores by splitting each (sequence, head) item into work-groups.
constexpr int fused_parts(int64_t items) {
  return items <= 8 ? 4 : items <= 16 ? 2 : 1;
}

}  // namespace kda_flashkda_xe3
