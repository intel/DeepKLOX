/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include "../../../namespace_config.h"
#include "../common/types.hpp"

#include <cstdint>

// SLM layout and named-barrier partition for H-split with 512-D BF16 KV:
//   - 16-SG WholeTok    : 4-slot ring in 185.1 KiB SLM with 14 named barriers.
//   - 32-SG IntraCore32 : 3-slot ring per half in 277.6 KiB SLM with 23 named
//     barriers. On the final split token, Half 1 overlays the 128 KiB O merge
//     buffer + 1 KiB reduction metadata onto its own finished SLM region.

namespace FLASH_NAMESPACE {
namespace bf16_hsplit {

using namespace common;

constexpr uint32_t kSubGroups = 16u;
constexpr uint32_t kWgSize = kSubgroupSize * kSubGroups;

// BF16 KV slot: [16 chunks of 32 D][4 LD groups][8 keys x 32 D bf16 = 512 B]
// followed by per-key bias (0 / -inf) as [4 LD groups][16 floats] (256 B).
constexpr uint32_t kKBytes = kChunks * 2048u;
constexpr uint32_t kBiasOff = kKBytes;
constexpr uint32_t kKSlotBytes = kKBytes + 256u;

// Compact 14 KiB P/S slot: P [2 key halves][64 heads][16 keys bf16], rescale
// factors + moved flags, last-tile partial row sums, reference max, true max,
// and S [4 head groups][4 key blocks][8 keys][16 heads f32] at 6 KiB.
constexpr uint32_t kPBytes = 14336u;
constexpr uint32_t kFacOff = 4096u;
constexpr uint32_t kInvOff = 4608u;
constexpr uint32_t kRefOff = 5120u;
constexpr uint32_t kMaxOff = 5376u;
constexpr uint32_t kSOff = 6144u;

template <bool IntraCore32, uint32_t Heads = 64u, uint32_t Chunks = kChunks,
          bool SplitK = false, bool V32 = false>
struct HSplitLayout {
  static_assert(Heads == 64u || Heads == 32u || Heads == 16u,
                "HSplitLayout supports Heads in {16, 32, 64}");
  static_assert(!IntraCore32 || (Heads == 64u && !SplitK),
                "IntraCore32 requires Heads == 64 and !SplitK");
  static_assert(Chunks == kChunks || Chunks == kChunks576,
                "HSplitLayout supports Chunks in {16, 18}");

  static constexpr uint32_t kLdSgs = 4u;
  static constexpr uint32_t kQkSgs = Heads / 16u;
  static constexpr uint32_t kPvSgs = Heads / 8u;
  static constexpr uint32_t kWgSubGroups = kLdSgs + kQkSgs + kPvSgs;
  static constexpr uint32_t kWgThreads = kSubgroupSize * kWgSubGroups;
  static constexpr uint32_t kWgsPerCore =
      (Heads == 64u) ? (IntraCore32 ? 1u : 2u) : (Heads == 32u ? 3u : 4u);

  static constexpr uint32_t kKBytesC = Chunks * 2048u;
  static constexpr uint32_t kBiasOffC = kKBytesC;
  static constexpr uint32_t kScaleOffC = kBiasOffC + 256u;
  static constexpr uint32_t kKSlotBytesC = kKBytesC + 256u + (V32 ? 1024u : 0u);

  // V3.2 stores 4 scale-group copies of P, sized tightly to Heads (64->4 KiB,
  // 32->2 KiB, 16->1 KiB per copy) so H=16 stays <= 96 KiB/WG (4 WGs/core).
  static constexpr uint32_t kPCopyBytes = V32 ? (Heads * 64u) : 4096u;
  static constexpr uint32_t kPKhStride = kPCopyBytes / 2u;
  static constexpr uint32_t kPMetaOff = V32 ? (4u * kPCopyBytes - 4096u) : 0u;

  // Three V32 WholeTok slots fit in 192 KiB per WG. IntraCore32 needs
  // two per half so the merge metadata does not overlap the P-slot stats.
  static constexpr uint32_t kSlots =
      (Heads < 64u || (V32 && IntraCore32) || (SplitK && Chunks > kChunks))
          ? 2u
          : ((IntraCore32 || SplitK || Chunks > kChunks) ? 3u : 4u);
  static constexpr uint32_t kPBytesH = kPMetaOff + kSOff + kQkSgs * 2048u;
  static constexpr uint32_t kPOff = kSlots * kKSlotBytesC;
  static constexpr uint32_t kHalfBytes = kSlots * (kKSlotBytesC + kPBytesH);
  // IntraCore32 overlays the 128 KiB O merge buffer + 1 KiB metadata onto
  // Half 1's finished SLM (pad Half 1 when kHalfBytes < 132,096 B, e.g. V32).
  static constexpr uint32_t kMergeMinBytes = 8u * 16384u + 1024u;
  static constexpr uint32_t kMergeOff = kHalfBytes;
  static constexpr uint32_t kMergeMetaOff = kMergeOff + 8u * 16384u;
  static constexpr uint32_t kHalf1Bytes =
      (kHalfBytes >= kMergeMinBytes) ? kHalfBytes : kMergeMinBytes;
  static constexpr uint32_t kSlmBytes =
      IntraCore32 ? (kHalfBytes + kHalf1Bytes) : kHalfBytes;
  // +64 B headroom to align the dynamic scratch base to a 64-byte cache line.
  static constexpr uint32_t kScratchBytes = kSlmBytes + 64u;

  // Named barriers per half:
  //   - Heads == 64 && !SplitK: kSlots each for K_READY, K_DONE, P_READY plus
  //     2 ping-pong P_SHARED barriers (8 for 2-slot V32, 11 for 3-slot, 14 for
  //     4-slot, 17/23 for IntraCore32).
  //   - Heads < 64 || SplitK  : kSlots=2 -> 2 each for K_READY/K_DONE/P_READY
  //     plus 1 two-way P_SHARED sync barrier (7 barriers total, fits B8 @ 2-4
  //     WGs/core).
  static constexpr uint32_t kKReady = 1u;
  static constexpr uint32_t kKDone = 1u + kSlots;
  static constexpr uint32_t kPReady = 1u + 2u * kSlots;
  static constexpr uint32_t kPShared = 1u + 3u * kSlots;
  static constexpr uint32_t kHalfBarIds =
      (Heads < 64u || SplitK) ? (3u * kSlots + 1u) : (3u * kSlots + 2u);
  static constexpr uint32_t kMergeBar = 1u + 2u * kHalfBarIds;
};

} // namespace bf16_hsplit
} // namespace FLASH_NAMESPACE
