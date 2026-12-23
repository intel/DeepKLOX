/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include "types.hpp"

#include <cstdint>
#include <cute/tensor.hpp>

// Shared 96 KiB/half SLM building blocks reused by bf16_dsplit and splitk:
//   - 16-SG WholeTok    : 1 half  =  98,304 B ( 96 KiB) -> 2 WGs/XeCore
//   - 32-SG IntraCore32 : 2 halves = 196,608 B (192 KiB) -> 1 WG/XeCore

namespace FLASH_NAMESPACE {
namespace common {

constexpr uint32_t slm_align_up(uint32_t value, uint32_t alignment) {
  return ((value + alignment - 1u) / alignment) * alignment;
}

inline constexpr uint32_t kRingSlots = 2;
inline constexpr uint32_t kSlmBankPad = 64;
inline constexpr uint32_t kSlmAlign512 = 512;
inline constexpr uint32_t kBf16Bytes = 2;
inline constexpr uint32_t kF32Bytes = 4;
inline constexpr uint32_t kU32Bytes = 4;
inline constexpr uint32_t kHeadF32Bytes = kHeads * kF32Bytes; // 256

// Per-region sizes and bank-conflict-free strides
inline constexpr uint32_t kSlmKVChunkBytes = kTile * kScaleGroup; // 1024 B
inline constexpr uint32_t kSlmKVSlotBytes =
    kChunks * kSlmKVChunkBytes;                               // 16,384 B
inline constexpr uint32_t kSlmKScSlotBytes = kChunks * kTile; // 512 B
inline constexpr uint32_t kSlmMaskSlotBytes = kSlmBankPad;    // 64 B

inline constexpr uint32_t kSlmSSlotBytes =
    kSubgroupSize * kTile * kF32Bytes; // 2048 B
inline constexpr uint32_t kSlmSSgStride =
    kRingSlots * kSlmSSlotBytes + kSlmBankPad;                // 4160 B
inline constexpr uint32_t kSlmSGuardBytes = 4u * kSlmBankPad; // 256 B

inline constexpr uint32_t kSlmPSgDataBytes =
    kSubgroupSize * kTile * kBf16Bytes; // 1024 B
inline constexpr uint32_t kSlmPSgStride =
    kSlmPSgDataBytes + kSlmBankPad; // 1088 B
inline constexpr uint32_t kSlmPSlotBytes =
    kSlmPSgStride * kHeadBlocks; // 4352 B

inline constexpr uint32_t kSlmFFlagSlotBytes = kSlmBankPad; // 64 B

inline constexpr uint32_t kEpiTileD = 64;
inline constexpr uint32_t kSlmEpiDataBytes =
    kSubgroupSize * kEpiTileD * kBf16Bytes; // 2048 B
inline constexpr uint32_t kSlmEpiStride =
    kSlmEpiDataBytes + kSlmBankPad; // 2112 B

// IntraCore32 / SplitK1 2-pass FP32 partial-O layout overlaid on [0..65535] of
// each half: 8 PV SGs x 2 head blocks/pass x 2 D_v chunks x [16 heads x 32 D_v
// FP32 = 2048 B] = 65,536 B.
inline constexpr uint32_t kSlmPoF32ChunkBytes =
    kSubgroupSize * kScaleGroup * kF32Bytes; // 2048 B
inline constexpr uint32_t kSlmPoF32ChunksPerPvPass = 4u;
inline constexpr uint32_t kSlmPoF32PvStride =
    kSlmPoF32ChunksPerPvPass * kSlmPoF32ChunkBytes; // 8192 B

inline constexpr uint32_t kSegDescBytes = 32;
inline constexpr uint32_t kSlmHalfBytes = 96u * 1024u; // 96.00 KiB per half

// Top 4 x 256 B of each 96 KiB half hold IntraCore32 / SplitK1 reduction stats.
inline constexpr uint32_t kSlmPSUM = kSlmHalfBytes - 4u * kHeadF32Bytes;
inline constexpr uint32_t kSlmPMREF = kSlmPSUM + kHeadF32Bytes;
inline constexpr uint32_t kSlmPMAX = kSlmPMREF + kHeadF32Bytes;
inline constexpr uint32_t kSlmNSplit = kSlmPMAX + kHeadF32Bytes;
static_assert(kSlmNSplit + kHeadF32Bytes == kSlmHalfBytes);

inline constexpr uint32_t kUnsplitSlot = 0xFFFFFFFFu;

struct alignas(kSegDescBytes) SegDesc {
  uint32_t tok;
  uint32_t len_idx;
  uint32_t t_begin;
  uint32_t t_end;
  uint32_t slot;
  uint32_t pad[3];
};
static_assert(sizeof(SegDesc) == kSegDescBytes);

struct PrologueHdr {
  uint32_t sr0_bit;
  uint32_t seg_end;
};
static_assert(sizeof(PrologueHdr) <= kSegDescBytes);

template <bool IntraCore32> struct PersistentTraits {
  static constexpr int SUBGROUP_SIZE = int(kSubgroupSize);
  static constexpr int NUM_SUBGROUPS = IntraCore32 ? 32 : 16;
  static constexpr int NUM_THREADS = NUM_SUBGROUPS * SUBGROUP_SIZE;

  struct alignas(kSlmBankPad) SharedStorage {
    uint8_t data[IntraCore32 ? (2u * kSlmHalfBytes) : kSlmHalfBytes];
  };
  static constexpr size_t SharedStorageSize = sizeof(SharedStorage);
};

} // namespace common
} // namespace FLASH_NAMESPACE
