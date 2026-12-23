/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include "../common/slm.hpp"

#include <cstdint>
#include <cute/tensor.hpp>

// 96 KiB/half SLM layout for the D-split FP8-SLM BF16 prefill kernel
// (4 LD+SMX / 4 D-split QK / 8 PV, 2 WGs/XeCore):
//   - KV stays in SLM as raw 16 KiB MXFP8 + 512 B scales (2 ring slots).
//   - 4 QK SGs partition D=512 (128 D/SG), dequantize K in-register via
//     cute::XE_BDPAS_TT, accumulate FP32 partial logits into 1-slot S_partial
//     [hb=4, d_id=4] (33.8 KiB), and LD+SMX reduces in FP32 before softmax.
//   - EpiPriv (16.9 KiB) sits above 64 KiB, disjoint from IntraCore32
//   PoSplitF32.

namespace FLASH_NAMESPACE {
namespace bf16_dsplit {

using namespace common;

inline constexpr uint32_t kBf16SlmSPartStride =
    kSlmSSlotBytes + kSlmBankPad; // 2,112 B
inline constexpr uint32_t kBf16SlmSHbStride =
    4u * kBf16SlmSPartStride; // 8,448 B
inline constexpr uint32_t kBf16SlmSTotalBytes =
    kHeadBlocks * kBf16SlmSHbStride; // 33,792 B

inline constexpr uint32_t kBf16SlmKV0 = 0u; // 0 .. 32,767 (2 x 16 KiB FP8)
inline constexpr uint32_t kBf16SlmKSc0 =
    kBf16SlmKV0 + kRingSlots * kSlmKVSlotBytes; // 32,768 .. 33,791 (2 x 512 B)
inline constexpr uint32_t kBf16SlmMask0 =
    kBf16SlmKSc0 + kRingSlots * kSlmKScSlotBytes; // 33,792 .. 33,919 (128 B)
inline constexpr uint32_t kBf16SlmS =
    kBf16SlmMask0 +
    kRingSlots * kSlmMaskSlotBytes; // 33,920 .. 67,711 (33,792 B)
inline constexpr uint32_t kBf16SlmP0 =
    kBf16SlmS + kBf16SlmSTotalBytes; // 67,712 .. 76,415 (8,704 B)
inline constexpr uint32_t kBf16SlmF0 =
    kBf16SlmP0 + kRingSlots * kSlmPSlotBytes; // 76,416 .. 76,927 (512 B)
inline constexpr uint32_t kBf16SlmN =
    kBf16SlmF0 + kRingSlots * kHeadF32Bytes; // 76,928 .. 77,183 (256 B)
inline constexpr uint32_t kBf16SlmFFlag0 =
    kBf16SlmN + kHeadF32Bytes; // 77,184 .. 77,311 (128 B)
inline constexpr uint32_t kBf16SlmEpiPriv =
    slm_align_up(kBf16SlmFFlag0 + kRingSlots * kSlmFFlagSlotBytes,
                 kSlmAlign512); // 77,312 .. 94,207 (16,896 B)
inline constexpr uint32_t kBf16SlmPrologueHdr =
    slm_align_up(kBf16SlmEpiPriv + kPvSgs * kSlmEpiStride, 32u); // 94,208
inline constexpr uint32_t kBf16SlmSegTab =
    kBf16SlmPrologueHdr + kSegDescBytes; // 94,240

inline constexpr uint32_t kBf16SlmPSUM =
    kSlmHalfBytes - 4u * kHeadF32Bytes; // 97,280
inline constexpr uint32_t kBf16SlmPMREF = kBf16SlmPSUM + kHeadF32Bytes;
inline constexpr uint32_t kBf16SlmPMAX = kBf16SlmPMREF + kHeadF32Bytes;
inline constexpr uint32_t kBf16SlmNSplit = kBf16SlmPMAX + kHeadF32Bytes;

inline constexpr uint32_t kBf16MaxSlmSegs =
    (kSlmHalfBytes - kBf16SlmSegTab) / kSegDescBytes; // 127
inline constexpr uint32_t kBf16MaxSlmSegsI32 =
    (kBf16SlmPSUM - kBf16SlmSegTab) / kSegDescBytes; // 95

static_assert(kBf16SlmEpiPriv >= 65536u,
              "EpiPriv must not overlap IntraCore32 PoSplitF32 [0..65535]");
static_assert(kBf16SlmEpiPriv + kPvSgs * kSlmEpiStride <= kBf16SlmPrologueHdr);
static_assert(kBf16MaxSlmSegsI32 >= 64u);

struct DSplitSlmTensors {
  uint32_t half_base;
  uint8_t *raw;

  CUTLASS_DEVICE explicit DSplitSlmTensors(uint8_t *slm_base, uint32_t half_id)
      : half_base(half_id ? kSlmHalfBytes : 0u), raw(slm_base + half_base) {}

  template <typename T> CUTLASS_DEVICE T *ptr(uint32_t off) const {
    return reinterpret_cast<T *>(raw + off);
  }

  // [slot=2, chunk=16, k=32, d=32] of fp8 (32 KiB)
  CUTLASS_DEVICE auto kv_fp8() const {
    return cute::make_tensor(
        cute::make_smem_ptr(ptr<uint8_t>(kBf16SlmKV0)),
        cute::make_layout(
            cute::make_shape(cute::Int<kRingSlots>{}, cute::Int<kChunks>{},
                             cute::Int<kTile>{}, cute::Int<kScaleGroup>{}),
            cute::make_stride(cute::Int<kSlmKVSlotBytes>{},
                              cute::Int<kSlmKVChunkBytes>{},
                              cute::Int<kScaleGroup>{}, cute::Int<1>{})));
  }

  // [slot=2, chunk=16, k=32] of uint8 E8M0 scales (1 KiB)
  CUTLASS_DEVICE auto ksc() const {
    return cute::make_tensor(
        cute::make_smem_ptr(ptr<uint8_t>(kBf16SlmKSc0)),
        cute::make_layout(
            cute::make_shape(cute::Int<kRingSlots>{}, cute::Int<kChunks>{},
                             cute::Int<kTile>{}),
            cute::make_stride(cute::Int<kSlmKScSlotBytes>{}, cute::Int<kTile>{},
                              cute::Int<1>{})));
  }

  // [slot=2, rg=4] of uint32 (inv_mask8 per 8-key row group)
  CUTLASS_DEVICE auto mask() const {
    return cute::make_tensor(
        cute::make_smem_ptr(ptr<uint32_t>(kBf16SlmMask0)),
        cute::make_layout(
            cute::make_shape(cute::Int<kRingSlots>{}, cute::Int<kHeadBlocks>{}),
            cute::make_stride(cute::Int<kSlmMaskSlotBytes / 4u>{},
                              cute::Int<1>{})));
  }

  // [hb=4, d_id=4, bytes=2048] of FP32 partial logits (1-slot, 2112 B stride)
  CUTLASS_DEVICE auto s_partial() const {
    return cute::make_tensor(
        cute::make_smem_ptr(ptr<uint8_t>(kBf16SlmS)),
        cute::make_layout(cute::make_shape(cute::Int<kHeadBlocks>{},
                                           cute::Int<4>{},
                                           cute::Int<kSlmSSlotBytes>{}),
                          cute::make_stride(cute::Int<kBf16SlmSHbStride>{},
                                            cute::Int<kBf16SlmSPartStride>{},
                                            cute::Int<1>{})));
  }

  // [slot=2, hb=4, bytes=1024] (bank-padded 1088 B)
  CUTLASS_DEVICE auto p_tile() const {
    return cute::make_tensor(
        cute::make_smem_ptr(ptr<uint8_t>(kBf16SlmP0)),
        cute::make_layout(
            cute::make_shape(cute::Int<kRingSlots>{}, cute::Int<kHeadBlocks>{},
                             cute::Int<kSlmPSgDataBytes>{}),
            cute::make_stride(cute::Int<kSlmPSlotBytes>{},
                              cute::Int<kSlmPSgStride>{}, cute::Int<1>{})));
  }

  // [slot=2, hb=4, lane=16] of float
  CUTLASS_DEVICE auto f_rescale() const {
    return cute::make_tensor(
        cute::make_smem_ptr(ptr<float>(kBf16SlmF0)),
        cute::make_layout(
            cute::make_shape(cute::Int<kRingSlots>{}, cute::Int<kHeadBlocks>{},
                             cute::Int<kSubgroupSize>{}),
            cute::make_stride(cute::Int<kHeads>{}, cute::Int<kSubgroupSize>{},
                              cute::Int<1>{})));
  }

  // [slot=2, hb=4] of uint32
  CUTLASS_DEVICE auto fflag() const {
    return cute::make_tensor(
        cute::make_smem_ptr(ptr<uint32_t>(kBf16SlmFFlag0)),
        cute::make_layout(
            cute::make_shape(cute::Int<kRingSlots>{}, cute::Int<kHeadBlocks>{}),
            cute::make_stride(cute::Int<kSlmFFlagSlotBytes / 4u>{},
                              cute::Int<1>{})));
  }

  template <uint32_t Off> CUTLASS_DEVICE auto head_f32() const {
    return cute::make_tensor(
        cute::make_smem_ptr(ptr<float>(Off)),
        cute::make_layout(
            cute::make_shape(cute::Int<kHeadBlocks>{},
                             cute::Int<kSubgroupSize>{}),
            cute::make_stride(cute::Int<kSubgroupSize>{}, cute::Int<1>{})));
  }

  CUTLASS_DEVICE auto n_inv_den() const { return head_f32<kBf16SlmN>(); }
  CUTLASS_DEVICE auto psum() const { return head_f32<kBf16SlmPSUM>(); }
  CUTLASS_DEVICE auto pmref() const { return head_f32<kBf16SlmPMREF>(); }
  CUTLASS_DEVICE auto pmax() const { return head_f32<kBf16SlmPMAX>(); }
  CUTLASS_DEVICE auto nsplit() const { return head_f32<kBf16SlmNSplit>(); }

  // [pv=8, bytes=2048] (dedicated non-overlapping, bank-padded 2112 B)
  CUTLASS_DEVICE auto epi_priv() const {
    return cute::make_tensor(
        cute::make_smem_ptr(ptr<uint8_t>(kBf16SlmEpiPriv)),
        cute::make_layout(
            cute::make_shape(cute::Int<kPvSgs>{},
                             cute::Int<kSlmEpiDataBytes>{}),
            cute::make_stride(cute::Int<kSlmEpiStride>{}, cute::Int<1>{})));
  }
  CUTLASS_DEVICE auto epi_priv_split() const { return epi_priv(); }

  // IntraCore32 2-pass FP32 partial-O overlaid on [0..65535]
  CUTLASS_DEVICE auto po_split_f32() const {
    return cute::make_tensor(
        cute::make_smem_ptr(ptr<uint8_t>(0u)),
        cute::make_layout(
            cute::make_shape(cute::Int<kPvSgs>{}, cute::Int<2>{},
                             cute::Int<2>{}, cute::Int<kSlmPoF32ChunkBytes>{}),
            cute::make_stride(cute::Int<kSlmPoF32PvStride>{},
                              cute::Int<2u * kSlmPoF32ChunkBytes>{},
                              cute::Int<kSlmPoF32ChunkBytes>{},
                              cute::Int<1>{})));
  }

  CUTLASS_DEVICE PrologueHdr *prologue_hdr() const {
    return ptr<PrologueHdr>(kBf16SlmPrologueHdr);
  }
  CUTLASS_DEVICE SegDesc *seg_tab() const {
    return ptr<SegDesc>(kBf16SlmSegTab);
  }
};

template <bool IntraCore32> struct DSplitTraits {
  static constexpr int SUBGROUP_SIZE = int(kSubgroupSize);
  static constexpr int NUM_SUBGROUPS = IntraCore32 ? 32 : 16;
  static constexpr int NUM_THREADS = NUM_SUBGROUPS * SUBGROUP_SIZE;
  static constexpr uint32_t kMaxSegs =
      IntraCore32 ? kBf16MaxSlmSegsI32 : kBf16MaxSlmSegs;

  struct SharedStorage {
    alignas(
        64) uint8_t bytes[IntraCore32 ? (2u * kSlmHalfBytes) : kSlmHalfBytes];
  };
  static constexpr size_t SharedStorageSize = sizeof(SharedStorage);
};

} // namespace bf16_dsplit
} // namespace FLASH_NAMESPACE
