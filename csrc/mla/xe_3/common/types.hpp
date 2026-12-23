/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include "../../../flash.h"
#include "../../../namespace_config.h"

#include <cute/tensor.hpp>

#include <cute/arch/mma_xe.hpp>
#include <cutlass/bfloat16.h>
#include <cutlass/float8.h>

#include <cstdint>
#include <type_traits>

// Shared geometry, SIMD16 vector/MMA aliases, and kernel argument structs for
// all persistent MXFP8 Sparse MLA kernels on Intel Xe3P (CRI).

namespace FLASH_NAMESPACE {
namespace common {

// MXFP8 Sparse MLA geometry derived from KVCacheFormat<ModelType::V41>.
using V41KvFormat = KVCacheFormat<ModelType::V41>;
inline constexpr uint32_t kTile = 32;
inline constexpr uint32_t kD = uint32_t(V41KvFormat::kDQk); // 512
inline constexpr uint32_t kD576 = 576u;
inline constexpr uint32_t kHeads = 64;
inline constexpr uint32_t kScaleGroup =
    uint32_t(V41KvFormat::kScaleGroup);                                  // 32
inline constexpr uint32_t kChunks = uint32_t(V41KvFormat::kScaleCount);  // 16
inline constexpr uint32_t kChunks576 = kD576 / kScaleGroup;              // 18
inline constexpr uint32_t kRowBytes = uint32_t(V41KvFormat::kHeadBytes); // 528
inline constexpr uint32_t kRaw512RowBytes =
    uint32_t(KVCacheFormat<ModelType::V32_NO_ROPE_RAW>::kHeadBytes); // 512
inline constexpr uint32_t kMxfp4DataBytes =
    uint32_t(SparseMxfp4Layout::kDataBytes); // 256
inline constexpr uint32_t kMxfp4RowBytes =
    uint32_t(SparseMxfp4Layout::kHeadBytes);              // 272
inline constexpr uint32_t kBf16RowBytes = kD * 2u;        // 1024
inline constexpr uint32_t kBf16_576RowBytes = kD576 * 2u; // 1152
inline constexpr uint32_t kFp8V32RowBytes =
    uint32_t(KVCacheFormat<ModelType::V32>::kHeadBytes); // 656
inline constexpr uint32_t kPageSize = 64;
// Upper bound on power-of-2 page_block_size (2^16 = 65,536 rows/page,
// <= 67.1 MiB within-page byte offset << 4 GiB) so within-page offsets never
// wrap uint32_t in any kernel.
inline constexpr uint32_t kMaxPageShift = 16;

// Compile-time KV format specialization for bf16_hsplit and bf16_splitk.
enum class KvKind : uint8_t {
  kV41Mxfp8 = 0,
  kRaw512 = 1,
  kV41ExtraMxfp4 = 2,
  kBf16_512 = 3,
  kBf16_576 = 4,
  kFp8V32_576 = 5,
};

inline constexpr uint32_t kv_d_qk(KvKind kind) {
  return (kind == KvKind::kBf16_576 || kind == KvKind::kFp8V32_576) ? kD576
                                                                    : kD;
}

inline constexpr uint32_t kv_chunks(KvKind kind) {
  return (kind == KvKind::kBf16_576 || kind == KvKind::kFp8V32_576) ? kChunks576
                                                                    : kChunks;
}

inline constexpr bool kv_is_v32(KvKind kind) {
  return kind == KvKind::kFp8V32_576;
}
inline constexpr uint32_t kSubgroupSize = uint32_t(cute::intel::sg_size); // 16
inline constexpr uint32_t kHeadBlocks = kHeads / kSubgroupSize;           // 4
inline constexpr uint32_t kPvSgs = 8;
inline constexpr float kSmxTau = 8.0f;
inline constexpr uint32_t kSmxTauKeysLog2 = 10u;

// Dynamic softmax headroom matching sparse_mla_prefill_v4: 8.0 for <= 1024 keys
// (32 tiles), +1.0 per doubling above 2^10 keys so sum(P V) fits FP32 for long
// lists at extreme V and dominant sinks remain normal FP32.
CUTLASS_DEVICE inline float smx_tau_for_tiles(uint32_t total_blocks) {
  const uint32_t t = total_blocks > 1u ? (total_blocks - 1u) : 1u;
  const uint32_t keys_log2 = 5u + 32u - sycl::clz(t);
  return kSmxTau + float(keys_log2 > kSmxTauKeysLog2
                             ? (keys_log2 - kSmxTauKeysLog2)
                             : 0u);
}

// Uniform SIMD16 register-vector aliases across all persistent MLA kernels.
using u32x2 = cute::intel::vector_t<uint32_t, 2>;
using u32x4 = cute::intel::vector_t<uint32_t, 4>;
using u32x8 = cute::intel::vector_t<uint32_t, 8>;
using u32x16 = cute::intel::vector_t<uint32_t, 16>;
using f32x2 = cute::intel::vector_t<float, 2>;
using f32x4 = cute::intel::vector_t<float, 4>;
using f32x8 = cute::intel::vector_t<float, 8>;

// Native SYCL-TLA CuTe MMA atoms (SIMD16, Xe3P CRI).
using MmaVDeq = cute::XE_BDPAS_TT<8, cute::bfloat16_t, cute::float_e4m3_t,
                                  cute::float_e4m3_t, cute::bfloat16_t>;
using MmaVDeq4 = cute::XE_BDPAS_TT<8, cute::bfloat16_t, cute::float_e2m1_t,
                                   cute::float_e2m1_t, cute::bfloat16_t>;
using MmaPV =
    cute::XE_DPAS_TT<8, float, cute::bfloat16_t, cute::bfloat16_t, float>;

// Base problem arguments shared by persistent (bf16_dsplit, bf16_hsplit) and
// Split-K1 kernels. Sizes are checked below: ProblemArgs = 128 B,
// PersistentArgs = 168 B.
struct ProblemArgs {
  const cutlass::bfloat16_t *__restrict__ q;
  const uint8_t *__restrict__ kv;
  const uint8_t *__restrict__ extra_kv;
  const int32_t *__restrict__ indices;
  const int32_t *__restrict__ extra_indices;
  const int32_t *__restrict__ topk_length;
  const int32_t *__restrict__ extra_topk_length;

  uint32_t s_kv;
  uint32_t extra_s_kv;
  uint32_t topk;
  uint32_t extra_topk;
  int64_t stride_indices_s_q;
  int64_t stride_extra_indices_s_q;
  float sm_scale_log2;

  uint32_t s_q;
  uint16_t total_blocks;
  // Packed layout metadata:
  //   bits  0..2 : hg_shift (0..5, head_groups = 1 << hg_shift)
  //   bits  3..7 : page_shift (0..16)
  //   bits 8..12 : extra_page_shift (0..16)
  //   bit     13 : has_scales (1 = V4.1 528 B/row, 0 = raw512/bf16)
  //   bit     14 : extra_mxfp4 (1 = V4.1 MXFP4 272 B extra_kv)
  //   bit     15 : is_bf16 (1 = bf16_512 1024 B/row)
  uint16_t layout_bits;
  uint32_t length_rows_mul;
  uint32_t length_rows_shift;
  int64_t stride_kv_block;
  int64_t stride_extra_kv_block;

  // Exact branchless tok / length_rows for all 0 <= tok < 2^31 via
  // host-precomputed multiplier/shift (also handles d == 1 and d >= s_q).
  CUTLASS_DEVICE uint32_t div_length_rows(uint32_t tok) const {
    return uint32_t((uint64_t(tok) * uint64_t(length_rows_mul)) >>
                    length_rows_shift);
  }

  CUTLASS_DEVICE uint32_t hg_shift() const {
    return uint32_t(layout_bits) & 7u;
  }
  CUTLASS_DEVICE uint32_t hg_mask() const { return (1u << hg_shift()) - 1u; }
  CUTLASS_DEVICE uint32_t page_shift() const {
    return (uint32_t(layout_bits) >> 3) & 31u;
  }
  CUTLASS_DEVICE uint32_t page_mask() const {
    return (1u << page_shift()) - 1u;
  }
  CUTLASS_DEVICE uint32_t extra_page_shift() const {
    return (uint32_t(layout_bits) >> 8) & 31u;
  }
  CUTLASS_DEVICE uint32_t extra_page_mask() const {
    return (1u << extra_page_shift()) - 1u;
  }
  CUTLASS_DEVICE uint32_t has_scales() const {
    return (uint32_t(layout_bits) >> 13) & 1u;
  }
  CUTLASS_DEVICE bool extra_mxfp4() const {
    return ((uint32_t(layout_bits) >> 14) & 1u) != 0u;
  }
  CUTLASS_DEVICE bool is_bf16() const {
    return ((uint32_t(layout_bits) >> 15) & 1u) != 0u;
  }
  CUTLASS_DEVICE uint32_t row_bytes() const {
    return is_bf16() ? kBf16RowBytes
                     : (has_scales() ? kRowBytes : kRaw512RowBytes);
  }
};

// Persistent single-launch arguments shared by bf16_dsplit and bf16_hsplit.
struct PersistentArgs : ProblemArgs {
  cutlass::bfloat16_t *__restrict__ out;
  float *__restrict__ max_logits;
  float *__restrict__ lse;
  const float *__restrict__ attn_sink;
  uint32_t num_wgs;
  uint32_t cores;
};

static_assert(std::is_trivially_copyable_v<ProblemArgs>);
static_assert(std::is_trivially_copyable_v<PersistentArgs>);
static_assert(sizeof(ProblemArgs) == 128);
static_assert(sizeof(PersistentArgs) == 168);

} // namespace common
} // namespace FLASH_NAMESPACE
