/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include "../../flash.h"
#include "../../flash_common_xpu.hpp"
#include "../../utils.h"

#include "cutlass/device_kernel.h"
#include "cutlass/kernel_hardware_info.hpp"
#include "cutlass/util/packed_stride.hpp"
#include <cute/algorithm/subgroup_algorithms.hpp>
#include <cute/atom/copy_traits_xe_2d.hpp>
#include <cute/tensor.hpp>

#include <cute/util/compat/device.hpp>
#include <cute/util/compat/dims.hpp>
#include <cute/util/compat/launch_policy.hpp>

#include "../../register_policy.h"
#include "../../sycl_launch.h"

#include <limits>

#include "subgroup_utils.hpp"
#include "fp8_lane_dequant.hpp"
#include "mha/xe_3/utils/mha_copy_slm.hpp"

using namespace cute;

namespace FLASH_NAMESPACE {

// Decode dense KernelTraits. Template params mirror the sparse prefill dense
// KernelTraits so the reference-VTiles combined split-M (Q_SPLIT) + split-K
// layout can be reused here:
//   V_SPLIT_       : D_V splits across workgroups (grid Y). 1 = one WG owns the
//                    full D_V (internal VTiles loop) so K is read once/query.
//   B_TOPK_        : topk block size override (0 keeps the decode default 64).
//   NUM_SUBGROUPS_ : subgroup count override (0 keeps the B_H heuristic).
//   Q_SPLIT_       : split the M(query-head) dim across Q_SPLIT subgroup groups.
// Q_SPLIT_=1 (default) reproduces the original decode layout exactly.
template <int B_H_, int V_SPLIT_ = FLASH_MLA_DECODE_V_SPLIT, int B_TOPK_ = 0,
          int NUM_SUBGROUPS_ = 0, int Q_SPLIT_ = 1,
          int D_SPLIT_GROUPS_ = 1>
struct KernelTraits {
  using ElementQ = cutlass::bfloat16_t;
  using ElementKV = cutlass::bfloat16_t;
  using ElementO = cutlass::bfloat16_t;

  using StrideQ = cute::tuple<int, _1, int>;
  using StrideKV = cute::tuple<int, _1, int>;
  using StrideO = cute::tuple<int, _1, int>;

  static constexpr int B_H = B_H_; // h_q block size
  static constexpr int SUBGROUP_SIZE = intel::sg_size;
  static constexpr int NUM_SUBGROUPS =
      NUM_SUBGROUPS_ > 0 ? NUM_SUBGROUPS_ : (B_H > 16 ? (B_H > 32 ? 8 : 4) : 4);
  static constexpr int NUM_THREADS = NUM_SUBGROUPS * SUBGROUP_SIZE;
  static constexpr int B_TOPK = B_TOPK_ > 0 ? B_TOPK_ : 64; // topk block size

  // static constexpr int D_QK = 576;
  static constexpr int D_PE = 64;
  static constexpr int D_V = 512;
  static constexpr int V_SPLIT = V_SPLIT_;
  static_assert(V_SPLIT >= 1, "V_SPLIT must be >= 1");
  static_assert(D_V % V_SPLIT == 0, "D_V must be divisible by V_SPLIT");
  static constexpr int D_V_PER_SPLIT = D_V / V_SPLIT;
  static constexpr int HEAD_DIM_TILE_SIZE = 32;

  // Combined split-M (Q_SPLIT) + split-K subgroup layout, ported from the
  // sparse prefill dense kernel. For B_H<=16, Q_SPLIT>1 splits the subgroups
  // into a Q_SPLIT x (NUM_SUBGROUPS/Q_SPLIT) grid over the (M=query-head,
  // K=B_TOPK) dims, letting one workgroup own the full D_V (V_SPLIT=1) without
  // the split-K-only full-D_V O accumulator spilling: splitting M shrinks the
  // per-subgroup accumulator to (B_H/Q_SPLIT) x D_V. Retaining K-split
  // (KV_SPLIT_SG>1) avoids the pure-split-M private-memory pathology. Q_SPLIT=1
  // reproduces the original <_1,NUM_SUBGROUPS,_1> QK / <_1,_1,NUM_SUBGROUPS>
  // split-K PV layout exactly.
  static_assert(NUM_SUBGROUPS % Q_SPLIT_ == 0,
                "NUM_SUBGROUPS must be divisible by Q_SPLIT");
  static constexpr int Q_SPLIT = Q_SPLIT_;
  static constexpr int KV_SPLIT_SG = NUM_SUBGROUPS / Q_SPLIT;
  static constexpr int D_SPLIT_GROUPS = D_SPLIT_GROUPS_;
  static_assert(D_SPLIT_GROUPS >= 1,
                "D_SPLIT_GROUPS must be positive");
  static_assert(NUM_SUBGROUPS % D_SPLIT_GROUPS == 0,
                "NUM_SUBGROUPS must divide into split-D groups");
  static constexpr int SG_PER_D_GROUP = NUM_SUBGROUPS / D_SPLIT_GROUPS;
  static_assert(D_SPLIT_GROUPS == 1 || B_H % SG_PER_D_GROUP == 0,
                "B_H must divide across each split-D group");

  static constexpr int stages = 1;

  // 576 / 32 = 18
  // Q head packing size = B_H
    static constexpr int QK_TILE_SIZE =
      D_SPLIT_GROUPS > 1 ? 32 : HEAD_DIM_TILE_SIZE;
    using TileShapeQK = Shape<Int<B_H>, Int<B_TOPK>, Int<QK_TILE_SIZE>>;
    using SplitDSubgroupLayoutQK =
      Layout<Shape<Int<SG_PER_D_GROUP>, _1, _1>>;
    using SubgroupLayoutQK = conditional_t<
      (D_SPLIT_GROUPS > 1), SplitDSubgroupLayoutQK,
      conditional_t<(B_H > 16),
            Layout<Shape<Int<NUM_SUBGROUPS>, _1, _1>>,
            Layout<Shape<Int<Q_SPLIT>, Int<KV_SPLIT_SG>, _1>>>>;

    static constexpr int PV_TILE_SIZE =
      D_SPLIT_GROUPS > 1 ? 32 : HEAD_DIM_TILE_SIZE;
    using TileShapePV = Shape<Int<B_H>, Int<PV_TILE_SIZE>, Int<B_TOPK>>;
    using SplitDSubgroupLayoutPV = decltype(make_layout(
      get<0>(SplitDSubgroupLayoutQK{}), Layout<_1, _0>{},
      get<1>(SplitDSubgroupLayoutQK{})));
    using SubgroupLayoutPV = conditional_t<
      (D_SPLIT_GROUPS > 1), SplitDSubgroupLayoutPV,
      conditional_t<(B_H > 16),
            Layout<Shape<Int<NUM_SUBGROUPS>, _1, _1>>,
            Layout<Shape<Int<Q_SPLIT>, _1, Int<KV_SPLIT_SG>>>>>;

  // D_V / 64 = 8 tiles for v_dim
    static_assert(D_V_PER_SPLIT % D_SPLIT_GROUPS == 0,
          "D_V_PER_SPLIT must divide across split-D groups");
    static constexpr int D_V_PER_GROUP = D_V_PER_SPLIT / D_SPLIT_GROUPS;
    using TileShapeOut = Shape<Int<B_H>, Int<D_V_PER_GROUP>>;

  using SmemTileLayoutK = Layout<Shape<Int<B_TOPK>, Int<HEAD_DIM_TILE_SIZE>>,
                                 Stride<Int<HEAD_DIM_TILE_SIZE>, _1>>;
  using SmemTileLayoutV = Layout<Shape<Int<HEAD_DIM_TILE_SIZE>, Int<B_TOPK>>,
                                 Stride<Int<B_TOPK>, _1>>;

  constexpr static int SGTileQ =
      get<0>(shape_div(TileShapeQK{}, shape(SubgroupLayoutQK{})))();
  // bf16 dpas m8n16k16
  // (8, 128, 64) / ((8, 16, 16) * (1, 16, 1)) = (1, 1, 4) iterations per
  // subgroup
  constexpr static int MAX_M_DPAS = 8;
  static_assert(D_SPLIT_GROUPS == 1 || SGTileQ == MAX_M_DPAS,
                "split-D must retain native DPAS M=8");
  using MMAOperation =
      XE_DPAS_TT<cute::gcd(SGTileQ, MAX_M_DPAS), float, bfloat16_t>;
  using TiledMMAQK =
      typename TiledMMAHelper<MMA_Atom<MMAOperation>, Layout<TileShapeQK>,
                              SubgroupLayoutQK>::TiledMMA;
  using TiledMMAPV =
      typename TiledMMAHelper<MMA_Atom<MMAOperation>, Layout<TileShapePV>,
                              SubgroupLayoutPV>::TiledMMA;
};

template <int B_H, int D_QK>
struct FusedDecodeSplitDConfig {
  // Decode always uses the reference wide split: four D groups. D576 uses a
  // balanced 5/5/4/4 QK split; groups 0/1 explicitly consume the extra tile.
  // Keep D_QK in this config's type so future dimension-specific tuning cannot
  // silently diverge from the launch specialization.
  static constexpr int D_SPLIT_GROUPS = 4;
  static constexpr int Q_SPLIT = 1;
  static constexpr int SGS_REQUESTED = (B_H / 8) > 1 ? (B_H / 8) : 1;
  static constexpr int SGS_CAP_BY_THREADS = 32 / D_SPLIT_GROUPS;
  static constexpr int SGS_CAP_BY_TOPK =
      SPARSE_MLA_DECODE_FUSED_B_TOPK / D_SPLIT_GROUPS;
  static constexpr int SG_PER_D_GROUP =
      SGS_REQUESTED < SGS_CAP_BY_THREADS
          ? (SGS_REQUESTED < SGS_CAP_BY_TOPK ? SGS_REQUESTED
                                             : SGS_CAP_BY_TOPK)
          : (SGS_CAP_BY_THREADS < SGS_CAP_BY_TOPK ? SGS_CAP_BY_THREADS
                                                  : SGS_CAP_BY_TOPK);
  static constexpr int NUM_SUBGROUPS =
      D_SPLIT_GROUPS * SG_PER_D_GROUP;
};

template <int D_QK, bool HAVE_TOPK_LENGTH, ModelType MODEL_TYPE>
class SparseDecodeGatherDequantKernel {
public:
  using Params = SparseAttnDecodeParams;

  static constexpr int NUM_THREADS = 128;
  static constexpr int SUBGROUP_SIZE = intel::sg_size;
  static constexpr int NUM_SUBGROUPS = NUM_THREADS / SUBGROUP_SIZE;
  static constexpr int B_TOPK = 64;
  static constexpr int FP8_VALUES_PER_PACK = 8;
  static constexpr int BF16_VALUES_PER_PACK = 4;
  using PackedElement = uint64_t;
  using Layout = KVCacheFormat<MODEL_TYPE>;
  static_assert(D_QK == 512 || D_QK == 576,
                "packed fp8 sparse decode supports logical D_QK=512 "
                "(V4/V4.1/V32_NO_ROPE_RAW) or 576 (V3.2)");
  static_assert(Layout::kDQk == D_QK, "KV format must match logical D_QK");
  static_assert(D_QK % SUBGROUP_SIZE == 0,
                "D_QK must be divisible by SUBGROUP_SIZE");
  static_assert(D_QK == Layout::kNopeBytes + Layout::kRopeDim,
                "logical D_QK must match packed fp8 NoPE + RoPE dimensions");
  static_assert(Layout::kNopeBytes % FP8_VALUES_PER_PACK == 0,
                "NoPE fp8 bytes must be divisible by the packed fp8 width");
  static_assert(Layout::kRopeDim % BF16_VALUES_PER_PACK == 0,
                "RoPE bf16 values must be divisible by the packed bf16 width");
  static_assert(Layout::kNopeBytes / Layout::kScaleGroup == Layout::kScaleCount,
                "scale count must cover all NoPE values in scale-sized groups");
  static_assert(Layout::kScaleGroup % FP8_VALUES_PER_PACK == 0,
                "scale group must be a multiple of the packed fp8 width");
  static_assert(sizeof(PackedElement) == FP8_VALUES_PER_PACK,
                "PackedElement must cover one fp8 lane chunk");
  static_assert(sizeof(PackedElement) ==
                    sizeof(cutlass::bfloat16_t) * BF16_VALUES_PER_PACK,
                "PackedElement must cover one bf16 lane chunk");
  static constexpr int NUM_VALS_PER_THREAD = D_QK / SUBGROUP_SIZE; 

  // Collective dequant tiling: one subgroup-wide step processes
  // SUBGROUP_SIZE * BF16_VALUES_PER_PACK = 64 values, with each lane owning
  // BF16_VALUES_PER_PACK (4) CONTIGUOUS values. For V4/V3.2 a step lies in one
  // scale group, so the whole step shares one subgroup-uniform scale; V4.1's
  // 32-value groups split a step, so each lane loads its own scale.
  // V32_NO_ROPE_RAW has no scale bytes (kind NONE): its multiplier is the
  // constant 1 and nothing is loaded. Each lane's 4 bf16 outputs form a
  // natural 8-byte store, so no cross-lane uint64 shift-packing is needed
  static constexpr int DEQUANT_STEP = SUBGROUP_SIZE * BF16_VALUES_PER_PACK;
  static constexpr bool STEP_SHARES_SCALE =
      Layout::kScaleGroup % DEQUANT_STEP == 0;
  static_assert(Layout::kNopeBytes % DEQUANT_STEP == 0,
                "NoPE bytes must tile into subgroup-wide dequant steps");
  static_assert(STEP_SHARES_SCALE ||
                    Layout::kScaleGroup % BF16_VALUES_PER_PACK == 0,
                "each lane's packed values must lie within one scale group");
  static_assert(Layout::kRopeDim % DEQUANT_STEP == 0,
                "RoPE values must tile into subgroup-wide copy steps");
  Params params;

  CUTLASS_DEVICE
  static float e8m0_to_float(uint8_t scale_byte) {
    // UE8M0 stores the IEEE-754 exponent directly. Constructing the float bits
    // is exact and avoids one transcendental exp2 per gathered quant tile.
    return sycl::bit_cast<float>(static_cast<uint32_t>(scale_byte) << 23);
  }

  // Loads the dequantization scale for NoPE group `group_idx` as a float,
  // decoding the layout's scale encoding (ue8m0 exponent for V4/V4.1, direct
  // float32 for V3.2). Unscaled layouts (kind NONE, V32_NO_ROPE_RAW) return the
  // constant 1 without touching token_scales, which keeps fp8 * 1 exact.
  CUTLASS_DEVICE
  static float load_scale_float(const uint8_t *token_scales, int group_idx) {
    if constexpr (Layout::kScaleKind == SparseFp8ScaleKind::NONE) {
      return 1.0f;
    } else if constexpr (Layout::kScaleKind == SparseFp8ScaleKind::E8M0) {
      return e8m0_to_float(token_scales[group_idx]);
    } else {
      return *reinterpret_cast<const float *>(
          token_scales + static_cast<int>(group_idx * sizeof(float)));
    }
  }

  CUTLASS_DEVICE
  static uint16_t fp8_e4m3_scaled_to_bf16_bits(uint8_t fp8_byte, float scale) {
    const auto fp8_val = cutlass::float_e4m3_t::bitcast(fp8_byte);
    return cutlass::bfloat16_t(static_cast<float>(fp8_val) * scale).storage;
  }

  CUTLASS_DEVICE
  static void fp8x4_scaled_to_bf16_visa(
      const cute::intel::uchar4 &src, float scale,
      cute::intel::ushort4 &dst) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET) &&             \
    defined(SYCL_TARGET_INTEL_GPU_CRI)
    // Replicate the per-lane scale across a float4 so the two SIMD32
    // multiplies line up with the four converted FP8 components. This matches
    // the SplitD sequence and halves the multiply instructions versus four
    // separate SIMD16 operations without requiring a scalar-uniform operand.
    cute::intel::float4 scales;
    scales[0] = scale;
    scales[1] = scale;
    scales[2] = scale;
    scales[3] = scale;
    asm(
        "{\n"
        ".decl IN_B v_type=G type=B num_elts=64 alias=<%1,0>\n"
        ".decl OUT_BF v_type=G type=BF num_elts=64 alias=<%0,0>\n"
        ".decl SCALE_F v_type=G type=F num_elts=64 alias=<%2,0>\n"
        ".decl TMP_HF v_type=G type=HF num_elts=64 align=32\n"
        ".decl TMP_F v_type=G type=F num_elts=64 align=32\n"
        "fcvt (M1_NM, 32) TMP_HF(0,0)<1> IN_B(0,0)<1;1,0>\n"
        "fcvt (M1_NM, 32) TMP_HF(1,0)<1> IN_B(0,32)<1;1,0>\n"
        "mov (M1_NM, 32) TMP_F(0,0)<1> TMP_HF(0,0)<1;1,0>\n"
        "mov (M1_NM, 32) TMP_F(2,0)<1> TMP_HF(1,0)<1;1,0>\n"
        "mul (M1_NM, 32) TMP_F(0,0)<1> TMP_F(0,0)<1;1,0> "
        "SCALE_F(0,0)<1;1,0>\n"
        "mul (M1_NM, 32) TMP_F(2,0)<1> TMP_F(2,0)<1;1,0> "
        "SCALE_F(2,0)<1;1,0>\n"
        "mov (M1_NM, 32) OUT_BF(0,0)<1> TMP_F(0,0)<1;1,0>\n"
        "mov (M1_NM, 32) OUT_BF(1,0)<1> TMP_F(2,0)<1;1,0>\n"
        "}\n"
        : "=rw"(dst)
        : "rw"(src), "rw"(scales));
#else
    const auto packed = *reinterpret_cast<const uint32_t *>(&src);
    CUTE_UNROLL
    for (int i = 0; i < BF16_VALUES_PER_PACK; ++i) {
      dst[i] = fp8_e4m3_scaled_to_bf16_bits(
          static_cast<uint8_t>(packed >> (8 * i)), scale);
    }
#endif
  }

  CUTLASS_DEVICE
  static void store_bf16x4_wb(cutlass::bfloat16_t *dst,
                              const cute::intel::ushort4 &value) {
    const auto packed = sycl::bit_cast<
        cute::intel::vector_t<uint32_t, 2>>(value);
    sparse_mla_scratch_store_wb<2>(reinterpret_cast<uintptr_t>(dst), packed);
  }

  // d64x4 matches Bf16x16Lane's register layout; d32x8 would need a relayout.
  CUTLASS_DEVICE
  static void store_bf16x16_wb(cutlass::bfloat16_t *dst,
                               const Bf16x16Lane &value) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    asm volatile("{\n"
                 "lsc_store.ugm.wb.wb.uc (M1, 16) flat[%1]:a64 %0:d64x4 \n"
                 "}\n" ::"rw"(value),
                 "rw"(reinterpret_cast<uintptr_t>(dst)));
#else
    *reinterpret_cast<Bf16x16Lane *>(dst) = value;
#endif
  }

  // Lane L loads packed bytes [16L, 16L+16), one 32-value scale group, so the
  // whole 256 B row is a single d32x4 message.
  CUTLASS_DEVICE
  static void store_dequantized_mxfp4_payload(
      cutlass::bfloat16_t *gathered_row, const uint8_t *token_data,
      const uint8_t *token_scales, bool valid_token, int lane_id) {
    Fp8x16Lane packed{0, 0, 0, 0};
    uint32_t scale_e8m0 = 0;
    if (valid_token) {
      packed = *reinterpret_cast<const Fp8x16Lane *>(
          token_data + lane_id * sizeof(Fp8x16Lane));
      scale_e8m0 = token_scales[lane_id];
    }
    const Bf16x32Lane values = mxfp4x32_scaled_to_bf16(packed, scale_e8m0);
    const int d_base = lane_id * SparseMxfp4Layout::kScaleGroup;
    store_bf16x16_wb(gathered_row + d_base, values.lo);
    store_bf16x16_wb(gathered_row + d_base + 16, values.hi);
  }

  CUTLASS_DEVICE
  static void store_dequantized_mxfp4_token(
      cutlass::bfloat16_t *gathered_row, const uint8_t *active_kv,
      int token_idx, int active_page_block_size,
      int active_page_block_shift, int active_stride_kv_block,
      bool valid_token, int lane_id) {
    const uint8_t *token_data = nullptr;
    const uint8_t *token_scales = nullptr;
    if (valid_token) {
      const int block_idx = active_page_block_shift >= 0
          ? token_idx >> active_page_block_shift
          : token_idx / active_page_block_size;
      const int rel_idx = active_page_block_shift >= 0
          ? token_idx & (active_page_block_size - 1)
          : token_idx - block_idx * active_page_block_size;
      const uint8_t *block_base =
          active_kv + static_cast<int64_t>(block_idx) * active_stride_kv_block;
      token_data = block_base +
                   static_cast<int>(rel_idx * SparseMxfp4Layout::kTokenStrideBytes);
      token_scales =
          block_base +
          static_cast<int>(active_page_block_size *
                           SparseMxfp4Layout::kDataBytes) +
          static_cast<int>(rel_idx * SparseMxfp4Layout::kScaleBytes);
    }
    store_dequantized_mxfp4_payload(gathered_row, token_data, token_scales,
                                    valid_token, lane_id);
  }

  CUTLASS_DEVICE
  static void store_dequantized_token_scalar(cutlass::bfloat16_t *gathered_row,
                                             const uint8_t *token_data,
                                             const uint8_t *token_scales,
                                             bool valid_token, int lane_id) {
    CUTE_UNROLL
    for (int n = 0; n < NUM_VALS_PER_THREAD; ++n) {
      int dim_idx = n * SUBGROUP_SIZE + lane_id;
      cutlass::bfloat16_t kv_val = cutlass::bfloat16_t(0.0f);
      if (valid_token && dim_idx < Layout::kNopeBytes) {
        float scale =
            load_scale_float(token_scales, dim_idx / Layout::kScaleGroup);
        auto fp8_val = *reinterpret_cast<const cutlass::float_e4m3_t *>(
            token_data + dim_idx);
        kv_val = cutlass::bfloat16_t(static_cast<float>(fp8_val) * scale);
      } else if (valid_token) {
        const auto *rope_ptr = reinterpret_cast<const cutlass::bfloat16_t *>(
            token_data + Layout::kRopeSrcByteOffset);
        kv_val = rope_ptr[dim_idx - Layout::kNopeBytes];
      }
      gathered_row[dim_idx] = kv_val;
    }
  }

  // Lane-dequant gather, split into a load half and a convert/store half so a
  // caller can keep several tokens' loads in flight before the first store.
  static constexpr int WIDE_FP8_VALUES_PER_LANE = 16;
  static constexpr int WIDE_NOPE_CHUNKS =
      Layout::kNopeBytes / WIDE_FP8_VALUES_PER_LANE;
  static constexpr int WIDE_ITERS = ceil_div(WIDE_NOPE_CHUNKS, SUBGROUP_SIZE);
  static constexpr int ROPE_VALUES_PER_LANE = 8;
  static constexpr int ROPE_LANES = Layout::kRopeDim / ROPE_VALUES_PER_LANE;
  static_assert(Layout::kNopeBytes % WIDE_FP8_VALUES_PER_LANE == 0,
                "NoPE must tile into 16-byte lane chunks");
  static_assert(Layout::kScaleGroup % WIDE_FP8_VALUES_PER_LANE == 0,
                "each 16-byte lane chunk must share one scale");
  static_assert(Layout::kRopeDim % ROPE_VALUES_PER_LANE == 0);
  using RopeVec = cute::intel::vector_t<uint32_t, 4>;

  struct WideToken {
    Fp8x16Lane data[WIDE_ITERS];
    float scales[WIDE_ITERS];
    RopeVec rope;
  };

  CUTLASS_DEVICE
  static void load_token_wide(WideToken &t, const uint8_t *token_data,
                              const uint8_t *token_scales, bool valid_token,
                              int lane_id) {
    CUTLASS_PRAGMA_UNROLL
    for (int it = 0; it < WIDE_ITERS; ++it) {
      const int chunk = lane_id + it * SUBGROUP_SIZE;
      if (valid_token && chunk < WIDE_NOPE_CHUNKS) {
        t.data[it] = reinterpret_cast<const Fp8x16Lane *>(token_data)[chunk];
      }
    }
    if (valid_token && lane_id < ROPE_LANES) {
      t.rope = *reinterpret_cast<const RopeVec *>(
          token_data + Layout::kRopeSrcByteOffset
          + lane_id * ROPE_VALUES_PER_LANE *
              static_cast<int>(sizeof(cutlass::bfloat16_t)));
    }
    CUTLASS_PRAGMA_UNROLL
    for (int it = 0; it < WIDE_ITERS; ++it) {
      const int chunk = lane_id + it * SUBGROUP_SIZE;
      if (valid_token && chunk < WIDE_NOPE_CHUNKS) {
        t.scales[it] = load_scale_float(
            token_scales,
            chunk * WIDE_FP8_VALUES_PER_LANE / Layout::kScaleGroup);
      }
    }
  }

  CUTLASS_DEVICE
  static void store_token_wide(cutlass::bfloat16_t *gathered_row,
                               const WideToken &t, bool valid_token,
                               int lane_id) {
    // ue8m0 scales are powers of two and the unscaled layout's constant 1 is
    // exact too, so the fp32 product needs no rounding into bf16.
    constexpr bool EXACT_SCALE = Layout::kScaleKind != SparseFp8ScaleKind::FP32;
    CUTLASS_PRAGMA_UNROLL
    for (int it = 0; it < WIDE_ITERS; ++it) {
      const int chunk = lane_id + it * SUBGROUP_SIZE;
      if (chunk >= WIDE_NOPE_CHUNKS) {
        continue;
      }
      Bf16x16Lane values{0, 0, 0, 0};
      if (valid_token) {
        values = fp8x16_scaled_to_bf16<EXACT_SCALE>(t.data[it], t.scales[it]);
      }
      store_bf16x16_wb(gathered_row +
                           static_cast<int>(chunk * WIDE_FP8_VALUES_PER_LANE),
                       values);
    }
    if (lane_id < ROPE_LANES) {
      const int rope_col = lane_id * ROPE_VALUES_PER_LANE;
      RopeVec reg{};
      if (valid_token) {
        reg = t.rope;
      }
      sparse_mla_scratch_store_wb<4>(
          reinterpret_cast<uintptr_t>(
              gathered_row + Layout::kNopeBytes + rope_col),
          reg);
    }
  }

  // Token payload and scale addresses; POW2_PAGES=false also accepts
  // non-power-of-two pages (page_block_shift < 0) via divide.
  template <bool POW2_PAGES>
  CUTLASS_DEVICE
  static void token_pointers(const uint8_t *active_kv, int token_idx,
                             int page_block_size, int page_block_shift,
                             int stride_kv_block, const uint8_t *&token_data,
                             const uint8_t *&token_scales) {
    int block_idx = 0, rel_idx = 0;
    if (POW2_PAGES || page_block_shift >= 0) {
      block_idx = token_idx >> page_block_shift;
      rel_idx = token_idx & (page_block_size - 1);
    } else {
      block_idx = token_idx / page_block_size;
      rel_idx = token_idx - block_idx * page_block_size;
    }
    const uint8_t *block_base =
        active_kv + static_cast<int64_t>(block_idx) * stride_kv_block;
    token_data = block_base + rel_idx * Layout::kTokenStrideBytes;
    if constexpr (Layout::kScaleInline) {
      token_scales = token_data + Layout::kScaleByteOffset;
    } else {
      token_scales = block_base +
                     static_cast<int64_t>(page_block_size) *
                         Layout::kTokenStrideBytes +
                     rel_idx * Layout::kScaleBytes;
    }
  }

  template <bool USE_VISA_DEQUANT>
  CUTLASS_DEVICE
  static void store_dequantized_token_packed(cutlass::bfloat16_t *gathered_row,
                                             const uint8_t *token_data,
                                             const uint8_t *token_scales,
                                             bool valid_token, int lane_id) {
    if constexpr (USE_VISA_DEQUANT) {
      WideToken t;
      load_token_wide(t, token_data, token_scales, valid_token, lane_id);
      store_token_wide(gathered_row, t, valid_token, lane_id);
      return;
    }

    // NoPE: dequantize one subgroup-wide 64-value step at a time. Each lane
    // owns four contiguous values. The scale is subgroup-uniform when a step
    // fits in one scale group (V4/V3.2), else per lane (V4.1)
    constexpr int NUM_NOPE_STEPS = Layout::kNopeBytes / DEQUANT_STEP;
    const int lane_off = lane_id * BF16_VALUES_PER_PACK;
    CUTE_UNROLL
    for (int step = 0; step < NUM_NOPE_STEPS; ++step) {
      const int step_base = step * DEQUANT_STEP;
      const int col = step_base + lane_off;
      cute::intel::ushort4 reg;
      if (valid_token) {
        const float scale = load_scale_float(
            token_scales,
            (STEP_SHARES_SCALE ? step_base : col) / Layout::kScaleGroup);
        if constexpr (USE_VISA_DEQUANT) {
          const auto fp8_reg = *reinterpret_cast<
              const cute::intel::uchar4 *>(token_data + col);
          fp8x4_scaled_to_bf16_visa(fp8_reg, scale, reg);
        } else {
          const uint32_t four_fp8 =
              *reinterpret_cast<const uint32_t *>(token_data + col);
          CUTE_UNROLL
          for (int i = 0; i < BF16_VALUES_PER_PACK; ++i) {
            const uint8_t fp8_byte =
                static_cast<uint8_t>(four_fp8 >> (8 * i));
            const auto fp8_val = cutlass::float_e4m3_t::bitcast(fp8_byte);
            reg[i] = cutlass::bfloat16_t(
                         static_cast<float>(fp8_val) * scale)
                         .storage;
          }
        }
      } else {
        reg[0] = reg[1] = reg[2] = reg[3] = uint16_t(0);
      }
      store_bf16x4_wb(gathered_row + col, reg);
    }

    // RoPE: bf16 values are copied verbatim, one subgroup-wide step at a time.
    constexpr int NUM_ROPE_STEPS = Layout::kRopeDim / DEQUANT_STEP;
    CUTE_UNROLL
    for (int step = 0; step < NUM_ROPE_STEPS; ++step) {
      const int rope_col = step * DEQUANT_STEP + lane_off;
      const int dim_idx = Layout::kNopeBytes + rope_col;
      cute::intel::ushort4 reg;
      if (valid_token) {
        reg = *reinterpret_cast<const cute::intel::ushort4 *>(
            token_data + Layout::kRopeSrcByteOffset +
            rope_col * sizeof(cutlass::bfloat16_t));
      } else {
        reg[0] = reg[1] = reg[2] = reg[3] = uint16_t(0);
      }
      store_bf16x4_wb(gathered_row + dim_idx, reg);
    }
  }

  template <bool USE_VISA_DEQUANT = false>
  CUTLASS_DEVICE
  static void store_dequantized_token(cutlass::bfloat16_t *gathered_row,
                                      const uint8_t *active_kv, int token_idx,
                                      int active_page_block_size,
                                      int active_page_block_shift,
                                      int active_stride_kv_block,
                                      bool valid_token, bool can_pack,
                                      int lane_id) {
    const uint8_t *token_data = nullptr;
    const uint8_t *token_scales = nullptr;
    if (valid_token) {
      int block_idx = 0;
      int rel_idx = 0;
      if (active_page_block_shift >= 0) {
        block_idx = token_idx >> active_page_block_shift;
        rel_idx = token_idx & (active_page_block_size - 1);
      } else {
        block_idx = token_idx / active_page_block_size;
        rel_idx = token_idx - block_idx * active_page_block_size;
      }
        token_data = active_kv
             + static_cast<int64_t>(block_idx)
               * active_stride_kv_block
             + rel_idx * Layout::kTokenStrideBytes;
      if constexpr (Layout::kScaleInline) {
        // V3.2/V4.1: scales are inline within each per-token payload.
        token_scales = token_data + Layout::kScaleByteOffset;
      } else {
        // V4: scales are in a block-separated trailing region.
        token_scales =
            active_kv
            + static_cast<int64_t>(block_idx) * active_stride_kv_block
            + active_page_block_size * Layout::kTokenStrideBytes
            + rel_idx * Layout::kScaleBytes;
      }
    }

    if (can_pack) {
      store_dequantized_token_packed<USE_VISA_DEQUANT>(
          gathered_row, token_data, token_scales, valid_token, lane_id);
    } else {
      store_dequantized_token_scalar(gathered_row, token_data, token_scales,
                                     valid_token, lane_id);
    }
  }

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    namespace syclex = sycl::ext::oneapi::experimental;
    return syclex::properties{
        syclex::sub_group_size<SUBGROUP_SIZE>,
        DEEPKLOX_GRF_PROP(128)
    };
  }

  void operator()(sycl::nd_item<2> item) const {
    const int thr_id = int(item.get_local_id(0));
    const int sg_id = thr_id / SUBGROUP_SIZE;
    const int lane_id = thr_id % SUBGROUP_SIZE;
    const int seq_linear_idx = int(item.get_group(0));
    const int batch_idx = seq_linear_idx / params.s_q;
    const int seq_idx = seq_linear_idx - batch_idx * params.s_q;
    const int topk_base = int(item.get_group(1)) * B_TOPK;

    const int64_t batch_idx_64 = batch_idx;
    const int64_t seq_idx_64 = seq_idx;
    auto *gathered_k = params.gathered_k
               + batch_idx_64 * params.stride_gathered_k_b
               + seq_idx_64 * params.stride_gathered_k_s_q;
    auto *gathered_valid_mask = params.gathered_valid_mask
                  + batch_idx_64 * params.stride_gathered_mask_b
                  + seq_idx_64 * params.stride_gathered_mask_s_q;
    const int *main_indices = params.indices
                  + batch_idx_64 * params.stride_indices_b
                  + seq_idx_64 * params.stride_indices_s_q;
    const int *extra_indices =
        params.extra_indices == nullptr
            ? nullptr
            : params.extra_indices +
                  batch_idx_64 * params.stride_extra_indices_b
                  + seq_idx_64 * params.stride_extra_indices_s_q;

    auto resolve_topk_length = [&](const int *topk_length_ptr, int topk,
                                   int stride_b) {
      if constexpr (HAVE_TOPK_LENGTH) {
        if (topk_length_ptr != nullptr) {
          return *(topk_length_ptr + batch_idx_64 * stride_b);
        }
      }
      return topk;
    };

    const int main_topk_length = resolve_topk_length(
        params.topk_length, params.topk, params.stride_topk_length_b);
    const int extra_topk_length =
        resolve_topk_length(params.extra_topk_length, params.extra_topk,
                            params.stride_extra_topk_length_b);

    for (int local_topk_idx = sg_id; local_topk_idx < B_TOPK;
         local_topk_idx += NUM_SUBGROUPS) {
      int topk_idx = topk_base + local_topk_idx;
      if (topk_idx >= params.gathered_topk) {
        continue;
      }

      bool is_extra = topk_idx >= params.topk;
      int range_topk_idx = is_extra ? topk_idx - params.topk : topk_idx;
      int active_topk = is_extra ? params.extra_topk : params.topk;
      int active_topk_length = is_extra ? extra_topk_length : main_topk_length;
      const int *active_indices = is_extra ? extra_indices : main_indices;
      const uint8_t *active_kv = is_extra ? params.extra_kv : params.kv;
      int active_num_blocks =
          is_extra ? params.extra_num_blocks : params.num_blocks;
      int active_page_block_size =
          is_extra ? params.extra_page_block_size : params.page_block_size;
        int active_page_block_shift =
          is_extra ? params.extra_page_block_shift : params.page_block_shift;
      int active_stride_kv_block =
          is_extra ? params.stride_extra_kv_block : params.stride_kv_block;
      const bool can_pack =
          params.stride_gathered_k_topk % BF16_VALUES_PER_PACK == 0 &&
          active_stride_kv_block % sizeof(PackedElement) == 0 &&
          (reinterpret_cast<uintptr_t>(active_kv) &
           (sizeof(PackedElement) - 1)) == 0 &&
          (reinterpret_cast<uintptr_t>(gathered_k) &
           (sizeof(PackedElement) - 1)) == 0;

      bool valid_token = false;
      int token_idx = -1;
      if (active_indices != nullptr && active_kv != nullptr &&
          range_topk_idx < active_topk && range_topk_idx < active_topk_length) {
        token_idx = active_indices[range_topk_idx];
        valid_token = token_idx >= 0 &&
                      token_idx < active_num_blocks * active_page_block_size;
      }

      cutlass::bfloat16_t *gathered_row =
          gathered_k + static_cast<int64_t>(topk_idx) *
                           params.stride_gathered_k_topk;
      if constexpr (MODEL_TYPE == ModelType::V41) {
        if (is_extra && params.extra_kv_mxfp4) {
          store_dequantized_mxfp4_token(
              gathered_row, active_kv, token_idx, active_page_block_size,
              active_page_block_shift, active_stride_kv_block, valid_token,
              lane_id);
        } else {
          store_dequantized_token(gathered_row, active_kv, token_idx,
                    active_page_block_size, active_page_block_shift,
                    active_stride_kv_block, valid_token, can_pack,
                    lane_id);
        }
      } else {
        store_dequantized_token(gathered_row, active_kv, token_idx,
                  active_page_block_size, active_page_block_shift,
                  active_stride_kv_block, valid_token, can_pack,
                  lane_id);
      }

      if (lane_id == 0) {
        gathered_valid_mask[topk_idx] = static_cast<int>(valid_token);
      }
    }
  }
};

// POW2_PAGES selects the fused gather's page addressing at compile time:
// power-of-two pages keep the shift/mask-only code (a divide fallback in the
// same kernel measurably slows the B_H=16 fused kernel), while other page
// sizes (e.g. hybrid attention/mamba models) get a separate instantiation.
template <int D_QK, bool HAVE_TOPK_LENGTH, bool HAS_ATTN_SINK,
          typename Traits, ModelType MODEL_TYPE, bool FUSED = false,
          bool POW2_PAGES = true>
class DenseDecodeFwdKernel {
public:
  using ElementQ = typename Traits::ElementQ;
  using ElementKV = typename Traits::ElementKV;
  using ElementO = typename Traits::ElementO;
  using TiledMMAQK = typename Traits::TiledMMAQK;
  using TiledMMAPV = typename Traits::TiledMMAPV;
  using TileShapeQK = typename Traits::TileShapeQK;
  using TileShapePV = typename Traits::TileShapePV;
  using TileShapeOut = typename Traits::TileShapeOut;
  using ElementS = typename TiledMMAQK::ValTypeD;
  using ElementA = typename TiledMMAPV::ValTypeD;

  using ReduceK = decltype(size<3>(typename TiledMMAPV::ThrLayoutVMNK{}));
  static_assert(!(FUSED && Traits::D_SPLIT_GROUPS > 1) || ReduceK{} == _1{},
                "split-D PV must not add a second K reduction");
  using SingleFragA =
      decltype(TiledMMAPV{}.get_slice(0).partition_sg_fragment_C(
          make_identity_tensor(select<0, 1>(TiledMMAPV{}.tile_mnk()))));
  static_assert(Traits::D_V_PER_GROUP % get<1>(TileShapePV{}) == 0,
                "D_V_PER_GROUP must be divisible by TileShapePV N dimension");
  using FragA =
      expand_sg_fragment_t<SingleFragA, 1,
                           Traits::D_V_PER_GROUP / get<1>(TileShapePV{})>;
  using FragARow = decltype(reduce<1>(FragA{}, sycl::plus<void>{}));

  static auto reduce_sg_v_helper() {
    constexpr auto v_total_sg = get<1>(SGTileShapeA{}) / intel::_SGSize{};
    constexpr auto v_avail_sg = ReduceK{} / ReduceSGQ{};
    return Int<(v_total_sg > v_avail_sg) ? cute::gcd(v_total_sg, v_avail_sg)
                                         : v_total_sg>{};
  }

  using SGTileShapeA = decltype(atuple_coshape(FragA{}.tv_layout()));
  using ReduceSGQ = decltype(cute::gcd(get<0>(SGTileShapeA{}), ReduceK{}));
  using ReduceSGV = decltype(reduce_sg_v_helper());
  using ReduceSGLayout =
      decltype(make_identity_layout(Shape<ReduceSGQ, ReduceSGV>{}));
  using SGTileShapeO =
      decltype(shape_div(take<0, 2>(SGTileShapeA{}), shape(ReduceSGLayout{})));
  using ReduceFragA = decltype(make_subgroup_tensor<ElementA>(
      make_layout(select<1, 0>(SGTileShapeO{}), Stride<E<1>, E<0>>{})));
  using ReduceFragARow = decltype(reduce<1>(ReduceFragA{}, sycl::plus<void>{}));
  using SGPerWG = decltype(product(
      take<1, 4>(shape(typename TiledMMAPV::ThrLayoutVMNK{}))));
  using GmemLayoutO = Layout<Shape<int, Int<Traits::D_V_PER_GROUP>>,
                             Stride<Int<Traits::D_V>, _1>>;
  using TensorO2D =
      decltype(make_tensor(make_gmem_ptr((ElementO *)nullptr), GmemLayoutO{}));

  static auto default_tiled_copy_O_helper() {
    if constexpr (ReduceK{} == _1{})
      return make_block_2d_copy_D(TiledMMAPV{}, TensorO2D{});
    else
      return make_block_2d_copy_D_subtiled(TiledMMAPV{},
                                           ReduceFragA{}.tv_layout(),
                                           ReduceSGLayout{}, TensorO2D{});
  }

  using TiledCopyO = decltype(default_tiled_copy_O_helper());

  struct SharedStorageNonReduceK {};
    using SplitDFragS = decltype(TiledMMAQK{}.get_slice(0)
                     .partition_sg_fragment_C(
                       make_identity_tensor(select<0, 1>(
                         TiledMMAQK{}.tile_mnk()))));
    static constexpr int SplitDRowsPerSG =
      Traits::B_H / Traits::SG_PER_D_GROUP;
    static constexpr int SplitDFragSSize =
      SplitDRowsPerSG * Traits::B_TOPK;

    struct SharedStorageSplitD {
    cute::array<ElementS, Traits::D_SPLIT_GROUPS * Traits::SG_PER_D_GROUP *
                  SplitDFragSSize>
      partial_s;
    // Keep partial_s at offset zero: moving it behind the previous 128-byte
    // validity array caused a severe codegen/performance regression. Each
    // subgroup records the validity of the rows it staged, one bit per row.
    cute::array<uint32_t, Traits::NUM_SUBGROUPS> validity_bits;
    };

  using AlignedSGTileA_Q =
      C<((size<0>(SGTileShapeA{}) + intel::sg_size - 1) / intel::sg_size) *
        intel::sg_size>;

  struct SharedStorageReduceK {
    cute::array<ElementA, size(SGTileShapeA{}) * SGPerWG{}> a_data;
    cute::array<ElementA, AlignedSGTileA_Q{} * SGPerWG{}> a_sum_data,
        a_max_data;
  };

  using SharedStorage = conditional_t<
      (FUSED && Traits::D_SPLIT_GROUPS > 1), SharedStorageSplitD,
      conditional_t<(ReduceK{} > 1), SharedStorageReduceK,
                    SharedStorageNonReduceK>>;
  static constexpr int SharedStorageSize =
      is_empty_v<SharedStorage> ? size_t(0) : sizeof(SharedStorage);
  using Params = SparseAttnDecodeParams;

  CUTLASS_DEVICE
  void operator()(const Params &params, char *smem_buf) const {
    const int num_head_blocks = ceil_div(params.h_q, Traits::B_H);
    const int wg_id = int(BlockIdxX());
    const int q_tile_idx = wg_id / num_head_blocks;
    const int batch_idx = q_tile_idx / params.s_q;
    const int seq_idx = q_tile_idx - batch_idx * params.s_q;
    const int head_bid = wg_id % num_head_blocks;
    const int v_split_idx = int(BlockIdxY());
    run_work_item(params, smem_buf, batch_idx, seq_idx, head_bid,
                  v_split_idx, q_tile_idx * num_head_blocks + head_bid);
  }

  CUTLASS_DEVICE
  void run_work_item(const Params &params, char *smem_buf, int batch_idx,
                     int seq_idx, int head_bid, int v_split_idx,
                     int slot_idx, int first_topk_block = 0,
                     int last_topk_block = -1,
                     ElementO *out_override = nullptr,
                     float *lse_override = nullptr,
                     int stride_o_b_override = 0,
                     int stride_o_s_q_override = 0,
                     int stride_o_h_q_override = 0,
                     int stride_lse_b_override = 0,
                     int stride_lse_s_q_override = 0,
                     int main_topk_blocks_override = -1,
                     int extra_topk_blocks_override = -1) const {
    using namespace sycl::ext::oneapi::this_work_item;

    SharedStorage &shared_storage =
        *reinterpret_cast<SharedStorage *>(smem_buf);

    const ElementQ *q = reinterpret_cast<const ElementQ *>(params.q);
    const int *gathered_valid_mask = params.gathered_valid_mask;
    const bool use_output_override = out_override != nullptr;
    ElementO *out = use_output_override ? out_override : params.out;
    float *lse = lse_override != nullptr ? lse_override : params.lse;
    const int stride_o_b =
      use_output_override ? stride_o_b_override : params.stride_o_b;
    const int stride_o_s_q =
      use_output_override ? stride_o_s_q_override : params.stride_o_s_q;
    const int stride_o_h_q =
      use_output_override ? stride_o_h_q_override : params.stride_o_h_q;
    const int stride_lse_b =
      lse_override != nullptr ? stride_lse_b_override : params.stride_lse_b;
    const int stride_lse_s_q = lse_override != nullptr
      ? stride_lse_s_q_override : params.stride_lse_s_q;
    const int64_t batch_idx_64 = batch_idx;
    const int64_t seq_idx_64 = seq_idx;

    const int thr_id = int(ThreadIdxX());
    const int sg_id = thr_id / Traits::SUBGROUP_SIZE;
    const int tid_in_sg = thr_id % Traits::SUBGROUP_SIZE;
    const int d_group_id = Traits::D_SPLIT_GROUPS > 1
                   ? sg_id / Traits::SG_PER_D_GROUP
                   : 0;
    const int sg_id_in_d_group = Traits::D_SPLIT_GROUPS > 1
                     ? sg_id % Traits::SG_PER_D_GROUP
                     : sg_id;
    const int effective_thr_id = Traits::D_SPLIT_GROUPS > 1
                     ? sg_id_in_d_group * Traits::SUBGROUP_SIZE +
                         tid_in_sg
                     : thr_id;
    const int cur_v_start_idx =
      v_split_idx * Traits::D_V_PER_SPLIT +
      d_group_id * Traits::D_V_PER_GROUP;
    const int cur_head_start_idx = head_bid * Traits::B_H;

    auto *q_ptr = q + batch_idx_64 * params.stride_q_b
            + seq_idx_64 * params.stride_q_s_q;
    auto q_layout = [&]() {
      if constexpr (FUSED) {
        return make_layout(make_shape(params.h_q, Int<D_QK>{}),
                           make_stride(Int<D_QK>{}, _1{}));
      } else {
        return make_layout(make_shape(params.h_q, Int<D_QK>{}),
                           make_stride(params.stride_q_h_q, _1{}));
      }
    }();
    Tensor Q = make_tensor(make_gmem_ptr(q_ptr), q_layout);

    auto *out_ptr = out + batch_idx_64 * stride_o_b +
                    seq_idx_64 * stride_o_s_q;
    auto o_layout = [&]() {
      if constexpr (FUSED) {
        return make_layout(make_shape(params.h_q, Int<Traits::D_V>{}),
                           make_stride(Int<Traits::D_V>{}, _1{}));
      } else {
        return make_layout(make_shape(params.h_q, Int<Traits::D_V>{}),
                           make_stride(stride_o_h_q, _1{}));
      }
    }();
    Tensor O = make_tensor(make_gmem_ptr(out_ptr), o_layout);

    const auto *gathered_k_ptr = [&]() {
      if constexpr (FUSED) {
        constexpr int FUSED_SLOT_STRIDE = Traits::B_TOPK * D_QK;
        return params.gathered_k +
               static_cast<int64_t>(slot_idx) * FUSED_SLOT_STRIDE;
      } else {
        return params.gathered_k
               + batch_idx_64 * params.stride_gathered_k_b
               + seq_idx_64 * params.stride_gathered_k_s_q;
      }
    }();
    const auto *gathered_v_ptr = gathered_k_ptr + cur_v_start_idx;
    auto gathered_k_layout = [&]() {
      if constexpr (FUSED) {
        return make_layout(make_shape(Int<Traits::B_TOPK>{}, Int<D_QK>{}),
                           make_stride(Int<D_QK>{}, _1{}));
      } else {
        return make_layout(make_shape(params.gathered_topk, Int<D_QK>{}),
                           make_stride(params.stride_gathered_k_topk, _1{}));
      }
    }();
    auto gathered_v_layout = [&]() {
      if constexpr (FUSED) {
        return make_layout(
            make_shape(Int<Traits::D_V_PER_GROUP>{},
                       Int<Traits::B_TOPK>{}),
            make_stride(_1{}, Int<D_QK>{}));
      } else {
        return make_layout(
            make_shape(Int<Traits::D_V_PER_SPLIT>{}, params.gathered_topk),
            make_stride(_1{}, params.stride_gathered_k_topk));
      }
    }();
    Tensor K =
        make_tensor(make_gmem_ptr(const_cast<ElementKV *>(gathered_k_ptr)),
                    gathered_k_layout);
    Tensor V =
        make_tensor(make_gmem_ptr(const_cast<ElementKV *>(gathered_v_ptr)),
                    gathered_v_layout);

    Tensor proxyQ = make_identity_tensor(Q.shape());
    Tensor proxyK = make_identity_tensor(K.shape());
    Tensor proxyP = make_identity_tensor(select<0, 1>(TileShapeQK{}));
    Tensor proxyV = make_identity_tensor(V.shape());
    Tensor proxyO = make_identity_tensor(O.shape());

    constexpr int V_TILE_PER_SPLIT =
      Traits::D_V_PER_GROUP / get<1>(TileShapePV{});
    auto tile_shape_v =
      make_shape(Int<Traits::D_V_PER_GROUP>{}, get<2>(TileShapePV{}));

    Tensor gQ = local_tile(proxyQ, TileShapeQK{}, make_coord(head_bid, _, _),
                           Step<_1, X, _1>{});
    Tensor gK = local_tile(proxyK, TileShapeQK{}, make_coord(_, _, _),
                           Step<X, _1, _1>{});
    Tensor gV = local_tile(proxyV, tile_shape_v, make_coord(0, _));
    Tensor gV_split =
        local_tile(gV, TileShapePV{}, make_coord(_, _, 0), Step<X, _1, _1>{});
    const int output_d_tile =
      v_split_idx * Traits::D_SPLIT_GROUPS + d_group_id;
    Tensor gO = local_tile(proxyO, TileShapeOut{},
                 make_coord(head_bid, output_d_tile));

    TiledMMAQK mma_qk{};
    TiledMMAPV mma_pv{};

    auto tiled_copy_Q = make_block_2d_copy_A(mma_qk, Q);
    TiledCopyO tiled_copy_O{O};
    auto thr_copy_q = tiled_copy_Q.get_slice(effective_thr_id);
    auto thr_copy_o = tiled_copy_O.get_slice(effective_thr_id);
    auto tiled_copy_k = make_block_2d_copy_B(mma_qk, K);
    auto tiled_copy_v = make_block_2d_copy_B(mma_pv, V);
    auto prefetch_q = make_block_2d_prefetch(tiled_copy_Q);
    auto prefetch_k = make_block_2d_prefetch(tiled_copy_k);
    auto thr_copy_k = tiled_copy_k.get_slice(effective_thr_id);
    auto thr_copy_v = tiled_copy_v.get_slice(effective_thr_id);

    auto thr_mma_qk = mma_qk.get_slice(effective_thr_id);
    auto thr_mma_pv = mma_pv.get_slice(effective_thr_id);

    auto tQgQ = thr_copy_q.partition_S(gQ);
    auto tKgK = thr_copy_k.partition_S(gK);
    auto tVgV = thr_copy_v.partition_S(gV_split);
    auto pQgQ = prefetch_q.get_slice(effective_thr_id).partition_S(gQ);
    auto pKgK = prefetch_k.get_slice(effective_thr_id).partition_S(gK);

    auto tSrQ = thr_mma_qk.partition_sg_fragment_A(gQ(_, _, 0));
    auto tQrQ = thr_copy_q.partition_sg_fragment_D(gQ(_, _, 0));

    auto tOrO = thr_copy_o.partition_sg_fragment_S(gO);
    auto tOgO = thr_copy_o.partition_D(gO);
    auto tKrK = thr_copy_k.partition_sg_fragment_D(gK(_, _, 0, 0));
    auto tSrK = thr_mma_qk.partition_sg_fragment_B(gK(_, _, 0, 0));
    decltype(tQrQ) tQrQ_next;
    decltype(tKrK) tKrK_next;
    auto tSrS = thr_mma_qk.partition_sg_fragment_C(proxyP);

    // Q is invariant across split-local topk blocks. H16 retains its D tiles
    // in a tuple addressed only with compile-time get<I>. Removing this tuple
    // did not change the residual 256-byte metadata allocation, but did add a
    // Q reload for every topk block. H32 intentionally keeps transient slots:
    // combining its wider resident-Q set with inline FP8 gather spills.
    using QFragment = decltype(tQrQ);
    auto resident_q = [&]() {
      if constexpr (FUSED && Traits::B_H == 16) {
        return cute::make_tuple(
            QFragment{}, QFragment{}, QFragment{},
            QFragment{}, QFragment{});
      } else {
        return cute::tuple<>{};
      }
    }();

    const int *main_indices = params.indices
                  + batch_idx_64 * params.stride_indices_b
                  + seq_idx_64 * params.stride_indices_s_q;
    const int *extra_indices =
      params.extra_indices == nullptr
        ? nullptr
        : params.extra_indices +
            batch_idx_64 * params.stride_extra_indices_b
            + seq_idx_64 * params.stride_extra_indices_s_q;
    const int main_topk_length =
      HAVE_TOPK_LENGTH && params.topk_length != nullptr
        ? params.topk_length[batch_idx_64 * params.stride_topk_length_b]
        : params.topk;
    const int extra_topk_length =
      HAVE_TOPK_LENGTH && params.extra_topk_length != nullptr
        ? params.extra_topk_length[
            batch_idx_64 * params.stride_extra_topk_length_b]
        : params.extra_topk;

    using GatherKernel =
      SparseDecodeGatherDequantKernel<D_QK, HAVE_TOPK_LENGTH, MODEL_TYPE>;
    // Lane r of each subgroup holds the token index of the subgroup's staged
    // row r in the given block (-1 when out of range).
    auto load_lane_token = [&](int scope_block_idx, bool is_extra_scope) {
      const int active_topk =
        is_extra_scope ? params.extra_topk : params.topk;
      const int active_topk_length =
        is_extra_scope ? extra_topk_length : main_topk_length;
      const int *active_indices =
        is_extra_scope ? extra_indices : main_indices;
      const uint8_t *active_kv =
        is_extra_scope ? params.extra_kv : params.kv;
      constexpr int ROWS_PER_SG = Traits::B_TOPK / Traits::NUM_SUBGROUPS;
      const int range_topk_idx = scope_block_idx * Traits::B_TOPK + sg_id +
                                 tid_in_sg * Traits::NUM_SUBGROUPS;
      int lane_token = -1;
      if (tid_in_sg < ROWS_PER_SG && active_indices != nullptr &&
          active_kv != nullptr && range_topk_idx < active_topk &&
          range_topk_idx < active_topk_length) {
        lane_token = active_indices[range_topk_idx];
      }
      return lane_token;
    };
    [[maybe_unused]] int prefetched_lane_token = -1;

    auto stage_fused_topk_block = [&](int scope_block_idx,
                                      bool is_extra_scope,
                                      bool needs_reuse_barrier) {
      if constexpr (FUSED) {
        auto item = get_nd_item<3>();
        auto subgroup = item.get_sub_group();
        // Before reusing the compact K/V slot, wait until every subgroup has
        // finished consuming the preceding block. The first split-local block
        // has no predecessor and therefore needs no protection barrier.
        if (needs_reuse_barrier) {
          sycl::group_barrier(item.get_group());
        }

        const uint8_t *active_kv =
          is_extra_scope ? params.extra_kv : params.kv;
        const int active_num_blocks =
          is_extra_scope ? params.extra_num_blocks : params.num_blocks;
        const int active_page_block_size =
          is_extra_scope ? params.extra_page_block_size
                         : params.page_block_size;
        const int active_page_block_shift =
          is_extra_scope ? params.extra_page_block_shift
                         : params.page_block_shift;
        const int active_stride_kv_block =
          is_extra_scope ? params.stride_extra_kv_block
                         : params.stride_kv_block;
        constexpr int ROWS_PER_SG =
            Traits::B_TOPK / Traits::NUM_SUBGROUPS;
        static_assert(Traits::B_TOPK % Traits::NUM_SUBGROUPS == 0,
                      "fused B_TOPK must divide across subgroups");
        uint32_t subgroup_validity_bits = 0;
        // The row stores are volatile asm, so the compiler cannot hoist the
        // next row's loads above them: load every row's index in one message,
        // then issue GATHER_ROWS rows of loads before their convert/stores.
        // 2 rows beat 4 and 8 at h_q=8 with large batches and long contexts.
        constexpr int GATHER_ROWS = ROWS_PER_SG < 2 ? ROWS_PER_SG : 2;
        static_assert(ROWS_PER_SG <= intel::sg_size &&
                          ROWS_PER_SG % GATHER_ROWS == 0,
                      "one index lane per staged row");
        bool mxfp4_scope = false;
        if constexpr (MODEL_TYPE == ModelType::V41) {
          mxfp4_scope = is_extra_scope && params.extra_kv_mxfp4;
        }
        int lane_token = 0;
        if (needs_reuse_barrier) {
          lane_token = prefetched_lane_token;
        } else {
          lane_token = load_lane_token(scope_block_idx, is_extra_scope);
        }
        CUTE_UNROLL
        for (int r0 = 0; r0 < ROWS_PER_SG; r0 += GATHER_ROWS) {
          typename GatherKernel::WideToken loaded[GATHER_ROWS];
          bool valid_rows[GATHER_ROWS];
          CUTE_UNROLL
          for (int rr = 0; rr < GATHER_ROWS; ++rr) {
            const int token_idx =
                sycl::select_from_group(subgroup, lane_token, r0 + rr);
            valid_rows[rr] =
                token_idx >= 0 &&
                token_idx < active_num_blocks * active_page_block_size;
            if (tid_in_sg == 0 && valid_rows[rr]) {
              subgroup_validity_bits |= uint32_t(1) << (r0 + rr);
            }
            if (mxfp4_scope) {
              const int local_topk_idx =
                  sg_id + (r0 + rr) * Traits::NUM_SUBGROUPS;
              GatherKernel::store_dequantized_mxfp4_token(
                  const_cast<ElementKV *>(gathered_k_ptr) +
                      static_cast<int64_t>(local_topk_idx) * D_QK,
                  active_kv, token_idx, active_page_block_size,
                  active_page_block_shift, active_stride_kv_block,
                  valid_rows[rr], tid_in_sg);
              continue;
            }
            const uint8_t *token_data = nullptr;
            const uint8_t *token_scales = nullptr;
            if (valid_rows[rr]) {
              GatherKernel::template token_pointers<POW2_PAGES>(
                  active_kv, token_idx, active_page_block_size,
                  active_page_block_shift, active_stride_kv_block,
                  token_data, token_scales);
            }
            GatherKernel::load_token_wide(loaded[rr], token_data,
                                          token_scales, valid_rows[rr],
                                          tid_in_sg);
          }
          if (mxfp4_scope) {
            continue;
          }
          CUTE_UNROLL
          for (int rr = 0; rr < GATHER_ROWS; ++rr) {
            const int local_topk_idx =
                sg_id + (r0 + rr) * Traits::NUM_SUBGROUPS;
            GatherKernel::store_token_wide(
                const_cast<ElementKV *>(gathered_k_ptr) +
                    static_cast<int64_t>(local_topk_idx) * D_QK,
                loaded[rr], valid_rows[rr], tid_in_sg);
          }
        }

        if (tid_in_sg == 0) {
          shared_storage.validity_bits[sg_id] = subgroup_validity_bits;
        }

        sycl::group_barrier(item.get_group());
      }
    };

    auto qk_mma_loaded_tile = [&](auto &loaded_q, auto &loaded_k) {
      reorder(loaded_q, tSrQ);
      reorder(loaded_k, tSrK);
      cute::gemm(mma_qk, tSrQ, tSrK, tSrS);
    };

    auto qk_gemm_one_tile = [&](int block_idx, int tile_idx) {
      copy(tiled_copy_Q, tQgQ(_, _, _, tile_idx), tQrQ);
      copy(tiled_copy_k,
         tKgK(_, _, _, FUSED ? 0 : block_idx, tile_idx), tKrK);
      qk_mma_loaded_tile(tQrQ, tKrK);
    };

    const int *gathered_valid_mask_ptr = nullptr;
    if constexpr (!FUSED) {
      gathered_valid_mask_ptr = gathered_valid_mask +
        batch_idx_64 * params.stride_gathered_mask_b +
        seq_idx_64 * params.stride_gathered_mask_s_q;
    }
    auto mask_rS = [&](int scope_block_idx, bool is_extra_scope) {
      if constexpr (FUSED) {
        decltype(reduce<0>(tSrS, sycl::plus<void>{})) validity_mask;
        int col_idx = tid_in_sg;
        CUTE_UNROLL
        for (int i = 0; i < validity_mask.size(); ++i) {
          const int owner_sg = col_idx % Traits::NUM_SUBGROUPS;
          const int owner_row = col_idx / Traits::NUM_SUBGROUPS;
          const bool is_valid =
              (shared_storage.validity_bits[owner_sg] >> owner_row) & 1u;
          validity_mask(i) =
              is_valid ? ElementS(0) : ElementS(-INFINITY);
          col_idx += Traits::SUBGROUP_SIZE;
        }

        CUTE_UNROLL
        for (int i = 0; i < tSrS.size(); ++i) {
          const ElementS mask = broadcast<1>(validity_mask, tSrS, i);
          if (mask != ElementS(0)) {
            tSrS(i) =
                cutlass::platform::numeric_limits<ElementS>::lowest();
          }
        }
      } else {
        Tensor coord_S = make_identity_tensor(select<0, 1>(TileShapeQK{}));
        Tensor tCgC = thr_mma_qk.partition_C(coord_S);
        CUTE_UNROLL
        for (int i = 0; i < tSrS.size(); ++i) {
          const int col_idx = get<1>(tCgC(i));
            const int topk_idx =
              scope_block_idx * Traits::B_TOPK + col_idx;
          const bool is_valid =
              topk_idx < params.gathered_topk &&
              gathered_valid_mask_ptr[topk_idx];
          if (!is_valid) {
            tSrS(i) =
                cutlass::platform::numeric_limits<ElementS>::lowest();
          }
        }
      }
    };

    FragA tArA;
    FragARow tA_max, tA_sum;
    cute::clear(tArA);
    cute::fill(tA_max, cutlass::platform::numeric_limits<ElementA>::lowest());
    cute::fill(tA_sum, 0.0f);

    auto online_softmax_and_rescale_o = [&](int block_idx) {
      auto tA_bmax = reduce<1>(tSrS, sycl::maximum{});
      auto tA_prev_max = tA_max;
      uint32_t needs_rescale = FUSED ? 0 : static_cast<uint32_t>(block_idx > 0);
      CUTE_UNROLL
      for (int i = 0; i < tA_max.size(); i++) {
        const ElementA new_max =
            sycl::max(tA_max(i), params.sm_scale_div_log2 * tA_bmax(i));
        if constexpr (FUSED) {
          if (block_idx > 0) {
            needs_rescale |= subgroup_any_less(tA_max(i), new_max);
          }
        }
        tA_max(i) = new_max;
      }

      CUTE_UNROLL
      for (int i = 0; i < tSrS.size(); i++) {
        tSrS(i) = sycl::native::exp2(params.sm_scale_div_log2 * tSrS(i) -
                                     broadcast<0>(tA_max, tSrS, i));
      }

      FragARow rescale;
      if (block_idx > 0 && needs_rescale) {
        CUTE_UNROLL
        for (int i = 0; i < tA_max.size(); i++) {
          rescale(i) = sycl::native::exp2(tA_prev_max(i) - tA_max(i));
          tA_sum(i) *= rescale(i);
        }
      }

      auto tA_bsum = reduce<1>(tSrS, sycl::plus<void>{});
      CUTE_UNROLL
      for (int i = 0; i < tA_sum.size(); i++) {
        tA_sum(i) += tA_bsum(i);
      }
      return std::make_tuple(rescale, needs_rescale);
    };

    auto tArP = thr_mma_pv.partition_sg_fragment_A(proxyP);
    auto tVrV = thr_copy_v.partition_sg_fragment_D(gV_split(_, _, 0, 0));
    auto tArV = thr_mma_pv.partition_sg_fragment_B(gV_split(_, _, 0, 0));

    auto pv_mma_loaded_tile = [&](auto &loaded_v, int local_v_tile_idx) {
      reorder(loaded_v, tArV);
      cute::gemm(mma_pv, tArP, tArV,
                 tArA(_, _, _, local_v_tile_idx));
    };

    auto pv_gemm_one_tile = [&](int block_idx, int local_v_tile_idx) {
      copy(tiled_copy_v,
           tVgV(_, _, _, local_v_tile_idx, FUSED ? 0 : block_idx), tVrV);
      reorder(tVrV, tArV);
      cute::gemm(mma_pv, tArP, tArV, tArA(_, _, _, local_v_tile_idx));
    };

    auto reduce_L = [&]() {
      if constexpr (ReduceK{} == _1{}) {
        return std::make_tuple(tArA, tA_max, tA_sum, true);
      } else {
        auto thr_vak = group<1, 3>(mma_pv.get_thr_layout_vmnk())
                           .get_flat_coord(assert_uniform(thr_id));
        auto a_tile = get<1>(thr_vak);
        auto k_blk = get<2>(thr_vak);

        auto shape_A =
            append(append(SGTileShapeA{}, ReduceK{}), SGPerWG{} / ReduceK{});
        auto shape_A_row =
            make_shape(get<0>(SGTileShapeO{}), shape(ReduceSGLayout{}),
                       ReduceK{}, SGPerWG{} / ReduceK{});
        auto sA_layout = group<2, 4>(
            flat_divide(make_ordered_layout(shape_A, Step<_1, _0, _2, _3>{}),
                        SGTileShapeO{}));
        auto sA_row_stride =
            make_stride(_1{}, make_stride(get<0>(shape_A_row), _0{}),
                        AlignedSGTileA_Q{}, AlignedSGTileA_Q{} * ReduceK{});
        auto sA_row_layout = make_layout(shape_A_row, sA_row_stride);
        auto basis2 = make_basis_like(SGTileShapeO{});
        auto sA_coords = make_layout(
            append(SGTileShapeO{}, shape(ReduceSGLayout{})),
            append(basis2, product_each(zip(SGTileShapeO{}, basis2))));

        auto sA = make_tensor(make_smem_ptr<ElementA>(&shared_storage.a_data),
                              sA_layout);
        auto sA_max = make_tensor(
            make_smem_ptr<ElementA>(&shared_storage.a_max_data), sA_row_layout);
        auto sA_sum = make_tensor(
            make_smem_ptr<ElementA>(&shared_storage.a_sum_data), sA_row_layout);

        copy_block_r2s(tA_max, sA_max(_, _, k_blk, a_tile));
        barrier_arrive(ScopeWorkgroup, SemanticsRelease | SemanticsWGMemory);
        copy_block_r2s(tA_sum, sA_sum(_, _, k_blk, a_tile));
        copy_block_r2s(tArA, sA(_, _, _, k_blk, a_tile), sA_coords);

        bool active = (k_blk < size(ReduceSGLayout{})) ||
                      (ReduceK{} == size(ReduceSGLayout{}));
        barrier_wait(ScopeWorkgroup, SemanticsAcquire | SemanticsWGMemory);
        barrier_arrive(ScopeWorkgroup, SemanticsRelease | SemanticsWGMemory);

        ReduceFragA rA;
        ReduceFragARow rA_sum, rA_max, rA_kmax[ReduceK{}];

        if (active) {
          CUTLASS_PRAGMA_UNROLL
          for (int kr = 0; kr < ReduceK{}; kr++) {
            copy_block_s2r(sA_max(_, k_blk, kr, a_tile), rA_kmax[kr]);
          }

          rA_max = rA_kmax[0];
          for (int kr = 1; kr < ReduceK{}; kr++) {
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < rA_max.size(); i++) {
              rA_max(i) = cute::max(rA_max(i), rA_kmax[kr](i));
            }
          }

          for (int kr = 0; kr < ReduceK{}; kr++) {
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < rA_max.size(); i++) {
              rA_kmax[kr](i) = sycl::native::exp2(rA_kmax[kr](i) - rA_max(i));
            }
          }
        }

        barrier_wait(ScopeWorkgroup, SemanticsAcquire | SemanticsWGMemory);

        if (active) {
          clear(rA_sum);
          CUTLASS_PRAGMA_UNROLL
          for (int kr = 0; kr < ReduceK{}; kr++) {
            ReduceFragARow rA_sum_read;
            copy_block_s2r(sA_sum(_, k_blk, kr, a_tile), rA_sum_read);
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < rA_sum_read.size(); i++) {
              rA_sum(i) += rA_sum_read(i) * rA_kmax[kr](i);
            }
          }

          clear(rA);
          CUTLASS_PRAGMA_UNROLL
          for (int kr = 0; kr < ReduceK{}; kr++) {
            ReduceFragA rA_read;
            copy_block_s2r(sA(_, _, k_blk, kr, a_tile), sA_coords(_, _, 0),
                           rA_read);
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < rA_read.size(); i++) {
              rA(i) += rA_read(i) * broadcast<0>(rA_kmax[kr], rA, i);
            }
          }
        }
        return std::make_tuple(rA, rA_max, rA_sum, active);
      }
    };

    auto final_rescale_and_store_o = [&]() {
      auto [rA, rA_max, rA_sum, active] = reduce_L();
      if (!active)
        return;

      constexpr int valid_tid_per_sg =
          Traits::B_H / get<0>(typename Traits::SubgroupLayoutQK{}.shape());
      static_assert(
          valid_tid_per_sg <= Traits::SUBGROUP_SIZE,
          "valid_tid_per_sg must be less than or equal to SUBGROUP_SIZE");
        if (lse != nullptr && v_split_idx == 0 && d_group_id == 0 &&
          tid_in_sg < valid_tid_per_sg &&
          sg_id_in_d_group * valid_tid_per_sg < Traits::B_H) {
        int local_head_idx =
            sg_id_in_d_group * valid_tid_per_sg + tid_in_sg;
        int head_idx = cur_head_start_idx + local_head_idx;
        if (head_idx < params.h_q) {
          const int64_t lse_idx = batch_idx_64 * stride_lse_b +
                                  seq_idx_64 * stride_lse_s_q + head_idx;

          float row_max = -INFINITY;
          if (rA_max(0) !=
              params.sm_scale_div_log2 *
                  cutlass::platform::numeric_limits<ElementA>::lowest()) {
            row_max = rA_max(0) * LOG_E_2;
          }

          float row_lse = INFINITY;
          if (rA_sum(0) > 0.f) {
            row_lse = row_max + sycl::native::log2(rA_sum(0)) * LOG_E_2;
          }
          lse[lse_idx] = row_lse;
        }
      }

      if constexpr (HAS_ATTN_SINK) {
        if constexpr (ReduceK{} > 1) {
          auto thr_vak = group<1, 3>(mma_pv.get_thr_layout_vmnk())
                             .get_flat_coord(assert_uniform(thr_id));
          // Under Q_SPLIT>1 the head-block is split at the subgroup level along
          // M: group<1,3> merges (M,N) into thr_vak mode 1 and N=1, so
          // get<1>(thr_vak) is the M-group index (0..Q_SPLIT-1) and each M-group
          // owns B_H/Q_SPLIT contiguous heads. For Q_SPLIT=1 this is 0 (M=1 =>
          // get<1>==0), preserving the split-K-only mapping. Omitting it makes
          // M-group 1 read the wrong attn_sink head => wrong denominator.
          int m_group_head_offset =
              get<1>(thr_vak) * (Traits::B_H / Traits::Q_SPLIT);
          int reduce_head_offset =
              (get<2>(thr_vak) / ReduceSGV{}) * get<0>(SGTileShapeO{});

          CUTE_UNROLL
          for (int i = 0; i < rA.size(); ++i) {
            auto global_exp_sum = broadcast<0>(rA_sum, rA, i);
            ElementA final_rescale = global_exp_sum != 0
                                         ? ElementA(1) / global_exp_sum
                                         : ElementA(0);
            int local_head_idx = get<0>(rA.tv_layout()(0, i));
            int head_idx = cur_head_start_idx + m_group_head_offset +
                           reduce_head_offset + local_head_idx;
            if (head_idx < params.h_q) {
              auto global_max = broadcast<0>(rA_max, rA, i);
              float attn_sink_val = params.attn_sink[head_idx];
              ElementA sink_exp_sum = sycl::native::exp2(
                  static_cast<ElementA>(attn_sink_val *
                                        FLASH_NAMESPACE::LOG_2_E) -
                  global_max);
              ElementA global_exp_sum_with_sink = global_exp_sum + sink_exp_sum;
              final_rescale = global_exp_sum_with_sink != 0
                                  ? ElementA(1) / global_exp_sum_with_sink
                                  : ElementA(0);
            }
            rA(i) *= final_rescale;
          }
        } else {
          if (tid_in_sg < valid_tid_per_sg &&
              sg_id_in_d_group * valid_tid_per_sg < Traits::B_H) {
            int local_head_idx =
                sg_id_in_d_group * valid_tid_per_sg + tid_in_sg;
            int head_idx = cur_head_start_idx + local_head_idx;
            if (head_idx < params.h_q && params.attn_sink) {
              float attn_sink_val = params.attn_sink[head_idx];
              CUTE_UNROLL
              for (int i = 0; i < rA_sum.size(); ++i) {
                rA_sum(i) += sycl::native::exp2(
                    static_cast<ElementA>(attn_sink_val *
                                          FLASH_NAMESPACE::LOG_2_E) -
                    rA_max(i));
              }
            }
          }

          CUTE_UNROLL
          for (int i = 0; i < rA_sum.size(); ++i) {
            if (rA_sum(i) != 0) {
              rA_sum(i) = ElementA(1) / rA_sum(i);
            } else {
              rA_sum(i) = 0;
            }
          }

          CUTE_UNROLL
          for (int i = 0; i < rA.size(); ++i) {
            rA(i) *= broadcast<0>(rA_sum, rA, i);
          }
        }
      } else {
        CUTE_UNROLL
        for (int i = 0; i < rA_sum.size(); ++i) {
          if (rA_sum(i) != 0) {
            rA_sum(i) = ElementA(1) / rA_sum(i);
          } else {
            rA_sum(i) = 0;
          }
        }

        CUTE_UNROLL
        for (int i = 0; i < rA.size(); ++i) {
          rA(i) *= broadcast<0>(rA_sum, rA, i);
        }
      }

      reorder(rA, tOrO);
      copy(tiled_copy_O, tOrO, tOgO);
    };

    constexpr int FUSED_TOTAL_D_TILES =
        D_QK / get<2>(TileShapeQK{});
    constexpr int FUSED_BASE_D_TILES =
        FUSED_TOTAL_D_TILES / Traits::D_SPLIT_GROUPS;
    constexpr int FUSED_EXTRA_D_TILES =
        FUSED_TOTAL_D_TILES % Traits::D_SPLIT_GROUPS;
    static_assert(!FUSED || D_QK == 512 || D_QK == 576,
                  "fused decode supports D_QK 512 or 576");
    static_assert(!FUSED ||
                      FUSED_BASE_D_TILES * Traits::D_SPLIT_GROUPS +
                              FUSED_EXTRA_D_TILES ==
                          FUSED_TOTAL_D_TILES,
                  "split-D groups must cover every QK tile");
    static_assert(!FUSED || D_QK != 576 ||
                      (Traits::D_SPLIT_GROUPS == 4 &&
                       FUSED_BASE_D_TILES == 4 &&
                       FUSED_EXTRA_D_TILES == 2),
                  "decode D_QK=576 must use a 5/5/4/4 QK split");
    const int fused_d_start =
        d_group_id * FUSED_BASE_D_TILES +
        cute::min(d_group_id, FUSED_EXTRA_D_TILES);

    if constexpr (FUSED && Traits::B_H == 16) {
      static_assert(FUSED_BASE_D_TILES <= 4,
                    "resident-Q tuple must cover every base D tile");
      for_each(make_seq<FUSED_BASE_D_TILES>{}, [&](auto tile) {
        constexpr int i = decltype(tile)::value;
        copy(tiled_copy_Q, tQgQ(_, _, _, fused_d_start + i),
             get<i>(resident_q));
      });
      if constexpr (FUSED_EXTRA_D_TILES > 0) {
        if (d_group_id < FUSED_EXTRA_D_TILES) {
          copy(tiled_copy_Q,
               tQgQ(_, _, _, fused_d_start + FUSED_BASE_D_TILES),
               get<FUSED_BASE_D_TILES>(resident_q));
        }
      }
    }
    if constexpr (FUSED && Traits::B_H == 32) {
      // Q is genuinely cold for the transient-Q h32 path, so prefetch it once
      // before the topk loop. H16 loads Q into resident fragments instead.
      for_each(make_seq<FUSED_BASE_D_TILES>{}, [&](auto tile) {
        constexpr int i = decltype(tile)::value;
        prefetch(prefetch_q, pQgQ(_, _, _, fused_d_start + i));
      });
      if constexpr (FUSED_EXTRA_D_TILES > 0) {
        if (d_group_id < FUSED_EXTRA_D_TILES) {
          prefetch(prefetch_q,
                   pQgQ(_, _, _, fused_d_start + FUSED_BASE_D_TILES));
        }
      }
    }

    constexpr int PARTIAL_GROUP_STRIDE =
        Traits::SG_PER_D_GROUP * SplitDFragSSize;
    const int partial_subgroup_offset =
        sg_id_in_d_group * SplitDFragSSize;
    const int main_topk_blocks = main_topk_blocks_override >= 0
      ? main_topk_blocks_override
      : ceil_div(params.topk, Traits::B_TOPK);
    const int extra_topk_blocks = extra_topk_blocks_override >= 0
      ? extra_topk_blocks_override
      : ceil_div(params.extra_topk, Traits::B_TOPK);
    const int total_topk_blocks =
        FUSED ? main_topk_blocks + extra_topk_blocks
              : ceil_div(params.gathered_topk, Traits::B_TOPK);
    const int end_topk_block =
        last_topk_block < 0 ? total_topk_blocks
                            : cute::min(last_topk_block, total_topk_blocks);
    CUTE_NO_UNROLL
    for (int topk_idx = first_topk_block;
         topk_idx < end_topk_block; ++topk_idx) {
      const int local_topk_block = topk_idx - first_topk_block;
      const bool is_extra_scope = FUSED && topk_idx >= main_topk_blocks;
      const int scope_block_idx =
          is_extra_scope ? topk_idx - main_topk_blocks : topk_idx;
      stage_fused_topk_block(scope_block_idx, is_extra_scope,
                             local_topk_block > 0);
      // Consumed by the next iteration's staging; its latency hides behind
      // this block's QK, softmax and PV.
      if constexpr (FUSED) {
        if (topk_idx + 1 < end_topk_block) {
          const bool next_extra = topk_idx + 1 >= main_topk_blocks;
          prefetched_lane_token = load_lane_token(
              next_extra ? topk_idx + 1 - main_topk_blocks : topk_idx + 1,
              next_extra);
        }
      }
      if constexpr (FUSED && Traits::B_H == 32) {
        for_each(make_seq<FUSED_BASE_D_TILES>{}, [&](auto tile) {
          constexpr int i = decltype(tile)::value;
          prefetch(prefetch_k,
                   pKgK(_, _, _, _0{}, fused_d_start + i));
        });
        if constexpr (FUSED_EXTRA_D_TILES > 0) {
          if (d_group_id < FUSED_EXTRA_D_TILES) {
            prefetch(prefetch_k,
                     pKgK(_, _, _, _0{},
                          fused_d_start + FUSED_BASE_D_TILES));
          }
        }
      }
      clear(tSrS);
      if constexpr (FUSED && Traits::D_SPLIT_GROUPS > 1) {
        if constexpr (Traits::B_H == 32) {
          constexpr int PAIRED_D_TILES =
              (FUSED_BASE_D_TILES / 2) * 2;
          for_each(make_seq<PAIRED_D_TILES / 2>{}, [&](auto pair) {
            constexpr int i = 2 * decltype(pair)::value;
            const int d_tile_0 = fused_d_start + i;
            const int d_tile_1 = d_tile_0 + 1;
            copy(tiled_copy_Q, tQgQ(_, _, _, d_tile_0), tQrQ);
            copy(tiled_copy_k, tKgK(_, _, _, _0{}, d_tile_0), tKrK);
            copy(tiled_copy_Q, tQgQ(_, _, _, d_tile_1), tQrQ_next);
            copy(tiled_copy_k, tKgK(_, _, _, _0{}, d_tile_1), tKrK_next);
            qk_mma_loaded_tile(tQrQ, tKrK);
            qk_mma_loaded_tile(tQrQ_next, tKrK_next);
          });
          if constexpr (FUSED_BASE_D_TILES % 2 != 0) {
            const int d_tile =
                fused_d_start + FUSED_BASE_D_TILES - 1;
            qk_gemm_one_tile(topk_idx, d_tile);
          }
          if constexpr (FUSED_EXTRA_D_TILES > 0) {
            if (d_group_id < FUSED_EXTRA_D_TILES) {
              qk_gemm_one_tile(
                  topk_idx, fused_d_start + FUSED_BASE_D_TILES);
            }
          }
        } else if constexpr (Traits::B_H == 16) {
          constexpr int PAIRED_D_TILES =
              (FUSED_BASE_D_TILES / 2) * 2;
          for_each(make_seq<PAIRED_D_TILES / 2>{}, [&](auto pair) {
            constexpr int i = 2 * decltype(pair)::value;
            const int d_tile_0 = fused_d_start + i;
            const int d_tile_1 = d_tile_0 + 1;
            copy(tiled_copy_k, tKgK(_, _, _, _0{}, d_tile_0), tKrK);
            copy(tiled_copy_k, tKgK(_, _, _, _0{}, d_tile_1), tKrK_next);
            qk_mma_loaded_tile(get<i>(resident_q), tKrK);
            qk_mma_loaded_tile(get<i + 1>(resident_q), tKrK_next);
          });
          if constexpr (FUSED_BASE_D_TILES % 2 != 0) {
            constexpr int i = FUSED_BASE_D_TILES - 1;
            copy(tiled_copy_k,
                 tKgK(_, _, _, _0{}, fused_d_start + i), tKrK);
            qk_mma_loaded_tile(get<i>(resident_q), tKrK);
          }
          if constexpr (FUSED_EXTRA_D_TILES > 0) {
            if (d_group_id < FUSED_EXTRA_D_TILES) {
              constexpr int i = FUSED_BASE_D_TILES;
              copy(tiled_copy_k,
                   tKgK(_, _, _, _0{}, fused_d_start + i), tKrK);
              qk_mma_loaded_tile(get<i>(resident_q), tKrK);
            }
          }
        } else {
          CUTE_UNROLL
          for (int i = 0; i < FUSED_BASE_D_TILES; ++i) {
            qk_gemm_one_tile(topk_idx, fused_d_start + i);
          }
          if constexpr (FUSED_EXTRA_D_TILES > 0) {
            if (d_group_id < FUSED_EXTRA_D_TILES) {
              qk_gemm_one_tile(
                  topk_idx, fused_d_start + FUSED_BASE_D_TILES);
            }
          }
        }

        float *partial_s =
            reinterpret_cast<float *>(&shared_storage.partial_s[0]);
        float *my_partial =
            partial_s + static_cast<int>(d_group_id * PARTIAL_GROUP_STRIDE) +
            partial_subgroup_offset;
        copy_block_r2s_unordered<4>(tSrS, my_partial);
        sycl::group_barrier(get_nd_item<3>().get_group());

        CUTE_UNROLL
        for (int partner_group = 0;
             partner_group < Traits::D_SPLIT_GROUPS; ++partner_group) {
          if (partner_group == d_group_id) {
            continue;
          }
          SplitDFragS partner;
          const float *partner_partial =
              partial_s + static_cast<int>(partner_group * PARTIAL_GROUP_STRIDE) +
              partial_subgroup_offset;
          copy_block_s2r_unordered<4>(partner_partial, partner);
          CUTE_UNROLL
          for (int i = 0; i < tSrS.size(); ++i) {
            tSrS(i) += partner(i);
          }
        }
      } else {
        CUTE_UNROLL
        for (int i = 0; i < (D_QK / get<2>(TileShapeQK{})); ++i) {
          qk_gemm_one_tile(topk_idx, i);
        }
      }

      mask_rS(scope_block_idx, is_extra_scope);
      auto [rescale, needs_rescale] =
          online_softmax_and_rescale_o(local_topk_block);

      reorder(tSrS, tArP);

      if constexpr (FUSED && Traits::D_SPLIT_GROUPS > 1) {
        if constexpr (Traits::B_H == 32) {
          CUTE_UNROLL
          for (int i = 0; i < V_TILE_PER_SPLIT; ++i) {
            copy(tiled_copy_v, tVgV(_, _, _, i, _0{}), tVrV);
            reorder(tVrV, tArV);
            if (local_topk_block > 0 && needs_rescale) {
              CUTE_UNROLL
              for (int j = 0; j < tArA.size() / V_TILE_PER_SPLIT; ++j) {
                tArA(_, _, _, i)(j) *= broadcast<0>(rescale, tArA, j);
              }
            }
            cute::gemm(mma_pv, tArP, tArV, tArA(_, _, _, i));
          }
        } else if constexpr (Traits::B_H == 16) {
          if (local_topk_block > 0 && needs_rescale) {
            CUTE_UNROLL
            for (int i = 0; i < tArA.size(); ++i) {
              tArA(i) *= broadcast<0>(rescale, tArA, i);
            }
          }
          CUTE_UNROLL
          for (int i = 0; i < V_TILE_PER_SPLIT; ++i) {
            pv_gemm_one_tile(/*block_idx=*/0, i);
          }
        } else {
          if (local_topk_block > 0 && needs_rescale) {
            CUTE_UNROLL
            for (int i = 0; i < tArA.size(); ++i) {
              tArA(i) *= broadcast<0>(rescale, tArA, i);
            }
          }
          CUTE_UNROLL
          for (int i = 0; i < V_TILE_PER_SPLIT; ++i) {
            pv_gemm_one_tile(/*block_idx=*/0, i);
          }
        }
      } else {
        if (local_topk_block > 0 && needs_rescale) {
          CUTE_UNROLL
          for (int i = 0; i < tArA.size(); i++) {
            tArA(i) *= broadcast<0>(rescale, tArA, i);
          }
        }
        CUTE_UNROLL
        for (int i = 0; i < V_TILE_PER_SPLIT; ++i) {
          pv_gemm_one_tile(topk_idx, i);
        }
      }
    }

    final_rescale_and_store_o();
  }
};

// Main and extra topk block counts of one batch row, clamped by topk_length
// and extra_topk_length. Blocks past these counts are fully masked.
template <bool HAVE_TOPK_LENGTH, typename Traits>
CUTLASS_DEVICE void
sparse_decode_fused_topk_blocks(const SparseAttnDecodeParams &params,
                                int batch_idx, int &main_blocks,
                                int &extra_blocks) {
  int actual_topk = params.topk;
  int actual_extra_topk = params.extra_kv != nullptr ? params.extra_topk : 0;
  if constexpr (HAVE_TOPK_LENGTH) {
    const int64_t batch_idx_64 = batch_idx;
    if (params.topk_length != nullptr) {
      actual_topk = cute::max(
          0,
          cute::min(
              actual_topk,
              params.topk_length[batch_idx_64 * params.stride_topk_length_b]));
    }
    if (params.extra_topk_length != nullptr) {
      actual_extra_topk = cute::max(
          0, cute::min(
                 actual_extra_topk,
                 params.extra_topk_length[batch_idx_64 *
                                          params.stride_extra_topk_length_b]));
    }
  }
  main_blocks = ceil_div(actual_topk, Traits::B_TOPK);
  extra_blocks = ceil_div(actual_extra_topk, Traits::B_TOPK);
}

// Loop bounds for the non-split fused kernels: the clamped counts with
// topk_length, otherwise -1 (the full static width).
template <bool HAVE_TOPK_LENGTH, typename Traits>
CUTLASS_DEVICE void
sparse_decode_fused_loop_topk_blocks(const SparseAttnDecodeParams &params,
                                     int batch_idx, int &main_blocks,
                                     int &extra_blocks) {
  main_blocks = -1;
  extra_blocks = -1;
  if constexpr (HAVE_TOPK_LENGTH) {
    sparse_decode_fused_topk_blocks<HAVE_TOPK_LENGTH, Traits>(
        params, batch_idx, main_blocks, extra_blocks);
  }
}

template <int D_QK, bool HAVE_TOPK_LENGTH, bool HAS_ATTN_SINK,
          typename Traits, ModelType MODEL_TYPE, bool POW2_PAGES = true>
class SparseDecodeDirectFusedKernel {
public:
  using Params = SparseAttnDecodeParams;
  using DenseKernel =
      DenseDecodeFwdKernel<D_QK, HAVE_TOPK_LENGTH, HAS_ATTN_SINK, Traits,
                           MODEL_TYPE, /*FUSED=*/true, POW2_PAGES>;

  static constexpr int NUM_THREADS = Traits::NUM_THREADS;
  static constexpr int SharedStorageSize = DenseKernel::SharedStorageSize;

  CUTLASS_DEVICE
  void operator()(const Params &params, char *smem_buf) const {
    const int head_bid = int(BlockIdxX());
    const int sequence_idx = int(BlockIdxY());
    const int batch_idx = sequence_idx / params.s_q;
    const int seq_idx = sequence_idx - batch_idx * params.s_q;
    const int num_head_blocks = ceil_div(params.h_q, Traits::B_H);
    const int slot_idx = sequence_idx * num_head_blocks + head_bid;
    int main_topk_blocks = 0, extra_topk_blocks = 0;
    sparse_decode_fused_loop_topk_blocks<HAVE_TOPK_LENGTH, Traits>(
        params, batch_idx, main_topk_blocks, extra_topk_blocks);

    DenseKernel dense_kernel;
    dense_kernel.run_work_item(
        params, smem_buf, batch_idx, seq_idx, head_bid, /*v_split_idx=*/0,
        slot_idx, /*first_topk_block=*/0, /*last_topk_block=*/-1,
        /*out_override=*/nullptr, /*lse_override=*/nullptr, 0, 0, 0, 0, 0,
        main_topk_blocks, extra_topk_blocks);
  }
};

// Persistent fused decode keeps the same per-task computation as the direct
// kernel but launches a bounded physical grid. Each worker exclusively owns
// one compact [B_TOPK,D_QK] scratch slot and reuses it while grid-striding over
// logical (batch, query, head-block) tasks.
template <int D_QK, bool HAVE_TOPK_LENGTH, bool HAS_ATTN_SINK,
          typename Traits, ModelType MODEL_TYPE, bool POW2_PAGES = true>
class SparseDecodePersistentFusedKernel {
public:
  using Params = SparseAttnDecodeParams;
  using DenseKernel =
      DenseDecodeFwdKernel<D_QK, HAVE_TOPK_LENGTH, HAS_ATTN_SINK, Traits,
                           MODEL_TYPE, /*FUSED=*/true, POW2_PAGES>;

  static constexpr int NUM_THREADS = Traits::NUM_THREADS;
  static constexpr int SharedStorageSize = DenseKernel::SharedStorageSize;

  CUTLASS_DEVICE
  void operator()(const Params &params, char *smem_buf) const {
    const int core_id = int(BlockIdxX());
    const int wave_id = int(BlockIdxY());
    const int worker_id =
        core_id * params.fused_persistent_waves + wave_id;
    const int physical_wgs =
        params.num_sm * params.fused_persistent_waves;
    const int num_head_blocks = ceil_div(params.h_q, Traits::B_H);
    const int logical_tasks = params.b * params.s_q * num_head_blocks;

    DenseKernel dense_kernel;
    CUTE_NO_UNROLL
    for (int task_idx = worker_id; task_idx < logical_tasks;
         task_idx += physical_wgs) {
      const int sequence_idx = task_idx / num_head_blocks;
      const int head_bid = task_idx - sequence_idx * num_head_blocks;
      const int batch_idx = sequence_idx / params.s_q;
      const int seq_idx = sequence_idx - batch_idx * params.s_q;
      int main_topk_blocks = 0, extra_topk_blocks = 0;
      sparse_decode_fused_loop_topk_blocks<HAVE_TOPK_LENGTH, Traits>(
          params, batch_idx, main_topk_blocks, extra_topk_blocks);

      dense_kernel.run_work_item(params, smem_buf, batch_idx, seq_idx, head_bid,
                                 /*v_split_idx=*/0, /*slot_idx=*/worker_id,
                                 /*first_topk_block=*/0, /*last_topk_block=*/-1,
                                 /*out_override=*/nullptr,
                                 /*lse_override=*/nullptr, 0, 0, 0, 0, 0,
                                 main_topk_blocks, extra_topk_blocks);
    }
  }
};

template <int D_QK, bool HAVE_TOPK_LENGTH, typename Traits,
          ModelType MODEL_TYPE, bool POW2_PAGES = true>
class SparseDecodeSplitKVFusedKernel {
  public:
    using Params = SparseAttnDecodeParams;
    // Split partials must be normalized without the sink. The reducer merges
    // their log-sum-exp states first and applies params.attn_sink exactly once;
    // enabling it here would add the same sink independently to every split.
    using DenseKernel = DenseDecodeFwdKernel<
      D_QK, HAVE_TOPK_LENGTH, /*HAS_ATTN_SINK=*/false, Traits,
      MODEL_TYPE, /*FUSED=*/true, POW2_PAGES>;

    static constexpr int NUM_THREADS = Traits::NUM_THREADS;
    static constexpr int SharedStorageSize = DenseKernel::SharedStorageSize;

    CUTLASS_DEVICE
    void operator()(const Params &params, char *smem_buf) const {
    const int head_bid = int(BlockIdxX());
    const int sequence_idx = int(BlockIdxY());
    const int split_idx = int(BlockIdxZ());
    const int batch_idx = sequence_idx / params.s_q;
    const int seq_idx = sequence_idx - batch_idx * params.s_q;
    const int num_head_blocks = ceil_div(params.h_q, Traits::B_H);
    int main_topk_blocks = 0, extra_topk_blocks = 0;
    sparse_decode_fused_topk_blocks<HAVE_TOPK_LENGTH, Traits>(
        params, batch_idx, main_topk_blocks, extra_topk_blocks);
    const int total_blocks = main_topk_blocks + extra_topk_blocks;
    const int blocks_per_split =
      ceil_div(total_blocks, params.num_kv_splits);
    const int first_block =
      cute::min(split_idx * blocks_per_split, total_blocks);
    const int last_block =
      cute::min(first_block + blocks_per_split, total_blocks);
    const int slot_idx =
      (sequence_idx * num_head_blocks + head_bid) * params.num_kv_splits +
      split_idx;

    DenseKernel{}.run_work_item(
      params, smem_buf, batch_idx, seq_idx, head_bid,
      /*v_split_idx=*/0, slot_idx, first_block, last_block,
        params.o_accum
          + static_cast<int64_t>(split_idx) * params.stride_o_accum_split,
        params.lse_accum
          + static_cast<int64_t>(split_idx) * params.stride_lse_accum_split,
      params.stride_o_accum_b,
      params.stride_o_accum_s_q,
      params.stride_o_accum_h_q,
      params.stride_lse_accum_b,
      params.stride_lse_accum_s_q,
      main_topk_blocks,
      extra_topk_blocks);
    }
  };

  inline bool sparse_mla_decode_fused_pages_pow2(
      const XPUSparseDecodeAttnFwdParams &params) {
    return params.page_block_shift >= 0 &&
           (params.extra_kv == nullptr || params.extra_page_block_shift >= 0);
  }

  template <int D_QK, bool HAVE_TOPK_LENGTH, ModelType MODEL_TYPE, int B_H,
            bool POW2_PAGES>
  sycl::event submit_sparse_mla_decode_fp8_v1_splitkv_attention_policy(
    const XPUSparseDecodeAttnFwdParams &params) {
    using Config = FusedDecodeSplitDConfig<B_H, D_QK>;
    using Traits = KernelTraits<
      B_H, /*V_SPLIT=*/1,
      /*B_TOPK=*/SPARSE_MLA_DECODE_FUSED_B_TOPK,
      /*NUM_SUBGROUPS=*/Config::NUM_SUBGROUPS,
      /*Q_SPLIT=*/Config::Q_SPLIT,
      /*D_SPLIT_GROUPS=*/Config::D_SPLIT_GROUPS>;
    using Kernel =
      SparseDecodeSplitKVFusedKernel<D_QK, HAVE_TOPK_LENGTH, Traits,
                                     MODEL_TYPE, POW2_PAGES>;

    dim3 block(Traits::NUM_THREADS, 1, 1);
    dim3 grid(ceil_div(params.h_q, Traits::B_H), params.b * params.s_q,
        params.num_kv_splits);
    const auto sycl_block = compat::dim3(block.x, block.y, block.z);
    const auto sycl_grid = compat::dim3(grid.x, grid.y, grid.z);
    compat::experimental::launch_properties launch_props{
      sycl::ext::oneapi::experimental::work_group_scratch_size(
        Kernel::SharedStorageSize)};
    compat::experimental::kernel_properties kernel_props{
      sycl::ext::oneapi::experimental::sub_group_size<Traits::SUBGROUP_SIZE>,
      DEEPKLOX_GRF_PROP(512)};
    compat::experimental::launch_policy policy{sycl_grid, sycl_block,
                           launch_props, kernel_props};
    return compat::experimental::launch<cutlass::device_kernel<Kernel>, Kernel>(
      policy, params.queue, static_cast<SparseAttnDecodeParams>(params));
  }

  // The fused kernels are defined in sparse_mla_decode_fp8_fused.hpp and
  // explicitly instantiated per (D_QK, HAVE_TOPK_LENGTH, MODEL_TYPE,
  // POW2_PAGES) in csrc/mla/instantiations/sparse_mla_decode_fp8_*fused_*.cpp,
  // so each page-addressing variant builds in its own translation unit.
  template <int D_QK, bool HAVE_TOPK_LENGTH, ModelType MODEL_TYPE,
            bool POW2_PAGES>
  sycl::event submit_sparse_mla_decode_fp8_v1_splitkv_fused_attention(
      const XPUSparseDecodeAttnFwdParams &params);

  template <int D_QK, bool HAVE_TOPK_LENGTH, ModelType MODEL_TYPE,
            bool POW2_PAGES>
  void launch_sparse_mla_decode_fp8_fused_kernel(
      const XPUSparseDecodeAttnFwdParams &params);

  template <int D_QK, bool HAVE_TOPK_LENGTH, ModelType MODEL_TYPE>
  sycl::event submit_sparse_mla_decode_fp8_v1_splitkv_attention(
      const XPUSparseDecodeAttnFwdParams &params) {
    return DISPATCH_BOOLEAN_FLAG(
        sparse_mla_decode_fused_pages_pow2(params), POW2_PAGES, [&] {
      return submit_sparse_mla_decode_fp8_v1_splitkv_fused_attention<
          D_QK, HAVE_TOPK_LENGTH, MODEL_TYPE, POW2_PAGES>(params);
    });
  }

template <int D_QK, bool HAVE_TOPK_LENGTH, bool HAS_ATTN_SINK,
          ModelType MODEL_TYPE, int B_H, bool POW2_PAGES>
void launch_sparse_mla_decode_fp8_fused_kernel_policy(
    const XPUSparseDecodeAttnFwdParams &params) {
  using Fp8Layout = KVCacheFormat<MODEL_TYPE>;
  using Config = FusedDecodeSplitDConfig<B_H, D_QK>;
  using Traits = KernelTraits<
      B_H, /*V_SPLIT=*/1,
      /*B_TOPK=*/SPARSE_MLA_DECODE_FUSED_B_TOPK,
      /*NUM_SUBGROUPS=*/Config::NUM_SUBGROUPS,
      /*Q_SPLIT=*/Config::Q_SPLIT,
      /*D_SPLIT_GROUPS=*/Config::D_SPLIT_GROUPS>;
    using DirectKernel = SparseDecodeDirectFusedKernel<
      D_QK, HAVE_TOPK_LENGTH, HAS_ATTN_SINK, Traits, MODEL_TYPE, POW2_PAGES>;
    using PersistentKernel = SparseDecodePersistentFusedKernel<
      D_QK, HAVE_TOPK_LENGTH, HAS_ATTN_SINK, Traits, MODEL_TYPE, POW2_PAGES>;

  TORCH_CHECK(params.h_kv == 1, "h_kv must be 1");
  TORCH_CHECK(params.h_q > 0, "h_q must be > 0");
  TORCH_CHECK(params.d_qk == D_QK,
              "Invalid d_qk for fused decode instantiation");
  TORCH_CHECK(params.d_v == Traits::D_V,
              "d_v must match fused decode traits");
  TORCH_CHECK(params.gathered_topk == params.topk + params.extra_topk,
              "gathered_topk must equal topk + extra_topk");
  TORCH_CHECK(params.gathered_k != nullptr,
              "fused decode requires compact BF16 scratch");
  TORCH_CHECK(params.gathered_valid_mask == nullptr,
              "fused decode derives validity directly from indices");
  TORCH_CHECK(params.page_block_size > 0,
              "fused decode requires page_block_size > 0");
    TORCH_CHECK(params.stride_kv_row == Fp8Layout::kHeadBytes,
          "fused decode requires KV wrapper rows with stride(1) equal "
          "to kHeadBytes");
  TORCH_CHECK(params.extra_kv == nullptr ||
                  (params.extra_page_block_size > 0 &&
                   params.stride_extra_kv_row ==
                       (params.extra_kv_mxfp4
                            ? SparseMxfp4Layout::kHeadBytes
                            : Fp8Layout::kHeadBytes)),
          "fused decode requires canonical extra-KV wrapper row strides");
  TORCH_CHECK(params.stride_q_h_q == D_QK &&
                  params.stride_o_h_q == Traits::D_V,
              "fused decode requires contiguous Q/O head dimensions");
  TORCH_CHECK(params.stride_gathered_k_topk == D_QK,
              "fused decode scratch row stride must equal D_QK");
  TORCH_CHECK(params.stride_gathered_k_s_q == Traits::B_TOPK * D_QK,
              "fused decode scratch slot must contain one topk tile");

  dim3 block(Traits::NUM_THREADS, 1, 1);
    const bool persistent = params.fused_persistent_waves > 0;
    if (persistent) {
    TORCH_CHECK(params.num_sm > 0,
          "persistent fused decode requires a positive num_sm");
    TORCH_CHECK(params.fused_persistent_waves == 4 ||
            params.fused_persistent_waves == 6 ||
            params.fused_persistent_waves == 8,
          "persistent fused decode waves must be 4, 6, or 8");
    }
    dim3 grid = persistent
      ? dim3(params.num_sm, params.fused_persistent_waves, 1)
      : dim3(ceil_div(params.h_q, Traits::B_H), params.b * params.s_q, 1);
  const auto sycl_block = compat::dim3(block.x, block.y, block.z);
  const auto sycl_grid = compat::dim3(grid.x, grid.y, grid.z);
    const int smem_size = DirectKernel::SharedStorageSize;
    compat::experimental::launch_properties launch_props{
      sycl::ext::oneapi::experimental::work_group_scratch_size(smem_size)};
  compat::experimental::kernel_properties kernel_props{
      sycl::ext::oneapi::experimental::sub_group_size<Traits::SUBGROUP_SIZE>,
      DEEPKLOX_GRF_PROP(512)};
  compat::experimental::launch_policy policy{sycl_grid, sycl_block,
                                               launch_props, kernel_props};
    if (persistent) {
    auto event = compat::experimental::launch<
      cutlass::device_kernel<PersistentKernel>, PersistentKernel>(
      policy, params.queue, static_cast<SparseAttnDecodeParams>(params));
    } else {
    auto event = compat::experimental::launch<
      cutlass::device_kernel<DirectKernel>, DirectKernel>(
      policy, params.queue, static_cast<SparseAttnDecodeParams>(params));
    }
}

template <int D_QK, bool HAVE_TOPK_LENGTH, bool HAS_ATTN_SINK,
          ModelType MODEL_TYPE, int B_H>
void launch_sparse_mla_decode_fp8_fwd_kernel_policy(
    const XPUSparseDecodeAttnFwdParams &params) {
  using Traits = KernelTraits<B_H>;

  TORCH_CHECK(params.h_kv == 1, "h_kv must be 1");
  TORCH_CHECK(params.h_q > 0, "h_q must be > 0");
  TORCH_CHECK(params.d_qk == D_QK,
              "Invalid d_qk for this kernel instantiation");
  TORCH_CHECK(params.d_v == Traits::D_V, "d_v must match KernelTraits::D_V");
  TORCH_CHECK(params.gathered_topk == params.topk + params.extra_topk,
              "gathered_topk must equal topk + extra_topk");

  using GatherDequantKernel =
      SparseDecodeGatherDequantKernel<D_QK, HAVE_TOPK_LENGTH, MODEL_TYPE>;
    using DenseKernel = DenseDecodeFwdKernel<
      D_QK, HAVE_TOPK_LENGTH, HAS_ATTN_SINK, Traits, MODEL_TYPE,
      /*FUSED=*/false>;

  if (params.gathered_topk > 0) {
    const int num_sequence_groups = params.b * params.s_q;
    const int num_topk_groups =
      ceil_div(params.gathered_topk, GatherDequantKernel::B_TOPK);
    const sycl::range<2> local_range(GatherDequantKernel::NUM_THREADS, 1);
    const sycl::range<2> global_range(
      size_t(num_sequence_groups) * GatherDequantKernel::NUM_THREADS,
      size_t(num_topk_groups));
    auto &queue = params.queue;
    deepklox::nd_launch<GatherDequantKernel>(
      queue, sycl::nd_range<2>(global_range, local_range),
      GatherDequantKernel{static_cast<SparseAttnDecodeParams>(params)});
  }

  {
    dim3 block(Traits::NUM_THREADS, 1, 1);
    dim3 grid(ceil_div(params.h_q, Traits::B_H) * params.s_q * params.b,
              Traits::V_SPLIT, 1);

    const auto sycl_block = compat::dim3(block.x, block.y, block.z);
    const auto sycl_grid = compat::dim3(grid.x, grid.y, grid.z);
    const int smem_size = DenseKernel::SharedStorageSize;

    compat::experimental::launch_properties launch_props{
        sycl::ext::oneapi::experimental::work_group_scratch_size(smem_size),
    };
    compat::experimental::kernel_properties kernel_props{
        sycl::ext::oneapi::experimental::sub_group_size<Traits::SUBGROUP_SIZE>,
        // use large GRF for attention computation
        DEEPKLOX_GRF_PROP(512)};
    compat::experimental::launch_policy policy{sycl_grid, sycl_block,
                                               launch_props, kernel_props};
    auto event =
        compat::experimental::launch<cutlass::device_kernel<DenseKernel>,
                                     DenseKernel>(
            policy, params.queue, static_cast<SparseAttnDecodeParams>(params));
  }
}

template <int D_QK, bool HAS_TOPK_LENGTH, ModelType MODEL_TYPE>
void launch_sparse_mla_decode_fp8_fwd_kernel(
    const XPUSparseDecodeAttnFwdParams &params) {
  if (params.fused_decode) {
    DISPATCH_BOOLEAN_FLAG(
        sparse_mla_decode_fused_pages_pow2(params), POW2_PAGES, [&] {
      launch_sparse_mla_decode_fp8_fused_kernel<
          D_QK, HAS_TOPK_LENGTH, MODEL_TYPE, POW2_PAGES>(params);
    });
    return;
  }

  // Chunk over the batch dimension so the per-chunk gathered workspace stays
  // L3-resident: the gather kernel writes gathered_k and the dense kernel
  // immediately reads it back, so sizing each chunk to fit in L3 keeps that
  // producer->consumer handoff on chip instead of round-tripping the whole
  // batch's gathered_k through DRAM (mirrors the sparse MLA prefill chunk
  // mechanism). The gathered workspaces hold params.gathered_k_b_chunk batches
  // and are reused every chunk; only the batched global inputs/outputs are
  // offset to the chunk's first batch. topk_length/extra_topk_length are
  // per-batch [b], so chunking on whole-batch boundaries keeps their indexing
  // correct.
  const int total_b = params.b;
  const int b_chunk =
      params.gathered_k_b_chunk > 0 ? params.gathered_k_b_chunk : total_b;

  // Reuse one host params snapshot across chunks. Only the chunk-local extent
  // and tensor base pointers change; the borrowed queue and all geometry/
  // stride fields remain constant.
  XPUSparseDecodeAttnFwdParams chunk_params = params;
  for (int b_start = 0; b_start < total_b; b_start += b_chunk) {
    const int cur_b = (total_b - b_start) < b_chunk ? (total_b - b_start) : b_chunk;

    chunk_params.b = cur_b;

    auto *q = reinterpret_cast<cutlass::bfloat16_t *>(params.q);
    chunk_params.q = static_cast<void *>(q + static_cast<int64_t>(b_start) *
                                                 params.stride_q_b);
    chunk_params.indices =
        params.indices + static_cast<int64_t>(b_start) * params.stride_indices_b;
    if (params.topk_length != nullptr) {
      chunk_params.topk_length = params.topk_length +
                                 static_cast<int64_t>(b_start) *
                                     params.stride_topk_length_b;
    }
    if (params.extra_indices != nullptr) {
      chunk_params.extra_indices =
          params.extra_indices +
          static_cast<int64_t>(b_start) * params.stride_extra_indices_b;
    }
    if (params.extra_topk_length != nullptr) {
      chunk_params.extra_topk_length =
          params.extra_topk_length +
          static_cast<int64_t>(b_start) * params.stride_extra_topk_length_b;
    }
    chunk_params.out =
        params.out + static_cast<int64_t>(b_start) * params.stride_o_b;
    chunk_params.lse =
      params.lse != nullptr
        ? params.lse +
            static_cast<int64_t>(b_start) * params.stride_lse_b
        : nullptr;
    // gathered_k / gathered_valid_mask are reused each chunk (indexed by the
    // chunk-local batch id), so they need no offset.

    DISPATCH_BOOLEAN_FLAG(chunk_params.attn_sink != nullptr, HAS_ATTN_SINK, [&] {
      // The validated non-fused decode policy is fixed at B_H=16. The former
      // switch called a selector that unconditionally returned 16, but still
      // forced AOT compilation of unreachable B_H=8/32/64 kernels in every
      // D_QK/topk-length translation unit.
      launch_sparse_mla_decode_fp8_fwd_kernel_policy<
          D_QK, HAS_TOPK_LENGTH, HAS_ATTN_SINK, MODEL_TYPE, 16>(chunk_params);
    });
  }
}


} // namespace FLASH_NAMESPACE
