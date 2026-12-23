// Copyright (C) 2026 Intel Corporation, All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Type configuration for the Xe3 MoE grouped GEMM.
//
// Every entry here is a pure type bag: element types, tensor strides, the MMA
// atom and the pipeline depth that the CuTe mainloops in
// `mainloop/xe_moe_mainloop.hpp` consume. There is no CollectiveMma /
// CollectiveEpilogue / GemmUniversal machinery -- the kernels are written
// directly in CuTe, so a "policy" is nothing more than the data the device
// code needs.
#pragma once

#include <cute/tensor.hpp>

#include "cutlass/cutlass.h"
#include "cutlass/detail/layout.hpp"
#include "cutlass/float8.h"
#include "cutlass/numeric_types.h"
#include "cutlass/util/packed_stride.hpp"

#include "greedy_dispatch.hpp"

namespace deepklox::moe::mxfp4_down {

using namespace cute;

// How the mainloop has to fold scales into the accumulator.
enum class MoEScaleKind {
  None,       // plain 16-bit GEMM
  MXBlock,    // e8m0 block scales consumed by the block-scaled DPAS
};

// Shared defaults. A/C/D are row-major (M,K)/(M,N); B is (N,K) dense along N
// ("RowMajor" in the CUTLASS tag world), which is what the torch wrapper
// validates. Sub-byte weights override StrideB to be dense along K.
struct MoEConfigBase {
  using ElementAccumulator = float;
  // The optional bias is always expanded to fp32 [total_M, N] by the caller.
  using ElementBias = float;

  using StrideA = cute::Stride<int64_t, _1, int64_t>;
  using StrideB = cute::Stride<_1, int64_t, int64_t>;
  using StrideC = cute::Stride<int64_t, _1, int64_t>;
  using StrideD = cute::Stride<int64_t, _1, int64_t>;
  using StrideScale = cute::Stride<_1, int64_t, int64_t>;

  // Store cache policy override for D (void keeps the CuTe default).
  using StoreCache = void;

  static constexpr MoEScaleKind ScaleKind = MoEScaleKind::None;
  static constexpr int ScaleBlock = 0;
  static constexpr int Stages = 4;
  // The dtype's widest tiles run their K loop without the per-K-tile
  // workgroup barrier.
  static constexpr bool WideTileBarrierFree = false;
  // Whether B arrives prepacked into the DPAS register image, and how many K
  // atoms each prepack group holds (see greedy_b_prepack_group).
  static constexpr int PrepackAtomGroup = 0;
  static constexpr bool PrepackB = false;
  // K tiles prefetched ahead with prepacked B; 0 keeps Stages.
  static constexpr int PrepackStages = 0;
};

#define MOE_PREPACK_B(DTYPE)                      \
  static constexpr int PrepackAtomGroup =         \
      greedy_b_prepack_group(GreedyDtype::DTYPE); \
  static constexpr bool PrepackB = PrepackAtomGroup > 0

// MXFP4: 4-bit e2m1 operands, weights dense along K.
struct MoEMxfp4Config : MoEConfigBase {
  using ElementA = cutlass::float_e2m1_t;
  using ElementB = cutlass::float_e2m1_t;
  using ElementMma = cutlass::float_e2m1_t;
  using ElementScaleA = cutlass::float_ue8m0_t;
  using ElementScaleB = cutlass::float_ue8m0_t;
  using ElementOutput = cutlass::bfloat16_t;
  using MmaAtom = MMA_Atom<XE_BDPAS_TT<8, float, ElementMma>>;
  using StrideB = cute::Stride<int64_t, _1, int64_t>;
  using StoreCache = cute::C<cute::XeStoreCachePolicy::kWB_UC_UC>;
  static constexpr MoEScaleKind ScaleKind = MoEScaleKind::MXBlock;
  static constexpr int ScaleBlock = 32;
  static constexpr int Stages = 4;
  static constexpr bool WideTileBarrierFree = true;
  static constexpr int PrepackStages = 2;
  MOE_PREPACK_B(MXFP4);
};

#undef MOE_PREPACK_B

}  // namespace deepklox::moe::mxfp4_down
