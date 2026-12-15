/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include "cute/tensor.hpp"

#include "cutlass/cutlass.h"
#include "cutlass/layout/layout.h"
#include <cutlass/numeric_types.h>

#include "../../namespace_config.h"

using namespace cute;

namespace FLASH_NAMESPACE {

template<typename ElementQO, typename ElementKV, int HEAD_DIM, int HEAD_DIM_V, bool IS_VARLEN, bool IS_SPLITKV, bool IS_PAGED = true>
struct FlashMlaDecodeTraits {
  using ElementQ = ElementQO;
  using ElementK = ElementKV;
  using ElementV = ElementKV;
  using ElementO = ElementQO;
  using ElementLSE = float;

  using StrideQ = Stride<int, _1, int, int>;
  using StrideK = Stride<int, _1, int, int>;
  using StrideV = Stride<_1, int, int, int>;
  using StrideO = Stride<int, _1, int, int>;
  using StrideOaccum = Stride<int, _1, int, int>;

  static constexpr bool IsVarLenQ = false; // for decode only
  static constexpr bool IsVarLenK = IS_VARLEN;
  static constexpr bool IsPaged = IS_PAGED;
  static constexpr bool IsSplitKV = IS_SPLITKV;
  static constexpr bool IsCasual = false;
  static constexpr bool IsLocal = false;
  static constexpr bool IsSink = false;

  // TODO: add check for HEAD_NUM_TILE_SIZE should be divisible by (num_q_heads/num_k_heads)
  static constexpr int HEAD_NUM_TILE_SIZE = 8;
  using TileShapeQK = Shape<Int<HEAD_NUM_TILE_SIZE>, _64, _64>;
  using TileShapePV = Shape<Int<HEAD_NUM_TILE_SIZE>, _32, _64>;
  using TileShapeOutput = Shape<Int<HEAD_NUM_TILE_SIZE>, Int<HEAD_DIM_V / 4>>;

  static constexpr int NumSG = 4;
  using SubgroupLayoutQK = Layout<Shape<_1, Int<NumSG>, _1>>;

  static constexpr int PipelineStages = 1;
};

} // namespace FLASH_NAMESPACE
