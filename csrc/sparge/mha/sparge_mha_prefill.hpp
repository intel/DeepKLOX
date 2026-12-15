/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Block-sparse XE3 MHA prefill configuration and launch.
 *
 * Assembles the forked mainloop/kernel (csrc/sparge/mha/sparge_mha_*.hpp) with
 * the shared epilogue and tile scheduler into one fixed tile configuration, so
 * the route metadata block geometry and the kernel geometry cannot drift.
 *
 * The dense prefill entry points pick the tile at runtime (small/large Q tile,
 * 512-wide Q tile on CRI); a block-sparse call cannot, because the caller built
 * its metadata rows for one BLK_Q. This file therefore fixes the tile and
 * exposes it through `block_shape()` so the Python layer can size the metadata.
 **************************************************************************************************/
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>

#include "cute/tensor.hpp"

#include "flash.h"
#include "register_policy.h"

#include "mha/xe_3/utils/mha_port.hpp"
#include "mha/xe_3/collective/mha_fwd_epilogue.hpp"
#include "mha/xe_3/kernel/mha_fwd_tile_scheduler.hpp"

#include "sparge/block_sparse_ktile.hpp"
#include "sparge/mha/sparge_mha_port.hpp"
#include "sparge/mha/sparge_mha_kernel.hpp"
#include "sparge/mha/sparge_mha_mainloop.hpp"

namespace deepklox::sparge::mha {

using namespace cute;
using namespace SPARGE_MHA_NAMESPACE::collective;

// Tile geometry of the block-sparse prefill, per head dimension, causality and
// Q element type. Mirrors the dense prefill-base configuration the block-sparse
// path is the sparse counterpart of: BLK_Q is 512 non-causal / 256 causal at
// D=128, and 256 at D=64. BLK_Q is what the route metadata rows are sized for,
// so it must not vary at runtime; the Python layer reads it back through
// block_shape() instead of hard-coding it.
template <int HeadDim, bool Causal, bool IsBf16>
struct BlockSparseTile;

#if INTEL_TARGET_XE35
// D=64 has a single geometry regardless of causality, as in the dense base
// configuration.
template <bool Causal, bool IsBf16>
struct BlockSparseTile<64, Causal, IsBf16> {
  using ShapeQK = Shape<_256, _64, _32>;
  using ShapePV = Shape<_256, _32, _64>;
  using ShapeOut = Shape<_256, _64>;
  using SubgroupLayoutQK = Layout<Shape<_8, _1, _1>>;
  static constexpr int PipelineStages = 2;
};

// D=128: the causal tile halves the Q tile (and the subgroup count) so a causal
// wave keeps enough work groups. The QK K-tile follows the MMA input type: bf16
// scores use a 64-wide head-dim tile, 16-bit MMA uses 128.
template <bool IsBf16>
struct BlockSparseTile<128, false, IsBf16> {
  using QKK = conditional_t<IsBf16, _64, _128>;
  using ShapeQK = Shape<_512, _64, QKK>;
  using ShapePV = Shape<_512, _64, _64>;
  using ShapeOut = Shape<_512, _128>;
  using SubgroupLayoutQK = Layout<Shape<_32, _1, _1>>;
  static constexpr int PipelineStages = 2;
};

template <bool IsBf16>
struct BlockSparseTile<128, true, IsBf16> {
  using QKK = conditional_t<IsBf16, _64, _128>;
  using ShapeQK = Shape<_256, _64, QKK>;
  using ShapePV = Shape<_256, _64, _64>;
  using ShapeOut = Shape<_256, _128>;
  using SubgroupLayoutQK = Layout<Shape<_16, _1, _1>>;
  static constexpr int PipelineStages = 2;
};
#endif

// The block-sparse prefill keeps the epilogue and scheduler of the dense
// sources; only the mainloop and kernel are forked.
template <class ProblemShapeType,
          class Tile,
          bool Causal,
          class Element,
          class StrideQ, class StrideK, class StrideV, class StrideO,
          class StrideScaleQ, class StrideScaleK, class StrideScaleV>
struct BlockSparseConfig {
  using TileShapeQK = typename Tile::ShapeQK;
  using TileShapePV = typename Tile::ShapePV;
  using TileShapeOutput = typename Tile::ShapeOut;
  using SubgroupLayoutQK = typename Tile::SubgroupLayoutQK;
  static constexpr int PipelineStages = Tile::PipelineStages;

  static constexpr int SGTileQ =
      get<0>(shape_div(TileShapeQK{}, shape(SubgroupLayoutQK{})))();
  using DefaultDpasOp = XE_DPAS_TT<cute::gcd(SGTileQ, 8), float, Element>;
  using MMAOperation = DefaultDpasOp;
  using MMAOperationPV = XE_DPAS_TT<cute::gcd(SGTileQ, 8), float, Element>;
  using SubgroupLayoutPV =
      decltype(SPARGE_MHA_NAMESPACE::collective::get_sg_layout_pv(SubgroupLayoutQK{}));

  using TiledMMAQK =
      typename TiledMMAHelper<MMA_Atom<MMAOperation>, Layout<TileShapeQK>, SubgroupLayoutQK>::TiledMMA;
  using TiledMMAPV =
      typename TiledMMAHelper<MMA_Atom<MMAOperationPV>, Layout<TileShapePV>, SubgroupLayoutPV>::TiledMMA;
  static constexpr int VTiles = get<1>(TileShapeOutput{}) / get<1>(TileShapePV{});

  template <class T, class Stride>
  static auto make_dummy_tensor(T val, Stride stride) {
    return make_tensor(make_gmem_ptr(recast_ptr<T>(&val)),
                       make_layout(repeat<rank_v<Stride>>(1), stride));
  }

  using TensorQ = decltype(make_dummy_tensor(Element{}, StrideQ{}));
  using TensorK = decltype(make_dummy_tensor(Element{}, StrideK{}));
  using TensorV = decltype(make_dummy_tensor(Element{}, StrideV{}));
  using TensorO = decltype(make_dummy_tensor(Element{}, StrideO{}));
  // Kernels are instantiated with float scales; the block-sparse path does not
  // consume block scales, so the scale tensors are float-typed placeholders.
  using TensorScaleQ = decltype(make_dummy_tensor(float{}, StrideScaleQ{}));
  using TensorScaleK = decltype(make_dummy_tensor(float{}, StrideScaleK{}));
  using TensorScaleV = decltype(make_dummy_tensor(float{}, StrideScaleV{}));

  using MainloopDispatchPolicy = SPARGE_MHA_NAMESPACE::XeDefault<PipelineStages>;
  using CollectiveMainloop = SPARGE_MHA_NAMESPACE::collective::FMHAFwdMainloop<
      MainloopDispatchPolicy,
      Causal,         /* CausalMask */
      false,          /* BlockScale */
      false,          /* F8kvF16mma */
      false,          /* PerTensorScale */
      false,          /* PagedKV */
      TiledMMAQK, TiledMMAPV, VTiles,
      TensorQ, TensorK, TensorV,
      TensorScaleQ, TensorScaleK, TensorScaleV,
      void, void, void,   /* default TiledCopy Q/K/V */
      true                /* SparseKV */>;

  using CollectiveEpilogue = MHA_NAMESPACE::collective::FMHAFwdEpilogue<
      CollectiveMainloop,
      TileShapeOutput,
      TensorO,
      void,
      void,
      XeStoreCachePolicy::kWT_WB_WB>;

  using Scheduler = MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<
      /*OneBatch=*/false, /*NoGQA=*/false, Causal, /*GqaFusion=*/false,
      /*DisablePrefetchV=*/false, /*DisableKVPrefetch=*/false>;

  using FMHAKernel = SPARGE_MHA_NAMESPACE::kernel::XeFMHAFwdKernel<
      ProblemShapeType, CollectiveMainloop, CollectiveEpilogue, Scheduler,
      /*SoftmaxLSE=*/true>;

  using BlockSparseMainloop = CollectiveMainloop;
  using BlockSparseKernel = FMHAKernel;
};

// BLK_Q / BLK_K of the configuration, for the caller's metadata geometry.
// Both are independent of the Q element type (only the QK head-dim tile follows
// bf16 vs fp16), so the Python-side query needs no dtype.
template <int HeadDim, bool Causal>
std::vector<int64_t> block_shape() {
  using Tile = BlockSparseTile<HeadDim, Causal, /*IsBf16=*/true>;
  return {int64_t(size<0>(typename Tile::ShapeQK{})),
          int64_t(size<1>(typename Tile::ShapeQK{}))};
}

}  // namespace deepklox::sparge::mha
