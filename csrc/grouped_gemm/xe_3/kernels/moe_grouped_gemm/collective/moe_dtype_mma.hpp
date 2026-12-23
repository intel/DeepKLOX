/***************************************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 *ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 *LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 *CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 *SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 *INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 *CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 *ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 *POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/
// The per-dtype MMA of the MoE greedy mainloop: each kind below is one dtype's K-loop MMA,
// plus the scale handling that MMA needs. The launch and expert scale objects
// (MoeLaunchScales, MoeExpertScales) feed it, as one idea at three lifetimes, in that order
// below:
//   per launch  MoeLaunchScales: the scale pointers and scale grid sizes, built once by the
//               kernel (one per dtype's mainloop).
//   per expert  MoeLaunchScales::operands(expert, scale_a_offset, rows) builds a
//               MoeExpertScales (or, unscaled, a MoeNoExpertScales; fp32 tensor scales, a
//               MoeTensorFp32Scale) at the expert change: the expert's scale tensors, A
//               MN-major [M, scale_k] and B MN-major [scale_n, scale_k].
//   per tile    make_moe_dtype_mma picks a dtype MMA kind and builds it from the expert's
//               MoeExpertScales. Every kind has the same K-loop interface, called by
//               moe_mainloop: load(k), prologue_prefetch(k), prefetch(k, n) and mma(...).
//               The kinds:
//                 Bf16Mma             bf16: plain DPAS
//                 Int4Int8Mma         INT4 x INT8: plain DPAS, scales applied once in the store
//                                     (rescale(...), not part of the K-loop interface)
//                 BlockFp8Mma         fp8 block: plain DPAS into a scratch accumulator, folded
//                                     per K group
//                 TensorScaledMma     Tensor: BDPAS with the scales as zip operands, loaded once
//                 TensorFp32Mma       fp32 tensor: plain DPAS, one scalar per expert multiplied
//                                     into D before the store
//                 MxMma               MX block: BDPAS with the scales as zip operands, reloaded
//                                     per K group
#pragma once

#include <type_traits>
#include <utility>

#include <sycl/sycl.hpp>

#include <cute/tensor.hpp>
#include <cute/tensor_zip.hpp>

#include "cutlass/gemm/collective/xe_mma_blockscaled_scale_traits.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/collective/moe_b_operand.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/moe_scale_layout.hpp"

namespace deepklox::moe::kernel {

using namespace cute;

template <int PrefetchDistance>
struct MoePlainMainloop;   // moe_mainloop.hpp
// True for the unscaled (bf16) mainloop, whatever its prefetch distance.
template <class Mainloop>
inline constexpr bool kMoePlainMainloop = false;
template <int PrefetchDistance>
inline constexpr bool kMoePlainMainloop<MoePlainMainloop<PrefetchDistance>> = true;

// Forward declaration: the primary MoeLaunchScales::operands() below builds this (defined in
// the per-expert section, below); the construction is dependent on MoeLaunchScales's own
// template parameters, so it is not checked until MoeExpertScales is complete.
template <class SATensor, class SBTensor>
struct MoeExpertScales;

// The no-scale per-expert object (bf16): defined here, not forward-declared, because the
// MoePlainMainloop specialization of MoeLaunchScales::operands() below returns it by value in a
// non-dependent statement, which needs it complete at that point.
struct MoeNoExpertScales {
  using element_type = void;
};

// fp32 tensor scales of one expert: a_scale * b_scale[expert], one scalar for all of its D.
struct MoeTensorFp32Scale {
  using element_type = float;
  float scale;
};

// K of one DPAS.
template <class TiledMma>
inline constexpr int kMoeMmaK = get<2>(typename TiledMma::Shape_MNK{});

// The device-side scale kind, derived once from the Mainloop's parameters, ElementA and the
// scale element ElementS. This mirrors the host's deepklox::moe::ScaleKind (moe_setup_inputs.hpp), but is
// not the same enum: host BlockFp8 covers both device Integer and device BlockFp8 (split by
// ElementA), host Tensor both device Tensor (E8M0) and TensorFp32 (split by ElementS), and
// device headers must not pull the host enum (and the host code that comes with it) in. Single
// source of truth: every kind decision reads this one value, nothing re-derives it.
enum class MoeDtypeMmaKind { kNone, kInteger, kBlockFp8, kTensor, kTensorFp32, kMx };

template <class Mainloop, class ElementA, class ElementS>
inline constexpr MoeDtypeMmaKind kMoeDtypeMmaKind =
    kMoePlainMainloop<Mainloop> ? MoeDtypeMmaKind::kNone
    : std::is_integral_v<ElementA>             ? MoeDtypeMmaKind::kInteger
    : Mainloop::kBlockFp8                      ? MoeDtypeMmaKind::kBlockFp8
    : Mainloop::kGroupK == 0                   ? (std::is_same_v<ElementS, float> ? MoeDtypeMmaKind::kTensorFp32
                                                                                 : MoeDtypeMmaKind::kTensor)
                                                : MoeDtypeMmaKind::kMx;

// ---------------------------------------------------------------------------
// Per launch: MoeLaunchScales, built once by the kernel from the host's scale pointers.

// INT4 x INT8 scale precision: fp32 (the scale tensors as typed) or fp16 at the same
// element positions, a runtime branch taken once per tile in the store. a / b are the
// scale surfaces' roots: an element's offset from its root is its fp16 index.
struct MoeScaleSource {
  bool fp16 = false;
  const void *a = nullptr;
  const void *b = nullptr;
};

// One launch's scale tensors, as scale_surface_geom lays them out (moe_scale_layout.hpp):
//   scale_k: BLOCK -> ceil(K / GroupK); TENSOR -> BLK_K / kMoeMmaK (the DPAS K).
//   scale_n / padded_scale_n: BLOCK -> ceil(N / GroupN), padded; TENSOR -> SG_N, padded.
// ScaleMma is the TiledMMA whose tile sizes the surfaces (the kernel picks it).
template <class Mainloop, class ScaleMma, class ElementA, class ElementS,
          MoeDtypeMmaKind Kind = kMoeDtypeMmaKind<Mainloop, ElementA, ElementS>>
struct MoeLaunchScales {
  static constexpr int32_t kGroupK = Mainloop::kGroupK;
  static constexpr int32_t kScaleAlign = deepklox::moe::kScaleAlign;
  static constexpr int32_t kBlkK = MoeTileShape<ScaleMma>::BLK_K;
  static constexpr int32_t kSgN = MoeTileShape<ScaleMma>::SG_N;
  static constexpr int32_t kScaleTensorK = deepklox::moe::kTensorScaleK;
  static constexpr int32_t kTensorPaddedN = (kSgN + kScaleAlign - 1) & ~(kScaleAlign - 1);
  // A BLOCK tile may carry a larger BLK_K than kScaleTensorK * kMoeMmaK (mxfp4 BigK tiny K=256).
  static_assert(kGroupK > 0 || kScaleTensorK == cute::ceil_div(kBlkK, kMoeMmaK<ScaleMma>),
                "kTensorScaleK (shared) must equal this tile's BLK_K/kMoeMmaK height");
  // The host packs tensor ScalesB at a kScaleAlign-wide N stripe per expert; the kernel strides
  // it by kTensorPaddedN. They agree only while kSgN <= kScaleAlign, else the scales silently
  // mis-stride (why the narrow tensor-scaled family keeps the wider SG).
  static_assert(kGroupK > 0 || kSgN <= kScaleAlign,
                "TENSOR scale path requires per-SG N (BLK_N/SG_N) <= kScaleAlign; "
                "pick an SG layout that keeps it small (see moe_scale_layout.hpp).");

  const ElementS *scales_a;
  const ElementS *scales_b;
  int32_t scale_k, scale_n, padded_scale_n;
  int32_t group_n, group_k;
  MoeScaleSource source;
  deepklox::moe::ScaleABlock a_block;   // one expert's scale-A block (the scheduler's offsets)

  CUTE_DEVICE MoeLaunchScales(const ElementS *ScalesA, const ElementS *ScalesB, int32_t N,
                              int32_t K, int32_t GroupN, int32_t GroupK, bool fp16_scales)
      : scales_a(ScalesA),
        scales_b(ScalesB),
        scale_k((kGroupK > 0) ? cute::ceil_div(K, GroupK) : kScaleTensorK),
        scale_n((kGroupK > 0)
                    ? cute::ceil_div(N, (GroupN > 0 ? GroupN : 1))
                    : kSgN),
        padded_scale_n((kGroupK > 0) ? ((scale_n + kScaleAlign - 1) & ~(kScaleAlign - 1))
                                     : kTensorPaddedN),
        group_n(GroupN),
        group_k(GroupK),
        source{fp16_scales, ScalesA, ScalesB},
        a_block{scale_k, fp16_scales ? static_cast<int>(sizeof(cutlass::half_t))
                                     : static_cast<int>(sizeof(ElementS))} {}

  // fp8 block (e4m3 A) reads the logical row-major scales: A [total_m, scale_k], B
  // [E, scale_n, scale_k]. Every other scaled kind reads the padded surfaces.
  static constexpr bool kLogical = Mainloop::kBlockFp8 && !std::is_integral_v<ElementA>;

  // scale_a_offset: the expert's first scale-A element (a_block), its rows padded to
  // kScaleAlignA; row_offset: its first A row (the logical fp8 block layout).
  CUTE_DEVICE auto operands(int32_t expert, int32_t scale_a_offset, int32_t rows,
                            int64_t row_offset) const {
    if constexpr (kLogical) {
      auto sA = make_tensor(
          make_gmem_ptr(const_cast<ElementS *>(scales_a + row_offset * scale_k)),
          make_layout(make_shape(rows, int(scale_k), 1),
                      make_stride(int64_t(scale_k), _1{}, static_cast<int64_t>(rows) * scale_k)));
      auto sB = make_tensor(
          make_gmem_ptr(const_cast<ElementS *>(scales_b + static_cast<int64_t>(expert) * scale_n * scale_k)),
          make_layout(make_shape(int(scale_n), int(scale_k), 1),
                      make_stride(int64_t(scale_k), _1{}, static_cast<int64_t>(scale_n) * scale_k)));
      return MoeExpertScales<decltype(sA), decltype(sB)>{sA, sB, group_n, group_k, source};
    } else {
      const int32_t padded_rows = deepklox::moe::ScaleABlock::rows(rows);
      auto sA = make_tensor(
          make_gmem_ptr(const_cast<ElementS *>(scales_a + scale_a_offset)),
          make_layout(make_shape(padded_rows, int(scale_k), 1),
                      make_stride(_1{}, padded_rows, static_cast<int64_t>(padded_rows) * scale_k)));
      auto sB = make_tensor(
          make_gmem_ptr(const_cast<ElementS *>(scales_b + static_cast<int64_t>(expert) * padded_scale_n * scale_k)),
          make_layout(make_shape(int(scale_n), int(scale_k), 1),
                      make_stride(_1{}, padded_scale_n, static_cast<int64_t>(padded_scale_n) * scale_k)));
      return MoeExpertScales<decltype(sA), decltype(sB)>{sA, sB, group_n, group_k, source};
    }
  }
};

// bf16 has no scales.
template <int PrefetchDistance, class ScaleMma, class ElementA, class ElementS>
struct MoeLaunchScales<MoePlainMainloop<PrefetchDistance>, ScaleMma, ElementA, ElementS,
                       MoeDtypeMmaKind::kNone> {
  deepklox::moe::ScaleABlock a_block{};
  CUTE_DEVICE MoeLaunchScales(const ElementS *, const ElementS *, int32_t, int32_t, int32_t,
                              int32_t, bool) {}
  CUTE_DEVICE MoeNoExpertScales operands(int32_t, int32_t, int32_t, int64_t) const { return {}; }
};

// fp32 tensor scales, read raw (no packed surface): ScalesA is one fp32 value for all of A,
// ScalesB one fp32 value per expert.
template <class Mainloop, class ScaleMma, class ElementA>
struct MoeLaunchScales<Mainloop, ScaleMma, ElementA, float, MoeDtypeMmaKind::kTensorFp32> {
  deepklox::moe::ScaleABlock a_block{};   // no scale-A surface
  const float *scales_b;
  float scale_a;

  CUTE_DEVICE MoeLaunchScales(const float *ScalesA, const float *ScalesB, int32_t, int32_t, int32_t,
                              int32_t, bool)
      : scales_b(ScalesB), scale_a(*ScalesA) {}

  CUTE_DEVICE MoeTensorFp32Scale operands(int32_t expert, int32_t, int32_t, int64_t) const {
    return {scale_a * scales_b[expert]};
  }
};

// ---------------------------------------------------------------------------
// Per expert: MoeExpertScales, built by MoeLaunchScales::operands() at the expert change.
// (MoeNoExpertScales, the unscaled case, is defined above where it is first needed.)

// The scale tensors of one expert: A MN-major [M, scale_k], B MN-major [scale_n, scale_k].
template <class SATensor, class SBTensor>
struct MoeExpertScales {
  using element_type = typename SATensor::element_type;
  SATensor sA;
  SBTensor sB;
  int group_n;
  int group_k;
  MoeScaleSource source;
};

// ---------------------------------------------------------------------------
// Per-tile helpers: shared by two or more of the tile scale kinds below.

// One scale per accumulator row, for the subgroup's SG_M rows. The DPAS C fragment is
// row-per-value and every lane holds the same rows, so the 16 lanes load the rows
// cooperatively (row v * 16 + lane in values[v]) and select_from_group broadcasts each:
// ceil(SG_M / 16) live registers instead of SG_M.
// Raw scalar reads have no 2D-copy predication, so rows are clamped: a row past the
// expert's end reads a neighbouring row's finite scale, and its A data loads as zero.
template <class Accumulator>   // (V, MMA_M, MMA_N), V along M
struct MoeRowScales {
  static constexpr int kSubgroupSize = intel::_SGSize::value;
  static constexpr int kAccumulatorM0 = decltype(size<0>(std::declval<Accumulator const &>().shape()))::value;
  static constexpr int kAccumulatorM1 = decltype(size<1>(std::declval<Accumulator const &>().shape()))::value;
  static constexpr int kAccumulatorN = decltype(size<2>(std::declval<Accumulator const &>().shape()))::value;
  static constexpr int kRows = kAccumulatorM0 * kAccumulatorM1;
  static constexpr int kVectors = ceil_div(kRows, kSubgroupSize);

  float values[kVectors];
  int rows;        // rows of this subgroup inside the expert (at least 1)
  int first_row;   // the subgroup's first row, clamped into the expert
  int subgroup_lane;

  CUTE_DEVICE MoeRowScales(int m_rows, int m_coord)
      : rows(cute::min(kRows, cute::max(1, m_rows - m_coord))),
        first_row(cute::max(0, cute::min(m_coord, m_rows - 1))),
        subgroup_lane(int(sycl::ext::oneapi::this_work_item::get_sub_group().get_local_linear_id())) {}

  // values[v] = load_row(row index) for this lane's rows.
  template <class LoadRow>
  CUTE_DEVICE void load(LoadRow &&load_row) {
    CUTE_UNROLL
    for (int v = 0; v < kVectors; ++v) {
      const int row = v * kSubgroupSize + subgroup_lane;
      values[v] = load_row(first_row + (row < rows ? row : rows - 1));
    }
  }

  // apply(i0, i1, row_scale) for every accumulator row (i0, i1).
  template <class Apply>
  CUTE_DEVICE void for_each_row(Apply &&apply) const {
    auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
    CUTE_UNROLL
    for (int v = 0; v < kVectors; ++v) {
      CUTE_UNROLL
      for (int lane = 0; lane < kSubgroupSize; ++lane) {
        const int row = v * kSubgroupSize + lane;
        if (row >= kRows) {
          continue;
        }
        apply(row % kAccumulatorM0, row / kAccumulatorM0, sycl::select_from_group(sg, values[v], lane));
      }
    }
  }
};

// Scales the DPAS applies itself: BDPAS with the A and B scale fragments zipped with the
// operands (4-element zip). The scale fragments cover one K group of group_k.
template <int GroupK, class TiledMma, class TCrA, class TCrB, class SATensor, class SBTensor>
struct MoeZipScales {
  using Tile = MoeTileShape<TiledMma>;
  using ElementScaleA = typename SATensor::element_type;
  using ElementScaleB = typename SBTensor::element_type;
  static constexpr int MMA_K = kMoeMmaK<TiledMma>;
  using GemmIterM = Int<decltype(size<1>(std::declval<TCrA const &>().shape()))::value>;
  using GemmIterN = Int<decltype(size<1>(std::declval<TCrB const &>().shape()))::value>;
  using GemmIterK = Int<decltype(size<2>(std::declval<TCrB const &>().shape()))::value>;
  // (tiled copy, copy iterator, fragment)
  using CopyA = decltype(cutlass::gemm::collective::make_scaled_copy<void, ElementScaleA, Tile::SG_M, Tile::SG_K, GroupK>(
      std::declval<SATensor const &>(), 0, 0, 0));
  using CopyB = decltype(cutlass::gemm::collective::make_scaled_copy<void, ElementScaleB, Tile::SG_N, Tile::SG_K, GroupK>(
      std::declval<SBTensor const &>(), 0, 0, 0));
  using TiledCopyA = remove_cvref_t<decltype(get<0>(std::declval<CopyA &>()))>;
  using TiledCopyB = remove_cvref_t<decltype(get<0>(std::declval<CopyB &>()))>;
  // (M, N, A K, B K) zip offsets
  using Offsets = decltype(cutlass::gemm::collective::make_scaled_offsets<
                           GemmIterM::value, GemmIterN::value, GemmIterK::value, MMA_K, GroupK,
                           typename TiledCopyA::BlockShape, typename TiledCopyB::BlockShape>());
  using VectorA = intel::vector_t<ElementScaleA, decltype(size(get<2>(std::declval<CopyA &>())))::value>;
  using VectorB = intel::vector_t<ElementScaleB, decltype(size(get<2>(std::declval<CopyB &>())))::value>;

  CopyA copy_a;
  CopyB copy_b;
  Offsets offsets;

  CUTE_DEVICE MoeZipScales(MoeExpertScales<SATensor, SBTensor> const &operands, int m_coord, int n_coord,
                           int k_tile_count)
      : copy_a(cutlass::gemm::collective::make_scaled_copy<void, ElementScaleA, Tile::SG_M, Tile::SG_K, GroupK>(
            operands.sA, m_coord, 0, k_tile_count)),
        copy_b(cutlass::gemm::collective::make_scaled_copy<void, ElementScaleB, Tile::SG_N, Tile::SG_K, GroupK>(
            operands.sB, n_coord, 0, k_tile_count)),
        offsets(cutlass::gemm::collective::make_scaled_offsets<
                GemmIterM::value, GemmIterN::value, GemmIterK::value, MMA_K, GroupK,
                typename TiledCopyA::BlockShape, typename TiledCopyB::BlockShape>()) {}

  // The scale fragments of scale K group `k_group`.
  CUTE_DEVICE void copy_scales(int k_group) {
    copy(get<0>(copy_a), get<1>(copy_a)(_, _, _, k_group), get<2>(copy_a));
    copy(get<0>(copy_b), get<1>(copy_b)(_, _, _, k_group), get<2>(copy_b));
  }

  template <class AOperand>
  CUTE_DEVICE auto zip_a(AOperand const &a) {
    Tensor scale_a = make_tensor(recast<VectorA>(get<2>(copy_a)).data(),
                                 make_layout(Shape<_1, GemmIterM, _1>{}, Stride<_1, _0, _0>{}));
    return make_zip_tensor(a, scale_a, get<0>(offsets), get<2>(offsets));
  }

  template <class BOperand>
  CUTE_DEVICE auto zip_b(BOperand const &b) {
    Tensor scale_b = make_tensor(recast<VectorB>(get<2>(copy_b)).data(),
                                 make_layout(Shape<_1, GemmIterN, _1>{}, Stride<_1, _0, _0>{}));
    return make_zip_tensor(b, scale_b, get<1>(offsets), get<3>(offsets));
  }

  template <class TiledMmaArg, class AOperand, class BOperand, class Accumulator, bool NoAcc>
  CUTE_DEVICE void mma(TiledMmaArg const &mma, AOperand const &a, BOperand const &b, Accumulator &acc,
                       int, int, cute::bool_constant<NoAcc>) {
    if constexpr (NoAcc) {
      cute::gemm(mma.without_acc(), zip_a(a), zip_b(b), acc);
    } else {
      cute::gemm(mma, zip_a(a), zip_b(b), acc);
    }
  }
};

// ---------------------------------------------------------------------------
// Per tile: the six tile scale kinds, named in make_moe_dtype_mma's MoeDtypeMmaKind switch.

// bf16: no scales.
struct Bf16Mma {
  CUTE_DEVICE void load(int) {}
  CUTE_DEVICE void prologue_prefetch(int) {}
  CUTE_DEVICE void prefetch(int, int) {}

  template <class TiledMma, class AOperand, class BOperand, class Accumulator, bool NoAcc>
  CUTE_DEVICE void mma(TiledMma const &mma, AOperand const &a, BOperand const &b, Accumulator &acc,
                       int, int, cute::bool_constant<NoAcc>) {
    static_assert(!NoAcc, "the no-acc first K-tile is MX block-scale only");
    cute::gemm(mma, a, b, acc);
  }
};

// fp32 tensor scales: the K loop is the unscaled fp8 product (plain DPAS) and the store
// multiplies D by `scale`, the expert's one scalar (moe_mainloop).
struct TensorFp32Mma : Bf16Mma {
  float scale;

  CUTE_DEVICE explicit TensorFp32Mma(MoeTensorFp32Scale const &operands) : scale(operands.scale) {}
};

// INT4 x INT8, fp32 scales per token and per output channel. Both are constant along K,
// so the K loop is the exact unscaled integer product (int32 accumulator) and the store
// applies D = (acc * A scale) * (B scale * B accumulator scale) once. The B accumulator
// scale (1/16) is a power of two, so folding it into the B scale rounds nothing.
template <class TiledMma, class SATensor, class SBTensor>
struct Int4Int8Mma : Bf16Mma {
  MoeExpertScales<SATensor, SBTensor> const &operands;
  int m_rows;
  int m_coord;

  CUTE_DEVICE Int4Int8Mma(MoeExpertScales<SATensor, SBTensor> const &operands, int m_rows, int m_coord)
      : operands(operands), m_rows(m_rows), m_coord(m_coord) {}

  // The fp32 D tile: A scales per row (MoeRowScales), B scales one per lane per N block,
  // from the accumulator's own column coordinates.
  template <class Accumulator, class ThrMma, class GDTensor>
  CUTE_DEVICE auto rescale(Accumulator const &acc, ThrMma const &thr_mma, GDTensor &gD,
                           float b_accumulator_scale) const {
    using Rows = MoeRowScales<Accumulator>;
    static_assert(Rows::kRows == MoeTileShape<TiledMma>::SG_M, "INT4 x INT8: the C fragment's M extent is SG_M");
    auto tCcD = thr_mma.partition_C(gD);
    const int scale_n = size<0>(operands.sB);
    Rows scale_a(m_rows, m_coord);
    float scale_b[Rows::kAccumulatorN];
    // The fp16 branch is taken once, outside the loops, so the fp32 loops stay plain loads.
    auto load_scales = [&](auto load_scale) {
      scale_a.load([&](int row) { return load_scale(operands.sA, operands.source.a, row); });
      CUTE_UNROLL
      for (int i2 = 0; i2 < Rows::kAccumulatorN; ++i2)
        scale_b[i2] = load_scale(operands.sB, operands.source.b,
                                 cute::min(int(get<1>(tCcD(0, 0, i2))), scale_n - 1)) *
                      b_accumulator_scale;
    };
    if (!operands.source.fp16) {
      load_scales([&](auto const &surface, const void *, int index) {
        return float(surface(index, 0, 0));
      });
    } else {
      load_scales([&](auto const &surface, const void *root, int index) {
        const auto *element = raw_pointer_cast(surface.data() + surface.layout()(index, 0, 0));
        return float(static_cast<const cutlass::half_t *>(root)
                         [element - static_cast<decltype(element)>(root)]);
      });
    }
    auto tCrF = make_subgroup_tensor(make_tensor<float>(acc.layout()), acc.tv_layout());
    scale_a.for_each_row([&](int i0, int i1, float row_scale) {
      CUTE_UNROLL
      for (int i2 = 0; i2 < Rows::kAccumulatorN; ++i2)
        tCrF(i0, i1, i2) = (float(acc(i0, i1, i2)) * row_scale) * scale_b[i2];
    });
    return tCrF;
  }
};

// fp8 block scales: BF16 on a coarse group_n x group_k grid, which the BDPAS scale operand
// (E8M0, 32-element blocks) cannot carry. The K loop accumulates the unscaled product with
// plain DPAS into `scratch` and folds it into the accumulator once per K group: one
// multiply-add per element every group_k / SG_K K-tiles. The scale is a scalar per row:
// group_n % SG_N == 0 puts the subgroup's N extent in one N group (one B scalar), and the
// A scale is per row (MoeRowScales, pre-multiplied by the B scalar).
template <int GroupN, int GroupK, class TiledMma, class Scratch, class SATensor, class SBTensor>
struct BlockFp8Mma {
  using Tile = MoeTileShape<TiledMma>;
  using Rows = MoeRowScales<Scratch>;
  static_assert(GroupK > 0 && GroupN > 0,
                "BlockFp8 needs both group extents; group_k/group_n == 0 is the tensor-scale encoding.");
  static_assert(GroupK % Tile::SG_K == 0,
                "BlockFp8: group_k must be a whole multiple of SG_K (== BLK_K, 64 on every BlockFp8 "
                "bucket), or a K-tile would straddle two scale groups. group_k is also the fold "
                "period, so a larger multiple folds less often; group_k < SG_K is not expressible.");
  static_assert(GroupN % Tile::SG_N == 0,
                "BlockFp8: group_n must cover a whole subgroup N extent (one B scalar per subgroup). "
                "The SG_N extents across buckets are 64 (normal), 32 (mid) and 16 (tiny), so group_n "
                "must be a multiple of 64; this is what rules out a BLK_N=384 mid sibling (SG_N=48).");
  static_assert(Rows::kRows == Tile::SG_M,
                "BlockFp8: the C fragment's M extent must be the subgroup tile's M extent.");
  static constexpr int kTilesPerGroup = GroupK / Tile::SG_K;
  static constexpr bool kClearAtFold = Tile::SG_M <= 8;

  MoeExpertScales<SATensor, SBTensor> const &operands;
  Rows scale;           // A row scale x this subgroup's B scale
  Scratch scratch;      // this K group's unscaled partial product
  int k_groups;         // ceil(K / group_k)
  int b_scale_n;        // this subgroup's N group, clamped
  int group = 0;        // current K group
  int group_tiles = 0;  // K-tiles of the current group done

  CUTE_DEVICE BlockFp8Mma(MoeExpertScales<SATensor, SBTensor> const &operands, Scratch const &scratch,
                                int m_rows, int m_coord, int n_coord)
      : operands(operands), scale(m_rows, m_coord), scratch(scratch),
        k_groups(size<1>(operands.sA)),
        b_scale_n(cute::max(0, cute::min(n_coord / GroupN, int(size<0>(operands.sB)) - 1))) {
    if constexpr (kClearAtFold) {
      clear(this->scratch);
    }
    load_group(0);
  }

  CUTE_DEVICE void load(int) {}
  CUTE_DEVICE void prologue_prefetch(int) {}
  CUTE_DEVICE void prefetch(int, int) {}

  template <class TiledMmaArg, class AOperand, class BOperand, class Accumulator, bool NoAcc>
  CUTE_DEVICE void mma(TiledMmaArg const &mma, AOperand const &a, BOperand const &b, Accumulator &acc,
                       int k_tile, int k_tile_count, cute::bool_constant<NoAcc>) {
    static_assert(!NoAcc, "the no-acc first K-tile is MX block-scale only");
    // A group's first DPAS is NoAcc: its accumulator source is %null, so it overwrites
    // `scratch` instead of reading it, a free clear (one register pass over the whole
    // fragment saved per K group). On 8-row tiles the NoAcc DPAS makes IGC copy B through
    // a byte shuffle, so those clear `scratch` at the fold instead.
    if (kClearAtFold || group_tiles != 0) {
      cute::gemm(mma, a, b, scratch);
    } else {
      cute::gemm(mma.without_acc(), a, b, scratch);
    }
    // Fold at a K-group boundary, and at the tail so a partial last group still lands.
    if (++group_tiles == kTilesPerGroup || k_tile + 1 == k_tile_count) {
      fold(acc);
      group_tiles = 0;
      // The next group's scale loads now, so their latency hides behind its DPAS work.
      if (++group < k_groups) {
        load_group(group);
      }
    }
  }

private:
  // Plain pointer offsets into the expert's (row, K group) / (N group, K group) scale views.
  CUTE_DEVICE void load_group(int k_group) {
    const auto *sa = raw_pointer_cast(operands.sA.data()) + int64_t(k_group) * stride<1>(operands.sA);
    const auto *sb = raw_pointer_cast(operands.sB.data()) + int64_t(k_group) * stride<1>(operands.sB);
    const float scale_b = float(sb[b_scale_n * stride<0>(operands.sB)]);
    scale.load([&](int row) { return float(sa[row * stride<0>(operands.sA)]) * scale_b; });
  }

  template <class Accumulator>
  CUTE_DEVICE void fold(Accumulator &acc) {
    scale.for_each_row([&](int i0, int i1, float row_scale) {
      CUTE_UNROLL
      for (int i2 = 0; i2 < Rows::kAccumulatorN; ++i2)
        acc(i0, i1, i2) += scratch(i0, i1, i2) * row_scale;
    });
    if constexpr (kClearAtFold) {
      clear(scratch);
    }
  }
};

// Tensor scales: one per token and one per expert, constant along K. The whole slab is
// loaded once, before the K loop; there is nothing ahead to prefetch.
template <class TiledMma, class TCrA, class TCrB, class SATensor, class SBTensor>
struct TensorScaledMma
    : MoeZipScales<kMoeMmaK<TiledMma>, TiledMma, TCrA, TCrB, SATensor, SBTensor> {
  using Base = MoeZipScales<kMoeMmaK<TiledMma>, TiledMma, TCrA, TCrB, SATensor, SBTensor>;

  CUTE_DEVICE TensorScaledMma(MoeExpertScales<SATensor, SBTensor> const &operands, int m_coord)
      : Base(operands, m_coord, 0, 1) {
    this->copy_scales(0);
  }

  CUTE_DEVICE void load(int) {}
  CUTE_DEVICE void prologue_prefetch(int) {}
  CUTE_DEVICE void prefetch(int, int) {}
};

// The A element types of the MX (MXFP4 / MXFP8) in-place and scales-ahead D store paths.
template <class T> inline constexpr bool kMoeMxStoreElement = false;
template <> inline constexpr bool kMoeMxStoreElement<cutlass::float_e2m1_t> = true;
template <> inline constexpr bool kMoeMxStoreElement<cutlass::float_e4m3_t> = true;

// MX block scales: one per group_k of K, reloaded every group_k / BLK_K K-tiles and
// prefetched PrefetchDistance K-tiles ahead with A and B, or with ScalesAhead only one
// K-tile ahead of their load (kScalePrefetchLag K-tiles behind A and B).
template <int GroupK, int PrefetchDistance, bool ScalesAhead, class TiledMma, class TCrA, class TCrB,
          class SATensor, class SBTensor>
struct MxMma : MoeZipScales<GroupK, TiledMma, TCrA, TCrB, SATensor, SBTensor> {
  using Base = MoeZipScales<GroupK, TiledMma, TCrA, TCrB, SATensor, SBTensor>;
  using Tile = typename Base::Tile;
  static constexpr int kReloadFactor = cute::max(GroupK / Tile::BLK_K, 1);
  static constexpr int kScalePrefetchDistance =
      ScalesAhead ? cute::min(1, PrefetchDistance) : PrefetchDistance;
  static constexpr int kScalePrefetchLag = PrefetchDistance - kScalePrefetchDistance;
  // (tiled prefetch, prefetch iterator)
  using PrefetchA = decltype(cutlass::gemm::collective::make_scaled_prefetch<typename Base::TiledCopyA, Tile::SG_M,
                                                                             Tile::SG_K, GroupK>(
      std::declval<typename Base::TiledCopyA const &>(), 0, 0, 0));
  using PrefetchB = decltype(cutlass::gemm::collective::make_scaled_prefetch<typename Base::TiledCopyB, Tile::SG_N,
                                                                             Tile::SG_K, GroupK>(
      std::declval<typename Base::TiledCopyB const &>(), 0, 0, 0));

  PrefetchA prefetch_a;
  PrefetchB prefetch_b;

  CUTE_DEVICE MxMma(MoeExpertScales<SATensor, SBTensor> const &operands, int m_coord, int n_coord,
                          int k_tile_count)
      : Base(operands, m_coord, n_coord, k_tile_count),
        prefetch_a(cutlass::gemm::collective::make_scaled_prefetch<typename Base::TiledCopyA, Tile::SG_M, Tile::SG_K,
                                                                   GroupK>(get<0>(this->copy_a), m_coord, 0,
                                                                           k_tile_count)),
        prefetch_b(cutlass::gemm::collective::make_scaled_prefetch<typename Base::TiledCopyB, Tile::SG_N, Tile::SG_K,
                                                                   GroupK>(get<0>(this->copy_b), n_coord, 0,
                                                                           k_tile_count)) {}

  CUTE_DEVICE void load(int k_tile) { this->copy_scales(k_tile / kReloadFactor); }

  CUTE_DEVICE void prologue_prefetch(int prefetch_k) {
    if (kScalePrefetchDistance > 0 && prefetch_k - kScalePrefetchLag >= 0) {
      prefetch_scales(prefetch_k - kScalePrefetchLag);
    }
  }

  CUTE_DEVICE void prefetch(int prefetch_k, int k_tile_count) {
    if constexpr (kScalePrefetchDistance > 0) {
      if (prefetch_k - kScalePrefetchLag < k_tile_count) {
        prefetch_scales(prefetch_k - kScalePrefetchLag);
      }
    }
  }

private:
  CUTE_DEVICE void prefetch_scales(int k_tile) {
    cute::prefetch(get<0>(prefetch_a), get<1>(prefetch_a)(_, _, _, k_tile / kReloadFactor));
    cute::prefetch(get<0>(prefetch_b), get<1>(prefetch_b)(_, _, _, k_tile / kReloadFactor));
  }
};

// ---------------------------------------------------------------------------
// make_moe_dtype_mma: picks the tile scale kind and builds it.

// The scale kind of one tile, from the kernel's mainloop configuration and the operand types.
template <class Mainloop, class TilePolicy, class TiledMma, class ElementA, class Operands, class ThrMma,
          class GDTensor, class TCrA, class TCrB>
CUTE_DEVICE auto make_moe_dtype_mma(Operands const &operands, ThrMma const &thr_mma, GDTensor &gD,
                                      TCrA const &, TCrB const &, int m_rows, int m_coord, int n_coord,
                                      int k_tile_count) {
  constexpr MoeDtypeMmaKind kind = kMoeDtypeMmaKind<Mainloop, ElementA, typename Operands::element_type>;
  if constexpr (kind == MoeDtypeMmaKind::kNone) {
    return Bf16Mma{};
  } else if constexpr (kind == MoeDtypeMmaKind::kTensorFp32) {
    return TensorFp32Mma(operands);
  } else {
    using SATensor = decltype(operands.sA);
    using SBTensor = decltype(operands.sB);
    if constexpr (kind == MoeDtypeMmaKind::kInteger) {
      static_assert(Mainloop::kBlockFp8 && Mainloop::kGroupN == 1,
                    "INT4 x INT8: fp32 scales per token and per output channel");
      return Int4Int8Mma<TiledMma, SATensor, SBTensor>(operands, m_rows, m_coord);
    } else if constexpr (kind == MoeDtypeMmaKind::kBlockFp8) {
      using Scratch = decltype(thr_mma.partition_sg_fragment_C(gD));
      return BlockFp8Mma<Mainloop::kGroupN, Mainloop::kGroupK, TiledMma, Scratch, SATensor, SBTensor>(
          operands, thr_mma.partition_sg_fragment_C(gD), m_rows, m_coord, n_coord);
    } else if constexpr (kind == MoeDtypeMmaKind::kTensor) {
      return TensorScaledMma<TiledMma, TCrA, TCrB, SATensor, SBTensor>(operands, m_coord);
    } else {   // MoeDtypeMmaKind::kMx
      // Only the MX (mxfp4 / mxfp8) tiles whose policy asks for it prefetch their scales one
      // K-tile ahead.
      constexpr bool kScalesAhead = TilePolicy::kScalesAhead && kMoeMxStoreElement<ElementA>;
      constexpr int kPrefetchDistance = Mainloop::prefetch_distance(MoeTileShape<TiledMma>::BLK_K);
      return MxMma<Mainloop::kGroupK, kPrefetchDistance, kScalesAhead, TiledMma, TCrA, TCrB, SATensor,
                         SBTensor>(operands, m_coord, n_coord, k_tile_count);
    }
  }
}

} // namespace deepklox::moe::kernel
