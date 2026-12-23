/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * SageAttention V3 pure-MXFP4: operand set, kernel types and the transposed-QK
 * FMHA launch shared by sageattn_v3_pure_fwd.cpp and the fold TUs
 * (sageattn_v3_tqk_fold.cpp, sageattn_v3_tqk_fold_guard.cpp).
 **************************************************************************************************/
#pragma once

// clang-format off
#include <sycl/sycl.hpp>

#include <torch/extension.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>

#include <array>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>
#include <cmath>

// The MX / BDPAS / stride helper types must be visible in this order. The
// device side (mainloop + kernel + quantizer/crop) is pulled in after these.
//
// The two build macros below are defined for the v3_pure TUs that include this
// header and undefined again right after the include block -- one extension,
// so a global -D would leak into every other TU:
//   * PREFILL selects the prepared-K prefetch cache in the shared FA2
//     mainloop header and CUTLASS_TEST_FOR_CRI selects the CRI build path
//     (the mainloop's two workgroup split-barriers at its K-loop
//     entries); both mirror what the v3_hybrid TU establishes.
// The two runtime-relevant splits are template parameters on
// FMHAFwdMainloop, dispatched by the code below:
//   * `AssumeAlignedK` gates the remainder-panel K-remainder score mask: the
//     aligned instantiation compiles the mask out so its K-loop instruction
//     multiset stays unchanged, while the
//     unaligned instantiation adds the coordinate-based pad mask.
//   * `CacheQScale` selects the cached Q-block-scale producer variant for
//     no-LSE calls; return_lse calls keep the classic re-load path (the
//     cached variant wedges the NHD+LSE epilogue schedule on Xe3P).
#define PREFILL 1
#define CUTLASS_TEST_FOR_CRI 1
#include "cutlass/cutlass.h"
#include "cutlass/device_kernel.h"
#include "cutlass/epilogue/collective/default_epilogue.hpp"
#include "cutlass/gemm/collective/xe_mma_blockscaled_scale_traits.hpp"
#include "cutlass/kernel_hardware_info.h"
#include "cutlass/util/packed_stride.hpp"
#include "cute/algorithm/gemm.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cute/tensor.hpp"
#include "cute/util/compat/launch.hpp"
#include "mha/xe_3/utils/mha_varlen.hpp"
#include "mha/xe_3/kernel/mha_fwd_tile_scheduler.hpp"

#include "../../namespace_config.h"
#include "../../sycl_launch.h"
#include "../../utils.h"
#include "../sageattn_mx_qk_quant.hpp"
#include "sageattn_v3_pure_device.hpp"
#include "sageattn_v3_pure_sparse_mainloop.hpp"
#include "sageattn_v3_pure_sparse_kernel.hpp"
#include "sage_v3_tqk_kernel.hpp"
#include "sage_v3_tqk_mainloop.hpp"
#include "sage_v3_tqk_quant.hpp"

#undef PREFILL
#undef CUTLASS_TEST_FOR_CRI
// clang-format on

namespace FLASH_NAMESPACE {
namespace sage_v3_pure {

// A local shorthand only; helper types and kernel-name tags belong to
// DeepKloX, not to DeepSymm's independently built global sycl_pure namespace.
namespace sycl_pure = ::deepklox::sageattn::pure;

using namespace cute;
using sycl_pure::kGroupSize;
using sycl_pure::kHeadDim;
using sycl_pure::kSequenceAlignment;

// Prepared (quantized + padded) pure-MXFP4 operands; the at::Tensors keep the
// device buffers alive for the attention phase. Unlike the hybrid, ALL THREE
// operands are E2M1: Q/K row-packed along head_dim, V prepacked along the PV
// BDPAS B-fragment order with sequence-major group scales.
//
// The score-precision choice is an explicit `bf16_scores` parameter: the
// BF16-score kernel (QK accumulates BF16, the SIMD32 BF16 probability producer
// runs on those scores) or the FP32-score kernel. Both are compiled. Callers
// must pass the SAME value to every entry point that touches one operand set -
// quantize, forward and prequantized accumulate - because it also fixes the
// prepacked-V key order.
struct PurePrep {
  at::Tensor q_quant, k_quant, v_quant; // packed E2M1 payloads
  at::Tensor q_scale, k_scale, v_scale; // UE8M0 block scales
  at::Tensor workspace;                 // FMHA workspace (always empty)
  // tqk_prep with fold: Q source (kept alive) and buffers for its unscaled
  // rows, which tqk_attn_fold quantizes for the sub-groups FoldPass 2 reruns.
  at::Tensor q_source, q_plain, q_plain_scale;
  // tqk_prep with fold: the K and Q row squared-norm bounds of the folded
  // quantizer (fold_wrap_guard).
  at::Tensor fold_k_n2, fold_q_n2;
  // tqk_prep with fold: K source (kept alive) for tqk_fold_predict.
  at::Tensor k_source;
  sycl_pure::PureSourceStrides q_source_strides{}, k_source_strides{};
  int padded_sequence_q = 0;
  int padded_sequence_kv = 0;
};

template <class IntT, class Shape>
auto pure_packed_stride(Stride<IntT, _1, IntT, IntT> stride, Shape shape) {
  auto copy = stride;
  int64_t const dim0 = int64_t(get<0>(shape));
  int64_t const dim1 = int64_t(get<1>(shape));
  int64_t const dim2 = int64_t(get<2>(shape));
  int64_t const dim3 = int64_t(get<3>(shape));
  get<0>(copy) = IntT(dim1);
  get<2>(copy) = dim2 <= 1 ? IntT(0) : IntT(dim0 * dim1);
  get<3>(copy) = dim2 * dim3 <= 1 ? IntT(0) : IntT(dim0 * dim1 * dim2);
  return copy;
}

template <class IntT, class Shape>
auto pure_packed_stride(Stride<_1, IntT, IntT, IntT> stride, Shape shape) {
  auto copy = stride;
  int64_t const dim0 = int64_t(get<0>(shape));
  int64_t const dim1 = int64_t(get<1>(shape));
  int64_t const dim2 = int64_t(get<2>(shape));
  int64_t const dim3 = int64_t(get<3>(shape));
  get<1>(copy) = IntT(dim0);
  get<2>(copy) = dim2 <= 1 ? IntT(0) : IntT(dim0 * dim1);
  get<3>(copy) = dim2 * dim3 <= 1 ? IntT(0) : IntT(dim0 * dim1 * dim2);
  return copy;
}

// Compile-time instantiation shared by the V quantizer and the FMHA phase:
// the prepacked-V destination order IS the PV copy-fragment order of the
// TiledCopyV that this exact CollectiveMainloop builds from TiledMMAPV, so
// the quantizer must consume the mainloop's own typedefs (the reference
// example does the same: its runner passes
// `CollectiveMainloop::TiledCopyV, CollectiveMainloop::TiledMMAPV` to
// sage_v3_device_quant::quantize_prepacked_v). Type parameters depend only
// on the stride/dtype types and constexpr shapes, never on runtime values.
// Unevaluated-operand helper (the hybrid bridge uses a local lambda; a struct
// cannot decltype its own deduced-return static member before it is defined).
template <class V, class S> auto pure_dummy_tensor(V value, S stride) {
  return make_tensor(make_gmem_ptr(&value),
                     make_layout(repeat<rank_v<S>>(1), stride));
}

template <int QueryTile, bool BF16S> struct PureTypes {
  using ElementMX = cutlass::mx_float4_t<float_e2m1_t>;
  using ElementScale = typename ElementMX::ScaleFactorType;
  using ElementQ = typename ElementMX::DataType;
  using StrideQ = Stride<int64_t, _1, int64_t, int64_t>;
  using StrideK = Stride<int64_t, _1, int64_t, int64_t>;
  using StrideV = Stride<_1, int64_t, int64_t, int64_t>;
  using StrideO = Stride<int64_t, _1, int64_t, int64_t>;
  using StrideScaleQ = Stride<_1, int64_t, int64_t, int64_t>;
  using StrideScaleK = Stride<_1, int64_t, int64_t, int64_t>;
  using StrideScaleV = Stride<_1, int64_t, int64_t, int64_t>;

  using TensorQ = decltype(pure_dummy_tensor(ElementQ{}, StrideQ{}));
  using TensorK = decltype(pure_dummy_tensor(ElementQ{}, StrideK{}));
  using TensorV = decltype(pure_dummy_tensor(ElementQ{}, StrideV{}));
  using TensorScaleQ =
      decltype(pure_dummy_tensor(ElementScale{}, StrideScaleQ{}));
  using TensorScaleK =
      decltype(pure_dummy_tensor(ElementScale{}, StrideScaleK{}));
  using TensorScaleV =
      decltype(pure_dummy_tensor(ElementScale{}, StrideScaleV{}));

  using QKOp = cute::XE_BDPAS_TT<8, float, ElementQ>;
  using PVOp = sage_v3_online_p_mxfp4::PackedVBDPAS;
  using ShapeQK = Shape<C<QueryTile>, _64, _128>;
  using ShapePV = Shape<C<QueryTile>, _128, _64>;
  using ShapeOut = Shape<C<QueryTile>, C<kHeadDim>>;
  using SubgroupLayoutQK = Layout<Shape<C<QueryTile / 16>, _1, _1>>;
  using SubgroupLayoutPV =
      decltype(MHA_NAMESPACE::collective::get_sg_layout_pv(SubgroupLayoutQK{}));
  using TiledMMAQK =
      typename cute::TiledMMAHelper<MMA_Atom<QKOp>, Layout<ShapeQK>,
                                    SubgroupLayoutQK>::TiledMMA;
  using TiledMMAPV =
      typename cute::TiledMMAHelper<MMA_Atom<PVOp>, Layout<ShapePV>,
                                    SubgroupLayoutPV>::TiledMMA;

  using ProblemShape = cutlass::fmha::kernel::PureFMHAProblemShape<false>;
  using Scheduler =
      MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<true, true>;

  // Aligned instantiation: this type exists only to derive the layout-geometry
  // typedefs the prepacked-V quantizer needs (TiledCopyV / TiledMMAPV), which
  // do not depend on AssumeAlignedK. The FMHA phase re-instantiates the
  // mainloop per-alignment via CollectiveMainloopT<AssumeAlignedK>.
  template <bool AssumeAlignedK, bool CacheQScale = false, bool LongKV = false,
            bool PairPass = false>
  using DenseMainloopT = sage_v3_online_p::collective::FMHAFwdMainloop<
      sage_v3_online_p::XeDefault<2>, false, true, false, false, false, false,
      AssumeAlignedK, CacheQScale, BF16S, LongKV, PairPass, TiledMMAQK,
      TiledMMAPV, 1, TensorQ, TensorK, TensorV, TensorScaleQ, TensorScaleK,
      TensorScaleV, TensorK, TensorV, void, void, void, void, void>;
  template <bool AssumeAlignedK, bool CacheQScale = false>
  using SparseMainloopT = sage_v3_online_p_sparse::collective::FMHAFwdMainloop<
      sage_v3_online_p_sparse::XeDefault<2>, false, true, false, false, false,
      false, AssumeAlignedK, CacheQScale, TiledMMAQK, TiledMMAPV, 1, TensorQ,
      TensorK, TensorV, TensorScaleQ, TensorScaleK, TensorScaleV, TensorK,
      TensorV, void, void, void, void, void, true>;
  template <bool AssumeAlignedK, bool CacheQScale = false,
            bool SparseKV = false, bool LongKV = false, bool PairPass = false>
  using CollectiveMainloopT = std::conditional_t<
      SparseKV, SparseMainloopT<AssumeAlignedK, CacheQScale>,
      DenseMainloopT<AssumeAlignedK, CacheQScale, LongKV, PairPass>>;
  using CollectiveMainloop = CollectiveMainloopT<true>;
  using TiledCopyV = typename CollectiveMainloop::TiledCopyV;
};

// The transposed-QK mainloop's score scale (scale * log2 e, as its
// to_underlying_arguments computes it).
inline float tqk_qk_scale() {
  return (1.0f / sycl::sqrt(float(kHeadDim))) *
         static_cast<float>(1.4426950408889634074);
}

// The fold passes' sub-groups per 256-row tile (TqkXeFMHAFwdKernel SGPerWG).
constexpr int kTqkFoldSubGroups = 16;

// FoldPass 1 / 2 (operands from tqk_prep with fold): the folded kernel, then
// the unfolded kernel on prep.q_plain over the sub-groups pass 1 listed in
// fold_list / fold_count (see TqkXeFMHAFwdKernel).
template <int QueryTile, bool AssumeAlignedK, typename OutputElement,
          int FoldPass = 0>
void tqk_attn(const PurePrep &prep, sycl::queue &queue, OutputElement *output,
              int heads, int sequence_q, int sequence_kv, int device_id,
              float *lse_ptr, int *fold_list = nullptr,
              int *fold_count = nullptr, int const *fold_skip = nullptr) {
  using Types = PureTypes<QueryTile, true>;
  using ElementQ = typename Types::ElementQ;
  using ElementScale = typename Types::ElementScale;
  int const padded_sequence_q = prep.padded_sequence_q;
  int const padded_sequence_kv = prep.padded_sequence_kv;

  auto shape_q = make_shape(padded_sequence_q, kHeadDim, heads, 1);
  auto shape_k = make_shape(padded_sequence_kv, kHeadDim, heads, 1);
  auto shape_v = make_shape(kHeadDim, padded_sequence_kv, heads, 1);
  auto shape_o = make_shape(padded_sequence_q, kHeadDim, heads, 1);
  auto stride_q = pure_packed_stride(typename Types::StrideQ{}, shape_q);
  auto stride_k = pure_packed_stride(typename Types::StrideK{}, shape_k);
  auto stride_v = pure_packed_stride(typename Types::StrideV{}, shape_v);
  auto stride_o = pure_packed_stride(typename Types::StrideO{}, shape_o);
  if constexpr (sizeof(OutputElement) == 2) {
    // Direct NHD output: rows are H*D apart and each head starts D elements
    // apart.
    stride_o = make_stride(int64_t(heads) * kHeadDim, _1{}, int64_t(kHeadDim),
                           int64_t(sequence_q) * heads * kHeadDim);
  }
  auto stride_scale_q = pure_packed_stride(
      typename Types::StrideScaleQ{},
      make_shape(padded_sequence_q, kHeadDim / kGroupSize, heads, 1));
  auto stride_scale_k = pure_packed_stride(
      typename Types::StrideScaleK{},
      make_shape(padded_sequence_kv, kHeadDim / kGroupSize, heads, 1));
  auto stride_scale_v = pure_packed_stride(
      typename Types::StrideScaleV{},
      make_shape(kHeadDim, padded_sequence_kv / kGroupSize, heads, 1));

  using ProblemShape = typename Types::ProblemShape;
  ProblemShape problem_shape;
  problem_shape.batch = 1;
  problem_shape.num_heads_q = heads;
  problem_shape.num_heads_kv = heads;
  problem_shape.seq_len_qo = sequence_q;
  problem_shape.seq_len_kv = sequence_kv;
  problem_shape.seq_len_kv_cache = 0;
  problem_shape.head_size_qk = kHeadDim;
  problem_shape.head_size_vo = kHeadDim;

  cutlass::KernelHardwareInfo hw_info;
  hw_info.device_id = device_id;

  using TensorO =
      decltype(pure_dummy_tensor(OutputElement{}, typename Types::StrideO{}));
  using Mainloop = sage_v3_tqk::collective::FMHAFwdMainloop<
      4, AssumeAlignedK, typename Types::TiledMMAQK, typename Types::TiledMMAPV,
      typename Types::TensorQ, typename Types::TensorK, typename Types::TensorV,
      typename Types::TensorScaleQ, typename Types::TensorScaleK,
      typename Types::TensorScaleV, FoldPass>;
  using Epilogue = cutlass::fmha::collective::TqkFwdEpilogue<
      Mainloop, typename Types::ShapeOut, TensorO, void,
      cute::XeStoreCachePolicy::kUC_WB_UC>;
  using FMHAKernel = cutlass::fmha::kernel::TqkXeFMHAFwdKernel<
      ProblemShape, Mainloop, Epilogue,
      cutlass::fmha::kernel::TqkGroupedTileScheduler>;

  typename FMHAKernel::Arguments arguments{
      {problem_shape,
       reinterpret_cast<ElementQ *>(
           (FoldPass == 2 ? prep.q_plain : prep.q_quant).data_ptr<uint8_t>()),
       stride_q, reinterpret_cast<ElementQ *>(prep.k_quant.data_ptr<uint8_t>()),
       stride_k, reinterpret_cast<ElementQ *>(prep.v_quant.data_ptr<uint8_t>()),
       stride_v, output, stride_o,
       reinterpret_cast<ElementScale *>(
           (FoldPass == 2 ? prep.q_plain_scale : prep.q_scale)
               .data_ptr<uint8_t>()),
       stride_scale_q,
       reinterpret_cast<ElementScale *>(prep.k_scale.data_ptr<uint8_t>()),
       stride_scale_k,
       reinterpret_cast<ElementScale *>(prep.v_scale.data_ptr<uint8_t>()),
       stride_scale_v, kGroupSize},
      {1.0f / sycl::sqrt(float(kHeadDim))},
      {lse_ptr, sequence_q, heads},
      hw_info};
  TORCH_CHECK(FMHAKernel::can_implement(arguments),
              "sageattn_v3: kernel cannot implement Sq=", sequence_q,
              ", Skv=", sequence_kv, ", H=", heads, ", D=", kHeadDim);
  auto params = FMHAKernel::to_underlying_arguments(arguments, nullptr);
  if constexpr (FoldPass != 0) {
    static_assert(FMHAKernel::SGPerWG::value == kTqkFoldSubGroups);
    params.mainloop.fold_list = fold_list;
    params.mainloop.fold_count = fold_count;
    params.mainloop.fold_skip = fold_skip;
  }
  sycl_pure::launch_fmha<FMHAKernel>(queue, params);
}

// Fold wrap guard (defined in sageattn_v3_tqk_fold_guard.cpp, own device
// module): fold_wrap_guard on the operands of tqk_prep with fold, after
// FoldPass 1 (list / count: its list, `capacity` entries per head;
// listed_count: the count the pre-pass and pass 1 reached).
void tqk_fold_guard(const PurePrep &prep, sycl::queue &queue, int heads,
                    int sequence_q, int *list, int *count,
                    int const *listed_count, int capacity);

// Fold pre-pass (defined in sageattn_v3_tqk_fold_guard.cpp): fold_predict on
// the sources of tqk_prep with fold, before FoldPass 1 (count zero); writes
// skip[heads] and lists the sub-groups of the heads it flags.
void tqk_fold_predict(const PurePrep &prep, sycl::queue &queue, int heads,
                      int sequence_q, int sequence_kv, int *list, int *count,
                      int *skip, int capacity);

// The Fold branch of tqk_attn_sel (defined in sageattn_v3_tqk_fold.cpp):
// FoldPass 1 then 2 with 256-row tiles on operands from tqk_prep with fold.
template <bool AssumeAlignedK, typename OutputElement>
void tqk_attn_fold(const PurePrep &prep, sycl::queue &queue,
                   OutputElement *output, int heads, int sequence_q,
                   int sequence_kv, int device_id, float *lse_ptr);

} // namespace sage_v3_pure
} // namespace FLASH_NAMESPACE
