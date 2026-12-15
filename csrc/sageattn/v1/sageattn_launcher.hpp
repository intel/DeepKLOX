/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * SageAttention V1 launcher: fixed-length INT8 QK + MXFP8 PV on Xe3P.
 **************************************************************************************************/

#pragma once

#include <cstdint>
#include <cstdlib>
#include <stdexcept>

#include "cutlass/cutlass.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/gemm.h"
#include "cutlass/kernel_hardware_info.hpp"
#include "cutlass/util/packed_stride.hpp"

#include "cute/algorithm/functional.hpp"
#include "cute/algorithm/gemm.hpp"
#include "cute/algorithm/subgroup_algorithms.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cute/tensor.hpp"

#include "mha/xe_3/collective/mha_fwd_mainloop.hpp"
#include "mha/xe_3/kernel/mha_fwd_tile_scheduler.hpp"
#include "mha/xe_3/utils/mha_varlen.hpp"
#include "sageattn/xe_fmha_fwd_epilogue.hpp"

#include "sageattn_kernel.hpp"
#include "../../register_policy.h"

namespace sageattn::detail {

using namespace cute;

struct V1Options {
  const void *q = nullptr, *k = nullptr, *v = nullptr;
  void *o = nullptr;
  const void *qscale = nullptr, *kscale = nullptr, *vscale = nullptr;
  sycl::queue* queue = nullptr;
  bool is_causal = false;
  int batch = 0, num_heads_q = 0, num_heads_kv = 0;
  int seq_len_qo = 0, seq_len_kv = 0;
  int seq_len_qo_padded = 0, seq_len_kv_padded = 0;
  int head_size_qk = 0, head_size_vo = 0;
  float softmax_scale = 0.0f;
  float* lse = nullptr;
  // When set, the output buffer is NHD [B, Sq, Hq, D] and the epilogue writes
  // it directly. V1's operands are always packed HND, so this is only a
  // different STORE pitch -- no transpose pass is needed.
  bool nhd_output = false;
};

template <class FMHAKernel>
struct SageV1Runner {
  using StrideQ = typename FMHAKernel::StrideQ;
  using StrideK = typename FMHAKernel::StrideK;
  using StrideV = typename FMHAKernel::StrideV;
  using StrideO = typename FMHAKernel::StrideO;
  using StrideScaleV = typename FMHAKernel::StrideScaleV;

  using ElementQ = typename FMHAKernel::ElementQ;
  using ElementK = typename FMHAKernel::ElementK;
  using ElementV = typename FMHAKernel::ElementV;
  using ElementO = typename FMHAKernel::ElementO;
  using ElementScaleV = typename FMHAKernel::ElementScaleV;
  using ProblemShapeType = cutlass::fmha::kernel::SageV1ProblemShape;

  StrideQ stride_Q;
  StrideK stride_K;
  StrideV stride_V;
  StrideO stride_O;
  StrideScaleV stride_scale_V;

  static void launch(typename FMHAKernel::Params params, sycl::queue& queue) {
    namespace syclex = sycl::ext::oneapi::experimental;

    dim3 const block = FMHAKernel::get_block_shape();
    dim3 const grid = FMHAKernel::get_grid_shape(params);
    int smem_size = FMHAKernel::SharedStorageSize;

    const auto sycl_block = compat::dim3(block.x, block.y, block.z);
    const auto sycl_grid = compat::dim3(grid.x, grid.y, grid.z);

    compat::experimental::launch_properties launch_props{
        syclex::work_group_scratch_size(smem_size),
    };
    compat::experimental::kernel_properties kernel_props{
        syclex::sub_group_size<cute::intel::sg_size>, DEEPKLOX_GRF_PROP(512)};
    compat::experimental::launch_policy policy{sycl_grid, sycl_block, launch_props, kernel_props};
    compat::experimental::launch<cutlass::device_kernel<FMHAKernel>, FMHAKernel, false>(policy,
                                                                                       queue, params);
  }

  cutlass::Status run(const V1Options& options, const cutlass::KernelHardwareInfo& hw_info) {
    ProblemShapeType shape{};
    shape.batch = options.batch;
    shape.num_heads_q = options.num_heads_q;
    shape.num_heads_kv = options.num_heads_kv;
    shape.seq_len_qo = options.seq_len_qo;
    shape.seq_len_kv = options.seq_len_kv;
    shape.head_size_qk = options.head_size_qk;
    shape.head_size_vo = options.head_size_vo;

    const int D = options.head_size_qk;
    const int Hq = options.num_heads_q;
    const int Hkv = options.num_heads_kv;
    const int Sq = options.seq_len_qo;
    const int Skv_pad = options.seq_len_kv_padded;

    const int Sq_pad = options.seq_len_qo_padded;
    // Every product below is formed in 64-bit and only then stored into the
    // int64_t stride field, so the intermediate never wraps.
    stride_Q = make_stride(int64_t(D), _1{}, int64_t(Sq_pad) * D,
                           int64_t(Hq) * Sq_pad * D);
    stride_K = make_stride(int64_t(D), _1{}, int64_t(Skv_pad) * D,
                           int64_t(Hkv) * Skv_pad * D);
    stride_V = make_stride(_1{}, int64_t(D), int64_t(Skv_pad) * D,
                           int64_t(Hkv) * Skv_pad * D);
    // The output pitch uses the LOGICAL Sq, not the padded tile: the epilogue
    // predicates its stores against O.shape(), which the kernel builds from
    // seq_len_qo, so it never writes a row past Sq. Building these strides from
    // Sq_pad was the only reason run_v1() needed a padded o_pad buffer and a
    // crop copy.
    //
    // NHD output is the same store with the (seq, head) pitches swapped: the
    // epilogue indexes O as (q, v) with strides (stride_q, stride_v), so an NHD
    // buffer only changes which of the two is D. That removes the caller's
    // transpose pass entirely.
    if (options.nhd_output) {
      stride_O = make_stride(int64_t(Hq) * D, _1{}, int64_t(D),
                             int64_t(Sq) * Hq * D);
    } else {
      stride_O = make_stride(int64_t(D), _1{}, int64_t(Sq) * D,
                             int64_t(Hq) * Sq * D);
    }

    const int nblk_v = cute::ceil_div(Skv_pad, 32);
    stride_scale_V = make_stride(_1{}, int64_t(D), int64_t(D) * nblk_v,
                                 int64_t(D) * nblk_v * Hkv);

    typename FMHAKernel::EpilogueArguments epi_args{};
    epi_args.lse_ptr = options.lse;
    epi_args.seq_len_qo = Sq;
    epi_args.num_heads_q = Hq;

    typename FMHAKernel::Arguments arguments{
        {shape,
         static_cast<const ElementQ*>(options.q),
         stride_Q,
         static_cast<const ElementK*>(options.k),
         stride_K,
         static_cast<const ElementV*>(options.v),
         stride_V,
         static_cast<ElementO*>(options.o),
         stride_O,
         static_cast<const ElementScaleV*>(options.vscale),
         stride_scale_V,
         cute::ceil_div(options.seq_len_qo_padded, 64),
         cute::ceil_div(options.seq_len_kv_padded, 64),
         cute::ceil_div(options.seq_len_kv_padded, 32)},
        {options.softmax_scale, static_cast<const float*>(options.qscale),
         static_cast<const float*>(options.kscale), 64},
        epi_args,
        hw_info};

    if (!FMHAKernel::can_implement(arguments)) {
      return cutlass::Status::kErrorInvalidProblem;
    }
    auto params = FMHAKernel::to_underlying_arguments(arguments, nullptr);
    launch(params, *options.queue);
    return cutlass::Status::kSuccess;
  }
};

template <bool Causal, typename ShapeQK, typename ShapePV, typename ShapeOut,
          typename SubgroupLayoutQK, typename ElementO, int Stages = 2>
struct SageV1Config {
  using ElementQ = int8_t;
  using ElementK = int8_t;
  using ElementV = cutlass::float_e4m3_t;
  using ElementScaleV = cutlass::float_ue8m0_t;

  static constexpr int SGTileQ = get<0>(shape_div(ShapeQK{}, shape(SubgroupLayoutQK{})))();
  static_assert(SGTileQ % 8 == 0, "INT8 DPAS needs a multiple-of-8 Q tile per subgroup");

  using MMAOperationQK = XE_DPAS_TT<8, int32_t, int8_t>;
  using MMAOperationPV = XE_BDPAS_TT<8, float, ElementV>;
  using SubgroupLayoutPV = decltype(MHA_NAMESPACE::collective::get_sg_layout_pv(SubgroupLayoutQK{}));

  static int run(const V1Options& options) {
    cutlass::KernelHardwareInfo hw_info;
    hw_info.sm_count =
        cutlass::KernelHardwareInfo::query_device_multiprocessor_count(hw_info.device_id);

    using TiledMMAQK = typename TiledMMAHelper<
        MMA_Atom<MMAOperationQK>, Layout<ShapeQK>, SubgroupLayoutQK>::TiledMMA;
    using TiledMMAPV = typename TiledMMAHelper<
        MMA_Atom<MMAOperationPV>, Layout<ShapePV>, SubgroupLayoutPV>::TiledMMA;

    static_assert(get<0>(ShapeOut{}) == get<0>(ShapePV{}),
                  "Output tile and P*V tile have different sizes in the Q dimension");
    constexpr int VTiles = get<1>(ShapeOut{}) / get<1>(ShapePV{});

    auto make_dummy_tensor = [&](auto val, auto stride) {
      return make_tensor(make_gmem_ptr(&val),
                         make_layout(repeat<rank_v<decltype(stride)>>(1), stride));
    };

    // 64-bit outer pitches. seq_len_kv_padded * head_dim * heads overflows a
    // 32-bit element offset for a large enough batch (2^31 elements at
    // B=2/H=256/S=65536/D=128), which would turn the batch pitch negative and
    // make batch 1 read before the allocation. V3 pure and the MX quantizer
    // already carry int64_t pitches for this reason; V1 matches them.
    using StrideQ = cute::Stride<int64_t, _1, int64_t, int64_t>;
    using StrideK = cute::Stride<int64_t, _1, int64_t, int64_t>;
    using StrideV = cute::Stride<_1, int64_t, int64_t, int64_t>;
    using StrideO = cute::Stride<int64_t, _1, int64_t, int64_t>;
    using StrideScaleV = cute::Stride<_1, int64_t, int64_t, int64_t>;

    using TensorQ = decltype(make_dummy_tensor(ElementQ{}, StrideQ{}));
    using TensorK = decltype(make_dummy_tensor(ElementK{}, StrideK{}));
    using TensorV = decltype(make_dummy_tensor(ElementV{}, StrideV{}));
    using TensorO = decltype(make_dummy_tensor(ElementO{}, StrideO{}));
    // The scale-V rank-2 footprint must carry the same element type as
    // StrideScaleV above: the kernel slices this tensor into the mainloop, so a
    // 32-bit placeholder here rejects the 64-bit runtime stride.
    using TensorScaleV =
        decltype(make_dummy_tensor(ElementScaleV{}, cute::Stride<_1, int64_t>{}));

    using CollectiveMainloop = cutlass::fmha::collective::SAGEV1MXFwdMainloop<
        cutlass::sage::XeDefault<Stages>, Causal, TiledMMAQK, TiledMMAPV, VTiles, TensorQ,
        TensorK, TensorV, TensorScaleV>;

    using CollectiveEpilogue = cutlass::fmha::collective::SageAttnFMHAFwdEpilogue<
        CollectiveMainloop, ShapeOut, TensorO, void>;

    using FMHAKernel = cutlass::fmha::kernel::XeSageV1Kernel<
        cutlass::fmha::kernel::SageV1ProblemShape, CollectiveMainloop, CollectiveEpilogue,
        MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>;

    SageV1Runner<FMHAKernel> runner;
    runner.run(options, hw_info);
    return 0;
  }
};

// Dispatch a V1 config for the given causal flag.
template <typename ElementO, typename ShapeQK, typename ShapePV, typename ShapeOut,
          typename SubgroupLayoutQK>
inline int dispatch_sage_v1(V1Options const& options) {
  return options.is_causal
             ? SageV1Config<true, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK,
                            ElementO>::run(options)
             : SageV1Config<false, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK,
                            ElementO>::run(options);
}

template <typename ElementO>
inline int launch_sage_prefill_kernel_128(V1Options const& options) {
  // 512-row Q tile with 32 subgroups covers the whole head dimension in one QK
  // tile (DTiles == 1, so there is no second Q/K fragment and no second scale
  // iteration) and amortizes each K/V load and the per-K-tile softmax/PV
  // overhead across 32 subgroups. Used for every head ratio, not only MQA.
  //
  // Short Q stays narrow: a 512-row tile over Sq < 512 is mostly padding, and
  // the tile scheduler would launch work-groups whose rows do not exist.
  if (options.seq_len_qo >= 512) {
    return dispatch_sage_v1<ElementO, Shape<_512, _64, _128>, Shape<_512, _64, _64>,
                            Shape<_512, _128>, Layout<Shape<_32, _1, _1>>>(options);
  }
  using ShapeQK = Shape<_128, _64, _128>;
  using ShapePV = Shape<_128, _64, _64>;
  using ShapeOut = Shape<_128, _128>;
  using SubgroupLayoutQK = Layout<Shape<_8, _1, _1>>;
  return options.is_causal
             ? SageV1Config<true, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, ElementO>::run(
                   options)
             : SageV1Config<false, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, ElementO>::run(
                   options);
}

template <typename ElementO>
inline int launch_sage_prefill_kernel_256(V1Options const& options) {
  using ShapeQK = Shape<_256, _64, _128>;
  using ShapePV = Shape<_256, _128, _64>;
  using ShapeOut = Shape<_256, _256>;
  using SubgroupLayoutQK = Layout<Shape<_32, _1, _1>>;
  return options.is_causal
             ? SageV1Config<true, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, ElementO>::run(
                   options)
             : SageV1Config<false, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, ElementO>::run(
                   options);
}

template <typename ElementO>
inline int launch_sage_prefill_kernel_64(V1Options const& options) {
  using ShapeQK = Shape<_128, _64, _64>;
  using ShapePV = Shape<_128, _32, _64>;
  using ShapeOut = Shape<_128, _64>;
  using SubgroupLayoutQK = Layout<Shape<_8, _1, _1>>;
  return options.is_causal
             ? SageV1Config<true, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, ElementO>::run(
                   options)
             : SageV1Config<false, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, ElementO>::run(
                   options);
}

}  // namespace sageattn::detail
