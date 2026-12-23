/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * SageAttention V2 kernel launcher (FP8 and MXFP8). Both paths target
 * Xe3P/CRI.
 *
 *   - FP8: per-token-block E4M3 (64 tokens per scale). Uses native
 *     E4M3 DPAS (no operand conversion), accumulating in FP32. V smooth
 *     supported (add_v_mean).
 *   - MXFP8 (Xe3P/CRI only): true microscaling E4M3 + UE8M0 block scales
 *     (block=32 along the GEMM K dimension), using the native XE_BDPAS_TT
 *     block-scaled atom via a local fork of the sycl-tla block-scaled
 *     FMHA kernel.
 *
 * Adapted from the deepklox V1 launcher.
 **************************************************************************************************/

#pragma once

#include <cstdint>
#include <cstdlib>
#include <limits>
#include <cerrno>
#include <cstring>
#include <stdexcept>

#include "../../register_policy.h"
#include "../../utils.h"

#include "cutlass/cutlass.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/gemm.h"
#include "cutlass/kernel_hardware_info.hpp"
#include "cutlass/util/packed_stride.hpp"

#ifndef CUTLASS_CHECK
#define CUTLASS_CHECK(status) true
#endif

#include "cute/algorithm/functional.hpp"
#include "cute/algorithm/gemm.hpp"
#include "cute/algorithm/subgroup_algorithms.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cute/tensor.hpp"
#include "cute/util/type_traits.hpp"

#include "mha/xe_3/utils/mha_varlen.hpp"
#include "sageattn/xe_fmha_fwd_epilogue.hpp"
#include "mha/xe_3/kernel/mha_fwd_tile_scheduler.hpp"

#include "sageattn_v2_kernel.hpp"

#include "mha/xe_3/collective/mha_fwd_mainloop.hpp"
#include "mha/xe_3/kernel/mha_fwd_kernel.hpp"
#include "sageattn_v2_mx_mainloop.hpp"
#include "sageattn_v2_mx_kernel.hpp"

namespace sageattn::detail {

using namespace cute;

// C shortcut for compile-time integers
template <int N>
using C = cute::C<N>;

using Int1 = cute::Int<1>;

template <bool IsVarLen>
using SageV2ProblemShape = MHA_NAMESPACE::kernel::FMHAProblemShape<IsVarLen>;

// Compile-time GRF size: 512 registers per thread on Xe3P/CRI.
inline constexpr int kSageV2GrfSize = 512;

struct V2Options {
  const void* q = nullptr;
  const void* k = nullptr;
  const void* v = nullptr;
  void* o = nullptr;
  int scale_block_size = 0;      // 0 => per-tensor (not used); >0 => per-token-block Q/K (FP8 block=64)
  const void* qscale = nullptr;  // FP8: float*;  MXFP8: float_ue8m0_t* (block scales)
  const void* kscale = nullptr;
  int qscale_pitch = 0, kscale_pitch = 0; // 0 => packed scale layout
  int qscale_head_stride = 0, kscale_head_stride = 0;
  const void* vscale = nullptr;  // FP8: float* [B,Hkv,D] per-channel;  MXFP8: float_ue8m0_t*
  const void* vscaleP = nullptr;  // MXFP8 only: dummy P-scale buffer (UE8M0 ones), same layout as vscale
  const float* v_mean = nullptr;  // [B,Hkv,D] V sequence mean (V smooth, FP8)
  bool is_causal = false;
  bool bf16_scores = false;       // MXFP8 only: BF16 QK scores (opt-in)
  bool varlen = false;
  bool use_tensor_strides = true;
  bool packed_k = false;
  bool packed_v = false;
  int batch = 0, num_heads_q = 0, num_heads_kv = 0;
  int seq_len_qo = 0, seq_len_kv = 0, seq_len_kv_cache = 0;
  int head_size_qk = 0, head_size_vo = 0;
  int max_seqlen_q = 0, max_seqlen_kv = 0;
  const int* cu_seqlens_q = nullptr;
  const int* cu_seqlens_k = nullptr;
  int q_stride_s = 0, q_stride_d = 1, q_stride_h = 0, q_stride_b = 0;
  int k_stride_s = 0, k_stride_d = 1, k_stride_h = 0, k_stride_b = 0;
  int v_stride_d = 1, v_stride_s = 0, v_stride_h = 0, v_stride_b = 0;
  int o_stride_s = 0, o_stride_d = 1, o_stride_h = 0, o_stride_b = 0;
  float softmax_scale = 0.0f;
  float* lse = nullptr;  // optional [B, Hq, Sq] float32 LSE output (null = skip)
  sycl::queue* queue = nullptr;
  const int32_t *head_map =
      nullptr; // MXFP8 only: compact slot -> original output head
  int original_num_heads_q = 0;
};

inline void set_v2_tensor_strides(const V2Options& options,
                                  Stride<int, _1, int, int>& stride_Q,
                                  Stride<int, _1, int, int>& stride_K,
                                  Stride<_1, int, int, int>& stride_V,
                                  Stride<int, _1, int, int>& stride_O) {
  stride_Q = cute::make_stride(options.q_stride_s, cute::_1{}, options.q_stride_h, options.q_stride_b);
  stride_K = cute::make_stride(options.k_stride_s, cute::_1{}, options.k_stride_h, options.k_stride_b);
  stride_V = cute::make_stride(cute::_1{}, options.v_stride_s, options.v_stride_h, options.v_stride_b);
  stride_O = cute::make_stride(options.o_stride_s, cute::_1{}, options.o_stride_h, options.o_stride_b);
}

template <class FMHAKernel, bool isVarLen = false>
struct SageV2FP8Runner {
  using StrideQ = typename FMHAKernel::StrideQ;
  using StrideK = typename FMHAKernel::StrideK;
  using StrideV = typename FMHAKernel::StrideV;
  using StrideO = typename FMHAKernel::StrideO;

  using ElementQ = typename FMHAKernel::ElementQ;
  using ElementK = typename FMHAKernel::ElementK;
  using ElementV = typename FMHAKernel::ElementV;
  using ElementO = typename FMHAKernel::ElementO;

  using ProblemShapeType = SageV2ProblemShape<isVarLen>;

  StrideQ stride_Q;
  StrideK stride_K;
  StrideV stride_V;
  StrideK stride_K_cache;
  StrideV stride_V_cache;
  StrideO stride_O;

  static void launch(typename FMHAKernel::Params params, sycl::queue& queue) {
    namespace syclex = sycl::ext::oneapi::experimental;
    dim3 const block = FMHAKernel::get_block_shape();
    dim3 const grid = FMHAKernel::get_grid_shape(params);
    int smem_size = FMHAKernel::SharedStorageSize;
    const auto sycl_block = compat::dim3(block.x, block.y, block.z);
    const auto sycl_grid = compat::dim3(grid.x, grid.y, grid.z);
    compat::experimental::launch_properties launch_props{syclex::work_group_scratch_size(smem_size)};
    compat::experimental::kernel_properties kernel_props{
        syclex::sub_group_size<cute::intel::sg_size>, DEEPKLOX_GRF_PROP(kSageV2GrfSize)};
    compat::experimental::launch_policy policy{sycl_grid, sycl_block, launch_props, kernel_props};
    compat::experimental::launch<cutlass::device_kernel<FMHAKernel>, FMHAKernel, false>(policy, queue, params);
  }

  ProblemShapeType initialize(const V2Options& options) {
    ProblemShapeType shape{};
    shape.batch = options.batch;
    shape.num_heads_q = options.num_heads_q;
    shape.num_heads_kv = options.num_heads_kv;
    if constexpr (isVarLen) {
      shape.seq_len_qo = MHA_NAMESPACE::VariableLength{options.max_seqlen_q};
      shape.seq_len_kv = MHA_NAMESPACE::VariableLength{options.max_seqlen_kv};
      shape.seq_len_kv_cache = MHA_NAMESPACE::VariableLength{};
      shape.seq_len_qo.cumulative_length = const_cast<int*>(options.cu_seqlens_q);
      shape.seq_len_kv.cumulative_length = const_cast<int*>(options.cu_seqlens_k);
    } else {
      shape.seq_len_qo = options.seq_len_qo;
      shape.seq_len_kv = options.seq_len_kv;
      shape.seq_len_kv_cache = options.seq_len_kv_cache;
    }
    shape.head_size_qk = options.head_size_qk;
    shape.head_size_vo = options.head_size_vo;

    auto shape_K_cache = cute::make_shape(0, options.head_size_qk, options.num_heads_kv, options.batch);
    auto shape_V_cache = cute::make_shape(0, options.head_size_vo, options.num_heads_kv, options.batch);
    if (options.use_tensor_strides) {
      set_v2_tensor_strides(options, stride_Q, stride_K, stride_V, stride_O);
    } else {
      auto shape_Q = cute::make_shape(options.seq_len_qo, options.head_size_qk, options.num_heads_q, options.batch);
      auto shape_K = cute::make_shape(options.seq_len_kv, options.head_size_qk, options.num_heads_kv, options.batch);
      auto shape_V = cute::make_shape(options.head_size_vo, options.seq_len_kv, options.num_heads_kv, options.batch);
      auto shape_O = cute::make_shape(options.seq_len_qo, options.head_size_vo, options.num_heads_q, options.batch);
      stride_Q = cutlass::make_cute_packed_stride(StrideQ{}, shape_Q);
      stride_K = cutlass::make_cute_packed_stride(StrideK{}, shape_K);
      stride_V = cutlass::make_cute_packed_stride(StrideV{}, shape_V);
      stride_O = cutlass::make_cute_packed_stride(StrideO{}, shape_O);
    }
    stride_K_cache = cutlass::make_cute_packed_stride(StrideK{}, shape_K_cache);
    stride_V_cache = cutlass::make_cute_packed_stride(StrideV{}, shape_V_cache);
    return shape;
  }

  cutlass::Status run(const V2Options& options, const cutlass::KernelHardwareInfo& hw_info) {
    ProblemShapeType shape = initialize(options);

    // Optional LSE (softmax log-sum-exp) output, [B, Hq, Sq] float32.
    typename FMHAKernel::EpilogueArguments epi_args{};
    if (options.lse) {
      epi_args.lse_ptr = options.lse;
      epi_args.seq_len_qo = options.seq_len_qo;
      epi_args.num_heads_q = options.num_heads_q;
    }
    epi_args.v_mean = options.v_mean;

    typename FMHAKernel::Arguments arguments{
        {
            shape,
            static_cast<const typename FMHAKernel::ElementQ*>(options.q),
            stride_Q,
            static_cast<const typename FMHAKernel::ElementK*>(options.k),
            stride_K,
            static_cast<const typename FMHAKernel::ElementV*>(options.v),
            stride_V,
            static_cast<typename FMHAKernel::ElementO*>(options.o),
            stride_O,
            static_cast<const typename FMHAKernel::ElementK*>(nullptr),
            stride_K_cache,
            static_cast<const typename FMHAKernel::ElementV*>(nullptr),
            stride_V_cache,
            options.v_mean,
        },
        {options.softmax_scale,
         nullptr,
         options.scale_block_size,
         static_cast<const float*>(options.qscale),
         static_cast<const float*>(options.kscale),
         static_cast<const float*>(options.vscale),
         nullptr,
         0,
         nullptr},
        /* epilogue LSE output */ epi_args,
        hw_info};
    if (!FMHAKernel::can_implement(arguments)) {
      return cutlass::Status::kErrorInvalidProblem;
    }
    auto params = FMHAKernel::to_underlying_arguments(arguments, nullptr);
    launch(params, *options.queue);
    return cutlass::Status::kSuccess;
  }
};

template <bool Causal, bool SmoothV,
          typename TileShapeQK, typename TileShapePV, typename TileShapeOutput,
          typename SubgroupLayoutQK, typename SubgroupLayoutPV_,
          int PipelineStages,
          typename ElementQ = cutlass::float_e4m3_t,
          typename ElementK = cutlass::float_e4m3_t,
          typename ElementV = cutlass::float_e4m3_t,
          typename ElementO = cutlass::bfloat16_t,
          // Batch strides are `int` to match the packed_stride.hpp overloads
          // available here (they only provide 4D overloads with int batch strides).
          typename StrideQ = cute::Stride<int, Int1, int, int>,
          typename StrideK = cute::Stride<int, Int1, int, int>,
          typename StrideV = cute::Stride<Int1, int, int, int>,
          typename StrideO = cute::Stride<int, Int1, int, int>>
struct SageV2Config {
  static constexpr int SGTileQ = get<0>(shape_div(TileShapeQK{}, shape(SubgroupLayoutQK{})))();
  // CRI has a native E4M3 DPAS atom (K = 256/8 = 32, twice the FP16 atom's MACs
  // per instruction), so FP8 operands are fed to both GEMMs unconverted.
  using MMAOperation = XE_DPAS_TT<cute::gcd(SGTileQ, 8), float, cutlass::float_e4m3_t>;
  using MMAOperationPV = XE_DPAS_TT<cute::gcd(SGTileQ, 8), float, cutlass::float_e4m3_t>;
  using SubgroupLayoutPV = cute::conditional_t<
      is_void_v<SubgroupLayoutPV_>,
      decltype(MHA_NAMESPACE::collective::get_sg_layout_pv(SubgroupLayoutQK{})),
      SubgroupLayoutPV_>;

  template <bool isVarLen, bool CachedKV, bool PagedKV, class Scheduler>
  static int run(const V2Options& options) {
    cutlass::KernelHardwareInfo hw_info;
    hw_info.sm_count =
        cutlass::KernelHardwareInfo::query_device_multiprocessor_count(hw_info.device_id);

    using ProblemShapeType = SageV2ProblemShape<isVarLen>;

    using TiledMMAQK = typename TiledMMAHelper<
        MMA_Atom<MMAOperation>, Layout<TileShapeQK>, SubgroupLayoutQK>::TiledMMA;
    using TiledMMAPV = typename TiledMMAHelper<
        MMA_Atom<MMAOperationPV>, Layout<TileShapePV>, SubgroupLayoutPV>::TiledMMA;

    static_assert(get<0>(TileShapeOutput{}) == get<0>(TileShapePV{}),
                  "Output tile and P*V tile have different sizes in Q dim");
    constexpr int VTiles = get<1>(TileShapeOutput{}) / get<1>(TileShapePV{});

    auto make_dummy_tensor = [&](auto val, auto stride) {
      return make_tensor(make_gmem_ptr(&val), make_layout(repeat<rank_v<decltype(stride)>>(1), stride));
    };

    using TensorQ = decltype(make_dummy_tensor(ElementQ{}, StrideQ{}));
    using TensorK = decltype(make_dummy_tensor(ElementK{}, StrideK{}));
    using TensorV = decltype(make_dummy_tensor(ElementV{}, StrideV{}));
    using TensorO = decltype(make_dummy_tensor(ElementO{}, StrideO{}));
    using TensorK_cache = TensorK;
    using TensorV_cache = TensorV;

    using MainloopDispatchPolicy = cutlass::sage::XeSageFP8<PipelineStages>;

    using CollectiveMainloop = cutlass::fmha::collective::SAGEFP8FwdMainloop<
        MainloopDispatchPolicy, Causal, false, CachedKV, PagedKV,
        TiledMMAQK, TiledMMAPV, VTiles,
        TensorQ, TensorK, TensorV, TensorK_cache, TensorV_cache>;

    using CollectiveEpilogue = cutlass::fmha::collective::SageAttnFMHAFwdEpilogue<
        CollectiveMainloop, TileShapeOutput, TensorO, void>;

    using FMHAKernel = cutlass::fmha::kernel::XeSageFP8FwdKernel<
        ProblemShapeType, CollectiveMainloop, CollectiveEpilogue, Scheduler, SmoothV>;

    SageV2FP8Runner<FMHAKernel, isVarLen> runner;
    runner.run(options, hw_info);
    return 0;
  }

  static int run(const V2Options& options) {
    bool cached_kv = options.seq_len_kv_cache > 0;
    if (cached_kv) {
      throw std::runtime_error("SageV2 FP8 does not support KV cache");
    }
    // Variable-length prefill is not supported by V2 (the V-smooth correction
    // needs fixed-length per-(b,h) means). Do not instantiate the varlen kernel
    // path at all, otherwise the V-smooth static_assert trips on it.
    if (options.varlen) {
      throw std::runtime_error("SageV2 FP8 does not support variable length");
    }
    return run<false, false, false, MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>(options);
  }
};

template <typename ElementO, bool SmoothV, typename ShapeQK, typename ShapePV,
          typename ShapeOut, typename SubgroupLayoutQK>
inline int launch_sage_fp8_tiled(V2Options const& options) {
  constexpr int PipelineStages = 2;
  return options.is_causal
      ? SageV2Config<true, SmoothV, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void,
                     PipelineStages, cutlass::float_e4m3_t, cutlass::float_e4m3_t,
                     cutlass::float_e4m3_t, ElementO>::run(options)
      : SageV2Config<false, SmoothV, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void,
                     PipelineStages, cutlass::float_e4m3_t, cutlass::float_e4m3_t,
                     cutlass::float_e4m3_t, ElementO>::run(options);
}

// "512d64" selects the legacy d=64 QK tile for A/B comparison.
// "256m" keeps the head_dim=128 PV geometry but halves the Q tile to 256
// (32 subgroups, SGTileQ=8); with QK K=128 that is DTiles=1 and preload_k ON,
// so it measures the cost of the smaller M tile alone.
inline int sage_v2_fp8_wg_q() {
  static const int wg_q = [] {
    const char* s = std::getenv("SAGE_V2_FP8_TILE");
    if (s && std::strcmp(s, "256m") == 0) return 2560;
    if (s && std::strcmp(s, "256") == 0) return 256;
    if (s && std::strcmp(s, "128") == 0) return 128;
    if (s && std::strcmp(s, "512d64") == 0) return 64;
    return 512;
  }();
  return wg_q;
}

template <typename ElementO = cutlass::bfloat16_t, bool SmoothV = false>
inline int launch_sage_fp8_kernel_128(V2Options const& options) {
  switch (sage_v2_fp8_wg_q()) {
    case 2560:
      // Q tile 256 with the default QK/PV shapes: SGTileQ=8, VTiles=2,
      // DTiles=1 so preload_k stays ON. Same tile as the head_dim=256 default
      // with the head dim halved, i.e. it isolates the M 512->256 step.
      return launch_sage_fp8_tiled<ElementO, SmoothV, Shape<_256, _64, _128>,
                                   Shape<_256, _64, _64>, Shape<_256, _128>,
                                   Layout<Shape<_32, _1, _1>>>(options);
    case 256:
      return launch_sage_fp8_tiled<ElementO, SmoothV, Shape<_256, _64, _32>,
                                   Shape<_256, _32, _64>, Shape<_256, _128>,
                                   Layout<Shape<_16, _1, _1>>>(options);
    case 128:
      return launch_sage_fp8_tiled<ElementO, SmoothV, Shape<_128, _64, _32>,
                                   Shape<_128, _32, _64>, Shape<_128, _128>,
                                   Layout<Shape<_8, _1, _1>>>(options);
    case 64:
      return launch_sage_fp8_tiled<ElementO, SmoothV, Shape<_512, _64, _64>,
                                   Shape<_512, _64, _64>, Shape<_512, _128>,
                                   Layout<Shape<_32, _1, _1>>>(options);
    default:
      // Reference CRI FP8 prefill hd128 tile: upstream 06_xe_fmha_fwd.cpp uses a
      // d=128 QK tile for FP8 (only bf16 uses d=64). Upstream's PV tile is
      // <_512,_128,_64> (VTiles=1), but that subgroup split is 3x slower here.
      return launch_sage_fp8_tiled<ElementO, SmoothV, Shape<_512, _64, _128>,
                                   Shape<_512, _64, _64>, Shape<_512, _128>,
                                   Layout<Shape<_32, _1, _1>>>(options);
  }
}

template <typename ElementO = cutlass::bfloat16_t, bool SmoothV = false>
inline int launch_sage_fp8_kernel_64(V2Options const& options) {
  constexpr int PipelineStages = 2;
  using ShapeQK = Shape<_128, _64, _32>;
  using ShapePV = Shape<_128, _32, _64>;
  using ShapeOut = Shape<_128, _64>;
  using SubgroupLayoutQK = Layout<Shape<_8, _1, _1>>;
  return options.is_causal
      ? SageV2Config<true, SmoothV, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void,
                     PipelineStages, cutlass::float_e4m3_t, cutlass::float_e4m3_t,
                     cutlass::float_e4m3_t, ElementO>::run(options)
      : SageV2Config<false, SmoothV, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void,
                     PipelineStages, cutlass::float_e4m3_t, cutlass::float_e4m3_t,
                     cutlass::float_e4m3_t, ElementO>::run(options);
}

// ---------------------------------------------------------------------------
// head_dim = 256
//
// The output head dimension is covered by VTiles = get<1>(ShapeOut) /
// get<1>(ShapePV) separate PV tiles (the DTiles loop in
// sageattn_v2_mainloop.hpp), so widening ShapeOut from <_M, _128> to <_M, _256>
// reuses the split-V path the head_dim=128 kernel already runs with VTiles=2.
//
// The dominant constraint is accumulator pressure: a subgroup holds
// SGTileQ * head_dim / 16 fp32 accumulator registers, so head_dim=256 doubles
// what head_dim=128 needs unless SGTileQ is halved. The shipped head_dim=128
// tile runs SGTileQ=16 -> 128 regs/lane; at head_dim=256 that same SGTileQ
// would need 256 of the 512 GRF registers for O alone and spills badly
// (measured 2-3x slower). SGTileQ=8 restores the 128 regs/lane budget.
inline int sage_v2_d256_tile() {
  static const int tile = [] {
    const char* s = std::getenv("SAGE_V2_D256_TILE");
    if (s == nullptr || *s == '\0') return 0;
    // strtol, not atoi: reject unparsable/out-of-range values explicitly
    // instead of letting atoi return 0 (cert-err34-c).
    char* end = nullptr;
    errno = 0;
    long const parsed = std::strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' ||
        parsed < std::numeric_limits<int>::min() ||
        parsed > std::numeric_limits<int>::max()) {
      return 0;
    }
    return int(parsed);
  }();
  return tile;
}

template <typename ElementO = cutlass::bfloat16_t, bool SmoothV = false>
inline int launch_sage_fp8_kernel_256(V2Options const& options) {
  switch (sage_v2_d256_tile()) {
    case 1:  // M=128, 16 subgroups, SGTileQ=8, DTiles=2
      return launch_sage_fp8_tiled<ElementO, SmoothV, Shape<_128, _64, _128>,
                                   Shape<_128, _64, _64>, Shape<_128, _256>,
                                   Layout<Shape<_16, _1, _1>>>(options);
    case 2:  // M=256, 32 subgroups, SGTileQ=8, QK K=64 -> DTiles=4
      return launch_sage_fp8_tiled<ElementO, SmoothV, Shape<_256, _64, _64>,
                                   Shape<_256, _64, _64>, Shape<_256, _256>,
                                   Layout<Shape<_32, _1, _1>>>(options);
    case 3:  // M=128, 16 subgroups, QK K=64 -> DTiles=4
      return launch_sage_fp8_tiled<ElementO, SmoothV, Shape<_128, _64, _64>,
                                   Shape<_128, _64, _64>, Shape<_128, _256>,
                                   Layout<Shape<_16, _1, _1>>>(options);
    case 4:  // same geometry as the default; kept so sweeps can name it
      return launch_sage_fp8_tiled<ElementO, SmoothV, Shape<_256, _64, _128>,
                                   Shape<_256, _128, _64>, Shape<_256, _256>,
                                   Layout<Shape<_32, _1, _1>>>(options);
    case 6:  // M=256, KV tile 32
      return launch_sage_fp8_tiled<ElementO, SmoothV, Shape<_256, _32, _128>,
                                   Shape<_256, _64, _32>, Shape<_256, _256>,
                                   Layout<Shape<_32, _1, _1>>>(options);
    case 7:  // M=64, 8 subgroups, SGTileQ=8
      return launch_sage_fp8_tiled<ElementO, SmoothV, Shape<_64, _64, _128>,
                                   Shape<_64, _64, _64>, Shape<_64, _256>,
                                   Layout<Shape<_8, _1, _1>>>(options);
    case 9:  // QK K=256 -> DTiles=1, kAtomsPerD=8: preload_k ON (wide-B DPAS).
             // Correct but spill-bound: the whole 64x256 K fragment stays live,
             // which is 256 GRF.
      return launch_sage_fp8_tiled<ElementO, SmoothV, Shape<_256, _64, _256>,
                                   Shape<_256, _64, _64>, Shape<_256, _256>,
                                   Layout<Shape<_32, _1, _1>>>(options);
    case 10:  // DTiles=1 at the head_dim=128 K-fragment budget: no spill, but
              // the 32-wide KV tile doubles the loop count.
      return launch_sage_fp8_tiled<ElementO, SmoothV, Shape<_256, _32, _256>,
                                   Shape<_256, _64, _32>, Shape<_256, _256>,
                                   Layout<Shape<_32, _1, _1>>>(options);
    case 11:  // VTiles=4: the first working tile
      return launch_sage_fp8_tiled<ElementO, SmoothV, Shape<_256, _64, _128>,
                                   Shape<_256, _64, _64>, Shape<_256, _256>,
                                   Layout<Shape<_32, _1, _1>>>(options);
    case 512:  // SGTileQ=16: the pre-tuning default, kept for A/B
      return launch_sage_fp8_tiled<ElementO, SmoothV, Shape<_512, _64, _128>,
                                   Shape<_512, _64, _64>, Shape<_512, _256>,
                                   Layout<Shape<_32, _1, _1>>>(options);
    default:  // PV N=128 -> VTiles=2: half as many PV GEMM calls and V-tile
              // loop trips as VTiles=4, which is worth ~5% at S=324000.
      return launch_sage_fp8_tiled<ElementO, SmoothV, Shape<_256, _64, _128>,
                                   Shape<_256, _128, _64>, Shape<_256, _256>,
                                   Layout<Shape<_32, _1, _1>>>(options);
  }
}


template <class FMHAKernel>
struct SageV2MXRunner {
  using StrideQ = typename FMHAKernel::StrideQ;
  using StrideK = typename FMHAKernel::StrideK;
  using StrideV = typename FMHAKernel::StrideV;
  using StrideO = typename FMHAKernel::StrideO;
  using StrideScaleQ = typename FMHAKernel::StrideScaleQ;
  using StrideScaleK = typename FMHAKernel::StrideScaleK;
  using StrideScaleV = typename FMHAKernel::StrideScaleV;
  using ElementQ = typename FMHAKernel::ElementQ;
  using ElementK = typename FMHAKernel::ElementK;
  using ElementV = typename FMHAKernel::ElementV;
  using ElementO = typename FMHAKernel::ElementO;
  using ElementScale = typename FMHAKernel::ElementScale;

  StrideQ stride_Q;
  StrideK stride_K;
  StrideV stride_V;
  StrideO stride_O;
  StrideScaleQ stride_scaleQ;
  StrideScaleK stride_scaleK;
  StrideScaleV stride_scaleV;

  static void launch(typename FMHAKernel::Params params, sycl::queue& queue) {
    namespace syclex = sycl::ext::oneapi::experimental;
    dim3 const block = FMHAKernel::get_block_shape();
    dim3 const grid = FMHAKernel::get_grid_shape(params);
    int smem_size = FMHAKernel::SharedStorageSize;
    const auto sycl_block = compat::dim3(block.x, block.y, block.z);
    const auto sycl_grid = compat::dim3(grid.x, grid.y, grid.z);
    compat::experimental::launch_properties launch_props{syclex::work_group_scratch_size(smem_size)};
    compat::experimental::kernel_properties kernel_props{
        syclex::sub_group_size<cute::intel::sg_size>, DEEPKLOX_GRF_PROP(kSageV2GrfSize)};
    compat::experimental::launch_policy policy{sycl_grid, sycl_block, launch_props, kernel_props};
    compat::experimental::launch<cutlass::device_kernel<FMHAKernel>, FMHAKernel, false>(policy, queue, params);
  }

  cutlass::Status run(const V2Options& options, const cutlass::KernelHardwareInfo& hw_info) {
    constexpr int kGroupSize = 32;
    typename FMHAKernel::ProblemShape shape{};
    shape.batch = options.batch;
    shape.num_heads_q = options.num_heads_q;
    shape.num_heads_kv = options.num_heads_kv;
    shape.seq_len_qo = options.seq_len_qo;
    shape.seq_len_kv = options.seq_len_kv;
    shape.seq_len_kv_cache = 0;
    shape.head_size_qk = options.head_size_qk;
    shape.head_size_vo = options.head_size_vo;

    // Data strides. Q/K/V are the packed-HND staging buffers, while O is
    // written in the caller's layout so NHD skips the transpose pass.
    if (options.use_tensor_strides) {
      set_v2_tensor_strides(options, stride_Q, stride_K, stride_V, stride_O);
    } else {
      auto shape_Q = cute::make_shape(options.seq_len_qo, options.head_size_qk, options.num_heads_q, options.batch);
      auto shape_K = cute::make_shape(options.seq_len_kv, options.head_size_qk, options.num_heads_kv, options.batch);
      auto shape_V = cute::make_shape(options.head_size_vo, options.seq_len_kv, options.num_heads_kv, options.batch);
      int output_heads = options.num_heads_q;
      if constexpr (FMHAKernel::kMappedOutput) {
        output_heads = options.original_num_heads_q;
      }
      auto shape_O = cute::make_shape(options.seq_len_qo, options.head_size_vo,
                                      output_heads, options.batch);
      stride_Q = cutlass::make_cute_packed_stride(StrideQ{}, shape_Q);
      stride_K = cutlass::make_cute_packed_stride(StrideK{}, shape_K);
      stride_V = cutlass::make_cute_packed_stride(StrideV{}, shape_V);
      stride_O = cutlass::make_cute_packed_stride(StrideO{}, shape_O);
    }

    // Block scale shapes: Q/K along head_dim (K-dim of GEMM1), V along seq.
    int scale_q = cute::ceil_div(options.head_size_qk, kGroupSize);
    int scale_k = cute::ceil_div(options.head_size_qk, kGroupSize);
    int scale_v = cute::ceil_div(options.seq_len_kv, kGroupSize);
    auto shape_scale_Q = cute::make_shape(options.seq_len_qo, scale_q, options.num_heads_q, options.batch);
    auto shape_scale_K = cute::make_shape(options.seq_len_kv, scale_k, options.num_heads_kv, options.batch);
    auto shape_scale_V = cute::make_shape(options.head_size_vo, scale_v, options.num_heads_kv, options.batch);
    stride_scaleQ = cutlass::make_cute_packed_stride(StrideScaleQ{}, shape_scale_Q);
    stride_scaleK = cutlass::make_cute_packed_stride(StrideScaleK{}, shape_scale_K);
    if (options.qscale_pitch != 0) {
      stride_scaleQ = cute::make_stride(
          cute::_1{}, options.qscale_pitch, options.qscale_head_stride,
          options.num_heads_q * options.qscale_head_stride);
    }
    if (options.kscale_pitch != 0) {
      stride_scaleK = cute::make_stride(
          cute::_1{}, options.kscale_pitch, options.kscale_head_stride,
          options.num_heads_kv * options.kscale_head_stride);
    }
    stride_scaleV = cutlass::make_cute_packed_stride(StrideScaleV{}, shape_scale_V);

    // Optional LSE (softmax log-sum-exp) output, [B, Hq, Sq] float32.
    typename FMHAKernel::EpilogueArguments epi_args{};
    if (options.lse) {
      epi_args.lse_ptr = options.lse;
      epi_args.seq_len_qo = options.seq_len_qo;
      epi_args.num_heads_q = options.num_heads_q;
    }
    epi_args.v_mean = options.v_mean;

    // KernelArguments field order (csrc/mha/xe_3/kernel/mha_fwd_kernel.hpp): the per-tensor
    // descale_k/v/q pointers (nullptr = 1) precede the scale-tensor block; there is no
    // K_cache/V_cache or scaleP/dScaleP, so the dummy P-scale is passed through the mainloop arguments.
    typename FMHAKernel::Arguments arguments{
        {
            shape,
            static_cast<const ElementQ*>(options.q),
            stride_Q,
            static_cast<const ElementK*>(options.k),
            stride_K,
            static_cast<const ElementV*>(options.v),
            stride_V,
            static_cast<ElementO*>(options.o),
            stride_O,
            /*descale_k=*/nullptr, /*descale_v=*/nullptr, /*descale_q=*/nullptr,
            static_cast<const ElementScale*>(options.qscale),
            stride_scaleQ,
            static_cast<const ElementScale*>(options.kscale),
            stride_scaleK,
            static_cast<const ElementScale*>(options.vscale),
            stride_scaleV,
            kGroupSize,
        },
        {static_cast<float>(options.softmax_scale), nullptr, 0, nullptr,
         static_cast<const ElementScale*>(options.vscaleP)},
        /* epilogue LSE output */ epi_args,
        hw_info};
    if (!FMHAKernel::can_implement(arguments)) {
      return cutlass::Status::kErrorInvalidProblem;
    }
    auto params = FMHAKernel::to_underlying_arguments(
        arguments, nullptr, options.head_map, options.original_num_heads_q);
    launch(params, *options.queue);
    return cutlass::Status::kSuccess;
  }
};

template <bool Causal, typename TileShapeQK, typename TileShapePV,
          typename TileShapeOutput, typename SubgroupLayoutQK,
          int PipelineStages, typename ElementO = cutlass::bfloat16_t,
          bool InterleavePV = false, bool PackedK = false, bool PackedV = false,
          bool FullStack = true, bool Bf16Scores = false>
struct SageV2MXConfig {
  using ElementMX = cutlass::mx_float8_t<cutlass::float_e4m3_t>;
  using ElementQ = typename ElementMX::DataType;             // float_e4m3_t
  using ElementScale = typename ElementMX::ScaleFactorType;  // float_ue8m0_t

  static constexpr int SGTileQ = get<0>(shape_div(TileShapeQK{}, shape(SubgroupLayoutQK{})))();
  // Native block-scaled FP8 MMA (M must be 8 for BDPAS).
  using MMAOperation = XE_BDPAS_TT<cute::gcd(SGTileQ, 8), float, ElementQ>;
  using MMAOperationPV = XE_BDPAS_TT<cute::gcd(SGTileQ, 8), float, ElementQ>;
  using SubgroupLayoutPV =
      decltype(MHA_NAMESPACE::collective::get_sg_layout_pv(SubgroupLayoutQK{}));

  template <bool MappedOutput = false>
  static int run_impl(const V2Options &options) {
    if (options.varlen || options.seq_len_kv_cache > 0) {
      throw std::runtime_error("MXFP8 supports fixed-length non-cached KV only");
    }
    cutlass::KernelHardwareInfo hw_info;
    hw_info.sm_count =
        cutlass::KernelHardwareInfo::query_device_multiprocessor_count(hw_info.device_id);

    using ProblemShapeType = MHA_NAMESPACE::kernel::FMHAProblemShape<false>;

    using TiledMMAQK = typename TiledMMAHelper<
        MMA_Atom<MMAOperation>, Layout<TileShapeQK>, SubgroupLayoutQK>::TiledMMA;
    using TiledMMAPV = typename TiledMMAHelper<
        MMA_Atom<MMAOperationPV>, Layout<TileShapePV>, SubgroupLayoutPV>::TiledMMA;
    constexpr int VTiles = get<1>(TileShapeOutput{}) / get<1>(TileShapePV{});

    auto make_dummy_tensor = [&](auto val, auto stride) {
      return make_tensor(make_gmem_ptr(&val), make_layout(repeat<rank_v<decltype(stride)>>(1), stride));
    };

    // int batch strides, matching the internal FMHAConfig reference so that
    // cutlass::make_cute_packed_stride resolves to the bundled overloads.
    using StrideQ = cute::Stride<int, Int1, int, int>;
    using StrideK = cute::Stride<int, Int1, int, int>;
    using StrideV = cute::Stride<Int1, int, int, int>;
    using StrideO = cute::Stride<int, Int1, int, int>;
    using TensorQ = decltype(make_dummy_tensor(ElementQ{}, StrideQ{}));
    using TensorK = decltype(make_dummy_tensor(ElementQ{}, StrideK{}));
    using TensorV = decltype(make_dummy_tensor(ElementQ{}, StrideV{}));
    using TensorO = decltype(make_dummy_tensor(ElementO{}, StrideO{}));

    // Block-scale strides: (head_dim/seq dim, group, head, batch) with unit
    // stride on the first mode (same as the internal FMHAConfig).
    using ScaleStrideQK = cute::Stride<Int1, int, int, int>;
    using TensorScaleQ = decltype(make_dummy_tensor(ElementScale{}, ScaleStrideQK{}));
    using TensorScaleK = TensorScaleQ;
    using TensorScaleV = TensorScaleQ;

    using CollectiveMainloop = SageMXFwdMainloop<
        MHA_NAMESPACE::XeDefault<PipelineStages>, Causal,
        /*BlockScale=*/true, /*F8kvF16mma=*/false, /*PerTensorScale=*/false, /*PagedKV=*/false,
        TiledMMAQK, TiledMMAPV, VTiles,
        TensorQ, TensorK, TensorV, TensorScaleQ, TensorScaleK, TensorScaleV,
        TensorK, TensorV, void, void, void, void, void, FullStack,
        Bf16Scores>;

    using CollectiveEpilogue = cutlass::fmha::collective::SageAttnFMHAFwdEpilogue<
        CollectiveMainloop, TileShapeOutput, TensorO, void>;

    using FMHAKernel = XeSageMXFwdKernel<
        ProblemShapeType, CollectiveMainloop, CollectiveEpilogue,
        MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>, MappedOutput,
        InterleavePV && !Causal, PackedK && !Causal, PackedV && !Causal>;

    SageV2MXRunner<FMHAKernel> runner;
    runner.run(options, hw_info);
    return 0;
  }

  static int run(const V2Options &options) {
    return options.head_map ? run_impl<true>(options) : run_impl<>(options);
  }
};

// Kernel-body selection. By default sku1 (0x674c) runs the full stack (MSUM row
// sums + packed V + K-scale ahead) and every other device keeps the step-8
// body: the full stack is faster on power-limited sku1 but slower elsewhere and
// slightly less accurate. The mapped-head (phhybrid) entry keeps the step-8
// body by default because it relies on FP32-accurate summation.
// The SKU query is the shared is_cri_sku1() helper in csrc/utils.h; no
// device-name string is matched.
inline bool sage_v2_full_stack(const sycl::queue* queue = nullptr,
                               bool accurate_consumer = false) {
  if (accurate_consumer) return false;
  return queue != nullptr && is_cri_sku1(*queue);
}

template <typename ElementO, typename ShapeQK, typename ShapePV,
          typename ShapeOut, typename SubgroupLayoutQK,
          bool InterleaveCapable = false, bool PackedK = false, bool PackedV = false>
inline int launch_sage_mx_tiled(V2Options const &options) {
  constexpr int PipelineStages = 2;
  bool const full_stack =
      sage_v2_full_stack(options.queue, options.head_map != nullptr);
  // BF16 scores are only instantiated for the shapes whose PV load can use the
  // interleaved layout; everything else keeps the FP32-score kernel.
  if (options.bf16_scores && !InterleaveCapable)
    throw std::runtime_error(
        "SageAttention V2: bf16_scores requires the D128 non-causal "
        "interleaved-PV kernel configuration");
  bool const bf16_scores = options.bf16_scores;
  if (options.is_causal) {
    // Causal keeps the pre-existing tile configuration (no interleave / packing,
    // and no BF16 scores).
    return full_stack
               ? SageV2MXConfig<true, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK,
                                PipelineStages, ElementO, false, false, false, true, false>::run(options)
               : SageV2MXConfig<true, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK,
                                PipelineStages, ElementO, false, false, false, false, false>::run(options);
  }
  if (full_stack) {
    if (bf16_scores)
      return SageV2MXConfig<false, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK,
                            PipelineStages, ElementO, InterleaveCapable, PackedK,
                            PackedV, true, true>::run(options);
    // FP32 scores do not use the interleaved PV layout; packed V is a BF16-path
    // optimization, so keep it off here as well.
    return SageV2MXConfig<false, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK,
                          PipelineStages, ElementO, false, PackedK,
                          /*PackedV=*/false, true, false>::run(options);
  }
  // Step-8 body: steps 9-11 off, so packed V is not used either (the fwd skips the pack).
  if (bf16_scores)
    return SageV2MXConfig<false, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK,
                          PipelineStages, ElementO, InterleaveCapable, PackedK,
                          /*PackedV=*/false, false, true>::run(options);
  return SageV2MXConfig<false, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK,
                        PipelineStages, ElementO, false, PackedK,
                        /*PackedV=*/false, false, false>::run(options);
}

inline int sage_v2_mxfp8_wg_q() {
  static const int wg_q = [] {
    const char* s = std::getenv("SAGE_V2_MXFP8_TILE");
    if (s && std::strcmp(s, "256m") == 0) return 2560;
    if (s && std::strcmp(s, "512d64") == 0) return 512;
    if (s && std::strcmp(s, "256") == 0) return 256;
    if (s && std::strcmp(s, "128") == 0) return 128;
    return -128;
  }();
  return wg_q;
}

inline constexpr bool kSageV2PackedK = kKRaw && kProbeSoftmax;

inline bool sage_v2_mxfp8_pack_k(int head_dim, bool causal, bool mapped) {
  return kSageV2PackedK && head_dim == 128 && !causal && !mapped &&
         sage_v2_mxfp8_wg_q() == -128;
}

inline constexpr bool kSageV2PackedV = kKRaw && kProbeSoftmax;

inline bool sage_v2_mxfp8_pack_v(int head_dim, bool causal, bool mapped) {
  return kSageV2PackedV && head_dim == 128 && !causal && !mapped &&
         sage_v2_mxfp8_wg_q() == -128;
}

inline bool sage_v2_mxfp8_interleave_pv(int head_dim, bool causal,
                                        bool mapped, bool bf16_scores) {
  return bf16_scores && sage_ka_detail::kInterleavePVCapable &&
         head_dim == 128 && !causal && !mapped && sage_v2_mxfp8_wg_q() == -128;
}

template <typename ElementO = cutlass::bfloat16_t>
inline int launch_sage_mxfp8_kernel_128(V2Options const& options) {
  if (sage_v2_mxfp8_wg_q() == 2560) {
    // Same isolation as the FP8 case: Q tile 256, default QK/PV geometry.
    return launch_sage_mx_tiled<ElementO, Shape<_256, _64, _128>, Shape<_256, _64, _64>,
                                Shape<_256, _128>, Layout<Shape<_32, _1, _1>>>(options);
  }
  if (sage_v2_mxfp8_wg_q() == -128) {
    // Keep the PV geometry fixed and cover the full head dimension in one QK
    // tile. This removes the second Q/K fragment and scale-copy iteration.
    if constexpr (kSageV2PackedK && kSageV2PackedV) {
      if (options.packed_k && options.packed_v)
        return launch_sage_mx_tiled<ElementO, Shape<_512, _64, _128>,
                                    Shape<_512, _64, _64>, Shape<_512, _128>,
                                    Layout<Shape<_32, _1, _1>>,
                                    sage_ka_detail::kInterleavePV, true, true>(
            options);
      if (options.packed_k)
        return launch_sage_mx_tiled<ElementO, Shape<_512, _64, _128>,
                                    Shape<_512, _64, _64>, Shape<_512, _128>,
                                    Layout<Shape<_32, _1, _1>>,
                                    sage_ka_detail::kInterleavePV, true>(
            options);
      if (options.packed_v)
        return launch_sage_mx_tiled<ElementO, Shape<_512, _64, _128>,
                                    Shape<_512, _64, _64>, Shape<_512, _128>,
                                    Layout<Shape<_32, _1, _1>>,
                                    sage_ka_detail::kInterleavePV, false, true>(
            options);
    } else if constexpr (kSageV2PackedK) {
      if (options.packed_k)
        return launch_sage_mx_tiled<ElementO, Shape<_512, _64, _128>,
                                    Shape<_512, _64, _64>, Shape<_512, _128>,
                                    Layout<Shape<_32, _1, _1>>,
                                    sage_ka_detail::kInterleavePV, true>(
            options);
    } else if constexpr (kSageV2PackedV) {
      if (options.packed_v)
        return launch_sage_mx_tiled<ElementO, Shape<_512, _64, _128>,
                                    Shape<_512, _64, _64>, Shape<_512, _128>,
                                    Layout<Shape<_32, _1, _1>>,
                                    sage_ka_detail::kInterleavePV, false, true>(
            options);
    }
    return launch_sage_mx_tiled<ElementO, Shape<_512, _64, _128>,
                                Shape<_512, _64, _64>, Shape<_512, _128>,
                                Layout<Shape<_32, _1, _1>>,
                                sage_ka_detail::kInterleavePV>(options);
  }
  // 512-wide Q tile (32 subgroups) matches the upstream 06_xe_fmha_fwd_mxfp.cpp
  // config; narrower tiles were occupancy experiments.
  return launch_sage_mx_tiled<ElementO, Shape<_512, _64, _64>, Shape<_512, _64, _64>,
                              Shape<_512, _128>, Layout<Shape<_32, _1, _1>>>(options);
}

template <typename ElementO = cutlass::bfloat16_t>
inline int launch_sage_mxfp8_kernel_64(V2Options const& options) {
  constexpr int PipelineStages = 2;
  using ShapeQK = Shape<_128, _64, _32>;
  using ShapePV = Shape<_128, _32, _64>;
  using ShapeOut = Shape<_128, _64>;
  using SubgroupLayoutQK = Layout<Shape<_8, _1, _1>>;
  return options.is_causal
      ? SageV2MXConfig<true, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK,
                       PipelineStages, ElementO>::run(options)
      : SageV2MXConfig<false, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK,
                       PipelineStages, ElementO>::run(options);
}

// head_dim = 256, MXFP8. Same accumulator-pressure argument as the FP8 section
// above: SGTileQ must drop to 8, so the Q tile is 256 (not the 512 the
// head_dim=128 kernel uses) for the same 32 subgroups.
template <typename ElementO = cutlass::bfloat16_t>
inline int launch_sage_mxfp8_kernel_256(V2Options const& options) {
  switch (sage_v2_d256_tile()) {
    case 1:
      return launch_sage_mx_tiled<ElementO, Shape<_128, _64, _128>,
                                  Shape<_128, _64, _64>, Shape<_128, _256>,
                                  Layout<Shape<_16, _1, _1>>>(options);
    case 2:
      return launch_sage_mx_tiled<ElementO, Shape<_256, _64, _64>,
                                  Shape<_256, _64, _64>, Shape<_256, _256>,
                                  Layout<Shape<_32, _1, _1>>>(options);
    case 3:
      return launch_sage_mx_tiled<ElementO, Shape<_128, _64, _64>,
                                  Shape<_128, _64, _64>, Shape<_128, _256>,
                                  Layout<Shape<_16, _1, _1>>>(options);
    case 4:
      return launch_sage_mx_tiled<ElementO, Shape<_256, _64, _128>,
                                  Shape<_256, _128, _64>, Shape<_256, _256>,
                                  Layout<Shape<_32, _1, _1>>>(options);
    case 6:
      return launch_sage_mx_tiled<ElementO, Shape<_256, _32, _128>,
                                  Shape<_256, _64, _32>, Shape<_256, _256>,
                                  Layout<Shape<_32, _1, _1>>>(options);
    case 7:
      return launch_sage_mx_tiled<ElementO, Shape<_64, _64, _128>,
                                  Shape<_64, _64, _64>, Shape<_64, _256>,
                                  Layout<Shape<_8, _1, _1>>>(options);
    case 9:  // QK K=256 -> DTiles=1; MX atom K=64 so kAtomsPerD=4, preload_k ON
      return launch_sage_mx_tiled<ElementO, Shape<_256, _64, _256>,
                                  Shape<_256, _64, _64>, Shape<_256, _256>,
                                  Layout<Shape<_32, _1, _1>>>(options);
    case 10:
      return launch_sage_mx_tiled<ElementO, Shape<_256, _32, _256>,
                                  Shape<_256, _64, _32>, Shape<_256, _256>,
                                  Layout<Shape<_32, _1, _1>>>(options);
    case 11:
      return launch_sage_mx_tiled<ElementO, Shape<_256, _64, _128>,
                                  Shape<_256, _64, _64>, Shape<_256, _256>,
                                  Layout<Shape<_32, _1, _1>>>(options);
    case 512:
      return launch_sage_mx_tiled<ElementO, Shape<_512, _64, _128>,
                                  Shape<_512, _64, _64>, Shape<_512, _256>,
                                  Layout<Shape<_32, _1, _1>>>(options);
    default:
      return launch_sage_mx_tiled<ElementO, Shape<_256, _64, _128>,
                                  Shape<_256, _128, _64>, Shape<_256, _256>,
                                  Layout<Shape<_32, _1, _1>>>(options);
  }
}


}  // namespace sageattn::detail
