/***************************************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * MoE router GEMM, BF16x2 variant, built on the DualGemm infrastructure from
 * sycl-tla.
 *
 * Emulates FP32-precision GEMM using two BF16 DPAS operations:
 *   result = X * W_high + (X * W_low) * scale
 *
 * where W_high and W_low are BF16 decompositions of an FP32 weight matrix W.
 **************************************************************************************************/
#pragma once

#include <torch/all.h>
#include "utils.h"
#include "../register_policy.h"
#include "../sycl_launch.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>

#include <cute/tensor.hpp>
#include <cute/util/compat.hpp>
#include <sycl/sycl.hpp>

#include "cutlass/cutlass.h"
#include "cutlass/kernel_hardware_info.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/epilogue/dispatch_policy.hpp"
#include "cutlass/epilogue/collective/default_epilogue.hpp"
#include "cutlass/epilogue/fusion/xe_callbacks.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/util/packed_stride.hpp"

// DualGemm infrastructure from applications/
#include "dual_gemm/kernel/xe_dual_gemm.hpp"
#include "dual_gemm/collective/xe_dual_gemm_mma.hpp"
#include "dual_gemm/collective/xe_dual_gemm_epilogue.hpp"

// Local epilogue
#include "bf16x2_epilogue.hpp"

#pragma clang diagnostic ignored "-Wpass-failed"

namespace router_gemm_kernel {
using namespace cute;

// Tile policy. BLK_M picks the M-tile: 32 for decode, 64 for small-batch
// prefill, 128 for prefill. The MMA thread layout along M is BLK_M / 16.
// Stages is the prefetch distance in K-tiles.
template <int BLK_M, int Stages = 2>
struct policy {
  using TileShape = Shape<Int<BLK_M>, _64, _64>;
  using TiledMma = typename TiledMMAHelper<
      MMA_Atom<XE_8x16x16_F32BF16BF16F32_TT>,
      Layout<TileShape>,
      Layout<Shape<Int<BLK_M / 16>, _2, _1>, Stride<_2, _1, _0>>>::TiledMMA;
  static constexpr int PipelineStages = Stages;
};

// Kernel type assembly
template <class Policy>
struct DualGemmKernelType {
  using ElementA = bfloat16_t;
  using ElementB = bfloat16_t;
  using ElementAccumulator = float;
  using ElementOutput = float;

  using LayoutA = cutlass::layout::RowMajor;
  using LayoutB = cutlass::layout::RowMajor;
  using LayoutC = cutlass::layout::RowMajor;
  using LayoutD = cutlass::layout::RowMajor;

  using StrideA = cutlass::gemm::TagToStrideA_t<LayoutA>;
  using StrideB = cutlass::gemm::TagToStrideB_t<LayoutB>;
  using StrideC = cutlass::gemm::TagToStrideC_t<LayoutC>;
  using StrideD = cutlass::gemm::TagToStrideC_t<LayoutD>;

  using TileShape = typename Policy::TileShape;
  using TiledMma = typename Policy::TiledMma;
  static constexpr int PipelineStages = Policy::PipelineStages;

  // 32-row A atoms do not compile: make_fragment_layout() needs the load atom's
  // rows to tile the MMA atom's A fragment, and XE_8x16x16 has M=8.
  using GmemTiledCopyA = XE_2D_U16x16x32_LD_N;
  using GmemTiledCopyB = XE_2D_U16x32x32_LD_V;

  using GEMMDispatchPolicy =
      cutlass::gemm::MainloopIntelXeXMX16<PipelineStages>;
  using EpilogueDispatchPolicy = cutlass::epilogue::IntelXeXMX16;

  // Individual epilogues (pass-through, do NOT write output)
  using EpilogueOp = cutlass::epilogue::fusion::LinCombEltAct<
      cutlass::epilogue::thread::Identity,
      ElementOutput,
      float,
      ElementAccumulator,
      ElementAccumulator,
      cutlass::FloatRoundStyle::round_to_nearest>;

  using FusionCallBacks = cutlass::epilogue::fusion::FusionCallbacks<
      EpilogueDispatchPolicy,
      EpilogueOp,
      TileShape,
      decltype(tile_shape(TiledMma()))>;

  static constexpr bool WriteEpilogueOutput = false;

  using CollectiveEpilogue = cutlass::epilogue::collective::DualGemmEpilogue<
      EpilogueDispatchPolicy,
      TileShape,
      ElementAccumulator,
      StrideC,
      ElementOutput,
      StrideD,
      FusionCallBacks,
      XE_2D_U32x8x16_LD_N,
      XE_2D_U32x8x16_ST_N,
      WriteEpilogueOutput>;

  // BF16x2 combining epilogue: D = acc_high + acc_low * scale
  using CollectiveBF16x2Epilogue =
      cutlass::epilogue::collective::BF16x2Epilogue<
          EpilogueDispatchPolicy,
          TileShape,
          void,  // No source C
          StrideC,
          ElementOutput,
          StrideD,
          void,  // No load op
          XE_2D_U32x8x16_ST_N>;

  // Mainloop: shared A, dual B (W_high, W_low)
  using CollectiveMainloop = cutlass::gemm::collective::DualGemmMma<
      GEMMDispatchPolicy,
      TileShape,
      ElementA,
      StrideA,
      ElementB,
      StrideB,
      TiledMma,
      GmemTiledCopyA,
      GmemTiledCopyB>;

  // Full kernel
  using GemmKernel = cutlass::gemm::kernel::DualGemm<
      Shape<int, int, int, int>,
      CollectiveMainloop,
      CollectiveEpilogue,
      CollectiveEpilogue,
      CollectiveBF16x2Epilogue>;
};

template <class Policy>
class RouterGemmBF16x2KernelName;

template <class Policy>
void launch_router_gemm_bf16x2(
    sycl::queue& queue,
    const bfloat16_t* A,       // [M, K]
    const bfloat16_t* B_high,  // [K, N]
    const bfloat16_t* B_low,   // [K, N]
    float* D,                  // [M, N] (or [splits, M, N] when splits > 1)
    int M,
    int N,
    int K,
    float scale,
    int splits = 1) {
  using Kernel = typename DualGemmKernelType<Policy>::GemmKernel;
  using StrideA = typename DualGemmKernelType<Policy>::StrideA;
  using StrideB = typename DualGemmKernelType<Policy>::StrideB;
  using StrideD = typename DualGemmKernelType<Policy>::StrideD;

  const int Kp = K / splits;

  // A [M, K] as (M, Kp, L): row stride = K, L step advances Kp along K.
  StrideA stride_A;
  cute::get<0>(stride_A) = static_cast<int64_t>(K);
  cute::get<2>(stride_A) = static_cast<int64_t>(Kp);

  // B [K, N] as (N, Kp, L): N contiguous, K stride = N, L step = Kp * N.
  StrideB stride_B;
  cute::get<1>(stride_B) = static_cast<int64_t>(N);
  cute::get<2>(stride_B) = static_cast<int64_t>(Kp) * N;

  // D [L, M, N] as (M, N, L): N contiguous, M stride = N, L step = M * N.
  StrideD stride_D;
  cute::get<0>(stride_D) = static_cast<int64_t>(N);
  cute::get<2>(stride_D) = static_cast<int64_t>(M) * N;

  using EpilogueArguments = typename Kernel::EpilogueArguments0;
  EpilogueArguments epilogue_args0{
      {1.0f, 0.0f}, nullptr, stride_D, nullptr, stride_D};
  EpilogueArguments epilogue_args1{
      {1.0f, 0.0f}, nullptr, stride_D, nullptr, stride_D};

  using BF16x2EpilogueArguments =
      typename Kernel::DualGemmElemActEpilogueArguments;
  BF16x2EpilogueArguments bf16x2_args{D, stride_D, scale};

  cutlass::KernelHardwareInfo hw_info;
  hw_info.sm_count = query_sm_count(queue);

  const auto mode = (splits > 1) ? cutlass::gemm::GemmUniversalMode::kBatched
                                 : cutlass::gemm::GemmUniversalMode::kGemm;

  typename Kernel::Arguments arguments{
      mode,
      {M, N, Kp, splits},
      {A, stride_A, B_high, stride_B, B_low, stride_B},
      epilogue_args0,
      epilogue_args1,
      bf16x2_args,
      hw_info};

  TORCH_CHECK(
      Kernel::can_implement(arguments),
      "router_gemm_bf16x2: problem size not supported by kernel. "
      "M=",
      M,
      " N=",
      N,
      " K=",
      K,
      " splits=",
      splits);

  size_t workspace_size = Kernel::get_workspace_size(arguments);
  TORCH_CHECK(
      workspace_size == 0, "router_gemm_bf16x2: unexpected workspace requirement");

  typename Kernel::Params params =
      Kernel::to_underlying_arguments(arguments, nullptr);

  dim3 block = Kernel::get_block_shape();
  dim3 grid = Kernel::get_grid_shape(params);

  sycl::range<3> local(1, 1, block.x);
  sycl::range<3> global(grid.z, grid.y, grid.x);

  namespace syclex = sycl::ext::oneapi::experimental;

  struct RouterGemmKernel {
    typename Kernel::Params params;

    auto get(syclex::properties_tag) const {
      return syclex::properties{
          syclex::sub_group_size<Kernel::DispatchPolicy::SubgroupSize>,
          DEEPKLOX_GRF_PROP(256)};
    }

    void operator()(sycl::nd_item<3>) const {
          // SharedStorageSize is 0 for DualGemm
          char* smem_buf = nullptr;
          Kernel kernel_op;
          kernel_op(params, smem_buf);
    }
  };
  deepklox::nd_launch<RouterGemmBF16x2KernelName<Policy>>(
      queue, sycl::nd_range<3>{global * local, local},
      RouterGemmKernel{params});
}

// Split-K partial reduction. Latency-bound, so the work-group is kept narrow:
// a wide one collapses to a single core whenever M*N is small, as in decode.
template <int kSplits>
class ReduceSplitsKernelName;
class ReduceSplitsDynKernelName;

// Loads are hoisted ahead of the summation so they are all in flight at once;
// the left-to-right order is kept so the result is bit-identical.
template <int kSplits>
inline void launch_reduce_splits_static(
    sycl::queue& queue,
    const float* partials,  // [splits, M, N]
    float* D,               // [M, N]
    int64_t mn) {
  constexpr int kWg = 32;
  const int64_t n_groups = (mn + kWg - 1) / kWg;

  struct Kernel {
    const float* partials;
    float* D;
    int64_t mn;

    void operator()(sycl::nd_item<1> item) const {
      const int64_t idx = static_cast<int64_t>(item.get_global_linear_id());
      if (idx >= mn) {
        return;
      }
      const float* p = partials + idx;
      float v[kSplits];
#pragma unroll
      for (int s = 0; s < kSplits; ++s) {
        v[s] = p[static_cast<int64_t>(s) * mn];
      }
      float acc = 0.0f;
#pragma unroll
      for (int s = 0; s < kSplits; ++s) {
        acc += v[s];
      }
      D[idx] = acc;
    }
  };
  deepklox::nd_launch<ReduceSplitsKernelName<kSplits>>(
      queue,
      sycl::nd_range<1>{
          sycl::range<1>(static_cast<size_t>(n_groups) * kWg),
          sycl::range<1>(kWg)},
      Kernel{partials, D, mn});
}

inline void launch_reduce_splits_dynamic(
    sycl::queue& queue,
    const float* partials,
    float* D,
    int splits,
    int64_t mn) {
  constexpr int kWg = 32;
  const int64_t n_groups = (mn + kWg - 1) / kWg;

  struct Kernel {
    const float* partials;
    float* D;
    int splits;
    int64_t mn;

    void operator()(sycl::nd_item<1> item) const {
      const int64_t idx = static_cast<int64_t>(item.get_global_linear_id());
      if (idx >= mn) {
        return;
      }
      const float* p = partials + idx;
      float acc = 0.0f;
      for (int s = 0; s < splits; ++s) {
        acc += p[static_cast<int64_t>(s) * mn];
      }
      D[idx] = acc;
    }
  };
  deepklox::nd_launch<ReduceSplitsDynKernelName>(
      queue,
      sycl::nd_range<1>{
          sycl::range<1>(static_cast<size_t>(n_groups) * kWg),
          sycl::range<1>(kWg)},
      Kernel{partials, D, splits, mn});
}

inline void launch_reduce_splits(
    sycl::queue& queue,
    const float* partials,  // [splits, M, N]
    float* D,               // [M, N]
    int splits,
    int M,
    int N) {
  const int64_t mn = static_cast<int64_t>(M) * N;
  switch (splits) {
    case 2:
      return launch_reduce_splits_static<2>(queue, partials, D, mn);
    case 3:
      return launch_reduce_splits_static<3>(queue, partials, D, mn);
    case 4:
      return launch_reduce_splits_static<4>(queue, partials, D, mn);
    case 6:
      return launch_reduce_splits_static<6>(queue, partials, D, mn);
    case 8:
      return launch_reduce_splits_static<8>(queue, partials, D, mn);
    case 12:
      return launch_reduce_splits_static<12>(queue, partials, D, mn);
    case 16:
      return launch_reduce_splits_static<16>(queue, partials, D, mn);
    case 24:
      return launch_reduce_splits_static<24>(queue, partials, D, mn);
    case 32:
      return launch_reduce_splits_static<32>(queue, partials, D, mn);
    case 48:
      return launch_reduce_splits_static<48>(queue, partials, D, mn);
    default:
      return launch_reduce_splits_dynamic(queue, partials, D, splits, mn);
  }
}

// Split-K factor selection
inline bool valid_split(int K, int s) {
  return s >= 1 && K % s == 0 && (K / s) % 64 == 0;
}

// Tuning overrides (0 = heuristic): DEEPKLOX_ROUTER_GEMM_SPLITS applies to the
// split-K paths, DEEPKLOX_ROUTER_GEMM_STAGES to the decode path.
inline int env_int(const char* name) {
  const char* v = std::getenv(name);
  return v ? std::atoi(v) : 0;
}

// Decode split-K factor: the first split that fills the machine. Going wider
// does not help; the kernel is bandwidth-bound, not load-parallelism-bound.
inline int choose_splits_fill(int base_wgs, int K, int n_cores) {
  int splits = 1;
  int fill_wgs = base_wgs;
  for (int s = 2; base_wgs * s <= 2 * n_cores; ++s) {
    if (K % s != 0 || (K / s) % 64 != 0) {
      continue;
    }
    const int wgs = base_wgs * s;
    if (wgs >= n_cores) {  // first split that fully occupies -> take it
      splits = s;
      break;
    }
    if (wgs > fill_wgs) {  // otherwise keep the most-filling split
      splits = s;
      fill_wgs = wgs;
    }
  }
  return splits;
}

inline int choose_splits_net(int base_wgs, int K, int n_cores) {
  int splits = 1;
  int best_net = 0;  // net for splits == 1
  for (int s = 2; base_wgs * s <= 2 * n_cores; ++s) {
    if (K % s != 0 || (K / s) % 64 != 0) {
      continue;
    }
    const int wgs = base_wgs * s;
    const int gain = (wgs < n_cores ? wgs : n_cores) - base_wgs;
    const int waste = (wgs > n_cores) ? (wgs - n_cores) : 0;
    const int net = gain - waste;
    if (net > best_net) {
      best_net = net;
      splits = s;
    }
  }
  return splits;
}

// Decode GEMV path. At small M the tiled XMX path carries a tile scheduler, 2D
// block descriptors, a prefetch prologue, a split-K workspace and a second
// reduce kernel for a handful of real rows. This streams B once, broadcasts A,
// accumulates in registers, folds through SLM and finishes with one global
// atomic per column. B rows are N-contiguous, so lane l taking columns
// [l*CPL, l*CPL+CPL) makes each k step one coalesced row read per B matrix.

constexpr int kGemvSg = 16;       // subgroup size
constexpr int kGemvSgPerWg = 16;  // subgroups folded through SLM per group
constexpr int kGemvWgItems = kGemvSg * kGemvSgPerWg;

template <int ColsPerLane, int BlkM>
class RouterGemmGemvKernelName;

// sycl::vec, not a struct wrapping an array: only this form reliably lowers to
// a single vector load. ext_vector_type is Clang-only.
template <int W>
using GemvU16Vec = sycl::vec<uint16_t, W>;

inline float gemv_bf16_to_f32(uint16_t raw) {
  return sycl::bit_cast<float>(static_cast<uint32_t>(raw) << 16);
}

// ColsPerLane * 16 columns per subgroup; BlkM is M rounded up to a power of two
// so the accumulator indices stay compile-time. D must be zeroed by the caller.
template <int ColsPerLane, int BlkM>
struct RouterGemmGemvKernel {
  static constexpr int kChunk = kGemvSg * ColsPerLane;

  const uint16_t* a;
  const uint16_t* b_high;
  const uint16_t* b_low;
  float* d;
  int m;
  int n;
  int k;
  int n_chunks;
  int k_per_slice;
  float scale;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    namespace syclex = sycl::ext::oneapi::experimental;
    return syclex::properties{
        syclex::sub_group_size<kGemvSg>,
        syclex::work_group_scratch_size(
            kGemvSgPerWg * kChunk * sizeof(float))};
  }

  void operator()(sycl::nd_item<1> item) const {
    float* slm = deepklox::scratch_ptr<float>();
    const int tid = static_cast<int>(item.get_local_linear_id());
    const int wg = static_cast<int>(item.get_group_linear_id());
    const int lane = tid % kGemvSg;
    const int sg_in_wg = tid / kGemvSg;
    const int n_chunk = wg % n_chunks;
    const int k_group = wg / n_chunks;

    const int col0 = n_chunk * kChunk + lane * ColsPerLane;
    const int slice = k_group * kGemvSgPerWg + sg_in_wg;
    const int k_begin = slice * k_per_slice;
    const int k_stop = k_begin + k_per_slice;
    const int k_end = k_stop < k ? k_stop : k;

    const uint16_t* a_row[BlkM];
#pragma unroll
    for (int r = 0; r < BlkM; ++r) {
      a_row[r] = a + static_cast<size_t>(r < m ? r : 0) * k;
    }

    float acc[BlkM][ColsPerLane];
#pragma unroll
    for (int r = 0; r < BlkM; ++r) {
#pragma unroll
      for (int j = 0; j < ColsPerLane; ++j) {
        acc[r][j] = 0.0f;
      }
    }

    for (int kk = k_begin; kk < k_end; ++kk) {
      const size_t off = static_cast<size_t>(kk) * n + col0;
      const auto vh =
          *reinterpret_cast<const GemvU16Vec<ColsPerLane>*>(b_high + off);
      const auto vl =
          *reinterpret_cast<const GemvU16Vec<ColsPerLane>*>(b_low + off);

      // The reconstructed fp32 weight is shared by every row of A.
      float w[ColsPerLane];
#pragma unroll
      for (int j = 0; j < ColsPerLane; ++j) {
        w[j] = gemv_bf16_to_f32(vh[j]) + scale * gemv_bf16_to_f32(vl[j]);
      }
#pragma unroll
      for (int r = 0; r < BlkM; ++r) {
        const float av = gemv_bf16_to_f32(a_row[r][kk]);
#pragma unroll
        for (int j = 0; j < ColsPerLane; ++j) {
          acc[r][j] += av * w[j];
        }
      }
    }

    // One row at a time keeps SLM usage independent of BlkM.
    for (int r = 0; r < BlkM; ++r) {
      if (r > 0) {
        sycl::group_barrier(item.get_group());
      }
#pragma unroll
      for (int j = 0; j < ColsPerLane; ++j) {
        slm[sg_in_wg * kChunk + lane * ColsPerLane + j] = acc[r][j];
      }
      sycl::group_barrier(item.get_group());

      if (tid < kChunk && r < m) {
        float sum = 0.0f;
#pragma unroll
        for (int u = 0; u < kGemvSgPerWg; ++u) {
          sum += slm[u * kChunk + tid];
        }
        sycl::atomic_ref<
            float,
            sycl::memory_order::relaxed,
            sycl::memory_scope::device,
            sycl::access::address_space::global_space>
            ref(d[static_cast<size_t>(r) * n + n_chunk * kChunk + tid]);
        ref += sum;
      }
    }
  }
};

template <int ColsPerLane, int BlkM>
void launch_router_gemm_gemv(
    sycl::queue& queue,
    const bfloat16_t* A,
    const bfloat16_t* B_high,
    const bfloat16_t* B_low,
    float* D,
    int M,
    int N,
    int K,
    float scale,
    int k_groups) {
  using Kernel = RouterGemmGemvKernel<ColsPerLane, BlkM>;
  const int n_chunks = N / Kernel::kChunk;
  const int k_slices = k_groups * kGemvSgPerWg;
  const int k_per_slice = (K + k_slices - 1) / k_slices;
  const auto n_wgs = static_cast<size_t>(n_chunks) * k_groups;

  deepklox::nd_launch<RouterGemmGemvKernelName<ColsPerLane, BlkM>>(
      queue, sycl::nd_range<1>{n_wgs * kGemvWgItems, kGemvWgItems},
      Kernel{reinterpret_cast<const uint16_t*>(A),
             reinterpret_cast<const uint16_t*>(B_high),
             reinterpret_cast<const uint16_t*>(B_low),
             D, M, N, K, n_chunks, k_per_slice, scale});
}

// Widest lane tile that divides N; 0 means the GEMV path declines this N.
inline int gemv_cols_per_lane(int N) {
  // 4 is deliberately not offered: it only applies when N is a multiple of 64
  // but not 128, which leaves too few column groups to cover the K stream.
  for (int cpl : {16, 8}) {
    if (N % (kGemvSg * cpl) == 0) {
      return cpl;
    }
  }
  return 0;
}

// Scaling is near-linear until the subgroups saturate DRAM; by_depth keeps
// each k slice long enough to amortize the prologue.
inline int choose_gemv_k_groups(int n_chunks, int K, int n_cores) {
  static const int per_core_override =
      env_int("DEEPKLOX_ROUTER_GEMM_GEMV_SGS_PER_CORE");
  const int per_core = per_core_override > 0 ? per_core_override : 32;
  const int target_sgs = n_cores * per_core;
  const int by_target =
      std::max(1, target_sgs / std::max(1, n_chunks * kGemvSgPerWg));
  const int by_depth = std::max(1, K / (4 * kGemvSgPerWg));
  return std::min(by_target, by_depth);
}

inline bool launch_gemv_dispatch(
    sycl::queue& queue,
    const bfloat16_t* A,
    const bfloat16_t* B_high,
    const bfloat16_t* B_low,
    float* D,
    int M,
    int N,
    int K,
    float scale,
    int n_cores) {
  const int cpl = gemv_cols_per_lane(N);
  if (cpl == 0) {
    return false;
  }
  // N % (kGemvSg * cpl) keeps every element offset a multiple of cpl, so only
  // the base can break the alignment GemvU16Vec<cpl> needs.
  const auto vec_bytes = sizeof(uint16_t) * static_cast<size_t>(cpl);
  if (reinterpret_cast<uintptr_t>(B_high) % vec_bytes != 0 ||
      reinterpret_cast<uintptr_t>(B_low) % vec_bytes != 0) {
    return false;
  }
  const int k_groups =
      choose_gemv_k_groups(N / (kGemvSg * cpl), K, n_cores);

  // Round M up to a power of two so BlkM stays a compile-time constant.
  int blk_m = 1;
  while (blk_m < M) {
    blk_m *= 2;
  }

#define DEEPKLOX_GEMV_CASE(CPL, BLKM)                      \
  if (cpl == (CPL) && blk_m == (BLKM)) {                   \
    launch_router_gemm_gemv<(CPL), (BLKM)>(                \
        queue, A, B_high, B_low, D, M, N, K, scale, k_groups); \
    return true;                                           \
  }
  DEEPKLOX_GEMV_CASE(16, 1)
  DEEPKLOX_GEMV_CASE(16, 2)
  DEEPKLOX_GEMV_CASE(16, 4)
  DEEPKLOX_GEMV_CASE(16, 8)
  DEEPKLOX_GEMV_CASE(8, 1)
  DEEPKLOX_GEMV_CASE(8, 2)
  DEEPKLOX_GEMV_CASE(8, 4)
  DEEPKLOX_GEMV_CASE(8, 8)
#undef DEEPKLOX_GEMV_CASE
  return false;
}

// Launch a policy with a given Split-K factor (splits == 1 -> single kernel)
template <class Policy>
inline void launch_with_splitk(
    sycl::queue& queue,
    const at::Tensor& D,
    const bfloat16_t* ptr_A,
    const bfloat16_t* ptr_B_high,
    const bfloat16_t* ptr_B_low,
    float* ptr_D,
    int M,
    int N,
    int K,
    float scale_f,
    int splits) {
  if (splits > 1) {
    auto D_ws = at::empty({splits, M, N}, D.options());
    float* ptr_D_ws = reinterpret_cast<float*>(D_ws.data_ptr());
    launch_router_gemm_bf16x2<Policy>(
        queue,
        ptr_A,
        ptr_B_high,
        ptr_B_low,
        ptr_D_ws,
        M,
        N,
        K,
        scale_f,
        splits);
    launch_reduce_splits(queue, ptr_D_ws, ptr_D, splits, M, N);
  } else {
    launch_router_gemm_bf16x2<Policy>(
        queue, ptr_A, ptr_B_high, ptr_B_low, ptr_D, M, N, K, scale_f);
  }
}

// Top-level dispatch (selects tile policy based on M)
inline at::Tensor router_gemm_bf16x2_impl(
    at::Tensor& A,       // [M, K] bf16
    at::Tensor& B_high,  // [K, N] bf16 (transposed weight)
    at::Tensor& B_low,   // [K, N] bf16 (transposed weight)
    double scale) {
  auto check_operand = [](const at::Tensor& t, const char* name) {
    TORCH_CHECK(t.dim() == 2, name, " must be 2D");
    TORCH_CHECK(t.dtype() == at::kBFloat16, name, " must be BF16");
    TORCH_CHECK(t.is_xpu(), name, " must be on XPU");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(
        reinterpret_cast<uintptr_t>(t.data_ptr()) % 4 == 0,
        name,
        " must be 4-byte aligned");
  };
  check_operand(A, "A");
  check_operand(B_high, "B_high");
  check_operand(B_low, "B_low");
  TORCH_CHECK(
      A.device() == B_high.device() && A.device() == B_low.device(),
      "A, B_high, and B_low must be on the same XPU device");

  int M = A.size(0);
  int K = A.size(1);
  int N = B_high.size(1);

  TORCH_CHECK(B_high.size(0) == K, "B_high.size(0) must match A.size(1) (K)");
  TORCH_CHECK(B_low.size(0) == K, "B_low.size(0) must match A.size(1) (K)");
  TORCH_CHECK(
      B_low.size(1) == N, "B_low.size(1) must match B_high.size(1) (N)");
  TORCH_CHECK(N % 4 == 0, "N must be divisible by 4");

  auto& queue = at::xpu::getCurrentXPUStream(A.device().index()).queue();
  int n_cores = query_sm_count(queue);
  if (n_cores < 1) {
    n_cores = 1;
  }

  static const int splits_override = env_int("DEEPKLOX_ROUTER_GEMM_SPLITS");
  static const int stages_override = env_int("DEEPKLOX_ROUTER_GEMM_STAGES");
  TORCH_CHECK(
      splits_override == 0 || valid_split(K, splits_override),
      "DEEPKLOX_ROUTER_GEMM_SPLITS=",
      splits_override,
      " must divide K=",
      K,
      " into multiples of 64");
  TORCH_CHECK(
      stages_override == 0 || stages_override == 2 || stages_override == 4,
      "DEEPKLOX_ROUTER_GEMM_STAGES=",
      stages_override,
      " must be 2 or 4");

  const int fill_threshold = (n_cores + 1) / 2;
  const int grid_n = (N + 63) / 64;
  auto num_wgs = [&](int blk_m) { return ((M + blk_m - 1) / blk_m) * grid_n; };

  const bool decode_regime = num_wgs(128) < fill_threshold &&
      num_wgs(64) < fill_threshold && !(M >= 128 && M % 64 == 0);
  // Larger BlkM loses to the GEMM path: the SLM fold costs one barrier per row
  // and the per-lane accumulator count grows with it.
  static const int gemv_max_m = [] {
    const int v = env_int("DEEPKLOX_ROUTER_GEMM_GEMV_MAX_M");
    return v != 0 ? v : 4;  // negative disables the path
  }();
  const bool want_gemv = decode_regime && gemv_max_m > 0 && M <= gemv_max_m &&
      gemv_cols_per_lane(N) > 0 && splits_override == 0;

  // The GEMV path accumulates with global atomics, so D must start at zero;
  // a fill on the compute queue is cheaper than at::zeros.
  auto D = at::empty({M, N}, A.options().dtype(at::kFloat));

  const bfloat16_t* ptr_A = reinterpret_cast<const bfloat16_t*>(A.data_ptr());
  const bfloat16_t* ptr_B_high =
      reinterpret_cast<const bfloat16_t*>(B_high.data_ptr());
  const bfloat16_t* ptr_B_low =
      reinterpret_cast<const bfloat16_t*>(B_low.data_ptr());
  float* ptr_D = reinterpret_cast<float*>(D.data_ptr());

  if (want_gemv) {
    queue.fill(ptr_D, 0.0f, static_cast<size_t>(M) * N);
  }

  float scale_f = static_cast<float>(scale);

  if (want_gemv &&
      launch_gemv_dispatch(
          queue,
          ptr_A,
          ptr_B_high,
          ptr_B_low,
          ptr_D,
          M,
          N,
          K,
          scale_f,
          n_cores)) {
    return D;
  }

  auto pick_splits = [&](int heuristic) {
    return splits_override > 0 ? splits_override : heuristic;
  };

  auto launch = [&](auto policy_tag, int splits) {
    launch_with_splitk<decltype(policy_tag)>(
        queue,
        D,
        ptr_A,
        ptr_B_high,
        ptr_B_low,
        ptr_D,
        M,
        N,
        K,
        scale_f,
        splits);
  };

  if (num_wgs(128) >= fill_threshold) {
    // Bound by the A stream: a work-group touches BLK_M rows but only BK*2 B
    // of each against a K*2 B row stride, so each DRAM page yields one burst.
    // Wider BK, wider BLK_N, split-K and clustered A prefetch all lose here.
    launch(policy<128>{}, 1);
  } else if (num_wgs(64) >= fill_threshold || (M >= 128 && M % 64 == 0)) {
    // Mid M (compute-bound): split only when the occupancy gained beats the
    // work-groups that spill into an extra wave.
    launch(
        policy<64>{}, pick_splits(choose_splits_net(num_wgs(64), K, n_cores)));
  } else {
    // Decode (memory-bound small M): split aggressively to put more cores on
    // the weight stream; spilled waves are nearly free at these tiny tiles.
    const int splits = pick_splits(choose_splits_fill(num_wgs(32), K, n_cores));
    const int k_tiles = K / splits / 64;
    // Past 4, extra prefetches evict tiles that have not been consumed yet.
    const int stages =
        stages_override > 0 ? stages_override : (k_tiles >= 3 ? 4 : 2);
    switch (stages) {
      case 2:
        launch(policy<32, 2>{}, splits);
        break;
      case 4:
        launch(policy<32, 4>{}, splits);
        break;
      default:
        TORCH_CHECK(false, "unsupported router_gemm stage count ", stages);
    }
  }

  return D;
}

}  // namespace router_gemm_kernel
