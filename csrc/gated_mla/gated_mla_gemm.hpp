/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
/*! \file
    \brief Gated MLA GEMM kernel for Intel Xe3P (CRI), based on sycl-tla BF16 GEMM.

    Computes, for row-major inputs:

        y = atten_out * sigmoid(x @ weight^T)

    where
        x         : [M, K] bf16  (GEMM A, RowMajor)
        weight    : [N, K] bf16  (GEMM B, ColumnMajor view -> contracts over K, so A @ B^T)
        atten_out : [M, N] bf16  (elementwise gate source, passed as epilogue C)
        y         : [M, N] bf16  (output D)

    The sigmoid + elementwise multiply is fused into the epilogue via an Epilogue Visitor
    Tree (EVT):

        D = multiplies( sigmoid(acc), C )

    The GEMM config is parametrized by the workgroup tile so the same code serves
    Xe3P (bf16 DPAS m8n16k32) and picks a narrow M tile for small-M (decode)
    problems; gated_mla_gemm_run() uses a K tile of 64 and selects the M tile from
    the problem size.
*/

#pragma once

#include <sycl/sycl.hpp>
#include <cute/util/compat.hpp>

#include "../register_policy.h"

#include <cute/tensor.hpp>

#include "cutlass/cutlass.h"
#include "cutlass/functional.h"
#include "cutlass/kernel_hardware_info.h"
#include "cutlass/epilogue/thread/activation.h"

#include "cutlass/epilogue/collective/default_epilogue.hpp"
#include "cutlass/epilogue/collective/xe_epilogue.hpp"
#include "cutlass/epilogue/fusion/xe_callbacks.hpp"
#include "cutlass/gemm/device/gemm_universal.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/collective/collective_mma.hpp"
#include "cutlass/gemm/kernel/tile_scheduler.hpp"
#include "cutlass/gemm/kernel/xe_tile_scheduler_streamk.hpp"

#include "cutlass/util/packed_stride.hpp"

#include <ATen/ATen.h>
#include <c10/xpu/XPUFunctions.h>
#include <c10/xpu/XPUStream.h>

#include "namespace_config.h"

namespace FLASH_NAMESPACE {
namespace gated_mla {

using namespace cute;

// Number of Xe cores on the device a queue targets. Mirrors CUTLASS's
// KernelHardwareInfo::query_device_multiprocessor_count(), but reads the queue's
// own device instead of a syclcompat device index, which need not agree with the
// PyTorch device ordering.
inline int query_sm_count(const sycl::queue& queue) {
  const sycl::device dev = queue.get_device();
  return static_cast<int>(
      dev.get_info<sycl::ext::intel::info::device::gpu_slices>() *
      dev.get_info<sycl::ext::intel::info::device::gpu_subslices_per_slice>());
}

// PyTorch device index of the device a queue targets.
//
// The workspace has to be allocated on the queue's *own* device, so the device is
// derived from the queue rather than taken from the caller or from the ambient
// current device -- the bug this guards against is exactly an implicit device
// assumption. c10 owns one sycl::device per XPU index, so identity comparison is
// exact, and device_count() is small enough for the scan to be free next to a
// GEMM launch.
inline at::DeviceIndex xpu_device_index_of(const sycl::queue& queue) {
  const sycl::device& dev = queue.get_device();
  const at::DeviceIndex count = c10::xpu::device_count();
  for (at::DeviceIndex i = 0; i < count; ++i) {
    if (c10::xpu::get_raw_device(i) == dev) {
      return i;
    }
  }
  TORCH_CHECK(false, "gated_mla_gemm: queue targets a device unknown to PyTorch");
}

// Scratch buffer for the CUTLASS tile-scheduler workspace (Stream-K / Split-K
// barriers and partial accumulators), allocated through the PyTorch caching
// allocator on the device the queue targets.
//
// CUTLASS's cutlass::device_memory::allocation goes through syclcompat, which
// allocates on syclcompat's own *default* device (index 0) and ignores the queue
// the kernel is launched on. Under tensor parallelism rank N>0 runs on device N,
// so its Stream-K barriers would live on device 0; the kernel then spins on
// memory it cannot see and the GPU hangs (UR_RESULT_ERROR_DEVICE_LOST).
//
// at::empty also fixes a second, latent bug for free. CUTLASS's RAII allocation
// released the buffer as soon as the *asynchronous* launch returned, so the
// kernel read freed memory. The XPU caching allocator is stream-ordered: the
// block is bound to the current stream of its device -- the very queue the
// caller passes here -- and can only be handed out again to an allocation on
// that same stream. Since XPU queues are in-order, any such reuse is already
// sequenced after this launch, so returning the tensor to the pool at the end of
// the launch is safe and needs no host-side sync. Reuse across launches is the
// allocator's job rather than a cache of our own.
inline at::Tensor make_workspace(const sycl::queue& queue, size_t size) {
  if (size == 0) {
    return {};
  }
  const at::DeviceIndex device_index = xpu_device_index_of(queue);
  // at::empty binds the block to the device's *current* stream, so the two must
  // be the same queue for the stream ordering above to hold. Every caller builds
  // the queue from getCurrentXPUStream(); check it rather than let a future
  // caller trip over an asynchronous use-after-free.
  TORCH_CHECK(
      c10::xpu::getCurrentXPUStream(device_index).queue() == queue,
      "gated_mla_gemm: queue must be the current XPU stream of its device");
  return at::empty(
      {static_cast<int64_t>(size)},
      at::TensorOptions().dtype(at::kByte).device(at::kXPU, device_index));
}

// GEMM configuration parametrized by the workgroup tile (M, N, K), the subgroup
// layout, and the tile scheduler (data-parallel vs Stream-K / Split-K).
//
// The bf16 DPAS MMA atom XE_DPAS_TT<8, float, bfloat16_t> covers m8 n16 kK per
// instruction, where K is fixed by the compiled sycl-tla submodule (K = 32 on
// Xe3P). KTileSize is the K extent of the workgroup TileShape.
//
// TileM / TileN / SGLayout_ additionally select the workgroup tile shape so that
// small-M problems (e.g. Hy4 decode) use narrow M tiles instead of wasting a full
// 256-row tile. The (TileM, TileN, SGLayout) combinations used below mirror the
// proven Xe policies of the MoE grouped GEMM.
//
// KernelSchedule_ / SchedulerTag_ select the pipeline + tile scheduler:
//   - {KernelXe, void}                     -> data-parallel (one tile per WG).
//   - {KernelXeCooperative, StreamKScheduler} -> Stream-K / Split-K, which splits
//     output tiles along K so decode-shaped problems (few M*N tiles, large K) can
//     fill the machine. Stream-K requires the cooperative pipeline.
template <int TileM, int TileN, int KTileSize, class SGLayout_,
          class KernelSchedule_ = cutlass::gemm::KernelXe, class SchedulerTag_ = void>
struct GatedMlaGemmConfig {
  // Element types.
  using ElementInputA = cutlass::bfloat16_t;   // x
  using ElementInputB = cutlass::bfloat16_t;   // weight
  using ElementC = cutlass::bfloat16_t;        // atten_out (epilogue source)
  using ElementOutput = cutlass::bfloat16_t;   // y
  using ElementAccumulator = float;
  using ElementCompute = float;

  static constexpr cutlass::FloatRoundStyle RoundStyle =
      cutlass::FloatRoundStyle::round_to_nearest;

  // x (A) and the outputs are row-major. weight is stored [N, K] row-major, which
  // is exactly weight^T viewed as a [K, N] ColumnMajor matrix. Declaring B as
  // ColumnMajor therefore makes the GEMM contract over K and produce
  //   acc[m, n] = sum_k x[m, k] * weight[n, k] = x @ weight^T.
  // (A RowMajor B would instead be interpreted as a [K, N] matrix in memory and
  //  yield an incorrect product.) With MainloopXeL1Staged and GmemTiledCopyB=void,
  // the transpose 2D-block load for ColumnMajor B is selected automatically.
  using LayoutA = cutlass::layout::RowMajor;
  using LayoutB = cutlass::layout::ColumnMajor;
  using LayoutC = cutlass::layout::RowMajor;
  using LayoutD = cutlass::layout::RowMajor;

  using GmemTiledCopyA = void;
  using GmemTiledCopyB = void;

  // Workgroup-level tile. M/N are selected per problem size; the K extent is
  // architecture-dependent (see above).
  using TileShape = Shape<cute::Int<TileM>, cute::Int<TileN>, cute::Int<KTileSize>>;

  using TiledMma = typename TiledMMAHelper<
      MMA_Atom<XE_DPAS_TT<8, float, cute::bfloat16_t>>,
      Layout<TileShape>,
      SGLayout_>::TiledMMA;

  static constexpr int PipelineStages = 2;
  using GEMMDispatchPolicy =
      cutlass::gemm::MainloopXeL1Staged<PipelineStages, KernelSchedule_>;
  using EpilogueDispatchPolicy = cutlass::epilogue::IntelXeGeneric;

  // Epilogue Visitor Tree:  D = sigmoid(acc) * C
  //   inner  = sigmoid(acc)
  //   outer  = multiplies(inner, C)
  using EVTSigmoidAcc = cutlass::epilogue::fusion::Sm90EVT<
      cutlass::epilogue::fusion::Sm90Compute<
          cutlass::epilogue::thread::Sigmoid, ElementCompute, ElementCompute, RoundStyle>,
      cutlass::epilogue::fusion::Sm90AccFetch>;

  using FusionCallbacks = cutlass::epilogue::fusion::Sm90EVT<
      cutlass::epilogue::fusion::Sm90Compute<
          cutlass::multiplies, ElementOutput, ElementCompute, RoundStyle>,
      EVTSigmoidAcc,
      cutlass::epilogue::fusion::Sm90SrcFetch<ElementC>>;

  using CollectiveEpilogue = cutlass::epilogue::collective::CollectiveEpilogue<
      EpilogueDispatchPolicy,
      TileShape,
      void,
      ElementC,
      cutlass::gemm::TagToStrideC_t<LayoutC>,
      ElementOutput,
      cutlass::gemm::TagToStrideC_t<LayoutD>,
      FusionCallbacks,
      void,
      void>;

  using CollectiveMainloop = cutlass::gemm::collective::CollectiveMma<
      GEMMDispatchPolicy,
      TileShape,
      ElementInputA,
      cutlass::gemm::TagToStrideA_t<LayoutA>,
      ElementInputB,
      cutlass::gemm::TagToStrideB_t<LayoutB>,
      TiledMma,
      GmemTiledCopyA, void, void, cute::identity,  // A
      GmemTiledCopyB, void, void, cute::identity   // B
  >;

  using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
      Shape<int, int, int, int>,
      CollectiveMainloop,
      CollectiveEpilogue,
      SchedulerTag_>;

  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

  static constexpr int kTileM = TileM;
  static constexpr int kTileN = TileN;

  using SchedulerTag = SchedulerTag_;
  static constexpr bool kIsStreamK =
      cute::is_same_v<SchedulerTag_, cutlass::gemm::StreamKScheduler>;

  using StrideA = typename GemmKernel::StrideA;
  using StrideB = typename GemmKernel::StrideB;
  using StrideC = typename GemmKernel::StrideC;
  using StrideD = typename GemmKernel::StrideD;
};

// Per-M-bucket workgroup tiles, parametrized by the architecture K tile
// (KTile = 64 on Xe3P, keeping 2 DPAS K sub-iterations per tile).
// The (TileM, TileN, SGLayout) triples mirror the proven MoE Xe policies:
//   - small M (<=8, <=16, <=32): narrow M tile, TileN=64, 4 subgroups along N
//     (w16a16_policy_m_16 / _m_32), so decode-shaped problems spawn many tiles.
//   - <=64: 64x128 tile with a 4x8 subgroup layout.
//   - <=128: 128x128 tile with a 4x8 subgroup layout (w8a16_policy shape).
//   - <=64 / <=128 + narrow N: the same M tile with TileN halved to 64, which
//     doubles the workgroup count when N alone cannot fill the xecores. At
//     hy4 TP=8 (N=2048) the 128-wide tiles yield only 2048/128 = 16 workgroups --
//     these buckets have ceil(m/TileM) == 1, so half the machine idles. Because
//     there is only one M tile, halving TileN costs *no* extra B traffic (B is
//     still read exactly once); only A is re-read, which is negligible next to
//     B. TileN is not reduced below 64: the subgroup tile would drop to n8 and
//     stop filling the DPAS n16 operand.
//   - large: the default 256x256 tile with an 8x4 subgroup layout.
//   - large + narrow N: 256x128. Keeps the 256 rows (B is re-read ceil(m/TileM)
//     times, so shrinking TileM would double B's traffic) but halves TileN to
//     double the workgroup count when N is too small to fill the xecores.
template <int KTile>
using GatedMlaGemmConfigM8 =
    GatedMlaGemmConfig<8, 64, KTile*2, Layout<Shape<_1, _4, _1>, Stride<_4, _1, _0>>>;
template <int KTile>
using GatedMlaGemmConfigM16 =
    GatedMlaGemmConfig<16, 64, KTile*2, Layout<Shape<_2, _4, _1>, Stride<_4, _1, _0>>>;
template <int KTile>
using GatedMlaGemmConfigM32 =
    GatedMlaGemmConfig<32, 64, KTile*2, Layout<Shape<_2, _4, _1>, Stride<_4, _1, _0>>>;
template <int KTile>
using GatedMlaGemmConfigM64 =
    GatedMlaGemmConfig<64, 128, KTile*2, Layout<Shape<_4, _8, _1>, Stride<_8, _1, _0>>>;
template <int KTile>
using GatedMlaGemmConfigM128 =
    GatedMlaGemmConfig<128, 128, KTile*2, Layout<Shape<_4, _8, _1>, Stride<_8, _1, _0>>>;
template <int KTile>
using GatedMlaGemmConfigM64NarrowN =
    GatedMlaGemmConfig<64, 64, KTile*2, Layout<Shape<_4, _4, _1>, Stride<_4, _1, _0>>>;
template <int KTile>
using GatedMlaGemmConfigM128NarrowN =
    GatedMlaGemmConfig<128, 64, KTile*2, Layout<Shape<_4, _4, _1>, Stride<_4, _1, _0>>>;
template <int KTile>
using GatedMlaGemmConfigLargeNarrowN =
    GatedMlaGemmConfig<256, 128, KTile, Layout<Shape<_8, _4, _1>, Stride<_4, _1, _0>>>;
template <int KTile>
using GatedMlaGemmConfigLarge =
    GatedMlaGemmConfig<256, 256, KTile, Layout<Shape<_8, _4, _1>, Stride<_4, _1, _0>>>;

// Stream-K / Split-K variants of the same M-bucket tiles. They use the
// cooperative Xe pipeline and the Stream-K tile scheduler, which can split
// output tiles along K to fill the machine when the M*N tile count is low
// (decode-shaped problems: small M, large K). With splits == 1 and the
// Heuristic decomposition the scheduler auto-selects data-parallel vs Stream-K;
// with splits > 1 it performs a fixed Split-K decomposition.
template <int KTile>
using GatedMlaGemmConfigM16StreamK =
    GatedMlaGemmConfig<16, 64, KTile, Layout<Shape<_1, _4, _1>, Stride<_4, _1, _0>>,
                       cutlass::gemm::KernelXeCooperative, cutlass::gemm::StreamKScheduler>;
template <int KTile>
using GatedMlaGemmConfigM32StreamK =
    GatedMlaGemmConfig<32, 64, KTile, Layout<Shape<_1, _4, _1>, Stride<_4, _1, _0>>,
                       cutlass::gemm::KernelXeCooperative, cutlass::gemm::StreamKScheduler>;
template <int KTile>
using GatedMlaGemmConfigM64StreamK =
    GatedMlaGemmConfig<64, 128, KTile, Layout<Shape<_4, _8, _1>, Stride<_8, _1, _0>>,
                       cutlass::gemm::KernelXeCooperative, cutlass::gemm::StreamKScheduler>;
template <int KTile>
using GatedMlaGemmConfigM128StreamK =
    GatedMlaGemmConfig<128, 256, KTile, Layout<Shape<_4, _8, _1>, Stride<_8, _1, _0>>,
                       cutlass::gemm::KernelXeCooperative, cutlass::gemm::StreamKScheduler>;
template <int KTile>
using GatedMlaGemmConfigLargeNarrowNStreamK =
    GatedMlaGemmConfig<256, 128, KTile, Layout<Shape<_8, _4, _1>, Stride<_4, _1, _0>>,
                       cutlass::gemm::KernelXeCooperative, cutlass::gemm::StreamKScheduler>;
template <int KTile>
using GatedMlaGemmConfigLargeStreamK =
    GatedMlaGemmConfig<256, 256, KTile, Layout<Shape<_8, _4, _1>, Stride<_4, _1, _0>>,
                       cutlass::gemm::KernelXeCooperative, cutlass::gemm::StreamKScheduler>;

// Decomposition strategy chosen by the internal heuristic.
enum class SplitMode {
  DataParallel,  // one workgroup per output tile (no K split).
  SplitK,        // replicate output tiles along K to fill an under-full first wave.
  StreamK,       // hybrid: full waves data-parallel + stream-K on the partial tail wave.
};

struct SplitDecision {
  SplitMode mode = SplitMode::DataParallel;
  int splits = 1;  // only meaningful for SplitK.
};

// Launch a specific gated MLA GEMM configuration on the provided SYCL queue.
//   y = atten_out * sigmoid(x @ weight^T)
// For Stream-K configs, `mode` + `splits` drive the tile scheduler:
//   - SplitK  : force a fixed K split of `splits` (fills an under-full first wave).
//   - StreamK : force the hybrid stream-K decomposition (rebalances the partial
//               tail wave across all Xe cores; `splits` is ignored).
// Data-parallel configs ignore both (the scheduler arg is compiled out).
// Returns true on a successful launch.
template <class Config>
inline bool gated_mla_gemm_run_impl(
    sycl::queue& queue,
    void* y_ptr,
    const void* x_ptr,
    const void* weight_ptr,
    const void* atten_out_ptr,
    int m,
    int n,
    int k,
    int ldb,
    int sm_count,
    SplitMode mode = SplitMode::DataParallel,
    int splits = 1) {
  using Kernel = Config;
  using Gemm = typename Kernel::Gemm;
  using GemmKernel = typename Kernel::GemmKernel;

  using ElementInputA = typename Kernel::ElementInputA;
  using ElementInputB = typename Kernel::ElementInputB;
  using ElementC = typename Kernel::ElementC;
  using ElementOutput = typename Kernel::ElementOutput;

  // `ldb` is weight's row pitch, i.e. the distance between weight[n] and
  // weight[n+1]. Because weight is [N, K] packed, that pitch is normally K
  // itself -- K is both the row *length* and the row *stride*, and separating
  // the two is the whole point: the reduction still walks `k` contiguous
  // elements, but consecutive rows can sit `ldb >= k` apart. In B's own
  // [K, N] ColumnMajor view this is the leading dimension (the stride along N);
  // the K extent stays contiguous either way, so the padding columns are never
  // read and results are bit-identical. Some pitches are far faster than others
  // on this memory system -- at K=6144 padding the pitch by 512 elements is
  // worth 7-14% depending on the tile. See test_log/gated_mla_gemm_findings.md.
  auto stride_A = cutlass::make_cute_packed_stride(
      typename Kernel::StrideA{}, cute::make_shape(m, k, 1));
  auto stride_B = cutlass::make_cute_packed_stride(
      typename Kernel::StrideB{}, cute::make_shape(n, ldb, 1));
  auto stride_C = cutlass::make_cute_packed_stride(
      typename Kernel::StrideC{}, cute::make_shape(m, n, 1));
  auto stride_D = cutlass::make_cute_packed_stride(
      typename Kernel::StrideD{}, cute::make_shape(m, n, 1));

  cutlass::KernelHardwareInfo hw_info;
  hw_info.sm_count = sm_count;

  // EVT arguments follow the tree structure { child0, child1, node }:
  //   child0 = sigmoid(acc) subtree { accfetch{}, sigmoid_compute{} }
  //   child1 = src fetch (C)  {}
  //   node   = multiplies compute {}
  typename GemmKernel::Arguments arguments{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {m, n, k, 1},
      {reinterpret_cast<const ElementInputA*>(x_ptr), stride_A,
       reinterpret_cast<const ElementInputB*>(weight_ptr), stride_B},
      {{{{}, {}}, {}, {}},
       reinterpret_cast<const ElementC*>(atten_out_ptr), stride_C,
       reinterpret_cast<ElementOutput*>(y_ptr), stride_D},
      hw_info};

  // Stream-K configs carry a tile-scheduler argument. Force the decomposition
  // the heuristic chose: SplitK (with `splits`) to fill an under-full first wave,
  // or StreamK to rebalance a wasteful partial tail wave across all Xe cores.
  // Data-parallel configs have no such field, so this is compiled out for them.
  if constexpr (Config::kIsStreamK) {
    using DecompositionMode = cutlass::gemm::kernel::detail::
        PersistentTileSchedulerXeStreamKParams::DecompositionMode;
    if (mode == SplitMode::StreamK) {
      arguments.scheduler.decomposition_mode = DecompositionMode::StreamK;
    } else {
      arguments.scheduler.splits = splits;
      arguments.scheduler.decomposition_mode = DecompositionMode::SplitK;
    }
  }

  Gemm gemm_op;

  if (gemm_op.can_implement(arguments) != cutlass::Status::kSuccess) {
    return false;
  }

  size_t workspace_size = Gemm::get_workspace_size(arguments);
  sycl::queue* stream = &queue;

  at::Tensor workspace = make_workspace(queue, workspace_size);
  void* workspace_ptr =
      workspace.defined() ? workspace.mutable_data_ptr() : nullptr;

  if (gemm_op.initialize(arguments, workspace_ptr, stream) != cutlass::Status::kSuccess) {
    return false;
  }

  // The adapter's run() does not expose per-kernel register properties.
  namespace syclex = sycl::ext::oneapi::experimental;
  auto params = gemm_op.params();
  dim3 const block = GemmKernel::get_block_shape();
  dim3 const grid = Gemm::get_grid_shape(params);
  const auto sycl_block = compat::dim3(block.x, block.y, block.z);
  const auto sycl_grid = compat::dim3(grid.x, grid.y, grid.z);

  compat::experimental::kernel_properties kernel_props{
      syclex::sub_group_size<GemmKernel::DispatchPolicy::SubgroupSize>,
      DEEPKLOX_GRF_PROP(512)
  };
#if defined(SYCL_EXT_ONEAPI_WORK_GROUP_SCRATCH_MEMORY)
  compat::experimental::launch_properties launch_props{
      syclex::work_group_scratch_size(GemmKernel::SharedStorageSize)};
#else
  compat::experimental::local_mem_size launch_props{
      static_cast<std::size_t>(GemmKernel::SharedStorageSize)};
#endif
  compat::experimental::launch_policy policy{
      sycl_grid, sycl_block, launch_props, kernel_props};
  compat::experimental::launch<
      cutlass::device_kernel<GemmKernel>, GemmKernel, false>(policy, queue, params);

  return true;
}

// Decide how to decompose the launch so every Xe core stays busy.
//
// num_tiles = ceil(m/TileM) * ceil(n/TileN) output tiles are distributed one per
// workgroup across `sm_count` Xe cores in ceil(num_tiles/sm_count) waves. Two
// distinct occupancy problems arise, and each needs a different fix:
//
//  1. Under-full single wave (num_tiles < sm_count): even the first wave leaves
//     cores idle. Fixed Split-K replicates each output tile across K so the idle
//     cores get work. `splits ~= sm_count / num_tiles`, capped by K and kMaxSplits.
//
//  2. Wave quantization (num_tiles > sm_count but not a multiple): the full waves
//     saturate the machine, but the final *partial* tail wave uses only
//     `num_tiles % sm_count` cores, wasting the rest for a whole wave's latency.
//     Hybrid Stream-K keeps the full waves data-parallel and splits just the tail
//     tiles along K across all cores, so the tail wave costs a fraction of a full
//     wave instead of a whole one. We only pay Stream-K's reduction overhead when
//     the quantization waste is large (few waves); for many-wave problems (e.g.
//     the Hy4 n=16384 GEMM) the tail is amortized and plain data-parallel wins.
//
// This mirrors the intent of the hpc-ops split-K heuristics (select_split_k_by_work)
// while adding the tail-wave case the fixed-split-only version could not express.
inline SplitDecision compute_split_decision(
    int m, int n, int k, int tile_m, int tile_n, int sm_count) {
  const int num_tiles = ((m + tile_m - 1) / tile_m) * ((n + tile_n - 1) / tile_n);
  if (num_tiles <= 0 || sm_count <= 0) {
    return {SplitMode::DataParallel, 1};
  }

  // Case 1: fewer tiles than cores -> replicate along K to fill the single wave.
  if (num_tiles < sm_count) {
    int splits = sm_count / num_tiles;

    // Keep each split with at least kMinKPerSplit contraction elements so the
    // per-split GEMM stays efficient and the cross-split reduction stays cheap.
    constexpr int kMinKPerSplit = 512;
    const int max_splits_by_k = (k >= kMinKPerSplit) ? (k / kMinKPerSplit) : 1;
    if (splits > max_splits_by_k) {
      splits = max_splits_by_k;
    }

    // Cap the split factor; large split counts add reduction overhead for little
    // additional occupancy benefit.
    constexpr int kMaxSplits = 8;
    if (splits > kMaxSplits) {
      splits = kMaxSplits;
    }
    return splits > 1 ? SplitDecision{SplitMode::SplitK, splits}
                      : SplitDecision{SplitMode::DataParallel, 1};
  }

  // Case 2: at least one full wave. Measure tail-wave quantization efficiency.
  //   waves        = ceil(num_tiles / sm_count)
  //   full_capacity = waves * sm_count           (tiles a full DP launch pays for)
  //   efficiency    = num_tiles / full_capacity  (in [0, 1]; 1 == perfect tiling)
  // A partial tail wave (efficiency < 1) wastes (full_capacity - num_tiles) core-
  // slots for one wave's latency. Rebalance it with Stream-K only when the waste
  // is significant; otherwise the Stream-K reduction overhead is not worth it.
  const int waves = (num_tiles + sm_count - 1) / sm_count;
  const int full_capacity = waves * sm_count;

  // Trigger Stream-K when efficiency < kMinEfficiencyPct%. Integer form:
  //   num_tiles / full_capacity < kMinEfficiencyPct/100
  //   <=> num_tiles * 100 < full_capacity * kMinEfficiencyPct
  constexpr int kMinEfficiencyPct = 85;
  if (num_tiles * 100 < full_capacity * kMinEfficiencyPct) {
    return {SplitMode::StreamK, 1};
  }
  return {SplitMode::DataParallel, 1};
}

// Launch one M-bucket: pick the decomposition from the heuristic, then run the
// data-parallel config when the machine is already well-utilized, or the Stream-K
// config (fixed Split-K for an under-full first wave, or hybrid Stream-K for a
// wasteful partial tail wave) otherwise.
template <class DpConfig, class StreamKConfig>
inline bool gated_mla_gemm_launch_bucket(
    sycl::queue& queue,
    void* y_ptr,
    const void* x_ptr,
    const void* weight_ptr,
    const void* atten_out_ptr,
    int m,
    int n,
    int k,
    int ldb,
    int sm_count) {
  const SplitDecision decision =
      compute_split_decision(m, n, k, DpConfig::kTileM, DpConfig::kTileN, sm_count);
  if (decision.mode == SplitMode::DataParallel) {
    return gated_mla_gemm_run_impl<DpConfig>(
        queue, y_ptr, x_ptr, weight_ptr, atten_out_ptr, m, n, k, ldb, sm_count);
  }
  return gated_mla_gemm_run_impl<StreamKConfig>(
      queue, y_ptr, x_ptr, weight_ptr, atten_out_ptr, m, n, k, ldb, sm_count,
      decision.mode, decision.splits);
}

// Number of output tiles a data-parallel launch produces, which is also the
// number of workgroups the tile scheduler spreads over the `sm_count` Xe cores.
inline int gated_mla_gemm_tile_count(int m, int n, int tile_m, int tile_n) {
  return ((m + tile_m - 1) / tile_m) * ((n + tile_n - 1) / tile_n);
}

// Select a workgroup tile by M for a given architecture K tile, then launch.
// Smaller M uses a narrower M tile (and more, smaller tiles) to avoid wasting a
// full 256-row tile on decode-shaped problems.
//
// For each bucket the split factor is chosen internally (see compute_split_k):
// when the M*N tile count cannot fill all `sm_count` Xe cores, the Stream-K
// (Split-K) variant of the tile is used so K is split to fill the machine.
template <int KTile>
inline bool gated_mla_gemm_dispatch_m(
    sycl::queue& queue,
    void* y_ptr,
    const void* x_ptr,
    const void* weight_ptr,
    const void* atten_out_ptr,
    int m,
    int n,
    int k,
    int ldb,
    int sm_count) {
  if (m <= 8) {
    return gated_mla_gemm_launch_bucket<GatedMlaGemmConfigM8<KTile>,
                                        GatedMlaGemmConfigM16StreamK<KTile>>(
        queue, y_ptr, x_ptr, weight_ptr, atten_out_ptr, m, n, k, ldb, sm_count);
  }
  if (m <= 16) {
    return gated_mla_gemm_launch_bucket<GatedMlaGemmConfigM16<KTile>,
                                        GatedMlaGemmConfigM16StreamK<KTile>>(
        queue, y_ptr, x_ptr, weight_ptr, atten_out_ptr, m, n, k, ldb, sm_count);
  }
  if (m <= 32) {
    return gated_mla_gemm_launch_bucket<GatedMlaGemmConfigM32<KTile>,
                                        GatedMlaGemmConfigM32StreamK<KTile>>(
        queue, y_ptr, x_ptr, weight_ptr, atten_out_ptr, m, n, k, ldb, sm_count);
  }
  if (m <= 64) {
    if (gated_mla_gemm_tile_count(m, n, GatedMlaGemmConfigM64<KTile>::kTileM,
                                  GatedMlaGemmConfigM64<KTile>::kTileN) < sm_count) {
      return gated_mla_gemm_launch_bucket<GatedMlaGemmConfigM64NarrowN<KTile>,
                                          GatedMlaGemmConfigM64StreamK<KTile>>(
          queue, y_ptr, x_ptr, weight_ptr, atten_out_ptr, m, n, k, ldb, sm_count);
    }
    return gated_mla_gemm_launch_bucket<GatedMlaGemmConfigM64<KTile>,
                                        GatedMlaGemmConfigM64StreamK<KTile>>(
        queue, y_ptr, x_ptr, weight_ptr, atten_out_ptr, m, n, k, ldb, sm_count);
  }
  if (m <= 128) {
    if (gated_mla_gemm_tile_count(m, n, GatedMlaGemmConfigM128<KTile>::kTileM,
                                  GatedMlaGemmConfigM128<KTile>::kTileN) < sm_count) {
      return gated_mla_gemm_launch_bucket<GatedMlaGemmConfigM128NarrowN<KTile>,
                                          GatedMlaGemmConfigM128StreamK<KTile>>(
          queue, y_ptr, x_ptr, weight_ptr, atten_out_ptr, m, n, k, ldb, sm_count);
    }
    return gated_mla_gemm_launch_bucket<GatedMlaGemmConfigM128<KTile>,
                                        GatedMlaGemmConfigM128StreamK<KTile>>(
        queue, y_ptr, x_ptr, weight_ptr, atten_out_ptr, m, n, k, ldb, sm_count);
  }

  // Past 128 rows the tile is chosen by occupancy, not by M: take the coarsest
  // tile that still fills the xecores, since coarser is always better for B reuse.
  //   256x256 -> 256x128 (same B reuse, twice the workgroups) -> 128x128.
  using LargeConfig = GatedMlaGemmConfigLarge<KTile>;
  using NarrowNConfig = GatedMlaGemmConfigLargeNarrowN<KTile>;
  if (m > 512 ||
      gated_mla_gemm_tile_count(m, n, LargeConfig::kTileM, LargeConfig::kTileN) >= sm_count) {
    return gated_mla_gemm_launch_bucket<LargeConfig,
                                        GatedMlaGemmConfigLargeStreamK<KTile>>(
        queue, y_ptr, x_ptr, weight_ptr, atten_out_ptr, m, n, k, ldb, sm_count);
  }
  return gated_mla_gemm_launch_bucket<NarrowNConfig,
                                      GatedMlaGemmConfigLargeNarrowNStreamK<KTile>>(
      queue, y_ptr, x_ptr, weight_ptr, atten_out_ptr, m, n, k, ldb, sm_count);
}

// Dispatch to the Xe3P GEMM configuration; the caller has checked the device. The
// workgroup tile is selected by M and the K-split factor is chosen internally to
// fill the machine (see gated_mla_gemm_dispatch_m / compute_split_k).
inline bool gated_mla_gemm_run(
    sycl::queue& queue,
    void* y_ptr,
    const void* x_ptr,
    const void* weight_ptr,
    const void* atten_out_ptr,
    int m,
    int n,
    int k,
    int ldb) {
  const int sm_count = query_sm_count(queue);

  // Xe3P bf16 DPAS atom is m8 n16 k32, so K tile 64 = 2 sub-iterations.
  return gated_mla_gemm_dispatch_m<64>(
      queue, y_ptr, x_ptr, weight_ptr, atten_out_ptr, m, n, k, ldb, sm_count);
}

}  // namespace gated_mla
}  // namespace FLASH_NAMESPACE
