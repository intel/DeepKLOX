/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Per-tensor-quantized hybrid FlashAttention (Xe3 / CRI) — FA core.
 *
 * The head dimension H is split into two disjoint ranges that run through two
 * different sycl-tla FMHA instantiations and write into ONE shared output tensor:
 *
 *   main     : heads [0, H_main)   — Q/K/V per-tensor quantized to FP8 (E4M3),
 *              one scalar amax scale per tensor, native FP8 DPAS.
 *   outlier  : heads [H_main, H)   — Q/K/V left in BF16, no quantization.
 *
 * Both paths use the sycl-tla FMHA epilogue and scheduler. The mainloop is a
 * phhybrid-local fork so its FP8 probability path can be optimized independently
 * of the pinned sycl-tla submodule.
 *
 * Zero-copy output: the output stride tuple (seq, d, head, batch) is identical
 * for both launches; only the base pointer moves by `head_offset * o_stride_h`.
 * The FP8 kernel therefore fills output heads [0, H_main) and the BF16 kernel
 * fills heads [H_main, H) of the same buffer — no staging tensor, no gather.
 *
 * Layout: HND ([B, H, S, D]) throughout. The FP8 operands are assumed compact
 * over H_main heads (the caller's per-tensor quantizer produces them that way);
 * the BF16 operands are views into the original [B, H, S, D] tensors.
 **************************************************************************************************/

#pragma once

#include <cstdint>
#include <stdexcept>

#include <sycl/sycl.hpp>

#include "../../register_policy.h"

#include "cutlass/cutlass.h"
#include "cutlass/kernel_hardware_info.hpp"
#include "cutlass/device_kernel.h"
#include "cutlass/util/packed_stride.hpp"  // cutlass::make_cute_packed_stride

#include "cute/tensor.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cute/util/compat/dims.hpp"
#include "cute/util/compat/launch.hpp"
#include "cute/util/compat/launch_policy.hpp"
#include "cute/arch/copy_xe_2d.hpp"

#include "mha/xe_3/utils/mha_varlen.hpp"
#include "mha/xe_3/collective/mha_fwd_mainloop.hpp"
#include "mha/xe_3/collective/mha_fwd_epilogue.hpp"
#include "mha/xe_3/kernel/mha_fwd_kernel.hpp"
#include "mha/xe_3/kernel/mha_fwd_tile_scheduler.hpp"
#include "phhybrid_fmha_mainloop.hpp"

namespace phhybrid {

using namespace cute;

// ============================================================================
// Problem description
// ============================================================================
struct Options {
  sycl::queue* queue = nullptr;

  // --- FP8 main path: compact (H_main heads) E4M3 operands + scalar scales.
  // The caller's per-tensor quantizer produces these; they are compact in the
  // layout named by `nhd` below, so their strides are derived, not supplied.
  const void* q_fp8 = nullptr;
  const void* k_fp8 = nullptr;
  const void* v_fp8 = nullptr;
  float scale_q = 1.0f;  // dequant scale: value = fp8 * scale
  float scale_k = 1.0f;
  float scale_v = 1.0f;

  // Per-head scale pointers and head_map for Single-Main-Launch FP8
  const float* scale_q_ptr = nullptr;
  const float* scale_k_ptr = nullptr;
  const float* scale_v_ptr = nullptr;
  const int* head_map = nullptr;

  // --- BF16 outlier path: views into the original BF16 operands, which carry
  // all H heads. No copy: the view starts at head H_main and strides through
  // the caller's own layout.
  const void* q_bf16 = nullptr;
  const void* k_bf16 = nullptr;
  const void* v_bf16 = nullptr;

  // --- Shared output, all H heads. Both paths write here directly.
  void* o = nullptr;

  int batch = 1;
  int heads = 0;        // H = heads_main + heads_outlier
  int heads_main = 0;   // H - K
  int heads_outlier = 0;  // K
  int seq_len_qo = 0;
  int seq_len_kv = 0;
  int head_dim = 0;

  bool is_causal = false;
  float softmax_scale = 0.0f;

  // Layout of the BF16 operands and the output: false = HND [B,H,S,D],
  // true = NHD [B,S,H,D]. The head_dim stride is 1 in both, which is what the
  // block loads require; only the seq/head/batch pitches swap, so NHD needs no
  // transpose and no staging copy.
  bool nhd = false;

  // Layout of the COMPACT FP8 operands. Independent of `nhd` on purpose: those
  // tensors are freshly written by the caller's quantizer, so the quantizer may
  // choose either layout regardless of how the BF16 inputs are arranged.
  //
  // It matters. In NHD the K/V rows step by H*D elements, turning each K panel
  // into scattered cache lines, and the FP8 path — 39 heads, bandwidth-bound —
  // pays for it at S=18000. The BF16 path is unaffected
  // because a single head's K/V is reused across every Q tile. So an NHD caller
  // gets both gates by quantizing to HND: set fp8_nhd = false with nhd = true.
  // The output stays in the caller's `nhd` layout either way.
  bool fp8_nhd = false;

  // Strides in ELEMENTS (the head_dim stride is implicitly 1). For the full
  // H-head tensors:
  //   HND: s = D,      h = S*D,     b = H*S*D
  //   NHD: s = H*D,    h = D,       b = S*H*D
  // Any layout with stride(-1)==1 is accepted, so a sliced fused-QKV view works
  // as long as the caller reports its real pitches here.
  int q_stride_s = 0, q_stride_h = 0, q_stride_b = 0;
  int k_stride_s = 0, k_stride_h = 0, k_stride_b = 0;
  int v_stride_s = 0, v_stride_h = 0, v_stride_b = 0;
  int o_stride_s = 0, o_stride_h = 0, o_stride_b = 0;
};

// Element strides (seq, head, batch) of a tensor that is compact over `heads`
// heads in the given layout. head_dim stride is always 1.
struct Strides3 {
  int s, h, b;
};

inline Strides3 compact_strides(bool nhd, int heads, int seq, int D) {
  return nhd ? Strides3{heads * D, D, seq * heads * D}
             : Strides3{D, seq * D, heads * seq * D};
}

// ============================================================================
// Tile configuration (CRI / Xe3, head_dim 128).
//
// The 512-row tile mirrors sycl-tla example 06_xe_fmha_fwd.cpp under
//   PREFILL + HEAD_DIM==128 + SYCL_TARGET_INTEL_GPU_CRI
// with the example's own rule that QKTileK is _128 for FP8 and _64 for BF16
// (the MMA K-extent per stage depends on operand width).
//
// Four Q-tile heights exist per dtype — 512 / 256 / 128 / 64 rows — because the
// hybrid split makes the main head count H-K, frequently odd (39 for H=40, K=1),
// which quantizes badly against the device's concurrent-WG count. Grid =
// ceil(S/BLK_Q) * heads work groups, so a shorter Q tile buys more waves and a
// shorter tail. The benchmark sweeps all four instead of trusting one heuristic;
// at S=18000 the 128-row tile is what clears the gate (see README).
//
// A 512-row tile with a 128-wide K panel (the tiling xe_3 SageAttention uses)
// was tried: it does not fit the 512-GRF budget here and spills, so it is
// deliberately not offered.
// ============================================================================

// 512-row Q tile, 32 subgroups: best throughput per work group.
struct TileFp8Large {
  using ShapeQK = Shape<_512, _64, _128>;  // (q, k, d)
  using ShapePV = Shape<_512, _64, _64>;   // (q, v, k)
  using ShapeOut = Shape<_512, _128>;      // (q, v)
  using SubgroupLayoutQK = Layout<Shape<_32, _1, _1>>;
  static constexpr int kPipelineStages = 2;
};
struct TileBf16Large {
  using ShapeQK = Shape<_512, _64, _64>;
  using ShapePV = Shape<_512, _64, _64>;
  using ShapeOut = Shape<_512, _128>;
  using SubgroupLayoutQK = Layout<Shape<_32, _1, _1>>;
  static constexpr int kPipelineStages = 2;
};

// 256-row Q tile, 16 subgroups: same per-subgroup work as the large tile, 2x
// the work groups.
struct TileFp8Half {
  using ShapeQK = Shape<_256, _64, _128>;
  using ShapePV = Shape<_256, _64, _64>;
  using ShapeOut = Shape<_256, _128>;
  using SubgroupLayoutQK = Layout<Shape<_16, _1, _1>>;
  static constexpr int kPipelineStages = 2;
};
struct TileBf16Half {
  using ShapeQK = Shape<_256, _64, _64>;
  using ShapePV = Shape<_256, _64, _64>;
  using ShapeOut = Shape<_256, _128>;
  using SubgroupLayoutQK = Layout<Shape<_16, _1, _1>>;
  static constexpr int kPipelineStages = 2;
};

// 128-row Q tile, 8 subgroups: still 16 rows/subgroup, 4x the work groups. At
// S=18000 the tail tile is 48 rows of 18048 (0.27%) instead of 176 of 18432
// (2.3%) — the difference between sitting on the gate and clearing it.
struct TileFp8Q128 {
  using ShapeQK = Shape<_128, _64, _128>;
  using ShapePV = Shape<_128, _64, _64>;
  using ShapeOut = Shape<_128, _128>;
  using SubgroupLayoutQK = Layout<Shape<_8, _1, _1>>;
  static constexpr int kPipelineStages = 2;
};
struct TileBf16Q128 {
  using ShapeQK = Shape<_128, _64, _64>;
  using ShapePV = Shape<_128, _64, _64>;
  using ShapeOut = Shape<_128, _128>;
  using SubgroupLayoutQK = Layout<Shape<_8, _1, _1>>;
  static constexpr int kPipelineStages = 2;
};

// 64-row Q tile, 8 subgroups: 8 rows/subgroup, 8x the work groups. Wins only
// when a path has very few heads; otherwise the small tile is throughput-bound.
struct TileFp8Small {
  using ShapeQK = Shape<_64, _32, _128>;
  using ShapePV = Shape<_64, _64, _32>;
  using ShapeOut = Shape<_64, _128>;
  using SubgroupLayoutQK = Layout<Shape<_8, _1, _1>>;
  static constexpr int kPipelineStages = 1;
};
struct TileBf16Small {
  using ShapeQK = Shape<_64, _32, _64>;
  using ShapePV = Shape<_64, _64, _32>;
  using ShapeOut = Shape<_64, _128>;
  using SubgroupLayoutQK = Layout<Shape<_8, _1, _1>>;
  static constexpr int kPipelineStages = 1;
};

// ============================================================================
// PhhybridFMHAFwdKernel — custom FMHA kernel supporting per-head scale indexing
// (scale_k_ptr, scale_v_ptr, scale_q_ptr) and output head scattering (head_map).
// Enables Single-Main-Launch for both per_tensor and per_head FP8 main heads.
// ============================================================================
template <class ProblemShape_, class CollectiveMainloop_, class CollectiveEpilogue_, class TileScheduler_>
class PhhybridFMHAFwdKernel {
public:
  using ProblemShape = ProblemShape_;
  using VariableLength = MHA_NAMESPACE::VariableLength;
  static constexpr bool is_var_len = MHA_NAMESPACE::is_variable_length_v<typename ProblemShape::SeqLenType>;
  using CollectiveMainloop = CollectiveMainloop_;
  using MainloopArguments = typename CollectiveMainloop::Arguments;
  using MainloopParams = typename CollectiveMainloop::Params;

  using TiledMMAQK = typename CollectiveMainloop::TiledMMAQK;
  using TiledMMAPV = typename CollectiveMainloop::TiledMMAPV;
  using TileShapeQK = typename CollectiveMainloop::TileShapeQK;
  using TileShapePV = typename CollectiveMainloop::TileShapePV;
  using SubgroupLayoutQK = typename CollectiveMainloop::SubgroupLayoutQK;
  using ElementQ = typename CollectiveMainloop::TensorQ::element_type;
  using ElementK = typename CollectiveMainloop::TensorK::element_type;
  using ElementV = typename CollectiveMainloop::TensorV::element_type;
  using ElementScale = typename CollectiveMainloop::TensorScaleQ::element_type;
  using StrideScaleQ = decltype(stride(typename CollectiveMainloop::TensorScaleQ{}));
  using StrideScaleK = decltype(stride(typename CollectiveMainloop::TensorScaleK{}));
  using StrideScaleV = decltype(stride(typename CollectiveMainloop::TensorScaleV{}));
  using StrideQ = decltype(stride(typename CollectiveMainloop::TensorQ{}));
  using StrideK = decltype(stride(typename CollectiveMainloop::TensorK{}));
  using StrideV = decltype(stride(typename CollectiveMainloop::TensorV{}));
  static constexpr bool BlockScale = CollectiveMainloop::BlockScale;
  using ScaleTensors = MHA_NAMESPACE::kernel::FMHABlockScaleTensors<typename CollectiveMainloop::TensorScaleQ,
                                                                    typename CollectiveMainloop::TensorScaleK,
                                                                    typename CollectiveMainloop::TensorScaleV>;

  using SGPerWG = typename CollectiveMainloop::SGPerWG;

  using FragA = typename CollectiveMainloop::FragA;
  using FragARow = typename CollectiveMainloop::FragARow;
  using FragSPartialRow = typename CollectiveMainloop::FragSPartialRow;

  using TileScheduler = TileScheduler_;
  using TileSchedulerParams = typename TileScheduler::Params;

  using CollectiveEpilogue = CollectiveEpilogue_;
  using EpilogueArguments = typename CollectiveEpilogue::Arguments;
  using EpilogueParams = typename CollectiveEpilogue::Params;

  using TileShapeO = typename CollectiveEpilogue::TileShapeO;
  using ElementO = typename CollectiveEpilogue::TensorO::element_type;
  using StrideO = decltype(stride(typename CollectiveEpilogue::TensorO{}));

  using MainloopSharedStorage = typename CollectiveMainloop::SharedStorage;
  using EpilogueSharedStorage = typename CollectiveEpilogue::SharedStorage;
  union SharedStorage {
    MainloopSharedStorage mainloop;
    EpilogueSharedStorage epilogue;
  };

  static constexpr int SharedStorageSize = is_empty_v<SharedStorage> ? size_t(0)
                                                                     : sizeof(SharedStorage);

  struct KernelArguments {
    ProblemShape shape;
    const ElementQ *Q;
    StrideQ dQ;
    const ElementK *K;
    StrideK dK;
    const ElementV *V;
    StrideV dV;
    ElementO *O;
    StrideO dO;
    float scale_k = 1.f;
    float scale_v = 1.f;
    float scale_q = 1.f;
    const ElementScale *scaleQ = nullptr;
    StrideScaleQ dScaleQ{};
    const ElementScale *scaleK = nullptr;
    StrideScaleK dScaleK{};
    const ElementScale *scaleV = nullptr;
    StrideScaleV dScaleV{};
    int group_size = 32;

    const float* scale_k_ptr = nullptr;
    const float* scale_v_ptr = nullptr;
    const float* scale_q_ptr = nullptr;
    const int* head_map = nullptr;
  };
  using KernelParams = KernelArguments;

  struct Arguments {
    KernelArguments kernel{};
    MainloopArguments mainloop{};
    EpilogueArguments epilogue{};
    cutlass::KernelHardwareInfo hw_info{};
  };

  struct Params {
    KernelParams kernel;
    MainloopParams mainloop;
    EpilogueParams epilogue;
    TileSchedulerParams scheduler;
  };

  static Params to_underlying_arguments(Arguments const &args, void *workspace) {
    return {args.kernel,
            CollectiveMainloop::to_underlying_arguments(args.mainloop, workspace),
            CollectiveEpilogue::to_underlying_arguments(args.epilogue, workspace),
            TileScheduler::to_underlying_arguments(args.kernel.shape, args.hw_info, TileShapeO{})};
  }

  static bool can_implement(Arguments const &args) {
    int const seq_len_kv = int(args.kernel.shape.seq_len_kv);
    int const seq_len_kv_cache = int(args.kernel.shape.seq_len_kv_cache);
    return seq_len_kv >= 0
        && seq_len_kv_cache >= 0
        && seq_len_kv + seq_len_kv_cache > 0
        && CollectiveMainloop::can_implement(args.mainloop)
        && CollectiveEpilogue::can_implement(args.epilogue);
  }

  static int get_workspace_size(Arguments const &args) { return 0; }

  static cutlass::Status initialize_workspace(Arguments const &args, void *workspace = nullptr,
                                              cutlass::cudaStream_t stream = nullptr, cutlass::CudaHostAdapter *cuda_adapter = nullptr) {
    return cutlass::Status::kSuccess;
  }

  static dim3 get_grid_shape(Params const &params) {
    return TileScheduler::template get_grid_shape<SGPerWG::value>(params.scheduler);
  }

  static dim3 get_block_shape() { return dim3(SGPerWG::value * cute::intel::sg_size, 1, 1); }

  CUTLASS_DEVICE
  cute::Shape<int, int, int> get_sequence_length_shape(ProblemShape const& problem_shape, int const& batch) {
    if constexpr (is_var_len) {
      auto sequence_lengths = MHA_NAMESPACE::apply_variable_length(
          cute::Shape<VariableLength, VariableLength, VariableLength>{
              problem_shape.seq_len_qo, problem_shape.seq_len_kv, problem_shape.seq_len_kv_cache}, batch);
      return cute::Shape<int, int, int>{get<0>(sequence_lengths), get<1>(sequence_lengths), get<2>(sequence_lengths)};
    } else {
      return cute::Shape<int, int, int>{problem_shape.seq_len_qo, problem_shape.seq_len_kv, problem_shape.seq_len_kv_cache};
    }
  }

  CUTLASS_DEVICE
  void operator()(Params const &params, char *smem_buf)
  {
    using namespace sycl::ext::oneapi::this_work_item;

    SharedStorage& shared_storage = *reinterpret_cast<SharedStorage *>(smem_buf);

    auto &p = params.kernel;
    ProblemShape const& s = p.shape;
    int head_group_q = s.num_heads_q / s.num_heads_kv;

    int thr_id = int(ThreadIdxX());

    TileScheduler tile_scheduler{params.scheduler};

    CUTLASS_PRAGMA_NO_UNROLL
    for (; tile_scheduler.is_valid(); ++tile_scheduler) {
      auto [blk_q, blk_v, head_q, idx_b] = tile_scheduler.get_block_coord();
      auto blk_qv = make_coord(blk_q, blk_v);
      int head = tile_scheduler.divide_head_group(head_q);

      auto sequence_length_shape = get_sequence_length_shape(s, idx_b);
      auto [seq_len_qo, seq_len_kv, seq_len_kv_cache] = sequence_length_shape;
      int q_rows = seq_len_qo;
      if constexpr (TileScheduler::kGqaFusion) {
        q_rows *= head_group_q;
      }
      if (blk_q * get<0>(TileShapeQK{}) >= q_rows) continue;

      int discard_seq_coord = 0;
      int full_tile_offset = 0;
      int seq_len_new = seq_len_kv;
      int seq_len_new_wg = seq_len_kv;

      constexpr bool kIndependentSubgroups =
          is_empty_v<MainloopSharedStorage> && is_empty_v<EpilogueSharedStorage>
          && !TileScheduler::kGqaFusion;
      int q_offset_sg = 0;
      if constexpr ((CollectiveMainloop::CausalMask && !TileScheduler::kGqaFusion)
                    || kIndependentSubgroups) {
        auto cS = make_identity_tensor(take<0,2>(TiledMMAQK{}.tile_mnk()));
        auto tScS = TiledMMAQK{}.get_slice(thr_id).partition_C(cS);
        auto q_offset_wi = get<0>(tScS(0));
        q_offset_sg = group_broadcast(sycl::ext::oneapi::this_work_item::get_sub_group(), q_offset_wi, 0);
      }
      bool compute_sg_active = true;
      if constexpr (kIndependentSubgroups) {
        compute_sg_active = blk_q * get<0>(TileShapeQK{}) + q_offset_sg < seq_len_qo;
      }

      if constexpr (CollectiveMainloop::CausalMask && !TileScheduler::kGqaFusion) {
        if (seq_len_kv > 0) {
          int q_sg_tile = get<0>(shape_div(TileShapeQK{}, shape(SubgroupLayoutQK{})));
          int offset = cute::min(seq_len_qo, seq_len_kv);
          discard_seq_coord = seq_len_qo - offset;
          full_tile_offset = seq_len_kv - offset;
          int seq_coord = cute::min(seq_len_qo, (blk_q * get<0>(TileShapeQK{}) + q_offset_sg));
          if (seq_coord + q_sg_tile <= discard_seq_coord) continue;
          seq_len_new = cute::min(seq_len_kv,
              full_tile_offset + cute::min(seq_len_kv, seq_coord - discard_seq_coord) + q_sg_tile);

          int q_offset_sg_max = get<0>(TileShapeQK{}) - q_sg_tile;
          int seq_coord_wg = cute::min(seq_len_qo, (blk_q * get<0>(TileShapeQK{}) + q_offset_sg_max));
          seq_len_new_wg = cute::min(seq_len_kv,
              full_tile_offset + cute::min(seq_len_kv, seq_coord_wg - discard_seq_coord) + q_sg_tile);
        }
      }
      const int seq_len = seq_len_new + seq_len_kv_cache;
      int k_blocks = cute::ceil_div(seq_len, get<1>(TileShapeQK{}));
      int k_blocks_prefetch = cute::ceil_div(seq_len_new_wg + seq_len_kv_cache, get<1>(TileShapeQK{}));
      int kv_rows = MHA_NAMESPACE::kernel::paged_kv_rows(seq_len_kv_cache + seq_len_kv, params.mainloop.page_size);

      int offset_q = 0, offset_k = 0, offset_v = 0, offset_o = 0;
      int batch_dim = s.batch;
      int l_coord = idx_b;
      if constexpr (is_var_len) {
        batch_dim = 1;
        l_coord = 0;
        auto qo_cumulative = s.seq_len_qo.cumulative_length;
        offset_q = s.num_heads_q * s.head_size_qk * qo_cumulative[idx_b];
        offset_o = s.num_heads_q * s.head_size_vo * qo_cumulative[idx_b];
        int rows_before_batch = params.mainloop.sequence_page_offsets[idx_b] * params.mainloop.page_size;
        offset_k = s.num_heads_kv * s.head_size_qk * rows_before_batch;
        offset_v = s.num_heads_kv * s.head_size_vo * rows_before_batch;
      }

      auto shape_Q = make_shape(seq_len_qo, s.head_size_qk, s.num_heads_q, batch_dim);
      int const kv_surface_rows = MHA_NAMESPACE::kernel::paged_kv_surface_rows(params.mainloop, kv_rows);
      auto shape_K = make_shape(kv_surface_rows, s.head_size_qk, s.num_heads_kv, batch_dim);
      auto shape_V = make_shape(s.head_size_vo, kv_surface_rows, s.num_heads_kv, batch_dim);
      auto shape_O = make_shape(seq_len_qo, s.head_size_vo, s.num_heads_q, batch_dim);

      auto dcQ = cute::make_subbyte_aware_ptr<ElementQ>(p.Q, offset_q);
      auto dcK = cute::make_subbyte_aware_ptr<ElementK>(p.K, offset_k);
      auto dcV = cute::make_subbyte_aware_ptr<ElementV>(p.V, offset_v);
      auto ptrO = p.O + offset_o;

      StrideQ stride_q = p.dQ;
      StrideK stride_k = p.dK;
      StrideV stride_v = p.dV;
      StrideO stride_o = p.dO;
      if constexpr (is_var_len) {
        stride_q = cutlass::make_cute_packed_stride(StrideQ{}, shape_Q);
        stride_k = cutlass::make_cute_packed_stride(StrideK{}, shape_K);
        stride_v = cutlass::make_cute_packed_stride(StrideV{}, shape_V);
        stride_o = cutlass::make_cute_packed_stride(StrideO{}, shape_O);
      }

      Tensor Q = make_tensor(make_gmem_ptr(dcQ), make_layout(shape_Q, stride_q));
      Tensor K = make_tensor(make_gmem_ptr(dcK), make_layout(shape_K, stride_k));
      Tensor V = make_tensor(make_gmem_ptr(dcV), make_layout(shape_V, stride_v));
      Tensor O = make_tensor(make_gmem_ptr(ptrO), make_layout(shape_O, stride_o));

      FragA tArA;
      FragARow tA_max;
      FragSPartialRow tA_sum;

      CollectiveMainloop mainloop(params.mainloop, shared_storage.mainloop);
      CollectiveEpilogue epilogue{params.epilogue, shared_storage.epilogue};

      // Per-head scale indexing
      float const cur_scale_k = p.scale_k_ptr ? p.scale_k_ptr[head] : p.scale_k;
      float const cur_scale_v = p.scale_v_ptr ? p.scale_v_ptr[head] : p.scale_v;
      float const cur_scale_q = p.scale_q_ptr ? p.scale_q_ptr[head_q] : p.scale_q;

      [[maybe_unused]] ScaleTensors scales = ScaleTensors::make_null();

      mainloop.template operator()<false, TileScheduler::kDisablePrefetchV>(
          MHA_NAMESPACE::kernel::slice_2d_wide(Q, head_q, l_coord),
          MHA_NAMESPACE::kernel::slice_2d_wide(K, head, l_coord),
          MHA_NAMESPACE::kernel::slice_2d_wide(V, head, l_coord),
          tArA, tA_max, tA_sum,
          blk_qv, 0, k_blocks, k_blocks, k_blocks_prefetch,
          thr_id, seq_len, seq_len_kv_cache, idx_b,
          full_tile_offset, discard_seq_coord,
          0, 0,
          cur_scale_k, cur_scale_v, cur_scale_q,
          scales.Q(_,_,head_q,l_coord),
          scales.K(_,_,head,l_coord),
          scales.V(_,_,head,l_coord),
          compute_sg_active);

      if constexpr (kIndependentSubgroups) {
        if (!compute_sg_active) continue;
      }

      if constexpr (!is_empty_v<MainloopSharedStorage> && !is_empty_v<EpilogueSharedStorage>) {
        sycl::group_barrier(get_work_group<3>());
      }

      int const o_head = p.head_map ? p.head_map[head_q] : head_q;
      epilogue(MHA_NAMESPACE::kernel::slice_2d_wide(O, o_head, l_coord),
               tArA, tA_max, tA_sum,
               blk_qv, thr_id, o_head, idx_b, cur_scale_v);
    }
  }
};

// ============================================================================
// FmhaCore — one fully typed sycl-tla FMHA instantiation plus its launch.
//
// This is the same type graph `FMHAConfig<...>::run<>()` builds in the sycl-tla
// example, re-derived here so the operand pointers, head count and output base
// can be supplied per call. `Stride*` are the runtime (dynamic) forms used by
// the example: (seq, d=1, head, batch) for Q/O and (1, seq, head, batch) for V.
//
// `OneBatch` / `NoGQA` select the same scheduler specialization the sycl-tla
// example picks for a batch==1, heads_q==heads_kv problem (the fast path).
template <class Tile,
          class ElementQ, class ElementK, class ElementV, class ElementO,
          bool Causal, bool OneBatch = true, bool NoGQA = true>
struct FmhaCore {
  using ShapeQK = typename Tile::ShapeQK;
  using ShapePV = typename Tile::ShapePV;
  using ShapeOut = typename Tile::ShapeOut;
  using SubgroupLayoutQK = typename Tile::SubgroupLayoutQK;
  static constexpr int PipelineStages = Tile::kPipelineStages;

  using StrideQ = Stride<int, _1, int, int>;
  using StrideK = Stride<int, _1, int, int>;
  using StrideV = Stride<_1, int, int, int>;
  using StrideO = Stride<int, _1, int, int>;
  using StrideScaleQ = Stride<_1, int, int, int>;
  using StrideScaleK = Stride<_1, int, int, int>;
  using StrideScaleV = Stride<_1, int, int, int>;

  using ElementScale = float;

  // Per-tensor FP8 is selected exactly the way the sycl-tla example selects it:
  // all three operands are FP8, the scale element type is float, and BlockScale
  // is off. The BF16 path falls out as false and ignores the scalar scales.
  static constexpr bool is_f8_v =
      cute::is_any_of_v<ElementQ, cute::float_e5m2_t, cute::float_e4m3_t>;
  static constexpr bool PerTensorScale =
      is_f8_v && cute::is_same_v<ElementK, ElementQ> &&
      cute::is_same_v<ElementV, ElementQ> && cute::is_same_v<ElementScale, float>;
  static constexpr bool BlockScale = false;
  static constexpr bool F8kvF16mma = false;

  static constexpr int SGTileQ =
      get<0>(shape_div(ShapeQK{}, shape(SubgroupLayoutQK{})))();

  using DefaultDpasOp = XE_DPAS_TT<cute::gcd(SGTileQ, 8), float, ElementQ>;
  using DefaultBdpasOp = XE_BDPAS_TT<cute::gcd(SGTileQ, 8), float, ElementQ>;
  using MMAOperation = cute::conditional_t<BlockScale && !F8kvF16mma,
                                           DefaultBdpasOp, DefaultDpasOp>;
  using MMAOperationPV = cute::conditional_t<
      cute::is_any_of_v<ElementV, cute::float_e5m2_t, cute::float_e4m3_t>,
      MMAOperation, XE_DPAS_TT<cute::gcd(SGTileQ, 8), float, ElementV>>;
  using SubgroupLayoutPV = decltype(
      MHA_NAMESPACE::collective::get_sg_layout_pv(SubgroupLayoutQK{}));

  using TiledMMAQK =
      typename TiledMMAHelper<MMA_Atom<MMAOperation>, Layout<ShapeQK>,
                              SubgroupLayoutQK>::TiledMMA;
  using TiledMMAPV =
      typename TiledMMAHelper<MMA_Atom<MMAOperationPV>, Layout<ShapePV>,
                              SubgroupLayoutPV>::TiledMMA;

  static_assert(get<0>(ShapeOut{}) == get<0>(ShapePV{}),
                "Output tile and P*V tile differ in the Q dimension");
  static constexpr int VTiles = get<1>(ShapeOut{}) / get<1>(ShapePV{});

  static auto make_dummy_tensor(auto val, auto stride) {
    return make_tensor(make_gmem_ptr(recast_ptr<decltype(val)>(&val)),
                       make_layout(repeat<rank_v<decltype(stride)>>(1), stride));
  }

  using TensorQ = decltype(make_dummy_tensor(ElementQ{}, StrideQ{}));
  using TensorK = decltype(make_dummy_tensor(ElementK{}, StrideK{}));
  using TensorV = decltype(make_dummy_tensor(ElementV{}, StrideV{}));
  using TensorO = decltype(make_dummy_tensor(ElementO{}, StrideO{}));
  using TensorScaleQ = decltype(make_dummy_tensor(ElementScale{}, StrideScaleQ{}));
  using TensorScaleK = decltype(make_dummy_tensor(ElementScale{}, StrideScaleK{}));
  using TensorScaleV = decltype(make_dummy_tensor(ElementScale{}, StrideScaleV{}));

  using CollectiveMainloop = cutlass::fmha::collective::PhhybridFMHAFwdMainloop<
      PipelineStages, Causal, BlockScale, F8kvF16mma, PerTensorScale,
      /*PagedKV=*/false, TiledMMAQK, TiledMMAPV, VTiles,
      TensorQ, TensorK, TensorV,
      TensorScaleQ, TensorScaleK, TensorScaleV,
      void, void, void>;

  using CollectiveEpilogue = MHA_NAMESPACE::collective::FMHAFwdEpilogue<
      CollectiveMainloop, ShapeOut, TensorO, void, void,
      cute::XeStoreCachePolicy::kWT_WB_WB>;

  using ProblemShapeType = MHA_NAMESPACE::kernel::FMHAProblemShape<false>;
  using SchedulerSpec = MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<
      OneBatch, NoGQA, Causal, /*GqaFusion=*/false, /*DisablePrefetchV=*/false,
      MHA_NAMESPACE::kernel::fmha_gqa_disable_kv_prefetch<ShapeQK>(),
      /*InterleaveCausalQTiles=*/false>;
  using FMHAKernel = PhhybridFMHAFwdKernel<
      ProblemShapeType, CollectiveMainloop, CollectiveEpilogue, SchedulerSpec>;

  // Launch one FMHA over `heads` heads starting at operand/output head offset
  // `head_offset`. Operand batch stride is `head_stride * heads` (compact) for
  // the FP8 path and `head_stride * total_heads` for the BF16 view into the
  // original tensor, so it is passed in rather than derived.
  struct LaunchArgs {
    const void* q;
    const void* k;
    const void* v;
    void* o;
    int heads;             // num_heads_q == num_heads_kv (MHA)
    // Element strides of each operand as already offset to this call's first
    // head. The kernel indexes heads/batches through these, so the layout is
    // whatever the caller describes — HND, NHD, or a strided view of either.
    Strides3 q_str, k_str, v_str, o_str;
    float scale_q = 1.0f;
    float scale_k = 1.0f;
    float scale_v = 1.0f;
    const float* scale_q_ptr = nullptr;
    const float* scale_k_ptr = nullptr;
    const float* scale_v_ptr = nullptr;
    const int* head_map = nullptr;
  };

  static void launch(const Options& opt, const LaunchArgs& a) {
    const int H = a.heads;

    ProblemShapeType shape{};
    shape.batch = opt.batch;
    shape.num_heads_q = H;
    shape.num_heads_kv = H;
    shape.seq_len_qo = opt.seq_len_qo;
    shape.seq_len_kv = opt.seq_len_kv;
    shape.seq_len_kv_cache = 0;
    shape.head_size_qk = opt.head_dim;
    shape.head_size_vo = opt.head_dim;

    // TLA tensor mode order: Q/K/O are (seq, d, head, batch), V is
    // (d, seq, head, batch).
    StrideQ dQ = make_stride(a.q_str.s, _1{}, a.q_str.h, a.q_str.b);
    StrideK dK = make_stride(a.k_str.s, _1{}, a.k_str.h, a.k_str.b);
    StrideV dV = make_stride(_1{}, a.v_str.s, a.v_str.h, a.v_str.b);
    StrideO dO = make_stride(a.o_str.s, _1{}, a.o_str.h, a.o_str.b);

    cutlass::KernelHardwareInfo hw_info;
    hw_info.sm_count =
        cutlass::KernelHardwareInfo::query_device_multiprocessor_count(
            hw_info.device_id);

    typename FMHAKernel::Arguments arguments{
        {shape,
         static_cast<const ElementQ*>(a.q), dQ,
         static_cast<const ElementK*>(a.k), dK,
         static_cast<const ElementV*>(a.v), dV,
         static_cast<ElementO*>(a.o), dO,
         a.scale_k, a.scale_v, a.scale_q,
         nullptr, StrideScaleQ{},
         nullptr, StrideScaleK{},
         nullptr, StrideScaleV{},
         32,
         a.scale_k_ptr,
         a.scale_v_ptr,
         a.scale_q_ptr,
         a.head_map},
        {static_cast<float>(opt.softmax_scale), nullptr, 0, nullptr},
        {},
        hw_info};

    if (!FMHAKernel::can_implement(arguments)) {
      throw std::runtime_error("phhybrid: FMHA can_implement failed");
    }

    auto params = FMHAKernel::to_underlying_arguments(
        arguments, /*workspace=*/nullptr);

    namespace syclex = sycl::ext::oneapi::experimental;

    dim3 const block = FMHAKernel::get_block_shape();
    dim3 const grid = FMHAKernel::get_grid_shape(params);
    int smem_size = FMHAKernel::SharedStorageSize;

    const auto sycl_block = compat::dim3(block.x, block.y, block.z);
    const auto sycl_grid = compat::dim3(grid.x, grid.y, grid.z);

    compat::experimental::launch_properties launch_props{
        syclex::work_group_scratch_size(smem_size)};
    compat::experimental::kernel_properties kernel_props{
      syclex::sub_group_size<cute::intel::sg_size>, DEEPKLOX_GRF_PROP(512)};
    compat::experimental::launch_policy policy{sycl_grid, sycl_block,
                                               launch_props, kernel_props};

    compat::experimental::launch<
        cutlass::device_kernel<FMHAKernel>, FMHAKernel, false>(
        policy, *opt.queue, params);
  }
};

// ============================================================================
// Element type aliases shared by both paths.
// ============================================================================
using ElementFp8 = cutlass::float_e4m3_t;
using ElementBf16 = cutlass::bfloat16_t;

// Tile kinds, indexed by the `Tile` template argument of the launch helpers.
// See the tile ladder above for what each kind costs and when it wins.
enum TileKind : int {
  kTileLarge = 0, kTileHalf = 1, kTileSmall = 2, kTileQ128 = 3
};

template <int Tile>
using Fp8Tile = cute::conditional_t<
    Tile == kTileLarge, TileFp8Large,
    cute::conditional_t<Tile == kTileHalf, TileFp8Half,
        cute::conditional_t<Tile == kTileQ128, TileFp8Q128, TileFp8Small>>>;

template <int Tile>
using Bf16Tile = cute::conditional_t<
    Tile == kTileLarge, TileBf16Large,
    cute::conditional_t<Tile == kTileHalf, TileBf16Half,
        cute::conditional_t<Tile == kTileQ128, TileBf16Q128, TileBf16Small>>>;

template <bool Causal, int Tile = kTileLarge>
using Fp8Main = FmhaCore<Fp8Tile<Tile>, ElementFp8, ElementFp8, ElementFp8,
                         ElementBf16, Causal>;

template <bool Causal, int Tile = kTileLarge>
using Bf16Outlier = FmhaCore<Bf16Tile<Tile>, ElementBf16, ElementBf16,
                             ElementBf16, ElementBf16, Causal>;

// ============================================================================
// Per-path launches. Each returns after enqueueing its kernel on opt.queue.
// ============================================================================

// FP8 main path: heads [0, H_main) of the shared output. Operands are the
// caller's compact per-tensor-quantized FP8 tensors over H_main heads, laid out
// per opt.fp8_nhd (which may differ from the output layout).
template <bool Causal = false, int Tile = kTileLarge>
inline void launch_fp8_main(const Options& opt) {
  using Core = Fp8Main<Causal, Tile>;
  const int D = opt.head_dim;
  const Strides3 q = compact_strides(opt.fp8_nhd, opt.heads_main, opt.seq_len_qo, D);
  const Strides3 kv = compact_strides(opt.fp8_nhd, opt.heads_main, opt.seq_len_kv, D);
  typename Core::LaunchArgs a{};
  a.q = opt.q_fp8;
  a.k = opt.k_fp8;
  a.v = opt.v_fp8;
  a.o = opt.o;  // head offset 0 when head_map is provided
  a.heads = opt.heads_main;
  a.q_str = q;
  a.k_str = kv;
  a.v_str = kv;
  a.o_str = {opt.o_stride_s, opt.o_stride_h, opt.o_stride_b};
  a.scale_q = opt.scale_q;
  a.scale_k = opt.scale_k;
  a.scale_v = opt.scale_v;
  a.scale_q_ptr = opt.scale_q_ptr;
  a.scale_k_ptr = opt.scale_k_ptr;
  a.scale_v_ptr = opt.scale_v_ptr;
  a.head_map = opt.head_map;
  Core::launch(opt, a);
}

// BF16 outlier path: heads [H_main, H) of the shared output. Operands are views
// into the caller's full H-head BF16 tensors, advanced by H_main *head* strides
// — which is H_main*S*D for HND but only H_main*D for NHD, so the offset comes
// from the reported pitch rather than a layout-specific formula. The batch
// stride stays the FULL tensor stride so batch > 1 skips the main heads too.
// No copy and no transpose in either layout.
template <bool Causal = false, int Tile = kTileLarge>
inline void launch_bf16_outlier(const Options& opt) {
  using Core = Bf16Outlier<Causal, Tile>;
  const Strides3 qo = {opt.q_stride_s, opt.q_stride_h, opt.q_stride_b};
  const Strides3 k = {opt.k_stride_s, opt.k_stride_h, opt.k_stride_b};
  const Strides3 v = {opt.v_stride_s, opt.v_stride_h, opt.v_stride_b};
  const Strides3 o = {opt.o_stride_s, opt.o_stride_h, opt.o_stride_b};
  const long hm = opt.heads_main;
  typename Core::LaunchArgs a{};
  a.q = (const ElementBf16*)opt.q_bf16 + hm * qo.h;
  a.k = (const ElementBf16*)opt.k_bf16 + hm * k.h;
  a.v = (const ElementBf16*)opt.v_bf16 + hm * v.h;
  a.o = (ElementBf16*)opt.o + hm * o.h;
  a.heads = opt.heads_outlier;
  a.q_str = qo;
  a.k_str = k;
  a.v_str = v;
  a.o_str = o;
  Core::launch(opt, a);
}

// Both paths, back to back on the caller's stream, into one output buffer.
template <bool Causal = false, int Fp8Tile_ = kTileLarge, int Bf16Tile_ = kTileLarge>
inline void launch_hybrid(const Options& opt) {
  if (opt.heads_main > 0) launch_fp8_main<Causal, Fp8Tile_>(opt);
  if (opt.heads_outlier > 0) launch_bf16_outlier<Causal, Bf16Tile_>(opt);
}

}  // namespace phhybrid
