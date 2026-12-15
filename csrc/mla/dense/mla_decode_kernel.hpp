/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include "../../register_policy.h"

#include "../../namespace_config.h"
#include "../../flash.h"
#include "../../utils.h"

#include "cutlass/kernel_hardware_info.h"
#include "cutlass/util/packed_stride.hpp"
#include "cutlass/util/device_memory.h"
#include "cutlass/util/sycl_event_manager.hpp"

#include "cute/algorithm/functional.hpp"
#include "cute/algorithm/gemm.hpp"
#include "cute/algorithm/subgroup_algorithms.hpp"

#include "reduce_splitK.hpp"
#include "mha/xe_3/utils/mha_copy_slm.hpp"

#include "mla_tile_scheduler.hpp"

#include "utils/mha_utils.hpp"

namespace cutlass::fmha::kernel {
template <
    class ProblemShape_,
    bool PagedKV_,
    bool CausalMask_,
    bool LocalMask_,
    bool Sink_,
    class TiledMMAQK_,
    class TiledMMAPV_,
    int VTiles_,
    class TensorQ_,
    class TensorK_,
    class TensorV_,
    class TileShapeO_,
    class TensorO_,
    class TensorLSE_,
    class TileScheduler_>
class MlaDecodeKernel {
 public:
  //
  // Type Aliases
  //
  using ProblemShape = ProblemShape_;
  using VariableLength = MHA_NAMESPACE::VariableLength;
  static constexpr bool is_var_len =
      MHA_NAMESPACE::is_variable_length_v<
          typename ProblemShape::SeqLenType>;

  // MMA types
  using TiledMMAQK = TiledMMAQK_;
  using TiledMMAPV = TiledMMAPV_;
  using TileShapeQK = decltype(TiledMMAQK{}.tile_mnk());
  using TileShapePV = decltype(TiledMMAPV{}.tile_mnk());
  using SubgroupLayoutQK = decltype(TiledMMAQK{}.get_atom_layout_mnk());
  using SGPerWG = decltype(product(
      take<1, 4>(shape(typename TiledMMAQK::ThrLayoutVMNK{}))));

  // Tensor types
  using TensorQ = TensorQ_;
  using TensorK = TensorK_;
  using TensorV = TensorV_;
  using ElementQ = typename TensorQ::element_type;
  using ElementK = typename TensorK::element_type;
  using ElementV = typename TensorV::element_type;
  using StrideQ = decltype(stride(TensorQ{}));
  using StrideK = decltype(stride(TensorK{}));
  using StrideV = decltype(stride(TensorV{}));

  // 2D tensor slices
  using TensorQ2D = decltype(TensorQ{}(append<rank_v<TensorQ>>(make_coord(_, _), 0)));
  using TensorK2D = decltype(TensorK{}(append<rank_v<TensorK>>(make_coord(_, _), 0)));
  using TensorV2D = decltype(TensorV{}(append<rank_v<TensorV>>(make_coord(_, _), 0)));

  // Copy operations
  using TiledCopyQ = decltype(make_block_2d_copy_A(TiledMMAQK{}, TensorQ2D{}));
  using TiledCopyK = decltype(make_block_2d_copy_B(TiledMMAQK{}, TensorK2D{}));
  using TiledCopyV = decltype(make_block_2d_copy_B(TiledMMAPV{}, TensorV2D{}));

  // Fragment types for QK GEMM
  template <typename TiledMMA>
  using FragC = decltype(TiledMMA{}.get_slice(0).partition_sg_fragment_C(
      make_identity_tensor(select<0, 1>(TiledMMA{}.tile_mnk()))));

  using FragS = FragC<TiledMMAQK>;
  using FragSRow = decltype(reduce<1>(FragS{}, sycl::plus<void>{}));
  using FragSCol = decltype(reduce<0>(FragS{}, sycl::plus<void>{}));
  using ElementS = typename TiledMMAQK::ValTypeD;

  // Fragment types for PV GEMM
  using SingleFragA = FragC<TiledMMAPV>;
  using FragA = expand_sg_fragment_t<SingleFragA, 1, VTiles_>;
  using FragARow = decltype(reduce<1>(FragA{}, sycl::plus<void>{}));
  using ElementA = typename TiledMMAPV::ValTypeD;

  // Tile scheduler
  using TileScheduler = TileScheduler_;
  using TileSchedulerParams = typename TileScheduler::Params;

  // Output tensor types
  using TileShapeO = TileShapeO_;
  using TensorO = TensorO_;
  using TensorO2D = decltype(TensorO{}(append<rank_v<TensorO>>(make_coord(_, _), 0)));
  using ElementO = typename TensorO::value_type;
  using StrideO = decltype(stride(TensorO{}));

  using TensorLSE = TensorLSE_;
  using TensorLSE2D = conditional_t<
      is_void_v<TensorLSE>,
      void,
      decltype(TensorLSE{}(append<rank_v<TensorLSE>>(make_coord(_, _), 0)))>;
  using ElementLSE = conditional_t<
      is_void_v<TensorLSE>,
      void,
      typename TensorLSE::value_type>;

  // Static constants
  static constexpr bool is_paged = PagedKV_;
  static constexpr bool CausalMask = CausalMask_;
  static constexpr bool LocalMask = LocalMask_;
  static constexpr bool Sink = Sink_;
  static constexpr int VTiles = VTiles_;
  static constexpr bool Fp8KV = is_any_of_v<ElementK, float_e5m2_t, float_e4m3_t>;
  using ElementSink = ElementQ;

  // Epilogue reduction types
  using ReduceK = decltype(size<3>(typename TiledMMAPV::ThrLayoutVMNK{}));
  using SGTileShapeA = decltype(atuple_coshape(FragA{}.tv_layout()));
  using ReduceSGQ = decltype(cute::gcd(get<0>(SGTileShapeA{}), ReduceK{}));

  static auto reduce_sg_v_helper() {
    constexpr auto v_total_sg = get<1>(SGTileShapeA{}) / intel::_SGSize{};
    constexpr auto v_avail_sg = ReduceK{} / ReduceSGQ{};
    return Int<
        (v_total_sg > v_avail_sg) ? cute::gcd(v_total_sg, v_avail_sg)
                                  : v_total_sg>{};
  }
  using ReduceSGV = decltype(reduce_sg_v_helper());
  using ReduceSGLayout =
      decltype(make_identity_layout(Shape<ReduceSGQ, ReduceSGV>{}));
  using SGTileShapeO =
      decltype(shape_div(take<0, 2>(SGTileShapeA{}), shape(ReduceSGLayout{})));
  using ReduceFragA = decltype(make_subgroup_tensor<ElementA>(
      make_layout(select<1, 0>(SGTileShapeO{}), Stride<E<1>, E<0>>{})));
  using ReduceFragARow = decltype(reduce<1>(ReduceFragA{}, sycl::plus<void>{}));

  // Output copy operation
  static auto default_tiled_copy_O_helper() {
    if constexpr (ReduceK{} == _1{})
      return make_block_2d_copy_D(TiledMMAPV{}, TensorO2D{});
    else
      return make_block_2d_copy_D_subtiled(
          TiledMMAPV{},
          ReduceFragA{}.tv_layout(),
          ReduceSGLayout{},
          TensorO2D{});
  }
  using TiledCopyO = decltype(default_tiled_copy_O_helper());

  // Mainloop parameters
  struct MainloopArguments {
    ElementS scale;
    void* scale_k;
    void* scale_v;
    int const* ptr_page_table;
    int page_size;
    int max_pages_per_seq;
    int total_seqlen_kv;
    int window_size_left;
    int window_size_right;
  };
  using MainloopParams = MainloopArguments;

  // Epilogue parameters (stateless)
  struct EpilogueArguments {};
  struct EpilogueParams {};

  // Shared memory storage
  struct MainloopSharedStorage {};

  using AlignedSGTileA_Q =
      C<((size<0>(SGTileShapeA{}) + intel::sg_size - 1) / intel::sg_size) *
        intel::sg_size>;
  struct EpilogueSharedStorageNone {};
  struct EpilogueSharedStorageReduceK {
    cute::array<ElementA, size(SGTileShapeA{}) * SGPerWG{}> a_data;
    cute::array<ElementA, AlignedSGTileA_Q{} * SGPerWG{}> a_sum_data,
        a_max_data;
  };
  using EpilogueSharedStorage = conditional_t<
      (ReduceK{} > _1{}),
      EpilogueSharedStorageReduceK,
      EpilogueSharedStorageNone>;

  union SharedStorage {
    MainloopSharedStorage mainloop;
    EpilogueSharedStorage epilogue;
  };

  static constexpr int SharedStorageSize =
      is_empty_v<SharedStorage> ? size_t(0) : sizeof(SharedStorage);

  static constexpr int max_num_kv_splits = SGPerWG::value * intel::sg_size;
  static constexpr int dpas_max_repeat_count = 8;

  // Device side arguments
  struct KernelArguments {
    ProblemShape shape;
    const ElementQ* Q;
    StrideQ dQ;
    const ElementK* K;
    StrideK dK;
    const ElementV* V;
    StrideV dV;
    // when splitKV enabled, this is actually Oaccum
    ElementO* O;
    StrideO dO;
    // only used when splitKV enabled
    ElementLSE* exp_sums;
    StrideO dExp_sums;
    ElementLSE* max_logits;
    StrideO dMax_logits;
    ElementLSE *softmax_lse;
    StrideO dSoftmax_lse;

    const ElementSink* sm_sink;
  };
  using KernelParams = KernelArguments;

  struct Arguments {
    KernelArguments kernel{};
    MainloopArguments mainloop{};
    EpilogueArguments epilogue{};
    KernelHardwareInfo hw_info{};
    int num_kv_splits = -1;  // no split by default
  };

  // Kernel entry point API
  struct Params {
    KernelParams kernel;
    MainloopParams mainloop;
    EpilogueParams epilogue;
    TileSchedulerParams scheduler;
  };

  //
  // Methods
  //

  static Params
  to_underlying_arguments(Arguments const& args, void* workspace) {
    constexpr double kLog2e = 1.4426950408889634074;
    ElementS scaled = args.mainloop.scale * static_cast<ElementS>(kLog2e);
    return {
        args.kernel,
        MainloopParams{
            scaled,
            args.mainloop.scale_k,
            args.mainloop.scale_v,
            args.mainloop.ptr_page_table,
            args.mainloop.page_size,
            args.mainloop.max_pages_per_seq,
            args.mainloop.total_seqlen_kv,
            args.mainloop.window_size_left,
            args.mainloop.window_size_right},
        {},
        TileScheduler::to_underlying_arguments(
            args.kernel.shape, args.hw_info, TileShapeO{}, args.num_kv_splits)};
  }

  static bool can_implement(Arguments const& args) {
    if (args.kernel.shape.seq_len_qo > 1) {
      // decode only
      return false;
    }

    if (args.num_kv_splits > max_num_kv_splits) {
      return false;
    }

    return true;
  }

  static int get_workspace_size(Arguments const& args) { return 0; }

  static cutlass::Status initialize_workspace(
      Arguments const& args,
      void* workspace = nullptr,
      cudaStream_t stream = nullptr,
      CudaHostAdapter* cuda_adapter = nullptr) {
    return Status::kSuccess;
  }

  static dim3 get_grid_shape(Params const& params) {
    return TileScheduler::template get_grid_shape<SGPerWG::value>(
        params.scheduler);
  }

  static dim3 get_block_shape() {
    return dim3(SGPerWG::value * intel::sg_size, 1, 1);
  }

  CUTLASS_DEVICE
  static Shape<int, int> get_sequence_length_shape(
      ProblemShape const& problem_shape, int const& batch) {
    if constexpr (is_var_len) {
      auto q_len = MHA_NAMESPACE::apply_variable_length(
          Shape<VariableLength>{problem_shape.seq_len_qo}, batch);
      return Shape<int, int>{
          get<0>(q_len), problem_shape.seq_len_kv.cumulative_length[batch]};
    } else {
      return Shape<int, int>{
          problem_shape.seq_len_qo, problem_shape.seq_len_kv};
    }
  }

  // Single step of blocked softmax.
  CUTLASS_DEVICE
  static FragSRow softmax(
      ElementS scale,
      bool first_block,  // First softmax block?
      FragS& tS,         // Softmax src/dst block
      FragSRow& tS_max,  // Softmax row-wise max accumulator
      FragSRow& tS_sum,  // Softmax row-wise sum accumulator
      FragA& tA) {       // O accumulator (for rescaling)

    /* Compute row-wise maxima for this block */
    auto tS_bmax = reduce<1>(tS, sycl::maximum{});

    FragSRow rescale;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS_max.size(); i++) {
      ElementS new_max = sycl::max(tS_max(i), scale * tS_bmax(i));
      rescale(i) = sycl::native::exp2(tS_max(i) - new_max);
      tS_max(i) = new_max;
    }

    /* Scale S and subtract maxima, then exponentiate */
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS.size(); i++)
      tS(i) = sycl::native::exp2(scale * tS(i) - broadcast<0>(tS_max, tS, i));

    /* Rescale existing S sums */
    if (!first_block) {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < tS_sum.size(); i++) {
        tS_sum(i) *= rescale(i);
      }
    }

    /* Update sums */
    auto tS_bsum = reduce<1>(tS, sycl::plus<void>{});
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS_sum.size(); i++)
      tS_sum(i) += tS_bsum(i);

    return rescale;
  }

  template <typename QVCoord>
  CUTLASS_DEVICE void run_mainloop(
      MainloopParams const& ml_params,
      TensorQ2D const& Q_2D,  // (q,d)
      TensorK2D const& K_2D,  // (k,d)
      TensorV2D const& V_2D,  // (d,k)
      FragA& tArA,            // Output accumulator (q,v)
      FragARow& tA_max,       // Softmax row-wise max accumulator
      FragARow& tA_sum,       // Softmax row-wise sum accumulator
      QVCoord blk_qv,         // WG tile indices: (Q,V)
      int const& idx_b,       // WG tile indices: (B)
      int blk_k0,             // K block range: [K0,K1)
      int blk_k1,
      int total_blk,  // Total # of K blocks
      int thr_id,
      int seq_len,
      int full_tile_offset,
      int discard_seq_coord) {
    using namespace sycl::ext::oneapi::this_work_item;

    auto tile_shape_v =
        make_shape(get<1>(TileShapePV{}) * C<VTiles>{}, get<2>(TileShapePV{}));

    /* Create proxy coordinate tensors for Q/K/P/V */
    Tensor cQ = make_identity_tensor(Q_2D.shape());               // (q,d)
    Tensor cK = make_identity_tensor(K_2D.shape());               // (k,d)
    Tensor cV = make_identity_tensor(V_2D.shape());               // (v,k)
    Tensor cP = make_identity_tensor(take<0, 2>(TileShapeQK{}));  // (q,k)

    /* Partition global tensors into workgroup tiles */
    Tensor gQ = local_tile(
        cQ, TileShapeQK{}, append(blk_qv, _), Step<_1, X, _1>{});  // (q,d,D)
    Tensor gK = local_tile(
        cK,
        TileShapeQK{},
        make_coord(_, _, _),
        Step<X, _1, _1>{});  // (k,d,K,D)
    Tensor gV =
        local_tile(cV, tile_shape_v, make_coord(get<1>(blk_qv), _));  // (v,k,K)
    Tensor gV_split = local_tile(
        gV,
        TileShapePV{},
        make_coord(_, _, 0),
        Step<X, _1, _1>{});  // (v,k,VV,K)

    /* Create global -> register copies */
    TiledCopyQ copy_q{Q_2D};
    TiledCopyK copy_k{K_2D};
    TiledCopyV copy_v{V_2D};

    /* Create MMAs */
    TiledMMAQK mma_qk{};
    TiledMMAPV mma_pv{};

    /* Slice TiledCopy/TiledMMA operations down to work-item level */
    auto thr_copy_q = copy_q.get_slice(thr_id);
    auto thr_copy_k = copy_k.get_slice(thr_id);
    auto thr_copy_v = copy_v.get_slice(thr_id);
    auto thr_mma_qk = mma_qk.get_slice(thr_id);
    auto thr_mma_pv = mma_pv.get_slice(thr_id);

    /* Partition coordinate tensors for copy */
    auto tQgQ = thr_copy_q.partition_S(gQ);        // (atom_val,q',d',D)
    auto tKgK = thr_copy_k.partition_S(gK);        // (atom_val,k',d',K,D)
    auto tVgV = thr_copy_v.partition_S(gV_split);  // (atom_val,v',k',VV,K)

    /* Create register fragments for MMA and copies */
    auto tQrQ = thr_copy_q.partition_sg_fragment_D(gQ(_, _, 0));
    auto tSrQ = thr_mma_qk.partition_sg_fragment_A(gQ(_, _, 0));

    auto tKrK = thr_copy_k.partition_sg_fragment_D(gK(_, _, 0, 0));
    auto tSrK = thr_mma_qk.partition_sg_fragment_B(gK(_, _, 0, 0));

    auto tSrS = thr_mma_qk.partition_sg_fragment_C(cP);
    auto tArP = thr_mma_pv.partition_sg_fragment_A(cP);

    auto tVrV = thr_copy_v.partition_sg_fragment_D(gV_split(_, _, 0, 0));
    auto tArV = thr_mma_pv.partition_sg_fragment_B(gV_split(_, _, 0, 0));

    /* Create TiledCopy objects for prefetches */
    auto prefetch_q = make_block_2d_prefetch(copy_q);
    auto prefetch_k = make_block_2d_prefetch(copy_k);
    auto prefetch_v =
        make_block_2d_prefetch<SGPerWG::value>(tile_shape_v, V_2D);

    /* Partition global tensors for prefetch */
    auto pQgQ = prefetch_q.get_slice(thr_id).partition_S(gQ);
    auto pKgK = prefetch_k.get_slice(thr_id).partition_S(gK);
    auto pVgV = prefetch_v.get_slice(thr_id).partition_S(gV);

    // ------
    // Kernel
    // ------

    // PagedKV
    int tiles_per_page = ml_params.page_size / get<1>(TileShapeQK{});
    int tile_idx = blk_k0;
    int b_offset = idx_b * ml_params.max_pages_per_seq;
    if constexpr (is_paged) {
      int page_local_idx = tile_idx * get<1>(TileShapeQK{}) / ml_params.page_size;
      tile_idx =
          ml_params.ptr_page_table[b_offset + page_local_idx] * tiles_per_page +
          tile_idx % tiles_per_page;
    }

    /* Initialization steps for first block: Q/K prefetch, O init */
    for (int D = 0; D < size<3>(pQgQ); D++) {
      prefetch(prefetch_q, pQgQ(_, _, _, D));
    }

    for (int D = 0; D < size<4>(pKgK); D++) {
      prefetch(prefetch_k, pKgK(_, _, _, tile_idx, D));
    }

    clear(tArA);
    fill(tA_max, cutlass::platform::numeric_limits<ElementA>::lowest());
    clear(tA_sum);

    /* Check if */
    bool check_remainder_k = (seq_len % get<1>(TileShapeQK{}) != 0);

    // FP8 KV Scale: Currently we only support per-tensor scale for KV
    float scale_k = 1.f, scale_v = 1.f;
    if constexpr (Fp8KV) {
      scale_k = *static_cast<const float*>(ml_params.scale_k);
      scale_v = *static_cast<const float*>(ml_params.scale_v);
    }

    /* Main loop, blocked in k. */
    int next_tile_idx = 0;
    for (int K = blk_k0; K < blk_k1; K++) {
      /* Split barrier to keep threads together */
      // barrier_arrive(ScopeWorkgroup);

      auto tKgK_cache =
          is_paged ? tKgK(_, _, _, tile_idx, _) : tKgK(_, _, _, K, _);
      auto tVgV_cache =
          is_paged ? tVgV(_, _, _, _, tile_idx) : tVgV(_, _, _, _, K);

      /* GEMM 1: S = K * Q */
      clear(tSrS); /* TODO: fuse w/ initial gemm call */
      for (int D = 0; D < size<4>(tKgK); D++) {
        copy(copy_q, tQgQ(_, _, _, D), tQrQ);
        copy(copy_k, tKgK_cache(_, _, _, D), tKrK);

        reorder(tQrQ, tSrQ);
        reorder(tKrK, tSrK);
        if constexpr (Fp8KV) {
          for (int i = 0; i < tSrK.size(); ++i) {
            tSrK(i) =
                static_cast<ElementQ>(scale_k * static_cast<float>(tSrK(i)));
          }
        }

        cute::gemm(mma_qk, tSrQ, tSrK, tSrS);
      }

      /* V prefetch for GEMM 2 */
      prefetch(prefetch_v, pVgV(_, _, _, tile_idx));

      /* Local/sliding window masking */
      if constexpr (LocalMask) {
        // For decode, all packed GQA heads share the same KV position
        // (seq_len_kv - 1). Use a fixed decode row for all elements.
        int decode_row = seq_len - 1 - full_tile_offset;
        Tensor cPgP = make_identity_tensor(make_shape(seq_len, seq_len));
        Tensor gP = local_tile(
            cPgP, take<0, 2>(TileShapeQK{}), make_coord(get<0>(blk_qv), K));
        auto cS_thread = thr_mma_qk.partition_C(gP);
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < tSrS.size(); ++i) {
          int col_idx = get<1>(cS_thread(i)) - full_tile_offset;
          bool left_mask = col_idx < decode_row - ml_params.window_size_left;
          bool right_mask = col_idx > decode_row + ml_params.window_size_right;
          if (left_mask || right_mask) {
            tSrS(i) = ElementS(-INFINITY);
          }
        }
      }

      /* k masking for remainder tiles */
      if (check_remainder_k && K == blk_k1 - 1) {
        FragSCol k_rem_mask;
        int k = get<0>(tKgK(0, 0, 0, K, 0)) + get_sub_group().get_local_id()[0];
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < k_rem_mask.size(); i++, k += intel::sg_size) {
          k_rem_mask(i) =
              (k < seq_len) ? ElementS(sycl::nan(0u)) : ElementS(-INFINITY);
        }
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < tSrS.size(); i++) {
          tSrS(i) = sycl::fmin(tSrS(i), broadcast<1>(k_rem_mask, tSrS, i));
        }
      }

      /* Apply softmax and scaling */
      auto rescale = softmax(ml_params.scale, K == blk_k0, tSrS, tA_max, tA_sum, tArA);
      reorder(tSrS, tArP);

      /* GEMM 2: A += P * V, split in v dimension */
      CUTLASS_PRAGMA_UNROLL
      for (int VV = 0; VV < VTiles; VV++) {
        copy(copy_v, tVgV_cache(_, _, _, VV), tVrV);

        // Mask V at invalid K positions for the remainder tile.
        // Prevents 0 * NaN = NaN in PV GEMM when the KV cache has NaN/garbage
        // values at positions beyond the actual sequence length.
        if (check_remainder_k && K == blk_k1 - 1) {
          auto tVgV_k_coord = tVgV(_, _, _, VV, K);
          int k_base = K * int(get<1>(TileShapeQK{}));
          int k_valid = seq_len - k_base;
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < tVrV.size(); i++) {
            if (int(get<1>(tVgV_k_coord(i))) - k_base >= k_valid) {
              tVrV(i) = ElementK(0);
            }
          }
        }

        reorder(tVrV, tArV);

        if (K != blk_k0) {
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < tArA.size() / VTiles; i++)
            tArA(_,_,_,VV)(i) *= broadcast<0>(rescale, tArA, i);
        }

        if constexpr (Fp8KV) {
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < tArV.size(); ++i) {
            tArV(i) =
                static_cast<ElementQ>(scale_v * static_cast<float>(tArV(i)));
          }
        }
        cute::gemm(mma_pv, tArP, tArV, tArA(_, _, _, VV));
      }

      MHA_NAMESPACE::collective::barrier();

      // next tile_idx
      next_tile_idx = K + 1;
      if constexpr (is_paged) {
        int next_page_local_idx =
            next_tile_idx * get<1>(TileShapeQK{}) / ml_params.page_size;
        if (next_page_local_idx < ml_params.max_pages_per_seq) {
          next_tile_idx =
              ml_params.ptr_page_table[b_offset + next_page_local_idx] *
                  tiles_per_page +
              next_tile_idx % tiles_per_page;
        } else {
          // set to last page
          next_tile_idx = ml_params.max_pages_per_seq * tiles_per_page - 1;
        }
      }
      tile_idx = next_tile_idx;

      /* K prefetch */
      for (int D = 0; D < size<4>(pKgK); D++) {
        prefetch(prefetch_k, pKgK(_, _, _, tile_idx, D));
      }

      // barrier_wait(ScopeWorkgroup);
    }
  }

  // Reduce k-blocks of A and A_sum across WG, if needed.
  template <typename FragA_, typename FragARow_>
  CUTLASS_DEVICE decltype(auto) reduce_A(
      EpilogueSharedStorage& shared,
      FragA_& tArA,
      FragARow_& tA_max,
      FragARow_& tA_sum,
      int thr_id) {
    using namespace sycl::ext::oneapi::this_work_item;

    if constexpr (ReduceK{} == _1{}) {
      return std::make_tuple(tArA, tA_max, tA_sum, true);
    } else {
      auto thr_vak = group<1, 3>(TiledMMAPV{}.get_thr_layout_vmnk())
                         .get_flat_coord(assert_uniform(thr_id));
      auto a_tile = get<1>(thr_vak);
      auto k_blk = get<2>(thr_vak);

      auto shape_A =
          append(append(SGTileShapeA{}, ReduceK{}), SGPerWG{} / ReduceK{});
      auto shape_A_row = make_shape(
          get<0>(SGTileShapeO{}),
          shape(ReduceSGLayout{}),
          ReduceK{},
          SGPerWG{} / ReduceK{});

      auto sA_layout = group<2, 4>(flat_divide(
          make_ordered_layout(shape_A, Step<_1, _0, _2, _3>{}),
          SGTileShapeO{}));
      auto sA_row_stride = make_stride(
          _1{},
          make_stride(get<0>(shape_A_row), _0{}),
          AlignedSGTileA_Q{},
          AlignedSGTileA_Q{} * ReduceK{});
      auto sA_row_layout = make_layout(shape_A_row, sA_row_stride);

      auto basis2 = make_basis_like(SGTileShapeO{});
      auto sA_coords = make_layout(
          append(SGTileShapeO{}, shape(ReduceSGLayout{})),
          append(basis2, product_each(zip(SGTileShapeO{}, basis2))));

      auto sA = make_tensor(
          make_smem_ptr<ElementA>(&shared.a_data), sA_layout);
      auto sA_max = make_tensor(
          make_smem_ptr<ElementA>(&shared.a_max_data), sA_row_layout);
      auto sA_sum = make_tensor(
          make_smem_ptr<ElementA>(&shared.a_sum_data), sA_row_layout);

      copy_block_r2s(tA_max, sA_max(_, _, k_blk, a_tile));
      barrier_arrive(ScopeWorkgroup, SemanticsRelease | SemanticsWGMemory);
      copy_block_r2s(tA_sum, sA_sum(_, _, k_blk, a_tile));
      copy_block_r2s(tArA, sA(_, _, _, k_blk, a_tile), sA_coords);

      bool active = (k_blk < size(ReduceSGLayout{})) ||
                    (ReduceK{} == size(ReduceSGLayout{}));

      barrier_wait(ScopeWorkgroup, SemanticsAcquire | SemanticsWGMemory);
      barrier_arrive(ScopeWorkgroup, SemanticsRelease | SemanticsWGMemory);

      ReduceFragA rA;
      ReduceFragARow rA_sum, rA_max, rA_kmax[ReduceK{}];

      if (active) {
        CUTLASS_PRAGMA_UNROLL
        for (int kr = 0; kr < ReduceK{}; kr++) {
          copy_block_s2r(sA_max(_, k_blk, kr, a_tile), rA_kmax[kr]);
        }

        rA_max = rA_kmax[0];
        for (int kr = 1; kr < ReduceK{}; kr++) {
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < rA_max.size(); i++) {
            rA_max(i) = cute::max(rA_max(i), rA_kmax[kr](i));
          }
        }

        for (int kr = 0; kr < ReduceK{}; kr++) {
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < rA_max.size(); i++) {
            rA_kmax[kr](i) =
                sycl::native::exp2(rA_kmax[kr](i) - rA_max(i));
          }
        }
      }

      barrier_wait(ScopeWorkgroup, SemanticsAcquire | SemanticsWGMemory);

      if (active) {
        clear(rA_sum);
        CUTLASS_PRAGMA_UNROLL
        for (int kr = 0; kr < ReduceK{}; kr++) {
          ReduceFragARow rA_sum_read;
          copy_block_s2r(sA_sum(_, k_blk, kr, a_tile), rA_sum_read);
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < rA_sum_read.size(); i++) {
            rA_sum(i) += rA_sum_read(i) * rA_kmax[kr](i);
          }
        }

        clear(rA);
        CUTLASS_PRAGMA_UNROLL
        for (int kr = 0; kr < ReduceK{}; kr++) {
          ReduceFragA rA_read;
          copy_block_s2r(
              sA(_, _, k_blk, kr, a_tile), sA_coords(_, _, 0), rA_read);
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < rA_read.size(); i++) {
            rA(i) += rA_read(i) * broadcast<0>(rA_kmax[kr], rA, i);
          }
        }
      }
      return std::make_tuple(rA, rA_max, rA_sum, active);
    }
  }

  template <typename QVCoord, class TensorSink, class TensorSoftmaxLSE>
  CUTLASS_DEVICE void run_epilogue(
      EpilogueSharedStorage& epi_shared,
      TensorO2D const& O,
      FragA& tArA,
      FragARow& tA_max,
      FragARow& tA_sum,
      QVCoord blk_qv,
      int thr_id,
      int valid_heads_in_tile,
      TensorSink& tSink,
      const TensorSoftmaxLSE& softmax_lse) {
    using namespace cute;

    if constexpr (Sink) {
      int sg_id = thr_id / intel::sg_size;
      if (sg_id == 0 && thr_id < valid_heads_in_tile) {
        tA_sum(0) += sycl::native::exp2(
            static_cast<ElementA>(tSink(thr_id) * FLASH_NAMESPACE::LOG_2_E) - tA_max(0));
      }
    }

    auto [rA, rA_max, rA_sum, active] = reduce_A(epi_shared, tArA, tA_max, tA_sum, thr_id);

    if (!active) return;

    if (thr_id < valid_heads_in_tile) {
      auto head_group_start = get<0>(blk_qv) * get<0>(TileShapeO{});
      softmax_lse(head_group_start + thr_id) = rA_max(0) * FLASH_NAMESPACE::LOG_E_2 + sycl::native::log2(rA_sum(0)) * FLASH_NAMESPACE::LOG_E_2;
    }

    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < rA_sum.size(); i++)
      rA_sum(i) = ElementA(1) / rA_sum(i);

    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < rA.size(); i++)
      rA(i) *= broadcast<0>(rA_sum, rA, i);

    Tensor cO = make_identity_tensor(O.shape());
    Tensor gO = local_tile(cO, TileShapeO{}, blk_qv);

    TiledCopyO copy_o{O};
    auto thr_copy_o = copy_o.get_slice(thr_id);
    auto tOrO = thr_copy_o.partition_sg_fragment_S(gO);
    auto tOgO = thr_copy_o.partition_D(gO);

    reorder(rA, tOrO);
    copy(copy_o, tOrO, tOgO);
  }

  CUTLASS_DEVICE
  void operator()(Params const& params, char* smem_buf) {
    using namespace sycl::ext::oneapi::this_work_item;

    SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(smem_buf);

    auto& p = params.kernel;
    ProblemShape const& s = p.shape;
    int head_group_q = s.num_heads_q / s.num_heads_kv;
    const int head_group_q_tile = get<0>(TileShapeO{});

    int thr_id = int(ThreadIdxX());
    int sub_group_id = thr_id / intel::sg_size;
    int q_sg_tile = get<0>(shape_div(TileShapeQK{}, shape(SubgroupLayoutQK{})));

    auto cS = make_identity_tensor(take<0, 2>(TiledMMAQK{}.tile_mnk()));
    auto tScS = TiledMMAQK{}.get_slice(thr_id).partition_C(cS);
    auto q_offset_wi = get<0>(tScS(0));
    auto q_offset_sg = group_broadcast(
        sycl::ext::oneapi::this_work_item::get_sub_group(), q_offset_wi, 0);

    TileScheduler tile_scheduler{params.scheduler};
    auto num_kv_splits = params.scheduler.num_kv_splits_;

    CUTLASS_PRAGMA_NO_UNROLL
    for (; tile_scheduler.is_valid(); ++tile_scheduler) {
      auto [blk_q, blk_v, head, idx_b, idx_kv_split] =
          tile_scheduler.get_block_coord();  // (Q,V,h_k,b,id_split)
      auto blk_qv = make_coord(blk_q, blk_v);

      auto sequence_length_shape = get_sequence_length_shape(s, idx_b);
      auto [seq_len_qo, seq_len_kv] = sequence_length_shape;
      // For decode, the Q tile dimension packs GQA heads (not sequence tokens).
      // Check against head_group_q instead of seq_len_qo (which is always 1).
      if (blk_q * head_group_q_tile >= head_group_q) continue;
      int head_group_start = blk_q * head_group_q_tile;
      int valid_heads_in_tile =
        cute::min(head_group_q - head_group_start, head_group_q_tile);

      auto offset = cute::min(seq_len_qo, seq_len_kv);
      auto discard_seq_coord = seq_len_qo - offset;
      auto full_tile_offset = seq_len_kv - offset;
      int seq_coord =
          cute::min(seq_len_qo, (blk_q * head_group_q_tile / head_group_q + q_offset_sg));

      if (CausalMask && seq_coord < discard_seq_coord)
        continue;
      // For decode window_size_right doesn't have effect
      const int seq_len = seq_len_kv;
      const int k_block0 =
          LocalMask
              ? cute::max(seq_len - 1 - params.mainloop.window_size_left, 0) /
                    get<1>(TileShapeQK{})
              : 0;
      const int k_blocks = cute::ceil_div(seq_len, get<1>(TileShapeQK{}));
      const int windowed_k_blocks = k_blocks - k_block0;

      int offset_q = 0, offset_k = 0, offset_v = 0, offset_o = 0;
      int offset_lse = 0;
      if constexpr (is_var_len) {
        auto qo_cumulative = s.seq_len_qo.cumulative_length;

        offset_q = s.num_heads_q * s.head_size_qk * qo_cumulative[idx_b];
        offset_o = s.num_heads_q * s.head_size_vo * qo_cumulative[idx_b];
        offset_lse = s.num_heads_q * qo_cumulative[idx_b];

        // for gqa packing, seq_len_qo must be 1
        seq_len_qo = 1;
      }

      // neglect seq_len_qo since it's always 1 for decode
      auto batch_dim = is_var_len ? 1 : s.batch;
      auto shape_Q =
          make_shape(head_group_q, s.head_size_qk, s.num_heads_kv, batch_dim);
      // shape
      auto total_seqlen_kv = params.mainloop.total_seqlen_kv;
      auto shape_K = make_shape(
          total_seqlen_kv, s.head_size_qk, s.num_heads_kv, is_paged ? 1 : batch_dim);
      auto shape_V = make_shape(
          s.head_size_vo, total_seqlen_kv, s.num_heads_kv,  is_paged ? 1 : batch_dim);

      auto shape_O = make_shape(head_group_q, s.head_size_vo, s.num_heads_kv, batch_dim);
      auto shape_softmax_lse = make_shape(s.num_heads_kv, head_group_q);
      auto shape_sink = make_shape(s.num_heads_kv, head_group_q);

      int num_effective_kv_blocks = windowed_k_blocks;

      if (num_effective_kv_blocks <= 0) {
        // no need computation
        continue;
      }

      auto dcQ = const_cast<ElementQ*>(p.Q + offset_q);
      auto dcK = const_cast<ElementK*>(p.K);
      auto dcV = const_cast<ElementV*>(p.V);
      auto ptrO = p.O + offset_o;
      auto ptr_softmax_lse = p.softmax_lse + offset_lse;

      auto layout_q = make_ordered_layout(shape_Q, Step<_1, _0, _2, _3>{});
      auto layout_k = make_layout(
          shape_K, make_stride(get<0>(p.dK), _1{}, get<2>(p.dK), get<3>(p.dK)));
      auto layout_v = make_layout(
          shape_V, make_stride(_1{}, get<1>(p.dV), get<2>(p.dV), get<3>(p.dV)));

      auto layout_o = make_ordered_layout(shape_O, Step<_1, _0, _2, _3>{});
      auto layout_softmax_lse = make_ordered_layout(shape_softmax_lse, Step<_1, _0>{});
      auto layout_sink = make_ordered_layout(shape_sink, Step<_1, _0>{});

      Tensor Q = make_tensor(make_gmem_ptr(dcQ), layout_q);
      Tensor K = make_tensor(make_gmem_ptr(dcK), layout_k);
      Tensor V = make_tensor(make_gmem_ptr(dcV), layout_v);
      Tensor O = make_tensor(make_gmem_ptr(ptrO), layout_o);
      Tensor sinks = make_tensor(
          make_gmem_ptr(const_cast<ElementSink*>(p.sm_sink)), layout_sink);
      Tensor softmax_lse = make_tensor(make_gmem_ptr(ptr_softmax_lse), layout_softmax_lse);

      // O accumulator types
      FragA tArA;
      FragARow tA_max, tA_sum;

      // Main loop
      int l_coord = is_var_len ? 0 : idx_b;

      int start_blk = 0;
      int end_blk = num_effective_kv_blocks;

      run_mainloop(
          params.mainloop,
          Q(_, _, head, l_coord),
          K(_, _, head, l_coord),
          V(_, _, head, l_coord),
          tArA,
          tA_max,
          tA_sum,
          blk_qv,
          idx_b,
          start_blk,
          end_blk,
          k_blocks,
          thr_id,
          seq_len,
          full_tile_offset,
          discard_seq_coord);

      if constexpr (
          !is_empty_v<MainloopSharedStorage> &&
          !is_empty_v<EpilogueSharedStorage>) {
        sycl::group_barrier(get_work_group<3>());
      }

      // Epilogue
      if constexpr (Sink) {
        auto sinks_per_kv = sinks(head, _);
        run_epilogue(
            shared_storage.epilogue,
            O(_, _, head, l_coord),
            tArA,
            tA_max,
            tA_sum,
            blk_qv,
            thr_id,
            valid_heads_in_tile,
            sinks_per_kv,
            softmax_lse(head, _));
      } else {
        run_epilogue(
            shared_storage.epilogue,
            O(_, _, head, l_coord),
            tArA,
            tA_max,
            tA_sum,
            blk_qv,
            thr_id,
            valid_heads_in_tile,
            sinks,
            softmax_lse(head, _));
      }
    }
  }
};

template <
    class ProblemShape_,
    bool PagedKV_,
    bool CausalMask_,
    bool LocalMask_,
    bool Sink_,
    class TiledMMAQK_,
    class TiledMMAPV_,
    int VTiles_,
    class TensorQ_,
    class TensorK_,
    class TensorV_,
    class TileShapeO_,
    class TensorO_,
    class TensorLSE_,
    class TileScheduler_>
class MlaDecodeSplitKVKernel : public MlaDecodeKernel<
      ProblemShape_,
      PagedKV_,
      CausalMask_,
      LocalMask_,
      Sink_,
      TiledMMAQK_,
      TiledMMAPV_,
      VTiles_,
      TensorQ_,
      TensorK_,
      TensorV_,
      TileShapeO_,
      TensorO_,
      TensorLSE_,
      TileScheduler_> {
  using Base = MlaDecodeKernel<ProblemShape_, PagedKV_, CausalMask_, LocalMask_, Sink_,
      TiledMMAQK_, TiledMMAPV_, VTiles_, TensorQ_, TensorK_, TensorV_,
      TileShapeO_, TensorO_, TensorLSE_, TileScheduler_>;
 public:
  using typename Base::ProblemShape;
  using typename Base::TileShapeQK;
  using typename Base::SubgroupLayoutQK;
  using typename Base::TiledMMAQK;
  using typename Base::TileScheduler;
  using typename Base::FragA;
  using typename Base::FragARow;
  using typename Base::ElementQ;
  using typename Base::ElementK;
  using typename Base::ElementV;
  using typename Base::ElementO;
  using typename Base::ElementA;
  using typename Base::ElementSink;
  using typename Base::ElementLSE;
  using typename Base::TileShapeO;
  using typename Base::TiledCopyO;
  using typename Base::TensorO2D;
  using typename Base::TensorLSE2D;
  using typename Base::MainloopSharedStorage;
  using typename Base::EpilogueSharedStorage;
  using typename Base::SharedStorage;
  using typename Base::Params;
  using Base::is_var_len;
  using Base::is_paged;
  using Base::CausalMask;
  using Base::LocalMask;
  using Base::Sink;
  using Base::get_sequence_length_shape;
  using Base::run_mainloop;
  using Base::reduce_A;

  // Note: This value can be tuned for performance
  using minNumBlocksForSplitKV = _32;

  template <typename QVCoord, class TensorSink>
  CUTLASS_DEVICE void run_epilogue_splitkv(
      EpilogueSharedStorage& epi_shared,
      TensorO2D const& O,
      FragA& tArA,
      FragARow& tA_max,
      FragARow& tA_sum,
      QVCoord blk_qv,
      int thr_id,
      const TensorLSE2D& exp_sums,
      const TensorLSE2D& max_logits,
      int idx_kv_split,
      int valid_heads_in_tile,
      TensorSink& tSink,
      int num_kv_splits,
      bool is_single_split) {
    using namespace cute;

    int sg_id = thr_id / intel::sg_size;
    if constexpr (Sink) {
      if (idx_kv_split == 0 && sg_id == 0 && thr_id < valid_heads_in_tile) {
        tA_sum(0) += sycl::native::exp2(
            static_cast<ElementA>(tSink(thr_id) * FLASH_NAMESPACE::LOG_2_E) - tA_max(0));
      }
    }

    auto [rA, rA_max, rA_sum, active] =
        reduce_A(epi_shared, tArA, tA_max, tA_sum, thr_id);

    if (thr_id < valid_heads_in_tile) {
      auto head_group_start = get<0>(blk_qv) * get<0>(TileShapeO{});
      exp_sums(head_group_start + thr_id, idx_kv_split) = rA_sum(0);
      max_logits(head_group_start + thr_id, idx_kv_split) = rA_max(0);
    }

    if (!active) return;

    Tensor cO = make_identity_tensor(O.shape());
    Tensor gO = local_tile(cO, TileShapeO{}, blk_qv);

    TiledCopyO copy_o{O};
    auto thr_copy_o = copy_o.get_slice(thr_id);
    auto tOrO = thr_copy_o.partition_sg_fragment_S(gO);
    auto tOgO = thr_copy_o.partition_D(gO);

    reorder(rA, tOrO);
    copy(copy_o, tOrO, tOgO);
  }

  CUTLASS_DEVICE
  void operator()(Params const& params, char* smem_buf) {
    using namespace sycl::ext::oneapi::this_work_item;

    SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(smem_buf);

    auto& p = params.kernel;
    ProblemShape const& s = p.shape;
    int head_group_q = s.num_heads_q / s.num_heads_kv;
    const int head_group_q_tile = get<0>(TileShapeO{});

    int thr_id = int(ThreadIdxX());
    int sub_group_id = thr_id / intel::sg_size;
    int q_sg_tile = get<0>(shape_div(TileShapeQK{}, shape(SubgroupLayoutQK{})));

    auto cS = make_identity_tensor(take<0, 2>(TiledMMAQK{}.tile_mnk()));
    auto tScS = TiledMMAQK{}.get_slice(thr_id).partition_C(cS);
    auto q_offset_wi = get<0>(tScS(0));
    auto q_offset_sg = group_broadcast(
        sycl::ext::oneapi::this_work_item::get_sub_group(), q_offset_wi, 0);

    TileScheduler tile_scheduler{params.scheduler};
    auto num_kv_splits = params.scheduler.num_kv_splits_;

    CUTLASS_PRAGMA_NO_UNROLL
    for (; tile_scheduler.is_valid(); ++tile_scheduler) {
      auto [blk_q, blk_v, head, idx_b, idx_kv_split] =
          tile_scheduler.get_block_coord();  // (Q,V,h_k,b,id_split)
      auto blk_qv = make_coord(blk_q, blk_v);

      auto sequence_length_shape = get_sequence_length_shape(s, idx_b);
      auto [seq_len_qo, seq_len_kv] = sequence_length_shape;
      // For decode, the Q tile dimension packs GQA heads (not sequence tokens).
      // Check against head_group_q instead of seq_len_qo (which is always 1).
      if (blk_q * head_group_q_tile >= head_group_q) continue;
      int head_group_start = blk_q * head_group_q_tile;
      int valid_heads_in_tile =
        cute::min(head_group_q - head_group_start, head_group_q_tile);

      auto offset = cute::min(seq_len_qo, seq_len_kv);
      auto discard_seq_coord = seq_len_qo - offset;
      auto full_tile_offset = seq_len_kv - offset;
      int seq_coord =
          cute::min(seq_len_qo, (blk_q * head_group_q_tile / head_group_q + q_offset_sg));

      if (CausalMask && seq_coord < discard_seq_coord)
        continue;
      // For decode window_size_right doesn't have effect
      const int seq_len = seq_len_kv;
      // For decode, all packed GQA heads are at position seq_len_kv - 1.
      // Use seq_len - 1 (= seq_len_kv - 1) as the decode position for
      // k_block0 to match ReduceSplitK's computation.
      const int k_block0 =
          LocalMask
              ? cute::max(seq_len - 1 - params.mainloop.window_size_left, 0) /
                    get<1>(TileShapeQK{})
              : 0;
      const int k_blocks = cute::ceil_div(seq_len, get<1>(TileShapeQK{}));
      const int windowed_k_blocks = k_blocks - k_block0;

      int offset_q = 0, offset_k = 0, offset_v = 0, offset_o = 0;
      int offset_exp_sums = 0, offset_max_logits = 0;
      if constexpr (is_var_len) {
        auto qo_cumulative = s.seq_len_qo.cumulative_length;

        offset_q = s.num_heads_q * s.head_size_qk * qo_cumulative[idx_b];
        offset_o = s.num_heads_q * s.head_size_vo * num_kv_splits * qo_cumulative[idx_b];
        offset_exp_sums = s.num_heads_q * num_kv_splits * qo_cumulative[idx_b];
        offset_max_logits = s.num_heads_q * num_kv_splits * qo_cumulative[idx_b];

        // for gqa packing, seq_len_qo must be 1
        seq_len_qo = 1;
      }

      // neglect seq_len_qo since it's always 1 for decode
      auto batch_dim = is_var_len ? 1 : s.batch;
      auto shape_Q =
          make_shape(head_group_q, s.head_size_qk, s.num_heads_kv, batch_dim);
      // shape
      auto total_seqlen_kv = params.mainloop.total_seqlen_kv;
      auto shape_K = make_shape(
          total_seqlen_kv, s.head_size_qk, s.num_heads_kv, is_paged ? 1 : batch_dim);
      auto shape_V = make_shape(
          s.head_size_vo, total_seqlen_kv, s.num_heads_kv,  is_paged ? 1 : batch_dim);

      auto shape_O = make_shape(
          head_group_q,
          s.head_size_vo,
          s.num_heads_kv,
          num_kv_splits,
          batch_dim);
      auto shape_exp_sums =
          make_shape(head_group_q, num_kv_splits, s.num_heads_kv, batch_dim);
      auto shape_max_logits =
          make_shape(head_group_q, num_kv_splits, s.num_heads_kv, batch_dim);
      auto shape_sink = make_shape(s.num_heads_kv, head_group_q);

      int num_blocks_per_split =
          cute::ceil_div(windowed_k_blocks, num_kv_splits);

      // Per-sequence split decision: when the sequence is short enough that
      // splitting only adds ReduceSplitK overhead (extra HBM reads), route
      // all work through split-0 and skip splits 1..N-1. Threshold scales
      // with the K-dim tile width.
      constexpr int tile_n = get<1>(TileShapeQK{});
      constexpr int kMinBlocksForSplit = (tile_n <= 64) ? 32 : 128;
      bool is_single_split =
          (num_kv_splits > 1) && (windowed_k_blocks < kMinBlocksForSplit);

      int kv_split_offset = 0;
      int num_effective_kv_blocks = 0;
      if (is_single_split) {
        // Split 0 processes all blocks; splits 1+ skip entirely.
        if (idx_kv_split > 0) {
          continue;
        }
        kv_split_offset = k_block0;
        num_effective_kv_blocks = windowed_k_blocks;
      } else {
        kv_split_offset = k_block0 + idx_kv_split * num_blocks_per_split;
        num_effective_kv_blocks = cute::min(
            windowed_k_blocks - idx_kv_split * num_blocks_per_split,
            num_blocks_per_split);
      }

      if (num_effective_kv_blocks <= 0) {
        // no need computation
        continue;
      }

      auto dcQ = const_cast<ElementQ*>(p.Q + offset_q);
      auto dcK = const_cast<ElementK*>(p.K);
      auto dcV = const_cast<ElementV*>(p.V);
      auto ptrO = p.O + offset_o;
      auto ptrExp_sums = p.exp_sums + offset_exp_sums;
      auto ptrMax_logits = p.max_logits + offset_max_logits;

      auto layout_q = make_ordered_layout(shape_Q, Step<_1, _0, _2, _3>{});
      auto layout_k = make_layout(
          shape_K, make_stride(get<0>(p.dK), _1{}, get<2>(p.dK), get<3>(p.dK)));
      auto layout_v = make_layout(
          shape_V, make_stride(_1{}, get<1>(p.dV), get<2>(p.dV), get<3>(p.dV)));

      auto layout_o = make_ordered_layout(shape_O, Step<_1, _0, _2, _3, _4>{});
      auto layout_exp_sums =
          make_ordered_layout(shape_exp_sums, Step<_1, _0, _2, _3>{});
      auto layout_max_logits =
          make_ordered_layout(shape_max_logits, Step<_1, _0, _2, _3>{});
      auto layout_sink = make_ordered_layout(shape_sink, Step<_1, _0>{});

      Tensor Q = make_tensor(make_gmem_ptr(dcQ), layout_q);
      Tensor K = make_tensor(make_gmem_ptr(dcK), layout_k);
      Tensor V = make_tensor(make_gmem_ptr(dcV), layout_v);
      Tensor O = make_tensor(make_gmem_ptr(ptrO), layout_o);
      Tensor exp_sums =
          make_tensor(make_gmem_ptr(ptrExp_sums), layout_exp_sums);
      Tensor max_logits =
          make_tensor(make_gmem_ptr(ptrMax_logits), layout_max_logits);
      Tensor sinks = make_tensor(
          make_gmem_ptr(const_cast<ElementSink*>(p.sm_sink)), layout_sink);

      // O accumulator types
      FragA tArA;
      FragARow tA_max, tA_sum;

      // Main loop
      int l_coord = is_var_len ? 0 : idx_b;

      int start_blk = kv_split_offset;
      int end_blk = kv_split_offset + num_effective_kv_blocks;

      run_mainloop(
          params.mainloop,
          Q(_, _, head, l_coord),
          K(_, _, head, l_coord),
          V(_, _, head, l_coord),
          tArA,
          tA_max,
          tA_sum,
          blk_qv,
          idx_b,
          start_blk,
          end_blk,
          k_blocks,
          thr_id,
          seq_len,
          full_tile_offset,
          discard_seq_coord);

      if constexpr (
          !is_empty_v<MainloopSharedStorage> &&
          !is_empty_v<EpilogueSharedStorage>) {
        sycl::group_barrier(get_work_group<3>());
      }

      // Epilogue
      if constexpr (Sink) {
        auto sinks_per_kv = sinks(head, _);
        run_epilogue_splitkv(
            shared_storage.epilogue,
            O(_, _, head, idx_kv_split, l_coord),
            tArA,
            tA_max,
            tA_sum,
            blk_qv,
            thr_id,
            exp_sums(_, _, head, l_coord),
            max_logits(_, _, head, l_coord),
            idx_kv_split,
            valid_heads_in_tile,
            sinks_per_kv,
            num_kv_splits,
            is_single_split);
      } else {
        run_epilogue_splitkv(
            shared_storage.epilogue,
            O(_, _, head, idx_kv_split, l_coord),
            tArA,
            tA_max,
            tA_sum,
            blk_qv,
            thr_id,
            exp_sums(_, _, head, l_coord),
            max_logits(_, _, head, l_coord),
            idx_kv_split,
            valid_heads_in_tile,
            sinks,
            num_kv_splits,
            is_single_split);
      }
    }
  }

};

} // namespace cutlass::fmha::kernel

namespace FLASH_NAMESPACE {

using namespace cute;

// Defined in instantiation files generated by generate_kernels.py
template <class KERNEL_TRAITS>
void run_flash_mla_decode(Flash_mla_decode_params &params, const sycl::queue &queue) {
    using ElementQ = typename KERNEL_TRAITS::ElementQ;
    using ElementK = typename KERNEL_TRAITS::ElementK;
    using ElementV = typename KERNEL_TRAITS::ElementV;
    using ElementO = typename KERNEL_TRAITS::ElementO;
    using ElementLSE = typename KERNEL_TRAITS::ElementLSE;
    using StrideQ = typename KERNEL_TRAITS::StrideQ;
    using StrideK = typename KERNEL_TRAITS::StrideK;
    using StrideV = typename KERNEL_TRAITS::StrideV;
    using StrideO = typename KERNEL_TRAITS::StrideO;
    using StrideOaccum = typename KERNEL_TRAITS::StrideOaccum;

    using TileShapeQK = typename KERNEL_TRAITS::TileShapeQK;
    using SubgroupLayoutQK = typename KERNEL_TRAITS::SubgroupLayoutQK;
    using TileShapePV = typename KERNEL_TRAITS::TileShapePV;
    using TileShapeOutput = typename KERNEL_TRAITS::TileShapeOutput;
    static constexpr int SGTileQ =
        get<0>(shape_div(TileShapeQK{}, shape(SubgroupLayoutQK{})))();
    using MMAOperation = cute::conditional_t<
            cute::is_same_v<ElementK, float_e4m3_t> || cute::is_same_v<ElementK, float_e5m2_t>,
        XE_DPAS_TT<cute::gcd(SGTileQ, 8), float, bfloat16_t>,
        XE_DPAS_TT<cute::gcd(SGTileQ, 8), float, ElementQ>
    >;
    using SubgroupLayoutPV =
        decltype(MHA_NAMESPACE::collective::get_sg_layout_pv(SubgroupLayoutQK{}));

    // static_assert(is_same_v<SubgroupLayoutPV, float>, "dtype mismatch");

    cutlass::KernelHardwareInfo hw_info;
    hw_info.sm_count =
        cutlass::KernelHardwareInfo::query_device_multiprocessor_count(hw_info.device_id);

    static constexpr bool isVarLen = KERNEL_TRAITS::IsVarLenK;
    using ProblemShapeType = DecodeProblemShape<isVarLen>;
    using ProblemShapeTypeInit = DecodeProblemShape<false>;

    using TiledMMAQK = typename TiledMMAHelper<
        MMA_Atom<MMAOperation>,
        Layout<TileShapeQK>,
        SubgroupLayoutQK>::TiledMMA;
    using TiledMMAPV = typename TiledMMAHelper<
        MMA_Atom<MMAOperation>,
        Layout<TileShapePV>,
        SubgroupLayoutPV>::TiledMMA;

    // static_assert(is_same_v<TileShapeQK, float>, "dtype mismatch");

    static_assert(
        get<0>(TileShapeOutput{}) == get<0>(TileShapePV{}),
        "Output tile and P*V tile have different sizes in Q dimension");
    constexpr int VTiles = get<1>(TileShapeOutput{}) / get<1>(TileShapePV{});

    auto make_dummy_tensor = [&](auto val, auto stride) {
      return make_tensor(
          make_gmem_ptr(&val),
          make_layout(repeat<rank_v<decltype(stride)>>(1), stride));
    };

    using TensorQ = decltype(make_dummy_tensor(ElementQ{}, StrideQ{}));
    using TensorK = decltype(make_dummy_tensor(ElementK{}, StrideK{}));
    using TensorV = decltype(make_dummy_tensor(ElementV{}, StrideV{}));
    using TensorO = decltype(make_dummy_tensor(ElementO{}, StrideOaccum{}));
    using TensorLSE = decltype(make_dummy_tensor(ElementLSE{}, StrideO{}));

    using FMHAKernel = conditional_t<KERNEL_TRAITS::IsSplitKV,
        cutlass::fmha::kernel::MlaDecodeSplitKVKernel<
            ProblemShapeType,
            KERNEL_TRAITS::IsPaged,
            KERNEL_TRAITS::IsCasual,
            KERNEL_TRAITS::IsLocal,
            KERNEL_TRAITS::IsSink,
            TiledMMAQK,
            TiledMMAPV,
            VTiles,
            TensorQ,
            TensorK,
            TensorV,
            TileShapeOutput,
            TensorO,
            TensorLSE,
            cutlass::fmha::kernel::MlaDecodeTileScheduler>,
        cutlass::fmha::kernel::MlaDecodeKernel<
            ProblemShapeType,
            KERNEL_TRAITS::IsPaged,
            KERNEL_TRAITS::IsCasual,
            KERNEL_TRAITS::IsLocal,
            KERNEL_TRAITS::IsSink,
            TiledMMAQK,
            TiledMMAPV,
            VTiles,
            TensorQ,
            TensorK,
            TensorV,
            TileShapeOutput,
            TensorO,
            TensorLSE,
            cutlass::fmha::kernel::MlaDecodeTileScheduler>>;

    using ReduceSplitKernel = cutlass::fmha::kernel::ReduceSplitK<
        ProblemShapeType,
        cutlass::fmha::kernel::XeReduceSplitKTileScheduler,
        FMHAKernel>;

    /// Initialization
    StrideQ stride_Q;
    StrideK stride_K;
    StrideV stride_V;
    StrideO stride_O;
    StrideO stride_Oaccum;
    StrideO stride_exp_sums;
    StrideO stride_max_logits;
    StrideO stride_softmax_lse;

    auto initialize_kernel_params = [&](const Flash_mla_decode_params& params) {
        ProblemShapeType shape;
        ProblemShapeTypeInit shape_init;
        auto batch = shape.batch = shape_init.batch = params.batch_size;
        auto num_heads_q = shape.num_heads_q = shape_init.num_heads_q =
            params.num_heads_q;
        auto num_heads_kv = shape.num_heads_kv = shape_init.num_heads_kv =
            params.num_heads_k;
        // TODO: checking whether this should be head_size + v_head_size???
        auto head_size_qk = shape.head_size_qk = shape_init.head_size_qk =
            params.head_size;
        auto head_size_vo = shape.head_size_vo = shape_init.head_size_vo =
            params.v_head_size;

        if constexpr (isVarLen) {
            batch = shape_init.batch = 1;
            shape_init.seq_len_qo = params.total_seqlen_q;
            shape_init.seq_len_kv = params.total_seqlen_k;

            shape.seq_len_qo =
                MHA_NAMESPACE::VariableLength{params.max_queries};
            shape.seq_len_qo.cumulative_length =
                reinterpret_cast<int*>(params.cu_seqlens_q);
            shape.seq_len_kv =
                MHA_NAMESPACE::VariableLength{params.max_keys};
            // Note: use seqlens_k as cu_seqlens_k
            shape.seq_len_kv.cumulative_length =
                reinterpret_cast<int*>(params.seqlens_k);
        } else {
            shape.seq_len_qo = shape_init.seq_len_qo = params.max_queries;
            shape.seq_len_kv = shape_init.seq_len_kv = params.max_keys;
        }

        auto seq_len_qo = shape_init.seq_len_qo;
        auto seq_len_kv = shape_init.seq_len_kv;

        int num_kv_splits = params.num_kv_splits;

        stride_Q = cutlass::make_cute_packed_stride(
            StrideQ{},
            cute::make_shape(seq_len_qo, head_size_qk, num_heads_q, batch));
        // TODO: revisit this
        // if (args.k_stride_heads != args.v_stride_heads) { // mla path
        if constexpr (isVarLen) {
            // Use actual strides from KV cache tensors (supports non-contiguous
            // layouts such as MLA combined KV cache)
            constexpr int64_t kIntMax =
                static_cast<int64_t>(std::numeric_limits<int>::max());
            TORCH_CHECK(
                params.k_stride_seq <= kIntMax && params.k_stride_heads <= kIntMax &&
                    params.k_stride_page <= kIntMax && params.v_stride_seq <= kIntMax &&
                    params.v_stride_heads <= kIntMax && params.v_stride_page <= kIntMax,
                "KV cache stride exceeds int32 max (",
                kIntMax,
                "): k_stride_seq=",
                params.k_stride_seq,
                " k_stride_heads=",
                params.k_stride_heads,
                " k_stride_page=",
                params.k_stride_page,
                " v_stride_seq=",
                params.v_stride_seq,
                " v_stride_heads=",
                params.v_stride_heads,
                " v_stride_page=",
                params.v_stride_page);
            stride_K = StrideK{
                static_cast<int>(params.k_stride_seq),
                _1{},
                static_cast<int>(params.k_stride_heads),
                static_cast<int>(params.k_stride_page)};
            stride_V = StrideV{
                _1{},
                static_cast<int>(params.v_stride_seq),
                static_cast<int>(params.v_stride_heads),
                static_cast<int>(params.v_stride_page)};
        } else {
            // mha path
            stride_K = cutlass::make_cute_packed_stride(
                StrideK{},
                cute::make_shape(seq_len_kv, head_size_qk, num_heads_kv, batch));
            stride_V = cutlass::make_cute_packed_stride(
                StrideV{},
                cute::make_shape(head_size_vo, seq_len_kv, num_heads_kv, batch));
        }

        stride_O = cutlass::make_cute_packed_stride(
            StrideO{},
            cute::make_shape(seq_len_qo, head_size_vo, num_heads_q, batch));
        stride_Oaccum = cutlass::make_cute_packed_stride(
            StrideO{},
            cute::make_shape(
                seq_len_qo, head_size_vo, num_heads_q * num_kv_splits, batch));

        stride_exp_sums = cutlass::make_cute_packed_stride(
            StrideO{},
            cute::make_shape(seq_len_qo, num_kv_splits, num_heads_q, batch));

        stride_max_logits = cutlass::make_cute_packed_stride(
            StrideO{},
            cute::make_shape(seq_len_qo, num_kv_splits, num_heads_q, batch));

        stride_softmax_lse = cutlass::make_cute_packed_stride(
            StrideO{},
            cute::make_shape(seq_len_qo, 1, num_heads_q, batch));

        return shape;
    };

    ProblemShapeType shape = initialize_kernel_params(params);

    typename FMHAKernel::Arguments arguments {
        {
            shape,
            reinterpret_cast<ElementQ*>(params.q_rope_and_q_nope),
            stride_Q,
            reinterpret_cast<ElementK*>(params.k_pe_and_kv_c_cache),
            stride_K,
            reinterpret_cast<ElementV*>(params.k_pe_and_kv_c_cache),
            stride_V,
            reinterpret_cast<ElementO*>(KERNEL_TRAITS::IsSplitKV ? params.out_accum : params.out),
            KERNEL_TRAITS::IsSplitKV ? stride_Oaccum : stride_O,
            KERNEL_TRAITS::IsSplitKV ? reinterpret_cast<ElementLSE*>(params.exp_sums_accum) : nullptr,
            stride_exp_sums,
            KERNEL_TRAITS::IsSplitKV ? reinterpret_cast<ElementLSE*>(params.max_logits_accum) : nullptr,
            stride_max_logits,
            reinterpret_cast<ElementLSE*>(params.softmax_lse),
            stride_softmax_lse,
            reinterpret_cast<const ElementQ*>(params.sm_sink),
        },
        {params.sm_scale,
         params.k_scale,
         params.v_scale,
         static_cast<int*>(params.block_table),
         params.block_size,
         params.max_blocks_per_seq,
         params.total_seqlen_k,
         -1,  // window_size_left (unbounded)
         -1}, // window_size_right (unbounded)
        {},
        hw_info,
        params.num_kv_splits};
    
    typename ReduceSplitKernel::Arguments reduce_arg {
        {shape,
         reinterpret_cast<ElementO*>(params.out),
         stride_O,
         reinterpret_cast<ElementO*>(params.out_accum),
         stride_Oaccum,
         reinterpret_cast<ElementLSE*>(params.exp_sums_accum),
         stride_exp_sums,
         reinterpret_cast<ElementLSE*>(params.max_logits_accum),
         stride_max_logits,
         reinterpret_cast<ElementLSE*>(params.softmax_lse),
         stride_softmax_lse,
         -1}, // window_size_left
        hw_info,
        params.num_kv_splits};

    // Define device-global scratch memory
    size_t workspace_size = FMHAKernel::get_workspace_size(arguments);
    size_t reduce_workspace_size = 0;
    if constexpr (KERNEL_TRAITS::IsSplitKV) {
      reduce_workspace_size =
        ReduceSplitKernel::get_workspace_size(reduce_arg);
    }
    cutlass::device_memory::allocation<uint8_t> workspace(
        workspace_size + reduce_workspace_size);

    if (!FMHAKernel::can_implement(arguments)) {
      std::cout << "Invalid Problem Size: " << params.batch_size << 'x'
                << params.num_heads_q << 'x' << params.max_queries << 'x'
                << params.max_keys << 'x' << params.head_size << 'x'
                << params.head_size << std::endl;
      return;
    }

    // Initialize the workspace
    FMHAKernel::initialize_workspace(arguments, workspace.get());

    // Convert host-side arguments to device-side arguments to be passed to the
    // kernel
    auto kernel_params =
        FMHAKernel::to_underlying_arguments(arguments, workspace.get());

    namespace syclex = sycl::ext::oneapi::experimental;

    dim3 const block = FMHAKernel::get_block_shape();
    dim3 const grid = FMHAKernel::get_grid_shape(kernel_params);

    // configure smem size and carveout
    int smem_size = FMHAKernel::SharedStorageSize;

    const auto sycl_block = compat::dim3(block.x, block.y, block.z);
    const auto sycl_grid = compat::dim3(grid.x, grid.y, grid.z);

    // Launch parameters depend on whether SYCL compiler supports work-group
    // scratch memory extension
    compat::experimental::launch_properties launch_props{
        syclex::work_group_scratch_size(smem_size),
    };
    compat::experimental::kernel_properties kernel_props{
        syclex::sub_group_size<cute::intel::sg_size>,
        DEEPKLOX_GRF_PROP(256)};
    compat::experimental::launch_policy policy{
        sycl_grid, sycl_block, launch_props, kernel_props};
    compat::experimental::launch<cutlass::device_kernel<FMHAKernel>, FMHAKernel>(
        policy, queue, kernel_params);

    if constexpr (KERNEL_TRAITS::IsSplitKV) {
      auto reduce_params = ReduceSplitKernel::to_underlying_arguments(
        reduce_arg, workspace.get() + workspace_size);

      ReduceSplitKernel::initialize_workspace(
        reduce_arg, workspace.get() + workspace_size);

      dim3 const reduce_grid =
          ReduceSplitKernel::get_grid_shape(reduce_params);
      int reduce_smem_size = ReduceSplitKernel::SharedStorageSize;
      const auto reduce_sycl_block = compat::dim3(block.x, block.y, block.z);
      const auto reduce_sycl_grid =
          compat::dim3(reduce_grid.x, reduce_grid.y, reduce_grid.z);
      compat::experimental::launch_properties launch_props_reduce{
          syclex::work_group_scratch_size(reduce_smem_size),
      };
      compat::experimental::kernel_properties kernel_props_reduce{
          syclex::sub_group_size<cute::intel::sg_size>,
          DEEPKLOX_GRF_PROP(256)
      };
      compat::experimental::launch_policy reduce_policy{
          reduce_sycl_grid,
          reduce_sycl_block,
          launch_props_reduce,
          kernel_props_reduce};

      compat::experimental::launch<
          cutlass::device_kernel<ReduceSplitKernel>, ReduceSplitKernel>(
          reduce_policy, queue, reduce_params);
    }
}

} // namespace FLASH_NAMESPACE
