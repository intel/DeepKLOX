/***************************************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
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
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/

#pragma once
// CacheQScale_ selects the cached-Q-scale producer and is dispatched by
// the forward bridge.
#include <array>
#include <type_traits>

#include "cutlass/cutlass.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/xe_mma_blockscaled_scale_traits.hpp"
#include "cute/algorithm/functional.hpp"
#include "cute/algorithm/gemm.hpp"
#include "cute/algorithm/subgroup_algorithms.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cute/util/sycl_vec.hpp"
#include "common/schraudolph_exp2.hpp"
#include "mha/xe_3/utils/mha_varlen.hpp"
#include "sparge/block_sparse_ktile.hpp"
#include "mla/xe_3/subgroup_utils.hpp"
#include "online_p_direct_ue8m0_scale.hpp"
#include "sage_v3_online_p_p_reorder.hpp"
#include "sage_v3_online_p_packed_v_bdpas.hpp"
#include "sage_v3_online_p_fused_pv_asm.hpp"

namespace sage_v3_online_p_sparse {

template <int Stages> class XeDefault {};   // Default FMHA mainloop, P in registers.

};

namespace sage_v3_online_p_sparse::collective {

using namespace cute;

template <class DispatchPolicy_,
          bool CausalMask_,
          bool BlockScale_,
          bool F8kvF16mma_,
          bool PerTensorScale_,
          bool CachedKV_,
          bool PagedKV_,
          bool AssumeAlignedK_,       // K % 64 == 0 envelope: compile out the
                                      // remainder-panel score mask
          bool CacheQScale_,          // cached-Q-scale producer variant
                                      // (bridge dispatch; LSE builds false)
          class TiledMMAQK_,          // Tiling for Q*K GEMM
          class TiledMMAPV_,          // Tiling for P*V GEMM
          int VTiles_,                // # of tiles in V dimension
          class TensorQ_,             // Global Q/K/V tensors
          class TensorK_,
          class TensorV_,
          class TensorScaleQ_,
          class TensorScaleK_,
          class TensorScaleV_,
          class TensorK_cache_,
          class TensorV_cache_,
          class TiledCopyQ_ = void,   // Optional TiledCopy for loading Q
          class TiledCopyK_ = void,   // Optional TiledCopy for loading K
          class TiledCopyV_ = void,   // Optional TiledCopy for loading V
          class TiledCopyK_cache_ = void,
          class TiledCopyV_cache_ = void,   // Optional TiledCopy for loading V_cache
          bool SparseKV_ = false>           // Walk a block-sparse K tile list
struct FMHAFwdMainloop {
  static_assert(cutlass::detail::dependent_false<DispatchPolicy_>, "Could not find a mainloop specialization.");
};

/////////////////////////////////////////////////////////////////////////////////////////////////

template <int Stages,
          bool CausalMask_, bool BlockScale_, bool F8kvF16mma_, bool PerTensorScale_, bool CachedKV_, bool PagedKV_,
          bool AssumeAlignedK_, bool CacheQScale_,
          class TiledMMAQK_, class TiledMMAPV_, int VTiles_,
          class TensorQ_, class TensorK_, class TensorV_,
          class TensorScaleQ_, class TensorScaleK_, class TensorScaleV_,
          class TensorK_cache_, class TensorV_cache_,
          class TiledCopyQ_, class TiledCopyK_, class TiledCopyV_,
          class TiledCopyK_cache_, class TiledCopyV_cache_, bool SparseKV_>
struct FMHAFwdMainloop<XeDefault<Stages>, CausalMask_, BlockScale_, F8kvF16mma_,
                       PerTensorScale_, CachedKV_, PagedKV_, AssumeAlignedK_, CacheQScale_, TiledMMAQK_, TiledMMAPV_, VTiles_,
                       TensorQ_, TensorK_, TensorV_,
                       TensorScaleQ_, TensorScaleK_, TensorScaleV_,
                       TensorK_cache_, TensorV_cache_,
                       TiledCopyQ_, TiledCopyK_, TiledCopyV_,
                       TiledCopyK_cache_, TiledCopyV_cache_, SparseKV_> {
  //
  // Type Aliases
  //
  using TiledMMAQK = TiledMMAQK_;
  using TiledMMAPV = TiledMMAPV_;
  using TileShapeQK = decltype(TiledMMAQK{}.tile_mnk());
  using TileShapePV = decltype(TiledMMAPV{}.tile_mnk());
  static constexpr int VTiles = VTiles_;
  static_assert((VTiles * decltype(get<1>(TileShapePV{}))::value)
                    % decltype(get<2>(TileShapeQK{}))::value == 0,
                "Head size (VTiles * PV N-tile) must be divisible by the QK K-tile (BLK_QK_D); "
                "check the ShapeQK/ShapePV tile configuration for this head dimension.");
  static constexpr int DTiles = VTiles * decltype(get<1>(TileShapePV{}))::value
                            / decltype(get<2>(TileShapeQK{}))::value;
  using SubgroupLayoutQK = decltype(TiledMMAQK{}.get_atom_layout_mnk());
  using SGPerWG = decltype(product(take<1,4>(shape(typename TiledMMAQK::ThrLayoutVMNK{}))));

  using TensorQ = TensorQ_;
  using TensorK = TensorK_;
  using TensorV = TensorV_;
  using ElementQ = typename TensorQ::element_type;
  using ElementV = typename TensorV::element_type;
  static constexpr bool FP4Input = cute::is_same_v<ElementQ, cutlass::float_e2m1_t>;
  using TensorQ2D = decltype(TensorQ_{}(append<rank_v<TensorQ_>>(make_coord(_,_),0)));
  using TensorK2D = decltype(TensorK_{}(append<rank_v<TensorK_>>(make_coord(_,_),0)));
  using TensorV2D = decltype(TensorV_{}(append<rank_v<TensorV_>>(make_coord(_,_),0)));
  using TiledCopyQ = conditional_t<is_void_v<TiledCopyQ_>, decltype(make_block_2d_copy_A(TiledMMAQK{}, TensorQ2D{})), TiledCopyQ_>;
  using TiledCopyK = conditional_t<is_void_v<TiledCopyK_>, decltype(make_block_2d_copy_B(TiledMMAQK{}, TensorK2D{})), TiledCopyK_>;
  using TiledCopyV = conditional_t<is_void_v<TiledCopyV_>, decltype(make_block_2d_copy_B(TiledMMAPV{}, TensorV2D{})), TiledCopyV_>;
  static constexpr bool BlockScale = BlockScale_;
  static constexpr bool F8kvF16mma = F8kvF16mma_;
  static constexpr bool PerTensorScale = PerTensorScale_;

  using TensorScaleQ = TensorScaleQ_;
  using TensorScaleK = TensorScaleK_;
  using TensorScaleV = TensorScaleV_;
  using TensorScaleQ2D = decltype(TensorScaleQ_{}(append<rank_v<TensorScaleQ_>>(make_coord(_,_),0)));
  using TensorScaleK2D = decltype(TensorScaleK_{}(append<rank_v<TensorScaleK_>>(make_coord(_,_),0)));
  using TensorScaleV2D = decltype(TensorScaleV_{}(append<rank_v<TensorScaleV_>>(make_coord(_,_),0)));
  using ElementScaleQ = typename TensorScaleQ::element_type;
  using ElementScaleK = typename TensorScaleK::element_type;
  using ElementScaleV = typename TensorScaleV::element_type;
  using StrideScaleQ = decltype(stride(TensorScaleQ{}));
  using StrideScaleK = decltype(stride(TensorScaleK{}));
  using StrideScaleV = decltype(stride(TensorScaleV{}));
  using TensorK_cache = TensorK_cache_;
  using TensorV_cache = TensorV_cache_;
  using TensorK_cache2D = decltype(TensorK_cache_{}(append<rank_v<TensorK_cache_>>(make_coord(_,_),0)));
  using TensorV_cache2D = decltype(TensorV_cache_{}(append<rank_v<TensorV_cache_>>(make_coord(_,_),0)));
  using TiledCopyK_cache = conditional_t<is_void_v<TiledCopyK_cache_>, decltype(make_block_2d_copy_B(TiledMMAQK{}, TensorK_cache2D{})), TiledCopyK_cache_>;
  using TiledCopyV_cache = conditional_t<is_void_v<TiledCopyV_cache_>, decltype(make_block_2d_copy_B(TiledMMAPV{}, TensorV_cache2D{})), TiledCopyV_cache_>;

  // TODO: static_asserts on TiledMMAPV here...

  //
  // Accumulator types
  //
  // FragS:    accumulator for Q*K MMA
  // FragO:    accumulator for P*V MMAs.
  //           Note: v mode may be split into multiple pieces
  //             to reduce register pressure.
  // Frag*Row types are reductions of the corresponding Frag* types
  //   over rows.
  //
  template <typename TiledMMA>
  using FragC = decltype(TiledMMA{}.get_slice(0).partition_sg_fragment_C(
                           make_identity_tensor(select<0,1>(TiledMMA{}.tile_mnk()))));

  using FragS = FragC<TiledMMAQK>;
  using FragSRow = decltype(reduce<1>(FragS{}, sycl::plus<void>{}));
  using FragSPartialRow = decltype(reduce<1, ReduceMode::Vertical>(FragS{}, sycl::plus<void>{}));
  using FragSCol = decltype(reduce<0>(FragS{}, sycl::plus<void>{}));
  using ElementS = typename TiledMMAQK::ValTypeD;

  using SingleFragA = FragC<TiledMMAPV>;                          // (atom val,q',v')
  using FragA = expand_sg_fragment_t<SingleFragA, 1, VTiles>;     // (atom val,q',v',VV)
  using FragARow = decltype(reduce<1>(FragA{}, sycl::plus<void>{}));
  using ElementA = typename TiledMMAPV::ValTypeD;

  static constexpr bool CausalMask = CausalMask_;
  static constexpr bool CachedKV = CachedKV_;
  static constexpr bool PagedKV = PagedKV_;
  static constexpr bool AssumeAlignedK = AssumeAlignedK_;
  static constexpr bool SparseKV = SparseKV_;
  static_assert(!SparseKV || (!CausalMask && !CachedKV && !PagedKV),
                "block-sparse K supports the non-causal, non-cached path only");

  static constexpr int BLK_Q = get<0>(TileShapeQK{});
  static constexpr int BLK_K = get<1>(TileShapeQK{});
  static constexpr int BLK_QK_D = get<2>(TileShapeQK{});

  static constexpr int BLK_P = get<0>(TileShapePV{});
  static constexpr int BLK_V = get<1>(TileShapePV{});
  static constexpr int BLK_PV_D = get<2>(TileShapePV{});

  static constexpr int ATOM_Q = get<1>(typename TiledMMAQK::ThrLayoutVMNK{}.shape());
  static constexpr int ATOM_K = get<2>(typename TiledMMAQK::ThrLayoutVMNK{}.shape());
  static constexpr int ATOM_QK_D = get<3>(typename TiledMMAQK::ThrLayoutVMNK{}.shape());

  static constexpr int MMA_Q = get<0>(typename TiledMMAQK::Shape_MNK{});
  static constexpr int MMA_K = get<1>(typename TiledMMAQK::Shape_MNK{});
  static constexpr int MMA_QK_D = get<2>(typename TiledMMAQK::Shape_MNK{});

  static constexpr int ATOM_P = get<1>(typename TiledMMAPV::ThrLayoutVMNK{}.shape());
  static constexpr int ATOM_V = get<2>(typename TiledMMAPV::ThrLayoutVMNK{}.shape());
  static constexpr int ATOM_PV_D = get<3>(typename TiledMMAPV::ThrLayoutVMNK{}.shape());

  static constexpr int MMA_P = get<0>(typename TiledMMAPV::Shape_MNK{});
  static constexpr int MMA_V = get<1>(typename TiledMMAPV::Shape_MNK{});
  static constexpr int MMA_PV_D = get<2>(typename TiledMMAPV::Shape_MNK{});

  static constexpr int SG_Q = ceil_div(BLK_Q, ATOM_Q);
  static constexpr int SG_K = ceil_div(BLK_K, ATOM_K);
  static constexpr int SG_QK_D = ceil_div(BLK_QK_D, ATOM_QK_D);

  static constexpr int SG_P = ceil_div(BLK_P, ATOM_P);
  static constexpr int SG_V = ceil_div(BLK_V, ATOM_V);
  static constexpr int SG_PV_D = ceil_div(BLK_PV_D, ATOM_PV_D);

  static constexpr auto GROUP_K = 32;

  using DefScaleType = cutlass::float_ue8m0_t;
  using ElementScaleP = cute::conditional_t<BlockScale, ElementScaleV, DefScaleType>;

  // User-facing arguments
  struct Arguments {
    ElementS const scale;
    int const* ptr_page_table = nullptr;
    int page_size = 0;
    int const* num_pages_per_seq = nullptr;
    deepklox::block_sparse::SparseKVParams sparse{};
  };

  // Kernel-facing parameters
  using Params = Arguments;

  // SLM data
  struct SharedStorage {};

  Params params;
  deepklox::block_sparse::KTileWalk<SparseKV> walk_{};

  //
  // Methods
  //

  FMHAFwdMainloop(Params const& params_, SharedStorage&) : params(params_) {}

  // ------------------------------------------------------------------
  // ALU-only exp2 approximations for the probability producer.
  //
  // Attribution measurement showed the 64 probability `math.exp`
  // instructions account for essentially the whole gap between the
  // retained kernel and the fake-softmax ceiling, while the Online-P
  // history recurrence costs nothing. The probability feeds a
  // 1-bit-mantissa E2M1 payload whose quantization step is roughly 20%,
  // so an exp2 accurate to a few percent is numerically irrelevant on
  // the P path; only the row-denominator sum sees the residual error.
  // ------------------------------------------------------------------

  // Exponent-field injection. Maximum relative error is about 3%.
  CUTE_DEVICE
  static float fast_exp2_schraudolph(float x) {
    return deepklox::exp2_detail::schraudolph_exp2<float>(x);
  }

  // Saturating float-to-unsigned convert; see common/schraudolph_exp2.hpp.
  CUTE_DEVICE
  static float schraudolph_saturating_bits(float x) {
    return deepklox::exp2_detail::schraudolph_saturating_bits<float>(x);
  }

  // Branchless history-rescale approximation. Unlike the minimax probability
  // bias, this exponent-field bias is exact at x=0, so blocks which keep the
  // running maximum do not repeatedly attenuate the accumulated output.
  CUTE_DEVICE
  static float history_schraudolph_exact_zero(float x) {
    return deepklox::exp2_detail::schraudolph_exp2_exact_zero<float>(x);
  }

  // Exponent split plus a degree-two minimax mantissa polynomial.  // Relative error stays below 2e-3 for about six ALU operations.
  CUTE_DEVICE
  static float fast_exp2_poly2(float x) {
    float const clamped = sycl::max(x, -126.0f);
    float const whole = sycl::floor(clamped);
    float const frac = clamped - whole;
    float const mantissa =
        sycl::fma(frac, sycl::fma(frac, 0.3371894346f, 0.6576388422f),
                  1.0017247f);
    int const bits = sycl::bit_cast<int>(mantissa) + (int(whole) << 23);
    return sycl::bit_cast<float>(bits);
  }

  CUTE_DEVICE
  static ElementS probability_exp2(ElementS x) {
    return sycl::native::exp2(x);
  }

  static constexpr
  Params to_underlying_arguments(Arguments const &args, void * /* workspace */) {
    constexpr double kLog2e = 1.4426950408889634074;            // log_2(e)
    ElementS val = args.scale * static_cast<ElementS>(kLog2e);
    return Params{val, args.ptr_page_table, args.page_size, args.num_pages_per_seq,
                  args.sparse};
  }

  CUTLASS_HOST_DEVICE static
  bool can_implement(Arguments const& args) {
    if constexpr (SparseKV) {
      return args.sparse.index != nullptr && args.sparse.count != nullptr &&
             args.sparse.max_blocks > 0 && args.sparse.tile_shift >= 0;
    }
    return true;
  }

  // Binds this work-group's sparse row; returns the logical K tile count.
  CUTLASS_DEVICE
  int bind_sparse_row(int b, int h_q, int num_heads_q, int q_block, int total_tiles) {
    return walk_.bind(params.sparse, b, h_q, num_heads_q, q_block, total_tiles);
  }

  CUTLASS_DEVICE
  int get_physical_k_tile(int K, int l_coord, int seq_len_kv_cache) {
    int next_page_logical_idx = K * get<1>(TileShapeQK{}) / params.page_size;
    // get<1>(TileShapeQK{}) usually smaller than page_size.
    // assuming page_size is multiple of get<1>(TileShapeQK{})
    int tiles_per_page = params.page_size / get<1>(TileShapeQK{});
    int batch_offset = params.num_pages_per_seq ? params.num_pages_per_seq[l_coord] : l_coord * (seq_len_kv_cache / params.page_size);

    return params.ptr_page_table[
          batch_offset +
          next_page_logical_idx] * tiles_per_page +
          K % tiles_per_page;
  }

  template <typename QVCoord>
  CUTLASS_DEVICE
  void
  operator()(TensorQ2D const& Q_2D,     // (q,d)
             TensorK2D const& K_2D,     // (k,d)
             TensorV2D const& V_2D,     // (d,k)
             FragA          & tArA,     // Output accumulator (q,v)
             FragARow       & tA_max,   // Softmax row-wise max accumulator
             FragSPartialRow & tA_sum,   // Softmax row-wise sum accumulator
             QVCoord          blk_qv,   // WG tile indices: (Q,V)
             int              blk_k0,   // K block range: [K0,K1)
             int              blk_k1,
             int              total_blk, // Total # of K blocks
             int              thr_id,
             int              seq_len,
             int              seq_len_qo,
             int              seq_len_kv_cache,
             int              l_coord,
             int              full_tile_offset,
             int              discard_seq_coord,
             TensorK_cache2D const& K_cache_2D = TensorK_cache2D{},
             TensorV_cache2D const& V_cache_2D = TensorV_cache2D{},
             float            scale_k = 1.0f,
             float            scale_v = 1.0f,
             float            scale_q = 1.0f,
             TensorScaleQ2D    const& scaleQ = TensorScaleQ2D{},
             TensorScaleK2D    const& scaleK = TensorScaleK2D{},
             TensorScaleV2D    const& scaleV = TensorScaleV2D{}) {
    using namespace sycl::ext::oneapi::this_work_item;

    // Short dimension names:
    //    q = sequence len dimension for Q
    //    k = sequence len dimension for K
    //    d = head size dimension for K/Q
    //    v = head size dimension for V
    //   VV = MMA tile indices for V
    // Capital letters (Q, K, ...) refer to WG block indices.
    // Primed letters (q', k', ...) refer to atom block indices.

    auto tile_shape_v = make_shape(get<1>(TileShapePV{}) * C<VTiles>{}, get<2>(TileShapePV{}));

    /* Create proxy coordinate tensors for Q/K/P/V */
    Tensor cQ = make_identity_tensor(Q_2D.shape());             // (q,d)
    Tensor cK = make_identity_tensor(K_2D.shape());             // (k,d)
    Tensor cV = make_identity_tensor(V_2D.shape());             // (v,k)
    Tensor cK_cache = make_identity_tensor(K_cache_2D.shape()); // (k,d)
    Tensor cV_cache = make_identity_tensor(V_cache_2D.shape()); // (v,k)
    Tensor cP = make_identity_tensor(take<0,2>(TileShapeQK{})); // (q,k)

    /* Partition global tensors into workgroup tiles */
    Tensor gQ       = local_tile(cQ, TileShapeQK{}, append(blk_qv,_),             Step<_1,X,_1>{});   // (q,d,D)
    Tensor gK       = local_tile(cK, TileShapeQK{}, make_coord(_,_,_),            Step<X,_1,_1>{});   // (k,d,K,D)
    Tensor gV       = local_tile(cV, tile_shape_v,  make_coord(get<1>(blk_qv),_));                    // (v,k,K)
    Tensor gV_split = local_tile(gV, TileShapePV{}, make_coord(_,_,0),            Step<X,_1,_1>{});   // (v,k,VV,K)

    auto tile_shape_k = make_shape(get<1>(TileShapeQK{}), get<2>(TileShapeQK{}) * C<DTiles>{});
    Tensor gK_prefetch = local_tile(cK, tile_shape_k, make_coord(_,0));                                  // (k,d,K)
    Tensor gK_cache       = local_tile(cK_cache, TileShapeQK{}, make_coord(_,_,_),            Step<X,_1,_1>{});   // (k,d,K,D)
    Tensor gV_cache       = local_tile(cV_cache, tile_shape_v,  make_coord(get<1>(blk_qv),_));                    // (v,k,K)
    Tensor gV_cache_split = local_tile(gV_cache, TileShapePV{}, make_coord(_,_,0),            Step<X,_1,_1>{});   // (v,k,VV,K)

    /* Create global -> register copies */
    TiledCopyQ copy_q{Q_2D};
    TiledCopyK copy_k{K_2D};
    TiledCopyV copy_v{V_2D};
    TiledCopyK_cache copy_k_cache{K_cache_2D};
    TiledCopyV_cache copy_v_cache{V_cache_2D};

    /* Create MMAs */
    TiledMMAQK mma_qk{};
    TiledMMAPV mma_pv{};

    /* Slice TiledCopy/TiledMMA operations down to to work-item level */
    auto thr_copy_q = copy_q.get_slice(thr_id);
    auto thr_copy_k = copy_k.get_slice(thr_id);
    auto thr_copy_v = copy_v.get_slice(thr_id);
    auto thr_copy_k_cache = copy_k_cache.get_slice(thr_id);
    auto thr_copy_v_cache = copy_v_cache.get_slice(thr_id);
    auto thr_mma_qk = mma_qk.get_slice(thr_id);
    auto thr_mma_pv = mma_pv.get_slice(thr_id);

    /* Partition coordinate tensors for copy */
    auto tQgQ = thr_copy_q.partition_S(gQ);                // (atom_val,q',d',D)
    auto tKgK = thr_copy_k.partition_S(gK);                // (atom_val,k',d',K,D)
    auto tVgV = thr_copy_v.partition_S(gV_split);          // (atom_val,v',k',VV,K)
    auto tKgK_cache = thr_copy_k_cache.partition_S(gK_cache);
    auto tVgV_cache = thr_copy_v_cache.partition_S(gV_cache_split);

    /* Create register fragments for MMA and copies */
    auto tQrQ = thr_copy_q.partition_sg_fragment_D(gQ(_,_,0));
    [[maybe_unused]] auto tSrQ = thr_mma_qk.partition_sg_fragment_A(gQ(_,_,0));
    std::array<decltype(tSrQ), DTiles> tSrQ_arr;

    auto tKrK = thr_copy_k.partition_sg_fragment_D(gK(_,_,0,0));
    auto tSrK = thr_mma_qk.partition_sg_fragment_B(gK(_,_,0,0));
    auto& tMmaK = tSrK;

    auto tSrS = thr_mma_qk.partition_sg_fragment_C(cP);
    auto tArP = thr_mma_pv.partition_sg_fragment_A(cP);

    auto tVrV = thr_copy_v.partition_sg_fragment_D(gV_split(_,_,0,0));
    auto tArV = thr_mma_pv.partition_sg_fragment_B(gV_split(_,_,0,0));
    auto tMmaV = make_tensor(tVrV.data(), make_layout(tArV.shape()));

    /* Create TiledCopy objects for prefetches */
    auto prefetch_k = make_block_2d_prefetch<SGPerWG{}>(tile_shape_k, K_2D);
    auto prefetch_v = make_block_2d_prefetch<SGPerWG{}>(tile_shape_v, V_2D);
    auto prefetch_k_cache = make_block_2d_prefetch(copy_k_cache);
    auto prefetch_v_cache = make_block_2d_prefetch(copy_v_cache);

    /* Partition global tensors for prefetch */
    auto pKgK = prefetch_k.get_slice(thr_id).partition_S(gK_prefetch);
    auto pVgV = prefetch_v.get_slice(thr_id).partition_S(gV);
    auto pKgK_cache = prefetch_k_cache.get_slice(thr_id).partition_S(gK_cache);
    auto pVgV_cache = prefetch_v_cache.get_slice(thr_id).partition_S(gV_cache_split);
    const auto subgroup_id = thr_id / intel::sg_size;

    using ScaleCopyQK = void;
    using ScaleCopyPV = void;
    auto scale_context_qk = [&]() {
      if constexpr (BlockScale) {
        auto scale_copy_Q = cutlass::gemm::collective::make_scaled_copy<ScaleCopyQK, ElementScaleQ, SG_Q, SG_QK_D, GROUP_K>(
                                                      scaleQ, 0, 0, size<4>(tKgK));
        auto scale_copy_K = cutlass::gemm::collective::make_scaled_copy<ScaleCopyQK, ElementScaleK, SG_K, SG_QK_D, GROUP_K>(
                                                      scaleK, 0, 0, size<4>(tKgK));
        auto scale_prefetch_Q = cutlass::gemm::collective::make_scaled_prefetch<decltype(get<0>(scale_copy_Q)), SG_Q, SG_QK_D, GROUP_K>(
                                                      get<0>(scale_copy_Q), 0, l_coord, size<4>(tKgK));
        auto scale_prefetch_K = cutlass::gemm::collective::make_scaled_prefetch<decltype(get<0>(scale_copy_K)), SG_K, SG_QK_D, GROUP_K>(
                                                      get<0>(scale_copy_K), 0, l_coord, size<4>(tKgK));
        auto scale_offsets_qk = cutlass::gemm::collective::make_scaled_offsets<
                                                      decltype(size<1>(tSrQ.shape()))::value,
                                                      decltype(size<1>(tSrK.shape()))::value,
                                                      decltype(size<2>(tSrK.shape()))::value,
                                                      MMA_QK_D, GROUP_K,
                                                      typename cute::remove_cvref_t<decltype(get<0>(scale_copy_Q))>::BlockShape,
                                                      typename cute::remove_cvref_t<decltype(get<0>(scale_copy_K))>::BlockShape>();
        return cute::make_tuple(scale_copy_Q, scale_copy_K, scale_prefetch_Q, scale_prefetch_K, scale_offsets_qk);
      } else {
        return cute::tuple<>{};
      }
    }();

    auto scale_context_pv = [&]() {
      if constexpr (BlockScale) {
        auto scale_copy_P = cutlass::gemm::collective::make_scaled_copy<ScaleCopyPV, ElementScaleP, SG_P, SG_PV_D, GROUP_K>(scaleV);
        int const v_scale_tiles = SparseKV ? total_blk : blk_k1;
        auto scale_copy_V = cutlass::gemm::collective::make_scaled_copy<ScaleCopyPV, ElementScaleV, SG_V, SG_PV_D, GROUP_K>(
                                                      scaleV, 0, 0, v_scale_tiles);
        auto scale_prefetch_V = cutlass::gemm::collective::make_scaled_prefetch<decltype(get<0>(scale_copy_V)), SG_V, SG_PV_D, GROUP_K>(
                                                      get<0>(scale_copy_V), 0, l_coord, v_scale_tiles);
        auto scale_offsets_pv = cutlass::gemm::collective::make_scaled_offsets<
                                                      decltype(size<1>(tArP.shape()))::value,
                                                      decltype(size<1>(tArV.shape()))::value,
                                                      decltype(size<2>(tArV.shape()))::value,
                                                      MMA_PV_D, GROUP_K,
                                                      typename cute::remove_cvref_t<decltype(get<0>(scale_copy_P))>::BlockShape,
                                                      typename cute::remove_cvref_t<decltype(get<0>(scale_copy_V))>::BlockShape>();
        return cute::make_tuple(scale_copy_P, scale_copy_V, scale_prefetch_V, scale_offsets_pv);
      } else {
        return cute::tuple<>{};
      }
    }();

    // ------
    // Kernel
    // ------

    /* Initialization steps for first block: Q/K prefetch, O init */
    /* TODO: limit D prefetch for large head size, and reorder K prefetches */
    using PreparedK_t = decltype(prepare_payloads(copy_k, tKgK(_,_,_,0,0)));
    using PreparedV_t = decltype(prepare_payloads(copy_v, tVgV(_,_,_,0,0)));
    std::array<PreparedK_t, DTiles> prepared_k;
    std::array<PreparedV_t, VTiles> prepared_v;

    // Submodule payload advancement is coordinate-form; the hybrid port recorded
    // that the int form steps Y-only in the wrong units (silent long-sequence
    // divergence). K operands walk mode0 = sequence; V walks mode1 = sequence.
    auto k_seq_delta = [](auto n) { return make_coord(n, _0{}); };
    auto v_seq_delta = [](auto n) { return make_coord(_0{}, n); };

    int kblocks_cache = ceil_div(seq_len_kv_cache, get<1>(TileShapeQK{}));

    /* Preload + reorder Q once; reused across all K iterations. */
    CUTLASS_PRAGMA_UNROLL
    for (int d = 0; d < DTiles; d++) {
      copy(copy_q, tQgQ(_,_,_,d), tQrQ);
      reorder(tQrQ, tSrQ_arr[d]);
    }

    CUTLASS_PRAGMA_UNROLL
    for (int d = 0; d < DTiles; d++) {
      prepared_k[d] = prepare_payloads(copy_k, tKgK(_,_,_,0,d));
    }
    CUTLASS_PRAGMA_UNROLL
    for (int VV = 0; VV < VTiles; VV++) {
      prepared_v[VV] = prepare_payloads(copy_v, tVgV(_,_,_,VV,0));
    }

    auto prepared_pk  = prepare_payloads(prefetch_k, pKgK(_,_,_,0));
    auto prepared_pv  = prepare_payloads(prefetch_v, pVgV(_,_,_,0));
    constexpr int kv_stride = get<1>(TileShapeQK{});
    // Physical tiles of logical K .. K + Stages + 2. Sparse-only state: an
    // unused aggregate costs registers in the dense instantiations.
    std::conditional_t<SparseKV, deepklox::block_sparse::TileRing<Stages + 3>,
                       cute::tuple<>> ring;
    if constexpr (SparseKV) {
      ring.init(walk_);
    }
    // Rows a K/V cursor advances from logical tile K + ofs to K + ofs + 1.
    auto kv_step = [&](int ofs) -> int {
      if constexpr (SparseKV) {
        return ring.step(ofs) * kv_stride;
      } else {
        return kv_stride;
      }
    };
    // Physical tile of logical tile K + ofs; `dense` is the non-sparse index.
    auto k_tile = [&](int ofs, int dense) -> int {
      if constexpr (SparseKV) {
        return ring.t[ofs];
      } else {
        return dense;
      }
    };

    const int k_start = SparseKV
        ? k_tile(0, 0)
        : (blk_k0 > kblocks_cache ? blk_k0 : kblocks_cache) - kblocks_cache;
    if (k_start > 0) {
      const int k_start_delta = k_start * kv_stride;
      CUTLASS_PRAGMA_UNROLL
      for (int d = 0; d < DTiles; d++) {
        prepared_k[d] += k_seq_delta(k_start_delta);
      }
      CUTLASS_PRAGMA_UNROLL
      for (int VV = 0; VV < VTiles; VV++) {
        prepared_v[VV] += v_seq_delta(k_start_delta);
      }
      prepared_pk += k_seq_delta(k_start_delta);
      prepared_pv += v_seq_delta(k_start_delta);
    }

    CUTLASS_PRAGMA_UNROLL
    for (int K = 0; K < Stages; K++) {
      prefetch(prefetch_k, prepared_pk);
      prepared_pk += k_seq_delta(kv_step(K));
    }
    CUTLASS_PRAGMA_UNROLL
    for (int K = 0; K < Stages; K++) {
      prefetch(prefetch_v, prepared_pv);
      prepared_pv += v_seq_delta(kv_step(K));
    }

    // Cache K prefetch init, still uses legacy API.
    if constexpr (CachedKV) {
      for (int D = 0; D < size<4>(pKgK_cache); D++) {
        CUTLASS_PRAGMA_UNROLL
        for (int K = 0; K < Stages; K++) {
          if (K < kblocks_cache) {
            if constexpr (PagedKV) {
              int physical_K_tile = get_physical_k_tile(K, l_coord, seq_len_kv_cache);
              prefetch(prefetch_k_cache, pKgK_cache(_,_,_,physical_K_tile,D));
            } else {
              prefetch(prefetch_k_cache, pKgK_cache(_,_,_,K,D));
            }
          }
        }
      }
    }
    if constexpr (BlockScale) {
      const int q_coord = get<0>(blk_qv) * BLK_Q + (subgroup_id / ATOM_K)  * SG_Q;
      auto& tiled_prefetch_scaleQ = get<0>(get<2>(scale_context_qk));
      auto  prefetch_iter_scaleQ = get<1>(get<2>(scale_context_qk));
      auto& tiled_prefetch_scaleK = get<0>(get<3>(scale_context_qk));
      auto  prefetch_iter_scaleK = get<1>(get<3>(scale_context_qk));
      prefetch_iter_scaleQ.data().coord_ = {q_coord, 0, l_coord};
      for (int D = 0; D < DTiles; D++) {
        prefetch(tiled_prefetch_scaleQ, prefetch_iter_scaleQ(_, _, _, D));
      }

      if constexpr (SparseKV) {
        // Unrolled so the ring index stays a compile-time register select.
        CUTLASS_PRAGMA_UNROLL
        for (int K = 0; K < Stages; K++) {
          const int k_coord = k_tile(K, K) * BLK_K + (subgroup_id % ATOM_K)  * SG_K;
          prefetch_iter_scaleK.data().coord_ = {k_coord, 0, l_coord};
          for (int D = 0; D < DTiles; D++) {
            prefetch(tiled_prefetch_scaleK, prefetch_iter_scaleK(_, _, _, D));
          }
        }
      } else {
        for (int K = 0; K < Stages; K++) {
          const int k_coord = K * BLK_K + (subgroup_id % ATOM_K)  * SG_K;
          prefetch_iter_scaleK.data().coord_ = {k_coord, 0, l_coord};
          for (int D = 0; D < DTiles; D++) {
            prefetch(tiled_prefetch_scaleK, prefetch_iter_scaleK(_, _, _, D));
          }
        }
      }
    }
    // Q scales are invariant over the K loop.  Materialize the D-tile
    // fragments once, after the scale prefetches, so each QK step only
    // loads K scale.  This is intentionally compile-time gated: retaining
    // these fragments can increase the live range and must be evaluated as a
    // separate variant.
    auto cached_scaleQ = [&]() {
      if constexpr (BlockScale) {
        using FragmentScaleQ = cute::remove_cvref_t<decltype(get<2>(get<0>(scale_context_qk)))>;
        std::array<FragmentScaleQ, DTiles> fragments;
        if constexpr (CacheQScale_) {
          const int q_coord = get<0>(blk_qv) * BLK_Q + (subgroup_id / ATOM_K) * SG_Q;
          auto& tiled_copy_scaleQ = get<0>(get<0>(scale_context_qk));
          auto copy_iter_scaleQ = get<1>(get<0>(scale_context_qk));
          copy_iter_scaleQ.data().coord_ = {q_coord, 0, l_coord};
          CUTLASS_PRAGMA_UNROLL
          for (int D = 0; D < DTiles; ++D) {
            copy(tiled_copy_scaleQ, copy_iter_scaleQ(_, _, _, D), fragments[D]);
          }
        }
        return fragments;
      } else {
        return cute::tuple<>{};
      }
    }();
    using Denom = sage_v3_online_p_mxfp4::OnesDenominator;
    typename Denom::B denominator_ones;
    typename Denom::S denominator_ones_scale;
    Denom::initialize_ones(denominator_ones, denominator_ones_scale);
    if (blk_k0 != 0) {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < tA_sum.size(); ++i) tA_sum(i) *= 16.0f;
    }
    if (blk_k0 == 0) {
      clear(tArA);
      fill(tA_max, cutlass::platform::numeric_limits<ElementA>::lowest());
      clear(tA_sum);
    }
    static_assert(VTiles == 1 && decltype(tA_sum.size())::value == 16);
    typename Denom::D denominator_acc[2];
    cute::for_each(cute::make_seq<2>{}, [&](auto half) {
      CUTLASS_PRAGMA_UNROLL
      for (int row = 0; row < 8; ++row)
        denominator_acc[decltype(half)::value][row] =
            tA_sum(decltype(half)::value * 8 + row);
    });
    constexpr int kAtomsPerD = decltype(get<2>(TileShapeQK{}))::value
                             / decltype(get<2>(typename TiledMMAQK::AtomShape_MNK{}))::value;
    /* Main loop body */
    auto mainloop_body = [&](auto cached_k, int K,
                             auto& copy_k_cur, auto& copy_v_cur,
                             auto& prefetch_v_cur, auto& tKgK_cur,
                             auto& tVgV_cur, auto& pVgV_cur) {
#if not defined(CUTLASS_TEST_FOR_CRI)
      /* Split barrier to keep threads together */
      barrier_arrive(ScopeWorkgroup);
#endif
      constexpr bool is_cache = decltype(cached_k)::value;

      int k_idx;
      if constexpr (is_cache) {
        k_idx = K;
        if constexpr (PagedKV) {
          k_idx = get_physical_k_tile(K, l_coord, seq_len_kv_cache);
        }
      } else {
        k_idx = K - kblocks_cache;
      }
      // V prefetch for next iteration (non-cache only; cache prefetch lives below).
      if constexpr (!is_cache) {
        prefetch(prefetch_v, prepared_pv);
        prepared_pv += v_seq_delta(kv_step(Stages));
      }
      auto compute_qk = [&](auto& scores, int qk_K, auto m_index,
                            auto advance_payload) {
        constexpr int kMIndex = decltype(m_index)::value;
        constexpr int kScoreRank =
            rank_v<cute::remove_cvref_t<decltype(scores)>>;
        static_assert(kMIndex >= -1 && kMIndex < 2);
        int qk_idx = qk_K;
        if constexpr (is_cache) {
          if constexpr (PagedKV) {
            qk_idx = get_physical_k_tile(qk_K, l_coord, seq_len_kv_cache);
          }
        } else {
          qk_idx = qk_K - kblocks_cache;
        }

        if constexpr (kMIndex < 0) {
          clear(scores);
        } else if constexpr (kScoreRank == 2) {
          clear(scores);
        } else {
          clear(scores(_, Int<kMIndex>{}, _));
        }
        CUTLASS_PRAGMA_UNROLL
        for (int D = 0; D < DTiles; D++) {
          if constexpr (is_cache) {
            copy(copy_k_cur, tKgK_cur(_,_,_,qk_idx,D), tKrK);
          } else {
            copy(copy_k, prepared_k[D], tKrK);
            if constexpr (decltype(advance_payload)::value) {
              prepared_k[D] += k_seq_delta(kv_step(0));
            }
          }

          reorder(tKrK, tSrK);

          if constexpr (BlockScale) {
            if constexpr (sizeof_bits_v<ElementQ> <= 8) {
              static_assert(SG_QK_D >= 32, "Intel Xe blockscaled MMA requires SG_QK_D to be at least 32.");
              static_assert(SG_PV_D >= 32, "Intel Xe blockscaled MMA requires SG_PV_D to be at least 32.");
            }

            static_assert(SG_Q == SG_P && SG_K == SG_PV_D && BLK_P == BLK_Q);

            const int q_coord = get<0>(blk_qv) * BLK_Q + (subgroup_id / ATOM_K)  * SG_Q;
            const int k_coord = k_tile(0, qk_K) * BLK_K + (subgroup_id % ATOM_K)  * SG_K;

            auto& tiled_copy_scaleQ = get<0>(get<0>(scale_context_qk));
            auto  copy_iter_scaleQ = get<1>(get<0>(scale_context_qk));
            auto& fragment_scaleQ = cached_scaleQ[D];
            if constexpr (!CacheQScale_) {
              // Bridge dispatched this instantiation for return_lse calls:
              // reload the Q scale per iteration exactly as the unflagged
              // path does (the cached-fragment build wedges the NHD+LSE
              // epilogue schedule; see PR body).
              copy_iter_scaleQ.data().coord_ = {q_coord, 0, l_coord};
              copy(tiled_copy_scaleQ, copy_iter_scaleQ(_, _, _, D), fragment_scaleQ);
            }
            auto& tiled_copy_scaleK = get<0>(get<1>(scale_context_qk));
            auto  copy_iter_scaleK = get<1>(get<1>(scale_context_qk));
            auto  fragment_scaleK = get<2>(get<1>(scale_context_qk));
            auto [gemm_qm_offsets, gemm_kn_offsets, gemm_qk_offsets, gemm_kk_offsets] = get<4>(scale_context_qk);

            using scaleQSize = decltype(size(fragment_scaleQ));
            using scaleKSize = decltype(size(fragment_scaleK));

            Tensor scaleQ_view = make_tensor(recast<intel::vector_t<ElementScaleQ, scaleQSize::value>>(fragment_scaleQ).data(),
                                             make_layout(Shape<_1, decltype(size<1>(tSrQ.shape())), _1>{}, Stride<_1, _0, _0>{}));
            Tensor scaleK_view = make_tensor(recast<intel::vector_t<ElementScaleK, scaleKSize::value>>(fragment_scaleK).data(),
                                             make_layout(Shape<_1, decltype(size<1>(tMmaK.shape())), _1>{}, Stride<_1, _0, _0>{}));

            auto zipped_q = make_zip_tensor(tSrQ_arr[D], scaleQ_view, gemm_qm_offsets, gemm_qk_offsets);
            auto zipped_k = make_zip_tensor(tMmaK, scaleK_view, gemm_kn_offsets, gemm_kk_offsets);

            copy_iter_scaleK.data().coord_ = {k_coord, 0, l_coord};

            copy(tiled_copy_scaleK, copy_iter_scaleK(_, _, _, D), fragment_scaleK);

            if constexpr (kMIndex < 0) {
              if (D == 0) {
                cute::gemm(mma_qk.without_acc(), zipped_q, zipped_k, scores);
              } else {
                cute::gemm(mma_qk, zipped_q, zipped_k, scores);
              }
            } else {
              static_assert(DTiles == 1,
                            "Partial QK-ahead is specialized for D128");
              if constexpr (kScoreRank == 2) {
                sage_v3_online_p_mxfp4::gemm_qk_m_to_half<kMIndex>(
                    mma_qk, zipped_q, zipped_k, scores);
              } else {
                sage_v3_online_p_mxfp4::gemm_qk_m<kMIndex>(
                    mma_qk, zipped_q, zipped_k, scores);
              }
            }
          } else {
            if constexpr (F8kvF16mma) {
              dequantize(tSrK, scale_k);
            }
            auto const& tSrQ_d = tSrQ_arr[D];
            if constexpr (kMIndex < 0) {
              if (D == 0) {
                cute::gemm(
                    mma_qk.without_acc(), tSrQ_d(_, _, 0), tSrK(_, _, 0), scores);
                CUTLASS_PRAGMA_UNROLL
                for (int k = 1; k < kAtomsPerD; k++) {
                  cute::gemm(
                      mma_qk, tSrQ_d(_, _, k), tSrK(_, _, k), scores);
                }
              } else {
                cute::gemm(mma_qk, tSrQ_d, tSrK, scores);
              }
            } else {
              static_assert(BlockScale,
                            "Partial QK-ahead currently requires BlockScale");
            }
          }
        }
      };

      auto& current_scores = tSrS;
      compute_qk(current_scores, K, Int<-1>{}, std::true_type{});

      /* K prefetch for next iteration */
      if constexpr (is_cache) {
        CUTLASS_PRAGMA_UNROLL
        for (int VV = 0; VV < VTiles; VV++) {
          prefetch(prefetch_v_cache, pVgV_cache(_,_,_,VV,k_idx));
        }
      } else {
        prefetch(prefetch_k, prepared_pk);
        prepared_pk += k_seq_delta(kv_step(Stages));
      }
      // Prefetch V scale
      if constexpr (BlockScale) {
        auto& tiled_prefetch_scaleV = get<0>(get<2>(scale_context_pv));
        auto  prefetch_iter_scaleV = get<1>(get<2>(scale_context_pv));
        CUTLASS_PRAGMA_UNROLL
        for (int VV = 0; VV < VTiles; VV++) {
          const int v_coord = get<1>(blk_qv) * VTiles * BLK_V + VV * BLK_V + (subgroup_id % ATOM_V) * SG_V;
          prefetch_iter_scaleV.data().coord_ = {v_coord, 0, l_coord};
          prefetch(tiled_prefetch_scaleV, prefetch_iter_scaleV(_, _, _, k_tile(0, K - kblocks_cache)));
        }
      }
      /* Causal masking - only in non-cache mode */
      if constexpr (!is_cache && CausalMask) {
        if (K == total_blk - 1) {
          // Need to get global col and row indices to mask the elements.
          // Use the logical new-KV tile index (K - kblocks_cache) so that
          // col_idx correctly reflects the position within the new-KV segment
          // even when seq_len_kv_cache is not a multiple of BLK_K (i.e.
          // kblocks_cache * BLK_K > seq_len_kv_cache).
          int new_k_tile = K - kblocks_cache;
          Tensor cPgP = make_identity_tensor(make_shape(seq_len_qo, seq_len));
          Tensor gP = local_tile(cPgP, take<0,2>(TileShapeQK{}), make_coord(get<0>(blk_qv), new_k_tile));
          auto cS_thread = thr_mma_qk.partition_C(gP);
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < current_scores.size(); ++i) {
            int row_idx = get<0>(cS_thread(i));
            // get<1>(cS_thread(i)) is the new-KV-local column; add seq_len_kv_cache
            // to get the logical full-sequence column coordinate.
            int col_idx = get<1>(cS_thread(i)) + seq_len_kv_cache;
            if (col_idx - seq_len_kv_cache - full_tile_offset > row_idx - discard_seq_coord) {
              current_scores(i) = ElementS(-INFINITY);
            }
          }
        }
      }
      /* k masking for remainder tiles (cache and new). The reference
       * example's FragSRow mask block is provably inert on device (a
       * one-element row fragment broadcast across the 64/128-wide QK-C
       * fragment indexes past it and no-ops), so it never validated the
       * remainder path. Replace it with the coordinate predicate the causal
       * block above already uses: identity-partition the panel over the full
       * logical [q,k] grid and set pad columns to -INFINITY. Gated on
       * AssumeAlignedK so the aligned instantiation compiles this branch out
       * and keeps the K-loop instruction multiset byte-identical. */
      if constexpr (!AssumeAlignedK) {
        int seq_len_new = seq_len - seq_len_kv_cache;
        bool check_remainder_k = (seq_len_new % get<1>(TileShapeQK{}) != 0);
        bool check_remainder_k_cache = CachedKV && (seq_len_kv_cache % get<1>(TileShapeQK{}) != 0);
        bool has_remainder = is_cache
            ? (check_remainder_k_cache && K == kblocks_cache - 1)
            : (check_remainder_k && k_tile(0, K) == total_blk - 1);
        if (has_remainder) {
          int seq_bound = is_cache ? seq_len_kv_cache : seq_len;
          // Dense path: k_tile(0, K - kblocks_cache) is K - kblocks_cache.
          int logical_k_tile = is_cache ? K : k_tile(0, K - kblocks_cache);
          Tensor cPgP = make_identity_tensor(make_shape(seq_len_qo, seq_len));
          Tensor gP = local_tile(cPgP, take<0,2>(TileShapeQK{}),
                                 make_coord(get<0>(blk_qv), logical_k_tile));
          auto cS_thread = thr_mma_qk.partition_C(gP);
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < current_scores.size(); ++i) {
            if (get<1>(cS_thread(i)) >= seq_bound) {
              current_scores(i) = ElementS(-INFINITY);
            }
          }
        }
      }

      // Fold Q*K  scale into params.scale
      ElementS qk_scale = params.scale;
      if constexpr (PerTensorScale) {
        qk_scale = params.scale * ElementS(scale_q) * ElementS(scale_k);
      }
      static_assert(VTiles == 1,
                    "Prepacked-V Sage V3 uses the production PV N=128 geometry");
      if constexpr (is_cache) {
        copy(copy_v_cur, tVgV_cur(_,_,_,0,k_idx), tVrV);
      } else {
        copy(copy_v, prepared_v[0], tVrV);
        prepared_v[0] += v_seq_delta(kv_step(0));
      }
      if constexpr (BlockScale) {
        // Issue the V-scale demand load before softmax so the fused
        // probability generation and packing can overlap its latency.
        const int v_coord = get<1>(blk_qv) * VTiles * BLK_V +
                            (subgroup_id % ATOM_V) * SG_V;
        auto& tiled_copy_scaleV = get<0>(get<1>(scale_context_pv));
        auto  copy_iter_scaleV = get<1>(get<1>(scale_context_pv));
        auto& fragment_scaleV = get<2>(get<1>(scale_context_pv));
        copy_iter_scaleV.data().coord_ = {v_coord, 0, l_coord};
        // Physical V tile: k_tile(0, K) is K itself on the dense path.
        copy(tiled_copy_scaleV, copy_iter_scaleV(_, _, _, k_tile(0, K)),
             fragment_scaleV);
      }
      constexpr int kOnlinePScaleRows = SG_P;
      constexpr int kOnlinePScaleGroups = ceil_div(SG_PV_D, int(GROUP_K));
      static_assert(kOnlinePScaleGroups == 2 &&
                        kOnlinePScaleRows == SG_P,
                    "Online-P expects two K=32 E2M1 scale groups");
      uint8_t p_scale[kOnlinePScaleGroups]{};
      auto [rescale, tS_partial_sum, subgroup_needs_rescale] =
          softmax_online_e2m1(
              current_scores, tA_max, tA_sum, qk_scale, p_scale, [&](auto row_pair, auto... packed_values) {
                if constexpr (sizeof...(packed_values) == 1) {
                  using Packed = sage_v3_online_p_mxfp4::PackedE2M1PReorder::Mode02Output;
                  auto* dst = cute::recast_ptr<Packed>(tArP.data());
                  ((dst[decltype(row_pair)::value] = packed_values), ...);
                } else {
                  sage_v3_online_p_mxfp4::PAccumulatorToBdpaSA::
                      xe_inline_packed_row_pair_nogate<
                          decltype(row_pair)::value>(current_scores, tArP);
                }
              });
      auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
      constexpr int kSumSize = decltype(tA_sum.size())::value;
      constexpr bool kSumDivVT = (kSumSize % VTiles == 0);
      constexpr int kSumPerVT = kSumDivVT ? (kSumSize / VTiles) : 0;
      using ElementP = typename TiledMMAPV::ValTypeA;
      // Use Xe's native collective conversion/relayout in the hot path.
      // It is the validated QK-C to PV-A conversion for this kernel ABI.
      // P was packed pair-by-pair as fused softmax produced its FP32 values.

      /* GEMM 2: A += P * V, split in v dimension.
        tArA rescaling is fused to per-VTile */
      // MXFP4 SDPA uses BDPAS for PV as well: P is converted to the MMA
      // E2M1 fragment type after softmax and carries its runtime UE8M0
      // scale; V carries its own UE8M0 scale from global memory.
      // The P-scale fragment is per-block and identical for every VV panel;
      // fill it once here instead of once per VTile iteration.  Must bind a
      // REFERENCE: get<2> returns the fragment by value, and the VV loop's
      // own fetch copies it — filling a discarded copy zeroes the scales.
      if constexpr (BlockScale) {
        auto& tiled_copy_scaleP = get<0>(get<0>(scale_context_pv));
        auto& fragment_scaleP = get<2>(get<0>(scale_context_pv));
        using scalePSize = decltype(size(fragment_scaleP));
        // make_scaled_copy() represents P scales as a 32-wide row tile
        // interleaved over SIMD16. Only the active SG_P rows carry scales;
        // every unused scale column must remain neutral.
        int const lane = sg.get_local_id();
        // One QK N=64 panel feeds two PV K=32 BDPAS blocks. Both must share
        // the QK panel-local max and its UE8M0-compatible scale.
        // They MUST share
        // this QK panel's single row max, m_k. Thus scale slots 0 and 2 both
        // receive 2^ceil(m_k); slots 1 and 3 are SG_P padding. The payloads
        // in both K=32 halves were formed as exp2(logit - m_k + 8), so this
        // shared scale reconstructs one common weight basis, exp2(logit + 8),
        // before cross-QK-block accumulation. Do not independently normalize
        // the two K=32 halves without also changing their payload exponents
        // and denominator factors.
        //
        // The common -64 accumulation bias is already folded into rescale.
        // It keeps multi-panel FP32 numerator/denominator reductions finite
        // and cancels exactly in the final ratio; see
        // docs/handoff_s256_correctness.md.
        //
        static_assert(scalePSize::value == 4,
                      "Online-P expects two live and two padding scale slots");
        fragment_scaleP(0) =
            ElementScaleP::bitcast(p_scale[0]);
        fragment_scaleP(1) = ElementScaleP::bitcast(127);
        fragment_scaleP(2) =
            ElementScaleP::bitcast(p_scale[1]);
        fragment_scaleP(3) = ElementScaleP::bitcast(127);
      }
      CUTLASS_PRAGMA_UNROLL
      for (int VV = 0; VV < VTiles; VV++) {
        // V was quantized in compact per-atom BDPAS-B order.  tMmaV aliases
        // the block-load registers, so the sub-byte UV reorder network must
        // not run here.  Without this guard the reorder still expands to
        // 256 shl + 256 shr + 64 bfn whose only consumer, tArV, is dead.
        // MXFP4-PV: rescale the O accumulator by the running-max factor.
        if (subgroup_needs_rescale != 0u) {
        CUTLASS_PRAGMA_UNROLL
        for (int i = tArA.size() / VTiles - 1; i >= 0; i--)
          tArA(_,_,_,VV)(i) *= broadcast<0>(rescale, tArA, i);
        cute::for_each(cute::make_seq<2>{}, [&](auto half) {
          Denom::rescale<decltype(half)::value>(
              denominator_acc[decltype(half)::value], rescale(0));
        });
        }

        if constexpr (kSumDivVT
                      && false
        ) {
          CUTLASS_PRAGMA_UNROLL
          for (int j = 0; j < kSumPerVT; j++) {
            int const i = VV * kSumPerVT + j;
            tA_sum(i) = tA_sum(i) * group_broadcast(sg, rescale(0), i) +
                        tS_partial_sum(i)
                        ;
          }
        }
        if constexpr (BlockScale) {
          auto& tiled_copy_scaleP = get<0>(get<0>(scale_context_pv));
          // P's scale is computed after softmax; V's scale comes from memory
          // and was demand-loaded before softmax (the early V-scale load).
          auto  fragment_scaleP = get<2>(get<0>(scale_context_pv));
          auto  fragment_scaleV = get<2>(get<1>(scale_context_pv));
          auto [gemm_p_offsets, gemm_v_offsets, gemm_pk_offsets, gemm_vk_offsets] = get<3>(scale_context_pv);

          using scalePSize = decltype(size(fragment_scaleP));
          using scaleVSize = decltype(size(fragment_scaleV));

          Tensor scaleP_view = make_tensor(recast<intel::vector_t<ElementScaleV, scalePSize::value>>(fragment_scaleP).data(),
                                           make_layout(Shape<_1, decltype(size<1>(tArP.shape())), _1>{}, Stride<_1, _0, _0>{}));
          Tensor scaleV_view = make_tensor(recast<intel::vector_t<ElementScaleV, scaleVSize::value>>(fragment_scaleV).data(),
                                           make_layout(Shape<_1, decltype(size<1>(tArV.shape())), _1>{}, Stride<_1, _0, _0>{}));

          auto zipped_p = make_zip_tensor(tArP, scaleP_view, gemm_p_offsets, gemm_pk_offsets);
          auto zipped_v = make_zip_tensor(tMmaV, scaleV_view, gemm_v_offsets, gemm_vk_offsets);

          static_assert(VTiles == 1 && decltype(tA_sum.size())::value == 16);
          auto& denominator_scale = *cute::recast_ptr<typename Denom::S>(fragment_scaleP.data());
          cute::for_each(cute::make_seq<2>{}, [&](auto half) {
            constexpr int h = decltype(half)::value;
            auto p_atom = cute::recast<typename Denom::A>(tArP(_, h, 0));
            auto& d_atom = denominator_acc[h];
            Denom::atom<h>(d_atom, p_atom(0), denominator_ones,
                           denominator_scale, denominator_ones_scale);
          });

          cute::gemm(mma_pv, zipped_p, zipped_v, tArA(_,_,_,VV));
        } else {
          if constexpr (F8kvF16mma) {
            dequantize(tArV, scale_v);
          }
          cute::gemm(mma_pv, tArP, tArV, tArA(_,_,_,VV));
        }
      }


      /* K prefetch */
      int K_next = K + Stages;
      if constexpr (is_cache) {
        if (K_next < kblocks_cache) {
          int physical_K_next = K_next;
          if constexpr (PagedKV) {
            physical_K_next = get_physical_k_tile(K_next, l_coord, seq_len_kv_cache);
          }
          for (int D = 0; D < size<4>(pKgK_cache); D++) {
            prefetch(prefetch_k_cache, pKgK_cache(_,_,_,physical_K_next,D));
          }
        }
      }
      // Prefetch K scale
      if constexpr (BlockScale) {
        auto& tiled_prefetch_scaleK = get<0>(get<3>(scale_context_qk));
        auto  prefetch_iter_scaleK = get<1>(get<3>(scale_context_qk));
        const int k_coord_next = k_tile(Stages, K_next - kblocks_cache) * BLK_K + (subgroup_id % ATOM_K) * SG_K;
        prefetch_iter_scaleK.data().coord_ = {k_coord_next, 0, l_coord};
        for (int D = 0; D < DTiles; D++) {
          prefetch(tiled_prefetch_scaleK, prefetch_iter_scaleK(_, _, _, D));
        }
      }
#if not defined(CUTLASS_TEST_FOR_CRI)
      barrier_wait(ScopeWorkgroup);
#endif
    };

    /* Main loop, blocked in k. */
    if constexpr (SparseKV) {
      for (int K = 0; K < blk_k1; K++) {
        mainloop_body(std::bool_constant<false>{}, K,
                      copy_k, copy_v,
                      prefetch_v, tKgK,
                      tVgV, pVgV);
        ring.advance();
      }
    } else {
    if constexpr (CachedKV) {
      for (int K = blk_k0; K < kblocks_cache; K++) {
        mainloop_body(std::bool_constant<true>{}, K,
                      copy_k_cache, copy_v_cache,
                      prefetch_v_cache, tKgK_cache,
                      tVgV_cache, pVgV_cache);
      }
    }

    for (int K = (blk_k0 > kblocks_cache ? blk_k0 : kblocks_cache); K < blk_k1; K++) {
      mainloop_body(std::bool_constant<false>{}, K,
                    copy_k, copy_v,
                    prefetch_v, tKgK,
                    tVgV, pVgV);
    }
    }
    // Preserve the epilogue ABI, which sums sixteen lane partials per row.
    cute::for_each(cute::make_seq<2>{}, [&](auto half) {
      CUTLASS_PRAGMA_UNROLL
      for (int row = 0; row < 8; ++row)
        tA_sum(decltype(half)::value * 8 + row) =
            denominator_acc[decltype(half)::value][row] * 0.0625f;
    });
  }

  // Single step of blocked softmax.


  template <int PScaleCount, class PScaleStorage, class PackPair>
  CUTLASS_DEVICE
  auto
  softmax_online_e2m1(
      FragS           & tS,
      FragARow        & tA_max,
      FragSPartialRow & tA_sum,
      ElementS          qk_scale,
      PScaleStorage    (&p_scale)[PScaleCount],
      PackPair        && pack_pair) {
    constexpr int kPScaleRows = SG_P;
    constexpr int kPScaleGroups = ceil_div(SG_PV_D, int(GROUP_K));
    static_assert(kPScaleGroups == 2);
    static_assert(PScaleCount == kPScaleGroups);
    static_assert(decltype(tA_max.size())::value == 1);
    static_assert(std::is_same_v<ElementScaleP, cutlass::float_ue8m0_t>);

    auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
    float const kNoScore =
        cutlass::platform::numeric_limits<float>::lowest();
    auto tS_bmax = reduce<1, ReduceMode::Full, /*EnableFast64Rows=*/!CausalMask>(
        tS, sycl::maximum<void>{});
    float const owned_group_max[2] = {
        float(tS_bmax(0)), float(tS_bmax(0))};
    ElementS const block_score_max = ElementS(sycl::fmax(
        owned_group_max[0], owned_group_max[1]));
    ElementS const old_max = tA_max(0);
    // Lazy (thresholded) running-max update. The running max only moves when
    // the panel max exceeds it by more than DEEPKLOX_SAGE_V3_PURE_LAZY_TAU
    // (log2 units). A stale max is exact for the P payload: the per-panel
    // UE8M0 P scale below is derived from this panel's own max relative to
    // new_max, so only that exponent shifts (by at most tau); the O
    // accumulator and the denominator grow by at most 2^tau in fp32 and cancel
    // in O / l. Skipping the update skips the 144-slot O/denominator rescale.
    // tau == 0 is exactly the original max().
#ifndef DEEPKLOX_SAGE_V3_PURE_LAZY_TAU
#define DEEPKLOX_SAGE_V3_PURE_LAZY_TAU 8
#endif
    ElementS const panel_max = qk_scale * block_score_max;
    ElementS const new_max =
        (panel_max > old_max + ElementS(DEEPKLOX_SAGE_V3_PURE_LAZY_TAU))
            ? panel_max : old_max;
    FragARow rescale;
    rescale(0) = sycl::native::exp2(old_max - new_max);
    tA_max(0) = new_max;
    uint32_t const subgroup_needs_rescale =
        FLASH_NAMESPACE::subgroup_any_less(old_max, new_max);

    // Fold log2(1/scale) into the running-max subtrahend consumed by
    // the exp2 argument, so the existing per-element mad absorbs the whole
    // P normalization and all 64 normalize multiplies disappear. The E2M1
    // scale is UE8M0, so log2(1/scale) is an exact integer and the fold is
    // numerically identical to the multiply it replaces.
    // Construct the UE8M0 exponent in FP arithmetic (ceil + clamp + add).
    // UOS (Qmax = 7.25): log2(7.25) = 2.857980966567993 = 0x1.6dd252p+1f
    // (TFS uses Qmax = 6.00: log2(6.00) = 2.584962500721156 = 0x1.4ae00ep+1f).
    float const scale_exponent = sycl::clamp(
        sycl::ceil(float(qk_scale) * owned_group_max[0] - float(new_max) -
                   0x1.6dd252p+1f),
        -127.0f, 127.0f);
    uint8_t const scale_byte = static_cast<uint8_t>(scale_exponent + 127.0f);
    sage_v3_online_p_mxfp4::DirectUE8M0Scale const direct{
        scale_byte, static_cast<uint8_t>(254u - scale_byte)};
    p_scale[0] = p_scale[1] = direct.scale;
    float const maxbias_reciprocal_exponent = -scale_exponent;
    // Recovers the unnormalized row sum for the denominator recurrence, which
    // must stay in the true-probability basis.
    float const maxbias_denominator_fix =
        float(ElementScaleP::bitcast(direct.scale));

    // Produce, sum, normalize, and pack one pair at a time. The pack call
    // consumes exactly the normalized pair, giving the compiler only natural
    // producer-consumer dependencies and eliminating both later full scans.
    FragSPartialRow tS_partial_sum;
    // Both hardware EXP and the fused ALU producer must use the normalized
    // basis. Apply the bias before constructing the Schraudolph constants.
    // Restore the persistent running maximum after packing below.
    tA_max(0) = new_max - maxbias_reciprocal_exponent;
    // exp2(q*S - m) via Schraudolph is bitcast(int(2^23*(q*S - m + 127 - C))).
    // Distributing 2^23 lets the existing per-element mad carry the whole
    // affine part, leaving only the convert. With max-bias normalization the
    // subtrahend also depends on the current panel's P scale.
    // The fused P producer below emits BF16 bits directly: the Schraudolph
    // line in 2^7 units (the FP32 constant divided by 2^16).
    ElementS const qk_scale_schraudolph = qk_scale * ElementS(128.0f);
    FragARow tA_max_schraudolph;
    tA_max_schraudolph(0) =
        tA_max(0) * ElementS(128.0f) - ElementS(1064866805.0f / 65536.0f);
    // The native packed-P denominator consumes the quantized probabilities.
    // Every pure instantiation (LSE ones included) takes this fused producer,
    // so O does not depend on return_lse and every prepacked V buffer uses the
    // one interleaved key order.
    if constexpr (!CachedKV && !CausalMask && DTiles == 1 && BlockScale) {
      // Apply the row bias, convert paired DWORDs, and gather BF16 words.
      clear(tS_partial_sum);
      cute::for_each(cute::make_seq<8>{}, [&](auto pair_c) {
        constexpr int row = 2 * decltype(pair_c)::value;
        using Packer = sage_v3_online_p_mxfp4::PackedE2M1PReorder;
        typename Packer::Mode02Output packed;
        Packer::pack_dword_exp_pair<row>(
            qk_scale_schraudolph, tA_max_schraudolph(0),
            tS(row), tS(16 + row), tS(32 + row), tS(48 + row),
            tS(row + 1), tS(17 + row), tS(33 + row), tS(49 + row), packed);
        pack_pair(pair_c, packed);
      });
    } else {
      // The pure V prepack always interleaves V's keys (P byte q carries keys
      // q and q + 32), which only the fused producer above emits.
      static_assert(sizeof(ElementS) == 0,
                    "Sage V3 pure: the fused BF16 P producer is required");
    }
    tA_max(0) = new_max;
    // tS now holds P/scale, so the row sums are in the scaled basis. Restore
    // the true-probability basis the denominator recurrence expects.
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < decltype(tS_partial_sum.size())::value; ++i) {
      tS_partial_sum(i) *=
          group_broadcast(sg, maxbias_denominator_fix, i);
    }

    constexpr int kSumSize = decltype(tA_sum.size())::value;
    constexpr bool kSumDivVT = (kSumSize % VTiles == 0);
    if constexpr (!kSumDivVT) {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < kSumSize; ++i) {
        tA_sum(i) = tA_sum(i) * group_broadcast(sg, rescale(0), i) +
                    tS_partial_sum(i)
                    ;
      }
    }
    return cute::make_tuple(rescale, tS_partial_sum, subgroup_needs_rescale);
  }

  CUTLASS_DEVICE
  auto
  softmax(FragS          & tS,        // Softmax src/dst block
          FragARow       & tA_max,    // Softmax row-wise max accumulator
          FragSPartialRow& tA_sum,    // Softmax row-wise partial sum (per-lane)
          ElementS         qk_scale) {//  Q*K scale fold with original scale
    return softmax(tS, tA_max, tA_sum, qk_scale, [](auto) {});
  }

  template <class PackPair>
  CUTLASS_DEVICE
  auto
  softmax(FragS          & tS,
          FragARow       & tA_max,
          FragSPartialRow& tA_sum,
          ElementS         qk_scale,
          PackPair       && pack_pair) {
    // E2M1 P cannot use a fixed +8 exponent bias because its maximum
    // payload is 6. Quantize P per K=32 group after softmax and use a
    // running maximum to align the accumulator across K blocks.
    auto tS_bmax = reduce<1, ReduceMode::Full, /*EnableFast64Rows=*/!CausalMask>(tS, sycl::maximum<void>{});
    FragARow rescale;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tA_max.size(); i++) {
      ElementS new_max = sycl::max(tA_max(i), qk_scale * tS_bmax(i));
      rescale(i) = sycl::native::exp2(tA_max(i) - new_max);
      tA_max(i) = new_max;
    }

    /* Scale S and subtract maxima, then exponentiate */
    // MXFP4-PV: no +8 payload bias (E2M1 max=6 cannot hold exp2(x+8));
    // P is amax-quantized after exponentiation instead.
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS.size(); i++) {
      tS(i) = sycl::native::exp2(qk_scale * tS(i) - broadcast<0>(tA_max, tS, i));
    }

    /* Per-lane vertical partial sum (deferred horizontal reduction) */
    auto tS_partial_sum = reduce<1, ReduceMode::Vertical>(tS, sycl::plus<void>{});

    constexpr int kSumSize = decltype(tA_sum.size())::value;
    constexpr bool kSumDivVT = (kSumSize % VTiles == 0);

    // When tA_sum.size() does not divide VTiles (e.g. decode with q=1),
    // rescale + accumulate sums once here instead of fusing per VTile.
    if constexpr (!kSumDivVT) {
      auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < kSumSize; i++) {
        // MXFP4-PV: running-max domain — the accumulated sum is rescaled by
        // the same factor as the O accumulator, then the new partial adds.
        tA_sum(i) = tA_sum(i) * group_broadcast(sg, rescale(0), i) + tS_partial_sum(i);
      }
    }

    return cute::make_tuple(rescale, tS_partial_sum);
  }
};


template <typename SGLayoutQK>
CUTLASS_HOST_DEVICE
constexpr auto
get_sg_layout_pv(SGLayoutQK const&)
{
  return make_layout(
    get<0>(SGLayoutQK{}),
    Layout<_1, _0>{},
    get<1>(SGLayoutQK{})
  );
}

// Get a P*V TiledMMA given K*Q tile size and SG configuration, for mainloops
//   not supporting S data interchange among subgroups (e.g. XeDefault).
template <typename MMAOp,
          typename WGTileQK,
          typename SGLayoutQK,
          typename TileV>
CUTLASS_HOST_DEVICE
constexpr auto
get_tiled_mma_pv(MMAOp const&, WGTileQK const& wg_tile_qk, SGLayoutQK const& sg_layout_qk, TileV const&) {
  using TileQ = decltype(get<0>(wg_tile_qk));
  using TileK = decltype(get<1>(wg_tile_qk));

  using WGTilePV = Shape<TileQ, TileV, TileK>;
  using SGLayoutPV = decltype(get_sg_layout_pv(sg_layout_qk));

  static_assert(size(SGLayoutPV{}) == size(SGLayoutQK{}),
                "Q*K cannot be parallelized in the head size dimension");

  return TiledMMAHelper<MMAOp, WGTilePV, SGLayoutPV>{};
}

} // namespace sage_v3_online_p_sparse::collective

/////////////////////////////////////////////////////////////////////////////////////////////////
