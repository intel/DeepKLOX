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
#include "mha/xe_3/utils/mha_varlen.hpp"
#include "common/schraudolph_exp2.hpp"
#include "sparge/block_sparse_ktile.hpp"
#include "mla/xe_3/subgroup_utils.hpp"

namespace sage_v3_sparse {

template <int Stages> class XeDefault {};   // Default FMHA mainloop, P in registers.

};

namespace sage_v3_sparse::collective {

using namespace cute;

#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
// The panel-scale caller guarantees -127 <= exponent <= 0, so the power-of-two
// build is one shift plus the single -127 subnormal case.
CUTE_DEVICE
float
power_of_two_from_bounded_panel_exponent(int exponent)
{
  uint32_t const bits =
      (uint32_t(exponent + 127) << 23) |
      (uint32_t(exponent == -127) << 22);
  return sycl::bit_cast<float>(bits);
}

// c_new = max(c_prev, c_k) >= c_prev, so the accumulator exponent is never
// positive; the subnormal and flushed-to-zero tails are exact masks and the
// first panel (exponent 0) yields 1.0f without a separate branch.
CUTE_DEVICE
float
power_of_two_from_nonpositive_exponent(int exponent)
{
  int const subnormal_shift = sycl::clamp(exponent + 149, 0, 22);
  uint32_t const normal_bits = uint32_t(exponent + 127) << 23;
  uint32_t const subnormal_bits = uint32_t(1) << subnormal_shift;
  uint32_t const normal_mask =
      uint32_t(0) - uint32_t(exponent >= -126);
  uint32_t const nonzero_mask =
      uint32_t(0) - uint32_t(exponent >= -149);
  uint32_t const bits =
      (normal_bits & normal_mask) |
      (subnormal_bits & ~normal_mask & nonzero_mask);
  return sycl::bit_cast<float>(bits);
}

template <class ElementP>
struct PackedFP8PReorder;

template <>
struct PackedFP8PReorder<cutlass::float_e4m3_t> {
  CUTE_DEVICE static void
  pack(float const& src0, float const& src1, float const& src2, float const& src3,
       cute::intel::uchar4& dst)
  {
    asm (
      "{\n"
      ".decl IN_F0 v_type=G type=F num_elts=16 alias=<%1,0>\n"
      ".decl IN_F1 v_type=G type=F num_elts=16 alias=<%2,0>\n"
      ".decl IN_F2 v_type=G type=F num_elts=16 alias=<%3,0>\n"
      ".decl IN_F3 v_type=G type=F num_elts=16 alias=<%4,0>\n"
      ".decl OUT_B v_type=G type=B num_elts=64 alias=<%0,0>\n"
      ".decl TMP_HF v_type=G type=HF num_elts=64 align=64\n"
      "mov  (M1, 16) TMP_HF(0,0)<1>  IN_F0(0,0)<1;1,0>\n"
      "mov  (M1, 16) TMP_HF(0,16)<1> IN_F1(0,0)<1;1,0>\n"
      "mov  (M1, 16) TMP_HF(1,0)<1>  IN_F2(0,0)<1;1,0>\n"
      "mov  (M1, 16) TMP_HF(1,16)<1> IN_F3(0,0)<1;1,0>\n"
      "fcvt (M1_NM, 32) OUT_B(0,0)<1>  TMP_HF(0,0)<1;1,0>\n"
      "fcvt (M1_NM, 32) OUT_B(0,32)<1> TMP_HF(1,0)<1;1,0>\n"
      "}\n"
      : "=rw"(dst)
      : "rw"(src0), "rw"(src1), "rw"(src2), "rw"(src3)
    );
  }

};
#else
CUTE_DEVICE
float
power_of_two_from_bounded_panel_exponent(int)
{
  CUTE_INVALID_CONTROL_PATH(
      "power_of_two_from_bounded_panel_exponent requires Intel Xe SYCL device target");
}

CUTE_DEVICE
float
power_of_two_from_nonpositive_exponent(int)
{
  CUTE_INVALID_CONTROL_PATH(
      "power_of_two_from_nonpositive_exponent requires Intel Xe SYCL device target");
}

template <class ElementP>
struct PackedFP8PReorder {
  CUTE_DEVICE static void
  pack(float const&, float const&, float const&, float const&, cute::intel::uchar4&)
  {
    CUTE_INVALID_CONTROL_PATH("PackedFP8PReorder requires Intel Xe SYCL device target");
  }

};
#endif

template <class DispatchPolicy_,
          bool CausalMask_,
          bool BlockScale_,
          bool F8kvF16mma_,
          bool PerTensorScale_,
          bool CachedKV_,
          bool PagedKV_,
          bool AssumeAlignedK_,
          class TiledMMAQK_,          // Tiling for Q*K GEMM
          class TiledMMAPV_,          // Tiling for P*V GEMM
          int VTiles_,                // # of tiles in V dimension
          int DTiles_,                // # of QK d-tiles swept per row block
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
          bool AssumeAlignedK_,
          class TiledMMAQK_, class TiledMMAPV_, int VTiles_, int DTiles_,
          class TensorQ_, class TensorK_, class TensorV_,
          class TensorScaleQ_, class TensorScaleK_, class TensorScaleV_,
          class TensorK_cache_, class TensorV_cache_,
          class TiledCopyQ_, class TiledCopyK_, class TiledCopyV_,
          class TiledCopyK_cache_, class TiledCopyV_cache_, bool SparseKV_>
struct FMHAFwdMainloop<XeDefault<Stages>, CausalMask_, BlockScale_, F8kvF16mma_,
                       PerTensorScale_, CachedKV_, PagedKV_, AssumeAlignedK_,
                       TiledMMAQK_, TiledMMAPV_, VTiles_, DTiles_,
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
  // DTiles is the number of QK d-tiles one work-group sweeps before the
  // softmax row is complete; it is passed explicitly by the head-dim config
  // rather than derived, because split-output shapes cover less than the
  // full head with one work group (VTiles * BLK_V < head dim) while still
  // reading the whole head for QK. can_implement then ties both to the
  // runtime problem shape -- a mismatch would silently truncate the dot
  // product instead of failing.
  static constexpr int DTiles = DTiles_;
  static_assert(DTiles > 0, "DTiles must be positive");
  static_assert(DTiles * decltype(get<2>(TileShapeQK{}))::value
                    % (VTiles * decltype(get<1>(TileShapePV{}))::value) == 0,
                "The QK d-extent swept per row block must be a multiple of the "
                "per-work-group V coverage (DTiles * BLK_QK_D % VTiles * BLK_V); "
                "check the ShapeQK/ShapePV tile configuration for this head dimension.");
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

  CUTE_DEVICE
  static ElementS schraudolph_saturating_bits(ElementS x) {
    return deepklox::exp2_detail::schraudolph_saturating_bits<ElementS>(x);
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

    auto tSrS = thr_mma_qk.partition_sg_fragment_C(cP);
    auto tArP = thr_mma_pv.partition_sg_fragment_A(cP);

    auto tVrV = thr_copy_v.partition_sg_fragment_D(gV_split(_,_,0,0));
    auto tArV = thr_mma_pv.partition_sg_fragment_B(gV_split(_,_,0,0));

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
        int const v_scale_tiles = SparseKV ? total_blk : blk_k1;
        auto scale_copy_P = cutlass::gemm::collective::make_scaled_copy<ScaleCopyPV, ElementScaleP, SG_P, SG_PV_D, GROUP_K>(scaleV);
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
    // Physical tiles of logical K .. K + Stages + 2; the body reads up to
    // K + Stages + 1, so the newest entry's load has a full iteration to land.
    deepklox::block_sparse::TileRing<Stages + 3> ring;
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

    const int k_start = SparseKV
        ? ring.t[0]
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

      CUTLASS_PRAGMA_UNROLL
      for (int K = 0; K < Stages; K++) {
        const int k_coord = (SparseKV ? ring.t[K] : K) * BLK_K + (subgroup_id % ATOM_K)  * SG_K;
        prefetch_iter_scaleK.data().coord_ = {k_coord, 0, l_coord};
        for (int D = 0; D < DTiles; D++) {
          prefetch(tiled_prefetch_scaleK, prefetch_iter_scaleK(_, _, _, D));
        }
      }
    }
    // Q and its scales are invariant across the K partition.
    auto q_scale_fragments = [&]() {
      if constexpr (BlockScale) {
        auto& scale_copy = get<0>(get<0>(scale_context_qk));
        auto scale_iter = get<1>(get<0>(scale_context_qk));
        using Fragment = cute::remove_cvref_t<decltype(get<2>(get<0>(scale_context_qk)))>;
        std::array<Fragment, DTiles> fragments;
        scale_iter.data().coord_ = {
            get<0>(blk_qv) * BLK_Q + (subgroup_id / ATOM_K) * SG_Q, 0, l_coord};
        CUTLASS_PRAGMA_UNROLL
        for (int D = 0; D < DTiles; ++D) {
          copy(scale_copy, scale_iter(_, _, _, D), fragments[D]);
        }
        return fragments;
      } else {
        return cute::tuple<>{};
      }
    }();

    // Keep scale descriptors across panels, just as for the K/V data loads.
    // K scales are one panel ahead; V scales are loaded before softmax.
    auto scale_payloads = [&]() {
      if constexpr (BlockScale && !CachedKV) {
        auto& copy_k_scale = get<0>(get<1>(scale_context_qk));
        auto iter_k = get<1>(get<1>(scale_context_qk));
        iter_k.data().coord_ = {int(k_start * BLK_K + (subgroup_id % ATOM_K) * SG_K), 0, l_coord};
        using PayloadK = decltype(prepare_payloads(copy_k_scale, iter_k(_, _, _, 0)));
        std::array<PayloadK, DTiles> pk;
        using FragmentK = cute::remove_cvref_t<decltype(get<2>(get<1>(scale_context_qk)))>;
        std::array<FragmentK, DTiles> fk;
        CUTLASS_PRAGMA_UNROLL
        for (int D = 0; D < DTiles; ++D) {
          pk[D] = prepare_payloads(copy_k_scale, iter_k(_, _, _, D));
          copy(copy_k_scale, pk[D], fk[D]);
          pk[D] += make_coord(kv_step(0), _0{});
        }
        auto& copy_v_scale = get<0>(get<1>(scale_context_pv));
        auto iter_v = get<1>(get<1>(scale_context_pv));
        // One prepared payload per VV tile: the V-scale rows are the head
        // dim, so VV picks a BLK_V-wide window into it. VTiles==1 keeps the
        // original single payload; VTiles>1 stages every tile up front and
        // the PV loop advances/consumes them independently (each covers the
        // same KV-group sequence, so they advance in lockstep per panel).
        std::array<decltype(prepare_payloads(copy_v_scale, iter_v(_, _, _, k_start))),
                   VTiles>
            pv;
        CUTLASS_PRAGMA_UNROLL
        for (int VV = 0; VV < VTiles; VV++) {
          iter_v.data().coord_ = {int(get<1>(blk_qv) * VTiles * BLK_V +
                                      VV * BLK_V +
                                      (subgroup_id % ATOM_V) * SG_V),
                                  0, l_coord};
          pv[VV] = prepare_payloads(copy_v_scale, iter_v(_, _, _, k_start));
        }
        return cute::make_tuple(pk, pv, fk);
      } else {
        return cute::tuple<>{};
      }
    }();

    // Each invocation owns one complete K partition. Split-scheduler
    // partitions can start at a nonzero block, so initialization must not
    // depend on blk_k0.
    clear(tArA);
    fill(tA_max, cutlass::platform::numeric_limits<ElementA>::lowest());
    clear(tA_sum);
    constexpr int kAtomsPerD = decltype(get<2>(TileShapeQK{}))::value
                             / decltype(get<2>(typename TiledMMAQK::AtomShape_MNK{}))::value;
    /* Main loop body */
    auto mainloop_body = [&](auto cached_k, auto mask_k, int K,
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
      /* GEMM 1: S = K * Q */
      // Clear the QK accumulator before this K-block's D-tile accumulation.
      // The BDPAS always accumulates into C, so without this the logits would
      // include the PREVIOUS K-block's softmax exp2 outputs (the softmax
      // rewrites tSrS in place) — cross-K-block corruption.  The S64 gate
      // (single K-block) cannot expose this; S256+ does (dev=inf, 2026-08-23).
      clear(tSrS);
      CUTLASS_PRAGMA_UNROLL
      for (int D = 0; D < DTiles; D++) {
        if constexpr (is_cache) {
          copy(copy_k_cur, tKgK_cur(_,_,_,k_idx,D), tKrK);
        } else {
          copy(copy_k, prepared_k[D], tKrK);
          prepared_k[D] += k_seq_delta(kv_step(0));
        }

        reorder(tKrK, tSrK);

        if constexpr (BlockScale) {
          if constexpr (sizeof_bits_v<ElementQ> <= 8) {
            static_assert(SG_QK_D >= 32, "Intel Xe blockscaled MMA requires SG_QK_D to be at least 32.");
            static_assert(SG_PV_D >= 32, "Intel Xe blockscaled MMA requires SG_PV_D to be at least 32.");
          }

          static_assert(SG_Q == SG_P && SG_K == SG_PV_D && BLK_P == BLK_Q);

          auto& fragment_scaleQ = q_scale_fragments[D];
          auto fragment_scaleK = [&]() {
            if constexpr (!CachedKV) {
              return get<2>(scale_payloads)[D];
            } else {
              return get<2>(get<1>(scale_context_qk));
            }
          }();
          auto [gemm_qm_offsets, gemm_kn_offsets, gemm_qk_offsets, gemm_kk_offsets] = get<4>(scale_context_qk);

          using scaleQSize = decltype(size(fragment_scaleQ));
          using scaleKSize = decltype(size(fragment_scaleK));

          Tensor scaleQ_view = make_tensor(recast<intel::vector_t<ElementScaleQ, scaleQSize::value>>(fragment_scaleQ).data(),
                                           make_layout(Shape<_1, decltype(size<1>(tSrQ.shape())), _1>{}, Stride<_1, _0, _0>{}));
          Tensor scaleK_view = make_tensor(recast<intel::vector_t<ElementScaleK, scaleKSize::value>>(fragment_scaleK).data(),
                                           make_layout(Shape<_1, decltype(size<1>(tSrK.shape())), _1>{}, Stride<_1, _0, _0>{}));

          auto zipped_q = make_zip_tensor(tSrQ_arr[D], scaleQ_view, gemm_qm_offsets, gemm_qk_offsets);
          auto zipped_k = make_zip_tensor(tSrK, scaleK_view, gemm_kn_offsets, gemm_kk_offsets);

          if constexpr (CachedKV) {
            const int k_coord = K * BLK_K + (subgroup_id % ATOM_K) * SG_K;
            auto& tiled_copy_scaleK = get<0>(get<1>(scale_context_qk));
            auto copy_iter_scaleK = get<1>(get<1>(scale_context_qk));
            copy_iter_scaleK.data().coord_ = {k_coord, 0, l_coord};
            copy(tiled_copy_scaleK, copy_iter_scaleK(_, _, _, D), fragment_scaleK);
          }

          if (D == 0) {
            cute::gemm(mma_qk.without_acc(), zipped_q, zipped_k, tSrS);
          } else {
            cute::gemm(mma_qk, zipped_q, zipped_k, tSrS);
          }
        } else {
          if constexpr (F8kvF16mma) {
            dequantize(tSrK, scale_k);
          }
          auto const& tSrQ_d = tSrQ_arr[D];
          if (D == 0) {
            cute::gemm(mma_qk.without_acc(), tSrQ_d(_, _, 0), tSrK(_, _, 0), tSrS);
            CUTLASS_PRAGMA_UNROLL
            for (int k = 1; k < kAtomsPerD; k++) {
              cute::gemm(mma_qk, tSrQ_d(_, _, k), tSrK(_, _, k), tSrS);
            }
          } else {
            cute::gemm(mma_qk, tSrQ_d, tSrK, tSrS);
          }
        }
      }

      // The current QK has consumed its scales. Overlap the next scale load
      // with softmax and PV. The final speculative load is surface-bounded.
      if constexpr (BlockScale && !CachedKV) {
        auto& scale_copy = get<0>(get<1>(scale_context_qk));
        CUTLASS_PRAGMA_UNROLL
        for (int D = 0; D < DTiles; ++D) {
          auto& payload = get<0>(scale_payloads)[D];
          copy(scale_copy, payload, get<2>(scale_payloads)[D]);
          payload += make_coord(kv_step(1), _0{});
        }
      }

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
      // The production V-scale load is issued before softmax.
      if constexpr (BlockScale && CachedKV) {
        auto& tiled_prefetch_scaleV = get<0>(get<2>(scale_context_pv));
        auto  prefetch_iter_scaleV = get<1>(get<2>(scale_context_pv));
        CUTLASS_PRAGMA_UNROLL
        for (int VV = 0; VV < VTiles; VV++) {
          const int v_coord = get<1>(blk_qv) * VTiles * BLK_V + VV * BLK_V + (subgroup_id % ATOM_V) * SG_V;
          prefetch_iter_scaleV.data().coord_ = {v_coord, 0, l_coord};
          prefetch(tiled_prefetch_scaleV, prefetch_iter_scaleV(_, _, _, K - kblocks_cache));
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
          Tensor cPgP = make_identity_tensor(make_shape(seq_len, seq_len));
          Tensor gP = local_tile(cPgP, take<0,2>(TileShapeQK{}), make_coord(get<0>(blk_qv), new_k_tile));
          auto cS_thread = thr_mma_qk.partition_C(gP);
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < tSrS.size(); ++i) {
            int row_idx = get<0>(cS_thread(i));
            // get<1>(cS_thread(i)) is the new-KV-local column; add seq_len_kv_cache
            // to get the logical full-sequence column coordinate.
            int col_idx = get<1>(cS_thread(i)) + seq_len_kv_cache;
            if (col_idx - seq_len_kv_cache - full_tile_offset > row_idx - discard_seq_coord) {
              tSrS(i) = ElementS(-INFINITY);
            }
          }
        }
      }
      /* k masking for remainder tiles (cache and new) */
      if constexpr (!AssumeAlignedK && decltype(mask_k)::value) {
        int seq_len_new = seq_len - seq_len_kv_cache;
        bool check_remainder_k = (seq_len_new % get<1>(TileShapeQK{}) != 0);
        bool check_remainder_k_cache = CachedKV && (seq_len_kv_cache % get<1>(TileShapeQK{}) != 0);
        bool has_remainder = is_cache
            ? (check_remainder_k_cache && K == kblocks_cache - 1)
            : (check_remainder_k && (SparseKV ? ring.t[0] : K) == total_blk - 1);
        if (has_remainder) {
          int seq_bound = is_cache ? seq_len_kv_cache : seq_len_new;
          // Predicate each accumulator column. A row-fragment broadcast
          // does not cover the QK accumulator's column layout and can leave
          // padded logits in the softmax denominator (e.g. valid Skv=33).
          // ring.t[0] is the absolute K tile of the current logical tile, so
          // tile * BLK_K stays the sequence offset even when the sparse walk
          // skips physical tiles.
          int const logical_k_tile =
              is_cache ? K : ((SparseKV ? ring.t[0] : K) - kblocks_cache);
          auto cS_thread = thr_mma_qk.partition_C(cP);
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < tSrS.size(); ++i) {
            if (logical_k_tile * BLK_K + get<1>(cS_thread(i)) >= seq_bound) {
              tSrS(i) = ElementS(-INFINITY);
            }
          }
        }
      }
      // Fold Q*K  scale into params.scale
      ElementS qk_scale = params.scale;
      if constexpr (PerTensorScale) {
        qk_scale = params.scale * ElementS(scale_q) * ElementS(scale_k);
      }
      // V tile VV=0 is staged here so its global traffic overlaps the
      // softmax below. VTiles>1 (D=256 full-head configs) rotates the
      // remaining tiles inside the PV loop below -- vendored tail-preload
      // pattern: each iteration's gemm retires tVrV/tArV, then the next
      // tile's data+scale copies are issued before the loop head's reorder
      // consumes them. VTiles==1 -- every shipped D=128 config -- keeps the
      // original single-tile shape exactly.
      if constexpr (is_cache) {
        copy(copy_v_cur, tVgV_cur(_,_,_,0,k_idx), tVrV);
      } else {
        copy(copy_v, prepared_v[0], tVrV);
        prepared_v[0] += v_seq_delta(kv_step(0));
      }
      if constexpr (BlockScale) {
        auto& scale_copy = get<0>(get<1>(scale_context_pv));
        auto scale_iter = get<1>(get<1>(scale_context_pv));
        auto& scale_fragment = get<2>(get<1>(scale_context_pv));
        scale_iter.data().coord_ = {
            int(get<1>(blk_qv) * VTiles * BLK_V + (subgroup_id % ATOM_V) * SG_V),
            0, l_coord};
        if constexpr (!CachedKV) {
          auto& payload = get<1>(scale_payloads)[0];
          copy(scale_copy, payload, scale_fragment);
          payload += make_coord(_0{}, kv_step(0) / GROUP_K);
        } else {
          copy(scale_copy, scale_iter(_, _, _, K), scale_fragment);
        }
      }
      auto [accum_rescale, panel_scale, tS_partial_sum, subgroup_needs_rescale] =
          softmax(tSrS, tA_max, tA_sum, qk_scale);
      auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
      constexpr int kSumSize = decltype(tA_sum.size())::value;
      // The row-sum slots are partitioned ACROSS the VV iterations (each VV
      // accumulates its own slice), so a non-divisible split would silently
      // drop denominator terms. Impossible at VTiles==1, load-bearing at
      // VTiles>1: fail the build, never the numerics.
      static_assert(kSumSize % VTiles == 0,
                    "softmax row-sum slots must partition across VTiles");
      constexpr bool kSumDivVT = (kSumSize % VTiles == 0);
      constexpr int kSumPerVT = kSumDivVT ? (kSumSize / VTiles) : 0;
      using ElementP = typename TiledMMAPV::ValTypeA;
      if constexpr (!BlockScale) {
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < tSrS.size(); ++i) {
          tSrS(i) *= broadcast<0>(panel_scale, tSrS, i);
        }
      }
      auto p_sl0 = cute::detail::subbyte_sg_tv_swizzle<ElementS>(project_strides(tSrS.tv_layout()));
      auto p_dl0 = cute::detail::subbyte_sg_tv_swizzle<ElementP>(project_strides(tArP.tv_layout()));
      using PReorderLayout = decltype(coalesce(composition(right_inverse(p_dl0), p_sl0)));
      constexpr bool kCanUsePackedFP8Reorder =
        std::is_same_v<ElementS, float> &&
        std::is_same_v<ElementP, cutlass::float_e4m3_t> &&
        std::is_same_v<PReorderLayout,
                       Layout<Shape<_16, _16, _2, _2>, Stride<_1, _32, _16, _512>>>;
      if constexpr (kCanUsePackedFP8Reorder) {
        static_assert(decltype(tArP.size())::value == 64,
                      "Packed FP8 reorder expects 64 per-WI P elements");
        CUTLASS_PRAGMA_UNROLL
        for (int g = 0; g < 2; g++) {
          CUTLASS_PRAGMA_UNROLL
          for (int p = 0; p < 16; p += 2) {
            int const src0 = g * 32 + p;
            int const src1 = src0 + 16;
            int const dst = g * 32 + 2 * p;
            PackedFP8PReorder<ElementP>::pack(
                tSrS(src0), tSrS(src1), tSrS(src0 + 1), tSrS(src1 + 1),
                reinterpret_cast<cute::intel::uchar4&>(tArP(dst)));
          }
        }
      } else {
        reorder(tSrS, tArP);
      }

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
        uint32_t const panel_scale_bits =
            sycl::bit_cast<uint32_t>(panel_scale(0));
        ElementScaleP const panel_scale_p =
            ElementScaleP::bitcast(uint8_t(panel_scale_bits >> 23));
        // make_scaled_copy() represents the P scales as a 32-wide row tile
        // interleaved over the 16 lanes. SG_P is 16 for this kernel, hence
        // the second half is padding; retain a neutral scale there.
        // Both PV K=32 halves use the same panel-to-running-max scale.
        // Keeping this factor at or below one avoids the absolute-exponent
        // overflow triggered by high-energy Wan Q/K heads.
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < scalePSize::value; ++i) {
          if (i & 1) {
            fragment_scaleP(i) = ElementScaleP::bitcast(uint8_t(127));
          } else {
            fragment_scaleP(i) = panel_scale_p;
          }
        }
      }
      CUTLASS_PRAGMA_UNROLL
      for (int VV = 0; VV < VTiles; VV++) {
        if (subgroup_needs_rescale) {
          // Numerator and denominator share the same running-max basis.
          // Rescale both here so the common unchanged-max path does neither.
          CUTLASS_PRAGMA_UNROLL
          for (int i = tArA.size() / VTiles - 1; i >= 0; i--) {
            tArA(_,_,_,VV)(i) *= broadcast<0>(accum_rescale, tArA, i);
          }
          if constexpr (kSumDivVT) {
            CUTLASS_PRAGMA_UNROLL
            for (int j = 0; j < kSumPerVT; j++) {
              int const i = VV * kSumPerVT + j;
              tA_sum(i) *= group_broadcast(sg, accum_rescale(0), i);
            }
          }
        }
        reorder(tVrV, tArV);

        if constexpr (kSumDivVT) {
          CUTLASS_PRAGMA_UNROLL
          for (int j = 0; j < kSumPerVT; j++) {
            int const i = VV * kSumPerVT + j;
            tA_sum(i) += tS_partial_sum(i) * group_broadcast(sg, panel_scale(0), i);
          }
        }
        if constexpr (BlockScale) {
          // P's scale is computed after softmax; V's scale comes from memory.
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
          auto zipped_v = make_zip_tensor(tArV, scaleV_view, gemm_v_offsets, gemm_vk_offsets);

          cute::gemm(mma_pv, zipped_p, zipped_v, tArA(_,_,_,VV));
        } else {
          if constexpr (F8kvF16mma) {
            dequantize(tArV, scale_v);
          }
          cute::gemm(mma_pv, tArP, tArV, tArA(_,_,_,VV));
        }

        // Tail preload: stage tile VV+1 for the next iteration's head
        // reorder. Both payloads advance exactly once per K panel, at their
        // own tile's consumption site, so the VV tiles stay in lockstep
        // along the KV sequence without extra bookkeeping.
        if constexpr (VTiles > 1) {
          if (VV + 1 < VTiles) {
            if constexpr (is_cache) {
              copy(copy_v_cur, tVgV_cur(_,_,_,VV + 1,k_idx), tVrV);
            } else {
              copy(copy_v, prepared_v[VV + 1], tVrV);
              prepared_v[VV + 1] += v_seq_delta(kv_step(0));
            }
            if constexpr (BlockScale) {
              auto& copy_v_scale = get<0>(get<1>(scale_context_pv));
              auto& fragment_v_scale = get<2>(get<1>(scale_context_pv));
              if constexpr (!CachedKV) {
                auto& payload = get<1>(scale_payloads)[VV + 1];
                copy(copy_v_scale, payload, fragment_v_scale);
                payload += make_coord(_0{}, kv_step(0) / GROUP_K);
              } else {
                auto iter_v = get<1>(get<1>(scale_context_pv));
                iter_v.data().coord_ = {
                    int(get<1>(blk_qv) * VTiles * BLK_V + (VV + 1) * BLK_V +
                        (subgroup_id % ATOM_V) * SG_V),
                    0, l_coord};
                copy(copy_v_scale, iter_v(_, _, _, K), fragment_v_scale);
              }
            }
          }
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
      // Cache mode retains the legacy scale prefetch.
      if constexpr (BlockScale && CachedKV) {
        auto& tiled_prefetch_scaleK = get<0>(get<3>(scale_context_qk));
        auto  prefetch_iter_scaleK = get<1>(get<3>(scale_context_qk));
        const int k_coord_next = (K_next-kblocks_cache) * BLK_K + (subgroup_id % ATOM_K) * SG_K;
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
      // Ascending ids put the only partial tile, if selected, last.
      int const n = blk_k1;
      bool const tail = !AssumeAlignedK && n > 0 &&
          seq_len % BLK_K != 0 && walk_.tile(n - 1) == total_blk - 1;
      int const full_end = n - int(tail);
      for (int K = 0; K < full_end; K++) {
        mainloop_body(std::bool_constant<false>{}, std::false_type{}, K,
                      copy_k, copy_v, prefetch_v, tKgK, tVgV, pVgV);
        ring.advance();
      }
      if constexpr (!AssumeAlignedK) {
        if (tail) {
          mainloop_body(std::false_type{}, std::true_type{}, full_end,
                        copy_k, copy_v, prefetch_v, tKgK, tVgV, pVgV);
        }
      }
      return;
    }
    if constexpr (CachedKV) {
      for (int K = blk_k0; K < kblocks_cache; K++) {
        mainloop_body(std::bool_constant<true>{}, std::true_type{}, K,
                      copy_k_cache, copy_v_cache,
                      prefetch_v_cache, tKgK_cache,
                      tVgV_cache, pVgV_cache);
      }
    }

    // Full panels use a body with no remainder-mask branch. At most one
    // final panel needs masking, including when this is a split partition.
    int const k_begin = blk_k0 > kblocks_cache ? blk_k0 : kblocks_cache;
    int const k_full_end = blk_k1 - int(!AssumeAlignedK &&
        (seq_len - seq_len_kv_cache) % BLK_K != 0 && blk_k1 == total_blk);
    for (int K = k_begin; K < k_full_end; K++) {
      mainloop_body(std::bool_constant<false>{}, std::false_type{}, K,
                    copy_k, copy_v,
                    prefetch_v, tKgK,
                    tVgV, pVgV);
    }
    if constexpr (!AssumeAlignedK) {
      if (k_full_end >= k_begin && k_full_end < blk_k1) {
        mainloop_body(std::false_type{}, std::true_type{}, k_full_end,
                      copy_k, copy_v, prefetch_v, tKgK, tVgV, pVgV);
      }
    }
  }

  // Single step of blocked softmax.
  CUTLASS_DEVICE
  auto
  softmax(FragS          & tS,        // Softmax src/dst block
          FragARow       & tA_max,    // Softmax row-wise max accumulator
          FragSPartialRow& tA_sum,    // Softmax row-wise partial sum (per-lane)
          ElementS         qk_scale) {//  Q*K scale fold with original scale
    // Keep each E4M3 payload panel-local, but accumulate numerator and
    // denominator in a running converted-max basis. Absolute factors such as
    // 2^(ceil(m_k)-64) overflow for valid high-energy logits. Relative factors
    // are at most one and preserve the same numerator/denominator ratio.
    auto tS_bmax = reduce<1, ReduceMode::Full, /*EnableFast64Rows=*/!CausalMask>(tS, sycl::maximum<void>{});
    FragARow panel_max;
    FragARow accum_rescale;
    FragARow panel_scale;
    uint32_t subgroup_needs_rescale = 0;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tA_max.size(); i++) {
      ElementS const m_k = qk_scale * tS_bmax(i);
      int const c_k = static_cast<int>(sycl::ceil(m_k));
      bool const first_panel =
          tA_max(i) == cutlass::platform::numeric_limits<ElementS>::lowest();
      int const c_prev = first_panel
          ? c_k
          : static_cast<int>(tA_max(i));
      int const c_new = sycl::max(c_prev, c_k);
      subgroup_needs_rescale |=
          FLASH_NAMESPACE::subgroup_any_less(ElementS(c_prev), ElementS(c_new));
      int const panel_exponent = sycl::max(c_k - c_new, -127);
      // Use the same converted exponent for the payload and its UE8M0 scale.
      // Mixing exact m_k with ceil(m_k) would introduce a panel-dependent
      // factor that does not cancel across K panels.
      panel_max(i) = ElementS(c_k);
      accum_rescale(i) =
          power_of_two_from_nonpositive_exponent(c_prev - c_new);
      panel_scale(i) =
          power_of_two_from_bounded_panel_exponent(panel_exponent);
      tA_max(i) = ElementS(c_new);
    }

    /* Scale S and subtract maxima, then exponentiate */
    constexpr ElementS kSchraudolphSlope = ElementS(8388608.0f);
    constexpr ElementS kSchraudolphBias =
        ElementS(1064866805.0f + 8.0f * 8388608.0f);
    ElementS const qk_scale_schraudolph =
        qk_scale * kSchraudolphSlope;
    FragARow panel_max_schraudolph;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < panel_max_schraudolph.size(); ++i) {
      panel_max_schraudolph(i) =
          panel_max(i) * kSchraudolphSlope - kSchraudolphBias;
    }
    // SM-1: consume each scaled score immediately.  This shortens the source
    // temporary's lifetime without changing the expression or the reduction.
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS.size(); ++i) {
      tS(i) = schraudolph_saturating_bits(
          qk_scale_schraudolph * tS(i) -
          broadcast<0>(panel_max_schraudolph, tS, i));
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
        tA_sum(i) =
            tA_sum(i) * group_broadcast(sg, accum_rescale(0), i) +
            tS_partial_sum(i) * group_broadcast(sg, panel_scale(0), i);
      }
    }

    return cute::make_tuple(
        accum_rescale, panel_scale, tS_partial_sum, subgroup_needs_rescale);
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

} // namespace sage_v3_sparse::collective

/////////////////////////////////////////////////////////////////////////////////////////////////
