/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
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
#include "cute/algorithm/reorder.hpp"
#include "cute/algorithm/subgroup_algorithms.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cute/util/sycl_vec.hpp"
#include "../../mla/xe_3/subgroup_utils.hpp"
#include "../bsa_fusion.hpp"
#include "common/schraudolph_exp2.hpp"

namespace cutlass::bsa64 {

template <int Stages> class XeDefault {};   // Default BSA mainloop, P in registers.

};

namespace cutlass::bsa64::collective {

using namespace cute;

// Schraudolph exponent-field 2^x; see common/schraudolph_exp2.hpp. The
// in-place form reuses the source register (BSA is register-tight).


template <class DispatchPolicy_,
          bool CausalMask_,
          bool BlockScale_,
          bool F8kvF16mma_,
          bool PerTensorScale_,
          bool PagedKV_,
          class TiledMMAQK_,          // Tiling for Q*K GEMM
          class TiledMMAPV_,          // Tiling for P*V GEMM
          int VTiles_,                // # of tiles in V dimension
          class TensorQ_,             // Global Q/K/V tensors
          class TensorK_,
          class TensorV_,
          class TensorScaleQ_,
          class TensorScaleK_,
          class TensorScaleV_,
          class TiledCopyQ_ = void,   // Optional TiledCopy for loading Q
          class TiledCopyK_ = void,   // Optional TiledCopy for loading K
          class TiledCopyV_ = void,   // Optional TiledCopy for loading V
          bool SparseKV_ = false,
          bool SageScale_ = false,
          bool EarlyRescale_ = false,
          int SparseBlockSize_ = 0>
struct BSAFwdMainloop {
  static_assert(cutlass::detail::dependent_false<DispatchPolicy_>, "Could not find a mainloop specialization.");
};

/////////////////////////////////////////////////////////////////////////////////////////////////

template <int Stages,
          bool CausalMask_, bool BlockScale_, bool F8kvF16mma_, bool PerTensorScale_, bool PagedKV_,
          class TiledMMAQK_, class TiledMMAPV_, int VTiles_,
          class TensorQ_, class TensorK_, class TensorV_,
          class TensorScaleQ_, class TensorScaleK_, class TensorScaleV_,
          class TiledCopyQ_, class TiledCopyK_, class TiledCopyV_,
          bool SparseKV_, bool SageScale_, bool EarlyRescale_,
          int SparseBlockSize_>
struct BSAFwdMainloop<XeDefault<Stages>, CausalMask_, BlockScale_, F8kvF16mma_,
                       PerTensorScale_, PagedKV_, TiledMMAQK_, TiledMMAPV_, VTiles_,
                       TensorQ_, TensorK_, TensorV_,
                       TensorScaleQ_, TensorScaleK_, TensorScaleV_,
                       TiledCopyQ_, TiledCopyK_, TiledCopyV_, SparseKV_,
                       SageScale_, EarlyRescale_, SparseBlockSize_> {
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
  static constexpr bool FP4Input = cute::is_same_v<ElementQ, cutlass::float_e2m1_t>;
  using TensorQ2D = decltype(TensorQ_{}(append<rank_v<TensorQ_>>(make_coord(_,_),0)));
  using TensorK2D = decltype(TensorK_{}(append<rank_v<TensorK_>>(make_coord(_,_),0)));
  using TensorV2D = decltype(TensorV_{}(append<rank_v<TensorV_>>(make_coord(_,_),0)));
  static constexpr int kAtomsPerD = decltype(get<2>(TileShapeQK{}))::value
                                  / decltype(get<2>(typename TiledMMAQK::AtomShape_MNK{}))::value;
  //TODO: remove the remaining F8kvF16mma constraint
  static constexpr bool preload_k = !F8kvF16mma_
                                  && is_void_v<TiledCopyK_>
                                  && sizeof_bits_v<typename TiledMMAQK::ValTypeB> == 8
                                  && DTiles == 1 && (kAtomsPerD == 2 || kAtomsPerD == 4);
  static constexpr bool preload_scale_k = BlockScale_;

  using TiledCopyQ = conditional_t<is_void_v<TiledCopyQ_>, decltype(make_block_2d_copy_A(TiledMMAQK{}, TensorQ2D{})), TiledCopyQ_>;
  using TiledCopyK = conditional_t<is_void_v<TiledCopyK_>, decltype(make_block_2d_copy_B(TiledMMAQK{}, TensorK2D{})), TiledCopyK_>;
  using TiledCopyV = conditional_t<is_void_v<TiledCopyV_>, decltype(make_block_2d_copy_B(TiledMMAPV{}, TensorV2D{})), TiledCopyV_>;
  static constexpr bool BlockScale = BlockScale_;
  static constexpr bool SageScale = SageScale_;
  static constexpr bool EarlyRescale = EarlyRescale_;
  static constexpr bool SageQK = SageScale;
  static constexpr bool SageK = SageScale;
  static constexpr bool SageP = SageScale;
  static constexpr bool F8kvF16mma = F8kvF16mma_;
  static constexpr bool PerTensorScale = PerTensorScale_;
  static constexpr bool NullScaleQ = BlockScale && F8kvF16mma;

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
  static constexpr bool PagedKV = PagedKV_;
  static constexpr bool SparseKV = SparseKV_;
  static_assert(!SparseKV || (!PagedKV && !CausalMask_ && !BlockScale_),
                "Sparse KV supports noncausal, unpaged, per-tensor-scaled BSA only");
  static constexpr int kStages = Stages;

  static constexpr int BLK_Q = get<0>(TileShapeQK{});
  static constexpr int BLK_K = get<1>(TileShapeQK{});
  static constexpr int SparseBlockSize =
      SparseBlockSize_ == 0 ? BLK_Q : SparseBlockSize_;
  static_assert(!SparseKV || BLK_Q == 64 || BLK_Q == 128,
                "Sparse compute tiles require 64 or 128 Q rows");
  static_assert(!SparseKV || SparseBlockSize >= BLK_Q,
                "Sparse route blocks must contain at least one complete Q tile");
  static_assert(!SparseKV || SparseBlockSize % BLK_Q == 0,
                "Sparse route blocks must contain a whole number of Q tiles");
  static_assert(!SparseKV || SparseBlockSize % BLK_K == 0,
                "Sparse KV route blocks must contain a whole number of K tiles");
  static_assert(!SparseKV || BLK_Q % BLK_K == 0,
                "Sparse KV tiles must evenly divide the compute Q tile");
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

  struct PagedKVTileInfo {
    int physical_tile;
    int physical_row_delta;  // Row delta from this tile to the next logical tile.
  };

  // User-facing arguments
  struct Arguments {
    ElementS const scale;
    int const* ptr_page_table = nullptr;
    int page_size = 0;
    int const* sequence_page_offsets = nullptr;
    PagedKVTileInfo const* ptr_kv_tile_info = nullptr;
    int const* sequence_kv_tile_offsets = nullptr;
    // Rows of a page pool shared by all sequences (vLLM-style global page ids); 0 keeps per-sequence surfaces.
    int page_pool_rows = 0;
  };

  // Kernel-facing parameters
  using Params = Arguments;

  struct SharedStorage {};

  Params params;

  //
  // Methods
  //

  BSAFwdMainloop(Params const& params_, SharedStorage&) : params(params_) {}

  static constexpr
  Params to_underlying_arguments(Arguments const &args, void * /* workspace */) {
    constexpr double kLog2e = 1.4426950408889634074;            // log_2(e)
    ElementS val = args.scale * static_cast<ElementS>(kLog2e);
    return Params{val, args.ptr_page_table, args.page_size, args.sequence_page_offsets,
                  args.ptr_kv_tile_info, args.sequence_kv_tile_offsets,
                  args.page_pool_rows};
  }

  CUTLASS_HOST_DEVICE static
  bool can_implement(Arguments const& args) {
    if constexpr (!PagedKV) {
      return true;
    }
    constexpr int kv_tile_size = get<1>(TileShapeQK{});
    return args.ptr_page_table != nullptr
        && args.sequence_page_offsets != nullptr
        && args.ptr_kv_tile_info != nullptr
        && args.sequence_kv_tile_offsets != nullptr
        && args.page_size >= kv_tile_size
        && args.page_size % kv_tile_size == 0;
  }

  template <bool WithoutAcc, int KAtom, class ATensor, class BTensor, class CTensor>
  CUTE_DEVICE static constexpr
  void
  gemm_qk_wide_b(ATensor const& A, BTensor const& B, CTensor& C) {
    using MMAOp = typename TiledMMAQK::MMA_Op;
    using DVector = typename remove_extent<typename MMAOp::DRegisters>::type;
    using AVector = typename remove_extent<typename MMAOp::ARegisters>::type;
    using BVector = typename remove_extent<typename MMAOp::BRegisters>::type;
    using BWideVector = typename MMAOp::BWideVector;
    using CVector = typename remove_extent<typename MMAOp::CRegisters>::type;

    constexpr int MAtoms = decltype(size<1>(typename CTensor::layout_type{}))::value;
    constexpr int NAtoms = decltype(size<2>(typename CTensor::layout_type{}))::value;
    constexpr int Owner = NAtoms * (KAtom / 2);
    constexpr int BByteOffset = (KAtom % 2) * sizeof(BVector);

    static_assert(sizeof(BWideVector) == 2 * sizeof(BVector));

    auto rB = recast<BWideVector>(B);
    for_each(make_seq<NAtoms>{}, [&](auto n) {
      for_each(make_seq<MAtoms>{}, [&](auto m) {
        auto rD = recast<DVector>(C(_,m,n));
        auto rA = recast<AVector>(A(_,m));
        auto rC = recast<CVector>(C(_,m,n));
        if constexpr (WithoutAcc) {
          MMAOp::template fma<BByteOffset>(
              rD[0], rA[0], rB[Owner + decltype(n)::value]);
        } else {
          MMAOp::template fma<BByteOffset>(
              rD[0], rA[0], rB[Owner + decltype(n)::value], rC[0]);
        }
      });
    });
  }

  /* Block-scaled counterpart of gemm_qk_wide_b: BDPAS selects each K atom out of the
     preloaded wide fragment by byte offset, so no reorder sits between load and MMA. */
  template <bool NoAcc, int KAtom, class ATensor, class BTensor, class CTensor,
            class SFAVec, class SFBVec,
            class SFAMOff, class SFBNOff, class SFAKOff, class SFBKOff>
  CUTE_DEVICE static constexpr
  void
  gemm_qk_wide_b_scaled(ATensor const& A, BTensor const& B, CTensor& C,
                        SFAVec const& sfa, SFBVec const& sfb,
                        SFAMOff const& sfa_m_off, SFBNOff const& sfb_n_off,
                        SFAKOff const& sfa_k_off, SFBKOff const& sfb_k_off) {
    using MMAOp = typename TiledMMAQK::MMA_Op;
    using DVector = typename remove_extent<typename MMAOp::DRegisters>::type;
    using AVector = typename remove_extent<typename MMAOp::ARegisters>::type;
    using BVector = typename remove_extent<typename MMAOp::BRegisters>::type;
    using BWideVector = typename MMAOp::BWideVector;
    using CVector = typename remove_extent<typename MMAOp::CRegisters>::type;

    constexpr int MAtoms = decltype(size<1>(typename CTensor::layout_type{}))::value;
    constexpr int NAtoms = decltype(size<2>(typename CTensor::layout_type{}))::value;
    constexpr int Owner = NAtoms * (KAtom / 2);
    constexpr int BByteOffset = (KAtom % 2) * sizeof(BVector);

    static_assert(sizeof(BWideVector) == 2 * sizeof(BVector));

    auto rB = recast<BWideVector>(B);
    for_each(make_seq<NAtoms>{}, [&](auto n) {
      for_each(make_seq<MAtoms>{}, [&](auto m) {
        auto rD = recast<DVector>(C(_,m,n));
        auto rA = recast<AVector>(A(_,m));
        auto rC = recast<CVector>(C(_,m,n));
        if constexpr (NoAcc) {
          MMAOp::template fma<BByteOffset>(
              rD[0], rA[0], rB[Owner + decltype(n)::value], sfa, sfb,
              static_cast<uint16_t>(sfa_m_off(0, decltype(m)::value, 0) + sfa_k_off(0, 0, KAtom)),
              static_cast<uint16_t>(sfb_n_off(0, decltype(n)::value, 0) + sfb_k_off(0, 0, KAtom)));
        } else {
          MMAOp::template fma<BByteOffset>(
              rD[0], rA[0], rB[Owner + decltype(n)::value], rC[0], sfa, sfb,
              static_cast<uint16_t>(sfa_m_off(0, decltype(m)::value, 0) + sfa_k_off(0, 0, KAtom)),
              static_cast<uint16_t>(sfb_n_off(0, decltype(n)::value, 0) + sfb_k_off(0, 0, KAtom)));
        }
      });
    });
  }

  template <bool DisableKVPrefetch = false, bool DisableVPrefetch = false,
            bool EncodedRuns = false, bool HasTileValid = false,
            typename QVCoord, typename SparseIndexPtr = int const*>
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
             int              prefetch_k1, // WG-wide K-block bound for prefetch
             int              thr_id,
             int              seq_len,
             int              seq_len_kv_cache,
             int              l_coord,
             int              full_tile_offset,
             int              discard_seq_coord,
             int              q_pos_base = 0,         // Tile-row offset of this block (GQA fusion / spec-decode)
             int              gqa_fusion_q_per_head = 0,
             float            scale_k = 1.0f,
             float            scale_v = 1.0f,
             float            scale_q = 1.0f,
             TensorScaleQ2D    const& scaleQ = TensorScaleQ2D{},
             TensorScaleK2D    const& scaleK = TensorScaleK2D{},
             TensorScaleV2D    const& scaleV = TensorScaleV2D{},
             bool              compute_sg_active = true,
             SparseIndexPtr    sparse_indices = nullptr,
             int const*        sparse_run = nullptr,
             // Optional per-BLK_K-tile valid key count (cuDNN block_sizes);
             // keys at or past k_idx * BLK_K + valid are masked.
             int const*        kv_tile_valid = nullptr) {
    using namespace sycl::ext::oneapi::this_work_item;
    static_assert(!EncodedRuns || (SparseKV && (SparseBlockSize == 64 || SparseBlockSize == 128) && BLK_K == 64));
    static_assert(!HasTileValid || SparseKV);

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
    Tensor cP = make_identity_tensor(take<0,2>(TileShapeQK{})); // (q,k)

    /* Partition global tensors into workgroup tiles */
    Tensor gQ       = local_tile(cQ, TileShapeQK{}, append(blk_qv,_),             Step<_1,X,_1>{});   // (q,d,D)
    Tensor gK       = local_tile(cK, TileShapeQK{}, make_coord(_,_,_),            Step<X,_1,_1>{});   // (k,d,K,D)
    Tensor gV       = local_tile(cV, tile_shape_v,  make_coord(get<1>(blk_qv),_));                    // (v,k,K)
    Tensor gV_split = local_tile(gV, TileShapePV{}, make_coord(_,_,0),            Step<X,_1,_1>{});   // (v,k,VV,K)

    auto tile_shape_k = make_shape(get<1>(TileShapeQK{}), get<2>(TileShapeQK{}) * C<DTiles>{});
    Tensor gK_prefetch = local_tile(cK, tile_shape_k, make_coord(_,0));                               // (k,d,K)
    /* Create global -> register copies */
    TiledCopyQ copy_q{Q_2D};
    TiledCopyK copy_k{K_2D};
    TiledCopyV copy_v{V_2D};

    /* Create MMAs */
    TiledMMAQK mma_qk{};
    TiledMMAPV mma_pv{};
    // "Without accumulation" variant of the QK MMA: elides the accumulator read
    // on the first D-tile so tSrS is initialized without a separate clear().
    auto mma_qk_without_acc = mma_qk.without_acc();

    /* Slice TiledCopy/TiledMMA operations down to to work-item level */
    auto thr_copy_q = copy_q.get_slice(thr_id);
    auto thr_copy_k = copy_k.get_slice(thr_id);
    auto thr_copy_v = copy_v.get_slice(thr_id);
    auto thr_mma_qk = mma_qk.get_slice(thr_id);
    auto thr_mma_pv = mma_pv.get_slice(thr_id);

    /* Partition coordinate tensors for copy */
    auto tQgQ = thr_copy_q.partition_S(gQ);                // (atom_val,q',d',D)
    auto tKgK = thr_copy_k.partition_S(gK);                // (atom_val,k',d',K,D)
    auto tVgV = thr_copy_v.partition_S(gV_split);          // (atom_val,v',k',VV,K)

    /* Create register fragments for MMA and copies */
    auto tQrQ = thr_copy_q.partition_sg_fragment_D(gQ(_,_,0));
    [[maybe_unused]] auto tSrQ = thr_mma_qk.partition_sg_fragment_A(gQ(_,_,0));
    std::array<decltype(tSrQ), DTiles> tSrQ_arr;

    auto tKrK = thr_copy_k.partition_sg_fragment_D(gK(_,_,0,0));
    auto tSrK = thr_mma_qk.partition_sg_fragment_B(gK(_,_,0,0));
    Tensor cK_mma = make_identity_tensor(select<1,2>(TileShapeQK{}));
    auto tScK = thr_mma_qk.partition_B(cK_mma);

    auto tSrS = thr_mma_qk.partition_sg_fragment_C(cP);
    auto tScS = thr_mma_qk.partition_C(cP);
    auto tArP = thr_mma_pv.partition_sg_fragment_A(cP);

    auto tVrV = thr_copy_v.partition_sg_fragment_D(gV_split(_,_,0,0));
    auto tArV = thr_mma_pv.partition_sg_fragment_B(gV_split(_,_,0,0));
    // Second raw V tile for the EARLY_V1 == 3 / 4 experiments.

    /* Create TiledCopy objects for prefetches */
    constexpr int RegularKVPrefetchSGs = cute::bit_floor(static_cast<unsigned>(SGPerWG::value));
    constexpr int RegularKVPrefetchThreads = RegularKVPrefetchSGs * intel::sg_size;
    // When SGPerWG is already a power of two, every subgroup participates in the
    // block-2d prefetch, so the runtime guard below is statically true and must
    // fold away to avoid emitting divergent branches around the prefetch sends.
    constexpr bool kAllSGsPrefetch = (RegularKVPrefetchSGs == static_cast<int>(SGPerWG::value));
    int const prefetch_thr_id = kAllSGsPrefetch ? thr_id : (thr_id < RegularKVPrefetchThreads ? thr_id : 0);
    auto prefetch_k = make_block_2d_prefetch<RegularKVPrefetchSGs>(tile_shape_k, K_2D);
    auto prefetch_v = make_block_2d_prefetch<RegularKVPrefetchSGs>(tile_shape_v, V_2D);

    /* Partition global tensors for prefetch */
    auto pKgK = prefetch_k.get_slice(prefetch_thr_id).partition_S(gK_prefetch);
    auto pVgV = prefetch_v.get_slice(prefetch_thr_id).partition_S(gV);
    const auto subgroup_id = thr_id / intel::sg_size;
    // Statically true when every subgroup prefetches (power-of-two SGPerWG); the
    // `||` short-circuits on the constant so the comparison is dropped entirely.
    bool const prefetch_sg_active = kAllSGsPrefetch || (subgroup_id < RegularKVPrefetchSGs);

    using ScaleCopyQK = void;
    using ScaleCopyPV = void;
    auto scale_context_qk = [&]() {
      if constexpr (BlockScale) {
        auto scale_copy_Q = gemm::collective::make_scaled_copy<ScaleCopyQK, ElementScaleQ, SG_Q, SG_QK_D, GROUP_K>(
                                                      scaleQ, 0, 0, size<4>(tKgK));
        auto scale_copy_K = gemm::collective::make_scaled_copy<ScaleCopyQK, ElementScaleK, SG_K, SG_QK_D, GROUP_K>(
                                                      scaleK, 0, 0, size<4>(tKgK));
        auto scale_prefetch_Q = gemm::collective::make_scaled_prefetch<decltype(get<0>(scale_copy_Q)), SG_Q, SG_QK_D, GROUP_K>(
                                                      get<0>(scale_copy_Q), 0, l_coord, size<4>(tKgK));
        auto scale_prefetch_K = gemm::collective::make_scaled_prefetch<decltype(get<0>(scale_copy_K)), SG_K, SG_QK_D, GROUP_K>(
                                                      get<0>(scale_copy_K), 0, l_coord, size<4>(tKgK));
        auto scale_offsets_qk = gemm::collective::make_scaled_offsets<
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
        using ScalePCopyTraits = gemm::collective::ScaleCopyTraits<
            ElementScaleV, cute::ceil_div(SG_PV_D, GROUP_K), SG_P>;
        using ScalePCopy = typename ScalePCopyTraits::Type;
        using ScalePBlockShape = typename decltype(make_block_2d_copy(ScalePCopy{}, scaleV))::BlockShape;
        auto scale_copy_V = gemm::collective::make_scaled_copy<ScaleCopyPV, ElementScaleV, SG_V, SG_PV_D, GROUP_K>(
                                                      scaleV, 0, 0, blk_k1);
        auto scale_prefetch_V = gemm::collective::make_scaled_prefetch<decltype(get<0>(scale_copy_V)), SG_V, SG_PV_D, GROUP_K>(
                                                      get<0>(scale_copy_V), 0, l_coord, blk_k1);
        auto scale_offsets_pv = gemm::collective::make_scaled_offsets<
                                                      decltype(size<1>(tArP.shape()))::value,
                                                      decltype(size<1>(tArV.shape()))::value,
                                                      decltype(size<2>(tArV.shape()))::value,
                                                      MMA_PV_D, GROUP_K,
                                                      ScalePBlockShape,
                                                      typename cute::remove_cvref_t<decltype(get<0>(scale_copy_V))>::BlockShape>();
        return cute::make_tuple(scale_copy_V, scale_prefetch_V, scale_offsets_pv);
      } else {
        return cute::tuple<>{};
      }
    }();

    // ------
    // Kernel
    // ------
    if constexpr (SageQK) {
      namespace syclex = sycl::ext::oneapi::experimental;
      constexpr auto properties =
          syclex::properties{syclex::prefetch_hint_L1};
      if (thr_id < BLK_Q / 4) {
        int const q = get<0>(blk_qv) * BLK_Q + thr_id * 4;
        if (q < int(size<0>(Q_2D))) {
          syclex::prefetch(
              &scaleQ(q, 0), cute::min(4, int(size<0>(Q_2D)) - q),
              properties);
        }
      }
    }
    FragARow sage_q_scales;
    if constexpr (SageQK) {
      decltype(tSrS) sage_q_score_scales;
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < tSrS.size(); ++i) {
        int const q =
            cute::min(get<0>(blk_qv) * BLK_Q + int(get<0>(tScS(i))),
                      int(size<0>(Q_2D)) - 1);
        sage_q_score_scales(i) = params.scale * ElementS(scaleQ(q, 0));
      }
      sage_q_scales = reduce<1, ReduceMode::Full>(
          sage_q_score_scales, sycl::maximum<void>{});
    }

    /* Initialization steps for first block: Q/K prefetch, O init */
    /* TODO: limit D prefetch for large head size, and reorder K prefetches */
    constexpr int kv_stride = get<1>(TileShapeQK{});
    auto k_seq_delta = [](auto rows) { return make_coord(rows, _0{}); };
    auto v_seq_delta = [](auto rows) { return make_coord(_0{}, rows); };

    /* Preload + reorder Q once; reused across all K iterations. */
    CUTLASS_PRAGMA_UNROLL
    for (int d = 0; d < DTiles; d++) {
      copy(copy_q, tQgQ(_,_,_,d), tQrQ);
      reorder(tQrQ, tSrQ_arr[d]);
    }

    int kv_tile_info_offset = 0;
    if constexpr (PagedKV) {
      kv_tile_info_offset = params.sequence_kv_tile_offsets[l_coord];
    }

    int run_first = 0, run_split = 0, run_second = 0, run_stride = 1;
    if constexpr (EncodedRuns) {
      constexpr int tiles_per_sparse_block = SparseBlockSize / BLK_K;
      run_first = sparse_run[0] * tiles_per_sparse_block;
      int const split_or_stride = sparse_run[1];
      run_split = split_or_stride < 0
          ? blk_k1 : split_or_stride * tiles_per_sparse_block;
      run_second = sparse_run[2] * tiles_per_sparse_block;
      if constexpr (SparseBlockSize == BLK_K)
        run_stride = split_or_stride < 0 ? -split_or_stride : 1;
    }
    auto tile_at = [&](int logical_k) {
      if constexpr (SparseKV) {
        constexpr int tiles_per_sparse_block = SparseBlockSize / BLK_K;
        int current_slot = cute::min(logical_k, blk_k1 - 1);
        int next_slot = cute::min(logical_k + 1, blk_k1 - 1);
        auto block_at = [&](int slot) {
          int const block_slot = slot / tiles_per_sparse_block;
          if constexpr (EncodedRuns) {
            return block_slot < run_split / tiles_per_sparse_block
                ? run_first / tiles_per_sparse_block + block_slot * run_stride
                : run_second / tiles_per_sparse_block
                    + (block_slot - run_split / tiles_per_sparse_block) * run_stride;
          } else {
            return sparse_indices[block_slot];
          }
        };
        int current_block = block_at(current_slot);
        int next_block = current_block;
        if (next_slot / tiles_per_sparse_block != current_slot / tiles_per_sparse_block) {
          next_block = block_at(next_slot);
        }
        int current = current_block * tiles_per_sparse_block +
                      current_slot % tiles_per_sparse_block;
        int next = next_block * tiles_per_sparse_block +
                   next_slot % tiles_per_sparse_block;
        return PagedKVTileInfo{current, (next - current) * kv_stride};
      } else if constexpr (PagedKV) {
        return params.ptr_kv_tile_info[kv_tile_info_offset + logical_k];
      } else {
        return PagedKVTileInfo{logical_k, kv_stride};
      }
    };
    PagedKVTileInfo initial_tile_info = tile_at(blk_k0);

    using PreparedK_t = decltype(prepare_payloads(copy_k, tKgK(_,_,_,0,0)));
    using PreparedV_t = decltype(prepare_payloads(copy_v, tVgV(_,_,_,0,0)));
    std::array<PreparedK_t, DTiles> prepared_k;
    std::array<PreparedV_t, VTiles> prepared_v;
    auto prepared_pk = prepare_payloads(prefetch_k, pKgK(_,_,_,0));
    auto prepared_pv = prepare_payloads(prefetch_v, pVgV(_,_,_,0));
    int const initial_k = initial_tile_info.physical_tile;
    CUTLASS_PRAGMA_UNROLL
    for (int D = 0; D < DTiles; D++) {
      prepared_k[D] = prepare_payloads(copy_k, tKgK(_,_,_,initial_k,D));
    }
    CUTLASS_PRAGMA_UNROLL
    for (int VV = 0; VV < VTiles; VV++) {
      prepared_v[VV] = prepare_payloads(copy_v, tVgV(_,_,_,VV,initial_k));
    }

    // Without a V prefetch the V tile comes straight from L3: issue its load
    // before GEMM 1 so the QK product and softmax cover the round trip.
    constexpr bool kEarlyV =
        SageQK && VTiles == 2 && (DisableKVPrefetch || DisableVPrefetch);
    if constexpr (!DisableKVPrefetch) {
      if (prefetch_sg_active && blk_k0 < prefetch_k1) {
        int const initial_row = initial_tile_info.physical_tile * kv_stride;
        prepared_pk += k_seq_delta(initial_row);
        prepared_pv += v_seq_delta(initial_row);
        CUTLASS_PRAGMA_UNROLL
        for (int stage = 0; stage < Stages; stage++) {
          int const logical_k = blk_k0 + stage;
          if (logical_k >= prefetch_k1) break;
          PagedKVTileInfo tile_info = tile_at(logical_k);
          prefetch(prefetch_k, prepared_pk);
          prepared_pk += k_seq_delta(tile_info.physical_row_delta);
        }
        if constexpr (!DisableVPrefetch) {
          CUTLASS_PRAGMA_UNROLL
          for (int stage = 0; stage < Stages; stage++) {
            int const logical_k = blk_k0 + stage;
            if (logical_k >= prefetch_k1) break;
            PagedKVTileInfo tile_info = tile_at(logical_k);
            prefetch(prefetch_v, prepared_pv);
            prepared_pv += v_seq_delta(tile_info.physical_row_delta);
          }
        }
      }
    }

    if (!compute_sg_active) {
      // No Q rows are valid for this subgroup, so its compute range is empty
      if constexpr (!DisableKVPrefetch) {
        for (int K = blk_k0; K < prefetch_k1; K++) {
#if defined(__SYCL_DEVICE_ONLY__)
          if constexpr (!SageQK) barrier_arrive(ScopeWorkgroup);
#endif
          int const K_next = K + Stages;
          if (prefetch_sg_active) {
            PagedKVTileInfo prefetch_tile_info = tile_at(K_next);
            if constexpr (!DisableVPrefetch) {
              prefetch(prefetch_v, prepared_pv);
              prepared_pv += v_seq_delta(prefetch_tile_info.physical_row_delta);
            }
            prefetch(prefetch_k, prepared_pk);
            prepared_pk += k_seq_delta(prefetch_tile_info.physical_row_delta);
          }
#if defined(__SYCL_DEVICE_ONLY__)
          if constexpr (!SageQK) barrier_wait(ScopeWorkgroup);
#endif
        }
      }
      return;
    }

    if constexpr (BlockScale) {
      auto& tiled_prefetch_scaleK = get<0>(get<3>(scale_context_qk));
      auto  prefetch_iter_scaleK = get<1>(get<3>(scale_context_qk));

      // Correct Q-scale mapping with prefetch can trigger DEVICE_LOST. As a
      // workaround, disable it for Q tiles up to 32 rows, which covers the
      // observed failures. TODO: Re-enable it after root-causing the issue.
      constexpr bool EnableQScalePrefetch = BLK_Q > 32;
      if constexpr (!NullScaleQ && EnableQScalePrefetch) {
        const int q_atom = get<1>(thr_mma_qk.thr_vmnk_);
        const int q_coord = q_pos_base + get<0>(blk_qv) * BLK_Q + q_atom * SG_Q;
        auto& tiled_prefetch_scaleQ = get<0>(get<2>(scale_context_qk));
        auto  prefetch_iter_scaleQ = get<1>(get<2>(scale_context_qk));
        prefetch_iter_scaleQ.data().coord_ = {q_coord, 0, l_coord};
        for (int D = 0; D < DTiles; D++) {
          prefetch(tiled_prefetch_scaleQ, prefetch_iter_scaleQ(_, _, _, D));
        }
      }

      if constexpr (!DisableKVPrefetch) {
        for (int stage = 0; stage < Stages; stage++) {
          if (blk_k0 + stage >= prefetch_k1) { break; }
          int const logical_k = blk_k0 + stage;
          int k_idx = tile_at(logical_k).physical_tile;
          const int k_coord = k_idx * BLK_K + get<2>(thr_mma_qk.thr_vmnk_) * SG_K;
          prefetch_iter_scaleK.data().coord_ = {k_coord, 0, l_coord};
          for (int D = 0; D < DTiles; D++) {
            prefetch(tiled_prefetch_scaleK, prefetch_iter_scaleK(_, _, _, D));
          }
        }
      }
    }

    /* Preload scaleQ once; reused across all K iterations (BlockScale only).
     * scaleQ depends on (q_coord, l_coord, D) only -- all KV-loop invariants. */
    auto scaleQ_arr_ctx = [&]() {
      if constexpr (BlockScale && !NullScaleQ) {
        using FragScaleQ_t = cute::remove_cvref_t<decltype(get<2>(get<0>(scale_context_qk)))>;
        std::array<FragScaleQ_t, DTiles> arr{};
        auto& tiled_copy_scaleQ = get<0>(get<0>(scale_context_qk));
        auto  copy_iter_scaleQ = get<1>(get<0>(scale_context_qk));
        const int q_atom = get<1>(thr_mma_qk.thr_vmnk_);
        const int q_coord_sc = q_pos_base + get<0>(blk_qv) * BLK_Q + q_atom * SG_Q;
        copy_iter_scaleQ.data().coord_ = {q_coord_sc, 0, l_coord};
        CUTLASS_PRAGMA_UNROLL
        for (int D = 0; D < DTiles; D++) {
          copy(tiled_copy_scaleQ, copy_iter_scaleQ(_, _, _, D), arr[D]);
        }
        return arr;
      } else {
        return cute::tuple<>{};
      }
    }();

    auto scaleK_arr_ctx = [&]() {
      if constexpr (BlockScale) {
        using FragScaleK_t = cute::remove_cvref_t<decltype(get<2>(get<1>(scale_context_qk)))>;
        return std::array<FragScaleK_t, DTiles>{};
      } else {
        return cute::tuple<>{};
      }
    }();

    auto scaleV_arr_ctx = [&]() {
      if constexpr (BlockScale && !FP4Input) {
        using FragScaleV_t = cute::remove_cvref_t<decltype(get<2>(get<0>(scale_context_pv)))>;
        return std::array<FragScaleV_t, VTiles>{};
      } else {
        return cute::tuple<>{};
      }
    }();

    auto load_scale_k = [&](int physical_k) {
      if constexpr (BlockScale) {
        auto& scale_copy_K_ctx = get<1>(scale_context_qk);
        auto& tiled_copy_scaleK = get<0>(scale_copy_K_ctx);
        auto copy_iter_scaleK = get<1>(scale_copy_K_ctx);
        int const k_coord = physical_k * BLK_K + get<2>(thr_mma_qk.thr_vmnk_) * SG_K;
        copy_iter_scaleK.data().coord_ = {k_coord, 0, l_coord};
        CUTLASS_PRAGMA_UNROLL
        for (int D = 0; D < DTiles; D++) {
          copy(tiled_copy_scaleK, copy_iter_scaleK(_, _, _, D), scaleK_arr_ctx[D]);
        }
      }
    };

    auto load_scale_v = [&](int physical_k) {
      if constexpr (BlockScale && !FP4Input) {
        auto& scale_copy_V_ctx = get<0>(scale_context_pv);
        auto& tiled_copy_scaleV = get<0>(scale_copy_V_ctx);
        auto copy_iter_scaleV = get<1>(scale_copy_V_ctx);
        int const kv_coord = physical_k * BLK_PV_D
                           + ((subgroup_id / ATOM_P) % ATOM_PV_D) * SG_PV_D;
        int const kv_group = kv_coord / GROUP_K;
        CUTLASS_PRAGMA_UNROLL
        for (int VV = 0; VV < VTiles; VV++) {
          int const v_coord = get<1>(blk_qv) * VTiles * BLK_V
                            + VV * BLK_V + (subgroup_id % ATOM_V) * SG_V;
          copy_iter_scaleV.data().coord_ = {v_coord, kv_group, l_coord};
          copy(tiled_copy_scaleV, copy_iter_scaleV(_, _, _, 0), scaleV_arr_ctx[VV]);
        }
      }
    };

    if constexpr (preload_scale_k) {
      if (blk_k0 < blk_k1) {
        load_scale_k(initial_tile_info.physical_tile);
      }
    }
    clear(tArA);
    fill(tA_max, cutlass::platform::numeric_limits<ElementA>::lowest());
    clear(tA_sum);

    if constexpr (preload_k) {
      if (blk_k0 < blk_k1) {
        copy(copy_k, prepared_k[0], tKrK);
        prepared_k[0] += k_seq_delta(initial_tile_info.physical_row_delta);
      }
    }

    /* Remainder-tile detection is loop-invariant; hoist out of the per-K body. */
    bool const check_remainder_k = (seq_len % get<1>(TileShapeQK{}) != 0);

    constexpr bool preload_v =
        !SageScale && cute::is_any_of_v<ElementQ, cutlass::float_e4m3_t,
                          cutlass::float_e5m2_t>;

    FragSCol sage_k_scales;
    auto load_sage_k_scales = [&](int physical_k) {
      if constexpr (SageQK) {
        int const first_k =
            physical_k * BLK_K + get<2>(thr_mma_qk.thr_vmnk_) * SG_K;
        if constexpr (decltype(sage_k_scales.size())::value == 4) {
          if (!check_remainder_k) {
            sycl::vec<float, 4> packed;
            packed.load(0, &scaleK(first_k / 16, 0));
            CUTLASS_PRAGMA_UNROLL
            for (int group = 0; group < 4; ++group)
              sage_k_scales(group) = packed[group];
          } else {
            CUTLASS_PRAGMA_UNROLL
            for (int group = 0; group < 4; ++group)
              sage_k_scales(group) = ElementS(scaleK(
                  cute::min(first_k / 16 + group, (seq_len - 1) / 16), 0));
          }
        } else {
          CUTLASS_PRAGMA_UNROLL
          for (int group = 0; group < sage_k_scales.size(); ++group)
            sage_k_scales(group) = ElementS(scaleK(
                cute::min(first_k / 16 + group, (seq_len - 1) / 16), 0));
        }
      }
    };
    if constexpr (SageQK) {
      if (blk_k0 < blk_k1) load_sage_k_scales(initial_tile_info.physical_tile);
    }

    /* Main loop body */
    auto mainloop_body = [&](auto is_last_block, int K,
                 PagedKVTileInfo const& tile_info,
                 PagedKVTileInfo const& next_tile_info,
                 PagedKVTileInfo const& prefetch_tile_info) {
#if defined(__SYCL_DEVICE_ONLY__)
      /* Split barrier to keep threads together */
      constexpr auto barrier_scope = CausalMask ? ScopeSubgroup : ScopeWorkgroup;
      if constexpr (!SageQK) barrier_arrive(barrier_scope);
#endif
      constexpr bool IsLastBlock = decltype(is_last_block)::value;

      int const k_idx = tile_info.physical_tile;
      int const K_next = K + Stages;
      if constexpr (!DisableKVPrefetch && !DisableVPrefetch) {
        if (prefetch_sg_active) {
          prefetch(prefetch_v, prepared_pv);
          prepared_pv += v_seq_delta(prefetch_tile_info.physical_row_delta);
        }
      }

      // V-scale is consumed only in GEMM 2, so loading it here hides the latency
      // behind GEMM 1 + softmax without carrying the fragment across the back edge.
      load_scale_v(k_idx);
      // Issue the block_sizes load before GEMM 1 so its latency is hidden.
      // The null check keeps the load in its own block; an unguarded load
      // measured ~1.7x slower on CRI.
      int tile_valid_k = BLK_K;
      if constexpr (HasTileValid) {
        if (kv_tile_valid != nullptr) {
          tile_valid_k = kv_tile_valid[k_idx];
        }
      }

      if constexpr (preload_v) {
        copy(copy_v, prepared_v[0], tVrV);
        prepared_v[0] += v_seq_delta(tile_info.physical_row_delta);
        reorder(tVrV, tArV);
      }
      if constexpr (kEarlyV) {
        copy(copy_v, prepared_v[0], tVrV);
        prepared_v[0] += v_seq_delta(tile_info.physical_row_delta);
      }

      /* GEMM 1: S = K * Q */
      CUTLASS_PRAGMA_UNROLL
      for (int D = 0; D < DTiles; D++) {
        if constexpr (!preload_k) {
          copy(copy_k, prepared_k[D], tKrK);
          prepared_k[D] += k_seq_delta(tile_info.physical_row_delta);
          reorder(tKrK, tSrK);
        }

        if constexpr (BlockScale) {
          if constexpr (sizeof_bits_v<ElementQ> <= 8) {
            static_assert(SG_QK_D >= 32, "Intel Xe blockscaled MMA requires SG_QK_D to be at least 32.");
            static_assert(SG_PV_D >= 32, "Intel Xe blockscaled MMA requires SG_PV_D to be at least 32.");
          }

          static_assert(SG_Q == SG_P && SG_K == SG_PV_D && BLK_P == BLK_Q);

          auto [gemm_qm_offsets, gemm_kn_offsets, gemm_qk_offsets, gemm_kk_offsets] = get<4>(scale_context_qk);

          if constexpr (preload_k) {
            auto& fragment_scaleQ_d = scaleQ_arr_ctx[D];
            using scaleQSize = decltype(size(fragment_scaleQ_d));
            auto& fragment_scaleK = scaleK_arr_ctx[D];
            using scaleKSize = decltype(size(fragment_scaleK));

            auto sfa_vec = recast<intel::vector_t<ElementScaleQ, scaleQSize::value>>(fragment_scaleQ_d);
            auto sfb_vec = recast<intel::vector_t<ElementScaleK, scaleKSize::value>>(fragment_scaleK);
            // Structured bindings are not lambda-capturable in C++17; index the tuple instead.
            auto const& qk_offsets = get<4>(scale_context_qk);
            auto const& tSrQ_d = tSrQ_arr[0];
            for_each(make_seq<kAtomsPerD>{}, [&](auto k) {
              constexpr int KAtom = decltype(k)::value;
              gemm_qk_wide_b_scaled<KAtom == 0, KAtom>(
                  tSrQ_d(_,_,k), tKrK, tSrS, sfa_vec[0], sfb_vec[0],
                  get<0>(qk_offsets), get<1>(qk_offsets),
                  get<2>(qk_offsets), get<3>(qk_offsets));
            });
          } else {
            auto& fragment_scaleK = scaleK_arr_ctx[D];
            using scaleKSize = decltype(size(fragment_scaleK));
            using ScaleQViewLayout = Layout<Shape<_1, decltype(size<1>(tSrQ.shape())), _1>, Stride<_1, _0, _0>>;
            auto scaleQ_view = [&]() {
              if constexpr (NullScaleQ) {
                return make_tensor<XeBdpasNullScale>(ScaleQViewLayout{});
              } else {
                auto& fragment_scaleQ_d = scaleQ_arr_ctx[D];
                using scaleQSize = decltype(size(fragment_scaleQ_d));
                return make_tensor(recast<intel::vector_t<ElementScaleQ, scaleQSize::value>>(fragment_scaleQ_d).data(),
                                   ScaleQViewLayout{});
              }
            }();
            Tensor scaleK_view = make_tensor(recast<intel::vector_t<ElementScaleK, scaleKSize::value>>(fragment_scaleK).data(),
                                             make_layout(Shape<_1, decltype(size<1>(tSrK.shape())), _1>{}, Stride<_1, _0, _0>{}));

            auto zipped_q = make_zip_tensor(tSrQ_arr[D], scaleQ_view, gemm_qm_offsets, gemm_qk_offsets);
            auto zipped_k = make_zip_tensor(tSrK, scaleK_view, gemm_kn_offsets, gemm_kk_offsets);

            if (D == 0) {
              cute::gemm(mma_qk_without_acc, zipped_q, zipped_k, tSrS);
            } else {
              cute::gemm(mma_qk, zipped_q, zipped_k, tSrS);
            }
          }
        } else {
          if constexpr (preload_k) {
            auto const& tSrQ_d = tSrQ_arr[0];
            for_each(make_seq<kAtomsPerD>{}, [&](auto k) {
              constexpr int KAtom = decltype(k)::value;
              gemm_qk_wide_b<KAtom == 0, KAtom>(tSrQ_d(_,_,k), tKrK, tSrS);
            });
          } else {
            auto const& tSrQ_d = tSrQ_arr[D];
            if (D == 0) {
              cute::gemm(mma_qk_without_acc, tSrQ_d(_, _, 0), tSrK(_, _, 0), tSrS);
              CUTLASS_PRAGMA_UNROLL
              for (int k = 1; k < kAtomsPerD; k++) {
                cute::gemm(mma_qk, tSrQ_d(_, _, k), tSrK(_, _, k), tSrS);
              }
            } else {
              cute::gemm(mma_qk, tSrQ_d, tSrK, tSrS);
            }
          }
        }
      }

      if constexpr (!DisableKVPrefetch) {
        if (prefetch_sg_active) {
          prefetch(prefetch_k, prepared_pk);
          prepared_pk += k_seq_delta(prefetch_tile_info.physical_row_delta);
        }
      }

      // Prefetch V scale
      if constexpr (BlockScale && !DisableKVPrefetch) {
        auto& scale_prefetch_V_ctx = get<1>(scale_context_pv);
        auto& tiled_prefetch_scaleV = get<0>(scale_prefetch_V_ctx);
        auto  prefetch_iter_scaleV = get<1>(scale_prefetch_V_ctx);
        // The current tile's V-scale is already in registers by now; warm the tile
        // that the prefetch pipeline is running ahead on instead.
        const int kv_coord = prefetch_tile_info.physical_tile * BLK_PV_D
                           + ((subgroup_id / ATOM_P) % ATOM_PV_D) * SG_PV_D;
        const int kv_group = kv_coord / GROUP_K;
        CUTLASS_PRAGMA_UNROLL
        for (int VV = 0; VV < VTiles; VV++) {
          const int v_coord = get<1>(blk_qv) * VTiles * BLK_V + VV * BLK_V + (subgroup_id % ATOM_V) * SG_V;
          prefetch_iter_scaleV.data().coord_ = {v_coord, kv_group, l_coord};
          prefetch(tiled_prefetch_scaleV, prefetch_iter_scaleV(_, _, _, 0));
        }
      }
      if constexpr (CausalMask && IsLastBlock) {
        /* Causal masking uses logical K coordinates, independent of page mapping. */
        Tensor cPgP = make_identity_tensor(make_shape(seq_len, seq_len));
        Tensor gP = local_tile(cPgP, take<0,2>(TileShapeQK{}), make_coord(get<0>(blk_qv), K));
        auto cS_thread = thr_mma_qk.partition_C(gP);
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < tSrS.size(); ++i) {
          int row_idx = get<0>(cS_thread(i));
          int col_idx = get<1>(cS_thread(i));
          int seq_coord = (gqa_fusion_q_per_head > 0)
                        ? ((q_pos_base + row_idx) % gqa_fusion_q_per_head)
                        : row_idx;
          bool masked = (col_idx - seq_len_kv_cache - full_tile_offset) > (seq_coord - discard_seq_coord);
          tSrS(i) = sycl::fmin(tSrS(i), masked ? ElementS(-INFINITY) : ElementS(sycl::nan(0u)));
        }
      }
      /* k masking for remainder tiles; only on peeled last tile. */
      if constexpr (IsLastBlock || SparseKV) {
        bool mask_k = check_remainder_k &&
            ((SparseKV && (k_idx + 1) * BLK_K > seq_len) || !SparseKV);
        int k_limit = seq_len;
        if constexpr (SparseKV && HasTileValid) {
          if (tile_valid_k < BLK_K) {
            mask_k = true;
            k_limit = k_idx * BLK_K + tile_valid_k;
          }
        }
        if (mask_k) {
          FragSCol k_rem_mask;
          int k_val = get<0>(tKgK(0,0,0,K,0));
          if constexpr (SparseKV) {
            k_val += (k_idx - K) * BLK_K;
          }
          int k = k_val + get_sub_group().get_local_id()[0];
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < k_rem_mask.size(); i++, k += intel::sg_size) {
            k_rem_mask(i) = (k < k_limit) ? ElementS(sycl::nan(0u)) : ElementS(-INFINITY);
          }
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < tSrS.size(); i++) {
            tSrS(i) = sycl::fmin(tSrS(i), broadcast<1>(k_rem_mask, tSrS, i));
          }
        }
      }
      if constexpr (SageQK) {
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < tSrS.size(); ++i) {
          tSrS(i) *= broadcast<1>(sage_k_scales, tSrS, i);
        }
      }
      // Fold Q*K scale into params.scale.
      ElementS qk_scale = params.scale;
      if constexpr (PerTensorScale) {
        qk_scale = params.scale * ElementS(scale_q) * ElementS(scale_k);
      } else if constexpr (F8kvF16mma && !BlockScale) {
        qk_scale = params.scale * ElementS(scale_k);
      }
      if constexpr (SageQK) {
        qk_scale = ElementS(1);
      }

      /* Compute row-wise maxima for this block */
      auto tS_bmax = reduce<1, ReduceMode::Full, !CausalMask>(
          tSrS, sycl::maximum<void>{});

      constexpr bool sage_fast_exp = SageQK && !FP4Input;

      FragARow rescale;
      uint32_t subgroup_needs_rescale = 0;
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < tA_max.size(); i++) {
        ElementS row_qk_scale = qk_scale;
        if constexpr (SageQK) {
          row_qk_scale = sage_q_scales(i);
        }
        ElementS new_max =
            sycl::max(tA_max(i), row_qk_scale * tS_bmax(i));
        subgroup_needs_rescale |=
            FLASH_NAMESPACE::subgroup_any_less(tA_max(i), new_max);
        rescale(i) = sycl::native::exp2(tA_max(i) - new_max);
        tA_max(i) = new_max;
      }

      /* Scale S and subtract maxima, then exponentiate */
      if constexpr (sage_fast_exp) {
        {
          // Same Schraudolph form with the per-row Sage Q scale: fold 2^23
          // into the scale and the max, then mov.sat F->UD yields the bits.
          // Bias 127<<23 (not Sage v2's error-centred 1064866805) keeps
          // 2^0 == 1 exactly: P is rounded to e4m3 for PV while the row sum
          // uses the fp32 P, so a 0.97 row-max P would round to 1.0 and gain
          // the output by 3%. The remaining 0..+6% error is one-sided and
          // largely cancels in the normalisation.
          FragARow scale_s, max_s;
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < tA_max.size(); i++) {
            scale_s(i) = sage_q_scales(i) * ElementS(8388608.0f);
            max_s(i) = tA_max(i) * ElementS(8388608.0f) - ElementS(1065353216.0f);
          }
          // Two in-place passes: the fused form leaves the register-tight
          // kernel a single temp, serialising every mad -> mov.sat pair.
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < tSrS.size(); i++)
            tSrS(i) = sycl::fma(broadcast<0>(scale_s, tSrS, i), tSrS(i),
                                -broadcast<0>(max_s, tSrS, i));
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < tSrS.size(); i++)
            deepklox::exp2_detail::schraudolph_saturating_bits_inplace(tSrS(i));
        }
      }
      if constexpr (!sage_fast_exp) {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < tSrS.size(); i++) {
        if constexpr (SageQK) {
          tSrS(i) = sycl::fma(
              broadcast<0>(sage_q_scales, tSrS, i), tSrS(i),
              -broadcast<0>(tA_max, tSrS, i));
        } else {
          tSrS(i) =
              qk_scale * tSrS(i) -
              broadcast<0>(tA_max, tSrS, i);
        }
      }

      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < tSrS.size(); i++)
        tSrS(i) = sycl::native::exp2(tSrS(i));
      }

      // Fetch the first V operand after softmax, overlapping its latency
      // with the probability reduction/packing and next K operand loads.
      if constexpr (SageQK && VTiles == 2 && !kEarlyV) {
        copy(copy_v, prepared_v[0], tVrV);
        prepared_v[0] += v_seq_delta(tile_info.physical_row_delta);
      }
      auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
      constexpr int kSumSize = decltype(tA_sum.size())::value;

      /* Per-lane vertical partial sum (deferred horizontal reduction) */
      auto tS_partial_sum = reduce<1, ReduceMode::Vertical>(tSrS, sycl::plus<void>{});

      // rescale is subgroup-interleaved: row i lives in lane i % sg_size, register i / sg_size.
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < kSumSize; i++) {
        tA_sum(i) = tA_sum(i) * group_broadcast(
            sg, rescale(i / intel::sg_size), i % intel::sg_size) + tS_partial_sum(i);
      }

      /* Apply softmax and scaling (tA rescaling fused into GEMM2 VTile loop) */
      reorder(tSrS, tArP);

      if constexpr (preload_k) {
        if constexpr (!IsLastBlock) {
          copy(copy_k, prepared_k[0], tKrK);
          prepared_k[0] += k_seq_delta(next_tile_info.physical_row_delta);
        }
      }

      // Keep the next tile's K data and scale in the same cross-iteration pipeline.
      if constexpr (preload_scale_k) {
        if (K + 1 < blk_k1) {
          load_scale_k(next_tile_info.physical_tile);
        }
      }

      if constexpr (SageQK && !IsLastBlock) {
        load_sage_k_scales(next_tile_info.physical_tile);
      }

      /* SageScale has an extra K-scale pass in the critical path.  Rescale the
        full accumulator before issuing GEMM 2 so both VTiles can be scheduled
        as one independent block instead of extending each PV step. */
      if constexpr (SageQK && EarlyRescale) {
        if (subgroup_needs_rescale) {
          CUTLASS_PRAGMA_UNROLL
          for (int VV = 0; VV < VTiles; VV++) {
            CUTLASS_PRAGMA_UNROLL
            for (int i = tArA.size() / VTiles - 1; i >= 0; i--)
              tArA(_,_,_,VV)(i) *= broadcast<0>(rescale, tArA, i);
          }
        }
      }

      /* GEMM 2: A += P * V, split in v dimension.
        Other variants rescale each accumulator VTile immediately before use. */
      CUTLASS_PRAGMA_UNROLL
      for (int VV = 0; VV < VTiles; VV++) {
        if constexpr (!preload_v) {
          if constexpr (SageQK && VTiles == 2) {
            reorder(tVrV, tArV);
            // The reordered current operand and raw next operand are separate
            // fragments. Hide the second V load behind the first PV multiply.
            if (VV + 1 < VTiles) {
              int const next_vv = VV + 1;
              copy(copy_v, prepared_v[next_vv], tVrV);
              prepared_v[next_vv] += v_seq_delta(tile_info.physical_row_delta);
            }
          } else {
            copy(copy_v, prepared_v[VV], tVrV);
            prepared_v[VV] += v_seq_delta(tile_info.physical_row_delta);
            reorder(tVrV, tArV);
          }
        }

        if constexpr (!SageQK || !EarlyRescale) {
          if (subgroup_needs_rescale) {
            CUTLASS_PRAGMA_UNROLL
            for (int i = tArA.size() / VTiles - 1; i >= 0; i--)
              tArA(_,_,_,VV)(i) *= broadcast<0>(rescale, tArA, i);
          }
        }
        
        if constexpr (BlockScale && !FP4Input) {
          auto& fragment_scaleV = scaleV_arr_ctx[VV];
          auto [gemm_p_offsets, gemm_v_offsets, gemm_pk_offsets, gemm_vk_offsets] = get<2>(scale_context_pv);

          using scaleVSize = decltype(size(fragment_scaleV));
          using ScalePViewLayout = Layout<Shape<_1, decltype(size<1>(tArP.shape())), _1>, Stride<_1, _0, _0>>;

          auto scaleP_view = make_tensor<XeBdpasNullScale>(ScalePViewLayout{});
          Tensor scaleV_view = make_tensor(recast<intel::vector_t<ElementScaleV, scaleVSize::value>>(fragment_scaleV).data(),
                                           make_layout(Shape<_1, decltype(size<1>(tArV.shape())), _1>{}, Stride<_1, _0, _0>{}));

          auto zipped_p = make_zip_tensor(tArP, scaleP_view, gemm_p_offsets, gemm_pk_offsets);
          auto zipped_v = make_zip_tensor(tArV, scaleV_view, gemm_v_offsets, gemm_vk_offsets);

          cute::gemm(mma_pv, zipped_p, zipped_v, tArA(_,_,_,VV));
        } else {
          cute::gemm(mma_pv, tArP, tArV, tArA(_,_,_,VV));
        }

        if constexpr (preload_v) {
          if (VV + 1 < VTiles) {
            int next_vv = VV + 1;
            copy(copy_v, prepared_v[next_vv], tVrV);
            prepared_v[next_vv] += v_seq_delta(tile_info.physical_row_delta);
            reorder(tVrV, tArV);
          }
        }
      }

      // Prefetch K scale
      if constexpr (BlockScale && !DisableKVPrefetch) {
        auto& scale_prefetch_K_ctx = get<3>(scale_context_qk);
        auto& tiled_prefetch_scaleK = get<0>(scale_prefetch_K_ctx);
        auto  prefetch_iter_scaleK = get<1>(scale_prefetch_K_ctx);
        int const k_idx_next = prefetch_tile_info.physical_tile;
        const int k_coord_next = k_idx_next * BLK_K + get<2>(thr_mma_qk.thr_vmnk_) * SG_K;
        prefetch_iter_scaleK.data().coord_ = {k_coord_next, 0, l_coord};
        for (int D = 0; D < DTiles; D++) {
          prefetch(tiled_prefetch_scaleK, prefetch_iter_scaleK(_, _, _, D));
        }
      }
#if defined(__SYCL_DEVICE_ONLY__)
      if constexpr (!SageQK) barrier_wait(barrier_scope);
#endif
    };

    auto run_mainloop_body = [&](auto is_last_block, int K) {
      PagedKVTileInfo tile_info = tile_at(K);
      PagedKVTileInfo next_tile_info = tile_at(K + 1);
      int const K_next = K + Stages;
      PagedKVTileInfo prefetch_tile_info = tile_at(K_next);
      mainloop_body(is_last_block, K, tile_info, next_tile_info, prefetch_tile_info);
    };

    /* Only the global final K tile needs causal/remainder masking. Partitions
       that end earlier execute their complete range through the regular body. */
    int K = blk_k0;
    if constexpr (SparseKV && Stages == 1 && EncodedRuns) {
      int const first_run_end = run_split < blk_k1 ? run_split - 2 : run_split - 1;
      for (; K < first_run_end; ++K) {
        int const physical = run_first + K * run_stride;
        PagedKVTileInfo tile_info{physical, run_stride * kv_stride};
        PagedKVTileInfo next_tile_info{physical + run_stride, run_stride * kv_stride};
        mainloop_body(std::bool_constant<false>{}, K, tile_info, next_tile_info, next_tile_info);
      }
      if (run_split < blk_k1) {
        if (K == run_split - 2) {
          int const physical = run_first + K * run_stride;
          int const boundary = physical + run_stride;
          PagedKVTileInfo tile_info{physical, run_stride * kv_stride};
          // The next tile's payload must advance across the run boundary.
          PagedKVTileInfo next_tile_info{boundary, (run_second - boundary) * kv_stride};
          mainloop_body(std::bool_constant<false>{}, K, tile_info, next_tile_info, next_tile_info);
          ++K;
        }
        if (K < run_split) {
          int const physical = run_first + K * run_stride;
          PagedKVTileInfo tile_info{physical, (run_second - physical) * kv_stride};
          PagedKVTileInfo next_tile_info{run_second, run_stride * kv_stride};
          mainloop_body(std::bool_constant<false>{}, K, tile_info, next_tile_info, next_tile_info);
          ++K;
        }
        for (; K < blk_k1 - 1; ++K) {
          int const physical = run_second + (K - run_split) * run_stride;
          PagedKVTileInfo tile_info{physical, run_stride * kv_stride};
          PagedKVTileInfo next_tile_info{physical + run_stride, run_stride * kv_stride};
          mainloop_body(std::bool_constant<false>{}, K, tile_info, next_tile_info, next_tile_info);
        }
        if (K < blk_k1) {
          int const physical = run_second + (K - run_split) * run_stride;
          PagedKVTileInfo tile_info{physical, 0};
          mainloop_body(std::bool_constant<true>{}, K, tile_info, tile_info, tile_info);
          ++K;
        }
      } else if (K < blk_k1) {
        PagedKVTileInfo tile_info{run_first + K * run_stride, 0};
        mainloop_body(std::bool_constant<true>{}, K, tile_info, tile_info, tile_info);
        ++K;
      }
    } else if constexpr (SparseKV && SparseBlockSize == 64 && Stages == 1) {
      PagedKVTileInfo tile_info = initial_tile_info;
      constexpr bool carry_index = SageQK && SparseBlockSize == BLK_K;
      int next_block = tile_info.physical_tile + tile_info.physical_row_delta / kv_stride;
      for (; K < blk_k1 - 1; K++) {
        auto next_tile_info = [&] {
          if constexpr (carry_index) {
            int const following = K + 2 < blk_k1 ? sparse_indices[K + 2] : next_block;
            PagedKVTileInfo next{next_block, (following - next_block) * kv_stride};
            next_block = following;
            return next;
          } else {
            return tile_at(K + 1);
          }
        }();
        if constexpr (!DisableKVPrefetch && Stages > 1) {
          mainloop_body(std::bool_constant<false>{}, K, tile_info, next_tile_info,
                        tile_at(K + Stages));
        } else {
          mainloop_body(std::bool_constant<false>{}, K, tile_info, next_tile_info, next_tile_info);
        }
        tile_info = next_tile_info;
      }
      if (K < blk_k1) {
        PagedKVTileInfo next_tile_info = tile_at(K + 1);
        if (blk_k1 == total_blk) {
          mainloop_body(std::bool_constant<true>{}, K, tile_info, next_tile_info, next_tile_info);
        } else {
          mainloop_body(std::bool_constant<false>{}, K, tile_info, next_tile_info, next_tile_info);
        }
        ++K;
      }
    } else if (blk_k1 == total_blk) {
      for (; K < blk_k1 - 1; K++) {
        run_mainloop_body(std::bool_constant<false>{}, K);
      }
      if (K < blk_k1) {
        run_mainloop_body(std::bool_constant<true>{}, K);
      }
    } else {
      for (; K < blk_k1; K++) {
        run_mainloop_body(std::bool_constant<false>{}, K);
      }
    }

    if constexpr (!DisableKVPrefetch) {
      for (int K = blk_k1; K < prefetch_k1; K++) {
#if defined(__SYCL_DEVICE_ONLY__)
        constexpr auto barrier_scope = CausalMask ? ScopeSubgroup : ScopeWorkgroup;
        if constexpr (!SageQK) barrier_arrive(barrier_scope);
#endif
        int const K_next = K + Stages;
        if (prefetch_sg_active) {
          PagedKVTileInfo prefetch_tile_info = tile_at(K_next);
          if constexpr (!DisableVPrefetch) {
            prefetch(prefetch_v, prepared_pv);
            prepared_pv += v_seq_delta(prefetch_tile_info.physical_row_delta);
          }
          prefetch(prefetch_k, prepared_pk);
          prepared_pk += k_seq_delta(prefetch_tile_info.physical_row_delta);
        }
#if defined(__SYCL_DEVICE_ONLY__)
        if constexpr (!SageQK) barrier_wait(barrier_scope);
#endif
      }
    }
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

} // namespace cutlass::bsa64::collective

/////////////////////////////////////////////////////////////////////////////////////////////////
