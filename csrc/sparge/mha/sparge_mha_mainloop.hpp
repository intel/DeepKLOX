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
#include "sparge/mha/sparge_mha_varlen.hpp"
#include "sparge/mha/sparge_mha_port.hpp"

#include "sparge/block_sparse_ktile.hpp"
#include "mla/xe_3/subgroup_utils.hpp"

namespace SPARGE_MHA_NAMESPACE {

template <int Stages> class XeDefault {};   // Default FMHA mainloop, P in registers.

};

namespace SPARGE_MHA_NAMESPACE::collective {

using namespace cute;

/////////////////////////////////////////////////////////////////////////////////////////////////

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
          bool SparseKV_ = false>     // Walk a block-sparse route list instead of logical K
struct FMHAFwdMainloop {
  static_assert(cutlass::detail::dependent_false<DispatchPolicy_>, "Could not find a mainloop specialization.");
};

/////////////////////////////////////////////////////////////////////////////////////////////////

template <int Stages,
          bool CausalMask_, bool BlockScale_, bool F8kvF16mma_, bool PerTensorScale_, bool PagedKV_,
          class TiledMMAQK_, class TiledMMAPV_, int VTiles_,
          class TensorQ_, class TensorK_, class TensorV_,
          class TensorScaleQ_, class TensorScaleK_, class TensorScaleV_,
          class TiledCopyQ_, class TiledCopyK_, class TiledCopyV_, bool SparseKV_>
struct FMHAFwdMainloop<XeDefault<Stages>, CausalMask_, BlockScale_, F8kvF16mma_,
                       PerTensorScale_, PagedKV_, TiledMMAQK_, TiledMMAPV_, VTiles_,
                       TensorQ_, TensorK_, TensorV_,
                       TensorScaleQ_, TensorScaleK_, TensorScaleV_,
                       TiledCopyQ_, TiledCopyK_, TiledCopyV_, SparseKV_> {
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
  // The shared epilogue reads this trait to decide whether O is computed in the
  // V window's column coordinates; the block-sparse tile starts at column 0 of
  // its head, so it never shifts.
  static constexpr bool AlignedHeadWindow = false;
  static_assert(!SparseKV || (!PagedKV),
                "block-sparse K supports the non-paged path only");
  // Sparse causal runs several tiles through the last-block body, which skips the next-K preload.
  static_assert(!SparseKV || !preload_k, "block-sparse K does not support preload_k");
  static constexpr int kStages = Stages;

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
    // Block-sparse route metadata (SparseKV only).
    deepklox::block_sparse::SparseKVParams sparse{};
  };

  // Kernel-facing parameters
  using Params = Arguments;

  // SLM data
  struct SharedStorage {};

  Params params;

  // Bound route row of this work-group; empty unless SparseKV.
  deepklox::block_sparse::KTileWalk<SparseKV> walk_{};

  //
  // Methods
  //

  FMHAFwdMainloop(Params const& params_, SharedStorage&) : params(params_) {}

  // Binds the (b, h_q, q_block) metadata row and returns this work-group's
  // logical K tile count, so the kernel drives the K loop with the route
  // length instead of the dense one.
  CUTLASS_DEVICE int bind_sparse_row(int b, int h_q, int num_heads_q,
                                     int q_block, int total_tiles) {
    if constexpr (SparseKV) {
      return walk_.bind(params.sparse, b, h_q, num_heads_q, q_block,
                        total_tiles);
    } else {
      return total_tiles;
    }
  }

  static constexpr
  Params to_underlying_arguments(Arguments const &args, void * /* workspace */) {
    constexpr double kLog2e = 1.4426950408889634074;            // log_2(e)
    ElementS val = args.scale * static_cast<ElementS>(kLog2e);
    Params params{val, args.ptr_page_table, args.page_size, args.sequence_page_offsets,
                  args.ptr_kv_tile_info, args.sequence_kv_tile_offsets, args.page_pool_rows,
                  args.sparse};
    return params;
  }

  CUTLASS_HOST_DEVICE static
  bool can_implement(Arguments const& args) {
    if constexpr (SparseKV) {
      return args.sparse.index != nullptr && args.sparse.count != nullptr
          && args.sparse.max_blocks > 0 && args.sparse.tile_shift >= 0;
    }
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

  template <bool DisableKVPrefetch = false, bool DisableVPrefetch = false, typename QVCoord>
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
             bool              compute_sg_active = true) {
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
    auto tArP = thr_mma_pv.partition_sg_fragment_A(cP);

    auto tVrV = thr_copy_v.partition_sg_fragment_D(gV_split(_,_,0,0));
    auto tArV = thr_mma_pv.partition_sg_fragment_B(gV_split(_,_,0,0));

    /* Create TiledCopy objects for prefetches */
    constexpr int RegularKVPrefetchSGs = cute::bit_floor(static_cast<unsigned>(SGPerWG::value));
    constexpr int RegularKVPrefetchThreads = RegularKVPrefetchSGs * intel::sg_size;
    // make_block_2d_prefetch currently requires every SG to execute the same
    // instruction stream. No low-cost way has been found to make different SGs
    // behave differently: both predicates and branches add measurable overhead.
    // Duplicate prefetches are correct and inexpensive in practice, and the
    // duplicate sends improve prefetch timing or cache residency. Therefore,
    // Kernels with non-power-of-two SG counts let the extra SGs reuse existing
    // slices by default. Current prefill kernels use power-of-two SG counts (8,
    // 16, or 32), so they stay on the regular path. If a future prefill tile
    // uses a non-power-of-two SG count, evaluate its performance before relying
    // on this default.
    constexpr bool kUseDuplicatePrefetch =
        RegularKVPrefetchSGs != static_cast<int>(SGPerWG::value);
    int prefetch_thr_id = thr_id;
    if constexpr (kUseDuplicatePrefetch) {
      prefetch_thr_id %= RegularKVPrefetchThreads;
    }
    auto prefetch_k = make_block_2d_prefetch<RegularKVPrefetchSGs>(tile_shape_k, K_2D);
    auto prefetch_v = make_block_2d_prefetch<RegularKVPrefetchSGs>(tile_shape_v, V_2D);

    /* Partition global tensors for prefetch */
    auto pKgK = prefetch_k.get_slice(prefetch_thr_id).partition_S(gK_prefetch);
    auto pVgV = prefetch_v.get_slice(prefetch_thr_id).partition_S(gV);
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
        using ScalePCopyTraits = cutlass::gemm::collective::ScaleCopyTraits<
            ElementScaleV, cute::ceil_div(SG_PV_D, GROUP_K), SG_P>;
        using ScalePCopy = typename ScalePCopyTraits::Type;
        using ScalePBlockShape = typename decltype(make_block_2d_copy(ScalePCopy{}, scaleV))::BlockShape;
        auto scale_copy_V = cutlass::gemm::collective::make_scaled_copy<ScaleCopyPV, ElementScaleV, SG_V, SG_PV_D, GROUP_K>(
                                                      scaleV, 0, 0, blk_k1);
        auto scale_prefetch_V = cutlass::gemm::collective::make_scaled_prefetch<decltype(get<0>(scale_copy_V)), SG_V, SG_PV_D, GROUP_K>(
                                                      get<0>(scale_copy_V), 0, l_coord, blk_k1);
        auto scale_offsets_pv = cutlass::gemm::collective::make_scaled_offsets<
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

    // Physical KV tile of a logical tile: identity when dense, the page table
    // when paged, and the bound route row when block-sparse. `physical_row_delta`
    // is the row step from this tile to the next logical one, so the existing
    // register-cursor prefetch pipeline works unchanged.
    // Block-sparse does not call this inside the K loop (see the TileRing
    // below); it stays for the one-off setup reads.
    auto tile_info_of = [&](int logical_k) -> PagedKVTileInfo {
      if constexpr (SparseKV) {
        int const phys = walk_.tile(logical_k);
        int const next = walk_.tile(logical_k + 1);
        return PagedKVTileInfo{phys, (next - phys) * kv_stride};
      } else if constexpr (PagedKV) {
        return params.ptr_kv_tile_info[kv_tile_info_offset + logical_k];
      } else {
        return PagedKVTileInfo{logical_k, kv_stride};
      }
    };

    /* Route tiles of logical K .. K+Stages held in registers.
       The body turns a tile's physical id into its K load address, so a
       metadata load there would sit on the critical path -- metadata -> K
       address -> K load -> DPAS -- leaving the software pipeline no room to
       run ahead. A resident window makes every body step a register
       subtraction, and the newest entry is fetched `Stages` iterations before
       it is first read, giving that load the full pipeline depth to land.
       Dense and paged derive their tile arithmetically, so the ring is empty
       there. */
    [[maybe_unused]] std::conditional_t<SparseKV,
        deepklox::block_sparse::TileRing<(Stages + 1 > 3 ? Stages + 1 : 3)>,
        cute::tuple<>> ring;
    if constexpr (SparseKV) {
      // Same (b, h_q, q_block) row for every K, so one bind serves the loop.
      ring.init(walk_);
    }

    PagedKVTileInfo initial_tile_info;
    if constexpr (SparseKV) {
      initial_tile_info = PagedKVTileInfo{ring.t[0], (ring.t[1] - ring.t[0]) * kv_stride};
    } else {
      initial_tile_info = tile_info_of(blk_k0);
    }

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

    if constexpr (!DisableKVPrefetch) {
      if (blk_k0 < prefetch_k1) {
        int const initial_row = initial_tile_info.physical_tile * kv_stride;
        prepared_pk += k_seq_delta(initial_row);
        prepared_pv += v_seq_delta(initial_row);
        CUTLASS_PRAGMA_UNROLL
        for (int stage = 0; stage < Stages; stage++) {
          int const logical_k = blk_k0 + stage;
          if (logical_k >= prefetch_k1) break;
          PagedKVTileInfo tile_info = tile_info_of(logical_k);
          prefetch(prefetch_k, prepared_pk);
          prepared_pk += k_seq_delta(tile_info.physical_row_delta);
        }
        if constexpr (!DisableVPrefetch) {
          CUTLASS_PRAGMA_UNROLL
          for (int stage = 0; stage < Stages; stage++) {
            int const logical_k = blk_k0 + stage;
            if (logical_k >= prefetch_k1) break;
            PagedKVTileInfo tile_info = tile_info_of(logical_k);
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
          barrier_arrive(ScopeWorkgroup);
          int const K_next = K + Stages;
          PagedKVTileInfo prefetch_tile_info = tile_info_of(K_next);
          if constexpr (!DisableVPrefetch) {
            prefetch(prefetch_v, prepared_pv);
            prepared_pv += v_seq_delta(prefetch_tile_info.physical_row_delta);
          }
          prefetch(prefetch_k, prepared_pk);
          prepared_pk += k_seq_delta(prefetch_tile_info.physical_row_delta);
          barrier_wait(ScopeWorkgroup);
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
      if constexpr (!F8kvF16mma && EnableQScalePrefetch) {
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
          int const k_idx = tile_info_of(logical_k).physical_tile;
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
      if constexpr (BlockScale && !F8kvF16mma) {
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

    constexpr bool preload_v = cute::is_any_of_v<ElementQ, cutlass::float_e4m3_t, cutlass::float_e5m2_t>;

    /* Main loop body */
    auto mainloop_body = [&](auto is_last_block, int K,
                 PagedKVTileInfo const& tile_info,
                 PagedKVTileInfo const& next_tile_info,
                 PagedKVTileInfo const& prefetch_tile_info) {
      /* Split barrier to keep threads together */
      constexpr auto barrier_scope = CausalMask ? ScopeSubgroup : ScopeWorkgroup;
      barrier_arrive(barrier_scope);
      constexpr bool IsLastBlock = decltype(is_last_block)::value;

      int const k_idx = tile_info.physical_tile;
      int const K_next = K + Stages;
      if constexpr (!DisableKVPrefetch && !DisableVPrefetch) {
        prefetch(prefetch_v, prepared_pv);
        prepared_pv += v_seq_delta(prefetch_tile_info.physical_row_delta);
      }

      // V-scale is consumed only in GEMM 2, so loading it here hides the latency
      // behind GEMM 1 + softmax without carrying the fragment across the back edge.
      load_scale_v(k_idx);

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
              if constexpr (F8kvF16mma) {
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
        prefetch(prefetch_k, prepared_pk);
        prepared_pk += k_seq_delta(prefetch_tile_info.physical_row_delta);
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
      /* Causal masking. Dense and sparse share the same shape here: only the
         peeled last K tile can straddle the diagonal, and the router drops
         every causal-illegal route block beforehand, so a route list ascending
         to the diagonal also straddles only at its last entry. Masking is
         therefore kept on the compile-time last-block instantiation, which
         keeps the mask's layout math and register pressure out of the hot loop
         body for every other tile. */
      if constexpr (CausalMask && IsLastBlock) {
        /* The mask uses the K column the tile actually loads: the logical
           coordinate when dense/paged, the routed tile when sparse. */
        int const k_mask = tile_info.physical_tile;
        Tensor cPgP = make_identity_tensor(make_shape(seq_len, seq_len));
        Tensor gP = local_tile(cPgP, take<0,2>(TileShapeQK{}), make_coord(get<0>(blk_qv), k_mask));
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
      if constexpr (IsLastBlock) {
        if (check_remainder_k) {
          FragSCol k_rem_mask;
          int k_val = get<0>(tKgK(0,0,0,tile_info.physical_tile,0));
          int k = k_val + get_sub_group().get_local_id()[0];
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < k_rem_mask.size(); i++, k += intel::sg_size) {
            k_rem_mask(i) = (k < seq_len) ? ElementS(sycl::nan(0u)) : ElementS(-INFINITY);
          }
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < tSrS.size(); i++) {
            tSrS(i) = sycl::fmin(tSrS(i), broadcast<1>(k_rem_mask, tSrS, i));
          }
        }
      }
      // Fold Q*K  scale into params.scale
      ElementS qk_scale = params.scale;
      if constexpr (PerTensorScale) {
        qk_scale = params.scale * ElementS(scale_q) * ElementS(scale_k);
      } else if constexpr (F8kvF16mma && !BlockScale) {
        qk_scale = params.scale * ElementS(scale_k);
      }

      if constexpr (preload_v) {
        copy(copy_v, prepared_v[0], tVrV);
        prepared_v[0] += v_seq_delta(tile_info.physical_row_delta);
        reorder(tVrV, tArV);
      }

      /* Compute row-wise maxima for this block */
      auto tS_bmax = reduce<1, ReduceMode::Full, /*EnableFast64Rows=*/!CausalMask>(tSrS, sycl::maximum<void>{});

      FragARow rescale;
      uint32_t subgroup_needs_rescale = 0;
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < tA_max.size(); i++) {
        ElementS new_max = sycl::max(tA_max(i), qk_scale * tS_bmax(i));
        subgroup_needs_rescale |= FLASH_NAMESPACE::subgroup_any_less(tA_max(i), new_max);
        rescale(i) = sycl::native::exp2(tA_max(i) - new_max);
        tA_max(i) = new_max;
      }

      /* Scale S and subtract maxima, then exponentiate */
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < tSrS.size(); i++)
        tSrS(i) = qk_scale * tSrS(i) - broadcast<0>(tA_max, tSrS, i);

      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < tSrS.size(); i++)
        tSrS(i) = sycl::native::exp2(tSrS(i));

      /* Per-lane vertical partial sum (deferred horizontal reduction) */
      auto tS_partial_sum = reduce<1, ReduceMode::Vertical>(tSrS, sycl::plus<void>{});

      auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
      constexpr int kSumSize = decltype(tA_sum.size())::value;
      constexpr bool kSumDivVT = (kSumSize % VTiles == 0);
      constexpr int kSumPerVT = kSumDivVT ? (kSumSize / VTiles) : 0;

      // When tA_sum.size() does not divide VTiles (e.g. decode with q=1),
      // rescale + accumulate sums once here instead of fusing per VTile.
      // rescale is subgroup-interleaved: row i lives in lane i % sg_size, register i / sg_size.
      if constexpr (!kSumDivVT) {
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < kSumSize; i++) {
          tA_sum(i) = tA_sum(i) * group_broadcast(
              sg, rescale(i / intel::sg_size), i % intel::sg_size) + tS_partial_sum(i);
        }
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

      /* GEMM 2: A += P * V, split in v dimension.
        tArA rescaling is fused to per-VTile */
      CUTLASS_PRAGMA_UNROLL
      for (int VV = 0; VV < VTiles; VV++) {
        if constexpr (!preload_v) {
          copy(copy_v, prepared_v[VV], tVrV);
          prepared_v[VV] += v_seq_delta(tile_info.physical_row_delta);
          reorder(tVrV, tArV);
        }

        if (subgroup_needs_rescale) {
          CUTLASS_PRAGMA_UNROLL
          for (int i = tArA.size() / VTiles - 1; i >= 0; i--)
            tArA(_,_,_,VV)(i) *= broadcast<0>(rescale, tArA, i);
        }
        
        if constexpr (kSumDivVT) {
          CUTLASS_PRAGMA_UNROLL
          for (int j = 0; j < kSumPerVT; j++) {
            int const i = VV * kSumPerVT + j;
            tA_sum(i) = tA_sum(i) * group_broadcast(
                sg, rescale(i / intel::sg_size), i % intel::sg_size) + tS_partial_sum(i);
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
      barrier_wait(barrier_scope);
    };

    auto run_mainloop_body = [&](auto is_last_block, int K) {
      PagedKVTileInfo tile_info;
      PagedKVTileInfo next_tile_info;
      PagedKVTileInfo prefetch_tile_info;
      if constexpr (SparseKV) {
        // ring.t[i] == walk_.tile(K + i); steps are register differences.
        tile_info = PagedKVTileInfo{ring.t[0], (ring.t[1] - ring.t[0]) * kv_stride};
        next_tile_info = PagedKVTileInfo{ring.t[1], (ring.t[2] - ring.t[1]) * kv_stride};
        // Ring depth is max(Stages + 1, 3); clamp the prefetch index to it.
        constexpr int kLast = (Stages + 1 > 3 ? Stages + 1 : 3) - 1;
        prefetch_tile_info =
            PagedKVTileInfo{ring.t[kLast], (ring.t[kLast] - ring.t[kLast - 1]) * kv_stride};
        ring.advance();
      } else {
        tile_info = tile_info_of(K);
        next_tile_info = tile_info_of(K + 1);
        prefetch_tile_info = tile_info_of(K + Stages);
      }
      mainloop_body(is_last_block, K, tile_info, next_tile_info, prefetch_tile_info);
    };

    /* Only the global final K tile needs causal/remainder masking. Partitions
       that end earlier execute their complete range through the regular body. */
    int K = blk_k0;
    if constexpr (SparseKV && CausalMask) {
      // All subgroups share one route length, so every tile reaching the WG's first-row diagonal needs the mask.
      int const diag_col = get<0>(blk_qv) * BLK_Q - discard_seq_coord + seq_len_kv_cache + full_tile_offset;
      int const first_masked_tile = cute::max(diag_col + 1, 0) / BLK_K;
      for (; K < blk_k1 && ring.t[0] < first_masked_tile; K++) {
        run_mainloop_body(std::bool_constant<false>{}, K);
      }
      for (; K < blk_k1; K++) {
        run_mainloop_body(std::bool_constant<true>{}, K);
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
        constexpr auto barrier_scope = CausalMask ? ScopeSubgroup : ScopeWorkgroup;
        barrier_arrive(barrier_scope);
        int const K_next = K + Stages;
        PagedKVTileInfo prefetch_tile_info = tile_info_of(K_next);
        if constexpr (!DisableVPrefetch) {
          prefetch(prefetch_v, prepared_pv);
          prepared_pv += v_seq_delta(prefetch_tile_info.physical_row_delta);
        }
        prefetch(prefetch_k, prepared_pk);
        prepared_pk += k_seq_delta(prefetch_tile_info.physical_row_delta);
        barrier_wait(barrier_scope);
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

} // namespace SPARGE_MHA_NAMESPACE::collective

/////////////////////////////////////////////////////////////////////////////////////////////////
