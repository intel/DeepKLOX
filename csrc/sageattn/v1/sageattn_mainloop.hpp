/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * SageAttention V1 mainloop: INT8 QK with per-64-token scales, MXFP8 (E4M3 +
 * UE8M0 group-32) PV through the native block-scaled BDPAS atom.
 *
 * Q/K payloads are packed HND INT8. V is packed HND E4M3 with one UE8M0 scale
 * per 32-token group per channel; P is produced by the softmax in E4M3 with a
 * fixed 2^8.7 payload scale and a unit hardware (UE8M0) scale.
 **************************************************************************************************/

#pragma once

#include <array>
#include <cstdint>
#include <type_traits>

#include "cutlass/cutlass.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/xe_mma_blockscaled_scale_traits.hpp"
#include "cute/algorithm/functional.hpp"
#include "cute/algorithm/gemm.hpp"
#include "cute/algorithm/subgroup_algorithms.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cute/util/sycl_vec.hpp"
#include "cute/util/xe_split_barrier.hpp"
#include "mha/xe_3/utils/mha_varlen.hpp"

namespace cutlass::sage {

template <int Stages>
class XeDefault {};  // Default FMHA mainloop, P in registers.

}  // namespace cutlass::sage

namespace cutlass::fmha::collective {

using namespace cute;

// Subgroup-uniform "any lane lhs < rhs?" used to skip the accumulator rescale
// when no row maximum moved.
#if defined(__SYCL_DEVICE_ONLY__)
CUTE_DEVICE uint32_t subgroup_any_less(float const& lhs, float const& rhs) {
  uint32_t result;
  asm(
      "{\n"
      ".decl OUT_UD v_type=G type=UD num_elts=16 alias=<%0,0>\n"
      ".decl LHS_F v_type=G type=F num_elts=16 alias=<%1,0>\n"
      ".decl RHS_F v_type=G type=F num_elts=16 alias=<%2,0>\n"
      ".decl ANY_LESS v_type=P num_elts=16\n"
      "cmp.lt (M1_NM, 16) ANY_LESS LHS_F(0,0)<1;1,0> RHS_F(0,0)<1;1,0>\n"
      "(ANY_LESS.any) sel (M1_NM, 16) OUT_UD(0,0)<1> 0x1:ud 0x0:ud\n"
      "}\n"
      : "=rw"(result)
      : "rw"(lhs), "rw"(rhs));
  return result;
}
#else
CUTE_DEVICE uint32_t subgroup_any_less(float const&, float const&) { return 1; }
#endif


// Packed float -> E4M3 conversion for the P operand (two SIMD32 fcvt per four
// floats) used when the P register layout matches the coalesced TV swizzle.
template <class ElementP>
struct PackedFP8PReorder;

#if defined(__SYCL_DEVICE_ONLY__)
template <>
struct PackedFP8PReorder<cutlass::float_e4m3_t> {
  CUTE_DEVICE static void pack(float const& src0, float const& src1, float const& src2,
                               float const& src3, cute::intel::uchar4& dst) {
    asm(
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
        : "rw"(src0), "rw"(src1), "rw"(src2), "rw"(src3));
  }
};
#else
template <>
struct PackedFP8PReorder<cutlass::float_e4m3_t> {
  CUTE_DEVICE static void pack(float const&, float const&, float const&, float const&,
                               cute::intel::uchar4&) {
    CUTE_INVALID_CONTROL_PATH("PackedFP8PReorder requires Intel Xe device target");
  }
};
#endif

template <class DispatchPolicy_, bool CausalMask_, class TiledMMAQK_, class TiledMMAPV_, int VTiles_,
          class TensorQ_, class TensorK_, class TensorV_, class TensorScaleV_,
          class TiledCopyQ_ = void, class TiledCopyK_ = void, class TiledCopyV_ = void>
struct SAGEV1MXFwdMainloop {
  static_assert(cutlass::detail::dependent_false<DispatchPolicy_>, "Could not find a mainloop specialization.");
};

template <int Stages, bool CausalMask_, class TiledMMAQK_, class TiledMMAPV_, int VTiles_,
          class TensorQ_, class TensorK_, class TensorV_, class TensorScaleV_,
          class TiledCopyQ_, class TiledCopyK_, class TiledCopyV_>
struct SAGEV1MXFwdMainloop<sage::XeDefault<Stages>, CausalMask_, TiledMMAQK_, TiledMMAPV_, VTiles_,
                           TensorQ_, TensorK_, TensorV_, TensorScaleV_, TiledCopyQ_, TiledCopyK_,
                           TiledCopyV_> {
  using TiledMMAQK = TiledMMAQK_;
  using TiledMMAPV = TiledMMAPV_;
  using TileShapeQK = decltype(TiledMMAQK{}.tile_mnk());
  using TileShapePV = decltype(TiledMMAPV{}.tile_mnk());
  static constexpr int VTiles = VTiles_;

  using SubgroupLayoutQK = decltype(TiledMMAQK{}.get_atom_layout_mnk());
  using SubgroupLayoutPV = decltype(TiledMMAPV{}.get_atom_layout_mnk());
  using SGPerWG = decltype(product(take<1, 4>(shape(typename TiledMMAQK::ThrLayoutVMNK{}))));

  using TensorQ = TensorQ_;
  using TensorK = TensorK_;
  using TensorV = TensorV_;
  using TensorScaleV = TensorScaleV_;

  using ElementQ = typename TensorQ::value_type;
  using ElementK = typename TensorK::value_type;
  using ElementV = typename TensorV::value_type;
  using ElementScaleV = typename TensorScaleV::value_type;

  using TensorQ2D = decltype(TensorQ_{}(append<rank_v<TensorQ_>>(make_coord(_, _), 0)));
  using TensorK2D = decltype(TensorK_{}(append<rank_v<TensorK_>>(make_coord(_, _), 0)));
  using TensorV2D = decltype(TensorV_{}(append<rank_v<TensorV_>>(make_coord(_, _), 0)));
  using TensorScaleV2D = TensorScaleV;

  using TiledCopyQ =
      conditional_t<is_void_v<TiledCopyQ_>, decltype(make_block_2d_copy_A(TiledMMAQK{}, TensorQ2D{})),
                    TiledCopyQ_>;
  using TiledCopyK =
      conditional_t<is_void_v<TiledCopyK_>, decltype(make_block_2d_copy_B(TiledMMAQK{}, TensorK2D{})),
                    TiledCopyK_>;
  using TiledCopyV =
      conditional_t<is_void_v<TiledCopyV_>, decltype(make_block_2d_copy_B(TiledMMAPV{}, TensorV2D{})),
                    TiledCopyV_>;

  template <typename TiledMMA>
  using FragC = decltype(TiledMMA{}.get_slice(0).partition_sg_fragment_C(
      make_identity_tensor(select<0, 1>(TiledMMA{}.tile_mnk()))));

  using FragS = FragC<TiledMMAQK>;
  using ElementP = float;
  using FragP = decltype(make_subgroup_tensor(make_fragment_like<ElementP>(typename FragS::Base{}),
                                              decltype(FragS{}.tv_layout()){}));

  using FragPCol = decltype(reduce<0>(FragP{}, sycl::plus<void>{}));
  using FragSPartialRow =
      decltype(reduce<1, ReduceMode::Vertical>(FragP{}, sycl::plus<void>{}));

  using SingleFragPV = FragC<TiledMMAPV>;
  using SingleFragA = SingleFragPV;
  using FragA = expand_sg_fragment_t<SingleFragA, 1, VTiles>;
  using FragARow = decltype(reduce<1>(FragA{}, sycl::plus<void>{}));
  using ElementA = typename SingleFragA::value_type;

  static constexpr bool CausalMask = CausalMask_;

  static constexpr int BLK_Q = get<0>(TileShapeQK{});
  static constexpr int BLK_K = get<1>(TileShapeQK{});
  static constexpr int BLK_QK_D = get<2>(TileShapeQK{});
  static constexpr int BLK_P = get<0>(TileShapePV{});
  static constexpr int BLK_V = get<1>(TileShapePV{});
  static constexpr int BLK_PV_D = get<2>(TileShapePV{});

  static constexpr int ATOM_P = get<1>(typename TiledMMAPV::ThrLayoutVMNK{}.shape());
  static constexpr int ATOM_V = get<2>(typename TiledMMAPV::ThrLayoutVMNK{}.shape());
  static constexpr int ATOM_PV_D = get<3>(typename TiledMMAPV::ThrLayoutVMNK{}.shape());
  static constexpr int MMA_PV_D = get<2>(typename TiledMMAPV::Shape_MNK{});

  static constexpr int SG_P = ceil_div(BLK_P, ATOM_P);
  static constexpr int SG_V = ceil_div(BLK_V, ATOM_V);
  static constexpr int SG_PV_D = ceil_div(BLK_PV_D, ATOM_PV_D);

  static constexpr int GROUP_K = 32;
  static constexpr int DTiles = VTiles * BLK_V / BLK_QK_D;
  static constexpr int kAtomsPerD =
      decltype(get<2>(TileShapeQK{}))::value /
      decltype(get<2>(typename TiledMMAQK::AtomShape_MNK{}))::value;
  static constexpr bool preload_k =
      DTiles == 1 && (kAtomsPerD == 2 || kAtomsPerD == 4 || kAtomsPerD == 8);

  static_assert((VTiles * BLK_V) % BLK_QK_D == 0,
                "Head size must be divisible by the QK head-dimension tile");
  static_assert(SG_PV_D >= GROUP_K, "PV K tile must cover at least one MX group");

  // User-facing arguments.
  struct Arguments {
    float const scale;
    float const* qscale = nullptr;
    float const* kscale = nullptr;
    int scale_block_size = 0;
  };

  using Params = Arguments;

  struct SharedStorage {};

  Params params;

  SAGEV1MXFwdMainloop(Params const& params_, SharedStorage&) : params(params_) {}

  static constexpr Params to_underlying_arguments(Arguments const& args, void* /* workspace */) {
    constexpr double kLog2e = 1.4426950408889634074;  // log_2(e)
    return Params{args.scale * static_cast<float>(kLog2e), args.qscale, args.kscale,
                  args.scale_block_size};
  }

  CUTLASS_HOST_DEVICE static bool can_implement(Arguments const&) { return true; }

  // Wide-B DPAS: feeds the raw block-2D K fragment to the atom and packs two
  // K-atoms per instruction, skipping the per-D reorder.
  template <bool NoAcc, int KAtom, class ATensor, class BTensor, class CTensor>
  CUTE_DEVICE static constexpr void gemm_qk_wide_b(ATensor const& A, BTensor const& B,
                                                   CTensor& C) {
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
        auto rD = recast<DVector>(C(_, m, n));
        auto rA = recast<AVector>(A(_, m));
        auto rC = recast<CVector>(C(_, m, n));
        if constexpr (NoAcc) {
          MMAOp::template fma<BByteOffset>(rD[0], rA[0], rB[Owner + decltype(n)::value]);
        } else {
          MMAOp::template fma<BByteOffset>(rD[0], rA[0], rB[Owner + decltype(n)::value], rC[0]);
        }
      });
    });
  }

  template <typename QVCoord>
  CUTLASS_DEVICE void operator()(TensorQ2D const& Q_2D,  // (q,d)
                                 TensorK2D const& K_2D,  // (k,d)
                                 TensorV2D const& V_2D,  // (v,k)
                                 TensorScaleV2D const& ScaleV,  // (v, group32)
                                 FragA& tArA,                   // Output accumulator (q,v)
                                 FragARow& tA_max,              // Softmax row-wise max
                                 FragSPartialRow& tA_sum,       // Softmax row-wise partial sum
                                 QVCoord blk_qv,                // WG tile indices: (Q,V)
                                 int blk_k0, int blk_k1, int total_blk, int thr_id, int seq_len,
                                 float const* scaleQ, float const* scaleK, int full_tile_offset,
                                 int discard_seq_coord) {
    using namespace sycl::ext::oneapi::this_work_item;

    auto tile_shape_v = make_shape(get<1>(TileShapePV{}) * C<VTiles>{}, get<2>(TileShapePV{}));

    Tensor cQ = make_identity_tensor(Q_2D.shape());       // (q,d)
    Tensor cK = make_identity_tensor(K_2D.shape());       // (k,d)
    Tensor cV = make_identity_tensor(V_2D.shape());       // (v,k)
    Tensor cP = make_identity_tensor(take<0, 2>(TileShapeQK{}));  // (q,k)

    Tensor gQ = local_tile(cQ, TileShapeQK{}, append(blk_qv, _), Step<_1, X, _1>{});      // (q,d,D)
    Tensor gK = local_tile(cK, TileShapeQK{}, make_coord(_, _, _), Step<X, _1, _1>{});    // (k,d,K,D)
    Tensor gV = local_tile(cV, tile_shape_v, make_coord(get<1>(blk_qv), _));              // (v,k,K)
    Tensor gV_split = local_tile(gV, TileShapePV{}, make_coord(_, _, 0), Step<X, _1, _1>{});  // (v,k,VV,K)

    TiledCopyQ copy_q{Q_2D};
    TiledCopyK copy_k{K_2D};
    TiledCopyV copy_v{V_2D};

    TiledMMAQK mma_qk{};
    TiledMMAPV mma_pv{};

    auto thr_copy_q = copy_q.get_slice(thr_id);
    auto thr_copy_k = copy_k.get_slice(thr_id);
    auto thr_copy_v = copy_v.get_slice(thr_id);
    auto thr_mma_qk = mma_qk.get_slice(thr_id);
    auto thr_mma_pv = mma_pv.get_slice(thr_id);

    auto tQgQ = thr_copy_q.partition_S(gQ);        // (atom_val,q',d',D)
    auto tKgK = thr_copy_k.partition_S(gK);        // (atom_val,k',d',K,D)
    auto tVgV = thr_copy_v.partition_S(gV_split);  // (atom_val,v',k',VV,K)

    auto tQrQ = thr_copy_q.partition_sg_fragment_D(gQ(_, _, 0));
    auto tSrQ = thr_mma_qk.partition_sg_fragment_A(gQ(_, _, 0));
    std::array<decltype(tSrQ), DTiles> tSrQ_arr;
    auto tKrK = thr_copy_k.partition_sg_fragment_D(gK(_, _, 0, 0));
    auto tSrK = thr_mma_qk.partition_sg_fragment_B(gK(_, _, 0, 0));

    auto tSrS = thr_mma_qk.partition_sg_fragment_C(cP);
    // NOTE: tPrS is a SEPARATE fragment from the int32 QK accumulator. Aliasing
    // the two as one register set would halve the S-accumulator GRF footprint,
    // but cute's SubgroupTensor requires an owning rmem engine, and a
    // recast<float> view over tSrS only yields a ViewEngine, which does not
    // satisfy that constraint. Left as-is (see the optimization notes: this is
    // the last known gap to V2 MXFP8).
    FragP tPrS = make_subgroup_tensor(make_fragment_like<ElementP>(tSrS.tensor()), tSrS.tv_layout());

    auto tArP = thr_mma_pv.partition_sg_fragment_A(cP);
    auto tVrV = thr_copy_v.partition_sg_fragment_D(gV_split(_, _, 0, 0));
    auto tArV = thr_mma_pv.partition_sg_fragment_B(gV_split(_, _, 0, 0));
    // NOTE: deliberately no second V fragment. VTiles==2 used to need its own
    // tArV2 (32 GRF) for V[1]; instead it is tail-preloaded into tArV right
    // after the VV==0 GEMM2 retires, which both frees the registers and overlaps
    // the second tile's copy+reorder with GEMM2[0].

    /* Cooperative K/V prefetch. `make_block_2d_prefetch(copy)` builds a
       prefetch tiled over the COPY's thread layout, so every subgroup issues
       the whole tile -- 32x redundant instruction traffic at the 512-row
       geometry. Rebuilding it over SGPerWG{} distributes one slice per
       subgroup across the whole work-group instead, which is what V2 MXFP8 and
       V3 Hybrid do. K is prefetched over its full D extent (tile_shape_k) so
       the DTiles loop does not re-prefetch the same rows. */
    auto tile_shape_k = make_shape(get<1>(TileShapeQK{}), get<2>(TileShapeQK{}) * C<DTiles>{});
    Tensor gK_prefetch = local_tile(cK, tile_shape_k, make_coord(_, 0));  // (k,d,K)

    auto prefetch_q = make_block_2d_prefetch(copy_q);
    auto prefetch_k = make_block_2d_prefetch<SGPerWG{}>(tile_shape_k, K_2D);
    auto prefetch_v = make_block_2d_prefetch<SGPerWG{}>(tile_shape_v, V_2D);

    // make_block_2d_prefetch requires every subgroup to execute the same
    // instruction stream; a non-power-of-two SG count reuses slices instead.
    constexpr int RegularKVPrefetchSGs = cute::bit_floor(static_cast<unsigned>(SGPerWG::value));
    constexpr int RegularKVPrefetchThreads = RegularKVPrefetchSGs * intel::sg_size;
    constexpr bool kAllSGsPrefetch = (RegularKVPrefetchSGs == static_cast<int>(SGPerWG::value));
    int const prefetch_thr_id =
        kAllSGsPrefetch ? thr_id : (thr_id < RegularKVPrefetchThreads ? thr_id : 0);

    auto pQgQ = prefetch_q.get_slice(thr_id).partition_S(gQ);
    auto pKgK = prefetch_k.get_slice(prefetch_thr_id).partition_S(gK_prefetch);
    auto pVgV = prefetch_v.get_slice(prefetch_thr_id).partition_S(gV);

    /* Prepared block-2D payloads: advance the descriptor by one K tile per
       iteration instead of recomputing coordinates from the identity tensor. */
    constexpr int kv_stride = BLK_K;
    auto k_seq_delta = [](auto n) { return make_coord(n, _0{}); };
    auto v_seq_delta = [](auto n) { return make_coord(_0{}, n); };
    using PreparedK_t = decltype(prepare_payloads(copy_k, tKgK(_, _, _, 0, 0)));
    using PreparedV_t = decltype(prepare_payloads(copy_v, tVgV(_, _, _, 0, 0)));
    std::array<PreparedK_t, DTiles> prepared_k;
    std::array<PreparedV_t, VTiles> prepared_v;
    CUTLASS_PRAGMA_UNROLL
    for (int D = 0; D < DTiles; D++) {
      prepared_k[D] = prepare_payloads(copy_k, tKgK(_, _, _, 0, D));
    }
    CUTLASS_PRAGMA_UNROLL
    for (int VV = 0; VV < VTiles; VV++) {
      prepared_v[VV] = prepare_payloads(copy_v, tVgV(_, _, _, VV, 0));
    }
    // One payload each: the cooperative prefetch covers the whole K tile (all
    // DTiles) and the whole V tile (all VTiles) per KV step.
    using PreparedPK_t = decltype(prepare_payloads(prefetch_k, pKgK(_, _, _, 0)));
    using PreparedPV_t = decltype(prepare_payloads(prefetch_v, pVgV(_, _, _, 0)));
    PreparedPK_t prepared_pk = prepare_payloads(prefetch_k, pKgK(_, _, _, 0));
    PreparedPV_t prepared_pv = prepare_payloads(prefetch_v, pVgV(_, _, _, 0));

    // V block-scale access. P's SFA operand is the null hardware scale, so no
    // P scale buffer is needed; its block shape still fixes the A-side offsets.
    auto scale_copy_V = cutlass::gemm::collective::make_scaled_copy<
        void, ElementScaleV, SG_V, SG_PV_D, GROUP_K>(ScaleV, 0, 0, total_blk);
    using ScalePCopy = decltype(cutlass::gemm::collective::make_scaled_copy<
                                void, ElementScaleV, SG_P, SG_PV_D, GROUP_K>(
        std::declval<TensorScaleV2D const&>(), 0, 0, total_blk));
    using ScalePBlockShape =
        typename cute::remove_cvref_t<decltype(get<0>(std::declval<ScalePCopy&>()))>::BlockShape;
    using ScaleVBlockShape =
        typename cute::remove_cvref_t<decltype(get<0>(scale_copy_V))>::BlockShape;
    auto scale_offsets_pv = cutlass::gemm::collective::make_scaled_offsets<
        decltype(size<1>(tArP.shape()))::value, decltype(size<1>(tArV.shape()))::value,
        decltype(size<2>(tArV.shape()))::value, MMA_PV_D, GROUP_K, ScalePBlockShape,
        ScaleVBlockShape>();
    using ScaleVFrag = cute::remove_cvref_t<decltype(get<2>(scale_copy_V))>;
    std::array<ScaleVFrag, VTiles> v_scale_frags;

    /* Prepared V-scale descriptors, one per VTile. The old form rebuilt
       `scale_iter_V.data().coord_` from scratch every iteration; caching the
       descriptor once and stepping it by one KV tile turns that into a single
       coordinate add per tile. */
    auto scale_copy_V_ = get<0>(scale_copy_V);
    using PreparedScaleV_t =
        decltype(prepare_payloads(scale_copy_V_, get<1>(scale_copy_V)(_, _, _, 0)));
    std::array<PreparedScaleV_t, VTiles> prepared_v_scale;
    auto scale_v_seq_delta = [](auto n) { return make_coord(_0{}, n); };
    constexpr int v_scale_kv_stride = BLK_K / GROUP_K;

    const int subgroup_id = thr_id / intel::sg_size;
    const int q_sg_tile = get<0>(shape_div(TileShapeQK{}, shape(SubgroupLayoutQK{})));

    // Fill the per-VTile V-scale descriptors and advance them to this
    // invocation's first K tile (a split-scheduler partition can start at
    // blk_k0 > 0).
    CUTLASS_PRAGMA_UNROLL
    for (int VV = 0; VV < VTiles; VV++) {
      const int v_coord =
          get<1>(blk_qv) * VTiles * BLK_V + VV * BLK_V + (subgroup_id % ATOM_V) * SG_V;
      auto it = get<1>(scale_copy_V);
      it.data().coord_ = {v_coord, 0, 0};
      prepared_v_scale[VV] = prepare_payloads(scale_copy_V_, it(_, _, _, 0));
      prepared_v_scale[VV] += scale_v_seq_delta(int(blk_k0) * v_scale_kv_stride);
    }

    // Q/K prefetch for the first K stages.
    for (int D = 0; D < size<3>(pQgQ); D++) {
      prefetch(prefetch_q, pQgQ(_, _, _, D));
    }
    // Upfront K and V prefetch for the first `Stages` KV steps. V is staged
    // here too (V1 previously prefetched only the current tile at the top of
    // the loop, which cannot hide HBM latency).
    CUTLASS_PRAGMA_UNROLL
    for (int K = 0; K < Stages; K++) {
      if (K < blk_k1) {
        prefetch(prefetch_k, prepared_pk);
        prepared_pk += k_seq_delta(kv_stride);
      }
    }
    CUTLASS_PRAGMA_UNROLL
    for (int K = 0; K < Stages; K++) {
      if (K < blk_k1) {
        prefetch(prefetch_v, prepared_pv);
        prepared_pv += v_seq_delta(kv_stride);
      }
    }

    if (blk_k0 == 0) {
      clear(tArA);
      fill(tA_max, cutlass::platform::numeric_limits<ElementA>::lowest());
      clear(tA_sum);
    }

    const bool check_remainder_k = (seq_len % BLK_K != 0);
    const float dq_scale =
        params.scale_block_size
            ? scaleQ[(get<0>(blk_qv) * BLK_Q + subgroup_id * q_sg_tile) /
                     params.scale_block_size] *
                  params.scale
            : 1.f;

    /* Q is reused across every K tile: load it once into registers. */
    CUTLASS_PRAGMA_UNROLL
    for (int D = 0; D < DTiles; D++) {
      copy(copy_q, tQgQ(_, _, _, D), tQrQ);
      reorder(tQrQ, tSrQ_arr[D]);
    }

    /* Strength-reduce the per-K-tile K-scale index to two loop-invariant
       shifts, index(K) = (K << ksc_lsh) >> ksc_rsh, so the hot loop carries a
       shift instead of a divide. rsh = 31 pins the index at 0 for the
       per-tensor case (no K scale buffer). */
    int const kTileKShift = __builtin_ctz(unsigned(BLK_K));
    int const k_scale_shift =
        params.scale_block_size ? __builtin_ctz(unsigned(params.scale_block_size)) : 0;
    int const ksc_lsh = k_scale_shift < kTileKShift ? kTileKShift - k_scale_shift : 0;
    int const ksc_rsh = params.scale_block_size
                            ? (k_scale_shift > kTileKShift ? k_scale_shift - kTileKShift : 0)
                            : 31;
    auto k_scale_load = [&](int K) -> float {
      return params.kscale ? scaleK[(K << ksc_lsh) >> ksc_rsh] : 1.0f;
    };
    float k_scale_curr = (blk_k0 < blk_k1) ? k_scale_load(blk_k0) : 1.0f;

    /* Preload the first K tile's raw registers. The wide-B DPAS path consumes
       tKrK directly, so holding it one iteration ahead is what lets the K load
       hide behind the previous tile's GEMM2 instead of stalling GEMM1 -- the
       previous form copied K immediately before using it, giving zero latency
       coverage (measured 0.78x of V2 MXFP8's core). */
    if constexpr (preload_k) {
      if (blk_k0 < blk_k1) {
        copy(copy_k, prepared_k[0], tKrK);
        prepared_k[0] += k_seq_delta(kv_stride);
      }
    }

    /* Main loop body, templated on whether this is the FINAL K tile. The
       causal mask, the K-remainder mask and the "is there a next tile" guards
       are all only ever true on the last tile, so peeling that tile out
       compiles every one of those tests out of the hot loop. This is the same
       structure V2 FP8/MXFP8 use (mainloop_body(cached_k, is_last_block, ...)). */
    auto mainloop_body = [&](auto is_last_block, int K, auto& k_scale_curr,
                             auto& prepared_k0, auto& prepared_pk,
                             auto& prepared_pv) {
      constexpr bool IsLastBlock = decltype(is_last_block)::value;
      // Subgroup scope for both causal and non-causal: it is neutral against
      // ScopeWorkgroup at the 512-row/32-SG geometry, and subgroup scope lets
      // resident subgroups drift so the softmax of one SG overlaps the DPAS of
      // another. Same choice V2 MXFP8 makes on CRI.
      barrier_arrive(ScopeSubgroup);

      /* Load this tile's K scale. Its L2-miss latency overlaps the whole of
         this iteration (GEMM1 + softmax + GEMM2) because the NEXT tile's value
         is fetched below, one iteration ahead. The index is a pair of shifts,
         so this costs no divide and no branch. */
      float const k_scale_here = k_scale_curr;
      if constexpr (!IsLastBlock) {
        k_scale_curr = k_scale_load(K + 1);
      }
      float const qk_scale = dq_scale * k_scale_here;

      /* V[0] is staged ahead of GEMM1 so its copy+reorder latency hides behind
         the entire DPAS chain (V2 measures -2.9% when this is moved down to
         just before the softmax). */
      copy(copy_v, prepared_v[0], tVrV);
      prepared_v[0] += v_seq_delta(kv_stride);
      reorder(tVrV, tArV);

      /* GEMM 1: S = K * Q. The wide-B atom's first K-atom uses NoAcc and
         overwrites D, so clearing the int32 accumulator is redundant. */
      if constexpr (!preload_k) {
        clear(tSrS);
      }
      CUTLASS_PRAGMA_UNROLL
      for (int D = 0; D < DTiles; D++) {
        if constexpr (preload_k) {
          // tKrK already holds this tile's K (preloaded before the loop for the
          // first tile, and reloaded before GEMM2 for every later one).
          for_each(make_seq<kAtomsPerD>{}, [&](auto k) {
            constexpr int KAtom = decltype(k)::value;
            gemm_qk_wide_b<KAtom == 0, KAtom>(tSrQ_arr[D](_, _, k), tKrK, tSrS);
          });
        } else {
          copy(copy_k, tKgK(_, _, _, K, D), tKrK);
          reorder(tKrK, tSrK);
          cute::gemm(mma_qk, tSrQ_arr[D], tSrK, tSrS);
        }
      }

      /* V block-scale load for GEMM2, from the prepared descriptor. Loaded here
         (not at the loop head) so the fragments stay live only across the
         softmax, not across GEMM1 too. */
      CUTLASS_PRAGMA_UNROLL
      for (int VV = 0; VV < VTiles; VV++) {
        copy(scale_copy_V_, prepared_v_scale[VV], v_scale_frags[VV]);
        prepared_v_scale[VV] += scale_v_seq_delta(v_scale_kv_stride);
      }

      reorder(tSrS, tPrS);
      /* Causal masking on the last K tile. IsLastBlock makes this a
         compile-time no-op everywhere else. */
      if constexpr (CausalMask && IsLastBlock) {
        if (K == total_blk - 1) {
          Tensor cPgP = make_identity_tensor(make_shape(seq_len, seq_len));
          Tensor gP = local_tile(cPgP, take<0, 2>(TileShapeQK{}), make_coord(get<0>(blk_qv), K));
          auto cS_thread = thr_mma_qk.partition_C(gP);
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < tPrS.size(); ++i) {
            int row_idx = get<0>(cS_thread(i));
            int col_idx = get<1>(cS_thread(i));
            if (col_idx - full_tile_offset > row_idx - discard_seq_coord) {
              tPrS(i) = ElementP(-INFINITY);
            }
          }
        }
      }

      /* K remainder masking; also last-tile only. */
      if constexpr (IsLastBlock) {
        if (check_remainder_k && K == total_blk - 1) {
          FragPCol k_rem_mask;
          int k_val = get<0>(tKgK(0, 0, 0, K, 0));
          int k = k_val + get_sub_group().get_local_id()[0];
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < k_rem_mask.size(); i++, k += intel::sg_size) {
            k_rem_mask(i) = (k < seq_len) ? ElementP(sycl::nan(0u)) : ElementP(-INFINITY);
          }
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < tPrS.size(); i++) {
            tPrS(i) = sycl::fmin(tPrS(i), broadcast<1>(k_rem_mask, tPrS, i));
          }
        }
      }

      auto softmax_result = softmax(K == blk_k0, tPrS, tA_max, tA_sum, qk_scale);
      auto const& rescale = get<0>(softmax_result);
      bool const rescale_A = (K != blk_k0) && (get<1>(softmax_result) != 0);
      auto const& tS_partial_sum = get<2>(softmax_result);
      // The row-sum slots are partitioned across the VV iterations, so the
      // tA_sum rescale+accumulate interleaves with the GEMM2 DPAS chain instead
      // of forming a serial run before it. A non-divisible split would silently
      // drop denominator terms, so fail the build rather than the numerics.
      constexpr int kSumSize = decltype(tA_sum.size())::value;
      static_assert(kSumSize % VTiles == 0,
                    "softmax row-sum slots must partition across VTiles");
      constexpr int kSumPerVT = kSumSize / VTiles;
      auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
      {
        using ElementS = float;
        using ElementPQuant = typename TiledMMAPV::ValTypeA;
        auto p_sl0 = cute::detail::subbyte_sg_tv_swizzle<ElementS>(
            project_strides(tPrS.tv_layout()));
        auto p_dl0 = cute::detail::subbyte_sg_tv_swizzle<ElementPQuant>(
            project_strides(tArP.tv_layout()));
        using PReorderLayout =
            decltype(coalesce(composition(right_inverse(p_dl0), p_sl0)));
        constexpr bool kCanUsePackedFP8Reorder =
            std::is_same_v<ElementS, float> &&
            std::is_same_v<ElementPQuant, cutlass::float_e4m3_t> &&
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
              PackedFP8PReorder<ElementPQuant>::pack(
                  tPrS(src0), tPrS(src1), tPrS(src0 + 1), tPrS(src1 + 1),
                  reinterpret_cast<cute::intel::uchar4&>(tArP(dst)));
            }
          }
        } else {
          reorder(tPrS, tArP);
        }
      }

      /* Reload the raw K registers for K+1 here -- before GEMM2 -- so the load
         overlaps the whole 2-VTile BDPAS chain plus the split barrier instead
         of only the next iteration's V[0] staging. IsLastBlock makes the guard
         dead in the peeled body, so the hot loop carries no test. */
      if constexpr (preload_k && !IsLastBlock) {
        copy(copy_k, prepared_k0, tKrK);
        prepared_k0 += k_seq_delta(kv_stride);
      }

      /* Cooperative K prefetch for the tile `Stages` iterations ahead, issued
         before GEMM2 so it does not serialise behind the barrier. */
      if constexpr (!IsLastBlock) {
        prefetch(prefetch_k, prepared_pk);
        prepared_pk += k_seq_delta(kv_stride);
      }

      /* GEMM 2: A += P * V, split in the V dimension. VV is a constant
         expression so the scale context and V-fragment selection compile
         away instead of becoming runtime array/branch traffic. */
      for_each(make_seq<VTiles>{}, [&](auto vv) {
        constexpr int VV = decltype(vv)::value;
        auto tArA_v = tArA(_, _, _, VV);
        // Numerator and denominator share the same running-max basis, so the
        // tA_sum slice rescales exactly when the O accumulator does. When no
        // lane raised its row max the factor is 1.0 and both are skipped.
        if (rescale_A) {
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < tArA.size() / VTiles; i++) {
            tArA_v(i) *= broadcast<0>(rescale, tArA, i);
          }
          CUTLASS_PRAGMA_UNROLL
          for (int j = 0; j < kSumPerVT; j++) {
            int const i = VV * kSumPerVT + j;
            tA_sum(i) *= group_broadcast(sg, rescale(0), i);
          }
        }
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < kSumPerVT; j++) {
          int const i = VV * kSumPerVT + j;
          tA_sum(i) += ElementA(tS_partial_sum(i));
        }
        auto& fragment_scale_V = v_scale_frags[VV];

        using ScaleVSize = decltype(size(fragment_scale_V));
        Tensor scaleP_view = make_tensor<XeBdpasNullScale>(make_layout(
            Shape<_1, decltype(size<1>(tArP.shape())), _1>{}, Stride<_0, _0, _0>{}));
        Tensor scaleV_view = make_tensor(
            recast<intel::vector_t<ElementScaleV, ScaleVSize::value>>(fragment_scale_V).data(),
            make_layout(Shape<_1, decltype(size<1>(tArV.shape())), _1>{}, Stride<_1, _0, _0>{}));

        auto [gemm_p_offsets, gemm_v_offsets, gemm_pk_offsets, gemm_vk_offsets] =
            scale_offsets_pv;
        auto zipped_p = make_zip_tensor(tArP, scaleP_view, gemm_p_offsets, gemm_pk_offsets);
        auto zipped_v = make_zip_tensor(tArV, scaleV_view, gemm_v_offsets, gemm_vk_offsets);

        cute::gemm(mma_pv, zipped_p, zipped_v, tArA_v);

        /* Tail preload: stage the NEXT V tile into tArV as soon as this tile's
           DPAS chain has read it, so the copy+reorder overlaps this GEMM2
           instead of running serially ahead of the loop. */
        if constexpr (VV + 1 < VTiles) {
          copy(copy_v, prepared_v[VV + 1], tVrV);
          prepared_v[VV + 1] += v_seq_delta(kv_stride);
          reorder(tVrV, tArV);
        }
      });

      barrier_wait(ScopeSubgroup);

      /* Cooperative V prefetch for the tile `Stages` iterations ahead. K is
         already issued before GEMM2 (it is the latency-critical one); V is
         needed later, so it can wait until after the barrier. */
      if constexpr (!IsLastBlock) {
        prefetch(prefetch_v, prepared_pv);
        prepared_pv += v_seq_delta(kv_stride);
      }
    };

    /* Drive it: every tile but the last runs the branch-free body. */
    for (int K = blk_k0; K < blk_k1 - 1; K++) {
      mainloop_body(std::bool_constant<false>{}, K, k_scale_curr, prepared_k[0],
                    prepared_pk, prepared_pv);
    }
    if (blk_k0 < blk_k1) {
      mainloop_body(std::bool_constant<true>{}, blk_k1 - 1, k_scale_curr, prepared_k[0],
                    prepared_pk, prepared_pv);
    }
  }

  // Schraudolph exponent-field approximation of 2^x, saturating. Bit-identical
  // in intent to the copy in the shared MHA mainloop: the caller folds 2^23
  // into the existing per-element multiply-add, so no XeMath/transcendental
  // traffic is issued; only the saturating float->uint convert remains.
  // Max relative error ~3.9%, which the E4M3 P quantization absorbs.
  CUTE_DEVICE static float schraudolph_saturating_bits(float x) {
#if defined(__SYCL_DEVICE_ONLY__)
    uint32_t bits;
    asm("{\n"
        ".decl SV1_SCH_SRC_F v_type=G type=F num_elts=16 alias=<%1,0>\n"
        ".decl SV1_SCH_DST_UD v_type=G type=UD num_elts=16 alias=<%0,0>\n"
        "mov.sat (M1, 16) SV1_SCH_DST_UD(0,0)<1> SV1_SCH_SRC_F(0,0)<1;1,0>\n"
        "}\n"
        : "=rw"(bits)
        : "rw"(x));
    return sycl::bit_cast<float>(bits);
#else
    return sycl::bit_cast<float>(uint32_t(sycl::max(x, 0.0f)));
#endif
  }

  // Single step of blocked softmax. P is E4M3 with a fixed 2^8.7 payload scale
  // and a unit UE8M0 hardware scale; the row sum stays in that payload basis.
  //
  // `tS` holds the RAW int32 QK scores converted to float (not pre-scaled by
  // qk_scale); `qk_scale` is folded into the exponent below.
  CUTLASS_DEVICE
  cute::tuple<FragARow, uint32_t, FragSPartialRow> softmax(bool first_block, FragP& tS,
                                                           FragARow& tS_max,
                                                           FragSPartialRow& tS_sum,
                                                           float qk_scale) {
    // EnableFast64Rows halves the maximum-reduce cost on the full 64-row tile;
    // it is only valid when the K extent is a whole number of tiles.
    auto tS_bmax = reduce<1, ReduceMode::Full, /*EnableFast64Rows=*/!CausalMask>(
        tS, sycl::maximum<void>{});
    FragARow rescale;
    uint32_t subgroup_needs_rescale = 0;
    constexpr ElementP kPQuantLog2 = ElementP(8.7f);  // log2(416): fixed P payload scale
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS_max.size(); i++) {
      // tS is raw, so the block max must be scaled before the P-basis offset.
      ElementA block_max = ElementA(qk_scale) * ElementA(tS_bmax(i));
      ElementA new_max = sycl::max(tS_max(i), block_max - ElementA(kPQuantLog2));
      subgroup_needs_rescale |= subgroup_any_less(tS_max(i), new_max);
      rescale(i) = sycl::native::exp2(tS_max(i) - new_max);
      tS_max(i) = new_max;
    }

    /* Fold "scale, subtract anchor, exp2" into one mad plus one saturating
       convert. exp2(x) == bitcast(uint(2^23 * (x + 127) - C)) with
       C = 1064866805 - 127 * 2^23, so the per-element quantity
           qk_scale*tS - tS_max
       becomes   (qk_scale*2^23)*tS - (tS_max*2^23 - C).
       -infinity from the causal/remainder masks stays -infinity through both
       steps and mov.sat flushes it to exactly 0. */
    ElementP const qk_scale_schraudolph = ElementP(qk_scale) * ElementP(8388608.0f);
    FragARow tS_max_schraudolph;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS_max_schraudolph.size(); i++)
      tS_max_schraudolph(i) = tS_max(i) * ElementP(8388608.0f) - ElementP(1064866805.0f);
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS.size(); i++)
      tS(i) = qk_scale_schraudolph * tS(i) - broadcast<0>(tS_max_schraudolph, tS, i);
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS.size(); i++)
      tS(i) = ElementP(schraudolph_saturating_bits(float(tS(i))));

    auto tS_bsum = reduce<1, ReduceMode::Vertical>(tS, sycl::plus<void>{});

    // The row-sum update is deferred to the caller's PV loop (one slice per
    // VTile) so it interleaves with GEMM2 instead of forming a serial run of
    // 16 read-modify-writes between the softmax and the DPAS chain. This is the
    // same split V2 MXFP8 uses.
    return cute::make_tuple(rescale, subgroup_needs_rescale, tS_bsum);
  }
};

}  // namespace cutlass::fmha::collective
