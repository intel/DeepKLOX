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
* Fork of sycl-tla's MHA_NAMESPACE::collective::FMHAFwdMainloop
 * (applications/flash_attention_v2/collective/xe_fmha_fwd_mainloop.hpp).
 * Re-synced against 2026-09-03 code: subgroup_any_less-based
 * conditional rescale, causal barrier_scope (ScopeSubgroup instead of
 * disabling split barriers), IsLastBlock remainder-tile peeling, and
 * preload_v software pipelining. NOT ported: the preload_k + gemm_qk_wide_b
 * DPAS packing trick (needs GPU validation before porting; also gated off
 * upstream for BlockScale kernels like this one).
 *
 **************************************************************************************************/


#pragma once

#include <array>
#include <string_view>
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
#include "mha/xe_3/collective/mha_fwd_mainloop.hpp"
#include "common/schraudolph_exp2.hpp"

namespace sageattn::detail {

using namespace cute;
using MHA_NAMESPACE::XeDefault;

// PERF PROBE ONLY (not numerically valid for modes != 0):
//   0 base | 1 no softmax (QK -> cvt P -> PV) | 2 QK+PV MMA only (const P)
//   3 QK MMA only | 4 PV MMA only (const P). Loads/prefetches are unchanged.
//   5 = mode 2 but K/V block2d loads re-read the first K/V tile (L1-resident).
#ifndef SAGE_V2_PROBE_MODE
#define SAGE_V2_PROBE_MODE 0
#endif
static constexpr int kSageProbe = SAGE_V2_PROBE_MODE;
static constexpr bool kProbeDoQK = kSageProbe != 4;
static constexpr bool kProbeDoPV = kSageProbe != 3;
static constexpr bool kProbeSoftmax = kSageProbe == 0;
static constexpr bool kProbeConstP = kSageProbe >= 2;
static constexpr bool kProbeNoLoad = kSageProbe == 5;
// Without the softmax/convert consumer, S accumulates across K blocks and is
// sunk into O after the loop so every QK MMA stays live.
// Experiment: issue all K-scale and V-scale loads at the top of each K block
// into dedicated registers (instead of inside the D loop / after QK).
#ifndef SAGE_V2_EARLY_SCALE
#define SAGE_V2_EARLY_SCALE 0
#endif
static constexpr bool kEarlyScale = SAGE_V2_EARLY_SCALE != 0;
// Experiment: software-pipeline K one block ahead. Each D tile of K gets its
// own fragment; block K+1's K tiles are loaded during block K's PV (after the
// V tile whose registers they replace has been consumed).
#ifndef SAGE_V2_K_AHEAD
#define SAGE_V2_K_AHEAD 4
#endif
// 1/2/3: unrolled pairs (only every other block preloaded).
// 4: raw loop-carried K. K lives in uint SSA vectors written by inline
//    lsc_load_block2d asm, so every block's K is loaded during the previous
//    block's PV (D tile d after V tile d) without a CuTe fragment across the
//    back edge.
static constexpr bool kKAhead = SAGE_V2_K_AHEAD != 0 && SAGE_V2_K_AHEAD != 4;
static constexpr bool kKRaw = SAGE_V2_K_AHEAD == 4;
// Debug: QK through the direct-BDPAS path, B taken from tSrK storage.
#ifndef SAGE_V2_DIRECT_QK
#define SAGE_V2_DIRECT_QK 0
#endif
static constexpr bool kDirectQK = SAGE_V2_DIRECT_QK != 0;
static constexpr bool kDirectRawLoad = SAGE_V2_DIRECT_QK == 2;
// Raw K-ahead: number of D tiles carried across blocks (the rest load at QK time).
#ifndef SAGE_V2_KRAW_AHEAD_D
#define SAGE_V2_KRAW_AHEAD_D 99
#endif
// Raw K-ahead: number of load atoms per D tile carried across blocks; the
// remaining atoms load at QK time from the same payload position.
#ifndef SAGE_V2_KRAW_AHEAD_ATOMS
#define SAGE_V2_KRAW_AHEAD_ATOMS 4
#endif
static constexpr bool kProbeAccS = kSageProbe == 2 || kSageProbe == 3 || kSageProbe == 5;
// Fused P: one asm atom per 4 score registers does the scale/max mad straight
// into HF (Schraudolph on the HF exponent field), mov.sat HF->UW (HF bits of
// p), fcvt to E4M3 and the row partial sum in HF. Replaces the FP32 mad,
// FP32 mov.sat, F->HF conversion and FP32 vertical sum.
#ifndef SAGE_V2_FUSED_P
#define SAGE_V2_FUSED_P 0
#endif
// Deferred PV: block n issues PV(n-1) (P carried in tArP) inside the softmax
// basic block, before P(n) is written, so the PV BDPAS chain can overlap the
// softmax ALU work. The first block runs a dummy PV (P = 0, V rewound one
// block -> zero-filled OOB loads); one epilogue PV follows the loop.
#ifndef SAGE_V2_DEFER_PV
#define SAGE_V2_DEFER_PV 0
#endif

// BF16 scores (V3-style): the direct QK BDPAS writes BF16 scores; row max,
// exp (BF16 Schraudolph -> HF bits with 3 mantissa bits) and the E4M3 P
// conversion run at SIMD32 on packed BF16/HF in inline vISA. This is a
// per-call option (V2Options::bf16_scores); the mainloop template parameter
// Bf16Scores selects the compiled variant.

// QK-ahead (BF16S + raw K-ahead only): each step runs
// softmax(k) -> PV(k) -> QK(k+1). 1: rotation only (remaining K atoms loaded
// just before QK); 2: remaining K atoms loaded at step start; 3: all K atoms
// of the next block loaded at step start.
#ifndef SAGE_V2_QK_AHEAD
#define SAGE_V2_QK_AHEAD 1
#endif

namespace sage_ka_detail {
inline constexpr bool kInterleavePVCapable =
    kKRaw && kProbeSoftmax && !SAGE_V2_DEFER_PV && !SAGE_V2_FUSED_P;
// Historical name kept for the launcher's capability plumbing; the per-call
// choice is V2Options::bf16_scores.
inline constexpr bool kInterleavePV = kInterleavePVCapable;

template <class Op> struct bf16_dst_op;
template <int M, class TD, class TA, class TB, class TC>
struct bf16_dst_op<cute::XE_BDPAS_TT<M, TD, TA, TB, TC>> {
  using type = cute::XE_BDPAS_TT<M, cutlass::bfloat16_t, TA, TB, cutlass::bfloat16_t>;
};
template <class T> struct prepared_count;
template <int N, class B> struct prepared_count<cute::Xe2DPreparedPayloads<N, B>> {
  static constexpr int value = N;
};
// Packed V: payloads re-pointed at the packed surface (X in dwords).
template <int NumValDst, int N, class BaseT, class SEngine, class SLayout>
CUTE_DEVICE void pk_prepare(cute::Tensor<SEngine, SLayout> const &src,
                            cute::Xe2DPreparedPayloads<N, BaseT> &payloads, int &idx,
                            long base, int rows) {
  using namespace cute;
  if constexpr (SLayout::rank == 1 && decltype(size(SLayout{}))::value == NumValDst) {
#ifdef __SYCL_DEVICE_ONLY__
    using XMode = decltype(BaseT::get_x_mode());
    using YMode = decltype(BaseT::get_y_mode());
    auto coord = *src.data();
    int32_t x = get<XMode::value>(coord);  // d (bytes)
    int32_t y = get<YMode::value>(coord);  // key
    payloads.payloads[idx] = __builtin_IB_subgroup_createBlock2DAddressPayload(
        base, 127, rows - 1, 127, x / 4, y, 16, 32, 1);
#endif
    ++idx;
  } else if constexpr (SLayout::rank > 1) {
    constexpr int R = SLayout::rank;
    auto src_v = group_modes<1, R>(src);
    auto src_null = nullspace(layout<1>(src_v));
    auto src_n = zipped_divide(src_v, make_tile(shape<0>(src_v), src_null));
    auto src_c = src_n(make_coord(_, Int<0>{}), make_coord(Int<0>{}, _));
    constexpr int Rest = decltype(size<1>(src_c))::value;
    CUTE_UNROLL
    for (int i = 0; i < Rest; ++i)
      pk_prepare<NumValDst>(src_c(_, i), payloads, idx, base, rows);
  } else {
    pk_prepare<NumValDst>(tensor<0>(src), payloads, idx, base, rows);
  }
}
template <int NumValDst, int N, class BaseT, class DEngine, class DLayout>
CUTE_DEVICE void pk_copy(cute::Tensor<DEngine, DLayout> &dst,
                         cute::Xe2DPreparedPayloads<N, BaseT> const &payloads,
                         int &idx) {
  using namespace cute;
  if constexpr (DLayout::rank == 1 && decltype(size(DLayout{}))::value == NumValDst) {
#ifdef __SYCL_DEVICE_ONLY__
    using ValT = int_byte_t<bits_to_bytes(BaseT::ValBits)>;
    auto *p = const_cast<ValT *>(recast_ptr<ValT>(raw_pointer_cast(dst.data())));
    auto &dv = *reinterpret_cast<intel::storage_vector_t<ValT, 16 * 32 * 32 / intel::sg_size> *>(p);
    asm volatile("lsc_load_block2d.ugm.ca.ca.uc (M1, 1)  %0:d32.1x16x32nn flat[%1+(0,0)]"
                 : "=rw"(dv)
                 : "rw.u"(payloads.payloads[idx]));
#endif
    ++idx;
  } else if constexpr (DLayout::rank > 1) {
    constexpr int R = DLayout::rank;
    auto dst_v = group_modes<1, R>(dst);
    auto dst_null = nullspace(layout<1>(dst_v));
    auto dst_n = zipped_divide(dst_v, make_tile(shape<0>(dst_v), dst_null));
    auto dst_c = dst_n(make_coord(_, Int<0>{}), make_coord(Int<0>{}, _));
    constexpr int Rest = decltype(size<1>(dst_c))::value;
    CUTE_UNROLL
    for (int i = 0; i < Rest; ++i) {
      auto d_i = dst_c(_, i);
      pk_copy<NumValDst>(d_i, payloads, idx);
    }
  } else {
    auto d_sub = tensor<0>(dst);
    pk_copy<NumValDst>(d_sub, payloads, idx);
  }
}
template <int N, class BaseT, class Engine, class Layout>
CUTE_DEVICE void pk_copy_v(cute::Xe2DPreparedPayloads<N, BaseT> const &prepared,
                           cute::Tensor<Engine, Layout> &tensor) {
  constexpr int NumValDst = decltype(cute::size<1>(typename BaseT::Traits::DstLayout{}))::value / BaseT::ValBits;
  int idx = 0;
  pk_copy<NumValDst>(tensor, prepared, idx);
}
template <class TiledCopy, int N, class BaseT, class Engine, class Layout>
CUTE_DEVICE void pk_prepare_v(TiledCopy const &,
                              cute::Xe2DPreparedPayloads<N, BaseT> &prepared,
                              cute::Tensor<Engine, Layout> const &coords,
                              long base, int rows) {
  constexpr int NumValDst = decltype(cute::size<1>(typename BaseT::Traits::DstLayout{}))::value / BaseT::ValBits;
  int idx = 0;
  pk_prepare<NumValDst>(coords, prepared, idx, base, rows);
}
}  // namespace sage_ka_detail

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
          class TensorK_cache_,
          class TensorV_cache_,
          class TiledCopyQ_ = void,   // Optional TiledCopy for loading Q
          class TiledCopyK_ = void,   // Optional TiledCopy for loading K
          class TiledCopyV_ = void,   // Optional TiledCopy for loading V
          class TiledCopyK_cache_ = void,
          class TiledCopyV_cache_ = void,   // Optional TiledCopy for loading V_cache
          bool FullStack_ = true,           // MSUM row sums + K-scale ahead (full stack)
          bool Bf16Scores_ = false>         // BF16 QK scores + SIMD32 softmax
struct SageMXFwdMainloop {
  // The full stack (MSUM row sums, K-scale ahead) is a win on power-limited
  // parts; XMX-throughput-limited parts run the pre-MSUM body instead. The
  // launcher picks the body from the SAGE_V2_STEP8_BODY tuning knob.
  static constexpr bool kFullStack = FullStack_;
  static constexpr bool kBf16Scores = Bf16Scores_;
  static_assert(cutlass::detail::dependent_false<DispatchPolicy_>, "Could not find a mainloop specialization.");
};

/////////////////////////////////////////////////////////////////////////////////////////////////

template <int Stages,
          bool CausalMask_, bool BlockScale_, bool F8kvF16mma_, bool PerTensorScale_, bool PagedKV_,
          class TiledMMAQK_, class TiledMMAPV_, int VTiles_,
          class TensorQ_, class TensorK_, class TensorV_,
          class TensorScaleQ_, class TensorScaleK_, class TensorScaleV_,
          class TensorK_cache_, class TensorV_cache_,
          class TiledCopyQ_, class TiledCopyK_, class TiledCopyV_,
          class TiledCopyK_cache_, class TiledCopyV_cache_, bool FullStack_,
          bool Bf16Scores_>
struct SageMXFwdMainloop<XeDefault<Stages>, CausalMask_, BlockScale_, F8kvF16mma_,
                         PerTensorScale_, PagedKV_, TiledMMAQK_, TiledMMAPV_, VTiles_,
                         TensorQ_, TensorK_, TensorV_,
                         TensorScaleQ_, TensorScaleK_, TensorScaleV_,
                         TensorK_cache_, TensorV_cache_,
                         TiledCopyQ_, TiledCopyK_, TiledCopyV_,
                         TiledCopyK_cache_, TiledCopyV_cache_, FullStack_,
                         Bf16Scores_> {
  // The full stack (MSUM row sums, K-scale ahead) is a win on power-limited
  // parts; XMX-throughput-limited parts run the pre-MSUM body instead. The
  // launcher picks the body from the SAGE_V2_STEP8_BODY tuning knob.
  static constexpr bool kFullStack = FullStack_;
  static constexpr bool kBf16Scores = Bf16Scores_;
  //
  // Type Aliases
  //
  using TiledMMAQK = TiledMMAQK_;
  using TiledMMAPV = TiledMMAPV_;
  using TileShapeQK = decltype(TiledMMAQK{}.tile_mnk());
  using TileShapePV = decltype(TiledMMAPV{}.tile_mnk());
  static constexpr int VTiles = VTiles_;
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
  using TiledCopyQ = conditional_t<is_void_v<TiledCopyQ_>, decltype(make_block_2d_copy_A(TiledMMAQK{}, TensorQ2D{})), TiledCopyQ_>;
  using TiledCopyK = conditional_t<is_void_v<TiledCopyK_>, decltype(make_block_2d_copy_B(TiledMMAQK{}, TensorK2D{})), TiledCopyK_>;
  using TiledCopyV = conditional_t<is_void_v<TiledCopyV_>, decltype(make_block_2d_copy_B(TiledMMAPV{}, TensorV2D{})), TiledCopyV_>;
  static constexpr bool BlockScale = BlockScale_;
  static constexpr bool F8kvF16mma = F8kvF16mma_;
  static constexpr bool PerTensorScale = PerTensorScale_;
  // Native block-scaled (BDPAS) path = BlockScale without the fp16-register-dequant variant.
  static constexpr bool HardwareBlockScale = BlockScale && !F8kvF16mma;
  // Legacy alias so the existing body references keep their meaning (deepklox always
  // instantiates F8kvF16mma=false, so HardwareBlockScale == BlockScale here).
  static constexpr bool UseScale = HardwareBlockScale;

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
  // Indexed by key (mode 1); required by broadcast<1>.
  using FragSCol = decltype(reduce<0>(FragS{}, sycl::plus<void>{}));
  using FragSPartialRow =
      decltype(reduce<1, ReduceMode::Vertical>(FragS{}, sycl::plus<void>{}));
  using ElementS = typename TiledMMAQK::ValTypeD;

  using SingleFragA = FragC<TiledMMAPV>;                          // (atom val,q',v')
  using FragA = expand_sg_fragment_t<SingleFragA, 1, VTiles>;     // (atom val,q',v',VV)
  using FragARow = decltype(reduce<1>(FragA{}, sycl::plus<void>{}));
  using ElementA = typename TiledMMAPV::ValTypeD;

  static constexpr bool CausalMask = CausalMask_;
  // deepklox never uses a KV cache: upstream dropped the CachedKV template bool and
  // drives cache only through PagedKV + the runtime seq_len_kv_cache. This constant
  // keeps the (always-dead) cache branches below compiling until they are removed.
  static constexpr bool CachedKV = false;
  static constexpr bool PagedKV = PagedKV_;

  static constexpr int BLK_Q = get<0>(TileShapeQK{});
  static constexpr int BLK_K = get<1>(TileShapeQK{});
  static constexpr int BLK_QK_D = get<2>(TileShapeQK{});

  static constexpr int BLK_P = get<0>(TileShapePV{});
  static constexpr int BLK_V = get<1>(TileShapePV{});
  static constexpr int BLK_PV_D = get<2>(TileShapePV{});

  static_assert((VTiles * BLK_V) % BLK_QK_D == 0,
                "Head size (VTiles * PV N-tile) must be divisible by the QK K-tile");
  static constexpr int DTiles = VTiles * BLK_V / BLK_QK_D;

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
  using ElementScaleP = cute::conditional_t<UseScale, ElementScaleV, DefScaleType>;

  // User-facing arguments
  struct Arguments {
    ElementS const scale;
    int const* ptr_page_table = nullptr;
    int page_size = 0;
    int const* num_pages_per_seq = nullptr;
    // Dummy P-scale buffer (UE8M0 ones), same layout/strides as scaleV. Carried here
    // because upstream XeFMHAFwdKernel::KernelArguments no longer has scaleP/dScaleP.
    ElementScaleV const* scaleP = nullptr;
  };

  // Kernel-facing parameters
  using Params = Arguments;

  // SLM data
  struct SharedStorage {};

  Params params;
  FragARow tS_true;

  //
  // Methods
  //

  SageMXFwdMainloop(Params const& params_, SharedStorage&) : params(params_) {}

  static constexpr
  Params to_underlying_arguments(Arguments const &args, void * /* workspace */) {
    constexpr double kLog2e = 1.4426950408889634074;            // log_2(e)
    ElementS val = args.scale * static_cast<ElementS>(kLog2e);
    return Params{val, args.ptr_page_table, args.page_size, args.num_pages_per_seq,
                  args.scaleP};
  }

  CUTLASS_HOST_DEVICE static
  bool can_implement(Arguments const&) {
    return true;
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

  template <bool DisableKVPrefetch = false, bool DisableVPrefetch = false,
            bool InterleavePV = false, bool PackedK = false, bool PackedV = false,
            typename QVCoord>
  CUTLASS_DEVICE void operator()(
      TensorQ2D const &Q_2D,   // (q,d)
      TensorK2D const &K_2D,   // (k,d)
      TensorV2D const &V_2D,   // (d,k)
      FragA &tArA,             // Output accumulator (q,v)
      FragARow &tA_max,        // Softmax row-wise max accumulator
      FragSPartialRow &tA_sum, // Softmax row-wise partial sum (per-lane)
      QVCoord blk_qv,          // WG tile indices: (Q,V)
      int blk_k0,              // K block range: [K0,K1)
      int blk_k1,
      int total_blk,   // Total # of K blocks
      int prefetch_k1, // WG-wide K-block bound for prefetch
      int thr_id, int seq_len, int seq_len_kv_cache, int l_coord,
      int full_tile_offset, int discard_seq_coord,
      int q_pos_base = 0, // Tile-row offset of this block (unused by SA MX)
      int gqa_fusion_q_per_head = 0,
      TensorK_cache2D const &K_cache_2D = TensorK_cache2D{},
      TensorV_cache2D const &V_cache_2D = TensorV_cache2D{},
      float scale_k = 1.0f, float scale_v = 1.0f, float scale_q = 1.0f,
      TensorScaleQ2D const &scaleQ = TensorScaleQ2D{},
      TensorScaleK2D const &scaleK = TensorScaleK2D{},
      TensorScaleV2D const &scaleV = TensorScaleV2D{},
      TensorScaleV2D const &scaleP =
          TensorScaleV2D{}, // layout only; P uses implicit unit scale
      TensorScaleK2D const &scaleK_cache = TensorScaleK2D{},
      TensorScaleV2D const &scaleV_cache = TensorScaleV2D{},
      bool compute_sg_active = true) {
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
    auto tile_shape_k = make_shape(get<1>(TileShapeQK{}), get<2>(TileShapeQK{}) * C<DTiles>{});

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
    Tensor gK_prefetch = local_tile(cK, tile_shape_k, make_coord(_,0));                              // (k,d,K)
    Tensor gV       = local_tile(cV, tile_shape_v,  make_coord(get<1>(blk_qv),_));                    // (v,k,K)
    Tensor gV_split = local_tile(gV, TileShapePV{}, make_coord(_,_,0),            Step<X,_1,_1>{});   // (v,k,VV,K)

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
    // Deferred PV ping-pong partner of tArP.
    auto tArP2 = thr_mma_pv.partition_sg_fragment_A(cP);

    auto tVrV = thr_copy_v.partition_sg_fragment_D(gV_split(_,_,0,0));
    auto tArV = thr_mma_pv.partition_sg_fragment_B(gV_split(_,_,0,0));

    /* Create TiledCopy objects for prefetches */
    constexpr int RegularKVPrefetchSGs = cute::bit_floor(static_cast<unsigned>(SGPerWG::value));
    constexpr int RegularKVPrefetchThreads = RegularKVPrefetchSGs * intel::sg_size;
    constexpr bool kAllSGsPrefetch = (RegularKVPrefetchSGs == static_cast<int>(SGPerWG::value));
    int const prefetch_thr_id = kAllSGsPrefetch ? thr_id : (thr_id < RegularKVPrefetchThreads ? thr_id : 0);
    auto prefetch_k = make_block_2d_prefetch<RegularKVPrefetchSGs>(tile_shape_k, K_2D);
    auto prefetch_v = make_block_2d_prefetch<RegularKVPrefetchSGs>(tile_shape_v, V_2D);
    auto prefetch_k_cache = make_block_2d_prefetch(copy_k_cache);
    auto prefetch_v_cache = make_block_2d_prefetch(copy_v_cache);

    /* Partition global tensors for prefetch */
    auto pKgK = prefetch_k.get_slice(prefetch_thr_id).partition_S(gK_prefetch);
    auto pVgV = prefetch_v.get_slice(prefetch_thr_id).partition_S(gV);
    auto pKgK_cache = prefetch_k_cache.get_slice(thr_id).partition_S(gK_cache);
    auto pVgV_cache = prefetch_v_cache.get_slice(thr_id).partition_S(gV_cache_split);
    const auto subgroup_id = thr_id / intel::sg_size;
    bool const prefetch_sg_active = kAllSGsPrefetch || (subgroup_id < RegularKVPrefetchSGs);

    using ScaleCopyQK = void;
    using ScaleCopyPV = void;
    auto scale_context_qk = [&]() {
      if constexpr (UseScale) {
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
      if constexpr (UseScale) {
        using ScalePCopy =
            decltype(cutlass::gemm::collective::make_scaled_copy<
                     ScaleCopyPV, ElementScaleP, SG_P, SG_PV_D, GROUP_K>(
                scaleP, 0, 0, blk_k1));
        using ScalePBlockShape = typename cute::remove_cvref_t<decltype(get<0>(
            std::declval<ScalePCopy &>()))>::BlockShape;
        auto scale_copy_V = cutlass::gemm::collective::make_scaled_copy<ScaleCopyPV, ElementScaleV, SG_V, SG_PV_D, GROUP_K>(
                                                      scaleV, 0, 0, blk_k1);
        auto scale_prefetch_V = cutlass::gemm::collective::make_scaled_prefetch<decltype(get<0>(scale_copy_V)), SG_V, SG_PV_D, GROUP_K>(
                                                      get<0>(scale_copy_V), 0, l_coord, blk_k1);
        auto scale_offsets_pv = cutlass::gemm::collective::make_scaled_offsets<
            decltype(size<1>(tArP.shape()))::value,
            decltype(size<1>(tArV.shape()))::value,
            decltype(size<2>(tArV.shape()))::value, MMA_PV_D, GROUP_K,
            ScalePBlockShape,
            typename cute::remove_cvref_t<decltype(get<0>(
                scale_copy_V))>::BlockShape>();
        return cute::make_tuple(scale_copy_V, scale_prefetch_V,
                                scale_offsets_pv);
      } else {
        return cute::tuple<>{};
      }
    }();

    // ------
    // Kernel
    // ------

    /* Initialization steps for first block: Q/K prefetch, O init */
    int kblocks_cache = ceil_div(seq_len_kv_cache, get<1>(TileShapeQK{}));
    constexpr int kv_stride = get<1>(TileShapeQK{});

    if (blk_k0 == 0) {
      clear(tArA);
      fill(tA_max, cutlass::platform::numeric_limits<ElementA>::lowest());
      fill(tS_true, cutlass::platform::numeric_limits<ElementA>::lowest());
      clear(tA_sum);
    }
    float sum_floor = 0.f;
    // MSUM: dpas B = ones in column 0 (lane 0), fp8 E4M3 1.0 = 0x38.
    [[maybe_unused]] intel::vector_t<uint32_t, 8> ones_b;
    {
      uint32_t const ob = sycl::ext::oneapi::this_work_item::get_sub_group().get_local_linear_id() == 0 ? 0x38383838u : 0u;
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < 8; j++) ones_b[j] = ob;
    }
    if constexpr (kProbeConstP) {
      using ElemP = typename decltype(tArP)::value_type;
      // Lane-varying + runtime-dependent so IGC keeps P resident in GRF
      // instead of re-broadcasting a uniform constant every iteration.
      const int lane = int(get_sub_group().get_local_id()[0]);
      const float base = 0.0625f + float(blk_k1 & 1) * 0.0078125f;
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < tArP.size(); i++)
        tArP(i) = ElemP(base * float(1 + ((lane + i) & 3)));
    }
    if constexpr (kProbeAccS) clear(tSrS);

    /* Normalization denominator reduction shape: the per-lane vertical
       partial sums are carried in tA_sum and horizontally reduced in the
       epilogue. */
    constexpr int kSumSize = decltype(tA_sum.size())::value;
    constexpr bool kSumDivVT = (kSumSize % VTiles == 0);
    constexpr int kSumPerVT = kSumDivVT ? (kSumSize / VTiles) : 0;

    /* Preload + reorder Q once; reused across all K iterations. */
    CUTLASS_PRAGMA_UNROLL
    for (int D = 0; D < DTiles; D++) {
      copy(copy_q, tQgQ(_,_,_,D), tQrQ);
      reorder(tQrQ, tSrQ_arr[D]);
    }

    /* 2D block descriptors for the K/V load + prefetch pipelines: the payloads
       are stepped by one KV tile per iteration instead of recomputing the
       addresses from the coordinate tensors. The deltas are logical tile
       coordinates; the copy traits map them onto the 2D block X/Y axes. */
    auto k_seq_delta = [](auto n) { return make_coord(n, _0{}); };
    auto v_seq_delta = [](auto n) { return make_coord(_0{}, n); };

    using PreparedK_t = decltype(prepare_payloads(copy_k, tKgK(_,_,_,0,0)));
    using PreparedV_t = decltype(prepare_payloads(copy_v, tVgV(_,_,_,0,0)));
    std::array<PreparedK_t, DTiles> prepared_k;
    std::array<PreparedV_t, VTiles> prepared_v;
    CUTLASS_PRAGMA_UNROLL
    for (int D = 0; D < DTiles; D++) {
      prepared_k[D] = prepare_payloads(copy_k, tKgK(_,_,_,0,D));
    }
    CUTLASS_PRAGMA_UNROLL
    for (int VV = 0; VV < VTiles; VV++) {
      prepared_v[VV] = prepare_payloads(copy_v, tVgV(_,_,_,VV,0));
    }
    auto prepared_pk = prepare_payloads(prefetch_k, pKgK(_,_,_,0));
    auto prepared_pv = prepare_payloads(prefetch_v, pVgV(_,_,_,0));

    // Packed V: the host repacks each head as [S64][32] dwords, so a plain
    // d32 16x32 block load returns the same register image as the d8 4x16x32
    // VNNI load, with 4 messages instead of VNNI's strided reads.
    constexpr bool kVPack = PackedV && !CachedKV && !kProbeNoLoad &&
                            VTiles == 2 && !FP4Input && UseScale;
    auto copy_v_tile = [&](int vv) {
      if constexpr (kVPack) sage_ka_detail::pk_copy_v(prepared_v[vv], tVrV);
      else copy(copy_v, prepared_v[vv], tVrV);
    };
    if constexpr (kVPack) {
      using VOp = typename xe2d_copy_base_t<TiledCopyV>::CopyOp;
      static_assert(cute::is_same_v<VOp, cute::XE_LOAD_2D_VNNI<8, 32, 64, 16>>,
                    "packed V expects the d8 4x16x32 VNNI V load");
      long const vbase = (long)raw_pointer_cast(V_2D.data());
      int const vrows = (int(shape<1>(V_2D)) + 63) / 64 * 64;
      CUTLASS_PRAGMA_UNROLL
      for (int VV = 0; VV < VTiles; VV++)
        sage_ka_detail::pk_prepare_v(copy_v, prepared_v[VV], tVgV(_,_,_,VV,0),
                                     vbase, vrows);
    }

    static_assert(!PackedK || (DTiles == 1 && BLK_QK_D == 128 && BLK_K == 64 &&
                               kKRaw && !CachedKV && !kProbeNoLoad));
    // Each dword row holds four channels across the padded sequence axis.
    int *packed_load[4] = {};
    int *packed_prefetch = nullptr;
    if constexpr (PackedK) {
#ifdef __SYCL_DEVICE_ONLY__
      int const keys = int(shape<0>(K_2D));
      int const pitch = ((keys + 15) & ~15) * 4;
      long const base = (long)raw_pointer_cast(K_2D.data());
      CUTLASS_PRAGMA_UNROLL
      for (int n = 0; n < 4; ++n) {
        packed_load[n] = __builtin_IB_subgroup_createBlock2DAddressPayload(
            base, keys * 4 - 1, 31, pitch - 1, 16 * n, 0, 16, 32, 1);
      }
      int const sg = int(subgroup_id) % 32;
      packed_prefetch = __builtin_IB_subgroup_createBlock2DAddressPayload(
          base, keys * 4 - 1, 31, pitch - 1, 64 * (sg % 4), 4 * (sg / 4), 64, 4,
          1);
#endif
    }
    auto advance_k = [&](int d, int keys) {
      if constexpr (PackedK) {
#ifdef __SYCL_DEVICE_ONLY__
        CUTLASS_PRAGMA_UNROLL
        for (int n = 0; n < 4; ++n)
          __builtin_IB_subgroup_addBlock2DAddressPayloadBlockX(packed_load[n],
                                                               keys);
#endif
      } else {
        prepared_k[d] += k_seq_delta(keys);
      }
    };
    auto advance_k_prefetch = [&](int keys) {
      if constexpr (PackedK) {
#ifdef __SYCL_DEVICE_ONLY__
        __builtin_IB_subgroup_addBlock2DAddressPayloadBlockX(packed_prefetch,
                                                             keys * 4);
#endif
      } else {
        prepared_pk += k_seq_delta(keys);
      }
    };
    auto prefetch_k_tile = [&] {
      if constexpr (PackedK) {
#ifdef __SYCL_DEVICE_ONLY__
        asm volatile("lsc_load_block2d.ugm.ca.ca (M1, 1) %%null:d8.64x4nn "
                     "flat[%0+(0,0)]" ::"rw.u"(packed_prefetch));
#endif
      } else {
        prefetch(prefetch_k, prepared_pk);
      }
    };

    using PreparedK_cache_t = decltype(prepare_payloads(copy_k_cache, tKgK_cache(_,_,_,0,0)));
    using PreparedV_cache_t = decltype(prepare_payloads(copy_v_cache, tVgV_cache(_,_,_,0,0)));
    std::array<PreparedK_cache_t, DTiles> prepared_k_cache;
    std::array<PreparedV_cache_t, VTiles> prepared_v_cache;
    if constexpr (CachedKV && !PagedKV) {
      CUTLASS_PRAGMA_UNROLL
      for (int D = 0; D < DTiles; D++) {
        prepared_k_cache[D] = prepare_payloads(copy_k_cache, tKgK_cache(_,_,_,0,D));
      }
      CUTLASS_PRAGMA_UNROLL
      for (int VV = 0; VV < VTiles; VV++) {
        prepared_v_cache[VV] = prepare_payloads(copy_v_cache, tVgV_cache(_,_,_,VV,0));
      }
      if (blk_k0 > 0) {
        int const delta = blk_k0 * kv_stride;
        CUTLASS_PRAGMA_UNROLL
        for (int D = 0; D < DTiles; D++) prepared_k_cache[D] += k_seq_delta(delta);
        CUTLASS_PRAGMA_UNROLL
        for (int VV = 0; VV < VTiles; VV++) prepared_v_cache[VV] += v_seq_delta(delta);
      }
    }

    int const k_start = (blk_k0 > kblocks_cache ? blk_k0 : kblocks_cache) - kblocks_cache;
    if (k_start > 0) {
      int const delta = k_start * kv_stride;
      CUTLASS_PRAGMA_UNROLL
      for (int D = 0; D < DTiles; D++)
        advance_k(D, delta);
      CUTLASS_PRAGMA_UNROLL
      for (int VV = 0; VV < VTiles; VV++) prepared_v[VV] += v_seq_delta(delta);
      if (prefetch_sg_active) {
        advance_k_prefetch(delta);
        prepared_pv += v_seq_delta(delta);
      }
    }

    constexpr bool kDefer = SAGE_V2_DEFER_PV != 0;
    static_assert(!kDefer || (!CachedKV && !kKAhead && !kProbeNoLoad &&
                              UseScale && !FP4Input && VTiles == 2),
                  "SAGE_V2_DEFER_PV: only the plain MXFP8 new-KV path");
    if constexpr (kDefer) {
      CUTLASS_PRAGMA_UNROLL
      for (int VV = 0; VV < VTiles; VV++) prepared_v[VV] += v_seq_delta(-kv_stride);
      clear(tArP);
      clear(tArP2);
    }

    constexpr bool kKAheadActive = kKAhead && !CachedKV && !kProbeNoLoad;
    // Loop-carried K is kept in copy-fragment form (one per D tile) and
    // reordered into the MMA fragment at its use, as in the non-ahead path.
    std::array<decltype(tKrK), DTiles> tKrK_next;
    auto load_k_next = [&](int D) {
      copy(copy_k, prepared_k[D], tKrK_next[D]);
      advance_k(D, kv_stride);
    };

    constexpr bool kKRawActive = kKRaw && !CachedKV && !kProbeNoLoad;
    // The raw-K register/payload mapping below is derived from the D128 copy atom
    // (tKrK tiles y by 64 and x by 16). Other head dims build a different copy
    // fragment, so they keep the generic load-at-QK path.
    constexpr bool kRawTileOK = (BLK_QK_D == 128 && DTiles == 1);
    constexpr bool kRawLoadOK =
        (kKRaw || kDirectRawLoad) && !CachedKV && !kProbeNoLoad && kRawTileOK;
    using KCopyBase = xe2d_copy_base_t<TiledCopyK>;
    using KCopyOp = typename KCopyBase::CopyOp;
    constexpr int kKAtoms = sage_ka_detail::prepared_count<PreparedK_t>::value;
    constexpr int kKVecU = int(sizeof(typename decltype(tKrK)::engine_type)) / kKAtoms / 4;
    // Same element type as CuTe's load atom (int8 per lane): an i32-typed view
    // of the same GRFs has a different per-lane layout and forces IGC into
    // stride-4 byte shuffles.
    using KVec = intel::storage_vector_t<int8_t, kKVecU * 32>;
    // kraw[D][atom]: next block's K, carried across the back edge as SSA vectors.
    using PackedKVec = intel::storage_vector_t<int8_t, 2 * kKVecU * 32>;
    using RawKVec = std::conditional_t<PackedK, PackedKVec, KVec>;
    static_assert(!PackedK || kKAtoms == 8);
    RawKVec kraw[DTiles][PackedK ? kKAtoms / 2 : kKAtoms];
    // Atoms [lo, hi) of D tile D at the current payload position (no advance).
    auto load_k_atoms = [&](int D, int lo, int hi) {
      if constexpr (kRawLoadOK) {
        static_assert(KCopyOp::Transposing && KCopyOp::CopyBits == 32,
                      "raw K path expects the d32 transposed block load");
        static_assert(kKVecU * 4 * intel::sg_size * 8 ==
                          KCopyOp::CopyBits * KCopyOp::AtomWidth * KCopyOp::AtomHeight,
                      "raw K vector must hold exactly one load atom");
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < kKAtoms; i++) {
          if (i < lo || i >= hi) continue;
#ifdef __SYCL_DEVICE_ONLY__
          if constexpr (PackedK) {
            if (i % 2 == 0) {
              asm volatile("lsc_load_block2d.ugm.ca.ca.uc (M1, 1) "
                           "%0:d32.1x16x32nn flat[%1+(0,0)]"
                           : "=rw"(kraw[D][i / 2])
                           : "rw.u"(packed_load[i / 2]), "rw"(thr_id));
            }
          } else {
            // %5 (thr_id) is unused by the instruction; as a lane-varying input
            // it keeps IGC from classifying the result as subgroup-uniform.
            asm volatile("lsc_load_block2d.ugm.ca.ca.uc (M1, 1)  "
                         "%0:d%2.%3x%4tn flat[%1+(0,0)]"
                         : "=rw"(kraw[D][i])
                         : "rw.u"(prepared_k[D].payloads[i]),
                           "P"(KCopyOp::CopyBits), "P"(KCopyOp::AtomWidth),
                           "P"(KCopyOp::AtomHeight), "rw"(thr_id));
          }
#endif
        }
      }
    };
    constexpr int kKAheadAtoms = SAGE_V2_KRAW_AHEAD_ATOMS < kKAtoms ? SAGE_V2_KRAW_AHEAD_ATOMS : kKAtoms;
    constexpr bool kKPartial = kKAheadAtoms < kKAtoms;
    // K-scale ahead: the next block's K scale is loaded together with its
    // leading K atoms (during the previous PV) instead of right before QK.
    constexpr bool kKscA = UseScale && kKRawActive && kKPartial &&
                           !kEarlyScale && !kDefer && !CachedKV && !kProbeNoLoad &&
                           kFullStack;
    auto load_k_raw = [&](int D) {
      if constexpr (kRawLoadOK) {
        load_k_atoms(D, 0, kKAtoms);
        advance_k(D, kv_stride);
      }
    };
    auto ksc_proto = [&]() {
      if constexpr (UseScale) return get<2>(get<1>(scale_context_qk));
      else return 0;
    }();
    [[maybe_unused]] decltype(ksc_proto) ksc_next[DTiles];
    [[maybe_unused]] auto ksc_load = [&](int Kn) {
      if constexpr (kKscA) {
        auto& tcs = get<0>(get<1>(scale_context_qk));
        auto it = get<1>(get<1>(scale_context_qk));
        it.data().coord_ = {Kn * BLK_K + (subgroup_id % ATOM_K) * SG_K, 0,
                            l_coord};
        CUTLASS_PRAGMA_UNROLL
        for (int D = 0; D < DTiles; D++)
          copy(tcs, it(_, _, _, D), ksc_next[D]);
      }
    };

    /* Upfront K/V prefetch for the new-KV segment. */
    if constexpr (!DisableKVPrefetch) {
      if (prefetch_k1 > kblocks_cache && prefetch_sg_active) {
        CUTLASS_PRAGMA_UNROLL
        for (int K = 0; K < Stages; K++) {
          prefetch_k_tile();
          advance_k_prefetch(kv_stride);
        }
        if constexpr (!DisableVPrefetch) {
          CUTLASS_PRAGMA_UNROLL
          for (int K = 0; K < Stages; K++) {
            prefetch(prefetch_v, prepared_pv);
            prepared_pv += v_seq_delta(kv_stride);
          }
        }
      }
    }
    if constexpr (CachedKV) {
      for (int D = 0; D < size<4>(pKgK_cache); D++) {
        CUTLASS_PRAGMA_UNROLL
        for (int K = 0; K < Stages; K++) {
          int logical_k = blk_k0 + K;
          if (logical_k < kblocks_cache) {
            if constexpr (PagedKV) {
              prefetch(prefetch_k_cache,
                       pKgK_cache(_,_,_,get_physical_k_tile(logical_k, l_coord, seq_len_kv_cache),D));
            } else {
              prefetch(prefetch_k_cache, pKgK_cache(_,_,_,logical_k,D));
            }
          }
        }
      }
    }

    auto prefetch_next_regular_kv = [&]() {
      if constexpr (!DisableVPrefetch) {
        prefetch(prefetch_v, prepared_pv);
        prepared_pv += v_seq_delta(kv_stride);
      }
      prefetch_k_tile();
      advance_k_prefetch(kv_stride);
    };

    if (!compute_sg_active) {
      if constexpr (!DisableKVPrefetch) {
        for (int K = blk_k0; K < prefetch_k1; K++) {
#if defined(__SYCL_DEVICE_ONLY__)
          barrier_arrive(ScopeWorkgroup);
#endif
          if (prefetch_sg_active) {
            prefetch_next_regular_kv();
          }
#if defined(__SYCL_DEVICE_ONLY__)
          barrier_wait(ScopeWorkgroup);
#endif
        }
      }
      return;
    }

    if constexpr (UseScale) {
      const int q_coord = get<0>(blk_qv) * BLK_Q + (subgroup_id / ATOM_K)  * SG_Q;
      auto& tiled_prefetch_scaleQ = get<0>(get<2>(scale_context_qk));
      auto  prefetch_iter_scaleQ = get<1>(get<2>(scale_context_qk));
      auto& tiled_prefetch_scaleK = get<0>(get<3>(scale_context_qk));
      auto  prefetch_iter_scaleK = get<1>(get<3>(scale_context_qk));
      prefetch_iter_scaleQ.data().coord_ = {q_coord, 0, l_coord};
      for (int D = 0; D < DTiles; D++) {
        prefetch(tiled_prefetch_scaleQ, prefetch_iter_scaleQ(_, _, _, D));
      }

      for (int K = 0; K < Stages; K++) {
        const int k_coord = K * BLK_K + (subgroup_id % ATOM_K)  * SG_K;
        prefetch_iter_scaleK.data().coord_ = {k_coord, 0, l_coord};
        for (int D = 0; D < DTiles; D++) {
          prefetch(tiled_prefetch_scaleK, prefetch_iter_scaleK(_, _, _, D));
        }
      }
    }

    /* scaleQ only depends on (q_coord, l_coord, D), so hoist it out of the K
       loop the same way Q itself is hoisted. */
    auto scaleQ_arr_ctx = [&]() {
      if constexpr (UseScale) {
        using FragScaleQ_t = cute::remove_cvref_t<decltype(get<2>(get<0>(scale_context_qk)))>;
        std::array<FragScaleQ_t, DTiles> arr{};
        auto& tiled_copy_scaleQ = get<0>(get<0>(scale_context_qk));
        auto  copy_iter_scaleQ = get<1>(get<0>(scale_context_qk));
        const int q_coord_sc = get<0>(blk_qv) * BLK_Q + (subgroup_id / ATOM_K) * SG_Q;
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

    constexpr int kAtomsPerD = decltype(get<2>(TileShapeQK{}))::value
                             / decltype(get<2>(typename TiledMMAQK::AtomShape_MNK{}))::value;

    // Matches upstream's is_any_of_v<ElementQ, e4m3, e5m2> gate: P and V share
    // the same quantized operand format on this path.
    constexpr bool preload_v = cute::is_any_of_v<ElementQ, cutlass::float_e4m3_t, cutlass::float_e5m2_t>;
    constexpr bool preload_second_v =
        preload_v && UseScale && !FP4Input && VTiles == 2;

    auto load_v_scales_at = [&](int Kv) {
      if constexpr (UseScale && !FP4Input) {
        auto &scale_copy_V = get<0>(scale_context_pv);
        auto copy_iter_scaleV = get<1>(scale_copy_V);
        using FragmentScaleV =
            cute::remove_cvref_t<decltype(get<2>(scale_copy_V))>;
        std::array<FragmentScaleV, VTiles> fragments;
        CUTLASS_PRAGMA_UNROLL
        for (int VV = 0; VV < VTiles; ++VV) {
          const int v_coord = get<1>(blk_qv) * VTiles * BLK_V + VV * BLK_V +
                              (subgroup_id % ATOM_V) * SG_V;
          copy_iter_scaleV.data().coord_ = {v_coord, 0, l_coord};
          copy(get<0>(scale_copy_V), copy_iter_scaleV(_, _, _, Kv),
               fragments[VV]);
        }
        return fragments;
      } else {
        return cute::tuple<>{};
      }
    };

    // Deferred PV: A += P(tArP) * V for the next not-yet-loaded V block.
    auto defer_pv = [&](auto &v_scale_fragments, auto &v1, bool loaded, auto &P) {
      if constexpr (kDefer) {
        if (!loaded) {
          copy_v_tile(0);
          prepared_v[0] += v_seq_delta(kv_stride);
          reorder(tVrV, tArV);
          copy_v_tile(1);
          prepared_v[1] += v_seq_delta(kv_stride);
          reorder(tVrV, v1);
        }
        auto [gemm_p_offsets, gemm_v_offsets, gemm_pk_offsets,
              gemm_vk_offsets] = get<2>(scale_context_pv);
        CUTLASS_PRAGMA_UNROLL
        for (int VV = 0; VV < VTiles; VV++) {
          auto &fragment_scaleV = v_scale_fragments[VV];
          using scaleVSize = decltype(size(fragment_scaleV));
          Tensor scaleP_view = make_tensor<XeBdpasNullScale>(
              make_layout(Shape<_1, decltype(size<1>(tArP.shape())), _1>{},
                          Stride<_0, _0, _0>{}));
          Tensor scaleV_view = make_tensor(recast<intel::vector_t<ElementScaleV, scaleVSize::value>>(fragment_scaleV).data(),
                                           make_layout(Shape<_1, decltype(size<1>(tArV.shape())), _1>{}, Stride<_1, _0, _0>{}));
          auto zipped_p = make_zip_tensor(P, scaleP_view, gemm_p_offsets, gemm_pk_offsets);
          auto &v_fragment = (VV == 0) ? tArV : v1;
          auto zipped_v = make_zip_tensor(v_fragment, scaleV_view,
                                          gemm_v_offsets, gemm_vk_offsets);
          if constexpr (kProbeDoPV) cute::gemm(mma_pv, zipped_p, zipped_v, tArA(_,_,_,VV));
        }
      }
    };

    /* Main loop body */
    intel::vector_t<uint16_t, 8> sbf_q[8];
    auto mainloop_body = [&](auto cached_k, auto is_last_block, int K,
                             auto& copy_k_cur, auto& copy_v_cur,
                             auto& prefetch_v_cur, auto& tKgK_cur,
                             auto& tVgV_cur, auto& pVgV_cur,
                             auto ka_role, auto pp) {
      // K-ahead role: 0 normal, 1 load the next block's K during PV,
      // 2 consume K preloaded by the preceding role-1 block.
      // Roles 5/6: QK-ahead first block, otherwise roles 3/4.
      constexpr int kKARoleReq = decltype(ka_role)::value >= 5 ? decltype(ka_role)::value - 2 : decltype(ka_role)::value;
      // Unsupported tiles ignore the raw/role schedule: role 0 loads K at QK time.
      constexpr int kKARole = kRawTileOK ? kKARoleReq : 0;
      constexpr bool kQAFirst = decltype(ka_role)::value >= 5;
      // Deferred PV ping-pong: write P into P_wr, PV(n-1) reads P_rd, so the
      // P conversion never waits on the in-flight PV reading its operand.
      constexpr int kPP = decltype(pp)::value;
      auto &P_wr = [&]() -> auto & { if constexpr (kPP) return tArP2; else return tArP; }();
      auto &P_rd = [&]() -> auto & { if constexpr (kPP) return tArP; else return tArP2; }();
#if defined(__SYCL_DEVICE_ONLY__)
      /* Split barrier to keep threads together; causal K-block counts are
         subgroup-divergent, so only sync within the subgroup then. */
      // GRF-resident K/V: each subgroup owns its operands, so a workgroup-wide
      // barrier is not required. Subgroup scope lets the resident subgroups
      // drift and overlap softmax with MMA.
      constexpr auto barrier_scope = ScopeSubgroup;
      barrier_arrive(barrier_scope);
#endif
      constexpr bool is_cache = decltype(cached_k)::value;
      constexpr bool IsLastBlock = decltype(is_last_block)::value;

      int k_idx;
      if constexpr (is_cache) {
        k_idx = K;
        if constexpr (PagedKV) {
          k_idx = get_physical_k_tile(K, l_coord, seq_len_kv_cache);
        }
      } else {
        k_idx = K - kblocks_cache;
      }

      /* Load+reorder V[vv] into its fragment; shared by the preload_v pipeline
         (issued ahead of the softmax) and the non-preload in-loop path below.
       */
      auto load_v = [&](int vv, auto &v_fragment) {
        if constexpr (is_cache) {
          if constexpr (!PagedKV) {
            copy(copy_v_cache, prepared_v_cache[vv], tVrV);
            prepared_v_cache[vv] += v_seq_delta(kv_stride);
          } else {
            copy(copy_v_cur, tVgV_cur(_,_,_,vv,k_idx), tVrV);
          }
        } else {
          copy_v_tile(vv);
          if (!kProbeNoLoad) prepared_v[vv] += v_seq_delta(kv_stride);
        }
        reorder(tVrV, v_fragment);
      };

      auto load_v_scales = [&]() {
        // Deferred PV consumes the previous block's V (first block: dummy).
        return load_v_scales_at(kDefer ? (K != blk_k0 ? K - 1 : K) : K);
      };
      auto v_scales_early = [&]() {
        if constexpr (kEarlyScale) {
          return load_v_scales();
        } else {
          return cute::tuple<>{};
        }
      }();
      auto k_scales_early = [&]() {
        if constexpr (UseScale && kEarlyScale) {
          using FragScaleK_t =
              cute::remove_cvref_t<decltype(get<2>(get<1>(scale_context_qk)))>;
          std::array<FragScaleK_t, DTiles> arr;
          auto &tiled_copy_scaleK = get<0>(get<1>(scale_context_qk));
          auto copy_iter_scaleK = get<1>(get<1>(scale_context_qk));
          copy_iter_scaleK.data().coord_ = {
              K * BLK_K + (subgroup_id % ATOM_K) * SG_K, 0, l_coord};
          CUTLASS_PRAGMA_UNROLL
          for (int D = 0; D < DTiles; D++) {
            copy(tiled_copy_scaleK, copy_iter_scaleK(_, _, _, D), arr[D]);
          }
          return arr;
        } else {
          return cute::tuple<>{};
        }
      }();

      // Deferred PV: V(n-1) and its scales are independent of this block's
      // QK, so issue them first to overlap the K load latency.
      auto defer_v1 = thr_mma_pv.partition_sg_fragment_B(gV_split(_, _, 0, 0));
      auto defer_vs = [&]() {
        if constexpr (kDefer) {
          auto f = load_v_scales();
          load_v(0, tArV);
          return f;
        } else {
          return cute::tuple<>{};
        }
      }();

      /* V prefetch for a later iteration */
      if constexpr (!is_cache && !DisableKVPrefetch && !DisableVPrefetch) {
        if (prefetch_sg_active) {
          prefetch(prefetch_v, prepared_pv);
          prepared_pv += v_seq_delta(kv_stride);
        }
      }

      /* GEMM 1: S = K * Q */
      constexpr bool kBf16 = Bf16Scores_ && kProbeSoftmax && !kDefer && !SAGE_V2_FUSED_P &&
                             kProbeDoQK && !CausalMask && (kKARole >= 3 || kDirectQK) &&
                             decltype(cute::size<0>(tSrS.layout()))::value == 8 &&
                             decltype(cute::size<1>(tSrS.layout()))::value == 2 &&
                             decltype(cute::size<2>(tSrS.layout()))::value == 4 &&
                             decltype(tSrS.layout()(Int<0>{}, Int<1>{}, Int<0>{}))::value == 8 &&
                             decltype(tSrS.layout()(Int<0>{}, Int<0>{}, Int<1>{}))::value == 16 &&
                             decltype(tSrS.layout()(Int<1>{}, Int<0>{}, Int<0>{}))::value == 1;
      constexpr bool kQA = kBf16 && SAGE_V2_QK_AHEAD != 0 && kKPartial && !kEarlyScale && !is_cache;
      intel::vector_t<uint16_t, 8> sbf_l[8];
      intel::vector_t<uint16_t, 8> (&sbf)[8] = kQA ? sbf_q : sbf_l;
      auto qk_issue = [&](int Kq, auto rest_c) {
      CUTLASS_PRAGMA_UNROLL
      for (int D = 0; D < DTiles; D++) {
        // Raw K-ahead: the MMA reads K straight from kraw[D] (loaded during
        // the previous PV) through a view with tSrK's layout; no copy into
        // tKrK/tSrK. Relies on tKrK == tSrK (identity reorder) and on atom i
        // occupying bytes [i*64, i*64+64) per lane.
        auto&& tSrK_d = [&]() -> decltype(auto) {
          if constexpr (kKARole >= 3) {
            using ET = typename decltype(tSrK)::value_type;
            return make_tensor(make_rmem_ptr(reinterpret_cast<ET*>(&kraw[D][0])), tSrK.layout());
          } else {
            return (tSrK);
          }
        }();
        if constexpr (kKARole == 2) {
          // K for this block was loaded during the previous block's PV.
          reorder(tKrK_next[D], tSrK);
        } else if constexpr (kKARole >= 3) {
          if constexpr (kKPartial) { if constexpr (!decltype(rest_c)::value) load_k_atoms(D, kKAheadAtoms, kKAtoms); }
          else if (D >= SAGE_V2_KRAW_AHEAD_D) load_k_raw(D);
        } else if constexpr (is_cache) {
          if constexpr (!PagedKV) {
            copy(copy_k_cache, prepared_k_cache[D], tKrK);
            prepared_k_cache[D] += k_seq_delta(kv_stride);
          } else {
            copy(copy_k_cur, tKgK_cur(_,_,_,k_idx,D), tKrK);
          }
        } else if constexpr (kDirectRawLoad && !CachedKV) {
          load_k_raw(D);
        } else {
          copy(copy_k, prepared_k[D], tKrK);
          if (!kProbeNoLoad)
            advance_k(D, kv_stride);
        }
        if constexpr (kKARole != 2 && kKARole < 3) reorder(tKrK, tSrK);

        if constexpr (UseScale) {
          if constexpr (sizeof_bits_v<ElementQ> <= 8) {
            static_assert(SG_QK_D >= 32, "Intel Xe blockscaled MMA requires SG_QK_D to be at least 32.");
            static_assert(SG_PV_D >= 32, "Intel Xe blockscaled MMA requires SG_PV_D to be at least 32.");
          }

          static_assert(SG_Q == SG_P && SG_K == SG_PV_D && BLK_P == BLK_Q);

          const int k_coord = Kq * BLK_K + (subgroup_id % ATOM_K)  * SG_K;

          auto& tiled_copy_scaleK = get<0>(get<1>(scale_context_qk));
          auto  copy_iter_scaleK = get<1>(get<1>(scale_context_qk));
          auto  fragment_scaleK_local = get<2>(get<1>(scale_context_qk));
          auto &fragment_scaleK = [&]() -> auto & {
            if constexpr (kEarlyScale) {
              return k_scales_early[D];
            } else if constexpr (kKscA && kKARole >= 3) {
              return ksc_next[D];
            } else {
              return fragment_scaleK_local;
            }
          }();
          auto [gemm_qm_offsets, gemm_kn_offsets, gemm_qk_offsets, gemm_kk_offsets] = get<4>(scale_context_qk);

          auto& fragment_scaleQ_d = scaleQ_arr_ctx[D];
          using scaleQSize = decltype(size(fragment_scaleQ_d));
          using scaleKSize = decltype(size(fragment_scaleK));

          Tensor scaleQ_view = make_tensor(recast<intel::vector_t<ElementScaleQ, scaleQSize::value>>(fragment_scaleQ_d).data(),
                                           make_layout(Shape<_1, decltype(size<1>(tSrQ.shape())), _1>{}, Stride<_1, _0, _0>{}));
          Tensor scaleK_view = make_tensor(recast<intel::vector_t<ElementScaleK, scaleKSize::value>>(fragment_scaleK).data(),
                                           make_layout(Shape<_1, decltype(size<1>(tSrK.shape())), _1>{}, Stride<_1, _0, _0>{}));

          auto zipped_q = make_zip_tensor(tSrQ_arr[D], scaleQ_view, gemm_qm_offsets, gemm_qk_offsets);
          auto zipped_k = make_zip_tensor(tSrK_d, scaleK_view, gemm_kn_offsets, gemm_kk_offsets);

          copy_iter_scaleK.data().coord_ = {k_coord, 0, l_coord};

          if constexpr (!kEarlyScale && !(kKscA && kKARole >= 3)) {
            copy(tiled_copy_scaleK, copy_iter_scaleK(_, _, _, D), fragment_scaleK);
          }

          if constexpr (kProbeDoQK && (kKARole >= 3 || kDirectQK)) {
            // Raw K-ahead: issue BDPAS directly with the whole 64-byte kraw
            // atom as B plus a static byte offset (VisaOffset alias), so IGC
            // never extracts a 32-byte sub-vector element by element.
            using QKOp = typename remove_cvref_t<decltype(mma_qk)>::Atom::MMA_Op;
            using RegA = typename remove_extent<typename QKOp::ARegisters>::type;
            using RegD = typename remove_extent<typename QKOp::DRegisters>::type;
            using KET = typename decltype(tSrK)::value_type;
            static_assert(sizeof(KET) == 1, "raw K path expects 1-byte K elements");
            constexpr int kAtomBytes = int(sizeof(KVec));
            constexpr int NM = decltype(size<1>(tSrS.layout()))::value;
            constexpr int NN = decltype(size<2>(tSrS.layout()))::value;
            constexpr int NK = decltype(size<2>(tSrK.layout()))::value;
            Tensor tSrS_v = make_tensor(tSrS.data(), tSrS.layout());
            // In packed K, each load covers every depth step for one key group.
            cute::for_each(make_int_sequence<NK * NN>{}, [&](auto j) {
              constexpr auto k = Int<PackedK ? int(j) % NK : int(j) / NN>{};
              constexpr auto n = Int<PackedK ? int(j) / NK : int(j) % NN>{};
              // B operand (n,k) is 32 contiguous bytes in both tSrK and the
              // load-order (tKrK) fragment, at different offsets (reorder is
              // not an identity): tKrK atoms tile y by 64 (two k-steps) and x
              // by 16 (one n), so (n,k) -> 64n + 64*NN*(k/2) + 32*(k%2).
              constexpr bool kFromRaw = kKARole >= 3 || kDirectRawLoad;
              constexpr int offS =
                  decltype(tSrK.layout()(Int<0>{}, n, k))::value;
              constexpr int offK =
                  64 * int(n) + 64 * NN * (int(k) / 2) + 32 * (int(k) % 2);
              constexpr int off = kFromRaw ? offK : offS;
              if constexpr (kFromRaw) {
                // Every byte of the B operand must hold the same (x,y) element
                // in both.
                auto tv_at = [](auto const &tv, auto v) {
                  if constexpr (decltype(rank(tv))::value == 3)
                    return tv(Int<0>{}, v, Int<0>{});
                  else
                    return tv(Int<0>{}, v);
                };
                cute::for_each(make_int_sequence<32>{}, [&](auto i) {
                  using CS =
                      decltype(tv_at(tSrK.tv_layout(), Int<offS + int(i)>{}));
                  using CK =
                      decltype(tv_at(tKrK.tv_layout(), Int<offK + int(i)>{}));
                  static_assert(std::is_same_v<CS, CK>,
                                "raw K B-operand offset mismatch");
                  // tv_layout is indexed by value index; require register
                  // offset == value index.
                  static_assert(
                      decltype(tSrK.layout()(Int<offS + int(i)>{}))::value ==
                      offS + int(i));
                  static_assert(
                      decltype(tKrK.layout()(Int<offK + int(i)>{}))::value ==
                      offK + int(i));
                });
              }
              auto uk = unzip_tensor(zipped_k(_, n, k));
              auto &sfb = get<1>(uk)[0];
              uint16_t sfb_off = get<2>(uk)[0] + get<3>(uk)[0];
              CUTLASS_PRAGMA_UNROLL
              for (int m = 0; m < NM; m++) {
                auto uq = unzip_tensor(zipped_q(_, m, k));
                auto &sfa = get<1>(uq)[0];
                uint16_t sfa_off = get<2>(uq)[0] + get<3>(uq)[0];
                RegA const &a = recast<RegA>(get<0>(uq))[0];
                constexpr int boff = PackedK ? 32 * int(k) : off % kAtomBytes;
                auto const &b = [&]() -> auto const & {
                  if constexpr (PackedK)
                    return kraw[D][int(n)];
                  else if constexpr (kFromRaw)
                    return kraw[D][off / kAtomBytes];
                  else
                    return reinterpret_cast<KVec const *>(
                        &tSrK(0))[off / kAtomBytes];
                }();
                if constexpr (kBf16) {
                  using QKOpB =
                      typename sage_ka_detail::bf16_dst_op<QKOp>::type;
                  using RegDB = typename QKOpB::DVector;
                  static_assert(NM == 2 && NN == 4,
                                "BF16 scores expect 16 x 64 per subgroup");
                  static_assert(
                      decltype(tSrS.layout()(Int<0>{}, Int<0>{}, n))::value ==
                              16 * int(n) &&
                          decltype(tSrS.layout()(Int<0>{}, Int<1>{},
                                                 n))::value ==
                              8 + 16 * int(n) &&
                          decltype(tSrS.layout()(Int<1>{}, Int<0>{},
                                                 n))::value == 1 + 16 * int(n),
                      "BF16 scores expect value index e + 8m + 16n");
                  RegDB &d = reinterpret_cast<RegDB &>(sbf[m + NM * int(n)]);
                  if (D == 0 && k == 0) {
                    QKOpB::template fma<boff>(d, a, b, sfa, sfb, sfa_off,
                                              sfb_off);
                  } else {
                    QKOpB::template fma<boff>(d, a, b, d, sfa, sfb, sfa_off,
                                              sfb_off);
                  }
                  continue;
                }
                RegD &d = recast<RegD>(tSrS_v(_, m, n))[0];
                if (D == 0 && k == 0 && !kProbeAccS) {
                  QKOp::template fma<boff>(d, a, b, sfa, sfb, sfa_off, sfb_off);
                } else {
                  QKOp::template fma<boff>(d, a, b, d, sfa, sfb, sfa_off,
                                           sfb_off);
                }
              }
            });
          } else if constexpr (kProbeDoQK) {
          if (D == 0 && !kProbeAccS) {
            cute::gemm(mma_qk.without_acc(), zipped_q, zipped_k, tSrS);
          } else {
            cute::gemm(mma_qk, zipped_q, zipped_k, tSrS);
          }
          }
        } else {
          if constexpr (F8kvF16mma) {
            dequantize(tSrK_d, scale_k);
          }
          auto const& tSrQ_d = tSrQ_arr[D];
          if (D == 0) {
            cute::gemm(mma_qk.without_acc(), tSrQ_d(_, _, 0), tSrK_d(_, _, 0), tSrS);
            CUTLASS_PRAGMA_UNROLL
            for (int k = 1; k < kAtomsPerD; k++) {
              cute::gemm(mma_qk, tSrQ_d(_, _, k), tSrK_d(_, _, k), tSrS);
            }
          } else {
            cute::gemm(mma_qk, tSrQ_d, tSrK_d, tSrS);
          }
        }
      }
      };
      if constexpr (!kQA || kQAFirst) qk_issue(K, std::false_type{});
      if constexpr (kQA && SAGE_V2_QK_AHEAD >= 2 && kKARole == 3) {
        // Next block's K: all its registers are free once QK(K) has issued.
        CUTLASS_PRAGMA_UNROLL
        for (int D = 0; D < DTiles; D++) {
          advance_k(D, kv_stride);
          load_k_atoms(D, SAGE_V2_QK_AHEAD == 3 ? 0 : kKAheadAtoms, kKAtoms);
        }
      }

      /* K prefetch for a later iteration */
      if constexpr (!is_cache && !DisableKVPrefetch) {
        if (prefetch_sg_active) {
          prefetch_k_tile();
          advance_k_prefetch(kv_stride);
        }
      }

      /* Cache V prefetch (still on the legacy coordinate path) */
      if constexpr (is_cache) {
        CUTLASS_PRAGMA_UNROLL
        for (int VV = 0; VV < VTiles; VV++) {
          prefetch(prefetch_v_cache, pVgV_cache(_,_,_,VV,k_idx));
        }
      }
      // Prefetch V scale
      if constexpr (UseScale) {
        auto &tiled_prefetch_scaleV = get<0>(get<1>(scale_context_pv));
        auto prefetch_iter_scaleV = get<1>(get<1>(scale_context_pv));
        CUTLASS_PRAGMA_UNROLL
        for (int VV = 0; VV < VTiles; VV++) {
          const int v_coord = get<1>(blk_qv) * VTiles * BLK_V + VV * BLK_V + (subgroup_id % ATOM_V) * SG_V;
          prefetch_iter_scaleV.data().coord_ = {v_coord, 0, l_coord};
          prefetch(tiled_prefetch_scaleV, prefetch_iter_scaleV(_, _, _, K - kblocks_cache));
        }
      }
      /* Causal masking - only in non-cache mode; only possible on this
         invocation's last K tile, so IsLastBlock compiles it out elsewhere. */
      if constexpr (!is_cache && CausalMask && IsLastBlock) {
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
      /* k masking for remainder tiles (cache and new); only possible on this
         invocation's last K tile of each segment, so IsLastBlock compiles it
         out elsewhere for the new-KV segment. */
      if constexpr (IsLastBlock || is_cache) {
        int seq_len_new = seq_len - seq_len_kv_cache;
        bool check_remainder_k = (seq_len_new % get<1>(TileShapeQK{}) != 0);
        bool check_remainder_k_cache = CachedKV && (seq_len_kv_cache % get<1>(TileShapeQK{}) != 0);
        bool has_remainder = is_cache
            ? (check_remainder_k_cache && K == kblocks_cache - 1)
            : (check_remainder_k && K == total_blk - 1);
        if (has_remainder) {
          int seq_bound = is_cache ? seq_len_kv_cache : seq_len_new;
          FragSCol k_rem_mask;
          // Use logical tile index to compute k_val, so the mask is correct even
          // when PagedKV is enabled (k_idx is physical in that case).
          int logical_k_tile = is_cache ? K : (K - kblocks_cache);
          int k_val = get<0>(tKgK_cur(0,0,0,logical_k_tile,0));
          int k = k_val + get_sub_group().get_local_id()[0];
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < k_rem_mask.size(); i++, k += intel::sg_size) {
            k_rem_mask(i) = (k < seq_bound) ? ElementS(sycl::nan(0u)) : ElementS(-INFINITY);
            if constexpr (kBf16) {
              if (k >= seq_bound) {
                CUTLASS_PRAGMA_UNROLL
                for (int a = 2 * i; a < 2 * i + 2; a++)
                  CUTLASS_PRAGMA_UNROLL
                  for (int e = 0; e < 8; e++) sbf[a][e] = uint16_t(0xFF80);
              }
            }
          }
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < tSrS.size(); i++) {
            tSrS(i) = sycl::fmin(tSrS(i), broadcast<1>(k_rem_mask, tSrS, i));
          }
        }
      }

      // Keep each V tile's scales live across softmax instead of loading
      // them immediately before the dependent PV instructions.
      auto v_scale_fragments = [&]() {
        if constexpr (kDefer) {
          return cute::tuple<>{};
        } else if constexpr (kEarlyScale) {
          return v_scales_early;
        } else {
          return load_v_scales();
        }
      }();

      // Preload V[0] here so its load+reorder latency hides behind the
      // softmax passes below (independent of V).
      if constexpr (preload_v && !kDefer) {
        load_v(0, tArV);
      }
      if constexpr (kDefer) load_v(1, defer_v1);

      /* Apply softmax and scaling (tA rescaling fused into GEMM2 VTile loop) */
      uint16_t bf_da = 0, bf_rm = 0;
      auto [rescale, subgroup_needs_rescale] = [&]() {
        if constexpr (kBf16) {
          return softmax_bf16(sbf, tA_max, bf_da, bf_rm);
        } else if constexpr (kProbeSoftmax) {
          return softmax(tSrS, tA_max);
        } else {
          FragSRow r;
          fill(r, ElementS(1));
          return cute::make_tuple(r, uint32_t(0));
        }
      }();
      bool const rescale_A = kProbeSoftmax && (K != blk_k0) && subgroup_needs_rescale;
      // The 2^-8 floor exists only in the BF16 exp: bf16_p_base() produces it and
      // needs the per-block bookkeeping, while MSUM folds the correction into its
      // dpas row sum. The FP32 softmax path has no such floor.
      if constexpr (kProbeSoftmax && kBf16 && !kFullStack)
        sum_floor = sum_floor * rescale(0) + 0.00390625f;
      auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();

      /* Normalization denominator: per-lane vertical sum of the exponentiated
         scores, kept in FP32 so it tracks the exact softmax denominator rather
         than the E4M3 quantization applied to the PV operand. */
      auto tS_partial_sum = [&]() {
        if constexpr (kBf16) {
          decltype(reduce<1, ReduceMode::Vertical>(tSrS, sycl::plus<void>{})) ps;
          if constexpr (kFullStack) {
            // MSUM keeps the denominator in tA_sum: bf16_p_msum accumulates the
            // E4M3 P row sums with four XMX dpas, so rescale the running sum first.
            if (subgroup_needs_rescale) {
              CUTLASS_PRAGMA_UNROLL
              for (int i = 0; i < kSumSize; i++)
                tA_sum(i) *= group_broadcast(sg, rescale(0), i);
            }
            bf16_p_msum<InterleavePV && !is_cache && !IsLastBlock>(
                tSrS, tArP, sbf, bf_rm, bf_da,
                cutlass::bfloat16_t(params.scale * 0.03125f).raw(), tA_sum,
                ones_b);
          } else {
            // sku4: step-8 behaviour, the vertical partial sum comes back in ps
            // and the generic tA_sum update below applies the rescale.
            bf16_p_base<InterleavePV && !is_cache && !IsLastBlock>(
                tSrS, tArP, sbf, bf_rm, bf_da,
                cutlass::bfloat16_t(params.scale * 0.03125f).raw(), ps);
          }
          return ps;
        } else if constexpr (kProbeSoftmax && SAGE_V2_FUSED_P) {
          decltype(reduce<1, ReduceMode::Vertical>(tSrS, sycl::plus<void>{})) ps;
          FragSRow nb;
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < nb.size(); i++)
            nb(i) = ElementS(1002774440.0f) - tA_max(i) * ElementS(67108864.0f);
          fused_p(tSrS, tArP, nb, params.scale * ElementS(67108864.0f), ps);
          return ps;
        } else if constexpr (kProbeSoftmax) {
          return reduce<1, ReduceMode::Vertical>(tSrS, sycl::plus<void>{});
        } else {
          decltype(reduce<1, ReduceMode::Vertical>(tSrS, sycl::plus<void>{})) z;
          clear(z);
          return z;
        }
      }();
      if constexpr (kDefer) {
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < kSumSize; i++) {
          tA_sum(i) =
              tA_sum(i) * group_broadcast(sg, rescale(0), i) + tS_partial_sum(i);
        }
        defer_pv(defer_vs, defer_v1, true, P_rd);
        // Raw K-ahead: V registers are free once PV issues; the next block's K
        // load then overlaps the remaining softmax / P conversion ALU.
        if constexpr (kKARole == 3 && kKPartial) {
          CUTLASS_PRAGMA_UNROLL
          for (int D = 0; D < DTiles; D++) {
            advance_k(D, kv_stride);
            load_k_atoms(D, 0, kKAheadAtoms);
          }
        } else if constexpr (kKARole == 3) {
          CUTLASS_PRAGMA_UNROLL
          for (int D = 0; D < DTiles; D++) {
            if (D < SAGE_V2_KRAW_AHEAD_D) load_k_raw(D);
          }
        }
        if constexpr (!kProbeConstP) reorder(tSrS, P_wr);
        if (rescale_A) {
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < tArA.size(); i++)
            tArA(i) *= broadcast<0>(rescale, tArA, i);
        }
      } else {
      if constexpr (!kSumDivVT && kProbeSoftmax && (!kBf16 || !kFullStack)) {
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < kSumSize; i++) {
          tA_sum(i) =
              tA_sum(i) * group_broadcast(sg, rescale(0), i) + tS_partial_sum(i);
        }
      }

      /* Convert P to the GEMM2 A operand. */
      if constexpr (!kProbeConstP && !kBf16 && !(kProbeSoftmax && SAGE_V2_FUSED_P)) reorder(tSrS, tArP);

      // K-ahead variant 2: issue the next block's K before this block's PV.
      if constexpr (kKARole == 1 && SAGE_V2_K_AHEAD == 2) {
        CUTLASS_PRAGMA_UNROLL
        for (int D = 0; D < DTiles; D++) load_k_next(D);
      }

      // Delay the second tile until score conversion has released its
      // temporaries, then overlap its loads with the denominator and PV[0].
      auto second_v_fragment = [&]() {
        if constexpr (preload_second_v) {
          auto fragment =
              thr_mma_pv.partition_sg_fragment_B(gV_split(_, _, 0, 0));
          load_v(1, fragment);
          return fragment;
        } else {
          return cute::tuple<>{};
        }
      }();

      /* GEMM 2: A += P * V, split in v dimension.
        tArA rescaling is fused to per-VTile */
      CUTLASS_PRAGMA_UNROLL
      for (int VV = 0; VV < VTiles; VV++) {
        if constexpr (!preload_v) {
          load_v(VV, tArV);
        }
        if (rescale_A) {
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < tArA.size() / VTiles; i++)
            tArA(_,_,_,VV)(i) *= broadcast<0>(rescale, tArA, i);
        }
        if constexpr (kSumDivVT && kProbeSoftmax && (!kBf16 || !kFullStack)) {
          CUTLASS_PRAGMA_UNROLL
          for (int j = 0; j < kSumPerVT; j++) {
            int const i = VV * kSumPerVT + j;
            tA_sum(i) =
                tA_sum(i) * group_broadcast(sg, rescale(0), i) + tS_partial_sum(i);
          }
        }
        if constexpr (UseScale && !FP4Input) {
          auto &fragment_scaleV = v_scale_fragments[VV];
          auto [gemm_p_offsets, gemm_v_offsets, gemm_pk_offsets,
                gemm_vk_offsets] = get<2>(scale_context_pv);

          using scaleVSize = decltype(size(fragment_scaleV));

          // A tag, not a numeric scale tensor: the atom emits a null SFA
          // operand, preserving the unit hardware scale without loading it.
          Tensor scaleP_view = make_tensor<XeBdpasNullScale>(
              make_layout(Shape<_1, decltype(size<1>(tArP.shape())), _1>{},
                          Stride<_0, _0, _0>{}));
          Tensor scaleV_view = make_tensor(recast<intel::vector_t<ElementScaleV, scaleVSize::value>>(fragment_scaleV).data(),
                                           make_layout(Shape<_1, decltype(size<1>(tArV.shape())), _1>{}, Stride<_1, _0, _0>{}));

          auto zipped_p = make_zip_tensor(tArP, scaleP_view, gemm_p_offsets, gemm_pk_offsets);
          auto &v_fragment = [&]() -> auto & {
            if constexpr (preload_second_v) {
              if (VV == 1) {
                return second_v_fragment;
              }
            }
            return tArV;
          }();
          auto zipped_v = make_zip_tensor(v_fragment, scaleV_view,
                                          gemm_v_offsets, gemm_vk_offsets);

          if constexpr (kProbeDoPV) cute::gemm(mma_pv, zipped_p, zipped_v, tArA(_,_,_,VV));
        } else {
          if constexpr (F8kvF16mma) {
            dequantize(tArV, scale_v);
          }
          cute::gemm(mma_pv, tArP, tArV, tArA(_,_,_,VV));
        }

        // K-ahead: V tile VV is consumed; refill its share of registers with
        // the next block's K D tiles.
        if constexpr (kKARole == 1 && SAGE_V2_K_AHEAD == 1) {
          CUTLASS_PRAGMA_UNROLL
          for (int D = VV * DTiles / VTiles; D < (VV + 1) * DTiles / VTiles; D++) {
            load_k_next(D);
          }
        }
        // Variant 3: all next-block K D tiles right after the first V tile.
        if constexpr (kKARole == 1 && SAGE_V2_K_AHEAD == 3) {
          if (VV == 0) {
            CUTLASS_PRAGMA_UNROLL
            for (int D = 0; D < DTiles; D++) load_k_next(D);
          }
        }
        // Raw K-ahead (role 3): refill kraw with the next block's K D tiles.
        if constexpr (kKARole == 3 && kKPartial) {
          // Partial: all D tiles' leading atoms right after the first V tile.
          if (VV == 0 && !(kQA && SAGE_V2_QK_AHEAD == 3)) {
            CUTLASS_PRAGMA_UNROLL
            for (int D = 0; D < DTiles; D++) {
              // QK-ahead 2 already advanced the payload at step start.
              if constexpr (!(kQA && SAGE_V2_QK_AHEAD == 2))
                advance_k(D, kv_stride);
              load_k_atoms(D, 0, kKAheadAtoms);
            }
            ksc_load(K + 1);
          }
        } else if constexpr (kKARole == 3) {
          CUTLASS_PRAGMA_UNROLL
          for (int D = VV * DTiles / VTiles; D < (VV + 1) * DTiles / VTiles; D++) {
            if (D < SAGE_V2_KRAW_AHEAD_D) load_k_raw(D);
          }
        }

        // Pipeline: load the next VTile's V while this VTile's GEMM2 DPAS
        // chain is still in flight, instead of loading it up front serially.
        if constexpr (preload_v && !preload_second_v) {
          if (VV + 1 < VTiles) {
            load_v(VV + 1, tArV);
          }
        }
      }

      } // !kDefer

      // QK-ahead: next block's QK follows this block's PV on the XMX pipe.
      if constexpr (kQA && kKARole == 3) qk_issue(K + 1, std::bool_constant<SAGE_V2_QK_AHEAD >= 2>{});

      /* Cache K prefetch (still on the legacy coordinate path) */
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
      if constexpr (UseScale) {
        auto& tiled_prefetch_scaleK = get<0>(get<3>(scale_context_qk));
        auto  prefetch_iter_scaleK = get<1>(get<3>(scale_context_qk));
        const int k_coord_next = (K_next-kblocks_cache) * BLK_K + (subgroup_id % ATOM_K) * SG_K;
        prefetch_iter_scaleK.data().coord_ = {k_coord_next, 0, l_coord};
        for (int D = 0; D < DTiles; D++) {
          prefetch(tiled_prefetch_scaleK, prefetch_iter_scaleK(_, _, _, D));
        }
      }
#if defined(__SYCL_DEVICE_ONLY__)
      barrier_wait(barrier_scope);
#endif
    };

    /* Main loop, blocked in k. The new-KV loop peels its last iteration so the
       causal/remainder masking (IsLastBlock) is compiled out everywhere else. */
    if constexpr (CachedKV) {
      for (int K = blk_k0; K < kblocks_cache; K++) {
        mainloop_body(std::bool_constant<true>{}, std::bool_constant<false>{}, K,
                      copy_k_cache, copy_v_cache,
                      prefetch_v_cache, tKgK_cache,
                      tVgV_cache, pVgV_cache, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
      }
    }

    int defer_last_p = 0;
    {
      int const new_start = (blk_k0 > kblocks_cache ? blk_k0 : kblocks_cache);
      int K = new_start;
      if constexpr (kKAheadActive) {
        // Unrolled pairs: block K preloads block K+1's K inside the same
        // source iteration, so no K fragment is carried across the back edge.
        for (; K + 2 < blk_k1; K += 2) {
          mainloop_body(std::bool_constant<false>{}, std::bool_constant<false>{}, K,
                        copy_k, copy_v, prefetch_v, tKgK, tVgV, pVgV,
                        std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
          mainloop_body(std::bool_constant<false>{}, std::bool_constant<false>{}, K + 1,
                        copy_k, copy_v, prefetch_v, tKgK, tVgV, pVgV,
                        std::integral_constant<int, 2>{}, std::integral_constant<int, 0>{});
        }
      }
      if constexpr (kDefer) {
        constexpr int kMid = kKRawActive ? 3 : 0;
        constexpr int kLast = kKRawActive ? 4 : 0;
        if constexpr (kKRawActive) {
          if (K < blk_k1) {
            CUTLASS_PRAGMA_UNROLL
            for (int D = 0; D < DTiles; D++) {
              if constexpr (kKPartial) load_k_atoms(D, 0, kKAheadAtoms);
              else if (D < SAGE_V2_KRAW_AHEAD_D) load_k_raw(D);
            }
          }
        }
        auto call = [&](auto last, int Kb, auto role, auto ppc) {
          mainloop_body(std::bool_constant<false>{}, last, Kb,
                        copy_k, copy_v, prefetch_v, tKgK, tVgV, pVgV, role, ppc);
        };
        using I0 = std::integral_constant<int, 0>;
        using I1 = std::integral_constant<int, 1>;
        using RM = std::integral_constant<int, kMid>;
        using RL = std::integral_constant<int, kLast>;
        int nb = 0;
        for (; K + 2 < blk_k1; K += 2, nb += 2) {
          call(std::bool_constant<false>{}, K, RM{}, I0{});
          call(std::bool_constant<false>{}, K + 1, RM{}, I1{});
        }
        if (K + 1 < blk_k1) {
          call(std::bool_constant<false>{}, K, RM{}, I0{});
          K++; nb++;
        }
        if (K < blk_k1) {
          if (nb & 1) call(std::bool_constant<true>{}, K, RL{}, I1{});
          else        call(std::bool_constant<true>{}, K, RL{}, I0{});
          nb++;
        }
        K = blk_k1;
        defer_last_p = (nb - 1) & 1;
      }
      if constexpr (kKRawActive && !kDefer) {
        // Raw K-ahead: prologue loads the first block's K; every block but the
        // last refills kraw with the next block's K during its PV.
        if (K < blk_k1) {
          CUTLASS_PRAGMA_UNROLL
          for (int D = 0; D < DTiles; D++) {
            if constexpr (kKPartial) load_k_atoms(D, 0, kKAheadAtoms);
            else if (D < SAGE_V2_KRAW_AHEAD_D) load_k_raw(D);
          }
          ksc_load(K);
        }
        if constexpr (SAGE_V2_QK_AHEAD != 0) {
          // QK-ahead: the first block issues its own QK (peeled).
          if (K < blk_k1 - 1) {
            mainloop_body(std::bool_constant<false>{}, std::bool_constant<false>{}, K,
                          copy_k, copy_v, prefetch_v, tKgK, tVgV, pVgV,
                          std::integral_constant<int, 5>{}, std::integral_constant<int, 0>{});
            K++;
            for (; K < blk_k1 - 1; K++) {
              mainloop_body(std::bool_constant<false>{}, std::bool_constant<false>{}, K,
                            copy_k, copy_v, prefetch_v, tKgK, tVgV, pVgV,
                            std::integral_constant<int, 3>{}, std::integral_constant<int, 0>{});
            }
            mainloop_body(std::bool_constant<false>{}, std::bool_constant<true>{}, K,
                          copy_k, copy_v, prefetch_v, tKgK, tVgV, pVgV,
                          std::integral_constant<int, 4>{}, std::integral_constant<int, 0>{});
          } else if (K < blk_k1) {
            mainloop_body(std::bool_constant<false>{}, std::bool_constant<true>{}, K,
                          copy_k, copy_v, prefetch_v, tKgK, tVgV, pVgV,
                          std::integral_constant<int, 6>{}, std::integral_constant<int, 0>{});
          }
        } else {
        for (; K < blk_k1 - 1; K++) {
          mainloop_body(std::bool_constant<false>{}, std::bool_constant<false>{}, K,
                        copy_k, copy_v, prefetch_v, tKgK, tVgV, pVgV,
                        std::integral_constant<int, 3>{}, std::integral_constant<int, 0>{});
        }
        if (K < blk_k1) {
          mainloop_body(std::bool_constant<false>{}, std::bool_constant<true>{}, K,
                        copy_k, copy_v, prefetch_v, tKgK, tVgV, pVgV,
                        std::integral_constant<int, 4>{}, std::integral_constant<int, 0>{});
        }
        }
        K = blk_k1;
      }
      for (; K < blk_k1 - 1; K++) {
        mainloop_body(std::bool_constant<false>{}, std::bool_constant<false>{}, K,
                      copy_k, copy_v,
                      prefetch_v, tKgK,
                      tVgV, pVgV, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
      }
      if (K < blk_k1) {
        mainloop_body(std::bool_constant<false>{}, std::bool_constant<true>{}, K,
                      copy_k, copy_v,
                      prefetch_v, tKgK,
                      tVgV, pVgV, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
      }
    }

    if constexpr (kDefer) {
      int const new_start = (blk_k0 > kblocks_cache ? blk_k0 : kblocks_cache);
      if (blk_k1 > new_start) {
        auto f = load_v_scales_at(blk_k1 - 1);
        auto v1 = thr_mma_pv.partition_sg_fragment_B(gV_split(_, _, 0, 0));
        if (defer_last_p) defer_pv(f, v1, false, tArP2);
        else defer_pv(f, v1, false, tArP);
      }
    }

    if constexpr (kProbeAccS) {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < tSrS.size(); i++) tArA(i % tArA.size()) += tSrS(i);
    }
    // Remove the rescaled BF16 exp floor once, rather than from each tile.
    if constexpr (kProbeSoftmax) {
      auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < kSumSize; i++)
        tA_sum(i) -= group_broadcast(sg, sum_floor, i);
    }
    if constexpr (!DisableKVPrefetch) {
      for (int K = blk_k1; K < prefetch_k1; K++) {
#if defined(__SYCL_DEVICE_ONLY__)
        // GRF-resident K/V: each subgroup owns its operands, so a workgroup-wide
      // barrier is not required. Subgroup scope lets the resident subgroups
      // drift and overlap softmax with MMA.
      constexpr auto barrier_scope = ScopeSubgroup;
        barrier_arrive(barrier_scope);
#endif
        if (prefetch_sg_active) {
          prefetch_next_regular_kv();
        }
#if defined(__SYCL_DEVICE_ONLY__)
        barrier_wait(barrier_scope);
#endif
      }
    }
  }

  // Schraudolph exponent-field approximation of 2^x; see
  // common/schraudolph_exp2.hpp.
  CUTE_DEVICE
  static float schraudolph_saturating_bits(float x) {
    return deepklox::exp2_detail::schraudolph_saturating_bits<float>(x);
  }

  // Fused P (SAGE_V2_FUSED_P): tS holds raw scores, nb(r) = 15300.6 - 1024 *
  // max(r) per row, hscale = 1024 * scale. Per reorder atom (4 score registers
  // of one row, same atom/order as Xe_Reorder<UU, float, e4m3>):
  //   y   = hscale * s + nb          (mixed-mode mad straight into HF)
  //   p   = bits(mov.sat y -> UW)    (Schraudolph on the HF exponent field)
  //   P8  = fcvt p                   (E4M3 PV operand)
  //   sum = p0+p2 + p1+p3            (HF adds, FP32 fold)
  template <class TS, class TP, class TNb, class TSum>
  CUTLASS_DEVICE static void
  fused_p(TS& tS, TP& tP, TNb const& nb, float hscale, TSum& psum) {
    using namespace cute;
    using SType = float;
    using DType = typename TP::element_type;
    using _SG = intel::_SGSize;
    using SL0 = decltype(cute::detail::subbyte_sg_tv_swizzle<SType>(project_strides(tS.tv_layout())));
    using DL0 = decltype(cute::detail::subbyte_sg_tv_swizzle<DType>(project_strides(tP.tv_layout())));
    using Impl = decltype(choose_xe_reorder_impl<SType, DType>(SL0{}, DL0{}));
    static_assert(is_same_v<Impl, Xe_Reorder<ReorderKind::UU_Universal, float, cutlass::float_e4m3_t>>,
                  "fused P expects the coalesced UU_Universal float->e4m3 reorder");
    constexpr int values = decltype(size(SL0{}) / size<0>(SL0{}))::value;
    static_assert(values % 4 == 0);
    using RL = decltype(coalesce(composition(right_inverse(DL0{}), SL0{})));
    using VRL = decltype(composition(composition(Layout<Shape<_SG, Int<values>>, Stride<_0, _1>>{}, RL{}),
                                     Layout<Shape<_1, Int<values>>, Stride<_0, _SG>>{}));
    static_assert(cute::detail::CoalescedReorderLayoutSupported<0, 4, values, VRL>::value);
    // Vertical (mode 1) reduction map, as in cute::reduce<1, Vertical>.
    using TVToV = Layout<Shape<_SG, int>, Stride<_0, _1>>;
    constexpr auto tv = TS{}.tv_layout();
    constexpr auto shape = atuple_coshape(tv);
    constexpr auto coord_to_tv = right_inverse(project_strides(tv)).with_shape(shape);
    constexpr auto rcoord_to_tv = make_layout(select<1>(coord_to_tv), remove<1>(coord_to_tv));
    constexpr auto rcoord_to_v = filter(composition(TVToV{}, rcoord_to_tv), Step<_1, _1>{});
    using RV = decltype(rcoord_to_v);
    constexpr int NJ = decltype(size<1>(RV{}))::value;
    static_assert(decltype(size<0>(RV{}))::value == 4, "fused P expects 4 values per row per lane");
    static_assert(NJ * 4 == values);
    constexpr auto TMode = rank(as_arithmetic_tuple(stride<0>(tv))) - 1;
    static_assert(TMode != 0, "row max must be a cross-lane broadcast");
    constexpr auto srcof = [](int d) {
      for (int v = 0; v < values; ++v)
        if (int(VRL{}(v)) == d) return v;
      return -1;
    };
    constexpr auto jof = [](int v) {
      for (int jj = 0; jj < NJ; ++jj)
        for (int ii = 0; ii < 4; ++ii)
          if (int(RV{}(ii, jj)) == v) return jj;
      return -1;
    };
    // Location (chunk*2 + half) of the k-th HF pair of sum group j.
    constexpr auto pairloc = [=](int jt, int k) {
      int n = 0;
      for (int c = 0; c < values / 4; ++c)
        for (int h = 0; h < 2; ++h)
          if (jof(srcof(4 * c + 2 * h)) == jt) { if (n == k) return 2 * c + h; ++n; }
      return -1;
    };
    constexpr int kChunks = values / 4;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS.size(); i++)
      tS(i) = hscale * tS(i) + broadcast<0>(nb, tS, i);
    intel::vector_t<uint32_t, 4> stage[kChunks];
    cute::for_each(make_int_sequence<kChunks>{}, [&](auto C) {
      constexpr int c = decltype(C)::value;
      constexpr int Dst = 4 * c;
      constexpr int s0 = srcof(Dst + 0), s1 = srcof(Dst + 1), s2 = srcof(Dst + 2), s3 = srcof(Dst + 3);
      static_assert(s0 >= 0 && s1 >= 0 && s2 >= 0 && s3 >= 0);
      static_assert(jof(s0) == jof(s1) && jof(s2) == jof(s3), "fused P: each HF pair must be one sum group");
      constexpr int rowA = get<0>(tv(0, s0)), rowB = get<0>(tv(0, s2));
      static_assert(get<0>(tv(0, s1)) == rowA && get<0>(tv(0, s3)) == rowB);
      static_assert(rowA / intel::sg_size == rowB / intel::sg_size);
      auto& dst = reinterpret_cast<intel::uchar4&>(tP(Dst));
      auto& st = stage[c];
      float const& x0 = tS(s0); float const& x1 = tS(s1);
      float const& x2 = tS(s2); float const& x3 = tS(s3);
#if defined(__SYCL_DEVICE_ONLY__)
      asm volatile(
        "{\n"
        ".decl FP_I0 v_type=G type=F num_elts=16 alias=<%2,0>\n"
        ".decl FP_I1 v_type=G type=F num_elts=16 alias=<%3,0>\n"
        ".decl FP_I2 v_type=G type=F num_elts=16 alias=<%4,0>\n"
        ".decl FP_I3 v_type=G type=F num_elts=16 alias=<%5,0>\n"
        ".decl FP_OUT v_type=G type=B num_elts=64 alias=<%0,0>\n"
        ".decl FP_TF v_type=G type=F num_elts=64 alias=<%1,0>\n"
        ".decl FP_TD v_type=G type=UD num_elts=64 alias=<%1,0>\n"
        ".decl FP_TH v_type=G type=HF num_elts=128 alias=<%1,0>\n"
        "mov.sat (M1_NM, 16) FP_TD(0,0)<1> FP_I0(0,0)<1;1,0>\n"
        "mov.sat (M1_NM, 16) FP_TD(1,0)<1> FP_I1(0,0)<1;1,0>\n"
        "mov.sat (M1_NM, 16) FP_TD(2,0)<1> FP_I2(0,0)<1;1,0>\n"
        "mov.sat (M1_NM, 16) FP_TD(3,0)<1> FP_I3(0,0)<1;1,0>\n"
        "fcvt (M1_NM, 32) FP_OUT(0,0)<1> FP_TH(0,1)<2;1,0>\n"
        "fcvt (M1_NM, 32) FP_OUT(0,32)<1> FP_TH(2,1)<2;1,0>\n"
        "}\n"
        : "=rw"(dst), "=rw"(st)
        : "rw"(x0), "rw"(x1), "rw"(x2), "rw"(x3));
#else
      (void)dst; (void)st; (void)x0; (void)x1; (void)x2; (void)x3;
#endif
    });
    cute::for_each(make_int_sequence<NJ>{}, [&](auto J) {
      constexpr int j = decltype(J)::value;
      constexpr int la = pairloc(j, 0), lb = pairloc(j, 1);
      static_assert(la >= 0 && lb >= 0 && pairloc(j, 2) < 0, "fused P: sum group must be two HF pairs");
      float sum;
      auto const& sa = stage[la / 2];
      auto const& sb = stage[lb / 2];
#if defined(__SYCL_DEVICE_ONLY__)
      asm volatile(
        "{\n"
        ".decl FP_A v_type=G type=HF num_elts=128 alias=<%1,0>\n"
        ".decl FP_B v_type=G type=HF num_elts=128 alias=<%2,0>\n"
        ".decl FP_T2 v_type=G type=HF num_elts=32 align=wordx32\n"
        "add (M1_NM, 32) FP_T2(0,0)<1> FP_A(%3,1)<2;1,0> FP_B(%4,1)<2;1,0>\n"
        "add (M1_NM, 16) FP_T2(0,0)<1> FP_T2(0,0)<1;1,0> FP_T2(0,16)<1;1,0>\n"
        "mov (M1_NM, 16) %0(0,0)<1> FP_T2(0,0)<1;1,0>\n"
        "}\n"
        : "=rw"(sum)
        : "rw"(sa), "rw"(sb), "P"(2 * (la % 2)), "P"(2 * (lb % 2)));
#else
      sum = 0.f; (void)sa; (void)sb;
#endif
      psum(j) = sum;
    });
  }

  // BF16 scores (Bf16Scores): S[a] is the QK BDPAS destination of atom
  // a = m + 2n (rows 8m..8m+7 of key block n); GRF pc of an atom holds rows
  // 2pc / 2pc+1 in words 0-15 / 16-31, lane = key. Row max, lane = row.
  CUTE_DEVICE static float bf16_row_max(intel::vector_t<uint16_t, 8> const (&S)[8]) {
    float tmax;
#if defined(__SYCL_DEVICE_ONLY__)
    asm (
      "{\n"
      ".decl A0 v_type=G type=BF num_elts=128 alias=<%1,0>\n"
      ".decl A1 v_type=G type=BF num_elts=128 alias=<%2,0>\n"
      ".decl A2 v_type=G type=BF num_elts=128 alias=<%3,0>\n"
      ".decl A3 v_type=G type=BF num_elts=128 alias=<%4,0>\n"
      ".decl A4 v_type=G type=BF num_elts=128 alias=<%5,0>\n"
      ".decl A5 v_type=G type=BF num_elts=128 alias=<%6,0>\n"
      ".decl A6 v_type=G type=BF num_elts=128 alias=<%7,0>\n"
      ".decl A7 v_type=G type=BF num_elts=128 alias=<%8,0>\n"
      ".decl TM v_type=G type=F num_elts=16 alias=<%0,0>\n"
      ".decl MM v_type=G type=BF num_elts=256\n"
      ".decl X1 v_type=G type=BF num_elts=128\n"
      ".decl X2 v_type=G type=BF num_elts=64\n"
      ".decl X3 v_type=G type=BF num_elts=32\n"
      ".decl X4 v_type=G type=BF num_elts=16\n"
      "max (M1_NM,32) MM(0,0)<1> A0(0,0)<1;1,0> A2(0,0)<1;1,0>\n"
      "max (M1_NM,32) MM(1,0)<1> A0(1,0)<1;1,0> A2(1,0)<1;1,0>\n"
      "max (M1_NM,32) MM(2,0)<1> A0(2,0)<1;1,0> A2(2,0)<1;1,0>\n"
      "max (M1_NM,32) MM(3,0)<1> A0(3,0)<1;1,0> A2(3,0)<1;1,0>\n"
      "max (M1_NM,32) MM(4,0)<1> A1(0,0)<1;1,0> A3(0,0)<1;1,0>\n"
      "max (M1_NM,32) MM(5,0)<1> A1(1,0)<1;1,0> A3(1,0)<1;1,0>\n"
      "max (M1_NM,32) MM(6,0)<1> A1(2,0)<1;1,0> A3(2,0)<1;1,0>\n"
      "max (M1_NM,32) MM(7,0)<1> A1(3,0)<1;1,0> A3(3,0)<1;1,0>\n"
      "max (M1_NM,32) MM(0,0)<1> MM(0,0)<1;1,0> A4(0,0)<1;1,0>\n"
      "max (M1_NM,32) MM(1,0)<1> MM(1,0)<1;1,0> A4(1,0)<1;1,0>\n"
      "max (M1_NM,32) MM(2,0)<1> MM(2,0)<1;1,0> A4(2,0)<1;1,0>\n"
      "max (M1_NM,32) MM(3,0)<1> MM(3,0)<1;1,0> A4(3,0)<1;1,0>\n"
      "max (M1_NM,32) MM(4,0)<1> MM(4,0)<1;1,0> A5(0,0)<1;1,0>\n"
      "max (M1_NM,32) MM(5,0)<1> MM(5,0)<1;1,0> A5(1,0)<1;1,0>\n"
      "max (M1_NM,32) MM(6,0)<1> MM(6,0)<1;1,0> A5(2,0)<1;1,0>\n"
      "max (M1_NM,32) MM(7,0)<1> MM(7,0)<1;1,0> A5(3,0)<1;1,0>\n"
      "max (M1_NM,32) MM(0,0)<1> MM(0,0)<1;1,0> A6(0,0)<1;1,0>\n"
      "max (M1_NM,32) MM(1,0)<1> MM(1,0)<1;1,0> A6(1,0)<1;1,0>\n"
      "max (M1_NM,32) MM(2,0)<1> MM(2,0)<1;1,0> A6(2,0)<1;1,0>\n"
      "max (M1_NM,32) MM(3,0)<1> MM(3,0)<1;1,0> A6(3,0)<1;1,0>\n"
      "max (M1_NM,32) MM(4,0)<1> MM(4,0)<1;1,0> A7(0,0)<1;1,0>\n"
      "max (M1_NM,32) MM(5,0)<1> MM(5,0)<1;1,0> A7(1,0)<1;1,0>\n"
      "max (M1_NM,32) MM(6,0)<1> MM(6,0)<1;1,0> A7(2,0)<1;1,0>\n"
      "max (M1_NM,32) MM(7,0)<1> MM(7,0)<1;1,0> A7(3,0)<1;1,0>\n"
      "max (M1_NM,32) X1(0,0)<1> MM(0,0)<16;8,1> MM(0,8)<16;8,1>\n"
      "max (M1_NM,32) X1(1,0)<1> MM(2,0)<16;8,1> MM(2,8)<16;8,1>\n"
      "max (M1_NM,32) X1(2,0)<1> MM(4,0)<16;8,1> MM(4,8)<16;8,1>\n"
      "max (M1_NM,32) X1(3,0)<1> MM(6,0)<16;8,1> MM(6,8)<16;8,1>\n"
      "max (M1_NM,32) X2(0,0)<1> X1(0,0)<8;4,1> X1(0,4)<8;4,1>\n"
      "max (M1_NM,32) X2(1,0)<1> X1(2,0)<8;4,1> X1(2,4)<8;4,1>\n"
      "max (M1_NM,32) X3(0,0)<1> X2(0,0)<4;2,1> X2(0,2)<4;2,1>\n"
      "max (M1_NM,16) X4(0,0)<1> X3(0,0)<2;1,0> X3(0,1)<2;1,0>\n"
      "mov (M1_NM,16) TM(0,0)<1> X4(0,0)<1;1,0>\n"
      "}\n"
      : "=rw"(tmax)
      : "rw"(S[0]), "rw"(S[1]), "rw"(S[2]), "rw"(S[3]), "rw"(S[4]), "rw"(S[5]), "rw"(S[6]), "rw"(S[7]));
#else
    tmax = 0.f; (void)S;
#endif
    return tmax;
  }

  // Online-softmax step on BF16 scores (same anchor rule as softmax(), with
  // the payload capped at 2^5.9 instead of 448). Returns rescale / any-less
  // and the BF16 exp offset with the row max folded in.
  CUTLASS_DEVICE
  auto softmax_bf16(intel::vector_t<uint16_t, 8> const (&S)[8],
                    FragSRow &tS_max, uint16_t &da_bits, uint16_t &rm_bits) {
    float const rmax = bf16_row_max(S);
    FragSRow rescale;
    constexpr ElementS kLog2PMax = ElementS(5.9f);
    ElementS const block_max = params.scale * rmax;
    ElementS const true_max = sycl::max(tS_true(0), block_max);
    ElementS e = sycl::ceil(block_max - true_max - kLog2PMax);
    e = sycl::max(e, ElementS(-127.0f));
    e = sycl::min(e, ElementS(127.0f));
    ElementS const eff_max = sycl::max(tS_max(0), true_max + e);
    uint32_t subgroup_needs_rescale = MHA_NAMESPACE::collective::subgroup_any_less(tS_max(0), eff_max);
    rescale(0) = sycl::native::exp2(tS_max(0) - eff_max);
    tS_max(0) = eff_max;
    tS_true(0) = true_max;
    float const ca = float(cutlass::bfloat16_t(params.scale * 0.03125f));
    da_bits = cutlass::bfloat16_t(0.6875f - (block_max - eff_max) * 0.03125f +
                                  rmax * ca)
                  .raw();
    rm_bits = cutlass::bfloat16_t(rmax).raw();
    return cute::make_tuple(rescale, subgroup_needs_rescale);
  }

  // BF16 exp + E4M3 P for all 16 rows in one interleaved asm block
  // (stage-major so independent row pairs fill each other's latency):
  //   u   = sat(DA - s * CA), DA = 0.6875 - (scale*m - eff)/32 + m*CA (BF16)
  //   hf  = 0xD400 - 128 * bits(u) (mod 2^16) = HF of 2^y, y in [-10, 6)
  //   P   = fcvt hf (exact); sum = HF adds before the floor correction.
  // Row pair rp (rows 2rp, 2rp+1; atom m = rp/4, GRF pc = rp%4) writes P
  // chunks rp (key blocks 0,1) and rp + 8 (blocks 2,3) -- step-8 (pre-MSUM) variant.
  template <bool Permute, class TS, class TP, class TSum>
  CUTLASS_DEVICE static void
  bf16_p_base(TS const &, TP &tP, intel::vector_t<uint16_t, 8> const (&S)[8],
         uint16_t rm, uint16_t da, uint16_t ca, TSum &psum) {
    using namespace cute;
    using SType = float;
    using DType = typename TP::element_type;
    using _SG = intel::_SGSize;
    using SL0 = decltype(cute::detail::subbyte_sg_tv_swizzle<SType>(project_strides(TS{}.tv_layout())));
    using DL0 = decltype(cute::detail::subbyte_sg_tv_swizzle<DType>(project_strides(TP{}.tv_layout())));
    constexpr int values = decltype(size(SL0{}) / size<0>(SL0{}))::value;
    static_assert(values == 64);
    static_assert(sizeof(TSum) == 16 * sizeof(float), "BF16 P: one partial per row");
    static_assert(sizeof(TP) == 64, "BF16 P: 64 E4M3 per lane");
    using RL = decltype(coalesce(composition(right_inverse(DL0{}), SL0{})));
    using VRL = decltype(composition(composition(Layout<Shape<_SG, Int<values>>, Stride<_0, _1>>{}, RL{}),
                                     Layout<Shape<_1, Int<values>>, Stride<_0, _SG>>{}));
    constexpr auto tv = TS{}.tv_layout();
    cute::for_each(make_int_sequence<values>{}, [&](auto V) {
      constexpr int v = decltype(V)::value;
      static_assert(get<0>(tv(0, v)) == v % 16 && get<1>(tv(0, v)) == 16 * (v / 16) &&
                    get<1>(tv(1, v)) == 16 * (v / 16) + 1, "BF16 scores: value v = row v%16, key 16(v/16)+lane");
    });
    // P chunk c = [rowA: block n0 | n1][rowB: n0 | n1] must match the table.
    cute::for_each(make_int_sequence<values / 4>{}, [&](auto C) {
      constexpr int c = decltype(C)::value;
      constexpr int rA = 2 * (c % 8), n0 = 2 * (c / 8);
      static_assert(int(VRL{}(rA + 16 * n0)) == 4 * c && int(VRL{}(rA + 16 * (n0 + 1))) == 4 * c + 1 &&
                    int(VRL{}(rA + 1 + 16 * n0)) == 4 * c + 2 && int(VRL{}(rA + 1 + 16 * (n0 + 1))) == 4 * c + 3,
                    "BF16 P: unexpected E4M3 reorder layout");
    });
    uint32_t const im = 0xD400FF80u;
    auto& pv = reinterpret_cast<intel::vector_t<uint8_t, 64>&>(tP(0));
    auto& sv = reinterpret_cast<intel::vector_t<float, 16>&>(psum(0));
#if defined(__SYCL_DEVICE_ONLY__)
    constexpr auto visa = [] {
      constexpr std::string_view exp =
          "{\n"
          ".decl P v_type=G type=B num_elts=1024 alias=<%0,0>\n"
          ".decl PS v_type=G type=F num_elts=256 alias=<%1,0>\n"
          ".decl S0 v_type=G type=BF num_elts=128 alias=<%2,0>\n"
          ".decl S1 v_type=G type=BF num_elts=128 alias=<%3,0>\n"
          ".decl S2 v_type=G type=BF num_elts=128 alias=<%4,0>\n"
          ".decl S3 v_type=G type=BF num_elts=128 alias=<%5,0>\n"
          ".decl S4 v_type=G type=BF num_elts=128 alias=<%6,0>\n"
          ".decl S5 v_type=G type=BF num_elts=128 alias=<%7,0>\n"
          ".decl S6 v_type=G type=BF num_elts=128 alias=<%8,0>\n"
          ".decl S7 v_type=G type=BF num_elts=128 alias=<%9,0>\n"
          ".decl RM v_type=G type=BF num_elts=16 alias=<%10,0>\n"
          ".decl DA v_type=G type=BF num_elts=16 alias=<%11,0>\n"
          ".decl CA v_type=G type=BF num_elts=1 alias=<%12,0>\n"
          ".decl IM v_type=G type=UW num_elts=2 alias=<%13,0>\n"
          ".decl RV v_type=G type=BF num_elts=256\n"
          ".decl DV v_type=G type=BF num_elts=256\n"
          ".decl TT v_type=G type=BF num_elts=1024\n"
          ".decl TTU v_type=G type=UW num_elts=1024 alias=<TT,0>\n"
          ".decl PRH v_type=G type=HF num_elts=1024 alias=<TT,0>\n"
          ".decl Q v_type=G type=HF num_elts=512\n"
          "mov (M1_NM,32) DV(0,0)<1> DA(0,0)<1;16,0>\n"
          "mov (M1_NM,32) DV(1,0)<1> DA(0,2)<1;16,0>\n"
          "mov (M1_NM,32) DV(2,0)<1> DA(0,4)<1;16,0>\n"
          "mov (M1_NM,32) DV(3,0)<1> DA(0,6)<1;16,0>\n"
          "mov (M1_NM,32) DV(4,0)<1> DA(0,8)<1;16,0>\n"
          "mov (M1_NM,32) DV(5,0)<1> DA(0,10)<1;16,0>\n"
          "mov (M1_NM,32) DV(6,0)<1> DA(0,12)<1;16,0>\n"
          "mov (M1_NM,32) DV(7,0)<1> DA(0,14)<1;16,0>\n"
          "mad.sat (M1_NM,32) TT(0,0)<1> (-)S0(0,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(0,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(4,0)<1> (-)S0(1,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(1,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(8,0)<1> (-)S0(2,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(2,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(12,0)<1> (-)S0(3,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(3,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(16,0)<1> (-)S1(0,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(4,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(20,0)<1> (-)S1(1,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(5,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(24,0)<1> (-)S1(2,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(6,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(28,0)<1> (-)S1(3,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(7,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(1,0)<1> (-)S2(0,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(0,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(5,0)<1> (-)S2(1,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(1,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(9,0)<1> (-)S2(2,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(2,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(13,0)<1> (-)S2(3,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(3,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(17,0)<1> (-)S3(0,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(4,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(21,0)<1> (-)S3(1,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(5,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(25,0)<1> (-)S3(2,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(6,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(29,0)<1> (-)S3(3,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(7,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(2,0)<1> (-)S4(0,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(0,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(6,0)<1> (-)S4(1,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(1,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(10,0)<1> (-)S4(2,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(2,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(14,0)<1> (-)S4(3,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(3,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(18,0)<1> (-)S5(0,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(4,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(22,0)<1> (-)S5(1,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(5,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(26,0)<1> (-)S5(2,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(6,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(30,0)<1> (-)S5(3,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(7,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(3,0)<1> (-)S6(0,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(0,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(7,0)<1> (-)S6(1,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(1,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(11,0)<1> (-)S6(2,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(2,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(15,0)<1> (-)S6(3,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(3,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(19,0)<1> (-)S7(0,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(4,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(23,0)<1> (-)S7(1,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(5,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(27,0)<1> (-)S7(2,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(6,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(31,0)<1> (-)S7(3,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(7,0)<1;1,0>\n"
          "mad (M1_NM,32) TTU(0,0)<1> TTU(0,0)<1;1,0> IM(0,0)<0;1,0> "
          "IM(0,1)<0;1,0>\n"
          "mad (M1_NM,32) TTU(4,0)<1> TTU(4,0)<1;1,0> IM(0,0)<0;1,0> "
          "IM(0,1)<0;1,0>\n"
          "mad (M1_NM,32) TTU(8,0)<1> TTU(8,0)<1;1,0> IM(0,0)<0;1,0> "
          "IM(0,1)<0;1,0>\n"
          "mad (M1_NM,32) TTU(12,0)<1> TTU(12,0)<1;1,0> IM(0,0)<0;1,0> "
          "IM(0,1)<0;1,0>\n"
          "mad (M1_NM,32) TTU(16,0)<1> TTU(16,0)<1;1,0> IM(0,0)<0;1,0> "
          "IM(0,1)<0;1,0>\n"
          "mad (M1_NM,32) TTU(20,0)<1> TTU(20,0)<1;1,0> IM(0,0)<0;1,0> "
          "IM(0,1)<0;1,0>\n"
          "mad (M1_NM,32) TTU(24,0)<1> TTU(24,0)<1;1,0> IM(0,0)<0;1,0> "
          "IM(0,1)<0;1,0>\n"
          "mad (M1_NM,32) TTU(28,0)<1> TTU(28,0)<1;1,0> IM(0,0)<0;1,0> "
          "IM(0,1)<0;1,0>\n"
          "mad (M1_NM,32) TTU(1,0)<1> TTU(1,0)<1;1,0> IM(0,0)<0;1,0> "
          "IM(0,1)<0;1,0>\n"
          "mad (M1_NM,32) TTU(5,0)<1> TTU(5,0)<1;1,0> IM(0,0)<0;1,0> "
          "IM(0,1)<0;1,0>\n"
          "mad (M1_NM,32) TTU(9,0)<1> TTU(9,0)<1;1,0> IM(0,0)<0;1,0> "
          "IM(0,1)<0;1,0>\n"
          "mad (M1_NM,32) TTU(13,0)<1> TTU(13,0)<1;1,0> IM(0,0)<0;1,0> "
          "IM(0,1)<0;1,0>\n"
          "mad (M1_NM,32) TTU(17,0)<1> TTU(17,0)<1;1,0> IM(0,0)<0;1,0> "
          "IM(0,1)<0;1,0>\n"
          "mad (M1_NM,32) TTU(21,0)<1> TTU(21,0)<1;1,0> IM(0,0)<0;1,0> "
          "IM(0,1)<0;1,0>\n"
          "mad (M1_NM,32) TTU(25,0)<1> TTU(25,0)<1;1,0> IM(0,0)<0;1,0> "
          "IM(0,1)<0;1,0>\n"
          "mad (M1_NM,32) TTU(29,0)<1> TTU(29,0)<1;1,0> IM(0,0)<0;1,0> "
          "IM(0,1)<0;1,0>\n"
          "mad (M1_NM,32) TTU(2,0)<1> TTU(2,0)<1;1,0> IM(0,0)<0;1,0> "
          "IM(0,1)<0;1,0>\n"
          "mad (M1_NM,32) TTU(6,0)<1> TTU(6,0)<1;1,0> IM(0,0)<0;1,0> "
          "IM(0,1)<0;1,0>\n"
          "mad (M1_NM,32) TTU(10,0)<1> TTU(10,0)<1;1,0> IM(0,0)<0;1,0> "
          "IM(0,1)<0;1,0>\n"
          "mad (M1_NM,32) TTU(14,0)<1> TTU(14,0)<1;1,0> IM(0,0)<0;1,0> "
          "IM(0,1)<0;1,0>\n"
          "mad (M1_NM,32) TTU(18,0)<1> TTU(18,0)<1;1,0> IM(0,0)<0;1,0> "
          "IM(0,1)<0;1,0>\n"
          "mad (M1_NM,32) TTU(22,0)<1> TTU(22,0)<1;1,0> IM(0,0)<0;1,0> "
          "IM(0,1)<0;1,0>\n"
          "mad (M1_NM,32) TTU(26,0)<1> TTU(26,0)<1;1,0> IM(0,0)<0;1,0> "
          "IM(0,1)<0;1,0>\n"
          "mad (M1_NM,32) TTU(30,0)<1> TTU(30,0)<1;1,0> IM(0,0)<0;1,0> "
          "IM(0,1)<0;1,0>\n"
          "mad (M1_NM,32) TTU(3,0)<1> TTU(3,0)<1;1,0> IM(0,0)<0;1,0> "
          "IM(0,1)<0;1,0>\n"
          "mad (M1_NM,32) TTU(7,0)<1> TTU(7,0)<1;1,0> IM(0,0)<0;1,0> "
          "IM(0,1)<0;1,0>\n"
          "mad (M1_NM,32) TTU(11,0)<1> TTU(11,0)<1;1,0> IM(0,0)<0;1,0> "
          "IM(0,1)<0;1,0>\n"
          "mad (M1_NM,32) TTU(15,0)<1> TTU(15,0)<1;1,0> IM(0,0)<0;1,0> "
          "IM(0,1)<0;1,0>\n"
          "mad (M1_NM,32) TTU(19,0)<1> TTU(19,0)<1;1,0> IM(0,0)<0;1,0> "
          "IM(0,1)<0;1,0>\n"
          "mad (M1_NM,32) TTU(23,0)<1> TTU(23,0)<1;1,0> IM(0,0)<0;1,0> "
          "IM(0,1)<0;1,0>\n"
          "mad (M1_NM,32) TTU(27,0)<1> TTU(27,0)<1;1,0> IM(0,0)<0;1,0> "
          "IM(0,1)<0;1,0>\n"
          "mad (M1_NM,32) TTU(31,0)<1> TTU(31,0)<1;1,0> IM(0,0)<0;1,0> "
          "IM(0,1)<0;1,0>\n";
      constexpr std::string_view pack =
          Permute ? "fcvt (M1_NM,32) P(0,0)<2> PRH(0,0)<1;1,0>\n"
                    "fcvt (M1_NM,32) P(0,1)<2> PRH(1,0)<1;1,0>\n"
                    "fcvt (M1_NM,32) P(1,0)<2> PRH(4,0)<1;1,0>\n"
                    "fcvt (M1_NM,32) P(1,1)<2> PRH(5,0)<1;1,0>\n"
                    "fcvt (M1_NM,32) P(2,0)<2> PRH(8,0)<1;1,0>\n"
                    "fcvt (M1_NM,32) P(2,1)<2> PRH(9,0)<1;1,0>\n"
                    "fcvt (M1_NM,32) P(3,0)<2> PRH(12,0)<1;1,0>\n"
                    "fcvt (M1_NM,32) P(3,1)<2> PRH(13,0)<1;1,0>\n"
                    "fcvt (M1_NM,32) P(4,0)<2> PRH(16,0)<1;1,0>\n"
                    "fcvt (M1_NM,32) P(4,1)<2> PRH(17,0)<1;1,0>\n"
                    "fcvt (M1_NM,32) P(5,0)<2> PRH(20,0)<1;1,0>\n"
                    "fcvt (M1_NM,32) P(5,1)<2> PRH(21,0)<1;1,0>\n"
                    "fcvt (M1_NM,32) P(6,0)<2> PRH(24,0)<1;1,0>\n"
                    "fcvt (M1_NM,32) P(6,1)<2> PRH(25,0)<1;1,0>\n"
                    "fcvt (M1_NM,32) P(7,0)<2> PRH(28,0)<1;1,0>\n"
                    "fcvt (M1_NM,32) P(7,1)<2> PRH(29,0)<1;1,0>\n"
                    "fcvt (M1_NM,32) P(8,0)<2> PRH(2,0)<1;1,0>\n"
                    "fcvt (M1_NM,32) P(8,1)<2> PRH(3,0)<1;1,0>\n"
                    "fcvt (M1_NM,32) P(9,0)<2> PRH(6,0)<1;1,0>\n"
                    "fcvt (M1_NM,32) P(9,1)<2> PRH(7,0)<1;1,0>\n"
                    "fcvt (M1_NM,32) P(10,0)<2> PRH(10,0)<1;1,0>\n"
                    "fcvt (M1_NM,32) P(10,1)<2> PRH(11,0)<1;1,0>\n"
                    "fcvt (M1_NM,32) P(11,0)<2> PRH(14,0)<1;1,0>\n"
                    "fcvt (M1_NM,32) P(11,1)<2> PRH(15,0)<1;1,0>\n"
                    "fcvt (M1_NM,32) P(12,0)<2> PRH(18,0)<1;1,0>\n"
                    "fcvt (M1_NM,32) P(12,1)<2> PRH(19,0)<1;1,0>\n"
                    "fcvt (M1_NM,32) P(13,0)<2> PRH(22,0)<1;1,0>\n"
                    "fcvt (M1_NM,32) P(13,1)<2> PRH(23,0)<1;1,0>\n"
                    "fcvt (M1_NM,32) P(14,0)<2> PRH(26,0)<1;1,0>\n"
                    "fcvt (M1_NM,32) P(14,1)<2> PRH(27,0)<1;1,0>\n"
                    "fcvt (M1_NM,32) P(15,0)<2> PRH(30,0)<1;1,0>\n"
                    "fcvt (M1_NM,32) P(15,1)<2> PRH(31,0)<1;1,0>\n"
                  : "fcvt (M1_NM,32) P(0,0)<1> PRH(0,0)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(0,32)<1> PRH(0,16)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(1,0)<1> PRH(4,0)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(1,32)<1> PRH(4,16)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(2,0)<1> PRH(8,0)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(2,32)<1> PRH(8,16)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(3,0)<1> PRH(12,0)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(3,32)<1> PRH(12,16)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(4,0)<1> PRH(16,0)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(4,32)<1> PRH(16,16)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(5,0)<1> PRH(20,0)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(5,32)<1> PRH(20,16)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(6,0)<1> PRH(24,0)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(6,32)<1> PRH(24,16)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(7,0)<1> PRH(28,0)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(7,32)<1> PRH(28,16)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(8,0)<1> PRH(2,0)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(8,32)<1> PRH(2,16)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(9,0)<1> PRH(6,0)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(9,32)<1> PRH(6,16)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(10,0)<1> PRH(10,0)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(10,32)<1> PRH(10,16)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(11,0)<1> PRH(14,0)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(11,32)<1> PRH(14,16)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(12,0)<1> PRH(18,0)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(12,32)<1> PRH(18,16)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(13,0)<1> PRH(22,0)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(13,32)<1> PRH(22,16)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(14,0)<1> PRH(26,0)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(14,32)<1> PRH(26,16)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(15,0)<1> PRH(30,0)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(15,32)<1> PRH(30,16)<32;16,1>\n";
      constexpr std::string_view sum =
          "add (M1_NM,32) Q(0,0)<1> PRH(0,0)<1;1,0> PRH(1,0)<1;1,0>\n"
          "add (M1_NM,32) Q(2,0)<1> PRH(4,0)<1;1,0> PRH(5,0)<1;1,0>\n"
          "add (M1_NM,32) Q(4,0)<1> PRH(8,0)<1;1,0> PRH(9,0)<1;1,0>\n"
          "add (M1_NM,32) Q(6,0)<1> PRH(12,0)<1;1,0> PRH(13,0)<1;1,0>\n"
          "add (M1_NM,32) Q(8,0)<1> PRH(16,0)<1;1,0> PRH(17,0)<1;1,0>\n"
          "add (M1_NM,32) Q(10,0)<1> PRH(20,0)<1;1,0> PRH(21,0)<1;1,0>\n"
          "add (M1_NM,32) Q(12,0)<1> PRH(24,0)<1;1,0> PRH(25,0)<1;1,0>\n"
          "add (M1_NM,32) Q(14,0)<1> PRH(28,0)<1;1,0> PRH(29,0)<1;1,0>\n"
          "add (M1_NM,32) Q(1,0)<1> PRH(2,0)<1;1,0> PRH(3,0)<1;1,0>\n"
          "add (M1_NM,32) Q(3,0)<1> PRH(6,0)<1;1,0> PRH(7,0)<1;1,0>\n"
          "add (M1_NM,32) Q(5,0)<1> PRH(10,0)<1;1,0> PRH(11,0)<1;1,0>\n"
          "add (M1_NM,32) Q(7,0)<1> PRH(14,0)<1;1,0> PRH(15,0)<1;1,0>\n"
          "add (M1_NM,32) Q(9,0)<1> PRH(18,0)<1;1,0> PRH(19,0)<1;1,0>\n"
          "add (M1_NM,32) Q(11,0)<1> PRH(22,0)<1;1,0> PRH(23,0)<1;1,0>\n"
          "add (M1_NM,32) Q(13,0)<1> PRH(26,0)<1;1,0> PRH(27,0)<1;1,0>\n"
          "add (M1_NM,32) Q(15,0)<1> PRH(30,0)<1;1,0> PRH(31,0)<1;1,0>\n"
          "add (M1_NM,32) Q(0,0)<1> Q(0,0)<1;1,0> Q(1,0)<1;1,0>\n"
          "add (M1_NM,32) Q(2,0)<1> Q(2,0)<1;1,0> Q(3,0)<1;1,0>\n"
          "add (M1_NM,32) Q(4,0)<1> Q(4,0)<1;1,0> Q(5,0)<1;1,0>\n"
          "add (M1_NM,32) Q(6,0)<1> Q(6,0)<1;1,0> Q(7,0)<1;1,0>\n"
          "add (M1_NM,32) Q(8,0)<1> Q(8,0)<1;1,0> Q(9,0)<1;1,0>\n"
          "add (M1_NM,32) Q(10,0)<1> Q(10,0)<1;1,0> Q(11,0)<1;1,0>\n"
          "add (M1_NM,32) Q(12,0)<1> Q(12,0)<1;1,0> Q(13,0)<1;1,0>\n"
          "add (M1_NM,32) Q(14,0)<1> Q(14,0)<1;1,0> Q(15,0)<1;1,0>\n"
          "mov (M1_NM,16) PS(0,0)<1> Q(0,0)<1;1,0>\n"
          "mov (M1_NM,16) PS(1,0)<1> Q(0,16)<1;1,0>\n"
          "mov (M1_NM,16) PS(2,0)<1> Q(2,0)<1;1,0>\n"
          "mov (M1_NM,16) PS(3,0)<1> Q(2,16)<1;1,0>\n"
          "mov (M1_NM,16) PS(4,0)<1> Q(4,0)<1;1,0>\n"
          "mov (M1_NM,16) PS(5,0)<1> Q(4,16)<1;1,0>\n"
          "mov (M1_NM,16) PS(6,0)<1> Q(6,0)<1;1,0>\n"
          "mov (M1_NM,16) PS(7,0)<1> Q(6,16)<1;1,0>\n"
          "mov (M1_NM,16) PS(8,0)<1> Q(8,0)<1;1,0>\n"
          "mov (M1_NM,16) PS(9,0)<1> Q(8,16)<1;1,0>\n"
          "mov (M1_NM,16) PS(10,0)<1> Q(10,0)<1;1,0>\n"
          "mov (M1_NM,16) PS(11,0)<1> Q(10,16)<1;1,0>\n"
          "mov (M1_NM,16) PS(12,0)<1> Q(12,0)<1;1,0>\n"
          "mov (M1_NM,16) PS(13,0)<1> Q(12,16)<1;1,0>\n"
          "mov (M1_NM,16) PS(14,0)<1> Q(14,0)<1;1,0>\n"
          "mov (M1_NM,16) PS(15,0)<1> Q(14,16)<1;1,0>\n"
          "}\n";
      std::array<char, exp.size() + pack.size() + sum.size()> code{};
      auto out = code.begin();
      for (auto part : {exp, pack, sum})
        for (char c : part)
          *out++ = c;
      return code;
    }();
    asm volatile((std::string_view{visa.data(), visa.size()})
                 : "=rw"(pv), "=rw"(sv)
                 : "rw"(S[0]), "rw"(S[1]), "rw"(S[2]), "rw"(S[3]), "rw"(S[4]),
                   "rw"(S[5]), "rw"(S[6]), "rw"(S[7]), "rw"(rm), "rw"(da),
                   "rw.u"(ca), "rw.u"(im));
#else
    (void)pv;
    (void)sv;
    (void)S;
    (void)rm;
    (void)da;
    (void)ca;
    (void)im;
#endif
  }


  // BF16 exp + E4M3 P for all 16 rows in one interleaved asm block
  // (stage-major so independent row pairs fill each other's latency):
  //   u   = sat(DA - s * CA), DA = 0.6875 - (scale*m - eff)/32 + m*CA (BF16)
  //   hf  = 0xD400 - 128 * bits(u) (mod 2^16) = HF of 2^y, y in [-10, 6)
  //   P   = add.sat hf -> E4M3 on the interleaved layout (fcvt on the tail)
  //   sum = four XMX dpas of the E4M3 P against a ones operand. (sku1 path)
  // Row pair rp (rows 2rp, 2rp+1; atom m = rp/4, GRF pc = rp%4) writes P
  // chunks rp (key blocks 0,1) and rp + 8 (blocks 2,3).
  template <bool Permute, class TS, class TP, class TSum>
  CUTLASS_DEVICE static void
  bf16_p_msum(TS const &, TP &tP, intel::vector_t<uint16_t, 8> const (&S)[8],
         uint16_t rm, uint16_t da, uint16_t ca, TSum &psum,
         intel::vector_t<uint32_t, 8> ob = {}) {
    using namespace cute;
    using SType = float;
    using DType = typename TP::element_type;
    using _SG = intel::_SGSize;
    using SL0 = decltype(cute::detail::subbyte_sg_tv_swizzle<SType>(project_strides(TS{}.tv_layout())));
    using DL0 = decltype(cute::detail::subbyte_sg_tv_swizzle<DType>(project_strides(TP{}.tv_layout())));
    constexpr int values = decltype(size(SL0{}) / size<0>(SL0{}))::value;
    static_assert(values == 64);
    static_assert(sizeof(TSum) == 16 * sizeof(float), "BF16 P: one partial per row");
    static_assert(sizeof(TP) == 64, "BF16 P: 64 E4M3 per lane");
    using RL = decltype(coalesce(composition(right_inverse(DL0{}), SL0{})));
    using VRL = decltype(composition(composition(Layout<Shape<_SG, Int<values>>, Stride<_0, _1>>{}, RL{}),
                                     Layout<Shape<_1, Int<values>>, Stride<_0, _SG>>{}));
    constexpr auto tv = TS{}.tv_layout();
    cute::for_each(make_int_sequence<values>{}, [&](auto V) {
      constexpr int v = decltype(V)::value;
      static_assert(get<0>(tv(0, v)) == v % 16 && get<1>(tv(0, v)) == 16 * (v / 16) &&
                    get<1>(tv(1, v)) == 16 * (v / 16) + 1, "BF16 scores: value v = row v%16, key 16(v/16)+lane");
    });
    // P chunk c = [rowA: block n0 | n1][rowB: n0 | n1] must match the table.
    cute::for_each(make_int_sequence<values / 4>{}, [&](auto C) {
      constexpr int c = decltype(C)::value;
      constexpr int rA = 2 * (c % 8), n0 = 2 * (c / 8);
      static_assert(int(VRL{}(rA + 16 * n0)) == 4 * c && int(VRL{}(rA + 16 * (n0 + 1))) == 4 * c + 1 &&
                    int(VRL{}(rA + 1 + 16 * n0)) == 4 * c + 2 && int(VRL{}(rA + 1 + 16 * (n0 + 1))) == 4 * c + 3,
                    "BF16 P: unexpected E4M3 reorder layout");
    });
    uint32_t const im = 0xD400FF80u;
    auto& pv = reinterpret_cast<intel::vector_t<uint8_t, 64>&>(tP(0));
    auto& sv = reinterpret_cast<intel::vector_t<float, 16>&>(psum(0));
#if defined(__SYCL_DEVICE_ONLY__)
    constexpr auto visa = [] {
      constexpr std::string_view exp_decl =
          "{\n"
          ".decl P v_type=G type=B num_elts=1024 alias=<%0,0>\n"
          ".decl PS v_type=G type=F num_elts=256 alias=<%1,0>\n"
          ".decl S0 v_type=G type=BF num_elts=128 alias=<%2,0>\n"
          ".decl S1 v_type=G type=BF num_elts=128 alias=<%3,0>\n"
          ".decl S2 v_type=G type=BF num_elts=128 alias=<%4,0>\n"
          ".decl S3 v_type=G type=BF num_elts=128 alias=<%5,0>\n"
          ".decl S4 v_type=G type=BF num_elts=128 alias=<%6,0>\n"
          ".decl S5 v_type=G type=BF num_elts=128 alias=<%7,0>\n"
          ".decl S6 v_type=G type=BF num_elts=128 alias=<%8,0>\n"
          ".decl S7 v_type=G type=BF num_elts=128 alias=<%9,0>\n"
          ".decl RM v_type=G type=BF num_elts=16 alias=<%10,0>\n"
          ".decl DA v_type=G type=BF num_elts=16 alias=<%11,0>\n"
          ".decl CA v_type=G type=BF num_elts=1 alias=<%12,0>\n"
          ".decl IM v_type=G type=UW num_elts=2 alias=<%13,0>\n"
          ".decl PA0 v_type=G type=UD num_elts=64 alias=<%0,0>\n"
          ".decl PA1 v_type=G type=UD num_elts=64 alias=<%0,256>\n"
          ".decl PA2 v_type=G type=UD num_elts=64 alias=<%0,512>\n"
          ".decl PA3 v_type=G type=UD num_elts=64 alias=<%0,768>\n"
          ".decl SA0 v_type=G type=F num_elts=128 alias=<%1,0>\n"
          ".decl SA1 v_type=G type=F num_elts=128 alias=<%1,512>\n"
          ".decl OB v_type=G type=UD num_elts=128 alias=<%14,0>\n"
          ".decl RV v_type=G type=BF num_elts=256\n"
          ".decl DV v_type=G type=BF num_elts=256\n"
          ".decl TT v_type=G type=BF num_elts=1024\n"
          ".decl TTU v_type=G type=UW num_elts=1024 alias=<TT,0>\n"
          ".decl PRH v_type=G type=HF num_elts=1024 alias=<TT,0>\n"
          ".decl Q v_type=G type=HF num_elts=512\n";
      constexpr std::string_view pdecl =
          Permute ? ".decl TTW v_type=G type=W num_elts=1024 alias=<TT,0>\n"
                    ".decl PU v_type=G type=UB num_elts=1024 alias=<%0,0>\n"
                  : "";
      constexpr std::string_view exp =
          "mov (M1_NM,32) DV(0,0)<1> DA(0,0)<1;16,0>\n"
          "mov (M1_NM,32) DV(1,0)<1> DA(0,2)<1;16,0>\n"
          "mov (M1_NM,32) DV(2,0)<1> DA(0,4)<1;16,0>\n"
          "mov (M1_NM,32) DV(3,0)<1> DA(0,6)<1;16,0>\n"
          "mov (M1_NM,32) DV(4,0)<1> DA(0,8)<1;16,0>\n"
          "mov (M1_NM,32) DV(5,0)<1> DA(0,10)<1;16,0>\n"
          "mov (M1_NM,32) DV(6,0)<1> DA(0,12)<1;16,0>\n"
          "mov (M1_NM,32) DV(7,0)<1> DA(0,14)<1;16,0>\n"
          "mad.sat (M1_NM,32) TT(0,0)<1> (-)S0(0,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(0,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(4,0)<1> (-)S0(1,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(1,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(8,0)<1> (-)S0(2,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(2,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(12,0)<1> (-)S0(3,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(3,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(16,0)<1> (-)S1(0,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(4,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(20,0)<1> (-)S1(1,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(5,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(24,0)<1> (-)S1(2,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(6,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(28,0)<1> (-)S1(3,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(7,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(1,0)<1> (-)S2(0,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(0,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(5,0)<1> (-)S2(1,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(1,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(9,0)<1> (-)S2(2,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(2,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(13,0)<1> (-)S2(3,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(3,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(17,0)<1> (-)S3(0,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(4,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(21,0)<1> (-)S3(1,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(5,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(25,0)<1> (-)S3(2,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(6,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(29,0)<1> (-)S3(3,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(7,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(2,0)<1> (-)S4(0,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(0,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(6,0)<1> (-)S4(1,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(1,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(10,0)<1> (-)S4(2,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(2,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(14,0)<1> (-)S4(3,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(3,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(18,0)<1> (-)S5(0,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(4,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(22,0)<1> (-)S5(1,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(5,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(26,0)<1> (-)S5(2,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(6,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(30,0)<1> (-)S5(3,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(7,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(3,0)<1> (-)S6(0,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(0,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(7,0)<1> (-)S6(1,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(1,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(11,0)<1> (-)S6(2,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(2,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(15,0)<1> (-)S6(3,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(3,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(19,0)<1> (-)S7(0,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(4,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(23,0)<1> (-)S7(1,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(5,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(27,0)<1> (-)S7(2,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(6,0)<1;1,0>\n"
          "mad.sat (M1_NM,32) TT(31,0)<1> (-)S7(3,0)<1;1,0> "
          "CA(0,0)<0;1,0> DV(7,0)<1;1,0>\n";
      constexpr std::string_view pack =
          Permute ? "add.sat (M1_NM,32) PU(0,0)<2> (-)TTW(0,0)<1;1,0> 0x3f68:w\n"
                    "add.sat (M1_NM,32) PU(0,1)<2> (-)TTW(1,0)<1;1,0> 0x3f68:w\n"
                    "add.sat (M1_NM,32) PU(1,0)<2> (-)TTW(4,0)<1;1,0> 0x3f68:w\n"
                    "add.sat (M1_NM,32) PU(1,1)<2> (-)TTW(5,0)<1;1,0> 0x3f68:w\n"
                    "add.sat (M1_NM,32) PU(2,0)<2> (-)TTW(8,0)<1;1,0> 0x3f68:w\n"
                    "add.sat (M1_NM,32) PU(2,1)<2> (-)TTW(9,0)<1;1,0> 0x3f68:w\n"
                    "add.sat (M1_NM,32) PU(3,0)<2> (-)TTW(12,0)<1;1,0> 0x3f68:w\n"
                    "add.sat (M1_NM,32) PU(3,1)<2> (-)TTW(13,0)<1;1,0> 0x3f68:w\n"
                    "add.sat (M1_NM,32) PU(4,0)<2> (-)TTW(16,0)<1;1,0> 0x3f68:w\n"
                    "add.sat (M1_NM,32) PU(4,1)<2> (-)TTW(17,0)<1;1,0> 0x3f68:w\n"
                    "add.sat (M1_NM,32) PU(5,0)<2> (-)TTW(20,0)<1;1,0> 0x3f68:w\n"
                    "add.sat (M1_NM,32) PU(5,1)<2> (-)TTW(21,0)<1;1,0> 0x3f68:w\n"
                    "add.sat (M1_NM,32) PU(6,0)<2> (-)TTW(24,0)<1;1,0> 0x3f68:w\n"
                    "add.sat (M1_NM,32) PU(6,1)<2> (-)TTW(25,0)<1;1,0> 0x3f68:w\n"
                    "add.sat (M1_NM,32) PU(7,0)<2> (-)TTW(28,0)<1;1,0> 0x3f68:w\n"
                    "add.sat (M1_NM,32) PU(7,1)<2> (-)TTW(29,0)<1;1,0> 0x3f68:w\n"
                    "add.sat (M1_NM,32) PU(8,0)<2> (-)TTW(2,0)<1;1,0> 0x3f68:w\n"
                    "add.sat (M1_NM,32) PU(8,1)<2> (-)TTW(3,0)<1;1,0> 0x3f68:w\n"
                    "add.sat (M1_NM,32) PU(9,0)<2> (-)TTW(6,0)<1;1,0> 0x3f68:w\n"
                    "add.sat (M1_NM,32) PU(9,1)<2> (-)TTW(7,0)<1;1,0> 0x3f68:w\n"
                    "add.sat (M1_NM,32) PU(10,0)<2> (-)TTW(10,0)<1;1,0> 0x3f68:w\n"
                    "add.sat (M1_NM,32) PU(10,1)<2> (-)TTW(11,0)<1;1,0> 0x3f68:w\n"
                    "add.sat (M1_NM,32) PU(11,0)<2> (-)TTW(14,0)<1;1,0> 0x3f68:w\n"
                    "add.sat (M1_NM,32) PU(11,1)<2> (-)TTW(15,0)<1;1,0> 0x3f68:w\n"
                    "add.sat (M1_NM,32) PU(12,0)<2> (-)TTW(18,0)<1;1,0> 0x3f68:w\n"
                    "add.sat (M1_NM,32) PU(12,1)<2> (-)TTW(19,0)<1;1,0> 0x3f68:w\n"
                    "add.sat (M1_NM,32) PU(13,0)<2> (-)TTW(22,0)<1;1,0> 0x3f68:w\n"
                    "add.sat (M1_NM,32) PU(13,1)<2> (-)TTW(23,0)<1;1,0> 0x3f68:w\n"
                    "add.sat (M1_NM,32) PU(14,0)<2> (-)TTW(26,0)<1;1,0> 0x3f68:w\n"
                    "add.sat (M1_NM,32) PU(14,1)<2> (-)TTW(27,0)<1;1,0> 0x3f68:w\n"
                    "add.sat (M1_NM,32) PU(15,0)<2> (-)TTW(30,0)<1;1,0> 0x3f68:w\n"
                    "add.sat (M1_NM,32) PU(15,1)<2> (-)TTW(31,0)<1;1,0> 0x3f68:w\n"
                  : "mad (M1_NM,32) TTU(0,0)<1> TTU(0,0)<1;1,0> IM(0,0)<0;1,0> "
                    "IM(0,1)<0;1,0>\n"
                    "mad (M1_NM,32) TTU(4,0)<1> TTU(4,0)<1;1,0> IM(0,0)<0;1,0> "
                    "IM(0,1)<0;1,0>\n"
                    "mad (M1_NM,32) TTU(8,0)<1> TTU(8,0)<1;1,0> IM(0,0)<0;1,0> "
                    "IM(0,1)<0;1,0>\n"
                    "mad (M1_NM,32) TTU(12,0)<1> TTU(12,0)<1;1,0> IM(0,0)<0;1,0> "
                    "IM(0,1)<0;1,0>\n"
                    "mad (M1_NM,32) TTU(16,0)<1> TTU(16,0)<1;1,0> IM(0,0)<0;1,0> "
                    "IM(0,1)<0;1,0>\n"
                    "mad (M1_NM,32) TTU(20,0)<1> TTU(20,0)<1;1,0> IM(0,0)<0;1,0> "
                    "IM(0,1)<0;1,0>\n"
                    "mad (M1_NM,32) TTU(24,0)<1> TTU(24,0)<1;1,0> IM(0,0)<0;1,0> "
                    "IM(0,1)<0;1,0>\n"
                    "mad (M1_NM,32) TTU(28,0)<1> TTU(28,0)<1;1,0> IM(0,0)<0;1,0> "
                    "IM(0,1)<0;1,0>\n"
                    "mad (M1_NM,32) TTU(1,0)<1> TTU(1,0)<1;1,0> IM(0,0)<0;1,0> "
                    "IM(0,1)<0;1,0>\n"
                    "mad (M1_NM,32) TTU(5,0)<1> TTU(5,0)<1;1,0> IM(0,0)<0;1,0> "
                    "IM(0,1)<0;1,0>\n"
                    "mad (M1_NM,32) TTU(9,0)<1> TTU(9,0)<1;1,0> IM(0,0)<0;1,0> "
                    "IM(0,1)<0;1,0>\n"
                    "mad (M1_NM,32) TTU(13,0)<1> TTU(13,0)<1;1,0> IM(0,0)<0;1,0> "
                    "IM(0,1)<0;1,0>\n"
                    "mad (M1_NM,32) TTU(17,0)<1> TTU(17,0)<1;1,0> IM(0,0)<0;1,0> "
                    "IM(0,1)<0;1,0>\n"
                    "mad (M1_NM,32) TTU(21,0)<1> TTU(21,0)<1;1,0> IM(0,0)<0;1,0> "
                    "IM(0,1)<0;1,0>\n"
                    "mad (M1_NM,32) TTU(25,0)<1> TTU(25,0)<1;1,0> IM(0,0)<0;1,0> "
                    "IM(0,1)<0;1,0>\n"
                    "mad (M1_NM,32) TTU(29,0)<1> TTU(29,0)<1;1,0> IM(0,0)<0;1,0> "
                    "IM(0,1)<0;1,0>\n"
                    "mad (M1_NM,32) TTU(2,0)<1> TTU(2,0)<1;1,0> IM(0,0)<0;1,0> "
                    "IM(0,1)<0;1,0>\n"
                    "mad (M1_NM,32) TTU(6,0)<1> TTU(6,0)<1;1,0> IM(0,0)<0;1,0> "
                    "IM(0,1)<0;1,0>\n"
                    "mad (M1_NM,32) TTU(10,0)<1> TTU(10,0)<1;1,0> IM(0,0)<0;1,0> "
                    "IM(0,1)<0;1,0>\n"
                    "mad (M1_NM,32) TTU(14,0)<1> TTU(14,0)<1;1,0> IM(0,0)<0;1,0> "
                    "IM(0,1)<0;1,0>\n"
                    "mad (M1_NM,32) TTU(18,0)<1> TTU(18,0)<1;1,0> IM(0,0)<0;1,0> "
                    "IM(0,1)<0;1,0>\n"
                    "mad (M1_NM,32) TTU(22,0)<1> TTU(22,0)<1;1,0> IM(0,0)<0;1,0> "
                    "IM(0,1)<0;1,0>\n"
                    "mad (M1_NM,32) TTU(26,0)<1> TTU(26,0)<1;1,0> IM(0,0)<0;1,0> "
                    "IM(0,1)<0;1,0>\n"
                    "mad (M1_NM,32) TTU(30,0)<1> TTU(30,0)<1;1,0> IM(0,0)<0;1,0> "
                    "IM(0,1)<0;1,0>\n"
                    "mad (M1_NM,32) TTU(3,0)<1> TTU(3,0)<1;1,0> IM(0,0)<0;1,0> "
                    "IM(0,1)<0;1,0>\n"
                    "mad (M1_NM,32) TTU(7,0)<1> TTU(7,0)<1;1,0> IM(0,0)<0;1,0> "
                    "IM(0,1)<0;1,0>\n"
                    "mad (M1_NM,32) TTU(11,0)<1> TTU(11,0)<1;1,0> IM(0,0)<0;1,0> "
                    "IM(0,1)<0;1,0>\n"
                    "mad (M1_NM,32) TTU(15,0)<1> TTU(15,0)<1;1,0> IM(0,0)<0;1,0> "
                    "IM(0,1)<0;1,0>\n"
                    "mad (M1_NM,32) TTU(19,0)<1> TTU(19,0)<1;1,0> IM(0,0)<0;1,0> "
                    "IM(0,1)<0;1,0>\n"
                    "mad (M1_NM,32) TTU(23,0)<1> TTU(23,0)<1;1,0> IM(0,0)<0;1,0> "
                    "IM(0,1)<0;1,0>\n"
                    "mad (M1_NM,32) TTU(27,0)<1> TTU(27,0)<1;1,0> IM(0,0)<0;1,0> "
                    "IM(0,1)<0;1,0>\n"
                    "mad (M1_NM,32) TTU(31,0)<1> TTU(31,0)<1;1,0> IM(0,0)<0;1,0> "
                    "IM(0,1)<0;1,0>\n"
                    "fcvt (M1_NM,32) P(0,0)<1> PRH(0,0)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(0,32)<1> PRH(0,16)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(1,0)<1> PRH(4,0)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(1,32)<1> PRH(4,16)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(2,0)<1> PRH(8,0)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(2,32)<1> PRH(8,16)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(3,0)<1> PRH(12,0)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(3,32)<1> PRH(12,16)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(4,0)<1> PRH(16,0)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(4,32)<1> PRH(16,16)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(5,0)<1> PRH(20,0)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(5,32)<1> PRH(20,16)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(6,0)<1> PRH(24,0)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(6,32)<1> PRH(24,16)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(7,0)<1> PRH(28,0)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(7,32)<1> PRH(28,16)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(8,0)<1> PRH(2,0)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(8,32)<1> PRH(2,16)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(9,0)<1> PRH(6,0)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(9,32)<1> PRH(6,16)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(10,0)<1> PRH(10,0)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(10,32)<1> PRH(10,16)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(11,0)<1> PRH(14,0)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(11,32)<1> PRH(14,16)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(12,0)<1> PRH(18,0)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(12,32)<1> PRH(18,16)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(13,0)<1> PRH(22,0)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(13,32)<1> PRH(22,16)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(14,0)<1> PRH(26,0)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(14,32)<1> PRH(26,16)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(15,0)<1> PRH(30,0)<32;16,1>\n"
                    "fcvt (M1_NM,32) P(15,32)<1> PRH(30,16)<32;16,1>\n";
      constexpr std::string_view sum =
          "dpas.hf8.hf8.8.8 (M1, 16) SA0.0 SA0.0 OB.0 PA0(0,0)\n"
          "dpas.hf8.hf8.8.8 (M1, 16) SA1.0 SA1.0 OB.0 PA1(0,0)\n"
          "dpas.hf8.hf8.8.8 (M1, 16) SA0.0 SA0.0 OB.0 PA2(0,0)\n"
          "dpas.hf8.hf8.8.8 (M1, 16) SA1.0 SA1.0 OB.0 PA3(0,0)\n"
          "}\n";
      std::array<char, exp_decl.size() + pdecl.size() + exp.size() +
                     pack.size() + sum.size()> code{};
      auto out = code.begin();
      for (auto part : {exp_decl, pdecl, exp, pack, sum})
        for (char c : part)
          *out++ = c;
      return code;
    }();
    asm volatile((std::string_view{visa.data(), visa.size()})
                 : "=rw"(pv), "+rw"(sv)
                 : "rw"(S[0]), "rw"(S[1]), "rw"(S[2]), "rw"(S[3]), "rw"(S[4]),
                   "rw"(S[5]), "rw"(S[6]), "rw"(S[7]), "rw"(rm), "rw"(da),
                   "rw.u"(ca), "rw.u"(im), "rw"(ob));
#else
    (void)pv;
    (void)sv;
    (void)S;
    (void)rm;
    (void)da;
    (void)ca;
    (void)im;
    (void)ob;
#endif
  }

  // Single step of blocked softmax. Returns the accumulator rescale factors, a
  // subgroup-uniform flag that is false when no lane produced a new row maximum
  // (letting the caller skip the numerator and denominator rescale).
  CUTLASS_DEVICE
  auto
  softmax(FragS    & tS,          // Softmax src/dst block
          FragSRow & tS_max) {    // Softmax row-wise max accumulator
    /* Compute row-wise maxima for this block */
    auto tS_bmax = reduce<1, ReduceMode::Full, /*EnableFast64Rows=*/!CausalMask>(tS, sycl::maximum<void>{});

    FragSRow rescale;
    // subgroup_any_less() fuses the compare + cross-lane "any" into a single hardware
    // instruction (see upstream xe_fmha_fwd_mainloop.hpp), cheaper than a scalar OR
    // followed by a separate sycl::any_of_group() reduction.
    // Option A: dynamic per-row P scale folded into the softmax anchor.
    // The PV GEMM still consumes P with a UE8M0 scale of one, so P must stay
    // below the E4M3 max of 448.  Instead of a fixed max slack, choose a
    // per-row exponent e such that
    //     exp2(block_max - true_max - e) <= 448,
    // and use eff_max = true_max + e as the exponent anchor.  The payload is
    // then P / 2^e; the factor cancels between the PV accumulator and the row
    // sum, and LSE remains eff_max + log2(sum).  tS_true keeps the true
    // running max needed to choose e; tS_max becomes the effective anchor.
    // The effective anchor is monotonic, so the existing lazy rescale branch
    // still skips the 128-mul tArA rescale when it does not move.
    constexpr ElementS kLog2E4M3Max = ElementS(8.8f);  // log2(448), small margin
    constexpr ElementS kMinScaleExp = ElementS(-127.0f);
    constexpr ElementS kMaxScaleExp = ElementS(127.0f);
    uint32_t subgroup_needs_rescale = 0;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS_max.size(); i++) {
      ElementS const block_max = params.scale * tS_bmax(i);
      ElementS const true_max = sycl::max(tS_true(i), block_max);
      ElementS e = sycl::ceil(block_max - true_max - kLog2E4M3Max);
      e = sycl::max(e, kMinScaleExp);
      e = sycl::min(e, kMaxScaleExp);
      ElementS const eff_candidate = true_max + e;
      ElementS const eff_max = sycl::max(tS_max(i), eff_candidate);
      subgroup_needs_rescale |= MHA_NAMESPACE::collective::subgroup_any_less(tS_max(i), eff_max);
      rescale(i) = sycl::native::exp2(tS_max(i) - eff_max);
      tS_max(i) = eff_max;
      tS_true(i) = true_max;
    }

    /* Scale S and subtract maxima, then exponentiate. The Schraudolph form
       folds 2^23 into both the scale and the max bias, so the existing
       per-element mad carries the affine part and only a saturating
       float->uint convert remains (same trick as v3 pure / Try147). */
    ElementS const qk_scale_schraudolph = params.scale * ElementS(8388608.0f);
    if constexpr (SAGE_V2_FUSED_P) return cute::make_tuple(rescale, subgroup_needs_rescale);
    FragSRow tS_max_schraudolph;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS_max.size(); i++)
      tS_max_schraudolph(i) = tS_max(i) * ElementS(8388608.0f) - ElementS(1064866805.0f);
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS.size(); i++)
      tS(i) = qk_scale_schraudolph * tS(i) - broadcast<0>(tS_max_schraudolph, tS, i);
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS.size(); i++)
      tS(i) = schraudolph_saturating_bits(tS(i));

    return cute::make_tuple(rescale, subgroup_needs_rescale);
  }
};

} // namespace sageattn::detail

/////////////////////////////////////////////////////////////////////////////////////////////////
