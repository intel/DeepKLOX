/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// mhc_pre_delayed: a private copy of origin/main's mhc_pre kernels and host
// path, kept separate from mhc_pre.cpp so the Xe3P retune of the standard
// mhc_pre (split-K count, Stage2 reduction order) cannot change delayed
// mHC numerics. Outputs stay bitwise identical to that implementation.
// DeepSeek V4 MHC pre-processing kernel with Split-K optimization.
//
// Two-path design:
//   Small M (< MhcPrePolicy::delayed_small_max_tokens): vector dot-product path
//     → standalone Stage 2
//
//   Large M (otherwise): run the policy-selected Split-K GEMM
//     + fused Reduce+Stage2
//     Current MhcPrePolicy default: BF16x2, split-K=16.
//     Pass 1: 3D nd_range GEMM kernel (N-groups, M-groups, n_splits)
//       - Each WG computes partial GEMM + partial sqrsum over K/n_splits tiles
//       - Writes partial_C to workspace_c[n_splits × M_padded, 24]
//       - Writes partial_sqrsum to workspace_sqr[n_splits × M_padded]
//     Pass 2: Fused Reduce + Stage 2 (1 WG per token, configurable threads)
//       - Phase 0: reduce partial_C and partial_sqrsum, apply RMS-norm → mixes in SLM
//       - Phase 1: sigmoid + Sinkhorn (SG0 only)
//       - Phase 2: layer_input = sum(pre_mix * residual, dim=HC)
//
// Delayed mHC (DeepSeek V4.1, pre_mix_out != nullptr): Phase 1 stores this
// block's pre_mix to pre_mix_out (next_pre_mix) and Phase 2 collapses with the
// pre_mix carried from the previous sublayer (pre_mix_in), or selects residual
// stream 0 when pre_mix_in is null. post_mix/comb_mix are unchanged.
//
// Key advantages vs non-split-K:
//   - Split-K fills GPU cores for all M values (all XE-cores)
//   - Fused reduce+Stage2 eliminates intermediate rms_mixes global memory traffic
//   - The MHC pre policy selects a Split-K factor of 16 for its GEMM invocation
//
// Data flow:
//   residual[M,HC,H] bf16 --+-- SplitK GEMM --> workspace_c[n_splits*M,24] fp32
//   fn[24,K] fp32 ----------+                   workspace_sqr[n_splits*M] fp32
//                                                       |
//   residual[M,HC,H] bf16 ---- Fused Reduce+Stage2 --> post_mix, comb_mix, layer_input

#include <ATen/ATen.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/util/Optional.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cute/util/compat.hpp>

#include "mhc_common.h"
#include "mhc_pre_policy.h"
#include "../register_policy.h"
#include "../sycl_launch.h"
#include "../utils.h"

#include <cute/algorithm/subgroup_algorithms.hpp>
#include <cute/tensor.hpp>

#include <cstdint>
#include <limits>
#include <string>

#if defined(__clang__)
  #pragma clang diagnostic ignored "-Wpass-failed"
#endif

using namespace cute;
using deepklox::mhc::GemmAlgo;
using deepklox::mhc::MhcPrePolicy;

namespace mhc_pre_delayed_detail {

namespace {

// ===========================================================================
// BF16x2 GEMM policy: BLK_M=64, BLK_N=32, BLK_K=32,
// 8×1 SGs (128 threads), pf=14
// ===========================================================================
struct GemmBf16x2Policy {
    using WGTile   = Shape<_64, _32, _32>;
    using SGLayout = Layout<Shape<_8, _1, _1>, Stride<_1, _0, _0>>;
    static constexpr int block_m = 64;
    static constexpr int sg_m = 8;
    static constexpr int sg_n = 1;
    static constexpr int prefetch_dist = 14;
};

// TF32 GEMM policy from main: BLK_M=16, BLK_N=32, BLK_K=32,
// 1×2 SGs (32 threads), pf=3.
struct GemmTf32Policy {
    using WGTile   = Shape<_16, _32, _32>;
    using SGLayout = Layout<Shape<_1, _2, _1>, Stride<_2, _1, _0>>;
    static constexpr int block_m = 16;
    static constexpr int sg_m = 1;
    static constexpr int sg_n = 2;
    static constexpr int prefetch_dist = 3;
};

// ===========================================================================
// BF16x2 Split-K GEMM + sqrsum device function
//
// Each WG computes partial GEMM and partial sqrsum over [k_start, k_end).
// Results are written to workspace buffers for later reduction. With SG_N=1,
// each subgroup reuses one A fragment while the MMA iterates over both N16
// output tiles in registers.
//
// Uses 3D nd_range: dim0=N-groups(=1), dim1=M-groups, dim2=split-K groups.
// ===========================================================================
template <int PrefetchDist,
          class ATensor, class BHiTensor, class BLoTensor, class WSTensor,
          class TiledMMA>
void
mhc_pre_splitk_device(ATensor   const& A,          // (M, K) bf16
                      BHiTensor const& B_hi,       // (N, K) bf16
                      BLoTensor const& B_lo,       // (N, K) bf16
                      WSTensor       & WS,         // (n_splits * M_padded, N) fp32
                      float*           ws_sqr,     // [n_splits * M_padded] fp32
                      TiledMMA  const& mma,
                      int              n_splits,
                      int              num_wg_m,
                      int              M)
{
    auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    auto sg   = sycl::ext::oneapi::this_work_item::get_sub_group();
    auto wg_n     = int(item.get_group(0));   // N direction (always 0)
    auto wg_m     = int(item.get_group(1));   // M direction
    auto split_id = int(item.get_group(2));   // split-K direction
    auto local_id = int(item.get_local_id(0));

    /* Compute K-tile range for this split */
    auto wg_tile = mma.tile_mnk();
    int total_k_tiles = ceil_div(shape<1>(A), get<2>(wg_tile));
    int k_tiles_per_split = total_k_tiles / n_splits;
    int k_remainder = total_k_tiles % n_splits;
    int k_start, k_end;
    if (split_id < k_remainder) {
        k_start = split_id * (k_tiles_per_split + 1);
        k_end   = k_start + k_tiles_per_split + 1;
    } else {
        k_start = k_remainder * (k_tiles_per_split + 1)
                + (split_id - k_remainder) * k_tiles_per_split;
        k_end   = k_start + k_tiles_per_split;
    }

    /* Workspace WG-M coordinate: splits are stacked along M */
    int wg_m_ws = split_id * num_wg_m + wg_m;
    int BLK_M = int(get<0>(wg_tile));
    int M_padded = num_wg_m * BLK_M;

    /* Create proxy coordinate tensors */
    Tensor cA   = make_identity_tensor(A.shape());     // (M, K)
    Tensor cBHi = make_identity_tensor(B_hi.shape());  // (N, K)
    Tensor cBLo = make_identity_tensor(B_lo.shape());  // (N, K)
    Tensor cWS = make_identity_tensor(WS.shape());   // (n_splits * M_padded, N)

    /* Tile A and B using actual wg_m (same rows for all splits) */
    Tensor gA   = local_tile(cA,   select<0,2>(wg_tile), make_coord(wg_m, _));
    Tensor gBHi = local_tile(cBHi, select<1,2>(wg_tile), make_coord(wg_n, _));
    Tensor gBLo = local_tile(cBLo, select<1,2>(wg_tile), make_coord(wg_n, _));

    /* Tile workspace using wg_m_ws (offset by split_id) */
    auto wg_coord_ws = make_coord(wg_m_ws, wg_n, 0);
    Tensor gWS = local_tile(cWS, wg_tile, wg_coord_ws, Step<_1, _1, X>{});

    /* Create block 2D TiledCopies */
    auto copy_a    = make_block_2d_copy_A(mma, A);
    auto copy_b_hi = make_block_2d_copy_B(mma, B_hi);
    auto copy_b_lo = make_block_2d_copy_B(mma, B_lo);
    auto copy_c = make_block_2d_copy_D(mma, WS);

    /* Slice TiledCopy/TiledMMA to thread level */
    auto thr_mma    =    mma.get_slice(local_id);
    auto thr_copy_a = copy_a.get_slice(local_id);
    auto thr_copy_b_hi = copy_b_hi.get_slice(local_id);
    auto thr_copy_b_lo = copy_b_lo.get_slice(local_id);

    /* Register fragments for MMA */
    auto tCrA = thr_mma.partition_sg_fragment_A(gA(_, _, 0));
    auto tCrBHi = thr_mma.partition_sg_fragment_B(gBHi(_, _, 0));
    auto tCrBLo = thr_mma.partition_sg_fragment_B(gBLo(_, _, 0));

    /* Register fragments for copies */
    auto tArA = thr_copy_a.partition_sg_fragment_D(gA(_, _, 0));
    auto tBrBHi = thr_copy_b_hi.partition_sg_fragment_D(gBHi(_, _, 0));
    auto tBrBLo = thr_copy_b_lo.partition_sg_fragment_D(gBLo(_, _, 0));

    /* Partition global tensor for copies */
    Tensor tAgA = thr_copy_a.partition_S(gA);
    Tensor tBHiGBHi = thr_copy_b_hi.partition_S(gBHi);
    Tensor tBLoGBLo = thr_copy_b_lo.partition_S(gBLo);

    /* Partition workspace output */
    Tensor tCrCHi = partition_fragment_C(mma, select<0,1>(wg_tile));
    Tensor tCrCLo = partition_fragment_C(mma, select<0,1>(wg_tile));
    Tensor tCgC = thr_mma.partition_C(gWS);

    /* Prefetch setup */
    auto prefetch_a = make_block_2d_prefetch(copy_a);
    auto prefetch_b_hi = make_block_2d_prefetch(copy_b_hi);
    auto prefetch_b_lo = make_block_2d_prefetch(copy_b_lo);

    auto thr_prefetch_A = prefetch_a.get_slice(local_id);
    auto thr_prefetch_BHi = prefetch_b_hi.get_slice(local_id);
    auto thr_prefetch_BLo = prefetch_b_lo.get_slice(local_id);

    auto pAgA = thr_prefetch_A.partition_S(gA);
    auto pBHiGBHi = thr_prefetch_BHi.partition_S(gBHi);
    auto pBLoGBLo = thr_prefetch_BLo.partition_S(gBLo);

    constexpr int prefetch_dist = PrefetchDist;
    static constexpr auto SG_K = get<2>(wg_tile);

    /* Build one block2D payload per copy atom at this split's first K tile.
       The K-loop only advances their Y coordinates instead of rebuilding
       payloads from coordinate tensors on every load and prefetch. */
    auto prepared_a  = prepare_payloads(copy_a, tAgA(_, _, _, k_start));
    auto prepared_b_hi = prepare_payloads(copy_b_hi, tBHiGBHi(_, _, _, k_start));
    auto prepared_b_lo = prepare_payloads(copy_b_lo, tBLoGBLo(_, _, _, k_start));
    auto prepared_pa = prepare_payloads(prefetch_a, pAgA(_, _, _, k_start));
    auto prepared_pb_hi = prepare_payloads(prefetch_b_hi, pBHiGBHi(_, _, _, k_start));
    auto prepared_pb_lo = prepare_payloads(prefetch_b_lo, pBLoGBLo(_, _, _, k_start));

    // The M8 x K32 copy-A fragment gives each lane two K values for every
    // M row. Keep one accumulator per row, then reduce each row across the
    // subgroup after the K loop.
    static constexpr int rows_per_sg =
        GemmBf16x2Policy::block_m / GemmBf16x2Policy::sg_m;
    float local_sqr_sum[rows_per_sg];
    CUTE_UNROLL
    for (int i = 0; i < rows_per_sg; ++i) {
        local_sqr_sum[i] = 0.f;
    }

    // GEMM K-loop + sqrsum accumulation. All fragments and accumulators are
    // thread-private, so no workgroup synchronization is required here.

    clear(tCrCHi);
    clear(tCrCLo);

    /* Prefetch warmup from k_start */
    CUTE_UNROLL
    for (int i = 0; i < prefetch_dist && k_start + i < k_end; i++,
             prepared_pa += SG_K,
             prepared_pb_hi += SG_K, prepared_pb_lo += SG_K) {
        prefetch(prefetch_a, prepared_pa);
        prefetch(prefetch_b_hi, prepared_pb_hi);
        prefetch(prefetch_b_lo, prepared_pb_lo);
    }

    /* Main loop over K tiles [k_start, k_end) */
    for (int k_tile = k_start; k_tile < k_end; k_tile++,
             prepared_a += SG_K,
             prepared_b_hi += SG_K, prepared_b_lo += SG_K,
             prepared_pa += SG_K,
             prepared_pb_hi += SG_K, prepared_pb_lo += SG_K) {
        copy(copy_a, prepared_a, tArA);
        copy(copy_b_hi, prepared_b_hi, tBrBHi);
        copy(copy_b_lo, prepared_b_lo, tBrBLo);

        if (k_tile + prefetch_dist < k_end) {
            prefetch(prefetch_a, prepared_pa);
            prefetch(prefetch_b_hi, prepared_pb_hi);
            prefetch(prefetch_b_lo, prepared_pb_lo);
        }

        reorder(tArA, tCrA);
        reorder(tBrBHi, tCrBHi);
        reorder(tBrBLo, tCrBLo);

        // sqrsum: accumulate squared values from copy-A fragment
        CUTE_UNROLL
        for (int frag_idx = 0; frag_idx < tArA.size(); frag_idx++) {
            float val = static_cast<float>(tArA(frag_idx));
            local_sqr_sum[frag_idx % rows_per_sg] += val * val;
        }

        // Reuse the same A fragment for the high and low BF16 parts of B.
        gemm(mma, tCrA, tCrBHi, tCrCHi);
        gemm(mma, tCrA, tCrBLo, tCrCLo);
    }

    CUTE_UNROLL
    for (int i = 0; i < tCrCHi.size(); ++i) {
        tCrCHi(i) += tCrCLo(i);
    }

    /* Write partial GEMM result to workspace */
    copy(copy_c, tCrCHi, tCgC);

    /* Every lane owns a K portion of all eight rows. */
    float reduced_sqr_sum[rows_per_sg];
    CUTE_UNROLL
    for (int row = 0; row < rows_per_sg; ++row) {
        reduced_sqr_sum[row] =
            sycl::reduce_over_group(sg, local_sqr_sum[row], sycl::plus<float>{});
    }

    /* With SG_N=1, every subgroup owns a unique M tile. */
    int sg_id = sg.get_group_id();
    int lane  = sg.get_local_id()[0];
    if (sg_id % GemmBf16x2Policy::sg_n == 0) {
        int sg_m = sg_id / GemmBf16x2Policy::sg_n;
        int m_row = wg_m * BLK_M + sg_m * rows_per_sg + lane;
        if (lane < rows_per_sg && m_row < M) {
            ws_sqr[split_id * M_padded + m_row] = reduced_sqr_sum[lane];
        }
    }
}

// TF32 device kernel restored to the implementation on main.
template <int PrefetchDist,
          class ATensor, class BTensor, class WSTensor,
          class TiledMMA>
void
mhc_pre_splitk_tf32_device(ATensor   const& A,          // (M, K) bf16
                           BTensor   const& B,          // (N, K) fp32
                           WSTensor       & WS,         // (n_splits * M_padded, N) fp32
                           float*           ws_sqr,     // [n_splits * M_padded] fp32
                           TiledMMA  const& mma,
                           int              n_splits,
                           int              num_wg_m,
                           int              M)
{
    auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    auto sg   = sycl::ext::oneapi::this_work_item::get_sub_group();
    auto wg_n     = int(item.get_group(0));   // N direction (always 0)
    auto wg_m     = int(item.get_group(1));   // M direction
    auto split_id = int(item.get_group(2));   // split-K direction
    auto local_id = int(item.get_local_id(0));

    /* Compute K-tile range for this split */
    auto wg_tile = mma.tile_mnk();
    int total_k_tiles = ceil_div(shape<1>(A), get<2>(wg_tile));
    int k_tiles_per_split = total_k_tiles / n_splits;
    int k_remainder = total_k_tiles % n_splits;
    int k_start, k_end;
    if (split_id < k_remainder) {
        k_start = split_id * (k_tiles_per_split + 1);
        k_end   = k_start + k_tiles_per_split + 1;
    } else {
        k_start = k_remainder * (k_tiles_per_split + 1)
                + (split_id - k_remainder) * k_tiles_per_split;
        k_end   = k_start + k_tiles_per_split;
    }

    /* Workspace WG-M coordinate: splits are stacked along M */
    int wg_m_ws = split_id * num_wg_m + wg_m;
    int BLK_M = int(get<0>(wg_tile));
    int M_padded = num_wg_m * BLK_M;

    /* Create proxy coordinate tensors */
    Tensor cA  = make_identity_tensor(A.shape());    // (M, K)
    Tensor cB  = make_identity_tensor(B.shape());    // (N, K)
    Tensor cWS = make_identity_tensor(WS.shape());   // (n_splits * M_padded, N)

    /* Tile A and B using actual wg_m (same rows for all splits) */
    Tensor gA = local_tile(cA, select<0,2>(wg_tile), make_coord(wg_m, _));
    Tensor gB = local_tile(cB, select<1,2>(wg_tile), make_coord(wg_n, _));

    /* Tile workspace using wg_m_ws (offset by split_id) */
    auto wg_coord_ws = make_coord(wg_m_ws, wg_n, 0);
    Tensor gWS = local_tile(cWS, wg_tile, wg_coord_ws, Step<_1, _1, X>{});

    /* Create block 2D TiledCopies */
    auto copy_a = make_block_2d_copy_A(mma, A);
    auto copy_b = make_block_2d_copy_B(mma, B);
    auto copy_c = make_block_2d_copy_D(mma, WS);

    /* Slice TiledCopy/TiledMMA to thread level */
    auto thr_mma    = mma.get_slice(local_id);
    auto thr_copy_a = copy_a.get_slice(local_id);
    auto thr_copy_b = copy_b.get_slice(local_id);

    /* Register fragments for MMA */
    auto tCrA = thr_mma.partition_sg_fragment_A(gA(_, _, 0));
    auto tCrB = thr_mma.partition_sg_fragment_B(gB(_, _, 0));

    /* Register fragments for copies */
    auto tArA = thr_copy_a.partition_sg_fragment_D(gA(_, _, 0));
    auto tBrB = thr_copy_b.partition_sg_fragment_D(gB(_, _, 0));

    /* Partition global tensor for copies */
    Tensor tAgA = thr_copy_a.partition_S(gA);
    Tensor tBgB = thr_copy_b.partition_S(gB);

    /* Partition workspace output */
    Tensor tCrC = partition_fragment_C(mma, select<0,1>(wg_tile));
    Tensor tCgC = thr_mma.partition_C(gWS);

    /* Prefetch setup */
    auto prefetch_a = make_block_2d_prefetch(copy_a);
    auto prefetch_b = make_block_2d_prefetch(copy_b);

    auto thr_prefetch_A = prefetch_a.get_slice(local_id);
    auto thr_prefetch_B = prefetch_b.get_slice(local_id);

    auto pAgA = thr_prefetch_A.partition_S(gA);
    auto pBgB = thr_prefetch_B.partition_S(gB);

    constexpr int prefetch_dist = PrefetchDist;

    // sqrsum: per M-row accumulation from copy-A fragment
    auto local_sqr_sum = cute::make_subgroup_tensor(
        make_tensor<float>(tArA.layout()),
        tArA.tv_layout()
    );
    CUTE_UNROLL
    for (int i = 0; i < local_sqr_sum.size(); i++) {
        local_sqr_sum(i) = 0.f;
    }

    // GEMM K-loop + sqrsum accumulation
    static constexpr SPIRVScope barrier_scope = ScopeWorkgroup;

    clear(tCrC);

    /* Prefetch warmup from k_start */
    int k_tile_prefetch = k_start;
    CUTE_UNROLL
    for (int i = 0; i < prefetch_dist && k_tile_prefetch < total_k_tiles;
         i++, k_tile_prefetch++) {
        prefetch(prefetch_a, pAgA(_, _, _, k_tile_prefetch));
        prefetch(prefetch_b, pBgB(_, _, _, k_tile_prefetch));
    }

    /* Main loop over K tiles [k_start, k_end) */
    for (int k_tile = k_start; k_tile < k_end; k_tile++, k_tile_prefetch++) {
        barrier_arrive(barrier_scope);

        copy(copy_a, tAgA(_, _, _, k_tile), tArA);
        copy(copy_b, tBgB(_, _, _, k_tile), tBrB);

        if (k_tile_prefetch < total_k_tiles) {
            prefetch(prefetch_a, pAgA(_, _, _, k_tile_prefetch));
            prefetch(prefetch_b, pBgB(_, _, _, k_tile_prefetch));
        }

        reorder(tArA, tCrA);
        reorder(tBrB, tCrB);

        CUTE_UNROLL
        for (int frag_idx = 0; frag_idx < tArA.size(); ++frag_idx) {
            float val = static_cast<float>(tArA(frag_idx));
            local_sqr_sum(frag_idx) += val * val;
        }

        gemm(mma, tCrA, tCrB, tCrC);

        barrier_wait(barrier_scope);
    }

    /* Write partial GEMM result to workspace */
    copy(copy_c, tCrC, tCgC);

    /* Reduce sqrsum along K (mode 1) → 1 value per M-row per lane */
    constexpr auto tv_layout = local_sqr_sum.tv_layout();
    constexpr auto coshape = atuple_coshape(tv_layout);
    auto tmp = cute::make_subgroup_tensor(
        make_tensor<float>(local_sqr_sum.layout()),
        make_layout(
            coshape,
            make_stride(E<0>{}, E<1>{})
        )
    );
    reorder(local_sqr_sum, tmp);
    auto reduced = cute::reduce<1>(tmp, sycl::plus<void>{});

    /* Write partial sqrsum to workspace (SG 0 only) */
    int sg_id = sg.get_group_id();
    int lane  = sg.get_local_id()[0];
    if (sg_id == 0) {
        int m_row = wg_m * BLK_M + lane;
        if (m_row < M) {
            ws_sqr[split_id * M_padded + m_row] = reduced(0);
        }
    }
}

template <int GrfSize>
class MhcPreSplitKGemm;
template <int GrfSize>
class MhcPreSplitKGemmTf32;
template <int GrfSize>
class MhcPreBSplit;
template <int GrfSize, int WgThreads>
class MhcPreFusedReduceStage2;

using bf16 = sycl::ext::oneapi::bfloat16;

using deepklox::mhc::aligned_vec;

template <int GrfSize, int BlockN, int NSplits>
class MhcPreStage1Vector;

static inline float sigmoid(float x) {
    return 1.f / (1.f + sycl::native::exp(-x));
}

// Delayed mHC collapses with the pre-mix carried from the previous sublayer,
// or selects residual stream 0 at model entry when none is carried.
template <int HC = 4>
static inline float mhc_delayed_collapse_coeff(
    const float* pre_mix_in, int64_t tok, int lane) {
    if (pre_mix_in != nullptr)
        return pre_mix_in[tok * HC + lane];
    return lane == 0 ? 1.f : 0.f;
}

template <int GrfSize>
class MhcPreStage2;

static constexpr int MHC_PRE_FUSED_NORM_MAX_HIDDEN = 7168;

template <int HC, int VEC, int WG_THREADS, int SG_SIZE, int MAX_TILES,
          bool EXCLUDE_SG0 = false>
static inline void mhc_pre_write_layer_input_norm(
    const sycl::nd_item<1>& item,
    const sycl::sub_group& sg,
    const bf16* residual,
    const bf16* norm_weight,
    bf16* layer_input,
    float* norm_red,
    const float (&pre_mix)[HC],
    int64_t tok,
    int hidden_size,
    float norm_eps) {
    using vec_bf16_t = aligned_vec<bf16, VEC>;
    constexpr int NUM_SG = WG_THREADS / SG_SIZE;
    constexpr int WORKER_THREADS =
        EXCLUDE_SG0 ? WG_THREADS - SG_SIZE : WG_THREADS;
    constexpr int STRIDE = WORKER_THREADS * VEC;

    const int tid = item.get_local_id(0);
    const int sg_id = sg.get_group_id()[0];
    const int lane = sg.get_local_id()[0];
    // An out-of-range worker index makes SG0 skip both tile loops while it
    // still contributes zero to, and synchronizes at, the norm reduction.
    const int worker_tid = EXCLUDE_SG0 && sg_id == 0
        ? (hidden_size + VEC - 1) / VEC
        : (EXCLUDE_SG0 ? tid - SG_SIZE : tid);
    bf16 stash[MAX_TILES * VEC];
    float partial_sumsq = 0.f;

    #pragma unroll
    for (int tile = 0; tile < MAX_TILES; ++tile) {
        const int k = worker_tid * VEC + tile * STRIDE;
        if (k >= hidden_size)
            break;

        float acc[VEC];
        #pragma unroll
        for (int v = 0; v < VEC; ++v)
            acc[v] = 0.f;

        #pragma unroll
        for (int m = 0; m < HC; ++m) {
            auto rv = *reinterpret_cast<const vec_bf16_t*>(
                residual + (tok * HC + m) * hidden_size + k);
            #pragma unroll
            for (int v = 0; v < VEC; ++v)
                acc[v] += pre_mix[m] * float(rv.val[v]);
        }

        #pragma unroll
        for (int v = 0; v < VEC; ++v) {
            const bf16 value = static_cast<bf16>(acc[v]);
            stash[tile * VEC + v] = value;
            const float rounded = static_cast<float>(value);
            partial_sumsq += rounded * rounded;
        }
    }

    const float sg_sum = sycl::reduce_over_group(
        sg, partial_sumsq, sycl::plus<float>());
    if (lane == 0)
        norm_red[sg_id] = sg_sum;
    sycl::group_barrier(item.get_group());

    float total_sumsq = 0.f;
    #pragma unroll
    for (int i = 0; i < NUM_SG; ++i)
        total_sumsq += norm_red[i];
    const float inv_rms = sycl::native::rsqrt(
        total_sumsq / static_cast<float>(hidden_size) + norm_eps);

    #pragma unroll
    for (int tile = 0; tile < MAX_TILES; ++tile) {
        const int k = worker_tid * VEC + tile * STRIDE;
        if (k >= hidden_size)
            break;
        const auto weight = *reinterpret_cast<const vec_bf16_t*>(norm_weight + k);
        vec_bf16_t output;
        #pragma unroll
        for (int v = 0; v < VEC; ++v) {
            output.val[v] = static_cast<bf16>(
                static_cast<float>(stash[tile * VEC + v]) * inv_rms *
                static_cast<float>(weight.val[v]));
        }
        *reinterpret_cast<vec_bf16_t*>(layer_input + tok * hidden_size + k) = output;
    }
}

}  // namespace

// BF16x2-only preprocessing: split each FP32 B element into two BF16 values:
//   B_hi = bf16(B), B_lo = bf16(B - float(B_hi)).
// The GEMM computes A*B_hi and A*B_lo independently and adds the FP32
// accumulators, retaining substantially more of the original FP32 B mantissa
// than a single BF16 conversion.
template <int GrfSize>
void launch_mhc_pre_b_split(
    sycl::queue& q,
    const float* __restrict b,
    bf16* __restrict b_hi,
    bf16* __restrict b_lo,
    int64_t numel) {
    static constexpr int WG_THREADS = 256;
    // Amortize work-item scheduling and address calculation over wider vectors.
    // For fn[24, 4 * 4096], this launches 96 WGs rather than 384 with VEC=4.
    static constexpr int VEC = 16;
    using vec_f32_t = deepklox::mhc::aligned_vec<float, VEC>;
    using vec_bf16_t = deepklox::mhc::aligned_vec<bf16, VEC>;

    // A contiguous input can still have an unaligned storage offset. Keep a
    // scalar fallback instead of imposing a new alignment requirement on fn.
    const bool vector_aligned =
        reinterpret_cast<std::uintptr_t>(b) % alignof(vec_f32_t) == 0 &&
        reinterpret_cast<std::uintptr_t>(b_hi) % alignof(vec_bf16_t) == 0 &&
        reinterpret_cast<std::uintptr_t>(b_lo) % alignof(vec_bf16_t) == 0;
    const int64_t num_vecs = (numel + VEC - 1) / VEC;
    const int64_t num_wgs = (num_vecs + WG_THREADS - 1) / WG_THREADS;
    sycl::range<1> local(WG_THREADS);
    sycl::range<1> global(static_cast<size_t>(num_wgs * WG_THREADS));

    namespace syclex = sycl::ext::oneapi::experimental;
    struct Kernel {
        const float* __restrict b;
        bf16* __restrict b_hi;
        bf16* __restrict b_lo;
        int64_t numel;
        bool vector_aligned;
        int64_t num_vecs;

        auto get(syclex::properties_tag) const {
            return syclex::properties{
                syclex::sub_group_size<16>,
                DEEPKLOX_GRF_PROP(GrfSize)};
        }

        void operator()(sycl::nd_item<1> item) const {
            int64_t vec_idx = item.get_global_linear_id();
            if (vec_idx >= num_vecs)
                return;

            const int64_t offset = vec_idx * VEC;
            if (!vector_aligned || offset + VEC > numel) {
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    if (offset + i < numel) {
                        const float value = b[offset + i];
                        const bf16 hi = static_cast<bf16>(value);
                        b_hi[offset + i] = hi;
                        b_lo[offset + i] = static_cast<bf16>(
                            value - static_cast<float>(hi));
                    }
                }
                return;
            }

            auto src = *reinterpret_cast<const vec_f32_t*>(b + offset);
            vec_bf16_t hi;
            vec_bf16_t lo;
            #pragma unroll
            for (int i = 0; i < VEC; ++i) {
                hi.val[i] = static_cast<bf16>(src.val[i]);
                lo.val[i] = static_cast<bf16>(
                    src.val[i] - static_cast<float>(hi.val[i]));
            }
            *reinterpret_cast<vec_bf16_t*>(b_hi + offset) = hi;
            *reinterpret_cast<vec_bf16_t*>(b_lo + offset) = lo;
        }
    };
    deepklox::nd_launch<MhcPreBSplit<GrfSize>>(
        q, sycl::nd_range<1>(global, local),
        Kernel{b, b_hi, b_lo, numel, vector_aligned, num_vecs});
}

// ===========================================================================
// Fused Reduce + Stage 2
//
// Combines split-K reduction with post-processing in a single kernel.
// Phase 0: All WG threads load workspace → SLM, then 25 threads reduce
// Phase 1: sigmoid + Sinkhorn (SG0 only)
// Phase 2: layer_input = sum(pre_mix * residual, dim=HC)
// WG128 overlaps SG0's Sinkhorn with layer_input on the remaining subgroups;
// WG256 retains the serial schedule used by the small-token paths.
//
// Grid: 1 WG per token, WgThreads threads per WG (default 256).
// ===========================================================================

template <int GrfSize, int WgThreads = 256>
void launch_mhc_pre_fused_reduce_stage2(
    sycl::queue& q,
    const float* ws_c,          // [n_splits * M_padded, HC3] fp32
    const float* ws_sqr,        // [n_splits * M_padded] fp32
    const bf16*  residual,      // [N, HC, H] bf16
    const float* hc_scale,      // [3]
    const float* hc_base,       // [HC3]
    float*       post_mix,      // [N, HC]
    float*       comb_mix,      // [N, HC*HC]
    bf16*        layer_input,   // [N, H]
    int num_tokens, int hidden_size,
    int n_splits, int M_padded, int K,
    float rms_eps,
    float hc_pre_eps, float hc_sinkhorn_eps,
    float hc_post_mult_value, int sinkhorn_repeat,
    const bf16* norm_weight, float norm_eps,
    const float* pre_mix_in,    // [N, HC] or nullptr
    float*       pre_mix_out)   // [N, HC] or nullptr (non-null = delayed)
{
    static constexpr int SG_SIZE    = 16;
    static constexpr int WG_THREADS = WgThreads;
    static constexpr int VEC        = 8;
    static constexpr int HC    = 4;
    static constexpr int HC3        = HC * (2 + HC);   // 24
    static constexpr int HC3_PLUS1  = HC3 + 1;         // 25 (24 mixes + 1 sqrsum)
    static constexpr int COMB_LANES = HC * HC;          // 16
    // Currently only the Xe3P large-token path uses WG128.
    static constexpr bool OVERLAP_LAYER_INPUT = WG_THREADS == 128;
    static constexpr int LAYER_THREADS =
        OVERLAP_LAYER_INPUT ? WG_THREADS - SG_SIZE : WG_THREADS;
    static constexpr int NORM_MAX_TILES =
        (MHC_PRE_FUSED_NORM_MAX_HIDDEN + LAYER_THREADS * VEC - 1) /
        (LAYER_THREADS * VEC);
    static_assert(WG_THREADS >= HC3_PLUS1 && WG_THREADS % SG_SIZE == 0,
                  "WG_THREADS must cover the 25 reducers and contain full subgroups");
    using vec_bf16_t = aligned_vec<bf16, VEC>;

    // Max supported n_splits for SLM sizing.
    static constexpr int MAX_SPLITS = 32;

    sycl::range<1> global(static_cast<size_t>(num_tokens) * WG_THREADS);
    sycl::range<1> local(WG_THREADS);

    namespace syclex = sycl::ext::oneapi::experimental;

        // SLM layout:
        //   [0 .. HC3]           → mixes_slm: 25 floats (24 mixes + 1 rms_coeff)
        //   [HC3+1 .. HC3+1 + MAX_SPLITS*HC3_PLUS1 - 1] → reduce_buf
        static constexpr int SLM_SIZE = HC3_PLUS1 + MAX_SPLITS * HC3_PLUS1;
        static constexpr int NORM_RED_SIZE = WG_THREADS / SG_SIZE;

        struct Kernel {
            const float* ws_c;
            const float* ws_sqr;
            const bf16* residual;
            const float* hc_scale;
            const float* hc_base;
            float* post_mix;
            float* comb_mix;
            bf16* layer_input;
            int hidden_size;
            int n_splits;
            int M_padded;
            int K;
            float rms_eps;
            float hc_pre_eps;
            float hc_sinkhorn_eps;
            float hc_post_mult_value;
            int sinkhorn_repeat;
            const bf16* norm_weight;
            float norm_eps;
            const float* pre_mix_in;
            float* pre_mix_out;

            auto get(syclex::properties_tag) const {
                return syclex::properties{
                    syclex::sub_group_size<SG_SIZE>,
                    DEEPKLOX_GRF_PROP(GrfSize),
                    syclex::work_group_scratch_size(
                        (SLM_SIZE + NORM_RED_SIZE) * sizeof(float))};
            }

            void operator()(sycl::nd_item<1> item) const {
                float* slm = deepklox::scratch_ptr<float>();
                float* norm_red = slm + SLM_SIZE;
            const int64_t tok = item.get_group(0);
            const int tid = item.get_local_id(0);
            auto sg = item.get_sub_group();
            int sg_id = sg.get_group_id();

            constexpr int REDUCE_BUF_OFF = HC3_PLUS1;

            // ============================================================
            // Phase 0, Step 1: All WG threads load workspace → SLM
            // ============================================================
            const int total_items = n_splits * HC3_PLUS1;
            for (int i = tid; i < total_items; i += WG_THREADS) {
                int s = i / HC3_PLUS1;
                int c = i % HC3_PLUS1;
                float val;
                if (c < HC3) {
                    val = ws_c[(s * M_padded + tok) * HC3 + c];
                } else {
                    val = ws_sqr[s * M_padded + tok];
                }
                slm[REDUCE_BUF_OFF + i] = val;
            }
            sycl::group_barrier(item.get_group());

            // ============================================================
            // Phase 0, Step 2: Reduce across splits + apply RMS-norm
            // ============================================================
            float my_reduce_sum = 0.f;
            if (tid < HC3_PLUS1) {
                for (int s = 0; s < n_splits; s++) {
                    my_reduce_sum += slm[REDUCE_BUF_OFF + s * HC3_PLUS1 + tid];
                }
                if (tid == HC3) {
                    // Thread 24: sqrsum → rms_coeff
                    slm[HC3] = sycl::native::rsqrt(
                        my_reduce_sum / static_cast<float>(K) + rms_eps);
                }
            }
            sycl::group_barrier(item.get_group());

            if (tid < HC3) {
                slm[tid] = my_reduce_sum * slm[HC3];
            }
            sycl::group_barrier(item.get_group());

            // ============================================================
            // Phase 1: sigmoid + Sinkhorn (SG0 only)
            // ============================================================

            if (sg_id == 0) {
                const int lane = sg.get_local_id()[0];

                if (lane < HC) {
                    float pre_logits = slm[lane] * hc_scale[0] + hc_base[lane];
                    float pre_mix_val = sigmoid(pre_logits) + hc_pre_eps;
                    if (pre_mix_out != nullptr) {
                        pre_mix_out[tok * HC + lane] = pre_mix_val;
                        pre_mix_val = mhc_delayed_collapse_coeff(
                            pre_mix_in, tok, lane);
                    }
                    slm[lane] = pre_mix_val;

                    float post_logits = slm[lane + HC] * hc_scale[1] + hc_base[lane + HC];
                    post_mix[tok * HC + lane] = sigmoid(post_logits) * hc_post_mult_value;
                }
            }

            if constexpr (OVERLAP_LAYER_INPUT) {
                // Publish pre_mix before splitting work between subgroups.
                // SG0 only reads SLM from here on; layer_input does not depend
                // on comb_mix, so no barrier is needed after Sinkhorn.
                sycl::group_barrier(item.get_group());
            }

            if (sg_id == 0) {
                const int lane = sg.get_local_id()[0];

                int comb_idx = lane % COMB_LANES;
                float comb_logits = slm[comb_idx + 2 * HC] * hc_scale[2]
                                    + hc_base[comb_idx + 2 * HC];

                float vmax = comb_logits;
                #pragma unroll
                for (int off = 1; off < HC; off <<= 1) {
                    float tmp = sycl::permute_group_by_xor(sg, vmax, off);
                    vmax = sycl::max(vmax, tmp);
                }
                float comb_val = sycl::native::exp(comb_logits - vmax);

                float rsum = comb_val;
                #pragma unroll
                for (int off = 1; off < HC; off <<= 1) {
                    rsum += sycl::permute_group_by_xor(sg, rsum, off);
                }
                comb_val *= sycl::native::recip(rsum);
                comb_val += hc_sinkhorn_eps;

                #pragma unroll
                for (int it_sk = 0; it_sk < sinkhorn_repeat; ++it_sk) {
                    float col_sum = comb_val;
                    #pragma unroll
                    for (int off = HC; off < COMB_LANES; off <<= 1) {
                        col_sum += sycl::permute_group_by_xor(sg, col_sum, off);
                    }
                    comb_val *= sycl::native::recip(col_sum + hc_sinkhorn_eps);

                    if (it_sk < sinkhorn_repeat - 1) {
                        float row_sum = comb_val;
                        #pragma unroll
                        for (int off = 1; off < HC; off <<= 1) {
                            row_sum += sycl::permute_group_by_xor(sg, row_sum, off);
                        }
                        comb_val *= sycl::native::recip(row_sum + hc_sinkhorn_eps);
                    }
                }

                if (lane < COMB_LANES) {
                    comb_mix[tok * COMB_LANES + lane] = comb_val;
                }
            }

            if constexpr (OVERLAP_LAYER_INPUT) {
                // WG128 published pre_mix above. Without norm, SG0 is done;
                // with norm, it joins the other subgroups at the reduction.
                if (norm_weight == nullptr && sg_id == 0)
                    return;
            } else {
                // WG256 must publish pre_mix before all subgroups consume it.
                sycl::group_barrier(item.get_group());
            }

            // ============================================================
            // Phase 2: layer_input = sum(pre_mix * residual, dim=HC)
            // ============================================================

            float pre_mix[HC];
            #pragma unroll
            for (int m = 0; m < HC; ++m)
                pre_mix[m] = slm[m];

            if (norm_weight != nullptr) {
                mhc_pre_write_layer_input_norm<
                    HC, VEC, WG_THREADS, SG_SIZE, NORM_MAX_TILES,
                    OVERLAP_LAYER_INPUT>(
                    item, sg, residual, norm_weight, layer_input, &norm_red[0],
                    pre_mix, tok, hidden_size, norm_eps);
                return;
            }

            const int layer_tid = OVERLAP_LAYER_INPUT ? tid - SG_SIZE : tid;
            for (int k = layer_tid * VEC; k < hidden_size; k += LAYER_THREADS * VEC) {
                float acc[VEC];
                #pragma unroll
                for (int v = 0; v < VEC; ++v)
                    acc[v] = 0.f;

                #pragma unroll
                for (int m = 0; m < HC; ++m) {
                    auto rv = *reinterpret_cast<const vec_bf16_t*>(
                        residual + (tok * HC + m) * hidden_size + k);
                    #pragma unroll
                    for (int v = 0; v < VEC; ++v)
                        acc[v] += pre_mix[m] * float(rv.val[v]);
                }

                vec_bf16_t ov;
                #pragma unroll
                for (int v = 0; v < VEC; ++v)
                    ov.val[v] = static_cast<bf16>(acc[v]);
                *reinterpret_cast<vec_bf16_t*>(layer_input + tok * hidden_size + k) = ov;
            }
            }
        };
        deepklox::nd_launch<MhcPreFusedReduceStage2<GrfSize, WgThreads>>(
            q, sycl::nd_range<1>(global, local),
            Kernel{ws_c, ws_sqr, residual, hc_scale, hc_base, post_mix, comb_mix,
                   layer_input, hidden_size, n_splits, M_padded, K, rms_eps,
                   hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value,
                   sinkhorn_repeat, norm_weight, norm_eps, pre_mix_in, pre_mix_out});
}

template <int GrfSize, int BlockN, int NSplits>
void launch_mhc_pre_stage1_vector(
    sycl::queue& q,
    const bf16* residual,
    const float* fn,
    float* raw_mixes,
    float* sqrsum,
    int N,
    int H) {
    static constexpr int HC = 4;
    static constexpr int BLOCK_M = 1;
    static constexpr int BLOCK_N = BlockN;
    static constexpr int N_SPLITS = NSplits;
    static constexpr int VEC_SIZE = 8;
    static constexpr int SG_SIZE = 16;
    static constexpr int WG_SIZE = 256;
    static constexpr int NUM_SG = WG_SIZE / SG_SIZE;
    static constexpr int HC_MULT3 = HC * (2 + HC);
    static_assert(HC_MULT3 % BLOCK_N == 0);
    static_assert(N_SPLITS > 0);
    static constexpr int NUM_N_BLOCKS = HC_MULT3 / BLOCK_N;
    static constexpr int NUM_REDUCE_VALUES = BLOCK_N + 1;
    const int k_size = HC * H;

    // Tile the 24 output columns and K across independent workgroups. Tile 0
    // is the sole sqrsum producer for each K split. Stage 2 reduces splits
    // and applies the RMS coefficient after all partials have completed.

    namespace syclex = sycl::ext::oneapi::experimental;

    const int num_m_blocks = (N + BLOCK_M - 1) / BLOCK_M;
    sycl::range<1> global(
        static_cast<size_t>(num_m_blocks) * NUM_N_BLOCKS * N_SPLITS * WG_SIZE);
    sycl::range<1> local(WG_SIZE);

        using vec_bf16_t = aligned_vec<bf16, VEC_SIZE>;
        using vec_f32_t = aligned_vec<float, VEC_SIZE>;
        static constexpr int RED_SCRATCH_SIZE =
            NUM_REDUCE_VALUES * NUM_SG * BLOCK_M;

        struct Kernel {
            const bf16* residual;
            const float* fn;
            float* raw_mixes;
            float* sqrsum;
            int N;
            int k_size;

            auto get(syclex::properties_tag) const {
                return syclex::properties{
                    syclex::sub_group_size<SG_SIZE>,
                    DEEPKLOX_GRF_PROP(GrfSize),
                    syclex::work_group_scratch_size(
                        RED_SCRATCH_SIZE * sizeof(float))};
            }

            void operator()(sycl::nd_item<1> item) const {
                float* red_scratch = deepklox::scratch_ptr<float>();
                const int wg_id = item.get_group(0);
                const int tid = item.get_local_id(0);
                auto sg = item.get_sub_group();
                const int sg_id = sg.get_group_id()[0];
                const int sg_lane_id = sg.get_local_id()[0];
                const int split_id = wg_id % N_SPLITS;
                const int tile_wg_id = wg_id / N_SPLITS;
                const int block_idx = tile_wg_id % NUM_N_BLOCKS;
                const int token_base = (tile_wg_id / NUM_N_BLOCKS) * BLOCK_M;
                const int k_per_split = k_size / N_SPLITS;
                const int k_start = split_id * k_per_split;
                const int k_end = k_start + k_per_split;

                float local_mixes[BLOCK_M][BLOCK_N];
                float local_sqrsum[BLOCK_M];
                #pragma unroll
                for (int t = 0; t < BLOCK_M; ++t) {
                    local_sqrsum[t] = 0.f;
                    #pragma unroll
                    for (int j = 0; j < BLOCK_N; ++j)
                        local_mixes[t][j] = 0.f;
                }

                for (int k_idx = k_start + tid * VEC_SIZE;
                     k_idx < k_end;
                     k_idx += WG_SIZE * VEC_SIZE) {
                    vec_f32_t fn_tile[BLOCK_N];
                    #pragma unroll
                    for (int j = 0; j < BLOCK_N; ++j) {
                        fn_tile[j] = *reinterpret_cast<const vec_f32_t*>(
                            fn + (block_idx * BLOCK_N + j) * k_size + k_idx);
                    }

                    #pragma unroll
                    for (int t = 0; t < BLOCK_M; ++t) {
                        int64_t token_idx = token_base + t;
                        if (token_idx >= N)
                            break;

                        auto residual_vec = *reinterpret_cast<const vec_bf16_t*>(
                            residual + token_idx * k_size + k_idx);
                        float x_vec[VEC_SIZE];
                        #pragma unroll
                        for (int v = 0; v < VEC_SIZE; ++v)
                            x_vec[v] = float(residual_vec.val[v]);

                        if (block_idx == 0) {
                            #pragma unroll
                            for (int v = 0; v < VEC_SIZE; ++v)
                                local_sqrsum[t] += x_vec[v] * x_vec[v];
                        }

                        #pragma unroll
                        for (int j = 0; j < BLOCK_N; ++j) {
                            float acc = 0.f;
                            #pragma unroll
                            for (int v = 0; v < VEC_SIZE; ++v)
                                acc += x_vec[v] * fn_tile[j].val[v];
                            local_mixes[t][j] += acc;
                        }
                    }
                }

                #pragma unroll
                for (int t = 0; t < BLOCK_M; ++t) {
                    int64_t token_idx = token_base + t;
                    if (token_idx >= N)
                        break;

                    float* token_scratch = &red_scratch[t * NUM_REDUCE_VALUES * NUM_SG];
                    if (block_idx == 0) {
                        float sg_sum = sycl::reduce_over_group(
                            sg, local_sqrsum[t], sycl::plus<float>());
                        if (sg_lane_id == 0)
                            token_scratch[sg_id * NUM_REDUCE_VALUES] = sg_sum;
                    }

                    #pragma unroll
                    for (int j = 0; j < BLOCK_N; ++j) {
                        float sg_mix = sycl::reduce_over_group(
                            sg, local_mixes[t][j], sycl::plus<float>());
                        if (sg_lane_id == 0)
                            token_scratch[sg_id * NUM_REDUCE_VALUES + (j + 1)] = sg_mix;
                    }
                    sycl::group_barrier(item.get_group());

                    if (sg_id == 0 && sg_lane_id < BLOCK_N) {
                        float s = 0.f;
                        #pragma unroll
                        for (int sg_idx = 0; sg_idx < NUM_SG; ++sg_idx)
                            s += token_scratch[
                                sg_idx * NUM_REDUCE_VALUES + (sg_lane_id + 1)];
                        raw_mixes[(split_id * N + token_idx) * HC_MULT3
                                   + block_idx * BLOCK_N + sg_lane_id] = s;
                    }

                    if (block_idx == 0 && sg_id == 0 && sg_lane_id == BLOCK_N) {
                        float s = 0.f;
                        #pragma unroll
                        for (int sg_idx = 0; sg_idx < NUM_SG; ++sg_idx)
                            s += token_scratch[sg_idx * NUM_REDUCE_VALUES];
                        sqrsum[split_id * N + token_idx] = s;
                    }
                }
            }
        };
        deepklox::nd_launch<MhcPreStage1Vector<GrfSize, BlockN, NSplits>>(
            q, sycl::nd_range<1>(global, local),
            Kernel{residual, fn, raw_mixes, sqrsum, N, k_size});
}

template <int GrfSize>
void launch_mhc_pre_stage2(
    sycl::queue& q,
    const float* raw_mixes,
    const float* sqrsum,
    const bf16* residual,
    const float* hc_scale,
    const float* hc_base,
    float* post_mix,
    float* comb_mix,
    bf16* layer_input,
    int num_tokens,
    int hidden_size,
    float rms_eps,
    float hc_pre_eps,
    float hc_sinkhorn_eps,
    float hc_post_mult_value,
    int sinkhorn_repeat,
    const bf16* norm_weight,
    float norm_eps,
    const float* pre_mix_in,
    float* pre_mix_out) {
    static constexpr int SG_SIZE = 16;
    static constexpr int WG_THREADS = 256;
    static constexpr int VEC = 8;
    static constexpr int HC = 4;
    static constexpr int HC3 = HC * (2 + HC);
    static constexpr int COMB_LANES = HC * HC;
    static constexpr int NORM_MAX_TILES =
        (MHC_PRE_FUSED_NORM_MAX_HIDDEN + WG_THREADS * VEC - 1) /
        (WG_THREADS * VEC);
    using vec_bf16_t = aligned_vec<bf16, VEC>;

    sycl::range<1> global(static_cast<size_t>(num_tokens) * WG_THREADS);
    sycl::range<1> local(WG_THREADS);

    namespace syclex = sycl::ext::oneapi::experimental;

        static constexpr int MIXES_SLM_SIZE = HC3;
        static constexpr int NORM_RED_SIZE = WG_THREADS / SG_SIZE;

        struct Kernel {
            const float* raw_mixes;
            const float* sqrsum;
            const bf16* residual;
            const float* hc_scale;
            const float* hc_base;
            float* post_mix;
            float* comb_mix;
            bf16* layer_input;
            int hidden_size;
            float rms_eps;
            float hc_pre_eps;
            float hc_sinkhorn_eps;
            float hc_post_mult_value;
            int sinkhorn_repeat;
            const bf16* norm_weight;
            float norm_eps;
            const float* pre_mix_in;
            float* pre_mix_out;

            auto get(syclex::properties_tag) const {
                return syclex::properties{
                    syclex::sub_group_size<SG_SIZE>,
                    DEEPKLOX_GRF_PROP(GrfSize),
                    syclex::work_group_scratch_size(
                        (MIXES_SLM_SIZE + NORM_RED_SIZE) * sizeof(float))};
            }

            void operator()(sycl::nd_item<1> item) const {
                float* mixes_slm = deepklox::scratch_ptr<float>();
                float* norm_red = mixes_slm + MIXES_SLM_SIZE;
                const int64_t tok = item.get_group(0);
                const int tid = item.get_local_id(0);
                auto sg = item.get_sub_group();
                int sg_id = sg.get_group_id();

                if (sg_id == 0) {
                    const int lane = sg.get_local_id()[0];
                    float inv_rms = 0.f;
                    if (lane == 0) {
                        inv_rms = sycl::native::rsqrt(
                            sqrsum[tok] / static_cast<float>(HC * hidden_size) + rms_eps);
                    }
                    inv_rms = sycl::group_broadcast(sg, inv_rms, 0);
                    for (int i = lane; i < HC3; i += SG_SIZE)
                        mixes_slm[i] = raw_mixes[tok * HC3 + i] * inv_rms;
                }
                sycl::group_barrier(item.get_group());

                if (sg_id == 0) {
                    const int lane = sg.get_local_id()[0];
                    if (lane < HC) {
                        float pre_logits = mixes_slm[lane] * hc_scale[0] + hc_base[lane];
                        float pre_mix_val = sigmoid(pre_logits) + hc_pre_eps;
                        if (pre_mix_out != nullptr) {
                            pre_mix_out[tok * HC + lane] = pre_mix_val;
                            pre_mix_val = mhc_delayed_collapse_coeff(
                                pre_mix_in, tok, lane);
                        }
                        mixes_slm[lane] = pre_mix_val;

                        float post_logits = mixes_slm[lane + HC] * hc_scale[1] + hc_base[lane + HC];
                        post_mix[tok * HC + lane] = sigmoid(post_logits) * hc_post_mult_value;
                    }

                    int comb_idx = lane % COMB_LANES;
                    float comb_logits = mixes_slm[comb_idx + 2 * HC] * hc_scale[2] +
                                        hc_base[comb_idx + 2 * HC];

                    float vmax = comb_logits;
                    #pragma unroll
                    for (int off = 1; off < HC; off <<= 1) {
                        float tmp = sycl::permute_group_by_xor(sg, vmax, off);
                        vmax = sycl::max(vmax, tmp);
                    }
                    float comb_val = sycl::native::exp(comb_logits - vmax);

                    float rsum = comb_val;
                    #pragma unroll
                    for (int off = 1; off < HC; off <<= 1)
                        rsum += sycl::permute_group_by_xor(sg, rsum, off);
                    comb_val *= sycl::native::recip(rsum);
                    comb_val += hc_sinkhorn_eps;

                    #pragma unroll
                    for (int it_sk = 0; it_sk < sinkhorn_repeat; ++it_sk) {
                        float col_sum = comb_val;
                        #pragma unroll
                        for (int off = HC; off < COMB_LANES; off <<= 1)
                            col_sum += sycl::permute_group_by_xor(sg, col_sum, off);
                        comb_val *= sycl::native::recip(col_sum + hc_sinkhorn_eps);

                        if (it_sk < sinkhorn_repeat - 1) {
                            float row_sum = comb_val;
                            #pragma unroll
                            for (int off = 1; off < HC; off <<= 1)
                                row_sum += sycl::permute_group_by_xor(sg, row_sum, off);
                            comb_val *= sycl::native::recip(row_sum + hc_sinkhorn_eps);
                        }
                    }

                    if (lane < COMB_LANES)
                        comb_mix[tok * COMB_LANES + lane] = comb_val;
                }

                sycl::group_barrier(item.get_group());

                float pre_mix[HC];
                #pragma unroll
                for (int m = 0; m < HC; ++m)
                    pre_mix[m] = mixes_slm[m];

                if (norm_weight != nullptr) {
                    mhc_pre_write_layer_input_norm<
                        HC, VEC, WG_THREADS, SG_SIZE, NORM_MAX_TILES>(
                        item, sg, residual, norm_weight, layer_input, &norm_red[0],
                        pre_mix, tok, hidden_size, norm_eps);
                    return;
                }

                for (int k = tid * VEC; k < hidden_size; k += WG_THREADS * VEC) {
                    float acc[VEC];
                    #pragma unroll
                    for (int v = 0; v < VEC; ++v)
                        acc[v] = 0.f;

                    #pragma unroll
                    for (int m = 0; m < HC; ++m) {
                        auto rv = *reinterpret_cast<const vec_bf16_t*>(
                            residual + (tok * HC + m) * hidden_size + k);
                        #pragma unroll
                        for (int v = 0; v < VEC; ++v)
                            acc[v] += pre_mix[m] * float(rv.val[v]);
                    }

                    vec_bf16_t ov;
                    #pragma unroll
                    for (int v = 0; v < VEC; ++v)
                        ov.val[v] = static_cast<bf16>(acc[v]);
                    *reinterpret_cast<vec_bf16_t*>(layer_input + tok * hidden_size + k) = ov;
                }
            }
        };
        deepklox::nd_launch<MhcPreStage2<GrfSize>>(
            q, sycl::nd_range<1>(global, local),
            Kernel{raw_mixes, sqrsum, residual, hc_scale, hc_base, post_mix,
                   comb_mix, layer_input, hidden_size, rms_eps, hc_pre_eps,
                   hc_sinkhorn_eps, hc_post_mult_value, sinkhorn_repeat,
                   norm_weight, norm_eps, pre_mix_in, pre_mix_out});
}

// Returns {n_splits, M_padded, K, N_gemm} for workspace allocation.
std::tuple<int, int, int, int> mhc_pre_splitk_params(int M, int H) {
    constexpr int HC_VAL = 4;
    constexpr int BLK_M = MhcPrePolicy::gemm_algo == GemmAlgo::Bf16x2
        ? GemmBf16x2Policy::block_m
        : GemmTf32Policy::block_m;
    const int K = HC_VAL * H;
    const int N_gemm = HC_VAL * 2 + HC_VAL * HC_VAL;  // 24
    const int num_wg_m = (M + BLK_M - 1) / BLK_M;
    const int M_padded = num_wg_m * BLK_M;
    constexpr int n_splits = MhcPrePolicy::gemm_default_n_splits;
    return {n_splits, M_padded, K, N_gemm};
}

template <int GrfSize>
void launch_mhc_pre_splitk_gemm_bf16x2_impl(
    sycl::queue& queue,
    const bf16* residual,
    const bf16* b_hi,
    const bf16* b_lo,
    float* ws_c,        // [n_splits * M_padded, N_gemm]
    float* ws_sqr,      // [n_splits * M_padded]
    int M, int H,
    int n_splits, int M_padded) {
    constexpr int HC_VAL = 4;
    const int K = HC_VAL * H;
    const int N_gemm = HC_VAL * 2 + HC_VAL * HC_VAL;  // 24
    const int num_wg_m = M_padded / GemmBf16x2Policy::block_m;

    using Policy = GemmBf16x2Policy;
    using MMAOp    = XE_DPAS_TT<8, float, bfloat16_t>;
    using MMAAtom  = MMA_Atom<MMAOp>;
    using TiledMMA_t = typename TiledMMAHelper<
        MMAAtom,
        Layout<typename Policy::WGTile>,
        typename Policy::SGLayout
    >::TiledMMA;
    TiledMMA_t mma;

    auto wg_tile = mma.tile_mnk();

    auto A_cute = make_tensor(
        make_gmem_ptr(reinterpret_cast<const bfloat16_t*>(residual)),
        make_layout(make_shape(M, K), make_stride(K, Int<1>{})));

    auto B_hi_cute = make_tensor(
        make_gmem_ptr(reinterpret_cast<const bfloat16_t*>(b_hi)),
        make_layout(make_shape(N_gemm, K), make_stride(K, Int<1>{})));

    auto B_lo_cute = make_tensor(
        make_gmem_ptr(reinterpret_cast<const bfloat16_t*>(b_lo)),
        make_layout(make_shape(N_gemm, K), make_stride(K, Int<1>{})));

    auto WS_cute = make_tensor(
        make_gmem_ptr(ws_c),
        make_layout(make_shape(n_splits * M_padded, N_gemm),
                    make_stride(N_gemm, Int<1>{})));

    namespace syclex = sycl::ext::oneapi::experimental;

    sycl::range<3> local  = {static_cast<size_t>(size(mma)), 1, 1};
    sycl::range<3> global = {
        local[0] * ceil_div(shape<0>(B_hi_cute), get<1>(wg_tile)),
        local[1] * static_cast<size_t>(num_wg_m),
        static_cast<size_t>(n_splits)
    };

    using ATensor = decltype(A_cute);
    using BHiTensor = decltype(B_hi_cute);
    using BLoTensor = decltype(B_lo_cute);
    using WSTensor = decltype(WS_cute);
    struct Kernel {
        ATensor A_cute;
        BHiTensor B_hi_cute;
        BLoTensor B_lo_cute;
        WSTensor WS_cute;
        float* ws_sqr;
        TiledMMA_t mma;
        int n_splits;
        int num_wg_m;
        int M;

        auto get(syclex::properties_tag) const {
            return syclex::properties{
                syclex::sub_group_size<16>,
                DEEPKLOX_GRF_PROP(GrfSize)};
        }

        void operator()(sycl::nd_item<3>) const {
            mhc_pre_splitk_device<Policy::prefetch_dist>(
            A_cute, B_hi_cute, B_lo_cute, WS_cute, ws_sqr, mma,
                n_splits, num_wg_m, M);
        }
    };
    deepklox::nd_launch<MhcPreSplitKGemm<GrfSize>>(
        queue, sycl::nd_range<3>(global, local),
        Kernel{A_cute, B_hi_cute, B_lo_cute, WS_cute, ws_sqr, mma,
               n_splits, num_wg_m, M});
}

template <int GrfSize>
void launch_mhc_pre_splitk_gemm_tf32_impl(
    sycl::queue& queue,
    const bf16* residual,
    const float* fn,
    float* ws_c,
    float* ws_sqr,
    int M, int H,
    int n_splits, int M_padded) {
    constexpr int HC_VAL = 4;
    const int K = HC_VAL * H;
    const int N_gemm = HC_VAL * 2 + HC_VAL * HC_VAL;
    const int num_wg_m = M_padded / GemmTf32Policy::block_m;

    using Policy = GemmTf32Policy;
    using MMAOp = XE_DPAS_TT<8, float, tfloat32_t>;
    using MMAAtom = MMA_Atom<MMAOp>;
    using TiledMMA_t = typename TiledMMAHelper<
        MMAAtom,
        Layout<typename Policy::WGTile>,
        typename Policy::SGLayout
    >::TiledMMA;
    TiledMMA_t mma;

    auto wg_tile = mma.tile_mnk();

    auto A_cute = make_tensor(
        make_gmem_ptr(reinterpret_cast<const bfloat16_t*>(residual)),
        make_layout(make_shape(M, K), make_stride(K, Int<1>{})));

    auto B_cute = make_tensor(
        make_gmem_ptr(fn),
        make_layout(make_shape(N_gemm, K), make_stride(K, Int<1>{})));

    auto WS_cute = make_tensor(
        make_gmem_ptr(ws_c),
        make_layout(make_shape(n_splits * M_padded, N_gemm),
                    make_stride(N_gemm, Int<1>{})));

    namespace syclex = sycl::ext::oneapi::experimental;

    sycl::range<3> local = {static_cast<size_t>(size(mma)), 1, 1};
    sycl::range<3> global = {
        local[0] * ceil_div(shape<0>(B_cute), get<1>(wg_tile)),
        local[1] * static_cast<size_t>(num_wg_m),
        static_cast<size_t>(n_splits)
    };

    using ATensor = decltype(A_cute);
    using BTensor = decltype(B_cute);
    using WSTensor = decltype(WS_cute);
    struct Kernel {
        ATensor A_cute;
        BTensor B_cute;
        WSTensor WS_cute;
        float* ws_sqr;
        TiledMMA_t mma;
        int n_splits;
        int num_wg_m;
        int M;

        auto get(syclex::properties_tag) const {
            return syclex::properties{
                syclex::sub_group_size<16>,
                DEEPKLOX_GRF_PROP(GrfSize)};
        }

        void operator()(sycl::nd_item<3>) const {
            mhc_pre_splitk_tf32_device<Policy::prefetch_dist>(
                A_cute, B_cute, WS_cute, ws_sqr, mma,
                n_splits, num_wg_m, M);
        }
    };
    deepklox::nd_launch<MhcPreSplitKGemmTf32<GrfSize>>(
        queue, sycl::nd_range<3>(global, local),
        Kernel{A_cute, B_cute, WS_cute, ws_sqr, mma,
               n_splits, num_wg_m, M});
}

template <int BSplitGrfSize, int Bf16x2GrfSize, int Tf32GrfSize>
void launch_mhc_pre_splitk_gemm(
    sycl::queue& queue,
    const bf16* residual,
    const at::Tensor& fn,
    float* ws_c,
    float* ws_sqr,
    int M, int H,
    int n_splits, int M_padded,
    GemmAlgo algo) {
    // Block 2D messages encode the surface height in 24 bits; the workspace
    // stacks n_splits * M_padded rows.
    TORCH_CHECK(static_cast<int64_t>(n_splits) * M_padded <= 0xFFFFFF,
                "mhc_pre split-K GEMM: n_splits * padded num_tokens (",
                static_cast<int64_t>(n_splits) * M_padded,
                ") exceeds the block 2D height limit 2^24 - 1");
    if (algo == GemmAlgo::Bf16x2) {
        const auto opts_bf16 = fn.options().dtype(at::kBFloat16);
        auto b_hi = at::empty_like(fn, opts_bf16);
        auto b_lo = at::empty_like(fn, opts_bf16);
        launch_mhc_pre_b_split<BSplitGrfSize>(
            queue, fn.data_ptr<float>(),
            reinterpret_cast<bf16*>(b_hi.data_ptr()),
            reinterpret_cast<bf16*>(b_lo.data_ptr()), fn.numel());
        launch_mhc_pre_splitk_gemm_bf16x2_impl<Bf16x2GrfSize>(
            queue, residual,
            reinterpret_cast<const bf16*>(b_hi.data_ptr()),
            reinterpret_cast<const bf16*>(b_lo.data_ptr()),
            ws_c, ws_sqr, M, H, n_splits, M_padded);
    } else {
        launch_mhc_pre_splitk_gemm_tf32_impl<Tf32GrfSize>(
            queue, residual, fn.data_ptr<float>(), ws_c, ws_sqr,
            M, H, n_splits, M_padded);
    }
}

// Explicit instantiations for cross-TU calls from mhc_fused_post_pre.cpp.
template void launch_mhc_pre_stage1_vector<128, 2, 8>(
    sycl::queue&, const bf16*, const float*, float*, float*, int, int);
template void launch_mhc_pre_stage1_vector<128, 3, 4>(
    sycl::queue&, const bf16*, const float*, float*, float*, int, int);
template void launch_mhc_pre_stage1_vector<128, 4, 1>(
    sycl::queue&, const bf16*, const float*, float*, float*, int, int);
template void launch_mhc_pre_stage2<128>(
    sycl::queue&, const float*, const float*, const bf16*, const float*,
    const float*, float*, float*, bf16*, int, int, float, float, float,
    float, int, const bf16*, float, const float*, float*);
template void launch_mhc_pre_fused_reduce_stage2<128>(
    sycl::queue&, const float*, const float*, const bf16*, const float*, const float*,
    float*, float*, bf16*, int, int, int, int, int, float, float, float, float, int,
    const bf16*, float, const float*, float*);

template void launch_mhc_pre_b_split<128>(
    sycl::queue&, const float*, bf16*, bf16*, int64_t);


template void launch_mhc_pre_stage2<256>(
    sycl::queue&, const float*, const float*, const bf16*, const float*,
    const float*, float*, float*, bf16*, int, int, float, float, float,
    float, int, const bf16*, float, const float*, float*);
template void launch_mhc_pre_splitk_gemm<128, 256, 512>(
    sycl::queue&, const bf16*, const at::Tensor&, float*, float*,
    int, int, int, int, GemmAlgo);
template void launch_mhc_pre_fused_reduce_stage2<256>(
    sycl::queue&, const float*, const float*, const bf16*, const float*, const float*,
    float*, float*, bf16*, int, int, int, int, int, float, float, float, float, int,
    const bf16*, float, const float*, float*);
template void launch_mhc_pre_fused_reduce_stage2<128, 128>(
    sycl::queue&, const float*, const float*, const bf16*, const float*, const float*,
    float*, float*, bf16*, int, int, int, int, int, float, float, float, float, int,
    const bf16*, float, const float*, float*);

// Shared host path of mhc_pre / mhc_pre_delayed; the 4th output is undefined
// unless delayed.
static std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> mhc_pre_impl(
    const at::Tensor& residual,
    const at::Tensor& fn,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    double rms_eps,
    double hc_pre_eps,
    double hc_sinkhorn_eps,
    double hc_post_mult_value,
    int64_t sinkhorn_repeat,
    const c10::optional<at::Tensor>& norm_weight,
    double norm_eps,
    const c10::optional<at::Tensor>& pre_mix,
    bool delayed) {
    TORCH_CHECK(residual.is_xpu() && fn.is_xpu() && hc_scale.is_xpu() && hc_base.is_xpu(), "mhc_pre: tensors must be on XPU");
    deepklox::mhc::check_hc_inputs(residual, {&fn, &hc_scale, &hc_base}, hc_scale,
                                 hc_base);
    const at::DeviceGuard device_guard(residual.device());
    TORCH_CHECK(!norm_weight.has_value() || !norm_weight->defined() ||
                    norm_weight->device() == residual.device(),
                "norm_weight must be on the same XPU device as input");
    TORCH_CHECK(is_xe3p_arch(residual.device().index()),
                "mhc_pre: requires an Xe3P (CRI) device");
    TORCH_CHECK(residual.scalar_type() == at::kBFloat16, "residual must be bfloat16");
    TORCH_CHECK(fn.scalar_type() == at::kFloat, "fn must be float32");
    TORCH_CHECK(hc_scale.scalar_type() == at::kFloat, "hc_scale must be float32");
    TORCH_CHECK(hc_base.scalar_type() == at::kFloat, "hc_base must be float32");

    auto residual_c = residual.contiguous();
    auto fn_c = fn.contiguous();

    const int64_t HC = residual_c.size(-2);
    const int64_t H = residual_c.size(-1);
    TORCH_CHECK(H % 8 == 0, "mhc_pre: hidden_size must be a multiple of 8 for vectorized loads/stores");
    const int64_t HC2 = HC * HC;
    const int64_t HC3 = HC * 2 + HC2;

    TORCH_CHECK(HC == 4, "mhc_pre: only hc_mult=4 is supported");
    TORCH_CHECK(fn_c.size(0) == HC3 && fn_c.size(1) == HC * H, "fn shape mismatch");
    TORCH_CHECK(hc_scale.numel() == 3, "hc_scale must have 3 elements");
    TORCH_CHECK(hc_base.numel() == HC3, "hc_base must have HC3 elements");

    const bf16* norm_weight_ptr = nullptr;
    at::Tensor norm_weight_c;
    if (norm_weight.has_value() && norm_weight->defined()) {
        TORCH_CHECK(norm_weight->is_xpu(), "mhc_pre: norm_weight must be on XPU");
        norm_weight_c = norm_weight->contiguous();
        TORCH_CHECK(norm_weight_c.scalar_type() == at::kBFloat16,
                    "mhc_pre: norm_weight must be bfloat16");
        TORCH_CHECK(norm_weight_c.numel() == H,
                    "mhc_pre: norm_weight must have hidden_size elements");
        TORCH_CHECK(H <= MHC_PRE_FUSED_NORM_MAX_HIDDEN,
                    "mhc_pre: fused norm supports hidden_size <= ",
                    MHC_PRE_FUSED_NORM_MAX_HIDDEN);
        norm_weight_ptr = reinterpret_cast<const bf16*>(norm_weight_c.data_ptr());
    }

    auto outer_shape = residual_c.sizes().slice(0, residual_c.dim() - 2).vec();
    auto residual_flat = residual_c.view({-1, HC, H});
    const int64_t N = residual_flat.size(0);

    auto opts_f32 = residual_c.options().dtype(at::kFloat);
    auto opts_bf16 = residual_c.options().dtype(at::kBFloat16);

    auto post_mix = at::empty({N, HC}, opts_f32);
    auto comb_mix = at::empty({N, HC2}, opts_f32);
    auto layer_input = at::empty({N, H}, opts_bf16);

    const at::Tensor pre_mix_c = deepklox::mhc::check_delayed_pre_mix(
        "mhc_pre_delayed", pre_mix, residual_c, N, HC);
    at::Tensor next_pre_mix = delayed ? at::empty({N, HC}, opts_f32) : at::Tensor();
    const float* pre_mix_in_ptr =
        pre_mix_c.defined() ? pre_mix_c.data_ptr<float>() : nullptr;
    float* pre_mix_out_ptr = delayed ? next_pre_mix.data_ptr<float>() : nullptr;

    std::vector<int64_t> ps = outer_shape;
    ps.push_back(HC);
    ps.push_back(1);
    std::vector<int64_t> cs = outer_shape;
    cs.push_back(HC);
    cs.push_back(HC);
    std::vector<int64_t> ls = outer_shape;
    ls.push_back(H);
    std::vector<int64_t> pms = outer_shape;
    pms.push_back(HC);
    auto outputs = [&]() -> std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> {
        return {post_mix.view(ps), comb_mix.view(cs), layer_input.view(ls),
                delayed ? next_pre_mix.view(pms) : next_pre_mix};
    };

    if (N == 0)
        return outputs();

    auto& queue = deepklox::mhc::getQueue();
    const int M = static_cast<int>(N);
    const int K = static_cast<int>(HC * H);
    const int N_gemm = static_cast<int>(HC3);

    // =====================================================================
    // Dispatch: vector path for small M, split-K DPAS for large M
    // =====================================================================

    // See MhcPrePolicy::delayed_small_max_tokens for the cutoffs.
    const int small_max_tokens =
        MhcPrePolicy::delayed_small_max_tokens();

#define RUN_MHC_PRE_SMALL_PATH(                                                       \
    STAGE1_GRF_SIZE, STAGE2_GRF_SIZE, TILE_N, N_SPLITS)                              \
    do {                                                                               \
        auto raw_mixes = at::empty({N_SPLITS * M, N_gemm}, opts_f32);                 \
        auto sqrsum = at::empty({N_SPLITS * M}, opts_f32);                            \
        launch_mhc_pre_stage1_vector<                                                  \
            STAGE1_GRF_SIZE, TILE_N, N_SPLITS>(                                        \
            queue,                                                                      \
            reinterpret_cast<const bf16*>(residual_flat.data_ptr()),                   \
            fn_c.data_ptr<float>(),                                                     \
            raw_mixes.data_ptr<float>(),                                                \
            sqrsum.data_ptr<float>(),                                                   \
            M,                                                                          \
            static_cast<int>(H));                                                       \
                                                                                       \
        if constexpr (N_SPLITS == 1) {                                                  \
            launch_mhc_pre_stage2<STAGE2_GRF_SIZE>(                                    \
                queue, raw_mixes.data_ptr<float>(), sqrsum.data_ptr<float>(),           \
                reinterpret_cast<const bf16*>(residual_flat.data_ptr()),               \
                hc_scale.data_ptr<float>(), hc_base.data_ptr<float>(),                  \
                post_mix.data_ptr<float>(), comb_mix.data_ptr<float>(),                 \
                reinterpret_cast<bf16*>(layer_input.data_ptr()),                       \
                M, static_cast<int>(H), static_cast<float>(rms_eps),                    \
                static_cast<float>(hc_pre_eps),                                         \
                static_cast<float>(hc_sinkhorn_eps),                                    \
                static_cast<float>(hc_post_mult_value),                                 \
                static_cast<int>(sinkhorn_repeat),                                      \
                norm_weight_ptr, static_cast<float>(norm_eps),                         \
                pre_mix_in_ptr, pre_mix_out_ptr);                                      \
        } else {                                                                        \
            launch_mhc_pre_fused_reduce_stage2<STAGE2_GRF_SIZE>(                       \
                queue, raw_mixes.data_ptr<float>(), sqrsum.data_ptr<float>(),           \
                reinterpret_cast<const bf16*>(residual_flat.data_ptr()),               \
                hc_scale.data_ptr<float>(), hc_base.data_ptr<float>(),                  \
                post_mix.data_ptr<float>(), comb_mix.data_ptr<float>(),                 \
                reinterpret_cast<bf16*>(layer_input.data_ptr()),                       \
                M, static_cast<int>(H), N_SPLITS, M, K,                                \
                static_cast<float>(rms_eps), static_cast<float>(hc_pre_eps),            \
                static_cast<float>(hc_sinkhorn_eps),                                    \
                static_cast<float>(hc_post_mult_value),                                 \
                static_cast<int>(sinkhorn_repeat),                                      \
                norm_weight_ptr, static_cast<float>(norm_eps),                         \
                pre_mix_in_ptr, pre_mix_out_ptr);                                      \
        }                                                                               \
    } while (0)

#define RUN_MHC_PRE_LARGE_PATH(                                                        \
    B_SPLIT_GRF_SIZE, BF16X2_GRF_SIZE, TF32_GRF_SIZE, REDUCE_GRF_SIZE, REDUCE_WG_SIZE) \
    do {                                                                               \
        launch_mhc_pre_splitk_gemm<                                                     \
            B_SPLIT_GRF_SIZE, BF16X2_GRF_SIZE, TF32_GRF_SIZE>(                         \
            queue, reinterpret_cast<const bf16*>(residual_flat.data_ptr()), fn_c,      \
            workspace_c.data_ptr<float>(), workspace_sqr.data_ptr<float>(),            \
            M, static_cast<int>(H), n_splits, M_padded, MhcPrePolicy::gemm_algo);      \
                                                                                       \
        launch_mhc_pre_fused_reduce_stage2<REDUCE_GRF_SIZE, REDUCE_WG_SIZE>(           \
            queue,                                                                      \
            workspace_c.data_ptr<float>(),                                              \
            workspace_sqr.data_ptr<float>(),                                            \
            reinterpret_cast<const bf16*>(residual_flat.data_ptr()),                   \
            hc_scale.data_ptr<float>(),                                                 \
            hc_base.data_ptr<float>(),                                                  \
            post_mix.data_ptr<float>(),                                                 \
            comb_mix.data_ptr<float>(),                                                 \
            reinterpret_cast<bf16*>(layer_input.data_ptr()),                           \
            M, static_cast<int>(H),                                                     \
            n_splits, M_padded, K_val,                                                  \
            static_cast<float>(rms_eps),                                                \
            static_cast<float>(hc_pre_eps),                                             \
            static_cast<float>(hc_sinkhorn_eps),                                        \
            static_cast<float>(hc_post_mult_value),                                     \
            static_cast<int>(sinkhorn_repeat),                                          \
            norm_weight_ptr, static_cast<float>(norm_eps),                             \
            pre_mix_in_ptr, pre_mix_out_ptr);                                          \
    } while (0)

    if (M < small_max_tokens) {
        // --- Small M: Tile-N + Split-K vector path ---

        if (is_xe3p_arch()) {
            if (M < 8 && K % (8 * 8) == 0)
                RUN_MHC_PRE_SMALL_PATH(128, 128, 2, 8);
            else if (M < 12 && K % (4 * 8) == 0)
                RUN_MHC_PRE_SMALL_PATH(128, 128, 3, 4);
            else
                RUN_MHC_PRE_SMALL_PATH(128, 128, 4, 1);
        } else {
            TORCH_CHECK(false, "mhc_pre: unsupported GPU architecture for small-M runtime dispatch");
        }
    } else {
        // --- Large M: Split-K DPAS GEMM → Fused Reduce+Stage2 ---
        auto [n_splits, M_padded, K_val, N_g] = mhc_pre_splitk_params(M, static_cast<int>(H));
        auto workspace_c   = at::empty({n_splits * M_padded, N_g}, opts_f32);
        auto workspace_sqr = at::empty({n_splits * M_padded}, opts_f32);

        if (is_xe3p_arch()) {
            RUN_MHC_PRE_LARGE_PATH(128, 256, 512, 128, 128);
        } else {
            TORCH_CHECK(false, "mhc_pre: unsupported GPU architecture for large-M runtime dispatch");
        }
    }

#undef RUN_MHC_PRE_SMALL_PATH
#undef RUN_MHC_PRE_LARGE_PATH

    return outputs();
}

}  // namespace mhc_pre_delayed_detail

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> mhc_pre_delayed(
    const at::Tensor& residual,
    const at::Tensor& fn,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    double rms_eps,
    double hc_pre_eps,
    double hc_sinkhorn_eps,
    double hc_post_mult_value,
    int64_t sinkhorn_repeat,
    const c10::optional<at::Tensor>& pre_mix,
    const c10::optional<at::Tensor>& norm_weight,
    double norm_eps) {
    return mhc_pre_delayed_detail::mhc_pre_impl(
        residual, fn, hc_scale, hc_base, rms_eps, hc_pre_eps, hc_sinkhorn_eps,
        hc_post_mult_value, sinkhorn_repeat, norm_weight, norm_eps,
        pre_mix, /*delayed=*/true);
}
