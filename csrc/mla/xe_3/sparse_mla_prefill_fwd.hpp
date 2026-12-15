/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include "../../flash_common_xpu.hpp"
#include "../../flash.h"

#include "cutlass/kernel_hardware_info.hpp"
#include "cutlass/device_kernel.h"
#include "cutlass/util/packed_stride.hpp"
#include <cute/tensor.hpp>
#include <cute/atom/copy_traits_xe_2d.hpp>
#include <cute/algorithm/subgroup_algorithms.hpp>

#include <cute/util/compat/device.hpp>
#include <cute/util/compat/dims.hpp>
#include <cute/util/compat/launch_policy.hpp>

#include "../../register_policy.h"

#include <cstdint>
#include <tuple>

#include "subgroup_utils.hpp"
#include "fp8_lane_dequant.hpp"
#include "mx_bdpas_quarter_rows.hpp"
#include "mha/xe_3/utils/mha_copy_slm.hpp"
#include "sparse_mla_splitkv.h"

// Fused B_H=64: Q, K and V loads use one block-2D payload per copy atom of a
// tile, stepped in place from tile to tile, instead of rewriting one shared
// payload before every load (each rewrite waits for the previous load to
// read it). One payload per load of a block (64 registers) spills.
#ifndef SPARSE_MLA_PREFILL_H64_PREPARED_PAYLOADS
#define SPARSE_MLA_PREFILL_H64_PREPARED_PAYLOADS 1
#endif

// Fused B_H=64: the softmax reference is set this many log2 units above the
// running max and only moves when a block exceeds it (0 = exact max), which
// skips most rescales of the O accumulators. The weights stay at or below 1;
// O and the row sum shrink by at most 2^tau and cancel.
#ifndef SPARSE_MLA_PREFILL_H64_LAZY_MAX_TAU
#define SPARSE_MLA_PREFILL_H64_LAZY_MAX_TAU 8
#endif

// Fused B_H=64 V4.1: scratch rows keep the bdpas output order (see
// mx_bdpas_quarter_rows.hpp) and QK / PV pair their operands by chunk, which
// removes the re-ordering moves of the staging.
#ifndef SPARSE_MLA_PREFILL_H64_QUARTER_ROWS
#define SPARSE_MLA_PREFILL_H64_QUARTER_ROWS 1
#endif

// Fused B_H=64 V4.1: the next block's rows are gathered after this block's QK
// (their latency then overlaps the softmax) instead of ahead of its K loads.
#ifndef SPARSE_MLA_PREFILL_H64_GATHER_AFTER_QK
#define SPARSE_MLA_PREFILL_H64_GATHER_AFTER_QK 1
#endif

// Fused B_H=64 without key split: the first V tile of a block is loaded ahead
// of its softmax.
#ifndef SPARSE_MLA_PREFILL_H64_EARLY_V_TILE
#define SPARSE_MLA_PREFILL_H64_EARLY_V_TILE 1
#endif

using namespace cute;

namespace FLASH_NAMESPACE {

template<int B_H_, int V_SPLIT_ = 4, int B_TOPK_ = 0,
         int NUM_SUBGROUPS_ = 0, int Q_SPLIT_ = 1,
         int D_SPLIT_GROUPS_ = 1, typename ElementCompute_ = bfloat16_t>
struct KernelTraits {
    using ElementQ = cutlass::bfloat16_t;
    using ElementKV = cutlass::bfloat16_t;
    using ElementO = cutlass::bfloat16_t;
    // DPAS operand type of the staged K/V scratch (fp16 for FP8-KV).
    using ElementCompute = ElementCompute_;

    using StrideQ = cute::tuple<int, _1, int>;
    using StrideKV = cute::tuple<int, _1, int>;
    using StrideO = cute::tuple<int, _1, int>;

    static constexpr int B_H = B_H_;      // h_q block size
    // TODO: need tuned
    // when B_H <= 16, try larger B_TOPK
    // B_TOPK_ != 0 overrides the heuristic (used by the non-fused path to shrink
    // the S=QK^T register footprint so the kernel can run in normal-GRF mode).
    static constexpr int B_TOPK = B_TOPK_ > 0 ? B_TOPK_ : (B_H > 16 ? 128 : 256);    // topk_length block size

    static constexpr int D_PE = 64;
    static constexpr int D_V = 512;
    // TODO: need tuned
    // V_SPLIT_ is templated so the fused single-kernel variant can request
    // V_SPLIT=1 (one workgroup owns the full D_V for a query row, avoiding
    // redundant gather across split workgroups). Default 4 preserves v1.
    static constexpr int V_SPLIT = V_SPLIT_;
    static_assert(V_SPLIT >= 1, "V_SPLIT must be >= 1");
    static_assert(D_V % V_SPLIT == 0, "D_V must be divisible by V_SPLIT");
    static constexpr int D_V_PER_SPLIT = D_V / V_SPLIT;
    // TODO: need tuned
    static constexpr int HEAD_DIM_TILE_SIZE = 64;
    static constexpr int stages = 1;

    static constexpr int SUBGROUP_SIZE = intel::sg_size;
    // One 128-thread workgroup fills a Xe core for the small-head prefill
    // kernels. NUM_SUBGROUPS_ overrides the heuristic for explicit sweeps.
    static constexpr int NUM_SUBGROUPS = NUM_SUBGROUPS_ > 0 ? NUM_SUBGROUPS_
                                       : (B_H > 16 ? (B_H > 32 ? 8 : 4) : 8);
    static constexpr int NUM_THREADS = NUM_SUBGROUPS * SUBGROUP_SIZE;

    // Q_SPLIT splits the query-head M dimension while retaining K-split PV.
    // Q_SPLIT=2 is the tuned dense configuration for B_H<=16; Q_SPLIT=1 keeps
    // the original split-K mapping.
    static_assert(NUM_SUBGROUPS % Q_SPLIT_ == 0, "NUM_SUBGROUPS must be divisible by Q_SPLIT_");
    static constexpr int Q_SPLIT = Q_SPLIT_;
    static constexpr int KV_SPLIT_SG = NUM_SUBGROUPS / Q_SPLIT;
    static constexpr int D_SPLIT_GROUPS = D_SPLIT_GROUPS_;
    static_assert(D_SPLIT_GROUPS >= 1,
                  "D_SPLIT_GROUPS must be positive");
    static_assert(NUM_SUBGROUPS % D_SPLIT_GROUPS == 0,
                  "NUM_SUBGROUPS must divide evenly into split-D groups");
    static constexpr int SG_PER_D_GROUP = NUM_SUBGROUPS / D_SPLIT_GROUPS;
    static_assert(D_SPLIT_GROUPS == 1 || B_H % SG_PER_D_GROUP == 0,
                  "B_H must divide evenly across each split-D group");

    // Split-D uses the canonical 32-wide DPAS reduction tile. D_QK=576 becomes
    // 18 tiles distributed 5/5/4/4 across four groups for small B_H, or 9/9
    // across the B_H=32 policy's two groups. The ordinary dense path retains
    // its tuned 64-wide tile.
    static constexpr int QK_TILE_SIZE =
        D_SPLIT_GROUPS > 1 ? 32 : HEAD_DIM_TILE_SIZE;
    using TileShapeQK =
        Shape<Int<B_H>, Int<B_TOPK>, Int<QK_TILE_SIZE>>;
    // Split-D keeps K unsplit and assigns one native M=8 tile to each
    // subgroup. Wider per-subgroup M tiles compiled but wedged the device at
    // runtime on the fused prefill path.
    using SplitDSubgroupLayoutQK =
        Layout<Shape<Int<SG_PER_D_GROUP>, _1, _1>>;
    using SubgroupLayoutQK = conditional_t<(D_SPLIT_GROUPS > 1),
        SplitDSubgroupLayoutQK,
        conditional_t<(B_H > 16),
        Layout<Shape<Int<NUM_SUBGROUPS>, _1, _1>>,
        Layout<Shape<Int<Q_SPLIT>, Int<KV_SPLIT_SG>, _1>>
    >>;

    // Split-D uses independent 32-wide PV accumulator chains across each
    // group's V slice: four chains for a 128-wide slice, or eight for the
    // B_H=32 policy's 256-wide slice. The ordinary dense path stays at 64.
    static constexpr int PV_TILE_SIZE =
        D_SPLIT_GROUPS > 1 ? 32 : HEAD_DIM_TILE_SIZE;
    using TileShapePV = Shape<Int<B_H>, Int<PV_TILE_SIZE>, Int<B_TOPK>>;
    // Q_SPLIT>1 routes to the reference (Q_sgs,_1,K_sgs) combined
    // split-M+split-K.
    // For split-D, keep M identical to QK and explicitly broadcast the
    // degenerate PV N mode. The QK N mode becomes PV K; it is one here because
    // every subgroup already owns the complete B_TOPK probability row.
    using SplitDSubgroupLayoutPV = decltype(make_layout(
        get<0>(SplitDSubgroupLayoutQK{}), Layout<_1, _0>{},
        get<1>(SplitDSubgroupLayoutQK{})));
    static_assert(D_SPLIT_GROUPS == 1
                      || size(SplitDSubgroupLayoutQK{}) == SG_PER_D_GROUP,
                  "split-D QK layout must consume every subgroup in its group");
    static_assert(D_SPLIT_GROUPS == 1
                      || size(SplitDSubgroupLayoutPV{}) == SG_PER_D_GROUP,
                  "split-D PV layout must consume every subgroup in its group");
    using SubgroupLayoutPV = conditional_t<(D_SPLIT_GROUPS > 1),
        SplitDSubgroupLayoutPV,
        conditional_t<(B_H > 16),
        Layout<Shape<Int<NUM_SUBGROUPS>, _1, _1>>,
        Layout<Shape<Int<Q_SPLIT>, _1, Int<KV_SPLIT_SG>>>
    >>;

    static_assert(D_V_PER_SPLIT % D_SPLIT_GROUPS == 0,
                  "D_V_PER_SPLIT must divide evenly across split-D groups");
    static constexpr int D_V_PER_GROUP = D_V_PER_SPLIT / D_SPLIT_GROUPS;
    using TileShapeOut = Shape<Int<B_H>, Int<D_V_PER_GROUP>>;

    constexpr static int SGTileQ = get<0>(shape_div(TileShapeQK{}, shape(SubgroupLayoutQK{})))();
    constexpr static int MAX_M_DPAS = 8;
    static_assert(D_SPLIT_GROUPS == 1 || SGTileQ == MAX_M_DPAS,
                  "split-D must retain the native DPAS M=8 tile");
    using MMAOperation = XE_DPAS_TT<cute::gcd(SGTileQ, MAX_M_DPAS), float, ElementCompute>;
    using TiledMMAQK = typename TiledMMAHelper<MMA_Atom<MMAOperation>, Layout<TileShapeQK>, SubgroupLayoutQK>::TiledMMA;
    using TiledMMAPV = typename TiledMMAHelper<MMA_Atom<MMAOperation>, Layout<TileShapePV>, SubgroupLayoutPV>::TiledMMA;
};

// KV source of sparse prefill. V32_FP8 reads params.kv as flat packed fp8
// rows whose layout follows the logical query head dim (PrefillFp8Layout):
// d_qk=576 is the DeepSeek V3.2 fp8_ds_mla cache (656 B/token), d_qk=512 is
// V32_NO_ROPE_RAW (512 B/token: the same 512 fp8 NoPE bytes, unscaled, with no
// scale bytes and no RoPE tail). V41_FP8 reads the V4.1 paged MXFP8 cache
// (528 B/token) plus an optional same-format or MXFP4 extra cache. All
// dequantize while staging the fused scratch tile.
enum class PrefillKV { BF16, V32_FP8, V41_FP8 };

// Packed fp8 KV layout of the V32_FP8 path, selected by the logical query head
// dim. The D_QK == 512 branch is V32_NO_ROPE_RAW only: the host routes V4.1
// pages to V41_FP8 and rejects every other 512-wide row for prefill. Prefill
// support for another flat 512-wide layout (V4, V32_NO_ROPE) must key this on
// ModelType first, as the decode kernels do.
template<int D_QK>
using PrefillFp8Layout =
    conditional_t<D_QK == 576, KVCacheFormat<ModelType::V32>,
                  KVCacheFormat<ModelType::V32_NO_ROPE_RAW>>;

// The fp16 compute mode stages unscaled fp16 codes and applies the per-token
// fp32 scales to the QK partials and P. Only the V3.2 row (D_QK=576) carries
// such scales; the V32_NO_ROPE_RAW row (D_QK=512) has none, so it converts its
// fp8 codes to bf16 while gathering and runs the regular bf16 compute path.
template<int D_QK, PrefillKV KV>
inline constexpr bool kPrefillFp8F16 =
    KV == PrefillKV::V32_FP8 && SPARSE_MLA_PREFILL_FP8_F16 && D_QK == 576
    && PrefillFp8Layout<D_QK>::kScaleKind == SparseFp8ScaleKind::FP32;

template<int D_QK, PrefillKV KV>
using FusedPrefillComputeElement = conditional_t<
    kPrefillFp8F16<D_QK, KV>, cutlass::half_t, bfloat16_t>;

template<int D_QK, bool HAVE_TOPK_LENGTH, bool HAS_ATTN_SINK,
         typename Traits, bool FUSED = false, bool SPLIT_KV = false,
         PrefillKV KV = PrefillKV::BF16>
class DensePrefillFwdKernel {
public:
    static constexpr bool KV_FP8 = KV == PrefillKV::V32_FP8;
    static constexpr bool KV_V41 = KV == PrefillKV::V41_FP8;
    static_assert(!KV_FP8 || (FUSED && (D_QK == 576 || D_QK == 512)),
                  "fp8 KV prefill requires the fused path and D_QK=576 (V3.2) "
                  "or D_QK=512 (V32_NO_ROPE_RAW)");
    static_assert(!KV_V41 || (FUSED && D_QK == 512),
                  "V4.1 KV prefill requires the fused path and D_QK=512");
    using ElementQ = typename Traits::ElementQ;
    using ElementKV = typename Traits::ElementKV;
    using ElementO = typename Traits::ElementO;
    using ElementCompute = typename Traits::ElementCompute;
    // F16: the scratch holds unscaled fp16 KV codes; per-token scales are
    // applied to each D group's partial QK scores and to P.
    static constexpr bool F16 = is_same_v<ElementCompute, cutlass::half_t>;
    static_assert(!F16 || (KV_FP8 && Traits::D_SPLIT_GROUPS > 1),
                  "fp16 compute requires the fp8 KV split-D path");
    // P is scaled by s/ref * PV_F16_RANGE, keeping it well inside fp16.
    static constexpr float PV_F16_RANGE = 256.0f;
    static constexpr float PV_F16_LIMIT = 65000.0f;
    // B_H=32 reads scales staged in SLM; per-block KV-row gathers cost more
    // there than for B_H<=16, where they overlap the K loads.
    static constexpr bool SCALES_IN_SLM = F16 && Traits::B_H == 32;
    using TiledMMAQK = typename Traits::TiledMMAQK;
    using TiledMMAPV = typename Traits::TiledMMAPV;
    using TileShapeQK = typename Traits::TileShapeQK;
    using TileShapePV = typename Traits::TileShapePV;
    using TileShapeOut = typename Traits::TileShapeOut;
    using ElementS = typename TiledMMAQK::ValTypeD;
    using ElementA = typename TiledMMAPV::ValTypeD;

    // Split k-reduced tiles between participating subgroups.
    using ReduceK = decltype(size<3>(typename TiledMMAPV::ThrLayoutVMNK{}));
    static_assert(!(FUSED && Traits::D_SPLIT_GROUPS > 1)
                      || ReduceK{} == _1{},
                  "split-D PV must not introduce a second K reduction");

    // (8,1,4)
    using SingleFragA = decltype(TiledMMAPV{}.get_slice(0).partition_sg_fragment_C(make_identity_tensor(select<0,1>(TiledMMAPV{}.tile_mnk()))));
    // （8,1,4,8)
    static_assert(Traits::D_V_PER_GROUP % get<1>(TileShapePV{}) == 0,
                  "D_V_PER_GROUP must be divisible by TileShapePV N dimension");
    using FragA = expand_sg_fragment_t<
        SingleFragA, 1, Traits::D_V_PER_GROUP / get<1>(TileShapePV{})>;
    // storing updated global row-max and row-sum
    // (1) - thr_id 0 ~ B_H-1 holds max of each row
    using FragARow = decltype(reduce<1>(FragA{}, sycl::plus<void>{}));
    // static_assert(is_same_v<decltype(FragA{}.shape()), float>, "dtype mismatch");

    static auto reduce_sg_v_helper() {
        constexpr auto v_total_sg = get<1>(SGTileShapeA{}) / intel::_SGSize{};
        constexpr auto v_avail_sg = ReduceK{} / ReduceSGQ{};
        return Int<(v_total_sg > v_avail_sg) ? cute::gcd(v_total_sg, v_avail_sg) : v_total_sg>{};
    }

    // Split-local accumulator tile over V dimension, e.g. (8, 128) when V_SPLIT=4.
    using SGTileShapeA = decltype(atuple_coshape(FragA{}.tv_layout()));
    // (8)
    using ReduceSGQ = decltype(cute::gcd(get<0>(SGTileShapeA{}), ReduceK{}));
    // (2)
    using ReduceSGV = decltype(reduce_sg_v_helper());
    // (8, 2)
    using ReduceSGLayout = decltype(make_identity_layout(Shape<ReduceSGQ, ReduceSGV>{}));
    // (1, 256)
    using SGTileShapeO = decltype(shape_div(take<0,2>(SGTileShapeA{}), shape(ReduceSGLayout{})));

    // static_assert(is_same_v<decltype(SGTileShapeO{}), float>, "dtype mismatch");

    using ReduceFragA = decltype(make_subgroup_tensor<ElementA>(
        make_layout(select<1,0>(SGTileShapeO{}),
                    Stride<E<1>, E<0>>{})
    ));
    using ReduceFragARow = decltype(reduce<1>(ReduceFragA{}, sycl::plus<void>{}));

    using SGPerWG = decltype(product(take<1,4>(shape(typename TiledMMAPV::ThrLayoutVMNK{}))));

    using GmemLayoutO = Layout<Shape<int, Int<Traits::D_V_PER_GROUP>>,
                               Stride<Int<Traits::D_V>, _1>>;
    using TensorO2D = decltype(make_tensor(make_gmem_ptr((ElementO*)nullptr), GmemLayoutO{}));
    static auto default_tiled_copy_O_helper() {
        if constexpr (ReduceK{} == _1{})
            return make_block_2d_copy_D(TiledMMAPV{}, TensorO2D{});
        else
            return make_block_2d_copy_D_subtiled(TiledMMAPV{}, ReduceFragA{}.tv_layout(), ReduceSGLayout{}, TensorO2D{});
    }

    using TiledCopyO = decltype(default_tiled_copy_O_helper());

    // SLM padding to avoid bank conflicts on Intel XPU.
    // Power-of-2 D_QK strides (e.g., 512) cause all SIMD16 lanes to hit the same SLM bank,
    // resulting in serialized access. Padding by 64 elements makes D_QK=512 use a 576-element
    // row stride (1152 bytes), which is empirically conflict-free (same as D_QK=576 kernel).
    // static constexpr int SLM_STRIDE = ((D_QK & (D_QK - 1)) == 0) ? D_QK + 64 : D_QK;

    struct SharedStorageNonReduceK {};

    using SplitDFragS = decltype(TiledMMAQK{}.get_slice(0)
        .partition_sg_fragment_C(
            make_identity_tensor(select<0,1>(TiledMMAQK{}.tile_mnk()))));
    static constexpr int SplitDRowsPerSG =
        Traits::B_H / Traits::SG_PER_D_GROUP;
    static constexpr int SplitDFragSSize =
        SplitDRowsPerSG * Traits::B_TOPK;
    struct SharedStorageSplitD {
        // Partial QK scores produced by every D group.
        cute::array<ElementS,
                    Traits::D_SPLIT_GROUPS * Traits::SG_PER_D_GROUP
                        * SplitDFragSSize> partial_s;
        cute::array<float, SCALES_IN_SLM ? Traits::B_TOPK * 4 : 1> col_scale;
    };

    // Shared memory storage
    // Note sum/max tiles are padded to 16 elements, due to limitations in CuTe block load infrastructure.
    using AlignedSGTileA_Q = C<((size<0>(SGTileShapeA{}) + intel::sg_size - 1) / intel::sg_size) * intel::sg_size>;

    struct SharedStorageReduceK {
        cute::array<ElementA, size(SGTileShapeA{}) * SGPerWG{}> a_data;
        cute::array<ElementA,   AlignedSGTileA_Q{} * SGPerWG{}> a_sum_data, a_max_data;
    };

    using SharedStorage = conditional_t<
        (FUSED && Traits::D_SPLIT_GROUPS > 1), SharedStorageSplitD,
        conditional_t<(ReduceK{} > 1), SharedStorageReduceK,
                      SharedStorageNonReduceK>>;
    static constexpr int SharedStorageSize = is_empty_v<SharedStorage> ? size_t(0)
                                                                        : sizeof(SharedStorage);
    using Params = conditional_t<SPLIT_KV, SparsePrefillSplitKVParams,
                                 SparseAttnFwdParams>;

    // D512 keeps the measured 16-byte/lane gather. D576 otherwise needs five
    // SIMD passes per row (the fifth is only half active), so use 32 bytes/lane
    // there to reduce the message chain to three passes. Both paths retain the
    // same load-all-rows-before-store schedule.
    static constexpr int GATHER_DWORDS_PER_LANE = D_QK == 576 ? 8 : 4;
    using GatherPackedElement =
        cute::intel::vector_t<uint32_t, GATHER_DWORDS_PER_LANE>;
    static constexpr int GATHER_ELEMENTS_PER_LANE =
        sizeof(GatherPackedElement) / sizeof(ElementKV);
    static_assert(!FUSED || sizeof(GatherPackedElement) == sizeof(ElementKV) * GATHER_ELEMENTS_PER_LANE,
                  "GatherPackedElement must cover exactly one lane chunk");
    static_assert(!FUSED || D_QK % GATHER_ELEMENTS_PER_LANE == 0,
                  "D_QK must be divisible by one fused gather vector");
    static_assert(!FUSED || D_QK % Traits::QK_TILE_SIZE == 0,
                  "fused Split-D requires D_QK to be divisible by the staging tile");
    static_assert(!FUSED || D_QK == 512 || D_QK == 576,
                  "fused Split-D is validated only for D_QK 512 or 576");
    static_assert(!FUSED || Traits::D_V_PER_SPLIT % Traits::PV_TILE_SIZE == 0,
                  "fused Split-D requires D_V_PER_SPLIT to be divisible by the staging tile");

    CUTLASS_DEVICE
    void operator()(const Params& params, char* smem_buf) const {
        const int num_head_blocks = ceil_div(params.h_q, Traits::B_H);
        const int wg_id = int(BlockIdxX());
        const int seq_idx = wg_id / num_head_blocks;
        const int head_bid = wg_id % num_head_blocks;
        const int v_split_idx = int(BlockIdxY());
        run_work_item(params, smem_buf, seq_idx, head_bid, v_split_idx,
                      /*slot_idx=*/seq_idx);
    }

    // Execute one logical dense-grid work item. Explicit coordinates let the
    // direct fused wrapper reuse the exact tuned non-fused implementation.
    CUTLASS_DEVICE
    void run_work_item(const Params& params, char* smem_buf, int seq_idx,
                       int head_bid, int v_split_idx, int slot_idx,
                       int split_idx = 0) const {
        using namespace sycl::ext::oneapi::this_work_item;

        SharedStorage &shared_storage = *reinterpret_cast<SharedStorage *>(smem_buf);

        const ElementQ* q = params.q;
        const ElementKV* gathered_k = params.gathered_k;
        const int* topk_length = params.topk_length;
        ElementO* out = params.out;
        float* max_logits = params.max_logits;
        float* lse = params.lse;
        const int64_t seq_idx_64 = seq_idx;
        if constexpr (SPLIT_KV) {
            out = params.o_accum
                + static_cast<int64_t>(split_idx)
                    * params.stride_o_accum_split;
            max_logits = params.max_logits_accum
                + static_cast<int64_t>(split_idx)
                    * params.stride_max_logits_accum_split;
            lse = params.lse_accum
                + static_cast<int64_t>(split_idx)
                    * params.stride_lse_accum_split;
        }

        const int thr_id = int(ThreadIdxX());
        const int sg_id = thr_id / Traits::SUBGROUP_SIZE;
        const int tid_in_sg = thr_id % Traits::SUBGROUP_SIZE;
        const int d_group_id = Traits::D_SPLIT_GROUPS > 1
            ? sg_id / Traits::SG_PER_D_GROUP : 0;
        const int sg_id_in_d_group = Traits::D_SPLIT_GROUPS > 1
            ? sg_id % Traits::SG_PER_D_GROUP : sg_id;
        const int effective_thr_id = Traits::D_SPLIT_GROUPS > 1
            ? sg_id_in_d_group * Traits::SUBGROUP_SIZE + tid_in_sg
            : thr_id;
        const int cur_v_start_idx =
            v_split_idx * Traits::D_V_PER_SPLIT
            + d_group_id * Traits::D_V_PER_GROUP;

        // using GmemLayoutQ = Layout<Shape<int, Int<D_QK>>, Stride<int, _1>>;
        // using GmemLayoutO = Layout<Shape<int, Int<Traits::D_V_PER_SPLIT>>, Stride<int, _1>>;

        auto *q_ptr = q + seq_idx_64 * params.stride_q_s_q;
        auto q_layout = make_layout(
            make_shape(params.h_q, Int<D_QK>{}),
            make_stride(Int<D_QK>{}, _1{}));
        Tensor Q = make_tensor(make_gmem_ptr(q_ptr), q_layout);

        auto * out_ptr = out
            + seq_idx_64 * params.h_q * Traits::D_V;
        auto o_layout = make_layout(
            make_shape(params.h_q, Int<Traits::D_V>{}),
            make_stride(Int<Traits::D_V>{}, _1{}));
        Tensor O = make_tensor(make_gmem_ptr(out_ptr), o_layout);

        Tensor proxyQ = make_identity_tensor(Q.shape());
        // S = Q@K^T
        // P = Softmax(S)
        // (64,64)
        Tensor proxyP = make_identity_tensor(select<0,1>(TileShapeQK{})); // (h,k)
        // O = P@V
        Tensor proxyO = make_identity_tensor(O.shape());

        // Fused Split-D reuses one compact [B_TOPK,D_QK] workspace tile across
        // all topk blocks. Four subgroup groups consume disjoint D slices for QK
        // and PV, so the tile is gathered once and reused for both GEMMs.
        // Non-fused keeps its original dense [topk,D_QK] workspace layout.
        auto* gathered_k_ptr = [&]() {
            if constexpr (FUSED) {
                constexpr int FUSED_SLOT_STRIDE =
                    Traits::B_TOPK * D_QK;
                return gathered_k
                    + static_cast<int64_t>(slot_idx) * FUSED_SLOT_STRIDE;
            } else {
                return gathered_k
                    + static_cast<int64_t>(slot_idx)
                        * params.stride_gathered_k_s_q;
            }
        }();
        auto* gathered_v_ptr = gathered_k_ptr + cur_v_start_idx;
        auto K = [&]() {
            if constexpr (FUSED) {
                auto layout = make_layout(
                    make_shape(Int<Traits::B_TOPK>{}, Int<D_QK>{}),
                    make_stride(Int<D_QK>{}, _1{}));
                return make_tensor(
                    make_gmem_ptr(reinterpret_cast<ElementCompute*>(
                        const_cast<ElementKV*>(gathered_k_ptr))),
                    layout);
            } else {
                auto layout = make_layout(
                    make_shape(params.topk, Int<D_QK>{}),
                    make_stride(Int<D_QK>{}, _1{}));
                return make_tensor(
                    make_gmem_ptr(const_cast<ElementKV*>(gathered_k_ptr)),
                    layout);
            }
        }();
        auto V = [&]() {
            if constexpr (FUSED) {
                auto layout = make_layout(
                    make_shape(Int<Traits::D_V_PER_GROUP>{},
                               Int<Traits::B_TOPK>{}),
                    make_stride(_1{}, Int<D_QK>{}));
                return make_tensor(
                    make_gmem_ptr(reinterpret_cast<ElementCompute*>(
                        const_cast<ElementKV*>(gathered_v_ptr))),
                    layout);
            } else {
                auto layout = make_layout(
                    make_shape(Int<Traits::D_V_PER_SPLIT>{}, params.topk),
                    make_stride(_1{}, Int<D_QK>{}));
                return make_tensor(
                    make_gmem_ptr(const_cast<ElementKV*>(gathered_v_ptr)),
                    layout);
            }
        }();
        Tensor proxyK = make_identity_tensor(K.shape());
        Tensor proxyV = make_identity_tensor(V.shape());
        constexpr int V_TILE_PER_SPLIT =
            Traits::D_V_PER_GROUP / get<1>(TileShapePV{});
        auto tile_shape_v = make_shape(
            Int<Traits::D_V_PER_GROUP>{}, get<2>(TileShapePV{}));

        // (8,64,9)
        Tensor gQ = local_tile(proxyQ, TileShapeQK{}, make_coord(head_bid,_,_), Step<_1, X, _1>{}); // (h,d,D)
        Tensor gK = local_tile(proxyK, TileShapeQK{}, make_coord(_, _, _), Step<X, _1, _1>{}); // (k,d,K,D)
        Tensor gV = local_tile(proxyV, tile_shape_v, make_coord(0, _)); // (v,k,K)
        Tensor gV_split = local_tile(gV, TileShapePV{}, make_coord(_, _, 0), Step<X, _1, _1>{}); // (v,k,VV,K)
        const int output_d_tile =
            v_split_idx * Traits::D_SPLIT_GROUPS + d_group_id;
        Tensor gO = local_tile(
            proxyO, TileShapeOut{}, make_coord(head_bid, output_d_tile));

        TiledMMAQK mma_qk{};
        TiledMMAPV mma_pv{};

        // (V,M,N,K)
        //  V -> num threads per MMA atom
        //  M -> repetition of M dimension in MMA operation
        //  N -> repetition of N dimension in MMA operation
        //  K -> repetition of reduction dimension in MMA operation
        // V*M*N*K == total threads participating in the MMA operation
        //
        // (16,1,1,16)
        // static_assert(is_same_v<decltype(typename Traits::TiledMMAQK::ThrLayoutVMNK{}), float>, "dtype mismatch");

        // create tiled copy for loading from gmem or storing to gmem
        auto tiled_copy_Q = make_block_2d_copy_A(mma_qk, Q);
        // auto tiled_copy_O = make_block_2d_copy_D(mma_pv, O);
        // using TensorO2D = decltype(O(append<rank_v<decltype(O)>>(make_coord(_,_),0)));
        // using TensorO2D = decltype(O);
        // static_assert(is_same_v<decltype(TensorO2D{}.shape()), float>, "dtype mismatch");
        // auto tiled_copy_O = (ReduceK{} > _1{}) ? make_block_2d_copy_D_subtiled(mma_pv, ReduceFragA{}.tv_layout(), ReduceSGLayout{}, TensorO2D{})
        //                                     : make_block_2d_copy_D(mma_pv, O);
        TiledCopyO tiled_copy_O{O};
        // get copy slice for each work item
        auto thr_copy_q = tiled_copy_Q.get_slice(effective_thr_id);
        auto thr_copy_o = tiled_copy_O.get_slice(effective_thr_id);
        auto tiled_copy_k = make_block_2d_copy_B(mma_qk, K);
        auto tiled_copy_v = make_block_2d_copy_B(mma_pv, V);
        auto thr_copy_k = tiled_copy_k.get_slice(effective_thr_id);
        auto thr_copy_v = tiled_copy_v.get_slice(effective_thr_id);

        auto thr_mma_qk = mma_qk.get_slice(effective_thr_id);
        auto thr_mma_pv = mma_pv.get_slice(effective_thr_id);

        // (((8,2),2),1,1,9)
        auto tQgQ = thr_copy_q.partition_S(gQ);        // (atom_val,q',d',D)
        auto tKgK = thr_copy_k.partition_S(gK);        // (atom_val,k',d',K,D)
        auto tVgV = thr_copy_v.partition_S(gV_split);  // (atom_val,v',k',VV,K)
        if constexpr (FUSED) {
            CUTE_STATIC_ASSERT_V(
                size<4>(tKgK) == C<D_QK / Traits::QK_TILE_SIZE>{});
            CUTE_STATIC_ASSERT_V(size<3>(tVgV) == C<V_TILE_PER_SPLIT>{});
            static_assert(V_TILE_PER_SPLIT == 4 || V_TILE_PER_SPLIT == 8,
                          "fused split-D supports four or eight PV tiles per group");
        }

        /* Create register fragments for MMA and copies */
        auto tSrQ = thr_mma_qk.partition_sg_fragment_A(gQ(_,_,0));
        auto tQrQ = thr_copy_q.partition_sg_fragment_D(gQ(_,_,0));

        auto tOrO = thr_copy_o.partition_sg_fragment_S(gO);
        auto tOgO = thr_copy_o.partition_D(gO);

        auto tKrK = thr_copy_k.partition_sg_fragment_D(gK(_,_,0,0));
        auto tSrK = thr_mma_qk.partition_sg_fragment_B(gK(_,_,0,0));

        // The second K fragment overlaps the next K block load with the current
        // reorder + DPAS on fused B_H=8/16/32.
        decltype(tKrK) tKrK_next;

        // Q is invariant across topk blocks. A tuple plus compile-time get<I>
        // keeps every slot statically named after unrolling; an indexable
        // fragment array previously lowered into private address-space memory.
        // F16 keeps Q resident already converted to the fp16 MMA fragment.
        using QFragment = conditional_t<F16, decltype(tSrQ), decltype(tQrQ)>;
        auto resident_q = [&]() {
            if constexpr (FUSED && Traits::B_H == 32) {
                return cute::make_tuple(
                    QFragment{}, QFragment{}, QFragment{},
                    QFragment{}, QFragment{}, QFragment{},
                    QFragment{}, QFragment{}, QFragment{});
            } else if constexpr (FUSED && (Traits::B_H == 16 || Traits::B_H == 8)) {
                return cute::make_tuple(
                    QFragment{}, QFragment{}, QFragment{},
                    QFragment{}, QFragment{});
            } else {
                return cute::tuple<>{};
            }
        }();

        auto tSrS = thr_mma_qk.partition_sg_fragment_C(proxyP);
        // F16 with two V scale groups per D group accumulates the second
        // group's NoPE scores separately before combining.
        decltype(tSrS) tSrS_hi;
        // Per-column (token) validity and V/K scales for this D group.
        using ColFrag = decltype(reduce<0>(tSrS, sycl::plus<void>{}));
        ColFrag col_valid, col_s0, col_s1;
        // IDX_PF: lane l holds the tokens of block columns l and l + SG
        // (-1 if invalid); the next block's are loaded one block ahead.
        constexpr bool IDX_PF = (F16 && SPARSE_MLA_PREFILL_FP8_IDX_PF)
            || (KV_V41 && SPARSE_MLA_PREFILL_V41_IDX_PF);
        constexpr int COL_TOK = Traits::B_TOPK / Traits::SUBGROUP_SIZE;
        static_assert(!IDX_PF
                          || (COL_TOK == 2
                              && Traits::SUBGROUP_SIZE
                                  % Traits::NUM_SUBGROUPS == 0),
                      "index prefetch expects two columns per lane");
        [[maybe_unused]] int cur_tok[COL_TOK], nxt_tok[COL_TOK];

        // KV_PF (V4.1): the next block's raw MXFP8/MXFP4 rows are gathered
        // into registers before the current block's QK/PV, so the gather
        // latency overlaps the GEMMs; they are dequantized into the scratch
        // tile at the start of the next iteration. Row r of a subgroup is
        // block column sg_id + r * NUM_SUBGROUPS, as in the staged gather.
        static constexpr int PF_ROWS =
            Traits::B_TOPK / Traits::NUM_SUBGROUPS;
        static constexpr int PF_ITERS =
            KVCacheFormat<ModelType::V41>::kNopeBytes / 16
            / Traits::SUBGROUP_SIZE;
        // The staged rows stay live across QK/PV: PF_ROWS * PF_ITERS * 4 GRFs
        // (32 for B_H=16/32). B_H=8 has 8 rows per subgroup on top of its
        // fully staged K tiles; prefetching them (all, or half with the rest
        // gathered before the store barrier) measured 17% slower, so it keeps
        // the synchronous gather.
        constexpr bool KV_PF =
            KV_V41 && IDX_PF && SPARSE_MLA_PREFILL_V41_KV_PF
            && PF_ROWS <= SPARSE_MLA_PREFILL_V41_KV_PF_ROWS;
        // MXFP8 uses pf_data[r][0..PF_ITERS), MXFP4 only pf_data[r][0].
        [[maybe_unused]] Fp8x16Lane pf_data[KV_PF ? PF_ROWS : 1][PF_ITERS];
        // UE8M0 scale byte of chunk `it` at bits [8*it, 8*it+8).
        [[maybe_unused]] uint32_t pf_scales[KV_PF ? PF_ROWS : 1];
        // Rows are staged with block messages and dequantized on the matrix
        // engine; its one-hot selector registers are built once.
        constexpr bool BLOCK_ROWS =
            KV_PF && SPARSE_MLA_PREFILL_V41_BLOCK_ROWS;
        // Direct 64-head kernel: key lengths, block counts and row addresses
        // are kept scalar (one value per work-group).
        constexpr bool ROW_OFFSETS =
            BLOCK_ROWS && FUSED && Traits::B_H == 64 && !SPLIT_KV;
        auto wg_uniform = [](int value) {
            if constexpr (ROW_OFFSETS) {
                return assert_uniform(value);
            } else {
                return value;
            }
        };
        [[maybe_unused]] MxSelBlock mx_sel8{};
        [[maybe_unused]] MxSelBlock mx_sel4{};
        if constexpr (BLOCK_ROWS) {
            mx_sel8 = mxfp8_bdpas_selectors();
            mx_sel4 = mxfp4_bdpas_selectors();
        }
        // Scratch chunk 8q + r (16 values) holds values 64r + 16q .. + 15.
        constexpr bool QUARTER_ROWS =
            BLOCK_ROWS && FUSED && Traits::B_H == 64
            && Traits::D_SPLIT_GROUPS == 1 && !F16 && D_QK == 512
            && SPARSE_MLA_PREFILL_H64_PREPARED_PAYLOADS
            && SPARSE_MLA_PREFILL_H64_QUARTER_ROWS;

        // TODO: use inline asm for loading gmem?
        const int length_idx = params.length_rows > 1
            ? seq_idx / params.length_rows : seq_idx;
        const int real_topk_length = wg_uniform(
            HAVE_TOPK_LENGTH && topk_length != nullptr
                ? *(topk_length + length_idx) : params.topk);

        const int* gathered_valid_mask = nullptr;
        if constexpr (!FUSED) {
            gathered_valid_mask = params.gathered_valid_mask
                + static_cast<int64_t>(slot_idx)
                    * params.stride_gathered_mask_s_q;
        }

        // copy one tile of Q and K to call mma
        const int* gather_indices = params.indices
            + seq_idx_64 * params.stride_indices_s_q;
        ElementKV* split_d_scratch =
            const_cast<ElementKV*>(gathered_k_ptr);
        const int gather_len = real_topk_length;

        // One top-k range and its cache. V4.1 attends the main range, then an
        // optional extra range sharing the softmax state; the two are tiled
        // independently, so blocks [0, main_blocks) read the main cache and the
        // rest the extra cache. Other KV formats only have the main range.
        struct TopkScope {
            const int* indices;
            int len;   // valid top-k prefix, clamped to the range's top-k
            int s_kv;  // tokens in the range's cache
            const uint8_t* kv;  // V4.1 paged cache
            int page_block_size, page_block_shift;
            int64_t stride_kv_block;
        };
        const TopkScope main_scope{
            gather_indices, cute::min(gather_len, params.topk), params.s_kv,
            reinterpret_cast<const uint8_t*>(params.kv),
            params.page_block_size, params.page_block_shift,
            params.stride_kv_block};
        TopkScope extra_scope{nullptr, 0, 0, nullptr, 0, -1, 0};
        if constexpr (KV_V41) {
            if (params.extra_kv != nullptr) {
                const int extra_len = wg_uniform(
                    HAVE_TOPK_LENGTH && params.extra_topk_length != nullptr
                        ? params.extra_topk_length[length_idx]
                        : params.extra_topk);
                extra_scope = TopkScope{
                    params.extra_indices
                        + seq_idx_64 * params.stride_extra_indices_s_q,
                    cute::min(extra_len, params.extra_topk),
                    params.extra_s_kv, params.extra_kv,
                    params.extra_page_block_size,
                    params.extra_page_block_shift,
                    params.stride_extra_kv_block};
            }
        }
        const int main_blocks = ceil_div(main_scope.len, Traits::B_TOPK);
        // A scope's rows have 32-bit byte offsets when its pages hold a power
        // of two tokens and the last row ends below 4 GiB.
        auto scope_rows_u32 = [](const TopkScope& scope) {
            if (scope.page_block_shift < 0 || scope.stride_kv_block < 0) {
                return false;
            }
            const uint64_t last_page = static_cast<uint64_t>(
                (cute::max(scope.s_kv, 1) - 1) >> scope.page_block_shift);
            const uint64_t page_bytes =
                static_cast<uint64_t>(scope.page_block_size)
                * KVCacheFormat<ModelType::V41>::kTokenStrideBytes;
            return last_page * static_cast<uint64_t>(scope.stride_kv_block)
                    + page_bytes
                < 0xFFFFFFFFull;
        };
        [[maybe_unused]] const bool main_rows_u32 = scope_rows_u32(main_scope);
        [[maybe_unused]] const bool extra_rows_u32 =
            scope_rows_u32(extra_scope);
        [[maybe_unused]] const int sg_uniform = assert_uniform(sg_id);
        // Row gather: the scope being read (-1 none, 0 main, 1 extra) and
        // its cache geometry, switched once at the main -> extra boundary.
        [[maybe_unused]] int row_scope = -1;
        [[maybe_unused]] const uint8_t* row_kv = nullptr;
        [[maybe_unused]] uint32_t row_stride = 0u, row_mask = 0u;
        [[maybe_unused]] uint32_t row_scale_base = 0u;
        [[maybe_unused]] int row_shift = 0;
        [[maybe_unused]] bool row_u32 = false, row_mxfp4 = false;

        // Stage one compact [B_TOPK, D_QK] token tile. The same workgroup then
        // uses it for both split-D QK and its per-group PV slice, so source KV is
        // gathered only once. The slot is overwritten by the next topk block.
        auto stage_fused_topk_block = [&](int block_idx, bool is_extra) {
            if constexpr (FUSED) {
                sycl::group_barrier(get_nd_item<3>().get_group());

                const TopkScope& scope = is_extra ? extra_scope : main_scope;
                static constexpr int ROWS_PER_SG =
                    Traits::B_TOPK / Traits::NUM_SUBGROUPS;
                static_assert(Traits::B_TOPK % Traits::NUM_SUBGROUPS == 0,
                              "fused B_TOPK must divide across subgroups");
                const GatherPackedElement* sources[ROWS_PER_SG];
                GatherPackedElement* destinations[ROWS_PER_SG];
                bool valid_tokens[ROWS_PER_SG];
                int tokens[ROWS_PER_SG];
                const GatherPackedElement zero(0u);

                CUTE_UNROLL
                for (int r = 0; r < ROWS_PER_SG; ++r) {
                    const int local_topk_idx = sg_id
                        + r * Traits::NUM_SUBGROUPS;
                    const int topk_idx = block_idx * Traits::B_TOPK
                        + local_topk_idx;
                    [[maybe_unused]] const bool in_range =
                        topk_idx < scope.len;
                    int token_idx = 0;
                    if constexpr (IDX_PF) {
                        const int row = r * Traits::NUM_SUBGROUPS;
                        token_idx = sycl::select_from_group(
                            get_sub_group(),
                            row < Traits::SUBGROUP_SIZE ? cur_tok[0]
                                                        : cur_tok[1],
                            sg_id + row % Traits::SUBGROUP_SIZE);
                    } else {
                        token_idx = in_range
                            ? scope.indices[topk_idx] : -1;
                    }
                    valid_tokens[r] =
                        token_idx >= 0 && token_idx < scope.s_kv;
                    if constexpr (KV_FP8 || KV_V41) {
                        tokens[r] = valid_tokens[r] ? token_idx : 0;
                    }
                    sources[r] = valid_tokens[r]
                        ? reinterpret_cast<const GatherPackedElement*>(
                            params.kv
                            + static_cast<int64_t>(token_idx)
                                * D_QK)
                        : nullptr;
                    destinations[r] =
                        reinterpret_cast<GatherPackedElement*>(
                            split_d_scratch
                            + static_cast<int64_t>(local_topk_idx)
                                * D_QK);
                }

                // Issue all row loads before their stores for each D pass. This
                // preserves the standalone gather's useful row-level MLP while
                // keeping the live register set bounded to ROWS_PER_SG values.
                static constexpr int D_VECTORS =
                    D_QK / GATHER_ELEMENTS_PER_LANE;
                static constexpr int D_ITERS =
                    ceil_div(D_VECTORS, Traits::SUBGROUP_SIZE);
                static constexpr bool EXACT_D_VECTORS =
                    D_VECTORS % Traits::SUBGROUP_SIZE == 0;
                if constexpr (KV_FP8) {
                    // Each lane dequantizes 16-value NoPE chunks; scales stay
                    // per lane because a chunk never spans a scale group.
                    using Layout = PrefillFp8Layout<D_QK>;
                    static constexpr int CHUNK = 16;
                    static constexpr int NOPE_ITERS =
                        Layout::kNopeBytes / CHUNK / Traits::SUBGROUP_SIZE;
                    static constexpr int ROPE_LANES =
                        Layout::kRopeBytes / CHUNK;
                    static constexpr int RB =
                        ROWS_PER_SG < 4 ? ROWS_PER_SG : 4;
                    static_assert(Layout::kNopeBytes
                                      == NOPE_ITERS * CHUNK
                                          * Traits::SUBGROUP_SIZE
                                  && Layout::kScaleGroup % CHUNK == 0
                                  && ROPE_LANES <= Traits::SUBGROUP_SIZE,
                                  "fp8_ds_mla row must tile into lane chunks");
                    const uint8_t* kv8 =
                        reinterpret_cast<const uint8_t*>(params.kv);
                    // Batch the loads of RB rows before converting any.
                    CUTE_UNROLL
                    for (int r0 = 0; r0 < ROWS_PER_SG; r0 += RB) {
                        Fp8x16Lane nope[RB][NOPE_ITERS];
                        float scales[RB][NOPE_ITERS];
                        Fp8x16Lane rope[RB];
                        CUTE_UNROLL
                        for (int rr = 0; rr < RB; ++rr) {
                            const int r = r0 + rr;
                            const uint8_t* src = kv8
                                + static_cast<int64_t>(tokens[r])
                                    * Layout::kTokenStrideBytes;
                            CUTE_UNROLL
                            for (int it = 0; it < NOPE_ITERS; ++it) {
                                const int chunk = tid_in_sg
                                    + it * Traits::SUBGROUP_SIZE;
                                nope[rr][it] = Fp8x16Lane{0, 0, 0, 0};
                                scales[rr][it] = 0.0f;
                                if (valid_tokens[r]) {
                                    nope[rr][it] =
                                        *reinterpret_cast<const Fp8x16Lane*>(
                                            src + static_cast<int64_t>(chunk) * CHUNK);
                                    // Unscaled (RAW) rows carry no scale
                                    // bytes: multiplier 1.
                                    // F16 B_H<=16 uses load_col_scales.
                                    if constexpr (Layout::kScaleKind
                                                  == SparseFp8ScaleKind::NONE) {
                                        scales[rr][it] = 1.0f;
                                    } else if constexpr (!F16 || SCALES_IN_SLM) {
                                        scales[rr][it] =
                                            *reinterpret_cast<const float*>(
                                                src + Layout::kScaleByteOffset
                                                + sizeof(float)
                                                    * (chunk * CHUNK
                                                       / Layout::kScaleGroup));
                                    }
                                }
                            }
                            rope[rr] = Fp8x16Lane{0, 0, 0, 0};
                            if (valid_tokens[r] && tid_in_sg < ROPE_LANES) {
                                rope[rr] = *reinterpret_cast<const Fp8x16Lane*>(
                                    src + Layout::kRopeSrcByteOffset
                                    + static_cast<int64_t>(tid_in_sg) * CHUNK);
                            }
                        }
                        CUTE_UNROLL
                        for (int rr = 0; rr < RB; ++rr) {
                            uint8_t* dst = reinterpret_cast<uint8_t*>(
                                destinations[r0 + rr]);
                            CUTE_UNROLL
                            for (int it = 0; it < NOPE_ITERS; ++it) {
                                const int chunk = tid_in_sg
                                    + it * Traits::SUBGROUP_SIZE;
                                scratch_store_x16_wb(
                                    dst + static_cast<int64_t>(chunk) * CHUNK * 2, [&]() {
                                    if constexpr (F16) {
                                        return fp8x16_to_half(nope[rr][it]);
                                    } else {
                                        // The RAW row's constant-1 multiplier
                                        // keeps the product exact; V3.2 scales
                                        // round.
                                        return fp8x16_scaled_to_bf16<
                                            Layout::kScaleKind
                                                == SparseFp8ScaleKind::NONE,
                                            /*TIES_AWAY=*/true>(
                                            nope[rr][it], scales[rr][it]);
                                    }
                                }());
                            }
                            if (tid_in_sg < ROPE_LANES) {
                                sparse_mla_scratch_store_wb<4>(
                                    reinterpret_cast<uintptr_t>(
                                        dst + static_cast<int>(
                                            Layout::kNopeBytes * 2
                                            + tid_in_sg * CHUNK)),
                                    [&]() {
                                    if constexpr (F16) {
                                        return bf16x8_to_half(rope[rr]);
                                    } else {
                                        return rope[rr];
                                    }
                                }());
                            }
                        }
                        if constexpr (SCALES_IN_SLM) {
                            // Lanes 0 and 8 hold scale groups {0,2} and {1,3}.
                            if (tid_in_sg % 8 == 0) {
                                CUTE_UNROLL
                                for (int rr = 0; rr < RB; ++rr) {
                                    const int row = sg_id
                                        + (r0 + rr) * Traits::NUM_SUBGROUPS;
                                    CUTE_UNROLL
                                    for (int it = 0; it < NOPE_ITERS; ++it) {
                                        shared_storage.col_scale[row * 4
                                            + (tid_in_sg
                                               + it * Traits::SUBGROUP_SIZE)
                                                / 8] = scales[rr][it];
                                    }
                                }
                            }
                        }
                    }
                } else if constexpr (KV_V41) {
                    // V4.1 MXFP8: each lane dequantizes 16-value chunks of the
                    // 512 fp8 values, using one inline ue8m0 scale per 32 values.
                    using Layout = KVCacheFormat<ModelType::V41>;
                    static constexpr int CHUNK = 16;
                    static constexpr int ITERS =
                        Layout::kNopeBytes / CHUNK / Traits::SUBGROUP_SIZE;
                    static constexpr int RB =
                        ROWS_PER_SG < 4 ? ROWS_PER_SG : 4;
                    static_assert(Layout::kNopeBytes
                                      == ITERS * CHUNK * Traits::SUBGROUP_SIZE
                                  && Layout::kScaleGroup % CHUNK == 0,
                                  "V4.1 row must tile into lane chunks");
                    auto page_of = [&](int token, int& rel) {
                        int block = 0;
                        if (scope.page_block_shift >= 0) {
                            block = token >> scope.page_block_shift;
                            rel = token & (scope.page_block_size - 1);
                        } else {
                            block = token / scope.page_block_size;
                            rel = token - block * scope.page_block_size;
                        }
                        return scope.kv
                            + static_cast<int64_t>(block)
                                * scope.stride_kv_block;
                    };
                    if (is_extra && params.extra_kv_mxfp4) {
                        // MXFP4 extra cache. Lane L loads packed bytes
                        // [16L, 16L+16): one 32-value scale group, so a whole
                        // 256 B row is a single d32x4 message (MXFP8 needs two
                        // for its 512 B row) plus one scale byte per lane.
                        using Mx = SparseMxfp4Layout;
                        static_assert(Mx::kDataBytes
                                          == CHUNK * Traits::SUBGROUP_SIZE
                                      && Mx::kScaleGroup == 2 * CHUNK,
                                      "MXFP4 row must be one lane group each");
                        CUTE_UNROLL
                        for (int r0 = 0; r0 < ROWS_PER_SG; r0 += RB) {
                            Fp8x16Lane data[RB];
                            uint32_t scales[RB];
                            CUTE_UNROLL
                            for (int rr = 0; rr < RB; ++rr) {
                                const int r = r0 + rr;
                                int rel = 0;
                                const uint8_t* page = page_of(tokens[r], rel);
                                const uint8_t* src = page
                                    + static_cast<int64_t>(rel) * Mx::kTokenStrideBytes
                                    + static_cast<int>(tid_in_sg * CHUNK);
                                const uint8_t* src_scales = page
                                    + scope.page_block_size
                                        * Mx::kTokenStrideBytes
                                    + static_cast<int64_t>(rel) * Mx::kScaleBytes;
                                data[rr] = Fp8x16Lane{0, 0, 0, 0};
                                scales[rr] = 0u;
                                if (valid_tokens[r]) {
                                    data[rr] = *reinterpret_cast<
                                        const Fp8x16Lane*>(src);
                                    scales[rr] = src_scales[tid_in_sg];
                                }
                            }
                            CUTE_UNROLL
                            for (int rr = 0; rr < RB; ++rr) {
                                // 32 bf16 values = 64 B per lane.
                                uint8_t* dst = reinterpret_cast<uint8_t*>(
                                    destinations[r0 + rr])
                                    + static_cast<int64_t>(tid_in_sg) * Mx::kScaleGroup * 2;
                                const Bf16x32Lane v = mxfp4x32_scaled_to_bf16(
                                    data[rr], scales[rr]);
                                scratch_store_x16_wb(dst, v.lo);
                                scratch_store_x16_wb(dst + static_cast<int>(CHUNK * 2), v.hi);
                            }
                        }
                    } else {
                    // Batch the loads of RB rows before converting any.
                    CUTE_UNROLL
                    for (int r0 = 0; r0 < ROWS_PER_SG; r0 += RB) {
                        Fp8x16Lane data[RB][ITERS];
                        float scales[RB][ITERS];
                        CUTE_UNROLL
                        for (int rr = 0; rr < RB; ++rr) {
                            const int r = r0 + rr;
                            int rel = 0;
                            const uint8_t* page = page_of(tokens[r], rel);
                            const uint8_t* src =
                                page + static_cast<int64_t>(rel) * Layout::kTokenStrideBytes;
                            const uint8_t* src_scales =
                                src + Layout::kScaleByteOffset;
                            CUTE_UNROLL
                            for (int it = 0; it < ITERS; ++it) {
                                const int chunk = tid_in_sg
                                    + it * Traits::SUBGROUP_SIZE;
                                data[rr][it] = Fp8x16Lane{0, 0, 0, 0};
                                scales[rr][it] = 0.0f;
                                if (valid_tokens[r]) {
                                    data[rr][it] =
                                        *reinterpret_cast<const Fp8x16Lane*>(
                                            src + static_cast<int64_t>(chunk) * CHUNK);
                                    // ue8m0 holds the fp32 exponent bits.
                                    scales[rr][it] = sycl::bit_cast<float>(
                                        static_cast<uint32_t>(src_scales[
                                            chunk * CHUNK
                                                / Layout::kScaleGroup])
                                        << 23);
                                }
                            }
                        }
                        CUTE_UNROLL
                        for (int rr = 0; rr < RB; ++rr) {
                            uint8_t* dst = reinterpret_cast<uint8_t*>(
                                destinations[r0 + rr]);
                            CUTE_UNROLL
                            for (int it = 0; it < ITERS; ++it) {
                                const int chunk = tid_in_sg
                                    + it * Traits::SUBGROUP_SIZE;
                                scratch_store_x16_wb(
                                    dst + static_cast<int>(chunk * CHUNK * 2),
                                    fp8x16_scaled_to_bf16</*EXACT=*/true>(
                                        data[rr][it], scales[rr][it]));
                            }
                        }
                    }
                    }
                } else {
                CUTE_UNROLL
                for (int it = 0; it < D_ITERS; ++it) {
                    const int vec_idx =
                        tid_in_sg + it * Traits::SUBGROUP_SIZE;
                    if constexpr (!EXACT_D_VECTORS) {
                        if (vec_idx >= D_VECTORS) continue;
                    }
                    GatherPackedElement values[ROWS_PER_SG];
                    CUTE_UNROLL
                    for (int r = 0; r < ROWS_PER_SG; ++r) {
                        if (valid_tokens[r]) {
                            values[r] = sources[r][vec_idx];
                        } else {
                            values[r] = zero;
                        }
                    }
                    CUTE_UNROLL
                    for (int r = 0; r < ROWS_PER_SG; ++r) {
                        sparse_mla_scratch_store_wb<GATHER_DWORDS_PER_LANE>(
                            reinterpret_cast<uintptr_t>(
                                destinations[r] + vec_idx),
                            values[r]);
                    }
                }
                }

                sycl::group_barrier(get_nd_item<3>().get_group());
            }
        };

        auto qk_mma_into = [&](auto& loaded_q, auto& loaded_k, auto& acc) {
            if constexpr (F16) {
                reorder(loaded_k, tSrK);
                cute::gemm(mma_qk, loaded_q, tSrK, acc);
            } else {
                reorder(loaded_q, tSrQ);
                reorder(loaded_k, tSrK);
                cute::gemm(mma_qk, tSrQ, tSrK, acc);
            }
        };
        auto qk_mma_loaded_tile = [&](auto& loaded_q, auto& loaded_k) {
            qk_mma_into(loaded_q, loaded_k, tSrS);
        };

        // Validity plus this D group's per-token scales (zero when invalid);
        // issued before QK so the gathers overlap the K loads and DPAS.
        auto load_col_scales = [&](int block_idx) {
            using Fp8Layout = PrefillFp8Layout<D_QK>;
            const uint8_t* kv8 = reinterpret_cast<const uint8_t*>(params.kv);
            const int sg_base = cur_v_start_idx / Fp8Layout::kScaleGroup;
            int col_idx = tid_in_sg;
            CUTE_UNROLL
            for (int i = 0; i < col_valid.size(); ++i) {
                const int t = block_idx * Traits::B_TOPK + col_idx;
                const bool in_range =
                    t < real_topk_length && t < params.topk;
                const int token = in_range ? gather_indices[t] : -1;
                const bool valid = token >= 0 && token < params.s_kv;
                const float* sp = reinterpret_cast<const float*>(
                    kv8 + static_cast<int64_t>(valid ? token : 0)
                        * Fp8Layout::kTokenStrideBytes
                    + Fp8Layout::kScaleByteOffset) + sg_base;
                col_valid(i) = valid ? ElementS(0) : ElementS(-INFINITY);
                if constexpr (!SCALES_IN_SLM) {
                    col_s0(i) = valid ? sp[0] : 0.f;
                    if constexpr (Traits::D_V_PER_GROUP
                                  == 2 * Fp8Layout::kScaleGroup) {
                        col_s1(i) = valid ? sp[1] : 0.f;
                    }
                }
                col_idx += Traits::SUBGROUP_SIZE;
            }
        };

        // Lane l gets the tokens of columns l and l + SG of global top-k block
        // `block_idx` (main blocks first, then extra), -1 when invalid.
        auto load_block_tokens = [&](int block_idx, int (&tok)[COL_TOK]) {
            const bool ex = KV_V41 && block_idx >= main_blocks;
            const TopkScope& scope = ex ? extra_scope : main_scope;
            const int scope_block = ex ? block_idx - main_blocks : block_idx;
            CUTE_UNROLL
            for (int i = 0; i < COL_TOK; ++i) {
                const int t = scope_block * Traits::B_TOPK + tid_in_sg
                    + i * Traits::SUBGROUP_SIZE;
                const int token = t < scope.len ? scope.indices[t] : -1;
                tok[i] = token >= 0 && token < scope.s_kv ? token : -1;
            }
        };

        // KV_PF helpers. Row r of a subgroup is block column
        // sg_id + r * NUM_SUBGROUPS; `tok` holds the block's column tokens.
        auto v41_row_token = [&](int r, const int (&tok)[COL_TOK]) {
            const int row = r * Traits::NUM_SUBGROUPS;
            return sycl::select_from_group(
                get_sub_group(),
                row < Traits::SUBGROUP_SIZE ? tok[0] : tok[1],
                sg_id + row % Traits::SUBGROUP_SIZE);
        };
        auto v41_block_is_mxfp4 = [&](int block_idx) {
            return block_idx >= main_blocks && params.extra_kv_mxfp4;
        };
        // Gather one raw row (zeros when token < 0). MXFP8: lane l loads
        // chunks l and l + SG (16 B each) and packs their two UE8M0 scale
        // bytes into `scales`; MXFP4: lane l loads packed bytes
        // [16l, 16l+16) (one scale group) into data[0] and scale byte l.
        // BLOCK_ROWS: the row (two 256 B halves for MXFP8, one for MXFP4) and
        // its 16 scale bytes are loaded as single-address blocks.
        auto v41_load_kv_row = [&](int block_idx, int token,
                                   Fp8x16Lane (&data)[PF_ITERS],
                                   uint32_t& scales) {
            using Layout = KVCacheFormat<ModelType::V41>;
            using Mx = SparseMxfp4Layout;
            static_assert(Layout::kScaleBytes == Mx::kScaleBytes
                              && Mx::kDataBytes
                                  == 16 * Traits::SUBGROUP_SIZE,
                          "MXFP4 row must be one 16 B chunk per lane");
            const bool ex = block_idx >= main_blocks;
            const TopkScope& scope = ex ? extra_scope : main_scope;
            const bool mxfp4 = ex && params.extra_kv_mxfp4;
            const int data_stride = mxfp4
                ? Mx::kTokenStrideBytes : Layout::kTokenStrideBytes;
            CUTE_UNROLL
            for (int it = 0; it < PF_ITERS; ++it) {
                data[it] = Fp8x16Lane{0, 0, 0, 0};
            }
            scales = 0u;
            if (token >= 0) {
                int block = 0, rel = 0;
                if (scope.page_block_shift >= 0) {
                    block = token >> scope.page_block_shift;
                    rel = token & (scope.page_block_size - 1);
                } else {
                    block = token / scope.page_block_size;
                    rel = token - block * scope.page_block_size;
                }
                const uint8_t* page = scope.kv
                    + static_cast<int64_t>(block) * scope.stride_kv_block;
                const uint8_t* src = page + static_cast<int64_t>(rel) * data_stride;
                if (mxfp4) {
                    const uint8_t* src_scales = page
                        + static_cast<int64_t>(scope.page_block_size)
                            * Mx::kTokenStrideBytes
                        + rel * Mx::kScaleBytes;
                    if constexpr (BLOCK_ROWS) {
                        data[0] = fp8_block_load_256(src);
                        scales = fp8_block_load_scales(src_scales);
                    } else {
                        data[0] = *reinterpret_cast<const Fp8x16Lane*>(
                            src + static_cast<int>(tid_in_sg * 16));
                        scales = src_scales[tid_in_sg];
                    }
                } else if constexpr (BLOCK_ROWS) {
                    static_assert(Traits::SUBGROUP_SIZE == 16
                                      && Layout::kScaleBytes == 16,
                                  "block rows: 256 B halves, 16 scale bytes");
                    CUTE_UNROLL
                    for (int it = 0; it < PF_ITERS; ++it) {
                        data[it] = fp8_block_load_256(src + it * 256);
                    }
                    scales = fp8_block_load_scales(
                        src + Layout::kScaleByteOffset);
                } else {
                    const uint8_t* src_scales = src + Layout::kScaleByteOffset;
                    uint32_t packed_scales = 0u;
                    CUTE_UNROLL
                    for (int it = 0; it < PF_ITERS; ++it) {
                        const int chunk = tid_in_sg
                            + it * Traits::SUBGROUP_SIZE;
                        data[it] = *reinterpret_cast<const Fp8x16Lane*>(
                            src + static_cast<int>(chunk * 16));
                        packed_scales |= static_cast<uint32_t>(
                            src_scales[chunk * 16 / Layout::kScaleGroup])
                            << (8 * it);
                    }
                    scales = packed_scales;
                }
            }
        };
        auto v41_row_dst = [&](int r) {
            return reinterpret_cast<uint8_t*>(
                split_d_scratch
                + static_cast<int64_t>(sg_id + r * Traits::NUM_SUBGROUPS)
                    * D_QK);
        };
        auto v41_store_mxfp4_row = [&](int r, const Fp8x16Lane& data,
                                       uint32_t scale) {
            if constexpr (BLOCK_ROWS) {
                uint8_t* row = v41_row_dst(r);
                Bf16x32Lane v;
                if constexpr (QUARTER_ROWS) {
                    v = mxfp4_block_row_bdpas_to_quarters(data, scale, mx_sel4);
                } else {
                    v = mxfp4_block_row_bdpas_to_bf16(data, scale, mx_sel4);
                }
                scratch_store_block_512_wb(row, v.lo);
                scratch_store_block_512_wb(row + 512, v.hi);
                return;
            }
            // 32 bf16 values = 64 B per lane.
            uint8_t* dst = v41_row_dst(r)
                + tid_in_sg * SparseMxfp4Layout::kScaleGroup * 2;
            const Bf16x32Lane v = mxfp4x32_scaled_to_bf16(data, scale);
            scratch_store_x16_wb(dst, v.lo);
            scratch_store_x16_wb(dst + 32, v.hi);
        };
        auto v41_store_mxfp8_row = [&](int r,
                                       const Fp8x16Lane (&data)[PF_ITERS],
                                       uint32_t scales) {
            uint8_t* dst = v41_row_dst(r);
            if constexpr (BLOCK_ROWS) {
                static_assert(PF_ITERS == 2, "block rows: two 256 B halves");
                if constexpr (QUARTER_ROWS) {
                    const Bf16x32Lane v = fp8_block_row_bdpas_to_quarters(
                        data[0], data[1], scales, mx_sel8);
                    scratch_store_block_512_wb(dst, v.lo);
                    scratch_store_block_512_wb(dst + 512, v.hi);
                } else {
                    scratch_store_block_512_wb(
                        dst, fp8_block_256_bdpas_to_bf16<0>(
                                 data[0], scales, mx_sel8));
                    scratch_store_block_512_wb(
                        dst + 512, fp8_block_256_bdpas_to_bf16<8>(
                                       data[1], scales, mx_sel8));
                }
                return;
            }
            CUTE_UNROLL
            for (int it = 0; it < PF_ITERS; ++it) {
                const int chunk = tid_in_sg + it * Traits::SUBGROUP_SIZE;
                const float scale = sycl::bit_cast<float>(
                    ((scales >> (8 * it)) & 0xffu) << 23);
                scratch_store_x16_wb(
                    dst + static_cast<int>(chunk * 32),
                    fp8x16_scaled_to_bf16</*EXACT=*/true>(data[it], scale));
            }
        };

        // ROW_OFFSETS gather of a scope with 32-bit row offsets: the offsets
        // of a block's 32 rows are computed lane-wise; each row then takes
        // one broadcast and one message group.
        auto v41_issue_block_rows = [&](const int (&tok)[COL_TOK]) {
            if constexpr (ROW_OFFSETS) {
                using Layout = KVCacheFormat<ModelType::V41>;
                using Mx = SparseMxfp4Layout;
                static_assert(PF_ITERS == 2 && Layout::kScaleByteOffset == 512,
                              "MXFP8 row: two 256 B halves, then the scales");
                constexpr uint32_t INVALID = 0xFFFFFFFFu;
                auto row_value = [&](int r, const uint32_t (&v)[COL_TOK]) {
                    const int row = r * Traits::NUM_SUBGROUPS;
                    return sycl::group_broadcast(
                        get_sub_group(),
                        row < Traits::SUBGROUP_SIZE ? v[0] : v[1],
                        static_cast<uint32_t>(
                            sg_uniform + row % Traits::SUBGROUP_SIZE));
                };
                auto clear_row = [&](int r) {
                    CUTE_UNROLL
                    for (int it = 0; it < PF_ITERS; ++it) {
                        pf_data[r][it] = Fp8x16Lane{0, 0, 0, 0};
                    }
                    pf_scales[r] = 0u;
                };
                uint32_t page_off[COL_TOK], rel[COL_TOK], off[COL_TOK];
                CUTE_UNROLL
                for (int i = 0; i < COL_TOK; ++i) {
                    const uint32_t t = static_cast<uint32_t>(tok[i]);
                    page_off[i] = (t >> row_shift) * row_stride;
                    rel[i] = t & row_mask;
                }
                if (row_mxfp4) {
                    uint32_t scale_off[COL_TOK];
                    CUTE_UNROLL
                    for (int i = 0; i < COL_TOK; ++i) {
                        off[i] = tok[i] >= 0
                            ? page_off[i] + rel[i] * Mx::kTokenStrideBytes
                            : INVALID;
                        scale_off[i] = page_off[i] + row_scale_base
                            + rel[i] * Mx::kScaleBytes;
                    }
                    CUTE_UNROLL
                    for (int r = 0; r < PF_ROWS; ++r) {
                        const uint32_t o = row_value(r, off);
                        if (o != INVALID) {
                            fp8_block_load_mxfp4_row(
                                row_kv, o, row_value(r, scale_off),
                                pf_data[r][0], pf_scales[r]);
                        } else {
                            clear_row(r);
                        }
                    }
                } else {
                    CUTE_UNROLL
                    for (int i = 0; i < COL_TOK; ++i) {
                        off[i] = tok[i] >= 0
                            ? page_off[i] + rel[i] * Layout::kTokenStrideBytes
                            : INVALID;
                    }
                    CUTE_UNROLL
                    for (int r = 0; r < PF_ROWS; ++r) {
                        const uint32_t o = row_value(r, off);
                        if (o != INVALID) {
                            fp8_block_load_mxfp8_row(
                                row_kv, o, pf_data[r][0], pf_data[r][1],
                                pf_scales[r]);
                        } else {
                            clear_row(r);
                        }
                    }
                }
            }
        };

        // KV_PF: gather block `block_idx`'s raw rows into registers.
        auto v41_issue_kv_loads = [&](int block_idx,
                                      const int (&tok)[COL_TOK]) {
            if constexpr (ROW_OFFSETS) {
                const int ex = block_idx >= main_blocks ? 1 : 0;
                if (ex != row_scope) {
                    const TopkScope& scope = ex ? extra_scope : main_scope;
                    row_scope = ex;
                    row_kv = scope.kv;
                    row_stride = static_cast<uint32_t>(scope.stride_kv_block);
                    row_mask =
                        static_cast<uint32_t>(scope.page_block_size - 1);
                    row_scale_base =
                        static_cast<uint32_t>(scope.page_block_size)
                        * SparseMxfp4Layout::kTokenStrideBytes;
                    row_shift = scope.page_block_shift;
                    row_u32 = ex ? extra_rows_u32 : main_rows_u32;
                    row_mxfp4 = ex && params.extra_kv_mxfp4;
                }
                if (row_u32) {
                    v41_issue_block_rows(tok);
                    return;
                }
            }
            if constexpr (KV_PF) {
                CUTE_UNROLL
                for (int r = 0; r < PF_ROWS; ++r) {
                    v41_load_kv_row(block_idx, v41_row_token(r, tok),
                                    pf_data[r], pf_scales[r]);
                }
            }
        };

        // KV_PF: dequantize block `block_idx`'s staged rows into the scratch
        // tile. The barriers fence the previous block's readers and publish
        // the tile.
        auto v41_store_staged_kv = [&](int block_idx) {
            if constexpr (KV_PF) {
                sycl::group_barrier(get_nd_item<3>().get_group());
                if (v41_block_is_mxfp4(block_idx)) {
                    CUTE_UNROLL
                    for (int r = 0; r < PF_ROWS; ++r) {
                        v41_store_mxfp4_row(r, pf_data[r][0], pf_scales[r]);
                    }
                } else {
                    CUTE_UNROLL
                    for (int r = 0; r < PF_ROWS; ++r) {
                        v41_store_mxfp8_row(r, pf_data[r], pf_scales[r]);
                    }
                }
                sycl::group_barrier(get_nd_item<3>().get_group());
            }
        };

        // load_col_scales from the prefetched cur_tok.
        auto col_scales_from_tokens = [&]() {
            using Fp8Layout = PrefillFp8Layout<D_QK>;
            const uint8_t* kv8 = reinterpret_cast<const uint8_t*>(params.kv);
            const int sg_base = cur_v_start_idx / Fp8Layout::kScaleGroup;
            CUTE_UNROLL
            for (int i = 0; i < COL_TOK; ++i) {
                const bool valid = cur_tok[i] >= 0;
                const float* sp = reinterpret_cast<const float*>(
                    kv8 + static_cast<int64_t>(valid ? cur_tok[i] : 0)
                        * Fp8Layout::kTokenStrideBytes
                    + Fp8Layout::kScaleByteOffset) + sg_base;
                col_valid(i) = valid ? ElementS(0) : ElementS(-INFINITY);
                if constexpr (!SCALES_IN_SLM) {
                    col_s0(i) = valid ? sp[0] : 0.f;
                    if constexpr (Traits::D_V_PER_GROUP
                                  == 2 * Fp8Layout::kScaleGroup) {
                        col_s1(i) = valid ? sp[1] : 0.f;
                    }
                }
            }
        };

        auto read_slm_scales = [&]() {
            if constexpr (SCALES_IN_SLM) {
                const int sg_base = cur_v_start_idx / 128;
                int col_idx = tid_in_sg;
                CUTE_UNROLL
                for (int i = 0; i < col_s0.size(); ++i) {
                    col_s0(i) =
                        shared_storage.col_scale[col_idx * 4 + sg_base];
                    col_s1(i) =
                        shared_storage.col_scale[col_idx * 4 + sg_base + 1];
                    col_idx += Traits::SUBGROUP_SIZE;
                }
            }
        };

        auto scale_rS_cols = [&](auto& acc, const ColFrag& col_s) {
            CUTE_UNROLL
            for (int i = 0; i < acc.size(); ++i) {
                acc(i) *= broadcast<1>(col_s, acc, i);
            }
        };

        auto qk_gemm_one_tile = [&](int block_idx, int tile_idx) {
            copy(tiled_copy_Q, tQgQ(_,_,_,tile_idx), tQrQ);
            // Fused scratch contains the complete D_QK row for this topk
            // block: only the topk-block coordinate collapses to zero. The D
            // coordinate must remain tile_idx (especially 9 distinct tiles for
            // D_QK=576). Collapsing it made every group repeatedly multiply the
            // first 64 dimensions and corrupted virtually all logits.
            copy(tiled_copy_k,
                 tKgK(_,_,_,FUSED ? 0 : block_idx, tile_idx), tKrK);
            if constexpr (F16) {
                reorder(tQrQ, tSrQ);
                qk_mma_loaded_tile(tSrQ, tKrK);
            } else {
                qk_mma_loaded_tile(tQrQ, tKrK);
            }
        };

        auto mask_rS = [&](int block_idx, bool is_extra) {
            if constexpr (FUSED) {
                // Validity is column-only. Build one compact column fragment
                // directly from indices, then broadcast it over score rows.
                // This removes 4M scalar mask stores plus their global reloads.
                // `reduce<0>(tSrS)` was previously used only to infer this
                // fragment type, but `auto x = reduce(...)` actually executed
                // a full FP32 row reduction and then immediately overwrote all
                // of its results. Declare the same type without evaluating the
                // reduction; every element is initialized below.
                decltype(reduce<0>(tSrS, sycl::plus<void>{})) validity_mask;
                if constexpr (F16) {
                    validity_mask = col_valid;
                } else if constexpr (IDX_PF) {
                    // Same column mapping as load_block_tokens: element i is
                    // block column tid_in_sg + i * SUBGROUP_SIZE.
                    CUTE_UNROLL
                    for (int i = 0; i < validity_mask.size(); ++i) {
                        const int tok = i < COL_TOK ? cur_tok[i] : -1;
                        validity_mask(i) = tok >= 0
                            ? ElementS(0) : ElementS(-INFINITY);
                    }
                } else {
                const TopkScope& scope = is_extra ? extra_scope : main_scope;
                int col_idx = tid_in_sg;
                CUTE_UNROLL
                for (int i = 0; i < validity_mask.size(); ++i) {
                    const int topk_idx =
                        block_idx * Traits::B_TOPK + col_idx;
                    const int token_idx = topk_idx < scope.len
                        ? scope.indices[topk_idx] : -1;
                    const bool valid =
                        token_idx >= 0 && token_idx < scope.s_kv;
                    validity_mask(i) = valid ? ElementS(0)
                                             : ElementS(-INFINITY);
                    col_idx += Traits::SUBGROUP_SIZE;
                }
                }

                CUTE_UNROLL
                for (int i = 0; i < tSrS.size(); ++i) {
                    const ElementS mask =
                        broadcast<1>(validity_mask, tSrS, i);
                    tSrS(i) = mask == ElementS(0)
                        ? tSrS(i)
                        : cutlass::platform::numeric_limits<ElementS>::lowest();
                }
            } else {
                Tensor coord_S = make_identity_tensor(select<0,1>(TileShapeQK{}));
                Tensor tCgC = thr_mma_qk.partition_C(coord_S);

                CUTE_UNROLL
                for (int i = 0; i < tSrS.size(); ++i) {
                    int col_idx = get<1>(tCgC(i));
                    int topk_idx = block_idx * Traits::B_TOPK + col_idx;
                    bool is_valid = topk_idx < real_topk_length
                        && topk_idx < params.topk
                        && gathered_valid_mask[topk_idx];
                    if (!is_valid) {
                        tSrS(i) = cutlass::platform::numeric_limits<ElementS>::lowest();
                    }
                }
            }
        };

        FragA tArA;
        FragARow tA_max, tA_sum;
        cute::clear(tArA);
        cute::fill(tA_max, cutlass::platform::numeric_limits<ElementA>::lowest());
        cute::fill(tA_sum, 0.0f);
        constexpr int LAZY_MAX_TAU =
            FUSED && Traits::B_H == 64
                    && bool(ReduceK{} == _1{})
                ? SPARSE_MLA_PREFILL_H64_LAZY_MAX_TAU : 0;
        // Exact running max for the max_logits output when tA_max is the lazy
        // reference.
        [[maybe_unused]] FragARow tA_true_max;
        cute::fill(tA_true_max,
                   cutlass::platform::numeric_limits<ElementA>::lowest());

        auto online_softmax_and_rescale_o = [&](int local_block_idx) {
            auto tA_bmax = reduce<1>(tSrS, sycl::maximum{});
            auto tA_prev_max = tA_max;
            FragARow rescale;
            // Track whether ANY lane in the subgroup actually needs to rescale the
            // O accumulator (i.e. its running max moved). When nobody does, the
            // full D_V-wide tArA *= rescale multiply below can be skipped. This is
            // a subgroup-uniform predicate (subgroup_any_less), so the guard does
            // not diverge. It applies to both fused and non-fused paths: when
            // the maximum is stable, the skipped sum/O updates are exact
            // multiply-by-one operations.
            uint32_t needs_rescale = 0;
            CUTE_UNROLL
            for (int i = 0; i < tA_max.size(); i++) {
                const ElementA block_max =
                    params.sm_scale_div_log2 * tA_bmax(i);
                ElementA new_max;
                if constexpr (LAZY_MAX_TAU > 0) {
                    tA_true_max(i) = sycl::max(tA_true_max(i), block_max);
                    new_max = block_max > tA_max(i)
                        ? block_max + ElementA(LAZY_MAX_TAU) : tA_max(i);
                } else {
                    new_max = sycl::max(tA_max(i), block_max);
                }
                if (local_block_idx > 0) {
                    needs_rescale |= subgroup_any_less(tA_max(i), new_max);
                }
                tA_max(i) = new_max;
            }

            CUTE_UNROLL
            for (int i = 0; i < tSrS.size(); i++) {
                tSrS(i) = sycl::native::exp2(params.sm_scale_div_log2 * tSrS(i) - broadcast<0>(tA_max, tSrS, i));
            }

            // If no lane's running maximum moved, every rescale is exactly 1.
            // Skip both the row-sum multiply here and the O-accumulator
            // multiply below; this removes two dependent FP32 writeback chains.
            if (local_block_idx > 0 && needs_rescale) {
                CUTE_UNROLL
                for (int i = 0; i < tA_max.size(); i++) {
                    rescale(i) = sycl::native::exp2(
                        tA_prev_max(i) - tA_max(i));
                    tA_sum(i) *= rescale(i);
                }
            }

            // update global row-sum
            auto tA_bsum = reduce<1>(tSrS, sycl::plus<void>{});
            for (int i = 0; i < tA_sum.size(); i++) {
                tA_sum(i) += tA_bsum(i);
            }


            return std::make_tuple(rescale, needs_rescale);
        };

        auto tArP = thr_mma_pv.partition_sg_fragment_A(proxyP);
        auto tVrV = thr_copy_v.partition_sg_fragment_D(gV_split(_,_,0,0));
        auto tArV = thr_mma_pv.partition_sg_fragment_B(gV_split(_,_,0,0));

        auto pv_mma_loaded_tile = [&](auto& loaded_v,
                                      int local_v_tile_idx) {
            reorder(loaded_v, tArV);
            cute::gemm(mma_pv, tArP, tArV, tArA(_,_,_,local_v_tile_idx));
        };

        auto pv_gemm_one_tile = [&](int block_idx,
                                    int local_v_tile_idx) {
            // V is a 128-wide view into this D group's scratch slice, so all
            // four 32-wide local V coordinates must be preserved. Only the reused
            // topk-block coordinate is zero in fused mode.
            copy(tiled_copy_v,
                 tVgV(_,_,_,local_v_tile_idx, FUSED ? 0 : block_idx), tVrV);
              pv_mma_loaded_tile(tVrV, local_v_tile_idx);
        };

        auto reduce_L = [&]() {
            // refer to https://github.com/intel/sycl-tla/blob/main/applications/flash_attention_v2/collective/xe_fmha_fwd_epilogue.hpp#L188
            if constexpr (ReduceK{} == _1{}) {
                return std::make_tuple(tArA, tA_max, tA_sum, true);
            } else {
                /* Identify A tile ID and k block for this subgroup. */
                auto thr_vak = group<1,3>(mma_pv.get_thr_layout_vmnk()).get_flat_coord(assert_uniform(thr_id));
                auto a_tile = get<1>(thr_vak);
                auto k_blk = get<2>(thr_vak);

                /* Set up SLM tensors and partition A tiles among participating subgroups */
                auto shape_A     = append(append(SGTileShapeA{}, ReduceK{}), SGPerWG{}/ReduceK{});
                auto shape_A_row = make_shape(get<0>(SGTileShapeO{}), shape(ReduceSGLayout{}), ReduceK{}, SGPerWG{}/ReduceK{});

                /* Physical layouts, with subtile modes broken out */
                auto sA_layout = group<2,4>(flat_divide(make_ordered_layout(shape_A, Step<_1,_0,_2,_3>{}), SGTileShapeO{}));
                auto sA_row_stride = make_stride(_1{}, make_stride(get<0>(shape_A_row), _0{}),
                                                AlignedSGTileA_Q{}, AlignedSGTileA_Q{} * ReduceK{});
                auto sA_row_layout = make_layout(shape_A_row, sA_row_stride);

                /* Coordinate layouts, with subtile modes broken out */
                auto basis2 = make_basis_like(SGTileShapeO{});
                auto sA_coords = make_layout(append(SGTileShapeO{}, shape(ReduceSGLayout{})),
                                            append(basis2, product_each(zip(SGTileShapeO{}, basis2))));

                auto sA     = make_tensor(make_smem_ptr<ElementA>(&shared_storage.a_data),     sA_layout);      // (q,v,rblk_dst,rblk_src,a_tile)
                auto sA_max = make_tensor(make_smem_ptr<ElementA>(&shared_storage.a_max_data), sA_row_layout);  // (q,rblk_dst,rblk_src,a_tile)
                auto sA_sum = make_tensor(make_smem_ptr<ElementA>(&shared_storage.a_sum_data), sA_row_layout);  // (q,rblk_dst,rblk_src,a_tile)

                /* Write my contributions to SLM. */
                copy_block_r2s(tA_max, sA_max(_,_,k_blk,a_tile));
                barrier_arrive(ScopeWorkgroup, SemanticsRelease | SemanticsWGMemory);
                copy_block_r2s(tA_sum, sA_sum(_,_,k_blk,a_tile));
                copy_block_r2s(tArA, sA(_,_,_,k_blk,a_tile), sA_coords);

                bool active = (k_blk      < size(ReduceSGLayout{}))
                            || (ReduceK{} == size(ReduceSGLayout{}));    // help compiler out

                /* Wait for maxima to be available, signal other data available */
                barrier_wait(ScopeWorkgroup, SemanticsAcquire | SemanticsWGMemory);
                barrier_arrive(ScopeWorkgroup, SemanticsRelease | SemanticsWGMemory);

                ReduceFragA rA;
                ReduceFragARow rA_sum, rA_max, rA_kmax[ReduceK{}];

                if (active) {
                    /* Read A_max back from SLM and reduce. */
                    CUTLASS_PRAGMA_UNROLL
                    for (int kr = 0; kr < ReduceK{}; kr++) {
                        copy_block_s2r(sA_max(_,k_blk,kr,a_tile), rA_kmax[kr]);
                    }

                    rA_max = rA_kmax[0];
                    for (int kr = 1; kr < ReduceK{}; kr++) {
                        CUTLASS_PRAGMA_UNROLL
                        for (int i = 0; i < rA_max.size(); i++) {
                            rA_max(i) = cute::max(rA_max(i), rA_kmax[kr](i));
                        }
                    }

                    /* Calculate scale factors for aligning per-block maxima. */
                    for (int kr = 0; kr < ReduceK{}; kr++) {
                        CUTLASS_PRAGMA_UNROLL
                        for (int i = 0; i < rA_max.size(); i++) {
                            rA_kmax[kr](i) = sycl::native::exp2(rA_kmax[kr](i) - rA_max(i));
                        }
                    }
                }

                /* Wait for A/A_sum data to be available */
                barrier_wait(ScopeWorkgroup, SemanticsAcquire | SemanticsWGMemory);

                if (active) {
                    /* Read A/A_sum back from SLM, align scaling to new maxima, and reduce. */
                    clear(rA_sum);

                    CUTLASS_PRAGMA_UNROLL
                    for (int kr = 0; kr < ReduceK{}; kr++) {
                        ReduceFragARow rA_sum_read;
                        copy_block_s2r(sA_sum(_,k_blk,kr,a_tile), rA_sum_read);

                        CUTLASS_PRAGMA_UNROLL
                        for (int i = 0; i < rA_sum_read.size(); i++) {
                            rA_sum(i) += rA_sum_read(i) * rA_kmax[kr](i);
                        }
                    }

                    clear(rA);

                    CUTLASS_PRAGMA_UNROLL
                    for (int kr = 0; kr < ReduceK{}; kr++) {
                        ReduceFragA rA_read;
                        copy_block_s2r(sA(_,_,k_blk,kr,a_tile), sA_coords(_,_,0), rA_read);

                        CUTLASS_PRAGMA_UNROLL
                        for (int i = 0; i < rA_read.size(); i++) {
                            rA(i) += rA_read(i) * broadcast<0>(rA_kmax[kr], rA, i);
                        }
                    }
                }
                return std::make_tuple(rA, rA_max, rA_sum, active);
            }
        };

        auto final_rescale_and_store_o = [&]() {
            // reduce global row-sum and row-max
            auto [rA, rA_max, rA_sum, active] = reduce_L();

            if (!active) return;

            // start idx of current head block
            int cur_head_start_idx = head_bid * Traits::B_H;
            // store max logits and lse
            constexpr int valid_tid_per_sg = Traits::B_H / get<0>(typename Traits::SubgroupLayoutQK{}.shape());
            static_assert(valid_tid_per_sg <= Traits::SUBGROUP_SIZE, "valid_tid_per_sg must be less than or equal to SUBGROUP_SIZE");
            if (v_split_idx == 0 && d_group_id == 0
                && tid_in_sg < valid_tid_per_sg
                && sg_id_in_d_group * valid_tid_per_sg < Traits::B_H) {
                int local_head_idx =
                    sg_id_in_d_group * valid_tid_per_sg + tid_in_sg;
                int head_idx = cur_head_start_idx + local_head_idx;

                if (head_idx < params.h_q) {
                    const int64_t out_idx =
                        seq_idx_64 * params.h_q + head_idx;

                    float row_max = -INFINITY;
                    // This condition is for the case when no valid tokens are selected.
                    if (rA_max(0) != params.sm_scale_div_log2
                            * cutlass::platform::numeric_limits<ElementA>::lowest()) {
                        row_max = rA_max(0) * LOG_E_2;
                    }

                    float row_lse = INFINITY;
                    // This condition is for the case when no valid tokens are selected.
                    if (rA_sum(0) > 0.f) {
                        row_lse = row_max
                            + sycl::native::log2(rA_sum(0)) * LOG_E_2;
                    }
                    if constexpr (LAZY_MAX_TAU > 0) {
                        if (row_max != -INFINITY) {
                            row_max = tA_true_max(0) * LOG_E_2;
                        }
                    }

                    max_logits[out_idx] = row_max;
                    lse[out_idx] = row_lse;
                }
            }

            if constexpr (HAS_ATTN_SINK) {
                if constexpr (ReduceK{} > 1) {
                    auto thr_vak = group<1,3>(mma_pv.get_thr_layout_vmnk()).get_flat_coord(assert_uniform(thr_id));
                    // reduce_head_offset distributes the head-block rows that reduce_L
                    // re-partitions across the K-reduction subgroups. Under Q_SPLIT>1
                    // the head-block is ALSO split at the subgroup level along M:
                    // group<1,3> merges (M,N) into thr_vak's mode 1 and N=1, so
                    // get<1>(thr_vak) is the M-group index (0..Q_SPLIT-1) and each
                    // M-group owns B_H/Q_SPLIT contiguous heads. For Q_SPLIT=1 this
                    // term is 0 (M=1 => get<1> == 0), preserving the split-K-only
                    // mapping. Omitting it made M-group 1 read the wrong attn_sink
                    // head => wrong denominator => wrong O rows (the Q_SPLIT bug).
                    int m_group_head_offset = get<1>(thr_vak) * (Traits::B_H / Traits::Q_SPLIT);
                    int reduce_head_offset = (get<2>(thr_vak) / ReduceSGV{}) * get<0>(SGTileShapeO{});

                    CUTE_UNROLL
                    for (int i = 0; i < rA.size(); ++i) {
                        auto global_exp_sum = broadcast<0>(rA_sum, rA, i);
                        ElementA final_rescale = global_exp_sum != 0 ? ElementA(1) / global_exp_sum : ElementA(0);
                        int local_head_idx = get<0>(rA.tv_layout()(0, i));
                        int head_idx = cur_head_start_idx + m_group_head_offset + reduce_head_offset + local_head_idx;
                        if (head_idx < params.h_q) {
                            auto global_max = broadcast<0>(rA_max, rA, i);
                            float attn_sink_val = params.attn_sink[head_idx];
                            ElementA sink_exp_sum = sycl::native::exp2(
                                static_cast<ElementA>(attn_sink_val * FLASH_NAMESPACE::LOG_2_E) - global_max);
                            ElementA global_exp_sum_with_sink = global_exp_sum + sink_exp_sum;
                            final_rescale = global_exp_sum_with_sink != 0 ? ElementA(1) / global_exp_sum_with_sink : ElementA(0);
                        }
                        rA(i) *= final_rescale;
                    }
                } else {
                    if (tid_in_sg < valid_tid_per_sg
                        && sg_id_in_d_group * valid_tid_per_sg < Traits::B_H) {
                        int local_head_idx =
                            sg_id_in_d_group * valid_tid_per_sg + tid_in_sg;
                        int head_idx = cur_head_start_idx + local_head_idx;
                        if (head_idx < params.h_q) {
                            float attn_sink_val = params.attn_sink[head_idx];
                            CUTE_UNROLL
                            for (int i = 0; i < rA_sum.size(); ++i) {
                                rA_sum(i) += sycl::native::exp2(
                                    static_cast<ElementA>(attn_sink_val * FLASH_NAMESPACE::LOG_2_E) - rA_max(i));
                            }
                        }
                    }

                    CUTE_UNROLL
                    for (int i = 0; i < rA_sum.size(); ++i) {
                        if (rA_sum(i) != 0) {
                            rA_sum(i) = ElementA(1) / rA_sum(i);
                        } else {
                            // to avoid divide-by-zero
                            rA_sum(i) = 0;
                        }
                    }

                    CUTE_UNROLL
                    for (int i = 0; i < rA.size(); ++i) {
                        rA(i) *= broadcast<0>(rA_sum, rA, i);
                    }

                }
            } else {
                CUTE_UNROLL
                for (int i = 0; i < rA_sum.size(); ++i) {
                    if (rA_sum(i) != 0) {
                        rA_sum(i) = ElementA(1) / rA_sum(i);
                    } else {
                        // to avoid divide-by-zero
                        rA_sum(i) = 0;
                    }
                }

                CUTE_UNROLL
                for (int i = 0; i < rA.size(); ++i) {
                    rA(i) *= broadcast<0>(rA_sum, rA, i);
                }
            }

            reorder(rA, tOrO);
            copy(tiled_copy_O, tOrO, tOgO);
        };

        const int num_topk_blocks =
            main_blocks + ceil_div(extra_scope.len, Traits::B_TOPK);
        int topk_block_begin = 0;
        int topk_block_end = num_topk_blocks;
        if constexpr (SPLIT_KV) {
            const int total_blocks =
                ceil_div(params.topk, Traits::B_TOPK)
                + ceil_div(params.extra_topk, Traits::B_TOPK);
            const int blocks_per_split =
                ceil_div(total_blocks, params.num_kv_splits);
            topk_block_begin = cute::min(
                split_idx * blocks_per_split, num_topk_blocks);
            topk_block_end = cute::min(
                (split_idx + 1) * blocks_per_split, num_topk_blocks);
        }

        // Split the QK reduction tiles evenly across D groups. Fused B_H=8/16/32
        // retain compile-time-indexed Q fragments across topk blocks. H8 stages
        // all of its group's K tiles; H16/H32 stream K through two named slots.
        // Every subgroup owns the same native M=8 Q fragment, so the validated
        // B_H=16 resident-Q schedule also applies to B_H=8.
        // This avoids repeated Q loads without introducing indexable fragment
        // arrays, which previously allocated tens of KiB of private memory.
        static constexpr int FUSED_TOTAL_D_TILES =
            D_QK / get<2>(TileShapeQK{});
        static constexpr int FUSED_BASE_D_TILES =
            FUSED_TOTAL_D_TILES / Traits::D_SPLIT_GROUPS;
        static constexpr int FUSED_EXTRA_D_TILES =
            FUSED_TOTAL_D_TILES % Traits::D_SPLIT_GROUPS;
        static_assert(!FUSED
                          || FUSED_TOTAL_D_TILES
                              >= Traits::D_SPLIT_GROUPS,
                      "every split-D group must own at least one QK tile");
        static_assert(!FUSED
                          || FUSED_BASE_D_TILES
                                  * Traits::D_SPLIT_GROUPS
                              + FUSED_EXTRA_D_TILES
                                  == FUSED_TOTAL_D_TILES,
                      "split-D groups must cover every QK tile exactly once");
        static_assert(!FUSED || D_QK != 576
                  || (Traits::D_SPLIT_GROUPS == 4
                      && FUSED_BASE_D_TILES == 4
                      && FUSED_EXTRA_D_TILES == 2)
                  || (Traits::D_SPLIT_GROUPS == 2
                      && FUSED_BASE_D_TILES == 9
                      && FUSED_EXTRA_D_TILES == 0),
                  "D_QK=576 must use balanced 5/5/4/4 or 9/9 D tiles");
        const int fused_d_start = d_group_id * FUSED_BASE_D_TILES
            + cute::min(d_group_id, FUSED_EXTRA_D_TILES);
        // F16 aligns each D group with its NoPE scale group(s): group g owns
        // NoPE tiles [g*N, (g+1)*N) and RoPE tile 16+g, which is accumulated
        // after the NoPE partial is scaled.
        constexpr int NOPE_D_TILES = Traits::D_V / Traits::QK_TILE_SIZE;
        constexpr int NOPE_TILES_PER_GROUP =
            NOPE_D_TILES / Traits::D_SPLIT_GROUPS;
        constexpr int NOPE_TILES_PER_SCALE = 128 / Traits::QK_TILE_SIZE;
        auto fused_tile = [&](int i) {
            if constexpr (F16) {
                return i < NOPE_TILES_PER_GROUP
                    ? d_group_id * NOPE_TILES_PER_GROUP + i
                    : NOPE_D_TILES + d_group_id;
            } else {
                return fused_d_start + i;
            }
        };
        auto load_resident_q = [&](int d_tile, auto& dst) {
            if constexpr (F16) {
                copy(tiled_copy_Q, tQgQ(_,_,_,d_tile), tQrQ);
                reorder(tQrQ, dst);
            } else {
                copy(tiled_copy_Q, tQgQ(_,_,_,d_tile), dst);
            }
        };

        if constexpr (FUSED && Traits::B_H >= 8
                      && Traits::D_SPLIT_GROUPS > 1) {
            static_assert(FUSED_BASE_D_TILES <= 9,
                          "resident-Q tuple must cover every group D tile");
            static_assert(!F16
                              || (Traits::D_SPLIT_GROUPS == 4
                                  && FUSED_BASE_D_TILES == 4
                                  && FUSED_EXTRA_D_TILES == 2)
                              || (Traits::D_SPLIT_GROUPS == 2
                                  && FUSED_BASE_D_TILES == 9),
                          "F16 tile mapping expects 4+RoPE or 8+RoPE tiles");
            // Issue Q once before the first gather and retain it across all
            // topk blocks. The compile-time tuple index is intentional.
            for_each(make_seq<FUSED_BASE_D_TILES>{}, [&](auto tile) {
                constexpr int i = decltype(tile)::value;
                load_resident_q(fused_tile(i), get<i>(resident_q));
            });
            if constexpr (FUSED_EXTRA_D_TILES > 0) {
                if (d_group_id < FUSED_EXTRA_D_TILES) {
                    load_resident_q(fused_tile(FUSED_BASE_D_TILES),
                                    get<FUSED_BASE_D_TILES>(resident_q));
                }
            }
        }
        constexpr bool H64_PREPARED =
            FUSED && Traits::B_H == 64 && Traits::D_SPLIT_GROUPS == 1 && !F16
            && SPARSE_MLA_PREFILL_H64_PREPARED_PAYLOADS;
        constexpr int H64_D_TILES = D_QK / Traits::QK_TILE_SIZE;
        constexpr bool H64_EARLY_V =
            H64_PREPARED && QUARTER_ROWS && !SPLIT_KV
            && SPARSE_MLA_PREFILL_H64_EARLY_V_TILE;
        auto prepared_qkv = [&]() {
            if constexpr (H64_PREPARED) {
                return std::make_tuple(
                    prepare_payloads(tiled_copy_Q, tQgQ(_,_,_,0)),
                    prepare_payloads(tiled_copy_k, tKgK(_,_,_,0,0)),
                    prepare_payloads(tiled_copy_v, tVgV(_,_,_,0,0)));
            } else {
                return std::make_tuple();
            }
        }();
        static_assert(!QUARTER_ROWS || (H64_PREPARED && H64_D_TILES == 8
                                        && Traits::QK_TILE_SIZE == 64
                                        && Traits::PV_TILE_SIZE == 64),
                      "quarter rows: eight 64-wide tiles, prepared payloads");
        // QUARTER_ROWS: QK step i = (rp, j) = (i / 2, i % 2) multiplies rows
        // r = 2rp, 2rp + 1 by quarters q = 2j, 2j + 1. Its two K windows start
        // at chunk 8q + r (d 256j + 128w + 32rp); its two Q atoms are atom j
        // of D tiles r and r + 1 (d 128rp + 64t + 32j).
        if constexpr (QUARTER_ROWS) {
            std::get<0>(prepared_qkv).template advance<1>(
                make_coord(_0{}, C<32>{}));
            std::get<1>(prepared_qkv).template advance<2>(
                make_coord(_0{}, C<96>{}));
            std::get<1>(prepared_qkv).template advance<3>(
                make_coord(_0{}, C<96>{}));
        }
        // Step to the next D tile of Q / K (coordinates (h,d) / (k,d)) and to
        // the next V tile (coordinates (v,k)); the last step returns to tile 0.
        auto h64_step_qk = [&](int tile) {
            if constexpr (QUARTER_ROWS) {
                if (tile % 2 == 0) {
                    std::get<0>(prepared_qkv) += make_coord(_0{}, C<32>{});
                    std::get<1>(prepared_qkv) += make_coord(_0{}, C<256>{});
                } else if (tile + 1 < H64_D_TILES) {
                    std::get<0>(prepared_qkv) += make_coord(_0{}, C<96>{});
                    std::get<1>(prepared_qkv) += make_coord(_0{}, C<-224>{});
                } else {
                    std::get<0>(prepared_qkv) += make_coord(_0{}, C<-416>{});
                    std::get<1>(prepared_qkv) += make_coord(_0{}, C<-352>{});
                }
            } else if constexpr (H64_PREPARED) {
                constexpr int W = Traits::QK_TILE_SIZE;
                if (tile + 1 < H64_D_TILES) {
                    std::get<0>(prepared_qkv) += make_coord(_0{}, C<W>{});
                    std::get<1>(prepared_qkv) += make_coord(_0{}, C<W>{});
                } else {
                    constexpr int BACK = -(H64_D_TILES - 1) * W;
                    std::get<0>(prepared_qkv) += make_coord(_0{}, C<BACK>{});
                    std::get<1>(prepared_qkv) += make_coord(_0{}, C<BACK>{});
                }
            }
        };
        auto h64_step_v = [&](int tile) {
            if constexpr (H64_PREPARED) {
                constexpr int W = Traits::PV_TILE_SIZE;
                if (tile + 1 < V_TILE_PER_SPLIT) {
                    std::get<2>(prepared_qkv) += make_coord(C<W>{}, _0{});
                } else {
                    constexpr int BACK = -(V_TILE_PER_SPLIT - 1) * W;
                    std::get<2>(prepared_qkv) += make_coord(C<BACK>{}, _0{});
                }
            }
        };
        // QUARTER_ROWS QK step: K steps are chunks (q, r), (q, r + 1),
        // (q + 1, r), (q + 1, r + 1); Q steps are (r, q), (r, q + 1),
        // (r + 1, q), (r + 1, q + 1).
        auto qk_mma_quarter_step = [&](auto& loaded_q, auto& loaded_k) {
            if constexpr (QUARTER_ROWS) {
                static_assert(decltype(size<2>(tSrQ.layout()))::value == 4
                                  && decltype(size<2>(tSrK.layout()))::value == 4,
                              "quarter rows: four 16-wide DPAS steps per tile");
                reorder(loaded_q, tSrQ);
                reorder(loaded_k, tSrK);
                constexpr int Q_STEP[4] = {0, 2, 1, 3};
                CUTE_UNROLL
                for (int k = 0; k < 4; ++k) {
                    cute::gemm(mma_qk, tSrS, tSrQ(_,_,Q_STEP[k]),
                               tSrK(_,_,k), tSrS);
                }
            }
        };
        // QUARTER_ROWS PV: V tile i holds quarter i / 2 of rows 4 (i % 2) + n
        // (n = 0..3), which is chunk i / 2 of O tile 4 (i % 2) + n.
        auto pv_mma_quarter_tile = [&](auto& loaded_v, int i) {
            if constexpr (QUARTER_ROWS) {
                static_assert(decltype(size<1>(tArP.layout()))::value == 1
                                  && decltype(size<2>(tArP.layout()))::value == 2
                                  && decltype(size<1>(tArV.layout()))::value == 4
                                  && decltype(size<2>(tArV.layout()))::value == 2,
                              "quarter rows: one M atom, four 16-wide V chunks");
                reorder(loaded_v, tArV);
                CUTE_UNROLL
                for (int k = 0; k < 2; ++k) {
                    CUTE_UNROLL
                    for (int n = 0; n < 4; ++n) {
                        cute::gemm(mma_pv,
                                   tArA(_, 0, i / 2, 4 * (i % 2) + n),
                                   tArP(_, 0, k), tArV(_, n, k),
                                   tArA(_, 0, i / 2, 4 * (i % 2) + n));
                    }
                }
            }
        };

        constexpr int PARTIAL_GROUP_STRIDE =
            Traits::SG_PER_D_GROUP * SplitDFragSSize;
        const int partial_subgroup_offset =
            sg_id_in_d_group * SplitDFragSSize;

        // F16 P = P * s * (PV_F16_RANGE / ref_g); ref_g is fixed from the
        // first valid block and only raised (rarely) to keep P in fp16 range.
        constexpr int PV_SCALE_GROUPS = Traits::D_V_PER_GROUP / 128;
        constexpr int PV_TILES_PER_SCALE = V_TILE_PER_SPLIT / PV_SCALE_GROUPS;
        float pv_ref[2] = {0.f, 0.f};
        float pv_inv_ref[2] = {0.f, 0.f};
        auto convert_p = [&](const ColFrag& col_s, auto g_c) {
            constexpr int g = decltype(g_c)::value;
            if constexpr (F16) {
                float lane_max = 0.f;
                CUTE_UNROLL
                for (int i = 0; i < col_s.size(); ++i) {
                    lane_max = sycl::fmax(lane_max, col_s(i));
                }
                if (pv_ref[g] == 0.f
                    || subgroup_any_less(PV_F16_LIMIT,
                                         lane_max * pv_inv_ref[g])) {
                    const float bmax = sycl::reduce_over_group(
                        get_sub_group(), lane_max, sycl::maximum<float>());
                    if (bmax > pv_ref[g]) {
                        if (pv_ref[g] > 0.f) {
                            const float ratio = pv_ref[g] / bmax;
                            CUTE_UNROLL
                            for (int t = 0; t < PV_TILES_PER_SCALE; ++t) {
                                CUTE_UNROLL
                                for (int j = 0;
                                     j < tArA.size() / V_TILE_PER_SPLIT;
                                     ++j) {
                                    tArA(_,_,_,g * PV_TILES_PER_SCALE + t)(j)
                                        *= ratio;
                                }
                            }
                        }
                        pv_ref[g] = bmax;
                        pv_inv_ref[g] = PV_F16_RANGE / bmax;
                    }
                }
                auto tSrP = tSrS;
                CUTE_UNROLL
                for (int i = 0; i < tSrS.size(); ++i) {
                    tSrP(i) = tSrS(i)
                        * (broadcast<1>(col_s, tSrS, i) * pv_inv_ref[g]);
                }
                reorder(tSrP, tArP);
            } else {
                reorder(tSrS, tArP);
            }
        };

        // mainloop
        if constexpr (IDX_PF) {
            if (topk_block_begin < topk_block_end) {
                load_block_tokens(topk_block_begin, cur_tok);
                if constexpr (F16) {
                    col_scales_from_tokens();
                }
                v41_issue_kv_loads(topk_block_begin, cur_tok);
            }
        }
        constexpr bool GATHER_AFTER_QK =
            KV_PF && Traits::B_H == 64
            && SPARSE_MLA_PREFILL_H64_GATHER_AFTER_QK;
        CUTE_NO_UNROLL
           for (int topk_idx = topk_block_begin;
               topk_idx < topk_block_end; ++topk_idx) {
              const int local_topk_idx = topk_idx - topk_block_begin;
            [[maybe_unused]] const bool has_next =
                topk_idx + 1 < topk_block_end;
            if constexpr (IDX_PF) {
                if (has_next) {
                    load_block_tokens(topk_idx + 1, nxt_tok);
                }
            } else if constexpr (F16) {
                load_col_scales(topk_idx);
            }
            const bool is_extra = KV_V41 && topk_idx >= main_blocks;
            const int scope_block_idx =
                is_extra ? topk_idx - main_blocks : topk_idx;
            if constexpr (KV_PF) {
                // nxt_tok's load overlaps the dequant + store of this block;
                // the next block's gather then overlaps this block's QK/PV
                // (GATHER_AFTER_QK: its softmax and PV).
                v41_store_staged_kv(topk_idx);
                if constexpr (!GATHER_AFTER_QK) {
                    if (has_next) {
                        v41_issue_kv_loads(topk_idx + 1, nxt_tok);
                    }
                }
            } else {
                stage_fused_topk_block(scope_block_idx, is_extra);
            }
            if constexpr (SCALES_IN_SLM) {
                read_slm_scales();
            }
            clear(tSrS);
            if constexpr (F16 && Traits::D_SPLIT_GROUPS == 2) {
                clear(tSrS_hi);
            }
            if constexpr (FUSED && Traits::D_SPLIT_GROUPS > 1) {
                if constexpr (Traits::B_H == 8) {
                    // H8 has exactly one native M8 subgroup per D group. Keep
                    // all four base K fragments (plus the optional D576 tail)
                    // statically named and issue their loads before consuming
                    // the first one. This uses the large-GRF headroom to expose
                    // more K-load MLP than the two-slot schedule. A tuple with
                    // compile-time get<I> is required: an indexable fragment
                    // array is lowered to private memory by IGC.
                    using KFragment = decltype(tKrK);
                    auto h8_k_loads = cute::make_tuple(
                        KFragment{}, KFragment{}, KFragment{},
                        KFragment{}, KFragment{});
                    static_assert(
                        FUSED_BASE_D_TILES
                            + (FUSED_EXTRA_D_TILES > 0 ? 1 : 0) <= 5,
                        "H8 K tuple must cover every assigned D tile");
                    for_each(make_seq<FUSED_BASE_D_TILES>{}, [&](auto tile) {
                        constexpr int i = decltype(tile)::value;
                        copy(tiled_copy_k,
                             tKgK(_,_,_,_0{},fused_tile(i)),
                             get<i>(h8_k_loads));
                    });
                    if constexpr (FUSED_EXTRA_D_TILES > 0) {
                        if (d_group_id < FUSED_EXTRA_D_TILES) {
                            copy(tiled_copy_k,
                                 tKgK(_,_,_,_0{},
                                      fused_tile(FUSED_BASE_D_TILES)),
                                 get<FUSED_BASE_D_TILES>(h8_k_loads));
                        }
                    }
                    for_each(make_seq<FUSED_BASE_D_TILES>{}, [&](auto tile) {
                        constexpr int i = decltype(tile)::value;
                        qk_mma_loaded_tile(get<i>(resident_q),
                                           get<i>(h8_k_loads));
                    });
                    if constexpr (F16) {
                        scale_rS_cols(tSrS, col_s0);
                    }
                    if constexpr (FUSED_EXTRA_D_TILES > 0) {
                        if (d_group_id < FUSED_EXTRA_D_TILES) {
                            constexpr int i = FUSED_BASE_D_TILES;
                            qk_mma_loaded_tile(get<i>(resident_q),
                                               get<i>(h8_k_loads));
                        }
                    }
                } else if constexpr (Traits::B_H >= 16) {
                    // B_H=16/32 retain Q across the full topk loop. Issue two
                    // independent K loads before consuming the first so the
                    // second can progress while reorder + DPAS process the
                    // first pair.
                    constexpr int PAIRED_D_TILES =
                        (FUSED_BASE_D_TILES / 2) * 2;
                    for_each(make_seq<PAIRED_D_TILES / 2>{}, [&](auto pair) {
                        constexpr int i = 2 * decltype(pair)::value;
                        const int d_tile_0 = fused_tile(i);
                        const int d_tile_1 = fused_tile(i + 1);
                        copy(tiled_copy_k,
                             tKgK(_,_,_,_0{},d_tile_0), tKrK);
                        copy(tiled_copy_k,
                             tKgK(_,_,_,_0{},d_tile_1), tKrK_next);
                        if constexpr (F16 && Traits::D_SPLIT_GROUPS == 2
                                      && i >= NOPE_TILES_PER_SCALE) {
                            qk_mma_into(get<i>(resident_q), tKrK, tSrS_hi);
                            qk_mma_into(get<i + 1>(resident_q), tKrK_next,
                                        tSrS_hi);
                        } else {
                            qk_mma_loaded_tile(get<i>(resident_q), tKrK);
                            qk_mma_loaded_tile(get<i + 1>(resident_q),
                                               tKrK_next);
                        }
                    });
                    if constexpr (F16) {
                        if constexpr (Traits::D_SPLIT_GROUPS == 2) {
                            CUTE_UNROLL
                            for (int i = 0; i < tSrS.size(); ++i) {
                                tSrS(i) = sycl::fma(
                                    tSrS(i), broadcast<1>(col_s0, tSrS, i),
                                    tSrS_hi(i)
                                        * broadcast<1>(col_s1, tSrS, i));
                            }
                        } else {
                            scale_rS_cols(tSrS, col_s0);
                        }
                    }
                    if constexpr (FUSED_BASE_D_TILES % 2 != 0) {
                        constexpr int i = FUSED_BASE_D_TILES - 1;
                        copy(tiled_copy_k,
                             tKgK(_,_,_,_0{},fused_tile(i)), tKrK);
                        qk_mma_loaded_tile(get<i>(resident_q), tKrK);
                    }
                    if constexpr (FUSED_EXTRA_D_TILES > 0) {
                        if (d_group_id < FUSED_EXTRA_D_TILES) {
                            constexpr int i = FUSED_BASE_D_TILES;
                            copy(tiled_copy_k,
                                 tKgK(_,_,_,_0{},fused_tile(i)), tKrK);
                            qk_mma_loaded_tile(get<i>(resident_q), tKrK);
                        }
                    }
                } else {
                    CUTE_UNROLL
                    for (int i = 0; i < FUSED_BASE_D_TILES; ++i) {
                        const int d_tile = fused_d_start + i;
                        qk_gemm_one_tile(topk_idx, d_tile);
                    }
                    if constexpr (FUSED_EXTRA_D_TILES > 0) {
                        if (d_group_id < FUSED_EXTRA_D_TILES) {
                            const int d_tile =
                                fused_d_start + FUSED_BASE_D_TILES;
                            qk_gemm_one_tile(topk_idx, d_tile);
                        }
                    }
                }

                // Every D group produced a partial QK score for the same head
                // rows and topk columns. Exchange corresponding subgroup
                // fragments through SLM and sum them before softmax.
                float* partial_s = reinterpret_cast<float*>(
                    &shared_storage.partial_s[0]);
                float* my_partial = partial_s
                    + static_cast<int>(d_group_id * PARTIAL_GROUP_STRIDE)
                    + partial_subgroup_offset;
                copy_block_r2s_unordered<4>(tSrS, my_partial);
                sycl::group_barrier(get_nd_item<3>().get_group());

                if constexpr ((Traits::B_H == 8 || Traits::B_H == 16)
                              && Traits::D_SPLIT_GROUPS == 4) {
                    // H8 and H16 both assign eight score rows to each subgroup
                    // within a D group. Issue all three partner SLM reads
                    // before consuming the first, so later reads can progress
                    // while the first add chain runs. Keep named fragments to
                    // avoid private-memory lowering. The selected IDs preserve
                    // the original ascending group order, retaining the same
                    // FP32 accumulation order.
                    const int partner_group_0 = d_group_id == 0 ? 1 : 0;
                    const int partner_group_1 = d_group_id <= 1 ? 2 : 1;
                    const int partner_group_2 = d_group_id <= 2 ? 3 : 2;
                    SplitDFragS partner_0, partner_1, partner_2;
                    copy_block_s2r_unordered<4>(
                        partial_s
                            + static_cast<int>(partner_group_0 * PARTIAL_GROUP_STRIDE)
                            + partial_subgroup_offset,
                        partner_0);
                    copy_block_s2r_unordered<4>(
                        partial_s
                            + static_cast<int>(partner_group_1 * PARTIAL_GROUP_STRIDE)
                            + partial_subgroup_offset,
                        partner_1);
                    copy_block_s2r_unordered<4>(
                        partial_s
                            + static_cast<int>(partner_group_2 * PARTIAL_GROUP_STRIDE)
                            + partial_subgroup_offset,
                        partner_2);
                    CUTE_UNROLL
                    for (int i = 0; i < tSrS.size(); ++i) {
                        tSrS(i) += partner_0(i);
                    }
                    CUTE_UNROLL
                    for (int i = 0; i < tSrS.size(); ++i) {
                        tSrS(i) += partner_1(i);
                    }
                    CUTE_UNROLL
                    for (int i = 0; i < tSrS.size(); ++i) {
                        tSrS(i) += partner_2(i);
                    }
                } else {
                    CUTE_UNROLL
                    for (int group = 0;
                         group < Traits::D_SPLIT_GROUPS; ++group) {
                        if (group == d_group_id) continue;
                        SplitDFragS partner;
                        const float* partner_partial = partial_s
                            + static_cast<int>(group * PARTIAL_GROUP_STRIDE)
                            + partial_subgroup_offset;
                        copy_block_s2r_unordered<4>(partner_partial, partner);
                        CUTE_UNROLL
                        for (int i = 0; i < tSrS.size(); ++i) {
                            tSrS(i) += partner(i);
                        }
                    }
                }
            } else {
                if constexpr (H64_PREPARED) {
                    CUTE_UNROLL
                    for (int i = 0; i < H64_D_TILES; ++i) {
                        copy(tiled_copy_Q, std::get<0>(prepared_qkv), tQrQ);
                        copy(tiled_copy_k, std::get<1>(prepared_qkv), tKrK);
                        h64_step_qk(i);
                        if constexpr (QUARTER_ROWS) {
                            qk_mma_quarter_step(tQrQ, tKrK);
                        } else {
                            qk_mma_loaded_tile(tQrQ, tKrK);
                        }
                    }
                } else {
                    CUTE_UNROLL
                    for (int i = 0;
                         i < (D_QK / get<2>(TileShapeQK{})); ++i) {
                        qk_gemm_one_tile(topk_idx, i);
                    }
                }
            }

            if constexpr (FUSED && Traits::D_SPLIT_GROUPS > 1
                          && Traits::B_H == 8) {
                // Issue the first real V load before softmax. The loaded
                // fragment remains in tVrV while max/exp/sum execute, hiding
                // part of its load latency without adding another V fragment
                // or re-reading the scratch through a cache-only prefetch.
                copy(tiled_copy_v, tVgV(_,_,_,_0{},_0{}), tVrV);
            }
            if constexpr (GATHER_AFTER_QK) {
                if (has_next) {
                    v41_issue_kv_loads(topk_idx + 1, nxt_tok);
                }
            }
            if constexpr (H64_EARLY_V) {
                // As for B_H == 8 above: the softmax hides this load.
                copy(tiled_copy_v, std::get<2>(prepared_qkv), tVrV);
                h64_step_v(0);
            }

            FragARow rescale;
            uint32_t needs_rescale = 0;
            mask_rS(scope_block_idx, is_extra);
            auto result = online_softmax_and_rescale_o(local_topk_idx);
            rescale = std::get<0>(result);
            needs_rescale = std::get<1>(result);

            if constexpr (FUSED && Traits::D_SPLIT_GROUPS > 1) {
                // Convert P once, then keep one V fragment live at a time so no
                // fragment array is materialized in private memory.
                convert_p(col_s0, _0{});

                if constexpr (Traits::B_H == 32) {
                    // With two D groups B_H=32 owns eight PV chains per group.
                    // Follow the reference SplitD schedule and interleave each
                    // chain's V load/reorder, rescale, and DPAS instead of
                    // serializing all eight rescale chains before the first
                    // V load.
                    CUTE_UNROLL
                    for (int i = 0; i < V_TILE_PER_SPLIT; ++i) {
                        if constexpr (F16 && PV_SCALE_GROUPS == 2) {
                            if (i == PV_TILES_PER_SCALE) {
                                convert_p(col_s1, _1{});
                            }
                        }
                        copy(tiled_copy_v,
                             tVgV(_,_,_,i,_0{}), tVrV);
                        reorder(tVrV, tArV);
                        if (local_topk_idx > 0 && needs_rescale) {
                            CUTE_UNROLL
                            for (int j = 0;
                                 j < tArA.size() / V_TILE_PER_SPLIT; ++j) {
                                tArA(_,_,_,i)(j) *=
                                    broadcast<0>(rescale, tArA, j);
                            }
                        }
                        cute::gemm(
                            mma_pv, tArP, tArV, tArA(_,_,_,i));
                    }
                } else {
                    // The four-chain B_H<=16 schedule is already at parity
                    // with the reference kernel; preserve it unchanged.
                    if (local_topk_idx > 0 && needs_rescale) {
                        CUTE_UNROLL
                        for (int i = 0; i < tArA.size(); i++) {
                            tArA(i) *= broadcast<0>(rescale, tArA, i);
                        }
                    }
                    if constexpr (Traits::B_H == 8) {
                        // Tile zero was loaded before softmax; consume it now,
                        // then retain the proven one-fragment streaming order
                        // for the remaining V tiles.
                        pv_mma_loaded_tile(tVrV, 0);
                        CUTE_UNROLL
                        for (int i = 1; i < V_TILE_PER_SPLIT; ++i) {
                            pv_gemm_one_tile(topk_idx, i);
                        }
                    } else {
                        CUTE_UNROLL
                        for (int i = 0; i < V_TILE_PER_SPLIT; ++i) {
                            pv_gemm_one_tile(topk_idx, i);
                        }
                    }
                }
            } else {
                // Original non-fused ordering.
                reorder(tSrS, tArP);
                if (local_topk_idx > 0 && needs_rescale) {
                    CUTE_UNROLL
                    for (int i = 0; i < tArA.size(); i++) {
                        tArA(i) *= broadcast<0>(rescale, tArA, i);
                    }
                }
                CUTE_UNROLL
                for (int i = 0; i < V_TILE_PER_SPLIT; ++i) {
                    if constexpr (H64_PREPARED) {
                        if (!H64_EARLY_V || i > 0) {
                            copy(tiled_copy_v, std::get<2>(prepared_qkv),
                                 tVrV);
                            h64_step_v(i);
                        }
                        if constexpr (QUARTER_ROWS) {
                            pv_mma_quarter_tile(tVrV, i);
                        } else {
                            pv_mma_loaded_tile(tVrV, i);
                        }
                    } else {
                        pv_gemm_one_tile(topk_idx, i);
                    }
                }
            }
            if constexpr (IDX_PF) {
                if (has_next) {
                    CUTE_UNROLL
                    for (int i = 0; i < COL_TOK; ++i) {
                        cur_tok[i] = nxt_tok[i];
                    }
                    if constexpr (F16) {
                        col_scales_from_tokens();
                    }
                }
            }
        }

        // epilogue
        if constexpr (F16) {
            CUTE_UNROLL
            for (int g = 0; g < PV_SCALE_GROUPS; ++g) {
                const float s = pv_ref[g] / PV_F16_RANGE;
                CUTE_UNROLL
                for (int t = 0; t < PV_TILES_PER_SCALE; ++t) {
                    CUTE_UNROLL
                    for (int j = 0; j < tArA.size() / V_TILE_PER_SPLIT; ++j) {
                        tArA(_,_,_,g * PV_TILES_PER_SCALE + t)(j) *= s;
                    }
                }
            }
        }
        final_rescale_and_store_o();
    }
};

// --- Wide subgroup-cooperative global copy via inline vISA LSC messages -------
// The sparse-prefill gather is memory-latency-bound (profiled XVE_STALL_SBID
// ~78% at ~half the dense kernel's achieved BW). Moving only one uint64 per lane
// per message leaves too few requests in flight. These helpers issue a single
// wide LSC message (d32xN, SIMD16), so one message transfers SUBGROUP_SIZE*N*4
// contiguous bytes, greatly raising memory-level parallelism. Operand/constraint
// style mirrors the known-good asm in cute/arch/copy_xe.hpp. Cache controls:
// loads .ca.ca (KV rows are reused across many topk indices), stores .uc.wb
// (gathered_k is written once and consumed by the dense kernel from L3, so skip
// L1 and write back to L3).
template <int VEC32>
CUTLASS_DEVICE cute::intel::vector_t<uint32_t, VEC32>
sparse_gather_wide_load(uintptr_t addr) {
    cute::intel::vector_t<uint32_t, VEC32> dv{};
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    asm volatile(
        "{\n"
        "lsc_load.ugm.ca.ca (M1, 16) %0:d32x%2 flat[%1]:a64 \n"
        "}\n"
        : "=rw"(dv)
        : "rw"(addr), "P"(VEC32));
#endif
    return dv;
}

template <int VEC32>
CUTLASS_DEVICE void
sparse_gather_wide_store(uintptr_t addr, const cute::intel::vector_t<uint32_t, VEC32>& dv) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    asm volatile(
        "{\n"
        "lsc_store.ugm.uc.wb (M1, 16) flat[%1]:a64 %0:d32x%2 \n"
        "}\n"
        :: "rw"(dv), "rw"(addr), "P"(VEC32));
#endif
}

template<int D_QK, bool HAVE_TOPK_LENGTH, int WIDE_ROWS_ = 4>
class SparsePrefillGatherKernel {
public:
    using ElementKV = cutlass::bfloat16_t;
    using Params = SparseAttnFwdParams;

    static constexpr int NUM_THREADS = 128;
    static constexpr int SUBGROUP_SIZE = intel::sg_size;
    static constexpr int NUM_SUBGROUPS = NUM_THREADS / SUBGROUP_SIZE;
    static constexpr int B_TOPK = 64;
    static constexpr int ELEMENTS_PER_LANE = 4;
    using PackedElementKV = uint64_t;
    static_assert(NUM_THREADS % SUBGROUP_SIZE == 0, "NUM_THREADS must be divisible by SUBGROUP_SIZE");
    static_assert(sizeof(PackedElementKV) == sizeof(ElementKV) * ELEMENTS_PER_LANE,
                  "PackedElementKV must cover exactly one lane chunk");
    static_assert(D_QK % (SUBGROUP_SIZE * ELEMENTS_PER_LANE) == 0,
                  "D_QK must be divisible by one subgroup span");

    // Wide inline-vISA fast-path config (raises MLP; see sparse_gather_wide_*).
    // One row is D_QK bf16 = D_QK/2 uint32. Each lane moves WIDE_VEC32 uint32 per
    // message; WIDE_MSGS messages cover the row. Enabled only when the row tiles
    // cleanly onto SIMD16 lanes at this vector width (true for D_QK=512); other
    // widths (e.g. 576) fall back to the packed uint64 loop.
    static constexpr int WIDE_VEC32 = 8;
    static constexpr int ROW_U32 = D_QK / 2;
    static constexpr int PER_LANE_U32 = ROW_U32 / SUBGROUP_SIZE;
    static constexpr bool WIDE_OK = (SUBGROUP_SIZE == 16)
        && (ROW_U32 % SUBGROUP_SIZE == 0)
        && (PER_LANE_U32 % WIDE_VEC32 == 0);
    static constexpr int WIDE_MSGS = WIDE_OK ? (PER_LANE_U32 / WIDE_VEC32) : 1;
    static constexpr int WIDE_MSG_BYTES = SUBGROUP_SIZE * WIDE_VEC32 * 4; // per message
    static constexpr int WIDE_LANE_BYTES = WIDE_VEC32 * 4;               // per lane per message
    // Batch this many topk rows in flight per subgroup: issue all their loads
    // before any store, so ~WIDE_ROWS*WIDE_MSGS scattered KV reads are
    // outstanding at once. The gather is memory-latency-bound on the scattered
    // read (profiled XVE_STALL_SBID ~72% even L3-resident); batching hides that
    // read latency behind other loads.
    // WIDE_ROWS=4 keeps eight loads in flight per subgroup without spilling at
    // grf128 on the standalone gather path.
    static constexpr int WIDE_ROWS = WIDE_ROWS_;
    static_assert(WIDE_ROWS > 0 && WIDE_ROWS <= B_TOPK / NUM_SUBGROUPS,
                  "WIDE_ROWS must fit the rows owned by one subgroup");

    CUTLASS_DEVICE
    void operator()(const Params& params, char* smem_buf) const {
        const int seq_idx = int(BlockIdxX());
        const int topk_block_idx = int(BlockIdxY());
        run_work_item(params, seq_idx, topk_block_idx,
                      /*slot_idx=*/seq_idx);
    }

    // Execute one logical gather-grid work item. This is shared verbatim by the
    // standalone gather launch and the direct single-launch fused wrapper.
    CUTLASS_DEVICE
    void run_work_item(const Params& params, int seq_idx,
                       int topk_block_idx, int slot_idx) const {
        const int thr_id = int(ThreadIdxX());
        const int sg_id = thr_id / SUBGROUP_SIZE;
        const int lane_id = thr_id % SUBGROUP_SIZE;
        const int topk_base = topk_block_idx * B_TOPK;
        const int length_idx = params.length_rows > 1
            ? seq_idx / params.length_rows : seq_idx;
        const int real_topk_length = HAVE_TOPK_LENGTH
            ? params.topk_length[length_idx] : params.topk;
        const int64_t seq_idx_64 = seq_idx;
        const int64_t slot_idx_64 = slot_idx;

        const int* indices = params.indices
            + seq_idx_64 * params.stride_indices_s_q;
        ElementKV* gathered_k = params.gathered_k
            + slot_idx_64 * params.stride_gathered_k_s_q;
        int* gathered_valid_mask = params.gathered_valid_mask
            + slot_idx_64 * params.stride_gathered_mask_s_q;
        const bool can_pack = params.stride_kv_s_kv % ELEMENTS_PER_LANE == 0
            && params.stride_gathered_k_topk % ELEMENTS_PER_LANE == 0
            && (reinterpret_cast<uintptr_t>(params.kv) & (sizeof(PackedElementKV) - 1)) == 0
            && (reinterpret_cast<uintptr_t>(gathered_k) & (sizeof(PackedElementKV) - 1)) == 0;

        if constexpr (WIDE_OK) {
          if (can_pack) {
            // Batched wide fast path: each subgroup processes WIDE_ROWS topk rows
            // at a time, issuing all their scattered KV loads before any store so
            // several reads are in flight to hide scatter-read latency (the
            // profiled ~98% SBID stall). valid_token is subgroup-uniform per row.
            for (int base = sg_id; base < B_TOPK; base += NUM_SUBGROUPS * WIDE_ROWS) {
                int gathered_row_offset[WIDE_ROWS];
                uintptr_t kv_row_addr[WIDE_ROWS];
                bool active[WIDE_ROWS];
                bool valid_row[WIDE_ROWS];

                CUTE_UNROLL
                for (int r = 0; r < WIDE_ROWS; ++r) {
                    const int local_topk_idx = base + r * NUM_SUBGROUPS;
                    const int topk_idx = topk_base + local_topk_idx;
                    const bool act = (local_topk_idx < B_TOPK) && (topk_idx < params.topk);
                    active[r] = act;
                    const bool in_range = act && (topk_idx < real_topk_length);
                    const int token_idx = in_range ? indices[topk_idx] : -1;
                    const bool vt = token_idx >= 0 && token_idx < params.s_kv;
                    valid_row[r] = vt;
                    gathered_row_offset[r] = topk_idx * params.stride_gathered_k_topk;
                    kv_row_addr[r] = reinterpret_cast<uintptr_t>(
                        params.kv + (vt ? static_cast<int64_t>(token_idx) * params.stride_kv_s_kv : 0));
                }

                cute::intel::vector_t<uint32_t, WIDE_VEC32> buf[WIDE_ROWS][WIDE_MSGS];

                // Phase 1: issue all loads (WIDE_ROWS * WIDE_MSGS in flight).
                CUTE_UNROLL
                for (int r = 0; r < WIDE_ROWS; ++r) {
                    CUTE_UNROLL
                    for (int m = 0; m < WIDE_MSGS; ++m) {
                        const int lane_byte = m * WIDE_MSG_BYTES + lane_id * WIDE_LANE_BYTES;
                        if (active[r] && valid_row[r]) {
                            buf[r][m] = sparse_gather_wide_load<WIDE_VEC32>(kv_row_addr[r] + lane_byte);
                        } else {
                            CUTE_UNROLL
                            for (int i = 0; i < WIDE_VEC32; ++i) buf[r][m][i] = 0u;
                        }
                    }
                }

                // Phase 2: drain all stores.
                CUTE_UNROLL
                for (int r = 0; r < WIDE_ROWS; ++r) {
                    if (!active[r]) continue;
                    const uintptr_t g_row_addr =
                        reinterpret_cast<uintptr_t>(gathered_k + gathered_row_offset[r]);
                    CUTE_UNROLL
                    for (int m = 0; m < WIDE_MSGS; ++m) {
                        const int lane_byte = m * WIDE_MSG_BYTES + lane_id * WIDE_LANE_BYTES;
                        sparse_gather_wide_store<WIDE_VEC32>(g_row_addr + lane_byte, buf[r][m]);
                    }
                }
            }

            // Validity mask (shared with the fallback path below via the second loop).
            for (int local_topk_idx = thr_id; local_topk_idx < B_TOPK; local_topk_idx += NUM_THREADS) {
                const int topk_idx = topk_base + local_topk_idx;
                if (topk_idx < params.topk) {
                    const bool in_range = topk_idx < real_topk_length;
                    const int token_idx = in_range ? indices[topk_idx] : -1;
                    gathered_valid_mask[topk_idx] = (int)(token_idx >= 0 && token_idx < params.s_kv);
                }
            }
            return;
          }
        }

        for (int local_topk_idx = sg_id; local_topk_idx < B_TOPK; local_topk_idx += NUM_SUBGROUPS) {
            const int topk_idx = topk_base + local_topk_idx;
            if (topk_idx >= params.topk) {
                continue;
            }

            const bool in_range = topk_idx < real_topk_length;
            const int token_idx = in_range ? indices[topk_idx] : -1;
            const bool valid_token = token_idx >= 0 && token_idx < params.s_kv;

            const int gathered_row_offset = topk_idx * params.stride_gathered_k_topk;
            const int64_t kv_row_offset =
                valid_token ? static_cast<int64_t>(token_idx) * params.stride_kv_s_kv : 0;

            // Wide inline-vISA fast path: one d32x8 message per WIDE_MSGS moves
            // the whole row, instead of D_QK/(SG*4) narrow d64 messages. Taken
            // only when the row tiles cleanly (WIDE_OK) and pointers/strides are
            // packable; otherwise fall through to the existing loop. valid_token
            // is uniform across the subgroup's lanes for this row, so the branch
            // does not diverge the wide messages.
            bool used_wide = false;
            if constexpr (WIDE_OK) {
                if (can_pack) {
                    const uintptr_t kv_row_addr =
                        reinterpret_cast<uintptr_t>(params.kv + kv_row_offset);
                    const uintptr_t g_row_addr =
                        reinterpret_cast<uintptr_t>(gathered_k + gathered_row_offset);
                    CUTE_UNROLL
                    for (int m = 0; m < WIDE_MSGS; ++m) {
                        const int lane_byte = m * WIDE_MSG_BYTES + lane_id * WIDE_LANE_BYTES;
                        cute::intel::vector_t<uint32_t, WIDE_VEC32> v;
                        if (valid_token) {
                            v = sparse_gather_wide_load<WIDE_VEC32>(kv_row_addr + lane_byte);
                        } else {
                            CUTE_UNROLL
                            for (int i = 0; i < WIDE_VEC32; ++i) v[i] = 0u;
                        }
                        sparse_gather_wide_store<WIDE_VEC32>(g_row_addr + lane_byte, v);
                    }
                    used_wide = true;
                }
            }

            if (!used_wide) {
                for (int d_base = lane_id * ELEMENTS_PER_LANE; d_base < D_QK; d_base += SUBGROUP_SIZE * ELEMENTS_PER_LANE) {
                    const int gathered_offset = gathered_row_offset + d_base;
                    if (can_pack) {
                        const PackedElementKV value = valid_token
                            ? *reinterpret_cast<const PackedElementKV*>(params.kv + kv_row_offset + d_base)
                            : PackedElementKV(0);
                        *reinterpret_cast<PackedElementKV*>(gathered_k + gathered_offset) = value;
                    } else {
                        CUTE_UNROLL
                        for (int vec_offset = 0; vec_offset < ELEMENTS_PER_LANE; ++vec_offset) {
                            const int d_idx = d_base + vec_offset;
                            const int scalar_gathered_offset = gathered_row_offset + d_idx;
                            const ElementKV value = valid_token ? params.kv[kv_row_offset + d_idx] : ElementKV(0);
                            gathered_k[scalar_gathered_offset] = value;
                        }
                    }
                }
            }
        }

        for (int local_topk_idx = thr_id; local_topk_idx < B_TOPK; local_topk_idx += NUM_THREADS) {
            const int topk_idx = topk_base + local_topk_idx;
            if (topk_idx < params.topk) {
                const bool in_range = topk_idx < real_topk_length;
                const int token_idx = in_range ? indices[topk_idx] : -1;
                gathered_valid_mask[topk_idx] = (int)(token_idx >= 0 && token_idx < params.s_kv);
            }
        }
    }
};

// Direct fused sparse-prefill kernel. Launch the complete token/head-block grid
// and let hardware schedule it in waves (about 32 workgroups on the target).
// Every workgroup owns one [B_TOPK,D_QK] global scratch tile. All subgroups gather
// it once; D groups consume disjoint QK reduction ranges, exchange partial
// scores through SLM, and compute disjoint PV/output slices. The next
// topk tile overwrites the same cache-resident slot, avoiding full-token
// materialization without a host chunk loop or persistent scheduler.
template<int D_QK, bool HAVE_TOPK_LENGTH, bool HAS_ATTN_SINK, typename Traits,
         PrefillKV KV = PrefillKV::BF16>
class SparsePrefillDirectFusedKernel {
public:
    using Params = SparseAttnFwdParams;
    using DenseKernel = DensePrefillFwdKernel<
        D_QK, HAVE_TOPK_LENGTH, HAS_ATTN_SINK, Traits, /*FUSED=*/true,
        /*SPLIT_KV=*/false, KV>;

    static constexpr int NUM_THREADS = Traits::NUM_THREADS;
    static constexpr int SharedStorageSize = DenseKernel::SharedStorageSize;

    CUTLASS_DEVICE
    void operator()(const Params& params, char* smem_buf) const {
        const int num_head_blocks = ceil_div(params.h_q, Traits::B_H);
        const int head_bid = int(BlockIdxX());
        const int seq_idx = int(BlockIdxY());
        const int v_split_idx = int(BlockIdxZ());
        const int slot_idx =
            (seq_idx * num_head_blocks + head_bid) * Traits::V_SPLIT
            + v_split_idx;

        DenseKernel dense_kernel;
        dense_kernel.run_work_item(
            params, smem_buf, seq_idx, head_bid, v_split_idx, slot_idx);
    }
};

// Small-query SplitKV variant. grid.z partitions the global top-k block range;
// each workgroup runs the exact fused Split-D body on one contiguous range and
// writes a normalized partial O plus pre-sink LSE/max. A lightweight reducer
// merges those partial states and applies the attention sink exactly once.
template<int D_QK, bool HAVE_TOPK_LENGTH, typename Traits,
         PrefillKV KV = PrefillKV::BF16>
class SparsePrefillSplitKVFusedKernel {
public:
    using Params = SparsePrefillSplitKVParams;
    using DenseKernel = DensePrefillFwdKernel<
        D_QK, HAVE_TOPK_LENGTH, /*HAS_ATTN_SINK=*/false, Traits,
        /*FUSED=*/true, /*SPLIT_KV=*/true, KV>;

    static constexpr int NUM_THREADS = Traits::NUM_THREADS;
    static constexpr int SharedStorageSize = DenseKernel::SharedStorageSize;

    CUTLASS_DEVICE
    void operator()(const Params& params, char* smem_buf) const {
        const int head_bid = int(BlockIdxX());
        const int seq_idx = int(BlockIdxY());
        const int split_idx = int(BlockIdxZ());
        const int num_head_blocks = ceil_div(params.h_q, Traits::B_H);
        const int slot_idx =
            (seq_idx * num_head_blocks + head_bid) * params.num_kv_splits
            + split_idx;

        DenseKernel{}.run_work_item(
            params, smem_buf, seq_idx, head_bid,
            /*v_split_idx=*/0, slot_idx, split_idx);
    }
};

// Opt-in persistent variant of the direct fused kernel. Unlike the historical
// 32-WG implementation, this launches PersistentWaves workgroups per Xe core
// (4/6/8 are host-dispatched) so the physical grid can retain the direct
// kernel's measured ~49% occupancy. Each physical WG reuses one compact
// [B_TOPK,D_QK] scratch slot across all of its logical tasks, eliminating the
// full-grid scratch writeback. The core-major static swizzle groups the waves
// associated with one conceptual core onto adjacent logical tasks while the
// grid-stride rounds keep the task count balanced without an atomic scheduler.
template<int D_QK, bool HAVE_TOPK_LENGTH, bool HAS_ATTN_SINK,
         typename Traits, PrefillKV KV = PrefillKV::BF16>
class SparsePrefillPersistentFusedKernel {
public:
    using Params = SparseAttnFwdParams;
    using DenseKernel = DensePrefillFwdKernel<
        D_QK, HAVE_TOPK_LENGTH, HAS_ATTN_SINK, Traits, /*FUSED=*/true,
        /*SPLIT_KV=*/false, KV>;

    static constexpr int NUM_THREADS = Traits::NUM_THREADS;
    static constexpr int SharedStorageSize = DenseKernel::SharedStorageSize;

    CUTLASS_DEVICE
    void operator()(const Params& params, char* smem_buf) const {
        const int core_id = int(BlockIdxX());
        const int wave_id = int(BlockIdxY());
        const int worker_id =
            core_id * params.fused_persistent_waves + wave_id;
        const int physical_wgs =
            params.num_sm * params.fused_persistent_waves;
        const int num_head_blocks = ceil_div(params.h_q, Traits::B_H);
        const int tasks_per_seq = num_head_blocks * Traits::V_SPLIT;
        const int logical_tasks = params.s_q * tasks_per_seq;

        DenseKernel dense_kernel;
        CUTE_NO_UNROLL
        for (int task_idx = worker_id; task_idx < logical_tasks;
             task_idx += physical_wgs) {
            const int seq_idx = task_idx / tasks_per_seq;
            const int task_in_seq = task_idx - seq_idx * tasks_per_seq;
            const int head_bid = task_in_seq / Traits::V_SPLIT;
            const int v_split_idx =
                task_in_seq - head_bid * Traits::V_SPLIT;

            dense_kernel.run_work_item(
                params, smem_buf, seq_idx, head_bid, v_split_idx,
                /*slot_idx=*/worker_id);
        }
    }
};

template<int D_QK, bool HAVE_TOPK_LENGTH>
void launch_sparse_mla_prefill_gather_kernel(const XPUSparseAttnFwdParams& params) {
    using Kernel = SparsePrefillGatherKernel<D_QK, HAVE_TOPK_LENGTH>;
    TORCH_CHECK(params.gathered_valid_mask != nullptr,
                "non-fused gather requires a validity-mask workspace");

    dim3 block(Kernel::NUM_THREADS, 1, 1);
    dim3 grid(params.s_q, ceil_div(params.topk, Kernel::B_TOPK), 1);

    const auto sycl_block = compat::dim3(block.x, block.y, block.z);
    const auto sycl_grid = compat::dim3(grid.x, grid.y, grid.z);

    using namespace compat::experimental;

    int smem_size = 0;
    compat::experimental::launch_properties launch_props {
      sycl::ext::oneapi::experimental::work_group_scratch_size(smem_size),
    };
    compat::experimental::kernel_properties kernel_props{
      sycl::ext::oneapi::experimental::sub_group_size<intel::sg_size>,
        // 128 registers permit higher occupancy for this kernel.
      DEEPKLOX_GRF_PROP(128)
    };
    compat::experimental::launch_policy policy{sycl_grid, sycl_block, launch_props, kernel_props};
    auto event = compat::experimental::launch<cutlass::device_kernel<Kernel>, Kernel>(policy, params.queue, static_cast<SparseAttnFwdParams>(params));
}

template<int D_QK, bool HAVE_TOPK_LENGTH, bool HAS_ATTN_SINK, int B_H>
void launch_mla_prefill_fwd_kernel_policy(const XPUSparseAttnFwdParams& params) {
    // Current non-fused dense baseline: one workgroup owns the full D_V,
    // Q_SPLIT=2 keeps the accumulator in grf512, and the combined split-M /
    // split-K layout reads K once per sequence.
    using Traits = KernelTraits<B_H, /*V_SPLIT=*/1, /*B_TOPK=*/256,
                                /*NUM_SUBGROUPS=*/8, /*Q_SPLIT=*/2>;

    TORCH_CHECK(params.h_kv == 1, "h_kv must be 1");
    TORCH_CHECK(params.h_q > 1, "h_q must be > 1");
    TORCH_CHECK(params.d_qk == D_QK, "Invalid d_qk for this kernel instantiation");
    TORCH_CHECK(params.d_v == Traits::D_V, "d_v must match KernelTraits::D_V");

    using Kernel = DensePrefillFwdKernel<D_QK, HAVE_TOPK_LENGTH, HAS_ATTN_SINK, Traits>;

    dim3 block(Traits::NUM_THREADS, 1, 1);
    dim3 grid(ceil_div(params.h_q, Traits::B_H) * params.s_q, Traits::V_SPLIT, 1);

    const auto sycl_block = compat::dim3(block.x, block.y, block.z);
    const auto sycl_grid = compat::dim3(grid.x, grid.y, grid.z);

    const int smem_size = Kernel::SharedStorageSize;

    compat::experimental::launch_properties launch_props {
      sycl::ext::oneapi::experimental::work_group_scratch_size(smem_size),
    };
    compat::experimental::kernel_properties kernel_props{
      sycl::ext::oneapi::experimental::sub_group_size<Traits::SUBGROUP_SIZE>,
    // Q_SPLIT=2's full-D_V O accumulator requires the large-GRF tier.
    DEEPKLOX_GRF_PROP(512)
    };
    compat::experimental::launch_policy policy{sycl_grid, sycl_block, launch_props, kernel_props};
    auto event = compat::experimental::launch<cutlass::device_kernel<Kernel>, Kernel>(policy, params.queue, static_cast<SparseAttnFwdParams>(params));
}

inline int sparse_mla_prefill_select_b_h(const XPUSparseAttnFwdParams& params) {
    TORCH_CHECK(params.h_q > 1, "h_q must be > 1");
    if (params.h_q <= 8) return 8;
    if (params.h_q <= 16) return 16;
    return 32;
}

template<int B_H>
struct FusedPrefillSplitDConfig {
    // Match the validated split-D policy: small head blocks need four D groups
    // to supply enough subgroups, while B_H=32 already supplies four M8
    // subgroups per group and therefore uses a balanced two-way D split.
    // B_H=64 supplies eight M8 subgroups, each owning the full head_dim.
    static constexpr int D_SPLIT_GROUPS =
        B_H == 64 ? 1 : (B_H == 32 ? 2 : 4);
    static constexpr int Q_SPLIT = 1;
    static constexpr int SGS_REQUESTED = (B_H / 8) > 1 ? (B_H / 8) : 1;
    static constexpr int SGS_CAP_BY_THREADS = 32 / D_SPLIT_GROUPS;
    static constexpr int SGS_CAP_BY_TOPK =
        SPARSE_MLA_PREFILL_FUSED_B_TOPK / D_SPLIT_GROUPS;
    static constexpr int SG_PER_D_GROUP =
        SGS_REQUESTED < SGS_CAP_BY_THREADS
            ? (SGS_REQUESTED < SGS_CAP_BY_TOPK ? SGS_REQUESTED
                                               : SGS_CAP_BY_TOPK)
            : (SGS_CAP_BY_THREADS < SGS_CAP_BY_TOPK ? SGS_CAP_BY_THREADS
                                                    : SGS_CAP_BY_TOPK);
    static constexpr int NUM_SUBGROUPS =
        D_SPLIT_GROUPS * SG_PER_D_GROUP;
};

template<int D_QK, bool HAVE_TOPK_LENGTH, bool HAS_ATTN_SINK>
void launch_mla_prefill_fwd_kernel(const XPUSparseAttnFwdParams& params) {
    launch_mla_prefill_fwd_kernel_policy<D_QK, HAVE_TOPK_LENGTH, HAS_ATTN_SINK, 16>(params);
}

// Fused single-launch prefill: launch the full token/head-block grid. Hardware
// naturally schedules this grid in waves; each WG gathers into a unique slot
// and immediately consumes it, keeping the active wave's handoff L3-resident.
template<int D_QK, bool HAVE_TOPK_LENGTH, bool HAS_ATTN_SINK, int B_H,
         PrefillKV KV>
void launch_mla_prefill_fused_kernel_policy(const XPUSparseAttnFwdParams& params) {
    // B_H<=16 uses four D groups. B_H=32 uses two D groups with four M8
    // subgroups each, retaining eight total subgroups while processing all 32
    // heads in one WG. B_H=8/16/32 keep Q tiles resident in compile-time-indexed
    // tuple slots across the topk loop. H8 stages all K tiles in a compile-time
    // tuple; H16/H32 use two named K pipeline slots. V streams one tile at a
    // time. No indexable fragment arrays are used. B_H=64 (D_QK=512) gives each
    // of its eight M8 subgroups the full head_dim and streams Q per tile.
    // B_TOPK=32 is kept as the measured cache-footprint optimum; 64 raised
    // SBID and regressed.
    using Config = FusedPrefillSplitDConfig<B_H>;
    using Traits = KernelTraits<
                                B_H, /*V_SPLIT=*/1,
                                /*B_TOPK=*/SPARSE_MLA_PREFILL_FUSED_B_TOPK,
                                /*NUM_SUBGROUPS=*/Config::NUM_SUBGROUPS,
                                /*Q_SPLIT=*/Config::Q_SPLIT,
                                /*D_SPLIT_GROUPS=*/Config::D_SPLIT_GROUPS,
        FusedPrefillComputeElement<D_QK, KV>>;

    TORCH_CHECK(params.h_kv == 1, "h_kv must be 1");
    TORCH_CHECK(params.h_q > 1, "h_q must be > 1");
    TORCH_CHECK(params.d_qk == D_QK, "Invalid d_qk for this kernel instantiation");
    TORCH_CHECK(params.d_v == Traits::D_V, "d_v must match KernelTraits::D_V");
    TORCH_CHECK(params.gathered_valid_mask == nullptr,
                "fused Split-D must not allocate a validity-mask workspace");
    TORCH_CHECK(params.stride_gathered_k_topk == D_QK,
                "fused Split-D workspace row stride must equal D_QK");
    TORCH_CHECK(params.stride_gathered_k_s_q == Traits::B_TOPK * D_QK,
                "fused Split-D workspace slot must contain exactly one topk tile");

    using Kernel = SparsePrefillDirectFusedKernel<
        D_QK, HAVE_TOPK_LENGTH, HAS_ATTN_SINK, Traits, KV>;

    dim3 block(Traits::NUM_THREADS, 1, 1);
    dim3 grid(ceil_div(params.h_q, Traits::B_H), params.s_q,
              Traits::V_SPLIT);

    const auto sycl_block = compat::dim3(block.x, block.y, block.z);
    const auto sycl_grid = compat::dim3(grid.x, grid.y, grid.z);

    const int smem_size = Kernel::SharedStorageSize;

    compat::experimental::launch_properties launch_props {
      sycl::ext::oneapi::experimental::work_group_scratch_size(smem_size),
    };
    compat::experimental::kernel_properties kernel_props{
            sycl::ext::oneapi::experimental::sub_group_size<Traits::SUBGROUP_SIZE>,
            DEEPKLOX_GRF_PROP(512)
    };
    compat::experimental::launch_policy policy{sycl_grid, sycl_block, launch_props, kernel_props};
    auto event = compat::experimental::launch<cutlass::device_kernel<Kernel>, Kernel>(policy, params.queue, static_cast<SparseAttnFwdParams>(params));
}

template<int D_QK, bool HAVE_TOPK_LENGTH, int B_H, PrefillKV KV>
void launch_mla_prefill_splitkv_fused_kernel_policy(
    const XPUSparseAttnFwdParams& params) {
    using Config = FusedPrefillSplitDConfig<B_H>;
    using Traits = KernelTraits<
        B_H, /*V_SPLIT=*/1,
        /*B_TOPK=*/SPARSE_MLA_PREFILL_FUSED_B_TOPK,
        /*NUM_SUBGROUPS=*/Config::NUM_SUBGROUPS,
        /*Q_SPLIT=*/Config::Q_SPLIT,
        /*D_SPLIT_GROUPS=*/Config::D_SPLIT_GROUPS,
        FusedPrefillComputeElement<D_QK, KV>>;
    using Kernel = SparsePrefillSplitKVFusedKernel<
        D_QK, HAVE_TOPK_LENGTH, Traits, KV>;

    TORCH_CHECK(params.num_kv_splits > 1
                    && params.num_kv_splits
                        <= sparse_mla_splitkv::kMaxPrefillNumKvSplits,
                "invalid sparse prefill SplitKV split count");
    TORCH_CHECK(params.o_accum != nullptr
                    && params.lse_accum != nullptr
                    && params.max_logits_accum != nullptr,
                "sparse prefill SplitKV requires partial workspaces");

    dim3 block(Traits::NUM_THREADS, 1, 1);
    dim3 grid(ceil_div(params.h_q, Traits::B_H), params.s_q,
              params.num_kv_splits);
    const auto sycl_block = compat::dim3(block.x, block.y, block.z);
    const auto sycl_grid = compat::dim3(grid.x, grid.y, grid.z);
    compat::experimental::launch_properties launch_props {
      sycl::ext::oneapi::experimental::work_group_scratch_size(
          Kernel::SharedStorageSize),
    };
    compat::experimental::kernel_properties kernel_props{
      sycl::ext::oneapi::experimental::sub_group_size<Traits::SUBGROUP_SIZE>,
      DEEPKLOX_GRF_PROP(512)
    };
    compat::experimental::launch_policy policy{
        sycl_grid, sycl_block, launch_props, kernel_props};
    auto attention_event = compat::experimental::launch<
        cutlass::device_kernel<Kernel>, Kernel>(
            policy, params.queue,
            static_cast<SparsePrefillSplitKVParams>(params));
    sparse_mla_splitkv::submit_reduce(params, attention_event);
}

template<int D_QK, bool HAVE_TOPK_LENGTH, bool HAS_ATTN_SINK, int B_H,
         PrefillKV KV>
void launch_mla_prefill_persistent_fused_kernel_policy(
    const XPUSparseAttnFwdParams& params) {
    using Config = FusedPrefillSplitDConfig<B_H>;
    using Traits = KernelTraits<
        B_H, /*V_SPLIT=*/1,
        /*B_TOPK=*/SPARSE_MLA_PREFILL_FUSED_B_TOPK,
        /*NUM_SUBGROUPS=*/Config::NUM_SUBGROUPS,
        /*Q_SPLIT=*/Config::Q_SPLIT,
        /*D_SPLIT_GROUPS=*/Config::D_SPLIT_GROUPS,
        FusedPrefillComputeElement<D_QK, KV>>;
    using Kernel = SparsePrefillPersistentFusedKernel<
        D_QK, HAVE_TOPK_LENGTH, HAS_ATTN_SINK, Traits, KV>;

    TORCH_CHECK(params.h_kv == 1, "h_kv must be 1");
    TORCH_CHECK(params.h_q > 1, "h_q must be > 1");
    TORCH_CHECK(params.d_qk == D_QK,
                "Invalid d_qk for this kernel instantiation");
    TORCH_CHECK(params.d_v == Traits::D_V,
                "d_v must match KernelTraits::D_V");
    TORCH_CHECK(params.num_sm > 0,
                "persistent fused prefill requires a positive num_sm");
    TORCH_CHECK(params.gathered_valid_mask == nullptr,
                "persistent fused Split-D must not allocate a mask workspace");
    TORCH_CHECK(params.stride_gathered_k_topk == D_QK,
                "persistent fused workspace row stride must equal D_QK");
    TORCH_CHECK(params.stride_gathered_k_s_q == Traits::B_TOPK * D_QK,
                "persistent fused scratch slot must contain one topk tile");

    dim3 block(Traits::NUM_THREADS, 1, 1);
    dim3 grid(params.num_sm, params.fused_persistent_waves, 1);
    const auto sycl_block = compat::dim3(block.x, block.y, block.z);
    const auto sycl_grid = compat::dim3(grid.x, grid.y, grid.z);

    compat::experimental::launch_properties launch_props {
      sycl::ext::oneapi::experimental::work_group_scratch_size(
          Kernel::SharedStorageSize),
    };
    compat::experimental::kernel_properties kernel_props{
      sycl::ext::oneapi::experimental::sub_group_size<Traits::SUBGROUP_SIZE>,
    DEEPKLOX_GRF_PROP(512)
    };
    compat::experimental::launch_policy policy{
        sycl_grid, sycl_block, launch_props, kernel_props};
    auto event = compat::experimental::launch<
        cutlass::device_kernel<Kernel>, Kernel>(
            policy, params.queue, static_cast<SparseAttnFwdParams>(params));
}

template<int D_QK, bool HAVE_TOPK_LENGTH, bool HAS_ATTN_SINK, PrefillKV KV>
void launch_mla_prefill_fused_kernel(const XPUSparseAttnFwdParams& params) {
    if (params.num_kv_splits > 1) {
        if constexpr (D_QK == 512) {
            if (params.fused_b_h == 64) {
                launch_mla_prefill_splitkv_fused_kernel_policy<
                    D_QK, HAVE_TOPK_LENGTH, 64, KV>(params);
                return;
            }
        }
        switch (sparse_mla_prefill_select_b_h(params)) {
            case 8:
                launch_mla_prefill_splitkv_fused_kernel_policy<
                    D_QK, HAVE_TOPK_LENGTH, 8, KV>(params);
                return;
            case 16:
                launch_mla_prefill_splitkv_fused_kernel_policy<
                    D_QK, HAVE_TOPK_LENGTH, 16, KV>(params);
                return;
            case 32:
            default:
                launch_mla_prefill_splitkv_fused_kernel_policy<
                    D_QK, HAVE_TOPK_LENGTH, 32, KV>(params);
                return;
        }
    }
    if constexpr (D_QK == 512) {
        if (!params.fused_persistent && params.h_q % 64 == 0) {
            launch_mla_prefill_fused_kernel_policy<
                D_QK, HAVE_TOPK_LENGTH, HAS_ATTN_SINK, 64, KV>(params);
            return;
        }
    }
    switch (sparse_mla_prefill_select_b_h(params)) {
        case 8:
            if (params.fused_persistent) {
                launch_mla_prefill_persistent_fused_kernel_policy<
                    D_QK, HAVE_TOPK_LENGTH, HAS_ATTN_SINK, 8, KV>(params);
                return;
            }
            launch_mla_prefill_fused_kernel_policy<
                D_QK, HAVE_TOPK_LENGTH, HAS_ATTN_SINK, 8, KV>(params);
            return;
        case 16:
            if (params.fused_persistent) {
                launch_mla_prefill_persistent_fused_kernel_policy<
                    D_QK, HAVE_TOPK_LENGTH, HAS_ATTN_SINK, 16, KV>(params);
                return;
            }
            launch_mla_prefill_fused_kernel_policy<
                D_QK, HAVE_TOPK_LENGTH, HAS_ATTN_SINK, 16, KV>(params);
            return;
        case 32:
            if (params.fused_persistent) {
                launch_mla_prefill_persistent_fused_kernel_policy<
                    D_QK, HAVE_TOPK_LENGTH, HAS_ATTN_SINK, 32, KV>(params);
                return;
            }
            launch_mla_prefill_fused_kernel_policy<
                D_QK, HAVE_TOPK_LENGTH, HAS_ATTN_SINK, 32, KV>(params);
            return;
        default:
            if (params.fused_persistent) {
                launch_mla_prefill_persistent_fused_kernel_policy<
                    D_QK, HAVE_TOPK_LENGTH, HAS_ATTN_SINK, 32, KV>(params);
                return;
            }
            launch_mla_prefill_fused_kernel_policy<
                D_QK, HAVE_TOPK_LENGTH, HAS_ATTN_SINK, 32, KV>(params);
            return;
    }
}

template<int D_QK, bool HAVE_TOPK_LENGTH, bool HAS_ATTN_SINK>
void launch_sparse_mla_prefill_fwd_kernel(const XPUSparseAttnFwdParams& params) {
    if (params.kv_fp8 || params.kv_v41) {
        TORCH_CHECK(params.fused_prefill,
                    "fp8 KV sparse prefill requires the fused prefill path");
        if constexpr (D_QK == 576) {
            TORCH_CHECK(params.kv_fp8, "V4.1 KV sparse prefill requires d_qk=512");
            launch_mla_prefill_fused_kernel<
                D_QK, HAVE_TOPK_LENGTH, HAS_ATTN_SINK,
                PrefillKV::V32_FP8>(params);
        } else if constexpr (D_QK == 512) {
            if (params.kv_v41) {
                launch_mla_prefill_fused_kernel<
                    D_QK, HAVE_TOPK_LENGTH, HAS_ATTN_SINK,
                    PrefillKV::V41_FP8>(params);
            } else {
                // Flat 512 B rows: V32_NO_ROPE_RAW (PrefillFp8Layout<512>).
                launch_mla_prefill_fused_kernel<
                    D_QK, HAVE_TOPK_LENGTH, HAS_ATTN_SINK,
                    PrefillKV::V32_FP8>(params);
            }
        } else {
            TORCH_CHECK(false,
                        "fp8 KV sparse prefill requires d_qk=576 (V3.2) or "
                        "d_qk=512 (V32_NO_ROPE_RAW, V4.1)");
        }
        return;
    }
    if (params.fused_prefill) {
        // One launch over all tokens; no host or in-kernel chunk loop.
        launch_mla_prefill_fused_kernel<
            D_QK, HAVE_TOPK_LENGTH, HAS_ATTN_SINK, PrefillKV::BF16>(params);
        return;
    }

    const int chunk_size = params.gathered_k_s_q_chunk;
    const int total_s_q = params.s_q;

    for (int chunk_start = 0; chunk_start < total_s_q; chunk_start += chunk_size) {
        const int cur_chunk = std::min(chunk_size, total_s_q - chunk_start);

        // Create a chunk-local copy of params with adjusted s_q and pointers
        XPUSparseAttnFwdParams chunk_params = params;
        chunk_params.s_q = cur_chunk;
        chunk_params.q = params.q + static_cast<int64_t>(chunk_start) * params.stride_q_s_q;
        chunk_params.indices = params.indices + static_cast<int64_t>(chunk_start) * params.stride_indices_s_q;
        chunk_params.topk_length = (HAVE_TOPK_LENGTH && params.topk_length != nullptr)
            ? params.topk_length + chunk_start : params.topk_length;
        chunk_params.out = params.out + static_cast<int64_t>(chunk_start) * params.h_q * params.d_v;
        chunk_params.max_logits = params.max_logits != nullptr
            ? params.max_logits + static_cast<int64_t>(chunk_start) * params.h_q : nullptr;
        chunk_params.lse = params.lse != nullptr
            ? params.lse + static_cast<int64_t>(chunk_start) * params.h_q : nullptr;
        // gathered_k and gathered_valid_mask are workspace buffers reused each chunk (no offset needed)

        launch_sparse_mla_prefill_gather_kernel<D_QK, HAVE_TOPK_LENGTH>(chunk_params);
        launch_mla_prefill_fwd_kernel<D_QK, HAVE_TOPK_LENGTH, HAS_ATTN_SINK>(chunk_params);
    }
}

} // namespace FLASH_NAMESPACE
