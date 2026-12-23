/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#include "deepklox_sparse_mla_dispatch_config.h"

#include "sparse_mla_splitkv.h"

#include "cutlass/array.h"
#include "cutlass/bfloat16.h"
#include <cute/config.hpp>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include "../../register_policy.h"

namespace FLASH_NAMESPACE::sparse_mla_splitkv {

constexpr int kReduceThreads = 32;
constexpr int kReduceVecV = 16;

struct ReduceCoord {
    int batch_idx;
    int seq_idx;
    int head_idx;
};

#if defined(DEEPKLOX_ENABLED_KERNELS_SPARSE_MLA_DECODE)
struct DecodeReduceAdapter {
    using Params = SparseAttnDecodeParams;
    static constexpr bool kStoresMaxLogits = false;

    static size_t num_groups(const Params& params) {
        return static_cast<size_t>(params.b) * params.s_q * params.h_q;
    }

    CUTLASS_DEVICE
    static ReduceCoord decode_group(const Params& params, int group_idx) {
        const int head_idx = group_idx % params.h_q;
        group_idx /= params.h_q;
        const int seq_idx = group_idx % params.s_q;
        const int batch_idx = group_idx / params.s_q;
        return {batch_idx, seq_idx, head_idx};
    }

    CUTLASS_DEVICE
    static int total_blocks(const Params& params, const ReduceCoord& coord) {
        constexpr int kTopkBlockSize = SPARSE_MLA_DECODE_FUSED_B_TOPK;
        int actual_topk = params.topk;
        if (params.topk_length != nullptr) {
            actual_topk = sycl::clamp(
                params.topk_length[
                    static_cast<int64_t>(coord.batch_idx)
                        * params.stride_topk_length_b],
                0, actual_topk);
        }
        int actual_extra_topk = params.extra_kv != nullptr
            ? params.extra_topk : 0;
        if (params.extra_topk_length != nullptr) {
            actual_extra_topk = sycl::clamp(
                params.extra_topk_length[
                    static_cast<int64_t>(coord.batch_idx)
                        * params.stride_extra_topk_length_b],
                0, actual_extra_topk);
        }
        return (actual_topk + kTopkBlockSize - 1) / kTopkBlockSize
            + (actual_extra_topk + kTopkBlockSize - 1) / kTopkBlockSize;
    }

    CUTLASS_DEVICE
    static float load_lse(const Params& params, const ReduceCoord& coord,
                          int split) {
        return params.lse_accum[
            static_cast<int64_t>(coord.batch_idx)
                * params.stride_lse_accum_b
            + static_cast<int64_t>(split) * params.stride_lse_accum_split
            + static_cast<int64_t>(coord.seq_idx)
                * params.stride_lse_accum_s_q
            + coord.head_idx];
    }

    CUTLASS_DEVICE
    static void store_metadata(const Params& params, const ReduceCoord& coord,
                               float merged_lse, float) {
        if (params.lse != nullptr) {
            params.lse[static_cast<int64_t>(coord.batch_idx)
                           * params.stride_lse_b
                       + static_cast<int64_t>(coord.seq_idx)
                           * params.stride_lse_s_q
                       + coord.head_idx] = merged_lse;
        }
    }

    CUTLASS_DEVICE
    static cutlass::bfloat16_t* output_ptr(const Params& params,
                                           const ReduceCoord& coord) {
        return params.out + static_cast<int64_t>(coord.batch_idx)
                * params.stride_o_b
            + static_cast<int64_t>(coord.seq_idx) * params.stride_o_s_q
            + static_cast<int64_t>(coord.head_idx) * params.stride_o_h_q;
    }

    CUTLASS_DEVICE
    static const cutlass::bfloat16_t* partial_output_ptr(
            const Params& params, const ReduceCoord& coord, int split,
            int dim) {
        return params.o_accum
            + static_cast<int64_t>(coord.batch_idx)
                * params.stride_o_accum_b
            + static_cast<int64_t>(split) * params.stride_o_accum_split
            + static_cast<int64_t>(coord.seq_idx)
                * params.stride_o_accum_s_q
            + static_cast<int64_t>(coord.head_idx)
                * params.stride_o_accum_h_q + dim;
    }
};
#endif

#if defined(DEEPKLOX_ENABLED_KERNELS_SPARSE_MLA_PREFILL)
struct PrefillReduceAdapter {
    using Params = SparsePrefillSplitKVParams;
    static constexpr bool kStoresMaxLogits = true;

    static size_t num_groups(const Params& params) {
        return static_cast<size_t>(params.s_q) * params.h_q;
    }

    CUTLASS_DEVICE
    static ReduceCoord decode_group(const Params& params, int group_idx) {
        return {0, group_idx / params.h_q, group_idx % params.h_q};
    }

    CUTLASS_DEVICE
    static int total_blocks(const Params& params, const ReduceCoord&) {
        // Matches the attention kernel: main and extra (V4.1) top-k ranges
        // are tiled independently; extra_topk is zero without an extra cache.
        return (params.topk + SPARSE_MLA_PREFILL_FUSED_B_TOPK - 1)
                / SPARSE_MLA_PREFILL_FUSED_B_TOPK
            + (params.extra_topk + SPARSE_MLA_PREFILL_FUSED_B_TOPK - 1)
                / SPARSE_MLA_PREFILL_FUSED_B_TOPK;
    }

    CUTLASS_DEVICE
    static float load_lse(const Params& params, const ReduceCoord& coord,
                          int split) {
        return params.lse_accum[
            static_cast<int64_t>(split) * params.stride_lse_accum_split
            + static_cast<int64_t>(coord.seq_idx)
                * params.stride_lse_accum_s_q
            + coord.head_idx];
    }

    CUTLASS_DEVICE
    static float load_max_logits(const Params& params,
                                 const ReduceCoord& coord, int split) {
        if (params.max_logits_accum == nullptr)
            return -INFINITY;
        return params.max_logits_accum[
            static_cast<int64_t>(split)
                * params.stride_max_logits_accum_split
            + static_cast<int64_t>(coord.seq_idx)
                * params.stride_max_logits_accum_s_q
            + coord.head_idx];
    }

    CUTLASS_DEVICE
    static void store_metadata(const Params& params, const ReduceCoord& coord,
                               float merged_lse, float max_logits) {
        const int64_t offset =
            static_cast<int64_t>(coord.seq_idx) * params.h_q
            + coord.head_idx;
        if (params.lse != nullptr)
            params.lse[offset] = merged_lse;
        if (params.max_logits != nullptr)
            params.max_logits[offset] = max_logits;
    }

    CUTLASS_DEVICE
    static cutlass::bfloat16_t* output_ptr(const Params& params,
                                           const ReduceCoord& coord) {
        return params.out
            + (static_cast<int64_t>(coord.seq_idx) * params.h_q
               + coord.head_idx) * params.d_v;
    }

    CUTLASS_DEVICE
    static const cutlass::bfloat16_t* partial_output_ptr(
            const Params& params, const ReduceCoord& coord, int split,
            int dim) {
        return params.o_accum
            + static_cast<int64_t>(split) * params.stride_o_accum_split
            + static_cast<int64_t>(coord.seq_idx)
                * params.stride_o_accum_s_q
            + static_cast<int64_t>(coord.head_idx)
                * params.stride_o_accum_h_q + dim;
    }
};
#endif

// 1 / (sum of exp(lse - max_lse) over the active splits and the sink), or 0
// without an active split. A split's weight is exp(lse - max_lse) times this.
// exp(lse - merged lse) is the same in exact arithmetic, but an lse of large
// magnitude absorbs log(sum_exp) and every split then gets weight 1.
template <bool NativeExp>
CUTLASS_DEVICE
inline float split_weight_norm_of(float sum_exp, float max_lse, bool has_sink,
                                  float sink) {
    float num = 1.f, den = sum_exp;
    if (has_sink) {
        // exp of a non-positive argument only: a sink far above max_lse
        // overflows exp(sink - max_lse).
        const float gap = sink - max_lse;
        const float decay = NativeExp ? sycl::native::exp(-sycl::fabs(gap))
                                      : sycl::exp(-sycl::fabs(gap));
        num = gap > 0.f ? decay : 1.f;
        den = gap > 0.f ? sum_exp * decay + 1.f : sum_exp + decay;
    }
    return sum_exp > 0.f ? num / den : 0.f;
}

CUTLASS_DEVICE
inline float split_weight_norm(float sum_exp, float max_lse,
                               const float* attn_sink, int head_idx) {
    return split_weight_norm_of<false>(
        sum_exp, max_lse, attn_sink != nullptr,
        attn_sink != nullptr ? attn_sink[head_idx] : 0.f);
}

template <typename Adapter, int MaxSplits>
class ReduceKernel {
public:
    using Params = typename Adapter::Params;

    ReduceKernel(Params params,
                 sycl::local_accessor<float, 1> lse_scale_slm,
                 sycl::local_accessor<float, 1> state)
        : params(params), lse_scale_slm(lse_scale_slm), state(state) {}

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        namespace syclex = sycl::ext::oneapi::experimental;
        namespace intelex = sycl::ext::intel::experimental;
        return syclex::properties {
            syclex::sub_group_size<16>,
            DEEPKLOX_GRF_PROP(512)
        };
    }

    void operator()(sycl::nd_item<1> item) const {
        const int tid = int(item.get_local_id(0));
        const ReduceCoord coord = Adapter::decode_group(
            params, int(item.get_group(0)));
        const int total_blocks = Adapter::total_blocks(params, coord);
        const int blocks_per_split =
            (total_blocks + params.num_kv_splits - 1)
            / params.num_kv_splits;

        static_assert(MaxSplits % kReduceThreads == 0,
                      "MaxSplits must divide across reducer threads");
        constexpr int kSplitsPerThread = MaxSplits / kReduceThreads;
        float split_lse[kSplitsPerThread];
        bool split_active[kSplitsPerThread];
        float local_lse_max = -INFINITY;
        float local_logit_max = -INFINITY;
        CUTE_UNROLL
        for (int i = 0; i < kSplitsPerThread; ++i) {
            const int split = tid + i * kReduceThreads;
            split_active[i] = split < params.num_kv_splits
                && split * blocks_per_split < total_blocks;
            split_lse[i] = -INFINITY;
            if (split_active[i]) {
                const float raw_split_lse =
                    Adapter::load_lse(params, coord, split);
                // Sparse MLA partial kernels store +inf for an all-invalid
                // split, so it contributes neither LSE nor output weight.
                split_active[i] = !sycl::isinf(raw_split_lse);
                if (split_active[i]) {
                    split_lse[i] = raw_split_lse;
                    local_lse_max = sycl::max(
                        local_lse_max, raw_split_lse);
                    if constexpr (Adapter::kStoresMaxLogits) {
                        local_logit_max = sycl::max(
                            local_logit_max,
                            Adapter::load_max_logits(
                                params, coord, split));
                    }
                }
            }
        }

        const float max_lse = sycl::reduce_over_group(
            item.get_group(), local_lse_max, sycl::maximum<>());
        float max_logit = -INFINITY;
        if constexpr (Adapter::kStoresMaxLogits) {
            max_logit = sycl::reduce_over_group(
                item.get_group(), local_logit_max, sycl::maximum<>());
        }
        float local_sum_exp = 0.f;
        CUTE_UNROLL
        for (int i = 0; i < kSplitsPerThread; ++i) {
            if (split_active[i]) {
                local_sum_exp += sycl::native::exp(split_lse[i] - max_lse);
            }
        }
        const float sum_exp = sycl::reduce_over_group(
            item.get_group(), local_sum_exp, sycl::plus<>());

        if (tid == 0) {
            const float merged_lse = sum_exp > 0.f
                ? max_lse + sycl::log(sum_exp) : INFINITY;
            Adapter::store_metadata(
                params, coord, merged_lse, max_logit);
            state[0] = split_weight_norm(
                sum_exp, max_lse, params.attn_sink, coord.head_idx);
        }
        sycl::group_barrier(item.get_group());

        const float weight_norm = state[0];
        CUTE_UNROLL
        for (int i = 0; i < kSplitsPerThread; ++i) {
            const int split = tid + i * kReduceThreads;
            lse_scale_slm[split] = split_active[i]
                ? sycl::native::exp(split_lse[i] - max_lse) * weight_norm
                : 0.f;
        }
        sycl::group_barrier(item.get_group());

        auto* out = Adapter::output_ptr(params, coord);
        using PartialVec = cutlass::AlignedArray<cutlass::bfloat16_t,
                                                 kReduceVecV>;
        using OutVec = cutlass::AlignedArray<cutlass::bfloat16_t,
                                             kReduceVecV>;
        for (int dim = tid * kReduceVecV; dim < params.d_v;
             dim += kReduceThreads * kReduceVecV) {
            sycl::vec<float, kReduceVecV> values(0.f);
            if constexpr (MaxSplits == 64) {
                // Pair adjacent loads to overlap their scoreboard latency while
                // retaining split-order FP32 accumulation.
                const int active_splits = blocks_per_split > 0
                    ? sycl::min(
                          params.num_kv_splits,
                          (total_blocks + blocks_per_split - 1)
                              / blocks_per_split)
                    : 0;
                const auto* partial_o = Adapter::partial_output_ptr(
                    params, coord, 0, dim);
                const int split_stride = params.stride_o_accum_split;
                int split = 0;
                for (; split + 1 < active_splits; split += 2) {
                    const float scale0 = lse_scale_slm[split];
                    const float scale1 = lse_scale_slm[split + 1];
                    const auto partial0 =
                        *reinterpret_cast<const PartialVec*>(partial_o);
                    const auto partial1 =
                        *reinterpret_cast<const PartialVec*>(
                            partial_o + split_stride);
                    CUTE_UNROLL
                    for (int i = 0; i < kReduceVecV; ++i) {
                        values[i] += scale0 * static_cast<float>(partial0[i]);
                    }
                    CUTE_UNROLL
                    for (int i = 0; i < kReduceVecV; ++i) {
                        values[i] += scale1 * static_cast<float>(partial1[i]);
                    }
                    partial_o += 2 * split_stride;
                }
                if (split < active_splits) {
                    const float scale = lse_scale_slm[split];
                    const auto partial =
                        *reinterpret_cast<const PartialVec*>(partial_o);
                    CUTE_UNROLL
                    for (int i = 0; i < kReduceVecV; ++i) {
                        values[i] += scale * static_cast<float>(partial[i]);
                    }
                }
            } else {
                for (int split = 0; split < params.num_kv_splits; ++split) {
                    if (split * blocks_per_split >= total_blocks) break;
                    const float scale = lse_scale_slm[split];
                    const auto* partial_o = Adapter::partial_output_ptr(
                        params, coord, split, dim);
                    const auto partial =
                        *reinterpret_cast<const PartialVec*>(partial_o);
                    CUTE_UNROLL
                    for (int i = 0; i < kReduceVecV; ++i) {
                        values[i] += scale * static_cast<float>(partial[i]);
                    }
                }
            }
            OutVec result;
            CUTE_UNROLL
            for (int i = 0; i < kReduceVecV; ++i) {
                result[i] = cutlass::bfloat16_t(values[i]);
            }
            *reinterpret_cast<OutVec*>(out + dim) = result;
        }
    }

private:
    Params params;
    sycl::local_accessor<float, 1> lse_scale_slm;
    sycl::local_accessor<float, 1> state;
};

template <typename Adapter, int MaxSplits, typename XPUParams>
sycl::event submit_reduce_impl(
        const XPUParams& params,
        const std::optional<sycl::event>& dependency) {
    using Params = typename Adapter::Params;
    Params p = static_cast<Params>(params);
    const sycl::range<1> local(kReduceThreads);
    const sycl::range<1> global(
        Adapter::num_groups(p) * kReduceThreads);

    auto& queue = params.queue;
    return queue.submit([&](sycl::handler& cgh) {
        if (dependency.has_value()) cgh.depends_on(*dependency);
        sycl::local_accessor<float, 1> lse_scale_slm(
            sycl::range<1>{static_cast<size_t>(MaxSplits)}, cgh);
        sycl::local_accessor<float, 1> state(sycl::range<1>(1), cgh);
        cgh.parallel_for<ReduceKernel<Adapter, MaxSplits>>(
            sycl::nd_range<1>(global, local),
            ReduceKernel<Adapter, MaxSplits>{p, lse_scale_slm, state});
    });
}

constexpr int kLeanReduceMaxSplits = 8;

// Reduce for a few splits: every work-item merges the split LSEs itself, so
// the work-group needs neither SLM nor a barrier.
template <typename Adapter, int Threads>
class LeanReduceKernel {
public:
    using Params = typename Adapter::Params;

    explicit LeanReduceKernel(Params params) : params(params) {}

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        namespace syclex = sycl::ext::oneapi::experimental;
        return syclex::properties {
            syclex::sub_group_size<16>,
            DEEPKLOX_GRF_PROP(128)
        };
    }

    void operator()(sycl::nd_item<1> item) const {
        const int tid = int(item.get_local_id(0));
        const ReduceCoord coord = Adapter::decode_group(
            params, int(item.get_group(0)));
        const int total_blocks = Adapter::total_blocks(params, coord);
        const int blocks_per_split =
            (total_blocks + params.num_kv_splits - 1)
            / params.num_kv_splits;
        const int num_splits = blocks_per_split > 0
            ? sycl::min(params.num_kv_splits,
                        (total_blocks + blocks_per_split - 1)
                            / blocks_per_split)
            : 0;

        float split_lse[kLeanReduceMaxSplits];
        bool split_active[kLeanReduceMaxSplits];
        float max_lse = -INFINITY;
        float max_logit = -INFINITY;
        CUTE_UNROLL
        for (int split = 0; split < kLeanReduceMaxSplits; ++split) {
            split_lse[split] = -INFINITY;
            split_active[split] = false;
            if (split < num_splits) {
                // Sparse MLA partial kernels store +inf for an all-invalid
                // split.
                const float raw = Adapter::load_lse(params, coord, split);
                if (!sycl::isinf(raw)) {
                    split_active[split] = true;
                    split_lse[split] = raw;
                    max_lse = sycl::max(max_lse, raw);
                    if constexpr (Adapter::kStoresMaxLogits) {
                        max_logit = sycl::max(
                            max_logit,
                            Adapter::load_max_logits(params, coord, split));
                    }
                }
            }
        }
        float sum_exp = 0.f;
        CUTE_UNROLL
        for (int split = 0; split < kLeanReduceMaxSplits; ++split) {
            if (split_active[split]) {
                sum_exp += sycl::native::exp(split_lse[split] - max_lse);
            }
        }
        const float merged_lse = sum_exp > 0.f
            ? max_lse + sycl::log(sum_exp) : INFINITY;
        if (tid == 0) {
            Adapter::store_metadata(params, coord, merged_lse, max_logit);
        }
        const float weight_norm = split_weight_norm(
            sum_exp, max_lse, params.attn_sink, coord.head_idx);
        float scale[kLeanReduceMaxSplits];
        CUTE_UNROLL
        for (int split = 0; split < kLeanReduceMaxSplits; ++split) {
            scale[split] = split_active[split]
                ? sycl::native::exp(split_lse[split] - max_lse) * weight_norm
                : 0.f;
        }

        auto* out = Adapter::output_ptr(params, coord);
        using Vec = cutlass::AlignedArray<cutlass::bfloat16_t, kReduceVecV>;
        const int last_split = sycl::max(num_splits - 1, 0);
        const int64_t split_stride = params.stride_o_accum_split;
        for (int dim = tid * kReduceVecV; dim < params.d_v;
             dim += Threads * kReduceVecV) {
            const auto* partial_o = Adapter::partial_output_ptr(
                params, coord, 0, dim);
            sycl::vec<float, kReduceVecV> values(0.f);
            // Splits go in pairs so the two loads overlap; the second of a
            // pair past the last split re-reads that split with weight 0.
            CUTE_UNROLL
            for (int split = 0; split < kLeanReduceMaxSplits; split += 2) {
                if (split < num_splits) {
                    const auto partial0 = *reinterpret_cast<const Vec*>(
                        partial_o + split * split_stride);
                    const auto partial1 = *reinterpret_cast<const Vec*>(
                        partial_o
                        + sycl::min(split + 1, last_split) * split_stride);
                    CUTE_UNROLL
                    for (int i = 0; i < kReduceVecV; ++i) {
                        values[i] += scale[split]
                            * static_cast<float>(partial0[i]);
                    }
                    CUTE_UNROLL
                    for (int i = 0; i < kReduceVecV; ++i) {
                        values[i] += scale[split + 1]
                            * static_cast<float>(partial1[i]);
                    }
                }
            }
            Vec result;
            CUTE_UNROLL
            for (int i = 0; i < kReduceVecV; ++i) {
                result[i] = cutlass::bfloat16_t(values[i]);
            }
            *reinterpret_cast<Vec*>(out + dim) = result;
        }
    }

private:
    Params params;
};

template <typename Adapter, int Threads, typename XPUParams>
sycl::event submit_lean_reduce(
        const XPUParams& params,
        const std::optional<sycl::event>& dependency) {
    using Params = typename Adapter::Params;
    using Kernel = LeanReduceKernel<Adapter, Threads>;
    Params p = static_cast<Params>(params);
    const sycl::range<1> local(Threads);
    const sycl::range<1> global(Adapter::num_groups(p) * Threads);

    auto& queue = params.queue;
    return queue.submit([&](sycl::handler& cgh) {
        if (dependency.has_value()) cgh.depends_on(*dependency);
        cgh.parallel_for<Kernel>(sycl::nd_range<1>(global, local), Kernel{p});
    });
}

constexpr int kWideReduceThreads = 256;
constexpr int kWideReduceVec = 8;

// Reduce for small row counts, where one work-group per row leaves most of
// the device idle: d_v is also split across work-groups, and inside a
// work-group the splits are strided over partitions whose fp32 sums meet in SLM.
template <typename Adapter, int MaxSplits>
class WideReduceKernel {
public:
    using Params = typename Adapter::Params;
    static_assert(MaxSplits <= kWideReduceThreads, "one split per work-item");
    static constexpr int kSlmFloats =
        MaxSplits + kWideReduceThreads * kWideReduceVec;

    WideReduceKernel(Params params, int dv_splits,
                     sycl::local_accessor<float, 1> slm)
        : params(params), dv_splits(dv_splits), slm(slm) {}

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        namespace syclex = sycl::ext::oneapi::experimental;
        return syclex::properties { syclex::sub_group_size<16> };
    }

    void operator()(sycl::nd_item<1> item) const {
        const int thr = int(item.get_local_id(0));
        const int wg = int(item.get_group(0));
        const int dv_part = wg % dv_splits;
        const ReduceCoord coord = Adapter::decode_group(
            params, wg / dv_splits);
        const auto group = item.get_group();

        const int total_blocks = Adapter::total_blocks(params, coord);
        const int num_splits = params.num_kv_splits;
        const int blocks_per_split =
            (total_blocks + num_splits - 1) / num_splits;
        const int active_splits = blocks_per_split > 0
            ? sycl::min(num_splits,
                        (total_blocks + blocks_per_split - 1)
                            / blocks_per_split)
            : 0;

        // Sparse MLA partial kernels store +inf for an all-invalid split.
        float split_lse = -INFINITY;
        float split_logit_max = -INFINITY;
        bool active = false;
        if (thr < active_splits) {
            const float raw = Adapter::load_lse(params, coord, thr);
            active = !sycl::isinf(raw);
            if (active) {
                split_lse = raw;
                if constexpr (Adapter::kStoresMaxLogits) {
                    split_logit_max =
                        Adapter::load_max_logits(params, coord, thr);
                }
            }
        }
        const float max_lse = sycl::reduce_over_group(
            group, split_lse, sycl::maximum<>());
        const float sum_exp = sycl::reduce_over_group(
            group, active ? sycl::native::exp(split_lse - max_lse) : 0.f,
            sycl::plus<>());
        float max_logit = -INFINITY;
        if constexpr (Adapter::kStoresMaxLogits) {
            max_logit = sycl::reduce_over_group(
                group, split_logit_max, sycl::maximum<>());
        }
        const float merged_lse = sum_exp > 0.f
            ? max_lse + sycl::log(sum_exp) : INFINITY;
        if (dv_part == 0 && thr == 0) {
            Adapter::store_metadata(params, coord, merged_lse, max_logit);
        }
        if (thr < MaxSplits) {
            slm[thr] = active
                ? sycl::native::exp(split_lse - max_lse)
                    * split_weight_norm(sum_exp, max_lse, params.attn_sink,
                                        coord.head_idx)
                : 0.f;
        }
        sycl::group_barrier(group);

        const int chunk = params.d_v / dv_splits;
        const int slots = chunk / kWideReduceVec;
        const int partitions = kWideReduceThreads / slots;
        const int slot = thr % slots;
        const int part = thr / slots;
        const int v_base = dv_part * chunk;
        using PartialVec = cutlass::AlignedArray<cutlass::bfloat16_t,
                                                 kWideReduceVec>;
        const auto* partial_o = Adapter::partial_output_ptr(
            params, coord, 0, v_base + slot * kWideReduceVec);
        float acc[kWideReduceVec];
        CUTE_UNROLL
        for (int k = 0; k < kWideReduceVec; ++k) acc[k] = 0.f;
#pragma unroll 4
        for (int split = part; split < active_splits; split += partitions) {
            const auto pv = *reinterpret_cast<const PartialVec*>(
                partial_o + split * params.stride_o_accum_split);
            const float scale = slm[split];
            CUTE_UNROLL
            for (int k = 0; k < kWideReduceVec; ++k) {
                acc[k] += scale * static_cast<float>(pv[k]);
            }
        }
        const int partial_base = MaxSplits + part * chunk
            + slot * kWideReduceVec;
        CUTE_UNROLL
        for (int k = 0; k < kWideReduceVec; ++k) {
            slm[partial_base + k] = acc[k];
        }
        sycl::group_barrier(group);

        using OutPair = cutlass::AlignedArray<cutlass::bfloat16_t, 2>;
        auto* out = Adapter::output_ptr(params, coord) + v_base;
        for (int e = thr * 2; e < chunk; e += kWideReduceThreads * 2) {
            float a0 = 0.f, a1 = 0.f;
            for (int q = 0; q < partitions; ++q) {
                a0 += slm[MaxSplits + q * chunk + e];
                a1 += slm[MaxSplits + q * chunk + e + 1];
            }
            OutPair o;
            o[0] = cutlass::bfloat16_t(a0);
            o[1] = cutlass::bfloat16_t(a1);
            *reinterpret_cast<OutPair*>(out + e) = o;
        }
    }

private:
    Params params;
    int dv_splits;
    sycl::local_accessor<float, 1> slm;
};

template <typename Adapter, int MaxSplits, typename XPUParams>
sycl::event submit_wide_reduce(
        const XPUParams& params, int dv_splits,
        const std::optional<sycl::event>& dependency) {
    using Params = typename Adapter::Params;
    using Kernel = WideReduceKernel<Adapter, MaxSplits>;
    Params p = static_cast<Params>(params);
    const sycl::range<1> local(kWideReduceThreads);
    const sycl::range<1> global(
        Adapter::num_groups(p) * dv_splits * kWideReduceThreads);

    auto& queue = params.queue;
    return queue.submit([&](sycl::handler& cgh) {
        if (dependency.has_value()) cgh.depends_on(*dependency);
        sycl::local_accessor<float, 1> slm(
            sycl::range<1>{static_cast<size_t>(Kernel::kSlmFloats)}, cgh);
        cgh.parallel_for<Kernel>(
            sycl::nd_range<1>(global, local), Kernel{p, dv_splits, slm});
    });
}

// Measured on CRI: the wide reducer wins up to 64 rows, best at
// rows * dv_splits ~= 64 with dv_splits <= 4.
inline int wide_reduce_dv_splits(size_t rows, int d_v) {
    constexpr size_t kWideReduceMaxRows = 64;
    if (rows > kWideReduceMaxRows) return 0;
    static const int dv_splits_env = [] {
        const char* e = std::getenv("DEEPKLOX_SPARSE_REDUCE_DV_SPLITS");
        return e != nullptr ? std::atoi(e) : 0;
    }();
    int dv_splits = dv_splits_env;
    if (dv_splits <= 0) {
        dv_splits = 1;
        while (dv_splits < 4 && rows * dv_splits < 64) dv_splits *= 2;
    }
    if (d_v % (dv_splits * kWideReduceVec) != 0
            || kWideReduceThreads % (d_v / dv_splits / kWideReduceVec) != 0) {
        dv_splits = 1;
    }
    return dv_splits;
}

#if defined(DEEPKLOX_ENABLED_KERNELS_SPARSE_MLA_DECODE)
// Only what the decode reduce reads: a small kernel argument instead of the
// full decode params.
struct DecodeReduceArgs {
    const cutlass::bfloat16_t* o_accum;
    const float* lse_accum;
    const float* attn_sink;
    cutlass::bfloat16_t* out;
    float* lse;
    int64_t stride_o_accum_b, stride_o_accum_split, stride_o_accum_s_q,
        stride_o_accum_h_q;
    int64_t stride_lse_accum_b, stride_lse_accum_split, stride_lse_accum_s_q;
    int64_t stride_o_b, stride_o_s_q, stride_o_h_q;
    int64_t stride_lse_b, stride_lse_s_q;
    int s_q, h_q, num_splits, groups;
};

// Decode split-KV reduce. Each (row, head) gets P x D work-items, lane
// d * P + p: it owns VPL = 64 / D 16-byte vectors of d_v and splits p,
// p + P, ... (all loads issued CHUNK splits at a time before use). LSE max and
// sum over the splits and the partial sums are combined over the P lanes of a
// sub-group with xor shuffles; P = 1 needs no cross-lane traffic. The sink is
// applied once, as in ReduceKernel; the merged LSE uses hardware log/exp. The split kernel writes every split slot,
// and a split with no valid token (including an empty top-k range) stores
// lse = +inf, which gets weight 0.
template <int P, int D, int MaxSplits, int GRF>
class DecodeSplitReduceKernel {
public:
    static constexpr int kVec = 8;  // bf16 per 16-byte vector
    static constexpr int VPL = 512 / kVec / D;
    static constexpr int kPerLane = MaxSplits / P;
    static constexpr int CHUNK = kPerLane < 8 ? kPerLane : 8;
    static_assert(P <= 16 && 16 % P == 0, "split lanes share a sub-group");
    using Vec = cutlass::AlignedArray<cutlass::bfloat16_t, kVec>;
    // One 16-byte load; bf16 is widened with shifts (the generic bfloat16
    // array load and conversion cost several instructions per element).
    using Raw = uint32_t __attribute__((ext_vector_type(kVec / 2)));

    explicit DecodeSplitReduceKernel(DecodeReduceArgs args) : a(args) {}

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        namespace syclex = sycl::ext::oneapi::experimental;
        if constexpr (GRF == 0) {
            return syclex::properties{syclex::sub_group_size<16>};
        } else {
            return syclex::properties{syclex::sub_group_size<16>,
                                      DEEPKLOX_GRF_PROP(GRF)};
        }
    }

    void operator()(sycl::nd_item<1> item) const {
        auto sg = item.get_sub_group();
        // groups * P * D can exceed INT32_MAX; narrow only the bounded parts.
        const size_t g = item.get_global_id(0);
        const size_t group_wide = g / (P * D);
        const int lane = int(g % (P * D));
        // Out-of-range lanes still take part in the shuffles.
        const bool valid = group_wide < size_t(a.groups);
        const int group = valid ? int(group_wide) : 0;
        const int p = lane % P;
        const int dim = (lane / P) * VPL * kVec;
        int rest = group;
        const int head = rest % a.h_q;
        rest /= a.h_q;
        const int seq = rest % a.s_q;
        const int batch = rest / a.s_q;
        const int num_splits = a.num_splits;

        const float* lse_row = a.lse_accum + batch * a.stride_lse_accum_b
            + seq * a.stride_lse_accum_s_q + head;
        const cutlass::bfloat16_t* part_row = a.o_accum
            + batch * a.stride_o_accum_b + seq * a.stride_o_accum_s_q
            + head * a.stride_o_accum_h_q + dim;

        // One divergent branch per split for its LSE and first-chunk partial
        // loads (separate branches cost extra control flow and syncs).
        float lse[kPerLane];
        Raw part[CHUNK][VPL];
        CUTE_UNROLL
        for (int j = 0; j < kPerLane; ++j) {
            lse[j] = -INFINITY;
            const int s = p + j * P;
            if (s < num_splits) {
                lse[j] = lse_row[s * a.stride_lse_accum_split];
                if (j < CHUNK) {
                    const auto* src = reinterpret_cast<const Raw*>(
                        part_row + s * a.stride_o_accum_split);
                    CUTE_UNROLL
                    for (int v = 0; v < VPL; ++v) part[j][v] = src[v];
                }
            }
        }
        auto load_chunk = [&](int first) {
            CUTE_UNROLL
            for (int k = 0; k < CHUNK; ++k) {
                const int s = p + (first + k) * P;
                if (s < num_splits) {
                    const auto* src = reinterpret_cast<const Raw*>(
                        part_row + s * a.stride_o_accum_split);
                    CUTE_UNROLL
                    for (int v = 0; v < VPL; ++v) part[k][v] = src[v];
                }
            }
        };
        const float sink = a.attn_sink != nullptr ? a.attn_sink[head] : 0.f;

        float max_lse = -INFINITY;
        CUTE_UNROLL
        for (int j = 0; j < kPerLane; ++j) {
            if (sycl::isinf(lse[j])) lse[j] = -INFINITY;
            max_lse = sycl::max(max_lse, lse[j]);
        }
        CUTE_UNROLL
        for (int m = 1; m < P; m *= 2) {
            max_lse = sycl::max(max_lse,
                                sycl::permute_group_by_xor(sg, max_lse, m));
        }
        float sum_exp = 0.f;
        CUTE_UNROLL
        for (int j = 0; j < kPerLane; ++j) {
            if (lse[j] != -INFINITY) {
                sum_exp += sycl::native::exp(lse[j] - max_lse);
            }
        }
        CUTE_UNROLL
        for (int m = 1; m < P; m *= 2) {
            sum_exp += sycl::permute_group_by_xor(sg, sum_exp, m);
        }
        const float merged_lse = sum_exp > 0.f
            ? max_lse + sycl::native::log(sum_exp) : INFINITY;
        if (valid && lane == 0 && a.lse != nullptr) {
            a.lse[batch * a.stride_lse_b + seq * a.stride_lse_s_q + head] =
                merged_lse;
        }
        const float weight_norm = split_weight_norm_of<true>(
            sum_exp, max_lse, a.attn_sink != nullptr, sink);
        // a partial can be inf: with weight 0 it is skipped, not scaled
        const int used_splits = weight_norm != 0.f ? num_splits : 0;

        float acc[VPL][kVec];
        CUTE_UNROLL
        for (int v = 0; v < VPL; ++v) {
            CUTE_UNROLL
            for (int e = 0; e < kVec; ++e) acc[v][e] = 0.f;
        }
        CUTE_UNROLL
        for (int c = 0; c < kPerLane / CHUNK; ++c) {
            const int first = c * CHUNK;
            if (p + first * P >= used_splits) break;
            if (c > 0) load_chunk(first);
            CUTE_UNROLL
            for (int k = 0; k < CHUNK; ++k) {
                const float ls = lse[first + k];
                if (ls != -INFINITY) {
                    const float w =
                        sycl::native::exp(ls - max_lse) * weight_norm;
                    CUTE_UNROLL
                    for (int v = 0; v < VPL; ++v) {
                        CUTE_UNROLL
                        for (int e = 0; e < kVec / 2; ++e) {
                            // Two bf16 per dword: low half first.
                            const uint32_t pair = part[k][v][e];
                            acc[v][2 * e] += w
                                * sycl::bit_cast<float>(pair << 16);
                            acc[v][2 * e + 1] += w
                                * sycl::bit_cast<float>(pair & 0xffff0000u);
                        }
                    }
                }
            }
        }
        CUTE_UNROLL
        for (int m = 1; m < P; m *= 2) {
            CUTE_UNROLL
            for (int v = 0; v < VPL; ++v) {
                CUTE_UNROLL
                for (int e = 0; e < kVec; ++e) {
                    acc[v][e] += sycl::permute_group_by_xor(sg, acc[v][e], m);
                }
            }
        }
        if (valid && p == 0) {
            auto* dst = reinterpret_cast<Vec*>(
                a.out + batch * a.stride_o_b + seq * a.stride_o_s_q
                + head * a.stride_o_h_q + dim);
            CUTE_UNROLL
            for (int v = 0; v < VPL; ++v) {
                Vec result;
                CUTE_UNROLL
                for (int e = 0; e < kVec; ++e) {
                    result[e] = cutlass::bfloat16_t(acc[v][e]);
                }
                dst[v] = result;
            }
        }
    }

private:
    DecodeReduceArgs a;
};

template <int P, int D, int MaxSplits, int GRF>
sycl::event submit_split_reduce_impl(
        const XPUSparseDecodeAttnFwdParams& params, int groups,
        const std::optional<sycl::event>& dependency) {
    using Kernel = DecodeSplitReduceKernel<P, D, MaxSplits, GRF>;
    DecodeReduceArgs args{
        params.o_accum, params.lse_accum, params.attn_sink, params.out,
        params.lse,
        params.stride_o_accum_b, params.stride_o_accum_split,
        params.stride_o_accum_s_q, params.stride_o_accum_h_q,
        params.stride_lse_accum_b, params.stride_lse_accum_split,
        params.stride_lse_accum_s_q,
        params.stride_o_b, params.stride_o_s_q, params.stride_o_h_q,
        params.stride_lse_b, params.stride_lse_s_q,
        params.s_q, params.h_q, params.num_kv_splits, groups};
    constexpr size_t wg = 64;
    const size_t items = static_cast<size_t>(groups) * P * D;
    const size_t global = (items + wg - 1) / wg * wg;
    auto& queue = params.queue;
    return queue.submit([&](sycl::handler& cgh) {
        if (dependency.has_value()) cgh.depends_on(*dependency);
        cgh.parallel_for<Kernel>(sycl::nd_range<1>(global, wg), Kernel{args});
    });
}

// P = 1 configurations by grid size, for a split bound MaxSplits.
template <int MaxSplits>
sycl::event submit_split_reduce_p1(
        const XPUSparseDecodeAttnFwdParams& params, int groups,
        const std::optional<sycl::event>& dependency) {
    if (groups <= 256) {
        return submit_split_reduce_impl<1, 64, MaxSplits, 256>(
            params, groups, dependency);
    }
    if (groups <= 512) {
        return submit_split_reduce_impl<1, 32, MaxSplits, 256>(
            params, groups, dependency);
    }
    return submit_split_reduce_impl<1, 32, MaxSplits, 0>(
        params, groups, dependency);
}

sycl::event submit_decode_split_reduce(
        const XPUSparseDecodeAttnFwdParams& params,
        const std::optional<sycl::event>& dependency) {
    const int64_t groups64 =
        static_cast<int64_t>(params.b) * params.s_q * params.h_q;
    const int splits = params.num_kv_splits;
    if (params.d_v != 512 || splits > 32 || groups64 > INT32_MAX) {
        return submit_reduce(params, dependency);
    }
    const int groups = static_cast<int>(groups64);
    // Few rows: spread the splits over lanes too (P > 1).
    if (splits > 16 && groups <= 32) {
        return submit_split_reduce_impl<8, 64, 32, 0>(
            params, groups, dependency);
    }
    if (splits > 16 && groups <= 64) {
        return submit_split_reduce_impl<4, 64, 32, 0>(
            params, groups, dependency);
    }
    if (splits >= 8 && groups <= 128) {
        return splits <= 16
            ? submit_split_reduce_impl<2, 64, 16, 256>(params, groups,
                                                       dependency)
            : submit_split_reduce_impl<2, 64, 32, 256>(params, groups,
                                                       dependency);
    }
    if (splits <= 4) return submit_split_reduce_p1<4>(params, groups, dependency);
    if (splits <= 8) return submit_split_reduce_p1<8>(params, groups, dependency);
    if (splits <= 16) {
        return submit_split_reduce_p1<16>(params, groups, dependency);
    }
    return submit_split_reduce_p1<32>(params, groups, dependency);
}
#endif

#if defined(DEEPKLOX_ENABLED_KERNELS_SPARSE_MLA_DECODE)
sycl::event submit_reduce(
        const XPUSparseDecodeAttnFwdParams& params,
        const std::optional<sycl::event>& dependency) {
    const int dv_splits = wide_reduce_dv_splits(
        static_cast<size_t>(params.b) * params.s_q * params.h_q, params.d_v);
    if (dv_splits > 0) {
        return submit_wide_reduce<DecodeReduceAdapter, kMaxNumKvSplits>(
            params, dv_splits, dependency);
    }
    if (params.num_kv_splits <= 32) {
        return submit_reduce_impl<DecodeReduceAdapter, 32>(params, dependency);
    }
    if (params.num_kv_splits <= 64) {
        return submit_reduce_impl<DecodeReduceAdapter, 64>(params, dependency);
    }
    if (params.num_kv_splits <= 96) {
        return submit_reduce_impl<DecodeReduceAdapter, 96>(params, dependency);
    }
    return submit_reduce_impl<DecodeReduceAdapter, 128>(params, dependency);
}
#endif

#if defined(DEEPKLOX_ENABLED_KERNELS_SPARSE_MLA_PREFILL)
sycl::event submit_reduce(
        const XPUSparseAttnFwdParams& params,
        const std::optional<sycl::event>& dependency) {
    // The barrier-free reducer serves few splits from this many output rows;
    // DEEPKLOX_SPARSE_PREFILL_LEAN_REDUCE=0 disables it.
    constexpr int64_t kLeanReduceMinRows = 512;
    static const bool lean_reduce = [] {
        const char* e = std::getenv("DEEPKLOX_SPARSE_PREFILL_LEAN_REDUCE");
        return e == nullptr || e[0] != '0';
    }();
    if (lean_reduce && params.num_kv_splits <= kLeanReduceMaxSplits
            && static_cast<int64_t>(params.s_q) * params.h_q
                >= kLeanReduceMinRows) {
        return submit_lean_reduce<PrefillReduceAdapter, 16>(
            params, dependency);
    }
    if (params.num_kv_splits <= 32) {
        return submit_reduce_impl<PrefillReduceAdapter, 32>(params, dependency);
    }
    return submit_reduce_impl<PrefillReduceAdapter, 64>(params, dependency);
}
#endif

} // namespace FLASH_NAMESPACE::sparse_mla_splitkv
