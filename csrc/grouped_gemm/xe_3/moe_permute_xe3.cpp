/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#include "namespace_config.h"
#include "../../register_policy.h"
#include "../../sycl_launch.h"
#include "../../utils.h"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/moe_scale_layout.hpp"

#include <sycl/sycl.hpp>
#include <ATen/ATen.h>
#include <ATen/core/Tensor.h>
#include <ATen/MemoryOverlap.h>

#include <torch/extension.h>
#include <c10/xpu/XPUStream.h>
#include <c10/core/DeviceGuard.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

// moe_permute / moe_unpermute: the token <-> expert-grouped row permutation
// around the Xe3 moe_gemm, for the vLLM modular MoE path.
//
// moe_permute, three launches, no host sync:
//   1. RankKernel: one 256-route block per work-group. Each valid route gets
//      its rank among the same-expert routes of its block (in route order, a
//      sub-group shuffle compare, no atomics), and the block's per-expert
//      counts go to block_offsets[e][b].
//   2. ScanKernel: one work-group. Per expert, an in-place exclusive scan of
//      block_offsets[e][*] (sum = m_counts[e]); then an exclusive scan of
//      m_counts into expert_start[0..E].
//   3. GatherKernel: one work-group per route. dest = expert_start[e] +
//      block_offsets[e][b] + rank; writes inv_permuted_idx / permuted_idx
//      (-1 for rows in [sum(m_counts), T * topk); entries at or past
//      T * topk are never written) and copies the row (and its per-token
//      a_scale) as raw bytes.
// With expert_scale_desc, the scan also writes the descriptor (row 0: the
// expert starts, row 1: the exclusive scan of ScaleABlock::elems(m_counts), in
// scale elements) and the gather writes a_scale in moe_gemm's padded A-scale
// surface: (row, k) of expert e at pad_start[e] + k * ld_e + local_row, ld_e =
// round_up(m_e, kScaleAlignA), each expert's block 64-byte aligned. A 1-D E8M0
// a_scale (per-token fp8) is written kTensorScaleK times per row. The
// work-group of an expert's last row zeroes that expert's padding.
// Rows of one expert keep route order (token * topk + slot), so the layout is
// deterministic; the public contract still leaves the order unspecified.
//
// moe_unpermute: one work-group per token, out[t] = sum over slots of
// topk_weights[t, s] * permuted[inv[t, s]], fp32 accumulate, -1 skipped;
// 16-byte vector loads when the row size and alignment allow, else a scalar
// path (odd H, top-K > 16).

namespace FLASH_NAMESPACE {

namespace {

constexpr int kSubGroupSize = 32;

// maximum_registers<192> requires DPC++ 2026.4; older compilers use 128.
// Keep this per-kernel: binary-wide register flags also affect moe_gemm.
#if defined(__INTEL_LLVM_COMPILER) && __INTEL_LLVM_COMPILER >= 20260400
constexpr int kPermuteGrf = 192;
#else
constexpr int kPermuteGrf = 128;
#endif

// Override the library-wide large-GRF mode, which halves resident threads.
inline auto permute_props() {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<kSubGroupSize>,
        DEEPKLOX_GRF_PROP(kPermuteGrf)};
}

constexpr int kRankWgSize = 256;  // routes per rank block
constexpr int kRankSubGroups = kRankWgSize / kSubGroupSize;
constexpr int kScanWgSize = 1024;
constexpr int kCopyMaxWgSize = 256;
constexpr int kUnroll = 8;  // columns in flight per work-item in unpermute

// Kernel names: per index type x copy unit (the scan: per descriptor choice only).
template <typename TId, typename TUnit>
class PermuteRankKernel;
template <bool kDesc>
class PermuteScanKernel;
template <typename TId, typename TUnit, typename TScale>
class PermuteGatherKernel;
template <typename T, typename TW>
class UnpermuteKernel;
template <typename T, typename TW>
class UnpermuteVecKernel;

constexpr int kVecBytes = 16;     // per-lane load in the vector unpermute
constexpr int kMaxVecTopk = 16;   // routes held in registers per token

// Raw-bits view of an element, so 16-byte vectors of bf16 / fp16 load as
// integers (sycl::vec takes no c10 types) and convert in registers.
template <typename T> struct ElemBits;
template <> struct ElemBits<c10::BFloat16> {
    using type = uint16_t;
    static float to_float(uint16_t b) {
        return sycl::bit_cast<float>(static_cast<uint32_t>(b) << 16);
    }
    static uint16_t from_float(float f) { return c10::BFloat16(f).x; }
};
template <> struct ElemBits<c10::Half> {
    using type = uint16_t;
    static float to_float(uint16_t b) {
        return static_cast<float>(sycl::bit_cast<sycl::half>(b));
    }
    static uint16_t from_float(float f) {
        return sycl::bit_cast<uint16_t>(static_cast<sycl::half>(f));
    }
};
template <> struct ElemBits<float> {
    using type = uint32_t;
    static float to_float(uint32_t b) { return sycl::bit_cast<float>(b); }
    static uint32_t from_float(float f) { return sycl::bit_cast<uint32_t>(f); }
};

// Global expert id -> local expert, or -1 for a route that is not ours.
template <typename TId>
inline int local_expert(
    const TId* topk_ids, const int32_t* expert_map, int64_t route,
    int num_experts, int num_local_experts) {
    const int64_t g = static_cast<int64_t>(topk_ids[route]);
    if (g < 0 || g >= num_experts) return -1;
    const int e = expert_map ? expert_map[g] : static_cast<int>(g);
    return (e >= 0 && e < num_local_experts) ? e : -1;
}

inline int64_t ceil_div(int64_t a, int64_t b) { return (a + b - 1) / b; }

// `hidden_states` is the one tensor here allowed to be row-strided (only its
// inner stride is required to be 1), and ATen's own at::assert_no_overlap
// gives up on any non-dense tensor: at::get_overlap_status returns TooHard
// for it regardless of whether the two tensors actually overlap, and
// TooHard passes the check silently. Fall back to a stride-aware conservative
// byte-range check for exactly that case, so a row-strided input or output
// can't slip an aliasing mistake past validation. It may reject some
// disjoint-but-interleaved layouts a full index-level check would allow, but
// it never misses a real overlap, and still accepts disjoint row-strided
// views (e.g. two slices of the same contiguous buffer).
inline void assert_no_overlap_conservative(const at::Tensor& a, const at::Tensor& b) {
    const auto status = at::get_overlap_status(a, b);
    if (status != at::MemOverlapStatus::TooHard) {
        at::assert_no_overlap(a, b);  // exact check; same error text as below
        return;
    }
    if (a.numel() == 0 || b.numel() == 0) return;
    if (!a.storage().is_alias_of(b.storage())) return;
    const auto byte_span = [](const at::Tensor& t) {
        const char* base = reinterpret_cast<const char*>(t.data_ptr());
        int64_t lo = 0, hi = 0;
        for (int64_t d = 0; d < t.dim(); ++d) {
            if (t.size(d) <= 1) continue;
            const int64_t extent = (t.size(d) - 1) * t.stride(d) * t.element_size();
            if (extent < 0) lo += extent; else hi += extent;
        }
        return std::make_pair(base + lo, base + hi + t.element_size());
    };
    const auto [a_lo, a_hi] = byte_span(a);
    const auto [b_lo, b_hi] = byte_span(b);
    TORCH_CHECK(a_hi <= b_lo || b_hi <= a_lo,
        "unsupported operation: some elements of the input tensor and "
        "the written-to tensor refer to a single memory location. "
        "Please clone() the tensor before performing the operation.");
}

// The padded-surface block of a per-token a_scale [M] or [M, scale_k]: scale_k entries per
// row; a 1-D E8M0 a_scale is the per-token fp8 scale, kTensorScaleK copies per row.
inline deepklox::moe::ScaleABlock a_scale_block(const at::Tensor& a_scale) {
    const bool tensor = a_scale.scalar_type() == at::ScalarType::Float8_e8m0fnu &&
                        a_scale.dim() == 1;
    const int64_t sks = tensor ? deepklox::moe::kTensorScaleK
                               : (a_scale.dim() == 2 ? a_scale.size(1) : 1);
    TORCH_CHECK(sks < INT32_MAX, "the a_scale's scale_k must fit int32");
    return {static_cast<int>(sks), static_cast<int>(a_scale.element_size())};
}

// One kScanWgSize work-group: exclusive scans of counts[0..E), each ending with its total,
// into expert_start [E + 1] (if not null) and, with kDesc, desc [2, E + 1] (row 0 the expert
// starts, row 1 each expert's first element of the a_block surface).
template <bool kDesc>
inline void scan_expert_starts(sycl::nd_item<1> item, const int32_t* counts, int E,
                               int32_t* expert_start, int32_t* desc,
                               deepklox::moe::ScaleABlock a_block) {
    const auto wg = item.get_group();
    const int lid = static_cast<int>(item.get_local_id(0));
    int32_t carry = 0;
    [[maybe_unused]] int32_t pad_carry = 0;
    for (int c = 0; c < E; c += kScanWgSize) {
        const int i = c + lid;
        const int32_t v = i < E ? counts[i] : 0;
        if constexpr (kDesc) {
            // Both sums in one scan: counts low, padded sizes high; each
            // total fits 32 bits, so the low half never carries.
            const uint64_t pv = (static_cast<uint64_t>(a_block.elems(v)) << 32) |
                                static_cast<uint32_t>(v);
            const uint64_t ex = sycl::exclusive_scan_over_group(wg, pv, sycl::plus<uint64_t>());
            const uint64_t tot = sycl::group_broadcast(wg, ex + pv, kScanWgSize - 1);
            if (i < E) {
                const int32_t start = carry + static_cast<int32_t>(static_cast<uint32_t>(ex));
                if (expert_start) expert_start[i] = start;
                desc[i] = start;
                desc[E + 1 + i] = pad_carry + static_cast<int32_t>(ex >> 32);
            }
            carry += static_cast<int32_t>(static_cast<uint32_t>(tot));
            pad_carry += static_cast<int32_t>(tot >> 32);
            continue;
        }
        const int32_t ex = sycl::exclusive_scan_over_group(wg, v, sycl::plus<int32_t>());
        if (i < E && expert_start) expert_start[i] = carry + ex;
        carry += sycl::reduce_over_group(wg, v, sycl::plus<int32_t>());
    }
    if (lid == 0) {
        if (expert_start) expert_start[E] = carry;
        if constexpr (kDesc) {
            desc[E] = carry;
            desc[2 * E + 1] = pad_carry;
        }
    }
}

// Per expert: the block offsets, m_counts and expert starts; with kDesc also the
// descriptor (row 1: the exclusive scan of a_block.elems(m_counts)).
template <bool kDesc>
struct ScanKernel {
    int32_t* counts;
    int32_t* block_offsets;
    int32_t* expert_start;
    int32_t* desc;  // [2, E + 1], read only with kDesc
    deepklox::moe::ScaleABlock a_block;
    int64_t num_blocks;
    int E;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return permute_props();
    }

    [[intel::kernel_args_restrict]] void operator()(sycl::nd_item<1> item) const {
        const auto sg = item.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_id()[0]);
        const int sgi = static_cast<int>(sg.get_group_id()[0]);
        constexpr int kSubGroups = kScanWgSize / kSubGroupSize;

        for (int e = sgi; e < E; e += kSubGroups) {
            int32_t* row = block_offsets + static_cast<int64_t>(e) * num_blocks;
            int32_t carry = 0;
            for (int64_t c = 0; c < num_blocks; c += kSubGroupSize) {
                const int64_t i = c + lane;
                const int32_t v = i < num_blocks ? row[i] : 0;
                const int32_t ex = sycl::exclusive_scan_over_group(
                    sg, v, sycl::plus<int32_t>());
                if (i < num_blocks) row[i] = carry + ex;
                carry += sycl::reduce_over_group(sg, v, sycl::plus<int32_t>());
            }
            if (lane == 0) counts[e] = carry;
        }
        sycl::group_barrier(item.get_group());
        scan_expert_starts<kDesc>(item, counts, E, expert_start, desc, a_block);
    }
};

// One work-group per route: the indices, the row and, unless TScale is void,
// the route's scales: one row per row, or into the padded A-scale surface when
// pad_start is set. TScale is an unsigned type of the scale's size.
template <typename TId, typename TUnit, typename TScale>
struct GatherKernel {
    const TId* ids;
    const int32_t* expert_map_ptr;
    const int32_t* block_offsets;
    const int32_t* expert_start;
    int32_t* inv;
    int32_t* perm;
    const char* src;
    char* dst;
    const char* scale_src;
    char* scale_dst;
    const int32_t* pad_start;  // desc row 1, or null: scales one row per row
    int64_t num_blocks;
    int64_t row_units;
    int64_t src_stride;
    int64_t scale_k;
    int64_t scale_k_out;
    int num_experts;
    int E;
    int topk;
    int wg_size;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return permute_props();
    }

    [[intel::kernel_args_restrict]] void operator()(sycl::nd_item<1> item) const {
        const auto wg = item.get_group();
        const int lid = static_cast<int>(item.get_local_id(0));
        const int64_t route = item.get_group(0);

        // Every lane reads the same few words (one cache line each), so no
        // broadcast is needed.
        if (lid == 0 && route >= expert_start[E]) perm[route] = -1;
        const int32_t e = local_expert(ids, expert_map_ptr, route, num_experts, E);
        if (e < 0) return;  // inv[route] is already -1
        const int32_t start = expert_start[e];
        const int32_t dest = start +
            block_offsets[static_cast<int64_t>(e) * num_blocks + route / kRankWgSize] +
            inv[route];
        sycl::group_barrier(wg);  // every lane has read inv[route] before lane 0 overwrites it
        if (lid == 0) {
            inv[route] = dest;
            perm[dest] = static_cast<int32_t>(route);
        }

        const int64_t token = route / topk;
        const TUnit* s = reinterpret_cast<const TUnit*>(src) + token * src_stride;
        TUnit* d = reinterpret_cast<TUnit*>(dst) + static_cast<int64_t>(dest) * row_units;
        for (int64_t i = lid; i < row_units; i += wg_size) d[i] = s[i];
        if constexpr (!std::is_void_v<TScale>) {
            const TScale* ss = reinterpret_cast<const TScale*>(scale_src) + token * scale_k;
            TScale* sd = reinterpret_cast<TScale*>(scale_dst);
            if (!pad_start) {
                sd += static_cast<int64_t>(dest) * scale_k;
                for (int64_t i = lid; i < scale_k; i += wg_size) sd[i] = ss[i];
                return;
            }
            // scale_k == 1 with scale_k_out > 1: kTensorScaleK copies of one scale.
            const bool dup = scale_k == 1;
            deepklox::moe::write_scale_a_row(
                sd + pad_start[e], dest - start, expert_start[e + 1] - start,
                pad_start[e + 1] - pad_start[e], static_cast<int>(scale_k_out),
                [&](long long k) { return ss[dup ? 0 : k]; }, lid, wg_size);
        }
    }
};

}  // namespace

int64_t moe_permute_workspace_size(
    int64_t max_routes, int64_t num_local_experts) {
    // block_offsets [E][num_blocks] + expert_start [E + 1], int32.
    const int64_t num_blocks = ceil_div(std::max<int64_t>(max_routes, 1), kRankWgSize);
    return num_local_experts * num_blocks + num_local_experts + 1;
}

template <typename TId, typename TUnit>
static void moe_permute_impl(
    const at::Tensor& hidden_states,
    const at::Tensor& topk_ids,
    const int32_t* expert_map_ptr,
    const c10::optional<at::Tensor>& a_scale,
    int num_experts,
    int num_local_experts,
    at::Tensor& permuted_hidden_states,
    const c10::optional<at::Tensor>& permuted_a_scale,
    at::Tensor& m_counts,
    at::Tensor& inv_permuted_idx,
    at::Tensor& permuted_idx,
    at::Tensor& workspace,
    int32_t* desc,
    deepklox::moe::ScaleABlock a_block) {

    auto& queue = c10::xpu::getCurrentXPUStream().queue();

    const int topk = static_cast<int>(topk_ids.size(1));
    const int64_t routes = topk_ids.numel();
    const int64_t num_blocks = ceil_div(routes, kRankWgSize);
    const int E = num_local_experts;

    const TId* ids = topk_ids.const_data_ptr<TId>();
    int32_t* counts = m_counts.data_ptr<int32_t>();
    int32_t* inv = inv_permuted_idx.data_ptr<int32_t>();
    int32_t* perm = permuted_idx.data_ptr<int32_t>();
    int32_t* block_offsets = workspace.data_ptr<int32_t>();
    int32_t* expert_start = block_offsets + static_cast<int64_t>(E) * num_blocks;

    // The three launches go to the stream's in-order queue, so each starts
    // after the previous one ends without an event between them.

    // 1. In-block stable ranks (parked in inv) and per-block expert counts.
    struct RankKernel {
        const TId* ids;
        const int32_t* expert_map_ptr;
        int32_t* inv;
        int32_t* block_offsets;
        int64_t routes;
        int64_t num_blocks;
        int num_experts;
        int E;

        auto get(sycl::ext::oneapi::experimental::properties_tag) const {
            return sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::sub_group_size<kSubGroupSize>,
                DEEPKLOX_GRF_PROP(kPermuteGrf),
                sycl::ext::oneapi::experimental::work_group_scratch_size(
                    static_cast<size_t>(kRankSubGroups) * E * sizeof(int32_t))};
        }

        [[intel::kernel_args_restrict]] void operator()(sycl::nd_item<1> item) const {
            int32_t* table = deepklox::scratch_ptr<int32_t>();
            const auto sg = item.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_id()[0]);
            const int sgi = static_cast<int>(sg.get_group_id()[0]);
            const int lid = static_cast<int>(item.get_local_id(0));
            const int64_t b = item.get_group(0);
            const int64_t route = b * kRankWgSize + lid;

            for (int i = lid; i < kRankSubGroups * E; i += kRankWgSize) {
                table[i] = 0;
            }

            const int e = route < routes
                ? local_expert(ids, expert_map_ptr, route, num_experts, E)
                : -1;

            // Rank among earlier lanes of the same expert; the last lane
            // of each expert in the sub-group holds the sub-group count.
            int rank = 0;
            bool last = true;
            for (int j = 0; j < kSubGroupSize; ++j) {
                const int ej = sycl::select_from_group(sg, e, j);
                if (ej == e) {
                    if (j < lane) ++rank;
                    if (j > lane) last = false;
                }
            }
            sycl::group_barrier(item.get_group());
            if (e >= 0 && last) table[sgi * E + e] = rank + 1;
            sycl::group_barrier(item.get_group());

            if (e >= 0) {
                for (int s = 0; s < sgi; ++s) rank += table[s * E + e];
                inv[route] = rank;
            } else if (route < routes) {
                inv[route] = -1;
            }
            for (int x = lid; x < E; x += kRankWgSize) {
                int32_t c = 0;
                for (int s = 0; s < kRankSubGroups; ++s) c += table[s * E + x];
                block_offsets[static_cast<int64_t>(x) * num_blocks + b] = c;
            }
        }
    };
    deepklox::nd_launch<PermuteRankKernel<TId, TUnit>>(
        queue,
        sycl::nd_range<1>(
            sycl::range<1>(num_blocks * kRankWgSize), sycl::range<1>(kRankWgSize)),
        RankKernel{ids, expert_map_ptr, inv, block_offsets, routes, num_blocks,
                   num_experts, E});

    // 2. Block offsets per expert, m_counts, expert starts.
    auto scan = [&](auto with_desc) {
        constexpr bool kDesc = decltype(with_desc)::value;
        deepklox::nd_launch<PermuteScanKernel<kDesc>>(
            queue,
            sycl::nd_range<1>(sycl::range<1>(kScanWgSize), sycl::range<1>(kScanWgSize)),
            ScanKernel<kDesc>{counts, block_offsets, expert_start, desc, a_block, num_blocks, E});
    };
    // Only the padded A-scale surface needs the descriptor; without it, no descriptor code.
    if (desc) scan(std::true_type{}); else scan(std::false_type{});

    // 3. Indices + row copy, one work-group per route.
    const char* src = static_cast<const char*>(hidden_states.const_data_ptr());
    char* dst = static_cast<char*>(permuted_hidden_states.data_ptr());
    const int64_t row_units =
        hidden_states.size(1) * hidden_states.element_size() / sizeof(TUnit);
    const int64_t src_stride = hidden_states.stride(0) * hidden_states.element_size() / sizeof(TUnit);

    const char* scale_src = nullptr;
    char* scale_dst = nullptr;
    int64_t scale_k = 0;      // per input row
    int64_t scale_k_out = 0;  // per output row: scale_k, or kTensorScaleK for a duplicated scale
    int scale_bytes = 0;
    if (a_scale.has_value() && permuted_a_scale.has_value()) {
        scale_src = static_cast<const char*>(a_scale->const_data_ptr());
        scale_dst = static_cast<char*>(permuted_a_scale->data_ptr());
        scale_k = a_scale->dim() == 2 ? a_scale->size(1) : 1;
        scale_k_out = desc ? a_block.scale_k : scale_k;
        scale_bytes = static_cast<int>(a_scale->element_size());
    }

    // H = 0 still writes the indices: at least one sub-group per route.
    const int wg_size = static_cast<int>(std::min<int64_t>(
        kCopyMaxWgSize,
        ceil_div(std::max<int64_t>({row_units, scale_k_out, 1}), kSubGroupSize) * kSubGroupSize));

    auto gather = [&](auto* scale_type) {
        using TScale = std::remove_pointer_t<decltype(scale_type)>;
        deepklox::nd_launch<PermuteGatherKernel<TId, TUnit, TScale>>(
            queue,
            sycl::nd_range<1>(sycl::range<1>(routes * wg_size), sycl::range<1>(wg_size)),
            GatherKernel<TId, TUnit, TScale>{
                ids, expert_map_ptr, block_offsets, expert_start, inv, perm, src, dst,
                scale_src, scale_dst, desc ? desc + E + 1 : nullptr, num_blocks, row_units,
                src_stride, scale_k, scale_k_out, num_experts, E, topk, wg_size});
    };
    // The scale's size picks the kernel; no scales: no scale code.
    switch (scale_bytes) {
    case 0: gather(static_cast<void*>(nullptr)); break;
    case 4: gather(static_cast<uint32_t*>(nullptr)); break;
    case 2: gather(static_cast<uint16_t*>(nullptr)); break;
    default: gather(static_cast<uint8_t*>(nullptr)); break;
    }
}

void moe_permute(
    const at::Tensor& hidden_states,
    const at::Tensor& topk_ids,
    const c10::optional<at::Tensor>& expert_map,
    const c10::optional<at::Tensor>& a_scale,
    int64_t num_experts,
    int64_t num_local_experts,
    at::Tensor& permuted_hidden_states,
    const c10::optional<at::Tensor>& permuted_a_scale,
    at::Tensor& m_counts,
    at::Tensor& inv_permuted_idx,
    at::Tensor& permuted_idx,
    at::Tensor& workspace,
    const c10::optional<at::Tensor>& expert_scale_desc) {

    at::DeviceGuard guard(hidden_states.device());
    TORCH_CHECK(hidden_states.is_xpu(), "moe_permute: hidden_states must be on XPU");
    TORCH_CHECK(is_xe3p_arch(), "moe_permute: requires an Xe3P device");
    const auto on_dev = [&](const at::Tensor& t) { return t.device() == hidden_states.device(); };
    TORCH_CHECK(on_dev(topk_ids) && on_dev(m_counts) && on_dev(permuted_hidden_states) &&
                    on_dev(inv_permuted_idx) && on_dev(permuted_idx) && on_dev(workspace),
                "moe_permute: every tensor must be on hidden_states' device");
    TORCH_CHECK(hidden_states.dim() == 2 && hidden_states.stride(1) == 1,
                "hidden_states must be 2-D [T, H] with contiguous rows");
    TORCH_CHECK(topk_ids.dim() == 2 && topk_ids.is_contiguous(),
                "topk_ids must be contiguous 2-D [T, topk]");
    TORCH_CHECK(topk_ids.size(0) == hidden_states.size(0),
                "topk_ids token count must match hidden_states");
    TORCH_CHECK(topk_ids.scalar_type() == at::ScalarType::Int ||
                    topk_ids.scalar_type() == at::ScalarType::Long,
                "topk_ids must be int32 or int64");
    TORCH_CHECK(num_experts > 0 && num_local_experts > 0 &&
                    num_local_experts <= num_experts,
                "need 0 < num_local_experts <= num_experts");
    TORCH_CHECK(num_experts <= INT32_MAX, "moe_permute: num_experts must fit int32");

    const int64_t routes = topk_ids.numel();
    TORCH_CHECK(routes < INT32_MAX, "moe_permute: T * topk must fit int32");
    TORCH_CHECK(m_counts.scalar_type() == at::ScalarType::Int && m_counts.is_contiguous() &&
                    m_counts.numel() == num_local_experts,
                "m_counts must be contiguous int32 [num_local_experts]");
    TORCH_CHECK(inv_permuted_idx.scalar_type() == at::ScalarType::Int &&
                    inv_permuted_idx.is_contiguous() && inv_permuted_idx.numel() == routes,
                "inv_permuted_idx must be contiguous int32 [T, topk]");
    TORCH_CHECK(permuted_idx.scalar_type() == at::ScalarType::Int &&
                    permuted_idx.is_contiguous() && permuted_idx.numel() >= routes,
                "permuted_idx must be contiguous int32 [>= T * topk]");
    TORCH_CHECK(permuted_hidden_states.is_contiguous() &&
                    permuted_hidden_states.dim() == 2 &&
                    permuted_hidden_states.size(0) >= routes &&
                    permuted_hidden_states.size(1) == hidden_states.size(1) &&
                    permuted_hidden_states.scalar_type() == hidden_states.scalar_type(),
                "permuted_hidden_states must be contiguous [>= T * topk, H] of hidden_states' dtype");
    TORCH_CHECK(workspace.scalar_type() == at::ScalarType::Int && workspace.is_contiguous() &&
                    workspace.numel() >= moe_permute_workspace_size(routes, num_local_experts),
                "workspace too small: need moe_permute_workspace_size(T * topk, E) int32");

    const int32_t* expert_map_ptr = nullptr;
    if (expert_map.has_value()) {
        TORCH_CHECK(on_dev(*expert_map) && expert_map->is_contiguous() &&
                        expert_map->scalar_type() == at::ScalarType::Int &&
                        expert_map->numel() == num_experts,
                    "expert_map must be contiguous int32 [num_experts] on hidden_states' device");
        expert_map_ptr = expert_map->const_data_ptr<int32_t>();
    }
    // With the descriptor, permuted_a_scale is moe_gemm's padded A-scale
    // surface (ScaleABlock per expert), sized for the most padding the counts
    // can need. fp32 / fp16 / E8M0 scales are copied as bytes; a 1-D E8M0
    // a_scale is the per-token fp8 scale, kTensorScaleK copies per row.
    int32_t* desc_ptr = nullptr;
    deepklox::moe::ScaleABlock a_block{};
    if (expert_scale_desc.has_value()) {
        TORCH_CHECK(a_scale.has_value(), "expert_scale_desc needs a per-token a_scale");
        TORCH_CHECK(on_dev(*expert_scale_desc) && expert_scale_desc->is_contiguous() &&
                        expert_scale_desc->scalar_type() == at::ScalarType::Int &&
                        expert_scale_desc->dim() == 2 && expert_scale_desc->size(0) == 2 &&
                        expert_scale_desc->size(1) == num_local_experts + 1,
                    "expert_scale_desc must be contiguous int32 [2, num_local_experts + 1]");
        desc_ptr = expert_scale_desc->data_ptr<int32_t>();
    }
    if (a_scale.has_value()) {
        TORCH_CHECK(permuted_a_scale.has_value(), "a_scale needs permuted_a_scale");
        const auto st = a_scale->scalar_type();
        TORCH_CHECK(on_dev(*a_scale) && a_scale->is_contiguous() &&
                        (st == at::ScalarType::Float || st == at::ScalarType::Half ||
                         st == at::ScalarType::Float8_e8m0fnu) &&
                        (a_scale->dim() == 1 || a_scale->dim() == 2) &&
                        a_scale->size(0) == hidden_states.size(0),
                    "a_scale must be contiguous fp32, fp16 or float8_e8m0fnu [T] or [T, scale_k]");
        const int64_t scale_k = a_scale->dim() == 2 ? a_scale->size(1) : 1;
        int64_t need = routes * scale_k;
        if (desc_ptr) {
            a_block = a_scale_block(*a_scale);
            need = a_block.max_elems<int64_t>(routes, num_local_experts);
            TORCH_CHECK(need < INT32_MAX,
                        "moe_permute: the padded A-scale surface (", need,
                        " elements) must fit int32");
        }
        TORCH_CHECK(on_dev(*permuted_a_scale) && permuted_a_scale->is_contiguous() &&
                        permuted_a_scale->scalar_type() == st &&
                        permuted_a_scale->numel() >= need,
                    "permuted_a_scale must be contiguous, of a_scale's dtype, with at least ",
                    need, " elements (", desc_ptr ? "padded surface" : "T * topk rows",
                    " of scale_k=", scale_k, ")");
    }

    // No two write targets may alias each other, and none may alias a read
    // still needed while the kernels run: a caller aliasing mistake (e.g.
    // passing a workspace's own buffer as a second argument, or two views
    // of one allocation) would otherwise let one work-group corrupt data
    // another still writes or reads.
    {
        const at::Tensor* writes[] = {
            &permuted_hidden_states, &m_counts, &inv_permuted_idx, &permuted_idx,
            &workspace,
            a_scale.has_value() ? &*permuted_a_scale : nullptr,
            desc_ptr ? &*expert_scale_desc : nullptr};
        const at::Tensor* reads[] = {
            &hidden_states, &topk_ids,
            expert_map.has_value() ? &*expert_map : nullptr,
            a_scale.has_value() ? &*a_scale : nullptr};
        constexpr int kWrites = sizeof(writes) / sizeof(writes[0]);
        constexpr int kReads = sizeof(reads) / sizeof(reads[0]);
        for (int i = 0; i < kWrites; ++i) {
            if (!writes[i]) continue;
            for (int j = 0; j < kReads; ++j) {
                if (reads[j]) assert_no_overlap_conservative(*writes[i], *reads[j]);
            }
            for (int j = i + 1; j < kWrites; ++j) {
                if (writes[j]) assert_no_overlap_conservative(*writes[i], *writes[j]);
            }
        }
    }

    // Local memory for the rank block: kRankSubGroups ints per local expert.
    const auto& dev = c10::xpu::getCurrentXPUStream().queue().get_device();
    TORCH_CHECK(static_cast<int64_t>(kRankSubGroups) * num_local_experts * sizeof(int32_t) <=
                    dev.get_info<sycl::info::device::local_mem_size>(),
                "moe_permute: num_local_experts too large for local memory");

    if (routes == 0) {
        m_counts.zero_();
        if (desc_ptr) expert_scale_desc->zero_();
        return;
    }

    const int64_t row_bytes = hidden_states.size(1) * hidden_states.element_size();
    const int64_t stride_bytes = hidden_states.stride(0) * hidden_states.element_size();
    const auto aligned = [&](int64_t a) {
        return row_bytes % a == 0 && stride_bytes % a == 0 &&
               reinterpret_cast<uintptr_t>(hidden_states.const_data_ptr()) % a == 0 &&
               reinterpret_cast<uintptr_t>(permuted_hidden_states.data_ptr()) % a == 0;
    };

    using U16 = sycl::vec<uint32_t, 4>;
    const bool ids64 = topk_ids.scalar_type() == at::ScalarType::Long;
    const int E = static_cast<int>(num_local_experts);
    const int NE = static_cast<int>(num_experts);
#define MOE_PERMUTE_CALL(TID, TUNIT)                                            \
    moe_permute_impl<TID, TUNIT>(hidden_states, topk_ids, expert_map_ptr,       \
                                 a_scale, NE, E, permuted_hidden_states,        \
                                 permuted_a_scale, m_counts, inv_permuted_idx,  \
                                 permuted_idx, workspace, desc_ptr, a_block)
    if (aligned(16)) {
        if (ids64) MOE_PERMUTE_CALL(int64_t, U16); else MOE_PERMUTE_CALL(int32_t, U16);
    } else if (aligned(4)) {
        if (ids64) MOE_PERMUTE_CALL(int64_t, uint32_t); else MOE_PERMUTE_CALL(int32_t, uint32_t);
    } else {
        if (ids64) MOE_PERMUTE_CALL(int64_t, uint8_t); else MOE_PERMUTE_CALL(int32_t, uint8_t);
    }
#undef MOE_PERMUTE_CALL
}

namespace {

class ScaleDescKernel;

// One work-item per element j < desc[1][E] of the padded surface: finds j's expert block in
// desc row 1, then writes the row's scale at (k, r) = (off / ld, off % ld), or zero in the padding.
template <typename TScale>
struct PackAScalesKernel {
    const TScale* src;
    TScale* dst;
    const int32_t* desc;
    int64_t scale_k;  // per input row
    int scale_k_out;  // per surface row: scale_k, or kTensorScaleK for a duplicated scale
    int E;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return permute_props();
    }

    [[intel::kernel_args_restrict]] void operator()(sycl::nd_item<1> item) const {
        const int32_t j = static_cast<int32_t>(item.get_global_id(0));
        const int32_t* pad_start = desc + E + 1;
        if (j >= pad_start[E]) return;
        int lo = 0, hi = E;  // pad_start[lo] <= j < pad_start[hi]
        while (hi - lo > 1) {
            const int mid = (lo + hi) / 2;
            if (pad_start[mid] <= j) lo = mid; else hi = mid;
        }
        const int32_t rows_e = desc[lo + 1] - desc[lo];
        const int32_t ld = deepklox::moe::ScaleABlock::rows(rows_e);
        const int32_t off = j - pad_start[lo];
        const int32_t k = off / ld;
        const int32_t r = off - k * ld;
        TScale value = TScale(0);
        if (k < scale_k_out && r < rows_e) {
            value = src[static_cast<int64_t>(desc[lo] + r) * scale_k + (scale_k == 1 ? 0 : k)];
        }
        dst[j] = value;
    }
};

void check_scale_desc(const at::Tensor& desc, const at::Tensor& m_counts) {
    TORCH_CHECK(desc.device() == m_counts.device() && desc.is_contiguous() &&
                    desc.scalar_type() == at::ScalarType::Int && desc.dim() == 2 &&
                    desc.size(0) == 2 && desc.size(1) == m_counts.numel() + 1,
                "expert_scale_desc must be contiguous int32 [2, num_experts + 1] on "
                "m_counts' device");
    assert_no_overlap_conservative(desc, m_counts);
}

void launch_scale_desc(const at::Tensor& m_counts, at::Tensor& desc,
                       deepklox::moe::ScaleABlock a_block) {
    struct Kernel {
        const int32_t* counts;
        int32_t* desc;
        deepklox::moe::ScaleABlock a_block;
        int E;

        auto get(sycl::ext::oneapi::experimental::properties_tag) const {
            return permute_props();
        }

        [[intel::kernel_args_restrict]] void operator()(sycl::nd_item<1> item) const {
            scan_expert_starts<true>(item, counts, E, nullptr, desc, a_block);
        }
    };
    deepklox::nd_launch<ScaleDescKernel>(
        c10::xpu::getCurrentXPUStream().queue(),
        sycl::nd_range<1>(sycl::range<1>(kScanWgSize), sycl::range<1>(kScanWgSize)),
        Kernel{m_counts.const_data_ptr<int32_t>(), desc.data_ptr<int32_t>(), a_block,
               static_cast<int>(m_counts.numel())});
}

// Checks m_counts and that the surface of total_rows rows over its experts fits int32.
void check_scale_counts(const at::Tensor& m_counts, int64_t total_rows,
                        deepklox::moe::ScaleABlock a_block) {
    TORCH_CHECK(m_counts.is_xpu() && m_counts.scalar_type() == at::ScalarType::Int &&
                    m_counts.is_contiguous() && m_counts.dim() == 1 && m_counts.numel() > 0 &&
                    m_counts.numel() < INT32_MAX,
                "m_counts must be contiguous int32 [num_experts] on XPU, num_experts > 0");
    TORCH_CHECK(total_rows >= 0 && total_rows < INT32_MAX,
                "the scale rows must fit int32, got ", total_rows);
    const int64_t elems = a_block.max_elems<int64_t>(total_rows, m_counts.numel());
    TORCH_CHECK(elems < INT32_MAX, "the padded A-scale surface (", elems,
                " elements) must fit int32");
}

}  // namespace

void moe_a_scale_desc(
    const at::Tensor& m_counts,
    int64_t total_rows,
    int64_t scale_k,
    int64_t scale_bytes,
    at::Tensor& expert_scale_desc) {
    TORCH_CHECK(m_counts.is_xpu(), "moe_a_scale_desc: m_counts must be on XPU");
    TORCH_CHECK(is_xe3p_arch(m_counts.device().index()),
                "moe_a_scale_desc: requires an Xe3P (CRI) device");
    at::DeviceGuard guard(m_counts.device());
    TORCH_CHECK(scale_k > 0 && scale_k < INT32_MAX, "scale_k must be in [1, 2^31), got ",
                scale_k);
    TORCH_CHECK(scale_bytes == 1 || scale_bytes == 2 || scale_bytes == 4,
                "scale_bytes must be 1, 2 or 4, got ", scale_bytes);
    const deepklox::moe::ScaleABlock a_block{static_cast<int>(scale_k),
                                             static_cast<int>(scale_bytes)};
    check_scale_counts(m_counts, total_rows, a_block);
    check_scale_desc(expert_scale_desc, m_counts);
    launch_scale_desc(m_counts, expert_scale_desc, a_block);
}

void moe_pack_a_scales(
    const at::Tensor& a_scale,
    const at::Tensor& m_counts,
    at::Tensor& out,
    at::Tensor& expert_scale_desc) {
    TORCH_CHECK(a_scale.is_xpu(), "moe_pack_a_scales: a_scale must be on XPU");
    TORCH_CHECK(is_xe3p_arch(a_scale.device().index()),
                "moe_pack_a_scales: requires an Xe3P (CRI) device");
    at::DeviceGuard guard(a_scale.device());
    const auto st = a_scale.scalar_type();
    TORCH_CHECK(a_scale.is_contiguous() &&
                    (st == at::ScalarType::Float || st == at::ScalarType::Half ||
                     st == at::ScalarType::Float8_e8m0fnu) &&
                    (a_scale.dim() == 1 || a_scale.dim() == 2),
                "a_scale must be contiguous fp32, fp16 or float8_e8m0fnu [M] or [M, scale_k]");
    TORCH_CHECK(m_counts.device() == a_scale.device(),
                "m_counts must be on a_scale's device");
    const int64_t rows = a_scale.size(0);
    const int64_t scale_k = a_scale.dim() == 2 ? a_scale.size(1) : 1;
    TORCH_CHECK(scale_k > 0, "a_scale's scale_k must be positive");
    const deepklox::moe::ScaleABlock a_block = a_scale_block(a_scale);
    const int scale_k_out = a_block.scale_k;
    check_scale_counts(m_counts, rows, a_block);
    check_scale_desc(expert_scale_desc, m_counts);
    const int64_t need = a_block.max_elems<int64_t>(rows, m_counts.numel());
    TORCH_CHECK(out.device() == a_scale.device() && out.is_contiguous() &&
                    out.scalar_type() == st && out.numel() >= need,
                "out must be contiguous, of a_scale's dtype, with at least ", need,
                " elements (the padded surface of ", rows, " rows of scale_k=", scale_k_out,
                ")");
    assert_no_overlap_conservative(out, a_scale);
    assert_no_overlap_conservative(out, m_counts);
    assert_no_overlap_conservative(out, expert_scale_desc);
    assert_no_overlap_conservative(expert_scale_desc, a_scale);

    launch_scale_desc(m_counts, expert_scale_desc, a_block);
    if (rows == 0) return;

    const int E = static_cast<int>(m_counts.numel());
    const int64_t items = ceil_div(need, kCopyMaxWgSize) * kCopyMaxWgSize;
    auto pack = [&](auto* scale_type) {
        using TScale = std::remove_pointer_t<decltype(scale_type)>;
        deepklox::nd_launch<PackAScalesKernel<TScale>>(
            c10::xpu::getCurrentXPUStream().queue(),
            sycl::nd_range<1>(sycl::range<1>(items), sycl::range<1>(kCopyMaxWgSize)),
            PackAScalesKernel<TScale>{
                static_cast<const TScale*>(a_scale.const_data_ptr()),
                static_cast<TScale*>(out.data_ptr()), expert_scale_desc.const_data_ptr<int32_t>(),
                scale_k, scale_k_out, E});
    };
    switch (a_scale.element_size()) {
    case 4: pack(static_cast<uint32_t*>(nullptr)); break;
    case 2: pack(static_cast<uint16_t*>(nullptr)); break;
    default: pack(static_cast<uint8_t*>(nullptr)); break;
    }
}

// 16-byte loads per lane (512 B per sub-group message), the token's routes and
// weights read once into registers. Needs H * sizeof(T) % 16 == 0, 16-byte
// aligned tensors and topk <= kMaxVecTopk (moe_unpermute checks).
template <typename T, typename TW>
static void moe_unpermute_vec_impl(
    const at::Tensor& permuted_hidden_states,
    const at::Tensor& topk_weights,
    const at::Tensor& inv_permuted_idx,
    at::Tensor& output,
    bool accumulate) {

    using Bits = typename ElemBits<T>::type;
    static constexpr int N = kVecBytes / sizeof(T);
    using V = sycl::vec<Bits, N>;

    auto& queue = c10::xpu::getCurrentXPUStream().queue();
    const int64_t tokens = output.size(0);
    const int64_t hidden = output.size(1);
    const int64_t steps = hidden / N;
    const int topk = static_cast<int>(inv_permuted_idx.size(1));
    const int wg_size = static_cast<int>(std::min<int64_t>(
        kCopyMaxWgSize, ceil_div(steps, kSubGroupSize) * kSubGroupSize));

    const V* in = reinterpret_cast<const V*>(permuted_hidden_states.const_data_ptr());
    const TW* weights = topk_weights.const_data_ptr<TW>();
    const int32_t* inv = inv_permuted_idx.const_data_ptr<int32_t>();
    V* out = reinterpret_cast<V*>(output.data_ptr());

    struct VecKernel {
        const V* in;
        const TW* weights;
        const int32_t* inv;
        V* out;
        int64_t steps;
        int topk;
        int wg_size;
        bool accumulate;

        auto get(sycl::ext::oneapi::experimental::properties_tag) const {
            return permute_props();
        }

        [[intel::kernel_args_restrict]] void operator()(sycl::nd_item<1> item) const {
            const int64_t t = item.get_group(0);
            const int lid = static_cast<int>(item.get_local_id(0));
            int32_t rows[kMaxVecTopk];
            float w[kMaxVecTopk];
            for (int s = 0; s < topk; ++s) {
                rows[s] = inv[t * topk + s];
                w[s] = static_cast<float>(weights[t * topk + s]);
            }
            V* o = out + t * steps;
            for (int64_t step = lid; step < steps; step += wg_size) {
                float acc[N];
                if (accumulate) {
                    const V cur = o[step];
#pragma unroll
                    for (int v = 0; v < N; ++v) acc[v] = ElemBits<T>::to_float(cur[v]);
                } else {
#pragma unroll
                    for (int v = 0; v < N; ++v) acc[v] = 0.f;
                }
#pragma unroll 8
                for (int s = 0; s < topk; ++s) {
                    if (rows[s] < 0) continue;
                    const V x = in[static_cast<int64_t>(rows[s]) * steps + step];
#pragma unroll
                    for (int v = 0; v < N; ++v) acc[v] += w[s] * ElemBits<T>::to_float(x[v]);
                }
                V r;
#pragma unroll
                for (int v = 0; v < N; ++v) r[v] = ElemBits<T>::from_float(acc[v]);
                o[step] = r;
            }
        }
    };
    deepklox::nd_launch<UnpermuteVecKernel<T, TW>>(
        queue,
        sycl::nd_range<1>(sycl::range<1>(tokens * wg_size), sycl::range<1>(wg_size)),
        VecKernel{in, weights, inv, out, steps, topk, wg_size, accumulate});
}

template <typename T, typename TW>
static void moe_unpermute_impl(
    const at::Tensor& permuted_hidden_states,
    const at::Tensor& topk_weights,
    const at::Tensor& inv_permuted_idx,
    at::Tensor& output,
    bool accumulate) {

    auto& queue = c10::xpu::getCurrentXPUStream().queue();
    const int64_t tokens = output.size(0);
    const int64_t hidden = output.size(1);
    const int topk = static_cast<int>(inv_permuted_idx.size(1));
    const int wg_size = static_cast<int>(std::min<int64_t>(
        kCopyMaxWgSize, ceil_div(hidden, kSubGroupSize) * kSubGroupSize));

    const T* in = permuted_hidden_states.const_data_ptr<T>();
    const TW* weights = topk_weights.const_data_ptr<TW>();
    const int32_t* inv = inv_permuted_idx.const_data_ptr<int32_t>();
    T* out = output.data_ptr<T>();

    struct ScalarKernel {
        const T* in;
        const TW* weights;
        const int32_t* inv;
        T* out;
        int64_t hidden;
        int topk;
        int wg_size;
        bool accumulate;

        auto get(sycl::ext::oneapi::experimental::properties_tag) const {
            return permute_props();
        }

        [[intel::kernel_args_restrict]] void operator()(sycl::nd_item<1> item) const {
            const int64_t t = item.get_group(0);
            const int lid = static_cast<int>(item.get_local_id(0));
            T* o = out + t * hidden;
            // Lanes read consecutive columns; kUnroll columns per lane per
            // pass keep several loads in flight.
            for (int64_t base = 0; base < hidden;
                 base += static_cast<int64_t>(wg_size) * kUnroll) {
                float acc[kUnroll];
#pragma unroll
                for (int v = 0; v < kUnroll; ++v) {
                    const int64_t col = base + v * wg_size + lid;
                    acc[v] = (accumulate && col < hidden) ? static_cast<float>(o[col]) : 0.f;
                }
                for (int s = 0; s < topk; ++s) {
                    const int32_t row = inv[t * topk + s];
                    if (row < 0) continue;
                    const float w = static_cast<float>(weights[t * topk + s]);
                    const T* x = in + static_cast<int64_t>(row) * hidden;
#pragma unroll
                    for (int v = 0; v < kUnroll; ++v) {
                        const int64_t col = base + v * wg_size + lid;
                        if (col < hidden) acc[v] += w * static_cast<float>(x[col]);
                    }
                }
#pragma unroll
                for (int v = 0; v < kUnroll; ++v) {
                    const int64_t col = base + v * wg_size + lid;
                    if (col < hidden) o[col] = static_cast<T>(acc[v]);
                }
            }
        }
    };
    deepklox::nd_launch<UnpermuteKernel<T, TW>>(
        queue,
        sycl::nd_range<1>(sycl::range<1>(tokens * wg_size), sycl::range<1>(wg_size)),
        ScalarKernel{in, weights, inv, out, hidden, topk, wg_size, accumulate});
}

void moe_unpermute(
    const at::Tensor& permuted_hidden_states,
    const at::Tensor& topk_weights,
    const at::Tensor& inv_permuted_idx,
    at::Tensor& output,
    bool accumulate) {

    at::DeviceGuard guard(permuted_hidden_states.device());
    TORCH_CHECK(permuted_hidden_states.is_xpu(),
                "moe_unpermute: permuted_hidden_states must be on XPU");
    TORCH_CHECK(is_xe3p_arch(), "moe_unpermute: requires an Xe3P device");
    const auto& dev = permuted_hidden_states.device();
    TORCH_CHECK(topk_weights.device() == dev && inv_permuted_idx.device() == dev &&
                    output.device() == dev,
                "moe_unpermute: every tensor must be on permuted_hidden_states' device");
    TORCH_CHECK(permuted_hidden_states.dim() == 2 && permuted_hidden_states.is_contiguous(),
                "permuted_hidden_states must be contiguous 2-D [rows, H]");
    TORCH_CHECK(inv_permuted_idx.dim() == 2 && inv_permuted_idx.is_contiguous() &&
                    inv_permuted_idx.scalar_type() == at::ScalarType::Int,
                "inv_permuted_idx must be contiguous int32 [T, topk]");
    TORCH_CHECK(topk_weights.sizes() == inv_permuted_idx.sizes() && topk_weights.is_contiguous(),
                "topk_weights must be contiguous [T, topk]");
    TORCH_CHECK(output.dim() == 2 && output.is_contiguous() &&
                    output.size(0) == inv_permuted_idx.size(0) &&
                    output.size(1) == permuted_hidden_states.size(1) &&
                    output.scalar_type() == permuted_hidden_states.scalar_type(),
                "output must be contiguous [T, H] of permuted_hidden_states' dtype");
    // Both kernels carry topk as int; a wider dim would wrap negative and
    // skip the whole reduction.
    TORCH_CHECK(inv_permuted_idx.size(1) <= INT32_MAX, "moe_unpermute: topk must fit int32");

    // One work-group writes a token's output row while others still read
    // permuted rows, weights or indices: reusing any of the three as
    // `output` would corrupt data another work-group still needs.
    assert_no_overlap_conservative(output, permuted_hidden_states);
    assert_no_overlap_conservative(output, topk_weights);
    assert_no_overlap_conservative(output, inv_permuted_idx);

    if (output.numel() == 0) return;
    if (inv_permuted_idx.size(1) == 0) {
        if (!accumulate) output.zero_();
        return;
    }

    const auto dtype = output.scalar_type();
    const auto wtype = topk_weights.scalar_type();
    const auto aligned16 = [](const void* p) {
        return reinterpret_cast<uintptr_t>(p) % kVecBytes == 0;
    };
    const bool vec = output.size(1) * output.element_size() % kVecBytes == 0 &&
                     aligned16(permuted_hidden_states.const_data_ptr()) &&
                     aligned16(output.data_ptr()) &&
                     inv_permuted_idx.size(1) <= kMaxVecTopk;

#define MOE_UNPERMUTE_CALL(T, TW)                                                   \
    if (vec)                                                                        \
        moe_unpermute_vec_impl<T, TW>(permuted_hidden_states, topk_weights,         \
                                      inv_permuted_idx, output, accumulate);        \
    else                                                                            \
        moe_unpermute_impl<T, TW>(permuted_hidden_states, topk_weights,             \
                                  inv_permuted_idx, output, accumulate);
#define MOE_UNPERMUTE_W(T)                                                          \
    if (wtype == at::ScalarType::Float) {                                           \
        MOE_UNPERMUTE_CALL(T, float)                                                \
    } else if (wtype == at::ScalarType::BFloat16) {                                 \
        MOE_UNPERMUTE_CALL(T, c10::BFloat16)                                        \
    } else if (wtype == at::ScalarType::Half) {                                     \
        MOE_UNPERMUTE_CALL(T, c10::Half)                                            \
    } else {                                                                        \
        TORCH_CHECK(false, "topk_weights must be fp32, bf16 or fp16");              \
    }

    if (dtype == at::ScalarType::BFloat16) {
        MOE_UNPERMUTE_W(c10::BFloat16)
    } else if (dtype == at::ScalarType::Half) {
        MOE_UNPERMUTE_W(c10::Half)
    } else if (dtype == at::ScalarType::Float) {
        MOE_UNPERMUTE_W(float)
    } else {
        TORCH_CHECK(false, "moe_unpermute: hidden states must be bf16, fp16 or fp32");
    }
#undef MOE_UNPERMUTE_W
#undef MOE_UNPERMUTE_CALL
}

}  // namespace FLASH_NAMESPACE
