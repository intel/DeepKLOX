/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#include "namespace_config.h"
#include "../register_policy.h"

#include <sycl/sycl.hpp>
#include <ATen/ATen.h>
#include <ATen/core/Tensor.h>

#include <torch/torch.h>
#include <c10/util/Float8_e4m3fn.h>
#include <c10/xpu/XPUStream.h>
#include <c10/core/DeviceGuard.h>

#include <array>
#include <cstdint>
#include <type_traits>

namespace FLASH_NAMESPACE {

#ifndef XPU_DQ_COMPACT
#define XPU_DQ_COMPACT 1
#endif

#ifndef XPU_DQ_FP8_VIA_ASM
#define XPU_DQ_FP8_VIA_ASM 1
#endif

inline uint8_t fp8_software(float value) {
    const float narrowed = static_cast<float>(static_cast<sycl::half>(value));
    return sycl::bit_cast<uint8_t>(c10::Float8_e4m3fn(narrowed));
}

// The vISA decls alias a SIMD32 GRF, so callers must run at sub-group size 32.
inline uint8_t fp8_simd32(float value) {
#if defined(__SYCL_DEVICE_ONLY__)
    const sycl::half h = static_cast<sycl::half>(value);
    uint8_t dst;
    asm("{\n"
        ".decl IN_HF v_type=G type=HF num_elts=32 alias=<%1,0>\n"
        ".decl OUT_B v_type=G type=B  num_elts=32 alias=<%0,0>\n"
        "fcvt (M1_NM, 32) OUT_B(0,0)<1>  IN_HF(0,0)<1;1,0>\n"
        "}\n"
        : "=rw"(dst)
        : "rw"(h));
    return dst;
#else
    return fp8_software(value);
#endif
}

template <typename Tout, bool UseSimd32 = true>
inline Tout quant_convert(float value) {
    if constexpr (std::is_same_v<Tout, int8_t>) {
        return static_cast<int8_t>(static_cast<int>(sycl::round(value)));
    } else {
        static_assert(std::is_same_v<Tout, c10::Float8_e4m3fn>);
        if constexpr (UseSimd32 && XPU_DQ_FP8_VIA_ASM) {
            return sycl::bit_cast<Tout>(fp8_simd32(value));
        }
        return sycl::bit_cast<Tout>(fp8_software(value));
    }
}

// Override the library-wide large-GRF mode, which halves resident threads.
inline auto default_grf_props() {
    return sycl::ext::oneapi::experimental::properties{
        DEEPKLOX_GRF_PROP(128)};
}

template <typename Tout>
struct QuantMax;

template <>
struct QuantMax<int8_t> {
    static constexpr float value = 127.0f;
};

template <>
struct QuantMax<c10::Float8_e4m3fn> {
    static constexpr float value = 448.0f;
};

constexpr int kVec = 8;
constexpr int kSubGroupSize = 32;
constexpr int kPreferredWgSize = 128;
constexpr int kMaxWgSize = 1024;
constexpr int kGenericWgSize = 256;
constexpr int64_t kSerialRoutingSlots = 4096;
constexpr int kRoutingWgSize = 256;
constexpr int kRoutingSlotsPerItem = 4;

template <typename T, int N>
struct alignas(sizeof(T) * N) WideVec {
    T v[N];
};

template <int SlotsPerItem, int WgSize, int SgSize>
class CompactSlotsKernel;

template <typename TIn, typename TOut>
class SerialRoutingKernel;

template <typename TIn, typename TOut>
class ParallelRoutingHistogramKernel;

template <typename TIn, typename TOut>
class RoutingPrefixKernel;

template <typename TIn, typename TOut, int Items>
class ScatterVectorKernel;

template <typename TIn, typename TOut>
class ScatterGenericKernel;

template <int SLOTS_PER_ITEM, int WG_SIZE, int SG_SIZE>
static sycl::event compact_slots_subgroup_scan(
    sycl::queue& queue,
    sycl::event dep_event,
    sycl::event clear_event,
    sycl::event counter_event,
    const int32_t* selected_experts_ptr,
    int32_t* compact_write_ptr,
    int32_t* counter_ptr,
    int64_t total_slots,
    int n_expert_total,
    int64_t dispatch_capacity) {

    const int64_t chunk = static_cast<int64_t>(WG_SIZE) * SLOTS_PER_ITEM;
    const size_t num_groups =
        static_cast<size_t>((total_slots + chunk - 1) / chunk);

    return queue.submit([&](sycl::handler& cgh) {
        cgh.depends_on({dep_event, clear_event, counter_event});
        cgh.parallel_for<CompactSlotsKernel<SLOTS_PER_ITEM, WG_SIZE, SG_SIZE>>(
            sycl::nd_range<1>(
                sycl::range<1>(num_groups * WG_SIZE),
                sycl::range<1>(WG_SIZE)),
            sycl::ext::oneapi::experimental::properties{
                DEEPKLOX_GRF_PROP(128),
                sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>},
            [=](sycl::nd_item<1> item) [[intel::kernel_args_restrict]] {
                const auto sg = item.get_sub_group();
                const int sg_lid = static_cast<int>(sg.get_local_id()[0]);
                const int sg_group_id = static_cast<int>(sg.get_group_id()[0]);
                const int wg_id = static_cast<int>(item.get_group(0));
                const int wg_size = static_cast<int>(item.get_local_range(0));
                const int sg_size =
                    static_cast<int>(sg.get_max_local_range()[0]);
                const int64_t block =
                    static_cast<int64_t>(wg_id) * wg_size * SLOTS_PER_ITEM;
                const int64_t lane_base =
                    block + static_cast<int64_t>(sg_group_id) * sg_size *
                                SLOTS_PER_ITEM +
                    sg_lid;

                int lane_valid = 0;
                int64_t slot_idx[SLOTS_PER_ITEM];
                bool valid[SLOTS_PER_ITEM];

#pragma unroll
                for (int r = 0; r < SLOTS_PER_ITEM; ++r) {
                    const int64_t i =
                        lane_base + static_cast<int64_t>(r) * sg_size;
                    valid[r] = false;
                    slot_idx[r] = -1;
                    if (i < total_slots) {
                        const int e = selected_experts_ptr[i];
                        if (e >= 0 && e < n_expert_total) {
                            valid[r] = true;
                            slot_idx[r] = i;
                            ++lane_valid;
                        }
                    }
                }

                const int sg_rank = sycl::exclusive_scan_over_group(
                    sg, lane_valid, sycl::plus<int>());
                const int sg_count = sycl::reduce_over_group(
                    sg, lane_valid, sycl::plus<int>());

                int sg_base = 0;
                if (sg_lid == 0 && sg_count > 0) {
                    sycl::atomic_ref<
                        int32_t,
                        sycl::memory_order::relaxed,
                        sycl::memory_scope::device,
                        sycl::access::address_space::global_space>
                        total(*counter_ptr);
                    sg_base = total.fetch_add(sg_count);
                }
                sg_base = sycl::group_broadcast(sg, sg_base, 0);

                int out_pos = sg_base + sg_rank;
#pragma unroll
                for (int r = 0; r < SLOTS_PER_ITEM; ++r) {
                    if (valid[r]) {
                        const int64_t out = out_pos++;
                        if (out >= 0 && out < dispatch_capacity) {
                            compact_write_ptr[out] =
                                static_cast<int32_t>(slot_idx[r]);
                        }
                    }
                }
            });
    });
}

template <typename T_in, typename T_out>
void moe_scatter_dynamic_quant_impl(
    const torch::Tensor& selected_experts,
    const torch::Tensor& moe_weights,
    torch::Tensor& token_to_scatter_offset,
    torch::Tensor& experts_token_count,
    torch::Tensor& experts_token_start,
    const torch::Tensor& hidden_states,
    const torch::Tensor& experts_smooth_scale,
    torch::Tensor& scatter_tokens,
    torch::Tensor& scatter_per_token_scale,
    torch::Tensor& scatter_tokens_offset,
    torch::Tensor& compact_slot_workspace,
    torch::Tensor& compact_counter_workspace,
    int64_t shared_experts_num) {

    int n_tokens = selected_experts.size(0);
    if (n_tokens <= 0) {
        return;
    }

    (void)shared_experts_num;

    auto& queue = c10::xpu::getCurrentXPUStream().queue();

    int topk = selected_experts.size(1);
    int n_expert = experts_token_count.size(0);
    int hd_size = hidden_states.size(1);
    int n_expert_total = n_expert;
    int64_t dispatch_capacity = scatter_tokens.size(0);

    constexpr float quant_max = QuantMax<T_out>::value;

    const auto selected_experts_ptr = selected_experts.const_data_ptr<int32_t>();
    auto ext_tokens_cnt_ptr = experts_token_count.data_ptr<int32_t>();
    auto ext_tokens_start_ptr = experts_token_start.data_ptr<int32_t>();
    auto token_to_scatter_offset_ptr =
        token_to_scatter_offset.data_ptr<int32_t>();

    const int64_t total_slots = static_cast<int64_t>(n_tokens) * topk;
    sycl::event routing_event;

    if (total_slots <= kSerialRoutingSlots) {
        routing_event = queue.submit([&](sycl::handler& cgh) {
            sycl::local_accessor<int32_t, 1> local_expert_counts(
                n_expert_total, cgh);

            cgh.parallel_for<SerialRoutingKernel<T_in, T_out>>(
                sycl::nd_range<1>(
                    sycl::range<1>(256), sycl::range<1>(256)),
                default_grf_props(),
                [local_expert_counts, n_expert_total, total_slots,
                 selected_experts_ptr, token_to_scatter_offset_ptr,
                 ext_tokens_cnt_ptr,
                 ext_tokens_start_ptr](sycl::nd_item<1> item)
                    [[intel::kernel_args_restrict]] {
                    int lid = item.get_local_id(0);

                    for (int i = lid; i < n_expert_total; i += 256) {
                        local_expert_counts[i] = 0;
                    }
                    sycl::group_barrier(item.get_group());

                    for (int64_t i = lid; i < total_slots; i += 256) {
                        int expert_id = selected_experts_ptr[i];
                        if (expert_id >= 0 && expert_id < n_expert_total) {
                            sycl::atomic_ref<
                                int32_t,
                                sycl::memory_order::relaxed,
                                sycl::memory_scope::work_group,
                                sycl::access::address_space::local_space>
                                atomic_cnt(local_expert_counts[expert_id]);
                            token_to_scatter_offset_ptr[i] =
                                atomic_cnt.fetch_add(1);
                        } else {
                            token_to_scatter_offset_ptr[i] = 0;
                        }
                    }
                    sycl::group_barrier(item.get_group());

                    if (lid == 0) {
                        int32_t sum = 0;
                        for (int i = 0; i < n_expert_total; ++i) {
                            int count = local_expert_counts[i];
                            ext_tokens_cnt_ptr[i] = count;
                            ext_tokens_start_ptr[i] = sum;
                            sum += count;
                        }
                    }
                });
        });
    } else {
        auto zero_event =
            queue.fill<int32_t>(ext_tokens_cnt_ptr, 0, n_expert_total);
        const int64_t chunk = kRoutingWgSize * kRoutingSlotsPerItem;
        const size_t num_groups =
            static_cast<size_t>((total_slots + chunk - 1) / chunk);

        auto hist_event = queue.submit([&](sycl::handler& cgh) {
            cgh.depends_on(zero_event);
            sycl::local_accessor<int32_t, 1> hist(n_expert_total, cgh);
            cgh.parallel_for<ParallelRoutingHistogramKernel<T_in, T_out>>(
                sycl::nd_range<1>(
                    sycl::range<1>(num_groups * kRoutingWgSize),
                    sycl::range<1>(kRoutingWgSize)),
                default_grf_props(),
                [hist, chunk, n_expert_total, total_slots,
                 selected_experts_ptr, ext_tokens_cnt_ptr,
                 token_to_scatter_offset_ptr](sycl::nd_item<1> item)
                    [[intel::kernel_args_restrict]] {
                    const int lid =
                        static_cast<int>(item.get_local_id(0));
                    const int64_t block =
                        static_cast<int64_t>(item.get_group(0)) * chunk;

                    for (int e = lid; e < n_expert_total;
                         e += kRoutingWgSize) {
                        hist[e] = 0;
                    }
                    sycl::group_barrier(item.get_group());

                    int expert_id[kRoutingSlotsPerItem];
                    int local_rank[kRoutingSlotsPerItem];
#pragma unroll
                    for (int r = 0; r < kRoutingSlotsPerItem; ++r) {
                        const int64_t i =
                            block + r * kRoutingWgSize + lid;
                        int e = -1;
                        int rank = 0;
                        if (i < total_slots) {
                            e = selected_experts_ptr[i];
                            if (e >= 0 && e < n_expert_total) {
                                sycl::atomic_ref<
                                    int32_t,
                                    sycl::memory_order::relaxed,
                                    sycl::memory_scope::work_group,
                                    sycl::access::address_space::local_space>
                                    bin(hist[e]);
                                rank = bin.fetch_add(1);
                            } else {
                                e = -1;
                            }
                        }
                        expert_id[r] = e;
                        local_rank[r] = rank;
                    }
                    sycl::group_barrier(item.get_group());

                    for (int e = lid; e < n_expert_total;
                         e += kRoutingWgSize) {
                        const int count = hist[e];
                        int base = 0;
                        if (count != 0) {
                            sycl::atomic_ref<
                                int32_t,
                                sycl::memory_order::relaxed,
                                sycl::memory_scope::device,
                                sycl::access::address_space::global_space>
                                total(ext_tokens_cnt_ptr[e]);
                            base = total.fetch_add(count);
                        }
                        hist[e] = base;
                    }
                    sycl::group_barrier(item.get_group());

#pragma unroll
                    for (int r = 0; r < kRoutingSlotsPerItem; ++r) {
                        const int64_t i =
                            block + r * kRoutingWgSize + lid;
                        if (i < total_slots) {
                            const int e = expert_id[r];
                            token_to_scatter_offset_ptr[i] =
                                (e >= 0) ? hist[e] + local_rank[r] : 0;
                        }
                    }
                });
        });

        routing_event = queue.submit([&](sycl::handler& cgh) {
            cgh.depends_on(hist_event);
            cgh.single_task<RoutingPrefixKernel<T_in, T_out>>(
                [n_expert_total, ext_tokens_start_ptr,
                 ext_tokens_cnt_ptr]() {
                int32_t sum = 0;
                for (int e = 0; e < n_expert_total; ++e) {
                    ext_tokens_start_ptr[e] = sum;
                    sum += ext_tokens_cnt_ptr[e];
                }
            });
        });
    }

    // Routing outputs are always written; skip empty scratch fills and launches.
    if (dispatch_capacity == 0) return;

    const auto hidden_states_ptr = hidden_states.const_data_ptr<T_in>();
    const auto smooth_scale_ptr =
        experts_smooth_scale.const_data_ptr<float>();
    const auto moe_weights_ptr = moe_weights.const_data_ptr<float>();
    auto scatter_tokens_ptr = scatter_tokens.data_ptr<T_out>();
    auto scatter_per_token_scale_ptr =
        scatter_per_token_scale.data_ptr<float>();
    auto scatter_tokens_offset_ptr =
        scatter_tokens_offset.data_ptr<int32_t>();

    const bool compact_slots =
        XPU_DQ_COMPACT && (dispatch_capacity * 2 <= total_slots);

    // Caller-owned scratch keeps allocations out of the invocation; one per stream.
    const int32_t* compact_slot_ptr = nullptr;
    sycl::event dispatch_event = routing_event;

    if (compact_slots) {
        auto compact_write_ptr = compact_slot_workspace.data_ptr<int32_t>();
        compact_slot_ptr = compact_write_ptr;
        auto counter_ptr = compact_counter_workspace.data_ptr<int32_t>();

        auto clear_event =
            queue.fill<int32_t>(compact_write_ptr, -1, dispatch_capacity);
        auto counter_event = queue.fill<int32_t>(counter_ptr, 0, 1);

        dispatch_event = compact_slots_subgroup_scan<
            kRoutingSlotsPerItem, kRoutingWgSize, kSubGroupSize>(
            queue,
            routing_event,
            clear_event,
            counter_event,
            selected_experts_ptr,
            compact_write_ptr,
            counter_ptr,
            total_slots,
            n_expert_total,
            dispatch_capacity);
    }

    const int64_t n_groups =
        compact_slots ? dispatch_capacity : total_slots;

    auto launch_vec = [&]<int ITEMS>() {
        constexpr int CACHE = kVec * ITEMS;
        const int wg_size = hd_size / CACHE;

        queue.submit([&](sycl::handler& cgh) {
            cgh.depends_on(dispatch_event);
            cgh.parallel_for<ScatterVectorKernel<T_in, T_out, ITEMS>>(
                sycl::nd_range<1>(
                    sycl::range<1>(
                        static_cast<size_t>(n_groups) * wg_size),
                    sycl::range<1>(wg_size)),
                sycl::ext::oneapi::experimental::properties{
                    DEEPKLOX_GRF_PROP(128),
                    sycl::ext::oneapi::experimental::sub_group_size<
                        kSubGroupSize>},
                [compact_slots, compact_slot_ptr, total_slots,
                 selected_experts_ptr, n_expert_total, ext_tokens_start_ptr,
                 token_to_scatter_offset_ptr, dispatch_capacity, topk,
                 moe_weights_ptr,
                 hidden_states_ptr, hd_size, smooth_scale_ptr,
                 scatter_tokens_ptr, wg_size, scatter_per_token_scale_ptr,
                 scatter_tokens_offset_ptr](sycl::nd_item<1> item)
                    [[intel::kernel_args_restrict]] {
                    const int64_t group =
                        static_cast<int64_t>(item.get_group(0));
                    int64_t token_k_idx = group;
                    if (compact_slots) {
                        token_k_idx = compact_slot_ptr[group];
                        if (token_k_idx < 0 ||
                            token_k_idx >= total_slots) {
                            return;
                        }
                    }
                    const int expert_id =
                        selected_experts_ptr[token_k_idx];
                    if (expert_id < 0 || expert_id >= n_expert_total) {
                        return;
                    }
                    const int target_idx =
                        ext_tokens_start_ptr[expert_id] +
                        token_to_scatter_offset_ptr[token_k_idx];
                    if (target_idx < 0 ||
                        target_idx >= dispatch_capacity) {
                        return;
                    }

                    const int lid =
                        static_cast<int>(item.get_local_id(0));
                    const int token_idx =
                        static_cast<int>(token_k_idx / topk);
                    const float weight = moe_weights_ptr[token_k_idx];
                    const T_in* in_row =
                        hidden_states_ptr +
                        static_cast<int64_t>(token_idx) * hd_size;
                    const float* ss_row =
                        smooth_scale_ptr +
                        static_cast<int64_t>(expert_id) * hd_size;
                    T_out* out_row =
                        scatter_tokens_ptr +
                        static_cast<int64_t>(target_idx) * hd_size;

                    using InWide = WideVec<T_in, kVec>;
                    using ScaleWide = WideVec<float, kVec>;
                    using OutWide = WideVec<uint8_t, kVec>;

                    float cache[kVec * ITEMS];
                    float local_abs_max = 0.0f;

#pragma unroll
                    for (int j = 0; j < ITEMS; ++j) {
                        const int base = (lid + j * wg_size) * kVec;
                        const InWide xin =
                            *reinterpret_cast<const InWide*>(in_row + base);
                        const ScaleWide ss =
                            *reinterpret_cast<const ScaleWide*>(ss_row + base);
#pragma unroll
                        for (int v = 0; v < kVec; ++v) {
                            const float s = static_cast<float>(xin.v[v]) *
                                            ss.v[v] * weight;
                            cache[j * kVec + v] = s;
                            local_abs_max = sycl::fmax(
                                local_abs_max, sycl::fabs(s));
                        }
                    }

                    const float token_abs_max = sycl::reduce_over_group(
                        item.get_group(),
                        local_abs_max,
                        sycl::maximum<float>());
                    const float token_scale = token_abs_max / quant_max;
                    const float inv_scale = token_abs_max > 0.0f
                                                ? quant_max / token_abs_max
                                                : 0.0f;
                    if (lid == 0) {
                        scatter_per_token_scale_ptr[target_idx] = token_scale;
                        scatter_tokens_offset_ptr[target_idx] = token_idx;
                    }

#pragma unroll
                    for (int j = 0; j < ITEMS; ++j) {
                        const int base = (lid + j * wg_size) * kVec;
                        if constexpr (std::is_same_v<T_out, int8_t>) {
#pragma unroll
                            for (int v = 0; v < kVec; ++v) {
                                out_row[base + v] = quant_convert<T_out>(
                                    sycl::clamp(
                                        cache[j * kVec + v] * inv_scale,
                                        -quant_max,
                                        quant_max));
                            }
                        } else {
                            OutWide ov;
#pragma unroll
                            for (int v = 0; v < kVec; ++v) {
                                ov.v[v] = sycl::bit_cast<uint8_t>(
                                    quant_convert<T_out>(sycl::clamp(
                                        cache[j * kVec + v] * inv_scale,
                                        -quant_max,
                                        quant_max)));
                            }
                            *reinterpret_cast<OutWide*>(out_row + base) = ov;
                        }
                    }
                });
        });
    };

    auto launch_generic = [&]() {
        queue.submit([&](sycl::handler& cgh) {
            cgh.depends_on(dispatch_event);
            cgh.parallel_for<ScatterGenericKernel<T_in, T_out>>(
                sycl::nd_range<1>(
                    sycl::range<1>(
                        static_cast<size_t>(n_groups) * kGenericWgSize),
                    sycl::range<1>(kGenericWgSize)),
                default_grf_props(),
                [compact_slots, compact_slot_ptr, total_slots,
                 selected_experts_ptr, n_expert_total, ext_tokens_start_ptr,
                 token_to_scatter_offset_ptr, dispatch_capacity, topk,
                 moe_weights_ptr,
                 hidden_states_ptr, hd_size, smooth_scale_ptr,
                 scatter_tokens_ptr, scatter_per_token_scale_ptr,
                 scatter_tokens_offset_ptr](sycl::nd_item<1> item)
                    [[intel::kernel_args_restrict]] {
                    const int64_t group =
                        static_cast<int64_t>(item.get_group(0));
                    int64_t token_k_idx = group;
                    if (compact_slots) {
                        token_k_idx = compact_slot_ptr[group];
                        if (token_k_idx < 0 ||
                            token_k_idx >= total_slots) {
                            return;
                        }
                    }
                    const int expert_id =
                        selected_experts_ptr[token_k_idx];
                    if (expert_id < 0 || expert_id >= n_expert_total) {
                        return;
                    }
                    const int target_idx =
                        ext_tokens_start_ptr[expert_id] +
                        token_to_scatter_offset_ptr[token_k_idx];
                    if (target_idx < 0 ||
                        target_idx >= dispatch_capacity) {
                        return;
                    }

                    const int lane =
                        static_cast<int>(item.get_local_id(0));
                    const int token_idx =
                        static_cast<int>(token_k_idx / topk);
                    const float weight = moe_weights_ptr[token_k_idx];
                    const T_in* in_row =
                        hidden_states_ptr +
                        static_cast<int64_t>(token_idx) * hd_size;
                    const float* ss_row =
                        smooth_scale_ptr +
                        static_cast<int64_t>(expert_id) * hd_size;
                    T_out* out_row =
                        scatter_tokens_ptr +
                        static_cast<int64_t>(target_idx) * hd_size;

                    float local_abs_max = 0.0f;
                    for (int i = lane; i < hd_size;
                         i += kGenericWgSize) {
                        const float s = static_cast<float>(in_row[i]) *
                                        ss_row[i] * weight;
                        local_abs_max =
                            sycl::fmax(local_abs_max, sycl::fabs(s));
                    }

                    const float token_abs_max = sycl::reduce_over_group(
                        item.get_group(),
                        local_abs_max,
                        sycl::maximum<float>());
                    const float token_scale = token_abs_max / quant_max;
                    const float inv_scale = token_abs_max > 0.0f
                                                ? quant_max / token_abs_max
                                                : 0.0f;
                    if (lane == 0) {
                        scatter_per_token_scale_ptr[target_idx] = token_scale;
                        scatter_tokens_offset_ptr[target_idx] = token_idx;
                    }

                    for (int i = lane; i < hd_size;
                         i += kGenericWgSize) {
                        const float s = static_cast<float>(in_row[i]) *
                                        ss_row[i] * weight;
                        out_row[i] = quant_convert<T_out, false>(sycl::clamp(
                            s * inv_scale, -quant_max, quant_max));
                    }
                });
        });
    };

    if (hd_size % kVec == 0) {
        // A work-group smaller than reqd_sub_group_size hangs the device.
        int best_items = 0;
        for (int c : {1, 2, 4}) {
            if (hd_size % (kVec * c) != 0) continue;
            const int wg = hd_size / (kVec * c);
            if (wg > kMaxWgSize || wg < kSubGroupSize ||
                wg % kSubGroupSize != 0) continue;
            best_items = c;
            if (wg <= kPreferredWgSize) break;
        }
        if (best_items == 0) {
            for (int c : {1, 2, 4}) {
                if (hd_size % (kVec * c) != 0) continue;
                const int wg = hd_size / (kVec * c);
                if (wg > kMaxWgSize || wg < kSubGroupSize) continue;
                best_items = c;
                if (wg <= kPreferredWgSize) break;
            }
        }
        switch (best_items) {
            case 1: return launch_vec.template operator()<1>();
            case 2: return launch_vec.template operator()<2>();
            case 4: return launch_vec.template operator()<4>();
            default: break;
        }
    }
    return launch_generic();
}

#define DISPATCH_MOE_QUANT_IMPL(FUNC_NAME, ...)                              \
    if (in_dtype == at::ScalarType::BFloat16 &&                             \
        out_dtype == at::ScalarType::Char) {                                \
        FUNC_NAME<c10::BFloat16, int8_t>(__VA_ARGS__);                      \
    } else if (in_dtype == at::ScalarType::Half &&                          \
               out_dtype == at::ScalarType::Char) {                         \
        FUNC_NAME<c10::Half, int8_t>(__VA_ARGS__);                          \
    } else if (in_dtype == at::ScalarType::BFloat16 &&                      \
               out_dtype == at::ScalarType::Float8_e4m3fn) {                \
        FUNC_NAME<c10::BFloat16, c10::Float8_e4m3fn>(__VA_ARGS__);          \
    } else if (in_dtype == at::ScalarType::Half &&                          \
               out_dtype == at::ScalarType::Float8_e4m3fn) {                \
        FUNC_NAME<c10::Half, c10::Float8_e4m3fn>(__VA_ARGS__);              \
    } else {                                                                \
        TORCH_CHECK(                                                        \
            false,                                                          \
            "Unsupported in_dtype/out_dtype combination for dynamic quant."); \
    }

void moe_scatter_dynamic_quant(
    const torch::Tensor& selected_experts,
    const torch::Tensor& moe_weights,
    torch::Tensor& token_to_scatter_offset,
    torch::Tensor& experts_token_count,
    torch::Tensor& experts_token_start,
    const torch::Tensor& hidden_states,
    const torch::Tensor& experts_smooth_scale,
    torch::Tensor& scatter_tokens,
    torch::Tensor& scatter_per_token_scale,
    torch::Tensor& scatter_tokens_offset,
    torch::Tensor& compact_slot_workspace,
    torch::Tensor& compact_counter_workspace,
    int64_t shared_experts_num) {

    at::DeviceGuard guard(hidden_states.device());

    TORCH_CHECK(hidden_states.is_xpu(), "hidden_states must be an XPU tensor");
    TORCH_CHECK(selected_experts.is_xpu(), "selected_experts must be an XPU tensor");
    TORCH_CHECK(moe_weights.is_xpu(), "moe_weights must be an XPU tensor");
    TORCH_CHECK(token_to_scatter_offset.is_xpu(), "token_to_scatter_offset must be an XPU tensor");
    TORCH_CHECK(experts_token_count.is_xpu(), "experts_token_count must be an XPU tensor");
    TORCH_CHECK(experts_token_start.is_xpu(), "experts_token_start must be an XPU tensor");
    TORCH_CHECK(experts_smooth_scale.is_xpu(), "experts_smooth_scale must be an XPU tensor");
    TORCH_CHECK(scatter_tokens.is_xpu(), "scatter_tokens must be an XPU tensor");
    TORCH_CHECK(scatter_per_token_scale.is_xpu(), "scatter_per_token_scale must be an XPU tensor");
    TORCH_CHECK(scatter_tokens_offset.is_xpu(), "scatter_tokens_offset must be an XPU tensor");
    TORCH_CHECK(compact_slot_workspace.is_xpu() && compact_counter_workspace.is_xpu(),
                "compaction workspaces must be XPU tensors");

    const auto device = hidden_states.device();
    TORCH_CHECK(
        selected_experts.device() == device &&
            moe_weights.device() == device &&
            token_to_scatter_offset.device() == device &&
            experts_token_count.device() == device &&
            experts_token_start.device() == device &&
            experts_smooth_scale.device() == device &&
            scatter_tokens.device() == device &&
            scatter_per_token_scale.device() == device &&
            scatter_tokens_offset.device() == device &&
            compact_slot_workspace.device() == device &&
            compact_counter_workspace.device() == device,
        "all tensors must be on the same device");

    TORCH_CHECK(selected_experts.is_contiguous(), "selected_experts must be contiguous");
    TORCH_CHECK(moe_weights.is_contiguous(), "moe_weights must be contiguous");
    TORCH_CHECK(token_to_scatter_offset.is_contiguous(), "token_to_scatter_offset must be contiguous");
    TORCH_CHECK(experts_token_count.is_contiguous(), "experts_token_count must be contiguous");
    TORCH_CHECK(experts_token_start.is_contiguous(), "experts_token_start must be contiguous");
    TORCH_CHECK(hidden_states.is_contiguous(), "hidden_states must be contiguous");
    TORCH_CHECK(experts_smooth_scale.is_contiguous(), "experts_smooth_scale must be contiguous");
    TORCH_CHECK(scatter_tokens.is_contiguous(), "scatter_tokens must be contiguous");
    TORCH_CHECK(scatter_per_token_scale.is_contiguous(), "scatter_per_token_scale must be contiguous");
    TORCH_CHECK(scatter_tokens_offset.is_contiguous(), "scatter_tokens_offset must be contiguous");
    TORCH_CHECK(compact_slot_workspace.is_contiguous() && compact_counter_workspace.is_contiguous(),
                "compaction workspaces must be contiguous");

    TORCH_CHECK(selected_experts.scalar_type() == at::ScalarType::Int, "selected_experts must be Int32");
    TORCH_CHECK(token_to_scatter_offset.scalar_type() == at::ScalarType::Int, "token_to_scatter_offset must be Int32");
    TORCH_CHECK(experts_token_count.scalar_type() == at::ScalarType::Int, "experts_token_count must be Int32");
    TORCH_CHECK(experts_token_start.scalar_type() == at::ScalarType::Int, "experts_token_start must be Int32");
    TORCH_CHECK(scatter_tokens_offset.scalar_type() == at::ScalarType::Int, "scatter_tokens_offset must be Int32");
    TORCH_CHECK(compact_slot_workspace.scalar_type() == at::ScalarType::Int &&
                    compact_counter_workspace.scalar_type() == at::ScalarType::Int,
                "compaction workspaces must be Int32");
    TORCH_CHECK(moe_weights.scalar_type() == at::ScalarType::Float, "moe_weights must be Float32");
    TORCH_CHECK(experts_smooth_scale.scalar_type() == at::ScalarType::Float, "experts_smooth_scale must be Float32");
    TORCH_CHECK(scatter_per_token_scale.scalar_type() == at::ScalarType::Float, "scatter_per_token_scale must be Float32");

    TORCH_CHECK(selected_experts.dim() == 2, "selected_experts must be 2-D");
    TORCH_CHECK(selected_experts.size(1) > 0, "selected_experts topk dimension must be positive");
    TORCH_CHECK(moe_weights.sizes() == selected_experts.sizes(), "moe_weights shape must match selected_experts");
    TORCH_CHECK(token_to_scatter_offset.sizes() == selected_experts.sizes(), "token_to_scatter_offset shape must match selected_experts");
    TORCH_CHECK(hidden_states.dim() == 2, "hidden_states must be 2-D");
    TORCH_CHECK(hidden_states.size(0) == selected_experts.size(0), "hidden_states token count must match selected_experts");
    TORCH_CHECK(experts_smooth_scale.dim() == 2, "experts_smooth_scale must be 2-D");
    TORCH_CHECK(experts_token_count.dim() == 1, "experts_token_count must be 1-D");
    TORCH_CHECK(experts_token_start.dim() == 1, "experts_token_start must be 1-D");
    TORCH_CHECK(experts_token_count.size(0) == experts_token_start.size(0), "Token count and start tensors must match in size");

    int64_t hd_size = hidden_states.size(1);
    TORCH_CHECK(hd_size > 0, "hidden_states inner dimension must be positive, got ", hd_size);
    const int64_t n_experts = experts_token_count.numel();
    const int64_t routing_slots = selected_experts.numel();
    TORCH_CHECK(selected_experts.size(0) <= INT32_MAX &&
                  selected_experts.size(1) <= INT32_MAX &&
                  n_experts <= INT32_MAX && hd_size <= INT32_MAX &&
                  routing_slots <= INT32_MAX,
              "routing dimensions and total routing slots must fit int32");
    const int64_t dispatch_tokens = scatter_tokens.size(0);
    TORCH_CHECK(n_experts > 0, "at least one expert is required");
    TORCH_CHECK(experts_token_start.numel() == n_experts, "experts_token_start size mismatch");
    TORCH_CHECK(
        experts_smooth_scale.size(0) == n_experts &&
            experts_smooth_scale.size(1) == hd_size,
        "experts_smooth_scale shape mismatch");
    TORCH_CHECK(
        scatter_tokens.dim() == 2 && scatter_tokens.size(1) == hd_size,
        "scatter_tokens shape mismatch");
    TORCH_CHECK(dispatch_tokens <= routing_slots, "scatter_tokens capacity exceeds routing slots");
    TORCH_CHECK(scatter_per_token_scale.numel() == dispatch_tokens, "scatter_per_token_scale size mismatch");
    TORCH_CHECK(scatter_tokens_offset.numel() == dispatch_tokens, "scatter_tokens_offset size mismatch");
    TORCH_CHECK(
        compact_slot_workspace.dim() == 1 &&
            compact_slot_workspace.numel() >= dispatch_tokens,
        "compact_slot_workspace must hold at least the dispatch capacity");
    TORCH_CHECK(
        compact_counter_workspace.dim() == 1 &&
            compact_counter_workspace.numel() == 1,
        "compact_counter_workspace must have one element");
    TORCH_CHECK(
        hidden_states.scalar_type() == at::ScalarType::Half ||
            hidden_states.scalar_type() == at::ScalarType::BFloat16,
        "hidden_states must be float16 or bfloat16");
    TORCH_CHECK(
        scatter_tokens.scalar_type() == at::ScalarType::Char ||
            scatter_tokens.scalar_type() == at::ScalarType::Float8_e4m3fn,
        "scatter_tokens must be int8 or float8_e4m3fn");

    if (hidden_states.size(0) == 0) {
        experts_token_count.zero_();
        experts_token_start.zero_();
        return;
    }

    auto in_dtype = hidden_states.scalar_type();
    auto out_dtype = scatter_tokens.scalar_type();

    DISPATCH_MOE_QUANT_IMPL(
        moe_scatter_dynamic_quant_impl,
        selected_experts,
        moe_weights,
        token_to_scatter_offset,
        experts_token_count,
        experts_token_start,
        hidden_states,
        experts_smooth_scale,
        scatter_tokens,
        scatter_per_token_scale,
        scatter_tokens_offset,
        compact_slot_workspace,
        compact_counter_workspace,
        shared_experts_num);
}

#undef DISPATCH_MOE_QUANT_IMPL

}  // namespace FLASH_NAMESPACE