/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#include <sycl/sycl.hpp>
#include "../register_policy.h"
#include "../sycl_launch.h"
#include <ATen/ATen.h>
#include <ATen/core/Tensor.h>
#include <ATen/MemoryOverlap.h>

#include <torch/all.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <c10/core/DeviceGuard.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <type_traits>

#include "activation/activation.h"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/moe_mx_quant.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/moe_scale_layout.hpp"

namespace FLASH_NAMESPACE {
namespace {

namespace syclex = sycl::ext::oneapi::experimental;

using bf16 = sycl::ext::oneapi::bfloat16;
using fp16 = sycl::half;

// Set to 0 to fall back to the branchless ALU conversion; the vISA form saves
// instructions but its `.decl alias` block is an opaque scheduling barrier.
#ifndef XPU_SWIGLU_FP8_VIA_ASM
#define XPU_SWIGLU_FP8_VIA_ASM 1
#endif

/*
 * SwiGLU + smooth scale + per-token dynamic quantization.
 *
 * Contract:
 *   - tokens is [num_rows, 2 * hidden_size], laid out as [gate | up].
 *   - Without expert_ids, every row shares the same [hidden_size] smooth
 *     vector. With expert_ids, smooth_scale is [num_experts, hidden_size] and
 *     each row picks its own vector; rows whose id is out of range are left
 *     untouched.
 *
 * HAS_EXPERTS selects between the two modes at compile time. Folding it into
 * a runtime row stride instead would leave the id load, the range check and
 * the strided smooth address in the shared-smooth path, where they cost a
 * fixed amount per row and dominate at small hidden sizes.
 *
 * One work-group owns one row; each work-item keeps its slice of the smoothed
 * SwiGLU result in registers between the abs-max pass and the quantize pass,
 * so the source row is read exactly once.
 */

template <typename decl_tag> struct QuantMax;
template <> struct QuantMax<int8_t> { static constexpr float value = 127.0f; };
template <> struct QuantMax<uint8_t> { static constexpr float value = 448.0f; }; // e4m3fn max value

// Branchless software emulation for float32 -> float8_e4m3fn.
inline uint8_t fast_cvt_float_to_e4m3fn(float x) {
    const uint32_t bits = sycl::bit_cast<uint32_t>(x);
    const uint32_t sign = (bits >> 24) & 0x80u;
    const uint32_t rounded = (bits & 0x7FFFFFFFu) + 0x00080000u;
    const int32_t exp = static_cast<int32_t>(rounded >> 23) - 127 + 7;
    const uint32_t mantissa = (rounded & 0x7FFFFFu) >> 20;

    uint32_t res = sign | (static_cast<uint32_t>(exp) << 3) | mantissa;
    res = (exp >= 16) ? (sign | 0x7Eu) : res;
    res = (exp <= 0) ? sign : res;
    return static_cast<uint8_t>(res);
}

// float32 -> float8_e4m3fn. On device this is a single hardware `fcvt`; the
// vISA decls alias the SIMD32 GRF holding the per-lane half value, so the
// enclosing kernel must run with sub-group size 32.
inline uint8_t cvt_float_to_e4m3fn(float x) {
#if defined(__SYCL_DEVICE_ONLY__) && XPU_SWIGLU_FP8_VIA_ASM
    // `fcvt` only takes an HF source, and a plain f32->f16 narrowing would
    // round twice. Truncating to f16 precision and forcing the surviving LSB
    // whenever bits were dropped (round-to-odd) makes the narrowing exact and
    // leaves fcvt's RNE as the single rounding, matching a direct f32->e4m3.
    const uint32_t bits = sycl::bit_cast<uint32_t>(x);
    const uint32_t odd =
        (bits & 0xFFFFE000u) | ((bits & 0x00001FFFu) != 0u ? 0x00002000u : 0u);
    sycl::half h = static_cast<sycl::half>(sycl::bit_cast<float>(odd));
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
    return fast_cvt_float_to_e4m3fn(x);
#endif
}

namespace {

// Contiguous elements handled by one work-item per step: 8 x 16-bit input is a
// 16B load per lane and 8 x fp32 smooth_scale is 32B, so one sub-group access
// covers several full cache lines.
constexpr int kVec = 8;
constexpr int kSubGroupSize = 32;
// Smaller work-groups keep the reduce_over_group tree short; only widen past
// this when hidden_size forces it.
constexpr int kPreferredWgSize = 128;
constexpr int kMaxWgSize = 1024;

// Work-group size of the scalar grid-stride fallback.
constexpr int kTailWgSize = 256;

// A POD array carrying vector alignment. Copying the whole struct lowers to a
// single wide LSC message; sycl::vec does not do this reliably here because
// taking its address spills it to scratch.
template <typename T, int N>
struct alignas(sizeof(T) * N) WideVec {
    T v[N];
};

// Row `row`'s rows_e / local index in its expert's block (desc row 0), or local = -1 for a row
// outside its expert's rows.
struct ExpertRow {
    int32_t rows_e;
    int32_t local;
};
inline ExpertRow expert_row(const int32_t* desc, int row, int expert) {
    const int32_t start = desc[expert];
    const int32_t rows_e = desc[expert + 1] - start;
    const int32_t local = row - start;
    return {rows_e, local >= 0 && local < rows_e ? local : -1};
}

// Stores a row's token scale into its expert's block of moe_gemm's padded A-scale surface
// (fp32, one entry per row); desc is [2, E + 1]: expert starts | block starts. A row outside
// its expert's rows is not stored.
inline void store_padded_token_scale(float* surface, const int32_t* desc, int E, int row,
                                     int expert, float scale, int lid, int wg_size) {
    const ExpertRow er = expert_row(desc, row, expert);
    if (er.local < 0) return;
    const int32_t* pad_start = desc + E + 1;
    deepklox::moe::write_scale_a_row(
        surface + pad_start[expert], er.local, er.rows_e,
        pad_start[expert + 1] - pad_start[expert], 1, [&](long long) { return scale; }, lid,
        wg_size);
}

} // namespace

template <typename T_in, typename T_out, bool HAS_EXPERTS>
class SwigluDynamicQuantTailKernel;

template <typename T_in, typename T_out, int ITEMS, bool HAS_EXPERTS, bool MX>
class SwigluDynamicQuantKernel;

template <typename T_in, typename T_out>
void swiglu_dynamic_quant_impl(
    const at::Tensor& tokens,
    const at::Tensor& smooth_scale,
    const c10::optional<at::Tensor>& expert_ids,
    at::Tensor& quant_tokens,
    at::Tensor& per_token_scale,
    const int32_t* desc_ptr,
    bool mx) {

    auto& queue =
        c10::xpu::getCurrentXPUStream(tokens.device().index()).queue();

    auto tokens_ptr = reinterpret_cast<T_in*>(tokens.data_ptr());
    auto smooth_scale_ptr = smooth_scale.data_ptr<float>();
    auto quant_tokens_ptr = reinterpret_cast<T_out*>(quant_tokens.data_ptr());
    float* per_token_scale_ptr = mx ? nullptr : per_token_scale.data_ptr<float>();
    uint8_t* mx_scale_ptr = mx ? static_cast<uint8_t*>(per_token_scale.data_ptr()) : nullptr;

    const int hidden_size = tokens.size(1) / 2;
    const int num_rows = tokens.size(0);

    // A null id pointer means "one shared smooth vector". It selects the
    // HAS_EXPERTS instantiation below, so the expert lookup is absent from the
    // shared-smooth device code rather than being a kernel argument the
    // compiler cannot fold.
    const int32_t* expert_ids_ptr =
        expert_ids.has_value() ? expert_ids->data_ptr<int32_t>() : nullptr;
    const int ss_stride = expert_ids_ptr ? hidden_size : 0;
    const int n_experts =
        expert_ids_ptr ? static_cast<int>(smooth_scale.size(0)) : 1;

    if (num_rows <= 0 || hidden_size <= 0) {
        return;
    }

    // Universal fallback for hidden sizes the vectorized path cannot tile.
    auto launch_tail = [&](auto experts_tag) {
        using HasExperts = decltype(experts_tag);

        sycl::range<1> GlobalRange(static_cast<size_t>(num_rows) * kTailWgSize);
        sycl::range<1> LocalRange(kTailWgSize);

        struct Kernel {
            T_in* tokens_ptr;
            float* smooth_scale_ptr;
            T_out* quant_tokens_ptr;
            float* per_token_scale_ptr;
            const int32_t* expert_ids_ptr;
            const int32_t* desc_ptr;
            int ss_stride;
            int n_experts;
            int hidden_size;

            auto get(syclex::properties_tag) const {
                return syclex::properties{DEEPKLOX_GRF_PROP(128)};
            }

            [[intel::kernel_args_restrict]] void operator()(
                sycl::nd_item<1> item) const {
                const int row = static_cast<int>(item.get_group(0));
                const int lid = static_cast<int>(item.get_local_id(0));

                const T_in* gate_row =
                    tokens_ptr + static_cast<size_t>(row) * 2 * hidden_size;
                const T_in* up_row = gate_row + hidden_size;
                const float* ss_row = smooth_scale_ptr;
                int expert_idx = 0;
                if constexpr (HasExperts::value) {
                    expert_idx = expert_ids_ptr[row];
                    if (expert_idx < 0 || expert_idx >= n_experts) {
                        return;
                    }
                    ss_row += static_cast<size_t>(expert_idx) * ss_stride;
                }
                T_out* out_row =
                    quant_tokens_ptr + static_cast<size_t>(row) * hidden_size;

                float thread_max = 0.0f;
                for (int k = lid; k < hidden_size; k += kTailWgSize) {
                    const float x1 = static_cast<float>(gate_row[k]);
                    const float x2 = static_cast<float>(up_row[k]);
                    const float sig = 1.0f / (1.0f + sycl::exp(-x1));
                    thread_max = sycl::fmax(
                        thread_max, sycl::fabs(x1 * sig * x2 * ss_row[k]));
                }

                const float token_max = sycl::reduce_over_group(
                    item.get_group(), thread_max, sycl::maximum<float>());

                float token_scale = token_max / QuantMax<T_out>::value;
                token_scale = (token_scale == 0.0f) ? 1.0f : token_scale;
                if (HasExperts::value && desc_ptr) {
                    store_padded_token_scale(per_token_scale_ptr, desc_ptr, n_experts, row,
                                             expert_idx, token_scale, lid, kTailWgSize);
                } else if (lid == 0) {
                    per_token_scale_ptr[row] = token_scale;
                }
                const float inv_scale = 1.0f / token_scale;

                for (int k = lid; k < hidden_size; k += kTailWgSize) {
                    const float x1 = static_cast<float>(gate_row[k]);
                    const float x2 = static_cast<float>(up_row[k]);
                    const float sig = 1.0f / (1.0f + sycl::exp(-x1));
                    const float q = x1 * sig * x2 * ss_row[k] * inv_scale;
                    if constexpr (std::is_same_v<T_out, int8_t>) {
                        out_row[k] = static_cast<int8_t>(sycl::rint(q));
                    } else {
                        out_row[k] = fast_cvt_float_to_e4m3fn(q);
                    }
                }
            }
        };
        deepklox::nd_launch<
            SwigluDynamicQuantTailKernel<T_in, T_out, HasExperts::value>>(
            queue, sycl::nd_range<1>(GlobalRange, LocalRange),
            Kernel{tokens_ptr, smooth_scale_ptr, quant_tokens_ptr,
                   per_token_scale_ptr, expert_ids_ptr, desc_ptr, ss_stride, n_experts,
                   hidden_size});
    };

    // ITEMS fixes the per-lane register staging window; `wg_size` follows from
    // it so the whole row is covered by one work-group.
    auto launch = [&](auto items_tag, auto experts_tag, auto mx_tag) {
        // Read through the tag type rather than through local `constexpr`
        // variables: g++ (the SYCL host compiler) and the device compiler
        // disagree on whether such locals are captured, which trips SYCL's
        // "unexpected kernel lambda size" assert. Static members are never
        // captured, so both agree.
        using Items = decltype(items_tag);
        using HasExperts = decltype(experts_tag);
        using Mx = decltype(mx_tag);
        using Cache = std::integral_constant<int, kVec * Items::value>;

        const int wg_size = hidden_size / Cache::value;
        const int hd = hidden_size;

        sycl::range<1> GlobalRange(static_cast<size_t>(num_rows) * wg_size);
        sycl::range<1> LocalRange(wg_size);

        struct Kernel {
            T_in* tokens_ptr;
            float* smooth_scale_ptr;
            T_out* quant_tokens_ptr;
            float* per_token_scale_ptr;
            uint8_t* mx_scale_ptr;
            const int32_t* expert_ids_ptr;
            const int32_t* desc_ptr;
            int ss_stride;
            int n_experts;
            int hd;
            int wg_size;

            auto get(syclex::properties_tag) const {
                return syclex::properties{
                    syclex::sub_group_size<kSubGroupSize>,
                    DEEPKLOX_GRF_PROP(128)};
            }

            // MXFP8: the 4 adjacent work-items of each 32 columns share one e8m0 scale,
            // stored at [row, group], or with desc_ptr into the padded A-scale surface (the
            // expert's last row zeroes its padding). Needs wg_size % 4 == 0.
            void store_mx(sycl::nd_item<1> item, T_out* out_row, const float (&cache)[Cache::value],
                          int row, int expert_idx) const {
                const auto sg = item.get_sub_group();
                const int lid = static_cast<int>(item.get_local_id(0));
                const int groups = hd / deepklox::moe::kMxGroup;
                constexpr int kChunks = deepklox::moe::kMxGroup / kVec;
                ExpertRow er{0, -1};
                if (HasExperts::value && desc_ptr) er = expert_row(desc_ptr, row, expert_idx);
#pragma unroll
                for (int j = 0; j < Items::value; ++j) {
                    const int chunk = lid + j * wg_size;
                    float amax = 0.0f;
#pragma unroll
                    for (int v = 0; v < kVec; ++v) amax = sycl::fmax(amax, sycl::fabs(cache[j * kVec + v]));
#pragma unroll
                    for (int x = 1; x < kChunks; x <<= 1)
                        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, x));
                    const uint8_t e8m0 = deepklox::moe::mxfp8_scale_e8m0(amax);
                    const float inv = deepklox::moe::mxfp8_inverse_scale(e8m0);
                    sycl::vec<uint8_t, kVec> ov;
#pragma unroll
                    for (int v = 0; v < kVec; ++v) ov[v] = cvt_float_to_e4m3fn(cache[j * kVec + v] * inv);
                    *reinterpret_cast<sycl::vec<uint8_t, kVec>*>(out_row + chunk * kVec) = ov;
                    if (chunk % kChunks != 0) continue;
                    const int g = chunk / kChunks;
                    if (!(HasExperts::value && desc_ptr)) {
                        mx_scale_ptr[static_cast<int64_t>(row) * groups + g] = e8m0;
                    } else if (er.local >= 0) {
                        const int32_t ld = deepklox::moe::ScaleABlock::rows(er.rows_e);
                        mx_scale_ptr[desc_ptr[n_experts + 1 + expert_idx] +
                                     static_cast<int64_t>(g) * ld + er.local] = e8m0;
                    }
                }
                if (HasExperts::value && desc_ptr && er.local == er.rows_e - 1) {
                    const int32_t* pad_start = desc_ptr + n_experts + 1;
                    deepklox::moe::zero_scale_a_padding(
                        mx_scale_ptr + pad_start[expert_idx], er.rows_e,
                        pad_start[expert_idx + 1] - pad_start[expert_idx], groups, lid, wg_size);
                }
            }

            [[intel::kernel_args_restrict]] void operator()(
                sycl::nd_item<1> item) const {
                const int row = static_cast<int>(item.get_group(0));
                const int lid = static_cast<int>(item.get_local_id(0));

                const T_in* gate_row =
                    tokens_ptr + static_cast<size_t>(row) * 2 * hd;
                const T_in* up_row = gate_row + hd;
                const float* ss_row = smooth_scale_ptr;
                int expert_idx = 0;
                if constexpr (HasExperts::value) {
                    // Uniform across the group, so this exit never splits the
                    // reduce_over_group below.
                    expert_idx = expert_ids_ptr[row];
                    if (expert_idx < 0 || expert_idx >= n_experts) {
                        return;
                    }
                    ss_row += static_cast<size_t>(expert_idx) * ss_stride;
                }
                T_out* out_row = quant_tokens_ptr + static_cast<size_t>(row) * hd;

                using InWide = WideVec<T_in, kVec>;
                using ScaleWide = WideVec<float, kVec>;
                using OutVec = sycl::vec<uint8_t, kVec>;

                float cache[Cache::value];
                float thread_max = 0.0f;

                // Pass 1: load -> swiglu -> smooth -> abs-max, result stays in regs.
                // Loading through WideVec forces one wide LSC message per operand
                // instead of the per-lane gathers IGC emits for scalar accesses.
#pragma unroll
                for (int j = 0; j < Items::value; ++j) {
                    const int base = (lid + j * wg_size) * kVec;
                    const InWide g = *reinterpret_cast<const InWide*>(gate_row + base);
                    const InWide u = *reinterpret_cast<const InWide*>(up_row + base);
                    const ScaleWide ss =
                        *reinterpret_cast<const ScaleWide*>(ss_row + base);
#pragma unroll
                    for (int v = 0; v < kVec; ++v) {
                        const float x1 = static_cast<float>(g.v[v]);
                        const float x2 = static_cast<float>(u.v[v]);
                        // native exp/recip map to the math pipe, same hardware
                        // ops as the esimd::exp + esimd::inv pair this replaces.
                        const float sig =
                            sycl::native::recip(1.0f + sycl::native::exp(-x1));
                        const float s = x1 * sig * x2 * ss.v[v];
                        cache[j * kVec + v] = s;
                        thread_max = sycl::fmax(thread_max, sycl::fabs(s));
                    }
                }

                if constexpr (Mx::value) {
                    store_mx(item, out_row, cache, row, expert_idx);
                    return;
                }
                const float token_max = sycl::reduce_over_group(
                    item.get_group(), thread_max, sycl::maximum<float>());

                float token_scale = token_max / QuantMax<T_out>::value;
                token_scale = (token_scale == 0.0f) ? 1.0f : token_scale;
                if (HasExperts::value && desc_ptr) {
                    store_padded_token_scale(per_token_scale_ptr, desc_ptr, n_experts, row,
                                             expert_idx, token_scale, lid, wg_size);
                } else if (lid == 0) {
                    per_token_scale_ptr[row] = token_scale;
                }
                const float inv_scale = 1.0f / token_scale;

                // Pass 2: regs -> quant -> store, the source row is never re-read.
                // int8 stores stay scalar (IGC merges them); the fp8 path must be
                // merged by hand or the conversion blocks that merge and costs
                // roughly 4x bandwidth.
#pragma unroll
                for (int j = 0; j < Items::value; ++j) {
                    const int base = (lid + j * wg_size) * kVec;
                    if constexpr (std::is_same_v<T_out, int8_t>) {
#pragma unroll
                        for (int v = 0; v < kVec; ++v) {
                            out_row[base + v] = static_cast<int8_t>(
                                sycl::rint(cache[j * kVec + v] * inv_scale));
                        }
                    } else {
                        OutVec ov;
#pragma unroll
                        for (int v = 0; v < kVec; ++v) {
                            ov[v] = cvt_float_to_e4m3fn(cache[j * kVec + v] * inv_scale);
                        }
                        *reinterpret_cast<OutVec*>(out_row + base) = ov;
                    }
                }
            }
        };
        deepklox::nd_launch<SwigluDynamicQuantKernel<
            T_in, T_out, Items::value, HasExperts::value, Mx::value>>(
            queue, sycl::nd_range<1>(GlobalRange, LocalRange),
            Kernel{tokens_ptr, smooth_scale_ptr, quant_tokens_ptr,
                   per_token_scale_ptr, mx_scale_ptr, expert_ids_ptr, desc_ptr, ss_stride,
                   n_experts, hd, wg_size});
    };

    const int device_max_wg = static_cast<int>(
        queue.get_device().get_info<sycl::info::device::max_work_group_size>());
    const int max_wg = std::min(kMaxWgSize, device_max_wg);

    // Largest per-lane window that still keeps the work-group legal; CACHE stays
    // at most 32 floats so the register staging never spills at SIMD32.
    int best_items = 0;
    // MX: each 32 columns are 4 work-items of one sub-group, so wg_size % 4 == 0.
    const int item_multiple = mx ? deepklox::moe::kMxGroup : kVec;
    for (int c : {1, 2, 4}) {
        if (hidden_size % (item_multiple * c) != 0) continue;
        const int wg = hidden_size / (kVec * c);
        if (wg > max_wg) continue;
        best_items = c;
        if (wg <= kPreferredWgSize) break;
    }

    TORCH_CHECK(!mx || best_items != 0, "swiglu_dynamic_quant: no work-group size of at most ",
                max_wg, " fits MXFP8 output of hidden_size ", hidden_size);
    auto dispatch_items = [&](auto experts_tag, auto mx_tag) {
        switch (best_items) {
            case 1:  return launch(std::integral_constant<int, 1>{}, experts_tag, mx_tag);
            case 2:  return launch(std::integral_constant<int, 2>{}, experts_tag, mx_tag);
            case 4:  return launch(std::integral_constant<int, 4>{}, experts_tag, mx_tag);
            default: return launch_tail(experts_tag);
        }
    };
    auto dispatch_mx = [&](auto experts_tag) {
        if constexpr (std::is_same_v<T_out, uint8_t>) {
            if (mx) return dispatch_items(experts_tag, std::true_type{});
        }
        dispatch_items(experts_tag, std::false_type{});
    };

    if (expert_ids_ptr) {
        dispatch_mx(std::true_type{});
    } else {
        dispatch_mx(std::false_type{});
    }
}

// Outer dispatch macros to select implementation
#define DISPATCH_SWIGLU_QUANT_IMPL(FUNC_NAME, ...) \
    if (in_dtype == at::ScalarType::BFloat16 && out_dtype == at::ScalarType::Char) { \
        FUNC_NAME<bf16, int8_t>(__VA_ARGS__); \
    } else if (in_dtype == at::ScalarType::Half && out_dtype == at::ScalarType::Char) { \
        FUNC_NAME<fp16, int8_t>(__VA_ARGS__); \
    } else if (in_dtype == at::ScalarType::BFloat16 && out_dtype == at::ScalarType::Float8_e4m3fn) { \
        FUNC_NAME<bf16, uint8_t>(__VA_ARGS__); \
    } else if (in_dtype == at::ScalarType::Half && out_dtype == at::ScalarType::Float8_e4m3fn) { \
        FUNC_NAME<fp16, uint8_t>(__VA_ARGS__); \
    } else { \
        TORCH_CHECK(false, "Unsupported in_dtype/out_dtype combination for dynamic quant."); \
    }

} // namespace

void swiglu_dynamic_quant(
    const at::Tensor& tokens,
    const at::Tensor& smooth_scale,
    const c10::optional<at::Tensor>& expert_ids,
    at::Tensor& quant_tokens,
    at::Tensor& per_token_scale,
    const c10::optional<at::Tensor>& expert_scale_desc,
    int64_t group_size) {

    TORCH_CHECK(tokens.is_xpu(), "tokens must be on XPU");
    TORCH_CHECK(smooth_scale.device() == tokens.device() &&
                    quant_tokens.device() == tokens.device() &&
                    per_token_scale.device() == tokens.device(),
                "all tensors must be on the same XPU device");
    // MXFP8 scales and the padded A-scale surface are 2D; checked with the shapes below.
    TORCH_CHECK(
        tokens.dim() == 2 && quant_tokens.dim() == 2 &&
          (group_size != 0 || expert_scale_desc.has_value() || per_token_scale.dim() == 1),
        "tokens and quant_tokens must be 2D and per_token_scale must be 1D");
    const at::DeviceGuard guard(tokens.device());

    // Contiguity checks
    TORCH_CHECK(tokens.is_contiguous(), "tokens must be contiguous");
    TORCH_CHECK(smooth_scale.is_contiguous(), "smooth_scale must be contiguous");
    TORCH_CHECK(quant_tokens.is_contiguous(), "quant_tokens must be contiguous");
    TORCH_CHECK(per_token_scale.is_contiguous(), "per_token_scale must be contiguous");

    // Dtype checks
    TORCH_CHECK(smooth_scale.scalar_type() == at::ScalarType::Float, "smooth_scale must be Float32");
    TORCH_CHECK(group_size == 0 || group_size == deepklox::moe::kMxGroup,
                "group_size must be 0 (per-token) or 32 (MXFP8), got ", group_size);
    const bool mx = group_size != 0;
    if (mx) {
        TORCH_CHECK(quant_tokens.scalar_type() == at::ScalarType::Float8_e4m3fn,
                    "MXFP8 output (group_size 32) needs quant_tokens float8_e4m3fn");
        TORCH_CHECK(per_token_scale.scalar_type() == at::ScalarType::Float8_e8m0fnu,
                    "MXFP8 output (group_size 32) needs per_token_scale float8_e8m0fnu");
    } else {
        TORCH_CHECK(per_token_scale.scalar_type() == at::ScalarType::Float,
                    "per_token_scale must be Float32");
    }

    // Shape checks
    int64_t num_rows = tokens.size(0);
    TORCH_CHECK(num_rows <= INT32_MAX, "num_rows must fit int32");
    int64_t hidden_size2 = tokens.size(1);
    TORCH_CHECK(hidden_size2 % 2 == 0, "tokens hidden dimension must be divisible by 2");
    int64_t hidden_size = hidden_size2 / 2;

    TORCH_CHECK(hidden_size > 0,
                "hidden_size must be positive, got ", hidden_size);
    TORCH_CHECK(hidden_size <= 32256,
                "hidden_size exceeds current SwigluDynamicQuant limit of 32256, got ", hidden_size);

    TORCH_CHECK(quant_tokens.size(0) == num_rows && quant_tokens.size(1) == hidden_size,
                "quant_tokens shape mismatch");
    if (mx) {
        TORCH_CHECK(hidden_size % deepklox::moe::kMxGroup == 0,
                    "MXFP8 output needs hidden_size a multiple of 32, got ", hidden_size);
    }
    const int scale_k = mx ? static_cast<int>(hidden_size / deepklox::moe::kMxGroup) : 1;
    if (!expert_scale_desc.has_value()) {
        if (mx) {
            TORCH_CHECK(per_token_scale.dim() == 2 && per_token_scale.size(0) == num_rows &&
                            per_token_scale.size(1) == scale_k,
                        "per_token_scale must be [num_rows, hidden_size / 32] for MXFP8 output");
        } else {
            TORCH_CHECK(per_token_scale.size(0) == num_rows, "per_token_scale size mismatch");
        }
    }

    if (expert_ids.has_value()) {
        const at::Tensor& ids = *expert_ids;
        TORCH_CHECK(ids.device() == tokens.device(),
                "expert_ids must be on the same XPU device as tokens");
    TORCH_CHECK(ids.dim() == 1, "expert_ids must be 1D");
        TORCH_CHECK(ids.is_contiguous(), "expert_ids must be contiguous");
        TORCH_CHECK(ids.scalar_type() == at::ScalarType::Int, "expert_ids must be Int32");
        TORCH_CHECK(ids.size(0) == num_rows, "expert_ids size mismatch");
        TORCH_CHECK(smooth_scale.dim() == 2 && smooth_scale.size(1) == hidden_size,
                    "smooth_scale must be [num_experts, hidden_size] when expert_ids is given");
    TORCH_CHECK(smooth_scale.size(0) > 0 && smooth_scale.size(0) <= INT32_MAX,
                "num_experts must be positive and fit int32");
    } else {
        TORCH_CHECK(smooth_scale.dim() == 1 && smooth_scale.size(0) == hidden_size,
                    "smooth_scale must be [hidden_size] when expert_ids is omitted");
    }

    // With expert_scale_desc, per_token_scale is moe_gemm's padded A-scale surface; rows in
    // moe_permute order.
    const int32_t* desc_ptr = nullptr;
    if (expert_scale_desc.has_value()) {
        TORCH_CHECK(expert_ids.has_value(), "expert_scale_desc needs expert_ids");
        const at::Tensor& desc = *expert_scale_desc;
        const int64_t E = smooth_scale.size(0);
        TORCH_CHECK(desc.device() == tokens.device() && desc.is_contiguous() &&
                        desc.scalar_type() == at::ScalarType::Int && desc.dim() == 2 &&
                        desc.size(0) == 2 && desc.size(1) == E + 1,
                    "expert_scale_desc must be contiguous int32 [2, num_experts + 1] on "
                    "tokens' device");
        const int64_t need =
            deepklox::moe::ScaleABlock{scale_k, static_cast<int>(per_token_scale.element_size())}
                .max_elems<int64_t>(num_rows, E);
        TORCH_CHECK(need < INT32_MAX, "the padded A-scale surface (", need,
                    " elements) must fit int32");
        TORCH_CHECK(per_token_scale.numel() >= need,
                    "per_token_scale must have at least ", need,
                    " elements, the padded surface of ", num_rows, " rows over ", E,
                    " experts");
        // moe_gemm reads a 1D E8M0 a_scale as tensor scaling, so the MX surface stays [1, N].
        TORCH_CHECK(!mx || (per_token_scale.dim() == 2 && per_token_scale.size(0) == 1),
                    "per_token_scale must be [1, N] for the padded MXFP8 surface");
        at::assert_no_overlap(per_token_scale, desc);
        at::assert_no_overlap(quant_tokens, desc);
        desc_ptr = desc.const_data_ptr<int32_t>();
    }

    auto in_dtype = tokens.scalar_type();
    auto out_dtype = quant_tokens.scalar_type();

    DISPATCH_SWIGLU_QUANT_IMPL(swiglu_dynamic_quant_impl,
                               tokens, smooth_scale, expert_ids,
                               quant_tokens, per_token_scale, desc_ptr, mx);
}

} // namespace FLASH_NAMESPACE
