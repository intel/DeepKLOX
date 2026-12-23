/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#include <torch/extension.h>

#include <cmath>
#include <limits>
#include <optional>
#include <string>

#include "../../flash.h"
#include "../../utils.h"
#include "mha_fwd_api.hpp"

using Xe3DecodeApiEntry = int (*)(
    MHA_NAMESPACE::device::FmhaFwdArguments const&);
Xe3DecodeApiEntry find_xe3_decode_api_entry(int head_dim, char const* family);

namespace {

using MHA_NAMESPACE::device::FmhaFwdArguments;

int elements_per_storage_unit(at::ScalarType type) {
    return type == at::ScalarType::Float4_e2m1fn_x2 ? 2 : 1;
}

// An E8M0 block scale has the rank of the operand it scales, with the scaled dim divided by 32.
bool is_block_scale(const std::optional<at::Tensor>& scale, const at::Tensor& data) {
    return scale.has_value() &&
        scale->scalar_type() == at::ScalarType::Float8_e8m0fnu &&
        scale->dim() == data.dim();
}

// Page stride of a [num_pages, page_size, heads, dim] cache in whole pages, 0 if not a multiple.
// vLLM's [num_pages, 2, page_size, heads, dim] cache gives K/V views with a stride of 2 pages.
int64_t page_stride_in_pages(const at::Tensor& cache) {
    int64_t const page_elems = cache.size(1) * cache.stride(1);
    if (page_elems <= 0) {
        return 0;
    }
    if (cache.size(0) <= 1) {
        return 1;
    }
    return cache.stride(0) % page_elems == 0 ? cache.stride(0) / page_elems : 0;
}

constexpr at::ScalarType kDecodeOutType = at::ScalarType::BFloat16;

// Head dims the decode kernels take: equal QK/VO, e2m1 not at 96 or 512, varlen not at 512.
constexpr bool decode_head_dims_supported(int64_t qk, int64_t vo, bool is_varlen, bool is_e2m1) {
    bool const known = qk == 64 || qk == 96 || qk == 128 || qk == 192 || qk == 256 || qk == 512;
    return known && qk == vo && !(is_e2m1 && (qk == 96 || qk == 512)) && !(is_varlen && qk == 512);
}

constexpr bool decode_mask_supported(bool is_local, bool is_sink) {
    return !is_local && !is_sink;
}

// fp16 or bf16 Q against an fp8 K/V cache: the mixed-precision family.
bool decode_mixed_q16_fp8(at::ScalarType q, at::ScalarType k, at::ScalarType v) {
    return (q == at::ScalarType::Half || q == at::ScalarType::BFloat16) &&
        k == at::ScalarType::Float8_e4m3fn && v == at::ScalarType::Float8_e4m3fn;
}

// bf16 Q against fp8 K/V runs the bf16 MMA (K/V dequantized to bf16), which needs the K/V descales.
bool decode_bf16_q_fp8_kv(at::ScalarType q, at::ScalarType k, at::ScalarType v) {
    return q == at::ScalarType::BFloat16 && decode_mixed_q16_fp8(q, k, v);
}

bool decode_dtypes_supported(at::ScalarType q, at::ScalarType k, at::ScalarType v) {
    bool const base_dtype =
        (q == at::ScalarType::BFloat16 && k == at::ScalarType::BFloat16 &&
         v == at::ScalarType::BFloat16) ||
        ((q == at::ScalarType::Float8_e5m2 || q == at::ScalarType::Float8_e4m3fn) && k == q &&
         v == q) ||
        (q == at::ScalarType::Float4_e2m1fn_x2 && k == q && v == at::ScalarType::BFloat16);
    return base_dtype || decode_mixed_q16_fp8(q, k, v);
}

// MX operands carry block scales together: fp16 Q with MX K/V, or MX Q, K and V.
bool decode_block_scales_valid(at::ScalarType q, bool q_block, bool k_block, bool v_block) {
    if (!q_block && !k_block && !v_block) {
        return true;
    }
    return q == at::ScalarType::Half
        ? (!q_block && k_block && v_block)
        : ((q == at::ScalarType::Float8_e5m2 || q == at::ScalarType::Float8_e4m3fn ||
            q == at::ScalarType::Float4_e2m1fn_x2) &&
           q_block && k_block && v_block);
}

// Per-tensor descales are a single fp32 the kernels read from device memory.
bool scale_layout_valid(const std::optional<at::Tensor>& scale, bool is_block) {
    return !scale.has_value() || is_block ||
        (scale->numel() == 1 && scale->scalar_type() == at::ScalarType::Float);
}

bool is_per_token_q_scale(const std::optional<at::Tensor>& q_scale, const at::Tensor& q) {
    return q_scale.has_value() && !is_block_scale(q_scale, q) && q_scale->dim() >= 2;
}

// A paged cache is read as every page_stride-th page of one pool of back-to-back pages with
// `rows` rows; layout_valid says whether the kernels take the Q/K/V/O layout.
struct DecodeKvPool {
    int64_t page_stride;
    int64_t rows;
    bool layout_valid;
};

DecodeKvPool decode_kv_pool(
    const at::Tensor& q4,
    const at::Tensor& out4,
    const at::Tensor& k_cache,
    const at::Tensor& v_cache,
    const at::Tensor& block_table,
    int64_t batch_size,
    int max_seqlen_q,
    int max_seqlen_k,
    bool is_paged,
    bool k_scale_is_block,
    bool v_scale_is_block,
    int64_t head_size,
    int64_t v_head_size) {
    int64_t const page_size = is_paged ? k_cache.size(1) : 0;
    int64_t const num_heads_kv = k_cache.size(2);
    // Block scales are indexed by pool row, so they need packed pages.
    int64_t const page_stride = is_paged ? page_stride_in_pages(k_cache) : 1;
    bool const page_stride_valid = page_stride >= 1 &&
        page_stride == page_stride_in_pages(v_cache) &&
        (page_stride == 1 || (!k_scale_is_block && !v_scale_is_block));
    int64_t const rows = is_paged && page_stride_valid && k_cache.size(0) > 0
        ? ((k_cache.size(0) - 1) * page_stride + 1) * k_cache.size(1)
        : 0;
    bool const kv_layout_valid = is_paged
        ? (block_table.scalar_type() == at::kInt &&
           block_table.dim() == 2 && block_table.size(0) == batch_size &&
           block_table.stride(1) == 1 &&
           block_table.stride(0) == block_table.size(1) &&
           page_stride_valid &&
           block_table.size(1) * page_size >= max_seqlen_k)
        // Contiguous [batch, seq, heads, dim] K/V; the kernels take an int batch stride.
        : (k_cache.size(0) == batch_size && k_cache.size(1) >= max_seqlen_k &&
           k_cache.stride(0) * elements_per_storage_unit(k_cache.scalar_type()) <=
               std::numeric_limits<int>::max() &&
           v_cache.stride(0) * elements_per_storage_unit(v_cache.scalar_type()) <=
               std::numeric_limits<int>::max());
    bool const layout_valid =
        kv_layout_valid &&
        k_cache.size(0) == v_cache.size(0) &&
        k_cache.size(1) == v_cache.size(1) &&
        k_cache.size(2) == v_cache.size(2) &&
        k_cache.size(3) *
                elements_per_storage_unit(k_cache.scalar_type()) == head_size &&
        q4.size(0) == out4.size(0) && q4.size(1) == out4.size(1) &&
        q4.size(1) == max_seqlen_q &&
        q4.size(2) == out4.size(2) &&
        q4.stride(3) == 1 && k_cache.stride(3) == 1 &&
        v_cache.stride(3) == 1 && out4.stride(3) == 1 &&
        out4.size(3) *
                elements_per_storage_unit(out4.scalar_type()) == v_head_size &&
        num_heads_kv > 0 && q4.size(2) % num_heads_kv == 0 &&
        rows <= std::numeric_limits<int>::max();
    return {page_stride, rows, layout_valid};
}

} // namespace

__attribute__((visibility("hidden"))) void dispatch_mha_xe3_decode_dtypes(
    sycl::queue& queue,
    const FLASH_NAMESPACE::Flash_mha_params& args,
    int head_dim,
    int head_group,
    int page_size,
    bool is_causal,
    bool is_local,
    bool is_sink,
    bool is_splitkv,
    at::ScalarType q_type,
    at::ScalarType kv_type,
    at::ScalarType v_type,
    at::ScalarType out_type,
    bool q_scale_is_block,
    bool k_scale_is_block,
    bool v_scale_is_block,
    bool input_layout_valid) {
    TORCH_CHECK(args.q != nullptr && args.k_cache != nullptr &&
                    args.v_cache != nullptr && args.out != nullptr,
                "XE3 MHA decode received a null tensor pointer");
    TORCH_CHECK(args.batch_size > 0 && args.num_heads_q > 0 &&
                    args.num_heads_k > 0 && args.max_queries > 0 &&
                    args.max_keys > 0 && args.head_size > 0 &&
                    args.v_head_size > 0,
                "XE3 MHA decode dimensions must be positive");
    TORCH_CHECK(args.head_size == head_dim &&
                    args.block_size == page_size && args.is_paged == (page_size > 0),
                "XE3 MHA decode compile-time dispatch mismatch");
    TORCH_CHECK(args.num_heads_q % args.num_heads_k == 0 &&
                    args.num_heads_q / args.num_heads_k <= head_group,
                "XE3 MHA decode query/KV head ratio does not match dispatch");
    TORCH_CHECK(input_layout_valid,
                "XE3 MHA decode tensors do not match the required ",
                page_size > 0 ? "paged" : "contiguous [batch, seq, heads, dim]", " KV layout");
    TORCH_CHECK(args.is_varlen_q == args.is_varlen_k &&
                    (!args.is_varlen_q ||
                     (args.cu_seqlens_q != nullptr &&
                      (args.cu_seqlens_k != nullptr || args.seqlens_k != nullptr) &&
                      args.max_queries == 1)),
                "XE3 MHA decode varlen requires cu_seqlens_q, KV lengths and one query token "
                "per request");
    TORCH_CHECK(decode_mask_supported(is_local, is_sink),
                "XE3 MHA decode API does not support local attention or attention sink");
    TORCH_CHECK(args.num_kv_splits >= 1 &&
                    is_splitkv == (args.num_kv_splits > 1),
                "XE3 MHA decode split-KV dispatch mismatch");
    TORCH_CHECK(out_type == kDecodeOutType,
                "XE3 MHA decode API writes bfloat16 output");
    TORCH_CHECK(decode_head_dims_supported(
                    head_dim, args.v_head_size, args.is_varlen_q,
                    q_type == at::ScalarType::Float4_e2m1fn_x2 ||
                        kv_type == at::ScalarType::Float4_e2m1fn_x2),
                "XE3 MHA decode API does not support head dimension ", head_dim,
                " (v_head_size ", args.v_head_size, ", varlen ", args.is_varlen_q,
                "; e2m1 is not supported at 96 or 512, varlen not at 512)");
    TORCH_CHECK(!args.q_scale_per_token_per_head,
                "XE3 MHA decode API does not support per-token Q scales");
    bool const mixed_q16_fp8 = decode_mixed_q16_fp8(q_type, kv_type, v_type);
    TORCH_CHECK(decode_dtypes_supported(q_type, kv_type, v_type),
                "XE3 MHA decode API received an unsupported Q/K/V dtype combination");

    bool const any_block_scale =
        q_scale_is_block || k_scale_is_block || v_scale_is_block;
    TORCH_CHECK(decode_block_scales_valid(q_type, q_scale_is_block, k_scale_is_block,
                                          v_scale_is_block),
                "XE3 MHA decode API requires block scales for every MX operand");
    TORCH_CHECK(
        page_size == 0 ||
            (args.block_table != nullptr && args.max_blocks_per_seq > 0 &&
             int64_t(args.max_blocks_per_seq) * page_size >= args.max_keys &&
             args.total_seqlen_k >= args.max_keys),
        "XE3 MHA decode page table or physical KV pool is too small");

    auto dtype_name = [](at::ScalarType type, bool block_scaled) {
        switch (type) {
            case at::ScalarType::BFloat16: return std::string("bf16");
            case at::ScalarType::Half: return std::string("fp16");
            case at::ScalarType::Float8_e5m2:
                return block_scaled ? std::string("mxfp8_e5m2")
                                    : std::string("fp8_e5m2");
            case at::ScalarType::Float8_e4m3fn:
                return block_scaled ? std::string("mxfp8_e4m3")
                                    : std::string("fp8_e4m3");
            case at::ScalarType::Float4_e2m1fn_x2:
                return block_scaled ? std::string("mxfp4_e2m1")
                                    : std::string("fp4_e2m1");
            default:
                TORCH_CHECK(false, "Unsupported XE3 MHA decode dtype: ",
                            c10::toString(type));
                return std::string();
        }
    };

    std::string const dtype_q = dtype_name(q_type, q_scale_is_block);
    std::string const dtype_kv = dtype_name(kv_type, k_scale_is_block);
    FmhaFwdArguments fwd_args;
    fwd_args.dtype_q = dtype_q;
    if (dtype_kv != dtype_q) {
        fwd_args.dtype_kv = dtype_kv;
    }
    if (decode_bf16_q_fp8_kv(q_type, kv_type, v_type)) {
        TORCH_CHECK(args.k_scale != nullptr && args.v_scale != nullptr,
                    "XE3 MHA decode bf16 Q with fp8 K/V requires k_descale and v_descale");
        fwd_args.mma_dtype = "bf16";
    }
    fwd_args.batch = args.batch_size;
    fwd_args.num_heads_q = args.num_heads_q;
    fwd_args.num_heads_kv = args.num_heads_k;
    fwd_args.seq_len_qo = args.max_queries;
    fwd_args.seq_len_kv = args.max_keys;
    fwd_args.head_size_qk = args.head_size;
    fwd_args.head_size_vo = args.v_head_size;
    fwd_args.is_causal = is_causal;
    fwd_args.softmax_scale = args.sm_scale;
    fwd_args.q = args.q;
    fwd_args.k = args.k_cache;
    fwd_args.v = args.v_cache;
    fwd_args.o = args.out;
    fwd_args.stride_q = {static_cast<int>(args.q_stride_seq),
                         static_cast<int>(args.q_stride_heads),
                         static_cast<int>(args.q_stride_batch)};
    // Contiguous K/V (page_size 0) is addressed per sequence by its batch stride.
    fwd_args.stride_k = {static_cast<int>(args.k_stride_seq),
                         static_cast<int>(args.k_stride_heads),
                         page_size > 0 ? 0 : static_cast<int>(args.k_stride_page)};
    fwd_args.stride_v = {static_cast<int>(args.v_stride_seq),
                         static_cast<int>(args.v_stride_heads),
                         page_size > 0 ? 0 : static_cast<int>(args.v_stride_page)};
    fwd_args.stride_o = {static_cast<int>(args.o_stride_seq),
                         static_cast<int>(args.o_stride_heads),
                         static_cast<int>(args.o_stride_batch)};
    fwd_args.descale_q = static_cast<float const*>(q_scale_is_block ? nullptr : args.q_scale);
    fwd_args.descale_k = static_cast<float const*>(k_scale_is_block ? nullptr : args.k_scale);
    fwd_args.descale_v = static_cast<float const*>(v_scale_is_block ? nullptr : args.v_scale);
    fwd_args.block_scale_q = q_scale_is_block ? args.q_scale : nullptr;
    fwd_args.block_scale_k = k_scale_is_block ? args.k_scale : nullptr;
    fwd_args.block_scale_v = v_scale_is_block ? args.v_scale : nullptr;
    fwd_args.page_size = page_size;
    fwd_args.page_table = static_cast<int const*>(args.block_table);
    fwd_args.max_pages_per_seq = args.max_blocks_per_seq;
    fwd_args.kv_pool_rows = args.total_seqlen_k;
    if (args.is_varlen_q) {
        fwd_args.cu_seqlens_q = static_cast<int const*>(args.cu_seqlens_q);
        fwd_args.cu_seqlens_kv = static_cast<int const*>(args.cu_seqlens_k);
        fwd_args.seqused_kv = static_cast<int const*>(args.seqlens_k);
        fwd_args.pd_mixed = args.pd_mixed;
    }
    fwd_args.queue = &queue;

    char const* family = args.is_varlen_q
        ? "varlen"
        : (mixed_q16_fp8
               ? "mixed_precision"
               : (any_block_scale ? "mxfp" : "base"));
    Xe3DecodeApiEntry const entry =
        find_xe3_decode_api_entry(head_dim, family);
    TORCH_CHECK(entry != nullptr,
                "XE3 MHA decode API entry is not built for head_dim=", head_dim,
                " family=", family);
    std::string error_message;
    fwd_args.error_message = &error_message;
    TORCH_CHECK(entry(fwd_args) == 0,
                "XE3 MHA decode API failed for dtype_q=", dtype_q,
                " dtype_kv=", fwd_args.dtype_kv,
                error_message.empty() ? std::string() : ": " + error_message);
}

namespace FLASH_NAMESPACE {

// Whether the varlen decode launch takes a paged batch of packed [tokens, heads, dim] Q/O.
bool mha_xe3_decode_varlen_supported(
    const at::Tensor& q,
    const at::Tensor& out,
    const at::Tensor& k_cache,
    const at::Tensor& v_cache,
    const at::Tensor& block_table,
    int max_seqlen_k,
    const std::optional<at::Tensor>& q_scale,
    const std::optional<at::Tensor>& k_scale,
    const std::optional<at::Tensor>& v_scale,
    bool is_local,
    bool is_sink) {
    namespace fmha = MHA_NAMESPACE::device;
    if (q.dim() != 3 || out.dim() != 3 || k_cache.dim() != 4 || v_cache.dim() != 4 ||
        block_table.dim() != 2) {
        return false;
    }
    int const q_storage = elements_per_storage_unit(q.scalar_type());
    int const o_storage = elements_per_storage_unit(out.scalar_type());
    int const k_storage = elements_per_storage_unit(k_cache.scalar_type());
    int const v_storage = elements_per_storage_unit(v_cache.scalar_type());
    int64_t const num_heads_q = q.size(1);
    int64_t const num_heads_kv = k_cache.size(2);
    int64_t const head_size = q.size(2) * q_storage;
    int64_t const v_head_size = v_cache.size(3) * v_storage;
    bool const q_scale_is_block = is_block_scale(q_scale, q);
    bool const k_scale_is_block = is_block_scale(k_scale, k_cache);
    bool const v_scale_is_block = is_block_scale(v_scale, v_cache);
    DecodeKvPool const kv_pool = decode_kv_pool(
        q.unsqueeze(1), out.unsqueeze(1), k_cache, v_cache, block_table, block_table.size(0),
        /*max_seqlen_q=*/1, max_seqlen_k, /*is_paged=*/true, k_scale_is_block, v_scale_is_block,
        head_size, v_head_size);
    if (!kv_pool.layout_valid ||
        !fmha::fmha_decode_varlen_pool_fits(kv_pool.rows, head_size)) {
        return false;
    }
    // Strides as the decode interface hands them to the launch.
    fmha::FmhaFwdStride const stride_k{static_cast<int>(k_cache.stride(1) * k_storage),
                                      static_cast<int>(k_cache.stride(2) * k_storage), 0};
    fmha::FmhaFwdStride const stride_v{static_cast<int>(v_cache.stride(1) * v_storage),
                                      static_cast<int>(v_cache.stride(2) * v_storage), 0};
    bool const kv_nhd = fmha::fmha_is_nhd(stride_k, static_cast<int>(num_heads_kv));
    at::ScalarType const q_type = q.scalar_type();
    at::ScalarType const k_type = k_cache.scalar_type();
    at::ScalarType const v_type = v_cache.scalar_type();
    return num_heads_q / num_heads_kv <= kMhaMaxHeadGroupNum &&
        decode_mask_supported(is_local, is_sink) &&
        decode_head_dims_supported(head_size, v_head_size, /*is_varlen=*/true,
                                   q_type == at::ScalarType::Float4_e2m1fn_x2 ||
                                       k_type == at::ScalarType::Float4_e2m1fn_x2) &&
        out.scalar_type() == kDecodeOutType && decode_dtypes_supported(q_type, k_type, v_type) &&
        (!decode_bf16_q_fp8_kv(q_type, k_type, v_type) ||
         (k_scale.has_value() && v_scale.has_value())) &&
        scale_layout_valid(q_scale, q_scale_is_block) &&
        scale_layout_valid(k_scale, k_scale_is_block) &&
        scale_layout_valid(v_scale, v_scale_is_block) && !is_per_token_q_scale(q_scale, q) &&
        decode_block_scales_valid(q_type, q_scale_is_block, k_scale_is_block, v_scale_is_block) &&
        fmha::fmha_decode_varlen_qo_packed(q.stride(1) * q_storage, q.stride(0) * q_storage,
                                          num_heads_q, head_size) &&
        fmha::fmha_decode_varlen_qo_packed(out.stride(1) * o_storage, out.stride(0) * o_storage,
                                          num_heads_q, head_size) &&
        fmha::fmha_decode_varlen_kv_packed(stride_k, kv_nhd, num_heads_kv, head_size,
                                          kv_pool.rows) &&
        fmha::fmha_decode_varlen_kv_packed(stride_v, kv_nhd, num_heads_kv, head_size,
                                          kv_pool.rows);
}

void mha_xe3_decode_interface(
    sycl::queue& queue,
    const at::Tensor& q,
    const at::Tensor& k_cache,
    const at::Tensor& v_cache,
    at::Tensor& out,
    std::optional<at::Tensor> out_accum,
    std::optional<at::Tensor> exp_sums_accum,
    std::optional<at::Tensor> max_logits_accum,
    at::Tensor& softmax_lse,
    const at::Tensor& block_table,
    std::optional<at::Tensor> cu_seqlens_q,
    std::optional<at::Tensor> cu_seqlens_k,
    std::optional<at::Tensor> seqlens_k,
    int max_seqlen_q,
    int max_seqlen_k,
    std::optional<at::Tensor> q_scale,
    std::optional<at::Tensor> k_scale,
    std::optional<at::Tensor> v_scale,
    std::optional<double> sm_scale,
    std::optional<at::Tensor> sm_sink_,
    int window_size_left,
    int window_size_right,
    bool is_varlen_q,
    bool is_varlen_k,
    bool is_paged,
    bool is_causal,
    bool is_local,
    bool is_sink,
    int num_kv_splits,
    bool pd_mixed = false) {
    bool const is_varlen = is_varlen_q || is_varlen_k;
    TORCH_CHECK(is_paged || !is_varlen,
                "XE3 MHA decode varlen requires a paged KV cache (page_table)");
    TORCH_CHECK(is_varlen ? kDeepKLOXMhaVarlenEnabled : kDeepKLOXMhaNonVarlenEnabled,
                "XE3 MHA decode variant was not built. Check DEEPKLOX_MHA_VARLEN.");
    // Per-request KV lengths with a [batch, 1, heads, dim] Q run as varlen, one token per request.
    bool const batched_q = is_varlen && !is_varlen_q;
    TORCH_CHECK(!batched_q ||
                    (q.dim() == 4 && out.dim() == 4 && q.size(1) == 1 && out.size(1) == 1),
                "XE3 MHA decode with per-request KV lengths expects [batch, 1, heads, dim] Q/O "
                "or [tokens, heads, dim] Q/O with cu_seqlens_q");
    TORCH_CHECK(!is_varlen || batched_q || (q.dim() == 3 && out.dim() == 3),
                "XE3 MHA decode varlen expects rank-3 [tokens, heads, dim] Q/O");
    // Varlen decode has one token per request: view Q/O as [batch, 1, heads, dim].
    at::Tensor q4 = is_varlen && !batched_q ? q.unsqueeze(1) : q;
    at::Tensor const out4 = is_varlen && !batched_q ? out.unsqueeze(1) : out;
    TORCH_CHECK(q4.dim() == 4 && k_cache.dim() == 4 &&
                    v_cache.dim() == 4 && out4.dim() == 4,
                "XE3 MHA decode expects rank-4 Q/K/V/O tensors");
    // A head-major Q of several tokens selects kernels that read a GQA group's Q, O and Q block
    // scale rows across heads with one row stride. Keep that kernel (and so the scale layout):
    // run Q and O as packed [batch, heads, seq, dim], copying O back into the caller's tensor.
    bool const head_major_q = q4.size(1) > 1 && q4.stride(1) < q4.size(2) * q4.stride(2);
    auto packed_head_major = [](at::Tensor const& t) {
        return t.stride(2) == t.size(1) * t.stride(1);
    };
    if (head_major_q && !packed_head_major(q4)) {
        // Packed fp4 is copied as bytes.
        bool const fp4 = q.scalar_type() == at::ScalarType::Float4_e2m1fn_x2;
        at::Tensor const packed =
            (fp4 ? q4.view(at::kByte) : q4).transpose(1, 2).contiguous().transpose(1, 2);
        q4 = fp4 ? packed.view(q.scalar_type()) : packed;
    }
    at::Tensor const out_run = head_major_q && !packed_head_major(out4)
        ? at::empty({out4.size(0), out4.size(2), out4.size(1), out4.size(3)}, out4.options())
              .transpose(1, 2)
        : out4;

    TORCH_CHECK(!is_varlen || batched_q || cu_seqlens_q.has_value(),
                "XE3 MHA decode varlen requires cu_seqlens_q");
    int const batch_size = is_varlen && !batched_q
        ? static_cast<int>(cu_seqlens_q->numel() - 1)
        : static_cast<int>(q4.size(0));
    // Only a mixed batch's decode launch sees requests of several query tokens; it skips them.
    TORCH_CHECK(pd_mixed || q4.size(0) == batch_size,
                "XE3 MHA decode varlen expects one query token per request");
    // The kernel and its launcher read the page table and cumulative lengths on q's device
    // without reading their values back, so check placement and extents here.
    if (is_paged) {
        TORCH_CHECK(block_table.defined() && block_table.device() == q.device(),
                    "XE3 MHA decode block_table must be on the same device as q");
        TORCH_CHECK(block_table.scalar_type() == at::kInt && block_table.dim() == 2 &&
                        block_table.size(0) == batch_size && block_table.is_contiguous(),
                    "XE3 MHA decode block_table must be a contiguous int32 "
                    "[batch, max_blocks_per_seq] tensor");
    }
    void* seqused_k_ptr = nullptr;
    if (is_varlen) {
        if (batched_q) {
            cu_seqlens_q = at::arange(batch_size + 1, q.options().dtype(at::kInt));
        }
        auto check_cu = [&](char const* name, std::optional<at::Tensor> const& cu,
                            char const* alternative = "") {
            TORCH_CHECK(cu.has_value(), "XE3 MHA decode varlen requires ", name, alternative);
            TORCH_CHECK(cu->device() == q.device(),
                        "XE3 MHA decode varlen ", name, " must be on the same device as q");
            TORCH_CHECK(cu->scalar_type() == at::kInt && cu->dim() == 1 &&
                            cu->numel() == int64_t(batch_size) + 1 && cu->is_contiguous(),
                        "XE3 MHA decode varlen ", name, " must be contiguous int32 [batch + 1]");
        };
        check_cu("cu_seqlens_q", cu_seqlens_q);
        if (seqlens_k.has_value()) {
            // seqused_k (cache_seqlens) overrides cu_seqlens_k: the page table locates every
            // request's KV, so the kernel reads each length directly.
            TORCH_CHECK(seqlens_k->device() == q.device(),
                        "XE3 MHA decode seqused_k must be on the same device as q");
            TORCH_CHECK(seqlens_k->scalar_type() == at::kInt && seqlens_k->dim() == 1 &&
                            seqlens_k->numel() == batch_size,
                        "XE3 MHA decode seqused_k must be int32 [batch]");
            // The kernel indexes seqused_k through a raw pointer.
            seqlens_k = seqlens_k->contiguous();
            seqused_k_ptr = seqlens_k->data_ptr();
            cu_seqlens_k = std::nullopt;
        } else {
            check_cu("cu_seqlens_k", cu_seqlens_k, " or seqused_k");
        }
    }
    int const num_heads_q = static_cast<int>(q4.size(2));
    int const num_heads_kv = static_cast<int>(k_cache.size(2));
    int const head_size =
        static_cast<int>(q4.size(3)) * elements_per_storage_unit(q.scalar_type());
    int const v_head_size =
        static_cast<int>(v_cache.size(3)) *
        elements_per_storage_unit(v_cache.scalar_type());
    int const page_size = is_paged ? static_cast<int>(k_cache.size(1)) : 0;
    bool const k_scale_is_block = is_block_scale(k_scale, k_cache);
    bool const v_scale_is_block = is_block_scale(v_scale, v_cache);
    DecodeKvPool const kv_pool = decode_kv_pool(
        q4, out4, k_cache, v_cache, block_table, batch_size, max_seqlen_q, max_seqlen_k,
        is_paged, k_scale_is_block, v_scale_is_block, head_size, v_head_size);
    bool const input_layout_valid = kv_pool.layout_valid;
    at::Tensor const pool_block_table = input_layout_valid && kv_pool.page_stride > 1
        ? block_table * static_cast<int>(kv_pool.page_stride)
        : block_table;

    Flash_mha_params params{};
    params.q = q4.data_ptr();
    params.k_cache = k_cache.data_ptr();
    params.v_cache = v_cache.data_ptr();
    params.out = out_run.data_ptr();
    params.out_accum = out_accum.has_value() ? out_accum->data_ptr() : nullptr;
    params.exp_sums_accum =
        exp_sums_accum.has_value() ? exp_sums_accum->data_ptr() : nullptr;
    params.max_logits_accum =
        max_logits_accum.has_value() ? max_logits_accum->data_ptr() : nullptr;
    params.softmax_lse = softmax_lse.data_ptr();
    params.block_table =
        is_paged ? static_cast<int*>(pool_block_table.data_ptr()) : nullptr;
    params.cu_seqlens_q =
        cu_seqlens_q.has_value() ? cu_seqlens_q->data_ptr() : nullptr;
    params.cu_seqlens_k =
        cu_seqlens_k.has_value() ? cu_seqlens_k->data_ptr() : nullptr;
    params.seqlens_k = seqused_k_ptr;
    params.max_queries = static_cast<int>(q4.size(1));
    params.max_keys = max_seqlen_k;
    params.total_seqlen_q = batch_size * params.max_queries;
    params.total_seqlen_k = static_cast<int>(kv_pool.rows);
    params.q_scale = q_scale.has_value() ? q_scale->data_ptr() : nullptr;
    params.k_scale = k_scale.has_value() ? k_scale->data_ptr() : nullptr;
    params.v_scale = v_scale.has_value() ? v_scale->data_ptr() : nullptr;
    params.sm_scale = sm_scale.has_value()
        ? static_cast<float>(*sm_scale)
        : 1.f / std::sqrt(static_cast<float>(head_size));
    params.sm_scale_log2 = params.sm_scale * 1.4426950408889634f;
    params.sm_sink = sm_sink_.has_value() ? sm_sink_->data_ptr() : nullptr;
    params.batch_size = batch_size;
    params.num_heads_q = num_heads_q;
    params.num_heads_k = num_heads_kv;
    params.head_size = head_size;
    params.v_head_size = v_head_size;
    params.max_blocks_per_seq =
        is_paged ? static_cast<int>(block_table.size(1)) : 0;
    params.block_size = page_size;
    params.window_size_left = window_size_left;
    params.window_size_right = window_size_right;
    params.is_varlen_q = is_varlen;
    params.is_varlen_k = is_varlen;
    params.is_paged = is_paged;
    params.num_kv_splits = num_kv_splits;
    params.pd_mixed = pd_mixed;

    int const q_storage = elements_per_storage_unit(q.scalar_type());
    int const o_storage = elements_per_storage_unit(out.scalar_type());
    int const k_storage = elements_per_storage_unit(k_cache.scalar_type());
    int const v_storage = elements_per_storage_unit(v_cache.scalar_type());
    params.q_stride_seq = static_cast<int64_t>(
        q4.size(1) == 1 ? q4.stride(2) : q4.stride(1)) * q_storage;
    params.q_stride_heads = static_cast<int64_t>(q4.stride(2)) * q_storage;
    params.q_stride_batch = static_cast<int64_t>(q4.stride(0)) * q_storage;
    params.o_stride_seq = static_cast<int64_t>(
        out_run.size(1) == 1 ? out_run.stride(2) : out_run.stride(1)) * o_storage;
    params.o_stride_heads = static_cast<int64_t>(out_run.stride(2)) * o_storage;
    params.o_stride_batch = static_cast<int64_t>(out_run.stride(0)) * o_storage;
    params.k_stride_page = static_cast<int64_t>(k_cache.stride(0)) * k_storage;
    params.k_stride_seq = static_cast<int64_t>(k_cache.stride(1)) * k_storage;
    params.k_stride_heads = static_cast<int64_t>(k_cache.stride(2)) * k_storage;
    params.v_stride_page = static_cast<int64_t>(v_cache.stride(0)) * v_storage;
    params.v_stride_seq = static_cast<int64_t>(v_cache.stride(1)) * v_storage;
    params.v_stride_heads = static_cast<int64_t>(v_cache.stride(2)) * v_storage;
    params.q_scale_per_token_per_head = is_per_token_q_scale(q_scale, q);

    int const q_group_size =
        num_heads_kv > 0 ? num_heads_q / num_heads_kv : 0;
    bool const q_scale_is_block = is_block_scale(q_scale, q);
    TORCH_CHECK(scale_layout_valid(q_scale, q_scale_is_block) &&
                    scale_layout_valid(k_scale, k_scale_is_block) &&
                    scale_layout_valid(v_scale, v_scale_is_block),
                "XE3 MHA decode API supports only FP32 per-tensor scales or E8M0 block scales "
                "with the rank of the operand they scale");

    // The DISPATCH_* macros only run their "not built" / "unsupported" checks here.
    int dispatch_head_dim = 0;
    DISPATCH_MHA_HEAD_DIM(head_size, HEAD_DIM, [&] { dispatch_head_dim = HEAD_DIM; });
    int dispatch_page_size = 0;
    DISPATCH_MHA_PAGE_SIZE(page_size, PAGE_SIZE, [&] { dispatch_page_size = PAGE_SIZE; });
    int dispatch_head_group = 0;
    DISPATCH_HEAD_GROUP_NUM(q_group_size, HEAD_GROUP, [&] { dispatch_head_group = HEAD_GROUP; });
    dispatch_mha_xe3_decode_dtypes(
        queue,
        params,
        dispatch_head_dim,
        dispatch_head_group,
        dispatch_page_size,
        is_causal,
        is_local,
        is_sink,
        num_kv_splits > 1,
        q.scalar_type(),
        k_cache.scalar_type(),
        v_cache.scalar_type(),
        out.scalar_type(),
        q_scale_is_block,
        k_scale_is_block,
        v_scale_is_block,
        input_layout_valid);
    if (!out_run.is_same(out4)) {
        out4.copy_(out_run);
    }
}

} // namespace FLASH_NAMESPACE
