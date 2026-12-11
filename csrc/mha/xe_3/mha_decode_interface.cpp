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

template <
    int HEAD_DIM,
    int HEAD_GROUP,
    int PAGE_SIZE,
    bool IS_CAUSAL,
    bool IS_LOCAL,
    bool IS_SINK,
    bool FULL_FP8,
    bool IS_SPLITKV>
__attribute__((visibility("hidden"))) void dispatch_mha_xe3_decode_dtypes(
    sycl::queue& queue,
    const FLASH_NAMESPACE::Flash_mha_params& args,
    at::ScalarType q_type,
    at::ScalarType kv_type,
    at::ScalarType v_type,
    at::ScalarType out_type,
    bool q_scale_is_block,
    bool k_scale_is_block,
    bool v_scale_is_block,
    bool input_layout_valid);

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

} // namespace

template <
    int HEAD_DIM,
    int HEAD_GROUP,
    int PAGE_SIZE,
    bool IS_CAUSAL,
    bool IS_LOCAL,
    bool IS_SINK,
    bool FULL_FP8,
    bool IS_SPLITKV>
__attribute__((visibility("hidden"))) void dispatch_mha_xe3_decode_dtypes(
    sycl::queue& queue,
    const FLASH_NAMESPACE::Flash_mha_params& args,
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
    TORCH_CHECK(args.head_size == HEAD_DIM &&
                    args.block_size == PAGE_SIZE && args.is_paged == (PAGE_SIZE > 0),
                "XE3 MHA decode compile-time dispatch mismatch");
    TORCH_CHECK(args.num_heads_q % args.num_heads_k == 0 &&
                    args.num_heads_q / args.num_heads_k <= HEAD_GROUP,
                "XE3 MHA decode query/KV head ratio does not match dispatch");
    TORCH_CHECK(input_layout_valid,
                "XE3 MHA decode tensors do not match the required ",
                PAGE_SIZE > 0 ? "paged" : "contiguous [batch, seq, heads, dim]", " KV layout");
    TORCH_CHECK(args.is_varlen_q == args.is_varlen_k &&
                    (!args.is_varlen_q ||
                     (args.cu_seqlens_q != nullptr && args.cu_seqlens_k != nullptr &&
                      args.max_queries == 1)),
                "XE3 MHA decode varlen requires cu_seqlens_q, KV lengths and one query token "
                "per request");
    TORCH_CHECK(!IS_LOCAL && !IS_SINK,
                "XE3 MHA decode API does not support local attention or attention sink");
    TORCH_CHECK(args.num_kv_splits >= 1 &&
                    IS_SPLITKV == (args.num_kv_splits > 1),
                "XE3 MHA decode split-KV dispatch mismatch");
    TORCH_CHECK(out_type == at::ScalarType::BFloat16,
                "XE3 MHA decode API writes bfloat16 output");
    TORCH_CHECK(HEAD_DIM == 64 || HEAD_DIM == 96 || HEAD_DIM == 128 ||
                    HEAD_DIM == 192 || HEAD_DIM == 256 || HEAD_DIM == 512,
                "XE3 MHA decode API does not support head dimension ", HEAD_DIM);
    TORCH_CHECK((HEAD_DIM != 96 && HEAD_DIM != 512) ||
                    (q_type != at::ScalarType::Float4_e2m1fn_x2 &&
                     kv_type != at::ScalarType::Float4_e2m1fn_x2),
                "XE3 MHA decode API does not support e2m1 at head dimension ", HEAD_DIM);
    TORCH_CHECK(HEAD_DIM != 512 || !args.is_varlen_q,
                "XE3 MHA decode API does not support varlen at head dimension 512");
    TORCH_CHECK(args.head_size == args.v_head_size,
                "XE3 MHA decode API requires equal QK and VO head dimensions");
    TORCH_CHECK(!args.q_scale_per_token_per_head,
                "XE3 MHA decode API does not support per-token Q scales");
    // fp16 or bf16 Q against an fp8 K/V cache: the mixed-precision family. bf16 Q runs the bf16
    // MMA (qbf16_kvfp8_e4m3_mmabf16: K/V dequantized to bf16, Q kept in bf16).
    bool const mixed_q16_fp8 =
        (q_type == at::ScalarType::Half || q_type == at::ScalarType::BFloat16) &&
        kv_type == at::ScalarType::Float8_e4m3fn &&
        v_type == at::ScalarType::Float8_e4m3fn;
    bool const base_dtype =
        (q_type == at::ScalarType::BFloat16 &&
         kv_type == at::ScalarType::BFloat16 &&
         v_type == at::ScalarType::BFloat16) ||
        ((q_type == at::ScalarType::Float8_e5m2 ||
          q_type == at::ScalarType::Float8_e4m3fn) &&
         kv_type == q_type && v_type == q_type) ||
        (q_type == at::ScalarType::Float4_e2m1fn_x2 &&
         kv_type == q_type && v_type == at::ScalarType::BFloat16);
    TORCH_CHECK(base_dtype || mixed_q16_fp8,
                "XE3 MHA decode API received an unsupported Q/K/V dtype combination");

    bool const any_block_scale =
        q_scale_is_block || k_scale_is_block || v_scale_is_block;
    if (any_block_scale) {
        TORCH_CHECK(
            q_type == at::ScalarType::Half
                ? (!q_scale_is_block && k_scale_is_block && v_scale_is_block)
                : ((q_type == at::ScalarType::Float8_e5m2 ||
                    q_type == at::ScalarType::Float8_e4m3fn ||
                    q_type == at::ScalarType::Float4_e2m1fn_x2) &&
                   q_scale_is_block && k_scale_is_block && v_scale_is_block),
            "XE3 MHA decode API requires block scales for every MX operand");
    }
    TORCH_CHECK(
        PAGE_SIZE == 0 ||
            (args.block_table != nullptr && args.max_blocks_per_seq > 0 &&
             int64_t(args.max_blocks_per_seq) * PAGE_SIZE >= args.max_keys &&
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
    if (mixed_q16_fp8 && q_type == at::ScalarType::BFloat16) {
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
    fwd_args.is_causal = IS_CAUSAL;
    fwd_args.softmax_scale = args.sm_scale;
    fwd_args.q = args.q;
    fwd_args.k = args.k_cache;
    fwd_args.v = args.v_cache;
    fwd_args.o = args.out;
    fwd_args.stride_q = {static_cast<int>(args.q_stride_seq),
                         static_cast<int>(args.q_stride_heads),
                         static_cast<int>(args.q_stride_batch)};
    // Contiguous K/V (PAGE_SIZE 0) is addressed per sequence by its batch stride.
    fwd_args.stride_k = {static_cast<int>(args.k_stride_seq),
                         static_cast<int>(args.k_stride_heads),
                         PAGE_SIZE > 0 ? 0 : static_cast<int>(args.k_stride_page)};
    fwd_args.stride_v = {static_cast<int>(args.v_stride_seq),
                         static_cast<int>(args.v_stride_heads),
                         PAGE_SIZE > 0 ? 0 : static_cast<int>(args.v_stride_page)};
    fwd_args.stride_o = {static_cast<int>(args.o_stride_seq),
                         static_cast<int>(args.o_stride_heads),
                         static_cast<int>(args.o_stride_batch)};
    fwd_args.descale_q = static_cast<float const*>(q_scale_is_block ? nullptr : args.q_scale);
    fwd_args.descale_k = static_cast<float const*>(k_scale_is_block ? nullptr : args.k_scale);
    fwd_args.descale_v = static_cast<float const*>(v_scale_is_block ? nullptr : args.v_scale);
    fwd_args.block_scale_q = q_scale_is_block ? args.q_scale : nullptr;
    fwd_args.block_scale_k = k_scale_is_block ? args.k_scale : nullptr;
    fwd_args.block_scale_v = v_scale_is_block ? args.v_scale : nullptr;
    fwd_args.page_size = PAGE_SIZE;
    fwd_args.page_table = static_cast<int const*>(args.block_table);
    fwd_args.max_pages_per_seq = args.max_blocks_per_seq;
    fwd_args.kv_pool_rows = args.total_seqlen_k;
    if (args.is_varlen_q) {
        fwd_args.cu_seqlens_q = static_cast<int const*>(args.cu_seqlens_q);
        fwd_args.cu_seqlens_kv = static_cast<int const*>(args.cu_seqlens_k);
    }
    fwd_args.queue = &queue;

    char const* family = args.is_varlen_q
        ? "varlen"
        : (mixed_q16_fp8
               ? "mixed_precision"
               : (any_block_scale ? "mxfp" : "base"));
    Xe3DecodeApiEntry const entry =
        find_xe3_decode_api_entry(HEAD_DIM, family);
    TORCH_CHECK(entry != nullptr,
                "XE3 MHA decode API entry is not built for head_dim=", HEAD_DIM,
                " family=", family);
    std::string error_message;
    fwd_args.error_message = &error_message;
    TORCH_CHECK(entry(fwd_args) == 0,
                "XE3 MHA decode API failed for dtype_q=", dtype_q,
                " dtype_kv=", fwd_args.dtype_kv,
                error_message.empty() ? std::string() : ": " + error_message);
}

namespace FLASH_NAMESPACE {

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
    int num_kv_splits) {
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

    int const batch_size = static_cast<int>(q4.size(0));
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
    if (is_varlen) {
        if (batched_q) {
            cu_seqlens_q = at::arange(batch_size + 1, q.options().dtype(at::kInt));
        }
        if (seqlens_k.has_value()) {
            // seqused_k (cache_seqlens) overrides cu_seqlens_k: the page table locates every
            // request's KV, so only its length is needed, as a device-side cumulative sum.
            TORCH_CHECK(seqlens_k->device() == q.device(),
                        "XE3 MHA decode seqused_k must be on the same device as q");
            TORCH_CHECK(seqlens_k->scalar_type() == at::kInt && seqlens_k->dim() == 1 &&
                            seqlens_k->numel() == batch_size,
                        "XE3 MHA decode seqused_k must be int32 [batch]");
            cu_seqlens_k = at::constant_pad_nd(seqlens_k->cumsum(0, at::kInt), {1, 0});
        }
        for (auto const& [name, cu] : {std::pair{"cu_seqlens_q", &cu_seqlens_q},
                                       std::pair{"cu_seqlens_k", &cu_seqlens_k}}) {
            TORCH_CHECK(cu->has_value(), "XE3 MHA decode varlen requires ", name,
                        cu == &cu_seqlens_k ? " or seqused_k" : "");
            TORCH_CHECK((*cu)->device() == q.device(),
                        "XE3 MHA decode varlen ", name, " must be on the same device as q");
            TORCH_CHECK((*cu)->scalar_type() == at::kInt && (*cu)->dim() == 1 &&
                            (*cu)->numel() == int64_t(batch_size) + 1 && (*cu)->is_contiguous(),
                        "XE3 MHA decode varlen ", name, " must be contiguous int32 [batch + 1]");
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
    // Pages a whole number of pages apart are read as every page_stride-th page of one pool of
    // back-to-back pages. Block scales are indexed by pool row, so they need packed pages.
    int64_t const page_stride = is_paged ? page_stride_in_pages(k_cache) : 1;
    bool const page_stride_valid = page_stride >= 1 &&
        page_stride == page_stride_in_pages(v_cache) &&
        (page_stride == 1 || (!k_scale_is_block && !v_scale_is_block));
    int64_t const page_pool_rows = is_paged && page_stride_valid && k_cache.size(0) > 0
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
    bool const input_layout_valid =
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
                elements_per_storage_unit(out.scalar_type()) == v_head_size &&
        num_heads_kv > 0 && q4.size(2) % num_heads_kv == 0 &&
        page_pool_rows <= std::numeric_limits<int>::max();
    at::Tensor const pool_block_table = input_layout_valid && page_stride > 1
        ? block_table * static_cast<int>(page_stride)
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
    params.max_queries = static_cast<int>(q4.size(1));
    params.max_keys = max_seqlen_k;
    params.total_seqlen_q = batch_size * params.max_queries;
    params.total_seqlen_k = static_cast<int>(page_pool_rows);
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
    params.q_scale_per_token_per_head =
        q_scale.has_value() && !is_block_scale(q_scale, q) &&
        q_scale->dim() >= 2;

    int const q_group_size =
        num_heads_kv > 0 ? num_heads_q / num_heads_kv : 0;
    bool const q_scale_is_block = is_block_scale(q_scale, q);
    // Per-tensor descales are a single fp32 the kernels read from device memory.
    auto valid_scale_layout = [](const std::optional<at::Tensor>& scale, bool is_block) {
        return !scale.has_value() || is_block ||
            (scale->numel() == 1 &&
             scale->scalar_type() == at::ScalarType::Float);
    };
    TORCH_CHECK(valid_scale_layout(q_scale, q_scale_is_block) &&
                    valid_scale_layout(k_scale, k_scale_is_block) &&
                    valid_scale_layout(v_scale, v_scale_is_block),
                "XE3 MHA decode API supports only FP32 per-tensor scales or E8M0 block scales "
                "with the rank of the operand they scale");
    bool const is_fp8_q =
        !q_scale_is_block &&
        (q.scalar_type() == at::ScalarType::Float8_e5m2 ||
         q.scalar_type() == at::ScalarType::Float8_e4m3fn);

    DISPATCH_MHA_HEAD_DIM(head_size, HEAD_DIM, [&] {
        DISPATCH_MHA_PAGE_SIZE(page_size, PAGE_SIZE, [&] {
            DISPATCH_HEAD_GROUP_NUM(q_group_size, HEAD_GROUP, [&] {
                DISPATCH_BOOLEAN_FLAG(is_causal, IS_CAUSAL, [&] {
                    DISPATCH_BOOLEAN_FLAG(is_local, IS_LOCAL, [&] {
                        DISPATCH_BOOLEAN_FLAG(is_sink, IS_SINK, [&] {
                            DISPATCH_BOOLEAN_FLAG(is_fp8_q, FULL_FP8, [&] {
                                DISPATCH_BOOLEAN_FLAG(
                                    num_kv_splits > 1,
                                    IS_SPLITKV,
                                    [&] {
                                        dispatch_mha_xe3_decode_dtypes<
                                            HEAD_DIM,
                                            HEAD_GROUP,
                                            PAGE_SIZE,
                                            IS_CAUSAL,
                                            IS_LOCAL,
                                            IS_SINK,
                                            FULL_FP8,
                                            IS_SPLITKV>(
                                                queue,
                                                params,
                                                q.scalar_type(),
                                                k_cache.scalar_type(),
                                                v_cache.scalar_type(),
                                                out.scalar_type(),
                                                q_scale_is_block,
                                                k_scale_is_block,
                                                v_scale_is_block,
                                                input_layout_valid);
                                    });
                            });
                        });
                    });
                });
            });
        });
    });
    if (!out_run.is_same(out4)) {
        out4.copy_(out_run);
    }
}

} // namespace FLASH_NAMESPACE
