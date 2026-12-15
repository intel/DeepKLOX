/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#include <torch/extension.h>

#include <cmath>
#include <limits>
#include <string>

#include "../../namespace_config.h"
#include "../../utils.h"
#include "deepklox_mha_config.h"
#include "flash.h"
#include "mha_fwd_api.hpp"

using Xe3PrefillApiEntry = int (*)(
    MHA_NAMESPACE::device::FmhaFwdArguments const&);
Xe3PrefillApiEntry find_xe3_prefill_api_entry(int head_dim, char const* family);

template <
    int HEAD_DIM,
    int PAGE_SIZE,
    bool IS_PAGED,
    bool IS_VARLEN,
    bool IS_CAUSAL,
    bool IS_LOCAL,
    bool IS_SINK,
    bool RETURN_SOFTMAX_LSE,
    bool FULL_FP8>
__attribute__((visibility("hidden"))) void dispatch_mha_xe3_prefill_dtypes(
    sycl::queue& queue,
    const FLASH_NAMESPACE::Flash_mha_params& args,
    at::ScalarType q_type,
    at::ScalarType kv_type,
    at::ScalarType v_type,
    at::ScalarType out_type,
    bool q_scale_is_block,
    bool k_scale_is_block,
    bool v_scale_is_block,
    bool input_layout_valid,
    bool scale_layout_valid);

namespace {

using MHA_NAMESPACE::device::FmhaFwdArguments;
using MHA_NAMESPACE::device::FmhaFwdStride;

int elements_per_storage_unit(const at::Tensor& tensor) {
    return tensor.scalar_type() == at::ScalarType::Float4_e2m1fn_x2 ? 2 : 1;
}

FmhaFwdStride tensor_stride(
    const at::Tensor& tensor,
    int seq_dim,
    int head_dim,
    int batch_dim) {
    int const elements = elements_per_storage_unit(tensor);
    return {
        static_cast<int>(tensor.stride(seq_dim)) * elements,
        static_cast<int>(tensor.stride(head_dim)) * elements,
        batch_dim < 0 ? 0 : static_cast<int>(tensor.stride(batch_dim)) * elements};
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

// An E8M0 block scale has the rank of the operand it scales, with the scaled dim divided by 32.
bool is_block_scale(const std::optional<at::Tensor>& scale, const at::Tensor& data) {
    return scale.has_value() &&
        scale->scalar_type() == at::ScalarType::Float8_e8m0fnu &&
        scale->dim() == data.dim();
}

} // namespace

template <
    int HEAD_DIM,
    int PAGE_SIZE,
    bool IS_PAGED,
    bool IS_VARLEN,
    bool IS_CAUSAL,
    bool IS_LOCAL,
    bool IS_SINK,
    bool RETURN_SOFTMAX_LSE,
    bool FULL_FP8>
__attribute__((visibility("hidden"))) void dispatch_mha_xe3_prefill_dtypes(
    sycl::queue& queue,
    const FLASH_NAMESPACE::Flash_mha_params& args,
    at::ScalarType q_type,
    at::ScalarType kv_type,
    at::ScalarType v_type,
    at::ScalarType out_type,
    bool q_scale_is_block,
    bool k_scale_is_block,
    bool v_scale_is_block,
    bool input_layout_valid,
    bool scale_layout_valid) {
    TORCH_CHECK((kDeepKLOXMhaVariantEnabled<IS_VARLEN, IS_PAGED>),
                "XE3 MHA prefill variant was not built. "
                "Check DEEPKLOX_MHA_VARLEN and DEEPKLOX_MHA_PAGED.");
    TORCH_CHECK((!IS_PAGED && PAGE_SIZE == 0) ||
                    (IS_PAGED &&
                     (PAGE_SIZE == 16 || PAGE_SIZE == 32 || PAGE_SIZE == 64 ||
                      PAGE_SIZE == 128 || PAGE_SIZE == 256 ||
                      PAGE_SIZE == 512 || PAGE_SIZE == 1024)),
                "Unsupported XE3 MHA prefill page policy: paged=", IS_PAGED,
                ", page_size=", PAGE_SIZE);

    TORCH_CHECK(args.q != nullptr && args.k_cache != nullptr &&
                    args.v_cache != nullptr && args.out != nullptr,
                "XE3 MHA prefill received a null tensor pointer");
    TORCH_CHECK(args.batch_size > 0 && args.total_seqlen_q > 0 &&
                    args.num_heads_q > 0 &&
                    args.num_heads_k > 0 && args.max_queries > 0 &&
                    args.max_keys > 0 && args.head_size > 0 &&
                    args.v_head_size > 0,
                "XE3 MHA prefill dimensions must be positive");
    TORCH_CHECK(args.num_kv_splits == 1,
                "XE3 MHA prefill API does not support split-KV");
    TORCH_CHECK(args.head_size == HEAD_DIM &&
                    args.is_paged == IS_PAGED && args.block_size == PAGE_SIZE,
                "XE3 MHA prefill compile-time dispatch mismatch");
    TORCH_CHECK(args.is_varlen_q == IS_VARLEN &&
                    args.is_varlen_k == IS_VARLEN,
                "XE3 MHA prefill varlen dispatch mismatch");
    TORCH_CHECK(input_layout_valid,
                "XE3 MHA prefill input tensors do not match the required layout");
    TORCH_CHECK(scale_layout_valid,
                "XE3 MHA prefill API requires scalar FP32 or E8M0 block scales");
    TORCH_CHECK(args.num_heads_q % args.num_heads_k == 0,
                "num_heads_q must be divisible by num_heads_kv");
    // fp16 or bf16 Q against an fp8 K/V cache: the mixed-precision family. bf16 Q runs the bf16
    // MMA (qbf16_kvfp8_e4m3_mmabf16: K/V dequantized to bf16, Q kept in bf16).
    bool const q16_fp8_kv =
        (q_type == at::ScalarType::Half || q_type == at::ScalarType::BFloat16) &&
        kv_type == at::ScalarType::Float8_e4m3fn &&
        v_type == at::ScalarType::Float8_e4m3fn;
    TORCH_CHECK(q_type == at::ScalarType::Half
                    ? q16_fp8_kv
                    : (q16_fp8_kv ||
                       (kv_type == q_type &&
                        (kv_type == at::ScalarType::Float4_e2m1fn_x2
                             ? v_type == at::ScalarType::BFloat16
                             : v_type == kv_type))),
                "XE3 MHA prefill API requires matching Q/K/V formats, except "
                "fp16 or bf16 Q with fp8 K/V");
    TORCH_CHECK(q_type == at::ScalarType::Half ||
                    q_type == at::ScalarType::BFloat16 ||
                    q_type == at::ScalarType::Float8_e5m2 ||
                    q_type == at::ScalarType::Float8_e4m3fn ||
                    q_type == at::ScalarType::Float4_e2m1fn_x2,
                "Unsupported XE3 MHA prefill query dtype: ", c10::toString(q_type));
    TORCH_CHECK(out_type == at::ScalarType::BFloat16,
                "XE3 MHA prefill API writes bfloat16 output");
    TORCH_CHECK(!IS_LOCAL && !IS_SINK,
                "XE3 MHA prefill API does not support local attention or attention sink");
    TORCH_CHECK(HEAD_DIM == 64 || HEAD_DIM == 72 || HEAD_DIM == 96 || HEAD_DIM == 128 ||
                    HEAD_DIM == 192 || HEAD_DIM == 256 || HEAD_DIM == 512,
                "XE3 MHA prefill API does not support head dimension ", HEAD_DIM);
    TORCH_CHECK(HEAD_DIM != 512 || !IS_VARLEN,
                "XE3 MHA prefill API does not support varlen at head dimension 512");
    TORCH_CHECK(HEAD_DIM != 72 ||
                    (q_type == at::ScalarType::BFloat16 && !q_scale_is_block &&
                     !k_scale_is_block && !v_scale_is_block),
                "XE3 MHA prefill API supports head dimension 72 for bf16 only");
    TORCH_CHECK((HEAD_DIM != 96 && HEAD_DIM != 512) ||
                    (q_type != at::ScalarType::Float4_e2m1fn_x2 &&
                     kv_type != at::ScalarType::Float4_e2m1fn_x2),
                "XE3 MHA prefill API does not support e2m1 at head dimension ", HEAD_DIM);
    TORCH_CHECK(args.head_size == args.v_head_size,
                "XE3 MHA prefill API requires equal QK and VO head dimensions");
    TORCH_CHECK(!IS_VARLEN ||
                    (args.cu_seqlens_q != nullptr &&
                     args.cu_seqlens_k != nullptr),
                "XE3 MHA prefill API varlen requires cumulative Q/K lengths");
    TORCH_CHECK(!IS_VARLEN || args.seqlens_k == nullptr,
                "XE3 MHA prefill API does not support seqused_k with varlen");
    TORCH_CHECK(!IS_PAGED ||
                    (args.block_table != nullptr && args.max_blocks_per_seq > 0),
                "XE3 MHA paged prefill requires a page table");
    TORCH_CHECK(!IS_PAGED ||
                    (int64_t(args.max_blocks_per_seq) * PAGE_SIZE >= args.max_keys &&
                     args.k_stride_page % (int64_t(PAGE_SIZE) * args.k_stride_seq) == 0 &&
                     args.v_stride_page % (int64_t(PAGE_SIZE) * args.v_stride_seq) == 0),
                "XE3 MHA paged prefill requires whole pages covering the KV length");
    TORCH_CHECK(args.total_seqlen_k >= args.max_keys,
                "XE3 MHA prefill KV pool is shorter than the logical KV length");
    TORCH_CHECK(!args.q_scale_per_token_per_head,
                "XE3 MHA prefill API does not support per-token Q scales");
    TORCH_CHECK(!RETURN_SOFTMAX_LSE,
                "XE3 MHA prefill API does not return softmax LSE");

    auto dtype_name = [](at::ScalarType type, bool block_scaled) {
        switch (type) {
            case at::ScalarType::BFloat16: return std::string("bf16");
            case at::ScalarType::Half: return std::string("fp16");
            case at::ScalarType::Float8_e5m2:
                return block_scaled ? std::string("mxfp8_e5m2") : std::string("fp8_e5m2");
            case at::ScalarType::Float8_e4m3fn:
                return block_scaled ? std::string("mxfp8_e4m3") : std::string("fp8_e4m3");
            case at::ScalarType::Float4_e2m1fn_x2:
                return block_scaled ? std::string("mxfp4_e2m1") : std::string("fp4_e2m1");
            default:
                TORCH_CHECK(false, "Unsupported XE3 MHA prefill dtype: ",
                            c10::toString(type));
                return std::string();
        }
    };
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
            "XE3 MHA prefill API requires block scales for every MX operand");
        TORCH_CHECK(!IS_VARLEN,
                    "XE3 MHA prefill varlen does not support MX block scales");
    }
    std::string const dtype_q = dtype_name(q_type, q_scale_is_block);
    std::string const dtype_kv = dtype_name(kv_type, k_scale_is_block);

    FmhaFwdArguments fwd_args;
    fwd_args.dtype_q = dtype_q;
    if (dtype_kv != dtype_q) {
        fwd_args.dtype_kv = dtype_kv;
    }
    if (q16_fp8_kv && q_type == at::ScalarType::BFloat16) {
        TORCH_CHECK(args.k_scale != nullptr && args.v_scale != nullptr,
                    "XE3 MHA prefill bf16 Q with FP8 K/V requires "
                    "k_descale and v_descale");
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
    fwd_args.stride_k = {static_cast<int>(args.k_stride_seq),
                         static_cast<int>(args.k_stride_heads),
                         IS_PAGED ? 0 : static_cast<int>(args.k_stride_page)};
    fwd_args.stride_v = {static_cast<int>(args.v_stride_seq),
                         static_cast<int>(args.v_stride_heads),
                         IS_PAGED ? 0 : static_cast<int>(args.v_stride_page)};
    fwd_args.stride_o = {static_cast<int>(args.o_stride_seq),
                         static_cast<int>(args.o_stride_heads),
                         static_cast<int>(args.o_stride_batch)};
    fwd_args.descale_q = static_cast<float const*>(q_scale_is_block ? nullptr : args.q_scale);
    fwd_args.fast_exp = args.fast_exp;
    fwd_args.descale_k = static_cast<float const*>(k_scale_is_block ? nullptr : args.k_scale);
    fwd_args.descale_v = static_cast<float const*>(v_scale_is_block ? nullptr : args.v_scale);
    fwd_args.block_scale_q = q_scale_is_block ? args.q_scale : nullptr;
    fwd_args.block_scale_k = k_scale_is_block ? args.k_scale : nullptr;
    fwd_args.block_scale_v = v_scale_is_block ? args.v_scale : nullptr;
    fwd_args.cu_seqlens_q =
        IS_VARLEN ? static_cast<int const*>(args.cu_seqlens_q) : nullptr;
    fwd_args.cu_seqlens_kv =
        IS_VARLEN ? static_cast<int const*>(args.cu_seqlens_k) : nullptr;
    fwd_args.page_size = IS_PAGED ? PAGE_SIZE : 0;
    fwd_args.page_table = IS_PAGED ? static_cast<int const*>(args.block_table) : nullptr;
    fwd_args.max_pages_per_seq = IS_PAGED ? args.max_blocks_per_seq : 0;
    fwd_args.kv_pool_rows = args.total_seqlen_k;
    fwd_args.queue = &queue;

    char const* family = IS_VARLEN
        ? "varlen"
        : (q16_fp8_kv
               ? "mixed_precision"
               : (any_block_scale ? "mxfp" : "base"));
    Xe3PrefillApiEntry const entry = find_xe3_prefill_api_entry(HEAD_DIM, family);
    TORCH_CHECK(entry != nullptr,
                "XE3 MHA prefill API entry is not built for head_dim=", HEAD_DIM,
                " family=", family);
    std::string error_message;
    fwd_args.error_message = &error_message;
    TORCH_CHECK(entry(fwd_args) == 0,
                "XE3 MHA prefill API failed for dtype_q=", dtype_q,
                " dtype_kv=", fwd_args.dtype_kv,
                error_message.empty() ? std::string() : ": " + error_message);
}

namespace FLASH_NAMESPACE {

#ifdef DEEPKLOX_ENABLED_KERNELS_MHA_DECODE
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
    int num_kv_splits);
#endif

void mha_xe3_prefill_interface(
        sycl::queue& queue,
        const at::Tensor& q,
        const at::Tensor& k_cache,
        const at::Tensor& v_cache,
        at::Tensor& out,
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
        bool fast_exp) {
#ifdef DEEPKLOX_ENABLED_KERNELS_MHA_DECODE
    // hdim72 has no decode kernels; its short queries run the prefill kernel. Decode reads
    // contiguous K/V only at fixed length, so contiguous K/V with seqused_k stays here.
    if (!is_varlen_q && (is_paged || !is_varlen_k) && q.dim() == 4 && q.size(1) <= 8 &&
        q.size(-1) != 72) {
        mha_xe3_decode_interface(
            queue,
            q,
            k_cache,
            v_cache,
            out,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            softmax_lse,
            block_table,
            cu_seqlens_q,
            cu_seqlens_k,
            seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            q_scale,
            k_scale,
            v_scale,
            sm_scale,
            sm_sink_,
            window_size_left,
            window_size_right,
            is_varlen_q,
            is_varlen_k,
            is_paged,
            is_causal,
            is_local,
            is_sink,
            num_kv_splits);
        return;
    }
#endif

    bool const is_varlen = is_varlen_q || is_varlen_k;
    int const expected_q_rank = is_varlen ? 3 : 4;
    int const expected_kv_rank = is_paged || !is_varlen ? 4 : 3;
    TORCH_CHECK(q.dim() == expected_q_rank && out.dim() == expected_q_rank &&
                    k_cache.dim() == expected_kv_rank &&
                    v_cache.dim() == expected_kv_rank,
                "XE3 MHA prefill tensor ranks do not match the sequence layout");

    Flash_mha_params params{};
    params.fast_exp = fast_exp;
    int const batch_size = is_varlen_q
        ? (cu_seqlens_q.has_value()
               ? static_cast<int>(cu_seqlens_q->numel() - 1)
               : 0)
        : static_cast<int>(q.size(0));
    int const num_heads_q = static_cast<int>(q.size(is_varlen ? 1 : 2));
    int const num_heads_kv =
        static_cast<int>(k_cache.size(is_paged || !is_varlen ? 2 : 1));
    int const head_size = static_cast<int>(q.size(-1)) *
        elements_per_storage_unit(q);
    int const page_size = is_paged ? static_cast<int>(k_cache.size(1)) : 0;
    bool const q_scale_is_block = is_block_scale(q_scale, q);
    bool const k_scale_is_block = is_block_scale(k_scale, k_cache);
    bool const v_scale_is_block = is_block_scale(v_scale, v_cache);
    // Pages a whole number of pages apart are read as every page_stride-th page of one pool of
    // back-to-back pages. Block scales are indexed by pool row, so they need packed pages.
    int64_t const page_stride = is_paged ? page_stride_in_pages(k_cache) : 1;
    bool const page_stride_valid = page_stride >= 1 &&
        page_stride == page_stride_in_pages(v_cache) &&
        (page_stride == 1 || (!k_scale_is_block && !v_scale_is_block)) &&
        (page_stride == 1 || !is_varlen ||
         (k_cache.stride(1) >= num_heads_kv * k_cache.stride(2) &&
          v_cache.stride(1) >= num_heads_kv * v_cache.stride(2)));
    int const seq_len_kv = is_paged || is_varlen
        ? max_seqlen_k
        : static_cast<int>(k_cache.size(1));
    int const max_queries = is_varlen
        ? max_seqlen_q
        : static_cast<int>(q.size(1));
    bool const q_out_layout_valid =
        q.size(0) == out.size(0) && q.size(1) == out.size(1) &&
        (is_varlen || q.size(2) == out.size(2));
    bool const kv_layout_valid = is_paged
        ? (block_table.device() == q.device() &&
           block_table.scalar_type() == at::kInt && block_table.dim() == 2 &&
           block_table.size(0) == batch_size && block_table.stride(1) == 1 &&
           block_table.stride(0) == block_table.size(1) &&
           k_cache.size(0) == v_cache.size(0) &&
           k_cache.size(1) == page_size && v_cache.size(1) == page_size &&
           k_cache.size(2) == v_cache.size(2) &&
           page_stride_valid &&
           block_table.size(1) * page_size >= max_seqlen_k)
        : (is_varlen
               ? (k_cache.size(0) == v_cache.size(0) &&
                  k_cache.size(1) == v_cache.size(1))
               : (k_cache.size(0) == batch_size &&
                  v_cache.size(0) == batch_size &&
                  k_cache.size(1) == v_cache.size(1) &&
                  k_cache.size(2) == v_cache.size(2)));
    // The launcher reads the cumulative lengths on q's device, so they must live there too.
    auto valid_cu_seqlens = [&](const std::optional<at::Tensor>& cu_seqlens) {
        return cu_seqlens.has_value() && cu_seqlens->device() == q.device() &&
            cu_seqlens->dim() == 1 &&
            cu_seqlens->scalar_type() == at::kInt &&
            cu_seqlens->is_contiguous() &&
            cu_seqlens->numel() == batch_size + 1;
    };
    bool const sequence_lengths_valid = !is_varlen ||
        (is_varlen_q == is_varlen_k &&
         valid_cu_seqlens(cu_seqlens_q) &&
         valid_cu_seqlens(cu_seqlens_k));
    auto valid_scale_layout = [&](const std::optional<at::Tensor>& scale, bool is_block) {
        return !scale.has_value() || is_block ||
            (scale->numel() == 1 &&
             scale->scalar_type() == at::ScalarType::Float);
    };
    bool const scale_layout_valid = valid_scale_layout(q_scale, q_scale_is_block) &&
        valid_scale_layout(k_scale, k_scale_is_block) &&
        valid_scale_layout(v_scale, v_scale_is_block);
    int64_t const kv_pool_rows = is_paged
        ? (page_stride_valid && k_cache.size(0) > 0
               ? ((k_cache.size(0) - 1) * page_stride + 1) * page_size
               : 0)
        : (is_varlen ? int64_t(k_cache.size(0))
                     : int64_t(batch_size) * seq_len_kv);
    bool const input_layout_valid =
        sequence_lengths_valid && q_out_layout_valid && kv_layout_valid &&
        q.size(-1) * elements_per_storage_unit(q) ==
            k_cache.size(-1) * elements_per_storage_unit(k_cache) &&
        out.size(-1) * elements_per_storage_unit(out) ==
            v_cache.size(-1) * elements_per_storage_unit(v_cache) &&
        q.stride(-1) == 1 && k_cache.stride(-1) == 1 &&
        v_cache.stride(-1) == 1 && out.stride(-1) == 1 &&
        num_heads_kv > 0 && num_heads_q % num_heads_kv == 0 &&
        kv_pool_rows <= std::numeric_limits<int>::max();
    at::Tensor const pool_block_table = input_layout_valid && is_paged && page_stride > 1
        ? block_table * static_cast<int>(page_stride)
        : block_table;
    params.q = q.data_ptr();
    params.k_cache = k_cache.data_ptr();
    params.v_cache = v_cache.data_ptr();
    params.out = out.data_ptr();
    params.block_table =
        is_paged ? static_cast<int*>(pool_block_table.data_ptr()) : nullptr;
    params.cu_seqlens_q =
        cu_seqlens_q.has_value() ? cu_seqlens_q->data_ptr() : nullptr;
    params.cu_seqlens_k =
        cu_seqlens_k.has_value() ? cu_seqlens_k->data_ptr() : nullptr;
    params.seqlens_k =
        seqlens_k.has_value() ? seqlens_k->data_ptr() : nullptr;
    params.batch_size = batch_size;
    params.num_heads_q = num_heads_q;
    params.num_heads_k = num_heads_kv;
    params.head_size = head_size;
    params.v_head_size =
        static_cast<int>(v_cache.size(-1)) *
        elements_per_storage_unit(v_cache);
    params.max_queries = max_queries;
    params.max_keys = seq_len_kv;
    params.total_seqlen_q = is_varlen
        ? static_cast<int>(q.size(0))
        : batch_size * params.max_queries;
    params.total_seqlen_k = static_cast<int>(kv_pool_rows);
    params.block_size = page_size;
    params.is_paged = is_paged;
    params.is_varlen_q = is_varlen_q;
    params.is_varlen_k = is_varlen_k;
    params.num_kv_splits = num_kv_splits;
    params.sm_scale = sm_scale.has_value()
        ? static_cast<float>(*sm_scale)
        : 1.f / std::sqrt(static_cast<float>(head_size));
    params.sm_scale_log2 = params.sm_scale * LOG_2_E;
    params.q_scale = q_scale.has_value() ? q_scale->data_ptr() : nullptr;
    params.k_scale = k_scale.has_value() ? k_scale->data_ptr() : nullptr;
    params.v_scale = v_scale.has_value() ? v_scale->data_ptr() : nullptr;

    auto const q_stride = is_varlen
        ? tensor_stride(q, 0, 1, -1)
        : tensor_stride(q, 1, 2, 0);
    auto const o_stride = is_varlen
        ? tensor_stride(out, 0, 1, -1)
        : tensor_stride(out, 1, 2, 0);
    params.q_stride_seq = q_stride.seq;
    params.q_stride_heads = q_stride.head;
    params.q_stride_batch = q_stride.batch;
    params.o_stride_seq = o_stride.seq;
    params.o_stride_heads = o_stride.head;
    params.o_stride_batch = o_stride.batch;
    if (is_paged) {
        auto const k_stride = tensor_stride(k_cache, 1, 2, -1);
        auto const v_stride = tensor_stride(v_cache, 1, 2, -1);
        params.k_stride_seq = k_stride.seq;
        params.k_stride_heads = k_stride.head;
        params.k_stride_page =
            static_cast<int64_t>(k_cache.stride(0)) *
            elements_per_storage_unit(k_cache);
        params.v_stride_seq = v_stride.seq;
        params.v_stride_heads = v_stride.head;
        params.v_stride_page =
            static_cast<int64_t>(v_cache.stride(0)) *
            elements_per_storage_unit(v_cache);
        params.max_blocks_per_seq =
            block_table.dim() == 2 ? static_cast<int>(block_table.size(1)) : 0;
    } else {
        auto const k_stride = is_varlen
            ? tensor_stride(k_cache, 0, 1, -1)
            : tensor_stride(k_cache, 1, 2, 0);
        auto const v_stride = is_varlen
            ? tensor_stride(v_cache, 0, 1, -1)
            : tensor_stride(v_cache, 1, 2, 0);
        params.k_stride_seq = k_stride.seq;
        params.k_stride_heads = k_stride.head;
        params.k_stride_page = k_stride.batch;
        params.v_stride_seq = v_stride.seq;
        params.v_stride_heads = v_stride.head;
        params.v_stride_page = v_stride.batch;
    }
    bool const is_fp8_q =
        !q_scale_is_block &&
        (q.scalar_type() == at::ScalarType::Float8_e5m2 ||
         q.scalar_type() == at::ScalarType::Float8_e4m3fn);
    params.q_scale_per_token_per_head =
        is_fp8_q && q_scale.has_value() && q_scale->dim() >= 2;
    if (params.q_scale_per_token_per_head) {
        params.q_scale_head_stride = static_cast<int>(q_scale->stride(1));
        params.q_scale_batch_stride = static_cast<int>(q_scale->stride(0));
    }
    bool const is_lse = false;
    DISPATCH_MHA_HEAD_DIM(head_size, HEAD_DIM, [&] {
        DISPATCH_BOOLEAN_FLAG(is_paged, IS_PAGED, [&] {
            DISPATCH_BOOLEAN_FLAG(is_varlen, IS_VARLEN, [&] {
                DISPATCH_MHA_PAGE_SIZE(page_size, PAGE_SIZE, [&] {
                    DISPATCH_BOOLEAN_FLAG(is_causal, IS_CAUSAL, [&] {
                        DISPATCH_BOOLEAN_FLAG(is_local, IS_LOCAL, [&] {
                            DISPATCH_BOOLEAN_FLAG(is_sink, IS_SINK, [&] {
                                DISPATCH_BOOLEAN_FLAG(
                                    is_lse, RETURN_SOFTMAX_LSE, [&] {
                                        DISPATCH_BOOLEAN_FLAG(
                                            is_fp8_q, FULL_FP8, [&] {
                                                dispatch_mha_xe3_prefill_dtypes<
                                                    HEAD_DIM,
                                                    PAGE_SIZE,
                                                    IS_PAGED,
                                                    IS_VARLEN,
                                                    IS_CAUSAL,
                                                    IS_LOCAL,
                                                    IS_SINK,
                                                    RETURN_SOFTMAX_LSE,
                                                    FULL_FP8>(
                                                        queue,
                                                        params,
                                                        q.scalar_type(),
                                                        k_cache.scalar_type(),
                                                        v_cache.scalar_type(),
                                                        out.scalar_type(),
                                                        q_scale_is_block,
                                                        k_scale_is_block,
                                                        v_scale_is_block,
                                                        input_layout_valid,
                                                        scale_layout_valid);
                                        });
                                });
                            });
                        });
                    });
                });
            });
        });
    });
}

} // namespace FLASH_NAMESPACE
