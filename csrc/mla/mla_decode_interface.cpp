/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#include <limits>
#include <torch/extension.h>
#include <ATen/xpu/XPUContext.h>

#include "../namespace_config.h"
#include "../flash_common_xpu.hpp"

#include "../flash.h"
#include "../utils.h"
#include "dense/mla_decode_traits.h"

namespace FLASH_NAMESPACE {

template <class KERNEL_TRAITS>
void run_flash_mla_decode(Flash_mla_decode_params &params, const sycl::queue &queue);

void dense_mla_decode_interface(
        sycl::queue& queue,
        const at::Tensor& q_rope,      // [seq_q, heads, head_size_qk] if is_varlen is true
        const at::Tensor& q_nope, // [seq_q, heads, head_size_qk] if is_varlen is true
        const at::Tensor& k_pe_cache,  // [num_block, block_size, heads, head_size_qk]
        const at::Tensor& kv_c_cache, // [num_block, block_size, heads, head_size_v]
        at::Tensor& out, // [seq_q, heads, head_size_v] if is_varlen is true
        std::optional<at::Tensor> out_accum,  // [batch, num_kv_splits, num_head_q, seq_q, head_size] if non-varlen
        std::optional<at::Tensor> exp_sums_accum,    // [batch, num_head_q, seq_q, num_kv_splits]
        std::optional<at::Tensor> max_logits_accum,  // [batch, num_head_q, seq_q, num_kv_splits]
        at::Tensor& softmax_lse,
        const at::Tensor& block_table,
        std::optional<at::Tensor> cu_seqlens_q,
        std::optional<at::Tensor> cu_seqlens_k, // [b+1]
        std::optional<at::Tensor> seqlens_k, // [b], used when is_paged is true
        int max_seqlen_q,
        int max_seqlen_k,
        std::optional<at::Tensor> k_scale, // k_nope part
        std::optional<at::Tensor> v_scale, // same as k_scale for MLA?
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
    bool is_fp8_kv = kv_c_cache.scalar_type() == at::ScalarType::Float8_e5m2 ||
                   kv_c_cache.scalar_type() == at::ScalarType::Float8_e4m3fn;
    
    // std::cout << "dense_mla_decode_interface is runned into" << std::endl;

    if (is_fp8_kv) {
        TORCH_CHECK(
            k_scale.has_value() && v_scale.has_value(),
            "FP8 KV cache requires both k_scale and v_scale tensors to be "
            "provided.");
        TORCH_CHECK(
            k_scale->scalar_type() == at::ScalarType::Float &&
                k_scale->numel() == 1,
            "FP8 KV k_scale must be a float32 tensor with a single element.");
        TORCH_CHECK(
            v_scale->scalar_type() == at::ScalarType::Float &&
                v_scale->numel() == 1,
            "FP8 KV v_scale must be a float32 tensor with a single element.");
    }
    TORCH_CHECK(q_rope.scalar_type() == at::ScalarType::Half || q_rope.scalar_type() == at::ScalarType::BFloat16,
                "query only supports dtype fp16, bf16");

    TORCH_CHECK(is_paged && !is_causal && !is_local && !is_sink, "MLA decode only supports paged KV cache without causal/local/softmax-sink");

    // TORCH_CHECK(!is_paged || seqlens_k.has_value(), "seqlens_k must be provided when is_paged is true");
    TORCH_CHECK(!seqlens_k.has_value() || !cu_seqlens_k.has_value(), "cu_seqlens_k and seqlens_k cannot be both provided");
    TORCH_CHECK(num_kv_splits > 0, "dense_mla_decode: num_kv_splits must be greater than 0");
    // The decode kernel is instantiated for packed queries only.
    TORCH_CHECK(is_varlen_q && cu_seqlens_q.has_value() &&
                    q_rope.dim() == 3 && q_nope.dim() == 3,
                "dense_mla_decode: queries must be packed 3D tensors with cu_seqlens_q");
    TORCH_CHECK(q_nope.scalar_type() == q_rope.scalar_type(),
                "dense_mla_decode: q_nope and q_rope must have the same dtype");
    TORCH_CHECK(q_rope.is_xpu() && q_nope.is_xpu() && k_pe_cache.is_xpu() && kv_c_cache.is_xpu() &&
                    out.is_xpu() && softmax_lse.is_xpu() && block_table.is_xpu(),
                "dense_mla_decode: all tensors must be on XPU");
    TORCH_CHECK(q_nope.device() == q_rope.device() && k_pe_cache.device() == q_rope.device() &&
                    kv_c_cache.device() == q_rope.device() && out.device() == q_rope.device() &&
                    softmax_lse.device() == q_rope.device() && block_table.device() == q_rope.device(),
                "dense_mla_decode: all tensors must be on the same device");
    for (const auto* tensor : {&out_accum, &exp_sums_accum, &max_logits_accum,
                              &cu_seqlens_q, &cu_seqlens_k, &seqlens_k,
                              &k_scale, &v_scale, &sm_sink_}) {
        TORCH_CHECK(!tensor->has_value() || tensor->value().device() == q_rope.device(),
                    "dense_mla_decode: all tensors must be on the same device");
    }
    TORCH_CHECK(block_table.scalar_type() == torch::kInt32 && block_table.dim() == 2,
                "dense_mla_decode: block_table must be a 2D int32 tensor");
    TORCH_CHECK(k_pe_cache.dim() == 4 && kv_c_cache.dim() == 4,
                "dense_mla_decode: k_pe_cache and kv_c_cache must be 4D");

    {
        constexpr int64_t kInt32Max = std::numeric_limits<int32_t>::max();
        const int64_t kv_rows = is_paged ? k_pe_cache.size(0) * k_pe_cache.size(1)
                                          : k_pe_cache.size(0) * (is_varlen_k ? 1 : k_pe_cache.size(1));
        const int64_t q_rows = q_rope.size(0) * (is_varlen_q ? 1 : q_rope.size(1));
        TORCH_CHECK(kv_rows <= kInt32Max && q_rows <= kInt32Max,
                    "mla_decode: total sequence length exceeds int32 range");
        const int64_t q_heads = is_varlen_q ? q_rope.size(1) : q_rope.size(2);
        const int64_t q_head_size = q_rope.size(-1) + q_nope.size(-1);
        TORCH_CHECK(q_rows * q_heads * q_head_size <= kInt32Max && kv_c_cache.size(-1) <= kInt32Max,
                    "mla_decode: query/kv_c size exceeds int32 range");
    }

    // general params
    int batch_size = 0, num_heads_q = 0, num_heads_kv = 0, head_size = 0, v_head_size = 0;
    // additional params
    int total_seqlen_q = 0, total_seqlen_k = 0;
    int num_blocks = 0, block_size = 0, max_blocks_per_seq = 0;
    if (is_varlen_q) {
        // query: [total_seq, num_heads, head_size]
        batch_size = static_cast<int>(cu_seqlens_q->numel() - 1);
        num_heads_q = static_cast<int>(q_rope.size(1));
        // Combined QK dim: q_rope (pe) + q_nope (kv_c) share one storage buffer
        head_size = static_cast<int>(q_rope.size(2) + q_nope.size(2));
        total_seqlen_q = static_cast<int>(q_rope.size(0));
    } else {
        // query: [batch, seq, num_heads, head_size] - NHD layout
        batch_size = static_cast<int>(q_rope.size(0));
        num_heads_q = static_cast<int>(q_rope.size(2));
        // Combined QK dim: q_rope (pe) + q_nope (kv_c) share one storage buffer
        head_size = static_cast<int>(q_rope.size(-1) + q_nope.size(-1));
        max_seqlen_q = static_cast<int>(q_rope.size(1));
        total_seqlen_q = batch_size * max_seqlen_q;
    }

    if (is_varlen_k) {
        num_heads_kv = static_cast<int>(k_pe_cache.size(1));
        v_head_size = static_cast<int>(kv_c_cache.size(-1));
        total_seqlen_k = static_cast<int>(k_pe_cache.size(0));
    } else {
        num_heads_kv = static_cast<int>(k_pe_cache.size(2));
        v_head_size = static_cast<int>(kv_c_cache.size(-1));
        max_seqlen_k = static_cast<int>(k_pe_cache.size(1));
        total_seqlen_k = batch_size * max_seqlen_k;
    }

    CHECK_OPTIONAL_DEVICE(seqlens_k);
    if (seqlens_k.has_value()) {
        TORCH_CHECK(seqlens_k->dtype() == torch::kInt32, "seqlens_k must have dtype torch.int32");
        TORCH_CHECK(seqlens_k->dim() == 1 && seqlens_k->size(0) == batch_size, "seqlens_k must be 1D and match batch_size");
    }

    if (is_paged) {
        // num_blocks is used to build total_seqlen_k for shape_K in kernels
        // it is not just the meaning of used blocks for kv.
        num_blocks = static_cast<int>(k_pe_cache.size(0));
        block_size = static_cast<int>(k_pe_cache.size(1));
        num_heads_kv = static_cast<int>(k_pe_cache.size(2));
        max_blocks_per_seq = static_cast<int>(block_table.size(1));
        total_seqlen_k = num_blocks * block_size;
    }

    double sm_scale_val = 1.0 / sqrt(double(head_size));
    if (sm_scale.has_value()) {
        sm_scale_val = sm_scale.value();
    }
    double sm_scale_log2_val = sm_scale_val * LOG_2_E;

    Flash_mla_decode_params params {
        q_rope.storage().data_ptr().get(),
        k_pe_cache.storage().data_ptr().get(),
        out.data_ptr(),
        out_accum.has_value() ? out_accum->data_ptr() : nullptr,
        exp_sums_accum.has_value() ? exp_sums_accum->data_ptr() : nullptr,
        max_logits_accum.has_value() ? max_logits_accum->data_ptr() : nullptr,
        softmax_lse.data_ptr(),
        block_table.data_ptr(),
        cu_seqlens_q.has_value() ? cu_seqlens_q->data_ptr() : nullptr,
        cu_seqlens_k.has_value() ? cu_seqlens_k->data_ptr() : nullptr,
        seqlens_k.has_value() ? seqlens_k->data_ptr() : nullptr,
        max_seqlen_q,
        max_seqlen_k,
        total_seqlen_q,
        total_seqlen_k,
        k_scale.has_value() ? k_scale->data_ptr() : nullptr,
        v_scale.has_value() ? v_scale->data_ptr() : nullptr,
        static_cast<float>(sm_scale_val),
        static_cast<float>(sm_scale_log2_val),
        sm_sink_.has_value() ? sm_sink_->data_ptr() : nullptr,
        batch_size,
        num_heads_q,
        num_heads_kv,
        head_size,
        v_head_size,
        max_blocks_per_seq,
        block_size,
        is_varlen_q,
        is_varlen_k,
        is_paged,
        num_kv_splits
    };


    // Layout: [num_blocks, block_size, num_heads_kv, head_size]
    if (is_paged) {
        params.k_stride_page  = k_pe_cache.stride(0);
        params.k_stride_seq   = k_pe_cache.stride(1);
        params.k_stride_heads = k_pe_cache.stride(2);
        params.v_stride_page  = kv_c_cache.stride(0);
        params.v_stride_seq   = kv_c_cache.stride(1);
        params.v_stride_heads = kv_c_cache.stride(2);
    }

    // Dispatch: head_size (QK dim) → FP8 flag → kernel launch
    // head_size here is the combined QK dimension (576 or 512 for MLA)
    // DISPATCH_HEAD_DIM(head_dim_qk, HEAD_DIM, [&] {
    //     DISPATCH_NUM_HEADS(num_heads_q, HEAD_NUM, [&] {
    //         DISPATCH_BOOLEAN_FLAG(is_varlen, IS_VARLEN, [&] {
    //             DISPATCH_TORCH_DTYPE(q_rope.scalar_type(), Q_DTYPE, [&] {
    //                 DISPATCH_TORCH_DTYPE(kv_c_cache.scalar_type(), KV_DTYPE, [&] {
    //                     using KERNEL_TRAITS = FlashMlaDecodeTraits<Q_DTYPE, KV_DTYPE, HEAD_DIM, /*HEAD_DIM_V*/512, IS_VARLEN>;
    //                     run_flash_mla_decode<KERNEL_TRAITS>(params, queue);
    //                 });
    //             });
    //         });
    //     });
    // });
    // only when seq_len_k is large enough, we will use splitKV kernel which aligns with logics in num_splits_heuristic().
    DISPATCH_HEAD_DIM(head_size, HEAD_DIM, [&] {
        DISPATCH_BOOLEAN_FLAG(num_kv_splits > 1 && (max_seqlen_k / 64 > 32), IS_SPLITKV, [&] {
            run_flash_mla_decode<FlashMlaDecodeTraits<cutlass::bfloat16_t, cutlass::bfloat16_t, HEAD_DIM, /*HEAD_DIM_V*/512, true, IS_SPLITKV>>(params, queue);
        });
    });
}

} // namespace FLASH_NAMESPACE
