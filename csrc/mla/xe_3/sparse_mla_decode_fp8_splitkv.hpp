/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include "../../register_policy.h"
#include "../../sycl_launch.h"

// SplitKV sparse MLA decode for XE3P/CRI.
//
// SplitKV expands the attention grid by num_kv_splits in z, maps each
// workgroup to one disjoint KV range and accumulator slot, then combines all
// partials with a stable LSE reduction.
#include "sparse_mla_decode_fp8_fwd.hpp"
#include "sparse_mla_splitkv.h"

namespace FLASH_NAMESPACE {

namespace sparse_mla_splitkv {

template<int D_QK, bool HAVE_TOPK_LENGTH, ModelType MODEL_TYPE>
void launch_chunk(const XPUSparseDecodeAttnFwdParams& params) {
    const sycl::event attention_event =
        submit_sparse_mla_decode_fp8_v1_splitkv_attention<
            D_QK, HAVE_TOPK_LENGTH, MODEL_TYPE>(params);
    if constexpr (MODEL_TYPE == ModelType::V4
                      || MODEL_TYPE == ModelType::V41
                      || MODEL_TYPE == ModelType::V32_NO_ROPE_RAW) {
        submit_decode_split_reduce(params, attention_event);
    } else {
        submit_reduce(params, attention_event);
    }
}

} // namespace sparse_mla_splitkv

template<int D_QK, bool HAVE_TOPK_LENGTH, ModelType MODEL_TYPE>
void launch_sparse_mla_decode_fp8_splitkv_kernel(
        const XPUSparseDecodeAttnFwdParams& params) {
    TORCH_CHECK(params.h_kv == 1, "h_kv must be 1");
    TORCH_CHECK(params.h_q > 0, "h_q must be > 0");
    TORCH_CHECK(params.d_qk == D_QK && (D_QK == 512 || D_QK == 576),
                "SplitKV sparse MLA requires d_qk=512 (V4/V4.1/"
                "V32_NO_ROPE_RAW) or 576 (V3.2)");
    TORCH_CHECK(params.d_v == 512,
                "SplitKV sparse MLA requires d_v=512");
    TORCH_CHECK(params.num_kv_splits > 1,
                "SplitKV sparse MLA requires num_kv_splits > 1");
    TORCH_CHECK(params.num_kv_splits <= sparse_mla_splitkv::kMaxNumKvSplits,
                "SplitKV sparse MLA supports at most ",
                sparse_mla_splitkv::kMaxNumKvSplits, " splits on Xe3");
    TORCH_CHECK(params.gathered_topk == params.topk + params.extra_topk,
                "gathered_topk must equal topk + extra_topk");
    TORCH_CHECK(params.gathered_k != nullptr
                    && params.gathered_valid_mask == nullptr,
                "SplitKV requires compact BF16 fused scratch");
    TORCH_CHECK(params.stride_gathered_k_topk == D_QK,
                "SplitKV scratch row stride must equal D_QK");
    TORCH_CHECK(params.stride_gathered_k_s_q ==
                    SPARSE_MLA_DECODE_FUSED_B_TOPK * D_QK,
                "SplitKV scratch slot must contain one topk tile");
    TORCH_CHECK(params.o_accum != nullptr && params.lse_accum != nullptr,
                "SplitKV accumulators must be provided");
    sparse_mla_splitkv::launch_chunk<D_QK, HAVE_TOPK_LENGTH, MODEL_TYPE>(
        params);
}

} // namespace FLASH_NAMESPACE
