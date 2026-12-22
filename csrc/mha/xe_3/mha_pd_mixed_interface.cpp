/***************************************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/

#include <torch/extension.h>

#include <optional>

#include "../../namespace_config.h"
#include "../../utils.h"

namespace FLASH_NAMESPACE {

// Defined in mha_decode_interface.cpp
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
    bool pd_mixed = false);

// Defined in mha_decode_interface.cpp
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
    bool is_sink);

// Defined in mha_prefill_interface.cpp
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
    bool fast_exp,
    bool pd_mixed = false);

// A paged varlen batch mixing decode requests (one query token) with prefill requests: packed
// [tokens, heads, dim] Q/O, cu_seqlens_q [batch + 1] and the per-request KV lengths, as seqlens_k
// [batch] (preferred when both are given) or cu_seqlens_k [batch + 1].
// The decode kernels and the varlen prefill kernels each run over the whole batch and skip the
// other kind's requests on the device, so no length is read back on the host. A batch the decode
// launch cannot take, or whose token count leaves no room for a one-token request, runs entirely
// on the prefill kernels, whose varlen launch also computes one-token requests.
void mha_xe3_pd_mixed_interface(
    sycl::queue& queue,
    const at::Tensor& q,
    const at::Tensor& k_cache,
    const at::Tensor& v_cache,
    at::Tensor& out,
    at::Tensor& softmax_lse,
    const at::Tensor& block_table,
    const at::Tensor& cu_seqlens_q,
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
    bool is_causal,
    bool is_local,
    bool is_sink,
    bool fast_exp) {
    TORCH_CHECK(q.dim() == 3 && out.dim() == 3 && q.size(0) == out.size(0) &&
                    q.size(1) == out.size(1),
                "XE3 MHA mixed prefill/decode expects packed [tokens, heads, dim] Q/O");
    int64_t const batch = cu_seqlens_q.numel() - 1;
    TORCH_CHECK(cu_seqlens_q.scalar_type() == at::kInt && cu_seqlens_q.dim() == 1 && batch >= 1,
                "XE3 MHA mixed prefill/decode cu_seqlens_q must be int32 [batch + 1]");
    TORCH_CHECK(block_table.dim() == 2 && block_table.size(0) == batch,
                "XE3 MHA mixed prefill/decode block_table must be [batch, max_blocks_per_seq]");
    if (seqlens_k.has_value()) {
        TORCH_CHECK(seqlens_k->device() == q.device() && seqlens_k->scalar_type() == at::kInt &&
                        seqlens_k->dim() == 1 && seqlens_k->numel() == batch,
                    "XE3 MHA mixed prefill/decode seqused_k must be int32 [batch] on q's device");
        // The page table locates every request's KV, so both launches read the length directly.
        seqlens_k = seqlens_k->contiguous();
        cu_seqlens_k = std::nullopt;
    }
    TORCH_CHECK(cu_seqlens_k.has_value() || seqlens_k.has_value(),
                "XE3 MHA mixed prefill/decode requires cu_seqlens_k or seqused_k");
    // Varlen prefill has no MX block scales; decode would read them before prefill rejects them.
    auto uses_block_scale = [](const std::optional<at::Tensor>& scale) {
        return scale.has_value() && scale->scalar_type() == at::ScalarType::Float8_e8m0fnu;
    };
    TORCH_CHECK(!uses_block_scale(q_scale) && !uses_block_scale(k_scale) &&
                    !uses_block_scale(v_scale),
                "XE3 MHA mixed prefill/decode does not support MX block scales");

    // Every request has at least two tokens when the total exceeds this bound; the decode launch
    // would then skip them all and only cost its launch time.
    bool const no_decode_request = int64_t(q.size(0)) > (batch - 1) * max_seqlen_q + 1;
    if (no_decode_request ||
        !mha_xe3_decode_varlen_supported(q, out, k_cache, v_cache, block_table, max_seqlen_k,
                                         q_scale, k_scale, v_scale, is_local, is_sink)) {
        mha_xe3_prefill_interface(
            queue,
            q,
            k_cache,
            v_cache,
            out,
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
            /*is_varlen_q=*/true,
            /*is_varlen_k=*/true,
            /*is_paged=*/true,
            is_causal,
            is_local,
            is_sink,
            /*num_kv_splits=*/1,
            fast_exp,
            /*pd_mixed=*/false);
        return;
    }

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
        1,
        max_seqlen_k,
        q_scale,
        k_scale,
        v_scale,
        sm_scale,
        sm_sink_,
        window_size_left,
        window_size_right,
        /*is_varlen_q=*/true,
        /*is_varlen_k=*/true,
        /*is_paged=*/true,
        // Decode computes only one-token requests, which see every key either way (as in fwd_fa3).
        /*is_causal=*/false,
        is_local,
        is_sink,
        /*num_kv_splits=*/1,
        /*pd_mixed=*/true);
    mha_xe3_prefill_interface(
        queue,
        q,
        k_cache,
        v_cache,
        out,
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
        /*is_varlen_q=*/true,
        /*is_varlen_k=*/true,
        /*is_paged=*/true,
        is_causal,
        is_local,
        is_sink,
        /*num_kv_splits=*/1,
        fast_exp,
        /*pd_mixed=*/true);
}

} // namespace FLASH_NAMESPACE
