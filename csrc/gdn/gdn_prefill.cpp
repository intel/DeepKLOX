/******************************************************************************
 * Copyright (c) 2026 Intel Corporation. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * GDN Prefill Implementation for XPU
 * Implements chunk_gated_delta_rule() - Chunked Gated Delta Rule attention.
 *
 * Parameter conventions follow FlashInfer's gdn_prefill.py.
 ******************************************************************************/

#include <torch/extension.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/xpu/XPUContext.h>
#include <cmath>
#include <limits>

#include "../namespace_config.h"
#include "../flash_common_xpu.hpp"
#include "../utils.h"
#include "gdn_interface.h"
#include "common/gdn_seq_offsets.h"
#include "xe_3/gdn_prefill_xe3.h"

namespace FLASH_NAMESPACE {

static int gdn_dim_i32(int64_t v, const char* what) {
    TORCH_CHECK(v <= std::numeric_limits<int32_t>::max(), "gdn: ", what, " exceeds int32 range");
    return static_cast<int>(v);
}

std::vector<at::Tensor>
chunk_gated_delta_rule(
    at::Tensor &q,                                       // [total_seq_len, num_q_heads, head_size]
    const at::Tensor &k,                                 // [total_seq_len, num_k_heads, head_size]
    const at::Tensor &v,                                 // [total_seq_len, num_v_heads, head_size]
    const at::Tensor &cu_seqlens,                        // [num_seqs + 1], int64
    std::optional<at::Tensor> &g_or_a,                   // g decay fp32; raw a when use_fused_gdn_gating
    std::optional<at::Tensor> &beta_or_b,                // beta fp32; raw b when use_fused_gdn_gating
    std::optional<at::Tensor> &initial_state,            // [num_seqs|pool, num_sab_heads, V, K]
    std::optional<at::Tensor> &initial_state_indices,    // [num_seqs]
    std::optional<at::Tensor> &out_,                     // pre-allocated output
    std::optional<at::Tensor> &output_state_,            // pre-allocated output state
    std::optional<at::Tensor> &state_checkpoints_,       // pre-allocated state checkpoints
    std::optional<at::Tensor> &checkpoint_cu_starts_,    // [num_seqs + 1], int64
    float scale,
    bool output_final_state,
    int checkpoint_every_n_tokens,
    bool use_qk_l2norm_in_kernel,
    // ---- fused GDN gating: compute g/beta in-kernel from raw projections ----
    bool use_fused_gdn_gating,
    std::optional<at::Tensor> &A_log,
    std::optional<at::Tensor> &dt_bias,
    float softplus_beta,
    float softplus_threshold,
    // ---- fused gated RMSNorm: apply RMSNormGated to the output in-kernel ----
    bool use_fused_gated_rmsnorm,
    std::optional<at::Tensor> &output_gate,
    std::optional<at::Tensor> &norm_weight,
    double norm_eps,
    const std::string &norm_activation,
    const std::optional<at::Tensor> &cu_seqlens_cpu,
    const std::string &launch_mode
) {
    TORCH_CHECK(q.is_xpu() && is_xe3p_arch(q.device().index()),
                "chunk_gated_delta_rule: requires an Xe3P (CRI) device");
    const auto launches = gdn_xe3::parse_prefill_launches(launch_mode);
    // ---- Input validation ----
    if (use_fused_gdn_gating) {
        // Fused gating derives g/beta from the raw a/b projections via the
        // standalone fused_gdn_gating kernel; g_or_a/beta_or_b carry a/b.
        TORCH_CHECK(g_or_a.has_value() && beta_or_b.has_value(),
                    "use_fused_gdn_gating requires the raw a/b projections in "
                    "g_or_a/beta_or_b");
        TORCH_CHECK(A_log.has_value() && dt_bias.has_value(),
                    "use_fused_gdn_gating requires A_log and dt_bias");
        TORCH_CHECK(softplus_beta > 0.0f, "softplus_beta must be positive");
    }
    TORCH_CHECK(q.dim() == 3, "q must be 3D [total_seq_len, num_q_heads, head_size]");
    TORCH_CHECK(k.dim() == 3, "k must be 3D [total_seq_len, num_k_heads, head_size]");
    TORCH_CHECK(v.dim() == 3, "v must be 3D [total_seq_len, num_v_heads, head_size]");
    TORCH_CHECK(cu_seqlens.dim() == 1, "cu_seqlens must be 1D [num_seqs + 1]");

    CHECK_DEVICE(q);
    CHECK_DEVICE(k);
    CHECK_DEVICE(v);
    CHECK_DEVICE(cu_seqlens);

    TORCH_CHECK(q.stride(-1) == 1, "q must have contiguous last dimension");
    TORCH_CHECK(k.stride(-1) == 1, "k must have contiguous last dimension");
    TORCH_CHECK(v.stride(-1) == 1, "v must have contiguous last dimension");

    auto q_type = q.scalar_type();
    TORCH_CHECK(q_type == at::ScalarType::Half || q_type == at::ScalarType::BFloat16,
                "q must be float16 or bfloat16");
    TORCH_CHECK(k.scalar_type() == q_type, "k must have same dtype as q");
    TORCH_CHECK(v.scalar_type() == q_type, "v must have same dtype as q");

    CHECK_DTYPE(cu_seqlens, torch::kInt64);

    int total_seq_len = gdn_dim_i32(q.size(0), "total_seq_len");
    int num_q_heads = gdn_dim_i32(q.size(1), "num_q_heads");
    int num_k_heads = gdn_dim_i32(k.size(1), "num_k_heads");
    int num_v_heads = gdn_dim_i32(v.size(1), "num_v_heads");
    int head_size = gdn_dim_i32(q.size(2), "head_size");
    int value_size = gdn_dim_i32(v.size(2), "value_size");
    int num_seqs = gdn_dim_i32(cu_seqlens.size(0) - 1, "num_seqs");
    int num_o_heads = std::max(num_q_heads, num_v_heads);
    int num_sab_heads = num_o_heads;

    TORCH_CHECK(num_q_heads > 0 && num_k_heads > 0 && num_v_heads > 0,
                "chunk_gated_delta_rule: head counts must be positive");
    TORCH_CHECK(num_seqs >= 1, "cu_seqlens must have at least 2 entries");
    check_same_device("chunk_gated_delta_rule", q, {&k, &v, &cu_seqlens},
                      {&g_or_a, &beta_or_b, &initial_state,
                       &initial_state_indices, &out_, &output_state_,
                       &state_checkpoints_, &checkpoint_cu_starts_, &A_log,
                       &dt_bias, &output_gate, &norm_weight});
    TORCH_CHECK(k.size(0) == total_seq_len, "k total_seq_len must match q");
    TORCH_CHECK(v.size(0) == total_seq_len, "v total_seq_len must match q");
    TORCH_CHECK(k.size(2) == head_size, "k head_size must match q");
    TORCH_CHECK(num_o_heads % num_q_heads == 0 &&
                    num_o_heads % num_k_heads == 0 &&
                    num_o_heads % num_v_heads == 0,
                "output head count must be divisible by q, k, and v head counts");
    TORCH_CHECK(value_size % 32 == 0,
                "value_size must be divisible by 32");
    TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous(),
                "q, k, and v must be contiguous");
    TORCH_CHECK(cu_seqlens.is_contiguous(), "cu_seqlens must be contiguous");
    // cu_seqlens_cpu, if given, must equal cu_seqlens; it routes tiny batches.
    const HostSeqOffsets host_offsets = read_host_seq_offsets(
        cu_seqlens_cpu, num_seqs, total_seq_len,
        gdn_xe3::kPrefillCheckpointAlignment);
    TORCH_CHECK(host_offsets.bounds_ok,
                "cu_seqlens_cpu must run from 0 to total_seq_len, nondecreasing");

    // Validate g / a. In the default path this is the fp32 decay g; when
    // use_fused_gdn_gating is set it carries the raw a projection
    // (fp16/bf16/fp32) consumed by fused_gdn_gating below.
    if (g_or_a.has_value()) {
        TORCH_CHECK(g_or_a.value().dim() == 2, "g/a must be 2D [total_seq_len, num_sab_heads]");
        CHECK_DEVICE(g_or_a.value());
        if (use_fused_gdn_gating) {
            TORCH_CHECK(g_or_a.value().scalar_type() == at::kFloat ||
                            g_or_a.value().scalar_type() == at::kHalf ||
                            g_or_a.value().scalar_type() == at::kBFloat16,
                        "a must be float32, float16, or bfloat16");
        } else {
            CHECK_DTYPE(g_or_a.value(), torch::kFloat32);
        }
        CHECK_SHAPE(g_or_a.value(), total_seq_len, num_sab_heads);
        TORCH_CHECK(g_or_a.value().is_contiguous(), "g/a must be contiguous");
    }

    // Validate beta / b. Default path: fp32 beta; fused path: raw b projection.
    if (beta_or_b.has_value()) {
        TORCH_CHECK(beta_or_b.value().dim() == 2, "beta/b must be 2D [total_seq_len, num_sab_heads]");
        CHECK_DEVICE(beta_or_b.value());
        if (use_fused_gdn_gating) {
            TORCH_CHECK(beta_or_b.value().scalar_type() == at::kFloat ||
                            beta_or_b.value().scalar_type() == at::kHalf ||
                            beta_or_b.value().scalar_type() == at::kBFloat16,
                        "b must be float32, float16, or bfloat16");
        } else {
            CHECK_DTYPE(beta_or_b.value(), torch::kFloat32);
        }
        CHECK_SHAPE(beta_or_b.value(), total_seq_len, num_sab_heads);
        TORCH_CHECK(beta_or_b.value().is_contiguous(), "beta/b must be contiguous");
    }

    // Validate initial_state
    if (initial_state.has_value()) {
        TORCH_CHECK(initial_state.value().dim() == 4,
                 "initial_state must be 4D [num_seqs, num_sab_heads, V, K]");
        CHECK_DEVICE(initial_state.value());
        TORCH_CHECK(initial_state.value().scalar_type() == at::kFloat ||
                        initial_state.value().scalar_type() == at::kBFloat16 ||
                        initial_state.value().scalar_type() == at::kHalf,
                    "initial_state must be float32, float16 or bfloat16");
        TORCH_CHECK(initial_state.value().size(1) == num_sab_heads &&
                        initial_state.value().size(2) == value_size &&
                        initial_state.value().size(3) == head_size,
                    "initial_state must have shape [num_seqs|pool, num_sab_heads, V, K]");
        TORCH_CHECK(initial_state.value().is_contiguous(),
                "initial_state must be contiguous");
    }
    TORCH_CHECK(!initial_state_indices.has_value() || initial_state.has_value(),
                "initial_state_indices requires initial_state");
    if (initial_state_indices.has_value()) {
        auto& indices = initial_state_indices.value();
        CHECK_DEVICE(indices);
        CHECK_CONTIGUOUS(indices);
        TORCH_CHECK(indices.dim() == 1 && indices.size(0) == num_seqs,
                    "initial_state_indices must have shape [num_seqs]");
        TORCH_CHECK(indices.scalar_type() == at::kInt ||
                        indices.scalar_type() == at::kLong,
                    "initial_state_indices must be int32 or int64");
    } else if (initial_state.has_value()) {
        TORCH_CHECK(initial_state.value().size(0) == num_seqs,
                    "batch-ordered initial_state must have num_seqs entries");
    }

    // Validate checkpoint parameters
    TORCH_CHECK(checkpoint_every_n_tokens >= 0,
                "checkpoint_every_n_tokens must be non-negative");
    std::optional<gdn_xe3::PrefillCheckpoints> checkpoints;
    if (checkpoint_every_n_tokens == 0) {
        TORCH_CHECK(!state_checkpoints_.has_value() &&
                        !checkpoint_cu_starts_.has_value(),
                    "state_checkpoints and checkpoint_cu_starts require "
                    "checkpoint_every_n_tokens > 0");
    } else {
        TORCH_CHECK(state_checkpoints_.has_value() &&
                        checkpoint_cu_starts_.has_value(),
                    "checkpoint_every_n_tokens > 0 requires state_checkpoints "
                    "and checkpoint_cu_starts");
        TORCH_CHECK(
            checkpoint_every_n_tokens % gdn_xe3::kPrefillCheckpointAlignment == 0,
            "checkpoint_every_n_tokens must be a multiple of ",
            gdn_xe3::kPrefillCheckpointAlignment, ", got ",
            checkpoint_every_n_tokens);
        TORCH_CHECK(head_size == gdn_xe3::kPrefillCheckpointHeadSize,
                    "state checkpoints need head_size ",
                    gdn_xe3::kPrefillCheckpointHeadSize, ", got ", head_size);
        auto& state_checkpoints = state_checkpoints_.value();
        CHECK_DEVICE(state_checkpoints);
        TORCH_CHECK(state_checkpoints.device() == q.device(),
                    "state_checkpoints must be on q's device");
        TORCH_CHECK(state_checkpoints.scalar_type() == at::kFloat ||
                        state_checkpoints.scalar_type() == at::kBFloat16,
                    "state_checkpoints must be float32 or bfloat16");
        TORCH_CHECK(state_checkpoints.dim() == 4 &&
                        state_checkpoints.size(1) == num_sab_heads &&
                        state_checkpoints.size(2) == value_size &&
                        state_checkpoints.size(3) == head_size,
                    "state_checkpoints must have shape "
                    "[total_checkpoints, num_sab_heads, V, K]");
        TORCH_CHECK(state_checkpoints.is_contiguous(),
                    "state_checkpoints must be contiguous");
        auto& cu_starts = checkpoint_cu_starts_.value();
        CHECK_DEVICE(cu_starts);
        TORCH_CHECK(cu_starts.device() == q.device(),
                    "checkpoint_cu_starts must be on q's device");
        CHECK_DTYPE(cu_starts, torch::kInt64);
        CHECK_SHAPE(cu_starts, num_seqs + 1);
        TORCH_CHECK(cu_starts.is_contiguous(),
                    "checkpoint_cu_starts must be contiguous");
        // Even with zero rows: the request, not the row count, picks the route.
        checkpoints = gdn_xe3::PrefillCheckpoints{
            state_checkpoints, cu_starts, checkpoint_every_n_tokens};
    }

    // ---- Allocate outputs ----
    const c10::DeviceGuard device_guard(q.device());
    auto opts = q.options();

    at::Tensor output;
    if (out_.has_value()) {
        output = out_.value();
        CHECK_DEVICE(output);
        CHECK_SHAPE(output, total_seq_len, num_o_heads, value_size);
        TORCH_CHECK(output.scalar_type() == q.scalar_type(),
                    "output must have same dtype as q");
        TORCH_CHECK(output.is_contiguous(), "output must be contiguous");
    } else {
        output = torch::empty({total_seq_len, num_o_heads, value_size}, opts);
    }

    // Fused gated RMSNorm output stage: the API is wired through but the
    // in-kernel fusion is not implemented yet. Reject the enabled path here;
    // argument validation lives at the Python boundary.
    TORCH_CHECK(!use_fused_gated_rmsnorm,
                "chunk_gated_delta_rule: fused gated RMSNorm is not yet "
                "implemented in the XPU kernel; call with "
                "use_fused_gated_rmsnorm=false and apply RMSNormGated "
                "externally.");
    (void)output_gate;
    (void)norm_weight;
    (void)norm_eps;
    (void)norm_activation;

    at::Tensor output_state;
    if (output_state_.has_value()) {
        output_state = output_state_.value();
        CHECK_DEVICE(output_state);
        TORCH_CHECK(output_state.scalar_type() == at::kFloat ||
                        output_state.scalar_type() == at::kBFloat16 ||
                        output_state.scalar_type() == at::kHalf,
                    "output_state must be float32, float16 or bfloat16");
        CHECK_SHAPE(output_state, num_seqs, num_sab_heads, value_size, head_size);
        TORCH_CHECK(output_state.is_contiguous(), "output_state must be contiguous");
    } else {
        auto state_dtype = initial_state.has_value()
            ? initial_state.value().scalar_type()
            : at::ScalarType::Float;
        output_state = torch::empty(
            {num_seqs, num_sab_heads, value_size, head_size},
            opts.dtype(state_dtype));
    }
    if (initial_state.has_value()) {
        TORCH_CHECK(initial_state.value().scalar_type() == output_state.scalar_type(),
                    "initial_state and output_state must have the same dtype");
    }
    TORCH_CHECK(!checkpoints.has_value() ||
                    checkpoints->state.scalar_type() == at::kFloat ||
                    output_state.scalar_type() == at::kBFloat16,
                "bfloat16 state_checkpoints need a bfloat16 state");

    std::optional<at::Tensor> kernel_initial_state;
    if (initial_state.has_value() && initial_state_indices.has_value()) {
        auto safe_indices = torch::where(
            initial_state_indices.value().ge(0), initial_state_indices.value(),
            torch::zeros_like(initial_state_indices.value())).to(torch::kLong);
        auto gathered = initial_state.value().index_select(0, safe_indices).contiguous();
        auto missing = initial_state_indices.value().lt(0);
        gathered.masked_fill_(missing.view({num_seqs, 1, 1, 1}), 0);
        kernel_initial_state = gathered;
    } else if (initial_state.has_value()) {
        kernel_initial_state = initial_state.value();
    }

    // Compute scale
    float _scale = (scale != 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(head_size)));

    {
        TORCH_CHECK(g_or_a.has_value() && beta_or_b.has_value(),
                    "chunk_gated_delta_rule requires g and beta (the raw a and "
                    "b projections when use_fused_gdn_gating)");

        // Xe3p fuses gating into the delta-rule kernels themselves: they
        // read a/b in place of g/beta and form the gates at the point of
        // use, so no gate tensor is written to memory and no separate gating
        // kernel is launched. The kernels read a/b as fp32, so upcast the raw
        // projections when the caller supplies fp16/bf16 (the interface allows
        // all three); fp32 input is passed through untouched.
        at::Tensor g_eff = g_or_a.value();
        at::Tensor beta_eff = beta_or_b.value();
        std::optional<gdn_xe3::FusedGating> gating;
        if (use_fused_gdn_gating) {
            CHECK_DEVICE(A_log.value());
            CHECK_DEVICE(dt_bias.value());
            if (g_eff.scalar_type() != at::kFloat) {
                g_eff = g_eff.to(at::kFloat);
            }
            if (beta_eff.scalar_type() != at::kFloat) {
                beta_eff = beta_eff.to(at::kFloat);
            }
            gating = gdn_xe3::FusedGating{
                A_log.value().to(at::kFloat).contiguous(),
                dt_bias.value().to(at::kFloat).contiguous(),
                softplus_beta,
                softplus_threshold};
        }

        // The Xe3p kernel applies the attention scale to its output rows when
        // q/k arrive normalized (q feeds only the output, never the recurrent
        // state), or folds it into q in its norm prologue under
        // use_qk_l2norm_in_kernel, so _scale is forwarded rather than
        // pre-applied.
        // Metadata only, no host sync: callers that skip the Python wrapper
        // get an error here rather than a launcher rejection.
        TORCH_CHECK(
            gdn_xe3::can_run_chunk_gated_delta_rule(
                q, k, v, g_eff, beta_eff, cu_seqlens, output_state,
                use_qk_l2norm_in_kernel, gating),
            "GDN prefill only supports the current Xe3p adapter: bf16 "
            "Q/K/V, fp32 or bf16 state, K and V head dims divisible by 64 "
            "with K <= 192 (K <= 128 for a bf16 state), Hq=Hk, Hv divisible by Hk, fp32 g/beta, and under "
            "fused gating one A_log/dt_bias entry per v head");
        if (checkpoints.has_value()) {
            // The kernels store checkpoint rows while they read and write these;
            // the caller's tensors count too where a copy feeds the kernels (a
            // pool read through indices, converted gates).
            std::vector<at::Tensor> touched = {q, k, v, g_eff, beta_eff, cu_seqlens,
                                               output, output_state,
                                               checkpoints->cu_starts,
                                               g_or_a.value(), beta_or_b.value()};
            for (const auto& t : {initial_state, initial_state_indices,
                                  kernel_initial_state, A_log, dt_bias}) {
                if (t.has_value()) {
                    touched.push_back(t.value());
                }
            }
            if (gating.has_value()) {
                touched.push_back(gating->A_log);
                touched.push_back(gating->dt_bias);
            }
            for (const auto& t : touched) {
                const auto overlap = at::get_overlap_status(checkpoints->state, t);
                // TooHard: t is strided (A_log/dt_bias may be); shared storage counts.
                TORCH_CHECK(overlap != at::MemOverlapStatus::Full &&
                                overlap != at::MemOverlapStatus::Partial &&
                                !(overlap == at::MemOverlapStatus::TooHard &&
                                  checkpoints->state.storage().is_alias_of(t.storage())),
                            "state_checkpoints must not share memory with the "
                            "call's other tensors");
            }
        }
        auto& queue = at::xpu::getCurrentXPUStream().queue();
        // Route tiny prefills to MTP to avoid two launches and chunk padding;
        // a forced launch mode keeps the chunked kernels. Batched lengths
        // require cu_seqlens_cpu. This route stores no checkpoints, so it
        // takes a checkpointed call only when the call holds fewer tokens
        // than the interval: then no sequence reaches a checkpoint, whatever
        // the host lengths say.
        const int64_t max_seqlen = host_offsets.max_seqlen;
        // The ragged split of a batch reads the offsets as contiguous int64.
        std::optional<at::Tensor> host_starts;
        if (num_seqs > 1 && cu_seqlens_cpu.has_value() &&
            launches == gdn_xe3::PrefillLaunches::kAuto) {
            host_starts = cu_seqlens_cpu.value().to(at::kLong).contiguous();
        }
        if (launches == gdn_xe3::PrefillLaunches::kAuto &&
            (!checkpoints.has_value() || total_seq_len < checkpoints->every) &&
            gdn_xe3::can_run_chunk_gated_delta_rule_recurrent(
                queue, output, q, k, v, g_eff, beta_eff, kernel_initial_state,
                output_state, cu_seqlens, num_seqs, max_seqlen,
                use_qk_l2norm_in_kernel, _scale, gating)) {
            gdn_xe3::chunk_gated_delta_rule_recurrent(
                queue, output, output_state, q, k, v, g_eff, beta_eff,
                kernel_initial_state, cu_seqlens, max_seqlen,
                use_qk_l2norm_in_kernel, _scale, gating);
        } else {
            gdn_xe3::chunk_gated_delta_rule(
                queue, output, output_state, q, k, v, g_eff, beta_eff,
                kernel_initial_state, cu_seqlens, use_qk_l2norm_in_kernel,
                _scale, gating, max_seqlen, checkpoints, launches, host_starts);
        }
    }

    // Return output and optionally output_state
    if (output_final_state) {
        return {output, output_state};
    } else {
        return {output};
    }
}

} // namespace FLASH_NAMESPACE
