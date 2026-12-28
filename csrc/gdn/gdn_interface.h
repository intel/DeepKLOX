/******************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * GDN (Gated Delta Network) Attention - XPU Interface Header
 *
 * Parameter structs and kernel launch declarations for GDN attention on XPU.
 * Naming and parameter conventions follow FlashInfer's Python API:
 *   - gdn_prefill.py: chunk_gated_delta_rule()
 *   - gdn_decode.py:  gated_delta_rule_decode()
 *                      gated_delta_rule_mtp()
 ******************************************************************************/

#pragma once

#include <string>

#include "../namespace_config.h"
#include "../flash_common_xpu.hpp"

namespace FLASH_NAMESPACE {

// ============================================================================
// Prefill: chunk_gated_delta_rule
// ============================================================================
//
// Chunked Gated Delta Rule attention for prefill.
// Supports varlen mode with cu_seqlens, GQA/GVA configurations,
// state checkpointing, and optional initial/final state.
//
// Tensor layouts (follow FlashInfer convention):
//   q:                 [total_seq_len, num_q_heads, head_size]
//   k:                 [total_seq_len, num_k_heads, head_size]
//   v:                 [total_seq_len, num_v_heads, head_size]
//   cu_seqlens:        [num_seqs + 1], int64
//   g (forget gate):   [total_seq_len, num_sab_heads], float32
//   beta (update gate):[total_seq_len, num_sab_heads], float32
//   initial_state:     [num_seqs, num_sab_heads, head_size, head_size], float32 or bfloat16
//   output:            [total_seq_len, num_o_heads, head_size]
//   output_state:      [num_seqs, num_sab_heads, head_size, head_size], float32 or bfloat16;
//                      the dtype of initial_state when one is given
//   state_checkpoints: [total_checkpoints, num_sab_heads, head_size, head_size], float32,
//                      or bfloat16 with a bfloat16 state
//   checkpoint_cu_starts: [num_seqs + 1], int64
//   output_gate:       [total_seq_len, num_o_heads, V], dtype of q (fused RMSNorm only)
//   norm_weight:       [V], float32/bfloat16 (fused RMSNorm only)
//
// where num_o_heads = num_sab_heads = max(num_q_heads, num_v_heads)
//
// State checkpoints (checkpoint_every_n_tokens > 0, FlashInfer's layout): the
// state of sequence s after each checkpoint_every_n_tokens of its tokens, the
// j-th (from 0) at row checkpoint_cu_starts[s] + j, for rows in
// [0, total_checkpoints) below checkpoint_cu_starts[s + 1] (normally
// len_s / checkpoint_every_n_tokens of them). Both tensors are on q's device.
// On Xe3p the interval is a multiple of 64 and head_size is 128.
//
// Optional fused output stage (use_fused_gated_rmsnorm): when true, supply both
// output_gate and norm_weight to fold the RMSNormGated output (norm over the V
// axis scaled by norm_weight, then act(output_gate) with act = norm_activation)
// into the kernel, matching vLLM's fused_gdn_decode_post_conv_mtp. When false
// (default) the fusion tensors must be unset and the raw delta-rule output is
// returned.

std::vector<at::Tensor>
chunk_gated_delta_rule(
    at::Tensor &q,                                       // [total_seq_len, num_q_heads, head_size]
    const at::Tensor &k,                                 // [total_seq_len, num_k_heads, head_size]
    const at::Tensor &v,                                 // [total_seq_len, num_v_heads, head_size]
    const at::Tensor &cu_seqlens,                        // [num_seqs + 1], int64
    std::optional<at::Tensor> &g_or_a,                   // g decay [total_seq_len, num_sab_heads] fp32; raw a when use_fused_gdn_gating
    std::optional<at::Tensor> &beta_or_b,                // beta [total_seq_len, num_sab_heads] fp32; raw b when use_fused_gdn_gating
    std::optional<at::Tensor> &initial_state,            // [num_seqs|pool, num_sab_heads, V, K]
    std::optional<at::Tensor> &initial_state_indices,    // [num_seqs], int32/int64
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
    std::optional<at::Tensor> &A_log,                    // [num_sab_heads], fused gating
    std::optional<at::Tensor> &dt_bias,                  // [num_sab_heads], fused gating
    float softplus_beta,
    float softplus_threshold,
    // ---- fused gated RMSNorm: apply RMSNormGated to the output in-kernel ----
    bool use_fused_gated_rmsnorm,                        // master switch for the fused output stage
    std::optional<at::Tensor> &output_gate,             // [total_seq_len, num_o_heads, V], z gate; iff use_fused_gated_rmsnorm
    std::optional<at::Tensor> &norm_weight,             // [V], fp32/bf16; iff use_fused_gated_rmsnorm
    double norm_eps,
    const std::string &norm_activation,                 // "silu" or "sigmoid"
    // Host copy of cu_seqlens, or nullopt. Enables tiny-prefill recurrent
    // routing of a batch on Xe3p.
    const std::optional<at::Tensor> &cu_seqlens_cpu,
    // "auto", "single" or "two" (gdn_xe3::PrefillLaunches).
    const std::string &launch_mode
);


// ============================================================================
// Decode (V-major / K-last state): gated_delta_rule_decode
// ============================================================================
//
// Single-token decode with V-major state layout [B, HV, V, K].
// Supports both direct state and pool+indices mode.
//
// Tensor layouts:
//   q:       [B, 1, H, K]
//   k:       [B, 1, H, K]
//   v:       [B, 1, HV, V]
//   state:   [B, HV, V, K], float32 (updated in-place)
//   A_log:   [HV], float32
//   a:       [B, 1, HV]
//   dt_bias: [HV]
//   b:       [B, 1, HV]
//   Gates: with A_log and dt_bias, a and b are the raw projections (dtype of q)
//   and the kernel computes g and beta. Without them (both nullopt), a is the
//   decay g in exp space and b the post-sigmoid beta, both float32; Xe3p only.
//   initial_state:         [pool_size, HV, V, K] (pool mode)
//   initial_state_indices: [B], int32/int64
//   output_state_indices:  [B], int32/int64
//
// Optional fused gated RMSNorm output stage (aligns with vLLM
// fused_gdn_decode_post_conv_mtp). Set use_fused_gated_rmsnorm=true and supply
// both output_gate and norm_weight to fold the RMSNormGated stage into the
// kernel; leave the switch off (default) for the raw delta-rule output.
//   use_fused_gated_rmsnorm: master switch for the fused output stage
//   output_gate:  [B, 1, HV, V], dtype of q (the z gate)
//   norm_weight:  [V], float32/bfloat16
//   norm_eps:     RMSNorm epsilon (fused path only)
//   norm_activation: "silu" or "sigmoid" (fused path only)

std::vector<at::Tensor>
gated_delta_rule_decode(
    at::Tensor &q,                                       // [B, 1, H, K]
    const at::Tensor &k,                                 // [B, 1, H, K]
    const at::Tensor &v,                                 // [B, 1, HV, V]
    std::optional<at::Tensor> &state,                    // [B, HV, V, K] (direct mode)
    std::optional<at::Tensor> &A_log,                    // [HV]; nullopt with precomputed gates
    const at::Tensor &a,                                 // [B, 1, HV]
    std::optional<at::Tensor> &dt_bias,                  // [HV]; nullopt with precomputed gates
    const at::Tensor &b,                                 // [B, 1, HV]
    std::optional<at::Tensor> &out_,                     // [B, 1, HV, V]
    std::optional<at::Tensor> &initial_state,            // [pool_size, HV, V, K]
    std::optional<at::Tensor> &initial_state_indices,    // [B]
    std::optional<at::Tensor> &output_state_indices,     // [B]
    float scale,
    bool use_qk_l2norm,
    // ---- fused gated RMSNorm: apply RMSNormGated to the output in-kernel ----
    bool use_fused_gated_rmsnorm,                        // master switch for the fused output stage
    std::optional<at::Tensor> &output_gate,              // [B, 1, HV, V], dtype of q; iff use_fused_gated_rmsnorm
    std::optional<at::Tensor> &norm_weight,              // [V], fp32/bf16; iff use_fused_gated_rmsnorm
    double norm_eps,
    const std::string &norm_activation                  // "silu" or "sigmoid"
);

// Decode causal_conv1d_update (split, no norm) and gated_delta_rule_decode
// (fused gating, L2 norm) in one call; Xe3p only. Returns {output}.
std::vector<at::Tensor>
gated_delta_rule_decode_with_conv(
    const at::Tensor &x,                                 // [B, dim] or [B, 1, dim]
    const at::Tensor &weight,                            // [dim, conv_width]
    const std::optional<at::Tensor> &bias,               // [dim]
    const std::string &activation,
    at::Tensor &conv_state,                              // [pool, dim, conv_width - 1], rolled in place
    const at::Tensor &A_log,                             // [HV]
    const at::Tensor &a,                                 // [B, 1, HV]
    const at::Tensor &dt_bias,                           // [HV]
    const at::Tensor &b,                                 // [B, 1, HV]
    at::Tensor &initial_state,                           // [pool, HV, V, K], updated in place
    const at::Tensor &cache_indices,                     // [B], int32: -1 or distinct slots < pool
    const std::optional<at::Tensor> &out_,               // [B, 1, HV, V]
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    double scale,                                        // 0 selects 1 / sqrt(K)
    const std::optional<at::Tensor> &weight_tap_major    // [conv_width, dim]
);


// ============================================================================
// MTP Decode: gated_delta_rule_mtp
// ============================================================================
//
// Multi-token processing (T > 1) for speculative decoding verification.
// Processes multiple tokens in sequence with support for intermediate
// state caching and rollback.
//
// Two input layouts are supported:
//   * Rectangular (cu_seqlens == nullopt): all sequences share T tokens.
//       q: [B, T, H, K]   v: [B, T, HV, V]   a/b: [B, T, HV]
//   * Packed varlen (cu_seqlens provided): sequences may have different token
//     counts; tokens are concatenated with a leading batch of 1.
//       q: [1, total, H, K]   v: [1, total, HV, V]   a/b: [1, total, HV]
//       cu_seqlens: [B+1]; sequence b owns tokens [cu_seqlens[b], cu_seqlens[b+1]).
//       output: [1, total, HV, V]; ssm_state_indices: [B, T_max] (row width >=
//       each seq_len; only the first seq_len columns of each row are written).
//
// Tensor layouts (rectangular):
//   q:              [B, T, H, K]
//   k:              [B, T, H, K]
//   v:              [B, T, HV, V]
//   initial_state:  [pool_size, HV, V, K] (K-last layout)
//   initial_state_indices: [B], int32
//   A_log:          [HV], float32
//   a:              [B, T, HV]
//   dt_bias:        [HV]
//   b:              [B, T, HV]
//   Gates: as in decode -- without A_log and dt_bias, a and b are precomputed
//   float32 g (exp space) and beta; Xe3p only.
//   intermediate_states_buffer: [pool_size, T, HV, V, K], float32 (rectangular only)
//
// Optional fused gated RMSNorm output stage (aligns with vLLM
// fused_gdn_decode_post_conv_mtp). Set use_fused_gated_rmsnorm=true and supply
// both output_gate and norm_weight to fold the RMSNormGated stage into the
// kernel; leave the switch off (default) for the raw delta-rule output.
//   use_fused_gated_rmsnorm: master switch for the fused output stage
//   output_gate:  [B, T, HV, V] (varlen [1, total, HV, V]), dtype of q
//   norm_weight:  [V], float32/bfloat16
//   norm_eps:     RMSNorm epsilon (fused path only)
//   norm_activation: "silu" or "sigmoid" (fused path only)

std::vector<at::Tensor>
gated_delta_rule_mtp(
    at::Tensor &q,                                           // [B, T, H, K]
    const at::Tensor &k,                                     // [B, T, H, K]
    const at::Tensor &v,                                     // [B, T, HV, V]
    at::Tensor &initial_state,                               // [pool_size, HV, V, K]
    const at::Tensor &initial_state_indices,                 // [B], int32
    std::optional<at::Tensor> &A_log,                        // [HV]; nullopt with precomputed gates
    const at::Tensor &a,                                     // [B, T, HV]
    std::optional<at::Tensor> &dt_bias,                      // [HV]; nullopt with precomputed gates
    const at::Tensor &b,                                     // [B, T, HV]
    std::optional<at::Tensor> &out_,                         // [B, T, HV, V]
    std::optional<at::Tensor> &intermediate_states_buffer,   // [B|pool_size, T, HV, V, K]
    std::optional<at::Tensor> &ssm_state_indices,            // [B, T]
    std::optional<at::Tensor> &output_state_indices,         // [B]
    std::optional<at::Tensor> &cu_seqlens,                   // [B+1] varlen; packed [1, total, ...] tensors
    float scale,
    bool use_qk_l2norm,
    bool disable_state_update,
    // ---- fused gated RMSNorm: apply RMSNormGated to the output in-kernel ----
    bool use_fused_gated_rmsnorm,                            // master switch for the fused output stage
    std::optional<at::Tensor> &output_gate,                  // [B, T, HV, V] (varlen [1, total, HV, V]), dtype of q; iff use_fused_gated_rmsnorm
    std::optional<at::Tensor> &norm_weight,                  // [V], fp32/bf16; iff use_fused_gated_rmsnorm
    double norm_eps,
    const std::string &norm_activation                      // "silu" or "sigmoid"
);

// ============================================================================
// Speculative verify with a replay log: gated_delta_rule_verify
// ============================================================================
//
// One fp32 state per sequence instead of a checkpoint per token: the state in
// state_slots[:, 0] is read, advanced by num_replay entries of verify_state
// (the previous verify's accepted tail), runs the tokens, and receives the
// state after token 0; token t >= 1 is recorded in verify_state row
// log_slots[:, t - 1]. Columns t >= 1 of state_slots optionally checkpoint the
// state after token t. Xe3p only; see xe_3/gdn_verify_xe3.h for the full
// contract.
//   q, k: [B, T, H, K] bf16 (varlen [1, total, H, K] with cu_seqlens [B + 1])
//   v, output: [B, T, HV, V] bf16      a, b: [B, T, HV] bf16
//   Gates: as in decode -- without A_log and dt_bias, a and b are the
//   precomputed fp32 decay g (exp space) and post-sigmoid beta
//   state: [pool, HV, V, K] fp32       state_slots: [B, width]
//   verify_state: [pool, >= gated_delta_rule_verify_state_size()] fp32
//   log_slots: [B, width - 1]          num_replay: [B]
//   A_log, dt_bias: [HV] fp32, fp16 or bf16 (upcast to fp32)
//   index tensors (state_slots, log_slots, num_replay, cu_seqlens): int32 or
//   int64, converted to contiguous int32 as in gated_delta_rule_mtp

int64_t gated_delta_rule_verify_state_size(int64_t num_v_heads,
                                           int64_t head_v_dim);

at::Tensor
gated_delta_rule_verify(const at::Tensor &q, const at::Tensor &k,
                        const at::Tensor &v, at::Tensor &state,
                        const at::Tensor &state_slots,
                        const std::optional<at::Tensor> &A_log,
                        const at::Tensor &a,
                        const std::optional<at::Tensor> &dt_bias,
                        const at::Tensor &b, std::optional<at::Tensor> &out_,
                        const std::optional<at::Tensor> &verify_state,
                        const std::optional<at::Tensor> &log_slots,
                        const std::optional<at::Tensor> &num_replay,
                        const std::optional<at::Tensor> &cu_seqlens,
                        double scale, bool use_qk_l2norm);

// ============================================================================
// Prefill gate preprocessing: fused_gdn_gating
// ============================================================================

std::vector<at::Tensor>
fused_gdn_gating(
    const at::Tensor &A_log,          // [HV], float32
    const at::Tensor &a,              // [total_seq_len, HV]
    const at::Tensor &b,              // [total_seq_len, HV]
    const at::Tensor &dt_bias,        // [HV], float32
    float softplus_beta,
    float softplus_threshold
);

std::vector<at::Tensor>
causal_conv1d_fn(
    const at::Tensor &x,
    const at::Tensor &weight,
    const std::optional<at::Tensor> &bias,
    const std::string &activation,
    const std::optional<at::Tensor> &conv_states,
    const std::optional<at::Tensor> &cache_indices,
    const std::optional<at::Tensor> &has_initial_state,
    const at::Tensor &query_start_loc,
    bool apply_qkv_split,
    int64_t num_q_heads,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_q_dim,
    int64_t head_k_dim,
    int64_t head_v_dim,
    bool apply_l2norm,
    double l2norm_eps,
    // Host copy of query_start_loc, or nullopt
    const std::optional<at::Tensor> &query_start_loc_cpu,
    // weight.t().contiguous(), [conv_width, dim], prepacked once by the caller
    const std::optional<at::Tensor> &weight_tap_major
);

// Prefill causal_conv1d_fn (split, no norm) and chunk_gated_delta_rule (fused
// gating, in-kernel L2 norm) in one call; Xe3p only. conv_in_chunk_kernels
// runs the conv inside the two chunk kernels where the launcher can (see
// gdn_xe3::chunk_gated_delta_rule_with_conv). Returns {output, output_state}.
std::vector<at::Tensor>
chunk_gated_delta_rule_with_conv(
    const at::Tensor &x,                                 // [dim, T], mixed_qkv.transpose(0, 1)
    const at::Tensor &weight,                            // [dim, conv_width]
    const std::optional<at::Tensor> &bias,               // [dim]
    const std::string &activation,
    at::Tensor &conv_states,                             // [pool, dim, conv_width - 1], rolled in place
    const std::optional<at::Tensor> &cache_indices,      // [num_seqs], int32
    const std::optional<at::Tensor> &has_initial_state,  // [num_seqs], bool
    const at::Tensor &query_start_loc,                   // [num_seqs + 1], int32
    const at::Tensor &mixed_ba,                          // [T, 2 * HV], raw b | raw a
    const at::Tensor &A_log,                             // [HV]
    const at::Tensor &dt_bias,                           // [HV]
    const std::optional<at::Tensor> &initial_state,      // [num_seqs, HV, V, K], fp32
    const std::optional<at::Tensor> &out_,               // [T, HV, V]
    const std::optional<at::Tensor> &output_state_,      // [num_seqs, HV, V, K], fp32
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    double scale,                                        // 0 selects 1 / sqrt(K)
    double softplus_beta,
    double softplus_threshold,
    bool conv_in_chunk_kernels,
    bool round_v,
    const std::optional<at::Tensor> &query_start_loc_cpu,
    const std::optional<at::Tensor> &weight_tap_major,   // [conv_width, dim]
    const std::string &launch_mode                       // "auto", "single" or "two"
);

std::vector<at::Tensor>
causal_conv1d_update(
    const at::Tensor &x,
    at::Tensor &conv_state,
    const at::Tensor &weight,
    const std::optional<at::Tensor> &bias,
    const std::string &activation,
    const std::optional<at::Tensor> &conv_state_indices,
    const std::optional<at::Tensor> &num_accepted_tokens,
    const std::optional<at::Tensor> &query_start_loc,
    bool apply_qkv_split,
    int64_t num_q_heads,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_q_dim,
    int64_t head_k_dim,
    int64_t head_v_dim,
    bool apply_l2norm,
    double l2norm_eps,
    // weight.t().contiguous(), [conv_width, dim], prepacked once by the caller
    const std::optional<at::Tensor> &weight_tap_major
);
// Every tensor operand, optional ones included, must be on q's device.
inline void check_same_device(
    const char *op, const at::Tensor &q,
    std::initializer_list<const at::Tensor *> tensors,
    std::initializer_list<const std::optional<at::Tensor> *> optionals) {
    for (const at::Tensor *t : tensors)
        TORCH_CHECK(t->device() == q.device(), op,
                    ": all tensors must be on q's device");
    for (const std::optional<at::Tensor> *t : optionals)
        TORCH_CHECK(!t->has_value() || !(*t)->defined() ||
                        (*t)->device() == q.device(),
                    op, ": all tensors must be on q's device");
}

} // namespace FLASH_NAMESPACE
