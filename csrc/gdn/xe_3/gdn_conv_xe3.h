/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include <optional>

#include <ATen/ATen.h>
#include <sycl/sycl.hpp>

#include "../../namespace_config.h"
#include "../common/gdn_seq_offsets.h"

/* Xe3p Conv1D updates with BF16 input/output and BF16/FP32 state.
 * Plain decode and split decode without normalization use the shared Conv1D
 * update kernels when the route in gdn_conv_xe3.cpp picks them and the kernels
 * accept the layout.
 * MTP supports rectangular/packed batches and single-token updates, with
 * independent QKV split and unscaled Q/K normalization. Input contains
 * Q|K|V channels.
 *
 * State is a channel-contiguous [pool, dim, columns] view with 16-byte tap
 * pitch and 64-byte slot/base alignment. MTP requires head widths
 * 32/64/128/256, W=2..8, Hq=Hk, Dq=Dk and Hv divisible by Hk. A speculative
 * call outside that, with state in x's dtype, runs the native spec kernel in
 * gdn_conv.cpp instead; any other declined call raises.
 *
 * Convolution rounds FP32 history to BF16; state updates retain raw history.
 * Convolution and normalization accumulate in FP32 before BF16 output. */

namespace FLASH_NAMESPACE::gdn_xe3 {

// Check support for MTP and single-token updates with optional split/norm.
bool can_run_causal_conv1d_update_mtp(
    const at::Tensor& x, const at::Tensor& state, const at::Tensor& weight,
    int64_t nq, int64_t nk, int64_t nv, int64_t dq, int64_t dk, int64_t dv,
    int num_tokens, bool is_spec, bool is_varlen);

void causal_conv1d_update_mtp(
    sycl::queue& queue, at::Tensor& q, at::Tensor& k, at::Tensor& v,
    const at::Tensor& x, at::Tensor& state, const at::Tensor& weight,
    const std::optional<at::Tensor>& weight_tap_major,
    const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& state_indices,
    const std::optional<at::Tensor>& accepted,
    const std::optional<at::Tensor>& starts,
    int64_t nq, int64_t nk, int64_t nv, int64_t dq, int64_t dk, int64_t dv,
    bool silu, bool split, bool norm, double eps);

/* Whether the Xe3p plain update can serve this call. The shape arguments
 * are causal_conv1d_update's; q and k head layouts must match, since the kernel
 * describes the conv channels as 2 * num_k_heads * head_k_dim +
 * num_v_heads * head_v_dim. */
bool can_run_causal_conv1d_update_plain(
    const at::Tensor& x,
    const at::Tensor& conv_state,
    const at::Tensor& weight,
    int64_t num_q_heads,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_q_dim,
    int64_t head_k_dim,
    int64_t head_v_dim,
    int num_tokens,
    bool apply_qkv_split,
    bool apply_l2norm,
    bool is_spec,
    bool is_varlen);

/* y [B, dim] (or [B, 1, dim]) receives the conv output; conv_state is updated
 * in place. A conv_state_indices entry of -1 (vLLM PAD_SLOT_ID) marks a padded
 * batch entry: its state is untouched and its y row is left as it was. */
void causal_conv1d_update_plain(
    sycl::queue& queue,
    at::Tensor& y,
    const at::Tensor& x,
    at::Tensor& conv_state,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& weight_tap_major,  // see causal_conv1d_fn
    const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& conv_state_indices,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    bool use_silu);

/* Xe3p backend of the prefill causal_conv1d_fn with apply_qkv_split: the ATen
 * adapter over chunk_causal_conv1d_launch (the GDN conv front-end,
 * csrc/gdn/kernels/gdn_attention/xe35_chunk_causal_conv1d_kernels.hpp). x is read
 * as vLLM's mixed_qkv, token-major [T, dim] memory in the pre-split
 * [all q | all k | all v] order with no z channels, through the launcher's
 * explicit row pitch; the a/b gates and z are not touched. Under apply_l2norm
 * q and k come out unit-norm and unscaled, as the generic kernel's do.
 *
 * Declined, and reported as an error on Xe3p:
 *   - no apply_qkv_split (the launcher always writes split q/k/v);
 *   - any x dtype but bf16, a conv_states dtype other than bf16 or float32, W
 *     outside [2, 8], Hq != Hk or head_q_dim != head_k_dim, head_k_dim or
 *     kv_ratio * head_v_dim not a multiple of 32;
 *   - x not channel-contiguous, or a row pitch / base not block2D-aligned;
 *   - no conv_states, a conv_states channel stride other than 1 (see the
 *     update note above: vLLM's transposed [pool, W - 1, dim] allocation), or
 *     a tap / slot stride that is not a 16 B / 64 B multiple in the pool's
 *     element size;
 *   - apply_l2norm with an eps other than the kernel's 1e-6, or a head shape
 *     past the fused-norm register bound, or width 8 (known kernel hang).
 *
 * Numerics: fp32 accumulation through cute::conv1d_dw, and the norm divides by
 * sqrt(sum + eps) rather than multiplying by rsqrt, so results match the
 * generic kernel to rounding, not bit for bit. A float32 conv_states pool is
 * read rounded to bf16, as the update reads its FP32 state, and the inputs
 * are written back exactly. */
bool can_run_causal_conv1d_fn(
    const at::Tensor& x,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& conv_states,
    const at::Tensor& query_start_loc,
    const HostSeqOffsets& host_offsets,  // read_host_seq_offsets of query_start_loc
    int64_t num_q_heads,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_q_dim,
    int64_t head_k_dim,
    int64_t head_v_dim,
    bool apply_qkv_split,
    bool apply_l2norm,
    double l2norm_eps);

/* q/k/v are causal_conv1d_fn's [T, heads, dim] outputs; conv_states is rolled
 * in place. cache_indices nullopt means sequence i owns slot i, and
 * has_initial_state nullopt means every sequence continues its slot, both as in
 * the generic kernel. The kernels read the weight tap-major, [W, dim]:
 * weight_tap_major when the caller prepacked it once, else a per-call
 * transpose of weight. mixed_ba (bf16 [T, 2 * Hv], rows contiguous) with ba
 * (float [2, T, Hv], contiguous) asks for ba[i][t][h] = mixed_ba[t][i * Hv + h]
 * in the same launch; returns whether it was written (else the caller fills
 * ba). */
bool causal_conv1d_fn(
    sycl::queue& queue,
    at::Tensor& q,
    at::Tensor& k,
    at::Tensor& v,
    const at::Tensor& x,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& weight_tap_major,
    const std::optional<at::Tensor>& bias,
    at::Tensor& conv_states,
    const std::optional<at::Tensor>& cache_indices,
    const std::optional<at::Tensor>& has_initial_state,
    const at::Tensor& query_start_loc,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    bool use_silu,
    bool apply_l2norm,
    const std::optional<at::Tensor>& mixed_ba = std::nullopt,
    const std::optional<at::Tensor>& ba = std::nullopt);

} // namespace FLASH_NAMESPACE::gdn_xe3
