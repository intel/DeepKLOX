/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include <ATen/ATen.h>
#include <sycl/sycl.hpp>

#include "../../namespace_config.h"

/* Xe3p backend of the DeepKlox GDN decode and MTP ops, and their only one: an
 * input can_run declines, or a non-Xe3p device, raises in gdn_decode.cpp.
 *
 * Call flow. deepklox.gated_delta_rule_decode / gated_delta_rule_mtp
 * (deepklox/gdn_interface.py) validate their arguments, resolve `scale`, and call
 * _C.gated_delta_rule_decode / _C.gated_delta_rule_mtp in csrc/gdn/gdn_decode.cpp,
 * which first rejects a non-Xe3P device, then, under a DeviceGuard on q:
 *   1. validates shapes, dtypes and devices (shared by every backend);
 *   2. resolves pool vs direct state mode, and the gather/scatter fallback for a
 *      separate output_state_indices (decode) or capture mode (MTP);
 *   3. requires gdn_xe3::can_run_gated_delta_rule_decode / _mtp, raising
 *      otherwise, then calls the function below.
 *
 * Contract, in the terms of the test references (decode_delta_rule / verify_delta_rule
 * in tests/gdn/reference_delta_rule.py):
 *   q, k     [B, H, K] (decode) or [B, T, H, K] / packed [1, total, H, K] (MTP) bf16.
 *   v        [B, HV, V] / [B, T, HV, V] / [1, total, HV, V] bf16.
 *   a, b     raw softplus/sigmoid inputs, [B, HV] / [B, T, HV] / [1, total, HV],
 *            same dtype as q (DeepKlox's token-major, activation-dtype gate
 *            convention: GatesTokenMajorAct in xe35_recurrent_gated_delta_rule.hpp).
 *   A_log, dt_bias   [HV] fp32.
 *   Precomputed gates instead: A_log and dt_bias undefined, a the fp32 decay g
 *            (exp space) and b the fp32 post-sigmoid beta, same shapes
 *            (GatesTokenMajorPrecomputedFp32).
 *   state    V-major, K-last: [pool_size, HV, V, K] fp32 or bf16, updated in place.
 *   scale    multiplies q after the optional L2-norm (use_qk_l2norm).
 * Neither a nor b is written. */

namespace FLASH_NAMESPACE::gdn_xe3 {

/* Whether the Xe3p recurrent kernel can serve this decode call: q/output must be
 * bf16 (the only activation dtype the kernel instantiates) and head_k_dim must be
 * one of {32, 64, 128}. Every other invariant (HV % H == 0, V % 32 == 0, state
 * dtype fp32/bf16, contiguous inputs) is checked before, in gdn_decode.cpp. */
bool can_run_gated_delta_rule_decode(const at::Tensor& q, const at::Tensor& state);

void gated_delta_rule_decode(
    sycl::queue& queue,
    at::Tensor& output,
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& b,
    const at::Tensor& a,
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    at::Tensor& state,
    const at::Tensor& state_indices,
    const int* output_state_indices,  // [B] write slots, or nullptr for in place
    float scale,
    bool use_qk_l2norm);

/// Same gate as decode, plus num_spec_tokens in [1, kMaxSpecTokens=64].
bool can_run_gated_delta_rule_mtp(
    const at::Tensor& q,
    const at::Tensor& state,
    int num_spec_tokens);

void gated_delta_rule_mtp(
    sycl::queue& queue,
    at::Tensor& output,
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& b,
    const at::Tensor& a,
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    at::Tensor& state,
    const at::Tensor& state_indices,
    const int* ssm_state_indices,
    void* intermediate_buffer,
    int64_t intermediate_stride_0,
    bool intermediate_by_pool,
    const int* output_state_indices,
    bool disable_state_update,
    int batch_size,
    int num_spec_tokens,
    const int* cu_seqlens,
    float scale,
    bool use_qk_l2norm);

/* MTP adapter for validated tiny prefills. q/k [T, Hk, K], v/output [T, Hv, V],
 * fp32 gates [T, Hv]: activated g/beta, or raw a/b when A_log/dt_bias are set.
 * Writes final_state [B, Hv, V, K] (fp32 or bf16) for every sequence, at slot
 * cache_indices[b] (nullptr: slot b for sequence b). Reads state_in, in final_state's dtype (stride
 * state_in_stride_0) at the same slot where has_initial_state is true (nullptr:
 * every sequence carries state), unless zero_initial_state, which starts every
 * sequence from zeros and needs a null cache_indices. nullptr query_start_loc
 * means one sequence of num_spec_tokens tokens. */
void prefill_recurrent_mtp(
    sycl::queue& queue,
    at::Tensor& output,
    at::Tensor& final_state,
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& g,
    const at::Tensor& beta,
    const float* A_log,
    const float* dt_bias,
    const void* state_in,
    int64_t state_in_stride_0,
    const int* cache_indices,
    const bool* has_initial_state,
    bool zero_initial_state,
    const int* query_start_loc,
    int batch_size,
    int num_spec_tokens,
    float scale,
    bool use_qk_l2norm);

} // namespace FLASH_NAMESPACE::gdn_xe3
