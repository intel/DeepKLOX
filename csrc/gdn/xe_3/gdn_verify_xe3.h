/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include <ATen/ATen.h>
#include <sycl/sycl.hpp>

#include "../../namespace_config.h"

/* Xe3p backend of gated_delta_rule_verify (csrc/gdn/gdn_verify.cpp validates
 * the arguments and calls it; the device kernel is
 * gdn/kernels/gdn_decode/xe35_gated_delta_rule_verify_kernels.hpp).
 *
 * A verify step of the gated delta rule that keeps one fp32 state per sequence
 * instead of a checkpoint per token. For sequence s with tokens t = 0..len-1:
 *   1. S = state[state_slots[s, 0]].
 *   2. S is advanced by the log entries log[log_slots[s, e]], e < num_replay[s]
 *      (the log ends at the first negative log slot): tokens 1..num_replay[s]
 *      the previous verify of s recorded there. With num_replay = accepted - 1
 *      of that verify, S becomes the state after its accepted prefix.
 *   3. The tokens run the gated delta rule (either gate form, optional L2 norm)
 *      and write every output. The state after token 0 is written back to
 *      state_slots[s, 0]; for t >= 1 it is written to state_slots[s, t] when
 *      that slot is >= 0 (optional checkpoints); token t >= 1 is recorded in
 *      log[log_slots[s, t - 1]], replacing the replayed entry.
 * A negative state_slots[s, 0] marks an inactive sequence: zero outputs, no
 * state or log access. An inactive sequence, or one without tokens, returns
 * before step 2, so its entries stay pending for its next call. Index values
 * are not checked: slots and log slots must be in range and distinct (a
 * checkpoint slot is not the base slot, no slot is shared between sequences),
 * and cu_seqlens must delimit at most `width` tokens per sequence inside the
 * token tensors.
 *
 *   q, k       [tokens, H, K] bf16, K = 128.
 *   v          [tokens, HV, V] bf16, V in {64, 128, 256}.
 *   a, b       [tokens, HV] bf16 raw gate logits; with undefined A_log and
 *              dt_bias, the fp32 decay g (exp space) and post-sigmoid beta.
 *   A_log, dt_bias  [HV] fp32, or both undefined (precomputed gates).
 *   state      [pool, HV, V, K] fp32 or bf16, slot-strided, row-major within a
 *              slot. The recurrence runs in fp32 either way; a bf16 pool only
 *              rounds the state on every store.
 *   log        [log_pool, >= gated_delta_rule_verify_state_size()] fp32,
 *              slot-strided; one entry per slot.
 *   log_slots  [B, width - 1] int32.
 *   tokens     width per sequence (rectangular) or cu_seqlens [B + 1],
 *              len <= width <= 8. */

namespace FLASH_NAMESPACE::gdn_xe3 {

/// Floats one log slot (one entry) needs.
int64_t gated_delta_rule_verify_state_size(int64_t num_v_heads,
                                           int64_t head_v_dim);

bool can_run_gated_delta_rule_verify(const at::Tensor &q, const at::Tensor &v,
                                     int64_t width);

void gated_delta_rule_verify(sycl::queue &queue, at::Tensor &output,
                             const at::Tensor &q, const at::Tensor &k,
                             const at::Tensor &v, const at::Tensor &a,
                             const at::Tensor &b, const at::Tensor &A_log,
                             const at::Tensor &dt_bias, at::Tensor &state,
                             const at::Tensor &state_slots, // [B, width] int32
                             const int *cu_seqlens, // [B + 1] or nullptr
                             float *log,            // or nullptr
                             int64_t log_stride,
                             const int *log_slots,  // [B, width - 1] or nullptr
                             const int *num_replay, // [B] or nullptr
                             float scale, bool use_qk_l2norm);

} // namespace FLASH_NAMESPACE::gdn_xe3
