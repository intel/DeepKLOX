/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * gated_delta_rule_verify: speculative-decode verify of the gated delta rule
 * with a replay log instead of per-token state checkpoints. Validates the
 * arguments and runs the Xe3p kernel (xe_3/gdn_verify_xe3.h has the contract).
 **************************************************************************************************/

#include <torch/types.h>

#include <ATen/xpu/XPUContext.h>
#include <cmath>

#include "../namespace_config.h"

#include "../flash_common_xpu.hpp"
#include "../utils.h"
#include "gdn_host_checks.h"
#include "gdn_interface.h"
#include "xe_3/gdn_verify_xe3.h"

namespace FLASH_NAMESPACE {

namespace {

// Index tensors are int32 or int64, in any layout, and reach the kernel as
// contiguous int32, converted as gated_delta_rule_mtp does. A contiguous int32
// tensor is returned as is, without a dispatcher call.
at::Tensor index_i32(const at::Tensor &t, const char *name) {
  CHECK_DEVICE(t);
  if (t.scalar_type() == at::kInt && t.is_contiguous())
    return t;
  TORCH_CHECK(t.scalar_type() == at::kInt || t.scalar_type() == at::kLong, name,
              " must be int32 or int64");
  return t.to(at::kInt).contiguous();
}

// A_log and dt_bias are float32, float16 or bfloat16 [HV], upcast to float32
// as gated_delta_rule_mtp does; a float32 tensor is returned as is.
at::Tensor gate_param_f32(const at::Tensor &t, int64_t HV, const char *name) {
  check_gate_param_dtype(t, name);
  TORCH_CHECK(t.dim() == 1 && t.size(0) == HV && t.is_contiguous(), name,
              " must be contiguous [HV]");
  return t.scalar_type() == at::kFloat ? t : t.to(at::kFloat);
}

} // namespace

int64_t gated_delta_rule_verify_state_size(int64_t num_v_heads,
                                           int64_t head_v_dim) {
  TORCH_CHECK(num_v_heads > 0 && num_v_heads <= INT32_MAX && head_v_dim > 0 &&
                  head_v_dim <= INT32_MAX,
              "gated_delta_rule_verify_state_size: num_v_heads and head_v_dim "
              "must be positive int32 values");
  TORCH_CHECK(head_v_dim == 64 || head_v_dim == 128 || head_v_dim == 256,
              "gated_delta_rule_verify_state_size: head_v_dim must be "
              "64, 128 or 256");
  return gdn_xe3::gated_delta_rule_verify_state_size(num_v_heads, head_v_dim);
}

at::Tensor gated_delta_rule_verify(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
    at::Tensor &state, const at::Tensor &state_slots,
    const std::optional<at::Tensor> &A_log, const at::Tensor &a,
    const std::optional<at::Tensor> &dt_bias, const at::Tensor &b,
    std::optional<at::Tensor> &out_,
    const std::optional<at::Tensor> &verify_state,
    const std::optional<at::Tensor> &log_slots,
    const std::optional<at::Tensor> &num_replay,
    const std::optional<at::Tensor> &cu_seqlens, double scale,
    bool use_qk_l2norm) {
  TORCH_CHECK(q.is_xpu() && is_xe3p_arch(q.device().index()),
              "gated_delta_rule_verify: requires an Xe3P (CRI) device");
  // Every tensor on q's device: the kernel runs on q's queue.
  auto check_device = [&](const at::Tensor &t, const char *name) {
    CHECK_DEVICE(t);
    TORCH_CHECK(t.device() == q.device(), name, " must be on q's device");
  };
  check_device(q, "q");
  check_device(k, "k");
  check_device(v, "v");
  check_device(a, "a");
  check_device(b, "b");
  // Fused gating (A_log and dt_bias given): a and b are the raw bf16
  // projections. Without them a and b are the precomputed fp32 g and beta.
  TORCH_CHECK(A_log.has_value() == dt_bias.has_value(),
              "A_log and dt_bias must be given together (fused gating) or "
              "both omitted (precomputed g/beta)");
  const bool fused_gates = A_log.has_value();
  if (fused_gates) {
    check_device(*A_log, "A_log");
    check_device(*dt_bias, "dt_bias");
  }
  check_device(state, "state");
  check_device(state_slots, "state_slots");
  TORCH_CHECK(q.dim() == 4 && k.sizes() == q.sizes(),
              "q and k must be [B, T, H, K] (varlen [1, total, H, K])");
  TORCH_CHECK(v.dim() == 4 && v.size(0) == q.size(0) && v.size(1) == q.size(1),
              "v must be [B, T, HV, V] matching q");
  const int64_t B_rect = q.size(0), T = q.size(1), H = q.size(2), K = q.size(3);
  const int64_t HV = v.size(2), V = v.size(3);
  TORCH_CHECK(H > 0 && HV > 0 && HV % H == 0,
              "num_v_heads must be a positive multiple of num_k_heads");
  TORCH_CHECK(q.scalar_type() == at::kBFloat16 &&
                  k.scalar_type() == at::kBFloat16 &&
                  v.scalar_type() == at::kBFloat16,
              "q, k, v must be bfloat16");
  for (const at::Tensor *t : {&a, &b}) {
    TORCH_CHECK(!fused_gates || t->scalar_type() == at::kBFloat16,
                "a and b must be bfloat16");
    TORCH_CHECK(fused_gates || t->scalar_type() == at::kFloat,
                "precomputed gates: a (the decay g) and b (beta) must be "
                "float32");
    TORCH_CHECK(t->dim() == 3 && t->size(0) == B_rect && t->size(1) == T &&
                    t->size(2) == HV,
                "a and b must be [B, T, HV] (varlen [1, total, HV])");
  }
  for (const at::Tensor *t : {&q, &k, &v, &a, &b}) {
    TORCH_CHECK(t->is_contiguous(), "q, k, v, a, b must be contiguous");
  }
  // Undefined with precomputed gates.
  at::Tensor A_log_f, dt_bias_f;
  if (fused_gates) {
    A_log_f = gate_param_f32(*A_log, HV, "A_log");
    dt_bias_f = gate_param_f32(*dt_bias, HV, "dt_bias");
  }

  TORCH_CHECK(state.scalar_type() == at::kFloat ||
                  state.scalar_type() == at::kBFloat16,
              "state must be float32 or bfloat16");
  TORCH_CHECK(state.dim() == 4 && state.size(1) == HV && state.size(2) == V &&
                  state.size(3) == K,
              "state must be [pool, HV, V, K]");
  TORCH_CHECK(state.stride(3) == 1 && state.stride(2) == K &&
                  state.stride(1) == V * K &&
                  (state.size(0) <= 1 || state.stride(0) >= HV * V * K),
              "state slots must be row-major and must not overlap; the pool "
              "axis may be "
              "strided");

  const at::Tensor slots_i32 = index_i32(state_slots, "state_slots");
  TORCH_CHECK(slots_i32.dim() == 2, "state_slots must be [B, width]");
  const int64_t B = slots_i32.size(0), width = slots_i32.size(1);
  at::Tensor cu_i32, log_slots_i32, replay_i32;
  const int *cu_ptr = nullptr;
  if (cu_seqlens.has_value()) {
    check_device(*cu_seqlens, "cu_seqlens");
    cu_i32 = index_i32(*cu_seqlens, "cu_seqlens");
    TORCH_CHECK(cu_i32.dim() == 1 && cu_i32.size(0) == B + 1,
                "cu_seqlens must be [B + 1]");
    TORCH_CHECK(B_rect == 1, "varlen tensors must be packed [1, total, ...]");
    cu_ptr = cu_i32.data_ptr<int>();
  } else {
    TORCH_CHECK(
        B_rect == B && T == width,
        "rectangular q must be [B, width, H, K] for state_slots [B, width]");
  }

  float *log_ptr = nullptr;
  int64_t log_stride = 0;
  const int *log_slots_ptr = nullptr;
  const int *replay_ptr = nullptr;
  if (verify_state.has_value()) {
    const auto &log = *verify_state;
    check_device(log, "verify_state");
    TORCH_CHECK(
        log.scalar_type() == at::kFloat && log.dim() == 2 && log.stride(1) == 1,
        "verify_state must be float32 [pool, n] with unit inner stride");
    const int64_t state_size = gated_delta_rule_verify_state_size(HV, V);
    TORCH_CHECK(log.size(1) >= state_size &&
                    (log.size(0) <= 1 || log.stride(0) >= state_size),
                "verify_state rows must hold "
                "gated_delta_rule_verify_state_size() floats "
                "and must not overlap");
    TORCH_CHECK(log_slots.has_value(), "verify_state requires log_slots");
    check_device(*log_slots, "log_slots");
    log_slots_i32 = index_i32(*log_slots, "log_slots");
    TORCH_CHECK(log_slots_i32.dim() == 2 && log_slots_i32.size(0) == B &&
                    log_slots_i32.size(1) == width - 1,
                "log_slots must be [B, width - 1]");
    log_ptr = log.data_ptr<float>();
    log_stride = log.stride(0);
    log_slots_ptr = log_slots_i32.data_ptr<int>();
    if (num_replay.has_value()) {
      check_device(*num_replay, "num_replay");
      replay_i32 = index_i32(*num_replay, "num_replay");
      TORCH_CHECK(replay_i32.numel() == B, "num_replay must be [B]");
      replay_ptr = replay_i32.data_ptr<int>();
    }
  } else {
    TORCH_CHECK(!log_slots.has_value() && !num_replay.has_value(),
                "log_slots and num_replay need verify_state");
  }

  at::Tensor output;
  if (out_.has_value()) {
    output = *out_;
    check_device(output, "output");
    TORCH_CHECK(output.sizes() == v.sizes() &&
                    output.scalar_type() == v.scalar_type() &&
                    output.is_contiguous(),
                "output must be a contiguous bfloat16 tensor shaped like v");
  } else {
    output = torch::empty_like(v);
  }

  const c10::DeviceGuard device_guard(q.device());
  const float q_scale = scale != 0.0 ? static_cast<float>(scale)
                                     : 1.0f / std::sqrt(static_cast<float>(K));
  TORCH_CHECK(
      gdn_xe3::can_run_gated_delta_rule_verify(q, v, width),
      "gated_delta_rule_verify runs on Xe3p with bf16 inputs, head_k_dim 128, "
      "head_v_dim 64, 128 or 256 and 1 to 8 tokens per sequence");
  auto &queue = at::xpu::getCurrentXPUStream().queue();
  gdn_xe3::gated_delta_rule_verify(queue, output, q, k, v, a, b, A_log_f,
                                   dt_bias_f, state, slots_i32, cu_ptr, log_ptr,
                                   log_stride, log_slots_ptr, replay_ptr,
                                   q_scale, use_qk_l2norm);
  return output;
}

} // namespace FLASH_NAMESPACE
