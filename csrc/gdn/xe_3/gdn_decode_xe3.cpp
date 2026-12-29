/******************************************************************************
 * Copyright (c) 2026, Intel Corporation.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Xe3p backend of the DeepKlox GDN decode and MTP ops, gated_delta_rule_decode
 * and gated_delta_rule_mtp in csrc/gdn/gdn_decode.cpp: the ATen adapter over the
 * recurrent device kernel in
 * csrc/gdn/kernels/gdn_decode/xe35_recurrent_gated_delta_rule_kernels.hpp. See
 * gdn_decode_xe3.h for the call flow and the contract.
 ******************************************************************************/

#include <sycl/sycl.hpp>
#include <torch/all.h>

#include "cutlass/bfloat16.h"

#include "gdn_decode_xe3.h"
#include "utils.h"
#include "gdn/gdn_host_checks.h"
#include "gdn/kernels/gdn_decode/xe35_recurrent_gated_delta_rule_kernels.hpp"

namespace FLASH_NAMESPACE::gdn_xe3 {

namespace {

/* Fused gating: raw a/b in q's dtype, the kernel forms g and beta from A_log and
 * dt_bias. Precomputed: float32 decay g (exp space) and post-sigmoid beta. */
using FusedGates = deepklox::gdn::GatesTokenMajorAct<cutlass::bfloat16_t>;
using PrecomputedGates =
    deepklox::gdn::GatesTokenMajorPrecomputedFp32<cutlass::bfloat16_t>;

/// A_log / dt_bias as the kernel reads them: nullptr with precomputed gates.
const float* gate_param(const at::Tensor& t) {
  return t.defined() ? t.const_data_ptr<float>() : nullptr;
}

/* The kernel instantiates bf16 activations only, same as prefill's bf16-only
 * q/k/v. */
bool dtypes_supported(const at::Tensor& q) {
  return q.scalar_type() == at::kBFloat16;
}

/// Only {32, 64, 128} are instantiated.
bool head_k_dim_supported(const at::Tensor& q) {
  const int64_t k = q.size(-1);
  return k == 32 || k == 64 || k == 128;
}

template <typename StateT, typename GatePolicy>
void launch_gdn_decode(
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
    const int* output_state_indices,
    float scale,
    bool use_qk_l2norm) {
  using T = cutlass::bfloat16_t;

  deepklox::gdn::GDNDecodeArguments args{};
  args.batch_size = gdn_dim_i32(q.size(0), "q.size(0)");
  args.total_seqlen = args.batch_size;
  args.num_k_heads = gdn_dim_i32(q.size(1), "q.size(1)");
  args.num_v_heads = gdn_dim_i32(v.size(1), "v.size(1)");
  args.head_k_dim = gdn_dim_i32(q.size(2), "q.size(2)");
  args.head_v_dim = gdn_dim_i32(v.size(2), "v.size(2)");
  args.ssm_state_stride_0 = state.stride(0);

  args.q = q.const_data_ptr();
  args.k = k.const_data_ptr();
  args.v = v.const_data_ptr();
  args.beta_logits = b.const_data_ptr();
  args.a = a.const_data_ptr();
  args.A_log = gate_param(A_log);
  args.dt_bias = gate_param(dt_bias);
  args.query_start_loc = nullptr;
  args.cache_indices = state_indices.const_data_ptr<int>();
  // Optional separate write slots.
  args.out_cache_indices = output_state_indices;
  // A selected slot always carries over its state (there is no
  // has_initial_state input in DeepKlox's decode contract); null does that.
  args.has_initial_state = nullptr;
  args.core_attn_out = output.data_ptr();
  args.ssm_state = state.data_ptr();
  args.q_scale = scale;
  args.use_qk_l2norm = use_qk_l2norm;

  const auto status =
      deepklox::gdn::recurrent_gated_delta_rule_launch<T, StateT, GatePolicy>(
          queue, args);
  TORCH_CHECK(
      status == cutlass::Status::kSuccess,
      "Xe3p GDN decode launcher rejected the problem shape");
}

template <typename StateT, typename GatePolicy>
void launch_gdn_decode_mtp(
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
    bool use_qk_l2norm) {
  using T = cutlass::bfloat16_t;

  deepklox::gdn::GDNDecodeMtpArguments args{};
  args.batch_size = batch_size;
  args.num_spec_tokens = num_spec_tokens;
  // q's trailing dims are identical for rectangular [B, T, H, K] and packed
  // varlen [1, total, H, K]; q.size(0) * q.size(1) is the packed token count
  // in both layouts (dim 0 is 1 in varlen mode).
  args.total_seqlen = gdn_dim_i32_product(q.size(0), q.size(1), "q.size(0) * q.size(1)");
  args.num_k_heads = gdn_dim_i32(q.size(-2), "q.size(-2)");
  args.num_v_heads = gdn_dim_i32(v.size(-2), "v.size(-2)");
  args.head_k_dim = gdn_dim_i32(q.size(-1), "q.size(-1)");
  args.head_v_dim = gdn_dim_i32(v.size(-1), "v.size(-1)");
  args.ssm_state_stride_0 = state.stride(0);
  args.intermediate_state_stride_0 = intermediate_stride_0;

  args.q = q.const_data_ptr();
  args.k = k.const_data_ptr();
  args.v = v.const_data_ptr();
  args.beta_logits = b.const_data_ptr();
  args.a = a.const_data_ptr();
  args.A_log = gate_param(A_log);
  args.dt_bias = gate_param(dt_bias);
  args.query_start_loc = cu_seqlens;
  args.cache_indices = state_indices.const_data_ptr<int>();
  args.out_cache_indices = output_state_indices;
  args.per_token_cache_indices = ssm_state_indices;
  // Same as decode: a selected slot always carries over its existing state.
  args.has_initial_state = nullptr;
  args.core_attn_out = output.data_ptr();
  args.ssm_state = state.data_ptr();
  args.intermediate_states = intermediate_buffer;
  args.intermediate_by_pool = intermediate_by_pool;
  args.disable_state_update = disable_state_update;
  args.q_scale = scale;
  args.use_qk_l2norm = use_qk_l2norm;

  const auto status =
      deepklox::gdn::recurrent_gated_delta_rule_mtp_launch<T, StateT, GatePolicy>(
          queue, args);
  TORCH_CHECK(
      status == cutlass::Status::kSuccess,
      "Xe3p GDN decode MTP launcher rejected the problem shape");
}

} // namespace

bool can_run_gated_delta_rule_decode(const at::Tensor& q, const at::Tensor& state) {
  (void)state; // fp32 and bf16 state are both supported; nothing to gate here.
  return dtypes_supported(q) && head_k_dim_supported(q);
}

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
    const int* output_state_indices,
    float scale,
    bool use_qk_l2norm) {
  TORCH_CHECK(
      can_run_gated_delta_rule_decode(q, state),
      "unsupported Xe3p GDN decode configuration");
  // The state dtype and the gate policy pick the instantiation; the call is one.
  auto launch = [&](auto state_tag, auto gates_tag) {
    launch_gdn_decode<decltype(state_tag), decltype(gates_tag)>(
        queue, output, q, k, v, b, a, A_log, dt_bias, state, state_indices,
        output_state_indices, scale, use_qk_l2norm);
  };
  auto by_gates = [&](auto state_tag) {
    if (A_log.defined()) {
      launch(state_tag, FusedGates{});
    } else {
      launch(state_tag, PrecomputedGates{});
    }
  };
  if (state.scalar_type() == at::kFloat) {
    by_gates(float{});
  } else if (state.scalar_type() == at::kBFloat16) {
    by_gates(cutlass::bfloat16_t{});
  } else {
    TORCH_CHECK(false, "Xe3p GDN decode/MTP: no build for a ",
                state.scalar_type(), " state (float32 or bfloat16)");
  }
}

bool can_run_gated_delta_rule_mtp(
    const at::Tensor& q, const at::Tensor& state, int num_spec_tokens) {
  (void)state;
  return dtypes_supported(q) && head_k_dim_supported(q) &&
      deepklox::gdn::is_supported_num_spec_tokens(num_spec_tokens);
}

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
    bool use_qk_l2norm) {
  TORCH_CHECK(
      can_run_gated_delta_rule_mtp(q, state, num_spec_tokens),
      "unsupported Xe3p GDN decode MTP configuration");
  auto launch = [&](auto state_tag, auto gates_tag) {
    launch_gdn_decode_mtp<decltype(state_tag), decltype(gates_tag)>(
        queue, output, q, k, v, b, a, A_log, dt_bias, state, state_indices,
        ssm_state_indices, intermediate_buffer, intermediate_stride_0,
        intermediate_by_pool, output_state_indices, disable_state_update,
        batch_size, num_spec_tokens, cu_seqlens, scale, use_qk_l2norm);
  };
  auto by_gates = [&](auto state_tag) {
    if (A_log.defined()) {
      launch(state_tag, FusedGates{});
    } else {
      launch(state_tag, PrecomputedGates{});
    }
  };
  if (state.scalar_type() == at::kFloat) {
    by_gates(float{});
  } else if (state.scalar_type() == at::kBFloat16) {
    by_gates(cutlass::bfloat16_t{});
  } else {
    TORCH_CHECK(false, "Xe3p GDN decode/MTP: no build for a ",
                state.scalar_type(), " state (float32 or bfloat16)");
  }
}

namespace {

template <typename StateT, typename Gates>
void launch_prefill_recurrent_mtp(
    sycl::queue& queue,
    deepklox::gdn::GDNDecodeMtpArguments const& args) {
  const auto status = args.cache_indices == nullptr
      ? deepklox::gdn::recurrent_gated_delta_rule_mtp_launch<
            cutlass::bfloat16_t, StateT, Gates, /*kIdentitySlots=*/true>(queue, args)
      : deepklox::gdn::recurrent_gated_delta_rule_mtp_launch<
            cutlass::bfloat16_t, StateT, Gates>(queue, args);
  TORCH_CHECK(
      status == cutlass::Status::kSuccess,
      "Xe3p GDN recurrent prefill: MTP launcher rejected the problem shape");
}

} // namespace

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
    bool use_qk_l2norm) {
  deepklox::gdn::GDNDecodeMtpArguments args{};
  args.batch_size = batch_size;
  args.num_spec_tokens = num_spec_tokens;
  args.total_seqlen = gdn_dim_i32(q.size(0), "q.size(0)");
  args.num_k_heads = gdn_dim_i32(q.size(1), "q.size(1)");
  args.num_v_heads = gdn_dim_i32(v.size(1), "v.size(1)");
  args.head_k_dim = gdn_dim_i32(q.size(2), "q.size(2)");
  args.head_v_dim = gdn_dim_i32(v.size(2), "v.size(2)");
  args.ssm_state_stride_0 = final_state.stride(0);

  args.q = q.const_data_ptr();
  args.k = k.const_data_ptr();
  args.v = v.const_data_ptr();
  args.a = g.const_data_ptr<float>();
  args.beta_logits = beta.const_data_ptr<float>();
  args.A_log = A_log;
  args.dt_bias = dt_bias;
  args.query_start_loc = query_start_loc;
  // Null cache_indices: sequence bi reads state_in[bi] and writes final_state[bi].
  args.cache_indices = cache_indices;
  args.has_initial_state = has_initial_state;
  args.zero_initial_state = zero_initial_state;
  args.core_attn_out = output.data_ptr();
  args.ssm_state = final_state.data_ptr();
  args.ssm_state_in = state_in;
  args.ssm_state_in_stride_0 = state_in_stride_0;
  args.disable_state_update = false;
  args.q_scale = scale;
  args.use_qk_l2norm = use_qk_l2norm;

  // state_in and final_state share one dtype, fp32 or bf16; the kernel holds
  // the state in fp32 registers either way.
  auto launch = [&](auto state_tag) {
    using StateT = decltype(state_tag);
    if (A_log != nullptr) {
      launch_prefill_recurrent_mtp<
          StateT, deepklox::gdn::GatesTokenMajorFp32<cutlass::bfloat16_t>>(
          queue, args);
    } else {
      launch_prefill_recurrent_mtp<
          StateT,
          deepklox::gdn::GatesTokenMajorPrecomputedFp32<cutlass::bfloat16_t>>(
          queue, args);
    }
  };
  if (final_state.scalar_type() == at::kBFloat16) {
    launch(cutlass::bfloat16_t{});
  } else if (final_state.scalar_type() == at::kFloat) {
    launch(float{});
  } else {
    TORCH_CHECK(false, "Xe3p GDN prefill MTP route: no build for a ",
                final_state.scalar_type(), " state (float32 or bfloat16)");
  }
}

} // namespace FLASH_NAMESPACE::gdn_xe3
