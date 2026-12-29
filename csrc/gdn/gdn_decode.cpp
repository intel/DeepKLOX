/******************************************************************************
 * Copyright (c) 2026, Intel Corporation.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * GDN Decode Implementation for XPU
 * Implements unified V-major decode and multi-token processing:
 *   - gated_delta_rule_decode() : V-major state [B, HV, V, K]
 *   - gated_delta_rule_mtp()    : Multi-token (T > 1), rectangular [B, T, ...]
 *                                 or packed variable-length (cu_seqlens)
 *
 * Parameter conventions follow FlashInfer's gdn_decode.py.
 ******************************************************************************/

#include <torch/types.h>
#include <ATen/xpu/XPUContext.h>
#include <cmath>
#include <limits>
#include <string>

#include "../namespace_config.h"
#include "../flash_common_xpu.hpp"
#include "../utils.h"
#include "gdn_host_checks.h"
#include "gdn_interface.h"
#include "xe_3/gdn_decode_xe3.h"

namespace FLASH_NAMESPACE {

// ============================================================================
// Helper: validate common decode inputs (q, k, v, A_log, a, dt_bias, b)
// ============================================================================
static void validate_decode_inputs(
    const at::Tensor &q,
    const at::Tensor &k,
    const at::Tensor &v,
    const std::optional<at::Tensor> &A_log,
    const at::Tensor &a,
    const std::optional<at::Tensor> &dt_bias,
    const at::Tensor &b,
    int B, int T, int H, int HV, int K, int V
) {
    // Fused gating (A_log and dt_bias given): a and b are the raw projections in
    // q's dtype. Precomputed gates (neither given): a is the decay g in exp
    // space and b the post-sigmoid beta, both float32.
    TORCH_CHECK(A_log.has_value() == dt_bias.has_value(),
                "A_log and dt_bias must be given together (fused gating) or "
                "both omitted (precomputed g/beta)");
    const bool fused_gates = A_log.has_value();
    CHECK_DEVICE(q);
    CHECK_DEVICE(k);
    CHECK_DEVICE(v);
    CHECK_DEVICE(a);
    CHECK_DEVICE(b);

    auto q_type = q.scalar_type();
    TORCH_CHECK(q_type == at::ScalarType::Half || q_type == at::ScalarType::BFloat16,
                "q must be float16 or bfloat16, got ", q.dtype());
    TORCH_CHECK(k.scalar_type() == q_type, "k must have same dtype as q");
    TORCH_CHECK(v.scalar_type() == q_type, "v must have same dtype as q");

    TORCH_CHECK(q.dim() == 4, "q must be 4D [B, T, H, K]");
    TORCH_CHECK(k.dim() == 4, "k must be 4D [B, T, H, K]");
    TORCH_CHECK(v.dim() == 4, "v must be 4D [B, T, HV, V]");

    CHECK_SHAPE(q, B, T, H, K);
    CHECK_SHAPE(k, B, T, H, K);
    CHECK_SHAPE(v, B, T, HV, V);

    TORCH_CHECK(a.dim() == 3, "a must be 3D [B, T, HV]");
    CHECK_SHAPE(a, B, T, HV);
    TORCH_CHECK(b.dim() == 3, "b must be 3D [B, T, HV]");
    CHECK_SHAPE(b, B, T, HV);

    if (fused_gates) {
        const auto &A_log_t = A_log.value();
        const auto &dt_bias_t = dt_bias.value();
        TORCH_CHECK(A_log_t.is_xpu(), "A_log must be on XPU");
        TORCH_CHECK(dt_bias_t.is_xpu(), "dt_bias must be on XPU");
        // A_log / dt_bias are tiny per-head vectors ([HV]); accept float32,
        // float16 or bfloat16 and upcast to float32 in the wrapper so the
        // caller does not have to pre-cast them every step.
        check_gate_param_dtype(A_log_t, "A_log");
        TORCH_CHECK(A_log_t.dim() == 1 && A_log_t.size(0) == HV,
                    "A_log must be 1D [HV=", HV, "], got ", A_log_t.sizes());
        TORCH_CHECK(dt_bias_t.dim() == 1 && dt_bias_t.size(0) == HV,
                    "dt_bias must be 1D [HV=", HV, "], got ", dt_bias_t.sizes());
        check_gate_param_dtype(dt_bias_t, "dt_bias");
        TORCH_CHECK(A_log_t.is_contiguous(), "A_log must be contiguous");
        TORCH_CHECK(dt_bias_t.is_contiguous(), "dt_bias must be contiguous");
        TORCH_CHECK(a.scalar_type() == q_type, "a must have same dtype as q");
        TORCH_CHECK(b.scalar_type() == q_type, "b must have same dtype as q");
    } else {
        TORCH_CHECK(a.scalar_type() == at::kFloat,
                    "precomputed gates: a (the decay g) must be float32, got ",
                    a.dtype());
        TORCH_CHECK(b.scalar_type() == at::kFloat,
                    "precomputed gates: b (beta) must be float32, got ",
                    b.dtype());
    }

    TORCH_CHECK(q.is_contiguous(), "q must be contiguous");
    TORCH_CHECK(k.is_contiguous(), "k must be contiguous");
    TORCH_CHECK(v.is_contiguous(), "v must be contiguous");
    TORCH_CHECK(a.is_contiguous(), "a must be contiguous");
    TORCH_CHECK(b.is_contiguous(), "b must be contiguous");

    TORCH_CHECK(H > 0 && HV > 0 && B > 0,
                "gated_delta_rule_decode: B, H and HV must be positive");
    TORCH_CHECK(HV % H == 0,
                "num_v_heads must be divisible by num_k_heads, got ", HV,
                " and ", H);
    TORCH_CHECK(K == 32 || K == 64 || K == 128 || K == 256,
                "K must be one of 32, 64, 128, or 256, got K=", K);
    TORCH_CHECK(V % 32 == 0,
                "V must be divisible by 32 for the native kernel, got V=", V);
}

// The kernels step between pool slots by stride(0) and address a slot as
// row-major [HV, V, K].
static void check_state_pool_layout(const at::Tensor &pool, int V, int K) {
    TORCH_CHECK(pool.stride(3) == 1 &&
                    pool.stride(2) == K &&
                    pool.stride(1) == static_cast<int64_t>(V) * K,
                "initial_state must be row-major contiguous within each pool "
                "slot ([HV, V, K]); the pool axis (dim 0) may be strided");
}


// ============================================================================
// Decode (V-major / K-last state): gated_delta_rule_decode
// ============================================================================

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
    bool use_fused_gated_rmsnorm,                        // fuse gated RMSNorm output stage
    std::optional<at::Tensor> &output_gate,              // [B, 1, HV, V] (fused norm)
    std::optional<at::Tensor> &norm_weight,              // [V] (fused norm)
    double norm_eps,
    const std::string &norm_activation
) {
    TORCH_CHECK(q.is_xpu() && is_xe3p_arch(q.device().index()),
                "gated_delta_rule_decode: requires an Xe3P (CRI) device");
    check_same_device("gated_delta_rule_decode", q, {&k, &v, &a, &b},
                      {&state, &A_log, &dt_bias, &out_, &initial_state,
                       &initial_state_indices, &output_state_indices,
                       &output_gate, &norm_weight});
    TORCH_CHECK(q.dim() == 4 && v.dim() == 4,
                "gated_delta_rule_decode: q and v must be 4D");
    int B_val = gdn_dim_i32(q.size(0), "B_val");
    int T_val = gdn_dim_i32(q.size(1), "T_val");
    int H = gdn_dim_i32(q.size(2), "H");
    int K_val = gdn_dim_i32(q.size(3), "K_val");
    int HV = gdn_dim_i32(v.size(2), "HV");
    int V_val = gdn_dim_i32(v.size(3), "V_val");

    TORCH_CHECK(T_val == 1, "Decode only supports T=1, got T=", T_val);

    validate_decode_inputs(q, k, v, A_log, a, dt_bias, b,
                           B_val, T_val, H, HV, K_val, V_val);
    const c10::DeviceGuard device_guard(q.device());

    // Fused gated RMSNorm output stage: the API is wired through but the
    // in-kernel fusion is not implemented yet. Reject the enabled path here;
    // argument validation lives at the Python boundary.
    TORCH_CHECK(!use_fused_gated_rmsnorm,
                "gated_delta_rule_decode: fused gated RMSNorm is not yet "
                "implemented in the XPU kernel; call with "
                "use_fused_gated_rmsnorm=false and apply RMSNormGated "
                "externally.");
    (void)output_gate;
    (void)norm_weight;
    (void)norm_eps;
    (void)norm_activation;

    // Pool mode vs direct mode
    bool use_pool = initial_state.has_value();
    TORCH_CHECK(use_pool == initial_state_indices.has_value(),
                "initial_state and initial_state_indices must be provided together");

    if (output_state_indices.has_value()) {
        TORCH_CHECK(use_pool, "output_state_indices can only be used with initial_state (pool mode)");
        auto& osi = output_state_indices.value();
        CHECK_DEVICE(osi);
        TORCH_CHECK(osi.dim() == 1 && osi.size(0) == B_val,
                     "output_state_indices must be 1D [B=", B_val, "]");
    }

    at::Tensor kernel_state;
    at::Tensor kernel_state_indices;
    at::Tensor kernel_write_indices;  // Xe3p split-slot path only
    at::Tensor valid_state_mask;
    at::Tensor write_indices;
    bool direct_pool = false;

    if (use_pool) {
        auto& is = initial_state.value();
        auto& isi = initial_state_indices.value();
        int pool_size = gdn_dim_i32(is.size(0), "pool_size");
        CHECK_DEVICE(is);
        CHECK_DEVICE(isi);
        TORCH_CHECK(is.dim() == 4, "initial_state must be 4D [pool_size, HV, V, K]");
        CHECK_SHAPE(is, pool_size, HV, V_val, K_val);
        check_state_pool_layout(is, V_val, K_val);
        TORCH_CHECK(isi.dim() == 1 && isi.size(0) == B_val,
                     "initial_state_indices must be 1D [B=", B_val, "]");
        TORCH_CHECK(isi.scalar_type() == at::kInt || isi.scalar_type() == at::kLong,
                    "initial_state_indices must be int32 or int64");
        TORCH_CHECK(is.scalar_type() == at::kFloat ||
                        is.scalar_type() == at::kBFloat16,
                    "initial_state must be float32 or bfloat16");

        bool xe3_split_slots = false;
        // The Xe3p kernel reads and writes the pool through both index sets,
        // so no gather, nonzero() or scatter is needed.
        xe3_split_slots = output_state_indices.has_value() &&
            gdn_xe3::can_run_gated_delta_rule_decode(q, is);
        if (xe3_split_slots) {
            auto& osi = output_state_indices.value();
            TORCH_CHECK(osi.scalar_type() == at::kInt ||
                            osi.scalar_type() == at::kLong,
                        "output_state_indices must be int32 or int64");
            direct_pool = true;
            kernel_state = is;
            kernel_state_indices = isi.to(torch::kInt32).contiguous();
            kernel_write_indices = osi.to(torch::kInt32).contiguous();
        } else if (output_state_indices.has_value()) {
            valid_state_mask = isi.ge(0);
            auto safe_read_indices = torch::where(
                valid_state_mask, isi, torch::zeros_like(isi)).to(torch::kLong);
            kernel_state = is.index_select(0, safe_read_indices).contiguous();
            kernel_state_indices = torch::arange(
                B_val, torch::dtype(torch::kInt32).device(q.device()));
            auto& osi = output_state_indices.value();
            TORCH_CHECK(osi.scalar_type() == at::kInt ||
                            osi.scalar_type() == at::kLong,
                        "output_state_indices must be int32 or int64");
            write_indices = osi;
        } else {
            // The native kernel supports a strided state pool and slot ids
            // directly. Avoid the wrapper-side gather/scatter when read and
            // write target the same slot (the common decode path).
            direct_pool = true;
            kernel_state = is;
            kernel_state_indices = isi.to(torch::kInt32).contiguous();
        }
    } else {
        TORCH_CHECK(state.has_value(), "Either state or initial_state must be provided");
        auto& s = state.value();
        CHECK_DEVICE(s);
        CHECK_SHAPE(s, B_val, HV, V_val, K_val);
        TORCH_CHECK(s.is_contiguous(), "state must be contiguous");
        TORCH_CHECK(s.scalar_type() == at::kFloat ||
                        s.scalar_type() == at::kBFloat16,
                    "state must be float32 or bfloat16");
        kernel_state = s;
        kernel_state_indices = torch::arange(
            B_val, torch::dtype(torch::kInt32).device(q.device()));
    }

    // Allocate output
    auto opts = q.options();

    at::Tensor output;
    if (out_.has_value()) {
        output = out_.value();
        CHECK_DEVICE(output);
        CHECK_SHAPE(output, B_val, T_val, HV, V_val);
        TORCH_CHECK(output.scalar_type() == q.scalar_type(),
                    "output must have same dtype as q");
        TORCH_CHECK(output.is_contiguous(), "output must be contiguous");
    } else {
        output = torch::empty({B_val, T_val, HV, V_val}, opts);
    }

    // Scale
    float _scale = (scale != 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(K_val)));

    auto q_3d = q.view({B_val, H, K_val});
    auto k_3d = k.view({B_val, H, K_val});
    auto v_3d = v.view({B_val, HV, V_val});
    auto a_2d = a.view({B_val, HV});
    auto b_2d = b.view({B_val, HV});
    auto output_3d = output.view({B_val, HV, V_val});
    auto& queue = at::xpu::getCurrentXPUStream().queue();
    // A_log / dt_bias are read as float* by the kernels; upcast the tiny
    // per-head vectors to float32 when needed (no-op when already float32).
    // Precomputed gates carry neither: the tensors stay undefined.
    const auto to_f32 = [](const std::optional<at::Tensor> &t) {
        return !t.has_value() ? at::Tensor()
            : t->scalar_type() == at::kFloat ? *t : t->to(at::kFloat);
    };
    const auto A_log_f = to_f32(A_log);
    const auto dt_bias_f = to_f32(dt_bias);
    // Only the Xe3p kernel exists: a shape it does not cover is an error.
    // Raised before the kernel, so no state is written.
    TORCH_CHECK(
        gdn_xe3::can_run_gated_delta_rule_decode(q_3d, kernel_state),
        "gated_delta_rule_decode on Xe3p supports bf16 q with head_k_dim "
        "32, 64 or 128; got ", q.scalar_type(), " q with head_k_dim ",
        K_val);
    gdn_xe3::gated_delta_rule_decode(
        queue, output_3d, q_3d, k_3d, v_3d, b_2d, a_2d, A_log_f,
        dt_bias_f, kernel_state, kernel_state_indices,
        kernel_write_indices.defined()
            ? kernel_write_indices.const_data_ptr<int>() : nullptr,
        _scale, use_qk_l2norm);

    if (use_pool && !direct_pool) {
        output.masked_fill_(valid_state_mask.logical_not().view({B_val, 1, 1, 1}), 0);
        auto valid_write_mask = valid_state_mask.logical_and(write_indices.ge(0));
        auto write_positions = torch::nonzero(valid_write_mask).view({-1});
        auto destination_indices =
            write_indices.index_select(0, write_positions).to(torch::kLong);
        initial_state.value().index_copy_(
            0, destination_indices,
            kernel_state.index_select(0, write_positions));
    }

    at::Tensor return_state = use_pool ? initial_state.value() : state.value();
    return {output, return_state};
}


// ============================================================================
// Conv + decode: gated_delta_rule_decode_with_conv
// ============================================================================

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
    const at::Tensor &cache_indices,                     // [B], int32: slot of both pools
    const std::optional<at::Tensor> &out_,               // [B, 1, HV, V]
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    double scale,                                        // 0 selects 1 / sqrt(K)
    const std::optional<at::Tensor> &weight_tap_major    // [conv_width, dim]
) {
    // cache_indices: -1 or distinct slots in [0, pool); read on the device, so not checked here.
    const c10::DeviceGuard device_guard(x.device());
    TORCH_CHECK(x.is_xpu() && is_xe3p_arch(x.device().index()),
                "gated_delta_rule_decode_with_conv: requires an Xe3P (CRI) device");
    check_same_device("gated_delta_rule_decode_with_conv", x,
                      {&weight, &conv_state, &A_log, &a, &dt_bias, &b, &initial_state,
                       &cache_indices},
                      {&bias, &out_, &weight_tap_major});
    TORCH_CHECK(x.dim() == 2 || (x.dim() == 3 && x.size(1) == 1),
                "x must be [B, dim] or [B, 1, dim], got ", x.sizes());
    const int64_t B_val = x.size(0);
    const int64_t H = num_k_heads, HV = num_v_heads;
    const int64_t K_val = head_k_dim, V_val = head_v_dim;
    const auto x_2d = x.view({B_val, x.size(-1)});

    at::Tensor output;
    if (out_.has_value()) {
        output = out_.value();
        CHECK_DEVICE(output);
        CHECK_SHAPE(output, B_val, 1, HV, V_val);
        TORCH_CHECK(output.scalar_type() == x.scalar_type(), "output must have x's dtype");
        TORCH_CHECK(output.is_contiguous(), "output must be contiguous");
        TORCH_CHECK(!output.is_alias_of(x) && !output.is_alias_of(conv_state) &&
                        !output.is_alias_of(initial_state),
                    "output must not share storage with x, conv_state or initial_state");
    } else {
        output = torch::empty({B_val, 1, HV, V_val}, x.options());
    }
    const float _scale = (scale != 0.0) ? static_cast<float>(scale)
                                        : 1.0f / std::sqrt(static_cast<float>(K_val));

    // The conv rolls conv_state before the decode runs: check here what only the decode checks.
    TORCH_CHECK(H > 0 && HV > 0 && HV % H == 0,
                "num_k_heads and num_v_heads must be positive and num_v_heads divisible by "
                "num_k_heads, got ", H, " and ", HV);
    CHECK_DEVICE(initial_state);
    CHECK_DEVICE(a);
    CHECK_DEVICE(b);
    CHECK_DEVICE(A_log);
    CHECK_DEVICE(dt_bias);
    TORCH_CHECK(K_val == 32 || K_val == 64 || K_val == 128,
                "head_k_dim must be 32, 64 or 128, got ", K_val);
    TORCH_CHECK(scale >= 0.0, "scale must be >= 0 (0 selects 1 / sqrt(head_k_dim)), got ",
                scale);
    TORCH_CHECK(initial_state.dim() == 4, "initial_state must be [pool, HV, V, K]");
    CHECK_SHAPE(initial_state, initial_state.size(0), HV, V_val, K_val);
    TORCH_CHECK(conv_state.dim() == 3 && conv_state.size(0) == initial_state.size(0),
                "conv_state and initial_state must be pools of the same size");
    check_state_pool_layout(initial_state, V_val, K_val);
    TORCH_CHECK(initial_state.stride(0) >= HV * V_val * K_val,
                "initial_state slots must not overlap");
    TORCH_CHECK(initial_state.scalar_type() == at::kFloat ||
                    initial_state.scalar_type() == at::kBFloat16,
                "initial_state must be float32 or bfloat16");
    CHECK_SHAPE(a, B_val, 1, HV);
    CHECK_SHAPE(b, B_val, 1, HV);
    TORCH_CHECK(a.scalar_type() == x.scalar_type() && b.scalar_type() == x.scalar_type(),
                "a and b must have x's dtype");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "a and b must be contiguous");
    TORCH_CHECK(A_log.dim() == 1 && A_log.size(0) == HV && A_log.is_contiguous() &&
                    dt_bias.dim() == 1 && dt_bias.size(0) == HV && dt_bias.is_contiguous(),
                "A_log and dt_bias must be contiguous [HV=", HV, "]");
    const auto gate_param_dtype = [](const at::Tensor &t) {
        return t.scalar_type() == at::kFloat || t.scalar_type() == at::kHalf ||
            t.scalar_type() == at::kBFloat16;
    };
    TORCH_CHECK(gate_param_dtype(A_log) && gate_param_dtype(dt_bias),
                "A_log and dt_bias must be float32, float16 or bfloat16");
    std::optional<at::Tensor> indices = cache_indices;
    auto qkv = causal_conv1d_update(
        x_2d, conv_state, weight, bias, activation, indices, std::nullopt,
        std::nullopt, /*apply_qkv_split=*/true, H, H, HV, K_val, K_val, V_val,
        /*apply_l2norm=*/false, 1e-6, weight_tap_major);
    if (B_val == 0) return {output};  // the decode rejects B = 0
    std::optional<at::Tensor> no_state, A_log_o = A_log, dt_bias_o = dt_bias;
    std::optional<at::Tensor> out_o = output, pool = initial_state, none;
    gated_delta_rule_decode(
        qkv[0], qkv[1], qkv[2], no_state, A_log_o, a, dt_bias_o, b, out_o, pool,
        indices, none, _scale, /*use_qk_l2norm=*/true,
        /*use_fused_gated_rmsnorm=*/false, none, none, 1e-5, "silu");
    return {output};
}


// ============================================================================
// MTP Decode: gated_delta_rule_mtp
// ============================================================================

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
    std::optional<at::Tensor> &cu_seqlens,                    // [B+1] varlen (packed [1, total, ...] tensors)
    float scale,
    bool use_qk_l2norm,
    bool disable_state_update,
    bool use_fused_gated_rmsnorm,                           // fuse gated RMSNorm output stage
    std::optional<at::Tensor> &output_gate,                  // [B, T, HV, V] varlen [1, total, HV, V] (fused norm)
    std::optional<at::Tensor> &norm_weight,                  // [V] (fused norm)
    double norm_eps,
    const std::string &norm_activation
) {
    TORCH_CHECK(q.is_xpu() && is_xe3p_arch(q.device().index()),
                "gated_delta_rule_mtp: requires an Xe3P (CRI) device");
    check_same_device("gated_delta_rule_mtp", q,
                      {&k, &v, &initial_state, &initial_state_indices, &a, &b},
                      {&A_log, &dt_bias, &out_, &intermediate_states_buffer,
                       &ssm_state_indices, &output_state_indices, &cu_seqlens,
                       &output_gate, &norm_weight});
    TORCH_CHECK(q.dim() == 4 && v.dim() == 4 && initial_state.dim() == 4,
                "gated_delta_rule_mtp: q, v and initial_state must be 4D");
    const bool is_varlen = cu_seqlens.has_value();

    // Trailing dims are identical for rectangular [B, T, H, K] and packed
    // varlen [1, total, H, K] layouts, so derive heads/dims from size(-2/-1).
    int H = gdn_dim_i32(q.size(-2), "H");
    int K_val = gdn_dim_i32(q.size(-1), "K_val");
    int HV = gdn_dim_i32(v.size(-2), "HV");
    int V_val = gdn_dim_i32(v.size(-1), "V_val");
    int pool_size = gdn_dim_i32(initial_state.size(0), "pool_size");

    int B_val = 0;     // number of sequences (kernel grid dim 0)
    int T_val = 0;     // packed token count (varlen) or per-seq T (rectangular)
    int T_stride = 0;  // ssm_state_indices row stride == kernel num_spec_tokens

    const int* cu_seqlens_ptr = nullptr;
    at::Tensor cu_seqlens_i32;

    if (is_varlen) {
        // Varlen: token tensors are packed with a leading batch of 1,
        //   q/k: [1, total, H, K]   v: [1, total, HV, V]   a/b: [1, total, HV]
        // and cu_seqlens[b]..cu_seqlens[b+1] delimits sequence b's tokens.
        auto& cs = cu_seqlens.value();
        CHECK_DEVICE(cs);
        TORCH_CHECK(cs.dim() == 1 && cs.size(0) >= 2,
                    "cu_seqlens must be 1D [num_seqs + 1]");
        TORCH_CHECK(cs.scalar_type() == at::kInt || cs.scalar_type() == at::kLong,
                    "cu_seqlens must be int32 or int64");
        B_val = gdn_dim_i32(cs.size(0) - 1, "B_val");
        TORCH_CHECK(q.dim() == 4 && q.size(0) == 1,
                    "varlen q must be packed [1, total, H, K]");
        T_val = gdn_dim_i32(q.size(1), "T_val");
        TORCH_CHECK(!intermediate_states_buffer.has_value(),
                    "intermediate_states_buffer is not supported in varlen mode; "
                    "use ssm_state_indices for per-token state caching");
        // Validate the packed token tensors as a single [1, total, ...] block.
        validate_decode_inputs(q, k, v, A_log, a, dt_bias, b,
                               1, T_val, H, HV, K_val, V_val);
        cu_seqlens_i32 = cs.to(torch::kInt32).contiguous();
        cu_seqlens_ptr = reinterpret_cast<const int*>(cu_seqlens_i32.data_ptr());
    } else {
        B_val = gdn_dim_i32(q.size(0), "B_val");
        T_val = gdn_dim_i32(q.size(1), "T_val");
        validate_decode_inputs(q, k, v, A_log, a, dt_bias, b,
                               B_val, T_val, H, HV, K_val, V_val);
    }
    // ssm row stride defaults to T (rectangular); overridden by the checkpoint
    // table width in varlen mode below.
    T_stride = T_val;
    const c10::DeviceGuard device_guard(q.device());

    // Validate initial_state (K-last layout: [pool_size, HV, V, K])
    CHECK_DEVICE(initial_state);
    TORCH_CHECK(initial_state.dim() == 4, "initial_state must be 4D [pool_size, HV, V, K]");
    CHECK_SHAPE(initial_state, pool_size, HV, V_val, K_val);
    check_state_pool_layout(initial_state, V_val, K_val);
    TORCH_CHECK(initial_state.scalar_type() == at::kFloat ||
                    initial_state.scalar_type() == at::kBFloat16,
                "initial_state must be float32 or bfloat16");

    // Validate initial_state_indices
    CHECK_DEVICE(initial_state_indices);
    TORCH_CHECK(initial_state_indices.dim() == 1 && initial_state_indices.size(0) == B_val,
                "initial_state_indices must be 1D [B=", B_val, "]");
    TORCH_CHECK(initial_state_indices.scalar_type() == at::kInt ||
                    initial_state_indices.scalar_type() == at::kLong,
                "initial_state_indices must be int32 or int64");

    TORCH_CHECK(!(intermediate_states_buffer.has_value() &&
                    ssm_state_indices.has_value()),
                "intermediate_states_buffer and ssm_state_indices are mutually exclusive");

    // Validate intermediate_states_buffer
    if (intermediate_states_buffer.has_value()) {
        auto& isb = intermediate_states_buffer.value();
        CHECK_DEVICE(isb);
        TORCH_CHECK(isb.dim() == 5, "intermediate_states_buffer must be 5D [pool_size, T, HV, V, K]");
        int buffer_size = gdn_dim_i32(isb.size(0), "buffer_size");
        int cache_steps = gdn_dim_i32(isb.size(1), "cache_steps");
        TORCH_CHECK(cache_steps >= T_val,
                     "intermediate_states_buffer T dimension (", cache_steps,
                     ") must be >= T=", T_val);
        CHECK_SHAPE(isb, buffer_size, cache_steps, HV, V_val, K_val);
        TORCH_CHECK(buffer_size == B_val || buffer_size == pool_size,
                    "intermediate_states_buffer first dimension must equal B or pool_size");
        TORCH_CHECK(isb.scalar_type() == initial_state.scalar_type(),
                    "intermediate_states_buffer must have same dtype as initial_state");
        TORCH_CHECK(isb.is_contiguous(),
                    "intermediate_states_buffer must be contiguous");
    }

    if (ssm_state_indices.has_value()) {
        auto& indices = ssm_state_indices.value();
        CHECK_DEVICE(indices);
        CHECK_CONTIGUOUS(indices);
        TORCH_CHECK(indices.dim() == 2,
                    "ssm_state_indices must be 2D [B, T]");
        TORCH_CHECK(indices.size(0) == B_val,
                    "ssm_state_indices first dim must equal B=", B_val);
        if (is_varlen) {
            // Row stride is the checkpoint-table width (>= each seq_len); the
            // kernel visits only the first seq_len columns of each row.
            T_stride = gdn_dim_i32(indices.size(1), "T_stride");
        } else {
            CHECK_SHAPE(indices, B_val, T_val);
        }
        TORCH_CHECK(indices.scalar_type() == at::kInt ||
                        indices.scalar_type() == at::kLong,
                    "ssm_state_indices must be int32 or int64");
    }

    if (output_state_indices.has_value()) {
        auto& indices = output_state_indices.value();
        CHECK_DEVICE(indices);
        CHECK_CONTIGUOUS(indices);
        TORCH_CHECK(indices.dim() == 1,
                    "output_state_indices must be 1D [B]");
        CHECK_SHAPE(indices, B_val);
        TORCH_CHECK(indices.scalar_type() == at::kInt ||
                        indices.scalar_type() == at::kLong,
                    "output_state_indices must be int32 or int64");
    }

    // Allocate output. Varlen output is packed [1, total, HV, V]; rectangular
    // output is [B, T, HV, V].
    auto opts = q.options();
    const int out_B = is_varlen ? 1 : B_val;

    at::Tensor output;
    if (out_.has_value()) {
        output = out_.value();
        CHECK_DEVICE(output);
        CHECK_SHAPE(output, out_B, T_val, HV, V_val);
        TORCH_CHECK(output.scalar_type() == q.scalar_type(),
                    "output must have same dtype as q");
        TORCH_CHECK(output.is_contiguous(), "output must be contiguous");
    } else {
        output = torch::empty({out_B, T_val, HV, V_val}, opts);
    }

    // Fused gated RMSNorm output stage: the API is wired through but the
    // in-kernel fusion is not implemented yet. Reject the enabled path here;
    // argument validation lives at the Python boundary.
    TORCH_CHECK(!use_fused_gated_rmsnorm,
                "gated_delta_rule_mtp: fused gated RMSNorm is not yet "
                "implemented in the XPU kernel; call with "
                "use_fused_gated_rmsnorm=false and apply RMSNormGated "
                "externally.");
    (void)output_gate;
    (void)norm_weight;
    (void)norm_eps;
    (void)norm_activation;

    // Scale
    float _scale = (scale != 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(K_val)));

    // Ensure a contiguous token stream for the fused kernel. It addresses
    // token = batch_id * num_spec_tokens + t in rectangular mode, or
    // token = cu_seqlens[batch_id] + t in packed varlen mode.
    auto q_c = q.contiguous();
    auto k_c = k.contiguous();
    auto v_c = v.contiguous();
    auto a_c = a.contiguous();
    auto b_c = b.contiguous();

    // Index tensors must be int32 for the kernel.
    auto read_indices = initial_state_indices.to(torch::kInt32).contiguous();

    const int* ssm_indices_ptr = nullptr;
    at::Tensor ssm_indices_i32;
    if (ssm_state_indices.has_value()) {
        ssm_indices_i32 =
            ssm_state_indices.value().to(torch::kInt32).contiguous();
        ssm_indices_ptr =
            reinterpret_cast<const int*>(ssm_indices_i32.data_ptr());
    }

    const int* out_indices_ptr = nullptr;
    at::Tensor out_indices_i32;
    if (output_state_indices.has_value()) {
        out_indices_i32 =
            output_state_indices.value().to(torch::kInt32).contiguous();
        out_indices_ptr =
            reinterpret_cast<const int*>(out_indices_i32.data_ptr());
    }

    void* intermediate_ptr = nullptr;
    int64_t intermediate_stride_0 = 0;
    bool intermediate_by_pool = false;
    if (intermediate_states_buffer.has_value()) {
        auto& isb = intermediate_states_buffer.value();
        intermediate_ptr = isb.data_ptr();
        intermediate_stride_0 = isb.stride(0);
        // Match the loop version: index by batch when the buffer's first
        // dimension is B (preferred even if B == pool_size), else by pool slot.
        intermediate_by_pool = (isb.size(0) != B_val);
    }

    auto& queue = at::xpu::getCurrentXPUStream().queue();
    // A_log / dt_bias are read as float* by the kernels; upcast the tiny
    // per-head vectors to float32 when needed (no-op when already float32).
    // Precomputed gates carry neither: the tensors stay undefined.
    const auto to_f32 = [](const std::optional<at::Tensor> &t) {
        return !t.has_value() ? at::Tensor()
            : t->scalar_type() == at::kFloat ? *t : t->to(at::kFloat);
    };
    const auto A_log_f = to_f32(A_log);
    const auto dt_bias_f = to_f32(dt_bias);
    // As in decode: a shape the Xe3p kernel does not cover is an error,
    // raised before any state is written.
    TORCH_CHECK(
        gdn_xe3::can_run_gated_delta_rule_mtp(q_c, initial_state, T_stride),
        "gated_delta_rule_mtp on Xe3p supports bf16 q with head_k_dim 32, "
        "64 or 128 and 1 to 64 tokens per sequence; got ", q.scalar_type(),
        " q with head_k_dim ", K_val, " and ", T_stride, " tokens");
    gdn_xe3::gated_delta_rule_mtp(
        queue, output, q_c, k_c, v_c, b_c, a_c, A_log_f, dt_bias_f,
        initial_state, read_indices, ssm_indices_ptr, intermediate_ptr,
        intermediate_stride_0, intermediate_by_pool, out_indices_ptr,
        disable_state_update, B_val, T_stride, cu_seqlens_ptr,
        _scale, use_qk_l2norm);

    return {output, initial_state};
}

} // namespace FLASH_NAMESPACE
