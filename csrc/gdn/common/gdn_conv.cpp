/******************************************************************************
 * Copyright (c) 2026 Intel Corporation. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Fused causal convolution, activation, QKV split, and Q/K L2 normalization.
 ******************************************************************************/

#include <algorithm>
#include <cmath>
#include <limits>

#include <ATen/xpu/XPUContext.h>
#include <torch/types.h>

#include "gdn_host_checks.h"
#include "gdn_interface.h"
#include "../../flash_common_xpu.hpp"
#include "../../namespace_config.h"
#include "../../sycl_launch.h"
#include "../../utils.h"
#include "../xe_3/gdn_conv_xe3.h"
#include "../xe_3/gdn_prefill_xe3.h"
#include "gdn_seq_offsets.h"

namespace FLASH_NAMESPACE {
namespace {

constexpr int kConvLocalSize = 256;

template <typename scalar_t, bool IsSpec>
class CausalConvUpdateKernel;

struct ConvShape {
    int num_q_heads;
    int num_k_heads;
    int num_v_heads;
    int head_q_dim;
    int head_k_dim;
    int head_v_dim;
    int q_size;
    int k_size;
    int v_size;
    int dim;
    int tail_groups;
    int groups_per_token;
};

ConvShape make_shape(
    int64_t num_q_heads,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_q_dim,
    int64_t head_k_dim,
    int64_t head_v_dim) {
    TORCH_CHECK(num_q_heads > 0 && num_k_heads > 0 && num_v_heads > 0,
                "head counts must be positive");
    TORCH_CHECK(head_q_dim > 0 && head_q_dim <= kConvLocalSize,
                "head_q_dim must be in [1, 256]");
    TORCH_CHECK(head_k_dim > 0 && head_k_dim <= kConvLocalSize,
                "head_k_dim must be in [1, 256]");
    TORCH_CHECK(head_v_dim > 0, "head_v_dim must be positive");

    ConvShape shape;
    shape.num_q_heads = gdn_dim_i32(num_q_heads, "num_q_heads");
    shape.num_k_heads = gdn_dim_i32(num_k_heads, "num_k_heads");
    shape.num_v_heads = gdn_dim_i32(num_v_heads, "num_v_heads");
    shape.head_q_dim = gdn_dim_i32(head_q_dim, "head_q_dim");
    shape.head_k_dim = gdn_dim_i32(head_k_dim, "head_k_dim");
    shape.head_v_dim = gdn_dim_i32(head_v_dim, "head_v_dim");
    shape.q_size = gdn_dim_i32_product(num_q_heads, head_q_dim, "q_size");
    shape.k_size = gdn_dim_i32_product(num_k_heads, head_k_dim, "k_size");
    shape.v_size = gdn_dim_i32_product(num_v_heads, head_v_dim, "v_size");
    // The convolution only covers q/k/v; the a/b gates come from a separate
    // projection (in_proj_ba) and are fed raw to fused_gdn_gating, so they are
    // intentionally excluded from the conv channels here.
    shape.dim = gdn_dim_i32(
        static_cast<int64_t>(shape.q_size) + shape.k_size + shape.v_size, "dim");
    const int64_t tail_size = shape.v_size;
    shape.tail_groups =
        static_cast<int>((tail_size + kConvLocalSize - 1) / kConvLocalSize);
    shape.groups_per_token = gdn_dim_i32(
        static_cast<int64_t>(shape.num_q_heads) + shape.num_k_heads +
            shape.tail_groups,
        "groups_per_token");
    return shape;
}

void validate_common(
    const at::Tensor &x,
    const at::Tensor &weight,
    const std::optional<at::Tensor> &bias,
    const ConvShape &shape) {
    CHECK_DEVICE(x);
    CHECK_DEVICE(weight);
    TORCH_CHECK(is_xe3p_arch(x.device().index()),
                "causal_conv1d: requires an Xe3P (CRI) device");
    TORCH_CHECK(weight.device() == x.device() &&
                    (!bias.has_value() || bias->device() == x.device()),
                "causal_conv1d: x, weight and bias must be on the same device");
    // x is intentionally not required to be contiguous: the prefill kernel
    // reads x through its real strides so it can accept a transposed,
    // feature-contiguous [dim, tokens] view directly (avoiding a host-side
    // .contiguous() copy). Entry points whose kernels assume a contiguous
    // layout re-assert CHECK_CONTIGUOUS(x) themselves.
    CHECK_CONTIGUOUS(weight);
    TORCH_CHECK(x.scalar_type() == at::kFloat ||
                    x.scalar_type() == at::kHalf ||
                    x.scalar_type() == at::kBFloat16,
                "x must be float32, float16, or bfloat16");
    TORCH_CHECK(weight.scalar_type() == x.scalar_type(),
                "weight must have the same dtype as x");
    TORCH_CHECK(weight.dim() == 2 && weight.size(0) == shape.dim,
                "weight must have shape [dim, conv_width]");
    TORCH_CHECK(weight.size(1) >= 2,
                "conv_width must be at least 2");
    TORCH_CHECK(weight.size(1) <= 16,
                "conv_width must not exceed 16");
    if (bias.has_value()) {
        CHECK_DEVICE(bias.value());
        CHECK_CONTIGUOUS(bias.value());
        TORCH_CHECK(bias.value().scalar_type() == x.scalar_type(),
                    "bias must have the same dtype as x");
        TORCH_CHECK(bias.value().dim() == 1 &&
                        bias.value().size(0) == shape.dim,
                    "bias must have shape [dim]");
    }
}

/* The caller's prepacked weight: the [conv_width, dim] transpose of `weight`,
 * which the Xe3p kernels read in place of transposing per call. */
void validate_weight_tap_major(
    const std::optional<at::Tensor> &weight_tap_major,
    const at::Tensor &weight) {
    if (!weight_tap_major.has_value()) {
        return;
    }
    const auto &w = weight_tap_major.value();
    TORCH_CHECK(w.is_xpu(), "weight_tap_major must be on XPU");
    TORCH_CHECK(w.is_contiguous(), "weight_tap_major must be contiguous");
    TORCH_CHECK(w.scalar_type() == weight.scalar_type(),
                "weight_tap_major must have the same dtype as weight");
    TORCH_CHECK(w.dim() == 2 && w.size(0) == weight.size(1) &&
                    w.size(1) == weight.size(0),
                "weight_tap_major must have shape [conv_width, dim], "
                "weight.t().contiguous()");
}

// Fused causal conv1d decode/MTP update.
//   IsSpec == false : plain decode / fixed multi-token update. The conv state
//       is a rolling window of `width - 1` inputs and is shifted left by one
//       for every processed token.
//   IsSpec == true  : speculative-decode update with rollback. The conv state
//       holds `(width - 1) + (num_tokens - 1)` rows so it can back off to the
//       last accepted position. Reads start at `num_accepted_tokens - 1` and,
//       after processing the drafts, the line is rolled back to column 0
//       (kept history + the freshly processed draft inputs). The spec/non-spec
//       split is a compile-time template parameter, so no dynamic dispatch
//       happens on the device.
//
// Token layout. When `query_start_loc == nullptr` the input is rectangular
// `[batch, num_tokens, dim]`: sequence `b` owns tokens `[b*num_tokens,
// (b+1)*num_tokens)` and every sequence has exactly `num_tokens` tokens. When
// `query_start_loc != nullptr` the input is packed variable-length
// `[total_tokens, dim]`: sequence `b` owns tokens `[query_start_loc[b],
// query_start_loc[b+1])`, so per-sequence lengths may differ. The flat token
// index `seq_bos + token` is identical to `batch*num_tokens + token` in the
// rectangular case, so a single addressing path serves both modes.
template <typename scalar_t, bool IsSpec>
void launch_update(
    sycl::queue &queue,
    const at::Tensor &x,
    at::Tensor &conv_state,
    const at::Tensor &weight,
    const std::optional<at::Tensor> &bias,
    const std::optional<at::Tensor> &conv_state_indices,
    const std::optional<at::Tensor> &num_accepted_tokens,
    const std::optional<at::Tensor> &query_start_loc,
    at::Tensor &q,
    at::Tensor &k,
    at::Tensor &v,
    const ConvShape shape,
    int batch_size,
    int num_tokens,
    bool use_silu,
    bool apply_qkv_split,
    bool apply_l2norm,
    float l2norm_eps) {
    const int width = gdn_dim_i32(weight.size(1), "width");
    // Number of history taps consumed by the convolution.
    const int taps = width - 1;
    // Physical per-channel row stride of the conv-state cache line.
    const int conv_state_len = gdn_dim_i32(conv_state.size(2), "conv_state_len");
    const auto *x_ptr = reinterpret_cast<const scalar_t *>(x.data_ptr());
    auto *state_ptr = reinterpret_cast<scalar_t *>(conv_state.data_ptr());
    // Real element strides of the conv-state cache line. The paged cache is an
    // as_strided view, so honor its physical strides rather than assuming a
    // contiguous [pool, dim, conv_state_len] layout. A contiguous cache gives
    // s0 = dim*conv_state_len, s1 = conv_state_len, s2 = 1.
    const int64_t s0 = conv_state.stride(0);
    const int64_t s1 = conv_state.stride(1);
    const int64_t s2 = conv_state.stride(2);
    const auto *weight_ptr =
        reinterpret_cast<const scalar_t *>(weight.data_ptr());
    const auto *bias_ptr = bias.has_value()
        ? reinterpret_cast<const scalar_t *>(bias.value().data_ptr()) : nullptr;
    const auto *indices_ptr = conv_state_indices.has_value()
        ? conv_state_indices.value().data_ptr<int>() : nullptr;
    const auto *accepted_ptr = num_accepted_tokens.has_value()
        ? num_accepted_tokens.value().data_ptr<int>() : nullptr;
    // Packed variable-length delimiter (nullptr => rectangular layout).
    const int *qsl_ptr = query_start_loc.has_value()
        ? query_start_loc.value().data_ptr<int>() : nullptr;
    auto *q_ptr = reinterpret_cast<scalar_t *>(q.data_ptr());
    auto *k_ptr = reinterpret_cast<scalar_t *>(k.data_ptr());
    auto *v_ptr = reinterpret_cast<scalar_t *>(v.data_ptr());

    const int total_groups = gdn_dim_i32(
        static_cast<int64_t>(batch_size) * shape.groups_per_token,
        "total_groups");
        struct Kernel {
            const scalar_t *x_ptr;
            scalar_t *state_ptr;
            const scalar_t *weight_ptr;
            const scalar_t *bias_ptr;
            const int *indices_ptr;
            const int *accepted_ptr;
            const int *qsl_ptr;
            scalar_t *q_ptr;
            scalar_t *k_ptr;
            scalar_t *v_ptr;
            ConvShape shape;
            int num_tokens;
            int width;
            int taps;
            int conv_state_len;
            int64_t s0, s1, s2;
            bool use_silu;
            bool apply_qkv_split;
            bool apply_l2norm;
            float l2norm_eps;

            void operator()(sycl::nd_item<1> item) const {
                const int flat_group = static_cast<int>(item.get_group_linear_id());
                const int batch = flat_group / shape.groups_per_token;
                const int output_group = flat_group % shape.groups_per_token;
                const int lane = static_cast<int>(item.get_local_linear_id());
                const int state_slot = indices_ptr ? indices_ptr[batch] : batch;

                // Token window for this sequence: packed varlen reads its
                // bounds from query_start_loc; rectangular derives them from
                // the fixed num_tokens. `seq_bos + token` addresses x/q/k/v
                // identically in both modes.
                int seq_bos = 0;
                int seq_len = 0;
                if (qsl_ptr != nullptr) {
                    seq_bos = qsl_ptr[batch];
                    seq_len = qsl_ptr[batch + 1] - seq_bos;
                } else {
                    seq_bos = batch * num_tokens;
                    seq_len = num_tokens;
                }

                // Rollback read offset (spec only): start at the last accepted
                // token, so that rejected drafts from the previous step are
                // discarded.
                int init_row = 0;
                if constexpr (IsSpec) {
                    const int accepted = accepted_ptr ? accepted_ptr[batch] : 1;
                    init_row = accepted > 1 ? accepted - 1 : 0;
                }

                bool is_q = output_group < shape.num_q_heads;
                bool is_k = output_group >= shape.num_q_heads &&
                    output_group < shape.num_q_heads + shape.num_k_heads;
                int channel = -1;
                int head_dim = 0;
                int head_offset = 0;
                if (is_q) {
                    const int head = output_group;
                    head_dim = shape.head_q_dim;
                    head_offset = head * head_dim;
                    if (lane < head_dim) {
                        channel = head_offset + lane;
                    }
                } else if (is_k) {
                    const int head = output_group - shape.num_q_heads;
                    head_dim = shape.head_k_dim;
                    head_offset = head * head_dim;
                    if (lane < head_dim) {
                        channel = shape.q_size + head_offset + lane;
                    }
                } else {
                    const int tail_group = output_group - shape.num_q_heads -
                        shape.num_k_heads;
                    const int tail_index = tail_group * kConvLocalSize + lane;
                    const int tail_size = shape.v_size;
                    if (tail_index < tail_size) {
                        channel = shape.q_size + shape.k_size + tail_index;
                    }
                }

                const int64_t state_base = channel >= 0
                    ? static_cast<int64_t>(state_slot) * s0 +
                          static_cast<int64_t>(channel) * s1
                    : 0;

                // Register-resident sliding window for the spec kernel. Holds
                // `taps` history taps in [0, taps) plus the current input in the
                // trailing slot [taps].
                float win[16];
                if constexpr (IsSpec) {
                    if (channel >= 0) {
                        for (int i = 0; i < taps; ++i) {
                            win[i] = static_cast<float>(
                                state_ptr[state_base +
                                    static_cast<int64_t>(init_row + i) * s2]);
                        }
                    }
                }

                for (int token = 0; token < seq_len; ++token) {
                    float result = 0.0f;
                    if (channel >= 0) {
                        const float current = static_cast<float>(x_ptr[
                            (seq_bos + token) * shape.dim + channel]);
                        if constexpr (IsSpec) {
                            if (token > 0) {
                                for (int i = 0; i < taps; ++i) {
                                    win[i] = win[i + 1];
                                }
                            }
                            win[taps] = current;
                            for (int i = 0; i < width; ++i) {
                                result += win[i] * static_cast<float>(
                                    weight_ptr[channel * width + i]);
                            }
                        } else {
                            for (int w = 0; w < taps; ++w) {
                                result +=
                                    static_cast<float>(state_ptr[state_base +
                                        static_cast<int64_t>(w) * s2]) *
                                    static_cast<float>(
                                        weight_ptr[channel * width + w]);
                            }
                            result += current * static_cast<float>(
                                weight_ptr[channel * width + taps]);
                            for (int w = 0; w < taps - 1; ++w) {
                                state_ptr[state_base +
                                    static_cast<int64_t>(w) * s2] =
                                        state_ptr[state_base +
                                            static_cast<int64_t>(w + 1) * s2];
                            }
                            state_ptr[state_base +
                                static_cast<int64_t>(taps - 1) * s2] =
                                    static_cast<scalar_t>(current);
                        }
                        if (bias_ptr) {
                            result += static_cast<float>(bias_ptr[channel]);
                        }
                        if (use_silu) {
                            result /= 1.0f + sycl::exp(-result);
                        }
                    }

                    if (is_q || is_k) {
                        if (apply_l2norm) {
                            const float square =
                                lane < head_dim ? result * result : 0.0f;
                            const float sum = sycl::reduce_over_group(
                                item.get_group(), square, sycl::plus<float>());
                            if (channel >= 0) {
                                result *= sycl::rsqrt(sum + l2norm_eps);
                            }
                        }
                        // `apply_l2norm` and `apply_qkv_split` are independent:
                        // the L2 norm above runs whenever requested; the split
                        // flag only chooses the write target.
                        if (channel >= 0) {
                            if (!apply_qkv_split) {
                                // Single token-major [total_tokens, dim] buffer
                                // (same layout as x).
                                q_ptr[static_cast<int64_t>(seq_bos + token) *
                                          shape.dim + channel] =
                                    static_cast<scalar_t>(result);
                            } else {
                                const int output_index =
                                    (seq_bos + token) *
                                        (is_q ? shape.q_size : shape.k_size) +
                                    head_offset + lane;
                                if (is_q) {
                                    q_ptr[output_index] = static_cast<scalar_t>(result);
                                } else {
                                    k_ptr[output_index] = static_cast<scalar_t>(result);
                                }
                            }
                        }
                    } else if (channel >= 0) {
                        if (!apply_qkv_split) {
                            q_ptr[static_cast<int64_t>(seq_bos + token) *
                                      shape.dim + channel] =
                                static_cast<scalar_t>(result);
                        } else {
                            const int tail_index =
                                channel - shape.q_size - shape.k_size;
                            const int token_base = seq_bos + token;
                            v_ptr[token_base * shape.v_size + tail_index] =
                                static_cast<scalar_t>(result);
                        }
                    }
                }

                // Spec rollback: roll the cache line back to column 0. The first
                // `hist_rows` entries keep the shifted history starting one row
                // past `init_row`; the remaining `num_tokens` entries store the
                // freshly processed draft inputs. Because every source row is at
                // or ahead of its destination, the in-place shift is safe.
                if constexpr (IsSpec) {
                    if (channel >= 0) {
                        const int eff_state_len = taps + seq_len - 1;
                        const int hist_rows = eff_state_len - seq_len;
                        for (int j = 0; j < eff_state_len; ++j) {
                            if (j < hist_rows) {
                                state_ptr[state_base +
                                    static_cast<int64_t>(j) * s2] =
                                        state_ptr[state_base +
                                            static_cast<int64_t>(
                                                init_row + 1 + j) * s2];
                            } else {
                                const int draft_t = j - hist_rows;
                                state_ptr[state_base +
                                    static_cast<int64_t>(j) * s2] =
                                        static_cast<scalar_t>(
                                    x_ptr[(seq_bos + draft_t) *
                                              shape.dim +
                                          channel]);
                            }
                        }
                    }
                }
            }
        };
        deepklox::nd_launch<CausalConvUpdateKernel<scalar_t, IsSpec>>(
            queue,
            sycl::nd_range<1>(
                sycl::range<1>(static_cast<size_t>(total_groups) * kConvLocalSize),
                sycl::range<1>(kConvLocalSize)),
            Kernel{x_ptr, state_ptr, weight_ptr, bias_ptr, indices_ptr,
                   accepted_ptr, qsl_ptr, q_ptr, k_ptr, v_ptr, shape,
                   num_tokens, width, taps, conv_state_len, s0, s1, s2,
                   use_silu, apply_qkv_split, apply_l2norm, l2norm_eps});
}

// Xe3p serves a float32 conv-state pool next to bf16 activations, in the
// prefill as in the update: the history is read rounded to bf16 as it enters
// the conv window and the inputs are written back exactly. Every other
// backend needs the pool in x's dtype.
bool mixed_conv_state_supported(const at::Tensor &x, const at::Tensor &conv_state) {
    return x.scalar_type() == at::kBFloat16 &&
           conv_state.scalar_type() == at::kFloat;
}

} // namespace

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
    const std::optional<at::Tensor> &query_start_loc_cpu,
    const std::optional<at::Tensor> &weight_tap_major) {
    TORCH_CHECK(x.is_xpu() && is_xe3p_arch(x.device().index()),
                "causal_conv1d_fn: requires an Xe3P (CRI) device");
    const auto shape = make_shape(num_q_heads, num_k_heads, num_v_heads,
                                  head_q_dim, head_k_dim, head_v_dim);
    validate_common(x, weight, bias, shape);
    validate_weight_tap_major(weight_tap_major, weight);
    check_same_device("causal_conv1d_fn", x, {&weight, &query_start_loc},
                      {&bias, &conv_states, &cache_indices,
                       &has_initial_state, &weight_tap_major});
    TORCH_CHECK(x.dim() == 2 && x.size(0) == shape.dim,
                "x must have shape [dim, total_seq_len]");
    TORCH_CHECK(query_start_loc.dim() == 1 && query_start_loc.size(0) >= 2,
                "query_start_loc must have shape [num_seqs + 1]");
    CHECK_DEVICE(query_start_loc);
    CHECK_CONTIGUOUS(query_start_loc);
    CHECK_DTYPE(query_start_loc, torch::kInt32);
    TORCH_CHECK(activation.empty() || activation == "silu" ||
                    activation == "swish",
                "activation must be 'silu', 'swish', or None");
    const int num_seqs = gdn_dim_i32(query_start_loc.size(0) - 1, "num_seqs");
    const int state_len = gdn_dim_i32(weight.size(1) - 1, "state_len");
    if (conv_states.has_value()) {
        CHECK_DEVICE(conv_states.value());
        // The paged conv-state cache is an as_strided view over a shared KV
        // buffer, so it is intentionally non-contiguous. The kernel indexes it
        // through conv_states.stride(0/1/2), so no contiguity check here.
        TORCH_CHECK(conv_states.value().scalar_type() == x.scalar_type() ||
                        mixed_conv_state_supported(x, conv_states.value()),
                    "conv_states must have the same dtype as x (Xe3p bf16 "
                    "prefill also accepts a float32 pool)");
        TORCH_CHECK(conv_states.value().dim() == 3 &&
                        conv_states.value().size(1) == shape.dim &&
                        conv_states.value().size(2) == state_len,
                    "conv_states must have shape [pool_size, dim, conv_width - 1]");
    }
    if (cache_indices.has_value()) {
        TORCH_CHECK(conv_states.has_value(),
                    "cache_indices requires conv_states");
        CHECK_DEVICE(cache_indices.value());
        CHECK_CONTIGUOUS(cache_indices.value());
        CHECK_DTYPE(cache_indices.value(), torch::kInt32);
        CHECK_SHAPE(cache_indices.value(), num_seqs);
    } else if (conv_states.has_value()) {
        TORCH_CHECK(conv_states.value().size(0) >= num_seqs,
                    "conv_states must contain at least num_seqs entries");
    }
    if (has_initial_state.has_value()) {
        TORCH_CHECK(conv_states.has_value(),
                    "has_initial_state requires conv_states");
        CHECK_DEVICE(has_initial_state.value());
        CHECK_CONTIGUOUS(has_initial_state.value());
        CHECK_DTYPE(has_initial_state.value(), torch::kBool);
        CHECK_SHAPE(has_initial_state.value(), num_seqs);
    }

    const c10::DeviceGuard device_guard(x.device());
    // Only the Xe3p kernel exists; it raises for anything it declines (see
    // gdn_conv_xe3.h). Checked before any allocation.
    TORCH_CHECK(
        gdn_xe3::can_run_causal_conv1d_fn(
            x, weight, bias, conv_states, query_start_loc,
            read_host_seq_offsets(query_start_loc_cpu, num_seqs, x.size(1),
                                  /*chunk_size=*/1),
            num_q_heads, num_k_heads, num_v_heads,
            head_q_dim, head_k_dim, head_v_dim, apply_qkv_split,
            apply_l2norm, l2norm_eps),
        "causal_conv1d_fn on Xe3p supports bf16 x, apply_qkv_split=true, "
        "bf16 or float32 conv_states with channel stride 1, 16-byte tap "
        "stride and 64-byte slot stride alignment and a 64-byte-aligned "
        "base, width 2 to 8, Hq=Hk, Dq=Dk, "
        "Hv divisible by Hk, Dk and (Hv/Hk)*Dv divisible by 32, "
        "channel-contiguous x with a 16-byte-aligned row pitch and "
        "64-byte-aligned base, contiguous weight/bias, nonempty input, "
        "query_start_loc from 0 to total_tokens, nondecreasing, and "
        "(floor(total_tokens/tile) + num_seqs) * max(tile, Hk) < 2^31 for "
        "the conv tile (8 tokens, 16 with the L2 norm). Fused L2 norm "
        "requires width != 8, eps=1e-6 and Dk<=256; got ",
        x.scalar_type(), " x with shape ", x.sizes(), " and strides ",
        x.strides(), ", width=", weight.size(1), ", Hq/Hk/Hv=",
        num_q_heads, "/", num_k_heads, "/", num_v_heads, ", Dq/Dk/Dv=",
        head_q_dim, "/", head_k_dim, "/", head_v_dim,
        ", apply_qkv_split=", apply_qkv_split, ", apply_l2norm=",
        apply_l2norm, ", l2norm_eps=", l2norm_eps, ", conv_states=",
        conv_states.has_value(), ", conv_states strides=",
        conv_states.has_value() ? conv_states->strides() : c10::IntArrayRef{});
    // can_run_causal_conv1d_fn requires apply_qkv_split, so q/k/v are separate.
    const int total_tokens = gdn_dim_i32(x.size(1), "total_tokens");
    at::Tensor q = torch::empty(
        {total_tokens, shape.num_q_heads, shape.head_q_dim}, x.options());
    at::Tensor k = torch::empty(
        {total_tokens, shape.num_k_heads, shape.head_k_dim}, x.options());
    at::Tensor v = torch::empty(
        {total_tokens, shape.num_v_heads, shape.head_v_dim}, x.options());
    auto &queue = at::xpu::getCurrentXPUStream().queue();
    at::Tensor states = conv_states.value();
    gdn_xe3::causal_conv1d_fn(
        queue, q, k, v, x, weight, weight_tap_major, bias, states, cache_indices,
        has_initial_state, query_start_loc, num_k_heads, num_v_heads,
        head_k_dim, head_v_dim, !activation.empty(), apply_l2norm);
    return {q, k, v};
}

std::vector<at::Tensor>
chunk_gated_delta_rule_with_conv(
    const at::Tensor &x,
    const at::Tensor &weight,
    const std::optional<at::Tensor> &bias,
    const std::string &activation,
    at::Tensor &conv_states,
    const std::optional<at::Tensor> &cache_indices,
    const std::optional<at::Tensor> &has_initial_state,
    const at::Tensor &query_start_loc,
    const at::Tensor &mixed_ba,
    const at::Tensor &A_log,
    const at::Tensor &dt_bias,
    const std::optional<at::Tensor> &initial_state,
    const std::optional<at::Tensor> &out_,
    const std::optional<at::Tensor> &output_state_,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    double scale,
    double softplus_beta,
    double softplus_threshold,
    bool conv_in_chunk_kernels,
    bool round_v,
    const std::optional<at::Tensor> &query_start_loc_cpu,
    const std::optional<at::Tensor> &weight_tap_major,
    const std::string &launch_mode) {
    TORCH_CHECK(x.is_xpu() && is_xe3p_arch(x.device().index()),
                "chunk_gated_delta_rule_with_conv: requires an Xe3P (CRI) device");
    const auto launches = gdn_xe3::parse_prefill_launches(launch_mode);
    const auto shape = make_shape(num_k_heads, num_k_heads, num_v_heads,
                                  head_k_dim, head_k_dim, head_v_dim);
    validate_common(x, weight, bias, shape);
    validate_weight_tap_major(weight_tap_major, weight);
    check_same_device("chunk_gated_delta_rule_with_conv", x,
                      {&weight, &conv_states, &query_start_loc, &mixed_ba,
                       &A_log, &dt_bias},
                      {&bias, &cache_indices, &has_initial_state,
                       &initial_state, &out_, &output_state_,
                       &weight_tap_major});
    TORCH_CHECK(x.dim() == 2 && x.size(0) == shape.dim,
                "x must have shape [dim, total_seq_len]");
    TORCH_CHECK(query_start_loc.dim() == 1 && query_start_loc.size(0) >= 2,
                "query_start_loc must have shape [num_seqs + 1]");
    CHECK_DEVICE(query_start_loc);
    CHECK_CONTIGUOUS(query_start_loc);
    CHECK_DTYPE(query_start_loc, torch::kInt32);
    TORCH_CHECK(activation.empty() || activation == "silu" ||
                    activation == "swish",
                "activation must be 'silu', 'swish', or None");
    TORCH_CHECK(softplus_beta > 0.0, "softplus_beta must be positive");
    const int num_seqs = gdn_dim_i32(query_start_loc.size(0) - 1, "num_seqs");
    const int64_t total_tokens = x.size(1);
    // The one host read of the offsets: bounds, longest and padded total.
    const HostSeqOffsets host_offsets = read_host_seq_offsets(
        query_start_loc_cpu, num_seqs, total_tokens,
        gdn_xe3::kPrefillCheckpointAlignment);

    CHECK_DEVICE(conv_states);
    TORCH_CHECK(conv_states.scalar_type() == x.scalar_type() ||
                    mixed_conv_state_supported(x, conv_states),
                "conv_states must have the same dtype as x (Xe3p bf16 prefill "
                "also accepts a float32 pool)");
    TORCH_CHECK(conv_states.dim() == 3 && conv_states.size(1) == shape.dim &&
                    conv_states.size(2) == weight.size(1) - 1,
                "conv_states must have shape [pool_size, dim, conv_width - 1]");
    if (cache_indices.has_value()) {
        CHECK_DEVICE(cache_indices.value());
        CHECK_CONTIGUOUS(cache_indices.value());
        CHECK_DTYPE(cache_indices.value(), torch::kInt32);
        CHECK_SHAPE(cache_indices.value(), num_seqs);
    } else {
        TORCH_CHECK(conv_states.size(0) >= num_seqs,
                    "conv_states must contain at least num_seqs entries");
    }
    if (has_initial_state.has_value()) {
        CHECK_DEVICE(has_initial_state.value());
        CHECK_CONTIGUOUS(has_initial_state.value());
        CHECK_DTYPE(has_initial_state.value(), torch::kBool);
        CHECK_SHAPE(has_initial_state.value(), num_seqs);
    }

    CHECK_DEVICE(mixed_ba);
    CHECK_SHAPE(mixed_ba, total_tokens, 2 * num_v_heads);
    CHECK_DEVICE(A_log);
    CHECK_DEVICE(dt_bias);
    check_gate_param_dtype(A_log, "A_log");
    check_gate_param_dtype(dt_bias, "dt_bias");
    CHECK_SHAPE(A_log, num_v_heads);
    CHECK_SHAPE(dt_bias, num_v_heads);
    // The state dtype is judged once, by the Xe3p predicate below; the initial
    // and final state share it.
    if (initial_state.has_value()) {
        CHECK_DEVICE(initial_state.value());
        CHECK_CONTIGUOUS(initial_state.value());
        CHECK_SHAPE(initial_state.value(), num_seqs, num_v_heads, head_v_dim,
                    head_k_dim);
    }

    const c10::DeviceGuard device_guard(x.device());
    at::Tensor output;
    if (out_.has_value()) {
        output = out_.value();
        CHECK_DEVICE(output);
        CHECK_SHAPE(output, total_tokens, num_v_heads, head_v_dim);
        TORCH_CHECK(output.scalar_type() == x.scalar_type(),
                    "output must have the same dtype as x");
        CHECK_CONTIGUOUS(output);
    } else {
        output = torch::empty({total_tokens, num_v_heads, head_v_dim}, x.options());
    }
    at::Tensor output_state;
    if (output_state_.has_value()) {
        output_state = output_state_.value();
        CHECK_DEVICE(output_state);
        TORCH_CHECK(!initial_state.has_value() ||
                        initial_state->scalar_type() == output_state.scalar_type(),
                    "initial_state and output_state must have the same dtype");
        CHECK_SHAPE(output_state, num_seqs, num_v_heads, head_v_dim, head_k_dim);
        CHECK_CONTIGUOUS(output_state);
    } else {
        output_state = torch::empty(
            {num_seqs, num_v_heads, head_v_dim, head_k_dim},
            x.options().dtype(initial_state.has_value() ? initial_state->scalar_type()
                                                        : at::kFloat));
    }
    const float _scale = scale != 0.0
        ? static_cast<float>(scale)
        : 1.0f / std::sqrt(static_cast<float>(head_k_dim));

    const gdn_xe3::FusedGating gating{
        A_log.to(at::kFloat).contiguous(), dt_bias.to(at::kFloat).contiguous(),
        static_cast<float>(softplus_beta), static_cast<float>(softplus_threshold)};
    // An empty batch skips the conv predicate below (it rejects T = 0), so
    // the state dtype is judged here, for it too.
    TORCH_CHECK(
        gdn_xe3::state_dtype_supported(output_state) &&
            (!initial_state.has_value() ||
             gdn_xe3::state_dtype_supported(initial_state.value())),
        "chunk_gated_delta_rule_with_conv on Xe3p takes a float32 or bf16 "
        "state; got output_state ", output_state.scalar_type(),
        ", initial_state ",
        initial_state.has_value()
            ? c10::toString(initial_state->scalar_type()) : "none");
    // An empty batch launches nothing; the conv predicate rejects T = 0.
    TORCH_CHECK(
        total_tokens == 0 ||
        gdn_xe3::can_run_chunk_gated_delta_rule_with_conv(
            x, weight, bias, mixed_ba, conv_states, query_start_loc,
            host_offsets, output_state, num_k_heads, num_v_heads,
            head_k_dim, head_v_dim, gating),
        "chunk_gated_delta_rule_with_conv on Xe3p supports bf16 x, weight "
        "and bias, bf16 or float32 conv_states, causal_conv1d_fn's x and "
        "conv_states layouts (a 64-byte-aligned conv_states base), "
        "width 2 to 8, Dk and Dv multiples of 64 with Dk <= 192, Hv "
        "divisible by Hk, contiguous bf16 mixed_ba [T, 2 * Hv], fp32 or bf16 state "
        "(Dk <= 128 for a bf16 state), "
        "and query_start_loc from 0 to total_tokens, nondecreasing; got ",
        x.scalar_type(), " x with shape ", x.sizes(), " and strides ",
        x.strides(), ", width=", weight.size(1), ", Hk/Hv=", num_k_heads,
        "/", num_v_heads, ", Dk/Dv=", head_k_dim, "/", head_v_dim,
        ", mixed_ba ", mixed_ba.scalar_type(), " ", mixed_ba.sizes(),
        ", conv_states strides=", conv_states.strides());
    auto &queue = at::xpu::getCurrentXPUStream().queue();
    gdn_xe3::chunk_gated_delta_rule_with_conv(
        queue, output, output_state, x, weight, weight_tap_major, bias,
        mixed_ba, conv_states, cache_indices, has_initial_state,
        query_start_loc, initial_state, num_k_heads, num_v_heads,
        head_k_dim, head_v_dim, !activation.empty(), _scale, gating,
        conv_in_chunk_kernels, round_v, host_offsets.chunk_padded_total,
        host_offsets.max_seqlen, host_offsets.longest_seqlen,
        launches);
    return {output, output_state};
}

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
    const std::optional<at::Tensor> &weight_tap_major) {
    TORCH_CHECK(x.is_xpu() && is_xe3p_arch(x.device().index()),
                "causal_conv1d_update: requires an Xe3P (CRI) device");
    const auto shape = make_shape(num_q_heads, num_k_heads, num_v_heads,
                                  head_q_dim, head_k_dim, head_v_dim);
    validate_common(x, weight, bias, shape);
    validate_weight_tap_major(weight_tap_major, weight);
    check_same_device("causal_conv1d_update", x, {&conv_state, &weight},
                      {&bias, &conv_state_indices, &num_accepted_tokens,
                       &query_start_loc, &weight_tap_major});
    // The decode/update kernel indexes x assuming a contiguous token-major
    // layout, so re-assert contiguity here (validate_common no longer does).
    CHECK_CONTIGUOUS(x);
    //The guard ensures GPU is selected according to the device of x.
    const c10::DeviceGuard update_device_guard(x.device());
    TORCH_CHECK((x.dim() == 2 || x.dim() == 3) && x.size(-1) == shape.dim,
                "x must have shape [B, dim], [B, T, dim] or (varlen) "
                "[total_tokens, dim]");
    TORCH_CHECK(activation.empty() || activation == "silu" ||
                    activation == "swish",
                "activation must be 'silu', 'swish', or None");
    CHECK_DEVICE(conv_state);
    // The paged conv-state cache is an as_strided view; the update kernel
    // indexes it through conv_state.stride(0/1/2), so no contiguity check here.
    const bool mixed_state_supported = mixed_conv_state_supported(x, conv_state);
    TORCH_CHECK(conv_state.scalar_type() == x.scalar_type() || mixed_state_supported,
                "conv_state must have the same dtype as x (Xe3p BF16 update "
                "also supports FP32 state)");
    const bool is_varlen = query_start_loc.has_value();
    const bool is_spec = num_accepted_tokens.has_value();
    const int taps = static_cast<int>(weight.size(1)) - 1;
    // Sequence bookkeeping. Rectangular: batch_size sequences of a fixed
    // num_tokens. Packed varlen: x is [total_tokens, dim] and per-sequence
    // token counts come from query_start_loc (batch_size + 1 entries).
    int batch_size = 0;
    int num_tokens = 0;
    if (is_varlen) {
        CHECK_DEVICE(query_start_loc.value());
        CHECK_CONTIGUOUS(query_start_loc.value());
        CHECK_DTYPE(query_start_loc.value(), torch::kInt32);
        TORCH_CHECK(query_start_loc.value().dim() == 1 &&
                        query_start_loc.value().size(0) >= 2,
                    "query_start_loc must be a 1D [batch_size + 1] int32 tensor");
        TORCH_CHECK(x.dim() == 2,
                    "variable-length x must be packed [total_tokens, dim]");
        batch_size = gdn_dim_i32(query_start_loc.value().size(0) - 1, "batch_size");
        // Per-sequence token counts are read from query_start_loc on device;
        // num_tokens is unused by the varlen kernel path.
        num_tokens = 0;
    } else {
        batch_size = gdn_dim_i32(x.size(0), "batch_size");
        num_tokens = x.dim() == 3 ? gdn_dim_i32(x.size(1), "num_tokens") : 1;
    }
    if (is_spec) {
        if (is_varlen) {
            // Packed varlen: each sequence rolls its cache line back to
            // taps + seq_len - 1 columns; the caller sizes conv_state to the
            // batch maximum (taps + max_seq_len - 1), so only the history
            // minimum can be asserted cheaply here.
            TORCH_CHECK(conv_state.dim() == 3 &&
                            conv_state.size(1) == shape.dim &&
                            conv_state.size(2) >= taps,
                        "conv_state must have shape "
                        "[pool_size, dim, >= (conv_width - 1) + (max_seq_len - 1)]");
        } else {
            // Speculative decode: the conv state must be wide enough to hold
            // the rollback window (history taps + the draft tokens minus one).
            const int64_t required_state_len =
                static_cast<int64_t>(taps) + num_tokens - 1;
            gdn_dim_i32(required_state_len, "required_state_len");
            TORCH_CHECK(conv_state.dim() == 3 &&
                            conv_state.size(1) == shape.dim &&
                            conv_state.size(2) >= required_state_len,
                        "conv_state must have shape "
                        "[pool_size, dim, >= (conv_width - 1) + (num_spec - 1)]");
        }
        CHECK_DEVICE(num_accepted_tokens.value());
        CHECK_CONTIGUOUS(num_accepted_tokens.value());
        CHECK_DTYPE(num_accepted_tokens.value(), torch::kInt32);
        CHECK_SHAPE(num_accepted_tokens.value(), batch_size);
    } else {
        TORCH_CHECK(conv_state.dim() == 3 &&
                        conv_state.size(1) == shape.dim &&
                        conv_state.size(2) == weight.size(1) - 1,
                    "conv_state must have shape "
                    "[pool_size, dim, conv_width - 1]");
    }
    if (conv_state_indices.has_value()) {
        CHECK_DEVICE(conv_state_indices.value());
        CHECK_CONTIGUOUS(conv_state_indices.value());
        CHECK_DTYPE(conv_state_indices.value(), torch::kInt32);
        CHECK_SHAPE(conv_state_indices.value(), batch_size);
    } else {
        TORCH_CHECK(conv_state.size(0) >= batch_size,
                    "conv_state must contain at least batch_size entries");
    }
    TORCH_CHECK(!mixed_state_supported ||
                    conv_state.stride(0) >= conv_state.size(2) * conv_state.stride(2),
                "causal_conv1d_update: FP32 state requires nonoverlapping state slots");
    gdn_dim_i32(static_cast<int64_t>(batch_size) * shape.groups_per_token,
                "total_groups");

    // Pick the path before allocating the outputs, so a call that no path
    // takes is rejected without allocating q/k/v. Plain BF16 decode runs
    // separately from mixed-state and MTP updates; speculative calls the MTP
    // kernel declines run the native spec kernel, which needs the state in
    // x's dtype; anything else raises.
    const bool plain_ok =
        conv_state.scalar_type() == x.scalar_type() &&
        gdn_xe3::can_run_causal_conv1d_update_plain(
            x, conv_state, weight, num_q_heads, num_k_heads, num_v_heads,
            head_q_dim, head_k_dim, head_v_dim, num_tokens,
            apply_qkv_split, apply_l2norm, is_spec, is_varlen);
    const bool mtp_ok = !plain_ok && gdn_xe3::can_run_causal_conv1d_update_mtp(
        x, conv_state, weight, num_q_heads, num_k_heads, num_v_heads,
        head_q_dim, head_k_dim, head_v_dim, num_tokens, is_spec, is_varlen);
    const bool native = !plain_ok && !mtp_ok;
    TORCH_CHECK(
        !native || (is_spec && conv_state.scalar_type() == x.scalar_type()),
        "causal_conv1d_update on Xe3p supports bf16 x, bf16/fp32 state, "
        "single-token decode or speculative rectangular/varlen calls, "
        "optional QKV split and Q/K normalization, width 2 to 8, "
        "Hq=Hk, Dq=Dk, Hv divisible by Hk, head dimensions 32/64/128/256, and "
        "conv_state with channel stride 1, 16-byte tap stride and "
        "64-byte slot stride alignment; got ", x.scalar_type(),
        " x with shape ", x.sizes(), ", width=", weight.size(1),
        ", Hq/Hk/Hv=", num_q_heads, "/", num_k_heads, "/", num_v_heads,
        ", Dq/Dk/Dv=", head_q_dim, "/", head_k_dim, "/", head_v_dim,
        ", num_tokens=", num_tokens, ", apply_qkv_split=",
        apply_qkv_split, ", apply_l2norm=", apply_l2norm,
        ", is_spec=", is_spec, ", is_varlen=", is_varlen,
        ", conv_state strides=", conv_state.strides());
    // The native kernel forms x offsets in int.
    TORCH_CHECK(!native || x.numel() <= std::numeric_limits<int32_t>::max(),
                "gdn: x.numel() = ", x.numel(),
                " exceeds int32 range (the kernel forms x offsets in int)");

    // Rectangular output is [batch, T, heads, dim]; packed varlen output is
    // [total_tokens, heads, dim]. The kernel writes both through the same flat
    // `(seq_bos + token) * head_size + ...` index.
    at::Tensor q, k, v;
    if (apply_qkv_split) {
        std::vector<int64_t> q_shape;
        std::vector<int64_t> k_shape;
        std::vector<int64_t> v_shape;
        if (is_varlen) {
            const int64_t total_tokens = x.size(0);
            q_shape = {total_tokens, shape.num_q_heads, shape.head_q_dim};
            k_shape = {total_tokens, shape.num_k_heads, shape.head_k_dim};
            v_shape = {total_tokens, shape.num_v_heads, shape.head_v_dim};
        } else if (x.dim() == 2) {
            q_shape = {batch_size, 1, shape.num_q_heads, shape.head_q_dim};
            k_shape = {batch_size, 1, shape.num_k_heads, shape.head_k_dim};
            v_shape = {batch_size, 1, shape.num_v_heads, shape.head_v_dim};
        } else {
            q_shape = {batch_size, num_tokens, shape.num_q_heads, shape.head_q_dim};
            k_shape = {batch_size, num_tokens, shape.num_k_heads, shape.head_k_dim};
            v_shape = {batch_size, num_tokens, shape.num_v_heads, shape.head_v_dim};
        }
        q = torch::empty(q_shape, x.options());
        k = torch::empty(k_shape, x.options());
        v = torch::empty(v_shape, x.options());
    } else {
        // Unfused: a single conv output with the same shape/layout as x
        // ([B, dim], [B, T, dim] or packed [total_tokens, dim]). The kernel
        // writes only through the `q` buffer; k/v alias it and are unused.
        q = torch::empty_like(x);
        k = q;
        v = q;
    }
    auto &queue = at::xpu::getCurrentXPUStream().queue();

    const bool use_silu = !activation.empty();
    if (plain_ok) {
        gdn_xe3::causal_conv1d_update_plain(
            queue, q, x, conv_state, weight, weight_tap_major, bias,
            conv_state_indices, num_k_heads, num_v_heads, head_k_dim,
            head_v_dim, use_silu);
        return {q};
    }
    if (mtp_ok) {
        gdn_xe3::causal_conv1d_update_mtp(
            queue, q, k, v, x, conv_state, weight, weight_tap_major, bias,
            conv_state_indices, num_accepted_tokens, query_start_loc,
            num_q_heads, num_k_heads, num_v_heads, head_q_dim, head_k_dim,
            head_v_dim, use_silu, apply_qkv_split, apply_l2norm, l2norm_eps);
        if (apply_qkv_split) return {q, k, v};
        return {q};
    }
    // Only speculative calls reach the native kernel (see above).
    const float eps = static_cast<float>(l2norm_eps);
#define DISPATCH_CONV_UPDATE(SCALAR_T)                                         \
    launch_update<SCALAR_T, true>(                                            \
        queue, x, conv_state, weight, bias, conv_state_indices,               \
        num_accepted_tokens, query_start_loc, q, k, v, shape, batch_size,     \
        num_tokens, use_silu, apply_qkv_split, apply_l2norm, eps)

    if (x.scalar_type() == at::kFloat) {
        DISPATCH_CONV_UPDATE(float);
    } else if (x.scalar_type() == at::kHalf) {
        DISPATCH_CONV_UPDATE(sycl::half);
    } else {
        DISPATCH_CONV_UPDATE(sycl::ext::oneapi::bfloat16);
    }
#undef DISPATCH_CONV_UPDATE
    if (apply_qkv_split) {
        return {q, k, v};
    }
    return {q};
}

} // namespace FLASH_NAMESPACE
