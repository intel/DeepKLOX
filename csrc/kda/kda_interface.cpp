/******************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 ******************************************************************************/
#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <string>
#include <utility>
#include <vector>
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>

#include "../register_policy.h"
#include "../sycl_launch.h"
#include "causal_conv1d/causal_conv1d_interface.h"
#include "deepklox_bindings_config.h"
#include "deepklox_kda_config.h"
#include "kda_backend.h"
#include "kda_interface.h"
#include "kda_short_prefill.h"
#include "namespace_config.h"
#include "kda/xe_3/flash_kda_xe3.h"
#include "utils.h"

namespace {

using bf16 = sycl::ext::oneapi::bfloat16;
constexpr int kWorkGroupSize = 256;

template <typename StateType, bool IsPrefill>
struct KdaRecurrentKernel {
    const bf16* q_ptr;
    const bf16* k_ptr;
    const bf16* v_ptr;
    const bf16* g_ptr;
    const void* beta_ptr;  // float when beta_fp32, else bf16
    const float* a_log_ptr;
    const float* dt_bias_ptr;
    bf16* output_ptr;
    StateType* work_ptr;
    StateType* source_ptr;
    const int32_t* indices_ptr;
    const int32_t* cu_ptr;
    int heads;
    int head_dim;
    int state_rows;
    int total_tokens;
    float lower_bound;
    float scale;
    bool use_lower_bound;
    bool use_qk_l2norm;
    bool has_state_source;
    bool pool_mode;
    int64_t source_row_stride;
    bool beta_fp32;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::work_group_scratch_size(
                static_cast<size_t>(4 * head_dim) * sizeof(float))};
    }

    void operator()(sycl::nd_item<1> item) const {
        const int thread = static_cast<int>(item.get_local_id(0));
        const int work_group_size = static_cast<int>(item.get_local_range(0));
        const int64_t group = static_cast<int64_t>(item.get_group(0));
        const int batch = static_cast<int>(group / heads);
        const int head = static_cast<int>(group % heads);
        const int slot = pool_mode ? indices_ptr[batch] : batch;
        const bool active = slot >= 0 && slot < state_rows;
        const int64_t matrix_size = static_cast<int64_t>(head_dim) * head_dim;
        StateType* state_ptr = nullptr;
        const int raw_token_begin = IsPrefill ? cu_ptr[batch] : batch;
        const int raw_token_end = IsPrefill ? cu_ptr[batch + 1] : batch + 1;
        const int token_begin = raw_token_begin < 0
            ? 0 : (raw_token_begin > total_tokens ? total_tokens : raw_token_begin);
        const int token_end = raw_token_end < token_begin
            ? token_begin : (raw_token_end > total_tokens ? total_tokens : raw_token_end);

        if (!active) {
            for (int token = token_begin; token < token_end; ++token) {
                for (int value = thread; value < head_dim;
                     value += work_group_size) {
                    output_ptr[(static_cast<int64_t>(token) * heads + head) *
                                   head_dim + value] = bf16(0.0f);
                }
            }
            return;
        }

        if constexpr (IsPrefill) {
            state_ptr = work_ptr +
                (static_cast<int64_t>(batch) * heads + head) * matrix_size;
            const StateType* initial_ptr = nullptr;
            if (has_state_source) {
                const int source_row = pool_mode ? slot : batch;
                initial_ptr = source_ptr +
                    static_cast<int64_t>(source_row) * source_row_stride +
                    static_cast<int64_t>(head) * matrix_size;
            }
            for (int64_t element = thread; element < matrix_size;
                 element += work_group_size) {
                state_ptr[element] = initial_ptr ? initial_ptr[element] : StateType(0.0f);
            }
        } else {
            state_ptr = work_ptr +
                (static_cast<int64_t>(slot) * heads + head) * matrix_size;
        }
        sycl::group_barrier(item.get_group());

        float* q_local = deepklox::scratch_ptr<float>();
        float* k_local = q_local + head_dim;
        float* decay_local = k_local + head_dim;
        float* prediction_local = decay_local + head_dim;

        for (int token = token_begin; token < token_end; ++token) {
            const int64_t vector_base =
                (static_cast<int64_t>(token) * heads + head) * head_dim;
            if (thread == 0) {
                float q_square_sum = 0.0f;
                float k_square_sum = 0.0f;
                for (int dim = 0; dim < head_dim; ++dim) {
                    const float q_value = static_cast<float>(q_ptr[vector_base + dim]);
                    const float k_value = static_cast<float>(k_ptr[vector_base + dim]);
                    q_local[dim] = q_value;
                    k_local[dim] = k_value;
                    q_square_sum += q_value * q_value;
                    k_square_sum += k_value * k_value;
                }
                const float q_factor = use_qk_l2norm
                    ? sycl::rsqrt(q_square_sum + 1.0e-6f) : 1.0f;
                const float k_factor = use_qk_l2norm
                    ? sycl::rsqrt(k_square_sum + 1.0e-6f) : 1.0f;
                const float gate_coefficient = sycl::exp(a_log_ptr[head]);
                for (int dim = 0; dim < head_dim; ++dim) {
                    q_local[dim] *= q_factor;
                    k_local[dim] *= k_factor;
                    const float gate_input =
                        static_cast<float>(g_ptr[vector_base + dim]) +
                        dt_bias_ptr[head * head_dim + dim];
                    float gate = 0.0f;
                    if (use_lower_bound) {
                        gate = lower_bound /
                            (1.0f + sycl::exp(-gate_coefficient * gate_input));
                    } else {
                        const float softplus = gate_input > 20.0f
                            ? gate_input
                            : sycl::log1p(sycl::exp(gate_input));
                        gate = -gate_coefficient * softplus;
                    }
                    decay_local[dim] = sycl::exp(gate);
                }
            }
            sycl::group_barrier(item.get_group());

            if (thread < head_dim) {
                float prediction = 0.0f;
                const int value = thread;
                for (int key = 0; key < head_dim; ++key) {
                    prediction += static_cast<float>(
                        state_ptr[static_cast<int64_t>(value) * head_dim + key]) *
                        decay_local[key] * k_local[key];
                }
                prediction_local[value] = prediction;
            }
            sycl::group_barrier(item.get_group());

            const int64_t beta_index =
                static_cast<int64_t>(token) * heads + head;
            const float beta_logit =
                beta_fp32
                    ? static_cast<const float*>(beta_ptr)[beta_index]
                    : static_cast<float>(
                          static_cast<const bf16*>(beta_ptr)[beta_index]);
            const float beta_value = 1.0f / (1.0f + sycl::exp(-beta_logit));
            for (int64_t element = thread; element < matrix_size;
                 element += work_group_size) {
                const int value = element / head_dim;
                const int key = element - static_cast<int64_t>(value) * head_dim;
                const float old_state = static_cast<float>(state_ptr[element]);
                const float residual =
                    static_cast<float>(v_ptr[vector_base + value]) -
                    prediction_local[value];
                state_ptr[element] = static_cast<StateType>(
                    old_state * decay_local[key] +
                    beta_value * k_local[key] * residual);
            }
            sycl::group_barrier(item.get_group());

            if (thread < head_dim) {
                const int value = thread;
                float result = 0.0f;
                for (int key = 0; key < head_dim; ++key) {
                    result += q_local[key] * static_cast<float>(
                        state_ptr[static_cast<int64_t>(value) * head_dim + key]);
                }
                output_ptr[vector_base + value] = static_cast<bf16>(scale * result);
            }
            sycl::group_barrier(item.get_group());
        }

        if constexpr (IsPrefill) {
            if (pool_mode) {
                StateType* destination = source_ptr +
                    static_cast<int64_t>(slot) * source_row_stride +
                    static_cast<int64_t>(head) * matrix_size;
                for (int64_t element = thread; element < matrix_size;
                     element += work_group_size) {
                    destination[element] = state_ptr[element];
                }
            }
        }
    }
};

inline sycl::queue& get_queue() {
    return c10::xpu::getCurrentXPUStream().queue();
}

// A [pool, H, V, K] state whose slots are contiguous but may sit at any
// stride(0), e.g. one page of a larger KV cache.
inline bool slots_contiguous(const at::Tensor& tensor) {
    return tensor.is_contiguous() ||
        (tensor.dim() == 4 && tensor.stride(3) == 1 &&
         tensor.stride(2) == tensor.size(3) &&
         tensor.stride(1) == tensor.size(2) * tensor.size(3) &&
         tensor.stride(0) >= tensor.size(1) * tensor.stride(1));
}

inline void check_xpu_contiguous(const at::Tensor& tensor, const char* name) {
    TORCH_CHECK(tensor.is_xpu(), name, " must be on XPU");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

inline void check_inputs(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& g,
    const at::Tensor& beta,
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    int expected_dim) {
    for (const auto* tensor : {&q, &k, &v, &g}) {
        check_xpu_contiguous(*tensor, "q/k/v/g");
        TORCH_CHECK(tensor->scalar_type() == at::kBFloat16,
                    "q, k, v, and g must be bfloat16");
        TORCH_CHECK(tensor->dim() == expected_dim,
                    "q, k, v, and g must have ", expected_dim, " dimensions");
        TORCH_CHECK(tensor->sizes() == q.sizes(),
                    "q, k, v, and g must have identical shapes");
        TORCH_CHECK(tensor->device() == q.device(),
                    "all KDA tensors must be on the same XPU device");
    }
    check_xpu_contiguous(beta, "beta");
    check_xpu_contiguous(A_log, "A_log");
    check_xpu_contiguous(dt_bias, "dt_bias");
    TORCH_CHECK(beta.device() == q.device() && A_log.device() == q.device() &&
                    dt_bias.device() == q.device(),
                "all KDA tensors must be on the same XPU device");
    TORCH_CHECK(beta.scalar_type() == at::kBFloat16 ||
                    beta.scalar_type() == at::kFloat,
                "beta must be bfloat16 or float32");
    TORCH_CHECK(A_log.scalar_type() == at::kFloat, "A_log must be float32");
    TORCH_CHECK(dt_bias.scalar_type() == at::kFloat, "dt_bias must be float32");
    const auto heads = q.size(-2);
    const auto head_dim = q.size(-1);
    TORCH_CHECK(head_dim > 0 && head_dim <= kWorkGroupSize,
                "KDA head_dim must be in [1, 256], got ", head_dim);
    TORCH_CHECK(heads > 0, "KDA heads must be > 0, got ", heads);
    TORCH_CHECK(A_log.dim() == 1 && A_log.size(0) == heads,
                "A_log must have shape [H]");
    TORCH_CHECK(dt_bias.dim() == 2 && dt_bias.size(0) == heads &&
                    dt_bias.size(1) == head_dim,
                "dt_bias must have shape [H, D]");
    TORCH_CHECK(beta.dim() == expected_dim - 1,
                "beta must have one fewer dimension than q");
    TORCH_CHECK(beta.sizes().slice(0, expected_dim - 2) ==
                    q.sizes().slice(0, expected_dim - 2) &&
                    beta.size(-1) == heads,
                "beta must match q except for the final head dimension");
}

template <typename StateType, bool IsPrefill>
void launch_recurrent(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& g,
    const at::Tensor& beta,
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    const at::Tensor& output,
    const at::Tensor& work_state,
    const at::Tensor& state_source,
    const at::Tensor& state_indices,
    const at::Tensor& cu_seqlens,
    int batches,
    int heads,
    int head_dim,
    int state_rows,
    int total_tokens,
    float lower_bound,
    bool use_lower_bound,
    float scale,
    bool use_qk_l2norm,
    bool has_state_source,
    bool pool_mode) {
    const auto* q_ptr = reinterpret_cast<const bf16*>(q.data_ptr());
    const auto* k_ptr = reinterpret_cast<const bf16*>(k.data_ptr());
    const auto* v_ptr = reinterpret_cast<const bf16*>(v.data_ptr());
    const auto* g_ptr = reinterpret_cast<const bf16*>(g.data_ptr());
    const void* beta_ptr = beta.data_ptr();
    const auto* a_log_ptr = A_log.data_ptr<float>();
    const auto* dt_bias_ptr = dt_bias.data_ptr<float>();
    auto* output_ptr = reinterpret_cast<bf16*>(output.data_ptr());
    auto* work_ptr = reinterpret_cast<StateType*>(work_state.data_ptr());
    auto* source_ptr = reinterpret_cast<StateType*>(state_source.data_ptr());
    const auto* indices_ptr = state_indices.data_ptr<int32_t>();
    const auto* cu_ptr = cu_seqlens.data_ptr<int32_t>();

    const size_t groups = static_cast<size_t>(batches) * heads;
    sycl::range<1> local(kWorkGroupSize);
    sycl::range<1> global(groups * kWorkGroupSize);
    auto& queue = get_queue();
    deepklox::nd_launch<KdaRecurrentKernel<StateType, IsPrefill>>(
        queue, sycl::nd_range<1>(global, local),
        KdaRecurrentKernel<StateType, IsPrefill>{
            q_ptr, k_ptr, v_ptr, g_ptr, beta_ptr, a_log_ptr, dt_bias_ptr,
            output_ptr, work_ptr, source_ptr, indices_ptr, cu_ptr, heads,
            head_dim, state_rows, total_tokens, lower_bound, scale,
            use_lower_bound, use_qk_l2norm, has_state_source, pool_mode,
            state_source.stride(0), beta.scalar_type() == at::kFloat});
}

template <bool IsPrefill>
void dispatch_state_type(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& g,
    const at::Tensor& beta,
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    const at::Tensor& output,
    const at::Tensor& work_state,
    const at::Tensor& state_source,
    const at::Tensor& state_indices,
    const at::Tensor& cu_seqlens,
    int batches,
    int heads,
    int head_dim,
    int state_rows,
    int total_tokens,
    float lower_bound,
    bool use_lower_bound,
    float scale,
    bool use_qk_l2norm,
    bool has_state_source,
    bool pool_mode) {
    if (work_state.scalar_type() == at::kFloat) {
        launch_recurrent<float, IsPrefill>(
            q, k, v, g, beta, A_log, dt_bias, output, work_state, state_source,
            state_indices, cu_seqlens, batches, heads, head_dim, state_rows,
            total_tokens, lower_bound,
            use_lower_bound, scale, use_qk_l2norm, has_state_source, pool_mode);
    } else {
        launch_recurrent<bf16, IsPrefill>(
            q, k, v, g, beta, A_log, dt_bias, output, work_state, state_source,
            state_indices, cu_seqlens, batches, heads, head_dim, state_rows,
            total_tokens, lower_bound,
            use_lower_bound, scale, use_qk_l2norm, has_state_source, pool_mode);
    }
}

}  // namespace

namespace {

template <typename Index>
class KdaIndexToInt32Kernel;

// Index narrowed to int32; values outside [lo, hi) become -1 (skipped).
template <typename Index>
struct KdaIndexToInt32 {
    const Index* __restrict src;
    int64_t src_stride;
    int32_t* __restrict dst;
    int64_t n, lo, hi;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            DEEPKLOX_GRF_PROP(128)};
    }

    void operator()(sycl::nd_item<1> item) const {
        const int64_t i = static_cast<int64_t>(item.get_global_id(0));
        if (i >= n) {
            return;
        }
        const int64_t value = static_cast<int64_t>(src[i * src_stride]);
        dst[i] = value >= lo && value < hi ? static_cast<int32_t>(value) : -1;
    }
};

// int32 copy of an int32/int64 index tensor, flattened to 1-D, with values
// outside [lo, hi) set to -1. A strided 1-D input is read in place.
at::Tensor index_to_int32(const at::Tensor& x, int64_t lo, int64_t hi) {
    const at::Tensor src = x.dim() == 1 ? x : x.reshape({-1});
    at::Tensor dst = at::empty({src.numel()}, src.options().dtype(at::kInt));
    const int64_t n = src.numel();
    if (n == 0) {
        return dst;
    }
    const c10::DeviceGuard device_guard(x.device());
    auto& queue = c10::xpu::getCurrentXPUStream().queue();
    if (src.scalar_type() == at::kInt) {
        deepklox::nd_launch_1d<KdaIndexToInt32Kernel<int32_t>>(
            queue, static_cast<size_t>(n),
            KdaIndexToInt32<int32_t>{src.data_ptr<int32_t>(), src.stride(0),
                                     dst.data_ptr<int32_t>(), n, lo, hi});
    } else {
        deepklox::nd_launch_1d<KdaIndexToInt32Kernel<int64_t>>(
            queue, static_cast<size_t>(n),
            KdaIndexToInt32<int64_t>{src.data_ptr<int64_t>(), src.stride(0),
                                     dst.data_ptr<int32_t>(), n, lo, hi});
    }
    return dst;
}

constexpr int64_t kInt32End = int64_t{std::numeric_limits<int32_t>::max()} + 1;

}  // namespace

namespace FLASH_NAMESPACE {

at::Tensor kda_index_to_int32(const at::Tensor& x) {
    TORCH_CHECK(x.is_xpu(), "KDA indices must be on XPU");
    // int32 indices keep their layout: callers handle strided views (e.g. a
    // column of vLLM's block table) without a copy.
    if (x.scalar_type() == at::kInt) {
        return x;
    }
    TORCH_CHECK(x.scalar_type() == at::kLong,
                "KDA indices must be int32 or int64");
    return index_to_int32(x, std::numeric_limits<int32_t>::min(), kInt32End)
        .view(x.sizes());
}

}  // namespace FLASH_NAMESPACE

std::tuple<at::Tensor, at::Tensor> kda_prefill(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& g,
    const at::Tensor& beta,
    const at::Tensor& cu_seqlens,
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    const c10::optional<double>& lower_bound,
    const c10::optional<double>& scale,
    const c10::optional<at::Tensor>& initial_state,
    const c10::optional<at::Tensor>& state_indices,
    bool use_qk_l2norm,
    const c10::optional<at::Tensor>& out,
    const c10::optional<at::Tensor>& checkpoint_state,
    const c10::optional<at::Tensor>& checkpoint_cu_starts,
    const c10::optional<at::Tensor>& checkpoint_indices,
    int64_t checkpoint_every_n_tokens) {
    // The device checks and the current stream must refer to q's device.
    const c10::DeviceGuard device_guard(q.device());
    const bool want_checkpoints = checkpoint_state.has_value();
    // Before routing: the exact fp32 and head-dim paths never read these.
    TORCH_CHECK(want_checkpoints == checkpoint_cu_starts.has_value() &&
                    want_checkpoints == checkpoint_indices.has_value(),
                "checkpoint_state, checkpoint_cu_starts and checkpoint_indices "
                "go together");
    TORCH_CHECK(want_checkpoints || checkpoint_every_n_tokens == 0,
                "checkpoint_every_n_tokens needs checkpoint_state");
    check_inputs(q, k, v, g, beta, A_log, dt_bias, 3);
    TORCH_CHECK(is_xe3p_arch(q.device().index()),
                "kda_prefill: requires an Xe3P (CRI) device");
    kda_check_lower_bound(lower_bound, "kda_prefill");
    if (out.has_value()) {
        TORCH_CHECK(out->is_xpu() && out->device() == q.device() &&
                        out->is_contiguous() &&
                        out->scalar_type() == v.scalar_type() &&
                        out->sizes() == v.sizes(),
                    "out must be a contiguous tensor matching v");
    }
    if (want_checkpoints) {
        // On the caller's tensors: a bfloat16 beta, int64 indices and a dense
        // initial_state reach FlashKDA only as copies made below.
        for (const at::Tensor* t : {&beta, &cu_seqlens}) {
            TORCH_CHECK(
                !FLASH_NAMESPACE::kda_spans_overlap(*checkpoint_state, *t),
                "checkpoint_state must not overlap out or the inputs");
        }
        TORCH_CHECK(!state_indices.has_value() ||
                        !FLASH_NAMESPACE::kda_spans_overlap(
                            *checkpoint_state, *state_indices),
                    "checkpoint_state must not overlap out or the inputs");
        TORCH_CHECK(state_indices.has_value() || !initial_state.has_value() ||
                        !FLASH_NAMESPACE::kda_spans_overlap(
                            *checkpoint_state, *initial_state),
                    "checkpoint_state must not overlap out or the inputs");
    }
    check_xpu_contiguous(cu_seqlens, "cu_seqlens");
    TORCH_CHECK(cu_seqlens.device() == q.device(),
                "cu_seqlens must be on the same XPU device as q");
    TORCH_CHECK((cu_seqlens.scalar_type() == at::kInt ||
                    cu_seqlens.scalar_type() == at::kLong) &&
                    cu_seqlens.dim() == 1 && cu_seqlens.numel() >= 2,
                "cu_seqlens must be a non-empty int32/int64 [B+1] tensor");
    at::Tensor cu_i32;
    if (cu_seqlens.scalar_type() == at::kInt) {
        cu_i32 = cu_seqlens;
    } else {
        // int64 values must fit int32 (caller guarantees); not checked on host.
        cu_i32 = cu_seqlens.to(at::kInt);
    }
    TORCH_CHECK(cu_seqlens.numel() <= std::numeric_limits<int32_t>::max() &&
                    q.size(1) <= std::numeric_limits<int32_t>::max() &&
                    q.size(2) <= std::numeric_limits<int32_t>::max(),
                "kda_prefill: cu_seqlens length, heads or head_dim exceeds int32 range");
    const int batches = static_cast<int>(cu_seqlens.numel() - 1);
    const int heads = static_cast<int>(q.size(1));
    const int head_dim = static_cast<int>(q.size(2));
    TORCH_CHECK(q.size(0) <= std::numeric_limits<int>::max(),
                "KDA packed token count exceeds int32 range");
    const int total_tokens = static_cast<int>(q.size(0));
    const bool pool_mode = state_indices.has_value();
    const bool has_initial_state = initial_state.has_value();
    TORCH_CHECK(!pool_mode || has_initial_state,
                "initial_state is required when state_indices is provided");

    at::ScalarType state_type = has_initial_state
        ? initial_state->scalar_type() : at::kBFloat16;
    TORCH_CHECK(state_type == at::kBFloat16 || state_type == at::kFloat,
                "initial_state must be bfloat16 or float32");
    if (has_initial_state) {
        if (pool_mode) {
            TORCH_CHECK(initial_state->is_xpu(), "initial_state must be on XPU");
            TORCH_CHECK(slots_contiguous(*initial_state),
                        "pool initial_state must have contiguous [H, V, K] slots");
        } else {
            check_xpu_contiguous(*initial_state, "initial_state");
        }
        TORCH_CHECK(initial_state->device() == q.device(),
                "initial_state must be on the same XPU device as q");
        TORCH_CHECK(initial_state->dim() == 4 &&
                        initial_state->size(1) == heads &&
                        initial_state->size(2) == head_dim &&
                        initial_state->size(3) == head_dim,
                    "initial_state must have shape [B/pool, H, V, K]");
        if (!pool_mode) {
            TORCH_CHECK(initial_state->size(0) == batches,
                        "dense initial_state must have B rows");
        }
    }

    at::Tensor indices;
    if (pool_mode) {
        check_xpu_contiguous(*state_indices, "state_indices");
        TORCH_CHECK(state_indices->device() == q.device(),
                "state_indices must be on the same XPU device as q");
        TORCH_CHECK((state_indices->scalar_type() == at::kInt ||
                        state_indices->scalar_type() == at::kLong) &&
                        state_indices->dim() == 1 &&
                        state_indices->numel() == batches,
                    "state_indices must be int32/int64 [B]");
        if (state_indices->scalar_type() == at::kInt) {
            indices = *state_indices;
        } else {
            // int64 values must fit int32 (caller guarantees); not checked on host.
            indices = state_indices->to(at::kInt);
        }
    } else {
        indices = at::empty({0}, cu_i32.options());
    }

    const auto backend = FLASH_NAMESPACE::kda_prefill_backend();
    const bool force_fast_env =
        std::getenv("DEEPKLOX_KDA_FORCE_FAST_PREFILL") != nullptr;
    const bool force_fast_prefill =
        force_fast_env || FLASH_NAMESPACE::is_flashkda_backend(backend);
    constexpr int64_t kExactPrefillWorkThreshold = 4096;
    constexpr int64_t kShortPrefillMaxAvgTokens = 16;
    const bool use_exact_fp32_prefill =
        !want_checkpoints && !force_fast_prefill && state_type == at::kFloat &&
        static_cast<int64_t>(total_tokens) * heads <=
            kExactPrefillWorkThreshold;
    TORCH_CHECK(!(want_checkpoints || FLASH_NAMESPACE::is_flashkda_backend(
                    backend)) ||
                    head_dim == 128,
                "flashkda unavailable: needs head dim 128");
    const bool short_batch =
        static_cast<int64_t>(total_tokens) <=
        static_cast<int64_t>(batches) * kShortPrefillMaxAvgTokens;
    auto is_aligned_64 = [](const at::Tensor& t) {
        return (reinterpret_cast<uintptr_t>(t.data_ptr()) & 63u) == 0u;
    };
    const bool flashkda_aligned =
        is_aligned_64(q) && is_aligned_64(k) && is_aligned_64(v) &&
        is_aligned_64(g) && is_aligned_64(dt_bias) &&
        (!out.has_value() || is_aligned_64(*out)) &&
        (!has_initial_state ||
         (is_aligned_64(*initial_state) &&
          ((initial_state->stride(0) * initial_state->element_size()) & 63) == 0));
    const bool flashkda_eligible =
        FLASH_NAMESPACE::flash_kda_built() && flashkda_aligned &&
        lower_bound.has_value() && *lower_bound >= -5.0 && *lower_bound < 0.0 &&
        use_qk_l2norm && !scale.has_value();
    const bool want_short_prefill =
        head_dim == 128 && !want_checkpoints && short_batch &&
        !scale.has_value() &&
        ((backend == FLASH_NAMESPACE::KdaPrefillBackend::kAuto &&
          !force_fast_env) ||
         (backend == FLASH_NAMESPACE::KdaPrefillBackend::kFlashKda &&
          flashkda_eligible));
    if (want_short_prefill) {
        at::Tensor final_state = pool_mode
            ? *initial_state
            : at::empty({batches, heads, head_dim, head_dim},
                        q.options().dtype(state_type));
        std::optional<at::Tensor> init_opt = has_initial_state
            ? std::optional<at::Tensor>(*initial_state)
            : std::nullopt;
        const bool pool_aliases_input = pool_mode &&
            (FLASH_NAMESPACE::kda_spans_overlap(final_state, q) ||
             FLASH_NAMESPACE::kda_spans_overlap(final_state, k) ||
             FLASH_NAMESPACE::kda_spans_overlap(final_state, v) ||
             FLASH_NAMESPACE::kda_spans_overlap(final_state, g) ||
             FLASH_NAMESPACE::kda_spans_overlap(final_state, beta) ||
             FLASH_NAMESPACE::kda_spans_overlap(final_state, A_log) ||
             FLASH_NAMESPACE::kda_spans_overlap(final_state, dt_bias) ||
             FLASH_NAMESPACE::kda_spans_overlap(final_state, cu_i32) ||
             FLASH_NAMESPACE::kda_spans_overlap(final_state, indices));
        const bool out_aliases_input = out.has_value() &&
            (FLASH_NAMESPACE::kda_spans_overlap(*out, q) ||
             FLASH_NAMESPACE::kda_spans_overlap(*out, k) ||
             FLASH_NAMESPACE::kda_spans_overlap(*out, v) ||
             FLASH_NAMESPACE::kda_spans_overlap(*out, g) ||
             FLASH_NAMESPACE::kda_spans_overlap(*out, beta) ||
             FLASH_NAMESPACE::kda_spans_overlap(*out, A_log) ||
             FLASH_NAMESPACE::kda_spans_overlap(*out, dt_bias) ||
             FLASH_NAMESPACE::kda_spans_overlap(*out, cu_i32) ||
             FLASH_NAMESPACE::kda_spans_overlap(*out, indices) ||
             (init_opt.has_value() &&
              FLASH_NAMESPACE::kda_spans_overlap(*out, *init_opt)) ||
             FLASH_NAMESPACE::kda_spans_overlap(*out, final_state));
        std::optional<at::Tensor> kernel_out =
            (out.has_value() && !out_aliases_input)
            ? std::optional<at::Tensor>(*out)
            : std::nullopt;
        if (!pool_aliases_input && FLASH_NAMESPACE::kda_short_prefill_aligned(
                q, k, v, g, dt_bias, init_opt, final_state, kernel_out)) {
            const float scale_value = scale.has_value()
                ? static_cast<float>(*scale)
                : 1.0f / std::sqrt(static_cast<float>(head_dim));
            std::optional<float> lb_opt = lower_bound.has_value()
                ? std::optional<float>(static_cast<float>(*lower_bound))
                : std::nullopt;
            auto short_output = FLASH_NAMESPACE::kda_short_prefill_fwd(
                q, k, v, g, beta, cu_i32, A_log, dt_bias, lb_opt, scale_value,
                use_qk_l2norm, pool_mode, init_opt, indices, final_state,
                kernel_out);
            if (out_aliases_input) {
                out->copy_(short_output);
                short_output = *out;
            }
            return {short_output, pool_mode ? *initial_state : final_state};
        }
    }
    if (head_dim == 128 && !use_exact_fp32_prefill) {
        auto beta_float = beta.scalar_type() == at::kFloat
            ? beta : beta.to(at::kFloat);
        const auto run_fast = [&](at::Tensor& fast_state, const at::Tensor& fast_indices) {
            return FLASH_NAMESPACE::kda_prefill_fwd(
                q, k, v, g, beta_float, cu_i32, fast_state, fast_indices,
                A_log, dt_bias,
                lower_bound.has_value()
                    ? std::optional<double>(*lower_bound) : std::nullopt,
                scale.has_value() ? std::optional<double>(*scale) : std::nullopt,
                true, use_qk_l2norm,
                out.has_value() ? std::optional<at::Tensor>(*out)
                                : std::nullopt,
                checkpoint_state.has_value()
                    ? std::optional<at::Tensor>(*checkpoint_state)
                    : std::nullopt,
                checkpoint_cu_starts.has_value()
                    ? std::optional<at::Tensor>(*checkpoint_cu_starts)
                    : std::nullopt,
                checkpoint_indices.has_value()
                    ? std::optional<at::Tensor>(*checkpoint_indices)
                    : std::nullopt,
                checkpoint_every_n_tokens);
        };
        at::Tensor fast_state;
        at::Tensor fast_indices;
        if (pool_mode) {
            fast_state = *initial_state;
            fast_indices = indices;
        } else {
            fast_state = at::empty(
                {batches, heads, head_dim, head_dim}, q.options().dtype(state_type));
            if (has_initial_state) {
                fast_state.copy_(*initial_state);
            } else {
                // TODO: the FlashKDA and hierarchical kernels take a
                // `has_initial_state` flag; pass it instead of zero-filling
                // the state and reading it back.
                fast_state.zero_();
            }
            fast_indices = at::arange(
                batches, cu_seqlens.options().dtype(at::kInt));
        }
        auto fast_output = run_fast(fast_state, fast_indices);
        return {fast_output, pool_mode ? *initial_state : fast_state};
    }
    auto work_state = at::empty(
        {batches, heads, head_dim, head_dim}, q.options().dtype(state_type));
    auto source = has_initial_state ? *initial_state : work_state;
    // TODO: generic recurrent path (head_dim != 128 or small fp32 prefill).
    // Use empty_like once the kernel also zeroes the padding tokens past
    // cu_seqlens[B] (it already writes every token inside the sequences,
    // including those of invalid slots).
    auto output = at::zeros_like(q);
    const float scale_value = scale.has_value()
        ? static_cast<float>(*scale) : 1.0f / std::sqrt(static_cast<float>(head_dim));
    TORCH_CHECK(source.size(0) <= std::numeric_limits<int32_t>::max(),
                "kda_prefill: state pool size exceeds int32 range");
    dispatch_state_type<true>(
        q, k, v, g, beta, A_log, dt_bias, output, work_state, source, indices,
        cu_i32, batches, heads, head_dim, static_cast<int>(source.size(0)), total_tokens,
        lower_bound.has_value() ? static_cast<float>(*lower_bound) : 0.0f,
        lower_bound.has_value(), scale_value, use_qk_l2norm,
        has_initial_state, pool_mode);
    if (out.has_value()) {
        out->copy_(output);
        output = *out;
    }
    return {output, pool_mode ? *initial_state : work_state};
}

at::Tensor kda_decode(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& g,
    const at::Tensor& beta,
    const at::Tensor& state,
    const at::Tensor& state_indices,
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    const c10::optional<double>& lower_bound,
    const c10::optional<double>& scale,
    bool use_qk_l2norm,
    const c10::optional<at::Tensor>& out) {
    // The arch check and the current stream below must refer to q's device.
    const c10::DeviceGuard device_guard(q.device());
    TORCH_CHECK(is_xe3p_arch(q.device().index()),
                "kda_decode: requires an Xe3P (CRI) device");
    kda_check_lower_bound(lower_bound, "kda_decode");
    // D = 128: strided q/k/v/g/beta/out rows and a page-strided
    // state pool are accepted as is (kda_decode_fwd checks the layouts).
    if (q.dim() == 3 && q.size(2) == 128) {
        TORCH_CHECK(q.device() == k.device() && q.device() == v.device() &&
                        q.device() == g.device() && q.device() == beta.device() &&
                        q.device() == state.device() &&
                        q.device() == state_indices.device() &&
                        q.device() == A_log.device() && q.device() == dt_bias.device() &&
                        (!out.has_value() || q.device() == out->device()),
                    "all KDA tensors must be on the same XPU device");
        TORCH_CHECK(v.sizes() == q.sizes(), "v must match q shape");
        auto fast_state = state;
        return FLASH_NAMESPACE::kda_decode_fwd(
            q, k, v, g, beta, fast_state, state_indices, A_log, dt_bias,
            lower_bound.has_value()
                ? std::optional<double>(*lower_bound) : std::nullopt,
            scale.has_value() ? std::optional<double>(*scale) : std::nullopt,
            true, use_qk_l2norm,
            out.has_value() ? std::optional<at::Tensor>(*out) : std::nullopt);
    }
    check_inputs(q, k, v, g, beta, A_log, dt_bias, 3);
    check_xpu_contiguous(state, "state");
    check_xpu_contiguous(state_indices, "state_indices");
    TORCH_CHECK(state.device() == q.device() && state_indices.device() == q.device(),
                "state and state_indices must be on the same XPU device as q");
    TORCH_CHECK(q.size(0) <= std::numeric_limits<int32_t>::max() &&
                    q.size(1) <= std::numeric_limits<int32_t>::max() &&
                    q.size(2) <= std::numeric_limits<int32_t>::max() &&
                    state.size(0) <= std::numeric_limits<int32_t>::max(),
                "kda_decode: batch, heads, head_dim or state pool size exceeds int32 range");
    const int batches = static_cast<int>(q.size(0));
    const int heads = static_cast<int>(q.size(1));
    const int head_dim = static_cast<int>(q.size(2));
    TORCH_CHECK(state.scalar_type() == at::kBFloat16 || state.scalar_type() == at::kFloat,
                "state must be bfloat16 or float32");
    TORCH_CHECK(state.dim() == 4 && state.size(1) == heads &&
                    state.size(2) == head_dim && state.size(3) == head_dim,
                "state must have shape [pool, H, V, K]");
    TORCH_CHECK((state_indices.scalar_type() == at::kInt ||
                    state_indices.scalar_type() == at::kLong) &&
                    state_indices.dim() == 1 && state_indices.numel() == batches,
                "state_indices must be int32/int64 [B]");
    // vLLM passes int32 state indices (from the int32 block table), which are
    // used as is. int64 indices outside int32 become -1 (skipped) on device,
    // so they cannot wrap onto a valid slot; no device-to-host sync.
    const at::Tensor idx_i32 = FLASH_NAMESPACE::kda_index_to_int32(state_indices);
    at::Tensor output = out.has_value() ? *out : at::empty_like(q);
    check_xpu_contiguous(output, "out");
    TORCH_CHECK(output.scalar_type() == at::kBFloat16 && output.sizes() == q.sizes(),
                "out must be bfloat16 with shape [B, H, D]");
    TORCH_CHECK(output.device() == q.device(),
                "out must be on the same XPU device as q");
    auto empty_i32 = at::empty({0}, idx_i32.options());
    const float scale_value = scale.has_value()
        ? static_cast<float>(*scale) : 1.0f / std::sqrt(static_cast<float>(head_dim));
    dispatch_state_type<false>(
        q, k, v, g, beta, A_log, dt_bias, output, state, state,
        idx_i32, empty_i32, batches, heads, head_dim, static_cast<int>(state.size(0)), batches,
        lower_bound.has_value() ? static_cast<float>(*lower_bound) : 0.0f,
        lower_bound.has_value(), scale_value, use_qk_l2norm, true, true);
    return output;
}

at::Tensor kda_mask_state_indices(const at::Tensor& state_indices,
                                  int64_t num_slots) {
    TORCH_CHECK(state_indices.is_xpu() &&
                    is_xe3p_arch(state_indices.device().index()),
                "kda_mask_state_indices: requires an Xe3P (CRI) device");
    TORCH_CHECK(state_indices.is_xpu() &&
                    (state_indices.scalar_type() == at::kInt ||
                     state_indices.scalar_type() == at::kLong),
                "kda_mask_state_indices: state_indices must be int32 or int64 "
                "on XPU");
    // Slots past INT32_MAX would wrap when narrowed.
    return index_to_int32(state_indices, 0, std::min(num_slots, kInt32End));
}

namespace {

class KdaConvStateCommitKernel;

// Commits the q/k conv state after K1 has read the old one: new tap j is row
// len-3+j, or old tap len+j (len+j > j, so ascending j reads it before it is
// overwritten) when the sequence is shorter than 3.
struct KdaConvStateCommit {
    const uint16_t* qp;
    const uint16_t* kp;
    uint16_t* sp;
    const int* cu;
    const int* idx;
    const bool* hi;
    int64_t n, hd, ss, ts, xs, num_slots;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            DEEPKLOX_GRF_PROP(128)};
    }

    void operator()(sycl::nd_item<1> item) const {
        const int64_t i = item.get_global_linear_id();
        if (i >= n) return;
        const int64_t b = i / (2 * hd), c = i % (2 * hd);
        const int slot = idx[b];
        const int bos = cu[b], len = cu[b + 1] - bos;
        if (slot < 0 || slot >= num_slots || len == 0) return;
        const uint16_t* x = c < hd ? qp + c : kp + (c - hd);
        uint16_t* st = sp + static_cast<int64_t>(slot) * ss + c;
        const bool init = hi != nullptr && hi[b];
        for (int j = 0; j < 3; ++j) {
            const int r = len - 3 + j;
            st[j * ts] = r >= 0 ? x[(int64_t)(bos + r) * xs]
                                : (init ? st[(len + j) * ts] : uint16_t(0));
        }
    }
};

// Whether the q/k conv runs inside FlashKDA's K1 (the fused route) rather
// than as a separate conv before kda_prefill. flashkda_fused and
// flashkda_decomp always fuse; "default" never runs FlashKDA, so never fuses.
// Unset and "flashkda" pick by shape: the fused route pays where K1's
// conv costs less than the separate q/k conv saves: sequences of at most 64
// tokens on average with at least 128 (sequence, head) items (the two-stage
// kernels; with more than 16 heads only up to 2048 items unless they average
// at most 32 tokens), or of at least 512 tokens with at least 64 items, 2048
// tokens with 32 items, or 256 tokens with 512 items (the persistent
// kernel). Fewer items leave Xe-cores idle, and averages of 128 to 384
// tokens end on a partly filled 16-tile window of the persistent kernel,
// where the conv costs more than it saves.
bool conv_fuse_route(FLASH_NAMESPACE::KdaPrefillBackend backend, int64_t T,
                     int64_t B, int64_t H) {
    using FLASH_NAMESPACE::KdaPrefillBackend;
    if (backend == KdaPrefillBackend::kFlashKdaFused ||
        backend == KdaPrefillBackend::kFlashKdaDecomp) {
        return true;
    }
    if (backend == KdaPrefillBackend::kDefault) {
        return false;
    }
    const int64_t items = B * H;
    const bool many_short = T <= 64 * B && items >= 128 &&
        (H <= 16 || items <= 2048 || T <= 32 * B);
    const bool long_seqs = (T >= 512 * B && items >= 64) ||
        (T >= 2048 * B && items >= 32) || (T >= 256 * B && items >= 512);
    return many_short || long_seqs;
}

// Whether a and b share a byte. ATen answers exactly for dense tensors; for
// the others (row-strided qkv, padded pools) it gives up, so compare the byte
// ranges they span instead, which may also reject interleaved but disjoint
// views.
bool may_overlap(const at::Tensor& a, const at::Tensor& b) {
    if (a.numel() == 0 || b.numel() == 0) {
        return false;
    }
    const auto status = at::get_overlap_status(a, b);
    if (status != at::MemOverlapStatus::TooHard) {
        return status != at::MemOverlapStatus::No;
    }
    const auto span = [](const at::Tensor& t) {
        const auto lo = reinterpret_cast<uintptr_t>(t.data_ptr());
        int64_t last = 0;
        for (int64_t d = 0; d < t.dim(); ++d) {
            last += (t.size(d) - 1) * t.stride(d);
        }
        return std::make_pair(
            lo, lo + static_cast<uintptr_t>((last + 1) * t.element_size()));
    };
    const auto sa = span(a), sb = span(b);
    return sa.first < sb.second && sb.first < sa.second;
}

// Byte rows base + i * stride, i < count, each len bytes long, with
// len <= stride when count > 1.
struct ByteRows {
    int64_t base, stride, len, count;
};

int64_t floor_div(int64_t a, int64_t b) {
    return a / b - (a % b != 0 && (a < 0) != (b < 0));
}

// sum_{i < n} floor((a * i + b) / m) for 0 <= a, b < 2 m and
// (n + 1) * m <= 2^62: every partial sum and product stays below 2^62.
int64_t floor_sum(int64_t n, int64_t m, int64_t a, int64_t b) {
    int64_t ans = 0;
    while (true) {
        if (a >= m) {
            ans += n * (n - 1) / 2 * (a / m);
            a %= m;
        }
        if (b >= m) {
            ans += n * (b / m);
            b %= m;
        }
        const int64_t y = a * n + b;
        if (y < m) {
            return ans;
        }
        n = y / m;
        b = y % m;
        std::swap(m, a);
    }
}

// Whether a row of a shares a byte with a row of b. With one stride
// (interleaved pools of one cache page) it solves for the row offset.
// Otherwise, of the rows of s that meet l's span, one starting inside l's
// first row or ending inside its last row overlaps it; any other overlaps a
// row of l iff a multiple of l's stride lies within it, counted exactly
// with floor_sum. Either way the cost does not grow with the slot count.
bool rows_overlap(ByteRows a, ByteRows b) {
    if (a.count == 1) {
        a.stride = b.stride;
    }
    if (b.count == 1) {
        b.stride = a.stride;
    }
    if (a.stride <= 0 || b.stride <= 0) {
        return a.base < b.base + (b.count - 1) * b.stride + b.len &&
            b.base < a.base + (a.count - 1) * a.stride + a.len;
    }
    if (a.stride != b.stride) {
        const ByteRows& s = a;
        const ByteRows& l = b;
        const int64_t q = s.stride, p = l.stride;
        // x_i = s.base + i * q - l.base: row i of s relative to l's first row.
        const int64_t x0 = s.base - l.base;
        const int64_t l_end = (l.count - 1) * p + l.len;
        // Rows of s that meet l's span: -s.len < x_i < l_end.
        const int64_t i_lo =
            std::max<int64_t>(floor_div(-s.len - x0, q) + 1, 0);
        const int64_t i_hi =
            std::min(-floor_div(x0 - l_end, q) - 1, s.count - 1);
        if (i_lo > i_hi) {
            return false;
        }
        // Interior rows: l.len <= x_i and x_i + s.len - 1 <= (l.count - 1) p,
        // so a row of l they could meet is a real one.
        const int64_t in_lo = -floor_div(x0 - l.len, q);
        const int64_t in_hi =
            floor_div((l.count - 1) * p - s.len + 1 - x0, q);
        if (i_lo < in_lo || i_hi > in_hi) {
            return true;
        }
        // Row i meets a row of l iff (x_i + s.len - 1) mod p < s.len + l.len - 1:
        // [r < t] = floor(r / p) - floor((r - t + p) / p) + 1 for 0 <= r < p.
        // Only residues mod p matter, so the sums run on reduced operands, in
        // blocks short enough for floor_sum's bound.
        const int64_t t = s.len + l.len - 1;
        if (t >= p) {
            return true;
        }
        const int64_t qr = q % p;
        int64_t r = (x0 + i_lo * q + s.len - 1) % p;
        r += r < 0 ? p : 0;
        const int64_t block =
            std::min<int64_t>(int64_t{1} << 31, (int64_t{1} << 61) / p);
        for (int64_t i = i_lo; i <= i_hi; i += block) {
            const int64_t n = std::min(block, i_hi - i + 1);
            if (floor_sum(n, p, qr, r) - floor_sum(n, p, qr, r - t + p) + n >
                0) {
                return true;
            }
            r = (r + (n % p) * qr % p) % p;
        }
        return false;
    }
    // Rows i of a and j of b overlap iff -b.len < d + (j - i) * p < a.len.
    const int64_t p = a.stride, d = b.base - a.base;
    const int64_t k_lo = std::max(floor_div(-b.len - d, p) + 1, 1 - a.count);
    const int64_t k_hi = std::min(-floor_div(d - a.len, p) - 1, b.count - 1);
    return k_lo <= k_hi;
}

// Whether a conv_state tap row [N, 3, W] shares a byte with a state slot
// [N, H, D, D] (dense slots).
bool pools_overlap(const at::Tensor& conv_state, const at::Tensor& state) {
    if (conv_state.numel() == 0 || state.numel() == 0) {
        return false;
    }
    const int64_t ce = conv_state.element_size(), se = state.element_size();
    const ByteRows slots{
        static_cast<int64_t>(reinterpret_cast<uintptr_t>(state.data_ptr())),
        state.stride(0) * se,
        state.size(1) * state.size(2) * state.size(3) * se, state.size(0)};
    for (int64_t tap = 0; tap < conv_state.size(1); ++tap) {
        const ByteRows taps{
            static_cast<int64_t>(
                reinterpret_cast<uintptr_t>(conv_state.data_ptr())) +
                tap * conv_state.stride(1) * ce,
            conv_state.stride(0) * ce, conv_state.size(2) * ce,
            conv_state.size(0)};
        if (rows_overlap(taps, slots)) {
            return true;
        }
    }
    return false;
}

}  // namespace

at::Tensor kda_prefill_with_conv(
    const at::Tensor& qkv,
    const at::Tensor& g,
    const at::Tensor& beta,
    const at::Tensor& cu_seqlens,
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    const at::Tensor& conv_weight_tap_major,
    at::Tensor& conv_state,
    const c10::optional<at::Tensor>& has_initial_state,
    at::Tensor& initial_state,
    const at::Tensor& state_indices,
    double lower_bound,
    const c10::optional<at::Tensor>& v_conv_weight_tap_major,
    const c10::optional<at::Tensor>& out,
    const c10::optional<at::Tensor>& checkpoint_state,
    const c10::optional<at::Tensor>& checkpoint_cu_starts,
    const c10::optional<at::Tensor>& checkpoint_indices,
    int64_t checkpoint_every_n_tokens) {
#if !defined(DEEPKLOX_ENABLED_KERNELS_CAUSAL_CONV1D)
    TORCH_CHECK(false,
                "kda_prefill_with_conv: rebuild with DEEPKLOX_ENABLED_KERNELS "
                "including 'causal_conv1d'");
#else
    using FLASH_NAMESPACE::KdaPrefillBackend;
    constexpr const char* op = "kda_prefill_with_conv";
    const KdaPrefillBackend backend = FLASH_NAMESPACE::kda_prefill_backend();
    const FLASH_NAMESPACE::FlashKdaMode mode =
        backend == KdaPrefillBackend::kFlashKdaFused
            ? FLASH_NAMESPACE::FlashKdaMode::kFused
        : backend == KdaPrefillBackend::kFlashKdaDecomp
            ? FLASH_NAMESPACE::FlashKdaMode::kDecomp
            : FLASH_NAMESPACE::FlashKdaMode::kAuto;

    // Everything is validated before the first kernel writes conv_state or
    // initial_state, so a rejected call leaves both pools intact.
    TORCH_CHECK_VALUE(qkv.is_xpu(), op, ": qkv must be on XPU");
    const auto dev = qkv.device();
    const c10::DeviceGuard device_guard(dev);
    TORCH_CHECK_VALUE(is_xe3p_arch(dev.index()), op,
                      ": requires an Xe3P (CRI) device");
    TORCH_CHECK_VALUE(initial_state.dim() == 4 &&
                          initial_state.size(2) == initial_state.size(3),
                      op, ": initial_state must be [slots, H, D, D]");
    const int64_t H = initial_state.size(1), D = initial_state.size(3);
    const int64_t hd = H * D;
    TORCH_CHECK_VALUE(H >= 1, op, ": H must be >= 1, got ", H);
    TORCH_CHECK_VALUE(D >= 1 && D <= 256, op, ": D must be in [1, 256], got ",
                      D);
    // Both routes run causal_conv1d_varlen on the q, k and v segments, which
    // works on 32-channel blocks.
    TORCH_CHECK_VALUE(hd % 32 == 0, op,
                      ": H * D must be a multiple of 32, got ", H, " * ", D);
    TORCH_CHECK_VALUE(qkv.scalar_type() == at::kBFloat16 && qkv.dim() == 2 &&
                          qkv.size(1) == 3 * hd && qkv.stride(1) == 1 &&
                          qkv.stride(0) % 8 == 0,
                      op, ": qkv must be bfloat16 [T, 3 * H * D] = [",
                      qkv.size(0), ", ", 3 * hd,
                      "] with dense rows and a row stride that is a "
                      "multiple of 8");
    TORCH_CHECK_VALUE(reinterpret_cast<uintptr_t>(qkv.data_ptr()) % 64 == 0, op,
                      ": qkv must start 64-byte aligned");
    const int64_t T = qkv.size(0);
    TORCH_CHECK_VALUE(cu_seqlens.dim() == 1 && cu_seqlens.numel() >= 2 &&
                          cu_seqlens.scalar_type() == at::kInt,
                      op, ": cu_seqlens must be a 1-D int32 [B + 1] tensor");
    const int64_t B = cu_seqlens.numel() - 1;
    const bool want_checkpoints = checkpoint_state.has_value();
    TORCH_CHECK_VALUE(want_checkpoints == checkpoint_cu_starts.has_value() &&
                          want_checkpoints == checkpoint_indices.has_value(),
                      op, ": checkpoint_state, checkpoint_cu_starts and "
                      "checkpoint_indices go together");
    TORCH_CHECK_VALUE(want_checkpoints || checkpoint_every_n_tokens == 0, op,
                      ": checkpoint_every_n_tokens needs checkpoint_state");
    // The overlap checks below read checkpoint_state as [M, H, D, D] rows.
    TORCH_CHECK_VALUE(
        !want_checkpoints ||
            (checkpoint_state->dim() == 4 &&
             checkpoint_state->sizes().slice(1) == at::IntArrayRef({H, D, D}) &&
             checkpoint_state->scalar_type() == initial_state.scalar_type()),
        op,
        ": checkpoint_state must be [M, H, D, D] with initial_state's "
        "dtype");
    FLASH_NAMESPACE::FlashKdaCheckpoints checkpoints;
    if (want_checkpoints) {
        // flash_kda_xe3 validates the grid tensors (int32 only: narrowing
        // int64 would wrap out-of-range rows onto valid ones).
        checkpoints = FLASH_NAMESPACE::FlashKdaCheckpoints{
            *checkpoint_state, *checkpoint_cu_starts, *checkpoint_indices,
            checkpoint_every_n_tokens};
    }
    const auto bf16 = at::kBFloat16;
    const auto f32 = at::kFloat;
    TORCH_CHECK_VALUE(
        g.scalar_type() == bf16 && g.sizes() == at::IntArrayRef({T, H, D}) &&
            (beta.scalar_type() == bf16 || beta.scalar_type() == f32) &&
            beta.sizes() == at::IntArrayRef({T, H}) &&
            (initial_state.scalar_type() == f32 ||
             initial_state.scalar_type() == bf16) &&
            A_log.scalar_type() == f32 &&
            A_log.sizes() == at::IntArrayRef({H}) && A_log.is_contiguous() &&
            dt_bias.scalar_type() == f32 &&
            dt_bias.sizes() == at::IntArrayRef({H, D}) &&
            dt_bias.is_contiguous() &&
            conv_weight_tap_major.scalar_type() == bf16 &&
            conv_weight_tap_major.dim() == 2 &&
            conv_weight_tap_major.is_contiguous() &&
            conv_weight_tap_major.size(0) == 4 &&
            conv_weight_tap_major.size(1) >= 3 * hd &&
            conv_state.scalar_type() == bf16 && conv_state.dim() == 3 &&
            conv_state.size(1) == 3 && conv_state.size(2) >= 3 * hd &&
            (state_indices.scalar_type() == at::kInt ||
             state_indices.scalar_type() == at::kLong) &&
            state_indices.numel() == B &&
            (!has_initial_state.has_value() ||
             has_initial_state->numel() == B) &&
            (!v_conv_weight_tap_major.has_value() ||
             (v_conv_weight_tap_major->scalar_type() == bf16 &&
              v_conv_weight_tap_major->is_contiguous() &&
              v_conv_weight_tap_major->sizes() ==
                  at::IntArrayRef({4, hd}))) &&
            (!out.has_value() ||
             (out->scalar_type() == bf16 && out->is_contiguous() &&
              out->sizes() == at::IntArrayRef({T, H, D}))),
        op, ": inconsistent input shapes or dtypes");
    for (const at::Tensor* t :
         {&g, &beta, &cu_seqlens, &A_log, &dt_bias, &conv_weight_tap_major,
          static_cast<const at::Tensor*>(&conv_state),
          static_cast<const at::Tensor*>(&initial_state), &state_indices}) {
        TORCH_CHECK_VALUE(t->device() == dev, op,
                          ": all tensors must be on qkv's device");
    }
    for (const auto* t :
         {&has_initial_state, &v_conv_weight_tap_major, &out,
          &checkpoint_state, &checkpoint_cu_starts, &checkpoint_indices}) {
        TORCH_CHECK_VALUE(!t->has_value() || (*t)->device() == dev, op,
                          ": all tensors must be on qkv's device");
    }
    // Both routes hand the weights to causal_conv1d_varlen, which reads them
    // with block messages.
    TORCH_CHECK_VALUE(
        reinterpret_cast<uintptr_t>(conv_weight_tap_major.data_ptr()) % 64 ==
                0 &&
            (!v_conv_weight_tap_major.has_value() ||
             reinterpret_cast<uintptr_t>(v_conv_weight_tap_major->data_ptr()) %
                     64 ==
                 0),
        op,
        ": conv_weight_tap_major and v_conv_weight_tap_major must start "
        "64-byte aligned");
    // FlashKDA and kda_prefill index the recurrent pool with int32; check it
    // before either route writes a pool.
    TORCH_CHECK_VALUE(
        initial_state.size(0) <= std::numeric_limits<int32_t>::max(), op,
        ": initial_state may hold at most INT32_MAX slots, got ",
        initial_state.size(0));
    // Overlapping slots (e.g. an expanded pool) would make sequences write
    // each other's state.
    TORCH_CHECK_VALUE(slots_contiguous(initial_state), op,
                      ": initial_state slots must be contiguous [H, D, D] "
                      "and must not overlap");
    if (want_checkpoints) {
        TORCH_CHECK_VALUE(
            checkpoint_state->size(0) <=
                    std::numeric_limits<int32_t>::max() &&
                slots_contiguous(*checkpoint_state),
            op,
            ": checkpoint_state slots must be contiguous [H, D, D], must not "
            "overlap, and may hold at most INT32_MAX slots");
    }
    // The conv kernels read the old taps of a slot while writing its new ones,
    // and a tap row (padding included) must end before the next tap starts.
    TORCH_CHECK_VALUE(conv_state.stride(2) == 1 &&
                          conv_state.stride(1) >= conv_state.size(2) &&
                          (conv_state.size(0) <= 1 ||
                           conv_state.stride(0) >= 3 * conv_state.stride(1)),
                      op, ": conv_state taps and slots must not overlap");
    // causal_conv1d_varlen (every conv of the unfused route, the v conv of
    // the fused one) reads the pool with block messages: a 64-byte aligned
    // base and slot pitch, a 16-byte tap pitch and an int slot pitch. The q,
    // k and v channel offsets are multiples of 64 bytes (H * D % 32 == 0).
    TORCH_CHECK_VALUE(
        reinterpret_cast<uintptr_t>(conv_state.data_ptr()) % 64 == 0 &&
            conv_state.stride(0) % 32 == 0 && conv_state.stride(1) % 8 == 0 &&
            conv_state.stride(0) <= std::numeric_limits<int32_t>::max(),
        op, ": conv_state must start 64-byte aligned, with a slot stride that "
        "is a multiple of 32 elements and at most INT32_MAX and a tap stride "
        "that is a multiple of 8, got strides ", conv_state.strides());
    // The conv kernels narrow the tap stride to int and read the taps with
    // block-2D messages (24-bit byte pitch).
    TORCH_CHECK_VALUE(
        conv_state.stride(1) <=
            ((int64_t{1} << 24) - 1) / static_cast<int64_t>(sizeof(uint16_t)),
        op, ": conv_state tap pitch must be below 16 MiB, got a tap stride of ",
        conv_state.stride(1));
    // Inputs are read after the output and the pools are written (e.g. the
    // commit kernel rereads the raw q/k rows, a segmented launch reloads the
    // conv weights, and the unfused route zeroes out before the recurrence
    // reads g and beta). conv_state and initial_state may be interleaved
    // views of one cache page, so they are compared row by row.
    TORCH_CHECK_VALUE(!pools_overlap(conv_state, initial_state), op,
                      ": conv_state and initial_state must not overlap");
    {
        std::vector<const at::Tensor*> inputs = {
            &qkv, &g, &beta, &cu_seqlens, &A_log, &dt_bias,
            &conv_weight_tap_major, &state_indices};
        for (const auto* t : {&has_initial_state, &v_conv_weight_tap_major}) {
            if (t->has_value()) {
                inputs.push_back(&**t);
            }
        }
        if (want_checkpoints) {
            // FlashKDA reads the grid after the conv writes conv_state.
            inputs.push_back(&*checkpoint_cu_starts);
            inputs.push_back(&*checkpoint_indices);
        }
        if (want_checkpoints) {
            // Written in place while every input is read. As in kda_prefill,
            // checkpoint_state may be the recurrent-state pool itself (the
            // destination rows are then other slots than the batch's), and
            // conv_state may interleave with it row by row.
            for (const at::Tensor* t : inputs) {
                TORCH_CHECK_VALUE(!may_overlap(*checkpoint_state, *t), op,
                                  ": checkpoint_state must not overlap any "
                                  "input");
            }
            TORCH_CHECK_VALUE(!pools_overlap(conv_state, *checkpoint_state),
                              op,
                              ": checkpoint_state must not overlap conv_state");
            if (out.has_value()) {
                TORCH_CHECK_VALUE(!may_overlap(*checkpoint_state, *out), op,
                                  ": checkpoint_state must not overlap out");
            }
        }
        for (const at::Tensor* pool : {static_cast<const at::Tensor*>(
                                           &conv_state),
                                       static_cast<const at::Tensor*>(
                                           &initial_state)}) {
            for (const at::Tensor* t : inputs) {
                TORCH_CHECK_VALUE(!may_overlap(*pool, *t), op,
                                  ": conv_state and initial_state must not "
                                  "overlap any input");
            }
        }
        if (out.has_value()) {
            inputs.push_back(&conv_state);
            inputs.push_back(&initial_state);
            for (const at::Tensor* t : inputs) {
                TORCH_CHECK_VALUE(!may_overlap(*out, *t), op,
                                  ": out must not overlap any other tensor");
            }
        }
    }
    // The kernels take lower_bound as fp32. Outside [-5, 0) FlashKDA declines
    // it and kda_prefill's decay guard reads a flag back to the host, which
    // breaks graph capture.
    const float lb = static_cast<float>(lower_bound);
    TORCH_CHECK_VALUE(lb >= -5.0f && lb < 0.0f, op,
                      ": lower_bound must be in [-5, 0) as fp32, got ",
                      lower_bound);

    const at::Tensor cu = cu_seqlens.contiguous();
    const at::Tensor g_c = g.contiguous();
    // The fused route reads row-strided beta (a column slice of the
    // projection) in place; kda_prefill needs it contiguous.
    const at::Tensor beta_f = FLASH_NAMESPACE::beta_rows_readable(beta)
        ? beta : beta.contiguous();
    // Every kernel skips a slot outside its own pool. With int32 indices and
    // pools of one size they all skip the same sequences; otherwise mask the
    // slots outside either pool to -1 (the conv pad slot) first.
    const int64_t num_slots = std::min(initial_state.size(0),
                                       conv_state.size(0));
    const at::Tensor idx =
        state_indices.scalar_type() == at::kInt && state_indices.dim() == 1 &&
                state_indices.is_contiguous() &&
                initial_state.size(0) == conv_state.size(0)
            ? state_indices
            : kda_mask_state_indices(state_indices, num_slots);
    c10::optional<at::Tensor> hi;
    if (has_initial_state.has_value()) {
        hi = has_initial_state->reshape({-1}).to(at::kBool).contiguous();
    }
    auto& queue = c10::xpu::getCurrentXPUStream().queue();
    at::Tensor output = out.has_value() ? *out : at::Tensor();
    const auto output_for_check = [&]() -> const at::Tensor& {
        if (!output.defined()) {
            output = at::empty({T, H, D}, qkv.options());
        }
        return output;
    };

    const at::Tensor q_raw = qkv.narrow(1, 0, hd).view({T, H, D});
    const at::Tensor k_raw = qkv.narrow(1, hd, hd).view({T, H, D});
    const at::Tensor v_raw = qkv.narrow(1, 2 * hd, hd);
    FLASH_NAMESPACE::FlashKdaConvParams conv;
    conv.weight = conv_weight_tap_major.data_ptr();
    conv.w_stride = conv_weight_tap_major.size(1);
    conv.q_off = 0;
    conv.k_off = hd;
    conv.state = conv_state.data_ptr();
    conv.slot_stride = conv_state.stride(0);
    conv.tap_stride = conv_state.stride(1);
    conv.x_stride = qkv.stride(0);
    conv.has_init = hi.has_value() ? hi->data_ptr<bool>() : nullptr;
    conv.num_slots = conv_state.size(0);
    // The grid is checked here, before any conv kernel writes conv_state
    // (flash_kda_xe3 and kda_prefill check it again when they run).
    if (want_checkpoints) {
        try {
            FLASH_NAMESPACE::flash_kda_check_checkpoints(
                checkpoints, output_for_check(), q_raw, k_raw,
                v_raw.view({T, H, D}), g_c, beta_f, A_log, dt_bias, cu, idx,
                initial_state, B, H, D);
        } catch (const c10::Error& e) {
            TORCH_CHECK_VALUE(false, op, ": ", e.what_without_backtrace());
        }
    }

    at::Tensor v;
    bool fuse = conv_fuse_route(backend, T, B, H);
    if (fuse) {
        v = at::empty({T, H, D}, qkv.options());
        // The fused route must be decided before the v conv writes
        // conv_state below, so only check eligibility here; flash_kda_xe3
        // re-checks the same arguments when it runs.
        const std::string why = FLASH_NAMESPACE::flash_kda_decline_reason(
            queue, output_for_check(), q_raw, k_raw, v, g_c, beta_f,
            initial_state, dt_bias, lb, cu, idx, B, T, H, D, mode, &conv);
        // With the backend unset, whatever the fused route declines runs
        // unfused, checkpoints included (that route checks plain FlashKDA,
        // which stores them, below); a selected FlashKDA backend never falls
        // back.
        if (!why.empty()) {
            TORCH_CHECK_VALUE(!FLASH_NAMESPACE::is_flashkda_backend(backend),
                              op, ": flashkda declined: ", why);
            fuse = false;
            if (!out.has_value()) {
                // Only checked; kda_prefill allocates its own output.
                output = at::Tensor();
            }
        }
    }

    if (!fuse) {
        // kda_prefill needs a contiguous beta.
        const at::Tensor beta_c = beta_f.contiguous();
        const at::Tensor q = at::empty({T, H, D}, qkv.options());
        const at::Tensor k = at::empty({T, H, D}, qkv.options());
        v = v.defined() ? v : at::empty({T, H, D}, qkv.options());
        // kda_prefill stores checkpoints only through FlashKDA.
        if (FLASH_NAMESPACE::is_flashkda_backend(backend) || want_checkpoints) {
            // kda_prefill runs FlashKDA, which validates after the conv. It
            // hands FlashKDA fp32 beta logits, so check with those.
            const at::Tensor beta_f32 = beta_c.scalar_type() == at::kFloat
                ? beta_c
                : at::empty(beta_c.sizes(), beta_c.options().dtype(at::kFloat));
            const std::string why = FLASH_NAMESPACE::flash_kda_decline_reason(
                queue, output_for_check(), q, k, v, g_c, beta_f32,
                initial_state, dt_bias, lb, cu, idx, B, T, H, D, mode);
            TORCH_CHECK_VALUE(why.empty(), op, ": flashkda declined: ", why);
        }
        if (T > 0) {
            FLASH_NAMESPACE::causal_conv1d_varlen_fwd(
                {qkv.narrow(1, 0, hd), qkv.narrow(1, hd, hd), v_raw},
                {q.view({T, hd}), k.view({T, hd}), v.view({T, hd})},
                conv_weight_tap_major.size(1) == 3 * hd
                    ? conv_weight_tap_major
                    : conv_weight_tap_major.narrow(1, 0, 3 * hd).contiguous(),
                c10::nullopt,
                conv_state.size(2) == 3 * hd
                    ? conv_state : conv_state.narrow(2, 0, 3 * hd),
                cu, idx, hi, T, /*silu=*/true, /*pad_slot_id=*/-1);
        }
        return std::get<0>(::kda_prefill(
            q, k, v, g_c, beta_c, cu, A_log, dt_bias, lower_bound,
            c10::nullopt, initial_state, idx, /*use_qk_l2norm=*/true,
            output.defined() ? c10::optional<at::Tensor>(output)
                             : c10::nullopt,
            want_checkpoints
                ? c10::optional<at::Tensor>(*checkpoint_state)
                : c10::nullopt,
            want_checkpoints
                ? c10::optional<at::Tensor>(*checkpoint_cu_starts)
                : c10::nullopt,
            want_checkpoints
                ? c10::optional<at::Tensor>(*checkpoint_indices)
                : c10::nullopt,
            checkpoint_every_n_tokens));
    }

    if (T > 0) {
        FLASH_NAMESPACE::causal_conv1d_varlen_fwd(
            {v_raw}, {v.view({T, hd})},
            v_conv_weight_tap_major.has_value()
                ? *v_conv_weight_tap_major
                : conv_weight_tap_major.narrow(1, 2 * hd, hd).contiguous(),
            c10::nullopt, conv_state.narrow(2, 2 * hd, hd), cu, idx, hi, T,
            /*silu=*/true, /*pad_slot_id=*/-1);
    }
    // The fused route was already probed above; running it is a hard
    // contract, so reject here (a non-strict return would skip the kernels
    // and still commit conv_state).
    FLASH_NAMESPACE::flash_kda_xe3(
        queue, output, q_raw, k_raw, v, g_c, beta_f, initial_state, A_log,
        dt_bias, lb, cu, idx, B, T, H, D, mode, /*strict=*/true,
        want_checkpoints ? &checkpoints : nullptr, &conv);
    deepklox::nd_launch_1d<KdaConvStateCommitKernel>(
        queue, static_cast<size_t>(B * 2 * hd),
        KdaConvStateCommit{
            reinterpret_cast<const uint16_t*>(q_raw.data_ptr()),
            reinterpret_cast<const uint16_t*>(k_raw.data_ptr()),
            reinterpret_cast<uint16_t*>(conv_state.data_ptr()),
            cu.data_ptr<int>(), idx.data_ptr<int>(), conv.has_init,
            B * 2 * hd, hd, conv_state.stride(0), conv_state.stride(1),
            qkv.stride(0), num_slots});
    return output;
#endif
}
