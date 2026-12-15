/******************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 ******************************************************************************/
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>

#include "kda_backend.h"
#include "kda_interface.h"
#include "../register_policy.h"
#include "../sycl_launch.h"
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
    const bf16* beta_ptr;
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

            const float beta_logit = static_cast<float>(
                beta_ptr[static_cast<int64_t>(token) * heads + head]);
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
    const auto* beta_ptr = reinterpret_cast<const bf16*>(beta.data_ptr());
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
            state_source.stride(0)});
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

class KdaIndexToInt32Kernel;

// int64 -> int32 slot index; values outside int32 become -1 (skipped).
struct KdaIndexToInt32 {
    const int64_t* __restrict src;
    int32_t* __restrict dst;
    int64_t n;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            DEEPKLOX_GRF_PROP(128)};
    }

    void operator()(sycl::nd_item<1> item) const {
        const int64_t i = static_cast<int64_t>(item.get_global_id(0));
        if (i >= n) {
            return;
        }
        const int64_t value = src[i];
        dst[i] = value >= std::numeric_limits<int32_t>::min() &&
                value <= std::numeric_limits<int32_t>::max()
            ? static_cast<int32_t>(value)
            : -1;
    }
};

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
    const at::Tensor src = x.contiguous();
    at::Tensor dst = at::empty(src.sizes(), src.options().dtype(at::kInt));
    const int64_t n = src.numel();
    if (n > 0) {
        const c10::DeviceGuard device_guard(x.device());
        deepklox::nd_launch_1d<KdaIndexToInt32Kernel>(
            c10::xpu::getCurrentXPUStream().queue(), static_cast<size_t>(n),
            KdaIndexToInt32{src.data_ptr<int64_t>(), dst.data_ptr<int32_t>(), n});
    }
    return dst;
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

    auto work_state = at::empty(
        {batches, heads, head_dim, head_dim}, q.options().dtype(state_type));
    auto source = has_initial_state ? *initial_state : work_state;
    constexpr int64_t kExactPrefillWorkThreshold = 4096;
    const bool force_fast_prefill =
        std::getenv("DEEPKLOX_KDA_FORCE_FAST_PREFILL") != nullptr ||
        FLASH_NAMESPACE::is_flashkda_backend(
            FLASH_NAMESPACE::kda_prefill_backend());
    const bool use_exact_fp32_prefill =
        !want_checkpoints && !force_fast_prefill && state_type == at::kFloat &&
        static_cast<int64_t>(total_tokens) * heads <=
            kExactPrefillWorkThreshold;
    TORCH_CHECK(!(want_checkpoints || FLASH_NAMESPACE::is_flashkda_backend(
                    FLASH_NAMESPACE::kda_prefill_backend())) ||
                    head_dim == 128,
                "flashkda unavailable: needs head dim 128");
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
            fast_state = source;
            fast_indices = indices;
        } else {
            fast_state = work_state;
            if (has_initial_state) {
                fast_state.copy_(source);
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
    // TODO: generic recurrent path (head_dim != 128 or small fp32 prefill).
    // Use empty_like once the kernel also zeroes the padding tokens past
    // cu_seqlens[B] (it already writes every token inside the sequences,
    // including those of invalid slots).
    auto output = at::zeros_like(q);
    const float scale_value = scale.has_value()
        ? static_cast<float>(*scale) : 1.0f / std::sqrt(static_cast<float>(head_dim));
    TORCH_CHECK(source.size(0) <= std::numeric_limits<int32_t>::max(),
                "kda_prefill: state pool size exceeds int32 range");
    auto beta_bf16 = beta.scalar_type() == at::kBFloat16
        ? beta : beta.to(at::kBFloat16);
    dispatch_state_type<true>(
        q, k, v, g, beta_bf16, A_log, dt_bias, output, work_state, source, indices,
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
    auto beta_bf16 = beta.scalar_type() == at::kBFloat16
        ? beta : beta.to(at::kBFloat16);
    dispatch_state_type<false>(
        q, k, v, g, beta_bf16, A_log, dt_bias, output, state, state,
        idx_i32, empty_i32, batches, heads, head_dim, static_cast<int>(state.size(0)), batches,
        lower_bound.has_value() ? static_cast<float>(*lower_bound) : 0.0f,
        lower_bound.has_value(), scale_value, use_qk_l2norm, true, true);
    return output;
}
