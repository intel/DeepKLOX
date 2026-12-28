/******************************************************************************
 * Copyright (c) 2026, Intel Corporation.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Xe3p backend of the plain decode step of causal_conv1d_update in
 * csrc/gdn/common/gdn_conv.cpp: the ATen adapter over causal_conv1d_update_launch
 * in csrc/gdn/kernels/gdn_attention/xe35_causal_conv1d_update_kernels.hpp. See
 * gdn_conv_xe3.h for what it covers and what falls back.
 ******************************************************************************/

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <string>

#include <sycl/sycl.hpp>
#include <torch/all.h>

#include "cutlass/bfloat16.h"

#include "causal_conv1d/causal_conv1d_instances.h"
#include "gdn_conv_xe3.h"
#include "gdn/gdn_host_checks.h"
#include "../common/gdn_seq_offsets.h"
#include "gdn_instances_xe3.h"
#include "gdn/kernels/gdn_attention/xe35_causal_conv1d_update_kernels.hpp"
#include "gdn/kernels/gdn_attention/xe35_causal_conv1d_mtp_kernels.hpp"
#include "gdn/kernels/gdn_attention/xe35_chunk_causal_conv1d_kernels.hpp"

namespace FLASH_NAMESPACE::gdn_xe3 {

namespace {

using T = cutlass::bfloat16_t;

// The launcher's block2D rules (conv_block2d_layout_ok): 32-channel blocks, a
// 16-byte tap stride and a 64-byte slot stride.
constexpr int kChanPerBlock = deepklox::gdn::detail::kConvChanPerBlock;
constexpr int64_t kElemsPer16B = 16 / sizeof(T);

// Plain bf16 decode runs the shared conv1d update (its single-token kernel)
// instead of the plain kernel here from kSharedUpdateMinBatch on, or from the
// single-token kernel's own batch floor on once batch * dim reaches
// kSharedUpdateMinElems (the crossover of the two kernels).
constexpr int64_t kSharedUpdateMinBatch = 32;
constexpr int64_t kSharedUpdateMinWideBatch =
    deepklox::causal_conv1d::detail::kSingleTokenUpdateMinBatch;
constexpr int64_t kSharedUpdateMinWideDim = 4608;
constexpr int64_t kSharedUpdateMinElems =
    kSharedUpdateMinWideBatch * kSharedUpdateMinWideDim;

// Batch from which split decode stays on the MTP kernel: bf16 state only at
// width 2, FP32 state at every width (one batch later from width 4 on). FP32
// state below width 4 also stays there once batch * dim passes
// kSplitMtpMaxFp32Elems.
constexpr int64_t kSplitMtpMinBatch = 8;
constexpr int64_t kSplitMtpMinBatchFp32Wide = kSplitMtpMinBatch + 1;
constexpr int64_t kSplitMtpMaxFp32Elems = 32768;

bool split_on_shared_update(bool fp32_state, int64_t width, int64_t batch, int64_t dim) {
  if (fp32_state) {
    if (width >= 4) return batch < kSplitMtpMinBatchFp32Wide;
    return batch < kSplitMtpMinBatch && batch * dim <= kSplitMtpMaxFp32Elems;
  }
  return width != 2 || batch < kSplitMtpMinBatch;
}

bool use_shared_update(int64_t batch, int64_t dim) {
  return batch >= kSharedUpdateMinBatch ||
         (batch >= kSharedUpdateMinWideBatch &&
          batch * dim >= kSharedUpdateMinElems);
}

bool fits_int(int64_t v) {
  return v >= 0 && v <= std::numeric_limits<int>::max();
}

// The pool's slot count for ConvState::num_slots, clamped to int.
int pool_slots(const at::Tensor& state) {
  return static_cast<int>(std::min<int64_t>(state.size(0), std::numeric_limits<int>::max()));
}

/* The kernels read the weight tap-major, [W, dim], each channel's taps in one
 * lane for cute::conv1d_dw; vLLM keeps [dim, W]. A caller that prepacks it
 * once (prepack_causal_conv1d_weight) passes weight_tap_major; otherwise it is
 * transposed per call, W * dim elements. */
at::Tensor tap_major_weight(const at::Tensor& weight,
                            const std::optional<at::Tensor>& weight_tap_major) {
  return weight_tap_major.has_value() ? weight_tap_major.value()
                                      : weight.t().contiguous();
}

/* The shared shape rules of both modes: the kernels describe the conv channels as
 * 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim in 32-channel blocks
 * that never straddle q/k/v. */
bool conv_heads_ok(int64_t num_q_heads, int64_t num_k_heads, int64_t num_v_heads,
                   int64_t head_q_dim, int64_t head_k_dim, int64_t head_v_dim) {
  if (num_k_heads <= 0 || num_q_heads != num_k_heads || head_q_dim != head_k_dim ||
      num_v_heads % num_k_heads != 0) {
    return false;
  }
  const int64_t v_dim = (num_v_heads / num_k_heads) * head_v_dim;
  return head_k_dim % kChanPerBlock == 0 && v_dim % kChanPerBlock == 0;
}

/* [pool, dim, taps] in DeepKlox terms is the kernels' [slot, tap, channel] with
 * the last two strides swapped. The 16 B tap pitch and 64 B slot pitch are
 * counted in the pool's own element size (a bf16 or a float32 pool). */
bool conv_state_ok(const at::Tensor& conv_state) {
  const int64_t stride_slot = conv_state.stride(0);
  const int64_t stride_chan = conv_state.stride(1);
  const int64_t stride_tap = conv_state.stride(2);
  const int64_t elems_per_16b = 16 / conv_state.element_size();
  const int64_t elems_per_64b = 64 / conv_state.element_size();
  return stride_chan == 1 && stride_tap % elems_per_16b == 0 &&
         stride_slot % elems_per_64b == 0 && fits_int(stride_tap) &&
         fits_int(stride_slot);
}

/* DEEPKLOX_GDN_VALIDATE=1: check the offsets of a packed batch that comes
 * without query_start_loc_cpu from a host copy (one stream sync per call).
 * Read per call so tests can toggle it. */
bool validate_enabled() {
  const char* v = std::getenv("DEEPKLOX_GDN_VALIDATE");
  return v != nullptr && v[0] != '\0' && std::string(v) != "0";
}

/* query_start_loc must span x: start at 0, end at total_tokens and never
 * decrease, or the launcher indexes outside the packed input and output. A
 * single sequence spans x under the op's contract. A packed batch is checked
 * from the host copy when the caller passed one; otherwise the offsets are
 * trusted, since reading the device tensor back blocks the host and breaks XPU
 * graph capture, unless DEEPKLOX_GDN_VALIDATE=1 asks for that read. */
bool packed_bounds_ok(const at::Tensor& query_start_loc,
                      const HostSeqOffsets& host_offsets,
                      int64_t total_tokens) {
  const int64_t num_seqs = query_start_loc.size(0) - 1;
  if (num_seqs == 1 || host_offsets.from_host) {
    return host_offsets.bounds_ok;
  }
  if (!validate_enabled()) {
    return true;
  }
  const auto host = query_start_loc.to(at::kCPU, at::kLong);
  return summarize_seq_offsets(host.const_data_ptr<int64_t>(), num_seqs,
                               total_tokens, /*chunk_size=*/1)
      .bounds_ok;
}

} // namespace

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
    bool is_varlen) {
  if (apply_qkv_split || apply_l2norm || is_spec || is_varlen || num_tokens != 1) {
    return false;
  }
  // bf16 is the only activation dtype the kernel instantiates.
  if (x.scalar_type() != at::kBFloat16) {
    return false;
  }
  const int64_t width = weight.size(1);
  if (width < 2 || width > deepklox::gdn::kMaxConvWidth) {
    return false;
  }
  return conv_heads_ok(num_q_heads, num_k_heads, num_v_heads, head_q_dim,
                       head_k_dim, head_v_dim) &&
         conv_state_ok(conv_state) && fits_int(x.size(0));
}

bool can_run_causal_conv1d_update_mtp(
    const at::Tensor& x, const at::Tensor& state, const at::Tensor& weight,
    int64_t nq, int64_t nk, int64_t nv, int64_t dq, int64_t dk, int64_t dv,
    int num_tokens, bool is_spec, bool is_varlen) {
  auto head_ok = [](int64_t d) { return d == 32 || d == 64 || d == 128 || d == 256; };
  if (x.scalar_type() != at::kBFloat16 ||
      (state.scalar_type() != at::kBFloat16 && state.scalar_type() != at::kFloat) ||
      (!is_spec && (is_varlen || num_tokens != 1)) ||
      !conv_heads_ok(nq, nk, nv, dq, dk, dv) || !head_ok(dq) || !head_ok(dv) ||
      weight.size(1) < 2 || weight.size(1) > 8 ||
      !fits_int(nq) || !fits_int(nk) || !fits_int(nv) ||
      x.size(-1)*state.element_size() > ((int64_t(1)<<24)-1) ||
      state.stride(1) != 1 || !fits_int(state.stride(2)) ||
      !fits_int(x.numel() / x.size(-1)) || !fits_int(state.size(0)) ||
      !fits_int(state.size(2))) return false;
  const int64_t bytes = state.element_size();
  return state.stride(2)*bytes % 16 == 0 && state.stride(0)*bytes % 64 == 0;
}

void causal_conv1d_update_mtp(
    sycl::queue& queue, at::Tensor& q, at::Tensor& k, at::Tensor& v,
    const at::Tensor& x, at::Tensor& state, const at::Tensor& weight,
    const std::optional<at::Tensor>& weight_tap_major,
    const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& state_indices,
    const std::optional<at::Tensor>& accepted,
    const std::optional<at::Tensor>& starts,
    int64_t nq, int64_t nk, int64_t nv, int64_t dq, int64_t dk, int64_t dv,
    bool silu, bool split, bool norm, double eps) {
  TORCH_CHECK(!starts || fits_int(starts->numel()-1),
              "causal_conv1d_update: batch size exceeds launcher integer range");
  if (x.numel() == 0) return;
  TORCH_CHECK(!x.is_alias_of(state),
              "causal_conv1d_update: x and conv_state must use separate storage");
  TORCH_CHECK(state.device() == x.device(),
              "causal_conv1d_update: x and conv_state must be on the same device");
  const at::Tensor wt = tap_major_weight(weight, weight_tap_major);
  // Single-token decode without normalization runs the shared Conv1D update:
  // plain FP32-state decode always, split decode (q, k, v as its three y
  // segments) where split_on_shared_update() allows it and the shared update
  // accepts the layout.
  const bool decode = !accepted && !starts && !norm && x.numel() / x.size(-1) == x.size(0) &&
                      fits_int(state.stride(0));
  const bool fp32_state = state.scalar_type() == at::kFloat;
  const bool fp32_plain = decode && fp32_state && !split;
  // Overlapping state slots go on to the MTP launcher, which rejects them.
  const bool split_shared = decode && split &&
                            fits_int(x.size(0)) && fits_int(x.size(-1)) &&
                            split_on_shared_update(fp32_state, weight.size(1), x.size(0), x.size(-1)) &&
                            state.stride(0) >= state.size(2) * state.stride(2) &&
                            x.is_contiguous() && q.is_contiguous() && k.is_contiguous() &&
                            v.is_contiguous();
  auto shared_args = [&](auto tag) {
    using TS = decltype(tag);
    namespace cc = deepklox::causal_conv1d;
    cc::CausalConv1dUpdateArguments<T, TS> a;
    a.batch_size = gdn_dim_i32(x.size(0), "x.size(0)");
    a.dim = gdn_dim_i32(x.size(-1), "x.size(-1)");
    a.width = gdn_dim_i32(weight.size(1), "weight.size(1)");
    a.x = cc::SegmentList<const T>::single(static_cast<const T*>(x.data_ptr()), a.dim, a.dim);
    if (split) {
      const int64_t cq = nq * dq, ck = nk * dk, cv = nv * dv;
      const int q_cols = gdn_dim_i32(cq, "nq * dq");
      const int k_cols = gdn_dim_i32(ck, "nk * dk");
      const int v_cols = gdn_dim_i32(cv, "nv * dv");
      a.y.seg[0] = {static_cast<T*>(q.data_ptr()), q_cols, q_cols};
      a.y.seg[1] = {static_cast<T*>(k.data_ptr()), k_cols, k_cols};
      a.y.seg[2] = {static_cast<T*>(v.data_ptr()), v_cols, v_cols};
      a.y.count = 3;
    } else {
      a.y = cc::SegmentList<T>::single(static_cast<T*>(q.data_ptr()), a.dim, a.dim);
    }
    a.weight_tap_major = static_cast<const T*>(wt.data_ptr());
    a.bias = bias ? static_cast<const T*>(bias->data_ptr()) : nullptr;
    a.activation = silu ? cc::Activation::silu : cc::Activation::none;
    a.conv_state = {static_cast<TS*>(state.data_ptr()),
                    gdn_dim_i32(state.stride(0), "conv_state.stride(0)"),
                    gdn_dim_i32(state.stride(2), "conv_state.stride(2)")};
    a.conv_state.num_slots = pool_slots(state);
    a.conv_state_indices = state_indices ? state_indices->data_ptr<int>() : nullptr;
    // A conv_state_indices entry of -1 marks a padded sequence, as in the MTP
    // path below and the standalone adapter.
    a.pad_slot_id = -1;
    return a;
  };
  if (fp32_plain) {
    TORCH_CHECK(fits_int(x.size(0)) && fits_int(x.size(-1)) && fits_int(weight.size(1)),
                "causal_conv1d_update: batch, dim or width exceeds int32 range");
    const auto a = shared_args(float{});
    TORCH_CHECK((deepklox::causal_conv1d::causal_conv1d_update<T, float>(queue, a) ==
                 cutlass::Status::kSuccess),
                "causal_conv1d_update: invalid FP32 plain decode launcher arguments");
    return;
  }
  if (split_shared) {
    // kErrorInvalidProblem is returned before any launch; MTP takes the call.
    namespace cc = deepklox::causal_conv1d;
    const auto st = fp32_state ? cc::causal_conv1d_update<T, float>(queue, shared_args(float{}))
                               : cc::causal_conv1d_update<T, T>(queue, shared_args(T{}));
    if (st == cutlass::Status::kSuccess) return;
    TORCH_CHECK(st == cutlass::Status::kErrorInvalidProblem,
                "causal_conv1d_update: split decode launch failed");
  }
  auto run = [&](auto tag) {
    using TS = decltype(tag);
    deepklox::gdn::GDNConvMTPArguments<T, TS> a;
    a.batch_size = gdn_dim_i32(starts ? starts->numel()-1 : x.size(0), "batch_size");
    a.total_tokens = gdn_dim_i32(x.numel()/x.size(-1), "total_tokens");
    a.tokens_per_sequence =
        starts ? 0 : x.dim() == 3 ? gdn_dim_i32(x.size(1), "x.size(1)") : 1;
    a.num_q_heads = nq; a.num_k_heads = nk; a.num_v_heads = nv;
    a.head_q_dim = dq; a.head_k_dim = dk; a.head_v_dim = dv;
    a.width = gdn_dim_i32(weight.size(1), "weight.size(1)");
    a.state_columns = gdn_dim_i32(state.size(2), "state.size(2)");
    a.pool_slots = gdn_dim_i32(state.size(0), "state.size(0)");
    // int64 fields: the launcher bounds the tap stride and indexes slots in int64.
    a.stride_slot = state.stride(0);
    a.stride_tap = state.stride(2);
    a.x = static_cast<const T*>(x.data_ptr());
    a.weight_tap_major = static_cast<const T*>(wt.data_ptr());
    a.bias = bias ? static_cast<const T*>(bias->data_ptr()) : nullptr;
    a.state = static_cast<TS*>(state.data_ptr());
    a.y = static_cast<T*>(q.data_ptr());
    a.q = static_cast<T*>(q.data_ptr());
    a.k = static_cast<T*>(k.data_ptr());
    a.v = static_cast<T*>(v.data_ptr());
    a.state_indices = state_indices ? state_indices->data_ptr<int>() : nullptr;
    a.num_accepted_tokens = accepted ? accepted->data_ptr<int>() : nullptr;
    a.query_start_loc = starts ? starts->data_ptr<int>() : nullptr;
    a.silu = silu; a.apply_qkv_split = split; a.apply_l2norm = norm;
    a.l2norm_eps = float(eps);
    TORCH_CHECK((FLASH_NAMESPACE::gdn_xe3::causal_conv1d_mtp_launch<T, TS>(queue, a) ==
                 cutlass::Status::kSuccess),
                "causal_conv1d_update on Xe3p supports aligned nonoverlapping "
                "state slots and valid state capacity; invalid launcher arguments");
  };
  if (state.scalar_type() == at::kFloat) run(float{});
  else run(T{});
}

void causal_conv1d_update_plain(
    sycl::queue& queue,
    at::Tensor& y,
    const at::Tensor& x,
    at::Tensor& conv_state,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& weight_tap_major_in,
    const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& conv_state_indices,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    bool use_silu) {
  const at::Tensor weight_tap_major = tap_major_weight(weight, weight_tap_major_in);

  // A batch use_shared_update picks goes to the shared conv1d update when its
  // single-token kernel takes it; anything it does not take stays here.
  if (use_shared_update(x.size(0), x.size(-1))) {
    namespace cc = deepklox::causal_conv1d;
    cc::CausalConv1dUpdateArguments<T, T> a;
    a.batch_size = gdn_dim_i32(x.size(0), "x.size(0)");
    a.dim = gdn_dim_i32(x.size(-1), "x.size(-1)");
    a.width = gdn_dim_i32(weight.size(1), "weight.size(1)");
    a.x = cc::SegmentList<const T>::single(static_cast<const T*>(x.data_ptr()), a.dim, a.dim);
    a.y = cc::SegmentList<T>::single(static_cast<T*>(y.data_ptr()), a.dim, a.dim);
    a.weight_tap_major = static_cast<const T*>(weight_tap_major.data_ptr());
    a.bias = bias.has_value() ? static_cast<const T*>(bias->data_ptr()) : nullptr;
    a.activation = use_silu ? cc::Activation::silu : cc::Activation::none;
    a.conv_state = {static_cast<T*>(conv_state.data_ptr()),
                    gdn_dim_i32(conv_state.stride(0), "conv_state.stride(0)"),
                    gdn_dim_i32(conv_state.stride(2), "conv_state.stride(2)")};
    a.conv_state.num_slots = pool_slots(conv_state);
    a.conv_state_indices = conv_state_indices.has_value()
        ? conv_state_indices->data_ptr<int>() : nullptr;
    a.pad_slot_id = -1;
    if (cc::detail::single_token_fits(a) &&
        cc::causal_conv1d_validate(a) == cutlass::Status::kSuccess) {
      TORCH_CHECK((cc::causal_conv1d_update<T, T>(queue, a) == cutlass::Status::kSuccess),
                  "causal_conv1d_update: invalid shared decode launcher arguments");
      return;
    }
  }

  deepklox::gdn::GDNConvUpdateArguments args{};
  args.batch_size = gdn_dim_i32(x.size(0), "x.size(0)");
  args.num_k_heads = gdn_dim_i32(num_k_heads, "num_k_heads");
  args.num_v_heads = gdn_dim_i32(num_v_heads, "num_v_heads");
  args.head_k_dim = gdn_dim_i32(head_k_dim, "head_k_dim");
  args.head_v_dim = gdn_dim_i32(head_v_dim, "head_v_dim");
  args.conv_width = gdn_dim_i32(weight.size(1), "weight.size(1)");

  args.x = x.data_ptr();
  args.conv_weight = weight.data_ptr();
  args.conv_weight_tap_major = weight_tap_major.data_ptr();
  args.conv_bias = bias.has_value() ? bias.value().data_ptr() : nullptr;
  // nullptr: sequence i owns slot i, as in the generic kernel.
  args.conv_state_indices = conv_state_indices.has_value()
      ? conv_state_indices.value().data_ptr<int>() : nullptr;

  args.conv_state = conv_state.data_ptr();
  args.conv_state_stride_slot = gdn_dim_i32(conv_state.stride(0), "conv_state.stride(0)");
  args.conv_state_stride_tap = gdn_dim_i32(conv_state.stride(2), "conv_state.stride(2)");
  args.conv_state_stride_chan = gdn_dim_i32(conv_state.stride(1), "conv_state.stride(1)");

  args.y = y.data_ptr();
  args.activation = use_silu ? deepklox::gdn::ConvAct::silu : deepklox::gdn::ConvAct::none;
  args.pad_slot_id = -1;

  const auto status = deepklox::gdn::causal_conv1d_update_launch<T>(queue, args);
  TORCH_CHECK(
      status == cutlass::Status::kSuccess,
      "Xe3p causal_conv1d_update rejected a shape can_run_causal_conv1d_update_plain "
      "accepted; the two predicates have drifted");
}

bool can_run_causal_conv1d_fn(
    const at::Tensor& x,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& conv_states,
    const at::Tensor& query_start_loc,
    const HostSeqOffsets& host_offsets,
    int64_t num_q_heads,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_q_dim,
    int64_t head_k_dim,
    int64_t head_v_dim,
    bool apply_qkv_split,
    bool apply_l2norm,
    double l2norm_eps) {
  // bf16 activations; the pool in bf16 or, as the update takes it, float32.
  if (!apply_qkv_split || !conv_states.has_value() ||
      x.scalar_type() != at::kBFloat16 ||
      (conv_states->scalar_type() != at::kBFloat16 &&
       conv_states->scalar_type() != at::kFloat)) {
    return false;
  }
  const int64_t width = weight.size(1);
  if (width < 2 || width > deepklox::gdn::kMaxConvWidth || !weight.is_contiguous() ||
      (bias.has_value() && !bias.value().is_contiguous())) {
    return false;
  }
  if (!conv_heads_ok(num_q_heads, num_k_heads, num_v_heads, head_q_dim,
                     head_k_dim, head_v_dim) ||
      !conv_state_ok(conv_states.value()) ||
      !deepklox::causal_conv1d::detail::aligned64(conv_states->data_ptr())) {
    // Both kernels read the pool through block2D, which needs a 64 B base.
    return false;
  }
  if (apply_l2norm) {
    /* The fused-norm kernel does not support width 8 (test_gdn_aux.py checks
     * the rejection); the native kernel serves it. */
    if (width == 8) {
      return false;
    }
    if (!fits_int((num_v_heads / num_k_heads) * head_v_dim) ||
        !fits_int(head_k_dim)) {
      return false;
    }
    const int v_dim = static_cast<int>((num_v_heads / num_k_heads) * head_v_dim);
    if (static_cast<float>(l2norm_eps) != deepklox::gdn::detail::eps ||
        !deepklox::gdn::detail::conv_fused_norm_ok(static_cast<int>(head_k_dim), v_dim)) {
      return false;
    }
  }
  /* x is logical [dim, T]; block2D reads it as [T, pitch] rows, channels
   * stride-1, with a 16 B pitch and a 64 B base. */
  const int64_t pitch = x.size(1) > 1 ? x.stride(1) : x.size(0);
  const int64_t total_tokens = x.size(1);
  if (total_tokens <= 0 || x.stride(0) != 1 || pitch < x.size(0) ||
      pitch % kElemsPer16B != 0 || !fits_int(pitch) || !fits_int(total_tokens) ||
      reinterpret_cast<uintptr_t>(x.data_ptr()) % 64 != 0) {
    return false;
  }
  if (!fits_int(query_start_loc.numel() - 1) || !fits_int(num_k_heads)) {
    return false;
  }
  // The tiled kernel, which also serves calls the standalone conv1d declines.
  deepklox::gdn::GDNConvArguments grid{};
  grid.packed_outputs = true;
  grid.total_seqlen = gdn_dim_i32(total_tokens, "x.size(1)");
  grid.batch_size = gdn_dim_i32(query_start_loc.numel() - 1, "query_start_loc.numel() - 1");
  grid.num_k_heads = gdn_dim_i32(num_k_heads, "num_k_heads");
  grid.fuse_l2norm = apply_l2norm;
  return deepklox::gdn::detail::conv_grid_fits_int(grid) &&
         packed_bounds_ok(query_start_loc, host_offsets, total_tokens);
}

namespace {

/* Without the fused norm, causal_conv1d_fn runs the standalone forward, with
 * q, k and v as its three output segments. A missing has_initial_state reads
 * every slot's history, as the GDN kernels do. Returns false when the forward
 * declines the arguments (a weight or bias not 64 B-aligned, or more rows than
 * one block2D surface holds); the caller then runs the GDN kernel. With
 * mixed_ba set, the same launch also fills ba (see causal_conv1d_fn). */
template <class TS>
bool causal_conv1d_fwd_split(
    sycl::queue& queue,
    at::Tensor& q,
    at::Tensor& k,
    at::Tensor& v,
    const at::Tensor& x,
    const at::Tensor& weight_tap_major,
    int width,
    const std::optional<at::Tensor>& bias,
    at::Tensor& conv_states,
    const std::optional<at::Tensor>& cache_indices,
    const std::optional<at::Tensor>& has_initial_state,
    const at::Tensor& query_start_loc,
    bool use_silu,
    const std::optional<at::Tensor>& mixed_ba,
    const std::optional<at::Tensor>& ba) {
  namespace cc = deepklox::causal_conv1d;
  const int total_tokens = gdn_dim_i32(x.size(1), "x.size(1)");
  cc::CausalConv1dFwdArguments<T, TS> a;
  a.batch_size = gdn_dim_i32(query_start_loc.size(0) - 1, "query_start_loc.size(0) - 1");
  a.total_tokens = total_tokens;
  a.dim = gdn_dim_i32(x.size(0), "x.size(0)");
  a.width = width;
  a.x = cc::SegmentList<const T>::single(
      static_cast<const T*>(x.data_ptr()), a.dim,
      gdn_dim_i32(total_tokens > 1 ? x.stride(1) : x.size(0), "x row pitch"));
  // q, k, v are [total_tokens, heads, head_dim]: one segment each.
  int count = 0;
  for (at::Tensor* out : {&q, &k, &v}) {
    a.y.seg[count++] = {static_cast<T*>(out->data_ptr()),
                        gdn_dim_i32(out->size(1) * out->size(2), "q/k/v row width"),
                        gdn_dim_i32(out->stride(0), "q/k/v stride(0)")};
  }
  a.y.count = count;
  a.weight_tap_major = static_cast<const T*>(weight_tap_major.data_ptr());
  a.bias = bias.has_value() ? static_cast<const T*>(bias->data_ptr()) : nullptr;
  a.activation = use_silu ? cc::Activation::silu : cc::Activation::none;
  a.conv_states = {static_cast<TS*>(conv_states.data_ptr()),
                   gdn_dim_i32(conv_states.stride(0), "conv_states.stride(0)"),
                   gdn_dim_i32(conv_states.stride(2), "conv_states.stride(2)")};
  a.query_start_loc = query_start_loc.data_ptr<int>();
  a.cache_indices =
      cache_indices.has_value() ? cache_indices->data_ptr<int>() : nullptr;
  a.has_initial_state =
      has_initial_state.has_value() ? has_initial_state->data_ptr<bool>() : nullptr;
  a.has_initial_state_default = true;
  a.pad_slot_id = -1;
  namespace inst = FLASH_NAMESPACE::causal_conv1d_xe3;
  const bool aligned = cc::detail::y_aligned64(a.y);
  cutlass::Status status;
  if (mixed_ba.has_value()) {
    // Only built for the 64 B-aligned q/k/v workspace with_conv allocates.
    if (!aligned) return false;
    cc::GateCopy<T> g;
    g.src = static_cast<const T*>(mixed_ba->data_ptr());
    g.dst = ba->data_ptr<float>();
    g.row_elems = mixed_ba->stride(0);
    g.heads = static_cast<int>(ba->size(2));
    status = inst::causal_conv1d_fwd_launch<cc::YStore::kAligned64>(queue, a, g);
  } else {
    status = aligned
        ? inst::causal_conv1d_fwd_launch<cc::YStore::kAligned64>(queue, a)
        : inst::causal_conv1d_fwd_launch<cc::YStore::kUnaligned>(queue, a);
  }
  return status == cutlass::Status::kSuccess;
}

} // namespace

bool causal_conv1d_fn(
    sycl::queue& queue,
    at::Tensor& q,
    at::Tensor& k,
    at::Tensor& v,
    const at::Tensor& x,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& weight_tap_major_in,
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
    const std::optional<at::Tensor>& mixed_ba,
    const std::optional<at::Tensor>& ba) {
  const int num_seqs = gdn_dim_i32(query_start_loc.size(0) - 1, "query_start_loc.size(0) - 1");
  const int total_tokens = gdn_dim_i32(x.size(1), "x.size(1)");
  const at::Tensor weight_tap_major = tap_major_weight(weight, weight_tap_major_in);
  if (!apply_l2norm) {
    const int width = gdn_dim_i32(weight.size(1), "weight.size(1)");
    const bool done = conv_states.scalar_type() == at::kFloat
        ? causal_conv1d_fwd_split<float>(
              queue, q, k, v, x, weight_tap_major, width, bias, conv_states,
              cache_indices, has_initial_state, query_start_loc, use_silu,
              mixed_ba, ba)
        : causal_conv1d_fwd_split<T>(
              queue, q, k, v, x, weight_tap_major, width, bias, conv_states,
              cache_indices, has_initial_state, query_start_loc, use_silu,
              mixed_ba, ba);
    if (done) {
      return mixed_ba.has_value();
    }
  }
  deepklox::gdn::GDNConvArguments args{};
  args.batch_size = num_seqs;
  args.total_seqlen = total_tokens;
  args.packed_outputs = true;
  args.total_virtual_seqlen = 0;  // packed output sizing uses total_seqlen
  args.num_k_heads = gdn_dim_i32(num_k_heads, "num_k_heads");
  args.num_v_heads = gdn_dim_i32(num_v_heads, "num_v_heads");
  args.head_k_dim = gdn_dim_i32(head_k_dim, "head_k_dim");
  args.head_v_dim = gdn_dim_i32(head_v_dim, "head_v_dim");
  args.conv_width = gdn_dim_i32(weight.size(1), "weight.size(1)");

  /* mixed_qkv: pre-split q|k|v, no z, rows x.stride(1) apart. */
  args.mixed_qkvz = x.data_ptr();
  args.mixed_qkvz_row_elems =
      gdn_dim_i32(total_tokens > 1 ? x.stride(1) : x.size(0), "x row pitch");
  args.reorder_input = true;
  args.mixed_ba = nullptr;
  args.conv_weight = weight.data_ptr();
  args.conv_weight_tap_major = weight_tap_major.data_ptr();
  args.conv_bias = bias.has_value() ? bias.value().data_ptr() : nullptr;
  args.query_start_loc = query_start_loc.data_ptr<int>();
  // nullopt: sequence i uses slot i (a null cache_indices in the launcher).
  args.cache_indices =
      cache_indices.has_value() ? cache_indices.value().data_ptr<int>() : nullptr;
  args.has_initial_state = has_initial_state.has_value()
      ? has_initial_state.value().data_ptr<bool>() : nullptr;
  args.token_indx = nullptr;

  args.conv_state = conv_states.data_ptr();
  args.conv_state_stride_slot = gdn_dim_i32(conv_states.stride(0), "conv_states.stride(0)");
  args.conv_state_stride_tap = gdn_dim_i32(conv_states.stride(2), "conv_states.stride(2)");
  args.conv_state_stride_chan = gdn_dim_i32(conv_states.stride(1), "conv_states.stride(1)");

  args.q = q.data_ptr();
  args.k = k.data_ptr();
  args.v = v.data_ptr();
  // No gates and no z: both reorders are skipped.
  args.b = nullptr;
  args.a = nullptr;
  args.z = nullptr;
  args.conv_weight_tap_major_tmp = nullptr;

  args.activation = use_silu ? deepklox::gdn::ConvAct::silu : deepklox::gdn::ConvAct::none;
  args.fuse_l2norm = apply_l2norm;
  // DeepKlox's apply_l2norm leaves q unscaled; the GDN call applies its scale.
  args.fuse_l2norm_scale_q = false;
  args.pad_slot_id = -1;

  /* The pool's dtype picks the kernel instance: a float32 history is read
   * rounded to bf16, as the update reads it, and the inputs are written back
   * exactly in either type. */
  const auto status = conv_states.scalar_type() == at::kFloat
      ? FLASH_NAMESPACE::gdn_xe3::chunk_causal_conv1d_launch<T, float>(queue, args)
      : FLASH_NAMESPACE::gdn_xe3::chunk_causal_conv1d_launch<T, T>(queue, args);
  TORCH_CHECK(
      status == cutlass::Status::kSuccess,
      "Xe3p causal_conv1d_fn rejected a shape can_run_causal_conv1d_fn "
      "accepted; the two predicates have drifted");
  return false;
}

} // namespace FLASH_NAMESPACE::gdn_xe3
