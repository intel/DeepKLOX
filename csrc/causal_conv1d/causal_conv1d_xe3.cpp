/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// Xe3P/CRI: torch bindings for the causal_conv1d kernels in csrc/causal_conv1d/kernels.
// This file only translates tensors into their argument structs; the launcher
// validates what the block2D path supports, and a rejection raises.
#include <torch/all.h>
#include <c10/xpu/XPUStream.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

#include "causal_conv1d/kernels/causal_conv1d_kernels.hpp"

#include "causal_conv1d/causal_conv1d_instances.h"
#include "causal_conv1d/causal_conv1d_interface.h"
#include "utils.h"

namespace FLASH_NAMESPACE {

namespace {

namespace cc1d = deepklox::causal_conv1d;
using Element = cutlass::bfloat16_t;

constexpr int64_t kIntMax = std::numeric_limits<int>::max();

void check_device(const at::Tensor& t, const at::Device& device, const char* op, const char* name) {
  TORCH_CHECK(t.device() == device, op, ": ", name, " must be on ", device, ", got ", t.device());
}

void check_status(cutlass::Status st, const char* op) {
  TORCH_CHECK(
      st == cutlass::Status::kSuccess, op,
      ": the kernel rejected the problem (segment alignment, row stride, state "
      "strides or width out of range)");
}

// Tensors -> SegmentList. A segment that starts where the previous one ends,
// with the same row stride, extends it: q/k/v sliced from one fused buffer
// become one segment and take the single-buffer kernel.
template <class P>
cc1d::SegmentList<P> make_segments(
    const std::vector<at::Tensor>& segs, int64_t rows, const at::Device& device,
    const char* op, const char* name) {
  TORCH_CHECK(
      !segs.empty() && segs.size() <= static_cast<size_t>(cc1d::kMaxSegments), op, ": ", name,
      " must have 1 to ", cc1d::kMaxSegments, " segments, got ", segs.size());
  cc1d::SegmentList<P> l;
  for (const auto& t : segs) {
    check_device(t, device, op, name);
    TORCH_CHECK(t.scalar_type() == at::kBFloat16, op, ": ", name, " must be bfloat16");
    TORCH_CHECK(t.dim() == 2, op, ": ", name, " segments must be 2D [tokens, channels]");
    TORCH_CHECK(t.size(0) >= rows, op, ": ", name, " segments need at least ", rows, " rows");
    TORCH_CHECK(t.stride(1) == 1, op, ": ", name, " segments must be contiguous along channels");
    TORCH_CHECK(
        t.size(1) % cc1d::kChanPerBlock == 0, op, ": ", name, " segment channel counts must be multiples of ",
        cc1d::kChanPerBlock, ", got ", t.size(1));
    const int64_t pitch = t.size(0) > 1 ? t.stride(0) : t.size(1);
    TORCH_CHECK(
        pitch >= t.size(1) && pitch % 8 == 0 && pitch <= kIntMax, op, ": ", name,
        " row stride must be >= the channel count and a multiple of 8 elements, got ", pitch);
    TORCH_CHECK(
        reinterpret_cast<uintptr_t>(t.data_ptr()) % 64 == 0, op, ": ", name,
        " segments must start 64 B-aligned");
    auto* ptr = reinterpret_cast<P*>(t.data_ptr());
    const int c = static_cast<int>(t.size(1));
    if (l.count > 0) {
      // A single row has no pitch to match (size-1 views of one row are
      // adjacent but report their own width); otherwise the merged segment
      // must still fit in the shared row stride.
      auto& prev = l.seg[l.count - 1];
      const int merged = prev.chan_count + c;
      if (prev.ptr + prev.chan_count == ptr &&
          (rows <= 1 || (prev.row_elems == pitch && merged <= pitch))) {
        prev.chan_count = merged;
        if (rows <= 1 && prev.row_elems < merged) prev.row_elems = merged;
        continue;
      }
    }
    l.seg[l.count++] = {ptr, c, static_cast<int>(pitch)};
  }
  return l;
}

int64_t total_channels(const std::vector<at::Tensor>& segs) {
  int64_t n = 0;
  for (const auto& t : segs) n += t.size(1);
  return n;
}

/// Conv-state element type, as a tag for dispatch.
template <class TS>
struct StateType { using type = TS; };

bool is_float_state(const at::Tensor& s) { return s.scalar_type() == at::kFloat; }

// [slots, W-1, dim] with channels stride-1 (vLLM's SD layout), bfloat16 or float32.
template <class TS>
cc1d::ConvState<TS> make_state(
    const at::Tensor& s, int64_t dim, int64_t width, const at::Device& device, const char* op,
    const char* name) {
  check_device(s, device, op, name);
  constexpr auto kType = std::is_same_v<TS, float> ? at::kFloat : at::kBFloat16;
  TORCH_CHECK(s.scalar_type() == kType, op, ": ", name, " must be bfloat16 or float32");
  constexpr int64_t kElems16B = 16 / sizeof(TS), kElems64B = 64 / sizeof(TS);
  TORCH_CHECK(
      s.dim() == 3 && s.size(1) == width - 1 && s.size(2) == dim, op, ": ", name,
      " must be [slots, width - 1, dim] = [*, ", width - 1, ", ", dim, "], got ", s.sizes());
  TORCH_CHECK(
      s.stride(2) == 1, op, ": ", name,
      " must have channels stride-1 (SD layout); a [slots, dim, width - 1] "
      "contiguous pool is not supported");
  TORCH_CHECK(
      s.stride(0) % kElems64B == 0 && s.stride(1) % kElems16B == 0 && s.stride(0) <= kIntMax &&
          s.stride(1) <= kIntMax, op,
      ": ", name, " slot stride must be a multiple of 64 B and tap stride a multiple of 16 B, got ",
      s.strides());
  TORCH_CHECK(
      reinterpret_cast<uintptr_t>(s.data_ptr()) % 64 == 0, op, ": ", name, " must start 64 B-aligned");
  cc1d::ConvState<TS> st;
  st.ptr = reinterpret_cast<TS*>(s.data_ptr());
  st.stride_slot = static_cast<int>(s.stride(0));
  st.stride_tap = static_cast<int>(s.stride(1));
  // Slots are int, so a pool of more than kIntMax slots holds every non-negative slot.
  st.num_slots = static_cast<int>(std::min(s.size(0), kIntMax));
  return st;
}

const int* optional_index(
    const c10::optional<at::Tensor>& t, int64_t batch, const at::Device& device, const char* op,
    const char* name) {
  if (!t.has_value()) return nullptr;
  check_device(*t, device, op, name);
  TORCH_CHECK(
      t->scalar_type() == at::kInt && t->dim() == 1 && t->is_contiguous() && t->size(0) >= batch, op,
      ": ", name, " must be a contiguous int32 vector with at least ", batch, " entries");
  return reinterpret_cast<const int*>(t->data_ptr());
}

void check_weights(
    const at::Tensor& w, const c10::optional<at::Tensor>& bias, int64_t dim, const at::Device& device,
    const char* op) {
  check_device(w, device, op, "weight_tap_major");
  TORCH_CHECK(
      w.scalar_type() == at::kBFloat16 && w.dim() == 2 && w.is_contiguous() && w.size(1) == dim, op,
      ": weight_tap_major must be contiguous bfloat16 [W, dim] (from causal_conv1d_prepare_weight), "
      "dim = ",
      dim, ", got ", w.sizes());
  TORCH_CHECK(
      w.size(0) >= cc1d::kMinWidth && w.size(0) <= cc1d::kMaxWidth, op, ": conv width must be in [",
      cc1d::kMinWidth, ", ", cc1d::kMaxWidth, "], got ", w.size(0));
  if (bias.has_value()) {
    check_device(*bias, device, op, "bias");
    TORCH_CHECK(
        bias->scalar_type() == at::kBFloat16 && bias->dim() == 1 && bias->is_contiguous() &&
            bias->size(0) == dim,
        op, ": bias must be contiguous bfloat16 [dim]");
  }
}

sycl::queue& queue_for(const at::Device& device) {
  return at::xpu::getCurrentXPUStream(device.index()).queue();
}

void check_arch(const char* op, const at::Device& device) {
  TORCH_CHECK(device.is_xpu(), op, ": tensors must be on XPU");
  TORCH_CHECK(is_xe3p_arch(device.index()), op, ": requires an Xe3P (CRI) device");
}

void check_pad_slot_id(int64_t pad_slot_id, const char* op) {
  TORCH_CHECK(
      pad_slot_id >= std::numeric_limits<int>::min() && pad_slot_id <= kIntMax, op,
      ": pad_slot_id must fit in int32");
}

} // namespace

void causal_conv1d_prepare_weight(const at::Tensor& weight, at::Tensor& weight_tap_major) {
  constexpr const char* op = "causal_conv1d_prepare_weight";
  const auto device = weight.device();
  check_arch(op, device);
  TORCH_CHECK(weight.dim() == 2 && weight.is_contiguous(), op, ": weight must be contiguous [dim, W]");
  const int64_t dim = weight.size(0), width = weight.size(1);
  TORCH_CHECK(dim > 0 && dim <= kIntMax, op, ": bad dim ", dim);
  TORCH_CHECK(
      width >= cc1d::kMinWidth && width <= cc1d::kMaxWidth, op, ": conv width must be in [",
      cc1d::kMinWidth, ", ", cc1d::kMaxWidth, "], got ", width);
  check_device(weight_tap_major, device, op, "weight_tap_major");
  TORCH_CHECK(
      weight_tap_major.scalar_type() == at::kBFloat16 && weight_tap_major.is_contiguous() &&
          weight_tap_major.dim() == 2 && weight_tap_major.size(0) == width &&
          weight_tap_major.size(1) == dim,
      op, ": weight_tap_major must be contiguous bfloat16 [W, dim]");

  auto& queue = queue_for(device);
  auto* out = reinterpret_cast<Element*>(weight_tap_major.data_ptr());
  cutlass::Status st = cutlass::Status::kSuccess;
  if (weight.scalar_type() == at::kFloat) {
    cc1d::ConvWeightPrepArguments<float, Element> a;
    a.dim = static_cast<int>(dim);
    a.width = static_cast<int>(width);
    a.weight = reinterpret_cast<const float*>(weight.data_ptr());
    a.weight_tap_major = out;
    st = cc1d::causal_conv1d_prepare_weights(queue, a);
  } else {
    TORCH_CHECK(weight.scalar_type() == at::kBFloat16, op, ": weight must be float32 or bfloat16");
    cc1d::ConvWeightPrepArguments<Element, Element> a;
    a.dim = static_cast<int>(dim);
    a.width = static_cast<int>(width);
    a.weight = reinterpret_cast<const Element*>(weight.data_ptr());
    a.weight_tap_major = out;
    st = cc1d::causal_conv1d_prepare_weights(queue, a);
  }
  check_status(st, op);
}

void causal_conv1d_varlen_fwd(
    const std::vector<at::Tensor>& x,
    const std::vector<at::Tensor>& out,
    const at::Tensor& weight_tap_major,
    const c10::optional<at::Tensor>& bias,
    const c10::optional<at::Tensor>& conv_states,
    const at::Tensor& query_start_loc,
    const c10::optional<at::Tensor>& cache_indices,
    const c10::optional<at::Tensor>& has_initial_state,
    int64_t num_tokens,
    bool silu,
    int64_t pad_slot_id) {
  constexpr const char* op = "causal_conv1d_varlen_fwd";
  TORCH_CHECK(!x.empty(), op, ": x has no segments");
  const auto device = x.front().device();
  check_arch(op, device);
  const int64_t dim = total_channels(x);
  TORCH_CHECK(total_channels(out) == dim, op, ": out must cover the same ", dim, " channels as x");
  TORCH_CHECK(dim > 0 && dim <= kIntMax, op, ": bad dim ", dim);
  TORCH_CHECK(num_tokens >= 0 && num_tokens <= kIntMax, op, ": bad num_tokens ", num_tokens);
  check_weights(weight_tap_major, bias, dim, device, op);
  const int64_t width = weight_tap_major.size(0);

  check_device(query_start_loc, device, op, "query_start_loc");
  TORCH_CHECK(
      query_start_loc.scalar_type() == at::kInt && query_start_loc.dim() == 1 &&
          query_start_loc.is_contiguous() && query_start_loc.size(0) >= 2,
      op, ": query_start_loc must be a contiguous int32 vector [batch + 1]");
  const int64_t batch = query_start_loc.size(0) - 1;
  TORCH_CHECK(batch <= kIntMax, op, ": batch too large");
  check_pad_slot_id(pad_slot_id, op);
  TORCH_CHECK(
      cache_indices.has_value() || !conv_states.has_value() || conv_states->size(0) >= batch, op,
      ": conv_states needs at least batch slots when cache_indices is not given");

  if (has_initial_state.has_value()) {
    TORCH_CHECK(conv_states.has_value(), op, ": has_initial_state needs conv_states");
    check_device(*has_initial_state, device, op, "has_initial_state");
    TORCH_CHECK(
        has_initial_state->scalar_type() == at::kBool && has_initial_state->dim() == 1 &&
            has_initial_state->is_contiguous() && has_initial_state->size(0) >= batch,
        op, ": has_initial_state must be a contiguous bool vector with at least ", batch, " entries");
  }

  auto run = [&](auto state_type) {
    using TS = typename decltype(state_type)::type;
    cc1d::CausalConv1dFwdArguments<Element, TS> a;
    a.batch_size = static_cast<int>(batch);
    a.total_tokens = static_cast<int>(num_tokens);
    a.dim = static_cast<int>(dim);
    a.width = static_cast<int>(width);
    a.x = make_segments<Element const>(x, num_tokens, device, op, "x");
    a.y = make_segments<Element>(out, num_tokens, device, op, "out");
    a.weight_tap_major = reinterpret_cast<const Element*>(weight_tap_major.data_ptr());
    a.bias = bias.has_value() ? reinterpret_cast<const Element*>(bias->data_ptr()) : nullptr;
    a.activation = silu ? cc1d::Activation::silu : cc1d::Activation::none;
    a.query_start_loc = reinterpret_cast<const int*>(query_start_loc.data_ptr());
    a.cache_indices = optional_index(cache_indices, batch, device, op, "cache_indices");
    a.pad_slot_id = static_cast<int>(pad_slot_id);
    if (conv_states.has_value()) {
      a.conv_states = make_state<TS>(*conv_states, dim, width, device, op, "conv_states");
    }
    if (has_initial_state.has_value()) {
      a.has_initial_state = reinterpret_cast<const bool*>(has_initial_state->data_ptr());
    }
    // A 64 B-aligned y takes the streaming store; any other pitch the cached one.
    return cc1d::detail::y_aligned64(a.y)
        ? FLASH_NAMESPACE::causal_conv1d_xe3::causal_conv1d_fwd_launch<cc1d::YStore::kAligned64>(
              queue_for(device), a)
        : FLASH_NAMESPACE::causal_conv1d_xe3::causal_conv1d_fwd_launch<cc1d::YStore::kUnaligned>(
              queue_for(device), a);
  };
  const bool f32 = conv_states.has_value() && is_float_state(*conv_states);
  check_status(f32 ? run(StateType<float>{}) : run(StateType<Element>{}), op);
}

void causal_conv1d_varlen_update(
    const std::vector<at::Tensor>& x,
    const std::vector<at::Tensor>& out,
    const at::Tensor& weight_tap_major,
    const c10::optional<at::Tensor>& bias,
    const at::Tensor& conv_state,
    const c10::optional<at::Tensor>& conv_state_indices,
    bool silu,
    int64_t pad_slot_id) {
  constexpr const char* op = "causal_conv1d_varlen_update";
  TORCH_CHECK(!x.empty(), op, ": x has no segments");
  const auto device = x.front().device();
  check_arch(op, device);
  const int64_t dim = total_channels(x);
  TORCH_CHECK(total_channels(out) == dim, op, ": out must cover the same ", dim, " channels as x");
  TORCH_CHECK(dim > 0 && dim <= kIntMax, op, ": bad dim ", dim);
  const int64_t batch = x.front().size(0);
  TORCH_CHECK(batch > 0 && batch <= kIntMax, op, ": bad batch ", batch);
  check_weights(weight_tap_major, bias, dim, device, op);
  const int64_t width = weight_tap_major.size(0);
  check_pad_slot_id(pad_slot_id, op);
  TORCH_CHECK(
      conv_state_indices.has_value() || conv_state.size(0) >= batch, op,
      ": conv_state needs at least batch slots when conv_state_indices is not given");

  auto run = [&](auto state_type) {
    using TS = typename decltype(state_type)::type;
    cc1d::CausalConv1dUpdateArguments<Element, TS> a;
    a.batch_size = static_cast<int>(batch);
    a.dim = static_cast<int>(dim);
    a.width = static_cast<int>(width);
    a.x = make_segments<Element const>(x, batch, device, op, "x");
    a.y = make_segments<Element>(out, batch, device, op, "out");
    a.weight_tap_major = reinterpret_cast<const Element*>(weight_tap_major.data_ptr());
    a.bias = bias.has_value() ? reinterpret_cast<const Element*>(bias->data_ptr()) : nullptr;
    a.activation = silu ? cc1d::Activation::silu : cc1d::Activation::none;
    a.conv_state = make_state<TS>(conv_state, dim, width, device, op, "conv_state");
    a.conv_state_indices = optional_index(conv_state_indices, batch, device, op, "conv_state_indices");
    a.pad_slot_id = static_cast<int>(pad_slot_id);
    return cc1d::causal_conv1d_update(queue_for(device), a);
  };
  check_status(is_float_state(conv_state) ? run(StateType<float>{}) : run(StateType<Element>{}), op);
}

} // namespace FLASH_NAMESPACE
