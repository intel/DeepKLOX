/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include <ATen/ATen.h>
#include <c10/util/Exception.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <tuple>

#include "namespace_config.h"

namespace FLASH_NAMESPACE {

at::Tensor kda_prefill_fwd(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& g,
    const at::Tensor& beta,
    const at::Tensor& cu_seqlens,
    at::Tensor& state,
    const at::Tensor& state_indices,
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    std::optional<double> lower_bound,
    std::optional<double> scale,
    bool need_sigmoid,
    bool use_qk_l2norm,
    const std::optional<at::Tensor>& out = std::nullopt,
    const std::optional<at::Tensor>& checkpoint_state = std::nullopt,
    const std::optional<at::Tensor>& checkpoint_cu_starts = std::nullopt,
    const std::optional<at::Tensor>& checkpoint_indices = std::nullopt,
    int64_t checkpoint_every_n_tokens = 0);


// Whether the memory spans of a and b (from the lowest to the highest
// addressed element) intersect. Assumes non-negative strides.
bool kda_spans_overlap(const at::Tensor& a, const at::Tensor& b);

// int32 indices pass through; int64 values outside int32 become -1 (an
// invalid slot / count) in one device kernel, with no host sync.
at::Tensor kda_index_to_int32(const at::Tensor& x);

// Whether this build contains the FlashKDA kernels.
bool flash_kda_built();

at::Tensor kda_decode_fwd(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& g,
    const at::Tensor& beta,
    at::Tensor& state,
    const at::Tensor& state_indices,
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    std::optional<double> lower_bound,
    std::optional<double> scale,
    bool need_sigmoid,
    bool use_qk_l2norm,
    std::optional<at::Tensor> out);

}  // namespace FLASH_NAMESPACE

// The kernels take lower_bound as fp32, so reject inf, NaN and values beyond
// the fp32 range. A bit test, so that fast-math does not fold it away.
inline void kda_check_lower_bound(const std::optional<double>& lower_bound,
                                  const char* op) {
  if (!lower_bound.has_value()) {
    return;
  }
  uint64_t bits;
  std::memcpy(&bits, &*lower_bound, sizeof(bits));
  TORCH_CHECK((bits & 0x7ff0000000000000ull) != 0x7ff0000000000000ull &&
                  std::abs(*lower_bound) <= std::numeric_limits<float>::max(),
              op, ": lower_bound must be finite in fp32, got ", *lower_bound);
}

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
    const c10::optional<at::Tensor>& out = c10::nullopt,
    const c10::optional<at::Tensor>& checkpoint_state = c10::nullopt,
    const c10::optional<at::Tensor>& checkpoint_cu_starts = c10::nullopt,
    const c10::optional<at::Tensor>& checkpoint_indices = c10::nullopt,
    int64_t checkpoint_every_n_tokens = 0);


// int32 copy of state_indices with slots outside [0, num_slots) set to -1.
at::Tensor kda_mask_state_indices(const at::Tensor& state_indices,
                                  int64_t num_slots);

// KDA short conv (q/k/v, 4 taps, SiLU) + KDA prefill over a fused qkv
// projection; see deepklox.kda_prefill_with_conv.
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
    int64_t checkpoint_every_n_tokens);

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
    const c10::optional<at::Tensor>& out);

// Speculative-decoding (MTP verify) recurrent step; see kda_mtp.cpp.
at::Tensor kda_mtp(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& g,
    const at::Tensor& beta,
    const at::Tensor& state,
    const at::Tensor& state_indices,
    const c10::optional<at::Tensor>& cu_seqlens,
    const c10::optional<at::Tensor>& num_accepted_tokens,
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    const c10::optional<double>& lower_bound,
    const c10::optional<double>& scale,
    bool use_qk_l2norm,
    const c10::optional<int64_t>& null_block_id,
    const c10::optional<at::Tensor>& out);