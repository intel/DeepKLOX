/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Xe3p backend of gated_delta_rule_verify; see gdn_verify_xe3.h.
 **************************************************************************************************/

#include <sycl/sycl.hpp>
#include <torch/all.h>

#include "gdn/kernels/gdn_decode/xe35_gated_delta_rule_verify_kernels.hpp"
#include "gdn/xe_3/v2/gdn_step_dpas.hpp"
#include "gdn_verify_xe3.h"
#include "utils.h"
#include "gdn/gdn_host_checks.h"

namespace FLASH_NAMESPACE::gdn_xe3 {

namespace {

using deepklox::gdn::verify::bf16;
using deepklox::gdn::verify::StateMsg;

// Width and B * HV pick the kernel and its register width MT; the state dtype
// picks the pool messages and, for fp32 at 3-4 tokens, the 32-row tile.
template <typename StateT, StateMsg kMsg = StateMsg::kScalar>
void launch_by_width(sycl::queue &queue, deepklox::gdn::verify::Params const &p,
                     int batch) {
  namespace v = deepklox::gdn::verify;
  const int64_t heads = int64_t(batch) * p.num_v_heads;
  // verify_kernel is faster for one token on an fp32 pool.
  const bool fp32_one_token = std::is_same_v<StateT, float> && p.width == 1;
  if (p.width <= v::kRowMajorMaxTokens && heads >= v::kRowMajorMinHeads &&
      !fp32_one_token) {
    // The 32-row tile is slower than the 16-row one at 2 tokens.
    if (p.width <= 2) {
      v::launch_rows<2, StateT, kMsg, v::RowTile16>(queue, p, batch);
      return;
    }
    if constexpr (std::is_same_v<StateT, float>) {
      if (heads >= v::kRowMajor32MinHeads) {
        v::launch_rows<4, StateT, kMsg, v::RowTile32>(queue, p, batch);
        return;
      }
    }
    v::launch_rows<4, StateT, kMsg, v::RowTile16>(queue, p, batch);
    return;
  }
  if (p.width <= 2) {
    deepklox::gdn::verify::launch<2, StateT, kMsg>(queue, p, batch);
  } else if (p.width <= 4) {
    deepklox::gdn::verify::launch<4, StateT, kMsg>(queue, p, batch);
  } else if (p.width <= 6) {
    deepklox::gdn::verify::launch<6, StateT, kMsg>(queue, p, batch);
  } else {
    deepklox::gdn::verify::launch<8, StateT, kMsg>(queue, p, batch);
  }
}

// The slice messages need slots aligned to a lane's 8-value slice, and their
// L2-uncached stores whole 64 B lines; fp32 pools off 64 B take the plain
// accesses.
template <typename StateT>
void launch_by_alignment(sycl::queue &queue,
                         deepklox::gdn::verify::Params const &p, int batch) {
  auto slots_aligned = [&](size_t bytes) {
    return reinterpret_cast<uintptr_t>(p.state) % bytes == 0 &&
           p.state_stride * sizeof(StateT) % bytes == 0;
  };
  if (slots_aligned(64)) {
    launch_by_width<StateT, StateMsg::kL2Bypass>(queue, p, batch);
    return;
  }
  if constexpr (std::is_same_v<StateT, bf16>) {
    if (slots_aligned(16)) {
      launch_by_width<StateT, StateMsg::kWriteBack>(queue, p, batch);
      return;
    }
  }
  launch_by_width<StateT>(queue, p, batch);
}

} // namespace

int64_t gated_delta_rule_verify_state_size(int64_t num_v_heads,
                                           int64_t head_v_dim) {
  return deepklox::gdn::verify::log_floats(static_cast<int>(num_v_heads),
                                           static_cast<int>(head_v_dim));
}

bool can_run_gated_delta_rule_verify(const at::Tensor &q, const at::Tensor &v,
                                     int64_t width) {
  const int64_t V = v.size(-1);
  return q.scalar_type() == at::kBFloat16 &&
         q.size(-1) == deepklox::gdn::verify::kHeadKDim &&
         (V == 64 || V == 128 || V == 256) && width >= 1 && width <= 8;
}

void gated_delta_rule_verify(
    sycl::queue &queue, at::Tensor &output, const at::Tensor &q,
    const at::Tensor &k, const at::Tensor &v, const at::Tensor &a,
    const at::Tensor &b, const at::Tensor &A_log, const at::Tensor &dt_bias,
    at::Tensor &state, const at::Tensor &state_slots, const int *cu_seqlens,
    float *log, int64_t log_stride, const int *log_slots, const int *num_replay,
    float scale, bool use_qk_l2norm) {
  using deepklox::gdn::verify::bf16;
  deepklox::gdn::verify::Params p{};
  p.q = reinterpret_cast<const bf16 *>(q.const_data_ptr());
  p.k = reinterpret_cast<const bf16 *>(k.const_data_ptr());
  p.v = reinterpret_cast<const bf16 *>(v.const_data_ptr());
  if (A_log.defined()) {
    p.a = reinterpret_cast<const bf16 *>(a.const_data_ptr());
    p.b = reinterpret_cast<const bf16 *>(b.const_data_ptr());
    p.A_log = A_log.const_data_ptr<float>();
    p.dt_bias = dt_bias.const_data_ptr<float>();
  } else {
    p.g = a.const_data_ptr<float>();
    p.beta = b.const_data_ptr<float>();
  }
  p.cu_seqlens = cu_seqlens;
  p.state_slots = state_slots.const_data_ptr<int>();
  p.width = gdn_dim_i32(state_slots.size(1), "state_slots.size(1)");
  p.state = state.data_ptr();
  p.state_stride = state.stride(0);
  p.log = log;
  p.log_stride = log_stride;
  p.log_slots = log_slots;
  p.num_replay = num_replay;
  p.out = reinterpret_cast<bf16 *>(output.data_ptr());
  p.num_k_heads = gdn_dim_i32(q.size(-2), "q.size(-2)");
  p.num_v_heads = gdn_dim_i32(v.size(-2), "v.size(-2)");
  p.head_v_dim = gdn_dim_i32(v.size(-1), "v.size(-1)");
  p.q_scale = scale;
  p.use_qk_l2norm = use_qk_l2norm;
  const int batch = gdn_dim_i32(state_slots.size(0), "state_slots.size(0)");
  if (batch == 0)
    return;
  // The step kernel's verify launch forms the gates in-kernel; precomputed
  // gates take GdnVerifyKernel.
  if (p.g == nullptr && p.head_v_dim == deepklox::gdn::step_dpas::kHeadDim &&
      (p.width == 4 || p.width == 8)) {
    deepklox::gdn::step_dpas::StepDpasParams sp{};
    sp.q = p.q;
    sp.k = p.k;
    sp.v = p.v;
    sp.a = p.a;
    sp.b = p.b;
    sp.A_log = p.A_log;
    sp.dt_bias = p.dt_bias;
    sp.state = p.state;
    sp.state_in = nullptr;
    sp.state_stride = p.state_stride;
    sp.state_in_stride = 0;
    sp.slots = p.state_slots;
    sp.out_slots = nullptr;
    sp.log = p.log;
    sp.log_stride = p.log_stride;
    sp.log_slots = p.log_slots;
    sp.num_replay = p.num_replay;
    sp.cu_seqlens = p.cu_seqlens;
    sp.out = p.out;
    sp.num_k_heads = p.num_k_heads;
    sp.num_v_heads = p.num_v_heads;
    sp.q_scale = p.q_scale;
    sp.use_qk_l2norm = p.use_qk_l2norm;
    sp.disable_state_update = false;
    const bool launched =
        state.scalar_type() == at::kFloat
            ? deepklox::gdn::step_dpas::try_launch_verify_dpas<float>(
                  queue, sp, batch, p.width)
            : deepklox::gdn::step_dpas::try_launch_verify_dpas<bf16>(
                  queue, sp, batch, p.width);
    if (launched)
      return;
  }
  if (state.scalar_type() == at::kFloat)
    launch_by_alignment<float>(queue, p, batch);
  else
    launch_by_alignment<bf16>(queue, p, batch);
}

} // namespace FLASH_NAMESPACE::gdn_xe3
