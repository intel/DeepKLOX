/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 * this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/

/* The single-launch route of chunk_gated_delta_rule (see single_launch_plan
 * in gdn_prefill_xe3.h): the ATen adapter's decision, and the launcher of the
 * kernel in csrc/gdn/kernels/gdn_attention/xe35_single_launch_prefill*.hpp. */

#include <algorithm>
#include <cstdint>
#include <limits>
#include <mutex>
#include <optional>
#include <vector>

#include <sycl/sycl.hpp>
#include <torch/all.h>

#include "gdn/kernels/gdn_attention/xe35_single_launch_prefill.hpp"
#include "gdn/kernels/gdn_attention/xe35_single_launch_prefill_kernels.hpp"
#include "gdn_prefill_xe3.h"
#include "utils.h"

namespace deepklox::gdn::single_launch {

namespace {

using Bf16 = cutlass::bfloat16_t;

bool on_line(const void *p) {
  return reinterpret_cast<uintptr_t>(p) % kStoreLineBytes == 0;
}

/* instance_fits for G = 1, 2 and 3, each with an fp32 and a bf16 state, once
 * per device, and for the checkpoint (ckpt), the Bf16Rows (bf16_rows: G = 2,
 * bf16 state), the kL1 (l1) and the has_initial_state (flags) instances only
 * once a call takes them: the query loads their module onto the device. */
bool device_fits(sycl::queue &queue, int64_t g, bool bf16_state, bool ckpt,
                 bool bf16_rows, bool l1 = false, bool flags = false) {
  struct Fit {
    sycl::device dev;
    bool known[2];      // [checkpoints]
    bool fits[2][3][2]; // [checkpoints][G - 1][bf16 state]
    bool bf16_rows_known;
    bool bf16_rows_fits;
    bool l1_known;
    bool l1_fits[2]; // the kL1 instances, [bf16 state]
    bool flags_known;
    bool flags_fits[3][2]; // the has_initial_state instances
  };
  static std::mutex mutex;
  static std::vector<Fit> cache;
  const sycl::device dev = queue.get_device();
  std::lock_guard<std::mutex> lock(mutex);
  auto it = std::find_if(cache.begin(), cache.end(),
                         [&](const Fit &f) { return f.dev == dev; });
  if (it == cache.end()) {
    cache.push_back(Fit{dev, {}, {}, false, false, false, {}, false, {}});
    it = cache.end() - 1;
  }
  if (bf16_rows) {
    if (g != 2 || !bf16_state)
      return false;
    if (!it->bf16_rows_known) {
      it->bf16_rows_fits = detail::bf16_rows_instance_fits(queue, dev);
      it->bf16_rows_known = true;
    }
    return it->bf16_rows_fits;
  }
  if (l1) {
    if (!it->l1_known) {
      detail::l1_instances_fit(queue, dev, it->l1_fits);
      it->l1_known = true;
    }
    return g == 3 && !ckpt && it->l1_fits[bf16_state];
  }
  if (flags) {
    if (!it->flags_known) {
      detail::flags_instances_fit(queue, dev, it->flags_fits);
      it->flags_known = true;
    }
    return g >= 1 && g <= 3 && !ckpt && it->flags_fits[g - 1][bf16_state];
  }
  if (!it->known[ckpt]) {
    if (ckpt)
      detail::checkpoint_instances_fit(queue, dev, it->fits[1]);
    else
      detail::instances_fit<false>(queue, dev, it->fits[0]);
    it->known[ckpt] = true;
  }
  return g >= 1 && g <= 3 && it->fits[ckpt][g - 1][bf16_state];
}

} // namespace

bool prefill_supported(sycl::queue &queue, const PrefillArguments &a) {
  const int64_t hk = a.num_k_heads, hv = a.num_v_heads;
  if (hk < 1 || hv < 1 || hv % hk != 0)
    return false;
  const int64_t kv = hv / hk;
  const int64_t g = select_heads_per_group(a);
  /* A bf16 state at every ratio: its two-chain instance compiles to slower
   * per-chunk code than the fp32 one, which at ratio 4 and 8 (each K head's
   * shared work repeated on two or four work-groups) leaves it ahead of the
   * two launches only in some classes; kAutoFamilies lists them. */
  const bool heads_ok =
      (kv == 2 || kv == 3 || kv == 4 || kv == 8) && kv % g == 0;
  const bool inputs_ok =
      a.q != nullptr && a.k != nullptr && a.v != nullptr && a.g != nullptr &&
      a.beta != nullptr && a.o != nullptr && a.state_out != nullptr &&
      (a.gates_precomputed || (a.A_log != nullptr && a.dt_bias != nullptr &&
                               a.softplus_beta > 0.0f)) &&
      !(a.query_start_loc != nullptr && a.query_start_loc_i64 != nullptr) &&
      (a.batch_size == 1 || a.query_start_loc != nullptr ||
       a.query_start_loc_i64 != nullptr);
  const int64_t slot_elems = hv * kHeadVDim * kHeadKDim;
  const int64_t state_bytes =
      a.bf16_state ? int64_t(sizeof(Bf16)) : int64_t(sizeof(float));
  const bool layout_ok =
      on_line(a.q) && on_line(a.k) && on_line(a.v) && on_line(a.o) &&
      on_line(a.state_out) && (a.state_in == nullptr || on_line(a.state_in)) &&
      a.state_stride_0 >= slot_elems &&
      (a.state_stride_0 * state_bytes) % kStoreLineBytes == 0;
  /* Checkpoint rows are slots too, stored as whole lines. */
  const bool ckpt = a.checkpoint_every != 0;
  const bool ckpt_ok =
      !ckpt ||
      (a.checkpoint_every > 0 && a.checkpoint_every % detail::kC == 0 &&
       a.checkpoint_every <= std::numeric_limits<int>::max() &&
       a.checkpoint_state != nullptr && a.checkpoint_cu_starts != nullptr &&
       a.checkpoint_rows >= 0 && on_line(a.checkpoint_state));
  /* has_initial_state: its own instances, without checkpoints. bf16 rows:
   * device_fits takes them at G = 2 with a bf16 state only. */
  const bool flags = a.has_initial_state != nullptr;
  const bool bf16_rows = ckpt && a.bf16_checkpoint;
  return heads_ok && prefill_sizes_fit(a) && inputs_ok && layout_ok &&
         ckpt_ok && !(flags && ckpt) &&
         device_fits(queue, g, a.bf16_state, ckpt, bf16_rows, false, flags);
}

void launch_prefill(sycl::queue &queue, const PrefillArguments &a) {
  TORCH_INTERNAL_ASSERT(prefill_supported(queue, a),
                        "single-launch GDN prefill launched on a problem it "
                        "does not cover");
  /* At most one work-group per Xe-core; each walks every grid-th unit. */
  const int wgs = static_cast<int>(std::min(prefill_units(a), a.xe_cores));
  if (a.checkpoint_every > 0 && a.bf16_checkpoint)
    detail::submit_bf16_rows_instance(queue, a, wgs);
  else if (a.checkpoint_every > 0)
    detail::submit_checkpoint_instance(queue, a, wgs);
  else if (a.has_initial_state != nullptr)
    detail::submit_flags_instance(queue, a, wgs);
  else if (prefill_l1_reads(a) &&
           device_fits(queue, 3, a.bf16_state, false, false, true))
    detail::submit_l1_instance(queue, a, wgs);
  else
    detail::submit_instance<false>(queue, a, wgs);
}

} // namespace deepklox::gdn::single_launch

namespace FLASH_NAMESPACE::gdn_xe3 {

namespace {

namespace sl = deepklox::gdn::single_launch;

/* A [N, Hv, V, K] state pool of `dtype` with dense slots, sequences stride_0
 * elements apart. */
bool state_pool_supported(const at::Tensor &s, at::ScalarType dtype, int64_t hv,
                          int64_t stride_0) {
  return s.scalar_type() == dtype && s.dim() == 4 && s.size(1) == hv &&
         s.size(2) == sl::kHeadVDim && s.size(3) == sl::kHeadKDim &&
         s.stride(3) == 1 && s.stride(2) == sl::kHeadKDim &&
         s.stride(1) == int64_t(sl::kHeadVDim) * sl::kHeadKDim &&
         s.stride(0) == stride_0;
}

} // namespace

std::optional<sl::PrefillArguments> single_launch_plan(
    sycl::queue &queue, at::Tensor &output, at::Tensor &final_state,
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
    const at::Tensor &g, const at::Tensor &beta, int64_t batch_size,
    int64_t max_seqlen, const std::optional<at::Tensor> &query_start_loc,
    const std::optional<at::Tensor> &initial_state, bool carries_state,
    bool qk_prenormalized, float scale,
    const std::optional<FusedGating> &gating,
    const std::optional<PrefillCheckpoints> &checkpoints, bool require_pays_off,
    std::optional<sl::PrefillArguments> *balance_rejected) {
  const int64_t hv = v.size(1);
  const int64_t stride_0 = final_state.stride(0);
  /* fp32 or bf16, the same for both pools (chunk_gated_delta_rule raises on a
   * mixed pair before this call). */
  const at::ScalarType state_dtype = final_state.scalar_type();
  const bool tensors_ok =
      q.size(2) == sl::kHeadKDim && v.size(2) == sl::kHeadVDim &&
      q.is_contiguous() && k.is_contiguous() && v.is_contiguous() &&
      g.is_contiguous() && beta.is_contiguous() &&
      output.scalar_type() == at::kBFloat16 && output.is_contiguous() &&
      (state_dtype == at::kFloat || state_dtype == at::kBFloat16) &&
      state_pool_supported(final_state, state_dtype, hv, stride_0) &&
      (!initial_state.has_value() ||
       state_pool_supported(initial_state.value(), state_dtype, hv, stride_0));
  if (!tensors_ok)
    return std::nullopt;

  sl::PrefillArguments args;
  args.q = q.const_data_ptr();
  args.k = k.const_data_ptr();
  args.v = v.const_data_ptr();
  args.g = g.const_data_ptr<float>();
  args.beta = beta.const_data_ptr<float>();
  if (gating.has_value()) {
    args.gates_precomputed = false;
    args.A_log = gating->A_log.const_data_ptr<float>();
    args.dt_bias = gating->dt_bias.const_data_ptr<float>();
    args.softplus_beta = gating->softplus_beta;
    args.softplus_threshold = gating->softplus_threshold;
  }
  /* As launch_gdn_prefill: no query_start_loc is one sequence of all of T. */
  if (query_start_loc.has_value()) {
    if (query_start_loc->scalar_type() == at::kLong) {
      args.query_start_loc_i64 = query_start_loc->const_data_ptr<int64_t>();
    } else {
      args.query_start_loc = query_start_loc->const_data_ptr<int>();
    }
  }
  args.batch_size = batch_size;
  args.total_seqlen = q.size(0);
  args.max_seqlen = max_seqlen > 0 ? max_seqlen : 0;
  args.num_k_heads = k.size(1);
  args.num_v_heads = hv;
  args.qk_prenormalized = qk_prenormalized;
  args.scale = scale;
  /* The initial state in its own pool, in place in final_state (copied there
   * when its stride differed), or zeros. */
  args.state_in = !carries_state              ? nullptr
                  : initial_state.has_value() ? initial_state->const_data_ptr()
                                              : final_state.const_data_ptr();
  args.state_out = final_state.data_ptr();
  args.bf16_state = state_dtype == at::kBFloat16;
  args.state_stride_0 = stride_0;
  args.o = output.data_ptr();
  /* As launch_gdn_prefill: a request with no rows stores nothing. */
  if (checkpoints.has_value() && checkpoints->state.size(0) > 0) {
    args.checkpoint_state = checkpoints->state.data_ptr();
    args.bf16_checkpoint = checkpoints->state.scalar_type() == at::kBFloat16;
    args.checkpoint_cu_starts =
        checkpoints->cu_starts.const_data_ptr<int64_t>();
    args.checkpoint_rows = checkpoints->state.size(0);
    args.checkpoint_every = checkpoints->every;
  }
  args.xe_cores = query_sm_count(queue);
  if (!sl::prefill_supported(queue, args))
    return std::nullopt;
  if (!require_pays_off || sl::prefill_pays_off(args))
    return args;
  if (balance_rejected != nullptr && args.max_seqlen > 0) {
    args.max_seqlen = 0;
    if (sl::prefill_pays_off(args))
      *balance_rejected = args;
  }
  return std::nullopt;
}

} // namespace FLASH_NAMESPACE::gdn_xe3
