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

/* The single launch with the conv inside (SingleLaunchConvPrefillKernel), in
 * a translation unit of its own: IGC compiles a unit's kernels as one module,
 * and beside these the plain single-launch kernels compile to other code. */

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <utility>

#include <sycl/sycl.hpp>
#include <torch/all.h>

#include "gdn/kernels/gdn_attention/xe35_single_launch_prefill.hpp"
#include "gdn/kernels/gdn_attention/xe35_single_launch_prefill_kernels.hpp"
#include "gdn_prefill_single_launch_conv_xe3.h"

namespace FLASH_NAMESPACE::gdn_xe3 {

namespace {

namespace sl = deepklox::gdn::single_launch;
namespace sld = sl::detail;

constexpr int kG = 2;

bool on_line(const void *p) { return reinterpret_cast<uintptr_t>(p) % 64 == 0; }
// The consumers' v conv reads 16 channels (32 B) per row as one vector.
bool on_run(const void *p) { return reinterpret_cast<uintptr_t>(p) % 32 == 0; }

template <class StateT> bool instance_fits(sycl::queue &queue) {
  using K = sld::SingleLaunchConvPrefillKernel<kG, sld::kRingSlots, StateT>;
  static std::mutex mutex;
  static std::optional<std::pair<sycl::device, bool>> known;
  const sycl::device dev = queue.get_device();
  std::lock_guard<std::mutex> lock(mutex);
  if (known && known->first == dev)
    return known->second;
  bool fits = false;
  try {
    const auto id = sycl::get_kernel_id<K>();
    const size_t max_wg =
        sycl::get_kernel_bundle<sycl::bundle_state::executable>(
            queue.get_context(), {dev}, {id})
            .get_kernel(id)
            .template get_info<
                sycl::info::kernel_device_specific::work_group_size>(dev);
    fits = dev.get_info<sycl::info::device::local_mem_size>() >=
               size_t(K::kSlmBytes + 64) &&
           max_wg >= size_t(sld::kWgSize);
  } catch (const sycl::exception &) {
    fits = false;
  }
  known.emplace(dev, fits);
  return fits;
}

bool bf16_tensor(const at::Tensor &t) {
  return t.scalar_type() == at::kBFloat16;
}

// q/k tiles per producer (ConvIn::split): two for each of the 12 K-side and
// 4 head producers.
constexpr uint64_t kConvSplit = 0x2222222222222222ull;
constexpr int kConvKProducers = 12;
constexpr int kConvHeadProducers = sld::kConvProducers - kConvKProducers;
static_assert(2 * sld::kConvProducers == sld::kConvUnits,
              "two q/k tiles per producer");

} // namespace

// Where auto takes the fused kernel, per K-head count at V/K ratio 2: the most
// chunks of the longest sequence (fp32 / bf16 state; none for fp32 at 16 K
// heads, which a batch without initial state does not win), the fewest
// (sequence, K head) units, and from fill_min_units units
// on the least share (percent) of real rows in the padded chunks. Its conv
// works per 64-token chunk, so padded rows cost as much as real ones.
struct FusedConvCell {
  int64_t k_heads;
  int64_t max_chunks_fp32;
  int64_t max_chunks_bf16;
  int64_t min_units;
  int64_t min_fill_pct;
  int64_t fill_min_units;
};
inline constexpr FusedConvCell kFusedConvCells[] = {
    {16, 0, 1, 64, 90, 0},
    {8, 2, 2, 0, 50, 256},
    {4, 2, 2, 0, 50, 256},
};

namespace {
const char *conv_in_single_launch_env() {
  const char *v = std::getenv("DEEPKLOX_GDN_CONV_IN_SINGLE_LAUNCH");
  return v != nullptr && v[0] != '\0' ? v : nullptr;
}
} // namespace

bool conv_in_single_launch_forced_on() {
  const char *v = conv_in_single_launch_env();
  return v != nullptr && std::string(v) != "0";
}

bool conv_in_single_launch_pays_off(const sl::PrefillArguments &a,
                                    bool forced) {
  if (const char *v = conv_in_single_launch_env())
    return std::string(v) != "0";
  if (forced || a.batch_size < 1 || a.max_seqlen <= 0 ||
      a.num_v_heads != kG * a.num_k_heads)
    return false;
  for (const FusedConvCell &c : kFusedConvCells) {
    if (c.k_heads != a.num_k_heads)
      continue;
    const int64_t units = a.batch_size * a.num_k_heads;
    // No sequence has more chunks than the longest: a bound on the padded rows.
    const int64_t chunks =
        (std::min(a.max_seqlen, a.total_seqlen) + sl::kChunkTokens - 1) /
        sl::kChunkTokens;
    return units >= c.min_units &&
           chunks <= (a.bf16_state ? c.max_chunks_bf16 : c.max_chunks_fp32) &&
           (units < c.fill_min_units ||
            100 * a.total_seqlen >=
                c.min_fill_pct * a.batch_size * chunks * sl::kChunkTokens);
  }
  return false;
}

bool run_conv_in_single_launch(
    sycl::queue &queue, const sl::PrefillArguments &a, const at::Tensor &x,
    const at::Tensor &weight, const std::optional<at::Tensor> &weight_tap_major,
    const std::optional<at::Tensor> &bias, const at::Tensor &mixed_ba,
    at::Tensor &conv_states, const std::optional<at::Tensor> &cache_indices,
    const std::optional<at::Tensor> &has_initial_state, bool use_silu) {
  constexpr int64_t kIntMax = std::numeric_limits<int>::max();
  const int64_t hk = a.num_k_heads, hv = a.num_v_heads;
  if (hk < 1 || hv != kG * hk || a.checkpoint_every != 0 || x.dim() != 2)
    return false;
  const int64_t dim = x.size(0), total = x.size(1);
  if (dim != 2 * hk * sl::kHeadKDim + hv * sl::kHeadVDim ||
      total != a.total_seqlen || weight.dim() != 2 ||
      weight.size(1) != sld::kConvW || !bf16_tensor(x) ||
      !bf16_tensor(mixed_ba) || !bf16_tensor(conv_states) || dim > kIntMax)
    return false;
  // x is logical [dim, T]: 2D block rows of T, channels stride-1.
  const int64_t pitch = total > 1 ? x.stride(1) : dim;
  if (x.stride(0) != 1 || pitch < dim || pitch % 16 != 0 ||
      !on_line(x.const_data_ptr()) || total > sl::kMaxBlockRows ||
      pitch * 2 > sl::kMaxBlockPitchBytes)
    return false;
  if (conv_states.dim() != 3 || conv_states.size(1) != dim ||
      conv_states.size(2) < sld::kConvW - 1 || conv_states.stride(1) != 1 ||
      conv_states.stride(0) % 16 != 0 || conv_states.stride(2) % 16 != 0 ||
      !on_run(conv_states.const_data_ptr()))
    return false;
  if (mixed_ba.dim() != 2 || mixed_ba.size(0) != total ||
      mixed_ba.size(1) != 2 * hv || mixed_ba.stride(1) != 1)
    return false;
  if (bias.has_value() &&
      (!bf16_tensor(*bias) || !bias->is_contiguous() || bias->numel() != dim ||
       !on_run(bias->const_data_ptr())))
    return false;
  const at::Tensor wt = weight_tap_major.has_value() ? weight_tap_major.value()
                                                     : weight.t().contiguous();
  if (!bf16_tensor(wt) || !wt.is_contiguous() || wt.dim() != 2 ||
      wt.size(0) != sld::kConvW || wt.size(1) != dim ||
      !on_run(wt.const_data_ptr()))
    return false;
  // The conv kernel reads has_initial_state itself: check the plain problem.
  auto plain = a;
  plain.has_initial_state = nullptr;
  if (!sl::prefill_supported(queue, plain) ||
      !(a.bf16_state ? instance_fits<sld::T>(queue)
                     : instance_fits<float>(queue)))
    return false;

  // One work-group per Xe-core at most, each over units (sequence, K head).
  const int wgs = static_cast<int>(std::min(a.batch_size * hk, a.xe_cores));
  at::Tensor ring = at::empty(
      {int64_t(wgs) * sld::kConvSlots * sld::kRingSlotElems}, x.options());
  sld::ConvIn c{};
  c.x = static_cast<const sld::T *>(x.const_data_ptr());
  c.x_row = pitch;
  c.x_rows = static_cast<int>(total);
  c.w = static_cast<const sld::T *>(wt.const_data_ptr());
  c.bias = bias.has_value()
               ? static_cast<const sld::T *>(bias->const_data_ptr())
               : nullptr;
  c.state = static_cast<sld::T *>(conv_states.data_ptr());
  c.st_slot = conv_states.stride(0);
  c.st_tap = conv_states.stride(2);
  c.num_slots = static_cast<int>(std::min(conv_states.size(0), kIntMax));
  c.slots = cache_indices.has_value() ? cache_indices->const_data_ptr<int>()
                                      : nullptr;
  c.has_init = has_initial_state.has_value()
                   ? has_initial_state->const_data_ptr<bool>()
                   : nullptr;
  c.ba = static_cast<const sld::T *>(mixed_ba.const_data_ptr());
  c.ba_row = mixed_ba.stride(0);
  c.ring = static_cast<sld::T *>(ring.data_ptr());
  c.dim = static_cast<int>(dim);
  c.act = use_silu ? sld::kConvActSilu : sld::kConvActNone;
  c.split = kConvSplit;
  c.n_kprod = kConvKProducers;
  c.n_hprod = kConvHeadProducers;
  if (a.bf16_state)
    sld::submit_conv_prefill<kG, sld::kRingSlots, sld::T>(queue, a, c, wgs);
  else
    sld::submit_conv_prefill<kG, sld::kRingSlots, float>(queue, a, c, wgs);
  return true;
}

} // namespace FLASH_NAMESPACE::gdn_xe3
