/***************************************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *this list of conditions and the following disclaimer.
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
 *ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 *LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 *CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 *SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 *INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 *CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 *ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 *POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/
/*! \file
    \brief Adapter for the Xe3.5 (CRI) MoE grouped GEMM.

    Thin host-side adapter that forwards the deepklox `moe_gemm` tensor
    interface onto deepklox's own copy of the sycl-tla MoE application layer
    (csrc/grouped_gemm/xe_3/kernels/moe_grouped_gemm/, include paths rewritten
    only), following its three-step contract: moe_pre_setup once per queue,
    then per launch moe_prepare_kernel and moe_launch_kernel. Unlike the
    reference runner, which times a synchronous launch, moe_launch_kernel only
    queues the kernel on torch's current XPU stream. This header stays
    device-free; the kernels are compiled from the copied
    runner/moe_kernels/*.cpp TUs, which self-register into the shared flavor
    registry at static init.

    Uniform vs dynamic M: deepklox's per-expert row counts live on the device
    and are never read back. uniform_m < 0 means dynamic M -- a MoeRowStats is
    built from A's row count (an upper bound of the rows the counts hold),
    num_tokens and the decode hint (speed heuristics only; the device still
    builds the real plan from the device counts). uniform_m >= 0 means every
    expert has exactly uniform_m rows, enabling the single-kind greedy
    kernels. The counts and the hint are TRUSTED (a caller contract, not
    checked by default for speed): every count must be >= 0, the counts must
    cover at most A's rows (exactly with uniform_m) and match uniform_m when
    it is given. The kernels read the counts on the device; the host never
    sums them. Rows the counts do not cover are neither read nor written, so
    A may be sized for every route while some are dropped. A count that breaks this
    makes the kernel read past A and the scale-A surface and write past the
    output. Only the row total against uniform_m is checked by default;
    DEEPKLOX_MOE_VALIDATE=1 additionally syncs and checks the counts against
    A, the hint and the scale surfaces (debug only).

    options (deepklox::moe::MoeOptions, moe_api.hpp) carries the internal
    probing knobs, forwarded verbatim into moe_prepare_kernel: force_mid
    runs Mid where the K rule gives none, force_no_mid disables mid tiling
    and wins over force_mid, memory_config overrides the detected memory configuration.

    Supported paths: bf16 (no scales); fp8 e4m3 with per-token/per-expert
    (tensor, E8M0), per-tensor/per-expert (tensor, FP32), MX block, or 128x128
    block (FP32) scales; mxfp4 e2m1 (packed
    uint8, MX block scale); W4A8 (fp8 e4m3 A x packed e2m1 B, MX block scale);
    INT4 x INT8 (int8 A x packed s4 B, per-token/per-channel scale).

    Operand convention: A is [Total_M, K] row-major, B is [num_experts, N, K],
    output is contiguous bf16 [Total_M, N]. B must arrive PREPACKED
    (deepklox.prepack_moe_weights_xe3, which runs deepklox::moe::prepack_b) --
    the kernel reads each expert's weight as the DPAS B register image and no
    longer accepts the natural layout. The packed tensor is [E, N, padded K]:
    K is padded to whole DPAS atom groups with zeros, so it matches [E, N, K]
    unless K has a tail. A plain (unprepacked) B is NOT detectable here and
    gives wrong results silently; the only guard is the contiguity check.
    4-bit operands (mxfp4, and the B of W4A8 / INT4 x INT8) are packed
    two-per-byte as uint8, lower K in the low nibble; the logical K is
    recovered on the Python side. Scales arrive already packed into the
    padded device surface the kernel reads, in its store type; this adapter
    does no scale conversion or packing. Two exceptions: fp8_block scales
    arrive in their logical row-major layout (check_fp8_block_scales), and the
    FP32 tensor scales are a one-element A scale and a [num_experts] B scale,
    used as given.
 */
#include <torch/all.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/xpu/XPUFunctions.h>
#include <c10/xpu/XPUStream.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <cute/int_tuple.hpp>  // cute::ceil_div, cute::round_up

// Both headers are host-only: moe_api.hpp carries MoeSetup / moe_pre_setup /
// MoeRowStats / moe_row_stats / MoeOptions / MoePreparedKernel /
// moe_prepare_kernel / moe_launch_kernel; moe_setup_inputs.hpp the per-dtype
// Configs, ScaleKind and VendorTensorMapping.
#include "grouped_gemm/grouped_gemm_interface.h"  // kBlock2dMaxExtent
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/moe_mx_quant.hpp"  // kMxGroup
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_api.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_setup_inputs.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/mxfp4_down/mxfp4_down.h"

// B must arrive prepacked (deepklox.prepack_moe_weights_xe3). The kernel can
// optionally be built to read B unprepacked via the MOE_PREPACKED_B_LOAD_*
// gates; this adapter requires all of them ON (enforced below), since a gate
// OFF would silently read prepacked B as plain and produce wrong results
// with no detectable error. To support plain B, build with the gates off
// (these static_asserts then correctly fail) and stop calling
// prepack_moe_weights_xe3. See deepklox/moe_weights.py for the prepacking
// logic and TestMoeGemmPrepackedB for the host/kernel layout canary.
static_assert(MOE_PREPACKED_B_LOAD_MXFP4 && MOE_PREPACKED_B_LOAD_FP8 &&
                  MOE_PREPACKED_B_LOAD_BF16,
              "xe3 moe_gemm: deepklox prepacks B for every dtype; build with the "
              "MOE_PREPACKED_B_LOAD_* gates on (the MoE code's default). Plain "
              "(non-prepacked) B needs these flags = 0.");
static_assert(MOE_PREPACKED_B_ATOM_GROUP_BF16 == 2 && MOE_PREPACKED_B_ATOM_GROUP_FP8 == 1,
              "xe3 moe_gemm: deepklox.moe_weights packs bf16 with K-atom group 2, fp8 with 1");

#pragma clang diagnostic ignored "-Wpass-failed"
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

namespace deepklox::moe::kernel {

namespace detail {

inline bool env_flag(const char* name) {
  const char* v = std::getenv(name);
  return v != nullptr && v[0] != '\0' && std::string(v) != "0";
}

// DEEPKLOX_MOE_VALIDATE=1: host-side validation of the device counts (one
// stream sync per call). Read per call (a getenv is negligible next to the
// launch) so it can be toggled at runtime, e.g. by tests.
inline bool validate_enabled() {
  return env_flag("DEEPKLOX_MOE_VALIDATE");
}

// MoeSetup is one Xe core count/memory probe plus one tile counter, done once
// per QUEUE and kept for the process lifetime (the counter must outlive every
// launch that might read it). The counter is a {2} int32 torch tensor on the
// queue's device, allocated through torch rather than sycl::malloc_device,
// and kept alive in this same per-queue slot (MoeQueueSetup) so it is never
// freed while a launch could still read it. Keyed by queue identity, not
// device index: the tile-counter contract is one counter per in-order queue,
// and torch hands out several queues per device. sycl::queue has reference
// semantics, so std::hash/operator== compare the underlying queue, not this
// handle.
struct MoeQueueSetup {
  torch::Tensor tile_counter;  // {2} int32, zeroed, on the queue's device
  deepklox::moe::MoeSetup setup;
};

inline deepklox::moe::MoeSetup& moe_setup_for_queue(sycl::queue& queue, int64_t device_index) {
  static std::mutex mutex;
  static std::unordered_map<sycl::queue, MoeQueueSetup> setups;
  std::lock_guard<std::mutex> lock(mutex);
  auto it = setups.find(queue);
  if (it == setups.end()) {
    torch::Tensor tile_counter = torch::zeros(
        {2}, torch::dtype(torch::kInt32).device(at::kXPU, device_index));
    deepklox::moe::MoeSetup setup =
        deepklox::moe::moe_pre_setup(queue, tile_counter.data_ptr<int32_t>());
    it = setups.emplace(queue, MoeQueueSetup{std::move(tile_counter), setup}).first;
  }
  return it->second.setup;
}

// Erased VendorTensorMapping, so device pointers can be handed to
// moe_prepare_kernel without naming the dtype's Config here: every field is a
// pointer, a plain int/bool or MoeBias (a pointer, an enum and a bool), so this
// instantiation is layout-compatible with any other regardless of element type.
using ErasedVendorTensorMapping =
    deepklox::moe::VendorTensorMapping<std::byte, std::byte, std::byte, std::byte>;

// The kernel's view of the [num_experts, N] epilogue bias (grouped_gemm.cpp checked its dtype,
// shape, device and width). Block 2D loads need every expert row 64 B aligned; otherwise plain
// loads (moe_bias_columns).
inline deepklox::moe::kernel::MoeBias moe_bias_view(const at::Tensor& bias, int64_t N) {
  using deepklox::moe::kernel::MoeBiasType;
  MoeBiasType type = MoeBiasType::Fp32;
  if (bias.scalar_type() == at::kBFloat16) {
    type = MoeBiasType::Bf16;
  } else if (bias.scalar_type() == at::kHalf) {
    type = MoeBiasType::Fp16;
  }
  const bool block_2d = reinterpret_cast<std::uintptr_t>(bias.data_ptr()) % 64 == 0 &&
                        N * deepklox::moe::kernel::moe_bias_element_bytes(type) % 64 == 0;
  return {bias.data_ptr(), type, block_2d};
}

// Select and launch the flavor for `dtype` on torch's current XPU queue,
// through the shared moe_prepare_kernel. Only device pointers and shape
// scalars go in; the per-expert counts stay on the device.
inline void run_selected_tile(
    const char* dtype,
    const at::Tensor& A,
    const at::Tensor& B,
    const c10::optional<at::Tensor>& a_scale,
    const c10::optional<at::Tensor>& b_scale,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& output,
    const at::Tensor& counts_dev,
    int64_t N,
    int64_t K,
    int64_t num_experts,
    int64_t uniform_m,
    int64_t num_tokens,
    int64_t decode,
    deepklox::moe::MoeOptions const& options,
    bool fp16_scales,
    const c10::optional<at::Tensor>& out_scale,
    const c10::optional<at::Tensor>& out_scale_desc,
    bool out_scale_ocp) {
  using namespace deepklox::moe;

  const int64_t device_index = A.device().index();
  sycl::queue& queue = at::xpu::getCurrentXPUStream(device_index).queue();
  MoeSetup& setup = moe_setup_for_queue(queue, device_index);

  // MoeRowStats for this launch, built from what the caller already knows
  // (file comment: Uniform vs dynamic M).
  MoeRowStats rows;
  if (uniform_m < 0) {
    const int64_t total_rows = A.size(0);
    rows.is_dynamic_m = true;
    rows.total_rows = static_cast<int>(total_rows);
    // Without the device counts: one expert may hold every row, and no more
    // than num_tokens (a token routes to an expert at most once). max_rows
    // only picks the decode plan, so the decode hint may override it.
    // bf16 at 256 <= K <= 384 and N >= 2560 keeps the general kernel past
    // kDecodeMaxRows rows, so the token count does not bound max_rows there.
    const bool bf16_mid_k = A.scalar_type() == at::kBFloat16 && K >= 256 && K <= 384 && N >= 2560;
    int64_t max_rows = num_tokens >= 0 && !bf16_mid_k ? std::min(total_rows, num_tokens) : total_rows;
    if (decode == 1)
      max_rows = std::min<int64_t>(max_rows, kDecodeMaxRows);
    else if (decode == 0)
      max_rows = std::max<int64_t>(max_rows, kDecodeMaxRows + 1);
    rows.max_rows = static_cast<int>(max_rows);
    // Best guess at the tile handout's tile count: kTileRows-row tiles across
    // every row, plus half a tile per active expert (each active expert's
    // last tile is half full on average). Feeds only want_work_stealing's tile estimate
    // (moe_kernel_flavor_select.hpp); never a correctness check.
    rows.row_tiles = total_rows > 0
        ? static_cast<int>(cute::ceil_div(total_rows, MoeRowStats::kTileRows) +
                            std::min(num_experts, total_rows) / 2)
        : 0;
  } else {
    std::vector<int> counts(static_cast<size_t>(num_experts), static_cast<int>(uniform_m));
    rows = moe_row_stats(counts.data(), static_cast<int>(num_experts));
  }

  ErasedVendorTensorMapping tm{};
  tm.num_experts = static_cast<int>(num_experts);
  tm.N = static_cast<int>(N);
  tm.K = static_cast<int>(K);
  tm.scatter_tokens = static_cast<const std::byte*>(A.data_ptr());
  tm.experts_weight = static_cast<const std::byte*>(B.data_ptr());
  tm.packed_scale_a = a_scale.has_value()
      ? static_cast<const std::byte*>(a_scale->data_ptr()) : nullptr;
  tm.packed_scale_b = b_scale.has_value()
      ? static_cast<const std::byte*>(b_scale->data_ptr()) : nullptr;
  tm.y = static_cast<std::byte*>(output.data_ptr());
  tm.experts_token_count = nullptr;  // never read on the host, see the file comment
  tm.experts_token_count_device = counts_dev.data_ptr<int32_t>();
  tm.fp16_scales = fp16_scales;  // INT4 x INT8 only
  if (bias.has_value()) tm.bias = moe_bias_view(*bias, N);  // [num_experts, N]
  if (out_scale.has_value()) {  // output holds the quantized D (grouped_gemm_impl)
    tm.quant_out = output.data_ptr();
    tm.quant_out_scale = out_scale->data_ptr();
    tm.quant_out_scale_desc = out_scale_desc->data_ptr<int32_t>();
    tm.quant_out_scale_ocp = out_scale_ocp;
  }

  std::string error;
  MoePreparedKernel prepared{};
  TORCH_CHECK(
      moe_prepare_kernel(setup, &tm, dtype, rows, options, &prepared, &error),
      "xe3 moe_gemm: ", error);

  moe_launch_kernel(queue, prepared);
}

// Packed scale-surface geometry of a dtype (deepklox::moe::scale_surface_geom of
// the matching host Config): A is one ScaleABlock per expert (round_up(m_g,
// kScaleAlignA) rows of scale_k_store entries, each block 64-byte aligned), B
// is num_experts stripes of padded_scale_n x scale_k_store.
template <class Config>
inline deepklox::moe::ScaleSurfaceGeom scale_geom(int64_t N, int64_t K) {
  return deepklox::moe::scale_surface_geom<Config>(static_cast<int>(N),
                                                  static_cast<int>(K));
}

// The pre-packed scale surfaces (see the file comment): device, contiguous,
// already in the kernel's store type, and sized for the surface geometry. The
// B surface size is exact; the A surface depends on the per-expert padding of
// the device counts, so without them only its bounds are checked:
//   total_m * sks <= numel <= ScaleABlock::max_elems(total_m, E)
// (with uniform_m: the exact size, or moe_permute's max_elems surface). An
// undersized surface would be read out of bounds; this also rejects a surface packed for the
// wrong scale kind (e.g. an MX surface flattened to 1D, which would otherwise
// pick the tensor kernel).
// Returns the A block geometry the kernel uses.
inline deepklox::moe::ScaleABlock check_packed_scales(
    const c10::optional<at::Tensor>& a_scale,
    const c10::optional<at::Tensor>& b_scale,
    at::ScalarType store_type,
    const char* dtype,
    const at::Tensor& A,
    deepklox::moe::ScaleSurfaceGeom geom,
    int64_t total_m,
    int64_t num_experts,
    int64_t uniform_m) {
  TORCH_CHECK(
      a_scale.has_value() && b_scale.has_value(),
      "xe3 moe_gemm ", dtype, " requires a_scale and b_scale");
  TORCH_CHECK(
      a_scale->scalar_type() == store_type &&
          b_scale->scalar_type() == store_type,
      "xe3 moe_gemm ", dtype, " expects packed ", store_type,
      " scales; got a_scale=", a_scale->scalar_type(),
      " b_scale=", b_scale->scalar_type());
  TORCH_CHECK(
      a_scale->device() == A.device() && b_scale->device() == A.device(),
      "pre-packed moe_gemm scales must be on A's XPU device");
  TORCH_CHECK(
      a_scale->is_contiguous() && b_scale->is_contiguous(),
      "pre-packed moe_gemm scales must be contiguous");

  const int64_t sks = geom.scale_k_store;
  const deepklox::moe::ScaleABlock a_block{static_cast<int>(sks),
                                           static_cast<int>(c10::elementSize(store_type))};
  const int64_t b_expected = num_experts * geom.padded_scale_n * sks;
  TORCH_CHECK(
      b_scale->numel() == b_expected,
      "xe3 moe_gemm ", dtype, ": b_scale has ", b_scale->numel(),
      " elements, the packed surface needs num_experts * padded_scale_n * "
      "scale_k_store = ", num_experts, " * ", geom.padded_scale_n, " * ", sks,
      " = ", b_expected);
  const int64_t a_numel = a_scale->numel();
  const int64_t hi = a_block.max_elems<int64_t>(total_m, num_experts);
  TORCH_CHECK(
      hi <= std::numeric_limits<int32_t>::max(),
      "xe3 moe_gemm ", dtype, ": the A scale surface for ", total_m, " rows and ",
      num_experts, " experts can reach ", hi, " elements; its offsets must fit int32");
  if (uniform_m >= 0) {
    const int64_t a_expected = num_experts * a_block.elems<int64_t>(uniform_m);
    TORCH_CHECK(
        a_numel == a_expected || a_numel == hi,
        "xe3 moe_gemm ", dtype, ": a_scale has ", a_numel,
        " elements, the packed surface for uniform_m=", uniform_m, " needs ",
        a_expected, " (or ", hi, ", moe_permute's)");
  } else {
    const int64_t lo = total_m * sks;
    TORCH_CHECK(
        a_numel >= lo && a_numel <= hi && a_numel % a_block.align_elems == 0,
        "xe3 moe_gemm ", dtype, ": a_scale has ", a_numel,
        " elements; a surface of 64-byte aligned per-expert blocks must be a multiple of ",
        a_block.align_elems, " in [", lo, ", ", hi, "]");
  }
  return a_block;
}

// fp8_block scales in their logical row-major layout, as the kernel reads them:
// a_scale float32 [total_m, ceil(K/128)], b_scale float32 [E, ceil(N/128), ceil(K/128)],
// both contiguous on A's device.
inline void check_fp8_block_scales(
    const at::Tensor& a_scale,
    const at::Tensor& b_scale,
    const at::Tensor& A,
    int64_t N,
    int64_t K,
    int64_t total_m,
    int64_t num_experts) {
  using deepklox::moe::kFp8BlockScaleK;
  using deepklox::moe::kFp8BlockScaleN;
  const int64_t sk = (K + kFp8BlockScaleK - 1) / kFp8BlockScaleK;
  const int64_t sn = (N + kFp8BlockScaleN - 1) / kFp8BlockScaleN;
  TORCH_CHECK(
      a_scale.scalar_type() == at::kFloat && a_scale.dim() == 2 && a_scale.size(0) == total_m &&
          a_scale.size(1) == sk && a_scale.is_contiguous(),
      "moe_gemm fp8_block: a_scale must be float32 [total_m, ceil(K/128)] = [", total_m, ", ",
      sk, "] and contiguous, got ", a_scale.scalar_type(), " ", a_scale.sizes());
  TORCH_CHECK(
      b_scale.scalar_type() == at::kFloat && b_scale.dim() == 3 &&
          b_scale.size(0) == num_experts && b_scale.size(1) == sn && b_scale.size(2) == sk &&
          b_scale.is_contiguous(),
      "moe_gemm fp8_block: b_scale must be float32 [num_experts, ceil(N/128), ceil(K/128)] = [",
      num_experts, ", ", sn, ", ", sk, "] and contiguous, got ", b_scale.scalar_type(), " ",
      b_scale.sizes());
  TORCH_CHECK(
      a_scale.device() == A.device() && b_scale.device() == A.device(),
      "moe_gemm fp8_block: a_scale and b_scale must be on A's XPU device");
}

// DEEPKLOX_MOE_VALIDATE=1 only: read the counts back (syncs the stream) and
// check them against everything the kernels trust.
inline void validate_counts_on_host(
    const at::Tensor& m_counts,
    int64_t total_m,
    int64_t uniform_m,
    const c10::optional<at::Tensor>& a_scale,
    deepklox::moe::ScaleABlock a_block) {
  const at::Tensor host = m_counts.to(at::kCPU);
  const int32_t* c = host.data_ptr<int32_t>();
  const int64_t E = host.numel();
  int64_t sum = 0, padded = 0;
  for (int64_t e = 0; e < E; ++e) {
    TORCH_CHECK(c[e] >= 0, "xe3 moe_gemm: m_counts[", e, "] = ", c[e], " < 0");
    TORCH_CHECK(
        c[e] <= total_m, "xe3 moe_gemm: m_counts[", e, "] = ", c[e],
        " exceeds A's ", total_m, " rows");
    TORCH_CHECK(
        uniform_m < 0 || c[e] == uniform_m,
        "xe3 moe_gemm: uniform_m=", uniform_m, " but m_counts[", e, "] = ", c[e]);
    sum += c[e];
    padded += a_block.elems<int64_t>(c[e]);
  }
  TORCH_CHECK(
      sum <= total_m, "xe3 moe_gemm: m_counts sum to ", sum,
      " but A has only ", total_m, " rows");
  // The counts' exact surface, or moe_permute's worst-case one.
  if (a_scale.has_value()) {
    const int64_t worst = a_block.max_elems<int64_t>(total_m, E);
    TORCH_CHECK(
        a_scale->numel() == padded || a_scale->numel() == worst,
        "xe3 moe_gemm: a_scale has ", a_scale->numel(),
        " elements, the counts' padded surface needs ", padded, " (or ", worst,
        ", moe_permute's)");
  }
}

}  // namespace detail

// Forward the deepklox MoE grouped-GEMM call onto the Xe3.5 application
// kernels: map the operand dtypes to the matching dtype tag (see the file
// comment for the supported paths and the uniform_m / options contract),
// then select and launch the flavor.
inline at::Tensor grouped_gemm_impl(
    at::Tensor& A,
    at::Tensor& B,
    const c10::optional<at::Tensor>& a_scale,
    const c10::optional<at::Tensor>& b_scale,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& output,
    at::Tensor& m_counts,
    int64_t N,
    int64_t K,
    int64_t num_experts,
    int64_t uniform_m,
    int64_t num_tokens,
    int64_t decode,
    deepklox::moe::MoeOptions const& options,
    int64_t activation,
    const c10::optional<at::Tensor>& out_scale,
    const c10::optional<at::Tensor>& out_scale_desc,
    bool out_scale_ocp) {
  const auto A_dtype = A.scalar_type();
  const auto B_dtype = B.scalar_type();
  // 4-bit operands arrive packed two-per-byte as uint8, so the stored inner
  // extent is K/2; every other dtype stores one element per K. W4A8 has e4m3 A
  // (K) and e2m1 B (K/2), INT4 x INT8 int8 A (K) and s4 B (K/2).
  const bool is_mxfp4 = (A_dtype == at::kByte && B_dtype == at::kByte);
  const bool is_w4a8 = (A_dtype == at::kFloat8_e4m3fn && B_dtype == at::kByte);
  const bool is_int4_int8 = (A_dtype == at::kChar && B_dtype == at::kByte);
  const int64_t A_K_stored = is_mxfp4 ? K / 2 : K;

  // --- Shape / layout validation (on the deepklox [E, N, K] input) ----------
  // The platform-neutral checks ran in ../grouped_gemm.cpp; these need the
  // Xe3 kernel's types or properties.
  // The kernels write bf16 straight into output's storage: a dtype mismatch or
  // a non-contiguous output (which would be silently written through a copy
  // the caller never sees) is rejected rather than produce garbage.
  // With out_scale the gate/up output is MX quantized in A's format (../grouped_gemm.cpp has
  // checked activation 1 with an MX-capable dtype pair and the output shape).
  const bool quant_out = out_scale.has_value();
  if (quant_out) {
    const at::ScalarType q_type = is_mxfp4 ? at::kByte : at::kFloat8_e4m3fn;
    TORCH_CHECK(
        output.scalar_type() == q_type, "xe3 moe_gemm: a quantized ",
        is_mxfp4 ? "MXFP4 output is uint8 (packed e2m1)" : "MXFP8 output is float8_e4m3fn",
        "; got out dtype ", output.scalar_type());
    TORCH_CHECK(
        (out_scale->scalar_type() == at::kFloat8_e8m0fnu || out_scale->scalar_type() == at::kByte) &&
            out_scale->is_contiguous() && out_scale->device() == A.device(),
        "xe3 moe_gemm: out_scale must be a contiguous float8_e8m0fnu (or uint8) tensor on A's device");
    // [1, n], as gemm2 reads it: a 1D E8M0 a_scale is a tensor scale.
    TORCH_CHECK(out_scale->dim() == 2 && out_scale->size(0) == 1,
                "xe3 moe_gemm: out_scale must be [1, N], the padded MX surface; got ", out_scale->sizes());
    const int64_t scale_k = N / 2 / deepklox::moe::kMxGroup;
    const int64_t max_elems = deepklox::moe::ScaleABlock(static_cast<int>(scale_k), 1)
                                  .max_elems<int64_t>(A.size(0), num_experts);
    TORCH_CHECK(
        max_elems <= std::numeric_limits<int32_t>::max() && out_scale->numel() == max_elems,
        "xe3 moe_gemm: out_scale needs ", max_elems, " elements (the padded A-scale surface of ",
        A.size(0), " rows, ", num_experts, " experts, scale_k ", scale_k, "), got ",
        out_scale->numel());
    TORCH_CHECK(
        out_scale_desc->scalar_type() == at::kInt && out_scale_desc->is_contiguous() &&
            out_scale_desc->dim() == 2 && out_scale_desc->size(0) == 2 &&
            out_scale_desc->size(1) == num_experts + 1 && out_scale_desc->device() == A.device(),
        "xe3 moe_gemm: out_scale_desc must be a contiguous int32 [2, num_experts + 1] tensor on "
        "A's device (moe_a_scale_desc)");
  } else {
    TORCH_CHECK(
        output.scalar_type() == at::kBFloat16,
        "xe3 moe_gemm writes bf16 output; got out dtype ", output.scalar_type());
  }
  // B's K as stored: the prepacked image's padded K (prepacked_b_bytes depends
  // only on the B width).
  const int64_t B_bytes_per_expert =
      B_dtype == at::kByte
          ? deepklox::moe::prepacked_b_bytes<cutlass::float_e2m1_t>(1, N, K)
      : B.element_size() == 1
          ? deepklox::moe::prepacked_b_bytes<cutlass::float_e4m3_t>(1, N, K)
          : deepklox::moe::prepacked_b_bytes<cutlass::bfloat16_t>(1, N, K);
  const int64_t B_K_stored = B_bytes_per_expert / (N * B.element_size());
  // One expert's image is one block-2D surface of 64 B rows; N and K each
  // within the limit can still make it taller than the 24-bit height.
  TORCH_CHECK(
      B_bytes_per_expert / deepklox::moe::kPrepackedBRowBytes <= FLASH_NAMESPACE::kBlock2dMaxExtent,
      "xe3 moe_gemm: the prepacked B image of N=", N, ", K=", K, " is ",
      B_bytes_per_expert / deepklox::moe::kPrepackedBRowBytes,
      " rows per expert, above the block-2D height limit of ",
      FLASH_NAMESPACE::kBlock2dMaxExtent);

  A = A.contiguous();
  // B is the prepacked weight: same nominal shape and expert stride as the
  // plain [E, N, K] weight, used as-is -- no transpose, no copy. A
  // non-contiguous B is rejected rather than copied, since copying it would
  // launch on un-prepacked data.
  TORCH_CHECK(
      B.is_contiguous(),
      "xe3 moe_gemm: B must be the contiguous prepacked weight "
      "(deepklox.prepack_moe_weights_xe3); a non-contiguous B is most likely a "
      "plain-layout weight, which the kernel no longer reads");

  const int A_total_M = static_cast<int>(A.size(0));
  const int A_K = static_cast<int>(A.size(1));
  const int B_K = static_cast<int>(B.size(2));

  TORCH_CHECK(
      A_K == A_K_stored,
      "A.size(1) must match K (K/2 for packed e2m1), got ", A_K, " for K=", K);
  TORCH_CHECK(
      B_K == B_K_stored,
      "B.size(2) must be the prepacked K (K, padded to whole DPAS atom groups; "
      "halved for packed 4-bit) ", B_K_stored, " for K=", K, ", got ", B_K,
      " (deepklox.prepack_moe_weights_xe3)");
  const at::Tensor& counts_dev = m_counts;
  // The quantized store writes output and out_scale while other work-groups still read the inputs.
  if (quant_out) {
    at::assert_no_overlap(output, *out_scale);
    for (const at::Tensor* written : {static_cast<const at::Tensor*>(&output), &*out_scale}) {
      for (const c10::optional<at::Tensor>& read :
           {c10::optional<at::Tensor>(A), c10::optional<at::Tensor>(B), a_scale, b_scale,
            c10::optional<at::Tensor>(m_counts), out_scale_desc}) {
        if (read.has_value()) at::assert_no_overlap(*written, *read);
      }
    }
  }

  // --- Map the operand dtypes to the benchmark's dtype tag ------------------
  using namespace deepklox::moe;
  const char* dtype = nullptr;
  deepklox::moe::ScaleABlock a_block{};  // scale_k 0: no scales (bf16)
  int mxfp4_down_sb_pitch = 0;  // mxfp4: the B-scale surface's padded N
  bool fp16_scales = false;    // INT4 x INT8 with fp16 scales
  if (A_dtype == at::kBFloat16 && B_dtype == at::kBFloat16) {
    TORCH_CHECK(
        !a_scale.has_value() && !b_scale.has_value(),
        "xe3 moe_gemm bf16 path takes no scales");
    // activation 1 (silu, the gate/up GEMM) selects the dtype's gate/up flavors;
    // ../grouped_gemm.cpp has already checked no bias and N even.
    dtype = activation == 1 ? "bf16_moe_gate_up" : "bf16_moe";
  } else if (A_dtype == at::kFloat8_e4m3fn && B_dtype == at::kFloat8_e4m3fn) {
    TORCH_CHECK(
        a_scale.has_value() && b_scale.has_value(),
        "xe3 fp8 moe_gemm requires a_scale and b_scale");
    // fp8 scaling from the scales: FP32 one-element a_scale = per-tensor (raw, b_scale [E]),
    // unless b_scale is 3D; other FP32 = 128x128 block (logical layout, check_fp8_block_scales;
    // one row at K <= 128 also has a one-element a_scale, told apart by its 3D b_scale);
    // E8M0 1D = tensor, 2D = MX (see _pack_moe_scales_xe3).
    ScaleSurfaceGeom geom{};
    if (a_scale->scalar_type() == at::kFloat && a_scale->numel() == 1 && b_scale->dim() != 3) {
      dtype = "fp8_tensor_fp32_moe";
      TORCH_CHECK(
          activation == 0,
          "xe3 moe_gemm ", dtype, ": activation 1 (gate/up) runs mxfp8 or fp8 tensor-scaled "
          "with e8m0 scales, not fp32 tensor scales");
      TORCH_CHECK(
          b_scale->scalar_type() == at::kFloat && b_scale->dim() == 1 &&
              b_scale->numel() == num_experts,
          "xe3 moe_gemm ", dtype, ": b_scale must be fp32 [num_experts=",
          num_experts, "] with a one-element fp32 a_scale; got ",
          b_scale->scalar_type(), " ", b_scale->sizes());
      TORCH_CHECK(
          a_scale->device() == A.device() && b_scale->device() == A.device(),
          "xe3 moe_gemm ", dtype, ": a_scale and b_scale must be on A's XPU device");
      TORCH_CHECK(
          b_scale->is_contiguous(),
          "xe3 moe_gemm ", dtype, ": b_scale must be contiguous");
    } else if (a_scale->scalar_type() == at::kFloat) {
      TORCH_CHECK(
          activation == 0,
          "xe3 moe_gemm: activation 1 (gate/up) runs mxfp8 or fp8 tensor-scaled, not fp8_block");
      dtype = "fp8_block_moe";
      detail::check_fp8_block_scales(*a_scale, *b_scale, A, N, K, A_total_M, num_experts);
    } else if (a_scale->dim() == 1) {
      // activation 1 (silu, the gate/up GEMM) selects the registry's fp8 tensor-scaled
      // gate/up flavor (../grouped_gemm.cpp has already checked a_scale/b_scale are present
      // and N even); the per-expert B scale has nothing to interleave (one value, not one
      // per N row), so pack_moe_scales_xe3(gate_up=True, is_tensor=True) is a no-op there.
      TORCH_CHECK(!quant_out, "xe3 moe_gemm: a quantized output needs MX scales, not fp8 tensor scales");
      dtype = activation == 1 ? "fp8_tensor_moe_gate_up" : "fp8_tensor_moe";
      geom = detail::scale_geom<Fp8TensorE4m3Config>(N, K);
    } else {
      // activation 1 (silu, the gate/up GEMM) selects the registry's mxfp8 gate/up flavor
      // (../grouped_gemm.cpp has already checked a_scale/b_scale are present and N even).
      dtype = activation == 1 ? "mxfp8_e4m3_moe_gate_up" : "mxfp8_e4m3_moe";
      geom = detail::scale_geom<MxFp8E4m3Config>(N, K);
    }
    if (geom.scale_k_store > 0)   // the packed E8M0 surfaces
      a_block = detail::check_packed_scales(a_scale, b_scale, at::kFloat8_e8m0fnu, dtype, A,
                                            geom, A_total_M, num_experts, uniform_m);
  } else if (is_mxfp4) {
    dtype = activation == 1 ? "mxfp4_moe_gate_up" : "mxfp4_moe";
    const ScaleSurfaceGeom geom = detail::scale_geom<MxFp4E2m1Config>(N, K);
    a_block = detail::check_packed_scales(a_scale, b_scale, at::kFloat8_e8m0fnu, dtype, A,
                                geom, A_total_M, num_experts, uniform_m);
    mxfp4_down_sb_pitch = int(geom.padded_scale_n);
  } else if (is_w4a8) {
    dtype = activation == 1 ? "mxfp4_mxfp8_moe_gate_up" : "mxfp4_mxfp8_moe";
    const ScaleSurfaceGeom geom = detail::scale_geom<MxFp4MxFp8Config>(N, K);
    a_block = detail::check_packed_scales(a_scale, b_scale, at::kFloat8_e8m0fnu, dtype, A,
                                geom, A_total_M, num_experts, uniform_m);
  } else if (is_int4_int8) {
    dtype = "int4_int8_moe";
    // The K loop sums exact int8 x int8 products into an int32 accumulator (s4
    // weights are widened x16, undone at the store), so |product| <= 128 * 128
    // and K * 16384 must stay below 2^31.
    constexpr int64_t kInt4Int8MaxK = ((int64_t(1) << 31) - 1) / (128 * 128);
    TORCH_CHECK(
        K <= kInt4Int8MaxK, "xe3 moe_gemm ", dtype, ": K=", K, " exceeds ",
        kInt4Int8MaxK, ", the largest K whose int8 x int8 products fit the int32 "
        "accumulator (128 * 128 * K < 2^31)");
    TORCH_CHECK(
        a_scale.has_value(), "xe3 moe_gemm ", dtype, " requires a_scale and b_scale");
    fp16_scales = a_scale->scalar_type() == at::kHalf;
    const ScaleSurfaceGeom geom = detail::scale_geom<Int4Int8Config>(N, K);
    a_block = detail::check_packed_scales(a_scale, b_scale, fp16_scales ? at::kHalf : at::kFloat,
                                dtype, A, geom, A_total_M, num_experts, uniform_m);
    // activation 1 (silu, the gate/up GEMM) selects the registry's int4_int8 gate/up flavor,
    // once the checks above (base dtype name) have passed.
    if (activation == 1) dtype = "int4_int8_moe_gate_up";
  } else {
    TORCH_CHECK(
        false,
        "xe3 moe_gemm supports bf16 (A=bf16,B=bf16), fp8-e4m3 tensor (E8M0 or "
        "FP32) / mxfp8 / 128x128 block (A=fp8_e4m3,B=fp8_e4m3), mxfp4 (A=uint8,B=uint8 "
        "packed e2m1), W4A8 (A=fp8_e4m3,B=uint8 packed e2m1) and INT4 x INT8 "
        "(A=int8,B=uint8 packed s4) only; got A=",
        A_dtype, " B=", B_dtype);
  }

  if (detail::validate_enabled())
    detail::validate_counts_on_host(
        m_counts, A_total_M, uniform_m,
        a_block.scale_k > 0 ? a_scale : c10::optional<at::Tensor>{}, a_block);

  // mxfp4 down (no activation, no bias) with dynamic M on the mxfp4_down kernels, unless a
  // probing option or the decode hint is set: those only the main path honours.
  const bool overridden =
      options.force_mid || options.force_no_mid || options.memory_config != deepklox::moe::kMemoryConfigDetect || decode >= 0;
  if (is_mxfp4 && activation == 0 && !bias.has_value() && !overridden && uniform_m < 0 &&
      mxfp4_down::run(detail::moe_setup_for_queue(
                          at::xpu::getCurrentXPUStream(A.device().index()).queue(),
                          A.device().index())
                          .device,
                      A, B, *a_scale, *b_scale, output, counts_dev, N, K, num_experts,
                      num_tokens, mxfp4_down_sb_pitch))
    return output;

  // No rows: nothing to quantize (the empty output has no data pointer to store to).
  if (quant_out && A_total_M == 0) return output;
  // A quantized output runs the dtype's gate/up_quant flavor (its own tiles and store).
  const std::string flavor_dtype = quant_out ? std::string(dtype) + "_quant" : std::string(dtype);
  detail::run_selected_tile(
      flavor_dtype.c_str(), A, B, a_scale, b_scale, bias, output, counts_dev, N, K, num_experts,
      uniform_m, num_tokens, decode, options, fp16_scales, out_scale, out_scale_desc,
      out_scale_ocp);
  return output;
}

}  // namespace deepklox::moe::kernel
