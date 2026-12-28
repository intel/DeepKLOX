/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#include <type_traits>

#include <torch/all.h>

#include "grouped_gemm_xe3.h"
#include "grouped_gemm_xe3_interface.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_api.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_setup_inputs.hpp"

// The MoE device kernels are not emitted here: setup.py compiles the copied
// flavor TUs (csrc/grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_kernels/
// *.cpp), each registering its Config into the shared flavor registry that
// grouped_gemm_impl selects from.

namespace FLASH_NAMESPACE::moe_xe3 {

namespace {

// The one place that maps deepklox.moe_probe's MidTiling / MemoryConfig int values onto the
// runner's own deepklox::moe::MoeOptions, so Python never sees that internal struct.
// ../grouped_gemm.cpp has range-checked both.
deepklox::moe::MoeOptions make_moe_options(int64_t mid_tiling, int64_t memory_config) {
  deepklox::moe::MoeOptions options;
  options.force_mid = (mid_tiling == 1);
  options.force_no_mid = (mid_tiling == 2);
  options.memory_config = static_cast<int>(memory_config);
  return options;
}

} // namespace

torch::Tensor moe_gemm(
    torch::Tensor A,
    torch::Tensor B,
    const c10::optional<at::Tensor>& a_scale,
    const c10::optional<at::Tensor>& b_scale,
    const c10::optional<at::Tensor>& bias,
    torch::Tensor output,
    torch::Tensor m_counts,
    int64_t N,
    int64_t K,
    int64_t num_experts,
    int64_t uniform_m,
    int64_t mid_tiling,
    int64_t memory_config,
    int64_t activation,
    int64_t num_tokens,
    int64_t decode,
    const c10::optional<at::Tensor>& out_scale,
    const c10::optional<at::Tensor>& out_scale_desc,
    int64_t out_scale_rule) {
  return deepklox::moe::kernel::grouped_gemm_impl(
      A,
      B,
      a_scale,
      b_scale,
      bias,
      output,
      m_counts,
      N,
      K,
      num_experts,
      uniform_m,
      num_tokens,
      decode,
      make_moe_options(mid_tiling, memory_config),
      activation,
      out_scale,
      out_scale_desc,
      out_scale_rule == 1);
}

// Packs b ([E, N, K], or [E, N, K/2] uint8 of e2m1 two per byte, lower K in
// the low nibble) into the image the Xe3 kernel reads, via deepklox::moe::
// prepack_b. Returns a tensor of shape [E, N, padded K]: K is padded to whole
// atom groups with zeros, so it matches b's shape unless K has a tail.
// e4m3_activations (W4A8, e2m1 b) / int8_activations (INT4 x INT8, s4 b): the
// kernel converts the 4-bit b to the 8-bit DPAS operand in registers, so each
// packed dword also gets the bit placement that conversion expects (see
// cute::Xe_Dequantize_B<...>::place).
// ../grouped_gemm.cpp has checked the arguments, including that E fits in
// int32 and that N and K are within the block-2D limit of 2^24 (so the K
// doubling below for packed 4-bit b cannot overflow int). The packed image's
// height (N * padded K rows of 64 B per expert) is checked here. gate_up: the fused gate/up
// GEMM's image (prepack_b<..., GateUp>).
torch::Tensor moe_prepack_b(torch::Tensor b, bool e4m3_activations, bool int8_activations,
                            bool gate_up) {
  const int num_experts = static_cast<int>(b.size(0));
  const int N = static_cast<int>(b.size(1));
  const int stored_k = static_cast<int>(b.size(2));
  const bool four_bit = b.scalar_type() == torch::kUInt8;  // two per byte
  const int K = four_bit ? 2 * stored_k : stored_k;
  sycl::queue& queue = at::xpu::getCurrentXPUStream(b.device().index()).queue();
  auto pack_for = [&](auto weight, auto activation, auto gate_up_order) {
    using Element = decltype(weight);
    const std::size_t image_bytes =
        deepklox::moe::prepacked_b_bytes<Element>(num_experts, N, K);
    const int64_t rows_per_expert =
        deepklox::moe::prepacked_b_bytes<Element>(1, N, K) / deepklox::moe::kPrepackedBRowBytes;
    TORCH_CHECK(
        rows_per_expert <= kBlock2dMaxExtent,
        "moe_prepack_b: the packed image of N=", N, ", K=", K, " is ", rows_per_expert,
        " rows per expert, above the block-2D height limit of ", kBlock2dMaxExtent);
    b = b.contiguous();  // after the check: an oversized view is never copied
    torch::Tensor packed = torch::empty(
        {num_experts, N,
         static_cast<int64_t>(image_bytes / (std::size_t(num_experts) * N * b.element_size()))},
        b.options());
    deepklox::moe::prepack_b<Element, cutlass::layout::ColumnMajor, decltype(activation),
                             decltype(gate_up_order)::value>(
        queue, packed.data_ptr(), packed.nbytes(), b.data_ptr(), num_experts, N, K);
    return packed;
  };
  auto pack = [&](auto weight, auto activation) {
    return gate_up ? pack_for(weight, activation, std::true_type{})
                   : pack_for(weight, activation, std::false_type{});
  };
  try {
    if (four_bit && e4m3_activations)  // W4A8 e2m1
      return pack(cutlass::float_e2m1_t{}, cutlass::float_e4m3_t{});
    if (four_bit && int8_activations)  // INT4 x INT8 s4
      return pack(cutlass::int4b_t{}, int8_t{});
    if (four_bit)                      // e2m1, two per byte
      return pack(cutlass::float_e2m1_t{}, cutlass::float_e2m1_t{});
    if (b.element_size() == 1)         // fp8: the pack moves whole bytes
      return pack(cutlass::float_e4m3_t{}, cutlass::float_e4m3_t{});
    if (b.element_size() == 2)         // bf16 / fp16: whole 16-bit elements
      return pack(cutlass::bfloat16_t{}, cutlass::bfloat16_t{});
  } catch (std::runtime_error const& e) {
    TORCH_CHECK(false, e.what());
  }
  TORCH_CHECK(false, "moe_prepack_b: unsupported expert weight dtype ", b.scalar_type());
}

// The value moe_gemm's own per-queue setup holds (kernel::detail::moe_setup_for_queue), so the test checks
// the cache the launches read, not a second probe.
int64_t moe_memory_config(int64_t device_index) {
  sycl::queue& queue = at::xpu::getCurrentXPUStream(device_index).queue();
  return deepklox::moe::kernel::detail::moe_setup_for_queue(queue, device_index).device.memory_config ==
                 deepklox::moe::MemoryConfig::kSmall
             ? deepklox::moe::kMemoryConfigSmall
             : deepklox::moe::kMemoryConfigLarge;
}

} // namespace FLASH_NAMESPACE::moe_xe3
