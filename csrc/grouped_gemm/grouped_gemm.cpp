/******************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * MoE grouped-GEMM: platform-neutral torch entry points.
 *
 * moe_gemm / moe_prepack_b here hold the argument checks that use only torch
 * tensor properties and the scalar arguments (no cutlass types), then
 * dispatch to the Xe3p backend (xe_3/grouped_gemm_xe3.{h,cpp}, namespace
 * moe_xe3). Checks that need cutlass types (prepacked-B byte geometry, dtype
 * tag mapping, scale-surface checks, ...) stay in the Xe3p backend.
 ******************************************************************************/

#include <algorithm>
#include <cstdint>

#include <torch/all.h>

#include "../namespace_config.h"
#include "../utils.h"
#include "grouped_gemm_interface.h"
#ifdef XPU_ENABLED_XE3P
#include "xe_3/grouped_gemm_xe3.h"
#endif

namespace FLASH_NAMESPACE {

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
  // --- Platform-neutral shape / layout validation (on the deepklox [E, N, K]
  // input) ---------------------------------------------------------------
  TORCH_CHECK(activation == 0 || activation == 1,
              "moe_gemm: activation must be 0 (none) or 1 (silu, the gate/up GEMM), got ",
              activation);
  const bool gate_up = activation == 1;
  // gate/up runs bf16 (no scales), or any scaled dtype but fp8_block (128x128 software block
  // scales, not supported): mxfp8 or fp8 tensor-scaled (e4m3 A and B), mxfp4 (packed e2m1 A
  // and B), W4A8 (e4m3 A, packed e2m1 B) or INT4 x INT8 (int8 A, packed s4 B). The exact scale
  // kind (MX vs fp8 tensor vs fp8_block for e4m3/e4m3) is picked below, from a_scale's own
  // dtype and rank, the same way the plain GEMM's is; fp8_block is rejected there.
  const bool gate_up_bf16 =
      gate_up && A.scalar_type() == at::kBFloat16 && B.scalar_type() == at::kBFloat16;
  const bool gate_up_fp8 =
      gate_up && A.scalar_type() == at::kFloat8_e4m3fn && B.scalar_type() == at::kFloat8_e4m3fn;
  const bool gate_up_mxfp4 =
      gate_up && A.scalar_type() == at::kByte && B.scalar_type() == at::kByte;
  const bool gate_up_w4a8 =
      gate_up && A.scalar_type() == at::kFloat8_e4m3fn && B.scalar_type() == at::kByte;
  const bool gate_up_int4_int8 =
      gate_up && A.scalar_type() == at::kChar && B.scalar_type() == at::kByte;
  TORCH_CHECK(!gate_up || gate_up_bf16 || gate_up_fp8 || gate_up_mxfp4 || gate_up_w4a8 ||
                  gate_up_int4_int8,
              "moe_gemm: activation 1 (gate/up) needs bf16, fp8-e4m3 (mxfp8 or fp8 tensor-scaled), "
              "mxfp4 (A=uint8,B=uint8 packed e2m1), W4A8 (A=fp8_e4m3,B=uint8 packed e2m1) or "
              "INT4 x INT8 (A=int8,B=uint8 packed s4) A and B, got A=", A.scalar_type(),
              " B=", B.scalar_type());
  TORCH_CHECK(!gate_up_bf16 || (!a_scale.has_value() && !b_scale.has_value()),
              "moe_gemm: activation 1 (gate/up) bf16 takes no scales");
  TORCH_CHECK(!(gate_up_fp8 || gate_up_mxfp4 || gate_up_w4a8 || gate_up_int4_int8) ||
                  (a_scale.has_value() && b_scale.has_value()),
              "moe_gemm: activation 1 (gate/up) scaled dtypes require a_scale and b_scale");
  TORCH_CHECK(!gate_up || !bias.has_value(), "moe_gemm: activation 1 (gate/up) takes no bias");
  // MX quantized gate/up output: e4m3 bytes for an e4m3 A (mxfp8, W4A8), packed e2m1 for
  // mxfp4, with the e8m0 scales in gemm2's padded A-scale surface (out_scale, out_scale_desc).
  // The bf16 store's 64 B line rules below do not apply to it.
  const bool quant_out = out_scale.has_value();
  TORCH_CHECK(quant_out == out_scale_desc.has_value(), "moe_gemm: out_scale and out_scale_desc go together");
  TORCH_CHECK(out_scale_rule == 0 || (out_scale_rule == 1 && quant_out && gate_up_mxfp4),
              "moe_gemm: out_scale_rule must be 0 (ceil), or 1 (OCP) with an mxfp4 out_scale; got ",
              out_scale_rule);
  TORCH_CHECK(!quant_out || gate_up_fp8 || gate_up_mxfp4 || gate_up_w4a8,
              "moe_gemm: out_scale (a quantized output) needs activation 1 (gate/up) with mxfp8, "
              "mxfp4 or W4A8 A and B");
  TORCH_CHECK(A.is_xpu(), "A must be an XPU tensor");
  TORCH_CHECK(B.device() == A.device(), "B must be on A's device");
  TORCH_CHECK(A.dim() == 2, "A must be 2D [Total_M, K]");
  TORCH_CHECK(B.dim() == 3, "B must be 3D [num_experts, N, K]");
  TORCH_CHECK(output.dim() == 2,
              "output must be 2D [Total_M, N] ([Total_M, N / 2] for activation 1)");
  TORCH_CHECK(output.device() == A.device(), "output must be on A's device");
  TORCH_CHECK(output.is_contiguous(), "output must be contiguous");
  TORCH_CHECK(N > 0 && N <= INT32_MAX && K > 0 && K <= INT32_MAX,
              "N and K must be positive int32 values");
  TORCH_CHECK(!gate_up || N % 2 == 0, "moe_gemm: activation 1 (gate/up) needs N even, got N=", N);
  // The output width: N for the plain GEMM, N / 2 (gate paired with up) for gate/up.
  const int64_t output_N = gate_up ? N / 2 : N;
  TORCH_CHECK(!quant_out || output_N % 32 == 0,
              "moe_gemm: a quantized output needs N / 2 a multiple of the 32-column MX group, got N=", N);
  // output's columns: packed e2m1 holds two per byte.
  const int64_t stored_N = quant_out && gate_up_mxfp4 ? output_N / 2 : output_N;
  TORCH_CHECK(num_experts > 0 && num_experts <= INT32_MAX,
              "num_experts must be a positive int32 value");
  TORCH_CHECK(K <= kBlock2dMaxExtent / A.element_size(),
              "moe_gemm: K (", K, ") times A's element size exceeds the block-2D width limit of ",
              kBlock2dMaxExtent, " bytes");
  TORCH_CHECK(N <= kBlock2dMaxExtent / B.element_size(),
              "moe_gemm: N (", N, ") is wider than the block-2D limit of ",
              kBlock2dMaxExtent, " bytes for B");
  TORCH_CHECK(stored_N <= kBlock2dMaxExtent / output.element_size(),
              "moe_gemm: the output width (", output_N, ") is wider than the block-2D limit of ",
              kBlock2dMaxExtent, " bytes");
  TORCH_CHECK(!bias.has_value() || N <= kBlock2dMaxExtent / int64_t(bias->element_size()),
              "moe_gemm: N (", N, ") is wider than the block-2D limit of ",
              kBlock2dMaxExtent, " bytes for the bias");
  TORCH_CHECK(A.size(0) <= kBlock2dMaxExtent,
              "moe_gemm: A.size(0) (", A.size(0), ") exceeds the block-2D height limit of ",
              kBlock2dMaxExtent, " rows");
  TORCH_CHECK(uniform_m <= kBlock2dMaxExtent,
              "moe_gemm: uniform_m (", uniform_m, ") exceeds the block-2D height limit of ",
              kBlock2dMaxExtent, " rows");
  // The MoE D store bypasses L2, and on CRI that corrupts the unwritten bytes of a partly
  // written 64-byte line: output starts on a line and every row is whole lines. The tile
  // widths are checked against the same 64 (moe_launch.hpp). For gate/up the stored width is
  // output_N (N / 2).
  constexpr int64_t kMoeOutputLineBytes = 64;
  const int64_t elements_per_line = kMoeOutputLineBytes / output.element_size();
  const int64_t padded_output_N =
      (output_N + elements_per_line - 1) / elements_per_line * elements_per_line;
  TORCH_CHECK(quant_out || output_N * output.element_size() % kMoeOutputLineBytes == 0,
              "moe_gemm: the output width (", output_N, ") times output's element size must be a "
              "multiple of ", kMoeOutputLineBytes, " bytes. ",
              gate_up ? "Zero-pad the gate and the up weight rows each to " : "Pad N to ",
              padded_output_N,
              gate_up ? " before packing, size output to that width and drop the extra columns"
                      : ": zero-pad B's N rows, size output to the padded width and drop the "
                        "extra columns");
  TORCH_CHECK(quant_out || reinterpret_cast<uintptr_t>(output.data_ptr()) % kMoeOutputLineBytes == 0,
              "moe_gemm: output must start on a ", kMoeOutputLineBytes,
              "-byte boundary: pass a fresh allocation, or pad the buffer it is a view of");
  // The decode kernel stores an MXFP8 output in byte pairs.
  TORCH_CHECK(!quant_out || gate_up_mxfp4 || reinterpret_cast<uintptr_t>(output.data_ptr()) % 2 == 0,
              "moe_gemm: an MXFP8 output must start on a 2-byte boundary");
  // A K tail (K not whole DPAS atom groups) runs: B is padded by the prepack,
  // A reads zeros past K.
  TORCH_CHECK(K % 16 == 0, "K must be divisible by 16");

  const int64_t A_total_M = A.size(0);
  const int64_t B_E = B.size(0);
  const int64_t B_N = B.size(1);
  const int64_t D_total_M = output.size(0);
  const int64_t D_N = output.size(1);

  TORCH_CHECK(B_E == num_experts, "B.size(0) must match num_experts");
  TORCH_CHECK(A_total_M == D_total_M, "A.size(0) must match output.size(0)");
  TORCH_CHECK(B_N == N && D_N == stored_N,
              gate_up ? (quant_out && gate_up_mxfp4
                             ? "B.size(1) must match N and output.size(1) must match N / 4 "
                               "(activation 1, packed e2m1 output)"
                             : "B.size(1) must match N and output.size(1) must match N / 2 (activation 1)")
                      : "B.size(1) must match output.size(1) and N");
  // Per-expert int32 token counts, read directly by the kernel as M_per_group
  // (no host read-back, no conversion kernel).
  TORCH_CHECK(
      m_counts.dim() == 1 && m_counts.size(0) == num_experts &&
          m_counts.scalar_type() == at::kInt && m_counts.is_contiguous() &&
          m_counts.device() == A.device(),
      "m_counts must be a contiguous 1D int32 [num_experts] tensor on A's device");
  // The counts themselves are never read on the host; the row total is the one
  // cheap consistency check on a uniform-M hint.
  TORCH_CHECK(
      uniform_m < 0 || uniform_m * num_experts == A_total_M,
      "uniform_m (", uniform_m, ") * num_experts (", num_experts,
      ") must equal A.size(0) (", A_total_M, ")");
  TORCH_CHECK(
      mid_tiling == 0 || mid_tiling == 1 || mid_tiling == 2,
      "moe_gemm: mid_tiling must be MidTiling.AUTO (0), FORCE_ON (1) or FORCE_OFF (2), got ",
      mid_tiling);
  TORCH_CHECK(num_tokens >= -1, "moe_gemm: num_tokens must be >= 0, or -1 for unknown, got ",
              num_tokens);
  TORCH_CHECK(decode == -1 || decode == 0 || decode == 1,
              "moe_gemm: decode must be -1 (no hint), 0 (prefill) or 1 (decode), got ", decode);
  TORCH_CHECK(
      memory_config == 0 || memory_config == 1 || memory_config == 2,
      "moe_gemm: memory_config must be MemoryConfig.AUTO (0), SMALL (1) or LARGE (2), got ",
      memory_config);
  // Optional per-expert bias: out[e][m][n] = round(fp32_acc[e][m][n] + float(bias[e][n])), at
  // any storage offset.
  if (bias.has_value()) {
    TORCH_CHECK(bias->scalar_type() == at::kFloat || bias->scalar_type() == at::kBFloat16 ||
                    bias->scalar_type() == at::kHalf,
                "moe_gemm: bias must be float32, bfloat16 or float16, got ", bias->scalar_type());
    TORCH_CHECK(bias->device() == A.device(), "moe_gemm: bias must be on A's device");
    TORCH_CHECK(bias->dim() == 2 && bias->size(0) == num_experts && bias->size(1) == N &&
                    bias->is_contiguous(),
                "moe_gemm: bias must be a contiguous [num_experts, N] tensor, got ",
                bias->sizes());
  }

  at::Tensor result;
  if (is_xe3p_arch(A.device().index())) {
#ifdef XPU_ENABLED_XE3P
    result = moe_xe3::moe_gemm(
        A, B, a_scale, b_scale, bias, output, m_counts, N, K, num_experts,
        uniform_m, mid_tiling, memory_config, activation, num_tokens, decode, out_scale,
        out_scale_desc, out_scale_rule);
#else
    TORCH_CHECK(
        false,
        "XE3P architecture is detected but XE3P MoE GEMM kernels are not built");
#endif
  } else {
    TORCH_CHECK(false, "moe_gemm needs an Xe3p device");
  }
  return result;
}

// Packs b ([E, N, K], or [E, N, K/2] uint8 of e2m1 two per byte, lower K in
// the low nibble) into the image the Xe3 kernel reads, via deepklox::moe::
// prepack_b. Returns a tensor of shape [E, N, padded K]: K is padded to whole
// atom groups with zeros, so it matches b's shape unless K has a tail.
// e4m3_activations (W4A8, e2m1 b) / int8_activations (INT4 x INT8, s4 b): the
// kernel converts the 4-bit b to the 8-bit DPAS operand in registers, so each
// packed dword also gets the bit placement that conversion expects (see
// cute::Xe_Dequantize_B<...>::place). gate_up: b is the fused gate/up GEMM's [gate | up]
// weight (N = 2 * intermediate), packed with gate and up interleaved per 16 rows.
torch::Tensor moe_prepack_b(torch::Tensor b, bool e4m3_activations, bool int8_activations,
                            bool gate_up) {
  TORCH_CHECK(b.is_xpu(), "moe_prepack_b: b must be an XPU tensor");
  TORCH_CHECK(b.dim() == 3, "moe_prepack_b: b must be 3D [E, N, K], got ", b.dim(), "D");
  TORCH_CHECK(
      b.size(0) > 0 && b.size(0) <= INT32_MAX && b.size(1) > 0 && b.size(2) > 0,
      "moe_prepack_b: b's dims (E, N, K) must be positive and E an int32 value, got ",
      b.sizes());
  // The packed image is read by moe_gemm's block-2D B copies: N bytes wide
  // (b's element size per N) and K rows high. Packed 4-bit b stores K/2, so its
  // K is twice b.size(2). Both bounds also keep XeVnniPack's int strides and
  // the backend's K doubling (xe_3/grouped_gemm_xe3.cpp) far from int32.
  const int64_t k_per_stored = b.scalar_type() == torch::kUInt8 ? 2 : 1;
  TORCH_CHECK(
      b.size(1) <= kBlock2dMaxExtent / b.element_size() &&
          b.size(2) <= kBlock2dMaxExtent / k_per_stored,
      "moe_prepack_b: b (", b.sizes(), ") exceeds the block-2D limit of ",
      kBlock2dMaxExtent, " bytes wide (N) or rows high (K)");
  TORCH_CHECK((!e4m3_activations && !int8_activations) || b.scalar_type() == torch::kUInt8,
              "moe_prepack_b: e4m3_activations / int8_activations are only for packed "
              "4-bit (uint8) b, got ", b.scalar_type());
  TORCH_CHECK(!(e4m3_activations && int8_activations),
              "moe_prepack_b: e4m3_activations and int8_activations exclude each other");
  TORCH_CHECK(!gate_up || b.size(1) % 32 == 0,
              "moe_prepack_b: a gate/up b needs N % 32 == 0 (whole 16-row gate and up blocks), got N=",
              b.size(1));
  // b.numel() > 0 follows from the per-dimension positivity check above (the
  // product of three positive sizes cannot be zero), so there is no separate
  // emptiness check here.

  at::Tensor result;
  if (is_xe3p_arch(b.device().index())) {
#ifdef XPU_ENABLED_XE3P
    result = moe_xe3::moe_prepack_b(b, e4m3_activations, int8_activations, gate_up);
#else
    TORCH_CHECK(
        false,
        "XE3P architecture is detected but XE3P MoE GEMM kernels are not built");
#endif
  } else {
    TORCH_CHECK(false, "moe_prepack_b needs an Xe3p device");
  }
  return result;
}

} // namespace FLASH_NAMESPACE
