/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
/*! \file
    \brief Torch entry point for the Hy4 gated MLA GEMM on Intel Xe3P.

        y = atten_out * sigmoid(x @ weight^T)
*/

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>

#include <torch/all.h>
#include <c10/xpu/XPUStream.h>

#include "namespace_config.h"
#include "utils.h"
#include "gated_mla/gated_mla_gemm.hpp"
#include "gated_mla/gated_mla_gemv.hpp"

namespace FLASH_NAMESPACE {

namespace {

int env_int(const char* name, int fallback) {
  const char* v = std::getenv(name);
  return (v && *v) ? std::atoi(v) : fallback;
}

}  // namespace

at::Tensor gated_mla_gemm(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& atten_out) {
  TORCH_CHECK(x.is_xpu(), "x must be an XPU tensor");
  TORCH_CHECK(weight.is_xpu(), "weight must be an XPU tensor");
  TORCH_CHECK(atten_out.is_xpu(), "atten_out must be an XPU tensor");
  TORCH_CHECK(
      weight.device() == x.device() && atten_out.device() == x.device(),
      "gated_mla_gemm: x, weight and atten_out must be on the same XPU device");
  TORCH_CHECK(
      is_xe3p_arch(x.device().index()),
      "gated_mla_gemm: requires an Xe3P (CRI) device");

  TORCH_CHECK(x.is_contiguous(), "x tensor must be contiguous");
  // weight may carry a padded row pitch: rows must stay contiguous, but they are
  // allowed to sit further apart than K. Padding the pitch may benefit perf
  TORCH_CHECK(
      weight.stride(1) == 1, "weight rows must be contiguous (weight.stride(1) == 1)");
  TORCH_CHECK(
      weight.stride(0) >= weight.size(1),
      "weight.stride(0) must be at least k (row pitch may be padded, not overlapped)");
  TORCH_CHECK(atten_out.is_contiguous(), "atten_out tensor must be contiguous");

  TORCH_CHECK(x.dtype() == torch::kBFloat16, "x dtype must be bfloat16");
  TORCH_CHECK(weight.dtype() == torch::kBFloat16, "weight dtype must be bfloat16");
  TORCH_CHECK(atten_out.dtype() == torch::kBFloat16, "atten_out dtype must be bfloat16");

  TORCH_CHECK(x.dim() == 2, "x must be 2D [M, K]");
  TORCH_CHECK(weight.dim() == 2, "weight must be 2D [N, K]");
  TORCH_CHECK(atten_out.dim() == 2, "atten_out must be 2D [M, N]");

  TORCH_CHECK(x.size(1) == weight.size(1), "x and weight must share the same k");
  TORCH_CHECK(x.size(0) == atten_out.size(0), "x and atten_out must share the same m");
  TORCH_CHECK(
      weight.size(0) == atten_out.size(1), "weight and atten_out must share the same n");
  TORCH_CHECK(weight.size(0) % 256 == 0, "weight.size(0) (n) must be a multiple of 256");
  // The Intel Xe 2D block copy requires the contiguous dimension to be aligned to
  // 128 bits (= 8 bf16 elements). K is the contiguous dimension of both x
  // (RowMajor [M, K]) and weight (ColumnMajor view [N, K]), so K must be a
  // multiple of 8.
  TORCH_CHECK(x.size(1) % 8 == 0, "x.size(1) (k) must be a multiple of 8");
  TORCH_CHECK(x.size(1) > 0, "gated_mla_gemm: k must be positive");
  TORCH_CHECK(
      weight.stride(0) % 8 == 0, "weight.stride(0) (row pitch) must be a multiple of 8");

  TORCH_CHECK(
      x.numel() <= std::numeric_limits<int32_t>::max() &&
          atten_out.numel() <= std::numeric_limits<int32_t>::max() &&
          weight.size(0) * weight.stride(0) <= std::numeric_limits<int32_t>::max(),
      "gated_mla_gemm: tensor too large for 32-bit indexing");

  const int m = static_cast<int>(x.size(0));
  const int k = static_cast<int>(x.size(1));
  const int n = static_cast<int>(weight.size(0));
  const int ldb = static_cast<int>(weight.stride(0));

  const auto device_index = x.device().index();
  const c10::DeviceGuard device_guard(x.device());

  at::Tensor y = torch::empty({m, n}, x.options().dtype(torch::kBFloat16));
  if (m == 0)
    return y;

  auto& queue = at::xpu::getCurrentXPUStream(device_index).queue();

  // Small M takes the bandwidth-bound GEMV path; DEEPKLOX_GATED_MLA_GEMV_MAX_M
  // overrides the cutover (0 forces the DPAS path).
  static const int gemv_max_m = std::min(
      env_int("DEEPKLOX_GATED_MLA_GEMV_MAX_M", gated_mla::kGemvDefaultMaxM),
      gated_mla::kGemvMaxM);
  const bool aligned =
      reinterpret_cast<uintptr_t>(x.const_data_ptr()) % 16 == 0 &&
      reinterpret_cast<uintptr_t>(weight.const_data_ptr()) % 16 == 0;
  if (m >= 1 && m <= gemv_max_m && aligned) {
    gated_mla::gated_mla_gemv_run(
        queue,
        y.mutable_data_ptr(),
        x.const_data_ptr(),
        weight.const_data_ptr(),
        atten_out.const_data_ptr(),
        m,
        n,
        k,
        ldb);
    return y;
  }

  const bool ok = FLASH_NAMESPACE::gated_mla::gated_mla_gemm_run(
      queue,
      y.mutable_data_ptr(),
      x.const_data_ptr(),
      weight.const_data_ptr(),
      atten_out.const_data_ptr(),
      m,
      n,
      k,
      ldb);

  TORCH_CHECK(ok, "gated_mla_gemm launch failed!");

  return y;
}

}  // namespace FLASH_NAMESPACE
