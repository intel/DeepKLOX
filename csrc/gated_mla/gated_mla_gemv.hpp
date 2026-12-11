/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
/*! \file
    \brief Small-M (decode) path of the gated MLA GEMM:  y = atten_out * sigmoid(x @ weight^T)

    At decode M the op is a GEMV that streams the [N, K] weight once, so it is
    purely bandwidth bound. The DPAS path launches one workgroup per 8x64 output
    tile -- 32 workgroups of 4 subgroups at Hy4 TP8 (N = 2048) -- which keeps too
    few loads in flight to saturate memory. Here each subgroup
    owns one weight row and its 16 lanes stride along K with 16-byte loads, so
    the launch has N subgroups streaming in parallel (~1.5x the DPAS path's
    bandwidth at M = 1, on par with a plain torch.sum over the same bytes).
*/

#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>

#include "../register_policy.h"
#include "../sycl_launch.h"
#include "namespace_config.h"

namespace FLASH_NAMESPACE {
namespace gated_mla {

// Largest M the GEMV path is instantiated for. At M = 8 the per-row x reloads
// make it slower than the DPAS path (CRI, N = 2048, K = 6144).
constexpr int kGemvMaxM = 8;
constexpr int kGemvDefaultMaxM = 7;

template <int M>
struct GatedMlaGemvKernel {
  using bf16 = sycl::ext::oneapi::bfloat16;
  using u32x4 = sycl::vec<uint32_t, 4>;

  static constexpr int SG_SIZE = 16;
  static constexpr int WG_SGS = 16;
  // 16-byte weight loads per lane issued back to back. On CRI 4 beats 8-16:
  // fewer registers per subgroup leaves room for more resident subgroups.
  static constexpr int UNROLL = 4;
  static constexpr int STEP = SG_SIZE * 4;  // u32 words a subgroup covers per load

  bf16* y;
  const uint32_t* x;
  const uint32_t* w;
  const bf16* atten;
  int n;
  int k2;    // bf16 pairs per x row
  int ldb2;  // bf16 pairs per weight row

  // Without an explicit limit the kernel gets the default GRF mode, which is
  // ~20% slower on CRI at M = 1.
  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    namespace syclex = sycl::ext::oneapi::experimental;
    return syclex::properties{
        syclex::sub_group_size<SG_SIZE>,
        DEEPKLOX_GRF_PROP(512)
    };
  }

  void operator()(sycl::nd_item<1> it) const {
    const auto sg = it.get_sub_group();
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const int row = static_cast<int>(it.get_group(0)) * WG_SGS +
                    static_cast<int>(sg.get_group_linear_id());
    if (row >= n) {
      return;
    }
    const uint32_t* w_row = w + static_cast<size_t>(row) * ldb2;

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.f;

    // bf16 -> fp32 is a 16-bit shift, so each u32 word yields two operands.
    auto fma_chunk = [&](const u32x4& wv, int off) {
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const u32x4 xv =
            *reinterpret_cast<const u32x4*>(x + static_cast<size_t>(m) * k2 + off);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          acc[m] = sycl::fma(sycl::bit_cast<float>(xv[j] << 16),
                             sycl::bit_cast<float>(wv[j] << 16), acc[m]);
          acc[m] = sycl::fma(sycl::bit_cast<float>(xv[j] & 0xffff0000u),
                             sycl::bit_cast<float>(wv[j] & 0xffff0000u), acc[m]);
        }
      }
    };

    int off = lane * 4;
    for (; off + (UNROLL - 1) * STEP < k2; off += UNROLL * STEP) {
      u32x4 wv[UNROLL];
#pragma unroll
      for (int u = 0; u < UNROLL; ++u)
        wv[u] = *reinterpret_cast<const u32x4*>(w_row + (off + u * STEP));
#pragma unroll
      for (int u = 0; u < UNROLL; ++u) fma_chunk(wv[u], off + u * STEP);
    }
    for (; off < k2; off += STEP) {
      fma_chunk(*reinterpret_cast<const u32x4*>(w_row + off), off);
    }

#pragma unroll
    for (int m = 0; m < M; ++m) {
      const float s = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
      if (lane == 0) {
        const size_t idx = static_cast<size_t>(m) * n + row;
        const float gate = 1.f / (1.f + sycl::exp(-s));
        y[idx] = static_cast<bf16>(static_cast<float>(atten[idx]) * gate);
      }
    }
  }
};

// Requires k % 8 == 0, ldb % 8 == 0 and 16-byte aligned x / weight bases.
template <int M>
void launch_gated_mla_gemv(
    sycl::queue& q,
    void* y_ptr,
    const void* x_ptr,
    const void* weight_ptr,
    const void* atten_out_ptr,
    int n,
    int k,
    int ldb) {
  using Kernel = GatedMlaGemvKernel<M>;
  constexpr int WG = Kernel::WG_SGS * Kernel::SG_SIZE;
  const size_t num_wgs = static_cast<size_t>((n + Kernel::WG_SGS - 1) / Kernel::WG_SGS);
  const Kernel kernel{
      static_cast<typename Kernel::bf16*>(y_ptr),
      static_cast<const uint32_t*>(x_ptr),
      static_cast<const uint32_t*>(weight_ptr),
      static_cast<const typename Kernel::bf16*>(atten_out_ptr),
      n,
      k / 2,
      ldb / 2};

  deepklox::nd_launch(q, sycl::nd_range<1>(num_wgs * WG, WG), kernel);
}

inline bool gated_mla_gemv_run(
    sycl::queue& q,
    void* y,
    const void* x,
    const void* w,
    const void* a,
    int m,
    int n,
    int k,
    int ldb) {
  switch (m) {
    case 1: launch_gated_mla_gemv<1>(q, y, x, w, a, n, k, ldb); return true;
    case 2: launch_gated_mla_gemv<2>(q, y, x, w, a, n, k, ldb); return true;
    case 3: launch_gated_mla_gemv<3>(q, y, x, w, a, n, k, ldb); return true;
    case 4: launch_gated_mla_gemv<4>(q, y, x, w, a, n, k, ldb); return true;
    case 5: launch_gated_mla_gemv<5>(q, y, x, w, a, n, k, ldb); return true;
    case 6: launch_gated_mla_gemv<6>(q, y, x, w, a, n, k, ldb); return true;
    case 7: launch_gated_mla_gemv<7>(q, y, x, w, a, n, k, ldb); return true;
    case 8: launch_gated_mla_gemv<8>(q, y, x, w, a, n, k, ldb); return true;
    default: return false;
  }
}

}  // namespace gated_mla
}  // namespace FLASH_NAMESPACE
