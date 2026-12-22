/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include "../cute_ext/barrier_xe.hpp"
#include "../cute_ext/copy_xe_2d_ext.hpp"
#include "../cute_ext/copy_xe_block.hpp"
#include "../cute_ext/xe_reg_util.hpp"
#include "detail/xe3p_visa_kernels.hpp"

#include <cute/arch/copy_xe_2d.hpp>
#include <cute/atom/copy_traits_xe_2d.hpp>
#include <cute/tensor.hpp>
#include <sycl/sycl.hpp>

// CuTe 2D & QK MMA atoms for persistent MXFP8 Sparse MLA (0 inline asm).
// Generic upstreamable Xe3P atoms live in cute_ext/; MLA-specific fused
// micro-kernels live in common/detail/xe3p_visa_kernels.hpp.

namespace FLASH_NAMESPACE {
namespace common {

using namespace FLASH_NAMESPACE::cute_ext;

// -----------------------------------------------------------------------------
// 1. Native SYCL-TLA Global 2D Copy / Prefetch Atoms (copy_xe_2d.hpp)
// -----------------------------------------------------------------------------
struct Xe2DBlockPayload {
  using Op = cute::XE_LOAD_2D_TRANSPOSE<32, 16, 16>;
  using Traits = cute::Copy_Traits<Op, cute::Int<1>, cute::Int<0>, uint32_t,
                                   cute::Stride<cute::Int<0>, cute::Int<0>>>;
  Traits traits;
  int x_base;
  int y_base;
};

template <class Engine, class Layout>
CUTLASS_DEVICE Xe2DBlockPayload make_xe2d_q_payload(
    const cute::Tensor<Engine, Layout> &gQ, uint32_t x_d32, uint32_t y_head) {
  Xe2DBlockPayload p{typename Xe2DBlockPayload::Traits(gQ), int(x_d32),
                     int(y_head)};
  p.traits.template update_payload<32>(cute::make_coord(p.y_base, p.x_base));
  return p;
}

template <int XImm,
          cute::XeLoadCachePolicy CachePolicy =
              cute::XeLoadCachePolicy::kCA_CA_UC,
          int YImm = 0>
struct XE_LOAD_2D_Q {
  CUTLASS_DEVICE static void copy(const Xe2DBlockPayload &payload,
                                  u32x16 &dst) {
    XE_LOAD_2D_TRANSPOSE_EXT<32, 16, 16, CachePolicy, XImm, YImm>::copy(
        payload.traits.payload, reinterpret_cast<uint32_t *>(&dst));
  }
};

template <bool BypassL2> struct XeStore2DO {
  static constexpr cute::XeStoreCachePolicy kPolicy =
      BypassL2 ? cute::XeStoreCachePolicy::kUC_UC_UC
               : cute::XeStoreCachePolicy::kUC_WB_UC;
  using Op = cute::XE_STORE_2D<16, 8, 32, kPolicy>;
  using Traits =
      cute::Copy_Traits<Op, cute::Int<1>, cute::Int<0>, cutlass::bfloat16_t,
                        cute::Stride<cute::Int<0>, cute::Int<0>>>;
  Traits traits;

  template <class Engine, class Layout>
  CUTLASS_DEVICE explicit XeStore2DO(const cute::Tensor<Engine, Layout> &gO_tok,
                                     int x_base = 0, int y_base = 0)
      : traits(gO_tok) {
    traits.template update_payload<16>(cute::make_coord(y_base, x_base));
  }

  template <int XImm = 0, int YImm = 0, typename Vec8Grf>
  CUTLASS_DEVICE void store_16x32(const Vec8Grf &lo, const Vec8Grf &hi) const {
    static_assert(sizeof(Vec8Grf) == 32);
    using ElemT =
        std::conditional_t<std::is_same_v<Vec8Grf, cute::intel::ushort16>,
                           uint16_t, uint32_t>;
    XE_STORE_2D_EXT<16, 8, 32, kPolicy, XImm, YImm>::copy(
        traits.payload, reinterpret_cast<const ElemT *>(&lo));
    XE_STORE_2D_EXT<16, 8, 32, kPolicy, XImm, YImm + 8>::copy(
        traits.payload, reinterpret_cast<const ElemT *>(&hi));
  }
};

template <int KHalf, int HalfElems, typename AVector, typename WideAVec>
CUTLASS_DEVICE AVector slice_k_half(const WideAVec &k_page) {
  static_assert(KHalf == 0 || KHalf == 1);
  static_assert(sizeof(WideAVec) == 2 * sizeof(AVector));
#if defined(__SYCL_DEVICE_ONLY__)
  if constexpr (HalfElems == 8) {
    if constexpr (KHalf == 0) {
      return __builtin_shufflevector(k_page, k_page, 0, 1, 2, 3, 4, 5, 6, 7);
    } else {
      return __builtin_shufflevector(k_page, k_page, 8, 9, 10, 11, 12, 13, 14,
                                     15);
    }
  } else {
    static_assert(HalfElems == 16);
    if constexpr (KHalf == 0) {
      return __builtin_shufflevector(k_page, k_page, 0, 1, 2, 3, 4, 5, 6, 7, 8,
                                     9, 10, 11, 12, 13, 14, 15);
    } else {
      return __builtin_shufflevector(k_page, k_page, 16, 17, 18, 19, 20, 21, 22,
                                     23, 24, 25, 26, 27, 28, 29, 30, 31);
    }
  }
#else
  (void)k_page;
  return AVector{};
#endif
}

} // namespace common
} // namespace FLASH_NAMESPACE
