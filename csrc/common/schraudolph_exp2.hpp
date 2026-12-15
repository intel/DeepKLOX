/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Schraudolph exponent-field approximation of 2^x, shared by the FMHA and
 * SageAttention probability producers.
 *
 * Sources:
 *   N. N. Schraudolph, "A Fast, Compact Approximation of the Exponential
 *   Function", Neural Computation 11(4), 1999.
 *   https://nic.schraudolph.org/pubs/Schraudolph99.pdf
 *   "We reverse-engineered Flash Attention 4" (Modal blog):
 *   https://modal.com/blog/reverse-engineer-flash-attention-4
 *   FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for
 *   Asymmetric Hardware Scaling:
 *   https://arxiv.org/pdf/2603.05451
 *
 * The approximation injects the biased exponent directly into the float bit
 * pattern: 2^x ~= bit_cast<float>(uint32(x * 2^23 + (127 - b) * 2^23)).
 * Max relative error is ~3.9% (-3.9% / +2.0%). Callers normally center the
 * scores first (x = s - max), so row normalization absorbs the systematic
 * part and fp8/fp4 P quantization absorbs the mantissa-shaped error.
 *
 * ElementS may be float (FP32 scores) or cutlass::bfloat16_t (BF16 scores).
 * BF16 scores evaluate the exponent argument in FP32 and round the result
 * back, so the bias constant is not lost in the narrower format.
 **************************************************************************************************/

#pragma once

#include <cstdint>
#include <type_traits>

#include <sycl/sycl.hpp>

#include "cute/config.hpp"
#include "cutlass/numeric_types.h"

namespace deepklox {
namespace exp2_detail {

inline constexpr float kSchraudolphScale = 8388608.0f;              // 2^23
inline constexpr float kSchraudolphBias = 1064866805.0f;            // (127 - 0.043677) * 2^23
inline constexpr float kSchraudolphExactZeroBias = 1065353216.0f;   // 1.0f bit pattern

// Low-level: saturating float-to-uint convert of an argument that already
// includes the exponent bias. Negative values become zero (exp2 underflow).
template <class ElementS>
CUTE_DEVICE ElementS
schraudolph_saturating_bits(ElementS x) {
  static_assert(std::is_same_v<ElementS, float> ||
                    std::is_same_v<ElementS, cutlass::bfloat16_t>,
                "Schraudolph exp2 supports float and bfloat16 scores");
  if constexpr (std::is_same_v<ElementS, float>) {
#if defined(__SYCL_DEVICE_ONLY__)
    uint32_t bits;
    asm("{\n"
        ".decl DL_SCH_SRC_F v_type=G type=F num_elts=16 alias=<%1,0>\n"
        ".decl DL_SCH_DST_UD v_type=G type=UD num_elts=16 alias=<%0,0>\n"
        "mov.sat (M1, 16) DL_SCH_DST_UD(0,0)<1> DL_SCH_SRC_F(0,0)<1;1,0>\n"
        "}\n"
        : "=rw"(bits)
        : "rw"(x));
    return sycl::bit_cast<float>(bits);
#else
    return sycl::bit_cast<float>(uint32_t(sycl::max(x, 0.0f)));
#endif
  } else {
    return ElementS(schraudolph_saturating_bits<float>(float(x)));
  }
}

// In-place variant: the saturating F->UD move reuses the source register.
template <class ElementS>
CUTE_DEVICE void
schraudolph_saturating_bits_inplace(ElementS& x) {
  static_assert(std::is_same_v<ElementS, float> ||
                    std::is_same_v<ElementS, cutlass::bfloat16_t>,
                "Schraudolph exp2 supports float and bfloat16 scores");
  if constexpr (std::is_same_v<ElementS, float>) {
#if defined(__SYCL_DEVICE_ONLY__)
    asm("{\n"
        ".decl DL_SCH_IP_F v_type=G type=F num_elts=16 alias=<%0,0>\n"
        ".decl DL_SCH_IP_UD v_type=G type=UD num_elts=16 alias=<%0,0>\n"
        "mov.sat (M1, 16) DL_SCH_IP_UD(0,0)<1> DL_SCH_IP_F(0,0)<1;1,0>\n"
        "}\n"
        : "+rw"(x));
#else
    x = sycl::bit_cast<float>(uint32_t(sycl::max(x, 0.0f)));
#endif
  } else {
    x = ElementS(schraudolph_saturating_bits<float>(float(x)));
  }
}

// High-level: 2^x for an unbiased (centered) exponent argument.
template <class ElementS>
CUTE_DEVICE ElementS
schraudolph_exp2(ElementS x) {
  if constexpr (std::is_same_v<ElementS, float>) {
    return schraudolph_saturating_bits<float>(
        sycl::fma(x, kSchraudolphScale, kSchraudolphBias));
  } else {
    return ElementS(schraudolph_exp2<float>(float(x)));
  }
}

// Variant whose bias is exact at x = 0 (history rescale keeps 1.0).
template <class ElementS>
CUTE_DEVICE ElementS
schraudolph_exp2_exact_zero(ElementS x) {
  if constexpr (std::is_same_v<ElementS, float>) {
    return schraudolph_saturating_bits<float>(
        sycl::fma(x, kSchraudolphScale, kSchraudolphExactZeroBias));
  } else {
    return ElementS(schraudolph_exp2_exact_zero<float>(float(x)));
  }
}

}  // namespace exp2_detail
}  // namespace deepklox
