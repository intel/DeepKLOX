/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include "types.hpp"

#include <sycl/sycl.hpp>

// Shared pure-SYCL device helpers used across bf16_dsplit, bf16_hsplit, and
// splitk (no vISA or collective_roles dependencies).

namespace FLASH_NAMESPACE {
namespace common {

// One-hot e4m3 selectors for native cute::XE_BDPAS_TT MXFP8 -> BF16 dequant.
struct Fp8DequantSelectors {
  u32x8 lo;
  u32x8 hi;
  uint32_t unit_scale;
};

CUTE_DEVICE Fp8DequantSelectors make_fp8_selectors(uint32_t lane) {
  const uint32_t hot = 0x38u << ((lane & 3u) * 8u);
  const uint32_t g_hot = lane >> 2;
  Fp8DequantSelectors s{};
  s.unit_scale = 0x7F7F7F7Fu;
#if defined(__SYCL_DEVICE_ONLY__)
  const uint32_t v0 = (g_hot == 0u) ? hot : 0u;
  const uint32_t v1 = (g_hot == 1u) ? hot : 0u;
  const uint32_t v2 = (g_hot == 2u) ? hot : 0u;
  const uint32_t v3 = (g_hot == 3u) ? hot : 0u;
  asm("{\n"
      ".decl LO v_type=G type=UD num_elts=128 alias=<%0,0>\n"
      ".decl S0 v_type=G type=UD num_elts=16  alias=<%1,0>\n"
      ".decl S1 v_type=G type=UD num_elts=16  alias=<%2,0>\n"
      ".decl S2 v_type=G type=UD num_elts=16  alias=<%3,0>\n"
      ".decl S3 v_type=G type=UD num_elts=16  alias=<%4,0>\n"
      "mov (M1_NM, 16) LO(0,0)<1> S0(0,0)<1;1,0>\n"
      "mov (M1_NM, 16) LO(1,0)<1> S1(0,0)<1;1,0>\n"
      "mov (M1_NM, 16) LO(2,0)<1> S2(0,0)<1;1,0>\n"
      "mov (M1_NM, 16) LO(3,0)<1> S3(0,0)<1;1,0>\n"
      "mov (M1_NM, 32) LO(4,0)<1> 0:ud\n"
      "mov (M1_NM, 32) LO(6,0)<1> 0:ud\n"
      "}\n"
      : "=rw"(s.lo)
      : "rw"(v0), "rw"(v1), "rw"(v2), "rw"(v3));
  asm("{\n"
      ".decl HI v_type=G type=UD num_elts=128 alias=<%0,0>\n"
      ".decl S0 v_type=G type=UD num_elts=16  alias=<%1,0>\n"
      ".decl S1 v_type=G type=UD num_elts=16  alias=<%2,0>\n"
      ".decl S2 v_type=G type=UD num_elts=16  alias=<%3,0>\n"
      ".decl S3 v_type=G type=UD num_elts=16  alias=<%4,0>\n"
      "mov (M1_NM, 32) HI(0,0)<1> 0:ud\n"
      "mov (M1_NM, 32) HI(2,0)<1> 0:ud\n"
      "mov (M1_NM, 16) HI(4,0)<1> S0(0,0)<1;1,0>\n"
      "mov (M1_NM, 16) HI(5,0)<1> S1(0,0)<1;1,0>\n"
      "mov (M1_NM, 16) HI(6,0)<1> S2(0,0)<1;1,0>\n"
      "mov (M1_NM, 16) HI(7,0)<1> S3(0,0)<1;1,0>\n"
      "}\n"
      : "=rw"(s.hi)
      : "rw"(v0), "rw"(v1), "rw"(v2), "rw"(v3));
#else
  CUTE_UNROLL
  for (uint32_t g = 0u; g < 4u; ++g) {
    const uint32_t v = (g == g_hot) ? hot : 0u;
    s.lo[g] = v;
    s.hi[4u + g] = v;
  }
#endif
  return s;
}

// One-hot e2m1 selectors for native cute::XE_BDPAS_TT MXFP4 -> BF16 dequant.
// Each 64-nibble (32 B) row holds two 32-elem scale groups: q[0..1] select
// elements 0..15 and 16..31 (group 0); q[2..3] select 32..47 and 48..63
// (group 1). E2M1 code 0x2 encodes 1.0.
struct Mxfp4DequantSelectors {
  u32x8 q[4];
  uint32_t unit_scale;
};

CUTE_DEVICE Mxfp4DequantSelectors make_mxfp4_selectors(uint32_t lane) {
  Mxfp4DequantSelectors s{};
  s.unit_scale = 0x7F7F7F7Fu;
#if defined(__SYCL_DEVICE_ONLY__)
  const uint32_t hot = 0x2u << ((lane & 7u) * 4u);
  const uint32_t v_lo = (lane < 8u) ? hot : 0u;
  const uint32_t v_hi = (lane >= 8u) ? hot : 0u;
#define V4_M4_FILL_Q(QIDX, G0, G1, Z0, Z1, Z2)                                 \
  asm("{\n"                                                                    \
      ".decl Q  v_type=G type=UD num_elts=128 alias=<%0,0>\n"                  \
      ".decl LO v_type=G type=UD num_elts=16  alias=<%1,0>\n"                  \
      ".decl HI v_type=G type=UD num_elts=16  alias=<%2,0>\n"                  \
      "mov (M1_NM, 32) Q(" #Z0 ",0)<1> 0:ud\n"                                 \
      "mov (M1_NM, 32) Q(" #Z1 ",0)<1> 0:ud\n"                                 \
      "mov (M1_NM, 32) Q(" #Z2 ",0)<1> 0:ud\n"                                 \
      "mov (M1_NM, 16) Q(" #G0 ",0)<1> LO(0,0)<1;1,0>\n"                       \
      "mov (M1_NM, 16) Q(" #G1 ",0)<1> HI(0,0)<1;1,0>\n"                       \
      "}\n"                                                                    \
      : "=rw"(s.q[QIDX])                                                       \
      : "rw"(v_lo), "rw"(v_hi));
  V4_M4_FILL_Q(0, 0, 1, 2, 4, 6)
  V4_M4_FILL_Q(1, 2, 3, 0, 4, 6)
  V4_M4_FILL_Q(2, 4, 5, 0, 2, 6)
  V4_M4_FILL_Q(3, 6, 7, 0, 2, 4)
#undef V4_M4_FILL_Q
#else
  const uint32_t hot = 0x2u << ((lane & 7u) * 4u);
  const uint32_t g_hot = lane >> 3;
  CUTE_UNROLL
  for (uint32_t q = 0u; q < 4u; ++q) {
    s.q[q][2u * q + g_hot] = hot;
  }
#endif
  return s;
}

// Shared sink-adjusted inverse denominator for persistent and Split-K
// epilogues. Branchless to avoid per-group divergent goto/join while handling
// dominant/infinite sinks without FP32 exp2 overflow.
template <bool WithSink = true>
CUTLASS_DEVICE float compute_merge_inv_den(float m_log2, float m_sum,
                                           float snk) {
  if constexpr (WithSink) {
    const float snk_log2 = snk * LOG_2_E;
    const bool sink_dom = (snk_log2 > m_log2);
    const float diff = sink_dom ? (m_log2 - snk_log2) : (snk_log2 - m_log2);
    const float e = sycl::native::exp2(diff);
    const float num = sink_dom ? e : 1.0f;
    const float den = sink_dom ? (1.0f + m_sum * e) : (m_sum + e);
    const float inv = num * sycl::native::recip(den);
    return (m_sum > 0.0f) ? inv : 0.0f;
  } else {
    (void)m_log2;
    (void)snk;
    const float inv = sycl::native::recip(m_sum);
    return (m_sum > 0.0f) ? inv : 0.0f;
  }
}

// Split-K BF16 partial-O slot stride: [hb:h_blocks, chunk:16, head:16, col:32]
// of bfloat16 plus a 1 KiB odd pad (65 KiB for H64, 33 KiB for H32, 17 KiB for
// H16) to avoid L2 set aliasing when striding across splits.
inline constexpr int64_t splitk_opart_stride_elems(int h_blocks) {
  return (int64_t(h_blocks) * 16ll + 1ll) * 512ll;
}
inline constexpr int64_t splitk_opart_stride_bytes(int h_blocks) {
  return splitk_opart_stride_elems(h_blocks) *
         int64_t(sizeof(cutlass::bfloat16_t));
}

// Explicit FP32 -> BF16 pack for a pair of 4x32 FP32 tiles (8x32 BF16 = 512 B).
CUTLASS_DEVICE cute::intel::ushort16 pack_f32x8_pair_to_bf16(const f32x8 &lo,
                                                             const f32x8 &hi) {
  cute::intel::ushort16 out{};
  CUTE_UNROLL
  for (int i = 0; i < 8; ++i) {
    out[i] = cutlass::bfloat16_t(lo[i]).storage;
    out[8 + i] = cutlass::bfloat16_t(hi[i]).storage;
  }
  return out;
}

CUTLASS_DEVICE float bf16_bits_to_f32(uint16_t bits) {
  return sycl::bit_cast<float>(uint32_t(bits) << 16u);
}

} // namespace common
} // namespace FLASH_NAMESPACE
