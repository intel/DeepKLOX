/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// MXFP4 group quantization and top-k keys.
#pragma once

#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/sycl.hpp>

#include <cstdint>

namespace megamoe {

using bf16 = sycl::ext::oneapi::bfloat16;

template <typename T, int N> struct alignas(sizeof(T) * N) vec_n_t {
  T val[N];
};

inline float ieee_div(float a, float b) {
  volatile float denom = b;
  return a / denom;
}

// (bf16 score, expert index) packed to compare like the score; NaN last.
struct OrderedKey16 {
  static constexpr uint32_t kSign = 0x8000u;
  static constexpr uint32_t kInfBits = 0x7F80u;

  static uint32_t order(uint32_t b) {
    const bool is_nan = (b & 0x7FFFu) > kInfBits;
    b = b == kSign ? 0u : b; // -0 -> +0
    const uint32_t o = (b & kSign) ? (~b & 0xFFFFu) : (b | kSign);
    return is_nan ? 0u : o;
  }
  static float value(uint32_t key) {
    const uint32_t o = key >> 16;
    const uint16_t b =
        static_cast<uint16_t>((o & kSign) ? (o & 0x7FFFu) : (~o & 0xFFFFu));
    return static_cast<float>(sycl::bit_cast<bf16>(b));
  }
  static uint32_t pack(bf16 x, int idx) {
    return order(sycl::bit_cast<uint16_t>(x)) << 16 |
           (0xFFFFu - static_cast<uint32_t>(idx));
  }
  static int index(uint32_t key) {
    return static_cast<int>(0xFFFFu - (key & 0xFFFFu));
  }
};

// (fixed-point score, expert index) packed to compare like the score: 20
// fraction bits (resolution 1e-6) of score + 4 in [0, 16), so scores within
// [-4, 12) of each other are ordered exactly; then the index of up to 256
// experts, the lower index winning a tie.
struct OrderedKey24 {
  static uint32_t pack(float score, int idx) {
    const float v = sycl::fmin(sycl::fmax(score + 4.0f, 0.0f), 15.999999f);
    return static_cast<uint32_t>(v * 1048576.0f) << 8 |
           (255u - static_cast<uint32_t>(idx));
  }
  static int index(uint32_t key) {
    return static_cast<int>(255u - (key & 255u));
  }
};

// (fp32 score, expert index) packed to compare like the score; NaN last,
// lower index wins ties.
struct OrderedKeyF32 {
  static uint32_t order(float x) {
    uint32_t b = sycl::bit_cast<uint32_t>(x);
    const bool is_nan = (b & 0x7FFFFFFFu) > 0x7F800000u;
    b = b == 0x80000000u ? 0u : b; // -0 -> +0
    const uint32_t o = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    return is_nan ? 0u : o;
  }
  static uint64_t pack(float x, int idx) {
    return (static_cast<uint64_t>(order(x)) << 32) |
           (0xFFFFFFFFu - static_cast<uint32_t>(idx));
  }
  static int index(uint64_t key) {
    return static_cast<int>(0xFFFFFFFFu - static_cast<uint32_t>(key));
  }
};

namespace mxfp4 {

constexpr float kMax = 6.0f;

// Smallest power of two >= x, and its inverse.
inline float pow2_ceil_scale(float x, float &inv_scale) {
  const uint32_t xb = sycl::bit_cast<uint32_t>(x);
  const uint32_t e = (xb >> 23) + ((xb & 0x007FFFFFu) != 0u);
  float y_s;
  if (xb >= 0x00800000u && e <= 253u) {
    y_s = sycl::bit_cast<float>(e << 23);
    inv_scale = sycl::bit_cast<float>((254u - e) << 23);
  } else {
    const bool tiny = xb < 0x00800000u;
    const uint32_t sb = sycl::bit_cast<uint32_t>(tiny ? x * 0x1p64f : x);
    const uint32_t se =
        sycl::min((sb >> 23) + ((sb & 0x007FFFFFu) != 0u), 255u);
    y_s = sycl::bit_cast<float>(se << 23) * (tiny ? 0x1p-64f : 1.0f);
    if (sycl::isnan(x))
      y_s = x;
    inv_scale = 1.0f / y_s;
  }
  return y_s;
}

template <bool Ocp = false>
inline float pow2_scale(float absmax, float eps, float &inv_scale) {
  if constexpr (Ocp) {
    const uint32_t e =
        (sycl::bit_cast<uint32_t>(sycl::fmax(absmax, eps)) >> 23) - 2;
    inv_scale = sycl::bit_cast<float>((254u - e) << 23);
    return sycl::bit_cast<float>(e << 23);
  }
  return pow2_ceil_scale(sycl::fmax(sycl::fabs(absmax / kMax), eps), inv_scale);
}

// Eight bf16 to packed e2m1, RNE, one SIMD16 sub-group; all lanes must be
// active.
inline uint32_t dnscl_bf16x8_to_e2m1(uint32_t a, uint32_t b, uint32_t c,
                                     uint32_t d) {
  uint32_t dst = 0u;
#if defined(__SYCL_DEVICE_ONLY__)
  asm("{\n"
      ".decl OUT_UD v_type=G type=UD num_elts=16 alias=<%0,0>\n"
      ".decl A_UD   v_type=G type=UD num_elts=16 alias=<%1,0>\n"
      ".decl B_UD   v_type=G type=UD num_elts=16 alias=<%2,0>\n"
      ".decl C_UD   v_type=G type=UD num_elts=16 alias=<%3,0>\n"
      ".decl D_UD   v_type=G type=UD num_elts=16 alias=<%4,0>\n"
      ".decl T0_UD  v_type=G type=UD num_elts=16 align=wordx32\n"
      ".decl T1_UD  v_type=G type=UD num_elts=16 align=wordx32\n"
      "dnscl.bftoe2m1.mode0.rne (M1_NM, 16) T0_UD.0 A_UD.0 C_UD.0 %%null.0\n"
      "dnscl.bftoe2m1.mode2.rne (M1_NM, 16) T1_UD.0 B_UD.0 D_UD.0 %%null.0\n"
      "or (M1_NM, 16) OUT_UD(0,0)<1> T0_UD(0,0)<1;1,0> T1_UD(0,0)<1;1,0>\n"
      "}\n"
      : "=rw"(dst)
      : "rw"(a), "rw"(b), "rw"(c), "rw"(d));
#else
  (void)a, (void)b, (void)c, (void)d;
#endif
  return dst;
}

inline uint32_t pack8(const float (&val)[8], float inv_scale) {
  uint32_t w[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float s0 =
        sycl::fmax(-kMax, sycl::fmin(val[2 * i] * inv_scale, kMax));
    const float s1 =
        sycl::fmax(-kMax, sycl::fmin(val[2 * i + 1] * inv_scale, kMax));
    const uint32_t b0 = sycl::bit_cast<uint16_t>(bf16(s0));
    const uint32_t b1 = sycl::bit_cast<uint16_t>(bf16(s1));
    w[i] = b0 | (b1 << 16);
  }
  return dnscl_bf16x8_to_e2m1(w[0], w[1], w[2], w[3]);
}

// 32 bf16 to e2m1 bytes and their power-of-two scale.
template <bool Ocp = false>
inline float quant_group32(const vec_n_t<bf16, 8> *vin, float eps,
                           vec_n_t<uint32_t, 4> &o) {
  float val[4][8];
  float absmax = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const vec_n_t<bf16, 8> v = vin[j];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      val[j][k] = static_cast<float>(v.val[k]);
      absmax = sycl::max(absmax, sycl::fabs(val[j][k]));
    }
  }
  float inv_scale;
  const float y_s = pow2_scale<Ocp>(absmax, eps, inv_scale);
#pragma unroll
  for (int j = 0; j < 4; ++j)
    o.val[j] = pack8(val[j], inv_scale);
  return y_s;
}

} // namespace mxfp4
} // namespace megamoe
