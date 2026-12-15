/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// Register-level helpers of the channels-first conv (SIMD16 sub-group).
// vnni_tap is inline vISA: its 32 moves per shift S need literal register
// offsets.
//
// vnni_tap<S>(p0, p1, b0, b1): p0 / p1 are plain 16-bit loads of 16 channel
// rows x 32 pixels at pixels e and e + 16 of one input row (elements 2c, 2c + 1
// = pixels 0..15, 16..31 of channel c, one pixel per lane). b0 / b1 receive
// pixels [e + S, e + S + 16) and [e + 16 + S, e + 32 + S) as DPAS B operands
// (element kp = channel pair kp, one pixel per lane: even channel low, odd
// channel high). Mma::fma(acc, a, b, acc): acc (8 rows x 16 columns fp32) +=
// A x B, A = 8 rows x 16 channels (one row per element), B = one 16-channel x
// 16-pixel VNNI operand.
#pragma once

#include <cstdint>
#include <cute/arch/legacy/mma_xe.hpp>

namespace deepklox::conv3d_cf {

typedef uint16_t u16x32 __attribute__((ext_vector_type(32)));
typedef uint16_t u16x64 __attribute__((ext_vector_type(64)));
using a8 = cute::intel::short8;
using b8 = cute::intel::int8;
using f32x8 = cute::intel::float8;
using Mma = cute::XE_8x16x16_F32BF16BF16F32_TT;

// Rows 8J .. 8J + 7 of block T of a two-block 32-row x 16-channel plain load
// (one row per element), as a DPAS A operand.
template <int T, int J> inline a8 a_rows(const u16x64 &a) {
#ifdef __SYCL_DEVICE_ONLY__
  constexpr int o = 32 * T + 8 * J;
  return __builtin_convertvector(__builtin_shufflevector(a, a, o, o + 1, o + 2,
                                                         o + 3, o + 4, o + 5,
                                                         o + 6, o + 7),
                                 a8);
#else
  (void)a;
  return {};
#endif
}

template <int S>
inline void vnni_tap(const u16x32 &p0, const u16x32 &p1, b8 &b0, b8 &b1);

template <>
inline void vnni_tap<0>(const u16x32 &p0, const u16x32 &p1, b8 &b0, b8 &b1) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("{\n"
               ".decl D0 v_type=G type=UW num_elts=256 alias=<%0,0>\n"
               ".decl D1 v_type=G type=UW num_elts=256 alias=<%1,0>\n"
               ".decl P0 v_type=G type=UW num_elts=512 alias=<%2,0>\n"
               ".decl P1 v_type=G type=UW num_elts=512 alias=<%3,0>\n"
               "mov (M1, 16) D0(0,0)<2> P0(0,0)<1;1,0>\n"
               "mov (M1, 16) D0(0,1)<2> P0(1,0)<1;1,0>\n"
               "mov (M1, 16) D0(1,0)<2> P0(2,0)<1;1,0>\n"
               "mov (M1, 16) D0(1,1)<2> P0(3,0)<1;1,0>\n"
               "mov (M1, 16) D0(2,0)<2> P0(4,0)<1;1,0>\n"
               "mov (M1, 16) D0(2,1)<2> P0(5,0)<1;1,0>\n"
               "mov (M1, 16) D0(3,0)<2> P0(6,0)<1;1,0>\n"
               "mov (M1, 16) D0(3,1)<2> P0(7,0)<1;1,0>\n"
               "mov (M1, 16) D0(4,0)<2> P0(8,0)<1;1,0>\n"
               "mov (M1, 16) D0(4,1)<2> P0(9,0)<1;1,0>\n"
               "mov (M1, 16) D0(5,0)<2> P0(10,0)<1;1,0>\n"
               "mov (M1, 16) D0(5,1)<2> P0(11,0)<1;1,0>\n"
               "mov (M1, 16) D0(6,0)<2> P0(12,0)<1;1,0>\n"
               "mov (M1, 16) D0(6,1)<2> P0(13,0)<1;1,0>\n"
               "mov (M1, 16) D0(7,0)<2> P0(14,0)<1;1,0>\n"
               "mov (M1, 16) D0(7,1)<2> P0(15,0)<1;1,0>\n"
               "mov (M1, 16) D1(0,0)<2> P1(0,0)<1;1,0>\n"
               "mov (M1, 16) D1(0,1)<2> P1(1,0)<1;1,0>\n"
               "mov (M1, 16) D1(1,0)<2> P1(2,0)<1;1,0>\n"
               "mov (M1, 16) D1(1,1)<2> P1(3,0)<1;1,0>\n"
               "mov (M1, 16) D1(2,0)<2> P1(4,0)<1;1,0>\n"
               "mov (M1, 16) D1(2,1)<2> P1(5,0)<1;1,0>\n"
               "mov (M1, 16) D1(3,0)<2> P1(6,0)<1;1,0>\n"
               "mov (M1, 16) D1(3,1)<2> P1(7,0)<1;1,0>\n"
               "mov (M1, 16) D1(4,0)<2> P1(8,0)<1;1,0>\n"
               "mov (M1, 16) D1(4,1)<2> P1(9,0)<1;1,0>\n"
               "mov (M1, 16) D1(5,0)<2> P1(10,0)<1;1,0>\n"
               "mov (M1, 16) D1(5,1)<2> P1(11,0)<1;1,0>\n"
               "mov (M1, 16) D1(6,0)<2> P1(12,0)<1;1,0>\n"
               "mov (M1, 16) D1(6,1)<2> P1(13,0)<1;1,0>\n"
               "mov (M1, 16) D1(7,0)<2> P1(14,0)<1;1,0>\n"
               "mov (M1, 16) D1(7,1)<2> P1(15,0)<1;1,0>\n"
               "}\n"
               : "=rw"(b0), "=rw"(b1)
               : "rw"(p0), "rw"(p1));
#else
  (void)p0;
  (void)p1;
  (void)b0;
  (void)b1;
#endif
}

template <>
inline void vnni_tap<1>(const u16x32 &p0, const u16x32 &p1, b8 &b0, b8 &b1) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("{\n"
               ".decl D0 v_type=G type=UW num_elts=256 alias=<%0,0>\n"
               ".decl D1 v_type=G type=UW num_elts=256 alias=<%1,0>\n"
               ".decl P0 v_type=G type=UW num_elts=512 alias=<%2,0>\n"
               ".decl P1 v_type=G type=UW num_elts=512 alias=<%3,0>\n"
               "mov (M1, 16) D0(0,0)<2> P0(0,1)<1;1,0>\n"
               "mov (M1, 16) D0(0,1)<2> P0(1,1)<1;1,0>\n"
               "mov (M1, 16) D0(1,0)<2> P0(2,1)<1;1,0>\n"
               "mov (M1, 16) D0(1,1)<2> P0(3,1)<1;1,0>\n"
               "mov (M1, 16) D0(2,0)<2> P0(4,1)<1;1,0>\n"
               "mov (M1, 16) D0(2,1)<2> P0(5,1)<1;1,0>\n"
               "mov (M1, 16) D0(3,0)<2> P0(6,1)<1;1,0>\n"
               "mov (M1, 16) D0(3,1)<2> P0(7,1)<1;1,0>\n"
               "mov (M1, 16) D0(4,0)<2> P0(8,1)<1;1,0>\n"
               "mov (M1, 16) D0(4,1)<2> P0(9,1)<1;1,0>\n"
               "mov (M1, 16) D0(5,0)<2> P0(10,1)<1;1,0>\n"
               "mov (M1, 16) D0(5,1)<2> P0(11,1)<1;1,0>\n"
               "mov (M1, 16) D0(6,0)<2> P0(12,1)<1;1,0>\n"
               "mov (M1, 16) D0(6,1)<2> P0(13,1)<1;1,0>\n"
               "mov (M1, 16) D0(7,0)<2> P0(14,1)<1;1,0>\n"
               "mov (M1, 16) D0(7,1)<2> P0(15,1)<1;1,0>\n"
               "mov (M1, 16) D1(0,0)<2> P1(0,1)<1;1,0>\n"
               "mov (M1, 16) D1(0,1)<2> P1(1,1)<1;1,0>\n"
               "mov (M1, 16) D1(1,0)<2> P1(2,1)<1;1,0>\n"
               "mov (M1, 16) D1(1,1)<2> P1(3,1)<1;1,0>\n"
               "mov (M1, 16) D1(2,0)<2> P1(4,1)<1;1,0>\n"
               "mov (M1, 16) D1(2,1)<2> P1(5,1)<1;1,0>\n"
               "mov (M1, 16) D1(3,0)<2> P1(6,1)<1;1,0>\n"
               "mov (M1, 16) D1(3,1)<2> P1(7,1)<1;1,0>\n"
               "mov (M1, 16) D1(4,0)<2> P1(8,1)<1;1,0>\n"
               "mov (M1, 16) D1(4,1)<2> P1(9,1)<1;1,0>\n"
               "mov (M1, 16) D1(5,0)<2> P1(10,1)<1;1,0>\n"
               "mov (M1, 16) D1(5,1)<2> P1(11,1)<1;1,0>\n"
               "mov (M1, 16) D1(6,0)<2> P1(12,1)<1;1,0>\n"
               "mov (M1, 16) D1(6,1)<2> P1(13,1)<1;1,0>\n"
               "mov (M1, 16) D1(7,0)<2> P1(14,1)<1;1,0>\n"
               "mov (M1, 16) D1(7,1)<2> P1(15,1)<1;1,0>\n"
               "}\n"
               : "=rw"(b0), "=rw"(b1)
               : "rw"(p0), "rw"(p1));
#else
  (void)p0;
  (void)p1;
  (void)b0;
  (void)b1;
#endif
}

template <>
inline void vnni_tap<2>(const u16x32 &p0, const u16x32 &p1, b8 &b0, b8 &b1) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("{\n"
               ".decl D0 v_type=G type=UW num_elts=256 alias=<%0,0>\n"
               ".decl D1 v_type=G type=UW num_elts=256 alias=<%1,0>\n"
               ".decl P0 v_type=G type=UW num_elts=512 alias=<%2,0>\n"
               ".decl P1 v_type=G type=UW num_elts=512 alias=<%3,0>\n"
               "mov (M1, 16) D0(0,0)<2> P0(0,2)<1;1,0>\n"
               "mov (M1, 16) D0(0,1)<2> P0(1,2)<1;1,0>\n"
               "mov (M1, 16) D0(1,0)<2> P0(2,2)<1;1,0>\n"
               "mov (M1, 16) D0(1,1)<2> P0(3,2)<1;1,0>\n"
               "mov (M1, 16) D0(2,0)<2> P0(4,2)<1;1,0>\n"
               "mov (M1, 16) D0(2,1)<2> P0(5,2)<1;1,0>\n"
               "mov (M1, 16) D0(3,0)<2> P0(6,2)<1;1,0>\n"
               "mov (M1, 16) D0(3,1)<2> P0(7,2)<1;1,0>\n"
               "mov (M1, 16) D0(4,0)<2> P0(8,2)<1;1,0>\n"
               "mov (M1, 16) D0(4,1)<2> P0(9,2)<1;1,0>\n"
               "mov (M1, 16) D0(5,0)<2> P0(10,2)<1;1,0>\n"
               "mov (M1, 16) D0(5,1)<2> P0(11,2)<1;1,0>\n"
               "mov (M1, 16) D0(6,0)<2> P0(12,2)<1;1,0>\n"
               "mov (M1, 16) D0(6,1)<2> P0(13,2)<1;1,0>\n"
               "mov (M1, 16) D0(7,0)<2> P0(14,2)<1;1,0>\n"
               "mov (M1, 16) D0(7,1)<2> P0(15,2)<1;1,0>\n"
               "mov (M1, 16) D1(0,0)<2> P1(0,2)<1;1,0>\n"
               "mov (M1, 16) D1(0,1)<2> P1(1,2)<1;1,0>\n"
               "mov (M1, 16) D1(1,0)<2> P1(2,2)<1;1,0>\n"
               "mov (M1, 16) D1(1,1)<2> P1(3,2)<1;1,0>\n"
               "mov (M1, 16) D1(2,0)<2> P1(4,2)<1;1,0>\n"
               "mov (M1, 16) D1(2,1)<2> P1(5,2)<1;1,0>\n"
               "mov (M1, 16) D1(3,0)<2> P1(6,2)<1;1,0>\n"
               "mov (M1, 16) D1(3,1)<2> P1(7,2)<1;1,0>\n"
               "mov (M1, 16) D1(4,0)<2> P1(8,2)<1;1,0>\n"
               "mov (M1, 16) D1(4,1)<2> P1(9,2)<1;1,0>\n"
               "mov (M1, 16) D1(5,0)<2> P1(10,2)<1;1,0>\n"
               "mov (M1, 16) D1(5,1)<2> P1(11,2)<1;1,0>\n"
               "mov (M1, 16) D1(6,0)<2> P1(12,2)<1;1,0>\n"
               "mov (M1, 16) D1(6,1)<2> P1(13,2)<1;1,0>\n"
               "mov (M1, 16) D1(7,0)<2> P1(14,2)<1;1,0>\n"
               "mov (M1, 16) D1(7,1)<2> P1(15,2)<1;1,0>\n"
               "}\n"
               : "=rw"(b0), "=rw"(b1)
               : "rw"(p0), "rw"(p1));
#else
  (void)p0;
  (void)p1;
  (void)b0;
  (void)b1;
#endif
}

template <>
inline void vnni_tap<3>(const u16x32 &p0, const u16x32 &p1, b8 &b0, b8 &b1) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("{\n"
               ".decl D0 v_type=G type=UW num_elts=256 alias=<%0,0>\n"
               ".decl D1 v_type=G type=UW num_elts=256 alias=<%1,0>\n"
               ".decl P0 v_type=G type=UW num_elts=512 alias=<%2,0>\n"
               ".decl P1 v_type=G type=UW num_elts=512 alias=<%3,0>\n"
               "mov (M1, 16) D0(0,0)<2> P0(0,3)<1;1,0>\n"
               "mov (M1, 16) D0(0,1)<2> P0(1,3)<1;1,0>\n"
               "mov (M1, 16) D0(1,0)<2> P0(2,3)<1;1,0>\n"
               "mov (M1, 16) D0(1,1)<2> P0(3,3)<1;1,0>\n"
               "mov (M1, 16) D0(2,0)<2> P0(4,3)<1;1,0>\n"
               "mov (M1, 16) D0(2,1)<2> P0(5,3)<1;1,0>\n"
               "mov (M1, 16) D0(3,0)<2> P0(6,3)<1;1,0>\n"
               "mov (M1, 16) D0(3,1)<2> P0(7,3)<1;1,0>\n"
               "mov (M1, 16) D0(4,0)<2> P0(8,3)<1;1,0>\n"
               "mov (M1, 16) D0(4,1)<2> P0(9,3)<1;1,0>\n"
               "mov (M1, 16) D0(5,0)<2> P0(10,3)<1;1,0>\n"
               "mov (M1, 16) D0(5,1)<2> P0(11,3)<1;1,0>\n"
               "mov (M1, 16) D0(6,0)<2> P0(12,3)<1;1,0>\n"
               "mov (M1, 16) D0(6,1)<2> P0(13,3)<1;1,0>\n"
               "mov (M1, 16) D0(7,0)<2> P0(14,3)<1;1,0>\n"
               "mov (M1, 16) D0(7,1)<2> P0(15,3)<1;1,0>\n"
               "mov (M1, 16) D1(0,0)<2> P1(0,3)<1;1,0>\n"
               "mov (M1, 16) D1(0,1)<2> P1(1,3)<1;1,0>\n"
               "mov (M1, 16) D1(1,0)<2> P1(2,3)<1;1,0>\n"
               "mov (M1, 16) D1(1,1)<2> P1(3,3)<1;1,0>\n"
               "mov (M1, 16) D1(2,0)<2> P1(4,3)<1;1,0>\n"
               "mov (M1, 16) D1(2,1)<2> P1(5,3)<1;1,0>\n"
               "mov (M1, 16) D1(3,0)<2> P1(6,3)<1;1,0>\n"
               "mov (M1, 16) D1(3,1)<2> P1(7,3)<1;1,0>\n"
               "mov (M1, 16) D1(4,0)<2> P1(8,3)<1;1,0>\n"
               "mov (M1, 16) D1(4,1)<2> P1(9,3)<1;1,0>\n"
               "mov (M1, 16) D1(5,0)<2> P1(10,3)<1;1,0>\n"
               "mov (M1, 16) D1(5,1)<2> P1(11,3)<1;1,0>\n"
               "mov (M1, 16) D1(6,0)<2> P1(12,3)<1;1,0>\n"
               "mov (M1, 16) D1(6,1)<2> P1(13,3)<1;1,0>\n"
               "mov (M1, 16) D1(7,0)<2> P1(14,3)<1;1,0>\n"
               "mov (M1, 16) D1(7,1)<2> P1(15,3)<1;1,0>\n"
               "}\n"
               : "=rw"(b0), "=rw"(b1)
               : "rw"(p0), "rw"(p1));
#else
  (void)p0;
  (void)p1;
  (void)b0;
  (void)b1;
#endif
}

} // namespace deepklox::conv3d_cf
