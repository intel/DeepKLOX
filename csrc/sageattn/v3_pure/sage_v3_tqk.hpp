// Copyright (C) 2026 Intel Corporation, All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Transposed-QK (TQK) building blocks of the dense BF16-score Sage V3 FMHA: S^T
// = K Q^T (lane = Q row), O^T = V^T P^T. Register images (SIMD16, 64 B GRF):
//   S^T atom a (keys 8a..8a+7): 4 GRF, GRF g words 0-15 / 16-31 = keys 8a+2g /
//   8a+2g+1, word = row. P^T: 8 GRF B operand, lane = row, dword o = slots
//   8o..8o+7 (tqk_v_slot order, low nibble first). O^T atom m: 8 GRF f32, GRF r
//   lane n = O[row n][dim 8m + r]. K / V^T panel: 64 GRF, head-dim (K) / dim
//   (V^T) half h = GRF 32h.. (A atoms = 4 GRF), one VNNI load per panel; K / V
//   scale: 4 GRF in A-scale form, Q^T: 16 GRF.
#pragma once

#include "cute/util/sycl_vec.hpp"
#include "sage_v3_online_p_p_reorder.hpp"
#include <cstdint>

namespace sage_v3_online_p_mxfp4::tqk {

using U32x4 = cute::intel::vector_t<uint32_t, 4>;
using U32x8 = cute::intel::vector_t<uint32_t, 8>;
using U32x16 = cute::intel::vector_t<uint32_t, 16>;
using U32x32 = cute::intel::vector_t<uint32_t, 32>;
using U32x64 = cute::intel::vector_t<uint32_t, 64>;
using F32x8 = cute::intel::vector_t<float, 8>;
using ScaleB = cute::intel::vector_t<uint8_t, 4>; // per-lane B scale, element 0
                                                  // / 2 = MX group 0 / 1

// Folded producer constants for the log2-domain QK scale qk: CA = BF16(qk /
// 32) (rounded to nearest even, as the unfolded producer uses it) = r
// 2^fold_exponent with r in [1, 2); Q is quantized times fold_multiplier = -r
// (normal CA only).
// Fold window width W (log2 units of u in [0.5, 1)); CA is scaled by 16 / W.
constexpr int kFoldW = 32;
// Producer constant of window width W: P bits = fold_cw(W) - W bits(TT).
constexpr int fold_cw(int W) { return (0x4100 + W * 0x3F00) & 0xffff; }
CUTE_HOST_DEVICE uint32_t fold_ca_bits(float qk) {
  uint32_t const b = sycl::bit_cast<uint32_t>(qk / 32.f);
  uint32_t const c16 = (b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u;
  return sycl::bit_cast<uint32_t>(sycl::bit_cast<float>(c16) *
                                  (16.f / float(kFoldW)));
}
CUTE_HOST_DEVICE int fold_exponent(float qk) {
  return int((fold_ca_bits(qk) >> 23) & 0xff) - 127;
}
CUTE_HOST_DEVICE float fold_multiplier(float qk) {
  uint32_t const b = fold_ca_bits(qk);
  return -sycl::bit_cast<float>((b & 0x007fffffu) | (127u << 23));
}

// One 64 B x 64-row d8 VNNI block load (4 KB) of a prepacked K / V^T panel into
// its 64-GRF register image (the quantizers store the panel in the order this
// load returns; vnni_panel_byte in the device header). YOff: rows below the
// payload's block Y (an immediate offset of the message).
template <int YOff = 0> CUTE_DEVICE void load_panel(U32x64 &dst, int *payload) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile(
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) %0:d8.1x64x64nt flat[%1+(0,%2)]"
      : "=rw"(dst)
      : "rw.u"(payload), "P"(YOff));
#endif
}

// Row max (Min: row min) of S^T (order-insensitive; lane = row on return).
#define TQK_ROW_RED_ARGS                                                       \
  : "=rw"(tmax)                                                                \
  : "rw"(S[0]), "rw"(S[1]), "rw"(S[2]), "rw"(S[3]), "rw"(S[4]), "rw"(S[5]),   \
    "rw"(S[6]), "rw"(S[7])
#define TQK_ROW_RED(OP)                                                        \
  "{\n"                                                                        \
  ".decl A0 v_type=G type=BF num_elts=128 alias=<%1,0>\n"                      \
  ".decl A1 v_type=G type=BF num_elts=128 alias=<%2,0>\n"                      \
  ".decl A2 v_type=G type=BF num_elts=128 alias=<%3,0>\n"                      \
  ".decl A3 v_type=G type=BF num_elts=128 alias=<%4,0>\n"                      \
  ".decl A4 v_type=G type=BF num_elts=128 alias=<%5,0>\n"                      \
  ".decl A5 v_type=G type=BF num_elts=128 alias=<%6,0>\n"                      \
  ".decl A6 v_type=G type=BF num_elts=128 alias=<%7,0>\n"                      \
  ".decl A7 v_type=G type=BF num_elts=128 alias=<%8,0>\n"                      \
  ".decl TM v_type=G type=F num_elts=16 alias=<%0,0>\n"                        \
  ".decl M1 v_type=G type=BF num_elts=512\n"                                   \
  ".decl M2 v_type=G type=BF num_elts=256\n"                                   \
  ".decl M3 v_type=G type=BF num_elts=128\n"                                   \
  ".decl M4 v_type=G type=BF num_elts=64\n"                                    \
  ".decl M5 v_type=G type=BF num_elts=32\n" OP                                 \
  " (M1_NM,32) M1(0,0)<1> A0(0,0)<1;1,0> A0(1,0)<1;1,0>\n" OP                  \
  " (M1_NM,32) M1(1,0)<1> A0(2,0)<1;1,0> A0(3,0)<1;1,0>\n" OP                  \
  " (M1_NM,32) M1(2,0)<1> A1(0,0)<1;1,0> A1(1,0)<1;1,0>\n" OP                  \
  " (M1_NM,32) M1(3,0)<1> A1(2,0)<1;1,0> A1(3,0)<1;1,0>\n" OP                  \
  " (M1_NM,32) M1(4,0)<1> A2(0,0)<1;1,0> A2(1,0)<1;1,0>\n" OP                  \
  " (M1_NM,32) M1(5,0)<1> A2(2,0)<1;1,0> A2(3,0)<1;1,0>\n" OP                  \
  " (M1_NM,32) M1(6,0)<1> A3(0,0)<1;1,0> A3(1,0)<1;1,0>\n" OP                  \
  " (M1_NM,32) M1(7,0)<1> A3(2,0)<1;1,0> A3(3,0)<1;1,0>\n" OP                  \
  " (M1_NM,32) M1(8,0)<1> A4(0,0)<1;1,0> A4(1,0)<1;1,0>\n" OP                  \
  " (M1_NM,32) M1(9,0)<1> A4(2,0)<1;1,0> A4(3,0)<1;1,0>\n" OP                  \
  " (M1_NM,32) M1(10,0)<1> A5(0,0)<1;1,0> A5(1,0)<1;1,0>\n" OP                 \
  " (M1_NM,32) M1(11,0)<1> A5(2,0)<1;1,0> A5(3,0)<1;1,0>\n" OP                 \
  " (M1_NM,32) M1(12,0)<1> A6(0,0)<1;1,0> A6(1,0)<1;1,0>\n" OP                 \
  " (M1_NM,32) M1(13,0)<1> A6(2,0)<1;1,0> A6(3,0)<1;1,0>\n" OP                 \
  " (M1_NM,32) M1(14,0)<1> A7(0,0)<1;1,0> A7(1,0)<1;1,0>\n" OP                 \
  " (M1_NM,32) M1(15,0)<1> A7(2,0)<1;1,0> A7(3,0)<1;1,0>\n" OP                 \
  " (M1_NM,32) M2(0,0)<1> M1(0,0)<1;1,0> M1(8,0)<1;1,0>\n" OP                  \
  " (M1_NM,32) M2(1,0)<1> M1(1,0)<1;1,0> M1(9,0)<1;1,0>\n" OP                  \
  " (M1_NM,32) M2(2,0)<1> M1(2,0)<1;1,0> M1(10,0)<1;1,0>\n" OP                 \
  " (M1_NM,32) M2(3,0)<1> M1(3,0)<1;1,0> M1(11,0)<1;1,0>\n" OP                 \
  " (M1_NM,32) M2(4,0)<1> M1(4,0)<1;1,0> M1(12,0)<1;1,0>\n" OP                 \
  " (M1_NM,32) M2(5,0)<1> M1(5,0)<1;1,0> M1(13,0)<1;1,0>\n" OP                 \
  " (M1_NM,32) M2(6,0)<1> M1(6,0)<1;1,0> M1(14,0)<1;1,0>\n" OP                 \
  " (M1_NM,32) M2(7,0)<1> M1(7,0)<1;1,0> M1(15,0)<1;1,0>\n" OP                 \
  " (M1_NM,32) M3(0,0)<1> M2(0,0)<1;1,0> M2(4,0)<1;1,0>\n" OP                  \
  " (M1_NM,32) M3(1,0)<1> M2(1,0)<1;1,0> M2(5,0)<1;1,0>\n" OP                  \
  " (M1_NM,32) M3(2,0)<1> M2(2,0)<1;1,0> M2(6,0)<1;1,0>\n" OP                  \
  " (M1_NM,32) M3(3,0)<1> M2(3,0)<1;1,0> M2(7,0)<1;1,0>\n" OP                  \
  " (M1_NM,32) M4(0,0)<1> M3(0,0)<1;1,0> M3(2,0)<1;1,0>\n" OP                  \
  " (M1_NM,32) M4(1,0)<1> M3(1,0)<1;1,0> M3(3,0)<1;1,0>\n" OP                  \
  " (M1_NM,32) M5(0,0)<1> M4(0,0)<1;1,0> M4(1,0)<1;1,0>\n" OP                  \
  " (M1_NM,16) TM(0,0)<1> M5(0,0)<1;1,0> M5(0,16)<1;1,0>\n"                    \
  "}\n"
template <bool Min = false>
CUTE_DEVICE void row_max(float &tmax, BF16ScoreAtoms const &S) {
#if defined(__SYCL_DEVICE_ONLY__)
  if constexpr (Min)
    asm(TQK_ROW_RED("min") TQK_ROW_RED_ARGS);
  else
    asm(TQK_ROW_RED("max") TQK_ROW_RED_ARGS);
#endif
}
#undef TQK_ROW_RED
#undef TQK_ROW_RED_ARGS

// BF16 P producer on S^T (same arithmetic as bf16s_exp_pack_rows), writing P^T.
// The atoms enter in the order 0,2,4,6,1,3,5,7 so P^T dwords 0-3 hold keys k %
// 16 < 8 (V's MX group 0, as in F2) and dwords 4-7 the rest.
CUTE_DEVICE void exp_pack(BF16ScoreAtoms const &S, float da, uint16_t ca_bf,
                          uint16_t row_max_bf, U32x8 &pt) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("{\n"
               ".decl OUT0 v_type=G type=UD num_elts=16 alias=<%0,0>\n"
               ".decl OUT1 v_type=G type=UD num_elts=16 alias=<%0,64>\n"
               ".decl OUT2 v_type=G type=UD num_elts=16 alias=<%0,128>\n"
               ".decl OUT3 v_type=G type=UD num_elts=16 alias=<%0,192>\n"
               ".decl OUT4 v_type=G type=UD num_elts=16 alias=<%0,256>\n"
               ".decl OUT5 v_type=G type=UD num_elts=16 alias=<%0,320>\n"
               ".decl OUT6 v_type=G type=UD num_elts=16 alias=<%0,384>\n"
               ".decl OUT7 v_type=G type=UD num_elts=16 alias=<%0,448>\n"
               ".decl A0 v_type=G type=BF num_elts=128 alias=<%1,0>\n"
               ".decl A1 v_type=G type=BF num_elts=128 alias=<%2,0>\n"
               ".decl A2 v_type=G type=BF num_elts=128 alias=<%3,0>\n"
               ".decl A3 v_type=G type=BF num_elts=128 alias=<%4,0>\n"
               ".decl A4 v_type=G type=BF num_elts=128 alias=<%5,0>\n"
               ".decl A5 v_type=G type=BF num_elts=128 alias=<%6,0>\n"
               ".decl A6 v_type=G type=BF num_elts=128 alias=<%7,0>\n"
               ".decl A7 v_type=G type=BF num_elts=128 alias=<%8,0>\n"
               ".decl DAF v_type=G type=F num_elts=16 alias=<%9,0>\n"
               ".decl CA v_type=G type=BF num_elts=1 alias=<%10,0>\n"
               ".decl RM v_type=G type=BF num_elts=16 alias=<%11,0>\n"
               ".decl RMV v_type=G type=BF num_elts=32\n"
               ".decl DAV v_type=G type=BF num_elts=32\n"
               ".decl IM v_type=G type=UW num_elts=2\n"
               ".decl DD v_type=G type=BF num_elts=128\n"
               ".decl TT v_type=G type=BF num_elts=128\n"
               ".decl TTU v_type=G type=UW num_elts=128 alias=<TT,0>\n"
               ".decl PRU v_type=G type=UW num_elts=128\n"
               ".decl PRD0 v_type=G type=UD num_elts=16 alias=<PRU,0>\n"
               ".decl PRD1 v_type=G type=UD num_elts=16 alias=<PRU,64>\n"
               ".decl PRD2 v_type=G type=UD num_elts=16 alias=<PRU,128>\n"
               ".decl PRD3 v_type=G type=UD num_elts=16 alias=<PRU,192>\n"
               ".decl C0 v_type=G type=UD num_elts=16 align=wordx32\n"
               ".decl C1 v_type=G type=UD num_elts=16 align=wordx32\n"
               ".decl CC v_type=G type=UD num_elts=32\n"
               ".decl CCW v_type=G type=UW num_elts=64 alias=<CC,0>\n"
               ".decl SH v_type=G type=UD num_elts=16\n"
               "mov (M1_NM,16) RMV(0,0)<1> RM(0,0)<1;1,0>\n"
               "mov (M1_NM,16) RMV(0,16)<1> RM(0,0)<1;1,0>\n"
               "mov (M1_NM,16) DAV(0,0)<1> DAF(0,0)<1;1,0>\n"
               "mov (M1_NM,16) DAV(0,16)<1> DAF(0,0)<1;1,0>\n"
               "mov (M1_NM,1) IM(0,0)<1> 0xFFF0:uw\n"
               "mov (M1_NM,1) IM(0,1)<1> 0x3100:uw\n"
               "add (M1_NM,32) DD(0,0)<1> A0(0,0)<1;1,0> (-)RMV(0,0)<1;1,0>\n"
               "mad.sat (M1_NM,32) TT(0,0)<1> (-)DD(0,0)<1;1,0> CA(0,0)<0;1,0> "
               "DAV(0,0)<1;1,0>\n"
               "mad (M1_NM,32) PRU(0,0)<1> TTU(0,0)<1;1,0> IM(0,0)<0;1,0> "
               "IM(0,1)<0;1,0>\n"
               "add (M1_NM,32) DD(1,0)<1> A0(1,0)<1;1,0> (-)RMV(0,0)<1;1,0>\n"
               "mad.sat (M1_NM,32) TT(1,0)<1> (-)DD(1,0)<1;1,0> CA(0,0)<0;1,0> "
               "DAV(0,0)<1;1,0>\n"
               "mad (M1_NM,32) PRU(1,0)<1> TTU(1,0)<1;1,0> IM(0,0)<0;1,0> "
               "IM(0,1)<0;1,0>\n"
               "add (M1_NM,32) DD(2,0)<1> A0(2,0)<1;1,0> (-)RMV(0,0)<1;1,0>\n"
               "mad.sat (M1_NM,32) TT(2,0)<1> (-)DD(2,0)<1;1,0> CA(0,0)<0;1,0> "
               "DAV(0,0)<1;1,0>\n"
               "mad (M1_NM,32) PRU(2,0)<1> TTU(2,0)<1;1,0> IM(0,0)<0;1,0> "
               "IM(0,1)<0;1,0>\n"
               "add (M1_NM,32) DD(3,0)<1> A0(3,0)<1;1,0> (-)RMV(0,0)<1;1,0>\n"
               "mad.sat (M1_NM,32) TT(3,0)<1> (-)DD(3,0)<1;1,0> CA(0,0)<0;1,0> "
               "DAV(0,0)<1;1,0>\n"
               "mad (M1_NM,32) PRU(3,0)<1> TTU(3,0)<1;1,0> IM(0,0)<0;1,0> "
               "IM(0,1)<0;1,0>\n"
               "dnscl.bftoe2m1.mode1.rne (M1,16) C0.0 PRD0.0 PRD1.0 %%null.0\n"
               "dnscl.bftoe2m1.mode3.rne (M1,16) C1.0 PRD2.0 PRD3.0 %%null.0\n"
               "or (M1_NM,16) CC(0,0)<1> C0(0,0)<1;1,0> C1(0,0)<1;1,0>\n"
               "add (M1_NM,32) DD(0,0)<1> A1(0,0)<1;1,0> (-)RMV(0,0)<1;1,0>\n"
               "mad.sat (M1_NM,32) TT(0,0)<1> (-)DD(0,0)<1;1,0> CA(0,0)<0;1,0> "
               "DAV(0,0)<1;1,0>\n"
               "mad (M1_NM,32) PRU(0,0)<1> TTU(0,0)<1;1,0> IM(0,0)<0;1,0> "
               "IM(0,1)<0;1,0>\n"
               "add (M1_NM,32) DD(1,0)<1> A1(1,0)<1;1,0> (-)RMV(0,0)<1;1,0>\n"
               "mad.sat (M1_NM,32) TT(1,0)<1> (-)DD(1,0)<1;1,0> CA(0,0)<0;1,0> "
               "DAV(0,0)<1;1,0>\n"
               "mad (M1_NM,32) PRU(1,0)<1> TTU(1,0)<1;1,0> IM(0,0)<0;1,0> "
               "IM(0,1)<0;1,0>\n"
               "add (M1_NM,32) DD(2,0)<1> A1(2,0)<1;1,0> (-)RMV(0,0)<1;1,0>\n"
               "mad.sat (M1_NM,32) TT(2,0)<1> (-)DD(2,0)<1;1,0> CA(0,0)<0;1,0> "
               "DAV(0,0)<1;1,0>\n"
               "mad (M1_NM,32) PRU(2,0)<1> TTU(2,0)<1;1,0> IM(0,0)<0;1,0> "
               "IM(0,1)<0;1,0>\n"
               "add (M1_NM,32) DD(3,0)<1> A1(3,0)<1;1,0> (-)RMV(0,0)<1;1,0>\n"
               "mad.sat (M1_NM,32) TT(3,0)<1> (-)DD(3,0)<1;1,0> CA(0,0)<0;1,0> "
               "DAV(0,0)<1;1,0>\n"
               "mad (M1_NM,32) PRU(3,0)<1> TTU(3,0)<1;1,0> IM(0,0)<0;1,0> "
               "IM(0,1)<0;1,0>\n"
               "dnscl.bftoe2m1.mode1.rne (M1,16) C0.0 PRD0.0 PRD1.0 %%null.0\n"
               "dnscl.bftoe2m1.mode3.rne (M1,16) C1.0 PRD2.0 PRD3.0 %%null.0\n"
               "or (M1_NM,16) CC(1,0)<1> C0(0,0)<1;1,0> C1(0,0)<1;1,0>\n"
               "shl (M1_NM,16) SH(0,0)<1> CCW(1,0)<1;1,0> 0x10:ud\n"
               "add (M1_NM,16) OUT0(0,0)<1> CCW(0,0)<1;1,0> SH(0,0)<1;1,0>\n"
               "shl (M1_NM,16) SH(0,0)<1> CCW(1,16)<1;1,0> 0x10:ud\n"
               "add (M1_NM,16) OUT1(0,0)<1> CCW(0,16)<1;1,0> SH(0,0)<1;1,0>\n"
               "add (M1_NM,32) DD(0,0)<1> A2(0,0)<1;1,0> (-)RMV(0,0)<1;1,0>\n"
               "mad.sat (M1_NM,32) TT(0,0)<1> (-)DD(0,0)<1;1,0> CA(0,0)<0;1,0> "
               "DAV(0,0)<1;1,0>\n"
               "mad (M1_NM,32) PRU(0,0)<1> TTU(0,0)<1;1,0> IM(0,0)<0;1,0> "
               "IM(0,1)<0;1,0>\n"
               "add (M1_NM,32) DD(1,0)<1> A2(1,0)<1;1,0> (-)RMV(0,0)<1;1,0>\n"
               "mad.sat (M1_NM,32) TT(1,0)<1> (-)DD(1,0)<1;1,0> CA(0,0)<0;1,0> "
               "DAV(0,0)<1;1,0>\n"
               "mad (M1_NM,32) PRU(1,0)<1> TTU(1,0)<1;1,0> IM(0,0)<0;1,0> "
               "IM(0,1)<0;1,0>\n"
               "add (M1_NM,32) DD(2,0)<1> A2(2,0)<1;1,0> (-)RMV(0,0)<1;1,0>\n"
               "mad.sat (M1_NM,32) TT(2,0)<1> (-)DD(2,0)<1;1,0> CA(0,0)<0;1,0> "
               "DAV(0,0)<1;1,0>\n"
               "mad (M1_NM,32) PRU(2,0)<1> TTU(2,0)<1;1,0> IM(0,0)<0;1,0> "
               "IM(0,1)<0;1,0>\n"
               "add (M1_NM,32) DD(3,0)<1> A2(3,0)<1;1,0> (-)RMV(0,0)<1;1,0>\n"
               "mad.sat (M1_NM,32) TT(3,0)<1> (-)DD(3,0)<1;1,0> CA(0,0)<0;1,0> "
               "DAV(0,0)<1;1,0>\n"
               "mad (M1_NM,32) PRU(3,0)<1> TTU(3,0)<1;1,0> IM(0,0)<0;1,0> "
               "IM(0,1)<0;1,0>\n"
               "dnscl.bftoe2m1.mode1.rne (M1,16) C0.0 PRD0.0 PRD1.0 %%null.0\n"
               "dnscl.bftoe2m1.mode3.rne (M1,16) C1.0 PRD2.0 PRD3.0 %%null.0\n"
               "or (M1_NM,16) CC(0,0)<1> C0(0,0)<1;1,0> C1(0,0)<1;1,0>\n"
               "add (M1_NM,32) DD(0,0)<1> A3(0,0)<1;1,0> (-)RMV(0,0)<1;1,0>\n"
               "mad.sat (M1_NM,32) TT(0,0)<1> (-)DD(0,0)<1;1,0> CA(0,0)<0;1,0> "
               "DAV(0,0)<1;1,0>\n"
               "mad (M1_NM,32) PRU(0,0)<1> TTU(0,0)<1;1,0> IM(0,0)<0;1,0> "
               "IM(0,1)<0;1,0>\n"
               "add (M1_NM,32) DD(1,0)<1> A3(1,0)<1;1,0> (-)RMV(0,0)<1;1,0>\n"
               "mad.sat (M1_NM,32) TT(1,0)<1> (-)DD(1,0)<1;1,0> CA(0,0)<0;1,0> "
               "DAV(0,0)<1;1,0>\n"
               "mad (M1_NM,32) PRU(1,0)<1> TTU(1,0)<1;1,0> IM(0,0)<0;1,0> "
               "IM(0,1)<0;1,0>\n"
               "add (M1_NM,32) DD(2,0)<1> A3(2,0)<1;1,0> (-)RMV(0,0)<1;1,0>\n"
               "mad.sat (M1_NM,32) TT(2,0)<1> (-)DD(2,0)<1;1,0> CA(0,0)<0;1,0> "
               "DAV(0,0)<1;1,0>\n"
               "mad (M1_NM,32) PRU(2,0)<1> TTU(2,0)<1;1,0> IM(0,0)<0;1,0> "
               "IM(0,1)<0;1,0>\n"
               "add (M1_NM,32) DD(3,0)<1> A3(3,0)<1;1,0> (-)RMV(0,0)<1;1,0>\n"
               "mad.sat (M1_NM,32) TT(3,0)<1> (-)DD(3,0)<1;1,0> CA(0,0)<0;1,0> "
               "DAV(0,0)<1;1,0>\n"
               "mad (M1_NM,32) PRU(3,0)<1> TTU(3,0)<1;1,0> IM(0,0)<0;1,0> "
               "IM(0,1)<0;1,0>\n"
               "dnscl.bftoe2m1.mode1.rne (M1,16) C0.0 PRD0.0 PRD1.0 %%null.0\n"
               "dnscl.bftoe2m1.mode3.rne (M1,16) C1.0 PRD2.0 PRD3.0 %%null.0\n"
               "or (M1_NM,16) CC(1,0)<1> C0(0,0)<1;1,0> C1(0,0)<1;1,0>\n"
               "shl (M1_NM,16) SH(0,0)<1> CCW(1,0)<1;1,0> 0x10:ud\n"
               "add (M1_NM,16) OUT2(0,0)<1> CCW(0,0)<1;1,0> SH(0,0)<1;1,0>\n"
               "shl (M1_NM,16) SH(0,0)<1> CCW(1,16)<1;1,0> 0x10:ud\n"
               "add (M1_NM,16) OUT3(0,0)<1> CCW(0,16)<1;1,0> SH(0,0)<1;1,0>\n"
               "add (M1_NM,32) DD(0,0)<1> A4(0,0)<1;1,0> (-)RMV(0,0)<1;1,0>\n"
               "mad.sat (M1_NM,32) TT(0,0)<1> (-)DD(0,0)<1;1,0> CA(0,0)<0;1,0> "
               "DAV(0,0)<1;1,0>\n"
               "mad (M1_NM,32) PRU(0,0)<1> TTU(0,0)<1;1,0> IM(0,0)<0;1,0> "
               "IM(0,1)<0;1,0>\n"
               "add (M1_NM,32) DD(1,0)<1> A4(1,0)<1;1,0> (-)RMV(0,0)<1;1,0>\n"
               "mad.sat (M1_NM,32) TT(1,0)<1> (-)DD(1,0)<1;1,0> CA(0,0)<0;1,0> "
               "DAV(0,0)<1;1,0>\n"
               "mad (M1_NM,32) PRU(1,0)<1> TTU(1,0)<1;1,0> IM(0,0)<0;1,0> "
               "IM(0,1)<0;1,0>\n"
               "add (M1_NM,32) DD(2,0)<1> A4(2,0)<1;1,0> (-)RMV(0,0)<1;1,0>\n"
               "mad.sat (M1_NM,32) TT(2,0)<1> (-)DD(2,0)<1;1,0> CA(0,0)<0;1,0> "
               "DAV(0,0)<1;1,0>\n"
               "mad (M1_NM,32) PRU(2,0)<1> TTU(2,0)<1;1,0> IM(0,0)<0;1,0> "
               "IM(0,1)<0;1,0>\n"
               "add (M1_NM,32) DD(3,0)<1> A4(3,0)<1;1,0> (-)RMV(0,0)<1;1,0>\n"
               "mad.sat (M1_NM,32) TT(3,0)<1> (-)DD(3,0)<1;1,0> CA(0,0)<0;1,0> "
               "DAV(0,0)<1;1,0>\n"
               "mad (M1_NM,32) PRU(3,0)<1> TTU(3,0)<1;1,0> IM(0,0)<0;1,0> "
               "IM(0,1)<0;1,0>\n"
               "dnscl.bftoe2m1.mode1.rne (M1,16) C0.0 PRD0.0 PRD1.0 %%null.0\n"
               "dnscl.bftoe2m1.mode3.rne (M1,16) C1.0 PRD2.0 PRD3.0 %%null.0\n"
               "or (M1_NM,16) CC(0,0)<1> C0(0,0)<1;1,0> C1(0,0)<1;1,0>\n"
               "add (M1_NM,32) DD(0,0)<1> A5(0,0)<1;1,0> (-)RMV(0,0)<1;1,0>\n"
               "mad.sat (M1_NM,32) TT(0,0)<1> (-)DD(0,0)<1;1,0> CA(0,0)<0;1,0> "
               "DAV(0,0)<1;1,0>\n"
               "mad (M1_NM,32) PRU(0,0)<1> TTU(0,0)<1;1,0> IM(0,0)<0;1,0> "
               "IM(0,1)<0;1,0>\n"
               "add (M1_NM,32) DD(1,0)<1> A5(1,0)<1;1,0> (-)RMV(0,0)<1;1,0>\n"
               "mad.sat (M1_NM,32) TT(1,0)<1> (-)DD(1,0)<1;1,0> CA(0,0)<0;1,0> "
               "DAV(0,0)<1;1,0>\n"
               "mad (M1_NM,32) PRU(1,0)<1> TTU(1,0)<1;1,0> IM(0,0)<0;1,0> "
               "IM(0,1)<0;1,0>\n"
               "add (M1_NM,32) DD(2,0)<1> A5(2,0)<1;1,0> (-)RMV(0,0)<1;1,0>\n"
               "mad.sat (M1_NM,32) TT(2,0)<1> (-)DD(2,0)<1;1,0> CA(0,0)<0;1,0> "
               "DAV(0,0)<1;1,0>\n"
               "mad (M1_NM,32) PRU(2,0)<1> TTU(2,0)<1;1,0> IM(0,0)<0;1,0> "
               "IM(0,1)<0;1,0>\n"
               "add (M1_NM,32) DD(3,0)<1> A5(3,0)<1;1,0> (-)RMV(0,0)<1;1,0>\n"
               "mad.sat (M1_NM,32) TT(3,0)<1> (-)DD(3,0)<1;1,0> CA(0,0)<0;1,0> "
               "DAV(0,0)<1;1,0>\n"
               "mad (M1_NM,32) PRU(3,0)<1> TTU(3,0)<1;1,0> IM(0,0)<0;1,0> "
               "IM(0,1)<0;1,0>\n"
               "dnscl.bftoe2m1.mode1.rne (M1,16) C0.0 PRD0.0 PRD1.0 %%null.0\n"
               "dnscl.bftoe2m1.mode3.rne (M1,16) C1.0 PRD2.0 PRD3.0 %%null.0\n"
               "or (M1_NM,16) CC(1,0)<1> C0(0,0)<1;1,0> C1(0,0)<1;1,0>\n"
               "shl (M1_NM,16) SH(0,0)<1> CCW(1,0)<1;1,0> 0x10:ud\n"
               "add (M1_NM,16) OUT4(0,0)<1> CCW(0,0)<1;1,0> SH(0,0)<1;1,0>\n"
               "shl (M1_NM,16) SH(0,0)<1> CCW(1,16)<1;1,0> 0x10:ud\n"
               "add (M1_NM,16) OUT5(0,0)<1> CCW(0,16)<1;1,0> SH(0,0)<1;1,0>\n"
               "add (M1_NM,32) DD(0,0)<1> A6(0,0)<1;1,0> (-)RMV(0,0)<1;1,0>\n"
               "mad.sat (M1_NM,32) TT(0,0)<1> (-)DD(0,0)<1;1,0> CA(0,0)<0;1,0> "
               "DAV(0,0)<1;1,0>\n"
               "mad (M1_NM,32) PRU(0,0)<1> TTU(0,0)<1;1,0> IM(0,0)<0;1,0> "
               "IM(0,1)<0;1,0>\n"
               "add (M1_NM,32) DD(1,0)<1> A6(1,0)<1;1,0> (-)RMV(0,0)<1;1,0>\n"
               "mad.sat (M1_NM,32) TT(1,0)<1> (-)DD(1,0)<1;1,0> CA(0,0)<0;1,0> "
               "DAV(0,0)<1;1,0>\n"
               "mad (M1_NM,32) PRU(1,0)<1> TTU(1,0)<1;1,0> IM(0,0)<0;1,0> "
               "IM(0,1)<0;1,0>\n"
               "add (M1_NM,32) DD(2,0)<1> A6(2,0)<1;1,0> (-)RMV(0,0)<1;1,0>\n"
               "mad.sat (M1_NM,32) TT(2,0)<1> (-)DD(2,0)<1;1,0> CA(0,0)<0;1,0> "
               "DAV(0,0)<1;1,0>\n"
               "mad (M1_NM,32) PRU(2,0)<1> TTU(2,0)<1;1,0> IM(0,0)<0;1,0> "
               "IM(0,1)<0;1,0>\n"
               "add (M1_NM,32) DD(3,0)<1> A6(3,0)<1;1,0> (-)RMV(0,0)<1;1,0>\n"
               "mad.sat (M1_NM,32) TT(3,0)<1> (-)DD(3,0)<1;1,0> CA(0,0)<0;1,0> "
               "DAV(0,0)<1;1,0>\n"
               "mad (M1_NM,32) PRU(3,0)<1> TTU(3,0)<1;1,0> IM(0,0)<0;1,0> "
               "IM(0,1)<0;1,0>\n"
               "dnscl.bftoe2m1.mode1.rne (M1,16) C0.0 PRD0.0 PRD1.0 %%null.0\n"
               "dnscl.bftoe2m1.mode3.rne (M1,16) C1.0 PRD2.0 PRD3.0 %%null.0\n"
               "or (M1_NM,16) CC(0,0)<1> C0(0,0)<1;1,0> C1(0,0)<1;1,0>\n"
               "add (M1_NM,32) DD(0,0)<1> A7(0,0)<1;1,0> (-)RMV(0,0)<1;1,0>\n"
               "mad.sat (M1_NM,32) TT(0,0)<1> (-)DD(0,0)<1;1,0> CA(0,0)<0;1,0> "
               "DAV(0,0)<1;1,0>\n"
               "mad (M1_NM,32) PRU(0,0)<1> TTU(0,0)<1;1,0> IM(0,0)<0;1,0> "
               "IM(0,1)<0;1,0>\n"
               "add (M1_NM,32) DD(1,0)<1> A7(1,0)<1;1,0> (-)RMV(0,0)<1;1,0>\n"
               "mad.sat (M1_NM,32) TT(1,0)<1> (-)DD(1,0)<1;1,0> CA(0,0)<0;1,0> "
               "DAV(0,0)<1;1,0>\n"
               "mad (M1_NM,32) PRU(1,0)<1> TTU(1,0)<1;1,0> IM(0,0)<0;1,0> "
               "IM(0,1)<0;1,0>\n"
               "add (M1_NM,32) DD(2,0)<1> A7(2,0)<1;1,0> (-)RMV(0,0)<1;1,0>\n"
               "mad.sat (M1_NM,32) TT(2,0)<1> (-)DD(2,0)<1;1,0> CA(0,0)<0;1,0> "
               "DAV(0,0)<1;1,0>\n"
               "mad (M1_NM,32) PRU(2,0)<1> TTU(2,0)<1;1,0> IM(0,0)<0;1,0> "
               "IM(0,1)<0;1,0>\n"
               "add (M1_NM,32) DD(3,0)<1> A7(3,0)<1;1,0> (-)RMV(0,0)<1;1,0>\n"
               "mad.sat (M1_NM,32) TT(3,0)<1> (-)DD(3,0)<1;1,0> CA(0,0)<0;1,0> "
               "DAV(0,0)<1;1,0>\n"
               "mad (M1_NM,32) PRU(3,0)<1> TTU(3,0)<1;1,0> IM(0,0)<0;1,0> "
               "IM(0,1)<0;1,0>\n"
               "dnscl.bftoe2m1.mode1.rne (M1,16) C0.0 PRD0.0 PRD1.0 %%null.0\n"
               "dnscl.bftoe2m1.mode3.rne (M1,16) C1.0 PRD2.0 PRD3.0 %%null.0\n"
               "or (M1_NM,16) CC(1,0)<1> C0(0,0)<1;1,0> C1(0,0)<1;1,0>\n"
               "shl (M1_NM,16) SH(0,0)<1> CCW(1,0)<1;1,0> 0x10:ud\n"
               "add (M1_NM,16) OUT6(0,0)<1> CCW(0,0)<1;1,0> SH(0,0)<1;1,0>\n"
               "shl (M1_NM,16) SH(0,0)<1> CCW(1,16)<1;1,0> 0x10:ud\n"
               "add (M1_NM,16) OUT7(0,0)<1> CCW(0,16)<1;1,0> SH(0,0)<1;1,0>\n"
               "}\n"
               : "=rw"(pt)
               : "rw"(S[0]), "rw"(S[2]), "rw"(S[4]), "rw"(S[6]), "rw"(S[1]),
                 "rw"(S[3]), "rw"(S[5]), "rw"(S[7]), "rw"(da), "rw.u"(ca_bf),
                 "rw"(row_max_bf));
#endif
}

// exp_pack on centred scores S' = S - c (QK accumulated onto -c, qk_atom<...,
// true>): u = sat(DA' - s' CA) with DA' = da + (m - c) ca (lane = row), one mad
// per GRF instead of a subtract and a mad. W: window width of the folded loop
// (16: the unfolded producer); UniformCA = false takes ca_bf from a register.
template <bool UniformCA = true, int W = 16>
CUTE_DEVICE void exp_pack_c(BF16ScoreAtoms const &S, float da_c, uint16_t ca_bf,
                            U32x8 &pt) {
#if defined(__SYCL_DEVICE_ONLY__)
#define TQK_EXP_PACK_C_ASM                                                     \
  "{\n"                                                                        \
  ".decl OW0 v_type=G type=UW num_elts=64 alias=<%0,0>\n"                      \
  ".decl OW1 v_type=G type=UW num_elts=64 alias=<%0,128>\n"                    \
  ".decl OW2 v_type=G type=UW num_elts=64 alias=<%0,256>\n"                    \
  ".decl OW3 v_type=G type=UW num_elts=64 alias=<%0,384>\n"                    \
  ".decl A0 v_type=G type=BF num_elts=128 alias=<%1,0>\n"                      \
  ".decl A1 v_type=G type=BF num_elts=128 alias=<%2,0>\n"                      \
  ".decl A2 v_type=G type=BF num_elts=128 alias=<%3,0>\n"                      \
  ".decl A3 v_type=G type=BF num_elts=128 alias=<%4,0>\n"                      \
  ".decl A4 v_type=G type=BF num_elts=128 alias=<%5,0>\n"                      \
  ".decl A5 v_type=G type=BF num_elts=128 alias=<%6,0>\n"                      \
  ".decl A6 v_type=G type=BF num_elts=128 alias=<%7,0>\n"                      \
  ".decl A7 v_type=G type=BF num_elts=128 alias=<%8,0>\n"                      \
  ".decl DAF v_type=G type=F num_elts=16 alias=<%9,0>\n"                       \
  ".decl CA v_type=G type=BF num_elts=1 alias=<%10,0>\n"                       \
  ".decl DAV v_type=G type=BF num_elts=32\n"                                   \
  ".decl IM v_type=G type=UW num_elts=2\n"                                     \
  ".decl TT v_type=G type=BF num_elts=128\n"                                   \
  ".decl TTU v_type=G type=UW num_elts=128 alias=<TT,0>\n"                     \
  ".decl PRU v_type=G type=UW num_elts=128\n"                                  \
  ".decl PRD0 v_type=G type=UD num_elts=16 alias=<PRU,0>\n"                    \
  ".decl PRD1 v_type=G type=UD num_elts=16 alias=<PRU,64>\n"                   \
  ".decl PRD2 v_type=G type=UD num_elts=16 alias=<PRU,128>\n"                  \
  ".decl PRD3 v_type=G type=UD num_elts=16 alias=<PRU,192>\n"                  \
  ".decl C0 v_type=G type=UD num_elts=16 align=wordx32\n"                      \
  ".decl C1 v_type=G type=UD num_elts=16 align=wordx32\n"                      \
  ".decl CC v_type=G type=UD num_elts=32\n"                                    \
  ".decl CCW v_type=G type=UW num_elts=64 alias=<CC,0>\n"                      \
  ".decl TTB v_type=G type=BF num_elts=128\n"                                  \
  ".decl TTUB v_type=G type=UW num_elts=128 alias=<TTB,0>\n"                   \
  ".decl PRUB v_type=G type=UW num_elts=128\n"                                 \
  ".decl PRDB0 v_type=G type=UD num_elts=16 alias=<PRUB,0>\n"                  \
  ".decl PRDB1 v_type=G type=UD num_elts=16 alias=<PRUB,64>\n"                 \
  ".decl PRDB2 v_type=G type=UD num_elts=16 alias=<PRUB,128>\n"                \
  ".decl PRDB3 v_type=G type=UD num_elts=16 alias=<PRUB,192>\n"                \
  ".decl C0B v_type=G type=UD num_elts=16 align=wordx32\n"                     \
  ".decl C1B v_type=G type=UD num_elts=16 align=wordx32\n"                     \
  ".decl CCB v_type=G type=UD num_elts=32\n"                                   \
  ".decl CCWB v_type=G type=UW num_elts=64 alias=<CCB,0>\n"                    \
  "mov (M1_NM,16) DAV(0,0)<1> DAF(0,0)<1;1,0>\n"                               \
  "mov (M1_NM,16) DAV(0,16)<1> DAF(0,0)<1;1,0>\n"                              \
  "mov (M1_NM,1) IM(0,0)<1> %11:uw\n"                                         \
  "mov (M1_NM,1) IM(0,1)<1> %12:uw\n"                                         \
  "mad.sat (M1_NM,32) TT(0,0)<1> (-)A0(0,0)<1;1,0> CA(0,0)<0;1,0> "            \
  "DAV(0,0)<1;1,0>\n"                                                          \
  "mad (M1_NM,32) PRU(0,0)<1> TTU(0,0)<1;1,0> IM(0,0)<0;1,0> "                 \
  "IM(0,1)<0;1,0>\n"                                                           \
  "mad.sat (M1_NM,32) TT(1,0)<1> (-)A0(1,0)<1;1,0> CA(0,0)<0;1,0> "            \
  "DAV(0,0)<1;1,0>\n"                                                          \
  "mad (M1_NM,32) PRU(1,0)<1> TTU(1,0)<1;1,0> IM(0,0)<0;1,0> "                 \
  "IM(0,1)<0;1,0>\n"                                                           \
  "mad.sat (M1_NM,32) TT(2,0)<1> (-)A0(2,0)<1;1,0> CA(0,0)<0;1,0> "            \
  "DAV(0,0)<1;1,0>\n"                                                          \
  "mad (M1_NM,32) PRU(2,0)<1> TTU(2,0)<1;1,0> IM(0,0)<0;1,0> "                 \
  "IM(0,1)<0;1,0>\n"                                                           \
  "mad.sat (M1_NM,32) TT(3,0)<1> (-)A0(3,0)<1;1,0> CA(0,0)<0;1,0> "            \
  "DAV(0,0)<1;1,0>\n"                                                          \
  "mad (M1_NM,32) PRU(3,0)<1> TTU(3,0)<1;1,0> IM(0,0)<0;1,0> "                 \
  "IM(0,1)<0;1,0>\n"                                                           \
  "dnscl.bftoe2m1.mode1.rne (M1,16) C0.0 PRD0.0 PRD1.0 %%null.0\n"             \
  "dnscl.bftoe2m1.mode3.rne (M1,16) C1.0 PRD2.0 PRD3.0 %%null.0\n"             \
  "or (M1_NM,16) CC(0,0)<1> C0(0,0)<1;1,0> C1(0,0)<1;1,0>\n"                   \
  "mad.sat (M1_NM,32) TTB(0,0)<1> (-)A1(0,0)<1;1,0> CA(0,0)<0;1,0> "           \
  "DAV(0,0)<1;1,0>\n"                                                          \
  "mad (M1_NM,32) PRUB(0,0)<1> TTUB(0,0)<1;1,0> IM(0,0)<0;1,0> "               \
  "IM(0,1)<0;1,0>\n"                                                           \
  "mad.sat (M1_NM,32) TTB(1,0)<1> (-)A1(1,0)<1;1,0> CA(0,0)<0;1,0> "           \
  "DAV(0,0)<1;1,0>\n"                                                          \
  "mad (M1_NM,32) PRUB(1,0)<1> TTUB(1,0)<1;1,0> IM(0,0)<0;1,0> "               \
  "IM(0,1)<0;1,0>\n"                                                           \
  "mad.sat (M1_NM,32) TTB(2,0)<1> (-)A1(2,0)<1;1,0> CA(0,0)<0;1,0> "           \
  "DAV(0,0)<1;1,0>\n"                                                          \
  "mad (M1_NM,32) PRUB(2,0)<1> TTUB(2,0)<1;1,0> IM(0,0)<0;1,0> "               \
  "IM(0,1)<0;1,0>\n"                                                           \
  "mad.sat (M1_NM,32) TTB(3,0)<1> (-)A1(3,0)<1;1,0> CA(0,0)<0;1,0> "           \
  "DAV(0,0)<1;1,0>\n"                                                          \
  "mad (M1_NM,32) PRUB(3,0)<1> TTUB(3,0)<1;1,0> IM(0,0)<0;1,0> "               \
  "IM(0,1)<0;1,0>\n"                                                           \
  "dnscl.bftoe2m1.mode1.rne (M1,16) C0B.0 PRDB0.0 PRDB1.0 %%null.0\n"          \
  "dnscl.bftoe2m1.mode3.rne (M1,16) C1B.0 PRDB2.0 PRDB3.0 %%null.0\n"          \
  "or (M1_NM,16) CC(1,0)<1> C0B(0,0)<1;1,0> C1B(0,0)<1;1,0>\n"                 \
  "mov (M1_NM,32) OW0(0,0)<2> CCW(0,0)<1;1,0>\n"                               \
  "mov (M1_NM,32) OW0(0,1)<2> CCW(1,0)<1;1,0>\n"                               \
  "mad.sat (M1_NM,32) TT(0,0)<1> (-)A2(0,0)<1;1,0> CA(0,0)<0;1,0> "            \
  "DAV(0,0)<1;1,0>\n"                                                          \
  "mad (M1_NM,32) PRU(0,0)<1> TTU(0,0)<1;1,0> IM(0,0)<0;1,0> "                 \
  "IM(0,1)<0;1,0>\n"                                                           \
  "mad.sat (M1_NM,32) TT(1,0)<1> (-)A2(1,0)<1;1,0> CA(0,0)<0;1,0> "            \
  "DAV(0,0)<1;1,0>\n"                                                          \
  "mad (M1_NM,32) PRU(1,0)<1> TTU(1,0)<1;1,0> IM(0,0)<0;1,0> "                 \
  "IM(0,1)<0;1,0>\n"                                                           \
  "mad.sat (M1_NM,32) TT(2,0)<1> (-)A2(2,0)<1;1,0> CA(0,0)<0;1,0> "            \
  "DAV(0,0)<1;1,0>\n"                                                          \
  "mad (M1_NM,32) PRU(2,0)<1> TTU(2,0)<1;1,0> IM(0,0)<0;1,0> "                 \
  "IM(0,1)<0;1,0>\n"                                                           \
  "mad.sat (M1_NM,32) TT(3,0)<1> (-)A2(3,0)<1;1,0> CA(0,0)<0;1,0> "            \
  "DAV(0,0)<1;1,0>\n"                                                          \
  "mad (M1_NM,32) PRU(3,0)<1> TTU(3,0)<1;1,0> IM(0,0)<0;1,0> "                 \
  "IM(0,1)<0;1,0>\n"                                                           \
  "dnscl.bftoe2m1.mode1.rne (M1,16) C0.0 PRD0.0 PRD1.0 %%null.0\n"             \
  "dnscl.bftoe2m1.mode3.rne (M1,16) C1.0 PRD2.0 PRD3.0 %%null.0\n"             \
  "or (M1_NM,16) CCB(0,0)<1> C0(0,0)<1;1,0> C1(0,0)<1;1,0>\n"                  \
  "mad.sat (M1_NM,32) TTB(0,0)<1> (-)A3(0,0)<1;1,0> CA(0,0)<0;1,0> "           \
  "DAV(0,0)<1;1,0>\n"                                                          \
  "mad (M1_NM,32) PRUB(0,0)<1> TTUB(0,0)<1;1,0> IM(0,0)<0;1,0> "               \
  "IM(0,1)<0;1,0>\n"                                                           \
  "mad.sat (M1_NM,32) TTB(1,0)<1> (-)A3(1,0)<1;1,0> CA(0,0)<0;1,0> "           \
  "DAV(0,0)<1;1,0>\n"                                                          \
  "mad (M1_NM,32) PRUB(1,0)<1> TTUB(1,0)<1;1,0> IM(0,0)<0;1,0> "               \
  "IM(0,1)<0;1,0>\n"                                                           \
  "mad.sat (M1_NM,32) TTB(2,0)<1> (-)A3(2,0)<1;1,0> CA(0,0)<0;1,0> "           \
  "DAV(0,0)<1;1,0>\n"                                                          \
  "mad (M1_NM,32) PRUB(2,0)<1> TTUB(2,0)<1;1,0> IM(0,0)<0;1,0> "               \
  "IM(0,1)<0;1,0>\n"                                                           \
  "mad.sat (M1_NM,32) TTB(3,0)<1> (-)A3(3,0)<1;1,0> CA(0,0)<0;1,0> "           \
  "DAV(0,0)<1;1,0>\n"                                                          \
  "mad (M1_NM,32) PRUB(3,0)<1> TTUB(3,0)<1;1,0> IM(0,0)<0;1,0> "               \
  "IM(0,1)<0;1,0>\n"                                                           \
  "dnscl.bftoe2m1.mode1.rne (M1,16) C0B.0 PRDB0.0 PRDB1.0 %%null.0\n"          \
  "dnscl.bftoe2m1.mode3.rne (M1,16) C1B.0 PRDB2.0 PRDB3.0 %%null.0\n"          \
  "or (M1_NM,16) CCB(1,0)<1> C0B(0,0)<1;1,0> C1B(0,0)<1;1,0>\n"                \
  "mov (M1_NM,32) OW1(0,0)<2> CCWB(0,0)<1;1,0>\n"                              \
  "mov (M1_NM,32) OW1(0,1)<2> CCWB(1,0)<1;1,0>\n"                              \
  "mad.sat (M1_NM,32) TT(0,0)<1> (-)A4(0,0)<1;1,0> CA(0,0)<0;1,0> "            \
  "DAV(0,0)<1;1,0>\n"                                                          \
  "mad (M1_NM,32) PRU(0,0)<1> TTU(0,0)<1;1,0> IM(0,0)<0;1,0> "                 \
  "IM(0,1)<0;1,0>\n"                                                           \
  "mad.sat (M1_NM,32) TT(1,0)<1> (-)A4(1,0)<1;1,0> CA(0,0)<0;1,0> "            \
  "DAV(0,0)<1;1,0>\n"                                                          \
  "mad (M1_NM,32) PRU(1,0)<1> TTU(1,0)<1;1,0> IM(0,0)<0;1,0> "                 \
  "IM(0,1)<0;1,0>\n"                                                           \
  "mad.sat (M1_NM,32) TT(2,0)<1> (-)A4(2,0)<1;1,0> CA(0,0)<0;1,0> "            \
  "DAV(0,0)<1;1,0>\n"                                                          \
  "mad (M1_NM,32) PRU(2,0)<1> TTU(2,0)<1;1,0> IM(0,0)<0;1,0> "                 \
  "IM(0,1)<0;1,0>\n"                                                           \
  "mad.sat (M1_NM,32) TT(3,0)<1> (-)A4(3,0)<1;1,0> CA(0,0)<0;1,0> "            \
  "DAV(0,0)<1;1,0>\n"                                                          \
  "mad (M1_NM,32) PRU(3,0)<1> TTU(3,0)<1;1,0> IM(0,0)<0;1,0> "                 \
  "IM(0,1)<0;1,0>\n"                                                           \
  "dnscl.bftoe2m1.mode1.rne (M1,16) C0.0 PRD0.0 PRD1.0 %%null.0\n"             \
  "dnscl.bftoe2m1.mode3.rne (M1,16) C1.0 PRD2.0 PRD3.0 %%null.0\n"             \
  "or (M1_NM,16) CC(0,0)<1> C0(0,0)<1;1,0> C1(0,0)<1;1,0>\n"                   \
  "mad.sat (M1_NM,32) TTB(0,0)<1> (-)A5(0,0)<1;1,0> CA(0,0)<0;1,0> "           \
  "DAV(0,0)<1;1,0>\n"                                                          \
  "mad (M1_NM,32) PRUB(0,0)<1> TTUB(0,0)<1;1,0> IM(0,0)<0;1,0> "               \
  "IM(0,1)<0;1,0>\n"                                                           \
  "mad.sat (M1_NM,32) TTB(1,0)<1> (-)A5(1,0)<1;1,0> CA(0,0)<0;1,0> "           \
  "DAV(0,0)<1;1,0>\n"                                                          \
  "mad (M1_NM,32) PRUB(1,0)<1> TTUB(1,0)<1;1,0> IM(0,0)<0;1,0> "               \
  "IM(0,1)<0;1,0>\n"                                                           \
  "mad.sat (M1_NM,32) TTB(2,0)<1> (-)A5(2,0)<1;1,0> CA(0,0)<0;1,0> "           \
  "DAV(0,0)<1;1,0>\n"                                                          \
  "mad (M1_NM,32) PRUB(2,0)<1> TTUB(2,0)<1;1,0> IM(0,0)<0;1,0> "               \
  "IM(0,1)<0;1,0>\n"                                                           \
  "mad.sat (M1_NM,32) TTB(3,0)<1> (-)A5(3,0)<1;1,0> CA(0,0)<0;1,0> "           \
  "DAV(0,0)<1;1,0>\n"                                                          \
  "mad (M1_NM,32) PRUB(3,0)<1> TTUB(3,0)<1;1,0> IM(0,0)<0;1,0> "               \
  "IM(0,1)<0;1,0>\n"                                                           \
  "dnscl.bftoe2m1.mode1.rne (M1,16) C0B.0 PRDB0.0 PRDB1.0 %%null.0\n"          \
  "dnscl.bftoe2m1.mode3.rne (M1,16) C1B.0 PRDB2.0 PRDB3.0 %%null.0\n"          \
  "or (M1_NM,16) CC(1,0)<1> C0B(0,0)<1;1,0> C1B(0,0)<1;1,0>\n"                 \
  "mov (M1_NM,32) OW2(0,0)<2> CCW(0,0)<1;1,0>\n"                               \
  "mov (M1_NM,32) OW2(0,1)<2> CCW(1,0)<1;1,0>\n"                               \
  "mad.sat (M1_NM,32) TT(0,0)<1> (-)A6(0,0)<1;1,0> CA(0,0)<0;1,0> "            \
  "DAV(0,0)<1;1,0>\n"                                                          \
  "mad (M1_NM,32) PRU(0,0)<1> TTU(0,0)<1;1,0> IM(0,0)<0;1,0> "                 \
  "IM(0,1)<0;1,0>\n"                                                           \
  "mad.sat (M1_NM,32) TT(1,0)<1> (-)A6(1,0)<1;1,0> CA(0,0)<0;1,0> "            \
  "DAV(0,0)<1;1,0>\n"                                                          \
  "mad (M1_NM,32) PRU(1,0)<1> TTU(1,0)<1;1,0> IM(0,0)<0;1,0> "                 \
  "IM(0,1)<0;1,0>\n"                                                           \
  "mad.sat (M1_NM,32) TT(2,0)<1> (-)A6(2,0)<1;1,0> CA(0,0)<0;1,0> "            \
  "DAV(0,0)<1;1,0>\n"                                                          \
  "mad (M1_NM,32) PRU(2,0)<1> TTU(2,0)<1;1,0> IM(0,0)<0;1,0> "                 \
  "IM(0,1)<0;1,0>\n"                                                           \
  "mad.sat (M1_NM,32) TT(3,0)<1> (-)A6(3,0)<1;1,0> CA(0,0)<0;1,0> "            \
  "DAV(0,0)<1;1,0>\n"                                                          \
  "mad (M1_NM,32) PRU(3,0)<1> TTU(3,0)<1;1,0> IM(0,0)<0;1,0> "                 \
  "IM(0,1)<0;1,0>\n"                                                           \
  "dnscl.bftoe2m1.mode1.rne (M1,16) C0.0 PRD0.0 PRD1.0 %%null.0\n"             \
  "dnscl.bftoe2m1.mode3.rne (M1,16) C1.0 PRD2.0 PRD3.0 %%null.0\n"             \
  "or (M1_NM,16) CCB(0,0)<1> C0(0,0)<1;1,0> C1(0,0)<1;1,0>\n"                  \
  "mad.sat (M1_NM,32) TTB(0,0)<1> (-)A7(0,0)<1;1,0> CA(0,0)<0;1,0> "           \
  "DAV(0,0)<1;1,0>\n"                                                          \
  "mad (M1_NM,32) PRUB(0,0)<1> TTUB(0,0)<1;1,0> IM(0,0)<0;1,0> "               \
  "IM(0,1)<0;1,0>\n"                                                           \
  "mad.sat (M1_NM,32) TTB(1,0)<1> (-)A7(1,0)<1;1,0> CA(0,0)<0;1,0> "           \
  "DAV(0,0)<1;1,0>\n"                                                          \
  "mad (M1_NM,32) PRUB(1,0)<1> TTUB(1,0)<1;1,0> IM(0,0)<0;1,0> "               \
  "IM(0,1)<0;1,0>\n"                                                           \
  "mad.sat (M1_NM,32) TTB(2,0)<1> (-)A7(2,0)<1;1,0> CA(0,0)<0;1,0> "           \
  "DAV(0,0)<1;1,0>\n"                                                          \
  "mad (M1_NM,32) PRUB(2,0)<1> TTUB(2,0)<1;1,0> IM(0,0)<0;1,0> "               \
  "IM(0,1)<0;1,0>\n"                                                           \
  "mad.sat (M1_NM,32) TTB(3,0)<1> (-)A7(3,0)<1;1,0> CA(0,0)<0;1,0> "           \
  "DAV(0,0)<1;1,0>\n"                                                          \
  "mad (M1_NM,32) PRUB(3,0)<1> TTUB(3,0)<1;1,0> IM(0,0)<0;1,0> "               \
  "IM(0,1)<0;1,0>\n"                                                           \
  "dnscl.bftoe2m1.mode1.rne (M1,16) C0B.0 PRDB0.0 PRDB1.0 %%null.0\n"          \
  "dnscl.bftoe2m1.mode3.rne (M1,16) C1B.0 PRDB2.0 PRDB3.0 %%null.0\n"          \
  "or (M1_NM,16) CCB(1,0)<1> C0B(0,0)<1;1,0> C1B(0,0)<1;1,0>\n"                \
  "mov (M1_NM,32) OW3(0,0)<2> CCWB(0,0)<1;1,0>\n"                              \
  "mov (M1_NM,32) OW3(0,1)<2> CCWB(1,0)<1;1,0>\n"                              \
  "}\n"
  if constexpr (UniformCA)
    asm volatile(TQK_EXP_PACK_C_ASM
                 : "=rw"(pt)
                 : "rw"(S[0]), "rw"(S[2]), "rw"(S[4]), "rw"(S[6]), "rw"(S[1]),
                   "rw"(S[3]), "rw"(S[5]), "rw"(S[7]), "rw"(da_c),
                   "rw.u"(ca_bf), "P"(0x10000 - W), "P"(fold_cw(W)));
  else
    asm volatile(TQK_EXP_PACK_C_ASM
                 : "=rw"(pt)
                 : "rw"(S[0]), "rw"(S[2]), "rw"(S[4]), "rw"(S[6]), "rw"(S[1]),
                   "rw"(S[3]), "rw"(S[5]), "rw"(S[7]), "rw"(da_c), "rw"(ca_bf),
                   "P"(0x10000 - W), "P"(fold_cw(W)));
#undef TQK_EXP_PACK_C_ASM
#endif
}

// exp_pack_c on window scores u = da - CA s straight from the QK accumulator
// of the folded loop (lane = row; u in [0.5, 1) for every key the E2M1 P can
// represent, window width W log2 units): P bits = cr - W bits(u), with the
// per-row addend cr given as its GRF image (32 words: cr of lanes 0-15, twice,
// from fold_rowstats) taking the place of the mad.sat. Keys below the window
// (u >= 1) keep decreasing P until the subtraction wraps (fold_wrap_guard).
template <int W = 16>
CUTE_DEVICE void exp_pack_u(BF16ScoreAtoms const &S, cute::intel::uint const &cr,
                            U32x8 &pt) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile(
      "{\n"
      ".decl OW0 v_type=G type=UW num_elts=64 alias=<%0,0>\n"
      ".decl OW1 v_type=G type=UW num_elts=64 alias=<%0,128>\n"
      ".decl OW2 v_type=G type=UW num_elts=64 alias=<%0,256>\n"
      ".decl OW3 v_type=G type=UW num_elts=64 alias=<%0,384>\n"
      ".decl A0U v_type=G type=UW num_elts=128 alias=<%1,0>\n"
      ".decl A1U v_type=G type=UW num_elts=128 alias=<%2,0>\n"
      ".decl A2U v_type=G type=UW num_elts=128 alias=<%3,0>\n"
      ".decl A3U v_type=G type=UW num_elts=128 alias=<%4,0>\n"
      ".decl A4U v_type=G type=UW num_elts=128 alias=<%5,0>\n"
      ".decl A5U v_type=G type=UW num_elts=128 alias=<%6,0>\n"
      ".decl A6U v_type=G type=UW num_elts=128 alias=<%7,0>\n"
      ".decl A7U v_type=G type=UW num_elts=128 alias=<%8,0>\n"
      ".decl CR v_type=G type=UW num_elts=32 alias=<%9,0>\n"
      ".decl IM v_type=G type=UW num_elts=2\n"
      ".decl PRU v_type=G type=UW num_elts=128\n"
      ".decl PRD0 v_type=G type=UD num_elts=16 alias=<PRU,0>\n"
      ".decl PRD1 v_type=G type=UD num_elts=16 alias=<PRU,64>\n"
      ".decl PRD2 v_type=G type=UD num_elts=16 alias=<PRU,128>\n"
      ".decl PRD3 v_type=G type=UD num_elts=16 alias=<PRU,192>\n"
      ".decl C0 v_type=G type=UD num_elts=16 align=wordx32\n"
      ".decl C1 v_type=G type=UD num_elts=16 align=wordx32\n"
      ".decl CC v_type=G type=UD num_elts=32\n"
      ".decl CCW v_type=G type=UW num_elts=64 alias=<CC,0>\n"
      ".decl PRUB v_type=G type=UW num_elts=128\n"
      ".decl PRDB0 v_type=G type=UD num_elts=16 alias=<PRUB,0>\n"
      ".decl PRDB1 v_type=G type=UD num_elts=16 alias=<PRUB,64>\n"
      ".decl PRDB2 v_type=G type=UD num_elts=16 alias=<PRUB,128>\n"
      ".decl PRDB3 v_type=G type=UD num_elts=16 alias=<PRUB,192>\n"
      ".decl C0B v_type=G type=UD num_elts=16 align=wordx32\n"
      ".decl C1B v_type=G type=UD num_elts=16 align=wordx32\n"
      ".decl CCB v_type=G type=UD num_elts=32\n"
      ".decl CCWB v_type=G type=UW num_elts=64 alias=<CCB,0>\n"
      "mov (M1_NM,1) IM(0,0)<1> %10:uw\n"
      "mad (M1_NM,32) PRU(0,0)<1> IM(0,0)<0;1,0> A0U(0,0)<1;1,0> CR(0,0)<1;1,0>\n"
      "mad (M1_NM,32) PRU(1,0)<1> IM(0,0)<0;1,0> A0U(1,0)<1;1,0> CR(0,0)<1;1,0>\n"
      "mad (M1_NM,32) PRU(2,0)<1> IM(0,0)<0;1,0> A0U(2,0)<1;1,0> CR(0,0)<1;1,0>\n"
      "mad (M1_NM,32) PRU(3,0)<1> IM(0,0)<0;1,0> A0U(3,0)<1;1,0> CR(0,0)<1;1,0>\n"
      "dnscl.bftoe2m1.mode1.rne (M1,16) C0.0 PRD0.0 PRD1.0 %%null.0\n"
      "dnscl.bftoe2m1.mode3.rne (M1,16) C1.0 PRD2.0 PRD3.0 %%null.0\n"
      "or (M1_NM,16) CC(0,0)<1> C0(0,0)<1;1,0> C1(0,0)<1;1,0>\n"
      "mad (M1_NM,32) PRUB(0,0)<1> IM(0,0)<0;1,0> A1U(0,0)<1;1,0> CR(0,0)<1;1,0>\n"
      "mad (M1_NM,32) PRUB(1,0)<1> IM(0,0)<0;1,0> A1U(1,0)<1;1,0> CR(0,0)<1;1,0>\n"
      "mad (M1_NM,32) PRUB(2,0)<1> IM(0,0)<0;1,0> A1U(2,0)<1;1,0> CR(0,0)<1;1,0>\n"
      "mad (M1_NM,32) PRUB(3,0)<1> IM(0,0)<0;1,0> A1U(3,0)<1;1,0> CR(0,0)<1;1,0>\n"
      "dnscl.bftoe2m1.mode1.rne (M1,16) C0B.0 PRDB0.0 PRDB1.0 %%null.0\n"
      "dnscl.bftoe2m1.mode3.rne (M1,16) C1B.0 PRDB2.0 PRDB3.0 %%null.0\n"
      "or (M1_NM,16) CC(1,0)<1> C0B(0,0)<1;1,0> C1B(0,0)<1;1,0>\n"
      "mov (M1_NM,32) OW0(0,0)<2> CCW(0,0)<1;1,0>\n"
      "mov (M1_NM,32) OW0(0,1)<2> CCW(1,0)<1;1,0>\n"
      "mad (M1_NM,32) PRU(0,0)<1> IM(0,0)<0;1,0> A2U(0,0)<1;1,0> CR(0,0)<1;1,0>\n"
      "mad (M1_NM,32) PRU(1,0)<1> IM(0,0)<0;1,0> A2U(1,0)<1;1,0> CR(0,0)<1;1,0>\n"
      "mad (M1_NM,32) PRU(2,0)<1> IM(0,0)<0;1,0> A2U(2,0)<1;1,0> CR(0,0)<1;1,0>\n"
      "mad (M1_NM,32) PRU(3,0)<1> IM(0,0)<0;1,0> A2U(3,0)<1;1,0> CR(0,0)<1;1,0>\n"
      "dnscl.bftoe2m1.mode1.rne (M1,16) C0.0 PRD0.0 PRD1.0 %%null.0\n"
      "dnscl.bftoe2m1.mode3.rne (M1,16) C1.0 PRD2.0 PRD3.0 %%null.0\n"
      "or (M1_NM,16) CCB(0,0)<1> C0(0,0)<1;1,0> C1(0,0)<1;1,0>\n"
      "mad (M1_NM,32) PRUB(0,0)<1> IM(0,0)<0;1,0> A3U(0,0)<1;1,0> CR(0,0)<1;1,0>\n"
      "mad (M1_NM,32) PRUB(1,0)<1> IM(0,0)<0;1,0> A3U(1,0)<1;1,0> CR(0,0)<1;1,0>\n"
      "mad (M1_NM,32) PRUB(2,0)<1> IM(0,0)<0;1,0> A3U(2,0)<1;1,0> CR(0,0)<1;1,0>\n"
      "mad (M1_NM,32) PRUB(3,0)<1> IM(0,0)<0;1,0> A3U(3,0)<1;1,0> CR(0,0)<1;1,0>\n"
      "dnscl.bftoe2m1.mode1.rne (M1,16) C0B.0 PRDB0.0 PRDB1.0 %%null.0\n"
      "dnscl.bftoe2m1.mode3.rne (M1,16) C1B.0 PRDB2.0 PRDB3.0 %%null.0\n"
      "or (M1_NM,16) CCB(1,0)<1> C0B(0,0)<1;1,0> C1B(0,0)<1;1,0>\n"
      "mov (M1_NM,32) OW1(0,0)<2> CCWB(0,0)<1;1,0>\n"
      "mov (M1_NM,32) OW1(0,1)<2> CCWB(1,0)<1;1,0>\n"
      "mad (M1_NM,32) PRU(0,0)<1> IM(0,0)<0;1,0> A4U(0,0)<1;1,0> CR(0,0)<1;1,0>\n"
      "mad (M1_NM,32) PRU(1,0)<1> IM(0,0)<0;1,0> A4U(1,0)<1;1,0> CR(0,0)<1;1,0>\n"
      "mad (M1_NM,32) PRU(2,0)<1> IM(0,0)<0;1,0> A4U(2,0)<1;1,0> CR(0,0)<1;1,0>\n"
      "mad (M1_NM,32) PRU(3,0)<1> IM(0,0)<0;1,0> A4U(3,0)<1;1,0> CR(0,0)<1;1,0>\n"
      "dnscl.bftoe2m1.mode1.rne (M1,16) C0.0 PRD0.0 PRD1.0 %%null.0\n"
      "dnscl.bftoe2m1.mode3.rne (M1,16) C1.0 PRD2.0 PRD3.0 %%null.0\n"
      "or (M1_NM,16) CC(0,0)<1> C0(0,0)<1;1,0> C1(0,0)<1;1,0>\n"
      "mad (M1_NM,32) PRUB(0,0)<1> IM(0,0)<0;1,0> A5U(0,0)<1;1,0> CR(0,0)<1;1,0>\n"
      "mad (M1_NM,32) PRUB(1,0)<1> IM(0,0)<0;1,0> A5U(1,0)<1;1,0> CR(0,0)<1;1,0>\n"
      "mad (M1_NM,32) PRUB(2,0)<1> IM(0,0)<0;1,0> A5U(2,0)<1;1,0> CR(0,0)<1;1,0>\n"
      "mad (M1_NM,32) PRUB(3,0)<1> IM(0,0)<0;1,0> A5U(3,0)<1;1,0> CR(0,0)<1;1,0>\n"
      "dnscl.bftoe2m1.mode1.rne (M1,16) C0B.0 PRDB0.0 PRDB1.0 %%null.0\n"
      "dnscl.bftoe2m1.mode3.rne (M1,16) C1B.0 PRDB2.0 PRDB3.0 %%null.0\n"
      "or (M1_NM,16) CC(1,0)<1> C0B(0,0)<1;1,0> C1B(0,0)<1;1,0>\n"
      "mov (M1_NM,32) OW2(0,0)<2> CCW(0,0)<1;1,0>\n"
      "mov (M1_NM,32) OW2(0,1)<2> CCW(1,0)<1;1,0>\n"
      "mad (M1_NM,32) PRU(0,0)<1> IM(0,0)<0;1,0> A6U(0,0)<1;1,0> CR(0,0)<1;1,0>\n"
      "mad (M1_NM,32) PRU(1,0)<1> IM(0,0)<0;1,0> A6U(1,0)<1;1,0> CR(0,0)<1;1,0>\n"
      "mad (M1_NM,32) PRU(2,0)<1> IM(0,0)<0;1,0> A6U(2,0)<1;1,0> CR(0,0)<1;1,0>\n"
      "mad (M1_NM,32) PRU(3,0)<1> IM(0,0)<0;1,0> A6U(3,0)<1;1,0> CR(0,0)<1;1,0>\n"
      "dnscl.bftoe2m1.mode1.rne (M1,16) C0.0 PRD0.0 PRD1.0 %%null.0\n"
      "dnscl.bftoe2m1.mode3.rne (M1,16) C1.0 PRD2.0 PRD3.0 %%null.0\n"
      "or (M1_NM,16) CCB(0,0)<1> C0(0,0)<1;1,0> C1(0,0)<1;1,0>\n"
      "mad (M1_NM,32) PRUB(0,0)<1> IM(0,0)<0;1,0> A7U(0,0)<1;1,0> CR(0,0)<1;1,0>\n"
      "mad (M1_NM,32) PRUB(1,0)<1> IM(0,0)<0;1,0> A7U(1,0)<1;1,0> CR(0,0)<1;1,0>\n"
      "mad (M1_NM,32) PRUB(2,0)<1> IM(0,0)<0;1,0> A7U(2,0)<1;1,0> CR(0,0)<1;1,0>\n"
      "mad (M1_NM,32) PRUB(3,0)<1> IM(0,0)<0;1,0> A7U(3,0)<1;1,0> CR(0,0)<1;1,0>\n"
      "dnscl.bftoe2m1.mode1.rne (M1,16) C0B.0 PRDB0.0 PRDB1.0 %%null.0\n"
      "dnscl.bftoe2m1.mode3.rne (M1,16) C1B.0 PRDB2.0 PRDB3.0 %%null.0\n"
      "or (M1_NM,16) CCB(1,0)<1> C0B(0,0)<1;1,0> C1B(0,0)<1;1,0>\n"
      "mov (M1_NM,32) OW3(0,0)<2> CCWB(0,0)<1;1,0>\n"
      "mov (M1_NM,32) OW3(0,1)<2> CCWB(1,0)<1;1,0>\n"
      "}\n"
      : "=rw"(pt)
      : "rw"(S[0]), "rw"(S[2]), "rw"(S[4]), "rw"(S[6]), "rw"(S[1]), "rw"(S[3]),
        "rw"(S[5]), "rw"(S[7]), "rw"(cr), "P"(0x10000 - W));
#endif
}

// Fold pass 1 row statistics of S^T (window scores u, BF16, lane = row): the
// row min D of the panel (BF16 bits, words 0-15 and 16-31), umn / umx updated
// with it, and with A = (H - D) >> 3 (= 127 + et for D in the window [0.5, 1)):
// P scale ps = A, producer addend cr = C - 128 A. hc: 32 H, c: C, as GRF images
// (set_dup_uw). Exact for D in [0x3F00, 0x3F7F] and 0 <= H - D < 2048; other
// rows leave the window (the sub-group is recomputed).
template <int W = 16>
CUTE_DEVICE void fold_rowstats(BF16ScoreAtoms const &S,
                               cute::intel::uint const &hc,
                               cute::intel::uint const &c,
                               cute::intel::uint &cr, ScaleB &ps,
                               int16_t &d) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile(
      "{\n"
      ".decl A0 v_type=G type=BF num_elts=128 alias=<%3,0>\n"
      ".decl A1 v_type=G type=BF num_elts=128 alias=<%4,0>\n"
      ".decl A2 v_type=G type=BF num_elts=128 alias=<%5,0>\n"
      ".decl A3 v_type=G type=BF num_elts=128 alias=<%6,0>\n"
      ".decl A4 v_type=G type=BF num_elts=128 alias=<%7,0>\n"
      ".decl A5 v_type=G type=BF num_elts=128 alias=<%8,0>\n"
      ".decl A6 v_type=G type=BF num_elts=128 alias=<%9,0>\n"
      ".decl A7 v_type=G type=BF num_elts=128 alias=<%10,0>\n"
      ".decl HC v_type=G type=UW num_elts=32 alias=<%11,0>\n"
      ".decl CC v_type=G type=UW num_elts=32 alias=<%12,0>\n"
      ".decl CRO v_type=G type=UW num_elts=32 alias=<%0,0>\n"
      ".decl PS v_type=G type=UB num_elts=64 alias=<%1,0>\n"
      ".decl D v_type=G type=W num_elts=16 alias=<%2,0>\n"
      ".decl M1 v_type=G type=BF num_elts=512\n"
      ".decl M2 v_type=G type=BF num_elts=256\n"
      ".decl M3 v_type=G type=BF num_elts=128\n"
      ".decl M4 v_type=G type=BF num_elts=64\n"
      ".decl M5 v_type=G type=BF num_elts=32\n"
      ".decl M5W v_type=G type=W num_elts=32 alias=<M5,0>\n"
      ".decl DU v_type=G type=UW num_elts=16 alias=<D,0>\n"
      ".decl Y v_type=G type=UW num_elts=16\n"
      ".decl YB v_type=G type=UB num_elts=32 alias=<Y,0>\n"
      ".decl T v_type=G type=UW num_elts=32\n"
      ".decl IM v_type=G type=UW num_elts=2\n"
      "mov (M1_NM,1) IM(0,0)<1> %13:uw\n"
      "mov (M1_NM,1) IM(0,1)<1> 0xFF80:uw\n"
      "min (M1_NM,32) M1(0,0)<1> A0(0,0)<1;1,0> A0(1,0)<1;1,0>\n"
      "min (M1_NM,32) M1(1,0)<1> A0(2,0)<1;1,0> A0(3,0)<1;1,0>\n"
      "min (M1_NM,32) M1(2,0)<1> A1(0,0)<1;1,0> A1(1,0)<1;1,0>\n"
      "min (M1_NM,32) M1(3,0)<1> A1(2,0)<1;1,0> A1(3,0)<1;1,0>\n"
      "min (M1_NM,32) M1(4,0)<1> A2(0,0)<1;1,0> A2(1,0)<1;1,0>\n"
      "min (M1_NM,32) M1(5,0)<1> A2(2,0)<1;1,0> A2(3,0)<1;1,0>\n"
      "min (M1_NM,32) M1(6,0)<1> A3(0,0)<1;1,0> A3(1,0)<1;1,0>\n"
      "min (M1_NM,32) M1(7,0)<1> A3(2,0)<1;1,0> A3(3,0)<1;1,0>\n"
      "min (M1_NM,32) M1(8,0)<1> A4(0,0)<1;1,0> A4(1,0)<1;1,0>\n"
      "min (M1_NM,32) M1(9,0)<1> A4(2,0)<1;1,0> A4(3,0)<1;1,0>\n"
      "min (M1_NM,32) M1(10,0)<1> A5(0,0)<1;1,0> A5(1,0)<1;1,0>\n"
      "min (M1_NM,32) M1(11,0)<1> A5(2,0)<1;1,0> A5(3,0)<1;1,0>\n"
      "min (M1_NM,32) M1(12,0)<1> A6(0,0)<1;1,0> A6(1,0)<1;1,0>\n"
      "min (M1_NM,32) M1(13,0)<1> A6(2,0)<1;1,0> A6(3,0)<1;1,0>\n"
      "min (M1_NM,32) M1(14,0)<1> A7(0,0)<1;1,0> A7(1,0)<1;1,0>\n"
      "min (M1_NM,32) M1(15,0)<1> A7(2,0)<1;1,0> A7(3,0)<1;1,0>\n"
      "min (M1_NM,32) M2(0,0)<1> M1(0,0)<1;1,0> M1(8,0)<1;1,0>\n"
      "min (M1_NM,32) M2(1,0)<1> M1(1,0)<1;1,0> M1(9,0)<1;1,0>\n"
      "min (M1_NM,32) M2(2,0)<1> M1(2,0)<1;1,0> M1(10,0)<1;1,0>\n"
      "min (M1_NM,32) M2(3,0)<1> M1(3,0)<1;1,0> M1(11,0)<1;1,0>\n"
      "min (M1_NM,32) M2(4,0)<1> M1(4,0)<1;1,0> M1(12,0)<1;1,0>\n"
      "min (M1_NM,32) M2(5,0)<1> M1(5,0)<1;1,0> M1(13,0)<1;1,0>\n"
      "min (M1_NM,32) M2(6,0)<1> M1(6,0)<1;1,0> M1(14,0)<1;1,0>\n"
      "min (M1_NM,32) M2(7,0)<1> M1(7,0)<1;1,0> M1(15,0)<1;1,0>\n"
      "min (M1_NM,32) M3(0,0)<1> M2(0,0)<1;1,0> M2(4,0)<1;1,0>\n"
      "min (M1_NM,32) M3(1,0)<1> M2(1,0)<1;1,0> M2(5,0)<1;1,0>\n"
      "min (M1_NM,32) M3(2,0)<1> M2(2,0)<1;1,0> M2(6,0)<1;1,0>\n"
      "min (M1_NM,32) M3(3,0)<1> M2(3,0)<1;1,0> M2(7,0)<1;1,0>\n"
      "min (M1_NM,32) M4(0,0)<1> M3(0,0)<1;1,0> M3(2,0)<1;1,0>\n"
      "min (M1_NM,32) M4(1,0)<1> M3(1,0)<1;1,0> M3(3,0)<1;1,0>\n"
      "min (M1_NM,32) M5(0,0)<1> M4(0,0)<1;1,0> M4(1,0)<1;1,0>\n"
      "min (M1_NM,16) D(0,0)<1> M5W(0,0)<1;1,0> M5W(0,16)<1;1,0>\n"
      "mad (M1_NM,16) Y(0,0)<1> IM(0,0)<0;1,0> DU(0,0)<1;1,0> HC(0,0)<1;1,0>\n"
      "mov (M1_NM,16) PS(0,0)<1> YB(0,1)<2;1,0>\n"
      "mov (M1_NM,16) PS(0,32)<1> YB(0,1)<2;1,0>\n"
      "mov (M1_NM,32) T(0,0)<1> YB(0,1)<0;16,2>\n"
      "mad (M1_NM,32) CRO(0,0)<1> IM(0,1)<0;1,0> T(0,0)<1;1,0> CC(0,0)<1;1,0>\n"
      "}\n"
      : "=rw"(cr), "=rw"(ps), "=rw"(d)
      : "rw"(S[0]), "rw"(S[1]), "rw"(S[2]), "rw"(S[3]), "rw"(S[4]), "rw"(S[5]),
        "rw"(S[6]), "rw"(S[7]), "rw"(hc), "rw"(c), "P"(0x10000 - 2 * W));
#endif
}

// GRF image of a per-lane 16-bit value: words 0-15 and 16-31 = v of lanes
// 0-15.
CUTE_DEVICE void set_dup_uw(cute::intel::uint &dst, int v) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm("{\n"
      ".decl DW v_type=G type=UW num_elts=32 alias=<%0,0>\n"
      ".decl V v_type=G type=D num_elts=16 alias=<%1,0>\n"
      "mov (M1_NM,16) DW(0,0)<1> V(0,0)<1;1,0>\n"
      "mov (M1_NM,16) DW(0,16)<1> V(0,0)<1;1,0>\n"
      "}\n"
      : "=rw"(dst)
      : "rw"(v));
#endif
}

// Lazy running-max test (lane = row): tc = t > thr ? moved : t; returns
// non-zero (nz, any non-zero register) when any lane exceeds thr.
CUTE_DEVICE uint32_t lazy_test(float &tc, float const &t, float thr,
                               float moved, cute::intel::uint const &nz) {
  uint32_t any = 0;
#if defined(__SYCL_DEVICE_ONLY__)
  asm("{\n"
      ".decl TC v_type=G type=F num_elts=16 alias=<%0,0>\n"
      ".decl ANY v_type=G type=UD num_elts=16 alias=<%1,0>\n"
      ".decl T v_type=G type=F num_elts=16 alias=<%2,0>\n"
      ".decl THR v_type=G type=F num_elts=1 alias=<%3,0>\n"
      ".decl MVC v_type=G type=F num_elts=1 alias=<%4,0>\n"
      ".decl NZ v_type=G type=UD num_elts=16 alias=<%5,0>\n"
      ".decl MV v_type=P num_elts=16\n"
      "cmp.gt (M1_NM,16) MV T(0,0)<1;1,0> THR(0,0)<0;1,0>\n"
      "(MV) sel (M1_NM,16) TC(0,0)<1> MVC(0,0)<0;1,0> T(0,0)<1;1,0>\n"
      "(MV.any) sel (M1_NM,16) ANY(0,0)<1> NZ(0,0)<1;1,0> 0x0:ud\n"
      "}\n"
      : "=rw"(tc), "=rw"(any)
      : "rw"(t), "rw.u"(thr), "rw.u"(moved), "rw"(nz));
#endif
  return any;
}

// P scale of lane n = byte n and 32 + n (bdpas B scales of the two 32-key
// blocks): 127 + et, et integral in
// [-127, 127]; the other bytes are not read and stay unset.
CUTE_DEVICE void write_pscale(ScaleB &ps, float const &et) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm("{\n"
      ".decl PS v_type=G type=UB num_elts=64 alias=<%0,0>\n"
      ".decl E v_type=G type=F num_elts=16 alias=<%1,0>\n"
      ".decl EB v_type=G type=F num_elts=16\n"
      ".decl EBB v_type=G type=UB num_elts=64 alias=<EB,0>\n"
      "add (M1,16) EB(0,0)<1> E(0,0)<1;1,0> 0x42FE0000:f\n"
      "mov (M1,16) EBB(0,0)<4> EB(0,0)<1;1,0>\n"
      "mov (M1,16) PS(0,0)<1> EBB(0,0)<4;1,0>\n"
      "mov (M1,16) PS(0,32)<1> EBB(0,0)<4;1,0>\n"
      "}\n"
      : "=rw"(ps)
      : "rw"(et));
#endif
}

// cn = -c in the S^T atom image (every GRF: words 0-15 and 16-31 = -c of lanes
// 0-15), c BF16-exact, lane = row.
CUTE_DEVICE void set_center(U32x4 &cn, float c) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm("{\n"
      ".decl CN v_type=G type=BF num_elts=128 alias=<%0,0>\n"
      ".decl CF v_type=G type=F num_elts=16 alias=<%1,0>\n"
      ".decl NB v_type=G type=BF num_elts=32\n"
      "mov (M1_NM,16) NB(0,0)<1> (-)CF(0,0)<1;1,0>\n"
      "mov (M1_NM,16) NB(0,16)<1> (-)CF(0,0)<1;1,0>\n"
      "mov (M1_NM,32) CN(0,0)<1> NB(0,0)<1;1,0>\n"
      "mov (M1_NM,32) CN(1,0)<1> NB(0,0)<1;1,0>\n"
      "mov (M1_NM,32) CN(2,0)<1> NB(0,0)<1;1,0>\n"
      "mov (M1_NM,32) CN(3,0)<1> NB(0,0)<1;1,0>\n"
      "}\n"
      : "=rw"(cn)
      : "rw"(c));
#endif
}

// S -= cn in place (BF16 rounding): centres a panel whose QK ran without the -c
// accumulator.
template <class SJ> CUTE_DEVICE void center_atom(SJ &s, U32x4 const &cn) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("{\n"
               ".decl A v_type=G type=BF num_elts=128 alias=<%0,0>\n"
               ".decl CN v_type=G type=BF num_elts=128 alias=<%1,0>\n"
               "add (M1_NM,32) A(0,0)<1> A(0,0)<1;1,0> CN(0,0)<1;1,0>\n"
               "add (M1_NM,32) A(1,0)<1> A(1,0)<1;1,0> CN(1,0)<1;1,0>\n"
               "add (M1_NM,32) A(2,0)<1> A(2,0)<1;1,0> CN(2,0)<1;1,0>\n"
               "add (M1_NM,32) A(3,0)<1> A(3,0)<1;1,0> CN(3,0)<1;1,0>\n"
               "}\n"
               : "+rw"(s)
               : "rw"(cn));
#endif
}

// QK atom j, head-dim half h: S^T_j (=|+)= K_{j,h} Q^T_h. A = kw GRF 4j.., A
// scale = ks row 2h + j/4, byte (j%4)*8. With cn: S^T_j = cn + K_{j,h} Q^T_h.
// ks: the panel's 4 K-scale GRF at byte SOff of a scale vector (U32x8 holds two
// panels: SOff 0 / 256).
template <bool Accumulate, int J, int H, int SOff = 0, bool Tie = false,
          class SJ, class KS>
CUTE_DEVICE void qk_atom(SJ &s, U32x64 const &kw, U32x16 const &qt,
                         ScaleB const &qs, KS const &ks,
                         U32x4 const *cn = nullptr) {
#if defined(__SYCL_DEVICE_ONLY__)
#define TQK_QK_DECL                                                            \
  ".decl D v_type=G type=BF num_elts=128 alias=<%0,0>\n"                       \
  ".decl A v_type=G type=UD num_elts=64 alias=<%1,%5>\n"                       \
  ".decl B v_type=G type=UD num_elts=128 alias=<%2,%6>\n"                      \
  ".decl SB v_type=G type=UB num_elts=64 alias=<%3,0>\n"                       \
  ".decl SA v_type=G type=UB num_elts=256 alias=<%4,%9>\n"
  if constexpr (Accumulate) {
    asm("{\n" TQK_QK_DECL
        "bdpas.e2m1.e2m1.8.8 (M1, 16) D.0 D.0 B.0 A.0 SB(0,0) SA(%7,%8)\n}\n"
        : "+rw"(s)
        : "rw"(kw), "rw"(qt), "rw"(qs), "rw"(ks), "P"(H * 2048 + J * 256),
          "P"(H * 512), "P"(2 * H + J / 4), "P"((J % 4) * 8), "P"(SOff));
  } else if (cn != nullptr && !Tie) {
    asm("{\n" TQK_QK_DECL
        ".decl C v_type=G type=BF num_elts=128 alias=<%10,0>\n"
        "bdpas.e2m1.e2m1.8.8 (M1, 16) D.0 C.0 B.0 A.0 SB(0,0) SA(%7,%8)\n}\n"
        : "=rw"(s)
        : "rw"(kw), "rw"(qt), "rw"(qs), "rw"(ks), "P"(H * 2048 + J * 256),
          "P"(H * 512), "P"(2 * H + J / 4), "P"((J % 4) * 8), "P"(SOff),
          "rw"(*cn));
  } else if (cn != nullptr && Tie) {
    // Tie: S is read-write, so S(next) reuses the registers of the consumed S.
    asm("{\n" TQK_QK_DECL
        ".decl C v_type=G type=BF num_elts=128 alias=<%10,0>\n"
        "bdpas.e2m1.e2m1.8.8 (M1, 16) D.0 C.0 B.0 A.0 SB(0,0) SA(%7,%8)\n}\n"
        : "+rw"(s)
        : "rw"(kw), "rw"(qt), "rw"(qs), "rw"(ks), "P"(H * 2048 + J * 256),
          "P"(H * 512), "P"(2 * H + J / 4), "P"((J % 4) * 8), "P"(SOff),
          "rw"(*cn));
  } else {
    asm("{\n" TQK_QK_DECL "bdpas.e2m1.e2m1.8.8 (M1, 16) D.0 %%null.0 B.0 A.0 "
        "SB(0,0) SA(%7,%8)\n}\n"
        : "=rw"(s)
        : "rw"(kw), "rw"(qt), "rw"(qs), "rw"(ks), "P"(H * 2048 + J * 256),
          "P"(H * 512), "P"(2 * H + J / 4), "P"((J % 4) * 8), "P"(SOff));
  }
#undef TQK_QK_DECL
#endif
}

// PV atom m: O^T_m += V^T_m P^T. A = vw GRF 4m.., A scale = vs row (m%8)/4 +
// 2(m/8), byte (m%4)*8. vs: the panel's 4 V-scale GRF at byte SOff of a scale
// vector (U32x8 holds two panels: SOff 0 / 256).
template <int M, int SOff = 0, class VS>
CUTE_DEVICE void pv_atom(F32x8 &o, U32x64 const &vw, U32x8 const &pt,
                         ScaleB const &ps, VS const &vs) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm("{\n"
      ".decl D v_type=G type=F num_elts=128 alias=<%0,0>\n"
      ".decl A v_type=G type=UD num_elts=64 alias=<%1,%5>\n"
      ".decl B v_type=G type=UD num_elts=128 alias=<%2,0>\n"
      ".decl SB v_type=G type=UB num_elts=64 alias=<%3,0>\n"
      ".decl SA v_type=G type=UB num_elts=256 alias=<%4,%8>\n"
      "bdpas.e2m1.e2m1.8.8 (M1, 16) D.0 D.0 B.0 A.0 SB(0,0) SA(%6,%7)\n}\n"
      : "+rw"(o)
      : "rw"(vw), "rw"(pt), "rw"(ps), "rw"(vs), "P"(M * 256), "P"(M / 4),
        "P"((M % 4) * 8), "P"(SOff));
#endif
}

// O^T atom *= per-row factor (lane = row), in place.
CUTE_DEVICE void rescale_atom(F32x8 &o, float const &f) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm("{\n"
      ".decl D v_type=G type=F num_elts=128 alias=<%0,0>\n"
      ".decl R v_type=G type=F num_elts=16 alias=<%1,0>\n"
      "mul (M1,16) D(0,0)<1> D(0,0)<1;1,0> R(0,0)<1;1,0>\n"
      "mul (M1,16) D(1,0)<1> D(1,0)<1;1,0> R(0,0)<1;1,0>\n"
      "mul (M1,16) D(2,0)<1> D(2,0)<1;1,0> R(0,0)<1;1,0>\n"
      "mul (M1,16) D(3,0)<1> D(3,0)<1;1,0> R(0,0)<1;1,0>\n"
      "mul (M1,16) D(4,0)<1> D(4,0)<1;1,0> R(0,0)<1;1,0>\n"
      "mul (M1,16) D(5,0)<1> D(5,0)<1;1,0> R(0,0)<1;1,0>\n"
      "mul (M1,16) D(6,0)<1> D(6,0)<1;1,0> R(0,0)<1;1,0>\n"
      "mul (M1,16) D(7,0)<1> D(7,0)<1;1,0> R(0,0)<1;1,0>\n"
      "}\n"
      : "+rw"(o)
      : "rw"(f));
#endif
}

// GRF 0 of a denominator accumulator (the only non-zero row) *= per-row factor,
// in place.
CUTE_DEVICE void rescale_row0(F32x8 &o, float const &f) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm("{\n"
      ".decl D v_type=G type=F num_elts=128 alias=<%0,0>\n"
      ".decl R v_type=G type=F num_elts=16 alias=<%1,0>\n"
      "mul (M1,16) D(0,0)<1> D(0,0)<1;1,0> R(0,0)<1;1,0>\n"
      "}\n"
      : "+rw"(o)
      : "rw"(f));
#endif
}

// Denominator: D row 0 lane n += sum over the panel's keys of P[n] (A = ones in
// row 0 only, scale 127).
CUTE_DEVICE void init_ones(U32x4 &ones, cute::intel::uint &ones_scale) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("{\n"
               ".decl ONE v_type=G type=UD num_elts=64 alias=<%0,0>\n"
               ".decl OS v_type=G type=UD num_elts=16 alias=<%1,0>\n"
               "mov (M1_NM,16) ONE(0,0)<1> 0x0:ud\n"
               "mov (M1_NM,16) ONE(1,0)<1> 0x0:ud\n"
               "mov (M1_NM,16) ONE(2,0)<1> 0x0:ud\n"
               "mov (M1_NM,16) ONE(3,0)<1> 0x0:ud\n"
               "mov (M1_NM,8) ONE(0,0)<1> 0x22222222:ud\n"
               "mov (M1_NM,16) OS(0,0)<1> 0x7f7f7f7f:ud\n"
               "}\n"
               : "=rw"(ones), "=rw"(ones_scale));
#endif
}
CUTE_DEVICE void den_atom(F32x8 &d, U32x4 const &ones, U32x8 const &pt,
                          ScaleB const &ps,
                          cute::intel::uint const &ones_scale) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("{\n"
               ".decl D v_type=G type=F num_elts=128 alias=<%0,0>\n"
               ".decl A v_type=G type=UD num_elts=64 alias=<%1,0>\n"
               ".decl B v_type=G type=UD num_elts=128 alias=<%2,0>\n"
               ".decl SB v_type=G type=UB num_elts=64 alias=<%3,0>\n"
               ".decl SA v_type=G type=UB num_elts=64 alias=<%4,0>\n"
               "bdpas.e2m1.e2m1.8.8 (M1,16) D.0 D.0 B.0 A.0 SB(0,0) SA(0,0)\n"
               "}\n"
               : "+rw"(d)
               : "rw"(ones), "rw"(pt), "rw"(ps), "rw"(ones_scale));
#endif
}

// O^T atoms (2nt, 2nt+1) -> the F2 PV accumulator atom (mt, nt): GRF r lane l =
// O[8mt + r][16nt + l].
template <int MT>
CUTE_DEVICE void to_f2_atom(F32x8 &d, F32x8 const &lo, F32x8 const &hi) {
#if defined(__SYCL_DEVICE_ONLY__)
#define TQK_TR_DECL                                                            \
  ".decl D v_type=G type=F num_elts=128 alias=<%0,0>\n"                        \
  ".decl S0 v_type=G type=F num_elts=128 alias=<%1,0>\n"                       \
  ".decl S1 v_type=G type=F num_elts=128 alias=<%2,0>\n"
  if constexpr (MT == 0) {
    asm("{\n" TQK_TR_DECL "mov (M1_NM,1) D(0,0)<1> S0(0,0)<0;1,0>\n"
        "mov (M1_NM,1) D(0,1)<1> S0(1,0)<0;1,0>\n"
        "mov (M1_NM,1) D(0,2)<1> S0(2,0)<0;1,0>\n"
        "mov (M1_NM,1) D(0,3)<1> S0(3,0)<0;1,0>\n"
        "mov (M1_NM,1) D(0,4)<1> S0(4,0)<0;1,0>\n"
        "mov (M1_NM,1) D(0,5)<1> S0(5,0)<0;1,0>\n"
        "mov (M1_NM,1) D(0,6)<1> S0(6,0)<0;1,0>\n"
        "mov (M1_NM,1) D(0,7)<1> S0(7,0)<0;1,0>\n"
        "mov (M1_NM,1) D(0,8)<1> S1(0,0)<0;1,0>\n"
        "mov (M1_NM,1) D(0,9)<1> S1(1,0)<0;1,0>\n"
        "mov (M1_NM,1) D(0,10)<1> S1(2,0)<0;1,0>\n"
        "mov (M1_NM,1) D(0,11)<1> S1(3,0)<0;1,0>\n"
        "mov (M1_NM,1) D(0,12)<1> S1(4,0)<0;1,0>\n"
        "mov (M1_NM,1) D(0,13)<1> S1(5,0)<0;1,0>\n"
        "mov (M1_NM,1) D(0,14)<1> S1(6,0)<0;1,0>\n"
        "mov (M1_NM,1) D(0,15)<1> S1(7,0)<0;1,0>\n"
        "mov (M1_NM,1) D(1,0)<1> S0(0,1)<0;1,0>\n"
        "mov (M1_NM,1) D(1,1)<1> S0(1,1)<0;1,0>\n"
        "mov (M1_NM,1) D(1,2)<1> S0(2,1)<0;1,0>\n"
        "mov (M1_NM,1) D(1,3)<1> S0(3,1)<0;1,0>\n"
        "mov (M1_NM,1) D(1,4)<1> S0(4,1)<0;1,0>\n"
        "mov (M1_NM,1) D(1,5)<1> S0(5,1)<0;1,0>\n"
        "mov (M1_NM,1) D(1,6)<1> S0(6,1)<0;1,0>\n"
        "mov (M1_NM,1) D(1,7)<1> S0(7,1)<0;1,0>\n"
        "mov (M1_NM,1) D(1,8)<1> S1(0,1)<0;1,0>\n"
        "mov (M1_NM,1) D(1,9)<1> S1(1,1)<0;1,0>\n"
        "mov (M1_NM,1) D(1,10)<1> S1(2,1)<0;1,0>\n"
        "mov (M1_NM,1) D(1,11)<1> S1(3,1)<0;1,0>\n"
        "mov (M1_NM,1) D(1,12)<1> S1(4,1)<0;1,0>\n"
        "mov (M1_NM,1) D(1,13)<1> S1(5,1)<0;1,0>\n"
        "mov (M1_NM,1) D(1,14)<1> S1(6,1)<0;1,0>\n"
        "mov (M1_NM,1) D(1,15)<1> S1(7,1)<0;1,0>\n"
        "mov (M1_NM,1) D(2,0)<1> S0(0,2)<0;1,0>\n"
        "mov (M1_NM,1) D(2,1)<1> S0(1,2)<0;1,0>\n"
        "mov (M1_NM,1) D(2,2)<1> S0(2,2)<0;1,0>\n"
        "mov (M1_NM,1) D(2,3)<1> S0(3,2)<0;1,0>\n"
        "mov (M1_NM,1) D(2,4)<1> S0(4,2)<0;1,0>\n"
        "mov (M1_NM,1) D(2,5)<1> S0(5,2)<0;1,0>\n"
        "mov (M1_NM,1) D(2,6)<1> S0(6,2)<0;1,0>\n"
        "mov (M1_NM,1) D(2,7)<1> S0(7,2)<0;1,0>\n"
        "mov (M1_NM,1) D(2,8)<1> S1(0,2)<0;1,0>\n"
        "mov (M1_NM,1) D(2,9)<1> S1(1,2)<0;1,0>\n"
        "mov (M1_NM,1) D(2,10)<1> S1(2,2)<0;1,0>\n"
        "mov (M1_NM,1) D(2,11)<1> S1(3,2)<0;1,0>\n"
        "mov (M1_NM,1) D(2,12)<1> S1(4,2)<0;1,0>\n"
        "mov (M1_NM,1) D(2,13)<1> S1(5,2)<0;1,0>\n"
        "mov (M1_NM,1) D(2,14)<1> S1(6,2)<0;1,0>\n"
        "mov (M1_NM,1) D(2,15)<1> S1(7,2)<0;1,0>\n"
        "mov (M1_NM,1) D(3,0)<1> S0(0,3)<0;1,0>\n"
        "mov (M1_NM,1) D(3,1)<1> S0(1,3)<0;1,0>\n"
        "mov (M1_NM,1) D(3,2)<1> S0(2,3)<0;1,0>\n"
        "mov (M1_NM,1) D(3,3)<1> S0(3,3)<0;1,0>\n"
        "mov (M1_NM,1) D(3,4)<1> S0(4,3)<0;1,0>\n"
        "mov (M1_NM,1) D(3,5)<1> S0(5,3)<0;1,0>\n"
        "mov (M1_NM,1) D(3,6)<1> S0(6,3)<0;1,0>\n"
        "mov (M1_NM,1) D(3,7)<1> S0(7,3)<0;1,0>\n"
        "mov (M1_NM,1) D(3,8)<1> S1(0,3)<0;1,0>\n"
        "mov (M1_NM,1) D(3,9)<1> S1(1,3)<0;1,0>\n"
        "mov (M1_NM,1) D(3,10)<1> S1(2,3)<0;1,0>\n"
        "mov (M1_NM,1) D(3,11)<1> S1(3,3)<0;1,0>\n"
        "mov (M1_NM,1) D(3,12)<1> S1(4,3)<0;1,0>\n"
        "mov (M1_NM,1) D(3,13)<1> S1(5,3)<0;1,0>\n"
        "mov (M1_NM,1) D(3,14)<1> S1(6,3)<0;1,0>\n"
        "mov (M1_NM,1) D(3,15)<1> S1(7,3)<0;1,0>\n"
        "mov (M1_NM,1) D(4,0)<1> S0(0,4)<0;1,0>\n"
        "mov (M1_NM,1) D(4,1)<1> S0(1,4)<0;1,0>\n"
        "mov (M1_NM,1) D(4,2)<1> S0(2,4)<0;1,0>\n"
        "mov (M1_NM,1) D(4,3)<1> S0(3,4)<0;1,0>\n"
        "mov (M1_NM,1) D(4,4)<1> S0(4,4)<0;1,0>\n"
        "mov (M1_NM,1) D(4,5)<1> S0(5,4)<0;1,0>\n"
        "mov (M1_NM,1) D(4,6)<1> S0(6,4)<0;1,0>\n"
        "mov (M1_NM,1) D(4,7)<1> S0(7,4)<0;1,0>\n"
        "mov (M1_NM,1) D(4,8)<1> S1(0,4)<0;1,0>\n"
        "mov (M1_NM,1) D(4,9)<1> S1(1,4)<0;1,0>\n"
        "mov (M1_NM,1) D(4,10)<1> S1(2,4)<0;1,0>\n"
        "mov (M1_NM,1) D(4,11)<1> S1(3,4)<0;1,0>\n"
        "mov (M1_NM,1) D(4,12)<1> S1(4,4)<0;1,0>\n"
        "mov (M1_NM,1) D(4,13)<1> S1(5,4)<0;1,0>\n"
        "mov (M1_NM,1) D(4,14)<1> S1(6,4)<0;1,0>\n"
        "mov (M1_NM,1) D(4,15)<1> S1(7,4)<0;1,0>\n"
        "mov (M1_NM,1) D(5,0)<1> S0(0,5)<0;1,0>\n"
        "mov (M1_NM,1) D(5,1)<1> S0(1,5)<0;1,0>\n"
        "mov (M1_NM,1) D(5,2)<1> S0(2,5)<0;1,0>\n"
        "mov (M1_NM,1) D(5,3)<1> S0(3,5)<0;1,0>\n"
        "mov (M1_NM,1) D(5,4)<1> S0(4,5)<0;1,0>\n"
        "mov (M1_NM,1) D(5,5)<1> S0(5,5)<0;1,0>\n"
        "mov (M1_NM,1) D(5,6)<1> S0(6,5)<0;1,0>\n"
        "mov (M1_NM,1) D(5,7)<1> S0(7,5)<0;1,0>\n"
        "mov (M1_NM,1) D(5,8)<1> S1(0,5)<0;1,0>\n"
        "mov (M1_NM,1) D(5,9)<1> S1(1,5)<0;1,0>\n"
        "mov (M1_NM,1) D(5,10)<1> S1(2,5)<0;1,0>\n"
        "mov (M1_NM,1) D(5,11)<1> S1(3,5)<0;1,0>\n"
        "mov (M1_NM,1) D(5,12)<1> S1(4,5)<0;1,0>\n"
        "mov (M1_NM,1) D(5,13)<1> S1(5,5)<0;1,0>\n"
        "mov (M1_NM,1) D(5,14)<1> S1(6,5)<0;1,0>\n"
        "mov (M1_NM,1) D(5,15)<1> S1(7,5)<0;1,0>\n"
        "mov (M1_NM,1) D(6,0)<1> S0(0,6)<0;1,0>\n"
        "mov (M1_NM,1) D(6,1)<1> S0(1,6)<0;1,0>\n"
        "mov (M1_NM,1) D(6,2)<1> S0(2,6)<0;1,0>\n"
        "mov (M1_NM,1) D(6,3)<1> S0(3,6)<0;1,0>\n"
        "mov (M1_NM,1) D(6,4)<1> S0(4,6)<0;1,0>\n"
        "mov (M1_NM,1) D(6,5)<1> S0(5,6)<0;1,0>\n"
        "mov (M1_NM,1) D(6,6)<1> S0(6,6)<0;1,0>\n"
        "mov (M1_NM,1) D(6,7)<1> S0(7,6)<0;1,0>\n"
        "mov (M1_NM,1) D(6,8)<1> S1(0,6)<0;1,0>\n"
        "mov (M1_NM,1) D(6,9)<1> S1(1,6)<0;1,0>\n"
        "mov (M1_NM,1) D(6,10)<1> S1(2,6)<0;1,0>\n"
        "mov (M1_NM,1) D(6,11)<1> S1(3,6)<0;1,0>\n"
        "mov (M1_NM,1) D(6,12)<1> S1(4,6)<0;1,0>\n"
        "mov (M1_NM,1) D(6,13)<1> S1(5,6)<0;1,0>\n"
        "mov (M1_NM,1) D(6,14)<1> S1(6,6)<0;1,0>\n"
        "mov (M1_NM,1) D(6,15)<1> S1(7,6)<0;1,0>\n"
        "mov (M1_NM,1) D(7,0)<1> S0(0,7)<0;1,0>\n"
        "mov (M1_NM,1) D(7,1)<1> S0(1,7)<0;1,0>\n"
        "mov (M1_NM,1) D(7,2)<1> S0(2,7)<0;1,0>\n"
        "mov (M1_NM,1) D(7,3)<1> S0(3,7)<0;1,0>\n"
        "mov (M1_NM,1) D(7,4)<1> S0(4,7)<0;1,0>\n"
        "mov (M1_NM,1) D(7,5)<1> S0(5,7)<0;1,0>\n"
        "mov (M1_NM,1) D(7,6)<1> S0(6,7)<0;1,0>\n"
        "mov (M1_NM,1) D(7,7)<1> S0(7,7)<0;1,0>\n"
        "mov (M1_NM,1) D(7,8)<1> S1(0,7)<0;1,0>\n"
        "mov (M1_NM,1) D(7,9)<1> S1(1,7)<0;1,0>\n"
        "mov (M1_NM,1) D(7,10)<1> S1(2,7)<0;1,0>\n"
        "mov (M1_NM,1) D(7,11)<1> S1(3,7)<0;1,0>\n"
        "mov (M1_NM,1) D(7,12)<1> S1(4,7)<0;1,0>\n"
        "mov (M1_NM,1) D(7,13)<1> S1(5,7)<0;1,0>\n"
        "mov (M1_NM,1) D(7,14)<1> S1(6,7)<0;1,0>\n"
        "mov (M1_NM,1) D(7,15)<1> S1(7,7)<0;1,0>\n"
        "}\n"
        : "=rw"(d)
        : "rw"(lo), "rw"(hi));
  } else {
    asm("{\n" TQK_TR_DECL "mov (M1_NM,1) D(0,0)<1> S0(0,8)<0;1,0>\n"
        "mov (M1_NM,1) D(0,1)<1> S0(1,8)<0;1,0>\n"
        "mov (M1_NM,1) D(0,2)<1> S0(2,8)<0;1,0>\n"
        "mov (M1_NM,1) D(0,3)<1> S0(3,8)<0;1,0>\n"
        "mov (M1_NM,1) D(0,4)<1> S0(4,8)<0;1,0>\n"
        "mov (M1_NM,1) D(0,5)<1> S0(5,8)<0;1,0>\n"
        "mov (M1_NM,1) D(0,6)<1> S0(6,8)<0;1,0>\n"
        "mov (M1_NM,1) D(0,7)<1> S0(7,8)<0;1,0>\n"
        "mov (M1_NM,1) D(0,8)<1> S1(0,8)<0;1,0>\n"
        "mov (M1_NM,1) D(0,9)<1> S1(1,8)<0;1,0>\n"
        "mov (M1_NM,1) D(0,10)<1> S1(2,8)<0;1,0>\n"
        "mov (M1_NM,1) D(0,11)<1> S1(3,8)<0;1,0>\n"
        "mov (M1_NM,1) D(0,12)<1> S1(4,8)<0;1,0>\n"
        "mov (M1_NM,1) D(0,13)<1> S1(5,8)<0;1,0>\n"
        "mov (M1_NM,1) D(0,14)<1> S1(6,8)<0;1,0>\n"
        "mov (M1_NM,1) D(0,15)<1> S1(7,8)<0;1,0>\n"
        "mov (M1_NM,1) D(1,0)<1> S0(0,9)<0;1,0>\n"
        "mov (M1_NM,1) D(1,1)<1> S0(1,9)<0;1,0>\n"
        "mov (M1_NM,1) D(1,2)<1> S0(2,9)<0;1,0>\n"
        "mov (M1_NM,1) D(1,3)<1> S0(3,9)<0;1,0>\n"
        "mov (M1_NM,1) D(1,4)<1> S0(4,9)<0;1,0>\n"
        "mov (M1_NM,1) D(1,5)<1> S0(5,9)<0;1,0>\n"
        "mov (M1_NM,1) D(1,6)<1> S0(6,9)<0;1,0>\n"
        "mov (M1_NM,1) D(1,7)<1> S0(7,9)<0;1,0>\n"
        "mov (M1_NM,1) D(1,8)<1> S1(0,9)<0;1,0>\n"
        "mov (M1_NM,1) D(1,9)<1> S1(1,9)<0;1,0>\n"
        "mov (M1_NM,1) D(1,10)<1> S1(2,9)<0;1,0>\n"
        "mov (M1_NM,1) D(1,11)<1> S1(3,9)<0;1,0>\n"
        "mov (M1_NM,1) D(1,12)<1> S1(4,9)<0;1,0>\n"
        "mov (M1_NM,1) D(1,13)<1> S1(5,9)<0;1,0>\n"
        "mov (M1_NM,1) D(1,14)<1> S1(6,9)<0;1,0>\n"
        "mov (M1_NM,1) D(1,15)<1> S1(7,9)<0;1,0>\n"
        "mov (M1_NM,1) D(2,0)<1> S0(0,10)<0;1,0>\n"
        "mov (M1_NM,1) D(2,1)<1> S0(1,10)<0;1,0>\n"
        "mov (M1_NM,1) D(2,2)<1> S0(2,10)<0;1,0>\n"
        "mov (M1_NM,1) D(2,3)<1> S0(3,10)<0;1,0>\n"
        "mov (M1_NM,1) D(2,4)<1> S0(4,10)<0;1,0>\n"
        "mov (M1_NM,1) D(2,5)<1> S0(5,10)<0;1,0>\n"
        "mov (M1_NM,1) D(2,6)<1> S0(6,10)<0;1,0>\n"
        "mov (M1_NM,1) D(2,7)<1> S0(7,10)<0;1,0>\n"
        "mov (M1_NM,1) D(2,8)<1> S1(0,10)<0;1,0>\n"
        "mov (M1_NM,1) D(2,9)<1> S1(1,10)<0;1,0>\n"
        "mov (M1_NM,1) D(2,10)<1> S1(2,10)<0;1,0>\n"
        "mov (M1_NM,1) D(2,11)<1> S1(3,10)<0;1,0>\n"
        "mov (M1_NM,1) D(2,12)<1> S1(4,10)<0;1,0>\n"
        "mov (M1_NM,1) D(2,13)<1> S1(5,10)<0;1,0>\n"
        "mov (M1_NM,1) D(2,14)<1> S1(6,10)<0;1,0>\n"
        "mov (M1_NM,1) D(2,15)<1> S1(7,10)<0;1,0>\n"
        "mov (M1_NM,1) D(3,0)<1> S0(0,11)<0;1,0>\n"
        "mov (M1_NM,1) D(3,1)<1> S0(1,11)<0;1,0>\n"
        "mov (M1_NM,1) D(3,2)<1> S0(2,11)<0;1,0>\n"
        "mov (M1_NM,1) D(3,3)<1> S0(3,11)<0;1,0>\n"
        "mov (M1_NM,1) D(3,4)<1> S0(4,11)<0;1,0>\n"
        "mov (M1_NM,1) D(3,5)<1> S0(5,11)<0;1,0>\n"
        "mov (M1_NM,1) D(3,6)<1> S0(6,11)<0;1,0>\n"
        "mov (M1_NM,1) D(3,7)<1> S0(7,11)<0;1,0>\n"
        "mov (M1_NM,1) D(3,8)<1> S1(0,11)<0;1,0>\n"
        "mov (M1_NM,1) D(3,9)<1> S1(1,11)<0;1,0>\n"
        "mov (M1_NM,1) D(3,10)<1> S1(2,11)<0;1,0>\n"
        "mov (M1_NM,1) D(3,11)<1> S1(3,11)<0;1,0>\n"
        "mov (M1_NM,1) D(3,12)<1> S1(4,11)<0;1,0>\n"
        "mov (M1_NM,1) D(3,13)<1> S1(5,11)<0;1,0>\n"
        "mov (M1_NM,1) D(3,14)<1> S1(6,11)<0;1,0>\n"
        "mov (M1_NM,1) D(3,15)<1> S1(7,11)<0;1,0>\n"
        "mov (M1_NM,1) D(4,0)<1> S0(0,12)<0;1,0>\n"
        "mov (M1_NM,1) D(4,1)<1> S0(1,12)<0;1,0>\n"
        "mov (M1_NM,1) D(4,2)<1> S0(2,12)<0;1,0>\n"
        "mov (M1_NM,1) D(4,3)<1> S0(3,12)<0;1,0>\n"
        "mov (M1_NM,1) D(4,4)<1> S0(4,12)<0;1,0>\n"
        "mov (M1_NM,1) D(4,5)<1> S0(5,12)<0;1,0>\n"
        "mov (M1_NM,1) D(4,6)<1> S0(6,12)<0;1,0>\n"
        "mov (M1_NM,1) D(4,7)<1> S0(7,12)<0;1,0>\n"
        "mov (M1_NM,1) D(4,8)<1> S1(0,12)<0;1,0>\n"
        "mov (M1_NM,1) D(4,9)<1> S1(1,12)<0;1,0>\n"
        "mov (M1_NM,1) D(4,10)<1> S1(2,12)<0;1,0>\n"
        "mov (M1_NM,1) D(4,11)<1> S1(3,12)<0;1,0>\n"
        "mov (M1_NM,1) D(4,12)<1> S1(4,12)<0;1,0>\n"
        "mov (M1_NM,1) D(4,13)<1> S1(5,12)<0;1,0>\n"
        "mov (M1_NM,1) D(4,14)<1> S1(6,12)<0;1,0>\n"
        "mov (M1_NM,1) D(4,15)<1> S1(7,12)<0;1,0>\n"
        "mov (M1_NM,1) D(5,0)<1> S0(0,13)<0;1,0>\n"
        "mov (M1_NM,1) D(5,1)<1> S0(1,13)<0;1,0>\n"
        "mov (M1_NM,1) D(5,2)<1> S0(2,13)<0;1,0>\n"
        "mov (M1_NM,1) D(5,3)<1> S0(3,13)<0;1,0>\n"
        "mov (M1_NM,1) D(5,4)<1> S0(4,13)<0;1,0>\n"
        "mov (M1_NM,1) D(5,5)<1> S0(5,13)<0;1,0>\n"
        "mov (M1_NM,1) D(5,6)<1> S0(6,13)<0;1,0>\n"
        "mov (M1_NM,1) D(5,7)<1> S0(7,13)<0;1,0>\n"
        "mov (M1_NM,1) D(5,8)<1> S1(0,13)<0;1,0>\n"
        "mov (M1_NM,1) D(5,9)<1> S1(1,13)<0;1,0>\n"
        "mov (M1_NM,1) D(5,10)<1> S1(2,13)<0;1,0>\n"
        "mov (M1_NM,1) D(5,11)<1> S1(3,13)<0;1,0>\n"
        "mov (M1_NM,1) D(5,12)<1> S1(4,13)<0;1,0>\n"
        "mov (M1_NM,1) D(5,13)<1> S1(5,13)<0;1,0>\n"
        "mov (M1_NM,1) D(5,14)<1> S1(6,13)<0;1,0>\n"
        "mov (M1_NM,1) D(5,15)<1> S1(7,13)<0;1,0>\n"
        "mov (M1_NM,1) D(6,0)<1> S0(0,14)<0;1,0>\n"
        "mov (M1_NM,1) D(6,1)<1> S0(1,14)<0;1,0>\n"
        "mov (M1_NM,1) D(6,2)<1> S0(2,14)<0;1,0>\n"
        "mov (M1_NM,1) D(6,3)<1> S0(3,14)<0;1,0>\n"
        "mov (M1_NM,1) D(6,4)<1> S0(4,14)<0;1,0>\n"
        "mov (M1_NM,1) D(6,5)<1> S0(5,14)<0;1,0>\n"
        "mov (M1_NM,1) D(6,6)<1> S0(6,14)<0;1,0>\n"
        "mov (M1_NM,1) D(6,7)<1> S0(7,14)<0;1,0>\n"
        "mov (M1_NM,1) D(6,8)<1> S1(0,14)<0;1,0>\n"
        "mov (M1_NM,1) D(6,9)<1> S1(1,14)<0;1,0>\n"
        "mov (M1_NM,1) D(6,10)<1> S1(2,14)<0;1,0>\n"
        "mov (M1_NM,1) D(6,11)<1> S1(3,14)<0;1,0>\n"
        "mov (M1_NM,1) D(6,12)<1> S1(4,14)<0;1,0>\n"
        "mov (M1_NM,1) D(6,13)<1> S1(5,14)<0;1,0>\n"
        "mov (M1_NM,1) D(6,14)<1> S1(6,14)<0;1,0>\n"
        "mov (M1_NM,1) D(6,15)<1> S1(7,14)<0;1,0>\n"
        "mov (M1_NM,1) D(7,0)<1> S0(0,15)<0;1,0>\n"
        "mov (M1_NM,1) D(7,1)<1> S0(1,15)<0;1,0>\n"
        "mov (M1_NM,1) D(7,2)<1> S0(2,15)<0;1,0>\n"
        "mov (M1_NM,1) D(7,3)<1> S0(3,15)<0;1,0>\n"
        "mov (M1_NM,1) D(7,4)<1> S0(4,15)<0;1,0>\n"
        "mov (M1_NM,1) D(7,5)<1> S0(5,15)<0;1,0>\n"
        "mov (M1_NM,1) D(7,6)<1> S0(6,15)<0;1,0>\n"
        "mov (M1_NM,1) D(7,7)<1> S0(7,15)<0;1,0>\n"
        "mov (M1_NM,1) D(7,8)<1> S1(0,15)<0;1,0>\n"
        "mov (M1_NM,1) D(7,9)<1> S1(1,15)<0;1,0>\n"
        "mov (M1_NM,1) D(7,10)<1> S1(2,15)<0;1,0>\n"
        "mov (M1_NM,1) D(7,11)<1> S1(3,15)<0;1,0>\n"
        "mov (M1_NM,1) D(7,12)<1> S1(4,15)<0;1,0>\n"
        "mov (M1_NM,1) D(7,13)<1> S1(5,15)<0;1,0>\n"
        "mov (M1_NM,1) D(7,14)<1> S1(6,15)<0;1,0>\n"
        "mov (M1_NM,1) D(7,15)<1> S1(7,15)<0;1,0>\n"
        "}\n"
        : "=rw"(d)
        : "rw"(lo), "rw"(hi));
  }
#undef TQK_TR_DECL
#endif
}

// vISA software fence: no instruction, the finalizer does not schedule
// instructions across it.
CUTE_DEVICE void sched_fence() {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("fence_sw\n");
#endif
}

// Ends the current bdpas chain: IGC puts all token waits of an {Atomic} chain
// at its head, so a following QK's K-load wait would otherwise hold back the
// PV before it.
// `keep` is a loop-carried dummy: a fresh register could be one the chain
// before still reads (a WAR wait).
CUTE_DEVICE void chain_break(uint32_t &keep) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("add (M1_NM, 1) %0(0,0)<1> %0(0,0)<0;1,0> 0x1:ud"
               : "+rw"(keep));
  asm volatile("fence_sw\n");
#endif
}

} // namespace sage_v3_online_p_mxfp4::tqk
