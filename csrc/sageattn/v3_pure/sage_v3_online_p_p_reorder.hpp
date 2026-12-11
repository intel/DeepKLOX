/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/

#pragma once

#include <type_traits>

#include "cute/arch/reorder_xe35.hpp"
#include "cute/tensor_sg.hpp"
#include "cute/util/sycl_vec.hpp"

// The generic implementation remains available to compare a new Xe
// implementation against the proven collective-safe coordinate mapping.
#ifndef MXFP4_P_REORDER_REFERENCE
#define MXFP4_P_REORDER_REFERENCE 0
#endif

#ifndef MXFP4_P_REORDER_NATIVE_DIRECT
#define MXFP4_P_REORDER_NATIVE_DIRECT 0
#endif

#ifndef MXFP4_P_REORDER_NATIVE_PACKED
#define MXFP4_P_REORDER_NATIVE_PACKED 1
#endif

namespace sage_v3_online_p_mxfp4 {

#define SAGE_V3_PACK_P_ROW(IN_OFFSET, OUT_OFFSET) \
      "mov (M1, 16) TMP0_HF(0,0)<1> IN0_F(0," #IN_OFFSET ")<1;1,0>\n" \
      "mov (M1, 16) TMP1_HF(0,0)<1> IN1_F(0," #IN_OFFSET ")<1;1,0>\n" \
      "mov (M1, 16) TMP2_HF(0,0)<1> IN2_F(0," #IN_OFFSET ")<1;1,0>\n" \
      "mov (M1, 16) TMP3_HF(0,0)<1> IN3_F(0," #IN_OFFSET ")<1;1,0>\n" \
      "dnscl.hftoe2m1.mode0.rne (M1, 8) CVT0_UD.0 TMP0_UD.0 TMP1_UD.0 %%null.0\n" \
      "dnscl.hftoe2m1.mode0.rne (M1, 8) CVT1_UD.0 TMP2_UD.0 TMP3_UD.0 %%null.0\n" \
      "mov (M1, 8) PACK0_UB(0,0)<1> CVT0_UB(0,0)<4;1,0>\n" \
      "mov (M1, 8) PACK0_UB(0,8)<1> CVT0_UB(0,2)<4;1,0>\n" \
      "mov (M1, 8) PACK1_UB(0,0)<1> CVT1_UB(0,0)<4;1,0>\n" \
      "mov (M1, 8) PACK1_UB(0,8)<1> CVT1_UB(0,2)<4;1,0>\n" \
      "mov (M1, 16) OUT_UB(0," #OUT_OFFSET ")<2> PACK0_UB(0,0)<1;1,0>\n" \
      "mov (M1, 16) OUT_UB(0," #OUT_OFFSET "+1)<2> PACK1_UB(0,0)<1;1,0>\n"


struct PackedE2M1PReorder {
  using Mode02Output = cute::intel::vector_t<uint8_t, 4>;
  template <int Row>
  CUTE_DEVICE static void pack_dword_exp_pair(
      float scale, float const& bias,
      float s00, float s01, float s02, float s03,
      float s10, float s11, float s12, float s13,
      Mode02Output& packed) {
    static_assert(Row >= 0 && Row < 16 && Row % 2 == 0);
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    asm (
      "{\n"
      ".decl OUT v_type=G type=UB num_elts=64 alias=<%0,0>\n"
      ".decl QS v_type=G type=F num_elts=1 alias=<%1,0>\n"
      ".decl BIAS0 v_type=G type=F num_elts=1 alias=<%2,%11>\n"
      ".decl BIAS1 v_type=G type=F num_elts=1 alias=<%2,%12>\n"
      ".decl S0 v_type=G type=F num_elts=16 alias=<%3,0>\n"
      ".decl S1 v_type=G type=F num_elts=16 alias=<%4,0>\n"
      ".decl S2 v_type=G type=F num_elts=16 alias=<%5,0>\n"
      ".decl S3 v_type=G type=F num_elts=16 alias=<%6,0>\n"
      ".decl S4 v_type=G type=F num_elts=16 alias=<%7,0>\n"
      ".decl S5 v_type=G type=F num_elts=16 alias=<%8,0>\n"
      ".decl S6 v_type=G type=F num_elts=16 alias=<%9,0>\n"
      ".decl S7 v_type=G type=F num_elts=16 alias=<%10,0>\n"
      ".decl ARG v_type=G type=F num_elts=128 align=wordx64\n"
      ".decl BF v_type=G type=UW num_elts=128 align=wordx64\n"
      ".decl A0 v_type=G type=UD num_elts=16 alias=<BF,0>\n"
      ".decl A1 v_type=G type=UD num_elts=16 alias=<BF,64>\n"
      ".decl B0 v_type=G type=UD num_elts=16 alias=<BF,128>\n"
      ".decl B1 v_type=G type=UD num_elts=16 alias=<BF,192>\n"
      ".decl C0 v_type=G type=UD num_elts=16 align=wordx32\n"
      ".decl C1 v_type=G type=UD num_elts=16 align=wordx32\n"
      ".decl C0B v_type=G type=UB num_elts=64 alias=<C0,0>\n"
      ".decl C1B v_type=G type=UB num_elts=64 alias=<C1,0>\n"
      "mad (M1,16) ARG(0,0)<1> S0(0,0)<1;1,0> QS(0,0)<0;1,0> (-)BIAS0(0,0)<0;1,0>\n"
      "mad (M1,16) ARG(1,0)<1> S1(0,0)<1;1,0> QS(0,0)<0;1,0> (-)BIAS0(0,0)<0;1,0>\n"
      "mad (M1,16) ARG(2,0)<1> S4(0,0)<1;1,0> QS(0,0)<0;1,0> (-)BIAS1(0,0)<0;1,0>\n"
      "mad (M1,16) ARG(3,0)<1> S5(0,0)<1;1,0> QS(0,0)<0;1,0> (-)BIAS1(0,0)<0;1,0>\n"
      "mad (M1,16) ARG(4,0)<1> S2(0,0)<1;1,0> QS(0,0)<0;1,0> (-)BIAS0(0,0)<0;1,0>\n"
      "mad (M1,16) ARG(5,0)<1> S3(0,0)<1;1,0> QS(0,0)<0;1,0> (-)BIAS0(0,0)<0;1,0>\n"
      "mad (M1,16) ARG(6,0)<1> S6(0,0)<1;1,0> QS(0,0)<0;1,0> (-)BIAS1(0,0)<0;1,0>\n"
      "mad (M1,16) ARG(7,0)<1> S7(0,0)<1;1,0> QS(0,0)<0;1,0> (-)BIAS1(0,0)<0;1,0>\n"
      // Keep both stripes native until DNSCL; no C++ vector split/reassembly.
      // Schraudolph at 2^7 scale: a saturating F->UW convert yields the BF16
      // bits directly (floor(2^7 y) == floor(floor(2^23 y) / 2^16)). A packed
      // 16-bit destination from an FP32 source is legalized as a stride-2
      // write plus a compaction move, so instead each convert fills one half
      // of the DNSCL input dwords: row r keys 0..31 go to the even words and
      // keys 32..63 to the odd words (row r+1 likewise). Every dword then
      // holds keys (j, j+32), i.e. P byte q of a row carries keys (q, q+32);
      // the prepacked-V producer interleaves V's key rows the same way.
      "mov.sat (M1_NM,32) BF(0,0)<2> ARG(0,0)<1;1,0>\n"
      "mov.sat (M1_NM,32) BF(0,1)<2> ARG(4,0)<1;1,0>\n"
      "mov.sat (M1_NM,32) BF(2,0)<2> ARG(2,0)<1;1,0>\n"
      "mov.sat (M1_NM,32) BF(2,1)<2> ARG(6,0)<1;1,0>\n"

      "dnscl.bftoe2m1.mode0.rne (M1,16) C0.0 A0.0 A1.0 %%null.0\n"
      "dnscl.bftoe2m1.mode2.rne (M1,16) C1.0 B0.0 B1.0 %%null.0\n"
      // Mode0 bytes 0/2 are both row r, mode2 bytes 1/3 both row r+1.
      "mov (M1,16) OUT(0,0)<1> C0B(0,0)<4;1,0>\n"
      "mov (M1,16) OUT(0,16)<1> C0B(0,2)<4;1,0>\n"
      "mov (M1,16) OUT(0,32)<1> C1B(0,1)<4;1,0>\n"
      "mov (M1,16) OUT(0,48)<1> C1B(0,3)<4;1,0>\n"

      "}\n"
      : "=rw"(packed)
      : "rw.u"(scale), "rw"(bias),
        "rw"(s00), "rw"(s01), "rw"(s02), "rw"(s03),
        "rw"(s10), "rw"(s11), "rw"(s12), "rw"(s13),
        "P"(Row * sizeof(float)), "P"((Row + 1) * sizeof(float)));
#else
    CUTE_INVALID_CONTROL_PATH("Fused DWORD packing requires Intel Xe SYCL");
#endif
  }

  CUTE_DEVICE static void
  pack(float const& src0, float const& src1,
       float const& src2, float const& src3,
       uint16_t& dst) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    asm (
      "{\n"
      ".decl IN0_F v_type=G type=F num_elts=16 alias=<%1,0>\n"
      ".decl IN1_F v_type=G type=F num_elts=16 alias=<%2,0>\n"
      ".decl IN2_F v_type=G type=F num_elts=16 alias=<%3,0>\n"
      ".decl IN3_F v_type=G type=F num_elts=16 alias=<%4,0>\n"
      ".decl OUT_UB v_type=G type=UB num_elts=32 alias=<%0,0>\n"
      ".decl TMP0_HF v_type=G type=HF num_elts=16 align=wordx32\n"
      ".decl TMP1_HF v_type=G type=HF num_elts=16 align=wordx32\n"
      ".decl TMP2_HF v_type=G type=HF num_elts=16 align=wordx32\n"
      ".decl TMP3_HF v_type=G type=HF num_elts=16 align=wordx32\n"
      ".decl TMP0_UD v_type=G type=UD num_elts=8 alias=<TMP0_HF,0>\n"
      ".decl TMP1_UD v_type=G type=UD num_elts=8 alias=<TMP1_HF,0>\n"
      ".decl TMP2_UD v_type=G type=UD num_elts=8 alias=<TMP2_HF,0>\n"
      ".decl TMP3_UD v_type=G type=UD num_elts=8 alias=<TMP3_HF,0>\n"
      ".decl CVT0_UD v_type=G type=UD num_elts=8 align=wordx32\n"
      ".decl CVT1_UD v_type=G type=UD num_elts=8 align=wordx32\n"
      ".decl CVT0_UB v_type=G type=UB num_elts=32 alias=<CVT0_UD,0>\n"
      ".decl CVT1_UB v_type=G type=UB num_elts=32 alias=<CVT1_UD,0>\n"
      ".decl PACK0_UB v_type=G type=UB num_elts=16 align=wordx32\n"
      ".decl PACK1_UB v_type=G type=UB num_elts=16 align=wordx32\n"
      "mov (M1, 16) TMP0_HF(0,0)<1> IN0_F(0,0)<1;1,0>\n"
      "mov (M1, 16) TMP1_HF(0,0)<1> IN1_F(0,0)<1;1,0>\n"
      "mov (M1, 16) TMP2_HF(0,0)<1> IN2_F(0,0)<1;1,0>\n"
      "mov (M1, 16) TMP3_HF(0,0)<1> IN3_F(0,0)<1;1,0>\n"
      "dnscl.hftoe2m1.mode0.rne (M1, 8) CVT0_UD.0 TMP0_UD.0 TMP1_UD.0 %%null.0\n"
      "dnscl.hftoe2m1.mode0.rne (M1, 8) CVT1_UD.0 TMP2_UD.0 TMP3_UD.0 %%null.0\n"
      "mov (M1, 8) PACK0_UB(0,0)<1> CVT0_UB(0,0)<4;1,0>\n"
      "mov (M1, 8) PACK0_UB(0,8)<1> CVT0_UB(0,2)<4;1,0>\n"
      "mov (M1, 8) PACK1_UB(0,0)<1> CVT1_UB(0,0)<4;1,0>\n"
      "mov (M1, 8) PACK1_UB(0,8)<1> CVT1_UB(0,2)<4;1,0>\n"
      "mov (M1, 16) OUT_UB(0,0)<2> PACK0_UB(0,0)<1;1,0>\n"
      "mov (M1, 16) OUT_UB(0,1)<2> PACK1_UB(0,0)<1;1,0>\n"
      "}\n"
      : "=rw"(dst)
      : "rw"(src0), "rw"(src1), "rw"(src2), "rw"(src3)
    );
#else
    CUTE_INVALID_CONTROL_PATH("PackedE2M1PReorder requires Intel Xe SYCL device target");
#endif
  }

  CUTE_DEVICE static void
  pack_direct(float const& src0, float const& src1,
              float const& src2, float const& src3,
              uint16_t& dst) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    asm (
      "{\n"
      ".decl IN0_F v_type=G type=F num_elts=16 alias=<%1,0>\n"
      ".decl IN1_F v_type=G type=F num_elts=16 alias=<%2,0>\n"
      ".decl IN2_F v_type=G type=F num_elts=16 alias=<%3,0>\n"
      ".decl IN3_F v_type=G type=F num_elts=16 alias=<%4,0>\n"
      ".decl OUT_UB v_type=G type=UB num_elts=32 alias=<%0,0>\n"
      ".decl TMP0_HF v_type=G type=HF num_elts=16 align=wordx32\n"
      ".decl TMP1_HF v_type=G type=HF num_elts=16 align=wordx32\n"
      ".decl TMP2_HF v_type=G type=HF num_elts=16 align=wordx32\n"
      ".decl TMP3_HF v_type=G type=HF num_elts=16 align=wordx32\n"
      ".decl TMP0_UD v_type=G type=UD num_elts=8 alias=<TMP0_HF,0>\n"
      ".decl TMP1_UD v_type=G type=UD num_elts=8 alias=<TMP1_HF,0>\n"
      ".decl TMP2_UD v_type=G type=UD num_elts=8 alias=<TMP2_HF,0>\n"
      ".decl TMP3_UD v_type=G type=UD num_elts=8 alias=<TMP3_HF,0>\n"
      ".decl CVT0_UD v_type=G type=UD num_elts=8 align=wordx32\n"
      ".decl CVT1_UD v_type=G type=UD num_elts=8 align=wordx32\n"
      ".decl CVT0_UB v_type=G type=UB num_elts=32 alias=<CVT0_UD,0>\n"
      ".decl CVT1_UB v_type=G type=UB num_elts=32 alias=<CVT1_UD,0>\n"
      "mov (M1, 16) TMP0_HF(0,0)<1> IN0_F(0,0)<1;1,0>\n"
      "mov (M1, 16) TMP1_HF(0,0)<1> IN1_F(0,0)<1;1,0>\n"
      "mov (M1, 16) TMP2_HF(0,0)<1> IN2_F(0,0)<1;1,0>\n"
      "mov (M1, 16) TMP3_HF(0,0)<1> IN3_F(0,0)<1;1,0>\n"
      "dnscl.hftoe2m1.mode0.rne (M1, 8) CVT0_UD.0 TMP0_UD.0 TMP1_UD.0 %%null.0\n"
      "dnscl.hftoe2m1.mode0.rne (M1, 8) CVT1_UD.0 TMP2_UD.0 TMP3_UD.0 %%null.0\n"
      "mov (M1, 8) OUT_UB(0,0)<2> CVT0_UB(0,0)<4;1,0>\n"
      "mov (M1, 8) OUT_UB(0,16)<2> CVT0_UB(0,2)<4;1,0>\n"
      "mov (M1, 8) OUT_UB(0,1)<2> CVT1_UB(0,0)<4;1,0>\n"
      "mov (M1, 8) OUT_UB(0,17)<2> CVT1_UB(0,2)<4;1,0>\n"
      "}\n"
      : "=rw"(dst)
      : "rw"(src0), "rw"(src1), "rw"(src2), "rw"(src3)
    );
#else
    CUTE_INVALID_CONTROL_PATH(
        "PackedE2M1PReorder requires Intel Xe SYCL device target");
#endif
  }

  CUTE_DEVICE static void
  pack_wide_bytes(float const& src0, float const& src1,
                  float const& src2, float const& src3,
                  uint16_t& dst) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    asm (
      "{\n"
      ".decl IN0_F v_type=G type=F num_elts=16 alias=<%1,0>\n"
      ".decl IN1_F v_type=G type=F num_elts=16 alias=<%2,0>\n"
      ".decl IN2_F v_type=G type=F num_elts=16 alias=<%3,0>\n"
      ".decl IN3_F v_type=G type=F num_elts=16 alias=<%4,0>\n"
      ".decl OUT_UB v_type=G type=UB num_elts=32 alias=<%0,0>\n"
      ".decl TMP0_HF v_type=G type=HF num_elts=16 align=wordx32\n"
      ".decl TMP1_HF v_type=G type=HF num_elts=16 align=wordx32\n"
      ".decl TMP2_HF v_type=G type=HF num_elts=16 align=wordx32\n"
      ".decl TMP3_HF v_type=G type=HF num_elts=16 align=wordx32\n"
      ".decl TMP0_UD v_type=G type=UD num_elts=8 alias=<TMP0_HF,0>\n"
      ".decl TMP1_UD v_type=G type=UD num_elts=8 alias=<TMP1_HF,0>\n"
      ".decl TMP2_UD v_type=G type=UD num_elts=8 alias=<TMP2_HF,0>\n"
      ".decl TMP3_UD v_type=G type=UD num_elts=8 alias=<TMP3_HF,0>\n"
      ".decl CVT0_UD v_type=G type=UD num_elts=8 align=wordx32\n"
      ".decl CVT1_UD v_type=G type=UD num_elts=8 align=wordx32\n"
      ".decl CVT0_UB v_type=G type=UB num_elts=32 alias=<CVT0_UD,0>\n"
      ".decl CVT1_UB v_type=G type=UB num_elts=32 alias=<CVT1_UD,0>\n"
      ".decl LIN0_UB v_type=G type=UB num_elts=16 align=wordx32\n"
      ".decl LIN1_UB v_type=G type=UB num_elts=16 align=wordx32\n"
      "mov (M1, 16) TMP0_HF(0,0)<1> IN0_F(0,0)<1;1,0>\n"
      "mov (M1, 16) TMP1_HF(0,0)<1> IN1_F(0,0)<1;1,0>\n"
      "mov (M1, 16) TMP2_HF(0,0)<1> IN2_F(0,0)<1;1,0>\n"
      "mov (M1, 16) TMP3_HF(0,0)<1> IN3_F(0,0)<1;1,0>\n"
      "dnscl.hftoe2m1.mode0.rne (M1, 8) CVT0_UD.0 TMP0_UD.0 TMP1_UD.0 %%null.0\n"
      "dnscl.hftoe2m1.mode0.rne (M1, 8) CVT1_UD.0 TMP2_UD.0 TMP3_UD.0 %%null.0\n"
      "mov (M1, 16) LIN0_UB(0,0)<1> CVT0_UB(0,0)<2;8,4>\n"
      "mov (M1, 16) LIN1_UB(0,0)<1> CVT1_UB(0,0)<2;8,4>\n"
      "mov (M1, 16) OUT_UB(0,0)<2> LIN0_UB(0,0)<1;1,0>\n"
      "mov (M1, 16) OUT_UB(0,1)<2> LIN1_UB(0,0)<1;1,0>\n"
      "}\n"
      : "=rw"(dst)
      : "rw"(src0), "rw"(src1), "rw"(src2), "rw"(src3)
    );
#else
    CUTE_INVALID_CONTROL_PATH(
        "PackedE2M1PReorder requires Intel Xe SYCL device target");
#endif
  }

  CUTE_DEVICE static void
  pack_simd16_dnscl(float const& src0, float const& src1,
                    float const& src2, float const& src3,
                    uint16_t& dst) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    asm (
      "{\n"
      ".decl IN0_F v_type=G type=F num_elts=16 alias=<%1,0>\n"
      ".decl IN1_F v_type=G type=F num_elts=16 alias=<%2,0>\n"
      ".decl IN2_F v_type=G type=F num_elts=16 alias=<%3,0>\n"
      ".decl IN3_F v_type=G type=F num_elts=16 alias=<%4,0>\n"
      ".decl OUT_UB v_type=G type=UB num_elts=32 alias=<%0,0>\n"
      ".decl TMPA_HF v_type=G type=HF num_elts=32 align=wordx32\n"
      ".decl TMPB_HF v_type=G type=HF num_elts=32 align=wordx32\n"
      ".decl TMPA_UD v_type=G type=UD num_elts=16 alias=<TMPA_HF,0>\n"
      ".decl TMPB_UD v_type=G type=UD num_elts=16 alias=<TMPB_HF,0>\n"
      ".decl CVTA_UD v_type=G type=UD num_elts=16 align=wordx32\n"
      ".decl CVTA_UB v_type=G type=UB num_elts=64 alias=<CVTA_UD,0>\n"
      ".decl LIN1_UB v_type=G type=UB num_elts=16 align=wordx32\n"
      "mov (M1, 16) TMPA_HF(0,0)<1> IN0_F(0,0)<1;1,0>\n"
      "mov (M1, 16) TMPA_HF(0,16)<1> IN2_F(0,0)<1;1,0>\n"
      "mov (M1, 16) TMPB_HF(0,0)<1> IN1_F(0,0)<1;1,0>\n"
      "mov (M1, 16) TMPB_HF(0,16)<1> IN3_F(0,0)<1;1,0>\n"
      "dnscl.hftoe2m1.mode0.rne (M1, 16) CVTA_UD.0 TMPA_UD.0 TMPB_UD.0 %%null.0\n"
      "mov (M1, 16) OUT_UB(0,0)<2> CVTA_UB(0,0)<2;8,4>\n"
      "mov (M1, 16) LIN1_UB(0,0)<1> CVTA_UB(0,32)<2;8,4>\n"
      "mov (M1, 16) OUT_UB(0,1)<2> LIN1_UB(0,0)<1;1,0>\n"
      "}\n"
      : "=rw"(dst)
      : "rw"(src0), "rw"(src1), "rw"(src2), "rw"(src3)
    );
#else
    CUTE_INVALID_CONTROL_PATH(
        "PackedE2M1PReorder requires Intel Xe SYCL device target");
#endif
  }

#define SAGE_HALF_ARG(i) "ARG(0,0)"

  // Produce normalized half probabilities, accumulate their sum in
  // FP32 using half-source adds, and pack without an FP32 probability fragment.
  template <int Row>
  CUTE_DEVICE static void pack_half_exp_pair(
      float scale, float bias0, float bias1,
      float s00, float s01, float s02, float s03,
      float s10, float s11, float s12, float s13,
      float& sum0, float& sum1, uint32_t& packed) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    asm volatile (
      "{\n"
      ".decl SUM0 v_type=G type=F num_elts=16 alias=<%0,0>\n"
      ".decl SUM1 v_type=G type=F num_elts=16 alias=<%1,0>\n"
      ".decl OUT v_type=G type=UD num_elts=16 alias=<%2,0>\n"
      ".decl QS v_type=G type=F num_elts=16 alias=<%3,0>\n"
      ".decl BIAS0 v_type=G type=F num_elts=16 alias=<%4,0>\n"
      ".decl BIAS1 v_type=G type=F num_elts=16 alias=<%5,0>\n"
      ".decl S0 v_type=G type=F num_elts=16 alias=<%6,0>\n"
      ".decl S1 v_type=G type=F num_elts=16 alias=<%7,0>\n"
      ".decl S2 v_type=G type=F num_elts=16 alias=<%8,0>\n"
      ".decl S3 v_type=G type=F num_elts=16 alias=<%9,0>\n"
      ".decl S4 v_type=G type=F num_elts=16 alias=<%10,0>\n"
      ".decl S5 v_type=G type=F num_elts=16 alias=<%11,0>\n"
      ".decl S6 v_type=G type=F num_elts=16 alias=<%12,0>\n"
      ".decl S7 v_type=G type=F num_elts=16 alias=<%13,0>\n"
      ".decl H0 v_type=G type=HF num_elts=32 align=wordx32\n"
      ".decl U0 v_type=G type=UW num_elts=32 alias=<H0,0>\n"
      ".decl D0 v_type=G type=UD num_elts=16 alias=<H0,0>\n"
      ".decl H1 v_type=G type=HF num_elts=32 align=wordx32\n"
      ".decl U1 v_type=G type=UW num_elts=32 alias=<H1,0>\n"
      ".decl D1 v_type=G type=UD num_elts=16 alias=<H1,0>\n"
      ".decl H2 v_type=G type=HF num_elts=32 align=wordx32\n"
      ".decl U2 v_type=G type=UW num_elts=32 alias=<H2,0>\n"
      ".decl D2 v_type=G type=UD num_elts=16 alias=<H2,0>\n"
      ".decl H3 v_type=G type=HF num_elts=32 align=wordx32\n"
      ".decl U3 v_type=G type=UW num_elts=32 alias=<H3,0>\n"
      ".decl D3 v_type=G type=UD num_elts=16 alias=<H3,0>\n"
      ".decl ARG v_type=G type=F num_elts=128 align=wordx32\n"
      ".decl C0 v_type=G type=UD num_elts=16 align=wordx32\n"
      ".decl C1 v_type=G type=UD num_elts=16 align=wordx32\n"
      "mad (M1,16) " SAGE_HALF_ARG(0) "<1> S0(0,0)<1;1,0> QS(0,0)<0;1,0> BIAS0(0,0)<0;1,0>\n"
      "mov.sat (M1,16) U0(0,0)<1> " SAGE_HALF_ARG(0) "<1;1,0>\n"
      "mad (M1,16) " SAGE_HALF_ARG(1) "<1> S1(0,0)<1;1,0> QS(0,0)<0;1,0> BIAS0(0,0)<0;1,0>\n"
      "mov.sat (M1,16) U0(0,16)<1> " SAGE_HALF_ARG(1) "<1;1,0>\n"
      "mad (M1,16) " SAGE_HALF_ARG(2) "<1> S2(0,0)<1;1,0> QS(0,0)<0;1,0> BIAS0(0,0)<0;1,0>\n"
      "mov.sat (M1,16) U1(0,0)<1> " SAGE_HALF_ARG(2) "<1;1,0>\n"
      "mad (M1,16) " SAGE_HALF_ARG(3) "<1> S3(0,0)<1;1,0> QS(0,0)<0;1,0> BIAS0(0,0)<0;1,0>\n"
      "mov.sat (M1,16) U1(0,16)<1> " SAGE_HALF_ARG(3) "<1;1,0>\n"
      "mad (M1,16) " SAGE_HALF_ARG(4) "<1> S4(0,0)<1;1,0> QS(0,0)<0;1,0> BIAS1(0,0)<0;1,0>\n"
      "mov.sat (M1,16) U2(0,0)<1> " SAGE_HALF_ARG(4) "<1;1,0>\n"
      "mad (M1,16) " SAGE_HALF_ARG(5) "<1> S5(0,0)<1;1,0> QS(0,0)<0;1,0> BIAS1(0,0)<0;1,0>\n"
      "mov.sat (M1,16) U2(0,16)<1> " SAGE_HALF_ARG(5) "<1;1,0>\n"
      "mad (M1,16) " SAGE_HALF_ARG(6) "<1> S6(0,0)<1;1,0> QS(0,0)<0;1,0> BIAS1(0,0)<0;1,0>\n"
      "mov.sat (M1,16) U3(0,0)<1> " SAGE_HALF_ARG(6) "<1;1,0>\n"
      "mad (M1,16) " SAGE_HALF_ARG(7) "<1> S7(0,0)<1;1,0> QS(0,0)<0;1,0> BIAS1(0,0)<0;1,0>\n"
      "mov.sat (M1,16) U3(0,16)<1> " SAGE_HALF_ARG(7) "<1;1,0>\n"
      "mov (M1,16) SUM0(0,0)<1> H0(0,16)<1;1,0>\n"
      "add (M1,16) SUM0(0,0)<1> H0(0,0)<1;1,0> SUM0(0,0)<1;1,0>\n"
      "add (M1,16) SUM0(0,0)<1> H1(0,0)<1;1,0> SUM0(0,0)<1;1,0>\n"
      "add (M1,16) SUM0(0,0)<1> H1(0,16)<1;1,0> SUM0(0,0)<1;1,0>\n"
      "mov (M1,16) SUM1(0,0)<1> H2(0,16)<1;1,0>\n"
      "add (M1,16) SUM1(0,0)<1> H2(0,0)<1;1,0> SUM1(0,0)<1;1,0>\n"
      "add (M1,16) SUM1(0,0)<1> H3(0,0)<1;1,0> SUM1(0,0)<1;1,0>\n"
      "add (M1,16) SUM1(0,0)<1> H3(0,16)<1;1,0> SUM1(0,0)<1;1,0>\n"
      "dnscl.hftoe2m1.mode0.rne (M1,16) C0.0 D0.0 D2.0 %%null.0\n"
      "dnscl.hftoe2m1.mode2.rne (M1,16) C1.0 D1.0 D3.0 %%null.0\n"
      "or (M1,16) OUT(0,0)<1> C0(0,0)<1;1,0> C1(0,0)<1;1,0>\n"
      "}\n"
      : "=rw"(sum0), "=rw"(sum1), "=rw"(packed)
      : "rw"(scale), "rw"(bias0), "rw"(bias1),
        "rw"(s00), "rw"(s01), "rw"(s02), "rw"(s03),
        "rw"(s10), "rw"(s11), "rw"(s12), "rw"(s13));
#else
    CUTE_INVALID_CONTROL_PATH("Half EXP packing requires Intel Xe SYCL");
#endif
  }

  CUTE_DEVICE static void
  pack_mode02_pair(float const& row0_src0, float const& row0_src1,
                   float const& row0_src2, float const& row0_src3,
                   float const& row1_src0, float const& row1_src1,
                   float const& row1_src2, float const& row1_src3,
                   uint32_t& dst
                   ) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    asm (
      "{\n"
      ".decl R0S0_F v_type=G type=F num_elts=16 alias=<%1,0>\n"
      ".decl R0S1_F v_type=G type=F num_elts=16 alias=<%2,0>\n"
      ".decl R0S2_F v_type=G type=F num_elts=16 alias=<%3,0>\n"
      ".decl R0S3_F v_type=G type=F num_elts=16 alias=<%4,0>\n"
      ".decl R1S0_F v_type=G type=F num_elts=16 alias=<%5,0>\n"
      ".decl R1S1_F v_type=G type=F num_elts=16 alias=<%6,0>\n"
      ".decl R1S2_F v_type=G type=F num_elts=16 alias=<%7,0>\n"
      ".decl R1S3_F v_type=G type=F num_elts=16 alias=<%8,0>\n"
      ".decl OUT_UD v_type=G type=UD num_elts=16 alias=<%0,0>\n"
      ".decl PACK_HF v_type=G type=HF num_elts=128 align=wordx64\n"
      ".decl A0_HF v_type=G type=HF num_elts=32 alias=<PACK_HF,0>\n"
      ".decl A1_HF v_type=G type=HF num_elts=32 alias=<PACK_HF,64>\n"
      ".decl B0_HF v_type=G type=HF num_elts=32 alias=<PACK_HF,128>\n"
      ".decl B1_HF v_type=G type=HF num_elts=32 alias=<PACK_HF,192>\n"
      ".decl A0_UD v_type=G type=UD num_elts=16 alias=<A0_HF,0>\n"
      ".decl A1_UD v_type=G type=UD num_elts=16 alias=<A1_HF,0>\n"
      ".decl B0_UD v_type=G type=UD num_elts=16 alias=<B0_HF,0>\n"
      ".decl B1_UD v_type=G type=UD num_elts=16 alias=<B1_HF,0>\n"
      ".decl CVT0_UD v_type=G type=UD num_elts=16 align=wordx32\n"
      ".decl CVT1_UD v_type=G type=UD num_elts=16 align=wordx32\n"
      ".decl R0S0_W v_type=G type=UW num_elts=32 alias=<%1,0>\n"
      ".decl R0S1_W v_type=G type=UW num_elts=32 alias=<%2,0>\n"
      ".decl R0S2_W v_type=G type=UW num_elts=32 alias=<%3,0>\n"
      ".decl R0S3_W v_type=G type=UW num_elts=32 alias=<%4,0>\n"
      ".decl R1S0_W v_type=G type=UW num_elts=32 alias=<%5,0>\n"
      ".decl R1S1_W v_type=G type=UW num_elts=32 alias=<%6,0>\n"
      ".decl R1S2_W v_type=G type=UW num_elts=32 alias=<%7,0>\n"
      ".decl R1S3_W v_type=G type=UW num_elts=32 alias=<%8,0>\n"
      ".decl A0_W v_type=G type=UW num_elts=32 alias=<A0_HF,0>\n"
      ".decl A1_W v_type=G type=UW num_elts=32 alias=<A1_HF,0>\n"
      ".decl B0_W v_type=G type=UW num_elts=32 alias=<B0_HF,0>\n"
      ".decl B1_W v_type=G type=UW num_elts=32 alias=<B1_HF,0>\n"
      "mov (M1,16) A0_W(0,0)<1> R0S0_W(0,1)<2;1,0>\n"
      "mov (M1,16) A0_W(0,16)<1> R0S1_W(0,1)<2;1,0>\n"
      "mov (M1,16) B0_W(0,0)<1> R0S2_W(0,1)<2;1,0>\n"
      "mov (M1,16) B0_W(0,16)<1> R0S3_W(0,1)<2;1,0>\n"
      "mov (M1,16) A1_W(0,0)<1> R1S0_W(0,1)<2;1,0>\n"
      "mov (M1,16) A1_W(0,16)<1> R1S1_W(0,1)<2;1,0>\n"
      "mov (M1,16) B1_W(0,0)<1> R1S2_W(0,1)<2;1,0>\n"
      "mov (M1,16) B1_W(0,16)<1> R1S3_W(0,1)<2;1,0>\n"
      "dnscl.bftoe2m1.mode0.rne (M1,16) CVT0_UD.0 A0_UD.0 A1_UD.0 %%null.0\n"
      "dnscl.bftoe2m1.mode2.rne (M1,16) CVT1_UD.0 B0_UD.0 B1_UD.0 %%null.0\n"
      "or (M1, 16) OUT_UD(0,0)<1> CVT0_UD(0,0)<1;1,0> CVT1_UD(0,0)<1;1,0>\n"
      "}\n"
      : "=rw"(dst)
      : "rw"(row0_src0), "rw"(row0_src1),
        "rw"(row0_src2), "rw"(row0_src3),
        "rw"(row1_src0), "rw"(row1_src1),
        "rw"(row1_src2), "rw"(row1_src3)
    );
#else
    CUTE_INVALID_CONTROL_PATH(
        "PackedE2M1PReorder requires Intel Xe SYCL device target");
#endif
  }

  CUTE_DEVICE static void
  pack_mode02_pair_scaled(float const& row0_src0, float const& row0_src1,
                          float const& row0_src2, float const& row0_src3,
                          float const& row1_src0, float const& row1_src1,
                          float const& row1_src2, float const& row1_src3,
                          float const& row0_scale, float const& row1_scale,
                          uint32_t& dst) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    asm (
      "{\n"
      ".decl R0S0_F v_type=G type=F num_elts=16 alias=<%1,0>\n"
      ".decl R0S1_F v_type=G type=F num_elts=16 alias=<%2,0>\n"
      ".decl R0S2_F v_type=G type=F num_elts=16 alias=<%3,0>\n"
      ".decl R0S3_F v_type=G type=F num_elts=16 alias=<%4,0>\n"
      ".decl R1S0_F v_type=G type=F num_elts=16 alias=<%5,0>\n"
      ".decl R1S1_F v_type=G type=F num_elts=16 alias=<%6,0>\n"
      ".decl R1S2_F v_type=G type=F num_elts=16 alias=<%7,0>\n"
      ".decl R1S3_F v_type=G type=F num_elts=16 alias=<%8,0>\n"
      ".decl R0_SCALE_F v_type=G type=F num_elts=16 alias=<%9,0>\n"
      ".decl R1_SCALE_F v_type=G type=F num_elts=16 alias=<%10,0>\n"
      ".decl OUT_UD v_type=G type=UD num_elts=16 alias=<%0,0>\n"
      ".decl A0_HF v_type=G type=HF num_elts=32 align=wordx32\n"
      ".decl A1_HF v_type=G type=HF num_elts=32 align=wordx32\n"
      ".decl B0_HF v_type=G type=HF num_elts=32 align=wordx32\n"
      ".decl B1_HF v_type=G type=HF num_elts=32 align=wordx32\n"
      ".decl A0_UD v_type=G type=UD num_elts=16 alias=<A0_HF,0>\n"
      ".decl A1_UD v_type=G type=UD num_elts=16 alias=<A1_HF,0>\n"
      ".decl B0_UD v_type=G type=UD num_elts=16 alias=<B0_HF,0>\n"
      ".decl B1_UD v_type=G type=UD num_elts=16 alias=<B1_HF,0>\n"
      ".decl CVT0_UD v_type=G type=UD num_elts=16 align=wordx32\n"
      ".decl CVT1_UD v_type=G type=UD num_elts=16 align=wordx32\n"
      "mul (M1, 16) A0_HF(0,0)<1> R0S0_F(0,0)<1;1,0> R0_SCALE_F(0,0)<1;1,0>\n"
      "mul (M1, 16) A0_HF(0,16)<1> R0S1_F(0,0)<1;1,0> R0_SCALE_F(0,0)<1;1,0>\n"
      "mul (M1, 16) B0_HF(0,0)<1> R0S2_F(0,0)<1;1,0> R0_SCALE_F(0,0)<1;1,0>\n"
      "mul (M1, 16) B0_HF(0,16)<1> R0S3_F(0,0)<1;1,0> R0_SCALE_F(0,0)<1;1,0>\n"
      "mul (M1, 16) A1_HF(0,0)<1> R1S0_F(0,0)<1;1,0> R1_SCALE_F(0,0)<1;1,0>\n"
      "mul (M1, 16) A1_HF(0,16)<1> R1S1_F(0,0)<1;1,0> R1_SCALE_F(0,0)<1;1,0>\n"
      "mul (M1, 16) B1_HF(0,0)<1> R1S2_F(0,0)<1;1,0> R1_SCALE_F(0,0)<1;1,0>\n"
      "mul (M1, 16) B1_HF(0,16)<1> R1S3_F(0,0)<1;1,0> R1_SCALE_F(0,0)<1;1,0>\n"
      "dnscl.hftoe2m1.mode0.rne (M1, 16) CVT0_UD.0 A0_UD.0 A1_UD.0 %%null.0\n"
      "dnscl.hftoe2m1.mode2.rne (M1, 16) CVT1_UD.0 B0_UD.0 B1_UD.0 %%null.0\n"
      "or (M1, 16) OUT_UD(0,0)<1> CVT0_UD(0,0)<1;1,0> CVT1_UD(0,0)<1;1,0>\n"
      "}\n"
      : "=rw"(dst)
      : "rw"(row0_src0), "rw"(row0_src1),
        "rw"(row0_src2), "rw"(row0_src3),
        "rw"(row1_src0), "rw"(row1_src1),
        "rw"(row1_src2), "rw"(row1_src3),
        "rw"(row0_scale), "rw"(row1_scale)
    );
#else
    CUTE_INVALID_CONTROL_PATH(
        "PackedE2M1PReorder requires Intel Xe SYCL device target");
#endif
  }

  template <class Dst>
  CUTE_DEVICE static void
  pack_planar_pair(float const& row0_src0, float const& row0_src1,
                   float const& row0_src2, float const& row0_src3,
                   float const& row1_src0, float const& row1_src1,
                   float const& row1_src2, float const& row1_src3,
                   Dst& dst) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    static_assert(sizeof(Dst) == 4);
    asm (
      "{\n"
      ".decl R0S0_F v_type=G type=F num_elts=16 alias=<%1,0>\n"
      ".decl R0S1_F v_type=G type=F num_elts=16 alias=<%2,0>\n"
      ".decl R0S2_F v_type=G type=F num_elts=16 alias=<%3,0>\n"
      ".decl R0S3_F v_type=G type=F num_elts=16 alias=<%4,0>\n"
      ".decl R1S0_F v_type=G type=F num_elts=16 alias=<%5,0>\n"
      ".decl R1S1_F v_type=G type=F num_elts=16 alias=<%6,0>\n"
      ".decl R1S2_F v_type=G type=F num_elts=16 alias=<%7,0>\n"
      ".decl R1S3_F v_type=G type=F num_elts=16 alias=<%8,0>\n"
      ".decl OUT_UB v_type=G type=UB num_elts=64 alias=<%0,0>\n"
      ".decl R0A_HF v_type=G type=HF num_elts=32 align=wordx32\n"
      ".decl R0B_HF v_type=G type=HF num_elts=32 align=wordx32\n"
      ".decl R1A_HF v_type=G type=HF num_elts=32 align=wordx32\n"
      ".decl R1B_HF v_type=G type=HF num_elts=32 align=wordx32\n"
      ".decl R0A_UD v_type=G type=UD num_elts=16 alias=<R0A_HF,0>\n"
      ".decl R0B_UD v_type=G type=UD num_elts=16 alias=<R0B_HF,0>\n"
      ".decl R1A_UD v_type=G type=UD num_elts=16 alias=<R1A_HF,0>\n"
      ".decl R1B_UD v_type=G type=UD num_elts=16 alias=<R1B_HF,0>\n"
      ".decl CVT0_UD v_type=G type=UD num_elts=16 align=wordx32\n"
      ".decl CVT1_UD v_type=G type=UD num_elts=16 align=wordx32\n"
      ".decl CVT0_UB v_type=G type=UB num_elts=64 alias=<CVT0_UD,0>\n"
      ".decl CVT1_UB v_type=G type=UB num_elts=64 alias=<CVT1_UD,0>\n"
      "mov (M1, 16) R0A_HF(0,0)<1> R0S0_F(0,0)<1;1,0>\n"
      "mov (M1, 16) R0A_HF(0,16)<1> R0S1_F(0,0)<1;1,0>\n"
      "mov (M1, 16) R0B_HF(0,0)<1> R0S2_F(0,0)<1;1,0>\n"
      "mov (M1, 16) R0B_HF(0,16)<1> R0S3_F(0,0)<1;1,0>\n"
      "mov (M1, 16) R1A_HF(0,0)<1> R1S0_F(0,0)<1;1,0>\n"
      "mov (M1, 16) R1A_HF(0,16)<1> R1S1_F(0,0)<1;1,0>\n"
      "mov (M1, 16) R1B_HF(0,0)<1> R1S2_F(0,0)<1;1,0>\n"
      "mov (M1, 16) R1B_HF(0,16)<1> R1S3_F(0,0)<1;1,0>\n"
      "dnscl.hftoe2m1.mode0.rne (M1, 16) CVT0_UD.0 R0A_UD.0 R0B_UD.0 %%null.0\n"
      "dnscl.hftoe2m1.mode0.rne (M1, 16) CVT1_UD.0 R1A_UD.0 R1B_UD.0 %%null.0\n"
      "mov (M1, 32) OUT_UB(0,0)<1> CVT0_UB(0,0)<2;16,4>\n"
      "mov (M1, 32) OUT_UB(0,32)<1> CVT1_UB(0,0)<2;16,4>\n"
      "}\n"
      : "=rw"(dst)
      : "rw"(row0_src0), "rw"(row0_src1),
        "rw"(row0_src2), "rw"(row0_src3),
        "rw"(row1_src0), "rw"(row1_src1),
        "rw"(row1_src2), "rw"(row1_src3)
    );
#else
    CUTE_INVALID_CONTROL_PATH(
        "PackedE2M1PReorder requires Intel Xe SYCL device target");
#endif
  }

  CUTE_DEVICE static void
  pack_fragment(cute::intel::vector_t<float, 16> const& src0,
                cute::intel::vector_t<float, 16> const& src1,
                cute::intel::vector_t<float, 16> const& src2,
                cute::intel::vector_t<float, 16> const& src3,
                cute::intel::uchar32& dst) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    asm (
      "{\n"
      ".decl IN0_F v_type=G type=F num_elts=256 alias=<%1,0>\n"
      ".decl IN1_F v_type=G type=F num_elts=256 alias=<%2,0>\n"
      ".decl IN2_F v_type=G type=F num_elts=256 alias=<%3,0>\n"
      ".decl IN3_F v_type=G type=F num_elts=256 alias=<%4,0>\n"
      ".decl OUT_UB v_type=G type=UB num_elts=512 alias=<%0,0>\n"
      ".decl TMP0_HF v_type=G type=HF num_elts=16 align=wordx32\n"
      ".decl TMP1_HF v_type=G type=HF num_elts=16 align=wordx32\n"
      ".decl TMP2_HF v_type=G type=HF num_elts=16 align=wordx32\n"
      ".decl TMP3_HF v_type=G type=HF num_elts=16 align=wordx32\n"
      ".decl TMP0_UD v_type=G type=UD num_elts=8 alias=<TMP0_HF,0>\n"
      ".decl TMP1_UD v_type=G type=UD num_elts=8 alias=<TMP1_HF,0>\n"
      ".decl TMP2_UD v_type=G type=UD num_elts=8 alias=<TMP2_HF,0>\n"
      ".decl TMP3_UD v_type=G type=UD num_elts=8 alias=<TMP3_HF,0>\n"
      ".decl CVT0_UD v_type=G type=UD num_elts=8 align=wordx32\n"
      ".decl CVT1_UD v_type=G type=UD num_elts=8 align=wordx32\n"
      ".decl CVT0_UB v_type=G type=UB num_elts=32 alias=<CVT0_UD,0>\n"
      ".decl CVT1_UB v_type=G type=UB num_elts=32 alias=<CVT1_UD,0>\n"
      ".decl PACK0_UB v_type=G type=UB num_elts=16 align=wordx32\n"
      ".decl PACK1_UB v_type=G type=UB num_elts=16 align=wordx32\n"
      SAGE_V3_PACK_P_ROW(0, 0)
      SAGE_V3_PACK_P_ROW(16, 32)
      SAGE_V3_PACK_P_ROW(32, 64)
      SAGE_V3_PACK_P_ROW(48, 96)
      SAGE_V3_PACK_P_ROW(64, 128)
      SAGE_V3_PACK_P_ROW(80, 160)
      SAGE_V3_PACK_P_ROW(96, 192)
      SAGE_V3_PACK_P_ROW(112, 224)
      SAGE_V3_PACK_P_ROW(128, 256)
      SAGE_V3_PACK_P_ROW(144, 288)
      SAGE_V3_PACK_P_ROW(160, 320)
      SAGE_V3_PACK_P_ROW(176, 352)
      SAGE_V3_PACK_P_ROW(192, 384)
      SAGE_V3_PACK_P_ROW(208, 416)
      SAGE_V3_PACK_P_ROW(224, 448)
      SAGE_V3_PACK_P_ROW(240, 480)
      "}\n"
      : "=rw"(dst)
      : "rw"(src0), "rw"(src1), "rw"(src2), "rw"(src3)
    );
#else
    CUTE_INVALID_CONTROL_PATH(
        "PackedE2M1PReorder requires Intel Xe SYCL device target");
#endif
  }
};

// Fixed-geometry bridge between QK's FP32 C fragment and PV's E2M1 BDPAS-A
// fragment for a SIMD16 subgroup with 16 rows and 64 K elements.
//
// QK C ownership, lane L: K={L,L+16,L+32,L+48}, all 16 P rows.
// PV A ownership, lane L: K={2L,2L+1,32+2L,33+2L}, all 16 P rows.
struct PAccumulatorToBdpaSA {
  static constexpr int kSubgroupSize = 16;
  static constexpr int kRows = 16;
  static constexpr int kK = 64;
  static constexpr int kValuesPerLane = kRows * 4;
  static constexpr int kKBlock = 32;

  // The Nseq=128 tile has the same 16 P rows per SIMD16 subgroup, but two
  // adjacent D64 sequence panels.  QK-C therefore exposes eight striped
  // values per lane and PV-A owns eight consecutive pair positions per row.
  static constexpr int kWideK = 128;
  static constexpr int kWideValuesPerLane = kRows * 8;


  template <int Half, class SrcFragment, class DstFragment, class Gate>
  CUTE_DEVICE static void xe_inline_packed_half(SrcFragment const& src,
                                                DstFragment& dst,
                                                Gate const& schedule_gate) {
    static_checks<SrcFragment, DstFragment>();
    static_assert(Half == 0 || Half == 1);
    auto* packed_dst = cute::recast_ptr<uint32_t>(dst.data());
    constexpr int RowBegin = Half * (kRows / 2);
    constexpr int RowEnd = RowBegin + kRows / 2;
    CUTLASS_PRAGMA_UNROLL
    for (int row = RowBegin; row < RowEnd; row += 2) {
      PackedE2M1PReorder::pack_mode02_pair(
          src(row), src(kRows + row),
          src(2 * kRows + row), src(3 * kRows + row),
          src(row + 1), src(kRows + row + 1),
          src(2 * kRows + row + 1), src(3 * kRows + row + 1),
          packed_dst[row / 2], schedule_gate);
    }
  }

  template <int RowPair, class SrcFragment, class DstFragment, class Gate>
  CUTE_DEVICE static void xe_inline_packed_row_pair(
      SrcFragment const& src, DstFragment& dst, Gate const& schedule_gate) {
    static_checks<SrcFragment, DstFragment>();
    static_assert(RowPair >= 0 && RowPair < kRows / 2);
    auto* packed_dst = cute::recast_ptr<uint32_t>(dst.data());
    constexpr int Row = 2 * RowPair;
    PackedE2M1PReorder::pack_mode02_pair(
        src(Row), src(kRows + Row),
        src(2 * kRows + Row), src(3 * kRows + Row),
        src(Row + 1), src(kRows + Row + 1),
        src(2 * kRows + Row + 1), src(3 * kRows + Row + 1),
        packed_dst[RowPair], schedule_gate);
  }

  template <int RowPair, class SrcFragment, class DstFragment>
  CUTE_DEVICE static void xe_inline_packed_row_pair_nogate(
      SrcFragment const& src, DstFragment& dst) {
    static_checks<SrcFragment, DstFragment>();
    static_assert(RowPair >= 0 && RowPair < kRows / 2);
    auto* packed_dst = cute::recast_ptr<uint32_t>(dst.data());
    constexpr int Row = 2 * RowPair;
    PackedE2M1PReorder::pack_mode02_pair(
        src(Row), src(kRows + Row),
        src(2 * kRows + Row), src(3 * kRows + Row),
        src(Row + 1), src(kRows + Row + 1),
        src(2 * kRows + Row + 1), src(3 * kRows + Row + 1),
        packed_dst[RowPair]);
  }

  template <int RowPair, class SrcFragment, class DstFragment>
  CUTE_DEVICE static void xe_inline_packed_row_pair_scaled_nogate(
      SrcFragment const& src, DstFragment& dst,
      float const& row0_scale, float const& row1_scale) {
    static_checks<SrcFragment, DstFragment>();
    static_assert(RowPair >= 0 && RowPair < kRows / 2);
    auto* packed_dst = cute::recast_ptr<uint32_t>(dst.data());
    constexpr int Row = 2 * RowPair;
    PackedE2M1PReorder::pack_mode02_pair_scaled(
        src(Row), src(kRows + Row),
        src(2 * kRows + Row), src(3 * kRows + Row),
        src(Row + 1), src(kRows + Row + 1),
        src(2 * kRows + Row + 1), src(3 * kRows + Row + 1),
        row0_scale, row1_scale, packed_dst[RowPair]);
  }


  template <class SrcFragment, class DstFragment>
  CUTE_DEVICE static void xe_inline_packed(SrcFragment const& src,
                                           DstFragment& dst) {
    static_checks<SrcFragment, DstFragment>();
    auto* packed_dst = cute::recast_ptr<uint16_t>(dst.data());
    CUTLASS_PRAGMA_UNROLL
    for (int row = 0; row < kRows; ++row) {
      PackedE2M1PReorder::pack(
          src(row), src(kRows + row),
          src(2 * kRows + row), src(3 * kRows + row),
          packed_dst[row]);
    }
  }

  template <class SrcFragment, class DstFragment>
  CUTE_DEVICE static void reference(sycl::sub_group sg,
                                    SrcFragment const& src,
                                    DstFragment& dst) {
    static_checks<SrcFragment, DstFragment>();
    int const lane = sg.get_local_id();

    // Every lane executes the same logical (K,row) collective sequence;
    // destination writes alone are lane-dependent.
    // QK C and PV A are subgroup fragments: their first tv coordinate is the
    // logical row, while the second coordinate represents the sequence axis.
    // Compare coordinates structurally rather than relying on a particular
    // nesting/tuple shape of a wider trait.
    CUTLASS_PRAGMA_UNROLL
    for (int k = 0; k < kK; ++k) {
      int const src_lane = k % kSubgroupSize;
      int const src_k_block = k / kSubgroupSize;
      int const lane_k0 = 2 * lane;
      int const lane_k1 = lane_k0 + 1;
      int const dst_slot = k == lane_k0 ? 0
                         : k == lane_k1 ? 1
                         : k == lane_k0 + kKBlock ? 2
                         : k == lane_k1 + kKBlock ? 3 : -1;
      CUTLASS_PRAGMA_UNROLL
      for (int row = 0; row < kRows; ++row) {
        float const p = sycl::group_broadcast(
            sg, static_cast<float>(src(src_k_block * kRows + row)), src_lane);
        if (dst_slot >= 0) {
          dst(row * 4 + dst_slot) = typename DstFragment::element_type(p);
        }
      }
    }
  }

  template <class SrcFragment, class DstFragment>
  CUTE_DEVICE static void xe_optimized(sycl::sub_group sg,
                                       SrcFragment const& src,
                                       DstFragment& dst) {
    static_checks<SrcFragment, DstFragment>();
    int const lane = sg.get_local_id();

    int const src_lane0 = 2 * (lane % (kSubgroupSize / 2));
    int const src_lane1 = src_lane0 + 1;

    // Build PV's BDPAS-A logical register order from QK C's striped
    // ownership. The source register index is uniform for the collective;
    // only the source lane changes with destination lane.
    CUTLASS_PRAGMA_UNROLL
    for (int row = 0; row < kRows; ++row) {
      float const k0_lo = sycl::select_from_group(sg, src(row), src_lane0);
      float const k1_lo = sycl::select_from_group(sg, src(row), src_lane1);
      float const k0_hi = sycl::select_from_group(sg, src(kRows + row), src_lane0);
      float const k1_hi = sycl::select_from_group(sg, src(kRows + row), src_lane1);
      float const k32_lo = sycl::select_from_group(sg, src(2 * kRows + row), src_lane0);
      float const k33_lo = sycl::select_from_group(sg, src(2 * kRows + row), src_lane1);
      float const k32_hi = sycl::select_from_group(sg, src(3 * kRows + row), src_lane0);
      float const k33_hi = sycl::select_from_group(sg, src(3 * kRows + row), src_lane1);
      if (lane < kSubgroupSize / 2) {
        dst(row * 4 + 0) = typename DstFragment::element_type(k0_lo);
        dst(row * 4 + 1) = typename DstFragment::element_type(k1_lo);
        dst(row * 4 + 2) = typename DstFragment::element_type(k32_lo);
        dst(row * 4 + 3) = typename DstFragment::element_type(k33_lo);
      } else {
        dst(row * 4 + 0) = typename DstFragment::element_type(k0_hi);
        dst(row * 4 + 1) = typename DstFragment::element_type(k1_hi);
        dst(row * 4 + 2) = typename DstFragment::element_type(k32_hi);
        dst(row * 4 + 3) = typename DstFragment::element_type(k33_hi);
      }
    }
  }

  // Native packed adapter. `UU_Universal` consumes one float2 per lane and
  // collectively produces 16 packed bytes.  Its output distribution is not
  // lane-local: for source lane L, x0 is in lane L/2 and x1 is in lane
  // 8+L/2, in low/high nibble selected by L%2. Reassemble those two nibbles
  // into the byte owned by the PV BDPAS-A fragment. This keeps conversion
  // native while making the collective output ABI explicit.
  template <class SrcFragment, class DstFragment>
  CUTE_DEVICE static void xe_native_packed(sycl::sub_group sg,
                                           SrcFragment const& src,
                                           DstFragment& dst,
                                           uint8_t* native_capture = nullptr) {
    static_checks<SrcFragment, DstFragment>();
    int const lane = sg.get_local_id();
    int const src_lane0 = 2 * (lane % (kSubgroupSize / 2));
    int const src_lane1 = src_lane0 + 1;

    // Process one logical row at a time.  This retains the 8 required
    // source-transpose selects but avoids a 64-FP32 staging array and keeps
    // only two native conversion results live per output byte.
    CUTLASS_PRAGMA_UNROLL
    for (int row = 0; row < kRows; ++row) {
      float const k0_lo = sycl::select_from_group(sg, src(row), src_lane0);
      float const k1_lo = sycl::select_from_group(sg, src(row), src_lane1);
      float const k0_hi = sycl::select_from_group(sg, src(kRows + row), src_lane0);
      float const k1_hi = sycl::select_from_group(sg, src(kRows + row), src_lane1);
      float const k32_lo = sycl::select_from_group(sg, src(2 * kRows + row), src_lane0);
      float const k33_lo = sycl::select_from_group(sg, src(2 * kRows + row), src_lane1);
      float const k32_hi = sycl::select_from_group(sg, src(3 * kRows + row), src_lane0);
      float const k33_hi = sycl::select_from_group(sg, src(3 * kRows + row), src_lane1);
      bool const low_half = lane < kSubgroupSize / 2;
      float const p0 = low_half ? k0_lo : k0_hi;
      float const p1 = low_half ? k1_lo : k1_hi;
      float const p2 = low_half ? k32_lo : k32_hi;
      float const p3 = low_half ? k33_lo : k33_hi;
      // Arrange the atom's collective input in its native output order:
      // x lanes 0..15 form output bytes 0..7 and y lanes 0..15 form output
      // bytes 8..15.  This moves the required output permutation before
      // conversion, so no select reads a dnscl result.
      int const pair_lane = lane / 2;
      float const p0_lo = sycl::select_from_group(sg, p0, pair_lane);
      float const p1_lo = sycl::select_from_group(sg, p1, pair_lane);
      float const p0_hi = sycl::select_from_group(sg, p0, 8 + pair_lane);
      float const p1_hi = sycl::select_from_group(sg, p1, 8 + pair_lane);
      cute::intel::float2 native_src0{(lane & 1) ? p1_lo : p0_lo,
                                      (lane & 1) ? p1_hi : p0_hi};
      cute::intel::vector_t<uint8_t, 1> native_dst0;
      cute::Xe_Reorder<cute::ReorderKind::UU_Universal, float,
                       cutlass::float_e2m1_t>::reorder(native_src0, native_dst0);
      cute::recast_ptr<uint8_t>(dst.data())[row * 2] = native_dst0[0];
      if (native_capture != nullptr)
        native_capture[lane * (kValuesPerLane / 2) + 2 * row] = native_dst0[0];

      float const p2_lo = sycl::select_from_group(sg, p2, pair_lane);
      float const p3_lo = sycl::select_from_group(sg, p3, pair_lane);
      float const p2_hi = sycl::select_from_group(sg, p2, 8 + pair_lane);
      float const p3_hi = sycl::select_from_group(sg, p3, 8 + pair_lane);
      cute::intel::float2 native_src1{(lane & 1) ? p3_lo : p2_lo,
                                      (lane & 1) ? p3_hi : p2_hi};
      cute::intel::vector_t<uint8_t, 1> native_dst1;
      cute::Xe_Reorder<cute::ReorderKind::UU_Universal, float,
                       cutlass::float_e2m1_t>::reorder(native_src1, native_dst1);
      cute::recast_ptr<uint8_t>(dst.data())[row * 2 + 1] = native_dst1[0];
      if (native_capture != nullptr)
        native_capture[lane * (kValuesPerLane / 2) + 2 * row + 1] = native_dst1[0];
    }
  }


  // One half of the Nseq=128 bridge. The wide PV-A fragment is physically
  // two contiguous 64-value fragments, so each half uses the exact proven
  // N64 source exchange, dnscl conversion, and two-byte-per-row placement.
  template <int Half, class SrcFragment, class DstFragment>
  CUTE_DEVICE static void xe_native_packed_wide_half(
      sycl::sub_group sg, SrcFragment const& src, DstFragment& dst) {
    static_assert(Half == 0 || Half == 1);
    constexpr int SrcBase = Half * kValuesPerLane;
    constexpr int DstByteBase = Half * (kValuesPerLane / 2);
    int const lane = sg.get_local_id();
    int const src_lane0 = 2 * (lane % (kSubgroupSize / 2));
    int const src_lane1 = src_lane0 + 1;

    CUTLASS_PRAGMA_UNROLL
    for (int row = 0; row < kRows; ++row) {
      float const k0_lo = sycl::select_from_group(
          sg, src(SrcBase + row), src_lane0);
      float const k1_lo = sycl::select_from_group(
          sg, src(SrcBase + row), src_lane1);
      float const k0_hi = sycl::select_from_group(
          sg, src(SrcBase + kRows + row), src_lane0);
      float const k1_hi = sycl::select_from_group(
          sg, src(SrcBase + kRows + row), src_lane1);
      float const k32_lo = sycl::select_from_group(
          sg, src(SrcBase + 2 * kRows + row), src_lane0);
      float const k33_lo = sycl::select_from_group(
          sg, src(SrcBase + 2 * kRows + row), src_lane1);
      float const k32_hi = sycl::select_from_group(
          sg, src(SrcBase + 3 * kRows + row), src_lane0);
      float const k33_hi = sycl::select_from_group(
          sg, src(SrcBase + 3 * kRows + row), src_lane1);
      bool const low_half = lane < kSubgroupSize / 2;
      float const p0 = low_half ? k0_lo : k0_hi;
      float const p1 = low_half ? k1_lo : k1_hi;
      float const p2 = low_half ? k32_lo : k32_hi;
      float const p3 = low_half ? k33_lo : k33_hi;
      int const pair_lane = lane / 2;

      float const p0_lo = sycl::select_from_group(sg, p0, pair_lane);
      float const p1_lo = sycl::select_from_group(sg, p1, pair_lane);
      float const p0_hi =
          sycl::select_from_group(sg, p0, 8 + pair_lane);
      float const p1_hi =
          sycl::select_from_group(sg, p1, 8 + pair_lane);
      cute::intel::float2 native_src0{
          (lane & 1) ? p1_lo : p0_lo,
          (lane & 1) ? p1_hi : p0_hi};
      cute::intel::vector_t<uint8_t, 1> native_dst0;
      cute::Xe_Reorder<cute::ReorderKind::UU_Universal, float,
                       cutlass::float_e2m1_t>::reorder(
          native_src0, native_dst0);
      cute::recast_ptr<uint8_t>(dst.data())[
          DstByteBase + 2 * row] = native_dst0[0];

      float const p2_lo = sycl::select_from_group(sg, p2, pair_lane);
      float const p3_lo = sycl::select_from_group(sg, p3, pair_lane);
      float const p2_hi =
          sycl::select_from_group(sg, p2, 8 + pair_lane);
      float const p3_hi =
          sycl::select_from_group(sg, p3, 8 + pair_lane);
      cute::intel::float2 native_src1{
          (lane & 1) ? p3_lo : p2_lo,
          (lane & 1) ? p3_hi : p2_hi};
      cute::intel::vector_t<uint8_t, 1> native_dst1;
      cute::Xe_Reorder<cute::ReorderKind::UU_Universal, float,
                       cutlass::float_e2m1_t>::reorder(
          native_src1, native_dst1);
      cute::recast_ptr<uint8_t>(dst.data())[
          DstByteBase + 2 * row + 1] = native_dst1[0];
    }
  }

  // Native-packed counterpart for the Nseq=128 ABI. No FP32 staging array,
  // coordinate search, or global/private materialization is introduced.
  template <class SrcFragment, class DstFragment>
  CUTE_DEVICE static void xe_native_packed_wide(sycl::sub_group sg,
                                                SrcFragment const& src,
                                                DstFragment& dst) {
    static_checks_wide<SrcFragment, DstFragment>();
    xe_native_packed_wide_half<0>(sg, src, dst);
    xe_native_packed_wide_half<1>(sg, src, dst);
  }


  // Structural oracle for the wide ABI. It translates through authoritative
  // fragment coordinates, rather than a guessed panel/physical-byte order.
  // This is not a performance path: it is the correctness control for a new
  // collective ABI and must remain valid while packed variants are derived.
  template <class SrcFragment, class DstFragment>
  CUTE_DEVICE static void reference_wide(sycl::sub_group sg,
                                         SrcFragment const& src,
                                         DstFragment& dst) {
    static_checks_wide<SrcFragment, DstFragment>();
    int const lane = sg.get_local_id();
    // For every logical K coordinate, all lanes execute one uniform-source
    // broadcast.  The destination coordinate, not an assumed local offset,
    // decides ownership.  This is intentionally expensive but valid for the
    // wide ABI correctness control.
    CUTLASS_PRAGMA_UNROLL
    for (int k = 0; k < kWideK; ++k) {
      int const src_lane = k % kSubgroupSize;
      int const src_stripe = k / kSubgroupSize;
      CUTLASS_PRAGMA_UNROLL
      for (int row = 0; row < kRows; ++row) {
        float const value = sycl::group_broadcast(
            sg, static_cast<float>(src(src_stripe * kRows + row)), src_lane);
        CUTLASS_PRAGMA_UNROLL
        for (int dst_i = 0; dst_i < kWideValuesPerLane; ++dst_i) {
          auto const dst_coord = dst.tv_layout()(lane, dst_i);
          if (int(get<0>(dst_coord)) == row && int(get<1>(dst_coord)) == k)
            dst(dst_i) = typename DstFragment::element_type(value);
        }
      }
    }
  }

  template <class SrcFragment, class DstFragment>
  CUTE_DEVICE static void run(sycl::sub_group sg,
                              SrcFragment const& src,
                              DstFragment& dst) {
    constexpr int kSrcValues = decltype(SrcFragment{}.size())::value;
    if constexpr (kSrcValues == kWideValuesPerLane) {
      // The widened ABI is only enabled with the native path.  The previous
      // coordinate-search implementation was diagnostic-only and incurred
      // prohibitive register pressure and run time.
#if MXFP4_P_REORDER_REFERENCE
      reference_wide(sg, src, dst);
#else
      xe_native_packed_wide(sg, src, dst);
#endif
    } else {
#if MXFP4_P_REORDER_REFERENCE
      reference(sg, src, dst);
#elif MXFP4_P_REORDER_NATIVE_PACKED
      xe_native_packed(sg, src, dst);
#else
      xe_optimized(sg, src, dst);
#endif
    }
  }

 private:


  template <class SrcFragment, class DstFragment>
  CUTE_HOST_DEVICE static constexpr void static_checks() {
    static_assert(cute::intel::sg_size == kSubgroupSize,
                  "PAccumulatorToBdpaSA is defined only for SIMD16");
    static_assert(decltype(SrcFragment{}.size())::value == kValuesPerLane,
                  "PAccumulatorToBdpaSA requires the proven 64-value QK-C ABI; derive a new P bridge before using Nseq=128");
    static_assert(decltype(DstFragment{}.size())::value == kValuesPerLane,
                  "PAccumulatorToBdpaSA requires the proven 64-value PV-A ABI; derive a new P bridge before using Nseq=128");
    static_assert(std::is_same_v<typename SrcFragment::element_type, float>,
                  "PAccumulatorToBdpaSA source must be the FP32 QK accumulator fragment");
    static_assert(std::is_same_v<typename DstFragment::element_type, cutlass::float_e2m1_t>,
                  "PAccumulatorToBdpaSA destination must be the E2M1 PV BDPAS-A fragment");
  }

  template <class SrcFragment, class DstFragment>
  CUTE_HOST_DEVICE static constexpr void static_checks_wide() {
    static_assert(cute::intel::sg_size == kSubgroupSize,
                  "PAccumulatorToBdpaSA is defined only for SIMD16");
    static_assert(decltype(SrcFragment{}.size())::value == kWideValuesPerLane,
                  "Nseq=128 requires the 128-value QK-C ABI");
    static_assert(decltype(DstFragment{}.size())::value == kWideValuesPerLane,
                  "Nseq=128 requires the 128-value PV-A ABI");
    static_assert(std::is_same_v<typename SrcFragment::element_type, float>,
                  "PAccumulatorToBdpaSA source must be FP32");
    static_assert(std::is_same_v<typename DstFragment::element_type, cutlass::float_e2m1_t>,
                  "PAccumulatorToBdpaSA destination must be E2M1");
  }
};

template <int MIndex, class MMA, class A, class B, class C>
CUTE_DEVICE void gemm_pv_m(MMA const& mma, A const& a, B const& b, C&& c) {
  using namespace cute;
  constexpr int M = decltype(size<1>(a))::value;
  constexpr int N = decltype(size<1>(b))::value;
  constexpr int K = decltype(size<2>(a))::value;
  static_assert(M == 2 && K == 1);
  static_assert(MIndex < M);
  for_each(make_seq<N>{}, [&](auto n) {
    gemm(mma,
         c(_, Int<MIndex>{}, n),
         a(_, Int<MIndex>{}, Int<0>{}),
         b(_, n, Int<0>{}),
         c(_, Int<MIndex>{}, n));
  });
}

template <int NIndex, class MMA, class A, class B, class C>
CUTE_DEVICE void gemm_pv_n(MMA const& mma, A const& a, B const& b, C&& c) {
  using namespace cute;
  constexpr int M = decltype(size<1>(a))::value;
  constexpr int N = decltype(size<1>(b))::value;
  constexpr int K = decltype(size<2>(a))::value;
  static_assert(M == 2 && N == 8 && K == 1);
  static_assert(NIndex >= 0 && NIndex < N);
  for_each(make_seq<M>{}, [&](auto m) {
    gemm(mma,
         c(_, m, Int<NIndex>{}),
         a(_, m, Int<0>{}),
         b(_, Int<NIndex>{}, Int<0>{}),
         c(_, m, Int<NIndex>{}));
  });
}

template <int MIndex, class MMA, class A, class B, class C>
CUTE_DEVICE void gemm_qk_m(MMA const& mma, A const& a, B const& b, C&& c) {
  using namespace cute;
  constexpr int M = decltype(size<1>(a))::value;
  constexpr int N = decltype(size<1>(b))::value;
  constexpr int K = decltype(size<2>(a))::value;
  static_assert(M == 2);
  static_assert(MIndex < M);
  static_assert(N * K == 8, "QK M-half must emit eight BDPAS instructions");
  for_each(make_seq<N>{}, [&](auto n) {
    for_each(make_seq<K>{}, [&](auto k) {
      gemm(mma,
           c(_, Int<MIndex>{}, n),
           a(_, Int<MIndex>{}, k),
           b(_, n, k),
           c(_, Int<MIndex>{}, n));
    });
  });
}

template <int NIndex, class MMA, class A, class B, class C>
CUTE_DEVICE void gemm_qk_n(MMA const& mma, A const& a, B const& b, C&& c) {
  using namespace cute;
  constexpr int M = decltype(size<1>(a))::value;
  constexpr int N = decltype(size<1>(b))::value;
  constexpr int K = decltype(size<2>(a))::value;
  static_assert(M == 2 && N == 4 && K == 2);
  static_assert(NIndex >= 0 && NIndex < N);
  for_each(make_seq<M>{}, [&](auto m) {
    gemm(
        mma.without_acc(),
        c(_, m, Int<NIndex>{}),
        a(_, m, Int<0>{}),
        b(_, Int<NIndex>{}, Int<0>{}),
        c(_, m, Int<NIndex>{}));
    gemm(
        mma,
        c(_, m, Int<NIndex>{}),
        a(_, m, Int<1>{}),
        b(_, Int<NIndex>{}, Int<1>{}),
        c(_, m, Int<NIndex>{}));
  });
}

template <int MIndex, class MMA, class A, class B, class C>
CUTE_DEVICE void gemm_qk_m_to_half(
    MMA const& mma, A const& a, B const& b, C&& c) {
  using namespace cute;
  constexpr int M = decltype(size<1>(a))::value;
  constexpr int N = decltype(size<1>(b))::value;
  constexpr int K = decltype(size<2>(a))::value;
  static_assert(M == 2);
  static_assert(MIndex < M);
  static_assert(N * K == 8, "QK M-half must emit eight BDPAS instructions");
  for_each(make_seq<N>{}, [&](auto n) {
    for_each(make_seq<K>{}, [&](auto k) {
      gemm(mma, c(_, n), a(_, Int<MIndex>{}, k), b(_, n, k), c(_, n));
    });
  });
}

template <class MMA, class A, class B, class C, class Between>
CUTE_DEVICE void gemm_pv_split_m(MMA const& mma, A const& a, B const& b,
                                 C&& c, Between&& between) {
  gemm_pv_m<0>(mma, a, b, c);
  between();
  gemm_pv_m<1>(mma, a, b, c);
}

template <class MMA, class A, class B, class C, class Between>
CUTE_DEVICE void gemm_pv_stagger_m(MMA const& mma, A const& a, B const& b,
                                   C&& c, Between&& between) {
  using namespace cute;
  constexpr int N = decltype(size<1>(b))::value;
  static_assert(N == 8);
  for_each(make_seq<N>{}, [&](auto n) {
    gemm(mma, c(_, Int<0>{}, n), a(_, Int<0>{}, Int<0>{}),
         b(_, n, Int<0>{}), c(_, Int<0>{}, n));
    if constexpr (decltype(n)::value < 4) {
      between(n, c(0, Int<0>{}, n));
    }
  });
  gemm_pv_m<1>(mma, a, b, c);
}

template <class MMA, class A, class B, class C, class Between>
CUTE_DEVICE void gemm_pv_late_m(MMA const& mma, A const& a, B const& b,
                                C&& c, Between&& between) {
  using namespace cute;
  constexpr int N = decltype(size<1>(b))::value;
  static_assert(N == 8);
  for_each(make_seq<N>{}, [&](auto n) {
    gemm(mma, c(_, Int<0>{}, n), a(_, Int<0>{}, Int<0>{}),
         b(_, n, Int<0>{}), c(_, Int<0>{}, n));
    if constexpr (decltype(n)::value >= 4) {
      between(Int<decltype(n)::value - 4>{}, c(0, Int<0>{}, n));
    }
  });
  gemm_pv_m<1>(mma, a, b, c);
}

template <class MMA, class A, class B, class C, class Between>
CUTE_DEVICE void gemm_pv_full_first_m(MMA const& mma, A const& a, B const& b,
                                      C&& c, Between&& between) {
  using namespace cute;
  constexpr int N = decltype(size<1>(b))::value;
  static_assert(N == 8);
  gemm_pv_m<0>(mma, a, b, c);
  auto& gate = c(0, Int<0>{}, Int<N - 1>{});
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
  asm ("" : "+rw"(gate)
          : "rw"(c(0, Int<0>{}, Int<0>{})),
            "rw"(c(0, Int<0>{}, Int<1>{})),
            "rw"(c(0, Int<0>{}, Int<2>{})),
            "rw"(c(0, Int<0>{}, Int<3>{})),
            "rw"(c(0, Int<0>{}, Int<4>{})),
            "rw"(c(0, Int<0>{}, Int<5>{})),
            "rw"(c(0, Int<0>{}, Int<6>{})));
#endif
  between(gate);
  gemm_pv_m<1>(mma, a, b, c);
}

// Coordinate-defined FP32 QK-C -> E4M3 PV-A bridge for the same SIMD16/D64
// attention ABI.  The normal hybrid path uses Xe's generic collective reorder.
// Keep this bridge as a correctness fallback and S256 forensic control: unlike
// the generic atom, every cross-lane source coordinate and FP32->E4M3 scalar
// conversion is explicit here.  Do not reuse the E2M1 bridge's local
// `row * 4 + slot` destination formula here: `wi_interleave` is element-size
// dependent, so an E4M3 PV-A fragment is not entitled to have E2M1's physical
// register order even though both expose 64 logical P values/work-item.
struct PAccumulatorToBdpasFP8A {
  static constexpr int kSubgroupSize = 16;
  static constexpr int kRows = 16;
  static constexpr int kK = 64;
  static constexpr int kValuesPerLane = kRows * 4;
  static constexpr int kKBlock = 32;

  template <class SrcFragment, class DstFragment>
  CUTE_DEVICE static void run(sycl::sub_group sg,
                              SrcFragment const& src,
                              DstFragment& dst) {
    static_assert(decltype(SrcFragment{}.size())::value == kValuesPerLane,
                  "FP8 P bridge requires the D64 QK-C fragment (64 FP32 values/work-item)");
    static_assert(decltype(DstFragment{}.size())::value == kValuesPerLane,
                  "FP8 P bridge requires the D64 PV-A fragment (64 E4M3 values/work-item)");
    static_assert(cute::is_same_v<typename SrcFragment::element_type, float>,
                  "FP8 P bridge source must be FP32 QK-C");
    static_assert(cute::is_same_v<typename DstFragment::element_type, cutlass::float_e4m3_t>,
                  "FP8 P bridge destination must be E4M3 PV-A");

    int const lane = sg.get_local_id();
    CUTLASS_PRAGMA_UNROLL
    for (int k = 0; k < kK; ++k) {
      int const src_lane = k % kSubgroupSize;
      int const src_k_block = k / kSubgroupSize;
      CUTLASS_PRAGMA_UNROLL
      for (int row = 0; row < kRows; ++row) {
        float const value = sycl::group_broadcast(
            sg, static_cast<float>(src(src_k_block * kRows + row)), src_lane);
        // This is intentionally a forensic, not a performance, path.  The
        // actual PV-A tv layout is the authority for the owning local slot.
        // All lanes execute the same broadcasts in the same order; only the
        // coordinate-matched local destination write is conditional.
        for (int dst_i = 0; dst_i < kValuesPerLane; ++dst_i) {
          auto const dst_coord = dst.tv_layout()(lane, dst_i);
          if (int(get<0>(dst_coord)) == row && int(get<1>(dst_coord)) == k)
            dst(dst_i) = cutlass::float_e4m3_t(value);
        }
      }
    }
  }

  // A lower-cost diagnostic than `run()`: use CuTe's type-preserving generic
  // Xe relayout to put the FP32 values in the authoritative E4M3 PV-A
  // ownership, then perform the E4M3 conversion as individual logical
  // values.  The ordinary `reorder(tSrS, tArP)` follows the same relayout but
  // its final conversion is a 16-wide native fcvt atom.  Keeping this split
  // explicit lets the S256 experiment distinguish that conversion atom from
  // a layout or cross-lane-transfer bug without assuming any E4M3 physical
  // register indexing.
  template <class SrcFragment, class DstFragment>
  CUTE_DEVICE static void relayout_then_scalar_convert(
      SrcFragment const& src, DstFragment& dst) {
    static_assert(decltype(SrcFragment{}.size())::value == kValuesPerLane,
                  "FP8 P scalar conversion requires the D64 QK-C ABI");
    static_assert(decltype(DstFragment{}.size())::value == kValuesPerLane,
                  "FP8 P scalar conversion requires the D64 PV-A ABI");
    static_assert(cute::is_same_v<typename SrcFragment::element_type, float>,
                  "FP8 P scalar conversion source must be FP32");
    static_assert(cute::is_same_v<typename DstFragment::element_type,
                                  cutlass::float_e4m3_t>,
                  "FP8 P scalar conversion destination must be E4M3");

    auto dst_float = make_subgroup_tensor(
        make_fragment_like<float>(dst.tensor()), dst.tv_layout());
    // This dispatch has identical FP32 source/destination element types, so
    // it selects Xe's generic register relayout only; it cannot invoke the
    // suspect FP32->E4M3 vector conversion atom.
    reorder(src, dst_float);
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < kValuesPerLane; ++i)
      dst(i) = cutlass::float_e4m3_t(static_cast<float>(dst_float(i)));
  }
};

#undef SAGE_V3_PACK_P_ROW


// The 16 x 64 BF16 scores as the 8 QK BDPAS destinations (atom a = mb + 2 nb: rows 8mb..8mb+7 of key block
// nb, 4 GRFs = 8 SIMT halves), passed to the vISA blocks as separate operands so no 32-GRF vector is assembled.
using BF16ScoreAtoms = cute::intel::vector_t<uint16_t, 8>[8];
// ---- BF16-score producer (DEEPKLOX_SAGE_V3_PURE_BF16S) -------------------------------------------------------
// S: the subgroup's 16 x 64 BF16 scores as SIMT element-major halves (GRF pc + 8*nb = rows 2pc / 2pc+1 of key
// block nb, words 0-15 / 16-31, lane = key). payload = 2^(qk*s - base) via the BF16 Schraudolph chain:
// u = sat(DA[row] - (s - m[row]) * CA) in [0,1], 0x3100 - 16 * bits(u) (mod 2^16) is the BF16 of 2^y with
// DA = (152 + 8 (base - qk m)) / 256 and CA = qk / 32 (Proposal-1 exp, two rows per SIMD32 instruction); m is
// the row max of the BF16 scores, so s - m is exact (or far below the max) and DA stays O(1): the affine chain
// runs in BF16, and without the centring its two terms would cancel in BF16 precision once |qk s| is large
// (constant scores of -8192 lost all probability mass). u is the mirror 1.5 - t of
// t = (s - m) * CA + (232 - 8 (base - qk m)) / 256: t stays below 1 (the P scale keeps the largest payload
// under 6), so u stays inside the [0.5, 1] binade from above and the saturation at 1 is the t >= 0.5 floor; no
// clamp instruction is needed. DNSCL then
// converts adjacent-key BF16 dwords: mode0 (bytes 0/2) <- key blocks 0/2, mode2 (bytes 1/3) <- blocks 1/3;
// the OR is the row-major PV A operand (row byte b = 4l + p carries keys 16p + 2l, 16p + 2l + 1).
template <class PackPair>
CUTE_DEVICE void bf16s_exp_pack_rows(BF16ScoreAtoms const& S, float da, float ca, float row_max,
                                     PackPair&& pack_pair) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
  using Out = PackedE2M1PReorder::Mode02Output;
  Out o0, o1, o2, o3, o4, o5, o6, o7;
  asm volatile (
      "{\n"
      ".decl OUT0 v_type=G type=UD num_elts=16 alias=<%0,0>\n"
      ".decl OUT1 v_type=G type=UD num_elts=16 alias=<%1,0>\n"
      ".decl OUT2 v_type=G type=UD num_elts=16 alias=<%2,0>\n"
      ".decl OUT3 v_type=G type=UD num_elts=16 alias=<%3,0>\n"
      ".decl OUT4 v_type=G type=UD num_elts=16 alias=<%4,0>\n"
      ".decl OUT5 v_type=G type=UD num_elts=16 alias=<%5,0>\n"
      ".decl OUT6 v_type=G type=UD num_elts=16 alias=<%6,0>\n"
      ".decl OUT7 v_type=G type=UD num_elts=16 alias=<%7,0>\n"
      ".decl A0 v_type=G type=BF num_elts=128 alias=<%8,0>\n"
      ".decl A1 v_type=G type=BF num_elts=128 alias=<%9,0>\n"
      ".decl A2 v_type=G type=BF num_elts=128 alias=<%10,0>\n"
      ".decl A3 v_type=G type=BF num_elts=128 alias=<%11,0>\n"
      ".decl A4 v_type=G type=BF num_elts=128 alias=<%12,0>\n"
      ".decl A5 v_type=G type=BF num_elts=128 alias=<%13,0>\n"
      ".decl A6 v_type=G type=BF num_elts=128 alias=<%14,0>\n"
      ".decl A7 v_type=G type=BF num_elts=128 alias=<%15,0>\n"
      ".decl DAF v_type=G type=F num_elts=16 alias=<%16,0>\n"
      ".decl CAF v_type=G type=F num_elts=1 alias=<%17,0>\n"
      ".decl RMF v_type=G type=F num_elts=16 alias=<%18,0>\n"
      ".decl DA v_type=G type=BF num_elts=16\n"
      ".decl CA v_type=G type=BF num_elts=2\n"
      ".decl RM v_type=G type=BF num_elts=16\n"
      ".decl RMV v_type=G type=BF num_elts=256\n"
      ".decl DD v_type=G type=BF num_elts=128\n"
      ".decl IM v_type=G type=UW num_elts=2\n"
      ".decl DAV v_type=G type=BF num_elts=256\n"
      ".decl TT v_type=G type=BF num_elts=128\n"
      ".decl TTU v_type=G type=UW num_elts=128 alias=<TT,0>\n"
      ".decl PR v_type=G type=UW num_elts=128\n"
      ".decl PR0 v_type=G type=UD num_elts=16 alias=<PR,0>\n"
      ".decl PR1 v_type=G type=UD num_elts=16 alias=<PR,64>\n"
      ".decl PR2 v_type=G type=UD num_elts=16 alias=<PR,128>\n"
      ".decl PR3 v_type=G type=UD num_elts=16 alias=<PR,192>\n"
      ".decl C0 v_type=G type=UD num_elts=16 align=wordx32\n"
      ".decl C1 v_type=G type=UD num_elts=16 align=wordx32\n"
      "mov (M1_NM,16) DA(0,0)<1> DAF(0,0)<1;1,0>\n"
      "mov (M1_NM,16) RM(0,0)<1> RMF(0,0)<1;1,0>\n"
      "mov (M1_NM,1) CA(0,0)<1> CAF(0,0)<0;1,0>\n"
      "mov (M1_NM,1) IM(0,0)<1> 0xFFF0:uw\n"
      "mov (M1_NM,1) IM(0,1)<1> 0x3100:uw\n"
      "mov (M1_NM,32) DAV(0,0)<1> DA(0,0)<1;16,0>\n"
      "mov (M1_NM,32) DAV(1,0)<1> DA(0,2)<1;16,0>\n"
      "mov (M1_NM,32) DAV(2,0)<1> DA(0,4)<1;16,0>\n"
      "mov (M1_NM,32) DAV(3,0)<1> DA(0,6)<1;16,0>\n"
      "mov (M1_NM,32) DAV(4,0)<1> DA(0,8)<1;16,0>\n"
      "mov (M1_NM,32) DAV(5,0)<1> DA(0,10)<1;16,0>\n"
      "mov (M1_NM,32) DAV(6,0)<1> DA(0,12)<1;16,0>\n"
      "mov (M1_NM,32) DAV(7,0)<1> DA(0,14)<1;16,0>\n"
      "mov (M1_NM,32) RMV(0,0)<1> RM(0,0)<1;16,0>\n"
      "mov (M1_NM,32) RMV(1,0)<1> RM(0,2)<1;16,0>\n"
      "mov (M1_NM,32) RMV(2,0)<1> RM(0,4)<1;16,0>\n"
      "mov (M1_NM,32) RMV(3,0)<1> RM(0,6)<1;16,0>\n"
      "mov (M1_NM,32) RMV(4,0)<1> RM(0,8)<1;16,0>\n"
      "mov (M1_NM,32) RMV(5,0)<1> RM(0,10)<1;16,0>\n"
      "mov (M1_NM,32) RMV(6,0)<1> RM(0,12)<1;16,0>\n"
      "mov (M1_NM,32) RMV(7,0)<1> RM(0,14)<1;16,0>\n"
      "add (M1_NM,32) DD(0,0)<1> A0(0,0)<1;1,0> (-)RMV(0,0)<1;1,0>\n"
      "mad.sat (M1_NM,32) TT(0,0)<1> (-)DD(0,0)<1;1,0> CA(0,0)<0;1,0> DAV(0,0)<1;1,0>\n"
      "mad (M1_NM,32) PR(0,0)<1> TTU(0,0)<1;1,0> IM(0,0)<0;1,0> IM(0,1)<0;1,0>\n"
      "add (M1_NM,32) DD(1,0)<1> A2(0,0)<1;1,0> (-)RMV(0,0)<1;1,0>\n"
      "mad.sat (M1_NM,32) TT(1,0)<1> (-)DD(1,0)<1;1,0> CA(0,0)<0;1,0> DAV(0,0)<1;1,0>\n"
      "mad (M1_NM,32) PR(2,0)<1> TTU(1,0)<1;1,0> IM(0,0)<0;1,0> IM(0,1)<0;1,0>\n"
      "add (M1_NM,32) DD(2,0)<1> A4(0,0)<1;1,0> (-)RMV(0,0)<1;1,0>\n"
      "mad.sat (M1_NM,32) TT(2,0)<1> (-)DD(2,0)<1;1,0> CA(0,0)<0;1,0> DAV(0,0)<1;1,0>\n"
      "mad (M1_NM,32) PR(1,0)<1> TTU(2,0)<1;1,0> IM(0,0)<0;1,0> IM(0,1)<0;1,0>\n"
      "add (M1_NM,32) DD(3,0)<1> A6(0,0)<1;1,0> (-)RMV(0,0)<1;1,0>\n"
      "mad.sat (M1_NM,32) TT(3,0)<1> (-)DD(3,0)<1;1,0> CA(0,0)<0;1,0> DAV(0,0)<1;1,0>\n"
      "mad (M1_NM,32) PR(3,0)<1> TTU(3,0)<1;1,0> IM(0,0)<0;1,0> IM(0,1)<0;1,0>\n"
      "dnscl.bftoe2m1.mode0.rne (M1,16) C0.0 PR0.0 PR1.0 %%null.0\n"
      "dnscl.bftoe2m1.mode2.rne (M1,16) C1.0 PR2.0 PR3.0 %%null.0\n"
      "or (M1_NM,16) OUT0(0,0)<1> C0(0,0)<1;1,0> C1(0,0)<1;1,0>\n"
      "add (M1_NM,32) DD(0,0)<1> A0(1,0)<1;1,0> (-)RMV(1,0)<1;1,0>\n"
      "mad.sat (M1_NM,32) TT(0,0)<1> (-)DD(0,0)<1;1,0> CA(0,0)<0;1,0> DAV(1,0)<1;1,0>\n"
      "mad (M1_NM,32) PR(0,0)<1> TTU(0,0)<1;1,0> IM(0,0)<0;1,0> IM(0,1)<0;1,0>\n"
      "add (M1_NM,32) DD(1,0)<1> A2(1,0)<1;1,0> (-)RMV(1,0)<1;1,0>\n"
      "mad.sat (M1_NM,32) TT(1,0)<1> (-)DD(1,0)<1;1,0> CA(0,0)<0;1,0> DAV(1,0)<1;1,0>\n"
      "mad (M1_NM,32) PR(2,0)<1> TTU(1,0)<1;1,0> IM(0,0)<0;1,0> IM(0,1)<0;1,0>\n"
      "add (M1_NM,32) DD(2,0)<1> A4(1,0)<1;1,0> (-)RMV(1,0)<1;1,0>\n"
      "mad.sat (M1_NM,32) TT(2,0)<1> (-)DD(2,0)<1;1,0> CA(0,0)<0;1,0> DAV(1,0)<1;1,0>\n"
      "mad (M1_NM,32) PR(1,0)<1> TTU(2,0)<1;1,0> IM(0,0)<0;1,0> IM(0,1)<0;1,0>\n"
      "add (M1_NM,32) DD(3,0)<1> A6(1,0)<1;1,0> (-)RMV(1,0)<1;1,0>\n"
      "mad.sat (M1_NM,32) TT(3,0)<1> (-)DD(3,0)<1;1,0> CA(0,0)<0;1,0> DAV(1,0)<1;1,0>\n"
      "mad (M1_NM,32) PR(3,0)<1> TTU(3,0)<1;1,0> IM(0,0)<0;1,0> IM(0,1)<0;1,0>\n"
      "dnscl.bftoe2m1.mode0.rne (M1,16) C0.0 PR0.0 PR1.0 %%null.0\n"
      "dnscl.bftoe2m1.mode2.rne (M1,16) C1.0 PR2.0 PR3.0 %%null.0\n"
      "or (M1_NM,16) OUT1(0,0)<1> C0(0,0)<1;1,0> C1(0,0)<1;1,0>\n"
      "add (M1_NM,32) DD(0,0)<1> A0(2,0)<1;1,0> (-)RMV(2,0)<1;1,0>\n"
      "mad.sat (M1_NM,32) TT(0,0)<1> (-)DD(0,0)<1;1,0> CA(0,0)<0;1,0> DAV(2,0)<1;1,0>\n"
      "mad (M1_NM,32) PR(0,0)<1> TTU(0,0)<1;1,0> IM(0,0)<0;1,0> IM(0,1)<0;1,0>\n"
      "add (M1_NM,32) DD(1,0)<1> A2(2,0)<1;1,0> (-)RMV(2,0)<1;1,0>\n"
      "mad.sat (M1_NM,32) TT(1,0)<1> (-)DD(1,0)<1;1,0> CA(0,0)<0;1,0> DAV(2,0)<1;1,0>\n"
      "mad (M1_NM,32) PR(2,0)<1> TTU(1,0)<1;1,0> IM(0,0)<0;1,0> IM(0,1)<0;1,0>\n"
      "add (M1_NM,32) DD(2,0)<1> A4(2,0)<1;1,0> (-)RMV(2,0)<1;1,0>\n"
      "mad.sat (M1_NM,32) TT(2,0)<1> (-)DD(2,0)<1;1,0> CA(0,0)<0;1,0> DAV(2,0)<1;1,0>\n"
      "mad (M1_NM,32) PR(1,0)<1> TTU(2,0)<1;1,0> IM(0,0)<0;1,0> IM(0,1)<0;1,0>\n"
      "add (M1_NM,32) DD(3,0)<1> A6(2,0)<1;1,0> (-)RMV(2,0)<1;1,0>\n"
      "mad.sat (M1_NM,32) TT(3,0)<1> (-)DD(3,0)<1;1,0> CA(0,0)<0;1,0> DAV(2,0)<1;1,0>\n"
      "mad (M1_NM,32) PR(3,0)<1> TTU(3,0)<1;1,0> IM(0,0)<0;1,0> IM(0,1)<0;1,0>\n"
      "dnscl.bftoe2m1.mode0.rne (M1,16) C0.0 PR0.0 PR1.0 %%null.0\n"
      "dnscl.bftoe2m1.mode2.rne (M1,16) C1.0 PR2.0 PR3.0 %%null.0\n"
      "or (M1_NM,16) OUT2(0,0)<1> C0(0,0)<1;1,0> C1(0,0)<1;1,0>\n"
      "add (M1_NM,32) DD(0,0)<1> A0(3,0)<1;1,0> (-)RMV(3,0)<1;1,0>\n"
      "mad.sat (M1_NM,32) TT(0,0)<1> (-)DD(0,0)<1;1,0> CA(0,0)<0;1,0> DAV(3,0)<1;1,0>\n"
      "mad (M1_NM,32) PR(0,0)<1> TTU(0,0)<1;1,0> IM(0,0)<0;1,0> IM(0,1)<0;1,0>\n"
      "add (M1_NM,32) DD(1,0)<1> A2(3,0)<1;1,0> (-)RMV(3,0)<1;1,0>\n"
      "mad.sat (M1_NM,32) TT(1,0)<1> (-)DD(1,0)<1;1,0> CA(0,0)<0;1,0> DAV(3,0)<1;1,0>\n"
      "mad (M1_NM,32) PR(2,0)<1> TTU(1,0)<1;1,0> IM(0,0)<0;1,0> IM(0,1)<0;1,0>\n"
      "add (M1_NM,32) DD(2,0)<1> A4(3,0)<1;1,0> (-)RMV(3,0)<1;1,0>\n"
      "mad.sat (M1_NM,32) TT(2,0)<1> (-)DD(2,0)<1;1,0> CA(0,0)<0;1,0> DAV(3,0)<1;1,0>\n"
      "mad (M1_NM,32) PR(1,0)<1> TTU(2,0)<1;1,0> IM(0,0)<0;1,0> IM(0,1)<0;1,0>\n"
      "add (M1_NM,32) DD(3,0)<1> A6(3,0)<1;1,0> (-)RMV(3,0)<1;1,0>\n"
      "mad.sat (M1_NM,32) TT(3,0)<1> (-)DD(3,0)<1;1,0> CA(0,0)<0;1,0> DAV(3,0)<1;1,0>\n"
      "mad (M1_NM,32) PR(3,0)<1> TTU(3,0)<1;1,0> IM(0,0)<0;1,0> IM(0,1)<0;1,0>\n"
      "dnscl.bftoe2m1.mode0.rne (M1,16) C0.0 PR0.0 PR1.0 %%null.0\n"
      "dnscl.bftoe2m1.mode2.rne (M1,16) C1.0 PR2.0 PR3.0 %%null.0\n"
      "or (M1_NM,16) OUT3(0,0)<1> C0(0,0)<1;1,0> C1(0,0)<1;1,0>\n"
      "add (M1_NM,32) DD(0,0)<1> A1(0,0)<1;1,0> (-)RMV(4,0)<1;1,0>\n"
      "mad.sat (M1_NM,32) TT(0,0)<1> (-)DD(0,0)<1;1,0> CA(0,0)<0;1,0> DAV(4,0)<1;1,0>\n"
      "mad (M1_NM,32) PR(0,0)<1> TTU(0,0)<1;1,0> IM(0,0)<0;1,0> IM(0,1)<0;1,0>\n"
      "add (M1_NM,32) DD(1,0)<1> A3(0,0)<1;1,0> (-)RMV(4,0)<1;1,0>\n"
      "mad.sat (M1_NM,32) TT(1,0)<1> (-)DD(1,0)<1;1,0> CA(0,0)<0;1,0> DAV(4,0)<1;1,0>\n"
      "mad (M1_NM,32) PR(2,0)<1> TTU(1,0)<1;1,0> IM(0,0)<0;1,0> IM(0,1)<0;1,0>\n"
      "add (M1_NM,32) DD(2,0)<1> A5(0,0)<1;1,0> (-)RMV(4,0)<1;1,0>\n"
      "mad.sat (M1_NM,32) TT(2,0)<1> (-)DD(2,0)<1;1,0> CA(0,0)<0;1,0> DAV(4,0)<1;1,0>\n"
      "mad (M1_NM,32) PR(1,0)<1> TTU(2,0)<1;1,0> IM(0,0)<0;1,0> IM(0,1)<0;1,0>\n"
      "add (M1_NM,32) DD(3,0)<1> A7(0,0)<1;1,0> (-)RMV(4,0)<1;1,0>\n"
      "mad.sat (M1_NM,32) TT(3,0)<1> (-)DD(3,0)<1;1,0> CA(0,0)<0;1,0> DAV(4,0)<1;1,0>\n"
      "mad (M1_NM,32) PR(3,0)<1> TTU(3,0)<1;1,0> IM(0,0)<0;1,0> IM(0,1)<0;1,0>\n"
      "dnscl.bftoe2m1.mode0.rne (M1,16) C0.0 PR0.0 PR1.0 %%null.0\n"
      "dnscl.bftoe2m1.mode2.rne (M1,16) C1.0 PR2.0 PR3.0 %%null.0\n"
      "or (M1_NM,16) OUT4(0,0)<1> C0(0,0)<1;1,0> C1(0,0)<1;1,0>\n"
      "add (M1_NM,32) DD(0,0)<1> A1(1,0)<1;1,0> (-)RMV(5,0)<1;1,0>\n"
      "mad.sat (M1_NM,32) TT(0,0)<1> (-)DD(0,0)<1;1,0> CA(0,0)<0;1,0> DAV(5,0)<1;1,0>\n"
      "mad (M1_NM,32) PR(0,0)<1> TTU(0,0)<1;1,0> IM(0,0)<0;1,0> IM(0,1)<0;1,0>\n"
      "add (M1_NM,32) DD(1,0)<1> A3(1,0)<1;1,0> (-)RMV(5,0)<1;1,0>\n"
      "mad.sat (M1_NM,32) TT(1,0)<1> (-)DD(1,0)<1;1,0> CA(0,0)<0;1,0> DAV(5,0)<1;1,0>\n"
      "mad (M1_NM,32) PR(2,0)<1> TTU(1,0)<1;1,0> IM(0,0)<0;1,0> IM(0,1)<0;1,0>\n"
      "add (M1_NM,32) DD(2,0)<1> A5(1,0)<1;1,0> (-)RMV(5,0)<1;1,0>\n"
      "mad.sat (M1_NM,32) TT(2,0)<1> (-)DD(2,0)<1;1,0> CA(0,0)<0;1,0> DAV(5,0)<1;1,0>\n"
      "mad (M1_NM,32) PR(1,0)<1> TTU(2,0)<1;1,0> IM(0,0)<0;1,0> IM(0,1)<0;1,0>\n"
      "add (M1_NM,32) DD(3,0)<1> A7(1,0)<1;1,0> (-)RMV(5,0)<1;1,0>\n"
      "mad.sat (M1_NM,32) TT(3,0)<1> (-)DD(3,0)<1;1,0> CA(0,0)<0;1,0> DAV(5,0)<1;1,0>\n"
      "mad (M1_NM,32) PR(3,0)<1> TTU(3,0)<1;1,0> IM(0,0)<0;1,0> IM(0,1)<0;1,0>\n"
      "dnscl.bftoe2m1.mode0.rne (M1,16) C0.0 PR0.0 PR1.0 %%null.0\n"
      "dnscl.bftoe2m1.mode2.rne (M1,16) C1.0 PR2.0 PR3.0 %%null.0\n"
      "or (M1_NM,16) OUT5(0,0)<1> C0(0,0)<1;1,0> C1(0,0)<1;1,0>\n"
      "add (M1_NM,32) DD(0,0)<1> A1(2,0)<1;1,0> (-)RMV(6,0)<1;1,0>\n"
      "mad.sat (M1_NM,32) TT(0,0)<1> (-)DD(0,0)<1;1,0> CA(0,0)<0;1,0> DAV(6,0)<1;1,0>\n"
      "mad (M1_NM,32) PR(0,0)<1> TTU(0,0)<1;1,0> IM(0,0)<0;1,0> IM(0,1)<0;1,0>\n"
      "add (M1_NM,32) DD(1,0)<1> A3(2,0)<1;1,0> (-)RMV(6,0)<1;1,0>\n"
      "mad.sat (M1_NM,32) TT(1,0)<1> (-)DD(1,0)<1;1,0> CA(0,0)<0;1,0> DAV(6,0)<1;1,0>\n"
      "mad (M1_NM,32) PR(2,0)<1> TTU(1,0)<1;1,0> IM(0,0)<0;1,0> IM(0,1)<0;1,0>\n"
      "add (M1_NM,32) DD(2,0)<1> A5(2,0)<1;1,0> (-)RMV(6,0)<1;1,0>\n"
      "mad.sat (M1_NM,32) TT(2,0)<1> (-)DD(2,0)<1;1,0> CA(0,0)<0;1,0> DAV(6,0)<1;1,0>\n"
      "mad (M1_NM,32) PR(1,0)<1> TTU(2,0)<1;1,0> IM(0,0)<0;1,0> IM(0,1)<0;1,0>\n"
      "add (M1_NM,32) DD(3,0)<1> A7(2,0)<1;1,0> (-)RMV(6,0)<1;1,0>\n"
      "mad.sat (M1_NM,32) TT(3,0)<1> (-)DD(3,0)<1;1,0> CA(0,0)<0;1,0> DAV(6,0)<1;1,0>\n"
      "mad (M1_NM,32) PR(3,0)<1> TTU(3,0)<1;1,0> IM(0,0)<0;1,0> IM(0,1)<0;1,0>\n"
      "dnscl.bftoe2m1.mode0.rne (M1,16) C0.0 PR0.0 PR1.0 %%null.0\n"
      "dnscl.bftoe2m1.mode2.rne (M1,16) C1.0 PR2.0 PR3.0 %%null.0\n"
      "or (M1_NM,16) OUT6(0,0)<1> C0(0,0)<1;1,0> C1(0,0)<1;1,0>\n"
      "add (M1_NM,32) DD(0,0)<1> A1(3,0)<1;1,0> (-)RMV(7,0)<1;1,0>\n"
      "mad.sat (M1_NM,32) TT(0,0)<1> (-)DD(0,0)<1;1,0> CA(0,0)<0;1,0> DAV(7,0)<1;1,0>\n"
      "mad (M1_NM,32) PR(0,0)<1> TTU(0,0)<1;1,0> IM(0,0)<0;1,0> IM(0,1)<0;1,0>\n"
      "add (M1_NM,32) DD(1,0)<1> A3(3,0)<1;1,0> (-)RMV(7,0)<1;1,0>\n"
      "mad.sat (M1_NM,32) TT(1,0)<1> (-)DD(1,0)<1;1,0> CA(0,0)<0;1,0> DAV(7,0)<1;1,0>\n"
      "mad (M1_NM,32) PR(2,0)<1> TTU(1,0)<1;1,0> IM(0,0)<0;1,0> IM(0,1)<0;1,0>\n"
      "add (M1_NM,32) DD(2,0)<1> A5(3,0)<1;1,0> (-)RMV(7,0)<1;1,0>\n"
      "mad.sat (M1_NM,32) TT(2,0)<1> (-)DD(2,0)<1;1,0> CA(0,0)<0;1,0> DAV(7,0)<1;1,0>\n"
      "mad (M1_NM,32) PR(1,0)<1> TTU(2,0)<1;1,0> IM(0,0)<0;1,0> IM(0,1)<0;1,0>\n"
      "add (M1_NM,32) DD(3,0)<1> A7(3,0)<1;1,0> (-)RMV(7,0)<1;1,0>\n"
      "mad.sat (M1_NM,32) TT(3,0)<1> (-)DD(3,0)<1;1,0> CA(0,0)<0;1,0> DAV(7,0)<1;1,0>\n"
      "mad (M1_NM,32) PR(3,0)<1> TTU(3,0)<1;1,0> IM(0,0)<0;1,0> IM(0,1)<0;1,0>\n"
      "dnscl.bftoe2m1.mode0.rne (M1,16) C0.0 PR0.0 PR1.0 %%null.0\n"
      "dnscl.bftoe2m1.mode2.rne (M1,16) C1.0 PR2.0 PR3.0 %%null.0\n"
      "or (M1_NM,16) OUT7(0,0)<1> C0(0,0)<1;1,0> C1(0,0)<1;1,0>\n"
      "}\n"
      : "=rw"(o0), "=rw"(o1), "=rw"(o2), "=rw"(o3), "=rw"(o4), "=rw"(o5), "=rw"(o6), "=rw"(o7)
      : "rw"(S[0]), "rw"(S[1]), "rw"(S[2]), "rw"(S[3]), "rw"(S[4]), "rw"(S[5]), "rw"(S[6]), "rw"(S[7]),
        "rw"(da), "rw.u"(ca), "rw"(row_max));
  pack_pair(cute::Int<0>{}, o0); pack_pair(cute::Int<1>{}, o1); pack_pair(cute::Int<2>{}, o2);
  pack_pair(cute::Int<3>{}, o3); pack_pair(cute::Int<4>{}, o4); pack_pair(cute::Int<5>{}, o5);
  pack_pair(cute::Int<6>{}, o6); pack_pair(cute::Int<7>{}, o7);
#else
  CUTE_INVALID_CONTROL_PATH("BF16-score producer requires Intel Xe SYCL");
#endif
}

// The same producer on the raw (uncentred) scores, for a caller that keeps base fixed over many panels:
// u = sat(da - s * ca) with da = (152 + 8 base) / 256 (lane = row) and ca = qk / 32, i.e. the row max is folded
// into the constant instead of being subtracted from every score: one add per 32 scores less than
// bf16s_exp_pack_rows, and no row max on the path to the first payload. The product and the add are fused, so
// only the result is rounded, like the centred chain, while da is a BF16 value and its two terms do not cancel,
// which the caller ensures with an integer base and |qk s|, |base| <= 64. The BF16 rounding of ca (up to 0.4%)
// now multiplies the whole score instead of its distance to the row max: every payload of a row is off by
// about 2^((32 ca - qk) s_max), a per-row factor that cancels in O and that the caller folds into its base.
// One row pair: scores of key blocks 0-3 (atoms A, B, C, D, row R) -> P register O.
#define SAGE_BF16S_RAW_PAIR(O, A, B, C, D, R) \
      "mad.sat (M1_NM,32) TT(0,0)<1> (-)" A "(" R ",0)<1;1,0> CA(0,0)<0;1,0> DAV(" O ",0)<1;1,0>\n" \
      "mad (M1_NM,32) PR(0,0)<1> TTU(0,0)<1;1,0> IM(0,0)<0;1,0> IM(0,1)<0;1,0>\n" \
      "mad.sat (M1_NM,32) TT(1,0)<1> (-)" B "(" R ",0)<1;1,0> CA(0,0)<0;1,0> DAV(" O ",0)<1;1,0>\n" \
      "mad (M1_NM,32) PR(2,0)<1> TTU(1,0)<1;1,0> IM(0,0)<0;1,0> IM(0,1)<0;1,0>\n" \
      "mad.sat (M1_NM,32) TT(2,0)<1> (-)" C "(" R ",0)<1;1,0> CA(0,0)<0;1,0> DAV(" O ",0)<1;1,0>\n" \
      "mad (M1_NM,32) PR(1,0)<1> TTU(2,0)<1;1,0> IM(0,0)<0;1,0> IM(0,1)<0;1,0>\n" \
      "mad.sat (M1_NM,32) TT(3,0)<1> (-)" D "(" R ",0)<1;1,0> CA(0,0)<0;1,0> DAV(" O ",0)<1;1,0>\n" \
      "mad (M1_NM,32) PR(3,0)<1> TTU(3,0)<1;1,0> IM(0,0)<0;1,0> IM(0,1)<0;1,0>\n" \
      "dnscl.bftoe2m1.mode0.rne (M1,16) C0.0 PR0.0 PR1.0 %%null.0\n" \
      "dnscl.bftoe2m1.mode2.rne (M1,16) C1.0 PR2.0 PR3.0 %%null.0\n" \
      "or (M1_NM,16) OUT" O "(0,0)<1> C0(0,0)<1;1,0> C1(0,0)<1;1,0>\n"
template <class PackPair>
CUTE_DEVICE void bf16s_exp_pack_rows_raw(BF16ScoreAtoms const& S, float da, float ca, PackPair&& pack_pair) {
#if defined(__SYCL_DEVICE_ONLY__)
  using Out = PackedE2M1PReorder::Mode02Output;
  Out o0, o1, o2, o3, o4, o5, o6, o7;
  asm volatile (
      "{\n"
      ".decl OUT0 v_type=G type=UD num_elts=16 alias=<%0,0>\n"
      ".decl OUT1 v_type=G type=UD num_elts=16 alias=<%1,0>\n"
      ".decl OUT2 v_type=G type=UD num_elts=16 alias=<%2,0>\n"
      ".decl OUT3 v_type=G type=UD num_elts=16 alias=<%3,0>\n"
      ".decl OUT4 v_type=G type=UD num_elts=16 alias=<%4,0>\n"
      ".decl OUT5 v_type=G type=UD num_elts=16 alias=<%5,0>\n"
      ".decl OUT6 v_type=G type=UD num_elts=16 alias=<%6,0>\n"
      ".decl OUT7 v_type=G type=UD num_elts=16 alias=<%7,0>\n"
      ".decl A0 v_type=G type=BF num_elts=128 alias=<%8,0>\n"
      ".decl A1 v_type=G type=BF num_elts=128 alias=<%9,0>\n"
      ".decl A2 v_type=G type=BF num_elts=128 alias=<%10,0>\n"
      ".decl A3 v_type=G type=BF num_elts=128 alias=<%11,0>\n"
      ".decl A4 v_type=G type=BF num_elts=128 alias=<%12,0>\n"
      ".decl A5 v_type=G type=BF num_elts=128 alias=<%13,0>\n"
      ".decl A6 v_type=G type=BF num_elts=128 alias=<%14,0>\n"
      ".decl A7 v_type=G type=BF num_elts=128 alias=<%15,0>\n"
      ".decl DAF v_type=G type=F num_elts=16 alias=<%16,0>\n"
      ".decl CAF v_type=G type=F num_elts=1 alias=<%17,0>\n"
      ".decl DA v_type=G type=BF num_elts=16\n"
      ".decl CA v_type=G type=BF num_elts=2\n"
      ".decl IM v_type=G type=UW num_elts=2\n"
      ".decl DAV v_type=G type=BF num_elts=256\n"
      ".decl TT v_type=G type=BF num_elts=128\n"
      ".decl TTU v_type=G type=UW num_elts=128 alias=<TT,0>\n"
      ".decl PR v_type=G type=UW num_elts=128\n"
      ".decl PR0 v_type=G type=UD num_elts=16 alias=<PR,0>\n"
      ".decl PR1 v_type=G type=UD num_elts=16 alias=<PR,64>\n"
      ".decl PR2 v_type=G type=UD num_elts=16 alias=<PR,128>\n"
      ".decl PR3 v_type=G type=UD num_elts=16 alias=<PR,192>\n"
      ".decl C0 v_type=G type=UD num_elts=16 align=wordx32\n"
      ".decl C1 v_type=G type=UD num_elts=16 align=wordx32\n"
      "mov (M1_NM,16) DA(0,0)<1> DAF(0,0)<1;1,0>\n"
      "mov (M1_NM,1) CA(0,0)<1> CAF(0,0)<0;1,0>\n"
      "mov (M1_NM,1) IM(0,0)<1> 0xFFF0:uw\n"
      "mov (M1_NM,1) IM(0,1)<1> 0x3100:uw\n"
      "mov (M1_NM,32) DAV(0,0)<1> DA(0,0)<1;16,0>\n"
      "mov (M1_NM,32) DAV(1,0)<1> DA(0,2)<1;16,0>\n"
      "mov (M1_NM,32) DAV(2,0)<1> DA(0,4)<1;16,0>\n"
      "mov (M1_NM,32) DAV(3,0)<1> DA(0,6)<1;16,0>\n"
      "mov (M1_NM,32) DAV(4,0)<1> DA(0,8)<1;16,0>\n"
      "mov (M1_NM,32) DAV(5,0)<1> DA(0,10)<1;16,0>\n"
      "mov (M1_NM,32) DAV(6,0)<1> DA(0,12)<1;16,0>\n"
      "mov (M1_NM,32) DAV(7,0)<1> DA(0,14)<1;16,0>\n"
      SAGE_BF16S_RAW_PAIR("0", "A0", "A2", "A4", "A6", "0")
      SAGE_BF16S_RAW_PAIR("1", "A0", "A2", "A4", "A6", "1")
      SAGE_BF16S_RAW_PAIR("2", "A0", "A2", "A4", "A6", "2")
      SAGE_BF16S_RAW_PAIR("3", "A0", "A2", "A4", "A6", "3")
      SAGE_BF16S_RAW_PAIR("4", "A1", "A3", "A5", "A7", "0")
      SAGE_BF16S_RAW_PAIR("5", "A1", "A3", "A5", "A7", "1")
      SAGE_BF16S_RAW_PAIR("6", "A1", "A3", "A5", "A7", "2")
      SAGE_BF16S_RAW_PAIR("7", "A1", "A3", "A5", "A7", "3")
      "}\n"
      : "=rw"(o0), "=rw"(o1), "=rw"(o2), "=rw"(o3), "=rw"(o4), "=rw"(o5), "=rw"(o6), "=rw"(o7)
      : "rw"(S[0]), "rw"(S[1]), "rw"(S[2]), "rw"(S[3]), "rw"(S[4]), "rw"(S[5]), "rw"(S[6]), "rw"(S[7]),
        "rw"(da), "rw.u"(ca));
  pack_pair(cute::Int<0>{}, o0); pack_pair(cute::Int<1>{}, o1); pack_pair(cute::Int<2>{}, o2);
  pack_pair(cute::Int<3>{}, o3); pack_pair(cute::Int<4>{}, o4); pack_pair(cute::Int<5>{}, o5);
  pack_pair(cute::Int<6>{}, o6); pack_pair(cute::Int<7>{}, o7);
#else
  CUTE_INVALID_CONTROL_PATH("BF16-score producer requires Intel Xe SYCL");
#endif
}
#undef SAGE_BF16S_RAW_PAIR

// Row max of the BF16 scores (lane = row on return): per row pair the max over the 4 key blocks (SIMD32 BF16
// selects on whole GRFs), then a 16 -> 1 lane fold. Same layout as bf16s_exp_pack_rows.
CUTE_DEVICE void bf16s_row_max(float& tmax, BF16ScoreAtoms const& S) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
  asm (
      "{\n"
      ".decl A0 v_type=G type=BF num_elts=128 alias=<%1,0>\n"
      ".decl A1 v_type=G type=BF num_elts=128 alias=<%2,0>\n"
      ".decl A2 v_type=G type=BF num_elts=128 alias=<%3,0>\n"
      ".decl A3 v_type=G type=BF num_elts=128 alias=<%4,0>\n"
      ".decl A4 v_type=G type=BF num_elts=128 alias=<%5,0>\n"
      ".decl A5 v_type=G type=BF num_elts=128 alias=<%6,0>\n"
      ".decl A6 v_type=G type=BF num_elts=128 alias=<%7,0>\n"
      ".decl A7 v_type=G type=BF num_elts=128 alias=<%8,0>\n"
      ".decl TM v_type=G type=F num_elts=16 alias=<%0,0>\n"
      ".decl MM v_type=G type=BF num_elts=256\n"
      ".decl X1 v_type=G type=BF num_elts=128\n"
      ".decl X2 v_type=G type=BF num_elts=64\n"
      ".decl X3 v_type=G type=BF num_elts=32\n"
      ".decl X4 v_type=G type=BF num_elts=16\n"
      "max (M1_NM,32) MM(0,0)<1> A0(0,0)<1;1,0> A2(0,0)<1;1,0>\n"
      "max (M1_NM,32) MM(0,0)<1> MM(0,0)<1;1,0> A4(0,0)<1;1,0>\n"
      "max (M1_NM,32) MM(0,0)<1> MM(0,0)<1;1,0> A6(0,0)<1;1,0>\n"
      "max (M1_NM,32) MM(1,0)<1> A0(1,0)<1;1,0> A2(1,0)<1;1,0>\n"
      "max (M1_NM,32) MM(1,0)<1> MM(1,0)<1;1,0> A4(1,0)<1;1,0>\n"
      "max (M1_NM,32) MM(1,0)<1> MM(1,0)<1;1,0> A6(1,0)<1;1,0>\n"
      "max (M1_NM,32) MM(2,0)<1> A0(2,0)<1;1,0> A2(2,0)<1;1,0>\n"
      "max (M1_NM,32) MM(2,0)<1> MM(2,0)<1;1,0> A4(2,0)<1;1,0>\n"
      "max (M1_NM,32) MM(2,0)<1> MM(2,0)<1;1,0> A6(2,0)<1;1,0>\n"
      "max (M1_NM,32) MM(3,0)<1> A0(3,0)<1;1,0> A2(3,0)<1;1,0>\n"
      "max (M1_NM,32) MM(3,0)<1> MM(3,0)<1;1,0> A4(3,0)<1;1,0>\n"
      "max (M1_NM,32) MM(3,0)<1> MM(3,0)<1;1,0> A6(3,0)<1;1,0>\n"
      "max (M1_NM,32) MM(4,0)<1> A1(0,0)<1;1,0> A3(0,0)<1;1,0>\n"
      "max (M1_NM,32) MM(4,0)<1> MM(4,0)<1;1,0> A5(0,0)<1;1,0>\n"
      "max (M1_NM,32) MM(4,0)<1> MM(4,0)<1;1,0> A7(0,0)<1;1,0>\n"
      "max (M1_NM,32) MM(5,0)<1> A1(1,0)<1;1,0> A3(1,0)<1;1,0>\n"
      "max (M1_NM,32) MM(5,0)<1> MM(5,0)<1;1,0> A5(1,0)<1;1,0>\n"
      "max (M1_NM,32) MM(5,0)<1> MM(5,0)<1;1,0> A7(1,0)<1;1,0>\n"
      "max (M1_NM,32) MM(6,0)<1> A1(2,0)<1;1,0> A3(2,0)<1;1,0>\n"
      "max (M1_NM,32) MM(6,0)<1> MM(6,0)<1;1,0> A5(2,0)<1;1,0>\n"
      "max (M1_NM,32) MM(6,0)<1> MM(6,0)<1;1,0> A7(2,0)<1;1,0>\n"
      "max (M1_NM,32) MM(7,0)<1> A1(3,0)<1;1,0> A3(3,0)<1;1,0>\n"
      "max (M1_NM,32) MM(7,0)<1> MM(7,0)<1;1,0> A5(3,0)<1;1,0>\n"
      "max (M1_NM,32) MM(7,0)<1> MM(7,0)<1;1,0> A7(3,0)<1;1,0>\n"
      "max (M1_NM,32) X1(0,0)<1> MM(0,0)<16;8,1> MM(0,8)<16;8,1>\n"
      "max (M1_NM,32) X1(1,0)<1> MM(2,0)<16;8,1> MM(2,8)<16;8,1>\n"
      "max (M1_NM,32) X1(2,0)<1> MM(4,0)<16;8,1> MM(4,8)<16;8,1>\n"
      "max (M1_NM,32) X1(3,0)<1> MM(6,0)<16;8,1> MM(6,8)<16;8,1>\n"
      "max (M1_NM,32) X2(0,0)<1> X1(0,0)<8;4,1> X1(0,4)<8;4,1>\n"
      "max (M1_NM,32) X2(1,0)<1> X1(2,0)<8;4,1> X1(2,4)<8;4,1>\n"
      "max (M1_NM,32) X3(0,0)<1> X2(0,0)<4;2,1> X2(0,2)<4;2,1>\n"
      "max (M1_NM,16) X4(0,0)<1> X3(0,0)<2;1,0> X3(0,1)<2;1,0>\n"
      "mov (M1_NM,16) TM(0,0)<1> X4(0,0)<1;1,0>\n"
      "}\n"
      : "=rw"(tmax)
      : "rw"(S[0]), "rw"(S[1]), "rw"(S[2]), "rw"(S[3]), "rw"(S[4]), "rw"(S[5]), "rw"(S[6]), "rw"(S[7]));
#else
  CUTE_INVALID_CONTROL_PATH("BF16-score row max requires Intel Xe SYCL");
#endif
}

// ---- Two 64-key panels per K-loop trip (the paired fixed-max pass). Same values as the single-panel helpers; the
// order of the instructions is what differs: a result is read eight instructions after it was written.

// PV of two panels: per O atom the two panels' BDPAS back to back, panel 1 first (the order in which two
// single-panel steps accumulate into that atom).
template <class MMA, class A1, class B1, class A2, class B2, class C>
CUTE_DEVICE void gemm_pv_pair(MMA const& mma, A1 const& a1, B1 const& b1, A2 const& a2, B2 const& b2, C&& c) {
  using namespace cute;
  constexpr int M = decltype(size<1>(a1))::value;
  constexpr int N = decltype(size<1>(b1))::value;
  static_assert(M == 2 && decltype(size<2>(a1))::value == 1);
  for_each(make_seq<M>{}, [&](auto m) {
    for_each(make_seq<N>{}, [&](auto n) {
      gemm(mma, c(_, m, n), a1(_, m, Int<0>{}), b1(_, n, Int<0>{}), c(_, m, n));
      gemm(mma, c(_, m, n), a2(_, m, Int<0>{}), b2(_, n, Int<0>{}), c(_, m, n));
    });
  });
}

// bf16s_exp_pack_rows_raw with two row pairs (eight SIMD32 chains) per step.
#define SAGE_RAW8_SAT(t, a, r, d) \
      "mad.sat (M1_NM,32) TT(" #t ",0)<1> (-)" #a "(" #r ",0)<1;1,0> CA(0,0)<0;1,0> DAV(" #d ",0)<1;1,0>\n"
#define SAGE_RAW8_BITS(p, t) \
      "mad (M1_NM,32) PR(" #p ",0)<1> TTU(" #t ",0)<1;1,0> IM(0,0)<0;1,0> IM(0,1)<0;1,0>\n"
#define SAGE_RAW8_STEP(oa, ob, a0, a2, a4, a6, ra, rb, da, db) \
      SAGE_RAW8_SAT(0, a0, ra, da) SAGE_RAW8_SAT(1, a2, ra, da) SAGE_RAW8_SAT(2, a4, ra, da) \
      SAGE_RAW8_SAT(3, a6, ra, da) SAGE_RAW8_SAT(4, a0, rb, db) SAGE_RAW8_SAT(5, a2, rb, db) \
      SAGE_RAW8_SAT(6, a4, rb, db) SAGE_RAW8_SAT(7, a6, rb, db) \
      SAGE_RAW8_BITS(0, 0) SAGE_RAW8_BITS(2, 1) SAGE_RAW8_BITS(1, 2) SAGE_RAW8_BITS(3, 3) \
      SAGE_RAW8_BITS(4, 4) SAGE_RAW8_BITS(6, 5) SAGE_RAW8_BITS(5, 6) SAGE_RAW8_BITS(7, 7) \
      "dnscl.bftoe2m1.mode0.rne (M1,16) C0.0 PR0.0 PR1.0 %%null.0\n" \
      "dnscl.bftoe2m1.mode2.rne (M1,16) C1.0 PR2.0 PR3.0 %%null.0\n" \
      "dnscl.bftoe2m1.mode0.rne (M1,16) C2.0 PR4.0 PR5.0 %%null.0\n" \
      "dnscl.bftoe2m1.mode2.rne (M1,16) C3.0 PR6.0 PR7.0 %%null.0\n" \
      "or (M1_NM,16) " #oa "(0,0)<1> C0(0,0)<1;1,0> C1(0,0)<1;1,0>\n" \
      "or (M1_NM,16) " #ob "(0,0)<1> C2(0,0)<1;1,0> C3(0,0)<1;1,0>\n"
template <class PackPair>
CUTE_DEVICE void bf16s_exp_pack_rows_raw8(BF16ScoreAtoms const& S, float da, float ca, PackPair&& pack_pair) {
#if defined(__SYCL_DEVICE_ONLY__)
  using Out = PackedE2M1PReorder::Mode02Output;
  Out o0, o1, o2, o3, o4, o5, o6, o7;
  asm volatile (
      "{\n"
      ".decl OUT0 v_type=G type=UD num_elts=16 alias=<%0,0>\n"
      ".decl OUT1 v_type=G type=UD num_elts=16 alias=<%1,0>\n"
      ".decl OUT2 v_type=G type=UD num_elts=16 alias=<%2,0>\n"
      ".decl OUT3 v_type=G type=UD num_elts=16 alias=<%3,0>\n"
      ".decl OUT4 v_type=G type=UD num_elts=16 alias=<%4,0>\n"
      ".decl OUT5 v_type=G type=UD num_elts=16 alias=<%5,0>\n"
      ".decl OUT6 v_type=G type=UD num_elts=16 alias=<%6,0>\n"
      ".decl OUT7 v_type=G type=UD num_elts=16 alias=<%7,0>\n"
      ".decl A0 v_type=G type=BF num_elts=128 alias=<%8,0>\n"
      ".decl A1 v_type=G type=BF num_elts=128 alias=<%9,0>\n"
      ".decl A2 v_type=G type=BF num_elts=128 alias=<%10,0>\n"
      ".decl A3 v_type=G type=BF num_elts=128 alias=<%11,0>\n"
      ".decl A4 v_type=G type=BF num_elts=128 alias=<%12,0>\n"
      ".decl A5 v_type=G type=BF num_elts=128 alias=<%13,0>\n"
      ".decl A6 v_type=G type=BF num_elts=128 alias=<%14,0>\n"
      ".decl A7 v_type=G type=BF num_elts=128 alias=<%15,0>\n"
      ".decl DAF v_type=G type=F num_elts=16 alias=<%16,0>\n"
      ".decl CAF v_type=G type=F num_elts=1 alias=<%17,0>\n"
      ".decl DA v_type=G type=BF num_elts=16\n"
      ".decl CA v_type=G type=BF num_elts=2\n"
      ".decl IM v_type=G type=UW num_elts=2\n"
      ".decl DAV v_type=G type=BF num_elts=256\n"
      ".decl TT v_type=G type=BF num_elts=256\n"
      ".decl TTU v_type=G type=UW num_elts=256 alias=<TT,0>\n"
      ".decl PR v_type=G type=UW num_elts=256\n"
      ".decl PR0 v_type=G type=UD num_elts=16 alias=<PR,0>\n"
      ".decl PR1 v_type=G type=UD num_elts=16 alias=<PR,64>\n"
      ".decl PR2 v_type=G type=UD num_elts=16 alias=<PR,128>\n"
      ".decl PR3 v_type=G type=UD num_elts=16 alias=<PR,192>\n"
      ".decl PR4 v_type=G type=UD num_elts=16 alias=<PR,256>\n"
      ".decl PR5 v_type=G type=UD num_elts=16 alias=<PR,320>\n"
      ".decl PR6 v_type=G type=UD num_elts=16 alias=<PR,384>\n"
      ".decl PR7 v_type=G type=UD num_elts=16 alias=<PR,448>\n"
      ".decl C0 v_type=G type=UD num_elts=16 align=wordx32\n"
      ".decl C1 v_type=G type=UD num_elts=16 align=wordx32\n"
      ".decl C2 v_type=G type=UD num_elts=16 align=wordx32\n"
      ".decl C3 v_type=G type=UD num_elts=16 align=wordx32\n"
      "mov (M1_NM,16) DA(0,0)<1> DAF(0,0)<1;1,0>\n"
      "mov (M1_NM,1) CA(0,0)<1> CAF(0,0)<0;1,0>\n"
      "mov (M1_NM,1) IM(0,0)<1> 0xFFF0:uw\n"
      "mov (M1_NM,1) IM(0,1)<1> 0x3100:uw\n"
      "mov (M1_NM,32) DAV(0,0)<1> DA(0,0)<1;16,0>\n"
      "mov (M1_NM,32) DAV(1,0)<1> DA(0,2)<1;16,0>\n"
      "mov (M1_NM,32) DAV(2,0)<1> DA(0,4)<1;16,0>\n"
      "mov (M1_NM,32) DAV(3,0)<1> DA(0,6)<1;16,0>\n"
      "mov (M1_NM,32) DAV(4,0)<1> DA(0,8)<1;16,0>\n"
      "mov (M1_NM,32) DAV(5,0)<1> DA(0,10)<1;16,0>\n"
      "mov (M1_NM,32) DAV(6,0)<1> DA(0,12)<1;16,0>\n"
      "mov (M1_NM,32) DAV(7,0)<1> DA(0,14)<1;16,0>\n"
      SAGE_RAW8_STEP(OUT0, OUT1, A0, A2, A4, A6, 0, 1, 0, 1)
      SAGE_RAW8_STEP(OUT2, OUT3, A0, A2, A4, A6, 2, 3, 2, 3)
      SAGE_RAW8_STEP(OUT4, OUT5, A1, A3, A5, A7, 0, 1, 4, 5)
      SAGE_RAW8_STEP(OUT6, OUT7, A1, A3, A5, A7, 2, 3, 6, 7)
      "}\n"
      : "=rw"(o0), "=rw"(o1), "=rw"(o2), "=rw"(o3), "=rw"(o4), "=rw"(o5), "=rw"(o6), "=rw"(o7)
      : "rw"(S[0]), "rw"(S[1]), "rw"(S[2]), "rw"(S[3]), "rw"(S[4]), "rw"(S[5]), "rw"(S[6]), "rw"(S[7]),
        "rw"(da), "rw.u"(ca));
  pack_pair(cute::Int<0>{}, o0); pack_pair(cute::Int<1>{}, o1); pack_pair(cute::Int<2>{}, o2);
  pack_pair(cute::Int<3>{}, o3); pack_pair(cute::Int<4>{}, o4); pack_pair(cute::Int<5>{}, o5);
  pack_pair(cute::Int<6>{}, o6); pack_pair(cute::Int<7>{}, o7);
#else
  CUTE_INVALID_CONTROL_PATH("BF16-score producer requires Intel Xe SYCL");
#endif
}
#undef SAGE_RAW8_STEP
#undef SAGE_RAW8_BITS
#undef SAGE_RAW8_SAT

// bf16s_row_max of two panels: a panel's eight per-row-pair chains advance together (a max reads the result written
// eight instructions earlier) and the lane folds of the two panels alternate, level by level. The de-interleave
// moves of a fold are written out, one temporary per move and a level's moves ahead of its maxes: IGC splits a
// strided max into two moves to one shared pair of temporaries with the max right behind them, and then
// schedules the chains two at a time.
#define SAGE_RM2_FIRST(mm, g, lo, hi, r) \
      "max (M1_NM,32) " #mm "(" #g ",0)<1> " #lo "(" #r ",0)<1;1,0> " #hi "(" #r ",0)<1;1,0>\n"
#define SAGE_RM2_NEXT(mm, g, src, r) \
      "max (M1_NM,32) " #mm "(" #g ",0)<1> " #mm "(" #g ",0)<1;1,0> " #src "(" #r ",0)<1;1,0>\n"
#define SAGE_RM2_CHAINS(mm, p) \
      SAGE_RM2_FIRST(mm, 0, p##0, p##2, 0) SAGE_RM2_FIRST(mm, 1, p##0, p##2, 1) SAGE_RM2_FIRST(mm, 2, p##0, p##2, 2) \
      SAGE_RM2_FIRST(mm, 3, p##0, p##2, 3) SAGE_RM2_FIRST(mm, 4, p##1, p##3, 0) SAGE_RM2_FIRST(mm, 5, p##1, p##3, 1) \
      SAGE_RM2_FIRST(mm, 6, p##1, p##3, 2) SAGE_RM2_FIRST(mm, 7, p##1, p##3, 3) \
      SAGE_RM2_NEXT(mm, 0, p##4, 0) SAGE_RM2_NEXT(mm, 1, p##4, 1) SAGE_RM2_NEXT(mm, 2, p##4, 2) \
      SAGE_RM2_NEXT(mm, 3, p##4, 3) SAGE_RM2_NEXT(mm, 4, p##5, 0) SAGE_RM2_NEXT(mm, 5, p##5, 1) \
      SAGE_RM2_NEXT(mm, 6, p##5, 2) SAGE_RM2_NEXT(mm, 7, p##5, 3) \
      SAGE_RM2_NEXT(mm, 0, p##6, 0) SAGE_RM2_NEXT(mm, 1, p##6, 1) SAGE_RM2_NEXT(mm, 2, p##6, 2) \
      SAGE_RM2_NEXT(mm, 3, p##6, 3) SAGE_RM2_NEXT(mm, 4, p##7, 0) SAGE_RM2_NEXT(mm, 5, p##7, 1) \
      SAGE_RM2_NEXT(mm, 6, p##7, 2) SAGE_RM2_NEXT(mm, 7, p##7, 3)
// Fold level n of panel s: L<s>n / H<s>n take the two halves of each group of lanes of the level above (as words),
// X<s>n their max.
#define SAGE_RM2_LEVEL(s, n, elts) \
      ".decl L" #s #n " v_type=G type=UW num_elts=" #elts "\n" \
      ".decl L" #s #n "F v_type=G type=BF num_elts=" #elts " alias=<L" #s #n ",0>\n" \
      ".decl H" #s #n " v_type=G type=UW num_elts=" #elts "\n" \
      ".decl H" #s #n "F v_type=G type=BF num_elts=" #elts " alias=<H" #s #n ",0>\n" \
      ".decl X" #s #n " v_type=G type=BF num_elts=" #elts "\n" \
      ".decl X" #s #n "W v_type=G type=UW num_elts=" #elts " alias=<X" #s #n ",0>\n"
#define SAGE_RM2_DECL(s) \
      ".decl M" #s " v_type=G type=BF num_elts=256\n" \
      ".decl M" #s "W v_type=G type=UW num_elts=256 alias=<M" #s ",0>\n" \
      SAGE_RM2_LEVEL(s, 1, 128) SAGE_RM2_LEVEL(s, 2, 64) SAGE_RM2_LEVEL(s, 3, 32) SAGE_RM2_LEVEL(s, 4, 16)
#define SAGE_RM2_SPLIT(n, dl, dh, d, src, r, v, w, off) \
      "mov (M1_NM," #n ") " #dl "(" #d ",0)<1> " #src "(" #r ",0)<" #v ";" #w ",1>\n" \
      "mov (M1_NM," #n ") " #dh "(" #d ",0)<1> " #src "(" #r "," #off ")<" #v ";" #w ",1>\n"
#define SAGE_RM2_MAX(n, x, lf, hf, d) \
      "max (M1_NM," #n ") " #x "(" #d ",0)<1> " #lf "(" #d ",0)<1;1,0> " #hf "(" #d ",0)<1;1,0>\n"
#define SAGE_RM2_SPLIT1(s) \
      SAGE_RM2_SPLIT(32, L##s##1, H##s##1, 0, M##s##W, 0, 16, 8, 8) SAGE_RM2_SPLIT(32, L##s##1, H##s##1, 1, M##s##W, 2, 16, 8, 8) \
      SAGE_RM2_SPLIT(32, L##s##1, H##s##1, 2, M##s##W, 4, 16, 8, 8) SAGE_RM2_SPLIT(32, L##s##1, H##s##1, 3, M##s##W, 6, 16, 8, 8)
#define SAGE_RM2_MAX1(s) \
      SAGE_RM2_MAX(32, X##s##1, L##s##1F, H##s##1F, 0) SAGE_RM2_MAX(32, X##s##1, L##s##1F, H##s##1F, 1) \
      SAGE_RM2_MAX(32, X##s##1, L##s##1F, H##s##1F, 2) SAGE_RM2_MAX(32, X##s##1, L##s##1F, H##s##1F, 3)
#define SAGE_RM2_SPLIT2(s) \
      SAGE_RM2_SPLIT(32, L##s##2, H##s##2, 0, X##s##1W, 0, 8, 4, 4) SAGE_RM2_SPLIT(32, L##s##2, H##s##2, 1, X##s##1W, 2, 8, 4, 4)
#define SAGE_RM2_MAX2(s) \
      SAGE_RM2_MAX(32, X##s##2, L##s##2F, H##s##2F, 0) SAGE_RM2_MAX(32, X##s##2, L##s##2F, H##s##2F, 1)
#define SAGE_RM2_SPLIT3(s) SAGE_RM2_SPLIT(32, L##s##3, H##s##3, 0, X##s##2W, 0, 4, 2, 2)
#define SAGE_RM2_MAX3(s) SAGE_RM2_MAX(32, X##s##3, L##s##3F, H##s##3F, 0)
#define SAGE_RM2_SPLIT4(s) \
      "mov (M1_NM,16) L" #s "4(0,0)<1> X" #s "3W(0,0)<2;1,0>\n" "mov (M1_NM,16) H" #s "4(0,0)<1> X" #s "3W(0,1)<2;1,0>\n"
#define SAGE_RM2_MAX4(s) SAGE_RM2_MAX(16, X##s##4, L##s##4F, H##s##4F, 0)
CUTE_DEVICE void bf16s_row_max_pair(float& tmax_a, float& tmax_b, BF16ScoreAtoms const& SA,
                                    BF16ScoreAtoms const& SB) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm (
      "{\n"
      ".decl A0 v_type=G type=BF num_elts=128 alias=<%2,0>\n"
      ".decl A1 v_type=G type=BF num_elts=128 alias=<%3,0>\n"
      ".decl A2 v_type=G type=BF num_elts=128 alias=<%4,0>\n"
      ".decl A3 v_type=G type=BF num_elts=128 alias=<%5,0>\n"
      ".decl A4 v_type=G type=BF num_elts=128 alias=<%6,0>\n"
      ".decl A5 v_type=G type=BF num_elts=128 alias=<%7,0>\n"
      ".decl A6 v_type=G type=BF num_elts=128 alias=<%8,0>\n"
      ".decl A7 v_type=G type=BF num_elts=128 alias=<%9,0>\n"
      ".decl B0 v_type=G type=BF num_elts=128 alias=<%10,0>\n"
      ".decl B1 v_type=G type=BF num_elts=128 alias=<%11,0>\n"
      ".decl B2 v_type=G type=BF num_elts=128 alias=<%12,0>\n"
      ".decl B3 v_type=G type=BF num_elts=128 alias=<%13,0>\n"
      ".decl B4 v_type=G type=BF num_elts=128 alias=<%14,0>\n"
      ".decl B5 v_type=G type=BF num_elts=128 alias=<%15,0>\n"
      ".decl B6 v_type=G type=BF num_elts=128 alias=<%16,0>\n"
      ".decl B7 v_type=G type=BF num_elts=128 alias=<%17,0>\n"
      ".decl TMA v_type=G type=F num_elts=16 alias=<%0,0>\n"
      ".decl TMB v_type=G type=F num_elts=16 alias=<%1,0>\n"
      SAGE_RM2_DECL(A) SAGE_RM2_DECL(B)
      SAGE_RM2_CHAINS(MA, A) SAGE_RM2_SPLIT1(A)
      SAGE_RM2_CHAINS(MB, B) SAGE_RM2_MAX1(A) SAGE_RM2_SPLIT1(B)
      SAGE_RM2_SPLIT2(A) SAGE_RM2_MAX1(B) SAGE_RM2_MAX2(A) SAGE_RM2_SPLIT2(B)
      SAGE_RM2_SPLIT3(A) SAGE_RM2_MAX2(B) SAGE_RM2_MAX3(A) SAGE_RM2_SPLIT3(B)
      SAGE_RM2_SPLIT4(A) SAGE_RM2_MAX3(B) SAGE_RM2_MAX4(A) SAGE_RM2_SPLIT4(B)
      "mov (M1_NM,16) TMA(0,0)<1> XA4(0,0)<1;1,0>\n"
      SAGE_RM2_MAX4(B)
      "mov (M1_NM,16) TMB(0,0)<1> XB4(0,0)<1;1,0>\n"
      "}\n"
      : "=rw"(tmax_a), "=rw"(tmax_b)
      : "rw"(SA[0]), "rw"(SA[1]), "rw"(SA[2]), "rw"(SA[3]), "rw"(SA[4]), "rw"(SA[5]), "rw"(SA[6]), "rw"(SA[7]),
        "rw"(SB[0]), "rw"(SB[1]), "rw"(SB[2]), "rw"(SB[3]), "rw"(SB[4]), "rw"(SB[5]), "rw"(SB[6]), "rw"(SB[7]));
#else
  CUTE_INVALID_CONTROL_PATH("BF16-score row max requires Intel Xe SYCL");
#endif
}
#undef SAGE_RM2_MAX4
#undef SAGE_RM2_SPLIT4
#undef SAGE_RM2_MAX3
#undef SAGE_RM2_SPLIT3
#undef SAGE_RM2_MAX2
#undef SAGE_RM2_SPLIT2
#undef SAGE_RM2_MAX1
#undef SAGE_RM2_SPLIT1
#undef SAGE_RM2_MAX
#undef SAGE_RM2_SPLIT
#undef SAGE_RM2_DECL
#undef SAGE_RM2_LEVEL
#undef SAGE_RM2_CHAINS
#undef SAGE_RM2_NEXT
#undef SAGE_RM2_FIRST

} // namespace sage_v3_online_p_mxfp4
