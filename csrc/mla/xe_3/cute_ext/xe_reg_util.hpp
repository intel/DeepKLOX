/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

// Upstream-ready Xe3P register-scheduling and SIMD32 float-scaling helpers.
// Target SYCL-TLA header: <cute/arch/xe_util.hpp>.

#include "../../../namespace_config.h"

#include <cute/config.hpp>
#include <cute/util/sycl_vec.hpp>
#include <sycl/sycl.hpp>

#include <cstdint>
#include <cstring>
#include <type_traits>

namespace FLASH_NAMESPACE {
namespace cute_ext {

// Pin a scalar (Broadcast=true, <0;1,0>) or per-lane (Broadcast=false, <1;1,0>)
// value into a dedicated full GRF so multiple consumers share one register.
template <bool Broadcast = true, typename T> CUTE_DEVICE T pin_grf(T val) {
  T pinned = val;
#if defined(__SYCL_DEVICE_ONLY__)
  if constexpr (std::is_same_v<T, float>) {
    static_assert(Broadcast);
    asm volatile("{\n"
                 ".decl DST v_type=G type=F num_elts=16 alias=<%0,0>\n"
                 "mov (M1_NM, 16) DST(0,0)<1> %1(0,0)<0;1,0>\n"
                 "}\n"
                 : "=rw"(pinned)
                 : "rw.u"(val));
  } else if constexpr (Broadcast) {
    asm volatile("{\n"
                 ".decl DST v_type=G type=UD num_elts=16 alias=<%0,0>\n"
                 "mov (M1_NM, 16) DST(0,0)<1> %1(0,0)<0;1,0>\n"
                 "}\n"
                 : "=rw"(pinned)
                 : "rw.u"(val));
  } else {
    asm volatile("{\n"
                 ".decl DST v_type=G type=UD num_elts=16 alias=<%0,0>\n"
                 ".decl SRC v_type=G type=UD num_elts=16 alias=<%1,0>\n"
                 "mov (M1_NM, 16) DST(0,0)<1> SRC(0,0)<1;1,0>\n"
                 "}\n"
                 : "=rw"(pinned)
                 : "rw"(val));
  }
#endif
  return pinned;
}

// Pin a 2-GRF uniform u32x2 constant once outside a tile loop so LLVM cannot
// rematerialize constant scale bytes before every BDPAS instruction.
CUTE_DEVICE cute::intel::vector_t<uint32_t, 2> pin_grf_u32x2(uint32_t val) {
  cute::intel::vector_t<uint32_t, 2> pinned{val, val};
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("{\n"
               ".decl DST v_type=G type=UD num_elts=32 alias=<%0,0>\n"
               "mov (M1_NM, 16) DST(0,0)<1> %1(0,0)<0;1,0>\n"
               "mov (M1_NM, 16) DST(1,0)<1> %1(0,0)<0;1,0>\n"
               "}\n"
               : "=rw"(pinned)
               : "rw.u"(val));
#endif
  return pinned;
}

// SIMD32 8-GRF float accumulator scaling helpers.
CUTE_DEVICE cute::intel::vector_t<uint32_t, 2> dup_f32_grf2(float fv) {
  cute::intel::vector_t<uint32_t, 2> f2{};
#if defined(__SYCL_DEVICE_ONLY__)
  asm("{\n"
      ".decl F2 v_type=G type=F num_elts=32 alias=<%0,0>\n"
      ".decl F  v_type=G type=F num_elts=16 alias=<%1,0>\n"
      "mov (M1_NM, 16) F2(0,0)<1> F(0,0)<1;1,0>\n"
      "mov (M1_NM, 16) F2(1,0)<1> F(0,0)<1;1,0>\n"
      "}\n"
      : "=rw"(f2)
      : "rw"(fv));
#else
  uint32_t bits = 0u;
  std::memcpy(&bits, &fv, sizeof(bits));
  f2[0] = bits;
  f2[1] = bits;
#endif
  return f2;
}

template <typename Float8Vec> CUTE_DEVICE void zero_f32_grf8(Float8Vec &v) {
  static_assert(sizeof(Float8Vec) == 32, "8 GRFs of float = 32 B/lane");
#if defined(__SYCL_DEVICE_ONLY__)
  asm("{\n"
      ".decl V v_type=G type=UD num_elts=128 alias=<%0,0>\n"
      "mov (M1_NM, 32) V(0,0)<1> 0x0:ud\n"
      "mov (M1_NM, 32) V(2,0)<1> 0x0:ud\n"
      "mov (M1_NM, 32) V(4,0)<1> 0x0:ud\n"
      "mov (M1_NM, 32) V(6,0)<1> 0x0:ud\n"
      "}\n"
      : "=rw"(v));
#else
  v = Float8Vec{};
#endif
}

template <typename Float8Vec>
CUTE_DEVICE void
scale_f32_grf8_dup(Float8Vec &v, const cute::intel::vector_t<uint32_t, 2> &f2) {
  static_assert(sizeof(Float8Vec) == 32, "8 GRFs of float = 32 B/lane");
#if defined(__SYCL_DEVICE_ONLY__)
  asm("{\n"
      ".decl V  v_type=G type=F num_elts=128 alias=<%0,0>\n"
      ".decl F2 v_type=G type=F num_elts=32  alias=<%1,0>\n"
      "mul (M1_NM, 32) V(0,0)<1> V(0,0)<1;1,0> F2(0,0)<1;1,0>\n"
      "mul (M1_NM, 32) V(2,0)<1> V(2,0)<1;1,0> F2(0,0)<1;1,0>\n"
      "mul (M1_NM, 32) V(4,0)<1> V(4,0)<1;1,0> F2(0,0)<1;1,0>\n"
      "mul (M1_NM, 32) V(6,0)<1> V(6,0)<1;1,0> F2(0,0)<1;1,0>\n"
      "}\n"
      : "+rw"(v)
      : "rw"(f2));
#else
  float fv = 0.0f;
  std::memcpy(&fv, &f2[0], sizeof(float));
  for (int m = 0; m < 8; ++m)
    v[m] *= fv;
#endif
}

CUTE_DEVICE uint32_t sg_ballot_8(sycl::sub_group sg, bool pred) {
  uint32_t mask = 0u;
  sycl::ext::oneapi::group_ballot(sg, pred).extract_bits(mask);
  return mask & 0xFFu;
}

// Compiler optimization barrier that keeps a register vector pinned in its
// GRFs instead of letting IGC re-materialize constant lanes per consumer.
template <typename T> CUTE_DEVICE void keep_in_grf(T &v) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm("" : "+rw"(v));
#else
  (void)v;
#endif
}

// Compiler dependency barrier that drains pending loads into 4 register pairs
// before a subsequent named-barrier arrive.
template <typename T>
CUTE_DEVICE void drain_regs_4(const T &v0, const T &v1, const T &v2,
                              const T &v3) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("" : : "rw"(v0), "rw"(v1), "rw"(v2), "rw"(v3) : "memory");
#else
  (void)v0;
  (void)v1;
  (void)v2;
  (void)v3;
#endif
}

// Transpose 8x16 u8 bytes packed as [4 dwords][8 lanes] -> [16 chunks][8 bytes]
// in 2 GRFs (upstream candidate for <cute/arch/reorder_xe.hpp>).
// Shifts each dword by 8 first so odd-byte lanes (1, 3) land at even offsets
// (0, 2), avoiding Xe3P's 3-inst odd-byte packed-dst expansion.
struct XE_TRANSPOSE_U8_8x16 {
  template <typename SrcVec4, typename DstVec2>
  CUTE_DEVICE static void copy(const SrcVec4 &src, DstVec2 &dst) {
    static_assert(sizeof(SrcVec4) == 16 && sizeof(DstVec2) == 8);
#if defined(__SYCL_DEVICE_ONLY__)
    // clang-format off
    asm("{\n"
        ".decl SRC_UD v_type=G type=UD num_elts=64 alias=<%1,0>\n"
        ".decl SRC_UB v_type=G type=UB num_elts=256 alias=<%1,0>\n"
        ".decl T_UD   v_type=G type=UD num_elts=32 align=GRF\n"
        ".decl T_UB   v_type=G type=UB num_elts=128 alias=<T_UD,0>\n"
        ".decl DST    v_type=G type=UB num_elts=128 alias=<%0,0>\n"
        "shr (M1_NM, 8) T_UD(0,0)<1> SRC_UD(0,0)<1;1,0> 8:uw\n"
        "shr (M1_NM, 8) T_UD(0,8)<1> SRC_UD(1,0)<1;1,0> 8:uw\n"
        "shr (M1_NM, 8) T_UD(1,0)<1> SRC_UD(2,0)<1;1,0> 8:uw\n"
        "shr (M1_NM, 8) T_UD(1,8)<1> SRC_UD(3,0)<1;1,0> 8:uw\n"
        "mov (M1_NM, 8) DST(0,0)<1>  SRC_UB(0,0)<4;1,0>\n"
        "mov (M1_NM, 8) DST(0,16)<1> SRC_UB(0,2)<4;1,0>\n"
        "mov (M1_NM, 8) DST(0,32)<1> SRC_UB(1,0)<4;1,0>\n"
        "mov (M1_NM, 8) DST(0,48)<1> SRC_UB(1,2)<4;1,0>\n"
        "mov (M1_NM, 8) DST(1,0)<1>  SRC_UB(2,0)<4;1,0>\n"
        "mov (M1_NM, 8) DST(1,16)<1> SRC_UB(2,2)<4;1,0>\n"
        "mov (M1_NM, 8) DST(1,32)<1> SRC_UB(3,0)<4;1,0>\n"
        "mov (M1_NM, 8) DST(1,48)<1> SRC_UB(3,2)<4;1,0>\n"
        "mov (M1_NM, 8) DST(0,8)<1>  T_UB(0,0)<4;1,0>\n"
        "mov (M1_NM, 8) DST(0,24)<1> T_UB(0,2)<4;1,0>\n"
        "mov (M1_NM, 8) DST(0,40)<1> T_UB(0,32)<4;1,0>\n"
        "mov (M1_NM, 8) DST(0,56)<1> T_UB(0,34)<4;1,0>\n"
        "mov (M1_NM, 8) DST(1,8)<1>  T_UB(1,0)<4;1,0>\n"
        "mov (M1_NM, 8) DST(1,24)<1> T_UB(1,2)<4;1,0>\n"
        "mov (M1_NM, 8) DST(1,40)<1> T_UB(1,32)<4;1,0>\n"
        "mov (M1_NM, 8) DST(1,56)<1> T_UB(1,34)<4;1,0>\n"
        "}\n"
        : "=rw"(dst)
        : "rw"(src));
    // clang-format on
#else
    (void)src;
    dst = DstVec2{};
#endif
  }
};

// Pack 16 per-lane FP32 values into 8 GRFs of interleaved BF16 pairs (VNNI-2
// packed format for DPAS A/B operands).
struct XE_PACK_F32x16_TO_BF16_VNNI {
  template <typename DstVec8>
  CUTE_DEVICE static void copy(const float (&src)[16], DstVec8 &dst) {
    static_assert(sizeof(DstVec8) == 32);
#if defined(__SYCL_DEVICE_ONLY__)
    // clang-format off
#define CUTE_XE_PPK(g, a, b)                                                   \
  "mov (M1_NM, 16) D(" #g ",0)<2> %" #a "(0,0)<1;1,0>\n"                       \
  "mov (M1_NM, 16) D(" #g ",1)<2> %" #b "(0,0)<1;1,0>\n"
    asm("{\n"
        ".decl D v_type=G type=bf num_elts=256 alias=<%0,0>\n"
        CUTE_XE_PPK(0, 1, 2) CUTE_XE_PPK(1, 3, 4)
        CUTE_XE_PPK(2, 5, 6) CUTE_XE_PPK(3, 7, 8)
        CUTE_XE_PPK(4, 9, 10) CUTE_XE_PPK(5, 11, 12)
        CUTE_XE_PPK(6, 13, 14) CUTE_XE_PPK(7, 15, 16)
        "}\n"
        : "=rw"(dst)
        : "rw"(src[0]), "rw"(src[1]), "rw"(src[2]), "rw"(src[3]),
          "rw"(src[4]), "rw"(src[5]), "rw"(src[6]), "rw"(src[7]),
          "rw"(src[8]), "rw"(src[9]), "rw"(src[10]), "rw"(src[11]),
          "rw"(src[12]), "rw"(src[13]), "rw"(src[14]), "rw"(src[15]));
#undef CUTE_XE_PPK
    // clang-format on
#else
    (void)src;
    dst = DstVec8{};
#endif
  }
};

// Interleave two 512 B BF16 tiles (16x16 each) into a 1024 B VNNI-2 BF16 tile
// for DPAS B-operand consumption (upstream candidate for reorder_xe.hpp).
struct XE_INTERLEAVE_BF16_VNNI {
  template <typename SrcVec8, typename DstVec16>
  CUTE_DEVICE static void copy(const SrcVec8 &ka, const SrcVec8 &kb,
                               DstVec16 &dst) {
    static_assert(sizeof(SrcVec8) == 32 && sizeof(DstVec16) == 64);
#if defined(__SYCL_DEVICE_ONLY__)
    // clang-format off
#define CUTE_XE_VIL(d, S, g)                                                   \
  "mov (M1_NM, 16) VT(" #d ",0)<2> " #S "(" #g ",0)<1;1,0>\n"                  \
  "mov (M1_NM, 16) VT(" #d ",1)<2> " #S "(" #g ",16)<1;1,0>\n"
    asm volatile(
        "{\n"
        ".decl KA v_type=G type=UW num_elts=256 alias=<%1,0>\n"
        ".decl KB v_type=G type=UW num_elts=256 alias=<%2,0>\n"
        ".decl VT v_type=G type=UW num_elts=512 alias=<%0,0>\n"
        CUTE_XE_VIL(0, KA, 0) CUTE_XE_VIL(1, KA, 1)
        CUTE_XE_VIL(2, KA, 2) CUTE_XE_VIL(3, KA, 3)
        CUTE_XE_VIL(4, KB, 0) CUTE_XE_VIL(5, KB, 1)
        CUTE_XE_VIL(6, KB, 2) CUTE_XE_VIL(7, KB, 3)
        CUTE_XE_VIL(8, KA, 4) CUTE_XE_VIL(9, KA, 5)
        CUTE_XE_VIL(10, KA, 6) CUTE_XE_VIL(11, KA, 7)
        CUTE_XE_VIL(12, KB, 4) CUTE_XE_VIL(13, KB, 5)
        CUTE_XE_VIL(14, KB, 6) CUTE_XE_VIL(15, KB, 7)
        "}\n"
        : "=rw"(dst)
        : "rw"(ka), "rw"(kb));
#undef CUTE_XE_VIL
    // clang-format on
#else
    (void)ka;
    (void)kb;
    dst = DstVec16{};
#endif
  }
};

// Multiply each of the 8 SIMD16 rows of `src` by the per-key FP32 scale from
// lane [0..7] of GRF BlockIdx of `sc`, assigning (FirstGroup=true) or
// accumulating (FirstGroup=false) into `dst`.
template <bool FirstGroup, int BlockIdx> struct XE_SCALE_ACC_ROW_F32x8 {
  template <typename AccVec8, typename ScaleVec4>
  CUTE_DEVICE static void apply(AccVec8 &dst, const AccVec8 &src,
                                const ScaleVec4 &sc) {
    static_assert(sizeof(AccVec8) == 32 && sizeof(ScaleVec4) == 16);
#if defined(__SYCL_DEVICE_ONLY__)
    // clang-format off
#define CUTE_XE_V32_MUL(r)                                                     \
  "mul (M1_NM, 16) DST(" #r ",0)<1> SRC(" #r ",0)<1;1,0> SC(0," #r ")<0;1,0>\n"
#define CUTE_XE_V32_MAD(r)                                                     \
  "mad (M1_NM, 16) DST(" #r ",0)<1> SRC(" #r ",0)<1;1,0> SC(0," #r             \
  ")<0;1,0> DST(" #r ",0)<1;1,0>\n"
    if constexpr (FirstGroup) {
      asm("{\n"
          ".decl DST v_type=G type=F num_elts=128 alias=<%0,0>\n"
          ".decl SRC v_type=G type=F num_elts=128 alias=<%1,0>\n"
          ".decl SC  v_type=G type=F num_elts=16  alias=<%2,%3>\n"
          CUTE_XE_V32_MUL(0) CUTE_XE_V32_MUL(1)
          CUTE_XE_V32_MUL(2) CUTE_XE_V32_MUL(3)
          CUTE_XE_V32_MUL(4) CUTE_XE_V32_MUL(5)
          CUTE_XE_V32_MUL(6) CUTE_XE_V32_MUL(7)
          "}\n"
          : "=rw"(dst)
          : "rw"(src), "rw"(sc), "P"(BlockIdx * 64));
    } else {
      asm("{\n"
          ".decl DST v_type=G type=F num_elts=128 alias=<%0,0>\n"
          ".decl SRC v_type=G type=F num_elts=128 alias=<%1,0>\n"
          ".decl SC  v_type=G type=F num_elts=16  alias=<%2,%3>\n"
          CUTE_XE_V32_MAD(0) CUTE_XE_V32_MAD(1)
          CUTE_XE_V32_MAD(2) CUTE_XE_V32_MAD(3)
          CUTE_XE_V32_MAD(4) CUTE_XE_V32_MAD(5)
          CUTE_XE_V32_MAD(6) CUTE_XE_V32_MAD(7)
          "}\n"
          : "+rw"(dst)
          : "rw"(src), "rw"(sc), "P"(BlockIdx * 64));
    }
#undef CUTE_XE_V32_MUL
#undef CUTE_XE_V32_MAD
    // clang-format on
#else
    (void)dst;
    (void)src;
    (void)sc;
#endif
  }
};

// Add a per-row broadcast float from lane [0..7] of GRF BlockIdx of `bias` to
// each of the 8 SIMD16 rows of `acc`.
template <int BlockIdx> struct XE_ADD_ROW_BIAS_F32x8 {
  template <typename AccVec8, typename BiasVec4>
  CUTE_DEVICE static void apply(AccVec8 &acc, const BiasVec4 &bias) {
    static_assert(sizeof(AccVec8) == 32 && sizeof(BiasVec4) == 16);
#if defined(__SYCL_DEVICE_ONLY__)
    // clang-format off
#define CUTE_XE_BI_ADD(r)                                                      \
  "add (M1_NM, 16) %0(" #r ",0)<1> %0(" #r ",0)<1;1,0> BI(0," #r ")<0;1,0>\n"
    asm volatile("{\n"
                 ".decl BI v_type=G type=F num_elts=16 alias=<%1,%2>\n"
                 CUTE_XE_BI_ADD(0) CUTE_XE_BI_ADD(1)
                 CUTE_XE_BI_ADD(2) CUTE_XE_BI_ADD(3)
                 CUTE_XE_BI_ADD(4) CUTE_XE_BI_ADD(5)
                 CUTE_XE_BI_ADD(6) CUTE_XE_BI_ADD(7)
                 "}\n"
                 : "+rw"(acc)
                 : "rw"(bias), "P"(BlockIdx * 64));
#undef CUTE_XE_BI_ADD
    // clang-format on
#else
    (void)acc;
    (void)bias;
#endif
  }
};

// Pack 2 x 32 BF16 chunks (64 B each, at SrcByteOffA and SrcByteOffB in each of
// 8 rows) directly into SLM BF16 layout ([d 0..15] in GRFs 0..3, [d 16..31] in
// GRFs 4..7) under per-key mask with zero extra GRF shuffles, and store both
// 512 B blocks to SLM. Works for both 512 B half-rows (u32x8) and 128 B RoPE
// tails (u32x2).
template <int SrcByteOffA, int SrcByteOffB, int SlmByteOffA, int SlmByteOffB>
struct XE_PACK_MASKED_BF16_2CHUNKS_TO_SLM {
  template <typename RowVec>
  CUTE_DEVICE static void
  copy(const RowVec &r0, const RowVec &r1, const RowVec &r2, const RowVec &r3,
       const RowVec &r4, const RowVec &r5, const RowVec &r6, const RowVec &r7,
       uint32_t mask, uint32_t dst) {
    static_assert(sizeof(RowVec) == 8 || sizeof(RowVec) == 32);
#if defined(__SYCL_DEVICE_ONLY__)
    // clang-format off
#define CUTE_XE_BF_ROWA(idx, op)                                               \
  ".decl RA" #idx " v_type=G type=UD num_elts=16 alias=<%" #op ",%10>\n"
#define CUTE_XE_BF_ROWB(idx, op)                                               \
  ".decl RB" #idx " v_type=G type=UD num_elts=16 alias=<%" #op ",%11>\n"
#define CUTE_XE_BF_PKA(idx, g0, g1, s)                                         \
  "and (M1_NM, 8) CVA(" #g0 "," #s ")<1> RA" #idx                              \
  "(0,0)<1;1,0> %8(0," #idx ")<0;1,0>\n"                                       \
  "and (M1_NM, 8) CVA(" #g1 "," #s ")<1> RA" #idx                              \
  "(0,8)<1;1,0> %8(0," #idx ")<0;1,0>\n"
#define CUTE_XE_BF_PKB(idx, g0, g1, s)                                         \
  "and (M1_NM, 8) CVB(" #g0 "," #s ")<1> RB" #idx                              \
  "(0,0)<1;1,0> %8(0," #idx ")<0;1,0>\n"                                       \
  "and (M1_NM, 8) CVB(" #g1 "," #s ")<1> RB" #idx                              \
  "(0,8)<1;1,0> %8(0," #idx ")<0;1,0>\n"
    asm volatile(
        "{\n"
        CUTE_XE_BF_ROWA(0, 0) CUTE_XE_BF_ROWA(1, 1)
        CUTE_XE_BF_ROWA(2, 2) CUTE_XE_BF_ROWA(3, 3)
        CUTE_XE_BF_ROWA(4, 4) CUTE_XE_BF_ROWA(5, 5)
        CUTE_XE_BF_ROWA(6, 6) CUTE_XE_BF_ROWA(7, 7)
        CUTE_XE_BF_ROWB(0, 0) CUTE_XE_BF_ROWB(1, 1)
        CUTE_XE_BF_ROWB(2, 2) CUTE_XE_BF_ROWB(3, 3)
        CUTE_XE_BF_ROWB(4, 4) CUTE_XE_BF_ROWB(5, 5)
        CUTE_XE_BF_ROWB(6, 6) CUTE_XE_BF_ROWB(7, 7)
        ".decl CVA v_type=G type=UD num_elts=128 align=wordx32\n"
        ".decl CVB v_type=G type=UD num_elts=128 align=wordx32\n"
        CUTE_XE_BF_PKA(0, 0, 4, 0) CUTE_XE_BF_PKA(1, 0, 4, 8)
        CUTE_XE_BF_PKA(2, 1, 5, 0) CUTE_XE_BF_PKA(3, 1, 5, 8)
        CUTE_XE_BF_PKA(4, 2, 6, 0) CUTE_XE_BF_PKA(5, 2, 6, 8)
        CUTE_XE_BF_PKA(6, 3, 7, 0) CUTE_XE_BF_PKA(7, 3, 7, 8)
        CUTE_XE_BF_PKB(0, 0, 4, 0) CUTE_XE_BF_PKB(1, 0, 4, 8)
        CUTE_XE_BF_PKB(2, 1, 5, 0) CUTE_XE_BF_PKB(3, 1, 5, 8)
        CUTE_XE_BF_PKB(4, 2, 6, 0) CUTE_XE_BF_PKB(5, 2, 6, 8)
        CUTE_XE_BF_PKB(6, 3, 7, 0) CUTE_XE_BF_PKB(7, 3, 7, 8)
        "lsc_store.slm (M1_NM, 1) flat[%9+%12]:a32 CVA:d64x64t\n"
        "lsc_store.slm (M1_NM, 1) flat[%9+%13]:a32 CVB:d64x64t\n"
        "}\n"
        :
        : "rw"(r0), "rw"(r1), "rw"(r2), "rw"(r3),
          "rw"(r4), "rw"(r5), "rw"(r6), "rw"(r7),
          "rw"(mask), "rw"(dst), "P"(SrcByteOffA), "P"(SrcByteOffB),
          "P"(SlmByteOffA), "P"(SlmByteOffB)
        : "memory");
#undef CUTE_XE_BF_ROWA
#undef CUTE_XE_BF_ROWB
#undef CUTE_XE_BF_PKA
#undef CUTE_XE_BF_PKB
    // clang-format on
#else
    (void)r0;
    (void)r1;
    (void)r2;
    (void)r3;
    (void)r4;
    (void)r5;
    (void)r6;
    (void)r7;
    (void)mask;
    (void)dst;
#endif
  }
};

// Mask and pack 8 rows' 64-byte slices (2 x 32 B chunks at ByteOff) into two
// 4-GRF packed BDPAS A-operand tiles (pka, pkb), zeroing invalid rows via mask.
template <int ByteOff> struct XE_PACK_MASKED_ROWS_2x4GRF {
  template <typename RowVec, typename OutVec4>
  CUTE_DEVICE static void
  copy(const RowVec &r0, const RowVec &r1, const RowVec &r2, const RowVec &r3,
       const RowVec &r4, const RowVec &r5, const RowVec &r6, const RowVec &r7,
       uint32_t mask, OutVec4 &pka, OutVec4 &pkb) {
    static_assert(
        (sizeof(RowVec) == 8 || sizeof(RowVec) == 16 || sizeof(RowVec) == 32) &&
        sizeof(OutVec4) == 16);
#if defined(__SYCL_DEVICE_ONLY__)
    // clang-format off
#define CUTE_XE_LROW(idx, op)                                                  \
  ".decl R" #idx " v_type=G type=UD num_elts=16 alias=<%" #op ",%11>\n"
#define CUTE_XE_LPKA(idx, br, bs)                                              \
  "and (M1_NM, 8) PKA(" #br "," #bs ")<1> R" #idx                              \
  "(0,0)<1;1,0> %10(0," #idx ")<0;1,0>\n"
#define CUTE_XE_LPKB(idx, br, bs)                                              \
  "and (M1_NM, 8) PKB(" #br "," #bs ")<1> R" #idx                              \
  "(0,8)<1;1,0> %10(0," #idx ")<0;1,0>\n"
    asm volatile(
        "{\n"
        CUTE_XE_LROW(0, 2) CUTE_XE_LROW(1, 3) CUTE_XE_LROW(2, 4) CUTE_XE_LROW(3, 5)
        CUTE_XE_LROW(4, 6) CUTE_XE_LROW(5, 7) CUTE_XE_LROW(6, 8) CUTE_XE_LROW(7, 9)
        ".decl PKA v_type=G type=UD num_elts=64 alias=<%0,0>\n"
        ".decl PKB v_type=G type=UD num_elts=64 alias=<%1,0>\n"
        CUTE_XE_LPKA(0, 0, 0) CUTE_XE_LPKA(1, 0, 8)
        CUTE_XE_LPKA(2, 1, 0) CUTE_XE_LPKA(3, 1, 8)
        CUTE_XE_LPKA(4, 2, 0) CUTE_XE_LPKA(5, 2, 8)
        CUTE_XE_LPKA(6, 3, 0) CUTE_XE_LPKA(7, 3, 8)
        CUTE_XE_LPKB(0, 0, 0) CUTE_XE_LPKB(1, 0, 8)
        CUTE_XE_LPKB(2, 1, 0) CUTE_XE_LPKB(3, 1, 8)
        CUTE_XE_LPKB(4, 2, 0) CUTE_XE_LPKB(5, 2, 8)
        CUTE_XE_LPKB(6, 3, 0) CUTE_XE_LPKB(7, 3, 8)
        "}\n"
        : "=rw"(pka), "=rw"(pkb)
        : "rw"(r0), "rw"(r1), "rw"(r2), "rw"(r3),
          "rw"(r4), "rw"(r5), "rw"(r6), "rw"(r7),
          "rw"(mask), "P"(ByteOff));
#undef CUTE_XE_LROW
#undef CUTE_XE_LPKA
#undef CUTE_XE_LPKB
    // clang-format on
#else
    (void)r0;
    (void)r1;
    (void)r2;
    (void)r3;
    (void)r4;
    (void)r5;
    (void)r6;
    (void)r7;
    (void)mask;
    pka = pkb = OutVec4{};
#endif
  }
};

// Pack 8 MXFP4 rows' paired 16-byte chunks (Chunk C at ByteOffA and Chunk C+4
// at ByteOffA + 64) into one 4-GRF BDPAS A-operand tile (8 rows x 32 B/row =
// 64 E2M1 values/row), zeroing invalid rows via mask. Pairing C with C+4 aligns
// directly with XE_TRANSPOSE_U8_8x16 output (chunk C at +0, chunk C+4 at +32)
// and lets each row read both 4-dword chunks in one 2D region `<16;4,1>`.
template <int ByteOffA> struct XE_PACK_MASKED_MXFP4_PAIR {
  template <typename RowVec, typename OutVec4>
  CUTE_DEVICE static void
  copy(const RowVec &r0, const RowVec &r1, const RowVec &r2, const RowVec &r3,
       const RowVec &r4, const RowVec &r5, const RowVec &r6, const RowVec &r7,
       uint32_t mask, OutVec4 &pk) {
    static_assert((sizeof(RowVec) == 16 || sizeof(RowVec) == 32) &&
                  sizeof(OutVec4) == 16);
#if defined(__SYCL_DEVICE_ONLY__)
    // clang-format off
#define CUTE_XE_M4R(idx, op)                                                   \
  ".decl R" #idx " v_type=G type=UD num_elts=20 alias=<%" #op ",%10>\n"
#define CUTE_XE_M4P(idx, br, bs)                                               \
  "and (M1_NM, 8) PK(" #br "," #bs ")<1> R" #idx                               \
  "(0,0)<16;4,1> %9(0," #idx ")<0;1,0>\n"
    asm volatile(
        "{\n"
        CUTE_XE_M4R(0, 1) CUTE_XE_M4R(1, 2) CUTE_XE_M4R(2, 3) CUTE_XE_M4R(3, 4)
        CUTE_XE_M4R(4, 5) CUTE_XE_M4R(5, 6) CUTE_XE_M4R(6, 7) CUTE_XE_M4R(7, 8)
        ".decl PK v_type=G type=UD num_elts=64 alias=<%0,0>\n"
        CUTE_XE_M4P(0, 0, 0) CUTE_XE_M4P(1, 0, 8)
        CUTE_XE_M4P(2, 1, 0) CUTE_XE_M4P(3, 1, 8)
        CUTE_XE_M4P(4, 2, 0) CUTE_XE_M4P(5, 2, 8)
        CUTE_XE_M4P(6, 3, 0) CUTE_XE_M4P(7, 3, 8)
        "}\n"
        : "=rw"(pk)
        : "rw"(r0), "rw"(r1), "rw"(r2), "rw"(r3),
          "rw"(r4), "rw"(r5), "rw"(r6), "rw"(r7),
          "rw"(mask), "P"(ByteOffA));
#undef CUTE_XE_M4R
#undef CUTE_XE_M4P
    // clang-format on
#else
    (void)r0;
    (void)r1;
    (void)r2;
    (void)r3;
    (void)r4;
    (void)r5;
    (void)r6;
    (void)r7;
    (void)mask;
    pk = OutVec4{};
#endif
  }
};

// Multiply each of the 8 SIMD16 rows of `acc` by the scalar float in lane
// [0..7] at byte offset GroupIdx * 32 of `scale`.
template <int GroupIdx> struct XE_MUL_ROW_SCALE_F32x8 {
  template <typename AccVec8, typename ScaleVec>
  CUTE_DEVICE static void apply(AccVec8 &acc, const ScaleVec &scale) {
    static_assert(sizeof(AccVec8) == 32);
#if defined(__SYCL_DEVICE_ONLY__)
    // clang-format off
#define CUTE_XE_SC_MUL(r)                                                      \
  "mul (M1_NM, 16) %0(" #r ",0)<1> %0(" #r ",0)<1;1,0> FA(0," #r ")<0;1,0>\n"
    asm volatile("{\n"
                 ".decl FA v_type=G type=F num_elts=8 alias=<%1,%2>\n"
                 CUTE_XE_SC_MUL(0) CUTE_XE_SC_MUL(1)
                 CUTE_XE_SC_MUL(2) CUTE_XE_SC_MUL(3)
                 CUTE_XE_SC_MUL(4) CUTE_XE_SC_MUL(5)
                 CUTE_XE_SC_MUL(6) CUTE_XE_SC_MUL(7)
                 "}\n"
                 : "+rw"(acc)
                 : "rw"(scale), "P"(GroupIdx * 32));
#undef CUTE_XE_SC_MUL
    // clang-format on
#else
    (void)acc;
    (void)scale;
#endif
  }
};

// Merge two 8-row FP32 tiles: acc[r] = acc[r] * scale0[r] + other[r] *
// scale1[r] using scalar row scales at byte offset GroupIdx * 32.
template <int GroupIdx> struct XE_MERGE_ROW_SCALE_F32x8 {
  template <typename AccVec8, typename ScaleVec>
  CUTE_DEVICE static void apply(AccVec8 &acc, const AccVec8 &other,
                                const ScaleVec &scale0,
                                const ScaleVec &scale1) {
    static_assert(sizeof(AccVec8) == 32);
#if defined(__SYCL_DEVICE_ONLY__)
    // clang-format off
#define CUTE_XE_MRG(r)                                                         \
  "mul (M1_NM, 16) %0(" #r ",0)<1> %0(" #r ",0)<1;1,0> F0(0," #r ")<0;1,0>\n"  \
  "mad (M1_NM, 16) %0(" #r ",0)<1> %1(" #r ",0)<1;1,0> F1(0," #r               \
  ")<0;1,0> %0(" #r ",0)<1;1,0>\n"
    asm volatile("{\n"
                 ".decl F0 v_type=G type=F num_elts=8 alias=<%2,%4>\n"
                 ".decl F1 v_type=G type=F num_elts=8 alias=<%3,%4>\n"
                 CUTE_XE_MRG(0) CUTE_XE_MRG(1)
                 CUTE_XE_MRG(2) CUTE_XE_MRG(3)
                 CUTE_XE_MRG(4) CUTE_XE_MRG(5)
                 CUTE_XE_MRG(6) CUTE_XE_MRG(7)
                 "}\n"
                 : "+rw"(acc)
                 : "rw"(other), "rw"(scale0), "rw"(scale1), "P"(GroupIdx * 32));
#undef CUTE_XE_MRG
    // clang-format on
#else
    (void)acc;
    (void)other;
    (void)scale0;
    (void)scale1;
#endif
  }
};

// Convert and pack two 8x16 FP32 tiles (lo = cols 0..15, hi = cols 16..31)
// into one 8x32 BF16 block (8 GRFs) formatted for cute::XE_STORE_2D<16, 8, 32>.
struct XE_PACK_2xF32x8_TO_BF16_8x32 {
  template <typename FloatVec8, typename Bf16Vec16>
  CUTE_DEVICE static void copy(const FloatVec8 &lo, const FloatVec8 &hi,
                               Bf16Vec16 &dst) {
    static_assert(sizeof(FloatVec8) == 32 && sizeof(Bf16Vec16) == 32);
    using ElemT = std::remove_cv_t<std::remove_reference_t<decltype(dst[0])>>;
    CUTE_UNROLL
    for (int r = 0; r < 8; ++r) {
      dst[2 * r + 0] =
          sycl::bit_cast<ElemT>(sycl::ext::oneapi::bfloat16(lo[r]));
      dst[2 * r + 1] =
          sycl::bit_cast<ElemT>(sycl::ext::oneapi::bfloat16(hi[r]));
    }
  }
};

// De-interleave an 8-GRF BF16 tile (16x16 from scattered d32x8 SLM load) into
// two 4-GRF BF16 VNNI-2 A-operand tiles (lo, hi).
struct XE_DEINTERLEAVE_BF16_VNNI {
  template <typename SrcVec8, typename DstVec4>
  CUTE_DEVICE static void copy(const SrcVec8 &src, DstVec4 &lo, DstVec4 &hi) {
    static_assert(sizeof(SrcVec8) == 32 && sizeof(DstVec4) == 16);
#if defined(__SYCL_DEVICE_ONLY__)
    asm("{\n"
        ".decl SRC_UW v_type=G type=UW num_elts=256 alias=<%2,0>\n"
        ".decl LO_UW  v_type=G type=UW num_elts=128 alias=<%0,0>\n"
        ".decl HI_UW  v_type=G type=UW num_elts=128 alias=<%1,0>\n"
        "mov (M1_NM, 16) LO_UW(0,0)<1>  SRC_UW(0,0)<2;1,0>\n"
        "mov (M1_NM, 16) LO_UW(1,0)<1>  SRC_UW(1,0)<2;1,0>\n"
        "mov (M1_NM, 16) LO_UW(2,0)<1>  SRC_UW(2,0)<2;1,0>\n"
        "mov (M1_NM, 16) LO_UW(3,0)<1>  SRC_UW(3,0)<2;1,0>\n"
        "mov (M1_NM, 16) HI_UW(0,0)<1>  SRC_UW(4,0)<2;1,0>\n"
        "mov (M1_NM, 16) HI_UW(1,0)<1>  SRC_UW(5,0)<2;1,0>\n"
        "mov (M1_NM, 16) HI_UW(2,0)<1>  SRC_UW(6,0)<2;1,0>\n"
        "mov (M1_NM, 16) HI_UW(3,0)<1>  SRC_UW(7,0)<2;1,0>\n"
        "mov (M1_NM, 16) LO_UW(0,16)<1> SRC_UW(0,1)<2;1,0>\n"
        "mov (M1_NM, 16) LO_UW(1,16)<1> SRC_UW(1,1)<2;1,0>\n"
        "mov (M1_NM, 16) LO_UW(2,16)<1> SRC_UW(2,1)<2;1,0>\n"
        "mov (M1_NM, 16) LO_UW(3,16)<1> SRC_UW(3,1)<2;1,0>\n"
        "mov (M1_NM, 16) HI_UW(0,16)<1> SRC_UW(4,1)<2;1,0>\n"
        "mov (M1_NM, 16) HI_UW(1,16)<1> SRC_UW(5,1)<2;1,0>\n"
        "mov (M1_NM, 16) HI_UW(2,16)<1> SRC_UW(6,1)<2;1,0>\n"
        "mov (M1_NM, 16) HI_UW(3,16)<1> SRC_UW(7,1)<2;1,0>\n"
        "}\n"
        : "=rw"(lo), "=rw"(hi)
        : "rw"(src));
#else
    (void)src;
    lo = hi = DstVec4{};
#endif
  }
};

// Scale two 8-GRF FP32 tiles by a duplicated 2-GRF scale vector and pack into
// 8 GRFs of interleaved BF16 pairs.
struct XE_SCALE_PACK_2xF32x8_TO_BF16_VNNI {
  template <typename FloatVec8, typename ScaleVec2, typename DstVec8>
  CUTE_DEVICE static void copy(const FloatVec8 &o0, const FloatVec8 &o1,
                               const ScaleVec2 &n2_val, DstVec8 &dst) {
    static_assert(sizeof(FloatVec8) == 32 && sizeof(ScaleVec2) == 8 &&
                  sizeof(DstVec8) == 32);
#if defined(__SYCL_DEVICE_ONLY__)
    asm("{\n"
        ".decl PK_BF v_type=G type=BF num_elts=256 alias=<%0,0>\n"
        ".decl O0_F  v_type=G type=F  num_elts=128 alias=<%1,0>\n"
        ".decl O1_F  v_type=G type=F  num_elts=128 alias=<%2,0>\n"
        ".decl N2_F  v_type=G type=F  num_elts=32  alias=<%3,0>\n"
        ".decl PT0   v_type=G type=F  num_elts=32  align=GRF\n"
        ".decl PT1   v_type=G type=F  num_elts=32  align=GRF\n"
        ".decl PT2   v_type=G type=F  num_elts=32  align=GRF\n"
        ".decl PT3   v_type=G type=F  num_elts=32  align=GRF\n"
        ".decl PT4   v_type=G type=F  num_elts=32  align=GRF\n"
        ".decl PT5   v_type=G type=F  num_elts=32  align=GRF\n"
        ".decl PT6   v_type=G type=F  num_elts=32  align=GRF\n"
        ".decl PT7   v_type=G type=F  num_elts=32  align=GRF\n"
        "mul (M1_NM, 32) PT0(0,0)<1> O0_F(0,0)<1;1,0> N2_F(0,0)<1;1,0>\n"
        "mul (M1_NM, 32) PT1(0,0)<1> O0_F(2,0)<1;1,0> N2_F(0,0)<1;1,0>\n"
        "mul (M1_NM, 32) PT2(0,0)<1> O0_F(4,0)<1;1,0> N2_F(0,0)<1;1,0>\n"
        "mul (M1_NM, 32) PT3(0,0)<1> O0_F(6,0)<1;1,0> N2_F(0,0)<1;1,0>\n"
        "mul (M1_NM, 32) PT4(0,0)<1> O1_F(0,0)<1;1,0> N2_F(0,0)<1;1,0>\n"
        "mul (M1_NM, 32) PT5(0,0)<1> O1_F(2,0)<1;1,0> N2_F(0,0)<1;1,0>\n"
        "mul (M1_NM, 32) PT6(0,0)<1> O1_F(4,0)<1;1,0> N2_F(0,0)<1;1,0>\n"
        "mul (M1_NM, 32) PT7(0,0)<1> O1_F(6,0)<1;1,0> N2_F(0,0)<1;1,0>\n"
        "mov (M1_NM, 16) PK_BF(0,0)<2> PT0(0,0)<1;1,0>\n"
        "mov (M1_NM, 16) PK_BF(1,0)<2> PT1(0,0)<1;1,0>\n"
        "mov (M1_NM, 16) PK_BF(2,0)<2> PT2(0,0)<1;1,0>\n"
        "mov (M1_NM, 16) PK_BF(3,0)<2> PT3(0,0)<1;1,0>\n"
        "mov (M1_NM, 16) PK_BF(4,0)<2> PT4(0,0)<1;1,0>\n"
        "mov (M1_NM, 16) PK_BF(5,0)<2> PT5(0,0)<1;1,0>\n"
        "mov (M1_NM, 16) PK_BF(6,0)<2> PT6(0,0)<1;1,0>\n"
        "mov (M1_NM, 16) PK_BF(7,0)<2> PT7(0,0)<1;1,0>\n"
        "mov (M1_NM, 16) PK_BF(0,1)<2> PT0(1,0)<1;1,0>\n"
        "mov (M1_NM, 16) PK_BF(1,1)<2> PT1(1,0)<1;1,0>\n"
        "mov (M1_NM, 16) PK_BF(2,1)<2> PT2(1,0)<1;1,0>\n"
        "mov (M1_NM, 16) PK_BF(3,1)<2> PT3(1,0)<1;1,0>\n"
        "mov (M1_NM, 16) PK_BF(4,1)<2> PT4(1,0)<1;1,0>\n"
        "mov (M1_NM, 16) PK_BF(5,1)<2> PT5(1,0)<1;1,0>\n"
        "mov (M1_NM, 16) PK_BF(6,1)<2> PT6(1,0)<1;1,0>\n"
        "mov (M1_NM, 16) PK_BF(7,1)<2> PT7(1,0)<1;1,0>\n"
        "}\n"
        : "=rw"(dst)
        : "rw"(o0), "rw"(o1), "rw"(n2_val));
#else
    (void)o0;
    (void)o1;
    (void)n2_val;
    dst = DstVec8{};
#endif
  }
};

// Weighted linear blend of two 4x32 FP32 tiles by per-row weights in lanes
// BaseLane..BaseLane+3: out[r] = p0[r] * w0[BaseLane+r] + p1[r] *
// w1[BaseLane+r].
template <int BaseLane> struct XE_BLEND_ROW_F32x32x4 {
  static_assert(BaseLane == 0 || BaseLane == 4 || BaseLane == 8 ||
                BaseLane == 12);
  template <typename FloatVec8>
  CUTE_DEVICE static FloatVec8 apply(const FloatVec8 &p0, const FloatVec8 &p1,
                                     float w0, float w1) {
    static_assert(sizeof(FloatVec8) == 32);
    FloatVec8 out{};
#if defined(__SYCL_DEVICE_ONLY__)
    // clang-format off
#define CUTE_XE_BLF_BODY(L0, L1, L2, L3)                                       \
  "{\n"                                                                        \
  ".decl OUT v_type=G type=F num_elts=128 alias=<%0,0>\n"                      \
  ".decl P0  v_type=G type=F num_elts=128 alias=<%1,0>\n"                      \
  ".decl P1  v_type=G type=F num_elts=128 alias=<%2,0>\n"                      \
  ".decl W0  v_type=G type=F num_elts=16  alias=<%3,0>\n"                      \
  ".decl W1  v_type=G type=F num_elts=16  alias=<%4,0>\n"                      \
  "mul (M1_NM, 32) OUT(0,0)<1> P0(0,0)<1;1,0> W0(0," #L0 ")<0;1,0>\n"          \
  "mul (M1_NM, 32) OUT(2,0)<1> P0(2,0)<1;1,0> W0(0," #L1 ")<0;1,0>\n"          \
  "mul (M1_NM, 32) OUT(4,0)<1> P0(4,0)<1;1,0> W0(0," #L2 ")<0;1,0>\n"          \
  "mul (M1_NM, 32) OUT(6,0)<1> P0(6,0)<1;1,0> W0(0," #L3 ")<0;1,0>\n"          \
  "mad (M1_NM, 32) OUT(0,0)<1> P1(0,0)<1;1,0> W1(0," #L0                       \
  ")<0;1,0> OUT(0,0)<1;1,0>\n"                                                 \
  "mad (M1_NM, 32) OUT(2,0)<1> P1(2,0)<1;1,0> W1(0," #L1                       \
  ")<0;1,0> OUT(2,0)<1;1,0>\n"                                                 \
  "mad (M1_NM, 32) OUT(4,0)<1> P1(4,0)<1;1,0> W1(0," #L2                       \
  ")<0;1,0> OUT(4,0)<1;1,0>\n"                                                 \
  "mad (M1_NM, 32) OUT(6,0)<1> P1(6,0)<1;1,0> W1(0," #L3                       \
  ")<0;1,0> OUT(6,0)<1;1,0>\n"                                                 \
  "}\n"
    if constexpr (BaseLane == 0) {
      asm(CUTE_XE_BLF_BODY(0, 1, 2, 3)
          : "=rw"(out)
          : "rw"(p0), "rw"(p1), "rw"(w0), "rw"(w1));
    } else if constexpr (BaseLane == 4) {
      asm(CUTE_XE_BLF_BODY(4, 5, 6, 7)
          : "=rw"(out)
          : "rw"(p0), "rw"(p1), "rw"(w0), "rw"(w1));
    } else if constexpr (BaseLane == 8) {
      asm(CUTE_XE_BLF_BODY(8, 9, 10, 11)
          : "=rw"(out)
          : "rw"(p0), "rw"(p1), "rw"(w0), "rw"(w1));
    } else {
      asm(CUTE_XE_BLF_BODY(12, 13, 14, 15)
          : "=rw"(out)
          : "rw"(p0), "rw"(p1), "rw"(w0), "rw"(w1));
    }
#undef CUTE_XE_BLF_BODY
    // clang-format on
#else
    (void)p0;
    (void)p1;
    (void)w0;
    (void)w1;
#endif
    return out;
  }
};

} // namespace cute_ext
} // namespace FLASH_NAMESPACE
