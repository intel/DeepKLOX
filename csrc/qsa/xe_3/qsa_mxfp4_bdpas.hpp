/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// QSA MXFP4 (144 B/head) in-register BDPAS kernel for Xe3P (CRI).
//
// Uses XMX bdpas.e2m1.e2m1.8.8 with one-hot E2M1 selectors (matching
// csrc/mla/xe_3/fp8_lane_dequant.hpp) to dequantize MXFP4 K and V rows directly
// into BF16 DPAS-ready registers with ZERO SLM round-trip for K/V.
//
// Supports HeadGroupNum = 4 (TP4) and 8 (TP1/TP2), both token-id and
// compression-block selections (BlockSelection), FastDivmod for arbitrary
// non-power-of-2 page_size (e.g. 3776), optional output_gate (+ round_before_gate),
// single-pass prefill, local split-KV (LOCAL = 1, 2, 4, 8, 16), and global split-KV.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/sycl.hpp>

#include "cutlass/fast_math.h"

#include "../../namespace_config.h"
#include "../../register_policy.h"
#include "../../sycl_launch.h"
#include "../qsa_sparse_attn_params.h"
#include "qsa_attn_common.hpp"
#include "qsa_output_gate.hpp"
#include "qsa_sort_blocks.hpp"

namespace FLASH_NAMESPACE {
namespace qsa_mxfp4_bdpas {

#if defined(__SYCL_DEVICE_ONLY__)
#define Q4B_INLINE __attribute__((always_inline)) inline
#else
#define Q4B_INLINE inline
#endif

template <class T, int N> using vec_t = T __attribute__((ext_vector_type(N)));
using Blk2 = vec_t<uint32_t, 2>;
using Blk4 = vec_t<uint32_t, 4>;
using Blk8 = vec_t<uint32_t, 8>;
using Blk16 = vec_t<uint32_t, 16>;
using Acc8 = vec_t<float, 8>;

constexpr int kD = 256;
constexpr int kTile = 16;
constexpr float kTau = 8.0f;
constexpr uint32_t kTauKeysLog2 = 10;

// clang-format off

Q4B_INLINE void order_fence() {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("fence_sw\n");
#endif
}

Q4B_INLINE Blk16 mxfp4_selectors() {
    Blk16 sel {};
#if defined(__SYCL_DEVICE_ONLY__)
#define SEL_ZERO(g) "mov (M1_NM, 16) SEL(" #g ",0)<1> 0x0:ud\n"
#define SEL_SET(g, l, v) "mov (M1_NM, 1) SEL(" #g "," #l ")<1> " #v ":ud\n"
    asm("{\n"
        ".decl SEL v_type=G type=UD num_elts=256 alias=<%0,0>\n"
        SEL_ZERO(0) SEL_ZERO(1) SEL_ZERO(2) SEL_ZERO(3) SEL_ZERO(4) SEL_ZERO(5)
        SEL_ZERO(6) SEL_ZERO(7) SEL_ZERO(8) SEL_ZERO(9) SEL_ZERO(10) SEL_ZERO(11)
        SEL_ZERO(12) SEL_ZERO(13) SEL_ZERO(14)
        "mov (M1_NM, 16) SEL(15,0)<1> 0x7F7F7F7F:ud\n"
        SEL_SET(6, 0, 0x2) SEL_SET(6, 1, 0x20) SEL_SET(6, 2, 0x200) SEL_SET(6, 3, 0x2000)
        SEL_SET(6, 4, 0x20000) SEL_SET(6, 5, 0x200000) SEL_SET(6, 6, 0x2000000) SEL_SET(6, 7, 0x20000000)
        SEL_SET(7, 8, 0x2) SEL_SET(7, 9, 0x20) SEL_SET(7, 10, 0x200) SEL_SET(7, 11, 0x2000)
        SEL_SET(7, 12, 0x20000) SEL_SET(7, 13, 0x200000) SEL_SET(7, 14, 0x2000000) SEL_SET(7, 15, 0x20000000)
        "}\n"
        : "=rw"(sel));
#undef SEL_ZERO
#undef SEL_SET
#endif
    return sel;
}

template <int I> Q4B_INLINE void load_row_128(const uint8_t* base, uint64_t off, Blk2& row) {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("{\n"
                 ".decl ROW_ADDR v_type=G type=uq num_elts=1 align=wordx32\n"
                 ".decl ROW_OFF v_type=G type=uq num_elts=1 alias=<%2,%3>\n"
                 "add (M1_NM, 1) ROW_ADDR(0,0)<1> %1(0,0)<0;1,0> ROW_OFF(0,0)<0;1,0>\n"
                 "lsc_load.ugm.ca.ca.uc (M1_NM, 1) %0:d64x16t flat[ROW_ADDR]:a64\n"
                 "}\n"
                 : "=rw"(row)
                 : "rw.u"(reinterpret_cast<uint64_t>(base)), "rw"(off), "P"(I * 8));
#endif
}

Q4B_INLINE void load_scales_8(const uint8_t* base, uint64_t off, Blk2& sc) {
#if defined(__SYCL_DEVICE_ONLY__)
    const uint64_t addr = reinterpret_cast<uint64_t>(base) + off + 128ull;
    asm volatile("lsc_load.ugm.ca.ca.uc (M1, 16) %0:d32x2 flat[%1]:a64\n"
                 : "=rw"(sc) : "rw"(addr));
#endif
}

template <int Half>
Q4B_INLINE Blk4 scales_for_bdpas(const Blk2& sc, uint32_t mask) {
    Blk2 src;
    src[0] = sc[0] & mask;
    src[1] = sc[1] & mask;
    Blk4 out {};
#if defined(__SYCL_DEVICE_ONLY__)
    constexpr int kBase = Half * 32;
    asm("{\n"
        ".decl SRC v_type=G type=UB num_elts=128 alias=<%1,0>\n"
        ".decl DST v_type=G type=UB num_elts=256 alias=<%0,0>\n"
        "mov (M1_NM, 8) DST(0,0)<1>  SRC(0,%2)<4;1,0>\n"
        "mov (M1_NM, 8) DST(0,32)<1> SRC(0,%3)<4;1,0>\n"
        "mov (M1_NM, 8) DST(1,0)<1>  SRC(0,%4)<4;1,0>\n"
        "mov (M1_NM, 8) DST(1,32)<1> SRC(0,%5)<4;1,0>\n"
        "mov (M1_NM, 8) DST(2,0)<1>  SRC(1,%2)<4;1,0>\n"
        "mov (M1_NM, 8) DST(2,32)<1> SRC(1,%3)<4;1,0>\n"
        "mov (M1_NM, 8) DST(3,0)<1>  SRC(1,%4)<4;1,0>\n"
        "mov (M1_NM, 8) DST(3,32)<1> SRC(1,%5)<4;1,0>\n"
        "}\n"
        : "=rw"(out)
        : "rw"(src), "P"(kBase + 0), "P"(kBase + 1), "P"(kBase + 2), "P"(kBase + 3));
#endif
    return out;
}

template <int C, int Half>
Q4B_INLINE void bdpas_dequant_chunk64(const Blk2& r0, const Blk2& r1, const Blk2& r2, const Blk2& r3,
                                      const Blk2& r4, const Blk2& r5, const Blk2& r6, const Blk2& r7,
                                      const Blk4& sct, const Blk16& sel, uint32_t mask,
                                      Blk8& cv0, Blk8& cv1) {
#if defined(__SYCL_DEVICE_ONLY__)
#define ROW(i, op) ".decl R" #i " v_type=G type=UD num_elts=8 alias=<%" #op ",%13>\n"
#define PACK(i, br, bs, l) "and (M1_NM, 8) PK(" #br "," #bs ")<1> R" #i "(0,0)<1;1,0> %12(0," #l ")<0;1,0>\n"
    if constexpr (Half == 0) {
        asm("{\n"
            ROW(0, 2) ROW(1, 3) ROW(2, 4) ROW(3, 5) ROW(4, 6) ROW(5, 7) ROW(6, 8) ROW(7, 9)
            ".decl S4 v_type=G type=UB num_elts=64 alias=<%10,%14>\n"
            ".decl SEL0 v_type=G type=UD num_elts=128 alias=<%11,384>\n"
            ".decl SEL1 v_type=G type=UD num_elts=128 alias=<%11,256>\n"
            ".decl SEL2 v_type=G type=UD num_elts=128 alias=<%11,128>\n"
            ".decl SEL3 v_type=G type=UD num_elts=128 alias=<%11,0>\n"
            ".decl ONE v_type=G type=UB num_elts=64 alias=<%11,960>\n"
            ".decl PK v_type=G type=UD num_elts=64 align=wordx32\n"
            ".decl CV0 v_type=G type=bf num_elts=256 alias=<%0,0>\n"
            ".decl CV0B v_type=G type=bf num_elts=128 alias=<%0,256>\n"
            ".decl CV1 v_type=G type=bf num_elts=256 alias=<%1,0>\n"
            ".decl CV1B v_type=G type=bf num_elts=128 alias=<%1,256>\n"
            PACK(0, 0, 0, 0) PACK(1, 0, 8, 1) PACK(2, 1, 0, 2) PACK(3, 1, 8, 3)
            PACK(4, 2, 0, 4) PACK(5, 2, 8, 5) PACK(6, 3, 0, 6) PACK(7, 3, 8, 7)
            "bdpas.e2m1.e2m1.8.8 (M1_NM, 16) CV0.0 %%null.0 SEL0.0 PK.0 ONE(0,0) S4(0,0)\n"
            "bdpas.e2m1.e2m1.8.8 (M1_NM, 16) CV0B.0 %%null.0 SEL1.0 PK.0 ONE(0,0) S4(0,0)\n"
            "bdpas.e2m1.e2m1.8.8 (M1_NM, 16) CV1.0 %%null.0 SEL2.0 PK.0 ONE(0,0) S4(0,0)\n"
            "bdpas.e2m1.e2m1.8.8 (M1_NM, 16) CV1B.0 %%null.0 SEL3.0 PK.0 ONE(0,0) S4(0,0)\n"
            "}\n"
            : "=rw"(cv0), "=rw"(cv1)
            : "rw"(r0), "rw"(r1), "rw"(r2), "rw"(r3), "rw"(r4), "rw"(r5), "rw"(r6), "rw"(r7),
              "rw"(sct), "rw"(sel), "rw"(mask), "P"(C * 32), "P"(C * 64));
    } else {
        asm("{\n"
            ROW(0, 2) ROW(1, 3) ROW(2, 4) ROW(3, 5) ROW(4, 6) ROW(5, 7) ROW(6, 8) ROW(7, 9)
            ".decl S4 v_type=G type=UB num_elts=64 alias=<%10,%14>\n"
            ".decl SEL0 v_type=G type=UD num_elts=128 alias=<%11,384>\n"
            ".decl SEL1 v_type=G type=UD num_elts=128 alias=<%11,256>\n"
            ".decl SEL2 v_type=G type=UD num_elts=128 alias=<%11,128>\n"
            ".decl SEL3 v_type=G type=UD num_elts=128 alias=<%11,0>\n"
            ".decl ONE v_type=G type=UB num_elts=64 alias=<%11,960>\n"
            ".decl PK v_type=G type=UD num_elts=64 align=wordx32\n"
            ".decl CV0 v_type=G type=bf num_elts=256 alias=<%0,0>\n"
            ".decl CV0B v_type=G type=bf num_elts=128 alias=<%0,256>\n"
            ".decl CV1 v_type=G type=bf num_elts=256 alias=<%1,0>\n"
            ".decl CV1B v_type=G type=bf num_elts=128 alias=<%1,256>\n"
            PACK(0, 0, 0, 8) PACK(1, 0, 8, 9) PACK(2, 1, 0, 10) PACK(3, 1, 8, 11)
            PACK(4, 2, 0, 12) PACK(5, 2, 8, 13) PACK(6, 3, 0, 14) PACK(7, 3, 8, 15)
            "bdpas.e2m1.e2m1.8.8 (M1_NM, 16) CV0.0 %%null.0 SEL0.0 PK.0 ONE(0,0) S4(0,0)\n"
            "bdpas.e2m1.e2m1.8.8 (M1_NM, 16) CV0B.0 %%null.0 SEL1.0 PK.0 ONE(0,0) S4(0,0)\n"
            "bdpas.e2m1.e2m1.8.8 (M1_NM, 16) CV1.0 %%null.0 SEL2.0 PK.0 ONE(0,0) S4(0,0)\n"
            "bdpas.e2m1.e2m1.8.8 (M1_NM, 16) CV1B.0 %%null.0 SEL3.0 PK.0 ONE(0,0) S4(0,0)\n"
            "}\n"
            : "=rw"(cv0), "=rw"(cv1)
            : "rw"(r0), "rw"(r1), "rw"(r2), "rw"(r3), "rw"(r4), "rw"(r5), "rw"(r6), "rw"(r7),
              "rw"(sct), "rw"(sel), "rw"(mask), "P"(C * 32), "P"(C * 64));
    }
#undef ROW
#undef PACK
#endif
}


// Selectors for the lane-interleaved dequant: output lane n of step j reads
// A position (n % 2) * 32 + 8 * j + n / 2, i.e. lanes alternate between the two
// 32-value scale blocks of an A row. Step j uses the 8-register window starting
// at register 3 - j; register 15 holds the unit B scales.
Q4B_INLINE Blk16 mxfp4_selectors_il() {
    Blk16 sel {};
#if defined(__SYCL_DEVICE_ONLY__)
#define SEL_ZERO(g) "mov (M1_NM, 16) SEL(" #g ",0)<1> 0x0:ud\n"
#define SEL_SET(g, l, v) "mov (M1_NM, 1) SEL(" #g "," #l ")<1> " #v ":ud\n"
    asm("{\n"
        ".decl SEL v_type=G type=UD num_elts=256 alias=<%0,0>\n"
        SEL_ZERO(0) SEL_ZERO(1) SEL_ZERO(2) SEL_ZERO(3) SEL_ZERO(4) SEL_ZERO(5)
        SEL_ZERO(6) SEL_ZERO(7) SEL_ZERO(8) SEL_ZERO(9) SEL_ZERO(10) SEL_ZERO(11)
        SEL_ZERO(12) SEL_ZERO(13) SEL_ZERO(14)
        "mov (M1_NM, 16) SEL(15,0)<1> 0x7F7F7F7F:ud\n"
        SEL_SET(3, 0, 0x2) SEL_SET(3, 2, 0x20) SEL_SET(3, 4, 0x200) SEL_SET(3, 6, 0x2000)
        SEL_SET(3, 8, 0x20000) SEL_SET(3, 10, 0x200000) SEL_SET(3, 12, 0x2000000) SEL_SET(3, 14, 0x20000000)
        SEL_SET(7, 1, 0x2) SEL_SET(7, 3, 0x20) SEL_SET(7, 5, 0x200) SEL_SET(7, 7, 0x2000)
        SEL_SET(7, 9, 0x20000) SEL_SET(7, 11, 0x200000) SEL_SET(7, 13, 0x2000000) SEL_SET(7, 15, 0x20000000)
        "}\n"
        : "=rw"(sel));
#undef SEL_ZERO
#undef SEL_SET
#endif
    return sel;
}

#define Q4B_QK_BF_BLOCK(SRC0)                                                                                          \
    "{\n"                                                                                                              \
    ".decl SA v_type=G type=F num_elts=128 alias=<%0,0>\n"                                                             \
    ".decl Q0 v_type=G type=UD num_elts=128 alias=<%1,0>\n"                                                            \
    ".decl Q1 v_type=G type=UD num_elts=128 alias=<%2,0>\n"                                                            \
    ".decl KA v_type=G type=UD num_elts=64 alias=<%3,0>\n"                                                             \
    ".decl KB v_type=G type=UD num_elts=64 alias=<%3,256>\n"                                                           \
    "dpas.bf.bf.8.8 (M1_NM, 16) SA.0 " SRC0 " Q0.0 KA(0,0)\n"                                                          \
    "dpas.bf.bf.8.8 (M1_NM, 16) SA.0 SA.0 Q1.0 KB(0,0)\n"                                                              \
    "}\n"

Q4B_INLINE void slm_load_q(uint32_t addr, Blk8& v) {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("lsc_load.slm (M1_NM, 1) %0:d64x64t flat[%1]:a32\n" : "=rw"(v) : "rw"(addr));
#endif
}

Q4B_INLINE void slm_store_q(uint32_t addr, const Blk8& v) {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("lsc_store.slm (M1_NM, 1) flat[%0]:a32 %1:d64x64t\n" : : "rw"(addr), "rw"(v));
#endif
}

template <int C> Q4B_INLINE void qk_block(Acc8& s, const Blk8& q0, const Blk8& q1, const Blk8& k) {
#if defined(__SYCL_DEVICE_ONLY__)
    if constexpr (C == 0) {
        asm(Q4B_QK_BF_BLOCK("%%null.0") : "=rw"(s) : "rw"(q0), "rw"(q1), "rw"(k));
    } else {
        asm(Q4B_QK_BF_BLOCK("SA.0") : "+rw"(s) : "rw"(q0), "rw"(q1), "rw"(k));
    }
#endif
}

template <int Half> Q4B_INLINE void qk_bias(Acc8& s, float bias_vec) {
#if defined(__SYCL_DEVICE_ONLY__)
    if constexpr (Half == 0) {
#define BADD0(e) "add (M1_NM, 16) SA(" #e ",0)<1> SA(" #e ",0)<1;1,0> BK(0," #e ")<0;1,0>\n"
        asm("{\n"
            ".decl SA v_type=G type=F num_elts=128 alias=<%0,0>\n"
            ".decl BK v_type=G type=F num_elts=16 alias=<%1,0>\n"
            BADD0(0) BADD0(1) BADD0(2) BADD0(3) BADD0(4) BADD0(5) BADD0(6) BADD0(7)
            "}\n"
            : "+rw"(s) : "rw"(bias_vec));
#undef BADD0
    } else {
#define BADD1(e, b) "add (M1_NM, 16) SA(" #e ",0)<1> SA(" #e ",0)<1;1,0> BK(0," #b ")<0;1,0>\n"
        asm("{\n"
            ".decl SA v_type=G type=F num_elts=128 alias=<%0,0>\n"
            ".decl BK v_type=G type=F num_elts=16 alias=<%1,0>\n"
            BADD1(0, 8) BADD1(1, 9) BADD1(2, 10) BADD1(3, 11) BADD1(4, 12) BADD1(5, 13) BADD1(6, 14) BADD1(7, 15)
            "}\n"
            : "+rw"(s) : "rw"(bias_vec));
#undef BADD1
    }
#endif
}

Q4B_INLINE void vt_interleave(const Blk8& ka, const Blk8& kb, Blk16& vt) {
#if defined(__SYCL_DEVICE_ONLY__)
#define IL(d, S, g)                                                                                                    \
    "mov (M1_NM, 16) VT(" #d ",0)<2> " #S "(" #g ",0)<1;1,0>\n"                                                        \
    "mov (M1_NM, 16) VT(" #d ",1)<2> " #S "(" #g ",16)<1;1,0>\n"
    asm("{\n"
        ".decl KA v_type=G type=UW num_elts=256 alias=<%1,0>\n"
        ".decl KB v_type=G type=UW num_elts=256 alias=<%2,0>\n"
        ".decl VT v_type=G type=UW num_elts=512 alias=<%0,0>\n"
        IL(0, KA, 0) IL(1, KA, 1) IL(2, KA, 2) IL(3, KA, 3)
        IL(4, KB, 0) IL(5, KB, 1) IL(6, KB, 2) IL(7, KB, 3)
        IL(8, KA, 4) IL(9, KA, 5) IL(10, KA, 6) IL(11, KA, 7)
        IL(12, KB, 4) IL(13, KB, 5) IL(14, KB, 6) IL(15, KB, 7)
        "}\n"
        : "=rw"(vt) : "rw"(ka), "rw"(kb));
#undef IL
#endif
}

template <int HeadGroupNum>
Q4B_INLINE void pack_p_to_src2(const float* p, Blk4& pa) {
#if defined(__SYCL_DEVICE_ONLY__)
#define PK(g, a, b)                                                                                                    \
    "mov (M1_NM, 16) T(" #g ",0)<2> %" #a "(0,0)<1;1,0>\n"                                                             \
    "mov (M1_NM, 16) T(" #g ",1)<2> %" #b "(0,0)<1;1,0>\n"
#define TR(h, dr, ds) "mov (M1_NM, 8) PA(" #dr "," #ds ")<1> T_UD(0," #h ")<16;1,0>\n"
    if constexpr (HeadGroupNum == 8) {
        asm("{\n"
            ".decl T v_type=G type=bf num_elts=256 align=wordx32\n"
            ".decl T_UD v_type=G type=UD num_elts=128 alias=<T,0>\n"
            ".decl PA v_type=G type=UD num_elts=64 alias=<%0,0>\n"
            PK(0, 1, 2) PK(1, 3, 4) PK(2, 5, 6) PK(3, 7, 8)
            PK(4, 9, 10) PK(5, 11, 12) PK(6, 13, 14) PK(7, 15, 16)
            TR(0, 0, 0) TR(1, 0, 8) TR(2, 1, 0) TR(3, 1, 8)
            TR(4, 2, 0) TR(5, 2, 8) TR(6, 3, 0) TR(7, 3, 8)
            "}\n"
            : "=rw"(pa)
            : "rw"(p[0]), "rw"(p[1]), "rw"(p[2]), "rw"(p[3]), "rw"(p[4]), "rw"(p[5]), "rw"(p[6]), "rw"(p[7]),
              "rw"(p[8]), "rw"(p[9]), "rw"(p[10]), "rw"(p[11]), "rw"(p[12]), "rw"(p[13]), "rw"(p[14]), "rw"(p[15]));
    } else {
        asm("{\n"
            ".decl T v_type=G type=bf num_elts=256 align=wordx32\n"
            ".decl T_UD v_type=G type=UD num_elts=128 alias=<T,0>\n"
            ".decl PA v_type=G type=UD num_elts=64 alias=<%0,0>\n"
            PK(0, 1, 2) PK(1, 3, 4) PK(2, 5, 6) PK(3, 7, 8)
            PK(4, 9, 10) PK(5, 11, 12) PK(6, 13, 14) PK(7, 15, 16)
            TR(0, 0, 0) TR(1, 0, 8) TR(2, 1, 0) TR(3, 1, 8)
            "}\n"
            : "=rw"(pa)
            : "rw"(p[0]), "rw"(p[1]), "rw"(p[2]), "rw"(p[3]), "rw"(p[4]), "rw"(p[5]), "rw"(p[6]), "rw"(p[7]),
              "rw"(p[8]), "rw"(p[9]), "rw"(p[10]), "rw"(p[11]), "rw"(p[12]), "rw"(p[13]), "rw"(p[14]), "rw"(p[15]));
    }
#undef PK
#undef TR
#endif
}

Q4B_INLINE void pack_p_to_src2_16(const float* p, Blk4& pa0, Blk4& pa1) {
#if defined(__SYCL_DEVICE_ONLY__)
#define PK(g, a, b)                                                                                                    \
    "mov (M1_NM, 16) T(" #g ",0)<2> %" #a "(0,0)<1;1,0>\n"                                                             \
    "mov (M1_NM, 16) T(" #g ",1)<2> %" #b "(0,0)<1;1,0>\n"
#define TR0(h, dr, ds) "mov (M1_NM, 8) PA0(" #dr "," #ds ")<1> T_UD(0," #h ")<16;1,0>\n"
#define TR1(h, dr, ds) "mov (M1_NM, 8) PA1(" #dr "," #ds ")<1> T_UD(0," #h ")<16;1,0>\n"
    asm("{\n"
        ".decl T v_type=G type=bf num_elts=256 align=wordx32\n"
        ".decl T_UD v_type=G type=UD num_elts=128 alias=<T,0>\n"
        ".decl PA0 v_type=G type=UD num_elts=64 alias=<%0,0>\n"
        ".decl PA1 v_type=G type=UD num_elts=64 alias=<%1,0>\n"
        PK(0, 2, 3) PK(1, 4, 5) PK(2, 6, 7) PK(3, 8, 9)
        PK(4, 10, 11) PK(5, 12, 13) PK(6, 14, 15) PK(7, 16, 17)
        TR0(0, 0, 0) TR0(1, 0, 8) TR0(2, 1, 0) TR0(3, 1, 8)
        TR0(4, 2, 0) TR0(5, 2, 8) TR0(6, 3, 0) TR0(7, 3, 8)
        TR1(8, 0, 0) TR1(9, 0, 8) TR1(10, 1, 0) TR1(11, 1, 8)
        TR1(12, 2, 0) TR1(13, 2, 8) TR1(14, 3, 0) TR1(15, 3, 8)
        "}\n"
        : "=rw"(pa0), "=rw"(pa1)
        : "rw"(p[0]), "rw"(p[1]), "rw"(p[2]), "rw"(p[3]), "rw"(p[4]), "rw"(p[5]), "rw"(p[6]), "rw"(p[7]),
          "rw"(p[8]), "rw"(p[9]), "rw"(p[10]), "rw"(p[11]), "rw"(p[12]), "rw"(p[13]), "rw"(p[14]), "rw"(p[15]));
#undef PK
#undef TR0
#undef TR1
#endif
}

// pack_p_to_src2_16 in 64 legal moves: f->bf into U (GRF (q/8)*4 + kp, qword q%8 = keys 4kp..4kp+3), then
// 2 qwords per row. Same bytes in pa0 / pa1.
Q4B_INLINE void pack_p_to_src2_16_v2(const float* p, Blk4& pa0, Blk4& pa1) {
#if defined(__SYCL_DEVICE_ONLY__)
    asm("{\n"
        ".decl U v_type=G type=bf num_elts=256 align=wordx32\n"
        ".decl U_UQ v_type=G type=UQ num_elts=64 alias=<U,0>\n"
        ".decl PA0Q v_type=G type=UQ num_elts=32 alias=<%0,0>\n"
        ".decl PA1Q v_type=G type=UQ num_elts=32 alias=<%1,0>\n"
        "mov (M1_NM, 8) U(0,0)<4> %2(0,0)<1;1,0>\n"
        "mov (M1_NM, 8) U(4,0)<4> %2(0,8)<1;1,0>\n"
        "mov (M1_NM, 8) U(0,1)<4> %3(0,0)<1;1,0>\n"
        "mov (M1_NM, 8) U(4,1)<4> %3(0,8)<1;1,0>\n"
        "mov (M1_NM, 8) U(0,2)<4> %4(0,0)<1;1,0>\n"
        "mov (M1_NM, 8) U(4,2)<4> %4(0,8)<1;1,0>\n"
        "mov (M1_NM, 8) U(0,3)<4> %5(0,0)<1;1,0>\n"
        "mov (M1_NM, 8) U(4,3)<4> %5(0,8)<1;1,0>\n"
        "mov (M1_NM, 8) U(1,0)<4> %6(0,0)<1;1,0>\n"
        "mov (M1_NM, 8) U(5,0)<4> %6(0,8)<1;1,0>\n"
        "mov (M1_NM, 8) U(1,1)<4> %7(0,0)<1;1,0>\n"
        "mov (M1_NM, 8) U(5,1)<4> %7(0,8)<1;1,0>\n"
        "mov (M1_NM, 8) U(1,2)<4> %8(0,0)<1;1,0>\n"
        "mov (M1_NM, 8) U(5,2)<4> %8(0,8)<1;1,0>\n"
        "mov (M1_NM, 8) U(1,3)<4> %9(0,0)<1;1,0>\n"
        "mov (M1_NM, 8) U(5,3)<4> %9(0,8)<1;1,0>\n"
        "mov (M1_NM, 8) U(2,0)<4> %10(0,0)<1;1,0>\n"
        "mov (M1_NM, 8) U(6,0)<4> %10(0,8)<1;1,0>\n"
        "mov (M1_NM, 8) U(2,1)<4> %11(0,0)<1;1,0>\n"
        "mov (M1_NM, 8) U(6,1)<4> %11(0,8)<1;1,0>\n"
        "mov (M1_NM, 8) U(2,2)<4> %12(0,0)<1;1,0>\n"
        "mov (M1_NM, 8) U(6,2)<4> %12(0,8)<1;1,0>\n"
        "mov (M1_NM, 8) U(2,3)<4> %13(0,0)<1;1,0>\n"
        "mov (M1_NM, 8) U(6,3)<4> %13(0,8)<1;1,0>\n"
        "mov (M1_NM, 8) U(3,0)<4> %14(0,0)<1;1,0>\n"
        "mov (M1_NM, 8) U(7,0)<4> %14(0,8)<1;1,0>\n"
        "mov (M1_NM, 8) U(3,1)<4> %15(0,0)<1;1,0>\n"
        "mov (M1_NM, 8) U(7,1)<4> %15(0,8)<1;1,0>\n"
        "mov (M1_NM, 8) U(3,2)<4> %16(0,0)<1;1,0>\n"
        "mov (M1_NM, 8) U(7,2)<4> %16(0,8)<1;1,0>\n"
        "mov (M1_NM, 8) U(3,3)<4> %17(0,0)<1;1,0>\n"
        "mov (M1_NM, 8) U(7,3)<4> %17(0,8)<1;1,0>\n"
        "mov (M1_NM, 2) PA0Q(0,0)<1> U_UQ(0,0)<8;1,0>\n"
        "mov (M1_NM, 2) PA0Q(0,2)<1> U_UQ(2,0)<8;1,0>\n"
        "mov (M1_NM, 2) PA0Q(0,4)<1> U_UQ(0,1)<8;1,0>\n"
        "mov (M1_NM, 2) PA0Q(0,6)<1> U_UQ(2,1)<8;1,0>\n"
        "mov (M1_NM, 2) PA0Q(1,0)<1> U_UQ(0,2)<8;1,0>\n"
        "mov (M1_NM, 2) PA0Q(1,2)<1> U_UQ(2,2)<8;1,0>\n"
        "mov (M1_NM, 2) PA0Q(1,4)<1> U_UQ(0,3)<8;1,0>\n"
        "mov (M1_NM, 2) PA0Q(1,6)<1> U_UQ(2,3)<8;1,0>\n"
        "mov (M1_NM, 2) PA0Q(2,0)<1> U_UQ(0,4)<8;1,0>\n"
        "mov (M1_NM, 2) PA0Q(2,2)<1> U_UQ(2,4)<8;1,0>\n"
        "mov (M1_NM, 2) PA0Q(2,4)<1> U_UQ(0,5)<8;1,0>\n"
        "mov (M1_NM, 2) PA0Q(2,6)<1> U_UQ(2,5)<8;1,0>\n"
        "mov (M1_NM, 2) PA0Q(3,0)<1> U_UQ(0,6)<8;1,0>\n"
        "mov (M1_NM, 2) PA0Q(3,2)<1> U_UQ(2,6)<8;1,0>\n"
        "mov (M1_NM, 2) PA0Q(3,4)<1> U_UQ(0,7)<8;1,0>\n"
        "mov (M1_NM, 2) PA0Q(3,6)<1> U_UQ(2,7)<8;1,0>\n"
        "mov (M1_NM, 2) PA1Q(0,0)<1> U_UQ(4,0)<8;1,0>\n"
        "mov (M1_NM, 2) PA1Q(0,2)<1> U_UQ(6,0)<8;1,0>\n"
        "mov (M1_NM, 2) PA1Q(0,4)<1> U_UQ(4,1)<8;1,0>\n"
        "mov (M1_NM, 2) PA1Q(0,6)<1> U_UQ(6,1)<8;1,0>\n"
        "mov (M1_NM, 2) PA1Q(1,0)<1> U_UQ(4,2)<8;1,0>\n"
        "mov (M1_NM, 2) PA1Q(1,2)<1> U_UQ(6,2)<8;1,0>\n"
        "mov (M1_NM, 2) PA1Q(1,4)<1> U_UQ(4,3)<8;1,0>\n"
        "mov (M1_NM, 2) PA1Q(1,6)<1> U_UQ(6,3)<8;1,0>\n"
        "mov (M1_NM, 2) PA1Q(2,0)<1> U_UQ(4,4)<8;1,0>\n"
        "mov (M1_NM, 2) PA1Q(2,2)<1> U_UQ(6,4)<8;1,0>\n"
        "mov (M1_NM, 2) PA1Q(2,4)<1> U_UQ(4,5)<8;1,0>\n"
        "mov (M1_NM, 2) PA1Q(2,6)<1> U_UQ(6,5)<8;1,0>\n"
        "mov (M1_NM, 2) PA1Q(3,0)<1> U_UQ(4,6)<8;1,0>\n"
        "mov (M1_NM, 2) PA1Q(3,2)<1> U_UQ(6,6)<8;1,0>\n"
        "mov (M1_NM, 2) PA1Q(3,4)<1> U_UQ(4,7)<8;1,0>\n"
        "mov (M1_NM, 2) PA1Q(3,6)<1> U_UQ(6,7)<8;1,0>\n"
        "}\n"
        : "=rw"(pa0), "=rw"(pa1)
        : "rw"(p[0]), "rw"(p[1]), "rw"(p[2]), "rw"(p[3]), "rw"(p[4]), "rw"(p[5]), "rw"(p[6]), "rw"(p[7]),
          "rw"(p[8]), "rw"(p[9]), "rw"(p[10]), "rw"(p[11]), "rw"(p[12]), "rw"(p[13]), "rw"(p[14]), "rw"(p[15]));
#endif
}

#define Q4B_ROWS8(M) M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7)
#define Q4B_ROWS4(M) M(0) M(1) M(2) M(3)
#define Q4B_ZEROROW(r) "mov (M1_NM, 16) O(" #r ",0)<1> 0x0:f\n"
#define Q4B_MULROW(r) "mul (M1_NM, 16) O(" #r ",0)<1> O(" #r ",0)<1;1,0> FA(0," #r ")<0;1,0>\n"

template <int HeadGroupNum> Q4B_INLINE void o_decl() {
#if defined(__SYCL_DEVICE_ONLY__)
    if constexpr (HeadGroupNum == 8)
        asm volatile(".decl PVO v_type=G type=F num_elts=2048 align=wordx32\n"); // 128 GRFs
    else
        asm volatile(".decl PVO v_type=G type=F num_elts=1024 align=wordx32\n"); // 64 GRFs
#endif
}

template <int HeadGroupNum, int Ds = 0> Q4B_INLINE void o_zero() {
#if defined(__SYCL_DEVICE_ONLY__)
    constexpr int kStride = HeadGroupNum * 64;
    if constexpr (HeadGroupNum == 8) {
        asm volatile("{\n.decl O v_type=G type=F num_elts=128 alias=<PVO,%0>\n" Q4B_ROWS8(Q4B_ZEROROW) "}\n"
                     : : "P"(Ds * kStride));
    } else {
        asm volatile("{\n.decl O v_type=G type=F num_elts=64 alias=<PVO,%0>\n" Q4B_ROWS4(Q4B_ZEROROW) "}\n"
                     : : "P"(Ds * kStride));
    }
#endif
    if constexpr (Ds + 1 < 16) o_zero<HeadGroupNum, Ds + 1>();
}

template <int HeadGroupNum, int Ds = 0> Q4B_INLINE void o_rescale(float fac) {
#if defined(__SYCL_DEVICE_ONLY__)
    constexpr int kStride = HeadGroupNum * 64;
    if constexpr (HeadGroupNum == 8) {
        asm volatile("{\n.decl O v_type=G type=F num_elts=128 alias=<PVO,%1>\n"
                     ".decl FA v_type=G type=F num_elts=8 alias=<%0,0>\n"
                     Q4B_ROWS8(Q4B_MULROW) "}\n"
                     : : "rw"(fac), "P"(Ds * kStride));
    } else {
        asm volatile("{\n.decl O v_type=G type=F num_elts=64 alias=<PVO,%1>\n"
                     ".decl FA v_type=G type=F num_elts=4 alias=<%0,0>\n"
                     Q4B_ROWS4(Q4B_MULROW) "}\n"
                     : : "rw"(fac), "P"(Ds * kStride));
    }
#endif
    if constexpr (Ds + 1 < 16) o_rescale<HeadGroupNum, Ds + 1>(fac);
}

template <int HeadGroupNum, int Ds, int HalfOff>
Q4B_INLINE void o_dpas(const Blk16& vt, const Blk4& pa) {
#if defined(__SYCL_DEVICE_ONLY__)
    constexpr int kStride = HeadGroupNum * 64;
    if constexpr (HeadGroupNum == 8) {
        asm volatile("{\n"
                     ".decl O v_type=G type=F num_elts=128 alias=<PVO,%3>\n"
                     ".decl VA v_type=G type=UD num_elts=128 alias=<%0,%2>\n"
                     ".decl PA v_type=G type=UD num_elts=64 alias=<%1,0>\n"
                     "dpas.bf.bf.8.8 (M1_NM, 16) O.0 O.0 VA.0 PA(0,0)\n"
                     "}\n"
                     : : "rw"(vt), "rw"(pa), "P"(HalfOff), "P"(Ds * kStride));
    } else {
        asm volatile("{\n"
                     ".decl O v_type=G type=F num_elts=64 alias=<PVO,%3>\n"
                     ".decl VA v_type=G type=UD num_elts=128 alias=<%0,%2>\n"
                     ".decl PA v_type=G type=UD num_elts=32 alias=<%1,0>\n"
                     "dpas.bf.bf.8.4 (M1_NM, 16) O.0 O.0 VA.0 PA(0,0)\n"
                     "}\n"
                     : : "rw"(vt), "rw"(pa), "P"(HalfOff), "P"(Ds * kStride));
    }
#endif
}

template <int HeadGroupNum, int Ds, int H>
Q4B_INLINE float o_read_row() {
    float val = 0.0f;
#if defined(__SYCL_DEVICE_ONLY__)
    constexpr int kByteOff = (Ds * HeadGroupNum + H) * 64;
    asm volatile("{\n"
                 ".decl SRC v_type=G type=F num_elts=16 alias=<PVO,%1>\n"
                 "mov (M1_NM, 16) %0(0,0)<1> SRC(0,0)<1;1,0>\n"
                 "}\n"
                 : "=rw"(val) : "P"(kByteOff));
#endif
    return val;
}

Q4B_INLINE void o_decl_16() {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile(".decl PVO v_type=G type=F num_elts=4096 align=wordx32\n"); // 256 GRFs
#endif
}

template <int Ds = 0> Q4B_INLINE void o_zero_16() {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("{\n"
                 ".decl O0 v_type=G type=F num_elts=128 alias=<PVO,%0>\n"
                 ".decl O1 v_type=G type=F num_elts=128 alias=<PVO,%1>\n"
                 "mov (M1_NM, 16) O0(0,0)<1> 0x0:f\n" "mov (M1_NM, 16) O0(1,0)<1> 0x0:f\n"
                 "mov (M1_NM, 16) O0(2,0)<1> 0x0:f\n" "mov (M1_NM, 16) O0(3,0)<1> 0x0:f\n"
                 "mov (M1_NM, 16) O0(4,0)<1> 0x0:f\n" "mov (M1_NM, 16) O0(5,0)<1> 0x0:f\n"
                 "mov (M1_NM, 16) O0(6,0)<1> 0x0:f\n" "mov (M1_NM, 16) O0(7,0)<1> 0x0:f\n"
                 "mov (M1_NM, 16) O1(0,0)<1> 0x0:f\n" "mov (M1_NM, 16) O1(1,0)<1> 0x0:f\n"
                 "mov (M1_NM, 16) O1(2,0)<1> 0x0:f\n" "mov (M1_NM, 16) O1(3,0)<1> 0x0:f\n"
                 "mov (M1_NM, 16) O1(4,0)<1> 0x0:f\n" "mov (M1_NM, 16) O1(5,0)<1> 0x0:f\n"
                 "mov (M1_NM, 16) O1(6,0)<1> 0x0:f\n" "mov (M1_NM, 16) O1(7,0)<1> 0x0:f\n"
                 "}\n"
                 : : "P"(Ds * 1024), "P"(Ds * 1024 + 512));
#endif
    if constexpr (Ds + 1 < 16) o_zero_16<Ds + 1>();
}

template <int Ds = 0> Q4B_INLINE void o_rescale_16(float fac) {
#if defined(__SYCL_DEVICE_ONLY__)
#define Q4B_M0(r) "mul (M1_NM, 16) O0(" #r ",0)<1> O0(" #r ",0)<1;1,0> FA(0," #r ")<0;1,0>\n"
#define Q4B_M1(r, f) "mul (M1_NM, 16) O1(" #r ",0)<1> O1(" #r ",0)<1;1,0> FA(0," #f ")<0;1,0>\n"
    asm volatile("{\n"
                 ".decl O0 v_type=G type=F num_elts=128 alias=<PVO,%1>\n"
                 ".decl O1 v_type=G type=F num_elts=128 alias=<PVO,%2>\n"
                 ".decl FA v_type=G type=F num_elts=16 alias=<%0,0>\n"
                 Q4B_M0(0) Q4B_M0(1) Q4B_M0(2) Q4B_M0(3) Q4B_M0(4) Q4B_M0(5) Q4B_M0(6) Q4B_M0(7)
                 Q4B_M1(0, 8) Q4B_M1(1, 9) Q4B_M1(2, 10) Q4B_M1(3, 11)
                 Q4B_M1(4, 12) Q4B_M1(5, 13) Q4B_M1(6, 14) Q4B_M1(7, 15)
                 "}\n"
                 : : "rw"(fac), "P"(Ds * 1024), "P"(Ds * 1024 + 512));
#undef Q4B_M0
#undef Q4B_M1
#endif
    if constexpr (Ds + 1 < 16) o_rescale_16<Ds + 1>(fac);
}

template <int Ds, int HalfOff>
Q4B_INLINE void o_dpas_16(const Blk16& vt, const Blk4& pa0, const Blk4& pa1) {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("{\n"
                 ".decl O0 v_type=G type=F num_elts=128 alias=<PVO,%4>\n"
                 ".decl O1 v_type=G type=F num_elts=128 alias=<PVO,%5>\n"
                 ".decl VA v_type=G type=UD num_elts=128 alias=<%0,%3>\n"
                 ".decl PA0 v_type=G type=UD num_elts=64 alias=<%1,0>\n"
                 ".decl PA1 v_type=G type=UD num_elts=64 alias=<%2,0>\n"
                 "dpas.bf.bf.8.8 (M1_NM, 16) O0.0 O0.0 VA.0 PA0(0,0)\n"
                 "dpas.bf.bf.8.8 (M1_NM, 16) O1.0 O1.0 VA.0 PA1(0,0)\n"
                 "}\n"
                 : : "rw"(vt), "rw"(pa0), "rw"(pa1), "P"(HalfOff),
                     "P"(Ds * 1024), "P"(Ds * 1024 + 512));
#endif
}

template <int Ds, int H>
Q4B_INLINE float o_read_row_16() {
    float val = 0.0f;
#if defined(__SYCL_DEVICE_ONLY__)
    constexpr int kByteOff = (Ds * 16 + H) * 64;
    asm volatile("{\n"
                 ".decl SRC v_type=G type=F num_elts=16 alias=<PVO,%1>\n"
                 "mov (M1_NM, 16) %0(0,0)<1> SRC(0,0)<1;1,0>\n"
                 "}\n"
                 : "=rw"(val) : "P"(kByteOff));
#endif
    return val;
}

// clang-format on

Q4B_INLINE int64_t resolve_mxfp4_offset(const QsaSparseAttnBlockParams &p,
                                        const int32_t *bt, bool req_ok,
                                        int64_t head_off, int tok) {
  const int safe_tok = tok >= 0 ? tok : 0;
  int logical_page = 0, page_offset = 0;
  if (p.page_shift >= 0) {
    logical_page = safe_tok >> p.page_shift;
    page_offset = safe_tok & p.page_mask;
  } else {
    logical_page = int(sycl::mul_hi(uint32_t(safe_tok), p.page_multiplier) >>
                       p.page_divisor_shift);
    page_offset = safe_tok - logical_page * p.page_size;
  }
  const int page = (tok >= 0 && req_ok && logical_page < p.page_table_width)
                       ? bt[logical_page]
                       : -1;
  return (page >= 0 && page < p.num_pages)
             ? (int64_t(page) * p.skv_b + int64_t(page_offset) * p.skv_p +
                head_off)
             : -1;
}

template <int HeadGroupNum, int H>
Q4B_INLINE void store_head_out(const QsaSparseAttnParams &p,
                               sycl::sub_group sub, uint32_t lane,
                               float inv_vec, uint16_t *op,
                               const uint16_t *gp) {
  const float inv_h = sycl::select_from_group(sub, inv_vec, H);
  uint16_t *dst = op + int64_t(H) * p.so_h + lane;
  const uint16_t *g_src = gp != nullptr ? gp + int64_t(H) * p.sg_h + lane : nullptr;
  auto store_ds = [&]<int Ds>() {
    float val = o_read_row<HeadGroupNum, Ds, H>() * inv_h;
    uint16_t out_bits;
    if (g_src != nullptr) {
      const uint16_t g_bits = g_src[Ds * 16];
      if (p.round_before_gate) {
        out_bits = uint16_t(qsa_attn::rounded_gate_bf16(val, g_bits));
      } else {
        const float gv =
            float(sycl::bit_cast<sycl::ext::oneapi::bfloat16>(g_bits));
        val *= 1.0f / (1.0f + sycl::native::exp(-gv));
        out_bits = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(val));
      }
    } else {
      out_bits = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(val));
    }
    dst[Ds * 16] = out_bits;
  };
  [&]<int... Ds>(std::integer_sequence<int, Ds...>) {
    (store_ds.template operator()<Ds>(), ...);
  }(std::make_integer_sequence<int, 16>{});
}

template <int HeadGroupNum, int H = 0>
Q4B_INLINE void store_all_out(const QsaSparseAttnParams &p, sycl::sub_group sub,
                              uint32_t lane, float inv_vec, uint16_t *op,
                              const uint16_t *gp) {
  store_head_out<HeadGroupNum, H>(p, sub, lane, inv_vec, op, gp);
  if constexpr (H + 1 < HeadGroupNum)
    store_all_out<HeadGroupNum, H + 1>(p, sub, lane, inv_vec, op, gp);
}

template <int HeadGroupNum, int H>
Q4B_INLINE void store_head_partial(sycl::sub_group sub, uint32_t lane,
                                   float inv_vec, float lse_vec, float *po,
                                   float *plse) {
  const float inv_h = sycl::select_from_group(sub, inv_vec, H);
  const float lse_h = sycl::select_from_group(sub, lse_vec, H);
  if (lane == 0)
    plse[H] = lse_h;
  float *dst = po + int64_t(H) * kD + lane;
  auto store_ds = [&]<int Ds>() {
    dst[Ds * 16] = o_read_row<HeadGroupNum, Ds, H>() * inv_h;
  };
  [&]<int... Ds>(std::integer_sequence<int, Ds...>) {
    (store_ds.template operator()<Ds>(), ...);
  }(std::make_integer_sequence<int, 16>{});
}

template <int HeadGroupNum, int H = 0>
Q4B_INLINE void store_all_partial(sycl::sub_group sub, uint32_t lane,
                                  float inv_vec, float lse_vec, float *po,
                                  float *plse) {
  store_head_partial<HeadGroupNum, H>(sub, lane, inv_vec, lse_vec, po, plse);
  if constexpr (H + 1 < HeadGroupNum)
    store_all_partial<HeadGroupNum, H + 1>(sub, lane, inv_vec, lse_vec, po, plse);
}

// Core tile walk for one sub-group: walks tiles first, first + stride, ...
// Accumulates into PVO and outputs per-head (ref, lsum) in lanes 0..HeadGroupNum-1.
template <int HeadGroupNum, bool Blocks, bool DeclareO = true>
Q4B_INLINE void attend_tiles_bdpas(const QsaSparseAttnBlockParams &P,
                                   sycl::sub_group sub, uint32_t lane,
                                   int row, int kvh, int first, int stride,
                                   float &ref_out, float &lsum_out) {
  // Load Q[16][8] = 128 GRFs
  Blk8 q[16];
  const uint64_t q_base =
      reinterpret_cast<uint64_t>(P.q_ptr) +
      (int64_t(row) * P.sq_n + int64_t(kvh * HeadGroupNum) * P.sq_h) * 2;
  const uint32_t safe_h = lane < uint32_t(HeadGroupNum) ? lane : 0u;
  const uint64_t q_row_addr = q_base + uint64_t(safe_h) * uint64_t(P.sq_h) * 2ull;
  const uint32_t qm = lane < uint32_t(HeadGroupNum) ? ~0u : 0u;
  #pragma unroll
  for (int c = 0; c < 16; ++c) {
    Blk8 v{};
#if defined(__SYCL_DEVICE_ONLY__)
    const uint64_t addr = q_row_addr + uint64_t(c) * 32ull;
    asm volatile("lsc_load.ugm.ca.ca.uc (M1, 16) %0:d32x8 flat[%1]:a64\n"
                 : "=rw"(v) : "rw"(addr));
#endif
    #pragma unroll
    for (int e = 0; e < 8; ++e) v[e] &= qm;
    q[c] = v;
  }

  const Blk16 sel = mxfp4_selectors();
  if constexpr (DeclareO)
    o_decl<HeadGroupNum>();
  o_zero<HeadGroupNum>();

  const int req = P.t2r_ptr[row];
  const bool req_ok = req >= 0 && req < P.num_requests;
  const int32_t *bt = P.bt_ptr + int64_t(req_ok ? req : 0) * P.sbt_r;
  const int64_t head_off = int64_t(kvh) * P.skv_h;
  const auto *kc = reinterpret_cast<const uint8_t *>(P.k_cache);
  const auto *vc = reinterpret_cast<const uint8_t *>(P.v_cache);

  int ntiles = (P.topk + kTile - 1) / kTile;
  auto bsel = [&]() {
    if constexpr (Blocks)
      return qsa_attn::BlockSelection(P, row);
    else
      return 0;
  }();
  if constexpr (Blocks) {
    ntiles = (bsel.tail_end + kTile - 1) / kTile;
  }
  const uint32_t keys_log2 =
      ntiles > 1 ? (4u + 32u - sycl::clz(uint32_t(ntiles - 1))) : 4u;
  const float tau =
      kTau + float(std::max(keys_log2, kTauKeysLog2) - kTauKeysLog2);

  auto resolve = [&](int tile, uint32_t &mask, float &bias) -> int64_t {
    if (tile >= ntiles) {
      mask = 0u;
      bias = -INFINITY;
      return -1;
    }
    const int pos = tile * kTile + int(lane);
    int tok = -1;
    if constexpr (Blocks) {
      const int entry = bsel.load(pos);
      tok = bsel.token(entry, pos);
    } else {
      if (pos < P.topk)
        tok = P.idx_ptr[int64_t(row) * P.sidx_r + pos];
    }
    const int64_t off_s = resolve_mxfp4_offset(P, bt, req_ok, head_off, tok);
    const bool valid = off_s >= 0;
    mask = valid ? ~0u : 0u;
    bias = valid ? 0.0f : -INFINITY;
    return off_s;
  };

  float ref = std::numeric_limits<float>::lowest();
  float lsum = 0.0f;
  bool first_valid = true;

  uint32_t mask = 0;
  float bias = -INFINITY;
  int64_t off_s = resolve(first, mask, bias);

  for (int tt = first; tt < ntiles; tt += stride) {
    const bool all_valid = sycl::all_of_group(sub, off_s >= 0);
    if (!all_valid && !sycl::any_of_group(sub, off_s >= 0)) {
      off_s = resolve(tt + stride, mask, bias);
      continue;
    }
    const uint64_t off = off_s >= 0 ? uint64_t(off_s) : 0ull;

    // Load 16 K rows (128 B each) + K scales
    Blk2 ksc{};
    load_scales_8(kc, off, ksc);
    Blk2 kr0[8], kr1[8];
    load_row_128<0>(kc, off, kr0[0]); load_row_128<1>(kc, off, kr0[1]);
    load_row_128<2>(kc, off, kr0[2]); load_row_128<3>(kc, off, kr0[3]);
    load_row_128<4>(kc, off, kr0[4]); load_row_128<5>(kc, off, kr0[5]);
    load_row_128<6>(kc, off, kr0[6]); load_row_128<7>(kc, off, kr0[7]);
    load_row_128<8>(kc, off, kr1[0]); load_row_128<9>(kc, off, kr1[1]);
    load_row_128<10>(kc, off, kr1[2]); load_row_128<11>(kc, off, kr1[3]);
    load_row_128<12>(kc, off, kr1[4]); load_row_128<13>(kc, off, kr1[5]);
    load_row_128<14>(kc, off, kr1[6]); load_row_128<15>(kc, off, kr1[7]);

    const Blk4 ks0 = scales_for_bdpas<0>(ksc, mask);
    const Blk4 ks1 = scales_for_bdpas<1>(ksc, mask);
    order_fence();

    Acc8 s0{}, s1{};
    auto qk_step = [&]<int C>() {
      Blk8 a0, a1, b0, b1;
      bdpas_dequant_chunk64<C, 0>(kr0[0], kr0[1], kr0[2], kr0[3], kr0[4], kr0[5], kr0[6], kr0[7], ks0, sel, mask, a0, a1);
      bdpas_dequant_chunk64<C, 1>(kr1[0], kr1[1], kr1[2], kr1[3], kr1[4], kr1[5], kr1[6], kr1[7], ks1, sel, mask, b0, b1);
      qk_block<2 * C>(s0, q[4 * C], q[4 * C + 1], a0);
      qk_block<2 * C + 1>(s0, q[4 * C + 2], q[4 * C + 3], a1);
      qk_block<2 * C>(s1, q[4 * C], q[4 * C + 1], b0);
      qk_block<2 * C + 1>(s1, q[4 * C + 2], q[4 * C + 3], b1);
    };
    qk_step.template operator()<0>();
    qk_step.template operator()<1>();
    qk_step.template operator()<2>();
    qk_step.template operator()<3>();

    // Scale logits BEFORE masking with -inf so sm_scale <= 0 never turns
    // masked -inf into NaN (0 * -inf) or +inf (negative * -inf).
    const float sm2 = P.sm_scale_log2;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      s0[e] *= sm2;
      s1[e] *= sm2;
    }
    if (!all_valid) {
      qk_bias<0>(s0, bias);
      qk_bias<1>(s1, bias);
    }

    // Issue V loads BEFORE softmax to overlap memory latency with softmax ALU
    Blk2 vsc{};
    load_scales_8(vc, off, vsc);
    Blk2 vr0[8], vr1[8];
    load_row_128<0>(vc, off, vr0[0]); load_row_128<1>(vc, off, vr0[1]);
    load_row_128<2>(vc, off, vr0[2]); load_row_128<3>(vc, off, vr0[3]);
    load_row_128<4>(vc, off, vr0[4]); load_row_128<5>(vc, off, vr0[5]);
    load_row_128<6>(vc, off, vr0[6]); load_row_128<7>(vc, off, vr0[7]);
    load_row_128<8>(vc, off, vr1[0]); load_row_128<9>(vc, off, vr1[1]);
    load_row_128<10>(vc, off, vr1[2]); load_row_128<11>(vc, off, vr1[3]);
    load_row_128<12>(vc, off, vr1[4]); load_row_128<13>(vc, off, vr1[5]);
    load_row_128<14>(vc, off, vr1[6]); load_row_128<15>(vc, off, vr1[7]);

    // Resolve next tile while V loads are in flight
    uint32_t next_mask = 0;
    float next_bias = -INFINITY;
    const int64_t next_off_s = resolve(tt + stride, next_mask, next_bias);

    // Lazy base-2 softmax (s0, s1 are already scaled by sm_scale_log2)
    float m0 = sycl::fmax(sycl::fmax(s0[0], s0[1]), sycl::fmax(s0[2], s0[3]));
    float m1 = sycl::fmax(sycl::fmax(s0[4], s0[5]), sycl::fmax(s0[6], s0[7]));
    float m2 = sycl::fmax(sycl::fmax(s1[0], s1[1]), sycl::fmax(s1[2], s1[3]));
    float m3 = sycl::fmax(sycl::fmax(s1[4], s1[5]), sycl::fmax(s1[6], s1[7]));
    const float tm = sycl::fmax(sycl::fmax(m0, m1), sycl::fmax(m2, m3));
    const bool up = tm > ref;
    const float nref = up ? tm + tau : ref;
    const float fac = up ? sycl::native::exp2(ref - nref) : 1.0f;
    const bool moved = up && !first_valid;
    ref = nref;
    first_valid = false;

    float pv[16], a0 = 0.0f, a1 = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      pv[e] = sycl::native::exp2(s0[e] - nref);
      a0 += pv[e];
      pv[8 + e] = sycl::native::exp2(s1[e] - nref);
      a1 += pv[8 + e];
    }
    lsum = lsum * fac + (a0 + a1);
    Blk4 pa{};
    pack_p_to_src2<HeadGroupNum>(pv, pa);

    if (sycl::any_of_group(sub, moved && lane < uint32_t(HeadGroupNum)))
      o_rescale<HeadGroupNum>(fac);

    const Blk4 vs0 = scales_for_bdpas<0>(vsc, mask);
    const Blk4 vs1 = scales_for_bdpas<1>(vsc, mask);
    order_fence();

    auto pv_step = [&]<int C>() {
      Blk8 va0, va1, vb0, vb1;
      bdpas_dequant_chunk64<C, 0>(vr0[0], vr0[1], vr0[2], vr0[3], vr0[4], vr0[5], vr0[6], vr0[7], vs0, sel, mask, va0, va1);
      bdpas_dequant_chunk64<C, 1>(vr1[0], vr1[1], vr1[2], vr1[3], vr1[4], vr1[5], vr1[6], vr1[7], vs1, sel, mask, vb0, vb1);
      Blk16 vt0, vt1;
      vt_interleave(va0, vb0, vt0);
      o_dpas<HeadGroupNum, 4 * C, 0>(vt0, pa);
      o_dpas<HeadGroupNum, 4 * C + 1, 512>(vt0, pa);
      vt_interleave(va1, vb1, vt1);
      o_dpas<HeadGroupNum, 4 * C + 2, 0>(vt1, pa);
      o_dpas<HeadGroupNum, 4 * C + 3, 512>(vt1, pa);
    };
    pv_step.template operator()<0>();
    pv_step.template operator()<1>();
    pv_step.template operator()<2>();
    pv_step.template operator()<3>();

    off_s = next_off_s;
    mask = next_mask;
    bias = next_bias;
  }

  ref_out = ref;
  lsum_out = lsum;
}

// Prefill kernel: N_SG independent (row, kvh) sub-groups per WG, 0 SLM, 0 barriers.
template <int HeadGroupNum, bool Blocks, int N_SG = 16>
struct PrefillKernel {
  QsaSparseAttnBlockParams P;
  void operator()(sycl::nd_item<1> it) const {
    const auto sub = it.get_sub_group();
    const uint32_t sg = sub.get_group_id()[0];
    const uint32_t lane = sub.get_local_id()[0];
    const uint32_t gid = uint32_t(it.get_group(0)) * N_SG + sg;
    const uint32_t total = uint32_t(P.rows) * uint32_t(P.num_kv_heads);
    if (gid >= total) return;
    const int row = int(gid / uint32_t(P.num_kv_heads));
    const int kvh = int(gid - uint32_t(row) * uint32_t(P.num_kv_heads));

    float ref = 0.0f, lsum = 0.0f;
    attend_tiles_bdpas<HeadGroupNum, Blocks>(P, sub, lane, row, kvh, 0, 1, ref, lsum);
    const float inv = lsum > 0.0f ? (1.0f / lsum) : 0.0f;
    const int head0 = kvh * HeadGroupNum;
    uint16_t *op = reinterpret_cast<uint16_t *>(P.o_ptr) +
                   int64_t(row) * P.so_n + int64_t(head0) * P.so_h;
    const uint16_t *gp = P.g_ptr != nullptr
                             ? reinterpret_cast<const uint16_t *>(P.g_ptr) +
                                   int64_t(row) * P.sg_n + int64_t(head0) * P.sg_h
                             : nullptr;
    store_all_out<HeadGroupNum>(P, sub, lane, inv, op, gp);
  }
  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<16>,
        DEEPKLOX_GRF_PROP(512)};
  }
};

// Decode kernel: LOCAL sub-groups per WG share 1 (row, kvh, split_id), combine via SLM.
template <int HeadGroupNum, int LOCAL, bool Blocks>
struct DecodeKernel {
  QsaSparseAttnBlockParams P;
  // SLM layout for LOCAL > 1:
  // o[LOCAL][HeadGroupNum][16 dim-blocks][16 lanes] f32 + ref[LOCAL][16] + lsum[LOCAL][16]
  static constexpr uint32_t kOElems = LOCAL * HeadGroupNum * 256;
  static constexpr uint32_t kMetaOff = kOElems * 4;
  static constexpr uint32_t kSlmBytes =
      LOCAL > 1 ? (kMetaOff + LOCAL * 2 * 64 + 64) : 64;

  void operator()(sycl::nd_item<1> it) const {
    const auto sub = it.get_sub_group();
    const uint32_t local = sub.get_group_id()[0];
    const uint32_t lane = sub.get_local_id()[0];
    const uint32_t wg = uint32_t(it.get_group(0));
    const int n_splits = P.n_splits;
    const int split_id = int(wg % uint32_t(n_splits));
    const uint32_t pair_id = wg / uint32_t(n_splits);
    const int row = int(pair_id / uint32_t(P.num_kv_heads));
    const int kvh = int(pair_id - uint32_t(row) * uint32_t(P.num_kv_heads));
    const int head0 = kvh * HeadGroupNum;
    const bool split = n_splits > 1;
    const int64_t ph = (int64_t(split_id) * P.rows + row) * P.num_heads;

    float ref = 0.0f, lsum = 0.0f;
    attend_tiles_bdpas<HeadGroupNum, Blocks>(
        P, sub, lane, row, kvh, split_id * LOCAL + int(local), n_splits * LOCAL,
        ref, lsum);

    if constexpr (LOCAL == 1) {
      const float inv = lsum > 0.0f ? (1.0f / lsum) : 0.0f;
      if (split) {
        const float lse = lsum > 0.0f ? (ref + sycl::log2(lsum)) : -INFINITY;
        store_all_partial<HeadGroupNum>(
            sub, lane, inv, lse, P.po_ptr + (ph + head0) * kD,
            P.plse_ptr + ph + head0);
      } else {
        uint16_t *op = reinterpret_cast<uint16_t *>(P.o_ptr) +
                       int64_t(row) * P.so_n + int64_t(head0) * P.so_h;
        const uint16_t *gp = P.g_ptr != nullptr
                                 ? reinterpret_cast<const uint16_t *>(P.g_ptr) +
                                       int64_t(row) * P.sg_n + int64_t(head0) * P.sg_h
                                 : nullptr;
        store_all_out<HeadGroupNum>(P, sub, lane, inv, op, gp);
      }
      return;
    } else {
      auto *smem = reinterpret_cast<uint8_t *>(deepklox::scratch_ptr<void>());
      auto *sh_o = reinterpret_cast<float *>(smem);
      auto *sh_meta = reinterpret_cast<float *>(smem + kMetaOff);
      // Store local O, ref, lsum to SLM
      sh_meta[local * 32 + lane] = ref;
      sh_meta[local * 32 + 16 + lane] = lsum;
      auto write_o = [&]<int Ds, int H>() {
        sh_o[((local * HeadGroupNum + H) * 16 + Ds) * 16 + lane] =
            o_read_row<HeadGroupNum, Ds, H>();
      };
      auto write_h = [&]<int H>() {
        [&]<int... Ds>(std::integer_sequence<int, Ds...>) {
          (write_o.template operator()<Ds, H>(), ...);
        }(std::make_integer_sequence<int, 16>{});
      };
      [&]<int... H>(std::integer_sequence<int, H...>) {
        (write_h.template operator()<H>(), ...);
      }(std::make_integer_sequence<int, HeadGroupNum>{});

      sycl::group_barrier(it.get_group());

      // Reduce across LOCAL partitions: each sub-group handles a subset of (h, ds) units
      constexpr int kUnits = HeadGroupNum * 16;
      for (int u = int(local); u < kUnits; u += LOCAL) {
        const int h = u / 16;
        const int ds = u % 16;
        float mx = -INFINITY;
        #pragma unroll
        for (int j = 0; j < LOCAL; ++j) {
          if (sh_meta[j * 32 + 16 + h] > 0.0f)
            mx = sycl::fmax(mx, sh_meta[j * 32 + h]);
        }
        float den = 0.0f;
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < LOCAL; ++j) {
          const float lj = sh_meta[j * 32 + 16 + h];
          if (lj > 0.0f) {
            const float f = sycl::native::exp2(sh_meta[j * 32 + h] - mx);
            den += lj * f;
            acc += sh_o[((j * HeadGroupNum + h) * 16 + ds) * 16 + lane] * f;
          }
        }
        const float inv = den > 0.0f ? (1.0f / den) : 0.0f;
        float val = acc * inv;
        if (split) {
          P.po_ptr[(ph + head0 + h) * kD + ds * 16 + lane] = val;
          if (ds == 0 && lane == 0)
            P.plse_ptr[ph + head0 + h] = den > 0.0f ? (mx + sycl::log2(den)) : -INFINITY;
        } else {
          uint16_t out_bits;
          if (P.g_ptr != nullptr) {
            const uint16_t g_bits =
                reinterpret_cast<const uint16_t *>(P.g_ptr)
                    [int64_t(row) * P.sg_n + int64_t(head0 + h) * P.sg_h + ds * 16 + lane];
            if (P.round_before_gate) {
              out_bits = uint16_t(qsa_attn::rounded_gate_bf16(val, g_bits));
            } else {
              const float gv =
                  float(sycl::bit_cast<sycl::ext::oneapi::bfloat16>(g_bits));
              val *= 1.0f / (1.0f + sycl::native::exp(-gv));
              out_bits = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(val));
            }
          } else {
            out_bits = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(val));
          }
          reinterpret_cast<uint16_t *>(P.o_ptr)
              [int64_t(row) * P.so_n + int64_t(head0 + h) * P.so_h + ds * 16 + lane] = out_bits;
        }
      }
    }
  }

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<16>,
        DEEPKLOX_GRF_PROP(512),
        sycl::ext::oneapi::experimental::work_group_scratch_size(kSlmBytes)};
  }
};

// Multi-row shared-KV store helper (16 active lanes = kRowsPerSg * HeadGroupNum
// heads) Templated on HasGate so ungated calls omit all 256 gate/sigmoid
// branches (5x smaller epilogue ISA). PermD: O register Ds lane n holds d = 64
// * (Ds / 4) + 8 * (Ds % 4) + 32 * (n / 8) + n % 8 instead of 16 * Ds + n.
template <int HeadGroupNum, int H16, bool HasGate = true, bool PermD = false>
Q4B_INLINE void store_head_out_16(const QsaSparseAttnParams &p,
                                  sycl::sub_group sub, uint32_t lane,
                                  float inv_vec, int row0, int head0) {
  constexpr int kRLocal = H16 / HeadGroupNum;
  constexpr int kHLocal = H16 % HeadGroupNum;
  const float inv_h = sycl::select_from_group(sub, inv_vec, H16);
  const uint32_t lane_d = PermD ? 32u * (lane >> 3) + (lane & 7u) : lane;
  uint16_t *dst = reinterpret_cast<uint16_t *>(p.o_ptr) +
                  int64_t(row0 + kRLocal) * p.so_n +
                  int64_t(head0 + kHLocal) * p.so_h + lane_d;
  const uint16_t *g_src = nullptr;
  if constexpr (HasGate) {
    if (p.g_ptr != nullptr) {
      g_src = reinterpret_cast<const uint16_t *>(p.g_ptr) +
              int64_t(row0 + kRLocal) * p.sg_n +
              int64_t(head0 + kHLocal) * p.sg_h + lane_d;
    }
  }
  auto store_ds = [&]<int Ds>() {
    constexpr int kOff = PermD ? 64 * (Ds / 4) + 8 * (Ds % 4) : 16 * Ds;
    float val = o_read_row_16<Ds, H16>() * inv_h;
    uint16_t out_bits;
    if constexpr (HasGate) {
      if (g_src != nullptr) {
        const uint16_t g_bits = g_src[kOff];
        if (p.round_before_gate) {
          out_bits = uint16_t(qsa_attn::rounded_gate_bf16(val, g_bits));
        } else {
          const float gv =
              float(sycl::bit_cast<sycl::ext::oneapi::bfloat16>(g_bits));
          val *= 1.0f / (1.0f + sycl::native::exp(-gv));
          out_bits = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(val));
        }
      } else {
        out_bits = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(val));
      }
    } else {
      out_bits = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(val));
    }
    dst[kOff] = out_bits;
  };
  [&]<int... Ds>(std::integer_sequence<int, Ds...>) {
    (store_ds.template operator()<Ds>(), ...);
  }(std::make_integer_sequence<int, 16>{});
}

template <int HeadGroupNum, int H16 = 0, bool HasGate = true,
          bool PermD = false>
Q4B_INLINE void store_all_out_16(const QsaSparseAttnParams &p,
                                 sycl::sub_group sub, uint32_t lane,
                                 float inv_vec, int row0, int head0) {
  store_head_out_16<HeadGroupNum, H16, HasGate, PermD>(p, sub, lane, inv_vec,
                                                       row0, head0);
  if constexpr (H16 + 1 < 16)
    store_all_out_16<HeadGroupNum, H16 + 1, HasGate, PermD>(
        p, sub, lane, inv_vec, row0, head0);
}

// Stage 1 of 2-Row Sorted-Union Prefill:
// 1) Fast 16-lane atomic SLM bitset overlap pre-filter (skips sort on low-overlap pairs)
// 2) In-register bitonic sort of both rows (4 KiB/SG SLM = 32 KiB/WG -> 12 WGs/XeCore)
// 3) 16-lane parallel binary-search partition (shared m2=3 first, r0-only m2=1, r1-only m2=2)
template <int N_SG = 8>
struct PrefillPairPlanKernel {
  QsaSparseAttnBlockParams P;
  uint32_t *union_buf;
  int32_t *pair_union_len;
  static constexpr uint32_t kSlmIntsPerSg = 1024u; // 512 + 512 uint32 = 4 KiB
  static constexpr uint32_t kSlmBytes = uint32_t(N_SG) * kSlmIntsPerSg * sizeof(uint32_t);

  void operator()(sycl::nd_item<1> it) const {
    const auto sub = it.get_sub_group();
    const uint32_t sg = sub.get_group_id()[0];
    const uint32_t lane = sub.get_local_id()[0];
    const uint32_t pair = uint32_t(it.get_group(0)) * uint32_t(N_SG) + sg;
    const uint32_t num_pairs = (uint32_t(P.rows) + 1u) >> 1;
    if (pair >= num_pairs) return;

    const int r0 = int(pair) * 2;
    const int r1 = r0 + 1;
    const int req0 = P.t2r_ptr[r0];
    const bool can_pair = (r1 < P.rows) && (req0 >= 0) &&
                          (req0 < P.num_requests) && (P.t2r_ptr[r1] == req0);
    if (!can_pair) {
      if (lane == 0) pair_union_len[pair] = 0;
      return;
    }

    const qsa_attn::BlockSelection bsel0(P, r0);
    const qsa_attn::BlockSelection bsel1(P, r1);
    if (bsel0.expanded <= 0 || bsel1.expanded <= 0) {
      if (lane == 0) pair_union_len[pair] = 0;
      return;
    }

    auto *slm_sg = reinterpret_cast<uint32_t *>(deepklox::scratch_ptr<void>()) +
                   sg * kSlmIntsPerSg;
    uint32_t *slm_a = slm_sg;
    uint32_t *slm_b = slm_sg + 512;

    const int n0 = bsel0.expanded >> 2; // <= 512
    const int n1 = bsel1.expanded >> 2; // <= 512
    const int lim0_blk = bsel0.limit >> 2;
    const int lim1_blk = bsel1.limit >> 2;

    // Race-free 2048-bit atomic SLM bitset (slm_a[0..63] = 256 B) to reject
    // low-overlap pairs (e.g. random) without running bitonic sort.
    #pragma unroll
    for (int j = 0; j < 4; ++j)
      slm_a[j * 16 + int(lane)] = 0u;
    sycl::group_barrier(sub);

    uint32_t v0_reg[32];
    int c0 = 0;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
      const int idx = j * 16 + int(lane);
      uint32_t key = 0xffffffffu;
      if (idx < n0) {
        const int e = bsel0.idx[idx];
        if (e >= 0 && e < bsel0.visible && e <= lim0_blk) {
          key = uint32_t(e);
          const uint32_t b = key & 2047u;
          sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                           sycl::memory_scope::sub_group,
                           sycl::access::address_space::local_space>(
              slm_a[b >> 5]).fetch_or(1u << (b & 31u));
          ++c0;
        }
      }
      v0_reg[j] = key;
    }
    sycl::group_barrier(sub);

    uint32_t v1_reg[32];
    int c1 = 0, hits = 0;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
      const int idx = j * 16 + int(lane);
      uint32_t key = 0xffffffffu;
      if (idx < n1) {
        const int e = bsel1.idx[idx];
        if (e >= 0 && e < bsel1.visible && e <= lim1_blk) {
          key = uint32_t(e);
          const uint32_t b = key & 2047u;
          hits += int((slm_a[b >> 5] >> (b & 31u)) & 1u);
          ++c1;
        }
      }
      v1_reg[j] = key;
    }

    const int valid0 = sycl::reduce_over_group(sub, c0, sycl::plus<int>());
    const int valid1 = sycl::reduce_over_group(sub, c1, sycl::plus<int>());
    const int total_hits = sycl::reduce_over_group(sub, hits, sycl::plus<int>());
    // 2048-bit Bloom filter: for 512 keys, false-positive rate p_fp = 1 - (1 - 1/2048)^512 ~= 0.221.
    // Expected hits / (valid0 + valid1) ~= 0.5 * (alpha + (1 - alpha) * p_fp):
    //   random (alpha ~= 0)            -> ~11.1%
    //   union breakeven (alpha = 1/3)  -> ~24.0%  (union_len <= 0.80 * (valid0 + valid1))
    // Gate at 17% (midpoint with >5-sigma margin on both sides).
    if (valid0 == 0 || valid1 == 0 || total_hits * 100 < (valid0 + valid1) * 17) {
      if (lane == 0) pair_union_len[pair] = 0;
      return;
    }

    // Block ids below 16384: per-row bitmaps in SLM give the same sorted
    // shared / r0-only / r1-only lists without sorting.
    const int max_vis = sycl::max(bsel0.visible, bsel1.visible);
    if (max_vis <= 16384) {
      const int nw = (max_vis + 31) >> 5;
      sycl::group_barrier(sub);
      for (int w = int(lane); w < nw; w += 16) {
        slm_a[w] = 0u;
        slm_b[w] = 0u;
      }
      sycl::group_barrier(sub);
      bool dup = false;
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        const uint32_t k0 = v0_reg[j];
        if (k0 != 0xffffffffu) {
          const uint32_t bit = 1u << (k0 & 31u);
          const uint32_t old =
              sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                               sycl::memory_scope::sub_group,
                               sycl::access::address_space::local_space>(
                  slm_a[k0 >> 5])
                  .fetch_or(bit);
          dup |= (old & bit) != 0u;
        }
        const uint32_t k1 = v1_reg[j];
        if (k1 != 0xffffffffu) {
          const uint32_t bit = 1u << (k1 & 31u);
          const uint32_t old =
              sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                               sycl::memory_scope::sub_group,
                               sycl::access::address_space::local_space>(
                  slm_b[k1 >> 5])
                  .fetch_or(bit);
          dup |= (old & bit) != 0u;
        }
      }
      sycl::group_barrier(sub);
      if (sycl::any_of_group(sub, dup)) {
        if (lane == 0)
          pair_union_len[pair] = 0;
        return;
      }
      int sh_cnt = 0, ao_cnt = 0, bo_cnt = 0;
      for (int w = int(lane); w < nw; w += 16) {
        const uint32_t a = slm_a[w], b = slm_b[w];
        sh_cnt += sycl::popcount(a & b);
        ao_cnt += sycl::popcount(a & ~b);
        bo_cnt += sycl::popcount(b & ~a);
      }
      const int n_shared =
          sycl::reduce_over_group(sub, sh_cnt, sycl::plus<int>());
      const int n_a_only =
          sycl::reduce_over_group(sub, ao_cnt, sycl::plus<int>());
      const int n_b_only =
          sycl::reduce_over_group(sub, bo_cnt, sycl::plus<int>());
      const int union_len = n_shared + n_a_only + n_b_only;
      if (union_len <= 0 || union_len * 10 > (valid0 + valid1) * 8) {
        if (lane == 0)
          pair_union_len[pair] = 0;
        return;
      }
      uint32_t *dst_u = union_buf + int64_t(pair) * 1024;
      int sh_base = 0, ao_base = n_shared, bo_base = n_shared + n_a_only;
      for (int wb = 0; wb < nw; wb += 16) {
        const int w = wb + int(lane);
        const uint32_t a = w < nw ? slm_a[w] : 0u;
        const uint32_t b = w < nw ? slm_b[w] : 0u;
        uint32_t ms = a & b, ma = a & ~b, mb = b & ~a;
        const int cs = sycl::popcount(ms), ca = sycl::popcount(ma),
                  cb = sycl::popcount(mb);
        int os = sh_base +
                 sycl::exclusive_scan_over_group(sub, cs, sycl::plus<int>());
        int oa = ao_base +
                 sycl::exclusive_scan_over_group(sub, ca, sycl::plus<int>());
        int ob = bo_base +
                 sycl::exclusive_scan_over_group(sub, cb, sycl::plus<int>());
        sh_base += sycl::reduce_over_group(sub, cs, sycl::plus<int>());
        ao_base += sycl::reduce_over_group(sub, ca, sycl::plus<int>());
        bo_base += sycl::reduce_over_group(sub, cb, sycl::plus<int>());
        const uint32_t kb = uint32_t(w) << 5;
        while (ms) {
          dst_u[os++] = ((kb + uint32_t(sycl::ctz(ms))) << 2) | 3u;
          ms &= ms - 1u;
        }
        while (ma) {
          dst_u[oa++] = ((kb + uint32_t(sycl::ctz(ma))) << 2) | 1u;
          ma &= ma - 1u;
        }
        while (mb) {
          dst_u[ob++] = ((kb + uint32_t(sycl::ctz(mb))) << 2) | 2u;
          mb &= mb - 1u;
        }
      }
      if (lane == 0)
        pair_union_len[pair] = union_len;
      return;
    }

    // Synchronize after reading the Bloom bitset in slm_a before overwriting slm_a (WAR).
    sycl::group_barrier(sub);

    // Sort r0 and r1 in registers (we already loaded v0_reg & v1_reg!)
    qsa_attn::sort_keys<32>(v0_reg);
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
      const int out_i = int(lane) * 32 + j;
      if (out_i < valid0)
        slm_a[out_i] = v0_reg[j];
    }

    qsa_attn::sort_keys<32>(v1_reg);
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
      const int out_i = int(lane) * 32 + j;
      if (out_i < valid1)
        slm_b[out_i] = v1_reg[j];
    }
    sycl::group_barrier(sub);

    // Fall back to exact 1-row path if either sorted selection contains duplicate
    // block IDs, since boolean membership would collapse duplicate multiplicities.
    bool dup = false;
    for (int j = 0; j < 32; ++j) {
      const int idx = int(lane) * 32 + j;
      if (idx + 1 < valid0 && slm_a[idx] == slm_a[idx + 1]) dup = true;
      if (idx + 1 < valid1 && slm_b[idx] == slm_b[idx + 1]) dup = true;
    }
    if (sycl::any_of_group(sub, dup)) {
      if (lane == 0) pair_union_len[pair] = 0;
      return;
    }

    // 16-lane parallel binary-search partition!
    auto bsearch = [](const uint32_t *arr, int len, uint32_t key) -> bool {
      int lo = 0, hi = len;
      while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (arr[mid] < key) lo = mid + 1;
        else                hi = mid;
      }
      return lo < len && arr[lo] == key;
    };

    uint32_t a_sh_mask = 0u;
    int sh_cnt = 0, ao_cnt = 0;
    const int a_base = int(lane) * 32;
    for (int j = 0; j < 32; ++j) {
      const int idx = a_base + j;
      if (idx >= valid0) break;
      const uint32_t key = slm_a[idx];
      if (bsearch(slm_b, valid1, key)) {
        a_sh_mask |= (1u << j);
        ++sh_cnt;
      } else {
        ++ao_cnt;
      }
    }

    uint32_t b_only_mask = 0u;
    int bo_cnt = 0;
    const int b_base = int(lane) * 32;
    for (int j = 0; j < 32; ++j) {
      const int idx = b_base + j;
      if (idx >= valid1) break;
      const uint32_t key = slm_b[idx];
      if (!bsearch(slm_a, valid0, key)) {
        b_only_mask |= (1u << j);
        ++bo_cnt;
      }
    }

    const int n_shared = sycl::reduce_over_group(sub, sh_cnt, sycl::plus<int>());
    const int n_a_only = sycl::reduce_over_group(sub, ao_cnt, sycl::plus<int>());
    const int n_b_only = sycl::reduce_over_group(sub, bo_cnt, sycl::plus<int>());
    const int union_len = n_shared + n_a_only + n_b_only;

    if (union_len <= 0 || union_len * 10 > (valid0 + valid1) * 8) {
      if (lane == 0) pair_union_len[pair] = 0;
      return;
    }

    int sh_off = sycl::exclusive_scan_over_group(sub, sh_cnt, sycl::plus<int>());
    int ao_off = n_shared + sycl::exclusive_scan_over_group(sub, ao_cnt, sycl::plus<int>());
    int bo_off = n_shared + n_a_only + sycl::exclusive_scan_over_group(sub, bo_cnt, sycl::plus<int>());

    uint32_t *dst_u = union_buf + int64_t(pair) * 1024;
    for (int j = 0; j < 32; ++j) {
      const int idx = a_base + j;
      if (idx >= valid0) break;
      const uint32_t key = slm_a[idx];
      if ((a_sh_mask >> j) & 1u)
        dst_u[sh_off++] = (key << 2) | 3u;
      else
        dst_u[ao_off++] = (key << 2) | 1u;
    }
    for (int j = 0; j < 32; ++j) {
      const int idx = b_base + j;
      if (idx >= valid1) break;
      if ((b_only_mask >> j) & 1u)
        dst_u[bo_off++] = (slm_b[idx] << 2) | 2u;
    }
    if (lane == 0) pair_union_len[pair] = union_len;
  }

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<16>,
        DEEPKLOX_GRF_PROP(128),
        sycl::ext::oneapi::experimental::work_group_scratch_size(kSlmBytes)};
  }
};

// Stage 2 of 2-Row Sorted-Union Prefill: pure 2-row fused BDPAS union kernel.
// Zero SLM, zero sort_keys, zero 1-row fallback, HasGate-specialized epilogue,
// and top-of-loop resolve -> 0 spills and minimal ISA well inside 80 KiB
// I-cache! The K / V dequant of PrefillUnionOnlyKernel split into pack (and)
// and bdpas parts, same instructions and operands as the fused forms.

using SelT = Blk16;

template <int C, int Half>
Q4B_INLINE Blk4 k_pack(const Blk2 (&r)[8], uint32_t mask) {
  Blk4 pk{};
#if defined(__SYCL_DEVICE_ONLY__)
#define ROW(i, op)                                                             \
  ".decl R" #i " v_type=G type=UD num_elts=8 alias=<%" #op ",%10>\n"
#define PACK(i, br, bs, l)                                                     \
  "and (M1_NM, 8) PK(" #br "," #bs ")<1> R" #i "(0,0)<1;1,0> %9(0," #l         \
  ")<0;1,0>\n"
#define Q4B_KP_BODY(PACKS)                                                     \
  asm("{\n" ROW(0, 1) ROW(1, 2) ROW(2, 3) ROW(3, 4) ROW(4, 5) ROW(5, 6) ROW(6, \
                                                                            7) \
          ROW(7,                                                               \
              8) ".decl PK v_type=G type=UD num_elts=64 alias=<%0,0>\n" PACKS  \
                 "}\n"                                                         \
      : "=rw"(pk)                                                              \
      : "rw"(r[0]), "rw"(r[1]), "rw"(r[2]), "rw"(r[3]), "rw"(r[4]),            \
        "rw"(r[5]), "rw"(r[6]), "rw"(r[7]), "rw"(mask), "P"(C * 32))
  if constexpr (Half == 0) {
    Q4B_KP_BODY(PACK(0, 0, 0, 0) PACK(1, 0, 8, 1) PACK(2, 1, 0, 2)
                    PACK(3, 1, 8, 3) PACK(4, 2, 0, 4) PACK(5, 2, 8, 5)
                        PACK(6, 3, 0, 6) PACK(7, 3, 8, 7));
  } else {
    Q4B_KP_BODY(PACK(0, 0, 0, 8) PACK(1, 0, 8, 9) PACK(2, 1, 0, 10)
                    PACK(3, 1, 8, 11) PACK(4, 2, 0, 12) PACK(5, 2, 8, 13)
                        PACK(6, 3, 0, 14) PACK(7, 3, 8, 15));
  }
#undef Q4B_KP_BODY
#undef ROW
#undef PACK
#endif
  return pk;
}

template <int C>
Q4B_INLINE void k_bdpas(const Blk4 &pk, const Blk4 &sct, const SelT &sel,
                        Blk8 &cv0, Blk8 &cv1) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm("{\n"
      ".decl S4 v_type=G type=UB num_elts=64 alias=<%3,%5>\n"
      ".decl SEL0 v_type=G type=UD num_elts=128 alias=<%4,192>\n"
      ".decl SEL1 v_type=G type=UD num_elts=128 alias=<%4,128>\n"
      ".decl SEL2 v_type=G type=UD num_elts=128 alias=<%4,64>\n"
      ".decl SEL3 v_type=G type=UD num_elts=128 alias=<%4,0>\n"
      ".decl ONE v_type=G type=UB num_elts=64 alias=<%4,960>\n"
      ".decl PK v_type=G type=UD num_elts=64 alias=<%2,0>\n"
      ".decl CV0 v_type=G type=bf num_elts=256 alias=<%0,0>\n"
      ".decl CV0B v_type=G type=bf num_elts=128 alias=<%0,256>\n"
      ".decl CV1 v_type=G type=bf num_elts=256 alias=<%1,0>\n"
      ".decl CV1B v_type=G type=bf num_elts=128 alias=<%1,256>\n"
      "bdpas.e2m1.e2m1.8.8 (M1_NM, 16) CV0.0 %%null.0 SEL0.0 PK.0 ONE(0,0) "
      "S4(0,0)\n"
      "bdpas.e2m1.e2m1.8.8 (M1_NM, 16) CV0B.0 %%null.0 SEL1.0 PK.0 ONE(0,0) "
      "S4(0,0)\n"
      "bdpas.e2m1.e2m1.8.8 (M1_NM, 16) CV1.0 %%null.0 SEL2.0 PK.0 ONE(0,0) "
      "S4(0,0)\n"
      "bdpas.e2m1.e2m1.8.8 (M1_NM, 16) CV1B.0 %%null.0 SEL3.0 PK.0 ONE(0,0) "
      "S4(0,0)\n"
      "}\n"
      : "=rw"(cv0), "=rw"(cv1)
      : "rw"(pk), "rw"(sct), "rw"(sel), "P"(C * 64));
#endif
}

// V pack of one key group (Hk 0: keys 0-7 from r = vr0, Hk 1: keys 8-15 from r
// = vr1), chunk BP.
template <int BP, int Hk>
Q4B_INLINE Blk4 v_pack(const Blk2 (&r)[8], uint32_t mask) {
  Blk4 pk{};
#if defined(__SYCL_DEVICE_ONLY__)
#define ROWV(i, op)                                                            \
  ".decl R" #i " v_type=G type=UD num_elts=8 alias=<%" #op ",%10>\n"
#define PKV(g, a, b, la, lb)                                                   \
  "and (M1_NM, 4) PK(" #g ",0)<1> R" #a "(0,0)<1;1,0> %9(0," #la ")<0;1,0>\n"  \
  "and (M1_NM, 4) PK(" #g ",4)<1> R" #b "(0,0)<1;1,0> %9(0," #lb ")<0;1,0>\n"  \
  "and (M1_NM, 4) PK(" #g ",8)<1> R" #a "(0,4)<1;1,0> %9(0," #la ")<0;1,0>\n"  \
  "and (M1_NM, 4) PK(" #g ",12)<1> R" #b "(0,4)<1;1,0> %9(0," #lb ")<0;1,0>\n"
#define Q4B_VP_BODY(PACKS)                                                     \
  asm("{\n" ROWV(0, 1) ROWV(1, 2) ROWV(2, 3) ROWV(3, 4) ROWV(4, 5) ROWV(5, 6)  \
          ROWV(6, 7) ROWV(                                                     \
              7,                                                               \
              8) ".decl PK v_type=G type=UD num_elts=64 alias=<%0,0>\n" PACKS  \
                 "}\n"                                                         \
      : "=rw"(pk)                                                              \
      : "rw"(r[0]), "rw"(r[1]), "rw"(r[2]), "rw"(r[3]), "rw"(r[4]),            \
        "rw"(r[5]), "rw"(r[6]), "rw"(r[7]), "rw"(mask), "P"(BP * 32))
  if constexpr (Hk == 0) {
    Q4B_VP_BODY(PKV(0, 0, 1, 0, 1) PKV(1, 2, 3, 2, 3) PKV(2, 4, 5, 4, 5)
                    PKV(3, 6, 7, 6, 7));
  } else {
    Q4B_VP_BODY(PKV(0, 0, 1, 8, 9) PKV(1, 2, 3, 10, 11) PKV(2, 4, 5, 12, 13)
                    PKV(3, 6, 7, 14, 15));
  }
#undef Q4B_VP_BODY
#undef ROWV
#undef PKV
#endif
  return pk;
}

// A-scale register of one V key group for chunk BP; the scale byte of (key l,
// block c) in scm is 64 * (c / 4) + 4 * l + c % 4.
template <int BP, int Hk> Q4B_INLINE uint32_t v_scale(const Blk2 &scm) {
  uint32_t s4 = 0;
#if defined(__SYCL_DEVICE_ONLY__)
  constexpr int kScOff = 64 * (BP / 2) + 2 * (BP % 2) + 32 * Hk;
  asm("{\n"
      ".decl SC v_type=G type=UB num_elts=128 alias=<%1,0>\n"
      ".decl S4 v_type=G type=UB num_elts=64 alias=<%0,0>\n"
      "mov (M1_NM, 8) S4(0,0)<1> SC(0,%2)<8;2,1>\n"
      "mov (M1_NM, 8) S4(0,32)<1> SC(0,%3)<8;2,1>\n"
      "}\n"
      : "=rw"(s4)
      : "rw"(scm), "P"(kScOff), "P"(kScOff + 4));
#endif
  return s4;
}

// Part 0: vta (steps 0 | 1), part 1: vtb (steps 2 | 3), from both key groups.
template <int Part>
Q4B_INLINE void v_bdpas(const Blk4 &pkl, const Blk4 &pkh, uint32_t s4l,
                        uint32_t s4h, const SelT &sel, Blk16 &vt) {
#if defined(__SYCL_DEVICE_ONLY__)
  constexpr int kSa = Part == 0 ? 192 : 64;
  constexpr int kSb = Part == 0 ? 128 : 0;
  asm("{\n"
      ".decl SA v_type=G type=UD num_elts=128 alias=<%5,%6>\n"
      ".decl SB v_type=G type=UD num_elts=128 alias=<%5,%7>\n"
      ".decl ONE v_type=G type=UB num_elts=64 alias=<%5,960>\n"
      ".decl PL v_type=G type=UD num_elts=64 alias=<%1,0>\n"
      ".decl PH v_type=G type=UD num_elts=64 alias=<%2,0>\n"
      ".decl SL v_type=G type=UB num_elts=64 alias=<%3,0>\n"
      ".decl SH v_type=G type=UB num_elts=64 alias=<%4,0>\n"
      ".decl DAL v_type=G type=bf num_elts=128 alias=<%0,0>\n"
      ".decl DAH v_type=G type=bf num_elts=128 alias=<%0,256>\n"
      ".decl DBL v_type=G type=bf num_elts=128 alias=<%0,512>\n"
      ".decl DBH v_type=G type=bf num_elts=128 alias=<%0,768>\n"
      "bdpas.e2m1.e2m1.8.8 (M1_NM, 16) DAL.0 %%null.0 SA.0 PL.0 ONE(0,0) "
      "SL(0,0)\n"
      "bdpas.e2m1.e2m1.8.8 (M1_NM, 16) DAH.0 %%null.0 SA.0 PH.0 ONE(0,0) "
      "SH(0,0)\n"
      "bdpas.e2m1.e2m1.8.8 (M1_NM, 16) DBL.0 %%null.0 SB.0 PL.0 ONE(0,0) "
      "SL(0,0)\n"
      "bdpas.e2m1.e2m1.8.8 (M1_NM, 16) DBH.0 %%null.0 SB.0 PH.0 ONE(0,0) "
      "SH(0,0)\n"
      "}\n"
      : "=rw"(vt)
      : "rw"(pkl), "rw"(pkh), "rw"(s4l), "rw"(s4h), "rw"(sel), "P"(kSa),
        "P"(kSb));
#endif
}

// V dequant part (as v_bdpas) with the packs of key group Hk for chunk BP + 1
// interleaved, 4 ands per bdpas.
template <int Part, int BP, int Hk>
Q4B_INLINE void v_bdpas_il(const Blk4 &pkl, const Blk4 &pkh, uint32_t s4l,
                           uint32_t s4h, const SelT &sel, const Blk2 (&r)[8],
                           uint32_t mask, Blk16 &vt, Blk4 &pkn) {
#if defined(__SYCL_DEVICE_ONLY__)
  constexpr int kSa = Part == 0 ? 192 : 64;
  constexpr int kSb = Part == 0 ? 128 : 0;
#define ROWV(i, op)                                                            \
  ".decl R" #i " v_type=G type=UD num_elts=8 alias=<%" #op ",%18>\n"
#define PKV(g, a, b, la, lb)                                                   \
  "and (M1_NM, 4) PN(" #g ",0)<1> R" #a "(0,0)<1;1,0> %15(0," #la ")<0;1,0>\n" \
  "and (M1_NM, 4) PN(" #g ",4)<1> R" #b "(0,0)<1;1,0> %15(0," #lb ")<0;1,0>\n" \
  "and (M1_NM, 4) PN(" #g ",8)<1> R" #a "(0,4)<1;1,0> %15(0," #la ")<0;1,0>\n" \
  "and (M1_NM, 4) PN(" #g ",12)<1> R" #b "(0,4)<1;1,0> %15(0," #lb             \
  ")<0;1,0>\n"
#define Q4B_VIL_BODY(P0, P1, P2, P3)                                           \
  asm("{\n" ROWV(0, 7) ROWV(1, 8) ROWV(2, 9) ROWV(3, 10) ROWV(4, 11)           \
          ROWV(5, 12) ROWV(6, 13) ROWV(                                        \
              7,                                                               \
              14) ".decl SA v_type=G type=UD num_elts=128 alias=<%6,%16>\n"    \
                  ".decl SB v_type=G type=UD num_elts=128 alias=<%6,%17>\n"    \
                  ".decl ONE v_type=G type=UB num_elts=64 alias=<%6,960>\n"    \
                  ".decl PL v_type=G type=UD num_elts=64 alias=<%2,0>\n"       \
                  ".decl PH v_type=G type=UD num_elts=64 alias=<%3,0>\n"       \
                  ".decl PN v_type=G type=UD num_elts=64 alias=<%1,0>\n"       \
                  ".decl SL v_type=G type=UB num_elts=64 alias=<%4,0>\n"       \
                  ".decl SH v_type=G type=UB num_elts=64 alias=<%5,0>\n"       \
                  ".decl DAL v_type=G type=bf num_elts=128 alias=<%0,0>\n"     \
                  ".decl DAH v_type=G type=bf num_elts=128 alias=<%0,256>\n"   \
                  ".decl DBL v_type=G type=bf num_elts=128 alias=<%0,512>\n"   \
                  ".decl DBH v_type=G type=bf num_elts=128 alias=<%0,768>\n"   \
                  "bdpas.e2m1.e2m1.8.8 (M1_NM, 16) DAL.0 %%null.0 SA.0 PL.0 "  \
                  "ONE(0,0) SL(0,0)\n" P0 "fence_sw\n"                         \
                  "bdpas.e2m1.e2m1.8.8 (M1_NM, 16) DAH.0 %%null.0 SA.0 PH.0 "  \
                  "ONE(0,0) SH(0,0)\n" P1 "fence_sw\n"                         \
                  "bdpas.e2m1.e2m1.8.8 (M1_NM, 16) DBL.0 %%null.0 SB.0 PL.0 "  \
                  "ONE(0,0) SL(0,0)\n" P2 "fence_sw\n"                         \
                  "bdpas.e2m1.e2m1.8.8 (M1_NM, 16) DBH.0 %%null.0 SB.0 PH.0 "  \
                  "ONE(0,0) SH(0,0)\n" P3 "}\n"                                \
      : "=rw"(vt), "=rw"(pkn)                                                  \
      : "rw"(pkl), "rw"(pkh), "rw"(s4l), "rw"(s4h), "rw"(sel), "rw"(r[0]),     \
        "rw"(r[1]), "rw"(r[2]), "rw"(r[3]), "rw"(r[4]), "rw"(r[5]),            \
        "rw"(r[6]), "rw"(r[7]), "rw"(mask), "P"(kSa), "P"(kSb),                \
        "P"((BP + 1) * 32))
  if constexpr (Hk == 0) {
    Q4B_VIL_BODY(PKV(0, 0, 1, 0, 1), PKV(1, 2, 3, 2, 3), PKV(2, 4, 5, 4, 5),
                 PKV(3, 6, 7, 6, 7));
  } else {
    Q4B_VIL_BODY(PKV(0, 0, 1, 8, 9), PKV(1, 2, 3, 10, 11), PKV(2, 4, 5, 12, 13),
                 PKV(3, 6, 7, 14, 15));
  }
#undef Q4B_VIL_BODY
#undef ROWV
#undef PKV
#endif
}

// V^T path: V gathered with lane = key (the e2m1 B layout of bdpas),
// dequantized by one-hot A selectors straight into V^T (the PV A operand), PV
// as O^T = V^T P^T. PVO register d then holds O[lane][d].
using BlkV = vec_t<uint32_t, 32>;

// K selectors of mxfp4_selectors_il plus the V^T A selector (rows m pick k = m)
// in its unused registers 11-14.
Q4B_INLINE Blk16 mxfp4_selectors_il_vt() {
  Blk16 sel = mxfp4_selectors_il();
#if defined(__SYCL_DEVICE_ONLY__)
#define VS(g, l, v) "mov (M1_NM, 1) E(" #g "," #l ")<1> " #v ":ud\n"
  asm("{\n"
      ".decl E v_type=G type=UD num_elts=256 alias=<%0,0>\n" VS(11, 0, 0x2)
          VS(11, 8, 0x20) VS(12, 0, 0x200) VS(12, 8, 0x2000) VS(13, 0, 0x20000)
              VS(13, 8, 0x200000) VS(14, 0, 0x2000000)
                  VS(14, 8, 0x20000000) "}\n"
      : "+rw"(sel));
#undef VS
#endif
  return sel;
}

// V^T A selector, rows m pick k = 56 + m.
Q4B_INLINE Blk4 vt_selector7() {
  Blk4 e{};
#if defined(__SYCL_DEVICE_ONLY__)
#define VZ(g) "mov (M1_NM, 16) E(" #g ",0)<1> 0x0:ud\n"
#define VS(g, l, v) "mov (M1_NM, 1) E(" #g "," #l ")<1> " #v ":ud\n"
  asm("{\n"
      ".decl E v_type=G type=UD num_elts=64 alias=<%0,0>\n" VZ(0) VZ(1) VZ(2)
          VZ(3) VS(0, 7, 0x2) VS(0, 15, 0x20) VS(1, 7, 0x200) VS(1, 15, 0x2000)
              VS(2, 7, 0x20000) VS(2, 15, 0x200000) VS(3, 7, 0x2000000)
                  VS(3, 15, 0x20000000) "}\n"
      : "=rw"(e));
#undef VZ
#undef VS
#endif
  return e;
}

// 16 V rows (lane = key) as 4 d32x8 gathers: register g, lane l = bytes
// 4g..4g+3 of key l.
Q4B_INLINE void load_v_t(const uint8_t *base, uint64_t off, BlkV &vg) {
#if defined(__SYCL_DEVICE_ONLY__)
  const uint64_t a = reinterpret_cast<uint64_t>(base) + off;
  asm volatile("{\n"
               ".decl G0 v_type=G type=UD num_elts=128 alias=<%0,0>\n"
               ".decl G1 v_type=G type=UD num_elts=128 alias=<%0,512>\n"
               ".decl G2 v_type=G type=UD num_elts=128 alias=<%0,1024>\n"
               ".decl G3 v_type=G type=UD num_elts=128 alias=<%0,1536>\n"
               "lsc_load.ugm.ca.ca.uc (M1, 16) G0:d32x8 flat[%1]:a64\n"
               "lsc_load.ugm.ca.ca.uc (M1, 16) G1:d32x8 flat[%1+0x20]:a64\n"
               "lsc_load.ugm.ca.ca.uc (M1, 16) G2:d32x8 flat[%1+0x40]:a64\n"
               "lsc_load.ugm.ca.ca.uc (M1, 16) G3:d32x8 flat[%1+0x60]:a64\n"
               "}\n"
               : "=rw"(vg)
               : "rw"(a));
#endif
}

// O^T rows 8g .. 8g + 7 (g = G .. G + 3) += V^T (buf) . P^T (pt, VNNI key
// pairs).
template <int G> Q4B_INLINE void vt_dpas4(const Blk16 &buf, const Blk8 &pt) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("{\n"
               ".decl O0 v_type=G type=F num_elts=128 alias=<PVO,%2>\n"
               ".decl O1 v_type=G type=F num_elts=128 alias=<PVO,%3>\n"
               ".decl O2 v_type=G type=F num_elts=128 alias=<PVO,%4>\n"
               ".decl O3 v_type=G type=F num_elts=128 alias=<PVO,%5>\n"
               ".decl A0 v_type=G type=UD num_elts=64 alias=<%0,0>\n"
               ".decl A1 v_type=G type=UD num_elts=64 alias=<%0,256>\n"
               ".decl A2 v_type=G type=UD num_elts=64 alias=<%0,512>\n"
               ".decl A3 v_type=G type=UD num_elts=64 alias=<%0,768>\n"
               ".decl PT v_type=G type=UD num_elts=128 alias=<%1,0>\n"
               "dpas.bf.bf.8.8 (M1_NM, 16) O0.0 O0.0 PT.0 A0(0,0)\n"
               "dpas.bf.bf.8.8 (M1_NM, 16) O1.0 O1.0 PT.0 A1(0,0)\n"
               "dpas.bf.bf.8.8 (M1_NM, 16) O2.0 O2.0 PT.0 A2(0,0)\n"
               "dpas.bf.bf.8.8 (M1_NM, 16) O3.0 O3.0 PT.0 A3(0,0)\n"
               "}\n"
               :
               : "rw"(buf), "rw"(pt), "P"(G * 512), "P"(G * 512 + 512),
                 "P"(G * 512 + 1024), "P"(G * 512 + 1536));
#endif
}

// Dequant of V^T rows d = 8g .. 8g + 7 (g = G .. G + N - 1, one scale block)
// into buf (4 registers each): B window at register g with the selector in sel
// registers 11-14 (k = m), or at g - 7 with e7 (k = 56 + m). sreg (set to unit
// scales before the loop) keeps the B scales; each group writes the 16 bytes of
// the block its selector reads (block stride 32 B).
#define Q4B_VTSDECL ".decl S v_type=G type=UB num_elts=64 alias=<%1,0>\n"
#define Q4B_VTSMOV "mov (M1_NM, 16) S(0,%14)<1> SC(%12,%13)<4;1,0>\n"
#define Q4B_VTW(g) ((g) < 24 ? (g) : (g) - 7)
#define Q4B_VTE(g) ((g) < 24 ? 1 : 0)
template <int G, int N>
Q4B_INLINE void vt_bdpas(const BlkV &vg, const Blk4 &e7, const Blk2 &scm,
                         const SelT &sel, vec_t<uint32_t, 4 * N> &buf,
                         uint32_t &sreg) {
#if defined(__SYCL_DEVICE_ONLY__)
  static_assert(N == 2 || N == 4, "N");
  constexpr int kB = G / 4;
#define Q4B_VTD                                                                \
  ".decl SC v_type=G type=UB num_elts=128 alias=<%3,0>\n" Q4B_VTSDECL          \
  ".decl EA v_type=G type=UD num_elts=64 alias=<%5,704>\n"                     \
  ".decl EB v_type=G type=UD num_elts=64 alias=<%4,0>\n"                       \
  ".decl ONE v_type=G type=UB num_elts=64 alias=<%5,960>\n"                    \
  ".decl W0 v_type=G type=UD num_elts=128 alias=<%2,%6>\n"                     \
  ".decl W1 v_type=G type=UD num_elts=128 alias=<%2,%7>\n"                     \
  ".decl D0 v_type=G type=bf num_elts=128 alias=<%0,0>\n"                      \
  ".decl D1 v_type=G type=bf num_elts=128 alias=<%0,256>\n" Q4B_VTSMOV
#define Q4B_VTB(i, ev)                                                         \
  "bdpas.e2m1.e2m1.8.8 (M1_NM, 16) D" #i ".0 %%null.0 W" #i ".0 " ev           \
  ".0 S(0,0) ONE(0,0)\n"
#define Q4B_VTOPS(...)                                                                                          \
        : "=rw"(buf), "+rw"(sreg)                                                                                      \
        : "rw"(vg), "rw"(scm), "rw"(e7), "rw"(sel), "P"(Q4B_VTW(G) * 64), "P"(Q4B_VTW(G + 1) * 64),                    \
          "P"(Q4B_VTW(G + 2 < 32 ? G + 2 : G) * 64), "P"(Q4B_VTW(G + 3 < 32 ? G + 3 : G) * 64), "P"(0), "P"(0),        \
          "P"(kB / 4), "P"(kB % 4), "P"(Q4B_VTE(G) ? 0 : 32)
  // Selector choice per g is fixed by G: all g of one call use the same
  // selector (g < 24 or g >= 24).
  static_assert(Q4B_VTE(G) == Q4B_VTE(G + N - 1), "mixed selectors");
  if constexpr (N == 2) {
    if constexpr (Q4B_VTE(G)) {
      asm("{\n" Q4B_VTD Q4B_VTB(0, "EA") Q4B_VTB(1, "EA") "}\n" Q4B_VTOPS());
    } else {
      asm("{\n" Q4B_VTD Q4B_VTB(0, "EB") Q4B_VTB(1, "EB") "}\n" Q4B_VTOPS());
    }
  } else {
#define Q4B_VTD4                                                               \
  ".decl W2 v_type=G type=UD num_elts=128 alias=<%2,%8>\n"                     \
  ".decl W3 v_type=G type=UD num_elts=128 alias=<%2,%9>\n"                     \
  ".decl D2 v_type=G type=bf num_elts=128 alias=<%0,512>\n"                    \
  ".decl D3 v_type=G type=bf num_elts=128 alias=<%0,768>\n"
    if constexpr (Q4B_VTE(G)) {
      asm("{\n" Q4B_VTD Q4B_VTD4 Q4B_VTB(0, "EA") Q4B_VTB(1, "EA")
              Q4B_VTB(2, "EA") Q4B_VTB(3, "EA") "}\n" Q4B_VTOPS());
    } else {
      asm("{\n" Q4B_VTD Q4B_VTD4 Q4B_VTB(0, "EB") Q4B_VTB(1, "EB")
              Q4B_VTB(2, "EB") Q4B_VTB(3, "EB") "}\n" Q4B_VTOPS());
    }
#undef Q4B_VTD4
  }
#undef Q4B_VTD
#undef Q4B_VTB
#undef Q4B_VTOPS
#endif
}

template <int G, int N>
Q4B_INLINE void vt_dpas(const vec_t<uint32_t, 4 * N> &buf, const Blk8 &pt) {
#if defined(__SYCL_DEVICE_ONLY__)
  if constexpr (N == 2) {
    asm volatile("{\n"
                 ".decl O0 v_type=G type=F num_elts=128 alias=<PVO,%2>\n"
                 ".decl O1 v_type=G type=F num_elts=128 alias=<PVO,%3>\n"
                 ".decl A0 v_type=G type=UD num_elts=64 alias=<%0,0>\n"
                 ".decl A1 v_type=G type=UD num_elts=64 alias=<%0,256>\n"
                 ".decl PT v_type=G type=UD num_elts=128 alias=<%1,0>\n"
                 "dpas.bf.bf.8.8 (M1_NM, 16) O0.0 O0.0 PT.0 A0(0,0)\n"
                 "dpas.bf.bf.8.8 (M1_NM, 16) O1.0 O1.0 PT.0 A1(0,0)\n"
                 "}\n"
                 :
                 : "rw"(buf), "rw"(pt), "P"(G * 512), "P"(G * 512 + 512));
  } else {
    vt_dpas4<G>(buf, pt);
  }
#endif
}

// P^T in the VNNI B layout: register kp, lane q = (P[2kp][q], P[2kp + 1][q]) as
// BF16.
Q4B_INLINE Blk8 pack_pt(const float *p) {
  Blk8 pt{};
#if defined(__SYCL_DEVICE_ONLY__)
#define PK(g, a, b)                                                            \
  "mov (M1_NM, 16) T(" #g ",0)<2> %" #a "(0,0)<1;1,0>\n"                       \
  "mov (M1_NM, 16) T(" #g ",1)<2> %" #b "(0,0)<1;1,0>\n"
  asm("{\n"
      ".decl T v_type=G type=bf num_elts=256 alias=<%0,0>\n" PK(0, 1, 2)
          PK(1, 3, 4) PK(2, 5, 6) PK(3, 7, 8) PK(4, 9, 10) PK(5, 11, 12)
              PK(6, 13, 14) PK(7, 15, 16) "}\n"
      : "=rw"(pt)
      : "rw"(p[0]), "rw"(p[1]), "rw"(p[2]), "rw"(p[3]), "rw"(p[4]), "rw"(p[5]),
        "rw"(p[6]), "rw"(p[7]), "rw"(p[8]), "rw"(p[9]), "rw"(p[10]),
        "rw"(p[11]), "rw"(p[12]), "rw"(p[13]), "rw"(p[14]), "rw"(p[15]));
#undef PK
#endif
  return pt;
}

template <int D = 0> Q4B_INLINE void o_rescale_t(float fac) {
#if defined(__SYCL_DEVICE_ONLY__)
#define Q4B_MT(r)                                                              \
  "mul (M1_NM, 16) O(" #r ",0)<1> O(" #r ",0)<1;1,0> FA(0,0)<1;1,0>\n"
  asm volatile("{\n"
               ".decl O v_type=G type=F num_elts=256 alias=<PVO,%1>\n"
               ".decl FA v_type=G type=F num_elts=16 alias=<%0,0>\n" Q4B_MT(0)
                   Q4B_MT(1) Q4B_MT(2) Q4B_MT(3) Q4B_MT(4) Q4B_MT(5) Q4B_MT(6)
                       Q4B_MT(7) Q4B_MT(8) Q4B_MT(9) Q4B_MT(10) Q4B_MT(11)
                           Q4B_MT(12) Q4B_MT(13) Q4B_MT(14) Q4B_MT(15) "}\n"
               :
               : "rw"(fac), "P"(D * 1024));
#undef Q4B_MT
#endif
  if constexpr (D + 1 < 16)
    o_rescale_t<D + 1>(fac);
}

template <int D> Q4B_INLINE float o_read_t() {
  float val = 0.0f;
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("{\n.decl SRC v_type=G type=F num_elts=16 alias=<PVO,%1>\n"
               "mov (M1_NM, 16) %0(0,0)<1> SRC(0,0)<1;1,0>\n}\n"
               : "=rw"(val)
               : "P"(D * 64));
#endif
  return val;
}

// O^T epilogue; needs 32 B aligned output / gate rows (checked by the
// launcher).
template <bool HasGate>
Q4B_INLINE void store_out_t(const QsaSparseAttnParams &p, uint32_t lane,
                            float inv, int row0, int head0) {
  const int r = row0 + int(lane >> 3), h = head0 + int(lane & 7u);
  uint16_t *dst = reinterpret_cast<uint16_t *>(p.o_ptr) + int64_t(r) * p.so_n +
                  int64_t(h) * p.so_h;
  const uint16_t *g_src = nullptr;
  if constexpr (HasGate) {
    if (p.g_ptr != nullptr)
      g_src = reinterpret_cast<const uint16_t *>(p.g_ptr) +
              int64_t(r) * p.sg_n + int64_t(h) * p.sg_h;
  }
  auto out_bf16 = [&](float val, uint16_t g_bits) -> uint32_t {
    if constexpr (HasGate) {
      if (g_src != nullptr) {
        if (p.round_before_gate)
          return uint32_t(uint16_t(qsa_attn::rounded_gate_bf16(val, g_bits)));
        const float gv =
            float(sycl::bit_cast<sycl::ext::oneapi::bfloat16>(g_bits));
        val *= 1.0f / (1.0f + sycl::native::exp(-gv));
      }
    }
    return uint32_t(sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(val)));
  };
  auto store_k = [&]<int K>() {
    Blk8 gw{};
    if constexpr (HasGate) {
      if (g_src != nullptr)
        gw = *reinterpret_cast<const Blk8 *>(g_src + 16 * K);
    }
    Blk8 ow;
    auto pair = [&]<int J>() {
      const uint32_t lo =
          out_bf16(o_read_t<16 * K + 2 * J>() * inv, uint16_t(gw[J] & 0xffffu));
      const uint32_t hi =
          out_bf16(o_read_t<16 * K + 2 * J + 1>() * inv, uint16_t(gw[J] >> 16));
      ow[J] = lo | (hi << 16);
    };
    [&]<int... Js>(std::integer_sequence<int, Js...>) {
      (pair.template operator()<Js>(), ...);
    }(std::make_integer_sequence<int, 8>{});
    *reinterpret_cast<Blk8 *>(dst + 16 * K) = ow;
  };
  [&]<int... Ks>(std::integer_sequence<int, Ks...>) {
    (store_k.template operator()<Ks>(), ...);
  }(std::make_integer_sequence<int, 16>{});
}

template <int HeadGroupNum, bool HasGate, int N_SG = 8, bool VT = false>
struct PrefillUnionOnlyKernel {
  static_assert(HeadGroupNum == 8, "PrefillUnionOnlyKernel supports HeadGroupNum == 8");
  QsaSparseAttnBlockParams P;
  const uint32_t *union_buf;
  const int32_t *pair_union_len;

  void operator()(sycl::nd_item<1> it) const {
    const auto sub = it.get_sub_group();
    const uint32_t sg = sub.get_group_id()[0];
    const uint32_t lane = sub.get_local_id()[0];
    const uint32_t gid = uint32_t(it.get_group(0)) * uint32_t(N_SG) + sg;
    const uint32_t num_pairs = (uint32_t(P.rows) + 1u) >> 1;
    const uint32_t total = num_pairs * uint32_t(P.num_kv_heads);
    if (gid >= total) return;

    // Last pairs first: causal rows grow with the pair id, so the long ones
    // start early.
    const uint32_t gpair = gid / uint32_t(P.num_kv_heads);
    const int pair = int(num_pairs - 1u - gpair);
    const int union_len = pair_union_len[pair];
    if (union_len <= 0) return;

    const int kvh = int(gid - gpair * uint32_t(P.num_kv_heads));
    const int r0 = pair * 2;
    const int r1 = r0 + 1;
    const int req0 = P.t2r_ptr[r0];
    int lim0, lim1, tstart0, tstart1, tails0, tails1;
    {
      const qsa_attn::BlockSelection bsel0(P, r0);
      const qsa_attn::BlockSelection bsel1(P, r1);
      lim0 = bsel0.limit;
      lim1 = bsel1.limit;
      tstart0 = bsel0.tail_start;
      tstart1 = bsel1.tail_start;
      tails0 = bsel0.tail_end - bsel0.expanded;
      tails1 = bsel1.tail_end - bsel1.expanded;
    }
    const uint32_t *u_ptr = union_buf + int64_t(pair) * 1024;

    o_decl_16();

    Blk8 q[16];
    const uint32_t r_local = lane >> 3; // 0 for r0, 1 for r1
    const uint32_t h_local = lane & 7u;
    const uint64_t q_row_addr =
        reinterpret_cast<uint64_t>(P.q_ptr) +
        (int64_t(r0 + int(r_local)) * P.sq_n +
         int64_t(kvh * HeadGroupNum + int(h_local)) * P.sq_h) * 2ull;
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
      Blk8 v{};
#if defined(__SYCL_DEVICE_ONLY__)
      const uint64_t addr = q_row_addr + uint64_t(c) * 32ull;
      asm volatile("lsc_load.ugm.ca.ca.uc (M1, 16) %0:d32x8 flat[%1]:a64\n"
                   : "=rw"(v) : "rw"(addr));
#endif
      q[c] = v;
    }
// Reorder each 64-d chunk of Q to the K dequant's lane order: register r of
// q[4C + j] holds the BF16 pair (d = 64C + 8j + r, d = 64C + 32 + 8j + r).
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      Blk8 nat[4] = {q[4 * c], q[4 * c + 1], q[4 * c + 2], q[4 * c + 3]};
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        Blk8 v;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const int x = 8 * jj + r, y = 32 + 8 * jj + r;
          const uint32_t lo =
              (nat[x >> 4][(x & 15) >> 1] >> ((x & 1) * 16)) & 0xffffu;
          const uint32_t hi =
              (nat[y >> 4][(y & 15) >> 1] >> ((y & 1) * 16)) & 0xffffu;
          v[r] = lo | (hi << 16);
        }
        q[4 * c + jj] = v;
      }
    }

    // V^T path: Q kept in SLM (8 KiB per sub-group), each 64-d chunk reloaded
    // per tile.
    constexpr bool kQS = VT;
    uint32_t q_slm = 0;
    if constexpr (kQS) {
      q_slm =
          uint32_t(reinterpret_cast<uintptr_t>(deepklox::scratch_ptr<void>())) +
          sg * 8192u;
#pragma unroll
      for (int c = 0; c < 16; ++c)
        slm_store_q(q_slm + uint32_t(c) * 512u, q[c]);
      sycl::group_barrier(sub);
    }

    const Blk16 sel = VT ? mxfp4_selectors_il_vt() : mxfp4_selectors_il();
    o_zero_16();
    Blk4 vte{};
    if constexpr (VT)
      vte = vt_selector7();
    uint32_t vsreg = 0x7F7F7F7Fu;

    const int32_t *bt = P.bt_ptr + int64_t(req0) * P.sbt_r;
    const int64_t head_off = int64_t(kvh) * P.skv_h;
    const auto *kc = reinterpret_cast<const uint8_t *>(P.k_cache);
    const auto *vc = reinterpret_cast<const uint8_t *>(P.v_cache);

    const int ntiles_u = (union_len + 3) >> 2;
    const int ntiles_total = ntiles_u + ((tails0 > 0 || tails1 > 0) ? 1 : 0);
    const uint32_t keys_log2 =
        ntiles_total > 1 ? (4u + 32u - sycl::clz(uint32_t(ntiles_total - 1))) : 4u;
    const float tau =
        kTau + float(std::max(keys_log2, kTauKeysLog2) - kTauKeysLog2);

    float ref = std::numeric_limits<float>::lowest();
    float lsum = 0.0f;
    bool first_valid = true;

    for (int tt = 0; tt < ntiles_total; ++tt) {
      int tok = -1;
      uint32_t row_m2 = 0u;
      if (tt < ntiles_u) {
        const int b_idx = (tt << 2) + int(lane >> 2);
        if (b_idx < union_len) {
          const uint32_t entry = u_ptr[b_idx];
          const int blk = int(entry >> 2);
          row_m2 = entry & 3u;
          tok = (blk << 2) + int(lane & 3u);
          if (tok > lim0) row_m2 &= ~1u;
          if (tok > lim1) row_m2 &= ~2u;
          if (row_m2 == 0u) tok = -1;
        }
      } else {
        if (tails0 > 0 && tails1 > 0 && tstart0 == tstart1) {
          if (int(lane) < sycl::max(tails0, tails1)) {
            tok = tstart0 + int(lane);
            row_m2 = (int(lane) < tails0 ? 1u : 0u) |
                 (int(lane) < tails1 ? 2u : 0u);
          }
        } else {
          if (int(lane) < tails0) {
            tok = tstart0 + int(lane);
            row_m2 = 1u;
          } else if (int(lane) >= 3 && int(lane) < 3 + tails1) {
            tok = tstart1 + (int(lane) - 3);
            row_m2 = 2u;
          }
        }
      }

      const int64_t off_s = resolve_mxfp4_offset(P, bt, /*req_ok=*/true, head_off, tok);
      const bool valid = off_s >= 0;
      const uint32_t mask = valid ? ~0u : 0u;
      const uint32_t rm = valid ? row_m2 : 0u;

      const bool all_both = sycl::all_of_group(sub, rm == 3u);
      if (!all_both && !sycl::any_of_group(sub, rm != 0u))
        continue;

      uint32_t my_key_mask = 0xffffu;
      if (!all_both) {
        const uint32_t bit = 1u << lane;
        const uint32_t mask_r0 = sycl::reduce_over_group(
            sub, (rm & 1u) ? bit : 0u, sycl::bit_or<uint32_t>());
        const uint32_t mask_r1 = sycl::reduce_over_group(
            sub, (rm & 2u) ? bit : 0u, sycl::bit_or<uint32_t>());
        my_key_mask = (r_local == 0u) ? mask_r0 : mask_r1;
      }
      const uint64_t off = valid ? uint64_t(off_s) : 0ull;

      // Load 16 K rows (128 B each) + K scales ONCE for both rows
      Blk2 ksc{};
      load_scales_8(kc, off, ksc);
      Blk2 kr0[8], kr1[8];
      load_row_128<0>(kc, off, kr0[0]); load_row_128<1>(kc, off, kr0[1]);
      load_row_128<2>(kc, off, kr0[2]); load_row_128<3>(kc, off, kr0[3]);
      load_row_128<4>(kc, off, kr0[4]); load_row_128<5>(kc, off, kr0[5]);
      load_row_128<6>(kc, off, kr0[6]); load_row_128<7>(kc, off, kr0[7]);
      load_row_128<8>(kc, off, kr1[0]); load_row_128<9>(kc, off, kr1[1]);
      load_row_128<10>(kc, off, kr1[2]); load_row_128<11>(kc, off, kr1[3]);
      load_row_128<12>(kc, off, kr1[4]); load_row_128<13>(kc, off, kr1[5]);
      load_row_128<14>(kc, off, kr1[6]); load_row_128<15>(kc, off, kr1[7]);

      const Blk4 ks0 = scales_for_bdpas<0>(ksc, mask);
      const Blk4 ks1 = scales_for_bdpas<1>(ksc, mask);

      Acc8 s0{}, s1{};
      Blk4 kpk0 = k_pack<0, 0>(kr0, mask), kpk1 = k_pack<0, 1>(kr1, mask);
      auto qk_step = [&]<int C>() {
        Blk8 a0, a1, b0, b1;
        Blk8 qj[4];
        if constexpr (kQS) {
#pragma unroll
          for (int i = 0; i < 4; ++i)
            slm_load_q(q_slm + uint32_t(4 * C + i) * 512u, qj[i]);
        }
        auto QV = [&](int i) -> const Blk8 & {
          if constexpr (kQS)
            return qj[i];
          else
            return q[4 * C + i];
        };
        k_bdpas<C>(kpk0, ks0, sel, a0, a1);
        order_fence();
        k_bdpas<C>(kpk1, ks1, sel, b0, b1);
        if constexpr (C < 3) {
          kpk0 = k_pack<C + 1, 0>(kr0, mask);
          kpk1 = k_pack<C + 1, 1>(kr1, mask);
        }
        order_fence();
        qk_block<2 * C>(s0, QV(0), QV(1), a0);
        qk_block<2 * C + 1>(s0, QV(2), QV(3), a1);
        qk_block<2 * C>(s1, QV(0), QV(1), b0);
        qk_block<2 * C + 1>(s1, QV(2), QV(3), b1);
        order_fence();
      };
      qk_step.template operator()<0>();
      qk_step.template operator()<1>();
      qk_step.template operator()<2>();
      qk_step.template operator()<3>();

      // Scale logits BEFORE masking with -inf (safe for sm_scale <= 0)
      const float sm2 = P.sm_scale_log2;
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        s0[e] *= sm2;
        s1[e] *= sm2;
      }
      if (!all_both) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
          if (!((my_key_mask >> e) & 1u))
            s0[e] = -INFINITY;
          if (!((my_key_mask >> (8 + e)) & 1u))
            s1[e] = -INFINITY;
        }
      }

      // Issue V loads BEFORE softmax to overlap memory latency with softmax ALU
      Blk2 vsc{};
      load_scales_8(vc, off, vsc);
      Blk2 vr0[8], vr1[8];
      BlkV vg;
      if constexpr (!VT) {
        load_row_128<0>(vc, off, vr0[0]);
        load_row_128<1>(vc, off, vr0[1]);
        load_row_128<2>(vc, off, vr0[2]);
        load_row_128<3>(vc, off, vr0[3]);
        load_row_128<4>(vc, off, vr0[4]);
        load_row_128<5>(vc, off, vr0[5]);
        load_row_128<6>(vc, off, vr0[6]);
        load_row_128<7>(vc, off, vr0[7]);
        load_row_128<8>(vc, off, vr1[0]);
        load_row_128<9>(vc, off, vr1[1]);
        load_row_128<10>(vc, off, vr1[2]);
        load_row_128<11>(vc, off, vr1[3]);
        load_row_128<12>(vc, off, vr1[4]);
        load_row_128<13>(vc, off, vr1[5]);
        load_row_128<14>(vc, off, vr1[6]);
        load_row_128<15>(vc, off, vr1[7]);
      }

      // Lazy base-2 softmax across all 16 lanes
      float m0 = sycl::fmax(sycl::fmax(s0[0], s0[1]), sycl::fmax(s0[2], s0[3]));
      float m1 = sycl::fmax(sycl::fmax(s0[4], s0[5]), sycl::fmax(s0[6], s0[7]));
      float m2 = sycl::fmax(sycl::fmax(s1[0], s1[1]), sycl::fmax(s1[2], s1[3]));
      float m3 = sycl::fmax(sycl::fmax(s1[4], s1[5]), sycl::fmax(s1[6], s1[7]));
      const float tm = sycl::fmax(sycl::fmax(m0, m1), sycl::fmax(m2, m3));
      const bool up = tm > ref;
      const float nref = up ? tm + tau : ref;
      const float fac = up ? sycl::native::exp2(ref - nref) : 1.0f;
      const bool moved = up && !first_valid;
      ref = nref;
      first_valid = first_valid && !up;

      float pv[16], a0 = 0.0f, a1 = 0.0f;
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        pv[e] = sycl::native::exp2(s0[e] - nref);
        a0 += pv[e];
        pv[8 + e] = sycl::native::exp2(s1[e] - nref);
        a1 += pv[8 + e];
      }
      lsum = lsum * fac + (a0 + a1);
      Blk4 pa0{}, pa1{};
      Blk8 pt{};
      if constexpr (VT) {
        pt = pack_pt(pv);
        load_v_t(vc, off, vg);
      } else {
        pack_p_to_src2_16_v2(pv, pa0, pa1);
      }

      if (sycl::any_of_group(sub, moved)) {
        if constexpr (VT)
          o_rescale_t(fac);
        else
          o_rescale_16(fac);
      }

      Blk2 vscm;
      vscm[0] = vsc[0] & mask;
      vscm[1] = vsc[1] & mask;
      order_fence();

      if constexpr (VT) {
        constexpr int kN = 4;
        vec_t<uint32_t, 4 * kN> b0, b1;
        vt_bdpas<0, kN>(vg, vte, vscm, sel, b0, vsreg);
        [&]<int... Js>(std::integer_sequence<int, Js...>) {
          (
              [&] {
                constexpr int j = Js;
                if constexpr (j + 1 < 32 / kN)
                  vt_bdpas<kN *(j + 1), kN>(vg, vte, vscm, sel,
                                            (j + 1) % 2 ? b1 : b0, vsreg);
                vt_dpas<kN * j, kN>(j % 2 ? b1 : b0, pt);
              }(),
              ...);
        }(std::make_integer_sequence<int, 32 / kN>{});
      } else {
        Blk4 vpl = v_pack<0, 0>(vr0, mask), vph = v_pack<0, 1>(vr1, mask);
        auto pv_step = [&]<int BP>() {
          Blk16 vta, vtb;
          {
            const uint32_t s4l = v_scale<BP, 0>(vscm),
                           s4h = v_scale<BP, 1>(vscm);
            if constexpr (BP < 3) {
              Blk4 nl, nh;
              v_bdpas_il<0, BP, 0>(vpl, vph, s4l, s4h, sel, vr0, mask, vta, nl);
              order_fence();
              v_bdpas_il<1, BP, 1>(vpl, vph, s4l, s4h, sel, vr1, mask, vtb, nh);
              vpl = nl;
              vph = nh;
            } else {
              v_bdpas<0>(vpl, vph, s4l, s4h, sel, vta);
              order_fence();
              v_bdpas<1>(vpl, vph, s4l, s4h, sel, vtb);
            }
            order_fence();
          }
          o_dpas_16<4 * BP, 0>(vta, pa0, pa1);
          o_dpas_16<4 * BP + 1, 512>(vta, pa0, pa1);
          o_dpas_16<4 * BP + 2, 0>(vtb, pa0, pa1);
          o_dpas_16<4 * BP + 3, 512>(vtb, pa0, pa1);
          order_fence();
        };
        pv_step.template operator()<0>();
        pv_step.template operator()<1>();
        pv_step.template operator()<2>();
        pv_step.template operator()<3>();
      }
    }

    const float inv = lsum > 0.0f ? (1.0f / lsum) : 0.0f;
    if constexpr (VT)
      store_out_t<HasGate>(P, lane, inv, r0, kvh * HeadGroupNum);
    else
      store_all_out_16<HeadGroupNum, 0, HasGate, /*PermD=*/true>(
          P, sub, lane, inv, r0, kvh * HeadGroupNum);
  }

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    if constexpr (VT)
      return sycl::ext::oneapi::experimental::properties{
          sycl::ext::oneapi::experimental::sub_group_size<16>,
          DEEPKLOX_GRF_PROP(512),
          sycl::ext::oneapi::experimental::work_group_scratch_size(
              size_t(N_SG) * 8192)};
    else
      return sycl::ext::oneapi::experimental::properties{
          sycl::ext::oneapi::experimental::sub_group_size<16>,
          DEEPKLOX_GRF_PROP(512)};
  }
};

// Stage 3 of 2-Row Sorted-Union Prefill: 1-row fallback kernel for pairs where
// pair_union_len[row >> 1] == 0. Keeps its own compact ISA (~30 KiB) so both
// Stage 2 and Stage 3 run with zero ICACHE_MISS.
template <int HeadGroupNum, int N_SG = 8>
struct Prefill1RowSkipUnionKernel {
  QsaSparseAttnBlockParams P;
  const int32_t *pair_union_len;

  void operator()(sycl::nd_item<1> it) const {
    const auto sub = it.get_sub_group();
    const uint32_t sg = sub.get_group_id()[0];
    const uint32_t lane = sub.get_local_id()[0];
    const uint32_t gid = uint32_t(it.get_group(0)) * uint32_t(N_SG) + sg;
    const uint32_t total = uint32_t(P.rows) * uint32_t(P.num_kv_heads);
    const uint32_t stride = uint32_t(it.get_group_range(0)) * uint32_t(N_SG);
    o_decl<HeadGroupNum>();
    for (uint32_t g = gid; g < total; g += stride)
      attend_row(sub, lane, g);
  }

  Q4B_INLINE void attend_row(const sycl::sub_group &sub, uint32_t lane,
                             uint32_t gid) const {
    const int row = int(gid / uint32_t(P.num_kv_heads));
    if (pair_union_len[row >> 1] > 0) return;

    const int kvh = int(gid - uint32_t(row) * uint32_t(P.num_kv_heads));
    float ref = 0.0f, lsum = 0.0f;
    attend_tiles_bdpas<HeadGroupNum, /*Blocks=*/true, /*DeclareO=*/false>(
        P, sub, lane, row, kvh, 0, 1, ref, lsum);
    const float inv = lsum > 0.0f ? (1.0f / lsum) : 0.0f;
    const int head0 = kvh * HeadGroupNum;
    uint16_t *op = reinterpret_cast<uint16_t *>(P.o_ptr) +
                   int64_t(row) * P.so_n + int64_t(head0) * P.so_h;
    const uint16_t *gp = P.g_ptr != nullptr
                             ? reinterpret_cast<const uint16_t *>(P.g_ptr) +
                                   int64_t(row) * P.sg_n + int64_t(head0) * P.sg_h
                             : nullptr;
    store_all_out<HeadGroupNum>(P, sub, lane, inv, op, gp);
  }

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<16>,
        DEEPKLOX_GRF_PROP(512)};
  }
};

// Multi-row shared-KV tile walk: packs kRowsPerSg = 16 / HeadGroupNum rows
// sharing identical selected indices into all 16 lanes of Q[16] and PVO (256 GRFs).
// Loads K/V and runs BDPAS dequantization ONCE for all kRowsPerSg rows.
// Caller must have declared PVO with o_decl_16().
template <int HeadGroupNum, bool Blocks>
Q4B_INLINE void attend_tiles_bdpas_multi(
    const QsaSparseAttnBlockParams &P, sycl::sub_group sub, uint32_t lane,
    int row0, int kvh, int first, int stride, int req0,
    int expanded, int shared_tail_start, int min_visible, int max_visible,
    int min_limit, int max_limit, int min_tail_end, int max_tail_end,
    int my_visible, int my_limit, int my_tail_end,
    float &ref_out, float &lsum_out) {
  // Load Q[16][8] = 128 GRFs across all 16 lanes (r_local = lane / G, h_local = lane % G)
  Blk8 q[16];
  const uint32_t r_local = lane / uint32_t(HeadGroupNum);
  const uint32_t h_local = lane - r_local * uint32_t(HeadGroupNum);
  const uint64_t q_row_addr =
      reinterpret_cast<uint64_t>(P.q_ptr) +
      (int64_t(row0 + int(r_local)) * P.sq_n +
       int64_t(kvh * HeadGroupNum + int(h_local)) * P.sq_h) * 2ull;
  #pragma unroll
  for (int c = 0; c < 16; ++c) {
    Blk8 v{};
#if defined(__SYCL_DEVICE_ONLY__)
    const uint64_t addr = q_row_addr + uint64_t(c) * 32ull;
    asm volatile("lsc_load.ugm.ca.ca.uc (M1, 16) %0:d32x8 flat[%1]:a64\n"
                 : "=rw"(v) : "rw"(addr));
#endif
    q[c] = v;
  }

  const Blk16 sel = mxfp4_selectors();
  o_zero_16();

  const bool req_ok = req0 >= 0 && req0 < P.num_requests;
  const int32_t *bt = P.bt_ptr + int64_t(req_ok ? req0 : 0) * P.sbt_r;
  const int64_t head_off = int64_t(kvh) * P.skv_h;
  const auto *kc = reinterpret_cast<const uint8_t *>(P.k_cache);
  const auto *vc = reinterpret_cast<const uint8_t *>(P.v_cache);
  const int32_t *idx0 = P.idx_ptr + int64_t(row0) * P.sidx_r;

  const int ntiles = Blocks ? ((max_tail_end + kTile - 1) / kTile)
                            : ((P.topk + kTile - 1) / kTile);
  const uint32_t keys_log2 =
      ntiles > 1 ? (4u + 32u - sycl::clz(uint32_t(ntiles - 1))) : 4u;
  const float tau =
      kTau + float(std::max(keys_log2, kTauKeysLog2) - kTauKeysLog2);

  const int ratio_shift = Blocks ? P.ratio_shift : 0;
  const int ratio_mask = Blocks ? ((1 << P.ratio_shift) - 1) : 0;
  const int loaded = Blocks ? (P.block_topk << P.ratio_shift) : 0;

  auto resolve = [&](int tile, uint32_t &mask, float &bias,
                     int &tok_out, int &entry_out, bool &lane_agrees) -> int64_t {
    if (tile >= ntiles) {
      mask = 0u;
      bias = -INFINITY;
      tok_out = -1;
      entry_out = -1;
      lane_agrees = true;
      return -1;
    }
    const int pos = tile * kTile + int(lane);
    int tok = -1;
    int entry = -1;
    if constexpr (Blocks) {
      if (pos < expanded) {
        entry = pos < loaded ? idx0[pos >> ratio_shift] : -1;
        if (entry >= 0 && entry < max_visible && entry <= (max_limit >> ratio_shift)) {
          const int t = (entry << ratio_shift) + (pos & ratio_mask);
          tok = t <= max_limit ? t : -1;
        }
      } else if (pos < max_tail_end) {
        tok = shared_tail_start + (pos - expanded);
      }
    } else {
      if (pos < P.topk)
        tok = idx0[pos];
    }
    const int64_t off_s = resolve_mxfp4_offset(P, bt, req_ok, head_off, tok);
    const bool valid = off_s >= 0;
    mask = valid ? ~0u : 0u;
    bias = valid ? 0.0f : -INFINITY;
    tok_out = tok;
    entry_out = entry;
    if constexpr (Blocks) {
      lane_agrees = !valid || (pos < expanded
                                   ? (entry < min_visible && tok <= min_limit)
                                   : (pos < min_tail_end));
    } else {
      lane_agrees = true;
    }
    return off_s;
  };

  float ref = std::numeric_limits<float>::lowest();
  float lsum = 0.0f;
  bool first_valid = true;

  uint32_t mask = 0;
  float bias = -INFINITY;
  int tok = -1, entry = -1;
  bool lane_agrees = true;
  int64_t off_s = resolve(first, mask, bias, tok, entry, lane_agrees);

  for (int tt = first; tt < ntiles; tt += stride) {
    const bool all_valid = sycl::all_of_group(sub, off_s >= 0);
    if (!all_valid && !sycl::any_of_group(sub, off_s >= 0)) {
      off_s = resolve(tt + stride, mask, bias, tok, entry, lane_agrees);
      continue;
    }
    const uint64_t off = off_s >= 0 ? uint64_t(off_s) : 0ull;

    // Load 16 K rows (128 B each) + K scales ONCE for all kRowsPerSg rows
    Blk2 ksc{};
    load_scales_8(kc, off, ksc);
    Blk2 kr0[8], kr1[8];
    load_row_128<0>(kc, off, kr0[0]); load_row_128<1>(kc, off, kr0[1]);
    load_row_128<2>(kc, off, kr0[2]); load_row_128<3>(kc, off, kr0[3]);
    load_row_128<4>(kc, off, kr0[4]); load_row_128<5>(kc, off, kr0[5]);
    load_row_128<6>(kc, off, kr0[6]); load_row_128<7>(kc, off, kr0[7]);
    load_row_128<8>(kc, off, kr1[0]); load_row_128<9>(kc, off, kr1[1]);
    load_row_128<10>(kc, off, kr1[2]); load_row_128<11>(kc, off, kr1[3]);
    load_row_128<12>(kc, off, kr1[4]); load_row_128<13>(kc, off, kr1[5]);
    load_row_128<14>(kc, off, kr1[6]); load_row_128<15>(kc, off, kr1[7]);

    const Blk4 ks0 = scales_for_bdpas<0>(ksc, mask);
    const Blk4 ks1 = scales_for_bdpas<1>(ksc, mask);
    order_fence();

    Acc8 s0{}, s1{};
    auto qk_step = [&]<int C>() {
      Blk8 a0, a1;
      bdpas_dequant_chunk64<C, 0>(kr0[0], kr0[1], kr0[2], kr0[3], kr0[4], kr0[5], kr0[6], kr0[7], ks0, sel, mask, a0, a1);
      qk_block<2 * C>(s0, q[4 * C], q[4 * C + 1], a0);
      qk_block<2 * C + 1>(s0, q[4 * C + 2], q[4 * C + 3], a1);
      Blk8 b0, b1;
      bdpas_dequant_chunk64<C, 1>(kr1[0], kr1[1], kr1[2], kr1[3], kr1[4], kr1[5], kr1[6], kr1[7], ks1, sel, mask, b0, b1);
      qk_block<2 * C>(s1, q[4 * C], q[4 * C + 1], b0);
      qk_block<2 * C + 1>(s1, q[4 * C + 2], q[4 * C + 3], b1);
    };
    qk_step.template operator()<0>();
    qk_step.template operator()<1>();
    qk_step.template operator()<2>();
    qk_step.template operator()<3>();

    // Scale logits BEFORE masking with -inf (safe for sm_scale <= 0)
    const float sm2 = P.sm_scale_log2;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      s0[e] *= sm2;
      s1[e] *= sm2;
    }
    if (!all_valid) {
      qk_bias<0>(s0, bias);
      qk_bias<1>(s1, bias);
    }
    if constexpr (Blocks) {
      if (!sycl::all_of_group(sub, lane_agrees)) {
        const int base_pos = tt * kTile;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int t0 = sycl::select_from_group(sub, tok, e);
          const int n0 = sycl::select_from_group(sub, entry, e);
          const int p0 = base_pos + e;
          const bool ok0 = p0 < expanded ? (n0 < my_visible && t0 <= my_limit)
                                         : (p0 < my_tail_end);
          if (!ok0) s0[e] = -INFINITY;
          const int t1 = sycl::select_from_group(sub, tok, 8 + e);
          const int n1 = sycl::select_from_group(sub, entry, 8 + e);
          const int p1 = base_pos + 8 + e;
          const bool ok1 = p1 < expanded ? (n1 < my_visible && t1 <= my_limit)
                                         : (p1 < my_tail_end);
          if (!ok1) s1[e] = -INFINITY;
        }
      }
    }

    // Issue V loads BEFORE softmax to overlap memory latency with softmax ALU
    Blk2 vsc{};
    load_scales_8(vc, off, vsc);
    Blk2 vr0[8], vr1[8];
    load_row_128<0>(vc, off, vr0[0]); load_row_128<1>(vc, off, vr0[1]);
    load_row_128<2>(vc, off, vr0[2]); load_row_128<3>(vc, off, vr0[3]);
    load_row_128<4>(vc, off, vr0[4]); load_row_128<5>(vc, off, vr0[5]);
    load_row_128<6>(vc, off, vr0[6]); load_row_128<7>(vc, off, vr0[7]);
    load_row_128<8>(vc, off, vr1[0]); load_row_128<9>(vc, off, vr1[1]);
    load_row_128<10>(vc, off, vr1[2]); load_row_128<11>(vc, off, vr1[3]);
    load_row_128<12>(vc, off, vr1[4]); load_row_128<13>(vc, off, vr1[5]);
    load_row_128<14>(vc, off, vr1[6]); load_row_128<15>(vc, off, vr1[7]);

    // Resolve next tile while V loads are in flight
    uint32_t next_mask = 0;
    float next_bias = -INFINITY;
    int next_tok = -1, next_entry = -1;
    bool next_lane_agrees = true;
    const int64_t next_off_s = resolve(tt + stride, next_mask, next_bias,
                                       next_tok, next_entry, next_lane_agrees);

    // Lazy base-2 softmax across all 16 lanes
    float m0 = sycl::fmax(sycl::fmax(s0[0], s0[1]), sycl::fmax(s0[2], s0[3]));
    float m1 = sycl::fmax(sycl::fmax(s0[4], s0[5]), sycl::fmax(s0[6], s0[7]));
    float m2 = sycl::fmax(sycl::fmax(s1[0], s1[1]), sycl::fmax(s1[2], s1[3]));
    float m3 = sycl::fmax(sycl::fmax(s1[4], s1[5]), sycl::fmax(s1[6], s1[7]));
    const float tm = sycl::fmax(sycl::fmax(m0, m1), sycl::fmax(m2, m3));
    const bool up = tm > ref;
    const float nref = up ? tm + tau : ref;
    const float fac = up ? sycl::native::exp2(ref - nref) : 1.0f;
    const bool moved = up && !first_valid;
    ref = nref;
    first_valid = first_valid && !up;

    float pv[16], a0 = 0.0f, a1 = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      pv[e] = sycl::native::exp2(s0[e] - nref);
      a0 += pv[e];
      pv[8 + e] = sycl::native::exp2(s1[e] - nref);
      a1 += pv[8 + e];
    }
    lsum = lsum * fac + (a0 + a1);
    Blk4 pa0{}, pa1{};
    pack_p_to_src2_16(pv, pa0, pa1);

    if (sycl::any_of_group(sub, moved))
      o_rescale_16(fac);

    const Blk4 vs0 = scales_for_bdpas<0>(vsc, mask);
    const Blk4 vs1 = scales_for_bdpas<1>(vsc, mask);
    order_fence();

    auto pv_step = [&]<int C>() {
      Blk8 va0, va1, vb0, vb1;
      bdpas_dequant_chunk64<C, 0>(vr0[0], vr0[1], vr0[2], vr0[3], vr0[4], vr0[5], vr0[6], vr0[7], vs0, sel, mask, va0, va1);
      bdpas_dequant_chunk64<C, 1>(vr1[0], vr1[1], vr1[2], vr1[3], vr1[4], vr1[5], vr1[6], vr1[7], vs1, sel, mask, vb0, vb1);
      Blk16 vt0;
      vt_interleave(va0, vb0, vt0);
      o_dpas_16<4 * C, 0>(vt0, pa0, pa1);
      o_dpas_16<4 * C + 1, 512>(vt0, pa0, pa1);
      Blk16 vt1;
      vt_interleave(va1, vb1, vt1);
      o_dpas_16<4 * C + 2, 0>(vt1, pa0, pa1);
      o_dpas_16<4 * C + 3, 512>(vt1, pa0, pa1);
    };
    pv_step.template operator()<0>();
    pv_step.template operator()<1>();
    pv_step.template operator()<2>();
    pv_step.template operator()<3>();

    off_s = next_off_s;
    mask = next_mask;
    bias = next_bias;
    tok = next_tok;
    entry = next_entry;
    lane_agrees = next_lane_agrees;
  }

  ref_out = ref;
  lsum_out = lsum;
}

// Multi-row decode kernel with device-side dynamic index-sharing detection.
// Each WG processes kRowsPerSg = 16 / HeadGroupNum consecutive rows for 1 KV head
// using LOCAL sub-groups (LOCAL in {1, 2, 4, 8}).
template <int HeadGroupNum, int LOCAL, bool Blocks>
struct DecodeMultiKernel {
  QsaSparseAttnBlockParams P;
  static constexpr int kRowsPerSg = 16 / HeadGroupNum;
  // Chunk SLM reduction to maintain high WG occupancy while minimizing barriers:
  // LOCAL <= 4 -> kDsPerRound = 2 (<= 8.7 KiB, 100% occupancy)
  // LOCAL >= 8 -> kDsPerRound = 4 (4 rounds, 7 barriers)
  static constexpr int kDsPerRound = (LOCAL <= 4) ? 2 : 4;
  static constexpr int kRounds = 16 / kDsPerRound;
  static constexpr int kDsPerRound1R =
      (kDsPerRound * kRowsPerSg <= 16) ? (kDsPerRound * kRowsPerSg) : 16;
  static constexpr int kRounds1R = 16 / kDsPerRound1R;
  static constexpr uint32_t kOElems = LOCAL * 16 * kDsPerRound * 16;
  static constexpr uint32_t kMetaOff = kOElems * 4;
  static constexpr uint32_t kSlmBytes =
      LOCAL > 1 ? (kMetaOff + LOCAL * 2 * 64 + 64) : 64;

  void operator()(sycl::nd_item<1> it) const {
    const auto sub = it.get_sub_group();
    const uint32_t local = sub.get_group_id()[0];
    const uint32_t lane = sub.get_local_id()[0];
    const uint32_t wg = uint32_t(it.get_group(0));
    const int row_group = int(wg / uint32_t(P.num_kv_heads));
    const int kvh = int(wg - uint32_t(row_group) * uint32_t(P.num_kv_heads));
    const int row0 = row_group * kRowsPerSg;
    const int head0 = kvh * HeadGroupNum;

    // Declare single 256-GRF PVO shared by both fast path and fallback path
    o_decl_16();

    // Device-side dynamic index-sharing detection (~30 ns, 0 host sync)
    const int req0 = P.t2r_ptr[row0];
    bool shared = (req0 >= 0 && req0 < P.num_requests);
    #pragma unroll
    for (int r = 1; r < kRowsPerSg; ++r) {
      if (P.t2r_ptr[row0 + r] != req0)
        shared = false;
    }

    int expanded = 0, shared_tail_start = 0;
    int min_visible = 0, max_visible = 0;
    int min_limit = 0, max_limit = 0;
    int min_tail_end = 0, max_tail_end = 0;
    int my_visible = 0, my_limit = 0, my_tail_end = 0;

    if (shared) {
      if constexpr (Blocks) {
        const qsa_attn::BlockSelection b0(P, row0);
        expanded = b0.expanded;
        min_visible = max_visible = b0.visible;
        min_limit = max_limit = b0.limit;
        min_tail_end = max_tail_end = b0.tail_end;
        bool has_tail = b0.tail_end > b0.expanded;
        shared_tail_start = has_tail ? b0.tail_start : 0;

        const uint32_t r_local = lane / uint32_t(HeadGroupNum);
        my_visible = b0.visible;
        my_limit = b0.limit;
        my_tail_end = b0.tail_end;

        #pragma unroll
        for (int r = 1; r < kRowsPerSg; ++r) {
          const qsa_attn::BlockSelection br(P, row0 + r);
          if (br.expanded != expanded)
            shared = false;
          if (br.tail_end > br.expanded) {
            if (has_tail) {
              if (br.tail_start != shared_tail_start)
                shared = false;
            } else {
              shared_tail_start = br.tail_start;
              has_tail = true;
            }
          }
          min_visible = sycl::min(min_visible, br.visible);
          max_visible = sycl::max(max_visible, br.visible);
          min_limit = sycl::min(min_limit, br.limit);
          max_limit = sycl::max(max_limit, br.limit);
          min_tail_end = sycl::min(min_tail_end, br.tail_end);
          max_tail_end = sycl::max(max_tail_end, br.tail_end);
          if (r_local == uint32_t(r)) {
            my_visible = br.visible;
            my_limit = br.limit;
            my_tail_end = br.tail_end;
          }
        }
      }

      if (shared) {
        const int n_cols = Blocks ? P.block_topk : P.topk;
        const int32_t *idx0 = P.idx_ptr + int64_t(row0) * P.sidx_r;
        bool eq = true;
        for (int base_c = 0; base_c < n_cols; base_c += 16) {
          const int c = base_c + int(lane);
          if (c < n_cols) {
            const int32_t v0 = idx0[c];
            #pragma unroll
            for (int r = 1; r < kRowsPerSg; ++r) {
              if (P.idx_ptr[int64_t(row0 + r) * P.sidx_r + c] != v0)
                eq = false;
            }
          }
          if (!sycl::all_of_group(sub, eq)) {
            eq = false;
            break;
          }
        }
        shared = sycl::all_of_group(sub, eq);
      }
    }

    if (shared) {
      float ref = 0.0f, lsum = 0.0f;
      attend_tiles_bdpas_multi<HeadGroupNum, Blocks>(
          P, sub, lane, row0, kvh, int(local), LOCAL, req0,
          expanded, shared_tail_start, min_visible, max_visible,
          min_limit, max_limit, min_tail_end, max_tail_end,
          my_visible, my_limit, my_tail_end, ref, lsum);

      if constexpr (LOCAL == 1) {
        const float inv = lsum > 0.0f ? (1.0f / lsum) : 0.0f;
        store_all_out_16<HeadGroupNum>(P, sub, lane, inv, row0, head0);
      } else {
        auto *smem = reinterpret_cast<uint8_t *>(deepklox::scratch_ptr<void>());
        auto *sh_o = reinterpret_cast<float *>(smem);
        auto *sh_meta = reinterpret_cast<float *>(smem + kMetaOff);
        sh_meta[local * 32 + lane] = ref;
        sh_meta[local * 32 + 16 + lane] = lsum;

        constexpr int kHeadsPerSg = 16 / LOCAL;

        auto run_round = [&]<int Round>() {
          constexpr int kDsBase = Round * kDsPerRound;
          auto write_o = [&]<int DsInR, int H16>() {
            sh_o[((local * 16 + H16) * kDsPerRound + DsInR) * 16 + lane] =
                o_read_row_16<kDsBase + DsInR, H16>();
          };
          auto write_h = [&]<int H16>() {
            [&]<int... DsInR>(std::integer_sequence<int, DsInR...>) {
              (write_o.template operator()<DsInR, H16>(), ...);
            }(std::make_integer_sequence<int, kDsPerRound>{});
          };
          [&]<int... H16>(std::integer_sequence<int, H16...>) {
            (write_h.template operator()<H16>(), ...);
          }(std::make_integer_sequence<int, 16>{});

          sycl::group_barrier(it.get_group());

          if constexpr (Round == 0) {
            if (lane == 0) {
              for (int hi = 0; hi < kHeadsPerSg; ++hi) {
                const int h16 = int(local) + hi * LOCAL;
                float mx = -INFINITY;
                #pragma unroll
                for (int j = 0; j < LOCAL; ++j) {
                  if (sh_meta[j * 32 + 16 + h16] > 0.0f)
                    mx = sycl::fmax(mx, sh_meta[j * 32 + h16]);
                }
                float den = 0.0f;
                #pragma unroll
                for (int j = 0; j < LOCAL; ++j) {
                  const float lj = sh_meta[j * 32 + 16 + h16];
                  const float f =
                      lj > 0.0f ? sycl::native::exp2(sh_meta[j * 32 + h16] - mx) : 0.0f;
                  sh_meta[j * 32 + h16] = f;
                  den += lj * f;
                }
                const float inv = den > 0.0f ? (1.0f / den) : 0.0f;
                #pragma unroll
                for (int j = 0; j < LOCAL; ++j)
                  sh_meta[j * 32 + h16] *= inv;
              }
            }
            sycl::group_barrier(it.get_group());
          }

          constexpr int kUnits = 16 * kDsPerRound;
          for (int u = int(local); u < kUnits; u += LOCAL) {
            const int h16 = u & 15;
            const int ds_in_r = u >> 4;
            const int ds = kDsBase + ds_in_r;
            const int r_loc = h16 / HeadGroupNum;
            const int h_loc = h16 - r_loc * HeadGroupNum;
            const int row = row0 + r_loc;
            const int head = head0 + h_loc;
            float val = 0.0f;
            #pragma unroll
            for (int j = 0; j < LOCAL; ++j)
              val += sh_o[((j * 16 + h16) * kDsPerRound + ds_in_r) * 16 + lane] *
                     sh_meta[j * 32 + h16];
            uint16_t out_bits;
            if (P.g_ptr != nullptr) {
              const uint16_t g_bits =
                  reinterpret_cast<const uint16_t *>(P.g_ptr)
                      [int64_t(row) * P.sg_n + int64_t(head) * P.sg_h + ds * 16 + lane];
              if (P.round_before_gate) {
                out_bits = uint16_t(qsa_attn::rounded_gate_bf16(val, g_bits));
              } else {
                const float gv =
                    float(sycl::bit_cast<sycl::ext::oneapi::bfloat16>(g_bits));
                val *= 1.0f / (1.0f + sycl::native::exp(-gv));
                out_bits = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(val));
              }
            } else {
              out_bits = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(val));
            }
            reinterpret_cast<uint16_t *>(P.o_ptr)
                [int64_t(row) * P.so_n + int64_t(head) * P.so_h + ds * 16 + lane] = out_bits;
          }

          if constexpr (Round + 1 < kRounds)
            sycl::group_barrier(it.get_group());
        };
        [&]<int... Rs>(std::integer_sequence<int, Rs...>) {
          (run_round.template operator()<Rs>(), ...);
        }(std::make_integer_sequence<int, kRounds>{});
      }
      return;
    }

    // Non-shared fallback path:
    // When LOCAL >= kRowsPerSg, split the LOCAL sub-groups into kRowsPerSg
    // parallel teams of kLocal1R = LOCAL / kRowsPerSg sub-groups so each SG
    // runs attend_tiles_bdpas ONCE (matching DecodeKernel / PrefillKernel).
    if constexpr (LOCAL >= kRowsPerSg) {
      constexpr int kLocal1R = LOCAL / kRowsPerSg;
      const int r = int(local) / kLocal1R;
      const int loc1 = int(local) - r * kLocal1R;
      const int row = row0 + r;
      float ref = 0.0f, lsum = 0.0f;
      attend_tiles_bdpas<HeadGroupNum, Blocks, /*DeclareO=*/false>(
          P, sub, lane, row, kvh, loc1, kLocal1R, ref, lsum);

      if constexpr (kLocal1R == 1) {
        const float inv = lsum > 0.0f ? (1.0f / lsum) : 0.0f;
        uint16_t *op = reinterpret_cast<uint16_t *>(P.o_ptr) +
                       int64_t(row) * P.so_n + int64_t(head0) * P.so_h;
        const uint16_t *gp = P.g_ptr != nullptr
                                 ? reinterpret_cast<const uint16_t *>(P.g_ptr) +
                                       int64_t(row) * P.sg_n + int64_t(head0) * P.sg_h
                                 : nullptr;
        store_all_out<HeadGroupNum>(P, sub, lane, inv, op, gp);
      } else {
        auto *smem = reinterpret_cast<uint8_t *>(deepklox::scratch_ptr<void>());
        auto *sh_o = reinterpret_cast<float *>(smem);
        auto *sh_meta = reinterpret_cast<float *>(smem + kMetaOff);
        sh_meta[local * 32 + lane] = ref;
        sh_meta[local * 32 + 16 + lane] = lsum;

        constexpr int kHeadsPerSg1R = HeadGroupNum / kLocal1R;

        auto run_round_team = [&]<int Round>() {
          constexpr int kDsBase = Round * kDsPerRound1R;
          auto write_o = [&]<int DsInR, int H>() {
            sh_o[((local * HeadGroupNum + H) * kDsPerRound1R + DsInR) * 16 + lane] =
                o_read_row<HeadGroupNum, kDsBase + DsInR, H>();
          };
          auto write_h = [&]<int H>() {
            [&]<int... DsInR>(std::integer_sequence<int, DsInR...>) {
              (write_o.template operator()<DsInR, H>(), ...);
            }(std::make_integer_sequence<int, kDsPerRound1R>{});
          };
          [&]<int... H>(std::integer_sequence<int, H...>) {
            (write_h.template operator()<H>(), ...);
          }(std::make_integer_sequence<int, HeadGroupNum>{});

          sycl::group_barrier(it.get_group());

          const int team_base = r * kLocal1R;
          if constexpr (Round == 0) {
            if (lane == 0) {
              for (int hi = 0; hi < kHeadsPerSg1R; ++hi) {
                const int h = loc1 + hi * kLocal1R;
                float mx = -INFINITY;
                #pragma unroll
                for (int j = 0; j < kLocal1R; ++j) {
                  if (sh_meta[(team_base + j) * 32 + 16 + h] > 0.0f)
                    mx = sycl::fmax(mx, sh_meta[(team_base + j) * 32 + h]);
                }
                float den = 0.0f;
                #pragma unroll
                for (int j = 0; j < kLocal1R; ++j) {
                  const float lj = sh_meta[(team_base + j) * 32 + 16 + h];
                  const float f = lj > 0.0f
                                      ? sycl::native::exp2(
                                            sh_meta[(team_base + j) * 32 + h] - mx)
                                      : 0.0f;
                  sh_meta[(team_base + j) * 32 + h] = f;
                  den += lj * f;
                }
                const float inv = den > 0.0f ? (1.0f / den) : 0.0f;
                #pragma unroll
                for (int j = 0; j < kLocal1R; ++j)
                  sh_meta[(team_base + j) * 32 + h] *= inv;
              }
            }
            sycl::group_barrier(it.get_group());
          }
          constexpr int kUnits = HeadGroupNum * kDsPerRound1R;
          for (int u = loc1; u < kUnits; u += kLocal1R) {
            const int h = u & (HeadGroupNum - 1);
            const int ds_in_r = u / HeadGroupNum;
            const int ds = kDsBase + ds_in_r;
            float val = 0.0f;
            #pragma unroll
            for (int j = 0; j < kLocal1R; ++j)
              val += sh_o[(((team_base + j) * HeadGroupNum + h) * kDsPerRound1R + ds_in_r) * 16 + lane] *
                     sh_meta[(team_base + j) * 32 + h];
            uint16_t out_bits;
            if (P.g_ptr != nullptr) {
              const uint16_t g_bits =
                  reinterpret_cast<const uint16_t *>(P.g_ptr)
                      [int64_t(row) * P.sg_n + int64_t(head0 + h) * P.sg_h + ds * 16 + lane];
              if (P.round_before_gate) {
                out_bits = uint16_t(qsa_attn::rounded_gate_bf16(val, g_bits));
              } else {
                const float gv =
                    float(sycl::bit_cast<sycl::ext::oneapi::bfloat16>(g_bits));
                val *= 1.0f / (1.0f + sycl::native::exp(-gv));
                out_bits = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(val));
              }
            } else {
              out_bits = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(val));
            }
            reinterpret_cast<uint16_t *>(P.o_ptr)
                [int64_t(row) * P.so_n + int64_t(head0 + h) * P.so_h + ds * 16 + lane] = out_bits;
          }

          if constexpr (Round + 1 < kRounds1R)
            sycl::group_barrier(it.get_group());
        };
        [&]<int... Rs>(std::integer_sequence<int, Rs...>) {
          (run_round_team.template operator()<Rs>(), ...);
        }(std::make_integer_sequence<int, kRounds1R>{});
      }
      return;
    } else {
      // Sequential fallback when LOCAL < kRowsPerSg (e.g. LOCAL == 1 or LOCAL == 2 with g == 4)
      for (int r = 0; r < kRowsPerSg; ++r) {
      const int row = row0 + r;
      float ref = 0.0f, lsum = 0.0f;
      attend_tiles_bdpas<HeadGroupNum, Blocks, /*DeclareO=*/false>(
          P, sub, lane, row, kvh, int(local), LOCAL, ref, lsum);

      if constexpr (LOCAL == 1) {
        const float inv = lsum > 0.0f ? (1.0f / lsum) : 0.0f;
        uint16_t *op = reinterpret_cast<uint16_t *>(P.o_ptr) +
                       int64_t(row) * P.so_n + int64_t(head0) * P.so_h;
        const uint16_t *gp = P.g_ptr != nullptr
                                 ? reinterpret_cast<const uint16_t *>(P.g_ptr) +
                                       int64_t(row) * P.sg_n + int64_t(head0) * P.sg_h
                                 : nullptr;
        store_all_out<HeadGroupNum>(P, sub, lane, inv, op, gp);
      } else {
        auto *smem = reinterpret_cast<uint8_t *>(deepklox::scratch_ptr<void>());
        auto *sh_o = reinterpret_cast<float *>(smem);
        auto *sh_meta = reinterpret_cast<float *>(smem + kMetaOff);
        sh_meta[local * 32 + lane] = ref;
        sh_meta[local * 32 + 16 + lane] = lsum;

        auto run_round_1r = [&]<int Round>() {
          constexpr int kDsBase = Round * kDsPerRound1R;
          auto write_o = [&]<int DsInR, int H>() {
            sh_o[((local * HeadGroupNum + H) * kDsPerRound1R + DsInR) * 16 + lane] =
                o_read_row<HeadGroupNum, kDsBase + DsInR, H>();
          };
          auto write_h = [&]<int H>() {
            [&]<int... DsInR>(std::integer_sequence<int, DsInR...>) {
              (write_o.template operator()<DsInR, H>(), ...);
            }(std::make_integer_sequence<int, kDsPerRound1R>{});
          };
          [&]<int... H>(std::integer_sequence<int, H...>) {
            (write_h.template operator()<H>(), ...);
          }(std::make_integer_sequence<int, HeadGroupNum>{});

          sycl::group_barrier(it.get_group());

          constexpr int kUnits = HeadGroupNum * kDsPerRound1R;
          for (int u = int(local); u < kUnits; u += LOCAL) {
            const int h = u / kDsPerRound1R;
            const int ds_in_r = u % kDsPerRound1R;
            const int ds = kDsBase + ds_in_r;
            float mx = -INFINITY;
            #pragma unroll
            for (int j = 0; j < LOCAL; ++j) {
              if (sh_meta[j * 32 + 16 + h] > 0.0f)
                mx = sycl::fmax(mx, sh_meta[j * 32 + h]);
            }
            float den = 0.0f;
            float acc = 0.0f;
            #pragma unroll
            for (int j = 0; j < LOCAL; ++j) {
              const float lj = sh_meta[j * 32 + 16 + h];
              if (lj > 0.0f) {
                const float f = sycl::native::exp2(sh_meta[j * 32 + h] - mx);
                den += lj * f;
                acc += sh_o[((j * HeadGroupNum + h) * kDsPerRound1R + ds_in_r) * 16 + lane] * f;
              }
            }
            const float inv = den > 0.0f ? (1.0f / den) : 0.0f;
            float val = acc * inv;
            uint16_t out_bits;
            if (P.g_ptr != nullptr) {
              const uint16_t g_bits =
                  reinterpret_cast<const uint16_t *>(P.g_ptr)
                      [int64_t(row) * P.sg_n + int64_t(head0 + h) * P.sg_h + ds * 16 + lane];
              if (P.round_before_gate) {
                out_bits = uint16_t(qsa_attn::rounded_gate_bf16(val, g_bits));
              } else {
                const float gv =
                    float(sycl::bit_cast<sycl::ext::oneapi::bfloat16>(g_bits));
                val *= 1.0f / (1.0f + sycl::native::exp(-gv));
                out_bits = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(val));
              }
            } else {
              out_bits = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(val));
            }
            reinterpret_cast<uint16_t *>(P.o_ptr)
                [int64_t(row) * P.so_n + int64_t(head0 + h) * P.so_h + ds * 16 + lane] = out_bits;
          }

          sycl::group_barrier(it.get_group());
        };
        [&]<int... Rs>(std::integer_sequence<int, Rs...>) {
          (run_round_1r.template operator()<Rs>(), ...);
        }(std::make_integer_sequence<int, kRounds1R>{});
      }
    }
    }
  }

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<16>,
        DEEPKLOX_GRF_PROP(512),
        sycl::ext::oneapi::experimental::work_group_scratch_size(kSlmBytes)};
  }
};

inline QsaSparseAttnBlockParams prepare_params(const QsaSparseAttnParams &p,
                                               bool blocks) {
  QsaSparseAttnBlockParams bp{};
  if (blocks)
    bp = static_cast<const QsaSparseAttnBlockParams &>(p);
  else
    static_cast<QsaSparseAttnParams &>(bp) = p;
  if (p.page_shift < 0) {
    const cutlass::FastDivmod divmod(p.page_size);
    bp.page_multiplier = divmod.multiplier;
    bp.page_divisor_shift = divmod.shift_right;
  }
  return bp;
}

template <int HeadGroupNum, bool Blocks>
inline void launch_prefill_bdpas(const QsaSparseAttnParams &p) {
  const auto bp = prepare_params(p, Blocks);
  auto queue = c10::xpu::getCurrentXPUStream().queue();
  constexpr int N_SG = 4;
  const uint32_t total = uint32_t(p.rows) * uint32_t(p.num_kv_heads);
  const uint32_t wgs = (total + N_SG - 1) / N_SG;
  const sycl::nd_range<1> rng(sycl::range<1>(size_t(wgs) * N_SG * 16),
                              sycl::range<1>(N_SG * 16));
  deepklox::nd_launch(queue, rng, PrefillKernel<HeadGroupNum, Blocks, N_SG>{bp});
}

template <int HeadGroupNum, int LOCAL, bool Blocks>
inline void launch_decode_local(const QsaSparseAttnBlockParams &bp) {
  auto queue = c10::xpu::getCurrentXPUStream().queue();
  const size_t wgs = size_t(bp.rows) * size_t(bp.num_kv_heads) * size_t(bp.n_splits);
  const size_t local = size_t(LOCAL) * 16;
  const sycl::nd_range<1> rng(sycl::range<1>(wgs * local), sycl::range<1>(local));
  deepklox::nd_launch(queue, rng, DecodeKernel<HeadGroupNum, LOCAL, Blocks>{bp});
}

template <int HeadGroupNum, bool Blocks>
inline void launch_decode_bdpas(const QsaSparseAttnParams &p) {
  const auto bp = prepare_params(p, Blocks);
  switch (p.local_splits) {
  case 1:  launch_decode_local<HeadGroupNum, 1, Blocks>(bp); break;
  case 2:  launch_decode_local<HeadGroupNum, 2, Blocks>(bp); break;
  case 4:  launch_decode_local<HeadGroupNum, 4, Blocks>(bp); break;
  case 8:  launch_decode_local<HeadGroupNum, 8, Blocks>(bp); break;
  case 16: launch_decode_local<HeadGroupNum, 16, Blocks>(bp); break;
  default:
    TORCH_CHECK(false, "QSA MXFP4 bdpas: local_splits must be 1, 2, 4, 8 or 16");
  }
  if (p.n_splits > 1)
    launch_qsa_merge_splitkv<kD>(p);
}

inline bool env_bdpas_enabled() {
  static const bool enabled = [] {
    const char *e = std::getenv("DEEPKLOX_QSA_MXFP4_BDPAS");
    return !(e != nullptr && e[0] == '0' && e[1] == '\0');
  }();
  return enabled;
}

inline bool env_mtp_fuse_enabled() {
  const char *e = std::getenv("DEEPKLOX_QSA_MXFP4_MTP_FUSE");
  return !(e != nullptr && e[0] == '0' && e[1] == '\0');
}

inline bool env_prefill_union_enabled() {
  const char *e = std::getenv("DEEPKLOX_QSA_MXFP4_PREFILL_UNION");
  return !(e != nullptr && e[0] == '0' && e[1] == '\0');
}

template <int HeadGroupNum, int N_SG = 8>
inline void launch_prefill_union_bdpas(const QsaSparseAttnBlockParams &bp) {
  auto queue = c10::xpu::getCurrentXPUStream().queue();
  const uint32_t num_pairs = (uint32_t(bp.rows) + 1u) >> 1;
  const auto opts = at::TensorOptions().dtype(at::kInt).device(at::kXPU);
  auto union_buf_t = at::empty({int64_t(num_pairs) * 1024}, opts);
  auto pair_len_t = at::empty({int64_t(num_pairs)}, opts);
  auto *union_buf = reinterpret_cast<uint32_t *>(union_buf_t.data_ptr<int32_t>());
  auto *pair_len = pair_len_t.data_ptr<int32_t>();

  // Stage 1: Sort + partitioned merge (1 SG per pair, shared across KV heads)
  {
    const uint32_t wgs = (num_pairs + uint32_t(N_SG) - 1u) / uint32_t(N_SG);
    const sycl::nd_range<1> rng(sycl::range<1>(size_t(wgs) * size_t(N_SG) * 16),
                                sycl::range<1>(size_t(N_SG) * 16));
    deepklox::nd_launch(queue, rng,
                        PrefillPairPlanKernel<N_SG>{bp, union_buf, pair_len});
  }
  // Stage 2: Pure 2-row fused union BDPAS kernel (0 SLM, 0 ICACHE_MISS)
  {
    const uint32_t total = num_pairs * uint32_t(bp.num_kv_heads);
    const uint32_t wgs = (total + uint32_t(N_SG) - 1u) / uint32_t(N_SG);
    const sycl::nd_range<1> rng(sycl::range<1>(size_t(wgs) * size_t(N_SG) * 16),
                                sycl::range<1>(size_t(N_SG) * 16));
    // The V^T kernel stores O rows as 32 B blocks.
    const bool rows_aligned =
        reinterpret_cast<uintptr_t>(bp.o_ptr) % 32 == 0 && bp.so_n % 16 == 0 &&
        bp.so_h % 16 == 0 &&
        (bp.g_ptr == nullptr ||
         (reinterpret_cast<uintptr_t>(bp.g_ptr) % 32 == 0 &&
          bp.sg_n % 16 == 0 && bp.sg_h % 16 == 0));
    if (rows_aligned) {
      if (bp.g_ptr != nullptr)
        deepklox::nd_launch(
            queue, rng,
            PrefillUnionOnlyKernel<HeadGroupNum, true, N_SG, true>{
                bp, union_buf, pair_len});
      else
        deepklox::nd_launch(
            queue, rng,
            PrefillUnionOnlyKernel<HeadGroupNum, false, N_SG, true>{
                bp, union_buf, pair_len});
    } else if (bp.g_ptr != nullptr) {
      deepklox::nd_launch(
          queue, rng,
          PrefillUnionOnlyKernel<HeadGroupNum, true, N_SG>{bp, union_buf, pair_len});
    } else {
      deepklox::nd_launch(
          queue, rng,
          PrefillUnionOnlyKernel<HeadGroupNum, false, N_SG>{bp, union_buf, pair_len});
    }
  }
  // Stage 3: Pure 1-row fallback for non-union pairs (0 SLM, 0 ICACHE_MISS)
  {
    // Grid-strided: most rows usually take the union path and exit at once.
    const uint32_t total = uint32_t(bp.rows) * uint32_t(bp.num_kv_heads);
    const uint32_t wgs =
        std::min((total + uint32_t(N_SG) - 1u) / uint32_t(N_SG), 512u);
    const sycl::nd_range<1> rng(sycl::range<1>(size_t(wgs) * size_t(N_SG) * 16),
                                sycl::range<1>(size_t(N_SG) * 16));
    deepklox::nd_launch(
        queue, rng,
        Prefill1RowSkipUnionKernel<HeadGroupNum, N_SG>{bp, pair_len});
  }
}

template <int HeadGroupNum, int LOCAL, bool Blocks>
inline void launch_decode_multi_local(const QsaSparseAttnBlockParams &bp) {
  constexpr int kRowsPerSg = 16 / HeadGroupNum;
  auto queue = c10::xpu::getCurrentXPUStream().queue();
  const size_t wgs = size_t(bp.rows / kRowsPerSg) * size_t(bp.num_kv_heads);
  const size_t local = size_t(LOCAL) * 16;
  const sycl::nd_range<1> rng(sycl::range<1>(wgs * local), sycl::range<1>(local));
  deepklox::nd_launch(queue, rng,
                      DecodeMultiKernel<HeadGroupNum, LOCAL, Blocks>{bp});
}

template <int HeadGroupNum, bool Blocks>
inline void launch_decode_multi_bdpas(const QsaSparseAttnParams &p) {
  constexpr int kRowsPerSg = 16 / HeadGroupNum;
  const auto bp = prepare_params(p, Blocks);
  const int64_t multi_pairs = int64_t(p.rows / kRowsPerSg) * p.num_kv_heads;
  const int num_tiles = std::max(1, (p.topk + kTile - 1) / kTile);
  const int want = std::min(16, int(1024 / std::max<int64_t>(1, multi_pairs)));
  const int cap = std::min(want, num_tiles);
  const int local = cap >= 16 ? 16 : cap >= 8 ? 8 : cap >= 4 ? 4 : cap >= 2 ? 2 : 1;
  switch (local) {
  case 1:  launch_decode_multi_local<HeadGroupNum, 1, Blocks>(bp); break;
  case 2:  launch_decode_multi_local<HeadGroupNum, 2, Blocks>(bp); break;
  case 4:  launch_decode_multi_local<HeadGroupNum, 4, Blocks>(bp); break;
  case 8:  launch_decode_multi_local<HeadGroupNum, 8, Blocks>(bp); break;
  case 16: launch_decode_multi_local<HeadGroupNum, 16, Blocks>(bp); break;
  default:
    TORCH_CHECK(false, "QSA MXFP4 bdpas multi: invalid local_splits");
  }
}

template <int HeadGroupNum>
inline bool maybe_run_prefill(const QsaSparseAttnParams &p) {
  if constexpr (HeadGroupNum != 4 && HeadGroupNum != 8) {
    return false;
  } else {
    if (!env_bdpas_enabled()) return false;
    constexpr int kRowsPerSg = 16 / HeadGroupNum;
    const int64_t base = int64_t(p.rows) * p.num_kv_heads;
    const int64_t multi_pairs = int64_t(p.rows / kRowsPerSg) * p.num_kv_heads;
    if (!p.forced_override && base >= 1024 && multi_pairs <= 512 &&
        p.rows >= kRowsPerSg && (p.rows % kRowsPerSg == 0) && p.rows <= 1024 &&
        env_mtp_fuse_enabled()) {
      if (p.blocks) launch_decode_multi_bdpas<HeadGroupNum, true>(p);
      else          launch_decode_multi_bdpas<HeadGroupNum, false>(p);
      return true;
    }
    if constexpr (HeadGroupNum == 8) {
      if (p.blocks && p.rows >= 2048 && env_prefill_union_enabled()) {
        const auto bp = prepare_params(p, /*blocks=*/true);
        if (bp.block_topk <= 512 && bp.ratio_shift == 2) {
          launch_prefill_union_bdpas<8, 8>(bp);
          return true;
        }
      }
    }
    if (p.blocks) launch_prefill_bdpas<HeadGroupNum, true>(p);
    else          launch_prefill_bdpas<HeadGroupNum, false>(p);
    return true;
  }
}

template <int HeadGroupNum>
inline bool maybe_run_decode(const QsaSparseAttnParams &p) {
  if constexpr (HeadGroupNum != 4 && HeadGroupNum != 8) {
    return false;
  } else {
    if (!env_bdpas_enabled()) return false;
    constexpr int kRowsPerSg = 16 / HeadGroupNum;
    if (!p.forced_override && p.n_splits == 1 && p.rows >= kRowsPerSg &&
        (p.rows % kRowsPerSg == 0) && p.rows <= 1024 &&
        env_mtp_fuse_enabled()) {
      const int64_t base = int64_t(p.rows) * p.num_kv_heads;
      const int64_t multi_pairs = int64_t(p.rows / kRowsPerSg) * p.num_kv_heads;
      const int num_tiles = std::max(1, (p.topk + kTile - 1) / kTile);
      const int want = std::min(16, int(1024 / std::max<int64_t>(1, multi_pairs)));
      const int cap = std::min(want, num_tiles);
      const int local_multi =
          cap >= 16 ? 16 : cap >= 8 ? 8 : cap >= 4 ? 4 : cap >= 2 ? 2 : 1;
      if (multi_pairs * local_multi >= base * p.local_splits) {
        if (p.blocks) launch_decode_multi_bdpas<HeadGroupNum, true>(p);
        else          launch_decode_multi_bdpas<HeadGroupNum, false>(p);
        return true;
      }
    }
    if (p.blocks) launch_decode_bdpas<HeadGroupNum, true>(p);
    else          launch_decode_bdpas<HeadGroupNum, false>(p);
    return true;
  }
}

} // namespace qsa_mxfp4_bdpas
} // namespace FLASH_NAMESPACE
