/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include "../common/types.hpp"

#include <cute/tensor.hpp>
#include <sycl/sycl.hpp>

#include <cstdint>

// FP8-SLM KV8 byte-repack and V^T dequant selector micro-kernels used
// exclusively by bf16_dsplit/.

namespace FLASH_NAMESPACE {
namespace bf16_dsplit {
namespace detail {

using namespace common;
using namespace cute;

#define V4_NBAR_SEND(HDR_SYM)                                                  \
  "raw_sendg.0x3 (M1_NM, 1) %%null.0/0 " HDR_SYM                               \
  ".0/64 %%null.0/0 %%null(0,0)<0;1,0> %%null(0,0)<0;1,0> 0x5\n"

// Build the 4 one-hot selector matrices (db = 0..3, 4 GRFs each) for
// zero-transpose V^T dequantization via MmaVDeq::fma (bdpas.hf8.hf8(dst:bf)).
// Row r (0..7) selects byte 8*db + r = dword 2*db + (r>>2), byte (r&3) = 0x38.
CUTLASS_DEVICE void init_vdeq_selectors(uint32_t /*lane*/,
                                        MmaVDeq::AVector sel[4]) {
#if defined(__SYCL_DEVICE_ONLY__)
#define V4_INIT_FP8_VSEL(DB)                                                   \
  asm("{\n"                                                                    \
      ".decl S v_type=G type=UD num_elts=64 alias=<%0,0>\n"                    \
      "mov (M1_NM, 32) S(0,0)<1> 0:ud\n"                                       \
      "mov (M1_NM, 32) S(2,0)<1> 0:ud\n"                                       \
      "mov (M1_NM, 1)  S(0,%1)<1> 0x00000038:ud\n"                             \
      "mov (M1_NM, 1)  S(0,%2)<1> 0x00003800:ud\n"                             \
      "mov (M1_NM, 1)  S(1,%1)<1> 0x00380000:ud\n"                             \
      "mov (M1_NM, 1)  S(1,%2)<1> 0x38000000:ud\n"                             \
      "mov (M1_NM, 1)  S(2,%3)<1> 0x00000038:ud\n"                             \
      "mov (M1_NM, 1)  S(2,%4)<1> 0x00003800:ud\n"                             \
      "mov (M1_NM, 1)  S(3,%3)<1> 0x00380000:ud\n"                             \
      "mov (M1_NM, 1)  S(3,%4)<1> 0x38000000:ud\n"                             \
      "}\n"                                                                    \
      : "=rw"(sel[DB])                                                         \
      : "P"(2 * DB), "P"(8 + 2 * DB), "P"(2 * DB + 1), "P"(9 + 2 * DB));
  V4_INIT_FP8_VSEL(0)
  V4_INIT_FP8_VSEL(1)
  V4_INIT_FP8_VSEL(2)
  V4_INIT_FP8_VSEL(3)
#undef V4_INIT_FP8_VSEL
#else
  CUTE_UNROLL
  for (uint32_t db = 0u; db < 4u; ++db) {
    sel[db] = MmaVDeq::AVector{};
  }
#endif
}

// Build the 8 one-hot E2M1 selector matrices (db = 0..7, 4 GRFs each) for
// zero-transpose V^T dequantization via MmaVDeq4::fma (bdpas.e2m1.e2m1(dst:bf))
// on raw MXFP4 V stored as [pair:8, key:32, 32 B]. Row r (0..7) sits at GRF
// (r>>1), dword ((r&1)*8 + db) with nibble r set to 0x2 (1.0).
CUTLASS_DEVICE void init_vdeq_mxfp4_selectors(uint32_t /*lane*/,
                                              MmaVDeq4::AVector sel[8]) {
#if defined(__SYCL_DEVICE_ONLY__)
#define V4_INIT_M4_VSEL(DB)                                                    \
  asm("{\n"                                                                    \
      ".decl S v_type=G type=UD num_elts=64 alias=<%0,0>\n"                    \
      "mov (M1_NM, 32) S(0,0)<1> 0:ud\n"                                       \
      "mov (M1_NM, 32) S(2,0)<1> 0:ud\n"                                       \
      "mov (M1_NM, 1)  S(0,%1)<1> 0x00000002:ud\n"                             \
      "mov (M1_NM, 1)  S(0,%2)<1> 0x00000020:ud\n"                             \
      "mov (M1_NM, 1)  S(1,%1)<1> 0x00000200:ud\n"                             \
      "mov (M1_NM, 1)  S(1,%2)<1> 0x00002000:ud\n"                             \
      "mov (M1_NM, 1)  S(2,%1)<1> 0x00020000:ud\n"                             \
      "mov (M1_NM, 1)  S(2,%2)<1> 0x00200000:ud\n"                             \
      "mov (M1_NM, 1)  S(3,%1)<1> 0x02000000:ud\n"                             \
      "mov (M1_NM, 1)  S(3,%2)<1> 0x20000000:ud\n"                             \
      "}\n"                                                                    \
      : "=rw"(sel[DB])                                                         \
      : "P"(DB), "P"(8 + DB));
  V4_INIT_M4_VSEL(0)
  V4_INIT_M4_VSEL(1)
  V4_INIT_M4_VSEL(2)
  V4_INIT_M4_VSEL(3)
  V4_INIT_M4_VSEL(4)
  V4_INIT_M4_VSEL(5)
  V4_INIT_M4_VSEL(6)
  V4_INIT_M4_VSEL(7)
#undef V4_INIT_M4_VSEL
#else
  CUTE_UNROLL
  for (uint32_t db = 0u; db < 8u; ++db) {
    sel[db] = MmaVDeq4::AVector{};
  }
#endif
}

// Shared vISA declarations and barrier-wait helpers for KV8 repack/dequant
// staging kernels. Single output `row_addr_vm` packs 8 x 64-bit row addresses
// in lanes 0..7 and `valid_mask8` in lane 8.
// clang-format off
#define V4_KV8_R_SC_DECLS(I0, I1, I2, I3, I4, I5, I6, I7, ISC) \
      ".decl R0      v_type=G type=UD num_elts=128 alias=<%" #I0 ",0>\n" \
      ".decl R1      v_type=G type=UD num_elts=128 alias=<%" #I1 ",0>\n" \
      ".decl R2      v_type=G type=UD num_elts=128 alias=<%" #I2 ",0>\n" \
      ".decl R3      v_type=G type=UD num_elts=128 alias=<%" #I3 ",0>\n" \
      ".decl R4      v_type=G type=UD num_elts=128 alias=<%" #I4 ",0>\n" \
      ".decl R5      v_type=G type=UD num_elts=128 alias=<%" #I5 ",0>\n" \
      ".decl R6      v_type=G type=UD num_elts=128 alias=<%" #I6 ",0>\n" \
      ".decl R7      v_type=G type=UD num_elts=128 alias=<%" #I7 ",0>\n" \
      ".decl SC      v_type=G type=UD num_elts=64  alias=<%" #ISC ",0>\n"

#define V4_KSC_SCRATCH_DECLS \
      ".decl SCT0    v_type=G type=UD num_elts=16  align=GRF\n" \
      ".decl SCT1    v_type=G type=UD num_elts=16  align=GRF\n" \
      ".decl SCT0_UB v_type=G type=UB num_elts=64  alias=<SCT0,0>\n" \
      ".decl SCT1_UB v_type=G type=UB num_elts=64  alias=<SCT1,0>\n" \
      ".decl KSC0    v_type=G type=UD num_elts=16  align=GRF\n" \
      ".decl KSC1    v_type=G type=UD num_elts=16  align=GRF\n" \
      ".decl KSC0_UB v_type=G type=UB num_elts=64  alias=<KSC0,0>\n" \
      ".decl KSC1_UB v_type=G type=UB num_elts=64  alias=<KSC1,0>\n"

#define V4_SF_PREP_16 \
      "and (M1_NM, 1) SFT(0,0)<1> SFH_UB(0,8)<0;1,0> 1:uw\n" \
      "cmp.eq (M1_NM, 1) P_SF SFT(0,0)<0;1,0> 0:uw\n"

#define V4_SF_WAIT_16(PFX) \
      "(P_SF) jmp (M1_NM, 1) _L_" PFX "6_%=\n" \
      "nbarrier.wait 5:ub\n" \
      "jmp (M1_NM, 1) _L_" PFX "d_%=\n" \
      "_L_" PFX "6_%=:\n" \
      "nbarrier.wait 6:ub\n" \
      "_L_" PFX "d_%=:\n"

template <bool IntraCore32>
CUTLASS_DEVICE uint64_t repack_kv8_ksc_fence_and_prep_next(
    const u32x8& r0, const u32x8& r1, const u32x8& r2, const u32x8& r3,
    const u32x8& r4, const u32x8& r5, const u32x8& r6, const u32x8& r7,
    const u32x4& sc, uint32_t kv_slm_base, uint32_t sc_addr,
    uint32_t msk_addr, uint32_t inv_mask, uint32_t sf_hdr,
    uint32_t raw_idx8, uint32_t cur_skv,
    int64_t cur_stride, uint64_t cur_kv,
    uint32_t page_shift, uint32_t page_mask, uint32_t row_bytes) {
  uint64_t row_addr_vm = 0;
#if defined(__SYCL_DEVICE_ONLY__)
  const uint32_t blk_bytes = static_cast<uint32_t>(cur_stride);
// Bank-rotated 4-way mov(8) repack for one chunk pair:
// every consecutive mov reads a distinct R register and writes a distinct P!
#define RP_ROT4(PA, PB, PC, PD, WA, WB, WC, WD, H, RA, GA, OA, RB, GB, OB, RC, GC, OC, RD, GD, OD) \
      "mov (M1_NM, 8) " #PA "(" #GA "," #OA ")<1> R" #RA "(" #WA "," #H ")<1;1,0>\n" \
      "mov (M1_NM, 8) " #PB "(" #GB "," #OB ")<1> R" #RB "(" #WB "," #H ")<1;1,0>\n" \
      "mov (M1_NM, 8) " #PC "(" #GC "," #OC ")<1> R" #RC "(" #WC "," #H ")<1;1,0>\n" \
      "mov (M1_NM, 8) " #PD "(" #GD "," #OD ")<1> R" #RD "(" #WD "," #H ")<1;1,0>\n"
#define RP_RI0(PA, PB, PC, PD, WA, WB, WC, WD, H) RP_ROT4(PA, PB, PC, PD, WA, WB, WC, WD, H, 0,0,0, 4,2,0, 1,0,8, 5,2,8)
#define RP_RI1(PA, PB, PC, PD, WA, WB, WC, WD, H) RP_ROT4(PA, PB, PC, PD, WA, WB, WC, WD, H, 2,1,0, 6,3,0, 3,1,8, 7,3,8)
#define RP_RI2(PA, PB, PC, PD, WA, WB, WC, WD, H) RP_ROT4(PA, PB, PC, PD, WA, WB, WC, WD, H, 4,2,0, 1,0,8, 5,2,8, 0,0,0)
#define RP_RI3(PA, PB, PC, PD, WA, WB, WC, WD, H) RP_ROT4(PA, PB, PC, PD, WA, WB, WC, WD, H, 6,3,0, 3,1,8, 7,3,8, 2,1,0)
#define RP_RI4(PA, PB, PC, PD, WA, WB, WC, WD, H) RP_ROT4(PA, PB, PC, PD, WA, WB, WC, WD, H, 1,0,8, 5,2,8, 0,0,0, 4,2,0)
#define RP_RI5(PA, PB, PC, PD, WA, WB, WC, WD, H) RP_ROT4(PA, PB, PC, PD, WA, WB, WC, WD, H, 3,1,8, 7,3,8, 2,1,0, 6,3,0)
#define RP_RI6(PA, PB, PC, PD, WA, WB, WC, WD, H) RP_ROT4(PA, PB, PC, PD, WA, WB, WC, WD, H, 5,2,8, 0,0,0, 4,2,0, 1,0,8)
#define RP_RI7(PA, PB, PC, PD, WA, WB, WC, WD, H) RP_ROT4(PA, PB, PC, PD, WA, WB, WC, WD, H, 7,3,8, 2,1,0, 6,3,0, 3,1,8)

#define RP_SF_PREP_I32 \
      "and (M1_NM, 1) SFT(0,0)<1>  SFH_UB(0,8)<0;1,0> 1:uw\n" \
      "and (M1_NM, 1) SFT(0,1)<1>  SFH_UB(0,8)<0;1,0> 16:uw\n" \
      "cmp.eq (M1_NM, 1) P_SF  SFT(0,0)<0;1,0> 0:uw\n" \
      "cmp.ne (M1_NM, 1) P_SFH SFT(0,1)<0;1,0> 0:uw\n"
#define RP_SF_WAIT_I32 \
      "(P_SFH) jmp (M1_NM, 1) _L_sfhi_%=\n" \
      "(P_SF)  jmp (M1_NM, 1) _L_sf6_%=\n" \
      "nbarrier.wait 5:ub\n" \
      "jmp (M1_NM, 1) _L_sfd_%=\n" \
      "_L_sf6_%=:\n" \
      "nbarrier.wait 6:ub\n" \
      "jmp (M1_NM, 1) _L_sfd_%=\n" \
      "_L_sfhi_%=:\n" \
      "(P_SF)  jmp (M1_NM, 1) _L_sf22_%=\n" \
      "nbarrier.wait 21:ub\n" \
      "jmp (M1_NM, 1) _L_sfd_%=\n" \
      "_L_sf22_%=:\n" \
      "nbarrier.wait 22:ub\n" \
      "_L_sfd_%=:\n"

#define RP_ALL_BODY(SF_DECL_EXTRA, SF_SIG_INST, SF_PREP_INST, SF_WAIT_INST) \
      "{\n" \
      ".decl RA_Q    v_type=G type=UQ num_elts=16  alias=<%0,0>\n" \
      ".decl RA_D    v_type=G type=UD num_elts=32  alias=<%0,0>\n" \
      V4_KV8_R_SC_DECLS(1, 2, 3, 4, 5, 6, 7, 8, 9) \
      ".decl IMSK    v_type=G type=UD num_elts=16  alias=<%13,0>\n" \
      ".decl SFH     v_type=G type=UD num_elts=16  alias=<%14,0>\n" \
      SF_DECL_EXTRA \
      ".decl IDX     v_type=G type=UD num_elts=16  alias=<%15,0>\n" \
      ".decl SKV     v_type=G type=UD num_elts=16  alias=<%16,0>\n" \
      ".decl STR     v_type=G type=UD num_elts=16  alias=<%17,0>\n" \
      ".decl KVB     v_type=G type=UQ num_elts=16  alias=<%18,0>\n" \
      ".decl PS      v_type=G type=UD num_elts=16  alias=<%19,0>\n" \
      ".decl PM      v_type=G type=UD num_elts=16  alias=<%20,0>\n" \
      ".decl RB      v_type=G type=UW num_elts=32  alias=<%21,0>\n" \
      ".decl P0      v_type=G type=UD num_elts=64  align=GRF\n" \
      ".decl P1      v_type=G type=UD num_elts=64  align=GRF\n" \
      ".decl P2      v_type=G type=UD num_elts=64  align=GRF\n" \
      ".decl P3      v_type=G type=UD num_elts=64  align=GRF\n" \
      ".decl P4      v_type=G type=UD num_elts=64  align=GRF\n" \
      ".decl P5      v_type=G type=UD num_elts=64  align=GRF\n" \
      ".decl P6      v_type=G type=UD num_elts=64  align=GRF\n" \
      ".decl P7      v_type=G type=UD num_elts=64  align=GRF\n" \
      ".decl P8      v_type=G type=UD num_elts=64  align=GRF\n" \
      ".decl P9      v_type=G type=UD num_elts=64  align=GRF\n" \
      ".decl P10     v_type=G type=UD num_elts=64  align=GRF\n" \
      ".decl P11     v_type=G type=UD num_elts=64  align=GRF\n" \
      ".decl P12     v_type=G type=UD num_elts=64  align=GRF\n" \
      ".decl P13     v_type=G type=UD num_elts=64  align=GRF\n" \
      ".decl P14     v_type=G type=UD num_elts=64  align=GRF\n" \
      ".decl P15     v_type=G type=UD num_elts=64  align=GRF\n" \
      V4_KSC_SCRATCH_DECLS \
      ".decl PG      v_type=G type=UD num_elts=8   align=GRF\n" \
      ".decl REL     v_type=G type=UD num_elts=8   align=GRF\n" \
      ".decl VMT     v_type=G type=UD num_elts=16  align=GRF\n" \
      ".decl PV      v_type=P num_elts=8\n" \
      SF_SIG_INST \
      RP_RI0(P0, P1, P2, P3, 0, 1, 2, 3, 0) \
      "mov (M1_NM, 4) SCT0(0,0)<4> SC(0,0)<1;1,0>\n" \
      "mov (M1_NM, 4) SCT1(0,0)<4> SC(0,4)<1;1,0>\n" \
      RP_RI1(P0, P1, P2, P3, 0, 1, 2, 3, 0) \
      "mov (M1_NM, 4) SCT0(0,1)<4> SC(1,0)<1;1,0>\n" \
      "mov (M1_NM, 4) SCT1(0,1)<4> SC(1,4)<1;1,0>\n" \
      RP_RI2(P0, P1, P2, P3, 0, 1, 2, 3, 0) \
      "mov (M1_NM, 4) SCT0(0,2)<4> SC(2,0)<1;1,0>\n" \
      "mov (M1_NM, 4) SCT1(0,2)<4> SC(2,4)<1;1,0>\n" \
      RP_RI3(P0, P1, P2, P3, 0, 1, 2, 3, 0) \
      "mov (M1_NM, 4) SCT0(0,3)<4> SC(3,0)<1;1,0>\n" \
      "mov (M1_NM, 4) SCT1(0,3)<4> SC(3,4)<1;1,0>\n" \
      RP_RI4(P0, P1, P2, P3, 0, 1, 2, 3, 0) \
      SF_PREP_INST \
      RP_RI5(P0, P1, P2, P3, 0, 1, 2, 3, 0) \
      RP_RI6(P0, P1, P2, P3, 0, 1, 2, 3, 0) \
      RP_RI7(P0, P1, P2, P3, 0, 1, 2, 3, 0) \
      SF_WAIT_INST \
      "lsc_store.slm (M1_NM, 1) flat[%12]:a32 IMSK:d32\n" \
      RP_RI0(P4, P5, P6, P7, 0, 1, 2, 3, 8) \
      "cmp.lt (M1_NM, 8) PV IDX(0,0)<1;1,0> SKV(0,0)<0;1,0>\n" \
      "shr (M1_NM, 8) PG(0,0)<1>  IDX(0,0)<1;1,0> PS(0,0)<0;1,0>\n" \
      "and (M1_NM, 8) REL(0,0)<1> IDX(0,0)<1;1,0> PM(0,0)<0;1,0>\n" \
      RP_RI1(P4, P5, P6, P7, 0, 1, 2, 3, 8) \
      "lsc_store.slm (M1_NM, 1) flat[%10]:a32      P0:d64x32t\n" \
      RP_RI2(P4, P5, P6, P7, 0, 1, 2, 3, 8) \
      "mov (M1_NM, 16) VMT(0,0)<1> PV\n" \
      "mov (M1_NM, 8)  RA_D(0,1)<2> 0:ud\n" \
      RP_RI3(P4, P5, P6, P7, 0, 1, 2, 3, 8) \
      "lsc_store.slm (M1_NM, 1) flat[%10+2048]:a32 P1:d64x32t\n" \
      RP_RI4(P4, P5, P6, P7, 0, 1, 2, 3, 8) \
      "mul (M1_NM, 8) PG(0,0)<1>  PG(0,0)<1;1,0>  STR(0,0)<0;1,0>\n" \
      "mul (M1_NM, 8) REL(0,0)<1> REL(0,0)<1;1,0> RB(0,0)<0;1,0>\n" \
      RP_RI5(P4, P5, P6, P7, 0, 1, 2, 3, 8) \
      "lsc_store.slm (M1_NM, 1) flat[%10+4096]:a32 P2:d64x32t\n" \
      RP_RI6(P4, P5, P6, P7, 0, 1, 2, 3, 8) \
      "and (M1_NM, 1) RA_D(1,0)<1> VMT(0,0)<0;1,0> 0xff:ud\n" \
      RP_RI7(P4, P5, P6, P7, 0, 1, 2, 3, 8) \
      "lsc_store.slm (M1_NM, 1) flat[%10+6144]:a32 P3:d64x32t\n" \
      RP_RI0(P8, P9, P10, P11, 4, 5, 6, 7, 0) \
      "mov (M1_NM, 16) KSC0_UB(0,0)<4> SCT0_UB(0,0)<1;1,0>\n" \
      "mov (M1_NM, 16) KSC1_UB(0,0)<4> SCT1_UB(0,0)<1;1,0>\n" \
      "add (M1_NM, 8) PG(0,0)<1> PG(0,0)<1;1,0> REL(0,0)<1;1,0>\n" \
      RP_RI1(P8, P9, P10, P11, 4, 5, 6, 7, 0) \
      "lsc_store.slm (M1_NM, 1) flat[%10+1024]:a32 P4:d64x32t\n" \
      RP_RI2(P8, P9, P10, P11, 4, 5, 6, 7, 0) \
      "mov (M1_NM, 16) KSC0_UB(0,1)<4> SCT0_UB(0,16)<1;1,0>\n" \
      "mov (M1_NM, 16) KSC1_UB(0,1)<4> SCT1_UB(0,16)<1;1,0>\n" \
      RP_RI3(P8, P9, P10, P11, 4, 5, 6, 7, 0) \
      "lsc_store.slm (M1_NM, 1) flat[%10+3072]:a32 P5:d64x32t\n" \
      RP_RI4(P8, P9, P10, P11, 4, 5, 6, 7, 0) \
      "mov (M1_NM, 16) KSC0_UB(0,2)<4> SCT0_UB(0,32)<1;1,0>\n" \
      "mov (M1_NM, 16) KSC1_UB(0,2)<4> SCT1_UB(0,32)<1;1,0>\n" \
      "(PV) sel (M1_NM, 8) PG(0,0)<1> PG(0,0)<1;1,0> 0:ud\n" \
      RP_RI5(P8, P9, P10, P11, 4, 5, 6, 7, 0) \
      "lsc_store.slm (M1_NM, 1) flat[%10+5120]:a32 P6:d64x32t\n" \
      RP_RI6(P8, P9, P10, P11, 4, 5, 6, 7, 0) \
      "mov (M1_NM, 16) KSC0_UB(0,3)<4> SCT0_UB(0,48)<1;1,0>\n" \
      "mov (M1_NM, 16) KSC1_UB(0,3)<4> SCT1_UB(0,48)<1;1,0>\n" \
      RP_RI7(P8, P9, P10, P11, 4, 5, 6, 7, 0) \
      "lsc_store.slm (M1_NM, 1) flat[%10+7168]:a32 P7:d64x32t\n" \
      RP_RI0(P12, P13, P14, P15, 4, 5, 6, 7, 8) \
      "lsc_store.slm (M1_NM, 16) flat[%11]:a32   KSC0:d32\n" \
      "lsc_store.slm (M1_NM, 16) flat[%11+4]:a32 KSC1:d32\n" \
      "mov (M1_NM, 8) RA_D(0,0)<2> PG(0,0)<1;1,0>\n" \
      RP_RI1(P12, P13, P14, P15, 4, 5, 6, 7, 8) \
      "lsc_store.slm (M1_NM, 1) flat[%10+8192]:a32  P8:d64x32t\n" \
      RP_RI2(P12, P13, P14, P15, 4, 5, 6, 7, 8) \
      RP_RI3(P12, P13, P14, P15, 4, 5, 6, 7, 8) \
      "lsc_store.slm (M1_NM, 1) flat[%10+10240]:a32 P9:d64x32t\n" \
      "add (M1_NM, 8) RA_Q(0,0)<1> RA_Q(0,0)<1;1,0> KVB(0,0)<0;1,0>\n" \
      RP_RI4(P12, P13, P14, P15, 4, 5, 6, 7, 8) \
      RP_RI5(P12, P13, P14, P15, 4, 5, 6, 7, 8) \
      "lsc_store.slm (M1_NM, 1) flat[%10+12288]:a32 P10:d64x32t\n" \
      RP_RI6(P12, P13, P14, P15, 4, 5, 6, 7, 8) \
      RP_RI7(P12, P13, P14, P15, 4, 5, 6, 7, 8) \
      "lsc_store.slm (M1_NM, 1) flat[%10+14336]:a32 P11:d64x32t\n" \
      "lsc_store.slm (M1_NM, 1) flat[%10+9216]:a32  P12:d64x32t\n" \
      "lsc_store.slm (M1_NM, 1) flat[%10+11264]:a32 P13:d64x32t\n" \
      "lsc_store.slm (M1_NM, 1) flat[%10+13312]:a32 P14:d64x32t\n" \
      "lsc_store.slm (M1_NM, 1) flat[%10+15360]:a32 P15:d64x32t\n" \
      "}\n"

  if constexpr (IntraCore32) {
    asm volatile(
        RP_ALL_BODY(
            ".decl SFH_UB v_type=G type=UB num_elts=64 alias=<%14,0>\n"
            ".decl SFT    v_type=G type=UD num_elts=16 align=GRF\n"
            ".decl P_SF   v_type=P num_elts=1\n"
            ".decl P_SFH  v_type=P num_elts=1\n",
            V4_NBAR_SEND("SFH"), RP_SF_PREP_I32, RP_SF_WAIT_I32)
        : "=rw"(row_addr_vm)
        : "rw"(r0), "rw"(r1), "rw"(r2), "rw"(r3),
          "rw"(r4), "rw"(r5), "rw"(r6), "rw"(r7),
          "rw"(sc), "rw"(kv_slm_base), "rw"(sc_addr), "rw"(msk_addr),
          "rw"(inv_mask), "rw"(sf_hdr),
          "rw"(raw_idx8), "rw"(cur_skv), "rw"(blk_bytes), "rw"(cur_kv),
          "rw"(page_shift), "rw"(page_mask), "rw"(row_bytes)
        : "memory");
  } else {
    asm volatile(
        RP_ALL_BODY(
            ".decl SFH_UB v_type=G type=UB num_elts=64 alias=<%14,0>\n"
            ".decl SFT    v_type=G type=UD num_elts=16 align=GRF\n"
            ".decl P_SF   v_type=P num_elts=1\n",
            V4_NBAR_SEND("SFH"), V4_SF_PREP_16, V4_SF_WAIT_16("sf"))
        : "=rw"(row_addr_vm)
        : "rw"(r0), "rw"(r1), "rw"(r2), "rw"(r3),
          "rw"(r4), "rw"(r5), "rw"(r6), "rw"(r7),
          "rw"(sc), "rw"(kv_slm_base), "rw"(sc_addr), "rw"(msk_addr),
          "rw"(inv_mask), "rw"(sf_hdr),
          "rw"(raw_idx8), "rw"(cur_skv), "rw"(blk_bytes), "rw"(cur_kv),
          "rw"(page_shift), "rw"(page_mask), "rw"(row_bytes)
        : "memory");
  }
#undef RP_ALL_BODY
#undef RP_SF_WAIT_I32
#undef RP_SF_PREP_I32
#undef RP_RI7
#undef RP_RI6
#undef RP_RI5
#undef RP_RI4
#undef RP_RI3
#undef RP_RI2
#undef RP_RI1
#undef RP_RI0
#undef RP_ROT4
#else
  (void)r0; (void)r1; (void)r2; (void)r3;
  (void)r4; (void)r5; (void)r6; (void)r7;
  (void)sc; (void)kv_slm_base; (void)sc_addr; (void)msk_addr;
  (void)inv_mask; (void)sf_hdr;
  (void)raw_idx8; (void)cur_skv; (void)cur_stride; (void)cur_kv;
  (void)page_shift; (void)page_mask; (void)row_bytes;
#endif
  return row_addr_vm;
}

// Compact bank-rotated repack of 8 FP8 KV rows (8 x 512 B) into 16 chunk-major
// 256 B SLM pages + 8 x 16 B scale transpose (used for pre-loop tiles 0..1 and
// WideKv). Eliminates unrolled per-row copies and select_from_group overhead.
CUTLASS_DEVICE void repack_kv8_and_ksc_to_slm(
    const u32x8 &r0, const u32x8 &r1, const u32x8 &r2, const u32x8 &r3,
    const u32x8 &r4, const u32x8 &r5, const u32x8 &r6, const u32x8 &r7,
    const u32x4 &sc, uint32_t kv_slm_base, uint32_t sc_addr0,
    uint32_t /*sc_addr1*/) {
#if defined(__SYCL_DEVICE_ONLY__)
  // clang-format off
#define K8_ROT4(PA, PB, PC, PD, WA, WB, WC, WD, H, RA, GA, OA, RB, GB, OB, RC, GC, OC, RD, GD, OD) \
      "mov (M1_NM, 8) " #PA "(" #GA "," #OA ")<1> R" #RA "(" #WA "," #H ")<1;1,0>\n" \
      "mov (M1_NM, 8) " #PB "(" #GB "," #OB ")<1> R" #RB "(" #WB "," #H ")<1;1,0>\n" \
      "mov (M1_NM, 8) " #PC "(" #GC "," #OC ")<1> R" #RC "(" #WC "," #H ")<1;1,0>\n" \
      "mov (M1_NM, 8) " #PD "(" #GD "," #OD ")<1> R" #RD "(" #WD "," #H ")<1;1,0>\n"
#define K8_RI(PA, PB, PC, PD, W0, W1, W2, W3, H) \
      K8_ROT4(PA, PB, PC, PD, W0, W1, W2, W3, H, 0,0,0, 4,2,0, 1,0,8, 5,2,8) \
      K8_ROT4(PA, PB, PC, PD, W0, W1, W2, W3, H, 2,1,0, 6,3,0, 3,1,8, 7,3,8) \
      K8_ROT4(PA, PB, PC, PD, W0, W1, W2, W3, H, 4,2,0, 1,0,8, 5,2,8, 0,0,0) \
      K8_ROT4(PA, PB, PC, PD, W0, W1, W2, W3, H, 6,3,0, 3,1,8, 7,3,8, 2,1,0) \
      K8_ROT4(PA, PB, PC, PD, W0, W1, W2, W3, H, 1,0,8, 5,2,8, 0,0,0, 4,2,0) \
      K8_ROT4(PA, PB, PC, PD, W0, W1, W2, W3, H, 3,1,8, 7,3,8, 2,1,0, 6,3,0) \
      K8_ROT4(PA, PB, PC, PD, W0, W1, W2, W3, H, 5,2,8, 0,0,0, 4,2,0, 1,0,8) \
      K8_ROT4(PA, PB, PC, PD, W0, W1, W2, W3, H, 7,3,8, 2,1,0, 6,3,0, 3,1,8)
  asm volatile(
      "{\n"
      V4_KV8_R_SC_DECLS(0, 1, 2, 3, 4, 5, 6, 7, 8)
      ".decl P0 v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl P1 v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl P2 v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl P3 v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl P4 v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl P5 v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl P6 v_type=G type=UD num_elts=64 align=GRF\n"
      ".decl P7 v_type=G type=UD num_elts=64 align=GRF\n"
      V4_KSC_SCRATCH_DECLS
      K8_RI(P0, P1, P2, P3, 0, 1, 2, 3, 0)
      "lsc_store.slm (M1_NM, 1) flat[%9]:a32      P0:d64x32t\n"
      "lsc_store.slm (M1_NM, 1) flat[%9+2048]:a32 P1:d64x32t\n"
      "lsc_store.slm (M1_NM, 1) flat[%9+4096]:a32 P2:d64x32t\n"
      "lsc_store.slm (M1_NM, 1) flat[%9+6144]:a32 P3:d64x32t\n"
      K8_RI(P4, P5, P6, P7, 0, 1, 2, 3, 8)
      "lsc_store.slm (M1_NM, 1) flat[%9+1024]:a32 P4:d64x32t\n"
      "lsc_store.slm (M1_NM, 1) flat[%9+3072]:a32 P5:d64x32t\n"
      "lsc_store.slm (M1_NM, 1) flat[%9+5120]:a32 P6:d64x32t\n"
      "lsc_store.slm (M1_NM, 1) flat[%9+7168]:a32 P7:d64x32t\n"
      "mov (M1_NM, 4) SCT0(0,0)<4> SC(0,0)<1;1,0>\n"
      "mov (M1_NM, 4) SCT1(0,0)<4> SC(0,4)<1;1,0>\n"
      "mov (M1_NM, 4) SCT0(0,1)<4> SC(1,0)<1;1,0>\n"
      "mov (M1_NM, 4) SCT1(0,1)<4> SC(1,4)<1;1,0>\n"
      "mov (M1_NM, 4) SCT0(0,2)<4> SC(2,0)<1;1,0>\n"
      "mov (M1_NM, 4) SCT1(0,2)<4> SC(2,4)<1;1,0>\n"
      "mov (M1_NM, 4) SCT0(0,3)<4> SC(3,0)<1;1,0>\n"
      "mov (M1_NM, 4) SCT1(0,3)<4> SC(3,4)<1;1,0>\n"
      K8_RI(P0, P1, P2, P3, 4, 5, 6, 7, 0)
      "lsc_store.slm (M1_NM, 1) flat[%9+8192]:a32  P0:d64x32t\n"
      "lsc_store.slm (M1_NM, 1) flat[%9+10240]:a32 P1:d64x32t\n"
      "lsc_store.slm (M1_NM, 1) flat[%9+12288]:a32 P2:d64x32t\n"
      "lsc_store.slm (M1_NM, 1) flat[%9+14336]:a32 P3:d64x32t\n"
      "mov (M1_NM, 16) KSC0_UB(0,0)<4> SCT0_UB(0,0)<1;1,0>\n"
      "mov (M1_NM, 16) KSC1_UB(0,0)<4> SCT1_UB(0,0)<1;1,0>\n"
      "mov (M1_NM, 16) KSC0_UB(0,1)<4> SCT0_UB(0,16)<1;1,0>\n"
      "mov (M1_NM, 16) KSC1_UB(0,1)<4> SCT1_UB(0,16)<1;1,0>\n"
      "mov (M1_NM, 16) KSC0_UB(0,2)<4> SCT0_UB(0,32)<1;1,0>\n"
      "mov (M1_NM, 16) KSC1_UB(0,2)<4> SCT1_UB(0,32)<1;1,0>\n"
      "mov (M1_NM, 16) KSC0_UB(0,3)<4> SCT0_UB(0,48)<1;1,0>\n"
      "mov (M1_NM, 16) KSC1_UB(0,3)<4> SCT1_UB(0,48)<1;1,0>\n"
      K8_RI(P4, P5, P6, P7, 4, 5, 6, 7, 8)
      "lsc_store.slm (M1_NM, 1) flat[%9+9216]:a32  P4:d64x32t\n"
      "lsc_store.slm (M1_NM, 1) flat[%9+11264]:a32 P5:d64x32t\n"
      "lsc_store.slm (M1_NM, 1) flat[%9+13312]:a32 P6:d64x32t\n"
      "lsc_store.slm (M1_NM, 1) flat[%9+15360]:a32 P7:d64x32t\n"
      "lsc_store.slm (M1_NM, 16) flat[%10]:a32   KSC0:d32\n"
      "lsc_store.slm (M1_NM, 16) flat[%10+4]:a32 KSC1:d32\n"
      "}\n"
      :
      : "rw"(r0), "rw"(r1), "rw"(r2), "rw"(r3),
        "rw"(r4), "rw"(r5), "rw"(r6), "rw"(r7),
        "rw"(sc), "rw"(kv_slm_base), "rw"(sc_addr0)
      : "memory");
#undef K8_RI
#undef K8_ROT4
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
  (void)sc;
  (void)kv_slm_base;
  (void)sc_addr0;
#endif
}

// Fused bank-rotated repack of 8 raw MXFP4 KV rows (8 x 256 B packed E2M1)
// into 8 pair-chunk 256 B SLM pages ([pair:8, key:32, 32 B] = 8 KiB) + 8 x 16 B
// UE8M0 scale transpose into sKSc[16, 32]. When WaitSf=true, packs P0..P3 and
// SCT0/1 before waiting on slot_free so ALU repack hides the barrier wait.
template <bool WaitSf>
CUTLASS_DEVICE void repack_mxfp4_raw_and_ksc(
    const u32x4 (&r4)[8], const u32x4 &sc, uint32_t kv_slm_base,
    uint32_t sc_addr, uint32_t msk_addr, uint32_t inv_mask, uint32_t sf_hdr) {
#if defined(__SYCL_DEVICE_ONLY__)
  // clang-format off
#define M4_ROT4(PA, PB, PC, PD, WA, WB, WC, WD, H, RA, GA, OA, RB, GB, OB, RC, GC, OC, RD, GD, OD) \
      "mov (M1_NM, 8) " #PA "(" #GA "," #OA ")<1> R" #RA "(" #WA "," #H ")<1;1,0>\n" \
      "mov (M1_NM, 8) " #PB "(" #GB "," #OB ")<1> R" #RB "(" #WB "," #H ")<1;1,0>\n" \
      "mov (M1_NM, 8) " #PC "(" #GC "," #OC ")<1> R" #RC "(" #WC "," #H ")<1;1,0>\n" \
      "mov (M1_NM, 8) " #PD "(" #GD "," #OD ")<1> R" #RD "(" #WD "," #H ")<1;1,0>\n"
#define M4_RI0(PA, PB, PC, PD, H) M4_ROT4(PA, PB, PC, PD, 0, 1, 2, 3, H, 0,0,0, 4,2,0, 1,0,8, 5,2,8)
#define M4_RI1(PA, PB, PC, PD, H) M4_ROT4(PA, PB, PC, PD, 0, 1, 2, 3, H, 2,1,0, 6,3,0, 3,1,8, 7,3,8)
#define M4_RI2(PA, PB, PC, PD, H) M4_ROT4(PA, PB, PC, PD, 0, 1, 2, 3, H, 4,2,0, 1,0,8, 5,2,8, 0,0,0)
#define M4_RI3(PA, PB, PC, PD, H) M4_ROT4(PA, PB, PC, PD, 0, 1, 2, 3, H, 6,3,0, 3,1,8, 7,3,8, 2,1,0)
#define M4_RI4(PA, PB, PC, PD, H) M4_ROT4(PA, PB, PC, PD, 0, 1, 2, 3, H, 1,0,8, 5,2,8, 0,0,0, 4,2,0)
#define M4_RI5(PA, PB, PC, PD, H) M4_ROT4(PA, PB, PC, PD, 0, 1, 2, 3, H, 3,1,8, 7,3,8, 2,1,0, 6,3,0)
#define M4_RI6(PA, PB, PC, PD, H) M4_ROT4(PA, PB, PC, PD, 0, 1, 2, 3, H, 5,2,8, 0,0,0, 4,2,0, 1,0,8)
#define M4_RI7(PA, PB, PC, PD, H) M4_ROT4(PA, PB, PC, PD, 0, 1, 2, 3, H, 7,3,8, 2,1,0, 6,3,0, 3,1,8)

#define M4_BODY(SF_DECLS, SF_SEND, SF_PREP, SF_WAIT) \
      "{\n" \
      ".decl R0      v_type=G type=UD num_elts=64  alias=<%0,0>\n" \
      ".decl R1      v_type=G type=UD num_elts=64  alias=<%1,0>\n" \
      ".decl R2      v_type=G type=UD num_elts=64  alias=<%2,0>\n" \
      ".decl R3      v_type=G type=UD num_elts=64  alias=<%3,0>\n" \
      ".decl R4      v_type=G type=UD num_elts=64  alias=<%4,0>\n" \
      ".decl R5      v_type=G type=UD num_elts=64  alias=<%5,0>\n" \
      ".decl R6      v_type=G type=UD num_elts=64  alias=<%6,0>\n" \
      ".decl R7      v_type=G type=UD num_elts=64  alias=<%7,0>\n" \
      ".decl SC      v_type=G type=UD num_elts=64  alias=<%8,0>\n" \
      ".decl IMSK    v_type=G type=UD num_elts=16  alias=<%12,0>\n" \
      ".decl SFH     v_type=G type=UD num_elts=16  alias=<%13,0>\n" \
      SF_DECLS \
      ".decl P0      v_type=G type=UD num_elts=64  align=GRF\n" \
      ".decl P1      v_type=G type=UD num_elts=64  align=GRF\n" \
      ".decl P2      v_type=G type=UD num_elts=64  align=GRF\n" \
      ".decl P3      v_type=G type=UD num_elts=64  align=GRF\n" \
      ".decl P4      v_type=G type=UD num_elts=64  align=GRF\n" \
      ".decl P5      v_type=G type=UD num_elts=64  align=GRF\n" \
      ".decl P6      v_type=G type=UD num_elts=64  align=GRF\n" \
      ".decl P7      v_type=G type=UD num_elts=64  align=GRF\n" \
      V4_KSC_SCRATCH_DECLS \
      SF_SEND \
      M4_RI0(P0, P1, P2, P3, 0) \
      "mov (M1_NM, 4) SCT0(0,0)<4> SC(0,0)<1;1,0>\n" \
      "mov (M1_NM, 4) SCT1(0,0)<4> SC(0,4)<1;1,0>\n" \
      M4_RI1(P0, P1, P2, P3, 0) \
      "mov (M1_NM, 4) SCT0(0,1)<4> SC(1,0)<1;1,0>\n" \
      "mov (M1_NM, 4) SCT1(0,1)<4> SC(1,4)<1;1,0>\n" \
      M4_RI2(P0, P1, P2, P3, 0) \
      "mov (M1_NM, 4) SCT0(0,2)<4> SC(2,0)<1;1,0>\n" \
      "mov (M1_NM, 4) SCT1(0,2)<4> SC(2,4)<1;1,0>\n" \
      M4_RI3(P0, P1, P2, P3, 0) \
      "mov (M1_NM, 4) SCT0(0,3)<4> SC(3,0)<1;1,0>\n" \
      "mov (M1_NM, 4) SCT1(0,3)<4> SC(3,4)<1;1,0>\n" \
      M4_RI4(P0, P1, P2, P3, 0) \
      SF_PREP \
      M4_RI5(P0, P1, P2, P3, 0) \
      M4_RI6(P0, P1, P2, P3, 0) \
      M4_RI7(P0, P1, P2, P3, 0) \
      SF_WAIT \
      "lsc_store.slm (M1_NM, 1) flat[%11]:a32 IMSK:d32\n" \
      M4_RI0(P4, P5, P6, P7, 8) \
      "mov (M1_NM, 16) KSC0_UB(0,0)<4> SCT0_UB(0,0)<1;1,0>\n" \
      "mov (M1_NM, 16) KSC1_UB(0,0)<4> SCT1_UB(0,0)<1;1,0>\n" \
      M4_RI1(P4, P5, P6, P7, 8) \
      "lsc_store.slm (M1_NM, 1) flat[%9]:a32      P0:d64x32t\n" \
      M4_RI2(P4, P5, P6, P7, 8) \
      "mov (M1_NM, 16) KSC0_UB(0,1)<4> SCT0_UB(0,16)<1;1,0>\n" \
      "mov (M1_NM, 16) KSC1_UB(0,1)<4> SCT1_UB(0,16)<1;1,0>\n" \
      M4_RI3(P4, P5, P6, P7, 8) \
      "lsc_store.slm (M1_NM, 1) flat[%9+2048]:a32 P1:d64x32t\n" \
      M4_RI4(P4, P5, P6, P7, 8) \
      "mov (M1_NM, 16) KSC0_UB(0,2)<4> SCT0_UB(0,32)<1;1,0>\n" \
      "mov (M1_NM, 16) KSC1_UB(0,2)<4> SCT1_UB(0,32)<1;1,0>\n" \
      M4_RI5(P4, P5, P6, P7, 8) \
      "lsc_store.slm (M1_NM, 1) flat[%9+4096]:a32 P2:d64x32t\n" \
      M4_RI6(P4, P5, P6, P7, 8) \
      "mov (M1_NM, 16) KSC0_UB(0,3)<4> SCT0_UB(0,48)<1;1,0>\n" \
      "mov (M1_NM, 16) KSC1_UB(0,3)<4> SCT1_UB(0,48)<1;1,0>\n" \
      M4_RI7(P4, P5, P6, P7, 8) \
      "lsc_store.slm (M1_NM, 1) flat[%9+6144]:a32 P3:d64x32t\n" \
      "lsc_store.slm (M1_NM, 16) flat[%10]:a32   KSC0:d32\n" \
      "lsc_store.slm (M1_NM, 16) flat[%10+4]:a32 KSC1:d32\n" \
      "lsc_store.slm (M1_NM, 1) flat[%9+1024]:a32 P4:d64x32t\n" \
      "lsc_store.slm (M1_NM, 1) flat[%9+3072]:a32 P5:d64x32t\n" \
      "lsc_store.slm (M1_NM, 1) flat[%9+5120]:a32 P6:d64x32t\n" \
      "lsc_store.slm (M1_NM, 1) flat[%9+7168]:a32 P7:d64x32t\n" \
      "}\n"

  if constexpr (WaitSf) {
    asm volatile(
        M4_BODY(
            ".decl SFH_UB v_type=G type=UB num_elts=64 alias=<%13,0>\n"
            ".decl SFT    v_type=G type=UD num_elts=16 align=GRF\n"
            ".decl P_SF   v_type=P num_elts=1\n",
            V4_NBAR_SEND("SFH"), V4_SF_PREP_16, V4_SF_WAIT_16("m4sf"))
        :
        : "rw"(r4[0]), "rw"(r4[1]), "rw"(r4[2]), "rw"(r4[3]),
          "rw"(r4[4]), "rw"(r4[5]), "rw"(r4[6]), "rw"(r4[7]),
          "rw"(sc), "rw"(kv_slm_base), "rw"(sc_addr), "rw"(msk_addr),
          "rw"(inv_mask), "rw"(sf_hdr)
        : "memory");
  } else {
    asm volatile(
        M4_BODY("", "", "", "")
        :
        : "rw"(r4[0]), "rw"(r4[1]), "rw"(r4[2]), "rw"(r4[3]),
          "rw"(r4[4]), "rw"(r4[5]), "rw"(r4[6]), "rw"(r4[7]),
          "rw"(sc), "rw"(kv_slm_base), "rw"(sc_addr), "rw"(msk_addr),
          "rw"(inv_mask), "rw"(sf_hdr)
        : "memory");
  }
#undef M4_BODY
#undef M4_RI7
#undef M4_RI6
#undef M4_RI5
#undef M4_RI4
#undef M4_RI3
#undef M4_RI2
#undef M4_RI1
#undef M4_RI0
#undef M4_ROT4
  // clang-format on
#else
  (void)r4;
  (void)sc;
  (void)kv_slm_base;
  (void)sc_addr;
  (void)msk_addr;
  (void)inv_mask;
  (void)sf_hdr;
#endif
}

#undef V4_SF_WAIT_16
#undef V4_SF_PREP_16
#undef V4_KSC_SCRATCH_DECLS
#undef V4_KV8_R_SC_DECLS
#undef V4_NBAR_SEND

} // namespace detail
} // namespace bf16_dsplit
} // namespace FLASH_NAMESPACE
