/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include "../../../../namespace_config.h"
#include "../types.hpp"

#include <cute/tensor.hpp>
#include <sycl/sycl.hpp>

#include <cstdint>

// Shared Xe3P vISA micro-kernels reused by bf16_dsplit and splitk (KV8
// gather and fused SIMD32 online softmax). Generic upstreamable
// Xe3P atoms (named barriers, 1D subgroup-block/scattered SLM/GMEM copies,
// register pack/interleave/blend helpers) live in cute_ext/.

namespace FLASH_NAMESPACE {
namespace common {
namespace detail {

using namespace cute;

#define V4_NBAR_SEND(HDR_SYM)                                                  \
  "raw_sendg.0x3 (M1_NM, 1) %%null.0/0 " HDR_SYM                               \
  ".0/64 %%null.0/0 %%null(0,0)<0;1,0> %%null(0,0)<0;1,0> 0x5\n"

// Fused gather of 8 MXFP8 KV rows (8 x 512 B) + 8-row scales (8 x 16 B) from
// SIMD16 `row_addr` (lanes 0..7 hold the 8 row addresses) using L1C/L2C
// (.ca.ca.uc) loads.
#define V4_KV8_ADDR_DECLS                                                      \
  ".decl A0   v_type=G type=UQ num_elts=8  align=GRF\n"                        \
  ".decl A1   v_type=G type=UQ num_elts=8  align=GRF\n"                        \
  ".decl A2   v_type=G type=UQ num_elts=8  align=GRF\n"                        \
  ".decl A3   v_type=G type=UQ num_elts=8  align=GRF\n"                        \
  ".decl A4   v_type=G type=UQ num_elts=8  align=GRF\n"                        \
  ".decl A5   v_type=G type=UQ num_elts=8  align=GRF\n"                        \
  ".decl A6   v_type=G type=UQ num_elts=8  align=GRF\n"                        \
  ".decl A7   v_type=G type=UQ num_elts=8  align=GRF\n"                        \
  ".decl SCA  v_type=G type=UQ num_elts=8  align=GRF\n"

#define V4_KV8_ADDR_PREP                                                       \
  "add (M1_NM, 8) SCA(0,0)<1> RA_Q(0,0)<1;1,0> 512:uw\n"                       \
  "mov (M1_NM, 1) A0(0,0)<1> RA_Q(0,0)<0;1,0>\n"                               \
  "mov (M1_NM, 1) A1(0,0)<1> RA_Q(0,1)<0;1,0>\n"                               \
  "mov (M1_NM, 1) A2(0,0)<1> RA_Q(0,2)<0;1,0>\n"                               \
  "mov (M1_NM, 1) A3(0,0)<1> RA_Q(0,3)<0;1,0>\n"                               \
  "mov (M1_NM, 1) A4(0,0)<1> RA_Q(0,4)<0;1,0>\n"                               \
  "mov (M1_NM, 1) A5(0,0)<1> RA_Q(0,5)<0;1,0>\n"                               \
  "mov (M1_NM, 1) A6(0,0)<1> RA_Q(0,6)<0;1,0>\n"                               \
  "mov (M1_NM, 1) A7(0,0)<1> RA_Q(0,7)<0;1,0>\n"

// Gather 8 MXFP8 rows (8 x 512 B) + 8-row scales (8 x 16 B) with L1C/L2C
// (.ca.ca.uc) cache hints.
#define V4_KV8_LOAD_DATA                                                       \
  "lsc_load.ugm.ca.ca.uc (M1_NM, 1) %0:d64x64t flat[A0]:a64\n"                 \
  "lsc_load.ugm.ca.ca.uc (M1_NM, 1) %1:d64x64t flat[A1]:a64\n"                 \
  "lsc_load.ugm.ca.ca.uc (M1_NM, 1) %2:d64x64t flat[A2]:a64\n"                 \
  "lsc_load.ugm.ca.ca.uc (M1_NM, 1) %3:d64x64t flat[A3]:a64\n"                 \
  "lsc_load.ugm.ca.ca.uc (M1_NM, 1) %4:d64x64t flat[A4]:a64\n"                 \
  "lsc_load.ugm.ca.ca.uc (M1_NM, 1) %5:d64x64t flat[A5]:a64\n"                 \
  "lsc_load.ugm.ca.ca.uc (M1_NM, 1) %6:d64x64t flat[A6]:a64\n"                 \
  "lsc_load.ugm.ca.ca.uc (M1_NM, 1) %7:d64x64t flat[A7]:a64\n"

CUTLASS_DEVICE void gmem_load_kv8_and_scales(uint64_t row_addr, u32x8 &r0,
                                             u32x8 &r1, u32x8 &r2, u32x8 &r3,
                                             u32x8 &r4, u32x8 &r5, u32x8 &r6,
                                             u32x8 &r7, u32x4 &sc,
                                             uint32_t has_scales = 1u) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("{\n"
               ".decl RA_Q v_type=G type=UQ num_elts=16 alias=<%9,0>\n"
               ".decl HS   v_type=G type=UD num_elts=16 alias=<%10,0>\n"
               ".decl SC_U v_type=G type=UD num_elts=64 alias=<%8,0>\n"
               ".decl P_SC v_type=P num_elts=1\n" V4_KV8_ADDR_DECLS
                   V4_KV8_ADDR_PREP V4_KV8_LOAD_DATA
               "cmp.eq (M1_NM, 1) P_SC HS(0,0)<0;1,0> 0:ud\n"
               "(P_SC) jmp (M1_NM, 1) _L_nosc_%=\n"
               "lsc_load.ugm.ca.ca.uc (M1_NM, 8) %8:d32x4 "
               "flat[SCA]:a64\n"
               "jmp (M1_NM, 1) _L_scdone_%=\n"
               "_L_nosc_%=:\n"
               "mov (M1_NM, 32) SC_U(0,0)<1> 0x7f7f7f7f:ud\n"
               "mov (M1_NM, 32) SC_U(2,0)<1> 0x7f7f7f7f:ud\n"
               "_L_scdone_%=:\n"
               "}\n"
               : "=rw"(r0), "=rw"(r1), "=rw"(r2), "=rw"(r3), "=rw"(r4),
                 "=rw"(r5), "=rw"(r6), "=rw"(r7), "=rw"(sc)
               : "rw"(row_addr), "rw"(has_scales));
#else
  (void)row_addr;
  (void)has_scales;
  r0 = r1 = r2 = r3 = r4 = r5 = r6 = r7 = u32x8{};
  sc = u32x4{};
#endif
}

// Fused lsc_fence.slm (fired FIRST) + 8-row KV/scale UGM gather (9x sendg.ugm)
// + valid_mask8 extract + dual KV_READY (Q & P) barrier signal.
CUTLASS_DEVICE uint32_t gmem_load_kv8_fence_and_signal_kv(
    uint64_t row_addr, uint32_t kvq_hdr, uint32_t kvp_hdr, u32x8 &r0, u32x8 &r1,
    u32x8 &r2, u32x8 &r3, u32x8 &r4, u32x8 &r5, u32x8 &r6, u32x8 &r7, u32x4 &sc,
    uint32_t has_scales = 1u) {
  uint32_t vm = 0;
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("{\n"
               ".decl RA_Q v_type=G type=UQ num_elts=16 alias=<%10,0>\n"
               ".decl RA_D v_type=G type=UD num_elts=32 alias=<%10,0>\n"
               ".decl HQ   v_type=G type=UD num_elts=16 alias=<%11,0>\n"
               ".decl HP   v_type=G type=UD num_elts=16 alias=<%12,0>\n"
               ".decl HS   v_type=G type=UD num_elts=16 alias=<%13,0>\n"
               ".decl SC_U v_type=G type=UD num_elts=64 alias=<%8,0>\n"
               ".decl P_SC v_type=P num_elts=1\n"
               ".decl VM   v_type=G type=UD num_elts=16 "
               "alias=<%9,0>\n" V4_KV8_ADDR_DECLS
               "lsc_fence.slm.none.group\n" V4_KV8_ADDR_PREP
               "mov (M1_NM, 1) VM(0,0)<1> RA_D(1,0)<0;1,0>\n"
               "cmp.eq (M1_NM, 1) P_SC HS(0,0)<0;1,0> 0:ud\n"
               "(P_SC) jmp (M1_NM, 1) _L_nosc_%=\n"
               "lsc_load.ugm.ca.ca.uc (M1_NM, 8) %8:d32x4 flat[SCA]:a64\n"
               "jmp (M1_NM, 1) _L_scdone_%=\n"
               "_L_nosc_%=:\n"
               "mov (M1_NM, 32) SC_U(0,0)<1> 0x7f7f7f7f:ud\n"
               "mov (M1_NM, 32) SC_U(2,0)<1> 0x7f7f7f7f:ud\n"
               "_L_scdone_%=:\n" V4_KV8_LOAD_DATA V4_NBAR_SEND("HQ")
                   V4_NBAR_SEND("HP") "}\n"
               : "=rw"(r0), "=rw"(r1), "=rw"(r2), "=rw"(r3), "=rw"(r4),
                 "=rw"(r5), "=rw"(r6), "=rw"(r7), "=rw"(sc), "=rw"(vm)
               : "rw"(row_addr), "rw"(kvq_hdr), "rw"(kvp_hdr), "rw"(has_scales)
               : "memory");
#else
  (void)kvq_hdr;
  (void)kvp_hdr;
  (void)has_scales;
  r0 = r1 = r2 = r3 = r4 = r5 = r6 = r7 = u32x8{};
  sc = u32x4{};
  vm = uint32_t(row_addr);
#endif
  return vm;
}

#define V4_KV8_LOAD_DATA256                                                    \
  "lsc_load.ugm.ca.ca.uc (M1_NM, 1) %0:d32x64t flat[A0]:a64\n"                 \
  "lsc_load.ugm.ca.ca.uc (M1_NM, 1) %1:d32x64t flat[A1]:a64\n"                 \
  "lsc_load.ugm.ca.ca.uc (M1_NM, 1) %2:d32x64t flat[A2]:a64\n"                 \
  "lsc_load.ugm.ca.ca.uc (M1_NM, 1) %3:d32x64t flat[A3]:a64\n"                 \
  "lsc_load.ugm.ca.ca.uc (M1_NM, 1) %4:d32x64t flat[A4]:a64\n"                 \
  "lsc_load.ugm.ca.ca.uc (M1_NM, 1) %5:d32x64t flat[A5]:a64\n"                 \
  "lsc_load.ugm.ca.ca.uc (M1_NM, 1) %6:d32x64t flat[A6]:a64\n"                 \
  "lsc_load.ugm.ca.ca.uc (M1_NM, 1) %7:d32x64t flat[A7]:a64\n"

#define V4_KV8_ADDR_PREP_NO_SC                                                 \
  "mov (M1_NM, 1) A0(0,0)<1> RA_Q(0,0)<0;1,0>\n"                               \
  "mov (M1_NM, 1) A1(0,0)<1> RA_Q(0,1)<0;1,0>\n"                               \
  "mov (M1_NM, 1) A2(0,0)<1> RA_Q(0,2)<0;1,0>\n"                               \
  "mov (M1_NM, 1) A3(0,0)<1> RA_Q(0,3)<0;1,0>\n"                               \
  "mov (M1_NM, 1) A4(0,0)<1> RA_Q(0,4)<0;1,0>\n"                               \
  "mov (M1_NM, 1) A5(0,0)<1> RA_Q(0,5)<0;1,0>\n"                               \
  "mov (M1_NM, 1) A6(0,0)<1> RA_Q(0,6)<0;1,0>\n"                               \
  "mov (M1_NM, 1) A7(0,0)<1> RA_Q(0,7)<0;1,0>\n"

// Gather 8 MXFP4 rows (8 x 256 B packed E2M1) + 8-row scales (8 x 16 B) from
// separate data_addr / scale_addr lane vectors (block-split V4.1 MXFP4 layout).
CUTLASS_DEVICE void gmem_load_mxfp4_kv8_and_scales(
    uint64_t data_addr, uint64_t scale_addr, u32x4 &r0, u32x4 &r1, u32x4 &r2,
    u32x4 &r3, u32x4 &r4, u32x4 &r5, u32x4 &r6, u32x4 &r7, u32x4 &sc) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("{\n"
               ".decl RA_Q v_type=G type=UQ num_elts=16 alias=<%9,0>\n"
               ".decl SA_Q v_type=G type=UQ num_elts=16 "
               "alias=<%10,0>\n" V4_KV8_ADDR_DECLS V4_KV8_ADDR_PREP_NO_SC
               "lsc_load.ugm.ca.ca.uc (M1_NM, 8) %8:d32x4 "
               "flat[SA_Q]:a64\n" V4_KV8_LOAD_DATA256 "}\n"
               : "=rw"(r0), "=rw"(r1), "=rw"(r2), "=rw"(r3), "=rw"(r4),
                 "=rw"(r5), "=rw"(r6), "=rw"(r7), "=rw"(sc)
               : "rw"(data_addr), "rw"(scale_addr));
#else
  (void)data_addr;
  (void)scale_addr;
  r0 = r1 = r2 = r3 = r4 = r5 = r6 = r7 = u32x4{};
  sc = u32x4{};
#endif
}

CUTLASS_DEVICE void gmem_load_mxfp4_kv8_fence_and_signal_kv(
    uint64_t data_addr, uint64_t scale_addr, uint32_t kvq_hdr, uint32_t kvp_hdr,
    u32x4 &r0, u32x4 &r1, u32x4 &r2, u32x4 &r3, u32x4 &r4, u32x4 &r5, u32x4 &r6,
    u32x4 &r7, u32x4 &sc) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("{\n"
               ".decl RA_Q v_type=G type=UQ num_elts=16 alias=<%9,0>\n"
               ".decl SA_Q v_type=G type=UQ num_elts=16 alias=<%10,0>\n"
               ".decl HQ   v_type=G type=UD num_elts=16 alias=<%11,0>\n"
               ".decl HP   v_type=G type=UD num_elts=16 "
               "alias=<%12,0>\n" V4_KV8_ADDR_DECLS
               "lsc_fence.slm.none.group\n" V4_KV8_ADDR_PREP_NO_SC
               "lsc_load.ugm.ca.ca.uc (M1_NM, 8) %8:d32x4 "
               "flat[SA_Q]:a64\n" V4_KV8_LOAD_DATA256 V4_NBAR_SEND("HQ")
                   V4_NBAR_SEND("HP") "}\n"
               : "=rw"(r0), "=rw"(r1), "=rw"(r2), "=rw"(r3), "=rw"(r4),
                 "=rw"(r5), "=rw"(r6), "=rw"(r7), "=rw"(sc)
               : "rw"(data_addr), "rw"(scale_addr), "rw"(kvq_hdr), "rw"(kvp_hdr)
               : "memory");
#else
  (void)data_addr;
  (void)scale_addr;
  (void)kvq_hdr;
  (void)kvp_hdr;
  r0 = r1 = r2 = r3 = r4 = r5 = r6 = r7 = u32x4{};
  sc = u32x4{};
#endif
}

// Gather 8 BF16 KV rows (8 x 1024 B = lo 512 B + hi 512 B per row).
CUTLASS_DEVICE void gmem_load_bf16_kv8(uint64_t row_addr, u32x8 &lo0,
                                       u32x8 &lo1, u32x8 &lo2, u32x8 &lo3,
                                       u32x8 &lo4, u32x8 &lo5, u32x8 &lo6,
                                       u32x8 &lo7, u32x8 &hi0, u32x8 &hi1,
                                       u32x8 &hi2, u32x8 &hi3, u32x8 &hi4,
                                       u32x8 &hi5, u32x8 &hi6, u32x8 &hi7) {
#if defined(__SYCL_DEVICE_ONLY__)
#define V4_GMEM_LOAD_BF16_HALF(OFF)                                                \
  asm volatile("{\n"                                                           \
               ".decl RA_Q v_type=G type=UQ num_elts=16 alias=<%8,0>\n"        \
               V4_KV8_ADDR_DECLS V4_KV8_ADDR_PREP_NO_SC                        \
               "lsc_load.ugm.ca.ca.uc (M1_NM, 1) %0:d64x64t flat[A0" OFF "]:a64\n" \
               "lsc_load.ugm.ca.ca.uc (M1_NM, 1) %1:d64x64t flat[A1" OFF "]:a64\n" \
               "lsc_load.ugm.ca.ca.uc (M1_NM, 1) %2:d64x64t flat[A2" OFF "]:a64\n" \
               "lsc_load.ugm.ca.ca.uc (M1_NM, 1) %3:d64x64t flat[A3" OFF "]:a64\n" \
               "lsc_load.ugm.ca.ca.uc (M1_NM, 1) %4:d64x64t flat[A4" OFF "]:a64\n" \
               "lsc_load.ugm.ca.ca.uc (M1_NM, 1) %5:d64x64t flat[A5" OFF "]:a64\n" \
               "lsc_load.ugm.ca.ca.uc (M1_NM, 1) %6:d64x64t flat[A6" OFF "]:a64\n" \
               "lsc_load.ugm.ca.ca.uc (M1_NM, 1) %7:d64x64t flat[A7" OFF "]:a64\n" \
               "}\n"
  V4_GMEM_LOAD_BF16_HALF("")
      : "=rw"(lo0), "=rw"(lo1), "=rw"(lo2), "=rw"(lo3), "=rw"(lo4), "=rw"(lo5),
        "=rw"(lo6), "=rw"(lo7)
      : "rw"(row_addr));
  V4_GMEM_LOAD_BF16_HALF("+0x200")
      : "=rw"(hi0), "=rw"(hi1), "=rw"(hi2), "=rw"(hi3), "=rw"(hi4), "=rw"(hi5),
        "=rw"(hi6), "=rw"(hi7)
      : "rw"(row_addr));
#undef V4_GMEM_LOAD_BF16_HALF
#else
  (void)row_addr;
  lo0 = lo1 = lo2 = lo3 = lo4 = lo5 = lo6 = lo7 = u32x8{};
  hi0 = hi1 = hi2 = hi3 = hi4 = hi5 = hi6 = hi7 = u32x8{};
#endif
}

#undef V4_KV8_LOAD_DATA256
#undef V4_KV8_ADDR_PREP_NO_SC
#undef V4_KV8_LOAD_DATA
#undef V4_KV8_ADDR_PREP
#undef V4_KV8_ADDR_DECLS

#undef V4_NBAR_SEND

// Compact SIMD32 online softmax tile kernel with fused invalid-key masking.
// Returns non-zero iff any of the 4 tile-mask dwords in lanes 0..3 is set.
CUTLASS_DEVICE uint32_t smx_mask_any(uint32_t mask_reg) {
  auto sg = sycl::ext::oneapi::this_work_item::get_nd_item<1>().get_sub_group();
  const uint32_t m0 = sycl::group_broadcast(sg, mask_reg, 0);
  const uint32_t m1 = sycl::group_broadcast(sg, mask_reg, 1);
  const uint32_t m2 = sycl::group_broadcast(sg, mask_reg, 2);
  const uint32_t m3 = sycl::group_broadcast(sg, mask_reg, 3);
  return (m0 | m1) | (m2 | m3);
}

// Cold-path in-place masking of invalid-key rows in s0..s3 to -inf.
// Separated from smx_tile_compute behind a rare branch so the hot path keeps
// zero tied-"+rw" copies and E0..E3 live ranges stay confined to Step 4.
CUTLASS_DEVICE void mask_s_tile_cold(f32x8 &s0, f32x8 &s1, f32x8 &s2, f32x8 &s3,
                                     uint32_t mask_reg) {
#if defined(__SYCL_DEVICE_ONLY__)
  auto sg = sycl::ext::oneapi::this_work_item::get_nd_item<1>().get_sub_group();
  const uint32_t bit_vec = 1u << (sg.get_local_linear_id() & 7u);
  // clang-format off
#define SMX_MPAIR(SREG, R0, R1)                                                \
  "cmp.ne (M1_NM, 16) P_EQ TMP0(0," #R0 ")<0;1,0> 0:ud\n"                      \
  "cmp.ne (M1_NM, 16) P_MV TMP0(0," #R1 ")<0;1,0> 0:ud\n"                      \
  "(P_EQ) mov (M1_NM, 16) " #SREG "(" #R0 ",0)<1> TMP1(0,0)<1;1,0>\n"          \
  "(P_MV) mov (M1_NM, 16) " #SREG "(" #R1 ",0)<1> TMP1(0,0)<1;1,0>\n"
#define SMX_MBLK(SREG, LANE)                                                   \
  "and (M1_NM, 8) TMP0(0,0)<1> MK(0," #LANE ")<0;1,0> BV(0,0)<1;1,0>\n"        \
  SMX_MPAIR(SREG, 0, 1) SMX_MPAIR(SREG, 2, 3)                                  \
  SMX_MPAIR(SREG, 4, 5) SMX_MPAIR(SREG, 6, 7)
  asm volatile(
      "{\n"
      ".decl S0_U v_type=G type=UD num_elts=128 alias=<%0,0>\n"
      ".decl S1_U v_type=G type=UD num_elts=128 alias=<%1,0>\n"
      ".decl S2_U v_type=G type=UD num_elts=128 alias=<%2,0>\n"
      ".decl S3_U v_type=G type=UD num_elts=128 alias=<%3,0>\n"
      ".decl MK   v_type=G type=UD num_elts=16  alias=<%4,0>\n"
      ".decl BV   v_type=G type=UD num_elts=16  alias=<%5,0>\n"
      ".decl TMP0 v_type=G type=UD num_elts=16  align=GRF\n"
      ".decl TMP1 v_type=G type=UD num_elts=16  align=GRF\n"
      ".decl P_EQ v_type=P num_elts=16\n"
      ".decl P_MV v_type=P num_elts=16\n"
      "mov (M1_NM, 16) TMP1(0,0)<1> 0xff800000:ud\n"
      SMX_MBLK(S0_U, 0) SMX_MBLK(S1_U, 1) SMX_MBLK(S2_U, 2) SMX_MBLK(S3_U, 3)
      "}\n"
      : "+rw"(s0), "+rw"(s1), "+rw"(s2), "+rw"(s3)
      : "rw"(mask_reg), "rw"(bit_vec));
#undef SMX_MBLK
#undef SMX_MPAIR
  // clang-format on
#else
  (void)s0;
  (void)s1;
  (void)s2;
  (void)s3;
  (void)mask_reg;
#endif
}

CUTLASS_DEVICE void smx_tile_compute(f32x8 &s0, f32x8 &s1, f32x8 &s2, f32x8 &s3,
                                     uint32_t mask_reg, float &m_ref,
                                     float &m_true, float &l_sum, float sm_s,
                                     float tau_over_sm, float neg_sm,
                                     float neg_big, uint32_t p_off,
                                     uint32_t f_off, uint32_t ff_off) {
  if (__builtin_expect(smx_mask_any(mask_reg) != 0u, 0)) {
    mask_s_tile_cold(s0, s1, s2, s3, mask_reg);
  }
#if defined(__SYCL_DEVICE_ONLY__)
  // clang-format off
  asm volatile(
      "{\n"
      ".decl S0    v_type=G type=F  num_elts=128 alias=<%3,0>\n"
      ".decl S1    v_type=G type=F  num_elts=128 alias=<%4,0>\n"
      ".decl S2    v_type=G type=F  num_elts=128 alias=<%5,0>\n"
      ".decl S3    v_type=G type=F  num_elts=128 alias=<%6,0>\n"
      ".decl MREF  v_type=G type=F  num_elts=16  alias=<%0,0>\n"
      ".decl MTRUE v_type=G type=F  num_elts=16  alias=<%1,0>\n"
      ".decl LSUM  v_type=G type=F  num_elts=16  alias=<%2,0>\n"
      ".decl SMS   v_type=G type=F  num_elts=16  alias=<%7,0>\n"
      ".decl TAU   v_type=G type=F  num_elts=16  alias=<%8,0>\n"
      ".decl NSM   v_type=G type=F  num_elts=16  alias=<%9,0>\n"
      ".decl NBIG  v_type=G type=F  num_elts=16  alias=<%10,0>\n"
      ".decl A0    v_type=G type=F  num_elts=32  align=GRF\n"
      ".decl A1    v_type=G type=F  num_elts=32  align=GRF\n"
      ".decl A2    v_type=G type=F  num_elts=32  align=GRF\n"
      ".decl A3    v_type=G type=F  num_elts=32  align=GRF\n"
      ".decl MRAW  v_type=G type=F  num_elts=16  align=GRF\n"
      ".decl NREF  v_type=G type=F  num_elts=16  align=GRF\n"
      ".decl NR2   v_type=G type=F  num_elts=32  align=GRF\n"
      ".decl FVAL  v_type=G type=F  num_elts=16  align=GRF\n"
      ".decl FFLG  v_type=G type=UD num_elts=16  align=GRF\n"
      ".decl TMP0  v_type=G type=UD num_elts=16  align=GRF\n"
      ".decl TMP1  v_type=G type=UD num_elts=16  align=GRF\n"
      ".decl M0    v_type=G type=F  num_elts=128 align=GRF\n"
      ".decl M1    v_type=G type=F  num_elts=128 align=GRF\n"
      ".decl M2    v_type=G type=F  num_elts=128 align=GRF\n"
      ".decl M3    v_type=G type=F  num_elts=128 align=GRF\n"
      ".decl E0    v_type=G type=F  num_elts=128 align=GRF\n"
      ".decl E1    v_type=G type=F  num_elts=128 align=GRF\n"
      ".decl E2    v_type=G type=F  num_elts=128 align=GRF\n"
      ".decl E3    v_type=G type=F  num_elts=128 align=GRF\n"
      ".decl PBUF  v_type=G type=BF num_elts=512 align=GRF\n"
      ".decl PLO   v_type=G type=BF num_elts=256 alias=<PBUF,0>\n"
      ".decl PHI   v_type=G type=BF num_elts=256 alias=<PBUF,512>\n"
      ".decl P_EQ  v_type=P num_elts=16\n"
      ".decl P_MV  v_type=P num_elts=16\n"
      ".decl P_NI  v_type=P num_elts=16\n"
      // 1. 4-way SIMD32 32->1 max tree
      "max (M1_NM, 32) A0(0,0)<1> S0(0,0)<1;1,0> S0(2,0)<1;1,0>\n"
      "max (M1_NM, 32) A1(0,0)<1> S1(0,0)<1;1,0> S1(2,0)<1;1,0>\n"
      "max (M1_NM, 32) A2(0,0)<1> S2(0,0)<1;1,0> S2(2,0)<1;1,0>\n"
      "max (M1_NM, 32) A3(0,0)<1> S3(0,0)<1;1,0> S3(2,0)<1;1,0>\n"
      "max (M1_NM, 32) A0(0,0)<1> A0(0,0)<1;1,0> S0(4,0)<1;1,0>\n"
      "max (M1_NM, 32) A1(0,0)<1> A1(0,0)<1;1,0> S1(4,0)<1;1,0>\n"
      "max (M1_NM, 32) A2(0,0)<1> A2(0,0)<1;1,0> S2(4,0)<1;1,0>\n"
      "max (M1_NM, 32) A3(0,0)<1> A3(0,0)<1;1,0> S3(4,0)<1;1,0>\n"
      "max (M1_NM, 32) A0(0,0)<1> A0(0,0)<1;1,0> S0(6,0)<1;1,0>\n"
      "max (M1_NM, 32) A1(0,0)<1> A1(0,0)<1;1,0> S1(6,0)<1;1,0>\n"
      "max (M1_NM, 32) A2(0,0)<1> A2(0,0)<1;1,0> S2(6,0)<1;1,0>\n"
      "max (M1_NM, 32) A3(0,0)<1> A3(0,0)<1;1,0> S3(6,0)<1;1,0>\n"
      "max (M1_NM, 32) A0(0,0)<1> A0(0,0)<1;1,0> A1(0,0)<1;1,0>\n"
      "max (M1_NM, 32) A2(0,0)<1> A2(0,0)<1;1,0> A3(0,0)<1;1,0>\n"
      "max (M1_NM, 32) A0(0,0)<1> A0(0,0)<1;1,0> A2(0,0)<1;1,0>\n"
      "max (M1_NM, 16) MRAW(0,0)<1> A0(0,0)<1;1,0> A0(1,0)<1;1,0>\n"
      // 2. Update m_true, m_ref; launch NR2 (-NREF * sm_s, 0 when all-masked) + FVAL/FFLG
      "cmp.eq (M1_NM, 16) P_EQ MREF(0,0)<1;1,0> NBIG(0,0)<0;1,0>\n"
      "cmp.gt (M1_NM, 16) P_MV MRAW(0,0)<1;1,0> MREF(0,0)<1;1,0>\n"
      "max (M1_NM, 16) MTRUE(0,0)<1> MTRUE(0,0)<1;1,0> MRAW(0,0)<1;1,0>\n"
      "add (M1_NM, 16) A1(0,0)<1> MRAW(0,0)<1;1,0> TAU(0,0)<0;1,0>\n"
      "(P_MV) sel (M1_NM, 16) NREF(0,0)<1> A1(0,0)<1;1,0> MREF(0,0)<1;1,0>\n"
      "cmp.eq (M1_NM, 16) P_NI NREF(0,0)<1;1,0> NBIG(0,0)<0;1,0>\n"
      "mul (M1_NM, 16) NR2(0,0)<1> NREF(0,0)<1;1,0> NSM(0,0)<0;1,0>\n"
      "(P_NI) mov (M1_NM, 16) NR2(0,0)<1> 0.0:f\n"
      "mov (M1_NM, 16) NR2(1,0)<1> NR2(0,0)<1;1,0>\n"
      "add (M1_NM, 16) A2(0,0)<1> MREF(0,0)<1;1,0> (-)NREF(0,0)<1;1,0>\n"
      "mov (M1_NM, 1) TMP0(0,0)<1> P_MV\n"
      "mov (M1_NM, 1) TMP1(0,0)<1> P_EQ\n"
      "mul (M1_NM, 16) A2(0,0)<1> A2(0,0)<1;1,0> SMS(0,0)<0;1,0>\n"
      "not (M1_NM, 1) TMP1(0,0)<1> TMP1(0,0)<0;1,0>\n"
      "exp (M1_NM, 16) FVAL(0,0)<1> A2(0,0)<1;1,0>\n"
      "mov (M1_NM, 16) MREF(0,0)<1> NREF(0,0)<1;1,0>\n"
      "and (M1_NM, 1) FFLG(0,0)<1> TMP0(0,0)<0;1,0> TMP1(0,0)<0;1,0>\n"
      "and (M1_NM, 1) FFLG(0,0)<1> FFLG(0,0)<0;1,0> 0xffff:ud\n"
      "lsc_store.slm (M1_NM, 1) flat[%13]:a32 FFLG:d32\n"
      // 3. All 16 mad(32) into disjoint M0..M3 (consistent with m_ref_log2)
      "mad (M1_NM, 32) M0(0,0)<1> S0(0,0)<1;1,0> SMS(0,0)<0;1,0> NR2(0,0)<1;1,0>\n"
      "mad (M1_NM, 32) M0(2,0)<1> S0(2,0)<1;1,0> SMS(0,0)<0;1,0> NR2(0,0)<1;1,0>\n"
      "mad (M1_NM, 32) M0(4,0)<1> S0(4,0)<1;1,0> SMS(0,0)<0;1,0> NR2(0,0)<1;1,0>\n"
      "mad (M1_NM, 32) M0(6,0)<1> S0(6,0)<1;1,0> SMS(0,0)<0;1,0> NR2(0,0)<1;1,0>\n"
      "mad (M1_NM, 32) M1(0,0)<1> S1(0,0)<1;1,0> SMS(0,0)<0;1,0> NR2(0,0)<1;1,0>\n"
      "mad (M1_NM, 32) M1(2,0)<1> S1(2,0)<1;1,0> SMS(0,0)<0;1,0> NR2(0,0)<1;1,0>\n"
      "mad (M1_NM, 32) M1(4,0)<1> S1(4,0)<1;1,0> SMS(0,0)<0;1,0> NR2(0,0)<1;1,0>\n"
      "mad (M1_NM, 32) M1(6,0)<1> S1(6,0)<1;1,0> SMS(0,0)<0;1,0> NR2(0,0)<1;1,0>\n"
      "mad (M1_NM, 32) M2(0,0)<1> S2(0,0)<1;1,0> SMS(0,0)<0;1,0> NR2(0,0)<1;1,0>\n"
      "mad (M1_NM, 32) M2(2,0)<1> S2(2,0)<1;1,0> SMS(0,0)<0;1,0> NR2(0,0)<1;1,0>\n"
      "mad (M1_NM, 32) M2(4,0)<1> S2(4,0)<1;1,0> SMS(0,0)<0;1,0> NR2(0,0)<1;1,0>\n"
      "mad (M1_NM, 32) M2(6,0)<1> S2(6,0)<1;1,0> SMS(0,0)<0;1,0> NR2(0,0)<1;1,0>\n"
      "mad (M1_NM, 32) M3(0,0)<1> S3(0,0)<1;1,0> SMS(0,0)<0;1,0> NR2(0,0)<1;1,0>\n"
      "mad (M1_NM, 32) M3(2,0)<1> S3(2,0)<1;1,0> SMS(0,0)<0;1,0> NR2(0,0)<1;1,0>\n"
      "mad (M1_NM, 32) M3(4,0)<1> S3(4,0)<1;1,0> SMS(0,0)<0;1,0> NR2(0,0)<1;1,0>\n"
      "mad (M1_NM, 32) M3(6,0)<1> S3(6,0)<1;1,0> SMS(0,0)<0;1,0> NR2(0,0)<1;1,0>\n"
      // 4. Unbroken 16x exp(32) stream + disjoint PLO/PHI in PBUF(0..15)
      // clang-format on
      "exp (M1_NM, 32) E0(0,0)<1> M0(0,0)<1;1,0>\n"
      "exp (M1_NM, 32) E0(2,0)<1> M0(2,0)<1;1,0>\n"
      "exp (M1_NM, 32) E0(4,0)<1> M0(4,0)<1;1,0>\n"
      "exp (M1_NM, 32) E0(6,0)<1> M0(6,0)<1;1,0>\n"
      "exp (M1_NM, 32) E1(0,0)<1> M1(0,0)<1;1,0>\n"
      "exp (M1_NM, 32) E1(2,0)<1> M1(2,0)<1;1,0>\n"
      "exp (M1_NM, 32) E1(4,0)<1> M1(4,0)<1;1,0>\n"
      "exp (M1_NM, 32) E1(6,0)<1> M1(6,0)<1;1,0>\n"
      "exp (M1_NM, 32) E2(0,0)<1> M2(0,0)<1;1,0>\n"
      "mov (M1_NM, 16) PLO(0,0)<2> E0(0,0)<1;1,0>\n"
      "mov (M1_NM, 16) PLO(0,1)<2> E0(1,0)<1;1,0>\n"
      "exp (M1_NM, 32) E2(2,0)<1> M2(2,0)<1;1,0>\n"
      "mov (M1_NM, 16) PLO(1,0)<2> E0(2,0)<1;1,0>\n"
      "mov (M1_NM, 16) PLO(1,1)<2> E0(3,0)<1;1,0>\n"
      "exp (M1_NM, 32) E2(4,0)<1> M2(4,0)<1;1,0>\n"
      "mov (M1_NM, 16) PLO(2,0)<2> E0(4,0)<1;1,0>\n"
      "mov (M1_NM, 16) PLO(2,1)<2> E0(5,0)<1;1,0>\n"
      "exp (M1_NM, 32) E2(6,0)<1> M2(6,0)<1;1,0>\n"
      "mov (M1_NM, 16) PLO(3,0)<2> E0(6,0)<1;1,0>\n"
      "mov (M1_NM, 16) PLO(3,1)<2> E0(7,0)<1;1,0>\n"
      "exp (M1_NM, 32) E3(0,0)<1> M3(0,0)<1;1,0>\n"
      "mov (M1_NM, 16) PLO(4,0)<2> E1(0,0)<1;1,0>\n"
      "mov (M1_NM, 16) PLO(4,1)<2> E1(1,0)<1;1,0>\n"
      "exp (M1_NM, 32) E3(2,0)<1> M3(2,0)<1;1,0>\n"
      "mov (M1_NM, 16) PLO(5,0)<2> E1(2,0)<1;1,0>\n"
      "mov (M1_NM, 16) PLO(5,1)<2> E1(3,0)<1;1,0>\n"
      "exp (M1_NM, 32) E3(4,0)<1> M3(4,0)<1;1,0>\n"
      "mov (M1_NM, 16) PLO(6,0)<2> E1(4,0)<1;1,0>\n"
      "mov (M1_NM, 16) PLO(6,1)<2> E1(5,0)<1;1,0>\n"
      "exp (M1_NM, 32) E3(6,0)<1> M3(6,0)<1;1,0>\n"
      "mov (M1_NM, 16) PLO(7,0)<2> E1(6,0)<1;1,0>\n"
      "mov (M1_NM, 16) PLO(7,1)<2> E1(7,0)<1;1,0>\n"
      "lsc_store.slm (M1_NM, 1) flat[%11]:a32 "
      "PLO:d64x64t\n"
      "mov (M1_NM, 16) PHI(0,0)<2> E2(0,0)<1;1,0>\n"
      "mov (M1_NM, 16) PHI(0,1)<2> E2(1,0)<1;1,0>\n"
      "mov (M1_NM, 16) PHI(1,0)<2> E2(2,0)<1;1,0>\n"
      "mov (M1_NM, 16) PHI(1,1)<2> E2(3,0)<1;1,0>\n"
      "mov (M1_NM, 16) PHI(2,0)<2> E2(4,0)<1;1,0>\n"
      "mov (M1_NM, 16) PHI(2,1)<2> E2(5,0)<1;1,0>\n"
      "mov (M1_NM, 16) PHI(3,0)<2> E2(6,0)<1;1,0>\n"
      "mov (M1_NM, 16) PHI(3,1)<2> E2(7,0)<1;1,0>\n"
      "mov (M1_NM, 16) PHI(4,0)<2> E3(0,0)<1;1,0>\n"
      "mov (M1_NM, 16) PHI(4,1)<2> E3(1,0)<1;1,0>\n"
      "mov (M1_NM, 16) PHI(5,0)<2> E3(2,0)<1;1,0>\n"
      "mov (M1_NM, 16) PHI(5,1)<2> E3(3,0)<1;1,0>\n"
      "(P_EQ) mov (M1_NM, 16) FVAL(0,0)<1> 1.0:f\n"
      "mov (M1_NM, 16) PHI(6,0)<2> E3(4,0)<1;1,0>\n"
      "mov (M1_NM, 16) PHI(6,1)<2> E3(5,0)<1;1,0>\n"
      "mov (M1_NM, 16) PHI(7,0)<2> E3(6,0)<1;1,0>\n"
      "mov (M1_NM, 16) PHI(7,1)<2> E3(7,0)<1;1,0>\n"
      "lsc_store.slm (M1_NM, 1) flat[%12]:a32 "
      "FVAL:d32x16t\n"
      "lsc_store.slm (M1_NM, 1) flat[%11+512]:a32 "
      "PHI:d64x64t\n"
      // 5. Issue lsc_fence.slm before the sum-tree
      // reduction to overlap fence latency with ALU.
      "lsc_fence.slm.none.group\n"
      "add (M1_NM, 32) A0(0,0)<1> E0(0,0)<1;1,0> "
      "E0(2,0)<1;1,0>\n"
      "add (M1_NM, 32) A1(0,0)<1> E1(0,0)<1;1,0> "
      "E1(2,0)<1;1,0>\n"
      "add (M1_NM, 32) A2(0,0)<1> E2(0,0)<1;1,0> "
      "E2(2,0)<1;1,0>\n"
      "add (M1_NM, 32) A3(0,0)<1> E3(0,0)<1;1,0> "
      "E3(2,0)<1;1,0>\n"
      "add (M1_NM, 32) A0(0,0)<1> A0(0,0)<1;1,0> "
      "E0(4,0)<1;1,0>\n"
      "add (M1_NM, 32) A1(0,0)<1> A1(0,0)<1;1,0> "
      "E1(4,0)<1;1,0>\n"
      "add (M1_NM, 32) A2(0,0)<1> A2(0,0)<1;1,0> "
      "E2(4,0)<1;1,0>\n"
      "add (M1_NM, 32) A3(0,0)<1> A3(0,0)<1;1,0> "
      "E3(4,0)<1;1,0>\n"
      "add (M1_NM, 32) A0(0,0)<1> A0(0,0)<1;1,0> "
      "E0(6,0)<1;1,0>\n"
      "add (M1_NM, 32) A1(0,0)<1> A1(0,0)<1;1,0> "
      "E1(6,0)<1;1,0>\n"
      "add (M1_NM, 32) A2(0,0)<1> A2(0,0)<1;1,0> "
      "E2(6,0)<1;1,0>\n"
      "add (M1_NM, 32) A3(0,0)<1> A3(0,0)<1;1,0> "
      "E3(6,0)<1;1,0>\n"
      "add (M1_NM, 32) A0(0,0)<1> A0(0,0)<1;1,0> "
      "A1(0,0)<1;1,0>\n"
      "add (M1_NM, 32) A2(0,0)<1> A2(0,0)<1;1,0> "
      "A3(0,0)<1;1,0>\n"
      "add (M1_NM, 32) A0(0,0)<1> A0(0,0)<1;1,0> "
      "A2(0,0)<1;1,0>\n"
      "add (M1_NM, 16) A0(0,0)<1> A0(0,0)<1;1,0> "
      "A0(1,0)<1;1,0>\n"
      "mad (M1_NM, 16) LSUM(0,0)<1> LSUM(0,0)<1;1,0> "
      "FVAL(0,0)<1;1,0> "
      "A0(0,0)<1;1,0>\n"
      "}\n"
      : "+rw"(m_ref), "+rw"(m_true), "+rw"(l_sum)
      : "rw"(s0), "rw"(s1), "rw"(s2), "rw"(s3), "rw"(sm_s), "rw"(tau_over_sm),
        "rw"(neg_sm), "rw"(neg_big), "rw"(p_off), "rw"(f_off), "rw"(ff_off)
      : "memory");
#else
  (void)s0;
  (void)s1;
  (void)s2;
  (void)s3;
  (void)mask_reg;
  (void)m_ref;
  (void)m_true;
  (void)l_sum;
  (void)sm_s;
  (void)tau_over_sm;
  (void)neg_sm;
  (void)neg_big;
  (void)p_off;
  (void)f_off;
  (void)ff_off;
#endif
}

} // namespace detail
} // namespace common
} // namespace FLASH_NAMESPACE
