/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include "../../namespace_config.h"

#include <cute/tensor.hpp>
#include <cutlass/bfloat16.h>
#include <cutlass/float8.h>
#include <sycl/sycl.hpp>

namespace FLASH_NAMESPACE {

// MXFP4 dequant: fold the hf -> f widening into a mixed-mode hf * f mul.
#ifndef SPARSE_MLA_MXFP4_MIXED_MUL
#define SPARSE_MLA_MXFP4_MIXED_MUL 1
#endif

// One lane's 16 contiguous e4m3 values as loaded by a d32x4 message, and the
// 16 bf16 results laid out as the matching d64x4 store payload.
using Fp8x16Lane = cute::intel::vector_t<uint32_t, 4>;
using Bf16x16Lane = cute::intel::vector_t<uint64_t, 4>;

struct Bf16x32Lane {
  Bf16x16Lane lo;
  Bf16x16Lane hi;
};

// Scratch store with the same write-back policy as sparse_mla_scratch_store_wb;
// d64x4 matches Bf16x16Lane's register layout.
CUTLASS_DEVICE void scratch_store_x16_wb(void* dst, const Bf16x16Lane& value) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
  asm volatile("{\n"
               "lsc_store.ugm.wb.wb.uc (M1, 16) flat[%1]:a64 %0:d64x4 \n"
               "}\n" ::"rw"(value),
               "rw"(reinterpret_cast<uintptr_t>(dst)));
#else
  *reinterpret_cast<Bf16x16Lane*>(dst) = value;
#endif
}

// Dequantizes each lane's 16 e4m3 values, scaled by that lane's `scale`.
//
// A d32x4 load leaves dword k of every lane in GRF k, and each dword holds one
// lane's four consecutive values. Converting those GRFs in order therefore
// yields bf16 qword k of every lane: exactly the d64x4 store layout, so no
// byte transpose or bf16 repacking moves are needed (about 2x fewer ALU
// instructions than converting per-element uchar4/ushort4 vectors).
//
// CRI has no direct hf8->bf16 conversion; hf8->hf->f is the shortest legal
// chain to fp32. The fp32 -> bf16 step rounds to nearest even, or with
// TIES_AWAY to nearest, ties away from zero (bits + 0x8000, then the high
// word), which is cheaper. With EXACT_SCALE (power-of-two scales) every
// product is exact in bf16, so the result is copied from the fp32 high word.
template <bool EXACT_SCALE, bool TIES_AWAY = false>
CUTLASS_DEVICE Bf16x16Lane fp8x16_scaled_to_bf16(Fp8x16Lane raw, float scale) {
  Bf16x16Lane out;
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET) &&             \
    defined(SYCL_TARGET_INTEL_GPU_CRI)
  // Each SIMD32 mul covers 8 lanes x 4 values; S_F<1;4,0> repeats each lane's
  // scale over its 4 values.
#define FP8X16_CVT_HEAD                                                        \
  ".decl IN_B v_type=G type=B num_elts=256 alias=<%1,0>\n"                     \
  ".decl S_F v_type=G type=F num_elts=16 alias=<%2,0>\n"                       \
  ".decl T_HF v_type=G type=HF num_elts=256 align=32\n"                        \
  ".decl T_F v_type=G type=F num_elts=256 align=32\n"                          \
  "fcvt (M1_NM, 32) T_HF(0,0)<1> IN_B(0,0)<1;1,0>\n"                           \
  "fcvt (M1_NM, 32) T_HF(1,0)<1> IN_B(0,32)<1;1,0>\n"                          \
  "fcvt (M1_NM, 32) T_HF(2,0)<1> IN_B(1,0)<1;1,0>\n"                           \
  "fcvt (M1_NM, 32) T_HF(3,0)<1> IN_B(1,32)<1;1,0>\n"                          \
  "fcvt (M1_NM, 32) T_HF(4,0)<1> IN_B(2,0)<1;1,0>\n"                           \
  "fcvt (M1_NM, 32) T_HF(5,0)<1> IN_B(2,32)<1;1,0>\n"                          \
  "fcvt (M1_NM, 32) T_HF(6,0)<1> IN_B(3,0)<1;1,0>\n"                           \
  "fcvt (M1_NM, 32) T_HF(7,0)<1> IN_B(3,32)<1;1,0>\n"                          \
  "mov (M1_NM, 32) T_F(0,0)<1> T_HF(0,0)<1;1,0>\n"                             \
  "mov (M1_NM, 32) T_F(2,0)<1> T_HF(1,0)<1;1,0>\n"                             \
  "mov (M1_NM, 32) T_F(4,0)<1> T_HF(2,0)<1;1,0>\n"                             \
  "mov (M1_NM, 32) T_F(6,0)<1> T_HF(3,0)<1;1,0>\n"                             \
  "mov (M1_NM, 32) T_F(8,0)<1> T_HF(4,0)<1;1,0>\n"                             \
  "mov (M1_NM, 32) T_F(10,0)<1> T_HF(5,0)<1;1,0>\n"                            \
  "mov (M1_NM, 32) T_F(12,0)<1> T_HF(6,0)<1;1,0>\n"                            \
  "mov (M1_NM, 32) T_F(14,0)<1> T_HF(7,0)<1;1,0>\n"                            \
  "mul (M1_NM, 32) T_F(0,0)<1> T_F(0,0)<1;1,0> S_F(0,0)<1;4,0>\n"              \
  "mul (M1_NM, 32) T_F(2,0)<1> T_F(2,0)<1;1,0> S_F(0,8)<1;4,0>\n"              \
  "mul (M1_NM, 32) T_F(4,0)<1> T_F(4,0)<1;1,0> S_F(0,0)<1;4,0>\n"              \
  "mul (M1_NM, 32) T_F(6,0)<1> T_F(6,0)<1;1,0> S_F(0,8)<1;4,0>\n"              \
  "mul (M1_NM, 32) T_F(8,0)<1> T_F(8,0)<1;1,0> S_F(0,0)<1;4,0>\n"              \
  "mul (M1_NM, 32) T_F(10,0)<1> T_F(10,0)<1;1,0> S_F(0,8)<1;4,0>\n"            \
  "mul (M1_NM, 32) T_F(12,0)<1> T_F(12,0)<1;1,0> S_F(0,0)<1;4,0>\n"            \
  "mul (M1_NM, 32) T_F(14,0)<1> T_F(14,0)<1;1,0> S_F(0,8)<1;4,0>\n"
  if constexpr (EXACT_SCALE) {
    asm("{\n" FP8X16_CVT_HEAD
        ".decl OUT_UW v_type=G type=UW num_elts=256 alias=<%0,0>\n"
        ".decl T_UW v_type=G type=UW num_elts=512 alias=<T_F,0>\n"
        "mov (M1_NM, 32) OUT_UW(0,0)<1> T_UW(0,1)<2;1,0>\n"
        "mov (M1_NM, 32) OUT_UW(1,0)<1> T_UW(2,1)<2;1,0>\n"
        "mov (M1_NM, 32) OUT_UW(2,0)<1> T_UW(4,1)<2;1,0>\n"
        "mov (M1_NM, 32) OUT_UW(3,0)<1> T_UW(6,1)<2;1,0>\n"
        "mov (M1_NM, 32) OUT_UW(4,0)<1> T_UW(8,1)<2;1,0>\n"
        "mov (M1_NM, 32) OUT_UW(5,0)<1> T_UW(10,1)<2;1,0>\n"
        "mov (M1_NM, 32) OUT_UW(6,0)<1> T_UW(12,1)<2;1,0>\n"
        "mov (M1_NM, 32) OUT_UW(7,0)<1> T_UW(14,1)<2;1,0>\n"
        "}\n"
        : "=rw"(out)
        : "rw"(raw), "rw"(scale));
  } else if constexpr (TIES_AWAY) {
    asm("{\n" FP8X16_CVT_HEAD
        ".decl OUT_UW v_type=G type=UW num_elts=256 alias=<%0,0>\n"
        ".decl T_UW v_type=G type=UW num_elts=512 alias=<T_F,0>\n"
        ".decl T_UD v_type=G type=UD num_elts=256 alias=<T_F,0>\n"
        "add (M1_NM, 32) T_UD(0,0)<1> T_UD(0,0)<1;1,0> 0x8000:ud\n"
        "add (M1_NM, 32) T_UD(2,0)<1> T_UD(2,0)<1;1,0> 0x8000:ud\n"
        "add (M1_NM, 32) T_UD(4,0)<1> T_UD(4,0)<1;1,0> 0x8000:ud\n"
        "add (M1_NM, 32) T_UD(6,0)<1> T_UD(6,0)<1;1,0> 0x8000:ud\n"
        "add (M1_NM, 32) T_UD(8,0)<1> T_UD(8,0)<1;1,0> 0x8000:ud\n"
        "add (M1_NM, 32) T_UD(10,0)<1> T_UD(10,0)<1;1,0> 0x8000:ud\n"
        "add (M1_NM, 32) T_UD(12,0)<1> T_UD(12,0)<1;1,0> 0x8000:ud\n"
        "add (M1_NM, 32) T_UD(14,0)<1> T_UD(14,0)<1;1,0> 0x8000:ud\n"
        "mov (M1_NM, 32) OUT_UW(0,0)<1> T_UW(0,1)<2;1,0>\n"
        "mov (M1_NM, 32) OUT_UW(1,0)<1> T_UW(2,1)<2;1,0>\n"
        "mov (M1_NM, 32) OUT_UW(2,0)<1> T_UW(4,1)<2;1,0>\n"
        "mov (M1_NM, 32) OUT_UW(3,0)<1> T_UW(6,1)<2;1,0>\n"
        "mov (M1_NM, 32) OUT_UW(4,0)<1> T_UW(8,1)<2;1,0>\n"
        "mov (M1_NM, 32) OUT_UW(5,0)<1> T_UW(10,1)<2;1,0>\n"
        "mov (M1_NM, 32) OUT_UW(6,0)<1> T_UW(12,1)<2;1,0>\n"
        "mov (M1_NM, 32) OUT_UW(7,0)<1> T_UW(14,1)<2;1,0>\n"
        "}\n"
        : "=rw"(out)
        : "rw"(raw), "rw"(scale));
  } else {
    asm("{\n" FP8X16_CVT_HEAD
        ".decl OUT_BF v_type=G type=BF num_elts=256 alias=<%0,0>\n"
        "mov (M1_NM, 32) OUT_BF(0,0)<1> T_F(0,0)<1;1,0>\n"
        "mov (M1_NM, 32) OUT_BF(1,0)<1> T_F(2,0)<1;1,0>\n"
        "mov (M1_NM, 32) OUT_BF(2,0)<1> T_F(4,0)<1;1,0>\n"
        "mov (M1_NM, 32) OUT_BF(3,0)<1> T_F(6,0)<1;1,0>\n"
        "mov (M1_NM, 32) OUT_BF(4,0)<1> T_F(8,0)<1;1,0>\n"
        "mov (M1_NM, 32) OUT_BF(5,0)<1> T_F(10,0)<1;1,0>\n"
        "mov (M1_NM, 32) OUT_BF(6,0)<1> T_F(12,0)<1;1,0>\n"
        "mov (M1_NM, 32) OUT_BF(7,0)<1> T_F(14,0)<1;1,0>\n"
        "}\n"
        : "=rw"(out)
        : "rw"(raw), "rw"(scale));
  }
#undef FP8X16_CVT_HEAD
#else
  CUTE_UNROLL
  for (int k = 0; k < 4; ++k) {
    uint64_t packed = 0;
    CUTE_UNROLL
    for (int i = 0; i < 4; ++i) {
      const auto v = cutlass::float_e4m3_t::bitcast(
          static_cast<uint8_t>(raw[k] >> (8 * i)));
      const uint16_t bits =
          cutlass::bfloat16_t(static_cast<float>(v) * scale).storage;
      packed |= static_cast<uint64_t>(bits) << (16 * i);
    }
    out[k] = packed;
  }
#endif
  return out;
}

// Block-layout staging of one MX row. A per-lane d32x4 / d8u32 gather or
// d64x4 scatter is 16 memory accesses per message; the row is contiguous, so
// one single-address block message moves the same bytes. Cache rows are read
// once per call, so their loads use the L1 streaming policy.

// 256 contiguous bytes at `src` in natural order (GRF k = bytes 64k..64k+63).
CUTLASS_DEVICE Fp8x16Lane fp8_block_load_256(const uint8_t* src) {
  Fp8x16Lane out{};
#if defined(__SYCL_DEVICE_ONLY__)
  // Plain "rw" address: see ws_store_u16x8 in flash_kda_kernels_xe3.hpp.
  asm volatile("lsc_load.ugm.st.ca.uc (M1_NM, 1) %0:d32x64t flat[%1]:a64"
               : "=rw"(out)
               : "rw"(reinterpret_cast<uint64_t>(src)));
#else
  // Host builds only need this to compile.
  (void)src;
#endif
  return out;
}

// The row's 16 UE8M0 scale bytes, in dword lanes 0..3 of the result.
CUTLASS_DEVICE uint32_t fp8_block_load_scales(const uint8_t* src) {
  uint32_t out = 0u;
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("lsc_load.ugm.st.ca.uc (M1_NM, 1) %0:d32x4t flat[%1]:a64"
               : "=rw"(out)
               : "rw"(reinterpret_cast<uint64_t>(src)));
#else
  out = *reinterpret_cast<const uint32_t*>(src);
#endif
  return out;
}

// One MXFP8 row at base + off: its two 256 B halves (as fp8_block_load_256)
// and its 16 scale bytes (as fp8_block_load_scales) from one address register.
// off is unsigned: any offset below 4 GiB.
CUTLASS_DEVICE void fp8_block_load_mxfp8_row(const uint8_t* base, uint32_t off,
                                             Fp8x16Lane& lo, Fp8x16Lane& hi,
                                             uint32_t& scales) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile(
      "{\n"
      ".decl ROW_ADDR v_type=G type=uq num_elts=1 align=wordx32\n"
      ".decl ROW_OFF v_type=G type=ud num_elts=1 alias=<%4,0>\n"
      "add (M1_NM, 1) ROW_ADDR(0,0)<1> %3(0,0)<0;1,0> ROW_OFF(0,0)<0;1,0>\n"
      "lsc_load.ugm.st.ca.uc (M1_NM, 1) %0:d32x64t flat[ROW_ADDR]:a64\n"
      "lsc_load.ugm.st.ca.uc (M1_NM, 1) %1:d32x64t flat[ROW_ADDR+0x100]:a64\n"
      "lsc_load.ugm.st.ca.uc (M1_NM, 1) %2:d32x4t flat[ROW_ADDR+0x200]:a64\n"
      "}\n"
      : "=rw"(lo), "=rw"(hi), "=rw"(scales)
      : "rw.u"(reinterpret_cast<uint64_t>(base)), "rw.u"(off));
#else
  (void)base, (void)off, (void)lo, (void)hi, (void)scales;
#endif
}
// One MXFP4 row: 256 data bytes at base + off, 16 scale bytes at
// base + scale_off.
CUTLASS_DEVICE void fp8_block_load_mxfp4_row(const uint8_t* base, uint32_t off,
                                             uint32_t scale_off,
                                             Fp8x16Lane& data,
                                             uint32_t& scales) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile(
      "{\n"
      ".decl ROW_ADDR v_type=G type=uq num_elts=1 align=wordx32\n"
      ".decl SCALE_ADDR v_type=G type=uq num_elts=1 align=wordx32\n"
      ".decl ROW_OFF v_type=G type=ud num_elts=1 alias=<%3,0>\n"
      ".decl SCALE_OFF v_type=G type=ud num_elts=1 alias=<%4,0>\n"
      "add (M1_NM, 1) ROW_ADDR(0,0)<1> %2(0,0)<0;1,0> ROW_OFF(0,0)<0;1,0>\n"
      "add (M1_NM, 1) SCALE_ADDR(0,0)<1> %2(0,0)<0;1,0> "
      "SCALE_OFF(0,0)<0;1,0>\n"
      "lsc_load.ugm.st.ca.uc (M1_NM, 1) %0:d32x64t flat[ROW_ADDR]:a64\n"
      "lsc_load.ugm.st.ca.uc (M1_NM, 1) %1:d32x4t flat[SCALE_ADDR]:a64\n"
      "}\n"
      : "=rw"(data), "=rw"(scales)
      : "rw.u"(reinterpret_cast<uint64_t>(base)), "rw.u"(off),
        "rw.u"(scale_off));
#else
  (void)base, (void)off, (void)scale_off, (void)data, (void)scales;
#endif
}

// 512 contiguous bytes (256 bf16) to `dst`, scratch write-back policy.
CUTLASS_DEVICE void scratch_store_block_512_wb(void* dst,
                                               const Bf16x16Lane& value) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("lsc_store.ugm.wb.wb.uc (M1_NM, 1) flat[%0]:a64 %1:d64x64t"
               :
               : "rw"(reinterpret_cast<uint64_t>(dst)), "rw"(value));
#else
  *reinterpret_cast<Bf16x16Lane*>(dst) = value;
#endif
}

// One E2M1 code times a power-of-two scale, as bf16 bits. The magnitude is
// built directly as fp32 bits (0, 0.5, 1, 1.5, 2, 3, 4, 6): codes >= 2 map
// linearly onto exponent/mantissa, code 1 is 0.5, code 0 is zero. The product
// with a UE8M0 scale only shifts the exponent, so the high fp32 word is the
// exact bf16 result. Pure 32-bit ALU: no generic sub-byte conversion and no
// emulated 64-bit shifts.
CUTLASS_DEVICE uint32_t e2m1_scaled_to_bf16_bits(uint32_t code, float scale) {
  const uint32_t m = code & 7u;
  const uint32_t mag = m >= 2u ? (m << 22) + (126u << 23)
                               : (m == 1u ? (126u << 23) : 0u);
  const float v = sycl::bit_cast<float>(mag) * scale;
  return (sycl::bit_cast<uint32_t>(v) >> 16) | ((code & 8u) << 12);
}

// Dequantize one standard MXFP4 group per lane: 16 packed bytes hold 32
// adjacent E2M1 values (even value in the low nibble) sharing the UE8M0 scale
// `scale_e8m0`. Packed byte p holds values 2p/2p+1, which form bf16 dword p of
// the output, so bytes 0..7 fill `lo` and bytes 8..15 fill `hi`. Each half
// drains with one d64x4 scratch store.
CUTLASS_DEVICE Bf16x32Lane mxfp4x32_scaled_to_bf16(Fp8x16Lane raw,
                                                    uint32_t scale_e8m0) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET) &&             \
    defined(SYCL_TARGET_INTEL_GPU_CRI)
  // cute's Xe_Reorder<e2m1, half> nibble trick: shift a nibble to the top of a
  // word, asr 3 and mask 0x8E00. That leaves sign at bit 15 and e1e0m0 at bits
  // 11..9: an fp16 equal to the E2M1 value times 2^-14 (code 1 is the fp16
  // denormal 2^-15). CRI has no bf16 ALU (bf16 operands are lowered to
  // f-conversions plus repacking), so all arithmetic stays in hf/f:
  // hf -> f (native), one mul by 2^14 * scale = 2^(e8m0 - 113), and the bf16 is
  // the high f word, exact because the product has at most 2 significant bits.
  // The factor's exponent field is e8m0 + 14, clamped to stay finite.
  const float factor = sycl::bit_cast<float>(
      sycl::min(scale_e8m0 + 14u, 254u) << 23);
  const uint32_t shifts = 0x0008000C;  // word 2i: byte << 12, 2i+1: << 8
  Bf16x16Lane lo, hi;
  // First regroup the d32x4 payload (GRF k = dword k of all lanes) so that
  // word G of every lane is contiguous: X word 16G + lane. Byte run 16g..16g+15
  // of X then expands into output GRF g (qword g/2 for lanes 8*(g%2)..+7) with
  // one SIMD32 shl, exactly the d64x4 store layout of lo (g<8) / hi (g>=8).
#define MXFP4_SHL(P, g, r, c)                                                  \
  "shl (M1_NM, 32) " P "_UW(" #g ",0)<1> X_UB(" #r "," #c ")<1;2,0> "           \
  "SH(0,0)<0;2,1>\n"                                                           \
  "asr (M1_NM, 32) " P "_W(" #g ",0)<1> " P "_W(" #g ",0)<1;1,0> 3:uw\n"
#define MXFP4_AND(P, r)                                                        \
  "and (M1_NM, 32) " P "_UD(" #r ",0)<1> " P "_UD(" #r ",0)<1;1,0> "            \
  "0x8E008E00:ud\n"
  // Output GRF g holds lanes 8*(g%2)..+7, 4 values each; it widens into
  // T_F GRFs t = 2g, 2g+1 and its bf16 result is their high words.
  // With SPARSE_MLA_MXFP4_MIXED_MUL the hf -> f widening is folded into a
  // mixed-mode mul (hf * f -> f, computed exactly in fp32); the finalizer
  // re-inserts the conversion if the platform cannot encode it.
#if SPARSE_MLA_MXFP4_MIXED_MUL
#define MXFP4_CVT(P, g, t, s)                                                  \
  "mul (M1_NM, 32) T_F(" #t ",0)<1> " P "_HF(" #g ",0)<1;1,0> "                \
  "S_F(0," #s ")<1;4,0>\n"                                                     \
  "mov (M1_NM, 32) " P "_UW(" #g ",0)<1> T_UW(" #t ",1)<2;1,0>\n"
#else
#define MXFP4_CVT(P, g, t, s)                                                  \
  "mov (M1_NM, 32) T_F(" #t ",0)<1> " P "_HF(" #g ",0)<1;1,0>\n"               \
  "mul (M1_NM, 32) T_F(" #t ",0)<1> T_F(" #t ",0)<1;1,0> "                     \
  "S_F(0," #s ")<1;4,0>\n"                                                     \
  "mov (M1_NM, 32) " P "_UW(" #g ",0)<1> T_UW(" #t ",1)<2;1,0>\n"
#endif
#define MXFP4_HALF(P, r0, r1)                                                  \
  MXFP4_SHL(P, 0, r0, 0) MXFP4_SHL(P, 1, r0, 16) MXFP4_SHL(P, 2, r0, 32)       \
  MXFP4_SHL(P, 3, r0, 48) MXFP4_SHL(P, 4, r1, 0) MXFP4_SHL(P, 5, r1, 16)       \
  MXFP4_SHL(P, 6, r1, 32) MXFP4_SHL(P, 7, r1, 48)                              \
  MXFP4_AND(P, 0) MXFP4_AND(P, 2) MXFP4_AND(P, 4) MXFP4_AND(P, 6)              \
  MXFP4_CVT(P, 0, 0, 0) MXFP4_CVT(P, 1, 2, 8) MXFP4_CVT(P, 2, 4, 0)            \
  MXFP4_CVT(P, 3, 6, 8) MXFP4_CVT(P, 4, 8, 0) MXFP4_CVT(P, 5, 10, 8)           \
  MXFP4_CVT(P, 6, 12, 0) MXFP4_CVT(P, 7, 14, 8)
  asm("{\n"
      ".decl LO_UW v_type=G type=UW num_elts=256 alias=<%0,0>\n"
      ".decl LO_W v_type=G type=W num_elts=256 alias=<%0,0>\n"
      ".decl LO_UD v_type=G type=UD num_elts=128 alias=<%0,0>\n"
      ".decl LO_HF v_type=G type=HF num_elts=256 alias=<%0,0>\n"
      ".decl HI_UW v_type=G type=UW num_elts=256 alias=<%1,0>\n"
      ".decl HI_W v_type=G type=W num_elts=256 alias=<%1,0>\n"
      ".decl HI_UD v_type=G type=UD num_elts=128 alias=<%1,0>\n"
      ".decl HI_HF v_type=G type=HF num_elts=256 alias=<%1,0>\n"
      ".decl IN_UW v_type=G type=UW num_elts=128 alias=<%2,0>\n"
      ".decl S_F v_type=G type=F num_elts=16 alias=<%3,0>\n"
      ".decl SH v_type=G type=UW num_elts=2 alias=<%4,0>\n"
      ".decl X_UW v_type=G type=UW num_elts=128 align=32\n"
      ".decl X_UB v_type=G type=UB num_elts=256 alias=<X_UW,0>\n"
      ".decl T_F v_type=G type=F num_elts=256 align=32\n"
      ".decl T_UW v_type=G type=UW num_elts=512 alias=<T_F,0>\n"
      "mov (M1_NM, 16) X_UW(0,0)<1> IN_UW(0,0)<2;1,0>\n"
      "mov (M1_NM, 16) X_UW(0,16)<1> IN_UW(0,1)<2;1,0>\n"
      "mov (M1_NM, 16) X_UW(1,0)<1> IN_UW(1,0)<2;1,0>\n"
      "mov (M1_NM, 16) X_UW(1,16)<1> IN_UW(1,1)<2;1,0>\n"
      "mov (M1_NM, 16) X_UW(2,0)<1> IN_UW(2,0)<2;1,0>\n"
      "mov (M1_NM, 16) X_UW(2,16)<1> IN_UW(2,1)<2;1,0>\n"
      "mov (M1_NM, 16) X_UW(3,0)<1> IN_UW(3,0)<2;1,0>\n"
      "mov (M1_NM, 16) X_UW(3,16)<1> IN_UW(3,1)<2;1,0>\n"
      MXFP4_HALF("LO", 0, 1)
      MXFP4_HALF("HI", 2, 3)
      "}\n"
      : "=rw"(lo), "=rw"(hi)
      : "rw"(raw), "rw"(factor), "rw.u"(shifts));
#undef MXFP4_SHL
#undef MXFP4_AND
#undef MXFP4_CVT
#undef MXFP4_HALF
  return Bf16x32Lane{lo, hi};
#else
  const float scale = sycl::bit_cast<float>(scale_e8m0 << 23);
  cute::intel::vector_t<uint32_t, 8> lo, hi;
  CUTE_UNROLL
  for (int p = 0; p < 16; ++p) {
    const uint32_t byte = (raw[p / 4] >> (8 * (p % 4))) & 0xffu;
    const uint32_t dword = e2m1_scaled_to_bf16_bits(byte, scale) |
                           (e2m1_scaled_to_bf16_bits(byte >> 4, scale) << 16);
    if (p < 8) {
      lo[p] = dword;
    } else {
      hi[p - 8] = dword;
    }
  }
  return Bf16x32Lane{sycl::bit_cast<Bf16x16Lane>(lo),
                     sycl::bit_cast<Bf16x16Lane>(hi)};
#endif
}

// Matrix-engine dequantization of block-layout MX rows. A bdpas whose per-lane
// operand is a one-hot 1.0 copies one element of every broadcast row per lane,
// multiplied by that row's UE8M0 block scale, and writes it as bf16:
//   dst[row r][lane l] = src2[row r][element sel(l)] * 2^(scale(r) - 127)
// The raw MX row is the broadcast operand as stored (a row = 32 B = one MXFP8
// scale group or two MXFP4 scale groups) and its scale bytes are the row-scale
// operand, so one instruction replaces the per-value conversion chain. The
// result is exact: a single non-zero product per dot. A NaN code makes its
// whole 16-element destination row NaN.
//
// Selector blocks (16 registers per thread, built once): register 15 is all
// 0x7F (scale 2^0 for the selector operand). MXFP8: registers 4..7 hold 1.0
// (0x38) at byte l of lane l, so <block + 4 registers> selects elements 0..15
// and <block> elements 16..31. MXFP4: registers 6..7 hold 1.0 (code 2) at
// nibble l of lane l, so <block + (6 - 2q) registers> selects elements
// 16q..16q+15.
using MxSelBlock = cute::intel::vector_t<uint32_t, 16>;

#define MX_SEL_ZERO(g) "mov (M1_NM, 16) SEL(" #g ",0)<1> 0x0:ud\n"
#define MX_SEL_SET(g, l, v) "mov (M1_NM, 1) SEL(" #g "," #l ")<1> " #v ":ud\n"
#define MX_SEL_COMMON                                                          \
  ".decl SEL v_type=G type=UD num_elts=256 alias=<%0,0>\n"                     \
  MX_SEL_ZERO(0) MX_SEL_ZERO(1) MX_SEL_ZERO(2) MX_SEL_ZERO(3) MX_SEL_ZERO(4)   \
  MX_SEL_ZERO(5) MX_SEL_ZERO(6) MX_SEL_ZERO(7) MX_SEL_ZERO(8) MX_SEL_ZERO(9)   \
  MX_SEL_ZERO(10) MX_SEL_ZERO(11) MX_SEL_ZERO(12) MX_SEL_ZERO(13)              \
  MX_SEL_ZERO(14) "mov (M1_NM, 16) SEL(15,0)<1> 0x7F7F7F7F:ud\n"

CUTLASS_DEVICE MxSelBlock mxfp8_bdpas_selectors() {
  MxSelBlock sel{};
#if defined(__SYCL_DEVICE_ONLY__)
  asm("{\n"
      MX_SEL_COMMON
      MX_SEL_SET(4, 0, 0x38) MX_SEL_SET(4, 1, 0x3800)
      MX_SEL_SET(4, 2, 0x380000) MX_SEL_SET(4, 3, 0x38000000)
      MX_SEL_SET(5, 4, 0x38) MX_SEL_SET(5, 5, 0x3800)
      MX_SEL_SET(5, 6, 0x380000) MX_SEL_SET(5, 7, 0x38000000)
      MX_SEL_SET(6, 8, 0x38) MX_SEL_SET(6, 9, 0x3800)
      MX_SEL_SET(6, 10, 0x380000) MX_SEL_SET(6, 11, 0x38000000)
      MX_SEL_SET(7, 12, 0x38) MX_SEL_SET(7, 13, 0x3800)
      MX_SEL_SET(7, 14, 0x380000) MX_SEL_SET(7, 15, 0x38000000)
      "}\n"
      : "=rw"(sel));
#endif
  return sel;
}

CUTLASS_DEVICE MxSelBlock mxfp4_bdpas_selectors() {
  MxSelBlock sel{};
#if defined(__SYCL_DEVICE_ONLY__)
  asm("{\n"
      MX_SEL_COMMON
      MX_SEL_SET(6, 0, 0x2) MX_SEL_SET(6, 1, 0x20)
      MX_SEL_SET(6, 2, 0x200) MX_SEL_SET(6, 3, 0x2000)
      MX_SEL_SET(6, 4, 0x20000) MX_SEL_SET(6, 5, 0x200000)
      MX_SEL_SET(6, 6, 0x2000000) MX_SEL_SET(6, 7, 0x20000000)
      MX_SEL_SET(7, 8, 0x2) MX_SEL_SET(7, 9, 0x20)
      MX_SEL_SET(7, 10, 0x200) MX_SEL_SET(7, 11, 0x2000)
      MX_SEL_SET(7, 12, 0x20000) MX_SEL_SET(7, 13, 0x200000)
      MX_SEL_SET(7, 14, 0x2000000) MX_SEL_SET(7, 15, 0x20000000)
      "}\n"
      : "=rw"(sel));
#endif
  return sel;
}
#undef MX_SEL_ZERO
#undef MX_SEL_SET
#undef MX_SEL_COMMON

// Output register g = [A row | B row] taken at (register, word offset).
#define MX_UNSHUF(DST, g, A, B, reg, off)                                      \
  "mov (M1_NM, 16) " DST "(" #g ",0)<1> " A "(" #reg "," #off ")<1;1,0>\n"     \
  "mov (M1_NM, 16) " DST "(" #g ",16)<1> " B "(" #reg "," #off ")<1;1,0>\n"

// 256 e4m3 values in natural order (fp8_block_load_256; 8 scale groups, scale
// bytes SCALE0..SCALE0+7 of `scales` from fp8_block_load_scales) to 256 bf16
// in natural order. Two bdpas give elements 0..15 and 16..31 of every group;
// 16 half-register moves put them back in order.
template <int SCALE0>
CUTLASS_DEVICE Bf16x16Lane fp8_block_256_bdpas_to_bf16(Fp8x16Lane raw,
                                                        uint32_t scales,
                                                        const MxSelBlock& sel) {
  static_assert(SCALE0 == 0 || SCALE0 == 8, "two halves of a 512-value row");
  Bf16x16Lane out;
#if defined(__SYCL_DEVICE_ONLY__)
#define FP8_BDPAS_CVT(SB_OFF)                                                  \
  "{\n"                                                                        \
  ".decl RAW_UD v_type=G type=UD num_elts=64 alias=<%1,0>\n"                   \
  ".decl SC_UB v_type=G type=UB num_elts=8 alias=<%2," SB_OFF ">\n"            \
  ".decl SEL_LO v_type=G type=UD num_elts=128 alias=<%3,256>\n"                \
  ".decl SEL_HI v_type=G type=UD num_elts=128 alias=<%3,0>\n"                  \
  ".decl ONE_UB v_type=G type=UB num_elts=16 alias=<%3,960>\n"                 \
  ".decl A_BF v_type=G type=bf num_elts=128 align=32\n"                        \
  ".decl B_BF v_type=G type=bf num_elts=128 align=32\n"                        \
  ".decl A_UW v_type=G type=UW num_elts=128 alias=<A_BF,0>\n"                  \
  ".decl B_UW v_type=G type=UW num_elts=128 alias=<B_BF,0>\n"                  \
  ".decl OUT_UW v_type=G type=UW num_elts=256 alias=<%0,0>\n"                  \
  "bdpas.hf8.hf8.8.8 (M1_NM, 16) A_BF.0 %%null.0 SEL_LO.0 RAW_UD.0 "           \
  "ONE_UB(0,0) SC_UB(0,0)\n"                                                   \
  "bdpas.hf8.hf8.8.8 (M1_NM, 16) B_BF.0 %%null.0 SEL_HI.0 RAW_UD.0 "           \
  "ONE_UB(0,0) SC_UB(0,0)\n"                                                   \
  MX_UNSHUF("OUT_UW", 0, "A_UW", "B_UW", 0, 0)                                 \
  MX_UNSHUF("OUT_UW", 1, "A_UW", "B_UW", 0, 16)                                \
  MX_UNSHUF("OUT_UW", 2, "A_UW", "B_UW", 1, 0)                                 \
  MX_UNSHUF("OUT_UW", 3, "A_UW", "B_UW", 1, 16)                                \
  MX_UNSHUF("OUT_UW", 4, "A_UW", "B_UW", 2, 0)                                 \
  MX_UNSHUF("OUT_UW", 5, "A_UW", "B_UW", 2, 16)                                \
  MX_UNSHUF("OUT_UW", 6, "A_UW", "B_UW", 3, 0)                                 \
  MX_UNSHUF("OUT_UW", 7, "A_UW", "B_UW", 3, 16)                                \
  "}\n"
  if constexpr (SCALE0 == 0) {
    asm(FP8_BDPAS_CVT("0") : "=rw"(out) : "rw"(raw), "rw"(scales), "rw"(sel));
  } else {
    asm(FP8_BDPAS_CVT("8") : "=rw"(out) : "rw"(raw), "rw"(scales), "rw"(sel));
  }
#undef FP8_BDPAS_CVT
#else
  // Host builds only need this to compile.
  (void)raw;
  (void)scales;
  (void)sel;
  out = Bf16x16Lane{};
#endif
  return out;
}

// One block-layout MXFP4 row (fp8_block_load_256: 256 B = 512 E2M1 values,
// even value in the low nibble; `scales` = its 16 UE8M0 bytes from
// fp8_block_load_scales) to 512 bf16 in natural order (lo = values 0..255).
// A 32 B broadcast row holds two scale groups: elements 0..31 take row-scale
// byte r, elements 32..63 byte 32 + r, so the scale bytes are de-interleaved
// into bytes 0..7 and 32..39. Four bdpas give elements 16q..16q+15 of every
// row; 32 half-register moves put them back in order.
CUTLASS_DEVICE Bf16x32Lane mxfp4_block_row_bdpas_to_bf16(Fp8x16Lane raw,
                                                          uint32_t scales,
                                                          const MxSelBlock& sel) {
  Bf16x16Lane lo, hi;
#if defined(__SYCL_DEVICE_ONLY__)
#define MXFP4_BDPAS(q, off)                                                    \
  "bdpas.e2m1.e2m1.8.8 (M1_NM, 16) D" #q "_BF.0 %%null.0 SEL" #q ".0 "         \
  "RAW_UD.0 ONE_UB(0,0) S4_UB(0,0)\n"
#define MXFP4_DECL(q, off)                                                     \
  ".decl SEL" #q " v_type=G type=UD num_elts=128 alias=<%4," #off ">\n"        \
  ".decl D" #q "_BF v_type=G type=bf num_elts=128 align=32\n"                  \
  ".decl D" #q "_UW v_type=G type=UW num_elts=128 alias=<D" #q "_BF,0>\n"
  asm("{\n"
      ".decl LO_UW v_type=G type=UW num_elts=256 alias=<%0,0>\n"
      ".decl HI_UW v_type=G type=UW num_elts=256 alias=<%1,0>\n"
      ".decl RAW_UD v_type=G type=UD num_elts=64 alias=<%2,0>\n"
      ".decl SC_UB v_type=G type=UB num_elts=16 alias=<%3,0>\n"
      ".decl ONE_UB v_type=G type=UB num_elts=64 alias=<%4,960>\n"
      ".decl S4_UB v_type=G type=UB num_elts=64 align=wordx32\n"
      MXFP4_DECL(0, 384) MXFP4_DECL(1, 256) MXFP4_DECL(2, 128) MXFP4_DECL(3, 0)
      "mov (M1_NM, 8) S4_UB(0,0)<1> SC_UB(0,0)<2;1,0>\n"
      "mov (M1_NM, 8) S4_UB(0,32)<1> SC_UB(0,1)<2;1,0>\n"
      MXFP4_BDPAS(0, 0) MXFP4_BDPAS(1, 0) MXFP4_BDPAS(2, 0) MXFP4_BDPAS(3, 0)
      MX_UNSHUF("LO_UW", 0, "D0_UW", "D1_UW", 0, 0)
      MX_UNSHUF("LO_UW", 1, "D2_UW", "D3_UW", 0, 0)
      MX_UNSHUF("LO_UW", 2, "D0_UW", "D1_UW", 0, 16)
      MX_UNSHUF("LO_UW", 3, "D2_UW", "D3_UW", 0, 16)
      MX_UNSHUF("LO_UW", 4, "D0_UW", "D1_UW", 1, 0)
      MX_UNSHUF("LO_UW", 5, "D2_UW", "D3_UW", 1, 0)
      MX_UNSHUF("LO_UW", 6, "D0_UW", "D1_UW", 1, 16)
      MX_UNSHUF("LO_UW", 7, "D2_UW", "D3_UW", 1, 16)
      MX_UNSHUF("HI_UW", 0, "D0_UW", "D1_UW", 2, 0)
      MX_UNSHUF("HI_UW", 1, "D2_UW", "D3_UW", 2, 0)
      MX_UNSHUF("HI_UW", 2, "D0_UW", "D1_UW", 2, 16)
      MX_UNSHUF("HI_UW", 3, "D2_UW", "D3_UW", 2, 16)
      MX_UNSHUF("HI_UW", 4, "D0_UW", "D1_UW", 3, 0)
      MX_UNSHUF("HI_UW", 5, "D2_UW", "D3_UW", 3, 0)
      MX_UNSHUF("HI_UW", 6, "D0_UW", "D1_UW", 3, 16)
      MX_UNSHUF("HI_UW", 7, "D2_UW", "D3_UW", 3, 16)
      "}\n"
      : "=rw"(lo), "=rw"(hi)
      : "rw"(raw), "rw"(scales), "rw"(sel));
#undef MXFP4_BDPAS
#undef MXFP4_DECL
#else
  // Host builds only need this to compile.
  (void)raw;
  (void)scales;
  (void)sel;
  lo = Bf16x16Lane{};
  hi = Bf16x16Lane{};
#endif
  return Bf16x32Lane{lo, hi};
}
#undef MX_UNSHUF

// Exact e4m3 -> fp16 for the same lane layout: one fcvt per 32 values.
CUTLASS_DEVICE Bf16x16Lane fp8x16_to_half(Fp8x16Lane raw) {
  Bf16x16Lane out;
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET) &&             \
    defined(SYCL_TARGET_INTEL_GPU_CRI)
  asm("{\n"
      ".decl IN_B v_type=G type=B num_elts=256 alias=<%1,0>\n"
      ".decl OUT_HF v_type=G type=HF num_elts=256 alias=<%0,0>\n"
      "fcvt (M1_NM, 32) OUT_HF(0,0)<1> IN_B(0,0)<1;1,0>\n"
      "fcvt (M1_NM, 32) OUT_HF(1,0)<1> IN_B(0,32)<1;1,0>\n"
      "fcvt (M1_NM, 32) OUT_HF(2,0)<1> IN_B(1,0)<1;1,0>\n"
      "fcvt (M1_NM, 32) OUT_HF(3,0)<1> IN_B(1,32)<1;1,0>\n"
      "fcvt (M1_NM, 32) OUT_HF(4,0)<1> IN_B(2,0)<1;1,0>\n"
      "fcvt (M1_NM, 32) OUT_HF(5,0)<1> IN_B(2,32)<1;1,0>\n"
      "fcvt (M1_NM, 32) OUT_HF(6,0)<1> IN_B(3,0)<1;1,0>\n"
      "fcvt (M1_NM, 32) OUT_HF(7,0)<1> IN_B(3,32)<1;1,0>\n"
      "}\n"
      : "=rw"(out)
      : "rw"(raw));
#else
  CUTE_UNROLL
  for (int k = 0; k < 4; ++k) {
    uint64_t packed = 0;
    CUTE_UNROLL
    for (int i = 0; i < 4; ++i) {
      const auto v = cutlass::float_e4m3_t::bitcast(
          static_cast<uint8_t>(raw[k] >> (8 * i)));
      const uint16_t bits = cutlass::half_t(static_cast<float>(v)).storage;
      packed |= static_cast<uint64_t>(bits) << (16 * i);
    }
    out[k] = packed;
  }
#endif
  return out;
}

// Eight bf16 values per lane -> fp16 (RoPE staging; exact within fp16 range).
CUTLASS_DEVICE Fp8x16Lane bf16x8_to_half(Fp8x16Lane raw) {
  Fp8x16Lane out;
  CUTE_UNROLL
  for (int k = 0; k < 4; ++k) {
    const float lo = sycl::bit_cast<float>(raw[k] << 16);
    const float hi = sycl::bit_cast<float>(raw[k] & 0xffff0000u);
    out[k] = uint32_t(cutlass::half_t(lo).storage)
        | (uint32_t(cutlass::half_t(hi).storage) << 16);
  }
  return out;
}

} // namespace FLASH_NAMESPACE
