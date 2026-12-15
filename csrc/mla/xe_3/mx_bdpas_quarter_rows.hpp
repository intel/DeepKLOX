/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include "fp8_lane_dequant.hpp"

// Matrix-engine dequantization of one block-layout MX row (512 values) that
// keeps the bdpas output order instead of re-ordering it in registers.
// A bdpas returns 16 values of each of 8 broadcast rows, so with 64-value rows
// r = 0..7 and element quarters q = 0..3 the four results are stored back to
// back: 16-value chunk 8q + r of the output holds values 64r + 16q .. + 15
// (lo = quarters 0 and 1, hi = quarters 2 and 3). Readers pair their operands
// by chunk.

namespace FLASH_NAMESPACE {

// MXFP4 row (fp8_block_load_256: 256 B, `scales` = fp8_block_load_scales).
// See mxfp4_block_row_bdpas_to_bf16 for the scale-byte layout.
CUTLASS_DEVICE Bf16x32Lane mxfp4_block_row_bdpas_to_quarters(
    Fp8x16Lane raw, uint32_t scales, const MxSelBlock& sel) {
  Bf16x16Lane lo, hi;
#if defined(__SYCL_DEVICE_ONLY__)
#define MXQ_BDPAS(q)                                                           \
  "bdpas.e2m1.e2m1.8.8 (M1_NM, 16) Q" #q "_BF.0 %%null.0 SEL" #q ".0 "         \
  "RAW_UD.0 ONE_UB(0,0) S4_UB(0,0)\n"
  asm("{\n"
      ".decl Q0_BF v_type=G type=bf num_elts=128 alias=<%0,0>\n"
      ".decl Q1_BF v_type=G type=bf num_elts=128 alias=<%0,256>\n"
      ".decl Q2_BF v_type=G type=bf num_elts=128 alias=<%1,0>\n"
      ".decl Q3_BF v_type=G type=bf num_elts=128 alias=<%1,256>\n"
      ".decl RAW_UD v_type=G type=UD num_elts=64 alias=<%2,0>\n"
      ".decl SC_UB v_type=G type=UB num_elts=16 alias=<%3,0>\n"
      ".decl SEL0 v_type=G type=UD num_elts=128 alias=<%4,384>\n"
      ".decl SEL1 v_type=G type=UD num_elts=128 alias=<%4,256>\n"
      ".decl SEL2 v_type=G type=UD num_elts=128 alias=<%4,128>\n"
      ".decl SEL3 v_type=G type=UD num_elts=128 alias=<%4,0>\n"
      ".decl ONE_UB v_type=G type=UB num_elts=64 alias=<%4,960>\n"
      ".decl S4_UB v_type=G type=UB num_elts=64 align=wordx32\n"
      "mov (M1_NM, 8) S4_UB(0,0)<1> SC_UB(0,0)<2;1,0>\n"
      "mov (M1_NM, 8) S4_UB(0,32)<1> SC_UB(0,1)<2;1,0>\n"
      MXQ_BDPAS(0) MXQ_BDPAS(1) MXQ_BDPAS(2) MXQ_BDPAS(3)
      "}\n"
      : "=rw"(lo), "=rw"(hi)
      : "rw"(raw), "rw"(scales), "rw"(sel));
#undef MXQ_BDPAS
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

// MXFP8 row: two fp8_block_load_256 halves (16 scale groups of 32 values) and
// its 16 scale bytes. A 64-value row is an even group followed by an odd one,
// so the even and the odd groups are first collected into one broadcast
// operand each (8 moves).
CUTLASS_DEVICE Bf16x32Lane fp8_block_row_bdpas_to_quarters(
    Fp8x16Lane raw0, Fp8x16Lane raw1, uint32_t scales, const MxSelBlock& sel) {
  Bf16x16Lane lo, hi;
#if defined(__SYCL_DEVICE_ONLY__)
#define FP8Q_BDPAS(q, SEL, SRC, SC)                                            \
  "bdpas.hf8.hf8.8.8 (M1_NM, 16) Q" #q "_BF.0 %%null.0 " SEL ".0 " SRC ".0 "   \
  "ONE_UB(0,0) " SC "(0,0)\n"
  asm("{\n"
      ".decl Q0_BF v_type=G type=bf num_elts=128 alias=<%0,0>\n"
      ".decl Q1_BF v_type=G type=bf num_elts=128 alias=<%0,256>\n"
      ".decl Q2_BF v_type=G type=bf num_elts=128 alias=<%1,0>\n"
      ".decl Q3_BF v_type=G type=bf num_elts=128 alias=<%1,256>\n"
      ".decl R0_UD v_type=G type=UD num_elts=64 alias=<%2,0>\n"
      ".decl R1_UD v_type=G type=UD num_elts=64 alias=<%3,0>\n"
      ".decl SC_UB v_type=G type=UB num_elts=16 alias=<%4,0>\n"
      ".decl SEL_LO v_type=G type=UD num_elts=128 alias=<%5,256>\n"
      ".decl SEL_HI v_type=G type=UD num_elts=128 alias=<%5,0>\n"
      ".decl ONE_UB v_type=G type=UB num_elts=16 alias=<%5,960>\n"
      ".decl EV_UD v_type=G type=UD num_elts=64 align=wordx32\n"
      ".decl OD_UD v_type=G type=UD num_elts=64 align=wordx32\n"
      ".decl SE_UB v_type=G type=UB num_elts=64 align=wordx32\n"
      ".decl SO_UB v_type=G type=UB num_elts=64 align=wordx32\n"
      "mov (M1_NM, 16) EV_UD(0,0)<1> R0_UD(0,0)<16;8,1>\n"
      "mov (M1_NM, 16) EV_UD(1,0)<1> R0_UD(2,0)<16;8,1>\n"
      "mov (M1_NM, 16) EV_UD(2,0)<1> R1_UD(0,0)<16;8,1>\n"
      "mov (M1_NM, 16) EV_UD(3,0)<1> R1_UD(2,0)<16;8,1>\n"
      "mov (M1_NM, 16) OD_UD(0,0)<1> R0_UD(0,8)<16;8,1>\n"
      "mov (M1_NM, 16) OD_UD(1,0)<1> R0_UD(2,8)<16;8,1>\n"
      "mov (M1_NM, 16) OD_UD(2,0)<1> R1_UD(0,8)<16;8,1>\n"
      "mov (M1_NM, 16) OD_UD(3,0)<1> R1_UD(2,8)<16;8,1>\n"
      "mov (M1_NM, 8) SE_UB(0,0)<1> SC_UB(0,0)<2;1,0>\n"
      "mov (M1_NM, 8) SO_UB(0,0)<1> SC_UB(0,1)<2;1,0>\n"
      FP8Q_BDPAS(0, "SEL_LO", "EV_UD", "SE_UB")
      FP8Q_BDPAS(1, "SEL_HI", "EV_UD", "SE_UB")
      FP8Q_BDPAS(2, "SEL_LO", "OD_UD", "SO_UB")
      FP8Q_BDPAS(3, "SEL_HI", "OD_UD", "SO_UB")
      "}\n"
      : "=rw"(lo), "=rw"(hi)
      : "rw"(raw0), "rw"(raw1), "rw"(scales), "rw"(sel));
#undef FP8Q_BDPAS
#else
  // Host builds only need this to compile.
  (void)raw0;
  (void)raw1;
  (void)scales;
  (void)sel;
  lo = Bf16x16Lane{};
  hi = Bf16x16Lane{};
#endif
  return Bf16x32Lane{lo, hi};
}

}  // namespace FLASH_NAMESPACE
