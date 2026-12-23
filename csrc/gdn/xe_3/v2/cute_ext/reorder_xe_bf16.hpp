/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 * this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from this
 * software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 **************************************************************************************************/
#pragma once

// Upstream-ready Xe3P BF16 <-> FP32 GRF-layout pack/unpack reorder atoms
// (DPAS-A, VNNI-B bf16x2, and contiguous 256B/512B row transforms).
// Target SYCL-TLA header: <cute/arch/reorder_xe35.hpp>
// Dependencies: <cute/config.hpp>, <cute/arch/mma_xe.hpp>,
// <cute/util/sycl_vec.hpp>, <cutlass/bfloat16.h>, <cstdint> only (swap
// namespace to `cute`).

#include <cstdint>

#include <sycl/sycl.hpp>

#include <cute/config.hpp>
#include <cute/tensor.hpp>

#include <cute/arch/mma_xe.hpp>
#include <cute/util/sycl_vec.hpp>

#include "cutlass/bfloat16.h"

namespace deepklox::gdn::cute_ext {

using Bf16 = cutlass::bfloat16_t;
using DpasBf16A = cute::XE_DPAS_TT<8, float, Bf16>::AVector;
using Vec4U32 = cute::intel::vector_t<uint32_t, 4>;
using Vec8U32 = cute::intel::vector_t<uint32_t, 8>;
using Vec8F32 = cute::intel::vector_t<float, 8>;

// Unpack 1 GRF of 32 contiguous bf16s into 2 GRFs of 16 fp32s.
CUTE_DEVICE void unpack_bf16_32_to_2f32(uint32_t src_grf, float &dst_lo,
                                        float &dst_hi) {
#ifdef __SYCL_DEVICE_ONLY__
  asm("{\n"
      ".decl SRC_UW v_type=G type=uw num_elts=32 alias=<%2,0>\n"
      ".decl DST_LO v_type=G type=ud num_elts=16 alias=<%0,0>\n"
      ".decl DST_HI v_type=G type=ud num_elts=16 alias=<%1,0>\n"
      "shl (M1_NM, 16) DST_LO(0,0)<1> SRC_UW(0,0)<1;1,0> 16:uw\n"
      "shl (M1_NM, 16) DST_HI(0,0)<1> SRC_UW(0,16)<1;1,0> 16:uw\n"
      "}\n"
      : "=rw"(dst_lo), "=rw"(dst_hi)
      : "rw"(src_grf));
#else
  (void)src_grf;
  (void)dst_lo;
  (void)dst_hi;
#endif
}

// Pack 2 GRFs of 16 fp32s into 1 GRF of 32 contiguous bf16s.
CUTE_DEVICE void pack_2f32_to_bf16_32(uint32_t &dst_grf, float src_lo,
                                      float src_hi) {
#ifdef __SYCL_DEVICE_ONLY__
  asm("{\n"
      ".decl DST_BF v_type=G type=bf num_elts=32 alias=<%0,0>\n"
      ".decl SRC_LO v_type=G type=f  num_elts=16 alias=<%1,0>\n"
      ".decl SRC_HI v_type=G type=f  num_elts=16 alias=<%2,0>\n"
      "mov (M1_NM, 16) DST_BF(0,0)<1>  SRC_LO(0,0)<1;1,0>\n"
      "mov (M1_NM, 16) DST_BF(0,16)<1> SRC_HI(0,0)<1;1,0>\n"
      "}\n"
      : "=rw"(dst_grf)
      : "rw"(src_lo), "rw"(src_hi));
#else
  (void)dst_grf;
  (void)src_lo;
  (void)src_hi;
#endif
}

// Pack 8x16 FP32 tile into 4-GRF BF16 DPAS-A layout (truncate upper word).
CUTE_DEVICE void pack_8x16_to_dpas_a(DpasBf16A &dst, Vec8F32 const &src) {
#ifdef __SYCL_DEVICE_ONLY__
  asm("{\n"
      ".decl V_dst v_type=G type=uw num_elts=128 align=GRF alias=<%0, 0>\n"
      ".decl V_src v_type=G type=uw num_elts=256 align=GRF alias=<%1, 0>\n"
      "mov (M1_NM, 32) V_dst(0,0)<1> V_src(0,1)<2;1,0>\n"
      "mov (M1_NM, 32) V_dst(1,0)<1> V_src(2,1)<2;1,0>\n"
      "mov (M1_NM, 32) V_dst(2,0)<1> V_src(4,1)<2;1,0>\n"
      "mov (M1_NM, 32) V_dst(3,0)<1> V_src(6,1)<2;1,0>\n"
      "}\n"
      : "=rw"(dst)
      : "rw"(src));
#else
  (void)dst;
  (void)src;
#endif
}

// Pack 8x16 FP32 tile into 4-GRF BF16 DPAS-A layout (round-to-nearest).
CUTE_DEVICE void pack_8x16_to_dpas_a_rn(DpasBf16A &dst, Vec8F32 const &src) {
#ifdef __SYCL_DEVICE_ONLY__
  asm("{\n"
      ".decl V_dst v_type=G type=bf num_elts=128 align=GRF alias=<%0, 0>\n"
      ".decl V_src v_type=G type=f  num_elts=128 align=GRF alias=<%1, 0>\n"
      "mov (M1, 16) V_dst(0,0)<1>  V_src(0,0)<1;1,0>\n"
      "mov (M1, 16) V_dst(0,16)<1> V_src(1,0)<1;1,0>\n"
      "mov (M1, 16) V_dst(1,0)<1>  V_src(2,0)<1;1,0>\n"
      "mov (M1, 16) V_dst(1,16)<1> V_src(3,0)<1;1,0>\n"
      "mov (M1, 16) V_dst(2,0)<1>  V_src(4,0)<1;1,0>\n"
      "mov (M1, 16) V_dst(2,16)<1> V_src(5,0)<1;1,0>\n"
      "mov (M1, 16) V_dst(3,0)<1>  V_src(6,0)<1;1,0>\n"
      "mov (M1, 16) V_dst(3,16)<1> V_src(7,0)<1;1,0>\n"
      "}\n"
      : "=rw"(dst)
      : "rw"(src));
#else
  (void)dst;
  (void)src;
#endif
}

// Pack 8x16 FP32 tile into 4-GRF interleaved bf16x2 layout (round-to-nearest).
CUTE_DEVICE void pack_8x16_to_bf16x2(Vec4U32 &dst, Vec8F32 const &src) {
#ifdef __SYCL_DEVICE_ONLY__
  asm("{\n"
      ".decl V_dst v_type=G type=bf num_elts=128 align=GRF alias=<%0, 0>\n"
      ".decl V_src v_type=G type=f  num_elts=128 align=GRF alias=<%1, 0>\n"
      "mov (M1, 16) V_dst(0,0)<2> V_src(0,0)<1;1,0>\n"
      "mov (M1, 16) V_dst(1,0)<2> V_src(2,0)<1;1,0>\n"
      "mov (M1, 16) V_dst(2,0)<2> V_src(4,0)<1;1,0>\n"
      "mov (M1, 16) V_dst(3,0)<2> V_src(6,0)<1;1,0>\n"
      "mov (M1, 16) V_dst(0,1)<2> V_src(1,0)<1;1,0>\n"
      "mov (M1, 16) V_dst(1,1)<2> V_src(3,0)<1;1,0>\n"
      "mov (M1, 16) V_dst(2,1)<2> V_src(5,0)<1;1,0>\n"
      "mov (M1, 16) V_dst(3,1)<2> V_src(7,0)<1;1,0>\n"
      "}\n"
      : "=rw"(dst)
      : "rw"(src));
#else
  (void)dst;
  (void)src;
#endif
}

// Pack 2 SIMD16 FP32 vectors into 1 SIMD16 uint32_t VNNI pair (lo in low 16b,
// hi in high 16b).
CUTE_DEVICE uint32_t pack_pair_f32_to_bf16x2(float lo, float hi) {
#ifdef __SYCL_DEVICE_ONLY__
  uint32_t dst;
  asm("{\n"
      ".decl V_dst v_type=G type=bf num_elts=32 align=GRF alias=<%0, 0>\n"
      "mov (M1, 16) V_dst(0,0)<2> %1(0,0)<1;1,0>\n"
      "mov (M1, 16) V_dst(0,1)<2> %2(0,0)<1;1,0>\n"
      "}\n"
      : "=rw"(dst)
      : "rw"(lo), "rw"(hi));
  return dst;
#else
  return static_cast<uint32_t>(sycl::bit_cast<uint16_t>(Bf16(lo))) |
         (static_cast<uint32_t>(sycl::bit_cast<uint16_t>(Bf16(hi))) << 16);
#endif
}

// Unpack 256 B (128 contiguous BF16s = 4 GRFs) into 1 Vec8F32 row.
CUTE_DEVICE void unpack_bf16_256b_to_row_f32(Vec8F32 &r, Vec4U32 const &src) {
#ifdef __SYCL_DEVICE_ONLY__
  asm("{\n"
      ".decl V_src v_type=G type=bf num_elts=128 align=GRF alias=<%1, 0>\n"
      ".decl V_r   v_type=G type=f  num_elts=128 align=GRF alias=<%0, 0>\n"
      "mov (M1, 16) V_r(0,0)<1> V_src(0,0)<1;1,0>\n"
      "mov (M1, 16) V_r(1,0)<1> V_src(0,16)<1;1,0>\n"
      "mov (M1, 16) V_r(2,0)<1> V_src(1,0)<1;1,0>\n"
      "mov (M1, 16) V_r(3,0)<1> V_src(1,16)<1;1,0>\n"
      "mov (M1, 16) V_r(4,0)<1> V_src(2,0)<1;1,0>\n"
      "mov (M1, 16) V_r(5,0)<1> V_src(2,16)<1;1,0>\n"
      "mov (M1, 16) V_r(6,0)<1> V_src(3,0)<1;1,0>\n"
      "mov (M1, 16) V_r(7,0)<1> V_src(3,16)<1;1,0>\n"
      "}\n"
      : "=rw"(r)
      : "rw"(src));
#else
  (void)r;
  (void)src;
#endif
}

// Unpack 512 B (2 consecutive BF16 rows of 128 elements = 8 GRFs) into two
// Vec8F32 rows.
CUTE_DEVICE void unpack_bf16_512b_to_2rows_f32(Vec8F32 &r0, Vec8F32 &r1,
                                               Vec8U32 const &src) {
#ifdef __SYCL_DEVICE_ONLY__
  asm("{\n"
      ".decl V_src v_type=G type=bf num_elts=256 align=GRF alias=<%2, 0>\n"
      ".decl V_r0  v_type=G type=f  num_elts=128 align=GRF alias=<%0, 0>\n"
      ".decl V_r1  v_type=G type=f  num_elts=128 align=GRF alias=<%1, 0>\n"
      "mov (M1, 16) V_r0(0,0)<1> V_src(0,0)<1;1,0>\n"
      "mov (M1, 16) V_r0(1,0)<1> V_src(0,16)<1;1,0>\n"
      "mov (M1, 16) V_r0(2,0)<1> V_src(1,0)<1;1,0>\n"
      "mov (M1, 16) V_r0(3,0)<1> V_src(1,16)<1;1,0>\n"
      "mov (M1, 16) V_r0(4,0)<1> V_src(2,0)<1;1,0>\n"
      "mov (M1, 16) V_r0(5,0)<1> V_src(2,16)<1;1,0>\n"
      "mov (M1, 16) V_r0(6,0)<1> V_src(3,0)<1;1,0>\n"
      "mov (M1, 16) V_r0(7,0)<1> V_src(3,16)<1;1,0>\n"
      "mov (M1, 16) V_r1(0,0)<1> V_src(4,0)<1;1,0>\n"
      "mov (M1, 16) V_r1(1,0)<1> V_src(4,16)<1;1,0>\n"
      "mov (M1, 16) V_r1(2,0)<1> V_src(5,0)<1;1,0>\n"
      "mov (M1, 16) V_r1(3,0)<1> V_src(5,16)<1;1,0>\n"
      "mov (M1, 16) V_r1(4,0)<1> V_src(6,0)<1;1,0>\n"
      "mov (M1, 16) V_r1(5,0)<1> V_src(6,16)<1;1,0>\n"
      "mov (M1, 16) V_r1(6,0)<1> V_src(7,0)<1;1,0>\n"
      "mov (M1, 16) V_r1(7,0)<1> V_src(7,16)<1;1,0>\n"
      "}\n"
      : "=rw"(r0), "=rw"(r1)
      : "rw"(src));
#else
  (void)r0;
  (void)r1;
  (void)src;
#endif
}

// Pack two contiguous Vec8F32 rows into 512 B BF16 (8 GRFs).
CUTE_DEVICE void pack_2rows_f32_to_bf16_512b(Vec8U32 &dst, Vec8F32 const &r0,
                                             Vec8F32 const &r1) {
#ifdef __SYCL_DEVICE_ONLY__
  asm("{\n"
      ".decl V_dst v_type=G type=bf num_elts=256 align=GRF alias=<%0, 0>\n"
      ".decl V_r0  v_type=G type=f  num_elts=128 align=GRF alias=<%1, 0>\n"
      ".decl V_r1  v_type=G type=f  num_elts=128 align=GRF alias=<%2, 0>\n"
      "mov (M1, 16) V_dst(0,0)<1>  V_r0(0,0)<1;1,0>\n"
      "mov (M1, 16) V_dst(0,16)<1> V_r0(1,0)<1;1,0>\n"
      "mov (M1, 16) V_dst(1,0)<1>  V_r0(2,0)<1;1,0>\n"
      "mov (M1, 16) V_dst(1,16)<1> V_r0(3,0)<1;1,0>\n"
      "mov (M1, 16) V_dst(2,0)<1>  V_r0(4,0)<1;1,0>\n"
      "mov (M1, 16) V_dst(2,16)<1> V_r0(5,0)<1;1,0>\n"
      "mov (M1, 16) V_dst(3,0)<1>  V_r0(6,0)<1;1,0>\n"
      "mov (M1, 16) V_dst(3,16)<1> V_r0(7,0)<1;1,0>\n"
      "mov (M1, 16) V_dst(4,0)<1>  V_r1(0,0)<1;1,0>\n"
      "mov (M1, 16) V_dst(4,16)<1> V_r1(1,0)<1;1,0>\n"
      "mov (M1, 16) V_dst(5,0)<1>  V_r1(2,0)<1;1,0>\n"
      "mov (M1, 16) V_dst(5,16)<1> V_r1(3,0)<1;1,0>\n"
      "mov (M1, 16) V_dst(6,0)<1>  V_r1(4,0)<1;1,0>\n"
      "mov (M1, 16) V_dst(6,16)<1> V_r1(5,0)<1;1,0>\n"
      "mov (M1, 16) V_dst(7,0)<1>  V_r1(6,0)<1;1,0>\n"
      "mov (M1, 16) V_dst(7,16)<1> V_r1(7,0)<1;1,0>\n"
      "}\n"
      : "=rw"(dst)
      : "rw"(r0), "rw"(r1));
#else
  (void)dst;
  (void)r0;
  (void)r1;
#endif
}

} // namespace deepklox::gdn::cute_ext
