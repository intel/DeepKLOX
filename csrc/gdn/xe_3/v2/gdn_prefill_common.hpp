/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *this list of conditions and the following disclaimer.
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
 *ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 *LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 *CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 *SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 *INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 *CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 *ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 *POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/
#pragma once

/*! \file
 *  \brief Shared Xe3P CuTe types, DPAS/copy wrappers, state tile transfers,
 *  and triangular inversion helpers for the chunked GDN prefill kernels
 *  (SmallBatch, MidBatch, FullChip).
 */

#include <cstdint>
#include <type_traits>

#include <sycl/sycl.hpp>

#include <cute/config.hpp>
#include <cute/tensor.hpp>

#include <cute/arch/copy_xe_2d.hpp>
#include <cute/arch/mma_xe.hpp>
#include <cute/atom/copy_traits_xe_load_store.hpp>
#include <cute/util/sycl_vec.hpp>

#include "cutlass/bfloat16.h"
#include "gdn/xe_3/v2/cute_ext/xe_named_barrier.hpp"

#include "gdn/xe_3/v2/cute_ext/copy_xe_2d_off.hpp"
#include "gdn/xe_3/v2/cute_ext/copy_xe_block.hpp"
#include "gdn/xe_3/v2/cute_ext/copy_xe_pred.hpp"
#include "gdn/xe_3/v2/cute_ext/reorder_xe_bf16.hpp"
#include "gdn/xe_3/v2/gdn_gate_math.hpp"

namespace deepklox::gdn::prefill_common {

namespace gate_math = deepklox::gdn::detail::gate_math;
using namespace deepklox::gdn::cute_ext;

using Bf16 = cutlass::bfloat16_t;
using DpasAtom = cute::XE_DPAS_TT<8, float, Bf16>;
using DpasA = DpasAtom::AVector;
using DpasA2 = cute::intel::vector_t<Bf16, 16>;
using DpasA4 = cute::intel::vector_t<Bf16, 32>;

using Vec4F32 = cute::intel::vector_t<float, 4>;
using Vec8F32 = cute::intel::vector_t<float, 8>;
using Vec4U32 = cute::intel::vector_t<uint32_t, 4>;
using Vec8U32 = cute::intel::vector_t<uint32_t, 8>;
using Vec16U32 = cute::intel::vector_t<uint32_t, 16>;

static constexpr int kChunkSize = 64;
static constexpr int kHeadDim = 128;
static constexpr int kSGSize = 16;

// Compact per-(v-head, chunk) slot layout (11,072 B, 64 B aligned).
struct GdnSlotLayout {
  static constexpr size_t kSlotBT = 0; // 10 x 512 B = 5,120 B (B_T VNNI bf16)
  static constexpr size_t kSlotMT =
      5120; // 10 x 512 B = 5,120 B (M^T VNNI bf16)
  static constexpr size_t kSlotF1 = 10240;    // 256 B: exp(g_cum) * rK
  static constexpr size_t kSlotF2 = 10496;    // 256 B: exp(g_cum) * rQ
  static constexpr size_t kSlotF3 = 10752;    // 256 B: exp(g_last - g_cum) * rK
  static constexpr size_t kSlotMisc = 11008;  //  64 B: [0] = exp(g_last)
  static constexpr size_t kSlotBytes = 11072; // 173 x 64 B
};

struct GdnPrefillParamsBase {
  const Bf16 *q;
  const Bf16 *k;
  const Bf16 *v;
  const float *g;
  const float *beta;
  const float *A_log;
  const float *dt_bias;
  const int *cu_seqlens_i32;
  const int64_t *cu_seqlens_i64;
  const void *state_in;
  void *state_out;
  int64_t state_stride_0;
  Bf16 *out;
  int batch_size;
  int total_seqlen;
  int num_k_heads;
  int num_v_heads;
  float scale;
  float softplus_beta;
  float softplus_threshold;
  bool use_qk_l2norm;
  bool gates_precomputed;
  bool carries_state;
};

/* ---------------- math, indexing & CuTe DPAS helpers ---------------- */

using gate_math::fast_expf;
using gate_math::fast_logf;
using gate_math::fast_softplus;

// Upper-triangular 16x16 block index u in [0..9] for 0 <= kb <= nb < 4.
CUTE_HOST_DEVICE constexpr int upper_idx(int kb, int nb) {
  return nb * (nb + 1) / 2 + kb;
}

// Inverse map: u in [0..9] -> (kb, nb) with 0 <= kb <= nb < 4.
CUTE_HOST_DEVICE constexpr void upper_coords(int u, int &kb, int &nb) {
  nb = (u >= 6) ? 3 : ((u >= 3) ? 2 : ((u >= 1) ? 1 : 0));
  kb = u - (nb * (nb + 1) >> 1);
}

// Off-diagonal index oi in [0..5] -> (kb, nb, u) with 0 <= kb < nb < 4.
CUTE_HOST_DEVICE constexpr void offdiag_coords(int oi, int &kb, int &nb,
                                               int &u) {
  nb = (oi >= 3) ? 3 : ((oi >= 1) ? 2 : 1);
  kb = oi - (nb * (nb - 1) >> 1);
  u = upper_idx(kb, nb);
}

template <typename Params>
CUTE_DEVICE void get_seq_bounds(Params const &p, int seq, int &bos, int &eos) {
  if (p.cu_seqlens_i64 != nullptr) {
    if (p.cu_seqlens_i64[p.batch_size] != p.total_seqlen) {
      bos = 0;
      eos = 0;
      return;
    }
    bos = static_cast<int>(p.cu_seqlens_i64[seq]);
    eos = static_cast<int>(p.cu_seqlens_i64[seq + 1]);
  } else if (p.cu_seqlens_i32 != nullptr) {
    if (p.cu_seqlens_i32[p.batch_size] != p.total_seqlen) {
      bos = 0;
      eos = 0;
      return;
    }
    bos = p.cu_seqlens_i32[seq];
    eos = p.cu_seqlens_i32[seq + 1];
  } else {
    bos = 0;
    eos = p.total_seqlen;
  }
}

// Split an 8-GRF DpasA2 tile into its two 4-GRF DpasA halves.
CUTE_DEVICE void split_dpas_a2(DpasA2 const &src, DpasA &lo, DpasA &hi) {
  CUTE_UNROLL
  for (int i = 0; i < 8; ++i) {
    lo[i] = src[i];
    hi[i] = src[8 + i];
  }
}

// K-step CuTe XE_DPAS_TT chain over contiguous A[0..K-1] and B[0..K-1] tiles.
template <int K, bool Acc = true>
CUTE_DEVICE void dpas_k(Vec8F32 &d, DpasA const *a, Vec8U32 const *b) {
  if constexpr (Acc) {
    DpasAtom::fma(d, a[0], b[0], d);
  } else {
    DpasAtom::fma(d, a[0], b[0]);
  }
  CUTE_UNROLL
  for (int k = 1; k < K; ++k) {
    DpasAtom::fma(d, a[k], b[k], d);
  }
}

template <int Height, int WidthBytes>
CUTE_DEVICE void prefetch_2d_bytes(const void *base, int width_b, int height,
                                   int pitch_b, int x_bytes, int y_rows) {
#ifdef __SYCL_DEVICE_ONLY__
  int *pl = cute::intel::block_2d_payload(
      base, width_b, height, pitch_b, WidthBytes, Height, 1, x_bytes, y_rows);
  cute::XE_PREFETCH_2D<8, Height, WidthBytes>::copy(pl);
#else
  (void)base;
  (void)width_b;
  (void)height;
  (void)pitch_b;
  (void)x_bytes;
  (void)y_rows;
#endif
}

/* ---------------- SIMD32 BF16/FP32 vector transforms ---------------- */

// SIMD32 sum-of-squares over 16 GRFs of bf16x2 (32 bf16s/lane -> 1 fp32/lane).
CUTE_DEVICE float sum_sq_bf16x2_16grf(Vec16U32 const &b) {
#ifdef __SYCL_DEVICE_ONLY__
  float s0, s1;
  asm("{\n"
      ".decl SQ_B   v_type=G type=ud num_elts=256 alias=<%2,0>\n"
      ".decl SQ_A0  v_type=G type=f  num_elts=32 align=GRF\n"
      ".decl SQ_A1  v_type=G type=f  num_elts=32 align=GRF\n"
      ".decl SQ_T0  v_type=G type=ud num_elts=32 align=GRF\n"
      ".decl SQ_T1  v_type=G type=ud num_elts=32 align=GRF\n"
      ".decl SQ_T0F v_type=G type=f  num_elts=32 alias=<SQ_T0,0>\n"
      ".decl SQ_T1F v_type=G type=f  num_elts=32 alias=<SQ_T1,0>\n"
      "mov (M1_NM, 32) SQ_A0(0,0)<1> 0x0:f\n"
      "mov (M1_NM, 32) SQ_A1(0,0)<1> 0x0:f\n"
      "shl (M1_NM, 32) SQ_T0(0,0)<1> SQ_B(0,0)<1;1,0> 16:ud\n"
      "and (M1_NM, 32) SQ_T1(0,0)<1> SQ_B(0,0)<1;1,0> 0xFFFF0000:ud\n"
      "mad (M1_NM, 32) SQ_A0(0,0)<1> SQ_T0F(0,0)<1;1,0> SQ_T0F(0,0)<1;1,0> "
      "SQ_A0(0,0)<1;1,0>\n"
      "mad (M1_NM, 32) SQ_A1(0,0)<1> SQ_T1F(0,0)<1;1,0> SQ_T1F(0,0)<1;1,0> "
      "SQ_A1(0,0)<1;1,0>\n"
      "shl (M1_NM, 32) SQ_T0(0,0)<1> SQ_B(2,0)<1;1,0> 16:ud\n"
      "and (M1_NM, 32) SQ_T1(0,0)<1> SQ_B(2,0)<1;1,0> 0xFFFF0000:ud\n"
      "mad (M1_NM, 32) SQ_A0(0,0)<1> SQ_T0F(0,0)<1;1,0> SQ_T0F(0,0)<1;1,0> "
      "SQ_A0(0,0)<1;1,0>\n"
      "mad (M1_NM, 32) SQ_A1(0,0)<1> SQ_T1F(0,0)<1;1,0> SQ_T1F(0,0)<1;1,0> "
      "SQ_A1(0,0)<1;1,0>\n"
      "shl (M1_NM, 32) SQ_T0(0,0)<1> SQ_B(4,0)<1;1,0> 16:ud\n"
      "and (M1_NM, 32) SQ_T1(0,0)<1> SQ_B(4,0)<1;1,0> 0xFFFF0000:ud\n"
      "mad (M1_NM, 32) SQ_A0(0,0)<1> SQ_T0F(0,0)<1;1,0> SQ_T0F(0,0)<1;1,0> "
      "SQ_A0(0,0)<1;1,0>\n"
      "mad (M1_NM, 32) SQ_A1(0,0)<1> SQ_T1F(0,0)<1;1,0> SQ_T1F(0,0)<1;1,0> "
      "SQ_A1(0,0)<1;1,0>\n"
      "shl (M1_NM, 32) SQ_T0(0,0)<1> SQ_B(6,0)<1;1,0> 16:ud\n"
      "and (M1_NM, 32) SQ_T1(0,0)<1> SQ_B(6,0)<1;1,0> 0xFFFF0000:ud\n"
      "mad (M1_NM, 32) SQ_A0(0,0)<1> SQ_T0F(0,0)<1;1,0> SQ_T0F(0,0)<1;1,0> "
      "SQ_A0(0,0)<1;1,0>\n"
      "mad (M1_NM, 32) SQ_A1(0,0)<1> SQ_T1F(0,0)<1;1,0> SQ_T1F(0,0)<1;1,0> "
      "SQ_A1(0,0)<1;1,0>\n"
      "shl (M1_NM, 32) SQ_T0(0,0)<1> SQ_B(8,0)<1;1,0> 16:ud\n"
      "and (M1_NM, 32) SQ_T1(0,0)<1> SQ_B(8,0)<1;1,0> 0xFFFF0000:ud\n"
      "mad (M1_NM, 32) SQ_A0(0,0)<1> SQ_T0F(0,0)<1;1,0> SQ_T0F(0,0)<1;1,0> "
      "SQ_A0(0,0)<1;1,0>\n"
      "mad (M1_NM, 32) SQ_A1(0,0)<1> SQ_T1F(0,0)<1;1,0> SQ_T1F(0,0)<1;1,0> "
      "SQ_A1(0,0)<1;1,0>\n"
      "shl (M1_NM, 32) SQ_T0(0,0)<1> SQ_B(10,0)<1;1,0> 16:ud\n"
      "and (M1_NM, 32) SQ_T1(0,0)<1> SQ_B(10,0)<1;1,0> 0xFFFF0000:ud\n"
      "mad (M1_NM, 32) SQ_A0(0,0)<1> SQ_T0F(0,0)<1;1,0> SQ_T0F(0,0)<1;1,0> "
      "SQ_A0(0,0)<1;1,0>\n"
      "mad (M1_NM, 32) SQ_A1(0,0)<1> SQ_T1F(0,0)<1;1,0> SQ_T1F(0,0)<1;1,0> "
      "SQ_A1(0,0)<1;1,0>\n"
      "shl (M1_NM, 32) SQ_T0(0,0)<1> SQ_B(12,0)<1;1,0> 16:ud\n"
      "and (M1_NM, 32) SQ_T1(0,0)<1> SQ_B(12,0)<1;1,0> 0xFFFF0000:ud\n"
      "mad (M1_NM, 32) SQ_A0(0,0)<1> SQ_T0F(0,0)<1;1,0> SQ_T0F(0,0)<1;1,0> "
      "SQ_A0(0,0)<1;1,0>\n"
      "mad (M1_NM, 32) SQ_A1(0,0)<1> SQ_T1F(0,0)<1;1,0> SQ_T1F(0,0)<1;1,0> "
      "SQ_A1(0,0)<1;1,0>\n"
      "shl (M1_NM, 32) SQ_T0(0,0)<1> SQ_B(14,0)<1;1,0> 16:ud\n"
      "and (M1_NM, 32) SQ_T1(0,0)<1> SQ_B(14,0)<1;1,0> 0xFFFF0000:ud\n"
      "mad (M1_NM, 32) SQ_A0(0,0)<1> SQ_T0F(0,0)<1;1,0> SQ_T0F(0,0)<1;1,0> "
      "SQ_A0(0,0)<1;1,0>\n"
      "mad (M1_NM, 32) SQ_A1(0,0)<1> SQ_T1F(0,0)<1;1,0> SQ_T1F(0,0)<1;1,0> "
      "SQ_A1(0,0)<1;1,0>\n"
      "add (M1_NM, 32) SQ_A0(0,0)<1> SQ_A0(0,0)<1;1,0> SQ_A1(0,0)<1;1,0>\n"
      "mov (M1_NM, 16) %0(0,0)<1> SQ_A0(0,0)<1;1,0>\n"
      "mov (M1_NM, 16) %1(0,0)<1> SQ_A0(1,0)<1;1,0>\n"
      "}\n"
      : "=rw"(s0), "=rw"(s1)
      : "rw"(b));
  return s0 + s1;
#else
  (void)b;
  return 0.0f;
#endif
}

// Scale an 8-GRF FP32 tile by a uniform scalar in 4 SIMD32 muls.
CUTE_DEVICE void scale_vec8f32_simd32(Vec8F32 &dst, float scale_s) {
#ifdef __SYCL_DEVICE_ONLY__
  asm("{\n"
      ".decl V v_type=G type=f num_elts=128 align=GRF alias=<%0, 0>\n"
      "mul (M1_NM, 32) V(0,0)<1> V(0,0)<1;1,0> %1(0,0)<0;1,0>\n"
      "mul (M1_NM, 32) V(2,0)<1> V(2,0)<1;1,0> %1(0,0)<0;1,0>\n"
      "mul (M1_NM, 32) V(4,0)<1> V(4,0)<1;1,0> %1(0,0)<0;1,0>\n"
      "mul (M1_NM, 32) V(6,0)<1> V(6,0)<1;1,0> %1(0,0)<0;1,0>\n"
      "}\n"
      : "+rw"(dst)
      : "rw.u"(scale_s));
#else
  (void)dst;
  (void)scale_s;
#endif
}

// V_adj = v_bf16 - g1_f32 * f1_col -> packed BF16 DPAS-A (DpasA), rounded to
// nearest: a dropped low word biases every element toward zero, and the bias
// adds up across the chunk products instead of averaging out.
CUTE_DEVICE void v_adj_pack_8x16(DpasA &u_dst, Vec4U32 const &v_raw,
                                 Vec8F32 const &g1_f, float f1_col) {
#ifdef __SYCL_DEVICE_ONLY__
  asm("{\n"
      ".decl V_dst v_type=G type=bf num_elts=128 align=GRF alias=<%0, 0>\n"
      ".decl V_raw v_type=G type=uw num_elts=128 align=GRF alias=<%1, 0>\n"
      ".decl V_g1  v_type=G type=f  num_elts=128 align=GRF alias=<%2, 0>\n"
      ".decl V_f1  v_type=G type=f  num_elts=16  align=GRF alias=<%3, 0>\n"
      ".decl S_ud  v_type=G type=ud num_elts=128 align=GRF\n"
      ".decl S_f   v_type=G type=f  num_elts=128 align=GRF alias=<S_ud, 0>\n"
      "shl (M1_NM, 16) S_ud(0,0)<1> V_raw(0,0)<2;1,0> 0x10:uw\n"
      "shl (M1_NM, 16) S_ud(1,0)<1> V_raw(0,1)<2;1,0> 0x10:uw\n"
      "shl (M1_NM, 16) S_ud(2,0)<1> V_raw(1,0)<2;1,0> 0x10:uw\n"
      "shl (M1_NM, 16) S_ud(3,0)<1> V_raw(1,1)<2;1,0> 0x10:uw\n"
      "shl (M1_NM, 16) S_ud(4,0)<1> V_raw(2,0)<2;1,0> 0x10:uw\n"
      "shl (M1_NM, 16) S_ud(5,0)<1> V_raw(2,1)<2;1,0> 0x10:uw\n"
      "shl (M1_NM, 16) S_ud(6,0)<1> V_raw(3,0)<2;1,0> 0x10:uw\n"
      "shl (M1_NM, 16) S_ud(7,0)<1> V_raw(3,1)<2;1,0> 0x10:uw\n"
      "mad (M1_NM, 16) S_f(0,0)<1> (-)V_g1(0,0)<1;1,0> V_f1(0,0)<1;1,0> "
      "S_f(0,0)<1;1,0>\n"
      "mad (M1_NM, 16) S_f(1,0)<1> (-)V_g1(1,0)<1;1,0> V_f1(0,0)<1;1,0> "
      "S_f(1,0)<1;1,0>\n"
      "mad (M1_NM, 16) S_f(2,0)<1> (-)V_g1(2,0)<1;1,0> V_f1(0,0)<1;1,0> "
      "S_f(2,0)<1;1,0>\n"
      "mad (M1_NM, 16) S_f(3,0)<1> (-)V_g1(3,0)<1;1,0> V_f1(0,0)<1;1,0> "
      "S_f(3,0)<1;1,0>\n"
      "mad (M1_NM, 16) S_f(4,0)<1> (-)V_g1(4,0)<1;1,0> V_f1(0,0)<1;1,0> "
      "S_f(4,0)<1;1,0>\n"
      "mad (M1_NM, 16) S_f(5,0)<1> (-)V_g1(5,0)<1;1,0> V_f1(0,0)<1;1,0> "
      "S_f(5,0)<1;1,0>\n"
      "mad (M1_NM, 16) S_f(6,0)<1> (-)V_g1(6,0)<1;1,0> V_f1(0,0)<1;1,0> "
      "S_f(6,0)<1;1,0>\n"
      "mad (M1_NM, 16) S_f(7,0)<1> (-)V_g1(7,0)<1;1,0> V_f1(0,0)<1;1,0> "
      "S_f(7,0)<1;1,0>\n"
      "mov (M1_NM, 16) V_dst(0,0)<1>  S_f(0,0)<1;1,0>\n"
      "mov (M1_NM, 16) V_dst(0,16)<1> S_f(1,0)<1;1,0>\n"
      "mov (M1_NM, 16) V_dst(1,0)<1>  S_f(2,0)<1;1,0>\n"
      "mov (M1_NM, 16) V_dst(1,16)<1> S_f(3,0)<1;1,0>\n"
      "mov (M1_NM, 16) V_dst(2,0)<1>  S_f(4,0)<1;1,0>\n"
      "mov (M1_NM, 16) V_dst(2,16)<1> S_f(5,0)<1;1,0>\n"
      "mov (M1_NM, 16) V_dst(3,0)<1>  S_f(6,0)<1;1,0>\n"
      "mov (M1_NM, 16) V_dst(3,16)<1> S_f(7,0)<1;1,0>\n"
      "}\n"
      : "=rw"(u_dst)
      : "rw"(v_raw), "rw"(g1_f), "rw"(f1_col));
#else
  (void)u_dst;
  (void)v_raw;
  (void)g1_f;
  (void)f1_col;
#endif
}

// Scale BF16 DPAS-A tile by a per-column fp32 factor and repack to BF16 DPAS-A
// (round-to-nearest).
CUTE_DEVICE void scale_dpas_a_by_f32(DpasA &dst, DpasA const &src,
                                     float scale_col) {
#ifdef __SYCL_DEVICE_ONLY__
  asm("{\n"
      ".decl V_dst v_type=G type=bf num_elts=128 align=GRF alias=<%0, 0>\n"
      ".decl V_src v_type=G type=uw num_elts=128 align=GRF alias=<%1, 0>\n"
      ".decl V_scl v_type=G type=f  num_elts=16  align=GRF alias=<%2, 0>\n"
      ".decl S_ud  v_type=G type=ud num_elts=128 align=GRF\n"
      ".decl S_f   v_type=G type=f  num_elts=128 align=GRF alias=<S_ud, 0>\n"
      "shl (M1_NM, 16) S_ud(0,0)<1> V_src(0,0)<1;1,0> 0x10:uw\n"
      "shl (M1_NM, 16) S_ud(1,0)<1> V_src(0,16)<1;1,0> 0x10:uw\n"
      "shl (M1_NM, 16) S_ud(2,0)<1> V_src(1,0)<1;1,0> 0x10:uw\n"
      "shl (M1_NM, 16) S_ud(3,0)<1> V_src(1,16)<1;1,0> 0x10:uw\n"
      "shl (M1_NM, 16) S_ud(4,0)<1> V_src(2,0)<1;1,0> 0x10:uw\n"
      "shl (M1_NM, 16) S_ud(5,0)<1> V_src(2,16)<1;1,0> 0x10:uw\n"
      "shl (M1_NM, 16) S_ud(6,0)<1> V_src(3,0)<1;1,0> 0x10:uw\n"
      "shl (M1_NM, 16) S_ud(7,0)<1> V_src(3,16)<1;1,0> 0x10:uw\n"
      "mul (M1_NM, 16) S_f(0,0)<1> S_f(0,0)<1;1,0> V_scl(0,0)<1;1,0>\n"
      "mul (M1_NM, 16) S_f(1,0)<1> S_f(1,0)<1;1,0> V_scl(0,0)<1;1,0>\n"
      "mul (M1_NM, 16) S_f(2,0)<1> S_f(2,0)<1;1,0> V_scl(0,0)<1;1,0>\n"
      "mul (M1_NM, 16) S_f(3,0)<1> S_f(3,0)<1;1,0> V_scl(0,0)<1;1,0>\n"
      "mul (M1_NM, 16) S_f(4,0)<1> S_f(4,0)<1;1,0> V_scl(0,0)<1;1,0>\n"
      "mul (M1_NM, 16) S_f(5,0)<1> S_f(5,0)<1;1,0> V_scl(0,0)<1;1,0>\n"
      "mul (M1_NM, 16) S_f(6,0)<1> S_f(6,0)<1;1,0> V_scl(0,0)<1;1,0>\n"
      "mul (M1_NM, 16) S_f(7,0)<1> S_f(7,0)<1;1,0> V_scl(0,0)<1;1,0>\n"
      "mov (M1_NM, 16) V_dst(0,0)<1>  S_f(0,0)<1;1,0>\n"
      "mov (M1_NM, 16) V_dst(0,16)<1> S_f(1,0)<1;1,0>\n"
      "mov (M1_NM, 16) V_dst(1,0)<1>  S_f(2,0)<1;1,0>\n"
      "mov (M1_NM, 16) V_dst(1,16)<1> S_f(3,0)<1;1,0>\n"
      "mov (M1_NM, 16) V_dst(2,0)<1>  S_f(4,0)<1;1,0>\n"
      "mov (M1_NM, 16) V_dst(2,16)<1> S_f(5,0)<1;1,0>\n"
      "mov (M1_NM, 16) V_dst(3,0)<1>  S_f(6,0)<1;1,0>\n"
      "mov (M1_NM, 16) V_dst(3,16)<1> S_f(7,0)<1;1,0>\n"
      "}\n"
      : "=rw"(dst)
      : "rw"(src), "rw"(scale_col));
#else
  (void)dst;
  (void)src;
  (void)scale_col;
#endif
}

/* ---------------- Shared 8x128 State Tile Prolog / Epilog ---------------- */

// Load an 8x128 state tile (bf16 or fp32) from global memory into 8 FP32
// GRF-tiles.
template <typename StateT,
          XeLoadCachePolicy RdPolicy = XeLoadCachePolicy::kST_CA_UC>
CUTE_DEVICE void load_state_tile_8x128(const StateT *base_ptr,
                                       Vec8F32 (&H_tile)[8]) {
  using Ld512 = XE_BLOCK_1D_LOAD<512, RdPolicy>;
  const uint64_t s_grf = pin_ugm_base(base_ptr);
  if constexpr (std::is_same_v<StateT, Bf16>) {
    Vec8U32 blk[4];
    Ld512::template copy<0>(s_grf, blk[0]);
    Ld512::template copy<512>(s_grf, blk[1]);
    Ld512::template copy<1024>(s_grf, blk[2]);
    Ld512::template copy<1536>(s_grf, blk[3]);
    CUTE_UNROLL
    for (int p_i = 0; p_i < 4; ++p_i) {
      CUTE_UNROLL
      for (int ci = 0; ci < 4; ++ci) {
        float lo0, hi0, lo1, hi1;
        unpack_bf16_32_to_2f32(blk[p_i][ci], lo0, hi0);
        unpack_bf16_32_to_2f32(blk[p_i][4 + ci], lo1, hi1);
        H_tile[2 * ci + 0][2 * p_i + 0] = lo0;
        H_tile[2 * ci + 1][2 * p_i + 0] = hi0;
        H_tile[2 * ci + 0][2 * p_i + 1] = lo1;
        H_tile[2 * ci + 1][2 * p_i + 1] = hi1;
      }
    }
  } else {
    CUTE_UNROLL
    for (int blk_i = 0; blk_i < 2; ++blk_i) {
      Vec8F32 rv[4];
      if (blk_i == 0) {
        Ld512::template copy<0>(s_grf, rv[0]);
        Ld512::template copy<512>(s_grf, rv[1]);
        Ld512::template copy<1024>(s_grf, rv[2]);
        Ld512::template copy<1536>(s_grf, rv[3]);
      } else {
        Ld512::template copy<2048>(s_grf, rv[0]);
        Ld512::template copy<2560>(s_grf, rv[1]);
        Ld512::template copy<3072>(s_grf, rv[2]);
        Ld512::template copy<3584>(s_grf, rv[3]);
      }
      CUTE_UNROLL
      for (int j = 0; j < 4; ++j) {
        CUTE_UNROLL
        for (int nb = 0; nb < 8; ++nb)
          H_tile[nb][4 * blk_i + j] = rv[j][nb];
      }
    }
  }
}

// Store 8 FP32 GRF-tiles as an 8x128 state tile (bf16 or fp32) with L2
// write-back.
template <typename StateT>
CUTE_DEVICE void store_state_tile_8x128(StateT *base_ptr,
                                        Vec8F32 const (&H_tile)[8]) {
  using St512 = XE_BLOCK_1D_STORE<512, XeStoreCachePolicy::kUC_WB_WB>;
  const uint64_t d_grf = pin_ugm_base(base_ptr);
  if constexpr (std::is_same_v<StateT, Bf16>) {
    cute::for_each(cute::make_int_sequence<4>{}, [&](auto p_c) {
      constexpr int p_i = decltype(p_c)::value;
      Vec8U32 out_blk;
      CUTE_UNROLL
      for (int ci = 0; ci < 4; ++ci) {
        uint32_t g0, g1;
        pack_2f32_to_bf16_32(g0, H_tile[2 * ci + 0][2 * p_i + 0],
                             H_tile[2 * ci + 1][2 * p_i + 0]);
        pack_2f32_to_bf16_32(g1, H_tile[2 * ci + 0][2 * p_i + 1],
                             H_tile[2 * ci + 1][2 * p_i + 1]);
        out_blk[ci] = g0;
        out_blk[4 + ci] = g1;
      }
      St512::template copy<p_i * 512>(d_grf, out_blk);
    });
  } else {
    CUTE_UNROLL
    for (int r = 0; r < 8; ++r) {
      Vec8F32 row_v;
      CUTE_UNROLL
      for (int nb = 0; nb < 8; ++nb)
        row_v[nb] = H_tile[nb][r];
      St512::copy(base_ptr + static_cast<int64_t>(r) * kHeadDim, row_v);
    }
  }
}

/* ---------------- Shared 64x64 WY Off-Diagonal Inversion & Slot Factors
 * ---------------- */

CUTE_DEVICE Vec8U32 pack_2x8x16_to_vnni(Vec8F32 const &c0, Vec8F32 const &c1) {
  Vec4U32 p0, p1;
  pack_8x16_to_bf16x2(p0, c0);
  pack_8x16_to_bf16x2(p1, c1);
  return {p0[0], p0[1], p0[2], p0[3], p1[0], p1[1], p1[2], p1[3]};
}

CUTE_DEVICE DpasA2 pack_2x8x16_to_dpas_a2(Vec8F32 const &c0,
                                          Vec8F32 const &c1) {
  DpasA a0, a1;
  pack_8x16_to_dpas_a(a0, c0);
  pack_8x16_to_dpas_a(a1, c1);
  DpasA2 packed;
  CUTE_UNROLL
  for (int i = 0; i < 8; ++i) {
    packed[i] = a0[i];
    packed[8 + i] = a1[i];
  }
  return packed;
}

// Compute off-diagonal blocks of (I + L)^{-1} from pre-packed 15-slot SLM
// buffer `inv_hd`:
//   q_idx == 0: Q01 (u=1) + Q02 (u=3)
//   q_idx == 1: Q12 (u=4)
//   q_idx == 2: Q23 (u=8) + Q13 (u=7)
//   q_idx == 3: Q03 (u=6)
// Calls `write_bt(row_blk, u_out, q0, q1)` for each completed 16x16 block.
template <typename WriteBTFn>
CUTE_DEVICE void compute_wy_offdiag_quadrant(int q_idx, const uint8_t *inv_hd,
                                             WriteBTFn &&write_bt) {
  using SlmLd = XE_SLM_BLOCK_LOAD<512>;
  const uint32_t inv_grf = pin_slm_base(inv_hd);

  auto dpas_a2 = [](DpasA2 const &a_pack, Vec8U32 const &b_vnni, Vec8F32 &d0,
                    Vec8F32 &d1, bool acc) {
    DpasA a0, a1;
    split_dpas_a2(a_pack, a0, a1);
    if (acc) {
      DpasAtom::fma(d0, a0, b_vnni, d0);
      DpasAtom::fma(d1, a1, b_vnni, d1);
    } else {
      DpasAtom::fma(d0, a0, b_vnni);
      DpasAtom::fma(d1, a1, b_vnni);
    }
  };
  auto dpas_f = [](Vec8F32 const &af0, Vec8F32 const &af1,
                   Vec8U32 const &b_vnni, Vec8F32 &d0, Vec8F32 &d1, bool acc) {
    DpasA a0, a1;
    pack_8x16_to_dpas_a(a0, af0);
    pack_8x16_to_dpas_a(a1, af1);
    if (acc) {
      DpasAtom::fma(d0, a0, b_vnni, d0);
      DpasAtom::fma(d1, a1, b_vnni, d1);
    } else {
      DpasAtom::fma(d0, a0, b_vnni);
      DpasAtom::fma(d1, a1, b_vnni);
    }
  };

  if (q_idx == 0) {
    DpasA2 a_d0;
    Vec8U32 b_l01, b_d1, b_l02, b_l12, b_d2;
    SlmLd::copy_x4<10 * 512, 1 * 512, 2 * 512, 3 * 512>(inv_grf, a_d0, b_l01,
                                                        b_d1, b_l02);
    SlmLd::copy_x2<4 * 512, 5 * 512>(inv_grf, b_l12, b_d2);
    Vec8F32 t0, t1, q01_0, q01_1, p0, p1, q0, q1;
    dpas_a2(a_d0, b_l01, t0, t1, false);
    CUTE_UNROLL for (int r = 0; r < 8; ++r) {
      t0[r] = -t0[r];
      t1[r] = -t1[r];
    }
    dpas_f(t0, t1, b_d1, q01_0, q01_1, false);
    write_bt(0, 1, q01_0, q01_1);
    dpas_a2(a_d0, b_l02, p0, p1, false);
    dpas_f(q01_0, q01_1, b_l12, p0, p1, true);
    CUTE_UNROLL for (int r = 0; r < 8; ++r) {
      p0[r] = -p0[r];
      p1[r] = -p1[r];
    }
    dpas_f(p0, p1, b_d2, q0, q1, false);
    write_bt(0, 3, q0, q1);
  } else if (q_idx == 1) {
    DpasA2 a_d1;
    Vec8U32 b_l12, b_d2;
    SlmLd::copy_x3<11 * 512, 4 * 512, 5 * 512>(inv_grf, a_d1, b_l12, b_d2);
    Vec8F32 t0, t1, q0, q1;
    dpas_a2(a_d1, b_l12, t0, t1, false);
    CUTE_UNROLL for (int r = 0; r < 8; ++r) {
      t0[r] = -t0[r];
      t1[r] = -t1[r];
    }
    dpas_f(t0, t1, b_d2, q0, q1, false);
    write_bt(1, 4, q0, q1);
  } else if (q_idx == 2) {
    DpasA2 a_d2, a_d1;
    Vec8U32 b_l23, b_d3, b_l12, b_l13;
    SlmLd::copy_x3<12 * 512, 8 * 512, 9 * 512>(inv_grf, a_d2, b_l23, b_d3);
    SlmLd::copy_x3<11 * 512, 4 * 512, 7 * 512>(inv_grf, a_d1, b_l12, b_l13);
    Vec8F32 t0, t1, q23_0, q23_1, p12_0, p12_1, p13_0, p13_1, q0, q1;
    dpas_a2(a_d2, b_l23, t0, t1, false);
    CUTE_UNROLL for (int r = 0; r < 8; ++r) {
      t0[r] = -t0[r];
      t1[r] = -t1[r];
    }
    dpas_f(t0, t1, b_d3, q23_0, q23_1, false);
    write_bt(2, 8, q23_0, q23_1);
    const Vec8U32 b_q23 = pack_2x8x16_to_vnni(q23_0, q23_1);
    dpas_a2(a_d1, b_l12, p12_0, p12_1, false);
    dpas_a2(a_d1, b_l13, p13_0, p13_1, false);
    CUTE_UNROLL for (int r = 0; r < 8; ++r) {
      p12_0[r] = -p12_0[r];
      p12_1[r] = -p12_1[r];
      p13_0[r] = -p13_0[r];
      p13_1[r] = -p13_1[r];
    }
    dpas_f(p13_0, p13_1, b_d3, q0, q1, false);
    dpas_f(p12_0, p12_1, b_q23, q0, q1, true);
    write_bt(1, 7, q0, q1);
  } else {
    DpasA2 a_d0, a_d2;
    Vec8U32 b_l01, b_d1, b_l02, b_l12, b_l03, b_l13, b_l23, b_d3;
    SlmLd::copy_x4<10 * 512, 1 * 512, 2 * 512, 3 * 512>(inv_grf, a_d0, b_l01,
                                                        b_d1, b_l02);
    SlmLd::copy_x3<4 * 512, 6 * 512, 7 * 512>(inv_grf, b_l12, b_l03, b_l13);
    SlmLd::copy_x3<12 * 512, 8 * 512, 9 * 512>(inv_grf, a_d2, b_l23, b_d3);
    Vec8F32 t0, t1, u0, u1, q01_0, q01_1, nq23_0, nq23_1, p02_0, p02_1, p03_0,
        p03_1, q0, q1;
    dpas_a2(a_d0, b_l01, t0, t1, false);
    dpas_a2(a_d2, b_l23, u0, u1, false);
    CUTE_UNROLL for (int r = 0; r < 8; ++r) {
      t0[r] = -t0[r];
      t1[r] = -t1[r];
    }
    dpas_f(t0, t1, b_d1, q01_0, q01_1, false);
    dpas_f(u0, u1, b_d3, nq23_0, nq23_1, false);
    const Vec8U32 b_nq23 = pack_2x8x16_to_vnni(nq23_0, nq23_1);
    DpasA aq01_0, aq01_1, ad0_0, ad0_1;
    pack_8x16_to_dpas_a(aq01_0, q01_0);
    pack_8x16_to_dpas_a(aq01_1, q01_1);
    split_dpas_a2(a_d0, ad0_0, ad0_1);
    DpasAtom::fma(p02_0, ad0_0, b_l02);
    DpasAtom::fma(p02_0, aq01_0, b_l12, p02_0);
    DpasAtom::fma(p02_1, ad0_1, b_l02);
    DpasAtom::fma(p02_1, aq01_1, b_l12, p02_1);
    DpasAtom::fma(p03_0, ad0_0, b_l03);
    DpasAtom::fma(p03_0, aq01_0, b_l13, p03_0);
    DpasAtom::fma(p03_1, ad0_1, b_l03);
    DpasAtom::fma(p03_1, aq01_1, b_l13, p03_1);
    CUTE_UNROLL for (int r = 0; r < 8; ++r) {
      p03_0[r] = -p03_0[r];
      p03_1[r] = -p03_1[r];
    }
    DpasA ap02_0, ap02_1, ap03_0, ap03_1;
    pack_8x16_to_dpas_a(ap02_0, p02_0);
    pack_8x16_to_dpas_a(ap02_1, p02_1);
    pack_8x16_to_dpas_a(ap03_0, p03_0);
    pack_8x16_to_dpas_a(ap03_1, p03_1);
    DpasAtom::fma(q0, ap03_0, b_d3);
    DpasAtom::fma(q0, ap02_0, b_nq23, q0);
    DpasAtom::fma(q1, ap03_1, b_d3);
    DpasAtom::fma(q1, ap02_1, b_nq23, q1);
    write_bt(0, 6, q0, q1);
  }
}

// Compute per-chunk f1, f2, f3, exp(g_last) into a head slot (SLM or UGM).
template <size_t OffF1, size_t OffF2, size_t OffF3, size_t OffMisc,
          bool SlotInSlm = true>
CUTE_DEVICE void compute_slot_f123_slm(int lane, int c_len, const float *gcum_h,
                                       const float *expg_h, const float *slm_rk,
                                       const float *slm_rq, uint8_t *slot_ptr) {
  const float g_last = gcum_h[c_len - 1];
  const float exp_g_last = fast_expf(g_last);
  Vec4F32 f1_v, f2_v, f3_v;
  CUTE_UNROLL
  for (int i = 0; i < 4; ++i) {
    const int t = i * 16 + lane;
    const float exp_gc = expg_h[t];
    const float exp_rev = fast_expf(sycl::fmin(g_last - gcum_h[t], 0.0f));
    const float rk = slm_rk[t];
    f1_v[i] = exp_gc * rk;
    f2_v[i] = exp_gc * slm_rq[t];
    f3_v[i] = exp_rev * rk;
  }
  if constexpr (SlotInSlm) {
    XE_SLM_BLOCK_STORE<256>::copy(slot_ptr + OffF1, f1_v);
    XE_SLM_BLOCK_STORE<256>::copy(slot_ptr + OffF2, f2_v);
    XE_SLM_BLOCK_STORE<256>::copy(slot_ptr + OffF3, f3_v);
  } else {
    XE_BLOCK_1D_STORE<256, XeStoreCachePolicy::kUC_WB_WB>::copy(
        slot_ptr + OffF1, f1_v);
    XE_BLOCK_1D_STORE<256, XeStoreCachePolicy::kUC_WB_WB>::copy(
        slot_ptr + OffF2, f2_v);
    XE_BLOCK_1D_STORE<256, XeStoreCachePolicy::kUC_WB_WB>::copy(
        slot_ptr + OffF3, f3_v);
  }
  if (lane == 0)
    *reinterpret_cast<float *>(slot_ptr + OffMisc) = exp_g_last;
}

// Transform pre-loaded raw (rg[0..3], rb[0..3]) for head `h` into chunk cumsum,
// beta, exp(g), exp(-g), and span in SLM.
template <typename SubGroup, typename Params>
CUTE_DEVICE void
finalize_head_gates_slm(SubGroup const &sg, int lane, Params const &p, int hv,
                        int h, int c_len, float rg0, float rg1, float rg2,
                        float rg3, float rb0, float rb1, float rb2, float rb3,
                        float *slm_gcum, float *slm_beta, float *slm_expg,
                        float *slm_expng, float *slm_span) {
  const float a_neg =
      p.gates_precomputed ? 0.0f : gate_math::decay_rate(p.A_log[hv]);
  const float dt_b = p.gates_precomputed ? 0.0f : p.dt_bias[hv];
  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
  float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
  auto xform = [&](int t, float rg, float rb, float &gv, float &bv) {
    if (t < c_len) {
      if (p.gates_precomputed) {
        gv = fast_logf(sycl::fmax(rg, 1e-30f));
        bv = rb;
      } else {
        gv = fast_softplus(rg + dt_b, p.softplus_beta, p.softplus_threshold) *
             a_neg;
        bv = sycl::native::recip(1.0f + fast_expf(-rb));
      }
    }
  };
  xform(lane * 4 + 0, rg0, rb0, g0, b0);
  xform(lane * 4 + 1, rg1, rb1, g1, b1);
  xform(lane * 4 + 2, rg2, rb2, g2, b2);
  xform(lane * 4 + 3, rg3, rb3, g3, b3);

  const float t1 = g1;
  const float t2 = t1 + g2;
  const float t3 = t2 + g3;
  g1 = g0 + t1;
  g2 = g0 + t2;
  g3 = g0 + t3;
  const float prefix =
      sycl::exclusive_scan_over_group(sg, g3, sycl::plus<float>{});
  auto store = [&](int i, float gv, float bv) {
    const int t = lane * 4 + i;
    const float gc = gv + prefix;
    slm_gcum[h * kChunkSize + t] = gc;
    slm_beta[h * kChunkSize + t] = bv;
    slm_expg[h * kChunkSize + t] = fast_expf(gc);
    slm_expng[h * kChunkSize + t] = fast_expf(-gc);
  };
  store(0, g0, b0);
  store(1, g1, b1);
  store(2, g2, b2);
  store(3, g3, b3);
  const float g_first = sycl::group_broadcast(sg, g0 + prefix, 0);
  const int last_lane = (c_len - 1) >> 2;
  const int last_sub = (c_len - 1) & 3;
  const float g_last_cand =
      (last_sub == 0) ? g0
                      : ((last_sub == 1) ? g1 : ((last_sub == 2) ? g2 : g3));
  const float g_last =
      sycl::group_broadcast(sg, g_last_cand + prefix, last_lane);
  if (lane == 0)
    slm_span[h] = sycl::fmax(g_first - g_last, -g_last);
}

CUTE_DEVICE void invert_16x16_unit_upper_dpas(int lane, Vec8F32 const &l0,
                                              Vec8F32 const &l1, Vec8F32 &d0,
                                              Vec8F32 &d1);

template <bool SlotInSlm = true>
CUTE_DEVICE void store_vnni_slot(uint8_t *slot_ptr, size_t base_off, int u,
                                 Vec8F32 const &c0, Vec8F32 const &c1) {
  const Vec8U32 packed = pack_2x8x16_to_vnni(c0, c1);
  uint8_t *dst = slot_ptr + base_off + static_cast<size_t>(u) * 512;
  if constexpr (SlotInSlm) {
    XE_SLM_BLOCK_STORE<512>::copy(dst, packed);
  } else {
    XE_BLOCK_1D_STORE<512, XeStoreCachePolicy::kUC_WB_WB>::copy(dst, packed);
  }
}

CUTE_DEVICE void store_vnni_slm(uint8_t *slm_slot, size_t base_off, int u,
                                Vec8F32 const &c0, Vec8F32 const &c1) {
  store_vnni_slot<true>(slm_slot, base_off, u, c0, c1);
}

// Whether a column factor of the factored masks, prod = e^{g_col} f (f = beta
// r_k, or r_q), stays normal: an operand of f is 0 (padding) or prod is at
// least the smallest normal float. A span of at most 80 keeps e^{g_col} itself
// normal, but a small beta or r_k can still take the product below it, where
// it flushes to 0 and drops an L or M entry whose decay e^{g_col - g_row} is
// near 1. Such a block takes the per-element form. The zero test reads the
// operands, not f: beta r_k can round to 0 from two nonzero factors.
CUTE_DEVICE bool factored_col_is_normal(bool zero_operand, float prod) {
  // &= and |= rather than && and ||: a short circuit is a per-lane branch.
  bool ok = sycl::fabs(prod) >= 0x1p-126f;
  ok |= zero_operand;
  return ok;
}

// The factored masks multiply each K.K^T / K.Q^T entry by (rf_row col), the
// row factor r_k e^{-g_row} times the column factor: that product is the
// entry's own multiplier r_k r_k' beta e^{g_col - g_row} (r_k r_q e^{...} for
// K.Q^T), no larger than r_k r_k' beta (r_k r_q) since the decay of a kept
// entry is at most 1. Multiplying the two factors first keeps a large K.Q^T
// entry from overflowing against e^{-g_row} before e^{g_col} cancels it.
// rf_row itself stays finite: a row factor past 2^120 (r_k e^{span} with a
// key of norm below about 2^-5 at span 80) takes the per-element form. r_q
// takes the same lower bound as r_k: a large key and query with a small
// scale (r_k 2^-39, r_q 2^-119) took (rf_row col_q) below the fp32 range
// while K.Q^T times it was 2^-80. With r_k, r_q above 1e-12 the product
// stays normal down to a decay of 2^-46.
constexpr float kFactoredRowMax = 0x1p120f;

// Mask one off-diagonal (kb < nb) 16x16 block of (KK^T, KQ^T) -> (l0/l1, m0/m1)
// in SLM, writing M^T to `slot_ptr` (SLM or UGM) and L (VNNI BF16) to
// `inv_dst`.
template <bool SlotInSlm = true, typename SubGroup>
CUTE_DEVICE void mask_wy_offdiag_block_slm(
    SubGroup const &sg, int lane, int h, int kb, int nb, int u, int c_len,
    const float *slm_kk, const float *slm_gcum, const float *slm_beta,
    const float *slm_expng, const float *slm_rk, const float *slm_span,
    uint8_t *slot_ptr, uint8_t *inv_dst) {
  Vec8F32 kk0, kk1, kq0, kq1;
  const uint32_t kk_grf = pin_slm_base(slm_kk + u * 256);
  XE_SLM_BLOCK_LOAD<512>::copy_x2<0, 512>(kk_grf, kk0, kk1);
  XE_SLM_BLOCK_LOAD<512>::copy_x2<10240, 10752>(kk_grf, kq0, kq1);

  const float col_mask = (nb * 16 + lane < c_len) ? 1.0f : 0.0f;
  float b_col, rk_col, rq_col, exp_gc_col;
  XE_SLM_BLOCK_LOAD<64>::copy_x2<0, 768>(
      pin_slm_base(slm_beta + h * kChunkSize + nb * 16), b_col, exp_gc_col);
  XE_SLM_BLOCK_LOAD<64>::copy_x2<0, 256>(pin_slm_base(slm_rk + nb * 16), rk_col,
                                         rq_col);
  float rk_row_v, expng_row_v;
  XE_SLM_BLOCK_LOAD<64>::copy(slm_rk + kb * 16, rk_row_v);
  XE_SLM_BLOCK_LOAD<64>::copy(slm_expng + h * kChunkSize + kb * 16,
                              expng_row_v);

  Vec8F32 l0, l1, m0, m1;
  bool col_ok = factored_col_is_normal((b_col == 0.0f) | (rk_col == 0.0f),
                                       exp_gc_col * b_col * rk_col);
  col_ok &= factored_col_is_normal(rq_col == 0.0f, exp_gc_col * rq_col);
  const float rf_row_v = rk_row_v * expng_row_v;
  const bool safe_factored =
      (slm_span[h] <= 80.0f) &&
      sycl::all_of_group(sg, rk_col > 1e-12f && rk_row_v > 1e-12f &&
                                 rq_col > 1e-12f && rq_col < 1e12f &&
                                 rf_row_v < kFactoredRowMax && col_ok);
  if (safe_factored) {
    const float col_k = exp_gc_col * b_col * rk_col * col_mask;
    const float col_q = exp_gc_col * rq_col * col_mask;
    CUTE_UNROLL
    for (int r = 0; r < 8; ++r) {
      const float rf0 = sycl::group_broadcast(sg, rf_row_v, r);
      const float rf1 = sycl::group_broadcast(sg, rf_row_v, 8 + r);
      m0[r] = kq0[r] * (rf0 * col_q);
      m1[r] = kq1[r] * (rf1 * col_q);
      l0[r] = kk0[r] * (rf0 * col_k);
      l1[r] = kk1[r] * (rf1 * col_k);
    }
  } else {
    float g_col, gcum_row_v;
    XE_SLM_BLOCK_LOAD<64>::copy(slm_gcum + h * kChunkSize + nb * 16, g_col);
    XE_SLM_BLOCK_LOAD<64>::copy(slm_gcum + h * kChunkSize + kb * 16,
                                gcum_row_v);
    // Both norms before beta and the decay: beta r_k can round to 0 where
    // beta times the normalized entry does not.
    const float col_b = b_col * col_mask;
    const float col_q = rq_col * col_mask;
    CUTE_UNROLL
    for (int r = 0; r < 8; ++r) {
      const float rk_r0 = sycl::group_broadcast(sg, rk_row_v, r);
      const float rk_r1 = sycl::group_broadcast(sg, rk_row_v, 8 + r);
      const float d0 = fast_expf(
          sycl::fmin(g_col - sycl::group_broadcast(sg, gcum_row_v, r), 0.0f));
      const float d1 = fast_expf(sycl::fmin(
          g_col - sycl::group_broadcast(sg, gcum_row_v, 8 + r), 0.0f));
      m0[r] = (kq0[r] * rk_r0) * (d0 * col_q);
      m1[r] = (kq1[r] * rk_r1) * (d1 * col_q);
      l0[r] = ((kk0[r] * rk_r0) * rk_col) * (d0 * col_b);
      l1[r] = ((kk1[r] * rk_r1) * rk_col) * (d1 * col_b);
    }
  }
  store_vnni_slot<SlotInSlm>(slot_ptr, GdnSlotLayout::kSlotMT, u, m0, m1);
  XE_SLM_BLOCK_STORE<512>::copy(inv_dst, pack_2x8x16_to_vnni(l0, l1));
}

// Mask and invert one diagonal (kb == nb) 16x16 block in SLM, writing M^T and
// B_T to `slot_ptr` (SLM or UGM) and pre-packed D_kb (A and/or B) to `inv_hd`.
template <bool SlotInSlm = true, typename SubGroup>
CUTE_DEVICE void mask_and_invert_wy_diag_block_slm(
    SubGroup const &sg, int lane, int h, int kb, int u, int c_len,
    const float *slm_kk, const float *slm_gcum, const float *slm_rk,
    const float *slm_span, uint8_t *slot_ptr, uint8_t *inv_hd) {
  Vec8F32 kk0, kk1, kq0, kq1;
  const uint32_t kk_grf = pin_slm_base(slm_kk + u * 256);
  XE_SLM_BLOCK_LOAD<512>::copy_x2<0, 512>(kk_grf, kk0, kk1);
  XE_SLM_BLOCK_LOAD<512>::copy_x2<10240, 10752>(kk_grf, kq0, kq1);

  const float col_mask = (kb * 16 + lane < c_len) ? 1.0f : 0.0f;
  float g_col, b_col, rk_col, rq_col, exp_gc_col, expng_row_v;
  XE_SLM_BLOCK_LOAD<64>::copy_x4<0, 768, 1536, 2304>(
      pin_slm_base(slm_gcum + h * kChunkSize + kb * 16), g_col, b_col,
      exp_gc_col, expng_row_v);
  XE_SLM_BLOCK_LOAD<64>::copy_x2<0, 256>(pin_slm_base(slm_rk + kb * 16), rk_col,
                                         rq_col);

  auto mask_f = [](float v, int diff) -> float {
    const uint32_t m = ~static_cast<uint32_t>(diff >> 31);
    return sycl::bit_cast<float>(sycl::bit_cast<uint32_t>(v) & m);
  };
  Vec8F32 l0, l1, m0, m1;
  bool col_ok = factored_col_is_normal((b_col == 0.0f) | (rk_col == 0.0f),
                                       exp_gc_col * b_col * rk_col);
  col_ok &= factored_col_is_normal(rq_col == 0.0f, exp_gc_col * rq_col);
  const float rf_row_v = rk_col * expng_row_v;
  const bool safe_factored =
      (slm_span[h] <= 80.0f) &&
      sycl::all_of_group(sg, rk_col > 1e-12f && rq_col > 1e-12f &&
                                 rq_col < 1e12f && rf_row_v < kFactoredRowMax &&
                                 col_ok);
  if (safe_factored) {
    const float col_k = exp_gc_col * b_col * rk_col * col_mask;
    const float col_q = exp_gc_col * rq_col * col_mask;
    CUTE_UNROLL
    for (int r = 0; r < 8; ++r) {
      const float rf0 = sycl::group_broadcast(sg, rf_row_v, r);
      const float rf1 = sycl::group_broadcast(sg, rf_row_v, 8 + r);
      m0[r] = mask_f(kq0[r] * (rf0 * col_q), lane - r);
      m1[r] = mask_f(kq1[r] * (rf1 * col_q), lane - (8 + r));
      l0[r] = mask_f(kk0[r] * (rf0 * col_k), lane - r - 1);
      l1[r] = mask_f(kk1[r] * (rf1 * col_k), lane - (8 + r) - 1);
    }
  } else {
    // Both norms before beta and the decay, as in the off-diagonal blocks.
    const float col_b = b_col * col_mask;
    const float col_q = rq_col * col_mask;
    CUTE_UNROLL
    for (int r = 0; r < 8; ++r) {
      const float rk_r0 = sycl::group_broadcast(sg, rk_col, r);
      const float rk_r1 = sycl::group_broadcast(sg, rk_col, 8 + r);
      const float d0 = fast_expf(
          sycl::fmin(g_col - sycl::group_broadcast(sg, g_col, r), 0.0f));
      const float d1 = fast_expf(
          sycl::fmin(g_col - sycl::group_broadcast(sg, g_col, 8 + r), 0.0f));
      m0[r] = mask_f((kq0[r] * rk_r0) * (d0 * col_q), lane - r);
      m1[r] = mask_f((kq1[r] * rk_r1) * (d1 * col_q), lane - (8 + r));
      l0[r] = mask_f(((kk0[r] * rk_r0) * rk_col) * (d0 * col_b), lane - r - 1);
      l1[r] = mask_f(((kk1[r] * rk_r1) * rk_col) * (d1 * col_b),
                     lane - (8 + r) - 1);
    }
  }
  store_vnni_slot<SlotInSlm>(slot_ptr, GdnSlotLayout::kSlotMT, u, m0, m1);

  Vec8F32 d0, d1, bt0, bt1;
  invert_16x16_unit_upper_dpas(lane, l0, l1, d0, d1);
  CUTE_UNROLL
  for (int r = 0; r < 8; ++r) {
    bt0[r] = d0[r] * sycl::group_broadcast(sg, b_col, r);
    bt1[r] = d1[r] * sycl::group_broadcast(sg, b_col, 8 + r);
  }
  if (kb < 3) {
    XE_SLM_BLOCK_STORE<512>::copy(inv_hd + static_cast<size_t>(10 + kb) * 512,
                                  pack_2x8x16_to_dpas_a2(d0, d1));
  }
  if (kb > 0) {
    XE_SLM_BLOCK_STORE<512>::copy(inv_hd + static_cast<size_t>(u) * 512,
                                  pack_2x8x16_to_vnni(d0, d1));
  }
  store_vnni_slot<SlotInSlm>(slot_ptr, GdnSlotLayout::kSlotBT, u, bt0, bt1);
}

/* ---------------- 16x16 Unit-Upper Triangular Inverse ---------------- */

// Compute (I + L)^{-1} where L is strictly upper-triangular 16x16 in (l0, l1):
// exact FP32 4x4 + 8x8 diagonal blocks followed by a 2-DPAS Schur complement.
CUTE_DEVICE void invert_16x16_unit_upper_dpas(int lane, Vec8F32 const &l0,
                                              Vec8F32 const &l1, Vec8F32 &d0,
                                              Vec8F32 &d1) {
#ifdef __SYCL_DEVICE_ONLY__
  (void)lane;
  Vec8F32 u0;
  asm("{\n"
      ".decl INV_V0 v_type=G type=f num_elts=128 align=GRF alias=<%0, 0>\n"
      ".decl INV_V1 v_type=G type=f num_elts=128 align=GRF alias=<%1, 0>\n"
      ".decl INV_U0 v_type=G type=f num_elts=128 align=GRF alias=<%2, 0>\n"
      ".decl INV_L0 v_type=G type=f num_elts=128 align=GRF alias=<%3, 0>\n"
      ".decl INV_L1 v_type=G type=f num_elts=128 align=GRF alias=<%4, 0>\n"
      ".decl INV_U1 v_type=G type=f num_elts=128 align=GRF\n"
      ".decl INV_S  v_type=G type=f num_elts=128 align=GRF\n"
      "mul (M1_NM, 32) INV_U0(0,0)<1> INV_L0(0,0)<1;1,0> 0xbf800000:f\n"
      "mul (M1_NM, 32) INV_U0(2,0)<1> INV_L0(2,0)<1;1,0> 0xbf800000:f\n"
      "mul (M1_NM, 32) INV_U0(4,0)<1> INV_L0(4,0)<1;1,0> 0xbf800000:f\n"
      "mul (M1_NM, 32) INV_U0(6,0)<1> INV_L0(6,0)<1;1,0> 0xbf800000:f\n"
      "mul (M1_NM, 32) INV_U1(0,0)<1> INV_L1(0,0)<1;1,0> 0xbf800000:f\n"
      "mul (M1_NM, 32) INV_U1(2,0)<1> INV_L1(2,0)<1;1,0> 0xbf800000:f\n"
      "mul (M1_NM, 32) INV_U1(4,0)<1> INV_L1(4,0)<1;1,0> 0xbf800000:f\n"
      "mul (M1_NM, 32) INV_U1(6,0)<1> INV_L1(6,0)<1;1,0> 0xbf800000:f\n"
      "mov (M1_NM, 32) INV_V0(0,0)<1> 0x0:f\n"
      "mov (M1_NM, 32) INV_V0(2,0)<1> 0x0:f\n"
      "mov (M1_NM, 32) INV_V0(4,0)<1> 0x0:f\n"
      "mov (M1_NM, 32) INV_V0(6,0)<1> 0x0:f\n"
      "mov (M1_NM, 32) INV_V1(0,0)<1> 0x0:f\n"
      "mov (M1_NM, 32) INV_V1(2,0)<1> 0x0:f\n"
      "mov (M1_NM, 32) INV_V1(4,0)<1> 0x0:f\n"
      "mov (M1_NM, 32) INV_V1(6,0)<1> 0x0:f\n"
      "mov (M1_NM, 1) INV_V0(0,0)<1> 0x3f800000:f\n"
      "mov (M1_NM, 1) INV_V0(1,1)<1> 0x3f800000:f\n"
      "mov (M1_NM, 1) INV_V0(2,2)<1> 0x3f800000:f\n"
      "mov (M1_NM, 1) INV_V0(3,3)<1> 0x3f800000:f\n"
      "mov (M1_NM, 1) INV_V0(4,4)<1> 0x3f800000:f\n"
      "mov (M1_NM, 1) INV_V0(5,5)<1> 0x3f800000:f\n"
      "mov (M1_NM, 1) INV_V0(6,6)<1> 0x3f800000:f\n"
      "mov (M1_NM, 1) INV_V0(7,7)<1> 0x3f800000:f\n"
      "mov (M1_NM, 1) INV_V1(0,8)<1> 0x3f800000:f\n"
      "mov (M1_NM, 1) INV_V1(1,9)<1> 0x3f800000:f\n"
      "mov (M1_NM, 1) INV_V1(2,10)<1> 0x3f800000:f\n"
      "mov (M1_NM, 1) INV_V1(3,11)<1> 0x3f800000:f\n"
      "mov (M1_NM, 1) INV_V1(4,12)<1> 0x3f800000:f\n"
      "mov (M1_NM, 1) INV_V1(5,13)<1> 0x3f800000:f\n"
      "mov (M1_NM, 1) INV_V1(6,14)<1> 0x3f800000:f\n"
      "mov (M1_NM, 1) INV_V1(7,15)<1> 0x3f800000:f\n"
      "mov (M1_NM, 1) INV_V0(2,3)<1> INV_U0(2,3)<0;1,0>\n"
      "mov (M1_NM, 1) INV_V0(1,2)<1> INV_U0(1,2)<0;1,0>\n"
      "mov (M1_NM, 1) INV_V0(0,1)<1> INV_U0(0,1)<0;1,0>\n"
      "mul (M1_NM, 1) INV_S(0,0)<1> INV_U0(1,2)<0;1,0> INV_U0(2,3)<0;1,0>\n"
      "mul (M1_NM, 1) INV_S(0,1)<1> INV_U0(0,1)<0;1,0> INV_U0(1,2)<0;1,0>\n"
      "mul (M1_NM, 1) INV_S(0,2)<1> INV_U0(0,2)<0;1,0> INV_U0(2,3)<0;1,0>\n"
      "mov (M1_NM, 1) INV_V0(6,7)<1> INV_U0(6,7)<0;1,0>\n"
      "mov (M1_NM, 1) INV_V0(5,6)<1> INV_U0(5,6)<0;1,0>\n"
      "mov (M1_NM, 1) INV_V0(4,5)<1> INV_U0(4,5)<0;1,0>\n"
      "mul (M1_NM, 1) INV_S(1,0)<1> INV_U0(5,6)<0;1,0> INV_U0(6,7)<0;1,0>\n"
      "mul (M1_NM, 1) INV_S(1,1)<1> INV_U0(4,5)<0;1,0> INV_U0(5,6)<0;1,0>\n"
      "mul (M1_NM, 1) INV_S(1,2)<1> INV_U0(4,6)<0;1,0> INV_U0(6,7)<0;1,0>\n"
      "mov (M1_NM, 1) INV_V1(2,11)<1> INV_U1(2,11)<0;1,0>\n"
      "mov (M1_NM, 1) INV_V1(1,10)<1> INV_U1(1,10)<0;1,0>\n"
      "mov (M1_NM, 1) INV_V1(0,9)<1>  INV_U1(0,9)<0;1,0>\n"
      "mul (M1_NM, 1) INV_S(2,0)<1> INV_U1(1,10)<0;1,0> INV_U1(2,11)<0;1,0>\n"
      "mul (M1_NM, 1) INV_S(2,1)<1> INV_U1(0,9)<0;1,0>  INV_U1(1,10)<0;1,0>\n"
      "mul (M1_NM, 1) INV_S(2,2)<1> INV_U1(0,10)<0;1,0> INV_U1(2,11)<0;1,0>\n"
      "mov (M1_NM, 1) INV_V1(6,15)<1> INV_U1(6,15)<0;1,0>\n"
      "mov (M1_NM, 1) INV_V1(5,14)<1> INV_U1(5,14)<0;1,0>\n"
      "mov (M1_NM, 1) INV_V1(4,13)<1> INV_U1(4,13)<0;1,0>\n"
      "mul (M1_NM, 1) INV_S(3,0)<1> INV_U1(5,14)<0;1,0> INV_U1(6,15)<0;1,0>\n"
      "mul (M1_NM, 1) INV_S(3,1)<1> INV_U1(4,13)<0;1,0> INV_U1(5,14)<0;1,0>\n"
      "mul (M1_NM, 1) INV_S(3,2)<1> INV_U1(4,14)<0;1,0> INV_U1(6,15)<0;1,0>\n"
      "add (M1_NM, 1) INV_V0(1,3)<1>  INV_U0(1,3)<0;1,0>  INV_S(0,0)<0;1,0>\n"
      "add (M1_NM, 1) INV_V0(0,2)<1>  INV_U0(0,2)<0;1,0>  INV_S(0,1)<0;1,0>\n"
      "add (M1_NM, 1) INV_S(0,3)<1>   INV_U0(0,3)<0;1,0>  INV_S(0,2)<0;1,0>\n"
      "add (M1_NM, 1) INV_V0(5,7)<1>  INV_U0(5,7)<0;1,0>  INV_S(1,0)<0;1,0>\n"
      "add (M1_NM, 1) INV_V0(4,6)<1>  INV_U0(4,6)<0;1,0>  INV_S(1,1)<0;1,0>\n"
      "add (M1_NM, 1) INV_S(1,3)<1>   INV_U0(4,7)<0;1,0>  INV_S(1,2)<0;1,0>\n"
      "add (M1_NM, 1) INV_V1(1,11)<1> INV_U1(1,11)<0;1,0> INV_S(2,0)<0;1,0>\n"
      "add (M1_NM, 1) INV_V1(0,10)<1> INV_U1(0,10)<0;1,0> INV_S(2,1)<0;1,0>\n"
      "add (M1_NM, 1) INV_S(2,3)<1>   INV_U1(0,11)<0;1,0> INV_S(2,2)<0;1,0>\n"
      "add (M1_NM, 1) INV_V1(5,15)<1> INV_U1(5,15)<0;1,0> INV_S(3,0)<0;1,0>\n"
      "add (M1_NM, 1) INV_V1(4,14)<1> INV_U1(4,14)<0;1,0> INV_S(3,1)<0;1,0>\n"
      "add (M1_NM, 1) INV_S(3,3)<1>   INV_U1(4,15)<0;1,0> INV_S(3,2)<0;1,0>\n"
      "mad (M1_NM, 1) INV_V0(0,3)<1>  INV_U0(0,1)<0;1,0>  INV_V0(1,3)<0;1,0>  "
      "INV_S(0,3)<0;1,0>\n"
      "mad (M1_NM, 1) INV_V0(4,7)<1>  INV_U0(4,5)<0;1,0>  INV_V0(5,7)<0;1,0>  "
      "INV_S(1,3)<0;1,0>\n"
      "mad (M1_NM, 1) INV_V1(0,11)<1> INV_U1(0,9)<0;1,0>  INV_V1(1,11)<0;1,0> "
      "INV_S(2,3)<0;1,0>\n"
      "mad (M1_NM, 1) INV_V1(4,15)<1> INV_U1(4,13)<0;1,0> INV_V1(5,15)<0;1,0> "
      "INV_S(3,3)<0;1,0>\n"
      "mov (M1_NM, 32) INV_S(0,0)<1> INV_U0(0,0)<1;1,0>\n"
      "mov (M1_NM, 32) INV_S(2,0)<1> INV_U0(2,0)<1;1,0>\n"
      "mov (M1_NM, 32) INV_S(4,0)<1> INV_U1(0,0)<1;1,0>\n"
      "mov (M1_NM, 32) INV_S(6,0)<1> INV_U1(2,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_S(0,0)<1> INV_U0(1,0)<1;1,0> INV_V0(0,1)<0;1,0>  "
      "INV_S(0,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_S(1,0)<1> INV_U0(2,0)<1;1,0> INV_V0(1,2)<0;1,0>  "
      "INV_S(1,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_S(2,0)<1> INV_U0(3,0)<1;1,0> INV_V0(2,3)<0;1,0>  "
      "INV_S(2,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_S(4,0)<1> INV_U1(1,0)<1;1,0> INV_V1(0,9)<0;1,0>  "
      "INV_S(4,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_S(5,0)<1> INV_U1(2,0)<1;1,0> INV_V1(1,10)<0;1,0> "
      "INV_S(5,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_S(6,0)<1> INV_U1(3,0)<1;1,0> INV_V1(2,11)<0;1,0> "
      "INV_S(6,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_S(0,0)<1> INV_U0(2,0)<1;1,0> INV_V0(0,2)<0;1,0>  "
      "INV_S(0,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_S(1,0)<1> INV_U0(3,0)<1;1,0> INV_V0(1,3)<0;1,0>  "
      "INV_S(1,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_S(4,0)<1> INV_U1(2,0)<1;1,0> INV_V1(0,10)<0;1,0> "
      "INV_S(4,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_S(5,0)<1> INV_U1(3,0)<1;1,0> INV_V1(1,11)<0;1,0> "
      "INV_S(5,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_S(0,0)<1> INV_U0(3,0)<1;1,0> INV_V0(0,3)<0;1,0>  "
      "INV_S(0,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_S(4,0)<1> INV_U1(3,0)<1;1,0> INV_V1(0,11)<0;1,0> "
      "INV_S(4,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_V0(0,0)<1> INV_V0(4,0)<1;1,0> INV_S(0,4)<0;1,0>  "
      "INV_V0(0,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_V0(1,0)<1> INV_V0(4,0)<1;1,0> INV_S(1,4)<0;1,0>  "
      "INV_V0(1,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_V0(2,0)<1> INV_V0(4,0)<1;1,0> INV_S(2,4)<0;1,0>  "
      "INV_V0(2,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_V0(3,0)<1> INV_V0(4,0)<1;1,0> INV_S(3,4)<0;1,0>  "
      "INV_V0(3,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_V1(0,0)<1> INV_V1(4,0)<1;1,0> INV_S(4,12)<0;1,0> "
      "INV_V1(0,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_V1(1,0)<1> INV_V1(4,0)<1;1,0> INV_S(5,12)<0;1,0> "
      "INV_V1(1,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_V1(2,0)<1> INV_V1(4,0)<1;1,0> INV_S(6,12)<0;1,0> "
      "INV_V1(2,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_V1(3,0)<1> INV_V1(4,0)<1;1,0> INV_S(7,12)<0;1,0> "
      "INV_V1(3,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_V0(0,0)<1> INV_V0(5,0)<1;1,0> INV_S(0,5)<0;1,0>  "
      "INV_V0(0,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_V0(1,0)<1> INV_V0(5,0)<1;1,0> INV_S(1,5)<0;1,0>  "
      "INV_V0(1,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_V0(2,0)<1> INV_V0(5,0)<1;1,0> INV_S(2,5)<0;1,0>  "
      "INV_V0(2,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_V0(3,0)<1> INV_V0(5,0)<1;1,0> INV_S(3,5)<0;1,0>  "
      "INV_V0(3,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_V1(0,0)<1> INV_V1(5,0)<1;1,0> INV_S(4,13)<0;1,0> "
      "INV_V1(0,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_V1(1,0)<1> INV_V1(5,0)<1;1,0> INV_S(5,13)<0;1,0> "
      "INV_V1(1,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_V1(2,0)<1> INV_V1(5,0)<1;1,0> INV_S(6,13)<0;1,0> "
      "INV_V1(2,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_V1(3,0)<1> INV_V1(5,0)<1;1,0> INV_S(7,13)<0;1,0> "
      "INV_V1(3,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_V0(0,0)<1> INV_V0(6,0)<1;1,0> INV_S(0,6)<0;1,0>  "
      "INV_V0(0,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_V0(1,0)<1> INV_V0(6,0)<1;1,0> INV_S(1,6)<0;1,0>  "
      "INV_V0(1,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_V0(2,0)<1> INV_V0(6,0)<1;1,0> INV_S(2,6)<0;1,0>  "
      "INV_V0(2,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_V0(3,0)<1> INV_V0(6,0)<1;1,0> INV_S(3,6)<0;1,0>  "
      "INV_V0(3,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_V1(0,0)<1> INV_V1(6,0)<1;1,0> INV_S(4,14)<0;1,0> "
      "INV_V1(0,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_V1(1,0)<1> INV_V1(6,0)<1;1,0> INV_S(5,14)<0;1,0> "
      "INV_V1(1,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_V1(2,0)<1> INV_V1(6,0)<1;1,0> INV_S(6,14)<0;1,0> "
      "INV_V1(2,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_V1(3,0)<1> INV_V1(6,0)<1;1,0> INV_S(7,14)<0;1,0> "
      "INV_V1(3,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_V0(0,0)<1> INV_V0(7,0)<1;1,0> INV_S(0,7)<0;1,0>  "
      "INV_V0(0,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_V0(1,0)<1> INV_V0(7,0)<1;1,0> INV_S(1,7)<0;1,0>  "
      "INV_V0(1,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_V0(2,0)<1> INV_V0(7,0)<1;1,0> INV_S(2,7)<0;1,0>  "
      "INV_V0(2,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_V0(3,0)<1> INV_V0(7,0)<1;1,0> INV_S(3,7)<0;1,0>  "
      "INV_V0(3,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_V1(0,0)<1> INV_V1(7,0)<1;1,0> INV_S(4,15)<0;1,0> "
      "INV_V1(0,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_V1(1,0)<1> INV_V1(7,0)<1;1,0> INV_S(5,15)<0;1,0> "
      "INV_V1(1,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_V1(2,0)<1> INV_V1(7,0)<1;1,0> INV_S(6,15)<0;1,0> "
      "INV_V1(2,0)<1;1,0>\n"
      "mad (M1_NM, 16) INV_V1(3,0)<1> INV_V1(7,0)<1;1,0> INV_S(7,15)<0;1,0> "
      "INV_V1(3,0)<1;1,0>\n"
      "}\n"
      : "=rw"(d0), "=rw"(d1), "=rw"(u0)
      : "rw"(l0), "rw"(l1));

  DpasA a_top;
  Vec4U32 b1_lo, b2_hi;
  pack_8x16_to_dpas_a(a_top, d0);
  pack_8x16_to_bf16x2(b1_lo, u0);
  Vec8U32 b1 = {b1_lo[0], b1_lo[1], b1_lo[2], b1_lo[3], 0u, 0u, 0u, 0u};
  Vec8F32 t_mid;
  DpasAtom::fma(t_mid, a_top, b1);

  pack_8x16_to_bf16x2(b2_hi, d1);
  Vec8U32 b2 = {0u, 0u, 0u, 0u, b2_hi[0], b2_hi[1], b2_hi[2], b2_hi[3]};
  pack_8x16_to_dpas_a(a_top, t_mid);
  DpasAtom::fma(d0, a_top, b2, d0);
#else
  (void)lane;
  (void)l0;
  (void)l1;
  (void)d0;
  (void)d1;
#endif
}

} // namespace deepklox::gdn::prefill_common
