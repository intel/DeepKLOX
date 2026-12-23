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
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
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
 *
 **************************************************************************************************/

#pragma once

/*! \file
 *  \brief Device building blocks of the single-launch GDN chunked prefill
 *  (xe35_single_launch_prefill_kernels.hpp): its types and constants, the
 *  flag words that order its sub-groups through SLM, the q/k tile loads and
 *  the per-chunk gates. */

#include <sycl/ext/oneapi/experimental/clock.hpp>
#include <sycl/sycl.hpp>

#include <cutlass/numeric_conversion.h>

#include "gdn/kernels/gdn_attention/xe35_chunk_gated_delta_rule_kernels.hpp"
#include "gdn/kernels/gdn_attention/xe35_single_launch_prefill.hpp"
#include <cute/atom/copy_traits_xe_load_store.hpp>

namespace deepklox::gdn::single_launch::detail {

using namespace cute;
using deepklox::gdn::detail::GateSource;
using deepklox::gdn::detail::narrow_from_float;
using deepklox::gdn::detail::RawBVec;
using deepklox::gdn::detail::SeqStarts;

using T = cutlass::bfloat16_t;

/* The two-launch path's chunk, sub-group size and norm epsilon. */
constexpr int kC = deepklox::gdn::detail::chunk_size;
constexpr int kLanes = deepklox::gdn::detail::sub_group_size;
constexpr float kEps = deepklox::gdn::detail::eps;
static_assert(kC == kChunkTokens && kLanes == 16,
              "the work split assumes 64-token chunks and 16 lanes");
constexpr int kDk = kHeadKDim;
constexpr int kDv = kHeadVDim;
constexpr int kCols = 16; // value columns per consumer sub-group
/* Sub-group clock ticks between two polls of a flag word: a shorter period
 * slows large batches. G = 3 uses a longer consumer wait on readyA/readyB
 * because 24 consumer sub-groups poll while producers prepare each chunk. */
constexpr uint64_t kPollTicks = 512;
constexpr uint64_t kG3ConsPollTicks = 4096;
/* uint32 words per 64 B line: flag words sit one line apart. */
constexpr int kLine = kStoreLineBytes / 4;

using FlagPtr = sycl::decorated_local_ptr<uint32_t>::pointer;
using VFlagPtr = volatile std::remove_pointer_t<FlagPtr> *;
using LocalU32 = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                  sycl::memory_scope::work_group,
                                  sycl::access::address_space::local_space>;

/* Single-sub-group DPAS tilings (M, N, K). */
using Atom = MMA_Atom<XE_DPAS_TT<8, float, T>>;
template <int M, int N, int K>
using SgMMA = typename TiledMMAHelper<
    Atom, Layout<Shape<Int<M>, Int<N>, Int<K>>>,
    Layout<Shape<_1, _1, _1>, Stride<_1, _1, _0>>>::TiledMMA;
using MMA32 = SgMMA<16, 32, 32>; // K.S, Q.S, K.K^T, K.Q^T
using MMA64 = SgMMA<16, 32, 64>; // U, O, state update
using MMA16 = SgMMA<16, 16, 16>; // inverse, diagonal quadrants
using MMAQ = SgMMA<32, 32, 32>;  // inverse, off-diagonal quadrant

/* The conv front end of the Conv instances (see
 * xe35_single_launch_prefill_conv.hpp): causal_conv1d_fn's arguments, plus
 * the work-groups' chunk rings. */
struct ConvIn {
  const T *x;    // mixed_qkv, [x_rows, x_row]: q, k, v channels
  int64_t x_row; // in elements
  int x_rows;
  const T *w;    // tap-major [width][dim]
  const T *bias; // [dim], or null
  T *state;      // conv history: slot s, tap j, channel c at
                 // s * st_slot + j * st_tap + c
  int64_t st_slot;
  int64_t st_tap;
  int num_slots;
  const int *slots;     // [N] slot of sequence s, or null (slot s)
  const bool *has_init; // [N] history read, or null (every sequence)
  const T *ba;          // mixed_ba, [x_rows, ba_row]: b of each V head, then a
  int64_t ba_row;
  T *ring;
  int dim;
  int act; // kConvActNone or kConvActSilu
  /* q/k tiles per producer, 4 bits each (producer i at bit 4 i): K-side
   * 0 .. 11, then heads; a producer's tiles follow the ones before it. */
  uint64_t split;
  int n_kprod; // K-side producers with tiles (counts per ring slot)
  int n_hprod; // head producers with tiles
};

/* The problem as the device code reads it. */
struct Problem {
  const T *q;
  const T *k;
  const T *v;
  GateSource<T> gate;
  SeqStarts starts;
  /* The state pools, in the kernel instance's state type (fp32 or bf16; the
   * consumers read and write them). */
  const void *state_in; // null: zeros
  /* [N]: false starts sequence s from zeros; null: every sequence reads
   * state_in. */
  const bool *has_initial_state;
  void *state_out;
  int64_t state_stride_0;
  T *o;
  int hk, hv;
  bool prenorm;
  /* r_q = q_scale / |q| in the kernel's norm, or q_scale itself (the output
   * scale) for prenormalized q. q_scale is the scale's magnitude: a negative
   * scale is applied as a sign flip of each fp32 output value, so the matrix
   * products see the same operands for +s and -s and the output negates
   * exactly, as the two-launch path's. */
  float q_scale;
  bool negate_o;
  /* State checkpoints (Ckpt instances only): the fp32 state of sequence s
   * after every ckpt_every of its tokens, the j-th at row ckpt_cu_starts[s] + j
   * of ckpt_state, for rows in [0, ckpt_rows) below ckpt_cu_starts[s + 1].
   * The Bf16Rows instance stores bf16 rows there. */
  float *ckpt_state;
  const int64_t *ckpt_cu_starts;
  int64_t ckpt_rows;
  int ckpt_every;
  ConvIn conv; // Conv instances only
};

/* ---------------- sync ---------------- */

/* Acquire over SLM only: every hand-off lives in SLM, so global memory needs
 * no ordering here (atomic_fence would add a UGM fence). The release side is
 * the flag write itself (an SLM atomic with release order), which compiles to
 * one SLM fence before the atomic; a separate SLM-only release fence followed
 * by a relaxed atomic is dropped by the compiler. */
CUTE_DEVICE void slm_fence_acquire() {
#if defined(__SYCL_DEVICE_ONLY__)
  __spirv_MemoryBarrier(
      __spv::Scope::Workgroup,
      static_cast<uint32_t>(__spv::MemorySemanticsMask::Acquire |
                            __spv::MemorySemanticsMask::WorkgroupMemory));
#endif
}

template <uint64_t Ticks = kPollTicks> CUTE_DEVICE void poll_backoff() {
  namespace syclex = sycl::ext::oneapi::experimental;
  const uint64_t t0 = syclex::clock<syclex::clock_scope::sub_group>();
  while (syclex::clock<syclex::clock_scope::sub_group>() - t0 < Ticks) {
  }
}

/* The waits read the flag words with a volatile 32-bit load, ordered by the
 * SLM acquire fence after the loop; the writers raise them with SLM release
 * atomics (publish, the done count). A sycl::atomic_ref load of the same word
 * would be formally cleaner, but the compiler lowers it to an SLM atomic
 * read-modify-write on every poll, which makes the polls costly, so the plain
 * load is used on purpose. */

/* Spin until the word, read on lane 0, is at least `want` for the whole
 * sub-group, then acquire: the reads after it see what the writer published. */
template <class SubGroup>
CUTE_DEVICE void wait_at_least(SubGroup const &sg, int lane, FlagPtr w,
                               uint32_t want) {
  while (true) {
    uint32_t x = 0;
    if (lane == 0)
      x = *reinterpret_cast<VFlagPtr>(w);
    if (sycl::group_broadcast(sg, x, 0) >= want)
      break;
    poll_backoff();
  }
  slm_fence_acquire();
}
/* The same for two words. */
template <uint64_t Ticks = kPollTicks, class SubGroup>
CUTE_DEVICE void wait_both_at_least(SubGroup const &sg, int lane, FlagPtr a,
                                    FlagPtr b, uint32_t want) {
  while (true) {
    uint32_t ok = 0;
    if (lane == 0) {
      const uint32_t xa = *reinterpret_cast<VFlagPtr>(a);
      const uint32_t xb = *reinterpret_cast<VFlagPtr>(b);
      ok = (xa >= want) & (xb >= want);
    }
    if (sycl::group_broadcast(sg, ok, 0) != 0)
      break;
    poll_backoff<Ticks>();
  }
  slm_fence_acquire();
}

/* Raise a single-writer word after this sub-group's own SLM writes. All lanes
 * are one hardware thread, so the sub-group barrier only states the order. */
template <class SubGroup>
CUTE_DEVICE void publish(SubGroup const &sg, int lane, FlagPtr w,
                         uint32_t value) {
  sycl::group_barrier(sg);
  if (lane == 0)
    LocalU32(*w).store(value, sycl::memory_order::release);
}

/* ---------------- small helpers ---------------- */

/* Eight fp32 values of each lane (src(i0 .. i0 + 7)) to bf16 (dst(j0 ..
 * j0 + 7)) with CUTLASS's Xe converter: four SIMD32 `mov :bf` from eight
 * GRFs to four, round to nearest even as narrow_from_float. The fragments'
 * eight-value runs sit in consecutive registers, so the converter works in
 * place. The host pass gets the scalar form. */
template <class Src, class Dst, class F>
CUTE_DEVICE void narrow8(Src const &src, int i0, Dst &dst, int j0, F &&scale) {
#if defined(__SYCL_DEVICE_ONLY__)
  intel::vector_t<float, 8> in;
  CUTE_UNROLL
  for (int k = 0; k < 8; ++k)
    in[k] = scale(i0 + k, src(i0 + k));
  intel::vector_t<uint16_t, 8> out;
  cutlass::NumericConverter<
      cutlass::bfloat16_t, float,
      cutlass::FloatRoundStyle::round_to_nearest>::convert(in, out);
  CUTE_UNROLL
  for (int k = 0; k < 8; ++k)
    dst(j0 + k) = sycl::bit_cast<T>(uint16_t(out[k]));
#else
  CUTE_UNROLL
  for (int k = 0; k < 8; ++k)
    dst(j0 + k) = narrow_from_float<T>(scale(i0 + k, src(i0 + k)));
#endif
}

/* B operand (N = tokens, K = dk) of a row-major (tokens, dk) bf16 tile: the
 * d32-transposed 2D load + reorder, as launch 1's K.K^T B operand. */
template <class Mma, class GT, class BFrag>
CUTE_DEVICE void load_B_tile(Mma const &mma, GT const &G, int n_tile,
                             int k_tile, BFrag &tCrB, int lane) {
  Tensor cG = make_identity_tensor(G.shape());
  Tensor gB =
      local_tile(cG, select<1, 2>(mma.tile_mnk()), make_coord(n_tile, k_tile));
  auto copy_b = get_block_2d_copy_B<void>(mma, G);
  auto thr = copy_b.get_slice(lane);
  auto tBrB = thr.partition_sg_fragment_D(gB);
  copy(copy_b, thr.partition_S(gB), tBrB);
  reorder(tBrB, tCrB);
}
/* load_B_tile with a copy built once by the caller (get_block_2d_copy_B over
 * the same G), so the 2D payload is not rebuilt per tile. */
template <class Mma, class Copy, class GT, class BFrag>
CUTE_DEVICE void load_B_tile_with(Mma const &mma, Copy const &copy_b,
                                  GT const &G, int n_tile, int k_tile,
                                  BFrag &tCrB, int lane) {
  Tensor cG = make_identity_tensor(G.shape());
  Tensor gB =
      local_tile(cG, select<1, 2>(mma.tile_mnk()), make_coord(n_tile, k_tile));
  auto thr = copy_b.get_slice(lane);
  auto tBrB = thr.partition_sg_fragment_D(gB);
  copy(copy_b, thr.partition_S(gB), tBrB);
  reorder(tBrB, tCrB);
}
template <class Mma, class GT, class AFrag>
CUTE_DEVICE void load_A_tile(Mma const &mma, GT const &G, int m_tile,
                             int k_tile, AFrag &tCrA, int lane) {
  Tensor cG = make_identity_tensor(G.shape());
  Tensor gA =
      local_tile(cG, select<0, 2>(mma.tile_mnk()), make_coord(m_tile, k_tile));
  auto copy_a = get_block_2d_copy_A<void>(mma, G);
  auto thr = copy_a.get_slice(lane);
  auto tArA = thr.partition_sg_fragment_D(gA);
  copy(copy_a, thr.partition_S(gA), tArA);
  reorder(tArA, tCrA);
}

/* Fragment I of four, chosen at compile time, so every register index stays
 * a compile-time one. */
template <int I, class F0, class F1, class F2, class F3>
CUTE_DEVICE auto &pick4(F0 &f0, F1 &f1, F2 &f2, F3 &f3) {
  if constexpr (I == 0)
    return f0;
  else if constexpr (I == 1)
    return f1;
  else if constexpr (I == 2)
    return f2;
  else
    return f3;
}

/* One lane's 32 B run in global memory (default cached). */
CUTE_DEVICE RawBVec ld_run(const T *p) {
  return *reinterpret_cast<const RawBVec *>(p);
}
/* The same run cached in L1 only: no L2 allocation for data read once. */
CUTE_DEVICE RawBVec ld_run_l1(const T *p) {
  RawBVec r;
  XE_LOAD<RawBVec, RawBVec, XeLoadCachePolicy::kCA_UC_UC>::copy(
      *reinterpret_cast<const RawBVec *>(p), r);
  return r;
}
/* The low and the high bf16 of a word, widened to fp32. */
CUTE_DEVICE float bf_lo(uint32_t w) { return sycl::bit_cast<float>(w << 16); }
CUTE_DEVICE float bf_hi(uint32_t w) {
  return sycl::bit_cast<float>(w & 0xffff0000u);
}

/* (rows, 128) row-major view of a chunk of q or k (rows real tokens, the rest
 * of the 64 read as zeros by the 2D block loads). */
CUTE_DEVICE auto chunk_rows_view(const T *p, int rows, int64_t row_stride) {
  return make_tensor(
      make_gmem_ptr(p),
      make_layout(make_shape(rows, Int<kDk>{}), make_stride(row_stride, _1{})));
}

/* A chunk's gates, lane = token 16 j + lane: the chunk-local inclusive cumsum
 * a of the log decays and, when asked, beta. Padding rows (>= rows) add 0 to
 * the cumsum, so a[3] on lane 15 is g_last of the chunk's last real token, and
 * get beta 0. */
template <bool Conv = false, class SubGroup>
CUTE_DEVICE void chunk_gates(SubGroup const &sg, int lane, Problem const &p,
                             int hv, float coeff, float bias, int64_t tok0,
                             int rows, float (&a)[4], float *beta) {
  /* GateSource::index is 32-bit: prefill_supported keeps T * Hv in int. */
  float raw[4], braw[4];
  CUTE_UNROLL
  for (int j = 0; j < 4; ++j) {
    const int e = 16 * j + lane;
    const int tok = static_cast<int>(tok0) + (e < rows ? e : 0);
    if constexpr (Conv) {
      // The bf16 gates widen exactly, as the conv kernel's copy of them.
      const T *row = p.conv.ba + int64_t(tok) * p.conv.ba_row;
      raw[j] = static_cast<float>(row[p.hv + hv]);
      if (beta != nullptr)
        braw[j] = static_cast<float>(row[hv]);
    } else {
      raw[j] = p.gate.a[p.gate.index(tok, hv)];
      if (beta != nullptr)
        braw[j] = p.gate.b[p.gate.index(tok, hv)];
    }
  }
  float carry = 0.0f;
  CUTE_UNROLL
  for (int j = 0; j < 4; ++j) {
    const bool real = 16 * j + lane < rows;
    const float lg = real ? p.gate.log_gate(raw[j], coeff, bias) : 0.0f;
    const float s =
        sycl::inclusive_scan_over_group(sg, lg, sycl::plus<float>()) + carry;
    a[j] = s;
    carry = sycl::group_broadcast(sg, s, 15);
    if (beta != nullptr) {
      const float bt = p.gate.precomputed
                           ? braw[j]
                           : deepklox::gdn::detail::sigmoid_beta(braw[j]);
      beta[j] = real ? bt : 0.0f;
    }
  }
}

/* Values src(i0) .. src(i0 + 15) narrowed to T, as 8 dwords (value 2 j in
 * the low half of dword j): one narrowing mov per value and a register
 * reinterpretation. The G = 2 heads pack with it (kRun); the G = 1 and G = 3
 * heads keep the pairs. */
template <class Src> CUTE_DEVICE RawBVec narrow_run(Src const &src, int i0) {
  T t[16];
  CUTE_UNROLL
  for (int i = 0; i < 16; ++i)
    t[i] = narrow_from_float<T>(src(i0 + i));
  RawBVec w;
  __builtin_memcpy(&w, t, sizeof(w));
  return w;
}

/* C fragment -> packed DPAS B operand in registers: the first half of
 * store_C_frag_slm_B with the 32 B run kept in registers. C is (Mc rows = B's
 * k, 16 * NA cols = B's n) with value v = m + Mc * (n / 16); B is (8 dwords,
 * NA n-atoms, KA k-atoms), dword j of k-atom ka = rows (16 ka + 2 j, + 1).
 * `c_off` / `c_rows` select a sub-block; kRun packs each 16-row run with
 * narrow_run. */
template <int NA, int KA, bool kRun = false, class CF>
CUTE_DEVICE void pack_C_frag_B(CF const &C, int c_rows, int c_off,
                               uint32_t (&B)[8 * NA * KA]) {
  CUTE_UNROLL
  for (int ka = 0; ka < KA; ++ka) {
    CUTE_UNROLL
    for (int na = 0; na < NA; ++na) {
      if constexpr (kRun) {
        const RawBVec w = narrow_run(C, c_off + 16 * ka + c_rows * na);
        __builtin_memcpy(&B[8 * na + 8 * NA * ka], &w, sizeof(w));
      } else {
        CUTE_UNROLL
        for (int j = 0; j < 8; ++j) {
          const int r = 16 * ka + 2 * j;
          T lo = narrow_from_float<T>(C(c_off + r + c_rows * na));
          T hi = narrow_from_float<T>(C(c_off + r + 1 + c_rows * na));
          uint16_t l = 0, h = 0;
          __builtin_memcpy(&l, &lo, 2);
          __builtin_memcpy(&h, &hi, 2);
          B[j + 8 * na + 8 * NA * ka] = uint32_t(l) | (uint32_t(h) << 16);
        }
      }
    }
  }
}

} // namespace deepklox::gdn::single_launch::detail
