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
 *  \brief Single-launch GDN chunked prefill for Xe3P: one work-group of 32
 *  sub-groups per unit, a (sequence, K head, group of G V heads), with G = 3
 *  at V/K head ratio 3 and G = 2 at ratios 2, 4 and 8. The work-group walks
 *  the unit's 64-token chunks in order; each sub-group has one role.
 *
 *  Roles (sub-group id):
 *    0 .. 8G-1     consumers, 8 per V head ("chain"): sub-group col holds
 *                  S^T for the 16 value columns 16 col .. 16 col + 15 in fp32
 *                  (registers at G = 3, SLM at G = 2) from the unit's first
 *                  chunk to its last, and runs the chunk update below;
 *    8G .. 10G-1   head producers, two per chain (side A, side B): they turn
 *                  the K-side scratch into the chain's ring slot for a chunk:
 *                  (L^-1 diag beta)^T and O2^T as bf16 B tiles, and the
 *                  per-token factors f1, f2, f3 and e^g_last;
 *    10G .. 31     K-side producers: what every V head of the K head shares
 *                  (K.K^T, with r_k from its diagonal, K.Q^T, and r_q) into a
 *                  two-deep K-side scratch, and the heads' gates.
 *  The producers prepare the next chunks while the consumers run the current
 *  one. Which producer applies the masks, makes the gates or computes which
 *  K.Q^T fragment depends on G: see SlmLayout.
 *
 *  Math per chunk, in the transposed form (a consumer holds S^T):
 *    (K S)^T = S^T K^T, (Q S)^T = S^T Q^T
 *    delta^T = V^T - (K S)^T diag(f1),           f1 = e^a r_k
 *    U^T     = delta^T (L^-1 diag beta)^T
 *    O^T     = (Q S)^T diag(f2) + U^T O2^T,      f2 = r_q e^a
 *    S^T     = e^g_last S^T + U^T diag(f3) K,    f3 = r_k e^(g_last - a)
 *  with L = I + tril(diag(beta) (r_k r_k^T . e^min(a_m - a_n, 0) . K K^T), -1)
 *  and O2 = tril(r_q r_k^T . e^min(a_m - a_n, 0) . Q K^T), a the chunk-local
 *  cumsum of the log decays. Every decay factor is at most 1 and is computed
 *  once per element for both masks; at G = 2, while the chunk's decay
 *  a[0] - a[63] is at most 127 nats, a stays above -256 and r_k, r_q and
 *  beta are in range, as a row factor times a column factor (see mask_frag).
 *  r_k = 1 / sqrt(|k|^2 + eps) with |k|^2 the K.K^T diagonal,
 * as on the two-launch path; r_q = scale / sqrt(|q|^2 + eps) from q's rows (for
 *  prenormalized q/k, r_k = 1 and r_q = |scale|). Operands are bf16 and every
 *  product accumulates in fp32. Where it rounds to bf16 differs from the
 *  two-launch path: beta is folded into the bf16 (L^-1 diag beta)^T tile, U is
 *  rounded once for the output and again after f3 for the state update, the
 *  masks are applied in fp32 before one rounding, and the inverse rounds per
 *  16 x 16 and 32 x 32 block step.
 *
 *  Every hand-off is in SLM. Every flag word sits on its own 64 B line and has
 *  one writer (the "done" count one increment per consumer), which raises it
 *  with a release after its own SLM writes; readers poll on lane 0 with a
 *  volatile load and take an acquire fence. The exception, the two range
 *  words (kRange), share a line, and lane 0 of any K-side producer may store
 *  the same value there, atomically, before its own release. No work-group
 *  barrier runs after the start, and no flag is waited on across work-groups.
 *
 *  The state is fp32 on chip whatever its type in memory (StateT, fp32 or
 *  bf16): a bf16 initial state widens exactly, and a bf16 final state is
 *  rounded once, at its store, as on the two-launch path.
 *
 *  Global stores: at G = 3 O goes through a 64 x 32 SLM tile per pair of
 *  consumers, so each 2D store row is one whole 64 B line; at G = 2 each
 *  consumer stores its 32 B half lines from registers (kDirectO); at G = 1
 *  O still goes through the SLM pair tiles. The final state, and in the Ckpt
 *  instances the state at each checkpoint, is stored as one contiguous
 *  message per row or 16-column half (bf16 rows: per row). */

#include <cmath>
#include <type_traits>

#include <sycl/sycl.hpp>

#include "gdn/kernels/gdn_attention/xe35_single_launch_prefill_common.hpp"
#include "gdn/kernels/gdn_attention/xe35_single_launch_prefill_conv.hpp"
#include "register_policy.h"
#include "sycl_launch.h"

namespace deepklox::gdn::single_launch::detail {

using namespace cute;
using deepklox::gdn::detail::kSlmBAtomBytes;
using deepklox::gdn::detail::kSlmBNBlockBytes;
using deepklox::gdn::detail::kSlmBTileBytes;
using deepklox::gdn::detail::load_B_raw_slm;
using deepklox::gdn::detail::PackedBFrag;
using deepklox::gdn::detail::SlmPtr;
using deepklox::gdn::detail::store_C_frag_slm_B;
using deepklox::gdn::detail::widen_to_float;

constexpr int kSGs = 32; // one work-group fills an Xe-core at 512 registers
constexpr int kWgSize = kSGs * kLanes;
constexpr int kChainSGs = kDv / kCols;  // 8 consumers per chain
constexpr int kFragBytes = 16 * 32 * 4; // one 16 x 32 fp32 fragment
constexpr int kFrags = 6;               // upper 64 x 64 product: F0..F5
/* The SLM of one Xe-core, the most a work-group can take. */
constexpr int kXeCoreSlmBytes = 384 * 1024;
/* log2(e): native::exp(t) is exp2(t * log2(e)). */
constexpr float kLog2e = 0x1.715476p+0f;
/* K-side tasks per chunk: 6 K.K^T fragments (the four with a diagonal block
 * also give r_k of its 16 rows), 6 K.Q^T fragments, kNormTasks blocks of 16 q
 * row factors, then one gate task per V head (skipped when gates_on_heads). */
constexpr int kNormTasks = kC / 16;
constexpr int kTaskKQ = kFrags;
constexpr int kTaskNorm = 2 * kFrags;
constexpr int kTaskGate = kTaskNorm + kNormTasks;

/* A head's gates of a chunk in SLM: the cumsum a, then beta, kC fp32 each. */
constexpr int kHeadGateBytes = 2 * kC * 4;

/* Ring slot of a chain: L^-1 and O2 as lane-blocked 64x64 bf16 B tiles, the
 * per-token vectors, and side A's P = Q0^-1 U_TR for side B (32 x 32 fp32;
 * side B negates it). */
constexpr int kSlotLinv = 0;
constexpr int kSlotO2 = kSlmBTileBytes;
constexpr int kSlotF1 = 2 * kSlmBTileBytes; // e^a r_k            (delta)
constexpr int kSlotF2 = kSlotF1 + kC * 4;   // r_q e^a            (output)
constexpr int kSlotF3 = kSlotF2 + kC * 4;   // r_k e^(g_last - a) (state)
constexpr int kSlotMisc = kSlotF3 + kC * 4; // e^g_last
constexpr int kSlotHand = kSlotMisc + kC * 4;
constexpr int kHandBytes = 32 * 32 * 4;
constexpr int kSlotBytes = kSlotHand + kHandBytes;
/* O pair tiles of a chain: 4 pairs x 2 buffers x (64 tokens x 32 bf16). */
constexpr int kOTileBytes = kC * 32 * 2;
constexpr int kChainOBytes = (kChainSGs / 2) * 2 * kOTileBytes;
/* K-side scratch (one buffer per chunk parity): fp32 fragments of K.K^T and
 * K.Q^T, r_k, r_q, then each head's gates (kHeadGateBytes apart). */
constexpr int kKsKK = 0;
constexpr int kKsKQ = kFrags * kFragBytes;
constexpr int kKsRk = 2 * kFrags * kFragBytes;
constexpr int kKsRq = kKsRk + kC * 4;
constexpr int kKsGates = kKsRq + kC * 4;
/* A head producer's own fp32 copies of its L^T fragments (head h: 6). */
constexpr int kLtBytes = kFrags * kFragBytes;
/* A consumer's fp32 state in SLM (kSlmState): its four 16 x 32 tiles. */
constexpr int kStateBytes = 4 * kFragBytes;
/* Blocks (2,0) and (3,0) of a lane-blocked tile (k-atoms 2 and 3, the first
 * two 16-column blocks): zero in both slot tiles, written once at kernel
 * start. */
constexpr int kZeroRun0 = 2 * kSlmBAtomBytes;
constexpr int kZeroRun1 = 3 * kSlmBAtomBytes;
constexpr int kZeroRunBytes = 2 * kSlmBNBlockBytes;

/* Head producers' fragments (see mask_frag, diag_block, step2). Side A
 * masks F0-F2 and inverts quadrant 0 (F0, F1); side B masks F3-F5 (F3 first,
 * since side A's step 3 reads it) and inverts quadrant 1 (F4, F5). When the
 * K-side producers mask (kSideMasks), side A reads F0-F3 and side B F4, F5. */
constexpr int kMasksPerSide = 3;
constexpr int kSideBFirstMask = 3;
constexpr int kSideBFirstDiag = 4;
constexpr int kSideAMaskReads = 4;
constexpr int kSideBMaskReads = 2;

/* The work-group's SLM, region by region, for G chains and R ring slots per
 * chain. The choices that depend on G, all but kDirectO made to balance the
 * sub-groups' work per chunk:
 *   kSideMasks  (G <= 2) the K-side producers apply the masks, one fragment
 *               each, into the chain's L^T copy of the chunk's parity; at
 *               G = 3 the head producers do.
 *   kSlmState   (G <= 2) each consumer keeps its fp32 state in SLM, and the
 *               registers that frees hold four B tiles of Q.S in flight (see
 *               ks_half); at G = 3 the state stays in registers, since its 24
 *               consumers' states (8 KiB each) do not fit in the SLM left.
 *   kHeadKQ     (G = 3) side A of chain h computes K.Q^T fragment F h (F0-F2,
 *               the ones its masks read), the K-side producers F3-F5.
 *   gates_on_heads (G = 3 with gates computed in-kernel from raw a and b)
 *               each head producer makes its own head's gates.
 *   kDirectO    (G = 2) each consumer stores its O rows straight to global
 *               memory, with no SLM pair tiles: the SLM they free goes to L1
 *               (G = 2 otherwise needs the smallest L1 split).
 *   kGatesAlone (G = 2) K-side producer me runs task slot (me + kShift) %
 *               kKProd: the slots below kKqSlot0 run the K.K^T tasks (the
 *               first kNormTasks also a norm task), the slots up to
 *               kGateSlot0 the K.Q^T tasks, and each later slot one gate
 *               task.
 */
template <int G, int R> struct SlmLayout {
  static_assert(G == 1 || G == 2 || G == 3,
                "one, two or three chains per work-group");
  static constexpr int kCons = kChainSGs * G;
  static constexpr int kHeadProd = 2 * G;
  static constexpr int kTasks = kTaskGate + G;
  static constexpr int kKProd = G == 1 ? kTasks : (kSGs - kCons - kHeadProd);
  static constexpr int kActiveSGs = kCons + kHeadProd + kKProd;
  static constexpr bool kSideMasks = G <= 2;
  static constexpr int kMaskProd = G * kFrags;
  static constexpr int kLtCopies = kSideMasks ? 2 : 1;
  static constexpr bool kSlmState = G <= 2;
  static constexpr bool kHeadKQ = G == 3;
  static constexpr bool kDirectO = G == 2;
  /* Factored mask decay (see mask_frag): G = 2 only; G = 1 keeps the
   * per-element form. */
  static constexpr bool kFactorMasks = G == 2;
  static constexpr bool kGatesAlone = G == 2;
  /* The kGatesAlone slots, 0 at G = 1 and 3; the first slot with a single
   * K.Q^T task prefetches the gate rows (kFactorMasks only). */
  static constexpr int kKqSlot0 = kGatesAlone ? kFrags : 0;
  static constexpr int kGateSlot0 = kGatesAlone ? kKProd - G : 0;
  static constexpr int kKqSlots = kGateSlot0 - kKqSlot0;
  static constexpr int kPrefetchSlot =
      kGatesAlone ? kKqSlot0 + kFrags - kKqSlots : 0;
  /* Gives K-side producers 8 - kHeadProd to 7 the slots from kPrefetchSlot. */
  static constexpr int kShift = kGatesAlone ? kPrefetchSlot + kHeadProd - 8 : 0;
  /* Region offsets, in order. */
  static constexpr int kSlots = 0;
  static constexpr int kOTiles = kSlots + G * R * kSlotBytes;
  static constexpr int kKsBytes = kKsGates + G * kHeadGateBytes;
  static constexpr int kKs = kOTiles + (kDirectO ? 0 : G * kChainOBytes);
  static constexpr int kLt = kKs + 2 * kKsBytes;
  /* Head producers' own gate copies, G = 3 only (see gates_on_heads). */
  static constexpr int kHg = kLt + G * kLtCopies * kLtBytes;
  static constexpr int kState = kHg + (G == 3 ? kHeadProd * kHeadGateBytes : 0);
  static constexpr int kFlags = kState + (kSlmState ? kCons * kStateBytes : 0);
  /* Flag words, one 64 B line each. */
  static constexpr int kReadyA = 0;       // [h][r]: chunk sequence + 1
  static constexpr int kReadyB = G * R;   // [h][r]
  static constexpr int kDone = 2 * G * R; // [h][r]: consumers done
  static constexpr int kHand = 3 * G * R; // [h]: side A's P is in the slot
  static constexpr int kPair = kHand + G; // [h][col]: O pair pieces
  static constexpr int kKdone =           // [K-side producer]
      kPair + (kDirectO ? 0 : G * kChainSGs);
  static constexpr int kKqdone = // [h]: side A's K.Q^T fragment is in
      kKdone + kKProd;
  static constexpr int kKfree = kKqdone + (kHeadKQ ? G : 0); // [head producer]
  static constexpr int kLt3 = kKfree + kHeadProd; // [h]: B's L^T F3 is in
  static constexpr int kMdone = kLt3 + G; // [mask producer]: its mask is in
  /* Words [gc & 1]: gc + 1 when chunk gc has a factor out of mask range. */
  static constexpr int kRange = kMdone + (kSideMasks ? kMaskProd : 0);
  static constexpr int kLines = kRange + (kFactorMasks ? 1 : 0);
  static constexpr int kSlmBytes = kFlags + kLines * kLine * 4;
  static_assert(kKProd >= 1 && kActiveSGs <= kSGs,
                "producers fit the work-group");
  static_assert(!kSideMasks || kKProd >= kMaskProd,
                "at least one K-side producer per mask fragment");
  static_assert(!kGatesAlone || (kKProd == kTaskNorm && kKqSlots > 0 &&
                                 2 * kKqSlots > kFrags && kKqSlots <= kFrags &&
                                 kNormTasks <= kKqSlot0),
                "each K-side task on one slot");
  /* Assumes sub-group s runs on XVE s % 8 (speed only): K-side producers
   * 8 - kHeadProd to 7 then share the head producers' XVEs. */
  static_assert(!kGatesAlone ||
                    (kCons % 8 == 0 && kHeadProd + kKProd <= 16 &&
                     kShift >= 0 && kPrefetchSlot + kHeadProd == kKProd),
                "the producers that share the head producers' XVEs get the "
                "one-task slots");
  static_assert(kKs % 64 == 0 && kLt % 64 == 0 && kHg % 64 == 0 &&
                    kState % 64 == 0 && kFlags % 64 == 0,
                "regions start on lines");
  static_assert(kSlmBytes + 64 <= kXeCoreSlmBytes,
                "the work-group's SLM fits an Xe-core");
};

/* Who makes a chunk's gates (cumsum a, beta). With three chains and gates
 * computed in-kernel from raw a and b, each head producer makes its own
 * head's, as the first task of its chunk, into its own copy: the head
 * producers wait on the K-side there, and the K-side tasks are the period.
 * Otherwise (two chains, where the head producers set the period, or
 * precomputed gates) the K-side producers make them, one task per head. */
template <int G> CUTE_DEVICE bool gates_on_heads(Problem const &p) {
  return G == 3 && !p.gate.precomputed;
}

/* ---------------- sync ---------------- */

/* Spin until every lane with `on` reads its own word w >= want: each poll is
 * one SLM message for up to 16 words (one per lane), not one per word. */
template <class SubGroup>
CUTE_DEVICE void wait_lanes(SubGroup const &sg, FlagPtr w, bool on,
                            uint32_t want) {
  while (true) {
    const uint32_t x = *reinterpret_cast<VFlagPtr>(w);
    if (sycl::all_of_group(sg, !on || x >= want))
      break;
    poll_backoff();
  }
  slm_fence_acquire();
}

/* Spin until each of N words (one line apart) reads >= want: when kMultiLane
 * is true (G = 3, where consumer state is in registers), lane i polls word i
 * in one message; when false (G <= 2, where consumers stream state through
 * SLM and K-side producers spin), lane 0 polls to avoid SLM bank
 * contention. */
template <int N, bool kMultiLane = true, class SubGroup>
CUTE_DEVICE void wait_all_at_least(SubGroup const &sg, int lane, FlagPtr w0,
                                   uint32_t want) {
  static_assert(N >= 1, "at least one word");
  if constexpr (kMultiLane) {
    static_assert(N <= kLanes, "one word per lane");
    const bool on = lane < N;
    wait_lanes(sg, w0 + static_cast<int64_t>(kLine * (on ? lane : 0)), on, want);
  } else {
    while (true) {
      uint32_t ok = 0;
      if (lane == 0) {
        ok = 1;
        CUTE_UNROLL
        for (int i = 0; i < N; ++i)
          ok &= *reinterpret_cast<VFlagPtr>(w0 + static_cast<int64_t>(i * kLine)) >= want ? 1u : 0u;
      }
      if (sycl::group_broadcast(sg, ok, 0) != 0)
        break;
      poll_backoff();
    }
    slm_fence_acquire();
  }
}

/* ---------------- SLM fp32 fragments ----------------
 * 32 fp32 values of each lane; run k (values 8k .. 8k+7) of lane l at
 * base + (16 k + l) * 32, so each message is one contiguous 512 B block. */
using SlmRunPtr = sycl::decorated_local_ptr<RawBVec>::pointer;
using SlmRunCPtr = sycl::decorated_local_ptr<const RawBVec>::pointer;

struct Frag32 {
  float v[32];
  CUTE_DEVICE float &operator()(int i) { return v[i]; }
  CUTE_DEVICE float operator()(int i) const { return v[i]; }
};

CUTE_DEVICE void st_runs(SlmPtr base, int lane, float const *x, int k0,
                         int nk) {
  CUTE_UNROLL
  for (int k = 0; k < nk; ++k) {
    RawBVec w;
    CUTE_UNROLL
    for (int i = 0; i < 8; ++i)
      w[i] = sycl::bit_cast<uint32_t>(x[8 * k + i]);
    *reinterpret_cast<SlmRunPtr>(base + static_cast<int64_t>((16 * (k0 + k) + lane) * 32)) = w;
  }
}
CUTE_DEVICE void ld_runs(SlmPtr base, int lane, float *x, int k0, int nk) {
  CUTE_UNROLL
  for (int k = 0; k < nk; ++k) {
    const RawBVec w =
        *reinterpret_cast<SlmRunCPtr>(base + static_cast<int64_t>((16 * (k0 + k) + lane) * 32));
    CUTE_UNROLL
    for (int i = 0; i < 8; ++i)
      x[8 * k + i] = sycl::bit_cast<float>(uint32_t(w[i]));
  }
}
template <class F> CUTE_DEVICE void frag_to_slm(SlmPtr base, int lane, F &f) {
  float x[32];
  CUTE_UNROLL
  for (int v = 0; v < 32; ++v)
    x[v] = f(v);
  st_runs(base, lane, x, 0, 4);
}
template <class F> CUTE_DEVICE void frag_from_slm(SlmPtr base, int lane, F &f) {
  float x[32];
  ld_runs(base, lane, x, 0, 4);
  CUTE_UNROLL
  for (int v = 0; v < 32; ++v)
    f(v) = x[v];
}
CUTE_DEVICE float ld_vec(SlmPtr base, int i) {
  return reinterpret_cast<sycl::decorated_local_ptr<const float>::pointer>(
      base)[i];
}
CUTE_DEVICE void st_vec(SlmPtr base, int i, float x) {
  reinterpret_cast<sycl::decorated_local_ptr<float>::pointer>(base)[i] = x;
}

/* ---------------- state lines ----------------
 * Row m of a consumer's state tile d holds K 32d + lane in value m and K 32d
 * + 16 + lane in value m + 16. Those 32 values are one contiguous line of the
 * state row (64 B in bf16, 128 B in fp32), and a sub-group block of two
 * elements per lane, striped (lane l's first at l, its second at 16 + l), is
 * that line in this layout. So a row moves as one whole-line block message
 * with no exchange between lanes. The block messages need 16 B alignment;
 * every line starts on a 64 B boundary. */
template <class StateT>
using StateBits =
    cute::conditional_t<cute::is_same_v<StateT, float>, uint32_t, uint16_t>;
template <class StateT> using StateLine = intel::vector_t<StateBits<StateT>, 2>;

template <class P> CUTE_DEVICE auto global_line(P *p) {
  using Bits = StateBits<cute::remove_cv_t<P>>;
  using Q = cute::conditional_t<cute::is_const_v<P>, const Bits, Bits>;
  return sycl::ext::oneapi::experimental::static_address_cast<
             sycl::access::address_space::global_space>(
             reinterpret_cast<Q *>(p))
      .get_decorated();
}

/* The line at p: row values m and m + 16 of a tile. */
template <class StateT>
CUTE_DEVICE StateLine<StateT> ld_state_line(const StateT *p) {
#if defined(__SYCL_DEVICE_ONLY__)
  return __spirv_SubgroupBlockReadINTEL<StateLine<StateT>>(global_line(p));
#else
  (void)p;
  return StateLine<StateT>{};
#endif
}

/* ld_state_line of an fp32 state cached in L1 only (no L2 allocation), for
 * data read once. */
template <class StateT>
CUTE_DEVICE StateLine<StateT> ld_state_line_l1(const StateT *p) {
  static_assert(cute::is_same_v<StateT, float>, "d32x32t: an fp32 state line");
#if defined(__SYCL_DEVICE_ONLY__)
  StateLine<StateT> r;
  const uint64_t a = reinterpret_cast<uint64_t>(p);
  /* Inline vISA: no sycl-tla atom issues this transposed message with a cache
   * policy. The send's address must start a register: copy it to an aligned
   * one. */
  asm volatile("{\n"
               ".decl SL_A v_type=G type=uq num_elts=1 align=wordx32\n"
               "mov (M1_NM, 1) SL_A(0,0)<1> %1(0,0)<0;1,0>\n"
               "lsc_load.ugm.ca.uc.uc (M1_NM, 1) %0:d32x32t flat[SL_A]:a64\n"
               "}\n"
               : "=rw"(r)
               : "rw.u"(a));
  return r;
#else
  (void)p;
  return StateLine<StateT>{};
#endif
}
/* One element of a state line, widened exactly. */
template <class StateT> CUTE_DEVICE float widen_state(StateBits<StateT> bits) {
  if constexpr (cute::is_same_v<StateT, float>)
    return __builtin_bit_cast(float, bits);
  else
    return widen_to_float(T::bitcast(bits));
}

template <class StateT> CUTE_DEVICE StateBits<StateT> state_bits(StateT x) {
  if constexpr (cute::is_same_v<StateT, float>)
    return __builtin_bit_cast(uint32_t, x);
  else
    return x.raw();
}

/* Row values m and m + 16 of a tile, each rounded once to the state type, as
 * the line at p. */
template <class StateT>
CUTE_DEVICE void st_state_line(StateT *p, float lo, float hi) {
#if defined(__SYCL_DEVICE_ONLY__)
  StateLine<StateT> w;
  w[0] = state_bits(narrow_from_float<StateT>(lo));
  w[1] = state_bits(narrow_from_float<StateT>(hi));
  __spirv_SubgroupBlockWriteINTEL(global_line(p), w);
#else
  (void)p, (void)lo, (void)hi;
#endif
}

/* k-tile D of the 16 bf16 state rows at p (on 64 B lines: prefill_supported)
 * into tS, row m as ld_state_line's lane values (tS(m), tS(m + 16)), by one
 * 2D load that skips L2. */
template <int D, class Frag>
CUTE_DEVICE void ld_state_tile_l1(const T *p, Frag &tS) {
#if defined(__SYCL_DEVICE_ONLY__)
  constexpr int kRowBytes = kDk * int(sizeof(T));
  int *pl = __builtin_IB_subgroup_createBlock2DAddressPayload(
      reinterpret_cast<long>(p), kRowBytes - 1, kCols - 1, kRowBytes - 1,
      32 * D, 0, 32, 16, 1);
  uint16_t a[32];
  XE_LOAD_2D<16, 16, 32, 32, XeLoadCachePolicy::kCA_UC_UC>::copy(pl, a);
  CUTE_UNROLL
  for (int m = 0; m < 16; ++m) {
    tS(m) = widen_state<T>(a[2 * m]);
    tS(m + 16) = widen_state<T>(a[2 * m + 1]);
  }
#else
  (void)p, (void)tS;
#endif
}

/* Fragment f of the upper product: F0 (0,0), F1 (1,0), F2 (0,1), F3 (1,1),
 * F4 (2,1), F5 (3,1) as (16-row block, 32-column block). */
CUTE_DEVICE int frag_m(int f) { return f < 2 ? f : f - 2; }
CUTE_DEVICE int frag_n(int f) { return f < 2 ? 0 : 1; }

/* One unit = (sequence, K head, group of G V heads). */
struct Unit {
  int hk;
  int hv0;
  int64_t seq_state; // the sequence's state slots, in elements
  int64_t bos;
  int len;
  int nchunks;
  int seq;
  /* Conv instances: the work-group's q/k ring and its tile counts
   * (kConvFlagLines lines), the consumer's v tile. */
  T *ring;
  SlmPtr vtile; // consumers: this sub-group's v tile
  FlagPtr conv_done;
};

/* Chunk c of a unit: its first token, its real rows (the rest of the 64 are
 * padding) and the unit's K head's rows of q and k. */
struct ChunkRows {
  int64_t tok0;
  int rows;
  int64_t qk_row; // q and k row pitch, in elements
  const T *kp;
  const T *qp;
};
CUTE_DEVICE ChunkRows chunk_rows(Problem const &p, Unit const &u, int c) {
  ChunkRows cr;
  cr.tok0 = u.bos + int64_t(c) * kC;
  cr.rows = sycl::min(kC, u.len - c * kC);
  cr.qk_row = int64_t(p.hk) * kDk;
  cr.kp = p.k + cr.tok0 * cr.qk_row + static_cast<int64_t>(u.hk * kDk);
  cr.qp = p.q + cr.tok0 * cr.qk_row + static_cast<int64_t>(u.hk * kDk);
  return cr;
}
/* Conv: the same chunk, its q and k rows in the ring slot of chunk gc. */
CUTE_DEVICE ChunkRows chunk_rows_ring(Problem const &p, Unit const &u, int c,
                                      uint32_t gc) {
  ChunkRows cr = chunk_rows(p, u, c);
  cr.qk_row = kRingRow;
  cr.qp = u.ring + int64_t(gc % kConvSlots) * kRingSlotElems;
  cr.kp = cr.qp + kDk;
  return cr;
}
/* Conv: ring slot g % kConvSlots is free once every chain's consumers are
 * done with chunk g - kConvSlots (the last reader of its q/k). */
template <int G, int R, class SubGroup>
CUTE_DEVICE void conv_slot_free(SubGroup const &sg, int lane, FlagPtr flags,
                                uint32_t g) {
  using L = SlmLayout<G, R>;
  if (g >= kConvSlots) {
    const uint32_t d = g - kConvSlots;
    CUTE_UNROLL
    for (int h = 0; h < G; ++h)
      wait_at_least(sg, lane, flags + kLine * (L::kDone + h * R + d % R),
                    uint32_t(kChainSGs) * (d / R + 1));
  }
}
/* Conv: every q/k tile of chunk gc is in the ring. */
template <class SubGroup>
CUTE_DEVICE void conv_ready(SubGroup const &sg, int lane, Problem const &p,
                            Unit const &u, uint32_t gc) {
  FlagPtr f = u.conv_done + kLine * 2 * (gc % kConvSlots);
  const uint32_t n = gc / kConvSlots + 1;
  wait_at_least(sg, lane, f, uint32_t(p.conv.n_kprod) * n);
  wait_at_least(sg, lane, f + kLine, uint32_t(p.conv.n_hprod) * n);
  ring_acquire();
}
/* Conv: this producer's piece of chunk g is in. */
template <class SubGroup>
CUTE_DEVICE void conv_count(SubGroup const &sg, int lane, FlagPtr count) {
  ring_release();
  sycl::group_barrier(sg);
  if (lane == 0)
    LocalU32(*count).fetch_add(1u, sycl::memory_order::release);
}

/* ---------------- consumers ----------------
 * Chain hv with its own ring (R slots), O pair tiles (unless kDirectO) and
 * flag words; the state pools hold StateT. Ckpt: the consumers also store
 * state checkpoints. kL1 (G 3): the data read once, the initial state and v,
 * is cached in L1 only. InitFlags: p.has_initial_state may start a sequence
 * from zeros. */
template <int G, int R, bool kSlmState, bool kDirectO, class StateT, bool Ckpt,
          class CkptRowT, bool kL1, bool Conv, bool InitFlags, class SubGroup>
CUTE_DEVICE void consumer_unit(SubGroup const &sg, int lane, int col,
                               Problem const &p, Unit const &u, int hv,
                               SlmPtr ring, SlmPtr otiles_chain,
                               FlagPtr ready_a, FlagPtr ready_b, FlagPtr done_w,
                               FlagPtr pair_w, SlmPtr st_slm, uint32_t &gc) {
  MMA32 mma32{};
  MMA64 mma64{};
  auto thr32 = mma32.get_slice(lane);
  auto thr64 = mma64.get_slice(lane);
  Tensor cC = make_identity_tensor(make_shape(_16{}, _32{}));
  Tensor cA64 = make_identity_tensor(make_shape(_16{}, _64{}));
  Tensor cA32 = make_identity_tensor(make_shape(_16{}, _32{}));

  const int dv0 = col * kCols;
  const int64_t v_row = int64_t(p.hv) * kDv;
  const int64_t st_off =
      u.seq_state + int64_t(hv) * kDv * kDk + int64_t(dv0) * kDk;

  const int pe = col & 1;
  SlmPtr otiles = otiles_chain + static_cast<int64_t>((col >> 1) * 2 * kOTileBytes);
  FlagPtr my_flag = pair_w + static_cast<int64_t>(kLine * col);
  FlagPtr partner_flag = pair_w + static_cast<int64_t>(kLine * (col ^ 1));
  T *o_pair = p.o + int64_t(hv) * kDv + static_cast<int64_t>(32 * (col >> 1));
  auto o_read_prev = [&](RawBVec(&w)[4]) {
    SlmPtr t = otiles + static_cast<size_t>(((gc - 1) & 1) * kOTileBytes);
    CUTE_UNROLL
    for (int k = 0; k < 4; ++k) {
      w[k] =
          *reinterpret_cast<sycl::decorated_local_ptr<const RawBVec>::pointer>(
              t + static_cast<int64_t>((lane * kC + 32 * pe + 8 * k) * 4));
    }
  };
  auto o_take_prev = [&](RawBVec(&w)[4]) {
    wait_at_least(sg, lane, partner_flag, gc);
    o_read_prev(w);
  };
  /* Values i and i + 1 of an O^T accumulator, signed and narrowed, as one
   * word. */
  auto o_word = [&](auto const &acc, int i) {
    float vlo = acc(i);
    float vhi = acc(i + 1);
    if (p.negate_o) {
      vlo = -vlo;
      vhi = -vhi;
    }
    T lo = narrow_from_float<T>(vlo);
    T hi = narrow_from_float<T>(vhi);
    uint16_t l, hh;
    __builtin_memcpy(&l, &lo, 2);
    __builtin_memcpy(&hh, &hi, 2);
    return uint32_t(l) | (uint32_t(hh) << 16);
  };
  auto o_put = [&](auto const &acc, int h, uint32_t g) {
    SlmPtr t = otiles + static_cast<size_t>((g & 1) * kOTileBytes);
    CUTE_UNROLL
    for (int nbl = 0; nbl < 2; ++nbl) {
      CUTE_UNROLL
      for (int q = 0; q < 8; ++q) {
        float vlo = acc(2 * q + 16 * nbl);
        float vhi = acc(2 * q + 1 + 16 * nbl);
        if (p.negate_o) {
          vlo = -vlo;
          vhi = -vhi;
        }
        T lo = narrow_from_float<T>(vlo);
        T hi = narrow_from_float<T>(vhi);
        uint16_t l = 0, hh = 0;
        __builtin_memcpy(&l, &lo, 2);
        __builtin_memcpy(&hh, &hi, 2);
        reinterpret_cast<FlagPtr>(
            t)[(8 * pe + q) * kC + 16 * (2 * h + nbl) + lane] =
            uint32_t(l) | (uint32_t(hh) << 16);
      }
    }
  };
  /* kDirectO: this lane's token row of the 16 columns, one 32 B run per
   * 16-token block (the pair partner writes the other half line). */
  auto o_direct = [&](auto const &acc, int h, int64_t tok0, int rows) {
    CUTE_UNROLL
    for (int nbl = 0; nbl < 2; ++nbl) {
      RawBVec w;
      CUTE_UNROLL
      for (int q = 0; q < 8; ++q)
        w[q] = o_word(acc, 2 * q + 16 * nbl);
      const int e = 32 * h + 16 * nbl + lane;
      if (e < rows)
        *reinterpret_cast<RawBVec *>(p.o + (tok0 + e) * v_row +
                                     int64_t(hv) * kDv + dv0) = w;
    }
  };
  auto o_store_rows = [&](int64_t tok_first, int rows, RawBVec const(&w)[4]) {
#if defined(__SYCL_DEVICE_ONLY__)
    const T *base = o_pair + tok_first * v_row;
    int *pl = __builtin_IB_subgroup_createBlock2DAddressPayload(
        reinterpret_cast<long>(base), kStoreLineBytes - 1, rows - 1,
        int(v_row * 2) - 1, 0, 0, 16, 8, 1);
    CUTE_UNROLL
    for (int k = 0; k < 4; ++k) {
      __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(pl, 32 * pe + 8 * k);
      XE_STORE_2D<32, 8, 16>::copy(pl,
                                   reinterpret_cast<const uint32_t *>(&w[k]));
    }
#else
    (void)o_pair, (void)tok_first, (void)rows, (void)w;
#endif
  };

  auto tS0 = thr64.partition_sg_fragment_C(cC);
  auto tS1 = thr64.partition_sg_fragment_C(cC);
  auto tS2 = thr64.partition_sg_fragment_C(cC);
  auto tS3 = thr64.partition_sg_fragment_C(cC);
  using A32Frag = decltype(thr32.partition_sg_fragment_A(cA32));
  struct EmptyFrag {};
  using SlmA32 = cute::conditional_t<kSlmState, A32Frag, EmptyFrag>;
  SlmA32 tSa0{}, tSa1{}, tSa2{}, tSa3{};
  auto refresh_copy = [](auto const &tS, auto &tSa) {
    CUTE_UNROLL
    for (int i = 0; i < 32; i += 8)
      narrow8(tS, i, tSa, i, [](int, float x) { return x; });
  };

  static_assert(cute::is_same_v<StateT, float> || cute::is_same_v<StateT, T>,
                "an fp32 or a bf16 state");
  /* Only the InitFlags instances read the flag: a read in the plain ones
   * changes the code of the whole kernel. */
  bool seq_init = true;
  if constexpr (InitFlags)
    seq_init = p.has_initial_state == nullptr || p.has_initial_state[u.seq];
  cute::for_each(make_int_sequence<4>{}, [&](auto d_) {
    constexpr int d = decltype(d_)::value;
    auto &tS = pick4<d>(tS0, tS1, tS2, tS3);
    if (p.state_in != nullptr && seq_init) {
      const StateT *st_in = static_cast<const StateT *>(p.state_in) + st_off;
      if constexpr (kSlmState) {
        CUTE_UNROLL
        for (int v = 0; v < 32; ++v)
          tS(v) = widen_to_float(
              st_in[(v % 16) * kDk + 32 * d + 16 * (v / 16) + lane]);
      } else if constexpr (kL1 && !cute::is_same_v<StateT, float>) {
        /* L1 only, so no dirty L2 line is evicted for it: one 2D load (rows
         * on 64 B lines: prefill_supported). */
        ld_state_tile_l1<d>(st_in, tS);
      } else {
        /* The tile's 16 lines in flight together, then widened; kL1: L1
         * only. */
        StateLine<StateT> lines[16];
        CUTE_UNROLL
        for (int m = 0; m < 16; ++m) {
          if constexpr (kL1)
            lines[m] = ld_state_line_l1(st_in + m * kDk + 32 * d);
          else
            lines[m] = ld_state_line(st_in + m * kDk + 32 * d);
        }
        CUTE_UNROLL
        for (int m = 0; m < 16; ++m) {
          tS(m) = widen_state<StateT>(lines[m][0]);
          tS(m + 16) = widen_state<StateT>(lines[m][1]);
        }
      }
    } else {
      clear(tS);
    }
    if constexpr (kSlmState) {
      refresh_copy(tS, pick4<d>(tSa0, tSa1, tSa2, tSa3));
      frag_to_slm(st_slm + d * kFragBytes, lane, tS);
    }
  });

  /* The unit's whole sequence of q/k rows, with its 2D-load copies built once
   * per unit: chunk c is token tiles 2c, 2c + 1 (32 rows each) of K.S / Q.S
   * and k-tile c of the state update; rows past the sequence read as zeros. */
  /* Conv: the ring instead, chunk gc in slot gc % kConvSlots (padding rows
   * stored as zeros). */
  const int64_t qk_row_u = Conv ? int64_t(kRingRow) : int64_t(p.hk) * kDk;
  const T *k_seq =
      Conv ? u.ring + kDk
           : p.k + u.bos * qk_row_u + static_cast<int64_t>(u.hk * kDk);
  const T *q_seq =
      Conv ? u.ring : p.q + u.bos * qk_row_u + static_cast<int64_t>(u.hk * kDk);
  const int qk_rows = Conv ? kConvSlots * kC : u.len;
  auto Ks = chunk_rows_view(k_seq, qk_rows, qk_row_u);
  auto Qs = chunk_rows_view(q_seq, qk_rows, qk_row_u);
  auto KsT = make_tensor(make_gmem_ptr(k_seq),
                         make_layout(make_shape(Int<kDk>{}, qk_rows),
                                     make_stride(_1{}, qk_row_u)));
  auto cpK = get_block_2d_copy_B<void>(mma32, Ks);
  auto cpQ = get_block_2d_copy_B<void>(mma32, Qs);
  auto cpKT = get_block_2d_copy_B<void>(mma64, KsT);

  /* The state to a slot of `out`, StateT for the final state or fp32 for a
   * checkpoint: on G = 3 one whole line per row (st_state_line); on G <= 2,
   * for each v, 16 consecutive values from the 16 lanes. */
  auto store_state = [&](auto *out) {
    using OutT = std::remove_pointer_t<decltype(out)>;
    cute::for_each(make_int_sequence<4>{}, [&](auto d_) {
      constexpr int d = decltype(d_)::value;
      auto &tS = pick4<d>(tS0, tS1, tS2, tS3);
      if constexpr (kSlmState)
        frag_from_slm(st_slm + static_cast<int64_t>(d * kFragBytes), lane, tS);
      if constexpr (kSlmState) {
        CUTE_UNROLL
        for (int v = 0; v < 32; ++v)
          out[(v % 16) * kDk + 32 * d + 16 * (v / 16) + lane] =
              narrow_from_float<OutT>(tS(v));
      } else {
        CUTE_UNROLL
        for (int m = 0; m < 16; ++m)
          st_state_line(out + m * kDk + 32 * d, tS(m), tS(m + 16));
      }
    });
  };

  /* bf16 checkpoint rows as whole lines, also on G = 2: 16 lanes of bf16
   * would fill half a line. */
  auto store_row_lines = [&](auto *out) {
    cute::for_each(make_int_sequence<4>{}, [&](auto d_) {
      constexpr int d = decltype(d_)::value;
      auto &tS = pick4<d>(tS0, tS1, tS2, tS3);
      if constexpr (kSlmState)
        frag_from_slm(st_slm + d * kFragBytes, lane, tS);
      CUTE_UNROLL
      for (int m = 0; m < 16; ++m)
        st_state_line(out + m * kDk + 32 * d, tS(m), tS(m + 16));
    });
  };

  /* Checkpoints: chunk ck_next ends the next interval, whose state goes to
   * row ck_row when checkpoint_stored (launch 2's rule) allows. */
  int ck_next = 0, ck_stride = 0;
  int64_t ck_row = 0, ck_end = 0;
  if constexpr (Ckpt) {
    ck_stride = p.ckpt_every / kC;
    ck_next = ck_stride - 1;
    ck_row = p.ckpt_cu_starts[u.seq];
    ck_end =
        gdn::detail::checkpoint_rows_end(p.ckpt_cu_starts, p.ckpt_rows, u.seq);
  }
  for (int c = 0; c < u.nchunks; ++c, ++gc) {
    const int r = gc % R;
    SlmPtr slot = ring + static_cast<int64_t>(r * kSlotBytes);
    const ChunkRows cr = chunk_rows(p, u, c);
    const int rows = cr.rows;

    auto accK0 = thr64.partition_sg_fragment_C(cC);
    auto accK1 = thr64.partition_sg_fragment_C(cC);
    auto accQ0 = thr64.partition_sg_fragment_C(cC);
    auto accQ1 = thr64.partition_sg_fragment_C(cC);
    /* B tiles of K.S / Q.S. */
    auto tB0 = thr32.partition_sg_fragment_B(
        make_identity_tensor(make_shape(_32{}, _32{})));
    auto tB1 = thr32.partition_sg_fragment_B(
        make_identity_tensor(make_shape(_32{}, _32{})));
    auto tB2 = thr32.partition_sg_fragment_B(
        make_identity_tensor(make_shape(_32{}, _32{})));
    auto tB3 = thr32.partition_sg_fragment_B(
        make_identity_tensor(make_shape(_32{}, _32{})));
    auto A_delta = thr64.partition_sg_fragment_A(cA64);
    auto A_U = thr64.partition_sg_fragment_A(cA64);
    auto &A_Us = A_delta; // U diag(f3): delta is dead once U is formed

    /* V^T for this sub-group's 16 columns, lane = token (one 32 B run per
     * 16-token block), issued at the chunk top; padding rows read row 0 and
     * are zeroed where they are used. */
    /* Conv: v is this sub-group's own conv of its columns; the chunk's q/k
     * tile index in the ring, once every piece is in. */
    const int ct = Conv ? int(gc % kConvSlots) : c;
    RawBVec v_raw[4];
    if constexpr (Conv) {
      conv_v(sg, lane, p, u.seq, u.bos, u.len, c,
             2 * p.hk * kDk + hv * kDv + dv0, u.vtile, v_raw);
      conv_ready(sg, lane, p, u, gc);
    } else {
      CUTE_UNROLL
      for (int nb = 0; nb < 4; ++nb) {
        const int e = 16 * nb + lane;
        const T *vp = p.v + (cr.tok0 + (e < rows ? e : 0)) * v_row +
                      int64_t(hv) * kDv + dv0;
        if constexpr (kL1)
          v_raw[nb] = ld_run_l1(vp);
        else
          v_raw[nb] = ld_run(vp);
      }
    }
    /* Token tile h of this chunk's q or k (is_q), k-tile d, as a B operand. */
    auto ld_qk = [&](auto is_q_, int h, int d, auto &tB) {
      constexpr bool is_q = decltype(is_q_)::value;
      if constexpr (is_q)
        load_B_tile_with(mma32, cpQ, Qs, 2 * ct + h, d, tB, lane);
      else
        load_B_tile_with(mma32, cpK, Ks, 2 * ct + h, d, tB, lane);
    };
    /* acc = (or +=, d > 0) S_d . B: the first k-tile's DPAS writes acc
     * without reading it, so acc needs no clear. */
    auto gemm_first = [&](auto d_, auto const &A, auto const &B, auto &acc) {
      constexpr int d = decltype(d_)::value;
      if constexpr (d == 0)
        cute::gemm(mma32.without_acc(), A, B, acc);
      else
        cute::gemm(mma32, A, B, acc);
    };
    /* K.S / Q.S: with kSlmState, the four k-tiles of a half in flight together,
     * then used; without kSlmState, one bf16 state tile is narrowed at a time
     * and reused across K0/K1/Q0/Q1 so four copies are not live at once. */
    auto ks_half = [&](auto h_, auto &acc, auto is_q_) {
      if constexpr (kSlmState) {
        constexpr int h = decltype(h_)::value;
        cute::for_each(make_int_sequence<4>{}, [&](auto d_) {
          constexpr int d = decltype(d_)::value;
          ld_qk(is_q_, h, d, pick4<d>(tB0, tB1, tB2, tB3));
        });
        cute::for_each(make_int_sequence<4>{}, [&](auto d_) {
          constexpr int d = decltype(d_)::value;
          gemm_first(d_, pick4<d>(tSa0, tSa1, tSa2, tSa3),
                     pick4<d>(tB0, tB1, tB2, tB3), acc);
        });
      }
    };
    auto delta_half = [&](auto h_, auto &acc, float const(&f1)[4]) {
      constexpr int h = decltype(h_)::value;
      CUTE_UNROLL
      for (int nbl = 0; nbl < 2; ++nbl) {
        const RawBVec vr =
            16 * (2 * h + nbl) + lane < rows ? v_raw[2 * h + nbl] : RawBVec(0u);
        CUTE_UNROLL
        for (int m = 0; m < 16; ++m) {
          const uint32_t w = vr[m / 2];
          const float vv = (m & 1) ? bf_hi(w) : bf_lo(w);
          const float dlt = vv - f1[2 * h + nbl] * acc(m + 16 * nbl);
          A_delta(m + 16 * nbl + 32 * h) = narrow_from_float<T>(dlt);
        }
      }
    };

    FlagPtr readyA = ready_a + static_cast<int64_t>(kLine * r);
    FlagPtr readyB = ready_b + static_cast<int64_t>(kLine * r);
    FlagPtr done = done_w + static_cast<int64_t>(kLine * r);
    auto slot_vec = [&](int off, int nb) {
      return reinterpret_cast<sycl::decorated_local_ptr<const float>::pointer>(
          slot + off)[16 * nb + lane];
    };
    float f1[4], f2[4], f3[4];

    if constexpr (kSlmState) {
      ks_half(_0{}, accK0, cute::false_type{});
      ks_half(_1{}, accK1, cute::false_type{});
      ks_half(_0{}, accQ0, cute::true_type{});
      ks_half(_1{}, accQ1, cute::true_type{});
    } else {
      auto tSa = thr32.partition_sg_fragment_A(cA32);
      cute::for_each(make_int_sequence<4>{}, [&](auto d_) {
        constexpr int d = decltype(d_)::value;
        ld_qk(cute::false_type{}, 0, d, tB0);
        ld_qk(cute::false_type{}, 1, d, tB1);
        ld_qk(cute::true_type{}, 0, d, tB2);
        ld_qk(cute::true_type{}, 1, d, tB3);
        refresh_copy(pick4<d>(tS0, tS1, tS2, tS3), tSa);
        gemm_first(d_, tSa, tB0, accK0);
        gemm_first(d_, tSa, tB1, accK1);
        gemm_first(d_, tSa, tB2, accQ0);
        gemm_first(d_, tSa, tB3, accQ1);
      });
    }
    wait_both_at_least<G == 3 ? kG3ConsPollTicks : kPollTicks>(
        sg, lane, readyA, readyB, gc + 1);
    CUTE_UNROLL
    for (int nb = 0; nb < 4; ++nb)
      f1[nb] = slot_vec(kSlotF1, nb);
    delta_half(_0{}, accK0, f1);
    delta_half(_1{}, accK1, f1);

    {
      PackedBFrag B_op;
      cute::for_each(make_int_sequence<2>{}, [&](auto h_) {
        constexpr int h = decltype(h_)::value;
        auto &acc = pick4<h>(accK0, accK1, accK0, accK1);
        load_B_raw_slm<T>(B_op, slot + kSlotLinv, h, lane);
        cute::gemm(mma64.without_acc(), A_delta, B_op, acc);
      });
      CUTE_UNROLL
      for (int i = 0; i < 32; i += 8)
        narrow8(accK0, i, A_U, i, [](int, float x) { return x; });
      CUTE_UNROLL
      for (int i = 0; i < 32; i += 8)
        narrow8(accK1, i, A_U, i + 32, [](int, float x) { return x; });
      /* U diag(f3) for the state update, rounded once from the fp32 U. */
      CUTE_UNROLL
      for (int nb = 0; nb < 4; ++nb)
        f3[nb] = slot_vec(kSlotF3, nb);
      CUTE_UNROLL
      for (int i = 0; i < 32; i += 8)
        narrow8(accK0, i, A_Us, i,
                [&](int e, float x) { return x * f3[e / 16]; });
      CUTE_UNROLL
      for (int i = 0; i < 32; i += 8)
        narrow8(accK1, i, A_Us, i + 32,
                [&](int e, float x) { return x * f3[2 + e / 16]; });
    }

    CUTE_UNROLL
    for (int nb = 0; nb < 4; ++nb)
      f2[nb] = slot_vec(kSlotF2, nb);
    {
      PackedBFrag B_op;
      cute::for_each(make_int_sequence<2>{}, [&](auto h_) {
        constexpr int h = decltype(h_)::value;
        auto &acc = pick4<h>(accQ0, accQ1, accQ0, accQ1);
        CUTE_UNROLL
        for (int i = 0; i < 32; ++i)
          acc(i) *= f2[2 * h + i / 16];
        load_B_raw_slm<T>(B_op, slot + kSlotO2, h, lane);
        cute::gemm(mma64, A_U, B_op, acc);
      });
    }
    if constexpr (kDirectO) {
      o_direct(accQ0, 0, cr.tok0, rows);
      o_direct(accQ1, 1, cr.tok0, rows);
    } else if constexpr (kSlmState) {
      RawBVec orow[4];
      if (c > 0)
        o_take_prev(orow);
      o_put(accQ0, 0, gc);
      o_put(accQ1, 1, gc);
      publish(sg, lane, my_flag, gc + 1);
      if (c > 0)
        o_store_rows(cr.tok0 - kC, kC, orow);
    } else {
      /* Wait before o_put so partner has drained slot (gc & 1), then read
       * slot ((gc - 1) & 1) after o_put so orow does not overlap accQ0/accQ1.
       * publish follows o_read_prev so partner cannot reuse slot ((gc - 1) & 1)
       * until orow is read. */
      if (c > 0)
        wait_at_least(sg, lane, partner_flag, gc);
      o_put(accQ0, 0, gc);
      o_put(accQ1, 1, gc);
      if (c > 0) {
        RawBVec orow[4];
        o_read_prev(orow);
        publish(sg, lane, my_flag, gc + 1);
        o_store_rows(cr.tok0 - kC, kC, orow);
      } else {
        publish(sg, lane, my_flag, gc + 1);
      }
    }

    const float eg =
        reinterpret_cast<sycl::decorated_local_ptr<const float>::pointer>(
            slot + kSlotMisc)[0];
    {
      /* The state update S^T = e^g_last S^T + U^T diag(f3) K, one 16 x 32
       * tile d at a time, with two K^T tiles in flight: tile d + 2 is loaded
       * once tile d's product has been issued. kSlmState: tile d comes from
       * SLM (tile d + 1's load in flight), goes back after its update, and
       * its bf16 copy is narrowed from it there (no separate copy pass), so
       * two register tiles serve all four. */
      auto tBk0 = thr64.partition_sg_fragment_B(
          make_identity_tensor(make_shape(_32{}, _64{})));
      auto tBk1 = thr64.partition_sg_fragment_B(
          make_identity_tensor(make_shape(_32{}, _64{})));
      auto ld_kt = [&](int d, auto &tBk) {
        load_B_tile_with(mma64, cpKT, KsT, d, ct, tBk, lane);
      };
      ld_kt(0, tBk0);
      ld_kt(1, tBk1);
      if constexpr (kSlmState)
        frag_from_slm(st_slm, lane, tS0);
      cute::for_each(make_int_sequence<4>{}, [&](auto d_) {
        constexpr int d = decltype(d_)::value;
        constexpr int ds = kSlmState ? (d & 1) : d; // the register tile
        auto &tS = pick4<ds>(tS0, tS1, tS2, tS3);
        auto &tBk = pick4 < d & 1 > (tBk0, tBk1, tBk0, tBk1);
        if constexpr (kSlmState && d < 3) {
          auto &tSn = pick4 < (d + 1) & 1 > (tS0, tS1, tS0, tS1);
          frag_from_slm(st_slm + static_cast<int64_t>((d + 1) * kFragBytes), lane, tSn);
        }
        CUTE_UNROLL
        for (int i = 0; i < 32; ++i)
          tS(i) *= eg;
        cute::gemm(mma64, A_Us, tBk, tS);
        if constexpr (d < 2)
          ld_kt(d + 2, tBk);
        if constexpr (kSlmState) {
          frag_to_slm(st_slm + static_cast<int64_t>(d * kFragBytes), lane, tS);
          auto &tSa = pick4<d>(tSa0, tSa1, tSa2, tSa3);
          if constexpr (G == 1) {
            /* Scalar narrow avoids the extra SIMD32 pack moves emitted by
             * narrow8 in the single-chain consumer loop. */
            CUTE_UNROLL
            for (int i = 0; i < 32; ++i)
              tSa(i) = narrow_from_float<T>(tS(i));
          } else {
            refresh_copy(tS, tSa);
          }
        }
      });
    }
    sycl::group_barrier(sg);
    if (lane == 0)
      LocalU32(*done).fetch_add(1u, sycl::memory_order::release);
    if constexpr (Ckpt) {
      if (c == ck_next) {
        if (gdn::detail::checkpoint_stored(ck_row, ck_end, (c + 1) * kC,
                                           u.len)) {
          CkptRowT *row = reinterpret_cast<CkptRowT *>(p.ckpt_state) +
                          ck_row * int64_t(p.hv) * kDv * kDk +
                          (st_off - u.seq_state);
          if constexpr (std::is_same_v<CkptRowT, float>)
            store_state(row);
          else
            store_row_lines(row);
        }
        ck_next += ck_stride;
        ++ck_row;
      }
    }
  }

  if (!kDirectO && u.nchunks > 0) {
    RawBVec orow[4];
    o_take_prev(orow);
    const int last = u.nchunks - 1;
    o_store_rows(u.bos + int64_t(last) * kC, u.len - last * kC, orow);
  }

  store_state(static_cast<StateT *>(p.state_out) + st_off);
}

/* ---------------- producers' shared pieces ---------------- */

template <class StateT, bool kFactor, class SubGroup>
CUTE_DEVICE void mask_frag(SubGroup const &sg, int lane, int f, SlmPtr ks,
                           SlmPtr gv, SlmPtr lt, SlmPtr slot,
                           bool in_range = true);

/* Whether a factor v the factored masks multiply into a decay factor (within
 * e^[-64, 64], 2^[-92.3, 92.3]) keeps the product normal: 0 (padding) or
 * lo <= |v| <= hi. r_q: [2^-33, 2^34]. r_k: [2^-25, 2^17]. beta: [2^-8,
 * 2^17], so that beta r_k stays normal and at most 2^34; the L entries a
 * smaller beta would lose can still weigh against large v rows. */
CUTE_DEVICE bool in_mask_range(float v, float lo, float hi) {
  const float m = sycl::fabs(v);
  /* &= and |= rather than && and ||: a short circuit is a per-lane branch. */
  bool ok = m >= lo;
  ok &= m <= hi;
  ok |= v == 0.0f;
  return ok;
}

/* One fragment (sgm, sgn) of a 64 x 64 product At . Bt^T over dk, fp32,
 * accumulated over the four k-tiles in order; epi(acc) runs on the finished
 * fragment. */
template <class AT, class BT, class Epi>
CUTE_DEVICE void product_frag(AT const &At, BT const &Bt, int sgm, int sgn,
                              SlmPtr dst, int lane, Epi &&epi) {
  MMA32 mma32{};
  auto thr32 = mma32.get_slice(lane);
  Tensor cA = make_identity_tensor(make_shape(_16{}, _32{}));
  Tensor cB = make_identity_tensor(make_shape(_32{}, _32{}));
  auto a0 = thr32.partition_sg_fragment_A(cA);
  auto a1 = thr32.partition_sg_fragment_A(cA);
  auto a2 = thr32.partition_sg_fragment_A(cA);
  auto a3 = thr32.partition_sg_fragment_A(cA);
  auto b0 = thr32.partition_sg_fragment_B(cB);
  auto b1 = thr32.partition_sg_fragment_B(cB);
  auto b2 = thr32.partition_sg_fragment_B(cB);
  auto b3 = thr32.partition_sg_fragment_B(cB);
  auto acc = thr32.partition_sg_fragment_C(cA);
  /* All eight tiles in flight, then the four k-tile products. */
  cute::for_each(make_int_sequence<4>{}, [&](auto kt_) {
    constexpr int kt = decltype(kt_)::value;
    load_B_tile(mma32, Bt, sgn, kt, pick4<kt>(b0, b1, b2, b3), lane);
    load_A_tile(mma32, At, sgm, kt, pick4<kt>(a0, a1, a2, a3), lane);
  });
  clear(acc);
  cute::for_each(make_int_sequence<4>{}, [&](auto kt_) {
    constexpr int kt = decltype(kt_)::value;
    cute::gemm(mma32, pick4<kt>(a0, a1, a2, a3), pick4<kt>(b0, b1, b2, b3),
               acc);
  });
  frag_to_slm(dst, lane, acc);
  epi(acc);
}

/* K.Q^T fragment f of a chunk into the K-side scratch ks: C(n, m), rows n =
 * K tokens, columns m = Q tokens. */
CUTE_DEVICE void kq_frag(ChunkRows const &cr, int f, SlmPtr ks, int lane) {
  product_frag(chunk_rows_view(cr.kp, cr.rows, cr.qk_row),
               chunk_rows_view(cr.qp, cr.rows, cr.qk_row), frag_m(f), frag_n(f),
               ks + kKsKQ + static_cast<int64_t>(f * kFragBytes), lane, [](auto const &) {});
}

/* V head hv's gates of a chunk (cumsum a, then beta) into dst, lane = token
 * 16 j + lane. Returns whether this lane's betas are in mask range, its
 * cumsums within 64 of mask_frag's pivot and the pivot at least -192: the
 * scan's rounded prefixes need not lie between the chunk's ends nor fall
 * token by token, and above -256 their rounding stays below 2^-10 nats. */
template <bool Conv = false, class SubGroup>
CUTE_DEVICE bool gates_to_slm(SubGroup const &sg, int lane, Problem const &p,
                              int hv, float coeff, float bias,
                              ChunkRows const &cr, SlmPtr dst) {
  float a[4], beta[4];
  chunk_gates<Conv>(sg, lane, p, hv, coeff, bias, cr.tok0, cr.rows, a, beta);
  const float a_first = sycl::group_broadcast(sg, a[0], 0);
  const float pivot =
      a_first - 0.5f * (a_first - sycl::group_broadcast(sg, a[3], 15));
  bool ok = pivot >= -192.0f;
  CUTE_UNROLL
  for (int jj = 0; jj < 4; ++jj) {
    st_vec(dst, 16 * jj + lane, a[jj]);
    st_vec(dst + static_cast<int64_t>(kC * 4), 16 * jj + lane, beta[jj]);
    ok &= in_mask_range(beta[jj], 0x1p-8f, 0x1p17f);
    ok &= sycl::fabs(a[jj] - pivot) <= 64.0f;
  }
  return ok;
}

/* r_k of the 16 rows whose diagonal block K.K^T fragment (sgm, sgn) holds
 * (F0, F1, F4, F5: block hb = sgm - 2 sgn is 0 or 1; F2, F3 hold none).
 * Lane l has |k_m|^2 of row m = 16 sgm + l at value 16 hb + l. Each value i
 * of the half is broadcast from lane i and kept by a predicated select on
 * lane i, so every register index stays a compile-time one: a select chain
 * on the fragment's own values is turned by the compiler into a load
 * through the lane index, which puts the fragment in private memory. As the
 * two-launch path's K.K^T-diagonal rule: 1 / sqrt(|k|^2 + eps) for raw k,
 * 1 for prenormalized k, 0 on padding rows. Returns the lane's r_k, 0 for
 * F2 and F3. */
template <class SubGroup, class Acc>
CUTE_DEVICE float diag_row_factors(SubGroup const &sg, Acc const &acc, int sgm,
                                   int sgn, int lane, int rows, bool prenorm,
                                   SlmPtr rk) {
  const int hb = sgm - 2 * sgn;
  if (hb != 0 && hb != 1)
    return 0.0f;
  const int e = 16 * sgm + lane;
  float r = e < rows ? 1.0f : 0.0f;
  /* Prenormalized k needs no pick: a uniform branch skips it. */
  if (!prenorm) {
    float d = 0.0f;
    if (hb == 0) {
      CUTE_UNROLL
      for (int i = 0; i < 16; ++i) {
        const float x = sycl::group_broadcast(sg, acc(i), i);
        d = lane == i ? x : d;
      }
    } else {
      CUTE_UNROLL
      for (int i = 0; i < 16; ++i) {
        const float x = sycl::group_broadcast(sg, acc(16 + i), i);
        d = lane == i ? x : d;
      }
    }
    r = e < rows ? 1.0f / sycl::sqrt(d + kEps) : 0.0f;
  }
  st_vec(rk, e, r);
  return r;
}

/* ---------------- K-side producers ---------------- */

/* Chunk cr's gate rows (a and b: 16 B from head hv0 of each token row) into
 * L1: the gate tasks' per-token gathers would each wait on memory. Only where
 * the rows form a valid 2D surface (rows of at least 64 B, a multiple of
 * 16 B, starting on a 64 B line). */
CUTE_DEVICE void prefetch_gate_rows(Problem const &p, Unit const &u,
                                    ChunkRows const &cr) {
#if defined(__SYCL_DEVICE_ONLY__)
  const int row_bytes = p.gate.tok_stride * 4;
  if (row_bytes < 64 || row_bytes % 16 != 0)
    return;
  CUTE_UNROLL
  for (int ab = 0; ab < 2; ++ab) {
    const float *base =
        (ab == 0 ? p.gate.a : p.gate.b) + cr.tok0 * p.gate.tok_stride;
    if (reinterpret_cast<uintptr_t>(base) % 64 != 0)
      continue;
    int *pl = __builtin_IB_subgroup_createBlock2DAddressPayload(
        reinterpret_cast<long>(base), row_bytes - 1, cr.rows - 1, row_bytes - 1,
        u.hv0, 0, 4, 32, 1);
    CUTE_UNROLL
    for (int y = 0; y < kC; y += 32) {
      __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(pl, y);
      XE_PREFETCH_2D<32, 32, 4>::copy(pl);
    }
  }
#else
  (void)p, (void)u, (void)cr;
#endif
}

/* Conv: a producer's walk over the work-group's chunk sequence (the same
 * unit list and gc as its own loop), ahead of its own chunk, for its q/k
 * tiles lo .. hi - 1. */
struct ConvCursor {
  int unit = 0, c = 0;
  uint32_t g = 0;
  int lo = 0, hi = 0;
  FlagPtr count = nullptr;
  Unit u{};
};

template <class MakeUnit>
CUTE_DEVICE void conv_seek(ConvCursor &a, int units, int grid,
                           MakeUnit const &make_unit) {
  for (; a.unit < units; a.unit += grid) {
    a.u = make_unit(a.unit);
    if (a.u.nchunks > 0)
      break;
  }
  a.c = 0;
}

/* This producer's tiles of every chunk up to upto. */
template <int G, int R, class SubGroup, class MakeUnit>
CUTE_DEVICE void conv_ahead(SubGroup const &sg, int lane, Problem const &p,
                            FlagPtr flags, ConvCursor &a, uint32_t upto,
                            int units, int grid, MakeUnit const &make_unit) {
  if (a.lo >= a.hi)
    return;
  while (a.unit < units && a.g <= upto) {
    conv_slot_free<G, R>(sg, lane, flags, a.g);
    T *slot = a.u.ring + int64_t(a.g % kConvSlots) * kRingSlotElems;
    for (int b = a.lo / kConvRowTiles; b * kConvRowTiles < a.hi; ++b)
      conv_run(lane, p, a.u.seq, a.u.hk, a.u.bos, a.u.len, a.c, slot, b,
               sycl::max(a.lo - b * kConvRowTiles, 0),
               sycl::min(a.hi - b * kConvRowTiles, kConvRowTiles));
    conv_count(sg, lane, a.count + kLine * 2 * (a.g % kConvSlots));
    ++a.g;
    if (++a.c == a.u.nchunks) {
      a.unit += grid;
      conv_seek(a, units, grid, make_unit);
    }
  }
}

/* Conv: ahead(sg, lane, g) convolves this producer's q/k tiles of every
 * chunk up to g. */
template <int G, int R, class StateT, bool Conv = false, class Ahead = int,
          class SubGroup>
CUTE_DEVICE void kside_unit(SubGroup const &sg, int lane, int me,
                            Problem const &p, Unit const &u, SlmPtr slm,
                            FlagPtr flags, uint32_t &gc,
                            Ahead const &ahead = Ahead{}) {
  using L = SlmLayout<G, R>;
  /* This producer's task slot (see kGatesAlone); me itself at G = 1 and 3. */
  const int tm = L::kGatesAlone ? (me + L::kShift) % L::kKProd : me;
  /* Slot tm runs tasks tm, tm + kKProd, ... (kGatesAlone: only its K.K^T and
   * norm tasks); first(lo) is its first task at or after lo. */
  auto first = [&](int lo) {
    return lo + ((tm - lo) % L::kKProd + L::kKProd) % L::kKProd;
  };
  constexpr int kq_step = L::kGatesAlone ? L::kKqSlots : L::kKProd;
  const int t_kk = first(0),
            t_kq = L::kGatesAlone ? (tm >= L::kKqSlot0 && tm < L::kGateSlot0
                                         ? kTaskKQ + tm - L::kKqSlot0
                                         : kTaskNorm)
                                  : first(kTaskKQ + (L::kHeadKQ ? G : 0)),
            t_nm = first(kTaskNorm),
            t_gt = L::kGatesAlone
                       ? (tm >= L::kGateSlot0 ? kTaskGate + tm - L::kGateSlot0
                                              : L::kTasks)
                       : first(kTaskGate);
  /* Most q row-factor tasks one producer has. */
  constexpr int kNormPer = (kNormTasks + L::kKProd - 1) / L::kKProd;
  const bool kside_gates = !gates_on_heads<G>(p) && (!L::kHeadKQ || me == 0);
  for (int c = 0; c < u.nchunks; ++c, ++gc) {
    SlmPtr ks = slm + L::kKs + (gc & 1) * L::kKsBytes;
    if constexpr (Conv) {
      ahead(sg, lane, gc); // the first chunk
      conv_ready(sg, lane, p, u, gc);
    }
    const ChunkRows cr =
        Conv ? chunk_rows_ring(p, u, c, gc) : chunk_rows(p, u, c);
    const int rows = cr.rows;
    auto Kt = chunk_rows_view(cr.kp, rows, cr.qk_row);
    /* Whether every factor this producer stores for the chunk is in mask
     * range; voted once before the release, so that no check waits on a
     * factor's sqrt in between its tasks. G = 1 keeps the per-element form. */
    bool in_range = true;
    /* G = 2 only: at G = 3 the gate rows are off the critical path; at G = 1
     * the K-side already sets the period. */
    if constexpr (L::kFactorMasks && !Conv)
      if (kside_gates && tm == L::kPrefetchSlot && c + 1 < u.nchunks)
        prefetch_gate_rows(p, u, chunk_rows(p, u, c + 1));
    /* Buffer gc & 1 was last read for chunk gc - 2 (kSideMasks: also by the
     * K-side producers' masks). */
    if (gc >= 2) {
      wait_all_at_least<L::kHeadProd, !L::kSideMasks>(
          sg, lane, flags + kLine * L::kKfree, gc - 1);
      if constexpr (L::kSideMasks)
        wait_all_at_least<L::kMaskProd, false>(
            sg, lane, flags + kLine * L::kMdone, gc - 1);
    }

    CUTE_NO_UNROLL
    for (int t = t_kk; t < kTaskKQ; t += L::kKProd)
      product_frag(Kt, Kt, frag_m(t), frag_n(t), ks + kKsKK + static_cast<int64_t>(t * kFragBytes),
                   lane, [&](auto const &acc) {
                     const float r =
                         diag_row_factors(sg, acc, frag_m(t), frag_n(t), lane,
                                          rows, p.prenorm, ks + kKsRk);
                     if constexpr (L::kFactorMasks)
                       in_range &= in_mask_range(r, 0x1p-25f, 0x1p17f);
                   });
    CUTE_NO_UNROLL
    for (int t = t_kq; t < kTaskNorm; t += kq_step) {
      kq_frag(cr, t - kTaskKQ, ks, lane);
    }

    /* q's row factors of 16 rows per task, lane = token 16 j + lane: the
     * two-launch path's norm prologue for q; 0 on padding rows. Every run of
     * this producer's tasks is in flight before the first sum. */
    if (t_nm < kTaskGate) {
      if (p.prenorm) {
        CUTE_NO_UNROLL
        for (int t = t_nm; t < kTaskGate; t += L::kKProd) {
          const int e = 16 * (t - kTaskNorm) + lane;
          st_vec(ks + kKsRq, e, e < rows ? p.q_scale : 0.0f);
        }
        if constexpr (L::kFactorMasks)
          in_range &= in_mask_range(p.q_scale, 0x1p-33f, 0x1p34f);
      } else {
        RawBVec wx[kNormPer][kDk / 16];
        CUTE_UNROLL
        for (int j = 0; j < kNormPer; ++j) {
          const int e = 16 * (t_nm + j * L::kKProd - kTaskNorm) + lane;
          const int64_t row = int64_t(e < rows ? e : 0) * cr.qk_row;
          CUTE_UNROLL
          for (int s = 0; s < kDk / 16; ++s)
            wx[j][s] = ld_run(cr.qp + row + static_cast<int64_t>(16 * s));
        }
        CUTE_UNROLL
        for (int j = 0; j < kNormPer; ++j) {
          const int t = t_nm + j * L::kKProd;
          const int e = 16 * (t - kTaskNorm) + lane;
          float sx = 0.0f;
          CUTE_UNROLL
          for (int s = 0; s < kDk / 16; ++s) {
            CUTE_UNROLL
            for (int i = 0; i < 8; ++i) {
              const float x0 = bf_lo(wx[j][s][i]);
              const float x1 = bf_hi(wx[j][s][i]);
              sx += x0 * x0 + x1 * x1;
            }
          }
          if (t < kTaskGate) {
            const float r = e < rows ? p.q_scale / sycl::sqrt(sx + kEps) : 0.0f;
            st_vec(ks + kKsRq, e, r);
            if constexpr (L::kFactorMasks)
              in_range &= in_mask_range(r, 0x1p-33f, 0x1p34f);
          }
        }
      }
    }

    constexpr int gt_step = L::kHeadKQ ? 1 : L::kKProd;
    CUTE_NO_UNROLL
    for (int t = kside_gates ? t_gt : L::kTasks; t < L::kTasks; t += gt_step) {
      const int h = t - kTaskGate;
      const int hv = u.hv0 + h;
      if constexpr (L::kFactorMasks) {
        in_range &= gates_to_slm<Conv>(
            sg, lane, p, hv, p.gate.coeff(hv), p.gate.bias(hv), cr,
            ks + kKsGates + static_cast<int64_t>(h * kHeadGateBytes));
      } else {
        gates_to_slm<Conv>(
            sg, lane, p, hv, p.gate.coeff(hv), p.gate.bias(hv), cr,
            ks + kKsGates + static_cast<int64_t>(h * kHeadGateBytes));
      }
    }
    /* G = 2: marks chunk gc's factors as out of mask range (mask_frag) when
     * any lane's are; taken only on extreme inputs. */
    if constexpr (L::kFactorMasks)
      if (!sycl::all_of_group(sg, in_range) && lane == 0)
        LocalU32(flags[kLine * L::kRange + (gc & 1)]).store(gc + 1);
    publish(sg, lane, flags + kLine * (L::kKdone + me), gc + 1);
    if constexpr (L::kSideMasks) {
      /* Mask fragment f of chain h. Inputs: every K-side task of the chunk.
       * Outputs: L^T into the chain's copy gc & 1, last read by its head
       * producers for chunk gc - 2 (both raise ready at the end of a chunk),
       * and O2^T into the chain's slot, released by its consumers. */
      if (L::kKProd == L::kMaskProd || me < L::kMaskProd) {
        const int h = me / kFrags, f = me - h * kFrags;
        const int r = gc % R;
        wait_all_at_least<L::kKProd, false>(sg, lane, flags + kLine * L::kKdone,
                                            gc + 1);
        const bool factors_in_range =
            !L::kFactorMasks ||
            *reinterpret_cast<VFlagPtr>(flags + kLine * L::kRange + (gc & 1)) !=
                gc + 1;
        if (gc >= 2) {
          const int r2 = (gc - 2) % R;
          wait_at_least(sg, lane, flags + kLine * (L::kReadyA + h * R + r2),
                        gc - 1);
          wait_at_least(sg, lane, flags + kLine * (L::kReadyB + h * R + r2),
                        gc - 1);
        }
        wait_at_least(sg, lane, flags + kLine * (L::kDone + h * R + r),
                      uint32_t(kChainSGs) * (gc / R));
        mask_frag<StateT, L::kFactorMasks>(
            sg, lane, f, ks, ks + kKsGates + static_cast<int64_t>(h * kHeadGateBytes),
            slm + L::kLt + (h * 2 + (gc & 1)) * kLtBytes,
            slm + L::kSlots + (h * R + r) * kSlotBytes, factors_in_range);
        publish(sg, lane, flags + kLine * (L::kMdone + me), gc + 1);
      }
    }
    /* Conv: after this chunk's tasks, off the K.K^T critical path. */
    if constexpr (Conv) {
      ahead(sg, lane, gc + kConvAheadK);
    }
  }
}

/* ---------------- head producers ---------------- */

/* Both masks of fragment f from one decay factor per element:
 *   L^T(m, n)  = beta[n] r_k[n] r_k[m] e^min(a[n] - a[m], 0) K.K^T  (n > m),
 *                1 on the diagonal, 0 below;
 *   O2^T(m, n) = r_k[m] r_q[n] e^min(a[n] - a[m], 0) K.Q^T          (n >= m),
 * m = row (16 sgm + v % 16), n = column (32 sgn + 16 (v / 16) + lane). L^T goes
 * to the producer's fp32 copy, O2^T to the slot's B tile. */
template <class StateT, bool kFactor, class SubGroup>
CUTE_DEVICE void mask_frag(SubGroup const &sg, int lane, int f, SlmPtr ks,
                           SlmPtr gv, SlmPtr lt, SlmPtr slot, bool in_range) {
  MMA32 mma32{};
  auto thr32 = mma32.get_slice(lane);
  const int sgm = frag_m(f), sgn = frag_n(f);
  float x[32], y[32];
  ld_runs(ks + kKsKK + static_cast<int64_t>(f * kFragBytes), lane, x, 0, 4);
  ld_runs(ks + kKsKQ + static_cast<int64_t>(f * kFragBytes), lane, y, 0, 4);
  const float a_r = ld_vec(gv, 16 * sgm + lane);
  const float rk_r = ld_vec(ks + kKsRk, 16 * sgm + lane);
  float a_c[2], b_c[2], rk_c[2], rq_c[2];
  CUTE_UNROLL
  for (int hb = 0; hb < 2; ++hb) {
    const int n = 16 * (2 * sgn + hb) + lane;
    a_c[hb] = ld_vec(gv, n);
    b_c[hb] = ld_vec(gv + static_cast<int64_t>(kC * 4), n);
    rk_c[hb] = ld_vec(ks + kKsRk, n);
    rq_c[hb] = ld_vec(ks + kKsRq, n);
  }
  auto Fo = thr32.partition_sg_fragment_C(
      make_identity_tensor(make_shape(_16{}, _32{})));
  /* While the chunk's decay a[0] - a[63] is at most 127, e^(a_c - a_m) =
   * e^(a_c - P) e^(P - a_m) about the mid cumsum P: one exp per row lane and
   * one per column block, both factors within e^[-64, 64]. Elements below the
   * diagonal may overflow there; the masks select them away. r_k, r_q and
   * beta join these factors first, so the K-side producers check their range
   * (in_range, see in_mask_range). Otherwise the per-element form below. */
  const float a_first = ld_vec(gv, 0), decay = a_first - ld_vec(gv, kC - 1);
  /* 127, not 128: P can round by half an ulp of a. */
  const bool factor = kFactor && in_range && decay <= 127.0f;
  /* Not (a_first + a_last) / 2: that sum overflows for cumsums near the fp32
   * limit, and fast math folds 0.5 a_first + 0.5 a_last back into it. */
  const float pivot = a_first - 0.5f * decay;
  const float row_f =
      factor ? rk_r * sycl::native::exp2((pivot - a_r) * kLog2e) : 0.0f;
  /* Each 16 x 16 block (rows 16 sgm.., columns 16 cb..) has one shape for
   * every lane: strictly upper (both masks keep every element), diagonal
   * (column lane against row i) or below the diagonal (zeros). A uniform
   * branch picks it, so only diagonal blocks compare per element. The
   * products keep the single-expression order:
   *   e = native::exp(fmin(a_c - a_m, 0)), L^T = ((bk r_k[m]) e) K.K^T,
   *   O2^T = ((r_k[m] rq_c) e) K.Q^T.
   * A block's 16 elements go through each step together (named arrays, one
   * step per loop), so their chains overlap; written element by element,
   * the compiler runs each element's chain through the same accumulator
   * register, one element after another. */
  CUTE_UNROLL
  for (int hb = 0; hb < 2; ++hb) {
    const int cb = 2 * sgn + hb;
    const float bk = b_c[hb] * rk_c[hb];
    /* The decay factors and the two masks' scale factors of the block's 16
     * rows. native::exp(t) is exp2(t * log2(e)): its two steps are written
     * out so that each runs over all 16 values in turn. */
    auto factors = [&](float(&pr)[16], float(&po)[16]) {
      if (factor) {
        const float ec = sycl::native::exp2((a_c[hb] - pivot) * kLog2e);
        const float cl = bk * ec, co = rq_c[hb] * ec;
        CUTE_UNROLL
        for (int i = 0; i < 16; ++i) {
          const float rf = sycl::group_broadcast(sg, row_f, i);
          pr[i] = cl * rf;
          po[i] = co * rf;
        }
        return;
      }
      float e[16];
      CUTE_UNROLL
      for (int i = 0; i < 16; ++i)
        e[i] = a_c[hb] - sycl::group_broadcast(sg, a_r, i);
      CUTE_UNROLL
      for (int i = 0; i < 16; ++i)
        e[i] = sycl::fmin(e[i], 0.0f);
      CUTE_UNROLL
      for (int i = 0; i < 16; ++i)
        e[i] = e[i] * kLog2e;
      CUTE_UNROLL
      for (int i = 0; i < 16; ++i)
        e[i] = sycl::native::exp2(e[i]);
      CUTE_UNROLL
      for (int i = 0; i < 16; ++i) {
        pr[i] = bk * sycl::group_broadcast(sg, rk_r, i);
        po[i] = sycl::group_broadcast(sg, rk_r, i) * rq_c[hb];
      }
      CUTE_UNROLL
      for (int i = 0; i < 16; ++i) {
        pr[i] = pr[i] * e[i];
        po[i] = po[i] * e[i];
      }
    };
    if (cb > sgm) {
      float pr[16], po[16];
      factors(pr, po);
      CUTE_UNROLL
      for (int i = 0; i < 16; ++i)
        x[16 * hb + i] = pr[i] * x[16 * hb + i];
      CUTE_UNROLL
      for (int i = 0; i < 16; ++i)
        Fo(16 * hb + i) = po[i] * y[16 * hb + i];
    } else if (cb == sgm) {
      float pr[16], po[16];
      factors(pr, po);
      CUTE_UNROLL
      for (int i = 0; i < 16; ++i) {
        const float val = pr[i] * x[16 * hb + i];
        x[16 * hb + i] = lane > i ? val : (lane == i ? 1.0f : 0.0f);
      }
      CUTE_UNROLL
      for (int i = 0; i < 16; ++i) {
        const float o2 = po[i] * y[16 * hb + i];
        Fo(16 * hb + i) = lane >= i ? o2 : 0.0f;
      }
    } else {
      CUTE_UNROLL
      for (int i = 0; i < 16; ++i) {
        x[16 * hb + i] = 0.0f;
        Fo(16 * hb + i) = 0.0f;
      }
    }
  }
  st_runs(lt + static_cast<int64_t>(f * kFragBytes), lane, x, 0, 4);
  store_C_frag_slm_B<T>(Fo, slot + kSlotO2, sgm, sgn, lane);
}

/* Inverse of a unit-upper 16 x 16 diagonal block of fragment frag (values
 * off .. off + 15, one column per lane), in place in SLM: back substitution,
 * with each row broadcast from the lanes that own it. */
template <class SubGroup>
CUTE_DEVICE void diag_block(SubGroup const &sg, int lane, SlmPtr frag,
                            int off) {
  float col[16];
  ld_runs(frag, lane, col, off / 8, 2);
  CUTE_UNROLL
  for (int r = 14; r >= 0; --r) {
    float row_r[16];
    CUTE_UNROLL
    for (int e = r + 1; e < 16; ++e)
      row_r[e] = sycl::group_broadcast(sg, col[r], e);
    float dot = 0.0f;
    CUTE_UNROLL
    for (int e = r + 1; e < 16; ++e)
      dot -= col[e] * row_r[e];
    if (r != lane)
      col[r] = dot;
  }
  st_runs(frag, lane, col, off / 8, 2);
}

/* Step 2 of a diagonal quadrant: V(b0,b1) = -V(b0,b0) U(b0,b1) V(b1,b1), with
 * the top fragment holding V(b0,b0) | U(b0,b1) and the bottom one V(b1,b1)
 * in its second half; the result replaces the top's second half. */
template <bool kRun> CUTE_DEVICE void step2(int lane, SlmPtr top, SlmPtr bot) {
  MMA16 mma16{};
  auto thr16 = mma16.get_slice(lane);
  Frag32 Ftop, Fbot;
  ld_runs(top, lane, Ftop.v, 0, 4);
  ld_runs(bot, lane, Fbot.v + 16, 2, 2);
  auto A16 = thr16.partition_sg_fragment_A(
      make_identity_tensor(make_shape(_16{}, _16{})));
  auto C16 = thr16.partition_sg_fragment_C(
      make_identity_tensor(make_shape(_16{}, _16{})));
  CUTE_UNROLL
  for (int i = 0; i < 16; ++i)
    A16(i) = narrow_from_float<T>(Ftop(i));
  uint32_t bw[8];
  pack_C_frag_B<1, 1, kRun>(Ftop, 16, 16, bw);
  auto B16 = make_tensor(make_rmem_ptr(bw), Layout<Shape<_8, _1, _1>>{});
  cute::gemm(mma16.without_acc(), A16, B16, C16);
  CUTE_UNROLL
  for (int i = 0; i < 16; ++i)
    A16(i) = narrow_from_float<T>(-C16(i));
  pack_C_frag_B<1, 1, kRun>(Fbot, 16, 16, bw);
  cute::gemm(mma16.without_acc(), A16, B16, C16);
  float out[16];
  CUTE_UNROLL
  for (int i = 0; i < 16; ++i)
    out[i] = C16(i);
  st_runs(top, lane, out, 2, 2);
}

/* B operand of the 32 x 32 x 32 product: rows k 0..15 from the top fragment,
 * 16..31 from the bottom one, columns in n-blocks na. */
template <bool kRun, class FT, class FB>
CUTE_DEVICE void pack_pair(FT const &Ftop, FB const &Fbot, uint32_t (&bw)[32]) {
  if constexpr (kRun) {
    CUTE_UNROLL
    for (int na = 0; na < 2; ++na) {
      const RawBVec top = narrow_run(Ftop, 16 * na);
      const RawBVec bot = narrow_run(Fbot, 16 * na);
      __builtin_memcpy(&bw[8 * na], &top, sizeof(top));
      __builtin_memcpy(&bw[8 * na + 16], &bot, sizeof(bot));
    }
  } else {
    CUTE_UNROLL
    for (int ka = 0; ka < 2; ++ka) {
      CUTE_UNROLL
      for (int na = 0; na < 2; ++na) {
        CUTE_UNROLL
        for (int j = 0; j < 8; ++j) {
          const float lo_f =
              ka == 0 ? Ftop(2 * j + 16 * na) : Fbot(2 * j + 16 * na);
          const float hi_f =
              ka == 0 ? Ftop(2 * j + 1 + 16 * na) : Fbot(2 * j + 1 + 16 * na);
          T lo = narrow_from_float<T>(lo_f), hi = narrow_from_float<T>(hi_f);
          uint16_t l = 0, h = 0;
          __builtin_memcpy(&l, &lo, 2);
          __builtin_memcpy(&h, &hi, 2);
          bw[j + 8 * na + 16 * ka] = uint32_t(l) | (uint32_t(h) << 16);
        }
      }
    }
  }
}

/* (L^-1 diag beta)^T row scale of fragment (sgm, .) and its bf16 piece of the
 * slot's L^-1 tile. */
template <bool kFastRow = false, class SubGroup, class F>
CUTE_DEVICE void rowscale_store(SubGroup const &sg, int lane, F &src,
                                float const (&beta4)[4], int sgm, int sgn,
                                SlmPtr tile) {
  MMA32 mma32{};
  auto thr32 = mma32.get_slice(lane);
  auto Fc = thr32.partition_sg_fragment_C(
      make_identity_tensor(make_shape(_16{}, _32{})));
  /* beta of row 16 sgm + v % 16; sgm is a compile-time value at every call. */
  if constexpr (kFastRow) {
    const float b_lane = beta4[sgm];
    CUTE_UNROLL
    for (int r = 0; r < 16; ++r) {
      const float b = sycl::group_broadcast(sg, b_lane, r);
      Fc(r) = src(r) * b;
      Fc(16 + r) = src(16 + r) * b;
    }
  } else {
    CUTE_UNROLL
    for (int v = 0; v < 32; ++v) {
      float b = 0.0f;
      CUTE_UNROLL
      for (int j = 0; j < 4; ++j)
        if (j == sgm)
          b = sycl::group_broadcast(sg, beta4[j], v % 16);
      Fc(v) = src(v) * b;
    }
  }
  store_C_frag_slm_B<T>(Fc, tile, sgm, sgn, lane);
}

/* Conv: ahead(sg, lane, g) convolves this producer's q/k tiles of every
 * chunk up to g. */
template <int G, int R, class StateT, bool Conv = false, class Ahead = int,
          class SubGroup>
CUTE_DEVICE void head_unit(SubGroup const &sg, int lane, int q,
                           Problem const &p, Unit const &u, SlmPtr slm,
                           FlagPtr flags, uint32_t &gc,
                           Ahead const &ahead = Ahead{}) {
  using L = SlmLayout<G, R>;
  const int h = q >> 1;
  const bool side_b = (q & 1) != 0;
  const int f0 = side_b ? kSideBFirstMask : 0;
  const int fd = side_b ? kSideBFirstDiag : 0;
  FlagPtr lt3_w = flags + kLine * (L::kLt3 + h);
  FlagPtr kfree_w = flags + kLine * (L::kKfree + q);
  FlagPtr hand_w = flags + kLine * (L::kHand + h);
  MMAQ mmaq{};
  auto thrq = mmaq.get_slice(lane);
  /* gates_on_heads: this producer's own gate copy, written and read back by
   * the same lanes (lane l keeps tokens 16 j + l), so no flag guards it. */
  const bool own_gates = gates_on_heads<G>(p);
  const int hv = u.hv0 + h;
  SlmPtr hg = slm + L::kHg + q * kHeadGateBytes;
  float g_coeff = 0.0f, g_bias = 0.0f;
  if (own_gates) {
    g_coeff = p.gate.coeff(hv);
    g_bias = p.gate.bias(hv);
  }
  for (int c = 0; c < u.nchunks; ++c, ++gc) {
    if constexpr (Conv) {
      ahead(sg, lane, gc + kConvAhead - 1); // the first chunks
    }
    const int r = gc % R;
    SlmPtr lt = slm + L::kLt +
                (h * L::kLtCopies + (L::kSideMasks ? (gc & 1) : 0)) * kLtBytes;
    SlmPtr slot = slm + L::kSlots + (h * R + r) * kSlotBytes;
    SlmPtr ks = slm + L::kKs + (gc & 1) * L::kKsBytes;
    SlmPtr gv = own_gates ? hg : ks + kKsGates + static_cast<int64_t>(h * kHeadGateBytes);
    const ChunkRows cr = chunk_rows(p, u, c);
    if (own_gates)
      gates_to_slm(sg, lane, p, hv, g_coeff, g_bias, cr, hg);
    if constexpr (L::kHeadKQ) {
      if (!side_b) {
        /* K.Q^T fragment F h into the K-side scratch of the chunk's parity,
         * last read for chunk gc - 2 by every head producer's masks. */
        if (gc >= 2)
          wait_all_at_least<L::kHeadProd>(sg, lane, flags + kLine * L::kKfree,
                                          gc - 1);
        kq_frag(cr, h, ks, lane);
        publish(sg, lane, flags + kLine * (L::kKqdone + h), gc + 1);
      }
    }
    /* The slot's previous use (chunk gc - R) is released by the chain's
     * consumers, and the K-side of chunk gc is in (for side A under kHeadKQ,
     * also F0-F2 at the contiguous words kKqdone = kKdone + kKProd). */
    wait_at_least(sg, lane, flags + kLine * (L::kDone + h * R + r),
                  uint32_t(kChainSGs) * (gc / R));
    if constexpr (L::kHeadKQ) {
      if (!side_b)
        wait_all_at_least<L::kKProd + G, true>(
            sg, lane, flags + kLine * L::kKdone, gc + 1);
      else
        wait_all_at_least<L::kKProd, true>(sg, lane, flags + kLine * L::kKdone,
                                           gc + 1);
    } else {
      wait_all_at_least<L::kKProd, false>(sg, lane, flags + kLine * L::kKdone,
                                          gc + 1);
    }

    float beta4[4];
    CUTE_UNROLL
    for (int j = 0; j < 4; ++j)
      beta4[j] = ld_vec(gv + static_cast<int64_t>(kC * 4), 16 * j + lane);
    if (side_b) {
      float a4[4], rk4[4], rq4[4];
      CUTE_UNROLL
      for (int j = 0; j < 4; ++j) {
        a4[j] = ld_vec(gv, 16 * j + lane);
        rk4[j] = ld_vec(ks + kKsRk, 16 * j + lane);
        rq4[j] = ld_vec(ks + kKsRq, 16 * j + lane);
      }
      const float g_last = sycl::group_broadcast(sg, a4[3], 15);
      CUTE_UNROLL
      for (int j = 0; j < 4; ++j) {
        st_vec(slot + kSlotF1, 16 * j + lane,
               sycl::native::exp(a4[j]) * rk4[j]);
        st_vec(slot + kSlotF3, 16 * j + lane,
               rk4[j] * sycl::native::exp(g_last - a4[j]));
        st_vec(slot + kSlotF2, 16 * j + lane,
               rq4[j] * sycl::native::exp(a4[j]));
      }
      if (lane == 0)
        st_vec(slot + kSlotMisc, 0, sycl::native::exp(g_last));
    }
    if constexpr (L::kSideMasks) {
      /* The K-side applied the masks: side A reads F0-F3 (F2, F3 in step 3),
       * side B F4, F5. This producer's reads of the K-side scratch are done. */
      publish(sg, lane, kfree_w, gc + 1);
      FlagPtr md = flags + kLine * (L::kMdone + h * kFrags);
      if (side_b)
        wait_all_at_least<kSideBMaskReads, false>(
            sg, lane, md + static_cast<int64_t>(kSideBFirstDiag * kLine), gc + 1);
      else
        wait_all_at_least<kSideAMaskReads, false>(sg, lane, md, gc + 1);
    } else {
      CUTE_NO_UNROLL
      for (int i = 0; i < kMasksPerSide; ++i) {
        mask_frag<StateT, false>(sg, lane, f0 + i, ks, gv, lt, slot);
        if (side_b && i == 0)
          publish(sg, lane, lt3_w, gc + 1);
      }
      publish(sg, lane, kfree_w, gc + 1);
    }

    CUTE_NO_UNROLL
    for (int i = 0; i < 2; ++i)
      diag_block(sg, lane, lt + static_cast<int64_t>((fd + i) * kFragBytes), 16 * i);
    step2<G == 2>(lane, lt + static_cast<int64_t>(fd * kFragBytes), lt + static_cast<int64_t>((fd + 1) * kFragBytes));

    auto AQ = thrq.partition_sg_fragment_A(
        make_identity_tensor(make_shape(_32{}, _32{})));
    auto CQ = thrq.partition_sg_fragment_C(
        make_identity_tensor(make_shape(_32{}, _32{})));
    uint32_t bw[32];
    auto BQ = make_tensor(make_rmem_ptr(bw), Layout<Shape<_8, _2, _2>>{});
    if (!side_b) {
      /* P = Q0^-1 U_TR: Q0^-1 = (F0 | F1) as A, U_TR = (F2 ; F3) as B. Side
       * A hands P over in fp32; side B negates it. */
      Frag32 F0, F1;
      ld_runs(lt + static_cast<int64_t>(0 * kFragBytes), lane, F0.v, 0, 4);
      ld_runs(lt + static_cast<int64_t>(1 * kFragBytes), lane, F1.v, 0, 4);
      CUTE_UNROLL
      for (int v = 0; v < 64; ++v) {
        const int m = v % 32, kb = v / 32;
        AQ(v) = narrow_from_float<T>(m < 16 ? F0(m + 16 * kb)
                                            : F1((m - 16) + 16 * kb));
      }
      if constexpr (!L::kSideMasks)
        wait_at_least(sg, lane, lt3_w, gc + 1);
      {
        Frag32 F2, F3;
        ld_runs(lt + static_cast<int64_t>(2 * kFragBytes), lane, F2.v, 0, 4);
        ld_runs(lt + static_cast<int64_t>(3 * kFragBytes), lane, F3.v, 0, 4);
        pack_pair<G == 2>(F2, F3, bw);
      }
      cute::gemm(mmaq.without_acc(), AQ, BQ, CQ);
      float hq[64];
      CUTE_UNROLL
      for (int v = 0; v < 64; ++v)
        hq[v] = CQ(v);
      st_runs(slot + kSlotHand, lane, hq, 0, 8);
      publish(sg, lane, hand_w, gc + 1);
      rowscale_store<!L::kSideMasks>(sg, lane, F0, beta4, 0, 0,
                                     slot + kSlotLinv);
      rowscale_store<!L::kSideMasks>(sg, lane, F1, beta4, 1, 0,
                                     slot + kSlotLinv);
      publish(sg, lane, flags + kLine * (L::kReadyA + h * R + r), gc + 1);
    } else {
      Frag32 F4, F5;
      ld_runs(lt + static_cast<int64_t>(4 * kFragBytes), lane, F4.v, 0, 4);
      ld_runs(lt + static_cast<int64_t>(5 * kFragBytes), lane, F5.v, 0, 4);
      /* Q1^-1 = (F4 ; F5) as B, before the row scale. */
      pack_pair<G == 2>(F4, F5, bw);
      rowscale_store<!L::kSideMasks>(sg, lane, F4, beta4, 2, 1,
                                     slot + kSlotLinv);
      rowscale_store<!L::kSideMasks>(sg, lane, F5, beta4, 3, 1,
                                     slot + kSlotLinv);
      wait_at_least(sg, lane, hand_w, gc + 1);
      {
        /* The inverse's top-right quadrant, (-P) Q1^-1: -P as A. */
        float hq[64];
        ld_runs(slot + kSlotHand, lane, hq, 0, 8);
        CUTE_UNROLL
        for (int v = 0; v < 64; ++v)
          AQ(v) = narrow_from_float<T>(-hq[v]);
      }
      cute::gemm(mmaq.without_acc(), AQ, BQ, CQ);
      Frag32 F2, F3;
      CUTE_UNROLL
      for (int v = 0; v < 64; ++v) {
        const int m = v % 32, nb = v / 32;
        if (m < 16)
          F2(m + 16 * nb) = CQ(v);
        else
          F3((m - 16) + 16 * nb) = CQ(v);
      }
      rowscale_store<!L::kSideMasks>(sg, lane, F2, beta4, 0, 1,
                                     slot + kSlotLinv);
      rowscale_store<!L::kSideMasks>(sg, lane, F3, beta4, 1, 1,
                                     slot + kSlotLinv);
      publish(sg, lane, flags + kLine * (L::kReadyB + h * R + r), gc + 1);
    }
    /* Conv: after this chunk's hand-off, off its critical path. */
    if constexpr (Conv) {
      ahead(sg, lane, gc + kConvAhead);
    }
  }
}

/* ---------------- kernel ---------------- */

/* Every sub-group walks the same unit list (unit = wg, wg + grid, ...) and
 * counts the same chunk sequence gc, so the ring slot gc % R, the scratch
 * parity gc & 1 and every flag value continue across units with no reset;
 * the protocol relies on that.
 *
 * The producers never touch the state, but they take StateT as well, so
 * the fp32 and bf16 kernels share none of this file's lambdas: a lambda
 * called from both is inlined differently than one called from one kernel,
 * which would change the fp32 kernels' code. */
template <int G, int R, class StateT, bool Ckpt, class CkptRowT, bool kL1,
          bool Conv = false, bool InitFlags = false>
CUTE_DEVICE void prefill_body(sycl::nd_item<1> item, SlmPtr slm,
                              Problem const &p, int batch) {
  using L = SlmLayout<G, R>;
  static_assert(!Conv || (G == 2 && !Ckpt && !kL1 && L::kSlmState &&
                          L::kKProd + L::kHeadProd == kConvProducers),
                "the conv front end is built for two chains, no checkpoints, "
                "16 producers sharing the q/k tiles");
  auto sg = item.get_sub_group();
  const int sg_id = static_cast<int>(sg.get_group_linear_id());
  const int lane = static_cast<int>(sg.get_local_linear_id());
  const int lid = static_cast<int>(item.get_local_linear_id());
  FlagPtr flags = reinterpret_cast<FlagPtr>(slm + L::kFlags);
  for (int i = lid; i < (L::kLines + (Conv ? kConvFlagLines : 0)) * kLine;
       i += kWgSize)
    flags[i] = 0;
  /* The (2,0) and (3,0) blocks of every L^-1 and O2 tile stay zero. */
  constexpr int kZeroWords = kZeroRunBytes / 4;
  for (int i = lid; i < G * R * 2 * 2 * kZeroWords; i += kWgSize) {
    const int tile = i / (2 * kZeroWords);
    const int w = i - tile * 2 * kZeroWords;
    const int off =
        (w < kZeroWords ? kZeroRun0 : kZeroRun1 - kZeroRunBytes) + 4 * w;
    reinterpret_cast<FlagPtr>(slm + L::kSlots + (tile >> 1) * kSlotBytes +
                              (tile & 1) * kSlmBTileBytes)[off / 4] = 0;
  }
  sycl::group_barrier(item.get_group());
  if constexpr (L::kActiveSGs < kSGs) {
    if (sg_id >= L::kActiveSGs)
      return;
  }

  const int wg = static_cast<int>(item.get_group(0));
  uint32_t gc = 0;
  const int kv = p.hv / p.hk;
  const int groups = kv / G;
  const int units = batch * p.hk * groups;
  const int grid = static_cast<int>(item.get_group_range(0));
  const int total = p.starts.total_seqlen;
  const bool bounds_ok = p.starts[batch] == total;
  auto make_unit = [&](int unit) -> Unit {
    const int seq = unit / (p.hk * groups);
    const int rem = unit - seq * p.hk * groups;
    const int khead = rem / groups;
    Unit u;
    u.seq = seq;
    u.hk = khead;
    u.hv0 = khead * kv + (rem - khead * groups) * G;
    const int bos = sycl::clamp(p.starts[seq], 0, total);
    const int eos = sycl::clamp(p.starts[seq + 1], bos, total);
    u.bos = bos;
    u.len = bounds_ok ? eos - bos : 0;
    u.nchunks = (u.len + kC - 1) / kC;
    u.seq_state = int64_t(seq) * p.state_stride_0;
    if constexpr (Conv) {
      u.ring = p.conv.ring + int64_t(wg) * kConvSlots * kRingSlotElems;
      u.conv_done = flags + kLine * L::kLines;
      u.vtile =
          slm + L::kSlmBytes + kConvFlagLines * kLine * 4 + sg_id * kVTileBytes;
    }
    return u;
  };
  if constexpr (Conv) {
    /* Role split outside the unit loop, so LICM does not hoist conv state
     * across consumer_unit. */
    if (sg_id < L::kCons) {
      const int h = sg_id / kChainSGs;
      for (int unit = wg; unit < units; unit += grid) {
        Unit u = make_unit(unit);
        consumer_unit<G, R, L::kSlmState, L::kDirectO, StateT, Ckpt, CkptRowT,
                      kL1, Conv,
                      Conv || InitFlags>(
            sg, lane, sg_id - h * kChainSGs, p, u, u.hv0 + h,
            slm + L::kSlots + h * R * kSlotBytes,
            slm + L::kOTiles + h * kChainOBytes,
            flags + kLine * (L::kReadyA + h * R),
            flags + kLine * (L::kReadyB + h * R),
            flags + kLine * (L::kDone + h * R),
            flags + kLine * (L::kPair + h * kChainSGs),
            slm + L::kState + sg_id * kStateBytes, gc);
      }
    } else {
      /* This producer's q/k tiles [lo, hi), from ConvIn::split. */
      const bool head = sg_id < L::kCons + L::kHeadProd;
      const int pr =
          head ? L::kKProd + sg_id - L::kCons : sg_id - L::kCons - L::kHeadProd;
      ConvCursor a;
      a.unit = wg;
      for (int i = 0; i < pr; ++i)
        a.lo += int((p.conv.split >> (4 * i)) & 15u);
      a.hi = a.lo + int((p.conv.split >> (4 * pr)) & 15u);
      a.count = flags + kLine * (L::kLines + (head ? 1 : 0));
      conv_seek(a, units, grid, make_unit);
      auto ahead = [&](auto const &sg_, int lane_, uint32_t upto) {
        conv_ahead<G, R>(sg_, lane_, p, flags, a, upto, units, grid, make_unit);
      };
      if (head) {
        for (int unit = wg; unit < units; unit += grid) {
          Unit u = make_unit(unit);
          head_unit<G, R, StateT, true>(sg, lane, sg_id - L::kCons, p, u, slm,
                                        flags, gc, ahead);
        }
      } else {
        for (int unit = wg; unit < units; unit += grid) {
          Unit u = make_unit(unit);
          kside_unit<G, R, StateT, true>(sg, lane, pr, p, u, slm, flags, gc,
                                         ahead);
        }
      }
    }
  } else if constexpr (L::kSlmState) {
    for (int unit = wg; unit < units; unit += grid) {
      Unit u = make_unit(unit);
      if (sg_id < L::kCons) {
        const int h = sg_id / kChainSGs;
        consumer_unit<G, R, L::kSlmState, L::kDirectO, StateT, Ckpt, CkptRowT,
                      kL1, Conv, Conv || InitFlags>(
            sg, lane, sg_id - h * kChainSGs, p, u, u.hv0 + h,
            slm + L::kSlots + h * R * kSlotBytes,
            slm + L::kOTiles + h * kChainOBytes,
            flags + kLine * (L::kReadyA + h * R),
            flags + kLine * (L::kReadyB + h * R),
            flags + kLine * (L::kDone + h * R),
            flags + kLine * (L::kPair + h * kChainSGs),
            slm + L::kState + sg_id * kStateBytes, gc);
      } else if (sg_id < L::kCons + L::kHeadProd) {
        head_unit<G, R, StateT>(sg, lane, sg_id - L::kCons, p, u, slm, flags,
                                gc);
      } else {
        kside_unit<G, R, StateT, Conv>(
            sg, lane, sg_id - L::kCons - L::kHeadProd, p, u, slm, flags, gc);
      }
    }
  } else {
    /* Keep the loop-invariant sg_id role split outside the unit loop so LICM
     * does not hoist head/kside state across consumer_unit. */
    if (sg_id < L::kCons) {
      const int h = sg_id / kChainSGs;
      for (int unit = wg; unit < units; unit += grid) {
        Unit u = make_unit(unit);
        consumer_unit<G, R, L::kSlmState, L::kDirectO, StateT, Ckpt, CkptRowT,
                      kL1, Conv, Conv || InitFlags>(
            sg, lane, sg_id - h * kChainSGs, p, u, u.hv0 + h,
            slm + L::kSlots + h * R * kSlotBytes,
            slm + L::kOTiles + h * kChainOBytes,
            flags + kLine * (L::kReadyA + h * R),
            flags + kLine * (L::kReadyB + h * R),
            flags + kLine * (L::kDone + h * R),
            flags + kLine * (L::kPair + h * kChainSGs),
            slm + L::kState + sg_id * kStateBytes, gc);
      }
    } else if (sg_id < L::kCons + L::kHeadProd) {
      for (int unit = wg; unit < units; unit += grid) {
        Unit u = make_unit(unit);
        head_unit<G, R, StateT>(sg, lane, sg_id - L::kCons, p, u, slm, flags,
                                gc);
      }
    } else {
      for (int unit = wg; unit < units; unit += grid) {
        Unit u = make_unit(unit);
        kside_unit<G, R, StateT, Conv>(
            sg, lane, sg_id - L::kCons - L::kHeadProd, p, u, slm, flags, gc);
      }
    }
  }
}

/* The checkpoint arguments, a base of the Ckpt kernels only, so the other
 * kernels keep their argument list and with it their code. */
template <bool Ckpt, class CkptRowT> struct CheckpointArgs {};
template <class CkptRowT> struct CheckpointArgs<true, CkptRowT> {
  CkptRowT *__restrict ckpt_state;
  const int64_t *__restrict ckpt_cu_starts;
  int64_t ckpt_rows;
  int ckpt_every;
};

/* The bf16-row instance's StateT: a bf16 state, with bf16 checkpoint rows. */
struct Bf16Rows {};

/* An instance's state pool and checkpoint row types: StateT with fp32 rows,
 * or both bf16 for Bf16Rows. */
template <class StateT> struct InstanceTypes {
  using State = StateT;
  using CkptRow = float;
};
template <> struct InstanceTypes<Bf16Rows> {
  using State = T;
  using CkptRow = T;
};

/* StateT: the state pools' type, float or bf16 (T), or Bf16Rows. Ckpt: the
 * instance stores state checkpoints. InitFlags: the instance reads
 * has_initial_state. */
template <int G, int R, class StateT, bool Ckpt, bool kL1 = false,
          bool InitFlags = false>
struct SingleLaunchPrefillKernel
    : CheckpointArgs<Ckpt, typename InstanceTypes<StateT>::CkptRow> {
  static_assert(!kL1 || G == 3, "kL1: the state is read from global at G 3");
  static_assert(!InitFlags || (!Ckpt && !kL1),
                "InitFlags: the instances without checkpoints or kL1 reads");
  using State = typename InstanceTypes<StateT>::State;
  using CkptRow = typename InstanceTypes<StateT>::CkptRow;
  const T *__restrict q;
  const T *__restrict k;
  const T *__restrict v;
  const float *__restrict g;
  const float *__restrict beta;
  const float *__restrict A_log;
  const float *__restrict dt_bias;
  const int *__restrict query_start_loc;
  const int64_t *__restrict query_start_loc_i64;
  /* Not restrict: the initial state may be read in place from state_out. */
  const State *state_in;
  const bool *__restrict has_initial_state;
  State *state_out;
  T *__restrict o;
  int64_t state_stride_0;
  int batch_size;
  int total_seqlen;
  int num_k_heads;
  int num_v_heads;
  int gates_precomputed;
  int qk_prenormalized;
  float q_scale;
  int negate_output;
  float softplus_beta;
  float softplus_threshold;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    namespace syclex = sycl::ext::oneapi::experimental;
    return syclex::properties{
        syclex::sub_group_size<kLanes>, DEEPKLOX_GRF_PROP(512),
        syclex::work_group_scratch_size(SlmLayout<G, R>::kSlmBytes + 64)};
  }

  CUTE_DEVICE Problem problem() const {
    Problem p;
    p.q = q;
    p.k = k;
    p.v = v;
    p.gate.a = g;
    p.gate.b = beta;
    p.gate.tok_stride = num_v_heads;
    p.gate.head_stride = 1;
    p.gate.precomputed = gates_precomputed != 0;
    p.gate.A_log = A_log;
    p.gate.dt_bias = nullptr;
    p.gate.dt_bias_f32 = dt_bias;
    p.gate.softplus_beta = softplus_beta;
    p.gate.softplus_threshold = softplus_threshold;
    p.starts = SeqStarts{query_start_loc, query_start_loc_i64, total_seqlen};
    p.state_in = state_in;
    p.has_initial_state = has_initial_state;
    p.state_out = state_out;
    p.state_stride_0 = state_stride_0;
    p.o = o;
    p.hk = num_k_heads;
    p.hv = num_v_heads;
    p.prenorm = qk_prenormalized != 0;
    p.q_scale = q_scale;
    p.negate_o = negate_output != 0;
    if constexpr (Ckpt) {
      p.ckpt_state = reinterpret_cast<float *>(this->ckpt_state);
      p.ckpt_cu_starts = this->ckpt_cu_starts;
      p.ckpt_rows = this->ckpt_rows;
      p.ckpt_every = this->ckpt_every;
    }
    return p;
  }

  void operator()(sycl::nd_item<1> item) const {
    const Problem p = problem();
    /* Align work-group scratch to a 64 B SLM line: work_group_scratch_size
     * has 1 B alignment, so any static SLM reservation shifts raw off a line. */
    SlmPtr raw =
        sycl::address_space_cast<sycl::access::address_space::local_space,
                                 sycl::access::decorated::yes>(
            deepklox::scratch_ptr<char>())
            .get();
    const std::uintptr_t rem = reinterpret_cast<std::uintptr_t>(raw) & 63u;
    SlmPtr slm = raw + ((64u - rem) & 63u);
    prefill_body<G, R, State, Ckpt, CkptRow, kL1, false, InitFlags>(item, slm, p,
                                                              batch_size);
  }
};

/* The single launch with the causal conv1d in front (see
 * xe35_single_launch_prefill_conv.hpp): reads mixed_qkv and mixed_ba in
 * place of q, k, v and the gates, and rolls the conv history. */
template <int G, int R, class StateT>
struct SingleLaunchConvPrefillKernel
    : SingleLaunchPrefillKernel<G, R, StateT, false> {
  ConvIn conv;

  /* Then the conv counts and the consumers' v tiles. */
  static constexpr int kSlmBytes = SlmLayout<G, R>::kSlmBytes +
                                   kConvFlagLines * kLine * 4 +
                                   SlmLayout<G, R>::kCons * kVTileBytes;
  static_assert(kSlmBytes + 64 <= kXeCoreSlmBytes,
                "the conv counts and v tiles fit the Xe-core's SLM");

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    namespace syclex = sycl::ext::oneapi::experimental;
    return syclex::properties{syclex::sub_group_size<kLanes>,
                              DEEPKLOX_GRF_PROP(512),
                              syclex::work_group_scratch_size(kSlmBytes + 64)};
  }

  void operator()(sycl::nd_item<1> item) const {
    Problem p = this->problem();
    p.conv = conv;
    SlmPtr raw =
        sycl::address_space_cast<sycl::access::address_space::local_space,
                                 sycl::access::decorated::yes>(
            deepklox::scratch_ptr<char>())
            .get();
    const std::uintptr_t rem = reinterpret_cast<std::uintptr_t>(raw) & 63u;
    prefill_body<G, R, StateT, false, float, false, true>(
        item, raw + ((64u - rem) & 63u), p, this->batch_size);
  }
};

/* Launch `wgs` persistent work-groups (arguments already checked by
 * prefill_supported, so every size fits its int field) with the state pools
 * in StateT (a.bf16_state), storing checkpoints in the Ckpt instances. */
template <int G, int R, class StateT, bool Ckpt, bool kL1, bool InitFlags>
inline void fill_prefill_kernel(
    SingleLaunchPrefillKernel<G, R, StateT, Ckpt, kL1, InitFlags> &kernel,
    PrefillArguments const &a) {
  using Kernel = SingleLaunchPrefillKernel<G, R, StateT, Ckpt, kL1, InitFlags>;
  using State = typename Kernel::State;
  kernel.q = static_cast<const T *>(a.q);
  kernel.k = static_cast<const T *>(a.k);
  kernel.v = static_cast<const T *>(a.v);
  kernel.g = a.g;
  kernel.beta = a.beta;
  kernel.A_log = a.A_log;
  kernel.dt_bias = a.dt_bias;
  kernel.query_start_loc = a.query_start_loc;
  kernel.query_start_loc_i64 = a.query_start_loc_i64;
  kernel.state_in = static_cast<const State *>(a.state_in);
  kernel.has_initial_state = a.has_initial_state;
  kernel.state_out = static_cast<State *>(a.state_out);
  kernel.o = static_cast<T *>(a.o);
  kernel.state_stride_0 = a.state_stride_0;
  kernel.batch_size = static_cast<int>(a.batch_size);
  kernel.total_seqlen = static_cast<int>(a.total_seqlen);
  kernel.num_k_heads = static_cast<int>(a.num_k_heads);
  kernel.num_v_heads = static_cast<int>(a.num_v_heads);
  kernel.gates_precomputed = a.gates_precomputed ? 1 : 0;
  kernel.qk_prenormalized = a.qk_prenormalized ? 1 : 0;
  const float scale = a.scale != 0.0f ? a.scale
                      : a.qk_prenormalized
                          ? 1.0f
                          : 1.0f / std::sqrt(static_cast<float>(kDk));
  kernel.q_scale = std::fabs(scale);
  kernel.negate_output = scale < 0.0f ? 1 : 0;
  kernel.softplus_beta = a.softplus_beta;
  kernel.softplus_threshold = a.softplus_threshold;
  if constexpr (Ckpt) {
    kernel.ckpt_state =
        static_cast<typename Kernel::CkptRow *>(a.checkpoint_state);
    kernel.ckpt_cu_starts = a.checkpoint_cu_starts;
    kernel.ckpt_rows = a.checkpoint_rows;
    kernel.ckpt_every = static_cast<int>(a.checkpoint_every);
  }
}

template <int G, int R, class StateT, bool Ckpt, bool kL1 = false,
          bool InitFlags = false>
inline void submit_prefill(sycl::queue &queue, PrefillArguments const &a,
                           int wgs) {
  SingleLaunchPrefillKernel<G, R, StateT, Ckpt, kL1, InitFlags> kernel{};
  fill_prefill_kernel(kernel, a);
  deepklox::nd_launch(
      queue,
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * kWgSize),
                        sycl::range<1>(kWgSize)),
      kernel);
}

/* submit_prefill with the conv front end: q, k, v and the gates of `a` are
 * unused; conv.ring holds wgs * kConvSlots * kRingSlotElems elements. */
template <int G, int R, class StateT>
inline void submit_conv_prefill(sycl::queue &queue, PrefillArguments const &a,
                                ConvIn const &conv, int wgs) {
  SingleLaunchConvPrefillKernel<G, R, StateT> kernel{};
  fill_prefill_kernel<G, R, StateT, false, false, false>(kernel, a);
  kernel.conv = conv;
  deepklox::nd_launch(
      queue,
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(wgs) * kWgSize),
                        sycl::range<1>(kWgSize)),
      kernel);
}

/* Ring slots per chain. A third slot at G = 3 fits the SLM but shrinks the
 * L1 share the q/k/v reads hit, and is slower. */
inline constexpr int kRingSlots = 2;

/* Whether the device gives instance (G, StateT, Ckpt)'s work-group its SLM
 * and its work-items; a device the query fails on gets the two-launch path. */
template <int G, class StateT, bool Ckpt, bool kL1 = false,
          bool InitFlags = false>
bool instance_fits(sycl::queue &queue, const sycl::device &dev) {
  try {
    const size_t slm = dev.get_info<sycl::info::device::local_mem_size>();
    const auto id = sycl::get_kernel_id<SingleLaunchPrefillKernel<
        G, kRingSlots, StateT, Ckpt, kL1, InitFlags>>();
    const size_t max_wg =
        sycl::get_kernel_bundle<sycl::bundle_state::executable>(
            queue.get_context(), {dev}, {id})
            .get_kernel(id)
            .template get_info<
                sycl::info::kernel_device_specific::work_group_size>(dev);
    return slm >= size_t(SlmLayout<G, kRingSlots>::kSlmBytes + 64) &&
           max_wg >= size_t(kWgSize);
  } catch (const sycl::exception &) {
    return false;
  }
}

/* instance_fits for G = 1, 2 and 3, each with an fp32 and a bf16 state, as
 * fits[G - 1][bf16 state]. */
template <bool Ckpt, bool InitFlags = false>
void instances_fit(sycl::queue &queue, const sycl::device &dev,
                   bool (&fits)[3][2]) {
  fits[0][0] = instance_fits<1, float, Ckpt, false, InitFlags>(queue, dev);
  fits[0][1] = instance_fits<1, T, Ckpt, false, InitFlags>(queue, dev);
  fits[1][0] = instance_fits<2, float, Ckpt, false, InitFlags>(queue, dev);
  fits[1][1] = instance_fits<2, T, Ckpt, false, InitFlags>(queue, dev);
  fits[2][0] = instance_fits<3, float, Ckpt, false, InitFlags>(queue, dev);
  fits[2][1] = instance_fits<3, T, Ckpt, false, InitFlags>(queue, dev);
}

/* submit_prefill for a's instance: G from select_heads_per_group(a)
 * (1, 2 or 3), the state pools in bf16 or fp32 as a.bf16_state says. */
template <bool Ckpt, bool InitFlags = false>
void submit_instance(sycl::queue &queue, PrefillArguments const &a, int wgs) {
  const int64_t g = select_heads_per_group(a);
  if (a.bf16_state) {
    if (g == 3)
      submit_prefill<3, kRingSlots, T, Ckpt, false, InitFlags>(queue, a, wgs);
    else if (g == 2)
      submit_prefill<2, kRingSlots, T, Ckpt, false, InitFlags>(queue, a, wgs);
    else
      submit_prefill<1, kRingSlots, T, Ckpt, false, InitFlags>(queue, a, wgs);
  } else {
    if (g == 3)
      submit_prefill<3, kRingSlots, float, Ckpt, false, InitFlags>(
          queue, a, wgs);
    else if (g == 2)
      submit_prefill<2, kRingSlots, float, Ckpt, false, InitFlags>(
          queue, a, wgs);
    else
      submit_prefill<1, kRingSlots, float, Ckpt, false, InitFlags>(
          queue, a, wgs);
  }
}

/* instances_fit<true> and submit_instance<true>, defined in
 * gdn_prefill_single_launch_checkpoint_xe3.cpp, the one translation unit that
 * compiles the fp32-row checkpoint instances. IGC compiles a translation
 * unit's kernels as one module, and in a module with the checkpoint instances,
 * the bf16 instances without checkpoints compile to different code. */
void checkpoint_instances_fit(sycl::queue &queue, const sycl::device &dev,
                              bool (&fits)[3][2]);
void submit_checkpoint_instance(sycl::queue &queue, PrefillArguments const &a,
                                int wgs);

/* instance_fits and submit_prefill for the Bf16Rows instance (G = 2), defined
 * in gdn_prefill_single_launch_bf16_rows_xe3.cpp for the same reason: beside
 * it, the bf16-state checkpoint instance compiles to different code. */
bool bf16_rows_instance_fits(sycl::queue &queue, const sycl::device &dev);
void submit_bf16_rows_instance(sycl::queue &queue, PrefillArguments const &a,
                               int wgs);

/* The G = 3 kL1 instances without checkpoints (prefill_l1_reads), as
 * fits[bf16 state], and their submit, defined in
 * gdn_prefill_single_launch_l1_xe3.cpp for the same reason: the default
 * instances keep their module. */
void l1_instances_fit(sycl::queue &queue, const sycl::device &dev,
                      bool (&fits)[2]);
void submit_l1_instance(sycl::queue &queue, PrefillArguments const &a, int wgs);

/* instances_fit<false, true> and submit_instance<false, true>: the instances
 * that read has_initial_state (PrefillArguments), defined in
 * gdn_prefill_single_launch_flags_xe3.cpp for the same reason. */
void flags_instances_fit(sycl::queue &queue, const sycl::device &dev,
                         bool (&fits)[3][2]);
void submit_flags_instance(sycl::queue &queue, PrefillArguments const &a,
                           int wgs);

} // namespace deepklox::gdn::single_launch::detail
