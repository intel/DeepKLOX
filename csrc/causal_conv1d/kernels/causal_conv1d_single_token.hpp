/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
/*
  Prefill forward for a batch of single-token sequences (total_tokens ==
  batch_size), width 4, bf16 x and bf16 state, one x segment and up to
  kMaxSegments y segments (q, k, v of the GDN conv), any state pool the forward
  accepts. causal_conv1d_fwd picks it on the host from those facts alone;
  everything else runs the general kernel. causal_conv1d_update runs the same
  kernel (kUpdate) for a large enough batch; see single_token_fits.

  One sub-group = one 32-channel block x kSeqPerSg sequences. A block2D d32 row
  of 32 bf16 channels is one GRF per sub-group (lane l holds channels 2l and
  2l + 1), so every bf16 op on a row is one exec-32 instruction.

  total_tokens == batch_size does not mean every length is 1: num_tokens is
  only an upper bound on query_start_loc[batch], so a sequence may be empty
  and another longer. Each sub-group reads its sequences' offsets first:
    - Every sequence b at row b with length 1 (the common case): x, y and the
      weights move in one block2D message each, the state in one per sequence,
      and the conv runs in one inline vISA block: mads on the packed bf16 rows
      into an fp32 accumulator, SiLU as x * sigm(x) with the native fp32
      sigmoid, and one rounding to bf16 at the output. Outputs match the
      general kernel to bf16 rounding (a different SiLU evaluation).
    - Otherwise: the sub-group computes its own token rows in fp32 (the
      general kernel's math), whatever sequences hold them. Correct for any
      lengths, made for rare batches.
  Both paths follow the forward contract: an empty sequence touches nothing;
  a pad slot, or with a pool a slot outside it, writes zero rows and no state;
  a sequence with out-of-range offsets (start < 0, end < start or
  start > total_tokens) writes no rows and no state; rows from
  query_start_loc[batch] to total_tokens are written as zeros. A sequence cut
  off by total_tokens leaves its state as it was.

  kUpdate follows the causal_conv1d_update contract instead: sequence b is
  token row b (query_start_loc is not read), every live slot's history is read
  (kLoadAllStore), a pad slot writes neither output nor state, and a slot
  outside the pool writes a zero row and no state.
*/
#pragma once

#include <cstdint>
#include <type_traits>
#include <sycl/sycl.hpp>
#include <cute/arch/copy_xe_2d.hpp>
#include "register_policy.h"
#include "sycl_launch.h"

namespace deepklox::causal_conv1d::detail {

/// Conv width the single-token kernel is built for.
constexpr int kSingleTokenWidth = 4;
/// Sequences per sub-group: x and y move as one 8-row block2D message.
constexpr int kSingleTokenSeqPerSg = 8;
/// Registers per thread for the single-token kernel.
constexpr int kSingleTokenGrf = 128;
/// Minimum batch at which GDN plain decode switches to the shared update path.
constexpr int kSingleTokenUpdateMinBatch = 16;

/// State traffic of the single-token kernel, known on the host before launch.
///   kNone          no conv_states pool: no state message.
///   kStore         pool, every sequence fresh (has_initial_state null and
///                  has_initial_state_default false): the history is zeros in
///                  registers, only the new state is stored.
///   kLoadStore     pool and a per-sequence has_initial_state: load and store.
///   kLoadAllStore  pool, has_initial_state null and has_initial_state_default
///                  true: every live slot's history is loaded, then stored.
enum class SingleTokenState { kNone, kStore, kLoadStore, kLoadAllStore };

/// Whether the state of a mode is read on the device (kLoadStore reads the
/// per-sequence flag, kLoadAllStore reads every slot).
constexpr bool loads_state(SingleTokenState st) {
  return st == SingleTokenState::kLoadStore || st == SingleTokenState::kLoadAllStore;
}

/// One block2D d32 row of 32 packed bf16 channels, per lane.
using PackedRow = uint32_t;

template <int kRows>
using PackedRows = PackedRow __attribute__((ext_vector_type(kRows)));

/// Block2D payload over a [height, width_bytes] surface, block = 16 dwords x rows.
CUTE_DEVICE int* make_row_payload(void const* base, int width_bytes, int height, int pitch_bytes,
                                  int x_dw, int y, int rows) {
#ifdef __SYCL_DEVICE_ONLY__
  return __builtin_IB_subgroup_createBlock2DAddressPayload(
      reinterpret_cast<long>(base), width_bytes - 1, height - 1, pitch_bytes - 1, x_dw, y,
      kSubGroupSize, rows, 1);
#else
  return nullptr;
#endif
}

template <int kRows, cute::XeLoadCachePolicy Policy = cute::XeLoadCachePolicy::kDefault>
CUTE_DEVICE void load_rows(int* payload, PackedRow* dst) {
  cute::XE_LOAD_2D<32, kRows, kSubGroupSize, kSubGroupSize, Policy>::copy(payload, dst);
}
template <int kRows, cute::XeStoreCachePolicy Policy = cute::XeStoreCachePolicy::kDefault>
CUTE_DEVICE void store_rows(int* payload, PackedRow const* src) {
  cute::XE_STORE_2D<32, kRows, kSubGroupSize, Policy>::copy(payload, src);
}

/* All kSingleTokenSeqPerSg sequences of a sub-group in one vISA block, so the
 * compiler never copies a window row. Per sequence i, with WIN rows 4i .. 4i+3:
 *   Q.base = ADR[i]; Q.y = LDY[i]; load 3 state rows into WIN 4i ..
 *                                                      (kLoadStore; Y < 0: zeros)
 *   WIN 4i .. 4i+2 = 0                                 (kStore, kNone)
 *   WIN 4i+3 = x[i]
 *   acc = sum_j w[j] * WIN[4i+j] + bias                (mul, 3 mads, add; bf16 in,
 *                                                       fp32 acc, bias last)
 *   Q.base = ADR[i]; Q.y = STY[i]; store WIN 4i+1 .. 4i+3
 *                                                      (kLoadStore, kStore; Y < 0: dropped)
 *   acc = acc * sigm(acc)                              (SiLU only)
 *   y[i] = bf16(acc)
 * Q is a private copy of the state payload, a kTaps-row surface: only its base
 * (sequence i's slot) and Y dwords change. kLoadAllStore runs the kLoadStore
 * block (the flag only sets LDY). Every declaration a send reads its payload
 * from is GRF-aligned. */
#define C1D_STR(x) #x
#define C1D_XSTR(x) C1D_STR(x)
#define C1D_REP_1(M) M(0)
#define C1D_REP_2(M) M(0) M(1)
#define C1D_REP_4(M) M(0) M(1) M(2) M(3)
#define C1D_REP_8(M) M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7)
#define C1D_ROW(i, k) C1D_XSTR(i * 4 + k)
#define C1D_ACC(i) C1D_XSTR(i * 2)
#define C1D_DECL(i)                                                                     \
  ".decl S" #i " v_type=G type=ud num_elts=48 alias=<WIN," C1D_XSTR(i * 256) ">\n"     \
  ".decl R" #i " v_type=G type=ud num_elts=48 alias=<WIN," C1D_XSTR(i * 256 + 64) ">\n"
#define C1D_LOAD(i)                                                                     \
  "mov (M1_NM, 1) QB(0,0)<1> ADR(0," #i ")<0;1,0>\n"                                    \
  "mov (M1_NM, 1) Q(0,6)<1> LDY(0," #i ")<0;1,0>\n"                                     \
  "lsc_load_block2d.ugm.st.ca.uc (M1, 1) S" #i ":d32.1x16x3nn flat[Q+(0,0)]\n"
#define C1D_ZERO(i)                                                                     \
  "mov (M1_NM, 16) WIN(" C1D_ROW(i, 0) ",0)<1> 0x0:ud\n"                                 \
  "mov (M1_NM, 16) WIN(" C1D_ROW(i, 1) ",0)<1> 0x0:ud\n"                                 \
  "mov (M1_NM, 16) WIN(" C1D_ROW(i, 2) ",0)<1> 0x0:ud\n"
#define C1D_CONV(i)                                                                     \
  "mov (M1_NM, 16) WIN(" C1D_ROW(i, 3) ",0)<1> X(" #i ",0)<1;1,0>\n"                   \
  "mul (M1_NM, 32) AF(" C1D_ACC(i) ",0)<1> WB(0,0)<1;1,0> WINB(" C1D_ROW(i, 0) ",0)<1;1,0>\n" \
  "mad (M1_NM, 32) AF(" C1D_ACC(i) ",0)<1> WB(1,0)<1;1,0> WINB(" C1D_ROW(i, 1) ",0)<1;1,0> AF(" C1D_ACC(i) ",0)<1;1,0>\n" \
  "mad (M1_NM, 32) AF(" C1D_ACC(i) ",0)<1> WB(2,0)<1;1,0> WINB(" C1D_ROW(i, 2) ",0)<1;1,0> AF(" C1D_ACC(i) ",0)<1;1,0>\n" \
  "mad (M1_NM, 32) AF(" C1D_ACC(i) ",0)<1> WB(3,0)<1;1,0> WINB(" C1D_ROW(i, 3) ",0)<1;1,0> AF(" C1D_ACC(i) ",0)<1;1,0>\n" \
  "add (M1_NM, 32) AF(" C1D_ACC(i) ",0)<1> AF(" C1D_ACC(i) ",0)<1;1,0> BB(0,0)<1;1,0>\n"
#define C1D_STORE(i)                                                                    \
  "mov (M1_NM, 1) QB(0,0)<1> ADR(0," #i ")<0;1,0>\n"                                    \
  "mov (M1_NM, 1) Q(0,6)<1> STY(0," #i ")<0;1,0>\n"                                     \
  "lsc_store_block2d.ugm.uc.wb.uc (M1, 1) flat[Q+(0,0)] R" #i ":d32.16x3nn\n"
#define C1D_SILU(i)                                                                     \
  "sigm (M1_NM, 32) U(0,0)<1> AF(" C1D_ACC(i) ",0)<1;1,0>\n"                            \
  "mul (M1_NM, 32) AF(" C1D_ACC(i) ",0)<1> AF(" C1D_ACC(i) ",0)<1;1,0> U(0,0)<1;1,0>\n"
#define C1D_OUT(i) "mov (M1_NM, 32) A(" #i ",0)<1> AF(" C1D_ACC(i) ",0)<1;1,0>\n"
#define C1D_HEAD(WIN_E, WINB_E, A_E, X_E)                                               \
  ".decl WIN  v_type=G type=ud num_elts=" #WIN_E " align=GRF\n"                         \
  ".decl WINB v_type=G type=bf num_elts=" #WINB_E " alias=<WIN,0>\n"                    \
  ".decl A  v_type=G type=bf num_elts=" #A_E " alias=<%0,0>\n"                          \
  ".decl AF v_type=G type=f num_elts=" #A_E " align=GRF\n"                              \
  ".decl X  v_type=G type=ud num_elts=" #X_E " alias=<%1,0>\n"                          \
  ".decl WB v_type=G type=bf num_elts=128 alias=<%2,0>\n"                               \
  ".decl BB v_type=G type=bf num_elts=32  alias=<%3,0>\n"                               \
  ".decl LDY v_type=G type=d num_elts=16 alias=<%4,0>\n"                                \
  ".decl STY v_type=G type=d num_elts=16 alias=<%5,0>\n"                                \
  ".decl P  v_type=G type=d num_elts=8 alias=<%6,0>\n"                                  \
  ".decl Q  v_type=G type=d num_elts=8 align=GRF\n"                                     \
  ".decl QB v_type=G type=uq num_elts=1 alias=<Q,0>\n"                                  \
  ".decl ADR v_type=G type=uq num_elts=16 alias=<%7,0>\n"                               \
  ".decl U  v_type=G type=f num_elts=32 align=GRF\n"                                    \
  "mov (M1_NM, 8) Q(0,0)<1> P(0,0)<1;1,0>\n"
#define C1D_PRE_kLoadStore(N) C1D_REP_##N(C1D_DECL) C1D_REP_##N(C1D_LOAD)
#define C1D_PRE_kStore(N) C1D_REP_##N(C1D_DECL) C1D_REP_##N(C1D_ZERO)
#define C1D_PRE_kNone(N) C1D_REP_##N(C1D_ZERO)
#define C1D_POST_kLoadStore(N) C1D_REP_##N(C1D_STORE)
#define C1D_POST_kStore(N) C1D_REP_##N(C1D_STORE)
#define C1D_POST_kNone(N)
#define C1D_OPERANDS \
  : "=rw"(y) : "rw"(x), "rw"(w), "rw"(bias), "rw"(ld_y), "rw"(st_y), "rw.u"(state_payload), \
    "rw"(state_addr)
#define C1D_ASM_N(St, N, WIN_E, WINB_E, A_E, X_E)                                       \
  if constexpr (Silu)                                                                   \
    asm volatile("{\n" C1D_HEAD(WIN_E, WINB_E, A_E, X_E) C1D_PRE_##St(N)                \
                 C1D_REP_##N(C1D_CONV) C1D_POST_##St(N) C1D_REP_##N(C1D_SILU)           \
                 C1D_REP_##N(C1D_OUT) "}\n" C1D_OPERANDS);                              \
  else                                                                                  \
    asm volatile("{\n" C1D_HEAD(WIN_E, WINB_E, A_E, X_E) C1D_PRE_##St(N)                \
                 C1D_REP_##N(C1D_CONV) C1D_POST_##St(N) C1D_REP_##N(C1D_OUT) "}\n"      \
                 C1D_OPERANDS);
#define C1D_ASM(St)                                                                     \
  if constexpr (kN == 1) { C1D_ASM_N(St, 1, 64, 128, 32, 16) }                          \
  else if constexpr (kN == 2) { C1D_ASM_N(St, 2, 128, 256, 64, 32) }                    \
  else if constexpr (kN == 4) { C1D_ASM_N(St, 4, 256, 512, 128, 64) }                   \
  else { C1D_ASM_N(St, 8, 512, 1024, 256, 128) }

/// The conv (fp32 accumulator), activation and state roll of all sequences of a
/// sub-group. Lane i's state_addr is sequence i's slot (the surface base),
/// ld_y / st_y its first state row there (0, or < 0: none).
template <SingleTokenState St, bool Silu, int kN>
CUTE_DEVICE PackedRows<kN> convolve_single_tokens(
    PackedRows<kN> const& x, PackedRows<kSingleTokenWidth> const& w,
    PackedRow bias, int ld_y, int st_y, int* state_payload, uint64_t state_addr) {
  static_assert((kN == 1 || kN == 2 || kN == 4 || kN == 8) && kSingleTokenWidth == 4,
                "the vISA block is written for 1/2/4/8 sequences of width 4");
  PackedRows<kN> y;
#ifdef __SYCL_DEVICE_ONLY__
  if constexpr (loads_state(St)) {
    C1D_ASM(kLoadStore)
  } else if constexpr (St == SingleTokenState::kStore) {
    C1D_ASM(kStore)
  } else {
    C1D_ASM(kNone)
  }
#endif
  return y;
}

#undef C1D_ASM
#undef C1D_ASM_N
#undef C1D_OPERANDS
#undef C1D_POST_kNone
#undef C1D_POST_kStore
#undef C1D_POST_kLoadStore
#undef C1D_PRE_kNone
#undef C1D_PRE_kStore
#undef C1D_PRE_kLoadStore
#undef C1D_HEAD
#undef C1D_OUT
#undef C1D_SILU
#undef C1D_STORE
#undef C1D_CONV
#undef C1D_ZERO
#undef C1D_LOAD
#undef C1D_DECL
#undef C1D_ACC
#undef C1D_ROW
#undef C1D_REP_8
#undef C1D_REP_4
#undef C1D_REP_2
#undef C1D_REP_1
#undef C1D_XSTR
#undef C1D_STR

/// Bits of one bf16 in a packed pair.
constexpr int kBf16Bits = 16;

CUTE_DEVICE float packed_lo(PackedRow r) {
  return float(cutlass::bfloat16_t::bitcast(uint16_t(r)));
}
CUTE_DEVICE float packed_hi(PackedRow r) {
  return float(cutlass::bfloat16_t::bitcast(uint16_t(r >> kBf16Bits)));
}
CUTE_DEVICE PackedRow pack_bf16(float lo, float hi) {
  return PackedRow(cutlass::bfloat16_t(lo).raw()) |
         (PackedRow(cutlass::bfloat16_t(hi).raw()) << kBf16Bits);
}

/// Channels ch and ch + 1 of a row, as one packed pair.
template <class T>
CUTE_DEVICE auto& packed_pair(T* row, int ch) {
  using Pair = std::conditional_t<std::is_const_v<T>, PackedRow const, PackedRow>;
  return *reinterpret_cast<Pair*>(row + ch);
}

/// The sequence that holds token row r < query_start_loc[batch]: the last s
/// with query_start_loc[s] <= r (an empty sequence holds no row).
CUTE_DEVICE int sequence_of_row(int const* query_start_loc, int batch, int r) {
  int lo = 0, hi = batch - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) / 2;
    if (query_start_loc[mid] <= r) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

/// One output channel pair in fp32: sum_j w[j] * win[j] + w[kTaps] * xr + bias,
/// the bias added last as in the general kernel.
template <bool Silu>
CUTE_DEVICE PackedRow convolve_pair(PackedRows<kSingleTokenWidth> const& w, PackedRow bias,
                                    PackedRow const* win, PackedRow xr) {
  constexpr int kTaps = kSingleTokenWidth - 1;
  float lo = 0.f, hi = 0.f;
  for (int j = 0; j < kTaps; ++j) {
    lo += packed_lo(w[j]) * packed_lo(win[j]);
    hi += packed_hi(w[j]) * packed_hi(win[j]);
  }
  lo += packed_lo(w[kTaps]) * packed_lo(xr);
  hi += packed_hi(w[kTaps]) * packed_hi(xr);
  lo += packed_lo(bias);
  hi += packed_hi(bias);
  if constexpr (Silu) {
    lo = silu(lo);
    hi = silu(hi);
  }
  return pack_bf16(lo, hi);
}

/// The path of a sub-group whose sequences are not all single tokens at their
/// own rows: it computes its own kSingleTokenSeqPerSg token rows instead, in
/// fp32, whatever sequences hold them. A row at position kTaps or later reads
/// only x. The row holding a sequence's first token also computes that
/// sequence's first kTaps positions (their rows may belong to the next
/// sub-group) and writes its state, so a state is read and written by one
/// thread only. Lane l owns channels ch and ch + 1 (ych and ych + 1 of its y
/// segment sy) and moves them with plain loads and stores. Rows at or past
/// total_tokens are neither read nor written; a sequence that does not end by
/// total_tokens keeps its state. Rows [query_start_loc[batch], total_tokens)
/// are written as zeros.
template <SingleTokenState St, bool Silu, class T>
CUTE_DEVICE void convolve_rows(CausalConv1dFwdArguments<T, T> const& p,
                               PackedRows<kSingleTokenWidth> const& w, PackedRow bias, int ch,
                               Segment<T> const& sy, int ych, int b0, sycl::sub_group const& sg,
                               int lane) {
  constexpr int kTaps = kSingleTokenWidth - 1;
  constexpr int kN = kSingleTokenSeqPerSg;
  constexpr bool kHasPool = St != SingleTokenState::kNone;
  auto const& sx = p.x.seg[0];
  auto x_row = [&](int t) { return packed_pair(sx.ptr + size_t(t) * sx.row_elems, ch); };
  auto y_row = [&](int t) -> PackedRow& {
    return packed_pair(sy.ptr + size_t(t) * sy.row_elems, ych);
  };

  /* ---- lane i looks up the sequence that holds row b0 + i ---- */
  const int r = b0 + lane;
  const int last_end = p.query_start_loc[p.batch_size];
  const int rows = sycl::min(last_end, p.total_tokens);
  /* Rows past the last sequence are zeros (none if its end is negative, which
   * is out of range). */
  const int pad_start = last_end >= 0 ? rows : p.total_tokens;
  const int held = lane < kN && r < rows;
  const int s = held ? sequence_of_row(p.query_start_loc, p.batch_size, r) : 0;
  const int start = p.query_start_loc[s];
  const int end = p.query_start_loc[s + 1];
  /* A sequence with out-of-range offsets writes no rows and no state. */
  const int in_range = start >= 0 && end >= start && start <= p.total_tokens;
  const int slot = p.cache_indices ? p.cache_indices[s] : s;
  const int init = St == SingleTokenState::kLoadAllStore ||
                   (St == SingleTokenState::kLoadStore && p.has_initial_state[s]);

  /* ---- x rows b0 - kTaps .. b0 + kN - 1, each loaded once ---- */
  PackedRow xs[kTaps + kN];
#pragma unroll
  for (int k = 0; k < kTaps + kN; ++k) {
    const int t = b0 - kTaps + k;
    xs[k] = t >= 0 && t < p.total_tokens ? x_row(t) : PackedRow(0);
  }

#pragma unroll
  for (int i = 0; i < kN; ++i) {
    const int t = b0 + i;
    if (!sycl::select_from_group(sg, held, i)) {  // rows past the last sequence
      if (t >= pad_start && t < p.total_tokens) y_row(t) = PackedRow(0);
      continue;
    }
    if (!sycl::select_from_group(sg, in_range, i)) continue;
    const int s_start = sycl::select_from_group(sg, start, i);
    const int s_len = sycl::select_from_group(sg, end, i) - s_start;
    const int s_slot = sycl::select_from_group(sg, slot, i);
    // A pad sequence, or one on a slot outside the pool, writes zero rows, no state.
    const bool live = s_slot != p.pad_slot_id && (!kHasPool || p.conv_states.holds_slot(s_slot));
    const int pos = t - s_start;
    if (pos >= kTaps) {
      y_row(t) = live ? convolve_pair<Silu>(w, bias, &xs[i], xs[i + kTaps]) : PackedRow(0);
    } else if (pos == 0) {
      PackedRow win[kTaps] = {};
      T* state = nullptr;
      if constexpr (St != SingleTokenState::kNone) {
        if (live) {
          state = p.conv_states.ptr + size_t(s_slot) * p.conv_states.stride_slot;
          if (sycl::select_from_group(sg, init, i)) {
            for (int j = 0; j < kTaps; ++j)
              win[j] = packed_pair(state + size_t(j) * p.conv_states.stride_tap, ch);
          }
        }
      }
      const int head = sycl::min(sycl::min(s_len, kTaps), rows - t);
      for (int q = 0; q < head; ++q) {
        const PackedRow xr = x_row(t + q);
        y_row(t + q) = live ? convolve_pair<Silu>(w, bias, win, xr) : PackedRow(0);
        for (int j = 0; j + 1 < kTaps; ++j) win[j] = win[j + 1];
        win[kTaps - 1] = xr;
      }
      if (state != nullptr && s_start + s_len <= p.total_tokens) {
        if (s_len > kTaps)
          for (int j = 0; j < kTaps; ++j) win[j] = x_row(s_start + s_len - kTaps + j);
        for (int j = 0; j < kTaps; ++j)
          packed_pair(state + size_t(j) * p.conv_states.stride_tap, ch) = win[j];
      }
    }
    // 0 < pos < kTaps: written with its sequence's first row.
  }
}

/// Gates: work-groups from conv_groups on (whole outer rows) run the gate copy.
template <SingleTokenState St, bool Silu, bool kSegmentedY, bool kUpdate, bool Gates, int kN,
          class T>
CUTE_DEVICE void causal_conv1d_fwd_single_token_kernel(sycl::nd_item<2> const& item,
                                                       CausalConv1dFwdArguments<T, T> const& p,
                                                       int sg_per_wg, GateCopy<T> const& gates,
                                                       int64_t conv_groups) {
  static_assert(std::is_same_v<T, cutlass::bfloat16_t>, "bf16 activation and state only");
  static_assert(!kUpdate || St == SingleTokenState::kLoadAllStore,
                "an update reads every live slot's history");
  static_assert(!Gates || !kUpdate, "an update copies no gates");
  constexpr int kW = kSingleTokenWidth;
  constexpr int kTaps = kW - 1;
  static_assert(kN <= kSubGroupSize, "one lane per sequence");
  constexpr bool kState = St != SingleTokenState::kNone;

  sycl::sub_group sg = item.get_sub_group();
  const int lid = static_cast<int>(item.get_local_id(1));
  if constexpr (Gates) {
    const int64_t linear = int64_t(item.get_group(0)) * int64_t(item.get_group_range(1)) +
                           int64_t(item.get_group(1));
    if (linear >= conv_groups) {
      copy_gates(gates, p.total_tokens, linear - conv_groups,
                 static_cast<int>(item.get_local_range(1)), lid);
      return;
    }
  }
  const int lane = lid % kSubGroupSize;
  const int blk = static_cast<int>(item.get_group(1)) * sg_per_wg + lid / kSubGroupSize;
  if (blk >= p.dim / kChanPerBlock) return;
  const int b0 = static_cast<int>(item.get_group(0)) * kN;
  const int x_dw = blk * kSubGroupSize;  // block column in dwords
  constexpr int kChanPerDword = kChanPerBlock / kSubGroupSize;
  const int ch = blk * kChanPerBlock + lane * kChanPerDword;  // lane pair
  /* The y segment holding this block (a block never straddles two). */
  int ycol = 0;
  const Segment<T> sy = pick_segment<kSegmentedY>(p.y, blk * kChanPerBlock, ycol);

  /* ---- lane i looks up sequence b0 + i (clamped, so every lane loads) ---- */
  const int b = b0 + lane;
  const bool valid = lane < kN && b < p.batch_size;
  const int bc = sycl::min(b, p.batch_size - 1);
  const int seq_start = kUpdate ? bc : p.query_start_loc[bc];
  const int seq_len = !valid ? 0 : kUpdate ? 1 : p.query_start_loc[bc + 1] - seq_start;
  const int slot = p.cache_indices ? p.cache_indices[bc] : bc;
  /* A pad slot, or with a pool a slot outside it, writes a zero row, no state. */
  const bool caller_live = slot != p.pad_slot_id;
  const bool live = caller_live && (!kState || p.conv_states.holds_slot(slot));
  const bool init = St == SingleTokenState::kLoadAllStore ||
                    (St == SingleTokenState::kLoadStore && p.has_initial_state[bc]);
  /* Sequence b at row b with one token. Rows past the batch are past
   * total_tokens: the y store clips them. */
  [[maybe_unused]] const bool in_place = !valid || (seq_start == b && seq_len == 1);

  /* ---- weights and bias: one message each ---- */
  const int row_bytes = p.dim * int(sizeof(T));
  PackedRows<kW> w;
  PackedRow bias = 0;
  load_rows<kW>(make_row_payload(p.weight_tap_major, row_bytes, kW, row_bytes, x_dw, 0, kW),
                reinterpret_cast<PackedRow*>(&w));
  if (p.bias != nullptr)
    load_rows<1>(make_row_payload(p.bias, row_bytes, 1, row_bytes, x_dw, 0, 1), &bias);

  if constexpr (!kUpdate) {
    if (!sycl::all_of_group(sg, in_place)) {
      convolve_rows<St, Silu>(p, w, bias, ch, sy, ycol + lane * kChanPerDword, b0, sg, lane);
      return;
    }
  }

  /* ---- x: one kN-row message ---- */
  auto const& sx = p.x.seg[0];
  PackedRows<kN> x;
  load_rows<kN, cute::XeLoadCachePolicy::kST_CA_UC>(
      make_row_payload(sx.ptr, sx.chan_count * int(sizeof(T)), p.total_tokens,
                       sx.row_elems * int(sizeof(T)), x_dw, b0, kN),
      reinterpret_cast<PackedRow*>(&x));

  /* ---- state: each sequence's slot is its own kTaps-row surface (tap j is
   * row j), so any slot pitch works. Y < 0 puts the block above the surface:
   * a load reads zeros (no history), a store is dropped (pad slot). Without a
   * pool the payload only has to be well-formed; it is never sent. ---- */
  const int st_pitch = kState ? p.conv_states.stride_tap * int(sizeof(T)) : row_bytes;
  T const* st_base = kState ? p.conv_states.ptr : p.weight_tap_major;
  const bool owns_state = kState && valid && live;  // lanes past the batch: no rows
  const uint64_t st_addr =
      reinterpret_cast<uint64_t>(owns_state ? st_base + size_t(slot) * p.conv_states.stride_slot
                                            : st_base);
  const int ld_y = (owns_state && init) ? 0 : -kTaps;
  const int st_y = owns_state ? 0 : -kTaps;
  int* state_payload = make_row_payload(st_base, row_bytes, kTaps, st_pitch, x_dw, 0, kTaps);

  PackedRows<kN> y =
      convolve_single_tokens<St, Silu, kN>(x, w, bias, ld_y, st_y, state_payload, st_addr);

  /* ---- y: one kN-row message into the block's segment; rows past the batch
   * are clipped. A sequence that is not live writes a zero row, except that
   * under kUpdate a pad slot writes no row (a sub-group with a pad then stores
   * its other rows one by one). ---- */
  auto y_payload = [&](int row, int rows) {
    return make_row_payload(sy.ptr, sy.chan_count * int(sizeof(T)), p.total_tokens,
                            sy.row_elems * int(sizeof(T)), ycol / kChanPerDword, row, rows);
  };
  uint32_t zero_rows = 0;
  sycl::ext::oneapi::group_ballot(sg, valid && !live).extract_bits(zero_rows);
  if (zero_rows != 0) {
    cute::for_each(cute::make_seq<kN>{}, [&](auto r) {
      if (zero_rows & (1u << int(r))) y[int(r)] = 0;
    });
    if constexpr (kUpdate) {
      uint32_t pad_rows = 0;
      sycl::ext::oneapi::group_ballot(sg, valid && !caller_live).extract_bits(pad_rows);
      if (pad_rows != 0) {
        cute::for_each(cute::make_seq<kN>{}, [&](auto r) {
          if (!(pad_rows & (1u << int(r)))) {
            const PackedRow row = y[int(r)];
            store_rows<1>(y_payload(b0 + int(r), 1), &row);
          }
        });
        return;
      }
    }
  }
  store_rows<kN, cute::XeStoreCachePolicy::kUC_WB_UC>(
      y_payload(b0, kN), reinterpret_cast<PackedRow const*>(&y));
}

template <SingleTokenState St, bool Silu, bool kSegmentedY, bool kUpdate, int kN, class T>
struct CausalConv1dFwdSingleTokenKernel {
  CausalConv1dFwdArguments<T, T> args;
  int sg_per_wg;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    namespace syclex = sycl::ext::oneapi::experimental;
    return syclex::properties{syclex::sub_group_size<kSubGroupSize>,
                              DEEPKLOX_GRF_PROP(kSingleTokenGrf)};
  }
  void operator()(sycl::nd_item<2> item) const {
    causal_conv1d_fwd_single_token_kernel<St, Silu, kSegmentedY, kUpdate, false, kN, T>(
        item, args, sg_per_wg, GateCopy<T>{}, 0);
  }
};

template <SingleTokenState St, bool Silu, bool kSegmentedY, int kN, class T>
struct CausalConv1dFwdSingleTokenGatesKernel {
  CausalConv1dFwdArguments<T, T> args;
  int sg_per_wg;
  GateCopy<T> gates;
  int64_t conv_groups;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    namespace syclex = sycl::ext::oneapi::experimental;
    return syclex::properties{syclex::sub_group_size<kSubGroupSize>,
                              DEEPKLOX_GRF_PROP(kSingleTokenGrf)};
  }
  void operator()(sycl::nd_item<2> item) const {
    causal_conv1d_fwd_single_token_kernel<St, Silu, kSegmentedY, false, true, kN, T>(
        item, args, sg_per_wg, gates, conv_groups);
  }
};

template <SingleTokenState St, bool Silu, bool kSegmentedY, bool kUpdate, bool Gates, int kN,
          class T>
void launch_fwd_single_token_kernel(sycl::queue& queue, CausalConv1dFwdArguments<T, T> const& args,
                                    GateCopy<T> const& gates) {
  const int blocks = args.dim / kChanPerBlock;
  const int sg_per_wg = blocks < kMaxSgPerWg ? blocks : kMaxSgPerWg;
  const sycl::range<2> local(1, static_cast<size_t>(sg_per_wg * kSubGroupSize));
  const sycl::range<2> groups((args.batch_size + kN - 1) / kN,
                              (blocks + sg_per_wg - 1) / sg_per_wg);
  if constexpr (Gates) {
    // Whole outer rows appended for the copy.
    const sycl::range<2> grid(
        groups[0] + gate_copy_rows(gates, args.total_tokens, int(local[1]), groups[1]), groups[1]);
    using Kernel = CausalConv1dFwdSingleTokenGatesKernel<St, Silu, kSegmentedY, kN, T>;
    deepklox::nd_launch<Kernel>(
        queue, sycl::nd_range<2>{grid * local, local},
        Kernel{args, sg_per_wg, gates, int64_t(groups[0]) * int64_t(groups[1])});
  } else {
    using Kernel = CausalConv1dFwdSingleTokenKernel<St, Silu, kSegmentedY, kUpdate, kN, T>;
    deepklox::nd_launch<Kernel>(queue, sycl::nd_range<2>{groups * local, local},
                                Kernel{args, sg_per_wg});
  }
}

/// The single-token kernel is built for bf16 x and bf16 state only.
template <class T, class TS>
constexpr bool kSingleTokenTypes = std::is_same_v<T, cutlass::bfloat16_t> && std::is_same_v<TS, T>;

/// True when the batch can take the single-token kernel: every fact it needs
/// is known on the host (the per-sequence lengths are checked on the device).
template <class T, class TS>
bool single_token_fits(CausalConv1dFwdArguments<T, TS> const& a) {
  if constexpr (!kSingleTokenTypes<T, TS>) {
    return false;
  } else {
    return a.width == kSingleTokenWidth && a.total_tokens == a.batch_size && a.x.count == 1;
  }
}

/// True when an update can take the single-token kernel (kUpdate).
template <class T, class TS>
bool single_token_fits(CausalConv1dUpdateArguments<T, TS> const& a) {
  if constexpr (!kSingleTokenTypes<T, TS>) {
    return false;
  } else {
    return a.width == kSingleTokenWidth && a.x.count == 1;
  }
}

/// One state mode of the single-token kernel, over activation and y segments.
template <SingleTokenState St, bool kUpdate, bool Gates, int kN, class T>
void launch_single_token_state(sycl::queue& queue, CausalConv1dFwdArguments<T, T> const& a,
                               GateCopy<T> const& gates) {
  auto go = [&](auto silu_tag, auto segmented_tag) {
    launch_fwd_single_token_kernel<St, decltype(silu_tag)::value, decltype(segmented_tag)::value,
                                   kUpdate, Gates, kN>(queue, a, gates);
  };
  auto go_silu = [&](auto segmented_tag) {
    if (act_is_silu(a.activation)) go(std::true_type{}, segmented_tag);
    else go(std::false_type{}, segmented_tag);
  };
  if (a.y.count > 1) go_silu(std::true_type{});
  else go_silu(std::false_type{});
}

/// Launches the single-token kernel; the caller checked single_token_fits.
/// Other types compile to nothing (single_token_fits is false for them).
template <bool Gates, class T, class TS>
void launch_fwd_single_token(sycl::queue& queue, CausalConv1dFwdArguments<T, TS> const& a,
                             GateCopy<T> const& gates) {
  if constexpr (kSingleTokenTypes<T, TS>) {
    using S = SingleTokenState;
    const S st = a.conv_states.ptr == nullptr       ? S::kNone
                 : a.has_initial_state != nullptr ? S::kLoadStore
                 : a.has_initial_state_default    ? S::kLoadAllStore
                                                  : S::kStore;
    switch (st) {
      case S::kNone:
        launch_single_token_state<S::kNone, false, Gates, kSingleTokenSeqPerSg>(queue, a, gates);
        break;
      case S::kStore:
        launch_single_token_state<S::kStore, false, Gates, kSingleTokenSeqPerSg>(queue, a, gates);
        break;
      case S::kLoadStore:
        launch_single_token_state<S::kLoadStore, false, Gates, kSingleTokenSeqPerSg>(queue, a, gates);
        break;
      case S::kLoadAllStore:
        launch_single_token_state<S::kLoadAllStore, false, Gates, kSingleTokenSeqPerSg>(queue, a, gates);
        break;
    }
  }
}

/// causal_conv1d_update on the single-token kernel; the caller checked
/// single_token_fits. Other types compile to nothing.
template <class T, class TS>
void launch_update_single_token(sycl::queue& queue, CausalConv1dUpdateArguments<T, TS> const& u) {
  if constexpr (kSingleTokenTypes<T, TS>) {
    CausalConv1dFwdArguments<T, T> a;
    a.batch_size = u.batch_size;
    a.total_tokens = u.batch_size;
    a.dim = u.dim;
    a.width = u.width;
    a.x = u.x;
    a.y = u.y;
    a.weight_tap_major = u.weight_tap_major;
    a.bias = u.bias;
    a.activation = u.activation;
    a.conv_states = u.conv_state;
    a.cache_indices = u.conv_state_indices;
    a.pad_slot_id = u.pad_slot_id;
    a.has_initial_state_default = true;
    const int blocks = u.dim / kChanPerBlock;
    const int b = u.batch_size;
    const GateCopy<T> no_gates{};
    // Choose sequences per sub-group to balance occupancy and weight reuse.
    if (b >= 8 && ((b + 7) / 8) * blocks >= 2048) {
      launch_single_token_state<SingleTokenState::kLoadAllStore, true, false, 8>(queue, a,
                                                                                 no_gates);
    } else if (b >= 4 && ((b + 3) / 4) * blocks >= 768) {
      launch_single_token_state<SingleTokenState::kLoadAllStore, true, false, 4>(queue, a,
                                                                                 no_gates);
    } else if (b >= 2 && ((b + 1) / 2) * blocks >= 768) {
      launch_single_token_state<SingleTokenState::kLoadAllStore, true, false, 2>(queue, a,
                                                                                 no_gates);
    } else {
      launch_single_token_state<SingleTokenState::kLoadAllStore, true, false, 1>(queue, a,
                                                                                 no_gates);
    }
  }
}

}  // namespace deepklox::causal_conv1d::detail
