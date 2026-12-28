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
 *  \brief Host interface of the single-launch GDN chunked prefill for Xe3P
 *  (xe35_single_launch_prefill_kernels.hpp): its arguments, the problems it
 *  covers, the rule that routes a problem to it, and its launcher.
 *
 *  One launch runs the whole prefill. A work-group of 32 sub-groups takes one
 *  unit, a (sequence, K head, group of G V heads), at a time and walks its
 *  64-token chunks in order, with the state of its G V heads on chip from the
 *  first chunk to the last. Every per-chunk matrix passes between its
 *  sub-groups through SLM, so only q, k, v, the gates, the states and the
 *  output touch global memory. Covered: head_k_dim = head_v_dim = 128, bf16
 *  q/k/v and output, an fp32 or a bf16 state (held in fp32 on chip either
 *  way), V/K head ratios 2, 3, 4 and 8,
 *  packed varlen batches, q/k L2 norm in the kernel or prenormalized, fused
 *  or precomputed token-major gates, an initial state or zeros, and fp32
 *  state checkpoints at chunk ends (separate kernel instances). */

#include <cstdint>
#include <limits>

#include <sycl/sycl.hpp>

namespace deepklox::gdn::single_launch {

inline constexpr int kHeadKDim = 128;
inline constexpr int kHeadVDim = 128;
/* Tokens per chunk: each unit walks its sequence in chunks of this height. */
inline constexpr int kChunkTokens = 64;
/* Every global store writes whole lines of this size, so the output and the
 * states must start on one and keep their rows a whole number of them apart;
 * the inputs start on one too. */
inline constexpr int kStoreLineBytes = 64;

/* Token t of sequence s is row cu[s] + t of every [T, ...] tensor; the gate
 * forms follow chunk_gated_delta_rule's (csrc/gdn/xe_3/gdn_prefill_xe3.h).
 * The sizes are 64-bit so that prefill_supported can check that they fit the
 * kernel's int indices. */
struct PrefillArguments {
  const void *q = nullptr; // [T, Hk, 128] bf16
  const void *k = nullptr; // [T, Hk, 128] bf16
  const void *v = nullptr; // [T, Hv, 128] bf16
  /* [T, Hv] fp32: the exp-space decay and the post-sigmoid beta, or, under
   * fused gating, the raw a and b. */
  const float *g = nullptr;
  const float *beta = nullptr;
  bool gates_precomputed = true;
  const float *A_log = nullptr;   // [Hv] fp32, fused gating only
  const float *dt_bias = nullptr; // [Hv] fp32, fused gating only
  float softplus_beta = 1.0f;
  float softplus_threshold = 20.0f;
  /* [N + 1] sequence starts, int32 or int64; both null: one sequence [0, T). */
  const int *query_start_loc = nullptr;
  const int64_t *query_start_loc_i64 = nullptr;
  int64_t batch_size = 0;   // N
  int64_t total_seqlen = 0; // T
  /* Routing only, never read by the kernel: the longest sequence's tokens
   * when the host knows them, 0 otherwise. */
  int64_t max_seqlen = 0;
  int64_t num_k_heads = 0;
  int64_t num_v_heads = 0;
  /* q/k taken as unit rows: scale multiplies the output (0: 1). Otherwise the
   * kernel normalizes them and folds scale into q's row factor (0:
   * 1/sqrt(128)). */
  bool qk_prenormalized = false;
  float scale = 0.0f;
  /* [N, Hv, 128 (V), 128 (K)], both pools fp32 or both bf16 (bf16_state),
   * sequences state_stride_0 elements apart in both. The kernel holds the
   * state in fp32 either way: a bf16 initial state widens exactly and a bf16
   * final state is rounded once, at its store. state_in null starts every
   * sequence from zeros; it may be state_out itself. Every slot of state_out
   * is written. */
  const void *state_in = nullptr;
  /* [N]: false starts sequence s from zeros instead of its state_in slot;
   * null: every sequence reads state_in. Not with checkpoints. */
  const bool *has_initial_state = nullptr;
  void *state_out = nullptr;
  bool bf16_state = false;
  int64_t state_stride_0 = 0;
  void *o = nullptr; // [T, Hv, 128] bf16, contiguous
  /* State checkpoints in FlashInfer's layout, [checkpoint_rows, Hv, 128,
   * 128] fp32 (bf16_checkpoint: bf16, with a bf16 state at a V/K ratio other
   * than 3) on a 64 B line: the state of sequence s after every
   * checkpoint_every of its tokens, the j-th at row checkpoint_cu_starts[s] +
   * j, for rows in [0, checkpoint_rows) below checkpoint_cu_starts[s + 1].
   * checkpoint_every is a multiple of 64; 0 stores none. */
  void *checkpoint_state = nullptr;
  bool bf16_checkpoint = false;
  const int64_t *checkpoint_cu_starts = nullptr; // [N + 1]
  int64_t checkpoint_rows = 0;
  int64_t checkpoint_every = 0;
  /* Xe-cores of the device: the grid has at most one work-group each. */
  int64_t xe_cores = 0;
};

/* The 24-bit fields of the 2D block messages: the height of the q/k views,
 * which span a whole sequence, and the row pitch of the output (rows of
 * Hv * 128 bf16). */
inline constexpr int64_t kMaxBlockRows = (int64_t(1) << 24) - 1;
inline constexpr int64_t kMaxBlockPitchBytes = (int64_t(1) << 24) - 1;

/* Whether the sizes fit the kernel's fields. It keeps tokens, sequence
 * starts, units and the gate index (token * Hv + head, 32-bit) in int, and
 * every other offset in 64 bits. T bounds every sequence's view height, since
 * the host does not read the sequence starts. */
inline bool prefill_sizes_fit(const PrefillArguments &a) {
  constexpr int64_t kIntMax = std::numeric_limits<int>::max();
  const int64_t hv = a.num_v_heads;
  return a.batch_size >= 1 && a.total_seqlen >= 1 && a.xe_cores >= 1 &&
         a.total_seqlen <= kIntMax && a.batch_size * hv <= kIntMax &&
         a.total_seqlen * hv <= kIntMax && a.total_seqlen <= kMaxBlockRows &&
         hv * kHeadVDim * int64_t(2) <= kMaxBlockPitchBytes;
}

/* V heads per work-group (G) for a V/K head ratio: three at ratio 3, two
 * otherwise (ratio 4 and 8 split each K head over ratio / 2 work-groups). */
inline constexpr int64_t heads_per_group(int64_t kv_ratio) {
  return kv_ratio == 3 ? 3 : 2;
}

/* The fill rule. Each unit runs its chunks in order on one Xe-core and
 * the grid has one work-group per Xe-core, so the launch lasts
 * ceil(units / Xe-cores) rounds of units, while the two-launch path's time
 * grows with the units themselves. Two thresholds:
 *   kMinUnitsPerXeCore  with fewer units than Xe-cores the rest of the device
 *                       idles for the whole prefill (a single long sequence,
 *                       for one), and the two-launch path, which also splits
 *                       work over chunks, runs it instead;
 *   kMinOccupancy       the share of the rounds' Xe-core slots that hold a
 *                       unit, units / (Xe-cores x rounds); a mostly empty last
 *                       round costs as much as a full one. */
inline constexpr int64_t kMinUnitsPerXeCore = 1;
inline constexpr double kMinOccupancy = 0.75;

/* Effective V heads per work-group (G) for a call: when the default G (2 or 3)
 * leaves Xe-cores idle (u_def < xe_cores), G = 1 splits each V head into its
 * own work-group (u_g1 = batch * Hv) when that fits in one wave (u_g1 <=
 * xe_cores) and meets kMinOccupancy. */
inline constexpr int64_t select_heads_per_group(const PrefillArguments &a) {
  if (a.num_k_heads < 1 || a.batch_size < 1)
    return 2;
  const int64_t kv = a.num_v_heads / a.num_k_heads;
  const int64_t g_def = heads_per_group(kv);
  const int64_t u_def = a.batch_size * a.num_k_heads * (kv / g_def);
  const int64_t u_g1 = a.batch_size * a.num_v_heads;
  if (a.xe_cores > 0 && u_def < a.xe_cores && u_g1 <= a.xe_cores &&
      double(u_g1) >= kMinOccupancy * double(a.xe_cores))
    return 1;
  return g_def;
}

/* Units of a problem, each one work-group's job from its first chunk to its
 * last: (sequence, K head, group of G V heads). The ratio is a whole multiple
 * of G wherever prefill_supported holds. */
inline int64_t prefill_units(const PrefillArguments &a) {
  if (a.num_k_heads < 1)
    return 0;
  const int64_t kv = a.num_v_heads / a.num_k_heads;
  const int64_t g = select_heads_per_group(a);
  return a.batch_size * a.num_k_heads * (kv / g);
}

/* The rounds of units the single launch runs, ceil(units / Xe-cores); 0 for
 * a device without Xe-cores. */
inline int64_t prefill_rounds(const PrefillArguments &a) {
  if (a.xe_cores < 1)
    return 0;
  return (prefill_units(a) + a.xe_cores - 1) / a.xe_cores;
}

/* Whether a supported problem gives every Xe-core a unit (or at least
 * kMinOccupancy of the Xe-cores in one wave under G = 1) and fills enough of
 * its rounds. */
inline bool prefill_fills_device(const PrefillArguments &a) {
  if (a.xe_cores < 1)
    return false;
  const int64_t units = prefill_units(a);
  const int64_t rounds = prefill_rounds(a);
  const int64_t g = select_heads_per_group(a);
  if (g == 1 && rounds == 1)
    return double(units) >= kMinOccupancy * double(a.xe_cores);
  return units >= kMinUnitsPerXeCore * a.xe_cores &&
         double(units) >= kMinOccupancy * double(rounds * a.xe_cores);
}

/* The measured rule. The automatic route takes the single launch only in the
 * shape classes where it was measured faster than the two launches; a class
 * that tied, lost or was never measured keeps the two launches.
 *   kAutoFamilies           the (state dtype, K heads, V/K ratio, gating)
 *                           cells in which the single launch won, each from
 *                           the shortest mean sequence length measured there
 *                           (0 where none bounds it) and, where the
 *                           measurements bound it, up to the longest
 *                           (max_mean_tokens: a bf16 state at ratio 8);
 *   few_seqs,               in a family with few_seqs set, at most that
 *   few_seqs_max_mean_tokens many sequences longer than
 *                           few_seqs_max_mean_tokens on average: the two
 *                           launches are faster there;
 *   min_seqs                in a family with min_seqs set, fewer sequences:
 *                           the two launches are faster there;
 *   initial state           every measured call started from one;
 *   kShortSeqTokens,        sequences shorter than kShortSeqTokens on average
 *   kMaxShortSeqs           were measured only up to kMaxShortSeqs of them;
 *   kFp32ShortBand*         with an fp32 state, more than
 *                           kFp32ShortBandMaxSeqs sequences of mean length
 *                           above kFp32ShortBandMinTokens and below
 *                           kShortSeqTokens: the two launches keep up there;
 *   kVeryShortSeqTokens,    in a family with max_very_short_rounds set,
 *   max_very_short_rounds   sequences shorter than kVeryShortSeqTokens on
 *                           average in more than that many rounds
 *                           (prefill_rounds): the two launches are faster
 *                           there;
 *   max_short_rounds        likewise below kShortSeqTokens: the two launches
 *                           tie there;
 *   kWideRatio,             at V/K ratio kWideRatio, calls of
 *   kWideRatioMaxTokens,    kWideRatioMaxTokens tokens or more tie or lose,
 *   kWideRatioMaxSeqTokens, except where the host knows the longest sequence
 *   kWideRatioManyMaxTokens (max_seqlen) and it is at most
 *                           kWideRatioMaxSeqTokens tokens, in calls of up to
 *                           kWideRatioManyMaxTokens tokens;
 *   kBf16WideRatio*         with a bf16 state at V/K ratio kWideRatio, more
 *                           than kBf16WideRatioMaxSeqs sequences longer than
 *                           kBf16WideRatioMaxTokens on average: with the
 *                           device full, the units' repeated K-head work costs
 *                           more than the two launches save;
 *   kG1PartWaveMaxTokens,   under G = 1, a partial single wave
 *                           (units < Xe-cores) is capped at
 *                           kG1PartWaveMaxTokens mean tokens (a family's
 *                           g1_part_wave_max_tokens where set), and ratios
 *                           at or above kG1WideRatio at kG1WideRatioMaxTokens,
 *                           beyond which the two-launch path uses the device
 *                           more efficiently;
 *   kBalanceNum,            batches with very uneven lengths were not
 *   kBalanceDen             measured: where the host knows the longest
 *                           sequence (max_seqlen), it must not leave a
 *                           quarter of the device idle, T >= kBalanceNum /
 *                           kBalanceDen x N x max_seqlen; where it does not
 *                           (no host offsets, or an empty sequence in the
 *                           batch), the mean decides alone. */
struct AutoFamily {
  bool bf16_state;
  int64_t k_heads;
  int64_t kv_ratio;
  bool fused_gating;
  int64_t min_mean_tokens; // the shortest mean sequence length routed
  // The most rounds routed below a mean of kVeryShortSeqTokens, and below
  // kShortSeqTokens; 0 = no cap.
  int64_t max_very_short_rounds = 0;
  int64_t max_short_rounds = 0;
  // The longest mean sequence length routed; 0: no bound.
  int64_t max_mean_tokens = 0;
  // The longest mean routed on at most few_seqs sequences; set both or
  // neither (few_seqs_max_mean_tokens 0 rejects every mean).
  int64_t few_seqs = 0;
  int64_t few_seqs_max_mean_tokens = 0;
  // The fewest sequences routed; 0: no bound.
  int64_t min_seqs = 0;
  // The longest mean routed in a partial G = 1 wave of one sequence;
  // 0 and batches of several sequences: kG1PartWaveMaxTokens.
  int64_t g1_part_wave_max_tokens = 0;
};
inline constexpr AutoFamily kAutoFamilies[] = {
    // 16 K heads, either gating.
    {false, 16, 2, true, 0},
    {false, 16, 3, true, 0},
    {false, 16, 8, true, 0},
    {true, 16, 2, true, 0},
    {true, 16, 3, true, 0},
    {false, 16, 2, false, 0},
    {false, 16, 3, false, 0},
    {false, 16, 8, false, 0},
    {true, 16, 2, false, 0, 0, 0, 0, 1, 8192},
    {true, 16, 3, false, 0},
    // A bf16 state at ratio 8, up to a mean of 768 tokens and lower on many
    // sequences (kBf16WideRatio*): 4 work-groups repeat each K head's shared
    // work.
    {true, 16, 8, true, 0, 0, 0, 768},
    {true, 16, 8, false, 0, 0, 0, 768},
    // 8 K heads, ratio 3, either gating.
    {false, 8, 3, true, 0},
    {false, 8, 3, false, 0, 0, 0, 0, 0, 0, 0, 8192},
    {true, 8, 3, true, 64, 3, 8},
    {true, 8, 3, false, 64, 3, 8},
    // 8 K heads, ratio 4, a bf16 state, fused gating: from 2 sequences on, on
    // 2 up to a mean of 8192.
    {true, 8, 4, true, 1024, 0, 0, 0, 2, 8192, 2},
    // 8 K heads, precomputed gates: either state at ratio 4 from one chunk on.
    {false, 8, 2, false, 1024},
    {false, 8, 4, false, 64},
    {true, 8, 4, false, 64},
    // 4 K heads, fused gating.
    {false, 4, 3, true, 0},
    {true, 4, 3, true, 0},
};
inline constexpr int64_t kShortSeqTokens = 256;
inline constexpr int64_t kVeryShortSeqTokens = 128;
inline constexpr int64_t kMaxShortSeqs = 64;
inline constexpr int64_t kFp32ShortBandMinTokens = 32;
inline constexpr int64_t kFp32ShortBandMaxSeqs = 16;
inline constexpr int64_t kWideRatio = 8;
inline constexpr int64_t kWideRatioMaxTokens = 131072;
inline constexpr int64_t kWideRatioMaxSeqTokens = 4096;
inline constexpr int64_t kWideRatioManyMaxTokens = 524288;
inline constexpr int64_t kBf16WideRatioMaxSeqs = 8;
inline constexpr int64_t kBf16WideRatioMaxTokens = 384;
inline constexpr int64_t kG1PartWaveMaxTokens = 1536;
inline constexpr int64_t kG1WideRatio = 4;
inline constexpr int64_t kG1WideRatioMaxTokens = 8192;
inline constexpr int64_t kBalanceNum = 3;
inline constexpr int64_t kBalanceDen = 4;

/* The (state dtype, K heads, V/K ratio, gating) cell in kAutoFamilies, or
 * null. */
inline const AutoFamily *auto_family(bool bf16_state, int64_t num_k_heads,
                                     int64_t num_v_heads, bool fused_gating) {
  if (num_k_heads < 1)
    return nullptr;
  const int64_t kv = num_v_heads / num_k_heads;
  for (const AutoFamily &f : kAutoFamilies) {
    if (f.bf16_state == bf16_state && f.k_heads == num_k_heads &&
        f.kv_ratio == kv && f.fused_gating == fused_gating)
      return &f;
  }
  return nullptr;
}

/* The problem's cell in kAutoFamilies, or null. */
inline const AutoFamily *auto_family(const PrefillArguments &a) {
  return auto_family(a.bf16_state, a.num_k_heads, a.num_v_heads,
                     !a.gates_precomputed);
}

/* Whether the sequence lengths are balanced enough: T >= kBalanceNum /
 * kBalanceDen x N x the longest sequence, where the host knows it
 * (max_seqlen > 0), and true where it does not. A longest sequence is at most
 * T, so for a supported problem (T < 2^24, N * Hv in int) no product
 * overflows. */
inline bool lengths_balanced(const PrefillArguments &a) {
  if (a.max_seqlen <= 0)
    return true;
  const int64_t longest =
      a.max_seqlen < a.total_seqlen ? a.max_seqlen : a.total_seqlen;
  return kBalanceDen * a.total_seqlen >= kBalanceNum * a.batch_size * longest;
}

/* The policy of the automatic route beyond what the kernel covers: whether a
 * supported problem fills the device (prefill_fills_device) and lies in a
 * class the measured rule above routes. The mean sequence length is
 * total_seqlen / batch_size: the adapter does not read the sequence starts
 * back from the device. */
inline bool prefill_pays_off(const PrefillArguments &a) {
  if (a.batch_size < 1 || !prefill_fills_device(a))
    return false;
  const AutoFamily *f = auto_family(a);
  if (f == nullptr || a.state_in == nullptr)
    return false;
  const int64_t mean = a.total_seqlen / a.batch_size;
  const int64_t kv = a.num_v_heads / a.num_k_heads;
  if (mean < f->min_mean_tokens ||
      (f->max_mean_tokens > 0 && mean > f->max_mean_tokens))
    return false;
  if (mean < kShortSeqTokens && a.batch_size > kMaxShortSeqs)
    return false;
  if (a.batch_size < f->min_seqs)
    return false;
  if (f->few_seqs > 0 && a.batch_size <= f->few_seqs &&
      mean > f->few_seqs_max_mean_tokens)
    return false;
  if (f->max_very_short_rounds > 0 && mean < kVeryShortSeqTokens &&
      prefill_rounds(a) > f->max_very_short_rounds)
    return false;
  if (f->max_short_rounds > 0 && mean < kShortSeqTokens &&
      prefill_rounds(a) > f->max_short_rounds)
    return false;
  if (!a.bf16_state && a.batch_size > kFp32ShortBandMaxSeqs &&
      mean > kFp32ShortBandMinTokens && mean < kShortSeqTokens)
    return false;
  if (kv == kWideRatio && a.total_seqlen >= kWideRatioMaxTokens &&
      (a.max_seqlen <= 0 || a.max_seqlen > kWideRatioMaxSeqTokens ||
       a.total_seqlen > kWideRatioManyMaxTokens))
    return false;
  if (a.bf16_state && kv == kWideRatio &&
      a.batch_size > kBf16WideRatioMaxSeqs && mean > kBf16WideRatioMaxTokens)
    return false;
  if (select_heads_per_group(a) == 1) {
    const int64_t part_wave_max =
        f->g1_part_wave_max_tokens > 0 && a.batch_size == 1
            ? f->g1_part_wave_max_tokens
            : kG1PartWaveMaxTokens;
    if (prefill_units(a) < a.xe_cores && mean > part_wave_max)
      return false;
    if (kv >= kG1WideRatio && mean > kG1WideRatioMaxTokens)
      return false;
  }
  return lengths_balanced(a);
}

/* Whether a launch takes the G = 3 instance that reads the initial state and v
 * L1-only (no L2 allocation): no checkpoints, and a mean of at most
 * kShortSeqTokens tokens per sequence in at most kL1ReadMaxRounds rounds or of
 * at most kL1ReadOneRoundTokens in one round: where that is faster. */
inline constexpr int64_t kL1ReadMaxRounds = 4;
inline constexpr int64_t kL1ReadOneRoundTokens = 1024;
inline bool prefill_l1_reads(const PrefillArguments &a) {
  if (a.checkpoint_every != 0 || a.batch_size < 1 ||
      select_heads_per_group(a) != 3)
    return false;
  const int64_t rounds = prefill_rounds(a);
  const int64_t max_mean =
      rounds <= 1 ? kL1ReadOneRoundTokens : kShortSeqTokens;
  return rounds <= kL1ReadMaxRounds &&
         a.total_seqlen <= max_mean * a.batch_size;
}

/* Whether the kernel covers the problem on `queue`'s device: the head ratio,
 * the sizes (each fits the kernel's int indices), the checkpoint interval,
 * the pointers and their alignment, the state pool stride, and, cached per
 * device, room for the work-group's SLM and its 512 work-items. */
bool prefill_supported(sycl::queue &queue, const PrefillArguments &args);

/* Launches the kernel on `queue`. The caller has checked prefill_supported;
 * the launcher asserts it. */
void launch_prefill(sycl::queue &queue, const PrefillArguments &args);

} // namespace deepklox::gdn::single_launch
