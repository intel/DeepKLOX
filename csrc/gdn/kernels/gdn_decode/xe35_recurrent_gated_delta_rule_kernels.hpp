/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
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
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/
#pragma once

/*!
  \file xe35_recurrent_gated_delta_rule_kernels.hpp
  \brief Xe35 SYCL device kernel for the fused-recurrent Gated DeltaNet (GDN)
         decode pass and its multi-token (MTP) mode, plus both host launchers.

  Work-item mapping for [V, K] state (K contiguous), without DPAS:
    grid = (batch_size, num_v_heads, ceil(head_v_dim/v_dim_per_group)),
    DecodeTile work-items/group of SG16 subgroups, v_dim_per_sg rows per subgroup.
    Lane l owns columns [l*KBucket, (l+1)*KBucket), KBucket = head_k_dim/16.
    State and normalized q/k stay in FP32 registers; pred/o reduce over SG16.
  The kernel is bound by bytes of state in flight against DRAM latency.

  kMultiToken selects the pass:
    false -- decode: one token per sequence. Honors the runtime q_scale /
             use_qk_l2norm knobs, the inactive-sequence (cache_indices < 0)
             convention and the optional out_cache_indices write slot, same as MTP.
    true  -- MTP: T tokens per sequence between one state load and one commit.
             Adds varlen offsets, empty sequences, per-token state capture and
             disable_state_update on top of the shared decode behaviour.
*/

#include <limits>

#include <sycl/sycl.hpp>

// CUTE_DEVICE / CUTE_UNROLL, and the XE_LOAD / XE_STORE atoms of the fp32 state path.
#include <cute/config.hpp>
#include <cute/tensor.hpp>
#include <cute/atom/copy_traits_xe_load_store.hpp>

#include "gdn/xe_3/v2/gdn_decode_slm_rmw.hpp"
#include "gdn/xe_3/v2/gdn_step_dpas.hpp"
#include "gdn/kernels/gdn_decode/xe35_gdn_gate_math.hpp"
#include "gdn/kernels/gdn_decode/xe35_recurrent_gated_delta_rule.hpp"
#include "gdn/kernels/gdn_decode/xe35_recurrent_gated_delta_rule_mtp_chunk.hpp"
#include "gdn/kernels/gdn_decode/xe35_recurrent_gated_delta_rule_mtp_f32_chunk.hpp"
#include "gdn/kernels/xe35_device_info.hpp"
#include "register_policy.h"
#include "gdn/kernels/xe35_bf16.hpp"
#include "sycl_launch.h"

namespace deepklox::gdn::detail::recurrent {

// Supported Dk values {32, 64, 128} need no K-tail predication.
static constexpr int sub_group_size = 16;

/* Launch geometry, chosen per launch (see recurrent_kernel_launcher):
 *   GroupSize  work-items per group; fewer rows per group spread one head's state over more
 *              groups, i.e. more independent state streams per XeCore.
 *   VDimPerSG  state rows per work-item; scales the bytes each thread keeps in flight
 *              against DRAM latency. Do not use 2: it produces wrong state reads.
 *   GrfSize    Larger register files trade resident threads for fewer spills.
 *   Prefetch   MTP only. Bit 0: the next token's gates are loaded and activated during this
 *              token. Bit 1: its v is loaded too. Bit 2 (without bit 0): this token's gates are
 *              loaded after its v and the next token's q / k loads are issued, so the gate math
 *              overlaps those loads instead of delaying them. */
template <int GroupSize, int VDimPerSG, int GrfSize, int Prefetch = 3>
struct DecodeTile {
  static constexpr int group_size = GroupSize;
  static constexpr int sgs_per_group = GroupSize / sub_group_size;
  static constexpr int v_dim_per_sg = VDimPerSG;
  static constexpr int v_dim_per_group = sgs_per_group * VDimPerSG;
  static constexpr int grf_size = GrfSize;
  static constexpr int prefetch = Prefetch;
};

// Large decode launches: bandwidth-bound; GQA shapes prefer the larger group.
using DecodeTileLarge = DecodeTile<256, 8, 256>;
/* Small decode launches (batch * num_v_heads < kSmallDecodeHeads): latency-bound, so 4x the
 * groups at 128 GRF. */
using DecodeTileSmall = DecodeTile<128, 4, 128>;
static constexpr int kSmallDecodeHeads = 1024;
using DecodeTileMtp = DecodeTile<256, 8, 128, 1>;
// fp32-state MTP launches of one token at head_k_dim 128 take the MTP tile at 512 GRF.
using DecodeTileMtp512Grf = DecodeTile<256, 8, 512, 1>;
/* MTP takes decode's small tile when batch * num_v_heads is at most this, and on a capture
 * launch (per-token state writes) that takes the hinted fp32 state messages, which spill on
 * DecodeTileMtp and hide those writes. Larger launches without capture are ALU-bound, and
 * there the small tile's 4x q/k loads and norm reductions per head lose; so do larger
 * capture launches with plain state messages (bf16 state, Dk 32/64). */
static constexpr int kMtpSmallTileMaxHeads = 64;
// One-token fp32 MTP launches at head_k_dim 128 take the 512 GRF tile above this many heads.
static constexpr int kMtp512GrfMinHeads = 128;
/* MTP launches of at most this many heads take the small tile at 512 GRF, which is faster on so
 * few heads; larger launches keep its 128 GRF. */
static constexpr int64_t kMtpSmallTile512GrfMaxHeads = 32;
using DecodeTileSmall512Grf = DecodeTile<128, 4, 512>;
using DecodeTileMtpVectorized = DecodeTile<64, 32, 512>;
static constexpr int64_t kMinVectorizedMtpStateElements = int64_t{1024} * 1024;
/* Vectorized-tile sub-groups (512 GRF) resident per XeCore: 8 vector engines x 4, so one wave of
 * that tile is 32 sub-groups, i.e. 8 heads at V 128, per XeCore. A launch
 * whose last wave is thin is faster on another tile (measured at T 4, 8 and 16, K 64 and 128,
 * fused and precomputed gates):
 *   at most half a wave: DecodeTileMtp;
 *   past one wave, up to 1.25 waves, at most kMtpThinWaveSmallTileMaxTokens tokens:
 *   DecodeTileSmall with the hinted state messages (at T 16 it is slower there).
 * A thin third or later wave costs the vectorized tile little (unfused) and it is still
 * faster with fused gates, so it keeps the vectorized tile. */
static constexpr int64_t kVectorizedMtpSubgroupsPerXeCore = 32;
static constexpr int kMtpThinWaveSmallTileMaxTokens = 8;
static constexpr int64_t kMtpThinWaveMaxQuarterWaves = 5;

/* How a launch of `subgroups` sub-groups fills waves of `wave` resident ones: within half a wave,
 * or past one wave and at most max_quarter_waves / 4 waves (a thin second wave). */
struct WaveFill {
  bool half_wave;
  bool thin_second_wave;
};
inline WaveFill wave_fill(int64_t subgroups, int64_t wave, int64_t max_quarter_waves) {
  return {2 * subgroups <= wave, subgroups > wave && 4 * subgroups <= max_quarter_waves * wave};
}

/* fp32 state message path (decode). Plain C++ accesses let IGC emit two d32x4 messages per
 * lane row slice with the default cache policy. The hinted paths (cute XE_LOAD / XE_STORE,
 * faster here than block 2D) issue one d32x8 message per slice (512 B contiguous per
 * sub-group, so every 64 B line is fetched once) and keep state reads out of L2: a decode
 * step never re-reads its state, and read allocation evicts other kernels' dirty lines into
 * the same DRAM window.
 *   kPlain        default, any StateT / KBucket / alignment.
 *   kL2WriteBack  loads kCA_UC_UC, stores kUC_WB_UC. Small launches: the stores stay in L2.
 *   kL2Bypass     loads kCA_UC_UC, stores kWT_UC_UC. Larger launches: the state is written to
 *                 DRAM under the kernel instead of as a dirty-line burst after it. Whole
 *                 64 B lines only: an L2-uncached store must write whole lines, so every
 *                 slot base must be 64 B aligned (at 32 B every line of a row is split
 *                 between two lanes and written a half at a time). A bf16 sub-group's 16 d32x4
 *                 slices are contiguous, 256 B, so they too are whole lines from a
 *                 64 B aligned base.
 *   kL2WriteBackLookahead, kL2BypassLookahead
 *                 bf16 state decode only: the stores of kL2WriteBack / kL2Bypass, and the
 *                 state loads L2-cached (kCA_CA_UC), so they read the rows the lookahead
 *                 prefetch (kBf16LookaheadItems) already brought into L2. */
enum class StateMsg {
  kPlain,
  kL2WriteBack,
  kL2Bypass,
  kVectorizedMtp,
  kL2WriteBackLookahead,
  kL2BypassLookahead
};
constexpr bool msg_is_write_back(StateMsg m) {
  return m == StateMsg::kL2WriteBack || m == StateMsg::kL2WriteBackLookahead;
}
constexpr bool msg_is_lookahead(StateMsg m) {
  return m == StateMsg::kL2WriteBackLookahead || m == StateMsg::kL2BypassLookahead;
}
// fp32 state decode: B * Hv at or below which kL2WriteBack beats kL2Bypass (bf16: below).
static constexpr int kL2WriteBackMaxHeads = 256;
/* MTP (capture): the crossover moves up with T, the state writes per read, to about
 * kL2WriteBackMaxHeads * T for T 2-4. From this T, kL2WriteBack wins at every measured size. */
static constexpr int kMtpL2WriteBackMinTokens = 8;

/* The one KBucket (head_k_dim 128) the hinted state messages support: a lane row slice is
 * KBucket floats, one d32x8 per lane, 512 B per sub-group. */
static constexpr int kHintedKBucket = 8;
using StateSlice = cute::intel::vector_t<float, kHintedKBucket>;
// Every slot base a hinted message touches is a multiple of this.
static constexpr size_t kStateSliceBytes = kHintedKBucket * sizeof(float);
// kL2Bypass slot bases are a multiple of this, so the stores cover whole lines.
static constexpr size_t kStateLineBytes = 64;
using StateLoadAtom = cute::Copy_Atom<
    cute::XE_LOAD<StateSlice, StateSlice, cute::XeLoadCachePolicy::kCA_UC_UC>, float>;
template <StateMsg kMsg>
using StateStoreAtom = cute::Copy_Atom<
    cute::XE_STORE<StateSlice, StateSlice,
                              kMsg == StateMsg::kL2WriteBack ? cute::XeStoreCachePolicy::kUC_WB_UC
                                                         : cute::XeStoreCachePolicy::kWT_UC_UC>,
    float>;

/* One lane row slice of bf16 state: 8 values packed in one d32x4, 256 B per sub-group. */
using Bf16StateSlice = cute::intel::vector_t<uint32_t, 4>;
template <StateMsg kMsg>
using Bf16StateLoad =
    cute::XE_LOAD<Bf16StateSlice, Bf16StateSlice,
                  msg_is_lookahead(kMsg) ? cute::XeLoadCachePolicy::kCA_CA_UC
                                         : cute::XeLoadCachePolicy::kCA_UC_UC>;
template <StateMsg kMsg>
using Bf16StateStore =
    cute::XE_STORE<Bf16StateSlice, Bf16StateSlice,
                   msg_is_write_back(kMsg) ? cute::XeStoreCachePolicy::kUC_WB_UC
                                           : cute::XeStoreCachePolicy::kWT_UC_UC>;
// The vectorized MTP tile's bf16 rows: the default cache policy, as its fp32 rows.
using Bf16StateRowLoad = cute::XE_LOAD<Bf16StateSlice, Bf16StateSlice>;
using Bf16StateRowStore = cute::XE_STORE<Bf16StateSlice, Bf16StateSlice>;
/* Half-size bf16 slices need twice the rows per thread to keep as many bytes in flight;
 * 256-GRF tiles are slower. Eight rows per thread halve the work-groups of a launch, which a
 * launch of few heads cannot spare: those take DecodeTileSmall's four rows (decode by the waves
 * of kSubgroupsPerXeCore128Grf, MTP up to kBf16SmallTileMaxHeads), or, for a single-token decode
 * with a thin second wave, DecodeTileBf16Rows16. */
using DecodeTileBf16 = DecodeTile<128, 8, 128>;
// Sixteen rows per sub-group, single-token decode only: half the sub-groups of DecodeTileBf16, so a
// launch of at most 1.5 waves of it fits in one wave.
using DecodeTileBf16Rows16 = DecodeTile<128, 16, 128>;
/* The vectorized tile over a bf16 state: its gates are computed after the token's loads are issued
 * (the order before #481 moved them ahead of the loads, which delays every load of a large launch),
 * and the next token's v is fetched ahead. */
using DecodeTileMtpVectorizedBf16 = DecodeTile<64, 32, 512, 6>;
/* DecodeTileMtpVectorizedBf16 for a capture launch of at least kBf16VectorizedLargeMinHeads heads
 * (B * Hv): one reduce_over_group per V row, with each row's v and output on every lane, instead of
 * the per-lane row sums. */
struct DecodeTileMtpVectorizedBf16Large : DecodeTileMtpVectorizedBf16 {};
static constexpr int64_t kBf16VectorizedLargeMinHeads = 3072;
/* The four-row tile of a bf16 launch of few heads with precomputed gates: there is no gate math to
 * hide behind the next token's prefetch, which then only holds registers, so the gates come after
 * the loads as on the vectorized tile. With fused gating the prefetch hides the math and stays. */
using DecodeTileSmallLateGates = DecodeTile<128, 4, 128, 6>;
using DecodeTileSmallLateGates512Grf = DecodeTile<128, 4, 512, 6>;
static constexpr int64_t kBf16SmallTileMaxHeads = 64;
/* Sub-groups of a 128-GRF tile resident per XeCore: 8 vector engines x 8 threads. bf16 decode
 * picks its tile by the waves of these. */
static constexpr int64_t kSubgroupsPerXeCore128Grf = 64;
static constexpr int64_t kBf16DecodeThinWaveMaxQuarterWaves = 6;
/* bf16 decode: up to this many heads (B * Hv) the state is stored L2
 * write-back, above it L2-uncached. The write-back stores are faster in the
 * kernel, but leave the state's lines dirty in L2 for the next kernels to write
 * back: past 128 heads that costs them more than the decode saves. */
static constexpr int64_t kBf16L2WriteBackMaxHeads = 128;
/* bf16 decode on DecodeTileBf16 with more than kBf16LookaheadMinItems work-groups (B * Hv above
 * 3072 at head_v_dim 128): each work-group prefetches into L2 the state rows of the work-group
 * kBf16LookaheadItems places later in launch order, and the state loads read through L2, so that
 * work-group's loads find its rows there instead of waiting on DRAM with nothing else in flight.
 * Smaller launches keep the L2-uncached loads: when L2 starts full of dirty lines (as after the
 * benchmark's cold-L2 store sweep), the prefetch and the L2-cached loads also pay for writing
 * those lines back, and up to this size that costs more than the prefetch saves. The distance is
 * set by the work-groups with the least work per row (precomputed gates): closer, their loads
 * overtake the prefetch. */
static constexpr int64_t kBf16LookaheadItems = 256;
static constexpr int64_t kBf16LookaheadMinItems = 6144;
// One 2D block prefetch of the lookahead covers this many bytes of each state row.
static constexpr int kLookaheadBlockBytes = 64;
/* MTP over a bf16 state: up to this many heads (B * Hv) the vectorized tile's few work-groups
 * lose to the sliced tiles, so it takes four or more tokens on a larger launch only. */
static constexpr int64_t kBf16SlicedMtpMaxHeads = 128;
/* A bf16 MTP launch that saves per-token states (a verify call): above this many heads (B * Hv)
 * and up to the next constant the 8-row tile with hinted messages beats the vectorized tile, whose
 * state writes then do not overlap the recurrence. Fewer heads favour the vectorized tile's wide
 * rows, more its smaller number of work-groups. */
static constexpr int64_t kBf16CaptureEightRowMinHeads = 256;
static constexpr int64_t kBf16CaptureEightRowMaxHeads = 1024;

// The gate and q/k norm math is shared with gated_delta_rule_verify.
using gate_math::act_sigmoid;
using gate_math::decay;
using gate_math::decay_rate;
using gate_math::inv_l2norm;

/* Sums kRows per-lane partials (one per row) over the sub-group at once: lane l returns the
 * total of row l / (sub_group_size / kRows). Each xor step halves the rows a lane holds until
 * one is left, then adds; the add tree (xor 8, 4, 2, 1) is reduce_over_group's, so every row
 * total equals reduce_over_group of that row bit for bit. The last steps shuffle the bits as
 * uint32: as floats IGC rewrites them into a reduction with another add order. */
template <int kRows>
CUTE_DEVICE float sub_group_row_sums(sycl::sub_group const& sg, float const (&x)[kRows]) {
  static_assert(kRows >= 1 && kRows <= sub_group_size && (kRows & (kRows - 1)) == 0,
                "kRows must be a power of two no larger than the sub-group");
  const int lane = static_cast<int>(sg.get_local_linear_id());
  float acc[kRows];
  CUTE_UNROLL
  for (int i = 0; i < kRows; ++i) acc[i] = x[i];
  CUTE_UNROLL
  for (int mask = sub_group_size / 2, rows = kRows; mask >= 1; mask /= 2) {
    if (rows == 1) {
      const uint32_t bits = sycl::bit_cast<uint32_t>(acc[0]);
      acc[0] += sycl::bit_cast<float>(sycl::permute_group_by_xor(sg, bits, mask));
      continue;
    }
    /* Lanes with this mask bit set keep the upper half of the rows and send the lower half.
     * Select between values, not array elements: a lane-dependent element select becomes a
     * lane-dependent index and moves acc to private memory. */
    rows /= 2;
    const bool upper = (lane & mask) != 0;
    CUTE_UNROLL
    for (int i = 0; i < rows; ++i) {
      const float lo = acc[i];
      const float hi = acc[i + rows];
      const float send = upper ? lo : hi;
      const float keep = upper ? hi : lo;
      acc[i] = keep + sycl::permute_group_by_xor(sg, send, mask);
    }
  }
  return acc[0];
}

// Kernel parameters, captured by value. MTP fields are zero and unread in decode.
template <typename T, typename StateT, typename GateT, typename DtBiasT>
struct RecurrentParams {
  // ---- inputs ----
  const T* q;
  const T* k;
  const T* v;
  const GateT* b;      ///< raw beta logits, layout per GatePolicy
  const GateT* a;      ///< raw per-token gate, layout per GatePolicy
  const float* A_log;  ///< [num_v_heads]
  const DtBiasT* dt_bias;
  const int* query_start_loc;          ///< MTP: [batch+1] CSR, or nullptr for rectangular
  const int* cache_indices;            ///< [batch]; nullptr under kIdentitySlots
  const int* out_cache_indices;        ///< [batch] or nullptr: write slot, negative skips
  const int* per_token_cache_indices;  ///< MTP: [batch, num_spec_tokens] or nullptr
  const bool* has_initial_state;       ///< [batch] or nullptr

  // ---- outputs ----
  T* core_attn_out;
  StateT* ssm_state;
  StateT* intermediate_states;  ///< MTP: nullptr disables dense capture
  /// MTP: separate initial-state source, or nullptr to read ssm_state in place.
  const StateT* ssm_state_in;

  // ---- shape and strides ----
  int64_t ssm_state_stride_0;
  int64_t ssm_state_in_stride_0;  ///< MTP, with ssm_state_in
  int64_t intermediate_state_stride_0;  ///< MTP
  int num_spec_tokens;                  ///< MTP
  int total_seqlen;
  int num_k_heads;
  int head_k_dim;
  int num_v_heads;
  int head_v_dim;

  // ---- MTP flags ----
  float q_scale;  ///< 0 selects rsqrt(head_k_dim)
  bool use_qk_l2norm;
  bool intermediate_by_pool;
  bool disable_state_update;
};

/* MTP's stateless call: kIdentitySlots (a null cache_indices) reads and commits slot b for
 * sequence b, kZeroInit (zero_initial_state) starts every sequence from zeros. Template
 * arguments, not runtime checks: the K=128 MTP tile runs at the edge of its 128 GRF, and a
 * runtime check of either spills it. With both false the kernel is the table-driven one.
 * kCapture false drops the per-token state capture from the MTP token loop; the launcher
 * picks it when the call has neither capture pool. kAlignedQkv (single-token hinted decode):
 * every lane's q / k slice and every sub-group's v rows are whole and aligned, so each loads in
 * one message. */
template <bool kMultiToken, typename T, typename StateT, typename GatePolicy, int KBucket,
          class Tile, StateMsg kMsg, bool kIdentitySlots, bool kZeroInit, bool kCapture,
          bool kAlignedQkv>
class RecurrentGdnKernel;

/* MTP prefetch: token t+1's gates and v load during token t, and its gate activations run
 * after token t's output, so no per-token load sits on the recurrence's critical path. */
template <bool kMultiToken, typename T, typename StateT, typename GatePolicy, int KBucket,
          class Tile, StateMsg kMsg, bool kIdentitySlots, bool kZeroInit, bool kCapture,
          bool kAlignedQkv>
CUTE_DEVICE void recurrent_gdn_kernel(
    RecurrentParams<T, StateT, typename GatePolicy::GateT, typename GatePolicy::DtBiasT> const p) {
  constexpr int v_dim_per_sg = Tile::v_dim_per_sg;
  constexpr int v_dim_per_group = Tile::v_dim_per_group;
  /* The launcher picks a hinted path only for fp32 or bf16 state, KBucket 8 and slice-aligned
   * slots, and kL2Bypass only for 64 B aligned ones. */
  constexpr bool kLookahead = msg_is_lookahead(kMsg);
  constexpr bool kHinted =
      kMsg == StateMsg::kL2WriteBack || kMsg == StateMsg::kL2Bypass || kLookahead;
  constexpr bool kVectorizedMtp = kMsg == StateMsg::kVectorizedMtp;
  constexpr bool kBf16State = std::is_same_v<StateT, cutlass::bfloat16_t>;
  // Hinted bf16 decode loads its state rows packed, then unpacks, updates and stores one at a time.
  constexpr bool kBf16Decode = !kMultiToken && kHinted && kBf16State;
  static_assert(!kAlignedQkv || (!kMultiToken && kHinted && sizeof(T) == 2),
                "kAlignedQkv: single-token hinted decode with 2-byte activations only");
  // q / k lane slices packed: one message per slice (the launcher checked the alignment).
  constexpr bool kPackedQk = kVectorizedMtp || kAlignedQkv;
  static_assert(!kLookahead || kBf16Decode,
                "the lookahead messages are for the bf16 state decode");
  using MtpStateSlice = cute::intel::vector_t<float, KBucket>;
  using MtpStateLoadAtom = cute::Copy_Atom<cute::XE_LOAD<MtpStateSlice>, float>;
  using MtpStateStoreAtom = cute::Copy_Atom<cute::XE_STORE<MtpStateSlice>, float>;
  static_assert(!kHinted || ((std::is_same_v<StateT, float> || kBf16State) &&
                             KBucket == kHintedKBucket),
                "hinted state messages need fp32 or bf16 state and head_k_dim 128");
  static_assert(!kVectorizedMtp || (kMultiToken && std::is_same_v<T, cutlass::bfloat16_t> &&
                                   (std::is_same_v<StateT, float> || (kBf16State && KBucket == 8)) &&
                                   v_dim_per_sg == 2 * sub_group_size),
                "vectorized MTP needs bf16 activations, an fp32 state (or bf16 at head_k_dim 128) "
                "and 32 V rows");
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  auto sg = item.get_sub_group();

  const int batch_idx = static_cast<int>(item.get_group(0));  // dim 0 -> sequence / cache slot
  const int vh = static_cast<int>(item.get_group(1));         // dim 1 -> v-head
  const int v_bucket = static_cast<int>(item.get_group(2));   // dim 2 -> which v_dim_per_group

  const int sg_id = static_cast<int>(sg.get_group_linear_id());        // [0, sgs_per_group)
  const int sg_local_id = static_cast<int>(sg.get_local_linear_id());  // [0, sub_group_size)

  // Uniform per sub-group, so this return cannot split a reduce_over_group.
  const int row_base = v_bucket * v_dim_per_group + sg_id * v_dim_per_sg;
  if (row_base >= p.head_v_dim) return;

  const int head_v_dim = p.head_v_dim;
  const int head_k_dim = p.head_k_dim;
  const int num_v_heads = p.num_v_heads;
  const size_t head_state_size = static_cast<size_t>(head_v_dim) * head_k_dim;

  // GQA: this v-head reads k/q head vh / (num_v_heads / num_k_heads).
  const int kv_ratio = num_v_heads / p.num_k_heads;
  const int kh = vh / kv_ratio;

  const int k_col0 = sg_local_id * KBucket;  // first head_k_dim col of this lane

  // Token range: decode one row per batch; MTP rectangular or varlen CSR.
  int seq_bos = batch_idx;
  int seq_len = 1;
  if constexpr (kMultiToken) {
    if (p.query_start_loc != nullptr) {
      seq_bos = p.query_start_loc[batch_idx];
      seq_len = p.query_start_loc[batch_idx + 1] - seq_bos;
    } else {
      seq_bos = batch_idx * p.num_spec_tokens;
      seq_len = p.num_spec_tokens;
    }
  }

  /* Lane j writes output row row_base + j. The vectorized MTP tile has 32 rows, so it writes
   * two SG16 batches, one row per lane each. The other tiles keep the lane's row and mask
   * hoisted out of the token loop: computing them per call slows the 1-3 token prefills. */
  static_assert(kVectorizedMtp ? v_dim_per_sg <= 2 * sub_group_size
                               : v_dim_per_sg <= sub_group_size,
                "v_dim_per_sg must fit in the sub-group output batches");
  /* The 8-row tiles reduce their rows kSumRows at a time (sub_group_row_sums): sum g leaves
   * row g * kSumRows + j on lanes [j * kLanesPerRow, (j + 1) * kLanesPerRow). Lane l owns row
   * out_row of sum out_sum: it holds that row's v, and its w and output come from that sum. More
   * rows per sum spill the 8-row tile at head_k_dim 128. Not used by the 4-row tiles, one-token
   * launches from head_k_dim 128, the 8-row bf16 state MTP tile with precomputed gates (spills)
   * and the bf16 state decode loop. */
  constexpr int kSumRows = 4;
  constexpr bool kRowSums = !kVectorizedMtp && !kBf16Decode && v_dim_per_sg > kSumRows &&
                            (kMultiToken || KBucket < kHintedKBucket) &&
                            !(kMultiToken && GatePolicy::kPrecomputed && kBf16State);
  constexpr int kSums = kRowSums ? v_dim_per_sg / kSumRows : 1;
  constexpr int kLanesPerRow = kRowSums ? sub_group_size / kSumRows : 1;
  constexpr int kLanesPerOut = kLanesPerRow / kSums;
  static_assert(!kRowSums || (v_dim_per_sg % kSumRows == 0 && kLanesPerRow % kSums == 0),
                "MTP sliced tiles need whole sums and one output lane per row");
  const int out_sum = (sg_local_id / kLanesPerOut) % kSums;
  const int out_row = kRowSums ? row_base + out_sum * kSumRows + sg_local_id / kLanesPerRow
                               : row_base + sg_local_id;
  const bool out_lane = (kRowSums ? sg_local_id % kLanesPerOut == 0 : sg_local_id < v_dim_per_sg) &&
                        out_row < head_v_dim;
  auto store_out = [&](int token, int row_offset, float value) {
    int row = out_row;
    bool lane = out_lane;
    if constexpr (kVectorizedMtp) {
      row = out_row + row_offset;
      lane = row_offset + sg_local_id < v_dim_per_sg && row < head_v_dim;
    }
    if (lane) {
      p.core_attn_out[static_cast<int64_t>(token) * num_v_heads * head_v_dim +
                      static_cast<int64_t>(vh) * head_v_dim + row] = static_cast<T>(value);
    }
  };

  // Launch-uniform knobs; both launchers fill them (decode defaults: l2norm on, scale rsqrt).
  const bool use_qk_l2norm = p.use_qk_l2norm;
  const float q_scale =
      (p.q_scale != 0.0f) ? p.q_scale : sycl::rsqrt(static_cast<float>(head_k_dim));

  /* Split load/normalize so MTP can prefetch token t+1 during token t.
   * use_qk_l2norm is launch-uniform, so the reductions it guards are safe. */
  auto load_qk = [&](int token, float (&qd)[KBucket], float (&kd)[KBucket]) {
    const int64_t qk_row = (static_cast<int64_t>(token) * p.num_k_heads + kh) * head_k_dim;
    if constexpr (kPackedQk) {
      using namespace cute;
      using PackedSlice = intel::vector_t<uint32_t, KBucket / 2>;
      using PackedLoadAtom = Copy_Atom<XE_LOAD<PackedSlice>, uint32_t>;
      PackedSlice q_packed, k_packed;
      copy(PackedLoadAtom{},
           make_tensor(make_gmem_ptr(reinterpret_cast<const uint32_t*>(p.q + qk_row + k_col0)),
                       Layout<Int<KBucket / 2>>{}),
           make_tensor(make_rmem_ptr(reinterpret_cast<uint32_t*>(&q_packed)),
                       Layout<Int<KBucket / 2>>{}));
      copy(PackedLoadAtom{},
           make_tensor(make_gmem_ptr(reinterpret_cast<const uint32_t*>(p.k + qk_row + k_col0)),
                       Layout<Int<KBucket / 2>>{}),
           make_tensor(make_rmem_ptr(reinterpret_cast<uint32_t*>(&k_packed)),
                       Layout<Int<KBucket / 2>>{}));
      CUTE_UNROLL
      for (int pair = 0; pair < KBucket / 2; ++pair) {
        qd[2 * pair] = to_float(T::bitcast(static_cast<uint16_t>(q_packed[pair])));
        qd[2 * pair + 1] = to_float(T::bitcast(static_cast<uint16_t>(q_packed[pair] >> 16)));
        kd[2 * pair] = to_float(T::bitcast(static_cast<uint16_t>(k_packed[pair])));
        kd[2 * pair + 1] = to_float(T::bitcast(static_cast<uint16_t>(k_packed[pair] >> 16)));
      }
      return;
    }
    CUTE_UNROLL
    for (int i = 0; i < KBucket; ++i) {
      qd[i] = to_float(p.q[qk_row + k_col0 + i]);
      kd[i] = to_float(p.k[qk_row + k_col0 + i]);
    }
  };
  auto sum_normalize_qk = [&](float (&qd)[KBucket], float (&kd)[KBucket]) {
    float q_rnorm = q_scale;
    float k_rnorm = 1.0f;
    if (use_qk_l2norm) {
      float q_ss = 0.0f;
      float k_ss = 0.0f;
      CUTE_UNROLL
      for (int i = 0; i < KBucket; ++i) {
        q_ss += qd[i] * qd[i];
        k_ss += kd[i] * kd[i];
      }
      q_ss = sycl::reduce_over_group(sg, q_ss, sycl::plus<>());
      k_ss = sycl::reduce_over_group(sg, k_ss, sycl::plus<>());
      q_rnorm = q_scale * inv_l2norm(q_ss);
      k_rnorm = inv_l2norm(k_ss);
    }
    CUTE_UNROLL
    for (int i = 0; i < KBucket; ++i) {
      qd[i] *= q_rnorm;
      kd[i] *= k_rnorm;
    }
  };

  // Head-major fp32 gates (decode) or token-major activation-dtype gates (torch).
  auto gate_index = [&](int token) -> int64_t {
    if constexpr (GatePolicy::kTokenMajorGates) {
      return static_cast<int64_t>(token) * num_v_heads + vh;
    } else {
      return static_cast<int64_t>(vh) * p.total_seqlen + token;
    }
  };

  /* Per-row values: the vectorized tiles but DecodeTileMtpVectorizedBf16Large keep one row per
   * lane (lane l holds rows row_base + l + sub_group_size * h, h < kLaneRowBatches); kRowSums
   * tiles hold only the lane's own row; the other tiles hold every row on every lane. */
  constexpr int kLaneRowBatches = v_dim_per_sg / sub_group_size;
  constexpr bool kVecRowSums =
      kVectorizedMtp && !std::is_same_v<Tile, DecodeTileMtpVectorizedBf16Large>;
  constexpr int kVRegs = kRowSums ? 1 : kVecRowSums ? kLaneRowBatches : v_dim_per_sg;
  float v_reg[kVRegs];
  auto load_v = [&](int token, float (&vd)[kVRegs]) {
    const int64_t vo_base = static_cast<int64_t>(token) * num_v_heads * head_v_dim +
                            static_cast<int64_t>(vh) * head_v_dim;
    if constexpr (kRowSums) {
      vd[0] = (out_row < head_v_dim) ? to_float(p.v[vo_base + out_row]) : 0.0f;
      return;
    }
    if constexpr (kAlignedQkv) {
      // The sub-group's v rows in one message, the same address on every lane.
      using VRows = cute::intel::vector_t<uint32_t, v_dim_per_sg / 2>;
      const VRows v_packed = *reinterpret_cast<const VRows*>(p.v + vo_base + row_base);
      CUTE_UNROLL
      for (int j = 0; j < v_dim_per_sg; ++j) {
        const uint32_t pair = v_packed[j / 2];
        vd[j] = to_float(T::bitcast(static_cast<uint16_t>(pair >> (16 * (j % 2)))));
      }
      return;
    }
    if constexpr (kVecRowSums) {
      CUTE_UNROLL
      for (int h = 0; h < kLaneRowBatches; ++h) {
        const int row = row_base + h * sub_group_size + sg_local_id;
        vd[h] = (row < head_v_dim) ? to_float(p.v[vo_base + row]) : 0.0f;
      }
      return;
    }
    if constexpr (kVectorizedMtp) {
      const int row = row_base + 2 * sg_local_id;
      uint32_t v_packed = 0;
      if (reinterpret_cast<uintptr_t>(p.v + vo_base + row_base) % alignof(uint32_t) == 0 &&
          row + 1 < head_v_dim) {
        using namespace cute;
        using PackedLoadAtom = Copy_Atom<XE_LOAD<uint32_t>, uint32_t>;
        copy(PackedLoadAtom{},
             make_tensor(make_gmem_ptr(reinterpret_cast<const uint32_t*>(p.v + vo_base + row)),
                         Layout<_1>{}),
             make_tensor(make_rmem_ptr(&v_packed), Layout<_1>{}));
      } else {
        if (row < head_v_dim) {
          v_packed = sycl::bit_cast<uint16_t>(p.v[vo_base + row]);
        }
        if (row + 1 < head_v_dim) {
          v_packed |= static_cast<uint32_t>(sycl::bit_cast<uint16_t>(p.v[vo_base + row + 1])) << 16;
        }
      }
      CUTE_UNROLL
      for (int j = 0; j < v_dim_per_sg; ++j) {
        const uint32_t pair = sycl::group_broadcast(sg, v_packed, j / 2);
        vd[j] = to_float(T::bitcast(static_cast<uint16_t>(pair >> (16 * (j % 2)))));
      }
      return;
    }
    CUTE_UNROLL
    for (int j = 0; j < v_dim_per_sg; ++j) {
      const int row = row_base + j;
      vd[j] = (row < head_v_dim) ? to_float(p.v[vo_base + row]) : 0.0f;
    }
  };

  // Current and prefetched q/k, rotated by copy: a t&1-indexed buffer would spill.
  float q_cur[KBucket], k_cur[KBucket];
  float q_nxt[KBucket], k_nxt[KBucket];
  // ---- per-v-head gate constants (scalar, identical on every lane) ----
  // Precomputed gates do not require A_log/dt_bias.
  float A_log_exp_h = 0.0f;
  float dt_bias_h = 0.0f;
  auto load_head_gates = [&] {
    if constexpr (!GatePolicy::kPrecomputed) {
      A_log_exp_h = decay_rate(p.A_log[vh]);
      dt_bias_h = to_float(p.dt_bias[vh]);
    }
  };

  // ---- per-token gates (scalar, identical on every lane) ----
  auto load_gates = [&](int token, float& a_raw, float& b_raw) {
    const int64_t gi = gate_index(token);
    a_raw = to_float(p.a[gi]);
    b_raw = to_float(p.b[gi]);
  };
  /* fp32 single-token decode: q/k, v and the gates do not depend on the slot, so they are
   * issued before the slot read and arrive while the slot and the state are in flight. A bf16
   * state and MTP issue them after the state loads. */
  constexpr bool kEarlyLoads = !kMultiToken && !kBf16State;
  [[maybe_unused]] float a_raw0 = 0.0f, b_raw0 = 0.0f;
  if constexpr (kEarlyLoads) {
    load_v(seq_bos, v_reg);
    load_qk(seq_bos, q_cur, k_cur);
    load_head_gates();
    load_gates(seq_bos, a_raw0, b_raw0);
  }

  const int init_slot = kIdentitySlots ? batch_idx : p.cache_indices[batch_idx];
  // Negative slot = inactive sequence: zero outputs, no state write (decode and MTP).
  if (init_slot < 0) {
    for (int t = 0; t < seq_len; ++t) {
      if constexpr (kVectorizedMtp) {
        CUTE_UNROLL
        for (int row_offset = 0; row_offset < v_dim_per_sg; row_offset += sub_group_size) {
          store_out(seq_bos + t, row_offset, 0.0f);
        }
      } else {
        store_out(seq_bos + t, 0, 0.0f);
      }
    }
    return;
  }
  if constexpr (kMultiToken) {
    // Empty sequence writes nothing, not even the final commit.
    if (seq_len <= 0) return;
  }

  /* The state load goes out before the q/k normalization and gate chain, which hide its
   * latency. The launcher guarantees
   * ssm_state_stride_0 >= num_v_heads * head_v_dim * head_k_dim. */
  StateT* S_base = p.ssm_state + static_cast<size_t>(init_slot) * p.ssm_state_stride_0 +
                   static_cast<size_t>(vh) * head_state_size;
  // MTP can read a separate initial-state pool; writes still target S_base.
  const StateT* S_load =
      p.ssm_state_in == nullptr
          ? S_base
          : p.ssm_state_in + static_cast<size_t>(init_slot) * p.ssm_state_in_stride_0 +
                static_cast<size_t>(vh) * head_state_size;
  // Null flags mean all selected slots carry over.
  const bool init =
      !kZeroInit && ((p.has_initial_state == nullptr) || p.has_initial_state[batch_idx]);

  /* Scalar reads: IGC coalesces them into d32x4 messages. Decay is applied in the
   * recurrence, not here, so the loads do not wait on the gate chain. */
  float S_reg[v_dim_per_sg][KBucket];
  Bf16StateSlice S_packed[kBf16Decode ? v_dim_per_sg : 1];
  if constexpr (kVectorizedMtp) {
    // One XE_LOAD per row: KBucket floats, or a bf16 state's 8 values packed in a d32x4.
    auto load_row = [&](float (&dst)[KBucket], size_t s_off) {
      if constexpr (kBf16State) {
        Bf16StateSlice packed;
        Bf16StateRowLoad::copy(*reinterpret_cast<Bf16StateSlice const*>(S_load + s_off), packed);
        CUTE_UNROLL
        for (int i = 0; i < 4; ++i) {
          dst[2 * i] = sycl::bit_cast<float>(packed[i] << 16);
          dst[2 * i + 1] = sycl::bit_cast<float>(packed[i] & 0xffff0000u);
        }
      } else {
        using namespace cute;
        copy(MtpStateLoadAtom{}, make_tensor(make_gmem_ptr(S_load + s_off), Layout<Int<KBucket>>{}),
             make_tensor(make_rmem_ptr(dst), Layout<Int<KBucket>>{}));
      }
    };
    // Whole 32-row tiles of a carried-over state.
    if (init && head_v_dim - row_base >= v_dim_per_sg) {
      CUTE_UNROLL
      for (int j = 0; j < v_dim_per_sg; ++j) {
        load_row(S_reg[j], static_cast<size_t>(row_base + j) * head_k_dim + k_col0);
      }
    } else {
      CUTE_UNROLL
      for (int j = 0; j < v_dim_per_sg; ++j) {
        const int row = row_base + j;
        const bool row_valid = row < head_v_dim;
        const size_t s_off = static_cast<size_t>(row) * head_k_dim + k_col0;
        if (row_valid && init) {
          load_row(S_reg[j], s_off);
          continue;
        }
        CUTE_UNROLL
        for (int i = 0; i < KBucket; ++i) S_reg[j][i] = 0.0f;
      }
    }
  } else if constexpr (kBf16Decode) {
    CUTE_UNROLL
    for (int j = 0; j < v_dim_per_sg; ++j) {
      const int row = row_base + j;
      const size_t s_off = static_cast<size_t>(row) * head_k_dim + k_col0;
      if (row < head_v_dim && init) {
        Bf16StateLoad<kMsg>::copy(*reinterpret_cast<Bf16StateSlice const*>(S_load + s_off),
                                  S_packed[j]);
      } else {
        CUTE_UNROLL
        for (int i = 0; i < 4; ++i) S_packed[j][i] = 0u;
      }
    }
  } else {
    CUTE_UNROLL
    for (int j = 0; j < v_dim_per_sg; ++j) {
      const int row = row_base + j;
      const bool row_valid = row < head_v_dim;
      const size_t s_off = static_cast<size_t>(row) * head_k_dim + k_col0;
      if constexpr (kHinted && kBf16State) {
        if (row_valid && init) {
          Bf16StateSlice packed;
          Bf16StateLoad<kMsg>::copy(*reinterpret_cast<Bf16StateSlice const*>(S_load + s_off),
                                    packed);
          CUTE_UNROLL
          for (int i = 0; i < 4; ++i) {
            S_reg[j][2 * i] = sycl::bit_cast<float>(packed[i] << 16);
            S_reg[j][2 * i + 1] = sycl::bit_cast<float>(packed[i] & 0xffff0000u);
          }
          continue;
        }
      } else if constexpr (kHinted) {
        if (row_valid && init) {
          using namespace cute;
          copy(StateLoadAtom{}, make_tensor(make_gmem_ptr(S_load + s_off), Layout<_8>{}),
               make_tensor(make_rmem_ptr(S_reg[j]), Layout<_8>{}));
          continue;
        }
      }
      CUTE_UNROLL
      for (int i = 0; i < KBucket; ++i) {
        S_reg[j][i] = (row_valid && init) ? to_float(S_load[s_off + i]) : 0.0f;
      }
    }
  }

  /* Rounds a lane row slice (8 values) to bf16, nearest even, packed in one d32x4. The bf16 decode
   * narrows through the SYCL bf16 type: IGC emits native bf16 moves straight into the packed words
   * (the same bits) instead of a convert, shift and or per pair. */
  auto pack_bf16 = [&](auto const& s) {
    Bf16StateSlice packed;
    if constexpr (kBf16Decode) {
      sycl::ext::oneapi::bfloat16 narrow[kHintedKBucket];
      static_assert(sizeof(narrow) == sizeof(packed), "8 bf16 values fill one d32x4");
      CUTE_UNROLL
      for (int i = 0; i < kHintedKBucket; ++i) narrow[i] = s[i];
      __builtin_memcpy(&packed, narrow, sizeof(packed));
    } else {
      CUTE_UNROLL
      for (int i = 0; i < 4; ++i) {
        const uint32_t lo = cutlass::bfloat16_t(s[2 * i]).raw();
        const uint32_t hi = cutlass::bfloat16_t(s[2 * i + 1]).raw();
        packed[i] = lo | (hi << 16);
      }
    }
    return packed;
  };

  /* Same lane->column map as the load. A subgroup block load/store would double the
   * message width but stripes columns across lanes; any bijection works as long as
   * q and k use it too. */
  auto store_state = [&](StateT* base) {
    CUTE_UNROLL
    for (int j = 0; j < v_dim_per_sg; ++j) {
      const int row = row_base + j;
      if (row >= head_v_dim) continue;
      const size_t s_off = static_cast<size_t>(row) * head_k_dim + k_col0;
      if constexpr ((kHinted || kVectorizedMtp) && kBf16State) {
        using Store = std::conditional_t<kHinted, Bf16StateStore<kMsg>, Bf16StateRowStore>;
        Store::copy(pack_bf16(S_reg[j]), *reinterpret_cast<Bf16StateSlice*>(base + s_off));
        continue;
      } else if constexpr (kHinted || kVectorizedMtp) {
        using namespace cute;
        using StoreAtom = std::conditional_t<kHinted, StateStoreAtom<kMsg>, MtpStateStoreAtom>;
        copy(StoreAtom{}, make_tensor(make_rmem_ptr(S_reg[j]), Layout<Int<KBucket>>{}),
             make_tensor(make_gmem_ptr(base + s_off), Layout<Int<KBucket>>{}));
        continue;
      }
      CUTE_UNROLL
      for (int i = 0; i < KBucket; ++i) base[s_off + i] = static_cast<StateT>(S_reg[j][i]);
    }
  };

  // out_cache_indices splits the write slot from the read slot; negative skips.
  auto write_base = [&]() -> StateT* {
    if (p.out_cache_indices == nullptr) return S_base;
    const int out_slot = p.out_cache_indices[batch_idx];
    return out_slot < 0 ? nullptr
                        : p.ssm_state + static_cast<size_t>(out_slot) * p.ssm_state_stride_0 +
                              static_cast<size_t>(vh) * head_state_size;
  };

  // Without kEarlyLoads: the first token's v and q/k both in flight before the q/k reduction.
  if constexpr (!kEarlyLoads) {
    load_v(seq_bos, v_reg);
    load_qk(seq_bos, q_cur, k_cur);
  }
  /* Lookahead: ask L2 for the state rows this sub-group holds in the work-group
   * kBf16LookaheadItems places later in launch order (dim 2 fastest), so they are there when it
   * starts. Issued after the q/k loads, so it does not delay this work-group's own loads. */
  if constexpr (kLookahead) {
    const int64_t num_v_buckets = item.get_group_range(2);
    const int64_t items =
        static_cast<int64_t>(item.get_group_range(0)) * num_v_heads * num_v_buckets;
    const int64_t next =
        (static_cast<int64_t>(batch_idx) * num_v_heads + vh) * num_v_buckets + v_bucket +
        kBf16LookaheadItems;
    // 32-bit division for the position: 64-bit division is emulated.
    if (next < items && next <= std::numeric_limits<uint32_t>::max()) {
      const uint32_t next_head = static_cast<uint32_t>(next) / static_cast<uint32_t>(num_v_buckets);
      const uint32_t next_bucket =
          static_cast<uint32_t>(next) - next_head * static_cast<uint32_t>(num_v_buckets);
      const uint32_t next_vh = next_head % static_cast<uint32_t>(num_v_heads);
      const uint32_t next_batch = next_head / static_cast<uint32_t>(num_v_heads);
      const int next_slot = p.cache_indices[next_batch];
      const int next_row_base = next_bucket * v_dim_per_group + sg_id * v_dim_per_sg;
      if (next_slot >= 0 && next_row_base + v_dim_per_sg <= head_v_dim) {
        const StateT* next_rows = p.ssm_state +
                                  static_cast<size_t>(next_slot) * p.ssm_state_stride_0 +
                                  static_cast<size_t>(next_vh) * head_state_size +
                                  static_cast<size_t>(next_row_base) * head_k_dim;
#if defined(__SYCL_DEVICE_ONLY__)
        // A 2D block's base must be a whole line; other slots go without the prefetch.
        if (reinterpret_cast<uintptr_t>(next_rows) % kLookaheadBlockBytes == 0) {
          /* The sub-group's rows are one 2D surface, a row of head_k_dim values each; one block
           * of kLookaheadBlockBytes wide and v_dim_per_sg rows tall per column of blocks. */
          constexpr int kRowBytes = kHintedKBucket * sub_group_size * sizeof(StateT);
          constexpr int kBlockBits = 8 * sizeof(uint32_t);
          constexpr int kBlockDwords = kLookaheadBlockBytes / sizeof(uint32_t);
          int* payload = __builtin_IB_subgroup_createBlock2DAddressPayload(
              reinterpret_cast<intptr_t>(next_rows), kRowBytes - 1, v_dim_per_sg - 1, kRowBytes - 1,
              0, 0, kBlockDwords, v_dim_per_sg, 1);
          CUTE_UNROLL
          for (int c = 0; c < kRowBytes / kLookaheadBlockBytes; ++c) {
            __builtin_IB_subgroup_setBlock2DAddressPayloadBlockX(payload, c * kBlockDwords);
            cute::XE_PREFETCH_2D<kBlockBits, v_dim_per_sg, kBlockDwords>::copy(payload);
          }
        }
#else
        (void)next_rows;
#endif
      }
    }
  }
  sum_normalize_qk(q_cur, k_cur);
  if constexpr (!kEarlyLoads) load_head_gates();

  auto activate_gates = [&](float a_raw, float b_raw, float& alpha, float& beta) {
    if constexpr (GatePolicy::kPrecomputed) {
      // Match the chunk kernels' decay floor.
      alpha = sycl::fmax(a_raw, 1e-30f);
      beta = b_raw;
    } else {
      alpha = decay(a_raw, dt_bias_h, A_log_exp_h);
      beta = act_sigmoid(b_raw);
      if constexpr (kVectorizedMtp) {
        beta = sycl::group_broadcast(sg, beta, 0);
      }
    }
  };
  /* MTP: what is fetched ahead is the tile's Prefetch mask. DecodeTileMtp runs at 128 GRF, where
   * holding the next token's v as well spills, so it loads v at the top of each token. */
  constexpr bool kPrefetchGates = kMultiToken && (Tile::prefetch & 1) != 0;
  constexpr bool kPrefetchV = kMultiToken && (Tile::prefetch & 2) != 0;
  constexpr bool kGatesLate = kMultiToken && !kPrefetchGates && (Tile::prefetch & 4) != 0;
  [[maybe_unused]] float alpha_nxt = 0.0f, beta_nxt = 0.0f;
  [[maybe_unused]] float v_nxt[kVRegs];
  if constexpr (kPrefetchGates) {
    float a_raw = 0, b_raw = 0;
    load_gates(seq_bos, a_raw, b_raw);
    activate_gates(a_raw, b_raw, alpha_nxt, beta_nxt);
  }

  for (int t = 0; t < seq_len; ++t) {
    const int token = seq_bos + t;
    [[maybe_unused]] const bool have_next = (t + 1) < seq_len;  // uniform per work-group

    float alpha = 0, beta = 0;
    [[maybe_unused]] float a_raw_nxt = 0.0f, b_raw_nxt = 0.0f;
    if constexpr (kMultiToken) {
      if constexpr (kPrefetchGates) {
        alpha = alpha_nxt;
        beta = beta_nxt;
      } else if constexpr (!kGatesLate) {
        float a_raw = 0, b_raw = 0;
        load_gates(token, a_raw, b_raw);
        activate_gates(a_raw, b_raw, alpha, beta);
      }
      if constexpr (!kPrefetchV) {
        if (t > 0) load_v(token, v_reg);
      }
      if (have_next) {
        if constexpr (kPrefetchV) load_v(token + 1, v_nxt);
        if constexpr (kPrefetchGates) load_gates(token + 1, a_raw_nxt, b_raw_nxt);
        load_qk(token + 1, q_nxt, k_nxt);
      }
      if constexpr (kGatesLate) {
        float a_raw = 0, b_raw = 0;
        load_gates(token, a_raw, b_raw);
        activate_gates(a_raw, b_raw, alpha, beta);
      }
    } else if constexpr (kEarlyLoads) {
      activate_gates(a_raw0, b_raw0, alpha, beta);
    } else {
      float a_raw = 0, b_raw = 0;
      load_gates(token, a_raw, b_raw);
      activate_gates(a_raw, b_raw, alpha, beta);
    }

    // pred = (alpha*S) @ k; S = alpha*S + beta*(v - pred) (X) k
    // The output reads the FP32 state, before rounding it to StateT.
    float o_reg[v_dim_per_sg];
    if constexpr (kBf16Decode) {
      StateT* const out_base = write_base();
      CUTE_UNROLL
      for (int j = 0; j < v_dim_per_sg; ++j) {
        float s[KBucket];
        CUTE_UNROLL
        for (int i = 0; i < 4; ++i) {
          s[2 * i] = sycl::bit_cast<float>(S_packed[j][i] << 16);
          s[2 * i + 1] = sycl::bit_cast<float>(S_packed[j][i] & 0xffff0000u);
        }
        float dot = 0.0f;
        CUTE_UNROLL
        for (int i = 0; i < KBucket; ++i) dot += s[i] * k_cur[i];
        const float pred = alpha * sycl::reduce_over_group(sg, dot, sycl::plus<>());

        const float w = beta * (v_reg[j] - pred);
        CUTE_UNROLL
        for (int i = 0; i < KBucket; ++i) s[i] = alpha * s[i] + w * k_cur[i];

        dot = 0.0f;
        CUTE_UNROLL
        for (int i = 0; i < KBucket; ++i) dot += s[i] * q_cur[i];
        o_reg[j] = sycl::reduce_over_group(sg, dot, sycl::plus<>());

        const int row = row_base + j;
        if (out_base != nullptr && row < head_v_dim) {
          Bf16StateStore<kMsg>::copy(
              pack_bf16(s), *reinterpret_cast<Bf16StateSlice*>(
                                out_base + static_cast<size_t>(row) * head_k_dim + k_col0));
        }
      }
    } else if constexpr (kVecRowSums) {
      // Per-row values one row per lane (see v_reg): pred, w and o of row l + 16 h on lane l.
      float w[kLaneRowBatches];
      CUTE_UNROLL
      for (int h = 0; h < kLaneRowBatches; ++h) {
        float dot[sub_group_size];
        CUTE_UNROLL
        for (int r = 0; r < sub_group_size; ++r) {
          const int j = h * sub_group_size + r;
          dot[r] = 0.0f;
          CUTE_UNROLL
          for (int i = 0; i < KBucket; ++i) dot[r] += S_reg[j][i] * k_cur[i];
        }
        const float pred = alpha * sub_group_row_sums(sg, dot);
        w[h] = beta * (v_reg[h] - pred);
      }
      CUTE_UNROLL
      for (int j = 0; j < v_dim_per_sg; ++j) {
        const float w_row = sycl::group_broadcast(sg, w[j / sub_group_size], j % sub_group_size);
        CUTE_UNROLL
        for (int i = 0; i < KBucket; ++i) S_reg[j][i] = alpha * S_reg[j][i] + w_row * k_cur[i];
      }
      CUTE_UNROLL
      for (int h = 0; h < kLaneRowBatches; ++h) {
        float dot[sub_group_size];
        CUTE_UNROLL
        for (int r = 0; r < sub_group_size; ++r) {
          const int j = h * sub_group_size + r;
          dot[r] = 0.0f;
          CUTE_UNROLL
          for (int i = 0; i < KBucket; ++i) dot[r] += S_reg[j][i] * q_cur[i];
        }
        o_reg[h] = sub_group_row_sums(sg, dot);
      }
    } else if constexpr (kRowSums) {
      CUTE_UNROLL
      for (int g = 0; g < kSums; ++g) {
        float dots[kSumRows];
        CUTE_UNROLL
        for (int j = 0; j < kSumRows; ++j) {
          dots[j] = 0.0f;
          CUTE_UNROLL
          for (int i = 0; i < KBucket; ++i) dots[j] += S_reg[g * kSumRows + j][i] * k_cur[i];
        }
        const float pred = alpha * sub_group_row_sums(sg, dots);
        // Right on the lanes whose out_sum is g, one of which each row reads.
        const float w_lane = beta * (v_reg[0] - pred);
        CUTE_UNROLL
        for (int j = 0; j < kSumRows; ++j) {
          const float w = sycl::group_broadcast(sg, w_lane, j * kLanesPerRow + g * kLanesPerOut);
          CUTE_UNROLL
          for (int i = 0; i < KBucket; ++i) {
            S_reg[g * kSumRows + j][i] = alpha * S_reg[g * kSumRows + j][i] + w * k_cur[i];
          }
        }
      }

      CUTE_UNROLL
      for (int g = 0; g < kSums; ++g) {
        float dots[kSumRows];
        CUTE_UNROLL
        for (int j = 0; j < kSumRows; ++j) {
          dots[j] = 0.0f;
          CUTE_UNROLL
          for (int i = 0; i < KBucket; ++i) dots[j] += S_reg[g * kSumRows + j][i] * q_cur[i];
        }
        o_reg[g] = sub_group_row_sums(sg, dots);
      }
    } else {
      CUTE_UNROLL
      for (int j = 0; j < v_dim_per_sg; ++j) {
        float dot = 0.0f;
        CUTE_UNROLL
        for (int i = 0; i < KBucket; ++i) dot += S_reg[j][i] * k_cur[i];
        const float pred = alpha * sycl::reduce_over_group(sg, dot, sycl::plus<>());

        const float w = beta * (v_reg[j] - pred);
        CUTE_UNROLL
        for (int i = 0; i < KBucket; ++i) S_reg[j][i] = alpha * S_reg[j][i] + w * k_cur[i];
      }

      CUTE_UNROLL
      for (int j = 0; j < v_dim_per_sg; ++j) {
        float dot = 0.0f;
        CUTE_UNROLL
        for (int i = 0; i < KBucket; ++i) dot += S_reg[j][i] * q_cur[i];
        o_reg[j] = sycl::reduce_over_group(sg, dot, sycl::plus<>());
      }
    }

    if constexpr (kVecRowSums) {
      CUTE_UNROLL
      for (int h = 0; h < kLaneRowBatches; ++h) store_out(token, h * sub_group_size, o_reg[h]);
    } else if constexpr (kVectorizedMtp) {
      CUTE_UNROLL
      for (int row_offset = 0; row_offset < v_dim_per_sg; row_offset += sub_group_size) {
        float o_mine = 0.0f;
        CUTE_UNROLL
        for (int row = 0; row < sub_group_size && row_offset + row < v_dim_per_sg; ++row) {
          const float o_row = o_reg[row_offset + row];
          o_mine = sg_local_id == row ? o_row : o_mine;
        }
        store_out(token, row_offset, o_mine);
      }
    } else if constexpr (kRowSums) {
      float o_mine = o_reg[0];
      CUTE_UNROLL
      for (int g = 1; g < kSums; ++g) {
        const float o_g = o_reg[g];
        o_mine = out_sum == g ? o_g : o_mine;
      }
      store_out(token, 0, o_mine);
    } else {
      float o_mine = 0.0f;
      CUTE_UNROLL
      for (int j = 0; j < v_dim_per_sg; ++j) {
        const float o_j = o_reg[j];
        o_mine = sg_local_id == j ? o_j : o_mine;
      }
      store_out(token, 0, o_mine);
    }

    if constexpr (kMultiToken) {
      /* Per-token state capture. num_spec_tokens is the row stride, so varlen tokens
       * past it are skipped. The launcher rejects both capture modes at once, and either with
       * identity slots. The bf16-state identity-slot kernels with fused gating also leave the
       * capture stores out of the token loop, whose code then fits the instruction cache (the
       * bf16 stores' packing grows it past it); the others keep them, which schedules their loop
       * better. */
      constexpr bool kDropCaptureStores =
          !kCapture || (kIdentitySlots && kBf16State && !GatePolicy::kPrecomputed);
      if (!kDropCaptureStores && t < p.num_spec_tokens) {
        if (p.intermediate_states != nullptr) {
          // [rows, cache_steps, num_v_heads, head_v_dim, head_k_dim]
          const int dense_row = p.intermediate_by_pool ? init_slot : batch_idx;
          store_state(p.intermediate_states +
                      static_cast<size_t>(dense_row) * p.intermediate_state_stride_0 +
                      (static_cast<size_t>(t) * num_v_heads + vh) * head_state_size);
        } else if (p.per_token_cache_indices != nullptr) {
          const int slot = p.per_token_cache_indices[batch_idx * p.num_spec_tokens + t];
          if (slot >= 0) {
            store_state(p.ssm_state + static_cast<size_t>(slot) * p.ssm_state_stride_0 +
                        static_cast<size_t>(vh) * head_state_size);
          }
        }
      }

      if (have_next) {
        sum_normalize_qk(q_nxt, k_nxt);
        CUTE_UNROLL
        for (int i = 0; i < KBucket; ++i) {
          q_cur[i] = q_nxt[i];
          k_cur[i] = k_nxt[i];
        }
        if constexpr (kPrefetchGates) activate_gates(a_raw_nxt, b_raw_nxt, alpha_nxt, beta_nxt);
        if constexpr (kPrefetchV) {
          CUTE_UNROLL
          for (int j = 0; j < kVRegs; ++j) v_reg[j] = v_nxt[j];
        }
      }
    }
  }

  // The streamed bf16 decode already stored each row.
  if constexpr (kBf16Decode) return;
  if (kMultiToken && p.disable_state_update) return;
  if (StateT* const base = write_base()) store_state(base);
}

/* Kernel functor that carries launch-time properties (sub-group size, GRF size)
 * through the get(properties_tag) member the non-deprecated parallel_for reads,
 * instead of passing the property list positionally (deprecated in DPC++). */
template <typename Props, typename Fn>
struct KernelWithProps {
  Props props;
  Fn fn;
  auto get(sycl::ext::oneapi::experimental::properties_tag) const { return props; }
  void operator()(sycl::nd_item<3> it) const { fn(it); }
};
template <typename Props, typename Fn>
KernelWithProps(Props, Fn) -> KernelWithProps<Props, Fn>;

template <bool kMultiToken, typename T, typename StateT, typename GatePolicy, int KBucket,
          class Tile, StateMsg kMsg = StateMsg::kPlain, bool kIdentitySlots = false,
          bool kZeroInit = false, bool kCapture = true, bool kAlignedQkv = false>
void launch_recurrent(
    sycl::queue& queue,
    RecurrentParams<T, StateT, typename GatePolicy::GateT, typename GatePolicy::DtBiasT> const& p,
    const int batch_size) {
  // Dk=16 is excluded because this kernel does not produce correct results for it.
  static_assert(KBucket == 2 || KBucket == 4 || KBucket == 8,
                "supported KBucket = head_k_dim/16 is 2, 4, or 8 (Dk 32, 64, 128)");
  namespace syclex = sycl::ext::oneapi::experimental;

  syclex::properties props{syclex::sub_group_size<sub_group_size>,
                           DEEPKLOX_GRF_PROP(Tile::grf_size)};

  const int num_v_buckets = (p.head_v_dim + Tile::v_dim_per_group - 1) / Tile::v_dim_per_group;
  sycl::range<3> local(1, 1, Tile::group_size);
  sycl::range<3> global(batch_size, p.num_v_heads, num_v_buckets);
  deepklox::nd_launch<
      RecurrentGdnKernel<kMultiToken, T, StateT, GatePolicy, KBucket, Tile, kMsg, kIdentitySlots,
                         kZeroInit, kCapture, kAlignedQkv>>(
      queue, sycl::nd_range<3>{global * local, local}, KernelWithProps{props, [=](auto) {
        recurrent_gdn_kernel<kMultiToken, T, StateT, GatePolicy, KBucket, Tile, kMsg,
                             kIdentitySlots, kZeroInit, kCapture, kAlignedQkv>(p);
      }});
}

/* Row-major MTP: fp32 state, head_k_dim 128, bf16 activations, a rectangular launch of kTokens
 * tokens per sequence, no per-token state capture.
 *
 * q, k, v and the gates of all kTokens tokens are loaded first. Then each state row takes its
 * kTokens updates and is stored at once, while the loads of the Window rows behind it and the
 * stores of the rows before it are in flight; a tile with 16 rows per sub-group, all in the
 * window, takes kMtpRowMajorRowsPerStep rows per step instead. State stores take the kStoreMsg
 * cache policy.
 *
 * Lane l owns columns [8 l, 8 l + 8) of every row, and the per-row arithmetic and its order are
 * those of recurrent_gdn_kernel on DecodeTileMtpVectorized: outputs and states match that tile
 * bit for bit. The other token-major tiles sum in another order.
 *   GroupSize  work-items per group (one head is head_v_dim / (GroupSize / 16 * VDimPerSG) groups).
 *   VDimPerSG  state rows per sub-group, a multiple or a divisor of 16.
 *   GrfSize    register file; holds Window rows (8 registers each) and 16 * kTokens of q / k.
 *   Window     state rows a sub-group keeps in flight ahead of the row it is updating. */
template <int GroupSize, int VDimPerSG, int GrfSize, int Window>
struct MtpRowMajorTile {
  static_assert(VDimPerSG % sub_group_size == 0 || sub_group_size % VDimPerSG == 0,
                "whole SG16 output batches per sub-group, or a part of one");
  static_assert(Window >= 1 && Window <= VDimPerSG, "the window is at most the sub-group's rows");
  static constexpr int group_size = GroupSize;
  static constexpr int sgs_per_group = GroupSize / sub_group_size;
  static constexpr int v_dim_per_sg = VDimPerSG;
  static constexpr int v_dim_per_group = sgs_per_group * VDimPerSG;
  static constexpr int grf_size = GrfSize;
  static constexpr int window = Window;
};
/* The MTP launcher takes the row-major kernel at kMtpRowMajorMinTokens to kMtpRowMajorMaxTokens
 * tokens of head_v_dim 128 on launches past the fp32 chunk form's head limit
 * (mtp_chunk_f32_max_heads): 512 registers, a window of 16 rows. */
using MtpRowMajorTileWide = MtpRowMajorTile<128, 16, 512, 16>;
static constexpr int kMtpRowMajorMinTokens = 4;
static constexpr int kMtpRowMajorMaxTokens = 6;
// Rows per row-major step, reduced by one sub_group_row_sums per token.
static constexpr int kMtpRowMajorRowsPerStep = 4;

template <typename T, typename GatePolicy, class Tile, int kTokens, StateMsg kStoreMsg>
class MtpRowMajorKernel;

/* The launcher guarantees: head_k_dim 128, head_v_dim a multiple of the tile's rows per group,
 * num_spec_tokens == kTokens with no varlen offsets, no capture, a slot table, every slot carried
 * over, q / k 16 B aligned, ssm_state_in slots 32 B aligned, ssm_state slots 64 B aligned for
 * kL2Bypass stores and 32 B aligned for kL2WriteBack. */
template <typename T, typename GatePolicy, class Tile, int kTokens, StateMsg kStoreMsg>
CUTE_DEVICE void mtp_row_major_kernel(
    RecurrentParams<T, float, typename GatePolicy::GateT, typename GatePolicy::DtBiasT> const p) {
  constexpr int kBucket = kHintedKBucket;
  constexpr int v_dim_per_sg = Tile::v_dim_per_sg;
  constexpr int window = Tile::window;
  static_assert(std::is_same_v<T, cutlass::bfloat16_t>, "packed q / k loads need bf16");
  using LoadAtom = StateLoadAtom;
  using StoreAtom = StateStoreAtom<kStoreMsg>;
  // Rows of one output batch: 16, or all of the sub-group's rows when it has fewer.
  constexpr int kBatchRows = v_dim_per_sg < sub_group_size ? v_dim_per_sg : sub_group_size;
  /* Multi-row steps: step g updates rows g + kStride * r, r < kRowsPerStep, and
   * sub_group_row_sums leaves row r's total on lanes [r * kStride, (r + 1) * kStride). Lane l
   * works on row g + kStride * (l / kStride), which is its output row l when g == l % kStride:
   * no output shuffle. Other tiles go row by row. */
  constexpr int kRowsPerStep =
      v_dim_per_sg == sub_group_size && window == v_dim_per_sg ? kMtpRowMajorRowsPerStep : 1;
  constexpr int kStride = sub_group_size / kRowsPerStep;
  static_assert(sub_group_size % kRowsPerStep == 0, "whole steps per SG16 batch");

  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  auto sg = item.get_sub_group();
  const int batch_idx = static_cast<int>(item.get_group(0));
  const int vh = static_cast<int>(item.get_group(1));
  const int v_bucket = static_cast<int>(item.get_group(2));
  const int sg_id = static_cast<int>(sg.get_group_linear_id());
  const int sg_local_id = static_cast<int>(sg.get_local_linear_id());

  const int head_v_dim = p.head_v_dim;
  const int head_k_dim = p.head_k_dim;
  const int num_v_heads = p.num_v_heads;
  const size_t head_state_size = static_cast<size_t>(head_v_dim) * head_k_dim;
  const int row_base = v_bucket * Tile::v_dim_per_group + sg_id * v_dim_per_sg;
  const int kh = vh / (num_v_heads / p.num_k_heads);
  const int k_col0 = sg_local_id * kBucket;
  const int seq_bos = batch_idx * kTokens;

  // Lane l holds row l of an output batch; with fewer than 16 rows, the lanes past them hold none.
  const bool lane_has_row = kBatchRows == sub_group_size || sg_local_id < kBatchRows;

  // Lane l writes output row row_base + first_row + l of an SG16 batch of rows.
  auto store_out = [&](int token, int first_row, float value) {
    if (!lane_has_row) {
      return;
    }
    p.core_attn_out[static_cast<int64_t>(token) * num_v_heads * head_v_dim +
                    static_cast<int64_t>(vh) * head_v_dim + row_base + first_row + sg_local_id] =
        static_cast<T>(value);
  };

  const int init_slot = p.cache_indices[batch_idx];
  // Negative slot = inactive sequence: zero outputs, no state write.
  if (init_slot < 0) {
    CUTE_UNROLL
    for (int t = 0; t < kTokens; ++t) {
      CUTE_UNROLL
      for (int first_row = 0; first_row < v_dim_per_sg; first_row += sub_group_size) {
        store_out(seq_bos + t, first_row, 0.0f);
      }
    }
    return;
  }

  float* const S_base = p.ssm_state + static_cast<size_t>(init_slot) * p.ssm_state_stride_0 +
                        static_cast<size_t>(vh) * head_state_size;
  const float* const S_load =
      p.ssm_state_in == nullptr
          ? S_base
          : p.ssm_state_in + static_cast<size_t>(init_slot) * p.ssm_state_in_stride_0 +
                static_cast<size_t>(vh) * head_state_size;
  // The commit target: the read slot, another slot, or none.
  float* out_base = S_base;
  if (p.out_cache_indices != nullptr) {
    const int out_slot = p.out_cache_indices[batch_idx];
    out_base = out_slot < 0 ? nullptr
                            : p.ssm_state + static_cast<size_t>(out_slot) * p.ssm_state_stride_0 +
                                  static_cast<size_t>(vh) * head_state_size;
  }
  if (p.disable_state_update) {
    out_base = nullptr;
  }
  const bool commit = out_base != nullptr;

  // The first Window rows go out before anything else, so the q / k and gate math hide them.
  float S_win[window][kBucket];
  auto load_row = [&](int slot, int row_offset) {
    using namespace cute;
    const size_t s_off = static_cast<size_t>(row_base + row_offset) * head_k_dim + k_col0;
    copy(LoadAtom{}, make_tensor(make_gmem_ptr(S_load + s_off), Layout<Int<kBucket>>{}),
         make_tensor(make_rmem_ptr(S_win[slot]), Layout<Int<kBucket>>{}));
  };
  CUTE_UNROLL
  for (int j = 0; j < window; ++j) {
    load_row(j, j);
  }

  // v of every token: lane l holds row 16 w + l of word w (multi-row steps: row
  // g + kStride * (l / kStride) of step g).
  constexpr int kVWords = kRowsPerStep > 1 ? kStride
                                           : (v_dim_per_sg + sub_group_size - 1) / sub_group_size;
  float v_rows[kTokens][kVWords];
  CUTE_UNROLL
  for (int t = 0; t < kTokens; ++t) {
    const int64_t vo_base = static_cast<int64_t>(seq_bos + t) * num_v_heads * head_v_dim +
                            static_cast<int64_t>(vh) * head_v_dim + row_base;
    CUTE_UNROLL
    for (int word = 0; word < kVWords; ++word) {
      if constexpr (kRowsPerStep > 1) {
        v_rows[t][word] = to_float(p.v[vo_base + word + kStride * (sg_local_id / kStride)]);
      } else {
        v_rows[t][word] = lane_has_row ? to_float(p.v[vo_base +
                                                      static_cast<int64_t>(word * sub_group_size) +
                                                      sg_local_id])
                                       : 0.0f;
      }
    }
  }
  // Row row_offset's v at token t, the same value on every lane.
  auto v_of = [&](int t, int row_offset) -> float {
    return sycl::group_broadcast(sg, v_rows[t][row_offset / sub_group_size],
                                 row_offset % sub_group_size);
  };

  // q / k of every token: one packed d32x4 per lane each, normalized in fp32 registers.
  const bool use_qk_l2norm = p.use_qk_l2norm;
  const float q_scale =
      (p.q_scale != 0.0f) ? p.q_scale : sycl::rsqrt(static_cast<float>(head_k_dim));
  float q_reg[kTokens][kBucket];
  float k_reg[kTokens][kBucket];
  CUTE_UNROLL
  for (int t = 0; t < kTokens; ++t) {
    using namespace cute;
    using PackedSlice = intel::vector_t<uint32_t, kBucket / 2>;
    using PackedLoadAtom = Copy_Atom<XE_LOAD<PackedSlice>, uint32_t>;
    const int64_t qk_row = (static_cast<int64_t>(seq_bos + t) * p.num_k_heads + kh) * head_k_dim;
    PackedSlice q_packed, k_packed;
    copy(PackedLoadAtom{},
         make_tensor(make_gmem_ptr(reinterpret_cast<const uint32_t*>(p.q + qk_row + k_col0)),
                     Layout<Int<kBucket / 2>>{}),
         make_tensor(make_rmem_ptr(reinterpret_cast<uint32_t*>(&q_packed)),
                     Layout<Int<kBucket / 2>>{}));
    copy(PackedLoadAtom{},
         make_tensor(make_gmem_ptr(reinterpret_cast<const uint32_t*>(p.k + qk_row + k_col0)),
                     Layout<Int<kBucket / 2>>{}),
         make_tensor(make_rmem_ptr(reinterpret_cast<uint32_t*>(&k_packed)),
                     Layout<Int<kBucket / 2>>{}));
    CUTE_UNROLL
    for (int pair = 0; pair < kBucket / 2; ++pair) {
      q_reg[t][2 * pair] = to_float(T::bitcast(static_cast<uint16_t>(q_packed[pair])));
      q_reg[t][2 * pair + 1] =
          to_float(T::bitcast(static_cast<uint16_t>(q_packed[pair] >> 16)));
      k_reg[t][2 * pair] = to_float(T::bitcast(static_cast<uint16_t>(k_packed[pair])));
      k_reg[t][2 * pair + 1] =
          to_float(T::bitcast(static_cast<uint16_t>(k_packed[pair] >> 16)));
    }
  }
  CUTE_UNROLL
  for (int t = 0; t < kTokens; ++t) {
    float q_rnorm = q_scale;
    float k_rnorm = 1.0f;
    if (use_qk_l2norm) {
      float q_ss = 0.0f;
      float k_ss = 0.0f;
      CUTE_UNROLL
      for (int i = 0; i < kBucket; ++i) {
        q_ss += q_reg[t][i] * q_reg[t][i];
        k_ss += k_reg[t][i] * k_reg[t][i];
      }
      q_ss = sycl::reduce_over_group(sg, q_ss, sycl::plus<>());
      k_ss = sycl::reduce_over_group(sg, k_ss, sycl::plus<>());
      q_rnorm = q_scale * inv_l2norm(q_ss);
      k_rnorm = inv_l2norm(k_ss);
    }
    CUTE_UNROLL
    for (int i = 0; i < kBucket; ++i) {
      q_reg[t][i] *= q_rnorm;
      k_reg[t][i] *= k_rnorm;
    }
  }

  // Gates of every token, the same value on every lane.
  float alpha[kTokens];
  float beta[kTokens];
  {
    float A_log_exp_h = 0.0f;
    float dt_bias_h = 0.0f;
    if constexpr (!GatePolicy::kPrecomputed) {
      A_log_exp_h = decay_rate(p.A_log[vh]);
      dt_bias_h = to_float(p.dt_bias[vh]);
    }
    if constexpr (GatePolicy::kPrecomputed) {
      // Precomputed gates: no gate math to share out, so per-token loads.
      CUTE_UNROLL
      for (int t = 0; t < kTokens; ++t) {
        const int64_t gi = GatePolicy::kTokenMajorGates
                               ? static_cast<int64_t>(seq_bos + t) * num_v_heads + vh
                               : static_cast<int64_t>(vh) * p.total_seqlen + seq_bos + t;
        // Match the chunk kernels' decay floor.
        alpha[t] = sycl::fmax(to_float(p.a[gi]), 1e-30f);
        beta[t] = to_float(p.b[gi]);
      }
    } else {
      /* Fused gating: one gather per sub-group, as in the chunk-form kernel. Lane t < kTokens
       * loads token t's a and makes its decay, lane kTokens + t its b and beta, and broadcasts
       * give every lane all of them. */
      static_assert(2 * kTokens <= sub_group_size, "a lane per gate value");
      float gate = 0.0f;
      if (sg_local_id < 2 * kTokens) {
        const int t = sg_local_id % kTokens;
        const int64_t gi = GatePolicy::kTokenMajorGates
                               ? static_cast<int64_t>(seq_bos + t) * num_v_heads + vh
                               : static_cast<int64_t>(vh) * p.total_seqlen + seq_bos + t;
        const float raw = gate_math::gather_gate<kTokens>(sg_local_id, p.a, p.b, gi);
        gate = sg_local_id < kTokens ? decay(raw, dt_bias_h, A_log_exp_h) : act_sigmoid(raw);
      }
      gate_math::broadcast_gates<kTokens>(sg, gate, kTokens, alpha, beta);
    }
  }

  if constexpr (kRowsPerStep > 1) {
    float o_lane[kTokens];
    auto update_step = [&](auto step_tag) {
      constexpr int g = decltype(step_tag)::value;
      CUTE_UNROLL
      for (int t = 0; t < kTokens; ++t) {
        float dots[kRowsPerStep];
        CUTE_UNROLL
        for (int r = 0; r < kRowsPerStep; ++r) {
          dots[r] = 0.0f;
          CUTE_UNROLL
          for (int i = 0; i < kBucket; ++i) {
            dots[r] += S_win[g + kStride * r][i] * k_reg[t][i];
          }
        }
        const float pred = alpha[t] * sub_group_row_sums(sg, dots);
        const float w_lane = beta[t] * (v_rows[t][g] - pred);
        CUTE_UNROLL
        for (int r = 0; r < kRowsPerStep; ++r) {
          const float w = sycl::group_broadcast(sg, w_lane, r * kStride);
          CUTE_UNROLL
          for (int i = 0; i < kBucket; ++i) {
            S_win[g + kStride * r][i] = alpha[t] * S_win[g + kStride * r][i] + w * k_reg[t][i];
          }
        }
        CUTE_UNROLL
        for (int r = 0; r < kRowsPerStep; ++r) {
          dots[r] = 0.0f;
          CUTE_UNROLL
          for (int i = 0; i < kBucket; ++i) {
            dots[r] += S_win[g + kStride * r][i] * q_reg[t][i];
          }
        }
        const float o = sub_group_row_sums(sg, dots);
        // The first step initializes every lane.
        if (g == 0 || sg_local_id % kStride == g) {
          o_lane[t] = o;
        }
      }
      if (commit) {
        using namespace cute;
        CUTE_UNROLL
        for (int r = 0; r < kRowsPerStep; ++r) {
          const size_t s_off =
              static_cast<size_t>(row_base + g + kStride * r) * head_k_dim + k_col0;
          copy(StoreAtom{},
               make_tensor(make_rmem_ptr(S_win[g + kStride * r]), Layout<Int<kBucket>>{}),
               make_tensor(make_gmem_ptr(out_base + s_off), Layout<Int<kBucket>>{}));
        }
      }
    };
    [&]<int... kSteps>(std::integer_sequence<int, kSteps...>) {
      (update_step(std::integral_constant<int, kSteps>{}), ...);
    }(std::make_integer_sequence<int, kStride>{});
    CUTE_UNROLL
    for (int t = 0; t < kTokens; ++t) {
      store_out(seq_bos + t, 0, o_lane[t]);
    }
  } else {
    /* Row by row: kTokens updates (pred = alpha * S @ k; S = alpha * S + beta * (v - pred) (X) k;
     * o = S @ q), the row's store, the load of the row one window ahead. Lane l keeps o of row
     * 16 b + l until its SG16 batch of rows is complete. */
    float o_mine[kTokens];
    /* One instance per row, by a pack expansion: a loop this long is only partly unrolled, and a
     * run-time row index moves the window out of registers into private memory. */
    auto update_row = [&](auto row_tag) {
      constexpr int j = decltype(row_tag)::value;
      float (&s)[kBucket] = S_win[j % window];
      CUTE_UNROLL
      for (int t = 0; t < kTokens; ++t) {
        float dot = 0.0f;
        CUTE_UNROLL
        for (int i = 0; i < kBucket; ++i) {
          dot += s[i] * k_reg[t][i];
        }
        const float pred = alpha[t] * sycl::reduce_over_group(sg, dot, sycl::plus<>());
        const float w = beta[t] * (v_of(t, j) - pred);
        CUTE_UNROLL
        for (int i = 0; i < kBucket; ++i) {
          s[i] = alpha[t] * s[i] + w * k_reg[t][i];
        }
        dot = 0.0f;
        CUTE_UNROLL
        for (int i = 0; i < kBucket; ++i) {
          dot += s[i] * q_reg[t][i];
        }
        const float o = sycl::reduce_over_group(sg, dot, sycl::plus<>());
        // The batch's first row initializes every lane.
        if (j % sub_group_size == 0 || sg_local_id == j % sub_group_size) {
          o_mine[t] = o;
        }
      }
      if (commit) {
        using namespace cute;
        const size_t s_off = static_cast<size_t>(row_base + j) * head_k_dim + k_col0;
        copy(StoreAtom{}, make_tensor(make_rmem_ptr(s), Layout<Int<kBucket>>{}),
             make_tensor(make_gmem_ptr(out_base + s_off), Layout<Int<kBucket>>{}));
      }
      if (j + window < v_dim_per_sg) {
        load_row(j % window, j + window);
      }
      if (j % sub_group_size == kBatchRows - 1) {
        CUTE_UNROLL
        for (int t = 0; t < kTokens; ++t) {
          store_out(seq_bos + t, j - (kBatchRows - 1), o_mine[t]);
        }
      }
    };
    [&]<int... kRows>(std::integer_sequence<int, kRows...>) {
      (update_row(std::integral_constant<int, kRows>{}), ...);
    }(std::make_integer_sequence<int, v_dim_per_sg>{});
  }
}

template <typename T, typename GatePolicy, class Tile, int kTokens,
          StateMsg kStoreMsg = StateMsg::kL2Bypass>
void launch_mtp_row_major(
    sycl::queue& queue,
    RecurrentParams<T, float, typename GatePolicy::GateT, typename GatePolicy::DtBiasT> const& p,
    const int batch_size) {
  namespace syclex = sycl::ext::oneapi::experimental;

  syclex::properties props{syclex::sub_group_size<sub_group_size>,
                           DEEPKLOX_GRF_PROP(Tile::grf_size)};
  sycl::range<3> local(1, 1, Tile::group_size);
  sycl::range<3> global(batch_size, p.num_v_heads, p.head_v_dim / Tile::v_dim_per_group);
  deepklox::nd_launch<MtpRowMajorKernel<T, GatePolicy, Tile, kTokens, kStoreMsg>>(
      queue, sycl::nd_range<3>{global * local, local}, KernelWithProps{props, [=](auto) {
        mtp_row_major_kernel<T, GatePolicy, Tile, kTokens, kStoreMsg>(p);
      }});
}

/* MTP over an fp32 state in chunk form (xe35_recurrent_gated_delta_rule_mtp_f32_chunk.hpp):
 * kMtpChunkF32MinTokens to kMtpChunkF32MaxTokens tokens, K = V = 128, no capture, a slot table,
 * rectangular, every slot carried over, up to mtp_chunk_f32_max_heads heads (B * Hv). It has no
 * token-serial chain, which bounds the other kernels on launches of few heads. Each limit is the
 * crossover with the kernel larger launches keep: the token-major kernels at 2-3 tokens, the
 * row-major kernel at 4-6 (its whole-line stores keep more of the bandwidth; lane = row stores
 * half lines). L1-only state loads, as the hinted paths. */
using MtpChunkF32TileDefault = MtpChunkF32Tile<128, 512, cute::XeLoadCachePolicy::kCA_UC_UC>;
/* Each 16-row block's K values split over two sub-groups. Taken by launches that commit a
 * state, of at most kMtpChunkF32KSplitMaxHeads heads (B * Hv). */
using MtpChunkF32TileKSplit = MtpChunkF32Tile<128, 512, cute::XeLoadCachePolicy::kCA_UC_UC,
                                              cute::XeStoreCachePolicy::kDefault, 2>;
static constexpr int64_t kMtpChunkF32KSplitMaxHeads = 48;
/* kMtpChunkF32LineStoreTokens-token launches that commit a state to 64 B aligned slots and do not
 * take the K-split tile: whole-line state stores (lane pairs), written through past L2. */
using MtpChunkF32TileLineStores =
    MtpChunkF32Tile<128, 512, cute::XeLoadCachePolicy::kCA_UC_UC,
                    cute::XeStoreCachePolicy::kWT_UC_UC, 1, true>;
static constexpr int kMtpChunkF32LineStoreTokens = 4;
static constexpr int kMtpChunkF32MinTokens = 2;
static constexpr int kMtpChunkF32MaxTokens = 8;
constexpr int64_t mtp_chunk_f32_max_heads(int tokens) {
  return tokens <= 3   ? 1536
         : tokens <= 5 ? 2048
         : tokens == 6 ? 4096
                       : std::numeric_limits<int64_t>::max();
}

/* The fp32 chunk form on DPAS (mtp_chunk_kernel with an fp32 state): the head limit per token
 * count up to which it takes the launch from the vector form above (0: never). */
constexpr int64_t mtp_chunk_dpas_f32_max_heads(int tokens) {
  return tokens == 7 ? 128 : 0;
}

template <typename T, typename GatePolicy, class Tile, int kTokens>
struct MtpChunkF32Kernel {
  RecurrentParams<T, float, typename GatePolicy::GateT, typename GatePolicy::DtBiasT> p;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    namespace syclex = sycl::ext::oneapi::experimental;
    constexpr size_t kScratchBytes = mtp_chunk_f32_scratch_bytes<kTokens, Tile>();
    if constexpr (kScratchBytes > 0) {
      return syclex::properties{syclex::sub_group_size<sub_group_size>,
                                DEEPKLOX_GRF_PROP(Tile::grf_size),
                                syclex::work_group_scratch_size(kScratchBytes)};
    } else {
      return syclex::properties{syclex::sub_group_size<sub_group_size>,
                                DEEPKLOX_GRF_PROP(Tile::grf_size)};
    }
  }

  void operator()(sycl::nd_item<3>) const {
    mtp_chunk_f32_kernel<GatePolicy, kTokens, Tile>(p);
  }
};

template <typename T, typename GatePolicy, class Tile, int kTokens>
void launch_mtp_chunk_f32(
    sycl::queue& queue,
    RecurrentParams<T, float, typename GatePolicy::GateT, typename GatePolicy::DtBiasT> const& p,
    const int batch_size) {
  sycl::range<3> local(1, 1, Tile::group_size);
  sycl::range<3> global(batch_size, p.num_v_heads, p.head_v_dim / Tile::v_dim_per_group);
  deepklox::nd_launch(queue, global * local, local,
                      MtpChunkF32Kernel<T, GatePolicy, Tile, kTokens>{p});
}

/* MTP over a bf16 or fp32 state in chunk form (xe35_recurrent_gated_delta_rule_mtp_chunk.hpp):
 * one work-group per v-head, a 16-row state block per sub-group. */
using DecodeTileMtpChunk = MtpChunkTile<128, 1, 256>;
/* L1-only state loads: no L2 allocation, so the launch evicts no dirty lines of other kernels. */
using DecodeTileMtpChunkStateL1 = MtpChunkTile<128, 1, 256, cute::XeLoadCachePolicy::kCA_UC_UC>;
/* 4-token chunk launches, and 8-token ones of up to this many heads (B * Hv), load the state
 * L1-only (DecodeTileMtpChunkStateL1, DecodeTileMtpChunkRowBlocksStateL1). */
static constexpr int64_t kMtpChunkStateL1MaxHeads = 1024;
// State store policy of the slot-table chunk form of up to kMtpChunkShortTokens tokens.
static constexpr cute::XeStoreCachePolicy kMtpChunkShortStateStore =
    cute::XeStoreCachePolicy::kWT_UC_UC;
/* Two 16-row state blocks per sub-group, at 512 GRF: the q / k loads, the Gram and the mixing
 * coefficients of a chunk are shared by 32 state rows. Taken by the long chunk of a slot-table
 * launch from kMtpChunkRowBlocksMinHeads heads, with the state loads of the one-row-block tile
 * at the same head count. */
using DecodeTileMtpChunkRowBlocksStateL1 =
    MtpChunkTile<64, 2, 512, cute::XeLoadCachePolicy::kCA_UC_UC>;
using DecodeTileMtpChunkRowBlocks = MtpChunkTile<64, 2, 512>;
using DecodeTileMtpChunkF32 = MtpChunkTile<128, 1, 512, cute::XeLoadCachePolicy::kCA_UC_UC>;
static constexpr int64_t kMtpChunkRowBlocksMinHeads = 192;

template <typename T, typename StateT, typename GatePolicy, int kChunk, class Tile,
          bool kIdentitySlots, bool kZeroInit,
          cute::XeStoreCachePolicy kStateStorePolicy = cute::XeStoreCachePolicy::kDefault>
struct RecurrentGdnMtpChunkKernel {
  RecurrentParams<T, StateT, typename GatePolicy::GateT, typename GatePolicy::DtBiasT> p;
  int batch_size;
  int block_batches_log2;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<sub_group_size>,
        DEEPKLOX_GRF_PROP(Tile::grf_size)};
  }

  void operator()(sycl::nd_item<3>) const {
    mtp_chunk_kernel<GatePolicy, kChunk, Tile, kIdentitySlots, kZeroInit, kStateStorePolicy>(
        p, batch_size, block_batches_log2);
  }
};

// For chunks of 2 to kMtpChunkShortTokens tokens from kMtpChunkBlockMinVHeads v-heads, at 2 to
// kMtpChunkBlockBatches - 1 batches or from kMtpChunkBlockMinBatches batches, consecutive
// work-groups take kMtpChunkBlockBatches batches of one v-head instead of all v-heads of one
// batch.
constexpr int kMtpChunkBlockBatchesLog2 = 3;
constexpr int kMtpChunkBlockBatches = 1 << kMtpChunkBlockBatchesLog2;
constexpr int kMtpChunkBlockMinVHeads = 64;
constexpr int kMtpChunkBlockMinBatches = 64;

template <typename T, typename StateT, typename GatePolicy, int kChunk, class Tile,
          bool kIdentitySlots, bool kZeroInit,
          cute::XeStoreCachePolicy kStateStorePolicy = cute::XeStoreCachePolicy::kDefault>
void launch_mtp_chunk(
    sycl::queue& queue,
    RecurrentParams<T, StateT, typename GatePolicy::GateT, typename GatePolicy::DtBiasT> const& p,
    const int batch_size) {
  const int num_v_buckets = (p.head_v_dim + Tile::v_dim_per_group - 1) / Tile::v_dim_per_group;
  sycl::range<3> local(1, 1, Tile::group_size);
  const bool block = kChunk == kMtpChunkShortTokens && p.num_v_heads >= kMtpChunkBlockMinVHeads &&
                     batch_size > 1 &&
                     (batch_size < kMtpChunkBlockBatches || batch_size >= kMtpChunkBlockMinBatches);
  const int block_batches_log2 = block ? kMtpChunkBlockBatchesLog2 : 0;
  const int block_batches = 1 << block_batches_log2;
  const int num_blocks =
      (batch_size >> block_batches_log2) + ((batch_size & (block_batches - 1)) != 0);
  sycl::range<3> global(num_blocks, p.num_v_heads, num_v_buckets * block_batches);
  deepklox::nd_launch(queue, global * local, local,
                      RecurrentGdnMtpChunkKernel<T, StateT, GatePolicy, kChunk, Tile,
                                                 kIdentitySlots, kZeroInit, kStateStorePolicy>{
                          p, batch_size, block_batches_log2});
}

// Dispatch over KBucket; callers validate shape, strides, and pointers.
template <bool kMultiToken, typename T, typename StateT, typename GatePolicy,
          bool kIdentitySlots = false>
cutlass::Status recurrent_kernel_launcher(
    sycl::queue& queue,
    RecurrentParams<T, StateT, typename GatePolicy::GateT, typename GatePolicy::DtBiasT> const& p,
    const int batch_size, const bool zero_initial_state = false) {
  auto dispatch = [&](auto tile, auto zero_init) {
    using Tile = decltype(tile);
    constexpr bool kZeroInit = decltype(zero_init)::value;
    constexpr StateMsg kMsg = kMultiToken && std::is_same_v<Tile, DecodeTileMtpVectorized>
                                  ? StateMsg::kVectorizedMtp : StateMsg::kPlain;
    auto launch = [&](auto capture_tag) {
      constexpr bool kCapture = decltype(capture_tag)::value;
      switch (p.head_k_dim / sub_group_size) {
        case 2:
          launch_recurrent<kMultiToken, T, StateT, GatePolicy, 2, Tile, kMsg, kIdentitySlots,
                           kZeroInit, kCapture>(queue, p, batch_size);
          return cutlass::Status::kSuccess;
        case 4:
          launch_recurrent<kMultiToken, T, StateT, GatePolicy, 4, Tile, kMsg, kIdentitySlots,
                           kZeroInit, kCapture>(queue, p, batch_size);
          return cutlass::Status::kSuccess;
        case 8:
          launch_recurrent<kMultiToken, T, StateT, GatePolicy, 8, Tile, kMsg, kIdentitySlots,
                           kZeroInit, kCapture>(queue, p, batch_size);
          return cutlass::Status::kSuccess;
        default:
          return cutlass::Status::kErrorInvalidProblem;
      }
    };
    // The vectorized tile's token loop leaves out the capture stores when nothing is captured.
    if constexpr (kMsg == StateMsg::kVectorizedMtp) {
      if (p.intermediate_states == nullptr && p.per_token_cache_indices == nullptr) {
        return launch(std::false_type{});
      }
    }
    return launch(std::true_type{});
  };
  using Off = std::false_type;
  using On = std::true_type;
  const int64_t heads = static_cast<int64_t>(batch_size) * p.num_v_heads;
  if constexpr (kMultiToken) {
    const bool capture = p.intermediate_states != nullptr || p.per_token_cache_indices != nullptr;
    if constexpr (!kIdentitySlots && std::is_same_v<T, cutlass::bfloat16_t> &&
                  GatePolicy::kTokenMajorGates &&
                  std::is_same_v<typename GatePolicy::DtBiasT, float>) {
      if (!capture && p.has_initial_state == nullptr &&
          p.cache_indices != nullptr && p.head_k_dim == 128 && p.head_v_dim == 128 &&
          (p.num_spec_tokens == 2 || p.num_spec_tokens == 3 || p.num_spec_tokens == 4 ||
           p.num_spec_tokens == 8)) {
        step_dpas::StepDpasParams sp{};
        sp.q = p.q;
        sp.k = p.k;
        sp.v = p.v;
        sp.a = p.a;
        sp.b = p.b;
        sp.A_log = p.A_log;
        sp.dt_bias = p.dt_bias;
        sp.state = p.ssm_state;
        sp.state_in = p.ssm_state_in;
        sp.state_stride = p.ssm_state_stride_0;
        sp.state_in_stride = p.ssm_state_in_stride_0;
        sp.slots = p.cache_indices;
        sp.out_slots = p.out_cache_indices;
        sp.log = nullptr;
        sp.log_stride = 0;
        sp.log_slots = nullptr;
        sp.num_replay = nullptr;
        sp.cu_seqlens = p.query_start_loc;
        sp.out = p.core_attn_out;
        sp.num_k_heads = p.num_k_heads;
        sp.num_v_heads = p.num_v_heads;
        sp.q_scale = (p.q_scale == 0.0f) ? (1.0f / std::sqrt(128.0f)) : p.q_scale;
        sp.use_qk_l2norm = p.use_qk_l2norm;
        sp.disable_state_update = p.disable_state_update;
        constexpr bool kPrecomp = GatePolicy::kPrecomputed;
        constexpr bool kFp32Raw = !kPrecomp && std::is_same_v<typename GatePolicy::GateT, float>;
        if (step_dpas::try_launch_mtp_dpas<StateT, kPrecomp, kFp32Raw>(
                queue, sp, batch_size, p.num_spec_tokens)) {
          return cutlass::Status::kSuccess;
        }
      }
    }
    /* Every slot base the hinted messages touch must be 32 B aligned; kL2Bypass also
     * needs the pools it stores to (ssm_state, intermediate_states) 64 B aligned. */
    auto slot_aligned = [&](const void* ptr, int64_t stride, size_t bytes) {
      return ptr == nullptr || (reinterpret_cast<uintptr_t>(ptr) % bytes == 0 &&
                                (static_cast<size_t>(stride) * sizeof(StateT)) % bytes == 0);
    };
    // The hinted state messages: fp32 state, Dk 128, 32 B aligned slot bases.
    const bool hinted = std::is_same_v<StateT, float> &&
                        p.head_k_dim == kHintedKBucket * sub_group_size &&
                        slot_aligned(p.ssm_state, p.ssm_state_stride_0, kStateSliceBytes) &&
                        slot_aligned(p.ssm_state_in, p.ssm_state_in_stride_0, kStateSliceBytes) &&
                        slot_aligned(p.intermediate_states, p.intermediate_state_stride_0,
                                     kStateSliceBytes);
    bool small_tile = (capture && hinted) || heads <= kMtpSmallTileMaxHeads;
    auto run = [&](auto tile, auto zero_init) {
      using Tile = decltype(tile);
      constexpr bool kZeroInit = decltype(zero_init)::value;
      constexpr bool kSmall512 = std::is_same_v<Tile, DecodeTileSmall512Grf>;
      constexpr bool kSmall = kSmall512 || std::is_same_v<Tile, DecodeTileSmall>;
      if constexpr (kSmall && std::is_same_v<StateT, float>) {
        if (hinted) {
          // A 512 GRF launch has too few heads for the bypass messages: no bypass kernel for it.
          if (kSmall512 || p.num_spec_tokens >= kMtpL2WriteBackMinTokens ||
              heads <= int64_t(kL2WriteBackMaxHeads) * p.num_spec_tokens ||
              !slot_aligned(p.ssm_state, p.ssm_state_stride_0, kStateLineBytes) ||
              !slot_aligned(p.intermediate_states, p.intermediate_state_stride_0,
                            kStateLineBytes)) {
            launch_recurrent<true, T, StateT, GatePolicy, kHintedKBucket, Tile,
                             StateMsg::kL2WriteBack, kIdentitySlots, kZeroInit>(queue, p,
                                                                               batch_size);
          } else if constexpr (!kSmall512) {
            launch_recurrent<true, T, StateT, GatePolicy, kHintedKBucket, Tile,
                             StateMsg::kL2Bypass, kIdentitySlots, kZeroInit>(queue, p,
                                                                            batch_size);
          }
          return cutlass::Status::kSuccess;
        }
      }
      // The 512 GRF copy is only for the hinted messages; no plain-message kernels for it.
      if constexpr (kSmall512) {
        return dispatch(DecodeTileSmall{}, zero_init);
      } else {
        return dispatch(tile, zero_init);
      }
    };
    /* Stateless calls pick their tile by the same rule as calls with a slot table (the bf16
     * chunk form's two-row-block tiles are slot-table only).
     * Zero init exists only with identity slots, so each caller instantiates one
     * kernel per tile (slot table) or two (identity slots). */
    auto run_mtp = [&](auto tile) {
      if constexpr (kIdentitySlots) {
        return zero_initial_state ? run(tile, On{}) : run(tile, Off{});
      } else {
        return run(tile, Off{});
      }
    };
    if constexpr (std::is_same_v<T, cutlass::bfloat16_t> && std::is_same_v<StateT, float>) {
      const int64_t full_subgroups = heads * (p.head_v_dim / DecodeTileMtpVectorized::v_dim_per_sg);
      const int64_t full_state_elements =
          full_subgroups * DecodeTileMtpVectorized::v_dim_per_sg * p.head_k_dim;
      const size_t qk_slice_bytes = (p.head_k_dim / sub_group_size) * sizeof(T);
      const size_t slice_bytes = (p.head_k_dim / sub_group_size) * sizeof(float);
      auto aligned_state = [slice_bytes](const float* base, int64_t stride) {
        return base == nullptr ||
               (reinterpret_cast<uintptr_t>(base) % slice_bytes == 0 &&
                (static_cast<size_t>(stride) * sizeof(float)) % slice_bytes == 0);
      };
      const bool aligned = reinterpret_cast<uintptr_t>(p.q) % qk_slice_bytes == 0 &&
                           reinterpret_cast<uintptr_t>(p.k) % qk_slice_bytes == 0 &&
                           aligned_state(p.ssm_state, p.ssm_state_stride_0) &&
                           aligned_state(p.ssm_state_in, p.ssm_state_in_stride_0) &&
                           aligned_state(p.intermediate_states, p.intermediate_state_stride_0);
      /* The vectorized tile only replaces DecodeTileMtp: a hinted capture launch and a launch
       * of at most kMtpSmallTileMaxHeads keep the small tile below, which is faster than the
       * vectorized one there. So do launches that fill the tile's last wave thinly (see
       * kVectorizedMtpSubgroupsPerXeCore). */
      if constexpr (!kIdentitySlots) {
        const bool chunk_f32 =
            !capture && hinted && aligned && p.query_start_loc == nullptr &&
            p.has_initial_state == nullptr && p.head_v_dim == kMtpChunkF32HeadDim &&
            p.num_spec_tokens >= kMtpChunkF32MinTokens &&
            p.num_spec_tokens <= kMtpChunkF32MaxTokens &&
            heads <= mtp_chunk_f32_max_heads(p.num_spec_tokens);
        /* The fp32 state on DPAS (xe35_recurrent_gated_delta_rule_mtp_chunk.hpp): 7 tokens up
         * to mtp_chunk_dpas_f32_max_heads, 64 B aligned q / k bases and state slots, and a q / k
         * pitch the block-2D loads can hold. */
        auto base_aligned64 = [](const void* ptr) {
          return reinterpret_cast<uintptr_t>(ptr) % kMtpChunkBaseAlign == 0;
        };
        const bool chunk_dpas_f32 =
            !capture && p.query_start_loc == nullptr && p.has_initial_state == nullptr &&
            p.head_k_dim == kMtpChunkHeadDim && p.head_v_dim == kMtpChunkHeadDim &&
            heads <= mtp_chunk_dpas_f32_max_heads(p.num_spec_tokens) && base_aligned64(p.q) &&
            base_aligned64(p.k) &&
            int64_t(p.num_k_heads) * kMtpChunkHeadDim * int64_t(sizeof(T)) <=
                kMtpChunkMaxQkPitchBytes &&
            slot_aligned(p.ssm_state, p.ssm_state_stride_0, kMtpChunkBaseAlign) &&
            slot_aligned(p.ssm_state_in, p.ssm_state_in_stride_0, kMtpChunkBaseAlign);
        if (chunk_dpas_f32) {
          launch_mtp_chunk<T, StateT, GatePolicy, kMtpChunkMaxTokens, DecodeTileMtpChunkF32,
                           kIdentitySlots, false>(queue, p, batch_size);
          return cutlass::Status::kSuccess;
        }
        if (chunk_f32) {
          auto run_chunk = [&](auto tokens) {
            constexpr int kTokens = decltype(tokens)::value;
            if (heads <= kMtpChunkF32KSplitMaxHeads && !p.disable_state_update) {
              launch_mtp_chunk_f32<T, GatePolicy, MtpChunkF32TileKSplit, kTokens>(queue, p,
                                                                                 batch_size);
              return cutlass::Status::kSuccess;
            }
            if constexpr (kTokens == kMtpChunkF32LineStoreTokens) {
              if (!p.disable_state_update &&
                  slot_aligned(p.ssm_state, p.ssm_state_stride_0, kStateLineBytes)) {
                launch_mtp_chunk_f32<T, GatePolicy, MtpChunkF32TileLineStores, kTokens>(
                    queue, p, batch_size);
                return cutlass::Status::kSuccess;
              }
            }
            launch_mtp_chunk_f32<T, GatePolicy, MtpChunkF32TileDefault, kTokens>(queue, p,
                                                                                batch_size);
            return cutlass::Status::kSuccess;
          };
          switch (p.num_spec_tokens) {
            case 2:
              return run_chunk(std::integral_constant<int, 2>{});
            case 3:
              return run_chunk(std::integral_constant<int, 3>{});
            case 4:
              return run_chunk(std::integral_constant<int, 4>{});
            case 5:
              return run_chunk(std::integral_constant<int, 5>{});
            case 6:
              return run_chunk(std::integral_constant<int, 6>{});
            case 7:
              return run_chunk(std::integral_constant<int, 7>{});
            default:
              return run_chunk(std::integral_constant<int, 8>{});
          }
        }
        /* The row-major kernel (see kMtpRowMajorMinTokens): the same launches past the chunk
         * form's head limit. ssm_state is the only pool it stores to, and its kL2Bypass stores
         * need 64 B aligned slots there. */
        const bool row_major =
            !capture && hinted && aligned && p.query_start_loc == nullptr &&
            p.has_initial_state == nullptr && p.num_spec_tokens >= kMtpRowMajorMinTokens &&
            p.num_spec_tokens <= kMtpRowMajorMaxTokens &&
            p.head_v_dim == MtpRowMajorTileWide::v_dim_per_group &&
            slot_aligned(p.ssm_state, p.ssm_state_stride_0, kStateLineBytes);
        if (row_major) {
          auto run_row_major = [&](auto tokens) {
            launch_mtp_row_major<T, GatePolicy, MtpRowMajorTileWide, decltype(tokens)::value>(
                queue, p, batch_size);
            return cutlass::Status::kSuccess;
          };
          switch (p.num_spec_tokens) {
            case 4:
              return run_row_major(std::integral_constant<int, 4>{});
            case 5:
              return run_row_major(std::integral_constant<int, 5>{});
            default:
              return run_row_major(std::integral_constant<int, 6>{});
          }
        }
      }
      if (!(capture && hinted) && heads > kMtpSmallTileMaxHeads && p.num_spec_tokens >= 4 &&
          full_state_elements >= kMinVectorizedMtpStateElements && aligned) {
        using Vec = DecodeTileMtpVectorized;
        const int64_t wave =
            int64_t(xe_core_count_of(queue.get_device())) * kVectorizedMtpSubgroupsPerXeCore;
        // The launch grid's sub-groups: whole work-groups per head, unlike full_subgroups.
        const int64_t launched_subgroups =
            heads * ((p.head_v_dim + Vec::v_dim_per_group - 1) / Vec::v_dim_per_group) *
            Vec::sgs_per_group;
        const WaveFill fill = wave_fill(launched_subgroups, wave, kMtpThinWaveMaxQuarterWaves);
        if (fill.thin_second_wave && hinted &&
            p.num_spec_tokens <= kMtpThinWaveSmallTileMaxTokens) {
          small_tile = true;
        } else if (!fill.half_wave) {
          return run_mtp(Vec{});
        }
      }
    }
    if constexpr (std::is_same_v<StateT, cutlass::bfloat16_t>) {
      /* bf16 state, head_k_dim 128, 16 B aligned slot bases in every pool the launch reads or
       * writes: one d32x4 per lane row slice instead of 2-byte accesses. Four or more tokens on
       * more than kBf16SlicedMtpMaxHeads heads take the vectorized tile, the rest decode's sliced
       * tiles. Stores are L2 write-back, except the slot-table chunk form of up to
       * kMtpChunkShortTokens tokens (kMtpChunkShortStateStore). */
      constexpr size_t kBf16SliceBytes = 8 * sizeof(StateT);
      if (p.head_k_dim == kHintedKBucket * sub_group_size &&
          slot_aligned(p.ssm_state, p.ssm_state_stride_0, kBf16SliceBytes) &&
          slot_aligned(p.ssm_state_in, p.ssm_state_in_stride_0, kBf16SliceBytes) &&
          slot_aligned(p.intermediate_states, p.intermediate_state_stride_0, kBf16SliceBytes)) {
        auto run_bf16 = [&](auto zero_init) {
          constexpr bool kZeroInit = decltype(zero_init)::value;
          if constexpr (std::is_same_v<T, cutlass::bfloat16_t>) {
            /* Chunk form: no per-token capture, head_k_dim = head_v_dim = 128, up to
             * kMtpChunkMaxTokens tokens, 64 B aligned q / k bases and state slots, a q / k
             * token pitch the block-2D loads can hold. */
            auto base_aligned = [](const void* ptr) {
              return reinterpret_cast<uintptr_t>(ptr) % kMtpChunkBaseAlign == 0;
            };
            const int64_t qk_pitch_bytes =
                int64_t(p.num_k_heads) * kMtpChunkHeadDim * int64_t(sizeof(T));
            if (!capture && p.head_k_dim == kMtpChunkHeadDim &&
                p.head_v_dim == kMtpChunkHeadDim && p.num_spec_tokens >= 2 &&
                p.num_spec_tokens <= kMtpChunkMaxTokens && base_aligned(p.q) &&
                base_aligned(p.k) && qk_pitch_bytes <= kMtpChunkMaxQkPitchBytes &&
                slot_aligned(p.ssm_state, p.ssm_state_stride_0, kMtpChunkBaseAlign) &&
                slot_aligned(p.ssm_state_in, p.ssm_state_in_stride_0, kMtpChunkBaseAlign)) {
              // A zero-init launch loads no state: one kernel serves both head ranges.
              using LargeTile = std::conditional_t<kZeroInit, DecodeTileMtpChunkStateL1,
                                                   DecodeTileMtpChunk>;
              if constexpr (!kIdentitySlots) {
                if (p.num_spec_tokens > kMtpChunkShortTokens &&
                    heads >= kMtpChunkRowBlocksMinHeads) {
                  if (heads <= kMtpChunkStateL1MaxHeads) {
                    launch_mtp_chunk<T, StateT, GatePolicy, kMtpChunkMaxTokens,
                                     DecodeTileMtpChunkRowBlocksStateL1, kIdentitySlots,
                                     kZeroInit>(queue, p, batch_size);
                  } else {
                    launch_mtp_chunk<T, StateT, GatePolicy, kMtpChunkMaxTokens,
                                     DecodeTileMtpChunkRowBlocks, kIdentitySlots, kZeroInit>(
                        queue, p, batch_size);
                  }
                  return cutlass::Status::kSuccess;
                }
              }
              if (p.num_spec_tokens <= kMtpChunkShortTokens) {
                constexpr cute::XeStoreCachePolicy kStore =
                    kIdentitySlots ? cute::XeStoreCachePolicy::kDefault : kMtpChunkShortStateStore;
                launch_mtp_chunk<T, StateT, GatePolicy, kMtpChunkShortTokens,
                                 DecodeTileMtpChunkStateL1, kIdentitySlots, kZeroInit, kStore>(
                    queue, p, batch_size);
              } else if (heads <= kMtpChunkStateL1MaxHeads) {
                launch_mtp_chunk<T, StateT, GatePolicy, kMtpChunkMaxTokens,
                                 DecodeTileMtpChunkStateL1, kIdentitySlots, kZeroInit>(
                    queue, p, batch_size);
              } else {
                launch_mtp_chunk<T, StateT, GatePolicy, kMtpChunkMaxTokens, LargeTile,
                                 kIdentitySlots, kZeroInit>(queue, p, batch_size);
              }
              return cutlass::Status::kSuccess;
            }
          }
          if (capture && heads > kBf16CaptureEightRowMinHeads &&
              heads <= kBf16CaptureEightRowMaxHeads) {
            launch_recurrent<true, T, StateT, GatePolicy, kHintedKBucket, DecodeTileBf16,
                             StateMsg::kL2WriteBack, kIdentitySlots, kZeroInit>(queue, p, batch_size);
            return cutlass::Status::kSuccess;
          }
          if constexpr (std::is_same_v<T, cutlass::bfloat16_t>) {
            const int64_t full_state_elements =
                heads * (p.head_v_dim / DecodeTileMtpVectorized::v_dim_per_sg) *
                DecodeTileMtpVectorized::v_dim_per_sg * p.head_k_dim;
            constexpr size_t kQkSlice = 8 * sizeof(T);
            const bool qk_aligned = reinterpret_cast<uintptr_t>(p.q) % kQkSlice == 0 &&
                                    reinterpret_cast<uintptr_t>(p.k) % kQkSlice == 0;
            if (p.num_spec_tokens >= 4 && heads > kBf16SlicedMtpMaxHeads &&
                full_state_elements >= kMinVectorizedMtpStateElements && qk_aligned) {
              if (capture && heads >= kBf16VectorizedLargeMinHeads) {
                launch_recurrent<true, T, StateT, GatePolicy, kHintedKBucket,
                                 DecodeTileMtpVectorizedBf16Large, StateMsg::kVectorizedMtp,
                                 kIdentitySlots, kZeroInit>(queue, p, batch_size);
              } else if (capture) {
                launch_recurrent<true, T, StateT, GatePolicy, kHintedKBucket,
                                 DecodeTileMtpVectorizedBf16, StateMsg::kVectorizedMtp,
                                 kIdentitySlots, kZeroInit>(queue, p, batch_size);
              } else {
                launch_recurrent<true, T, StateT, GatePolicy, kHintedKBucket,
                                 DecodeTileMtpVectorizedBf16, StateMsg::kVectorizedMtp,
                                 kIdentitySlots, kZeroInit, false>(queue, p, batch_size);
              }
              return cutlass::Status::kSuccess;
            }
          }
          if (heads <= kMtpSmallTile512GrfMaxHeads) {
            using SmallTile =
                std::conditional_t<GatePolicy::kPrecomputed, DecodeTileSmallLateGates512Grf,
                                   DecodeTileSmall512Grf>;
            launch_recurrent<true, T, StateT, GatePolicy, kHintedKBucket, SmallTile,
                             StateMsg::kL2WriteBack, kIdentitySlots, kZeroInit>(queue, p, batch_size);
          } else if (heads <= kBf16SmallTileMaxHeads) {
            using SmallTile = std::conditional_t<GatePolicy::kPrecomputed, DecodeTileSmallLateGates,
                                                 DecodeTileSmall>;
            launch_recurrent<true, T, StateT, GatePolicy, kHintedKBucket, SmallTile,
                             StateMsg::kL2WriteBack, kIdentitySlots, kZeroInit>(queue, p, batch_size);
          } else {
            launch_recurrent<true, T, StateT, GatePolicy, kHintedKBucket, DecodeTileBf16,
                             StateMsg::kL2WriteBack, kIdentitySlots, kZeroInit>(queue, p, batch_size);
          }
          return cutlass::Status::kSuccess;
        };
        if constexpr (kIdentitySlots) {
          return zero_initial_state ? run_bf16(On{}) : run_bf16(Off{});
        } else {
          return run_bf16(Off{});
        }
      }
    }
    if (small_tile && hinted && heads <= kMtpSmallTile512GrfMaxHeads) {
      return run_mtp(DecodeTileSmall512Grf{});
    }
    if constexpr (std::is_same_v<StateT, float>) {
      if (!small_tile && p.num_spec_tokens == 1 && p.head_k_dim == 128 &&
          heads > kMtp512GrfMinHeads) {
        // num_spec_tokens == 1 bounds every sequence to one token for the
        // prefill and rectangular callers; public varlen MTP only caps capture
        // with it. Only K 128 runs at 512 GRF: launch it directly, not through
        // the K switch.
        auto launch_512 = [&](auto zero_init) {
          launch_recurrent<true, T, StateT, GatePolicy, kHintedKBucket,
                           DecodeTileMtp512Grf, StateMsg::kPlain,
                           kIdentitySlots, decltype(zero_init)::value>(
              queue, p, batch_size);
          return cutlass::Status::kSuccess;
        };
        if constexpr (kIdentitySlots) {
          return zero_initial_state ? launch_512(On{}) : launch_512(Off{});
        } else {
          return launch_512(Off{});
        }
      }
    }
    return small_tile ? run_mtp(DecodeTileSmall{}) : run_mtp(DecodeTileMtp{});
  } else {
    // bf16 state d32x4 path: every lane slice (and so every slot base) must be 16 B aligned.
    auto slots_aligned = [&p](size_t bytes) {
      return reinterpret_cast<uintptr_t>(p.ssm_state) % bytes == 0 &&
             (static_cast<size_t>(p.ssm_state_stride_0) * sizeof(StateT)) % bytes == 0;
    };
    const bool bf16_hinted = std::is_same_v<StateT, cutlass::bfloat16_t> &&
                             p.head_k_dim == 128 && slots_aligned(8 * sizeof(StateT));
    /* In waves of DecodeTileBf16 (one sub-group per v_dim_per_sg state rows): a thin last wave
     * (more than one, at most 1.5 waves) of whole DecodeTileBf16Rows16 work-groups takes that
     * tile, which fits in one wave; other thin waves and at most half a wave take the four-row
     * tile. */
    const WaveFill fill =
        bf16_hinted ? wave_fill(heads * ((p.head_v_dim + DecodeTileBf16::v_dim_per_sg - 1) /
                                         DecodeTileBf16::v_dim_per_sg),
                                int64_t(xe_core_count_of(queue.get_device())) *
                                    kSubgroupsPerXeCore128Grf,
                                kBf16DecodeThinWaveMaxQuarterWaves)
                    : WaveFill{false, false};
    const bool rows16 =
        fill.thin_second_wave && p.head_v_dim % DecodeTileBf16Rows16::v_dim_per_group == 0;
    if constexpr (!kIdentitySlots && std::is_same_v<T, cutlass::bfloat16_t>) {
      if (!rows16 && try_launch_gdn_decode_slm_rmw<StateT, GatePolicy>(queue, p, batch_size)) {
        return cutlass::Status::kSuccess;
      }
    }
    // The single-token hinted kernel, with kAlignedQkv when every lane's q / k slice and every
    // sub-group's v rows are whole and at aligned addresses.
    auto launch_hinted = [&](auto tile, auto msg) {
      using Tile = decltype(tile);
      if constexpr (sizeof(T) == 2) {
        constexpr size_t kQkSliceBytes = kHintedKBucket * sizeof(T);
        constexpr size_t kVRowsBytes = Tile::v_dim_per_sg * sizeof(T);
        if (reinterpret_cast<uintptr_t>(p.q) % kQkSliceBytes == 0 &&
            reinterpret_cast<uintptr_t>(p.k) % kQkSliceBytes == 0 &&
            reinterpret_cast<uintptr_t>(p.v) % kVRowsBytes == 0 &&
            p.head_v_dim % Tile::v_dim_per_sg == 0) {
          return launch_recurrent<false, T, StateT, GatePolicy, kHintedKBucket, Tile,
                                  decltype(msg)::value, false, false, true, true>(queue, p,
                                                                                  batch_size);
        }
      }
      launch_recurrent<false, T, StateT, GatePolicy, kHintedKBucket, Tile, decltype(msg)::value,
                       false, false, true, false>(queue, p, batch_size);
    };
    using WriteBack = std::integral_constant<StateMsg, StateMsg::kL2WriteBack>;
    using Bypass = std::integral_constant<StateMsg, StateMsg::kL2Bypass>;
    if constexpr (std::is_same_v<StateT, float>) {
      /* XE_LOAD d32x8 path: every lane slice (and so every slot base) must be 32 B aligned.
       * kL2Bypass stores need whole 64 B lines, so 64 B aligned slot bases: at 32 mod 64 every
       * line of a row is split between two lanes and written a half at a time. Those pools
       * take the plain path above the write-back head limit. */
      auto aligned = [&](size_t bytes) {
        return reinterpret_cast<uintptr_t>(p.ssm_state) % bytes == 0 &&
               (static_cast<size_t>(p.ssm_state_stride_0) * sizeof(float)) % bytes == 0;
      };
      if (p.head_k_dim == kHintedKBucket * sub_group_size && aligned(kStateSliceBytes) &&
          (heads <= kL2WriteBackMaxHeads || aligned(kStateLineBytes))) {
        // The 128-thread tile wins at every size on this path. Only the small write-back launches
        // take the one-message q / k / v loads: the larger L2-uncached ones run slower with them.
        if (heads <= kL2WriteBackMaxHeads) {
          launch_hinted(DecodeTileSmall{}, WriteBack{});
        } else {
          launch_recurrent<false, T, StateT, GatePolicy, kHintedKBucket, DecodeTileSmall,
                           StateMsg::kL2Bypass>(queue, p, batch_size);
        }
        return cutlass::Status::kSuccess;
      }
    }
    if constexpr (std::is_same_v<StateT, cutlass::bfloat16_t>) {
      // A sub-group's 16 slices are contiguous, 256 B: whole 64 B lines only from a 64 B
      // aligned slot. The L2-uncached stores need that, the other slots take write-back stores.
      if (bf16_hinted) {
        const bool write_back =
            heads <= kBf16L2WriteBackMaxHeads || !slots_aligned(kStateLineBytes);
        // The tile, and the write-back and the L2-uncached messages it takes.
        auto launch_bf16 = [&](auto tile, auto write_back_msg, auto bypass_msg) {
          write_back ? launch_hinted(tile, write_back_msg) : launch_hinted(tile, bypass_msg);
        };
        using WriteBackLookahead =
            std::integral_constant<StateMsg, StateMsg::kL2WriteBackLookahead>;
        using BypassLookahead = std::integral_constant<StateMsg, StateMsg::kL2BypassLookahead>;
        // Work-groups of DecodeTileBf16; the lookahead takes whole ones only (the measured shapes).
        const int64_t items =
            heads * ((p.head_v_dim + DecodeTileBf16::v_dim_per_group - 1) /
                     DecodeTileBf16::v_dim_per_group);
        if (rows16) {
          launch_bf16(DecodeTileBf16Rows16{}, WriteBack{}, Bypass{});
        } else if (fill.half_wave || fill.thin_second_wave) {
          launch_bf16(DecodeTileSmall{}, WriteBack{}, Bypass{});
        } else if (items > kBf16LookaheadMinItems &&
                   p.head_v_dim % DecodeTileBf16::v_dim_per_group == 0) {
          launch_bf16(DecodeTileBf16{}, WriteBackLookahead{}, BypassLookahead{});
        } else {
          launch_bf16(DecodeTileBf16{}, WriteBack{}, Bypass{});
        }
        return cutlass::Status::kSuccess;
      }
    }
    const bool small = heads < kSmallDecodeHeads;
    return small ? dispatch(DecodeTileSmall{}, Off{}) : dispatch(DecodeTileLarge{}, Off{});
  }
}

// ---- host-side argument helpers shared by the decode and MTP launchers ----

// Contiguous slot size; int64 so the MTP stride check cannot overflow.
template <typename Args>
inline int64_t min_state_stride(Args const& args) {
  return static_cast<int64_t>(args.num_v_heads) * args.head_v_dim * args.head_k_dim;
}

// Validate required pointers; precomputed gates do not require A_log/dt_bias.
template <typename GatePolicy, typename Args>
inline bool has_required_pointers(Args const& args) {
  const bool gate_params = GatePolicy::kPrecomputed || (args.A_log && args.dt_bias);
  return args.q && args.k && args.v && args.beta_logits && args.a && gate_params &&
         args.core_attn_out && args.ssm_state;
}

// Fields both argument structs carry; MTP-only fields stay zero for decode.
template <typename T, typename StateT, typename GateT, typename DtBiasT, typename Args>
inline void fill_common_params(RecurrentParams<T, StateT, GateT, DtBiasT>& p, Args const& args) {
  p.q = static_cast<const T*>(args.q);
  p.k = static_cast<const T*>(args.k);
  p.v = static_cast<const T*>(args.v);
  p.b = static_cast<const GateT*>(args.beta_logits);
  p.a = static_cast<const GateT*>(args.a);
  p.A_log = args.A_log;
  p.dt_bias = static_cast<const DtBiasT*>(args.dt_bias);
  p.cache_indices = args.cache_indices;
  p.has_initial_state = args.has_initial_state;
  p.core_attn_out = static_cast<T*>(args.core_attn_out);
  p.ssm_state = static_cast<StateT*>(args.ssm_state);
  p.ssm_state_stride_0 = args.ssm_state_stride_0;
  p.total_seqlen = args.total_seqlen;
  p.num_k_heads = args.num_k_heads;
  p.head_k_dim = args.head_k_dim;
  p.num_v_heads = args.num_v_heads;
  p.head_v_dim = args.head_v_dim;
}

}  // namespace deepklox::gdn::detail::recurrent

namespace deepklox::gdn {

/// Validate GDNDecodeArguments and submit decode. See the public header for contracts.
template <typename T, typename StateT, typename GatePolicy>
inline cutlass::Status recurrent_gated_delta_rule_launch(sycl::queue& queue,
                                                         GDNDecodeArguments const& args) {
  using GateT = typename GatePolicy::GateT;
  using DtBiasT = typename GatePolicy::DtBiasT;

  // Exactly one token per batch; only both zero is a valid no-op.
  if (args.batch_size < 0 || args.total_seqlen < 0 || args.total_seqlen != args.batch_size) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  if (args.batch_size == 0) {
    return cutlass::Status::kSuccess;
  }
  if (!is_supported_gdn_decode_shape(args.batch_size, args.num_v_heads, args.num_k_heads,
                                     args.head_k_dim, args.head_v_dim)) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  if (args.ssm_state_stride_0 < detail::recurrent::min_state_stride(args)) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  // 0 selects the default; negative or NaN is rejected.
  if (!(args.q_scale >= 0.0f)) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  if (!detail::recurrent::has_required_pointers<GatePolicy>(args) ||
      args.cache_indices == nullptr) {
    return cutlass::Status::kErrorInvalidProblem;
  }

  detail::recurrent::RecurrentParams<T, StateT, GateT, DtBiasT> p{};
  detail::recurrent::fill_common_params(p, args);
  p.out_cache_indices = args.out_cache_indices;
  p.q_scale = args.q_scale;
  p.use_qk_l2norm = args.use_qk_l2norm;

  return detail::recurrent::recurrent_kernel_launcher</*kMultiToken=*/false, T, StateT,
                                                      GatePolicy>(queue, p, args.batch_size);
}

/// Validate GDNDecodeMtpArguments and submit decode MTP. See the public header for contracts.
template <typename T, typename StateT, typename GatePolicy, bool kIdentitySlots>
inline cutlass::Status recurrent_gated_delta_rule_mtp_launch(sycl::queue& queue,
                                                            GDNDecodeMtpArguments const& args) {
  using GateT = typename GatePolicy::GateT;
  using DtBiasT = typename GatePolicy::DtBiasT;

  if (args.batch_size < 0 || args.total_seqlen < 0) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  if (args.batch_size == 0 && args.total_seqlen == 0) {
    return cutlass::Status::kSuccess;
  }
  if (!is_supported_gdn_decode_mtp_shape(args.batch_size, args.num_spec_tokens, args.num_v_heads,
                                         args.num_k_heads, args.head_k_dim, args.head_v_dim)) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  // Rectangular mode fixes the token count; varlen offsets are the caller's to bound.
  if (args.query_start_loc == nullptr &&
      static_cast<int64_t>(args.batch_size) * args.num_spec_tokens != args.total_seqlen) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  const int64_t min_state_stride = detail::recurrent::min_state_stride(args);
  if (args.ssm_state_stride_0 < min_state_stride) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  if (args.intermediate_states != nullptr && args.per_token_cache_indices != nullptr) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  if (args.ssm_state_in != nullptr && args.ssm_state_in_stride_0 < min_state_stride) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  if (args.intermediate_states != nullptr &&
      args.intermediate_state_stride_0 < min_state_stride * args.num_spec_tokens) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  // 0 selects the default; negative or NaN is rejected.
  if (!(args.q_scale >= 0.0f)) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  if (!detail::recurrent::has_required_pointers<GatePolicy>(args)) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  // Identity slots take no table and capture no per-token states; a slot table takes no zero init.
  if ((args.cache_indices == nullptr) != kIdentitySlots ||
      (args.zero_initial_state && !kIdentitySlots) ||
      (kIdentitySlots &&
       (args.intermediate_states != nullptr || args.per_token_cache_indices != nullptr))) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  // Varlen with every sequence empty: nothing to write.
  if (args.total_seqlen == 0) {
    return cutlass::Status::kSuccess;
  }

  detail::recurrent::RecurrentParams<T, StateT, GateT, DtBiasT> p{};
  detail::recurrent::fill_common_params(p, args);
  p.query_start_loc = args.query_start_loc;
  p.out_cache_indices = args.out_cache_indices;
  p.per_token_cache_indices = args.per_token_cache_indices;
  p.intermediate_states = static_cast<StateT*>(args.intermediate_states);
  p.intermediate_state_stride_0 = args.intermediate_state_stride_0;
  p.ssm_state_in = static_cast<const StateT*>(args.ssm_state_in);
  p.ssm_state_in_stride_0 = args.ssm_state_in_stride_0;
  p.num_spec_tokens = args.num_spec_tokens;
  p.q_scale = args.q_scale;
  p.use_qk_l2norm = args.use_qk_l2norm;
  p.intermediate_by_pool = args.intermediate_by_pool;
  p.disable_state_update = args.disable_state_update;

  return detail::recurrent::recurrent_kernel_launcher</*kMultiToken=*/true, T, StateT,
                                                      GatePolicy, kIdentitySlots>(
      queue, p, args.batch_size, args.zero_initial_state);
}

}  // namespace deepklox::gdn
