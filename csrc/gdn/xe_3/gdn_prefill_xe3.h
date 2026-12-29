/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include <optional>
#include <string>

#include <ATen/ATen.h>
#include <sycl/sycl.hpp>

#include "../../namespace_config.h"
#include "../common/gdn_seq_offsets.h"
#include "../kernels/gdn_attention/xe35_single_launch_prefill.hpp"
#include "../kernels/gdn_decode/xe35_recurrent_gated_delta_rule.hpp"

/* Xe3p backend of the DeepKlox GDN prefill op. Both entry points keep the op's
 * name, chunk_gated_delta_rule.
 *
 * The adapter includes the chunkwise launcher in csrc/gdn/kernels/gdn_attention
 * and drives it through its vLLM-layout gate form -- token-major g/beta (or raw a/b under
 * fused gating), a separate cumsum workspace so neither is written, and an
 * explicit scale.
 *
 * Call flow. deepklox.chunk_gated_delta_rule (deepklox/gdn_interface.py) checks
 * its arguments, and _chunk_prefill_unsupported_reason raises
 * NotImplementedError for anything outside this backend. It then calls
 * _C.chunk_gated_delta_rule in csrc/gdn/gdn_prefill.cpp, which, under a
 * DeviceGuard on q:
 *   1. validates shapes, dtypes and devices, and allocates `output` and
 *      `output_state` when the caller did not pass them;
 *   2. gathers the initial state by initial_state_indices, so it arrives here
 *      ordered by sequence, with a negative index already zeroed;
 *   3. resolves `scale`, with 0 meaning 1/sqrt(K);
 *   4. under fused gating, upcasts the raw a/b to fp32 and builds FusedGating;
 *   5. TORCH_CHECKs can_run_chunk_gated_delta_rule;
 *   6. selects recurrent or chunked prefill on the current stream's queue.
 *      The chunked prefill runs the single launch or the two launches, as
 *      the rules at chunk_gated_delta_rule below decide.
 *
 * Contract, in the terms of the test reference, blockwise_delta_rule in
 * tests/gdn/reference_delta_rule.py:
 *   q, k        [T, Hk, K] bf16; Hq == Hk; K at most 192. Already
 *               L2-normalized, unless use_qk_l2norm. The chunked kernel applies
 *               row norm factors; the recurrent kernel normalizes in registers.
 *               Neither writes q/k.
 *   v           [T, Hv, V] bf16; Hv a multiple of Hk; K and V multiples of 64.
 *   g           [T, Hv] fp32, the exp-space decay in (0, 1] that the
 *               reference calls alpha. Under fused gating, the raw a instead.
 *   beta        [T, Hv] fp32, post-sigmoid. Under fused gating, the raw b.
 *   cu_seqlens  [N + 1] int64, non-decreasing over exactly [0, T], any
 *               lengths. Only the kernels read it, so the host never syncs
 *               on it, and it is not checked here: the Python wrapper checks
 *               it when given cu_seqlens_cpu. A single sequence is taken to be
 *               [0, T] and its values are never read. For a batch, launch 1
 *               guards only the end and the padded total: a last entry other
 *               than T runs every sequence as empty, leaving output unwritten
 *               and final_state at the initial state. A nonzero start leaves
 *               the leading output rows unwritten, and a decreasing entry is
 *               undefined: sequences overlap, or one ends past T and its rows
 *               are read and written out of bounds.
 *   output      [T, Hv, V] bf16. `scale` multiplies the output only, as the
 *               reference's scale_factor does.
 *   final_state [N, Hv, V, K] fp32 or bf16 (held in fp32, rounded once at the
 *               final store), the state after the last chunk, starting
 *               from initial_state when given and from zeros otherwise.
 *               initial_state is only read, in final_state's dtype. The
 *               reference keeps its state as [N, H, K, V], so the tests
 *               compare against its transpose(-1, -2).
 * Neither g nor beta is written. */

namespace FLASH_NAMESPACE::gdn_xe3 {

/* The state dtypes the prefill ops take: float32 or bfloat16. One definition
 * for every check of them (chunk_gated_delta_rule, and the with_conv op for an
 * empty batch too). */
bool state_dtype_supported(const at::Tensor& state);

/* How many kernel launches a prefill op may use: kAuto lets the adapter pick
 * (the tiny-prefill recurrent route, the single launch or the two launches,
 * by the rules at chunk_gated_delta_rule); kSingle forces the single-launch
 * kernel and kTwo the two chunk launches, and both raise where the forced
 * route cannot run the problem. */
enum class PrefillLaunches { kAuto, kSingle, kTwo };

/* "auto", "single" or "two"; raises on any other name. */
PrefillLaunches parse_prefill_launches(const std::string& launch_mode);

/* Present means the prefill kernels derive the gates themselves: `g` and `beta`
 * then carry the raw `a`/`b` projections and no gate tensor is materialized. */
struct FusedGating {
  at::Tensor A_log;    // [num_v_heads] fp32
  at::Tensor dt_bias;  // [num_v_heads] fp32
  float softplus_beta;
  float softplus_threshold;
};

/* State checkpoints in FlashInfer's layout: the state of sequence b after each
 * `every` of its tokens, the j-th (from 0) at row cu_starts[b] + j of `state`,
 * for rows in [0, state.size(0)) below cu_starts[b + 1]. The SmallBatch v2
 * prefill, the single launch and the two launches store them at chunk ends, so
 * `every` is a multiple of kPrefillCheckpointAlignment; the recurrent route
 * stores none, so a request takes it only when the call holds fewer tokens
 * than `every`. */
struct PrefillCheckpoints {
  at::Tensor state;      // [rows, num_v_heads, V, K] fp32 (bf16 with a bf16 state), contiguous
  at::Tensor cu_starts;  // [num_seqs + 1] int64, contiguous
  int64_t every;
};
inline constexpr int64_t kPrefillCheckpointAlignment = 64;  // the chunk size
inline constexpr int64_t kPrefillCheckpointHeadSize = 128;  // K of the storing instances

/* Whether chunk_gated_delta_rule can run this problem. Only metadata is read,
 * never cu_seqlens' values. */
bool can_run_chunk_gated_delta_rule(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& g,
    const at::Tensor& beta,
    const at::Tensor& cu_seqlens,
    const at::Tensor& output_state,
    bool use_qk_l2norm,
    const std::optional<FusedGating>& gating = std::nullopt);

/* The chunked prefill: one launch of the kernel in
 * csrc/gdn/kernels/gdn_attention/xe35_single_launch_prefill*.hpp, or the two
 * launches above. The adapter alone picks: it runs the single launch only
 * where every rule below holds, and the two launches otherwise:
 *   1. the tiny-prefill recurrent route, chosen before this call, has not
 *      taken the problem (a checkpointed one only when the call holds fewer
 *      tokens than the interval);
 *   2. the kernel covers the tensors: K = V = 128, bf16 q/k/v and output,
 *      dense tensors and state slots, 64 B lines (checkpoint rows included),
 *      the pool stride rules, the kernel's int index limits, the 2D block
 *      pitch and height, and a device with the SLM and work-group size the
 *      kernel needs (single_launch_plan below lists them);
 *   3. Hv / Hk is 2, 3, 4 or 8 (2, 4 or 8 with bf16 checkpoint rows);
 *   4. prefill_pays_off (xe35_single_launch_prefill.hpp) holds: the problem
 *      fills the device, starts from an initial state, and lies in a shape
 *      class where the single launch was measured faster: a (state dtype,
 *      K heads, V/K ratio, gating) family of its table, outside the classes
 *      carved out of those families (sequences shorter than the family's
 *      shortest measured mean or, where it has one, longer than its longest,
 *      many short sequences, many short-to-medium sequences with an fp32
 *      state, many very short sequences with a bf16 state at Hk 8 and V/K
 *      ratio 3, calls of 131072 tokens or more at V/K ratio 8 unless they
 *      hold at most 524288 tokens and max_seqlen gives a longest sequence of
 *      at most 4096 tokens, many longer sequences with a bf16 state at V/K
 *      ratio 8, one sequence, or two long ones, with a bf16 state, Hk 8, V/K
 *      ratio 4 and fused gating, and, where max_seqlen gives the longest
 *      sequence, batches whose longest sequence is more than a third longer
 *      than the mean). Every other problem, tied, slower or never measured,
 *      stays on the two launches.
 *      max_seqlen is the longest sequence's tokens where the caller knows it,
 *      and 0 or less where it does not; the mean length then decides alone.
 *      The op passes T for one sequence and, for a batch, from
 *      cu_seqlens_cpu, the longest length in the host offsets, or -1
 *      without host offsets or when a sequence of the batch is empty. Such a
 *      batch is routed by its mean length alone, however uneven its lengths.
 *
 * kSingle skips rules 1 and 4 and raises where rules 2-3 fail, or where
 * initial_state's stride differs from final_state's (the copy that aligns
 * them is one more launch). kTwo skips rules 1 to 4.
 *
 * A ragged batch the single launch rejects may be split, given host_starts
 * (cu_seqlens as a contiguous int64 host tensor, same values): one long
 * sequence at either end runs the two launches on a pool stream at the
 * current stream's priority, joined back by an event, while the other
 * sequences run the single launch on part of the Xe-cores. Only under kAuto,
 * on the tuned Xe-core count, for an fp32 state, either gating, 8 K heads at V/K
 * ratio 3, and lengths in the ranges find_ragged_split lists; never with
 * checkpoints or while the queue records a graph.
 *
 * The route depends only on shapes, dtypes, alignment, the device,
 * max_seqlen, the launch mode and host_starts, and a recording queue never
 * splits, so a captured XPU graph replays the route it was captured with. A
 * split and an unsplit run of the same batch differ in rounding, so eager and
 * captured calls, or calls with and without host_starts, can differ that way. */
void chunk_gated_delta_rule(
    sycl::queue& queue,
    at::Tensor& output,
    at::Tensor& final_state,
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& g,
    const at::Tensor& beta,
    const std::optional<at::Tensor>& initial_state,
    const at::Tensor& cu_seqlens,
    bool use_qk_l2norm,
    float scale,
    const std::optional<FusedGating>& gating = std::nullopt,
    int64_t max_seqlen = 0,
    const std::optional<PrefillCheckpoints>& checkpoints = std::nullopt,
    PrefillLaunches launches = PrefillLaunches::kAuto,
    const std::optional<at::Tensor>& host_starts = std::nullopt);

/* The single-launch decision of chunk_gated_delta_rule (rules 2 to 4 above,
 * or rules 2 and 3 alone when !require_pays_off): the kernel's arguments when
 * the problem goes to the single launch, or nullopt for the two launches.
 * The caller launches the result with
 * deepklox::gdn::single_launch::launch_prefill.
 *
 * Covered: K = V = 128; Hv / Hk of 2, 3, 4 or 8; Hv up to 65535; an fp32
 * or a bf16 state (held in fp32 in the kernel, a bf16 final state rounded
 * once, at its store, as on the two launches); a bf16 output; dense q, k, v,
 * g, beta and output, and dense state slots; q,
 * k, v, the output and both state pools on 64 B lines, with the pool stride
 * at least one slot (Hv * V * K) and a whole number of lines; T, N * Hv and
 * T * Hv within int, and T below 2^24 (the q/k 2D block height);
 * a device with the SLM and the work-group size the kernel needs (checked
 * once per device). The results match the two-launch path's to the test
 * tolerances, not bit for bit, since the two round to bf16 at different
 * points.
 *
 * Not affected: the recurrent route for tiny prefills, which is chosen before
 * this call, and chunk_gated_delta_rule_with_conv.
 *
 * The arguments are chunk_gated_delta_rule's after its own preparation:
 * query_start_loc is null for a single sequence, and initial_state is null
 * when it was copied into final_state, with carries_state still true. The
 * kernel stores the checkpoints when it takes the problem; checkpoint rows
 * off a 64 B line, and bf16 rows at V/K ratio 3, keep the two launches. */
std::optional<deepklox::gdn::single_launch::PrefillArguments>
single_launch_plan(
    sycl::queue& queue,
    at::Tensor& output,
    at::Tensor& final_state,
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& g,
    const at::Tensor& beta,
    int64_t batch_size,
    int64_t max_seqlen,
    const std::optional<at::Tensor>& query_start_loc,
    const std::optional<at::Tensor>& initial_state,
    bool carries_state,
    bool qk_prenormalized,
    float scale,
    const std::optional<FusedGating>& gating,
    const std::optional<PrefillCheckpoints>& checkpoints = std::nullopt,
    bool require_pays_off = true,
    /* If set: where the problem is covered and fails prefill_pays_off only on
     * the length balance, its arguments with max_seqlen 0. */
    std::optional<deepklox::gdn::single_launch::PrefillArguments>*
        balance_rejected = nullptr);

/* The causal conv1d and the chunked prefill in one call, over
 * chunk_gdn_with_conv_launch (csrc/gdn/kernels/gdn_attention/
 * xe35_chunk_causal_conv1d_kernels.hpp). conv_in_chunk_kernels selects
 * ConvPlacement::kChunkKernels: launch 1 convolves q/k and launch 2 v, so two
 * launches in all and v never goes through memory. The launcher runs the
 * separate conv instead wherever that cannot run or would lose (conv width
 * above 4, head_k_dim above 128, a mixed_qkv row that is not a 64 B multiple,
 * or too little parallel work for the in-kernel conv); see
 * GDNConvArguments::placement. kSeparateKernel is causal_conv1d_fn then
 * chunk_gated_delta_rule under fused gating and in-kernel L2 norm.
 *
 * Contract, beyond causal_conv1d_fn's (split, no norm) and
 * chunk_gated_delta_rule's:
 *   x            [dim, T] logical, vLLM's mixed_qkv.transpose(0, 1).
 *   mixed_ba     [T, 2 * Hv] bf16 contiguous, raw b for every v-head then raw
 *                a, vLLM's in_proj_ba output. Gating is always fused.
 *   conv_states  [pool, dim, W - 1] bf16 or float32 with channel stride 1,
 *                rolled in place as causal_conv1d_fn's (a float32 history is
 *                read rounded to bf16, the inputs written back exactly).
 *   cache_indices conv_states slot per sequence, int32, nullopt = slot i. No
 *                PAD_SLOT_ID: the chunk kernels take no pad slots.
 *   has_initial_state gates the conv history and the SSM state alike;
 *                nullopt means every sequence continues both.
 *   initial_state, final_state  as chunk_gated_delta_rule's, fp32.
 * total_virtual is the sum of the sequence lengths each padded to a chunk
 * multiple, or -1 for a bound that needs no host lengths. max_seqlen is
 * the longest sequence's length, or -1. q/k are always
 * L2-normalized in the kernel and `scale` folded into q. round_v
 * is GDNConvArguments::round_v: true keeps the result bit-identical to the
 * separate conv's v.
 *
 * max_seqlen is the longest sequence's tokens where the host knows them (T
 * for one sequence), and -1 otherwise.
 *
 * launches: kAuto with conv_in_chunk_kernels and round_v first tries
 * causal_conv1d_fn followed by the recurrent kernel, where the problem's
 * conv_then_prefill_cell allows it and can_run_chunk_gated_delta_rule_recurrent
 * takes max_seqlen, or by the single
 * launch, where single_launch_plan covers the problem and
 * conv_then_prefill_pays_off (gdn_prefill_xe3.cpp) holds, or runs the conv
 * inside the single launch where conv_in_single_launch_pays_off
 * (gdn_prefill_single_launch_conv_xe3.h) holds; it decides before the conv
 * runs. Every other problem runs as above. kTwo needs
 * conv_in_chunk_kernels and raises where the in-kernel conv would fall back to
 * the separate conv (a third launch). kSingle runs causal_conv1d_fn followed
 * by the single launch and raises where single_launch_plan does not cover the
 * problem. */
bool can_run_chunk_gated_delta_rule_with_conv(
    const at::Tensor& x,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias,
    const at::Tensor& mixed_ba,
    const at::Tensor& conv_states,
    const at::Tensor& query_start_loc,
    const HostSeqOffsets& host_offsets,
    const at::Tensor& output_state,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    const FusedGating& gating);

void chunk_gated_delta_rule_with_conv(
    sycl::queue& queue,
    at::Tensor& output,
    at::Tensor& final_state,
    const at::Tensor& x,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& weight_tap_major,
    const std::optional<at::Tensor>& bias,
    const at::Tensor& mixed_ba,
    at::Tensor& conv_states,
    const std::optional<at::Tensor>& cache_indices,
    const std::optional<at::Tensor>& has_initial_state,
    const at::Tensor& query_start_loc,
    const std::optional<at::Tensor>& initial_state,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    bool use_silu,
    float scale,
    const FusedGating& gating,
    bool conv_in_chunk_kernels,
    bool round_v,
    int64_t total_virtual,
    int64_t max_seqlen,
    int64_t longest_seqlen,
    PrefillLaunches launches = PrefillLaunches::kAuto);

/* Tiny prefills use MTP to avoid two launches and chunk padding. The chunked
 * path costs about the same from 1 to 64 tokens, while MTP grows with every
 * token. The default cutoff depends on the total v heads (sequences x v
 * heads), on whether the chunked path would take the single launch
 * (single_launch_plan), on whether there is an initial state, on the state
 * dtype and on whether the gating is fused (kRecurrentTotalHeadsBuckets in
 * gdn_prefill_xe3.cpp).
 * DEEPKLOX_GDN_PREFILL_RECURRENT_MAX_T sets one cutoff for every case (0
 * disables, capped at kPrefillRecurrentMaxTokensLimit). max_seqlen is the
 * longest sequence; -1 keeps the chunked path. Callers must first pass
 * can_run_chunk_gated_delta_rule and ensure all sequences are nonempty, and
 * pass the arguments they would give chunk_gated_delta_rule.
 * has_initial_state ([num_seqs] bool, or null) starts the sequences where it
 * is false from zeros. */
inline constexpr int kPrefillRecurrentMaxTokensLimit =
    deepklox::gdn::kMaxSpecTokens;

int prefill_recurrent_max_tokens(
    int64_t total_heads,
    at::ScalarType state_dtype,
    bool fused_gating,
    bool chunk_single_launch,
    bool has_initial_state);

bool can_run_chunk_gated_delta_rule_recurrent(
    sycl::queue& queue,
    const at::Tensor& output,
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& g,
    const at::Tensor& beta,
    const std::optional<at::Tensor>& initial_state,
    const at::Tensor& output_state,
    const at::Tensor& cu_seqlens,
    int64_t num_seqs,
    int64_t max_seqlen,
    bool use_qk_l2norm,
    float scale,
    const std::optional<FusedGating>& gating = std::nullopt);

void chunk_gated_delta_rule_recurrent(
    sycl::queue& queue,
    at::Tensor& output,
    at::Tensor& final_state,
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& g,
    const at::Tensor& beta,
    const std::optional<at::Tensor>& initial_state,
    const at::Tensor& cu_seqlens,
    int64_t max_seqlen,
    bool use_qk_l2norm,
    float scale,
    const std::optional<FusedGating>& gating = std::nullopt,
    const bool* has_initial_state = nullptr);

} // namespace FLASH_NAMESPACE::gdn_xe3
