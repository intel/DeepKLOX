/******************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Xe3p backend of the DeepKlox GDN prefill op, chunk_gated_delta_rule in
 * csrc/gdn/gdn_prefill.cpp: the ATen adapter over the chunkwise device kernels
 * in csrc/gdn/kernels/gdn_attention/xe35_chunk_gated_delta_rule_kernels.hpp. See
 * gdn_prefill_xe3.h for the call flow and the contract.
 ******************************************************************************/

#include <algorithm>
#include <array>
#include <cstdlib>
#include <initializer_list>
#include <iterator>

#include <c10/core/StreamGuard.h>
#include <c10/xpu/XPUEvent.h>
#include <c10/xpu/XPUStream.h>

#include <sycl/sycl.hpp>
#include <torch/all.h>

#include "cutlass/bfloat16.h"

#include "gdn_conv_xe3.h"
#include "gdn_decode_xe3.h"
#include "gdn_instances_xe3.h"
#include "gdn_prefill_xe3.h"
#include "utils.h"
#include "gdn/kernels/gdn_attention/xe35_chunk_causal_conv1d_kernels.hpp"
#include "gdn/kernels/gdn_attention/xe35_chunk_gated_delta_rule_kernels.hpp"

namespace FLASH_NAMESPACE::gdn_xe3 {

/* An fp32 or bf16 state: the kernels hold it in fp32 registers and round it
 * once, at the final store. */
bool state_dtype_supported(const at::Tensor& state) {
  return state.scalar_type() == at::kFloat ||
      state.scalar_type() == at::kBFloat16;
}

namespace {

using deepklox::gdn::kChunkSize;

/* Workspace rows for `batch_size` sequences of `total` tokens, each padded to
 * a chunk multiple. Each pads by at most kChunkSize - 1 rows, so this bounds
 * the padded total without reading cu_seqlens back to the host. The launcher
 * takes any total_virtual_seqlen that holds the padded lengths, and launch 1
 * derives the per-sequence offsets on the device. A single sequence is exact. */
int64_t padded_rows_bound(int64_t total, int64_t batch_size) {
  return (total + batch_size * (kChunkSize - 1)) / kChunkSize * kChunkSize;
}

/* Under fused gating the kernels read A_log and dt_bias per v_head, so both
 * must be contiguous fp32 with one entry per gated head. */
bool gate_params_supported(
    const std::optional<FusedGating>& gating, int64_t num_v_heads) {
  if (!gating.has_value()) {
    return true;
  }
  const auto& A_log = gating->A_log;
  const auto& dt_bias = gating->dt_bias;
  return A_log.scalar_type() == at::kFloat &&
      dt_bias.scalar_type() == at::kFloat && A_log.is_contiguous() &&
      dt_bias.is_contiguous() && A_log.dim() == 1 && dt_bias.dim() == 1 &&
      A_log.size(0) == num_v_heads && dt_bias.size(0) == num_v_heads &&
      gating->softplus_beta > 0.0f;
}

/* bf16 q/k/v, fp32 g/beta and an fp32 or bf16 state. The element type is a
 * template parameter and an fp16 instantiation builds, but it is unvalidated
 * against the reference, so reject it rather than return quietly wrong
 * numbers. */
bool dtypes_supported(
    const at::Tensor& q,
    const at::Tensor& g,
    const at::Tensor& beta,
    const at::Tensor& output_state) {
  return q.scalar_type() == at::kBFloat16 &&
      g.scalar_type() == at::kFloat && beta.scalar_type() == at::kFloat &&
      state_dtype_supported(output_state);
}

/* A bf16 state takes head_k_dim up to 128 (two dk tiles); an fp32 state takes
 * every head_k_dim the kernels build. */
bool state_head_k_dim_supported(const at::Tensor& state, int64_t head_k_dim) {
  return state.scalar_type() != at::kBFloat16 || head_k_dim <= int64_t{2} * kChunkSize;
}

/* Hq == Hk, since there is no GQA path; Hv a whole multiple of Hk, which the
 * shared o2 tile relies on; both head dims whole chunks, since both are tiled
 * by kChunkSize; and K no wider than the register-resident state. */
bool head_layout_supported(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v) {
  constexpr int64_t kMaxHeadK =
      int64_t(deepklox::gdn::detail::kMaxDkTiles) * kChunkSize;
  return q.size(1) == k.size(1) && v.size(1) % k.size(1) == 0 &&
      q.size(2) % kChunkSize == 0 && v.size(2) % kChunkSize == 0 &&
      q.size(2) <= kMaxHeadK;
}

/* A caller-owned piece of the workspace: `bytes` long, its address stored to
 * `*dst`. */
struct ExtraPiece {
  int64_t bytes;
  void** dst;
};

/* One allocation for all intermediates, with 256-byte-aligned pieces: the
 * launcher's workspaces, set in `args`, then the `extra` pieces. `segments` is
 * launch 2's context-parallel split, which the launcher decides; its slots are
 * carved only when it splits, since a large batch's would be ~1 GB, unused.
 * The returned tensor owns them and must outlive the launch's submission. */
at::Tensor allocate_workspace(deepklox::gdn::GDNArguments& args,
                              const at::Tensor& q, int segments,
                              std::initializer_list<ExtraPiece> extra = {}) {
  const auto sizes = deepklox::gdn::get_workspace_sizes(args);
  const int64_t elem = q.element_size();
  // Store norm factors rather than normalized q/k copies.
  const int64_t pieces[] = {
      static_cast<int64_t>(sizes.A_elems) * elem,
      static_cast<int64_t>(sizes.o2_elems) * elem,
      static_cast<int64_t>(sizes.g_cumsum_elems) * 4,
      static_cast<int64_t>(sizes.qk_norm_elems) * 4,
      segments > 1 ? static_cast<int64_t>(sizes.cp_state_elems) * 4 : 0,
      static_cast<int64_t>(sizes.seq_info_elems) * 4,
      static_cast<int64_t>(sizes.beta_elems) * 4};
  constexpr int kPieces = sizeof(pieces) / sizeof(pieces[0]);
  constexpr int64_t kAlign = 256;
  auto aligned = [](int64_t bytes) { return (bytes + kAlign - 1) / kAlign * kAlign; };
  int64_t offsets[kPieces], total = 0;
  for (int i = 0; i < kPieces; ++i) {
    offsets[i] = total;
    total += aligned(pieces[i]);
  }
  const int64_t extra_base = total;
  for (const auto& piece : extra) {
    total += aligned(piece.bytes);
  }
  auto workspace = torch::empty({total}, q.options().dtype(torch::kUInt8));
  auto* base = static_cast<uint8_t*>(workspace.data_ptr());
  args.A_workspace = base + offsets[0];
  args.o2_workspace = base + offsets[1];
  args.g_cumsum_workspace = reinterpret_cast<float*>(base + offsets[2]);
  args.qk_norm_workspace = reinterpret_cast<float*>(base + offsets[3]);
  if (segments > 1) {
    args.cp_state_workspace = reinterpret_cast<float*>(base + offsets[4]);
  }
  // Launch 2 reuses launch 1's sequence table and head-major activated beta.
  args.seq_info_workspace = reinterpret_cast<int*>(base + offsets[5]);
  args.beta_workspace = reinterpret_cast<float*>(base + offsets[6]);
  int64_t offset = extra_base;
  for (const auto& piece : extra) {
    *piece.dst = base + offset;
    offset += aligned(piece.bytes);
  }
  return workspace;
}

bool can_run_gdn_prefill(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& g,
    const at::Tensor& beta,
    const at::Tensor& cu_seqlens,
    const at::Tensor& output_state,
    bool use_qk_l2norm,
    const std::optional<FusedGating>& gating) {
  /* cu_seqlens' values are not read: see the contract in the header. */
  return cu_seqlens.size(0) >= 2 &&
      gate_params_supported(gating, v.size(1)) &&
      dtypes_supported(q, g, beta, output_state) &&
      head_layout_supported(q, k, v) &&
      state_head_k_dim_supported(output_state, q.size(2));
}

template <typename T, typename StateT>
void launch_gdn_prefill(
    sycl::queue& queue,
    at::Tensor& output,
    at::Tensor& final_state,
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& g,
    const at::Tensor& beta,
    int batch_size,
    /* Each sequence padded up to a chunk multiple; only the workspaces are. */
    int64_t total_virtual,
    const std::optional<at::Tensor>& query_start_loc,
    const std::optional<at::Tensor>& initial_state,
    /* Also true when initial_state was copied into final_state. */
    bool carries_state,
    bool qk_prenormalized,
    float scale,
    const std::optional<FusedGating>& gating,
    const std::optional<PrefillCheckpoints>& checkpoints) {
  static_assert(kPrefillCheckpointAlignment == deepklox::gdn::kChunkSize);
  static_assert(kPrefillCheckpointHeadSize == deepklox::gdn::kCheckpointHeadKDim);
  deepklox::gdn::GDNArguments args{};
  args.batch_size = batch_size;
  /* q/k/v/g/beta and output are all packed; the kernels pad only their own
   * workspaces, so a partial chunk copies nothing. */
  args.total_seqlen = static_cast<int>(q.size(0));
  args.total_virtual_seqlen = static_cast<int>(total_virtual);
  args.packed_inputs = true;
  args.num_k_heads = static_cast<int>(k.size(1));
  args.num_v_heads = static_cast<int>(v.size(1));
  args.head_k_dim = static_cast<int>(q.size(2));
  args.head_v_dim = static_cast<int>(v.size(2));
  args.ssm_state_stride_0 = static_cast<int>(final_state.stride(0));
  /* Always nonzero here. With qk_prenormalized the kernel takes q as
   * normalized but unscaled and applies it to the output rows; otherwise its
   * norm prologue applies it to q. */
  args.scale = scale;
  args.qk_prenormalized = qk_prenormalized;

  // q/k remain read-only; normalization uses row factors.
  args.q = q.const_data_ptr();
  args.k = k.const_data_ptr();
  args.v = v.const_data_ptr();
  /* vLLM layout: [T, Hv], read-only, the cumsum kept in its own workspace. */
  args.gate_layout = deepklox::gdn::GDNArguments::GateLayout::kTokenMajor;
  args.a = g.const_data_ptr<float>();
  args.b = beta.const_data_ptr<float>();
  /* No query_start_loc means one sequence of every token. It is read as the
   * caller holds it, int32 or int64, so nothing is cast. final_state is
   * [num_seqs, ...], so a null cache_indices, slot b for sequence b, fits.
   * has_initial_state stays null: every sequence carries state, or
   * zero_initial_state starts them all from zeros. */
  if (query_start_loc.has_value()) {
    if (query_start_loc->scalar_type() == at::kLong) {
      args.query_start_loc_i64 = query_start_loc->const_data_ptr<int64_t>();
    } else {
      args.query_start_loc = query_start_loc->const_data_ptr<int>();
    }
  }
  args.cache_indices = nullptr;
  args.zero_initial_state = !carries_state;

  if (gating.has_value()) {
    args.A_log = gating->A_log.const_data_ptr<float>();
    args.dt_bias = nullptr;
    args.dt_bias_f32 = gating->dt_bias.const_data_ptr<float>();
    args.softplus_beta = gating->softplus_beta;
    args.softplus_threshold = gating->softplus_threshold;
  } else {
    args.gates_precomputed = true;
    /* The unfused contract (precomputed g) is the steep-gate case: almost every chunk can
     * pass the factored range, where the second pre-scaled U tile makes the exact path
     * cheaper. Fused gating keeps the default (no extra 8 KiB of SLM per work-group). */
    args.exact_decay_u2 = true;
    args.A_log = nullptr;
    args.dt_bias = nullptr;
  }

  args.core_attn_out = output.data_ptr();
  /* Initial state read in place, final state written to final_state. */
  args.ssm_state = final_state.data_ptr();
  if (initial_state.has_value()) {
    args.ssm_state_initial = initial_state->const_data_ptr();
  }
  if (checkpoints.has_value() && checkpoints->state.size(0) > 0) {
    args.checkpoint_state = checkpoints->state.data_ptr<float>();
    args.checkpoint_cu_starts = checkpoints->cu_starts.const_data_ptr<int64_t>();
    args.checkpoint_rows = checkpoints->state.size(0);
    args.checkpoint_every = static_cast<int>(checkpoints->every);
  }

  // By the launcher's own rule (cp_segments 0), given the workspace.
  const int segments = deepklox::gdn::detail::fwd_o_segments(
      /*cp_segments=*/0, /*have_workspace=*/true,
      query_sm_count(queue), args.batch_size,
      args.total_virtual_seqlen, args.num_v_heads, args.head_v_dim);
  const auto workspace = allocate_workspace(args, q, segments);

  const auto status =
      FLASH_NAMESPACE::gdn_xe3::chunk_gated_delta_rule_launch<T, StateT>(queue, args);
  TORCH_CHECK(
      status == cutlass::Status::kSuccess,
      "Xe3p GDN prefill launcher rejected the problem shape");
}

} // namespace

bool can_run_chunk_gated_delta_rule(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& g,
    const at::Tensor& beta,
    const at::Tensor& cu_seqlens,
    const at::Tensor& output_state,
    bool use_qk_l2norm,
    const std::optional<FusedGating>& gating) {
  return can_run_gdn_prefill(
      q, k, v, g, beta, cu_seqlens, output_state, use_qk_l2norm, gating);
}

namespace {

namespace sl = deepklox::gdn::single_launch;

/* The chunked prefill's two launches on `queue`. */
void run_chunked(sycl::queue &queue, at::Tensor &output,
                 at::Tensor &final_state, const at::Tensor &q,
                 const at::Tensor &k, const at::Tensor &v, const at::Tensor &g,
                 const at::Tensor &beta, int64_t batch_size,
                 const std::optional<at::Tensor> &query_start_loc,
                 const std::optional<at::Tensor> &kernel_initial_state,
                 bool carries_state, bool qk_prenormalized, float scale,
                 const std::optional<FusedGating> &gating,
                 const std::optional<PrefillCheckpoints> &checkpoints) {
  const int64_t total_virtual = padded_rows_bound(q.size(0), batch_size);
  /* q/k/v: bf16 only (can_run), since an fp16 instantiation would compile a
   * second copy of both kernels for an uncovered path. The state: fp32 or
   * bf16. */
  auto launch = [&](auto state_tag) {
    launch_gdn_prefill<cutlass::bfloat16_t, decltype(state_tag)>(
        queue, output, final_state, q, k, v, g, beta,
        static_cast<int>(batch_size), total_virtual, query_start_loc,
        kernel_initial_state, carries_state, qk_prenormalized, scale, gating,
        checkpoints);
  };
  if (final_state.scalar_type() == at::kBFloat16) {
    launch(cutlass::bfloat16_t{});
  } else if (final_state.scalar_type() == at::kFloat) {
    launch(float{});
  } else {
    TORCH_CHECK(false, "Xe3p chunk_gated_delta_rule: no build for a ",
                final_state.scalar_type(), " state (float32 or bfloat16)");
  }
}

/* Sequences [begin, end) of the batch: their token range and longest length. */
struct SeqRun {
  int64_t begin = 0, end = 0;
  int64_t tok_begin = 0, tok_end = 0;
  int64_t max_seqlen = 0;
  int64_t count() const { return end - begin; }
};

/* The long sequence and the rest of a ragged batch, or nullopt where the batch
 * is not split: host offsets missing or inconsistent, fewer than two
 * sequences, or no sequence at either end of kSplitMinLongTokens or more,
 * with at most kSplitMaxRestPerLong times and at least 1 /
 * kSplitMaxLongPerRest times its tokens, and at least kSplitMinRestTokens
 * tokens, in the rest. */
struct RaggedSplit {
  SeqRun long_run, rest;
};
/* The split is taken only inside the ranges below. */
constexpr int64_t kSplitMinLongTokens = 16384;
constexpr int64_t kSplitMaxLongTokens = 32768;
constexpr int64_t kSplitMaxRestPerLong = 2;
constexpr int64_t kSplitMaxLongPerRest = 2;
/* The fewest tokens in the rest that the split takes. */
constexpr int64_t kSplitMinRestTokens = 14336;
constexpr int64_t kSplitMinRestSeqs = 7;
constexpr int64_t kSplitMaxRestSeqs = 31;
constexpr int64_t kSplitMinRestMean = 512;
constexpr int64_t kSplitMaxRestMean = 2048;
/* The head layout the split takes: K heads, and V heads per K head. */
constexpr int64_t kSplitKHeads = 8;
constexpr int64_t kSplitVPerKHeads = 3;
/* The device size the split takes, and the Xe-cores the rest's single
 * launch uses on it. */
constexpr int64_t kSplitXeCores = 32;
constexpr int64_t kSplitRestXeCores = 20;
std::optional<RaggedSplit> find_ragged_split(
    const std::optional<at::Tensor> &host_starts, int64_t batch_size,
    int64_t total_tokens) {
  if (!host_starts.has_value() || batch_size < 2)
    return std::nullopt;
  const int64_t *b = host_starts->const_data_ptr<int64_t>();
  if (b[0] != 0 || b[batch_size] != total_tokens)
    return std::nullopt;
  for (int64_t i = 0; i < batch_size; ++i) {
    if (b[i + 1] <= b[i])
      return std::nullopt;
  }
  auto make_run = [&](int64_t begin, int64_t end) {
    SeqRun r;
    r.begin = begin;
    r.end = end;
    r.tok_begin = b[begin];
    r.tok_end = b[end];
    for (int64_t i = begin; i < end; ++i)
      r.max_seqlen = std::max(r.max_seqlen, b[i + 1] - b[i]);
    return r;
  };
  for (const bool at_start : {true, false}) {
    const int64_t lb = at_start ? 0 : batch_size - 1;
    const SeqRun lr = make_run(lb, lb + 1);
    const SeqRun rr =
        at_start ? make_run(1, batch_size) : make_run(0, batch_size - 1);
    const int64_t rest_tokens = rr.tok_end - rr.tok_begin;
    const int64_t rest_mean = rest_tokens / rr.count();
    if (lr.max_seqlen >= kSplitMinLongTokens &&
        lr.max_seqlen <= kSplitMaxLongTokens &&
        rest_tokens <= kSplitMaxRestPerLong * lr.max_seqlen &&
        lr.max_seqlen <= kSplitMaxLongPerRest * rest_tokens &&
        rest_tokens >= kSplitMinRestTokens &&
        rr.count() >= kSplitMinRestSeqs && rr.count() <= kSplitMaxRestSeqs &&
        rest_mean >= kSplitMinRestMean && rest_mean <= kSplitMaxRestMean)
      return RaggedSplit{lr, rr};
  }
  return std::nullopt;
}

/* Queues the side stream's completion on the current stream: join() on the
 * success path, or the destructor when a check throws between the fork and
 * the join, so no later current-stream work (or reuse of the caller's
 * buffers) runs before the side stream's kernels end. */
struct StreamJoin {
  c10::xpu::XPUStream current, side;
  bool joined = false;
  void join() {
    c10::xpu::XPUEvent done;
    done.record(side);
    done.block(current);
    joined = true;
  }
  ~StreamJoin() {
    if (joined) return;
    try {
      join();
    } catch (const std::exception& e) {
      TORCH_WARN("chunk_gated_delta_rule: side-stream join failed: ", e.what());
    }
  }
};

/* A single sequence gets no query_start_loc, which the kernels take as
 * [0, q.size(0)]: the bounds the contract implies, and a start past 0 cannot
 * place the output beyond the end of `output`. A batch passes cu_seqlens as
 * is, int32 or int64. Neither reads it on the host. */
std::optional<at::Tensor> chunk_query_start_loc(
    const at::Tensor& cu_seqlens, int64_t batch_size) {
  if (batch_size == 1) return std::nullopt;
  const bool index_type = cu_seqlens.scalar_type() == at::kLong ||
      cu_seqlens.scalar_type() == at::kInt;
  return index_type && cu_seqlens.is_contiguous()
      ? cu_seqlens
      : cu_seqlens.to(torch::kLong).contiguous();
}

/* Whether the initial state goes to the kernels in its own pool. One with
 * another leading stride than final_state is copied into final_state first,
 * since both states share final_state's stride. */
bool initial_state_in_own_pool(
    const std::optional<at::Tensor>& initial_state,
    const at::Tensor& final_state) {
  return initial_state.has_value() &&
      initial_state->stride(0) == final_state.stride(0);
}

} // namespace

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
    const std::optional<FusedGating>& gating,
    int64_t max_seqlen,
    const std::optional<PrefillCheckpoints>& checkpoints,
    const std::optional<at::Tensor>& host_starts) {
  /* Precondition: the caller has TORCH_CHECKed can_run_chunk_gated_delta_rule
   * on these arguments (see the header). */
  TORCH_CHECK(
      !initial_state.has_value() ||
          initial_state->scalar_type() == final_state.scalar_type(),
      "Xe3p chunk_gated_delta_rule: initial_state and final_state must "
      "share a dtype (the kernels read the initial state in the final "
      "state's dtype)");
  const int64_t batch_size = cu_seqlens.size(0) - 1;
  const std::optional<at::Tensor> query_start_loc =
      chunk_query_start_loc(cu_seqlens, batch_size);

  /* The kernels write every slot of final_state, so it needs no seeding. An
   * empty q launches nothing and is filled here; an initial_state with another
   * stride is copied first, since both states share final_state's stride. */
  std::optional<at::Tensor> kernel_initial_state = initial_state;
  if (q.size(0) == 0 ||
      (initial_state.has_value() &&
       !initial_state_in_own_pool(initial_state, final_state))) {
    if (initial_state.has_value()) {
      final_state.copy_(initial_state.value());
    } else {
      final_state.zero_();
    }
    kernel_initial_state.reset();
    if (q.size(0) == 0) {
      return;
    }
  }

  const bool carries_state = initial_state.has_value();
  const bool qk_prenormalized = !use_qk_l2norm;
  /* The single launch, where the rules at chunk_gated_delta_rule send the
   * problem (gdn_prefill_xe3.h). */
  std::optional<sl::PrefillArguments> unbalanced;
  if (const auto plan = single_launch_plan(
          queue, output, final_state, q, k, v, g, beta, batch_size, max_seqlen,
          query_start_loc, kernel_initial_state, carries_state,
          qk_prenormalized, scale, gating, checkpoints, &unbalanced)) {
    sl::launch_prefill(queue, *plan);
    return;
  }

  /* A ragged batch in the split family: the long run on the two launches on
   * a pool stream, the rest on the single launch on kSplitRestXeCores. Only
   * where the whole batch failed the single launch on balance alone, on a
   * kSplitXeCores device, without checkpoints, and not while a
   * graph records: the parts' offsets are baked into their kernel arguments. */
  std::optional<RaggedSplit> split;
  std::optional<sl::PrefillArguments> rest;
  if (unbalanced.has_value() && !unbalanced->bf16_state && !checkpoints &&
      unbalanced->num_k_heads == kSplitKHeads &&
      unbalanced->num_v_heads == kSplitVPerKHeads * kSplitKHeads &&
      unbalanced->xe_cores == kSplitXeCores &&
      queue.ext_oneapi_get_state() ==
          sycl::ext::oneapi::experimental::queue_state::executing) {
    split = find_ragged_split(host_starts, batch_size, q.size(0));
  }
  if (split.has_value()) {
    /* The rest reads the batch's tokens and starts in place (no rebased copy
     * of the starts is launched), and its own state slots. */
    const SeqRun &r = split->rest;
    rest = *unbalanced;
    rest->batch_size = r.count();
    rest->total_seqlen = r.tok_end - r.tok_begin;
    rest->max_seqlen = r.max_seqlen;
    rest->xe_cores = kSplitRestXeCores;
    if (rest->query_start_loc_i64 != nullptr)
      rest->query_start_loc_i64 += r.begin;
    else
      rest->query_start_loc += r.begin;
    const int64_t state_bytes =
        r.begin * rest->state_stride_0 *
        int64_t(rest->bf16_state ? sizeof(at::BFloat16) : sizeof(float));
    if (rest->state_in != nullptr)
      rest->state_in = static_cast<const char *>(rest->state_in) + state_bytes;
    rest->state_out = static_cast<char *>(rest->state_out) + state_bytes;
    /* Routed on its own tokens, launched with the batch's end as the bound. */
    const bool pays_off = sl::prefill_pays_off(*rest);
    rest->total_seqlen = r.tok_end;
    if (!pays_off || !sl::prefill_supported(queue, *rest))
      split.reset();
  }
  /* The side stream takes the caller's priority. The pool is round-robin and
   * includes the default stream, so a stream equal to the current one is
   * asked for once more; the split is skipped only if it still matches. */
  const c10::xpu::XPUStream current = c10::xpu::getCurrentXPUStream();
  std::optional<c10::xpu::XPUStream> side;
  if (split.has_value()) {
    for (int i = 0; i < 2 && (!side || *side == current); ++i)
      side = c10::xpu::getStreamFromPool(current.priority(),
                                         current.device_index());
    if (*side == current)
      split.reset();
  }
  if (!split.has_value()) {
    run_chunked(queue, output, final_state, q, k, v, g, beta, batch_size,
                query_start_loc, kernel_initial_state, carries_state,
                qk_prenormalized, scale, gating, checkpoints);
    return;
  }

  /* The caller's prepared inputs live until this call returns, after the
   * join is queued, so no record_stream is needed. */
  const SeqRun &lr = split->long_run;
  auto ltok = [&](const at::Tensor &t) {
    return t.narrow(0, lr.tok_begin, lr.tok_end - lr.tok_begin);
  };
  at::Tensor long_o = ltok(output);
  at::Tensor long_s = final_state.narrow(0, lr.begin, lr.count());
  std::optional<at::Tensor> long_init;
  if (kernel_initial_state.has_value())
    long_init = kernel_initial_state->narrow(0, lr.begin, lr.count());

  {
    c10::xpu::XPUEvent fork;
    fork.record(current);
    fork.block(*side);
  }
  StreamJoin join{current, *side};
  /* The long run is queued first: its first launch spans the device and
   * should not wait on the rest's work-groups; its serial second launch then
   * runs next to the rest. */
  {
    /* Workspaces allocated (and freed) on the side stream. */
    const c10::StreamGuard guard(side->unwrap());
    run_chunked(side->queue(), long_o, long_s, ltok(q), ltok(k), ltok(v),
                ltok(g), ltok(beta), lr.count(), std::nullopt, long_init,
                carries_state, qk_prenormalized, scale, gating, std::nullopt);
  }
  sl::launch_prefill(queue, *rest);
  join.join();
}

/* The arguments chunk_gdn_with_conv_launch and get_conv_launch_plan decide the
 * conv's placement from: the shapes, the conv width, x's row pitch, the int32
 * starts shared by the conv and the chunk kernels, and the requested
 * placement. Buffer and state pointers are left to the caller. */
struct ConvLaunchArgs {
  deepklox::gdn::GDNConvArguments conv{};
  deepklox::gdn::GDNArguments gdn{};
};

ConvLaunchArgs make_conv_launch_args(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& query_start_loc,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    int64_t total_virtual,
    int64_t max_seqlen_hint,
    bool conv_in_chunk_kernels) {
  const int batch_size = static_cast<int>(query_start_loc.size(0) - 1);
  const int64_t total_tokens = x.size(1);
  ConvLaunchArgs args;
  auto& g = args.gdn;
  g.batch_size = batch_size;
  g.total_seqlen = static_cast<int>(total_tokens);
  /* The exact padded total when the caller has the lengths: the launcher's
   * fallback rule counts launch 1's items from it. */
  g.total_virtual_seqlen = static_cast<int>(
      total_virtual >= 0 ? total_virtual : padded_rows_bound(total_tokens, batch_size));
  g.packed_inputs = true;
  g.num_k_heads = static_cast<int>(num_k_heads);
  g.num_v_heads = static_cast<int>(num_v_heads);
  g.head_k_dim = static_cast<int>(head_k_dim);
  g.head_v_dim = static_cast<int>(head_v_dim);
  // Launch 1 normalizes q/k and folds the scale into its q row factors.
  g.qk_prenormalized = false;
  // The in-kernel conv needs the int32 starts shared with the conv arguments.
  g.query_start_loc = query_start_loc.const_data_ptr<int>();

  auto& c = args.conv;
  c.batch_size = batch_size;
  c.total_seqlen = g.total_seqlen;
  c.total_virtual_seqlen = g.total_virtual_seqlen;
  c.packed_outputs = true;
  c.num_k_heads = g.num_k_heads;
  c.num_v_heads = g.num_v_heads;
  c.head_k_dim = g.head_k_dim;
  c.head_v_dim = g.head_v_dim;
  c.conv_width = static_cast<int>(weight.size(1));
  // x's rows are mixed_qkv's, x.stride(1) apart.
  c.mixed_qkvz_row_elems =
      static_cast<int>(total_tokens > 1 ? x.stride(1) : x.size(0));
  c.reorder_input = true;
  c.query_start_loc = g.query_start_loc;
  c.fuse_l2norm = false;
  c.placement = conv_in_chunk_kernels ? deepklox::gdn::ConvPlacement::kChunkKernels
                                      : deepklox::gdn::ConvPlacement::kSeparateKernel;
  // The longest length only counts against the exact padded total.
  c.max_seqlen_hint =
      total_virtual >= 0 && max_seqlen_hint > 0 ? static_cast<int>(max_seqlen_hint) : -1;
  c.exact_total_virtual = total_virtual >= 0 || batch_size == 1;
  return args;
}

bool can_run_chunk_gated_delta_rule_with_conv(
    const at::Tensor& x,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias,
    const at::Tensor& mixed_ba,
    const at::Tensor& conv_states,
    const at::Tensor& query_start_loc,
    const std::optional<at::Tensor>& query_start_loc_cpu,
    const at::Tensor& output_state,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    const FusedGating& gating) {
  constexpr int64_t kMaxHeadK =
      int64_t(deepklox::gdn::detail::kMaxDkTiles) * kChunkSize;
  const int64_t total_tokens = x.size(1);
  /* The conv half is causal_conv1d_fn's with the split and no norm: launch 1
   * normalizes q/k. mixed_ba is read as [T, b(Hv) | a(Hv)] rows 2 * Hv apart. */
  return can_run_causal_conv1d_fn(
          x, weight, bias, conv_states, query_start_loc, query_start_loc_cpu,
          num_k_heads, num_k_heads, num_v_heads, head_k_dim, head_k_dim, head_v_dim,
          /*apply_qkv_split=*/true, /*apply_l2norm=*/false, /*l2norm_eps=*/1e-6) &&
      // conv_states: bf16 or float32, can_run_causal_conv1d_fn's rule.
      weight.scalar_type() == at::kBFloat16 &&
      (!bias.has_value() || bias->scalar_type() == at::kBFloat16) &&
      mixed_ba.scalar_type() == at::kBFloat16 && mixed_ba.is_contiguous() &&
      mixed_ba.dim() == 2 && mixed_ba.size(0) == total_tokens &&
      mixed_ba.size(1) == 2 * num_v_heads &&
      gate_params_supported(gating, num_v_heads) &&
      state_dtype_supported(output_state) &&
      state_head_k_dim_supported(output_state, head_k_dim) &&
      head_k_dim % kChunkSize == 0 && head_v_dim % kChunkSize == 0 &&
      head_k_dim <= kMaxHeadK;
}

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
    int64_t max_seqlen_hint) {
  /* Precondition: the caller has TORCH_CHECKed
   * can_run_chunk_gated_delta_rule_with_conv on these arguments. */
  using T = cutlass::bfloat16_t;
  const int batch_size = static_cast<int>(query_start_loc.size(0) - 1);
  const int64_t total_tokens = x.size(1);

  TORCH_CHECK(
      !initial_state.has_value() ||
          initial_state->scalar_type() == final_state.scalar_type(),
      "Xe3p chunk_gated_delta_rule_with_conv: initial_state and final_state "
      "must share a dtype (the kernels read the initial state in the final "
      "state's dtype)");
  /* As in chunk_gated_delta_rule: an empty x launches nothing, and an
   * initial_state with another stride is copied into final_state first. */
  std::optional<at::Tensor> kernel_initial_state = initial_state;
  if (total_tokens == 0 ||
      (initial_state.has_value() &&
       initial_state->stride(0) != final_state.stride(0))) {
    if (initial_state.has_value()) {
      final_state.copy_(initial_state.value());
    } else {
      final_state.zero_();
    }
    kernel_initial_state.reset();
    if (total_tokens == 0) {
      if (initial_state.has_value() && has_initial_state.has_value()) {
        final_state.masked_fill_(
            has_initial_state->logical_not().view({batch_size, 1, 1, 1}), 0);
      }
      return;
    }
  }

  const at::Tensor wt = weight_tap_major.has_value()
      ? weight_tap_major.value() : weight.t().contiguous();

  auto [c, g] = make_conv_launch_args(
      x, weight, query_start_loc, num_k_heads, num_v_heads, head_k_dim,
      head_v_dim, total_virtual, max_seqlen_hint, conv_in_chunk_kernels);
  g.ssm_state_stride_0 = static_cast<int>(final_state.stride(0));
  g.scale = scale;
  // Head-major raw gates, what the conv front-end hands over.
  g.A_log = gating.A_log.const_data_ptr<float>();
  g.dt_bias = nullptr;
  g.dt_bias_f32 = gating.dt_bias.const_data_ptr<float>();
  g.softplus_beta = gating.softplus_beta;
  g.softplus_threshold = gating.softplus_threshold;
  /* final_state is [num_seqs, ...]: a null cache_indices, slot b for
   * sequence b. has_initial_state gates the SSM state as it gates the conv
   * history; with no initial_state, zero_initial_state starts every sequence
   * from zeros. */
  g.cache_indices = nullptr;
  g.has_initial_state = initial_state.has_value() && has_initial_state.has_value()
      ? has_initial_state->const_data_ptr<bool>() : nullptr;
  g.zero_initial_state = !initial_state.has_value();
  g.core_attn_out = output.data_ptr();
  g.ssm_state = final_state.data_ptr();
  if (kernel_initial_state.has_value()) {
    g.ssm_state_initial = kernel_initial_state->const_data_ptr();
  }

  /* mixed_qkv: pre-split q|k|v, no z; mixed_ba in the matching pre-split b|a
   * order. */
  c.mixed_qkvz = x.data_ptr();
  c.mixed_ba = mixed_ba.data_ptr();
  c.conv_weight = weight.data_ptr();
  c.conv_weight_tap_major = wt.data_ptr();
  c.conv_bias = bias.has_value() ? bias->data_ptr() : nullptr;
  // nullptr: conv_states slot b for sequence b.
  c.cache_indices = cache_indices.has_value() ? cache_indices->data_ptr<int>() : nullptr;
  // nullptr: every sequence continues its conv history.
  c.has_initial_state = has_initial_state.has_value()
      ? has_initial_state->data_ptr<bool>() : nullptr;
  c.token_indx = nullptr;
  c.conv_state = conv_states.data_ptr();
  c.conv_state_stride_slot = static_cast<int>(conv_states.stride(0));
  c.conv_state_stride_tap = static_cast<int>(conv_states.stride(2));
  c.conv_state_stride_chan = static_cast<int>(conv_states.stride(1));
  c.z = nullptr;
  c.conv_weight_tap_major_tmp = nullptr;
  c.activation = use_silu ? deepklox::gdn::ConvAct::silu : deepklox::gdn::ConvAct::none;
  c.pad_slot_id = -1;
  c.round_v = round_v;

  /* The launcher decides where the conv runs and so which buffers it touches:
   * q/k always (launch 1 stores them for launch 2), v and the raw head-major
   * a/b only for the separate conv, and launch 2's split slots only where it
   * splits. They all share the launcher's workspace allocation. */
  const auto plan = deepklox::gdn::get_conv_launch_plan<T>(queue, c, g);
  const int64_t elem = x.element_size();
  const int64_t qk_bytes = total_tokens * num_k_heads * head_k_dim * elem;
  void *q = nullptr, *k = nullptr, *v = nullptr, *a = nullptr, *b = nullptr;
  const auto workspace = allocate_workspace(
      g, x, plan.cp_segments,
      {{qk_bytes, &q}, {qk_bytes, &k},
       {static_cast<int64_t>(plan.v_elems) * elem, &v},
       {static_cast<int64_t>(plan.a_elems) * 4, &a},
       {static_cast<int64_t>(plan.b_elems) * 4, &b}});
  c.q = q;
  c.k = k;
  if (plan.v_elems > 0) {
    c.v = v;
  }
  if (plan.a_elems > 0) {
    c.a = static_cast<float*>(a);
  }
  if (plan.b_elems > 0) {
    c.b = static_cast<float*>(b);
  }
  g.q = c.q;
  g.k = c.k;
  g.v = c.v;
  g.a = c.a;
  g.b = c.b;

  // fp32 or bf16 recurrent state.
  TORCH_CHECK(final_state.scalar_type() == at::kBFloat16 ||
                  final_state.scalar_type() == at::kFloat,
              "Xe3p chunk_gated_delta_rule_with_conv: no build for a ",
              final_state.scalar_type(), " state (float32 or bfloat16)");
  // The recurrent state's dtype picks StateT; the conv pool's dtype picks the conv state type,
  // as in causal_conv1d_fn.
  const bool bf16_state = final_state.scalar_type() == at::kBFloat16;
  const bool fp32_conv = conv_states.scalar_type() == at::kFloat;
  auto launch = [&](auto state_tag, auto conv_state_tag) {
    using StateT = decltype(state_tag);
    using ConvStateT = decltype(conv_state_tag);
    return deepklox::gdn::chunk_gdn_with_conv_launch<
        T, StateT, ConvStateT, ChunkGdnWithConvInstanceStages<T, StateT, ConvStateT>>(queue, c, g);
  };
  const auto status = bf16_state
      ? (fp32_conv ? launch(cutlass::bfloat16_t{}, float{}) : launch(cutlass::bfloat16_t{}, T{}))
      : (fp32_conv ? launch(float{}, float{}) : launch(float{}, T{}));
  TORCH_CHECK(
      status == cutlass::Status::kSuccess,
      "Xe3p chunk_gated_delta_rule_with_conv rejected a shape "
      "can_run_chunk_gated_delta_rule_with_conv accepted; the two predicates "
      "have drifted");
}

// Measured cutoffs of the tiny route: the most tokens per sequence it takes,
// near the point where MTP stops being faster than the chunked path. MTP costs a fixed time per
// token until the heads fill the device, then grows with the total v heads
// (sequences x v heads); the chunked path has a floor of its own, is much
// cheaper where it takes the single launch, and, at larger head counts, cheaper
// again without an initial state to load. Entry i covers up to
// kRecurrentTotalHeadsBuckets[i] total heads; the last, every larger count.
// Precomputed gates take the single launch only for sequences far longer than
// MTP covers, so their tables do not split by launch mode; the single launch
// always carries an initial state.
static constexpr int64_t kRecurrentTotalHeadsBuckets[] = {
    32, 64, 128, 256, 512, 1024, 2048, 4096};
using RecurrentCutoffs =
    std::array<int, std::size(kRecurrentTotalHeadsBuckets) + 1>;
struct RecurrentCutoffTable {
  RecurrentCutoffs fp32_state;
  RecurrentCutoffs bf16_state;
};
static constexpr RecurrentCutoffTable kFusedSingleLaunchMaxTokens = {
    {3, 3, 3, 6, 4, 4, 4, 4, 4}, {8, 8, 8, 9, 8, 8, 8, 8, 8}};
static constexpr RecurrentCutoffTable kFusedTwoLaunchMaxTokens = {
    {12, 7, 7, 9, 6, 2, 7, 8, 8}, {14, 8, 8, 11, 9, 8, 8, 8, 8}};
static constexpr RecurrentCutoffTable kFusedTwoLaunchNoInitialStateMaxTokens = {
    {11, 6, 7, 10, 8, 6, 6, 5, 1}, {13, 8, 8, 11, 8, 8, 8, 8, 8}};
static constexpr RecurrentCutoffTable kPrecomputedGatesMaxTokens = {
    {15, 8, 7, 9, 7, 7, 9, 9, 10}, {14, 8, 8, 12, 10, 9, 9, 9, 9}};
static constexpr RecurrentCutoffTable kPrecomputedGatesNoInitialStateMaxTokens = {
    {14, 8, 8, 10, 8, 6, 7, 6, 6}, {14, 8, 8, 12, 9, 8, 8, 8, 8}};

int prefill_recurrent_max_tokens(
    int64_t total_heads,
    at::ScalarType state_dtype,
    bool fused_gating,
    bool chunk_single_launch,
    bool has_initial_state) {
  // Read once. Unset or empty keeps the defaults; 0 disables routing, and MTP
  // supports at most kPrefillRecurrentMaxTokensLimit.
  static const int override_cutoff = [] {
    const char* env = std::getenv("DEEPKLOX_GDN_PREFILL_RECURRENT_MAX_T");
    if (env == nullptr || *env == '\0') return -1;
    // strtoll saturates out-of-range values, so the clamp below always applies.
    const long long v = std::strtoll(env, nullptr, 10);
    return v < 0 ? 0
                 : (v > kPrefillRecurrentMaxTokensLimit
                        ? kPrefillRecurrentMaxTokensLimit
                        : static_cast<int>(v));
  }();
  if (override_cutoff >= 0) return override_cutoff;
  size_t bucket = 0;
  for (const int64_t max_heads : kRecurrentTotalHeadsBuckets) {
    if (total_heads <= max_heads) break;
    ++bucket;
  }
  const RecurrentCutoffTable& table = !fused_gating
      ? (has_initial_state ? kPrecomputedGatesMaxTokens
                           : kPrecomputedGatesNoInitialStateMaxTokens)
      : chunk_single_launch ? kFusedSingleLaunchMaxTokens
      : has_initial_state   ? kFusedTwoLaunchMaxTokens
                            : kFusedTwoLaunchNoInitialStateMaxTokens;
  return (state_dtype == at::kBFloat16 ? table.bf16_state
                                       : table.fp32_state)[bucket];
}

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
    const std::optional<FusedGating>& gating) {
  if (max_seqlen < 1 || max_seqlen > kPrefillRecurrentMaxTokensLimit) {
    return false;
  }
  // MTP rejects a negative scale; the chunked path supports it.
  if (!(scale >= 0.0f)) {
    return false;
  }
  // MTP supports K in {32, 64, 128}; K=192 uses the chunked path.
  const int64_t head_k = q.size(2);
  if (head_k != 32 && head_k != 64 && head_k != 128) {
    return false;
  }
  // MTP reads the initial state in the final state's dtype.
  if (!state_dtype_supported(output_state) || !output_state.is_contiguous()) {
    return false;
  }
  // Each initial-state slot must be contiguous; its leading stride may differ.
  if (initial_state.has_value()) {
    const auto& s = initial_state.value();
    if (s.scalar_type() != output_state.scalar_type() || s.dim() != 4 ||
        s.stride(3) != 1 || s.stride(2) != s.size(3) ||
        s.stride(1) != s.size(2) * s.size(3)) {
      return false;
    }
  }
  // MTP supports only the default softplus parameters.
  if (gating.has_value() &&
      (gating->softplus_beta != 1.0f || gating->softplus_threshold != 20.0f)) {
    return false;
  }
  const auto max_tokens = [&](bool chunk_single_launch) {
    return prefill_recurrent_max_tokens(
        num_seqs * v.size(1), output_state.scalar_type(),
        /*fused_gating=*/gating.has_value(), chunk_single_launch,
        initial_state.has_value());
  };
  const int two_launch_max = max_tokens(false);
  /* Only fused gating with an initial state can take the chunked single
   * launch at these lengths. Build its plan only when the launch mode changes
   * the answer. */
  if (!gating.has_value() || !initial_state.has_value()) {
    return max_seqlen <= two_launch_max;
  }
  const int single_launch_max = max_tokens(true);
  if (max_seqlen <= std::min(two_launch_max, single_launch_max)) return true;
  if (max_seqlen > std::max(two_launch_max, single_launch_max)) return false;
  // The chunked path's launch mode, as chunk_gated_delta_rule would pick it.
  at::Tensor out = output;
  at::Tensor state = output_state;
  const bool chunk_single_launch =
      single_launch_plan(
          queue, out, state, q, k, v, g, beta, num_seqs, max_seqlen,
          chunk_query_start_loc(cu_seqlens, num_seqs),
          initial_state_in_own_pool(initial_state, output_state)
              ? initial_state
              : std::optional<at::Tensor>(),
          /*carries_state=*/true,
          /*qk_prenormalized=*/!use_qk_l2norm, scale, gating)
          .has_value();
  return max_seqlen <=
      (chunk_single_launch ? single_launch_max : two_launch_max);
}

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
    const std::optional<FusedGating>& gating) {
  /* Requires both can_run checks and 1..max_seqlen tokens per sequence.
   * MTP then writes every final_state slot. */
  const int64_t batch_size = cu_seqlens.size(0) - 1;
  // A single sequence needs no offsets; batched MTP uses int32 offsets.
  at::Tensor query_start_loc;
  if (batch_size != 1) {
    query_start_loc = cu_seqlens.to(at::kInt).contiguous();
  }
  prefill_recurrent_mtp(
      queue, output, final_state, q, k, v, g, beta,
      gating.has_value() ? gating->A_log.const_data_ptr<float>() : nullptr,
      gating.has_value() ? gating->dt_bias.const_data_ptr<float>() : nullptr,
      initial_state.has_value() ? initial_state->const_data_ptr() : nullptr,
      initial_state.has_value() ? initial_state->stride(0) : 0,
      /*cache_indices=*/nullptr, /*has_initial_state=*/nullptr,
      /*zero_initial_state=*/!initial_state.has_value(),
      batch_size != 1 ? query_start_loc.const_data_ptr<int>() : nullptr,
      static_cast<int>(batch_size),
      static_cast<int>(batch_size != 1 ? max_seqlen : q.size(0)),
      scale, use_qk_l2norm);
}

} // namespace FLASH_NAMESPACE::gdn_xe3
