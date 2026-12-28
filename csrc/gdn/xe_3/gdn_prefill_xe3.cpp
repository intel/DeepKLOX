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

#include "gdn/kernels/xe35_device_info.hpp"
#include "gdn/xe_3/v2/gdn_prefill_fullchip.hpp"
#include "gdn/xe_3/v2/gdn_prefill_midbatch.hpp"
#include "gdn/xe_3/v2/gdn_prefill_smallbatch.hpp"

#include "gdn_conv_xe3.h"
#include "gdn_decode_xe3.h"
#include "gdn_instances_xe3.h"
#include "gdn_prefill_xe3.h"
#include "gdn_prefill_single_launch_conv_xe3.h"
#include "utils.h"
#include "gdn/gdn_host_checks.h"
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
    const std::optional<PrefillCheckpoints>& checkpoints,
    /* launch_mode='two' is exactly two launches: no context-parallel split. */
    bool no_cp_split) {
  static_assert(kPrefillCheckpointAlignment == deepklox::gdn::kChunkSize);
  static_assert(kPrefillCheckpointHeadSize == deepklox::gdn::kCheckpointHeadKDim);
  deepklox::gdn::GDNArguments args{};
  args.batch_size = batch_size;
  /* q/k/v/g/beta and output are all packed; the kernels pad only their own
   * workspaces, so a partial chunk copies nothing. */
  args.total_seqlen = gdn_dim_i32(q.size(0), "q.size(0)");
  args.total_virtual_seqlen = gdn_dim_i32(total_virtual, "total_virtual");
  args.packed_inputs = true;
  args.num_k_heads = gdn_dim_i32(k.size(1), "k.size(1)");
  args.num_v_heads = gdn_dim_i32(v.size(1), "v.size(1)");
  args.head_k_dim = gdn_dim_i32(q.size(2), "q.size(2)");
  args.head_v_dim = gdn_dim_i32(v.size(2), "v.size(2)");
  args.ssm_state_stride_0 = gdn_dim_i32(final_state.stride(0), "final_state.stride(0)");
  /* Always nonzero here. With qk_prenormalized the kernel takes q as
   * normalized but unscaled and applies it to the output rows; otherwise its
   * norm prologue applies it to q. */
  args.scale = scale;
  args.qk_prenormalized = qk_prenormalized;
  if (no_cp_split) args.cp_segments = 1;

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
    args.checkpoint_state = checkpoints->state.data_ptr();
    args.checkpoint_bf16 = checkpoints->state.scalar_type() == at::kBFloat16;
    args.checkpoint_cu_starts = checkpoints->cu_starts.const_data_ptr<int64_t>();
    args.checkpoint_rows = checkpoints->state.size(0);
    args.checkpoint_every = static_cast<int>(checkpoints->every);
  }

  // By the launcher's own rule for args.cp_segments, given the workspace.
  const int segments = deepklox::gdn::detail::fwd_o_segments(
      args.cp_segments, /*have_workspace=*/true,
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

PrefillLaunches parse_prefill_launches(const std::string& launch_mode) {
  if (launch_mode == "auto") return PrefillLaunches::kAuto;
  if (launch_mode == "single") return PrefillLaunches::kSingle;
  if (launch_mode == "two") return PrefillLaunches::kTwo;
  TORCH_CHECK(false, "GDN prefill: launch_mode must be 'auto', 'single' or "
              "'two', got '", launch_mode, "'");
}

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
                 const std::optional<PrefillCheckpoints> &checkpoints,
                 bool no_cp_split) {
  const int64_t total_virtual = padded_rows_bound(q.size(0), batch_size);
  /* q/k/v: bf16 only (can_run), since an fp16 instantiation would compile a
   * second copy of both kernels for an uncovered path. The state: fp32 or
   * bf16. */
  auto launch = [&](auto state_tag) {
    launch_gdn_prefill<cutlass::bfloat16_t, decltype(state_tag)>(
        queue, output, final_state, q, k, v, g, beta,
        static_cast<int>(batch_size), total_virtual, query_start_loc,
        kernel_initial_state, carries_state, qk_prenormalized, scale, gating,
        checkpoints, no_cp_split);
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
    PrefillLaunches launches,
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
  const bool stride_differs = initial_state.has_value() &&
      !initial_state_in_own_pool(initial_state, final_state);
  TORCH_CHECK(
      q.size(0) == 0 || !stride_differs || launches != PrefillLaunches::kSingle,
      "Xe3p chunk_gated_delta_rule: launch_mode='single' needs initial_state "
      "and output_state with the same stride(0); aligning them is one more "
      "launch");
  if (q.size(0) == 0 || stride_differs) {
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

  const bool defer_to_ragged_split =
      !checkpoints.has_value() && final_state.scalar_type() != at::kBFloat16 &&
      q.size(1) == kSplitKHeads &&
      v.size(1) == kSplitVPerKHeads * kSplitKHeads &&
      queue.ext_oneapi_get_state() ==
          sycl::ext::oneapi::experimental::queue_state::executing &&
      find_ragged_split(host_starts, batch_size, q.size(0)).has_value();

  /* Specialized Xe3P prefill kernels (D = 128, launch_mode 'auto' only:
   * 'single' and 'two' name the kernels that run). FullChip and MidBatch run
   * without checkpoints; SmallBatch also stores 64 B-aligned checkpoints. Their
   * persistent grids take one work-group per Xe-core, so every gate is a fill
   * of the device's Xe-core count X (xe_core_count_of):
   *   G == 3:
   *     - FullChip<3>    : B * HK >= 3X/4, L >= 1024 (no checkpoints)
   *     - MidBatch<3>    : (X/2 <= B * HK < 3X/4 && L >= 256) [VS=2] or
   *                        (B * HK >= 3X/4 && 64 <= L < 1024, and
   *                         B * HK <= X below L = 256) [VS=1] (no checkpoints)
   *     - SmallBatch     : B * HK < X/2 (<= X/3 and B == 1 or eager host
   *                        offsets with 64 B-aligned checkpoints), L >= 256
   *   Even G (G = 2, 4, 8, ...; HV % (2 * HK) == 0, units = B * (HV / 2),
   *           no checkpoints):
   *     - FullChip<2, 1> : units > X/2, L >= 128
   *     - FullChip<2, 2> : (3X/8 <= units <= X/2 && L >= 128) or
   *                        (X/4 <= units < 3X/8 && 128 <= L <= 1024)
   * Grids are min(work, X) work-groups; the SmallBatch window holds at most
   * 3/2 of the device's L2 (l2_bytes_of). A device that reports no Xe-cores or
   * no L2 takes the kernels below. */
  const int64_t xe_cores =
      deepklox::gdn::detail::xe_core_count_of(queue.get_device());
  const int64_t l2_bytes =
      deepklox::gdn::detail::l2_bytes_of(queue.get_device());
  if (launches == PrefillLaunches::kAuto && xe_cores > 0 && l2_bytes > 0 &&
      !defer_to_ragged_split && q.size(2) == 128 && v.size(2) == 128 &&
      (v.size(1) == 3 * q.size(1) || v.size(1) % (2 * q.size(1)) == 0)) {
    const int64_t hk = q.size(1);
    const int64_t hv = v.size(1);
    const bool is_g3 = (hv == 3 * hk);
    const int64_t bh = batch_size * hk;
    const int64_t eff_max_len =
        (batch_size == 1) ? q.size(0)
                          : ((max_seqlen > 0) ? max_seqlen : q.size(0));
    const int64_t elem_bytes =
        (final_state.scalar_type() == at::kBFloat16) ? 2 : 4;
    auto aligned = [](const void* ptr, size_t a) {
      return ptr == nullptr || reinterpret_cast<uintptr_t>(ptr) % a == 0;
    };
    const bool aligned_ok =
        aligned(final_state.data_ptr(), 64) &&
        (final_state.stride(0) * elem_bytes) % 64 == 0 &&
        (!kernel_initial_state.has_value() ||
         aligned(kernel_initial_state->const_data_ptr(), 64)) &&
        aligned(q.const_data_ptr(), 64) && aligned(k.const_data_ptr(), 64) &&
        aligned(v.const_data_ptr(), 64) && aligned(output.data_ptr(), 16) &&
        (hv * 128 * 2) <= (int64_t{1} << 24) &&
        q.size(0) <= (int64_t{1} << 24);
    auto fill_base =
        [&](deepklox::gdn::prefill_common::GdnPrefillParamsBase& bp) {
          using Bf16 = deepklox::gdn::prefill_common::Bf16;
          bp.q = reinterpret_cast<const Bf16*>(q.const_data_ptr());
          bp.k = reinterpret_cast<const Bf16*>(k.const_data_ptr());
          bp.v = reinterpret_cast<const Bf16*>(v.const_data_ptr());
          bp.g = g.const_data_ptr<float>();
          bp.beta = beta.const_data_ptr<float>();
          bp.A_log = gating.has_value() ? gating->A_log.const_data_ptr<float>()
                                        : nullptr;
          bp.dt_bias = gating.has_value()
                           ? gating->dt_bias.const_data_ptr<float>()
                           : nullptr;
          if (query_start_loc.has_value()) {
            if (query_start_loc->scalar_type() == at::kLong) {
              bp.cu_seqlens_i64 = query_start_loc->const_data_ptr<int64_t>();
            } else {
              bp.cu_seqlens_i32 = query_start_loc->const_data_ptr<int>();
            }
          }
          bp.state_in = kernel_initial_state.has_value()
                            ? kernel_initial_state->const_data_ptr()
                            : nullptr;
          bp.state_out = final_state.data_ptr();
          bp.state_stride_0 = final_state.stride(0);
          bp.out = reinterpret_cast<Bf16*>(output.data_ptr());
          bp.batch_size = static_cast<int>(batch_size);
          bp.total_seqlen = static_cast<int>(q.size(0));
          bp.num_k_heads = static_cast<int>(hk);
          bp.num_v_heads = static_cast<int>(hv);
          bp.scale = scale;
          bp.softplus_beta = gating.has_value() ? gating->softplus_beta : 1.0f;
          bp.softplus_threshold =
              gating.has_value() ? gating->softplus_threshold : 20.0f;
          bp.use_qk_l2norm = use_qk_l2norm;
          bp.gates_precomputed = !gating.has_value();
          bp.carries_state = carries_state;
        };
    const bool is_bf16_state = (final_state.scalar_type() == at::kBFloat16);
    if (!checkpoints.has_value() && !is_g3) {
      const int64_t units_g2 = batch_size * (hv / 2);
      const bool use_g2_vs1 = (2 * units_g2 > xe_cores && eff_max_len >= 128);
      const bool use_g2_vs2 =
          ((8 * units_g2 >= 3 * xe_cores && 2 * units_g2 <= xe_cores &&
            eff_max_len >= 128) ||
           (4 * units_g2 >= xe_cores && 8 * units_g2 < 3 * xe_cores &&
            eff_max_len >= 128 && eff_max_len <= 1024));
      if (aligned_ok && (use_g2_vs1 || use_g2_vs2)) {
        namespace fc = deepklox::gdn::prefill_fc;
        fc::FullChipParams fp{};
        fill_base(fp);
        if (use_g2_vs2) {
          fp.grid_wgs =
              static_cast<int>(std::min<int64_t>(units_g2 * 2, xe_cores));
          if (is_bf16_state) {
            fc::launch_prefill_fullchip<fc::Bf16, 2, 2>(queue, fp);
          } else {
            fc::launch_prefill_fullchip<float, 2, 2>(queue, fp);
          }
        } else {
          fp.grid_wgs = static_cast<int>(std::min<int64_t>(units_g2, xe_cores));
          if (is_bf16_state) {
            fc::launch_prefill_fullchip<fc::Bf16, 2, 1>(queue, fp);
          } else {
            fc::launch_prefill_fullchip<float, 2, 1>(queue, fp);
          }
        }
        return;
      }
    }
    /* The G=3 gates below pick a kernel by sequence length. With two or
     * more sequences and no host offsets the op knows no longest sequence
     * and eff_max_len is the total token count, so a batch of short
     * sequences would look long and take a v2 kernel that is slower there
     * than the fallback. These gates use the mean length instead: exact
     * for equal lengths, never above the longest one. It only picks the
     * kernel; the SmallBatch chunk count below keeps its safe bound. */
    const int64_t g3_len =
        (batch_size > 1 && max_seqlen <= 0)
            ? (q.size(0) + batch_size - 1) / batch_size
            : eff_max_len;
    if (!checkpoints.has_value() && is_g3 && aligned_ok &&
        4 * bh >= 3 * xe_cores && g3_len >= 1024) {
      namespace fc = deepklox::gdn::prefill_fc;
      fc::FullChipParams fp{};
      fill_base(fp);
      fp.grid_wgs = static_cast<int>(std::min<int64_t>(bh, xe_cores));
      if (is_bf16_state) {
        fc::launch_prefill_fullchip<fc::Bf16, 3>(queue, fp);
      } else {
        fc::launch_prefill_fullchip<float, 3>(queue, fp);
      }
      return;
    }
    const bool use_mb_vs2 = (is_g3 && 2 * bh >= xe_cores &&
                             4 * bh < 3 * xe_cores && g3_len >= 256);
    const bool use_mb_vs1 =
        (is_g3 && 4 * bh >= 3 * xe_cores && g3_len >= 64 && g3_len < 1024 &&
         (g3_len >= 256 || bh <= xe_cores));
    if (!checkpoints.has_value() && aligned_ok && (use_mb_vs2 || use_mb_vs1)) {
      namespace mb = deepklox::gdn::prefill_mb;
      mb::MidBatchParams mp{};
      fill_base(mp);
      mp.grid_wgs = static_cast<int>(
          std::min<int64_t>(bh * (use_mb_vs2 ? 2 : 1), xe_cores));
      if (use_mb_vs2) {
        if (is_bf16_state) {
          mb::launch_prefill_midbatch<mb::Bf16, 3, 2>(queue, mp);
        } else {
          mb::launch_prefill_midbatch<float, 3, 2>(queue, mp);
        }
      } else {
        if (is_bf16_state) {
          mb::launch_prefill_midbatch<mb::Bf16, 3, 1>(queue, mp);
        } else {
          mb::launch_prefill_midbatch<float, 3, 1>(queue, mp);
        }
      }
      return;
    }
    namespace sb = deepklox::gdn::prefill_sb;
    const bool has_ckpt_rows =
        checkpoints.has_value() && checkpoints->state.size(0) > 0;
    const bool ckpt_ok =
        !has_ckpt_rows ||
        (aligned(checkpoints->state.data_ptr(), 64) &&
         checkpoints->every > 0 && checkpoints->every % sb::kChunkSize == 0);
    const bool eager_host_offsets =
        host_starts.has_value() &&
        queue.ext_oneapi_get_state() ==
            sycl::ext::oneapi::experimental::queue_state::executing;
    // One P2 wave holds 2 * xe_cores WGs out of B * HV * 2 = 6 * bh; without
    // exact sequence lengths, B > 1 sizes windows from total tokens.
    const bool sb_bh_ok = checkpoints.has_value()
        ? (3 * bh <= xe_cores && (batch_size == 1 || eager_host_offsets))
        : (2 * bh < xe_cores);
    if (is_g3 && aligned_ok && ckpt_ok && sb_bh_ok && g3_len >= 256) {
      /* The host loop below launches one window per auto_win chunks, so the
       * chunk count must cover the longest sequence. Only host offsets of an
       * eager call give that length exactly: while a graph records, the count
       * is baked into the recording, so a replay with a longer sequence would
       * lose its last chunks without an error. Elsewhere the count comes from the total
       * token count, an upper bound (a window past a sequence's end returns
       * at once). */
      const int64_t chunk_len_bound =
          (batch_size == 1 || eager_host_offsets) ? eff_max_len : q.size(0);
      const int max_chunks = static_cast<int>(
          (chunk_len_bound + sb::kChunkSize - 1) / sb::kChunkSize);
      const size_t l2_per_chunk =
          static_cast<size_t>(batch_size) *
          (static_cast<size_t>(hk) * 32768u +
           static_cast<size_t>(hv) * sb::SmallBatchLayout::kSlotBytes);
      const int64_t window_bytes = 3 * l2_bytes / 2;
      const int auto_win = static_cast<int>(std::max<int64_t>(
          1, std::min<int64_t>(max_chunks, window_bytes / static_cast<int64_t>(
                                                              l2_per_chunk))));
      const int64_t ws_bytes =
          static_cast<int64_t>(batch_size) * hv * auto_win *
          static_cast<int64_t>(sb::SmallBatchLayout::kSlotBytes);
      auto ws_tensor = at::empty({ws_bytes}, q.options().dtype(at::kByte));
      // Keep inter-window state in FP32 when BF16 state spans multiple windows
      // so the final state is rounded to BF16 once at sequence completion.
      const bool multi_win_bf16 = is_bf16_state && (max_chunks > auto_win);
      at::Tensor tmp_f32_state;
      if (multi_win_bf16) {
        tmp_f32_state =
            at::empty({batch_size, hv, 128, 128}, q.options().dtype(at::kFloat));
        if (carries_state) {
          tmp_f32_state.copy_(kernel_initial_state.has_value()
                                  ? kernel_initial_state.value()
                                  : final_state);
        }
      }
      if (has_ckpt_rows) {
        sb::SmallBatchCkptParams sp{};
        fill_base(sp);
        sp.ws = ws_tensor.data_ptr<uint8_t>();
        sp.max_chunks = max_chunks;
        if (multi_win_bf16) {
          sp.state_in = nullptr;
          sp.state_out = tmp_f32_state.data_ptr();
          sp.state_stride_0 = tmp_f32_state.stride(0);
        }
        sp.ckpt_state = checkpoints->state.data_ptr();
        sp.ckpt_cu_starts = checkpoints->cu_starts.const_data_ptr<int64_t>();
        sp.ckpt_rows = checkpoints->state.size(0);
        sp.ckpt_stride = checkpoints->every / sb::kChunkSize;
        const bool bf16_ckpt =
            checkpoints->state.scalar_type() == at::kBFloat16;
        const bool p2_bf16_state = is_bf16_state && !multi_win_bf16;
        for (int c_off = 0; c_off < max_chunks; c_off += auto_win) {
          sp.chunk_off = c_off;
          sp.win_chunks = std::min(auto_win, max_chunks - c_off);
          sb::launch_prefill_smallbatch_p1<3>(queue, sp);
          sb::launch_prefill_smallbatch_p2_ckpt(queue, sp, p2_bf16_state,
                                                bf16_ckpt);
        }
      } else {
        sb::SmallBatchParams sp{};
        fill_base(sp);
        sp.ws = ws_tensor.data_ptr<uint8_t>();
        sp.max_chunks = max_chunks;
        if (multi_win_bf16) {
          sp.state_in = nullptr;
          sp.state_out = tmp_f32_state.data_ptr();
          sp.state_stride_0 = tmp_f32_state.stride(0);
        }
        for (int c_off = 0; c_off < max_chunks; c_off += auto_win) {
          sp.chunk_off = c_off;
          sp.win_chunks = std::min(auto_win, max_chunks - c_off);
          if (is_bf16_state && !multi_win_bf16) {
            sb::launch_prefill_smallbatch_window<sb::Bf16, 3, 2>(queue, sp);
          } else {
            sb::launch_prefill_smallbatch_window<float, 3, 2>(queue, sp);
          }
        }
      }
      if (multi_win_bf16) {
        final_state.copy_(tmp_f32_state);
      }
      return;
    }
  }

  /* The single launch, where the rules at chunk_gated_delta_rule send the
   * problem (gdn_prefill_xe3.h), or wherever it covers it under kSingle. */
  std::optional<sl::PrefillArguments> unbalanced;
  if (launches != PrefillLaunches::kTwo) {
    const bool forced = launches == PrefillLaunches::kSingle;
    if (const auto plan = single_launch_plan(
            queue, output, final_state, q, k, v, g, beta, batch_size,
            max_seqlen, query_start_loc, kernel_initial_state, carries_state,
            qk_prenormalized, scale, gating, checkpoints,
            /*require_pays_off=*/!forced, forced ? nullptr : &unbalanced)) {
      sl::launch_prefill(queue, *plan);
      return;
    }
    TORCH_CHECK(
        !forced,
        "Xe3p chunk_gated_delta_rule: launch_mode='single' does not cover "
        "this problem. It needs K = V = 128; Hv / Hk of 2, 3, 4 or 8; bf16 "
        "q/k/v and output; dense tensors and state slots on 64-byte lines; T "
        "below 2^24; checkpoints every multiple of 64 tokens; and a device with "
        "the kernel's SLM and work-group size");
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
    if (rest->has_initial_state != nullptr)
      rest->has_initial_state += r.begin;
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
   * asked for once more; the split is skipped only if it still matches, or if
   * the side stream already records a graph (another thread's capture). A
   * capture that starts on it during this call is not detected. */
  const c10::xpu::XPUStream current = c10::xpu::getCurrentXPUStream();
  std::optional<c10::xpu::XPUStream> side;
  if (split.has_value()) {
    for (int i = 0; i < 2 && (!side || *side == current); ++i)
      side = c10::xpu::getStreamFromPool(current.priority(),
                                         current.device_index());
    if (*side == current ||
        side->queue().ext_oneapi_get_state() !=
            sycl::ext::oneapi::experimental::queue_state::executing)
      split.reset();
  }
  if (!split.has_value()) {
    run_chunked(queue, output, final_state, q, k, v, g, beta, batch_size,
                query_start_loc, kernel_initial_state, carries_state,
                qk_prenormalized, scale, gating, checkpoints,
                /*no_cp_split=*/launches == PrefillLaunches::kTwo);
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
                carries_state, qk_prenormalized, scale, gating, std::nullopt,
                /*no_cp_split=*/false);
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
  const int batch_size =
      gdn_dim_i32(query_start_loc.size(0) - 1, "query_start_loc.size(0) - 1");
  const int64_t total_tokens = x.size(1);
  ConvLaunchArgs args;
  auto& g = args.gdn;
  g.batch_size = batch_size;
  g.total_seqlen = gdn_dim_i32(total_tokens, "total_tokens");
  /* The exact padded total when the caller has the lengths: the launcher's
   * fallback rule counts launch 1's items from it. */
  g.total_virtual_seqlen = gdn_dim_i32(
      total_virtual >= 0 ? total_virtual : padded_rows_bound(total_tokens, batch_size),
      "total_virtual");
  g.packed_inputs = true;
  g.num_k_heads = gdn_dim_i32(num_k_heads, "num_k_heads");
  g.num_v_heads = gdn_dim_i32(num_v_heads, "num_v_heads");
  g.head_k_dim = gdn_dim_i32(head_k_dim, "head_k_dim");
  g.head_v_dim = gdn_dim_i32(head_v_dim, "head_v_dim");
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
  c.conv_width = gdn_dim_i32(weight.size(1), "weight.size(1)");
  // x's rows are mixed_qkv's, x.stride(1) apart.
  c.mixed_qkvz_row_elems =
      gdn_dim_i32(total_tokens > 1 ? x.stride(1) : x.size(0), "x row pitch");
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
    const HostSeqOffsets& host_offsets,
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
          x, weight, bias, conv_states, query_start_loc, host_offsets,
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

namespace {

using deepklox::gdn::single_launch::kChunkTokens;
using deepklox::gdn::single_launch::lengths_balanced;
using deepklox::gdn::single_launch::PrefillArguments;

/* Rule of chunk_gated_delta_rule_with_conv's automatic route: conv kernel plus
 * single launch, or the conv inside the two chunk kernels. A cell holds, per
 * (K heads, V/K ratio), the mean-length bounds above which the chunk kernels
 * win; 0 disables a bound. The k* constants below are the other cut-offs. */
struct ConvThenPrefillCell {
  int64_t k_heads;
  int64_t kv_ratio;
  /* Means from here on keep the chunk kernels: at kFewUnits units or fewer
   * (few_units_max_mean), at any size (max_mean); 0: no bound. */
  int64_t few_units_max_mean;
  int64_t max_mean;
  int64_t many_units_max_mean; // the same at kManyUnits units or more
  int64_t mid_min_units; // the mid band's bounds; mid_min_mean 0: no band
  int64_t mid_min_mean;
  bool recurrent; // with_conv may take the recurrent route in this cell
};
inline constexpr ConvThenPrefillCell kConvThenPrefillCells[] = {
    {16, 2, 1024, 0, 0, 0, 0, true},
    {16, 3, 256, 0, 0, 64, 64, true},
    {8, 3, 256, 0, 0, 64, 64, true},
    {16, 4, 0, 1024, 384, 0, 40, false},
    {16, 8, 0, 1024, 384, 0, 40, false},
};
inline constexpr int64_t kFewUnits = 16;
inline constexpr int64_t kManyUnits = 256;
inline constexpr int64_t kBf16FewUnits = 32;
inline constexpr int64_t kBf16LongSeqTokens = 4096;
inline constexpr int64_t kSlowChunkKernelChunks = 10;
inline constexpr int64_t kBf16Ratio3UnitsPerChunk = 256;
inline constexpr int64_t kBf16Ratio3ShortSeqTokens = 32;
inline constexpr int64_t kBf16Ratio3ShortSeqMaxUnits = 128;
/* The widest V/K ratio with_conv's route takes a bf16 state at. */
inline constexpr int64_t kBf16StateMaxRatio = 3;
inline constexpr int64_t kMidBandTokensPerKHead = 16384;
inline constexpr int64_t kMidBandMaxMean = 2048;

/* Whether the sequences are kSlowChunkKernelChunks chunks long: by the mean,
 * and by the longest sequence too where the host knows it. */
bool lengths_slow_chunk_count(const PrefillArguments& a) {
  const auto chunks = [](int64_t tokens) {
    return (tokens + kChunkTokens - 1) / kChunkTokens;
  };
  if (chunks(a.total_seqlen / a.batch_size) != kSlowChunkKernelChunks)
    return false;
  return a.max_seqlen <= 0 || chunks(a.max_seqlen) == kSlowChunkKernelChunks;
}

/* The problem's cell in kConvThenPrefillCells, or null. */
const ConvThenPrefillCell* conv_then_prefill_cell(int64_t k_heads,
                                                  int64_t v_heads) {
  if (k_heads < 1 || v_heads % k_heads != 0)
    return nullptr;
  for (const ConvThenPrefillCell& c : kConvThenPrefillCells)
    if (c.k_heads == k_heads && c.kv_ratio == v_heads / k_heads)
      return &c;
  return nullptr;
}

bool conv_then_prefill_pays_off(const PrefillArguments& a) {
  if (a.batch_size < 1 || a.state_in == nullptr || a.gates_precomputed)
    return false;
  const ConvThenPrefillCell* c =
      conv_then_prefill_cell(a.num_k_heads, a.num_v_heads);
  if (c == nullptr || (a.bf16_state && c->kv_ratio > kBf16StateMaxRatio))
    return false;
  // Without the longest sequence an uneven batch would pass as balanced.
  if (a.batch_size > 1 && a.max_seqlen <= 0)
    return false;
  const int64_t mean = a.total_seqlen / a.batch_size;
  const int64_t units = a.batch_size * a.num_k_heads;
  if (c->few_units_max_mean > 0 && units <= kFewUnits &&
      mean >= c->few_units_max_mean)
    return false;
  if (c->max_mean > 0 && mean >= c->max_mean)
    return false;
  if (c->many_units_max_mean > 0 && units >= kManyUnits &&
      mean >= c->many_units_max_mean && !lengths_slow_chunk_count(a))
    return false;
  if (a.bf16_state && c->kv_ratio == 2 && units <= kBf16FewUnits &&
      mean >= kBf16LongSeqTokens)
    return false;
  const int64_t mean_chunks = (mean + kChunkTokens - 1) / kChunkTokens;
  if (a.bf16_state && c->kv_ratio == 3 &&
      mean_chunks * kBf16Ratio3UnitsPerChunk <= units)
    return false;
  if (a.bf16_state && c->kv_ratio == 3 && mean <= kBf16Ratio3ShortSeqTokens &&
      units > kBf16FewUnits && units < kBf16Ratio3ShortSeqMaxUnits)
    return false;
  if (c->mid_min_mean > 0 && units >= c->mid_min_units &&
      mean >= c->mid_min_mean && mean < kMidBandMaxMean &&
      units * mean >= kMidBandTokensPerKHead && !lengths_slow_chunk_count(a))
    return false;
  return lengths_balanced(a);
}

/* with_conv's route through the conv kernel: causal_conv1d_fn's split
 * q/k/v, the raw b/a gates as fp32 [T, Hv] each (written by the conv launch),
 * then the recurrent kernel or the single launch, whichever the rules pick
 * (conv_then_prefill_pays_off, prefill_recurrent_max_tokens); or the conv
 * inside the single launch, where conv_in_single_launch_pays_off holds (also
 * for head counts without a cell). `forced` skips the rules and takes the
 * conv kernel then the single launch wherever it covers the problem.
 * Decides before the conv rolls conv_states, and launches nothing when it
 * returns false. */
bool run_conv_then_prefill(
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
    int64_t max_seqlen,
    bool forced) {
  // Unforced, a route runs only in the cells that list it.
  const auto* const cell = conv_then_prefill_cell(num_k_heads, num_v_heads);
  if (!forced && (head_k_dim != deepklox::gdn::single_launch::kHeadKDim ||
                  head_v_dim != deepklox::gdn::single_launch::kHeadVDim)) {
    return false;
  }
  const int64_t batch_size = query_start_loc.size(0) - 1;
  const int64_t total_tokens = x.size(1);
  deepklox::gdn::single_launch::PrefillArguments shape{};
  shape.batch_size = batch_size;
  shape.total_seqlen = total_tokens;
  shape.max_seqlen = max_seqlen;
  shape.num_k_heads = num_k_heads;
  shape.num_v_heads = num_v_heads;
  shape.gates_precomputed = false;
  shape.bf16_state = final_state.scalar_type() == at::kBFloat16;
  shape.state_in =
      initial_state.has_value() ? initial_state->const_data_ptr() : nullptr;
  // The conv inside the single launch has cells of its own.
  const bool fused_route =
      !forced && conv_in_single_launch_pays_off(shape, false);
  if (!forced && cell == nullptr && !fused_route) {
    return false;
  }
  /* The rules on the shapes first, so a call that keeps the chunk kernels
   * allocates nothing here unless the recurrent kernel may run; the checks on
   * the buffers follow below. */
  // The recurrent kernel takes no negative scale; the single launch does.
  // The larger of the two cutoffs bounds can_run's below, which also needs
  // the buffers.
  const auto recurrent_max_tokens = [&](bool chunk_single_launch) {
    return prefill_recurrent_max_tokens(
        batch_size * num_v_heads, final_state.scalar_type(),
        /*fused_gating=*/true, chunk_single_launch,
        initial_state.has_value());
  };
  const bool may_recur = !forced && cell != nullptr && cell->recurrent &&
                         scale >= 0.0f && max_seqlen >= 1 &&
                         max_seqlen <= std::max(recurrent_max_tokens(false),
                                                recurrent_max_tokens(true));
  if (!forced && !may_recur && !fused_route &&
      !conv_then_prefill_pays_off(shape)) {
    return false;
  }
  /* q, k, v and ba ([0] = b, [1] = a) in one allocation; q, k, v and b start
   * 64 B-aligned, a at b + total_tokens * num_v_heads floats. */
  const int64_t qk_elems = total_tokens * num_k_heads * head_k_dim;
  const int64_t v_elems = total_tokens * num_v_heads * head_v_dim;
  const int64_t ba_elems = 2 * total_tokens * num_v_heads;
  const int64_t act_bytes = x.element_size();
  auto aligned = [](int64_t bytes) { return (bytes + 63) / 64 * 64; };
  const int64_t k_at = aligned(qk_elems * act_bytes);
  const int64_t v_at = k_at + aligned(qk_elems * act_bytes);
  const int64_t ba_at = v_at + aligned(v_elems * act_bytes);
  at::Tensor workspace = at::empty(
      {ba_at + ba_elems * int64_t(sizeof(float))}, x.options().dtype(at::kByte));
  auto carve = [&](int64_t at, int64_t elems, at::ScalarType type,
                   at::IntArrayRef shape) {
    return workspace.narrow(0, at, elems * at::elementSize(type))
        .view(type)
        .view(shape);
  };
  at::Tensor q = carve(0, qk_elems, x.scalar_type(),
                       {total_tokens, num_k_heads, head_k_dim});
  at::Tensor k = carve(k_at, qk_elems, x.scalar_type(),
                       {total_tokens, num_k_heads, head_k_dim});
  at::Tensor v = carve(v_at, v_elems, x.scalar_type(),
                       {total_tokens, num_v_heads, head_v_dim});
  at::Tensor ba = carve(ba_at, ba_elems, at::kFloat,
                        {2, total_tokens, num_v_heads});
  const at::Tensor b = ba.select(0, 0);
  const at::Tensor a = ba.select(0, 1);
  const std::optional<FusedGating> fused = gating;
  const bool* const carries =
      initial_state.has_value() && has_initial_state.has_value()
      ? has_initial_state->const_data_ptr<bool>() : nullptr;

  const bool recurrent = may_recur &&
      can_run_chunk_gated_delta_rule_recurrent(
          queue, output, q, k, v, a, b, initial_state, final_state,
          query_start_loc, batch_size, max_seqlen, /*use_qk_l2norm=*/true,
          scale, fused);
  std::optional<deepklox::gdn::single_launch::PrefillArguments> plan;
  // The env override asks for the fused kernel first, the recurrent kernel
  // staying the fallback where the fused kernel declines.
  const bool fused_first = fused_route && conv_in_single_launch_forced_on();
  if (!recurrent || fused_first) {
    std::optional<at::Tensor> starts;
    if (batch_size != 1) {
      starts = query_start_loc;
    }
    plan = single_launch_plan(
        queue, output, final_state, q, k, v, a, b, batch_size, max_seqlen,
        starts, initial_state, /*carries_state=*/initial_state.has_value(),
        /*qk_prenormalized=*/false, scale, fused, /*checkpoints=*/std::nullopt,
        /*require_pays_off=*/false);
    if (!plan) {
      if (!recurrent) {
        return false;
      }
    }
  }
  if (plan) {
    const bool conv_single =
        forced || (cell != nullptr && conv_then_prefill_pays_off(*plan));
    if (!fused_route && !conv_single && !recurrent) {
      return false;
    }
    plan->has_initial_state = carries;
    // Forced, only DEEPKLOX_GDN_CONV_IN_SINGLE_LAUNCH=1 takes the fused kernel.
    if ((forced ? conv_in_single_launch_pays_off(*plan, true) : fused_route) &&
        run_conv_in_single_launch(queue, *plan, x, weight, weight_tap_major,
                                  bias, mixed_ba, conv_states, cache_indices,
                                  has_initial_state, use_silu)) {
      return true;
    }
    // Where the fused kernel declines, only a cell's own route runs here.
    if (!conv_single && !recurrent) {
      return false;
    }
    // has_initial_state takes its own instances: the plan was checked without.
    if (!recurrent && carries != nullptr &&
        !deepklox::gdn::single_launch::prefill_supported(queue, *plan)) {
      return false;
    }
  }

  // Same queue: the conv launch writes q/k/v (and ba when it can) before the
  // prefill reads them.
  if (!causal_conv1d_fn(
          queue, q, k, v, x, weight, weight_tap_major, bias, conv_states,
          cache_indices, has_initial_state, query_start_loc, num_k_heads,
          num_v_heads, head_k_dim, head_v_dim, use_silu,
          /*apply_l2norm=*/false, mixed_ba, ba)) {
    ba.copy_(mixed_ba.view({total_tokens, 2, num_v_heads}).permute({1, 0, 2}));
  }
  if (recurrent) {
    chunk_gated_delta_rule_recurrent(
        queue, output, final_state, q, k, v, a, b, initial_state,
        query_start_loc, max_seqlen, /*use_qk_l2norm=*/true, scale, fused,
        carries);
  } else {
    deepklox::gdn::single_launch::launch_prefill(queue, *plan);
  }
  return true;
}

} // namespace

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
    PrefillLaunches launches) {
  /* Precondition: the caller has TORCH_CHECKed
   * can_run_chunk_gated_delta_rule_with_conv on these arguments. */
  TORCH_CHECK(launches != PrefillLaunches::kTwo || conv_in_chunk_kernels,
              "Xe3p chunk_gated_delta_rule_with_conv: launch_mode='two' needs "
              "conv_placement='chunk_kernels'");
  using T = cutlass::bfloat16_t;
  const int batch_size =
      gdn_dim_i32(query_start_loc.size(0) - 1, "query_start_loc.size(0) - 1");
  const int64_t total_tokens = x.size(1);

  TORCH_CHECK(
      !initial_state.has_value() ||
          initial_state->scalar_type() == final_state.scalar_type(),
      "Xe3p chunk_gated_delta_rule_with_conv: initial_state and final_state "
      "must share a dtype (the kernels read the initial state in the final "
      "state's dtype)");
  const bool state_realigned = initial_state.has_value() &&
      initial_state->stride(0) != final_state.stride(0);
  /* Forced modes are checked before anything is written, so a rejected call
   * leaves final_state and conv_states as passed. An empty x launches
   * nothing in any mode. */
  if (total_tokens > 0 && launches == PrefillLaunches::kSingle) {
    TORCH_CHECK(conv_in_chunk_kernels && round_v && !state_realigned,
                "Xe3p chunk_gated_delta_rule_with_conv: launch_mode='single' "
                "cannot run this problem in one launch: it needs "
                "conv_placement='chunk_kernels', round_v=True and an "
                "initial_state with output_state's stride(0); "
                "launch_mode='auto' runs the chunk kernels instead");
  }
  if (total_tokens > 0 && launches == PrefillLaunches::kTwo) {
    const auto [c, g] = make_conv_launch_args(
        x, weight, query_start_loc, num_k_heads, num_v_heads, head_k_dim,
        head_v_dim, total_virtual, longest_seqlen, conv_in_chunk_kernels);
    const char* reason =
        deepklox::gdn::detail::chunk_kernels_fall_back_reason<T>(queue, c, g);
    TORCH_CHECK(reason == nullptr,
                "Xe3p chunk_gated_delta_rule_with_conv: launch_mode='two' "
                "cannot run this problem in two launches: ", reason,
                "; launch_mode='auto' runs the conv as its own kernel instead");
  }
  /* As in chunk_gated_delta_rule: an empty x launches nothing, and an
   * initial_state with another stride is copied into final_state first. */
  std::optional<at::Tensor> kernel_initial_state = initial_state;
  if (total_tokens == 0 || state_realigned) {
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

  /* Only the default placement is routed: kSeparateKernel keeps the chunk
   * kernels, and round_v false asks for the in-kernel conv's fp32 v, which
   * only they give. An initial state copied into final_state above stays on
   * them too. */
  const bool routable = conv_in_chunk_kernels && round_v &&
      kernel_initial_state.has_value() == initial_state.has_value();
  const auto run_route = [&](bool forced) {
    return routable &&
        run_conv_then_prefill(
            queue, output, final_state, x, weight, weight_tap_major, bias,
            mixed_ba, conv_states, cache_indices, has_initial_state,
            query_start_loc, kernel_initial_state, num_k_heads, num_v_heads,
            head_k_dim, head_v_dim, use_silu, scale, gating, max_seqlen,
            forced);
  };
  if (launches == PrefillLaunches::kSingle) {
    TORCH_CHECK(run_route(/*forced=*/true),
                "Xe3p chunk_gated_delta_rule_with_conv: launch_mode='single' "
                "cannot run this problem in one launch (it needs round_v=True "
                "and a problem the single-launch prefill covers); "
                "launch_mode='auto' runs the chunk kernels instead");
    return;
  }
  if (launches == PrefillLaunches::kAuto && run_route(/*forced=*/false)) {
    return;
  }

  const at::Tensor wt = weight_tap_major.has_value()
      ? weight_tap_major.value() : weight.t().contiguous();

  auto [c, g] = make_conv_launch_args(
      x, weight, query_start_loc, num_k_heads, num_v_heads, head_k_dim,
      head_v_dim, total_virtual, longest_seqlen, conv_in_chunk_kernels);
  g.ssm_state_stride_0 = gdn_dim_i32(final_state.stride(0), "final_state.stride(0)");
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
  c.conv_state_stride_slot = gdn_dim_i32(conv_states.stride(0), "conv_states.stride(0)");
  c.conv_state_stride_tap = gdn_dim_i32(conv_states.stride(2), "conv_states.stride(2)");
  c.conv_state_stride_chan = gdn_dim_i32(conv_states.stride(1), "conv_states.stride(1)");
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
// Precomputed gates use one table in either launch mode; the single launch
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
  /* Only fused gating with an initial state has a single-launch cutoff.
   * Build its plan only when the launch mode changes the answer. */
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
    const std::optional<FusedGating>& gating,
    const bool* has_initial_state) {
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
      /*cache_indices=*/nullptr,
      initial_state.has_value() ? has_initial_state : nullptr,
      /*zero_initial_state=*/!initial_state.has_value(),
      batch_size != 1 ? query_start_loc.const_data_ptr<int>() : nullptr,
      gdn_dim_i32(batch_size, "cu_seqlens.size(0) - 1"),
      gdn_dim_i32(batch_size != 1 ? max_seqlen : q.size(0), "max_seqlen"),
      scale, use_qk_l2norm);
}

} // namespace FLASH_NAMESPACE::gdn_xe3
