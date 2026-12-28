// Copyright (C) 2026 Intel Corporation, All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// Algorithm based on FlashKDA (https://github.com/MoonshotAI/FlashKDA).
#include "deepklox_kda_config.h"
#include "kda/kda_interface.h"
#include "kda/xe_3/flash_kda_xe3.h"
#include "kda/xe_3/flash_kda_xe3_policy.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <string>
#include <utility>

#include "utils.h"

// The FlashKDA kernels need the 512-GRF CRI (Xe3P) register budget. Builds
// with a smaller DEEPKLOX_KDA_FLASHKDA_GRF_SIZE, or with
// DEEPKLOX_KDA_DISABLE_FLASHKDA, compile none of the kernels and report
// "flashkda unavailable" instead.
#ifndef DEEPKLOX_KDA_FLASHKDA_GRF_SIZE
#define DEEPKLOX_KDA_FLASHKDA_GRF_SIZE 512
#endif
#if DEEPKLOX_KDA_FLASHKDA_GRF_SIZE >= 512 && !defined(DEEPKLOX_KDA_DISABLE_FLASHKDA)
#define KDA_FLASHKDA_BUILT 1
#include "kda/xe_3/flash_kda_kernels_xe3.hpp"
#else
#define KDA_FLASHKDA_BUILT 0
#endif

namespace FLASH_NAMESPACE {

bool flash_kda_built() { return KDA_FLASHKDA_BUILT; }

namespace {

constexpr int64_t kChunk = 16;
constexpr int64_t kHeadDim = 128;
// log2-domain range of the per-chunk cumulative decay: 2^-G must stay finite
// in bf16 for 16 tokens of maximal decay. The hard limit is about
// 126 / (16 * log2(e)) ~= 5.46; -5 leaves ~2^10 headroom.
constexpr float kMinLowerBound = -5.0f;
constexpr int64_t kPlaneAlign = 64;
// Long prefills run K1' and K2' once per segment of global tiles
// (`flash_kda_launch`). A segment holds this many (tile, head) pairs: one full
// K1' wave (a single-sub-group work-group each; Xe-cores x 8 XVEs x 4
// threads at 512 GRF) and 1024 x 13,824 B ~= 14.2 MB of workspace, which
// stays in the LLC until K2' reads it back. Smaller segments leave K1'
// threads idle, larger ones spill the workspace to memory (CRI, 2026-09).
constexpr int64_t kSegmentTileHeads = 1024;
// A segment covers global tiles, so with several sequences it often holds
// just one or two of them and K2' loses the parallelism across sequences;
// below 32 heads that costs more than the saved traffic.
constexpr int64_t kSegmentMinHeadsMultiSeq = 32;

int64_t align_up(int64_t value, int64_t alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

// Global tiles per K1'/K2' pass, or 0 to run the call in one pass.
// `min_tiles` bounds the number of tiles of the call from below; only calls
// that certainly exceed one segment are segmented, so mostly-empty padded
// batches do not launch many empty passes.
int64_t
segment_tiles(int64_t batch_size, int64_t num_heads, int64_t min_tiles) {
  if (batch_size > 1 && num_heads < kSegmentMinHeadsMultiSeq) {
    return 0;
  }
  const int64_t tiles =
      std::max<int64_t>(1, kSegmentTileHeads / std::max<int64_t>(1, num_heads));
  return tiles < min_tiles ? tiles : 0;
}

// Byte offsets of the workspace planes inside one allocation. Per (head,
// tile): Qt, Kt, Kr 16x128 bf16, INV'|M 16x32 bf16 and 2^Gamma 128 fp32, i.e.
// 13,824 bytes, for the tiles of one segment, plus the [N + 1] tile prefix.
struct WorkspaceLayout {
  int64_t tile_bound = 0;
  int64_t segment_tiles = 0;
  int64_t qt = 0;
  int64_t kt = 0;
  int64_t kr = 0;
  int64_t im = 0;
  int64_t gm = 0;
  int64_t prefix = 0;
  int64_t bytes = 0;
};

// With the q/k conv fused, the per-item fused kernel would convolve on its
// 16 producers alone, so the persistent kernel runs instead, with one item
// per work-group.
bool runs_persistent(int64_t items, int64_t fused_groups, bool conv) {
  return fused_groups > 0 && (items > fused_groups || conv);
}

// `fused_groups` > 0: the fused kernel on that many work-groups.
WorkspaceLayout workspace_layout(
    int64_t batch_size,
    int64_t num_tokens,
    int64_t num_heads,
    int64_t fused_groups = 0,
    bool conv = false) {
  const bool fused = fused_groups > 0;
  WorkspaceLayout layout;
  // The host does not know the per-sequence lengths. Their tile counts sum to
  // at most floor((T + 15 N) / 16), which is exact for N == 1, so a single
  // sequence never gets an empty trailing segment.
  const int64_t max_tiles = (num_tokens + (kChunk - 1) * batch_size) / kChunk;
  const int64_t min_tiles = (num_tokens + kChunk - 1) / kChunk;
  layout.segment_tiles = segment_tiles(batch_size, num_heads, min_tiles);
  // One-pass calls keep FlashKDA's ceil(T / 16) + N (flash_kda.cpp:178) and
  // with it their workspace layout: their K2' reads the workspace from memory
  // and was up to 17% slower with the planes one tile closer (CRI, 2026-09).
  layout.tile_bound = layout.segment_tiles > 0
      ? max_tiles
      : (num_tokens + kChunk - 1) / kChunk + batch_size;
  if (fused) {
    // One launch; each work-group keeps a private ring of tiles
    // (kFusedRing == 32). Non-persistent fused (B*H ≤ sm_count, no conv) may
    // use Parts>1, so workspace must be sized for B*H*Parts groups.
    // Persistent fused (B*H > sm_count, or the conv fused) runs
    // fused_groups work-groups.
    layout.segment_tiles = 0;
  }
  const int64_t items = batch_size * num_heads;
  const int64_t fused_groups_max = fused
      ? (runs_persistent(items, fused_groups, conv)
             ? fused_groups
             : items * kda_flashkda_xe3::fused_parts(items))
      : 0;
  const int64_t tiles = fused ? fused_groups_max * 32
                              : num_heads *
          (layout.segment_tiles > 0 ? layout.segment_tiles
                                    : layout.tile_bound);
  int64_t offset = 0;
  auto take = [&offset](int64_t bytes) {
    const int64_t at = offset;
    offset = align_up(offset + bytes, kPlaneAlign);
    return at;
  };
  const int64_t bf16_bytes = 2;
  layout.qt = take(tiles * kChunk * kHeadDim * bf16_bytes);
  layout.kt = take(tiles * kChunk * kHeadDim * bf16_bytes);
  layout.kr = take(tiles * kChunk * kHeadDim * bf16_bytes);
  layout.im = take(tiles * kChunk * 2 * kChunk * bf16_bytes);
  layout.gm = take(tiles * kHeadDim * static_cast<int64_t>(sizeof(float)));
  layout.prefix =
      take((batch_size + 1) * static_cast<int64_t>(sizeof(int32_t)));
  layout.bytes = offset;
  return layout;
}

bool is_aligned(const at::Tensor& tensor, int64_t bytes) {
  return reinterpret_cast<uintptr_t>(tensor.data_ptr()) % bytes == 0;
}

// Whether the memory spans of a and b (from the lowest to the highest
// addressed element) intersect. Assumes non-negative strides.
bool spans_overlap(const at::Tensor& a, const at::Tensor& b) {
  if (a.numel() == 0 || b.numel() == 0) {
    return false;
  }
  const auto span = [](const at::Tensor& t) {
    int64_t last = 0;
    for (int64_t d = 0; d < t.dim(); ++d) {
      last += (t.size(d) - 1) * t.stride(d);
    }
    const auto begin = reinterpret_cast<uintptr_t>(t.data_ptr());
    return std::make_pair(begin, begin + (last + 1) * t.element_size());
  };
  const auto [a0, a1] = span(a);
  const auto [b0, b1] = span(b);
  return a0 < b1 && b0 < a1;
}

// Largest workspace a call may allocate.
constexpr int64_t kMaxWorkspaceBytes = int64_t{2048} * 1024 * 1024;

// Fused: K1' runs inside the K2' work-groups (one launch). It wins on CRI
// when K2' alone would leave the GPU idle (H <= 32) except for a single
// sequence with H <= 16, where the two-stage path is still faster. With
// H = 64 (always B * H > 32, so persistent) it beats the segmented
// two-stage path by 1.05-1.33x (bf16 state) and 1.16-1.44x (fp32 state)
// over GLM-5.3-Flash TP1 (CRI, 2026-10); larger H is unmeasured.
bool use_fused(FlashKdaMode mode, int64_t batch_size, int64_t num_heads) {
  if (mode != FlashKdaMode::kAuto) {
    return mode == FlashKdaMode::kFused;
  }
  return true;  // auto: use fused by default for everything; decomp is slower in all tested cases.
}

// With the q/k conv fused, the two-stage path runs when there are fewer
// (sequence, head) items than Xe-cores, which would leave the persistent
// kernel with idle Xe-cores, or when sequences average <= 128 tokens.
bool runs_fused(const sycl::queue& queue, FlashKdaMode mode, int64_t batch_size,
                int64_t num_tokens, int64_t num_heads, bool conv_fused) {
  return use_fused(mode, batch_size, num_heads) &&
      !(conv_fused && mode == FlashKdaMode::kAuto &&
        (batch_size * num_heads < query_sm_count(queue) ||
         num_tokens <= 128 * batch_size));
}

// Fused: one work-group per (sequence, head) item, or with more items than
// Xe-cores one persistent work-group per Xe-core (its SLM use admits no
// second one) chaining the items; either way one workspace ring each.
int64_t fused_group_count(const sycl::queue& queue, bool fused, int64_t batch_size,
                          int64_t num_heads) {
  return fused
      ? std::min<int64_t>(batch_size * num_heads, query_sm_count(queue))
      : 0;
}

// Empty: eligible. Otherwise the reason; `*is_static` tells whether it holds
// for every batch of this process (build, dtype, head_dim, gate).
std::string decline_reason(
    bool fused,
    const at::Tensor& output,
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& raw_gate,
    const at::Tensor& raw_beta,
    const at::Tensor& recurrent_state,
    const at::Tensor& dt_bias,
    const at::Tensor& cu_seqlens,
    const at::Tensor& state_indices,
    float lower_bound,
    int64_t batch_size,
    int64_t num_tokens,
    int64_t num_heads,
    int64_t head_dim,
    int64_t fused_groups,
    const FlashKdaConvParams* conv,
    bool* is_static) {
  *is_static = true;
  if (!KDA_FLASHKDA_BUILT) {
    return "this build does not contain the FlashKDA kernels (they need "
           "DEEPKLOX_KDA_FLASHKDA_GRF_SIZE >= 512 and no "
           "DEEPKLOX_KDA_DISABLE_FLASHKDA)";
  }
  if (q.scalar_type() != at::kBFloat16) {
    return std::string("activations must be bfloat16, got ") +
           c10::toString(q.scalar_type());
  }
  if (head_dim != kHeadDim) {
    return "head_dim must be 128, got " + std::to_string(head_dim);
  }
  if (!(lower_bound >= kMinLowerBound && lower_bound < 0.0f)) {
    return "needs the bounded sigmoid gate with -5 <= lower_bound < 0, got " +
           (lower_bound == 0.0f ? std::string("the softplus gate")
                                : std::to_string(lower_bound));
  }
  if (recurrent_state.scalar_type() != at::kFloat &&
      recurrent_state.scalar_type() != at::kBFloat16) {
    return std::string("state must be float32 or bfloat16, got ") +
           c10::toString(recurrent_state.scalar_type());
  }

  *is_static = false;
  // Only the fused conv kernels read bf16 logits.
  if (raw_beta.scalar_type() != at::kFloat &&
      !(conv != nullptr && raw_beta.scalar_type() == at::kBFloat16)) {
    return conv != nullptr ? "beta must be float32 or bfloat16 logits"
                           : "beta must be float32 logits";
  }
  if (cu_seqlens.scalar_type() != at::kInt ||
      state_indices.scalar_type() != at::kInt) {
    return "cu_seqlens and state_indices must be int32";
  }
  if ((conv == nullptr && (!q.is_contiguous() || !k.is_contiguous())) ||
      !v.is_contiguous() || !raw_gate.is_contiguous() ||
      !(raw_beta.is_contiguous() ||
        (conv != nullptr && beta_rows_readable(raw_beta))) ||
      !output.is_contiguous() || !dt_bias.is_contiguous()) {
    return "activation tensors must be contiguous";
  }
  if (conv != nullptr) {
    // K1 reads the raw q/k rows with block-2D messages (24-bit pitch and
    // height) and the weight taps with 4-byte block reads.
    constexpr int64_t kBlock2DMax = int64_t{1} << 24;
    for (const at::Tensor* t : {&q, &k}) {
      if (t->scalar_type() != at::kBFloat16 || t->sizes() != v.sizes() ||
          t->stride(2) != 1 || t->stride(1) != head_dim ||
          t->stride(0) != q.stride(0) || t->stride(0) % 8 != 0 ||
          t->stride(0) < num_heads * head_dim) {
        return "q/k must be bfloat16 [T, H, D] with dense rows and a shared "
               "row stride that is a multiple of 8";
      }
    }
    // K1 addresses rows through x_stride; q.stride(0) is not the row pitch
    // when T == 1. The block-2D pitch must cover the row and its window's
    // width, which adds the row's offset in its 64-byte line (up to 62 bytes).
    constexpr int64_t kLineElems = 64 / sizeof(uint16_t);
    if (conv->x_stride % 8 != 0 ||
        conv->x_stride < num_heads * head_dim ||
        conv->x_stride < head_dim + kLineElems ||
        conv->x_stride > kBlock2DMax / static_cast<int64_t>(sizeof(uint16_t)) ||
        num_tokens > kBlock2DMax) {
      return "q/k row pitch must be at least H * D and D + 32 elements and "
             "at most 16 MiB, and T at most 2^24";
    }
    if (reinterpret_cast<uintptr_t>(conv->weight) % 4 != 0 ||
        conv->w_stride % 2 != 0) {
      return "conv weight must be 4-byte aligned with an even row length";
    }
  }
  if (batch_size <= 0) {
    return "empty batch";
  }
  // The state slot is read and written with block-2D messages (64-byte base
  // alignment); the activations with 16/32-byte vector messages.
  const int64_t slot_pitch =
      recurrent_state.stride(0) * recurrent_state.element_size();
  if (!is_aligned(recurrent_state, 64) || slot_pitch % 64 != 0) {
    return "state base or slot stride is not 64-byte aligned";
  }
  if (!is_aligned(q, 16) || !is_aligned(k, 16) || !is_aligned(raw_gate, 16) ||
      !is_aligned(v, 32) || !is_aligned(output, 32) ||
      !is_aligned(dt_bias, 32)) {
    return "activation tensors are not sufficiently aligned";
  }
  const WorkspaceLayout layout = workspace_layout(
      batch_size, num_tokens, num_heads, fused_groups, conv != nullptr);
  if (layout.bytes > kMaxWorkspaceBytes) {
    return "workspace of " + std::to_string(layout.bytes) +
           " bytes exceeds the " + std::to_string(kMaxWorkspaceBytes) +
           "-byte limit";
  }
  if (layout.tile_bound * num_heads > std::numeric_limits<int32_t>::max() ||
      num_tokens > std::numeric_limits<int32_t>::max()) {
    return "problem too large for 32-bit tile indices";
  }
  return std::string();
}

}  // namespace

bool kda_spans_overlap(const at::Tensor& a, const at::Tensor& b) {
  return spans_overlap(a, b);
}

void flash_kda_check_checkpoints(
    const FlashKdaCheckpoints& checkpoints,
    const at::Tensor& output,
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& raw_gate,
    const at::Tensor& raw_beta,
    const at::Tensor& a_log,
    const at::Tensor& dt_bias,
    const at::Tensor& cu_seqlens,
    const at::Tensor& state_indices,
    const at::Tensor& recurrent_state,
    int64_t batch_size,
    int64_t num_heads,
    int64_t head_dim) {
  const at::Tensor& cs = checkpoints.state;
  TORCH_CHECK(checkpoints.every > 0 && checkpoints.every % 16 == 0 &&
                  checkpoints.every <= std::numeric_limits<int32_t>::max(),
              "checkpoint_every_n_tokens must be a positive multiple of 16 "
              "that fits in int32");
  TORCH_CHECK(cs.device() == q.device() && cs.dim() == 4 &&
                  cs.size(1) == num_heads && cs.size(2) == head_dim &&
                  cs.size(3) == head_dim &&
                  cs.scalar_type() == recurrent_state.scalar_type(),
              "checkpoint_state must be [N, H, V, K] typed like the state");
  TORCH_CHECK(cs.size(0) <= std::numeric_limits<int32_t>::max() &&
                  cs.stride(3) == 1 && cs.stride(2) == head_dim &&
                  cs.stride(1) == head_dim * head_dim,
              "checkpoint_state must have contiguous [H, V, K] rows");
  TORCH_CHECK(cs.size(0) <= 1 ||
                  cs.stride(0) >= num_heads * head_dim * head_dim,
              "checkpoint_state rows must not overlap");
  TORCH_CHECK(is_aligned(cs, 64) &&
                  (cs.stride(0) * cs.element_size()) % 64 == 0,
              "checkpoint_state base or row stride is not 64-byte aligned");
  // Conservative: anything inside the span of checkpoint_state (including
  // the gaps between strided rows) counts as overlapping. The state pool
  // may share it: only the batch's live slots must stay apart.
  for (const at::Tensor* t : std::initializer_list<const at::Tensor*>{
           &output, &q, &k, &v, &raw_gate, &raw_beta, &a_log, &dt_bias,
           &cu_seqlens, &state_indices, &checkpoints.cu_starts,
           &checkpoints.indices}) {
    TORCH_CHECK(!spans_overlap(cs, *t),
                "checkpoint_state must not overlap out or the inputs");
  }
  for (const at::Tensor* t : {&checkpoints.cu_starts, &checkpoints.indices}) {
    TORCH_CHECK(t->device() == q.device() && t->scalar_type() == at::kInt &&
                    t->dim() == 1 && t->is_contiguous(),
                "checkpoint_cu_starts and checkpoint_indices must be "
                "contiguous int32 vectors on the device");
  }
  // Read by every grid point, so no store of this launch may hit them.
  for (const at::Tensor* t :
       {&checkpoints.cu_starts, &checkpoints.indices}) {
    TORCH_CHECK(!spans_overlap(*t, output) &&
                    !spans_overlap(*t, recurrent_state),
                "checkpoint_cu_starts and checkpoint_indices must not "
                "overlap out or the state pool");
  }
  TORCH_CHECK(checkpoints.cu_starts.numel() == batch_size + 1,
              "checkpoint_cu_starts must have B + 1 entries");
  TORCH_CHECK(checkpoints.indices.numel() <=
                  std::numeric_limits<int32_t>::max(),
              "checkpoint_indices has too many entries");
}

bool flash_kda_xe3(
    sycl::queue& queue,
    at::Tensor& output,
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& raw_gate,
    const at::Tensor& raw_beta,
    at::Tensor& recurrent_state,
    const at::Tensor& a_log,
    const at::Tensor& dt_bias,
    float lower_bound,
    const at::Tensor& cu_seqlens,
    const at::Tensor& state_indices,
    int64_t batch_size,
    int64_t num_tokens,
    int64_t num_heads,
    int64_t head_dim,
    FlashKdaMode mode,
    bool strict,
    const FlashKdaCheckpoints* checkpoints,
    const FlashKdaConvParams* conv_params,
    std::string* decline_reason_out) {
  // kda_prefill has already checked the device; only build and input
  // eligibility remain.
  if (checkpoints != nullptr) {
    flash_kda_check_checkpoints(*checkpoints, output, q, k, v, raw_gate,
                                raw_beta, a_log, dt_bias, cu_seqlens,
                                state_indices, recurrent_state, batch_size,
                                num_heads, head_dim);
  }
  const bool fused =
      runs_fused(queue, mode, batch_size, num_tokens, num_heads,
                 conv_params != nullptr);
  int64_t fused_groups = fused
      ? fused_group_count(queue, true, batch_size, num_heads)
      : 0;
  bool is_static = false;
  const std::string why = decline_reason(
      fused, output, q, k, v, raw_gate, raw_beta, recurrent_state,
      dt_bias, cu_seqlens, state_indices, lower_bound, batch_size, num_tokens,
      num_heads, head_dim, fused_groups, conv_params, &is_static);
  if (decline_reason_out != nullptr) {
    *decline_reason_out = why;
  }
  if (!strict && !why.empty()) {
    return false;
  }
  TORCH_CHECK(why.empty(),
              is_static ? "flashkda unavailable: " : "flashkda declined: ", why);

#if KDA_FLASHKDA_BUILT
  if (num_tokens == 0) {
    // Every sequence is empty: nothing to read or write.
    return true;
  }

  const int persistent_groups =
      fused && runs_persistent(batch_size * num_heads, fused_groups,
                               conv_params != nullptr)
          ? static_cast<int>(fused_groups)
          : 0;
  const WorkspaceLayout layout =
      workspace_layout(batch_size, num_tokens, num_heads, fused_groups,
                       conv_params != nullptr);
  at::Tensor workspace =
      at::empty({layout.bytes}, q.options().dtype(at::kByte));
  uint8_t* const base = reinterpret_cast<uint8_t*>(workspace.data_ptr());

  using T = cutlass::bfloat16_t;
  auto launch = [&](auto state_tag) {
    using StateT = decltype(state_tag);
    kda_flashkda_xe3::FlashKdaParams<T, StateT> p{};
    p.core_attn_out = reinterpret_cast<T*>(output.data_ptr());
    p.q = reinterpret_cast<const T*>(q.data_ptr());
    p.k = reinterpret_cast<const T*>(k.data_ptr());
    p.v = reinterpret_cast<const T*>(v.data_ptr());
    p.raw_gate = reinterpret_cast<const T*>(raw_gate.data_ptr());
    p.raw_beta = reinterpret_cast<const float*>(raw_beta.data_ptr());
    p.recurrent_state = reinterpret_cast<StateT*>(recurrent_state.data_ptr());
    p.state_stride_0 = recurrent_state.stride(0);
    p.num_slots = static_cast<int>(recurrent_state.size(0));
    p.a_log = reinterpret_cast<const float*>(a_log.data_ptr());
    p.dt_bias = reinterpret_cast<const float*>(dt_bias.data_ptr());
    p.lower_bound = lower_bound;
    p.query_start_loc = reinterpret_cast<const int*>(cu_seqlens.data_ptr());
    p.state_indices = reinterpret_cast<const int*>(state_indices.data_ptr());
    // Every sequence starts from its state slot (the caller zero-fills slots
    // that have no initial state).
    p.has_initial_state = nullptr;
    p.Qt = reinterpret_cast<T*>(base + layout.qt);
    p.Kt = reinterpret_cast<T*>(base + layout.kt);
    p.Kr = reinterpret_cast<T*>(base + layout.kr);
    p.IM = reinterpret_cast<T*>(base + layout.im);
    p.Gm = reinterpret_cast<float*>(base + layout.gm);
    p.prefix = reinterpret_cast<int*>(base + layout.prefix);
    p.batch_size = static_cast<int>(batch_size);
    p.tile_bound = static_cast<int>(layout.tile_bound);
    p.num_heads = static_cast<int>(num_heads);
    p.num_tokens = static_cast<int>(num_tokens);
    p.segment_tiles = static_cast<int>(layout.segment_tiles);
    if (checkpoints != nullptr && checkpoints->state.size(0) > 0) {
      p.checkpoint_state =
          reinterpret_cast<StateT*>(checkpoints->state.data_ptr());
      p.checkpoint_stride_0 = checkpoints->state.stride(0);
      p.checkpoint_cu_starts =
          reinterpret_cast<const int*>(checkpoints->cu_starts.data_ptr());
      p.checkpoint_indices =
          reinterpret_cast<const int*>(checkpoints->indices.data_ptr());
      p.checkpoint_every = static_cast<int>(checkpoints->every);
      p.num_checkpoints = static_cast<int>(checkpoints->state.size(0));
      p.num_checkpoint_indices =
          static_cast<int>(checkpoints->indices.numel());
    }
    // Host-side gate prefetch policy. Prefetch only pays off when the
    // producer's cold-miss latency is exposed to the consumer:
    //   (1) fused Parts <= 1: 16 producer SGs, 1:1 with consumer. Parts>1
    //       has 32/64 producer SGs, cold misses are masked by other SGs,
    //       and prefetch adds LSC traffic (measured +1.8% at t51200).
    //   (2) token_stride <= 4 KB: the consumer's per-chunk V load spans
    //       16 * token_stride bytes; at H=8 that is 32 KB and the consumer
    //       finishes in a few µs, exposing the producer's cold misses; at
    //       H>=16 it spans >=64 KB and absorbs them.
    //   (3) avg_tiles >= 8 (bf16) or 12 (fp32): the prefetch payload and
    //       16 loads cost a fixed amount per tile; below this it is not
    //       recovered. fp32 state has a longer consumer chunk and absorbs
    //       more producer stall, so require one more tile of headroom.
    // DEEPKLOX_KDA_GATE_PREFETCH=0/1 overrides for real workloads the
    // thresholds do not cover.
    {
      const int64_t items = batch_size * num_heads;
      const int fused_parts =
          fused ? kda_flashkda_xe3::fused_parts(items) : 0;
      const int64_t avg_tiles =
          (num_tokens + kChunk - 1) / kChunk /
          std::max<int64_t>(batch_size, 1);
      const int64_t token_stride_bytes =
          static_cast<int64_t>(num_heads) * kHeadDim *
          static_cast<int64_t>(sizeof(uint16_t));
      const bool state_is_fp32 = std::is_same_v<StateT, float>;
      const int64_t min_tiles = state_is_fp32 ? 12 : 8;
      const bool producer_bound = fused_parts <= 1;
      // Short sequences with Parts=4: at 64 tiles, the fixed prefetch overhead
      // is amortized across 64 tiles, yielding a 5.7% gain; at 256 tiles and
      // above, accumulated LSC traffic outweighs the gain, causing a 2.6%
      // regression. 128 is the turning point where "the gain disappears at
      // t1536 and regression begins at t4096".
      const bool short_seq_parts4 =
          fused_parts == 4 && avg_tiles < 128;
      p.gate_prefetch_enable =
          fused &&
          (producer_bound || short_seq_parts4) &&
          token_stride_bytes <= 4096 &&
          avg_tiles >= min_tiles;

      static const int env_gate_prefetch = []() {
        const char* env = std::getenv("DEEPKLOX_KDA_GATE_PREFETCH");
        return env != nullptr ? std::atoi(env) : -1;
      }();
      if (env_gate_prefetch >= 0) {
        p.gate_prefetch_enable = env_gate_prefetch != 0;
      }
    }
    kda_flashkda_xe3::FlashKdaConv<T> conv{};
    if (conv_params != nullptr) {
      conv.w = reinterpret_cast<const T*>(conv_params->weight);
      conv.w_stride = conv_params->w_stride;
      conv.wq_off = conv_params->q_off;
      conv.wk_off = conv_params->k_off;
      conv.state = reinterpret_cast<const T*>(conv_params->state);
      conv.slot_stride = conv_params->slot_stride;
      conv.tap_stride = conv_params->tap_stride;
      conv.x_stride = conv_params->x_stride;
      conv.has_init = conv_params->has_init;
      conv.beta_bf16 = raw_beta.scalar_type() == at::kBFloat16;
      conv.beta_stride = static_cast<int>(
          raw_beta.size(0) <= 1 ? num_heads : raw_beta.stride(0));
      // K1 reads the conv halo through the same slot: skip sequences whose
      // slot lies outside either pool.
      p.num_slots = static_cast<int>(
          std::min<int64_t>(p.num_slots, conv_params->num_slots));
    }
    kda_flashkda_xe3::flash_kda_launch<DEEPKLOX_KDA_FLASHKDA_GRF_SIZE, T,
                                       StateT>(
        queue, p, /*k1_grf=*/0, fused, persistent_groups,
        conv_params != nullptr ? &conv : nullptr);
  };

  if (recurrent_state.scalar_type() == at::kFloat) {
    launch(float{});
  } else {
    launch(T{});
  }
  return true;
#else
  // Unreachable: decline_reason already rejected this build.
  (void)queue;
  (void)a_log;
  return false;
#endif
}

std::string flash_kda_decline_reason(
    sycl::queue& queue,
    const at::Tensor& output,
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& raw_gate,
    const at::Tensor& raw_beta,
    const at::Tensor& recurrent_state,
    const at::Tensor& dt_bias,
    float lower_bound,
    const at::Tensor& cu_seqlens,
    const at::Tensor& state_indices,
    int64_t batch_size,
    int64_t num_tokens,
    int64_t num_heads,
    int64_t head_dim,
    FlashKdaMode mode,
    const FlashKdaConvParams* conv_params) {
  const bool fused =
      runs_fused(queue, mode, batch_size, num_tokens, num_heads,
                 conv_params != nullptr);
  int64_t fused_groups = fused
      ? fused_group_count(queue, true, batch_size, num_heads)
      : 0;
  bool is_static = false;
  return decline_reason(fused, output, q, k, v, raw_gate, raw_beta,
                        recurrent_state, dt_bias, cu_seqlens, state_indices,
                        lower_bound, batch_size, num_tokens, num_heads,
                        head_dim, fused_groups, conv_params, &is_static);
}

}  // namespace FLASH_NAMESPACE
