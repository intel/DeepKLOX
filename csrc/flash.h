/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include "namespace_config.h"

#include "cutlass/bfloat16.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace FLASH_NAMESPACE {

#ifndef FLASH_MLA_PREFILL_B_TOPK
#define FLASH_MLA_PREFILL_B_TOPK 32
#endif

// Number of D_V (value-dim) splits the XE3 v1 fp8 decode dense kernel uses.
// Shared single source of truth: the host uses it to align the per-launch
// dense workgroup count to a multiple of the Xe-core count, and the decode
// KernelTraits uses it as the V_SPLIT default. Override externally if needed.
//
// Decode is occupancy/workgroup-bound (s_q=1, only ~25 batches per L3 chunk),
// NOT L3-read-bound: profiling showed dense GpuTime tracks occupancy, not L3
// bytes (V_SPLIT=1/Q_SPLIT=2 cut L3 -67% but was 2.5x slower from 4x fewer
// workgroups). V_SPLIT is the dense kernel's main workgroup supply (grid Y).
// NOTE: V_SPLIT=8 was tried to add workgroups but caused DEVICE LOST (runtime
// hang/crash) on this path — untested/degenerate layout (D_V_PER_SPLIT=64).
// 4 is the validated baseline; do NOT raise without a working larger-V_SPLIT
// kernel path.
#ifndef FLASH_MLA_DECODE_V_SPLIT
#define FLASH_MLA_DECODE_V_SPLIT 4
#endif

static constexpr float LOG_2_E = 1.4426950408889634f;
static constexpr float LOG_E_2 = 0.6931471805599453f;

// specific for DeepSeek V4
static constexpr int SPARSE_MLA_FP8_NOPE_BYTES = 448;
static constexpr int SPARSE_MLA_FP8_ROPE_DIM = 64;
static constexpr int SPARSE_MLA_FP8_DATA_BYTES_PER_TOKEN = 576;
static constexpr int SPARSE_MLA_FP8_SCALE_BYTES_PER_TOKEN = 8;
static constexpr int SPARSE_MLA_FP8_HEAD_BYTES = 584;

// specific for DeepSeek V3/V3.1/V3.2
static constexpr int SPARSE_MLA_FP8_V32_NOPE_BYTES = 512;
static constexpr int SPARSE_MLA_FP8_V32_ROPE_DIM = 64;
static constexpr int SPARSE_MLA_FP8_V32_SCALE_BYTES_PER_TOKEN = 16;
static constexpr int SPARSE_MLA_FP8_V32_HEAD_BYTES = 656;

// Layout descriptor for the packed fp8 sparse KV cache. The layouts differ in
// their per-token byte layout and scale encoding; the descriptor keeps the
// decode kernels layout-agnostic while preserving each layout's exact
// geometry. Only integer/enum geometry lives here so that this header stays
// free of heavy CUTLASS type dependencies; the concrete scale element type is
// resolved inside the kernels from kScaleKind.
enum class SparseFp8ScaleKind {
  E8M0, // 1-byte ue8m0 exponent, dequant multiplier = 2^(byte-127)
  FP32, // 4-byte float32 scale applied directly
  NONE, // no scale bytes: the fp8 codes are the values (multiplier 1)
};

// Packed fp8 KV layouts. The host infers the layout from the query head dim
// and the bytes per token, so every layout packs a distinct per-token byte
// width (656, 584, 528 and 512); see the static_assert below. V4, V4.1 and
// V32_NO_ROPE_RAW share d_qk=512.
enum class ModelType : int {
  V32 = 0, // 656 B/token, d_qk=576
  V4 = 1,  // 584 B/token, d_qk=512
  V41 = 2, // 528 B/token, d_qk=512, ue8m0 scales after each token
  // 512 B/token, d_qk=512: the first 512 bytes of a V32 row (fp8 codes only,
  // no scales, no RoPE)
  V32_NO_ROPE_RAW = 3,
};

template <int D_QK> struct SparseFp8Layout;

// DeepSeek V4: per-token data region [448 fp8 NoPE][128 bf16 RoPE] with the
// ue8m0 scales stored in a block-separated trailing region (one scale per 64
// NoPE values, 7 valid + 1 pad byte). Logical query head dim is 512.
template <> struct SparseFp8Layout<512> {
  static constexpr int kDQk = 512;
  static constexpr int kNopeBytes = SPARSE_MLA_FP8_NOPE_BYTES;   // 448
  static constexpr int kRopeDim = SPARSE_MLA_FP8_ROPE_DIM;       // 64
  static constexpr int kRopeBytes = kRopeDim * 2;                // 128
  static constexpr int kScaleBytes = SPARSE_MLA_FP8_SCALE_BYTES_PER_TOKEN; // 8
  static constexpr int kScaleCount = 7;                          // valid scales
  static constexpr int kScaleGroup = 64;    // NoPE values per scale
  static constexpr bool kScaleInline = false; // scales in trailing region
  static constexpr int kScaleByteOffset = 0;  // unused for block-separated
  // Byte offset of the RoPE region within the raw per-token payload. For V4 the
  // NoPE and RoPE regions are contiguous, so this equals kNopeBytes.
  static constexpr int kRopeSrcByteOffset = kNopeBytes;         // 448
  // Raw per-token stride within the cache data region.
  static constexpr int kTokenStrideBytes = kNopeBytes + kRopeBytes;  // 576
  static constexpr int kHeadBytes = SPARSE_MLA_FP8_HEAD_BYTES;  // 584
  static constexpr SparseFp8ScaleKind kScaleKind = SparseFp8ScaleKind::E8M0;
};

// DeepSeek V3/V3.1/V3.2: per-token contiguous 656B payload
// [512 fp8 NoPE][16B scale = 4 float32][128 bf16 RoPE]. Each float32 scales 128
// NoPE values. Logical query head dim is 576.
template <> struct SparseFp8Layout<576> {
  static constexpr int kDQk = 576;
  static constexpr int kNopeBytes = SPARSE_MLA_FP8_V32_NOPE_BYTES;   // 512
  static constexpr int kRopeDim = SPARSE_MLA_FP8_V32_ROPE_DIM;       // 64
  static constexpr int kRopeBytes = kRopeDim * 2;                    // 128
  static constexpr int kScaleBytes = SPARSE_MLA_FP8_V32_SCALE_BYTES_PER_TOKEN; // 16
  static constexpr int kScaleCount = 4;                             // 4 float32
  static constexpr int kScaleGroup = 128;   // NoPE values per scale
  static constexpr bool kScaleInline = true; // scales inline per token
  static constexpr int kScaleByteOffset = 512; // scale bytes at token+512
  static constexpr int kRopeSrcByteOffset = 528; // rope at token+512+16
  static constexpr int kTokenStrideBytes = SPARSE_MLA_FP8_V32_HEAD_BYTES; // 656
  static constexpr int kHeadBytes = SPARSE_MLA_FP8_V32_HEAD_BYTES; // 656
  static constexpr SparseFp8ScaleKind kScaleKind = SparseFp8ScaleKind::FP32;
};

template <ModelType MT> struct KVCacheFormat;

template <>
struct KVCacheFormat<ModelType::V32> : SparseFp8Layout<576> {};

template <>
struct KVCacheFormat<ModelType::V4> : SparseFp8Layout<512> {};

// DeepSeek V4.1: each token has 512 fp8 NoPE+RoPE bytes followed by 16 ue8m0
// scales (one per 32 values).
template <> struct KVCacheFormat<ModelType::V41> {
  static constexpr int kDQk = 512;
  static constexpr int kNopeBytes = kDQk;                     // 512
  static constexpr int kRopeDim = 0;
  static constexpr int kRopeBytes = 0;
  static constexpr int kScaleGroup = 32;   // values per scale
  static constexpr int kScaleCount = kDQk / kScaleGroup;      // 16
  static constexpr int kScaleBytes = kScaleCount;             // 1B ue8m0 each
  static constexpr bool kScaleInline = true;
  static constexpr int kScaleByteOffset = kNopeBytes;
  static constexpr int kRopeSrcByteOffset = kNopeBytes; // unused: no bf16 RoPE
  static constexpr int kTokenStrideBytes = kNopeBytes + kScaleBytes; // 528
  static constexpr int kHeadBytes = kTokenStrideBytes;
  static constexpr SparseFp8ScaleKind kScaleKind = SparseFp8ScaleKind::E8M0;
};
static_assert(KVCacheFormat<ModelType::V41>::kHeadBytes == 528,
              "DeepSeek V4.1 packs 528 bytes per token");

// V32_NO_ROPE_RAW: 512 B/token, the first 512 bytes of a V32 row: 512 fp8
// e4m3 NoPE values, no scale bytes, no RoPE. "RAW" means no stored scales:
// the values are the fp8 codes and the dequant multiplier is 1. A per-tensor
// factor a is the caller's: fold a into softmax_scale for K and multiply the
// output by a for V.
// kScaleGroup/kScaleCount are nominal so the kernels' group math stays valid.
template <> struct KVCacheFormat<ModelType::V32_NO_ROPE_RAW> {
  static constexpr int kDQk = 512;
  static constexpr int kNopeBytes = kDQk;                      // 512
  static constexpr int kRopeDim = 0;
  static constexpr int kRopeBytes = 0;
  static constexpr int kScaleGroup = kNopeBytes; // one nominal group per row
  static constexpr int kScaleCount = kNopeBytes / kScaleGroup; // 1
  static constexpr int kScaleBytes = 0;                        // no scale bytes
  static constexpr bool kScaleInline = false; // nothing to locate
  static constexpr int kScaleByteOffset = 0;  // unused
  // No RoPE region; kept at the row end so the offset stays in bounds.
  static constexpr int kRopeSrcByteOffset = kNopeBytes;        // 512
  static constexpr int kTokenStrideBytes = kNopeBytes;         // 512
  static constexpr int kHeadBytes = kTokenStrideBytes;         // 512
  static constexpr SparseFp8ScaleKind kScaleKind = SparseFp8ScaleKind::NONE;
};
static_assert(KVCacheFormat<ModelType::V32_NO_ROPE_RAW>::kHeadBytes == 512,
              "V32_NO_ROPE_RAW packs 512 unscaled bytes per token");
// The host infers the layout from (d_qk, bytes per token) alone, so every
// layout needs a distinct byte width; a collision would make the host pick
// one of the two silently. A new layout whose width matches an existing one
// (e.g. V32_NO_ROPE, 528 B, the same as V4.1) must come with an explicit
// layout selector instead of relying on inference.
static_assert(KVCacheFormat<ModelType::V32>::kHeadBytes !=
                      KVCacheFormat<ModelType::V4>::kHeadBytes &&
                  KVCacheFormat<ModelType::V32>::kHeadBytes !=
                      KVCacheFormat<ModelType::V41>::kHeadBytes &&
                  KVCacheFormat<ModelType::V32>::kHeadBytes !=
                      KVCacheFormat<ModelType::V32_NO_ROPE_RAW>::kHeadBytes &&
                  KVCacheFormat<ModelType::V4>::kHeadBytes !=
                      KVCacheFormat<ModelType::V41>::kHeadBytes &&
                  KVCacheFormat<ModelType::V4>::kHeadBytes !=
                      KVCacheFormat<ModelType::V32_NO_ROPE_RAW>::kHeadBytes &&
                  KVCacheFormat<ModelType::V41>::kHeadBytes !=
                      KVCacheFormat<ModelType::V32_NO_ROPE_RAW>::kHeadBytes,
              "packed fp8 layouts must stay distinguishable by byte width");

constexpr int sparse_kv_d_qk(ModelType f) {
  switch (f) {
  case ModelType::V32:
    return KVCacheFormat<ModelType::V32>::kDQk;
  case ModelType::V4:
    return KVCacheFormat<ModelType::V4>::kDQk;
  case ModelType::V41:
    return KVCacheFormat<ModelType::V41>::kDQk;
  case ModelType::V32_NO_ROPE_RAW:
    return KVCacheFormat<ModelType::V32_NO_ROPE_RAW>::kDQk;
  }
  return 0;
}

// V4.1 compressed/extra cache in standard MXFP4 form. Each page stores the
// packed E2M1 payloads first, followed by the per-token UE8M0 scale rows:
//   [page_block_size * 256B packed E2M1]
//   [page_block_size * 16B UE8M0 scales]
// One byte holds two adjacent logical values (even value in the low nibble),
// and one power-of-two scale covers 32 logical values.
struct SparseMxfp4Layout {
  static constexpr int kDQk = 512;
  static constexpr int kScaleGroup = 32;
  static constexpr int kScaleCount = kDQk / kScaleGroup; // 16
  static constexpr int kDataBytes = kDQk / 2;            // 256
  static constexpr int kScaleBytes = kScaleCount;        // 16
  static constexpr int kTokenStrideBytes = kDataBytes;
  static constexpr int kHeadBytes = kDataBytes + kScaleBytes; // 272
};
static_assert(SparseMxfp4Layout::kHeadBytes == 272,
              "V4.1 MXFP4 packs 272 bytes per token");

constexpr int sparse_kv_head_bytes(ModelType f) {
  switch (f) {
  case ModelType::V32:
    return KVCacheFormat<ModelType::V32>::kHeadBytes;
  case ModelType::V4:
    return KVCacheFormat<ModelType::V4>::kHeadBytes;
  case ModelType::V41:
    return KVCacheFormat<ModelType::V41>::kHeadBytes;
  case ModelType::V32_NO_ROPE_RAW:
    return KVCacheFormat<ModelType::V32_NO_ROPE_RAW>::kHeadBytes;
  }
  return 0;
}

struct Flash_mla_decode_params {
  void *q_rope_and_q_nope;
  // void* q_nope;
  void *k_pe_and_kv_c_cache;
  // void* kv_c_cache;
  void *out;
  void *out_accum;
  void *exp_sums_accum;
  void *max_logits_accum;
  void *softmax_lse;
  void *block_table;
  void *cu_seqlens_q;
  void *cu_seqlens_k;
  void *seqlens_k;
  int max_queries;
  int max_keys;
  int total_seqlen_q = 0;
  int total_seqlen_k = 0;
  void *k_scale = nullptr;
  void *v_scale = nullptr;
  float sm_scale;
  float sm_scale_log2;
  void *sm_sink;
  int batch_size;
  int num_heads_q;
  int num_heads_k;
  int head_size;
  int v_head_size;
  int max_blocks_per_seq;
  int block_size;
  //   int window_size_left = -1;
  //   int window_size_right = -1;
  bool is_varlen_q = false;
  bool is_varlen_k = false;
  bool is_paged = false;
  //   bool is_causal = false;
  //   bool is_local = false;
  //   bool is_sink = false;
  int num_kv_splits = 1;
  // KV cache strides [num_blocks, block_size, num_heads_kv, head_size]
  int64_t k_stride_page = 0;
  int64_t k_stride_seq = 0;
  int64_t k_stride_heads = 0;
  int64_t v_stride_page = 0;
  int64_t v_stride_seq = 0;
  int64_t v_stride_heads = 0;
};

// Standard MHA parameters: separate Q, K, V tensors (no rope/nope split)
struct Flash_mha_params {
  void *q;
  void *k_cache;
  void *v_cache;
  void *out;
  void *out_accum;
  void *exp_sums_accum;
  void *max_logits_accum;
  void *softmax_lse;
  void *block_table;
  void *cu_seqlens_q;
  void *cu_seqlens_k;
  void *seqlens_k;
  int max_queries;
  int max_keys;
  int total_seqlen_q = 0;
  int total_seqlen_k = 0;
  void *q_scale = nullptr;
  void *k_scale = nullptr;
  void *v_scale = nullptr;
  float sm_scale;
  bool fast_exp = false;
  float sm_scale_log2;
  void *sm_sink;
  int batch_size;
  int num_heads_q;
  int num_heads_k;
  int head_size;
  int v_head_size;
  int max_blocks_per_seq;
  int block_size;
  int window_size_left = -1;
  int window_size_right = -1;
  bool is_varlen_q = false;
  bool is_varlen_k = false;
  bool is_paged = false;
  int num_kv_splits = 1;
  // FmhaFwdArguments::pd_mixed (mixed prefill/decode varlen batches).
  bool pd_mixed = false;
  // Q/O strides in CUTLASS order: (seq, head_size=1, heads, batch)
  int64_t q_stride_seq = 0;
  int64_t q_stride_heads = 0;
  int64_t q_stride_batch = 0;
  int64_t o_stride_seq = 0;
  int64_t o_stride_heads = 0;
  int64_t o_stride_batch = 0;
  // KV cache strides
  int64_t k_stride_page = 0;
  int64_t k_stride_seq = 0;
  int64_t k_stride_heads = 0;
  int64_t v_stride_page = 0;
  int64_t v_stride_seq = 0;
  int64_t v_stride_heads = 0;

  // for the case where K and V are from teh same tensor
  // the shape is like [num_pages, 2, page_size, num_heads, head_size]
  int kv_cache_raw_page_size = 0;

  // The token stride of the softmax_lse output tensor
  int lse_stride = 0;

  // reserved for separate prefill/decode kernel
  void* is_prefill = nullptr;

  // Physical distance between consecutive KV pages, measured in sequence
  // positions. May exceed block_size for interleaved/shared KV storage.
  int page_stride_elements = 0;

  // Used for per token per head q scales
  bool q_scale_per_token_per_head = false;
  int q_scale_head_stride = 0;
  int q_scale_batch_stride = 0;

  // TODO: reserved for dynamically split kv
  const int* splits_per_seq = nullptr;
  const void* work_list = nullptr;
  int total_wgs = 0;
};

// Below are for FlashMLA definitions

// Same as https://github.com/deepseek-ai/FlashMLA/blob/main/csrc/params.h#L145
struct SparseAttnFwdParams {
  int s_q, s_kv, h_q, h_kv, d_qk, d_v, topk;
  float sm_scale, sm_scale_div_log2;

  // Input tensors
  cutlass::bfloat16_t *__restrict__ q;  // [s_q, h_q, d_qk]
  cutlass::bfloat16_t *__restrict__ kv; // [s_kv, h_kv, d_qk]
  int *__restrict__ indices;            // [s_q, h_kv, topk]
  float *__restrict__ attn_sink;        // [h_q], may be nullptr
  int *__restrict__ topk_length;        // [s_q / length_rows], may be nullptr

  // Strides
  int stride_q_s_q;
  int stride_q_h_q;
  int stride_kv_s_kv;
  int stride_kv_h_kv;
  int stride_indices_s_q;
  int stride_indices_h_kv;

  // Internal gathered dense KV workspace.
  cutlass::bfloat16_t *__restrict__ gathered_k;
  int *__restrict__ gathered_valid_mask;

  // Gathered workspace strides.
  int stride_gathered_k_s_q;
  int stride_gathered_k_topk;
  int stride_gathered_mask_s_q;

  // Output tensors
  cutlass::bfloat16_t *__restrict__ out; // [s_q, h_q, d_v]
  float *__restrict__ max_logits;        // [s_q, h_q], may be nullptr
  float *__restrict__ lse;               // [s_q, h_q], may be nullptr
  bool return_softmax_lse;

  int num_sm;

  // Non-fused chunking: gathered_k is
  // [gathered_k_s_q_chunk, topk, d_qk]. Ignored by direct fused prefill.
  int gathered_k_s_q_chunk;

  // Runtime physical-wave count for the opt-in persistent fused scheduler.
  // Zero for non-persistent paths; validated to 4/6/8 before launch.
  int fused_persistent_waves;

  // V4.1 paged MXFP8 cache (528 B/token): each page holds page_block_size
  // 512 B fp8 rows followed by their 16 B ue8m0 scale rows; s_kv is
  // num_blocks * page_block_size. Unused for the other KV formats.
  int page_block_size = 0;
  int page_block_shift = -1; // log2(page_block_size), -1 if not a power of 2
  int64_t stride_kv_block = 0; // bytes between pages

  // Optional extra V4.1 cache attended after the main top-k, sharing its
  // softmax state. Same layout as the main cache; extra_s_kv counts tokens.
  const uint8_t *extra_kv = nullptr;
  const int *extra_indices = nullptr;     // [s_q, h_kv, extra_topk]
  const int *extra_topk_length = nullptr; // [s_q / length_rows], may be nullptr
  int extra_topk = 0;
  int extra_s_kv = 0;
  int extra_page_block_size = 0;
  int extra_page_block_shift = -1;
  int64_t stride_extra_kv_block = 0;
  int64_t stride_extra_indices_s_q = 0;
  // extra_kv uses the 272 B/token MXFP4 layout (SparseMxfp4Layout) instead.
  bool extra_kv_mxfp4 = false;

  // Consecutive query rows that share one topk_length / extra_topk_length
  // entry.
  int length_rows = 1;
};

struct SparsePrefillSplitKVParams : public SparseAttnFwdParams {
  // SplitKV partials use [split, s_q, h_q, ...] layouts. The attention
  // kernel writes one independently normalized output plus its pre-sink LSE
  // and maximum per top-k split; a second kernel merges those states.
  float *__restrict__ lse_accum = nullptr;
  float *__restrict__ max_logits_accum = nullptr;
  cutlass::bfloat16_t *__restrict__ o_accum = nullptr;
  int stride_lse_accum_split = 0, stride_lse_accum_s_q = 0;
  int stride_max_logits_accum_split = 0;
  int stride_max_logits_accum_s_q = 0;
  int stride_o_accum_split = 0, stride_o_accum_s_q = 0;
  int stride_o_accum_h_q = 0;
  int num_kv_splits = 1;

  explicit SparsePrefillSplitKVParams(const SparseAttnFwdParams &params)
      : SparseAttnFwdParams(params) {}
};

// Local fused split-D stages one topk tile per workgroup. B_TOPK=32 is the
// measured optimum: B_TOPK=64 reduced instructions but enlarged the active
// scratch/cache footprint enough to raise L3 traffic and SBID, regressing time
// from 4.24ms to 5.33ms. Shared by host allocation and kernel traits to prevent
// stride mismatches.
inline constexpr int SPARSE_MLA_PREFILL_FUSED_B_TOPK = 32;
inline constexpr int SPARSE_MLA_DECODE_FUSED_B_TOPK = 32;

// FP8-KV fused prefill stages exact fp16 codes and applies the per-token
// scales to QK partial scores and P, running QK/PV as fp16 DPAS. Only the
// V32 fp8_ds_mla row (d_qk=576) takes this path; the V32_NO_ROPE_RAW row
// (d_qk=512) carries no scales and converts its fp8 codes to bf16 while
// gathering, running the regular bf16 compute path (see kPrefillFp8F16).
#define SPARSE_MLA_PREFILL_FP8_F16 1

// FP8 fp16 prefill loads the next top-k block's indices one block ahead.
#define SPARSE_MLA_PREFILL_FP8_IDX_PF 1

// V4.1 prefill loads the next top-k block's indices one block ahead.
#ifndef SPARSE_MLA_PREFILL_V41_IDX_PF
#define SPARSE_MLA_PREFILL_V41_IDX_PF 1
#endif

// V4.1 prefill gathers the next top-k block's raw KV rows into registers
// before the current block's QK/PV, so the gather overlaps the GEMMs.
// Requires SPARSE_MLA_PREFILL_V41_IDX_PF.
#ifndef SPARSE_MLA_PREFILL_V41_KV_PF
#define SPARSE_MLA_PREFILL_V41_KV_PF 1
#endif

// V4.1 rows are staged with single-address block messages (256 B loads, one
// 16 B scale load, two 512 B stores per row) instead of per-lane gathers and
// scatters, which cost 16 memory accesses per message, and are dequantized
// on the matrix engine (bdpas with a one-hot selector, fp8_lane_dequant.hpp)
// instead of a per-value ALU chain.
#ifndef SPARSE_MLA_PREFILL_V41_BLOCK_ROWS
#define SPARSE_MLA_PREFILL_V41_BLOCK_ROWS 1
#endif

// KV prefetch is used only when a subgroup's rows of one top-k block fit in
// this many register-staged rows (4 = 32 GRFs): B_H=16/32. B_H=8 owns 8 rows
// and keeps the synchronous gather (prefetching them measured slower).
#ifndef SPARSE_MLA_PREFILL_V41_KV_PF_ROWS
#define SPARSE_MLA_PREFILL_V41_KV_PF_ROWS 4
#endif

// WA: avoid issue of not supported device-only copy
struct XPUSparseAttnFwdParams : public SparsePrefillSplitKVParams {
  XPUSparseAttnFwdParams(const SparseAttnFwdParams &params,
                         sycl::queue &queue_)
  : SparsePrefillSplitKVParams(params), queue(queue_) {}

  sycl::queue& queue;
  // When true, prefill launches the full token/head-block grid once; each WG
  // gathers and immediately consumes its own scratch slot. Default false = two
  // launches per L3-sized chunk.
  bool fused_prefill = false;
  // Opt-in fused scheduler: launch num_sm * fused_persistent_waves physical
  // workgroups and let each reuse one compact scratch slot while walking the
  // logical token grid. These fields are host-only; the device kernel receives
  // num_sm and fused_persistent_waves through SparseAttnFwdParams.
  bool fused_persistent = false;
  // params.kv holds a packed fp8 cache: V32 fp8_ds_mla (656 B/token,
  // d_qk=576) or V32_NO_ROPE_RAW (512 B/token, d_qk=512, unscaled).
  bool kv_fp8 = false;
  // params.kv holds the V4.1 paged MXFP8 cache (528 B/token, d_qk=512).
  bool kv_v41 = false;
  // Head-block size the host sized the scratch for (host-only).
  int fused_b_h = 0;
};

struct SparseAttnDecodeParams {
  int b, s_q;
  int h_q, h_kv;
  int d_qk, d_v;
  float sm_scale, sm_scale_div_log2;
  int num_blocks, page_block_size, topk;
  int page_block_shift;
  bool kv_can_pack;
  int gathered_topk;

  void *__restrict__ q;          // [b, s_q, h_q, d_qk], bf16
  uint8_t *__restrict__ kv;      // packed fp8 KV cache, [num_blocks,
                                 // page_block_size, h_kv=1, head_bytes]
  int *__restrict__ indices;     // [b, s_q, topk]
  int *__restrict__ topk_length; // [b], may be nullptr
  float *__restrict__ attn_sink; // [h_q], may be nullptr
  cutlass::bfloat16_t *__restrict__ gathered_k; // [b, s_q, gathered_topk, d_qk]
  int *__restrict__ gathered_valid_mask; // [b, s_q, gathered_topk]

  float *__restrict__ lse;               // [b, s_q, h_q], may be nullptr
  cutlass::bfloat16_t *__restrict__ out; // [b, s_q, h_q, d_v]

  int extra_num_blocks, extra_page_block_size, extra_topk;
  int extra_page_block_shift;
  bool extra_kv_can_pack;
  bool extra_kv_mxfp4;
  uint8_t *__restrict__ extra_kv;      // packed fp8/MXFP4 cache, may be nullptr
  int *__restrict__ extra_indices;     // [b, s_q, extra_topk]
  int *__restrict__ extra_topk_length; // [b], may be nullptr

  int stride_q_b, stride_q_s_q, stride_q_h_q;
  int stride_kv_block, stride_kv_row, stride_kv_head;
  int stride_indices_b, stride_indices_s_q;
  int stride_topk_length_b,
      stride_topk_length_s_q; // stride_topk_length_s_q is unused for decode (1D
                              // topk_length)
  int stride_gathered_k_b, stride_gathered_k_s_q, stride_gathered_k_topk;
  int stride_gathered_mask_b, stride_gathered_mask_s_q;
  int gathered_k_b_chunk;   // gathered workspaces contain this many batches;
                            // the XE3 decode launcher loops over batch in
                            // steps of this so per-chunk gathered_k stays
                            // L3-resident (gather->dense on-chip handoff)
  int stride_lse_b, stride_lse_s_q;
  int stride_o_b, stride_o_s_q, stride_o_h_q;
  int stride_extra_kv_block, stride_extra_kv_row, stride_extra_kv_head;
  int stride_extra_indices_b, stride_extra_indices_s_q;
  int stride_extra_topk_length_b,
      stride_extra_topk_length_s_q; // stride_extra_topk_length_s_q is unused
                                    // for decode (1D extra_topk_length)

  // cudaStream_t stream;

  // SplitKV-related parameters using [batch, split, s_q, h_q, ...]
  // layouts. Partial LSE is float32; partial output uses the output dtype.
  float *__restrict__ lse_accum;
  cutlass::bfloat16_t *__restrict__ o_accum;
  int stride_lse_accum_b, stride_lse_accum_split, stride_lse_accum_s_q;
  int stride_o_accum_b, stride_o_accum_split, stride_o_accum_s_q,
      stride_o_accum_h_q;
  int num_kv_splits;
  void *__restrict__ tile_scheduler_metadata_ptr; // unused by no-split sparse
                                                  // decode for now
  int *__restrict__ num_splits_ptr; // [batch_size+1, ], contiguous
  int num_sm_parts;
  int num_sm;
  // Zero selects the direct full grid. A positive value launches num_sm times
  // this many persistent workgroups and reuses one fused scratch slot/worker.
  int fused_persistent_waves;
};

// WA: avoid issue of not supported device-only copy
struct XPUSparseDecodeAttnFwdParams : public SparseAttnDecodeParams {
  explicit XPUSparseDecodeAttnFwdParams(sycl::queue &queue_)
      : queue(queue_) {}

  // Host-only borrowed stream queue. Device kernels receive only the sliced
  // SparseAttnDecodeParams base, so owning/copying a reference-counted queue in
  // every chunk-local params snapshot is unnecessary. The current XPU stream
  // owns the queue beyond these immediate asynchronous host submissions.
  sycl::queue &queue;
  // Opt-in direct fused XE3 v1 path. Device code receives only the base params;
  // this flag selects whether the host launches gather+dense or one fused grid.
  bool fused_decode = false;
  // Fused decode head block; the host sizes scratch and splits with it.
  int fused_b_h = 0;
};

template <int D_QK, bool HAVE_TOPK_LENGTH>
void launch_sparse_mla_prefill_gather_kernel(
    const XPUSparseAttnFwdParams &params);

template <int D_QK, bool HAVE_TOPK_LENGTH, bool HAS_ATTN_SINK>
void launch_sparse_mla_prefill_fwd_kernel(const XPUSparseAttnFwdParams &params);

template <int D_QK, bool HAS_TOPK_LENGTH, ModelType MODEL_TYPE>
void launch_sparse_mla_decode_fp8_fwd_kernel(
    const XPUSparseDecodeAttnFwdParams &params);

template <int D_QK, bool HAS_TOPK_LENGTH, ModelType MODEL_TYPE>
void launch_sparse_mla_decode_fp8_splitkv_kernel(
    const XPUSparseDecodeAttnFwdParams &params);

} // namespace FLASH_NAMESPACE
