/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#include "deepklox_sparse_mla_dispatch_config.h"

#include <ATen/xpu/XPUContext.h>
#include <torch/types.h>

#include "flash.h"
#include "flash_common_xpu.hpp"
#include "mla/xe_3/flash_mla_v4e_dispatch.hpp"
#include "mla/xe_3/sparse_mla_prefill_v4.h"
#include "namespace_config.h"
#include "utils.h"

#include "cutlass/bfloat16.h"
#include "cutlass/kernel_hardware_info.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <optional>

namespace FLASH_NAMESPACE {

namespace {

inline int query_sm_count(const sycl::queue& queue) {
  const sycl::device dev = queue.get_device();
  static thread_local std::optional<sycl::device> cached_dev;
  static thread_local int cached_sm = 0;
  if (cached_sm > 0 && cached_dev.has_value() && *cached_dev == dev)
    return cached_sm;
  cached_dev = dev;
  cached_sm = static_cast<int>(
      dev.get_info<sycl::ext::intel::info::device::gpu_slices>() *
      dev.get_info<sycl::ext::intel::info::device::gpu_subslices_per_slice>());
  return cached_sm;
}

#if defined(DEEPKLOX_ENABLED_KERNELS_SPARSE_MLA_PREFILL)
inline uint64_t query_l2_bytes(const sycl::queue& queue) {
  const sycl::device dev = queue.get_device();
  static thread_local std::optional<sycl::device> cached_dev;
  static thread_local uint64_t cached_l2 = 0;
  if (cached_l2 > 0 && cached_dev.has_value() && *cached_dev == dev)
    return cached_l2;
  cached_dev = dev;
  cached_l2 = static_cast<uint64_t>(
      dev.get_info<sycl::info::device::global_mem_cache_size>());
  return cached_l2;
}

// Route long-context V4.1 MXFP8 multi-wave prefill (largest KV cache > 1.5*L2,
// >= 4 waves) on variant1 to sparse_mla_prefill_v4, whose extra L2 prefetch
// stage hides irregular DRAM gather latency.
inline bool prefer_v4_long_context(const XPUSparseAttnFwdParams& p) {
  if (!p.kv_v41 || p.extra_kv_mxfp4 || p.d_qk != 512 || p.h_q < 64 ||
      (p.h_q % 64) != 0 || !is_cri_variant1(p.queue))
    return false;
  const uint64_t l2_bytes = query_l2_bytes(p.queue);
  if (l2_bytes == 0)
    return false;
  const uint64_t row_b =
      uint64_t(KVCacheFormat<ModelType::V41>::kHeadBytes);
  const uint64_t main_kv_bytes = uint64_t(p.s_kv) * row_b;
  const uint64_t extra_kv_bytes =
      p.extra_topk > 0 ? uint64_t(p.extra_s_kv) * row_b : 0ull;
  if (std::max(main_kv_bytes, extra_kv_bytes) * 2ull <= 3ull * l2_bytes)
    return false;
  const int cores = p.num_sm > 0 ? p.num_sm : 32;
  const int64_t slots = int64_t(2) * cores;
  const int64_t units = int64_t(p.s_q) * (p.h_q / 64);
  return units >= 4 * slots && sparse_mla_prefill_v4_supports(p);
}
#endif

inline int sparse_mla_decode_select_b_h(
    int h_q, int d_qk, bool has_attn_sink) {
  if (h_q <= 8)
    return 8;
  // DeepSeek V3/V3.1/V3.2 (D_QK=576) hits correctness issues on the XE3P
  // non-split B_H=32 and B_H=64 decode specializations. Keep that layout on
  // the spill-free B_H=16 policy until the wider variants are proven safe.
  if (d_qk == SparseFp8Layout<576>::kDQk)
    return 16;
  if (h_q <= 16)
    return 16;
  if (h_q <= 32)
    return has_attn_sink ? 16 : 32;
  return 64;
}

inline int page_block_shift_or_negative(int page_block_size) {
  if (page_block_size <= 0 ||
      (page_block_size & (page_block_size - 1)) != 0) {
    return -1;
  }
  int shift = 0;
  while (page_block_size > 1) {
    page_block_size >>= 1;
    ++shift;
  }
  return shift;
}


constexpr int kSparseMlaDecodeDefaultSplitCap = 32;

inline int sparse_mla_decode_topk_tiles(int topk, int extra_topk) {
  constexpr int tile = SPARSE_MLA_DECODE_FUSED_B_TOPK;
  // Match the fused main kernel's two-scope loop. Main and extra are tiled
  // independently so a partial main tile never shares a tile with extra KV.
  return (topk + tile - 1) / tile + (extra_topk + tile - 1) / tile;
}

// Head block for the fused decode kernels. B_H=64 stages each KV tile once
// for 64 heads, but a split never goes below one top-k tile per workgroup, so
// when that grid cannot reach every Xe core B_H=32 doubles it instead.
inline int sparse_mla_fused_decode_select_b_h(
    int h_q, int64_t rows, int topk_tiles, int num_xe_cores) {
  if (h_q <= 8)
    return 8;
  if (h_q <= 16)
    return 16;
  if (h_q <= 32)
    return 32;
  const int64_t b_h64_max_wgs =
      rows * ((h_q + 63) / 64) *
      std::clamp(topk_tiles, 1, kSparseMlaDecodeDefaultSplitCap);
  return b_h64_max_wgs < num_xe_cores ? 32 : 64;
}

inline int sparse_mla_num_splits_heuristic(
    int num_xe_cores, int batch_size, int seq_len_q, int num_heads_q,
    int split_b_h, int topk_tiles) {
  constexpr int default_split_cap = kSparseMlaDecodeDefaultSplitCap;
  if (topk_tiles < 2)
    return 1;

  const int head_tiles = (num_heads_q + split_b_h - 1) / split_b_h;
  const int base_wgs = batch_size * seq_len_q * head_tiles;
  int split_cap = default_split_cap;
  // H8 decode with a short logical grid is workgroup-starved at 32 splits.
  // The Reduce64 adjacent-load pipeline keeps the larger merge low-overhead,
  // so exposing up to 64 independent attention workgroups wins for long top-k
  // rows. Keep the old cap for wider heads and already-parallel grids until
  // those regimes are tuned independently.
  constexpr int h8_low_parallelism_split_cap = 64;
  if (split_b_h == 8 && base_wgs <= 8 &&
      topk_tiles > default_split_cap) {
    split_cap = h8_low_parallelism_split_cap;
  }
  const int max_splits = std::min(topk_tiles, split_cap);
  if (max_splits <= 1)
    return 1;

  // Wave model: a fused workgroup has B_H/2 subgroups, so an Xe core holds
  // 64/B_H of them (B_H=8 measured best at 6). Pick the split count that
  // minimizes waves * (topk tiles per split + per-workgroup overhead); ties
  // keep fewer splits, which also keeps the reduce cheaper.
  const int wgs_per_core = split_b_h <= 8 ? 6 : std::max(1, 64 / split_b_h);
  const int64_t slots =
      static_cast<int64_t>(std::max(1, num_xe_cores)) * wgs_per_core;
  constexpr int64_t wg_overhead_tiles = 6;
  auto valid_split = [&](int splits) {
    const int tiles_per_split = (topk_tiles + splits - 1) / splits;
    return (topk_tiles + tiles_per_split - 1) / tiles_per_split == splits;
  };
  // Narrow head blocks are gather-latency bound: a second wave costs more
  // than its shorter splits save, so fill exactly one wave.
  if (split_b_h <= 16) {
    for (int splits = max_splits; splits > 1; --splits) {
      if (valid_split(splits) &&
          static_cast<int64_t>(base_wgs) * splits <= slots)
        return splits;
    }
    return 1;
  }
  int best_splits = 1;
  int64_t best_cost = std::numeric_limits<int64_t>::max();
  for (int splits = 1; splits <= max_splits; ++splits) {
    if (!valid_split(splits))
      continue;
    const int tiles_per_split = (topk_tiles + splits - 1) / splits;
    const int64_t waves =
        (static_cast<int64_t>(base_wgs) * splits + slots - 1) / slots;
    const int64_t cost = waves * (tiles_per_split + wg_overhead_tiles);
    if (cost < best_cost) {
      best_cost = cost;
      best_splits = splits;
    }
  }
  return best_splits;
}

// Per-chunk gathered_k sizing for sparse MLA prefill, shared by the fused
// single-kernel path and the non-fused two-kernel path.
//
// The gather kernel writes gathered_k and the dense kernel immediately reads it
// back, so gathered_k is a producer->consumer handoff. Sizing the per-chunk
// workspace to FIT IN L3 keeps that handoff on chip: the gather write and the
// dense read both stay L3-resident and avoid round-tripping to DRAM. Do NOT
// raise this to "increase concurrency": a larger cap pushes gathered_k out of
// L3 into DRAM and degrades performance. Tunable at runtime via
// DEEPKLOX_SPARSE_PREFILL_CHUNK_MB (in MiB); default 16 MiB.
//
// The fused path uses the identical grid mapping to the non-fused dense kernel
// (one WG per (seq, head_block), V_SPLIT along y) and gathers each seq into
// slot == seq_idx, so it needs one slot per seq in the chunk -> the same sizing
// as the non-fused path.
inline int sparse_mla_prefill_chunk_size(int64_t per_seq_gathered_bytes,
                                         int s_q) {
  constexpr int64_t PREFILL_GATHERED_K_DEFAULT_MB = 16;
  int64_t prefill_gathered_k_max_mb = PREFILL_GATHERED_K_DEFAULT_MB;
  if (const char *env = std::getenv("DEEPKLOX_SPARSE_PREFILL_CHUNK_MB")) {
    const long v = std::atol(env);
    if (v > 0)
      prefill_gathered_k_max_mb = static_cast<int64_t>(v);
  }
  const int64_t prefill_gathered_k_max_bytes =
      prefill_gathered_k_max_mb * 1024 * 1024;
  int chunk_size = std::max(
      1, static_cast<int>(prefill_gathered_k_max_bytes / per_seq_gathered_bytes));
  return std::min(chunk_size, s_q);
}

// Expose top-k parallelism when a decode-like prefill shape has too few query
// rows/head blocks to fill the machine. Returns the number of key splits;
// `h64` says on entry whether 64-head blocks may be split and on return
// whether they are.
inline int sparse_mla_prefill_num_splits_heuristic(
    int s_q, int h_q, int topk, int extra_topk, int sm_count, bool &h64) {
  // Main and extra top-k are tiled independently, as in the kernel.
  const int topk_blocks =
      (topk + SPARSE_MLA_PREFILL_FUSED_B_TOPK - 1)
      / SPARSE_MLA_PREFILL_FUSED_B_TOPK
      + (extra_topk + SPARSE_MLA_PREFILL_FUSED_B_TOPK - 1)
      / SPARSE_MLA_PREFILL_FUSED_B_TOPK;

  // 64-head blocks: one 8-thread work-group per (token, head block, split).
  // Fill the hardware threads, 4 such work-groups per Xe core, without
  // exceeding them. Left to the 32-head policy below with fewer than 4
  // work-groups before the split, or when a split saves fewer than 5 key
  // tiles per work-group.
  if (h64) {
    const int64_t base_wgs = static_cast<int64_t>(s_q) * (h_q / 64);
    // DEEPKLOX_SPARSE_PREFILL_SPLIT_TARGET overrides the work-group target.
    static const int target_env = [] {
      const char *env = std::getenv("DEEPKLOX_SPARSE_PREFILL_SPLIT_TARGET");
      return env != nullptr ? std::atoi(env) : 0;
    }();
    const int target_wgs = target_env > 0 ? target_env : 4 * sm_count;
    constexpr int min_base_wgs = 4;
    constexpr int min_saved_blocks = 5;
    constexpr int split_cap = 32;
    if (topk_blocks > min_saved_blocks && base_wgs >= min_base_wgs
        && base_wgs <= target_wgs / 2) {
      int requested = std::min(
          static_cast<int>(target_wgs / base_wgs),
          std::min(topk_blocks, split_cap));
      // Stay within the lean reducer's 8 splits while a split then holds at
      // most 4 key tiles.
      constexpr int lean_splits = 8;
      constexpr int lean_max_blocks = 4;
      if (requested > lean_splits
          && topk_blocks <= lean_splits * lean_max_blocks)
        requested = lean_splits;
      const int blocks_per_split =
          (topk_blocks + requested - 1) / requested;
      const int splits =
          (topk_blocks + blocks_per_split - 1) / blocks_per_split;
      if (topk_blocks - blocks_per_split >= min_saved_blocks && splits > 1)
        return splits;
    }
    h64 = false;
  }

  // 32-head or smaller blocks: mirrors sparse decode's SplitKV policy, then
  // removes empty tail splits caused by ceil-div block partitioning.
  const int b_h = h_q <= 8 ? 8 : (h_q <= 16 ? 16 : 32);
  if (topk_blocks < 2)
    return 1;

  const int head_blocks = (h_q + b_h - 1) / b_h;
  const int base_wgs = std::max(1, s_q * head_blocks);
  constexpr int default_split_cap = 32;
  int split_cap = default_split_cap;
  if (b_h == 8 && base_wgs <= 8 && topk_blocks > default_split_cap) {
    split_cap = 64;
  }
  const int target_wgs = std::max(2048 / b_h, 32);
  const int requested = std::clamp(
      (2 * target_wgs + base_wgs) / (2 * base_wgs), 1,
      std::min(topk_blocks, split_cap));
  const int blocks_per_split =
      (topk_blocks + requested - 1) / requested;
  return (topk_blocks + blocks_per_split - 1) / blocks_per_split;
}

inline int checked_i32(int64_t v, const char *what) {
  TORCH_CHECK(v >= 0 && v <= std::numeric_limits<int32_t>::max(),
              "sparse_mla: ", what, " exceeds int32 range");
  return static_cast<int>(v);
}

// Helper to ensure an output tensor does not have internally overlapping memory
// (e.g., from expand()), while accepting valid non-overlapping padded/strided views.
inline bool tensor_strides_non_overlapping(const at::Tensor& t) {
  std::vector<std::pair<int64_t, int64_t>> dims;  // (stride, size)
  for (int64_t d = 0; d < t.dim(); ++d) {
    if (t.size(d) > 1) {
      dims.emplace_back(t.stride(d), t.size(d));
    }
  }
  std::sort(dims.begin(), dims.end());
  int64_t span = 1;
  for (const auto& [stride, size] : dims) {
    if (stride < span) {
      return false;
    }
    span = stride * (size - 1) + span;
  }
  return true;
}

// The kernels read and write bfloat16 rows as 32-bit pairs: a row that starts
// off a 4-byte boundary gives wrong results.
inline bool bf16_rows_dword_aligned(const at::Tensor &t) {
  if (reinterpret_cast<uintptr_t>(t.data_ptr()) % 4 != 0) {
    return false;
  }
  for (int64_t d = 0; d + 1 < t.dim(); ++d) {
    if (t.size(d) > 1 && t.stride(d) % 2 != 0) {
      return false;
    }
  }
  return true;
}

} // namespace

#ifdef DEEPKLOX_ENABLED_KERNELS_SPARSE_MLA_PREFILL
std::vector<at::Tensor> flash_mla_sparse_attn_prefill_interface(
    const at::Tensor &q,       // [s_q, h_q, d_qk]
    const at::Tensor &kv,      // [s_kv, h_kv, d_qk] bf16; packed fp8 rows
                               // [..., 656] V32 or [..., 512] V32_NO_ROPE_RAW;
                               // or V4.1 paged [blocks, block_size, 1, 528]
    const at::Tensor &indices, // [s_q, h_kv, topk]
    float sm_scale, int d_v,
    const std::optional<at::Tensor> &attn_sink,   // [h_q]
    const std::optional<at::Tensor> &topk_length, // [s_q] or [s_q / n]
    const std::optional<at::Tensor> &output,      // [s_q, h_q, d_v]
    bool return_softmax_lse,
    const std::optional<at::Tensor> &extra_kv,          // V4.1 paged, like kv
    const std::optional<at::Tensor> &extra_indices,     // [s_q, 1, extra_topk]
    const std::optional<at::Tensor> &extra_topk_length, // like topk_length
    const std::optional<at::Tensor> &lse_in
    ) {
  TORCH_CHECK(is_xe3p_arch(q.device().index()),
              "flash_mla_sparse_attn_prefill: requires an Xe3P (CRI) device");
  // Packed fp8 KV. Flat layouts: every token row is one KV slot, whatever the
  // leading (flat or [num_blocks, block_size]) view; indices are flat slot ids.
  // Both are inferred from the row width (every packed layout has its own
  // width, see flash.h): 656 B rows are the DeepSeek V3.2 fp8_ds_mla cache
  // (d_qk=576) and 512 B rows are V32_NO_ROPE_RAW (512 unscaled fp8 e4m3
  // values, no scales, no RoPE; d_qk=512). The V4.1 paged MXFP8 cache
  // ([num_blocks, block_size, 1, 528]) is the third prefill layout.
  const bool kv_fp8 = kv.scalar_type() == at::ScalarType::Byte ||
                      kv.scalar_type() == at::ScalarType::Float8_e4m3fn;
  // V4.1 paged MXFP8: indices are block_idx * page_block_size + offset.
  using V41Layout = KVCacheFormat<ModelType::V41>;
  const bool kv_v41 = kv_fp8 && kv.dim() == 4
      && kv.size(-1) == V41Layout::kHeadBytes;
  // Flat packed rows (V32 or V32_NO_ROPE_RAW), inferred from the row width.
  const bool kv_flat_fp8 = kv_fp8 && !kv_v41;
  int s_q = checked_i32(q.size(0), "s_q");
  int h_q = checked_i32(q.size(1), "h_q");
  int d_qk = checked_i32(q.size(2), "d_qk");
  int fp8_kv_row_bytes = 0;
  if (kv_flat_fp8) {
    const int row_bytes = checked_i32(kv.size(-1), "row_bytes");
    ModelType layout = ModelType::V32;
    if (row_bytes == sparse_kv_head_bytes(ModelType::V32)) {
      layout = ModelType::V32;
    } else if (row_bytes == sparse_kv_head_bytes(ModelType::V32_NO_ROPE_RAW)) {
      layout = ModelType::V32_NO_ROPE_RAW;
    } else {
      TORCH_CHECK(false,
                  "fp8 KV cache rows must be 656 bytes (V32 fp8_ds_mla, "
                  "d_qk=576), 512 bytes (V32_NO_ROPE_RAW, d_qk=512, unscaled) "
                  "or a V4.1 paged [num_blocks, block_size, 1, 528] cache; the "
                  "DeepSeek V4 (584 B) rows have no prefill kernel. Got ",
                  row_bytes);
    }
    TORCH_CHECK(d_qk == sparse_kv_d_qk(layout), "packed fp8 KV rows of ",
                row_bytes, " bytes require q head dim ", sparse_kv_d_qk(layout),
                ", got ", d_qk);
    fp8_kv_row_bytes = row_bytes;
  } else if (kv_v41) {
    fp8_kv_row_bytes = V41Layout::kHeadBytes;
  }
  // Flat rows are addressed by int32 indices, so their count must fit one.
  const int64_t flat_fp8_rows = kv_flat_fp8 ? kv.numel() / fp8_kv_row_bytes : 0;
  TORCH_CHECK(flat_fp8_rows <= std::numeric_limits<int>::max(),
              "fp8 KV cache has ", flat_fp8_rows, " rows; int32 indices address at most ",
              std::numeric_limits<int>::max());
  int s_kv = kv_v41 ? static_cast<int>(kv.size(0) * kv.size(1))
      : kv_flat_fp8 ? static_cast<int>(flat_fp8_rows)
                    : static_cast<int>(kv.size(0));
  int h_kv = kv_fp8 ? 1 : checked_i32(kv.size(1), "h_kv");
  int topk = checked_i32(indices.size(2), "topk");
  bool have_topk_length = topk_length.has_value();
  TORCH_CHECK(q.dim() == 3, "q must be 3D");
  TORCH_CHECK(kv_fp8 || kv.dim() == 3, "kv must be 3D");
  TORCH_CHECK(indices.dim() == 3, "indices must be 3D");
  auto check_v41_paged_kv = [](const at::Tensor &t, const char *name) {
    TORCH_CHECK(t.scalar_type() == at::ScalarType::Byte ||
                    t.scalar_type() == at::ScalarType::Float8_e4m3fn,
                name, " must be uint8 or float8_e4m3fn packed storage");
    TORCH_CHECK(t.dim() == 4 && t.size(1) > 0 && t.size(2) == 1 &&
                    t.size(3) == V41Layout::kHeadBytes,
                name, " must be a V4.1 [num_blocks, block_size, 1, 528] cache");
    TORCH_CHECK(t.stride(1) == V41Layout::kHeadBytes && t.stride(3) == 1,
                name, " must use the canonical 528-byte row view");
    TORCH_CHECK(t.stride(0) >= t.size(1) * V41Layout::kHeadBytes &&
                    t.stride(0) % 16 == 0 &&
                    reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                name, " pages must be 16-byte aligned and non-overlapping");
    CHECK_DEVICE(t);
  };
  if (kv_v41) {
    TORCH_CHECK(d_qk == V41Layout::kDQk,
                "V4.1 KV sparse prefill requires d_qk=512");
    check_v41_paged_kv(kv, "kv");
    TORCH_CHECK(indices.size(1) == 1, "fp8 KV cache has a single KV head");
  }
  if (kv_flat_fp8) {
    TORCH_CHECK(kv.is_contiguous(), "fp8 KV cache must be contiguous");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(kv.data_ptr()) % 16 == 0,
                "fp8 KV cache must be 16-byte aligned");
    TORCH_CHECK(indices.size(1) == 1, "fp8 KV cache has a single KV head");
  }

  if (attn_sink.has_value()) {
    TORCH_CHECK(attn_sink.value().dim() == 1, "attn_sink must be 1D");
  }
  if (topk_length.has_value()) {
    TORCH_CHECK(topk_length.value().dim() == 1, "topk_length must be 1D");
  }

  TORCH_CHECK(d_qk == 576 || d_qk == 512, "d_qk must be 576 or 512 ");
  TORCH_CHECK(d_v == 512, "d_v must be 512");

  TORCH_CHECK(q.dtype() == torch::kBFloat16, "q must be bfloat16");
  TORCH_CHECK(kv_fp8 || kv.dtype() == torch::kBFloat16,
              "kv must be bfloat16 or a packed fp8 (V32 fp8_ds_mla or "
              "V32_NO_ROPE_RAW) uint8/float8_e4m3fn cache");
  TORCH_CHECK(indices.dtype() == torch::kInt32, "indices must be int32");
  CHECK_DEVICE(q);
  CHECK_DEVICE(kv);
  CHECK_DEVICE(indices);
  if (attn_sink.has_value()) {
    TORCH_CHECK(attn_sink.value().dtype() == torch::kFloat32,
                "attn_sink must be float32");
    CHECK_DEVICE(attn_sink.value());
  }
  if (topk_length.has_value()) {
    TORCH_CHECK(topk_length.value().dtype() == torch::kInt32,
                "topk_length must be int32");
    CHECK_DEVICE(topk_length.value());
  }

  int extra_topk = 0;
  const bool extra_kv_mxfp4 = extra_kv.has_value() &&
      extra_kv->size(-1) == SparseMxfp4Layout::kHeadBytes;
  if (extra_kv.has_value()) {
    TORCH_CHECK(kv_v41, "extra_kv requires a V4.1 paged MXFP8 kv cache");
    if (extra_kv_mxfp4) {
      const at::Tensor &e = *extra_kv;
      TORCH_CHECK(e.scalar_type() == at::ScalarType::Byte,
                  "MXFP4 extra_kv must be uint8 packed storage");
      TORCH_CHECK(e.dim() == 4 && e.size(1) > 0 && e.size(2) == 1,
                  "MXFP4 extra_kv must be [num_blocks, block_size, 1, 272]");
      TORCH_CHECK(e.stride(1) == SparseMxfp4Layout::kHeadBytes &&
                      e.stride(3) == 1,
                  "MXFP4 extra_kv must use the canonical 272-byte row view");
      TORCH_CHECK(e.stride(0) >= e.size(1) * SparseMxfp4Layout::kHeadBytes &&
                      e.stride(0) % 16 == 0 &&
                      reinterpret_cast<uintptr_t>(e.data_ptr()) % 16 == 0,
                  "MXFP4 extra_kv pages must be 16-byte aligned and "
                  "non-overlapping");
      CHECK_DEVICE(e);
    } else {
      check_v41_paged_kv(*extra_kv, "extra_kv");
    }
    TORCH_CHECK(extra_indices.has_value(),
                "extra_indices must be provided when extra_kv is provided");
    TORCH_CHECK(extra_indices->dim() == 3 && extra_indices->size(0) == s_q &&
                    extra_indices->size(1) == 1,
                "extra_indices must be [s_q, 1, extra_topk]");
    TORCH_CHECK(extra_indices->dtype() == torch::kInt32,
                "extra_indices must be int32");
    CHECK_DEVICE(extra_indices.value());
    extra_topk = checked_i32(extra_indices->size(2), "extra_topk");
  } else {
    TORCH_CHECK(!extra_indices.has_value() && !extra_topk_length.has_value(),
                "extra_indices/extra_topk_length require extra_kv");
  }
  if (extra_topk_length.has_value()) {
    TORCH_CHECK(extra_topk_length->dim() == 1,
                "extra_topk_length must be 1D");
    TORCH_CHECK(extra_topk_length->dtype() == torch::kInt32,
                "extra_topk_length must be int32");
    CHECK_DEVICE(extra_topk_length.value());
  }
  // A length tensor holds one entry per query row, or one per group of
  // consecutive query rows (e.g. per sequence of a batch).
  auto length_rows_of = [&](const std::optional<at::Tensor> &len,
                            const char *name) {
    if (!len.has_value() || len->size(0) == s_q)
      return 1;
    TORCH_CHECK(len->size(0) > 0 && len->size(0) < s_q &&
                    s_q % len->size(0) == 0,
                name,
                " must hold one entry per query row or per group of rows");
    return static_cast<int>(s_q / len->size(0));
  };
  int length_rows = length_rows_of(topk_length, "topk_length");
  if (extra_topk_length.has_value()) {
    const int extra_rows =
        length_rows_of(extra_topk_length, "extra_topk_length");
    TORCH_CHECK(!topk_length.has_value() || extra_rows == length_rows,
                "topk_length and extra_topk_length must group the same rows");
    length_rows = extra_rows;
  }
  // The kernels mask invalid keys before scaling: a scale <= 0 would give
  // them weight.
  TORCH_CHECK(std::isfinite(sm_scale) && sm_scale > 0,
              "flash_mla_sparse_attn_prefill: sm_scale must be finite and "
              "positive");
  TORCH_CHECK(topk > 0, "flash_mla_sparse_attn_prefill: topk must be > 0");
  TORCH_CHECK(q.stride(2) == 1,
              "flash_mla_sparse_attn_prefill: q last dim must be contiguous");
  TORCH_CHECK(bf16_rows_dword_aligned(q),
              "flash_mla_sparse_attn_prefill: q rows must start on 4-byte "
              "boundaries");
  if (!kv_fp8) {
    TORCH_CHECK(kv.size(2) == d_qk && h_kv > 0 && kv.stride(2) == 1,
                "flash_mla_sparse_attn_prefill: kv must be [s_kv, h_kv, d_qk] "
                "with a contiguous last dim");
    TORCH_CHECK(indices.size(1) == h_kv,
                "flash_mla_sparse_attn_prefill: indices dim 1 must equal h_kv");
  }
  TORCH_CHECK(indices.size(0) == s_q,
              "flash_mla_sparse_attn_prefill: indices dim 0 must equal s_q");
  if (attn_sink.has_value()) {
    TORCH_CHECK(attn_sink->size(0) == h_q,
                "flash_mla_sparse_attn_prefill: attn_sink must have shape [h_q]");
  }
  if (output.has_value()) {
    TORCH_CHECK(output->is_xpu() && output->dtype() == torch::kBFloat16 &&
                    output->sizes() == torch::IntArrayRef({s_q, h_q, d_v}) &&
                    output->is_contiguous(),
                "flash_mla_sparse_attn_prefill: output must be a contiguous "
                "bfloat16 XPU tensor of shape [s_q, h_q, d_v]");
    TORCH_CHECK(bf16_rows_dword_aligned(*output),
                "flash_mla_sparse_attn_prefill: output must start on a "
                "4-byte boundary");
  }
  if (lse_in.has_value()) {
    TORCH_CHECK(lse_in->is_xpu() && lse_in->dtype() == torch::kFloat &&
                    lse_in->sizes() == torch::IntArrayRef({s_q, h_q}) &&
                    lse_in->is_contiguous(),
                "flash_mla_sparse_attn_prefill: lse must be a contiguous "
                "float32 XPU tensor of shape [s_q, h_q]");
  }
  {
    const auto dev = q.device();
    auto same_dev_opt = [&dev](const std::optional<at::Tensor> &t) {
      return !t.has_value() || t->device() == dev;
    };
    TORCH_CHECK(kv.device() == dev && indices.device() == dev &&
                    same_dev_opt(attn_sink) && same_dev_opt(topk_length) &&
                    same_dev_opt(output) && same_dev_opt(lse_in) &&
                    same_dev_opt(extra_kv) && same_dev_opt(extra_indices) &&
                    same_dev_opt(extra_topk_length),
                "flash_mla_sparse_attn_prefill: all tensors must be on the "
                "same device as q");
  }
  // One HAVE_TOPK_LENGTH instantiation serves both ranges; the kernel checks
  // each length pointer before reading it.
  have_topk_length = have_topk_length || extra_topk_length.has_value();

  // Allocate results and buffers
  const c10::DeviceGuard device_guard(q.device());
  auto opts = q.options();

  at::Tensor out =
      output.has_value() ? output.value() : torch::empty({s_q, h_q, d_v}, opts);
  at::Tensor lse =
      lse_in.has_value() ? lse_in.value() : torch::empty({s_q, h_q}, opts.dtype(torch::kFloat));
  at::Tensor max_logits = torch::empty({s_q, h_q}, opts.dtype(torch::kFloat));

  // Non-fused chunks gathered_k along s_q to keep its producer/consumer handoff
  // in L3. Direct fused intentionally allocates one logical-WG slot instead:
  // only the currently scheduled wave is hot, and unique slots avoid unsafe
  // assumptions about workgroup scheduling order.
  //
  // Fused single-launch prefill is enabled by default and can be disabled with
  // DEEPKLOX_SPARSE_PREFILL_DISABLE_FUSED=1. It launches every
  // token/head-block WG at once.
  // Each WG owns a compact [B_TOPK,d_qk] scratch tile and overwrites it for each
  // topk block. Hardware scheduling in waves keeps these tiles L3-resident
  // without a host or device-side chunk loop.
  static const bool disable_fused_prefill = [] {
    const char *env =
        std::getenv("DEEPKLOX_SPARSE_PREFILL_DISABLE_FUSED");
    return env != nullptr && env[0] == '1';
  }();
  // The fused vector gather uses D_QK as a compile-time row pitch, matching
  // the dense block-copy descriptors. D_QK=512 uses a 4/4/4/4 QK-tile split;
  // D_QK=576 uses the canonical balanced 5/5/4/4 split. Fall back to the
  // stride-aware non-fused path for non-canonical KV views, and for a bf16 KV
  // off a 4-byte boundary, which only that path reads correctly.
  const bool fused_kv_has_static_pitch =
      kv_fp8 || (h_kv == 1 && kv.stride(0) == d_qk && kv.stride(1) == d_qk &&
                 kv.stride(2) == 1 &&
                 reinterpret_cast<uintptr_t>(kv.data_ptr()) % 4 == 0);
  TORCH_CHECK(!kv_fp8 || !disable_fused_prefill,
              "fp8 KV sparse prefill requires the fused prefill path");
  // The fused split-D staging path is tuned and validated for at least one
  // complete B_TOPK tile. Very short rows are latency-insensitive and the
  // stride-aware gather+dense path handles their partial tile directly; fp8
  // KV has no such fallback.
  const bool run_fused_prefill =
      !disable_fused_prefill && fused_kv_has_static_pitch;
  static const bool use_persistent_fused_prefill = [] {
    const char *env =
        std::getenv("DEEPKLOX_SPARSE_PREFILL_PERSISTENT");
    // Persistent scheduling remains opt-in; unset defaults to disabled.
    return env != nullptr && env[0] == '1';
  }();
  static const int persistent_waves = [] {
    const char *env =
        std::getenv("DEEPKLOX_SPARSE_PREFILL_PERSISTENT_WAVES");
    // 4 waves preserves occupancy while minimizing the persistent loop/cache
    // footprint. Keep 6/8 available for explicit shape/device sweeps.
    return env != nullptr ? std::atoi(env) : 4;
  }();
  // Only the single-launch fused kernels index the lengths by row group.
  std::optional<at::Tensor> row_topk_length = topk_length;
  std::optional<at::Tensor> row_extra_topk_length = extra_topk_length;
  if (length_rows > 1 && !run_fused_prefill) {
    if (row_topk_length.has_value())
      row_topk_length = row_topk_length->repeat_interleave(length_rows);
    if (row_extra_topk_length.has_value())
      row_extra_topk_length =
          row_extra_topk_length->repeat_interleave(length_rows);
    length_rows = 1;
  }
  // The kernels index the lengths with unit stride.
  if (row_topk_length.has_value())
    row_topk_length = row_topk_length->contiguous();
  if (row_extra_topk_length.has_value())
    row_extra_topk_length = row_extra_topk_length->contiguous();
  auto &queue = at::xpu::getCurrentXPUStream().queue();

  cutlass::KernelHardwareInfo hw_info;
  hw_info.sm_count = query_sm_count(queue);
  TORCH_CHECK(hw_info.sm_count > 0,
              "Failed to query device multiprocessor count");

  const int64_t per_seq_gathered_bytes =
      static_cast<int64_t>(topk) * d_qk * 2; // bf16 = 2 bytes

  // Non-fused uses the measured L3-fit chunk size. Direct fused needs one
  // unique slot per logical workgroup because workgroup execution order is not
  // guaranteed; modulo reuse would race across waves.
  const int chunk_size =
      sparse_mla_prefill_chunk_size(per_seq_gathered_bytes, s_q);
  // SplitKV is selected automatically from the actual query-token/head grid.
  // Large prefill grids stay on the direct kernel; decode-like small-s_q grids
  // expose top-k parallelism without requiring a runtime environment switch.
  // 64-head blocks keep their layout and split the keys where that policy
  // applies (DEEPKLOX_SPARSE_PREFILL_SPLIT_H64=0 disables); other grids fall
  // back to 32-head blocks.
  static const bool split_h64_env = [] {
    const char *env = std::getenv("DEEPKLOX_SPARSE_PREFILL_SPLIT_H64");
    return env == nullptr || env[0] != '0';
  }();
  bool split_h64 =
      run_fused_prefill && split_h64_env && d_qk == 512
          && h_q % 64 == 0 && !use_persistent_fused_prefill;
  const int num_kv_splits =
      run_fused_prefill
      ? sparse_mla_prefill_num_splits_heuristic(
            s_q, h_q, topk, extra_topk, hw_info.sm_count, split_h64)
      : 1;

  // SplitKV already supplies independent logical work. Persistent scheduling
  // would only serialize those splits onto fewer workers and complicate the
  // partial-workspace mapping, so retain it only for the unsplit large-s_q path.
  const bool run_persistent_fused_prefill =
      run_fused_prefill && num_kv_splits == 1
      && use_persistent_fused_prefill
      && static_cast<int64_t>(s_q)
          >= static_cast<int64_t>(persistent_waves) * hw_info.sm_count;
  TORCH_CHECK(!(run_persistent_fused_prefill && num_kv_splits > 1),
              "persistent fused prefill is incompatible with SplitKV");
  // Keep this host mapping synchronized with launch_mla_prefill_fused_kernel():
  // d_qk=512 KV (BF16, V4.1 and V32_NO_ROPE_RAW) uses B_H=64 when
  // h_q % 64 == 0; otherwise (and for d_qk=576) h_q>=32 uses B_H=32 and wider
  // head counts are covered by multiple 32-head workgroups.
  const int fused_b_h = d_qk == 512
                                && (num_kv_splits == 1 || split_h64) &&
                                !run_persistent_fused_prefill && h_q % 64 == 0
                            ? 64
                            : (h_q <= 8 ? 8 : (h_q <= 16 ? 16 : 32));
  constexpr int FUSED_V_SPLIT = 1;
  const int fused_head_blocks = (h_q + fused_b_h - 1) / fused_b_h;
  const int64_t fused_logical_wgs =
      static_cast<int64_t>(s_q) * fused_head_blocks * FUSED_V_SPLIT;
  const int64_t fused_physical_wgs =
      static_cast<int64_t>(hw_info.sm_count) * persistent_waves;
  const int64_t num_gather_slots = run_fused_prefill
      ? (run_persistent_fused_prefill
         ? fused_physical_wgs
         : fused_logical_wgs * num_kv_splits)
      : chunk_size;
  const int gathered_k_d = d_qk;
  const int gathered_k_topk = run_fused_prefill
      ? SPARSE_MLA_PREFILL_FUSED_B_TOPK : topk;

  // Workspaces are allocated after the V4 kernel gate below: that kernel needs
  // none.
  at::Tensor gathered_k;
  at::Tensor gathered_valid_mask;
  at::Tensor o_accum;
  at::Tensor lse_accum;
  at::Tensor max_logits_accum;

  XPUSparseAttnFwdParams params{
    SparseAttnFwdParams{
      s_q,
      s_kv,
      h_q,
      h_kv,
      d_qk,
      d_v,
      topk,
      sm_scale,
      sm_scale * LOG_2_E,

      (cutlass::bfloat16_t *)q.data_ptr(),
      (cutlass::bfloat16_t *)kv.data_ptr(),
      (int *)indices.data_ptr(),

      get_optional_tensor_ptr<float>(attn_sink),
      get_optional_tensor_ptr<int>(row_topk_length),

      int64_stride_to_int(q.stride(0)),
      int64_stride_to_int(q.stride(1)),
      kv_fp8 ? fp8_kv_row_bytes : int64_stride_to_int(kv.stride(0)),
      kv_fp8 ? fp8_kv_row_bytes : int64_stride_to_int(kv.stride(1)),
      int64_stride_to_int(indices.stride(0)),
      int64_stride_to_int(indices.stride(1)),

      nullptr,
      nullptr,

      0,
      0,
      0,

      (cutlass::bfloat16_t *)out.data_ptr(),
      (float *)max_logits.data_ptr(),
      (float *)lse.data_ptr(),
      true,

      hw_info.sm_count,

      chunk_size,
      run_persistent_fused_prefill ? persistent_waves : 0},
    queue};

  params.num_kv_splits = num_kv_splits;
  params.length_rows = length_rows;
  params.fused_b_h = fused_b_h;
  params.fused_prefill = run_fused_prefill;
  params.fused_persistent = run_persistent_fused_prefill;
  params.kv_fp8 = kv_flat_fp8;
  params.kv_v41 = kv_v41;
  if (kv_v41) {
    params.page_block_size = checked_i32(kv.size(1), "page_block_size");
    params.page_block_shift = page_block_shift_or_negative(params.page_block_size);
    params.stride_kv_block = kv.stride(0);
  }
  if (extra_kv.has_value()) {
    const at::Tensor &e = extra_kv.value();
    params.extra_kv = reinterpret_cast<const uint8_t *>(e.data_ptr());
    params.extra_indices =
        static_cast<const int *>(extra_indices.value().data_ptr());
    params.extra_topk_length =
        get_optional_tensor_ptr<int>(row_extra_topk_length);
    params.extra_topk = extra_topk;
    params.extra_s_kv = static_cast<int>(e.size(0) * e.size(1));
    params.extra_page_block_size = checked_i32(e.size(1), "extra_page_block_size");
    params.extra_page_block_shift =
        page_block_shift_or_negative(params.extra_page_block_size);
    params.stride_extra_kv_block = e.stride(0);
    params.stride_extra_indices_s_q = extra_indices.value().stride(0);
    params.extra_kv_mxfp4 = extra_kv_mxfp4;
  }

  // V4.1 MXFP8 cache, 64 heads: single-launch V4-role SYCL kernel (or
  // persistent Split-K + lean reduce for small s_q).
  // DEEPKLOX_SPARSE_PREFILL_V4=0 keeps the generic kernels.
  if (sparse_mla_prefill_v4_enabled()) {
    const bool route_v4_long_ctx =
        !disable_fused_prefill && prefer_v4_long_context(params);
    if (!route_v4_long_ctx &&
        mla_v4e::sparse_mla_v4e_supports(params, /*is_prefill=*/true,
                                         !disable_fused_prefill)) {
      mla_v4e::sparse_mla_v4e_launch(params, opts, /*is_prefill=*/true);
      return std::vector<at::Tensor>{out, max_logits, lse};
    }
    if (sparse_mla_prefill_v4_supports(params)) {
      const int v4_splits = sparse_mla_prefill_v4_num_splits(params);
      if (v4_splits > 1) {
        o_accum = torch::empty({v4_splits, s_q, h_q, d_v}, opts);
        lse_accum =
            torch::empty({v4_splits, s_q, h_q}, opts.dtype(torch::kFloat));
        max_logits_accum =
            torch::empty({v4_splits, s_q, h_q}, opts.dtype(torch::kFloat));
        params.num_kv_splits = v4_splits;
        params.o_accum = static_cast<cutlass::bfloat16_t *>(o_accum.data_ptr());
        params.lse_accum = static_cast<float *>(lse_accum.data_ptr());
        params.max_logits_accum =
            static_cast<float *>(max_logits_accum.data_ptr());
        params.stride_o_accum_split = int64_stride_to_int(o_accum.stride(0));
        params.stride_o_accum_s_q = int64_stride_to_int(o_accum.stride(1));
        params.stride_o_accum_h_q = int64_stride_to_int(o_accum.stride(2));
        params.stride_lse_accum_split =
            int64_stride_to_int(lse_accum.stride(0));
        params.stride_lse_accum_s_q = int64_stride_to_int(lse_accum.stride(1));
        params.stride_max_logits_accum_split =
            int64_stride_to_int(max_logits_accum.stride(0));
        params.stride_max_logits_accum_s_q =
            int64_stride_to_int(max_logits_accum.stride(1));
      }
      sparse_mla_prefill_v4_launch(params);
      return std::vector<at::Tensor>{out, max_logits, lse};
    }
  }

  gathered_k =
      torch::empty({num_gather_slots, gathered_k_topk, gathered_k_d}, opts);
  params.gathered_k = (cutlass::bfloat16_t *)gathered_k.data_ptr();
  params.stride_gathered_k_s_q = int64_stride_to_int(gathered_k.stride(0));
  params.stride_gathered_k_topk = int64_stride_to_int(gathered_k.stride(1));
  if (!run_fused_prefill) {
    gathered_valid_mask =
        torch::empty({num_gather_slots, topk}, opts.dtype(torch::kInt));
    params.gathered_valid_mask =
        static_cast<int *>(gathered_valid_mask.data_ptr());
    params.stride_gathered_mask_s_q =
        int64_stride_to_int(gathered_valid_mask.stride(0));
  }
  if (num_kv_splits > 1) {
    o_accum = torch::empty({num_kv_splits, s_q, h_q, d_v}, opts);
    lse_accum =
        torch::empty({num_kv_splits, s_q, h_q}, opts.dtype(torch::kFloat));
    max_logits_accum =
        torch::empty({num_kv_splits, s_q, h_q}, opts.dtype(torch::kFloat));
    params.lse_accum = static_cast<float *>(lse_accum.data_ptr());
    params.max_logits_accum = static_cast<float *>(max_logits_accum.data_ptr());
    params.o_accum = static_cast<cutlass::bfloat16_t *>(o_accum.data_ptr());
    params.stride_lse_accum_split = int64_stride_to_int(lse_accum.stride(0));
    params.stride_lse_accum_s_q = int64_stride_to_int(lse_accum.stride(1));
    params.stride_max_logits_accum_split =
        int64_stride_to_int(max_logits_accum.stride(0));
    params.stride_max_logits_accum_s_q =
        int64_stride_to_int(max_logits_accum.stride(1));
    params.stride_o_accum_split = int64_stride_to_int(o_accum.stride(0));
    params.stride_o_accum_s_q = int64_stride_to_int(o_accum.stride(1));
    params.stride_o_accum_h_q = int64_stride_to_int(o_accum.stride(2));
  }

  DISPATCH_HEAD_DIM(params.d_qk, HEAD_DIM_QK, [&] {
    DISPATCH_BOOLEAN_FLAG(have_topk_length, HAVE_TOPK_LENGTH, [&] {
      DISPATCH_BOOLEAN_FLAG(attn_sink.has_value(), HAS_ATTN_SINK, [&] {
        launch_sparse_mla_prefill_fwd_kernel<HEAD_DIM_QK, HAVE_TOPK_LENGTH,
                                             HAS_ATTN_SINK>(params);
      });
    });
  });
  return std::vector<at::Tensor>{out, max_logits, lse};
}
#endif

#ifdef DEEPKLOX_ENABLED_KERNELS_SPARSE_MLA_DECODE
std::tuple<at::Tensor, std::optional<at::Tensor>>
flash_mla_sparse_attn_decode_interface(
    const at::Tensor &q,       // [b, s_q, h_q, d_qk]
    const at::Tensor &kv,      // [num_blocks, page_block_size, h_k, d_qk]
    const at::Tensor &indices, // [b, s_q, topk]
    const std::optional<at::Tensor> &topk_length, // [b]
    const std::optional<at::Tensor> &attn_sink,   // [h_q]
    const std::optional<at::Tensor> &out,         // [b, s_q, h_q, d_v]
    std::optional<at::Tensor>
        &tile_scheduler_metadata, // num_sm_parts x (DecodingSchedMetaSize/4)
    std::optional<at::Tensor> &scheduler_num_splits, // batch_size + 1
    const std::optional<int64_t> &num_splits, // explicit uniform split count
    const std::optional<at::Tensor> &extra_kv,
    const std::optional<at::Tensor> &extra_indices,
    const std::optional<at::Tensor> &extra_topk_length, int d_v, float sm_scale,
    bool return_softmax_lse,
    const std::optional<at::Tensor> &lse_in) {
  TORCH_CHECK(is_xe3p_arch(q.device().index()),
              "flash_mla_sparse_attn_decode: requires an Xe3P (CRI) device");
  TORCH_CHECK(q.dim() == 4, "q must be 4D [b, s_q, h_q, d_qk]");
  TORCH_CHECK(kv.dim() == 4,
              "kv must be 4D [num_blocks, page_block_size, h_kv, head_bytes]");
  TORCH_CHECK(indices.dim() == 3, "indices must be 3D [b, s_q, topk]");

  int b = checked_i32(q.size(0), "b");
  int s_q = checked_i32(q.size(1), "s_q");
  int h_q = checked_i32(q.size(2), "h_q");
  int d_qk = checked_i32(q.size(3), "d_qk");
  int num_blocks = checked_i32(kv.size(0), "num_blocks");
  int page_block_size = checked_i32(kv.size(1), "page_block_size");
  int h_kv = checked_i32(kv.size(2), "h_kv");
  int head_bytes = checked_i32(kv.size(3), "head_bytes");
  int topk = checked_i32(indices.size(2), "topk");
  bool have_topk_length =
      topk_length.has_value() || extra_topk_length.has_value();

  TORCH_CHECK(indices.size(0) == b && indices.size(1) == s_q,
              "indices batch/query dims must match q");
  TORCH_CHECK(h_kv == 1, "sparse MLA decode currently requires h_kv == 1");
  TORCH_CHECK(page_block_size > 0, "page_block_size must be greater than 0");
  // Infer the packed cache layout from the query head dim and the packed head
  // byte width, which identify every layout uniquely (see the static_assert
  // in flash.h): DeepSeek V3/V3.1/V3.2 (d_qk=576, 656 bytes), DeepSeek V4
  // (d_qk=512, 584 bytes), DeepSeek V4.1 (d_qk=512, 528 bytes, ue8m0 scales
  // after each token) and V32_NO_ROPE_RAW (d_qk=512, 512 bytes, unscaled fp8,
  // no scales, no RoPE).
  const bool is_v32_layout = (d_qk == SparseFp8Layout<576>::kDQk);
  TORCH_CHECK(d_qk == SparseFp8Layout<512>::kDQk ||
                  d_qk == SparseFp8Layout<576>::kDQk,
              "packed fp8 sparse MLA decode requires q head dim 512 "
              "(V4/V4.1/V32_NO_ROPE_RAW) or 576 (V3.2)");
  TORCH_CHECK(d_v == 512, "d_v must be 512");
  ModelType model_type = ModelType::V32;
  if (is_v32_layout) {
    TORCH_CHECK(head_bytes == sparse_kv_head_bytes(ModelType::V32),
                "kv last dim must be packed head_bytes=656 for d_qk=576 "
                "(V3.2)");
  } else if (head_bytes == sparse_kv_head_bytes(ModelType::V4)) {
    model_type = ModelType::V4;
  } else if (head_bytes == sparse_kv_head_bytes(ModelType::V41)) {
    model_type = ModelType::V41;
  } else if (head_bytes == sparse_kv_head_bytes(ModelType::V32_NO_ROPE_RAW)) {
    model_type = ModelType::V32_NO_ROPE_RAW;
  } else {
    TORCH_CHECK(false,
                "kv last dim must be packed head_bytes=584 (V4), 528 (V4.1) "
                "or 512 (V32_NO_ROPE_RAW) for d_qk=512, got ",
                head_bytes);
  }
  const bool is_v41_layout = model_type == ModelType::V41;
  const int expected_head_bytes = sparse_kv_head_bytes(model_type);
  // V32_NO_ROPE_RAW is identified by its 512-byte row width alone, so rows cut
  // out of a wider record (stride(1) != 512) are rejected: every gather steps
  // 512 bytes per token. The page stride, stride(0), stays a runtime value.
  const bool is_raw_layout = model_type == ModelType::V32_NO_ROPE_RAW;
  TORCH_CHECK(!is_raw_layout ||
                  (kv.stride(1) == expected_head_bytes && kv.stride(3) == 1),
              "V32_NO_ROPE_RAW kv must hold 512-byte token rows back to back "
              "(stride(1) == 512, stride(3) == 1)");
  TORCH_CHECK(indices.dtype() == torch::kInt32, "indices must be int32");
  auto is_packed_kv_dtype = [](at::ScalarType dtype) {
    return dtype == at::ScalarType::Float8_e4m3fn ||
           dtype == at::ScalarType::Byte || dtype == at::ScalarType::Char;
  };
  TORCH_CHECK(is_packed_kv_dtype(kv.scalar_type()),
              "kv must be float8_e4m3fn, uint8 or int8 packed storage");
  TORCH_CHECK(q.dtype() == torch::kBFloat16,
              "sparse MLA decode requires q dtype bfloat16");
  TORCH_CHECK(bf16_rows_dword_aligned(q),
              "flash_mla_sparse_attn_decode: q rows must start on 4-byte "
              "boundaries");

  CHECK_DEVICE(q);
  CHECK_DEVICE(kv);
  CHECK_DEVICE(indices);
  if (topk_length.has_value()) {
    TORCH_CHECK(topk_length.value().dim() == 1, "topk_length must be 1D [b]");
    TORCH_CHECK(topk_length.value().size(0) == b,
                "topk_length shape must match [b]");
    TORCH_CHECK(topk_length.value().dtype() == torch::kInt32,
                "topk_length must be int32");
    CHECK_DEVICE(topk_length.value());
  }
  if (attn_sink.has_value()) {
    TORCH_CHECK(attn_sink.value().dim() == 1 &&
                    attn_sink.value().size(0) == h_q,
                "attn_sink must have shape [h_q]");
    TORCH_CHECK(attn_sink.value().dtype() == torch::kFloat32,
                "attn_sink must be float32");
    CHECK_DEVICE(attn_sink.value());
  }
  if (!num_splits.has_value() && tile_scheduler_metadata.has_value()) {
    TORCH_CHECK(false, "sparse fp8 decode splitKV scheduler metadata is not "
                       "supported in the no-split XPU implementation yet");
  }
  if (!num_splits.has_value() && scheduler_num_splits.has_value()) {
    TORCH_CHECK(false,
                "sparse fp8 decode dynamic per-batch num_splits is not "
                "supported yet; pass an explicit scalar num_splits instead");
  }
  if (num_splits.has_value()) {
    TORCH_CHECK(*num_splits > 0, "num_splits must be greater than 0");
    TORCH_CHECK(*num_splits <= std::numeric_limits<int>::max(),
                "num_splits is too large");
  }

  int extra_num_blocks = 0;
  int extra_page_block_size = 0;
  int extra_topk = 0;
  bool extra_kv_mxfp4 = false;
  if (extra_kv.has_value()) {
    TORCH_CHECK(extra_indices.has_value(),
                "extra_indices must be provided when extra_kv is provided");
    TORCH_CHECK(
        extra_kv.value().dim() == 4,
        "extra_kv must be 4D [num_blocks, page_block_size, h_kv, head_bytes]");
    const int extra_head_bytes = checked_i32(extra_kv.value().size(3), "extra_head_bytes");
    extra_kv_mxfp4 =
      is_v41_layout && extra_head_bytes == SparseMxfp4Layout::kHeadBytes;
    TORCH_CHECK(extra_kv.value().size(2) == 1 &&
            (extra_head_bytes == expected_head_bytes ||
             extra_kv_mxfp4),
        "extra_kv must have h_kv=1 and either match k_cache head_bytes "
        "(584 for V4, 528 for V4.1, 512 for V32_NO_ROPE_RAW, 656 for V3.2; "
        "extra_kv shares k_cache's layout), or use the 272-byte V4.1 MXFP4 "
        "layout");
    TORCH_CHECK(!is_raw_layout ||
                    (extra_kv.value().stride(1) == expected_head_bytes &&
                     extra_kv.value().stride(3) == 1),
                "V32_NO_ROPE_RAW extra_kv must hold 512-byte token rows back "
                "to back (stride(1) == 512, stride(3) == 1)");
    TORCH_CHECK(is_packed_kv_dtype(extra_kv.value().scalar_type()),
                "extra_kv must be float8_e4m3fn, uint8 or int8 packed storage");
    CHECK_DEVICE(extra_kv.value());
    TORCH_CHECK(extra_indices.value().dim() == 3,
                "extra_indices must be 3D [b, s_q, extra_topk]");
    TORCH_CHECK(extra_indices.value().size(0) == b &&
                    extra_indices.value().size(1) == s_q,
                "extra_indices batch/query dims must match q");
    TORCH_CHECK(extra_indices.value().dtype() == torch::kInt32,
                "extra_indices must be int32");
    CHECK_DEVICE(extra_indices.value());
    extra_num_blocks = checked_i32(extra_kv.value().size(0), "extra_num_blocks");
    extra_page_block_size =
        checked_i32(extra_kv.value().size(1), "extra_page_block_size");
    TORCH_CHECK(extra_page_block_size > 0,
                "extra_page_block_size must be greater than 0");
    if (extra_kv_mxfp4) {
      TORCH_CHECK(
        extra_kv.value().stride(1) == SparseMxfp4Layout::kHeadBytes &&
          extra_kv.value().stride(3) == 1,
        "V4.1 MXFP4 extra_kv must use the canonical "
        "[blocks, block_size, 1, 272] wrapper view");
      TORCH_CHECK(
        extra_kv.value().stride(0) >=
          static_cast<int64_t>(extra_page_block_size) *
            SparseMxfp4Layout::kHeadBytes,
        "V4.1 MXFP4 extra_kv block stride is smaller than its page");
    }
    extra_topk = checked_i32(extra_indices.value().size(2), "extra_topk");
  } else {
    TORCH_CHECK(!extra_indices.has_value(), "extra_indices requires extra_kv");
  }
  if (extra_topk_length.has_value()) {
    TORCH_CHECK(extra_kv.has_value(), "extra_topk_length requires extra_kv");
    TORCH_CHECK(extra_topk_length.value().dim() == 1,
                "extra_topk_length must be 1D [b]");
    TORCH_CHECK(extra_topk_length.value().size(0) == b,
                "extra_topk_length shape must match [b]");
    TORCH_CHECK(extra_topk_length.value().dtype() == torch::kInt32,
                "extra_topk_length must be int32");
    CHECK_DEVICE(extra_topk_length.value());
  }


  // The kernels mask invalid keys before scaling: a scale <= 0 would give
  // them weight.
  TORCH_CHECK(std::isfinite(sm_scale) && sm_scale > 0,
              "flash_mla_sparse_attn_decode: sm_scale must be finite and "
              "positive");
  TORCH_CHECK(topk > 0, "flash_mla_sparse_attn_decode: topk must be > 0");
  {
    const auto dev = q.device();
    auto same_dev_opt = [&dev](const std::optional<at::Tensor> &t) {
      return !t.has_value() || t->device() == dev;
    };
    TORCH_CHECK(kv.device() == dev && indices.device() == dev &&
                    same_dev_opt(topk_length) && same_dev_opt(attn_sink) &&
                    same_dev_opt(out) && same_dev_opt(lse_in) &&
                    same_dev_opt(extra_kv) && same_dev_opt(extra_indices) &&
                    same_dev_opt(extra_topk_length),
                "flash_mla_sparse_attn_decode: all tensors must be on the "
                "same device as q");
  }

  const c10::DeviceGuard device_guard(q.device());
  auto out_opts = q.options().dtype(torch::kBFloat16);
  at::Tensor out_tensor;
  if (out.has_value()) {
    TORCH_CHECK(out.value().sizes() == torch::IntArrayRef({b, s_q, h_q, d_v}),
                "out must have shape [b, s_q, h_q, d_v]");
    TORCH_CHECK(out.value().dtype() == torch::kBFloat16,
                "out must be bfloat16");
    TORCH_CHECK(bf16_rows_dword_aligned(out.value()),
                "flash_mla_sparse_attn_decode: out rows must start on 4-byte "
                "boundaries");
    CHECK_DEVICE(out.value());
    out_tensor = out.value();
  } else {
    out_tensor = torch::empty({b, s_q, h_q, d_v}, out_opts);
  }
  if (lse_in.has_value()) {
    TORCH_CHECK(lse_in->is_xpu(),
                "flash_mla_sparse_attn_decode: lse must be an XPU tensor");
    TORCH_CHECK(lse_in->dtype() == torch::kFloat,
                "flash_mla_sparse_attn_decode: lse must be float32");
    TORCH_CHECK(lse_in->sizes() == torch::IntArrayRef({b, s_q, h_q}),
                "flash_mla_sparse_attn_decode: lse must have shape [b, s_q, h_q]");
    TORCH_CHECK(lse_in->stride(-1) == 1,
                "flash_mla_sparse_attn_decode: lse head dimension must be contiguous");
    TORCH_CHECK(tensor_strides_non_overlapping(*lse_in),
                "flash_mla_sparse_attn_decode: lse tensor must not have internally overlapping memory");
    CHECK_DEVICE(lse_in.value());
  }
  at::Tensor lse;
  if (lse_in.has_value()) {
    lse = lse_in.value();
  } else if (return_softmax_lse) {
    lse = torch::empty({b, s_q, h_q}, q.options().dtype(torch::kFloat));
  }
  const int gathered_topk = topk + extra_topk;

  auto &queue = at::xpu::getCurrentXPUStream().queue();

  cutlass::KernelHardwareInfo hw_info;
  hw_info.sm_count = query_sm_count(queue);

  constexpr int kPackedAlignmentBytes = sizeof(uint64_t);
  constexpr int kMxfp4AlignmentBytes = 16;
  const bool kv_has_packed_alignment =
      kv.stride(0) % kPackedAlignmentBytes == 0 &&
      (reinterpret_cast<std::uintptr_t>(kv.data_ptr()) &
       (kPackedAlignmentBytes - 1)) == 0;
  const int extra_alignment =
      extra_kv_mxfp4 ? kMxfp4AlignmentBytes : kPackedAlignmentBytes;
  const bool extra_kv_has_packed_alignment =
      !extra_kv.has_value() ||
      (extra_kv.value().stride(0) % extra_alignment == 0 &&
       (reinterpret_cast<std::uintptr_t>(extra_kv.value().data_ptr()) &
        (extra_alignment - 1)) == 0);
  TORCH_CHECK(!extra_kv_mxfp4 || extra_kv_has_packed_alignment,
              "V4.1 MXFP4 extra_kv requires 16-byte aligned cache and "
              "block starts");

  static const bool disable_fused_decode = [] {
    const char *env =
        std::getenv("DEEPKLOX_SPARSE_DECODE_DISABLE_FUSED");
    return env != nullptr && env[0] == '1';
  }();

  static const bool decode_v4_enabled = [] {
    const char *env = std::getenv("DEEPKLOX_SPARSE_DECODE_V4");
    return env == nullptr || env[0] != '0';
  }();
  const int64_t total_q_rows = static_cast<int64_t>(b) * s_q;
  const int64_t total_kv_rows =
      static_cast<int64_t>(num_blocks) * page_block_size;
  const int64_t total_extra_kv_rows =
      extra_kv.has_value()
          ? static_cast<int64_t>(extra_num_blocks) * extra_page_block_size
          : 0;
  const bool decode_v4_hq_ok =
      h_q == 16 || h_q == 32 || (h_q >= 64 && h_q % 64 == 0);
  const int expected_extra_head_bytes =
      extra_kv_mxfp4 ? SparseMxfp4Layout::kHeadBytes : expected_head_bytes;
  if (!disable_fused_decode && decode_v4_enabled && sparse_mla_v4_enabled() &&
      !num_splits.has_value() &&
      (is_v41_layout || is_raw_layout || is_v32_layout) && decode_v4_hq_ok &&
      (d_qk == 512 || d_qk == 576) && d_v == 512 &&
      page_block_shift_or_negative(page_block_size) >= 0 && total_q_rows > 0 &&
      total_q_rows <= std::numeric_limits<int>::max() &&
      total_kv_rows <= std::numeric_limits<int>::max() &&
      total_extra_kv_rows <= std::numeric_limits<int>::max() &&
      q.is_contiguous() &&
      out_tensor.is_contiguous() && kv.stride(1) == expected_head_bytes &&
      kv.stride(3) == 1 && indices.stride(2) == 1 &&
      (s_q == 1 || b == 1 || indices.stride(0) == s_q * indices.stride(1)) &&
      (!lse.defined() || lse.is_contiguous()) &&
      (!topk_length.has_value() || topk_length->is_contiguous()) &&
      (!extra_topk_length.has_value() || extra_topk_length->is_contiguous()) &&
      (!extra_kv.has_value() ||
       (extra_kv->stride(1) == expected_extra_head_bytes &&
        extra_kv->stride(3) == 1 && extra_indices->stride(2) == 1 &&
        (s_q == 1 || b == 1 ||
         extra_indices->stride(0) == s_q * extra_indices->stride(1))))) {
    const int64_t idx_row_stride =
        s_q == 1 ? indices.stride(0) : indices.stride(1);
    const int64_t extra_idx_row_stride =
        extra_indices.has_value()
            ? (s_q == 1 ? extra_indices->stride(0) : extra_indices->stride(1))
            : 0;
    const int s_q_flat = static_cast<int>(total_q_rows);
    XPUSparseAttnFwdParams v4p{
        SparseAttnFwdParams{
            s_q_flat,
            static_cast<int>(total_kv_rows),
            h_q,
            h_kv,
            d_qk,
            d_v,
            topk,
            sm_scale,
            sm_scale * LOG_2_E,
            (cutlass::bfloat16_t *)q.data_ptr(),
            (cutlass::bfloat16_t *)kv.data_ptr(),
            (int *)indices.data_ptr(),
            get_optional_tensor_ptr<float>(attn_sink),
            get_optional_tensor_ptr<int>(topk_length),
            h_q * d_qk,
            d_qk,
            expected_head_bytes,
            expected_head_bytes,
            int64_stride_to_int(idx_row_stride),
            topk,
            nullptr,
            nullptr,
            0,
            0,
            0,
            (cutlass::bfloat16_t *)out_tensor.data_ptr(),
            nullptr,
            lse.defined() ? reinterpret_cast<float *>(lse.data_ptr()) : nullptr,
            true,
            hw_info.sm_count,
            0,
            0},
        queue};
    v4p.length_rows = s_q;
    v4p.fused_prefill = true;
    v4p.fused_persistent = false;
    v4p.kv_fp8 = is_raw_layout || is_v32_layout;
    v4p.kv_v41 = is_v41_layout;
    v4p.page_block_size = page_block_size;
    v4p.page_block_shift = page_block_shift_or_negative(page_block_size);
    v4p.stride_kv_block = kv.stride(0);
    if (extra_kv.has_value()) {
      v4p.extra_kv = reinterpret_cast<const uint8_t *>(extra_kv->data_ptr());
      v4p.extra_indices = static_cast<const int *>(extra_indices->data_ptr());
      v4p.extra_topk_length = get_optional_tensor_ptr<int>(extra_topk_length);
      v4p.extra_topk = extra_topk;
      v4p.extra_s_kv = static_cast<int>(total_extra_kv_rows);
      v4p.extra_page_block_size = extra_page_block_size;
      v4p.extra_page_block_shift =
          page_block_shift_or_negative(extra_page_block_size);
      v4p.stride_extra_kv_block = extra_kv->stride(0);
      v4p.stride_extra_indices_s_q = extra_idx_row_stride;
      v4p.extra_kv_mxfp4 = extra_kv_mxfp4;
    }
    if (mla_v4e::sparse_mla_v4e_supports(v4p, /*is_prefill=*/false)) {
      mla_v4e::sparse_mla_v4e_launch(v4p, out_opts, /*is_prefill=*/false);
      if (return_softmax_lse || lse_in.has_value()) {
        return {out_tensor, std::optional<at::Tensor>(lse)};
      }
      return {out_tensor, std::nullopt};
    }
#if defined(DEEPKLOX_ENABLED_KERNELS_SPARSE_MLA_PREFILL)
    const int64_t decode_v4_min_rows =
        h_q == 16
            ? ((is_cri_variant1(queue) || extra_kv_mxfp4) ? 16 : 128)
            : (h_q < 64 ? 32 : 4);
    if (gathered_topk >= 32 && total_q_rows >= decode_v4_min_rows &&
        (!extra_kv.has_value() || is_v41_layout) &&
        sparse_mla_prefill_v4_supports(v4p)) {
      at::Tensor v4_o_accum, v4_lse_accum;
      const int v4_splits = sparse_mla_prefill_v4_num_splits(v4p);
      if (v4_splits > 1) {
        v4_o_accum = torch::empty({v4_splits, s_q_flat, h_q, d_v}, out_opts);
        v4_lse_accum = torch::empty(
            {v4_splits, s_q_flat, h_q}, q.options().dtype(torch::kFloat));
        v4p.num_kv_splits = v4_splits;
        v4p.o_accum =
            static_cast<cutlass::bfloat16_t *>(v4_o_accum.data_ptr());
        v4p.lse_accum = static_cast<float *>(v4_lse_accum.data_ptr());
        v4p.max_logits_accum = nullptr;
        v4p.stride_o_accum_split = int64_stride_to_int(v4_o_accum.stride(0));
        v4p.stride_o_accum_s_q = int64_stride_to_int(v4_o_accum.stride(1));
        v4p.stride_o_accum_h_q = int64_stride_to_int(v4_o_accum.stride(2));
        v4p.stride_lse_accum_split =
            int64_stride_to_int(v4_lse_accum.stride(0));
        v4p.stride_lse_accum_s_q = int64_stride_to_int(v4_lse_accum.stride(1));
      }
      sparse_mla_prefill_v4_launch(v4p);
      if (return_softmax_lse || lse_in.has_value()) {
        return {out_tensor, std::optional<at::Tensor>(lse)};
      }
      return {out_tensor, std::nullopt};
    }
#endif
  }

  const int decode_topk_tiles = sparse_mla_decode_topk_tiles(topk, extra_topk);
  const int fused_decode_b_h = sparse_mla_fused_decode_select_b_h(
      h_q, static_cast<int64_t>(b) * s_q, decode_topk_tiles,
      hw_info.sm_count);
  const int effective_num_splits =
      num_splits.has_value()
          ? static_cast<int>(*num_splits)
          : sparse_mla_num_splits_heuristic(hw_info.sm_count, b, s_q, h_q,
                                            fused_decode_b_h,
                                            decode_topk_tiles);
  // `effective_num_splits` may come from either an explicit user request or
  // the automatic heuristic. Keep those cases distinct in the v1 dispatch:
  // unsupported explicit SplitKV is an error, while automatic SplitKV may
  // safely fall back to the non-fused path.
  const bool splitkv_selected = effective_num_splits > 1;

  // Treat the env override as a master kill switch for XE3 fused decode
  // routes. That includes both the direct fused kernel and the SplitKV path,
  // both of which depend on the compact fused scratch layout.
  const bool allow_fused_decode_paths = !disable_fused_decode;
  const bool explicit_splitkv_requested =
      num_splits.has_value() && splitkv_selected;
  const bool automatic_splitkv_selected =
      !num_splits.has_value() && splitkv_selected;
  const bool fused_kv_layout_compatible =
      kv.stride(1) == expected_head_bytes && kv.stride(3) == 1;
  const bool fused_extra_kv_layout_compatible =
      !extra_kv.has_value() ||
      (extra_kv.value().stride(1) ==
           (extra_kv_mxfp4 ? SparseMxfp4Layout::kHeadBytes
               : expected_head_bytes) &&
       extra_kv.value().stride(3) == 1);
  const bool all_kv_has_packed_alignment =
      kv_has_packed_alignment && extra_kv_has_packed_alignment;
  const bool fused_q_has_static_head_pitch =
      q.stride(2) == d_qk && q.stride(3) == 1;
  const bool fused_out_has_static_head_pitch =
      out_tensor.stride(2) == d_v && out_tensor.stride(3) == 1;
  const bool splitkv_layout_compatible =
      fused_kv_layout_compatible && fused_extra_kv_layout_compatible &&
      fused_q_has_static_head_pitch;
  const bool splitkv_supported_layout =
      splitkv_layout_compatible && all_kv_has_packed_alignment;
  const bool direct_fused_layout_compatible =
      splitkv_layout_compatible && fused_out_has_static_head_pitch;
  const bool direct_fused_supported_layout =
      direct_fused_layout_compatible && all_kv_has_packed_alignment;
  TORCH_CHECK(!(allow_fused_decode_paths && explicit_splitkv_requested) ||
                  splitkv_supported_layout,
              "explicit SplitKV requires canonical packed KV rows with "
              "packed-aligned block starts, and a contiguous Q head layout");
  if (allow_fused_decode_paths && automatic_splitkv_selected &&
      splitkv_layout_compatible && !all_kv_has_packed_alignment) {
    TORCH_WARN_ONCE(
        "sparse MLA automatically selected SplitKV, but kv or extra_kv does "
        "not satisfy packed alignment; falling back to the non-fused path");
  }
  if (allow_fused_decode_paths && !splitkv_selected &&
      direct_fused_layout_compatible && !all_kv_has_packed_alignment) {
    TORCH_WARN_ONCE(
        "sparse MLA direct fused decode is disabled because kv or extra_kv "
        "does not satisfy packed alignment; falling back to the non-fused "
        "path");
  }
  const bool use_splitkv = allow_fused_decode_paths && splitkv_selected &&
      splitkv_supported_layout;
  const bool run_fused_splitkv = use_splitkv;
  const bool run_fused_decode =
      allow_fused_decode_paths && !use_splitkv &&
      direct_fused_supported_layout;

  static const bool use_persistent_decode = [] {
    const char *env =
        std::getenv("DEEPKLOX_SPARSE_DECODE_PERSISTENT");
    return env != nullptr && env[0] == '1';
  }();
  static const int decode_persistent_waves = [] {
    const char *env =
        std::getenv("DEEPKLOX_SPARSE_DECODE_PERSISTENT_WAVES");
    return env != nullptr ? std::atoi(env) : 4;
  }();
  const int fused_decode_head_blocks =
      (h_q + fused_decode_b_h - 1) / fused_decode_b_h;
  const int64_t fused_decode_logical_wgs =
      static_cast<int64_t>(b) * s_q * fused_decode_head_blocks;
  const int64_t fused_decode_physical_wgs =
      static_cast<int64_t>(hw_info.sm_count) * decode_persistent_waves;
  // Persistent scheduling is opt-in because its loop/scratch reuse trades a
  // small latency regression for much lower workspace and writeback traffic.
  // Below one physical grid, direct launch also avoids idle workers.
  const bool run_persistent_fused_decode =
      run_fused_decode && use_persistent_decode &&
      fused_decode_logical_wgs >= fused_decode_physical_wgs;

  const int64_t gathered_value_bytes_per_token =
      static_cast<int64_t>(d_qk) *
      static_cast<int64_t>(sizeof(cutlass::bfloat16_t));
  const int64_t gathered_bytes_per_token =
      gathered_value_bytes_per_token + static_cast<int64_t>(sizeof(int32_t));

  // Batch-chunk sizing for the L3-resident gather->dense handoff (mirrors the
  // sparse MLA prefill chunk mechanism). In decode the dominant workspace
  // dimension is the batch `b` (s_q is typically 1), so the non-fused launcher
  // loops over batch in steps of `gathered_b_chunk` and sizes the per-chunk
  // gathered workspace to FIT IN L3. This keeps the gather write and the dense
  // read on chip instead of round-tripping the whole-batch gathered_k through
  // DRAM. Tunable via DEEPKLOX_SPARSE_DECODE_CHUNK_MB (in MiB); default 64 MiB.
  int gathered_b_chunk = b;
  if (!use_splitkv && !run_fused_decode) {
    constexpr int64_t DECODE_GATHERED_L3_DEFAULT_MB = 64;
    int64_t decode_chunk_mb = DECODE_GATHERED_L3_DEFAULT_MB;
    if (const char *env = std::getenv("DEEPKLOX_SPARSE_DECODE_CHUNK_MB")) {
      const long v = std::atol(env);
      if (v > 0)
        decode_chunk_mb = static_cast<int64_t>(v);
    }
    const int64_t l3_bytes = decode_chunk_mb * 1024 * 1024;
    const int64_t per_batch_bytes = static_cast<int64_t>(s_q) * gathered_topk *
                                    gathered_bytes_per_token;
    // Largest batch chunk that still fits the L3 budget.
    const int b_chunk_max =
        per_batch_bytes > 0
            ? static_cast<int>(std::max<int64_t>(1, l3_bytes / per_batch_bytes))
            : b;
    // Align the per-launch dense workgroup count to a multiple of the Xe-core
    // count so every launch runs whole waves. The dense grid is
    //   ceil_div(h_q, B_H) * s_q * cur_b * V_SPLIT
    // workgroups and only cur_b varies per chunk, so choose cur_b as a multiple
    // of num_xe_cores / gcd(num_xe_cores, head_tiles * s_q * V_SPLIT). Taking
    // the LARGEST such multiple that still fits L3 maximises per-launch
    // occupancy (a partial tail wave leaves Xe-cores idle -- profiled: an
    // unaligned b_chunk=22 => 88 WG = 2.75 waves, wasting a quarter of the
    // third wave). When b is a multiple of the alignment the remainder tail is
    // also a whole multiple, so every launch (tail included) fills whole waves.
    const int dense_b_h =
        sparse_mla_decode_select_b_h(h_q, d_qk, attn_sink.has_value());
    const int head_tiles = std::max(1, (h_q + dense_b_h - 1) / dense_b_h);
    // The dense kernel grid Y is V_SPLIT (see the decode launch policy).
    const int dense_v_split = FLASH_MLA_DECODE_V_SPLIT;
    const int non_batch_wg = std::max(1, head_tiles * s_q * dense_v_split);
    const int num_xe_cores = std::max(1, hw_info.sm_count);
    const int b_align =
        std::max(1, num_xe_cores / std::gcd(num_xe_cores, non_batch_wg));
    int aligned_b_chunk = (b_chunk_max / b_align) * b_align;
    if (aligned_b_chunk < b_align) {
      // A single aligned chunk already exceeds the L3 budget; fall back to the
      // largest L3-fitting chunk (alignment is best-effort here).
      aligned_b_chunk = b_chunk_max;
    }
    gathered_b_chunk = std::min(aligned_b_chunk, b);
  }

  at::Tensor gathered_k;
  if (run_fused_decode || run_fused_splitkv) {
    const int64_t fused_scratch_slots = run_fused_splitkv
        ? fused_decode_logical_wgs * effective_num_splits
        : (run_persistent_fused_decode
               ? fused_decode_physical_wgs
               : fused_decode_logical_wgs);
    gathered_k = torch::empty(
      {fused_scratch_slots, 1, SPARSE_MLA_DECODE_FUSED_B_TOPK, d_qk},
      out_opts);
    gathered_b_chunk = b;
  } else {
    gathered_k = torch::empty(
        {gathered_b_chunk, s_q, gathered_topk, d_qk}, out_opts);
  }
  at::Tensor gathered_valid_mask;
  if (!run_fused_decode && !run_fused_splitkv) {
    gathered_valid_mask =
        torch::empty({gathered_b_chunk, s_q, gathered_topk},
                     q.options().dtype(torch::kInt32));
  }
  at::Tensor o_accum;
  at::Tensor lse_accum;
  if (use_splitkv) {
    // Empty user-requested splits remain zero/-inf and are ignored by
    // the final reduction.
    o_accum = torch::empty({b, effective_num_splits, s_q, h_q, d_v}, out_opts);
    lse_accum = torch::empty({b, effective_num_splits, s_q, h_q},
                             q.options().dtype(torch::kFloat));
  }

  XPUSparseDecodeAttnFwdParams params(queue);
  params.b = b;
  params.s_q = s_q;
  params.h_q = h_q;
  params.h_kv = h_kv;
  params.d_qk = d_qk;
  params.d_v = d_v;
  params.sm_scale = sm_scale;
  params.sm_scale_div_log2 = sm_scale * LOG_2_E;
  params.num_blocks = num_blocks;
  params.page_block_size = page_block_size;
  params.topk = topk;
  params.page_block_shift = page_block_shift_or_negative(page_block_size);
  params.kv_can_pack = kv_has_packed_alignment;
  params.gathered_topk = gathered_topk;
  params.q = q.data_ptr();
  params.kv = reinterpret_cast<uint8_t *>(kv.data_ptr());
  params.indices = reinterpret_cast<int *>(indices.data_ptr());
  params.topk_length = get_optional_tensor_ptr<int>(topk_length);
  params.attn_sink = get_optional_tensor_ptr<float>(attn_sink);
  params.gathered_k =
      reinterpret_cast<cutlass::bfloat16_t *>(gathered_k.data_ptr());
  params.gathered_valid_mask =
      (run_fused_decode || run_fused_splitkv)
          ? nullptr
          : reinterpret_cast<int *>(gathered_valid_mask.data_ptr());
  params.lse =
      lse.defined() ? reinterpret_cast<float *>(lse.data_ptr()) : nullptr;
  params.out = reinterpret_cast<cutlass::bfloat16_t *>(out_tensor.data_ptr());
  params.extra_num_blocks = extra_num_blocks;
  params.extra_page_block_size = extra_page_block_size;
  params.extra_topk = extra_topk;
  params.extra_page_block_shift =
      extra_kv.has_value() ? page_block_shift_or_negative(extra_page_block_size)
                           : -1;
  params.extra_kv_can_pack =
      extra_kv.has_value() && extra_kv_has_packed_alignment;
  params.extra_kv_mxfp4 = extra_kv_mxfp4;
  params.extra_kv =
      extra_kv.has_value()
          ? reinterpret_cast<uint8_t *>(extra_kv.value().data_ptr())
          : nullptr;
  params.extra_indices =
      extra_indices.has_value()
          ? reinterpret_cast<int *>(extra_indices.value().data_ptr())
          : nullptr;
  params.extra_topk_length = get_optional_tensor_ptr<int>(extra_topk_length);
  params.stride_q_b = int64_stride_to_int(q.stride(0));
  params.stride_q_s_q = int64_stride_to_int(q.stride(1));
  params.stride_q_h_q = int64_stride_to_int(q.stride(2));
  params.stride_kv_block = int64_stride_to_int(kv.stride(0));
  params.stride_kv_row = int64_stride_to_int(kv.stride(1));
  params.stride_kv_head = int64_stride_to_int(kv.stride(2));
  params.stride_indices_b = int64_stride_to_int(indices.stride(0));
  params.stride_indices_s_q = int64_stride_to_int(indices.stride(1));
  params.stride_topk_length_b =
      topk_length.has_value()
          ? int64_stride_to_int(topk_length.value().stride(0))
          : 0;
  params.stride_topk_length_s_q = 0;
  params.stride_gathered_k_b = int64_stride_to_int(gathered_k.stride(0));
  params.stride_gathered_k_s_q = int64_stride_to_int(gathered_k.stride(1));
  params.stride_gathered_k_topk = int64_stride_to_int(gathered_k.stride(2));
  params.stride_gathered_mask_b =
      (run_fused_decode || run_fused_splitkv)
          ? 0
          : int64_stride_to_int(gathered_valid_mask.stride(0));
  params.stride_gathered_mask_s_q =
      (run_fused_decode || run_fused_splitkv)
          ? 0
          : int64_stride_to_int(gathered_valid_mask.stride(1));
  params.gathered_k_b_chunk = gathered_b_chunk;
    params.stride_lse_b =
      lse.defined() ? int64_stride_to_int(lse.stride(0)) : 0;
    params.stride_lse_s_q =
      lse.defined() ? int64_stride_to_int(lse.stride(1)) : 0;
  params.stride_o_b = int64_stride_to_int(out_tensor.stride(0));
  params.stride_o_s_q = int64_stride_to_int(out_tensor.stride(1));
  params.stride_o_h_q = int64_stride_to_int(out_tensor.stride(2));
  params.stride_extra_kv_block =
      extra_kv.has_value() ? int64_stride_to_int(extra_kv.value().stride(0))
                           : 0;
  params.stride_extra_kv_row =
      extra_kv.has_value() ? int64_stride_to_int(extra_kv.value().stride(1))
                           : 0;
  params.stride_extra_kv_head =
      extra_kv.has_value() ? int64_stride_to_int(extra_kv.value().stride(2))
                           : 0;
  params.stride_extra_indices_b =
      extra_indices.has_value()
          ? int64_stride_to_int(extra_indices.value().stride(0))
          : 0;
  params.stride_extra_indices_s_q =
      extra_indices.has_value()
          ? int64_stride_to_int(extra_indices.value().stride(1))
          : 0;
  params.stride_extra_topk_length_b =
      extra_topk_length.has_value()
          ? int64_stride_to_int(extra_topk_length.value().stride(0))
          : 0;
  params.stride_extra_topk_length_s_q = 0;
  params.lse_accum =
      use_splitkv ? reinterpret_cast<float *>(lse_accum.data_ptr()) : nullptr;
  params.o_accum =
      use_splitkv ? reinterpret_cast<cutlass::bfloat16_t *>(o_accum.data_ptr())
                  : nullptr;
  params.stride_lse_accum_b =
      use_splitkv ? int64_stride_to_int(lse_accum.stride(0)) : 0;
  params.stride_lse_accum_split =
      use_splitkv ? int64_stride_to_int(lse_accum.stride(1)) : 0;
  params.stride_lse_accum_s_q =
      use_splitkv ? int64_stride_to_int(lse_accum.stride(2)) : 0;
  params.stride_o_accum_b =
      use_splitkv ? int64_stride_to_int(o_accum.stride(0)) : 0;
  params.stride_o_accum_split =
      use_splitkv ? int64_stride_to_int(o_accum.stride(1)) : 0;
  params.stride_o_accum_s_q =
      use_splitkv ? int64_stride_to_int(o_accum.stride(2)) : 0;
  params.stride_o_accum_h_q =
      use_splitkv ? int64_stride_to_int(o_accum.stride(3)) : 0;
  params.num_kv_splits = use_splitkv ? effective_num_splits : 1;
  params.tile_scheduler_metadata_ptr = nullptr;
  params.num_splits_ptr = nullptr;
  params.num_sm_parts = 0;
  params.num_sm = hw_info.sm_count;
  params.fused_persistent_waves =
      run_persistent_fused_decode ? decode_persistent_waves : 0;
  params.fused_decode = run_fused_decode;
  params.fused_b_h = fused_decode_b_h;

  DISPATCH_BOOLEAN_FLAG(have_topk_length, HAVE_TOPK_LENGTH, [&] {
    switch (model_type) {
    case ModelType::V32:
      if (use_splitkv) {
        launch_sparse_mla_decode_fp8_splitkv_kernel<
            576, HAVE_TOPK_LENGTH, ModelType::V32>(params);
      } else {
        launch_sparse_mla_decode_fp8_fwd_kernel<
            576, HAVE_TOPK_LENGTH, ModelType::V32>(params);
      }
      break;
    case ModelType::V4:
      if (use_splitkv) {
        launch_sparse_mla_decode_fp8_splitkv_kernel<
            512, HAVE_TOPK_LENGTH, ModelType::V4>(params);
      } else {
        launch_sparse_mla_decode_fp8_fwd_kernel<
            512, HAVE_TOPK_LENGTH, ModelType::V4>(params);
      }
      break;
    case ModelType::V41:
      if (use_splitkv) {
        launch_sparse_mla_decode_fp8_splitkv_kernel<
            512, HAVE_TOPK_LENGTH, ModelType::V41>(params);
      } else {
        launch_sparse_mla_decode_fp8_fwd_kernel<
            512, HAVE_TOPK_LENGTH, ModelType::V41>(params);
      }
      break;
    case ModelType::V32_NO_ROPE_RAW:
      if (use_splitkv) {
        launch_sparse_mla_decode_fp8_splitkv_kernel<
            512, HAVE_TOPK_LENGTH, ModelType::V32_NO_ROPE_RAW>(params);
      } else {
        launch_sparse_mla_decode_fp8_fwd_kernel<
            512, HAVE_TOPK_LENGTH, ModelType::V32_NO_ROPE_RAW>(params);
      }
      break;
    }
  });

  if (return_softmax_lse || lse_in.has_value()) {
    return {out_tensor, std::optional<at::Tensor>(lse)};
  }
  return {out_tensor, std::nullopt};
}
#endif

} // namespace FLASH_NAMESPACE
