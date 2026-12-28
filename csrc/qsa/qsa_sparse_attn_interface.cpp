/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// Qwen sparse attention (QSA) -- host dispatch for stage 4
// (qsa_sparse_paged_attention).  Xe3P only.
//
// Mirrors the upstream Triton wrapper's signature.  Three kernels (register-
// resident sub-groups that gather the selected tokens straight from the paged
// cache into DPAS operands; building blocks in xe_3/qsa_attn_common.hpp):
//
//   prefill bf16 : bf16 KV, one pass per row     (xe_3/qsa_prefill_kernel.hpp)
//   prefill fp8  : float8_e4m3fn KV, one pass per row, widened in registers
//   decode       : bf16 or fp8 KV, split-KV across work-groups + merge, for
//                  batches too small to fill the machine row by row
//                                                 (xe_3/qsa_decode_kernel.hpp)
//
// Configurations are those of Qwen3.8-Flash-Next: head_dim 256 and 12 (TP2)
// or 6 (TP4) or 3 (TP8, replicated KV) query heads per KV head.
//
// select_qsa_kernel picks the kernel and the decode partitioning from the
// batch shape (choose_bf16_kernel, choose_fp8_kernel).
// DEEPKLOX_QSA_DECODE=prefill | <global>x<local> overrides that choice for
// either KV dtype (see decode_override).
//
// fp8 caches carry per-tensor host dequant scales: k_scale is folded into the
// softmax scale and v_scale is applied to the output, so no kernel multiplies
// by either per element.
//
// qsa_sparse_paged_attention_blocks takes the indexer's top-k compression
// blocks instead of token ids; the kernels expand them in their index read
// (BlockSelection in xe_3/qsa_attn_common.hpp).  Both prefill kernels walk a
// row of block_topk blocks in ascending block order (xe_3/qsa_sort_blocks.hpp).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>

#include <ATen/DeviceGuard.h>
#include <torch/all.h>

#include "../namespace_config.h"
#include "../utils.h"
#include "qsa.h"
#include "qsa_arch.h"
#include "qsa_fp8.h"
#include "qsa_kernel_traits.h"
#include "qsa_sparse_attn_params.h"

namespace FLASH_NAMESPACE {

namespace {

// exp2-based online softmax: fold log2(e) into the scale once on the host.
constexpr float kLog2e = 1.4426950408889634f;
constexpr int64_t kHeadDim = 256;
constexpr int kTileTokens = kQsaTileTokens;
constexpr int kMaxSplits = kQsaMaxSplits;

enum class QsaKernel { kPrefillBf16, kPrefillFp8, kPrefillMxfp4, kDecode, kDecodeFp8, kDecodeMxfp4 };

struct QsaLaunch {
  QsaKernel kernel;
  int n_splits;     // global partitions (work-groups) per row and KV head
  int local_splits; // partitions inside each work-group (decode)
  bool short_k = false;
  bool single_slice = false;
  bool forced_override = false;
};

// DEEPKLOX_QSA_DECODE overrides the choice: "prefill", or "<global>x<local>"
// for the decode kernel with that partitioning.  It names the bf16 kernels;
// select_qsa_kernel applies the KV dtype.
bool decode_override(QsaLaunch &launch) {
  const char *env = std::getenv("DEEPKLOX_QSA_DECODE");
  if (env == nullptr || env[0] == '\0')
    return false;
  const std::string v(env);
  if (v == "prefill") {
    launch = {QsaKernel::kPrefillBf16, 1, 1};
    return true;
  }
  int global = 0, local = 0;
  bool parsed = false;
  const size_t x = v.find('x');
  if (x != std::string::npos && x > 0 && x + 1 < v.size() &&
      v.find_first_not_of("0123456789") == x &&
      v.find_first_not_of("0123456789", x + 1) == std::string::npos && x <= 4 &&
      v.size() - x - 1 <= 4) {
    global = std::stoi(v.substr(0, x));
    local = std::stoi(v.substr(x + 1));
    parsed = true;
  }
  TORCH_CHECK(
      parsed && global >= 1 && global <= kMaxSplits &&
          (local == 1 || local == 2 || local == 4 || local == 8 || local == 16),
      "DEEPKLOX_QSA_DECODE must be \"prefill\" or \"<global>x<local>\" "
      "with global in [1, ",
      kMaxSplits,
      "] and local in {1, 2, 4, 8, 16}, "
      "got \"",
      v, "\"");
  launch = {QsaKernel::kDecode, global, local};
  return true;
}

// Largest power-of-two local partition count <= want, at most 16 and at most
// the tile count (run_qsa_decode takes 1, 2, 4, 8 or 16).
int local_partitions(int want, int num_tiles) {
  const int cap = std::min(want, num_tiles);
  return cap >= 16 ? 16 : cap >= 8 ? 8 : cap >= 4 ? 4 : cap >= 2 ? 2 : 1;
}

// Sub-groups per (row, KV head, partition) in the decode kernel: 12 heads run
// as two 6-head slices that read the same tiles.
int head_slices(int64_t head_group) { return head_group == 12 ? 2 : 1; }

// Decode sub-groups that run in one wave on Xe3P.
constexpr int64_t kOneWaveSubgroups = 1024;

// Below 32 (row, KV head) pairs the grid alone is far too small to fill the
// machine, so trade redundant Q reads for parallelism: 64 partitions per pair
// below 16 pairs and 32 below 32, halved while the sub-groups (two per
// partition for a 12-head group) would not fit in one wave, as local
// partitions per work-group (combined through SLM) times global splits
// (merged by qsa_merge_splitkv_kernel_t).  When the launch splits globally
// anyway (more than 8 partitions), a 12-head group takes 8-sub-group
// work-groups (4 local partitions) unless that needs more than 8 global splits
// (64 partitions: 8x8).  A one-tile selection takes the prefill kernel.
QsaLaunch split_partitions(int64_t base, int num_tiles, int64_t head_group,
                           QsaKernel decode, QsaKernel prefill) {
  const int slices = head_slices(head_group);
  int want = base < 16 ? 64 : 32;
  while (base * want * slices > kOneWaveSubgroups)
    want /= 2;
  const int parts = std::min({want, num_tiles, kMaxSplits});
  if (parts == 1)
    return {prefill, 1, 1};
  int local = local_partitions(std::min(parts, 8), num_tiles);
  if (slices == 2 && parts > 8 && (parts + 3) / 4 <= 8)
    local = local_partitions(4, num_tiles);
  return {decode, (parts + local - 1) / local, local};
}

// bf16 decode partitioning (measured on Xe3P with the op_bench decode grid,
// q_len 4, 3K-100K contexts, TP1-TP8).  Below 32 (row, KV head) pairs
// split_partitions also splits globally; from 32 pairs one work-group per
// (row, KV head) needs no merge, except at 48 pairs and less, where TP2 takes
// 8 global splits: 8x1 for a sparse selection (no SLM combine, whose barrier
// waits on the slowest local partition) and 2x4 for a dense one:
//   * at 8 pairs split_partitions' 8x8 makes TP2's two slices one full wave
//     (8 * 64 * 2 = 1024 sub-groups); 8x4 is faster when every row is its own
//     request and selects whole compression blocks (block_rows; scattered
//     tokens, and verify rows of one request, which share their pages, keep
//     8x8);
//   * a sparse selection is a random gather over a context far wider than
//     it, fastest with about 256-320 selection readers: 8 partitions per
//     pair up to 48 pairs, then 4, 2 and 1 as the pairs double (80, 160,
//     320).  More resident sub-groups only add DRAM/TLB thrash;
//   * TP1's two interleaved KV heads keep 4 partitions up to 96 pairs;
//   * once the rows alone fill the machine (more than 320), and for a dense
//     selection (it covers at least half of the longest possible context,
//     topk * 2 >= page_table_width * page_size: the rows of a request
//     overlap and the gather is served from cache) above 80 pairs, 16
//     sub-groups per pair keep every Xe-core busy to the last wave; a dense
//     selection of 41-64 pairs takes 8 partitions;
//   * above 1024 rows or 2048 pairs the prefill kernel.
QsaLaunch choose_bf16_kernel(int64_t rows, int64_t num_kv_heads, int num_tiles,
                             int64_t head_group, bool sparse_context,
                             bool deep_sparse, bool block_rows) {
  const int64_t base = rows * num_kv_heads;
  const int slices = head_slices(head_group);
  if (slices == 2 && block_rows && base == 8 && num_tiles >= 64)
    return {QsaKernel::kDecode, 8, 4};
  if (base < 32)
    return split_partitions(base, num_tiles, head_group, QsaKernel::kDecode,
                            QsaKernel::kPrefillBf16);
  if (rows > 1024 || base > 2048)
    return {QsaKernel::kPrefillBf16, 1, 1};
  auto decode = [&](int local) {
    return QsaLaunch{QsaKernel::kDecode, 1, local_partitions(local, num_tiles)};
  };
  if ((!sparse_context && base > 80) || rows > 320)
    return decode(16 / slices);
  if (base <= 48 || (!sparse_context && base <= 64)) {
    if (deep_sparse && slices == 2 && base > 32) {
      QsaLaunch l = decode(8);
      l.single_slice = l.local_splits == 8;
      return l;
    }
    const int parts = std::min(8, num_tiles);
    const int local =
        slices == 2 && sparse_context
            ? 1
            : local_partitions(std::min(parts, 8 / slices), num_tiles);
    return {QsaKernel::kDecode, (parts + local - 1) / local, local};
  }
  if (base <= 80 || (num_kv_heads > 1 && base <= 96))
    return decode(4);
  return decode(base <= 160 ? 2 : 1);
}

// fp8 reads half the bytes per token: the same sparse-gather optimum takes
// twice the readers, about 512 (1x8 at 64 pairs ... 1x1 at 512), and the
// decode kernel stays ahead of the prefill kernel up to 1024 rows and 2048
// pairs.  Above 512 pairs: 1x2 for a sparse TP2-sized batch (12 heads, up to
// 1024 pairs), 1x8 for TP8's 3-head sub-groups, 1x4 otherwise.  TP4/TP8's
// single 6- or 3-head sub-groups over a dense selection take 1x8 from 64
// pairs on.  Below 32 pairs split_partitions also splits globally.
QsaLaunch choose_fp8_kernel(int64_t rows, int64_t num_kv_heads, int num_tiles,
                            int64_t head_group, bool sparse_context) {
  const int64_t base = rows * num_kv_heads;
  if (base < 32)
    return split_partitions(base, num_tiles, head_group, QsaKernel::kDecodeFp8,
                            QsaKernel::kPrefillFp8);
  if (rows > 1024 || base > 2048)
    return {QsaKernel::kPrefillFp8, 1, 1};
  auto decode = [&](int local) {
    return QsaLaunch{QsaKernel::kDecodeFp8, 1,
                     local_partitions(local, num_tiles)};
  };
  if (!sparse_context && head_group <= 6 && base > 64)
    return decode(8);
  if (base <= 512)
    return decode(int(512 / base));
  if (head_group == 3)
    return decode(8);
  return decode(head_group == 12 && sparse_context && base <= 1024 ? 2 : 4);
}

// block_rows: a block selection (qsa_sparse_paged_attention_blocks) with one
// row per request.
QsaLaunch select_qsa_kernel(bool kv_fp8, bool kv_mxfp4, int64_t rows,
                            int64_t num_kv_heads, int64_t head_group,
                            int64_t topk, int64_t max_context, bool block_rows,
                            int64_t num_requests) {
  QsaLaunch launch;
  if (decode_override(launch)) {
    launch.forced_override = true;
    if (kv_mxfp4)
      launch.kernel = launch.kernel == QsaKernel::kDecode
                          ? QsaKernel::kDecodeMxfp4
                          : QsaKernel::kPrefillMxfp4;
    else if (kv_fp8)
      launch.kernel = launch.kernel == QsaKernel::kDecode
                          ? QsaKernel::kDecodeFp8
                          : QsaKernel::kPrefillFp8;
    return launch;
  }
  const int num_tiles =
      std::max(1, int((topk + kTileTokens - 1) / kTileTokens));
  // See choose_bf16_kernel: a selection that can cover at least half of the
  // context is not a sparse random gather.
  const bool sparse_context = 2 * topk < max_context;
  if (kv_mxfp4) {
    // MXFP4 BDPAS kernel targets one full wave (every sub-group slot of every
    // Xe-core in 512-GRF mode).
    const int64_t base = rows * num_kv_heads;
    // Few KV streams (requests x KV heads; MTP verify rows of one request
    // share most blocks): the batch is latency-bound, so take one sub-group
    // per global split (no SLM combine) and about one wave of sub-groups,
    // merged by qsa_merge_splitkv.
    if (head_group == 8 && base >= 2 && base <= 64 &&
        num_requests * num_kv_heads <= 32 && num_tiles >= 32) {
      const int splits = int(std::min<int64_t>(
          32, kOneWaveSubgroups / std::max<int64_t>(base, 32)));
      return {QsaKernel::kDecodeMxfp4, std::min(splits, kMaxSplits), 1};
    }
    if (base < 32)
      return split_partitions(base, num_tiles, head_group,
                              QsaKernel::kDecodeMxfp4,
                              QsaKernel::kPrefillMxfp4);
    if (rows > 1024 || base >= 1024)
      return {QsaKernel::kPrefillMxfp4, 1, 1};
    const int local =
        local_partitions(int(kOneWaveSubgroups / base), num_tiles);
    return {QsaKernel::kDecodeMxfp4, 1, local};
  }
  if (kv_fp8)
    return choose_fp8_kernel(rows, num_kv_heads, num_tiles, head_group,
                             sparse_context);
  const bool deep_sparse = 4 * topk <= max_context;
  QsaLaunch bf16 = choose_bf16_kernel(rows, num_kv_heads, num_tiles, head_group,
                                      sparse_context, deep_sparse, block_rows);
  // TP1's two interleaved KV heads at 65-96 (row, KV head) pairs keep 4 K
  // loads in flight: issuing all 16 first is slower there.
  const int64_t base = rows * num_kv_heads;
  bf16.short_k = bf16.kernel == QsaKernel::kDecode && num_kv_heads > 1 &&
                 base > 64 && base <= 96;
  return bf16;
}

bool aligned16(const at::Tensor &t) {
  return reinterpret_cast<uintptr_t>(t.const_data_ptr()) % 16 == 0;
}

// True if stepping along dim keeps 16-byte alignment.  A size-1 dimension's
// stride never reaches an address, so it is not constrained.
bool stride_aligned16(const at::Tensor &t, int dim) {
  return t.size(dim) <= 1 || (t.stride(dim) * t.element_size()) % 16 == 0;
}

void check_inputs(const at::Tensor &q, const at::Tensor &k_cache,
                  const at::Tensor &v_cache, const at::Tensor &logical_indices,
                  const at::Tensor &block_table, const at::Tensor &token_to_req,
                  bool kv_fp8, bool kv_mxfp4,
                  const std::optional<double> &k_scale,
                  const std::optional<double> &v_scale,
                  const std::optional<at::Tensor> &output_gate = std::nullopt) {
  CHECK_DEVICE(q);
  for (const at::Tensor *t :
       {&k_cache, &v_cache, &logical_indices, &block_table, &token_to_req})
    TORCH_CHECK(t->device() == q.device(),
                "all QSA operands must be on q's device (", q.device(), ")");

  TORCH_CHECK(q.dim() == 3, "q must be [num_rows, num_heads, head_dim]");
  TORCH_CHECK(k_cache.dim() == 4,
              "k_cache must be [num_pages, page_size, num_kv_heads, head_dim]");
  TORCH_CHECK(v_cache.sizes() == k_cache.sizes(),
              "k_cache and v_cache must have identical shapes");
  TORCH_CHECK(logical_indices.dim() == 2,
              "logical_indices must be [num_rows, topk_width]");
  TORCH_CHECK(block_table.dim() == 2,
              "block_table must be [num_requests, page_table_width]");
  TORCH_CHECK(token_to_req.dim() == 1, "token_to_req must be [num_rows]");

  TORCH_CHECK(q.scalar_type() == at::kBFloat16, "q must be bfloat16");
  TORCH_CHECK(kv_fp8 || kv_mxfp4 || k_cache.scalar_type() == at::kBFloat16,
              "k_cache must be bfloat16, float8_e4m3fn, or uint8 (MXFP4)");
  TORCH_CHECK(v_cache.scalar_type() == k_cache.scalar_type(),
              "v_cache must have k_cache's dtype");
  const bool has_scales = k_scale.has_value() || v_scale.has_value();
  TORCH_CHECK(kv_fp8 || !has_scales,
              "k_scale/v_scale apply only to float8_e4m3fn caches");
  TORCH_CHECK(!kv_fp8 || (k_scale.has_value() && v_scale.has_value() &&
                          std::isfinite(*k_scale) && *k_scale > 0.0 &&
                          std::isfinite(*v_scale) && *v_scale > 0.0),
              "float8_e4m3fn caches require finite positive k_scale and "
              "v_scale");
  TORCH_CHECK(logical_indices.scalar_type() == at::kInt,
              "logical_indices must be int32");
  TORCH_CHECK(block_table.scalar_type() == at::kInt,
              "block_table must be int32");
  TORCH_CHECK(token_to_req.scalar_type() == at::kInt,
              "token_to_req must be int32");

  const int64_t rows = q.size(0);
  const int64_t num_heads = q.size(1);
  const int64_t num_kv_heads = k_cache.size(2);
  TORCH_CHECK(q.size(2) == kHeadDim, "QSA supports head_dim == 256 only, got ",
              q.size(2));
  TORCH_CHECK(num_kv_heads > 0 && (num_heads == 12 * num_kv_heads ||
                                   num_heads == 8 * num_kv_heads ||
                                   num_heads == 6 * num_kv_heads ||
                                   num_heads == 4 * num_kv_heads ||
                                   num_heads == 3 * num_kv_heads),
              "QSA supports 12, 8, 6, 4 or 3 query heads per KV head, got ",
              num_heads, " / ", num_kv_heads);
  TORCH_CHECK(k_cache.size(3) == (kv_mxfp4 ? 144 : kHeadDim),
              "k_cache head_dim mismatch");
  TORCH_CHECK(num_kv_heads > 0 && num_heads % num_kv_heads == 0, "num_heads (",
              num_heads, ") must be a multiple of num_kv_heads (", num_kv_heads,
              ")");
  TORCH_CHECK(logical_indices.size(0) == rows,
              "logical_indices num_rows mismatch");
  TORCH_CHECK(token_to_req.size(0) == rows, "token_to_req num_rows mismatch");
  TORCH_CHECK(k_cache.size(1) > 0, "page_size must be positive");
  TORCH_CHECK(k_cache.size(1) <= std::numeric_limits<int32_t>::max(),
              "page_size must fit positive int32");

  if (output_gate.has_value() && output_gate.value().defined()) {
    const auto &g = output_gate.value();
    TORCH_CHECK(g.device() == q.device(), "output_gate must be on q's device (",
                q.device(), ")");
    TORCH_CHECK(g.dim() == 3,
                "output_gate must be [num_rows, num_heads, head_dim]");
    TORCH_CHECK(g.sizes() == q.sizes(), "output_gate must match q's shape");
    TORCH_CHECK(g.scalar_type() == at::kBFloat16,
                "output_gate must be bfloat16");
    TORCH_CHECK(g.stride(2) == 1, "output_gate must be contiguous in head_dim");
    TORCH_CHECK(aligned16(g) && stride_aligned16(g, 0) &&
                    stride_aligned16(g, 1),
                "output_gate rows must be 16-byte aligned");
  }

  // The innermost dimension of every operand is read as unit-stride; a
  // single-row tensor is always is_contiguous(), so check the strides that are
  // actually load-bearing instead.
  TORCH_CHECK(q.stride(2) == 1, "q must be contiguous in head_dim");
  TORCH_CHECK(k_cache.stride(3) == 1 && v_cache.stride(3) == 1,
              "kv caches must be contiguous in head_dim");
  TORCH_CHECK(k_cache.strides() == v_cache.strides(),
              "k_cache and v_cache must have identical strides");
  TORCH_CHECK(logical_indices.stride(1) == 1,
              "logical_indices must be contiguous in topk_width");
  TORCH_CHECK(block_table.stride(1) == 1,
              "block_table must be contiguous in page_table_width");
  TORCH_CHECK(token_to_req.stride(0) == 1, "token_to_req must be contiguous");

  // Q rows and K/V rows are read with 16 B sub-group block loads.
  TORCH_CHECK(aligned16(q) && stride_aligned16(q, 0) && stride_aligned16(q, 1),
              "q rows must be 16-byte aligned");
  TORCH_CHECK(aligned16(k_cache) && aligned16(v_cache) &&
                  stride_aligned16(k_cache, 0) &&
                  stride_aligned16(k_cache, 1) && stride_aligned16(k_cache, 2),
              "kv cache rows must be 16-byte aligned");
}

void check_output(const at::Tensor &out, const at::Tensor &q) {
  TORCH_CHECK(out.device() == q.device(), "out must be on q's device (",
              q.device(), ")");
  TORCH_CHECK(out.sizes() == q.sizes(), "out must match q's shape");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16, "out must be bfloat16");
  TORCH_CHECK(out.stride(2) == 1, "out must be contiguous in head_dim");
  // The kernels store 4..16 B vectors along head_dim.
  TORCH_CHECK(aligned16(out) && stride_aligned16(out, 0) &&
                  stride_aligned16(out, 1),
              "out rows must be 16-byte aligned");
}

QsaSparseAttnParams make_params(
    const at::Tensor &q, const at::Tensor &k_cache, const at::Tensor &v_cache,
    const at::Tensor &logical_indices, const at::Tensor &block_table,
    const at::Tensor &token_to_req, const at::Tensor &output,
    const std::optional<at::Tensor> &output_gate, bool round_before_gate,
    float sm_scale_log2, float o_scale) {
  QsaSparseAttnParams p{};
  p.q_ptr = q.const_data_ptr();
  p.k_cache = k_cache.const_data_ptr();
  p.v_cache = v_cache.const_data_ptr();
  p.idx_ptr = logical_indices.const_data_ptr<int32_t>();
  p.bt_ptr = block_table.const_data_ptr<int32_t>();
  p.t2r_ptr = token_to_req.const_data_ptr<int32_t>();
  p.o_ptr = output.data_ptr();

  if (output_gate.has_value() && output_gate.value().defined()) {
    const auto &g = output_gate.value();
    p.g_ptr = g.const_data_ptr();
    p.sg_n = g.stride(0);
    p.sg_h = g.stride(1);
  } else {
    p.g_ptr = nullptr;
    p.sg_n = 0;
    p.sg_h = 0;
  }

  p.sq_n = q.stride(0);
  p.sq_h = q.stride(1);
  p.skv_b = k_cache.stride(0);
  p.skv_p = k_cache.stride(1);
  p.skv_h = k_cache.stride(2);
  p.sidx_r = logical_indices.stride(0);
  p.sbt_r = block_table.stride(0);
  p.so_n = output.stride(0);
  p.so_h = output.stride(1);

  p.sm_scale_log2 = sm_scale_log2;
  p.o_scale = o_scale;

  p.rows = int(q.size(0));
  p.num_heads = int(q.size(1));
  p.num_kv_heads = int(k_cache.size(2));
  p.topk = int(logical_indices.size(1));
  p.num_pages = int(k_cache.size(0));
  p.num_requests = int(block_table.size(0));
  const int64_t page_size = k_cache.size(1);
  p.page_size = int(page_size);
  // Token id -> (page, offset) is a shift and a mask when it can be, and a
  // division otherwise.
  p.page_shift = -1;
  if ((page_size & (page_size - 1)) == 0) {
    int shift = 0;
    while ((int64_t{1} << shift) < page_size)
      ++shift;
    p.page_shift = shift;
  }
  p.page_mask = int(page_size) - 1;
  p.page_table_width = int(block_table.size(1));
  p.n_splits = 1;
  p.local_splits = 1;
  p.round_before_gate = round_before_gate;
  return p;
}

} // namespace

namespace {

// vLLM's selected-block expansion, done in the attention's index read.
struct BlockExpansion {
  const at::Tensor &query_positions;
  const at::Tensor &seq_lens;
  const at::Tensor &slot_mapping;
  int64_t compress_ratio;
  bool blocks_ascending;
};

void check_expansion(const BlockExpansion &e, const at::Tensor &q,
                     const at::Tensor &selected_blocks) {
  for (const at::Tensor *t : {&e.query_positions, &e.seq_lens, &e.slot_mapping})
    TORCH_CHECK(t->device() == q.device(),
                "all QSA operands must be on q's device (", q.device(), ")");
  const int64_t ratio = e.compress_ratio;
  TORCH_CHECK(ratio > 0 && ratio <= 1024 && (ratio & (ratio - 1)) == 0,
              "compress_ratio must be a power of two in [1, 1024], got ",
              ratio);
  TORCH_CHECK(selected_blocks.size(1) * ratio + ratio - 1 <=
                  std::numeric_limits<int32_t>::max(),
              "the expanded selection width must fit int32");
  TORCH_CHECK(e.query_positions.scalar_type() == at::kLong &&
                  e.query_positions.dim() == 1 &&
                  e.query_positions.size(0) == q.size(0) &&
                  e.query_positions.stride(0) == 1,
              "query_positions must be contiguous int64 [num_rows]");
  TORCH_CHECK(e.seq_lens.scalar_type() == at::kInt && e.seq_lens.dim() == 1 &&
                  e.seq_lens.stride(0) == 1,
              "seq_lens must be contiguous int32 [num_seqs]");
  TORCH_CHECK(
      e.slot_mapping.scalar_type() == at::kLong && e.slot_mapping.dim() == 1 &&
          e.slot_mapping.size(0) >= q.size(0) && e.slot_mapping.stride(0) == 1,
      "slot_mapping must be contiguous int64 with at least num_rows "
      "entries");
}

// The bf16-query attention; expansion is null for token-id selections.
at::Tensor run_sparse_attention(
    const at::Tensor &q, const at::Tensor &k_cache, const at::Tensor &v_cache,
    const at::Tensor &logical_indices, const at::Tensor &block_table,
    const at::Tensor &token_to_req, std::optional<double> sm_scale,
    std::optional<at::Tensor> out, std::optional<double> k_scale,
    std::optional<double> v_scale, const std::optional<at::Tensor> &output_gate,
    bool round_before_gate, const BlockExpansion *expansion) {
  TORCH_CHECK(!round_before_gate ||
                  (output_gate.has_value() && output_gate.value().defined()),
              "round_before_gate needs an output_gate");
  const bool kv_fp8 = k_cache.scalar_type() == at::kFloat8_e4m3fn;
  const bool kv_mxfp4 = k_cache.scalar_type() == at::kByte;
  check_inputs(q, k_cache, v_cache, logical_indices, block_table, token_to_req,
               kv_fp8, kv_mxfp4, k_scale, v_scale, output_gate);
  if (expansion != nullptr)
    check_expansion(*expansion, q, logical_indices);

  const double softmax_scale =
      sm_scale.value_or(1.0 / std::sqrt(double(kHeadDim)));
  const double k_scale_value = kv_fp8 ? *k_scale : 1.0;
  const float sm_scale_log2 =
      static_cast<float>(softmax_scale * k_scale_value) * kLog2e;
  const float o_scale = static_cast<float>(kv_fp8 ? *v_scale : 1.0);
  // These are the FP32 coefficients stored in params; zero softmax is valid.
  TORCH_CHECK(!kv_fp8 || (std::isfinite(o_scale) && o_scale > 0.0f &&
                         std::isfinite(sm_scale_log2) &&
                         (softmax_scale == 0.0 || sm_scale_log2 != 0.0f)),
              "float8_e4m3fn effective scales must be finite and must not "
              "underflow FP32");

  // A fresh output is always contiguous (empty_like would copy q's strides).
  at::Tensor output =
      out.has_value() ? out.value() : at::empty(q.sizes(), q.options());
  check_output(output, q);
  if (q.size(0) == 0)
    return output;

  QsaSparseAttnBlockParams block_params{};
  QsaSparseAttnParams &params = block_params;
  params = make_params(q, k_cache, v_cache, logical_indices, block_table,
                       token_to_req, output, output_gate, round_before_gate,
                       sm_scale_log2, o_scale);
  if (expansion != nullptr) {
    const int64_t ratio = expansion->compress_ratio;
    params.blocks = true;
    block_params.qpos_ptr =
        expansion->query_positions.const_data_ptr<int64_t>();
    block_params.seq_len_ptr = expansion->seq_lens.const_data_ptr<int32_t>();
    block_params.slot_ptr = expansion->slot_mapping.const_data_ptr<int64_t>();
    block_params.block_topk = int(logical_indices.size(1));
    block_params.ratio_shift = 0;
    while ((int64_t{1} << block_params.ratio_shift) < ratio)
      ++block_params.ratio_shift;
    block_params.num_seqs = int(expansion->seq_lens.size(0));
    // The expanded width, which also sets the tiling and partitioning.
    params.topk = int(logical_indices.size(1) * ratio + ratio - 1);
  }

  QsaLaunch launch = select_qsa_kernel(
      kv_fp8, kv_mxfp4, params.rows, params.num_kv_heads,
      params.num_heads / params.num_kv_heads, params.topk,
      int64_t(params.page_table_width) * params.page_size,
      expansion != nullptr && params.rows == params.num_requests,
      params.num_requests);
  at::Tensor partial_o, partial_lse;
  params.local_splits = launch.local_splits;
  params.forced_override = launch.forced_override;
  params.short_k = launch.short_k;
  params.single_slice = launch.single_slice;
  // Above 320 rows the grid runs in several waves, where each sub-group
  // keeps all of a tile's K loads in flight.
  params.wide_k = launch.kernel == QsaKernel::kDecode && params.rows > 320;
  const bool decode = launch.kernel == QsaKernel::kDecode ||
                      launch.kernel == QsaKernel::kDecodeFp8 ||
                      launch.kernel == QsaKernel::kDecodeMxfp4;
  if (decode && launch.n_splits > 1) {
    // Per call: the caching allocator keeps reuse ordered on the current
    // stream.
    const auto opts_f32 = q.options().dtype(at::kFloat);
    partial_o = at::empty(
        {launch.n_splits, params.rows, params.num_heads, kHeadDim}, opts_f32);
    partial_lse =
        at::empty({launch.n_splits, params.rows, params.num_heads}, opts_f32);
    params.po_ptr = partial_o.data_ptr<float>();
    params.plse_ptr = partial_lse.data_ptr<float>();
    params.n_splits = launch.n_splits;
  }

  // The prefill kernels (bf16 and fp8 KV) walk a row of block_topk complete
  // blocks in ascending block order (xe_3/qsa_sort_blocks.hpp), from a sorted
  // copy in this scratch: one slice per (KV head, row), since the work-groups
  // of a row's KV heads each sort it and none reads another's slice.  The
  // caching allocator orders the scratch's reuse on the current stream.  Only
  // when there are more rows than sequences: with one row per sequence
  // (decode) the rows share no KV, and the sort costs more than the walk gains.
  const int64_t head_group_num = params.num_heads / params.num_kv_heads;
  const bool bdpas_prefill_active = [&] {
    if (launch.kernel != QsaKernel::kPrefillMxfp4 ||
        (head_group_num != 4 && head_group_num != 8))
      return false;
    static const bool bdpas_en = [] {
      const char *e = std::getenv("DEEPKLOX_QSA_MXFP4_BDPAS");
      return !(e != nullptr && e[0] == '0' && e[1] == '\0');
    }();
    return bdpas_en;
  }();

  at::Tensor sorted_blocks;
  if (expansion != nullptr && !expansion->blocks_ascending && !decode &&
      !bdpas_prefill_active && block_params.block_topk > 1 &&
      block_params.block_topk <= kQsaSortMaxBlocks &&
      params.rows > block_params.num_seqs) {
    sorted_blocks =
        at::empty({params.num_kv_heads, params.rows, block_params.block_topk},
                  logical_indices.options());
    block_params.sorted_ptr = sorted_blocks.data_ptr<int32_t>();
  }
  DISPATCH_QSA_HEAD_GROUP_NUM(head_group_num, HEAD_GROUP_NUM, [&] {
    if constexpr (HEAD_GROUP_NUM == 3 || HEAD_GROUP_NUM == 4 ||
                  HEAD_GROUP_NUM == 6 || HEAD_GROUP_NUM == 8 ||
                  HEAD_GROUP_NUM == 12) {
      using Traits = QsaSparseAttnTraits<kHeadDim, HEAD_GROUP_NUM>;
      switch (launch.kernel) {
      case QsaKernel::kPrefillBf16:
        run_qsa_prefill_bf16<Traits>(params);
        break;
      case QsaKernel::kPrefillFp8:
        run_qsa_prefill_fp8<Traits>(params);
        break;
      case QsaKernel::kPrefillMxfp4:
        run_qsa_prefill_mxfp4<Traits>(params);
        break;
      case QsaKernel::kDecode:
        run_qsa_decode<Traits>(params);
        break;
      case QsaKernel::kDecodeFp8:
        run_qsa_decode_fp8<Traits>(params);
        break;
      case QsaKernel::kDecodeMxfp4:
        run_qsa_decode_mxfp4<Traits>(params);
        break;
      }
    }
  });
  return output;
}

} // namespace

at::Tensor qsa_sparse_paged_attention(
    const at::Tensor &q, const at::Tensor &k_cache, const at::Tensor &v_cache,
    const at::Tensor &logical_indices, const at::Tensor &block_table,
    const at::Tensor &token_to_req, std::optional<double> sm_scale,
    std::optional<at::Tensor> out, std::optional<double> k_scale,
    std::optional<double> v_scale, std::optional<double> q_scale,
    const std::optional<at::Tensor> &output_gate, bool round_before_gate) {
  // The arch check, the allocations and the kernel queue all follow the
  // current device, so make it q's before any of them.
  CHECK_DEVICE(q);
  const at::DeviceGuard guard(q.device());
  qsa_check_device_arch("qsa_sparse_paged_attention");
  if (q.scalar_type() == at::kFloat8_e4m3fn) {
    TORCH_CHECK(!output_gate.has_value() || !output_gate.value().defined(),
                "output_gate is not currently supported with float8 queries");
    TORCH_CHECK(!round_before_gate, "round_before_gate needs an output_gate, "
                                    "which float8 queries do not support");
    return qsa_full_fp8_paged_attention(q, k_cache, v_cache, logical_indices,
                                        block_table, token_to_req, sm_scale,
                                        out, q_scale, k_scale, v_scale);
  }
  TORCH_CHECK(!q_scale, "q_scale applies only to float8_e4m3fn queries");
  return run_sparse_attention(q, k_cache, v_cache, logical_indices, block_table,
                              token_to_req, sm_scale, out, k_scale, v_scale,
                              output_gate, round_before_gate, nullptr);
}

at::Tensor qsa_sparse_paged_attention_blocks(
    const at::Tensor &q, const at::Tensor &k_cache, const at::Tensor &v_cache,
    const at::Tensor &selected_blocks, const at::Tensor &query_positions,
    const at::Tensor &seq_lens, const at::Tensor &slot_mapping,
    int64_t compress_ratio, const at::Tensor &block_table,
    const at::Tensor &token_to_req, std::optional<double> sm_scale,
    std::optional<at::Tensor> out, std::optional<double> k_scale,
    std::optional<double> v_scale, const std::optional<at::Tensor> &output_gate,
    bool round_before_gate, bool blocks_ascending) {
  CHECK_DEVICE(q);
  const at::DeviceGuard guard(q.device());
  qsa_check_device_arch("qsa_sparse_paged_attention_blocks");
  TORCH_CHECK(q.scalar_type() == at::kBFloat16, "q must be bfloat16");
  const BlockExpansion expansion{query_positions, seq_lens, slot_mapping,
                                 compress_ratio, blocks_ascending};
  return run_sparse_attention(q, k_cache, v_cache, selected_blocks, block_table,
                              token_to_req, sm_scale, out, k_scale, v_scale,
                              output_gate, round_before_gate, &expansion);
}

} // namespace FLASH_NAMESPACE
