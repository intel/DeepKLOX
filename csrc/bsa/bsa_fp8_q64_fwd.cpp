/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * BSA (Block-Sparse Attention, FP8 E4M3) bridge for DeepKloX, ported from
 * cutlass-bsa examples/06_bmg_flash_attention-bsa (kernel work at
 * applications/flash_attention_v2/{kernel,collective}, snapshot 2026-09-29).
 *
 * BF16 HND/NHD [B=1,H,S,D=128] in, BF16 out (same layout), non-causal MHA.
 * The preprocess uses 64-token Q/KV route blocks and emits per-query-block
 * (sparse_counts, sparse_indices) metadata. Q/K/V are quantized internally to
 * FP8 E4M3 with Sage Q-row/centered-K16/V-channel scales.
 **************************************************************************************************/
#include <torch/extension.h>
#include <ATen/ops/bmm.h>
#include <ATen/ops/matmul.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/xpu/XPUFunctions.h>  // c10::xpu::device_synchronize
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <limits>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <algorithm>
#include <array>
#include <vector>
#include <cmath>

// Mirror the original BSA example's instantiation set: cutlass core + the
// vendored kernel/mainloop/scheduler headers (which pull the pinned epilogue
// and bsa_fusion off the submodule include roots).
#include "cutlass/cutlass.h"
#include "cutlass/device_kernel.h"
#include "cutlass/kernel_hardware_info.h"
#include "cutlass/util/packed_stride.hpp"
#include "cute/algorithm/gemm.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cute/tensor.hpp"
#include "cute/util/compat/launch.hpp"

#include "../namespace_config.h"
#include "../utils.h"
#include "../sycl_launch.h"
#include "bsa_device.hpp"  // shared quantize/pad + launch helpers
#include "bsa_sage_quant.hpp"
#include "bsa_sage_kv_quant.hpp"
#include "bsa_metadata_validate.hpp"
#include "bsa_route_expand.hpp"
#include "bsa_routing_select.hpp"  // wide-route top-k selection (XPU topk fault)
#include "bsa_routing_topk.hpp"

#include "bsa/xe_3/xe_bsa_fwd_kernel.hpp"

namespace FLASH_NAMESPACE {

class Bsa64MetadataValidationKernel;
class Bsa64MaskOrderKeysKernel;
template <bool EarlyRescale, int DisableKVPrefetch, bool TileValid>
class Bsa64MergeKVPartitionsKernel;
class Bsa64PartitionOffsetsKernel;
class Bsa64ShortTilesRemapKernel;

namespace {

using namespace cute;
using bsa::kHeadDim;
constexpr int kBlockSize = 64;  // FP8 compute tile and storage alignment
constexpr int kComputeBlockSize = 64;
constexpr int kDefaultRouteBlockSize = 64;
using bsa::kE4M3Max;

struct MaskOrderKeys {
  int const *indices;
  int const *counts;
  int64_t *keys;
  int rows;
  int width;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<16>,
        DEEPKLOX_GRF_PROP(128)};
  }

  void operator()(sycl::nd_item<1> item) const {
    int const row = int(item.get_global_id(0));
    if (row >= rows)
      return;
    uint32_t hash = uint32_t(counts[row]) ^ 2166136261u;
    // A prefix fingerprint groups repeated masks without comparing or
    // modifying their full lists. Collisions affect locality only.
    for (int i = 0; i < sycl::min(counts[row], 8); ++i) {
      hash = (hash ^ uint32_t(indices[int64_t(row) * width + i])) * 16777619u;
    }
    keys[row] = hash;
    if (counts[row] > 0) {
      keys[row] |= int64_t(indices[int64_t(row) * width + counts[row] / 2])
                   << 32;
    }
  }
};

// ---------------------------------------------------------------------------
// Validation helpers (mirror sageattn_v3_hybrid's contract).
// ---------------------------------------------------------------------------
bool validate_bsa(const at::Tensor& tensor, bool nhd) {
  if (!tensor.defined() || !tensor.device().is_xpu() ||
      tensor.scalar_type() != at::kBFloat16 || tensor.dim() != 4 ||
      tensor.stride(3) != 1) {
    return false;
  }
  int const row_dim = nhd ? 1 : 2;
  int const head_dim = nhd ? 2 : 1;
  return tensor.stride(row_dim) <= std::numeric_limits<int>::max() &&
         tensor.stride(head_dim) <= std::numeric_limits<int>::max();
}

std::pair<int, int> bsa_heads_sequence(const at::Tensor& tensor, bool nhd) {
  return nhd ? std::pair<int, int>{int(tensor.size(2)), int(tensor.size(1))}
             : std::pair<int, int>{int(tensor.size(1)), int(tensor.size(2))};
}

bsa::BsaSourceStrides bsa_source_strides(const at::Tensor& tensor,
                                              bool nhd) {
  return bsa::BsaSourceStrides{
      int(nhd ? tensor.stride(1) : tensor.stride(2)), int(tensor.stride(3)),
      int(nhd ? tensor.stride(2) : tensor.stride(1))};
}

// ---------------------------------------------------------------------------
// Sparsity / scale knobs. sparsity = fraction of 128-token K route blocks to
// DROP in [0,1). Same semantics as the hybrid router so one sparsity value
// means the same thing on both backends.
// ---------------------------------------------------------------------------
double bsa_sparsity(double requested) {
  TORCH_CHECK(!std::isnan(requested) && std::isfinite(requested) &&
                  requested >= 0.0 && requested < 1.0,
              "bsa64_attention: sparsity must be a finite number in [0, 1), got ",
              requested);
  return requested;
}

void check_fp8_route_block_size(int route_block_size) {
  TORCH_CHECK(route_block_size == 64 || route_block_size == 256,
              "bsa64_attention: block_size must be 64 or 256, got ",
              route_block_size);
}

// Per-tensor power-of-two quantization scale: store value / 2^e as E4M3 with
// e = ceil(log2(amax / 448)) so the tensor max maps to <= 448 exactly, and
// hand the kernel dequant scale 2^e. Returns {exponent, dequant}.
std::pair<int, float> bsa_scale_exp(const at::Tensor& tensor) {
  float const amax = tensor.abs().amax().item<float>();
  int exponent = 0;
  if (amax > 0.0f && std::isfinite(amax)) {
    exponent = int(std::ceil(std::log2(double(amax) / double(kE4M3Max))));
  }
  exponent = std::max(-126, std::min(126, exponent));
  return {exponent, std::exp2(float(exponent))};
}

// ---------------------------------------------------------------------------
// Router: pooled-Q/pooled-K at 64 tokens -> block scores -> top-k -> int32
// metadata. Radix emits ascending IDs directly; the static ATen path sorts them.
// Ported structure from
// csrc/sageattn/v3_hybrid/sageattn_v3_hybrid_fwd.cpp::build_sparse_routing.
// ---------------------------------------------------------------------------
struct BsaRouting {
  at::Tensor indices;  // [heads * q_blocks, max_blocks] int32, ascending
  at::Tensor counts;   // [heads * q_blocks] int32 (uniform top-k)
  at::Tensor runs;     // [heads * q_blocks, 3] int32 two-run encoding (-1 = list)
  int q_blocks = 0;    // == ceil(Sq / 64), the metadata row count per head
  int kv_blocks = 0;   // == ceil(Skv / 64), the route-block space
  int max_blocks = 0;  // row capacity == counts value
  bool full = false;   // every route block selected (dense-equivalent visit)
  // Optional [1 or heads, ceil(Skv/64)] int32 valid keys per 64-key tile
  // (cuDNN block_sizes); undefined keeps the plain Skv tail mask.
  at::Tensor tile_valid;
  // Leading tiles that are full in every tile_valid row. KV partitions that
  // end at or before it run the default kernel (no per-tile valid check).
  int full_tiles = 0;
};

// Lower bound of every KV-partition edge in each ascending metadata row:
// offsets[row * edges + e] = first index with block >= edge_blocks[e].
constexpr int kBsa64MaxPartitionEdges = 66;
struct Bsa64PartitionOffsets {
  int const *indices;
  int const *counts;
  int *offsets;
  int64_t total;
  int edges;
  int max_blocks;
  int edge_blocks[kBsa64MaxPartitionEdges];
  void operator()(sycl::nd_item<1> item) const {
    int64_t const index = item.get_global_id(0);
    if (index >= total)
      return;
    int64_t const row = index / edges;
    int const block = edge_blocks[index % edges];
    int const *list = indices + row * max_blocks;
    int first = 0, last = counts[row];
    while (first < last) {
      int const middle = first + (last - first) / 2;
      if (list[middle] < block)
        first = middle + 1;
      else
        last = middle;
    }
    offsets[index] = first;
  }
};

void bsa64_partition_offsets(sycl::queue &queue, int const *indices,
                             int const *counts, int *offsets, int64_t rows,
                             int max_blocks,
                             std::vector<int> const &edge_blocks) {
  int const edges = int(edge_blocks.size());
  TORCH_CHECK(edges >= 2 && edges <= kBsa64MaxPartitionEdges,
              "bsa64: unsupported KV partition count");
  Bsa64PartitionOffsets op{indices, counts, offsets, rows * edges, edges,
                           max_blocks, {}};
  for (int e = 0; e < edges; ++e)
    op.edge_blocks[e] = edge_blocks[e];
  deepklox::nd_launch_1d<Bsa64PartitionOffsetsKernel>(
      queue, size_t(rows * edges), op);
}

bool bsa64_short_tiles_enabled() {
  char const* e = std::getenv("DEEPKLOX_BSA64_DEBUG_SHORT_TILES_LAST");
  return e == nullptr || std::strcmp(e, "1") == 0;
}

// Legacy CPU runs for native per-tensor attention consumers only. Sage's
// independent device encoding is controlled by its optimize_runs argument.
// Default off; callers opt in through the optimize_runs parameter.
// Two-run encoding of an ascending index row (ported verbatim from
// cutlass-bsa example 06_bmg_flash_attention-bsa64/06_xe_fmha_sparse_metadata.hpp):
// {first, split, second_start} when the row is <=2 contiguous runs, else
// {-1, 0, 0} so the kernel keeps the generic index-list traversal.
std::array<int, 3> encode_two_runs(int const* indices, int count) {
  int split = count;
  int second_start = 0;
  for (int slot = 1; slot < count; ++slot) {
    if (indices[slot] != indices[slot - 1] + 1) {
      if (split != count) return {-1, 0, 0};
      split = slot;
      second_start = indices[slot];
    }
  }
  return {indices[0], split, second_start};
}

class Bsa64EncodeRunsKernel;
class Bsa64GateRunsKernel;

// Each row is {first, split, second}; a negative split encodes stride -split.
// The strided form is consumed by the 64-token FP8 mainloop only.
at::Tensor encode_routing_runs_device(BsaRouting& routing, sycl::queue& queue) {
  TORCH_CHECK(queue.has_property<sycl::property::queue::in_order>(),
              "bsa64 run encoding requires an in-order XPU queue");
  int const rows = int(routing.counts.numel());
  int const capacity = routing.max_blocks;
  auto runs = at::empty({rows, 3}, routing.counts.options());
  auto invalid = at::zeros({1}, routing.counts.options());
  int const* counts = routing.counts.data_ptr<int>();
  int const* indices = routing.indices.data_ptr<int>();
  int* result = runs.data_ptr<int>();
  int* bad = invalid.data_ptr<int>();
  struct Kernel {
    int const* counts;
    int const* indices;
    int capacity;
    int* result;
    int* bad;

    void operator()(sycl::nd_item<1> item) const {
          int const row = int(item.get_group(0));
          int const lane = int(item.get_local_id(0));
          int const count = counts[row];
          int gaps = 0, split = 0, stride_errors = 0;
          size_t const row_offset = size_t(row) * capacity;
          int const step = count > 1 && count <= capacity
              ? indices[row_offset + 1] - indices[row_offset] : 1;
          if (count > 0 && count <= capacity) {
            for (int slot = lane + 1; slot < count; slot += 32) {
              size_t const offset = size_t(row) * capacity + slot;
              int const delta = indices[offset] - indices[offset - 1];
              if (delta != 1) {
                ++gaps;
                split = slot;
              }
              stride_errors += delta != step;
            }
          }
          gaps = sycl::reduce_over_group(
              item.get_group(), gaps, sycl::plus<int>{});
          split = sycl::reduce_over_group(
              item.get_group(), split, sycl::maximum<int>{});
          stride_errors = sycl::reduce_over_group(
              item.get_group(), stride_errors, sycl::plus<int>{});
          if (lane == 0) {
            bool const strided = step > 1 && stride_errors == 0;
            bool const encodable = count > 0 && count <= capacity &&
                                   (gaps <= 1 || strided);
            if (!encodable) {
              sycl::atomic_ref<int, sycl::memory_order::relaxed,
                               sycl::memory_scope::device> atom(*bad);
              atom.store(1);
            }
            // size_t(row) * 3: `row * 3` is an int multiplication used as an
            // array index, i.e. widened implicitly after the product
            // (bugprone-implicit-widening-of-multiplication-result).
            size_t const row_base = size_t(row) * 3;
            result[row_base] = encodable ? indices[size_t(row) * capacity] : -1;
            // Negative split encodes a single arithmetic progression.
            result[row_base + 1] = strided ? -step : (gaps == 0 ? count : split);
            result[row_base + 2] = encodable && !strided && gaps == 1
                ? indices[size_t(row) * capacity + split] : 0;
          }
    }
  };
  deepklox::nd_launch<Bsa64EncodeRunsKernel>(
      queue, sycl::nd_range<1>(size_t(rows) * 32, 32),
      Kernel{counts, indices, capacity, result, bad});
  // Preserve the existing all-encodable gate: never mix the two traversals.
  struct GateKernel {
    int* result;
    int* bad;
    int rows;
    void operator()(sycl::nd_item<1> item) const {
        if (item.get_global_id(0) >= size_t(rows)) return;
        sycl::id<1> const id = item.get_global_id();
        if (*bad) result[id[0] * 3] = -1;
    }
  };
  deepklox::nd_launch_1d<Bsa64GateRunsKernel>(
      queue, size_t(rows), GateKernel{result, bad, rows});
  routing.runs = runs;
  return runs;
}

// Encode {first,split,second} per row.
void finalize_routing_runs(BsaRouting& routing, int rows, int capacity) {
  at::Tensor counts_cpu = routing.counts.to(at::kCPU);
  at::Tensor idx_cpu = routing.indices.to(at::kCPU);
  int const* counts_p = counts_cpu.data_ptr<int>();
  int const* idx_p = idx_cpu.data_ptr<int>();
  std::vector<int> runs(size_t(rows) * 3);
  for (int row = 0; row < rows; ++row) {
    auto const run = encode_two_runs(idx_p + size_t(row) * capacity,
                                     counts_p[row]);
    runs[size_t(row) * 3 + 0] = run[0];
    runs[size_t(row) * 3 + 1] = run[1];
    runs[size_t(row) * 3 + 2] = run[2];
  }
  auto const cpu_options =
      routing.counts.options().device(at::kCPU);  // wrap host, clone to XPU
  // Synchronous host->device uploads: the staging vectors die at return, so
  // an async pageable copy would read freed memory (garbage order ids or run
  // values -> out-of-range metadata rows -> DEVICE_LOST). .to() with the
  // default non_blocking=false drains before returning.
  auto const upload = [&](int const* src, std::initializer_list<int64_t> shape) {
    return at::from_blob(const_cast<int*>(src), shape, cpu_options)
        .to(routing.counts.device());
  };
  // ATOMIC all-encodable gate: the fork's encoded-run walk was developed and
  // verified on metadata where EVERY row encodes (contiguous windows). A
  // launch that mixes encoded and -1 rows is an unvalidated configuration --
  // intermittent DEVICE_LOST under allocation churn. If ANY row fails to
  // encode, upload no runs: the whole call uses the generic,
  // battle-tested index-list walk instead.
  bool all_encodable = true;
  for (int row = 0; row < rows && all_encodable; ++row) {
    all_encodable = runs[size_t(row) * 3] >= 0;
  }
  if (!all_encodable) {
    return;  // runs stays undefined -> nullptr in the kernel args
  }
  routing.runs = upload(runs.data(), {rows, 3});
}

bool nhd_route_pool_supported(const at::Tensor& tensor, bool nhd,
                              int route_block_size) {
  return nhd && tensor.is_xpu() && tensor.scalar_type() == at::kBFloat16 &&
         tensor.dim() == 4 && tensor.size(0) == 1 && tensor.size(2) > 0 &&
         tensor.size(3) == kHeadDim && tensor.is_contiguous() &&
         tensor.size(1) > 0 && tensor.size(1) % route_block_size == 0;
}

at::Tensor pool_route_blocks(const at::Tensor& tensor, int heads,
                             int sequence, bool nhd, bool use_nhd_pool,
                             int route_block_size) {
  if (use_nhd_pool) {
    // Keep the input's native [block, token, head*D] physical order. Only the
    // reduced BF16 output is transposed/copied to the existing head-major ABI.
    auto blocks = at::mean(
        tensor.squeeze(0).view(
            {sequence / route_block_size, route_block_size, int64_t(heads) * kHeadDim}),
        {1}, false);
    return blocks.view({sequence / route_block_size, heads, kHeadDim})
        .transpose(0, 1)
        .contiguous();
  }

  // Original head-major ATen path, including actual-length tail averaging.
  at::Tensor t3 = nhd ? tensor.squeeze(0).transpose(0, 1) : tensor.squeeze(0);
  int const full = sequence / route_block_size;
  int const tail = sequence - full * route_block_size;
  at::Tensor head = full > 0
      ? at::mean(t3.narrow(1, 0, full * route_block_size)
                     .view({heads, full, route_block_size, kHeadDim}),
                 {2}, false)
      : at::Tensor();
  if (tail > 0) {
    at::Tensor rest =
        at::mean(t3.narrow(1, full * route_block_size, tail),
                 {1}, false)
            .unsqueeze(1);
    head = head.defined() ? at::cat({head, rest}, 1) : rest;
  }
  return head.contiguous();
}

at::Tensor batched_route_scores(const at::Tensor& query, const at::Tensor& key,
                                 int kv_blocks) {
  // [g, Qb, D] x [g, D, Kb], with BF16 operands and BF16 scores for selection.
  // Keep the even BMM row pitch while excluding padded KV blocks from Top-K.
  return at::bmm(query, key.transpose(1, 2))
      .view({query.size(0) * query.size(1), key.size(1)})
      .narrow(1, 0, kv_blocks);
}

// Static non-Radix selection only; this is never a native failure fallback.
at::Tensor select_aten_routing_indices(const at::Tensor& scores, int selected,
                                      int kv_blocks) {
  // Validation's scalar readback already waits on the current XPU stream.
  // BF16 uses deterministic tie-breaking even for narrow non-native calls.
  if (scores.scalar_type() == at::kBFloat16 ||
      kv_blocks > bsa::routing::kTopkMaxSafeCols) {
    auto ids = bsa::routing::select_topk_bsearch(scores, selected);
    TORCH_CHECK(bsa::routing::indices_ok_device(ids, kv_blocks, selected),
                "bsa64_attention: bisection selection failed validation at "
                "route_blocks=", kv_blocks);
    return ids;
  }

  auto top = std::get<1>(at::topk(
      scores, selected, -1, /*largest=*/true, /*sorted=*/false));
  auto ids = std::get<0>(at::sort(top, -1, /*descending=*/false))
                 .to(at::kInt).contiguous();
  TORCH_CHECK(bsa::routing::indices_ok_device(ids, kv_blocks, selected),
              "bsa64_attention: topk selection failed validation at "
              "route_blocks=", kv_blocks);
  return ids;
}

BsaRouting build_bsa_routing_optimized(
    sycl::queue& queue, const at::Tensor& q, const at::Tensor& k, int heads,
    int seq_len_qo, int seq_len_kv, double sparsity, bool nhd,
    at::TensorOptions const& float_options, int route_block_size) {
  BsaRouting routing;
  routing.q_blocks = cute::ceil_div(seq_len_qo, route_block_size);
  routing.kv_blocks = cute::ceil_div(seq_len_kv, route_block_size);
  routing.max_blocks = std::max(
      1, int(std::floor((1.0 - sparsity) * double(routing.kv_blocks))));
  routing.full = routing.max_blocks == routing.kv_blocks;
  int const rows = heads * routing.q_blocks;
  if (routing.full) {
    routing.indices = at::arange(routing.kv_blocks, float_options.dtype(at::kInt))
        .reshape({1, routing.kv_blocks})
        .expand({rows, routing.kv_blocks}).contiguous();
    routing.counts = at::full({rows}, routing.max_blocks,
                              float_options.dtype(at::kInt));
    return routing;
  }
  auto pooled_q = pool_route_blocks(
      q, heads, seq_len_qo, nhd,
      nhd_route_pool_supported(q, nhd, route_block_size), route_block_size);
  auto pooled_k = pool_route_blocks(
      k, heads, seq_len_kv, nhd,
      nhd_route_pool_supported(k, nhd, route_block_size), route_block_size);
  // Avoid odd-width BF16 BMM output. Pad pooled K once, not the token input;
  // routing geometry and selection still use only the real KV blocks.
  if (routing.kv_blocks % 2 != 0) {
    pooled_k = at::constant_pad_nd(pooled_k, {0, 0, 0, 1}, 0);
  }
  int64_t const score_kv_blocks = pooled_k.size(1);
  routing.indices = at::empty({rows, routing.max_blocks},
                              float_options.dtype(at::kInt));
  int const device = q.get_device();
  bool const use_radix = routing.kv_blocks <= bsa::routing::kRadixTopkMaxCols &&
                         !pooled_q.requires_grad() && !pooled_k.requires_grad();
  if (use_radix) {
    TORCH_CHECK(is_xe3p_arch(device),
                "BSA radix TopK: requires an Xe3P (CRI) device");
  }
  bool const use_bsearch = !use_radix;
  int64_t const max_score_elements = use_bsearch
      ? bsa::routing::kMaxBsearchScoreElements
      : int64_t(512) * 1024 * 1024 / sizeof(float);
  int const q_chunk = int(std::max<int64_t>(
      1, std::min<int64_t>(routing.q_blocks,
                           max_score_elements / score_kv_blocks)));
  // Count padded columns in the existing score-element budget.
  // Only complete heads can be grouped; successive divisions avoid overflow.
  int const head_group = use_bsearch ? 1 : int(std::max<int64_t>(
      1, std::min<int64_t>(
             {heads, 4,
              max_score_elements / score_kv_blocks / routing.q_blocks})));
  TORCH_INTERNAL_ASSERT(head_group == 1 || q_chunk == routing.q_blocks);
  int64_t output_row = 0;
  for (int head = 0; head < heads; head += head_group) {
    int const group = std::min(head_group, heads - head);
    for (int start = 0; start < routing.q_blocks; start += q_chunk) {
      int const rows = std::min(q_chunk, routing.q_blocks - start);
      auto scores = batched_route_scores(
          pooled_q.narrow(0, head, group).narrow(1, start, rows),
          pooled_k.narrow(0, head, group), routing.kv_blocks);
      auto destination = routing.indices.narrow(0, output_row, group * rows);
      if (use_radix) {
        // Direct final int32 output on the current stream. No status tensor,
        // host wait/readback, validation, redundant sort or failure fallback.
        bsa::routing::select_topk_radix_out(
            queue, scores, routing.max_blocks, destination);
      } else {
        destination.copy_(select_aten_routing_indices(
          scores, routing.max_blocks, routing.kv_blocks));
      }
      output_row += group * rows;
    }
  }
  TORCH_INTERNAL_ASSERT(output_row == routing.indices.size(0));
  routing.counts = at::full({rows}, routing.max_blocks,
                            float_options.dtype(at::kInt));
  return routing;
}

// Original ABI for both policies. Metadata-only callers do not encode CPU
// runs; native attention consumers retain their independent runs policy.
BsaRouting build_bsa_routing(sycl::queue& queue, const at::Tensor& q,
                             const at::Tensor& k, int heads, int seq_len_qo,
                             int seq_len_kv, double sparsity, bool nhd,
                             at::TensorOptions const& float_options,
                             int route_block_size,
                             bool route_optimized = true) {
  if (route_optimized) {
    return build_bsa_routing_optimized(
        queue, q, k, heads, seq_len_qo, seq_len_kv, sparsity, nhd, float_options,
        route_block_size);
  }
  BsaRouting routing;
  int const route_blocks = cute::ceil_div(seq_len_kv, route_block_size);
  routing.q_blocks = cute::ceil_div(seq_len_qo, route_block_size);
  routing.kv_blocks = route_blocks;
  int const selected = std::max(
      1, int(std::floor((1.0 - sparsity) * double(route_blocks))));
  routing.max_blocks = selected;
  routing.full = selected == route_blocks;
  int const rows = heads * routing.q_blocks;

  if (routing.full) {
    // Dense-equivalent: every route block in ascending order (the walk then
    // visits exactly the dense tile sequence). Structurally valid metadata,
    // so the host validation pass is skipped.
    routing.indices =
        at::arange(route_blocks, float_options.dtype(at::kInt))
            .reshape({1, route_blocks})
            .expand({rows, route_blocks})
            .contiguous();
    routing.counts =
        at::full({rows}, route_blocks, float_options.dtype(at::kInt));
    return routing;
  }

  // Pooling via ATen (mean over each route block, tail block clamped).
  // The raw parallel_for pooling kernel (bsa::bsa_pool_blocks, kept in
  // bsa_device.hpp for reference) currently does not deliver its writes to a
  // small at::empty destination under this container's torch-XPU stack: BSA
  // AND the untouched hybrid router both returned flat scores through it
  // (verified across GPUs and with full queue drains, 2026-09-29). ATen
  // mean/view/copy pooling is allocation-safe and matches the Python twin.
  auto pool_aten = [&](const at::Tensor& tensor, int sequence) {
    // Work in head-major [H, S, D] regardless of the caller's layout: a
    // permuted view keeps row strides that split cleanly for the block view.
    at::Tensor t3 = nhd ? tensor.squeeze(0).transpose(0, 1)
                        : tensor.squeeze(0);
    int const full = sequence / route_block_size;
    int const tail = sequence - full * route_block_size;
    at::Tensor head = full > 0
        ? at::mean(t3.narrow(1, 0, full * route_block_size)
                       .view({heads, full, route_block_size, kHeadDim}),
                   {2}, false, at::kFloat)
        : at::Tensor();
    if (tail > 0) {
      at::Tensor rest =
          at::mean(t3.narrow(1, full * route_block_size, tail),
                   {1}, false, at::kFloat)
              .unsqueeze(1);
      head = head.defined() ? at::cat({head, rest}, 1) : rest;
    }
    return head.contiguous();
  };
  at::Tensor pooled_q = pool_aten(q, seq_len_qo);
  at::Tensor pooled_k = pool_aten(k, seq_len_kv);

  // Bound each score/top-k launch by both head and query rows. A single head
  // can exceed the safe surface for long sequences.
  int64_t const max_score_elements =
      route_blocks > bsa::routing::kTopkMaxSafeCols
      ? bsa::routing::kMaxBsearchScoreElements
      : bsa::routing::kMaxTopkScoreElements;
  int const route_q_chunk = int(std::max<int64_t>(
      1, std::min<int64_t>(
             routing.q_blocks,
             max_score_elements / route_blocks)));
  routing.indices =
      at::empty({rows, selected}, float_options.dtype(at::kInt));
  int64_t output_row = 0;
  for (int head = 0; head < heads; ++head) {
    for (int q_start = 0; q_start < routing.q_blocks;
         q_start += route_q_chunk) {
      int const chunk_rows =
          std::min(route_q_chunk, routing.q_blocks - q_start);
      at::Tensor scores = at::matmul(
          pooled_q.select(0, head).narrow(0, q_start, chunk_rows),
          pooled_k.select(0, head).transpose(0, 1));
      if (route_blocks > bsa::routing::kTopkMaxSafeCols) {
        at::Tensor ids =
            bsa::routing::select_topk_bsearch(scores, selected);
        queue.wait();
        c10::xpu::device_synchronize(q.get_device());
        bool const wide_ok = bsa::routing::indices_ok_device(
            ids, route_blocks, selected);
        TORCH_CHECK(
            wide_ok,
            "bsa64_attention: bisection selection failed validation at "
            "route_blocks=", route_blocks,
            " (XPU topk is unusable at this width and bisection did not "
            "converge)");
        routing.indices.narrow(0, output_row, chunk_rows).copy_(ids);
        output_row += chunk_rows;
        continue;
      }

      bool selection_ok = false;
      for (int attempt = 0; attempt < 3 && !selection_ok; ++attempt) {
        at::Tensor top = std::get<1>(at::topk(
            scores, selected, -1, /*largest=*/true, /*sorted=*/attempt > 0));
        top = std::get<0>(at::sort(top, -1, /*descending=*/false))
                  .to(at::kInt)
                  .contiguous();
        queue.wait();
        c10::xpu::device_synchronize(q.get_device());
        selection_ok = bsa::routing::indices_ok_device(
            top, routing.kv_blocks, selected);
        if (selection_ok) {
          routing.indices.narrow(0, output_row, chunk_rows).copy_(top);
          output_row += chunk_rows;
        }
      }
      TORCH_CHECK(
          selection_ok,
          "bsa64_attention: the router emitted invalid metadata in 3 "
          "consecutive attempts (suspect torch-XPU topk determinism at "
          "this shape)");
    }
  }
  routing.counts =
      at::full({rows}, selected, float_options.dtype(at::kInt));
  return routing;
}

// Formal caller-owned metadata is always validated. Internal router output is
// known unique and in range, so its validation is caller-selectable.
void bsa_check_metadata(sycl::queue& queue, const BsaRouting& routing,
                        int kv_blocks, bool required = false,
                        bool validate = true) {
  if (routing.full || (!required && !validate)) {
    return;
  }
  bsa::validate_sparse_metadata<Bsa64MetadataValidationKernel>(
      queue, routing.indices, routing.counts, routing.max_blocks, kv_blocks,
      "bsa64_attention");
}

// ---------------------------------------------------------------------------
// Phase 1: fused BF16 -> per-tensor E4M3 quantize + pad to 128 rows.
// ---------------------------------------------------------------------------
struct BsaPrep {
  at::Tensor q_quant, k_quant, v_quant;  // packed [1,H,padded,128] E4M3 bytes
  at::Tensor q_scale, k_scale, v_scale;  // optional Sage FP32 descales
  float scale_q = 1.f, scale_k = 1.f, scale_v = 1.f;  // dequant (2^e)
  int padded_q = 0;    // round_up(Sq, 128)
  int padded_kv = 0;   // round_up(Skv, 128)
};


BsaPrep bsa_prep(const at::Tensor& q, const at::Tensor& k,
                 const at::Tensor& v, sycl::queue& queue, int heads,
                 int seq_len_qo, int seq_len_kv, bool nhd, int pad_block_size,
                 std::optional<std::array<int, 3>> scale_exponents =
                     std::nullopt) {
  BsaPrep prep;
  prep.padded_q = cutlass::round_up(seq_len_qo, pad_block_size);
  prep.padded_kv = cutlass::round_up(seq_len_kv, pad_block_size);
  int64_t const elements_q = int64_t(heads) * prep.padded_q * kHeadDim;
  int64_t const elements_kv = int64_t(heads) * prep.padded_kv * kHeadDim;
  auto const byte_options = q.options().dtype(at::kByte);
  prep.q_quant = at::empty({elements_q}, byte_options);
  prep.k_quant = at::empty({elements_kv}, byte_options);
  prep.v_quant = at::empty({elements_kv}, byte_options);

  int exp_q, exp_k, exp_v;
  float deq_q, deq_k, deq_v;
  if (scale_exponents) {
    exp_q = (*scale_exponents)[0];
    exp_k = (*scale_exponents)[1];
    exp_v = (*scale_exponents)[2];
    deq_q = std::exp2(float(exp_q));
    deq_k = std::exp2(float(exp_k));
    deq_v = std::exp2(float(exp_v));
  } else {
    std::tie(exp_q, deq_q) = bsa_scale_exp(q);
    std::tie(exp_k, deq_k) = bsa_scale_exp(k);
    std::tie(exp_v, deq_v) = bsa_scale_exp(v);
  }
  prep.scale_q = deq_q;
  prep.scale_k = deq_k;
  prep.scale_v = deq_v;

  bsa::BsaQuantizePadArgs args;
  args.dst[0] = reinterpret_cast<uint64_t*>(prep.q_quant.data_ptr<uint8_t>());
  args.dst[1] = reinterpret_cast<uint64_t*>(prep.k_quant.data_ptr<uint8_t>());
  args.dst[2] = reinterpret_cast<uint64_t*>(prep.v_quant.data_ptr<uint8_t>());
  args.src[0] = reinterpret_cast<bfloat16_t const*>(q.data_ptr());
  args.src[1] = reinterpret_cast<bfloat16_t const*>(k.data_ptr());
  args.src[2] = reinterpret_cast<bfloat16_t const*>(v.data_ptr());
  args.src_stride[0] = bsa_source_strides(q, nhd);
  args.src_stride[1] = bsa_source_strides(k, nhd);
  args.src_stride[2] = bsa_source_strides(v, nhd);
  args.scale_exp[0] = exp_q;
  args.scale_exp[1] = exp_k;
  args.scale_exp[2] = exp_v;
  args.heads = heads;
  args.sequence[0] = seq_len_qo;
  args.sequence[1] = seq_len_kv;
  args.sequence[2] = seq_len_kv;
  args.padded[0] = prep.padded_q;
  args.padded[1] = prep.padded_kv;
  args.padded[2] = prep.padded_kv;

  bool const aligned = args.src_stride[0].s0 % 8 == 0 &&
                       args.src_stride[0].s2 % 8 == 0 &&
                       args.src_stride[1].s0 % 8 == 0 &&
                       args.src_stride[1].s2 % 8 == 0 &&
                       args.src_stride[2].s0 % 8 == 0 &&
                       args.src_stride[2].s2 % 8 == 0;
  if (aligned) {
    bsa::bsa_quantize_pad_from_bf16<true>(queue, args);
  } else {
    bsa::bsa_quantize_pad_from_bf16<false>(queue, args);
  }
  return prep;
}

// ---------------------------------------------------------------------------
// Phase 2: the BSA kernel (single instantiation: fp8 e4m3 per-tensor,
// 128x64 tiles, SparseKV walk over the (counts, indices) metadata; the
// dense-equivalent visit is the full arange metadata, not a second kernel).
// ---------------------------------------------------------------------------
template <class Base>
struct BsaSixPartitionGrid : Base {
  using Params = typename Base::Params;
  static dim3 get_grid_shape(Params const& p) {
    auto grid = Base::get_grid_shape(p);
    grid.z = 6;
    return grid;
  }
  CUTLASS_DEVICE void operator()(Params const& p, char* smem) {
    auto params = p;
    auto& kernel = params.kernel;
    int const part = int(BlockIdxZ());
    int64_t const offset = int64_t(part) * kernel.shape.seq_len_qo;
    kernel.sparse_part_index = part;
    kernel.O += offset * kHeadDim;
    kernel.sparse_exp_sums += offset;
    kernel.sparse_max_logits += offset;
    Base::operator()(params, smem);
  }
};

template <int RouteBlockSize, bool SageScale = false, bool EarlyRescale = true,
          int DisableKVPrefetch = false, bool PartitionKV = false,
          bool TileValid = false>
void bsa_attn(const BsaPrep &prep, const BsaRouting &routing, at::Tensor &o,
              sycl::queue &queue, int heads, int seq_len_qo, int seq_len_kv,
              int device_id, const at::TensorOptions &byte_options, bool nhd,
              int output_heads, void const *q_override = nullptr,
              void const *k_override = nullptr,
              void const *v_override = nullptr, void *o_override = nullptr,
              bool optimize_runs = false, int kv_partitions = 1) {
  static_assert(!PartitionKV || SageScale);
  if constexpr (!TileValid) {
    // block_sizes padding masks run in a separate kernel instantiation so the
    // default kernel stays free of the per-tile check.
    if (routing.tile_valid.defined()) {
      bsa_attn<RouteBlockSize, SageScale, EarlyRescale, DisableKVPrefetch,
               PartitionKV, true>(
          prep, routing, o, queue, heads, seq_len_qo, seq_len_kv, device_id,
          byte_options, nhd, output_heads, q_override, k_override, v_override,
          o_override, optimize_runs, kv_partitions);
      return;
    }
  }
  int const padded_q = prep.padded_q;
  int const padded_sequence = prep.padded_kv;  // K/V surface pitch + page size

  using ElementQKV = cutlass::float_e4m3_t;
  using ElementScale = float;
  using ElementO = conditional_t<PartitionKV, float, bfloat16_t>;
  using StrideQ = Stride<int, _1, int, int>;
  using StrideK = Stride<int, _1, int, int>;
  using StrideV = Stride<_1, int, int, int>;
  using StrideO = Stride<int, _1, int, int>;
  using StrideScaleQ = conditional_t<
      SageScale, Stride<_1, _0, int, int>, Stride<_1, int, int, int>>;
  using StrideScaleK = conditional_t<
      SageScale, Stride<_1, _0, int, int>, Stride<_1, int, int, int>>;
  using StrideScaleV = conditional_t<
      SageScale, Stride<_1, _0, int, int>, Stride<_1, int, int, int>>;

  // Operands are packed with the PADDED row pitch; the kernel bounds the Q
  // surface by the logical seq_len_qo and the K/V surfaces by
  // paged_kv_rows(seq_len_kv, page_size) == the padded rows (page_size is set
  // to the padded length below, which is also what the 128-token sparse blocks
  // require).
  auto shape_q = make_shape(seq_len_qo, kHeadDim, heads, 1);
  auto shape_kv = make_shape(padded_sequence, kHeadDim, heads, 1);
  auto shape_v = make_shape(kHeadDim, padded_sequence, heads, 1);
  auto shape_o = make_shape(seq_len_qo, kHeadDim, heads, 1);
  StrideQ stride_q = make_stride(kHeadDim, _1{},
                                 padded_q * kHeadDim,
                                 0);
  StrideK stride_k = make_stride(kHeadDim, _1{},
                                 padded_sequence * kHeadDim,
                                 0);
  StrideV stride_v =
      make_stride(_1{}, kHeadDim, padded_sequence * kHeadDim,
                  0);
  (void)shape_q;
  (void)shape_kv;
  (void)shape_v;
  auto stride_o =
      make_stride(kHeadDim, _1{}, seq_len_qo * kHeadDim, 0);
  if (nhd && !PartitionKV) {
    // Direct NHD output: rows are H*D apart and each head starts D elements
    // apart; the block store is bounded by the logical q sequence.
    stride_o = make_stride(output_heads * kHeadDim, _1{}, kHeadDim, 0);
  }

  auto make_dummy_tensor = [](auto value, auto stride) {
    return make_tensor(make_gmem_ptr(&value),
                       make_layout(repeat<rank_v<decltype(stride)>>(1), stride));
  };
  using TensorQ = decltype(make_dummy_tensor(ElementQKV{}, StrideQ{}));
  using TensorK = decltype(make_dummy_tensor(ElementQKV{}, StrideK{}));
  using TensorV = decltype(make_dummy_tensor(ElementQKV{}, StrideV{}));
  using TensorO = decltype(make_dummy_tensor(ElementO{}, StrideO{}));
  using TensorScaleQ = decltype(make_dummy_tensor(ElementScale{}, StrideScaleQ{}));
  using TensorScaleK = decltype(make_dummy_tensor(ElementScale{}, StrideScaleK{}));
  using TensorScaleV = decltype(make_dummy_tensor(ElementScale{}, StrideScaleV{}));
  using TensorStats = decltype(make_dummy_tensor(float{}, StrideO{}));

  // Mirrors FMHAConfig<false,false,(64,64,128),(64,64,64),(64,128),
  //                     (4,1,1), void, 1, e4m3,e4m3,e4m3, float, ...> with
  //                     store policy kST_WB_UC and SparseKV=true, from
  // examples/06_bmg_flash_attention-bsa64/06_xe_bsa64_fwd_fp8.cpp (attempt 37).
  using MMAOp = cute::XE_DPAS_TT<8, float, ElementQKV>;
  using ShapeQK = Shape<_64, _64, _128>;
  using ShapePV = Shape<_64, _64, _64>;
  using ShapeOut = Shape<_64, _128>;
  using SubgroupLayoutQK = Layout<Shape<_4, _1, _1>>;
  using SubgroupLayoutPV = decltype(
      cutlass::bsa64::collective::get_sg_layout_pv(SubgroupLayoutQK{}));
  using TiledMMAQK = typename cute::TiledMMAHelper<
      MMA_Atom<MMAOp>, Layout<ShapeQK>, SubgroupLayoutQK>::TiledMMA;
  using TiledMMAPV = typename cute::TiledMMAHelper<
      MMA_Atom<MMAOp>, Layout<ShapePV>, SubgroupLayoutPV>::TiledMMA;
  constexpr int VTiles = get<1>(ShapeOut{}) / get<1>(ShapePV{});

  using CollectiveMainloop = cutlass::bsa64::collective::BSAFwdMainloop<
      cutlass::bsa64::XeDefault<1>, /*CausalMask=*/false, /*BlockScale=*/false,
      /*F8kvF16mma=*/false, /*PerTensorScale=*/true, /*PagedKV=*/false,
      TiledMMAQK, TiledMMAPV, VTiles,
      TensorQ, TensorK, TensorV,
      TensorScaleQ, TensorScaleK, TensorScaleV,
      void, void, void, /*SparseKV=*/true, SageScale, EarlyRescale,
      RouteBlockSize>;
  using CollectiveEpilogue = cutlass::bsa64::collective::BSAFwdEpilogue<
      CollectiveMainloop, ShapeOut, TensorO, void,
      conditional_t<PartitionKV, TensorStats, void>,
      cute::XeStoreCachePolicy::kST_WB_UC>;
  // Prefetching a scattered 8 KiB tile one step ahead only pays while the
  // head's K surface stays L2-resident; the caller picks the variant from the
  // surface size (see bsa64_sparse_kv_prefetch).
  // DisableKVPrefetch: 0 prefetches K and V, 1 neither, 2 K only.
  using SchedulerSpec = cute::conditional_t<
      DisableKVPrefetch == 1,
      cutlass::bsa64::kernel::XeFHMAHeadMajorTileScheduler,
      cute::conditional_t<
          DisableKVPrefetch == 2,
          cutlass::bsa64::kernel::XeFHMAHeadMajorTileSchedulerKPrefetch,
          cutlass::bsa64::kernel::XeFHMAHeadMajorTileSchedulerKVPrefetch>>;
  using ProblemShape = cutlass::bsa64::kernel::BSAProblemShape<false>;
  using BSAKernel = cutlass::bsa64::kernel::XeBSAFwdKernel<
      ProblemShape, CollectiveMainloop, CollectiveEpilogue, SchedulerSpec,
      /*SparseKV=*/true, TileValid>;
  // Same kernel without the per-tile valid check, for KV partitions that only
  // cover full tiles (short tiles permuted to the end of K/V).
  using BSAKernelFull = cutlass::bsa64::kernel::XeBSAFwdKernel<
      ProblemShape, CollectiveMainloop, CollectiveEpilogue, SchedulerSpec,
      /*SparseKV=*/true, /*HasTileValid=*/false>;

  ProblemShape problem_shape;
  problem_shape.batch = 1;
  problem_shape.num_heads_q = heads;
  problem_shape.num_heads_kv = heads;
  problem_shape.seq_len_qo = seq_len_qo;
  problem_shape.seq_len_kv = seq_len_kv;
  problem_shape.seq_len_kv_cache = 0;
  problem_shape.head_size_qk = kHeadDim;
  problem_shape.head_size_vo = kHeadDim;

  cutlass::KernelHardwareInfo hw_info;
  hw_info.device_id = device_id;
  auto const& sycl_device = queue.get_device();
  hw_info.sm_count = int(sycl_device.get_info<
                             sycl::ext::intel::info::device::gpu_slices>() *
                         sycl_device.get_info<
                             sycl::ext::intel::info::device::gpu_subslices_per_slice>());

  StrideScaleQ stride_scale_q{};
  StrideScaleK stride_scale_k{};
  StrideScaleV stride_scale_v{};
  if constexpr (SageScale) {
    stride_scale_q =
        make_stride(_1{}, _0{}, seq_len_qo, heads * seq_len_qo);
    stride_scale_k = make_stride(
        _1{}, _0{}, cute::ceil_div(seq_len_kv, 16),
        heads * cute::ceil_div(seq_len_kv, 16));
    stride_scale_v =
        make_stride(_1{}, _0{}, kHeadDim, heads * kHeadDim);
  }

  typename BSAKernel::Arguments arguments{
      {problem_shape,
       reinterpret_cast<ElementQKV*>(const_cast<void*>(
           q_override != nullptr ? q_override : prep.q_quant.data_ptr())),
       stride_q,
       reinterpret_cast<ElementQKV*>(const_cast<void*>(
           k_override != nullptr ? k_override : prep.k_quant.data_ptr())),
       stride_k,
       reinterpret_cast<ElementQKV*>(const_cast<void*>(
           v_override != nullptr ? v_override : prep.v_quant.data_ptr())),
       stride_v,
       reinterpret_cast<ElementO*>(o_override != nullptr ? o_override
                                                         : o.data_ptr()),
       stride_o,
       1.0f, prep.scale_v, 1.0f,
       SageScale ? prep.q_scale.data_ptr<float>() : nullptr,
       stride_scale_q,
       SageScale ? prep.k_scale.data_ptr<float>() : nullptr,
       stride_scale_k,
       SageScale ? prep.v_scale.data_ptr<float>() : nullptr,
       stride_scale_v, 128,
       routing.indices.data_ptr<int>(),
       routing.counts.data_ptr<int>(),
       routing.max_blocks,
       routing.q_blocks,
       routing.runs.defined() ? routing.runs.data_ptr<int>() : nullptr},
      // page_size doubles as the K/V surface rounding for the non-paged
      // path (paged_kv_rows(seq, page_size) == padded rows).
      {prep.scale_q * prep.scale_k / sycl::sqrt(float(kHeadDim)),
       nullptr, padded_sequence, nullptr,
       nullptr, nullptr, 0},
      {},
      hw_info};

  int64_t tile_valid_head_stride = 0;
  if (routing.tile_valid.defined()) {
    TORCH_CHECK(routing.tile_valid.is_xpu() &&
                    routing.tile_valid.scalar_type() == at::kInt &&
                    routing.tile_valid.is_contiguous() &&
                    routing.tile_valid.dim() == 2 &&
                    (routing.tile_valid.size(0) == 1 ||
                     routing.tile_valid.size(0) == heads) &&
                    routing.tile_valid.size(1) ==
                        cute::ceil_div(seq_len_kv, kComputeBlockSize),
                "bsa64_attention: tile_valid must be contiguous int32 "
                "[1 or H, ceil(Skv/64)]");
    tile_valid_head_stride =
        routing.tile_valid.size(0) == 1 ? 0 : routing.tile_valid.size(1);
    arguments.kernel.sparse_tile_valid = routing.tile_valid.data_ptr<int>();
    arguments.kernel.sparse_tile_valid_head_stride = tile_valid_head_stride;
  }

  TORCH_CHECK(BSAKernel::can_implement(arguments),
              "bsa64_attention: kernel cannot implement Sq=", seq_len_qo,
              ", Skv=", seq_len_kv, ", H=", heads, ", D=", kHeadDim,
              "; sparse_q_blocks=", routing.q_blocks,
              ", expected=", cute::ceil_div(seq_len_qo, kComputeBlockSize),
              ", sparse_max_blocks=", routing.max_blocks,
              ", indices_rows=", routing.indices.size(0));
  size_t const workspace_size = BSAKernel::get_workspace_size(arguments);
  at::Tensor workspace;
  void* workspace_ptr = nullptr;
  if (workspace_size != 0) {
    workspace = at::empty({int64_t(workspace_size)}, byte_options);
    workspace_ptr = workspace.data_ptr();
  }
  auto const status = BSAKernel::initialize_workspace(arguments, workspace_ptr);
  TORCH_CHECK(status == cutlass::Status::kSuccess,
              "bsa64_attention: failed to initialize the kernel workspace");
  at::Tensor q_order;
  if constexpr (SageScale && RouteBlockSize == 64) {
    bool sort_rows = true;
    if constexpr (PartitionKV) {
      // A whole-row key is a poor locality hint inside a short partition.
      if (kv_partitions == 6 &&
          int64_t(routing.max_blocks) * 100 < int64_t(routing.kv_blocks) * 15)
        sort_rows = false;
    }
    if (sort_rows) {
      auto keys =
          at::empty({heads, routing.q_blocks}, byte_options.dtype(at::kLong));
      deepklox::nd_launch_1d<Bsa64MaskOrderKeysKernel>(
          queue, size_t(heads) * routing.q_blocks,
          MaskOrderKeys{routing.indices.data_ptr<int>(),
                        routing.counts.data_ptr<int>(),
                        keys.data_ptr<int64_t>(), heads * routing.q_blocks,
                        routing.max_blocks});
      q_order = std::get<1>(at::sort(keys, -1, /*descending=*/false));
    }
  }
  {
    TORCH_CHECK(queue.has_property<sycl::property::queue::in_order>(),
                "bsa64_attention: bounded-head dispatch requires an in-order "
                "XPU queue");
    constexpr int64_t kCacheBudget = 384LL * 1024 * 1024;
    constexpr int64_t kMinBytesPerHead = 64LL * 1024 * 1024;
    int64_t const bytes_per_head =
        int64_t(prep.padded_q + 2 * prep.padded_kv) * kHeadDim;
    int head_group = heads;
    if (heads > 1 &&
        (bytes_per_head < kMinBytesPerHead ||
         (SageScale && optimize_runs))) {
      head_group = cute::min(3, heads);
      if constexpr (SageScale) {
        // Run-encoded Sage windows amortize launch overhead across the full
        // head set once Python has decided that no chunking is required. The
        // largest working sets also prefer the full set because serialized
        // window launches outweigh cache locality. A medium-size per-head
        // working set keeps a narrower window closer to cache without
        // returning to the launch-heavy three-head grouping.
        if (optimize_runs) {
          head_group = cute::min(40, heads);
          constexpr int64_t kMediumHeadBytes = 32LL * 1024 * 1024;
          if (bytes_per_head > 16LL * 1024 * 1024 &&
              bytes_per_head <= kMediumHeadBytes) {
            head_group = cute::min(20, heads);
          }
          constexpr int64_t kLargeHeadBytes = 160LL * 1024 * 1024;
          if (bytes_per_head > kLargeHeadBytes) {
            // Per-row random masks stream a whole head per row; a second
            // head in flight pushes the walk out of cache.
            head_group = 1;
          } else if (bytes_per_head > 64LL * 1024 * 1024) {
            // Unsplit random walks keep their operands close with the K
            // prefetch and early V load, so two > 100 MiB heads fit in
            // flight, and three smaller ones once rows select >= 20% of
            // blocks (sparser rows finish too fast to gain from a third).
            bool const large = bytes_per_head > 100LL * 1024 * 1024;
            bool const dense_rows = int64_t(routing.max_blocks) * 100 >=
                                    int64_t(routing.kv_blocks) * 20;
            head_group = cute::min(large || !dense_rows ? 2 : 3, heads);
            if constexpr (!PartitionKV && RouteBlockSize == 64) {
              int64_t const four_heads_kv = 4LL * 2 * prep.padded_kv * kHeadDim;
              // Reserve a quarter of the cache budget for Q, outputs and metadata.
              if (four_heads_kv <= 3 * kCacheBudget / 4 &&
                  int64_t(routing.max_blocks) * 100 < int64_t(routing.kv_blocks) * 15)
                head_group = cute::min(4, heads);
            }
          } else if (bytes_per_head > kMediumHeadBytes &&
                     int64_t(routing.max_blocks) * 100 >=
                         int64_t(routing.kv_blocks) * 35) {
            // Dense random masks (>= 35% of KV blocks per row) touch every
            // KV block of a head, so 20-40 heads in flight thrash the cache;
            // four heads keep the union resident.
            head_group = cute::min(4, heads);
          }
        }
      }
    } else if (heads > 1) {
      head_group = int(cute::max<int64_t>(
          1, cute::min<int64_t>(2, kCacheBudget / bytes_per_head)));
      head_group = cute::min(head_group, heads);
    }
    if (char const* override_group =
            std::getenv("DEEPKLOX_BSA64_DEBUG_HEAD_GROUP")) {
      char* end = nullptr;
      long const value = std::strtol(override_group, &end, 10);
      TORCH_CHECK(end != nullptr && *end == '\0' && value > 0,
                  "DEEPKLOX_BSA64_DEBUG_HEAD_GROUP must be positive");
      head_group = cute::min(heads, int(value));
    }
    at::Tensor partial_output, exp_sums, max_logits, part_offsets;
    // KV partition edges in block units; with a full-tile prefix one edge sits
    // at the prefix end so every earlier partition skips the valid check.
    std::vector<int> part_edges;
    if constexpr (PartitionKV) {
      int const blocks_per_partition =
          cute::ceil_div(routing.kv_blocks, kv_partitions);
      for (int part = 0; part <= kv_partitions; ++part)
        part_edges.push_back(
            cute::min(part * blocks_per_partition, routing.kv_blocks));
      if constexpr (TileValid) {
        // Keep the partition count, but put one edge exactly at the
        // full-tile prefix: full partitions split [0, split) evenly and the
        // rest split the short tail.
        int const split = routing.full_tiles;
        if (split > 0 && split < routing.kv_blocks && kv_partitions >= 2) {
          int const kv_blocks = routing.kv_blocks;
          int const full_parts = cute::max(
              1, cute::min(kv_partitions - 1,
                           int((int64_t(kv_partitions) * split +
                                kv_blocks / 2) / kv_blocks)));
          int const tail_parts = kv_partitions - full_parts;
          part_edges.clear();
          for (int part = 0; part < full_parts; ++part)
            part_edges.push_back(int(int64_t(split) * part / full_parts));
          for (int part = 0; part <= tail_parts; ++part)
            part_edges.push_back(
                split +
                int(int64_t(kv_blocks - split) * part / tail_parts));
        }
      }
      kv_partitions = int(part_edges.size()) - 1;
    }
    if constexpr (PartitionKV) {
      head_group = 1;
      auto const float_options = byte_options.dtype(at::kFloat);
      partial_output = at::empty(
          {kv_partitions, seq_len_qo, kHeadDim},
          float_options);
      exp_sums = at::empty({kv_partitions, seq_len_qo}, float_options);
      max_logits = at::empty_like(exp_sums);
      // Each partition workgroup otherwise binary-searches its row twice (two
      // chains of ~log2(blocks) dependent loads) before any work; one pass
      // here finds every (row, partition edge) lower bound up front.
      int const edges = kv_partitions + 1;
      int64_t const rows = int64_t(heads) * routing.q_blocks;
      part_offsets = at::empty({rows, edges}, byte_options.dtype(at::kInt));
      bsa64_partition_offsets(
          queue, arguments.kernel.sparse_indices,
          arguments.kernel.sparse_counts, part_offsets.data_ptr<int>(),
          rows, routing.max_blocks, part_edges);
    }
    for (int first = 0; first < heads; first += head_group) {
      int const count = cute::min(head_group, heads - first);
      auto window = arguments;
      window.kernel.shape.num_heads_q = count;
      window.kernel.shape.num_heads_kv = count;
      window.kernel.Q += int64_t(first) * prep.padded_q * kHeadDim;
      window.kernel.K += int64_t(first) * prep.padded_kv * kHeadDim;
      window.kernel.V += int64_t(first) * prep.padded_kv * kHeadDim;
      if constexpr (SageScale) {
        window.kernel.scaleQ += int64_t(first) * seq_len_qo;
        window.kernel.scaleK +=
            int64_t(first) * cute::ceil_div(seq_len_kv, 16);
        window.kernel.scaleV += int64_t(first) * kHeadDim;
      }
      if constexpr (!PartitionKV) {
        window.kernel.O += nhd ? int64_t(first) * kHeadDim
                               : int64_t(first) * seq_len_qo * kHeadDim;
      }
      int64_t const row_offset = int64_t(first) * routing.q_blocks;
      if (q_order.defined()) {
        window.kernel.sparse_q_order = q_order.data_ptr<int64_t>() + row_offset;
      }
      window.kernel.sparse_indices += row_offset * routing.max_blocks;
      window.kernel.sparse_counts += row_offset;
      if (window.kernel.sparse_tile_valid != nullptr) {
        window.kernel.sparse_tile_valid +=
            int64_t(first) * tile_valid_head_stride;
      }
      if (window.kernel.sparse_runs != nullptr) {
        window.kernel.sparse_runs += row_offset * 3;
      }
      if constexpr (PartitionKV) {
        auto *output = reinterpret_cast<bfloat16_t *>(o.data_ptr()) +
                       (nhd ? int64_t(first) * kHeadDim
                            : int64_t(first) * seq_len_qo * kHeadDim);
        int const output_row_stride = nhd ? output_heads * kHeadDim : kHeadDim;
        float const *scale_v =
            prep.v_scale.data_ptr<float>() + int64_t(first) * kHeadDim;
        for (int part = 0; part < kv_partitions; ++part) {
          window.kernel.O =
              static_cast<ElementO *>(partial_output.data_ptr()) +
              int64_t(part) * seq_len_qo * kHeadDim;
          window.kernel.sparse_first_block = part_edges[part];
          window.kernel.sparse_last_block = part_edges[part + 1];
          if (part_offsets.defined()) {
            window.kernel.sparse_part_offsets =
                part_offsets.data_ptr<int>() + row_offset * (kv_partitions + 1);
            window.kernel.sparse_part_stride = kv_partitions + 1;
            window.kernel.sparse_part_index = part;
          }
          window.kernel.sparse_exp_sums =
              exp_sums.data_ptr<float>() + int64_t(part) * seq_len_qo;
          window.kernel.sparse_max_logits =
              max_logits.data_ptr<float>() + int64_t(part) * seq_len_qo;
          if constexpr (TileValid) {
            if (part_edges[part + 1] <= routing.full_tiles) {
              using FullArguments = typename BSAKernelFull::Arguments;
              static_assert(sizeof(FullArguments) == sizeof(window) &&
                            std::is_trivially_copyable_v<FullArguments> &&
                            std::is_trivially_copyable_v<
                                typename BSAKernel::Arguments>);
              FullArguments full_window;
              std::memcpy(&full_window, &window, sizeof(full_window));
              full_window.kernel.sparse_tile_valid = nullptr;
              auto params = BSAKernelFull::to_underlying_arguments(
                  full_window, workspace_ptr);
              bsa::launch_bsa<BSAKernelFull>(queue, params);
              continue;
            }
          }
          auto params =
              BSAKernel::to_underlying_arguments(window, workspace_ptr);
          if constexpr (!EarlyRescale && RouteBlockSize == 64 &&
                        DisableKVPrefetch == 0) {
            // Z selects one precomputed range and its private partial output.
            // part > 0 means full-tile partitions already ran separately.
            if (part == 0 && part_offsets.defined() && kv_partitions == 6 &&
                int64_t(routing.max_blocks) * 100 < int64_t(routing.kv_blocks) * 15) {
              bsa::launch_bsa<BsaSixPartitionGrid<BSAKernel>>(queue, params);
              break;
            }
          }
          bsa::launch_bsa<BSAKernel>(queue, params);
        }
        constexpr int kCols = 8;
        constexpr int kBatch = 8;
        struct MergeKernel {
          ElementO const *partial;
          float const *sums;
          float const *maxima;
          float const *scale_v;
          bfloat16_t *output;
          int rows;
          int partitions;
          int output_row_stride;

          auto get(sycl::ext::oneapi::experimental::properties_tag) const {
            return sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::sub_group_size<16>,
                DEEPKLOX_GRF_PROP(128)};
          }

          // One lane per 8 columns (16 lanes per row). Partitions are
          // consumed in unrolled batches so every stats and partial load of a
          // batch is in flight before the math; batches combine with an
          // online rescale.
          void operator()(sycl::nd_item<1> item) const {
            size_t const index = item.get_global_id(0);
            int const row = int(index / (kHeadDim / kCols));
            if (row >= rows)
              return;
            int const d = int(index % (kHeadDim / kCols)) * kCols;
            using PartialVec = sycl::vec<float, kCols>;
            float maximum = std::numeric_limits<float>::lowest();
            float denominator = 0;
            float numerator[kCols]{};
            for (int base = 0; base < partitions; base += kBatch) {
              int const count =
                  partitions - base < kBatch ? partitions - base : kBatch;
              float maxima_batch[kBatch];
              float sums_batch[kBatch];
              PartialVec values[kBatch];
              CUTLASS_PRAGMA_UNROLL
              for (int j = 0; j < kBatch; ++j) {
                int64_t const stats_index = int64_t(base + j) * rows + row;
                if (j < count) {
                  maxima_batch[j] = maxima[stats_index];
                  sums_batch[j] = sums[stats_index];
                  values[j] = *reinterpret_cast<PartialVec const *>(
                      partial + stats_index * kHeadDim + d);
                } else {
                  maxima_batch[j] = std::numeric_limits<float>::lowest();
                  sums_batch[j] = 0;
                }
              }
              float batch_max = maximum;
              CUTLASS_PRAGMA_UNROLL
              for (int j = 0; j < kBatch; ++j) {
                batch_max = sycl::fmax(batch_max, maxima_batch[j]);
              }
              if (base > 0) {
                float const rescale = sycl::native::exp2(maximum - batch_max);
                denominator *= rescale;
                CUTLASS_PRAGMA_UNROLL
                for (int i = 0; i < kCols; ++i) {
                  numerator[i] *= rescale;
                }
              }
              maximum = batch_max;
              CUTLASS_PRAGMA_UNROLL
              for (int j = 0; j < kBatch; ++j) {
                if (j < count) {
                  float const weight =
                      sums_batch[j] *
                      sycl::native::exp2(maxima_batch[j] - maximum);
                  denominator += weight;
                  CUTLASS_PRAGMA_UNROLL
                  for (int i = 0; i < kCols; ++i) {
                    numerator[i] += float(values[j][i]) * weight;
                  }
                }
              }
            }
            sycl::vec<float, kCols> const scale =
                *reinterpret_cast<sycl::vec<float, kCols> const *>(scale_v + d);
            sycl::vec<uint16_t, kCols> packed;
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < kCols; ++i) {
              bfloat16_t const value(
                  denominator == 0 ? 0
                                   : numerator[i] * scale[i] / denominator);
              packed[i] = value.raw();
            }
            *reinterpret_cast<sycl::vec<uint16_t, kCols> *>(
                output + int64_t(row) * output_row_stride + d) = packed;
          }
        };
        deepklox::nd_launch_1d<
            Bsa64MergeKVPartitionsKernel<EarlyRescale, DisableKVPrefetch,
                                         TileValid>>(
            queue, size_t(seq_len_qo) * (kHeadDim / kCols),
            MergeKernel{
                static_cast<ElementO const *>(partial_output.data_ptr()),
                exp_sums.data_ptr<float>(),
                max_logits.data_ptr<float>(),
                scale_v, output, seq_len_qo, kv_partitions,
                output_row_stride});
      } else {
        auto window_params =
            BSAKernel::to_underlying_arguments(window, workspace_ptr);
        bsa::launch_bsa<BSAKernel>(queue, window_params);
      }
    }
  }
}

template <bool SageScale = false, bool EarlyRescale = true>
void bsa_attn_dispatch(
    const BsaPrep& prep, const BsaRouting& routing, at::Tensor& o,
    sycl::queue& queue, int heads, int seq_len_qo, int seq_len_kv,
    int device_id, const at::TensorOptions& byte_options, bool nhd,
    int output_heads,
    void const* q_override = nullptr, void const* k_override = nullptr,
    void const* v_override = nullptr, void* o_override = nullptr,
    bool optimize_runs = false) {
  bsa_attn<kComputeBlockSize, SageScale, EarlyRescale,
           /*DisableKVPrefetch=*/false>(
      prep, routing, o, queue, heads, seq_len_qo, seq_len_kv, device_id,
      byte_options, nhd, output_heads, q_override, k_override, v_override,
      o_override, optimize_runs);
}

/* K/V tile prefetch switch for the sparse walk. Prefetching one 8 KiB tile
   ahead pays off while a head's K surface stays resident in the ~32 MiB L2.
   Once a random mask makes the walk stream a larger surface, the prefetched
   tile is evicted before it is consumed and the prefetch only duplicates the
   DRAM traffic of an already bandwidth-bound walk. */
constexpr int64_t kBsa64PrefetchResidentBytes = int64_t(32) * 1024 * 1024;

bool bsa64_sparse_kv_prefetch(int64_t seq_len_kv, int max_blocks,
                              int kv_blocks, int kv_partitions = 1) {
  int64_t const kv_surface_bytes =
      cutlass::round_up(seq_len_kv, int64_t(kBlockSize)) * kHeadDim;
  return kv_surface_bytes <= kBsa64PrefetchResidentBytes * kv_partitions &&
         int64_t(max_blocks) * 100 < int64_t(kv_blocks) * 15;
}

template <bool SageScale, bool EarlyRescale, int DisableKVPrefetch>
void bsa_attn_dispatch_prefetch(
    const BsaPrep& prep, const BsaRouting& routing, at::Tensor& o,
    sycl::queue& queue, int heads, int seq_len_qo, int seq_len_kv,
    int device_id, const at::TensorOptions& byte_options, bool nhd,
    int output_heads, bool optimize_runs) {
  bsa_attn<kComputeBlockSize, SageScale, EarlyRescale, DisableKVPrefetch>(
      prep, routing, o, queue, heads, seq_len_qo, seq_len_kv, device_id,
      byte_options, nhd, output_heads, nullptr, nullptr, nullptr, nullptr,
      optimize_runs);
}

// KV partition count for the FP8 Q64 walk, with an explicit override.
int bsa64_kv_partition_count(bool sage_scale, const BsaPrep& prep,
                             const BsaRouting& routing, int seq_len_kv) {
  int kv_partitions = 1;
  if (char const *env = std::getenv("DEEPKLOX_BSA64_DEBUG_KV_PARTITIONS")) {
    char *end = nullptr;
    long const value = std::strtol(env, &end, 10);
    TORCH_CHECK(end != env && *end == '\0' && value >= 1 && value <= 64,
                "DEEPKLOX_BSA64_DEBUG_KV_PARTITIONS must be in [1, 64]");
    kv_partitions = int(value);
  } else if (sage_scale && routing.kv_blocks > 0) {
    int64_t const bytes_per_head =
        int64_t(prep.padded_q + 2 * prep.padded_kv) * kHeadDim;
    bool const dense_long =
        seq_len_kv >= 262144 &&
        int64_t(routing.max_blocks) * 100 >= int64_t(routing.kv_blocks) * 45;
    int64_t const kv_bytes_per_head = int64_t(2) * prep.padded_kv * kHeadDim;
    bool const huge_kv = kv_bytes_per_head > 128LL * 1024 * 1024;
    bool const wide_large_head =
        bytes_per_head > 100LL * 1024 * 1024 && routing.max_blocks >= 1280;
    // Random masks whose per-row walk streams far more K/V than cache holds
    // (dense rows at Skv >= 256K, >= 1280 selected blocks on > 100 MiB heads,
    // dense-enough rows of > 64 MiB K/V heads, or any row of a head whose
    // K/V alone exceeds 128 MiB) regain cache
    // reuse by splitting the KV range. Smaller walks stay cache-resident and
    // only pay the merge.
    constexpr int64_t kPartitionKVBytes = 32LL * 1024 * 1024;
    int const cache_sized_partitions = int(cute::min<int64_t>(
        64, cute::ceil_div(kv_bytes_per_head, kPartitionKVBytes)));
    // With the K prefetch and early V load an unsplit walk keeps up with a
    // split one for as long as one head's K/V stays cache-resident: up to
    // 100 MiB at any density, up to 128 MiB for rows selecting < 25% of
    // blocks and up to 160 MiB for rows selecting < 15%. It then saves the
    // partial outputs and the merge.
    int64_t const density_pct =
        int64_t(routing.max_blocks) * 100 / routing.kv_blocks;
    bool const unsplit_resident =
        kv_bytes_per_head <= 100LL * 1024 * 1024 ||
        (kv_bytes_per_head <= 128LL * 1024 * 1024 && density_pct < 25) ||
        (kv_bytes_per_head <= 160LL * 1024 * 1024 && density_pct < 15);
    if (unsplit_resident) {
      kv_partitions = 1;
    } else if (huge_kv && !dense_long &&
        kv_bytes_per_head <= 160LL * 1024 * 1024) {
      // Just past the threshold, a four-way split already keeps each walk
      // cache-resident and halves the per-workgroup setup and merge passes.
      kv_partitions = 4;
    } else if ((huge_kv && !dense_long) ||
               (!huge_kv && kv_bytes_per_head > 64LL * 1024 * 1024 &&
                int64_t(routing.max_blocks) * 100 >=
                    int64_t(routing.kv_blocks) * 18)) {
      // Sparser rows on larger heads, and rows selecting >= 18% of a
      // mid-size (64-128 MiB K/V) head: cache-sized (<= 32 MiB) KV ranges
      // keep the walk resident with fewer per-partition passes than eight.
      // Sparser rows on mid-size heads lose more to the merge than they gain.
      kv_partitions = cache_sized_partitions;
    } else if (dense_long || wide_large_head || huge_kv) {
      kv_partitions = 8;
    } else if (bytes_per_head > 160LL * 1024 * 1024) {
      // With the Schraudolph softmax, sparse rows on > 160 MiB heads still
      // outrun the cache; a two-way split restores reuse at a small merge
      // cost. When the split walk prefetches, cache-sized ranges pay for
      // their extra merge passes.
      kv_partitions = bsa64_sparse_kv_prefetch(
                          seq_len_kv, routing.max_blocks, routing.kv_blocks,
                          cache_sized_partitions)
                          ? cache_sized_partitions
                          : 2;
    }
  }
  return kv_partitions;
}

template <bool SageScale, bool EarlyRescale>
void bsa_attn_dispatch_prefetch_policy(
    bool kv_prefetch, const BsaPrep& prep, const BsaRouting& routing,
    at::Tensor& o, sycl::queue& queue, int heads, int seq_len_qo,
    int seq_len_kv, int device_id, const at::TensorOptions& byte_options,
    bool nhd, int output_heads, bool optimize_runs) {
  int kv_partitions =
      bsa64_kv_partition_count(SageScale, prep, routing, seq_len_kv);
  if (kv_partitions > 1) {
    kv_prefetch = bsa64_sparse_kv_prefetch(
        seq_len_kv, routing.max_blocks, routing.kv_blocks, kv_partitions);
    // Run-encoded rows ignore partition bounds; use the index-list walk.
    BsaRouting part_routing = routing;
    part_routing.runs = at::Tensor();
    auto run = [&](auto disable_prefetch) {
      bsa_attn<kComputeBlockSize, SageScale, EarlyRescale,
               decltype(disable_prefetch)::value, /*PartitionKV=*/true>(
          prep, part_routing, o, queue, heads, seq_len_qo, seq_len_kv, device_id,
          byte_options, nhd, output_heads, nullptr, nullptr, nullptr, nullptr,
          optimize_runs, kv_partitions);
    };
    if (kv_prefetch)
      run(std::integral_constant<int, 0>{});
    else
      run(std::integral_constant<int, 1>{});
    return;
  }
  if (kv_prefetch) {
    bsa_attn_dispatch_prefetch<SageScale, EarlyRescale, 0>(
        prep, routing, o, queue, heads, seq_len_qo, seq_len_kv, device_id,
        byte_options, nhd, output_heads, optimize_runs);
  } else {
    bsa_attn_dispatch_prefetch<SageScale, EarlyRescale, 2>(
        prep, routing, o, queue, heads, seq_len_qo, seq_len_kv, device_id,
        byte_options, nhd, output_heads, optimize_runs);
  }
}

constexpr int64_t kBsa64WorkingSetBytes = int64_t(384) * 1024 * 1024;
constexpr int64_t kBsa64SmallHeadBytes = int64_t(64) * 1024 * 1024;

int bsa64_head_window_size(int heads, int seq_len_qo, int seq_len_kv,
                           int64_t requested) {
  if (char const* override_group =
          std::getenv("DEEPKLOX_BSA64_DEBUG_HEAD_GROUP")) {
    char* end = nullptr;
    long const value = std::strtol(override_group, &end, 10);
    TORCH_CHECK(end != nullptr && *end == '\0' && value > 0,
                "DEEPKLOX_BSA64_DEBUG_HEAD_GROUP must be positive");
    return std::min(heads, int(value));
  }
  int64_t const padded_q =
      cutlass::round_up(int64_t(seq_len_qo), int64_t(kBlockSize));
  int64_t const padded_kv =
      cutlass::round_up(int64_t(seq_len_kv), int64_t(kBlockSize));
  int64_t const bytes_per_head =
      (padded_q + 2 * padded_kv) * kHeadDim;
  int64_t const int_heads = std::min(
      int64_t(std::numeric_limits<int>::max()) / (padded_q * kHeadDim),
      int64_t(std::numeric_limits<int>::max()) / (padded_kv * kHeadDim));
  TORCH_CHECK(int_heads > 0,
              "bsa64_attention: one head exceeds the kernel's 32-bit span");
  if (requested > 0) {
    TORCH_CHECK(requested <= int_heads,
                "bsa64_attention: head_chunk_size=", requested,
                " exceeds the kernel's 32-bit span; maximum is ", int_heads);
    return std::min<int64_t>(heads, requested);
  }

  int64_t automatic = heads;
  if (heads > 1 && bytes_per_head < kBsa64SmallHeadBytes) {
    automatic = 3;
  } else if (heads > 1) {
    automatic = std::max<int64_t>(
        1, std::min<int64_t>(2, kBsa64WorkingSetBytes / bytes_per_head));
  }
  return int(std::min<int64_t>(
      heads, std::min<int64_t>(automatic, int_heads)));
}

template <int RouteBlockSize, bool SageScale = false,
          bool EarlyRescale = true>
void bsa_attn_windowed(const BsaPrep& prep, const BsaRouting& routing,
                       at::Tensor& o, sycl::queue& queue, int heads,
                       int seq_len_qo, int seq_len_kv, int device_id,
                       const at::TensorOptions& byte_options, bool nhd,
                       int64_t requested_head_chunk_size,
                       void const* q_override = nullptr,
                       void const* k_override = nullptr,
                       void const* v_override = nullptr,
                       void* o_override = nullptr) {
  int const chunk_size = bsa64_head_window_size(
      heads, seq_len_qo, seq_len_kv, requested_head_chunk_size);
  int64_t const q_bytes_per_head =
      int64_t(prep.padded_q) * kHeadDim;
  int64_t const kv_bytes_per_head =
      int64_t(prep.padded_kv) * kHeadDim;

  for (int start = 0; start < heads; start += chunk_size) {
    int const count = std::min(chunk_size, heads - start);
    BsaPrep window = prep;
    window.q_quant = prep.q_quant.narrow(
        0, int64_t(start) * q_bytes_per_head,
        int64_t(count) * q_bytes_per_head);
    window.k_quant = prep.k_quant.narrow(
        0, int64_t(start) * kv_bytes_per_head,
        int64_t(count) * kv_bytes_per_head);
    window.v_quant = prep.v_quant.narrow(
        0, int64_t(start) * kv_bytes_per_head,
        int64_t(count) * kv_bytes_per_head);
    if constexpr (SageScale) {
      window.q_scale = prep.q_scale.narrow(0, start, count);
      window.k_scale = prep.k_scale.narrow(0, start, count);
      window.v_scale = prep.v_scale.narrow(0, start, count);
    }

    BsaRouting window_routing = routing;
    int64_t const row_start = int64_t(start) * routing.q_blocks;
    int64_t const row_count = int64_t(count) * routing.q_blocks;
    window_routing.indices = routing.indices.narrow(0, row_start, row_count);
    window_routing.counts = routing.counts.narrow(0, row_start, row_count);
    if (routing.runs.defined()) {
      window_routing.runs = routing.runs.narrow(0, row_start, row_count);
    }
    if (routing.tile_valid.defined() && routing.tile_valid.size(0) > 1) {
      window_routing.tile_valid = routing.tile_valid.narrow(0, start, count);
    }

    at::Tensor window_o =
        nhd ? o.narrow(2, start, count) : o.narrow(1, start, count);
    auto offset_const = [](void const* base, int64_t bytes) -> void const* {
      return base == nullptr
          ? nullptr
          : static_cast<void const*>(
                static_cast<uint8_t const*>(base) + bytes);
    };
    auto offset_mutable = [](void* base, int64_t bytes) -> void* {
      return base == nullptr
          ? nullptr
          : static_cast<void*>(static_cast<uint8_t*>(base) + bytes);
    };
    int64_t const output_elements =
        nhd ? int64_t(start) * kHeadDim
            : int64_t(start) * seq_len_qo * kHeadDim;
    bsa_attn<RouteBlockSize, SageScale, EarlyRescale>(
        window, window_routing, window_o, queue, count, seq_len_qo,
        seq_len_kv, device_id, byte_options, nhd, heads,
        offset_const(q_override, int64_t(start) * q_bytes_per_head),
        offset_const(k_override, int64_t(start) * kv_bytes_per_head),
        offset_const(v_override, int64_t(start) * kv_bytes_per_head),
        offset_mutable(o_override, output_elements * sizeof(bfloat16_t)));
  }
}

BsaRouting bsa_routing_from_metadata(const at::Tensor& indices,
                                     const at::Tensor& counts, int heads,
                                     int seq_len_qo, int seq_len_kv,
                                     int route_block_size) {
  int const q_blocks = cute::ceil_div(seq_len_qo, route_block_size);
  int const kv_blocks = cute::ceil_div(seq_len_kv, route_block_size);
  int64_t const rows = int64_t(heads) * q_blocks;
  TORCH_CHECK(indices.is_xpu() && counts.is_xpu() &&
                  indices.scalar_type() == at::kInt &&
                  counts.scalar_type() == at::kInt &&
                  indices.dim() == 2 && counts.dim() == 1 &&
                  indices.is_contiguous() && counts.is_contiguous(),
              "bsa64_attention: sparse indices/counts must be contiguous "
              "int32 XPU tensors with ranks 2 and 1");
  TORCH_CHECK(indices.size(0) == rows && counts.size(0) == rows &&
                  indices.size(1) > 0 &&
                  indices.size(1) <= kv_blocks,
              "bsa64_attention: sparse metadata must have shapes [H*Nq,Kmax] "
              "and [H*Nq] with 0 < Kmax <= Nkv");
  BsaRouting routing;
  routing.indices = indices;
  routing.counts = counts;
  routing.q_blocks = q_blocks;
  routing.kv_blocks = kv_blocks;
  routing.max_blocks = int(indices.size(1));
  routing.full = false;
  return routing;
}

BsaRouting expand_route256_routing(BsaRouting routing, int seq_len_qo,
                                   int seq_len_kv, sycl::queue& queue) {
  int const compute_q_blocks =
      cute::ceil_div(seq_len_qo, kComputeBlockSize);
  auto [counts, indices] = bsa::expand_route_metadata<4>(
      routing.counts, routing.indices,
      routing.q_blocks, compute_q_blocks,
      cute::ceil_div(seq_len_kv, kComputeBlockSize), queue);
  routing.counts = counts;
  routing.indices = indices;
  routing.runs = at::Tensor();
  routing.q_blocks = compute_q_blocks;
  routing.kv_blocks = cute::ceil_div(seq_len_kv, kComputeBlockSize);
  routing.max_blocks = int(indices.size(1));
  routing.full = false;
  return routing;
}

template <int RouteBlockSize>
void bsa_forward_metadata_into_impl(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& indices, const at::Tensor& counts, at::Tensor& o,
    bool nhd, int64_t head_chunk_size) {
  c10::DeviceGuard device_guard(q.device());
  auto xpu_stream = c10::xpu::getCurrentXPUStream(q.get_device());
  sycl::queue& queue = xpu_stream.queue();
  auto const [heads, sequence] = bsa_heads_sequence(q, nhd);
  auto const [heads_kv, seq_len_kv] = bsa_heads_sequence(k, nhd);
  (void)heads_kv;
  BsaRouting routing = bsa_routing_from_metadata(
      indices, counts, heads, sequence, seq_len_kv, RouteBlockSize);
  bsa_check_metadata(queue, routing, routing.kv_blocks, true);
  if constexpr (RouteBlockSize == 256) {
    routing = expand_route256_routing(std::move(routing), sequence, seq_len_kv,
                                      queue);
  }
  BsaPrep prep = bsa_prep(
      q, k, v, queue, heads, sequence, seq_len_kv, nhd, RouteBlockSize);
  bsa_attn_windowed<kComputeBlockSize>(
      prep, routing, o, queue, heads, sequence, seq_len_kv, q.get_device(),
      q.options().dtype(at::kByte), nhd, head_chunk_size);
}

void bsa_forward_metadata_into(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& indices, const at::Tensor& counts, at::Tensor& o,
    bool nhd, int64_t head_chunk_size, int route_block_size) {
  check_fp8_route_block_size(route_block_size);
  if (route_block_size == 64) {
    bsa_forward_metadata_into_impl<64>(
        q, k, v, indices, counts, o, nhd, head_chunk_size);
  } else {
    bsa_forward_metadata_into_impl<256>(
        q, k, v, indices, counts, o, nhd, head_chunk_size);
  }
}

// Full pipeline: prep + routing + BSA attention writing BF16 directly into `o`.
template <int RouteBlockSize>
void bsa_forward_into_impl(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    at::Tensor& o, bool nhd, double sparsity, int64_t head_chunk_size,
    std::optional<std::array<int, 3>> scale_exponents,
    bool optimize_runs, bool route_optimized, bool validate_metadata) {
  c10::DeviceGuard device_guard(q.device());
  auto xpu_stream = c10::xpu::getCurrentXPUStream(q.get_device());
  sycl::queue& queue = xpu_stream.queue();
  auto const [heads, sequence] = bsa_heads_sequence(q, nhd);
  auto const [heads_kv, seq_len_kv] = bsa_heads_sequence(k, nhd);
  (void)heads_kv;
  int const device_id = q.get_device();
  auto const float_options = q.options().dtype(at::kFloat);

  BsaPrep prep = bsa_prep(q, k, v, queue, heads, sequence, seq_len_kv, nhd,
                          RouteBlockSize, scale_exponents);
  double const ratio = bsa_sparsity(sparsity);
  BsaRouting routing = build_bsa_routing(queue, q, k, heads, sequence,
                                         seq_len_kv, ratio, nhd, float_options,
                                         RouteBlockSize, route_optimized);
  // Route-256 expansion below discards runs, so only encode them for 64.
  if (optimize_runs && RouteBlockSize != 256) {
    finalize_routing_runs(
        routing, int(routing.counts.numel()), routing.max_blocks);
  }
  bsa_check_metadata(queue, routing, routing.kv_blocks, false,
                     validate_metadata);
  if constexpr (RouteBlockSize == 256) {
    routing = expand_route256_routing(std::move(routing), sequence, seq_len_kv,
                                      queue);
  }
  bsa_attn_windowed<kComputeBlockSize>(
      prep, routing, o, queue, heads, sequence, seq_len_kv, device_id,
      q.options().dtype(at::kByte), nhd, head_chunk_size);
}

void bsa_forward_into(const at::Tensor& q, const at::Tensor& k,
                      const at::Tensor& v, at::Tensor& o, bool nhd,
                      double sparsity, int64_t head_chunk_size,
                      int route_block_size,
                      std::optional<std::array<int, 3>> scale_exponents =
                          std::nullopt,
                      bool optimize_runs = false,
                      bool route_optimized = true,
                      bool validate_metadata = true) {
  check_fp8_route_block_size(route_block_size);
  if (route_block_size == 64) {
    bsa_forward_into_impl<64>(
        q, k, v, o, nhd, sparsity, head_chunk_size, scale_exponents,
        optimize_runs, route_optimized, validate_metadata);
  } else {
    bsa_forward_into_impl<256>(
        q, k, v, o, nhd, sparsity, head_chunk_size, scale_exponents,
        optimize_runs, route_optimized, validate_metadata);
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Public entry points (names declared in flash_api.cpp).
// ---------------------------------------------------------------------------
at::Tensor bsa64_encode_runs(const at::Tensor& counts,
                             const at::Tensor& indices) {
  TORCH_CHECK(counts.is_xpu() && indices.is_xpu() &&
                  counts.device() == indices.device(),
              "bsa64 run encoding requires counts and indices on one XPU");
  TORCH_CHECK(counts.scalar_type() == at::kInt && counts.is_contiguous() &&
                  counts.dim() == 1,
              "bsa64 run encoding requires contiguous int32 counts");
  TORCH_CHECK(indices.scalar_type() == at::kInt && indices.is_contiguous() &&
                  indices.dim() == 2 && indices.size(0) == counts.numel() &&
                  indices.size(1) > 0,
              "bsa64 run encoding requires contiguous int32 indices "
              "[len(counts), capacity]");
  c10::DeviceGuard device_guard(counts.device());
  auto xpu_stream = c10::xpu::getCurrentXPUStream(counts.get_device());
  BsaRouting routing;
  routing.counts = counts;
  routing.indices = indices;
  routing.max_blocks = int(indices.size(1));
  return encode_routing_runs_device(routing, xpu_stream.queue());
}

// Whether the caller should sort block_sizes short tiles last for this shape.
bool bsa64_short_tiles_last(int64_t seq_len_qo, int64_t seq_len_kv,
                            int64_t max_blocks) {
  if (!bsa64_short_tiles_enabled()) return false;
  BsaPrep prep;
  prep.padded_q = int(cutlass::round_up(seq_len_qo, int64_t(kComputeBlockSize)));
  prep.padded_kv = int(cutlass::round_up(seq_len_kv, int64_t(kComputeBlockSize)));
  BsaRouting routing;
  routing.kv_blocks = int(cute::ceil_div(seq_len_kv, int64_t(kComputeBlockSize)));
  routing.max_blocks = int(max_blocks);
  return bsa64_kv_partition_count(true, prep, routing, int(seq_len_kv)) > 1;
}

// Remap ascending index rows through `inverse` (old tile -> new tile) and
// stable-partition each row into [new < full_tiles..., new >= full_tiles...],
// so rows stay ascending when full tiles precede the short ones in K/V.
at::Tensor bsa64_short_tiles_remap(const at::Tensor& counts,
                                   const at::Tensor& indices,
                                   const at::Tensor& inverse,
                                   int64_t full_tiles) {
  TORCH_CHECK(counts.is_xpu() && indices.device() == counts.device() &&
                  inverse.device() == counts.device(),
              "bsa64 short-tile remap requires tensors on one XPU");
  TORCH_CHECK(counts.scalar_type() == at::kInt && counts.is_contiguous() &&
                  counts.dim() == 1 && indices.scalar_type() == at::kInt &&
                  indices.is_contiguous() && indices.dim() == 2 &&
                  indices.size(0) == counts.numel() && indices.size(1) > 0 &&
                  inverse.scalar_type() == at::kInt &&
                  inverse.is_contiguous() && inverse.dim() == 1,
              "bsa64 short-tile remap requires int32 counts [rows], "
              "indices [rows, capacity] and inverse [tiles]");
  c10::DeviceGuard device_guard(counts.device());
  sycl::queue& queue =
      c10::xpu::getCurrentXPUStream(counts.get_device()).queue();
  auto remapped = at::empty_like(indices);
  struct Kernel {
    int const* counts;
    int const* indices;
    int const* inverse;
    int* out;
    int capacity;
    int full_tiles;
    void operator()(sycl::nd_item<1> item) const {
      constexpr int kLanes = 32;
      auto group = item.get_group();
      int64_t const row = int64_t(item.get_group(0));
      int const lane = int(item.get_local_id(0));
      int const count = sycl::clamp(counts[row], 0, capacity);
      int const* in = indices + row * capacity;
      int* dst = out + row * capacity;
      int full = 0;
      for (int slot = lane; slot < count; slot += kLanes)
        full += inverse[in[slot]] < full_tiles;
      int full_offset = 0;
      int short_offset = sycl::reduce_over_group(group, full, sycl::plus<int>{});
      for (int start = 0; start < count; start += kLanes) {
        int const slot = start + lane;
        int const tile = slot < count ? inverse[in[slot]] : 0;
        int const is_full = slot < count && tile < full_tiles;
        int const is_short = slot < count && tile >= full_tiles;
        int const full_rank =
            sycl::exclusive_scan_over_group(group, is_full, sycl::plus<int>{});
        int const short_rank = sycl::exclusive_scan_over_group(
            group, is_short, sycl::plus<int>{});
        if (is_full)
          dst[full_offset + full_rank] = tile;
        if (is_short)
          dst[short_offset + short_rank] = tile;
        full_offset += sycl::reduce_over_group(group, is_full, sycl::plus<int>{});
        short_offset +=
            sycl::reduce_over_group(group, is_short, sycl::plus<int>{});
      }
      for (int slot = count + lane; slot < capacity; slot += kLanes)
        dst[slot] = in[slot];
    }
  };
  int64_t const rows = counts.numel();
  deepklox::nd_launch<Bsa64ShortTilesRemapKernel>(
      queue, sycl::nd_range<1>(size_t(rows) * 32, 32),
      Kernel{counts.data_ptr<int>(), indices.data_ptr<int>(),
             inverse.data_ptr<int>(), remapped.data_ptr<int>(),
             int(indices.size(1)), int(full_tiles)});
  return remapped;
}

std::vector<at::Tensor> bsa64_prepare(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    bool nhd, double sparsity, bool route_optimized,
    int64_t route_block_size) {
  TORCH_CHECK(validate_bsa(q, nhd) && validate_bsa(k, nhd) &&
                  validate_bsa(v, nhd),
              "bsa64_prepare requires BF16 XPU rank-4 Q/K/V");
  TORCH_CHECK(q.device() == k.device() && q.device() == v.device(),
              "bsa64_prepare requires Q/K/V on the same XPU device");
  int const head_dim = nhd ? 2 : 1;
  TORCH_CHECK(q.size(0) == 1 && k.size(0) == 1 && v.size(0) == 1,
              "bsa64_prepare supports B=1 only");
  TORCH_CHECK(k.sizes() == v.sizes() &&
                  q.size(head_dim) == k.size(head_dim) &&
                  q.size(3) == k.size(3) && q.size(3) == kHeadDim,
              "bsa64_prepare requires matching heads, matching K/V, and D=128");
  TORCH_CHECK(q.size(nhd ? 1 : 2) > 0 && k.size(nhd ? 1 : 2) > 0 &&
                  q.size(head_dim) > 0,
              "bsa64_prepare requires positive H, Sq, and Skv");
  c10::DeviceGuard device_guard(q.device());
  auto xpu_stream = c10::xpu::getCurrentXPUStream(q.get_device());
  sycl::queue& queue = xpu_stream.queue();
  auto const [heads, sequence] = bsa_heads_sequence(q, nhd);
  auto const [heads_k, sequence_kv] = bsa_heads_sequence(k, nhd);
  TORCH_CHECK(heads == heads_k && k.sizes() == v.sizes(),
              "bsa64_prepare requires matching Q/K/V heads and K/V shapes");
  check_fp8_route_block_size(int(route_block_size));
  BsaPrep prep = bsa_prep(
      q, k, v, queue, heads, sequence, sequence_kv, nhd,
      int(route_block_size));
  BsaRouting routing = build_bsa_routing(
      queue, q, k, heads, sequence, sequence_kv, bsa_sparsity(sparsity), nhd,
      q.options().dtype(at::kFloat), int(route_block_size), route_optimized);
  auto scales = at::tensor(
      {prep.scale_q, prep.scale_k, prep.scale_v},
      at::TensorOptions().dtype(at::kFloat).device(at::kCPU));
  return {prep.q_quant, prep.k_quant, prep.v_quant,
          routing.counts, routing.indices, scales};
}

namespace {

std::pair<BsaPrep, BsaRouting> bsa64_prepared_args(
    const at::Tensor& q_quant, const at::Tensor& k_quant,
    const at::Tensor& v_quant, const at::Tensor& counts,
    const at::Tensor& indices, const at::Tensor& o, bool nhd,
    int64_t seq_len_kv, double scale_q, double scale_k, double scale_v,
    int route_block_size, int compute_block_size) {
  check_fp8_route_block_size(route_block_size);
  TORCH_CHECK(compute_block_size > 0,
              "bsa64 prepared compute block size must be positive");
  TORCH_CHECK(q_quant.is_xpu() && k_quant.is_xpu() && v_quant.is_xpu(),
              "bsa64 prepared Q/K/V must be XPU tensors");
  TORCH_CHECK(q_quant.device() == k_quant.device() &&
                  q_quant.device() == v_quant.device() &&
                  q_quant.device() == counts.device() &&
                  q_quant.device() == indices.device() &&
                  q_quant.device() == o.device(),
              "bsa64 prepared tensors must be on the same XPU device");
  TORCH_CHECK(q_quant.scalar_type() == at::kByte &&
                  k_quant.scalar_type() == at::kByte &&
                  v_quant.scalar_type() == at::kByte &&
                  q_quant.is_contiguous() && k_quant.is_contiguous() &&
                  v_quant.is_contiguous() && q_quant.dim() == 1 &&
                  k_quant.dim() == 1 && v_quant.dim() == 1,
              "bsa64 prepared Q/K/V must be contiguous flat uint8 E4M3 buffers");
  TORCH_CHECK(o.is_xpu() && o.scalar_type() == at::kBFloat16 &&
                  o.is_contiguous() && o.dim() == 4 && o.size(0) == 1 &&
                  o.size(3) == kHeadDim,
              "bsa64 prepared output must be contiguous BF16 [1,H,S,128] "
              "or [1,S,H,128]");
  TORCH_CHECK(seq_len_kv > 0 && seq_len_kv <= std::numeric_limits<int>::max(),
              "bsa64 prepared Skv must be a positive int32 value");
  int64_t const heads = o.size(nhd ? 2 : 1);
  int64_t const seq_len_qo = o.size(nhd ? 1 : 2);
  int64_t const padded_q =
      cutlass::round_up(seq_len_qo, int64_t(compute_block_size));
  int64_t const padded_kv =
      cutlass::round_up(seq_len_kv, int64_t(compute_block_size));
  TORCH_CHECK(heads > 0 && seq_len_qo > 0,
              "bsa64 prepared H and Sq must be positive");
  TORCH_CHECK(q_quant.numel() == heads * padded_q * kHeadDim &&
                  k_quant.numel() == heads * padded_kv * kHeadDim &&
                  v_quant.numel() == heads * padded_kv * kHeadDim,
              "bsa64 prepared Q/K/V buffer sizes do not match H/Sq/Skv");
  TORCH_CHECK(padded_q * heads * kHeadDim <= std::numeric_limits<int>::max() &&
                  padded_kv * heads * kHeadDim <=
                      std::numeric_limits<int>::max(),
              "bsa64 prepared operands exceed the kernel's 32-bit span");
  int64_t const q_blocks = cute::ceil_div(seq_len_qo, int64_t(route_block_size));
  int64_t const kv_blocks = cute::ceil_div(seq_len_kv, int64_t(route_block_size));
  TORCH_CHECK(counts.scalar_type() == at::kInt && counts.is_contiguous() &&
                  counts.dim() == 1 && counts.numel() == heads * q_blocks,
              "bsa64 prepared counts must be contiguous int32 "
              "[H*ceil(Sq/block_size)]");
  TORCH_CHECK(indices.scalar_type() == at::kInt && indices.is_contiguous() &&
                  indices.dim() == 2 &&
                  indices.size(0) == heads * q_blocks &&
                  indices.size(1) > 0 && indices.size(1) <= kv_blocks,
              "bsa64 prepared indices must be contiguous int32 "
              "[H*ceil(Sq/block_size), capacity]");
  TORCH_CHECK(std::isfinite(scale_q) && scale_q > 0.0 &&
                  std::isfinite(scale_k) && scale_k > 0.0 &&
                  std::isfinite(scale_v) && scale_v > 0.0,
              "bsa64 prepared descales must be finite and positive");

  BsaPrep prep;
  prep.q_quant = q_quant;
  prep.k_quant = k_quant;
  prep.v_quant = v_quant;
  prep.scale_q = float(scale_q);
  prep.scale_k = float(scale_k);
  prep.scale_v = float(scale_v);
  prep.padded_q = int(padded_q);
  prep.padded_kv = int(padded_kv);

  BsaRouting routing;
  routing.counts = counts;
  routing.indices = indices;
  routing.q_blocks = int(q_blocks);
  routing.kv_blocks = int(kv_blocks);
  routing.max_blocks = int(indices.size(1));
  routing.full = false;
  return {std::move(prep), std::move(routing)};
}

}  // namespace

void bsa64_attn_prepared(
    const at::Tensor& q_quant, const at::Tensor& k_quant,
    const at::Tensor& v_quant, const at::Tensor& counts,
    const at::Tensor& indices, at::Tensor& o, bool nhd, int64_t seq_len_kv,
    double scale_q, double scale_k, double scale_v,
    int64_t route_block_size) {
  c10::DeviceGuard device_guard(q_quant.device());
  auto [prep, routing] = bsa64_prepared_args(
      q_quant, k_quant, v_quant, counts, indices, o, nhd, seq_len_kv,
      scale_q, scale_k, scale_v, int(route_block_size),
      int(route_block_size));
  auto xpu_stream = c10::xpu::getCurrentXPUStream(q_quant.get_device());
  sycl::queue& queue = xpu_stream.queue();
  auto const [heads, seq_len_qo] = bsa_heads_sequence(o, nhd);
  if (route_block_size == 256) {
    routing = expand_route256_routing(
        std::move(routing), int(seq_len_qo), int(seq_len_kv), queue);
  }
  bsa_attn_dispatch<false>(
      prep, routing, o, queue, heads, seq_len_qo, int(seq_len_kv),
      q_quant.get_device(), q_quant.options(), nhd, heads);
}

double bsa64_prepared_benchmark(
    const at::Tensor& q_quant, const at::Tensor& k_quant,
    const at::Tensor& v_quant, const at::Tensor& counts,
    const at::Tensor& indices, at::Tensor& o, int64_t warmup,
    int64_t iterations, bool nhd, int64_t seq_len_kv,
    double scale_q, double scale_k, double scale_v) {
  TORCH_CHECK(warmup >= 0 && iterations > 0,
              "bsa64 prepared benchmark requires warmup >= 0, iterations > 0");
  c10::DeviceGuard device_guard(q_quant.device());
  auto [prep, routing] = bsa64_prepared_args(
      q_quant, k_quant, v_quant, counts, indices, o, nhd, seq_len_kv,
      scale_q, scale_k, scale_v, kDefaultRouteBlockSize,
      kDefaultRouteBlockSize);
  auto xpu_stream = c10::xpu::getCurrentXPUStream(q_quant.get_device());
  sycl::queue& queue = xpu_stream.queue();
  auto const [heads, seq_len_qo] = bsa_heads_sequence(o, nhd);
  for (int64_t i = 0; i < warmup; ++i) {
    bsa_attn<kDefaultRouteBlockSize, false>(
        prep, routing, o, queue, heads, seq_len_qo, int(seq_len_kv),
        q_quant.get_device(), q_quant.options(), nhd, heads);
  }
  queue.wait();
  auto t0 = std::chrono::high_resolution_clock::now();
  for (int64_t i = 0; i < iterations; ++i) {
    bsa_attn<kDefaultRouteBlockSize, false>(
        prep, routing, o, queue, heads, seq_len_qo, int(seq_len_kv),
        q_quant.get_device(), q_quant.options(), nhd, heads);
  }
  queue.wait();
  auto t1 = std::chrono::high_resolution_clock::now();
  return double(std::chrono::duration_cast<std::chrono::microseconds>(
                    t1 - t0).count()) /
         (double(iterations) * 1000.0);
}

namespace {

void bsa64_attach_sage_scales(
    BsaPrep& prep, const at::Tensor& q_scale, const at::Tensor& k_scale,
    const at::Tensor& v_scale, const at::Tensor& o, bool nhd,
    int64_t seq_len_kv) {
  int64_t const heads = o.size(nhd ? 2 : 1);
  int64_t const seq_len_q = o.size(nhd ? 1 : 2);
  for (auto const& scale : {q_scale, k_scale, v_scale}) {
    TORCH_CHECK(scale.is_xpu() && scale.scalar_type() == at::kFloat &&
                    scale.is_contiguous() && scale.device() == o.device(),
                "bsa64 Sage scales must be contiguous FP32 tensors on the "
                "output XPU device");
  }
  TORCH_CHECK(q_scale.sizes() == at::IntArrayRef({heads, seq_len_q}),
              "bsa64 Sage Q scale must have shape [H, Sq]");
  TORCH_CHECK(
      k_scale.sizes() ==
          at::IntArrayRef({heads, cute::ceil_div(seq_len_kv, int64_t(16))}),
      "bsa64 Sage K scale must have shape [H, ceil(Skv/16)]");
  TORCH_CHECK(v_scale.sizes() == at::IntArrayRef({heads, kHeadDim}),
              "bsa64 Sage V scale must have shape [H, 128]");
  prep.q_scale = q_scale;
  prep.k_scale = k_scale;
  prep.v_scale = v_scale;
}

}  // namespace

std::vector<at::Tensor> bsa64_prepare_sage_qrow_k16(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, bool nhd,
    int64_t compute_block_size, const std::optional<at::Tensor>& tile_dest) {
  TORCH_CHECK(validate_bsa(q, nhd) && validate_bsa(k, nhd) &&
                  validate_bsa(v, nhd) && q.is_contiguous() &&
                  k.is_contiguous() && v.is_contiguous(),
              "bsa64 Sage preparation requires contiguous BF16 XPU Q/K/V");
  int const head_axis = nhd ? 2 : 1;
  int const sequence_axis = nhd ? 1 : 2;
  TORCH_CHECK(q.size(0) == 1 && k.size(0) == 1 && v.size(0) == 1 &&
                  q.size(head_axis) == k.size(head_axis) &&
                  k.sizes() == v.sizes() &&
                  q.size(3) == kHeadDim,
              "bsa64 Sage preparation requires B=1, matching heads, K=V, D=128");
  c10::DeviceGuard device_guard(q.device());
  check_fp8_route_block_size(int(compute_block_size));
  int const heads = int(q.size(head_axis));
  int const sq = int(q.size(sequence_axis));
  int const skv = int(k.size(sequence_axis));
  int const q_padded =
      cute::ceil_div(sq, int(compute_block_size)) * int(compute_block_size);
  int const kv_padded =
      cute::ceil_div(skv, int(compute_block_size)) * int(compute_block_size);
  int const* tile_dest_ptr = nullptr;
  if (tile_dest.has_value()) {
    // Old -> new 64-token K/V tile map; full tiles only move, so the K16
    // scale blocks and the natural tail tile stay in range.
    TORCH_CHECK(compute_block_size == kComputeBlockSize &&
                    tile_dest->device() == q.device() &&
                    tile_dest->scalar_type() == at::kInt &&
                    tile_dest->is_contiguous() && tile_dest->dim() == 1 &&
                    tile_dest->numel() ==
                        cute::ceil_div(skv, kComputeBlockSize),
                "bsa64 Sage tile_dest must be int32 [ceil(Skv/64)] on the "
                "Q/K/V device");
    tile_dest_ptr = tile_dest->data_ptr<int>();
  }
  auto byte_opts = q.options().dtype(at::kByte);
  auto float_opts = q.options().dtype(at::kFloat);
  auto make_packed = [&](int rows, int padded) {
    return rows == padded
        ? at::empty({heads, padded, kHeadDim}, byte_opts)
        : at::zeros({heads, padded, kHeadDim}, byte_opts);
  };
  auto q_quant = make_packed(sq, q_padded);
  auto k_quant = make_packed(skv, kv_padded);
  auto v_quant = make_packed(skv, kv_padded);
  auto q_scale = at::empty({heads, sq}, float_opts);
  auto k_scale = at::empty({heads, cute::ceil_div(skv, 16)}, float_opts);
  auto v_scale = at::empty({heads, kHeadDim}, float_opts);
  auto k_mean = at::empty({heads, kHeadDim}, float_opts);
  auto k_partial = at::empty(
      {heads, cute::ceil_div(skv, 256), kHeadDim}, float_opts);
  auto v_max = at::empty({heads, kHeadDim}, float_opts);

  auto xpu_stream = c10::xpu::getCurrentXPUStream(q.get_device());
  sycl::queue& queue = xpu_stream.queue();
  using T = sycl::ext::oneapi::bfloat16;
  bool const token_major_prepare =
      nhd && q.stride(head_axis) == kHeadDim &&
      k.stride(head_axis) == kHeadDim &&
      v.stride(head_axis) == kHeadDim &&
      q.stride(sequence_axis) == int64_t(heads) * kHeadDim &&
      k.stride(sequence_axis) == int64_t(heads) * kHeadDim &&
      v.stride(sequence_axis) == int64_t(heads) * kHeadDim;

  // Overlap Q/K/V preparation using side queues cached per device, so each
  // call submits work in the context of the GPU that owns its tensors.
  struct SideQueues {
    sycl::queue q1;
    sycl::queue q2;
    sycl::queue q3;
  };
  auto& side_queues = [&]() -> SideQueues& {
    static std::mutex mutex;
    static std::unordered_map<int, std::unique_ptr<SideQueues>> by_device;
    std::lock_guard<std::mutex> lock(mutex);
    auto& slot = by_device[int(q.get_device())];
    if (!slot) {
      slot.reset(new SideQueues{
          sycl::queue{queue.get_context(), queue.get_device(),
                      sycl::property::queue::in_order{}},
          sycl::queue{queue.get_context(), queue.get_device(),
                      sycl::property::queue::in_order{}},
          sycl::queue{queue.get_context(), queue.get_device(),
                      sycl::property::queue::in_order{}}});
    }
    return *slot;
  }();
  sycl::queue& side_q1 = side_queues.q1;
  sycl::queue& side_q2 = side_queues.q2;
  sycl::queue& side_q3 = side_queues.q3;

  // Side queues must wait for the caller queue's padded-output initialization.
  sycl::event alloc_fence = queue.ext_oneapi_submit_barrier();
  side_q1.submit([&](sycl::handler& h) { h.depends_on(alloc_fence); });
  side_q2.submit([&](sycl::handler& h) { h.depends_on(alloc_fence); });
  side_q3.submit([&](sycl::handler& h) { h.depends_on(alloc_fence); });

  bsa::sage_quant::launch_q<T>(
      side_q3, reinterpret_cast<T const*>(q.data_ptr()),
      q_quant.data_ptr<uint8_t>(), q_scale.data_ptr<float>(), heads, sq,
      q_padded, q.stride(head_axis), q.stride(sequence_axis),
      token_major_prepare);
  bsa::sage_quant::launch_k16<T>(
      side_q1, reinterpret_cast<T const*>(k.data_ptr()),
      k_quant.data_ptr<uint8_t>(), k_scale.data_ptr<float>(),
      k_mean.data_ptr<float>(), k_partial.data_ptr<float>(),
      heads, skv, kv_padded,
      k.stride(head_axis), k.stride(sequence_axis), token_major_prepare,
      tile_dest_ptr);
  bsa::sage_kv_quant::launch_kvquant<T>(
      side_q2, nullptr, reinterpret_cast<T const*>(v.data_ptr()), nullptr,
      v_quant.data_ptr<uint8_t>(), nullptr,
      v_scale.data_ptr<float>(), nullptr,
      v_max.data_ptr<float>(), heads, skv, kHeadDim, kv_padded,
      k.stride(head_axis), k.stride(sequence_axis), token_major_prepare,
      tile_dest_ptr);

  // Attention on the caller queue waits for all three quantization chains.
  sycl::event k_done = side_q1.ext_oneapi_submit_barrier();
  sycl::event v_done = side_q2.ext_oneapi_submit_barrier();
  sycl::event q_done = side_q3.ext_oneapi_submit_barrier();
  queue.submit(
      [&](sycl::handler& h) { h.depends_on({q_done, k_done, v_done}); });
  return {q_quant.flatten(), k_quant.flatten(), v_quant.flatten(),
          q_scale, k_scale, v_scale};
}

double bsa64_prepare_sage_qrow_k16_benchmark(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    int64_t warmup, int64_t iterations) {
  TORCH_CHECK(warmup >= 0 && iterations > 0, "invalid benchmark iterations");
  auto outputs = bsa64_prepare_sage_qrow_k16(
      q, k, v, false, kDefaultRouteBlockSize, std::nullopt);
  int const heads = int(q.size(1)), sq = int(q.size(2)), skv = int(k.size(2));
  int const qp = cute::ceil_div(sq, kBlockSize) * kBlockSize;
  int const kp = cute::ceil_div(skv, kBlockSize) * kBlockSize;
  auto opts = q.options().dtype(at::kFloat);
  auto k_mean = at::empty({heads, kHeadDim}, opts);
  auto k_partial = at::empty(
      {heads, cute::ceil_div(skv, 256), kHeadDim}, opts);
  auto v_max = at::empty({heads, kHeadDim}, opts);
  auto stream = c10::xpu::getCurrentXPUStream(q.get_device());
  sycl::queue& queue = stream.queue();
  queue.wait();
  auto launch = [&] {
    using T = sycl::ext::oneapi::bfloat16;
    bsa::sage_quant::launch_q<T>(
        queue, reinterpret_cast<T const*>(q.data_ptr()),
        outputs[0].data_ptr<uint8_t>(), outputs[3].data_ptr<float>(),
        heads, sq, qp);
    bsa::sage_quant::launch_k16<T>(
        queue, reinterpret_cast<T const*>(k.data_ptr()),
        outputs[1].data_ptr<uint8_t>(), outputs[4].data_ptr<float>(),
        k_mean.data_ptr<float>(), k_partial.data_ptr<float>(), heads, skv, kp);
    bsa::sage_kv_quant::launch_kvquant<T>(
        queue, nullptr, reinterpret_cast<T const*>(v.data_ptr()),
        nullptr, outputs[2].data_ptr<uint8_t>(),
        nullptr, outputs[5].data_ptr<float>(),
        nullptr, v_max.data_ptr<float>(), heads, skv,
        kHeadDim, kp);
  };
  for (int64_t i = 0; i < warmup; ++i) launch();
  queue.wait();
  auto start = std::chrono::high_resolution_clock::now();
  for (int64_t i = 0; i < iterations; ++i) launch();
  queue.wait();
  auto stop = std::chrono::high_resolution_clock::now();
  // double(iterations): `iterations * 1000.0` narrows int64_t to double
  // implicitly (bugprone-narrowing-conversions); make the intent explicit.
  return double(std::chrono::duration_cast<std::chrono::microseconds>(
                    stop - start).count()) /
         (double(iterations) * 1000.0);
}

void bsa64_attn_prepared_sage(
    const at::Tensor& q_quant, const at::Tensor& k_quant,
    const at::Tensor& v_quant, const at::Tensor& q_scale,
    const at::Tensor& k_scale, const at::Tensor& v_scale,
    const at::Tensor& counts, const at::Tensor& indices, at::Tensor& o,
    bool nhd, int64_t seq_len_kv, bool optimize_runs,
    bool validate_metadata, int64_t route_block_size,
    int64_t compute_block_size,
    const std::optional<at::Tensor>& encoded_runs,
    const std::optional<at::Tensor>& tile_valid) {
  check_fp8_route_block_size(int(route_block_size));
  int const native_block_size = compute_block_size > 0
      ? int(compute_block_size)
      : (route_block_size == 256 ? kComputeBlockSize
                                 : int(route_block_size));
  c10::DeviceGuard device_guard(q_quant.device());
  auto [prep, routing] = bsa64_prepared_args(
      q_quant, k_quant, v_quant, counts, indices, o, nhd, seq_len_kv,
      1.0, 1.0, 1.0, int(route_block_size), native_block_size);
  bsa64_attach_sage_scales(
      prep, q_scale, k_scale, v_scale, o, nhd, seq_len_kv);
  auto xpu_stream = c10::xpu::getCurrentXPUStream(q_quant.get_device());
  sycl::queue& queue = xpu_stream.queue();
  auto const [heads, seq_len_qo] = bsa_heads_sequence(o, nhd);
  // Python validates caller-owned metadata once and caches the tensor
  // signature; repeated prepared calls pass validate_metadata=false.
  if (validate_metadata)
    bsa_check_metadata(queue, routing, routing.kv_blocks, /*required=*/true);
  bool const use_runs = optimize_runs && route_block_size <= 128;
  if (use_runs) {
    if (encoded_runs.has_value()) {
      auto const& runs = *encoded_runs;
      TORCH_CHECK(runs.is_xpu() && runs.device() == counts.device() &&
                      runs.scalar_type() == at::kInt && runs.is_contiguous() &&
                      runs.dim() == 2 &&
                      runs.size(0) == routing.counts.numel() &&
                      runs.size(1) == 3,
                  "bsa64 prepared runs must be contiguous int32 [rows, 3] "
                  "on the input device");
      routing.runs = runs;
    } else {
      encode_routing_runs_device(routing, queue);
    }
  }
  if (route_block_size == 256) {
    routing = expand_route256_routing(
        std::move(routing), int(seq_len_qo), int(seq_len_kv), queue);
  }
  if (tile_valid.has_value()) {
    TORCH_CHECK(native_block_size == kComputeBlockSize &&
                    tile_valid->device() == counts.device(),
                "bsa64 prepared tile_valid requires 64-token compute tiles "
                "on the input device");
    routing.tile_valid = *tile_valid;
    bool const sorted_tiles =
        bsa64_short_tiles_enabled() && tile_valid->size(0) == 1 &&
        bsa64_kv_partition_count(true, prep, routing, int(seq_len_kv)) > 1;
    if (sorted_tiles) {
      // Count the leading full tiles shared by every row (short tiles were
      // permuted to the end by the caller); one small host copy.
      auto const host = tile_valid->to(at::kCPU);
      int const tiles = int(host.size(1));
      int const *values = host.data_ptr<int>();
      int prefix = 0;
      while (prefix < tiles && values[prefix] == kComputeBlockSize)
        ++prefix;
      // Only trust the prefix if the caller sorted the interior tiles.
      for (int t = prefix; t + 1 < tiles; ++t) {
        if (values[t] == kComputeBlockSize) {
          prefix = 0;
          break;
        }
      }
      routing.full_tiles = prefix;
    }
  }
  // Dense rows (selected fraction >= ~0.5) retain the shorter per-VTile
  // rescale; sparser rows use the full-accumulator rescale that shortens the
  // remaining PV critical path. The +1 makes exact 0.5 select the base path
  // when kv_blocks is odd.
  bool use_base_mainloop =
      routing.max_blocks * 2 + 1 >= routing.kv_blocks;
  bool kv_prefetch = bsa64_sparse_kv_prefetch(
      seq_len_kv, routing.max_blocks, routing.kv_blocks);
  // KV-partitioned random-mask walks restart the accumulator per partition;
  // the base rescale is the faster variant there at every density.
  int const partitions =
      bsa64_kv_partition_count(true, prep, routing, int(seq_len_kv));
  if (partitions > 1)
    use_base_mainloop = true;
  if (partitions == 1 && route_block_size == kComputeBlockSize &&
      int64_t(routing.max_blocks) * 100 < int64_t(routing.kv_blocks) * 15) {
    use_base_mainloop = true;
    int64_t const kv_bytes = int64_t(2) * prep.padded_kv * kHeadDim;
    if (kv_bytes > kBsa64PrefetchResidentBytes)
      kv_prefetch = false;
  }
  if (use_base_mainloop) {
    bsa_attn_dispatch_prefetch_policy<true, false>(
        kv_prefetch, prep, routing, o, queue, heads, seq_len_qo,
        int(seq_len_kv), q_quant.get_device(), q_quant.options(), nhd, heads,
        optimize_runs);
  } else {
    bsa_attn_dispatch_prefetch_policy<true, true>(
        kv_prefetch, prep, routing, o, queue, heads, seq_len_qo,
        int(seq_len_kv), q_quant.get_device(), q_quant.options(), nhd, heads,
        optimize_runs);
  }
}

double bsa64_prepared_sage_benchmark(
    const at::Tensor& q_quant, const at::Tensor& k_quant,
    const at::Tensor& v_quant, const at::Tensor& q_scale,
    const at::Tensor& k_scale, const at::Tensor& v_scale,
    const at::Tensor& counts, const at::Tensor& indices, at::Tensor& o,
    int64_t warmup, int64_t iterations, bool nhd, int64_t seq_len_kv,
    bool optimize_runs) {
  TORCH_CHECK(warmup >= 0 && iterations > 0,
              "bsa64 Sage benchmark requires warmup >= 0, iterations > 0");
  c10::DeviceGuard device_guard(q_quant.device());
  auto [prep, routing] = bsa64_prepared_args(
      q_quant, k_quant, v_quant, counts, indices, o, nhd, seq_len_kv,
      1.0, 1.0, 1.0, kDefaultRouteBlockSize, kDefaultRouteBlockSize);
  bsa64_attach_sage_scales(
      prep, q_scale, k_scale, v_scale, o, nhd, seq_len_kv);
  auto xpu_stream = c10::xpu::getCurrentXPUStream(q_quant.get_device());
  sycl::queue& queue = xpu_stream.queue();
  auto const [heads, seq_len_qo] = bsa_heads_sequence(o, nhd);
  for (int64_t i = 0; i < warmup; ++i) {
    if (optimize_runs) encode_routing_runs_device(routing, queue);
    bsa_attn<kDefaultRouteBlockSize, true>(
        prep, routing, o, queue, heads, seq_len_qo, int(seq_len_kv),
        q_quant.get_device(), q_quant.options(), nhd, heads,
        nullptr, nullptr, nullptr, nullptr, optimize_runs);
  }
  queue.wait();
  auto t0 = std::chrono::high_resolution_clock::now();
  for (int64_t i = 0; i < iterations; ++i) {
    if (optimize_runs) encode_routing_runs_device(routing, queue);
    bsa_attn<kDefaultRouteBlockSize, true>(
        prep, routing, o, queue, heads, seq_len_qo, int(seq_len_kv),
        q_quant.get_device(), q_quant.options(), nhd, heads,
        nullptr, nullptr, nullptr, nullptr, optimize_runs);
  }
  queue.wait();
  auto t1 = std::chrono::high_resolution_clock::now();
  return double(std::chrono::duration_cast<std::chrono::microseconds>(
                    t1 - t0).count()) /
         (double(iterations) * 1000.0);
}

void bsa64_attn_fwd_impl(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    at::Tensor& o, bool nhd, double sparsity,
    int64_t head_chunk_size, int64_t route_block_size,
    std::optional<std::array<int, 3>> scale_exponents,
    bool optimize_runs, bool route_optimized, bool validate_metadata) {
  TORCH_CHECK(validate_bsa(q, nhd) && validate_bsa(k, nhd) &&
                  validate_bsa(v, nhd),
              "bsa64_attention requires BF16 XPU rank-4 Q/K/V with a contiguous "
              "head_dim and int-range strides");
  TORCH_CHECK(q.device() == k.device() && q.device() == v.device(),
              "bsa64_attention: q, k, and v must be on the same XPU device");
  TORCH_CHECK(!q.requires_grad() && !k.requires_grad() && !v.requires_grad(),
              "bsa64_attention is forward/inference-only");
  TORCH_CHECK(k.sizes() == v.sizes(),
              "bsa64_attention: k and v must have identical [B,H,Skv,D]");
  int const head_dim = nhd ? 2 : 1;
  TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && q.size(0) == k.size(0) &&
                  q.size(head_dim) == k.size(head_dim) &&
                  q.size(3) == k.size(3),
              "bsa64_attention: q and k must agree on batch, heads, and D "
              "(sequence lengths Sq/Skv may differ)");
  TORCH_CHECK(o.is_xpu() && o.scalar_type() == at::kBFloat16 &&
                  o.is_contiguous() && o.sizes() == q.sizes(),
              "bsa64_attention: o must be packed contiguous BF16 matching Q");
  TORCH_CHECK(q.size(0) == 1, "bsa64_attention supports B=1 only");
  TORCH_CHECK(q.size(3) == kHeadDim, "bsa64_attention: only D=128");
  auto const [heads, sequence] = bsa_heads_sequence(q, nhd);
  auto const [heads_k, sequence_kv] = bsa_heads_sequence(k, nhd);
  (void)heads_k;
  TORCH_CHECK(heads > 0, "bsa64_attention: Hq=Hkv must be positive");
  TORCH_CHECK(sequence > 0 && sequence_kv > 0,
              "bsa64_attention: Sq and Skv must be positive");
  TORCH_CHECK(head_chunk_size >= 0,
              "bsa64_attention: head_chunk_size must be non-negative");
  check_fp8_route_block_size(int(route_block_size));
  TORCH_CHECK(heads <= std::numeric_limits<int>::max() &&
                  sequence <= std::numeric_limits<int>::max() - (kBlockSize - 1) &&
                  sequence_kv <= std::numeric_limits<int>::max() - (kBlockSize - 1),
              "bsa64_attention: H and padded S must fit a 32-bit index");
  bsa_forward_into(
      q, k, v, o, nhd, sparsity, head_chunk_size, int(route_block_size),
      scale_exponents, optimize_runs, route_optimized, validate_metadata);
}

void bsa64_attn_fwd(const at::Tensor& q, const at::Tensor& k,
                    const at::Tensor& v, at::Tensor& o, bool nhd,
                    double sparsity, int64_t head_chunk_size,
                    bool optimize_runs, bool route_optimized,
                    bool validate_metadata, int64_t route_block_size) {
  bsa64_attn_fwd_impl(
      q, k, v, o, nhd, sparsity, head_chunk_size, route_block_size,
      std::nullopt, optimize_runs, route_optimized, validate_metadata);
}

void bsa64_attn_fwd_scaled(const at::Tensor& q, const at::Tensor& k,
                           const at::Tensor& v, at::Tensor& o, bool nhd,
                           double sparsity, int64_t exp_q, int64_t exp_k,
                           int64_t exp_v, int64_t head_chunk_size,
                           bool optimize_runs, bool route_optimized,
                           bool validate_metadata, int64_t route_block_size) {
  TORCH_CHECK(exp_q >= -126 && exp_q <= 126 &&
                  exp_k >= -126 && exp_k <= 126 &&
                  exp_v >= -126 && exp_v <= 126,
              "bsa64_attention: scale exponents must be in [-126, 126]");
  bsa64_attn_fwd_impl(
      q, k, v, o, nhd, sparsity, head_chunk_size, route_block_size,
      std::array<int, 3>{int(exp_q), int(exp_k), int(exp_v)},
      optimize_runs, route_optimized, validate_metadata);
}

void bsa64_metadata_fwd(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& indices, const at::Tensor& counts, at::Tensor& o,
    bool nhd, int64_t head_chunk_size, int64_t route_block_size) {
  TORCH_CHECK(validate_bsa(q, nhd) && validate_bsa(k, nhd) &&
                  validate_bsa(v, nhd),
              "bsa64 metadata forward requires BF16 XPU rank-4 Q/K/V with "
              "a contiguous head_dim and int-range strides");
  TORCH_CHECK(q.device() == k.device() && q.device() == v.device() &&
                  q.device() == indices.device() &&
                  q.device() == counts.device(),
              "bsa64 metadata forward: all tensors must use the same XPU");
  TORCH_CHECK(k.sizes() == v.sizes() && q.size(0) == 1 &&
                  q.size(3) == kHeadDim && !q.requires_grad() &&
                  !k.requires_grad() && !v.requires_grad(),
              "bsa64 metadata forward requires B=1 MHA with D=128 and is "
              "forward/inference-only");
  int const head_dim = nhd ? 2 : 1;
  TORCH_CHECK(q.size(head_dim) > 0 &&
                  q.size(head_dim) == k.size(head_dim),
              "bsa64 metadata forward requires matching positive Q/K/V heads");
  TORCH_CHECK(o.is_xpu() && o.scalar_type() == at::kBFloat16 &&
                  o.is_contiguous() && o.sizes() == q.sizes(),
              "bsa64 metadata forward: o must be contiguous BF16 matching Q");
  TORCH_CHECK(head_chunk_size >= 0,
              "bsa64 metadata forward: head_chunk_size must be non-negative");
  check_fp8_route_block_size(int(route_block_size));
  bsa_forward_metadata_into(
      q, k, v, indices, counts, o, nhd, head_chunk_size,
      int(route_block_size));
}

// Metadata-only entry shared by the original routed Python and native APIs.
std::vector<at::Tensor> bsa64_routing(const at::Tensor& q, const at::Tensor& k,
                                    bool nhd, double sparsity,
                                    bool route_optimized,
                                    int64_t route_block_size) {
  TORCH_CHECK(validate_bsa(q, nhd) && validate_bsa(k, nhd),
              "bsa64_routing requires BF16 XPU rank-4 Q/K tensors");
  int const head_axis = nhd ? 2 : 1;
  int const sequence_axis = nhd ? 1 : 2;
  TORCH_CHECK(q.device() == k.device() && q.size(0) == 1 && k.size(0) == 1 &&
                  q.size(head_axis) == k.size(head_axis) &&
                  q.size(3) == kHeadDim && k.size(3) == kHeadDim &&
                  q.size(head_axis) > 0 && q.size(sequence_axis) > 0 &&
                  k.size(sequence_axis) > 0,
              "bsa64_routing requires same-device B=1 MHA, D=128 and positive "
              "H/Sq/Skv");
  TORCH_CHECK(
      q.size(head_axis) <= std::numeric_limits<int>::max() &&
          q.size(sequence_axis) <=
              std::numeric_limits<int>::max() - (kBlockSize - 1) &&
          k.size(sequence_axis) <=
              std::numeric_limits<int>::max() - (kBlockSize - 1) &&
          q.size(head_axis) * cute::ceil_div(q.size(sequence_axis),
                                            int64_t(kBlockSize)) <=
              std::numeric_limits<int>::max(),
      "bsa64_routing H, padded S and metadata rows must fit int32");
  c10::DeviceGuard device_guard(q.device());
  TORCH_CHECK(is_xe3p_arch(q.get_device()),
              "bsa64_routing requires an Xe3P (CRI) device");
  auto xpu_stream = c10::xpu::getCurrentXPUStream(q.get_device());
  sycl::queue& queue = xpu_stream.queue();
  auto const [heads, sequence] = bsa_heads_sequence(q, nhd);
  auto const [heads_k, sequence_kv] = bsa_heads_sequence(k, nhd);
  (void)heads_k;
  check_fp8_route_block_size(int(route_block_size));
  BsaRouting routing = build_bsa_routing(
      queue, q, k, heads, sequence, sequence_kv, bsa_sparsity(sparsity), nhd,
      q.options().dtype(at::kFloat), int(route_block_size), route_optimized);
  return {routing.counts, routing.indices};
}

// Benchmarks (same shapes as the hybrid pair): e2e incl. quant + routing, and
// prepared-input BSA-only.
double bsa64_qkv_benchmark(const at::Tensor& q, const at::Tensor& k,
                         const at::Tensor& v, int64_t warmup,
                         int64_t iterations, bool nhd, double sparsity,
                         int64_t head_chunk_size) {
  TORCH_CHECK(warmup >= 0 && iterations > 0,
              "bsa64_attention benchmark requires warmup >= 0, iterations > 0");
  at::Tensor o = at::empty({q.sizes()}, q.options());
  auto xpu_stream = c10::xpu::getCurrentXPUStream(q.get_device());
  sycl::queue& queue = xpu_stream.queue();
  for (int64_t i = 0; i < warmup; ++i) {
    bsa_forward_into(q, k, v, o, nhd, sparsity, head_chunk_size,
                     kDefaultRouteBlockSize);
  }
  queue.wait();
  auto t0 = std::chrono::high_resolution_clock::now();
  for (int64_t i = 0; i < iterations; ++i) {
    bsa_forward_into(q, k, v, o, nhd, sparsity, head_chunk_size,
                     kDefaultRouteBlockSize);
  }
  queue.wait();
  auto t1 = std::chrono::high_resolution_clock::now();
  return double(std::chrono::duration_cast<std::chrono::microseconds>(
                    t1 - t0).count()) /
         (double(iterations) * 1000.0);
}

double bsa64_kernel_benchmark(const at::Tensor& q, const at::Tensor& k,
                            const at::Tensor& v, int64_t warmup,
                            int64_t iterations, bool nhd, double sparsity,
                            int64_t head_chunk_size) {
  TORCH_CHECK(warmup >= 0 && iterations > 0,
              "bsa64_attention kernel benchmark requires warmup >= 0, iterations > 0");
  c10::DeviceGuard device_guard(q.device());
  auto xpu_stream = c10::xpu::getCurrentXPUStream(q.get_device());
  sycl::queue& queue = xpu_stream.queue();
  auto const [heads, sequence] = bsa_heads_sequence(q, nhd);
  auto const [heads_k, sequence_kv] = bsa_heads_sequence(k, nhd);
  (void)heads_k;
  int const device_id = q.get_device();
  auto const float_options = q.options().dtype(at::kFloat);

  BsaPrep prep = bsa_prep(q, k, v, queue, heads, sequence, sequence_kv, nhd,
                          kDefaultRouteBlockSize);
  BsaRouting routing = build_bsa_routing(
      queue, q, k, heads, sequence, sequence_kv, bsa_sparsity(sparsity), nhd,
      float_options, kDefaultRouteBlockSize);
  at::Tensor o = at::empty({q.sizes()}, q.options());

  for (int64_t i = 0; i < warmup; ++i) {
    bsa_attn_windowed<kDefaultRouteBlockSize>(
        prep, routing, o, queue, heads, sequence, sequence_kv,
        device_id, q.options().dtype(at::kByte), nhd, head_chunk_size);
  }
  queue.wait();
  auto t0 = std::chrono::high_resolution_clock::now();
  for (int64_t i = 0; i < iterations; ++i) {
    bsa_attn_windowed<kDefaultRouteBlockSize>(
        prep, routing, o, queue, heads, sequence, sequence_kv,
        device_id, q.options().dtype(at::kByte), nhd, head_chunk_size);
  }
  queue.wait();
  auto t1 = std::chrono::high_resolution_clock::now();
  return double(std::chrono::duration_cast<std::chrono::microseconds>(
                    t1 - t0).count()) /
         (double(iterations) * 1000.0);
}

}  // namespace FLASH_NAMESPACE
