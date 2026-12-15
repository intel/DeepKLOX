/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * BSA (Block-Sparse Attention, BF16 Q128) bridge for DeepKloX, ported from
 * the cutlass-bsa BF16 example.
 *
 * BF16 HND/NHD [B=1,H,S,D=128] in, BF16 out (same layout), non-causal MHA.
 * The preprocess uses 128-token Q/KV route blocks and emits per-query-block
 * (sparse_counts, sparse_indices) metadata consumed directly by the native
 * BF16 kernel.
 **************************************************************************************************/
// BF16-native BSA bridge on the MERGED kernel family: bridge logic from the
// cutlass-bsa-bf16 a03 example; kernels/headers from cutlass::bsa64, shared
// with the FP8 Q64 backend. One kernel codebase, dtype-specialized
// instantiations: bf16 -> Q128 route blocks (here), fp8 e4m3 -> Q64
// (bsa_fp8_q64_fwd.cpp).

#include <torch/extension.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/xpu/XPUFunctions.h>  // c10::xpu::device_synchronize
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>

#include <chrono>
#include <cstdint>
#include <array>
#include <limits>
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
#include "bsa_device.hpp"  // launch wrapper + stride helpers
#include "bsa_metadata_validate.hpp"
#include "bsa_route_expand.hpp"
#include "bsa_routing_select.hpp"  // wide-route top-k selection (XPU topk fault)
#include "bsa/xe_3/xe_bsa_fwd_kernel.hpp"  // merged: shared bsa64 kernel family

namespace FLASH_NAMESPACE {

class BsaBf16MetadataValidationKernel;

template <bool Aligned>
class BsaBfPadKernel;
template <bool Aligned>
class BsaBfPadNhdKernel;

namespace {

using namespace cute;
using bsa::kHeadDim;
using bsa::kBlockSize;
using bsa::kE4M3Max;

constexpr int kDefaultRouteBlockSize = 128;
constexpr int kComputeBlockSize = 128;

void check_bf16_route_block_size(int route_block_size) {
  TORCH_CHECK(route_block_size == 64 || route_block_size == 128 ||
                  route_block_size == 256,
              "bsa_bf16_attention: block_size must be 64, 128, or 256, got ",
              route_block_size);
}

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
              "bsa_bf16_attention: sparsity must be a finite number in [0, 1), "
              "got ", requested);
  return requested;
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
// Router: pooled-Q/pooled-K at route block granularity -> block scores -> top-k
// sort -> (counts, indices) metadata. Ported structure from
// csrc/sageattn/v3_hybrid/sageattn_v3_hybrid_fwd.cpp::build_sparse_routing.
// ---------------------------------------------------------------------------
struct BsaRouting {
  at::Tensor indices;  // [heads * q_blocks, max_blocks] int32, ascending
  at::Tensor counts;   // [heads * q_blocks] int32 (uniform top-k)
  at::Tensor runs;     // [heads * q_blocks, 3] int32 encoded traversal
  int q_blocks = 0;    // == ceil(Sq / block_size), metadata rows per head
  int kv_blocks = 0;   // == ceil(Skv / block_size), route-block space
  int max_blocks = 0;  // row capacity == counts value
  bool full = false;   // every route block selected (dense-equivalent visit)
  // Optional [1 or heads, ceil(Skv/64)] int32 valid keys per 64-key tile
  // (cuDNN block_sizes); undefined keeps the plain Skv tail mask.
  at::Tensor tile_valid;
};

class BsaBf16EncodeRunsKernel;
class BsaBf16GateRunsKernel;

// {first, split, second}; a negative split encodes a constant stride.
// The shared 64-token BSA mainloop consumes this when BLK_K == 64.
at::Tensor encode_bf16_routing_runs_device(BsaRouting& routing,
                                           sycl::queue& queue) {
  TORCH_CHECK(queue.has_property<sycl::property::queue::in_order>(),
              "bsa_bf16 run encoding requires an in-order XPU queue");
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
      gaps = sycl::reduce_over_group(item.get_group(), gaps, sycl::plus<int>{});
      split = sycl::reduce_over_group(item.get_group(), split,
                                      sycl::maximum<int>{});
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
        result[row * 3] = encodable ? indices[size_t(row) * capacity] : -1;
        result[row * 3 + 1] = strided ? -step : (gaps == 0 ? count : split);
        result[row * 3 + 2] = encodable && !strided && gaps == 1
            ? indices[size_t(row) * capacity + split] : 0;
      }
    }
  };
  deepklox::nd_launch<BsaBf16EncodeRunsKernel>(
      queue, sycl::nd_range<1>(size_t(rows) * 32, 32),
      Kernel{counts, indices, capacity, result, bad});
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
  deepklox::nd_launch_1d<BsaBf16GateRunsKernel>(
      queue, size_t(rows), GateKernel{result, bad, rows});
  routing.runs = runs;
  return runs;
}

BsaRouting build_bsa_routing(sycl::queue& queue, const at::Tensor& q,
                             const at::Tensor& k, int heads, int seq_len_qo,
                             int seq_len_kv, double sparsity, bool nhd,
                             at::TensorOptions const& float_options,
                             int route_block_size) {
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
            "bsa_bf16_attention: bisection selection failed validation at "
            "route_blocks=", route_blocks,
            " (XPU topk is unusable at this width and bisection did not "
            "converge)");
        routing.indices.narrow(0, output_row, chunk_rows).copy_(ids);
        output_row += chunk_rows;
        continue;
      }

      bool selection_ok = false;
      for (int attempt = 0; attempt < 3 && !selection_ok; ++attempt) {
        at::Tensor selected_blocks = std::get<1>(at::topk(
            scores, selected, -1, /*largest=*/true, /*sorted=*/attempt > 0));
        selected_blocks =
            std::get<0>(at::sort(selected_blocks, -1, /*descending=*/false))
                .to(at::kInt)
                .contiguous();
        queue.wait();
        c10::xpu::device_synchronize(q.get_device());
        selection_ok = bsa::routing::indices_ok_device(
            selected_blocks, routing.kv_blocks, selected);
        if (selection_ok) {
          routing.indices.narrow(0, output_row, chunk_rows)
              .copy_(selected_blocks);
          output_row += chunk_rows;
        }
      }
      TORCH_CHECK(
          selection_ok,
          "bsa_bf16_attention: the router emitted invalid metadata in 3 "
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
  bsa::validate_sparse_metadata<BsaBf16MetadataValidationKernel>(
      queue, routing.indices, routing.counts, routing.max_blocks, kv_blocks,
      "bsa_bf16_attention");
}

// Phase 1: BF16 zero-pad copy into packed operands.
// ---------------------------------------------------------------------------
// (pad kernel below)
struct BsaPrep {
  at::Tensor q_quant, k_quant, v_quant;
  float scale_q = 1.f, scale_k = 1.f, scale_v = 1.f;  // dequant (2^e)
  int padded_q = 0;    // round_up(Sq, 128)
  int padded_kv = 0;   // round_up(Skv, 128)
  bool direct_inputs = false;
  bool nhd = false;
};

// ---------------------------------------------------------------------------
// BF16 zero-pad copy: packs Q/K/V into [1,H,padded,128] BF16 with zero rows
// past the logical sequence (block-2D loads may touch the padded tail; the
// sparse walk masks them). Work item = one 8-element (16 B) head_dim vector.
// ---------------------------------------------------------------------------
struct BsaBfPadArgs {
  uint64_t* dst[3];
  bfloat16_t const* src[3];
  bsa::BsaSourceStrides src_stride[3];
  int heads;
  int sequence[3];
  int padded[3];
};

template <bool Aligned>
struct BsaBfPadFunctor {
  BsaBfPadArgs a;
  size_t items;
  static constexpr int kVec = 8;                    // bf16 elements per item
  static constexpr int kVecsPerRow = kHeadDim / kVec;

  void operator()(sycl::nd_item<1> item) const {
    if (item.get_global_id(0) >= items) return;
    sycl::id<1> const id = item.get_global_id();
    size_t const vph[3] = {size_t(a.padded[0]) * kVecsPerRow,
                           size_t(a.padded[1]) * kVecsPerRow,
                           size_t(a.padded[2]) * kVecsPerRow};
    size_t const vpo[3] = {vph[0] * a.heads, vph[1] * a.heads, vph[2] * a.heads};
    size_t linear = id[0];
    int operand = 0;
    if (linear >= vpo[0]) {
      linear -= vpo[0];
      operand = 1;
      if (linear >= vpo[1]) {
        linear -= vpo[1];
        operand = 2;
      }
    }
    size_t rest = linear;
    int const head = int(rest / vph[operand]);
    rest %= vph[operand];
    size_t const row = rest / kVecsPerRow;
    int const d = int(rest % kVecsPerRow) * kVec;

    uint64_t lo = 0, hi = 0;
    if (row < size_t(a.sequence[operand])) {
      bsa::BsaSourceStrides const& st = a.src_stride[operand];
      size_t const si = row * size_t(st.s0) + d + size_t(head) * st.s2;
      bfloat16_t const* source = a.src[operand];
      if constexpr (Aligned) {
        lo = *reinterpret_cast<uint64_t const*>(source + si);
        hi = *reinterpret_cast<uint64_t const*>(source + si + 4);
      } else {
        uint16_t words[kVec];
        for (int i = 0; i < kVec; ++i) words[i] = source[si + i].storage;
        __builtin_memcpy(&lo, words, 8);
        __builtin_memcpy(&hi, words + 4, 8);
      }
    }
    uint64_t* base = a.dst[operand] +
        (size_t(head) * a.padded[operand] + row) * (kHeadDim / 4);
    base[(d / kVec) * 2 + 0] = lo;
    base[(d / kVec) * 2 + 1] = hi;
  }
};

template <bool Aligned>
inline void launch_bf_pad(sycl::queue& queue, BsaBfPadArgs const& args) {
  size_t const items = size_t(args.heads) *
                       (args.padded[0] + args.padded[1] + args.padded[2]) *
                       (kHeadDim / BsaBfPadFunctor<Aligned>::kVec);
  deepklox::nd_launch_1d<BsaBfPadKernel<Aligned>>(
      queue, items, BsaBfPadFunctor<Aligned>{args, items});
}

template <bool Aligned>
struct BsaBfPadNhdFunctor {
  BsaBfPadArgs a;
  size_t items;
  static constexpr int kVec = 8;
  static constexpr int kVecsPerRow = kHeadDim / kVec;

  void operator()(sycl::nd_item<1> item) const {
    if (item.get_global_id(0) >= items) return;
    sycl::id<1> const id = item.get_global_id();
    size_t const vpr[3] = {size_t(a.heads) * kVecsPerRow,
                           size_t(a.heads) * kVecsPerRow,
                           size_t(a.heads) * kVecsPerRow};
    size_t const vpo[3] = {size_t(a.padded[0]) * vpr[0],
                           size_t(a.padded[1]) * vpr[1],
                           size_t(a.padded[2]) * vpr[2]};
    size_t linear = id[0];
    int operand = 0;
    if (linear >= vpo[0]) {
      linear -= vpo[0];
      operand = 1;
      if (linear >= vpo[1]) {
        linear -= vpo[1];
        operand = 2;
      }
    }
    size_t const row = linear / vpr[operand];
    size_t const within_row = linear % vpr[operand];
    int const head = int(within_row / kVecsPerRow);
    int const d = int(within_row % kVecsPerRow) * kVec;

    uint64_t lo = 0, hi = 0;
    if (row < size_t(a.sequence[operand])) {
      bsa::BsaSourceStrides const& st = a.src_stride[operand];
      size_t const si =
          row * size_t(st.s0) + d + size_t(head) * st.s2;
      bfloat16_t const* source = a.src[operand];
      if constexpr (Aligned) {
        lo = *reinterpret_cast<uint64_t const*>(source + si);
        hi = *reinterpret_cast<uint64_t const*>(source + si + 4);
      } else {
        uint16_t words[kVec];
        for (int i = 0; i < kVec; ++i) words[i] = source[si + i].storage;
        __builtin_memcpy(&lo, words, 8);
        __builtin_memcpy(&hi, words + 4, 8);
      }
    }
    uint64_t* base = a.dst[operand] +
        (size_t(head) * a.padded[operand] + row) * (kHeadDim / 4);
    base[(d / kVec) * 2 + 0] = lo;
    base[(d / kVec) * 2 + 1] = hi;
  }
};

template <bool Aligned>
inline void launch_bf_pad_nhd(sycl::queue& queue,
                              BsaBfPadArgs const& args) {
  size_t const items = size_t(args.heads) *
                       (args.padded[0] + args.padded[1] + args.padded[2]) *
                       (kHeadDim / BsaBfPadNhdFunctor<Aligned>::kVec);
  deepklox::nd_launch_1d<BsaBfPadNhdKernel<Aligned>>(
      queue, items, BsaBfPadNhdFunctor<Aligned>{args, items});
}

BsaPrep bsa_prep(const at::Tensor& q, const at::Tensor& k,
                 const at::Tensor& v, sycl::queue& queue, int heads,
                 int seq_len_qo, int seq_len_kv, bool nhd,
                 int compute_block_size) {
  BsaPrep prep;
  prep.padded_q = cutlass::round_up(seq_len_qo, compute_block_size);
  prep.padded_kv = cutlass::round_up(seq_len_kv, compute_block_size);
  prep.nhd = nhd;
  if (prep.padded_q == seq_len_qo && prep.padded_kv == seq_len_kv &&
      q.is_contiguous() && k.is_contiguous() && v.is_contiguous()) {
    prep.q_quant = q;
    prep.k_quant = k;
    prep.v_quant = v;
    prep.direct_inputs = true;
    return prep;
  }
  int64_t const elements_q = int64_t(heads) * prep.padded_q * kHeadDim * 2;  // bf16
  int64_t const elements_kv = int64_t(heads) * prep.padded_kv * kHeadDim * 2;  // bf16
  auto const byte_options = q.options().dtype(at::kByte);
  prep.q_quant = at::empty({elements_q}, byte_options);
  prep.k_quant = at::empty({elements_kv}, byte_options);
  prep.v_quant = at::empty({elements_kv}, byte_options);

  // BF16 path: dequant scales stay 1.0 (no amax pass).

  BsaBfPadArgs args;
  auto dst = [&](const at::Tensor& t) {
    return reinterpret_cast<uint64_t*>(t.data_ptr<uint8_t>());
  };
  args.dst[0] = dst(prep.q_quant);
  args.dst[1] = dst(prep.k_quant);
  args.dst[2] = dst(prep.v_quant);
  auto src = [&](const at::Tensor& t) {
    return reinterpret_cast<bfloat16_t const*>(t.data_ptr());
  };
  args.src[0] = src(q);
  args.src[1] = src(k);
  args.src[2] = src(v);
  args.src_stride[0] = bsa_source_strides(q, nhd);
  args.src_stride[1] = bsa_source_strides(k, nhd);
  args.src_stride[2] = bsa_source_strides(v, nhd);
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
  if (nhd && aligned) {
    launch_bf_pad_nhd<true>(queue, args);
  } else if (nhd) {
    launch_bf_pad_nhd<false>(queue, args);
  } else if (aligned) {
    launch_bf_pad<true>(queue, args);
  } else {
    launch_bf_pad<false>(queue, args);
  }
  return prep;
}

// ---------------------------------------------------------------------------
// Phase 2: the BSA kernel (single instantiation: fp8 e4m3 per-tensor,
// 128x64 tiles, SparseKV walk over the (counts, indices) metadata; the
// dense-equivalent visit is the full arange metadata, not a second kernel).
// ---------------------------------------------------------------------------
template <int RouteBlockSize, bool TileValid = false>
void bsa_attn(const BsaPrep& prep, const BsaRouting& routing,
              at::Tensor& o, sycl::queue& queue, int heads, int seq_len_qo,
              int seq_len_kv, int device_id,
              const at::TensorOptions& byte_options, bool nhd,
              int output_heads) {
  if constexpr (!TileValid) {
    // block_sizes padding masks run in a separate kernel instantiation so the
    // default kernel stays free of the per-tile check.
    if (routing.tile_valid.defined()) {
      bsa_attn<RouteBlockSize, true>(prep, routing, o, queue, heads,
                                     seq_len_qo, seq_len_kv, device_id,
                                     byte_options, nhd, output_heads);
      return;
    }
  }
  int const padded_q = prep.padded_q;
  int const padded_sequence = prep.padded_kv;  // K/V surface pitch + page size

  using ElementQKV = cutlass::bfloat16_t;  // BF16-native operands, no quantization
  using ElementScale = float;
  using ElementO = bfloat16_t;
  using StrideQ = Stride<int, _1, int, int>;
  using StrideK = Stride<int, _1, int, int>;
  using StrideV = Stride<_1, int, int, int>;
  using StrideO = Stride<int, _1, int, int>;
  using StrideScaleQ = Stride<_1, int, int, int>;
  using StrideScaleK = Stride<_1, int, int, int>;
  using StrideScaleV = Stride<_1, int, int, int>;

  // Operands are packed with the PADDED row pitch; the kernel bounds the Q
  // surface by the logical seq_len_qo and the K/V surfaces by
  // paged_kv_rows(seq_len_kv, page_size) == the padded rows (page_size is set
  // to the padded length below, which is also what the 128-token sparse blocks
  // require).
  auto shape_q = make_shape(seq_len_qo, kHeadDim, heads, 1);
  auto shape_kv = make_shape(padded_sequence, kHeadDim, heads, 1);
  auto shape_v = make_shape(kHeadDim, padded_sequence, heads, 1);
  auto shape_o = make_shape(seq_len_qo, kHeadDim, heads, 1);
  StrideQ stride_q =
      make_stride(kHeadDim, _1{}, padded_q * kHeadDim, 0);
  StrideK stride_k =
      make_stride(kHeadDim, _1{}, padded_sequence * kHeadDim, 0);
  StrideV stride_v =
      make_stride(_1{}, kHeadDim, padded_sequence * kHeadDim, 0);
  if (prep.direct_inputs) {
    auto const q_stride = bsa_source_strides(prep.q_quant, prep.nhd);
    auto const k_stride = bsa_source_strides(prep.k_quant, prep.nhd);
    auto const v_stride = bsa_source_strides(prep.v_quant, prep.nhd);
    stride_q = make_stride(q_stride.s0, _1{}, q_stride.s2, 0);
    stride_k = make_stride(k_stride.s0, _1{}, k_stride.s2, 0);
    stride_v = make_stride(_1{}, v_stride.s0, v_stride.s2, 0);
  }
  (void)shape_q;
  (void)shape_kv;
  (void)shape_v;
  auto stride_o =
      make_stride(kHeadDim, _1{}, seq_len_qo * kHeadDim, 0);
  if (nhd) {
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

  // Mirrors FMHAConfig<false,false,(128,64,128),(128,64,64),(128,128),
  //                     (8,1,1), void, 1, e4m3,e4m3,e4m3, float, ...>
  // from examples/06_bmg_flash_attention-bsa/06_xe_bsa_fwd_fp8.cpp.
  using MMAOp = cute::XE_DPAS_TT<8, float, ElementQKV>;
  using ShapeQK = conditional_t<RouteBlockSize == 64,
                                Shape<_64, _64, _64>, Shape<_128, _64, _64>>;
  using ShapePV = ShapeQK;
  using ShapeOut = conditional_t<RouteBlockSize == 64,
                                 Shape<_64, _128>, Shape<_128, _128>>;
  using SubgroupLayoutQK = conditional_t<RouteBlockSize == 64,
                                         Layout<Shape<_4, _1, _1>>,
                                         Layout<Shape<_8, _1, _1>>>;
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
      void, void, void, /*SparseKV=*/true, /*SageScale=*/false,
      /*EarlyRescale=*/false, RouteBlockSize>;
  using CollectiveEpilogue = cutlass::bsa64::collective::BSAFwdEpilogue<
      CollectiveMainloop, ShapeOut, TensorO, void, void,
      cute::XeStoreCachePolicy::kST_WB_UC>;
  using SchedulerSpec = cutlass::bsa64::kernel::XeFHMAIndividualTileScheduler<
      /*OneBatch=*/true, /*NoGQA=*/true, /*CausalMask=*/false,
      /*GqaFusion=*/false, /*DisablePrefetchV=*/false,
      /*DisableKVPrefetch=*/false, /*InterleaveCausalQTiles=*/false>;
  using ProblemShape = cutlass::bsa64::kernel::BSAProblemShape<false>;
  using BSAKernel = cutlass::bsa64::kernel::XeBSAFwdKernel<
      ProblemShape, CollectiveMainloop, CollectiveEpilogue, SchedulerSpec,
      /*SparseKV=*/true, TileValid>;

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

  typename BSAKernel::Arguments arguments{
      {problem_shape,
       reinterpret_cast<ElementQKV*>(prep.q_quant.data_ptr()),
       stride_q,
       reinterpret_cast<ElementQKV*>(prep.k_quant.data_ptr()),
       stride_k,
       reinterpret_cast<ElementQKV*>(prep.v_quant.data_ptr()),
       stride_v,
       reinterpret_cast<ElementO*>(o.data_ptr()),
       stride_o,
       prep.scale_k, prep.scale_v, prep.scale_q,
       nullptr, StrideScaleQ{}, nullptr, StrideScaleK{}, nullptr,
       StrideScaleV{}, 32,
       routing.indices.data_ptr<int>(),
       routing.counts.data_ptr<int>(),
       routing.max_blocks,
       routing.q_blocks,
       routing.runs.defined() ? routing.runs.data_ptr<int>() : nullptr},
      // page_size doubles as the K/V surface rounding for the non-paged
      // path (paged_kv_rows(seq, page_size) == padded rows).
      {1.0f / sycl::sqrt(float(kHeadDim)), nullptr, padded_sequence, nullptr,
       nullptr, nullptr, 0},
      {},
      hw_info};

  if (routing.tile_valid.defined()) {
    constexpr int kTile = get<1>(ShapeQK{});
    TORCH_CHECK(routing.tile_valid.is_xpu() &&
                    routing.tile_valid.scalar_type() == at::kInt &&
                    routing.tile_valid.is_contiguous() &&
                    routing.tile_valid.dim() == 2 &&
                    (routing.tile_valid.size(0) == 1 ||
                     routing.tile_valid.size(0) == heads) &&
                    routing.tile_valid.size(1) >=
                        cute::ceil_div(seq_len_kv, kTile),
                "bsa_bf16_attention: tile_valid must be contiguous int32 "
                "[1 or H, ceil(Skv/64)]");
    arguments.kernel.sparse_tile_valid = routing.tile_valid.data_ptr<int>();
    arguments.kernel.sparse_tile_valid_head_stride =
        routing.tile_valid.size(0) == 1 ? 0 : routing.tile_valid.size(1);
  }

  TORCH_CHECK(BSAKernel::can_implement(arguments),
              "bsa_bf16_attention: kernel cannot implement Sq=", seq_len_qo,
              ", Skv=", seq_len_kv, ", H=", heads, ", D=", kHeadDim,
              "; sparse_q_blocks=", routing.q_blocks,
              ", expected=", cute::ceil_div(
                  seq_len_qo, RouteBlockSize == 256 ? kComputeBlockSize
                                                    : RouteBlockSize),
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
              "bsa_bf16_attention: failed to initialize the kernel workspace");
  auto params = BSAKernel::to_underlying_arguments(arguments, workspace_ptr);
  bsa::launch_bsa<BSAKernel>(queue, params);
}

constexpr int64_t kBsaBf16WorkingSetBytes = int64_t(384) * 1024 * 1024;

int bsa_bf16_head_window_size(int heads, int seq_len_qo, int seq_len_kv,
                              int64_t requested, int compute_block_size) {
  int64_t const padded_q =
      cutlass::round_up(int64_t(seq_len_qo), int64_t(compute_block_size));
  int64_t const padded_kv =
      cutlass::round_up(int64_t(seq_len_kv), int64_t(compute_block_size));
  int64_t const bytes_per_head =
      (padded_q + 2 * padded_kv) * kHeadDim * int64_t(sizeof(bfloat16_t));
  int64_t const cache_heads =
      std::max<int64_t>(1, kBsaBf16WorkingSetBytes / bytes_per_head);
  int64_t const int_heads = std::min(
      int64_t(std::numeric_limits<int>::max()) / (padded_q * kHeadDim),
      int64_t(std::numeric_limits<int>::max()) / (padded_kv * kHeadDim));
  TORCH_CHECK(int_heads > 0,
              "bsa_bf16_attention: one head exceeds the kernel's 32-bit span");
  if (requested > 0) {
    TORCH_CHECK(requested <= int_heads,
                "bsa_bf16_attention: head_chunk_size=", requested,
                " exceeds the kernel's 32-bit span; maximum is ", int_heads);
    return std::min<int64_t>(heads, requested);
  }
  return int(std::min<int64_t>(heads, std::min(cache_heads, int_heads)));
}

template <int RouteBlockSize>
void bsa_attn_windowed(const BsaPrep& prep, const BsaRouting& routing,
                       at::Tensor& o, sycl::queue& queue, int heads,
                       int seq_len_qo, int seq_len_kv, int device_id,
                       const at::TensorOptions& byte_options, bool nhd,
                       int64_t requested_head_chunk_size) {
  int const chunk_size = bsa_bf16_head_window_size(
      heads, seq_len_qo, seq_len_kv, requested_head_chunk_size,
      RouteBlockSize);
  int64_t const q_bytes_per_head =
      int64_t(prep.padded_q) * kHeadDim * sizeof(bfloat16_t);
  int64_t const kv_bytes_per_head =
      int64_t(prep.padded_kv) * kHeadDim * sizeof(bfloat16_t);

  for (int start = 0; start < heads; start += chunk_size) {
    int const count = std::min(chunk_size, heads - start);
    BsaPrep window = prep;
    if (prep.direct_inputs) {
      int const head_dim = nhd ? 2 : 1;
      window.q_quant = prep.q_quant.narrow(head_dim, start, count);
      window.k_quant = prep.k_quant.narrow(head_dim, start, count);
      window.v_quant = prep.v_quant.narrow(head_dim, start, count);
    } else {
      window.q_quant = prep.q_quant.narrow(
          0, int64_t(start) * q_bytes_per_head,
          int64_t(count) * q_bytes_per_head);
      window.k_quant = prep.k_quant.narrow(
          0, int64_t(start) * kv_bytes_per_head,
          int64_t(count) * kv_bytes_per_head);
      window.v_quant = prep.v_quant.narrow(
          0, int64_t(start) * kv_bytes_per_head,
          int64_t(count) * kv_bytes_per_head);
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
    bsa_attn<RouteBlockSize>(window, window_routing, window_o, queue, count,
                             seq_len_qo, seq_len_kv, device_id, byte_options,
                             nhd, heads);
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
              "bsa_bf16_attention: sparse indices/counts must be contiguous "
              "int32 XPU tensors with ranks 2 and 1");
  TORCH_CHECK(indices.size(0) == rows && counts.size(0) == rows &&
                  indices.size(1) > 0 &&
                  indices.size(1) <= kv_blocks,
              "bsa_bf16_attention: sparse metadata must have shapes "
              "[H*Nq,Kmax] and [H*Nq] with 0 < Kmax <= Nkv");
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
  auto [counts, indices] = bsa::expand_route_metadata<2>(
      routing.counts, routing.indices,
      routing.q_blocks, compute_q_blocks,
      cute::ceil_div(seq_len_kv, kComputeBlockSize), queue);
  routing.counts = counts;
  routing.indices = indices;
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
    bool nhd, int64_t head_chunk_size, const at::Tensor& tile_valid) {
  c10::DeviceGuard device_guard(q.device());
  auto xpu_stream = c10::xpu::getCurrentXPUStream(q.get_device());
  sycl::queue& queue = xpu_stream.queue();
  auto const [heads, sequence] = bsa_heads_sequence(q, nhd);
  auto const [heads_kv, seq_len_kv] = bsa_heads_sequence(k, nhd);
  (void)heads_kv;
  BsaRouting routing = bsa_routing_from_metadata(
      indices, counts, heads, sequence, seq_len_kv, RouteBlockSize);
  bsa_check_metadata(queue, routing, routing.kv_blocks, true);
  if constexpr (RouteBlockSize == 64) {
    encode_bf16_routing_runs_device(routing, queue);
  }
  if constexpr (RouteBlockSize == 256) {
    routing = expand_route256_routing(std::move(routing), sequence, seq_len_kv,
                                      queue);
  }
  constexpr int compute_block_size =
      RouteBlockSize == 256 ? kComputeBlockSize : RouteBlockSize;
  routing.tile_valid = tile_valid;
  // The walk visits whole compute blocks, so the last block can reach a
  // 64-key tile past Skv; give those tiles a zero count.
  constexpr int tiles_per_block = compute_block_size / 64;
  if (tile_valid.defined() && tile_valid.dim() == 2 &&
      tile_valid.size(1) % tiles_per_block != 0) {
    int64_t const tiles = tile_valid.size(1);
    auto padded = at::zeros(
        {tile_valid.size(0), tiles + tiles_per_block - tiles % tiles_per_block},
        tile_valid.options());
    padded.narrow(1, 0, tiles).copy_(tile_valid);
    routing.tile_valid = padded;
  }
  BsaPrep prep =
      bsa_prep(q, k, v, queue, heads, sequence, seq_len_kv, nhd,
               compute_block_size);
  bsa_attn_windowed<compute_block_size>(
      prep, routing, o, queue, heads, sequence, seq_len_kv, q.get_device(),
      q.options().dtype(at::kByte), nhd, head_chunk_size);
}

void bsa_forward_metadata_into(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& indices, const at::Tensor& counts, at::Tensor& o,
    bool nhd, int64_t head_chunk_size, int route_block_size,
    const at::Tensor& tile_valid = at::Tensor()) {
  check_bf16_route_block_size(route_block_size);
  if (route_block_size == 64) {
    bsa_forward_metadata_into_impl<64>(
        q, k, v, indices, counts, o, nhd, head_chunk_size, tile_valid);
  } else if (route_block_size == 128) {
    bsa_forward_metadata_into_impl<128>(
        q, k, v, indices, counts, o, nhd, head_chunk_size, tile_valid);
  } else {
    bsa_forward_metadata_into_impl<256>(
        q, k, v, indices, counts, o, nhd, head_chunk_size, tile_valid);
  }
}

// Full pipeline: prep + routing + BSA attention writing BF16 directly into `o`.
template <int RouteBlockSize>
void bsa_forward_into_impl(const at::Tensor& q, const at::Tensor& k,
                           const at::Tensor& v, at::Tensor& o, bool nhd,
                           double sparsity, int64_t head_chunk_size,
                           bool validate_metadata) {
  c10::DeviceGuard device_guard(q.device());
  auto xpu_stream = c10::xpu::getCurrentXPUStream(q.get_device());
  sycl::queue& queue = xpu_stream.queue();
  auto const [heads, sequence] = bsa_heads_sequence(q, nhd);
  auto const [heads_kv, seq_len_kv] = bsa_heads_sequence(k, nhd);
  (void)heads_kv;
  int const device_id = q.get_device();
  auto const float_options = q.options().dtype(at::kFloat);

  constexpr int compute_block_size =
      RouteBlockSize == 256 ? kComputeBlockSize : RouteBlockSize;
  BsaPrep prep = bsa_prep(q, k, v, queue, heads, sequence, seq_len_kv, nhd,
                          compute_block_size);
  double const ratio = bsa_sparsity(sparsity);
  BsaRouting routing = build_bsa_routing(queue, q, k, heads, sequence,
                                         seq_len_kv, ratio, nhd, float_options,
                                         RouteBlockSize);
  bsa_check_metadata(queue, routing, routing.kv_blocks, false,
                     validate_metadata);
  if constexpr (RouteBlockSize == 64) {
    encode_bf16_routing_runs_device(routing, queue);
  }
  if constexpr (RouteBlockSize == 256) {
    routing = expand_route256_routing(std::move(routing), sequence, seq_len_kv,
                                      queue);
  }
  bsa_attn_windowed<compute_block_size>(
      prep, routing, o, queue, heads, sequence, seq_len_kv, device_id,
      q.options().dtype(at::kByte), nhd, head_chunk_size);
}

void bsa_forward_into(const at::Tensor& q, const at::Tensor& k,
                      const at::Tensor& v, at::Tensor& o, bool nhd,
                      double sparsity, int64_t head_chunk_size,
                      int route_block_size,
                      bool validate_metadata = true) {
  check_bf16_route_block_size(route_block_size);
  if (route_block_size == 64) {
    bsa_forward_into_impl<64>(
        q, k, v, o, nhd, sparsity, head_chunk_size,
        validate_metadata);
  } else if (route_block_size == 128) {
    bsa_forward_into_impl<128>(
        q, k, v, o, nhd, sparsity, head_chunk_size,
        validate_metadata);
  } else {
    bsa_forward_into_impl<256>(
        q, k, v, o, nhd, sparsity, head_chunk_size,
        validate_metadata);
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Public entry points (names declared in flash_api.cpp).
// ---------------------------------------------------------------------------
void bsa_bf16_attn_fwd(const at::Tensor& q, const at::Tensor& k,
                  const at::Tensor& v, at::Tensor& o, bool nhd,
                  double sparsity, int64_t head_chunk_size,
                  bool validate_metadata, int64_t route_block_size) {
  TORCH_CHECK(validate_bsa(q, nhd) && validate_bsa(k, nhd) &&
                  validate_bsa(v, nhd),
              "bsa_bf16_attention requires BF16 XPU rank-4 Q/K/V with a contiguous "
              "head_dim and int-range strides");
  TORCH_CHECK(q.device() == k.device() && q.device() == v.device(),
              "bsa_bf16_attention: q, k, and v must be on the same XPU device");
  TORCH_CHECK(!q.requires_grad() && !k.requires_grad() && !v.requires_grad(),
              "bsa_bf16_attention is forward/inference-only");
  TORCH_CHECK(k.sizes() == v.sizes(),
              "bsa_bf16_attention: k and v must have identical [B,H,Skv,D]");
  int const head_dim = nhd ? 2 : 1;
  TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && q.size(0) == k.size(0) &&
                  q.size(head_dim) == k.size(head_dim) &&
                  q.size(3) == k.size(3),
              "bsa_bf16_attention: q and k must agree on batch, heads, and D "
              "(sequence lengths Sq/Skv may differ)");
  TORCH_CHECK(o.is_xpu() && o.scalar_type() == at::kBFloat16 &&
                  o.is_contiguous() && o.sizes() == q.sizes(),
              "bsa_bf16_attention: o must be packed contiguous BF16 matching Q");
  TORCH_CHECK(q.size(0) == 1, "bsa_bf16_attention supports B=1 only");
  TORCH_CHECK(q.size(3) == kHeadDim, "bsa_bf16_attention: only D=128");
  auto const [heads, sequence] = bsa_heads_sequence(q, nhd);
  auto const [heads_k, sequence_kv] = bsa_heads_sequence(k, nhd);
  (void)heads_k;
  TORCH_CHECK(heads > 0, "bsa_bf16_attention: Hq=Hkv must be positive");
  TORCH_CHECK(sequence > 0 && sequence_kv > 0,
              "bsa_bf16_attention: Sq and Skv must be positive");
  TORCH_CHECK(head_chunk_size >= 0,
              "bsa_bf16_attention: head_chunk_size must be non-negative");
  check_bf16_route_block_size(int(route_block_size));
  TORCH_CHECK(heads <= std::numeric_limits<int>::max() &&
                  sequence <= std::numeric_limits<int>::max() - (kBlockSize - 1) &&
                  sequence_kv <= std::numeric_limits<int>::max() - (kBlockSize - 1),
              "bsa_bf16_attention: H and padded S must fit a 32-bit index");
  bsa_forward_into(q, k, v, o, nhd, sparsity, head_chunk_size,
                   int(route_block_size), validate_metadata);
}

void bsa_bf16_metadata_fwd(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& indices, const at::Tensor& counts, at::Tensor& o,
    bool nhd, int64_t head_chunk_size, int64_t route_block_size,
    const std::optional<at::Tensor>& tile_valid) {
  TORCH_CHECK(validate_bsa(q, nhd) && validate_bsa(k, nhd) &&
                  validate_bsa(v, nhd),
              "bsa_bf16 metadata forward requires BF16 XPU rank-4 Q/K/V "
              "with a contiguous head_dim and int-range strides");
  TORCH_CHECK(q.device() == k.device() && q.device() == v.device() &&
                  q.device() == indices.device() &&
                  q.device() == counts.device(),
              "bsa_bf16 metadata forward: all tensors must use the same XPU");
  TORCH_CHECK(k.sizes() == v.sizes() && q.size(0) == 1 &&
                  q.size(3) == kHeadDim && !q.requires_grad() &&
                  !k.requires_grad() && !v.requires_grad(),
              "bsa_bf16 metadata forward requires B=1 MHA with D=128 and "
              "is forward/inference-only");
  int const head_dim = nhd ? 2 : 1;
  TORCH_CHECK(q.size(head_dim) > 0 &&
                  q.size(head_dim) == k.size(head_dim),
              "bsa_bf16 metadata forward requires matching positive Q/K/V "
              "heads");
  TORCH_CHECK(o.is_xpu() && o.scalar_type() == at::kBFloat16 &&
                  o.is_contiguous() && o.sizes() == q.sizes(),
              "bsa_bf16 metadata forward: o must be contiguous BF16 matching Q");
  TORCH_CHECK(head_chunk_size >= 0,
              "bsa_bf16 metadata forward: head_chunk_size must be non-negative");
  check_bf16_route_block_size(int(route_block_size));
  if (tile_valid.has_value()) {
    TORCH_CHECK(tile_valid->device() == q.device(),
                "bsa_bf16 metadata forward: tile_valid must use the Q device");
  }
  bsa_forward_metadata_into(
      q, k, v, indices, counts, o, nhd, head_chunk_size,
      int(route_block_size), tile_valid.value_or(at::Tensor()));
}

// Inspection seam: run the router only, return [counts, indices] (int32) like
// _C.sageattn_v3_hybrid_routing returns [lut, valid_block_num].
std::vector<at::Tensor> bsa_bf16_routing(const at::Tensor& q, const at::Tensor& k,
                                    bool nhd, double sparsity,
                                    int64_t route_block_size) {
  int const head_dim = nhd ? 2 : 1;
  TORCH_CHECK(q.is_xpu() && k.is_xpu() && q.dim() == 4 && k.dim() == 4 &&
                  q.size(head_dim) == k.size(head_dim) &&
                  q.size(3) == k.size(3),
              "bsa_bf16_attention routing needs XPU Q and K agreeing on heads and D");
  c10::DeviceGuard device_guard(q.device());
  auto xpu_stream = c10::xpu::getCurrentXPUStream(q.get_device());
  sycl::queue& queue = xpu_stream.queue();
  auto const [heads, sequence] = bsa_heads_sequence(q, nhd);
  auto const [heads_k, sequence_kv] = bsa_heads_sequence(k, nhd);
  (void)heads_k;
  check_bf16_route_block_size(int(route_block_size));
  BsaRouting routing = build_bsa_routing(
      queue, q, k, heads, sequence, sequence_kv, bsa_sparsity(sparsity), nhd,
      q.options().dtype(at::kFloat), int(route_block_size));
  return {routing.counts, routing.indices};
}

// Benchmarks (same shapes as the hybrid pair): e2e incl. quant + routing, and
// prepared-input BSA-only.
double bsa_bf16_qkv_benchmark(const at::Tensor& q, const at::Tensor& k,
                         const at::Tensor& v, int64_t warmup,
                         int64_t iterations, bool nhd, double sparsity,
                         int64_t head_chunk_size) {
  TORCH_CHECK(warmup >= 0 && iterations > 0,
              "bsa_bf16_attention benchmark requires warmup >= 0, iterations > 0");
  at::Tensor o = at::empty({q.sizes()}, q.options());
  auto xpu_stream = c10::xpu::getCurrentXPUStream(q.get_device());
  sycl::queue& queue = xpu_stream.queue();
  for (int64_t i = 0; i < warmup; ++i) {
    bsa_forward_into(
        q, k, v, o, nhd, sparsity, head_chunk_size,
        kDefaultRouteBlockSize);
  }
  queue.wait();
  auto t0 = std::chrono::high_resolution_clock::now();
  for (int64_t i = 0; i < iterations; ++i) {
    bsa_forward_into(
        q, k, v, o, nhd, sparsity, head_chunk_size,
        kDefaultRouteBlockSize);
  }
  queue.wait();
  auto t1 = std::chrono::high_resolution_clock::now();
  return double(std::chrono::duration_cast<std::chrono::microseconds>(
                    t1 - t0).count()) /
         (double(iterations) * 1000.0);
}

double bsa_bf16_kernel_benchmark(const at::Tensor& q, const at::Tensor& k,
                            const at::Tensor& v, int64_t warmup,
                            int64_t iterations, bool nhd, double sparsity,
                            int64_t head_chunk_size) {
  TORCH_CHECK(warmup >= 0 && iterations > 0,
              "bsa_bf16_attention kernel benchmark requires warmup >= 0, iterations > 0");
  c10::DeviceGuard device_guard(q.device());
  auto xpu_stream = c10::xpu::getCurrentXPUStream(q.get_device());
  sycl::queue& queue = xpu_stream.queue();
  auto const [heads, sequence] = bsa_heads_sequence(q, nhd);
  auto const [heads_k, sequence_kv] = bsa_heads_sequence(k, nhd);
  (void)heads_k;
  int const device_id = q.get_device();
  auto const float_options = q.options().dtype(at::kFloat);

  BsaPrep prep = bsa_prep(
      q, k, v, queue, heads, sequence, sequence_kv, nhd,
      kDefaultRouteBlockSize);
  BsaRouting routing = build_bsa_routing(
      queue, q, k, heads, sequence, sequence_kv, bsa_sparsity(sparsity), nhd,
      float_options, kDefaultRouteBlockSize);
  at::Tensor o = at::empty({q.sizes()}, q.options());

  for (int64_t i = 0; i < warmup; ++i) {
    bsa_attn_windowed<kDefaultRouteBlockSize>(
        prep, routing, o, queue, heads, sequence, sequence_kv, device_id,
        q.options().dtype(at::kByte), nhd, head_chunk_size);
  }
  queue.wait();
  auto t0 = std::chrono::high_resolution_clock::now();
  for (int64_t i = 0; i < iterations; ++i) {
    bsa_attn_windowed<kDefaultRouteBlockSize>(
        prep, routing, o, queue, heads, sequence, sequence_kv, device_id,
        q.options().dtype(at::kByte), nhd, head_chunk_size);
  }
  queue.wait();
  auto t1 = std::chrono::high_resolution_clock::now();
  return double(std::chrono::duration_cast<std::chrono::microseconds>(
                    t1 - t0).count()) /
         (double(iterations) * 1000.0);
}

}  // namespace FLASH_NAMESPACE
