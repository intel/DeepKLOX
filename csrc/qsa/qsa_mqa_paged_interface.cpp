/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// Qwen sparse attention (QSA) -- host side of the indexer scoring kernel.
//
// Mirrors the upstream Triton `qsa_mqa_paged` wrapper: same argument order,
// same defaults, and the same caller-supplied visible_blocks input.
// Xe3P uses a row-oriented kernel for decode and a K-reusing kernel for
// prefill.

#include <algorithm>
#include <cmath>
#include <cstdint>

#include <ATen/DeviceGuard.h>
#include <torch/all.h>

#include "qsa.h"
#include "qsa_arch.h"
#include "xe_3/qsa_mqa_paged_kernel.hpp"
#include "xe_3/qsa_mqa_paged_progressive_kernel.hpp"

namespace FLASH_NAMESPACE {

namespace {

// Q lives in registers, so the head count and head dim are compile-time
// constants.  Only Qwen3.8-Flash-Next's indexer is built: 4 heads of 128 dims
// (the indexer is replicated, so this holds at every TP size).
constexpr int kIndexerHeadDim = 128;
constexpr int kIndexerHeads = 4;

// K footprint up to which the Xe3P kernel keeps K L2-cached (the device L2
// is 32 MB; leave room for the logits and the page tables).
constexpr int64_t kQsaMqaL2CachedBytes = int64_t{24} << 20;

// `dpas_ok` checks the Xe3P DPAS kernel's alignment requirements.
void dispatch_kernel(int head_dim, int num_heads,
                     const QsaMqaPagedParams &params, bool dpas_ok) {
  TORCH_CHECK(head_dim == kIndexerHeadDim && num_heads == kIndexerHeads,
              "qsa_mqa_paged: built for num_heads=", kIndexerHeads,
              " and head_dim=", kIndexerHeadDim,
              " (Qwen3.8-Flash-Next indexer), got num_heads=", num_heads,
              " and head_dim=", head_dim);
  if (dpas_ok) {
    if (params.rows_per_block > 1)
      launch_qsa_mqa_paged_xe3_progressive<kIndexerHeadDim, kIndexerHeads>(
          params);
    else
      launch_qsa_mqa_paged_xe3<kIndexerHeadDim, kIndexerHeads>(params);
    return;
  } else {
    TORCH_CHECK(false, "qsa_mqa_paged: Xe3P kernel requires aligned Q and K");
  }
}

void check_dense_1d(const at::Tensor &t, const char *name) {
  TORCH_CHECK(t.dim() == 1, "qsa_mqa_paged: ", name, " must be 1-D");
  TORCH_CHECK(t.stride(0) == 1, "qsa_mqa_paged: ", name, " must be contiguous");
}

} // namespace

at::Tensor qsa_mqa_paged(const at::Tensor &q, const at::Tensor &k_cache,
                         const at::Tensor &page_table,
                         const at::Tensor &token_to_req,
                         const at::Tensor &visible_blocks,
                         std::optional<int64_t> num_columns,
                         std::optional<double> score_scale) {
  TORCH_CHECK(q.is_xpu(), "qsa_mqa_paged: q must live on an XPU device");
  // The arch check, the allocations and the kernel queue all follow the
  // current device, so make it q's before any of them.
  const at::DeviceGuard guard(q.device());
  qsa_check_device_arch("qsa_mqa_paged");
  for (const at::Tensor *t :
       {&k_cache, &page_table, &token_to_req, &visible_blocks})
    TORCH_CHECK(t->device() == q.device(),
                "qsa_mqa_paged: all operands must be on q's device (",
                q.device(), ")");

  TORCH_CHECK(q.dim() == 3, "qsa_mqa_paged: q must be [rows, num_heads, head_dim]");
  TORCH_CHECK(q.scalar_type() == at::kBFloat16, "qsa_mqa_paged: q must be bf16");
  TORCH_CHECK(q.stride(2) == 1, "qsa_mqa_paged: q head_dim must be contiguous");

  TORCH_CHECK(k_cache.dim() == 4 && k_cache.size(2) == 1,
              "qsa_mqa_paged: cache must be [pages, page_size, 1, head_dim]");
  TORCH_CHECK(k_cache.scalar_type() == at::kBFloat16,
              "qsa_mqa_paged: cache must be bf16");
  TORCH_CHECK(k_cache.size(3) == q.size(2),
              "qsa_mqa_paged: query and cache head dimensions must match");
  TORCH_CHECK(k_cache.stride(3) == 1,
              "qsa_mqa_paged: cache head_dim must be contiguous");

  TORCH_CHECK(page_table.dim() == 2,
              "qsa_mqa_paged: page table must be two-dimensional");
  TORCH_CHECK(page_table.scalar_type() == at::kInt,
              "qsa_mqa_paged: page table must be int32");
  TORCH_CHECK(page_table.stride(1) == 1,
              "qsa_mqa_paged: page table rows must be contiguous");

  TORCH_CHECK(token_to_req.scalar_type() == at::kInt,
              "qsa_mqa_paged: request mapping must be int32");
  check_dense_1d(token_to_req, "request mapping");
  TORCH_CHECK(visible_blocks.scalar_type() == at::kInt,
              "qsa_mqa_paged: visible blocks must be int32, got ",
              visible_blocks.scalar_type());
  check_dense_1d(visible_blocks, "visible blocks");

  const int64_t rows = q.size(0);
  const int64_t num_heads = q.size(1);
  const int64_t head_dim = q.size(2);
  const int64_t num_requests = page_table.size(0);
  const int64_t page_table_width = page_table.size(1);
  const int64_t page_size = k_cache.size(1);
  const int64_t num_pages = k_cache.size(0);

  TORCH_CHECK(token_to_req.numel() == rows,
              "qsa_mqa_paged: request mapping must match query rows");
  TORCH_CHECK(visible_blocks.numel() == rows,
              "qsa_mqa_paged: visible blocks must match query rows");

  const double score_divisor =
      score_scale.has_value() ? score_scale.value()
                              : std::sqrt(static_cast<double>(head_dim));
  TORCH_CHECK(score_divisor > 0.0, "qsa_mqa_paged: score scale must be positive");

  const int64_t capacity = page_table_width * page_size;
  const int64_t columns = num_columns.has_value() ? num_columns.value() : capacity;
  TORCH_CHECK(columns >= 0, "qsa_mqa_paged: score width must be non-negative");
  TORCH_CHECK(page_size > 0, "qsa_mqa_paged: page_size must be positive");

  auto logits = torch::empty({rows, columns},
                             q.options().dtype(torch::kFloat32));

  // Matches the Triton wrapper, which returns the (uninitialised) buffer
  // without launching in this case.
  if (rows == 0 || columns == 0)
    return logits;

  TORCH_CHECK(num_pages > 0 && page_size > 0 && num_requests > 0 &&
                  page_table_width > 0,
              "qsa_mqa_paged: cache and page table must be non-empty");

  // DPAS needs aligned Q head rows and dword-aligned K rows. clone also
  // realigns contiguous views with misaligned storage offsets.
  auto kernel_q = q;
  auto kernel_k = k_cache;
  if (reinterpret_cast<uintptr_t>(q.const_data_ptr()) % 16 != 0 ||
      (q.stride(0) * 2) % 16 != 0 || (q.stride(1) * 2) % 16 != 0)
    kernel_q = q.clone(at::MemoryFormat::Contiguous);
  if (reinterpret_cast<uintptr_t>(k_cache.const_data_ptr()) % 4 != 0 ||
      (k_cache.stride(0) * 2) % 4 != 0 || (k_cache.stride(1) * 2) % 4 != 0)
    kernel_k = k_cache.clone(at::MemoryFormat::Contiguous);

  QsaMqaPagedParams params{};
  params.q_ptr = kernel_q.const_data_ptr();
  params.k_cache_ptr = kernel_k.const_data_ptr();
  params.page_table_ptr = page_table.const_data_ptr<int32_t>();
  params.token_to_req_ptr = token_to_req.const_data_ptr<int32_t>();
  params.visible_ptr = visible_blocks.const_data_ptr<int32_t>();
  params.logits_ptr = logits.data_ptr<float>();

  params.q_row_stride = kernel_q.stride(0);
  params.q_head_stride = kernel_q.stride(1);
  params.k_page_stride = kernel_k.stride(0);
  params.k_pos_stride = kernel_k.stride(1);
  params.page_table_stride = page_table.stride(0);
  params.logits_row_stride = logits.stride(0);

  params.inv_score_divisor = static_cast<float>(1.0 / score_divisor);

  params.rows = static_cast<int>(rows);
  params.num_columns = static_cast<int>(columns);
  params.num_pages = static_cast<int>(num_pages);
  params.num_requests = static_cast<int>(num_requests);
  params.page_size = static_cast<int>(page_size);
  params.page_table_width = static_cast<int>(page_table_width);

  // Power-of-two pages get shift/mask column splitting; anything else falls
  // back to a (uniform, once per column) integer division in the kernel.
  params.page_shift = -1;
  if ((page_size & (page_size - 1)) == 0) {
    int shift = 0;
    while ((int64_t{1} << shift) < page_size)
      ++shift;
    params.page_shift = shift;
  }

  // The kernel reads head_dim/16 bf16 per lane as one vector message; fall back
  // to scalar loads if the cache base or its strides are not wide enough
  // aligned for that.
  const int64_t elems_per_lane = head_dim / 16;
  const int64_t vector_bytes = elems_per_lane * 2;
  params.k_vector_aligned =
      (reinterpret_cast<uintptr_t>(params.k_cache_ptr) % vector_bytes == 0) &&
      ((params.k_page_stride * 2) % vector_bytes == 0) &&
      ((params.k_pos_stride * 2) % vector_bytes == 0);

  // Estimate distinct K bytes per request rather than per query row. Prefill
  // reuses compressed K across many rows; decode may scan separate requests.
  const int64_t row_bytes = head_dim * 2;
  const int64_t scans = std::min(rows, num_requests);
  const int64_t k_footprint =
      std::min(scans * columns, num_pages * page_size) * row_bytes;
  params.k_stream = k_footprint > kQsaMqaL2CachedBytes ? 1 : 0;

  // One K gather serves up to four query rows. Decode requests usually select
  // the one-row variant.
  const int64_t rows_per_scan = rows / std::max<int64_t>(scans, 1);
  params.rows_per_block = rows_per_scan >= 4 ? 4 : rows_per_scan >= 2 ? 2 : 1;

  // Choose the widest column window that leaves enough row-column work groups.
  constexpr int64_t kMinSubgroups = 4096;
  const int64_t row_subgroups =
      (rows + params.rows_per_block - 1) / params.rows_per_block;
  params.col_groups = 1;
  // Keep each window at most one page wide for the two-page address path.
  for (const int64_t candidate : {int64_t{32}, int64_t{16}, int64_t{4}}) {
    if (16 * candidate > page_size)
      continue;
    const int64_t tiles = (columns + 16 * candidate - 1) / (16 * candidate);
    if (tiles * row_subgroups >= kMinSubgroups) {
      params.col_groups = static_cast<int>(candidate);
      break;
    }
  }

  // The logits are never read back by this kernel, and at one fp32 per
  // (row, column) they dwarf the L2 whenever the scored area does; keeping
  // them out of it preserves the K and Q reuse.
  params.logits_stream =
      rows * columns * 4 > kQsaMqaL2CachedBytes ? 1 : 0;

  // The Xe3P DPAS kernel block-loads Q (16 B per head row) and gathers K rows
  // as dwords.
  const bool dpas_ok =
      (reinterpret_cast<uintptr_t>(params.q_ptr) % 16 == 0) &&
      ((params.q_row_stride * 2) % 16 == 0) &&
      ((params.q_head_stride * 2) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(params.k_cache_ptr) % 4 == 0) &&
      ((params.k_page_stride * 2) % 4 == 0) &&
      ((params.k_pos_stride * 2) % 4 == 0);

  dispatch_kernel(static_cast<int>(head_dim), static_cast<int>(num_heads),
                  params, dpas_ok);

  return logits;
}

} // namespace FLASH_NAMESPACE
