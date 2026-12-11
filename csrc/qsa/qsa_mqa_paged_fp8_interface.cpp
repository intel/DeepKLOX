/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// Qwen sparse attention (QSA) -- Xe3P FP8 indexer-scoring prefill host wrapper.
//
// Self-contained host side for deepklox.qsa_mqa_paged_fp8(). Q/K are unscaled
// E4M3 payloads, matching the NVIDIA Triton prefill path. The device kernel
// lives in xe_3/qsa_mqa_paged_fp8_kernel.hpp.

#include <cstdint>
#include <limits>
#include <optional>

#include <torch/all.h>

#include "utils.h"
#include "qsa_mqa_paged_params.h"
#include "xe_3/qsa_mqa_paged_fp8_kernel.hpp"

namespace FLASH_NAMESPACE {

namespace {

void check_dense_1d(const at::Tensor &t, const char *name) {
  TORCH_CHECK(t.dim() == 1, "qsa_mqa_paged_fp8: ", name, " must be 1-D");
  TORCH_CHECK(t.stride(0) == 1,
              "qsa_mqa_paged_fp8: ", name, " must be contiguous");
}

} // namespace

at::Tensor
qsa_mqa_paged_fp8(
    const at::Tensor &q, const at::Tensor &k_cache,
    const at::Tensor &page_table, const at::Tensor &query_start_loc,
    const at::Tensor &visible_blocks, int64_t max_query_len,
    std::optional<int64_t> num_columns,
    std::optional<double> score_scale) {
  CHECK_DEVICE(q);
  const at::DeviceGuard guard(q.device());
  TORCH_CHECK(is_xe3p_arch(q.device().index()),
              "qsa_mqa_paged_fp8: this binary contains Xe3P QSA kernels, but "
              "q's device is not Xe3P");

  for (const at::Tensor *t :
       {&k_cache, &page_table, &query_start_loc, &visible_blocks})
    TORCH_CHECK(t->device() == q.device(),
                "qsa_mqa_paged_fp8: all operands must be on q's device");

    // TODO: Add kernel specializations and dispatch for other head counts and
    // head dimensions. The current Xe3P FP8 kernel supports only H=4, D=128.
  TORCH_CHECK(q.dim() == 3 && q.size(1) == 4 && q.size(2) == 128,
              "qsa_mqa_paged_fp8: q must be [rows, 4, 128]");
  TORCH_CHECK(q.scalar_type() == at::kFloat8_e4m3fn,
              "qsa_mqa_paged_fp8: q must be float8_e4m3fn");
  TORCH_CHECK(q.is_xpu() && q.stride(2) == 1 && q.stride(1) == 128 &&
                  q.stride(0) == int64_t{4} * 128,
              "qsa_mqa_paged_fp8: q must be contiguous XPU [rows, 4, 128]");

  TORCH_CHECK(k_cache.dim() == 4 && k_cache.size(2) == 1 &&
                  k_cache.size(3) == 128 &&
                  k_cache.scalar_type() == at::kFloat8_e4m3fn &&
                  k_cache.stride(3) == 1 && k_cache.stride(2) == 128 &&
                  k_cache.stride(1) == 128 &&
                  k_cache.stride(0) >= k_cache.size(1) * 128 &&
                  (k_cache.stride(0) % 64) == 0 &&
                  (reinterpret_cast<uintptr_t>(k_cache.const_data_ptr()) % 64) == 0,
              "qsa_mqa_paged_fp8: k_cache must be 64-byte aligned float8_e4m3fn "
              "[pages, page_size, 1, 128] with 64-byte aligned page stride >= page_size * 128");

  TORCH_CHECK(page_table.dim() == 2 &&
                  page_table.scalar_type() == at::kInt &&
                  page_table.stride(1) == 1,
              "qsa_mqa_paged_fp8: page_table must be row-contiguous int32");
  TORCH_CHECK(query_start_loc.scalar_type() == at::kInt,
              "qsa_mqa_paged_fp8: query_start_loc must be int32");
  check_dense_1d(query_start_loc, "query_start_loc");
  TORCH_CHECK(visible_blocks.scalar_type() == at::kInt,
              "qsa_mqa_paged_fp8: visible_blocks must be int32");
  check_dense_1d(visible_blocks, "visible blocks");

  const int64_t rows = q.size(0);
  const int64_t num_requests = page_table.size(0);
  const int64_t page_table_width = page_table.size(1);
  const int64_t page_size = k_cache.size(1);
  const int64_t num_pages = k_cache.size(0);
  TORCH_CHECK(rows <= std::numeric_limits<int32_t>::max() &&
                  page_size <= std::numeric_limits<int32_t>::max() &&
                  num_pages <= std::numeric_limits<int32_t>::max() &&
                  num_requests <= std::numeric_limits<int32_t>::max() &&
                  page_table_width <= std::numeric_limits<int32_t>::max() &&
                  max_query_len <= std::numeric_limits<int32_t>::max() - 15,
              "qsa_mqa_paged_fp8: a dimension exceeds int32 range");
  TORCH_CHECK(page_size > 0,
              "qsa_mqa_paged_fp8: page_size must be positive");
  TORCH_CHECK(query_start_loc.numel() == num_requests + 1,
              "qsa_mqa_paged_fp8: query_start_loc length must equal "
              "num_requests + 1");
  TORCH_CHECK(visible_blocks.numel() == rows,
              "qsa_mqa_paged_fp8: visible_blocks must match q rows");
  TORCH_CHECK(max_query_len >= 0 && (rows == 0 || max_query_len > 0),
              "qsa_mqa_paged_fp8: max_query_len must be positive for "
              "non-empty q");

  // NVIDIA FP8 prefill computes sum_h(relu(dot(Q_h, K))) without the
  // sqrt(head_dim) divisor used by the BF16 decode API.
  const double score_divisor =
      score_scale.has_value() ? score_scale.value() : 1.0;
  TORCH_CHECK(score_divisor > 0.0,
              "qsa_mqa_paged_fp8: score scale must be positive");
  const int64_t capacity = page_table_width * page_size;
  const int64_t columns =
      num_columns.has_value() ? num_columns.value() : capacity;
  TORCH_CHECK(columns >= 0 && columns <= capacity,
              "qsa_mqa_paged_fp8: score width must be in [0, cache capacity]");
  TORCH_CHECK(columns <= std::numeric_limits<int32_t>::max(),
              "qsa_mqa_paged_fp8: a dimension exceeds int32 range");

  // The kernel keeps rounded tile counts and the linear grid in int32.
  if (rows > 0 && columns > 0) {
    constexpr int mapping = 4;
    using Kernel = qsa_mqa_paged_fp8_kernel_t<8, 512, mapping, 64>;
    constexpr int64_t limit = std::numeric_limits<int32_t>::max();
    const bool contiguous_pages =
        k_cache.stride(0) == page_size * int64_t{128};
    const bool fits_2d_surface =
        num_pages * page_size < (int64_t{1} << 24);
    const bool paged_tiling =
        !contiguous_pages || !fits_2d_surface ||
        (page_size != 64 && page_size != 208 && page_size != 416);
    TORCH_CHECK(columns <= limit - (Kernel::ColumnsPerWg - 1) &&
                    page_size <= limit - (Kernel::ColumnsPerWg - 1) &&
                    (!paged_tiling || columns <= limit - (page_size - 1)),
                "qsa_mqa_paged_fp8: tile rounding exceeds int32 range");
    const int64_t row_tiles_per_request =
        (max_query_len + Kernel::RowsPerWg - 1) / Kernel::RowsPerWg;
    const int64_t rect_row_tiles = num_requests * row_tiles_per_request;
    const int64_t compact_row_tiles =
        (rows / Kernel::RowsPerWg) + num_requests;
    const int64_t row_tiles =
        compact_row_tiles < rect_row_tiles ? compact_row_tiles : rect_row_tiles;
    const int64_t column_tiles = paged_tiling
        ? ((columns + page_size - 1) / page_size) *
              ((page_size + Kernel::ColumnsPerWg - 1) / Kernel::ColumnsPerWg)
        : (columns + Kernel::ColumnsPerWg - 1) / Kernel::ColumnsPerWg;
    TORCH_CHECK(column_tiles <= limit - (Kernel::PagesPerWg - 1),
                "qsa_mqa_paged_fp8: column tile count exceeds int32 range");
    const int64_t page_groups =
        (column_tiles + Kernel::PagesPerWg - 1) / Kernel::PagesPerWg;
    TORCH_CHECK(rows - 1 <= limit - (row_tiles_per_request - 1) * Kernel::RowsPerWg &&
                    rect_row_tiles <= limit && row_tiles <= limit &&
                    page_groups <= limit / mapping &&
                    rect_row_tiles <= limit / page_groups &&
                    row_tiles <= limit / page_groups,
                "qsa_mqa_paged_fp8: launch tile count exceeds int32 range");
    TORCH_CHECK(num_pages * page_size <= limit,
                "qsa_mqa_paged_fp8: cache row count exceeds int32 range");
    TORCH_CHECK(page_size < (int64_t{1} << 24),
                "qsa_mqa_paged_fp8: page_size exceeds 24-bit Block2D surface height limit");
  }

  if (rows == 0 || columns == 0) {
    return torch::empty({rows, columns}, q.options().dtype(torch::kFloat32));
  }
  TORCH_CHECK(num_pages > 0 && num_requests > 0 && page_table_width > 0,
              "qsa_mqa_paged_fp8: cache and page table must be non-empty");

  // Pad row stride to 16 FP32 elements (64 bytes) so Xe3P Block2D stores
  // always satisfy the 64-byte pitch alignment requirement.
  const int64_t padded_columns = (columns + 15) & ~int64_t{15};
  TORCH_CHECK(padded_columns <= std::numeric_limits<int32_t>::max(),
              "qsa_mqa_paged_fp8: padded score width exceeds int32 range");
  auto logits_storage =
      torch::empty({rows, padded_columns}, q.options().dtype(torch::kFloat32));
  auto logits =
      logits_storage.narrow(/*dim=*/1, /*start=*/0, /*length=*/columns);

  QsaMqaPagedFp8Params params{};
  params.q_ptr = q.const_data_ptr();
  params.k_cache_ptr = k_cache.const_data_ptr();
  params.page_table_ptr = page_table.const_data_ptr<int32_t>();
  params.query_start_loc_ptr = query_start_loc.const_data_ptr<int32_t>();
  params.visible_blocks_ptr = visible_blocks.const_data_ptr<int32_t>();
  // Build O(1) device-side compact row-tile lookup only for mixed batches
  // (compact_row_tiles < rect_row_tiles); zero host sync, XPUGraph-safe.
  constexpr int kRowsPerWg = 16;
  const int64_t rect_tiles =
      num_requests * ((max_query_len + kRowsPerWg - 1) / kRowsPerWg);
  const int64_t compact_tiles = (rows / kRowsPerWg) + num_requests;
  at::Tensor compact_tile_map;
  if (compact_tiles < rect_tiles) {
    compact_tile_map =
        torch::empty({compact_tiles}, q.options().dtype(torch::kInt64));
    auto *map_ptr =
        reinterpret_cast<uint64_t *>(compact_tile_map.data_ptr<int64_t>());
    launch_build_compact_tile_map(
        params.query_start_loc_ptr, static_cast<int>(num_requests),
        static_cast<int>(rows), static_cast<int>(compact_tiles), map_ptr);
    params.compact_tile_map_ptr = map_ptr;
  } else {
    params.compact_tile_map_ptr = nullptr;
  }
  params.logits_ptr = logits.data_ptr<float>();
  params.q_row_stride = q.stride(0);
  params.q_head_stride = q.stride(1);
  params.k_page_stride = k_cache.stride(0);
  params.k_pos_stride = k_cache.stride(1);
  params.page_table_stride = page_table.stride(0);
  params.logits_row_stride = logits.stride(0);
  params.inv_score_divisor = static_cast<float>(1.0 / score_divisor);
  params.rows = static_cast<int>(rows);
  params.num_columns = static_cast<int>(columns);
  params.num_pages = static_cast<int>(num_pages);
  params.num_requests = static_cast<int>(num_requests);
  params.max_query_len = static_cast<int>(max_query_len);
  params.page_size = static_cast<int>(page_size);
  params.page_table_width = static_cast<int>(page_table_width);

  launch_qsa_mqa_paged_fp8(params);
  return logits;
}

} // namespace FLASH_NAMESPACE
