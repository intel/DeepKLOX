// Copyright (C) 2026 Intel Corporation, All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <limits>

#include "hc_utils.hpp"
#include "hc_vec_kernels.hpp"

namespace hc_utils {

namespace hc = hc_kernels;

// Row counts below this use the decode row-norm configuration.
constexpr int64_t kRowNormFewRows = 256;
// hc_silu inputs below this many values use the scalar kernel, which has the
// lower latency at decode sizes.
constexpr int64_t kSiluVecMinValues = 1 << 16;
// hc_combine calls with fewer tokens use one chunk per work-item.
constexpr int64_t kCombineFewTokens = 64;

// Launch an elementwise HC kernel over [rows, hidden_chunks].
template <typename Kernel>
void launch_row_chunks(sycl::queue &queue, int64_t rows, int64_t hidden_chunks,
                       int items, int group_size, const Kernel &kernel) {
  if (rows == 0 || hidden_chunks == 0) {
    return;
  }
  const int64_t per_row = (hidden_chunks + items - 1) / items;
  const int64_t columns = round_up(per_row, group_size);
  deepklox::nd_launch<Kernel>(queue,
                              sycl::nd_range<2>(sycl::range<2>(rows, columns),
                                                sycl::range<2>(1, group_size)),
                              kernel);
}

// Launch one row-norm configuration.  Returns false when a row does not fit
// the register tile.
template <int SG, int Chunks, int Split, int RowsPerGroup, int Grf,
          bool HasBlock>
bool launch_row_norm_config(sycl::queue &queue, const at::Tensor &residual,
                            const bf16 *block_output, const bf16 *injection,
                            const at::Tensor &weight, bf16 *combined,
                            bf16 *normalized, int64_t rows, int64_t hc_count,
                            int64_t row_values, bool shared_weight,
                            float epsilon) {
  const int64_t row_chunks = row_values / hc::kChunkValues;
  constexpr int64_t kLanes = SG * Split;
  if (row_chunks > Chunks * kLanes) {
    return false;
  }
  using Kernel =
      hc::HcRowNormVecKernel<SG, Chunks, Split, RowsPerGroup, Grf, HasBlock>;
  const int64_t groups = (rows + RowsPerGroup - 1) / RowsPerGroup;
  deepklox::nd_launch<Kernel>(
      queue,
      sycl::nd_range<1>(sycl::range<1>(groups * Kernel::kGroupSize),
                        sycl::range<1>(Kernel::kGroupSize)),
      Kernel(reinterpret_cast<const hc::Chunk *>(residual.data_ptr()),
             reinterpret_cast<const hc::Chunk *>(block_output), injection,
             reinterpret_cast<const hc::Chunk *>(weight.data_ptr()),
             reinterpret_cast<hc::Chunk *>(combined),
             reinterpret_cast<hc::Chunk *>(normalized), rows,
             static_cast<int>(hc_count), static_cast<int>(row_chunks),
             shared_weight, epsilon));
  return true;
}

// Vectorized combine + grouped Gemma RMSNorm (block_output == nullptr gives
// the plain norm).  Returns false if the fast path does not apply.
template <bool HasBlock>
bool launch_row_norm_vec(sycl::queue &queue, const at::Tensor &residual,
                         const bf16 *block_output, const bf16 *injection,
                         const at::Tensor &weight, bf16 *combined,
                         bf16 *normalized, int64_t hc_count, int64_t row_values,
                         bool shared_weight, float epsilon) {
  if (row_values % hc::kChunkValues != 0 ||
      !hc::aligned16(residual.data_ptr()) ||
      !hc::aligned16(weight.data_ptr()) || !hc::aligned16(normalized) ||
      (HasBlock &&
       (!hc::aligned16(block_output) || !hc::aligned16(combined)))) {
    return false;
  }
  const int64_t rows = residual.numel() / row_values;
  if (rows > std::numeric_limits<int32_t>::max()) {
    return false;
  }
#define HC_ROW_NORM(SG, CHUNKS, SPLIT, ROWS, GRF)                              \
  launch_row_norm_config<SG, CHUNKS, SPLIT, ROWS, GRF, HasBlock>(              \
      queue, residual, block_output, injection, weight, combined, normalized,  \
      rows, hc_count, row_values, shared_weight, epsilon)
  // Few rows (decode): 20 sub-groups per row, one chunk per lane, for
  // latency.  Many rows (prefill): 4 sub-groups per row with 5 chunks per
  // lane in registers and 4 rows per work-group (sweep winners on Xe3p).
  if (rows < kRowNormFewRows) {
    return HC_ROW_NORM(16, 1, 20, 1, 128);
  }
  return HC_ROW_NORM(16, 5, 4, 4, 128);
#undef HC_ROW_NORM
}

} // namespace hc_utils
