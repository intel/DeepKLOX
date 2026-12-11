/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

// Shared top-k selection helpers for the BSA routers (bsa64 + bsa_bf16).
//
// Wide XPU topk does not satisfy the router's exact, unique-index contract.
// Use deterministic integer-key bisection beyond the proven-safe width.

#include <cstdint>

#include <ATen/ATen.h>

#include "../namespace_config.h"

namespace FLASH_NAMESPACE::bsa::routing {

inline constexpr int64_t kTopkMaxSafeCols = 4096;  // last width proven clean
inline constexpr int64_t kMaxTopkScoreElements =
    int64_t(64) * 1024 * 1024 / sizeof(float);
inline constexpr int64_t kMaxBsearchScoreElements =
    int64_t(16) * 1024 * 1024 / sizeof(float);

// Bit-ordered integer-key bisection top-k: returns [rows, selected] int32,
// strictly ascending within each row (ties broken toward the lower block id),
// the same contract as the topk+sort path. Float-domain bisection can stop one
// ULP above the k-th value. Integer keys give an exact 16-bit BF16 or 32-bit
// FP32 search and let ties at the upper bound fill to k.
inline at::Tensor select_topk_bsearch(const at::Tensor& scores_2d,
                                      int64_t selected) {
  auto sizes = scores_2d.sizes();
  int64_t const rows = sizes[0], cols = sizes[1];
  bool const bf16 = scores_2d.scalar_type() == at::kBFloat16;
  TORCH_CHECK(bf16 || scores_2d.scalar_type() == at::kFloat,
              "BSA bisection TopK: expected FP32 or BF16 scores");
  int64_t const sign = bf16 ? 0x8000 : int64_t(0x80000000);
  // Order-preserving integer key map: sign bit set -> below +0 with
  // key decreasing in magnitude; clear -> above, increasing.
  // BF16 keys and their midpoint sums fit int32; FP32 retains int64 keys.
  at::Tensor bits = scores_2d.view(bf16 ? at::kShort : at::kInt)
                        .to(bf16 ? at::kInt : at::kLong);
  at::Tensor mag = at::bitwise_and(bits, at::Scalar(sign - 1));
  at::Tensor keys = at::where(bits < 0,
                              at::rsub(mag, at::Scalar(sign - 1)),
                              at::add(mag, at::Scalar(sign)));
  if (bf16) {
    // Match native BF16 ordering. Leave the legacy FP32 mapping unchanged.
    keys = at::where(mag == 0, at::Scalar(int64_t(0x8000)), keys);
    keys = at::where(mag > 0x7f80, at::Scalar(int64_t(0xffff)), keys);
  }
  at::Tensor lo = keys.amin(-1, /*keepdim=*/true);
  at::Tensor hi = keys.amax(-1, /*keepdim=*/true);
  for (int it = 0; it < (bf16 ? 16 : 32); ++it) {
    at::Tensor mid = (lo + hi).div(2, "floor");
    at::Tensor cnt = (keys > mid).sum(-1, /*keepdim=*/true);
    at::Tensor go_up = cnt < selected;  // too few above -> lower the threshold
    hi = at::where(go_up, mid, hi);
    lo = at::where(go_up, lo, mid);
  }
  at::Tensor gt = keys > hi;                        // count < k (invariant)
  at::Tensor n_gt = gt.sum(-1);                     // [rows] int64
  at::Tensor eq = keys == hi;                       // ties at the boundary
  at::Tensor cum_eq = eq.to(at::kInt).cumsum(-1);   // 1-based tie ranks
  at::Tensor need = (selected - n_gt).unsqueeze(1);  // [rows, 1]
  at::Tensor keep = gt | (eq & (cum_eq <= need));
  at::Tensor pos = keep.to(at::kInt).cumsum(-1) - 1;  // destination slot
  keep = keep & (pos < selected);  // paranoid clamp; no-op under the invariants
  // Row-major masked_select keeps columns ascending within each row, so the
  // scattered ids land in strictly ascending order by construction.
  at::Tensor lin = pos.masked_select(keep).to(at::kLong);
  at::Tensor row_ix = at::arange(rows, scores_2d.options().dtype(at::kLong))
                          .unsqueeze(1)
                          .expand({rows, cols})
                          .masked_select(keep);
  at::Tensor vals = at::arange(cols, scores_2d.options().dtype(at::kLong))
                        .unsqueeze(0)
                        .expand({rows, cols})
                        .masked_select(keep);
  at::Tensor ids =
      at::zeros({rows, selected}, scores_2d.options().dtype(at::kInt));
  ids.view(-1)
      .index_put_({row_ix * selected + lin}, vals.to(at::kInt));
  return ids;
}

// Host-side contract check shared by both routers' retry loops: ids_2d must
// be a CPU int32 [rows, capacity] tensor, every row strictly ascending, in
// [0, kv_blocks), one entry per slot.
inline bool indices_ok(at::Tensor const& ids_cpu, int64_t kv_blocks,
                       int64_t selected) {
  int const* ii = ids_cpu.data_ptr<int>();
  int64_t const rows = ids_cpu.size(0);
  for (int64_t row = 0; row < rows; ++row) {
    int prev = -1;
    for (int64_t slot = 0; slot < selected; ++slot) {
      int const x = ii[row * selected + slot];
      if (x < 0 || x >= kv_blocks || x <= prev) {
        return false;
      }
      prev = x;
    }
  }
  return true;
}

inline bool indices_ok_device(at::Tensor const& ids, int64_t kv_blocks,
                              int64_t selected) {
  at::Tensor in_range = ids.ge(0).logical_and(ids.lt(kv_blocks));
  if (!at::all(in_range).item<bool>()) {
    return false;
  }
  if (selected <= 1) {
    return true;
  }
  at::Tensor increasing =
      ids.slice(1, 1, selected).gt(ids.slice(1, 0, selected - 1));
  return at::all(increasing).item<bool>();
}

}  // namespace FLASH_NAMESPACE::bsa::routing
