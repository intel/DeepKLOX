/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// kpool index expansion + tail append.
//
// SYCL port of `_expand_pools_and_append_tail_kernel` /
// `expand_pools_and_append_tail`, which fuses `expand_pools_to_tokens` and
// `append_tail_to_topk` (the identity path -- no page_table, no topk_offsets --
// which is the only one the GLM-5.3-Flash indexer uses).
//
// Output is `[rows, n_groups * pool_size + pool_size - 1]` int32:
//   * columns [0, topk)        expand each selected pool id to its pool_size
//                              constituent token ids, propagating -1 for
//                              unfilled pool slots;
//   * columns [topk, out_cols) the request's trailing incomplete pool
//                              ("always select tail"), -1 beyond its length.
//
// Pure index arithmetic, and measured to be entirely launch-bound: at
// topk=2048 / pool=4 a row is only 2051 int32. The port exists to remove the
// Triton dispatch cost, not to speed up the arithmetic.

#include <ATen/ATen.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <sycl/sycl.hpp>

#include <algorithm>

#include "../register_policy.h"
#include "../sycl_launch.h"
#include "../utils.h"
#include "kpool_common.h"
#include "kpool_interface.h"

#if defined(__clang__)
#pragma clang diagnostic ignored "-Wpass-failed"
#endif

namespace {

using deepklox::kpool::SG_SIZE;

template <int GrfSize, typename idx_t> class KpoolExpandTailKernel;

static constexpr int WG_SIZE = 256;
// Columns handled per work-item, spaced WG_SIZE apart so neighbouring
// work-items always write neighbouring addresses. Assigning each work-item a
// CONSECUTIVE run instead lets the pool-id load be hoisted (one per run rather
// than one per column), but measured ~10% slower at 2048 rows, so the
// redundant gather is evidently already being coalesced and store locality
// matters more.
static constexpr int COLS_PER_ITEM = 4;
static constexpr int TILE_COLS = WG_SIZE * COLS_PER_ITEM;

} // namespace

template <int GrfSize, typename idx_t>
void launch_kpool_expand_tail(sycl::queue &queue,
                                     const idx_t *__restrict pool_ids,
                                     const int32_t *__restrict seq_lens,
                                     int32_t *__restrict out, int64_t rows,
                                     int topk, int out_cols, int pool_size,
                                     int64_t pid_stride0, int64_t out_stride0) {
  namespace syclex = sycl::ext::oneapi::experimental;

  // 2D range (row, column tile), mirroring the Triton grid. A flat 1D range
  // would need `idx / out_cols` and `idx % out_cols` per element, and
  // `out_cols` is not a power of two (topk + pool_size - 1 = 2051 for the
  // GLM-5.3-Flash shape), so that is two 64-bit integer divisions on every
  // output element -- measured at 4x slower than Triton at 2048 rows. Indexing
  // by group instead removes them entirely.
  //
  // Columns are strided by WG_SIZE across work-items, which keeps the stores
  // coalesced. The remaining cost is the pool-id gather, which every column in
  // a pool repeats;
  // reading it as int32 rather than int64 halves that traffic and was measured
  // to matter more than anything else here (74 us -> 34 us for the gather
  // alone at 2048 rows).
  // Size the grid to the HISTORY region only (topk columns), not out_cols.
  // out_cols = topk + pool_size - 1 = 2051 for GLM-5.3-Flash, which with
  // TILE_COLS=1024 rounds up to 3 tiles whose last one has 3 useful columns out
  // of 1024 -- a third of the work-groups doing essentially nothing, and every
  // item paying an `out_cols` bound check. topk is a multiple of pool_size and
  // in practice a power of two, so tiling it exactly costs nothing and the
  // history path below needs no bounds check at all. The pool_size-1 tail
  // columns are appended by tile 0.
  //
  // At least one tile is always launched: with n_groups == 0 there is no
  // history to expand, but the tail columns still have to be written, and a
  // zero-extent range would leave the freshly allocated output uninitialized.
  const int64_t n_tiles =
      std::max<int64_t>((topk + TILE_COLS - 1) / TILE_COLS, 1);
  sycl::range<2> global(static_cast<size_t>(rows),
                        static_cast<size_t>(n_tiles) * WG_SIZE);
  sycl::range<2> local(1, WG_SIZE);

  // `pool_size` is 4 or 16 in practice. When it is a power of two the
  // remaining per-element divide/modulo become a shift and a mask; otherwise
  // the kernel falls back to real division on a uniform branch.
  const int pool_shift =
      (pool_size & (pool_size - 1)) == 0 ? sycl::ctz(pool_size) : -1;

      struct Kernel {
        const idx_t *__restrict pool_ids;
        const int32_t *__restrict seq_lens;
        int32_t *__restrict out;
        int topk;
        int pool_size;
        int pool_shift;
        int64_t pid_stride0;
        int64_t out_stride0;

        auto get(syclex::properties_tag) const {
          return syclex::properties{syclex::sub_group_size<SG_SIZE>,
                                    DEEPKLOX_GRF_PROP(GrfSize)};
        }

        void operator()(sycl::nd_item<2> it) const {
          const int64_t row = static_cast<int64_t>(it.get_global_id(0));
          const int lane = static_cast<int>(it.get_local_id(1));
          const int tile = static_cast<int>(it.get_group(1));
          const int col0 = tile * TILE_COLS + lane;

          const int32_t seq_len = seq_lens[row];
          const int32_t n_pools =
              pool_shift >= 0 ? (seq_len >> pool_shift) : (seq_len / pool_size);
          const int32_t tail_start = n_pools * pool_size;
          const int32_t tail_count = seq_len - tail_start;

          const int64_t pid_row = row * pid_stride0;
          int32_t *dst_row = out + row * out_stride0;

      // History: expand each selected pool id to its constituent tokens.
#pragma unroll
          for (int r = 0; r < COLS_PER_ITEM; ++r) {
            const int col = col0 + r * WG_SIZE;
            if (col >= topk)
              break;
            const int g =
                pool_shift >= 0 ? (col >> pool_shift) : (col / pool_size);
            const idx_t pid = pool_ids[pid_row + g];
            dst_row[col] = (pid >= 0)
                               ? static_cast<int32_t>(pid * pool_size +
                                                      (col - g * pool_size))
                               : -1;
          }

          // Tail: the request's trailing incomplete pool, pool_size-1 columns.
          // Strided rather than one-shot so that a pool_size exceeding
          // WG_SIZE still writes every column.
          if (tile == 0) {
            for (int l = lane; l < pool_size - 1; l += WG_SIZE) {
              dst_row[topk + l] = (l < tail_count) ? (tail_start + l) : -1;
            }
          }
        }
      };
      deepklox::nd_launch<KpoolExpandTailKernel<GrfSize, idx_t>>(
          queue, sycl::nd_range<2>(global, local),
          Kernel{pool_ids, seq_lens, out, topk, pool_size, pool_shift,
                 pid_stride0, out_stride0});
}

at::Tensor kpool_expand_pools_and_append_tail(const at::Tensor &pool_ids,
                                              const at::Tensor &seq_lens,
                                              int64_t pool_size) {
  deepklox::kpool::check_same_xpu("kpool_expand", pool_ids, {&seq_lens});
  deepklox::kpool::check_xe3p("kpool_expand", pool_ids);
  deepklox::kpool::check_index_dtype("kpool_expand", seq_lens, "seq_lens");
  TORCH_CHECK(pool_ids.dim() == 2,
              "kpool_expand: pool_ids must be [rows, n_groups]");
  TORCH_CHECK(seq_lens.dim() == 1, "kpool_expand: seq_lens must be [rows]");
  TORCH_CHECK(pool_size > 0, "kpool_expand: pool_size must be positive");
  // Use the caller's index dtype as-is. Upcasting int32 pool ids to int64
  // would both cost a conversion kernel and double the traffic of the gather
  // that dominates this kernel.
  TORCH_CHECK(pool_ids.scalar_type() == at::kInt ||
                  pool_ids.scalar_type() == at::kLong,
              "kpool_expand: pool_ids must be int32 or int64");

  // Make the tensors' device current, so the current stream used below is
  // theirs. The PyTorch dispatcher inserts such a guard automatically for
  // registered ops, but these are plain pybind11 entry points and get none.
  const c10::DeviceGuard device_guard(pool_ids.device());

  const int64_t rows = pool_ids.size(0);
  const int64_t n_groups = pool_ids.size(1);
  const int64_t topk = n_groups * pool_size;
  const int64_t out_cols = topk + pool_size - 1;

  auto out = at::empty({rows, out_cols}, pool_ids.options().dtype(at::kInt));
  if (rows == 0 || out_cols == 0)
    return out;
  TORCH_CHECK(seq_lens.size(0) >= rows,
              "kpool_expand: seq_lens shorter than rows");

  auto pid_c = pool_ids.contiguous();
  auto seq_c = seq_lens.to(at::kInt).contiguous();
  const bool pid_is_long = pid_c.scalar_type() == at::kLong;

  auto &queue = c10::xpu::getCurrentXPUStream().queue();

#define RUN_KPOOL_EXPAND_T(GRF_SIZE, IDX_T)                                    \
  launch_kpool_expand_tail<GRF_SIZE, IDX_T>(                                   \
      queue, pid_c.data_ptr<IDX_T>(), seq_c.data_ptr<int32_t>(),               \
      out.data_ptr<int32_t>(), rows, static_cast<int>(topk),                   \
      static_cast<int>(out_cols), static_cast<int>(pool_size),                 \
      pid_c.stride(0), out.stride(0))

#define RUN_KPOOL_EXPAND(GRF_SIZE)                                             \
  do {                                                                         \
    if (pid_is_long) {                                                         \
      RUN_KPOOL_EXPAND_T(GRF_SIZE, int64_t);                                   \
    } else {                                                                   \
      RUN_KPOOL_EXPAND_T(GRF_SIZE, int32_t);                                   \
    }                                                                          \
  } while (0)

  if (is_xe3p_arch()) {
    RUN_KPOOL_EXPAND(128);
  } else {
    TORCH_CHECK(false, "kpool_expand: unsupported GPU architecture");
  }

#undef RUN_KPOOL_EXPAND
#undef RUN_KPOOL_EXPAND_T

  return out;
}

template void
launch_kpool_expand_tail<128, int32_t>(sycl::queue &, const int32_t *,
                                       const int32_t *, int32_t *, int64_t, int,
                                       int, int, int64_t, int64_t);
template void
launch_kpool_expand_tail<128, int64_t>(sycl::queue &, const int64_t *,
                                       const int32_t *, int32_t *, int64_t, int,
                                       int, int, int64_t, int64_t);
