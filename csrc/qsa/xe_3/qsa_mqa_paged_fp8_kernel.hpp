/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// Qwen sparse-attention indexer scoring, Xe3P FP8 prefill path.
//
// Q/K are unscaled E4M3 payloads, matching the NVIDIA Triton prefill path.
// A work-group covers 16 query rows (M64 = 16 rows x 4 heads) and sweeps
// 64-column score tiles. Four subgroups own 16 columns of each tile.
// Request-local row tiles keep Q resident in registers and feed E4M3 payloads
// directly to Xe DPAS. query_start_loc drives the row grid, so no tile crosses
// a request boundary and every non-empty tile uses DPAS.
//
// Dispatch by page size (launch_qsa_mqa_paged_fp8):
//   - 64:  run_dpas_64, incremental K payload/prefetch, tile == page.
//   - 416, 208 (multiple of 16, > 64, not a multiple of 64): run_dpas_416 with
//          constexpr page size. Score tiles are global 64-column tiles (no
//          partial tails); the tiles that straddle a page use a subgroup-gated
//          crossing so each subgroup issues one page-aligned DPAS. Each size
//          needs its own constexpr kernel, so only the sizes in use are
//          instantiated in launch_qsa_mqa_paged_fp8.
//   - else: run_dpas_paged (page-aligned compute tiling). Tile boundaries
//          follow page boundaries, so a tile never crosses a page: one
//          runtime-generic kernel serves any page size. Each page is covered by
//          ceil(page_size/64) sub-tiles; only the last sub-tile of a page may
//          be a partial, N-masked tile. This is also the fallback for sizes
//          below 64 and sizes without a crossing instantiation.
//
// For the crossing path, a page-aligned crossing assigns its page fragments to
// the corresponding column subgroups so each subgroup executes only one
// page-aligned DPAS (the split follows page_size % 64: 416 -> 32+32; 208 ->
// 16+48 / 32+32 / 48+16). A crossing is split into two page-aligned parts;
// each subgroup executes only the part containing its columns. Tiles fully
// masked for every row are skipped. Masked suffix columns are unspecified: the
// crossing path may overwrite the remainder of its last computed 64-column
// tile so it can retain block2D stores. The downstream top-k must use the
// precomputed visible-column counts.

#pragma once

#include <cstdint>
#include "../../register_policy.h"
#include "../../sycl_launch.h"
#include <sycl/sycl.hpp>

#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include "cutlass/cutlass.h"
#include "cutlass/device_kernel.h"
#include "cute/numeric/integral_constant.hpp"
#include "cutlass/numeric_types.h"
#include "cutlass/platform/platform.h"
#include "cutlass/subbyte_reference.h"
#include "cutlass/util/packed_stride.hpp"

// CuTE's Xe DPAS declarations require tensor/integer definitions first.
#include "cute/algorithm/functional.hpp"
#include "cute/algorithm/gemm.hpp"
#include "cute/tensor.hpp"
#include "cute/atom/copy_traits_xe_2d.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cute/util/compat/device.hpp"
#include "cute/util/compat/dims.hpp"
#include "cute/util/compat/launch_policy.hpp"

#include "../../namespace_config.h"
#include "../qsa_mqa_paged_params.h"

namespace FLASH_NAMESPACE {

// Grid/tile mapping, included after CuTE compat launch/dimension definitions.
// Mapping=0: original two-dimensional grid. Mapping=1: exchanged axes.
// Mapping>=2: linear grid, consecutive groups traverse Mapping row tiles
// for each page group before advancing to the next row-tile group.
template <int Mapping>
struct QsaPagedMapping {
  struct Tile { int row; int page; };

  static compat::dim3 grid(int rows, int pages) {
    if constexpr (Mapping == 0) return compat::dim3(rows, pages, 1);
    if constexpr (Mapping == 1) return compat::dim3(pages, rows, 1);
    return compat::dim3(rows * pages, 1, 1);
  }

  CUTLASS_DEVICE
  static Tile tile(int rows, int pages) {
    const int x = static_cast<int>(BlockIdxX());
    const int y = static_cast<int>(BlockIdxY());
    if constexpr (Mapping == 0) {
      return {x, y};
    } else if constexpr (Mapping == 1) {
      return {y, x};
    } else {
      const int group = x / (Mapping * pages);
      const int first = group * Mapping;
      const int height = rows - first < Mapping ? rows - first : Mapping;
      const int within = x - group * Mapping * pages;
      return {first + within % height, within / height};
    }
  }
};

namespace {

using namespace cute;

template <int PagesPerWg_ = 32, int GrfSize_ = 512, int Mapping = 0,
          int FixedPageSize = 0, bool PagedTiling = false>
class qsa_mqa_paged_fp8_kernel_t {
 public:
  using Params = QsaMqaPagedFp8Params;
  using ElementInput = cutlass::float_e4m3_t;

  static constexpr int HeadDim = 128;
  static constexpr int NumHeads = 4;
  static constexpr int RowsPerWg = 16;
  static constexpr int ColumnsPerWg = 64;
  static constexpr int PagesPerWg = PagesPerWg_;
  static constexpr int NumThreads = 64;
  static constexpr int SubgroupSize = 16;
  static constexpr int SharedStorageSize = 0;
  static constexpr int GrfSize = GrfSize_;

  // Head-merged paged DPAS geometry: one M subgroup spanning 16 token rows
  // x 4 heads, four N subgroups over one 64-column score tile, two K64 steps
  // for the D128 head dimension.
  using WGTile = Shape<_64, _64, _128>;
  using SGLayout = Layout<Shape<_1, _4, _1>, Stride<_4, _1, _0>>;
  using MMAOperation = XE_DPAS_TT<8, float, ElementInput>;
  using MMA = typename TiledMMAHelper<
      MMA_Atom<MMAOperation>, Layout<WGTile>, SGLayout>::TiledMMA;
  // Store MMA layout: the four N subgroups retain their current 16
  // columns, while M is collapsed from 64 token-head rows to 16 token rows.
  // It is used only to derive the register ownership expected by an 8x16
  // FP32 block2D store; no MMA is issued with this type.
  using StoreWGTile = Shape<_16, _64, _128>;
  using StoreMMA = typename TiledMMAHelper<
      MMA_Atom<MMAOperation>, Layout<StoreWGTile>, SGLayout>::TiledMMA;
  using StoreOp = XE_STORE_2D<32, 8, 16,
          XeStoreCachePolicy::kUC_UC_WB>;
  static constexpr int SgM = 64;
  static constexpr int SgN = 16;
  static_assert(size(MMA{}) == NumThreads);

  // Broadcast each valid row's precomputed visible-column count to every lane.
  // Returns the max over valid rows and optionally writes the min through
  // min_visible. Shared prologue for all compute paths.
  CUTLASS_DEVICE
  int load_visible(const Params &p, int row0, int valid_rows,
                   int (&visible)[RowsPerWg],
                   int *min_visible = nullptr) const {
    const int lane = static_cast<int>(ThreadIdxY()) % SubgroupSize;
    const auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
    const int lane_visible = lane < valid_rows
        ? p.visible_blocks_ptr[row0 + lane] : 0;
    int max_visible = 0;
    int min_value = p.num_columns;
    CUTE_UNROLL
    for (int r = 0; r < RowsPerWg; ++r) {
      visible[r] = sycl::group_broadcast(sg, lane_visible, r);
      if (r < valid_rows) {
        max_visible = visible[r] > max_visible ? visible[r] : max_visible;
        if (min_visible != nullptr) {
          min_value = visible[r] < min_value ? visible[r] : min_value;
        }
      }
    }
    if (min_visible != nullptr) *min_visible = min_value;
    return max_visible;
  }

  // Reduce the FP32 DPAS accumulator to per-token-row scores: sum the four
  // head rows of each token with a per-head ReLU. Pure register math shared by
  // every compute path; inlines at each call site.
  template <int NC, class TensorC, class CoordC>
  CUTLASS_DEVICE static void relu_sum_heads(
      const TensorC &tCrC, const CoordC &tCcC,
      float (&scores)[SgM / NumHeads][NC]) {
    constexpr int LocalRows = SgM / NumHeads;
    CUTE_UNROLL
    for (int r = 0; r < LocalRows; ++r) {
      CUTE_UNROLL
      for (int n = 0; n < NC; ++n) scores[r][n] = 0.0f;
    }
    CUTE_UNROLL
    for (int i = 0; i < size<0>(tCrC); ++i) {
      CUTE_UNROLL
      for (int j = 0; j < size<1>(tCrC); ++j) {
        CUTE_UNROLL
        for (int n = 0; n < NC; ++n) {
          const int local_m = get<0>(tCcC(i, j, n));
          const float v = tCrC(i, j, n);
          scores[local_m / NumHeads][n] += v > 0.0f ? v : 0.0f;
        }
      }
    }
  }

  CUTLASS_DEVICE
  void run_dpas_64(const Params &p, int row0, int valid_rows, int request,
                   int page_begin, int page_end) const {
    const int local_id = static_cast<int>(ThreadIdxY());
    const int q_rows = valid_rows * NumHeads;
    const int k_rows = p.num_pages * ColumnsPerWg;

    int visible[RowsPerWg];
    int min_visible = 0;
    int max_visible = load_visible(
      p, row0, valid_rows, visible, &min_visible);
    if (page_begin * ColumnsPerWg >= max_visible) return;
    const int visible_page_end =
        (max_visible + ColumnsPerWg - 1) / ColumnsPerWg;
    if (page_end > visible_page_end) page_end = visible_page_end;

    const auto *q_base = reinterpret_cast<const ElementInput *>(p.q_ptr) +
        static_cast<int64_t>(row0) * p.q_row_stride;
    auto q_tensor = make_tensor(
        q_base, make_layout(make_shape(q_rows, HeadDim),
                            make_stride(HeadDim, _1{})));
    auto k_tensor = make_tensor(
        reinterpret_cast<const ElementInput *>(p.k_cache_ptr),
        make_layout(make_shape(k_rows, HeadDim), make_stride(HeadDim, _1{})));
    auto mma = MMA{};
    auto wg_tile = mma.tile_mnk();
    auto thr_mma = mma.get_slice(local_id);
    Tensor cQ = make_identity_tensor(q_tensor.shape());
    Tensor cK = make_identity_tensor(k_tensor.shape());
    Tensor gQ = local_tile(cQ, select<0, 2>(wg_tile), make_coord(_, _));
    Tensor gK = local_tile(cK, select<1, 2>(wg_tile), make_coord(_, _));
    auto copy_q = make_block_2d_copy_A(mma, q_tensor);
    auto copy_k = make_block_2d_copy_B(mma, k_tensor);
    auto thr_copy_q = copy_q.get_slice(local_id);
    auto thr_copy_k = copy_k.get_slice(local_id);
    auto prefetch_k = make_block_2d_prefetch(copy_k);
    auto thr_prefetch_k = prefetch_k.get_slice(local_id);
    Tensor tAgA = thr_copy_q.partition_S(gQ);
    Tensor tBgB = thr_copy_k.partition_S(gK);
    Tensor pBgB = thr_prefetch_k.partition_S(gK);

    auto tCrA0 = thr_mma.partition_sg_fragment_A(gQ(_, _, 0, 0));
    {
      auto tArA = thr_copy_q.partition_sg_fragment_D(gQ(_, _, 0, 0));
      copy(copy_q, tAgA(_, _, _, 0, 0), tArA);
      reorder(tArA, tCrA0);
    }
    auto tCrB = thr_mma.partition_sg_fragment_B(gK(_, _, 0, 0));
    auto tBrB = thr_copy_k.partition_sg_fragment_D(gK(_, _, 0, 0));
    Tensor tCrC = partition_fragment_C(mma, select<0, 1>(wg_tile));
    Tensor cC = make_identity_tensor(select<0, 1>(wg_tile));
    Tensor tCcC = thr_mma.partition_C(cC);
    constexpr int NCols = decltype(size<2>(tCrC))::value;
    constexpr int LocalRows = SgM / NumHeads;

    // Rebase the output surface to this request-local tile. Unlike the former
    // global row grid, row0 need not be 16-row aligned.
    auto logits_tensor = make_tensor(
      p.logits_ptr + static_cast<int64_t>(row0) * p.logits_row_stride,
      make_layout(make_shape(p.rows - row0, p.num_columns),
                    make_stride(p.logits_row_stride, _1{})));
    auto store_mma = StoreMMA{};
    auto copy_o = make_block_2d_copy_CD(StoreOp{}, store_mma, logits_tensor);
    auto thr_copy_o = copy_o.get_slice(local_id);
    Tensor cO = make_identity_tensor(logits_tensor.shape());

    const int32_t *page_row =
        p.page_table_ptr + static_cast<int64_t>(request) * p.page_table_stride;
    int physical_page = page_row[page_begin];
    auto prepared_k =
        prepare_payloads(copy_k, tBgB(_, _, _, physical_page, 0));
    auto prepared_prefetch_k =
        prepare_payloads(prefetch_k, pBgB(_, _, _, physical_page, 0));
    for (int logical_page = page_begin; logical_page < page_end;
         ++logical_page) {
      const int col0 = logical_page * ColumnsPerWg;
      const bool has_next = logical_page + 1 < page_end;
      const int next_page = has_next ? page_row[logical_page + 1] : -1;
      const bool live = col0 < max_visible && physical_page >= 0 &&
                        physical_page < p.num_pages;
      if (has_next) {
        const auto page_delta = make_coord(
            (next_page - physical_page) * ColumnsPerWg, _0{});
        prepared_prefetch_k += page_delta;
        if (col0 + ColumnsPerWg < max_visible && next_page >= 0 &&
            next_page < p.num_pages) {
          prefetch(prefetch_k, prepared_prefetch_k);
        }
      }
      if (live) {
        clear(tCrC);
        copy(copy_k, prepared_k, tBrB);
        reorder(tBrB, tCrB);
        gemm(mma, tCrA0, tCrB, tCrC);

        const bool full_page = valid_rows == LocalRows &&
            col0 + ColumnsPerWg <= min_visible;
        float scores[LocalRows][NCols];
        relu_sum_heads(tCrC, tCcC, scores);
        if (!full_page) {
          CUTE_UNROLL
          for (int n = 0; n < NCols; ++n) {
            const int col = col0 + get<1>(tCcC(0, 0, n));
            if (col < p.num_columns) {
              CUTE_UNROLL
              for (int r = 0; r < LocalRows; ++r) {
                if (r < valid_rows && col < visible[r]) {
                  p.logits_ptr[static_cast<int64_t>(row0 + r) *
                                   p.logits_row_stride + col] =
                      scores[r][n] * p.inv_score_divisor;
                }
              }
            }
          }
        } else {
          Tensor gO = local_tile(
              cO, select<0, 1>(StoreWGTile{}),
              make_coord(0, logical_page));
          auto tOrO = thr_copy_o.partition_sg_fragment_S(gO);
          auto tOgO = thr_copy_o.partition_D(gO);
          CUTE_UNROLL
          for (int i = 0; i < tOrO.size(); ++i) {
            tOrO(i) = scores[i][0] * p.inv_score_divisor;
          }
          copy(copy_o, tOrO, tOgO);
        }
      }
      if (has_next) {
        prepared_k += make_coord(
            (next_page - physical_page) * ColumnsPerWg, _0{});
      }
      physical_page = next_page;
    }
  }

  // Constexpr crossing path for page sizes that are a multiple of 16 and
  // greater than 64 but not a multiple of 64 (production page_size=416; also
  // 208, 80, ...). Score tiles are global 64-column tiles, so there are no
  // partial tails; the tiles that straddle a page use a subgroup-gated crossing
  // that assigns each page fragment to the subgroups that own those columns, so
  // each subgroup issues a single page-aligned DPAS. The 2-part crossing
  // assumes a tile spans at most two pages, which holds for page_size >= 64;
  // the split follows page_size % 64 (416 -> 32+32; 208 -> 16+48 / 32+32 /
  // 48+16). Each supported page size has a dedicated constexpr instantiation.
  CUTLASS_DEVICE
  void run_dpas_416(const Params &p, int row0, int valid_rows, int request,
                    int tile_begin, int tile_end) const {
    const int local_id = static_cast<int>(ThreadIdxY());
    const int q_rows = valid_rows * NumHeads;
    const int page_size = FixedPageSize;
    const int k_rows = p.num_pages * page_size;

    // visible_blocks is precomputed by QSA metadata preparation, as in the
    // NVIDIA path. One lane loads each row and broadcasts it within the SG.
    int visible[RowsPerWg];
    int max_visible = load_visible(p, row0, valid_rows, visible);

    // Most causal prefill row tiles cannot see the full logits width. Avoid
    // setting up and loading resident Q fragments when this entire page
    // group is masked. Masked suffix columns intentionally remain untouched.
    if (tile_begin * ColumnsPerWg >= max_visible) {
      return;
    }
    const int visible_tile_end =
        (max_visible + ColumnsPerWg - 1) / ColumnsPerWg;
    if (tile_end > visible_tile_end) tile_end = visible_tile_end;

    // Q rows are (token, head) pairs; tail rows past q_rows load as zero.
    // The contiguous K cache is one (pages * page_size, D) matrix. A score
    // tile can start at any row within a physical page.
    const auto *q_base = reinterpret_cast<const ElementInput *>(p.q_ptr) +
        static_cast<int64_t>(row0) * p.q_row_stride;
    auto q_tensor = make_tensor(
        q_base, make_layout(make_shape(q_rows, HeadDim),
                            make_stride(HeadDim, _1{})));
    auto k_tensor = make_tensor(
      reinterpret_cast<const ElementInput *>(p.k_cache_ptr),
      make_layout(make_shape(k_rows, HeadDim), make_stride(HeadDim, _1{})));
    auto mma = MMA{};
    auto wg_tile = mma.tile_mnk();
    auto thr_mma = mma.get_slice(local_id);
    Tensor cQ = make_identity_tensor(q_tensor.shape());
    Tensor cK = make_identity_tensor(k_tensor.shape());
    Tensor gQ = local_tile(cQ, select<0, 2>(wg_tile), make_coord(_, _));
    Tensor gK = local_tile(cK, select<1, 2>(wg_tile), make_coord(_, _));
    auto copy_q = make_block_2d_copy_A(mma, q_tensor);
    auto copy_k = make_block_2d_copy_B(mma, k_tensor);
    auto thr_copy_q = copy_q.get_slice(local_id);
    auto thr_copy_k = copy_k.get_slice(local_id);
    Tensor tAgA = thr_copy_q.partition_S(gQ);
    Tensor tBgB = thr_copy_k.partition_S(gK);

    // Resident Q: single K128 A fragment, loaded once per work-group.
    auto tCrA0 = thr_mma.partition_sg_fragment_A(gQ(_, _, 0, 0));
    {
      auto tArA = thr_copy_q.partition_sg_fragment_D(gQ(_, _, 0, 0));
      copy(copy_q, tAgA(_, _, _, 0, 0), tArA);
      reorder(tArA, tCrA0);
    }
    auto tCrB = thr_mma.partition_sg_fragment_B(gK(_, _, 0, 0));
    auto tBrB = thr_copy_k.partition_sg_fragment_D(gK(_, _, 0, 0));
    Tensor tCrC = partition_fragment_C(mma, select<0, 1>(wg_tile));

    Tensor cC = make_identity_tensor(select<0, 1>(wg_tile));
    Tensor tCcC = thr_mma.partition_C(cC);
    constexpr int NCols = decltype(size<2>(tCrC))::value;
    constexpr int LocalRows = SgM / NumHeads;
    static_assert(LocalRows == RowsPerWg);
    static_assert(NCols == 1,
            "Each lane must own one N column for the 8x16 store");

    // The full-page path can store the reduced [16,64] tile directly from
    // registers. Each subgroup emits two 8x16 block2D stores. Boundary tiles
    // use masked per-element stores below.
    auto logits_tensor = make_tensor(
      p.logits_ptr + static_cast<int64_t>(row0) * p.logits_row_stride,
      make_layout(make_shape(p.rows - row0, p.num_columns),
            make_stride(p.logits_row_stride, _1{})));
    auto store_mma = StoreMMA{};
    auto copy_o = make_block_2d_copy_CD(StoreOp{}, store_mma, logits_tensor);
    auto thr_copy_o = copy_o.get_slice(local_id);
    Tensor cO = make_identity_tensor(logits_tensor.shape());

    const int32_t *page_row =
        p.page_table_ptr + static_cast<int64_t>(request) * p.page_table_stride;
    int logical_page = tile_begin * ColumnsPerWg / page_size;
    int page_offset =
        tile_begin * ColumnsPerWg - logical_page * page_size;
    for (int score_tile = tile_begin; score_tile < tile_end; ++score_tile) {
      const int col0 = score_tile * ColumnsPerWg;
      const bool crosses_page = page_offset + ColumnsPerWg > page_size;
      const bool full_tile = valid_rows == LocalRows &&
          col0 + ColumnsPerWg <= p.num_columns;

      const int subgroup_id = local_id / SubgroupSize;
      const int num_parts = crosses_page ? 2 : 1;
      for (int part = 0; part < num_parts; ++part) {
        // Each subgroup executes only the page fragment that holds its columns.
        if (crosses_page) {
          const int first_columns = page_size - page_offset;
          const int second_columns = ColumnsPerWg - first_columns;
          const bool active_half = part == 0
              ? subgroup_id * SgN >= ColumnsPerWg - first_columns
              : subgroup_id * SgN < second_columns;
          if (!active_half) continue;
        }
        const int part_page = logical_page + part;
        if (part_page >= p.page_table_width) continue;
        const int part_offset = crosses_page
          ? (part == 0 ? page_size - ColumnsPerWg : 0)
            : page_offset;
        const int part_col0 = part_page * page_size + part_offset;
        const int physical_page = page_row[part_page];
        if (physical_page < 0 || physical_page >= p.num_pages) continue;

        const int physical_row = physical_page * page_size + part_offset;
        auto prepared_k = prepare_payloads(copy_k, tBgB(_, _, _, 0, 0));
        prepared_k += make_coord(physical_row, _0{});
        clear(tCrC);
        copy(copy_k, prepared_k, tBrB);
        reorder(tBrB, tCrB);
        gemm(mma, tCrA0, tCrB, tCrC);

        // Epilogue: ReLU per head, sum the four heads of each token row.
        const bool full_page = !crosses_page && full_tile;
        const bool block_store_crossing = crosses_page && full_tile;
        float scores[LocalRows][NCols];
        relu_sum_heads(tCrC, tCcC, scores);
        if (!full_page && !block_store_crossing) {
          CUTE_UNROLL
          for (int n = 0; n < NCols; ++n) {
            const int col = part_col0 + get<1>(tCcC(0, 0, n));
            if (col >= col0 && col < col0 + ColumnsPerWg &&
                col < p.num_columns) {
              CUTE_UNROLL
              for (int r = 0; r < LocalRows; ++r) {
                if (r < valid_rows && col < visible[r]) {
                  p.logits_ptr[static_cast<int64_t>(row0 + r) *
                                   p.logits_row_stride + col] =
                      scores[r][n] * p.inv_score_divisor;
                }
              }
            }
          }
        }
        if (block_store_crossing) {
          auto part_logits_tensor = make_tensor(
            p.logits_ptr + static_cast<int64_t>(row0) * p.logits_row_stride +
                part_col0,
            make_layout(
              make_shape(p.rows - row0, p.num_columns - part_col0),
              make_stride(p.logits_row_stride, _1{})));
          auto part_copy_o = make_block_2d_copy_CD(
            StoreOp{}, store_mma, part_logits_tensor);
          auto part_thr_copy_o = part_copy_o.get_slice(local_id);
          Tensor part_cO =
            make_identity_tensor(part_logits_tensor.shape());
          Tensor gO = local_tile(
            part_cO, select<0, 1>(StoreWGTile{}),
            make_coord(0, 0));
          auto tOrO = part_thr_copy_o.partition_sg_fragment_S(gO);
          auto tOgO = part_thr_copy_o.partition_D(gO);
          CUTE_UNROLL
          for (int i = 0; i < tOrO.size(); ++i) {
            tOrO(i) = scores[i][0] * p.inv_score_divisor;
          }
          copy(part_copy_o, tOrO, tOgO);
        }
        if (full_page) {
          Tensor gO = local_tile(
              cO, select<0, 1>(StoreWGTile{}),
              make_coord(0, score_tile));
          auto tOrO = thr_copy_o.partition_sg_fragment_S(gO);
          auto tOgO = thr_copy_o.partition_D(gO);
          static_assert(decltype(tOrO.size())::value == LocalRows);
          CUTE_UNROLL
          for (int i = 0; i < tOrO.size(); ++i) {
            tOrO(i) = scores[i][0] * p.inv_score_divisor;
          }
          copy(copy_o, tOrO, tOgO);
        }
      }
      page_offset += ColumnsPerWg;
      while (page_offset >= page_size) {
        page_offset -= page_size;
        ++logical_page;
      }
    }
  }

  // Option A: page-aligned compute tiling. A work-group sweeps a range of
  // 64-column sub-tiles whose boundaries never cross a physical page. A page of
  // PAGE_SIZE columns is covered by ceil(PAGE_SIZE / 64) sub-tiles, and only
  // the final sub-tile of a page may be a partial (N-masked) tile. This removes
  // every page-crossing special case: both the K block2D loads and the FP32
  // logit block stores are always contiguous within a single page, so one code
  // path serves any page size. The partial tail uses a subgroup-gated block
  // store when its width is 16-column aligned, otherwise masked per-element
  // stores.
  CUTLASS_DEVICE
  void run_dpas_paged(const Params &p, int row0, int valid_rows, int request,
                      int tile_begin, int tile_end) const {
    const int local_id = static_cast<int>(ThreadIdxY());
    const int subgroup_id = local_id / SubgroupSize;
    const int q_rows = valid_rows * NumHeads;
    const int page_size = p.page_size;
    const int sub_tiles_per_page =
        (page_size + ColumnsPerWg - 1) / ColumnsPerWg;

    int visible[RowsPerWg];
    int min_visible = 0;
    int max_visible = load_visible(
      p, row0, valid_rows, visible, &min_visible);
    if (tile_begin >= tile_end) return;

    // Q/K tensors and the resident Q fragment, identical to run_dpas_416.
    const auto *q_base = reinterpret_cast<const ElementInput *>(p.q_ptr) +
        static_cast<int64_t>(row0) * p.q_row_stride;
    auto q_tensor = make_tensor(
        q_base, make_layout(make_shape(q_rows, HeadDim),
                            make_stride(HeadDim, _1{})));
    // Prototype single-page K tensor (height = page_size << 2^24) for fragment
    // partitioning; each physical page rebases its own 2D surface via 64-bit
    // k_page_stride inside the loop so padded pages and large page counts work.
    auto k_proto_tensor = make_tensor(
        reinterpret_cast<const ElementInput *>(p.k_cache_ptr),
        make_layout(make_shape(page_size, HeadDim), make_stride(HeadDim, _1{})));
    auto mma = MMA{};
    auto wg_tile = mma.tile_mnk();
    auto thr_mma = mma.get_slice(local_id);
    Tensor cQ = make_identity_tensor(q_tensor.shape());
    Tensor cK = make_identity_tensor(k_proto_tensor.shape());
    Tensor gQ = local_tile(cQ, select<0, 2>(wg_tile), make_coord(_, _));
    Tensor gK = local_tile(cK, select<1, 2>(wg_tile), make_coord(_, _));
    auto copy_q = make_block_2d_copy_A(mma, q_tensor);
    auto copy_k_proto = make_block_2d_copy_B(mma, k_proto_tensor);
    auto thr_copy_q = copy_q.get_slice(local_id);
    auto thr_copy_k = copy_k_proto.get_slice(local_id);
    Tensor tAgA = thr_copy_q.partition_S(gQ);

    auto tCrA0 = thr_mma.partition_sg_fragment_A(gQ(_, _, 0, 0));
    {
      auto tArA = thr_copy_q.partition_sg_fragment_D(gQ(_, _, 0, 0));
      copy(copy_q, tAgA(_, _, _, 0, 0), tArA);
      reorder(tArA, tCrA0);
    }
    auto tCrB = thr_mma.partition_sg_fragment_B(gK(_, _, 0, 0));
    auto tBrB = thr_copy_k.partition_sg_fragment_D(gK(_, _, 0, 0));
    Tensor tCrC = partition_fragment_C(mma, select<0, 1>(wg_tile));
    Tensor cC = make_identity_tensor(select<0, 1>(wg_tile));
    Tensor tCcC = thr_mma.partition_C(cC);
    constexpr int NCols = decltype(size<2>(tCrC))::value;
    constexpr int LocalRows = SgM / NumHeads;
    static_assert(LocalRows == RowsPerWg);
    static_assert(NCols == 1,
            "Each lane must own one N column for the 8x16 store");

    auto store_mma = StoreMMA{};

    const int32_t *page_row =
        p.page_table_ptr + static_cast<int64_t>(request) * p.page_table_stride;

    // Cache the per-page Block2D copy/payload across sub-tiles of the same page.
    int cached_physical_page = -1;
    int cached_sub = 0;
    auto page_copy_k = copy_k_proto;
    Tensor tBgB_proto = thr_copy_k.partition_S(gK);
    auto prepared_k = prepare_payloads(page_copy_k, tBgB_proto(_, _, _, 0, 0));

    for (int sub_tile = tile_begin; sub_tile < tile_end; ++sub_tile) {
      const int logical_page = sub_tile / sub_tiles_per_page;
      const int sub = sub_tile - logical_page * sub_tiles_per_page;
      if (logical_page >= p.page_table_width) break;
      const int col_base = logical_page * page_size + sub * ColumnsPerWg;
      // col_base is monotonic in sub_tile, so a masked suffix ends the sweep.
      if (col_base >= p.num_columns || col_base >= max_visible) break;
      const int tile_room = page_size - sub * ColumnsPerWg;
      const int tile_width =
          tile_room < ColumnsPerWg ? tile_room : ColumnsPerWg;
      const int col_room = p.num_columns - col_base;
      const int active_width = tile_width < col_room ? tile_width : col_room;

      const int physical_page = page_row[logical_page];
      if (physical_page < 0 || physical_page >= p.num_pages) continue;
      if (physical_page != cached_physical_page) {
        const auto *k_page_ptr =
            reinterpret_cast<const ElementInput *>(p.k_cache_ptr) +
            static_cast<int64_t>(physical_page) * p.k_page_stride;
        auto k_page_tensor = make_tensor(
            k_page_ptr,
            make_layout(make_shape(page_size, HeadDim), make_stride(HeadDim, _1{})));
        page_copy_k = make_block_2d_copy_B(mma, k_page_tensor);
        auto page_thr_copy_k = page_copy_k.get_slice(local_id);
        Tensor page_tBgB = page_thr_copy_k.partition_S(gK);
        prepared_k = prepare_payloads(page_copy_k, page_tBgB(_, _, _, 0, 0));
        prepared_k += make_coord(sub * ColumnsPerWg, _0{});
        cached_physical_page = physical_page;
        cached_sub = sub;
      } else if (sub != cached_sub) {
        prepared_k += make_coord((sub - cached_sub) * ColumnsPerWg, _0{});
        cached_sub = sub;
      }

      clear(tCrC);
      copy(page_copy_k, prepared_k, tBrB);
      reorder(tBrB, tCrB);
      gemm(mma, tCrA0, tCrB, tCrC);

      // Epilogue: ReLU per head, sum the four heads of each token row.
      float scores[LocalRows][NCols];
      relu_sum_heads(tCrC, tCcC, scores);

      const bool full_rows = valid_rows == LocalRows;
      const bool fully_visible = col_base + active_width <= min_visible;
      const bool aligned_width = (active_width % SgN) == 0;
      const bool block_store =
          full_rows && fully_visible && aligned_width && active_width > 0;
      if (block_store) {
        // Only subgroups whose 16 columns lie inside the active width store;
        // for a full 64-column tile every subgroup participates.
        if (subgroup_id * SgN < active_width) {
          auto part_logits_tensor = make_tensor(
            p.logits_ptr +
              static_cast<int64_t>(row0) * p.logits_row_stride + col_base,
            make_layout(make_shape(p.rows - row0,
                       p.num_columns - col_base),
                          make_stride(p.logits_row_stride, _1{})));
          auto part_copy_o = make_block_2d_copy_CD(
              StoreOp{}, store_mma, part_logits_tensor);
          auto part_thr_copy_o = part_copy_o.get_slice(local_id);
          Tensor part_cO = make_identity_tensor(part_logits_tensor.shape());
          Tensor gO = local_tile(part_cO, select<0, 1>(StoreWGTile{}),
                                 make_coord(0, 0));
          auto tOrO = part_thr_copy_o.partition_sg_fragment_S(gO);
          auto tOgO = part_thr_copy_o.partition_D(gO);
          CUTE_UNROLL
          for (int i = 0; i < tOrO.size(); ++i) {
            tOrO(i) = scores[i][0] * p.inv_score_divisor;
          }
          copy(part_copy_o, tOrO, tOgO);
        }
      } else {
        CUTE_UNROLL
        for (int n = 0; n < NCols; ++n) {
          const int col = col_base + get<1>(tCcC(0, 0, n));
          // Mask to this page's columns so lanes past the tail never store.
          if (col < col_base + tile_width && col < p.num_columns) {
            CUTE_UNROLL
            for (int r = 0; r < LocalRows; ++r) {
              if (r < valid_rows && col < visible[r]) {
                p.logits_ptr[static_cast<int64_t>(row0 + r) *
                                 p.logits_row_stride + col] =
                    scores[r][n] * p.inv_score_divisor;
              }
            }
          }
        }
      }
    }
  }

  CUTLASS_DEVICE
  void operator()(const Params &p, char *) const {
    int column_tiles = 0;
    if constexpr (PagedTiling) {
      // Page-aligned sub-tiles: ceil(page_size/64) tiles per logical page.
      const int ps = p.page_size;
      const int spp = (ps + ColumnsPerWg - 1) / ColumnsPerWg;
      const int logical_pages = (p.num_columns + ps - 1) / ps;
      column_tiles = logical_pages * spp;
    } else {
      column_tiles = (p.num_columns + ColumnsPerWg - 1) / ColumnsPerWg;
    }
    const int row_tiles_per_request =
        (p.max_query_len + RowsPerWg - 1) / RowsPerWg;
    const int64_t rect_slots =
        static_cast<int64_t>(p.num_requests) * row_tiles_per_request;
    const int64_t compact_slots =
        static_cast<int64_t>(p.rows / RowsPerWg) + p.num_requests;
    const bool use_compact = compact_slots < rect_slots;
    const int row_slots = static_cast<int>(
        use_compact ? compact_slots : rect_slots);
    const auto tile_id = QsaPagedMapping<Mapping>::tile(
        row_slots, (column_tiles + PagesPerWg - 1) / PagesPerWg);
    const int tile_begin = tile_id.page * PagesPerWg;
    int tile_end = tile_begin + PagesPerWg;
    if (tile_end > column_tiles) tile_end = column_tiles;
    if (tile_id.row >= row_slots || tile_begin >= tile_end) return;

    // Every row tile belongs to exactly one request. query_start_loc may be a
    // slice with a non-zero base, so convert its absolute packed offsets to
    // q-local rows. On mixed decode+prefill batches (compact_slots < rect_slots),
    // compact row tiles avoid launching mostly empty workgroups for short decode
    // requests without any host synchronization (XPUGraph-safe).
    const int query_base = p.query_start_loc_ptr[0];
    int request = 0;
    int request_tile = 0;
    int request_start = 0;
    int request_end = 0;
    if (p.compact_tile_map_ptr != nullptr) {
      const uint64_t packed = p.compact_tile_map_ptr[tile_id.row];
      request = static_cast<int>(static_cast<uint32_t>(packed));
      if (request < 0 || request >= p.num_requests) return;
      request_tile = static_cast<int>(packed >> 32);
      request_start = p.query_start_loc_ptr[request] - query_base;
      request_end = p.query_start_loc_ptr[request + 1] - query_base;
      if (request_end > p.rows) request_end = p.rows;
    } else {
      request = tile_id.row / row_tiles_per_request;
      request_tile = tile_id.row - request * row_tiles_per_request;
      if (request >= p.num_requests) return;
      request_start = p.query_start_loc_ptr[request] - query_base;
      request_end = p.query_start_loc_ptr[request + 1] - query_base;
      if (request_end > p.rows) request_end = p.rows;
    }
    const int row0 = request_start + request_tile * RowsPerWg;
    if (row0 < 0 || row0 >= request_end || row0 >= p.rows) return;
    int valid_rows = request_end - row0;
    if (valid_rows > RowsPerWg) valid_rows = RowsPerWg;

    if constexpr (PagedTiling) {
      run_dpas_paged(p, row0, valid_rows, request, tile_begin, tile_end);
    } else if constexpr (FixedPageSize == 64) {
      run_dpas_64(p, row0, valid_rows, request, tile_begin, tile_end);
    } else {
      run_dpas_416(p, row0, valid_rows, request, tile_begin, tile_end);
    }
  }
};

}  // namespace

template <class Kernel>
inline void launch_qsa_kernel(
  const compat::dim3 &grid, const QsaMqaPagedFp8Params &params) {
  const auto block = compat::dim3(1, Kernel::NumThreads, 1);
  auto queue = c10::xpu::getCurrentXPUStream().queue();
  using namespace compat::experimental;
  launch_policy policy{
    grid,
    block,
    launch_properties{sycl::ext::oneapi::experimental::work_group_scratch_size(
      Kernel::SharedStorageSize)},
    kernel_properties{
      sycl::ext::oneapi::experimental::sub_group_size<Kernel::SubgroupSize>,
      DEEPKLOX_GRF_PROP(Kernel::GrfSize)}};
  launch<cutlass::device_kernel<Kernel>, Kernel>(policy, queue, params);
}

template <int PagesPerWg = 32, int GrfSize = 512, int Mapping = 0,
          int FixedPageSize = 0>
inline void launch_qsa_mqa_paged_fp8_impl(const QsaMqaPagedFp8Params &params) {
  using Kernel = qsa_mqa_paged_fp8_kernel_t<
      PagesPerWg, GrfSize, Mapping, FixedPageSize>;
  const int row_tiles_per_request =
      (params.max_query_len + Kernel::RowsPerWg - 1) / Kernel::RowsPerWg;
  const int64_t rect_tiles =
      static_cast<int64_t>(params.num_requests) * row_tiles_per_request;
  const int64_t compact_tiles =
      static_cast<int64_t>(params.rows / Kernel::RowsPerWg) +
      params.num_requests;
  const int row_tiles = static_cast<int>(
      compact_tiles < rect_tiles ? compact_tiles : rect_tiles);
  const int column_tiles =
      (params.num_columns + Kernel::ColumnsPerWg - 1) /
      Kernel::ColumnsPerWg;
  const int page_groups =
      (column_tiles + Kernel::PagesPerWg - 1) / Kernel::PagesPerWg;
  const auto grid = QsaPagedMapping<Mapping>::grid(row_tiles, page_groups);
    launch_qsa_kernel<Kernel>(grid, params);
}

template <int PagesPerWg = 8, int GrfSize = 512, int Mapping = 4>
inline void launch_qsa_mqa_paged_fp8_paged_impl(
  const QsaMqaPagedFp8Params &params) {
  // Option A launch: the column grid is page-aligned sub-tiles, so the device
  // tile mapping must size its page groups from the same sub-tile count.
  using Kernel = qsa_mqa_paged_fp8_kernel_t<
      PagesPerWg, GrfSize, Mapping, /*FixedPageSize=*/0, /*PagedTiling=*/true>;
  const int row_tiles_per_request =
      (params.max_query_len + Kernel::RowsPerWg - 1) / Kernel::RowsPerWg;
  const int64_t rect_tiles =
      static_cast<int64_t>(params.num_requests) * row_tiles_per_request;
  const int64_t compact_tiles =
      static_cast<int64_t>(params.rows / Kernel::RowsPerWg) +
      params.num_requests;
  const int row_tiles = static_cast<int>(
      compact_tiles < rect_tiles ? compact_tiles : rect_tiles);
  const int page_size = params.page_size;
  const int sub_tiles_per_page =
      (page_size + Kernel::ColumnsPerWg - 1) / Kernel::ColumnsPerWg;
  const int logical_pages = (params.num_columns + page_size - 1) / page_size;
  const int column_tiles = logical_pages * sub_tiles_per_page;
  const int page_groups =
      (column_tiles + Kernel::PagesPerWg - 1) / Kernel::PagesPerWg;
  const auto grid = QsaPagedMapping<Mapping>::grid(row_tiles, page_groups);
    launch_qsa_kernel<Kernel>(grid, params);
}

struct QsaBuildCompactTileMapKernel {
  const int32_t *query_start_loc_ptr;
  int num_requests;
  int rows;
  int compact_slots;
  uint64_t *tile_map_ptr;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<16>,
        DEEPKLOX_GRF_PROP(128)};
  }

  void operator()(sycl::nd_item<1> item) const {
    auto sg = item.get_sub_group();
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const int query_base = query_start_loc_ptr[0];
    int prefix_base = 0;
    for (int req_base = 0; req_base < num_requests; req_base += 16) {
      const int r = req_base + lane;
      int tiles_r = 0;
      if (r < num_requests) {
        const int s = query_start_loc_ptr[r] - query_base;
        int e = query_start_loc_ptr[r + 1] - query_base;
        if (e > rows) e = rows;
        const int len = (s >= 0 && e > s) ? (e - s) : 0;
        tiles_r = (len + 15) / 16;
      }
      const int excl =
          sycl::exclusive_scan_over_group(sg, tiles_r, sycl::plus<int>{});
      const int start_slot = prefix_base + excl;
      if (r < num_requests) {
        for (int t = 0; t < tiles_r; ++t) {
          const int slot = start_slot + t;
          if (slot < compact_slots) {
            tile_map_ptr[slot] =
                static_cast<uint64_t>(static_cast<uint32_t>(r)) |
                (static_cast<uint64_t>(static_cast<uint32_t>(t)) << 32);
          }
        }
      }
      prefix_base += sycl::reduce_over_group(sg, tiles_r, sycl::plus<int>{});
    }
    for (int slot = prefix_base + lane; slot < compact_slots; slot += 16) {
      tile_map_ptr[slot] = ~uint64_t{0};
    }
  }
};

inline void launch_build_compact_tile_map(
    const int32_t *query_start_loc_ptr, int num_requests, int rows,
    int compact_slots, uint64_t *tile_map_ptr) {
  auto queue = c10::xpu::getCurrentXPUStream().queue();
  deepklox::nd_launch(
      queue, sycl::nd_range<1>(sycl::range<1>(16), sycl::range<1>(16)),
      QsaBuildCompactTileMapKernel{query_start_loc_ptr, num_requests, rows,
                                   compact_slots, tile_map_ptr});
}

inline void launch_qsa_mqa_paged_fp8(const QsaMqaPagedFp8Params &params) {
  // Page size 64 keeps its incremental-prefetch specialization (run_dpas_64).
  //
  // Page sizes that are a multiple of 16 and greater than 64 but not a multiple
  // of 64 can use the constexpr crossing specialization (run_dpas_416): every
  // 64-column score tile is a global tile, so there are no partial tails, and
  // the tiles that straddle a page use a subgroup-gated crossing that assigns
  // each page fragment to the subgroups that own those columns. The 2-part
  // crossing requires a tile to cross at most one page boundary, i.e.
  // page_size >= 64; a multiple of 16 keeps every crossing split 16-column
  // aligned.
  //
  // Each such size needs its own constexpr kernel, so to keep compile time and
  // binary size bounded only the sizes actually in use are instantiated
  // (416 and 208). Everything else uses the runtime-generic paged path.
  const bool contiguous_pages =
      params.k_page_stride == static_cast<int64_t>(params.page_size) * 128;
  const bool fits_2d_surface =
      static_cast<int64_t>(params.num_pages) * params.page_size < (1LL << 24);
  if (!contiguous_pages || !fits_2d_surface) {
    launch_qsa_mqa_paged_fp8_paged_impl<8, 512, 4>(params);
    return;
  }
  switch (params.page_size) {
    case 64:
      launch_qsa_mqa_paged_fp8_impl<8, 512, 4, 64>(params);
      break;
    case 208:
      launch_qsa_mqa_paged_fp8_impl<8, 512, 4, 208>(params);
      break;
    case 416:
      launch_qsa_mqa_paged_fp8_impl<8, 512, 4, 416>(params);
      break;
    default:
      launch_qsa_mqa_paged_fp8_paged_impl<8, 512, 4>(params);
  }
}

}  // namespace FLASH_NAMESPACE
