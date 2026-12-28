/***************************************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 *ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 *LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 *CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 *SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 *INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 *CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 *ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 *POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/
/*! \file
    \brief The MoE decode grouped GEMM (vLLM's decode launchers, xe_moe_gemm_greedy.hpp
           launch_decode_tile / launch_decode_noplan_packed / launch_decode_noplan): one
           workgroup tile is one live expert's whole row range on one N tile, walked in row tiles
           of 8 / 32 / 64 / 128 rows with one subgroup in M (DecodeTiles).

    Packed (Direct = false): every workgroup builds the SLM decode plan, flat tile `linear` is
    (live expert, N tile), and the grid strides over them (the host sizes the grid: one
    workgroup a tile, or a persistent grid of fewer). Direct: one workgroup per (expert, N tile)
    of all experts, empty experts exit at once, and each subgroup sums the row counts below its
    expert itself: no plan, no barrier.

    kBias adds the expert's row of the [num_experts, N] Bias (MoeBias: fp32, bf16 or fp16) in the epilogue.
    MoeSiluMxQuantActivation: the gate/up GEMM, D stored MX quantized to quant_args (as
    MoEGEMMGreedy); a tile of 16-column subgroups goes through SLM after the plan (stage_words).
*/
#pragma once

#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/collective/greedy_tile_scheduler.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/collective/moe_mainloop.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/kernel/xe_moe_gemm_greedy.hpp"   // make_greedy_tensor
#include <cute/util/compat.hpp>

namespace deepklox::moe::kernel {
using namespace cute;

// The rows one row tile covers: vLLM's row_tile (greedy::Kind::Tiny), largest tile 128.
inline constexpr int32_t kDecodeMaxRowTile = 128;
CUTE_DEVICE int32_t decode_row_tile(int32_t remaining) {
  return remaining <= 8 ? 8 : remaining <= 32 ? 32 : remaining <= 64 ? 64 : kDecodeMaxRowTile;
}

// The SLM words a decode workgroup stages its quantized tile at, after ahead_words of plan,
// tile claim and K-split partials.
CUTE_HOST_DEVICE constexpr int32_t decode_stage_offset(int32_t ahead_words) { return (ahead_words + 15) / 16 * 16; }

// The chunked direct grid's lookup: lane l holds experts [l * per, (l + 1) * per), at most
// kDecodeChunkLaneExperts of them (16 lanes cover kDecodeChunkMaxExperts).
inline constexpr int32_t kDecodeChunkMaxExperts = 128;
inline constexpr int32_t kDecodeChunkLaneExperts = kDecodeChunkMaxExperts / 16;

struct DecodeChunk {
  int32_t expert, rows, row0;
  int64_t row_offset, scale_a_offset;
};

// The slot-th ChunkRows-row chunk of the experts with rows, in expert order; false past the last.
template <int32_t ChunkRows, class ABlock>
CUTE_DEVICE bool find_decode_chunk(const int32_t *M_per_expert, int32_t num_experts, int32_t slot,
                                   ABlock const &a_block, DecodeChunk &out) {
  auto sg = compat::get_nd_item<3>().get_sub_group();
  const int32_t lane = static_cast<int32_t>(sg.get_local_linear_id());
  const int32_t per = (num_experts + 15) / 16;
  const int32_t first = lane * per;
  const int32_t held = sycl::min(first + per, num_experts) - first;
  int32_t c[kDecodeChunkLaneExperts];
  int32_t chunks = 0, rows = 0, scale_rows = 0;
  CUTE_UNROLL
  for (int32_t i = 0; i < kDecodeChunkLaneExperts; ++i) {
    c[i] = i < held ? M_per_expert[first + i] : 0;
    chunks += (c[i] + ChunkRows - 1) / ChunkRows;
    rows += c[i];
    scale_rows += a_block.elems(c[i]);
  }
  int32_t rank = sycl::exclusive_scan_over_group(sg, chunks, sycl::plus<int32_t>());
  int32_t run = sycl::exclusive_scan_over_group(sg, rows, sycl::plus<int32_t>());
  int32_t run_scale = sycl::exclusive_scan_over_group(sg, scale_rows, sycl::plus<int32_t>());
  int32_t expert = -1, count = 0, below = 0, below_scale = 0, chunk = 0;
  CUTE_UNROLL
  for (int32_t i = 0; i < kDecodeChunkLaneExperts; ++i) {
    const int32_t nc = (c[i] + ChunkRows - 1) / ChunkRows;
    const bool hit = slot >= rank && slot < rank + nc;
    expert = hit ? first + i : expert;
    count = hit ? c[i] : count;
    below = hit ? run : below;
    below_scale = hit ? run_scale : below_scale;
    chunk = hit ? slot - rank : chunk;
    rank += nc;
    run += c[i];
    run_scale += a_block.elems(c[i]);
  }
  const int32_t owner = sycl::reduce_over_group(sg, expert >= 0 ? lane : -1, sycl::maximum<int32_t>());
  if (owner < 0) {
    return false;
  }
  out.expert = sycl::group_broadcast(sg, expert, owner);
  out.rows = sycl::group_broadcast(sg, count, owner);
  out.row0 = sycl::group_broadcast(sg, chunk, owner) * ChunkRows;
  out.row_offset = sycl::group_broadcast(sg, below, owner);
  out.scale_a_offset = sycl::group_broadcast(sg, below_scale, owner);
  return true;
}

// DecodeTiles: Mma8 / Mma16 / Mma32 / Mma64 / Mma128 (one subgroup in M, kN wide), ScaleMma, kN, kThreads,
// kKGroups (> 1: the K loop split over that many subgroup groups, at most 16 rows an expert);
// with kMaxRows > 0 Mma8 / Mma16 / Mma32 instead; kChunkRows > 0 (Direct only): one workgroup a
// (kChunkRows-row chunk, N tile); kRowStep (kMaxRows 0: the largest row tile, 32 or 128),
// kStageWords (0, or the staged quantized store's BLK_M x kN floats).
template <bool Direct, bool kBias, class Mainloop, class GmemTiledCopyA, class GmemTiledCopyB,
          class GmemTiledCopyD, class LayoutA, class LayoutB, class LayoutD, class DecodeTiles,
          class Activation = MoeNoActivation, typename ElementA, typename ElementB, typename ElementS,
          typename ElementD>
CUTE_DEVICE void MoEGEMMDecode(const ElementA *Activations, const ElementB *Weights,
                               const ElementS *ScalesA, const ElementS *ScalesB, ElementD *Outputs,
                               const int32_t *M_per_expert, const int32_t num_experts, const int32_t N,
                               const int32_t K, const int32_t weights_k, const int32_t GroupN,
                               const int32_t GroupK, const MoeBias Bias, int32_t *scratch,
                               int32_t *tile_counter = nullptr, const MoeGateUpQuantArgs quant_args = {}) {
  using Scales = MoeLaunchScales<Mainloop, typename DecodeTiles::ScaleMma, ElementA, ElementS>;
  const Scales launch_scales(ScalesA, ScalesB, N, K, GroupN, GroupK, /*fp16_scales=*/false);
  const int32_t n_tiles = cute::ceil_div(N, DecodeTiles::kN);
  // K split: the groups' partial sums sit after the plan words.
  const int32_t partials_offset = Direct ? 0 : greedy_decode_plan_words(num_experts);
  constexpr bool kQuantOut = kMoeQuantOut<Activation>;
  static_assert(!kMoeGateUp<Activation> || (kQuantOut && !kBias), "decode gate/up: the quantized output only, no bias");
  static_assert(!kQuantOut || (DecodeTiles::kKGroups == 1 && DecodeTiles::kMaxRows == 0),
                "decode: the quantized output runs the plain tiles only");
  const int32_t output_n = kQuantOut ? N / 2 : N;
  MoeGateUpQuant quant{};
  if constexpr (DecodeTiles::kStageWords > 0) {
    quant.stage = reinterpret_cast<float *>(
        scratch + decode_stage_offset((Direct ? 0 : greedy_decode_plan_words(num_experts) + kGreedyClaimWords) +
                                      DecodeTiles::kPartialWords));
  }

  // One (expert, N tile): the expert's rows in row tiles.
  auto run_tile = [&](int32_t expert, int32_t n_tile, int32_t rows, int64_t row_offset,
                      int64_t scale_a_offset, int32_t row0 = -1) {
    const int64_t a_bytes = row_offset * K * static_cast<int64_t>(cute::sizeof_bits_v<ElementA>) / 8;
    const int64_t b_bytes =
        static_cast<int64_t>(expert) * weights_k * N * static_cast<int64_t>(cute::sizeof_bits_v<ElementB>) / 8;
    auto A = make_greedy_tensor<ElementA, LayoutA>(
        const_cast<ElementA *>(reinterpret_cast<const ElementA *>(
            reinterpret_cast<const uint8_t *>(Activations) + a_bytes)),
        rows, K);
    auto B = make_greedy_tensor<ElementB, LayoutB, /*IsBOperand=*/true>(
        const_cast<ElementB *>(reinterpret_cast<const ElementB *>(
            reinterpret_cast<const uint8_t *>(Weights) + b_bytes)),
        N, weights_k);
    auto D = make_greedy_tensor<ElementD, LayoutD>(Outputs + row_offset * output_n, rows, output_n);
    if constexpr (kQuantOut) {
      quant.select_expert<ElementA>(quant_args, num_experts, expert, row_offset, output_n);
    }
    auto scales = launch_scales.operands(expert, static_cast<int32_t>(scale_a_offset), rows, row_offset);
    cute::conditional_t<kBias, MoeBias, MoeNoBias> bias{};
    if constexpr (kBias) {
      bias = Bias.row(expert, N);
    }
    MoeNoDefer store{};
    if constexpr (DecodeTiles::kKGroups > 1) {   // at most 16 rows: one 8- or 16-row tile
      const auto coord = make_coord(0, n_tile, _, 0);
      const MoeKSplit<DecodeTiles::kKGroups> ksplit{reinterpret_cast<float *>(scratch) + partials_offset};
      auto mainloop = [&](auto mma) {
        moe_mainloop<GmemTiledCopyA, GmemTiledCopyB, GmemTiledCopyD, Mainloop, MoeDefaultTilePolicy,
                     MoeNoActivation>(A, B, scales, D, coord, mma, store, bias, 0, ksplit);
      };
      if (rows <= 8) {
        mainloop(typename DecodeTiles::Mma8{});
      } else {
        mainloop(typename DecodeTiles::Mma16{});
      }
      return;
    }
    if constexpr (DecodeTiles::kMaxRows > 0) {
      // One 8, 16 or 32-row tile: from row0 of a chunk (kChunkRows > 0), else the expert's rows.
      const int32_t first = DecodeTiles::kChunkRows > 0 ? row0 : 0;
      const auto coord = make_coord(first, n_tile, _, 0);
      auto mainloop = [&](auto mma) {
        moe_mainloop<GmemTiledCopyA, GmemTiledCopyB, GmemTiledCopyD, Mainloop, MoeDefaultTilePolicy>(
            A, B, scales, D, coord, mma, store, bias);
      };
      const int32_t m = rows - first;
      if (m <= 8) {
        mainloop(typename DecodeTiles::Mma8{});
      } else if (m <= 16) {
        mainloop(typename DecodeTiles::Mma16{});
      } else {
        mainloop(typename DecodeTiles::Mma32{});
      }
    } else {
    for (int32_t offset = 0; offset < rows; offset += DecodeTiles::kRowStep) {
      const auto coord = make_coord(offset, n_tile, _, 0);
      auto mainloop = [&](auto mma) {
        moe_mainloop<GmemTiledCopyA, GmemTiledCopyB, GmemTiledCopyD, Mainloop, MoeDefaultTilePolicy, Activation>(
            A, B, scales, D, coord, mma, store, bias, 0, {}, quant);
      };
      const int32_t row_tile = decode_row_tile(cute::min(rows - offset, DecodeTiles::kRowStep));
      if (row_tile == 8) {
        mainloop(typename DecodeTiles::Mma8{});
      } else if constexpr (DecodeTiles::kRowStep == 32) {
        mainloop(typename DecodeTiles::Mma32{});
      } else if (row_tile == 32) {
        mainloop(typename DecodeTiles::Mma32{});
      } else {
        if (row_tile == 64) {
          mainloop(typename DecodeTiles::Mma64{});
        } else {
          mainloop(typename DecodeTiles::Mma128{});
        }
      }
    }
    }
  };

  const auto item = compat::get_nd_item<3>();
  const int32_t group = static_cast<int32_t>(item.get_group_linear_id());
  if constexpr (DecodeTiles::kChunkRows > 0) {
    static_assert(Direct, "the chunked grid is a direct grid");
    const int32_t slot = group / n_tiles;
    DecodeChunk chunk;
    if (!find_decode_chunk<DecodeTiles::kChunkRows>(M_per_expert, num_experts, slot, launch_scales.a_block, chunk)) {
      return;
    }
    run_tile(chunk.expert, group - slot * n_tiles, chunk.rows, chunk.row_offset, chunk.scale_a_offset, chunk.row0);
  } else if constexpr (Direct) {
    const int32_t expert = group / n_tiles;
    const int32_t rows = M_per_expert[expert];
    if (rows == 0) {
      return;
    }
    auto sg = item.get_sub_group();
    int32_t below = 0, below_scale = 0;
    for (int32_t e = static_cast<int32_t>(sg.get_local_linear_id()); e < expert;
         e += static_cast<int32_t>(sg.get_local_linear_range())) {
      const int32_t m = M_per_expert[e];
      below += m;
      below_scale += launch_scales.a_block.elems(m);
    }
    below = sycl::reduce_over_group(sg, below, sycl::plus<int32_t>());
    below_scale = sycl::reduce_over_group(sg, below_scale, sycl::plus<int32_t>());
    run_tile(expert, group - expert * n_tiles, rows, below, below_scale);
  } else {
    constexpr int32_t kSubgroups = DecodeTiles::kThreads / cute::intel::_SGSize::value;
    const GreedyDecodePlan plan = build_greedy_decode_plan<kSubgroups>(
        scratch, M_per_expert, num_experts, launch_scales.a_block, [&](int32_t m) {
          return GreedyDecodePlanExpert{m > 0 ? static_cast<uint32_t>(n_tiles) : 0u, 0u};
        });
    const uint32_t tiles = plan.tiles[num_experts];
    const uint32_t grid = static_cast<uint32_t>(item.get_group_range(2));
    // tile_counter set: the first grid tiles static, the rest claimed from the counter.
    const bool steal = tile_counter != nullptr;
    GreedyTileClaim claim{scratch + greedy_decode_plan_words(num_experts) + DecodeTiles::kPartialWords, 0};
    int32_t expert = 0;
    for (uint32_t linear = static_cast<uint32_t>(group); linear < tiles;
         linear = next_greedy_tile(linear, grid, tile_counter, steal, claim)) {
      expert = greedy_decode_plan_expert(plan, num_experts, expert, linear);
      run_tile(expert, static_cast<int32_t>(linear - plan.tiles[expert]), M_per_expert[expert],
               plan.rows[expert], plan.scale_a[expert]);
    }
    if (steal) {
      release_greedy_tile_counter(tile_counter, grid);
    }
  }
}

} // namespace deepklox::moe::kernel
