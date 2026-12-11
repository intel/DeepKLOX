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

// DecodeTiles: Mma8 / Mma32 / Mma64 / Mma128 (one subgroup in M, kN wide), kN, kThreads.
template <bool Direct, class Mainloop, class GmemTiledCopyA, class GmemTiledCopyB,
          class GmemTiledCopyD, class LayoutA, class LayoutB, class LayoutD, class DecodeTiles,
          typename ElementA, typename ElementB, typename ElementS, typename ElementD>
CUTE_DEVICE void MoEGEMMDecode(const ElementA *Activations, const ElementB *Weights,
                               const ElementS *ScalesA, const ElementS *ScalesB, ElementD *Outputs,
                               const int32_t *M_per_expert, const int32_t num_experts, const int32_t N,
                               const int32_t K, const int32_t weights_k, const int32_t GroupN,
                               const int32_t GroupK, int32_t *scratch) {
  using Scales = MoeLaunchScales<Mainloop, typename DecodeTiles::Mma128, ElementA, ElementS>;
  const Scales launch_scales(ScalesA, ScalesB, N, K, GroupN, GroupK, /*fp16_scales=*/false);
  const int32_t n_tiles = cute::ceil_div(N, DecodeTiles::kN);

  // One (expert, N tile): the expert's rows in row tiles.
  auto run_tile = [&](int32_t expert, int32_t n_tile, int32_t rows, int64_t row_offset,
                      int64_t scale_a_offset) {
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
    auto D = make_greedy_tensor<ElementD, LayoutD>(Outputs + row_offset * N, rows, N);
    auto scales = launch_scales.operands(expert, static_cast<int32_t>(scale_a_offset), rows);
    MoeNoBias bias{};
    MoeNoDefer store{};
    for (int32_t offset = 0; offset < rows; offset += kDecodeMaxRowTile) {
      const auto coord = make_coord(offset, n_tile, _, 0);
      auto mainloop = [&](auto mma) {
        moe_mainloop<GmemTiledCopyA, GmemTiledCopyB, GmemTiledCopyD, Mainloop, MoeDefaultTilePolicy>(
            A, B, scales, D, coord, mma, store, bias);
      };
      switch (decode_row_tile(rows - offset)) {
      case 8:  mainloop(typename DecodeTiles::Mma8{}); break;
      case 32: mainloop(typename DecodeTiles::Mma32{}); break;
      case 64: mainloop(typename DecodeTiles::Mma64{}); break;
      default: mainloop(typename DecodeTiles::Mma128{}); break;
      }
    }
  };

  const auto item = compat::get_nd_item<3>();
  const int32_t group = static_cast<int32_t>(item.get_group_linear_id());
  if constexpr (Direct) {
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
    int32_t expert = 0;
    for (uint32_t linear = static_cast<uint32_t>(group); linear < tiles; linear += grid) {
      expert = greedy_decode_plan_expert(plan, num_experts, expert, linear);
      run_tile(expert, static_cast<int32_t>(linear - plan.tiles[expert]), M_per_expert[expert],
               plan.rows[expert], plan.scale_a[expert]);
    }
  }
}

} // namespace deepklox::moe::kernel
