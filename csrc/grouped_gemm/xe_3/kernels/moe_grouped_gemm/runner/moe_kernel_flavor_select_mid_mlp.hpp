/****************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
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
 ***************************************************************************************************/

/*! \file
    \brief The mid mask from the mid-mask MLP: per mask bit, the MLP's score on
   the launch's features; the bit is mid iff the score is > 0. The MLP and its
   weights are compiled once, in moe_api.cpp. */

#pragma once

#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/collective/greedy_tile_rules.hpp" // kernel::MidMask
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_api.hpp" // MemoryConfig
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_setup_inputs.hpp" // ScaleKind

namespace deepklox::moe {

// 384-wide mid tiles are compiled only for N=1536 and N=3072 (the only N 384
// divides evenly); every other N uses the standard 256-wide mid tile.
inline constexpr int mid_tile_n(int N) {
  return (N == 1536 || N == 3072) ? 384 : 256;
}

// One expert's tiles of one kind (NORMAL or MID) at one M: how many, their
// rows together, the shortest, and how many are shorter than the kind's medium
// bucket.
struct MidMlpTiles {
  int count = 0;
  int rows = 0;
  int min_rows = 0;
  int below_medium = 0;
};

// The Config a mid mask is for, as the MLP's features see it (mid_mlp_view,
// moe_kernel_flavor_select.hpp): its NORMAL and MID tile widths and its
// kernel's own tiles of one expert at M rows in an E-expert launch.
struct MidMlpConfigView {
  int normal_n = 0;
  int mid_n = 0;
  void (*tiles)(int E, int N, int K, int M, MidMlpTiles &normal,
                MidMlpTiles &mid) = nullptr;
};

// The mid mask from the MLP for this (memory configuration, dtype, Config) at N, K, E on a
// device of `cores` Xe-cores, if the MLP covers the dtype (else false, mask
// untouched). Bits past the last kMidFormulaClasses class stay normal. Cached
// per Config and launch shape. Defined in moe_api.cpp.
bool mid_mask_from_mlp(kernel::MidMask &mask, MemoryConfig memory_config, ScaleKind scale_kind,
                       int a_bits, int b_bits, MidMlpConfigView const &config,
                       int cores, int N, int K, int E);

} // namespace deepklox::moe
