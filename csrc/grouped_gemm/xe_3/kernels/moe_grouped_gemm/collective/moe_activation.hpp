/***************************************************************************************************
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
 **************************************************************************************************/
#pragma once

// Gate/up activations of the fused gate/up grouped GEMM: out = activation(gate, up), in fp32,
// per output element. The GEMM's N is 2 * intermediate, and B is packed with gate and up
// interleaved per 16 columns (prepack_b<..., GateUp>): GEMM column block 2j is gate block j,
// 2j + 1 is up block j, so a work-item's accumulator holds each gate value next to its up
// value and D column block j is activation(block 2j, block 2j + 1). MoeNoActivation is the
// plain grouped GEMM (D is N wide, no pairing).

#include <cmath>

#include <sycl/sycl.hpp>

#include <cute/tensor.hpp>

#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/collective/moe_b_operand.hpp"   // MoeTileShape

namespace deepklox::moe::kernel {

struct MoeNoActivation {};

// One DPAS C atom of a work-item: 8 rows of one output column, fp32.
using MoeAccumulatorAtom = intel::vector_t<float, 8>;

#if defined(__SYCL_DEVICE_ONLY__)
SYCL_EXTERNAL extern "C" float __builtin_IB_sigmf(float);
#endif

// sigmoid(x) of one atom: the native sigm on the device, the precise form on the host.
CUTE_DEVICE MoeAccumulatorAtom moe_sigmoid(MoeAccumulatorAtom x) {
  MoeAccumulatorAtom y;
  CUTE_UNROLL
  for (int i = 0; i < 8; ++i) {
#if defined(__SYCL_DEVICE_ONLY__)
    y[i] = __builtin_IB_sigmf(x[i]);
#else
    y[i] = 1.0f / (1.0f + std::exp(-x[i]));
#endif
  }
  return y;
}

// silu(gate) * up = gate * up * sigmoid(gate).
struct MoeSiluActivation {
  CUTE_DEVICE MoeAccumulatorAtom operator()(MoeAccumulatorAtom gate, MoeAccumulatorAtom up) const {
    return gate * up * moe_sigmoid(gate);
  }
};

// silu(gate) * up, stored MX quantized (moe_store_gate_up_mx): the gate/up_quant flavors' kernels.
struct MoeSiluMxQuantActivation : MoeSiluActivation {};

template <class Activation>
inline constexpr bool kMoeGateUp = !cute::is_same_v<Activation, MoeNoActivation>;
template <class Activation>
inline constexpr bool kMoeQuantOut = cute::is_same_v<Activation, MoeSiluMxQuantActivation>;

// The TiledMMA a tile's D is stored through: the tile's own, or for the gate/up GEMM the same
// subgroup grid at half N (BLK_N/2 output columns, SG_N/2 per subgroup), so the store
// fragment and copy are the plain kernel's at half width.
template <class TiledMma, bool GateUp>
struct MoeOutputMmaFor { using type = TiledMma; };

template <class Atom, class AtomLayout, class Permutation>
struct MoeOutputMmaFor<cute::TiledMMA<Atom, AtomLayout, Permutation>, true> {
  using Tile = MoeTileShape<cute::TiledMMA<Atom, AtomLayout, Permutation>>;
  // SG_N 16 (gate or up only): the tile's own; only the staged quantized store runs on it.
  using type = cute::conditional_t<Tile::SG_N % 32 != 0, cute::TiledMMA<Atom, AtomLayout, Permutation>,
                                   typename cute::TiledMMAHelper<
      Atom, cute::Layout<cute::Shape<cute::Int<Tile::BLK_M>, cute::Int<Tile::BLK_N / 2>, cute::Int<Tile::BLK_K>>>,
      AtomLayout>::TiledMMA>;
};

} // namespace deepklox::moe::kernel
