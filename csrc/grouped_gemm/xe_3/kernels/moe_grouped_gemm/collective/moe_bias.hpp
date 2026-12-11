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
// Per-expert [E, N] epilogue bias, added to the fp32 accumulator before the output rounding.
// Plain types only, so the host's VendorTensorMapping can hold it.
#pragma once

#include <cstdint>
#include <type_traits>

namespace deepklox::moe::kernel {

// The bias element type; the epilogue widens it to fp32 (exact for bf16 and fp16).
enum class MoeBiasType : int32_t { Fp32, Bf16, Fp16 };

constexpr int moe_bias_element_bytes(MoeBiasType type) {
  return type == MoeBiasType::Fp32 ? 4 : 2;
}

// MoeBias is the kernel's bias: on the host and as the kernel argument, data is the [E, N]
// base; in the tile loop, the expert's row (row()). MoeNoBias compiles the bias out. The host
// builds it with moe_bias_view.
struct MoeNoBias {};
struct MoeBias {
  void const *data = nullptr;
  MoeBiasType type = MoeBiasType::Fp32;
  bool block_2d = false;  // one 1 x 16 block 2D load per accumulator N block, else plain loads

  constexpr MoeBias row(int64_t e, int N) const {
    return {static_cast<char const *>(data) + e * N * moe_bias_element_bytes(type), type, block_2d};
  }
};
template <class Bias>
inline constexpr bool kMoeBias = std::is_same_v<Bias, MoeBias>;

} // namespace deepklox::moe::kernel
