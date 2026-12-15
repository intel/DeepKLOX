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
// The block 2D address payload of the MoE collectives' raw (non-cute) 2D loads: the prepacked
// B operand (PrepackedBLoader).
#pragma once

#include <cute/config.hpp>
#include <cute/atom/copy_traits_xe_2d.hpp>   // __builtin_IB_subgroup_createBlock2DAddressPayload

namespace deepklox::moe::kernel {

// A payload over a row-major surface of height rows of width_bytes bytes, rows pitch_bytes
// apart, for messages of block_width x block_height elements at (x, y) = (0, 0); the message
// sets X (elements) per load. Takes the real width, height and pitch: the builtin's
// minus-one encoding stays here.
CUTE_DEVICE int *moe_block_2d_payload(void const *base, int width_bytes, int height, int pitch_bytes,
                                      int block_width, int block_height) {
#ifdef __SYCL_DEVICE_ONLY__
  return __builtin_IB_subgroup_createBlock2DAddressPayload(
      reinterpret_cast<long>(base), width_bytes - 1, height - 1, pitch_bytes - 1, 0, 0, block_width,
      block_height, 1);
#else
  return nullptr;
#endif
}

} // namespace deepklox::moe::kernel
