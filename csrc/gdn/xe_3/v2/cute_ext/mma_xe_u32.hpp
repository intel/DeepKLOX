/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 * this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from this
 * software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 **************************************************************************************************/
#pragma once

// Upstream-ready packed uint32_t A-operand DPAS atom for Xe3P BF16.
// Target SYCL-TLA header: <cute/arch/mma_xe.hpp> (template `AVector_` on
// cute::XE_DPAS_TT::fma matching `BVector_`, avoiding IGC uint16_t SOA
// de-interleaving when A is assembled as packed bf16x2 dwords).
// Dependencies: <cute/config.hpp>, <cute/util/sycl_vec.hpp>, <cstdint> only
// (swap namespace to `cute`).

#include <cstdint>

#include <cute/config.hpp>
#include <cute/util/sycl_vec.hpp>

namespace deepklox::gdn::cute_ext {

struct XE_DPAS_TT_BF16_U32A {
  using DVector = cute::intel::vector_t<float, 8>;
  using AVector = cute::intel::vector_t<uint32_t, 4>;
  using BVector = cute::intel::vector_t<uint32_t, 8>;

  CUTE_DEVICE static void fma(DVector &d, AVector const &a, BVector const &b) {
#ifdef __SYCL_DEVICE_ONLY__
    asm("{\n"
        ".decl DST     v_type=G type=f  num_elts=128 alias=<%0,0>\n"
        ".decl SRC1_UD v_type=G type=UD num_elts=128 alias=<%2,0>\n"
        ".decl SRC2_UD v_type=G type=UD num_elts=64  alias=<%1,0>\n"
        "dpas.bf.bf.8.8 (M1, 16) DST.0 %%null.0 SRC1_UD.0 SRC2_UD(0,0)\n"
        "}\n"
        : "=rw"(d)
        : "rw"(a), "rw"(b));
#else
    (void)d;
    (void)a;
    (void)b;
#endif
  }

  CUTE_DEVICE static void fma(DVector &d, AVector const &a, BVector const &b,
                              DVector const &c) {
#ifdef __SYCL_DEVICE_ONLY__
    d = c;
    asm("{\n"
        ".decl DST     v_type=G type=f  num_elts=128 alias=<%0,0>\n"
        ".decl SRC1_UD v_type=G type=UD num_elts=128 alias=<%2,0>\n"
        ".decl SRC2_UD v_type=G type=UD num_elts=64  alias=<%1,0>\n"
        "dpas.bf.bf.8.8 (M1, 16) DST.0 DST.0 SRC1_UD.0 SRC2_UD(0,0)\n"
        "}\n"
        : "+rw"(d)
        : "rw"(a), "rw"(b));
#else
    (void)d;
    (void)a;
    (void)b;
    (void)c;
#endif
  }
};

} // namespace deepklox::gdn::cute_ext
