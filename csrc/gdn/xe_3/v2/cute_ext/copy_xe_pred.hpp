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

// Upstream-ready Xe3P branchless predicated scattered UGM store atom.
// Target SYCL-TLA header: <cute/atom/copy_traits_xe_load_store.hpp> (predicated
// overload of cute::XE_STORE).
// Dependencies: <cute/config.hpp>, <cute/tensor.hpp>,
// <cute/arch/copy_xe_2d.hpp>, <cstdint> only (swap namespace to `cute`).

#include <cstdint>

#include <cute/config.hpp>
#include <cute/tensor.hpp>

#include <cute/arch/copy_xe_2d.hpp>

namespace deepklox::gdn::cute_ext {

using cute::XeStoreCachePolicy;

template <class S, class D = S,
          XeStoreCachePolicy CachePolicy = XeStoreCachePolicy::kWB_WB_UC>
struct XE_STORE_PRED {
  static_assert(sizeof(S) == sizeof(D));
  static constexpr int N = sizeof(S) / sizeof(uint32_t);
  static_assert(N == 4 || N == 8, "XE_STORE_PRED supports d32x4 or d32x8");
  static_assert(CachePolicy == XeStoreCachePolicy::kWB_WB_UC);

  CUTE_DEVICE static void copy(S const &src, D &dst, int active) {
#ifdef __SYCL_DEVICE_ONLY__
    const uint64_t addr = reinterpret_cast<uint64_t>(&dst);
    asm volatile(
        "{\n"
        ".decl ACT v_type=G type=d num_elts=16 align=dword alias=<%2, 0>\n"
        ".decl P1 v_type=P num_elts=16\n"
        "cmp.ne (M1_NM, 16) P1 ACT(0,0)<1;1,0> 0x0:d\n"
        "(P1) lsc_store.ugm.wb.wb.uc (M1_NM, 16) flat[%0]:a64 %1:d32x%3\n"
        "}\n" ::"rw"(addr),
        "rw"(src), "rw"(active), "P"(N)
        : "memory");
#else
    (void)src;
    (void)dst;
    (void)active;
#endif
  }
};

} // namespace deepklox::gdn::cute_ext
