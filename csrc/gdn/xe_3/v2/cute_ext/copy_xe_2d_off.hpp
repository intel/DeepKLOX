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

// Upstream-ready Xe3P immediate-offset 2D block load atoms on hoisted payloads.
// Target SYCL-TLA header: <cute/arch/copy_xe_2d.hpp> (add template <int X=0,
// int Y=0> offset support to cute::XE_LOAD_2D / XE_LOAD_2D_TRANSPOSE /
// XE_LOAD_2D_VNNI). Dependencies: <cute/config.hpp>, <cstdint> only (swap
// namespace to `cute`).

#include <cstdint>

#include <cute/config.hpp>
#include "gdn/xe_3/v2/cute_ext/xe_2d_payload.hpp"

namespace deepklox::gdn::cute_ext {

template <int Bits, int Height, int Width, int BlockWidth = Width>
struct XE_LOAD_2D_OFF {
  static constexpr int Count = Width / BlockWidth;
  template <int X, int Y, typename Dst>
  CUTE_DEVICE static void copy(const int *pl, Dst &dst) {
#ifdef __SYCL_DEVICE_ONLY__
    asm volatile("lsc_load_block2d.ugm.ca.ca.ca (M1_NM, 1) %0:d%4.%5x%6x%7nn "
                 "flat[%1+(%2,%3)]"
                 : "=rw"(dst)
                 : "rw.u"(pl), "P"(X), "P"(Y), "P"(Bits), "P"(Count),
                   "P"(BlockWidth), "P"(Height));
#else
    (void)pl;
    (void)dst;
#endif
  }
};

template <int Bits, int Height, int Width> struct XE_LOAD_2D_TRANSPOSE_OFF {
  template <int X, int Y, typename Dst>
  CUTE_DEVICE static void copy(const int *pl, Dst &dst) {
#ifdef __SYCL_DEVICE_ONLY__
    asm volatile("lsc_load_block2d.ugm.ca.ca.ca (M1_NM, 1) %0:d%4.%5x%6tn "
                 "flat[%1+(%2,%3)]"
                 : "=rw"(dst)
                 : "rw.u"(pl), "P"(X), "P"(Y), "P"(Bits), "P"(Width),
                   "P"(Height));
#else
    (void)pl;
    (void)dst;
#endif
  }
};

template <int Bits, int Height, int Width, int BlockWidth = Width>
struct XE_LOAD_2D_VNNI_OFF {
  static constexpr int Count = Width / BlockWidth;
  template <int X, int Y, typename Dst>
  CUTE_DEVICE static void copy(const int *pl, Dst &dst) {
#ifdef __SYCL_DEVICE_ONLY__
    asm volatile("lsc_load_block2d.ugm.ca.ca.ca (M1_NM, 1) %0:d%4.%5x%6x%7nt "
                 "flat[%1+(%2,%3)]"
                 : "=rw"(dst)
                 : "rw.u"(pl), "P"(X), "P"(Y), "P"(Bits), "P"(Count),
                   "P"(BlockWidth), "P"(Height));
#else
    (void)pl;
    (void)dst;
#endif
  }
};

} // namespace deepklox::gdn::cute_ext
