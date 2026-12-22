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

// Upstream-ready Xe3P uniform 1D UGM and SLM block copy atoms (64B/256B/512B).
// Target SYCL-TLA header: <cute/arch/copy_xe.hpp>
// Dependencies: <cute/config.hpp>, <cute/tensor.hpp>,
// <cute/arch/copy_xe_2d.hpp>, <cstdint> only (swap namespace to `cute`).

#include <cstdint>

#include <cute/config.hpp>
#include <cute/tensor.hpp>

#include <cute/arch/copy_xe_2d.hpp>

namespace deepklox::gdn::cute_ext {

using cute::XeLoadCachePolicy;
using cute::XeStoreCachePolicy;

/* ---------------- Uniform 1D UGM block atoms ---------------- */

CUTE_DEVICE uint64_t pin_ugm_base(const void *ptr) {
#ifdef __SYCL_DEVICE_ONLY__
  const uint64_t addr = reinterpret_cast<uint64_t>(ptr);
  uint64_t base_grf;
  asm("mov (M1_NM, 1) %0(0,0)<1> %1(0,0)<0;1,0>\n"
      : "=rw"(base_grf)
      : "rw.u"(addr));
  return base_grf;
#else
  (void)ptr;
  return 0ull;
#endif
}

template <int Bytes,
          XeLoadCachePolicy CachePolicy = XeLoadCachePolicy::kCA_CA_UC>
struct XE_BLOCK_1D_LOAD {
  static_assert(Bytes == 256 || Bytes == 512,
                "XE_BLOCK_1D_LOAD supports 256B or 512B");

  template <int Off = 0, typename Dst>
  CUTE_DEVICE static void copy(uint64_t base_grf, Dst &dst) {
#ifdef __SYCL_DEVICE_ONLY__
    if constexpr (Bytes == 512) {
      if constexpr (CachePolicy == XeLoadCachePolicy::kST_CA_UC) {
        asm volatile(
            "lsc_load.ugm.st.ca.ca (M1_NM, 1) %0:d64x64t flat[%1+%2]:a64\n"
            : "=rw"(dst)
            : "rw"(base_grf), "P"(Off));
      } else if constexpr (CachePolicy == XeLoadCachePolicy::kST_UC_UC) {
        asm volatile(
            "lsc_load.ugm.st.uc.uc (M1_NM, 1) %0:d64x64t flat[%1+%2]:a64\n"
            : "=rw"(dst)
            : "rw"(base_grf), "P"(Off));
      } else {
        asm volatile(
            "lsc_load.ugm.ca.ca.ca (M1_NM, 1) %0:d64x64t flat[%1+%2]:a64\n"
            : "=rw"(dst)
            : "rw"(base_grf), "P"(Off));
      }
    } else {
      asm volatile(
          "lsc_load.ugm.ca.ca.ca (M1_NM, 1) %0:d32x64t flat[%1+%2]:a64\n"
          : "=rw"(dst)
          : "rw"(base_grf), "P"(Off));
    }
#else
    (void)base_grf;
    (void)dst;
#endif
  }

  template <typename Dst>
  CUTE_DEVICE static void copy(const void *ptr, Dst &dst) {
    copy<0>(pin_ugm_base(ptr), dst);
  }

  template <int Off0, int Off1, int Off2, typename D0, typename D1, typename D2>
  CUTE_DEVICE static void copy_x3(uint64_t base_grf, D0 &d0, D1 &d1, D2 &d2) {
    static_assert(Bytes == 256, "copy_x3 is specialized for 256B vectors");
#ifdef __SYCL_DEVICE_ONLY__
    asm volatile("lsc_load.ugm.ca.ca.ca (M1_NM, 1) %0:d32x64t flat[%3+%4]:a64\n"
                 "lsc_load.ugm.ca.ca.ca (M1_NM, 1) %1:d32x64t flat[%3+%5]:a64\n"
                 "lsc_load.ugm.ca.ca.ca (M1_NM, 1) %2:d32x64t flat[%3+%6]:a64\n"
                 : "=rw"(d0), "=rw"(d1), "=rw"(d2)
                 : "rw"(base_grf), "P"(Off0), "P"(Off1), "P"(Off2));
#else
    (void)base_grf;
    (void)d0;
    (void)d1;
    (void)d2;
#endif
  }

  CUTE_DEVICE static void prefetch(const void *ptr) {
    static_assert(Bytes == 512, "prefetch is specialized for 512B blocks");
#ifdef __SYCL_DEVICE_ONLY__
    const uint64_t base_grf = pin_ugm_base(ptr);
    asm volatile(
        "lsc_load.ugm.ca.ca.ca (M1_NM, 1) %%null:d64x64t flat[%0]:a64\n" ::"rw"(
            base_grf));
#else
    (void)ptr;
#endif
  }
};

template <int Bytes,
          XeStoreCachePolicy CachePolicy = XeStoreCachePolicy::kUC_WB_WB>
struct XE_BLOCK_1D_STORE {
  static_assert(Bytes == 256 || Bytes == 512,
                "XE_BLOCK_1D_STORE supports 256B or 512B");

  template <int Off = 0, typename Src>
  CUTE_DEVICE static void copy(uint64_t base_grf, Src const &src) {
#ifdef __SYCL_DEVICE_ONLY__
    if constexpr (Bytes == 512) {
      if constexpr (CachePolicy == XeStoreCachePolicy::kUC_UC_UC) {
        asm volatile(
            "lsc_store.ugm.uc.uc.uc (M1_NM, 1) flat[%0+%2]:a64 %1:d64x64t\n" ::
                "rw"(base_grf),
            "rw"(src), "P"(Off));
      } else {
        asm volatile(
            "lsc_store.ugm.uc.wb.wb (M1_NM, 1) flat[%0+%2]:a64 %1:d64x64t\n" ::
                "rw"(base_grf),
            "rw"(src), "P"(Off));
      }
    } else {
      asm volatile(
          "lsc_store.ugm.uc.wb.wb (M1_NM, 1) flat[%0+%2]:a64 %1:d32x64t\n" ::
              "rw"(base_grf),
          "rw"(src), "P"(Off));
    }
#else
    (void)base_grf;
    (void)src;
#endif
  }

  template <typename Src>
  CUTE_DEVICE static void copy(void *ptr, Src const &src) {
    copy<0>(pin_ugm_base(ptr), src);
  }
};

/* ---------------- Uniform 1D SLM block atoms ---------------- */

CUTE_DEVICE uint32_t pin_slm_base(const void *slm_ptr) {
#ifdef __SYCL_DEVICE_ONLY__
  const uint32_t addr =
      static_cast<uint32_t>(reinterpret_cast<uintptr_t>(slm_ptr));
  uint32_t base_grf;
  asm("mov (M1_NM, 1) %0(0,0)<1> %1(0,0)<0;1,0>\n"
      : "=rw"(base_grf)
      : "rw.u"(addr));
  return base_grf;
#else
  (void)slm_ptr;
  return 0u;
#endif
}

template <int Bytes> struct XE_SLM_BLOCK_LOAD {
  static_assert(Bytes == 64 || Bytes == 256 || Bytes == 512,
                "XE_SLM_BLOCK_LOAD supports 64B, 256B, or 512B");

  template <int Off = 0, typename Dst>
  CUTE_DEVICE static void copy(uint32_t base_grf, Dst &dst) {
#ifdef __SYCL_DEVICE_ONLY__
    if constexpr (Bytes == 512) {
      asm volatile("lsc_load.slm (M1_NM, 1) %0:d64x64t flat[%1+%2]:a32\n"
                   : "=rw"(dst)
                   : "rw"(base_grf), "P"(Off));
    } else if constexpr (Bytes == 256) {
      asm volatile("lsc_load.slm (M1_NM, 1) %0:d32x64t flat[%1+%2]:a32\n"
                   : "=rw"(dst)
                   : "rw"(base_grf), "P"(Off));
    } else {
      asm volatile("lsc_load.slm (M1_NM, 1) %0:d32x16t flat[%1+%2]:a32\n"
                   : "=rw"(dst)
                   : "rw"(base_grf), "P"(Off));
    }
#else
    (void)base_grf;
    (void)dst;
#endif
  }

  template <typename Dst>
  CUTE_DEVICE static void copy(const void *slm_ptr, Dst &dst) {
    copy<0>(pin_slm_base(slm_ptr), dst);
  }

  template <int Off0, int Off1, typename D0, typename D1>
  CUTE_DEVICE static void copy_x2(uint32_t base_grf, D0 &d0, D1 &d1) {
#ifdef __SYCL_DEVICE_ONLY__
    if constexpr (Bytes == 512) {
      asm volatile("lsc_load.slm (M1_NM, 1) %0:d64x64t flat[%2+%3]:a32\n"
                   "lsc_load.slm (M1_NM, 1) %1:d64x64t flat[%2+%4]:a32\n"
                   : "=rw"(d0), "=rw"(d1)
                   : "rw"(base_grf), "P"(Off0), "P"(Off1));
    } else {
      static_assert(Bytes == 64);
      asm volatile("lsc_load.slm (M1_NM, 1) %0:d32x16t flat[%2+%3]:a32\n"
                   "lsc_load.slm (M1_NM, 1) %1:d32x16t flat[%2+%4]:a32\n"
                   : "=rw"(d0), "=rw"(d1)
                   : "rw"(base_grf), "P"(Off0), "P"(Off1));
    }
#else
    (void)base_grf;
    (void)d0;
    (void)d1;
#endif
  }

  template <int Off0, int Off1, int Off2, typename D0, typename D1, typename D2>
  CUTE_DEVICE static void copy_x3(uint32_t base_grf, D0 &d0, D1 &d1, D2 &d2) {
#ifdef __SYCL_DEVICE_ONLY__
    if constexpr (Bytes == 512) {
      asm volatile("lsc_load.slm (M1_NM, 1) %0:d64x64t flat[%3+%4]:a32\n"
                   "lsc_load.slm (M1_NM, 1) %1:d64x64t flat[%3+%5]:a32\n"
                   "lsc_load.slm (M1_NM, 1) %2:d64x64t flat[%3+%6]:a32\n"
                   : "=rw"(d0), "=rw"(d1), "=rw"(d2)
                   : "rw"(base_grf), "P"(Off0), "P"(Off1), "P"(Off2));
    } else {
      static_assert(Bytes == 256);
      asm volatile("lsc_load.slm (M1_NM, 1) %0:d32x64t flat[%3+%4]:a32\n"
                   "lsc_load.slm (M1_NM, 1) %1:d32x64t flat[%3+%5]:a32\n"
                   "lsc_load.slm (M1_NM, 1) %2:d32x64t flat[%3+%6]:a32\n"
                   : "=rw"(d0), "=rw"(d1), "=rw"(d2)
                   : "rw"(base_grf), "P"(Off0), "P"(Off1), "P"(Off2));
    }
#else
    (void)base_grf;
    (void)d0;
    (void)d1;
    (void)d2;
#endif
  }

  template <int Off0, int Off1, int Off2, int Off3, typename D0, typename D1,
            typename D2, typename D3>
  CUTE_DEVICE static void copy_x4(uint32_t base_grf, D0 &d0, D1 &d1, D2 &d2,
                                  D3 &d3) {
#ifdef __SYCL_DEVICE_ONLY__
    if constexpr (Bytes == 512) {
      asm volatile("lsc_load.slm (M1_NM, 1) %0:d64x64t flat[%4+%5]:a32\n"
                   "lsc_load.slm (M1_NM, 1) %1:d64x64t flat[%4+%6]:a32\n"
                   "lsc_load.slm (M1_NM, 1) %2:d64x64t flat[%4+%7]:a32\n"
                   "lsc_load.slm (M1_NM, 1) %3:d64x64t flat[%4+%8]:a32\n"
                   : "=rw"(d0), "=rw"(d1), "=rw"(d2), "=rw"(d3)
                   : "rw"(base_grf), "P"(Off0), "P"(Off1), "P"(Off2),
                     "P"(Off3));
    } else {
      static_assert(Bytes == 64);
      asm volatile("lsc_load.slm (M1_NM, 1) %0:d32x16t flat[%4+%5]:a32\n"
                   "lsc_load.slm (M1_NM, 1) %1:d32x16t flat[%4+%6]:a32\n"
                   "lsc_load.slm (M1_NM, 1) %2:d32x16t flat[%4+%7]:a32\n"
                   "lsc_load.slm (M1_NM, 1) %3:d32x16t flat[%4+%8]:a32\n"
                   : "=rw"(d0), "=rw"(d1), "=rw"(d2), "=rw"(d3)
                   : "rw"(base_grf), "P"(Off0), "P"(Off1), "P"(Off2),
                     "P"(Off3));
    }
#else
    (void)base_grf;
    (void)d0;
    (void)d1;
    (void)d2;
    (void)d3;
#endif
  }

  template <int BaseOff, typename D>
  CUTE_DEVICE static void copy_x4_seq(uint32_t base_grf, D &d0, D &d1, D &d2,
                                      D &d3) {
    copy_x4<BaseOff, BaseOff + Bytes, BaseOff + 2 * Bytes, BaseOff + 3 * Bytes>(
        base_grf, d0, d1, d2, d3);
  }
};

template <int Bytes> struct XE_SLM_BLOCK_STORE {
  static_assert(Bytes == 256 || Bytes == 512,
                "XE_SLM_BLOCK_STORE supports 256B or 512B");

  template <int Off = 0, typename Src>
  CUTE_DEVICE static void copy(uint32_t base_grf, Src const &src) {
#ifdef __SYCL_DEVICE_ONLY__
    if constexpr (Bytes == 512) {
      asm volatile(
          "lsc_store.slm (M1_NM, 1) flat[%0+%2]:a32 %1:d64x64t\n" ::"rw"(
              base_grf),
          "rw"(src), "P"(Off));
    } else {
      asm volatile(
          "lsc_store.slm (M1_NM, 1) flat[%0+%2]:a32 %1:d32x64t\n" ::"rw"(
              base_grf),
          "rw"(src), "P"(Off));
    }
#else
    (void)base_grf;
    (void)src;
#endif
  }

  template <typename Src>
  CUTE_DEVICE static void copy(void *slm_ptr, Src const &src) {
    copy<0>(pin_slm_base(slm_ptr), src);
  }
};

} // namespace deepklox::gdn::cute_ext
