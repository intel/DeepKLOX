/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

// Upstream-ready Xe3P cache-policy extensions for CuTe 2D block copy atoms.
// Target SYCL-TLA header: <cute/arch/copy_xe_2d.hpp> (add XeLoadCachePolicy
// template parameter to cute::XE_LOAD_2D_TRANSPOSE and cute::XE_PREFETCH_2D).
// Delegates directly to native SYCL-TLA atoms for the default L1+L2-cached
// policy (kCA_CA_UC).

#include "../../../namespace_config.h"

#include <cute/tensor.hpp>

#include <cute/arch/copy_xe_2d.hpp>
#include <cute/config.hpp>

namespace FLASH_NAMESPACE {
namespace cute_ext {

template <int Bits, int Height, int Width,
          cute::XeLoadCachePolicy CachePolicy =
              cute::XeLoadCachePolicy::kCA_CA_UC,
          int XImm = 0, int YImm = 0>
struct XE_LOAD_2D_TRANSPOSE_EXT {
  template <typename T>
  CUTE_DEVICE static void copy(const int *payload, T *dst) {
    if constexpr (CachePolicy == cute::XeLoadCachePolicy::kCA_CA_UC &&
                  XImm == 0 && YImm == 0) {
      cute::XE_LOAD_2D_TRANSPOSE<Bits, Height, Width>::copy(payload, dst);
    } else {
      static_assert(Bits == 32 && Height == 16 && Width == 16,
                    "Extended cache-policy 2D transpose supports d32.16x16tn");
      static_assert(XImm >= -512 && XImm <= 511 && YImm >= -512 && YImm <= 511,
                    "Xe3P block2d immediate offsets must fit in signed 10-bit");
#if defined(__SYCL_DEVICE_ONLY__)
      auto &dv = *reinterpret_cast<
          cute::intel::storage_vector_t<T, Width * Height * Bits / 16> *>(dst);
      if constexpr (CachePolicy == cute::XeLoadCachePolicy::kCA_CA_UC) {
        asm volatile("lsc_load_block2d.ugm.ca.ca.uc (M1, 1) %0:d32.16x16tn "
                     "flat[%1+(%2,%3)]\n"
                     : "=rw"(dv)
                     : "rw.u"(payload), "P"(XImm), "P"(YImm));
      } else if constexpr (CachePolicy == cute::XeLoadCachePolicy::kCA_UC_UC) {
        asm volatile("lsc_load_block2d.ugm.ca.uc.uc (M1, 1) %0:d32.16x16tn "
                     "flat[%1+(%2,%3)]\n"
                     : "=rw"(dv)
                     : "rw.u"(payload), "P"(XImm), "P"(YImm));
      } else if constexpr (CachePolicy == cute::XeLoadCachePolicy::kDefault) {
        asm volatile("lsc_load_block2d.ugm (M1, 1) %0:d32.16x16tn "
                     "flat[%1+(%2,%3)]\n"
                     : "=rw"(dv)
                     : "rw.u"(payload), "P"(XImm), "P"(YImm));
      } else {
        static_assert(CachePolicy == cute::XeLoadCachePolicy::kCA_CA_UC ||
                          CachePolicy == cute::XeLoadCachePolicy::kCA_UC_UC ||
                          CachePolicy == cute::XeLoadCachePolicy::kDefault,
                      "Unsupported XeLoadCachePolicy");
      }
#else
      (void)payload;
      (void)dst;
#endif
    }
  }
};

template <int Bits, int Height, int Width,
          cute::XeLoadCachePolicy CachePolicy =
              cute::XeLoadCachePolicy::kCA_CA_UC>
struct XE_PREFETCH_2D_EXT {
  CUTE_DEVICE static void copy(const int *payload) {
    if constexpr (CachePolicy == cute::XeLoadCachePolicy::kCA_CA_UC) {
      cute::XE_PREFETCH_2D<Bits, Height, Width>::copy(payload);
    } else {
      static_assert(Bits == 32 && Height == 32 && Width == 16,
                    "Extended cache-policy 2D prefetch supports d32.16x32nn");
      static_assert(CachePolicy == cute::XeLoadCachePolicy::kCA_UC_UC,
                    "Unsupported XeLoadCachePolicy");
#if defined(__SYCL_DEVICE_ONLY__)
      asm volatile("lsc_load_block2d.ugm.ca.uc.uc (M1, 1) %%null:d32.16x32nn "
                   "flat[%0+(0,0)]\n"
                   :
                   : "rw.u"(payload));
#else
      (void)payload;
#endif
    }
  }
};

template <int Bits, int Height, int Width,
          cute::XeStoreCachePolicy CachePolicy =
              cute::XeStoreCachePolicy::kUC_UC_UC,
          int XImm = 0, int YImm = 0>
struct XE_STORE_2D_EXT {
  template <typename T>
  CUTE_DEVICE static void copy(const int *payload, const T *src) {
    if constexpr (XImm == 0 && YImm == 0) {
      cute::XE_STORE_2D<Bits, Height, Width, CachePolicy>::copy(payload, src);
    } else {
      static_assert(Bits == 16 && Height == 8 && Width == 32,
                    "Extended 2D store supports d16.32x8nn");
      static_assert(XImm >= -512 && XImm <= 511 && YImm >= -512 && YImm <= 511,
                    "Xe3P block2d immediate offsets must fit in signed 10-bit");
#if defined(__SYCL_DEVICE_ONLY__)
      const auto &sv = *reinterpret_cast<
          const cute::intel::storage_vector_t<T, Width * Height * Bits / 16> *>(
          src);
      if constexpr (CachePolicy == cute::XeStoreCachePolicy::kUC_UC_UC) {
        asm volatile("lsc_store_block2d.ugm.uc.uc.uc (M1, 1) flat[%1+(%2,%3)] "
                     "%0:d16.32x8nn\n"
                     :
                     : "rw"(sv), "rw.u"(payload), "P"(XImm), "P"(YImm));
      } else if constexpr (CachePolicy == cute::XeStoreCachePolicy::kUC_WB_UC) {
        asm volatile("lsc_store_block2d.ugm.uc.wb.uc (M1, 1) flat[%1+(%2,%3)] "
                     "%0:d16.32x8nn\n"
                     :
                     : "rw"(sv), "rw.u"(payload), "P"(XImm), "P"(YImm));
      } else if constexpr (CachePolicy == cute::XeStoreCachePolicy::kDefault) {
        asm volatile("lsc_store_block2d.ugm (M1, 1) flat[%1+(%2,%3)] "
                     "%0:d16.32x8nn\n"
                     :
                     : "rw"(sv), "rw.u"(payload), "P"(XImm), "P"(YImm));
      } else {
        static_assert(CachePolicy == cute::XeStoreCachePolicy::kUC_UC_UC ||
                          CachePolicy == cute::XeStoreCachePolicy::kUC_WB_UC ||
                          CachePolicy == cute::XeStoreCachePolicy::kDefault,
                      "Unsupported XeStoreCachePolicy");
      }
#else
      (void)payload;
      (void)src;
#endif
    }
  }
};

} // namespace cute_ext
} // namespace FLASH_NAMESPACE
