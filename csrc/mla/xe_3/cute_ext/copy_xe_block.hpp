/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

// Upstream-ready Xe3P 1D subgroup-block & immediate-offset SLM/GMEM copy atoms.
// Target SYCL-TLA headers: <cute/arch/copy_xe.hpp> and
// <cute/atom/copy_traits_xe_load_store.hpp>.
// Delegates to native SYCL-TLA atoms whenever layout-compatible:
//   - 64 B SLM loads (cold/merge) -> cute::XE_1D_LDSM
//   - 64 B GMEM loads / stores    -> cute::XE_LOAD / cute::XE_STORE

#include "../../../namespace_config.h"

#include <cute/arch/copy_xe.hpp>
#include <cute/arch/copy_xe_2d.hpp>
#include <cute/atom/copy_traits_xe_load_store.hpp>
#include <cute/tensor.hpp>
#include <sycl/sycl.hpp>

#include <cstdint>

namespace FLASH_NAMESPACE {
namespace cute_ext {

// -----------------------------------------------------------------------------
// Typed SLM / GMEM Address Helpers
// -----------------------------------------------------------------------------
template <class Engine, class Layout>
CUTE_DEVICE uint32_t smem_addr(const cute::Tensor<Engine, Layout> &t) {
  return cute::cast_smem_ptr_to_uint(cute::raw_pointer_cast(t.data()));
}

template <typename T> CUTE_DEVICE uint32_t smem_addr(const T *elem_ptr) {
  return cute::cast_smem_ptr_to_uint(elem_ptr);
}

template <class Engine, class Layout>
CUTE_DEVICE uint64_t gmem_addr(const cute::Tensor<Engine, Layout> &t) {
  return reinterpret_cast<uint64_t>(cute::raw_pointer_cast(t.data()));
}

template <typename T> CUTE_DEVICE uint64_t gmem_addr(const T *elem_ptr) {
  return reinterpret_cast<uint64_t>(elem_ptr);
}

// Materialize a uniform 32-bit SLM byte address once into lane 0 of a
// GRF-aligned register so repeated XE_SLM_{LOAD,STORE}_BLOCK calls share one
// address GRF instead of emitting a SIMD16 broadcast mov before each sendg.
CUTE_DEVICE uint32_t pin_slm_addr(uint32_t addr) {
#if defined(__SYCL_DEVICE_ONLY__)
  uint32_t pinned;
  asm("mov (M1_NM, 1) %0(0,0)<1> %1(0,0)<0;1,0>\n"
      : "=rw"(pinned)
      : "rw.u"(addr));
  return pinned;
#else
  return addr;
#endif
}

// 1. Native SYCL-TLA 64 B SLM Lane Load (delegates to cute::XE_1D_LDSM)
struct XE_SLM_LOAD_LANE {
  template <typename T>
  CUTE_DEVICE static void copy(uint32_t base_byte_addr, T &dst) {
    static_assert(sizeof(T) == 4, "XE_SLM_LOAD_LANE loads 4 B per lane");
    auto sg =
        sycl::ext::oneapi::this_work_item::get_nd_item<1>().get_sub_group();
    const uintptr_t lane_addr = static_cast<uintptr_t>(
        base_byte_addr + (sg.get_local_linear_id() << 2));
#if defined(__SYCL_DEVICE_ONLY__)
    const auto &ref =
        *reinterpret_cast<typename sycl::decorated_local_ptr<const T>::pointer>(
            lane_addr);
#else
    const auto &ref = *reinterpret_cast<const T *>(lane_addr);
#endif
    cute::XE_1D_LDSM<T, T>::copy(ref, dst);
  }

  template <class Engine, class Layout, typename T>
  CUTE_DEVICE static void copy(const cute::Tensor<Engine, Layout> &smem_t,
                               T &dst) {
    static_assert(sizeof(T) == 4, "XE_SLM_LOAD_LANE loads 4 B per lane");
    auto sg =
        sycl::ext::oneapi::this_work_item::get_nd_item<1>().get_sub_group();
    cute::XE_1D_LDSM<T, T>::copy(smem_t(int(sg.get_local_linear_id())), dst);
  }
};

// -----------------------------------------------------------------------------
// 2. Uniform Subgroup 1D Block SLM Copy Atoms (M1_NM, 1, striped GRFs)
// -----------------------------------------------------------------------------
// Candidate for upstream cute/arch/copy_xe.hpp: uniform subgroup block loads
// (Bytes in {16, 64, 256, 512}) and stores (Bytes in {32, 512}). Prefer
// XE_SLM_LOAD_LANE (native cute::XE_1D_LDSM) for 64 B loads outside hot tile
// loops; uniform block loads avoid 16-lane scattered SLM traffic on hot 16 B
// mask/flag and 64 B scale reads.
template <int Bytes, int ImmOff = 0> struct XE_SLM_LOAD_BLOCK {
  static_assert(
      Bytes == 16 || Bytes == 64 || Bytes == 256 || Bytes == 512,
      "Supported uniform SLM block load widths are 16, 64, 256, 512 B");

  template <typename Vec>
  CUTE_DEVICE static void copy(uint32_t src_addr, Vec &dst) {
    if constexpr (Bytes == 512) {
      static_assert(sizeof(Vec) == 32, "per-lane size of 8 GRFs is 32 B");
#if defined(__SYCL_DEVICE_ONLY__)
      if constexpr (ImmOff == 0) {
        asm volatile("lsc_load.slm (M1_NM, 1) %0:d64x64t flat[%1]:a32\n"
                     : "=rw"(dst)
                     : "rw"(src_addr));
      } else {
        asm volatile("lsc_load.slm (M1_NM, 1) %0:d64x64t flat[%1+%2]:a32\n"
                     : "=rw"(dst)
                     : "rw"(src_addr), "P"(ImmOff));
      }
#else
      (void)src_addr;
      dst = Vec{};
#endif
    } else if constexpr (Bytes == 256) {
      static_assert(sizeof(Vec) == 16);
#if defined(__SYCL_DEVICE_ONLY__)
      if constexpr (ImmOff == 0) {
        asm volatile("lsc_load.slm (M1_NM, 1) %0:d32x64t flat[%1]:a32\n"
                     : "=rw"(dst)
                     : "rw"(src_addr));
      } else {
        asm volatile("lsc_load.slm (M1_NM, 1) %0:d32x64t flat[%1+%2]:a32\n"
                     : "=rw"(dst)
                     : "rw"(src_addr), "P"(ImmOff));
      }
#else
      (void)src_addr;
      dst = Vec{};
#endif
    } else if constexpr (Bytes == 64) {
      static_assert(ImmOff == 0 && sizeof(Vec) == 4);
#if defined(__SYCL_DEVICE_ONLY__)
      asm volatile("lsc_load.slm (M1_NM, 1) %0:d32x16t flat[%1]:a32\n"
                   : "=rw"(dst)
                   : "rw"(src_addr));
#else
      (void)src_addr;
      dst = Vec{};
#endif
    } else if constexpr (Bytes == 16) {
      static_assert(ImmOff == 0 && sizeof(Vec) == 4);
#if defined(__SYCL_DEVICE_ONLY__)
      asm volatile("lsc_load.slm (M1_NM, 1) %0:d32x4t flat[%1]:a32\n"
                   : "=rw"(dst)
                   : "rw"(src_addr));
#else
      (void)src_addr;
      dst = Vec{};
#endif
    }
  }

  template <class Engine, class Layout, typename Vec>
  CUTE_DEVICE static void copy(const cute::Tensor<Engine, Layout> &smem_t,
                               Vec &dst) {
    copy(smem_addr(smem_t), dst);
  }
};

template <int Bytes, int ImmOff = 0> struct XE_SLM_STORE_BLOCK {
  static_assert(Bytes == 4 || Bytes == 32 || Bytes == 64 || Bytes == 256 ||
                    Bytes == 512,
                "XE_SLM_STORE_BLOCK supports 4, 32, 64, 256, and 512 B");
  template <typename Vec>
  CUTE_DEVICE static void copy(const Vec &src, uint32_t dst_addr) {
#if defined(__SYCL_DEVICE_ONLY__)
    if constexpr (Bytes == 512) {
      static_assert(sizeof(Vec) == 32, "per-lane size of 8 GRFs is 32 B");
      if constexpr (ImmOff == 0) {
        asm volatile("lsc_store.slm (M1_NM, 1) flat[%1]:a32 %0:d64x64t\n"
                     :
                     : "rw"(src), "rw"(dst_addr)
                     : "memory");
      } else {
        asm volatile("lsc_store.slm (M1_NM, 1) flat[%1+%2]:a32 %0:d64x64t\n"
                     :
                     : "rw"(src), "rw"(dst_addr), "P"(ImmOff)
                     : "memory");
      }
    } else if constexpr (Bytes == 256) {
      static_assert(sizeof(Vec) == 16, "per-lane size of 4 GRFs is 16 B");
      if constexpr (ImmOff == 0) {
        asm volatile("lsc_store.slm (M1_NM, 1) flat[%1]:a32 %0:d64x32t\n"
                     :
                     : "rw"(src), "rw"(dst_addr)
                     : "memory");
      } else {
        asm volatile("lsc_store.slm (M1_NM, 1) flat[%1+%2]:a32 %0:d64x32t\n"
                     :
                     : "rw"(src), "rw"(dst_addr), "P"(ImmOff)
                     : "memory");
      }
    } else if constexpr (Bytes == 64) {
      static_assert(ImmOff == 0 && sizeof(Vec) == 4);
      asm volatile("lsc_store.slm (M1_NM, 1) flat[%1]:a32 %0:d32x16t\n"
                   :
                   : "rw"(src), "rw"(dst_addr)
                   : "memory");
    } else if constexpr (Bytes == 32) {
      static_assert(ImmOff == 0 && sizeof(Vec) == 4);
      asm volatile("lsc_store.slm (M1_NM, 1) flat[%1]:a32 %0:d32x8t\n"
                   :
                   : "rw"(src), "rw"(dst_addr)
                   : "memory");
    } else if constexpr (Bytes == 4) {
      static_assert(ImmOff == 0 && sizeof(Vec) == 4);
      asm volatile("lsc_store.slm (M1_NM, 1) flat[%1]:a32 %0:d32\n"
                   :
                   : "rw"(src), "rw"(dst_addr)
                   : "memory");
    }
#else
    (void)src;
    (void)dst_addr;
#endif
  }

  template <typename Vec, class Engine, class Layout>
  CUTE_DEVICE static void copy(const Vec &src,
                               const cute::Tensor<Engine, Layout> &smem_t) {
    copy(src, smem_addr(smem_t));
  }
};

// Fused 2x512 B uniform SLM load sharing one address GRF (used for MXFP4 K).
template <int BaseOff, bool Ordered = false> struct XE_SLM_LOAD_BLOCK_X2 {
  template <typename Vec8Grf>
  CUTE_DEVICE static void copy(uint32_t src_addr, Vec8Grf &d0, Vec8Grf &d1) {
    static_assert(sizeof(Vec8Grf) == 32, "per-lane size of 8 GRFs is 32 B");
#if defined(__SYCL_DEVICE_ONLY__)
#define CUTE_XE_SLM_LOAD_512X2_BODY(CLOBBER)                                   \
  if constexpr (BaseOff == 0) {                                                \
    asm volatile("lsc_load.slm (M1_NM, 1) %0:d64x64t flat[%2]:a32\n"           \
                 "lsc_load.slm (M1_NM, 1) %1:d64x64t flat[%2+512]:a32\n"       \
                 : "=rw"(d0), "=rw"(d1)                                        \
                 : "rw"(src_addr)CLOBBER);                                     \
  } else {                                                                     \
    asm volatile("lsc_load.slm (M1_NM, 1) %0:d64x64t flat[%2+%3]:a32\n"        \
                 "lsc_load.slm (M1_NM, 1) %1:d64x64t flat[%2+%4]:a32\n"        \
                 : "=rw"(d0), "=rw"(d1)                                        \
                 : "rw"(src_addr), "P"(BaseOff + 0),                           \
                   "P"(BaseOff + 512) CLOBBER);                                \
  }
    if constexpr (Ordered) {
      CUTE_XE_SLM_LOAD_512X2_BODY( : "memory")
    } else {
      CUTE_XE_SLM_LOAD_512X2_BODY()
    }
#undef CUTE_XE_SLM_LOAD_512X2_BODY
#else
    (void)src_addr;
    d0 = d1 = Vec8Grf{};
#endif
  }
};

// Fused 4x512 B uniform SLM load sharing one address GRF. Ordered=true adds a
// "memory" clobber to preserve prefetch/MMA pipeline interleaving.
template <int BaseOff, bool Ordered = false> struct XE_SLM_LOAD_BLOCK_X4 {
  template <typename Vec8Grf>
  CUTE_DEVICE static void copy(uint32_t src_addr, Vec8Grf &d0, Vec8Grf &d1,
                               Vec8Grf &d2, Vec8Grf &d3) {
    static_assert(sizeof(Vec8Grf) == 32, "per-lane size of 8 GRFs is 32 B");
#if defined(__SYCL_DEVICE_ONLY__)
#define CUTE_XE_SLM_LOAD_512X4_BODY(CLOBBER)                                   \
  if constexpr (BaseOff == 0) {                                                \
    asm volatile("lsc_load.slm (M1_NM, 1) %0:d64x64t flat[%4]:a32\n"           \
                 "lsc_load.slm (M1_NM, 1) %1:d64x64t flat[%4+512]:a32\n"       \
                 "lsc_load.slm (M1_NM, 1) %2:d64x64t flat[%4+1024]:a32\n"      \
                 "lsc_load.slm (M1_NM, 1) %3:d64x64t flat[%4+1536]:a32\n"      \
                 : "=rw"(d0), "=rw"(d1), "=rw"(d2), "=rw"(d3)                  \
                 : "rw"(src_addr)CLOBBER);                                     \
  } else {                                                                     \
    asm volatile("lsc_load.slm (M1_NM, 1) %0:d64x64t flat[%4+%5]:a32\n"        \
                 "lsc_load.slm (M1_NM, 1) %1:d64x64t flat[%4+%6]:a32\n"        \
                 "lsc_load.slm (M1_NM, 1) %2:d64x64t flat[%4+%7]:a32\n"        \
                 "lsc_load.slm (M1_NM, 1) %3:d64x64t flat[%4+%8]:a32\n"        \
                 : "=rw"(d0), "=rw"(d1), "=rw"(d2), "=rw"(d3)                  \
                 : "rw"(src_addr), "P"(BaseOff + 0), "P"(BaseOff + 512),       \
                   "P"(BaseOff + 1024), "P"(BaseOff + 1536) CLOBBER);          \
  }
    if constexpr (Ordered) {
      CUTE_XE_SLM_LOAD_512X4_BODY( : "memory")
    } else {
      CUTE_XE_SLM_LOAD_512X4_BODY()
    }
#undef CUTE_XE_SLM_LOAD_512X4_BODY
#else
    (void)src_addr;
    d0 = d1 = d2 = d3 = Vec8Grf{};
#endif
  }
};

struct XE_SLM_STORE_BLOCK_X4_FENCE {
  template <typename Vec8Grf>
  CUTE_DEVICE static void copy(const Vec8Grf &s0, const Vec8Grf &s1,
                               const Vec8Grf &s2, const Vec8Grf &s3,
                               uint32_t dst_addr) {
    static_assert(sizeof(Vec8Grf) == 32, "per-lane size of 8 GRFs is 32 B");
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("lsc_store.slm (M1_NM, 1) flat[%4]:a32      %0:d64x64t\n"
                 "lsc_store.slm (M1_NM, 1) flat[%4+512]:a32  %1:d64x64t\n"
                 "lsc_store.slm (M1_NM, 1) flat[%4+1024]:a32 %2:d64x64t\n"
                 "lsc_store.slm (M1_NM, 1) flat[%4+1536]:a32 %3:d64x64t\n"
                 "lsc_fence.slm.none.group\n"
                 :
                 : "rw"(s0), "rw"(s1), "rw"(s2), "rw"(s3), "rw"(dst_addr)
                 : "memory");
#else
    (void)s0;
    (void)s1;
    (void)s2;
    (void)s3;
    (void)dst_addr;
#endif
  }
};

// Immediate-offset 32 B/lane scattered SLM store. For ImmOff == 0, delegates
// directly to native cute::XE_1D_STSM (upstream candidate: add `int ImmOff = 0`
// template parameter to cute::XE_1D_STSM).
template <int BytesPerLane, int ImmOff = 0> struct XE_SLM_STORE_SCATTERED {
  template <typename Vec8Grf>
  CUTE_DEVICE static void copy(const Vec8Grf &src, uint32_t lane_dst_addr) {
    static_assert(BytesPerLane == 32 && sizeof(Vec8Grf) == 32,
                  "Supported scattered SLM width is 32 B (8 GRFs)");
#if defined(__SYCL_DEVICE_ONLY__)
    if constexpr (ImmOff == 0) {
      auto &dst_ref = *reinterpret_cast<
          typename sycl::decorated_local_ptr<Vec8Grf>::pointer>(
          uintptr_t(lane_dst_addr));
      cute::XE_1D_STSM<Vec8Grf, Vec8Grf>::copy(src, dst_ref);
    } else {
      asm volatile("lsc_store.slm (M1_NM, 16) flat[%1+%2]:a32 %0:d32x8\n"
                   :
                   : "rw"(src), "rw"(lane_dst_addr), "P"(ImmOff)
                   : "memory");
    }
#else
    (void)src;
    (void)lane_dst_addr;
#endif
  }
};

// -----------------------------------------------------------------------------
// 3. Uniform Subgroup 1D Global Block Copy Atoms (with SYCL-TLA cache policies)
// -----------------------------------------------------------------------------
// Uses native cute::XE_STORE for 64 B (1 dword/lane) and uniform subgroup block
// messages (M1_NM, 1) for 128/256/512 B striped transfers.
template <int Bytes, bool BypassL2 = false> struct XE_GMEM_STORE_BLOCK {
  static constexpr cute::XeStoreCachePolicy kPolicy =
      BypassL2 ? cute::XeStoreCachePolicy::kUC_UC_UC
               : cute::XeStoreCachePolicy::kUC_WB_UC;

  template <typename Vec>
  CUTE_DEVICE static void copy(const Vec &src, uint64_t dst_addr) {
    static_assert(Bytes == 64 || Bytes == 128 || Bytes == 256 || Bytes == 512,
                  "XE_GMEM_STORE_BLOCK supports 64, 128, 256, and 512 B");
#if defined(__SYCL_DEVICE_ONLY__)
#define CUTE_XE_GMEM_STORE_BLOCK_DISPATCH(DESC)                                \
  if constexpr (BypassL2) {                                                    \
    asm volatile("lsc_store.ugm.uc.uc.uc (M1_NM, 1) flat[%1]:a64 %0:" DESC     \
                 "\n"                                                          \
                 :                                                             \
                 : "rw"(src), "rw"(dst_addr)                                   \
                 : "memory");                                                  \
  } else {                                                                     \
    asm volatile("lsc_store.ugm.uc.wb.uc (M1_NM, 1) flat[%1]:a64 %0:" DESC     \
                 "\n"                                                          \
                 :                                                             \
                 : "rw"(src), "rw"(dst_addr)                                   \
                 : "memory");                                                  \
  }
    if constexpr (Bytes == 64) {
      static_assert(sizeof(Vec) == 4);
      CUTE_XE_GMEM_STORE_BLOCK_DISPATCH("d32x16t")
    } else if constexpr (Bytes == 128) {
      static_assert(sizeof(Vec) == 8);
      CUTE_XE_GMEM_STORE_BLOCK_DISPATCH("d32x32t")
    } else if constexpr (Bytes == 256) {
      static_assert(sizeof(Vec) == 16);
      CUTE_XE_GMEM_STORE_BLOCK_DISPATCH("d64x32t")
    } else {
      static_assert(sizeof(Vec) == 32);
      CUTE_XE_GMEM_STORE_BLOCK_DISPATCH("d64x64t")
    }
#undef CUTE_XE_GMEM_STORE_BLOCK_DISPATCH
#else
    (void)src;
    (void)dst_addr;
#endif
  }

  template <typename Vec, class Engine, class Layout>
  CUTE_DEVICE static void copy(const Vec &src,
                               const cute::Tensor<Engine, Layout> &gmem_t) {
    if constexpr (Bytes == 64) {
      static_assert(sizeof(Vec) == 4);
      auto sg =
          sycl::ext::oneapi::this_work_item::get_nd_item<1>().get_sub_group();
      cute::XE_STORE<Vec, Vec, kPolicy>::copy(
          src, gmem_t(int(sg.get_local_linear_id())));
    } else {
      copy(src, gmem_addr(gmem_t));
    }
  }
};

// Uses native cute::XE_LOAD for typed 64 B tensor loads and uniform subgroup
// block loads for 32 B (.ca.ca.ca metadata), 64 B (.ca.ca.uc), and 128 B
// (.ca.ca.uc striped).
template <int Bytes> struct XE_GMEM_LOAD_BLOCK {
  template <typename Vec>
  CUTE_DEVICE static void copy(uint64_t src_addr, Vec &dst) {
    if constexpr (Bytes == 32) {
      static_assert(sizeof(Vec) == 4);
#if defined(__SYCL_DEVICE_ONLY__)
      asm volatile("{\n"
                   ".decl ADDR v_type=G type=UQ num_elts=1 align=GRF\n"
                   "mov (M1_NM, 1) ADDR(0,0)<1> %1(0,0)<0;1,0>\n"
                   "lsc_load.ugm.ca.ca.ca (M1_NM, 1) %0:d32x8t flat[ADDR]:a64\n"
                   "}\n"
                   : "=rw"(dst)
                   : "rw.u"(src_addr));
#else
      (void)src_addr;
      dst = Vec{};
#endif
    } else if constexpr (Bytes == 64) {
      static_assert(sizeof(Vec) == 4);
#if defined(__SYCL_DEVICE_ONLY__)
      asm volatile("lsc_load.ugm.ca.ca.uc (M1_NM, 1) %0:d32x16t flat[%1]:a64\n"
                   : "=rw"(dst)
                   : "rw"(src_addr));
#else
      (void)src_addr;
      dst = Vec{};
#endif
    } else {
      static_assert(Bytes == 128 && sizeof(Vec) == 8,
                    "XE_GMEM_LOAD_BLOCK supports 32, 64, and 128 B");
#if defined(__SYCL_DEVICE_ONLY__)
      asm volatile("lsc_load.ugm.ca.ca.uc (M1_NM, 1) %0:d32x32t flat[%1]:a64\n"
                   : "=rw"(dst)
                   : "rw"(src_addr));
#else
      (void)src_addr;
      dst = Vec{};
#endif
    }
  }

  template <class Engine, class Layout, typename Vec>
  CUTE_DEVICE static void copy(const cute::Tensor<Engine, Layout> &gmem_t,
                               Vec &dst) {
    if constexpr (Bytes == 64) {
      static_assert(sizeof(Vec) == 4);
      auto sg =
          sycl::ext::oneapi::this_work_item::get_nd_item<1>().get_sub_group();
      const int lane = int(sg.get_local_linear_id());
      cute::XE_LOAD<Vec, Vec, cute::XeLoadCachePolicy::kCA_CA_UC>::copy(
          gmem_t(lane), dst);
    } else {
      copy(gmem_addr(gmem_t), dst);
    }
  }
};

// 32 B L1/L2/L3-cached uniform block load with in-place +StrideBytes pointer
// increment in one GRF.
template <int StrideBytes = 128> struct XE_GMEM_LOAD_BLOCK32_INC {
  CUTE_DEVICE static void copy(uint64_t &ptr_grf, uint32_t &dst) {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("{\n"
                 ".decl IPTR v_type=G type=UQ num_elts=16 alias=<%1,0>\n"
                 "lsc_load.ugm.ca.ca.ca (M1_NM, 1) %0:d32x8t flat[%1]:a64\n"
                 "add (M1_NM, 1) IPTR(0,0)<1> IPTR(0,0)<0;1,0> %2:uw\n"
                 "}\n"
                 : "=rw"(dst), "+rw"(ptr_grf)
                 : "P"(StrideBytes));
#else
    ptr_grf += uint64_t(StrideBytes);
    dst = 0u;
#endif
  }
};

// Uniform-base + lane-indexed offset 128 B block global load (d32x32t,
// hardware-default cache hint) for BF16 RoPE tails (64 BF16 = 128 B/row).
template <int LaneIdx> struct XE_GMEM_LOAD_BLOCK128_LANE {
  template <typename Off, typename Vec2Grf>
  CUTE_DEVICE static void copy(const void *base, Off lane_off, Vec2Grf &dst) {
    static_assert(sizeof(Vec2Grf) == 8, "128 B block writes 2 GRFs (u32x2)");
    static_assert(sizeof(Off) == 4 || sizeof(Off) == 8);
#if defined(__SYCL_DEVICE_ONLY__)
#define CUTE_XE_LOAD128_LANE(TYPE)                                             \
  asm volatile("{\n"                                                           \
               ".decl ROW_ADDR v_type=G type=uq num_elts=1 align=wordx32\n"    \
               ".decl ROW_OFF v_type=G type=" TYPE                             \
               " num_elts=1 alias=<%2,%3>\n"                                   \
               ".decl DST128 v_type=G type=ud num_elts=32 alias=<%0,0>\n"      \
               "add (M1_NM, 1) ROW_ADDR(0,0)<1> %1(0,0)<0;1,0> "               \
               "ROW_OFF(0,0)<0;1,0>\n"                                         \
               "lsc_load.ugm (M1_NM, 1) DST128:d32x32t flat[ROW_ADDR]:a64\n"   \
               "}\n"                                                           \
               : "=rw"(dst)                                                    \
               : "rw.u"(reinterpret_cast<uint64_t>(base)), "rw"(lane_off),     \
                 "P"(LaneIdx * int(sizeof(Off))))
    if constexpr (sizeof(Off) == 4) {
      CUTE_XE_LOAD128_LANE("ud");
    } else {
      CUTE_XE_LOAD128_LANE("uq");
    }
#undef CUTE_XE_LOAD128_LANE
#else
    (void)base;
    (void)lane_off;
    dst = Vec2Grf{};
#endif
  }
};

// Uniform-base + lane-indexed offset 256 B block global load (d32x64t,
// hardware-default cache hint) for MXFP4 packed rows. Accepts either a 4-GRF
// (u32x4) or 8-GRF (u32x8, low 4 GRFs populated) destination register vector.
template <int LaneIdx> struct XE_GMEM_LOAD_BLOCK256_LANE {
  template <typename Off, typename VecGrf>
  CUTE_DEVICE static void copy(const void *base, Off lane_off, VecGrf &dst) {
    static_assert(
        sizeof(VecGrf) == 16 || sizeof(VecGrf) == 32,
        "256 B block writes 4 GRFs (into u32x4 or low half of u32x8)");
    static_assert(sizeof(Off) == 4 || sizeof(Off) == 8);
#if defined(__SYCL_DEVICE_ONLY__)
#define CUTE_XE_LOAD256_LANE(TYPE)                                             \
  asm volatile("{\n"                                                           \
               ".decl ROW_ADDR v_type=G type=uq num_elts=1 align=wordx32\n"    \
               ".decl ROW_OFF v_type=G type=" TYPE                             \
               " num_elts=1 alias=<%2,%3>\n"                                   \
               ".decl DST256 v_type=G type=ud num_elts=64 alias=<%0,0>\n"      \
               "add (M1_NM, 1) ROW_ADDR(0,0)<1> %1(0,0)<0;1,0> "               \
               "ROW_OFF(0,0)<0;1,0>\n"                                         \
               "lsc_load.ugm (M1_NM, 1) DST256:d32x64t flat[ROW_ADDR]:a64\n"   \
               "}\n"                                                           \
               : "=rw"(dst)                                                    \
               : "rw.u"(reinterpret_cast<uint64_t>(base)), "rw"(lane_off),     \
                 "P"(LaneIdx * int(sizeof(Off))))
    if constexpr (sizeof(Off) == 4) {
      CUTE_XE_LOAD256_LANE("ud");
    } else {
      CUTE_XE_LOAD256_LANE("uq");
    }
#undef CUTE_XE_LOAD256_LANE
#else
    (void)base;
    (void)lane_off;
    dst = VecGrf{};
#endif
  }
};

// Uniform-base + lane-indexed offset 512 B block global load (d64x64t).
// BypassL2=false uses the hardware-default L1C/L2C policy; BypassL2=true uses
// L1C_L2UC_L3UC (.ca.uc.uc) for streaming KV reads exceeding LLC so they avoid
// dirty-L2 eviction writebacks without losing L1 bandwidth. Reads the scalar
// offset held in sub-group lane LaneIdx of `lane_off` (32-bit or 64-bit)
// without an extra cross-lane shuffle, and loads 512 B from base +
// offset[LaneIdx].
template <int LaneIdx, bool BypassL2 = false>
struct XE_GMEM_LOAD_BLOCK512_LANE {
  template <typename Off, typename Vec8Grf>
  CUTE_DEVICE static void copy(const void *base, Off lane_off, Vec8Grf &dst) {
    static_assert(sizeof(Vec8Grf) == 32, "512 B block = 32 B/lane (8 GRFs)");
    static_assert(sizeof(Off) == 4 || sizeof(Off) == 8);
#if defined(__SYCL_DEVICE_ONLY__)
#define CUTE_XE_LOAD512_LANE(TYPE, CACHE)                                      \
  asm volatile(                                                                \
      "{\n"                                                                    \
      ".decl ROW_ADDR v_type=G type=uq num_elts=1 align=wordx32\n"             \
      ".decl ROW_OFF v_type=G type=" TYPE " num_elts=1 alias=<%2,%3>\n"        \
      "add (M1_NM, 1) ROW_ADDR(0,0)<1> %1(0,0)<0;1,0> "                        \
      "ROW_OFF(0,0)<0;1,0>\n"                                                  \
      "lsc_load.ugm" CACHE " (M1_NM, 1) %0:d64x64t flat[ROW_ADDR]:a64\n"       \
      "}\n"                                                                    \
      : "=rw"(dst)                                                             \
      : "rw.u"(reinterpret_cast<uint64_t>(base)), "rw"(lane_off),              \
        "P"(LaneIdx * int(sizeof(Off))))
    if constexpr (sizeof(Off) == 4) {
      if constexpr (BypassL2) {
        CUTE_XE_LOAD512_LANE("ud", ".ca.uc.uc");
      } else {
        CUTE_XE_LOAD512_LANE("ud", "");
      }
    } else {
      if constexpr (BypassL2) {
        CUTE_XE_LOAD512_LANE("uq", ".ca.uc.uc");
      } else {
        CUTE_XE_LOAD512_LANE("uq", "");
      }
    }
#undef CUTE_XE_LOAD512_LANE
#else
    (void)base;
    (void)lane_off;
    dst = Vec8Grf{};
#endif
  }
};

// Contiguous 512 B block prefetch into L1/L2 (d64x64t to %null).
template <int NumBlocks> struct XE_GMEM_PREFETCH_BLOCK512 {
  static_assert(NumBlocks == 1 || NumBlocks == 32 || NumBlocks == 36,
                "Prefetch one KV block or a 16/18 KiB Q tile");

  CUTE_DEVICE static void copy(uint64_t addr) {
#if defined(__SYCL_DEVICE_ONLY__)
#define CUTE_XE_PF512(imm)                                                     \
  "lsc_load.ugm (M1_NM, 1) %%null:d64x64t flat[ADDR+" #imm "]:a64\n"
    if constexpr (NumBlocks == 1) {
      asm volatile("{\n"
                   ".decl ADDR v_type=G type=uq num_elts=1 align=wordx32\n"
                   "mov (M1_NM, 1) ADDR(0,0)<1> %0(0,0)<0;1,0>\n" CUTE_XE_PF512(
                       0x0) "}\n"
                   :
                   : "rw.u"(addr));
    } else if constexpr (NumBlocks == 32) {
      asm volatile(
          "{\n"
          ".decl ADDR v_type=G type=uq num_elts=1 align=wordx32\n"
          "mov (M1_NM, 1) ADDR(0,0)<1> %0(0,0)<0;1,0>\n" CUTE_XE_PF512(
              0x0) CUTE_XE_PF512(0x200) CUTE_XE_PF512(0x400)
              CUTE_XE_PF512(0x600) CUTE_XE_PF512(0x800) CUTE_XE_PF512(
                  0xA00) CUTE_XE_PF512(0xC00) CUTE_XE_PF512(0xE00)
                  CUTE_XE_PF512(0x1000) CUTE_XE_PF512(0x1200) CUTE_XE_PF512(
                      0x1400) CUTE_XE_PF512(0x1600) CUTE_XE_PF512(0x1800)
                      CUTE_XE_PF512(0x1A00) CUTE_XE_PF512(0x1C00) CUTE_XE_PF512(
                          0x1E00) CUTE_XE_PF512(0x2000) CUTE_XE_PF512(0x2200)
                          CUTE_XE_PF512(0x2400) CUTE_XE_PF512(0x2600)
                              CUTE_XE_PF512(0x2800) CUTE_XE_PF512(0x2A00)
                                  CUTE_XE_PF512(0x2C00) CUTE_XE_PF512(0x2E00)
                                      CUTE_XE_PF512(0x3000) CUTE_XE_PF512(
                                          0x3200) CUTE_XE_PF512(0x3400)
                                          CUTE_XE_PF512(0x3600) CUTE_XE_PF512(
                                              0x3800) CUTE_XE_PF512(0x3A00)
                                              CUTE_XE_PF512(0x3C00)
                                                  CUTE_XE_PF512(0x3E00) "}\n"
          :
          : "rw.u"(addr));
    } else {
      asm volatile(
          "{\n"
          ".decl ADDR v_type=G type=uq num_elts=1 align=wordx32\n"
          "mov (M1_NM, 1) ADDR(0,0)<1> %0(0,0)<0;1,0>\n" CUTE_XE_PF512(
              0x0) CUTE_XE_PF512(0x200) CUTE_XE_PF512(0x400)
              CUTE_XE_PF512(0x600) CUTE_XE_PF512(0x800) CUTE_XE_PF512(
                  0xA00) CUTE_XE_PF512(0xC00) CUTE_XE_PF512(0xE00)
                  CUTE_XE_PF512(0x1000) CUTE_XE_PF512(0x1200) CUTE_XE_PF512(
                      0x1400) CUTE_XE_PF512(0x1600) CUTE_XE_PF512(0x1800)
                      CUTE_XE_PF512(0x1A00) CUTE_XE_PF512(0x1C00) CUTE_XE_PF512(
                          0x1E00) CUTE_XE_PF512(0x2000) CUTE_XE_PF512(0x2200)
                          CUTE_XE_PF512(0x2400) CUTE_XE_PF512(0x2600)
                              CUTE_XE_PF512(0x2800) CUTE_XE_PF512(0x2A00)
                                  CUTE_XE_PF512(0x2C00) CUTE_XE_PF512(
                                      0x2E00) CUTE_XE_PF512(0x3000)
                                      CUTE_XE_PF512(0x3200) CUTE_XE_PF512(
                                          0x3400) CUTE_XE_PF512(0x3600)
                                          CUTE_XE_PF512(0x3800) CUTE_XE_PF512(
                                              0x3A00) CUTE_XE_PF512(0x3C00)
                                              CUTE_XE_PF512(0x3E00)
                                                  CUTE_XE_PF512(0x4000)
                                                      CUTE_XE_PF512(0x4200)
                                                          CUTE_XE_PF512(0x4400)
                                                              CUTE_XE_PF512(
                                                                  0x4600) "}\n"
          :
          : "rw.u"(addr));
    }
#undef CUTE_XE_PF512
#else
    (void)addr;
#endif
  }
};

// Overlapped 4-way 2 KiB (4 x 512 B) FP32 SLM tile load-and-reduce:
// s[0..3] = slm[a0] + slm[a1] + slm[a2] + slm[a3] using SIMD32 FP32 adds
// interleaved with d2/d3 SLM loads.
struct XE_SLM_REDUCE_ADD4_F32x128 {
  template <typename Float8Vec>
  CUTE_DEVICE static void copy(uint32_t a0, uint32_t a1, uint32_t a2,
                               uint32_t a3, Float8Vec &s0, Float8Vec &s1,
                               Float8Vec &s2, Float8Vec &s3) {
    static_assert(sizeof(Float8Vec) == 32);
#if defined(__SYCL_DEVICE_ONLY__)
    // clang-format off
#define CUTE_XE_ADD32(D, B)                                                    \
  "add (M1_NM, 32) " #D "(0,0)<1> " #D "(0,0)<1;1,0> " #B "(0,0)<1;1,0>\n"     \
  "add (M1_NM, 32) " #D "(2,0)<1> " #D "(2,0)<1;1,0> " #B "(2,0)<1;1,0>\n"     \
  "add (M1_NM, 32) " #D "(4,0)<1> " #D "(4,0)<1;1,0> " #B "(4,0)<1;1,0>\n"     \
  "add (M1_NM, 32) " #D "(6,0)<1> " #D "(6,0)<1;1,0> " #B "(6,0)<1;1,0>\n"
    asm volatile(
        "{\n"
        ".decl S0  v_type=G type=F num_elts=128 alias=<%0,0>\n"
        ".decl S1  v_type=G type=F num_elts=128 alias=<%1,0>\n"
        ".decl S2  v_type=G type=F num_elts=128 alias=<%2,0>\n"
        ".decl S3  v_type=G type=F num_elts=128 alias=<%3,0>\n"
        ".decl RT0 v_type=G type=F num_elts=128 align=GRF\n"
        ".decl RT1 v_type=G type=F num_elts=128 align=GRF\n"
        ".decl RT2 v_type=G type=F num_elts=128 align=GRF\n"
        ".decl RT3 v_type=G type=F num_elts=128 align=GRF\n"
        ".decl RU0 v_type=G type=F num_elts=128 align=GRF\n"
        ".decl RU1 v_type=G type=F num_elts=128 align=GRF\n"
        ".decl RU2 v_type=G type=F num_elts=128 align=GRF\n"
        ".decl RU3 v_type=G type=F num_elts=128 align=GRF\n"
        "lsc_load.slm (M1_NM, 1) S0:d64x64t flat[%4]:a32\n"
        "lsc_load.slm (M1_NM, 1) S1:d64x64t flat[%4+512]:a32\n"
        "lsc_load.slm (M1_NM, 1) S2:d64x64t flat[%4+1024]:a32\n"
        "lsc_load.slm (M1_NM, 1) S3:d64x64t flat[%4+1536]:a32\n"
        "lsc_load.slm (M1_NM, 1) RT0:d64x64t flat[%5]:a32\n"
        "lsc_load.slm (M1_NM, 1) RT1:d64x64t flat[%5+512]:a32\n"
        "lsc_load.slm (M1_NM, 1) RT2:d64x64t flat[%5+1024]:a32\n"
        "lsc_load.slm (M1_NM, 1) RT3:d64x64t flat[%5+1536]:a32\n"
        "lsc_load.slm (M1_NM, 1) RU0:d64x64t flat[%6]:a32\n"
        CUTE_XE_ADD32(S0, RT0)
        "lsc_load.slm (M1_NM, 1) RU1:d64x64t flat[%6+512]:a32\n"
        CUTE_XE_ADD32(S1, RT1)
        "lsc_load.slm (M1_NM, 1) RU2:d64x64t flat[%6+1024]:a32\n"
        CUTE_XE_ADD32(S2, RT2)
        "lsc_load.slm (M1_NM, 1) RU3:d64x64t flat[%6+1536]:a32\n"
        CUTE_XE_ADD32(S3, RT3)
        "lsc_load.slm (M1_NM, 1) RT0:d64x64t flat[%7]:a32\n"
        CUTE_XE_ADD32(S0, RU0)
        "lsc_load.slm (M1_NM, 1) RT1:d64x64t flat[%7+512]:a32\n"
        CUTE_XE_ADD32(S1, RU1)
        "lsc_load.slm (M1_NM, 1) RT2:d64x64t flat[%7+1024]:a32\n"
        CUTE_XE_ADD32(S2, RU2)
        "lsc_load.slm (M1_NM, 1) RT3:d64x64t flat[%7+1536]:a32\n"
        CUTE_XE_ADD32(S3, RU3)
        CUTE_XE_ADD32(S0, RT0)
        CUTE_XE_ADD32(S1, RT1)
        CUTE_XE_ADD32(S2, RT2)
        CUTE_XE_ADD32(S3, RT3)
        "}\n"
        : "=rw"(s0), "=rw"(s1), "=rw"(s2), "=rw"(s3)
        : "rw"(a0), "rw"(a1), "rw"(a2), "rw"(a3)
        : "memory");
#undef CUTE_XE_ADD32
    // clang-format on
#else
    (void)a0;
    (void)a1;
    (void)a2;
    (void)a3;
    s0 = s1 = s2 = s3 = Float8Vec{};
#endif
  }
};

// Fused 8x512 B strided uniform SLM load sharing one base address GRF
// (4 pairs at stride RowStride, each pair at +0 and +512 B).
template <int RowStride> struct XE_SLM_LOAD_BLOCK_STRIDED_X8 {
  template <typename Vec8Grf>
  CUTE_DEVICE static void copy(uint32_t base, Vec8Grf &lo0, Vec8Grf &hi0,
                               Vec8Grf &lo1, Vec8Grf &hi1, Vec8Grf &lo2,
                               Vec8Grf &hi2, Vec8Grf &lo3, Vec8Grf &hi3) {
    static_assert(sizeof(Vec8Grf) == 32, "per-lane size of 8 GRFs is 32 B");
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("lsc_load.slm (M1_NM, 1) %0:d64x64t flat[%8]:a32\n"
                 "lsc_load.slm (M1_NM, 1) %1:d64x64t flat[%8+512]:a32\n"
                 "lsc_load.slm (M1_NM, 1) %2:d64x64t flat[%8+%9]:a32\n"
                 "lsc_load.slm (M1_NM, 1) %3:d64x64t flat[%8+%10]:a32\n"
                 "lsc_load.slm (M1_NM, 1) %4:d64x64t flat[%8+%11]:a32\n"
                 "lsc_load.slm (M1_NM, 1) %5:d64x64t flat[%8+%12]:a32\n"
                 "lsc_load.slm (M1_NM, 1) %6:d64x64t flat[%8+%13]:a32\n"
                 "lsc_load.slm (M1_NM, 1) %7:d64x64t flat[%8+%14]:a32\n"
                 : "=rw"(lo0), "=rw"(hi0), "=rw"(lo1), "=rw"(hi1), "=rw"(lo2),
                   "=rw"(hi2), "=rw"(lo3), "=rw"(hi3)
                 : "rw"(base), "P"(RowStride + 0), "P"(RowStride + 512),
                   "P"(2 * RowStride + 0), "P"(2 * RowStride + 512),
                   "P"(3 * RowStride + 0), "P"(3 * RowStride + 512));
#else
    (void)base;
    lo0 = hi0 = lo1 = hi1 = lo2 = hi2 = lo3 = hi3 = Vec8Grf{};
#endif
  }
};

// Fused 2x scattered d32x8 SLM load sharing one address GRF, with return-touch
// dependency drain so a subsequent barrier signal waits for both loads.
struct XE_SLM_LOAD_SCATTERED_X2_SYNC {
  template <typename Vec8Grf>
  CUTE_DEVICE static void copy(uint32_t lane_addr, Vec8Grf &v0, Vec8Grf &v1) {
    static_assert(sizeof(Vec8Grf) == 32, "per-lane size of 8 GRFs is 32 B");
#if defined(__SYCL_DEVICE_ONLY__)
    uint32_t sync_sink = 0u;
    asm volatile("{\n"
                 ".decl VR0 v_type=G type=UD num_elts=128 alias=<%0,0>\n"
                 ".decl VR1 v_type=G type=UD num_elts=128 alias=<%1,0>\n"
                 ".decl SNK v_type=G type=UD num_elts=16  alias=<%2,0>\n"
                 "lsc_load.slm (M1_NM, 16) %0:d32x8 flat[%3]:a32\n"
                 "lsc_load.slm (M1_NM, 16) %1:d32x8 flat[%3+512]:a32\n"
                 "or (M1_NM, 1) SNK(0,0)<1> VR0(0,0)<0;1,0> VR1(0,0)<0;1,0>\n"
                 "}\n"
                 : "=rw"(v0), "=rw"(v1), "=rw"(sync_sink)
                 : "rw"(lane_addr)
                 : "memory");
    (void)sync_sink;
#else
    (void)lane_addr;
    v0 = v1 = Vec8Grf{};
#endif
  }
};

// Fused 4x scattered d32x8 SLM load sharing one address GRF, with return-touch
// dependency drain so a subsequent barrier signal waits for all 4 loads.
struct XE_SLM_LOAD_SCATTERED_X4_SYNC {
  template <typename Vec8Grf>
  CUTE_DEVICE static void copy(uint32_t lane_addr, Vec8Grf &v0, Vec8Grf &v1,
                               Vec8Grf &v2, Vec8Grf &v3) {
    static_assert(sizeof(Vec8Grf) == 32, "per-lane size of 8 GRFs is 32 B");
#if defined(__SYCL_DEVICE_ONLY__)
    uint32_t sync_sink = 0u;
    asm volatile("{\n"
                 ".decl VR0 v_type=G type=UD num_elts=128 alias=<%0,0>\n"
                 ".decl VR1 v_type=G type=UD num_elts=128 alias=<%1,0>\n"
                 ".decl VR2 v_type=G type=UD num_elts=128 alias=<%2,0>\n"
                 ".decl VR3 v_type=G type=UD num_elts=128 alias=<%3,0>\n"
                 ".decl SNK v_type=G type=UD num_elts=16  alias=<%4,0>\n"
                 "lsc_load.slm (M1_NM, 16) %0:d32x8 flat[%5]:a32\n"
                 "lsc_load.slm (M1_NM, 16) %1:d32x8 flat[%5+512]:a32\n"
                 "lsc_load.slm (M1_NM, 16) %2:d32x8 flat[%5+1024]:a32\n"
                 "lsc_load.slm (M1_NM, 16) %3:d32x8 flat[%5+1536]:a32\n"
                 "or (M1_NM, 1) SNK(0,0)<1> VR0(0,0)<0;1,0> VR1(0,0)<0;1,0>\n"
                 "or (M1_NM, 1) SNK(0,0)<1> SNK(0,0)<0;1,0> VR2(0,0)<0;1,0>\n"
                 "or (M1_NM, 1) SNK(0,0)<1> SNK(0,0)<0;1,0> VR3(0,0)<0;1,0>\n"
                 "}\n"
                 : "=rw"(v0), "=rw"(v1), "=rw"(v2), "=rw"(v3), "=rw"(sync_sink)
                 : "rw"(lane_addr)
                 : "memory");
    (void)sync_sink;
#else
    (void)lane_addr;
    v0 = v1 = v2 = v3 = Vec8Grf{};
#endif
  }
};

// Fused 8x scattered d32x8 SLM load sharing one address GRF, with return-touch
// dependency drain.
struct XE_SLM_LOAD_SCATTERED_X8_SYNC {
  template <typename Vec8Grf>
  CUTE_DEVICE static void copy(uint32_t lane_addr, Vec8Grf &v0, Vec8Grf &v1,
                               Vec8Grf &v2, Vec8Grf &v3, Vec8Grf &v4,
                               Vec8Grf &v5, Vec8Grf &v6, Vec8Grf &v7) {
    static_assert(sizeof(Vec8Grf) == 32, "per-lane size of 8 GRFs is 32 B");
#if defined(__SYCL_DEVICE_ONLY__)
    uint32_t sync_sink = 0u;
    asm volatile("{\n"
                 ".decl VR0 v_type=G type=UD num_elts=128 alias=<%0,0>\n"
                 ".decl VR1 v_type=G type=UD num_elts=128 alias=<%1,0>\n"
                 ".decl VR2 v_type=G type=UD num_elts=128 alias=<%2,0>\n"
                 ".decl VR3 v_type=G type=UD num_elts=128 alias=<%3,0>\n"
                 ".decl VR4 v_type=G type=UD num_elts=128 alias=<%4,0>\n"
                 ".decl VR5 v_type=G type=UD num_elts=128 alias=<%5,0>\n"
                 ".decl VR6 v_type=G type=UD num_elts=128 alias=<%6,0>\n"
                 ".decl VR7 v_type=G type=UD num_elts=128 alias=<%7,0>\n"
                 ".decl SNK v_type=G type=UD num_elts=16  alias=<%8,0>\n"
                 "lsc_load.slm (M1_NM, 16) %0:d32x8 flat[%9]:a32\n"
                 "lsc_load.slm (M1_NM, 16) %1:d32x8 flat[%9+512]:a32\n"
                 "lsc_load.slm (M1_NM, 16) %2:d32x8 flat[%9+1024]:a32\n"
                 "lsc_load.slm (M1_NM, 16) %3:d32x8 flat[%9+1536]:a32\n"
                 "lsc_load.slm (M1_NM, 16) %4:d32x8 flat[%9+2048]:a32\n"
                 "lsc_load.slm (M1_NM, 16) %5:d32x8 flat[%9+2560]:a32\n"
                 "lsc_load.slm (M1_NM, 16) %6:d32x8 flat[%9+3072]:a32\n"
                 "lsc_load.slm (M1_NM, 16) %7:d32x8 flat[%9+3584]:a32\n"
                 "or (M1_NM, 1) SNK(0,0)<1> VR0(0,0)<0;1,0> VR1(0,0)<0;1,0>\n"
                 "or (M1_NM, 1) SNK(0,0)<1> SNK(0,0)<0;1,0> VR2(0,0)<0;1,0>\n"
                 "or (M1_NM, 1) SNK(0,0)<1> SNK(0,0)<0;1,0> VR3(0,0)<0;1,0>\n"
                 "or (M1_NM, 1) SNK(0,0)<1> SNK(0,0)<0;1,0> VR4(0,0)<0;1,0>\n"
                 "or (M1_NM, 1) SNK(0,0)<1> SNK(0,0)<0;1,0> VR5(0,0)<0;1,0>\n"
                 "or (M1_NM, 1) SNK(0,0)<1> SNK(0,0)<0;1,0> VR6(0,0)<0;1,0>\n"
                 "or (M1_NM, 1) SNK(0,0)<1> SNK(0,0)<0;1,0> VR7(0,0)<0;1,0>\n"
                 "}\n"
                 : "=rw"(v0), "=rw"(v1), "=rw"(v2), "=rw"(v3), "=rw"(v4),
                   "=rw"(v5), "=rw"(v6), "=rw"(v7), "=rw"(sync_sink)
                 : "rw"(lane_addr)
                 : "memory");
    (void)sync_sink;
#else
    (void)lane_addr;
    v0 = v1 = v2 = v3 = v4 = v5 = v6 = v7 = Vec8Grf{};
#endif
  }
};

} // namespace cute_ext
} // namespace FLASH_NAMESPACE
