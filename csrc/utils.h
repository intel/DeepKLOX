/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include <memory>
#include <optional>
#include <string>

#include <ATen/ATen.h>
#include <c10/xpu/XPUFunctions.h>
#include <c10/xpu/XPUStream.h>

#include <sycl/sycl.hpp>
#include "cutlass/numeric_types.h"

#define CHECK_DEVICE(x) TORCH_CHECK((x).is_xpu(), #x " must be on XPU")

namespace syclex = sycl::ext::oneapi::experimental;

static inline syclex::architecture
get_device_architecture(at::DeviceIndex device_index = -1) {
  auto device_id =
      (device_index == -1) ? c10::xpu::current_device() : device_index;
  auto raw_device = c10::xpu::get_raw_device(device_id);
  return raw_device.get_info<syclex::info::device::architecture>();
}

static inline bool is_xe3p_arch(at::DeviceIndex device_index = -1) {
    auto arch = get_device_architecture(device_index);
    return arch == syclex::architecture::intel_gpu_cri ||
                 arch == syclex::architecture::intel_gpu_nvl_p;
}

// CRI SKU1 (PCI device id 0x674c). The one place a host launcher may ask for the SKU, and only to pick
// between kernels that all run on every Xe3P device.
static inline bool is_cri_sku1(const sycl::queue& queue) {
  const sycl::device dev = queue.get_device();
  return dev.has(sycl::aspect::ext_intel_device_id) &&
         dev.get_info<sycl::ext::intel::info::device::device_id>() == 0x674c;
}

static inline bool is_cri_variant1(const sycl::queue& queue) {
  return is_cri_sku1(queue);
}

// Number of Xe cores on the device a queue targets. 
static inline int query_sm_count(const sycl::queue& queue) {
  const sycl::device dev = queue.get_device();
  return static_cast<int>(
      dev.get_info<sycl::ext::intel::info::device::gpu_slices>() *
      dev.get_info<sycl::ext::intel::info::device::gpu_subslices_per_slice>());
}

#if defined(DEEPKLOX_ENABLED_MHA_HEAD_DIM_64)
inline constexpr bool kDeepKLOXMhaHeadDim64Enabled = true;
#else
inline constexpr bool kDeepKLOXMhaHeadDim64Enabled = false;
#endif

#if defined(DEEPKLOX_ENABLED_MHA_HEAD_DIM_72)
inline constexpr bool kDeepKLOXMhaHeadDim72Enabled = true;
#else
inline constexpr bool kDeepKLOXMhaHeadDim72Enabled = false;
#endif

#if defined(DEEPKLOX_ENABLED_MHA_HEAD_DIM_96)
inline constexpr bool kDeepKLOXMhaHeadDim96Enabled = true;
#else
inline constexpr bool kDeepKLOXMhaHeadDim96Enabled = false;
#endif

#if defined(DEEPKLOX_ENABLED_MHA_HEAD_DIM_128)
inline constexpr bool kDeepKLOXMhaHeadDim128Enabled = true;
#else
inline constexpr bool kDeepKLOXMhaHeadDim128Enabled = false;
#endif

#if defined(DEEPKLOX_ENABLED_MHA_HEAD_DIM_192)
inline constexpr bool kDeepKLOXMhaHeadDim192Enabled = true;
#else
inline constexpr bool kDeepKLOXMhaHeadDim192Enabled = false;
#endif

#if defined(DEEPKLOX_ENABLED_MHA_HEAD_DIM_256)
inline constexpr bool kDeepKLOXMhaHeadDim256Enabled = true;
#else
inline constexpr bool kDeepKLOXMhaHeadDim256Enabled = false;
#endif

#if defined(DEEPKLOX_ENABLED_MHA_HEAD_DIM_512)
inline constexpr bool kDeepKLOXMhaHeadDim512Enabled = true;
#else
inline constexpr bool kDeepKLOXMhaHeadDim512Enabled = false;
#endif

#if defined(DEEPKLOX_ENABLED_MHA_PAGE_SIZE_16)
inline constexpr bool kDeepKLOXMhaPageSize16Enabled = true;
#else
inline constexpr bool kDeepKLOXMhaPageSize16Enabled = false;
#endif

#if defined(DEEPKLOX_ENABLED_MHA_PAGE_SIZE_32)
inline constexpr bool kDeepKLOXMhaPageSize32Enabled = true;
#else
inline constexpr bool kDeepKLOXMhaPageSize32Enabled = false;
#endif

#if defined(DEEPKLOX_ENABLED_MHA_PAGE_SIZE_64)
inline constexpr bool kDeepKLOXMhaPageSize64Enabled = true;
#else
inline constexpr bool kDeepKLOXMhaPageSize64Enabled = false;
#endif

#if defined(DEEPKLOX_ENABLED_MHA_PAGE_SIZE_128)
inline constexpr bool kDeepKLOXMhaPageSize128Enabled = true;
#else
inline constexpr bool kDeepKLOXMhaPageSize128Enabled = false;
#endif

#if defined(DEEPKLOX_ENABLED_MHA_PAGE_SIZE_256)
inline constexpr bool kDeepKLOXMhaPageSize256Enabled = true;
#else
inline constexpr bool kDeepKLOXMhaPageSize256Enabled = false;
#endif

#if defined(DEEPKLOX_ENABLED_MHA_PAGE_SIZE_512)
inline constexpr bool kDeepKLOXMhaPageSize512Enabled = true;
#else
inline constexpr bool kDeepKLOXMhaPageSize512Enabled = false;
#endif

#if defined(DEEPKLOX_ENABLED_MHA_PAGE_SIZE_1024)
inline constexpr bool kDeepKLOXMhaPageSize1024Enabled = true;
#else
inline constexpr bool kDeepKLOXMhaPageSize1024Enabled = false;
#endif

#if defined(DEEPKLOX_ENABLED_MHA_VARLEN)
inline constexpr bool kDeepKLOXMhaVarlenEnabled = true;
#else
inline constexpr bool kDeepKLOXMhaVarlenEnabled = false;
#endif

#if defined(DEEPKLOX_ENABLED_MHA_NONVARLEN)
inline constexpr bool kDeepKLOXMhaNonVarlenEnabled = true;
#else
inline constexpr bool kDeepKLOXMhaNonVarlenEnabled = false;
#endif

#if defined(DEEPKLOX_ENABLED_MHA_PAGED)
inline constexpr bool kDeepKLOXMhaPagedEnabled = true;
#else
inline constexpr bool kDeepKLOXMhaPagedEnabled = false;
#endif

#if defined(DEEPKLOX_ENABLED_MHA_NONPAGED)
inline constexpr bool kDeepKLOXMhaNonPagedEnabled = true;
#else
inline constexpr bool kDeepKLOXMhaNonPagedEnabled = false;
#endif

template <bool IS_VARLEN, bool IS_PAGED>
inline constexpr bool kDeepKLOXMhaVariantEnabled =
    (IS_VARLEN ? kDeepKLOXMhaVarlenEnabled : kDeepKLOXMhaNonVarlenEnabled) &&
    (IS_PAGED ? kDeepKLOXMhaPagedEnabled : kDeepKLOXMhaNonPagedEnabled);

#if defined(DEEPKLOX_ENABLED_QSA_HEAD_GROUP_3)
inline constexpr bool kDeepKLOXQsaHeadGroup3Enabled = true;
#else
inline constexpr bool kDeepKLOXQsaHeadGroup3Enabled = false;
#endif

#if defined(DEEPKLOX_ENABLED_QSA_HEAD_GROUP_4)
inline constexpr bool kDeepKLOXQsaHeadGroup4Enabled = true;
#else
inline constexpr bool kDeepKLOXQsaHeadGroup4Enabled = false;
#endif

#if defined(DEEPKLOX_ENABLED_QSA_HEAD_GROUP_8)
inline constexpr bool kDeepKLOXQsaHeadGroup8Enabled = true;
#else
inline constexpr bool kDeepKLOXQsaHeadGroup8Enabled = false;
#endif

#if defined(DEEPKLOX_ENABLED_QSA_HEAD_GROUP_16)
inline constexpr bool kDeepKLOXQsaHeadGroup16Enabled = true;
#else
inline constexpr bool kDeepKLOXQsaHeadGroup16Enabled = false;
#endif

#if defined(DEEPKLOX_ENABLED_QSA_HEAD_GROUP_6)
inline constexpr bool kDeepKLOXQsaHeadGroup6Enabled = true;
#else
inline constexpr bool kDeepKLOXQsaHeadGroup6Enabled = false;
#endif

#if defined(DEEPKLOX_ENABLED_QSA_HEAD_GROUP_12)
inline constexpr bool kDeepKLOXQsaHeadGroup12Enabled = true;
#else
inline constexpr bool kDeepKLOXQsaHeadGroup12Enabled = false;
#endif

template <int N>
inline constexpr bool kDeepKLOXQsaHeadGroupNumEnabled = false;
template <>
inline constexpr bool
    kDeepKLOXQsaHeadGroupNumEnabled<3> = kDeepKLOXQsaHeadGroup3Enabled;
template <>
inline constexpr bool
    kDeepKLOXQsaHeadGroupNumEnabled<4> = kDeepKLOXQsaHeadGroup4Enabled;
template <>
inline constexpr bool
    kDeepKLOXQsaHeadGroupNumEnabled<8> = kDeepKLOXQsaHeadGroup8Enabled;
template <>
inline constexpr bool
    kDeepKLOXQsaHeadGroupNumEnabled<16> = kDeepKLOXQsaHeadGroup16Enabled;
template <>
inline constexpr bool
    kDeepKLOXQsaHeadGroupNumEnabled<6> = kDeepKLOXQsaHeadGroup6Enabled;
template <>
inline constexpr bool
    kDeepKLOXQsaHeadGroupNumEnabled<12> = kDeepKLOXQsaHeadGroup12Enabled;

// QSA's HEAD_GROUP_NUM is the *exact* num_heads_q/num_heads_kv ratio (the
// attention kernels own a contiguous query-head range per KV head), so unlike
// DISPATCH_HEAD_GROUP_NUM above there is no round-up bucket.  Qwen3.8 needs 12
// (TP=1 and TP=2) and 6 (TP=4). Full-FP8 also supports 3 and 16.
#define DISPATCH_QSA_HEAD_GROUP_NUM(RATIO, CONSTEXPR_NAME, ...) \
    [&] () { \
        if ((RATIO) == 3) { \
            if constexpr (kDeepKLOXQsaHeadGroupNumEnabled<3>) { \
                constexpr int CONSTEXPR_NAME = 3; \
                return __VA_ARGS__(); \
            } else { \
                TORCH_CHECK(false, "QSA head group num 3 was not built. Rebuild with DEEPKLOX_QSA_HEAD_GROUP_NUMS including 3."); \
            } \
        } else if ((RATIO) == 16) { \
            if constexpr (kDeepKLOXQsaHeadGroupNumEnabled<16>) { \
                constexpr int CONSTEXPR_NAME = 16; \
                return __VA_ARGS__(); \
            } else { \
                TORCH_CHECK(false, "QSA head group num 16 was not built. Rebuild with DEEPKLOX_QSA_HEAD_GROUP_NUMS including 16."); \
            } \
        } else if ((RATIO) == 6) { \
            if constexpr (kDeepKLOXQsaHeadGroupNumEnabled<6>) { \
                constexpr int CONSTEXPR_NAME = 6; \
                return __VA_ARGS__(); \
            } else { \
                TORCH_CHECK(false, "QSA head group num 6 was not built. Rebuild with DEEPKLOX_QSA_HEAD_GROUP_NUMS including 6."); \
            } \
        } else if ((RATIO) == 4) { \
            if constexpr (kDeepKLOXQsaHeadGroupNumEnabled<4>) { \
                constexpr int CONSTEXPR_NAME = 4; \
                return __VA_ARGS__(); \
            } else { \
                TORCH_CHECK(false, "QSA head group num 4 was not built. Rebuild with DEEPKLOX_QSA_HEAD_GROUP_NUMS including 4."); \
            } \
        } else if ((RATIO) == 8) { \
            if constexpr (kDeepKLOXQsaHeadGroupNumEnabled<8>) { \
                constexpr int CONSTEXPR_NAME = 8; \
                return __VA_ARGS__(); \
            } else { \
                TORCH_CHECK(false, "QSA head group num 8 was not built. Rebuild with DEEPKLOX_QSA_HEAD_GROUP_NUMS including 8."); \
            } \
        } else if ((RATIO) == 12) { \
            if constexpr (kDeepKLOXQsaHeadGroupNumEnabled<12>) { \
                constexpr int CONSTEXPR_NAME = 12; \
                return __VA_ARGS__(); \
            } else { \
                TORCH_CHECK(false, "QSA head group num 12 was not built. Rebuild with DEEPKLOX_QSA_HEAD_GROUP_NUMS including 12."); \
            } \
        } else { \
            TORCH_CHECK(false, "Unsupported QSA num_heads_q/num_heads_kv ratio: ", (RATIO)); \
        } \
    } ();

// leverage from https://github.com/deepseek-ai/FlashMLA/blob/main/csrc/api/common.h

#define DISPATCH_NUM_HEADS(NUM_HEADS, CONSTEXPR_NAME, ...) \
    [&] () { \
        if (NUM_HEADS == 128) { \
            static constexpr int CONSTEXPR_NAME = 128; \
            return __VA_ARGS__(); \
        } else if (NUM_HEADS == 64) { \
            static constexpr int CONSTEXPR_NAME = 64; \
            return __VA_ARGS__(); \
        } else { \
            TORCH_CHECK(false, "Unsupported num_heads_q: ", NUM_HEADS); \
        } \
    } ();

#define DISPATCH_HEAD_DIM(HEAD_DIM, CONSTEXPR_NAME, ...) \
[&] () { \
    if (HEAD_DIM == 576) { \
        static constexpr int CONSTEXPR_NAME = 576; \
        return __VA_ARGS__(); \
    } else if (HEAD_DIM == 512) { \
        static constexpr int CONSTEXPR_NAME = 512; \
        return __VA_ARGS__(); \
    } else { \
        TORCH_CHECK(false, "Unsupported head_dim_qk: ", HEAD_DIM); \
    } \
} ();

#define DISPATCH_MHA_HEAD_DIM(HEAD_DIM, CONSTEXPR_NAME, ...) \
[&] () { \
    if (HEAD_DIM == 512) { \
        if constexpr (kDeepKLOXMhaHeadDim512Enabled) { \
            static constexpr int CONSTEXPR_NAME = 512; \
            return __VA_ARGS__(); \
        } else { \
            TORCH_CHECK(false, "MHA head_dim 512 was not built. Rebuild with DEEPKLOX_MHA_HEAD_DIMS including 512."); \
        } \
    } else if (HEAD_DIM == 256) { \
        if constexpr (kDeepKLOXMhaHeadDim256Enabled) { \
            static constexpr int CONSTEXPR_NAME = 256; \
            return __VA_ARGS__(); \
        } else { \
            TORCH_CHECK(false, "MHA head_dim 256 was not built. Rebuild with DEEPKLOX_MHA_HEAD_DIMS including 256."); \
        } \
    } else if (HEAD_DIM == 192) { \
        if constexpr (kDeepKLOXMhaHeadDim192Enabled) { \
            static constexpr int CONSTEXPR_NAME = 192; \
            return __VA_ARGS__(); \
        } else { \
            TORCH_CHECK(false, "MHA head_dim 192 was not built. Rebuild with DEEPKLOX_MHA_HEAD_DIMS including 192."); \
        } \
    } else if (HEAD_DIM == 128) { \
        if constexpr (kDeepKLOXMhaHeadDim128Enabled) { \
            static constexpr int CONSTEXPR_NAME = 128; \
            return __VA_ARGS__(); \
        } else { \
            TORCH_CHECK(false, "MHA head_dim 128 was not built. Rebuild with DEEPKLOX_MHA_HEAD_DIMS including 128."); \
        } \
    } else if (HEAD_DIM == 96) { \
        if constexpr (kDeepKLOXMhaHeadDim96Enabled) { \
            static constexpr int CONSTEXPR_NAME = 96; \
            return __VA_ARGS__(); \
        } else { \
            TORCH_CHECK(false, "MHA head_dim 96 was not built. Rebuild with DEEPKLOX_MHA_HEAD_DIMS including 96."); \
        } \
    } else if (HEAD_DIM == 72) { \
        if constexpr (kDeepKLOXMhaHeadDim72Enabled) { \
            static constexpr int CONSTEXPR_NAME = 72; \
            return __VA_ARGS__(); \
        } else { \
            TORCH_CHECK(false, "MHA head_dim 72 was not built. Rebuild with DEEPKLOX_MHA_HEAD_DIMS including 72."); \
        } \
    } else if (HEAD_DIM == 64) { \
        if constexpr (kDeepKLOXMhaHeadDim64Enabled) { \
            static constexpr int CONSTEXPR_NAME = 64; \
            return __VA_ARGS__(); \
        } else { \
            TORCH_CHECK(false, "MHA head_dim 64 was not built. Rebuild with DEEPKLOX_MHA_HEAD_DIMS including 64."); \
        } \
    } else { \
        TORCH_CHECK(false, "Unsupported MHA head_dim: ", HEAD_DIM); \
    } \
} ();

#define DISPATCH_BOOLEAN_FLAG(FLAG, CONSTEXPR_NAME, ...) \
    [&] () { \
        if (FLAG) { \
            static constexpr bool CONSTEXPR_NAME = true; \
            return __VA_ARGS__(); \
        } else { \
            static constexpr bool CONSTEXPR_NAME = false; \
            return __VA_ARGS__(); \
        } \
    } ();

#define DISPATCH_MHA_PAGE_SIZE(PAGE_SIZE, CONSTEXPR_NAME, ...) \
    [&] () { \
        if (PAGE_SIZE == 0) { \
            if constexpr (kDeepKLOXMhaNonPagedEnabled) { \
                static constexpr int CONSTEXPR_NAME = 0; \
                return __VA_ARGS__(); \
            } else { \
                TORCH_CHECK(false, "MHA nonpaged specialization was not built. Rebuild with DEEPKLOX_MHA_PAGED including false."); \
            } \
        } else if (PAGE_SIZE == 16) { \
            if constexpr (kDeepKLOXMhaPagedEnabled && kDeepKLOXMhaPageSize16Enabled) { \
                static constexpr int CONSTEXPR_NAME = 16; \
                return __VA_ARGS__(); \
            } else { \
                TORCH_CHECK(false, "MHA page size 16 was not built. Rebuild with DEEPKLOX_MHA_PAGED=true and DEEPKLOX_MHA_PAGE_SIZES including 16."); \
            } \
        } else if (PAGE_SIZE == 32) { \
            if constexpr (kDeepKLOXMhaPagedEnabled && kDeepKLOXMhaPageSize32Enabled) { \
                static constexpr int CONSTEXPR_NAME = 32; \
                return __VA_ARGS__(); \
            } else { \
                TORCH_CHECK(false, "MHA page size 32 was not built. Rebuild with DEEPKLOX_MHA_PAGED=true and DEEPKLOX_MHA_PAGE_SIZES including 32."); \
            } \
        } else if (PAGE_SIZE == 64) { \
            if constexpr (kDeepKLOXMhaPagedEnabled && kDeepKLOXMhaPageSize64Enabled) { \
                static constexpr int CONSTEXPR_NAME = 64; \
                return __VA_ARGS__(); \
            } else { \
                TORCH_CHECK(false, "MHA page size 64 was not built. Rebuild with DEEPKLOX_MHA_PAGED=true and DEEPKLOX_MHA_PAGE_SIZES including 64."); \
            } \
        } else if (PAGE_SIZE == 128) { \
            if constexpr (kDeepKLOXMhaPagedEnabled && kDeepKLOXMhaPageSize128Enabled) { \
                static constexpr int CONSTEXPR_NAME = 128; \
                return __VA_ARGS__(); \
            } else { \
                TORCH_CHECK(false, "MHA page size 128 was not built. Rebuild with DEEPKLOX_MHA_PAGED=true and DEEPKLOX_MHA_PAGE_SIZES including 128."); \
            } \
        } else if (PAGE_SIZE == 256) { \
            if constexpr (kDeepKLOXMhaPagedEnabled && kDeepKLOXMhaPageSize256Enabled) { \
                static constexpr int CONSTEXPR_NAME = 256; \
                return __VA_ARGS__(); \
            } else { \
                TORCH_CHECK(false, "MHA page size 256 was not built. Rebuild with DEEPKLOX_MHA_PAGED=true and DEEPKLOX_MHA_PAGE_SIZES including 256."); \
            } \
        } else if (PAGE_SIZE == 512) { \
            if constexpr (kDeepKLOXMhaPagedEnabled && kDeepKLOXMhaPageSize512Enabled) { \
                static constexpr int CONSTEXPR_NAME = 512; \
                return __VA_ARGS__(); \
            } else { \
                TORCH_CHECK(false, "MHA page size 512 was not built. Rebuild with DEEPKLOX_MHA_PAGED=true and DEEPKLOX_MHA_PAGE_SIZES including 512."); \
            } \
        } else if (PAGE_SIZE == 1024) { \
            if constexpr (kDeepKLOXMhaPagedEnabled && kDeepKLOXMhaPageSize1024Enabled) { \
                static constexpr int CONSTEXPR_NAME = 1024; \
                return __VA_ARGS__(); \
            } else { \
                TORCH_CHECK(false, "MHA page size 1024 was not built. Rebuild with DEEPKLOX_MHA_PAGED=true and DEEPKLOX_MHA_PAGE_SIZES including 1024."); \
            } \
        } else { \
            TORCH_CHECK(false, "Unsupported MHA page size: ", PAGE_SIZE); \
        } \
    } ();

// Largest num_heads_q / num_heads_kv ratio DISPATCH_HEAD_GROUP_NUM dispatches.
inline constexpr int kMhaMaxHeadGroupNum = 16;

// Dispatch on Q/KV head-group ratio (= num_heads_q / num_heads_kv).
// ratio <= 8        -> HEAD_GROUP_NUM = 8
// 8 < ratio <= 16   -> HEAD_GROUP_NUM = 16
#define DISPATCH_HEAD_GROUP_NUM(RATIO, CONSTEXPR_NAME, ...) \
    [&] () { \
        if ((RATIO) <= 8) { \
            static constexpr int CONSTEXPR_NAME = 8; \
            return __VA_ARGS__(); \
        } else if ((RATIO) <= kMhaMaxHeadGroupNum) { \
            static constexpr int CONSTEXPR_NAME = kMhaMaxHeadGroupNum; \
            return __VA_ARGS__(); \
        } else { \
            TORCH_CHECK(false, "Unsupported num_heads_q/num_heads_kv ratio: ", (RATIO)); \
        } \
    } ();

#define DISPATCH_TORCH_DTYPE(DTYPE, CONSTEXPR_NAME, ...) \
    [&] () { \
        if (DTYPE == at::ScalarType::Half) { \
            using CONSTEXPR_NAME = cutlass::half_t; \
            return __VA_ARGS__(); \
        } else if (DTYPE == at::ScalarType::BFloat16) { \
            using CONSTEXPR_NAME = cutlass::bfloat16_t; \
            return __VA_ARGS__(); \
        } else if (DTYPE == at::ScalarType::Float8_e4m3fn) { \
            using CONSTEXPR_NAME = cutlass::float_e4m3_t; \
            return __VA_ARGS__(); \
        } else if (DTYPE == at::ScalarType::Float8_e5m2) { \
            using CONSTEXPR_NAME = cutlass::float_e5m2_t; \
            return __VA_ARGS__(); \
        } else { \
            TORCH_CHECK(false, "Unsupported dtype: ", DTYPE); \
        } \
    } ();
