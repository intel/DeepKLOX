/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include "../../flash.h"

#include <optional>
#include <sycl/sycl.hpp>

namespace FLASH_NAMESPACE::sparse_mla_splitkv {

inline constexpr int kMaxNumKvSplits = 128;
inline constexpr int kMaxPrefillNumKvSplits = 64;

sycl::event submit_reduce(
    const XPUSparseDecodeAttnFwdParams& params,
    const std::optional<sycl::event>& dependency);

// V4, V4.1, and V32_NO_ROPE_RAW decode reduce for up to 32 splits (d_v = 512):
// lanes split the d_v slice and, for few rows, the splits; other shapes use
// submit_reduce.
sycl::event submit_decode_split_reduce(
    const XPUSparseDecodeAttnFwdParams& params,
    const std::optional<sycl::event>& dependency);

sycl::event submit_reduce(
    const XPUSparseAttnFwdParams& params,
    const std::optional<sycl::event>& dependency);

} // namespace FLASH_NAMESPACE::sparse_mla_splitkv
