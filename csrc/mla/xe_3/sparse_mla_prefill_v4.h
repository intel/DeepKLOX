/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include "flash.h"

namespace FLASH_NAMESPACE {

// Single-launch SYCL kernel for the V4.1 MXFP8 paged cache (64 heads, d 512,
// 64-row pages) with the FlashMLA V4 thread roles (loader / QK / PV sub-groups
// tied by named barriers). No workspace: supports() is the dispatch gate,
// launch() submits on params.queue. DEEPKLOX_SPARSE_PREFILL_V4=0 keeps the
// generic SYCL kernels, DEEPKLOX_SPARSE_PREFILL_V4_TEAMS=0 the one-team
// work-groups.
bool sparse_mla_prefill_v4_enabled();
bool sparse_mla_prefill_v4_supports(const XPUSparseAttnFwdParams &params);
int sparse_mla_prefill_v4_num_splits(const XPUSparseAttnFwdParams &params);
void sparse_mla_prefill_v4_launch(const XPUSparseAttnFwdParams &params);

} // namespace FLASH_NAMESPACE
