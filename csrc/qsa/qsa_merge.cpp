/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#include "xe_3/qsa_merge_kernel.hpp"

// QSA split-KV merge launcher for the decode kernel.  It does not depend on
// HEAD_GROUP_NUM, so unlike the attention kernels it is instantiated once here
// rather than through generate_qsa_kernels.py.  Xe3P only.

namespace FLASH_NAMESPACE {

template void launch_qsa_merge_splitkv<256>(const QsaSparseAttnParams &p);

} // namespace FLASH_NAMESPACE
