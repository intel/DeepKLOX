/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include "../utils.h"

// Dispatch traits for the QSA (Qwen sparse attention) stage 4 kernels.
//
// HEAD_GROUP_NUM must match num_heads_q / num_heads_kv *exactly*: a kernel
// owns the contiguous query-head range
//   [kvh*HEAD_GROUP_NUM, kvh*HEAD_GROUP_NUM + HEAD_GROUP_NUM)
// per KV head, so (unlike MHA's HEAD_GROUP_NUM, which only sizes a padded
// upper-bound tile) rounding up to the next supported bucket would attend with
// the wrong heads.  See DISPATCH_QSA_HEAD_GROUP_NUM in ../utils.h.
//
// Qwen3.8-Flash-Next is 24 q-heads / 2 kv-heads with head_dim 256, so the
// ratio is 12 at TP=1 and TP=2, 6 at TP=4, and 3 at TP=8 (KV replication).
// Heads run as XE_DPAS_TT<6> chunks or one XE_DPAS_TT<3> for TP8, see
// xe_3/qsa_attn_common.hpp).

namespace FLASH_NAMESPACE {

template <int HeadDim, int HeadGroupNum>
struct QsaSparseAttnTraits {
  static constexpr int HEAD_DIM = HeadDim;
  static constexpr int HEAD_GROUP_NUM = HeadGroupNum;
};

} // namespace FLASH_NAMESPACE
