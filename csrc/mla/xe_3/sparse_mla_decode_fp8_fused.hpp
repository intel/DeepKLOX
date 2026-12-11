/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

// Definitions of the v1 FP8 fused decode launchers declared in
// sparse_mla_decode_fp8_fwd.hpp. Only the generated
// sparse_mla_decode_fp8_*fused_*.cpp instantiation files include this header,
// so the direct/persistent and splitKV fused kernels of each POW2_PAGES
// variant compile in their own translation unit.
#include "sparse_mla_decode_fp8_fwd.hpp"

namespace FLASH_NAMESPACE {

template <int D_QK, bool HAVE_TOPK_LENGTH, ModelType MODEL_TYPE,
          bool POW2_PAGES>
sycl::event submit_sparse_mla_decode_fp8_v1_splitkv_fused_attention(
    const XPUSparseDecodeAttnFwdParams &params) {
  switch (params.fused_b_h) {
  case 8:
    return submit_sparse_mla_decode_fp8_v1_splitkv_attention_policy<
        D_QK, HAVE_TOPK_LENGTH, MODEL_TYPE, 8, POW2_PAGES>(params);
  case 16:
    return submit_sparse_mla_decode_fp8_v1_splitkv_attention_policy<
        D_QK, HAVE_TOPK_LENGTH, MODEL_TYPE, 16, POW2_PAGES>(params);
  case 32:
    return submit_sparse_mla_decode_fp8_v1_splitkv_attention_policy<
        D_QK, HAVE_TOPK_LENGTH, MODEL_TYPE, 32, POW2_PAGES>(params);
  case 64:
    return submit_sparse_mla_decode_fp8_v1_splitkv_attention_policy<
        D_QK, HAVE_TOPK_LENGTH, MODEL_TYPE, 64, POW2_PAGES>(params);
  default:
    return submit_sparse_mla_decode_fp8_v1_splitkv_attention_policy<
        D_QK, HAVE_TOPK_LENGTH, MODEL_TYPE, 32, POW2_PAGES>(params);
  }
}

template <int D_QK, bool HAVE_TOPK_LENGTH, ModelType MODEL_TYPE,
          bool POW2_PAGES>
void launch_sparse_mla_decode_fp8_fused_kernel(
    const XPUSparseDecodeAttnFwdParams &params) {
  DISPATCH_BOOLEAN_FLAG(params.attn_sink != nullptr, HAS_ATTN_SINK, [&] {
    switch (params.fused_b_h) {
    case 8:
      launch_sparse_mla_decode_fp8_fused_kernel_policy<
          D_QK, HAVE_TOPK_LENGTH, HAS_ATTN_SINK, MODEL_TYPE, 8,
          POW2_PAGES>(params);
      break;
    case 16:
      launch_sparse_mla_decode_fp8_fused_kernel_policy<
          D_QK, HAVE_TOPK_LENGTH, HAS_ATTN_SINK, MODEL_TYPE, 16,
          POW2_PAGES>(params);
      break;
    case 32:
      launch_sparse_mla_decode_fp8_fused_kernel_policy<
          D_QK, HAVE_TOPK_LENGTH, HAS_ATTN_SINK, MODEL_TYPE, 32,
          POW2_PAGES>(params);
      break;
    case 64:
      launch_sparse_mla_decode_fp8_fused_kernel_policy<
          D_QK, HAVE_TOPK_LENGTH, HAS_ATTN_SINK, MODEL_TYPE, 64,
          POW2_PAGES>(params);
      break;
    default:
      launch_sparse_mla_decode_fp8_fused_kernel_policy<
          D_QK, HAVE_TOPK_LENGTH, HAS_ATTN_SINK, MODEL_TYPE, 32,
          POW2_PAGES>(params);
      break;
    }
  });
}

} // namespace FLASH_NAMESPACE
