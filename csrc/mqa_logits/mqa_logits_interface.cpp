/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#include <algorithm>
#include <limits>
#include <sycl/sycl.hpp>
#include <ATen/DeviceGuard.h>
#include <torch/all.h>

#include "../namespace_config.h"
#include "../utils.h"
#include "mqa_logits_interface.h"
#include "mqa_logits_fp8.h"
#include "mqa_logits_fp4.h"
#include "sparse_mqa_logits.h"

namespace {

// Kernels index these tensors as dense row-major; all must share one device.
void check_dense_same_device(
    const char* op,
    const torch::Tensor& ref,
    std::initializer_list<const torch::Tensor*> tensors) {
  for (const torch::Tensor* t : tensors) {
    TORCH_CHECK(t->device() == ref.device(), op, ": all tensors must be on the same XPU device");
    TORCH_CHECK(t->is_contiguous(), op, ": input tensors must be contiguous");
  }
}

void check_fp8_mqa_inputs(
    const torch::Tensor& q,
    const torch::Tensor& kv,
    const torch::Tensor& kv_scales,
    const torch::Tensor& weights,
    const torch::Tensor& cu_seqlen_ks,
    const torch::Tensor& cu_seqlen_ke) {
  CHECK_DEVICE(q);
  TORCH_CHECK(q.is_contiguous(), "q must be contiguous");
  CHECK_DEVICE(kv);
  CHECK_DEVICE(kv_scales);
  CHECK_DEVICE(weights);
  CHECK_DEVICE(cu_seqlen_ks);
  CHECK_DEVICE(cu_seqlen_ke);

  TORCH_CHECK(q.dim() == 3, "q must be [seq_len, num_heads, head_dim]");
  TORCH_CHECK(kv.dim() == 2, "kv must be [seq_len_kv, head_dim]");
  TORCH_CHECK(kv_scales.dim() == 1, "kv_scales must be [seq_len_kv]");
  TORCH_CHECK(weights.dim() == 2, "weights must be [seq_len, num_heads]");
  TORCH_CHECK(cu_seqlen_ks.dim() == 1, "cu_seqlen_ks must be [seq_len]");
  TORCH_CHECK(cu_seqlen_ke.dim() == 1, "cu_seqlen_ke must be [seq_len]");

  TORCH_CHECK(
      q.scalar_type() == at::kFloat8_e4m3fn,
      "q must be torch.float8_e4m3fn");
  TORCH_CHECK(
      kv.scalar_type() == at::kFloat8_e4m3fn,
      "kv must be torch.float8_e4m3fn");
  TORCH_CHECK(
      kv_scales.scalar_type() == at::kFloat,
      "kv_scales must be torch.float32");
  TORCH_CHECK(
      weights.scalar_type() == at::kFloat,
      "weights must be torch.float32");
  TORCH_CHECK(
      cu_seqlen_ks.scalar_type() == at::kInt,
      "cu_seqlen_ks must be torch.int32");
  TORCH_CHECK(
      cu_seqlen_ke.scalar_type() == at::kInt,
      "cu_seqlen_ke must be torch.int32");

  const int64_t seq_len = q.size(0);
  const int64_t num_heads = q.size(1);
  const int64_t head_dim = q.size(2);
  const int64_t seq_len_kv = kv.size(0);

  TORCH_CHECK(kv.size(1) == head_dim, "kv head_dim mismatch");
  TORCH_CHECK(weights.size(0) == seq_len, "weights seq_len mismatch");
  TORCH_CHECK(weights.size(1) == num_heads, "weights num_heads mismatch");
  TORCH_CHECK(kv_scales.size(0) == seq_len_kv, "kv_scales shape mismatch");
  TORCH_CHECK(cu_seqlen_ks.size(0) == seq_len, "cu_seqlen_ks shape mismatch");
  TORCH_CHECK(cu_seqlen_ke.size(0) == seq_len, "cu_seqlen_ke shape mismatch");
  check_dense_same_device(
      "fp8_mqa_logits", q, {&kv, &kv_scales, &weights, &cu_seqlen_ks, &cu_seqlen_ke});
}

void check_fp8_paged_mqa_inputs(
    const torch::Tensor& q_fp8,
    const torch::Tensor& kv_cache_fp8,
    const torch::Tensor& weights,
    const torch::Tensor& context_lens,
    const torch::Tensor& block_tables,
    int64_t max_model_len) {
  CHECK_DEVICE(q_fp8);
  TORCH_CHECK(q_fp8.is_contiguous(), "q_fp8 must be contiguous");
  CHECK_DEVICE(kv_cache_fp8);
  CHECK_DEVICE(weights);
  CHECK_DEVICE(context_lens);
  CHECK_DEVICE(block_tables);

  TORCH_CHECK(
      q_fp8.dim() == 4,
      "q_fp8 must be [batch_size, next_n, heads, index_dim]");
  TORCH_CHECK(
      kv_cache_fp8.dim() == 4,
      "kv_cache_fp8 must be [num_blocks, block_size, 1, index_dim+4]");
  TORCH_CHECK(weights.dim() == 2, "weights must be [batch_size * next_n, heads]");
  TORCH_CHECK(context_lens.dim() == 1, "context_lens must be [batch_size]");
  TORCH_CHECK(
      block_tables.dim() == 2,
      "block_tables must be [batch_size, max_blocks]");

  TORCH_CHECK(
      q_fp8.scalar_type() == at::kFloat8_e4m3fn,
      "q_fp8 must be torch.float8_e4m3fn");
  TORCH_CHECK(
      kv_cache_fp8.scalar_type() == at::kByte,
      "kv_cache_fp8 must be torch.uint8 packed cache");
  TORCH_CHECK(
      weights.scalar_type() == at::kFloat,
      "weights must be torch.float32");
  TORCH_CHECK(
      context_lens.scalar_type() == at::kInt,
      "context_lens must be torch.int32");
  TORCH_CHECK(
      block_tables.scalar_type() == at::kInt,
      "block_tables must be torch.int32");

  TORCH_CHECK(kv_cache_fp8.size(2) == 1, "kv_cache_fp8 size(2) must be 1");

  const int64_t batch_size = q_fp8.size(0);
  const int64_t next_n = q_fp8.size(1);
  const int64_t heads = q_fp8.size(2);
  const int64_t index_dim = q_fp8.size(3);

  TORCH_CHECK(
      kv_cache_fp8.size(3) == index_dim + 4,
      "kv_cache_fp8 packed last dim must be index_dim + 4");
  TORCH_CHECK(weights.size(0) == batch_size * next_n, "weights first dim mismatch");
  TORCH_CHECK(weights.size(1) == heads, "weights heads mismatch");
  TORCH_CHECK(context_lens.size(0) == batch_size, "context_lens shape mismatch");
  TORCH_CHECK(block_tables.size(0) == batch_size, "block_tables shape mismatch");
  TORCH_CHECK(max_model_len > 0, "max_model_len must be > 0");
  check_dense_same_device(
      "fp8_paged_mqa_logits", q_fp8, {&weights, &context_lens, &block_tables});
  TORCH_CHECK(
      kv_cache_fp8.device() == q_fp8.device(),
      "fp8_paged_mqa_logits: all tensors must be on the same XPU device");
}

void check_paged_metadata_inputs(
    const torch::Tensor& context_lens,
    int64_t block_kv,
    int64_t num_sms,
    const c10::optional<at::Tensor>& indices) {
    CHECK_DEVICE(context_lens);
    TORCH_CHECK(
            context_lens.scalar_type() == at::kInt,
            "context_lens must be torch.int32");
    TORCH_CHECK(
            context_lens.dim() == 1 || context_lens.dim() == 2,
            "context_lens must be 1D or 2D");
    TORCH_CHECK(block_kv > 0, "block_kv must be > 0");
    TORCH_CHECK(num_sms > 0, "num_sms must be > 0");

    if (indices.has_value()) {
        CHECK_DEVICE(indices.value());
        TORCH_CHECK(
                indices->scalar_type() == at::kInt,
                "indices must be torch.int32");
        TORCH_CHECK(indices->dim() == 1, "indices must be 1D");
        TORCH_CHECK(
                indices->device() == context_lens.device(),
                "get_paged_mqa_logits_metadata: indices must be on the same XPU device as context_lens");
    }
}

void check_fp4_mqa_inputs(
    const torch::Tensor& q,
    const torch::Tensor& q_scales,
    const torch::Tensor& kv,
    const torch::Tensor& kv_scales,
    const torch::Tensor& weights,
    const torch::Tensor& cu_seqlen_ks,
    const torch::Tensor& cu_seqlen_ke) {
    CHECK_DEVICE(q);
    TORCH_CHECK(q.is_contiguous(), "q must be contiguous");
    CHECK_DEVICE(q_scales);
    CHECK_DEVICE(kv);
    CHECK_DEVICE(kv_scales);
    CHECK_DEVICE(weights);
    CHECK_DEVICE(cu_seqlen_ks);
    CHECK_DEVICE(cu_seqlen_ke);

    TORCH_CHECK(q.dim() == 3, "q must be [seq_len, num_heads, index_dim / 2] as uint8 packed fp4");
    TORCH_CHECK(kv.dim() == 2, "kv must be [seq_len_kv, index_dim / 2] as uint8 packed fp4");
    TORCH_CHECK(q_scales.dim() == 2, "q_scales must be packed int32 [seq_len, num_heads]");
    TORCH_CHECK(kv_scales.dim() == 1, "kv_scales must be packed int32 [seq_len_kv]");
    TORCH_CHECK(weights.dim() == 2, "weights must be [seq_len, num_heads]");
    TORCH_CHECK(cu_seqlen_ks.dim() == 1, "cu_seqlen_ks must be [seq_len]");
    TORCH_CHECK(cu_seqlen_ke.dim() == 1, "cu_seqlen_ke must be [seq_len]");

    TORCH_CHECK(q.scalar_type() == at::kByte, "q must be torch.uint8 packed MXFP4");
    TORCH_CHECK(kv.scalar_type() == at::kByte, "kv must be torch.uint8 packed MXFP4");
    TORCH_CHECK(q_scales.scalar_type() == at::kInt, "q_scales must be torch.int32");
    TORCH_CHECK(kv_scales.scalar_type() == at::kInt, "kv_scales must be torch.int32");
    TORCH_CHECK(weights.scalar_type() == at::kFloat, "weights must be torch.float32");
    TORCH_CHECK(cu_seqlen_ks.scalar_type() == at::kInt, "cu_seqlen_ks must be torch.int32");
    TORCH_CHECK(cu_seqlen_ke.scalar_type() == at::kInt, "cu_seqlen_ke must be torch.int32");

    const int64_t seq_len      = q.size(0);
    const int64_t num_heads    = q.size(1);
    const int64_t packed_dim   = q.size(2);
    const int64_t scale_groups = packed_dim * 2 / 32;
    const int64_t seq_len_kv   = kv.size(0);

    TORCH_CHECK(kv.size(1) == packed_dim, "kv packed_dim mismatch");
    TORCH_CHECK(packed_dim * 2 == scale_groups * 32, "packed dim and scale groups mismatch");
    TORCH_CHECK((packed_dim * 2) % 64 == 0, "MXFP4 BDPAS index_dim must be divisible by 64");
    TORCH_CHECK(scale_groups == static_cast<int64_t>(sizeof(int32_t)),
        "packed int32 scales currently require 4 scale groups (index_dim == 128)");
    TORCH_CHECK(q_scales.size(0) == seq_len && q_scales.size(1) == num_heads, "q_scales shape mismatch");
    TORCH_CHECK(kv_scales.size(0) == seq_len_kv, "kv_scales shape mismatch");
    TORCH_CHECK(weights.size(0) == seq_len && weights.size(1) == num_heads, "weights shape mismatch");
    TORCH_CHECK(cu_seqlen_ks.size(0) == seq_len, "cu_seqlen_ks shape mismatch");
    TORCH_CHECK(cu_seqlen_ke.size(0) == seq_len, "cu_seqlen_ke shape mismatch");
    check_dense_same_device(
        "fp8_fp4_mqa_logits", q,
        {&q_scales, &kv, &kv_scales, &weights, &cu_seqlen_ks, &cu_seqlen_ke});
}

void check_fp4_paged_mqa_inputs(
    const torch::Tensor& q,
    const torch::Tensor& q_scales,
    const torch::Tensor& kv_cache,
    const torch::Tensor& weights,
    const torch::Tensor& context_lens,
    const torch::Tensor& block_tables,
    int64_t max_model_len) {
    CHECK_DEVICE(q);
    CHECK_DEVICE(q_scales);
    CHECK_DEVICE(kv_cache);
    CHECK_DEVICE(weights);
    CHECK_DEVICE(context_lens);
    CHECK_DEVICE(block_tables);

    TORCH_CHECK(q.dim() == 4, "q must be [batch_size, next_n, heads, index_dim / 2]");
    TORCH_CHECK(q.stride(3) == 1 && q.stride(2) == q.size(3) &&
                    q.stride(1) == q.size(2) * q.size(3),
                "q inner dimensions must be contiguous");
    TORCH_CHECK(
        (q_scales.scalar_type() == at::kInt && q_scales.dim() == 3) ||
            (q_scales.scalar_type() == at::kByte && q_scales.dim() == 4),
        "q_scales must be packed int32 [batch_size, next_n, heads] or byte [batch_size, next_n, heads, index_dim / 32]");
    TORCH_CHECK(
        kv_cache.dim() == 4,
        "kv_cache must be [num_blocks, block_size, 1, index_dim / 2 + index_dim / 32]");
    TORCH_CHECK(weights.dim() == 2, "weights must be [batch_size * next_n, heads]");
    TORCH_CHECK(context_lens.dim() == 1, "context_lens must be [batch_size]");
    TORCH_CHECK(block_tables.dim() == 2, "block_tables must be [batch_size, max_blocks]");

    TORCH_CHECK(q.scalar_type() == at::kByte, "q must be torch.uint8 packed MXFP4");
    TORCH_CHECK(
        q_scales.scalar_type() == at::kInt || q_scales.scalar_type() == at::kByte,
        "q_scales must be torch.int32 or torch.uint8 UE8M0");
    TORCH_CHECK(kv_cache.scalar_type() == at::kByte, "kv_cache must be torch.uint8 packed MXFP4 cache");
    TORCH_CHECK(weights.scalar_type() == at::kFloat, "weights must be torch.float32");
    TORCH_CHECK(context_lens.scalar_type() == at::kInt, "context_lens must be torch.int32");
    TORCH_CHECK(block_tables.scalar_type() == at::kInt, "block_tables must be torch.int32");
    TORCH_CHECK(kv_cache.size(2) == 1, "kv_cache size(2) must be 1");

    const int64_t batch_size = q.size(0);
    const int64_t next_n = q.size(1);
    const int64_t heads = q.size(2);
    const int64_t packed_dim = q.size(3);
    const int64_t scale_groups = packed_dim * 2 / 32;

    TORCH_CHECK(q_scales.size(0) == batch_size, "q_scales batch_size mismatch");
    TORCH_CHECK(q_scales.size(1) == next_n, "q_scales next_n mismatch");
    TORCH_CHECK(q_scales.size(2) == heads, "q_scales heads mismatch");
    if (q_scales.scalar_type() == at::kByte) {
        TORCH_CHECK(q_scales.size(3) == scale_groups, "q_scales groups mismatch");
    } else {
        TORCH_CHECK(scale_groups == static_cast<int64_t>(sizeof(int32_t)), "packed int32 q_scales currently require 4 scale groups");
    }
    TORCH_CHECK(
        kv_cache.size(3) == packed_dim + scale_groups,
        "kv_cache packed last dim must be packed_dim + scale_groups");
    TORCH_CHECK(packed_dim * 2 == scale_groups * 32, "packed dim and scale groups mismatch");
    TORCH_CHECK((packed_dim * 2) % 64 == 0, "MXFP4 BDPAS index_dim must be divisible by 64");
    TORCH_CHECK(weights.size(0) == batch_size * next_n, "weights first dim mismatch");
    TORCH_CHECK(weights.size(1) == heads, "weights heads mismatch");
    TORCH_CHECK(context_lens.size(0) == batch_size, "context_lens shape mismatch");
    TORCH_CHECK(block_tables.size(0) == batch_size, "block_tables shape mismatch");
    TORCH_CHECK(block_tables.size(1) > 0, "block_tables must have at least one block");
    TORCH_CHECK(max_model_len > 0, "max_model_len must be > 0");
    check_dense_same_device(
        "fp8_fp4_paged_mqa_logits", q,
        {&weights, &context_lens, &block_tables});
    TORCH_CHECK(
        kv_cache.device() == q.device() && q_scales.device() == q.device(),
        "fp8_fp4_paged_mqa_logits: all tensors must be on the same XPU device");
}

}  // namespace

namespace FLASH_NAMESPACE {

torch::Tensor fp8_fp4_mqa_logits(
        const std::tuple<torch::Tensor, c10::optional<at::Tensor>>& q,
        const std::tuple<torch::Tensor, torch::Tensor>& kv,
        const torch::Tensor& weights,
        const torch::Tensor& cu_seqlen_ks,
        const torch::Tensor& cu_seqlen_ke,
        bool clean_logits,
        int64_t max_seqlen_k,
        at::ScalarType logits_dtype) {
    const auto& q_fp = std::get<0>(q);
    const auto& q_scales = std::get<1>(q);
    const auto& kv_fp = std::get<0>(kv);
    const auto& kv_scales = std::get<1>(kv);
    TORCH_CHECK(q_fp.is_xpu(), "fp8_fp4_mqa_logits: q must be on XPU");
    at::DeviceGuard device_guard(q_fp.device());
    TORCH_CHECK(
            is_xe3p_arch(q_fp.device().index()),
            "fp8_fp4_mqa_logits: requires an Xe3P (CRI) device");
    TORCH_CHECK(q_fp.dim() == 3, "fp8_fp4_mqa_logits: q must be 3D");
    TORCH_CHECK(kv_fp.dim() == 2, "fp8_fp4_mqa_logits: kv must be 2D");

    TORCH_CHECK(max_seqlen_k == 0, "max_seqlen_k>0 is not supported in stage-1 API");
    TORCH_CHECK(
            logits_dtype == at::kFloat,
            "Only torch.float32 logits_dtype is supported in stage-1 API");

    bool is_fp4 = q_scales.has_value();

    const int64_t seq_len = q_fp.size(0);
    const int64_t num_heads = q_fp.size(1);
    const int64_t head_dim = is_fp4 ? q_fp.size(2) * 2 : q_fp.size(2);
    const int64_t seq_len_kv = kv_fp.size(0);

    if (is_xe3p_arch()) {
        if (is_fp4) {
            check_fp4_mqa_inputs(q_fp, q_scales.value(), kv_fp, kv_scales,
                weights, cu_seqlen_ks, cu_seqlen_ke);
            return mqa_logits_fp4_xe3p(
                q_fp,
                q_scales.value(),
                kv_fp,
                kv_scales,
                weights,
                cu_seqlen_ks,
                cu_seqlen_ke,
                clean_logits,
                seq_len,
                num_heads,
                head_dim,
                seq_len_kv);
        } else {
            check_fp8_mqa_inputs(q_fp, kv_fp, kv_scales, weights, cu_seqlen_ks, cu_seqlen_ke);
            return mqa_logits_fp8_xe3p(
                q_fp,
                kv_fp,
                kv_scales,
                weights,
                cu_seqlen_ks,
                cu_seqlen_ke,
                clean_logits,
                seq_len,
                num_heads,
                head_dim,
                seq_len_kv);
        }
    }

    TORCH_CHECK(false, "No supported architecture found for fp8_fp4_mqa_logits");
}

torch::Tensor get_paged_mqa_logits_metadata(
        const torch::Tensor& context_lens,
        int64_t block_kv,
        int64_t num_sms,
        const c10::optional<at::Tensor>& indices) {
    at::DeviceGuard device_guard(context_lens.device());
    check_paged_metadata_inputs(context_lens, block_kv, num_sms, indices);
    (void)block_kv;
    (void)indices;

    // Stage-1 placeholder metadata: shape matches DeepGEMM API.
    return torch::zeros(
            {num_sms + 1, 2},
            context_lens.options().dtype(torch::kInt));
}

torch::Tensor fp8_fp4_paged_mqa_logits(
        const std::tuple<torch::Tensor, c10::optional<at::Tensor>>& q,
        const torch::Tensor& kv_cache,
        const torch::Tensor& weights,
        const torch::Tensor& context_lens,
        const torch::Tensor& block_tables,
        const torch::Tensor& schedule_metadata,
        int64_t max_model_len,
        bool clean_logits,
        at::ScalarType logits_dtype,
        const c10::optional<at::Tensor>& indices) {
    const auto& q_fp = std::get<0>(q);
    const auto& q_scales = std::get<1>(q);
    TORCH_CHECK(q_fp.is_xpu(), "fp8_fp4_paged_mqa_logits: q must be on XPU");
    at::DeviceGuard device_guard(q_fp.device());
    TORCH_CHECK(
            is_xe3p_arch(q_fp.device().index()),
            "fp8_fp4_paged_mqa_logits: requires an Xe3P (CRI) device");
    bool is_fp4 = q_scales.has_value();

    TORCH_CHECK(
            logits_dtype == at::kFloat,
            "Only torch.float32 logits_dtype is supported in stage-1 API");
    TORCH_CHECK(
            q_fp.dim() == 4 && kv_cache.dim() == 4 && block_tables.dim() == 2,
            "fp8_fp4_paged_mqa_logits: q and kv_cache must be 4D and block_tables 2D");

    if (indices.has_value()) {
        CHECK_DEVICE(indices.value());
        TORCH_CHECK(indices->dim() == 1, "indices must be 1D");
        TORCH_CHECK(indices->scalar_type() == at::kInt, "indices must be torch.int32");
    }

    if (schedule_metadata.defined()) {
        CHECK_DEVICE(schedule_metadata);
        TORCH_CHECK(
            schedule_metadata.device() == q_fp.device(),
            "fp8_fp4_paged_mqa_logits: schedule_metadata must be on the same XPU device as q");
        TORCH_CHECK(
            schedule_metadata.scalar_type() == at::kInt,
                "schedule_metadata must be torch.int32");
        TORCH_CHECK(
            schedule_metadata.dim() == 2 && schedule_metadata.size(1) == 2,
                "schedule_metadata must be [num_sms+1, 2]");
    }

    const int64_t batch_size = q_fp.size(0);
    const int64_t next_n = q_fp.size(1);
    const int64_t heads = q_fp.size(2);
    const int64_t index_dim = q_fp.size(3);
    const int64_t num_blocks = kv_cache.size(0);
    const int64_t block_size = kv_cache.size(1);
    const int64_t max_blocks = block_tables.size(1);

    // Packed layout is [all values bytes][all scale bytes] per block, not
    // interleaved per slot. We must flatten per block first, then split.
    auto kv_cache_flat = kv_cache.view({num_blocks, block_size * (index_dim + 4)});
    auto kv_value_u8 = kv_cache_flat.slice(1, 0, block_size * index_dim)
                                                 .view({num_blocks, block_size, 1, index_dim});
    auto kv_scale_u8 = kv_cache_flat.slice(1, block_size * index_dim)
                                                 .view({num_blocks, block_size, 1, 4});

    auto kv_fp8 = kv_value_u8.view(torch::kFloat8_e4m3fn);
    auto kv_scales_f32 = kv_scale_u8.view(torch::kFloat);

    if (is_xe3p_arch()) {
        if (is_fp4) {
            const auto& q_scales_tensor = q_scales.value();
            check_fp4_paged_mqa_inputs(
                q_fp,
                q_scales_tensor,
                kv_cache,
                weights,
                context_lens,
                block_tables,
                max_model_len);

            const int64_t packed_dim = q_fp.size(3);
            const int64_t scale_groups = packed_dim * 2 / 32;
            const int64_t index_dim = packed_dim * 2;
            auto q_scales_u8 = q_scales_tensor.scalar_type() == at::kByte
                ? q_scales_tensor.contiguous()
                : q_scales_tensor.contiguous().view(at::kByte).view({batch_size, next_n, heads, scale_groups});

            auto kv_cache_flat = kv_cache.view({num_blocks, block_size * (packed_dim + scale_groups)});
            auto kv_fp4 = kv_cache_flat.slice(1, 0, block_size * packed_dim)
                             .view({num_blocks, block_size, 1, packed_dim});
            auto kv_scales_u8 = kv_cache_flat.slice(1, block_size * packed_dim)
                               .view({num_blocks, block_size, 1, scale_groups});

            return paged_mqa_logits_fp4_xe3p(
                q_fp,
                q_scales_u8,
                kv_fp4,
                kv_scales_u8,
                weights,
                context_lens,
                block_tables,
                clean_logits,
                batch_size,
                next_n,
                heads,
                index_dim,
                num_blocks,
                block_size,
                max_blocks,
                max_model_len);
            } else {
                check_fp8_paged_mqa_inputs(
                    q_fp,
                    kv_cache,
                    weights,
                    context_lens,
                    block_tables,
                    max_model_len);
                return paged_mqa_logits_fp8_xe3p(
                    q_fp,
                    kv_fp8, // not contiguous
                    kv_scales_f32, // not contiguous
                    weights,
                    context_lens,
                    block_tables,
                    clean_logits,
                    batch_size,
                    next_n,
                    heads,
                    index_dim,
                    num_blocks,
                    block_size,
                    max_blocks,
                    max_model_len);
        }
    } else {
        TORCH_CHECK(false, "No supported architecture found for fp8_fp4_paged_mqa_logits");
    }
}

torch::Tensor fp8_mqa_logits(
    const torch::Tensor& q, // (seq_len, num_heads, head_dim)
    const torch::Tensor& kv, // (seq_len_kv, head_dim)
    const torch::Tensor& kv_scales, // (seq_len_kv)
    const torch::Tensor& weights, // (seq_len, num_heads)
    const torch::Tensor& cu_seqlen_ks, // (seq_len)
    const torch::Tensor& cu_seqlen_ke // (seq_len)
) { // (seq_len, seq_len_kv)
    return fp8_fp4_mqa_logits(
            std::make_tuple(q, c10::nullopt),
            std::make_tuple(kv, kv_scales),
            weights,
            cu_seqlen_ks,
            cu_seqlen_ke,
            true,
            0,
            at::kFloat);
}

torch::Tensor fp8_paged_mqa_logits(
    const torch::Tensor& q_fp8, // (batch_size, next_n, heads, index_dim)
    const torch::Tensor& kv_cache_fp8, // (num_blocks, block_size, 1, index_dim+4) packed kv cache
    const torch::Tensor& weights, // (batch_size * next_n, heads)
    const torch::Tensor& context_lens, // (batch_size)
    const torch::Tensor& block_tables, // (batch_size, max_blocks)
    const c10::optional<at::Tensor>& schedule_metadata,
    int64_t max_model_len
) {
    return fp8_fp4_paged_mqa_logits(
            std::make_tuple(q_fp8, c10::nullopt),
            kv_cache_fp8,
            weights,
            context_lens,
            block_tables,
            schedule_metadata.value_or(torch::Tensor()),
            max_model_len,
            true,
            at::kFloat,
            c10::nullopt);
}

namespace {

// Checks shared by the contiguous and paged sparse logits calls. Returns is_fp4.
bool check_sparse_mqa_logits_args(const torch::Tensor& q_fp, int64_t num_max_sparse_blocks,
                                  int64_t sparse_block_kv) {
    TORCH_CHECK(num_max_sparse_blocks > 0 && num_max_sparse_blocks % 4 == 0 && num_max_sparse_blocks <= 4096,
                "num_max_sparse_blocks must be a positive multiple of 4, <= 4096");
    TORCH_CHECK(sparse_block_kv == 8 || sparse_block_kv == 16, "sparse_block_kv must be 8 or 16");
    const auto qk_dtype = q_fp.scalar_type();
    const bool is_fp4 = qk_dtype == at::kChar || qk_dtype == at::kByte;
    TORCH_CHECK(is_fp4 || qk_dtype == at::kFloat8_e4m3fn,
                "q must be torch.float8_e4m3fn or packed MXFP4 (torch.int8 / torch.uint8)");
    return is_fp4;
}

void check_sparse_mqa_logits_weights(const torch::Tensor& weights, int64_t num_q_tokens, int64_t heads = 32) {
    TORCH_CHECK(weights.dim() == 2 && weights.size(0) == num_q_tokens && weights.size(1) == heads &&
                    weights.scalar_type() == at::kBFloat16 && weights.stride(1) == 1,
                "weights must be bf16 [num_q_tokens, heads] with stride(1) == 1");
}

} // namespace

torch::Tensor get_sparse_mqa_logits_metadata(
    const torch::Tensor& cu_seqlen_ks,
    const torch::Tensor& cu_seqlen_ke,
    int64_t num_kv_tokens,
    const torch::Tensor& sparse_kv_block_indices,
    at::ScalarType qk_dtype,
    int64_t sparse_block_kv,
    bool use_unaligned_ks) {
    CHECK_DEVICE(cu_seqlen_ks);
    CHECK_DEVICE(cu_seqlen_ke);
    CHECK_DEVICE(sparse_kv_block_indices);
    TORCH_CHECK(cu_seqlen_ks.device() == sparse_kv_block_indices.device() &&
                    cu_seqlen_ke.device() == sparse_kv_block_indices.device(),
                "get_sparse_mqa_logits_metadata: all tensors must be on the same XPU device");
    at::DeviceGuard device_guard(sparse_kv_block_indices.device());
    TORCH_CHECK(is_xe3p_arch(sparse_kv_block_indices.device().index()),
                "get_sparse_mqa_logits_metadata: requires an Xe3P (CRI) device");
    TORCH_CHECK(sparse_kv_block_indices.dim() == 2, "sparse_kv_block_indices must be [num_q_tokens, num_max_sparse_blocks]");
    const int64_t num_q_tokens = sparse_kv_block_indices.size(0);
    TORCH_CHECK(num_q_tokens > 0 && num_kv_tokens >= 0, "invalid num_q_tokens / num_kv_tokens");
    TORCH_CHECK(sparse_kv_block_indices.scalar_type() == at::kInt && sparse_kv_block_indices.is_contiguous(),
                "sparse_kv_block_indices must be contiguous torch.int32");
    TORCH_CHECK(cu_seqlen_ks.dim() == 1 && cu_seqlen_ks.size(0) == num_q_tokens &&
                    cu_seqlen_ks.scalar_type() == at::kInt,
                "cu_seq_len_k_start must be int32 [num_q_tokens]");
    TORCH_CHECK(cu_seqlen_ke.dim() == 1 && cu_seqlen_ke.size(0) == num_q_tokens &&
                    cu_seqlen_ke.scalar_type() == at::kInt,
                "cu_seq_len_k_end must be int32 [num_q_tokens]");
    TORCH_CHECK(qk_dtype == at::kFloat8_e4m3fn || qk_dtype == at::kChar || qk_dtype == at::kByte,
                "qk_dtype must be torch.float8_e4m3fn or packed MXFP4 (torch.int8 / torch.uint8)");
    TORCH_CHECK(sparse_block_kv == 8 || sparse_block_kv == 16, "sparse_block_kv must be 8 or 16");
    if (is_xe3p_arch()) {
        return get_sparse_mqa_logits_metadata_xe3p(
            cu_seqlen_ks, cu_seqlen_ke, num_kv_tokens, sparse_kv_block_indices,
            sparse_block_kv, use_unaligned_ks);
    }
    TORCH_CHECK(false, "Sparse MQA logits is only supported on XE3P");
}

torch::Tensor fp8_fp4_sparse_mqa_logits(
    const std::tuple<torch::Tensor, c10::optional<at::Tensor>>& q,
    const std::tuple<torch::Tensor, torch::Tensor>& kv,
    const torch::Tensor& weights,
    const torch::Tensor& metadata,
    int64_t num_max_sparse_blocks,
    int64_t sparse_block_kv,
    bool use_unaligned_ks) {
    const auto& q_fp = std::get<0>(q);
    const auto& q_sf_opt = std::get<1>(q);
    const auto& kv_fp = std::get<0>(kv);
    const auto& kv_sf = std::get<1>(kv);
    TORCH_CHECK(q_sf_opt.has_value(), "sparse MQA logits requires q scale factors");
    const auto& q_sf = q_sf_opt.value();
    CHECK_DEVICE(q_fp);
    CHECK_DEVICE(q_sf);
    CHECK_DEVICE(kv_fp);
    CHECK_DEVICE(kv_sf);
    CHECK_DEVICE(weights);
    CHECK_DEVICE(metadata);
    TORCH_CHECK(q_sf.device() == q_fp.device() && kv_fp.device() == q_fp.device() &&
                    kv_sf.device() == q_fp.device() && weights.device() == q_fp.device() &&
                    metadata.device() == q_fp.device(),
                "fp8_fp4_sparse_mqa_logits: all tensors must be on the same XPU device");
    at::DeviceGuard device_guard(q_fp.device());
    TORCH_CHECK(is_xe3p_arch(q_fp.device().index()),
                "fp8_fp4_sparse_mqa_logits: requires an Xe3P (CRI) device");
    const bool is_fp4 = check_sparse_mqa_logits_args(q_fp, num_max_sparse_blocks, sparse_block_kv);
    const auto qk_dtype = q_fp.scalar_type();
    TORCH_CHECK(q_fp.dim() == 3 && q_fp.is_contiguous(), "q must be contiguous [num_q_tokens, 32, head_dim]");
    const int64_t num_q_tokens = q_fp.size(0);
    const int64_t head_dim = is_fp4 ? q_fp.size(2) * 2 : q_fp.size(2);
    TORCH_CHECK(num_q_tokens > 0 && q_fp.size(1) == 32 && head_dim == 128,
                "sparse MQA logits requires 32 heads and head_dim 128");
    TORCH_CHECK(q_sf.dim() == 2 && q_sf.size(0) == num_q_tokens && q_sf.size(1) == 32 &&
                    q_sf.scalar_type() == at::kInt && q_sf.is_contiguous(),
                "q_sf must be contiguous int32 [num_q_tokens, 32] (packed UE8M0)");
    TORCH_CHECK(kv_fp.dim() == 2 && kv_fp.size(0) > 0 && kv_fp.size(1) == q_fp.size(2) &&
                    kv_fp.scalar_type() == qk_dtype && kv_fp.is_contiguous(),
                "kv must be contiguous [num_kv_tokens, head_dim] with the same dtype as q");
    TORCH_CHECK(kv_sf.dim() == 1 && kv_sf.size(0) == kv_fp.size(0) &&
                    kv_sf.scalar_type() == at::kInt && kv_sf.is_contiguous(),
                "kv_sf must be contiguous int32 [num_kv_tokens] (packed UE8M0)");
    check_sparse_mqa_logits_weights(weights, num_q_tokens);
    TORCH_CHECK(metadata.dim() == 2 && metadata.size(0) == num_q_tokens &&
                    metadata.scalar_type() == at::kInt && metadata.stride(1) == 1,
                "metadata must come from get_sparse_mqa_logits_metadata");
    if (is_xe3p_arch()) {
        TORCH_CHECK(metadata.size(1) == kSparseMqaMetaHeader + num_max_sparse_blocks,
                    "metadata was built for a different num_max_sparse_blocks");
        return sparse_mqa_logits_xe3p(q_fp, q_sf, kv_fp, kv_sf, weights, metadata, is_fp4,
                                      num_max_sparse_blocks, sparse_block_kv, use_unaligned_ks);
    }
    TORCH_CHECK(false, "Sparse MQA logits is only supported on XE3P");
}

torch::Tensor get_paged_sparse_mqa_logits_metadata(
    const torch::Tensor& context_lens,
    const torch::Tensor& block_table,
    const torch::Tensor& indices,
    int64_t page_kv,
    const torch::Tensor& sparse_kv_block_indices,
    at::ScalarType qk_dtype,
    int64_t sparse_block_kv) {
    CHECK_DEVICE(context_lens);
    CHECK_DEVICE(block_table);
    CHECK_DEVICE(indices);
    CHECK_DEVICE(sparse_kv_block_indices);
    TORCH_CHECK(context_lens.device() == sparse_kv_block_indices.device() &&
                    block_table.device() == sparse_kv_block_indices.device() &&
                    indices.device() == sparse_kv_block_indices.device(),
                "get_paged_sparse_mqa_logits_metadata: all tensors must be on the same XPU device");
    at::DeviceGuard device_guard(sparse_kv_block_indices.device());
    TORCH_CHECK(is_xe3p_arch(sparse_kv_block_indices.device().index()),
                "get_paged_sparse_mqa_logits_metadata: requires an Xe3P (CRI) device");
    TORCH_CHECK(sparse_kv_block_indices.dim() == 2, "sparse_kv_block_indices must be [num_q_tokens, num_max_sparse_blocks]");
    const int64_t num_q_tokens = sparse_kv_block_indices.size(0);
    TORCH_CHECK(num_q_tokens > 0, "num_q_tokens must be positive");
    TORCH_CHECK(sparse_kv_block_indices.scalar_type() == at::kInt && sparse_kv_block_indices.is_contiguous(),
                "sparse_kv_block_indices must be contiguous torch.int32");
    TORCH_CHECK(context_lens.numel() == num_q_tokens && context_lens.scalar_type() == at::kInt &&
                    context_lens.is_contiguous(),
                "context_lens must be contiguous int32 [num_q_tokens]");
    TORCH_CHECK(block_table.dim() == 2 && block_table.size(0) == num_q_tokens && block_table.size(1) > 0 &&
                    block_table.scalar_type() == at::kInt && block_table.stride(1) == 1,
                "block_table must be int32 [num_q_tokens, max_pages] with stride(1) == 1");
    // Request ids only matter for query pairing, which this kernel does not do yet.
    TORCH_CHECK(indices.dim() == 1 && indices.size(0) == num_q_tokens && indices.scalar_type() == at::kInt,
                "indices must be int32 [num_q_tokens]");
    TORCH_CHECK(qk_dtype == at::kFloat8_e4m3fn || qk_dtype == at::kChar || qk_dtype == at::kByte,
                "qk_dtype must be torch.float8_e4m3fn or packed MXFP4 (torch.int8 / torch.uint8)");
    TORCH_CHECK(sparse_block_kv == 8 || sparse_block_kv == 16, "sparse_block_kv must be 8 or 16");
    TORCH_CHECK(page_kv > 0 && page_kv % sparse_block_kv == 0, "page_kv must be a positive multiple of sparse_block_kv");
    if (is_xe3p_arch()) {
        return get_paged_sparse_mqa_logits_metadata_xe3p(
            context_lens.view(-1), block_table, page_kv, sparse_kv_block_indices, sparse_block_kv);
    }
    TORCH_CHECK(false, "Sparse MQA logits is only supported on XE3P");
}

torch::Tensor fp8_fp4_paged_sparse_mqa_logits(
    const std::tuple<torch::Tensor, c10::optional<at::Tensor>>& q,
    const torch::Tensor& fused_kv_cache,
    const torch::Tensor& weights,
    const torch::Tensor& metadata,
    int64_t num_max_sparse_blocks,
    int64_t sparse_block_kv) {
    const auto& q_fp = std::get<0>(q);
    const auto& q_sf_opt = std::get<1>(q);
    TORCH_CHECK(q_sf_opt.has_value(), "sparse MQA logits requires q scale factors");
    const auto& q_sf = q_sf_opt.value();
    CHECK_DEVICE(q_fp);
    CHECK_DEVICE(q_sf);
    CHECK_DEVICE(fused_kv_cache);
    CHECK_DEVICE(weights);
    CHECK_DEVICE(metadata);
    TORCH_CHECK(q_sf.device() == q_fp.device() && fused_kv_cache.device() == q_fp.device() &&
                    weights.device() == q_fp.device() && metadata.device() == q_fp.device(),
                "fp8_fp4_paged_sparse_mqa_logits: all tensors must be on the same XPU device");
    at::DeviceGuard device_guard(q_fp.device());
    TORCH_CHECK(is_xe3p_arch(q_fp.device().index()),
                "fp8_fp4_paged_sparse_mqa_logits: requires an Xe3P (CRI) device");
    const bool is_fp4 = check_sparse_mqa_logits_args(q_fp, num_max_sparse_blocks, sparse_block_kv);
    TORCH_CHECK(q_fp.dim() == 4 && q_fp.is_contiguous(), "q must be contiguous [num_q_tokens, 1, heads, head_dim]");
    const int64_t num_q_tokens = q_fp.size(0);
    const int64_t elem_dim = q_fp.size(3);
    const int64_t heads = q_fp.size(2);
    const int64_t head_dim = is_fp4 ? elem_dim * 2 : elem_dim;
    TORCH_CHECK(num_q_tokens > 0 && q_fp.size(1) == 1 &&
                    (heads == 32 || (is_fp4 && heads == 4)) && head_dim == 128,
                "paged sparse MQA logits requires next_n 1, 4 or 32 heads and head_dim 128 (4 heads requires MXFP4)");
    TORCH_CHECK(q_sf.dim() == 3 && q_sf.size(0) == num_q_tokens && q_sf.size(1) == 1 && q_sf.size(2) == heads &&
                    q_sf.scalar_type() == at::kInt && q_sf.is_contiguous(),
                "q_sf must be contiguous int32 [num_q_tokens, 1, heads] (packed UE8M0)");
    TORCH_CHECK(fused_kv_cache.dim() == 4 && fused_kv_cache.size(0) > 0 && fused_kv_cache.size(2) == 1 &&
                    fused_kv_cache.size(3) == elem_dim + 4 && fused_kv_cache.scalar_type() == at::kByte,
                "fused_kv_cache must be uint8 [num_pages, page_kv, 1, head_dim_bytes + 4]");
    const int64_t page_kv = fused_kv_cache.size(1);
    TORCH_CHECK(page_kv > 0 && page_kv % sparse_block_kv == 0, "page_kv must be a positive multiple of sparse_block_kv");
    TORCH_CHECK(fused_kv_cache.stride(1) == elem_dim + 4 && fused_kv_cache.stride(3) == 1 &&
                    fused_kv_cache.stride(0) % 512 == 0 && fused_kv_cache.stride(0) <= std::numeric_limits<int>::max() &&
                    fused_kv_cache.stride(0) >= page_kv * (elem_dim + 4),
                "fused_kv_cache page stride must be a multiple of 512 bytes covering page_kv * (head_dim_bytes + 4)");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(fused_kv_cache.data_ptr()) % 64 == 0,
                "fused_kv_cache must be 64-byte aligned");
    check_sparse_mqa_logits_weights(weights, num_q_tokens, heads);
    TORCH_CHECK(metadata.dim() == 2 && metadata.size(0) == num_q_tokens &&
                    metadata.scalar_type() == at::kInt && metadata.stride(1) == 1 && metadata.stride(0) % 2 == 0,
                "metadata must come from get_paged_sparse_mqa_logits_metadata");
    if (is_xe3p_arch()) {
        TORCH_CHECK(metadata.size(1) == kSparseMqaMetaHeader + 2 * num_max_sparse_blocks,
                    "metadata was built for a different num_max_sparse_blocks");
        return sparse_mqa_logits_xe3p(q_fp.view({num_q_tokens, heads, elem_dim}), q_sf.view({num_q_tokens, heads}),
                                      fused_kv_cache, torch::Tensor(), weights, metadata, is_fp4,
                                      num_max_sparse_blocks, sparse_block_kv, /*use_unaligned_ks=*/false,
                                      /*is_paged=*/true);
    }
    TORCH_CHECK(false, "Sparse MQA logits is only supported on XE3P");
}

} // namespace FLASH_NAMESPACE
