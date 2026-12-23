/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// Full-FP8 QSA from PR #244, alongside the existing BF16-query kernels.
#include <cmath>
#include <cstdint>

#include "qsa_fp8.h"
#include "qsa_kernel_traits.h"

namespace FLASH_NAMESPACE {

namespace {
bool aligned64(const at::Tensor &t) {
  return reinterpret_cast<uintptr_t>(t.const_data_ptr()) % 64 == 0;
}

template <int HeadDim>
void dispatch_fp8(int64_t ratio, const QsaFp8Params &params) {
  DISPATCH_QSA_HEAD_GROUP_NUM(ratio, HEAD_GROUP_NUM, [&] {
    if constexpr (HEAD_GROUP_NUM == 3 || HEAD_GROUP_NUM == 6 ||
                  HEAD_GROUP_NUM == 12 || HEAD_GROUP_NUM == 16) {
      run_qsa_fp8_sparse_prefill<QsaSparseAttnTraits<HeadDim, HEAD_GROUP_NUM>>(
          params);
    } else {
      TORCH_CHECK(false, "qsa_fp8_sparse_prefill does not support head group ",
                  HEAD_GROUP_NUM);
    }
  });
}
} // namespace

at::Tensor qsa_full_fp8_paged_attention(
    const at::Tensor &q, const at::Tensor &k_cache, const at::Tensor &v_cache,
    const at::Tensor &indices, const at::Tensor &table,
    const at::Tensor &token_to_req, std::optional<double> sm_scale,
    std::optional<at::Tensor> out, std::optional<double> q_scale,
    std::optional<double> k_scale, std::optional<double> v_scale) {
  for (const auto *t : {&k_cache, &v_cache, &indices, &table, &token_to_req})
    TORCH_CHECK(t->device() == q.device(), "all QSA operands must be on q's device");
  TORCH_CHECK(q.dim() == 3 && k_cache.dim() == 4 &&
                  v_cache.sizes() == k_cache.sizes(),
              "q must be [rows, heads, dim] and K/V must have matching "
              "[pages, page_size, kv_heads, dim] shapes");
  TORCH_CHECK(q.scalar_type() == at::kFloat8_e4m3fn &&
                  k_cache.scalar_type() == at::kFloat8_e4m3fn &&
                  v_cache.scalar_type() == at::kFloat8_e4m3fn,
              "full-FP8 QSA requires float8_e4m3fn Q/K/V");
  TORCH_CHECK(q_scale && k_scale && v_scale,
              "FP8 QSA requires q_scale, k_scale and v_scale");
  TORCH_CHECK(std::isfinite(*q_scale) && *q_scale > 0.0 &&
                  std::isfinite(*k_scale) && *k_scale > 0.0 &&
                  std::isfinite(*v_scale) && *v_scale > 0.0,
              "FP8 QSA scales must be finite and positive");
  const int64_t rows = q.size(0), dim = q.size(2);
  const int64_t kv_heads = k_cache.size(2), page = k_cache.size(1);
  TORCH_CHECK(dim == 64 || dim == 128 || dim == 256,
              "FP8 QSA supports head_dim 64/128/256");
  TORCH_CHECK(k_cache.size(3) == dim && kv_heads > 0 &&
                  q.size(1) > 0 && q.size(1) % kv_heads == 0,
              "FP8 QSA head shape mismatch");
  const int64_t ratio = q.size(1) / kv_heads;
  TORCH_CHECK(ratio == 3 || ratio == 6 || ratio == 12 || ratio == 16,
              "FP8 QSA supports 3/6/12/16 query heads per KV head");
  TORCH_CHECK(indices.dim() == 2 && indices.size(0) == rows &&
                  table.dim() == 2 && token_to_req.dim() == 1 &&
                  token_to_req.size(0) == rows,
              "FP8 QSA index metadata shape mismatch");
  TORCH_CHECK(indices.scalar_type() == at::kInt &&
                  table.scalar_type() == at::kInt &&
                  token_to_req.scalar_type() == at::kInt,
              "FP8 QSA indices, block_table and token_to_req must be int32");
  TORCH_CHECK(indices.stride(1) == 1 && table.stride(1) == 1 &&
                  token_to_req.stride(0) == 1 && q.stride(2) == 1 &&
                  k_cache.stride(3) == 1 && v_cache.strides() == k_cache.strides(),
              "FP8 QSA operands must be contiguous in their inner dimensions");
  TORCH_CHECK(page > 0 && page <= (int64_t{1} << 16) &&
                  k_cache.size(0) * page < (int64_t{1} << 24) &&
                  k_cache.stride(0) == page * k_cache.stride(1) &&
                  k_cache.stride(1) % 64 == 0 &&
                  k_cache.stride(1) <= (int64_t{1} << 24) &&
                  k_cache.stride(2) % 32 == 0 &&
                  aligned64(k_cache) && aligned64(v_cache),
              "FP8 QSA requires contiguous pages, aligned KV rows, "
              "page_size <= 65536 and fewer than 2^24 physical tokens");
  TORCH_CHECK(aligned64(q) && q.stride(0) % 64 == 0 &&
                  q.stride(1) % 64 == 0 && q.stride(1) >= dim,
              "FP8 QSA needs 64B-aligned q rows and heads");
  auto output = out.has_value()
                    ? out.value()
                    : at::empty(q.sizes(), q.options().dtype(at::kBFloat16));
  TORCH_CHECK(output.device() == q.device() && output.sizes() == q.sizes() &&
                  output.scalar_type() == at::kBFloat16 &&
                  output.stride(2) == 1 && output.stride(1) >= dim &&
                  aligned64(output) && (output.stride(0) * 2) % 64 == 0 &&
                  (output.stride(1) * 2) % 64 == 0,
              "FP8 QSA needs bf16 out matching q with 64B-aligned rows and heads");
  if (rows == 0)
    return output;

  QsaFp8Params p{};
  p.q_ptr = q.const_data_ptr();
  p.k_cache = k_cache.const_data_ptr();
  p.v_cache = v_cache.const_data_ptr();
  p.idx_ptr = indices.const_data_ptr<int32_t>();
  p.bt_ptr = table.const_data_ptr<int32_t>();
  p.t2r_ptr = token_to_req.const_data_ptr<int32_t>();
  p.o_ptr = output.data_ptr();
  p.sq_n = q.stride(0), p.sq_h = q.stride(1);
  p.so_n = output.stride(0), p.so_h = output.stride(1);
  p.sidx_r = indices.stride(0), p.sbt_r = table.stride(0);
  p.skv_p = k_cache.stride(1), p.skv_h = k_cache.stride(2);
  p.page_magic = ((uint64_t{1} << 40) + uint64_t(page) - 1) / uint64_t(page);
  p.sm_scale_log2 = float(sm_scale.value_or(1.0 / std::sqrt(double(dim)))) *
                    1.4426950408889634f;
  p.q_scale = float(*q_scale), p.k_scale = float(*k_scale), p.v_scale = float(*v_scale);
  p.num_tokens = int(k_cache.size(0) * page);
  p.page_size = int(page), p.num_kv_heads = int(kv_heads);
  p.topk = int(indices.size(1)), p.rows = int(rows);
  p.num_requests = int(table.size(0)), p.page_table_width = int(table.size(1));
  p.num_pages = int(k_cache.size(0));
  if (dim == 64)
    dispatch_fp8<64>(ratio, p);
  else if (dim == 128)
    dispatch_fp8<128>(ratio, p);
  else
    dispatch_fp8<256>(ratio, p);
  return output;
}

} // namespace FLASH_NAMESPACE
