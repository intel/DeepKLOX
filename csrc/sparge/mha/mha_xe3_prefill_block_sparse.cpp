/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Block-sparse XE3 MHA prefill: Python-facing entry point and tile query.
 *
 * Varlen packed Q/K/V ([total, H, D]); each (batch, q head, BLK_Q query block)
 * row attends only the route K blocks listed in its metadata row (see
 * csrc/sparge/block_sparse_ktile.hpp). Non-paged, non-local, no sink.
 *
 * The kernels live under csrc/sparge/mha/; nothing here touches the dense FMHA
 * sources.
 **************************************************************************************************/
#include <torch/extension.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/xpu/XPUStream.h>
#include <cmath>

#include "namespace_config.h"
#include "flash.h"
#include "utils.h"

#include "sparge/mha/sparge_mha_launcher.hpp"

namespace {

template <class Fn>
void dispatch_head_dim_causal(int64_t head_dim, bool is_causal, Fn&& fn) {
  auto with_causal = [&](auto head_dim_c) {
    if (is_causal) {
      fn(head_dim_c, std::true_type{});
    } else {
      fn(head_dim_c, std::false_type{});
    }
  };
  switch (head_dim) {
    case 64:
      with_causal(std::integral_constant<int, 64>{});
      break;
    case 128:
      with_causal(std::integral_constant<int, 128>{});
      break;
    default:
      TORCH_CHECK(false, "mha_xe3_prefill_block_sparse supports head_dim 64 or "
                  "128 (got ", head_dim, ")");
  }
}

void check_int32_xpu(const at::Tensor& t, at::Device device, char const* name) {
  TORCH_CHECK(t.is_xpu() && t.device() == device &&
                  t.scalar_type() == at::kInt && t.is_contiguous(),
              "mha_xe3_prefill_block_sparse: ", name,
              " must be a contiguous int32 tensor on Q's device");
}

}  // namespace

namespace FLASH_NAMESPACE {

std::vector<int64_t> mha_xe3_prefill_block_shape(int64_t head_dim,
                                                 bool is_causal) {
  std::vector<int64_t> shape;
  dispatch_head_dim_causal(head_dim, is_causal, [&](auto d, auto c) {
    shape = deepklox::sparge::mha::block_shape<decltype(d)::value,
                                               decltype(c)::value>();
  });
  return shape;
}

void mha_xe3_prefill_block_sparse_fwd(const at::Tensor& q,
                                      const at::Tensor& k,
                                      const at::Tensor& v,
                                      at::Tensor& out,
                                      at::Tensor& softmax_lse,
                                      const at::Tensor& cu_seqlens_q,
                                      const at::Tensor& cu_seqlens_k,
                                      int64_t max_seqlen_q,
                                      int64_t max_seqlen_k,
                                      const at::Tensor& index,
                                      const at::Tensor& count,
                                      int64_t k_block_size,
                                      double sm_scale,
                                      bool is_causal) {
  char const* op = "mha_xe3_prefill_block_sparse";
  TORCH_CHECK(is_xe3p_arch(q.device().index()), op, " requires an Xe3P device");
  TORCH_CHECK(q.is_xpu() && k.device() == q.device() &&
                  v.device() == q.device() && out.device() == q.device(),
              op, ": q, k, v and out must be on the same XPU device");
  auto const dtype = q.scalar_type();
  TORCH_CHECK(dtype == at::kBFloat16 || dtype == at::kHalf, op,
              " supports bf16 or fp16 inputs");
  TORCH_CHECK(k.scalar_type() == dtype && v.scalar_type() == dtype &&
                  out.scalar_type() == dtype,
              op, ": q, k, v and out must share one dtype");
  TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3 && out.dim() == 3,
              op, " expects packed varlen [total, H, D] tensors");
  TORCH_CHECK(q.stride(-1) == 1 && k.stride(-1) == 1 && v.stride(-1) == 1 &&
                  out.stride(-1) == 1,
              op, ": head_dim must be contiguous");
  TORCH_CHECK(out.sizes() == q.sizes(), op, ": out must match q's sizes");
  TORCH_CHECK(k.sizes() == v.sizes(), op, ": k and v must share sizes");
  int const head_size = int(q.size(2));
  TORCH_CHECK(k.size(2) == head_size, op, ": q and k head_dim differ");
  int const num_heads_q = int(q.size(1));
  int const num_heads_kv = int(k.size(1));
  TORCH_CHECK(num_heads_kv > 0 && num_heads_q % num_heads_kv == 0, op,
              ": num_heads_q must be divisible by num_heads_kv");
  check_int32_xpu(cu_seqlens_q, q.device(), "cu_seqlens_q");
  check_int32_xpu(cu_seqlens_k, q.device(), "cu_seqlens_k");
  TORCH_CHECK(cu_seqlens_q.dim() == 1 && cu_seqlens_q.numel() >= 2 &&
                  cu_seqlens_k.sizes() == cu_seqlens_q.sizes(),
              op, ": cu_seqlens_q/k must be [B + 1]");
  int const batch_size = int(cu_seqlens_q.numel() - 1);
  TORCH_CHECK(max_seqlen_q > 0 && max_seqlen_k > 0, op,
              ": max_seqlen_q/k must be positive");
  TORCH_CHECK(softmax_lse.is_xpu() && softmax_lse.device() == q.device() &&
                  softmax_lse.scalar_type() == at::kFloat &&
                  softmax_lse.is_contiguous() && softmax_lse.dim() == 2 &&
                  softmax_lse.size(0) == q.size(0) &&
                  softmax_lse.size(1) == num_heads_q,
              op, ": softmax_lse must be contiguous float32 [total_q, Hq]");

  auto const shape = mha_xe3_prefill_block_shape(head_size, is_causal);
  int64_t const blk_q = shape[0], blk_k = shape[1];
  int const tile_shift = deepklox::block_sparse::tile_shift_of(k_block_size, blk_k);
  TORCH_CHECK(tile_shift >= 0, op,
              ": k_block_size must be ", blk_k, " times a power of two (got ",
              k_block_size, ")");
  int64_t const num_q_blocks = (max_seqlen_q + blk_q - 1) / blk_q;
  check_int32_xpu(index, q.device(), "index");
  check_int32_xpu(count, q.device(), "count");
  TORCH_CHECK(index.dim() == 4 && index.size(0) == batch_size &&
                  index.size(1) == num_heads_q &&
                  index.size(2) == num_q_blocks && index.size(3) > 0,
              op, ": index must be int32 [", batch_size, ", ", num_heads_q,
              ", ", num_q_blocks, ", max_blocks>0]");
  TORCH_CHECK(count.dim() == 3 && count.size(0) == batch_size &&
                  count.size(1) == num_heads_q &&
                  count.size(2) == num_q_blocks,
              op, ": count must be int32 [", batch_size, ", ", num_heads_q,
              ", ", num_q_blocks, "]");

  double const scale =
      sm_scale > 0 ? sm_scale : 1.0 / std::sqrt(double(head_size));

  Flash_mha_params params{};
  params.q = q.data_ptr();
  params.k_cache = k.data_ptr();
  params.v_cache = v.data_ptr();
  params.out = out.data_ptr();
  params.block_table = nullptr;
  params.cu_seqlens_q = cu_seqlens_q.data_ptr();
  params.cu_seqlens_k = cu_seqlens_k.data_ptr();
  params.seqlens_k = nullptr;
  params.max_queries = int(max_seqlen_q);
  params.max_keys = int(max_seqlen_k);
  params.total_seqlen_q = int(q.size(0));
  params.total_seqlen_k = int(k.size(0));
  params.sm_scale = float(scale);
  params.sm_scale_log2 = float(scale * LOG_2_E);
  params.sm_sink = nullptr;
  params.batch_size = batch_size;
  params.num_heads_q = num_heads_q;
  params.num_heads_k = num_heads_kv;
  params.head_size = head_size;
  params.v_head_size = head_size;
  params.is_varlen_q = true;
  params.is_varlen_k = true;
  params.is_paged = false;
  params.num_kv_splits = 1;
  params.softmax_lse = softmax_lse.data_ptr();
  params.lse_stride = num_heads_q;
  params.q_stride_seq = q.stride(0);
  params.q_stride_heads = q.stride(1);
  params.o_stride_seq = out.stride(0);
  params.o_stride_heads = out.stride(1);
  params.k_stride_seq = k.stride(0);
  params.k_stride_heads = k.stride(1);
  params.v_stride_seq = v.stride(0);
  params.v_stride_heads = v.stride(1);

  deepklox::block_sparse::SparseKVParams sparse{};
  sparse.index = index.data_ptr<int>();
  sparse.count = count.data_ptr<int>();
  sparse.max_blocks = int(index.size(3));
  sparse.num_q_blocks = int(num_q_blocks);
  sparse.tile_shift = tile_shift;

  c10::DeviceGuard device_guard(q.device());
  sycl::queue& queue = c10::xpu::getCurrentXPUStream(q.get_device()).queue();
  auto const byte_options = q.options().dtype(at::kByte);
  dispatch_head_dim_causal(head_size, is_causal, [&](auto d, auto c) {
    constexpr int kHeadDim = decltype(d)::value;
    constexpr bool kCausal = decltype(c)::value;
    auto const run = [&](auto elem) {
      deepklox::sparge::mha::run_block_sparse_prefill<
          decltype(elem), kHeadDim, kCausal>(queue, params, sparse,
                                             byte_options);
    };
    if (dtype == at::kHalf) {
      run(cutlass::half_t{});
      return;
    }
    run(cutlass::bfloat16_t{});
  });
}

}  // namespace FLASH_NAMESPACE
