/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#include <algorithm>
#include <cstdint>

#include <sycl/sycl.hpp>
#include "../../register_policy.h"
#include <torch/all.h>

#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/device_kernel.h"
#include "cute/util/compat/device.hpp"
#include "cute/util/compat/dims.hpp"
#include "cute/util/compat/launch_policy.hpp"

#include "../../namespace_config.h"
#include "../../utils.h"
#include "../sparse_mqa_logits.h"
#include "sparse_mqa_logits_kernel.hpp"

namespace FLASH_NAMESPACE {

namespace {

// 16-token units per subgroup: enough subgroups to fill the machine a few times
// over, but long ranges so the per-subgroup Q/scale/weight prologue is amortized.
int64_t choose_units_per_sg(const sycl::queue& queue, int64_t rows, int64_t units_per_row) {
  const int64_t hw_threads =
      int64_t(queue.get_device().get_info<sycl::info::device::max_compute_units>()) * 4;
  int64_t ups = cute::ceil_div(rows * units_per_row, 4 * hw_threads);
  ups = std::clamp<int64_t>(ups, 8, 256);
  ups = std::min<int64_t>(ups, units_per_row);
  return (ups + 1) / 2 * 2;
}

template <class Kernel>
void launch_sparse_mqa_logits(sycl::queue& queue, typename Kernel::Params const& params) {
  const int64_t units_per_row = int64_t(params.S) * Kernel::kSbk / Kernel::kUnit;
  const int wg_x = static_cast<int>(
      cute::ceil_div(units_per_row, int64_t(Kernel::kSubgroups) * params.blocks_per_sg));
  const auto sycl_block = compat::dim3(1, Kernel::threads_per_wg, 1);
  const auto sycl_grid = compat::dim3(wg_x, params.rows, 1);
  compat::experimental::launch_properties launch_props{
      sycl::ext::oneapi::experimental::work_group_scratch_size(0)};
  compat::experimental::kernel_properties kernel_props{
      sycl::ext::oneapi::experimental::sub_group_size<cute::intel::sg_size>,
      DEEPKLOX_GRF_PROP(512)};
  compat::experimental::launch_policy policy{sycl_grid, sycl_block, launch_props, kernel_props};
  compat::experimental::launch<cutlass::device_kernel<Kernel>, Kernel>(policy, queue, params);
}

}  // namespace

torch::Tensor get_sparse_mqa_logits_metadata_xe3p(
    const torch::Tensor& cu_seqlen_ks,
    const torch::Tensor& cu_seqlen_ke,
    int64_t num_kv_tokens,
    const torch::Tensor& sparse_kv_block_indices,
    int64_t sparse_block_kv,
    bool use_unaligned_ks) {
  const int64_t rows = sparse_kv_block_indices.size(0);
  const int64_t S = sparse_kv_block_indices.size(1);
  // DeepGEMM rule: n_valid = min(S, ceil((kend - kb) / sbk)) with ks/ke clamped to [0, num_kv].
  auto kb = cu_seqlen_ks.clamp(0, num_kv_tokens);
  auto kend = torch::maximum(kb, cu_seqlen_ke.clamp(0, num_kv_tokens));
  auto n_valid = torch::div(kend - kb + (sparse_block_kv - 1), sparse_block_kv, "floor").clamp_max(S);
  auto offset = use_unaligned_ks ? kb.remainder(sparse_block_kv) : torch::zeros_like(kb);

  auto metadata = torch::zeros({rows, kSparseMqaMetaHeader + S}, sparse_kv_block_indices.options());
  metadata.select(1, 0).copy_(n_valid);
  metadata.select(1, 1).copy_(offset);
  // Base tile of the row's KV surface (block-2D surfaces are limited to 2^24 rows).
  metadata.select(1, 2).copy_(torch::div(kb, sparse_block_kv, "floor"));
  metadata.select(1, 3).fill_(sparse_mqa_meta_tag(sparse_block_kv, use_unaligned_ks, /*is_paged=*/false));
  metadata.narrow(1, kSparseMqaMetaHeader, S).copy_(sparse_kv_block_indices);
  return metadata;
}

torch::Tensor get_paged_sparse_mqa_logits_metadata_xe3p(
    const torch::Tensor& context_lens,
    const torch::Tensor& block_table,
    int64_t page_kv,
    const torch::Tensor& sparse_kv_block_indices,
    int64_t sparse_block_kv) {
  const int64_t rows = sparse_kv_block_indices.size(0);
  const int64_t S = sparse_kv_block_indices.size(1);
  // Blocks are context-relative: ks = 0, ke = context_len.
  auto num_blocks = torch::div(context_lens.clamp_min(0) + (sparse_block_kv - 1), sparse_block_kv, "floor");
  auto n_valid = num_blocks.clamp_max(S);
  // Resolve logical block -> (page, row in page). Padding entries are clamped into the
  // context so every pair is in range (the kernel never loads past n_valid anyway).
  auto logical = torch::minimum(sparse_kv_block_indices.clamp_min(0),
                                (num_blocks - 1).clamp_min(0).unsqueeze(1));
  auto token = logical * sparse_block_kv;
  // Blocks past the end of the block table get page -1 (reported as NaN by the kernel).
  auto slot = torch::div(token, page_kv, "floor");
  auto in_table = slot < block_table.size(1);
  auto page = torch::where(in_table, block_table.gather(1, slot.clamp_max(block_table.size(1) - 1).to(torch::kLong)), -1);
  auto page_row = token.remainder(page_kv);

  auto metadata = torch::zeros({rows, kSparseMqaMetaHeader + 2 * S}, sparse_kv_block_indices.options());
  metadata.select(1, 0).copy_(n_valid);
  metadata.select(1, 3).fill_(sparse_mqa_meta_tag(sparse_block_kv, /*use_unaligned_ks=*/false, /*is_paged=*/true));
  auto pairs = metadata.narrow(1, kSparseMqaMetaHeader, 2 * S).view({rows, S, 2});
  pairs.select(2, 0).copy_(page);
  pairs.select(2, 1).copy_(page_row);
  return metadata;
}

torch::Tensor sparse_mqa_logits_xe3p(
    const torch::Tensor& q,
    const torch::Tensor& q_sf,
    const torch::Tensor& kv,
    const torch::Tensor& kv_sf,
    const torch::Tensor& weights,
    const torch::Tensor& metadata,
    bool is_fp4,
    int64_t num_max_sparse_blocks,
    int64_t sparse_block_kv,
    bool use_unaligned_ks,
    bool is_paged) {
  const int64_t rows = q.size(0);
  // Paged: kv is the fused cache [pages, page_kv, 1, D + 4] (uint8).
  const int64_t num_kv = is_paged ? 0 : kv.size(0);
  const int64_t num_output_tokens = num_max_sparse_blocks * sparse_block_kv;
  // DeepGEMM pads the logits row stride to 1 KB; keeps the 64 B pair stores aligned.
  const int64_t logits_stride = cute::ceil_div(num_output_tokens, int64_t(512)) * 512;
  auto logits = torch::empty({rows, logits_stride}, q.options().dtype(torch::kBFloat16))
                    .narrow(1, 0, num_output_tokens);

  auto& queue = c10::xpu::getCurrentXPUStream().queue();
  sparse_mqa::SparseMqaLogitsParams params{
      /*q=*/reinterpret_cast<const uint8_t*>(q.data_ptr()),
      /*q_sf=*/q_sf.data_ptr<int32_t>(),
      /*kv=*/reinterpret_cast<const uint8_t*>(kv.data_ptr()),
      /*kv_sf=*/is_paged ? nullptr : kv_sf.data_ptr<int32_t>(),
      /*weights=*/reinterpret_cast<const cutlass::bfloat16_t*>(weights.data_ptr()),
      /*indices=*/metadata.data_ptr<int32_t>() + kSparseMqaMetaHeader,
      /*row_meta=*/metadata.data_ptr<int32_t>(),
      /*out=*/reinterpret_cast<cutlass::bfloat16_t*>(logits.data_ptr()),
      /*rows=*/static_cast<int>(rows),
      /*num_kv=*/static_cast<int>(num_kv),
      /*S=*/static_cast<int>(num_max_sparse_blocks),
      /*blocks_per_sg=*/static_cast<int>(choose_units_per_sg(queue, rows, num_output_tokens / 16)),
      /*q_row_stride=*/q.stride(0) * q.element_size(),
      /*q_sf_row_stride=*/q_sf.stride(0),
      /*w_row_stride=*/weights.stride(0),
      /*idx_row_stride=*/metadata.stride(0),
      /*out_row_stride=*/logits_stride,
      /*meta_row_stride=*/metadata.stride(0),
      /*page_kv=*/is_paged ? static_cast<int>(kv.size(1)) : 0,
      /*num_pages=*/is_paged ? static_cast<int>(kv.size(0)) : 0,
      /*page_stride=*/is_paged ? kv.stride(0) : 0,
      /*meta_tag=*/sparse_mqa_meta_tag(sparse_block_kv, use_unaligned_ks, is_paged)};

  auto dispatch_paged = [&](auto sbk, auto paged) {
    constexpr int kSbk = decltype(sbk)::value;
    constexpr bool kPaged = decltype(paged)::value;
    if (is_fp4) {
      if constexpr (kPaged) {
        if (q.size(1) == 4) {
          launch_sparse_mqa_logits<sparse_mqa::SparseMqaLogitsKernel<cutlass::float_e2m1_t, kSbk, true, 2, 4, 4>>(queue, params);
          return;
        }
      }
      launch_sparse_mqa_logits<sparse_mqa::SparseMqaLogitsKernel<cutlass::float_e2m1_t, kSbk, kPaged>>(queue, params);
    } else {
      launch_sparse_mqa_logits<sparse_mqa::SparseMqaLogitsKernel<cutlass::float_e4m3_t, kSbk, kPaged>>(queue, params);
    }
  };
  auto dispatch = [&](auto sbk) {
    if (is_paged) {
      dispatch_paged(sbk, cute::true_type{});
    } else {
      dispatch_paged(sbk, cute::false_type{});
    }
  };
  if (sparse_block_kv == 16) {
    dispatch(cute::Int<16>{});
  } else {
    TORCH_CHECK(sparse_block_kv == 8, "sparse_mqa_logits_xe3p: sparse_block_kv must be 8 or 16");
    dispatch(cute::Int<8>{});
  }
  return logits;
}

} // namespace FLASH_NAMESPACE
