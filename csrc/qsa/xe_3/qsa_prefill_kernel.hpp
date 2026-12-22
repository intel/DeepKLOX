/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// Qwen sparse attention (QSA) -- prefill kernel for Xe3P (bf16 and fp8 KV).
//
// One sub-group owns one (query row, KV head) with all HeadGroupNum heads in
// registers (512-GRF mode) and walks the row's whole selection in one pass;
// there is no split and no merge.  Rows are plentiful in a prefill, so the
// grid fills the machine row by row.  See qsa_attn_common.hpp for the
// per-tile data flow.

#pragma once

#include "cutlass/fast_math.h"
#include "qsa_attn_common.hpp"
#include "qsa_sort_blocks.hpp"
#include "qsa_mxfp4_bdpas.hpp"

namespace FLASH_NAMESPACE {

namespace qsa_attn {

// Independent sub-groups (rows) per work-group; the work-group is only a
// launch container.  kPrefillBlockSubgroups: bf16 block selections.
inline constexpr int kPrefillSubgroups = 4;
inline constexpr int kPrefillBlockSubgroups = 16;
// The O accumulator alone is 12 heads x 256 fp32 per sub-group.
inline constexpr int kPrefillGrfSize = 512;

template <int HeadGroupNum, class ElementKV, bool Blocks = false>
class qsa_prefill_kernel_t {
public:
  static constexpr bool kBf16 = std::is_same_v<ElementKV, cutlass::bfloat16_t>;
  using Attn = RowAttn<HeadGroupNum, ElementKV>;
  // Block selections on bf16 split token ids into pages with host-precomputed
  // FastDivmod constants.
  static constexpr bool kFastDiv = kBf16 && Blocks;
  static constexpr int N_SG =
      kFastDiv ? kPrefillBlockSubgroups : kPrefillSubgroups;
  static constexpr int threads_per_wg = N_SG * kSubgroupSize;
  static constexpr int SharedStorageSize = kScratchBytes;
  using Params =
      std::conditional_t<Blocks, QsaSparseAttnBlockParams, QsaSparseAttnParams>;

  CUTLASS_DEVICE
  void operator()(const Params &p, char * /*smem_buf*/) const {
#ifdef __SYCL_DEVICE_ONLY__
    // The sub-group index is uniform, which keeps the row's metadata scalar.
    const int sg_id = int(sycl::ext::oneapi::this_work_item::get_sub_group()
                              .get_group_linear_id());
    const int row = int(BlockIdxX()) * N_SG + sg_id;
    const int kvh = int(BlockIdxY());
    if (row >= p.rows) // uniform per sub-group; no group barrier follows
      return;
    const int head0 = kvh * HeadGroupNum;

    Attn attn;
    attn.init(reinterpret_cast<const uint16_t *>(p.q_ptr) +
                  int64_t(row) * p.sq_n + int64_t(head0) * p.sq_h,
              p.sq_h);
    const int req = p.t2r_ptr[row];
    const bool req_ok = req >= 0 && req < p.num_requests;
    auto sel = selection(p, row);
    if constexpr (Blocks) {
      // A row that selects block_topk complete blocks walks them in ascending
      // order, from its (KV head, row) slice of the sorted scratch: written and
      // read by this sub-group only.
      if (p.sorted_ptr != nullptr &&
          (sel.expanded >> sel.ratio_shift) == p.block_topk) {
        int32_t *sorted =
            p.sorted_ptr + (int64_t(kvh) * p.rows + row) * p.block_topk;
        sort_blocks(sel.idx, p.block_topk, sorted);
        sel.idx = sorted;
      }
    }
    // Keep 4 K loads in flight (ShortK): prefill uses the shorter load
    // schedule instead of issuing all 16 loads before the first DPAS.
    attend_tiles<Attn, kFastDiv, /*ShortK=*/true>(
        attn, p, sel, p.bt_ptr + int64_t(req_ok ? req : 0) * p.sbt_r, req_ok,
        int64_t(kvh) * p.skv_h, /*first=*/0, /*stride=*/1);
    attn.store_out(reinterpret_cast<uint16_t *>(p.o_ptr) +
                       int64_t(row) * p.so_n + int64_t(head0) * p.so_h,
                   p.so_h, p.o_scale,
                   p.g_ptr != nullptr
                       ? reinterpret_cast<const uint16_t *>(p.g_ptr) +
                             int64_t(row) * p.sg_n + int64_t(head0) * p.sg_h
                       : nullptr,
                   p.sg_h, p.round_before_gate);
#endif
  }
};

template <int HeadGroupNum, class ElementKV, bool Blocks = false>
void launch_prefill(const QsaSparseAttnParams &p) {
  using Kernel = qsa_prefill_kernel_t<HeadGroupNum, ElementKV, Blocks>;
  const int blocks = (p.rows + Kernel::N_SG - 1) / Kernel::N_SG;
  if constexpr (Kernel::kFastDiv) {
    auto bp = static_cast<const QsaSparseAttnBlockParams &>(p);
    const cutlass::FastDivmod divmod(p.page_size);
    bp.page_multiplier = divmod.multiplier;
    bp.page_divisor_shift = divmod.shift_right;
    launch_kernel<Kernel, kPrefillGrfSize>(
        bp, compat::dim3(blocks, p.num_kv_heads, 1));
  } else {
    launch_kernel<Kernel, kPrefillGrfSize>(
        static_cast<const typename Kernel::Params &>(p),
        compat::dim3(blocks, p.num_kv_heads, 1));
  }
}

} // namespace qsa_attn

template <class KERNEL_TRAITS>
void run_qsa_prefill_bf16(const QsaSparseAttnParams &p) {
  constexpr int G = KERNEL_TRAITS::HEAD_GROUP_NUM;
  if (p.blocks)
    qsa_attn::launch_prefill<G, cutlass::bfloat16_t, true>(p);
  else
    qsa_attn::launch_prefill<G, cutlass::bfloat16_t>(p);
}

template <class KERNEL_TRAITS>
void run_qsa_prefill_fp8(const QsaSparseAttnParams &p) {
  constexpr int G = KERNEL_TRAITS::HEAD_GROUP_NUM;
  if (p.blocks)
    qsa_attn::launch_prefill<G, cutlass::float_e4m3_t, true>(p);
  else
    qsa_attn::launch_prefill<G, cutlass::float_e4m3_t>(p);
}

template <class KERNEL_TRAITS>
void run_qsa_prefill_mxfp4(const QsaSparseAttnParams &p) {
  constexpr int G = KERNEL_TRAITS::HEAD_GROUP_NUM;
  if (qsa_mxfp4_bdpas::maybe_run_prefill<G>(p)) return;
  if (p.blocks)
    qsa_attn::launch_prefill<G, qsa_attn::Mxfp4Element, true>(p);
  else
    qsa_attn::launch_prefill<G, qsa_attn::Mxfp4Element>(p);
}

} // namespace FLASH_NAMESPACE
