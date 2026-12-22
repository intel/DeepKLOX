/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Fold passes of the transposed-QK FMHA (FoldPass 1 / 2) for the fused
 * sageattn_v3 call, in their own TU: they get their own device module, which
 * keeps IGC's code for the other v3_pure kernels as it is without them.
 **************************************************************************************************/
#include "sageattn_v3_pure_common.hpp"

namespace FLASH_NAMESPACE {
namespace sage_v3_pure {

template <bool AssumeAlignedK, typename OutputElement>
void tqk_attn_fold(const PurePrep &prep, sycl::queue &queue,
                   OutputElement *output, int heads, int sequence_q,
                   int sequence_kv, int device_id, float *lse_ptr) {
  // In order on this queue: the pre-pass writes the skip flags and lists the
  // skipped heads, pass 1 appends the sub-groups it cannot handle, the wrap
  // guard appends to the list, the listed quantizer reads it and writes
  // q_plain rows, pass 2 reads all of it. fold_count: the list's count per
  // head, then the count the pre-pass and pass 1 reached (the wrap guard reads
  // that one, as its own appends grow the first). Allocated per call.
  auto const int_options = prep.q_quant.options().dtype(at::kInt);
  int const capacity = cute::ceil_div(sequence_q, 256) * kTqkFoldSubGroups;
  at::Tensor fold_list = at::empty({int64_t(capacity) * heads}, int_options);
  at::Tensor fold_count = at::zeros({2 * heads}, int_options);
  at::Tensor fold_skip = at::empty({heads}, int_options);
  tqk_fold_predict(prep, queue, heads, sequence_q, sequence_kv,
                   fold_list.data_ptr<int>(), fold_count.data_ptr<int>(),
                   fold_skip.data_ptr<int>(), capacity);
  tqk_attn<256, AssumeAlignedK, OutputElement, 1>(
      prep, queue, output, heads, sequence_q, sequence_kv, device_id, lse_ptr,
      fold_list.data_ptr<int>(), fold_count.data_ptr<int>(),
      fold_skip.data_ptr<int>());
  tqk_fold_guard(prep, queue, heads, sequence_q, fold_list.data_ptr<int>(),
                 fold_count.data_ptr<int>(), fold_count.data_ptr<int>() + heads,
                 capacity);
  using Types = PureTypes<256, true>;
  int const padded_sequence_q = prep.padded_sequence_q;
  constexpr int kScaleGroups = kHeadDim / kGroupSize;
  ::deepklox::sageattn::pure::tqk::quantize_q_rows_listed(
      queue,
      reinterpret_cast<typename Types::ElementQ *>(
          prep.q_plain.data_ptr<uint8_t>()),
      reinterpret_cast<bfloat16_t const *>(prep.q_source.data_ptr()),
      reinterpret_cast<typename Types::ElementScale *>(
          prep.q_plain_scale.data_ptr<uint8_t>()),
      padded_sequence_q, heads, int64_t(padded_sequence_q) * kHeadDim, 1,
      padded_sequence_q, int64_t(padded_sequence_q) * kScaleGroups,
      prep.q_source_strides, sequence_q, fold_list.data_ptr<int>(),
      fold_count.data_ptr<int>(), capacity, 256, kTqkFoldSubGroups);
  tqk_attn<256, AssumeAlignedK, OutputElement, 2>(
      prep, queue, output, heads, sequence_q, sequence_kv, device_id, lse_ptr,
      fold_list.data_ptr<int>(), fold_count.data_ptr<int>());
}

#define TQK_ATTN_FOLD(ALIGNED, OUT)                                            \
  template void tqk_attn_fold<ALIGNED, OUT>(                                   \
      const PurePrep &, sycl::queue &, OUT *, int, int, int, int, float *);
TQK_ATTN_FOLD(true, bfloat16_t)
TQK_ATTN_FOLD(false, bfloat16_t)
TQK_ATTN_FOLD(true, float)
TQK_ATTN_FOLD(false, float)
#undef TQK_ATTN_FOLD

} // namespace sage_v3_pure
} // namespace FLASH_NAMESPACE
