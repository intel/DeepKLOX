/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// Qwen sparse attention (QSA) -- split-KV merge for the decode kernel (Xe3P).
//
// Combines the per-split partial outputs of qsa_attn_kernel_t<..., Split =
// true> by their log2-space LSE and renormalises.  It does not depend on
// HEAD_GROUP_NUM, so it is instantiated once, in ../qsa_merge.cpp.
//
// Vectorized 128-bit store (8 bf16), 4 heads per work-group (128 threads),
// computing the LSE weights once per head in SLM.
//
// The output gate and its rounding are template parameters (the launcher
// picks the instance), so the ungated merge carries no gate code and the
// gated merges no run-time branch on round_before_gate.

#pragma once

#include <cstdint>
#include <limits>

#include "../../register_policy.h"
#include <sycl/sycl.hpp>

#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include "cutlass/cutlass.h"
#include "cutlass/device_kernel.h"
#include "cutlass/numeric_types.h"

#include "cute/util/compat/device.hpp"
#include "cute/util/compat/dims.hpp"
#include "cute/util/compat/launch_policy.hpp"

#include "../../namespace_config.h"
#include "../qsa_sparse_attn_params.h"
#include "qsa_output_gate.hpp"

namespace FLASH_NAMESPACE {

namespace qsa_attn {

// Gated: apply output_gate (g_ptr); Rounded: as rounded_gate_bf16
// (round_before_gate).
template <int HeadDim, bool Gated = false, bool Rounded = false>
class qsa_merge_splitkv_kernel_t {
public:
  using Params = QsaSparseAttnParams;
  static constexpr int VEC_SIZE = 16;
  static_assert(HeadDim % VEC_SIZE == 0, "head_dim must be a multiple of 16");
  static constexpr int THREADS_PER_HEAD = HeadDim / VEC_SIZE; // 16 for d=256 (1 sub-group per head)
  static constexpr int HEADS_PER_WG = 4;
  static constexpr int NUM_THREADS = THREADS_PER_HEAD * HEADS_PER_WG; // 64 threads (4 sub-groups)
  static constexpr int MAX_SPLITS = kQsaMaxSplits;
  static constexpr int SharedStorageSize = 16;

  CUTLASS_DEVICE
  void operator()(const Params &p, char * /*smem_buf*/) const {
    const int tid = int(ThreadIdxX());
    const int row = int(BlockIdxX());
    const int head_block = int(BlockIdxY());
    const int head_local = tid / THREADS_PER_HEAD;
    const int lane_idx = tid % THREADS_PER_HEAD;
    const int d_offset = lane_idx * VEC_SIZE;
    const int h = head_block * HEADS_PER_WG + head_local;

    if (h >= p.num_heads)
      return;

    using VecFloat = sycl::vec<float, VEC_SIZE>;
    using VecRawBF16 = sycl::vec<uint16_t, VEC_SIZE>;
    // The gate as bf16 pairs: element i is the low (even i) or high (odd i)
    // half of dword i / 2.
    using VecGatePairs = sycl::vec<uint32_t, VEC_SIZE / 2>;

    // Loaded first, so that its latency hides behind the LSE and partials.
    // It is kept as the loaded dwords until the epilogue: loaded as bf16
    // elements, IGC unpacks them right after the load, which waits for it.
    VecGatePairs g_pairs(0u);
    if constexpr (Gated)
      g_pairs = *reinterpret_cast<const VecGatePairs *>(
          reinterpret_cast<const uint16_t *>(p.g_ptr) + int64_t(row) * p.sg_n +
          int64_t(h) * p.sg_h + d_offset);

    const int64_t lse_split = int64_t(p.rows) * p.num_heads;
    const int64_t po_split = lse_split * HeadDim;
    const int n_splits = p.n_splits;

    auto sgrp = sycl::ext::oneapi::this_work_item::get_sub_group();
    const float *lse = p.plse_ptr + int64_t(row) * p.num_heads + h;
    const float kNegInf = -std::numeric_limits<float>::infinity();

    VecFloat accum(0.f);
    // The sub-group's 16 lanes read the splits' LSEs (split lane + 16 j)
    // and reduce their max and weight sum; split s's weight is then lane
    // s % 16 of w[s / 16].
    constexpr int kLaneGroups =
        (MAX_SPLITS + THREADS_PER_HEAD - 1) / THREADS_PER_HEAD;
    float w[kLaneGroups];
    float mx = kNegInf;
    CUTE_UNROLL
    for (int j = 0; j < kLaneGroups; ++j) {
      const int sp = j * THREADS_PER_HEAD + lane_idx;
      w[j] = sp < n_splits ? lse[sp * lse_split] : kNegInf;
      mx = sycl::max(mx, w[j]);
    }
    mx = sycl::reduce_over_group(sgrp, mx, sycl::maximum<float>());
    float den = 0.f;
    CUTE_UNROLL
    for (int j = 0; j < kLaneGroups; ++j) {
      w[j] = (mx > kNegInf && w[j] > kNegInf) ? sycl::native::exp2(w[j] - mx)
                                              : 0.f;
      den += w[j];
    }
    den = sycl::reduce_over_group(sgrp, den, sycl::plus<float>());
    const float inv_den = (den > 0.f) ? (1.f / den) : 0.f;

    if (inv_den > 0.f) {
      const float *po_base =
          p.po_ptr + (int64_t(row) * p.num_heads + h) * HeadDim + d_offset;
      CUTE_UNROLL
      for (int j = 0; j < kLaneGroups; ++j) {
        if (j * THREADS_PER_HEAD < n_splits) {
          CUTE_UNROLL
          for (int t = 0; t < THREADS_PER_HEAD; ++t) {
            const int sp = j * THREADS_PER_HEAD + t;
            const float ws = sycl::select_from_group(sgrp, w[j], t);
            const int sl = sp < n_splits ? sp : 0;
            const auto p_val =
                *reinterpret_cast<const VecFloat *>(po_base + sl * po_split);
            accum += p_val * ws;
          }
        }
      }
      accum *= inv_den;
    }
    VecRawBF16 out_vec;
    CUTE_UNROLL
    for (int i = 0; i < VEC_SIZE; ++i) {
      const auto g_bits = uint16_t(g_pairs[i / 2] >> (16 * (i % 2)));
      if constexpr (Gated && Rounded) {
        out_vec[i] = rounded_gate_bf16(accum[i], g_bits);
      } else if constexpr (Gated) {
        const float g =
            float(sycl::bit_cast<sycl::ext::oneapi::bfloat16>(g_bits));
        const float sig = 1.0f / (1.0f + sycl::native::exp(-g));
        out_vec[i] = sycl::bit_cast<uint16_t>(
            sycl::ext::oneapi::bfloat16(accum[i] * sig));
      } else {
        out_vec[i] =
            sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(accum[i]));
      }
    }

    auto *o_base = reinterpret_cast<uint16_t *>(p.o_ptr) +
                   int64_t(row) * p.so_n + int64_t(h) * p.so_h + d_offset;
    *reinterpret_cast<VecRawBF16 *>(o_base) = out_vec;
  }
};

template <class Kernel> void launch_merge(const QsaSparseAttnParams &p) {
  const int head_blocks =
      (p.num_heads + Kernel::HEADS_PER_WG - 1) / Kernel::HEADS_PER_WG;
  const auto grid = compat::dim3(p.rows, head_blocks, 1);
  const auto block = compat::dim3(Kernel::NUM_THREADS, 1, 1);
  auto queue = c10::xpu::getCurrentXPUStream().queue();
  using namespace compat::experimental;
  launch_policy policy{
      grid, block,
      launch_properties{
          sycl::ext::oneapi::experimental::work_group_scratch_size(
              Kernel::SharedStorageSize)},
      kernel_properties{sycl::ext::oneapi::experimental::sub_group_size<16>,
                        DEEPKLOX_GRF_PROP(256)}};
  launch<cutlass::device_kernel<Kernel>, Kernel>(policy, queue, p);
}

} // namespace qsa_attn

template <int HeadDim>
void launch_qsa_merge_splitkv(const QsaSparseAttnParams &p) {
  namespace qa = qsa_attn;
  if (p.g_ptr == nullptr)
    qa::launch_merge<qa::qsa_merge_splitkv_kernel_t<HeadDim>>(p);
  else if (p.round_before_gate)
    qa::launch_merge<qa::qsa_merge_splitkv_kernel_t<HeadDim, true, true>>(p);
  else
    qa::launch_merge<qa::qsa_merge_splitkv_kernel_t<HeadDim, true, false>>(p);
}

} // namespace FLASH_NAMESPACE
