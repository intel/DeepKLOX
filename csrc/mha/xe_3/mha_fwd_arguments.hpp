/****************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 ***************************************************************************************************/
/*! \file
    \brief Arguments of the Xe FMHA forward device layer.

    FmhaFwdArguments fully describes one call: problem shape, attention parameters and
    caller-owned device buffers. Internal workspaces are owned by the API.
*/
#pragma once

#include <cstdint>
#include <limits>
#include <string>

#include <sycl/sycl.hpp>

#include "utils/mha_port.hpp"

namespace MHA_NAMESPACE::device {

// Element strides of the sequence, head and batch modes; the head-dim mode is contiguous.
struct FmhaFwdStride {
  int64_t seq = 0;
  int64_t head = 0;
  int64_t batch = 0;
};

// K/V conversion selection for fixed-length mixed-precision prefill
// (qfp16_kvfp8_e4m3_mmafp16, qfp16_kvmxfp8_e4m3_mmafp16, qbf16_kvfp8_e4m3_mmabf16).
// Other formats, variable-length prefill and decode ignore this policy.
enum class FmhaKvDequant { kAutomatic, kInKernel, kPrePass };

// Complete description of one FMHA forward call.
//
// Naming: the operands are q, k, v and o; a field about one of them ends in _q, _k, _v or _o,
// and in _kv / _qk / _qo / _vo when it is shared by both operands. Every pointer is a
// caller-owned device pointer on the device of `queue`.
struct FmhaFwdArguments {
  FmhaKvDequant kv_dequant = FmhaKvDequant::kAutomatic;
  // Data format. An empty dtype_q selects the first format built in; an empty dtype_kv
  // means K/V use dtype_q. For bf16 Q with fp8_e4m3 K/V, mma_dtype ("bf16" or
  // "fp8_e4m3"/"fp8"; empty defaults to "bf16") selects the MMA compute type.
  std::string dtype_q;
  std::string dtype_kv;
  std::string mma_dtype;

  // Problem shape. Variable-length problems give the maximum sequence lengths.
  int batch = 0;
  int num_heads_q = 0;
  int num_heads_kv = 0;
  int seq_len_qo = 0;
  // New KV rows, appended after seq_len_kv_cache cached rows.
  int seq_len_kv = 0;
  int seq_len_kv_cache = 0;
  int head_size_qk = 0;
  int head_size_vo = 0;

  bool is_causal = false;
  float softmax_scale = 1.f;

  // Opt-in Schraudolph exponent-field approximation for the fp8 softmax P producer.
  // Honoured only when Q, K and V are all fp8 e4m3/e5m2; ignored (with a warning) otherwise.
  bool fast_exp = false;

  // Operands with the element strides of their sequence, head and batch modes. Kernel selection
  // reads the layout from the Q strides: NHD (BLHD) when stride.seq >= heads * stride.head, HND
  // (BHLD) otherwise. With num_heads_q == 1 and seq_len_qo == 1 both layouts address the same
  // Q memory, and the K strides decide instead.
  void const* q = nullptr;
  void const* k = nullptr;
  void const* v = nullptr;
  void* o = nullptr;
  FmhaFwdStride stride_q, stride_k, stride_v, stride_o;

  // Per-tensor dequantization scales: one fp32 each, required for full FP8 prefill.
  float const* descale_q = nullptr;
  float const* descale_k = nullptr;
  float const* descale_v = nullptr;
  // Block-scale factors of block-scaled (MX) formats (E8M0, one per 32 elements). For fixed-length
  // paged KV with page_table != nullptr and kv_pool_rows > 0, K/V scales use global pool rows and
  // carry no batch mode: block_scale_k [num_heads_kv, ceil(head_size_qk / 32), R],
  // block_scale_v [num_heads_kv, R / 32, head_size_vo], R = round_up(kv_pool_rows, 64).
  // Fixed-length non-pooled scales instead have a leading batch mode and use
  // R = round_up(ceil(L / page_size) * page_size, 64), L = seq_len_kv_cache + seq_len_kv, i.e. one
  // sequence's KV rows padded to whole pages (page_size 0 means round_up(L, KV tile size)).
  // Varlen scales pack all sequences with no batch mode, R = round_up(total pages * page_size, 64).
  void const* block_scale_q = nullptr;
  void const* block_scale_k = nullptr;
  void const* block_scale_v = nullptr;

  // Variable length: cumulative sequence lengths with batch + 1 entries.
  // cu_seqlens_kv_cache may be null when no sequence has a KV cache.
  // The Q strides select the layout as above; only the BLHD (NHD) varlen kernels accept NHD
  // data. Varlen kernels pack each sequence in that layout (K/V padded to whole pages) and
  // rebuild the K/V/O strides from it, so a call whose K/V/O strides describe the other layout
  // is rejected (unset strides, and strides of a one-head or one-row tensor, fit both).
  int const* cu_seqlens_q = nullptr;
  int const* cu_seqlens_kv = nullptr;
  int const* cu_seqlens_kv_cache = nullptr;
  // Decode varlen only: batch KV lengths read directly. Replaces cu_seqlens_kv when set.
  int const* seqused_kv = nullptr;
  // Variable length, mixed prefill/decode batch run as a decode and a prefill launch: the decode
  // launch computes only the requests with one query token, the prefill launch the longer ones.
  bool pd_mixed = false;
  // Variable length: rows of the packed Q (sum of the query lengths); 0 when unknown. Lets a
  // pd_mixed prefill launch size its grid by the Q tiles of the prefill requests only.
  int total_seq_len_q = 0;

  // Paged KV. A page_size of 0 selects one page covering the complete KV sequence.
  // Paged KV requires the page size to be the selected kernel's minimum page rows (the KV tile size,
  // or 64 for tiles whose subgroup K/V slices fit in 64 rows) times a power of two.
  int page_size = 0;
  // Row-major [batch, max_pages_per_seq] page ids.
  int const* page_table = nullptr;
  int max_pages_per_seq = 0;
  // KV rows of the whole physical pool that page ids index into.
  int kv_pool_rows = 0;

  // Queue the call runs on; the device memory the API allocates internally (paging metadata,
  // workspace) lives on its device and in its context.
  sycl::queue* queue = nullptr;
  // Optional sink for the reason a call was rejected; not written when null.
  std::string* error_message = nullptr;
};

// Most rows one block-2D load surface addresses.
inline constexpr int kFmhaMaxBlock2DRows = (1 << 24) - 1;

// NHD ([tokens, heads, dim]) when the sequence stride spans all heads; zero (unset) strides
// and every other layout count as HND ([heads, tokens, dim]).
inline bool fmha_is_nhd(FmhaFwdStride const& stride, int num_heads) {
  return stride.seq > 0 && stride.head > 0
  && stride.seq / stride.head >= num_heads;
}

// Decode varlen reads Q and O as contiguous [batch, heads, dim] rows (element strides).
inline bool fmha_decode_varlen_qo_packed(int64_t head_stride, int64_t batch_stride, int64_t num_heads,
                                         int64_t dim) {
  return head_stride == dim && batch_stride == num_heads * dim;
}

// KV pool rows a decode varlen launch addresses with block-2D loads and int element offsets.
inline bool fmha_decode_varlen_pool_fits(int64_t kv_pool_rows, int64_t dim) {
  return kv_pool_rows >= 0 && kv_pool_rows <= kFmhaMaxBlock2DRows
      && kv_pool_rows * dim <= std::numeric_limits<int>::max();
}

// Decode varlen reads K/V as rows of one packed pool: NHD [rows, heads, dim] or HND
// [heads, rows, dim] (element strides); a launch without a pool has no head stride to match.
inline bool fmha_decode_varlen_kv_packed(FmhaFwdStride const& stride, bool nhd, int64_t num_heads,
                                         int64_t dim, int64_t kv_pool_rows) {
  return stride.seq == (nhd ? num_heads * dim : dim)
      && (kv_pool_rows == 0 || stride.head == (nhd ? dim : kv_pool_rows * dim));
}

// Q tiles of blk_q rows per head that a prefill launch's grid covers. A pd_mixed launch bounds the
// prefill requests' tiles from total_seq_len_q (all packed Q rows, decode tokens included) plus up to
// blk_q - 1 rounding rows per request, because their lengths stay on the device; surplus work-groups exit early.
inline int64_t fmha_q_tiles_per_head(FmhaFwdArguments const& args, int blk_q) {
  int64_t const tiles = int64_t(args.batch) * ((int64_t(args.seq_len_qo) + blk_q - 1) / blk_q);
  if (!args.pd_mixed || args.total_seq_len_q <= 0) {
    return tiles;
  }
  int64_t const packed = (int64_t(args.total_seq_len_q) + int64_t(args.batch) * (blk_q - 1)) / blk_q;
  return packed < tiles ? packed : tiles;
}

// Role partitioning and work-stealing schedule for the single-kernel PD-mixed attention launch.
enum class FmhaPdMixedSchedule {
  // Selects static partitioning, split-KV or work-stealing based on the workload balance.
  kAutomatic,
  // 2 * sm_count WGs: 1:1 Decode:Prefill static zero-atomic partition.
  kStaticBalanced,
  // 8-SG: 3 * sm_count WGs (1:2 D:P static); 16-SG: 2 * sm_count WGs (1:1 D:P static).
  kStaticPrefillHeavy,
  // 8-SG: 4 * sm_count WGs (1:3 D:P); 16-SG: 2 * sm_count WGs (1:1 D:P); D -> P work-stealing.
  kStealDecodeToPrefill,
  // 8-SG: 4 * sm_count WGs (1:1 D:P); 16-SG: 2 * sm_count WGs (1:1 D:P); bidirectional stealing.
  kStealBidirectional,
  // Short causal BF16 d256: one WG per Mono tile and four decode WGs per batch/KV head.
  kStaticSplitKV
};

// Prefill mainloop backend selected inside the unified PD-mixed kernel.
enum class FmhaPdMixedPrefillMode {
  kAutomatic,
  kMono,
  kCute
};

// Complete description of one single-kernel Prefill + Decode mixed attention call.
// Both prefill and decode execute concurrently inside one unified 8-SG or 16-SG/WG kernel on a
// single in-order queue matching the current execution stream (prefill.queue when set, otherwise
// decode.queue).
struct FmhaFwdPdMixedArguments {
  FmhaFwdArguments prefill;
  FmhaFwdArguments decode;
  FmhaPdMixedSchedule schedule = FmhaPdMixedSchedule::kAutomatic;
  FmhaPdMixedPrefillMode prefill_mode = FmhaPdMixedPrefillMode::kAutomatic;
  // Optional sink for the reason a call was rejected; not written when null.
  std::string* error_message = nullptr;
};

} // namespace MHA_NAMESPACE::device
