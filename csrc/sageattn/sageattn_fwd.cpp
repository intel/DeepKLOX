/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * SageAttention V1 host interface: INT8 block-wise Q/K quantization plus MXFP8
 * (E4M3 + UE8M0 group-32) V quantization, and the attention launch over those
 * operands.
 *
 * Q/K scales: one FP32 value per 64 tokens per head.
 * V payload: E4M3, padded to 64-token rows.
 * V scales: UE8M0, one byte per 32-token group per channel, channel-fastest.
 **************************************************************************************************/

#include <torch/extension.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/core/DeviceGuard.h>

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#include "../namespace_config.h"
#include "../register_policy.h"
#include "../sycl_launch.h"
#include "../utils.h"
#include "sageattn_instantiations.hpp"

namespace FLASH_NAMESPACE {

constexpr int SAGE_BLOCK_SIZE = 64;
constexpr int SAGE_MX_GROUP = 32;
constexpr int SG_SIZE = 32;
constexpr int WG_SIZE_1D = 256;

// The V1 kernels are tuned at 192 GRF, but only DPC++ 2026.4+ accepts 192 as
// a GRF property value; public releases through 2026.2 allow 128/256/512 only.
// Cap at 128 on older toolchains, mirroring the per-kernel
// pattern in moe_permute_xe3.cpp.
#if defined(__INTEL_LLVM_COMPILER) && __INTEL_LLVM_COMPILER >= 20260400
constexpr int kSageV1Grf = 192;
#else
constexpr int kSageV1Grf = 128;
#endif

static inline int num_quant_blocks(int seq_len, int block) {
  return (seq_len + block - 1) / block;
}

static inline int round_up(int value, int alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

// Q tile of the generated V1 kernel. The Q payload and the output buffer are
// padded to a whole tile so block-2D loads/stores never cross the allocation.
static inline int v1_tile_q(int head_dim) {
  if (head_dim == 128) return 512;
  if (head_dim == 256) return 256;
  return 128;
}

// Naturally aligned vector so the compiler emits one wide load/store per access.
template <typename U, int N>
struct alignas(sizeof(U) * N) SageVec {
  U v[N];
};

// RNE float -> E4M3 for values already clamped to [-448, 448]. The CUTLASS
// constructor falls back to a general software path on non-CUDA targets.
CUTLASS_DEVICE
uint8_t sage_to_e4m3(float x) {
  constexpr uint32_t kDenormMagic = 141u << 23;
  uint32_t bits = sycl::bit_cast<uint32_t>(x);
  uint32_t sign = bits & 0x80000000u;
  uint32_t mag = bits ^ sign;
  uint32_t out;
  if (mag < (121u << 23)) {
    float shifted = sycl::bit_cast<float>(mag) + sycl::bit_cast<float>(kDenormMagic);
    out = sycl::bit_cast<uint32_t>(shifted) - kDenormMagic;
  } else {
    uint32_t mant_odd = (mag >> 20) & 1u;
    out = (mag - (120u << 23) + 0x7ffffu + mant_odd) >> 20;
  }
  return uint8_t(out | (sign >> 24));
}

template <typename T>
struct SageQuantBlock {
  const T* in;
  int8_t* out;
  float* scales;
  int n_q_blk;
  int n_out_blk;
  int in_seq;
  int out_seq;
  int head_dim;
  int elems_per_block;
  int wg_size;
  const T* mean_bias;
  bool fast_vector_bias;
  bool power_of_two_head_dim;
  int bias_mask;
  // Source pitch. `head_dim` doubles as in_stride_s: packed HND gives 1 because
  // seq/head/dim is contiguous, and NHD gives H. The only other difference is
  // that an NHD block's rows are in_stride_s apart rather than head_dim, and
  // consecutive (row, head) pairs are adjacent instead of seq_len apart.
  int in_stride_s;
  int in_stride_h;
  int in_stride_b;
  int in_heads;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>, DEEPKLOX_GRF_PROP(kSageV1Grf)};
  }

  void operator()(sycl::nd_item<1> item) const {
    constexpr int Unroll = 4;
    int block_id = item.get_group(0);
    int row_id = block_id / n_q_blk;
    int seq_id = block_id % n_q_blk;
    int tid = item.get_local_id(0);
    auto wg = item.get_group();
    // row_id is a flattened (batch, head) index; split it so the source read
    // can follow the caller's pitches.
    int src_head = row_id % in_heads;
    int src_batch = row_id / in_heads;
    auto* block_in = in + (size_t)src_batch * in_stride_b + (size_t)src_head * in_stride_h +
                     (size_t)seq_id * SAGE_BLOCK_SIZE * in_stride_s;
    auto* block_out =
        out + (size_t)row_id * out_seq * head_dim + (size_t)seq_id * SAGE_BLOCK_SIZE * head_dim;
    auto* row_bias = mean_bias ? mean_bias + (size_t)row_id * head_dim : nullptr;
    // True when the whole (seq, dim) block is contiguous in the source, which
    // lets the vectorised copy below index it linearly.
    const bool packed_in = (in_stride_s == head_dim);
    // Blocks are enumerated over the PADDED output extent, so the payload
    // buffer can be at::empty: a partial tail block gets its remaining rows
    // zeroed here, and a block that lies entirely past the real sequence is
    // pure padding (no input read at all, zeros out). The Q payload is padded
    // to a whole kernel tile, so both cases are common at non-tile-aligned Sq.
    const int seq_begin = seq_id * SAGE_BLOCK_SIZE;
    const bool full_block = (seq_begin + SAGE_BLOCK_SIZE) <= in_seq;
    const bool empty_block = seq_begin >= in_seq;
    int elems_this_wg = full_block ? elems_per_block
                                   : (empty_block ? 0 : (in_seq - seq_begin) * head_dim);
    const int elems_out_wg = elems_per_block;

    float local_max = 0.0f;
    sycl::vec<T, Unroll> input_vec;
    sycl::vec<float, Unroll> local_max_vec(0.0f);

    // Linear index `i` counts (token, dim) inside the block. A packed HND
    // source is contiguous over that pair, so it can be read as-is; an NHD
    // source strides a whole head extent between consecutive tokens.
    auto load_vec = [&](int i) -> sycl::vec<T, Unroll> {
      if (packed_in) return *(sycl::vec<T, Unroll>*)(&block_in[i]);
      int token = i / head_dim;
      int ch = i - token * head_dim;
      return *(sycl::vec<T, Unroll>*)(block_in + (size_t)token * in_stride_s + ch);
    };

    for (int i = tid * Unroll; i < elems_this_wg; i += wg_size * Unroll) {
      input_vec = load_vec(i);
      sycl::vec<float, Unroll> input_f =
          input_vec.template convert<float, sycl::rounding_mode::automatic>();
      if (row_bias) {
        if (fast_vector_bias) {
          int bias_offset = power_of_two_head_dim ? (i & bias_mask) : (i % head_dim);
          sycl::vec<T, Unroll> bias_vec = *(sycl::vec<T, Unroll>*)(&row_bias[bias_offset]);
          input_f =
              input_f - bias_vec.template convert<float, sycl::rounding_mode::automatic>();
        } else {
#pragma unroll
          for (int j = 0; j < Unroll; ++j) {
            input_f[j] = input_f[j] - static_cast<float>(row_bias[(i + j) % head_dim]);
          }
        }
      }
      local_max_vec = sycl::fmax(local_max_vec, sycl::fabs(input_f));
    }
#pragma unroll
    for (int i = 0; i < Unroll; ++i) {
      local_max = sycl::fmax(local_max, local_max_vec[i]);
    }
    float block_max = sycl::reduce_over_group(wg, local_max, sycl::maximum<float>{});
    float inv_scale = (block_max > 0.0f) ? (127.0f / block_max) : 0.0f;

    if (tid == 0) {
      scales[size_t(row_id) * n_out_blk + seq_id] = block_max / 127.0f;
    }

    for (int i = tid * Unroll; i < elems_this_wg; i += wg_size * Unroll) {
      input_vec = load_vec(i);
      sycl::vec<float, Unroll> val =
          input_vec.template convert<float, sycl::rounding_mode::automatic>();
      if (row_bias) {
        if (fast_vector_bias) {
          int bias_offset = power_of_two_head_dim ? (i & bias_mask) : (i % head_dim);
          sycl::vec<T, Unroll> bias_vec = *(sycl::vec<T, Unroll>*)(&row_bias[bias_offset]);
          val = val - bias_vec.template convert<float, sycl::rounding_mode::automatic>();
        } else {
#pragma unroll
          for (int j = 0; j < Unroll; ++j) {
            val[j] = val[j] - static_cast<float>(row_bias[(i + j) % head_dim]);
          }
        }
      }
      val = val * inv_scale;
      val = sycl::round(val);
      val = sycl::clamp(val, -127.0f, 127.0f);
      sycl::vec<int8_t, Unroll> qv =
          val.template convert<int8_t, sycl::rounding_mode::automatic>();
      *(sycl::vec<int8_t, Unroll>*)(&block_out[i]) = qv;
    }

    // Zero the rows this block owns beyond the real sequence (partial tail) or
    // the whole block (entirely padding), so the payload buffer can be
    // at::empty. A no-op for a full block.
    if (!full_block) {
      sycl::vec<int8_t, Unroll> zero;
#pragma unroll
      for (int j = 0; j < Unroll; ++j) zero[j] = 0;
      for (int i = tid * Unroll; i < elems_out_wg; i += wg_size * Unroll) {
        if (i >= elems_this_wg) *(sycl::vec<int8_t, Unroll>*)(&block_out[i]) = zero;
      }
    }
  }
};

template <typename T>
static void quant_per_block(sycl::queue& queue, const T* __restrict__ in, int8_t* __restrict__ out,
                            float* __restrict__ scales, int num_rows, int in_seq, int out_seq,
                            int head_dim, const T* __restrict__ mean_bias,
                            int in_stride_s = -1, int in_stride_h = -1, int in_stride_b = -1,
                            int in_heads = 0) {
  // The block count follows the PADDED output extent: SageQuantBlock zero-fills
  // the rows it owns past in_seq, so the payload and its scale grid are fully
  // written and the caller can allocate both with at::empty.
  int n_q_blk = num_quant_blocks(out_seq, SAGE_BLOCK_SIZE);
  int num_blocks = num_rows * n_q_blk;
  int elems_per_block = SAGE_BLOCK_SIZE * head_dim;
  constexpr int Unroll = 4;
  bool fast_vector_bias = mean_bias && (head_dim % Unroll == 0);
  bool power_of_two_head_dim = fast_vector_bias && ((head_dim & (head_dim - 1)) == 0);
  int bias_mask = head_dim - 1;
  int wg_size = (elems_per_block <= 256) ? SG_SIZE : WG_SIZE_1D;
  wg_size = ((wg_size + SG_SIZE - 1) / SG_SIZE) * SG_SIZE;
  // Defaults describe the packed HND staging buffer: contiguous (seq, dim) with
  // a whole seq_len between heads.
  if (in_stride_s < 0) in_stride_s = head_dim;
  if (in_stride_h < 0) in_stride_h = int64_t(in_seq) * head_dim;
  if (in_stride_b < 0) in_stride_b = int64_t(num_rows / (in_heads ? in_heads : 1)) * in_stride_h;
  if (in_heads <= 0) in_heads = num_rows;
  deepklox::nd_launch<SageQuantBlock<T>>(
      queue, sycl::nd_range<1>(size_t(num_blocks) * wg_size, wg_size),
      SageQuantBlock<T>{in, out, scales, n_q_blk, num_quant_blocks(out_seq, SAGE_BLOCK_SIZE),
                        in_seq, out_seq, head_dim, elems_per_block, wg_size, mean_bias,
                        fast_vector_bias, power_of_two_head_dim, bias_mask,
                        in_stride_s, in_stride_h, in_stride_b, in_heads});
}

// Non-128 head dimension fallback for the smooth_k mean: one subgroup per
// (row, channel), each lane walking strided tokens. Correct for any head_dim,
// but the access pattern is not coalesced, so D=128 uses SageMeanPartial.
//
// The read follows the caller's pitches, exactly like SageMeanPartial: `row` is
// a flattened (batch, head) index and NHD puts the heads inside the token
// stride, so hardcoding [rows, seq_len, head_dim] here would sum across heads
// instead of across tokens and corrupt the K mean the INT8 scale is built from.
template <typename T>
struct SageMeanBiasGeneric {
  const T* in;
  T* bias;
  int seq_len;
  int head_dim;
  size_t total;
  int in_stride_s;  // == head_dim for packed HND, == in_heads * head_dim for NHD
  int in_stride_h;
  int in_stride_b;
  int in_heads;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>, DEEPKLOX_GRF_PROP(kSageV1Grf)};
  }

  void operator()(sycl::nd_item<1> item) const {
    constexpr int WG_SIZE = 512;
    constexpr int SG_PER_WG = WG_SIZE / SG_SIZE;
    constexpr int SeqUnroll = 4;
    size_t group_id = item.get_group(0);
    int local_id = item.get_local_id(0);
    int subgroup_id = local_id / SG_SIZE;
    int lane_id = local_id % SG_SIZE;
    size_t index = group_id * SG_PER_WG + subgroup_id;
    if (index >= total) {
      return;
    }

    int row_id = index / head_dim;
    int dim_id = index % head_dim;
    const T* row_ptr = in + (size_t)(row_id / in_heads) * in_stride_b +
                       (size_t)(row_id % in_heads) * in_stride_h + dim_id;
    auto sg = item.get_sub_group();

    float sum = 0.0f;
    int token = lane_id;
    for (; token + (SeqUnroll - 1) * SG_SIZE < seq_len; token += SeqUnroll * SG_SIZE) {
#pragma unroll
      for (int unroll_idx = 0; unroll_idx < SeqUnroll; ++unroll_idx) {
        sum += static_cast<float>(row_ptr[size_t(token + unroll_idx * SG_SIZE) * in_stride_s]);
      }
    }
    for (; token < seq_len; token += SG_SIZE) {
      sum += static_cast<float>(row_ptr[size_t(token) * in_stride_s]);
    }
    sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>{});
    if (lane_id == 0) {
      bias[index] = static_cast<T>(sum / static_cast<float>(seq_len));
    }
  }
};

// Phase 1 of the smooth_k per-channel sequence mean, coalesced.
//
// A subgroup per (row, channel) would walk `seq_len` tokens with a
// head_dim*2-byte stride -- 2 bytes per lane per step, i.e. one 64-byte request
// per 32 tokens. Instead this uses the same tile mapping as SageVQuantMX: one
// workgroup owns a 32-token x 128-channel tile, work-item `tid` reads 16
// CONTIGUOUS channels of token `tid / 8`, so each token row (256 B) is read by
// eight work-items as one contiguous request. The 32 tokens of the tile sit in
// SLM, then each channel is reduced by 32 lanes' worth of work-items.
// One fp32 partial sum per (row, tile, channel) is emitted; SageMeanCombine
// adds the partials and divides by seq_len.
template <typename T>
struct SageMeanPartial {
  static constexpr int kHeadDim = 128;
  static constexpr int kTile = 32;
  static constexpr int kThreads = 256;
  static constexpr int kTileElems = kTile * kHeadDim;

  const T* in;
  float* partial;  // [rows, nblk, head_dim]
  int seq_len;
  int head_dim;
  int nblk;  // ceil_div(seq_len, kTile)
  int in_stride_s;  // == head_dim for packed HND, == in_heads * head_dim for NHD
  int in_stride_h;
  int in_stride_b;
  int in_heads;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<32>};
  }

  void operator()(sycl::nd_item<3> item) const {
    const int sblk = int(item.get_group(0));
    const int dblk = int(item.get_group(1));
    const int row = int(item.get_group(2));
    const int s0 = sblk * kTile;

    auto slm_ptr = sycl::ext::oneapi::group_local_memory_for_overwrite<float[kTileElems]>(
        item.get_group());
    float* slm = *slm_ptr;

    const int tid = int(item.get_local_id(0));
    const int token0 = tid / 8;
    const int d0 = (tid % 8) * 16;

    // Coalesced load into the tile.
    using VecT = SageVec<T, 8>;
    // row is a flattened (batch, head) index; the read follows the caller's
    // pitches (NHD or packed HND), the reduction is layout-agnostic.
    const T* src_row = in + (size_t)(row / in_heads) * in_stride_b +
                       (size_t)(row % in_heads) * in_stride_h + dblk * kHeadDim;
    CUTLASS_PRAGMA_UNROLL
    for (int tt = 0; tt < kTile / 32; ++tt) {
      const int token = token0 + tt * 32;
      const int st = s0 + token;
      float* dst = slm + token * kHeadDim + d0;
      if (st < seq_len) {
        const T* p = src_row + size_t(st) * in_stride_s + d0;
        CUTLASS_PRAGMA_UNROLL
        for (int k = 0; k < 2; ++k) {
          VecT v = *reinterpret_cast<const VecT*>(p + k * 8);
          CUTLASS_PRAGMA_UNROLL
          for (int e = 0; e < 8; ++e) dst[k * 8 + e] = static_cast<float>(v.v[e]);
        }
      } else {
        CUTLASS_PRAGMA_UNROLL
        for (int e = 0; e < 16; ++e) dst[e] = 0.0f;
      }
    }
    sycl::group_barrier(item.get_group());

    // Reduce: the first 128 work-items each own ONE channel and sum all 32
    // tokens of the tile straight out of SLM (shuffle-free, and the write is
    // one coalesced 128-float row per tile).
    if (tid < kHeadDim) {
      float s = 0.0f;
      CUTLASS_PRAGMA_UNROLL
      for (int t = 0; t < kTile; ++t) s += slm[t * kHeadDim + tid];
      partial[(size_t(row) * nblk + sblk) * head_dim + dblk * kHeadDim + tid] = s;
    }
  }
};

// Phase 2: fold the per-tile partials into the mean and round back to T.
template <typename T>
struct SageMeanCombine {
  const float* partial;  // [rows, nblk, head_dim]
  T* bias;               // [rows, head_dim]
  float inv_seq_len;
  int nblk;
  int head_dim;
  size_t total;  // rows * head_dim

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<32>};
  }

  void operator()(sycl::nd_item<1> item) const {
    const size_t i = item.get_global_id(0);
    if (i >= total) return;
    const size_t row = i / head_dim;
    const size_t d = i - row * head_dim;
    const float* p = partial + row * nblk * head_dim + d;
    float s = 0.0f;
    for (int k = 0; k < nblk; ++k) s += p[size_t(k) * head_dim];
    bias[i] = static_cast<T>(s * inv_seq_len);
  }
};

template <typename T>
static void compute_seq_mean_bias(sycl::queue& queue, const T* __restrict__ in,
                                  T* __restrict__ bias, int num_rows, int seq_len, int head_dim,
                                  int in_stride_s = -1, int in_stride_h = -1,
                                  int in_stride_b = -1, int in_heads = 0) {
  if (in_stride_s < 0) in_stride_s = head_dim;
  if (in_heads <= 0) in_heads = num_rows;
  if (in_stride_h < 0) in_stride_h = int64_t(seq_len) * head_dim;
  if (in_stride_b < 0) in_stride_b = int64_t(num_rows / in_heads) * in_stride_h;
  if (head_dim == SageMeanPartial<T>::kHeadDim) {
    constexpr int kTile = SageMeanPartial<T>::kTile;
    constexpr int kThreads = SageMeanPartial<T>::kThreads;
    const int nblk = num_quant_blocks(seq_len, kTile);
    auto partial = at::empty({int64_t(num_rows), int64_t(nblk), int64_t(head_dim)},
                             at::TensorOptions().dtype(at::kFloat).device(at::kXPU));
    deepklox::nd_launch<SageMeanPartial<T>>(
        queue,
        sycl::nd_range<3>(sycl::range<3>(size_t(nblk) * kThreads, size_t(head_dim / 128),
                                         size_t(num_rows)),
                          sycl::range<3>(kThreads, 1, 1)),
        SageMeanPartial<T>{in, (float*)partial.data_ptr(), seq_len, head_dim, nblk,
                           in_stride_s, in_stride_h, in_stride_b, in_heads});
    constexpr int kCombineWg = 256;
    size_t total = size_t(num_rows) * size_t(head_dim);
    deepklox::nd_launch<SageMeanCombine<T>>(
        queue, sycl::nd_range<1>(size_t((total + kCombineWg - 1) / kCombineWg) * kCombineWg, kCombineWg),
        SageMeanCombine<T>{(const float*)partial.data_ptr(), bias,
                           1.0f / float(seq_len), nblk, head_dim, total});
    return;
  }
  // Other head dimensions: one subgroup per (row, channel), as before. It takes
  // the same pitches as the coalesced path -- NHD would otherwise be summed as
  // if it were packed HND, mixing heads into the K mean.
  constexpr int WG_SIZE = 512;
  constexpr int SG_PER_WG = WG_SIZE / SG_SIZE;
  size_t total = size_t(num_rows) * size_t(head_dim);
  size_t num_groups = (total + SG_PER_WG - 1) / SG_PER_WG;
  deepklox::nd_launch<SageMeanBiasGeneric<T>>(
      queue, sycl::nd_range<1>(num_groups * WG_SIZE, WG_SIZE),
      SageMeanBiasGeneric<T>{in, bias, seq_len, head_dim, total, in_stride_s,
                             in_stride_h, in_stride_b, in_heads});
}

// Generic head dimension fallback for the MXFP8 V quantizer: one subgroup per
// (row, 32-channel block, 32-token group), lane `d` owning one channel.
// Correct for any head_dim but not coalesced, so D=128 uses SageVQuantMX.
template <typename T>
struct SageVQuantMXGeneric {
  const T* in;      // [rows, seq_len, head_dim]
  uint8_t* out;     // [rows, seq_pad, head_dim]
  uint8_t* scale;   // [rows, head_dim, nblk_pad]
  int seq_len;
  int seq_pad;
  int head_dim;
  int nblk_pad;
  int in_stride_s;  // == head_dim for packed HND, == in_heads * head_dim for NHD
  int in_stride_h;
  int in_stride_b;
  int in_heads;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<32>, DEEPKLOX_GRF_PROP(kSageV1Grf)};
  }

  void operator()(sycl::nd_item<3> item) const {
    const int dchunk = int(item.get_group(0));
    const int sblk = int(item.get_group(1));
    const int row = int(item.get_group(2));
    const int lane = int(item.get_local_id(0));
    const int d = dchunk * 32 + lane;
    const int s0 = sblk * 32;
    // row is a flattened (batch, head) index.
    const T* row_in = in + (size_t)(row / in_heads) * in_stride_b +
                      (size_t)(row % in_heads) * in_stride_h;

    float vals[32];
    float amax = 0.0f;
    const int valid = sycl::clamp(seq_len - s0, 0, 32);
#pragma unroll
    for (int s = 0; s < 32; ++s) {
      float v = 0.0f;
      if (s < valid) {
        v = static_cast<float>(row_in[(size_t)(s0 + s) * in_stride_s + d]);
      }
      vals[s] = v;
      amax = sycl::fmax(amax, sycl::fabs(v));
    }

    float const target = sycl::fmax(amax / 448.0f, 1e-30f);
    int e2 = static_cast<int>(sycl::ceil(sycl::log2(target)));
    e2 = sycl::clamp(e2, -127, 127);
    float const inv = sycl::exp2(-float(e2));
    // Group-major, channel-fastest: the PV scale loads see one contiguous
    // head_dim-wide scale row per 32-token group.
    scale[((size_t(row) * nblk_pad + sblk) * head_dim) + d] = uint8_t(e2 + 127);

#pragma unroll
    for (int s = 0; s < 32; ++s) {
      uint8_t q = (s < valid) ? sage_to_e4m3(sycl::clamp(vals[s] * inv, -448.0f, 448.0f)) : 0;
      out[(size_t(row) * seq_pad + s0 + s) * head_dim + d] = q;
    }
  }
};

// One workgroup owns a (32-token x head_dim) tile of one (batch, head).
//
// A lane-per-channel form would make each lane walk 32 sequence positions with
// a head_dim*2-byte stride: every subgroup load becomes a single 64-byte request
// and consecutive requests sit a full token row apart. Here the load and the
// store are both fully coalesced (each work-item moves 16 contiguous channels)
// and the transpose happens in SLM, so the quantize phase still sees the exact
// per-channel 32-value MX block that the UE8M0 scale contract requires. Scale
// rounding matches V2QuantMXFP8V, so the payload is bit-identical to what the
// lane-per-channel form emitted.
template <typename T>
struct SageVQuantMX {
  static constexpr int kHeadDim = 128;
  // 64-token tile: each thread half then owns a COMPLETE 32-value MX group, so
  // the cross-half amax merge (and its extra group_barrier) disappears. V2's
  // V2QuantMXFP8V_T<64> uses the same tile for the same reason.
  static constexpr int kTile = 64;
  static constexpr int kThreads = 256;
  static constexpr int kBlocksPerTile = kTile / 32;  // 2 MX groups per tile
  static constexpr int kTileElems = kTile * kHeadDim;
  static constexpr int kSlmFloats = kTileElems;  // no amax staging needed

  const T* in;      // [rows, seq_len, head_dim] in the caller's pitches
  uint8_t* out;     // [rows, seq_pad, head_dim]  (packed, always)
  uint8_t* scale;   // [rows, head_dim, nblk_pad]  (d fastest)
  int seq_len;
  int seq_pad;
  int head_dim;
  int nblk_pad;
  int in_stride_s;  // == head_dim for packed HND, == in_heads * head_dim for NHD
  int in_stride_h;
  int in_stride_b;
  int in_heads;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<32>};
  }

  void operator()(sycl::nd_item<3> item) const {
    const int sblk = int(item.get_group(0));
    const int dblk = int(item.get_group(1));
    const int row = int(item.get_group(2));
    const int s0 = sblk * kTile;
    const int dbase = dblk * kHeadDim;

    const int tid = int(item.get_local_id(0));
    // Coalesced load: work-item `tid` owns 16 contiguous channels of 4 tokens
    // (tid/8 picks the token, tid%8 the 16-channel chunk).
    const int token0 = tid / 8;
    const int d0 = (tid % 8) * 16;

    auto slm_ptr = sycl::ext::oneapi::group_local_memory_for_overwrite<float[kSlmFloats]>(
        item.get_group());
    float* slm = *slm_ptr;

    using VecT = SageVec<T, 8>;
    // row is a flattened (batch, head) index; the read follows the caller's
    // pitches, the write is always packed.
    const T* src_row = in + (size_t)(row / in_heads) * in_stride_b +
                       (size_t)(row % in_heads) * in_stride_h + dbase;
    CUTLASS_PRAGMA_UNROLL
    for (int tt = 0; tt < kTile / 32; ++tt) {
      const int token = token0 + tt * 32;
      const int st = s0 + token;
      float* dst = slm + token * kHeadDim + d0;
      if (st < seq_len) {
        const T* p = src_row + size_t(st) * in_stride_s + d0;
        CUTLASS_PRAGMA_UNROLL
        for (int k = 0; k < 2; ++k) {
          VecT v = *reinterpret_cast<const VecT*>(p + k * 8);
          CUTLASS_PRAGMA_UNROLL
          for (int e = 0; e < 8; ++e) dst[k * 8 + e] = static_cast<float>(v.v[e]);
        }
      } else {
        CUTLASS_PRAGMA_UNROLL
        for (int e = 0; e < 16; ++e) dst[e] = 0.0f;
      }
    }
    sycl::group_barrier(item.get_group());

    // Quantize: work-item tid owns 32 sequence positions of one channel -- with
    // kTile == 64 that is exactly ONE MX group (tid < 128 handles group 0,
    // tid >= 128 group 1), so no cross-half reduction is required.
    const int d = tid & 127;
    const int half = tid >> 7;
    const int sl = half * (kTile / 2);
    float vals[kTile / 2];
    float amax = 0.0f;
    CUTLASS_PRAGMA_UNROLL
    for (int t = 0; t < kTile / 2; ++t) {
      const int st = sl + t;
      const bool valid = (s0 + st) < seq_len;
      const float v = valid ? slm[st * kHeadDim + d] : 0.0f;
      vals[t] = v;
      amax = sycl::fmax(amax, sycl::fabs(v));
    }

    float const target = sycl::fmax(amax / 448.0f, 1e-30f);
    const int e2 = sycl::clamp(static_cast<int>(sycl::ceil(sycl::log2(target))), -127, 127);
    float const inv = sycl::exp2(-float(e2));
    // Group-major, channel-fastest: the PV scale loads see one contiguous
    // head_dim-wide scale row per 32-token group. Each half now owns a whole MX
    // group, so BOTH halves write -- unconditionally, including the padded tail
    // blocks (whose payload is all zero), so the buffer can be at::empty.
    {
      const int grp = sblk * kBlocksPerTile + half;
      if (grp < nblk_pad) {
        scale[(size_t(row) * nblk_pad + grp) * head_dim + dbase + d] =
            uint8_t(e2 + 127);
      }
    }

    // The byte view aliases the float tile, so every quantize-phase read must
    // retire before any byte write.
    sycl::group_barrier(item.get_group());
    uint8_t* qslm = reinterpret_cast<uint8_t*>(slm);
    CUTLASS_PRAGMA_UNROLL
    for (int t = 0; t < kTile / 2; ++t) {
      const int st = sl + t;
      if ((s0 + st) < seq_len)
        qslm[st * kHeadDim + d] =
            sage_to_e4m3(sycl::clamp(vals[t] * inv, -448.0f, 448.0f));
    }
    sycl::group_barrier(item.get_group());

    // Coalesced store, same mapping as the load.
    using VecO = SageVec<uint8_t, 16>;
    uint8_t* dst_row = out + size_t(row) * seq_pad * head_dim + dbase;
    CUTLASS_PRAGMA_UNROLL
    for (int tt = 0; tt < kTile / 32; ++tt) {
      const int token = token0 + tt * 32;
      const int st = s0 + token;
      if (st < seq_pad) {
        uint8_t* q = dst_row + size_t(st) * head_dim + d0;
        const uint8_t* src = qslm + token * kHeadDim + d0;
        VecO vout;
        CUTLASS_PRAGMA_UNROLL
        for (int e = 0; e < 16; ++e)
          vout.v[e] = (s0 + token) < seq_len ? src[e] : uint8_t(0);
        *reinterpret_cast<VecO*>(q) = vout;
      }
    }
  }
};

template <typename T>
static void quantize_v_mx(sycl::queue& queue, const T* in, uint8_t* out, uint8_t* scale,
                          int rows, int seq_len, int seq_pad, int head_dim,
                          int in_stride_s = -1, int in_stride_h = -1, int in_stride_b = -1,
                          int in_heads = 0) {
  int nblk_pad = num_quant_blocks(seq_pad, SAGE_MX_GROUP);
  if (in_stride_s < 0) in_stride_s = head_dim;
  if (in_heads <= 0) in_heads = rows;
  if (in_stride_h < 0) in_stride_h = int64_t(seq_len) * head_dim;
  if (in_stride_b < 0) in_stride_b = int64_t(rows / in_heads) * in_stride_h;
  if (head_dim == 128) {
    // Fast path: one workgroup per (64-token tile, 128-channel group, row).
    const int ntile = num_quant_blocks(seq_pad, SageVQuantMX<T>::kTile);
    deepklox::nd_launch<SageVQuantMX<T>>(
        queue,
        sycl::nd_range<3>(sycl::range<3>(size_t(ntile) * SageVQuantMX<T>::kThreads,
                                         size_t(head_dim / SageVQuantMX<T>::kHeadDim),
                                         size_t(rows)),
                          sycl::range<3>(SageVQuantMX<T>::kThreads, 1, 1)),
        SageVQuantMX<T>{in, out, scale, seq_len, seq_pad, head_dim, nblk_pad,
                        in_stride_s, in_stride_h, in_stride_b, in_heads});
    return;
  }
  // Generic head dimension: keep the lane-per-channel form (still correct for
  // the MX group contract, just not coalesced across the tile). One subgroup
  // per 32-channel block, so the launch width is (head_dim / 32) * 32 lanes.
  deepklox::nd_launch<SageVQuantMXGeneric<T>>(
      queue,
      sycl::nd_range<3>(sycl::range<3>(size_t(head_dim / SAGE_MX_GROUP) * 32,
                                       size_t(nblk_pad), size_t(rows)),
                        sycl::range<3>(32, 1, 1)),
      SageVQuantMXGeneric<T>{in, out, scale, seq_len, seq_pad, head_dim, nblk_pad,
                             in_stride_s, in_stride_h, in_stride_b, in_heads});
}

// ---------------------------------------------------------------------------
// Host validation and launch
// ---------------------------------------------------------------------------

// nhd selects which of the two non-batch extents is the head count:
//   packed HND [B, H, S, D]  -> heads = size(1), seq = size(2)
//   NHD        [B, S, H, D]  -> heads = size(2), seq = size(1)
static void check_qkv(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                      bool nhd) {
  TORCH_CHECK(q.is_xpu() && k.is_xpu() && v.is_xpu(), "Q/K/V must be on XPU");
  TORCH_CHECK(q.dtype() == k.dtype() && q.dtype() == v.dtype(),
              "Q/K/V must have the same dtype");
  TORCH_CHECK(q.dtype() == at::ScalarType::Half || q.dtype() == at::ScalarType::BFloat16,
              "sageattn supports float16 and bfloat16");
  TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4,
              "sageattn V1 expects rank-4 tensors");
  TORCH_CHECK(q.stride(3) == 1 && k.stride(3) == 1 && v.stride(3) == 1,
              "Q/K/V must have a contiguous head dimension");
  int D = q.size(3);
  TORCH_CHECK(D == 64 || D == 128 || D == 256, "sageattn supports head_dim 64, 128 and 256");
  TORCH_CHECK(k.size(3) == D && v.size(3) == D, "Q/K/V head_dim mismatch");
  TORCH_CHECK(q.size(0) == k.size(0) && q.size(0) == v.size(0),
              "Q/K/V batch mismatch");
  const int hq = nhd ? int(q.size(2)) : int(q.size(1));
  const int sq = nhd ? int(q.size(1)) : int(q.size(2));
  const int hkv = nhd ? int(k.size(2)) : int(k.size(1));
  const int skv = nhd ? int(k.size(1)) : int(k.size(2));
  TORCH_CHECK(k.size(1) == v.size(1) && k.size(2) == v.size(2) &&
                  k.size(0) == v.size(0) && k.stride(1) == v.stride(1) &&
                  k.stride(2) == v.stride(2),
              "K/V shape and stride mismatch");
  TORCH_CHECK(q.size(0) > 0 && hq > 0 && sq > 0 && hkv > 0 && skv > 0,
              "Q/K/V extents must be positive");
  TORCH_CHECK(hq % hkv == 0, "num_heads_q must be a multiple of num_heads_kv");
  TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous(),
              "Q/K/V must be contiguous tensors (HND or NHD)");
}

struct QuantizedV1 {
  at::Tensor q_data, q_scale, k_data, k_scale, v_data, v_scale;
  int batch, heads_q, heads_kv, seq_q, seq_kv, seq_q_pad, seq_kv_pad, head_dim;
  at::ScalarType dtype;
};

template <typename T>
static QuantizedV1 quantize_v1(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                               bool smooth_k, bool nhd) {
  auto& queue = at::xpu::getCurrentXPUStream().queue();
  // Shapes are logical either way; only the source PITCHES differ.
  //   packed HND [B,H,S,D]: stride(d)=1, stride(s)=D,     stride(h)=S*D
  //   NHD        [B,S,H,D]: stride(d)=1, stride(s)=H*D,   stride(h)=D
  const int D = int(q.size(3));
  const int B = int(q.size(0));
  const int Hq = nhd ? int(q.size(2)) : int(q.size(1));
  const int Sq = nhd ? int(q.size(1)) : int(q.size(2));
  const int Hkv = nhd ? int(k.size(2)) : int(k.size(1));
  const int Skv = nhd ? int(k.size(1)) : int(k.size(2));
  const int Sq_pad = round_up(Sq, v1_tile_q(D));
  const int Skv_pad = round_up(Skv, SAGE_BLOCK_SIZE);

  // Source pitches for one operand. NHD rows are H_heads*D apart and adjacent
  // heads are D apart; packed HND is the mirror image.
  auto src_pitches = [&](int heads, int seq, int& s_s, int& s_h, int& s_b) {
    if (nhd) {
      s_s = heads * D;
      s_h = D;
      s_b = seq * heads * D;
    } else {
      s_s = D;
      s_h = seq * D;
      s_b = heads * seq * D;
    }
  };
  int q_ss, q_sh, q_sb, k_ss, k_sh, k_sb, v_ss, v_sh, v_sb;
  src_pitches(Hq, Sq, q_ss, q_sh, q_sb);
  src_pitches(Hkv, Skv, k_ss, k_sh, k_sb);
  src_pitches(Hkv, Skv, v_ss, v_sh, v_sb);

  auto u8 = q.options().dtype(at::kByte);
  auto f32 = q.options().dtype(at::kFloat);
  auto tensor_opts = q.options();

  int nblk_q = num_quant_blocks(Sq_pad, SAGE_BLOCK_SIZE);
  int nblk_k = num_quant_blocks(Skv_pad, SAGE_BLOCK_SIZE);
  int nblk_v = num_quant_blocks(Skv_pad, SAGE_MX_GROUP);

  QuantizedV1 out;
  out.batch = B;
  out.heads_q = Hq;
  out.heads_kv = Hkv;
  out.seq_q = Sq;
  out.seq_kv = Skv;
  out.seq_q_pad = Sq_pad;
  out.seq_kv_pad = Skv_pad;
  out.head_dim = D;
  out.dtype = q.scalar_type();

  // Every buffer is fully written by the quantizers: SageQuantBlock zeroes the
  // padded Q/K rows and writes a scale for every padded block, SageVQuantMX does
  // the same for V (payload and scale grid). So all six can be at::empty --
  // at::zeros would only add a pure memset of the full operand set per call.
  out.q_data = at::empty({B, Hq, Sq_pad, D}, u8);
  out.k_data = at::empty({B, Hkv, Skv_pad, D}, u8);
  out.q_scale = at::empty({B, Hq, nblk_q}, f32);
  out.k_scale = at::empty({B, Hkv, nblk_k}, f32);
  out.v_data = at::empty({B, Hkv, Skv_pad, D}, u8);
  out.v_scale = at::empty({B, Hkv, nblk_v, D}, u8);

  at::Tensor k_bias;
  const T* k_bias_ptr = nullptr;
  if (smooth_k) {
    k_bias = at::empty({int64_t(B) * Hkv * D}, tensor_opts);
    compute_seq_mean_bias<T>(queue, (const T*)k.data_ptr(), (T*)k_bias.data_ptr(),
                             B * Hkv, Skv, D, k_ss, k_sh, k_sb, Hkv);
    k_bias_ptr = (const T*)k_bias.data_ptr();
  }

  quant_per_block<T>(queue, (const T*)q.data_ptr(), (int8_t*)out.q_data.data_ptr(),
                     (float*)out.q_scale.data_ptr(), B * Hq, Sq, Sq_pad, D, nullptr,
                     q_ss, q_sh, q_sb, Hq);
  quant_per_block<T>(queue, (const T*)k.data_ptr(), (int8_t*)out.k_data.data_ptr(),
                     (float*)out.k_scale.data_ptr(), B * Hkv, Skv, Skv_pad, D, k_bias_ptr,
                     k_ss, k_sh, k_sb, Hkv);
  quantize_v_mx<T>(queue, (const T*)v.data_ptr(), (uint8_t*)out.v_data.data_ptr(),
                   (uint8_t*)out.v_scale.data_ptr(), B * Hkv, Skv, Skv_pad, D,
                   v_ss, v_sh, v_sb, Hkv);
  return out;
}

static void launch_v1(sycl::queue& queue, const QuantizedV1& q, void* o, int is_causal,
                      float softmax_scale, float* lse, bool nhd_output = false) {
  sageattn::detail::V1Options opts{};
  opts.queue = &queue;
  opts.q = q.q_data.data_ptr();
  opts.k = q.k_data.data_ptr();
  opts.v = q.v_data.data_ptr();
  opts.o = o;
  opts.qscale = q.q_scale.data_ptr();
  opts.kscale = q.k_scale.data_ptr();
  opts.vscale = q.v_scale.data_ptr();
  opts.is_causal = is_causal != 0;
  opts.batch = q.batch;
  opts.num_heads_q = q.heads_q;
  opts.num_heads_kv = q.heads_kv;
  opts.seq_len_qo = q.seq_q;
  opts.seq_len_kv = q.seq_kv;
  opts.seq_len_qo_padded = q.seq_q_pad;
  opts.seq_len_kv_padded = q.seq_kv_pad;
  opts.head_size_qk = q.head_dim;
  opts.head_size_vo = q.head_dim;
  opts.softmax_scale = softmax_scale;
  opts.lse = lse;
  opts.nhd_output = nhd_output;

  using namespace sageattn::detail;
  const bool half = q.dtype == at::ScalarType::Half;
  if (q.head_dim == 128) {
    half ? launch_sage_fp16_128(opts) : launch_sage_bf16_128(opts);
  } else if (q.head_dim == 256) {
    half ? launch_sage_fp16_256(opts) : launch_sage_bf16_256(opts);
  } else {
    half ? launch_sage_fp16_64(opts) : launch_sage_bf16_64(opts);
  }
}

template <typename T>
static void run_v1(sycl::queue& queue, const at::Tensor& q, const at::Tensor& k,
                   const at::Tensor& v, at::Tensor& o, int is_causal, float softmax_scale,
                   bool smooth_k, float* lse, bool nhd = false) {
  QuantizedV1 quant = quantize_v1<T>(q, k, v, smooth_k, nhd);
  TORCH_CHECK(o.is_contiguous(), "sageattn V1 output must be contiguous");
  // No padding round-trip: the epilogue predicates its stores against the
  // logical seq_len_qo, so it writes the caller's buffer directly even when Sq
  // is not a multiple of the kernel Q tile. For NHD the same store just uses the
  // transposed output pitch.
  launch_v1(queue, quant, o.data_ptr(), is_causal, softmax_scale, lse, nhd);
}

// ---------------------------------------------------------------------------
// Public split entries
// ---------------------------------------------------------------------------

std::vector<at::Tensor> sageattn_v1_quantize(const at::Tensor& q, const at::Tensor& k,
                                             const at::Tensor& v, bool smooth_k,
                                             bool nhd) {
  constexpr char const* op = "sageattn_v1_quantize";
  check_qkv(q, k, v, nhd);
  TORCH_CHECK(is_xe3p_arch(q.get_device()), op, ": requires an Xe3P (CRI) device");
  c10::DeviceGuard device_guard(q.device());
  QuantizedV1 out;
  if (q.scalar_type() == at::kHalf) {
    out = quantize_v1<sycl::half>(q, k, v, smooth_k, nhd);
  } else {
    out = quantize_v1<sycl::ext::oneapi::bfloat16>(q, k, v, smooth_k, nhd);
  }
  return {out.q_data, out.q_scale, out.k_data, out.k_scale, out.v_data, out.v_scale};
}

void sageattn_v1_attend(const at::Tensor& q_data, const at::Tensor& q_scale,
                        const at::Tensor& k_data, const at::Tensor& k_scale,
                        const at::Tensor& v_data, const at::Tensor& v_scale, at::Tensor& o,
                        int layout_code, bool is_causal, float softmax_scale, int64_t seq_q,
                        int64_t seq_kv, at::Tensor lse) {
  constexpr char const* op = "sageattn_v1_attend";
  TORCH_CHECK(!(lse.defined() && lse.numel() > 0), op,
              ": LSE output is not supported by SageAttention V1");
  TORCH_CHECK(q_data.is_xpu() && q_scale.is_xpu() && k_data.is_xpu() && k_scale.is_xpu() &&
                  v_data.is_xpu() && v_scale.is_xpu() && o.is_xpu(),
              op, ": all tensors must be on XPU");
  TORCH_CHECK(layout_code == 0 || layout_code == 1, op,
              ": layout_code must be 0 (HND output) or 1 (NHD output); V1 operands "
              "are always packed HND");
  const bool nhd_out = (layout_code == 1);
  TORCH_CHECK(o.is_contiguous(), op, ": output must be contiguous");
  TORCH_CHECK(is_xe3p_arch(q_data.get_device()), op, ": requires an Xe3P (CRI) device");
  TORCH_CHECK(q_data.scalar_type() == at::kByte && k_data.scalar_type() == at::kByte &&
                  v_data.scalar_type() == at::kByte,
              op, ": quantized payloads must be uint8");
  TORCH_CHECK(q_scale.scalar_type() == at::kFloat && k_scale.scalar_type() == at::kFloat &&
                  v_scale.scalar_type() == at::kByte,
              op, ": scale tensors have the wrong dtype");

  c10::DeviceGuard device_guard(q_data.device());
  auto& queue = at::xpu::getCurrentXPUStream().queue();

  TORCH_CHECK(q_data.dim() == 4 && k_data.dim() == 4 && v_data.dim() == 4,
              op, ": payloads must be rank-4 [B, H, S, D] uint8 tensors");
  QuantizedV1 q;
  q.batch = int(q_data.size(0));
  q.heads_q = int(q_data.size(1));
  q.head_dim = int(q_data.size(3));
  q.seq_q = int(seq_q);
  q.seq_q_pad = int(q_data.size(2));
  q.heads_kv = int(k_data.size(1));
  q.seq_kv = int(seq_kv);
  q.seq_kv_pad = int(v_data.size(2));
  q.dtype = o.scalar_type();
  q.q_data = q_data;
  q.q_scale = q_scale;
  q.k_data = k_data;
  q.k_scale = k_scale;
  q.v_data = v_data;
  q.v_scale = v_scale;

  // Validate what `check_qkv` validates on the fused entry. The payloads here
  // are hand-buildable -- the quantize entry is public and its outputs can be
  // reshaped or stitched together -- so nothing above this point has ruled out
  // a zero head count or an unsupported head_dim. Both matter:
  //   * a zero heads_kv divides by zero in the GQA check below;
  //   * an unsupported head_dim would otherwise fall through launch_v1()'s
  //     if/else-if/else and run the D=64 launcher over a wider row, reading the
  //     wrong stride and writing only part of the output.
  TORCH_CHECK(q.batch > 0 && q.heads_q > 0 && q.heads_kv > 0,
              op, ": batch and head counts must be positive");
  TORCH_CHECK(q.head_dim == 64 || q.head_dim == 128 || q.head_dim == 256,
              op, ": head_dim must be 64, 128 or 256, got ", q.head_dim);
  TORCH_CHECK(q_data.size(3) == q.k_data.size(3) &&
                  q_data.size(3) == q.v_data.size(3),
              op, ": q/k/v payloads must agree on head_dim");

  TORCH_CHECK(q.heads_q % q.heads_kv == 0, op, ": num_heads_q must be a multiple of num_heads_kv");
  TORCH_CHECK(q.seq_kv_pad >= q.seq_kv && q.seq_kv_pad % 64 == 0,
              op, ": V payload must be padded to a 64-token row");
  TORCH_CHECK(q.seq_q_pad == round_up(q.seq_q, v1_tile_q(q.head_dim)),
              op, ": Q payload must be padded to one kernel Q tile");
  TORCH_CHECK(q.seq_kv_pad == round_up(q.seq_kv, SAGE_BLOCK_SIZE),
              op, ": K/V payloads must be padded to 64-token rows");
  TORCH_CHECK(q_data.is_contiguous() && k_data.is_contiguous() && v_data.is_contiguous() &&
                  q_scale.is_contiguous() && k_scale.is_contiguous() &&
                  v_scale.is_contiguous(),
              op, ": operands must be contiguous");
  const int nblk_q = (q.seq_q_pad + SAGE_BLOCK_SIZE - 1) / SAGE_BLOCK_SIZE;
  const int nblk_k = (q.seq_kv_pad + SAGE_BLOCK_SIZE - 1) / SAGE_BLOCK_SIZE;
  const int nblk_v = (q.seq_kv_pad + SAGE_MX_GROUP - 1) / SAGE_MX_GROUP;
  TORCH_CHECK(q_scale.dim() == 3 && q_scale.size(0) == q.batch &&
                  q_scale.size(1) == q.heads_q && q_scale.size(2) == nblk_q,
              op, ": q_scale must be [B, Hq, ceil(Sq_pad/64)]");
  TORCH_CHECK(k_scale.dim() == 3 && k_scale.size(0) == q.batch &&
                  k_scale.size(1) == q.heads_kv && k_scale.size(2) == nblk_k,
              op, ": k_scale must be [B, Hkv, ceil(Skv_pad/64)]");
  TORCH_CHECK(k_data.size(0) == q.batch && k_data.size(1) == q.heads_kv &&
                  k_data.size(2) == q.seq_kv_pad && k_data.size(3) == q.head_dim,
              op, ": k_data must be [B, Hkv, Skv_pad, D]");
  TORCH_CHECK(v_data.size(0) == q.batch && v_data.size(1) == q.heads_kv &&
                  v_data.size(2) == q.seq_kv_pad && v_data.size(3) == q.head_dim,
              op, ": v_data must be [B, Hkv, Skv_pad, D]");
  TORCH_CHECK(q.seq_q > 0 && q.seq_q <= q.seq_q_pad && q.seq_q_pad % v1_tile_q(q.head_dim) == 0,
              op, ": seq_q must be positive and fit the padded Q payload");
  // The output may be laid out either way; it is written by the epilogue in one
  // pass through the stride, so there is no transpose either way.
  if (nhd_out) {
    TORCH_CHECK(o.size(0) == q.batch && o.size(1) == q.seq_q &&
                    o.size(2) == q.heads_q && o.size(3) == q.head_dim,
                op, ": NHD output must be [B, Sq, Hq, D]");
  } else {
    TORCH_CHECK(o.size(0) == q.batch && o.size(1) == q.heads_q &&
                    o.size(2) == q.seq_q && o.size(3) == q.head_dim,
                op, ": HND output must be [B, Hq, Sq, D]");
  }
  TORCH_CHECK(o.scalar_type() == at::kHalf || o.scalar_type() == at::kBFloat16,
              op, ": output must be float16 or bfloat16");
  TORCH_CHECK(v_scale.dim() == 4 && v_scale.size(0) == q.batch &&
                  v_scale.size(1) == q.heads_kv && v_scale.size(2) == nblk_v &&
                  v_scale.size(3) == q.head_dim,
              op, ": v_scale must be [B, Hkv, ceil(Skv_pad/32), D]");
  float* lse_ptr = (lse.defined() && lse.numel() > 0) ? lse.data_ptr<float>() : nullptr;
  // Same as run_v1(): the epilogue predicates its stores against the logical
  // seq_len_qo, so the caller's [B, Hq, Sq, D] buffer is written directly. The
  // previous padding round-trip here allocated a Sq_pad-tall tensor and copied
  // the crop back, leaving the tail of the output untouched -- the split path
  // produced garbage rows for every Sq that is not a multiple of the Q tile.
  launch_v1(queue, q, o.data_ptr(), is_causal ? 1 : 0, softmax_scale, lse_ptr, nhd_out);
}

// ---------------------------------------------------------------------------
// Combined entry (quantize + attend)
// ---------------------------------------------------------------------------

void sageattn_fwd(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, at::Tensor& o,
                  int layout_code, bool is_causal, float softmax_scale, bool smooth_k,
                  at::Tensor lse) {
  constexpr char const* op = "sageattn";
  TORCH_CHECK(!(lse.defined() && lse.numel() > 0), op,
              ": LSE output is not supported by SageAttention V1");
  // layout_code 0 = packed HND [B,H,S,D], 1 = NHD [B,S,H,D]. Both are consumed
  // in place: the quantizers read the caller's pitches and the epilogue stores
  // through the matching output pitch, so neither direction needs a copy.
  TORCH_CHECK(layout_code == 0 || layout_code == 1, op,
              ": layout_code must be 0 (HND) or 1 (NHD)");
  const bool nhd = (layout_code == 1);
  check_qkv(q, k, v, nhd);
  TORCH_CHECK(o.is_xpu() && o.is_contiguous(), op, ": output must be contiguous on XPU");
  TORCH_CHECK(o.scalar_type() == q.scalar_type(), op, ": output dtype must follow Q");
  const int64_t o_b = q.size(0);
  const int64_t o_d = q.size(3);
  const int64_t o_h = nhd ? q.size(2) : q.size(1);
  const int64_t o_s = nhd ? q.size(1) : q.size(2);
  TORCH_CHECK(o.dim() == 4 && o.size(0) == o_b && o.size(3) == o_d &&
                  (nhd ? (o.size(1) == o_s && o.size(2) == o_h)
                       : (o.size(1) == o_h && o.size(2) == o_s)),
              op, ": output must match Q's shape and layout");
  TORCH_CHECK(is_xe3p_arch(q.get_device()), op, ": requires an Xe3P (CRI) device");
  c10::DeviceGuard device_guard(q.device());
  auto& queue = at::xpu::getCurrentXPUStream().queue();
  float* lse_ptr = (lse.defined() && lse.numel() > 0) ? lse.data_ptr<float>() : nullptr;
  if (q.scalar_type() == at::kHalf) {
    run_v1<sycl::half>(queue, q, k, v, o, is_causal, softmax_scale, smooth_k, lse_ptr, nhd);
  } else {
    run_v1<sycl::ext::oneapi::bfloat16>(queue, q, k, v, o, is_causal, softmax_scale, smooth_k,
                                        lse_ptr, nhd);
  }
}

void sageattn_varlen_fwd(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                         at::Tensor& o, const at::Tensor& cu_seqlens_q,
                         const at::Tensor& cu_seqlens_k, int max_seqlen_q, int max_seqlen_k,
                         bool is_causal, float softmax_scale, bool smooth_k) {
  auto& queue = at::xpu::getCurrentXPUStream().queue();
  TORCH_CHECK(q.is_xpu() && k.is_xpu() && v.is_xpu() && o.is_xpu(),
              "All tensors must be on XPU");
  TORCH_CHECK(cu_seqlens_q.is_xpu() && cu_seqlens_k.is_xpu(), "cu_seqlens must be on XPU");
  TORCH_CHECK(is_xe3p_arch(q.get_device()), "sageattn_varlen: requires an Xe3P (CRI) device");

  (void)max_seqlen_q;
  (void)max_seqlen_k;
  const int* q_seqlens = cu_seqlens_q.data_ptr<int>();
  const int* k_seqlens = cu_seqlens_k.data_ptr<int>();
  int batch = cu_seqlens_q.size(0) - 1;
  int Hq = q.size(1), D = q.size(2), Hkv = k.size(1);
  TORCH_CHECK(D == 64 || D == 128 || D == 256,
              "sageattn_varlen supports head_dim 64, 128 and 256");

  for (int b = 0; b < batch; b++) {
    int qs = q_seqlens[b], ks = k_seqlens[b];
    int sq_raw = q_seqlens[b + 1] - qs;
    int sk_raw = k_seqlens[b + 1] - ks;
    if (sq_raw == 0) continue;
    if (sk_raw == 0) {
      o.narrow(0, qs, sq_raw).zero_();
      continue;
    }

    // Pad to at least one Q tile so the block-2D loads stay in bounds.
    int min_tile_q = (D == 128) ? 512 : (D == 256 ? 256 : 128);
    int sq = std::max(sq_raw, min_tile_q);
    int sk = std::max(sk_raw, min_tile_q);

    auto pad_to = [&](const at::Tensor& t, int offset, int src_len, int padded_len) {
      int Hd = t.size(1);
      auto padded = at::zeros({1, Hd, padded_len, D}, t.options());
      auto src_view = t.narrow(0, offset, src_len).transpose(0, 1).unsqueeze(0);
      padded.narrow(2, 0, src_len).copy_(src_view);
      return padded;
    };

    auto qv = pad_to(q, qs, sq_raw, sq);
    auto kv = pad_to(k, ks, sk_raw, sk);
    auto vv = pad_to(v, ks, sk_raw, sk);
    auto ov_tmp = at::zeros({1, Hq, sq, D}, o.options());

    if (q.dtype() == at::ScalarType::Half) {
      run_v1<sycl::half>(queue, qv, kv, vv, ov_tmp, is_causal && (sq_raw <= sk_raw),
                         softmax_scale, smooth_k, nullptr);
    } else {
      run_v1<sycl::ext::oneapi::bfloat16>(queue, qv, kv, vv, ov_tmp,
                                          is_causal && (sq_raw <= sk_raw), softmax_scale,
                                          smooth_k, nullptr);
    }

    auto out_view = ov_tmp.narrow(2, 0, sq_raw).squeeze(0).transpose(0, 1);
    o.narrow(0, qs, sq_raw).copy_(out_view);
  }
}

}  // namespace FLASH_NAMESPACE
