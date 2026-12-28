/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * SageAttention V2 forward: FP8 (per-token-block E4M3) and MXFP8 (E4M3 + UE8M0
 * block scale) with optional Q/K/V sequence-mean smoothing.
 *
 * References: https://arxiv.org/abs/2411.10958 (SageAttention2, ICML 2025)
 *             https://arxiv.org/abs/2505.11594 (SageAttention3, microscaling)
 *
 * FP8: Q/K smoothed, quantized to E4M3 with a per-token-block (64 tokens)
 *   absmax scale; V smoothed and quantized to E4M3 with a per-channel absmax
 *   scale over the whole KV sequence ([B, Hkv, D]), matching SageAttention2's
 *   `per_channel_fp8`. Uses native E4M3 DPAS (no operand
 *   conversion). Q smooth -> q_corr correction; V smooth -> mu_V re-added to the
 *   output.
 * MXFP8 (CRI only, default): Q/K/V smoothed, quantized to E4M3 with a UE8M0
 *   (power-of-two) scale per 32-element block along the GEMM K dimension,
 *   dispatched to the native block-scaled (BDPAS) FMHA kernel. Q smooth ->
 *   q_corr correction; V smooth -> mu_V re-added post-kernel.
 **************************************************************************************************/

#include <torch/torch.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/core/DeviceGuard.h>

#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdlib>
#include <limits>
#include <vector>

#include "../../namespace_config.h"
#include "../../flash_common_xpu.hpp"
#include "../../sycl_launch.h"
#include "../../utils.h"
#include "../hmt/sageattn_hmt_launch.hpp"
#include "../v1/sageattn_launcher.hpp"
#include "sageattn_v2_fwd.h"
#include "sageattn_v2_launcher.hpp"
#include "sageattn_v2_instantiations.hpp"

namespace FLASH_NAMESPACE {

using sageattn::detail::V2Options;

constexpr float kFP8Max = 448.0f;  // E4M3 max magnitude
constexpr int kMXGroupSize = 32;   // MXFP8 block size along GEMM K dim
constexpr int kFP8BlockSize = 64;  // FP8 scale block
// The mainloop turns the per-K-tile scale index into a pair of shifts.
static_assert((kFP8BlockSize & (kFP8BlockSize - 1)) == 0, "scale block size must be a power of two");
static_assert((kMXGroupSize & (kMXGroupSize - 1)) == 0, "scale block size must be a power of two");
constexpr int kQuantWgSize = 256;  // work-group size of the quantization kernels
constexpr int kQuantVec = 8;       // elements per lane per pass (16B in / 8B out)
// V2MeanPartial assigns 4 contiguous channels per lane of a 32-lane subgroup, so
// one pass covers 128 channels; head_dim 256 needs a second pass over the
// channel dimension.
constexpr int kMeanChanPerPass = 128;
constexpr int kQuantSubgroups = kQuantWgSize / 32;
constexpr float kFloatMax = 3.402823466e+38f;  // min/max reduction identity

// Naturally aligned vector so IGC emits one wide load/store per access.
template <typename U, int N>
struct alignas(sizeof(U) * N) V2Vec {
  U v[N];
};

// Q, K and V are processed by a single launch of each helper kernel: these are
// small bandwidth-bound kernels and the per-submission cost dominates them.
constexpr int kMaxJobs = 3;

// Unrolled compare/select so IGC never falls back to indirect register
// addressing on the per-job arrays.
template <typename P>
CUTLASS_DEVICE P pick(const P (&arr)[kMaxJobs], int j) {
  P r = arr[0];
  CUTLASS_PRAGMA_UNROLL
  for (int i = 1; i < kMaxJobs; ++i) {
    if (i == j) r = arr[i];
  }
  return r;
}

// RNE float -> E4M3 for values the caller already clamped to [-kFP8Max, kFP8Max].
// cutlass::float_e4m3_t's constructor falls back to a fully general software
// path outside CUDA (NaN/Inf/saturation branches), which dominates this kernel.
CUTLASS_DEVICE uint8_t to_e4m3_clamped(float x) {
  constexpr uint32_t kDenormMagic = 141u << 23;  // 2^14: aligns e4m3 subnormals into the low bits
  uint32_t bits = sycl::bit_cast<uint32_t>(x);
  uint32_t sign = bits & 0x80000000u;
  uint32_t mag = bits ^ sign;
  uint32_t out;
  if (mag < (121u << 23)) {  // |x| < 2^-6, below the smallest e4m3 normal
    float shifted = sycl::bit_cast<float>(mag) + sycl::bit_cast<float>(kDenormMagic);
    out = sycl::bit_cast<uint32_t>(shifted) - kDenormMagic;
  } else {
    uint32_t mant_odd = (mag >> 20) & 1u;  // round-half-to-even tie break
    out = (mag - (120u << 23) + 0x7ffffu + mant_odd) >> 20;
  }
  return uint8_t(out | (sign >> 24));
}

inline int job_of(const int* ends, int njobs, size_t idx, size_t& local) {
  int j = 0;
  while (j + 1 < njobs && idx >= size_t(ends[j])) ++j;
  local = idx - (j == 0 ? size_t(0) : size_t(ends[j - 1]));
  return j;
}

// ===========================================================================
// Device kernels
// ===========================================================================

// Partial sequence sum of a [num_rows, seq_len, head_dim] tensor, plus the
// partial per-channel min/max for jobs that also need a per-channel FP8 scale.
// One subgroup owns one (row, seq chunk) and walks the whole token row of
// head_dim 4 contiguous channels per lane at a time (kMeanChanPerPass channels
// per pass). Output layout is [num_rows, nsplit, head_dim].
template <typename T>
struct V2MeanPartial {
  const T* in[kMaxJobs];
  float* out[kMaxJobs];
  float* out_max[kMaxJobs];  // optional, same layout as out
  float* out_min[kMaxJobs];
  int seq_len[kMaxJobs];
  int nsplit[kMaxJobs];
  int chunk[kMaxJobs];
  int unit_end[kMaxJobs];
  // Row (b*H+h) starts at in + b*in_stride_b + h*in_stride_h, and token t adds
  // t*in_stride_s. Packed HND and native NHD differ only in these pitches.
  int in_stride_s[kMaxJobs];
  int in_stride_h[kMaxJobs];
  int in_stride_b[kMaxJobs];
  int in_heads[kMaxJobs];
  int njobs;
  int head_dim;
  size_t nunits;
  const int32_t *head_map = nullptr;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<32>};
  }

  void operator()(sycl::nd_item<1> item) const {
    size_t unit = item.get_group(0) * (256 / 32) + (item.get_local_id(0) / 32);
    if (unit >= nunits) return;
    int const lane_d = int(item.get_local_id(0) % 32) * 4;

    size_t local;
    int j = job_of(unit_end, njobs, unit, local);
    int loc = int(local);  // unit_end is int, so this fits in 32 bits
    int row = loc / nsplit[j];
    int split = loc - row * nsplit[j];
    int t_begin = split * chunk[j];
    int t_end = t_begin + chunk[j] < seq_len[j] ? t_begin + chunk[j] : seq_len[j];

    float* const out_row = out[j] + local * head_dim;
    float* const ox_base = pick(out_max, j);
    float* const on_base = ox_base ? pick(out_min, j) : nullptr;
    int const tstride = in_stride_s[j];
    int const src_head =
        head_map ? head_map[row % in_heads[j]] : row % in_heads[j];
    size_t const row_base = size_t(row / in_heads[j]) * in_stride_b[j] +
                            size_t(src_head) * in_stride_h[j] +
                            size_t(t_begin) * tstride;

    // Lanes past head_dim on a narrow head_dim skip the loop entirely, which is
    // what the former `if (d >= head_dim) return;` did for head_dim 64.
    for (int d = lane_d; d < head_dim; d += kMeanChanPerPass) {
      const T* p = in[j] + row_base + d;
      float* o = out_row + d;
      float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
      if (!ox_base) {
        for (int t = t_begin; t < t_end; ++t, p += tstride) {
          V2Vec<T, 4> vin = *reinterpret_cast<const V2Vec<T, 4>*>(p);
          a0 += static_cast<float>(vin.v[0]);
          a1 += static_cast<float>(vin.v[1]);
          a2 += static_cast<float>(vin.v[2]);
          a3 += static_cast<float>(vin.v[3]);
        }
        o[0] = a0; o[1] = a1; o[2] = a2; o[3] = a3;
        continue;
      }

      float x0 = -kFloatMax, x1 = -kFloatMax, x2 = -kFloatMax, x3 = -kFloatMax;
      float n0 = kFloatMax, n1 = kFloatMax, n2 = kFloatMax, n3 = kFloatMax;
      for (int t = t_begin; t < t_end; ++t, p += tstride) {
        V2Vec<T, 4> vin = *reinterpret_cast<const V2Vec<T, 4>*>(p);
        float f0 = static_cast<float>(vin.v[0]);
        float f1 = static_cast<float>(vin.v[1]);
        float f2 = static_cast<float>(vin.v[2]);
        float f3 = static_cast<float>(vin.v[3]);
        a0 += f0; a1 += f1; a2 += f2; a3 += f3;
        x0 = sycl::fmax(x0, f0); x1 = sycl::fmax(x1, f1);
        x2 = sycl::fmax(x2, f2); x3 = sycl::fmax(x3, f3);
        n0 = sycl::fmin(n0, f0); n1 = sycl::fmin(n1, f1);
        n2 = sycl::fmin(n2, f2); n3 = sycl::fmin(n3, f3);
      }
      o[0] = a0; o[1] = a1; o[2] = a2; o[3] = a3;
      float* ox = ox_base + local * head_dim + d;
      float* on = on_base + local * head_dim + d;
      ox[0] = x0; ox[1] = x1; ox[2] = x2; ox[3] = x3;
      on[0] = n0; on[1] = n1; on[2] = n2; on[3] = n3;
    }
  }
};

// Sequence-mean reduction with two tokens per subgroup and eight independent
// channel accumulators per lane. The legacy kernel used one token per
// iteration and only four accumulators, leaving the load/add chain exposed.
// Lanes 0..15 own token t and lanes 16..31 token t+1; the two halves are
// combined with one xor-16 shuffle at the end.
template <typename T>
struct V2MeanPartialV2 {
  const T* in[kMaxJobs];
  float* out[kMaxJobs];
  int seq_len[kMaxJobs];
  int nsplit[kMaxJobs];
  int chunk[kMaxJobs];
  int unit_end[kMaxJobs];
  int in_stride_s[kMaxJobs];
  int in_stride_h[kMaxJobs];
  int in_stride_b[kMaxJobs];
  int in_heads[kMaxJobs];
  int njobs;
  int head_dim;
  size_t nunits;
  const int32_t *head_map = nullptr;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<32>};
  }

  void operator()(sycl::nd_item<1> item) const {
    size_t unit = item.get_group(0) * (256 / 32) + (item.get_local_id(0) / 32);
    if (unit >= nunits) return;
    auto sg = item.get_sub_group();
    int lane = int(item.get_local_id(0) % 32);

    size_t local;
    int j = job_of(unit_end, njobs, unit, local);
    int loc = int(local);
    int row = loc / nsplit[j];
    int split = loc - row * nsplit[j];
    int t_begin = split * chunk[j];
    int t_end = t_begin + chunk[j] < seq_len[j] ? t_begin + chunk[j] : seq_len[j];

    float* const out_row = out[j] + local * head_dim;
    int const tstride = in_stride_s[j];
    int const src_head =
        head_map ? head_map[row % in_heads[j]] : row % in_heads[j];
    size_t const row_base = size_t(row / in_heads[j]) * in_stride_b[j] +
                            size_t(src_head) * in_stride_h[j];
    int const d0 = (lane & 15) * 8;
    int const token_half = lane >> 4;
    using VecT = V2Vec<T, 8>;
    float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    int t = t_begin + token_half;
    for (; t + 1 < t_end; t += 2) {
      const T* p = in[j] + row_base + size_t(t) * tstride + d0;
      VecT vin = *reinterpret_cast<const VecT*>(p);
      CUTLASS_PRAGMA_UNROLL
      for (int e = 0; e < 8; ++e) a[e] += static_cast<float>(vin.v[e]);
    }
    if (t < t_end) {
      const T* p = in[j] + row_base + size_t(t) * tstride + d0;
      VecT vin = *reinterpret_cast<const VecT*>(p);
      CUTLASS_PRAGMA_UNROLL
      for (int e = 0; e < 8; ++e) a[e] += static_cast<float>(vin.v[e]);
    }

    CUTLASS_PRAGMA_UNROLL
    for (int e = 0; e < 8; ++e)
      a[e] += sycl::permute_group_by_xor(sg, a[e], 16u);
    if (lane < 16) {
      CUTLASS_PRAGMA_UNROLL
      for (int e = 0; e < 8; ++e) out_row[d0 + e] = a[e];
    }
  }
};

// Sum the nsplit partials and divide by seq_len -> mean [num_rows, head_dim].
// For jobs with min/max partials this also emits the per-channel E4M3 scale
// amax(x - c)/448 and its reciprocal, where c is the channel mean when the
// tensor is smoothed and 0 otherwise.
//
// There are only num_rows * head_dim outputs, so one work-item per output leaves
// the machine idle behind a long dependent chain of strided loads. Each output
// is instead reduced by kRedSlices lanes of one subgroup and combined with an
// XOR butterfly, which keeps that many loads in flight.
constexpr int kRedSlices = 8;

struct V2MeanReduce {
  const float* partial[kMaxJobs];
  const float* partial_max[kMaxJobs];  // optional
  const float* partial_min[kMaxJobs];
  float* mean[kMaxJobs];            // optional
  float* chan_scale[kMaxJobs];      // optional [num_rows, head_dim]
  float* chan_inv_scale[kMaxJobs];
  float chan_center[kMaxJobs];      // 1 => scale is taken around the mean, 0 => around zero
  int nsplit[kMaxJobs];
  float inv_seq_len[kMaxJobs];
  int elem_end[kMaxJobs];
  int njobs;
  int head_dim;
  size_t total;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<32>};
  }

  void operator()(sycl::nd_item<1> item) const {
    auto sg = item.get_sub_group();
    size_t g = item.get_global_id(0);
    int slice = int(g % kRedSlices);
    size_t i = g / kRedSlices;
    bool valid = i < total;
    if (!valid) i = 0;  // out-of-range lanes still have to enter the butterfly

    size_t li;
    int j = job_of(elem_end, njobs, i, li);
    int loc = int(li);  // elem_end is int, so this fits in 32 bits
    size_t off = size_t(loc / head_dim) * nsplit[j] * head_dim + (loc % head_dim)
                 + size_t(slice) * head_dim;
    int ns = nsplit[j];
    size_t stride = size_t(head_dim) * kRedSlices;

    float* mo = pick(mean, j);
    float s = 0.f;
    if (mo) {
      const float* p = partial[j] + off;
      for (int k = slice; k < ns; k += kRedSlices, p += stride) s += *p;
    }

    const float* pmax = pick(partial_max, j);
    float vmax = -kFloatMax, vmin = kFloatMax;
    if (pmax) {
      const float* px = pmax + off;
      const float* pn = pick(partial_min, j) + off;
      for (int k = slice; k < ns; k += kRedSlices, px += stride, pn += stride) {
        vmax = sycl::fmax(vmax, *px);
        vmin = sycl::fmin(vmin, *pn);
      }
    }

    CUTLASS_PRAGMA_UNROLL
    for (uint32_t m = 1; m < uint32_t(kRedSlices); m <<= 1) {
      s += sycl::permute_group_by_xor(sg, s, m);
      vmax = sycl::fmax(vmax, sycl::permute_group_by_xor(sg, vmax, m));
      vmin = sycl::fmin(vmin, sycl::permute_group_by_xor(sg, vmin, m));
    }
    if (!valid || slice != 0) return;

    float mu = s * inv_seq_len[j];
    if (mo) mo[li] = mu;
    if (pmax) {
      float c = pick(chan_center, j) * mu;
      float amax = sycl::fmax(sycl::fmax(vmax - c, c - vmin), 0.f);
      pick(chan_scale, j)[li] = amax / kFP8Max;
      pick(chan_inv_scale, j)[li] = amax > 0.f ? kFP8Max / amax : 0.f;
    }
  }
};

// Quantize to E4M3 with one scale per (row = b*H+h, block of kFP8BlockSize
// tokens), after optional mean subtraction. Scales: [num_rows, n_blk], which is
// the layout the kernel indexes as (b*H+h)*ceil(S/blk) + blk.
template <typename T>
struct V2QuantFP8Block {
  const T* in[kMaxJobs];
  uint8_t* out[kMaxJobs];
  float* scales[kMaxJobs];       // [num_rows, n_blk]
  int n_blk[kMaxJobs];
  int seq_len[kMaxJobs];
  int group_end[kMaxJobs];
  int in_stride_s[kMaxJobs];
  int in_stride_h[kMaxJobs];
  int in_stride_b[kMaxJobs];
  int in_heads[kMaxJobs];
  int njobs;
  int head_dim;
  size_t ngroups;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<32>};
  }

  void operator()(sycl::nd_item<1> item) const { run(item, item.get_group(0)); }

  CUTLASS_DEVICE void run(sycl::nd_item<1> item, size_t gid) const {
    if (gid >= ngroups) return;
    size_t local;
    int j = job_of(group_end, njobs, gid, local);

    const T* in_p = pick(in, j);
    uint8_t* out_p = pick(out, j);
    float* scales_p = pick(scales, j);
    int nblk = pick(n_blk, j);
    int slen = pick(seq_len, j);

    int loc = int(local);  // group_end is int, so this fits in 32 bits
    int row_id = loc / nblk;
    int blk_id = loc - row_id * nblk;

    int const heads = pick(in_heads, j);
    int const sstride = pick(in_stride_s, j);
    size_t const in_base = size_t(row_id / heads) * pick(in_stride_b, j)
                         + size_t(row_id % heads) * pick(in_stride_h, j)
                         + size_t(blk_id) * kFP8BlockSize * sstride;
    size_t const out_base =
        (size_t(row_id) * slen + size_t(blk_id) * kFP8BlockSize) * head_dim;
    int remaining = slen - blk_id * kFP8BlockSize;
    int tokens = remaining < kFP8BlockSize ? remaining : int(kFP8BlockSize);
    float* scale_out = scales_p + size_t(row_id) * nblk + blk_id;

    if (tokens == kFP8BlockSize && head_dim == 128) {
      quant_full<128>(item, in_p + in_base, out_p + out_base, sstride, scale_out);
    } else if (tokens == kFP8BlockSize && head_dim == 64) {
      quant_full<64>(item, in_p + in_base, out_p + out_base, sstride, scale_out);
    } else if (tokens == kFP8BlockSize && head_dim == 256) {
      quant_full<256>(item, in_p + in_base, out_p + out_base, sstride, scale_out);
    } else {
      quant_tail(item, in_p + in_base, out_p + out_base, tokens * head_dim, sstride,
                 scale_out);
    }
  }

  // Two-stage absmax: subgroup shuffles plus one SLM round trip. The generic
  // reduce_over_group(group) costs an extra barrier here.
  CUTLASS_DEVICE static float block_absmax(sycl::nd_item<1> item, float local_max) {
    auto slm = sycl::ext::oneapi::group_local_memory_for_overwrite<float[kQuantSubgroups]>(
        item.get_group());
    float* s = *slm;
    auto sg = item.get_sub_group();
    float sg_max = sycl::reduce_over_group(sg, local_max, sycl::maximum<float>{});
    if (sg.get_local_id()[0] == 0) s[sg.get_group_id()[0]] = sg_max;
    sycl::group_barrier(item.get_group());
    float blk_max = s[0];
    CUTLASS_PRAGMA_UNROLL
    for (int i = 1; i < kQuantSubgroups; ++i) blk_max = sycl::fmax(blk_max, s[i]);
    return blk_max;
  }

  // kQuantVec channels of token `tok`; consecutive tokens are `sstride` apart
  // (sstride == HeadDim for the packed HND staging buffers).
  static CUTLASS_DEVICE V2Vec<T, kQuantVec> load_vec(const T* src, int tok, int ch,
                                                     int sstride) {
    return *reinterpret_cast<const V2Vec<T, kQuantVec>*>(
        src + size_t(tok) * sstride + size_t(ch) * kQuantVec);
  }

  // Full kFP8BlockSize-token tile: every lane moves kQuantVec elements per pass
  // with the trip count known at compile time, so `cache` stays in registers.
  template <int HeadDim>
  CUTLASS_DEVICE void quant_full(sycl::nd_item<1> item, const T* src, uint8_t* dst,
                                 int sstride, float* scale_out) const {
    constexpr int kCount = kFP8BlockSize * HeadDim;
    constexpr int kPerPass = kQuantWgSize * kQuantVec;
    constexpr int kPasses = kCount / kPerPass;
    using VecIn = V2Vec<T, kQuantVec>;
    using VecOut = V2Vec<uint8_t, kQuantVec>;

    int tid = static_cast<int>(item.get_local_id(0));
    constexpr int kVecPerTok = HeadDim / kQuantVec;
    VecOut* out_v = reinterpret_cast<VecOut*>(dst);

    float cache[kPasses * kQuantVec];
    float local_max = 0.0f;
    CUTLASS_PRAGMA_UNROLL
    for (int p = 0; p < kPasses; ++p) {
      int vidx = p * kQuantWgSize + tid;
      VecIn vin = load_vec(src, vidx / kVecPerTok, vidx % kVecPerTok, sstride);
      CUTLASS_PRAGMA_UNROLL
      for (int e = 0; e < kQuantVec; ++e) {
        float val = static_cast<float>(vin.v[e]);
        cache[p * kQuantVec + e] = val;
        local_max = sycl::fmax(local_max, sycl::fabs(val));
      }
    }
    float blk_max = block_absmax(item, local_max);
    if (tid == 0) *scale_out = blk_max / kFP8Max;
    float inv = blk_max > 0.0f ? kFP8Max / blk_max : 0.0f;

    CUTLASS_PRAGMA_UNROLL
    for (int p = 0; p < kPasses; ++p) {
      VecOut vout;
      CUTLASS_PRAGMA_UNROLL
      for (int e = 0; e < kQuantVec; ++e) {
        vout.v[e] = to_e4m3_clamped(sycl::clamp(cache[p * kQuantVec + e] * inv, -kFP8Max, kFP8Max));
      }
      out_v[p * kQuantWgSize + tid] = vout;
    }
  }

  // Ragged trailing block: re-read the input instead of caching it.
  CUTLASS_DEVICE void quant_tail(sycl::nd_item<1> item, const T* src, uint8_t* dst, int count,
                                 int sstride, float* scale_out) const {
    int tid = static_cast<int>(item.get_local_id(0));
    float local_max = 0.0f;
    for (int i = tid; i < count; i += kQuantWgSize) {
      int t = i / head_dim;
      float val = static_cast<float>(src[size_t(t) * sstride + (i - t * head_dim)]);
      local_max = sycl::fmax(local_max, sycl::fabs(val));
    }
    float blk_max = block_absmax(item, local_max);
    if (tid == 0) *scale_out = blk_max / kFP8Max;
    float inv = blk_max > 0.0f ? kFP8Max / blk_max : 0.0f;
    for (int i = tid; i < count; i += kQuantWgSize) {
      int t = i / head_dim;
      float val = static_cast<float>(src[size_t(t) * sstride + (i - t * head_dim)]);
      dst[i] = to_e4m3_clamped(sycl::clamp(val * inv, -kFP8Max, kFP8Max));
    }
  }
};

// Quantize [num_rows, seq_len, head_dim] to E4M3 with a per-channel scale,
// after optional mean subtraction. One workgroup owns one (row, token block).
// kQuantWgSize * kQuantVec is a multiple of head_dim, so a thread's channel
// offset is invariant across passes and the per-channel scale/mean are loaded
// once as vectors instead of per element.
template <typename T>
struct V2QuantFP8Channel {
  const T* in;
  const float* mean;       // optional [num_rows, head_dim]
  const float* inv_scale;  // [num_rows, head_dim]
  uint8_t* out;
  int seq_len;
  int head_dim;
  int n_blk;
  int in_stride_s;  // token pitch of `in` (== head_dim for packed HND)
  int in_stride_h;
  int in_stride_b;
  int in_heads;
  size_t ngroups;  // num_rows * n_blk

  void operator()(sycl::nd_item<1> item) const { run(item, item.get_group(0)); }

  CUTLASS_DEVICE void run(sycl::nd_item<1> item, size_t gid) const {
    if (gid >= ngroups) return;
    int row = int(gid / n_blk);
    int blk = int(gid) - row * n_blk;
    size_t const out_base =
        (size_t(row) * seq_len + size_t(blk) * kFP8BlockSize) * head_dim;
    size_t const in_base = size_t(row / in_heads) * in_stride_b
                         + size_t(row % in_heads) * in_stride_h
                         + size_t(blk) * kFP8BlockSize * in_stride_s;
    int remaining = seq_len - blk * kFP8BlockSize;
    int tokens = remaining < kFP8BlockSize ? remaining : int(kFP8BlockSize);
    int count = tokens * head_dim;

    using VecIn = V2Vec<T, kQuantVec>;
    using VecOut = V2Vec<uint8_t, kQuantVec>;
    using VecF = V2Vec<float, kQuantVec>;

    int tid = int(item.get_local_id(0));
    int d = (tid * kQuantVec) & (head_dim - 1);  // head_dim is a power of two
    VecF inv = *reinterpret_cast<const VecF*>(inv_scale + size_t(row) * head_dim + d);
    VecF mu{};
    if (mean) mu = *reinterpret_cast<const VecF*>(mean + size_t(row) * head_dim + d);

    for (int off = tid * kQuantVec; off < count; off += kQuantWgSize * kQuantVec) {
      size_t in_off = in_base + off;
      if (in_stride_s != head_dim) {
        int t = off / head_dim;
        in_off = in_base + size_t(t) * in_stride_s + (off - t * head_dim);
      }
      VecIn vin = *reinterpret_cast<const VecIn*>(in + in_off);
      VecOut vout;
      CUTLASS_PRAGMA_UNROLL
      for (int e = 0; e < kQuantVec; ++e) {
        float val = static_cast<float>(vin.v[e]) - mu.v[e];
        vout.v[e] = to_e4m3_clamped(sycl::clamp(val * inv.v[e], -kFP8Max, kFP8Max));
      }
      *reinterpret_cast<VecOut*>(out + out_base + off) = vout;
    }
  }
};

// Q/K block quantization and the per-channel V quantization share one launch,
// partitioned by workgroup id.
template <typename T>
struct V2QuantAndV {
  V2QuantFP8Block<T> quant;
  V2QuantFP8Channel<T> quant_v;
  size_t quant_groups;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<32>};
  }

  void operator()(sycl::nd_item<1> item) const {
    size_t gid = item.get_group(0);
    if (gid < quant_groups) {
      quant.run(item, gid);
    } else {
      quant_v.run(item, gid - quant_groups);
    }
  }
};

template <typename T, bool Rotate = false>
struct V2QuantMXFP8 {
  const T* in[kMaxJobs];
  uint8_t* out[kMaxJobs];        // E4M3 data, same size as in
  uint8_t* scale[kMaxJobs];      // UE8M0 block scales (kernel layout)
  int outer_rows[kMaxJobs];      // rows per outer (== seq_len for Q/K)
  int scale_pitch[kMaxJobs];
  int scale_head_stride[kMaxJobs];
  int row_end[kMaxJobs];
  // Input pitch of row (b*H+h): b*in_stride_b + h*in_stride_h, plus s*in_stride_s.
  int in_stride_s[kMaxJobs];
  int in_stride_h[kMaxJobs];
  int in_stride_b[kMaxJobs];
  int in_heads[kMaxJobs];
  const float* rot_signs;        // 128 FP32 +-1 signs, used only when Rotate
  int njobs;
  int block_dim;
  size_t nrows;
  const int32_t *head_map = nullptr;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<32>};
  }

  void operator()(sycl::nd_item<1> item) const {
    auto sg = item.get_sub_group();
    size_t gid = (size_t)item.get_group(0) * kQuantSubgroups + sg.get_group_id()[0];
    if (gid >= nrows) return;
    size_t row;
    int j = job_of(row_end, njobs, gid, row);

    int nblk = block_dim / kMXGroupSize;
    int lane = sg.get_local_id()[0];
    // Q/K scales have unit sequence stride, a padded block pitch, and
    // a 64-byte-aligned base for each (batch, head).
    int64_t outer = row / outer_rows[j];
    int s_idx = (int)(row % outer_rows[j]);
    // The staging buffer stays packed HND; only the read side follows the
    // caller's layout (in_stride_h == block_dim for HND).
    uint8_t* row_out = out[j] + row * block_dim;
    int const src_head =
        head_map ? head_map[outer % in_heads[j]] : outer % in_heads[j];
    const T *row_in = in[j] + (int64_t)(outer / in_heads[j]) * in_stride_b[j] +
                      (int64_t)src_head * in_stride_h[j] +
                      (int64_t)s_idx * in_stride_s[j];
    uint8_t *row_scale = scale[j] + outer * scale_head_stride[j] + s_idx;

    if constexpr (Rotate) {
      run_rot(sg, row_in, row_out, row_scale, j, lane);
    } else {
      run_plain(sg, row_in, row_out, row_scale, j, nblk, lane);
    }
  }

  CUTLASS_DEVICE void run_plain(sycl::sub_group sg, const T* row_in, uint8_t* row_out,
                                uint8_t* row_scale, int j, int nblk, int lane) const {
    for (int b = 0; b < nblk; ++b) {
      int d = b * kMXGroupSize + lane;
      float val = static_cast<float>(row_in[d]);
      float amax = sycl::fabs(val);
      amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>{});
      // UE8M0 scale = 2^ceil(log2(amax/448)) so that data/scale <= 448.
      float target = sycl::fmax(amax / kFP8Max, 1e-30f);
      int e2 = (int)sycl::ceil(sycl::log2(target));
      float inv = 1.0f / sycl::exp2((float)e2);
      if (lane == 0) {
        row_scale[b * scale_pitch[j]] = (uint8_t)(e2 + 127); // UE8M0 bias 127
      }
      row_out[d] = to_e4m3_clamped(sycl::clamp(val * inv, -kFP8Max, kFP8Max));
    }
  }

  // rh128 = randomized normalized Hadamard-128, fused before quantization.
  // Lane l owns d = 4*l .. 4*l+3, so the first two FWHT stages (stride 1, 2)
  // are register-local and the remaining five (stride 4..64) are lane XOR
  // 1,2,4,8,16. This preserves the same natural-order result as the Python
  // _rotate_qk_hadamard helper. The 32-channel MX block is lanes 8*b..8*b+7.
  CUTLASS_DEVICE void run_rot(sycl::sub_group sg, const T* row_in, uint8_t* row_out,
                              uint8_t* row_scale, int j, int lane) const {
    constexpr int kElems = 4;
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    using VecT = V2Vec<T, kElems>;
    using VecF = V2Vec<float, kElems>;
    using VecO = V2Vec<uint8_t, kElems>;

    VecT vin = *reinterpret_cast<const VecT*>(row_in + lane * kElems);
    VecF vs = *reinterpret_cast<const VecF*>(rot_signs + lane * kElems);
    float r[kElems];
    CUTLASS_PRAGMA_UNROLL
    for (int e = 0; e < kElems; ++e) r[e] = static_cast<float>(vin.v[e]) * vs.v[e];

    // FWHT stage 1 (stride 1) and stage 2 (stride 2), register-local.
    float a0 = r[0] + r[1], a1 = r[0] - r[1];
    float a2 = r[2] + r[3], a3 = r[2] - r[3];
    r[0] = a0 + a2;
    r[2] = a0 - a2;
    r[1] = a1 + a3;
    r[3] = a1 - a3;

    // FWHT stages 3..7 (stride 4..64) -> lane XOR 1..16.
    CUTLASS_PRAGMA_UNROLL
    for (int stage = 0; stage < 5; ++stage) {
      int const mask = 1 << stage;
      bool const upper = (lane & mask) != 0;
      CUTLASS_PRAGMA_UNROLL
      for (int e = 0; e < kElems; ++e) {
        float const other = sycl::permute_group_by_xor(sg, r[e], (uint32_t)mask);
        r[e] = upper ? (other - r[e]) : (r[e] + other);
      }
    }

    CUTLASS_PRAGMA_UNROLL
    for (int e = 0; e < kElems; ++e) r[e] *= kInvSqrt128;

    // Match the legacy path: round back to the input dtype before quantizing.
    float vals[kElems];
    CUTLASS_PRAGMA_UNROLL
    for (int e = 0; e < kElems; ++e) vals[e] = static_cast<float>(static_cast<T>(r[e]));

    int const blk = lane / 8;
    float amax = 0.0f;
    CUTLASS_PRAGMA_UNROLL
    for (int e = 0; e < kElems; ++e) amax = sycl::fmax(amax, sycl::fabs(vals[e]));
    CUTLASS_PRAGMA_UNROLL
    for (int stage = 0; stage < 3; ++stage) {
      float const other = sycl::permute_group_by_xor(sg, amax, (uint32_t)(1 << stage));
      amax = sycl::fmax(amax, other);
    }

    float const target = sycl::fmax(amax / kFP8Max, 1e-30f);
    int const e2 = (int)sycl::ceil(sycl::log2(target));
    float const inv = 1.0f / sycl::exp2((float)e2);
    if ((lane & 7) == 0) {
      row_scale[blk * scale_pitch[j]] = (uint8_t)(e2 + 127);
    }

    VecO vout;
    CUTLASS_PRAGMA_UNROLL
    for (int e = 0; e < kElems; ++e) {
      vout.v[e] = to_e4m3_clamped(sycl::clamp(vals[e] * inv, -kFP8Max, kFP8Max));
    }
    *reinterpret_cast<VecO*>(row_out + lane * kElems) = vout;
  }
};



// Token-major MXFP8 Q/K quantizer for NHD inputs.
//
// The head-major kernel gives each subgroup one 256 B row, so consecutive rows
// are H*D*2 bytes apart and each lane only ever holds 4 elements, so most of
// every transaction is wasted. With a token-major walk one token's Hq heads
// are adjacent in memory, so one subgroup reads 8 heads (2 KB) contiguously
// and one workgroup covers 8 consecutive tokens (64 rows) for the same head
// block.
//
// Lane map: lane l owns head `hblk*8 + l/4` and MX block `l%4` (32 elements),
// so the block amax needs no cross-lane reduction and the 128-point FWHT needs
// only two lane-XOR stages (stride 32 and 64) on top of five register stages.
// Stage order matches V2QuantMXFP8, so the quantized output is bit-identical.
template <typename T, bool Rotate>
struct V2QuantMXFP8NHD {
  const T* in[kMaxJobs];
  uint8_t* out[kMaxJobs];        // packed HND E4M3
  uint8_t *scale[kMaxJobs];      // [outer, D/32, padded S]
  int scale_pitch[kMaxJobs];
  int scale_head_stride[kMaxJobs];
  int heads[kMaxJobs];           // heads per job (multiple of 8)
  int seq[kMaxJobs];
  int64_t tokens[kMaxJobs];      // batch * seq
  int in_stride_s[kMaxJobs];
  int in_stride_h[kMaxJobs];
  int wg_end[kMaxJobs];          // cumulative workgroups per job
  const float* rot_signs;
  int njobs;
  size_t total_wgs;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<32>};
  }

  void operator()(sycl::nd_item<1> item) const {
    auto sg = item.get_sub_group();
    size_t wg = item.get_group(0);
    if (wg >= total_wgs) return;

    size_t local;
    int j = job_of(wg_end, njobs, wg, local);
    int const H = heads[j];
    int const S = seq[j];
    int const hb_count = H / 8;
    int const hblk = int(local % hb_count);
    int const tblk = int(local / hb_count);

    int const lane = sg.get_local_id()[0];
    int64_t t = (int64_t)tblk * kQuantSubgroups + sg.get_group_id()[0];
    if (t >= tokens[j]) return;

    int const h = hblk * 8 + lane / 4;
    int const ch = lane % 4;                 // 32-element MX block along D
    int64_t const b = t / S;
    int const s = int(t - b * S);
    int64_t const outer = b * H + h;

    // NHD: b*stride_b + s*stride_s == t*stride_s.
    const T* p = in[j] + t * in_stride_s[j] + (int64_t)h * in_stride_h[j] + ch * 32;
    uint8_t* q = out[j] + (outer * S + s) * 128 + ch * 32;
    uint8_t *row_scale = scale[j] + outer * scale_head_stride[j] + s;

    using VecT = V2Vec<T, 8>;
    using VecO = V2Vec<uint8_t, 16>;
    VecT vin[4];
    CUTLASS_PRAGMA_UNROLL
    for (int k = 0; k < 4; ++k)
      vin[k] = *reinterpret_cast<const VecT*>(p + k * 8);

    float vals[32];
    if constexpr (Rotate) {
      constexpr float kInvSqrt128 = 0.08838834764831845f;
      CUTLASS_PRAGMA_UNROLL
      for (int e = 0; e < 32; ++e) {
        float x = static_cast<float>(vin[e / 8].v[e % 8]);
        vals[e] = x * rot_signs[ch * 32 + e];
      }
      // FWHT-128: five register stages (stride 1..16) then two lane stages
      // (stride 32, 64 -> lane XOR 1, 2).
      CUTLASS_PRAGMA_UNROLL
      for (int st = 1; st < 32; st <<= 1) {
        CUTLASS_PRAGMA_UNROLL
        for (int e = 0; e < 32; e += 2 * st) {
          CUTLASS_PRAGMA_UNROLL
          for (int k = 0; k < st; ++k) {
            float const a = vals[e + k], bb = vals[e + k + st];
            vals[e + k] = a + bb;
            vals[e + k + st] = a - bb;
          }
        }
      }
      CUTLASS_PRAGMA_UNROLL
      for (int stage = 0; stage < 2; ++stage) {
        int const mask = 1 << stage;
        bool const upper = (lane & mask) != 0;
        CUTLASS_PRAGMA_UNROLL
        for (int e = 0; e < 32; ++e) {
          float const other = sycl::permute_group_by_xor(sg, vals[e], (uint32_t)mask);
          vals[e] = upper ? (other - vals[e]) : (vals[e] + other);
        }
      }
      CUTLASS_PRAGMA_UNROLL
      for (int e = 0; e < 32; ++e)
        vals[e] = static_cast<float>(static_cast<T>(vals[e] * kInvSqrt128));
    } else {
      CUTLASS_PRAGMA_UNROLL
      for (int e = 0; e < 32; ++e)
        vals[e] = static_cast<float>(vin[e / 8].v[e % 8]);
    }

    float amax = 0.0f;
    CUTLASS_PRAGMA_UNROLL
    for (int e = 0; e < 32; ++e) amax = sycl::fmax(amax, sycl::fabs(vals[e]));

    // UE8M0 scale = 2^ceil(log2(amax/448)); same rounding as the head-major
    // kernel so both paths agree bit for bit.
    float const target = sycl::fmax(amax / kFP8Max, 1e-30f);
    int const e2 = (int)sycl::ceil(sycl::log2(target));
    float const inv = 1.0f / sycl::exp2((float)e2);
    row_scale[ch * scale_pitch[j]] = (uint8_t)(e2 + 127);

    CUTLASS_PRAGMA_UNROLL
    for (int k = 0; k < 2; ++k) {
      VecO vout;
      CUTLASS_PRAGMA_UNROLL
      for (int e = 0; e < 16; ++e) {
        vout.v[e] = to_e4m3_clamped(
            sycl::clamp(vals[k * 16 + e] * inv, -kFP8Max, kFP8Max));
      }
      *reinterpret_cast<VecO*>(q + k * 16) = vout;
    }
  }
};


// Token-major MXFP8 Q/K quantizer with 16 elements per lane.
//
// Try 2 gave each lane 32 contiguous elements. That mapping maximizes the
// bytes per load, but `float vals[32]` plus the HMT temporaries exceeds the
// register budget and IGC spills the butterfly to scratch. Here one subgroup
// covers four heads of one token: lane l owns head `hblk*4 + l/8` and the
// 16-element D chunk `l%8`. Every lane still reads 32 contiguous bytes, while
// the live HMT state is only 16 floats.
//
// The transform keeps the global stage order stride 1,2,4,...,64. Strides
// 1/2/4/8 are register-local and strides 16/32/64 are lane XOR 1/2/4, so the
// quantized output remains bit-identical to V2QuantMXFP8<T, true>.
template <typename T, bool kSignMask = true>
struct V2QuantMXFP8NHD16 {
  const T* in[kMaxJobs];
  uint8_t* out[kMaxJobs];        // packed HND E4M3
  uint8_t *scale[kMaxJobs];      // [outer, D/32, padded S]
  int scale_pitch[kMaxJobs];
  int scale_head_stride[kMaxJobs];
  int heads[kMaxJobs];           // heads per job (multiple of 4)
  int seq[kMaxJobs];
  int64_t tokens[kMaxJobs];      // batch * seq
  int in_stride_s[kMaxJobs];
  int in_stride_h[kMaxJobs];
  int wg_end[kMaxJobs];          // cumulative workgroups per job
  const float* rot_signs;        // legacy 128 FP32 signs, or nullptr
  const uint32_t* rot_mask;      // 4 packed sign words (bit=1 -> negate)
  int toks_per_sg;               // consecutive token blocks per subgroup
  int njobs;
  size_t total_wgs;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<32>};
  }

  void operator()(sycl::nd_item<1> item) const {
    auto sg = item.get_sub_group();
    size_t wg = item.get_group(0);
    if (wg >= total_wgs) return;

    size_t local;
    int j = job_of(wg_end, njobs, wg, local);
    int const H = heads[j];
    int const S = seq[j];
    int const hb_count = H / 4;
    int const hblk = int(local % hb_count);
    int const tblk = int(local / hb_count);

    int const lane = sg.get_local_id()[0];
    int const sglane = int(sg.get_group_id()[0]);
    int const h = hblk * 4 + lane / 8;
    int const dchunk = lane % 8;             // 16-element chunk along D

    // A subgroup walks `toks_per_sg` consecutive token blocks, so the job
    // decode, the pointer bases and the per-task index math are paid once per
    // group instead of once per 32-byte task. All lanes of the subgroup share
    // the same `t`, so the control flow stays uniform.
    int64_t const ntok = tokens[j];
    int64_t const tstep = (int64_t)kQuantSubgroups;
    int64_t t = (int64_t)tblk * (int64_t)toks_per_sg * tstep + sglane;
    if (t >= ntok) return;

    const T* const p_job = in[j] + (int64_t)h * in_stride_h[j] + dchunk * 16;
    uint8_t* const q_job = out[j] + dchunk * 16;
    uint8_t *const sc_job = scale[j] + (int64_t)h * scale_head_stride[j];
    int64_t const q_batch = (int64_t)H * S * 128;
    int64_t const sc_batch = (int64_t)H * scale_head_stride[j];

    // Walk the loop with incremental addresses: a per-iteration `t / S` plus
    // three 64-bit multiplies cost more than the rest of the index math.
    int64_t const in_ss = in_stride_s[j];
    int64_t b = t / S;
    int s = int(t - b * S);
    const T* p = p_job + t * in_ss;
    uint8_t* q = q_job + b * q_batch + ((int64_t)h * S + s) * 128;
    uint8_t* row_scale = sc_job + b * sc_batch + s;
    int64_t const p_step = tstep * in_ss;
    for (int it = 0; it < toks_per_sg; ++it) {
      if (t >= ntok) break;

    using VecT = V2Vec<T, 8>;
    using VecO = V2Vec<uint8_t, 16>;
    VecT vin[2];
    CUTLASS_PRAGMA_UNROLL
    for (int k = 0; k < 2; ++k)
      vin[k] = *reinterpret_cast<const VecT*>(p + k * 8);

    constexpr float kInvSqrt128 = 0.08838834764831845f;
    // The +/-1 rotation is a sign flip: one 32-bit word per 16-element chunk,
    // XORed into the FP32 sign bit. Avoids reloading a 128 B FP32 sign table
    // (eight d16u32 loads) for every 32 B of payload.
    uint32_t const sign_word = kSignMask
        ? (rot_mask[dchunk >> 1] >> ((dchunk & 1) * 16)) : 0u;
    float vals[16];
    CUTLASS_PRAGMA_UNROLL
    for (int e = 0; e < 16; ++e) {
      float const x = static_cast<float>(vin[e / 8].v[e % 8]);
      if (kSignMask) {
        uint32_t bits = sycl::bit_cast<uint32_t>(x);
        bits ^= ((sign_word >> e) & 1u) << 31;
        vals[e] = sycl::bit_cast<float>(bits);
      } else {
        vals[e] = x * rot_signs[dchunk * 16 + e];
      }
    }

    // Strides 1/2/4/8 stay in registers; 16/32/64 cross lanes 1/2/4.
    CUTLASS_PRAGMA_UNROLL
    for (int st = 1; st < 16; st <<= 1) {
      CUTLASS_PRAGMA_UNROLL
      for (int e = 0; e < 16; e += 2 * st) {
        CUTLASS_PRAGMA_UNROLL
        for (int k = 0; k < st; ++k) {
          float const a = vals[e + k], bb = vals[e + k + st];
          vals[e + k] = a + bb;
          vals[e + k + st] = a - bb;
        }
      }
    }
    CUTLASS_PRAGMA_UNROLL
    for (int stage = 0; stage < 3; ++stage) {
      int const mask = 1 << stage;
      bool const upper = (dchunk & mask) != 0;
      CUTLASS_PRAGMA_UNROLL
      for (int e = 0; e < 16; ++e) {
        float const other = sycl::permute_group_by_xor(sg, vals[e], (uint32_t)mask);
        vals[e] = upper ? (other - vals[e]) : (vals[e] + other);
      }
    }
    CUTLASS_PRAGMA_UNROLL
    for (int e = 0; e < 16; ++e)
      vals[e] = static_cast<float>(static_cast<T>(vals[e] * kInvSqrt128));

    float amax = 0.0f;
    CUTLASS_PRAGMA_UNROLL
    for (int e = 0; e < 16; ++e) amax = sycl::fmax(amax, sycl::fabs(vals[e]));
    // One 32-element MX block spans a pair of lanes (xor 1).
    amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 1u));

    float const target = sycl::fmax(amax / kFP8Max, 1e-30f);
    int const e2 = (int)sycl::ceil(sycl::log2(target));
    float const inv = 1.0f / sycl::exp2((float)e2);
    int const blk = dchunk / 2;
    if ((dchunk & 1) == 0)
      row_scale[blk * scale_pitch[j]] = (uint8_t)(e2 + 127);

      VecO vout;
      CUTLASS_PRAGMA_UNROLL
      for (int e = 0; e < 16; ++e) {
        vout.v[e] = to_e4m3_clamped(
            sycl::clamp(vals[e] * inv, -kFP8Max, kFP8Max));
      }
      *reinterpret_cast<VecO*>(q) = vout;

      t += tstep;
      p += p_step;
      s += int(tstep);
      if (s >= S) {
        s -= S;
        ++b;
        q = q_job + b * q_batch + ((int64_t)h * S + s) * 128;
        row_scale = sc_job + b * sc_batch + s;
      } else {
        q += (int64_t)tstep * 128;
        row_scale += tstep;
      }
    }
  }
};


// Token-major MXFP8 V quantizer for D=128.
//
// The legacy kernel gives every lane one channel and makes it walk 32 sequence
// positions with a 10 KB stride. Each subgroup load is only 64 B and the 32
// loads are separated by full token rows, so most of every transaction is wasted.
//
// This kernel processes a 32-token x 128-channel tile per workgroup. The load
// phase is fully coalesced (eight 16-B loads per token, 256 threads cover 32
// tokens). The tile is transposed through SLM so the quant phase still gets
// the exact per-channel 32-value MX block, then the E4M3 tile is written back
// coalesced. Arithmetic and scale rounding match V2QuantMXFP8V exactly.

// 8-elements-per-lane Q/K HMT variant. One subgroup covers two heads (16 lanes
// per head, 16 B per lane). The smaller live set lowers register pressure at
// the cost of twice as many subgroups and narrower stores than NHD16.
template <typename T>
struct V2QuantMXFP8NHD8 {
  const T* in[kMaxJobs];
  uint8_t* out[kMaxJobs];
  uint8_t* scale[kMaxJobs];
  int scale_pitch[kMaxJobs];
  int scale_head_stride[kMaxJobs];
  int heads[kMaxJobs];
  int seq[kMaxJobs];
  int64_t tokens[kMaxJobs];
  int in_stride_s[kMaxJobs];
  int in_stride_h[kMaxJobs];
  int wg_end[kMaxJobs];
  const float* rot_signs;
  int njobs;
  size_t total_wgs;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<32>};
  }

  void operator()(sycl::nd_item<1> item) const {
    auto sg = item.get_sub_group();
    size_t wg = item.get_group(0);
    if (wg >= total_wgs) return;
    size_t local;
    int j = job_of(wg_end, njobs, wg, local);
    int const H = heads[j];
    int const S = seq[j];
    int const hb_count = H / 2;
    int const hblk = int(local % hb_count);
    int const tblk = int(local / hb_count);
    int const lane = sg.get_local_id()[0];
    int64_t t = (int64_t)tblk * kQuantSubgroups + sg.get_group_id()[0];
    if (t >= tokens[j]) return;

    int const h = hblk * 2 + lane / 16;
    int const dchunk = lane & 15;
    int64_t const b = t / S;
    int const s = int(t - b * S);
    int64_t const outer = b * H + h;

    const T* p = in[j] + t * in_stride_s[j] + (int64_t)h * in_stride_h[j] + dchunk * 8;
    uint8_t* q = out[j] + (outer * S + s) * 128 + dchunk * 8;
    uint8_t *row_scale = scale[j] + outer * scale_head_stride[j] + s;
    using VecT = V2Vec<T, 8>;
    VecT vin = *reinterpret_cast<const VecT*>(p);

    constexpr float kInvSqrt128 = 0.08838834764831845f;
    float vals[8];
    CUTLASS_PRAGMA_UNROLL
    for (int e = 0; e < 8; ++e)
      vals[e] = static_cast<float>(vin.v[e]) * rot_signs[dchunk * 8 + e];
    CUTLASS_PRAGMA_UNROLL
    for (int st = 1; st < 8; st <<= 1) {
      CUTLASS_PRAGMA_UNROLL
      for (int e = 0; e < 8; e += 2 * st) {
        CUTLASS_PRAGMA_UNROLL
        for (int k = 0; k < st; ++k) {
          float const a = vals[e + k], bb = vals[e + k + st];
          vals[e + k] = a + bb;
          vals[e + k + st] = a - bb;
        }
      }
    }
    CUTLASS_PRAGMA_UNROLL
    for (int stage = 0; stage < 4; ++stage) {
      int const mask = 1 << stage;
      bool const upper = (dchunk & mask) != 0;
      CUTLASS_PRAGMA_UNROLL
      for (int e = 0; e < 8; ++e) {
        float const other = sycl::permute_group_by_xor(sg, vals[e], (uint32_t)mask);
        vals[e] = upper ? (other - vals[e]) : (vals[e] + other);
      }
    }
    CUTLASS_PRAGMA_UNROLL
    for (int e = 0; e < 8; ++e)
      vals[e] = static_cast<float>(static_cast<T>(vals[e] * kInvSqrt128));

    float amax = 0.0f;
    CUTLASS_PRAGMA_UNROLL
    for (int e = 0; e < 8; ++e) amax = sycl::fmax(amax, sycl::fabs(vals[e]));
    amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 1u));
    amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 2u));
    float const target = sycl::fmax(amax / kFP8Max, 1e-30f);
    int const e2 = (int)sycl::ceil(sycl::log2(target));
    float const inv = 1.0f / sycl::exp2((float)e2);
    int const blk = dchunk / 4;
    if ((dchunk & 3) == 0)
      row_scale[blk * scale_pitch[j]] = (uint8_t)(e2 + 127);

    using VecO = V2Vec<uint8_t, 8>;
    VecO vout;
    CUTLASS_PRAGMA_UNROLL
    for (int e = 0; e < 8; ++e)
      vout.v[e] = to_e4m3_clamped(sycl::clamp(vals[e] * inv, -kFP8Max, kFP8Max));
    *reinterpret_cast<VecO*>(q) = vout;
  }
};

// Match the P operand's key order within each MX group except in the peeled
// tile.
static inline int v2_vperm_slot(int token, int seq_len, bool interleave) {
  if (!interleave || token >= ((seq_len - 1) & ~63))
    return token;
  int const key = token & 31;
  return (token & ~31) | ((key & 15) * 2 + key / 16);
}

template <typename T, int kTile = 32>
struct V2QuantMXFP8V_T {
  const T* in;
  const float* mean;
  uint8_t* out;
  uint8_t* scale;
  int outer, seq_len, head_dim, nblk;  // nblk = MX blocks (32 tokens) along seq
  int ntile;                          // workgroups along seq (seq / kTokenTile)
  int in_stride_s, in_stride_h, in_stride_b, in_heads;
  int64_t nwork;
  bool interleave;

  static constexpr int kHeadDim = 128;
  static constexpr int kTokenTile = kTile;
  static constexpr int kThreads = 256;
  static constexpr int kTokPerThread = kTokenTile / 32;
  static constexpr int kPosPerThread = kTokenTile / 2;
  // 32-token tiles split one MX block across the two halves; 64-token tiles
  // give each half a whole MX block (so no cross-half amax merge).
  static constexpr int kBlocksPerTile = kTokenTile / 32;
  static constexpr int kTileElems = kTokenTile * kHeadDim;
  static constexpr int kSlmFloats = kTileElems + kThreads;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<32>};
  }

  void operator()(sycl::nd_item<3> item) const {
    int sblk = int(item.get_group(0));
    int h = int(item.get_group(1));
    int b = int(item.get_group(2));
    int o = b * in_heads + h;
    int s0 = sblk * kTokenTile;

    int tid = int(item.get_local_id(0));
    int token0 = tid / 8;
    int d0 = (tid % 8) * 16;
    int s = s0 + token0;

    auto slm_ptr = sycl::ext::oneapi::group_local_memory_for_overwrite<float[kSlmFloats]>(
        item.get_group());
    float* slm = *slm_ptr;

    // Coalesced load: each thread owns 16 contiguous channels of
    // kTokPerThread tokens of the tile.
    using VecT = V2Vec<T, 8>;
    CUTLASS_PRAGMA_UNROLL
    for (int tt = 0; tt < kTokPerThread; ++tt) {
      int token = token0 + tt * 32;
      int st = s0 + token;
      float* row = slm + token * kHeadDim + d0;
      if (st < seq_len) {
        const T* p = in + (int64_t)b * in_stride_b + (int64_t)st * in_stride_s
                      + (int64_t)h * in_stride_h + d0;
        CUTLASS_PRAGMA_UNROLL
        for (int k = 0; k < 2; ++k) {
          VecT v = *reinterpret_cast<const VecT*>(p + k * 8);
          CUTLASS_PRAGMA_UNROLL
          for (int e = 0; e < 8; ++e)
            row[k * 8 + e] = static_cast<float>(v.v[e]);
        }
      } else {
        CUTLASS_PRAGMA_UNROLL
        for (int e = 0; e < 16; ++e) row[e] = 0.0f;
      }
    }
    sycl::group_barrier(item.get_group());

    // Quant phase: one thread owns 16 sequence positions of one channel.
    int d = tid & 127;
    int half = tid >> 7;
    int sl = half * kPosPerThread;
    float mu = mean ? mean[(int64_t)o * kHeadDim + d] : 0.0f;
    float vals[kPosPerThread];
    float amax = 0.0f;
    CUTLASS_PRAGMA_UNROLL
    for (int t = 0; t < kPosPerThread; ++t) {
      int st = sl + t;
      bool valid = (s0 + st) < seq_len;
      float v = valid ? slm[st * kHeadDim + d] - mu : 0.0f;
      vals[t] = v;
      amax = sycl::fmax(amax, sycl::fabs(v));
    }
    if constexpr (kBlocksPerTile == 1) {
      // Both halves share one MX block: merge the two partial amax values.
      slm[kTileElems + tid] = amax;
      sycl::group_barrier(item.get_group());
      amax = sycl::fmax(amax, slm[kTileElems + (tid ^ 128)]);
    }

    float const target = sycl::fmax(amax / kFP8Max, 1e-30f);
    int const e2 = (int)sycl::ceil(sycl::log2(target));
    float const inv = 1.0f / sycl::exp2((float)e2);
    if ((kBlocksPerTile != 1 || half == 0) && (s0 + sl < seq_len)) {
      int const blkidx = sblk * kBlocksPerTile + (kBlocksPerTile == 1 ? 0 : half);
      scale[(int64_t)o * ((int64_t)kHeadDim * nblk) + (int64_t)blkidx * kHeadDim + d] =
          (uint8_t)(e2 + 127);
    }

    // The packed-byte view below aliases the float tile. A thread's byte store
    // can land on another thread's not-yet-read float, so every quant-phase
    // read must complete before any byte write.
    sycl::group_barrier(item.get_group());
    uint8_t* qslm = reinterpret_cast<uint8_t*>(slm);
    CUTLASS_PRAGMA_UNROLL
    for (int t = 0; t < kPosPerThread; ++t) {
      int st = sl + t;
      if (s0 + st < seq_len)
        qslm[st * kHeadDim + d] = to_e4m3_clamped(
            sycl::clamp(vals[t] * inv, -kFP8Max, kFP8Max));
    }
    sycl::group_barrier(item.get_group());

    // Coalesced store: same mapping as the load phase.
    using VecO = V2Vec<uint8_t, 16>;
    CUTLASS_PRAGMA_UNROLL
    for (int tt = 0; tt < kTokPerThread; ++tt) {
      int token = token0 + tt * 32;
      int st = s0 + token;
      if (st < seq_len) {
        int const slot = v2_vperm_slot(st, seq_len, interleave);
        uint8_t *q = out + ((int64_t)o * seq_len + slot) * kHeadDim + d0;
        uint8_t* row = qslm + token * kHeadDim + d0;
        VecO vout;
        CUTLASS_PRAGMA_UNROLL
        for (int e = 0; e < 16; ++e) vout.v[e] = row[e];
        *reinterpret_cast<VecO*>(q) = vout;
      }
    }
  }
};

template <typename T>
struct V2QuantMXFP8V {
  const T* in;         // [outer, seq_len, head_dim]
  const float* mean;   // optional [outer, head_dim]
  uint8_t* out;        // [outer, seq_len, head_dim]
  uint8_t* scale;      // [outer, D, ceil(seq_len/32)] kernel layout (d fastest)
  int outer, seq_len, head_dim;
  int in_stride_s;     // token pitch of `in` (== head_dim for packed HND)
  int in_stride_h;
  int in_stride_b;
  int in_heads;
  int64_t nsg;         // outer * (head_dim/32) * ceil(seq_len/32)
  const int32_t *head_map = nullptr;
  bool interleave;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<32>};
  }

  void operator()(sycl::nd_item<1> item) const {
    int64_t sg = (int64_t)item.get_global_id(0) / kMXGroupSize;
    if (sg >= nsg) return;
    int lane = item.get_local_id(0) % kMXGroupSize;
    int nblk = (seq_len + kMXGroupSize - 1) / kMXGroupSize;
    int dchunks = head_dim / kMXGroupSize;

    // Each lane owns one d, so the 32-element MX block (along seq) is entirely
    // lane-private: no cross-lane reduction, and every access is contiguous.
    int sblk = (int)(sg % nblk);
    int64_t t = sg / nblk;
    int d = (int)(t % dchunks) * kMXGroupSize + lane;
    int o = (int)(t / dchunks);

    // seq_len need not be a multiple of 32: the trailing block is partial, and
    // its tail must not be read/written (it belongs to the next (o) plane).
    // The kernel masks those key columns to -inf, so their V values are unused.
    int valid = seq_len - sblk * kMXGroupSize;
    if (valid > kMXGroupSize) valid = kMXGroupSize;

    int64_t const base_off =
        ((int64_t)o * seq_len + (int64_t)sblk * kMXGroupSize) * head_dim + d;
    int const src_head = head_map ? head_map[o % in_heads] : o % in_heads;
    size_t const in_off = size_t(o / in_heads) * in_stride_b +
                          size_t(src_head) * in_stride_h +
                          size_t(sblk) * kMXGroupSize * in_stride_s + d;
    const T* base = in + in_off;
    float mu = mean ? mean[(int64_t)o * head_dim + d] : 0.0f;

    float vals[kMXGroupSize];
    float amax = 0.0f;
#pragma unroll
    for (int s = 0; s < kMXGroupSize; ++s) {
      float val = s < valid ? static_cast<float>(base[(int64_t)s * in_stride_s]) - mu : 0.0f;
      vals[s] = val;
      amax = sycl::fmax(amax, sycl::fabs(val));
    }

    // UE8M0 scale = 2^ceil(log2(amax/448)) so that data/scale <= 448.
    float target = sycl::fmax(amax / kFP8Max, 1e-30f);
    int e2 = (int)sycl::ceil(sycl::log2(target));
    float inv = 1.0f / sycl::exp2((float)e2);

    // Scale layout is d-fastest, so lane -> d makes this store contiguous too.
    scale[(int64_t)o * ((int64_t)head_dim * nblk) + (int64_t)sblk * head_dim + d] =
        (uint8_t)(e2 + 127);

    uint8_t* out_base = out + base_off;
#pragma unroll
    for (int s = 0; s < kMXGroupSize; ++s) {
      if (s < valid) {
        int const origin = sblk * kMXGroupSize;
        int const slot =
            v2_vperm_slot(origin + s, seq_len, interleave) - origin;
        out_base[int64_t(slot) * head_dim] =
            to_e4m3_clamped(sycl::clamp(vals[s] * inv, -kFP8Max, kFP8Max));
      }
    }
  }
};

// Add the V sequence mean back to the output (V smooth correction for MXFP8,
// whose native kernel does not fuse it). O += v_mean[b, h_kv, d].
// HeadDim is a compile-time power of two so the row/lane split is shifts, and
// each work-item covers kQuantVec elements to amortize the two remaining divides.
template <typename T, int HeadDim>
struct V2AddVMean {
  T* out;              // [B, Hq, Sq, D] (HND) or [B, Sq, Hq, D] (NHD)
  const float* v_mean; // [B, Hkv, D]
  int num_heads_q, num_heads_kv, seq_len_q, heads_per_kv;
  bool nhd;            // out is [B, Sq, Hq, D] instead of [B, Hq, Sq, D]
  size_t nvec;
  const int32_t *head_map = nullptr;
  int out_stride_s = 0, out_stride_h = 0, out_stride_b = 0;

  void operator()(sycl::nd_item<1> item) const {
    size_t i = item.get_global_id(0);
    if (i >= nvec) return;
    // Walk the output buffer linearly so the read-modify-write stays
    // contiguous in both layouts; only the (b, hq, s) decode changes.
    size_t e = i * kQuantVec;
    int d = int(e % HeadDim);
    size_t tok = e / HeadDim;                  // one (b, hq, s) row
    int hq, s, b;
    if (nhd) {
      hq = int(tok % num_heads_q);
      s = int((tok / num_heads_q) % seq_len_q);
    } else {
      s = int(tok % seq_len_q);
      hq = int((tok / seq_len_q) % num_heads_q);
    }
    b = int(tok / (size_t(num_heads_q) * seq_len_q));
    int hkv = hq / heads_per_kv;
    const float* mu = v_mean + ((size_t)b * num_heads_kv + hkv) * HeadDim + d;

    using VecT = V2Vec<T, kQuantVec>;
    size_t out_offset = e;
    if (head_map) {
      out_offset = size_t(b) * out_stride_b +
                   size_t(head_map[hq]) * out_stride_h +
                   size_t(s) * out_stride_s + d;
    }
    VecT *p = reinterpret_cast<VecT *>(out + out_offset);
    VecT val = *p;
    CUTLASS_PRAGMA_UNROLL
    for (int k = 0; k < kQuantVec; ++k)
      val.v[k] = static_cast<T>(static_cast<float>(val.v[k]) + mu[k]);
    *p = val;
  }
};

// ===========================================================================
// Host helpers
// ===========================================================================

// Input pitch of a single tensor: row (b*H+h) starts at
// base + b*stride_b + h*stride_h and token s adds s*stride_s.
struct V2InputStrides {
  int s, h, b, heads;
};

// V2 kernel-variant selection is fixed. Each knob below picked between two
// compiled instantiations of the same math -- they differ only in work
// partitioning and register budget, never in results (except the two V-mean
// ones, which reassociate a float sum) -- so the only correct default was
// already the only value exercised. Keeping the knobs reachable as call
// parameters meant nine branches with no coverage proving they still worked,
// so they are now constants. To A/B a variant again, change the constant here
// and rebuild; every consumer reads them through this one block.
namespace v2tuning {
// Use the NHD (head-major) Q/K quantizer instead of the generic one.
constexpr bool kUseNhdQk = true;
// Use the 8-head legacy NHD Q/K kernel (requires H % 8 == 0).
constexpr bool kLegacyNhd = false;
// 8 selects V2QuantMXFP8NHD8, 16 the NHD16 kernel.
constexpr int kNhdElems = 16;
// Tokens per subgroup for the NHD16 kernel, clamped to [1, 32].
constexpr int kTokPerSg = 24;
// Use the precomputed sign table instead of computing signs in-kernel.
constexpr bool kSignTable = true;
// Use the 1D V quantizer instead of the tiled one (D=128 only).
constexpr bool kLegacyVQuant = false;
// 64-token V tile rather than the untiled instance.
constexpr bool kTile64 = true;
// Use the original V2MeanPartial mean kernel.
constexpr bool kMeanLegacy = false;
// Add the V mean back in a separate pass instead of inside the epilogue.
constexpr bool kSmoothVSeparate = false;
}  // namespace v2tuning

// Logical (batch, heads, seq, dim) view of the call. Quantized Q/K/V are always
// staged into packed HND; only the source reads and the epilogue writes of O
// follow the caller's layout.
struct V2Shape {
  int batch = 0, num_heads_q = 0, num_heads_kv = 0;
  int seq_len_q = 0, seq_len_kv = 0, head_dim = 0;
  bool nhd = false;
  int q_stride_s = 0, q_stride_h = 0, q_stride_b = 0;
  int k_stride_s = 0, k_stride_h = 0, k_stride_b = 0;
  int o_stride_s = 0, o_stride_h = 0, o_stride_b = 0;
};

// layout_code: 0 = HND [B, H, S, D], 1 = NHD [B, S, H, D].
static V2Shape v2_shape_of(const at::Tensor& q, const at::Tensor& k, int layout_code) {
  TORCH_CHECK(layout_code == 0 || layout_code == 1,
              "sageattn_v2: layout_code must be 0 (HND) or 1 (NHD), got ", layout_code);
  V2Shape s{};
  s.batch = q.size(0);
  if (layout_code == 0) {
    s.num_heads_q = q.size(1); s.seq_len_q = q.size(2);
    s.num_heads_kv = k.size(1); s.seq_len_kv = k.size(2);
  } else {
    s.seq_len_q = q.size(1); s.num_heads_q = q.size(2);
    s.seq_len_kv = k.size(1); s.num_heads_kv = k.size(2);
  }
  s.head_dim = q.size(3);
  s.nhd = (layout_code == 1);
  TORCH_CHECK(k.size(3) == s.head_dim, "sageattn_v2: Q/K head_dim mismatch");

  if (layout_code == 0) {
    s.q_stride_s = s.head_dim;
    s.q_stride_h = s.seq_len_q * s.head_dim;
    s.q_stride_b = s.num_heads_q * s.seq_len_q * s.head_dim;
    s.k_stride_s = s.head_dim;
    s.k_stride_h = s.seq_len_kv * s.head_dim;
    s.k_stride_b = s.num_heads_kv * s.seq_len_kv * s.head_dim;
    s.o_stride_s = s.head_dim;
    s.o_stride_h = s.seq_len_q * s.head_dim;
    s.o_stride_b = s.num_heads_q * s.seq_len_q * s.head_dim;
  } else {
    s.q_stride_s = s.num_heads_q * s.head_dim;
    s.q_stride_h = s.head_dim;
    s.q_stride_b = s.seq_len_q * s.num_heads_q * s.head_dim;
    s.k_stride_s = s.num_heads_kv * s.head_dim;
    s.k_stride_h = s.head_dim;
    s.k_stride_b = s.seq_len_kv * s.num_heads_kv * s.head_dim;
    s.o_stride_s = s.num_heads_q * s.head_dim;
    s.o_stride_h = s.head_dim;
    s.o_stride_b = s.seq_len_q * s.num_heads_q * s.head_dim;
  }
  return s;
}

// KV tensors are shaped like K for both layouts.
static inline V2InputStrides v2_kv_strides(const V2Shape& s) {
  return V2InputStrides{s.k_stride_s, s.k_stride_h, s.k_stride_b, s.num_heads_kv};
}
static inline V2InputStrides v2_q_strides(const V2Shape& s) {
  return V2InputStrides{s.q_stride_s, s.q_stride_h, s.q_stride_b, s.num_heads_q};
}

// Sequence means of up to kMaxJobs [num_rows, S, D] tensors, computed in one
// pair of launches. Result i is a contiguous [num_rows_i, D] float tensor,
// which the quant kernels index as mean[(b*H + h)*D + d].
//
// `chan_job` optionally selects one job for which the same reduction also
// yields the per-channel E4M3 scale used by SageAttention2's `per_channel_fp8`:
// amax(x - c) is recovered from the per-channel min/max as
// max(vmax - c, c - vmin), so V needs no extra pass.
template <typename T>
static std::vector<at::Tensor> seq_mean_batch(
    sycl::queue &queue, const std::vector<const at::Tensor *> &xs,
    const std::vector<int> &num_rows, const std::vector<int> &seq_lens,
    const std::vector<V2InputStrides> &strides, int head_dim, int chan_job = -1,
    float *chan_scale = nullptr, float *chan_inv_scale = nullptr,
    bool chan_around_mean = true, const int32_t *head_map = nullptr) {
  int njobs = int(xs.size());
  std::vector<at::Tensor> means;
  if (njobs == 0) return means;
  TORCH_CHECK(njobs <= kMaxJobs, "seq_mean_batch: too many jobs");
  TORCH_CHECK(int(strides.size()) == njobs, "seq_mean_batch: stride count mismatch");
  TORCH_CHECK(head_dim % 4 == 0 && head_dim <= 256,
              "seq_mean_batch expects head_dim in {64, 128, 256}");

  auto opts_f = at::TensorOptions().dtype(at::kFloat).device(xs[0]->device());
  V2MeanPartial<T> pk{};
  pk.head_map = head_map;
  V2MeanReduce rk{};
  pk.njobs = rk.njobs = njobs;
  pk.head_dim = rk.head_dim = head_dim;

  std::vector<at::Tensor> partials;
  size_t nunits = 0, nelems = 0;
  for (int j = 0; j < njobs; ++j) {
    // Split the sequence so there is enough parallelism even for few KV heads;
    // one subgroup handles one (row, chunk). The reduce is parallel over splits,
    // so this can target far more subgroups than there are output channels.
    int max_split = seq_lens[j] / 32 > 0 ? seq_lens[j] / 32 : 1;
    int nsplit = 1024 / (num_rows[j] > 0 ? num_rows[j] : 1);
    nsplit = nsplit < 1 ? 1 : (nsplit > max_split ? max_split : nsplit);
    int chunk = (seq_lens[j] + nsplit - 1) / nsplit;
    nsplit = (seq_lens[j] + chunk - 1) / chunk;

    // The chan_job partial buffer holds three planes: sum, max, min.
    long pstride = (long)num_rows[j] * nsplit * head_dim;
    means.push_back(at::empty({num_rows[j], head_dim}, opts_f));
    partials.push_back(at::empty({pstride * (j == chan_job ? 3 : 1)}, opts_f));

    nunits += size_t(num_rows[j]) * nsplit;
    nelems += size_t(num_rows[j]) * head_dim;
    float* pbase = partials[j].data_ptr<float>();
    pk.in[j] = (const T*)xs[j]->data_ptr();
    pk.out[j] = pbase;
    pk.seq_len[j] = seq_lens[j];
    pk.nsplit[j] = nsplit;
    pk.chunk[j] = chunk;
    pk.unit_end[j] = int(nunits);
    pk.in_stride_s[j] = strides[j].s;
    pk.in_stride_h[j] = strides[j].h;
    pk.in_stride_b[j] = strides[j].b;
    pk.in_heads[j] = strides[j].heads;
    rk.partial[j] = pbase;
    // The chan job's mean is dead unless the tensor is also smoothed.
    if (j != chan_job || chan_around_mean) rk.mean[j] = means[j].data_ptr<float>();
    rk.nsplit[j] = nsplit;
    rk.inv_seq_len[j] = 1.0f / float(seq_lens[j]);
    rk.elem_end[j] = int(nelems);
    if (j == chan_job) {
      pk.out_max[j] = pbase + pstride;
      pk.out_min[j] = pbase + 2 * pstride;
      rk.partial_max[j] = pbase + pstride;
      rk.partial_min[j] = pbase + 2 * pstride;
      rk.chan_scale[j] = chan_scale;
      rk.chan_inv_scale[j] = chan_inv_scale;
      rk.chan_center[j] = chan_around_mean ? 1.0f : 0.0f;
    }
  }
  pk.nunits = nunits;
  rk.total = nelems;

  size_t groups = (nunits + (256 / 32) - 1) / (256 / 32);
  if (head_dim == 128 && chan_job < 0 && !v2tuning::kMeanLegacy) {
    V2MeanPartialV2<T> pk2{};
    pk2.head_map = head_map;
    pk2.njobs = njobs;
    pk2.head_dim = head_dim;
    pk2.nunits = nunits;
    for (int j = 0; j < njobs; ++j) {
      pk2.in[j] = pk.in[j];
      pk2.out[j] = pk.out[j];
      pk2.seq_len[j] = pk.seq_len[j];
      pk2.nsplit[j] = pk.nsplit[j];
      pk2.chunk[j] = pk.chunk[j];
      pk2.unit_end[j] = pk.unit_end[j];
      pk2.in_stride_s[j] = pk.in_stride_s[j];
      pk2.in_stride_h[j] = pk.in_stride_h[j];
      pk2.in_stride_b[j] = pk.in_stride_b[j];
      pk2.in_heads[j] = pk.in_heads[j];
    }
    deepklox::nd_launch<V2MeanPartialV2<T>>(queue, sycl::nd_range<1>(groups * 256, 256), pk2);
  } else {
    deepklox::nd_launch<V2MeanPartial<T>>(queue, sycl::nd_range<1>(groups * 256, 256), pk);
  }
  size_t ritems = nelems * kRedSlices;
  deepklox::nd_launch_1d<V2MeanReduce>(queue, ritems, rk);
  return means;
}

// Per-token-block E4M3 quantization of Q, K and V in a single launch.
template <typename T>
static V2QuantFP8Block<T> make_quant_fp8_block(const std::vector<const at::Tensor*>& xs,
                                              const std::vector<uint8_t*>& outs,
                                              const std::vector<float*>& scales,
                                              const std::vector<int>& num_rows,
                                              const std::vector<int>& seq_lens,
                                              const std::vector<V2InputStrides>& strides,
                                              int head_dim) {
  int njobs = int(xs.size());
  TORCH_CHECK(njobs > 0 && njobs <= kMaxJobs, "make_quant_fp8_block: bad job count");
  TORCH_CHECK(int(strides.size()) == njobs, "make_quant_fp8_block: stride count mismatch");
  V2QuantFP8Block<T> kern{};
  kern.njobs = njobs;
  kern.head_dim = head_dim;
  size_t ngroups = 0;
  for (int j = 0; j < njobs; ++j) {
    int n_blk = (seq_lens[j] + kFP8BlockSize - 1) / kFP8BlockSize;
    ngroups += size_t(num_rows[j]) * n_blk;
    kern.in[j] = (const T*)xs[j]->data_ptr();
    kern.out[j] = outs[j];
    kern.scales[j] = scales[j];
    kern.n_blk[j] = n_blk;
    kern.seq_len[j] = seq_lens[j];
    kern.group_end[j] = int(ngroups);
    kern.in_stride_s[j] = strides[j].s;
    kern.in_stride_h[j] = strides[j].h;
    kern.in_stride_b[j] = strides[j].b;
    kern.in_heads[j] = strides[j].heads;
  }
  kern.ngroups = ngroups;
  return kern;
}

// ===========================================================================
// FP8 dispatch
// ===========================================================================

template <typename T>
static void sageattn_v2_fp8_dispatch(
    sycl::queue& queue, const V2Shape& sh, const at::Tensor& q, const at::Tensor& k,
    const at::Tensor& v, at::Tensor& o, bool is_causal, float softmax_scale, bool smooth_v,
    float* lse = nullptr) {  // [B, Hq, Sq] float32 LSE output (null = skip)
  int batch = sh.batch;
  int num_heads_q = sh.num_heads_q, seq_len_q = sh.seq_len_q, head_dim = sh.head_dim;
  int num_heads_kv = sh.num_heads_kv, seq_len_kv = sh.seq_len_kv;

  auto opts_f = at::TensorOptions().dtype(at::kFloat).device(q.device());
  auto opts_u8 = at::TensorOptions().dtype(at::kByte).device(q.device());

  size_t q_numel = q.numel(), k_numel = k.numel(), v_numel = v.numel();

  // Allocate quantized buffers (E4M3 stored as bytes).
  auto q_fp8 = at::empty({static_cast<long>(q_numel)}, opts_u8);
  auto k_fp8 = at::empty({static_cast<long>(k_numel)}, opts_u8);
  auto v_fp8 = at::empty({static_cast<long>(v_numel)}, opts_u8);

  // Q/K: per-token-block scales, laid out as [B*H, ceil(S/kFP8BlockSize)].
  // V: per-channel scales, laid out as [B*Hkv, D].
  int n_blk_q = (seq_len_q + kFP8BlockSize - 1) / kFP8BlockSize;
  int n_blk_kv = (seq_len_kv + kFP8BlockSize - 1) / kFP8BlockSize;
  auto q_sc = at::empty({(long)batch * num_heads_q * n_blk_q}, opts_f);
  auto k_sc = at::empty({(long)batch * num_heads_kv * n_blk_kv}, opts_f);
  auto v_sc = at::empty({(long)batch * num_heads_kv * head_dim}, opts_f);

  // The V reduction also yields the per-channel FP8 scale, so it always runs.
  at::Tensor v_mean;
  float* v_mean_ptr = nullptr;
  auto v_inv = at::empty({(long)batch * num_heads_kv * head_dim}, opts_f);
  {
    std::vector<const at::Tensor*> xs{&v};
    std::vector<int> rows{batch * num_heads_kv};
    std::vector<int> seqs{seq_len_kv};
    std::vector<V2InputStrides> strides{v2_kv_strides(sh)};
    auto means = seq_mean_batch<T>(queue, xs, rows, seqs, strides, head_dim, 0,
                                   v_sc.data_ptr<float>(), v_inv.data_ptr<float>(), smooth_v);
    v_mean = means[0];
    if (smooth_v) v_mean_ptr = v_mean.data_ptr<float>();
  }

  auto quant_kern = make_quant_fp8_block<T>(
      {&q, &k},
      {(uint8_t*)q_fp8.data_ptr(), (uint8_t*)k_fp8.data_ptr()},
      {q_sc.data_ptr<float>(), k_sc.data_ptr<float>()},
      {batch * num_heads_q, batch * num_heads_kv},
      {seq_len_q, seq_len_kv}, {v2_q_strides(sh), v2_kv_strides(sh)}, head_dim);

  V2QuantFP8Channel<T> quant_v{
      (const T*)v.data_ptr(), v_mean_ptr, v_inv.data_ptr<float>(), (uint8_t*)v_fp8.data_ptr(),
      seq_len_kv, head_dim, n_blk_kv, sh.k_stride_s, sh.k_stride_h, sh.k_stride_b,
      num_heads_kv, size_t(batch) * num_heads_kv * n_blk_kv};
  {
    size_t total_groups = quant_kern.ngroups + quant_v.ngroups;
    deepklox::nd_launch<V2QuantAndV<T>>(
        queue, sycl::nd_range<1>(total_groups * kQuantWgSize, kQuantWgSize),
        V2QuantAndV<T>{quant_kern, quant_v, quant_kern.ngroups});
  }

  // Packed HND strides for quantized (contiguous) buffers; O is written
  // directly in the caller's layout.
  int q_stride_s = head_dim, q_stride_h = seq_len_q * head_dim, q_stride_b = num_heads_q * seq_len_q * head_dim;
  int k_stride_s = head_dim, k_stride_h = seq_len_kv * head_dim, k_stride_b = num_heads_kv * seq_len_kv * head_dim;
  int v_stride_s = head_dim, v_stride_h = seq_len_kv * head_dim, v_stride_b = num_heads_kv * seq_len_kv * head_dim;
  int o_stride_s = sh.o_stride_s, o_stride_h = sh.o_stride_h, o_stride_b = sh.o_stride_b;

  V2Options opts{};
  opts.queue = &queue;
  opts.q = q_fp8.data_ptr();
  opts.k = k_fp8.data_ptr();
  opts.v = v_fp8.data_ptr();
  opts.o = o.data_ptr();
  opts.scale_block_size = kFP8BlockSize;
  opts.qscale = q_sc.data_ptr<float>();
  opts.kscale = k_sc.data_ptr<float>();
  opts.vscale = v_sc.data_ptr<float>();
  opts.v_mean = v_mean_ptr;
  opts.is_causal = is_causal;
  opts.varlen = false;
  opts.use_tensor_strides = true;
  opts.batch = batch;
  opts.num_heads_q = num_heads_q;
  opts.num_heads_kv = num_heads_kv;
  opts.seq_len_qo = seq_len_q;
  opts.seq_len_kv = seq_len_kv;
  opts.seq_len_kv_cache = 0;
  opts.head_size_qk = head_dim;
  opts.head_size_vo = head_dim;
  opts.softmax_scale = softmax_scale;
  opts.lse = lse;
  opts.q_stride_s = q_stride_s; opts.q_stride_h = q_stride_h; opts.q_stride_b = q_stride_b;
  opts.k_stride_s = k_stride_s; opts.k_stride_h = k_stride_h; opts.k_stride_b = k_stride_b;
  opts.v_stride_s = v_stride_s; opts.v_stride_h = v_stride_h; opts.v_stride_b = v_stride_b;
  opts.o_stride_s = o_stride_s; opts.o_stride_h = o_stride_h; opts.o_stride_b = o_stride_b;

  using namespace sageattn::detail;
  constexpr bool is_half = std::is_same_v<T, sycl::half>;
  // Kernel body lives in the generated per-(head_dim, dtype) instantiation TU,
  // so this interface TU stays light and each kernel compiles on its own
  // (~1 min) in parallel.
  if (head_dim == 128) {
    if constexpr (is_half) {
      launch_sage_v2_fp8_128_fp16(opts, smooth_v);
    } else {
      launch_sage_v2_fp8_128_bf16(opts, smooth_v);
    }
  } else if (head_dim == 256) {
    if constexpr (is_half) {
      launch_sage_v2_fp8_256_fp16(opts, smooth_v);
    } else {
      launch_sage_v2_fp8_256_bf16(opts, smooth_v);
    }
  } else {
    if constexpr (is_half) {
      launch_sage_v2_fp8_64_fp16(opts, smooth_v);
    } else {
      launch_sage_v2_fp8_64_bf16(opts, smooth_v);
    }
  }
}

// MXFP8 dispatch (Xe3P/CRI)
// ===========================================================================


// ===========================================================================
// Per-tensor MXFP8 quantization.
//
// The fused path below and the split entries share these two functions, so a
// split call runs exactly the kernels the fused call would run for that
// operand. Duplicating the kernel-variant decision instead let the two drift:
// the fused path picks NHD/NHD8/NHD16 by layout and head count, and a
// hand-copied reimplementation that lacked them silently produced different
// bytes and lost the token-major fast path.
//
// `V2QkJobDesc` / `V2VJobDesc` deliberately mirror the fused path's inputs, so
// the only thing the split changes is WHO fills them in.
// ===========================================================================
struct V2QkJobDesc {
  const void* src = nullptr;
  uint8_t* dst = nullptr;
  uint8_t* scale = nullptr;
  int heads = 0;
  int seq = 0;
  int batch = 1;
  int scale_pitch = 0;
  int scale_head_stride = 0;
  int64_t nrows = 0;   // heads * seq * batch, for this operand
  bool nhd = false;
  const int32_t* head_map = nullptr;
  V2InputStrides st{};
  int64_t gemm_stride_s = 0, gemm_stride_h = 0;
};

struct V2VJobDesc {
  const void* src = nullptr;
  uint8_t* dst = nullptr;
  uint8_t* scale = nullptr;
  const float* mean = nullptr;
  int heads = 0;
  int seq = 0;
  int batch = 1;
  int scale_pitch = 0;
  int nblk = 0;
  // For V the kernels take `outer` = batch*heads (the (batch, head) row count),
  // NOT the element count. Getting this wrong overruns by head_dim.
  int64_t nrows = 0;
  bool nhd = false;
  const int32_t* head_map = nullptr;
  V2InputStrides st{};
  // Step-6 interleaved V staging layout; must match sage_v2_mxfp8_interleave_pv().
  bool interleave = true;
};

template <typename T>
struct V2HmtEpilogue {
  CUTLASS_DEVICE static void store(float const (&values)[32], uint8_t* payload,
                                    uint8_t* scales, int64_t head, int64_t row,
                                    int channel, int64_t, int dimension,
                                    int64_t sequence) {
    if (row >= sequence) return;
    float rounded[32];
    float amax = 0.f;
    CUTE_UNROLL
    for (int i = 0; i < 32; ++i) {
      rounded[i] = static_cast<float>(static_cast<T>(values[i]));
      amax = sycl::fmax(amax, sycl::fabs(rounded[i]));
    }
    int const exponent =
        int(sycl::ceil(sycl::log2(sycl::fmax(amax / kFP8Max, 1e-30f))));
    float const inverse = 1.f / sycl::exp2(float(exponent));
    int64_t const pitch = (sequence + 15) / 16 * 16;
    scales[(head * (dimension / 32) + channel / 32) * pitch + row] =
        uint8_t(exponent + 127);
    sycl::vec<uint32_t, 8> packed;
    CUTE_UNROLL
    for (int word = 0; word < 8; ++word) {
      uint32_t bits = 0;
      CUTE_UNROLL
      for (int i = 0; i < 4; ++i) {
        bits |= uint32_t(to_e4m3_clamped(sycl::clamp(
                    rounded[word * 4 + i] * inverse, -kFP8Max, kFP8Max)))
                << (i * 8);
      }
      packed[word] = bits;
    }
    *reinterpret_cast<sycl::vec<uint32_t, 8>*>(
        payload + (head * sequence + row) * dimension + channel) = packed;
  }
};

// Q and K are always quantized by ONE launch: the NHD* kernels already carry a
// two-job array, and splitting the pair costs a second ramp-up for half the
// work.
template <typename T>
static void v2_quantize_qk_pair(sycl::queue& queue, const at::Tensor& source,
                                int head_dim,
                                const float* rot_signs,
                                const uint32_t* rot_mask,
                                const V2QkJobDesc& job_q,
                                const V2QkJobDesc& job_k) {
  if (rot_signs && job_q.batch == 1 && deepklox::sageattn::hmt::gemm_enabled()) {
    namespace common_hmt = deepklox::sageattn::hmt;
    using Element = std::conditional_t<std::is_same_v<T, sycl::half>,
                                       cutlass::half_t, cutlass::bfloat16_t>;
    auto matrix = common_hmt::make_matrix<Element>(source, queue, rot_signs);
    bool const has_k = job_k.nrows > 0;
    auto const& k = has_k ? job_k : job_q;
    int64_t const padded_q = (int64_t(job_q.seq) + 63) / 64 * 64;
    int64_t const padded_k = (int64_t(k.seq) + 63) / 64 * 64;
    using NhdPairPolicy = common_hmt::GemmPolicy<true>;
    common_hmt::launch_pair<V2HmtEpilogue<T>, Element, 128, NhdPairPolicy>(
        queue, static_cast<Element const*>(job_q.src),
        static_cast<Element const*>(k.src), matrix,
        job_q.dst, job_q.scale, k.dst, k.scale,
        job_q.seq, k.seq, padded_q, padded_k, job_q.heads,
        has_k ? job_k.heads : 0, job_q.gemm_stride_s, job_q.gemm_stride_h,
        k.gemm_stride_s, k.gemm_stride_h,
        job_q.head_map, source.size(job_q.nhd ? 2 : 1),
        job_q.head_map ? source.size(job_q.nhd ? 2 : 1) : k.heads);
    return;
  }
  V2QuantMXFP8<T, false> kern_plain{};
  V2QuantMXFP8<T, true> kern_rot{};
  int const njobs = job_k.nrows > 0 ? 2 : 1;
  auto fill = [&](auto& kern) {
    kern.njobs = njobs;
    kern.block_dim = head_dim;
    kern.in[0] = (const T*)job_q.src;
    kern.out[0] = job_q.dst;
    kern.scale[0] = job_q.scale;
    kern.outer_rows[0] = job_q.seq;
    kern.scale_pitch[0] = job_q.scale_pitch;
    kern.scale_head_stride[0] = job_q.scale_head_stride;
    kern.row_end[0] = int(job_q.nrows);
    kern.in_stride_s[0] = job_q.st.s;
    kern.in_stride_h[0] = job_q.st.h;
    kern.in_stride_b[0] = job_q.st.b;
    kern.in_heads[0] = job_q.heads;
    kern.in[1] = (const T*)job_k.src;
    kern.out[1] = job_k.dst;
    kern.scale[1] = job_k.scale;
    kern.outer_rows[1] = job_k.seq;
    kern.scale_pitch[1] = job_k.scale_pitch;
    kern.scale_head_stride[1] = job_k.scale_head_stride;
    kern.row_end[1] = int(job_q.nrows + job_k.nrows);
    kern.in_stride_s[1] = job_k.st.s;
    kern.in_stride_h[1] = job_k.st.h;
    kern.in_stride_b[1] = job_k.st.b;
    kern.in_heads[1] = job_k.heads;
    kern.nrows = size_t(job_q.nrows + job_k.nrows);
    kern.rot_signs = rot_signs;
    kern.head_map = job_q.head_map;
  };
  constexpr bool kUseNhdQk = v2tuning::kUseNhdQk;
  constexpr bool kLegacyNhd = v2tuning::kLegacyNhd;
  constexpr int kNhdElems = v2tuning::kNhdElems;
  constexpr int kTokPerSg = v2tuning::kTokPerSg;
  if (!job_q.head_map && job_q.nhd && kUseNhdQk && job_q.heads % 4 == 0 &&
      job_k.heads % 4 == 0 && rot_signs != nullptr && rot_mask != nullptr) {
    if (kLegacyNhd && job_q.heads % 8 == 0 && job_k.heads % 8 == 0) {
      V2QuantMXFP8NHD<T, true> qk{};
      qk.njobs = njobs;
      qk.in[0] = (const T*)job_q.src;
      qk.out[0] = job_q.dst;
      qk.scale[0] = job_q.scale;
      qk.heads[0] = job_q.heads;
      qk.seq[0] = job_q.seq;
      qk.scale_pitch[0] = job_q.scale_pitch;
      qk.scale_head_stride[0] = job_q.scale_head_stride;
      qk.tokens[0] = (int64_t)job_q.batch * job_q.seq;
      qk.in_stride_s[0] = job_q.st.s;
      qk.in_stride_h[0] = job_q.st.h;
      qk.in[1] = (const T*)job_k.src;
      qk.out[1] = job_k.dst;
      qk.scale[1] = job_k.scale;
      qk.heads[1] = job_k.heads;
      qk.seq[1] = job_k.seq;
      qk.scale_pitch[1] = job_k.scale_pitch;
      qk.scale_head_stride[1] = job_k.scale_head_stride;
      qk.tokens[1] = (int64_t)job_q.batch * job_k.seq;
      qk.in_stride_s[1] = job_k.st.s;
      qk.in_stride_h[1] = job_k.st.h;
      qk.wg_end[0] = 0;
      int64_t wgs = 0;
      for (int j = 0; j < 2; ++j) {
        int64_t tb = (qk.tokens[j] + kQuantSubgroups - 1) / kQuantSubgroups;
        wgs += tb * (qk.heads[j] / 8);
        qk.wg_end[j] = int(wgs);
      }
      qk.total_wgs = size_t(wgs);
      qk.rot_signs = rot_signs;
      deepklox::nd_launch<V2QuantMXFP8NHD<T, true>>(
          queue, sycl::nd_range<1>(qk.total_wgs * kQuantWgSize, kQuantWgSize), qk);
    } else if (kNhdElems == 8 && job_q.heads % 2 == 0 && job_k.heads % 2 == 0) {
      V2QuantMXFP8NHD8<T> qk{};
      qk.njobs = njobs;
      qk.in[0] = (const T*)job_q.src;
      qk.out[0] = job_q.dst;
      qk.scale[0] = job_q.scale;
      qk.heads[0] = job_q.heads;
      qk.seq[0] = job_q.seq;
      qk.scale_pitch[0] = job_q.scale_pitch;
      qk.scale_head_stride[0] = job_q.scale_head_stride;
      qk.tokens[0] = (int64_t)job_q.batch * job_q.seq;
      qk.in_stride_s[0] = job_q.st.s;
      qk.in_stride_h[0] = job_q.st.h;
      qk.in[1] = (const T*)job_k.src;
      qk.out[1] = job_k.dst;
      qk.scale[1] = job_k.scale;
      qk.heads[1] = job_k.heads;
      qk.seq[1] = job_k.seq;
      qk.scale_pitch[1] = job_k.scale_pitch;
      qk.scale_head_stride[1] = job_k.scale_head_stride;
      qk.tokens[1] = (int64_t)job_q.batch * job_k.seq;
      qk.in_stride_s[1] = job_k.st.s;
      qk.in_stride_h[1] = job_k.st.h;
      qk.wg_end[0] = 0;
      int64_t wgs = 0;
      for (int j = 0; j < 2; ++j) {
        int64_t tb = (qk.tokens[j] + kQuantSubgroups - 1) / kQuantSubgroups;
        wgs += tb * (qk.heads[j] / 2);
        qk.wg_end[j] = int(wgs);
      }
      qk.total_wgs = size_t(wgs);
      qk.rot_signs = rot_signs;
      deepklox::nd_launch<V2QuantMXFP8NHD8<T>>(
          queue, sycl::nd_range<1>(qk.total_wgs * kQuantWgSize, kQuantWgSize), qk);
    } else {
      constexpr bool kSignTable = v2tuning::kSignTable;
      auto fill16 = [&](auto& qk) {
        qk.njobs = njobs;
        qk.in[0] = (const T*)job_q.src;
        qk.out[0] = job_q.dst;
        qk.scale[0] = job_q.scale;
        qk.heads[0] = job_q.heads;
        qk.seq[0] = job_q.seq;
        qk.scale_pitch[0] = job_q.scale_pitch;
        qk.scale_head_stride[0] = job_q.scale_head_stride;
        qk.tokens[0] = (int64_t)job_q.batch * job_q.seq;
        qk.in_stride_s[0] = job_q.st.s;
        qk.in_stride_h[0] = job_q.st.h;
        qk.in[1] = (const T*)job_k.src;
        qk.out[1] = job_k.dst;
        qk.scale[1] = job_k.scale;
        qk.heads[1] = job_k.heads;
        qk.seq[1] = job_k.seq;
        qk.scale_pitch[1] = job_k.scale_pitch;
        qk.scale_head_stride[1] = job_k.scale_head_stride;
        qk.tokens[1] = (int64_t)job_q.batch * job_k.seq;
        qk.in_stride_s[1] = job_k.st.s;
        qk.in_stride_h[1] = job_k.st.h;
        qk.wg_end[0] = 0;
        int64_t wgs = 0;
        int64_t const tok_step = (int64_t)kQuantSubgroups * kTokPerSg;
        for (int j = 0; j < njobs; ++j) {
          int64_t tb = (qk.tokens[j] + tok_step - 1) / tok_step;
          wgs += tb * (qk.heads[j] / 4);
          qk.wg_end[j] = int(wgs);
        }
        qk.total_wgs = size_t(wgs);
        qk.rot_signs = rot_signs;
        qk.rot_mask = rot_mask;
        qk.toks_per_sg = kTokPerSg;
      };
      if (kSignTable) {
        V2QuantMXFP8NHD16<T, false> qk{};
        fill16(qk);
        deepklox::nd_launch<V2QuantMXFP8NHD16<T, false>>(
            queue, sycl::nd_range<1>(qk.total_wgs * kQuantWgSize, kQuantWgSize), qk);
      } else {
        V2QuantMXFP8NHD16<T, true> qk{};
        fill16(qk);
        deepklox::nd_launch<V2QuantMXFP8NHD16<T, true>>(
            queue, sycl::nd_range<1>(qk.total_wgs * kQuantWgSize, kQuantWgSize), qk);
      }
    }
  } else if (rot_signs != nullptr) {
    fill(kern_rot);
    size_t qk_groups = (kern_rot.nrows + kQuantSubgroups - 1) / kQuantSubgroups;
    deepklox::nd_launch<V2QuantMXFP8<T, true>>(
        queue, sycl::nd_range<1>(qk_groups * kQuantWgSize, kQuantWgSize), kern_rot);
  } else {
    fill(kern_plain);
    size_t qk_groups = (kern_plain.nrows + kQuantSubgroups - 1) / kQuantSubgroups;
    deepklox::nd_launch<V2QuantMXFP8<T, false>>(
        queue, sycl::nd_range<1>(qk_groups * kQuantWgSize, kQuantWgSize), kern_plain);
  }
}

template <typename T>
static void v2_quantize_v(sycl::queue& queue, int head_dim,
                          const V2VJobDesc& job) {
  if (!job.head_map && head_dim == 128 && !v2tuning::kLegacyVQuant) {
    constexpr bool kTile64 = v2tuning::kTile64;
    int64_t v_work = (int64_t)job.nrows * job.nblk;
    if (kTile64) {
      int const ntile = int((job.seq + 63) / 64);
      int const nbatch = int(job.nrows / job.heads);
      deepklox::nd_launch<V2QuantMXFP8V_T<T, 64>>(
          queue,
          sycl::nd_range<3>(sycl::range<3>((size_t)ntile * kQuantWgSize,
                                           (size_t)job.heads, (size_t)nbatch),
                            sycl::range<3>(kQuantWgSize, 1, 1)),
          V2QuantMXFP8V_T<T, 64>{(const T*)job.src, job.mean, job.dst, job.scale,
                                 int(job.nrows), job.seq, head_dim, job.nblk, ntile,
                                 job.st.s, job.st.h, job.st.b,
                                 job.heads, v_work, job.interleave});
    } else {
      deepklox::nd_launch<V2QuantMXFP8V_T<T>>(
          queue,
          sycl::nd_range<3>(sycl::range<3>((size_t)job.nblk * kQuantWgSize,
                                           (size_t)job.heads,
                                           (size_t)((job.nrows / job.heads))),
                            sycl::range<3>(kQuantWgSize, 1, 1)),
          V2QuantMXFP8V_T<T>{(const T*)job.src, job.mean, job.dst, job.scale,
                             int(job.nrows), job.seq, head_dim, job.nblk, job.nblk,
                             job.st.s, job.st.h, job.st.b, job.heads,
                             v_work, job.interleave});
    }
  } else {
    int64_t v_nsg = (int64_t)job.nrows * (head_dim / kMXGroupSize) * job.nblk;
    deepklox::nd_launch_1d<V2QuantMXFP8V<T>>(
        queue, size_t(v_nsg * kMXGroupSize),
        V2QuantMXFP8V<T>{(const T*)job.src, job.mean, job.dst, job.scale,
                         int(job.nrows), job.seq, head_dim, job.st.s,
                         job.st.h, job.st.b, job.heads, v_nsg,
                         job.head_map, job.interleave},
        kQuantWgSize);
  }
}


// The FMHA half of the V2 MXFP8 split: fill V2Options from the quantized
// operands and launch. The fused dispatch and the split's attend entry both go
// through here, so the option set has exactly one definition.
template <typename T>
static void v2_mxfp8_launch(sycl::queue& queue, int batch, int num_heads_q,
                            int num_heads_kv, int seq_len_q, int seq_len_kv,
                            int head_dim, bool is_causal, float softmax_scale,
                            void* q_data, void* k_data, void* v_data,
                            const void* q_scale, const void* k_scale,
                            const void* v_scale, int q_scale_pitch,
                            int k_scale_pitch, int q_scale_head_stride,
                            int k_scale_head_stride, const float* v_mean,
                            void* o, int o_stride_s, int o_stride_h,
                            int o_stride_b, float* lse,
                            const int32_t* head_map,
                            int original_num_heads_q, bool bf16_scores,
                            // Optional host-packed K/V surfaces (steps 8/10).
                            void* k_packed = nullptr, void* v_packed = nullptr,
                            int k_head_pitch = 0, int v_head_pitch = 0) {
  V2Options opts{};
  opts.queue = &queue;
  opts.q = q_data;
  opts.k = k_packed ? k_packed : k_data;
  opts.packed_k = k_packed != nullptr;
  opts.v = v_packed ? v_packed : v_data;
  opts.packed_v = v_packed != nullptr;
  opts.o = o;
  opts.scale_block_size = kMXGroupSize;
  opts.qscale = q_scale;
  opts.kscale = k_scale;
  opts.qscale_pitch = q_scale_pitch;
  opts.kscale_pitch = k_scale_pitch;
  opts.qscale_head_stride = q_scale_head_stride;
  opts.kscale_head_stride = k_scale_head_stride;
  opts.vscale = v_scale;
  opts.vscaleP = nullptr; // PV uses the implicit-unit hardware P scale.
  opts.v_mean = v_mean;
  opts.is_causal = is_causal;
  opts.bf16_scores = bf16_scores;
  opts.varlen = false;
  opts.use_tensor_strides = true;
  opts.batch = batch;
  opts.num_heads_q = num_heads_q;
  opts.num_heads_kv = num_heads_kv;
  opts.seq_len_qo = seq_len_q;
  opts.seq_len_kv = seq_len_kv;
  opts.seq_len_kv_cache = 0;
  opts.head_size_qk = head_dim;
  opts.head_size_vo = head_dim;
  opts.softmax_scale = softmax_scale;
  opts.lse = lse;
  // Q/K/V staging buffers are packed HND; O keeps the caller's layout.
  opts.q_stride_s = head_dim;
  opts.q_stride_h = seq_len_q * head_dim;
  opts.q_stride_b = num_heads_q * seq_len_q * head_dim;
  opts.k_stride_s = head_dim;
  opts.k_stride_h = k_head_pitch ? k_head_pitch : seq_len_kv * head_dim;
  opts.k_stride_b = num_heads_kv * opts.k_stride_h;
  opts.v_stride_s = head_dim;
  opts.v_stride_h = v_head_pitch ? v_head_pitch : seq_len_kv * head_dim;
  opts.v_stride_b = num_heads_kv * opts.v_stride_h;
  opts.o_stride_s = o_stride_s;
  opts.o_stride_h = o_stride_h;
  opts.o_stride_b = o_stride_b;
  opts.head_map = head_map;
  opts.original_num_heads_q = original_num_heads_q;

  using namespace sageattn::detail;
  constexpr bool is_half = std::is_same_v<T, sycl::half>;
  // Kernel body lives in the generated per-(head_dim, dtype) instantiation TU
  // (see sageattn_v2_instantiations.hpp), keeping this interface TU light.
  if (head_dim == 128) {
    if constexpr (is_half) {
      launch_sage_v2_mxfp8_128_fp16(opts);
    } else {
      launch_sage_v2_mxfp8_128_bf16(opts);
    }
  } else if (head_dim == 256) {
    if constexpr (is_half) {
      launch_sage_v2_mxfp8_256_fp16(opts);
    } else {
      launch_sage_v2_mxfp8_256_bf16(opts);
    }
  } else {
    if constexpr (is_half) {
      launch_sage_v2_mxfp8_64_fp16(opts);
    } else {
      launch_sage_v2_mxfp8_64_bf16(opts);
    }
  }
}

// Convert [head][token][channel] to [head][channel/4][padded token][4].
struct V2PackK128 {
  const uint32_t *in;
  uint32_t *out;
  int seq_len, padded_seq_len;
  int64_t total;

  void operator()(sycl::nd_item<1> item) const {
    int64_t const index = item.get_global_linear_id();
    if (index >= total)
      return;
    int64_t const head = index / seq_len;
    int const token = int(index % seq_len);
    auto const *src = reinterpret_cast<const sycl::uint4 *>(in + index * 32);
    uint32_t *dst = out + head * 32 * padded_seq_len + token;
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < 8; ++j) {
      sycl::uint4 const v = src[j];
      dst[int64_t(4 * j) * padded_seq_len] = v.x();
      dst[int64_t(4 * j + 1) * padded_seq_len] = v.y();
      dst[int64_t(4 * j + 2) * padded_seq_len] = v.z();
      dst[int64_t(4 * j + 3) * padded_seq_len] = v.w();
    }
  }
};

// Convert [head][token][128] to the register image of the d8 4x16x32 VNNI V
// load: [head][S64][32] dwords (S64 = S rounded up to 64), output row
// kg*32 + b*8 + r, dword dh*16 + l = bytes V[32kg + 4r + j][64dh + 16b + l],
// j = 0..3. One work-item writes 4 dwords, so four plain d32 16x32 block
// loads replace the four strided VNNI messages per V tile.
struct V2PackV128 {
  const uint8_t *in;
  uint32_t *out;
  int seq_len, s64;
  int64_t total;  // outer * s64 * 8 (one work-item per 4 output dwords)

  void operator()(sycl::nd_item<1> item) const {
    int64_t const index = item.get_global_linear_id();
    if (index >= total)
      return;
    int64_t const row = index >> 3;  // o * s64 + R
    int const q = int(index & 7);
    int64_t const outer = row / s64;
    int const R = int(row - outer * s64);
    int const kg = R >> 5, b = (R >> 3) & 3, r = R & 7;
    int const c0 = q * 4, dh = c0 >> 4, l0 = c0 & 15;
    int const key0 = kg * 32 + r * 4;
    int const col = dh * 64 + b * 16 + l0;
    uint32_t w[4];
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < 4; ++j) {
      int const key = key0 + j;
      w[j] = key < seq_len
                 ? *reinterpret_cast<const uint32_t *>(
                       in + (outer * seq_len + key) * 128 + col)
                 : 0u;
    }
    sycl::uint4 v;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < 4; ++i) {
      uint32_t const d =
          ((w[0] >> (8 * i)) & 0xFF) | (((w[1] >> (8 * i)) & 0xFF) << 8) |
          (((w[2] >> (8 * i)) & 0xFF) << 16) |
          (((w[3] >> (8 * i)) & 0xFF) << 24);
      v[i] = d;
    }
    *reinterpret_cast<sycl::uint4 *>(out + row * 32 + c0) = v;
  }
};

template <typename T>
static void sageattn_v2_mxfp8_dispatch(
    sycl::queue &queue, const V2Shape &sh, const at::Tensor &q,
    const at::Tensor &k, const at::Tensor &v, at::Tensor &o, bool is_causal,
    float softmax_scale, bool smooth_v, const at::Tensor &qk_rotation_signs,
    const at::Tensor &qk_rotation_mask, bool bf16_scores,
    float *lse = nullptr,
    const int32_t *head_map = nullptr, int original_num_heads_q = 0) {
  int batch = sh.batch;
  int num_heads_q = sh.num_heads_q, seq_len_q = sh.seq_len_q, head_dim = sh.head_dim;
  int num_heads_kv = sh.num_heads_kv, seq_len_kv = sh.seq_len_kv;
  TORCH_CHECK(head_dim % kMXGroupSize == 0, "MXFP8 requires head_dim multiple of 32");

  auto opts_f = at::TensorOptions().dtype(at::kFloat).device(q.device());
  auto opts_u8 = at::TensorOptions().dtype(at::kByte).device(q.device());

  size_t q_numel =
      head_map ? size_t(batch) * num_heads_q * seq_len_q * head_dim : q.numel();
  size_t k_numel = head_map
                       ? size_t(batch) * num_heads_kv * seq_len_kv * head_dim
                       : k.numel();
  size_t v_numel = head_map ? k_numel : v.numel();
  int nblk_qk = head_dim / kMXGroupSize;
  // Supported D=64/128/256 have 2/4/8 scale rows. Rounding S to
  // 32/16/8 respectively preserves packed layouts already meeting both
  // the four-byte row-pitch and 64-byte per-head base requirements.
  auto scale_pitch = [&](int sequence, int heads) {
    int64_t alignment = 64 / nblk_qk;
    int64_t pitch = (int64_t(sequence) + alignment - 1) / alignment * alignment;
    TORCH_CHECK(pitch * nblk_qk * heads <= std::numeric_limits<int>::max(),
                "MXFP8 Q/K scale strides must fit 32-bit indexing");
    return static_cast<int>(pitch);
  };
  int q_scale_pitch = scale_pitch(seq_len_q, num_heads_q);
  int k_scale_pitch = scale_pitch(seq_len_kv, num_heads_kv);
  int q_scale_head_stride = q_scale_pitch * nblk_qk;
  int k_scale_head_stride = k_scale_pitch * nblk_qk;
  // V blocks along seq_len; a ragged tail gets its own (partial) MX block, to
  // match the ceil_div scale shape the kernel/launcher build.
  int nblk_v = (seq_len_kv + kMXGroupSize - 1) / kMXGroupSize;
  int64_t q_rows = int64_t(batch) * num_heads_q * seq_len_q;
  int64_t kv_rows = int64_t(batch) * num_heads_kv * seq_len_kv;
  int outer_kv_v = batch * num_heads_kv;
  int64_t v_rows = (int64_t)outer_kv_v * head_dim;

  // One workspace instead of six allocations: at these sizes the caching
  // allocator round-trip is a measurable slice of the per-call cost.
  auto align256 = [](size_t n) { return (n + 255) & ~size_t(255); };
  size_t off_k_fp8 = align256(q_numel);
  size_t off_v_fp8 = off_k_fp8 + align256(k_numel);
  size_t off_q_sc = off_v_fp8 + align256(v_numel);
  size_t off_k_sc =
      off_q_sc + align256(size_t(batch) * num_heads_q * q_scale_head_stride);
  size_t off_v_sc =
      off_k_sc + align256(size_t(batch) * num_heads_kv * k_scale_head_stride);
  int64_t const padded_k_seq = (int64_t(seq_len_kv) + 15) / 16 * 16;
  int64_t const packed_head_stride = padded_k_seq * head_dim;
  int64_t const outer_k = int64_t(batch) * num_heads_kv;
  bool const pack_k =
      sageattn::detail::sage_v2_mxfp8_pack_k(head_dim, is_causal,
                                             head_map != nullptr) &&
      packed_head_stride > 0 &&
      outer_k <= std::numeric_limits<int>::max() / packed_head_stride;
  int64_t const padded_v_seq = (int64_t(seq_len_kv) + 63) / 64 * 64;
  int64_t const packed_v_head_stride = padded_v_seq * head_dim;
  int64_t const outer_v = int64_t(batch) * num_heads_kv;
  // Packed V belongs to the BF16-score full stack.
  bool const pack_v =
      sageattn::detail::sage_v2_mxfp8_pack_v(head_dim, is_causal,
                                             head_map != nullptr) &&
      bf16_scores &&
      sageattn::detail::sage_v2_full_stack(&queue, head_map != nullptr) &&
      packed_v_head_stride > 0 &&
      outer_v <= std::numeric_limits<int>::max() / packed_v_head_stride;
  size_t const off_packed_k = off_v_sc + align256(size_t(v_rows) * nblk_v);
  size_t const packed_k_bytes =
      pack_k ? size_t(outer_k * packed_head_stride) : 0;
  size_t const off_packed_v = off_packed_k + align256(packed_k_bytes);
  size_t const packed_v_bytes =
      pack_v ? size_t(outer_v * packed_v_head_stride) : 0;
  size_t const ws_bytes = off_packed_v + align256(packed_v_bytes);

  auto ws = at::empty({(long)ws_bytes}, opts_u8);
  auto* ws_p = (uint8_t*)ws.data_ptr();
  uint8_t* q_fp8 = ws_p;
  uint8_t* k_fp8 = ws_p + off_k_fp8;
  uint8_t* v_fp8 = ws_p + off_v_fp8;
  uint8_t* q_sc = ws_p + off_q_sc;
  uint8_t* k_sc = ws_p + off_k_sc;
  uint8_t* v_sc = ws_p + off_v_sc;
  if (q_scale_pitch != seq_len_q || k_scale_pitch != seq_len_kv) {
    // Neutral UE8M0 padding; quantizers overwrite logical scales directly.
    // Already-aligned calls need no initialization command.
    queue.memset(q_sc, 127, off_v_sc - off_q_sc);
  }

  at::Tensor v_mean;
  float* v_mean_ptr = nullptr;
  if (smooth_v) {
    std::vector<const at::Tensor*> xs{&v};
    std::vector<int> rows{batch * num_heads_kv};
    std::vector<int> seqs{seq_len_kv};
    std::vector<V2InputStrides> strides{v2_kv_strides(sh)};
    auto means = seq_mean_batch<T>(queue, xs, rows, seqs, strides, head_dim, -1,
                                   nullptr, nullptr, true, head_map);
    v_mean = means[0];
    v_mean_ptr = v_mean.data_ptr<float>();
  }
  float* const epilogue_v_mean =
      v2tuning::kSmoothVSeparate ? nullptr : v_mean_ptr;

  const float* rot_signs = nullptr;
  if (qk_rotation_signs.defined() && qk_rotation_signs.numel() > 0) {
    TORCH_CHECK(head_dim == 128, "qk_rotation='rh128' requires head_dim=128");
    TORCH_CHECK(qk_rotation_signs.scalar_type() == at::kFloat &&
                qk_rotation_signs.numel() == 128,
                "qk_rotation signs must be a 128-element float32 tensor");
    rot_signs = qk_rotation_signs.data_ptr<float>();
  }
  const uint32_t* rot_mask = nullptr;
  if (qk_rotation_mask.defined() && qk_rotation_mask.numel() > 0) {
    TORCH_CHECK(qk_rotation_mask.scalar_type() == at::kInt &&
                qk_rotation_mask.numel() == 4,
                "qk_rotation mask must be a 4-element int32 tensor");
    rot_mask = reinterpret_cast<const uint32_t*>(qk_rotation_mask.data_ptr<int32_t>());
  }

  // Q/K: HMT (when enabled) and block quantization in one launch. The kernel
  // choice lives in v2_quantize_qk_pair, which the split entries call too.
  {
    V2QkJobDesc jq;
    jq.src = (const void*)q.data_ptr();
    jq.dst = q_fp8;
    jq.scale = q_sc;
    jq.heads = num_heads_q;
    jq.seq = seq_len_q;
    jq.batch = batch;
    jq.nrows = q_rows;
    jq.scale_pitch = q_scale_pitch;
    jq.scale_head_stride = q_scale_head_stride;
    jq.nhd = sh.nhd;
    jq.head_map = head_map;
    jq.st = V2InputStrides{sh.q_stride_s, sh.q_stride_h, sh.q_stride_b,
                           num_heads_q};
    jq.gemm_stride_s = q.stride(sh.nhd ? 1 : 2);
    jq.gemm_stride_h = q.stride(sh.nhd ? 2 : 1);
    V2QkJobDesc jk;
    jk.src = (const void*)k.data_ptr();
    jk.dst = k_fp8;
    jk.scale = k_sc;
    jk.heads = num_heads_kv;
    jk.seq = seq_len_kv;
    jk.batch = batch;
    jk.nrows = kv_rows;
    jk.scale_pitch = k_scale_pitch;
    jk.scale_head_stride = k_scale_head_stride;
    jk.nhd = sh.nhd;
    jk.head_map = head_map;
    jk.st = V2InputStrides{sh.k_stride_s, sh.k_stride_h, sh.k_stride_b,
                           num_heads_kv};
    jk.gemm_stride_s = k.stride(sh.nhd ? 1 : 2);
    jk.gemm_stride_h = k.stride(sh.nhd ? 2 : 1);
    v2_quantize_qk_pair<T>(queue, q, head_dim, rot_signs, rot_mask, jq, jk);
  }
  uint8_t *const packed_k = ws_p + off_packed_k;
  if (pack_k) {
    int64_t const total = outer_k * seq_len_kv;
    deepklox::nd_launch_1d<V2PackK128>(
        queue, size_t(total),
        V2PackK128{reinterpret_cast<const uint32_t *>(k_fp8),
                   reinterpret_cast<uint32_t *>(packed_k), seq_len_kv,
                   int(padded_k_seq), total});
  }
  // V: block along seq_len (GEMM K of PV); transposed (outer,d) rows.
  {
    V2VJobDesc jv;
    jv.src = (const void*)v.data_ptr();
    jv.dst = v_fp8;
    jv.scale = v_sc;
    jv.mean = v_mean_ptr;
    jv.heads = num_heads_kv;
    jv.seq = seq_len_kv;
    jv.batch = batch;
    jv.nblk = nblk_v;
    jv.nrows = outer_kv_v;
    jv.nhd = sh.nhd;
    jv.head_map = head_map;
    jv.st = V2InputStrides{sh.k_stride_s, sh.k_stride_h, sh.k_stride_b,
                           num_heads_kv};
    // The fused V2 path stages V in the interleaved order the PV load needs.
    jv.interleave = sageattn::detail::sage_v2_mxfp8_interleave_pv(
        head_dim, is_causal, head_map != nullptr, bf16_scores);
    v2_quantize_v<T>(queue, head_dim, jv);
  }

  uint8_t *const packed_v = ws_p + off_packed_v;
  if (pack_v) {
    int64_t const total = outer_v * padded_v_seq * 8;
    deepklox::nd_launch_1d<V2PackV128>(
        queue, size_t(total),
        V2PackV128{v_fp8, reinterpret_cast<uint32_t *>(packed_v), seq_len_kv,
                   int(padded_v_seq), total});
  }

  v2_mxfp8_launch<T>(queue, batch, num_heads_q, num_heads_kv, seq_len_q,
                     seq_len_kv, head_dim, is_causal, softmax_scale, q_fp8,
                     k_fp8, v_fp8, q_sc, k_sc, v_sc, q_scale_pitch,
                     k_scale_pitch, q_scale_head_stride, k_scale_head_stride,
                     epilogue_v_mean, o.data_ptr(), sh.o_stride_s, sh.o_stride_h,
                     sh.o_stride_b, lse, head_map, original_num_heads_q,
                     bf16_scores,
                     pack_k ? packed_k : nullptr, pack_v ? packed_v : nullptr,
                     pack_k ? int(packed_head_stride) : 0,
                     pack_v ? int(packed_v_head_stride) : 0);

  // V smooth correction (not fused into the native MXFP8 kernel).
  if (smooth_v && v_mean_ptr && v2tuning::kSmoothVSeparate) {
    size_t nvec = (size_t)batch * num_heads_q * seq_len_q * head_dim / kQuantVec;
    int heads_per_kv = num_heads_q / num_heads_kv;
    if (head_dim == 128) {
      deepklox::nd_launch_1d<V2AddVMean<T, 128>>(
          queue, nvec,
          V2AddVMean<T, 128>{(T *)o.data_ptr(), v_mean_ptr, num_heads_q,
                             num_heads_kv, seq_len_q, heads_per_kv, sh.nhd,
                             nvec, head_map, sh.o_stride_s, sh.o_stride_h,
                             sh.o_stride_b},
          kQuantWgSize);
    } else if (head_dim == 256) {
      deepklox::nd_launch_1d<V2AddVMean<T, 256>>(
          queue, nvec,
          V2AddVMean<T, 256>{(T*)o.data_ptr(), v_mean_ptr, num_heads_q, num_heads_kv,
                             seq_len_q, heads_per_kv, sh.nhd, nvec},
          kQuantWgSize);
    } else {
      deepklox::nd_launch_1d<V2AddVMean<T, 64>>(
          queue, nvec,
          V2AddVMean<T, 64>{(T*)o.data_ptr(), v_mean_ptr, num_heads_q, num_heads_kv,
                            seq_len_q, heads_per_kv, sh.nhd, nvec},
          kQuantWgSize);
    }
  }
}

// ===========================================================================
// Quant / compute split, per tensor
//
// `sageattn_mxfp8_quantize` quantizes ONE Q, K or V tensor to MXFP8 (E4M3 with
// UE8M0 group-32 scales). `kind` selects the operand, mirroring the MXFP4 entry
// in the v3_pure TU:
//
//   kind 0 (Q) or 1 (K)  -> {q_payload, q_scale, v_mean}, v_mean empty
//   kind 2 (V)           -> {payload, scale, v_mean}
//   kind 3 (Q+K)         -> {q_payload, q_scale, k_payload, k_scale}
//
// kind 3 fuses Q and K into ONE launch through the same two-job array the fused
// path uses. Measured Q+K quantizer time, fused vs two calls (NHD, D=128):
// H40/S8192 +1% (neutral), H40/S29696x30080 -4.9%, H40/S76800 -0.7%, and GQA
// H8/Hkv2/S4096 -36% -- the win is largest where the per-launch ramp-up is a
// large share of the work.
//
// Q and K are separate single-operand calls for kind 0/1; only kind 3 binds
// them, because only the fused launch needs both.
// ===========================================================================

// One Q/K scale row pitch, matching the fused path. Supported D=64/128/256 have
// 2/4/8 scale rows, so rounding S to 32/16/8 preserves packed layouts that
// already meet both the four-byte row-pitch and 64-byte per-head base limits.
static int v2_qk_scale_pitch(int sequence, int head_dim) {
  int64_t const nblk = head_dim / kMXGroupSize;
  int64_t const alignment = 64 / nblk;
  int64_t const pitch = (int64_t(sequence) + alignment - 1) / alignment * alignment;
  TORCH_CHECK(pitch * nblk * 1 <= std::numeric_limits<int>::max(),
              "MXFP8 Q/K scale strides must fit 32-bit indexing");
  return static_cast<int>(pitch);
}

static void v2_check_rotation(const at::Tensor& signs, const at::Tensor& mask,
                              int64_t head_dim, bool rotate, char const* op) {
  if (!rotate) return;
  TORCH_CHECK(head_dim == 128, op, ": rh128 rotation requires head_dim=128");
  TORCH_CHECK(signs.defined() && signs.scalar_type() == at::kFloat &&
                  signs.numel() == 128,
              op, ": rotation needs the 128-element float32 sign tensor");
  // The mask is what selects the token-major NHD fast kernels. Without it the
  // NHD Q/K path silently falls back to the head-major kernel and loses ~40% of
  // the quantizer bandwidth, so it is required whenever the signs are supplied.
  TORCH_CHECK(mask.defined() && mask.scalar_type() == at::kInt &&
                  mask.numel() == 4,
              op, ": rh128 rotation also needs the 4-element int32 sign mask");
}

std::vector<at::Tensor> sageattn_mxfp8_quantize(
    const at::Tensor& x, int64_t kind, bool nhd, int64_t batch, int64_t heads,
    int64_t seq_len, int64_t head_dim, bool rotate,
    const at::Tensor& qk_rotation_signs, const at::Tensor& qk_rotation_mask,
    bool smooth_v, int64_t pad_to, const std::optional<at::Tensor>& partner,
    int64_t partner_heads, int64_t partner_seq_len,
    bool interleave_keys) {
  constexpr char const* op = "sageattn_mxfp8_quantize";
  TORCH_CHECK(kind >= 0 && kind <= 3, op, ": kind must be 0(Q), 1(K), 2(V) or 3(Q+K)");
  TORCH_CHECK(x.is_xpu(), op, ": x must be on XPU");
  TORCH_CHECK(x.dtype() == at::ScalarType::Half ||
                  x.dtype() == at::ScalarType::BFloat16,
              op, " supports float16 and bfloat16");
  TORCH_CHECK(head_dim % kMXGroupSize == 0,
              op, ": MXFP8 requires head_dim multiple of 32");
  TORCH_CHECK(x.dim() == 4, op, " requires a rank-4 [B,H,S,D] or [B,S,H,D] "
                                "tensor");
  TORCH_CHECK(x.stride(3) == 1, op, ": requires a contiguous head_dim");
  TORCH_CHECK(pad_to == 1 || pad_to == 64, op, ": pad_to must be 1 or 64");
  TORCH_CHECK(batch > 0 && heads > 0 && seq_len > 0,
              op, ": B, H and S must be positive");
  v2_check_rotation(qk_rotation_signs, qk_rotation_mask, head_dim, rotate, op);
  if (kind == 2) TORCH_CHECK(!rotate, op, ": V is never rotated");
  // This entry is bound directly, so the Python wrapper's checks do not run for
  // a direct `_C.sageattn_mxfp8_quantize` caller. Reject non-Xe3P hardware
  // before allocating or launching (AGENTS.md:132).
  TORCH_CHECK(is_xe3p_arch(x.get_device()), op,
              ": requires an Xe3P (CRI) device");
  // The optional tensors are read through the queue on x's device, so a
  // mismatch would submit foreign-device pointers to this stream.
  if (rotate) {
    TORCH_CHECK(qk_rotation_signs.device() == x.device() &&
                    qk_rotation_mask.device() == x.device(),
                op, ": rotation tensors must be on x's device");
  }

  // `pad_to` is the output row alignment: V2 keeps the logical extent
  // (alignment 1) while V3 Hybrid's block-2D V loads address 64-aligned rows,
  // so its V buffers must be padded and fully written.
  int64_t const padded_seq =
      pad_to == 1 ? seq_len : ((seq_len + pad_to - 1) / pad_to) * pad_to;

  at::Tensor other;
  int64_t other_heads = 0, other_seq_len = 0;
  if (kind == 3) {
    TORCH_CHECK(partner.has_value() && partner->defined(),
                op, ": kind 3 (Q+K) must pass K as `partner`");
    other = *partner;
    other_heads = partner_heads;
    other_seq_len = partner_seq_len;
    TORCH_CHECK(other_heads > 0 && other_seq_len > 0,
                op, ": kind 3 needs positive partner_heads and partner_seq_len");
    TORCH_CHECK(other.is_xpu() && other.dim() == 4 && other.is_contiguous() &&
                    other.scalar_type() == x.scalar_type() &&
                    other.stride(3) == 1 && other.size(3) == head_dim,
                op, ": partner must be a contiguous rank-4 tensor with the "
                     "same dtype and head_dim");
    // One launch writes both operands through the queue on x's device.
    TORCH_CHECK(other.device() == x.device(),
                op, ": partner must be on x's device");
  }

  auto u8 = x.options().dtype(at::kByte);
  // Source pitches must be the tensor's ACTUAL strides, not the canonical
  // packed ones: only stride(3) == 1 is required above, so a channel-contiguous
  // projection view or a stepped sequence slice (stride(1)/stride(2) larger than
  // the packed value) is otherwise read with the wrong pitch and returns
  // garbage. Same reasoning as the V2 fused entry.
  auto v2_source_strides = [&](const at::Tensor& t, int h) {
    V2InputStrides st{};
    st.s = int(nhd ? t.stride(1) : t.stride(2));
    st.h = int(nhd ? t.stride(2) : t.stride(1));
    st.b = t.size(0) > 1 ? int(t.stride(0)) : 0;
    st.heads = h;
    return st;
  };
  // V is sized over the PADDED extent so a 64-aligned consumer never reads past
  // the buffer; Q/K always use the logical extent (their alignment is 1).
  int64_t const out_seq = kind == 2 ? padded_seq : seq_len;
  int const nblk_qk = int(head_dim / kMXGroupSize);
  int64_t const payload_bytes = int64_t(batch) * heads * out_seq * head_dim;
  int const nblk = int((out_seq + kMXGroupSize - 1) / kMXGroupSize);
  // Q/K scale as [B, H, pitch, D/32]; V scale as [B*H, D, ceil(S/32)].
  int const pitch = v2_qk_scale_pitch(int(seq_len), int(head_dim));
  int64_t const scale_bytes =
      kind == 2 ? int64_t(batch) * heads * head_dim * nblk
                : int64_t(batch) * heads * pitch * nblk_qk;

  auto payload = at::empty({payload_bytes}, u8);
  auto scale = at::empty({scale_bytes}, u8);

  at::Tensor k_payload, k_scale;
  int k_pitch = 0;
  if (kind == 3) {
    k_pitch = v2_qk_scale_pitch(int(other_seq_len), int(head_dim));
    k_payload = at::empty(
        {int64_t(batch) * other_heads * other_seq_len * head_dim}, u8);
    k_scale = at::empty(
        {int64_t(batch) * other_heads * k_pitch * nblk_qk}, u8);
  }

  const float* rot_signs = nullptr;
  const uint32_t* rot_mask = nullptr;
  if (rotate) {
    rot_signs = qk_rotation_signs.data_ptr<float>();
    rot_mask =
        reinterpret_cast<const uint32_t*>(qk_rotation_mask.data_ptr<int32_t>());
  }

  // Launch on x's device, not whatever happens to be current: an XPU-1 input
  // with XPU 0 current would otherwise submit device-1 pointers to device-0's
  // queue.
  c10::DeviceGuard device_guard(x.device());

  auto& queue = at::xpu::getCurrentXPUStream().queue();
  at::Tensor mean;
  auto run = [&](auto tag) {
    using T = decltype(tag);
    if (kind == 2) {
      if (smooth_v) {
        std::vector<const at::Tensor*> xs{&x};
        std::vector<int> rows{int(batch) * int(heads)};
        std::vector<int> seqs{int(seq_len)};
        std::vector<V2InputStrides> strides{
            v2_source_strides(x, int(heads))};
        auto means = seq_mean_batch<T>(queue, xs, rows, seqs, strides,
                                       int(head_dim), -1, nullptr, nullptr, true,
                                       nullptr);
        mean = means[0];
      }
      V2VJobDesc jv;
      jv.src = (const void*)x.data_ptr();
      jv.dst = payload.data_ptr<uint8_t>();
      jv.scale = scale.data_ptr<uint8_t>();
      jv.mean = mean.defined() ? mean.data_ptr<float>() : nullptr;
      jv.heads = int(heads);
      jv.seq = int(seq_len);
      jv.batch = int(batch);
      jv.nblk = nblk;
      jv.nrows = int64_t(batch) * heads;
      jv.nhd = nhd;
      jv.head_map = nullptr;
      jv.st = v2_source_strides(x, int(heads));
      // The V staging layout is the caller's choice: the V2 engine consumes the
      // interleaved order, the Hybrid engine consumes the plain one.
      jv.interleave = interleave_keys;
      v2_quantize_v<T>(queue, int(head_dim), jv);
      return;
    }

    auto make_qk = [&](const at::Tensor& t, uint8_t* dst, uint8_t* sc,
                       int h, int s, int p) {
      V2QkJobDesc j;
      j.src = (const void*)t.data_ptr();
      j.dst = dst;
      j.scale = sc;
      j.heads = h;
      j.seq = s;
      j.batch = int(batch);
      // Row count drives the grid AND the per-job row_end, so it must be the
      // caller's logical extent (not the padded one).
      j.nrows = int64_t(batch) * h * s;
      j.scale_pitch = p;
      j.scale_head_stride = p * nblk_qk;
      j.nhd = nhd;
      j.head_map = nullptr;
      j.st = v2_source_strides(t, h);
      j.gemm_stride_s = t.stride(nhd ? 1 : 2);
      j.gemm_stride_h = t.stride(nhd ? 2 : 1);
      return j;
    };
    V2QkJobDesc jq = make_qk(x, payload.data_ptr<uint8_t>(),
                             scale.data_ptr<uint8_t>(), int(heads),
                             int(seq_len), pitch);
    if (kind == 3) {
      V2QkJobDesc jk = make_qk(other, k_payload.data_ptr<uint8_t>(),
                               k_scale.data_ptr<uint8_t>(), int(other_heads),
                               int(other_seq_len), k_pitch);
      v2_quantize_qk_pair<T>(queue, x, int(head_dim), rot_signs, rot_mask, jq, jk);
    } else {
      // Single operand: the pair launcher zeroes the unused job by giving it
      // zero rows, but a dedicated call is clearer and avoids one wasted slot.
      V2QkJobDesc empty;
      empty.heads = 0;
      empty.seq = 0;
      v2_quantize_qk_pair<T>(queue, x, int(head_dim), rot_signs, rot_mask, jq,
                             empty);
    }
  };
  if (x.dtype() == at::ScalarType::Half) {
    run(sycl::half{});
  } else {
    run(sycl::ext::oneapi::bfloat16{});
  }
  if (kind == 3) return {payload, scale, k_payload, k_scale};
  if (!mean.defined()) mean = at::empty({0}, x.options().dtype(at::kFloat));
  return {payload, scale, mean};
}

// Compute half of the split: attention over the six buffers
// `sageattn_mxfp8_quantize` produced, with no quantizer. It reuses the fused
// path's V2Options and launch dispatch, so a split call costs what a fused call
// costs -- routing it through a merge/accumulate entry instead would add an
// FP32 staging pass a single block does not need.
void sageattn_v2_mxfp8_attend_fwd(
    const at::Tensor& q_data, const at::Tensor& q_scale,
    const at::Tensor& k_data, const at::Tensor& k_scale,
    const at::Tensor& v_data, const at::Tensor& v_scale,
    const at::Tensor& v_mean, at::Tensor& o, int64_t layout_code,
    int64_t heads_kv, int64_t kv_seq_len, bool is_causal,
    float softmax_scale, bool smooth_v, bool bf16_scores, at::Tensor lse) {
  constexpr char const* op = "sageattn_v2_mxfp8_attend";
  TORCH_CHECK(layout_code == 0 || layout_code == 1, op,
              ": layout_code must be 0 (HND) or 1 (NHD)");
  TORCH_CHECK(q_data.is_xpu() && o.is_xpu(), op, ": operands must be on XPU");
  TORCH_CHECK(q_data.is_contiguous() && k_data.is_contiguous() &&
                  v_data.is_contiguous(),
              op, ": payloads must be contiguous");
  TORCH_CHECK(q_data.scalar_type() == at::kByte, op,
              ": payloads must be uint8 (E4M3)");
  // HND is [B, H, S, D] and NHD is [B, S, H, D]; head_dim is always mode 3.
  // Check the rank first: a rank-3 `o` would otherwise throw a bare IndexError
  // out of o.size(3) before any contract check runs.
  TORCH_CHECK(o.dim() == 4, op, ": out must be a rank-4 tensor");
  int64_t const batch = o.size(0);
  int64_t const head_dim = o.size(3);
  int64_t const seq_q = o.size(layout_code == 0 ? 2 : 1);
  int64_t const heads_q = o.size(layout_code == 0 ? 1 : 2);
  TORCH_CHECK(batch > 0 && heads_q > 0 && seq_q > 0 && head_dim > 0,
              op, ": output shape must be fully specified");
  if (bf16_scores) {
    TORCH_CHECK(!is_causal, op,
                ": bf16_scores is not supported for causal attention");
    TORCH_CHECK(head_dim == 128, op,
                ": bf16_scores requires head_dim=128");
  }
  TORCH_CHECK(heads_kv > 0 && kv_seq_len > 0,
              op, ": heads_kv and kv_seq_len must be positive");
  TORCH_CHECK(heads_q % heads_kv == 0,
              op, ": heads_q must be a multiple of heads_kv (GQA)");
  TORCH_CHECK(head_dim % kMXGroupSize == 0,
              op, ": requires head_dim multiple of 32");
  // --- Output contract -----------------------------------------------------
  // The epilogue writes packed FP16/BF16 in the caller's layout. Without this,
  // a float32 or non-contiguous `o` is silently reinterpreted as BF16 and
  // corrupted.
  TORCH_CHECK(o.is_contiguous(),
              op, ": out must be a contiguous tensor");
  TORCH_CHECK(o.scalar_type() == at::kHalf ||
                  o.scalar_type() == at::kBFloat16,
              op, ": out must be float16 or bfloat16");
  TORCH_CHECK(o.size(3) == head_dim, op, ": out head_dim must match");
  // --- Device and architecture -------------------------------------------
  // Bound directly, so the Python wrapper's checks do not run for a direct
  // `_C.sageattn_v2_mxfp8_attend` caller. Every buffer is read through the
  // queue on o's device; a foreign device would submit pointers to the wrong
  // stream.
  TORCH_CHECK(is_xe3p_arch(o.get_device()), op,
              ": requires an Xe3P (CRI) device");
  auto const same_device = [&](const at::Tensor& t, char const* name) {
    TORCH_CHECK(t.defined() && t.device() == o.device(), op, ": ", name,
                " must be on out's device");
  };
  same_device(q_data, "q_data");
  same_device(q_scale, "q_scale");
  same_device(k_data, "k_data");
  same_device(k_scale, "k_scale");
  same_device(v_data, "v_data");
  same_device(v_scale, "v_scale");
  if (smooth_v) same_device(v_mean, "v_mean");
  if (lse.defined() && lse.numel() > 0) {
    same_device(lse, "lse");
    TORCH_CHECK(lse.scalar_type() == at::kFloat,
                op, ": lse must be float32");
  }
  // --- Scale buffer sizes -------------------------------------------------
  // The kernels index the scale grids as flat buffers, so a truncated one
  // would be read out of bounds rather than rejected.
  auto const check_scale = [&](const at::Tensor& t, int64_t elems,
                              char const* name) {
    TORCH_CHECK(t.defined() && t.scalar_type() == at::kByte &&
                    t.is_contiguous() && t.numel() == elems,
                op, ": ", name, " must be a contiguous uint8 buffer of ", elems,
                " elements (got ", t.defined() ? t.numel() : 0, ")");
  };
  int64_t const qk_pitch_q = v2_qk_scale_pitch(int(seq_q), int(head_dim));
  int64_t const qk_pitch_k = v2_qk_scale_pitch(int(kv_seq_len), int(head_dim));
  int const nblk_qk_v = int(head_dim / kMXGroupSize);
  check_scale(q_scale, batch * heads_q * qk_pitch_q * nblk_qk_v, "q_scale");
  check_scale(k_scale, batch * heads_kv * qk_pitch_k * nblk_qk_v, "k_scale");
  int64_t const nblk_v_seq = (kv_seq_len + kMXGroupSize - 1) / kMXGroupSize;
  check_scale(v_scale, batch * heads_kv * head_dim * nblk_v_seq, "v_scale");
  // Payload spans: Q is [B, Hq, Sq, D] and K/V [B, Hkv, Skv, D], packed HND.
  TORCH_CHECK(q_data.numel() == batch * heads_q * seq_q * head_dim,
              op, ": q_data size does not match [B,Hq,Sq,D]");
  TORCH_CHECK(k_data.numel() == batch * heads_kv * kv_seq_len * head_dim,
              op, ": k_data size does not match [B,Hkv,Skv,D]");
  TORCH_CHECK(v_data.numel() == batch * heads_kv * kv_seq_len * head_dim,
              op, ": v_data size does not match [B,Hkv,Skv,D]");
  // --- 32-bit layout bounds ----------------------------------------------
  // V2Options carries the packed batch/head strides as `int`, and the packed
  // HND strides are B*H*S*D, H*S*D and S*D. Compute them in int64 and reject
  // before the narrowing happens: at B=2, H=256, S=65536, D=128 the batch
  // stride is exactly 2^31, so the second batch would be addressed with an
  // overflowed stride.
  auto const fits_int = [&](int64_t v) {
    return v >= 0 && v <= std::numeric_limits<int>::max();
  };
  TORCH_CHECK(fits_int(seq_q * head_dim) &&
                  fits_int(heads_q * seq_q * head_dim) &&
                  fits_int(batch * heads_q * seq_q * head_dim),
              op, ": Q [B,H,Sq,D] strides exceed the 32-bit layout limit");
  TORCH_CHECK(fits_int(kv_seq_len * head_dim) &&
                  fits_int(heads_kv * kv_seq_len * head_dim) &&
                  fits_int(batch * heads_kv * kv_seq_len * head_dim),
              op, ": K/V [B,H,Skv,D] strides exceed the 32-bit layout limit");
  TORCH_CHECK(fits_int(heads_q) && fits_int(heads_kv) && fits_int(seq_q) &&
                  fits_int(kv_seq_len) && fits_int(batch),
              op, ": B/H/S must each fit a 32-bit index");

  // Launch on o's device, not whatever happens to be current.
  c10::DeviceGuard device_guard(o.device());
  auto& queue = at::xpu::getCurrentXPUStream().queue();
  int const nblk_qk = int(head_dim / kMXGroupSize);
  int const q_pitch = v2_qk_scale_pitch(int(seq_q), int(head_dim));
  int const k_pitch = v2_qk_scale_pitch(int(kv_seq_len), int(head_dim));
  int const nblk_v = int((kv_seq_len + kMXGroupSize - 1) / kMXGroupSize);
  bool const nhd = layout_code == 1;

  // Payloads are packed HND regardless of the caller's layout -- the quantizer
  // always emits that order -- so the strides here are the packed ones.
  float* const lse_ptr = lse.defined() && lse.numel() > 0
                             ? lse.data_ptr<float>()
                             : nullptr;
  const float* const mean_ptr =
      smooth_v && v_mean.defined() && v_mean.numel() > 0
          ? v_mean.data_ptr<float>()
          : nullptr;

  // O keeps the caller's layout; Q/K/V staging is always packed HND.
  int const o_stride_s = nhd ? int(heads_q) * int(head_dim) : int(head_dim);
  int const o_stride_h = nhd ? int(head_dim) : int(seq_q) * int(head_dim);
  int const o_stride_b =
      int(seq_q) * int(heads_q) * int(head_dim);

  auto run = [&](auto tag) {
    using T = decltype(tag);
    v2_mxfp8_launch<T>(queue, int(batch), int(heads_q), int(heads_kv),
                       int(seq_q), int(kv_seq_len), int(head_dim), is_causal,
                       softmax_scale, q_data.data_ptr(), k_data.data_ptr(),
                       v_data.data_ptr(), q_scale.data_ptr(),
                       k_scale.data_ptr(), v_scale.data_ptr(), q_pitch, k_pitch,
                       q_pitch * nblk_qk, k_pitch * nblk_qk, mean_ptr,
                       o.data_ptr(), o_stride_s, o_stride_h, o_stride_b,
                       lse_ptr, nullptr, 0, bf16_scores);
  };
  if (o.scalar_type() == at::kHalf) {
    run(sycl::half{});
  } else {
    run(sycl::ext::oneapi::bfloat16{});
  }

  // V smooth correction: same kernel and gating the fused path uses.
  if (mean_ptr != nullptr && v2tuning::kSmoothVSeparate) {
    int const heads_per_kv = int(heads_q / heads_kv);
    size_t const nvec =
        size_t(batch) * heads_q * seq_q * head_dim / kQuantVec;
    auto add_mean = [&](auto tag) {
      using T = decltype(tag);
      if (head_dim == 128) {
        deepklox::nd_launch_1d<V2AddVMean<T, 128>>(
            queue, nvec,
            V2AddVMean<T, 128>{(T*)o.data_ptr(), mean_ptr, int(heads_q),
                               int(heads_kv), int(seq_q), heads_per_kv, nhd,
                               nvec, nullptr, o_stride_s, o_stride_h,
                               o_stride_b},
            kQuantWgSize);
      } else if (head_dim == 256) {
        deepklox::nd_launch_1d<V2AddVMean<T, 256>>(
            queue, nvec,
            V2AddVMean<T, 256>{(T*)o.data_ptr(), mean_ptr, int(heads_q),
                               int(heads_kv), int(seq_q), heads_per_kv, nhd,
                               nvec},
            kQuantWgSize);
      } else {
        deepklox::nd_launch_1d<V2AddVMean<T, 64>>(
            queue, nvec,
            V2AddVMean<T, 64>{(T*)o.data_ptr(), mean_ptr, int(heads_q),
                              int(heads_kv), int(seq_q), heads_per_kv, nhd,
                              nvec},
            kQuantWgSize);
      }
    };
    if (o.scalar_type() == at::kHalf) {
      add_mean(sycl::half{});
    } else {
      add_mean(sycl::ext::oneapi::bfloat16{});
    }
  }
}

void sageattn_v2_mxfp8_forward_packed(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
    at::Tensor &o, int layout_code, float softmax_scale, bool smooth_v,
    const at::Tensor &qk_rotation_signs, const at::Tensor &qk_rotation_mask,
    const int32_t *head_map, int64_t num_mapped_heads) {
  constexpr const char *op = "sageattn_v2_mxfp8_forward_packed";
  TORCH_CHECK(layout_code == 0 || layout_code == 1, op,
              ": layout_code must be 0 (HND) or 1 (NHD)");
  TORCH_CHECK(q.is_xpu() && k.is_xpu() && v.is_xpu() && o.is_xpu(), op,
              ": Q/K/V/O must be on XPU");
  TORCH_CHECK(k.device() == q.device() && v.device() == q.device() &&
                  o.device() == q.device(),
              op, ": Q/K/V/O must be on the same device");
  TORCH_CHECK(
      q.scalar_type() == at::kBFloat16 && k.scalar_type() == at::kBFloat16 &&
          v.scalar_type() == at::kBFloat16 && o.scalar_type() == at::kBFloat16,
      op, ": Q/K/V/O must be BF16");
  TORCH_CHECK(q.dim() == 4 && k.sizes() == q.sizes() &&
                  v.sizes() == q.sizes() && o.sizes() == q.sizes() &&
                  q.size(0) == 1 && q.size(3) == 128,
              op,
              ": requires matching Q/K/V/O shapes with B=1, D=128, "
              "equal head counts and equal sequence lengths");
  TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous() &&
                  o.is_contiguous(),
              op, ": Q/K/V/O must be canonical contiguous HND/NHD tensors");
  int64_t heads = q.size(layout_code == 0 ? 1 : 2);
  int64_t sequence = q.size(layout_code == 0 ? 2 : 1);
  TORCH_CHECK(heads > 0 && sequence > 0, op, ": requires H>0 and positive S");
  TORCH_CHECK(q.numel() <= std::numeric_limits<int>::max(), op,
              ": tensor strides and sizes must fit 32-bit indexing");
  TORCH_CHECK(num_mapped_heads >= 0 && num_mapped_heads <= heads &&
                  (num_mapped_heads == 0 || head_map != nullptr),
              op,
              ": mapped head count must be in [0,H] with a non-null "
              "device int32 head_map for nonempty work");
  TORCH_CHECK(std::isfinite(softmax_scale) && softmax_scale > 0.0f, op,
              ": softmax_scale must be finite and positive");
  bool rotate = qk_rotation_signs.defined() && qk_rotation_signs.numel() > 0;
  bool mask = qk_rotation_mask.defined() && qk_rotation_mask.numel() > 0;
  if (rotate) {
    TORCH_CHECK(
        qk_rotation_signs.device() == q.device() &&
            qk_rotation_signs.scalar_type() == at::kFloat &&
            qk_rotation_signs.is_contiguous() && qk_rotation_signs.dim() == 1 &&
            qk_rotation_signs.numel() == 128,
        op, ": rotation signs must be contiguous float32 [128] on Q's device");
  }
  if (mask) {
    TORCH_CHECK(rotate && qk_rotation_mask.device() == q.device() &&
                    qk_rotation_mask.scalar_type() == at::kInt &&
                    qk_rotation_mask.is_contiguous() &&
                    qk_rotation_mask.dim() == 1 &&
                    qk_rotation_mask.numel() == 4,
                op,
                ": rotation mask requires signs and contiguous int32 [4] "
                "on Q's device");
  }
  const c10::DeviceGuard device_guard(q.device());
#if XPU_ENABLED_XE3P == 1
  TORCH_CHECK(is_xe3p_arch(), op, ": requires an Xe3P (CRI) device");
  if (num_mapped_heads == 0)
    return;
  auto sh = v2_shape_of(q, k, layout_code);
  // Keep the original surface pitches while compacting logical staging heads.
  sh.num_heads_q = sh.num_heads_kv = int(num_mapped_heads);
  auto &queue = c10::xpu::getCurrentXPUStream().queue();
  sageattn_v2_mxfp8_dispatch<sycl::ext::oneapi::bfloat16>(
      queue, sh, q, k, v, o, false, softmax_scale, smooth_v, qk_rotation_signs,
      qk_rotation_mask, false, nullptr, head_map, int(heads));
#else
  TORCH_CHECK(false, op, ": requires an Xe3P (CRI) build");
#endif
}

// ===========================================================================
// Public interface
// precision: 0 = auto (MXFP8), 1 = FP8, 2 = MXFP8.
// ===========================================================================

void sageattn_v2_fwd(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    at::Tensor& o, int layout_code, bool is_causal, float softmax_scale,
    bool smooth_v, int64_t precision,
    at::Tensor lse,               // [B, Hq, Sq] float32 LSE, or empty to skip
    at::Tensor qk_rotation_signs,  // 128 FP32 signs for rh128, or empty
    at::Tensor qk_rotation_mask,   // 4 packed int32 sign words, or empty
    bool bf16_scores)              // MXFP8 only: BF16 QK scores (opt-in)
    {
  auto& queue = at::xpu::getCurrentXPUStream().queue();
  TORCH_CHECK(q.is_xpu() && k.is_xpu() && v.is_xpu() && o.is_xpu(), "All tensors must be on XPU");
  TORCH_CHECK(q.dtype() == k.dtype() && q.dtype() == v.dtype(), "Q/K/V must have same dtype");
  TORCH_CHECK(q.dtype() == at::ScalarType::Half || q.dtype() == at::ScalarType::BFloat16,
              "sageattn_v2 supports float16 and bfloat16");
  V2Shape sh = v2_shape_of(q, k, layout_code);
  int head_dim = sh.head_dim;
  TORCH_CHECK(head_dim == 64 || head_dim == 128 || head_dim == 256,
              "sageattn_v2 supports head_dim 64, 128 and 256");

  bool use_mxfp8 = (precision == 2);
  bool use_fp8 = (precision == 1);
  if (precision == 0) use_mxfp8 = true;  // CRI default: MXFP8

  if (bf16_scores) {
    TORCH_CHECK(use_mxfp8, "sageattn_v2: bf16_scores requires precision='mxfp8'");
    TORCH_CHECK(!is_causal, "sageattn_v2: bf16_scores is not supported for causal attention");
    TORCH_CHECK(head_dim == 128, "sageattn_v2: bf16_scores requires head_dim=128");
  }

  float* lse_ptr = (lse.defined() && lse.numel() > 0) ? lse.data_ptr<float>() : nullptr;

  if (q.dtype() == at::ScalarType::Half) {
    if (use_mxfp8) {
      sageattn_v2_mxfp8_dispatch<sycl::half>(queue, sh, q, k, v, o, is_causal,
                                             softmax_scale, smooth_v, qk_rotation_signs,
                                             qk_rotation_mask, bf16_scores, lse_ptr, nullptr,
                                             0);
      return;
    }
    TORCH_CHECK(use_fp8 || use_mxfp8, "sageattn_v2: invalid precision mode");
    sageattn_v2_fp8_dispatch<sycl::half>(queue, sh, q, k, v, o, is_causal, softmax_scale,
                                         smooth_v, lse_ptr);
  } else {
    if (use_mxfp8) {
      sageattn_v2_mxfp8_dispatch<sycl::ext::oneapi::bfloat16>(
          queue, sh, q, k, v, o, is_causal, softmax_scale, smooth_v, qk_rotation_signs,
          qk_rotation_mask, bf16_scores, lse_ptr, nullptr, 0);
      return;
    }
    TORCH_CHECK(use_fp8 || use_mxfp8, "sageattn_v2: invalid precision mode");
    sageattn_v2_fp8_dispatch<sycl::ext::oneapi::bfloat16>(queue, sh, q, k, v, o,
                                                           is_causal, softmax_scale,
                                                           smooth_v, lse_ptr);
  }
}

}  // namespace FLASH_NAMESPACE
