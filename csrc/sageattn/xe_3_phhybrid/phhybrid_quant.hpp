/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Per-tensor FP8 quantizer for the per-head hybrid FA (Xe3 / CRI).
 *
 * BF16 Q/K/V in, compact FP8 out, in three steps:
 *
 *   1. Per-head amax of K, then top-k selection. The k heads with the largest K
 *      amax become the outliers: a hot key head spikes the softmax, which is
 *      what E4M3 Q/K cannot carry. The rest are main heads. The same reduction
 *      yields the per-tensor amax over MAIN heads only, so an outlier cannot
 *      inflate the scale the main heads share.
 *   2. Quantize K's main heads to E4M3 with that scale.
 *   3. Repeat for Q and V. Their outlier membership comes from K — Q and V are
 *      never scored — but each gets its own main-head amax and scale.
 *
 * Input layout is either HND [B,H,S,D] or NHD [B,S,H,D]; a head's D channels
 * are contiguous in both. Compact FP8 output has an independent layout and
 * defaults to HND [B,H_main,S,D] for SDPA throughput.
 *
 * Selection runs on the host, from the per-head amax table. That is not a
 * shortcut: the FA takes its dequant scales as scalar kernel arguments and needs
 * the head partition to decide its launches, so both must reach the host
 * anyway. Doing it there costs one sync, needs no device kernel, and is
 * deterministic. Selection is shared across the batch (per-head amax is maxed
 * over B) because the FA indexes heads by original position.
 *
 * Both kernels follow the repo's bandwidth idioms from xe_3/x3_qkquant.hpp and
 * x3_vquant.hpp: 256-thread work groups, 8 elements per lane (16-byte loads),
 * head_dim as a template parameter so the per-token thread count is a compile
 * time constant, grf_size<128> for memory-bound occupancy, and a tagged handler
 * launch — group_local_memory is only sized for kernels the runtime can name.
 **************************************************************************************************/

#pragma once

#include <cstddef>

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/experimental/float_8bit/types.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "../../register_policy.h"
#include "../../sycl_launch.h"
#include "../hmt/sageattn_hmt_launch.hpp"

#ifndef CUTLASS_PRAGMA_UNROLL
#define CUTLASS_PRAGMA_UNROLL _Pragma("unroll")
#endif

namespace phhybrid_quant {

constexpr int kMaxHeads = 128;
constexpr float kFP8Max = 448.0f;    // E4M3 max magnitude
constexpr int kWgSize = 256;
constexpr int kSubGroups = kWgSize / 32;
constexpr int kVec = 8;              // elements/lane: 16B BF16 in, 8B FP8 out
constexpr int kSeqChunk = 128;       // tokens per (head, work group)

using Fp8Native = sycl::ext::oneapi::experimental::fp8_e4m3;  // RNE, saturates

// Bit order equals value order for non-negative floats, so an integer max on
// the bits is a float max. This runtime has no float atomic_max.
inline unsigned int fpos_bits(float x) { return sycl::bit_cast<unsigned int>(x); }

// Naturally aligned so IGC emits one wide access per load/store.
template <typename U, int N>
struct alignas(sizeof(U) * N) Vec {
  U v[N];
};

// ============================================================================
// Element addressing. stride_s is the token pitch; the head_dim stride is 1.
// ============================================================================
struct Layout {
  int B = 1, H = 1, S = 1, D = 128;
  bool nhd = false;
  bool output_nhd = false;
  size_t stride_b = 0, stride_h = 0, stride_s = 0;

  Layout() = default;
  Layout(int B_, int H_, int S_, int D_, bool nhd_, bool output_nhd_ = false)
      : B(B_), H(H_), S(S_), D(D_), nhd(nhd_), output_nhd(output_nhd_) {
    if (nhd) { stride_h = D; stride_s = size_t(H) * D; }
    else     { stride_h = size_t(S) * D; stride_s = D; }
    stride_b = size_t(H) * S * D;
  }
  // Pitches of the compact main-head tensor, which holds h_main heads.
  void compact(int h_main, size_t& sb, size_t& sh, size_t& ss) const {
    if (output_nhd) { sh = D; ss = size_t(h_main) * D; }
    else     { sh = size_t(S) * D; ss = D; }
    sb = size_t(h_main) * S * D;
  }
};

inline int num_chunks(int S) { return (S + kSeqChunk - 1) / kSeqChunk; }

// One partial per (b, h, seq chunk) for K. The host reduces these to the
// per-head amax. Only K is scanned because outlier heads are exclusively K outliers.
inline size_t num_partials(const Layout& lay) {
  return size_t(lay.B) * lay.H * num_chunks(lay.S);
}

inline size_t num_partials(const Layout& lay, bool /*ignored*/) {
  return num_partials(lay);
}

constexpr float hmt_scale_bound(int head_dim);

template <typename T>
struct PerHeadFp8HmtEpilogue {
  float scalar_inverse;

  CUTLASS_DEVICE void store(
      float const (&values)[32], uint8_t* payload, uint8_t* scales,
      int64_t head, int64_t row, int channel, int64_t, int dimension,
      int64_t sequence) const {
    if (row >= sequence) return;
    const T inverse(
        (scales ? reinterpret_cast<float const*>(scales)[head] : scalar_inverse) /
        hmt_scale_bound(dimension));
    Vec<uint8_t, 32> encoded;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < 32; ++i) {
      encoded.v[i] = Fp8Native(T(values[i]) * inverse).vals[0];
    }
    *reinterpret_cast<Vec<uint8_t, 32>*>(
        payload + (head * sequence + row) * dimension + channel) = encoded;
  }
};

template <typename T>
inline void launch_gemm_hmt_main(
    sycl::queue& queue, const T* input, uint8_t* output, const int* head_map,
    float amax, const Layout& layout, int heads, const float* inverse) {
  TORCH_CHECK(layout.B == 1 && layout.D == 128 && !layout.output_nhd,
              "per-head GEMM HMT requires B1, D128 and compact HND output");
  static_assert(std::is_same_v<T, sycl::ext::oneapi::bfloat16>);
  namespace common_hmt = deepklox::sageattn::hmt;
  using Element = cutlass::bfloat16_t;
  auto options = at::TensorOptions().device(at::kXPU).dtype(at::kBFloat16);
  auto matrix = at::empty({128, 128}, options);
  deepklox::nd_launch(
      queue, sycl::nd_range<1>(128 * 128, 256),
      common_hmt::BuildHmtMatrix<Element, 128>{
          reinterpret_cast<Element*>(matrix.data_ptr()), nullptr});
  auto* scales = reinterpret_cast<uint8_t*>(const_cast<float*>(inverse));
  const int64_t padded = (static_cast<int64_t>(layout.S) + 63) / 64 * 64;
  common_hmt::launch_pair<PerHeadFp8HmtEpilogue<T>>(
      queue, reinterpret_cast<Element const*>(input),
      reinterpret_cast<Element const*>(input), matrix, output, scales,
      output, scales, layout.S, layout.S, padded, padded, heads, 0,
      layout.stride_s, layout.stride_h, layout.stride_s, layout.stride_h,
      head_map, layout.H, layout.H,
      PerHeadFp8HmtEpilogue<T>{amax > 0.f ? kFP8Max / amax : 0.f});
}

// ============================================================================
// Preserved fused FWHT comparator; the non-HMT quantizer above is unchanged.
template <typename T>
struct QuantMainHmt {
  const T* in;
  uint8_t* out;
  const int* slot_to_head;
  const float* inv_per_slot;
  float inv;
  int B, h_main, S, chunks, head_dim;
  bool nhd;
  int64_t stride_b, stride_h, stride_s;
  int64_t out_b, out_h, out_s;

  QuantMainHmt(const T* input, uint8_t* output, const int* head_map, float amax,
               const Layout& layout, int heads, const float* inverse)
      : in(input), out(output), slot_to_head(head_map), inv_per_slot(inverse),
        inv(amax > 0.f ? kFP8Max / amax : 0.f), B(layout.B), h_main(heads),
        S(layout.S), chunks(num_chunks(layout.S)), head_dim(layout.D),
        nhd(layout.nhd), stride_b(layout.stride_b), stride_h(layout.stride_h),
        stride_s(layout.stride_s) {
    size_t b, h, s;
    layout.compact(heads, b, h, s);
    out_b = b;
    out_h = h;
    out_s = s;
  }

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<32>,
        DEEPKLOX_GRF_PROP(512)};
  }

  void operator()(sycl::nd_item<1> item) const {
    if (head_dim == 128) run<128>(item);
    else if (head_dim == 256) run<256>(item);
    else run<64>(item);
  }

  template <int HeadDim>
  void run(sycl::nd_item<1> item) const {
    constexpr int width = 32;
    constexpr int threads_per_token = HeadDim / width;
    constexpr int rows = kWgSize / threads_per_token;
    constexpr float norm = HeadDim == 128 ? 0x1.6a09e6p-4f :
                           HeadDim == 256 ? 0.0625f : 0.125f;
    const int64_t wg = item.get_group(0);
    const int64_t total = static_cast<int64_t>(B) * h_main;
    const int64_t bs = nhd ? wg % total : wg / chunks;
    const int64_t chunk = nhd ? wg / total : wg % chunks;
    const int64_t batch = bs / h_main, slot = bs % h_main;
    const int64_t head = slot_to_head[slot];
    const int tid = item.get_local_id(0);
    const int token_off = tid / threads_per_token;
    const int channel = (tid % threads_per_token) * width;
    const int local_seq =
        sycl::min(static_cast<int64_t>(kSeqChunk),
                  static_cast<int64_t>(S) - chunk * kSeqChunk);
    const T* src = in + batch * stride_b + head * stride_h +
                   chunk * kSeqChunk * stride_s;
    uint8_t* dst = out + batch * out_b + slot * out_h +
                   chunk * kSeqChunk * out_s;
    const T inverse((inv_per_slot ? inv_per_slot[slot] : inv) /
                     hmt_scale_bound(HeadDim));
    auto sg = item.get_sub_group();
    const int lane = sg.get_local_id()[0];
    for (int row = 0; row < local_seq; row += rows) {
      const int t = row + token_off;
      float values[width] = {};
      if (t < local_seq) {
        const auto pack = *reinterpret_cast<const Vec<T, width>*>(
            src + static_cast<int64_t>(t) * stride_s + channel);
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < width; ++j)
          values[j] = static_cast<float>(pack.v[j]);
      }
      CUTLASS_PRAGMA_UNROLL
      for (int step = 1; step < width; step *= 2) {
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < width; ++j) {
          if ((j & step) == 0) {
            const float a = values[j], b = values[j + step];
            values[j] = a + b;
            values[j + step] = a - b;
          }
        }
      }
      CUTLASS_PRAGMA_UNROLL
      for (int step = 1; step < threads_per_token; step *= 2) {
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < width; ++j) {
          const float other = sycl::select_from_group(sg, values[j], lane ^ step);
          values[j] = (lane & step) ? other - values[j] : values[j] + other;
        }
      }
      if (t < local_seq) {
        Vec<uint8_t, width> packed;
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < width; ++j)
          packed.v[j] = Fp8Native(T(values[j] * norm) * inverse).vals[0];
        *reinterpret_cast<Vec<uint8_t, width>*>(
            dst + static_cast<int64_t>(t) * out_s + channel) = packed;
      }
    }
  }
};

template <typename T>
inline void launch_quant_main(sycl::queue& queue, const T* input, uint8_t* output,
                              const int* head_map, float amax,
                              const Layout& layout, int heads,
                              const float* inverse, bool hmt) {
  if (!hmt) {
    launch_quant_main<T>(
        queue, input, output, head_map, amax, layout, heads, inverse);
    return;
  }
  if (deepklox::sageattn::hmt::gemm_enabled()) {
    launch_gemm_hmt_main<T>(
        queue, input, output, head_map, amax, layout, heads, inverse);
    return;
  }
  const int64_t groups =
      static_cast<int64_t>(layout.B) * heads * num_chunks(layout.S);
  deepklox::nd_launch(
      queue, sycl::nd_range<1>(groups * kWgSize, kWgSize),
      QuantMainHmt<T>(input, output, head_map, amax, layout, heads, inverse));
}

// ============================================================================
// Step 1a — per-head amax of K in one launch.
//
// Grid over (b, h) x seq chunks. Each work group covers kSeqChunk
// token rows of one head and writes ONE partial to a slot of its own.
//
// Deliberately not an atomic fold into a shared per-head accumulator: that
// needs a zeroing memset ahead of the kernel, and the memset/atomic pair proved
// nondeterministic here (the table came back all-zero on roughly a third of
// runs, on either launch, with the input verified clean). Unique slots need
// neither, so the result is deterministic by construction and the host reduces
// the ~140 chunks per head for free — the table it copies back is a few KB.
// ============================================================================
template <typename T>
struct HeadAmax {
  const T* k;
  float* partial;  // [B*H][chunks], one slot per work group
  int B, H, S, chunks, head_dim;
  size_t stride_b, stride_h, stride_s;

  HeadAmax() = default;
  HeadAmax(const T* k_, float* a, const Layout& l)
      : k(k_), partial(a), B(l.B), H(l.H), S(l.S),
        chunks(num_chunks(l.S)), head_dim(l.D), stride_b(l.stride_b),
        stride_h(l.stride_h), stride_s(l.stride_s) {}

  HeadAmax(const T* /*q_*/, const T* k_, const T* /*v_*/, float* a, const Layout& l)
      : HeadAmax(k_, a, l) {}

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<32>,
        DEEPKLOX_GRF_PROP(128)};
  }

  void operator()(sycl::nd_item<1> item) const {
    if (head_dim == 128) run<128>(item);
    else if (head_dim == 256) run<256>(item);
    else run<64>(item);
  }

  // Subgroup shuffle then one fold over kSubGroups: no per-thread SLM staging
  // and a single barrier, as in x3_qkquant's block_absmax.
  CUTLASS_DEVICE static float block_max(sycl::nd_item<1> item, float local_max) {
    auto slm = sycl::ext::oneapi::group_local_memory_for_overwrite<
        float[kSubGroups]>(item.get_group());
    float* s = *slm;
    auto sg = item.get_sub_group();
    float sg_max = sycl::reduce_over_group(sg, local_max, sycl::maximum<float>{});
    if (sg.get_local_id()[0] == 0) s[sg.get_group_id()[0]] = sg_max;
    sycl::group_barrier(item.get_group());
    float m = s[0];
    CUTLASS_PRAGMA_UNROLL
    for (int i = 1; i < kSubGroups; ++i) m = sycl::fmax(m, s[i]);
    return m;
  }

  template <int HeadDim>
  void run(sycl::nd_item<1> item) const {
    constexpr int kTPT = HeadDim / kVec;          // threads per token row
    constexpr int kRows = kWgSize / kTPT;         // rows one pass covers

    const int wg = int(item.get_group(0));
    const int bh = wg / chunks;
    const int chunk = wg - bh * chunks;
    const int b = bh / H, h = bh - b * H;

    const int tid = int(item.get_local_id(0));
    const int token_off = tid / kTPT;
    const int channel0 = (tid % kTPT) * kVec;

    int local_seq = S - chunk * kSeqChunk;
    if (local_seq > kSeqChunk) local_seq = kSeqChunk;

    const T* base = k + size_t(b) * stride_b + size_t(h) * stride_h +
                    size_t(chunk) * kSeqChunk * stride_s;

    float local_max = 0.0f;
    #pragma unroll 4
    for (int t = token_off; t < local_seq; t += kRows) {
      auto pack = *reinterpret_cast<const Vec<T, kVec>*>(
          base + size_t(t) * stride_s + channel0);
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < kVec; ++j)
        local_max = sycl::fmax(local_max, sycl::fabs(static_cast<float>(pack.v[j])));
    }

    // All threads must reach block_max — it contains a group barrier. Only the
    // writer is picked out afterwards.
    const float m = block_max(item, local_max);
    if (tid != 0) return;
    partial[wg] = m;
  }
};

// ============================================================================
// Step 1b — top-k selection (host), and the partition the FA needs.
// ============================================================================
struct Partition {
  std::array<int, kMaxHeads> mask{};          // [H]   1 = outlier (stays BF16), 0 = main
  std::array<int, kMaxHeads> slot_to_head{};  // [H-K] original head owning compact slot i
  std::array<int, kMaxHeads> head_to_slot{};  // [H]   compact slot of a main head, -1 else
  float amax_q = 0.f, amax_k = 0.f, amax_v = 0.f;
  float scale_q = 1.f, scale_k = 1.f, scale_v = 1.f;  // value = fp8 * scale
  int heads_main = 0;

  // Per-slot scales (for per-head FP8 quantization and dequantization)
  std::array<float, kMaxHeads> slot_scale_q{};
  std::array<float, kMaxHeads> slot_scale_k{};
  std::array<float, kMaxHeads> slot_scale_v{};
  std::array<float, kMaxHeads> slot_inv_q{};
  std::array<float, kMaxHeads> slot_inv_k{};
  std::array<float, kMaxHeads> slot_inv_v{};
};

constexpr float hmt_scale_bound(int head_dim) {
  return head_dim == 64 ? 8.f : 16.f;
}

inline void apply_hmt_dequant_scales(Partition& p, int head_dim) {
  const float margin = hmt_scale_bound(head_dim);
  p.scale_q *= margin;
  p.scale_k *= margin;
  for (int slot = 0; slot < p.heads_main; ++slot) {
    p.slot_scale_q[slot] *= margin;
    p.slot_scale_k[slot] *= margin;
  }
}

// Reduces the per-chunk partials to one amax per (b, head) for K.
inline void reduce_partials(const float* partial, int B, int H, int chunks,
                            std::vector<float>& head_amax) {
  // size_t(B) * size_t(H): casting the already-multiplied int loses
  // nothing for realistic B/H but is the bugprone-misplaced-widening pattern.
  head_amax.assign(size_t(B) * size_t(H), 0.f);
  for (int bh = 0; bh < B * H; ++bh) {
    const float* src = partial + std::ptrdiff_t(bh) * chunks;
    float m = 0.f;
    for (int c = 0; c < chunks; ++c) m = std::max(m, src[c]);
    head_amax[bh] = m;
  }
}

inline void reduce_partials_1op(const float* partial, int B, int H, int chunks,
                                std::vector<float>& head_amax) {
  reduce_partials(partial, B, H, chunks, head_amax);
}

inline void reduce_partials_2op(const float* partial, int B, int H, int chunks,
                                std::vector<float>& head_amax) {
  reduce_partials(partial, B, H, chunks, head_amax);
}

inline void reduce_partials_k(const float* partial, int B, int H, int chunks,
                              std::vector<float>& k_head_amax) {
  reduce_partials(partial, B, H, chunks, k_head_amax);
}

// Ranks heads by K-amax and marks the top K as outliers.
// Ties break toward the lower head index, so the partition is deterministic.
inline Partition select_outliers(const float* head_amax, int B, int H, int K) {
  Partition p;
  p.mask.fill(0);
  p.head_to_slot.fill(-1);
  auto hmax = [&](int h) {
    float v = 0.f;
    for (int b = 0; b < B; ++b) v = std::max(v, head_amax[b * H + h]);
    return v;
  };

  for (int r = 0; r < K; ++r) {
    int pick = -1;
    float pv = -1.f;
    for (int h = 0; h < H; ++h) {
      if (p.mask[h]) continue;
      const float v = hmax(h);
      if (v > pv) { pv = v; pick = h; }
    }
    if (pick < 0) break;  // fewer than K heads exist
    p.mask[pick] = 1;
  }

  int cur_slot = 0;
  const auto sc = [](float a) { return a > 0.f ? a / kFP8Max : 1.f; };
  for (int h = 0; h < H; ++h) {
    if (p.mask[h]) continue;
    p.head_to_slot[h] = cur_slot;
    p.slot_to_head[cur_slot] = h;
    const float ak = hmax(h);
    if (cur_slot < kMaxHeads) {
      const float s = sc(ak);
      const float inv = ak > 0.f ? kFP8Max / ak : 0.f;
      p.slot_scale_k[cur_slot] = s;
      p.slot_scale_q[cur_slot] = s;
      p.slot_scale_v[cur_slot] = s;
      p.slot_inv_k[cur_slot] = inv;
      p.slot_inv_q[cur_slot] = inv;
      p.slot_inv_v[cur_slot] = inv;
    }
    p.amax_k = std::max(p.amax_k, ak);
    cur_slot++;
  }
  p.heads_main = cur_slot;
  p.amax_q = p.amax_k;
  p.amax_v = p.amax_k;
  p.scale_k = sc(p.amax_k);
  p.scale_q = p.scale_k;
  p.scale_v = p.scale_k;
  return p;
}

// Outlier selection using 1 operand (K only).
inline Partition select_outliers_1op(const float* head_amax, int B, int H, int K, bool /*is_k*/ = true) {
  return select_outliers(head_amax, B, H, K);
}

// Relative-threshold dynamic outlier selection: keep the heads whose amax
// exceeds (ratio * max amax), clamped to [kmin, kmax]. Operates on the SAME
// per-head amax table as the fixed-K path, so it costs nothing beyond the
// selection itself. Reuses select_outliers once the count is known.
inline Partition select_outliers_dynamic(const float* head_amax, int B, int H,
                                         float ratio, int kmin, int kmax) {
  auto hmax = [&](int h) {
    float v = 0.f;
    for (int b = 0; b < B; ++b) v = std::max(v, head_amax[b * H + h]);
    return v;
  };
  int K = kmin;
  float max_amax = 0.f;
  for (int h = 0; h < H; ++h) max_amax = std::max(max_amax, hmax(h));
  if (max_amax > 0.f && ratio > 0.f) {
    const float thr = ratio * max_amax;
    int above = 0;
    for (int h = 0; h < H; ++h)
      if (hmax(h) > thr) ++above;
    K = std::max(kmin, std::min(kmax, above));
  }
  K = std::max(0, std::min(K, H - 1));
  return select_outliers(head_amax, B, H, K);
}

inline Partition select_outliers_1op_dynamic(const float* head_amax, int B, int H,
                                             float ratio, int kmin, int kmax,
                                             bool /*is_k*/ = true) {
  return select_outliers_dynamic(head_amax, B, H, ratio, kmin, kmax);
}

inline Partition select_outliers_k(const float* k_head_amax, int B, int H, int K) {
  return select_outliers(k_head_amax, B, H, K);
}

inline Partition select_outliers_qk(const float* head_amax, int B, int H, int K) {
  return select_outliers(head_amax, B, H, K);
}

// ============================================================================
// Steps 2 / 3 — quantize main heads into the compact FP8 tensor.
//
// Grid over (b, slot) x seq chunks, indexed by COMPACT slot rather than
// original head, so no work group is launched for an outlier head.
//
// The scale is already known from step 1, so this is a pure streaming
// read-convert-write: no reduction, no barrier, no local memory. The inverse
// scale is applied in the native type (7-bit mantissa, far above E4M3's 3-bit)
// and the SYCL e4m3 constructor emits one hardware cvt that saturates to 448.
// ============================================================================
template <typename T>
struct QuantMain {
  const T* in;
  uint8_t* out;
  const int* slot_to_head;  // device copy
  float inv;                // 448 / amax (per-tensor scale)
  const float* inv_per_slot; // per-slot 448 / amax (per-head scale, optional)
  int B, h_main, S, chunks, head_dim;
  size_t stride_b, stride_h, stride_s;   // source (H heads)
  size_t out_b, out_h, out_s;            // destination (h_main heads)

  QuantMain() = default;
  QuantMain(const T* in_, uint8_t* o, const int* s2h, float amax,
            const Layout& l, int h_main_, const float* inv_per_slot_ = nullptr)
      : in(in_), out(o), slot_to_head(s2h),
        inv(amax > 0.f ? kFP8Max / amax : 0.f),
        inv_per_slot(inv_per_slot_),
        B(l.B), h_main(h_main_), S(l.S),
        chunks(num_chunks(l.S)), head_dim(l.D), stride_b(l.stride_b),
        stride_h(l.stride_h), stride_s(l.stride_s) {
    l.compact(h_main_, out_b, out_h, out_s);
  }

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<32>,
        DEEPKLOX_GRF_PROP(512)};
  }

  void operator()(sycl::nd_item<1> item) const {
    if (head_dim == 128) run<128>(item);
    else if (head_dim == 256) run<256>(item);
    else run<64>(item);
  }

  template <int HeadDim>
  void run(sycl::nd_item<1> item) const {
    constexpr int kTPT = HeadDim / kVec;
    constexpr int kRows = kWgSize / kTPT;

    const int wg = int(item.get_group(0));
    const int bs = wg / chunks, chunk = wg - bs * chunks;
    const int b = bs / h_main, slot = bs - b * h_main;
    const int h = slot_to_head[slot];

    const int tid = int(item.get_local_id(0));
    const int token_off = tid / kTPT;
    const int channel0 = (tid % kTPT) * kVec;

    int local_seq = S - chunk * kSeqChunk;
    if (local_seq > kSeqChunk) local_seq = kSeqChunk;

    const T* src = in + size_t(b) * stride_b + size_t(h) * stride_h +
                   size_t(chunk) * kSeqChunk * stride_s;
    uint8_t* dst = out + size_t(b) * out_b + size_t(slot) * out_h +
                   size_t(chunk) * kSeqChunk * out_s;

    const float cur_inv = inv_per_slot ? inv_per_slot[slot] : inv;
    const T inv_t = T(cur_inv);
    for (int t = token_off; t < local_seq; t += kRows) {
      auto pack = *reinterpret_cast<const Vec<T, kVec>*>(
          src + size_t(t) * stride_s + channel0);
      Vec<uint8_t, kVec> vout;
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < kVec; ++j)
        vout.v[j] = Fp8Native(pack.v[j] * inv_t).vals[0];
      *reinterpret_cast<Vec<uint8_t, kVec>*>(
          dst + size_t(t) * out_s + channel0) = vout;
    }
  }
};

// ============================================================================
// Device launchers (exposed so a caller can reuse scratch across calls, and so
// the bandwidth test can time the kernels without the per-call malloc/free and
// the host selection sync polluting the number).
// ============================================================================

// Launch tags. Both kernels are named so the runtime can size them; HeadAmax
// additionally uses group_local_memory, which the untagged queue.parallel_for
// form leaves unallocated — that reads garbage and fails intermittently.
struct HeadAmaxTag {};
struct HeadAmaxKTag {};
struct QuantMainTag {};

// Step 1a: per-head amax of K in one launch.
// `d_partial` holds num_partials(lay) floats; every slot is written, so it needs no zeroing.
template <typename T>
inline void launch_head_amax(sycl::queue& q, const T* k_in, float* d_partial,
                             const Layout& lay) {
  const size_t n = num_partials(lay);
  deepklox::nd_launch<HeadAmaxKTag>(
      q, sycl::nd_range<1>(sycl::range<1>(n * kWgSize), sycl::range<1>(kWgSize)),
      HeadAmax<T>(k_in, d_partial, lay));
}

template <typename T>
inline void launch_head_amax(sycl::queue& q, const T* /*q_in*/, const T* k_in,
                             const T* /*v_in*/, float* d_partial, const Layout& lay) {
  launch_head_amax<T>(q, k_in, d_partial, lay);
}

// Steps 2/3 for one operand: quantize the main heads into the compact FP8
// tensor. `d_s2h` is the device slot->head map (h_main ints), `amax` the
// main-head amax passed by value.
template <typename T>
inline void launch_quant_main(sycl::queue& q, const T* in, uint8_t* out,
                              const int* d_s2h, float amax, const Layout& lay,
                              int h_main, const float* d_inv_per_slot = nullptr) {
  const size_t n = size_t(lay.B) * h_main * num_chunks(lay.S);
  deepklox::nd_launch<QuantMainTag>(
      q, sycl::nd_range<1>(sycl::range<1>(n * kWgSize), sycl::range<1>(kWgSize)),
      QuantMain<T>(in, out, d_s2h, amax, lay, h_main, d_inv_per_slot));
}

// ============================================================================
// Host driver
// ============================================================================
//
//   q_in/k_in/v_in     BF16 [B,H,S,D] (or NHD), all H heads
//   q_out/k_out/v_out  compact FP8 over the main heads, caller-allocated,
//                      each B*H_main*S*D bytes
//   p                  receives the partition: mask, slot mapping, amax, scales
//
// One device->host sync (the amax table) and one host->device upload
// (slot_to_head). The partition has to reach the host regardless: the FA takes
// its scales as scalar kernel arguments and derives its launches from the mask.
template <typename T>
inline Partition run_partition(sycl::queue& q, const T* k_in,
                               const Layout& lay, int K,
                               float* d_part_ext = nullptr) {
  const size_t n_part = num_partials(lay);
  float* d_part = d_part_ext ? d_part_ext : sycl::malloc_device<float>(n_part, q);

  launch_head_amax<T>(q, k_in, d_part, lay);

  std::vector<float> h_part(n_part);
  q.memcpy(h_part.data(), d_part, n_part * sizeof(float));
  q.wait();
  if (!d_part_ext) {
    sycl::free(d_part, q);
  }

  // ---- Step 1b: reduce the partials, then top-k selection on the host ----
  std::vector<float> h_amax;
  reduce_partials(h_part.data(), lay.B, lay.H, num_chunks(lay.S), h_amax);
  return select_outliers(h_amax.data(), lay.B, lay.H, K);
}

// Overload accepting q_in, k_in, v_in for compatibility.
// Scans ONLY K to eliminate Q/V memory traffic and latency.
template <typename T>
inline Partition run_partition(sycl::queue& q, const T* /*q_in*/, const T* k_in,
                               const T* /*v_in*/, const Layout& lay, int K,
                               float* d_part_ext = nullptr) {
  return run_partition<T>(q, k_in, lay, K, d_part_ext);
}

template <typename T>
inline Partition run_partition_k(sycl::queue& q, const T* k_in,
                                 const Layout& lay, int K,
                                 float* d_part_ext = nullptr) {
  return run_partition<T>(q, k_in, lay, K, d_part_ext);
}

// Dynamic (relative-threshold) partition: identical amax reduction to
// run_partition, but the outlier count is derived from ratio * max_amax
// instead of a fixed K, clamped to [kmin, kmax]. Reuses the single device->host
// sync that the fixed path needs, adding zero extra overhead.
template <typename T>
inline Partition run_partition_dynamic(sycl::queue& q, const T* k_in,
                                       const Layout& lay, float ratio,
                                       int kmin, int kmax,
                                       float* d_part_ext = nullptr) {
  const size_t n_part = num_partials(lay);
  float* d_part = d_part_ext ? d_part_ext : sycl::malloc_device<float>(n_part, q);
  launch_head_amax<T>(q, k_in, d_part, lay);

  std::vector<float> h_part(n_part);
  q.memcpy(h_part.data(), d_part, n_part * sizeof(float));
  q.wait();
  if (!d_part_ext) {
    sycl::free(d_part, q);
  }

  // ---- Step 1b: reduce the partials, then dynamic selection on the host ----
  std::vector<float> h_amax;
  reduce_partials(h_part.data(), lay.B, lay.H, num_chunks(lay.S), h_amax);
  return select_outliers_dynamic(h_amax.data(), lay.B, lay.H, ratio, kmin, kmax);
}

// Overload accepting q_in, k_in, v_in for compatibility.
template <typename T>
inline Partition run_partition_dynamic(sycl::queue& q, const T* /*q_in*/, const T* k_in,
                                       const T* /*v_in*/, const Layout& lay, float ratio,
                                       int kmin, int kmax,
                                       float* d_part_ext = nullptr) {
  return run_partition_dynamic<T>(q, k_in, lay, ratio, kmin, kmax, d_part_ext);
}

template <typename T>
inline Partition run_partition_k_dynamic(sycl::queue& q, const T* k_in,
                                         const Layout& lay, float ratio,
                                         int kmin, int kmax,
                                         float* d_part_ext = nullptr) {
  return run_partition_dynamic<T>(q, k_in, lay, ratio, kmin, kmax, d_part_ext);
}

template <typename T>
inline Partition run_partition_q(sycl::queue& q, const T* q_in,
                                 const Layout& lay, int K,
                                 float* d_part_ext = nullptr) {
  return run_partition<T>(q, q_in, lay, K, d_part_ext);
}

template <typename T>
inline Partition run_partition_qk(sycl::queue& q, const T* /*q_in*/, const T* k_in,
                                  const Layout& lay, int K,
                                  float* d_part_ext = nullptr) {
  return run_partition<T>(q, k_in, lay, K, d_part_ext);
}

// Full FP8-main pipeline. Call run_partition directly when a caller uses a
// different main-head representation but shares the same K-amax partition.
template <typename T>
inline void run_quantizer(sycl::queue& q, const T* q_in, const T* k_in,
                          const T* v_in, uint8_t* q_out, uint8_t* k_out,
                          uint8_t* v_out, const Layout& lay, int K,
                          Partition& p, float* d_part_ext = nullptr,
                          int* d_s2h_ext = nullptr) {
  p = run_partition<T>(q, k_in, lay, K, d_part_ext);
  const int h_main = p.heads_main;
  if (h_main <= 0) return;  // degenerate: every head is an outlier

  int* d_s2h = d_s2h_ext ? d_s2h_ext : sycl::malloc_device<int>(size_t(h_main), q);
  q.memcpy(d_s2h, p.slot_to_head.data(), size_t(h_main) * sizeof(int)).wait();

  // ---- Steps 2 and 3: quantize the main heads of K, then Q and V ----
  launch_quant_main<T>(q, k_in, k_out, d_s2h, p.amax_k, lay, h_main);
  launch_quant_main<T>(q, q_in, q_out, d_s2h, p.amax_q, lay, h_main);
  launch_quant_main<T>(q, v_in, v_out, d_s2h, p.amax_v, lay, h_main);
  q.wait();
  if (!d_s2h_ext) {
    sycl::free(d_s2h, q);
  }
}

}  // namespace phhybrid_quant
