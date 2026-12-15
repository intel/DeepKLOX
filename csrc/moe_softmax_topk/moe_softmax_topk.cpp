/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// moe_softmax_topk.cpp — pure SYCL
//
// "softmax over all N, then top-K, then renormalize" (pre-softmax) and "top-K
// on the raw logits, then softmax over those K" (post-softmax) are the same
// function because softmax is monotone, so both run one kernel and only K
// exponentials are evaluated.
//
// Fast path (num_experts in {32, 64, 128, 256}, topk <= 8): instead of K rounds
// of argmax + cross-lane butterfly, the top-K is selected with sorting/merging
// networks on 32-bit keys = (order-preserving value bits, reversed expert id).
// A compare-exchange is then one integer max and one min with no flag
// register, and the whole selection is a short, wide dependency graph:
//   1. one key per float4 chunk, from the chunk max,
//   2. the top-8 chunks (the top-K elements always lie in the top-K chunks),
//   3. the top-K of the 32 elements of those chunks, reloaded from L1.
// Keys are taken relative to the row max, which is lossless for every value
// within 2^(32 - log2(N)) order steps of it; when at least K chunk maxima are,
// the result is exact. Rows with a wider spread (e.g. straddling zero) use
// absolute keys instead, lossless for bf16/fp16-valued logits; otherwise the
// chunk keys are truncated and level 3 compares floats, and near-ties are
// detected and the row is redone exactly.
//
// LANES neighbouring work-items share a row, interleaved at float4 granularity
// so a lane quad covers one contiguous 64B sector per load. Ties go to the
// smallest expert index, matching torch.topk.

#include "namespace_config.h"
#include "../register_policy.h"
#include "../sycl_launch.h"

#include <sycl/sycl.hpp>
#include <torch/extension.h>
#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>

#include <cfloat>
#include <cstdint>
#include <limits>

// Tuning knobs (override with -D).
#ifndef MST_SG
#define MST_SG 16  // sub-group size
#endif
#ifndef MST_WG
#define MST_WG 64  // work-group size
#endif
#ifndef MST_SMALL_ELEMS
// Gating elements up to which rows are spread over a whole sub-group.
#define MST_SMALL_ELEMS 32768
#endif

namespace FLASH_NAMESPACE {
namespace {

constexpr int kSgSize = MST_SG;
constexpr int kWgSize = MST_WG;
constexpr float kNegInf = -std::numeric_limits<float>::infinity();

// IEEE-754 safe division (kept from the original implementation).
inline float ieee_div(float a, float b) {
  volatile float denom = b;
  return a / denom;
}

// Override the library-wide large-GRF mode, which halves resident threads.
inline auto default_props() {
  return sycl::ext::oneapi::experimental::properties{
      sycl::ext::oneapi::experimental::sub_group_size<kSgSize>,
      DEEPKLOX_GRF_PROP(128)};
}

// `sycl::vec` spills to scratch as soon as its address is taken; an over-aligned
// POD array does not.
template <typename T, int W>
struct alignas(sizeof(T) * W) WideVec {
  T v[W];
};

using F4 = WideVec<float, 4>;

inline F4 ld4(const float* __restrict__ p) {
  return *reinterpret_cast<const F4*>(p);
}

constexpr int ilog2(int n) {
  int b = 0;
  while ((1 << b) < n) ++b;
  return b;
}

constexpr int store_width(int topk) {
  return topk % 4 == 0 ? 4 : (topk % 2 == 0 ? 2 : 1);
}

// Butterfly argmax over LANES contiguous lanes. Ties go to the lower index.
template <int LANES>
inline void lane_group_argmax(const sycl::sub_group& sg, float& s, int& i) {
#pragma unroll
  for (int m = 1; m < LANES; m <<= 1) {
    const float os = sycl::permute_group_by_xor(sg, s, static_cast<size_t>(m));
    const int oi = sycl::permute_group_by_xor(sg, i, static_cast<size_t>(m));
    const bool take = (os > s) | ((os == s) & (oi < i));
    s = take ? os : s;
    i = take ? oi : i;
  }
}

// ---------------------------------------------------------------------------
// Keys and compare-exchange networks
// ---------------------------------------------------------------------------

// Monotone float -> int map with -0 == +0.
inline int ord_key(float f) {
  const int b = sycl::bit_cast<int>(f);
  const int s = b >> 31;
  return ((b & 0x7FFFFFFF) ^ s) - s;
}

inline float inv_ord_key(int k) {
  const int s = k >> 31;
  const int m = (k ^ s) - s;
  return sycl::bit_cast<float>(m | (s & static_cast<int>(0x80000000u)));
}

// Value order only, index as payload; the caller detects exact value ties.
struct FV {
  float v;
  int i;
};

inline unsigned kmax(unsigned a, unsigned b) { return sycl::max(a, b); }
inline unsigned kmin(unsigned a, unsigned b) { return sycl::min(a, b); }
inline FV kmax(const FV& a, const FV& b) {
  return {sycl::fmax(a.v, b.v), a.v < b.v ? b.i : a.i};
}
inline FV kmin(const FV& a, const FV& b) {
  return {sycl::fmin(a.v, b.v), a.v < b.v ? a.i : b.i};
}

template <typename T>
inline T kpad();
template <>
inline unsigned kpad<unsigned>() { return 0u; }
template <>
inline FV kpad<FV>() { return {kNegInf, std::numeric_limits<int>::max()}; }

inline unsigned kshuffle(const sycl::sub_group& sg, unsigned x, int m) {
  return sycl::permute_group_by_xor(sg, x, static_cast<size_t>(m));
}
inline FV kshuffle(const sycl::sub_group& sg, const FV& x, int m) {
  return {sycl::permute_group_by_xor(sg, x.v, static_cast<size_t>(m)),
          sycl::permute_group_by_xor(sg, x.i, static_cast<size_t>(m))};
}

inline void ce(unsigned& a, unsigned& b) {
  const unsigned hi = sycl::max(a, b);
  const unsigned lo = sycl::min(a, b);
  a = hi;
  b = lo;
}

inline void ce(FV& a, FV& b) {
  const bool t = a.v < b.v;
  const FV hi{sycl::fmax(a.v, b.v), t ? b.i : a.i};
  const FV lo{sycl::fmin(a.v, b.v), t ? a.i : b.i};
  a = hi;
  b = lo;
}

// Descending; optimal 19-comparator network.
template <typename T>
inline void sort8(T (&a)[8]) {
  ce(a[0], a[2]); ce(a[1], a[3]); ce(a[4], a[6]); ce(a[5], a[7]);
  ce(a[0], a[4]); ce(a[1], a[5]); ce(a[2], a[6]); ce(a[3], a[7]);
  ce(a[0], a[1]); ce(a[2], a[3]); ce(a[4], a[5]); ce(a[6], a[7]);
  ce(a[2], a[4]); ce(a[3], a[5]);
  ce(a[1], a[4]); ce(a[3], a[6]);
  ce(a[1], a[2]); ce(a[3], a[4]); ce(a[5], a[6]);
}

template <typename T>
inline void bitonic8(T (&a)[8]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) ce(a[i], a[i + 4]);
  ce(a[0], a[2]); ce(a[1], a[3]); ce(a[4], a[6]); ce(a[5], a[7]);
  ce(a[0], a[1]); ce(a[2], a[3]); ce(a[4], a[5]); ce(a[6], a[7]);
}

// a <- top 8 of (a ∪ b), both sorted descending; r <- max(r, 9th of the union).
template <typename T>
inline void merge_top(T (&a)[8], const T (&b)[8], T& r) {
  T lo = kmin(a[0], b[7]);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const T x = a[i], y = b[7 - i];
    a[i] = kmax(x, y);
    if (i) lo = kmax(lo, kmin(x, y));
  }
  r = kmax(r, lo);
  bitonic8(a);
}

// Sorted top-8 (padded) of the first n <= 8 entries.
template <int n, typename T>
inline void sort_small(T (&a)[8]) {
  static_assert(n == 1 || n == 2 || n == 4 || n == 8);
  if constexpr (n == 8) {
    sort8(a);
  } else {
    if constexpr (n == 2) ce(a[0], a[1]);
    if constexpr (n == 4) {
      ce(a[0], a[1]); ce(a[2], a[3]); ce(a[0], a[2]); ce(a[1], a[3]); ce(a[1], a[2]);
    }
#pragma unroll
    for (int i = n; i < 8; ++i) a[i] = kpad<T>();
  }
}

// keys[0..n) -> sorted top-8 in `top`, max rejected key in `r`.
template <int n, typename T>
inline void local_top8(const T* keys, T (&top)[8], T& r) {
  r = kpad<T>();
  constexpr int first = n < 8 ? n : 8;
#pragma unroll
  for (int i = 0; i < first; ++i) top[i] = keys[i];
  sort_small<first>(top);
#pragma unroll
  for (int g = 8; g < n; g += 8) {
    T b[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) b[i] = keys[g + i];
    sort8(b);
    merge_top(top, b, r);
  }
}

// Merge the per-lane top-8 lists of LANES contiguous lanes.
template <int LANES, typename T>
inline void lane_merge_top8(const sycl::sub_group& sg, T (&top)[8], T& r) {
#pragma unroll
  for (int m = 1; m < LANES; m <<= 1) {
    T b[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) b[i] = kshuffle(sg, top[i], m);
    r = kmax(r, kshuffle(sg, r, m));
    merge_top(top, b, r);
  }
}

template <int LANES, typename Op>
inline int lane_reduce(const sycl::sub_group& sg, int x, Op op) {
#pragma unroll
  for (int m = 1; m < LANES; m <<= 1)
    x = op(x, sycl::permute_group_by_xor(sg, x, static_cast<size_t>(m)));
  return x;
}

// Exact redo for the rows of this sub-group flagged in `mine`, one row (two
// for N = 32) at a time across the whole sub-group so it fits in a few
// registers: K rolled rounds of balanced max, lowest index carrying it,
// retire. Results go straight to memory, unnormalized first. Kept small and
// register-light on purpose: anything that spills here slows the fast path.
template <int N, int TOPK, int LANES>
inline void redo_exact(const sycl::sub_group& sg, const float* __restrict__ gating,
                       float* __restrict__ weights, int* __restrict__ indices,
                       int64_t token0, bool mine) {
  constexpr int kLR = N / 4 < kSgSize ? N / 4 : kSgSize;  // lanes per row
  constexpr int kG = N / (kLR * 4);
  const int sl = static_cast<int>(sg.get_local_linear_id());
  const int r = sl % kLR;
#pragma unroll 1
  for (int p = 0; p < kSgSize / LANES; p += kSgSize / kLR) {
    const int q = p + sl / kLR;
    const bool need =
        sycl::select_from_group(sg, static_cast<int>(mine), q * LANES) != 0;
    if (!sycl::any_of_group(sg, need)) continue;
    const int64_t token = token0 + (need ? q : 0);
    const float* __restrict__ row = gating + token * N;
    F4 v[kG];
#pragma unroll
    for (int g = 0; g < kG; ++g) v[g] = ld4(row + (g * kLR + r) * 4);
    float* __restrict__ wo = weights + token * TOPK;
    int* __restrict__ io = indices + token * TOPK;
    const bool store = need & (r == 0);
    float row_max = 0.0f, sum = 0.0f;
#pragma unroll 1
    for (int k = 0; k < TOPK; ++k) {
      float acc[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[e] = v[0].v[e];
#pragma unroll
      for (int g = 1; g < kG; ++g) {
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[e] = sycl::fmax(acc[e], v[g].v[e]);
      }
      float ws = sycl::fmax(sycl::fmax(acc[0], acc[2]), sycl::fmax(acc[1], acc[3]));
      int iacc[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) iacc[e] = v[0].v[e] == ws ? r * 4 + e : N;
#pragma unroll
      for (int g = 1; g < kG; ++g) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int idx = (g * kLR + r) * 4 + e;
          iacc[e] = v[g].v[e] == ws ? sycl::min(iacc[e], idx) : iacc[e];
        }
      }
      int wi = sycl::min(sycl::min(iacc[0], iacc[2]), sycl::min(iacc[1], iacc[3]));
      lane_group_argmax<kLR>(sg, ws, wi);
#pragma unroll
      for (int g = 0; g < kG; ++g) {
#pragma unroll
        for (int e = 0; e < 4; ++e)
          v[g].v[e] = (g * kLR + r) * 4 + e == wi ? kNegInf : v[g].v[e];
      }
      if (k == 0) row_max = ws;
      const float x = sycl::native::exp(ws - row_max);
      sum += x;
      if (store) {
        wo[k] = x;
        io[k] = wi;
      }
    }
    if (store) {
      const float inv = 1.0f / sum;
#pragma unroll 1
      for (int k = 0; k < TOPK; ++k) wo[k] *= inv;
    }
  }
}

// ---------------------------------------------------------------------------
// Fast path: num_experts and topk known at compile time.
// ---------------------------------------------------------------------------
template <int N, int TOPK, int LANES>
struct MoeSoftmaxTopkNet {
  static_assert(TOPK <= 8 && (N & (N - 1)) == 0);
  static constexpr int kNC = N / 4;         // float4 chunks per row
  static constexpr int kCpl = kNC / LANES;  // chunks per lane
  static constexpr int kCB = ilog2(kNC);    // chunk id bits
  static constexpr int kEB = ilog2(N);      // element id bits
  static constexpr int kCMask = (1 << kCB) - 1;
  static constexpr int kEMask = (1 << kEB) - 1;
  // Level 3 spreads the 8 chunks x 4 candidates over the LANES lanes.
  static constexpr int kEpl = 32 / LANES;
  static constexpr int kCChunks = kEpl >= 4 ? kEpl / 4 : 1;
  static constexpr int kCElems = kEpl >= 4 ? 4 : kEpl;
  static constexpr int kLocal = kCChunks * kCElems;
  // Values within this many order steps of the row max get lossless keys.
  static constexpr int kRange = static_cast<int>((1u << (32 - kEB)) - 1u);
  static constexpr int kW = store_width(TOPK);
  static_assert(kCpl >= 1 && LANES <= kSgSize && kNC >= 8);

  const float* __restrict__ gating;
  float* __restrict__ weights;
  int* __restrict__ indices;
  int64_t num_tokens;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return default_props();
  }

  void operator()(
      sycl::nd_item<1> it) const {
    const sycl::sub_group sg = it.get_sub_group();
    const int64_t gid = static_cast<int64_t>(it.get_global_linear_id());
    const int lane = static_cast<int>(gid & (LANES - 1));
    const int64_t token = gid / LANES;

    // Out-of-range groups still run (on row 0) so the sub-group stays
    // convergent for the shuffles; only the store is suppressed.
    const bool active = token < num_tokens;
    const float* __restrict__ row = gating + (active ? token : 0) * N;

    // Level 1: chunk maxima as order-preserving ints.
    int co[kCpl];
    int lowbits = 0;
#pragma unroll
    for (int c = 0; c < kCpl; ++c) {
      const F4 v = ld4(row + (c * LANES + lane) * 4);
#pragma unroll
      for (int e = 0; e < 4; ++e) lowbits |= sycl::bit_cast<int>(v.v[e]);
      co[c] = ord_key(sycl::fmax(sycl::fmax(v.v[0], v.v[1]),
                                 sycl::fmax(v.v[2], v.v[3])));
    }
    int omax = co[0];
#pragma unroll
    for (int c = 1; c < kCpl; ++c) omax = sycl::max(omax, co[c]);
    omax = lane_reduce<LANES>(sg, omax, [](int a, int b) { return sycl::max(a, b); });

    const int base = sycl::sub_sat(omax, kRange);
    int near = 0;
#pragma unroll
    for (int c = 0; c < kCpl; ++c) near += co[c] > base;
    near = lane_reduce<LANES>(sg, near, [](int a, int b) { return a + b; });
    const bool rel = near >= TOPK;
    const bool exact =
        (lane_reduce<LANES>(sg, lowbits, [](int a, int b) { return a | b; }) &
         kEMask) == 0;

    auto key_of = [&](int o, int shift) -> unsigned {
      const unsigned r = static_cast<unsigned>(sycl::max(o, base) - base) << shift;
      const unsigned a = static_cast<unsigned>(o ^ std::numeric_limits<int>::min()) &
                         ~((1u << shift) - 1u);
      return rel ? r : a;
    };

    // Level 2
    unsigned ck[kCpl];
#pragma unroll
    for (int c = 0; c < kCpl; ++c)
      ck[c] = key_of(co[c], kCB) |
              static_cast<unsigned>(kCMask - (c * LANES + lane));
    unsigned ct[8];
    unsigned cr;
    local_top8<kCpl>(ck, ct, cr);
    lane_merge_top8<LANES>(sg, ct, cr);
    // Truncated keys: the 8th and 9th chunk must not share a bucket.
    bool ok = rel | exact | ((ct[7] >> kCB) > (cr >> kCB));

    // Level 3: reload the candidate chunks (L1 hits).
    float cv[kLocal];
    int cidx[kLocal];
#pragma unroll
    for (int j = 0; j < kCChunks; ++j) {
      const int slot = kEpl >= 4 ? lane + j * LANES : lane / (4 / kEpl);
      // Masked OR, not a select chain: LLVM turns the latter into an indexed
      // load from a stack copy of ct.
      unsigned key = 0;
#pragma unroll
      for (int s = 0; s < 8; ++s)
        key |= ct[s] & (0u - static_cast<unsigned>(slot == s));
      const int off = (kCMask - static_cast<int>(key & kCMask)) * 4 +
                      (kEpl >= 4 ? 0 : (lane % (4 / kEpl)) * kEpl);
      if constexpr (kCElems == 4) {
        const F4 v = ld4(row + off);
#pragma unroll
        for (int e = 0; e < 4; ++e) cv[j * 4 + e] = v.v[e];
      } else {
#pragma unroll
        for (int e = 0; e < kCElems; ++e) cv[j * kCElems + e] = row[off + e];
      }
#pragma unroll
      for (int e = 0; e < kCElems; ++e) cidx[j * kCElems + e] = off + e;
    }

    float xs[TOPK];
    int wid[TOPK];
    if (sycl::all_of_group(sg, rel | exact)) {
      unsigned ek[8];
#pragma unroll
      for (int i = 0; i < kLocal; ++i)
        ek[i] = key_of(ord_key(cv[i]), kEB) |
                static_cast<unsigned>(kEMask - cidx[i]);
      sort_small<kLocal>(ek);
      unsigned er = 0u;
      lane_merge_top8<LANES>(sg, ek, er);
#pragma unroll
      for (int k = 0; k < TOPK; ++k) {
        wid[k] = kEMask - static_cast<int>(ek[k] & kEMask);
        const int o =
            rel ? base + static_cast<int>(ek[k] >> kEB)
                : static_cast<int>((ek[k] & ~static_cast<unsigned>(kEMask)) ^
                                   0x80000000u);
        xs[k] = inv_ord_key(o);
      }
    } else {
      FV top[8];
#pragma unroll
      for (int i = 0; i < kLocal; ++i) top[i] = {cv[i], cidx[i]};
      sort_small<kLocal>(top);
      FV r = kpad<FV>();
      lane_merge_top8<LANES>(sg, top, r);
      // Value ties need index order, which the float network does not keep.
#pragma unroll
      for (int k = 0; k < TOPK; ++k) {
        const float nb = k + 1 < 8 ? top[k + 1 < 8 ? k + 1 : 7].v : r.v;
        ok &= top[k].v != nb;
        xs[k] = top[k].v;
        wid[k] = top[k].i;
      }
    }

    if (active & (lane == 0)) write_out(token, xs, wid);

    // Rare. Done after the store so nothing from the fast path stays live.
    const bool redo = active & !ok;
    if (sycl::any_of_group(sg, redo))
      redo_exact<N, TOPK, LANES>(
          sg, gating, weights, indices,
          token - static_cast<int64_t>(sg.get_local_linear_id()) / LANES, redo);
  }

  void write_out(int64_t token, const float (&xs)[TOPK],
                 const int (&wid)[TOPK]) const {
    float num[TOPK];
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      num[k] = sycl::native::exp(xs[k] - xs[0]);
      sum += num[k];
    }
    const float inv = 1.0f / sum;
    float* __restrict__ wo = weights + token * TOPK;
    int* __restrict__ io = indices + token * TOPK;
#pragma unroll
    for (int b = 0; b < TOPK; b += kW) {
      WideVec<float, kW> tw;
      WideVec<int, kW> ti;
#pragma unroll
      for (int e = 0; e < kW; ++e) {
        tw.v[e] = num[b + e] * inv;
        ti.v[e] = wid[b + e];
      }
      *reinterpret_cast<WideVec<float, kW>*>(wo + b) = tw;
      *reinterpret_cast<WideVec<int, kW>*>(io + b) = ti;
    }
  }
};

// Generic path: arbitrary num_experts / topk.
template <int LANES>
struct MoeSoftmaxTopkGeneric {
  const float* __restrict__ gating;
  float* __restrict__ weights;
  int* __restrict__ indices;
  int64_t num_tokens;
  int num_experts;
  int topk;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return default_props();
  }

  void operator()(
      sycl::nd_item<1> it) const {
    const sycl::sub_group sg = it.get_sub_group();
    const int64_t gid = static_cast<int64_t>(it.get_global_linear_id());
    const int lane = static_cast<int>(gid & (LANES - 1));
    const int64_t token = gid / LANES;

    const bool active = token < num_tokens;
    const float* __restrict__ row = gating + (active ? token : 0) * num_experts;
    float* __restrict__ wo = weights + (active ? token : 0) * topk;
    int* __restrict__ io = indices + (active ? token : 0) * topk;

    float row_max = 0.0f;
    float ps = 0.0f;
    int pi = 0;
    float sum = 0.0f;
    for (int k = 0; k < topk; ++k) {
      float bs = kNegInf;
      int bi = num_experts;
      for (int i = lane; i < num_experts; i += LANES) {
        const float s = row[i];
        const bool below = (k == 0) | (s < ps) | ((s == ps) & (i > pi));
        const bool t = below & (s > bs);
        bs = t ? s : bs;
        bi = t ? i : bi;
      }
      lane_group_argmax<LANES>(sg, bs, bi);
      ps = bs;
      pi = bi;
      if (k == 0) row_max = bs;
      const float e = sycl::exp(bs - row_max);
      sum += e;
      if (active && lane == 0) {
        wo[k] = e;
        io[k] = bi;
      }
    }

    if (active && lane == 0) {
      const float inv = ieee_div(1.0f, sum);
      for (int k = 0; k < topk; ++k) wo[k] *= inv;
    }
  }
};

// ---------------------------------------------------------------------------
// Launch helpers
// ---------------------------------------------------------------------------
template <int N, int TOPK, int LANES>
void launch_net(sycl::queue& q, const float* gating, float* weights,
                int* indices, int64_t num_tokens) {
  constexpr int kTokensPerWg = kWgSize / LANES;
  const size_t groups =
      static_cast<size_t>((num_tokens + kTokensPerWg - 1) / kTokensPerWg);
  deepklox::nd_launch(q,
                      sycl::nd_range<1>{sycl::range<1>{groups * kWgSize},
                                        sycl::range<1>{kWgSize}},
                      MoeSoftmaxTopkNet<N, TOPK, LANES>{gating, weights,
                                                        indices, num_tokens});
}

template <int N, int TOPK>
void launch_fast(sycl::queue& q, const float* gating, float* weights,
                 int* indices, int64_t num_tokens) {
  // Few rows: spread each over as many lanes as possible for the shortest
  // chain. Otherwise 8 chunks per lane measured best.
  constexpr int kSmallLanes = N / 4 < kSgSize ? N / 4 : kSgSize;
  constexpr int kLanes = N / 32 > 4 ? N / 32 : 4;
  if (num_tokens * N <= MST_SMALL_ELEMS)
    launch_net<N, TOPK, kSmallLanes>(q, gating, weights, indices, num_tokens);
  else
    launch_net<N, TOPK, kLanes>(q, gating, weights, indices, num_tokens);
}

void launch_generic(sycl::queue& q, const float* gating, float* weights,
                    int* indices, int64_t num_tokens, int num_experts,
                    int topk) {
  constexpr int kLanes = kSgSize;
  constexpr int kTokensPerWg = kWgSize / kLanes;
  const size_t groups =
      static_cast<size_t>((num_tokens + kTokensPerWg - 1) / kTokensPerWg);
  const sycl::nd_range<1> range{sycl::range<1>{groups * kWgSize},
                                sycl::range<1>{kWgSize}};
  deepklox::nd_launch(q, range, MoeSoftmaxTopkGeneric<kLanes>{
                                    gating, weights, indices, num_tokens,
                                    num_experts, topk});
}

template <int N>
bool dispatch_topk(sycl::queue& q, const float* gating, float* weights,
                   int* indices, int64_t num_tokens, int topk) {
  switch (topk) {
    case 1:
      launch_fast<N, 1>(q, gating, weights, indices, num_tokens);
      return true;
    case 2:
      launch_fast<N, 2>(q, gating, weights, indices, num_tokens);
      return true;
    case 4:
      launch_fast<N, 4>(q, gating, weights, indices, num_tokens);
      return true;
    case 6:
      launch_fast<N, 6>(q, gating, weights, indices, num_tokens);
      return true;
    case 8:
      launch_fast<N, 8>(q, gating, weights, indices, num_tokens);
      return true;
    default:
      return false;
  }
}

void dispatch_experts_topk(sycl::queue& q, const float* gating, float* weights,
                           int* indices, int64_t num_tokens, int num_experts,
                           int topk) {
  // The fast kernels use 16B loads and stores; the generic one is scalar.
  const bool aligned = (reinterpret_cast<uintptr_t>(gating) % 16 == 0) &&
                       (reinterpret_cast<uintptr_t>(weights) % 16 == 0) &&
                       (reinterpret_cast<uintptr_t>(indices) % 16 == 0);

  bool done = false;
  // Exact match only: the fast kernel uses a compile-time row stride, so
  // dispatching e.g. num_experts=100 to the N=128 kernel would read past the row.
  if (aligned) {
    switch (num_experts) {
      case 32:
        done = dispatch_topk<32>(q, gating, weights, indices, num_tokens, topk);
        break;
      case 64:
        done = dispatch_topk<64>(q, gating, weights, indices, num_tokens, topk);
        break;
      case 128:
        done = dispatch_topk<128>(q, gating, weights, indices, num_tokens, topk);
        break;
      case 256:
        done = dispatch_topk<256>(q, gating, weights, indices, num_tokens, topk);
        break;
      default:
        break;
    }
  }
  if (!done)
    launch_generic(q, gating, weights, indices, num_tokens, num_experts, topk);
}

}  // namespace

void moe_softmax_topk(
    torch::Tensor& topk_weights,
    torch::Tensor& topk_indices,
    torch::Tensor& gating_output,
    int SoftmaxFunc,
    const bool renormalize,
    const c10::optional<at::Tensor>& bias) {
  TORCH_CHECK(gating_output.is_xpu(), "gating_output must be on XPU");
  TORCH_CHECK(topk_weights.device() == gating_output.device() &&
                  topk_indices.device() == gating_output.device(),
              "all tensors must be on the same XPU device");
  TORCH_CHECK(gating_output.dim() == 2 && topk_weights.dim() == 2 &&
                  topk_indices.dim() == 2,
              "gating_output and top-k outputs must be 2D");
  TORCH_CHECK(gating_output.is_contiguous() && topk_weights.is_contiguous() &&
                  topk_indices.is_contiguous(),
              "all tensors must be contiguous");
  TORCH_CHECK(topk_weights.scalar_type() == torch::kFloat,
              "topk_weights must be float32");
  TORCH_CHECK(topk_weights.sizes() == topk_indices.sizes() &&
                  topk_weights.size(0) == gating_output.size(0),
              "top-k output shapes must match the input token count");
  TORCH_CHECK(gating_output.size(1) > 0 && gating_output.size(1) <= INT32_MAX,
              "num_experts must be positive and fit int32");
  TORCH_CHECK(topk_weights.size(1) > 0 &&
                  topk_weights.size(1) <= gating_output.size(1),
              "topk must be in [1, num_experts]");
  TORCH_CHECK(gating_output.scalar_type() == torch::kFloat,
              "gating_output must be float32");
  TORCH_CHECK(topk_indices.scalar_type() == torch::kInt32,
              "topk_indices must be int32");
  TORCH_CHECK(!bias.has_value(), "bias not supported in fast path");
  TORCH_CHECK(SoftmaxFunc != 0 || renormalize,
              "moe_softmax_topk: SoftmaxFunc=0 with renormalize=false is not supported");

  const int num_experts = gating_output.size(-1);
  const int64_t num_tokens = gating_output.numel() / num_experts;
  const int topk = topk_weights.size(-1);

  if (topk >= num_experts) {
    topk_weights.fill_(ieee_div(1.0f, static_cast<float>(num_experts)));
    auto idx = torch::arange(num_experts, topk_indices.options());
    topk_indices.copy_(idx.unsqueeze(0).expand_as(topk_indices));
    return;
  }
  if (num_tokens == 0) return;

  const at::DeviceGuard device_guard(gating_output.device());
  auto& queue = c10::xpu::getCurrentXPUStream().queue();

  const float* gp = gating_output.data_ptr<float>();
  float* tw = topk_weights.data_ptr<float>();
  int* ti = topk_indices.data_ptr<int>();

  dispatch_experts_topk(queue, gp, tw, ti, num_tokens, num_experts, topk);
}

}  // namespace FLASH_NAMESPACE