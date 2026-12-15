/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// MegaMOE kernel arguments, shared memory, sync flags and device primitives.
#pragma once

#include "../megamoe_helpers.hpp"
#include "megamoe_config.hpp"
#include <cstdint>
#include <cute/tensor.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/oneapi/experimental/clock.hpp>
#include <sycl/sycl.hpp>
#include <type_traits>

namespace megamoe_small {

using megamoe::bf16;
using megamoe::ieee_div;
using megamoe::OrderedKey16;
using megamoe::vec_n_t;
namespace mxfp4 = megamoe::mxfp4;

struct Args {
  const bf16 *x; // [M, H]
  // T::kSharedMx8 takes given top-k, so the router slots hold the scales.
  union {
    bf16 *logits;         // [M, 512]; written when router_w is set
    const uint8_t *sh2_s; // T::kSharedMx8: e8m0 scales of sh2
  };
  union {
    const bf16 *router_w;  // [512, H] or null
    const uint8_t *sh13_s; // T::kSharedMx8: e8m0 scales of sh13
  };
  const bf16 *sh13;    // shared gate_up [2 Is, H] or null (e4m3 if kSharedMx8)
  const bf16 *sh2;     // shared down [H, Is] (e4m3 [H, Is] if kSharedMx8)
  const bf16 *shg;     // shared expert gate [H]
  const uint32_t *w13; // prepacked [E][K13/64][2I/16][8][16] dwords
  const uint8_t *s13;  // e8m0 [E, 2I, H/32]
  const uint32_t *w2;  // prepacked [E][K2/64][H/16][8][16] dwords
  const uint8_t *s2;   // e8m0 [E, H, I/32]
  bf16 *out;           // [M, H]
  uint8_t *act;        // MXFP4 x, its scales, shared act
  float
      *y; // FP32 rows [8][H], router logits [8][512], shared gate_up [8][2 Is]
  int *sync;
  int64_t s13_e, s13_n, s13_g;
  int64_t s2_e, s2_n, s2_g;
  int M, H, I, k13, k2, Is;
  float routed_scaling_factor;
  const int *ids;   // [M, topk] or null for the in-kernel top-k
  const float *wts; // [M, topk]
  int topk;
  int sh2_kn;   // bit 0: BF16 shared down K-major [Is][H] (N-contiguous);
                // bit 1: MXFP8 scales stored K-major ([N, K/32], stride (1, N))
  int sh2_from; // first work-group that takes shared down tasks
  // Caller-quantized x (MXFP4 [M, H/2], e8m0 [M, H/32]) under T::kGivenX.
  const uint32_t *xq_in;
  union {
    const uint8_t *xs_in; // T::kGivenX
    float swiglu_limit;   // T::kSwigluClamp: bf16-rounded limit
  };
};

// Kernel arguments past 256 bytes slow the persistent kernel; Args plus the SLM
// accessor must stay within it.
constexpr size_t kMaxArgs = 240;
static_assert(sizeof(Args) <= kMaxArgs, "MegaMOE kernel arguments too large");

// Largest H of an MXFP8 shared expert (x is quantized into SLM).
constexpr int kMx8MaxH = 6144;

// MXFP8 x of one work-group: e4m3 rows and e8m0 scales, quantized once.
template <class T> struct alignas(16) X8Slm {
  uint8_t q[T::kMaxTokens][kMx8MaxH];
  uint8_t s[T::kMaxTokens][kMx8MaxH / 32];
  int ready;
};
struct NoX8 {};

template <class T> struct Slm {
  int task;
  int last;
  int ready_mask; // thread 0: tokens seen ready
  int pe[2];      // the routed task's experts and weights
  float pw[2];
  float gu[kSubgroups][T::kSliceBlocks][kSG];
  float act[2 * T::kSlice];
  uint32_t act_q[2 * T::kSlice / 8];
  uint8_t act_s[2 * T::kSlice / 32];
  uint32_t lists[2][T::kRouteSG][kSG]; // top-k merge levels, double-buffered
  float rd[kSubgroups][kSG][kSG];
  std::conditional_t<T::kSharedMx8, X8Slm<T>, NoX8> x8;
};

// Counters and flags, zero between calls, at the same offsets in every
// instantiation so a workspace moves between them; then the routed pairs.
struct Sync {
  int *claim;
  int *exited;
  int *router_claim;
  int *router_done;
  int *sh13_done;
  int *sh2_claim;
  int *ready;     // [kSG]
  int *done;      // [kSG]
  float *sh_gate; // [kSG] sigmoid(x . shg)
  int *pair_e;    // [T::kMaxPairs]
  float *pair_w;  // [T::kMaxPairs]
};

template <class T> inline Sync sync_of(int *s) {
  static_assert(T::kMaxTokens <= kSG);
  Sync r;
  r.claim = s;
  r.exited = s + 1;
  r.router_claim = s + 2;
  r.router_done = s + 3;
  r.sh13_done = s + 4;
  r.sh2_claim = s + 5;
  r.ready = s + 6;
  r.done = r.ready + kSG;
  r.sh_gate = reinterpret_cast<float *>(r.done + kSG);
  r.pair_e = r.done + 2 * kSG;
  r.pair_w = reinterpret_cast<float *>(r.pair_e + T::kMaxPairs);
  return r;
}

using dev_atomic = sycl::atomic_ref<int, sycl::memory_order::acq_rel,
                                    sycl::memory_scope::device,
                                    sycl::access::address_space::global_space>;

inline void atomic_add(float &p, float v) {
  sycl::atomic_ref<float, sycl::memory_order::relaxed,
                   sycl::memory_scope::device,
                   sycl::access::address_space::global_space>(p)
      .fetch_add(v);
}

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));
typedef uint32_t u32x16 __attribute__((ext_vector_type(16)));
typedef uint32_t u32x32 __attribute__((ext_vector_type(32)));
typedef uint8_t u8x4 __attribute__((ext_vector_type(4)));
typedef float f32x8 __attribute__((ext_vector_type(8)));

using LoadCache = cute::XeLoadCachePolicy;

// d += A * B, e2m1 with e8m0 scales.
inline void bdpas(f32x8 &d, const u32x4 &a, const u32x8 &b, const u8x4 &sfa,
                  const u8x4 &sfb) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("{\n"
               ".decl DST     v_type=G type=f  num_elts=128 alias=<%0,0>\n"
               ".decl SRC1_UD v_type=G type=UD num_elts=128 alias=<%2,0>\n"
               ".decl SRC2_UD v_type=G type=UD num_elts=64  alias=<%1,0>\n"
               ".decl SRC3_UB v_type=G type=UB num_elts=64  alias=<%4,0>\n"
               ".decl SRC4_UB v_type=G type=UB num_elts=64  alias=<%3,0>\n"
               "bdpas.e2m1.e2m1.8.8 (M1, 16) DST.0 DST.0 SRC1_UD.0 SRC2_UD.0 "
               "SRC3_UB(0,0) SRC4_UB(0,0)\n"
               "}\n"
               : "+rw"(d)
               : "rw"(a), "rw"(b), "rw"(sfa), "rw"(sfb));
#endif
}

// d += A * B, bf16.
inline void dpas_bf16(f32x8 &d, const u32x4 &a, const u32x8 &b) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("{\n"
               ".decl DST     v_type=G type=f  num_elts=128 alias=<%0,0>\n"
               ".decl SRC1_UD v_type=G type=UD num_elts=128 alias=<%2,0>\n"
               ".decl SRC2_UD v_type=G type=UD num_elts=64  alias=<%1,0>\n"
               "dpas.bf.bf.8.8 (M1, 16) DST.0 DST.0 SRC1_UD.0 SRC2_UD(0,0)\n"
               "}\n"
               : "+rw"(d)
               : "rw"(a), "rw"(b));
#endif
}

// BL consecutive prepacked tiles by one 2D load.
template <int BL> inline void load_tiles(const uint32_t *tile, u32x8 *out) {
  static_assert(BL == 1 || BL == 2);
#if defined(__SYCL_DEVICE_ONLY__)
  int *p = __builtin_IB_subgroup_createBlock2DAddressPayload(
      reinterpret_cast<long>(tile), 63, 8 * BL - 1, 63, 0, 0, kSG, 8 * BL, 1);
  cute::XE_LOAD_2D<32, 8 * BL, kSG, kSG, LoadCache::kCA_CA_UC>::copy(
      p, reinterpret_cast<uint32_t *>(out));
#else
  (void)tile;
  (void)out;
#endif
}

// Prefetch one 16 x 32 bf16 tile.
inline void prefetch_tile(const void *base, int width_bytes, int height,
                          int x_dw, int y) {
#if defined(__SYCL_DEVICE_ONLY__)
  int *p = __builtin_IB_subgroup_createBlock2DAddressPayload(
      reinterpret_cast<long>(base), width_bytes - 1, height - 1,
      width_bytes - 1, x_dw, y, kSG, kSG, 1);
  cute::XE_PREFETCH_2D<32, kSG, kSG, kSG>::copy(p);
#else
  (void)base, (void)width_bytes, (void)height, (void)x_dw, (void)y;
#endif
}

// Prefetch two prepacked tiles.
inline void prefetch_tiles2(const uint32_t *tile) {
#if defined(__SYCL_DEVICE_ONLY__)
  int *p = __builtin_IB_subgroup_createBlock2DAddressPayload(
      reinterpret_cast<long>(tile), 63, 15, 63, 0, 0, kSG, 16, 1);
  cute::XE_PREFETCH_2D<32, 16, kSG, kSG>::copy(p);
#else
  (void)tile;
#endif
}

inline uint8_t e8m0_of(float pow2) {
  return uint8_t((sycl::bit_cast<uint32_t>(pow2) >> 23) & 0xFFu);
}

// silu(g) * u on bf16-rounded inputs; with kClamp, g = min(g, limit) and
// u = clamp(u, -limit, limit) first.
template <bool kClamp> inline float silu_mul(float g, float u, float limit) {
  float gb = float(bf16(g));
  float ub = float(bf16(u));
  if constexpr (kClamp) {
    gb = gb > limit ? limit : gb;
    ub = ub > limit ? limit : (ub < -limit ? -limit : ub);
  }
  const float sg = float(bf16(gb / (1.0f + sycl::exp(-gb))));
  return float(bf16(sg * ub));
}

// e4m3 byte of v, saturated to +-448: v in fp16 (exact for 16-bit inputs),
// then the hardware conversion.
inline uint32_t e4m3_encode(float v) {
  const sycl::half h = sycl::half(sycl::fmax(-448.0f, sycl::fmin(v, 448.0f)));
#if defined(__SYCL_DEVICE_ONLY__)
  uint8_t r;
  asm("{\n"
      ".decl IN_HF v_type=G type=HF num_elts=16 alias=<%1,0>\n"
      ".decl OUT_B v_type=G type=B  num_elts=16 alias=<%0,0>\n"
      "fcvt (M1_NM, 16) OUT_B(0,0)<1> IN_HF(0,0)<1;1,0>\n"
      "}\n"
      : "=rw"(r)
      : "rw"(h));
  return r;
#else
  return uint32_t(float(h) != 0.0f);
#endif
}

// e8m0 scale of a 32-group, as per_token_group_fp8_quant.
inline uint32_t mx8_scale_e8m0(float amax) {
  const float s =
      sycl::fmax(sycl::fmax(amax, 1e-10f) / 448.0f, 1.0f / (448.0f * 512.0f));
  const uint32_t bits = sycl::bit_cast<uint32_t>(s);
  return (bits >> 23) + ((bits & 0x7FFFFFu) != 0);
}

// d += A * B, e4m3 with e8m0 scales.
inline void bdpas_hf8(f32x8 &d, const u32x4 &a, const u32x8 &b, const u8x4 &sfa,
                      const u8x4 &sfb) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("{\n"
               ".decl DST     v_type=G type=f  num_elts=128 alias=<%0,0>\n"
               ".decl SRC1_UD v_type=G type=UD num_elts=128 alias=<%2,0>\n"
               ".decl SRC2_UD v_type=G type=UD num_elts=64  alias=<%1,0>\n"
               ".decl SRC3_UB v_type=G type=UB num_elts=64  alias=<%4,0>\n"
               ".decl SRC4_UB v_type=G type=UB num_elts=64  alias=<%3,0>\n"
               "bdpas.hf8.hf8.8.8 (M1, 16) DST.0 DST.0 SRC1_UD.0 SRC2_UD.0 "
               "SRC3_UB(0,0) SRC4_UB(0,0)\n"
               "}\n"
               : "+rw"(d)
               : "rw"(a), "rw"(b), "rw"(sfa), "rw"(sfb));
#endif
}

// Back-off between polls of a sync counter, in sub-group clock ticks.
constexpr uint64_t kPollTicks = 2000;

// Spin until *p >= v.
inline void wait_at_least(int *p, int v) {
  namespace syclex = sycl::ext::oneapi::experimental;
  while (dev_atomic(*p).load() < v) {
    const uint64_t t0 = syclex::clock<syclex::clock_scope::sub_group>();
    while (syclex::clock<syclex::clock_scope::sub_group>() - t0 < kPollTicks) {
    }
  }
}

template <class T> inline uint32_t *xq_of(const Args &a, int t) {
  if constexpr (T::kGivenX)
    return const_cast<uint32_t *>(a.xq_in) + int64_t(t) * (a.H / 8);
  else
    return reinterpret_cast<uint32_t *>(a.act) + int64_t(t) * (a.H / 8);
}
template <class T> inline uint8_t *xs_of(const Args &a, int t) {
  if constexpr (T::kGivenX)
    return const_cast<uint8_t *>(a.xs_in) + t * (a.H / 32);
  else
    return a.act + int64_t(T::kMaxTokens) * (a.H / 2) + t * (a.H / 32);
}
template <class T> inline bf16 *shared_act(const Args &a, int cb) {
  return reinterpret_cast<bf16 *>(a.act + int64_t(T::kMaxTokens) *
                                              (a.H / 2 + a.H / 32)) +
         int64_t(cb) * T::kMaxTokens * a.Is;
}
template <class T> inline float *router_partials(const Args &a) {
  return a.y + int64_t(T::kMaxTokens) * a.H;
}
template <class T> inline float *shared_gu(const Args &a) {
  return router_partials<T>(a) + T::kMaxTokens * T::kExperts;
}

} // namespace megamoe_small
