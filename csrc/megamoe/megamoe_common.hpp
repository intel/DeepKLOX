/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// MegaMOE kernel arguments, shared memory, sync flags and device primitives.
#pragma once

#include "megamoe_config.hpp"
#include "megamoe_helpers.hpp"
#include <cstdint>
#include <cute/tensor.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/oneapi/experimental/clock.hpp>
#include <sycl/sycl.hpp>
#include <type_traits>

namespace megamoe {

struct Args {
  const bf16 *x; // [M, H]
  // T::kSharedMx8 takes no logits output; sh2_s shares that slot.
  union {
    bf16 *logits;         // [M, 512]; written when router_w is set (softmax)
    const uint8_t *sh2_s; // T::kSharedMx8: e8m0 scales of sh2
    // T::kSharedApart: the shared expert, one buffer: w13, s13, w2, s2 back to
    // back in the routed tables' layouts (see shared_entry_ptr).
    const uint8_t *shared_expert;
    const float *bias13; // T::kBiasedRouted: [E, 2I]
  };
  const bf16 *router_w; // [kExperts, H] or null
  const bf16 *sh13;     // shared gate_up [2 Is, H] or null (e4m3 if kSharedMx8)
  const bf16 *sh2;      // shared down [H, Is] (e4m3 [H, Is] if kSharedMx8)
  // T::kSharedMx8 is ungated, so sh13_s shares the shared gate slot.
  union {
    const bf16 *shg;       // BF16 shared expert gate [H]
    const uint8_t *sh13_s; // T::kSharedMx8: e8m0 scales of sh13
    const float *bias2;    // T::kBiasedRouted: [E, H]
  };
  // Prepacked [E][K13/64][2I/16][8][16] dwords (K13/32 for kRoutedMx8).
  const uint32_t *w13; // PairRows: plain e2m1 [E, 2I, K13/2]
  const uint8_t *s13;  // e8m0 [E, 2I, H/32]
  // Prepacked [E][K2/64][H/16][8][16] dwords (K2/32 for kRoutedMx8).
  const uint32_t *w2; // PairRows: plain e2m1 [E, H, K2/2]
  const uint8_t *s2;  // e8m0 [E, H, I/32]
  bf16 *out;          // [M, H], or [M, topk, H] under PairRows
  uint8_t *act;       // MXFP4 x, its scales, shared act
  float *y;           // FP32 output rows, router logits, shared gate_up
  int *sync;
  int64_t s13_e, s13_n, s13_g;
  int64_t s2_e, s2_n, s2_g;
  int M, H, I, k13, k2;
  union {
    int Is;
    int n_local; // SigmoidBiasRouter: experts of this rank
  };
  float routed_scaling_factor;
  // T::kSwigluClamp: the limit of the shared expert (infinity: none).
  union {
    float shared_limit;
    bool is_per_expert; // T::kBiasedRouted: use the GPT-OSS activation
  };
  const int *ids; // [M, topk] or null for the in-kernel top-k
  union {
    const float *wts;         // [M, topk]
    const float *router_bias; // SigmoidBiasRouter: e_score_correction_bias
  };
  int topk;
  union {
    int sh2_kn; // bit 0: BF16 shared down K-major [Is][H] (N-contiguous);
                // bit 1: MXFP8 scales stored K-major ([N, K/32], stride (1, N))
    int expert_start; // SigmoidBiasRouter: first global expert of this rank
  };
  union {
    int sh2_from;   // first work-group that takes shared down tasks
    int shared_sel; // SigmoidBiasRouter: shared expert on the tokens t with
                    // t % (shared_sel >> 16) == shared_sel & 0xffff; 0: none
  };
  // Caller-quantized x (MXFP4 [M, H/2], e8m0 [M, H/32]) under T::kGivenX;
  // otherwise an optional [M] bool padding mask (skips routed experts for
  // padded rows).
  union {
    const uint32_t *xq_in;
    const bool *is_padding;
  };
  union {
    const uint8_t *xs_in; // T::kGivenX
    float swiglu_limit;   // T::kSwigluClamp: bf16-rounded limit
  };
};

template <class T> inline bool is_pad_token(const Args &a, int t) {
  if constexpr (T::kGivenX)
    return false;
  else
    return a.is_padding && a.is_padding[t];
}

// The sigmoid router keeps the picks of this rank only (expert parallelism).
template <class T>
constexpr bool kRouterEP = std::is_same_v<typename T::Router, SigmoidBiasTopK>;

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

// Rows of a routed group: the tokens of one expert in one A operand.
constexpr int kGroupRows = 8;

// Routed x / activation / weight elements a dword: e2m1, or e4m3 under
// kRoutedMx8.
template <class T> constexpr int kPerDword = T::kRoutedMx8 ? 4 : 8;

// The shared expert's buffer: w13, s13, w2 and s2 back to back, each as
// compact as one routed expert's (a routed table may be a strided view, so its
// expert stride is not used).
// mx8: e4m3 weights (one byte an element), else packed e2m1.
inline int64_t shared_expert_bytes(const Args &a, int which, bool mx8) {
  switch (which) {
  case 0:
    return int64_t(2) * a.I * a.k13 / (mx8 ? 1 : 2);
  case 1:
    return int64_t(2) * a.I * (a.k13 / 32);
  case 2:
    return int64_t(a.H) * a.k2 / (mx8 ? 1 : 2);
  default:
    return int64_t(a.H) * (a.k2 / 32);
  }
}
inline const uint8_t *shared_entry_ptr(const Args &a, int which, bool mx8) {
  int64_t off = 0;
  for (int i = 0; i < which; ++i)
    off += shared_expert_bytes(a, i, mx8);
  return a.shared_expert + off;
}

// The packed MXFP8 shared expert with caller ids: one more pair a token (pair
// topk: expert n_local, weight 1) on the tokens Args::shared_sel selects. The
// in-kernel router counts it in Args::topk instead.
template <class T>
constexpr bool kSharedPair = T::kRoutedMx8 && T::kSharedApart;
inline bool shared_mine(const Args &a, int t) {
  return a.shared_sel && t % (a.shared_sel >> 16) == (a.shared_sel & 0xffff);
}
template <class T> inline int pairs_of(const Args &a) {
  return a.topk + (kSharedPair<T> && a.ids ? 1 : 0);
}

// kSharedApart: the shared expert's addresses, and the down-phase ones of the
// task, resolved once a task by thread 0.
struct ApartSlm {
  uint64_t sh[4];
  uint64_t dn[4]; // w2 of unit A / B, s2 of unit A / B
};
struct NoApart {};

template <class T> struct Slm {
  int task;
  int last;
  int ready_mask; // thread 0: tokens seen ready
  int pe[2];      // single token: the task's experts and weights
  float pw[2];
  uint32_t lp_mask; // single token with caller ids: its local pairs
  int n_lp;
  // Grouped routed task: the activation rows of each of its two units.
  float act[2][kGroupRows][T::kSlice];
  uint32_t act_q[2][kGroupRows][T::kSlice / kPerDword<T>];
  uint8_t act_s[2][kGroupRows][(T::kSlice + 31) / 32];
  int fin[2 * kGroupRows]; // tokens of the previous task
  uint32_t fin_mask;       // the ones it completed
  // Routed groups: one expert and up to kGroupRows of its pairs.
  int grp_e[T::kMaxPairs];
  int grp_n[T::kMaxPairs];
  alignas(32) int grp_tok[T::kMaxPairs][kGroupRows];
  alignas(32) float grp_w[T::kMaxPairs][kGroupRows];
  int n_act; // routed groups (every expert with a token is in one)
  int sg_tot[T::kSubgroups];
  typename T::Router::KeyT lists[2][T::kRouteSG][kSG]; // top-k merge levels
  // Dense / shared down partial sums, or the routed gate_up K-part sums.
  union {
    float rd[T::kSubgroups][kSG][kSG];
    float gu[2 * T::kHalfSG / (T::kSliceBlocks / T::kBL13)][kGroupRows]
            [T::kSliceBlocks][kSG];
  };
  std::conditional_t<T::kSharedMx8, X8Slm<T>, NoX8> x8;
  std::conditional_t<T::kSharedApart, ApartSlm, NoApart> ap;
};

// Counters and flags, zero between calls (each user that touches one last
// re-zeroes it), at the same offsets in every instantiation so a workspace
// moves between them; then the routed pairs of one token. The expert table
// of M > 1 sits at kTableBase:
//   [0]                rt_done  tokens in the table
//   [16]               mask[kMaxExperts]  token bits of each expert
//   [16 + kMaxExperts] wt[kMaxExperts][kMaxRows]  weight of token t at [e][t]
constexpr int kTableBase = 4096, kMaxExperts = 1024, kMaxRows = 16;
constexpr int kTableLen = 16 + kMaxExperts + kMaxExperts * kMaxRows;
struct Sync {
  int *claim;
  int *picks; // SigmoidBiasRouter, one token: local picks + 1, readers << 16
  int *router_claim;
  int *router_done;
  int *sh13_done;
  int *sh2_claim;
  int *ready;     // [kSG]
  int *done;      // [kSG]
  float *sh_gate; // [kSG] sigmoid(x . shg)
  int *pair_e;    // [T::kMaxPairs]
  float *pair_w;  // [T::kMaxPairs]
  int *rt_done;
  int *mask;
  float *wt;
};

template <class T> inline Sync sync_of(int *s) {
  static_assert(T::kMaxTokens <= kSG && T::kSyncLen <= kTableBase);
  static_assert(T::kMaxTokens <= kMaxRows);
  Sync r;
  r.claim = s;
  r.picks = s + 1;
  r.router_claim = s + 2;
  r.router_done = s + 3;
  r.sh13_done = s + 4;
  r.sh2_claim = s + 5;
  r.ready = s + 6;
  r.done = r.ready + kSG;
  r.sh_gate = reinterpret_cast<float *>(r.done + kSG);
  r.pair_e = r.done + 2 * kSG;
  r.pair_w = reinterpret_cast<float *>(r.pair_e + T::kMaxPairs);
  int *tb = s + kTableBase;
  r.rt_done = tb;
  r.mask = tb + 16;
  r.wt = reinterpret_cast<float *>(r.mask + kMaxExperts);
  return r;
}

// x is read as given (BF16 / FP16, or caller MXFP4), not quantized in-kernel:
// one token with caller ids then needs nothing from the routing work-group
// before its weights are read.
template <class T> constexpr bool kXReady = T::kW16 || T::kGivenX;

// Index of the n-th (from 0) set bit of m.
inline int nth_bit(uint32_t m, int n) {
  for (; n > 0; --n)
    m &= m - 1;
  return sycl::ctz(m);
}

// Token t is complete: nothing reads its flags again in this call.
inline void reset_token(const Sync &q, int t) {
  q.done[t] = 0;
  q.ready[t] = 0;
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
typedef uint8_t u8x16 __attribute__((ext_vector_type(16)));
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

// d += A * B, e4m3 with e8m0 scales, in the register images of bdpas above
// (A: 8 rows of 32 K bytes, B: 8 K dwords of 4 bytes by 16 columns); one scale
// a row / column in byte 0.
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

// d += A * B, bf16, through the sycl-tla atom. a and b are in the atom's
// element-major register images.
using BfMma =
    cute::XE_DPAS_TT<8, float, cute::bfloat16_t, cute::bfloat16_t, float>;
template <class V> inline BfMma::AVector tla_a(const V &v, int Off) {
  BfMma::AVector r{};
#if defined(__SYCL_DEVICE_ONLY__)
#pragma unroll
  for (int i = 0; i < 8; ++i)
    r[i] = v[Off + i];
#endif
  return r;
}
template <class V> inline BfMma::BVector tla_b(const V &v, int Off) {
  BfMma::BVector r{};
#if defined(__SYCL_DEVICE_ONLY__)
#pragma unroll
  for (int i = 0; i < 16; ++i)
    r[i] = v[Off + i];
#endif
  return r;
}
inline void dpas_bf16_tla(f32x8 &d, const BfMma::AVector &a,
                          const BfMma::BVector &b) {
#if defined(__SYCL_DEVICE_ONLY__)
  BfMma::fma(d, a, b, d);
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

// Elements of one MX (e8m0) scale block.
constexpr int kMxBlock = 32;

// 2D block load payload over a row-major surface: width and pitch in bytes,
// height in rows; block origin x (in units of the load's element) and y, block
// width (elements), height (rows) and the number of blocks side by side.
inline int *block2d(const void *base, int width_bytes, int rows,
                    int pitch_bytes, int x, int y, int block_w, int block_h,
                    int blocks) {
#if defined(__SYCL_DEVICE_ONLY__)
  return __builtin_IB_subgroup_createBlock2DAddressPayload(
      reinterpret_cast<long>(base), width_bytes - 1, rows - 1, pitch_bytes - 1,
      x, y, block_w, block_h, blocks);
#else
  (void)base, (void)width_bytes, (void)rows, (void)pitch_bytes, (void)x,
      (void)y, (void)block_w, (void)block_h, (void)blocks;
  return nullptr;
#endif
}

// A prepacked tile row: 16 dwords.
constexpr int kTileRowBytes = 4 * kSG;
// d += A * B, fp16.
inline void dpas_fp16(f32x8 &d, const u32x4 &a, const u32x8 &b) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("{\n"
               ".decl DST     v_type=G type=f  num_elts=128 alias=<%0,0>\n"
               ".decl SRC1_UD v_type=G type=UD num_elts=128 alias=<%2,0>\n"
               ".decl SRC2_UD v_type=G type=UD num_elts=64  alias=<%1,0>\n"
               "dpas.hf.hf.8.8 (M1, 16) DST.0 DST.0 SRC1_UD.0 SRC2_UD(0,0)\n"
               "}\n"
               : "+rw"(d)
               : "rw"(a), "rw"(b));
#endif
}

template <bool kFp16>
inline void dpas16(f32x8 &d, const u32x4 &a, const u32x8 &b) {
  if constexpr (kFp16)
    dpas_fp16(d, a, b);
  else
    dpas_bf16(d, a, b);
}

// Two values as 16-bit lanes of a dword, low first.
template <bool kFp16> inline uint32_t pack16(float lo, float hi) {
  if constexpr (kFp16)
    return uint32_t(sycl::bit_cast<uint16_t>(sycl::half(lo))) |
           (uint32_t(sycl::bit_cast<uint16_t>(sycl::half(hi))) << 16);
  else
    return uint32_t(sycl::bit_cast<uint16_t>(bf16(lo))) |
           (uint32_t(sycl::bit_cast<uint16_t>(bf16(hi))) << 16);
}

// Output element i in the model's 16-bit type.
template <class T> inline void store_out(const Args &a, int64_t i, float v) {
  if constexpr (T::kFp16)
    reinterpret_cast<sycl::half *>(a.out)[i] = sycl::half(v);
  else
    a.out[i] = bf16(v);
}

using global_bytes =
    sycl::multi_ptr<const uint8_t, sycl::access::address_space::global_space,
                    sycl::access::decorated::yes>::pointer;

// p as a global pointer. The cast checks the address space at run time: cast
// a loop-invariant base once and offset the result.
inline global_bytes to_global(const uint8_t *p) {
  return sycl::address_space_cast<sycl::access::address_space::global_space,
                                  sycl::access::decorated::yes>(p)
      .get_decorated();
}

// Sub-group block read of N bytes a lane from p (16-byte aligned), striped:
// lane l gets bytes l, l + 16, ...
template <int N> inline sycl::vec<uint8_t, N> block_bytes(global_bytes p) {
  namespace syclex = sycl::ext::oneapi::experimental;
  sycl::vec<uint8_t, N> v;
  syclex::group_load(
      sycl::ext::oneapi::this_work_item::get_sub_group(), p, v,
      syclex::properties{syclex::data_placement_striped, syclex::full_group,
                         syclex::contiguous_memory, syclex::alignment<16>});
  return v;
}

// BL consecutive prepacked tiles by one 2D load.
template <int BL> inline void load_tiles(const uint32_t *tile, u32x8 *out) {
  static_assert(BL == 1 || BL == 2);
#if defined(__SYCL_DEVICE_ONLY__)
  int *p =
      block2d(tile, kTileRowBytes, 8 * BL, kTileRowBytes, 0, 0, kSG, 8 * BL, 1);
  cute::XE_LOAD_2D<32, 8 * BL, kSG, kSG, LoadCache::kCA_CA_UC>::copy(
      p, reinterpret_cast<uint32_t *>(out));
#else
  (void)tile;
  (void)out;
#endif
}

// Plain [N, K/2] e2m1 rows to [Atoms, BL] DPAS B tiles; K is in elements.
template <int BL, int Atoms = 1>
inline void load_plain_tiles(const uint32_t *w, int K, int kb, int col_block,
                             u32x8 *out) {
  static_assert(Atoms == 1 || Atoms == 2);
#pragma unroll
  for (int b = 0; b < BL; ++b) {
#if defined(__SYCL_DEVICE_ONLY__)
    std::conditional_t<Atoms == 1, u32x8, u32x16> v;
    int *p = block2d(w + int64_t(col_block + b) * kSG * (K / 8), K / 2, kSG,
                     K / 2, kb * 8, 0, 8 * Atoms, kSG, 1);
    cute::XE_LOAD_2D_TRANSPOSE<32, kSG, 8 * Atoms>::copy(
        p, reinterpret_cast<uint32_t *>(&v));
#pragma unroll
    for (int k = 0; k < Atoms; ++k)
#pragma unroll
      for (int j = 0; j < 8; ++j)
        out[k * BL + b][j] = v[k * 8 + j];
#endif
  }
}

// Prefetch one 16 x 32 bf16 tile (or 16 x 64 byte tile).
inline void prefetch_tile(const void *base, int width_bytes, int height,
                          int x_dw, int y, int pitch_bytes = 0) {
#if defined(__SYCL_DEVICE_ONLY__)
  const int pitch = pitch_bytes ? pitch_bytes : width_bytes;
  int *p = block2d(base, width_bytes, height, pitch, x_dw, y, kSG, kSG, 1);
  cute::XE_PREFETCH_2D<32, kSG, kSG, kSG>::copy(p);
#else
  (void)base, (void)width_bytes, (void)height, (void)x_dw, (void)y,
      (void)pitch_bytes;
#endif
}

// Prefetch two prepacked tiles.
inline void prefetch_tiles2(const uint32_t *tile) {
#if defined(__SYCL_DEVICE_ONLY__)
  int *p = block2d(tile, kTileRowBytes, 16, kTileRowBytes, 0, 0, kSG, 16, 1);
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
template <bool kClamp, class R = bf16, bool RoundSilu = true>
inline float silu_mul(float g, float u, float limit) {
  float gb = float(R(g));
  float ub = float(R(u));
  if constexpr (kClamp) {
    gb = gb > limit ? limit : gb;
    ub = ub > limit ? limit : (ub < -limit ? -limit : ub);
  }
  const float silu = gb / (1.0f + sycl::exp(-gb));
  const float sg = RoundSilu ? float(R(silu)) : silu;
  return float(R(sg * ub));
}

template <class T> inline int output_cols(const Args &a) {
  return (T::kPairOut ? a.topk : 1) * a.H;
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

// d += A * B, e4m3 with e8m0 scales, through the sycl-tla atom.
using Hf8Mma =
    cute::XE_BDPAS_TT<8, float, cute::float_e4m3_t, cute::float_e4m3_t, float>;
inline void bdpas_hf8_tla(f32x8 &d, const Hf8Mma::AVector &a,
                          const Hf8Mma::BVector &b, const u8x4 &sfa,
                          const u8x4 &sfb) {
#if defined(__SYCL_DEVICE_ONLY__)
  Hf8Mma::fma(d, a, b, d, sfa, sfb, 0, 0);
#endif
}

// Back-off between polls of a sync counter, in sub-group clock ticks.
constexpr uint64_t kPollTicks = 2000;
// Back-off of the waits on the routing's critical path (one or a few waiters).
constexpr uint64_t kRoutePollTicks = 200;

// Spin until *p >= v, polling every `ticks`.
inline void wait_at_least(int *p, int v, uint64_t ticks = kPollTicks) {
  namespace syclex = sycl::ext::oneapi::experimental;
  while (dev_atomic(*p).load() < v) {
    const uint64_t t0 = syclex::clock<syclex::clock_scope::sub_group>();
    while (syclex::clock<syclex::clock_scope::sub_group>() - t0 < ticks) {
    }
  }
}

// Bytes of one quantized x row in act: MXFP4, or MXFP8 under kRoutedMx8.
template <class T> inline int64_t xq_row_bytes(const Args &a) {
  return int64_t(a.H) * 4 / kPerDword<T>;
}
template <class T> inline uint32_t *xq_of(const Args &a, int t) {
  if constexpr (T::kGivenX)
    return const_cast<uint32_t *>(a.xq_in) + int64_t(t) * (a.H / 8);
  else
    return reinterpret_cast<uint32_t *>(a.act) +
           int64_t(t) * (a.H / kPerDword<T>);
}
template <class T> inline uint8_t *xs_of(const Args &a, int t) {
  if constexpr (T::kGivenX)
    return const_cast<uint8_t *>(a.xs_in) + t * (a.H / 32);
  else
    return a.act + T::kMaxTokens * xq_row_bytes<T>(a) + t * (a.H / 32);
}
template <class T> inline bf16 *shared_act(const Args &a, int cb) {
  return reinterpret_cast<bf16 *>(a.act + T::kMaxTokens *
                                              (xq_row_bytes<T>(a) + a.H / 32)) +
         int64_t(cb) * T::kMaxTokens * a.Is;
}
template <class T> inline float *router_partials(const Args &a) {
  return a.y + int64_t(T::kMaxTokens) * a.H;
}
template <class T> inline float *shared_gu(const Args &a) {
  return router_partials<T>(a) + T::kMaxTokens * T::kExperts;
}

} // namespace megamoe
