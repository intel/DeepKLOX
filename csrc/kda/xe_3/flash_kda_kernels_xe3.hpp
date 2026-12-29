// Copyright (C) 2026 Intel Corporation, All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// Algorithm based on FlashKDA (https://github.com/MoonshotAI/FlashKDA).
#pragma once

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <utility>

#include "../../register_policy.h"
#include "../../sycl_launch.h"
#include <sycl/sycl.hpp>

#include <cute/tensor.hpp>
#include <cute/util/compat.hpp>
#include <cute/util/xe_split_barrier.hpp>

#include <cutlass/platform/platform.h>

#include "kda/kda_gate.hpp"
#include "kda/xe_3/flash_kda_xe3_policy.h"

#pragma clang diagnostic ignored "-Wpass-failed"

// FlashKDA-style Kimi Delta Attention prefill for CRI (Xe3P, 512 GRF).
//
// Only included from `flash_kda_xe3.cpp`, and only when that translation unit
// is built for Xe3P and without DEEPKLOX_KDA_DISABLE_FLASHKDA. It is a port
// of FlashKDA's two-kernel
// pipeline (csrc/smxx/fwd_kernel1.cuh / fwd_kernel2.cuh) with chunk size
// C = 16, in three launches:
//
//   tile prefix  prefix[s] = sum_{s' < s} ceil(len_{s'} / 16), so that the
//                K1' grid can be sized from a host-side upper bound
//                without a device synchronization.
//   K1'          one sub-group per (tile, head), fully parallel. Log2-domain
//                gate g = lambda * log2(e) * sigmoid(exp(A_log) * (x + b))
//                (b = dt_bias) with cumsum G and chunk total
//                Gamma = G[valid - 1]:
//                  Qt = q_hat * 2^G / sqrt(D)       (q_decayed, scale folded)
//                  Kt = k_hat * 2^G                 (k_decayed)
//                  Kh = k_hat * 2^-G                (k_inv, SLM only)
//                  Kr = k_hat * 2^(Gamma - G)       (k_restored)
//                  L  = StrictTril(Kt Kh^T) * diag(beta) rows
//                  IM[:, 0:16]  = INV' = (I + L)^-1 * Diag(beta)
//                  IM[:, 16:32] = M    = Tril(Qt Kh^T)
//                  Gm = 2^Gamma (linear)
//                Rows past the end of the sequence load nothing and are
//                forced to q = k = g = beta = 0, so every tail row and column
//                of Qt/Kt/Kr/INV'/M is exactly zero whatever the padding rows
//                of raw_gate / raw_beta contain (they may be uninitialized).
//   K2'          sequential over the sequence's tiles; one work-group per
//                (sequence, head) with a 16-row (value) slice of the fp32
//                state S[v][k] in registers per sub-group, or (R8x, see
//                `use_r8_slices`) two work-groups per (sequence, head) with
//                8-row slices. Per chunk each sub-group runs
//                  X^T = S Kt^T,  Y^T = S Qt^T
//                  U^T = (V^T - X^T) INV'^T           (== INV' (V - Kt S^T))
//                  O^T = Y^T + U^T M^T
//                  S   = S Diag(2^Gamma) + U^T Kr
//                The state keeps the cache's own [value][key] orientation, so
//                it is loaded and stored with plain block-2D copies and no SLM
//                transpose; the per-chunk products are the transposes of
//                FlashKDA's X = Kt S^T, U = INV' (V - X), O = Qt S^T + M U.
//
// Long prefills run K1' and K2' once per segment of global tiles instead of
// once per call (`flash_kda_launch`): the workspace then only holds one
// segment, which stays in the device cache from K1' to K2', and each K2'
// segment resumes from the state the previous one stored in the cache slot.
//
// The fused form runs one work-group per (sequence, head) item when all
// B * H of them fit on the Xe-cores at once, else one persistent work-group
// per Xe-core that chains a cost-balanced contiguous run of the head-major
// items, needs no tile prefix, and produces the first K1' window of the next
// item while the recurrence finishes the current one
// (`flashkda_fused_persistent_kernel`).
//
// Sequences whose slot is `pad_slot_id` (-1), or any slot outside
// [0, num_slots), or whose length is 0 are skipped
// entirely (no state read or write). Length-0 sequences own no tile; K1'
// writes zeros to the output rows of pad-slot sequences and of the tokens
// past the last sequence instead of processing them, so the output tensor
// needs no separate zero fill.

namespace kda_flashkda_xe3 {
using namespace cute;

static constexpr int kChunk = 16;
static constexpr int kHeadDim = 128;
static constexpr int kSubGroupSize = 16;
static constexpr int kLaneChannels = kHeadDim / kSubGroupSize;
static constexpr int kKeyBlocks = kHeadDim / kChunk;
// INV' and M side by side: a 64-byte wide bf16 surface.
static constexpr int kImWidth = 2 * kChunk;
static constexpr float kL2NormEps = 0.000001f;
static constexpr float kLog2e = 1.4426950408889634f;
static constexpr int kPadSlotId = -1;

// K1' is a grid-stride loop over tiles; this caps the number of tile
// work-groups launched per head.
static constexpr int kK1MaxTileGroups = 1 << 15;
// Registers per K1' thread in its small-GRF variant.
static constexpr int kK1GrfSize = 256;

// V-slice width of one K2' sub-group, in 16-row units. The 32-row variant
// (VB = 2) halves the duplicated operand reads but holds 256 fp32 state values
// per lane. It is only dispatched after M5 tuning. Until then it is built only
// for the fp32 state cache, so that it keeps compiling. With a 512-GRF CRI
// AOT build, IGC allocates that variant without spilling. The bf16-state
// variant spills about 8 KB per thread, so it is not instantiated.
static constexpr bool kEnableWideVSlice = false;

// When K2' issues the block-2D loads of the Kr fragments of a chunk. Every
// other B operand of the chunk (Kt, Qt, INV'|M) is loaded at chunk start.
enum K2KrLoad : int {
  kKrAtUse = 0,         // inside step 5, next to its DPAS
  kKrAtChunkStart = 1,  // with the other B operands
  kKrAfterStep1 = 2,    // once the Kt/Qt fragments are consumed
};
// N * H from which K2' is throughput bound (about 4 work-groups per Xe core).
// Below it, loading Kr after step 1 keeps fewer loads in flight and is faster;
// above it, loading everything up front is (CRI, 2026-09).
static constexpr int64_t kK2SaturatedWorkGroups = 128;
template <typename StateT>
inline constexpr bool kWideVSliceBuilt = std::is_same_v<StateT, float>;
template <int VB>
struct K2Shape {
  static_assert(VB == 1 || VB == 2, "V slice must be 16 or 32 rows");
  static constexpr int sub_groups = kHeadDim / (kChunk * VB);
  static constexpr int work_group_size = sub_groups * kSubGroupSize;
};

// How many chunks ahead K2' prefetches its workspace operands into cache.
static constexpr int kK2PrefetchDistance = 2;

// 16x16x16 DPAS tiling on one sub-group.
struct gemm_policy_16x16x16 {
  using WGTile = Shape<_16, _16, _16>;
  using SGLayout = Layout<Shape<_1, _1, _1>, Stride<_1, _1, _0>>;
};

template <typename T>
using MMA16 = typename cute::TiledMMAHelper<
    cute::MMA_Atom<XE_DPAS_TT<8, float, cutlass::platform::remove_cv_t<T>>>,
    cute::Layout<gemm_policy_16x16x16::WGTile>,
    gemm_policy_16x16x16::SGLayout>::TiledMMA;

// Naturally aligned POD pack; lowers to one wide load/store message.
template <typename T, int N>
struct alignas(sizeof(T) * N) VecPack {
  T data[N];
};

template <typename T, int N>
CUTE_DEVICE VecPack<T, N> load_pack(const T* ptr) {
  return *reinterpret_cast<const VecPack<T, N>*>(ptr);
}

template <typename T, int N>
CUTE_DEVICE void store_pack(T* ptr, const VecPack<T, N>& value) {
  *reinterpret_cast<VecPack<T, N>*>(ptr) = value;
}

template <typename T, int N>
CUTE_DEVICE void pack_to_float(const VecPack<T, N>& src, float (&dst)[N]) {
  CUTE_UNROLL
  for (int i = 0; i < N; ++i) {
    dst[i] = static_cast<float>(src.data[i]);
  }
}

template <typename T, int N>
CUTE_DEVICE void store_from_float(T* ptr, const float (&src)[N]) {
  VecPack<T, N> out;
  CUTE_UNROLL
  for (int i = 0; i < N; ++i) {
    out.data[i] = static_cast<T>(src[i]);
  }
  store_pack<T, N>(ptr, out);
}

CUTE_DEVICE int tiles_of(int seq_len) {
  return seq_len > 0 ? (seq_len + kChunk - 1) / kChunk : 0;
}

// Everything a launch needs. Trivially copyable, captured by value.
template <typename T, typename StateT>
struct FlashKdaParams {
  T* core_attn_out;         // [1, >=T, H, D]
  const T* q;               // [T, H * D]
  const T* k;               // [T, H * D]
  const T* v;               // [T, H * D]
  const T* raw_gate;        // [1, >=T, H, D]
  const float* raw_beta;    // [1, >=T, H]; bf16 when FlashKdaConv::beta_bf16
  StateT* recurrent_state;  // [slots, H, V, K]
  int64_t state_stride_0;   // elements between slots
  int num_slots;            // recurrent_state.size(0)
  const float* a_log;       // [H]
  const float* dt_bias;     // [H * D]
  float lower_bound;        // < 0
  const int* query_start_loc;
  const int* state_indices;
  const bool* has_initial_state;  // nullptr: every sequence has one
  // Workspace planes, each [min(tile_bound, segment_tiles)][H][...]: the
  // heads of a tile are adjacent, so K1' (consecutive work-groups are
  // consecutive heads of one tile) writes contiguously.
  T* Qt;        // [16][128]
  T* Kt;        // [16][128]
  T* Kr;        // [16][128]
  T* IM;        // [16][32]
  float* Gm;    // [128]
  int* prefix;  // [N + 1]
  int batch_size;
  int num_tokens;  // rows of core_attn_out; rows past query_start_loc[N] are zeroed
  int tile_bound;  // >= prefix[N], see workspace_layout (flash_kda_xe3.cpp)
  int num_heads;
  // Global tiles per K1'/K2' pass; <= 0 or >= tile_bound: a single pass.
  int segment_tiles;
  // Set by `flash_kda_launch`: a K1'/K2' launch covers the global tiles
  // [tile_begin, tile_end), and the workspace holds tile t at index
  // t - tile_begin.
  int tile_begin;
  int tile_end;
  // Prefix-cache checkpoints (checkpoint_every <= 0: off).
  // Entry checkpoint_cu_starts[seq] + j - 1 of checkpoint_indices names the
  // checkpoint_state row [H, V, K] that receives the state after the first
  // j * checkpoint_every tokens of seq (a multiple of kChunk); -1 skips it.
  StateT* checkpoint_state;
  int64_t checkpoint_stride_0;
  const int* checkpoint_cu_starts;
  const int* checkpoint_indices;
  int checkpoint_every;
  int num_checkpoints;
  int num_checkpoint_indices;
  // Host-decided: whether K1' should prefetch the 16 gate rows into L2
  // before the main loop. Only set when the producer's cold-miss latency
  // is exposed to the consumer: fused Parts<=1 (16 producer SGs, 1:1) or
  // persistent, token_stride <= 4 KB (consumer chunk short enough), and
  // avg_tiles >= 8/12 (fixed overhead amortized; 12 for fp32 state).
  // Parts>1 has 32/64 producer SGs, cold misses are masked by other SGs,
  // and prefetch adds LSC traffic (measured +1.8% at tp8_b1_t51200).
  // See flash_kda_xe3.cpp for the host-side policy.
  bool gate_prefetch_enable;
};

// Fused q/k short conv (kConvW taps, SiLU): q/k of FlashKdaParams are then
// the raw projections. Only the conv instantiations take it, as a separate
// kernel argument: any field added to FlashKdaParams, even in its padding,
// slows the plain kernels.
template <typename T>
struct FlashKdaConv {
  // First: at the end its padding measurably slows the conv kernels.
  int beta_bf16;         // FlashKdaParams::raw_beta holds bf16 logits
  int beta_stride;       // raw_beta row stride (>= H; beta_rows_readable
                         // bounds it to int32, K1 indexes in int64)
  const T* w;            // [kConvW, w_stride] tap-major
  int64_t w_stride;
  int64_t wq_off;        // q channel 0 in w / state
  int64_t wk_off;
  const T* state;        // [slots, kConvW - 1, *], read only
  int64_t slot_stride;
  int64_t tap_stride;
  int64_t x_stride;      // q/k row stride (elements)
  const bool* has_init;  // nullptr: no sequence has history
};

// The conv argument of a kernel functor: empty without the conv, so the
// functor of a plain kernel is exactly FlashKdaParams.
// The kernels take it by value: the address of a kernel argument would keep
// it in memory rather than in registers.
template <typename T, bool FusedConv>
struct FlashKdaConvArg {
  FlashKdaConv<T> conv() const { return FlashKdaConv<T>{}; }
};
template <typename T>
struct FlashKdaConvArg<T, true> {
  FlashKdaConv<T> conv_;
  FlashKdaConv<T> conv() const { return conv_; }
};

// Pad slots (-1) and out-of-range slots own no state: skip them.
template <typename P>
inline bool slot_valid(const P& p, int slot) {
  return slot >= 0 && slot < p.num_slots;
}

// Walks a sequence's checkpoint grid points in order. Grid point j (from 1)
// is sequence tile j * step - 1 and entry first + j - 1 of
// checkpoint_indices. `tile` is the next grid point at or after the
// sequence tile the walk started from, or kNoTile past the sequence's
// entries. The kernels compare against `tile` instead of testing every
// chunk against the grid, and take a grid point's row from registers: the
// sub-group loads entries kSubGroupSize at a time, one per lane, a batch
// ahead, so no load waits in the chunk loop.
template <typename P>
struct CheckpointCursor {
  static constexpr int kNoTile = 0x7fffffff;
  int tile = kNoTile;
  int step = 0;
  int64_t j = 0;
  int64_t end = 0;
  // Lane l of `batch` holds entry base + l, of `next_batch` entry
  // base + kSubGroupSize + l.
  int64_t base = 0;
  int batch = -1;
  int next_batch = -1;

  CheckpointCursor() = default;

  // int64: a start near INT32_MAX must not overflow below.
  CheckpointCursor(const P& p, int seq, int seq_tile) {
    if (p.checkpoint_every <= 0) {
      return;
    }
    step = p.checkpoint_every / kChunk;
    end = sycl::min(static_cast<int64_t>(p.checkpoint_cu_starts[seq + 1]),
                    static_cast<int64_t>(p.num_checkpoint_indices));
    const int64_t k = (static_cast<int64_t>(seq_tile) + step) / step;
    j = p.checkpoint_cu_starts[seq] + k - 1;
    const int64_t t = k * step - 1;
    tile = j < end && t < kNoTile ? static_cast<int>(t) : kNoTile;
    base = j;
    batch = load(p, base);
    next_batch = load(p, base + kSubGroupSize);
  }

  // Row `tile` stores to for head `head_id`, or nullptr to skip it.
  auto dst(const P& p, int head_id) const -> decltype(P::checkpoint_state) {
    const int row = sycl::group_broadcast(
        sycl::ext::oneapi::this_work_item::get_sub_group(), batch,
        static_cast<int>(j - base));
    if (row < 0 || row >= p.num_checkpoints) {
      return nullptr;
    }
    return p.checkpoint_state +
           static_cast<int64_t>(row) * p.checkpoint_stride_0 +
           static_cast<int64_t>(head_id) * kHeadDim * kHeadDim;
  }

  // Steps past the current grid point.
  void advance(const P& p) {
    ++j;
    const int64_t t = static_cast<int64_t>(tile) + step;
    tile = j < end && t < kNoTile ? static_cast<int>(t) : kNoTile;
    if (j - base == kSubGroupSize) {
      base = j;
      batch = next_batch;
      next_batch = load(p, base + kSubGroupSize);
    }
  }

 private:
  // Entry first + lane of a batch, -1 past the sequence's entries.
  int load(const P& p, int64_t first) const {
    const int64_t i =
        first + sycl::ext::oneapi::this_work_item::get_sub_group()
                    .get_local_linear_id();
    return i >= 0 && i < end ? p.checkpoint_indices[i] : -1;
  }
};

template <bool Ckpt, typename P>
inline CheckpointCursor<P> checkpoint_cursor(const P& p, int seq,
                                             int seq_tile) {
  if constexpr (Ckpt) {
    return CheckpointCursor<P>(p, seq, seq_tile);
  } else {
    return {};
  }
}

// C += A @ B^T for a single K tile, with A already in registers.
template <class ASGTensor, class BTensor, class CSGTensor, class TiledMMA>
CUTE_DEVICE void gemm_STS_ktile(
    ASGTensor const& tCrA,  // (M,K) one K tile
    BTensor const& B,       // (N,K)
    CSGTensor& tCrC,        // (M,N)
    int wg_n,               // n tile id
    int k_tile,             // k tile id
    TiledMMA const& mma) {
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  const int local_id = item.get_local_linear_id() % cute::size(mma);

  Tensor cB = make_identity_tensor(B.shape());
  auto wg_tile = mma.tile_mnk();
  Tensor gB = local_tile(
      cB, select<1, 2>(wg_tile), make_coord(wg_n, _));  // (BLK_N,BLK_K,k)

  auto copy_b = get_block_2d_copy_B<void>(mma, B);
  auto thr_mma = mma.get_slice(local_id);
  auto thr_copy_b = copy_b.get_slice(local_id);

  auto tCrB = thr_mma.partition_sg_fragment_B(gB(_, _, 0));
  auto tBrB = thr_copy_b.partition_sg_fragment_D(gB(_, _, 0));
  Tensor tBgB = thr_copy_b.partition_S(gB);

  copy(copy_b, tBgB(_, _, _, k_tile), tBrB);
  reorder(tBrB, tCrB);
  cute::gemm(mma, tCrA, tCrB, tCrC);
}

// The load half of `gemm_STS_ktile`. The fragment is consumed later by
// `gemm_B_frag`, so a chunk can issue all of its loads up front.
template <class BTensor, class TiledMMA>
CUTE_DEVICE auto
load_B_ktile(BTensor const& B, int wg_n, int k_tile, TiledMMA const& mma) {
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  const int local_id = item.get_local_linear_id() % cute::size(mma);

  Tensor cB = make_identity_tensor(B.shape());
  auto wg_tile = mma.tile_mnk();
  Tensor gB = local_tile(cB, select<1, 2>(wg_tile), make_coord(wg_n, _));

  auto copy_b = get_block_2d_copy_B<void>(mma, B);
  auto thr_copy_b = copy_b.get_slice(local_id);
  auto tBrB = thr_copy_b.partition_sg_fragment_D(gB(_, _, 0));
  Tensor tBgB = thr_copy_b.partition_S(gB);
  copy(copy_b, tBgB(_, _, _, k_tile), tBrB);
  return tBrB;
}

// The compute half of `gemm_STS_ktile`.
template <
    class ASGTensor,
    class BTensor,
    class BFrag,
    class CSGTensor,
    class TiledMMA>
CUTE_DEVICE void gemm_B_frag(
    ASGTensor const& tCrA,
    BTensor const& B,
    BFrag const& tBrB,
    CSGTensor& tCrC,
    TiledMMA const& mma) {
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  const int local_id = item.get_local_linear_id() % cute::size(mma);

  Tensor cB = make_identity_tensor(B.shape());
  auto wg_tile = mma.tile_mnk();
  Tensor gB = local_tile(cB, select<1, 2>(wg_tile), make_coord(0, _));
  auto thr_mma = mma.get_slice(local_id);
  auto tCrB = thr_mma.partition_sg_fragment_B(gB(_, _, 0));
  reorder(tBrB, tCrB);
  cute::gemm(mma, tCrA, tCrB, tCrC);
}

// `gemm_B_frag` with C held as native DPAS vectors, one per 8-row atom, so a
// loop-carried accumulator is updated in place.
template <
    typename Op,
    int Atoms,
    class ASGTensor,
    class BTensor,
    class BFrag,
    class TiledMMA>
CUTE_DEVICE void gemm_B_frag_vec(
    ASGTensor const& tCrA,
    BTensor const& B,
    BFrag const& tBrB,
    typename Op::CVector (&c)[Atoms],
    TiledMMA const& mma) {
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  const int local_id = item.get_local_linear_id() % cute::size(mma);

  Tensor cB = make_identity_tensor(B.shape());
  auto wg_tile = mma.tile_mnk();
  Tensor gB = local_tile(cB, select<1, 2>(wg_tile), make_coord(0, _));
  auto thr_mma = mma.get_slice(local_id);
  auto tCrB = thr_mma.partition_sg_fragment_B(gB(_, _, 0));
  reorder(tBrB, tCrB);
  const auto& b = recast<typename Op::BVector>(tCrB(_, 0, 0))(0);
  CUTE_UNROLL
  for (int h = 0; h < Atoms; ++h) {
    Op::fma(c[h], recast<typename Op::AVector>(tCrA(_, h, 0))(0), b, c[h]);
  }
}

// Makes `v` look redefined once `dep` is available, so IGC schedules nothing
// that reads `v` before `dep`.
template <class V, class D>
CUTE_DEVICE void order_after(V& v, const D& dep) {
#ifdef __SYCL_DEVICE_ONLY__
  asm volatile("" : "+rw"(v) : "rw"(dep));
#else
  (void)v, (void)dep;
#endif
}

// c[i] *= s for an 8-row SIMD16 float accumulator. Plain C++ becomes a
// vector multiply by a splat, which IGC lowers with 7 dead row copies.
template <class V>
CUTE_DEVICE void scale_c8(V& c, float s) {
#ifdef __SYCL_DEVICE_ONLY__
  static_assert(sizeof(V) == 8 * sizeof(float));
  asm("mul (M1, 16) %0(0,0)<1> %0(0,0)<1;1,0> %1(0,0)<1;1,0>\n"
      "mul (M1, 16) %0(1,0)<1> %0(1,0)<1;1,0> %1(0,0)<1;1,0>\n"
      "mul (M1, 16) %0(2,0)<1> %0(2,0)<1;1,0> %1(0,0)<1;1,0>\n"
      "mul (M1, 16) %0(3,0)<1> %0(3,0)<1;1,0> %1(0,0)<1;1,0>\n"
      "mul (M1, 16) %0(4,0)<1> %0(4,0)<1;1,0> %1(0,0)<1;1,0>\n"
      "mul (M1, 16) %0(5,0)<1> %0(5,0)<1;1,0> %1(0,0)<1;1,0>\n"
      "mul (M1, 16) %0(6,0)<1> %0(6,0)<1;1,0> %1(0,0)<1;1,0>\n"
      "mul (M1, 16) %0(7,0)<1> %0(7,0)<1;1,0> %1(0,0)<1;1,0>"
      : "+rw"(c)
      : "rw"(s));
#else
  for (int i = 0; i < 8; ++i) c[i] *= s;
#endif
}

// Cache prefetch of the B tile `gemm_STS_ktile(.., B, .., wg_n, k_tile, ..)`
// will read.
template <class BTensor, class TiledMMA>
CUTE_DEVICE void
prefetch_B_ktile(BTensor const& B, int wg_n, int k_tile, TiledMMA const& mma) {
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  const int local_id = item.get_local_linear_id() % cute::size(mma);

  Tensor cB = make_identity_tensor(B.shape());
  auto wg_tile = mma.tile_mnk();
  Tensor gB = local_tile(cB, select<1, 2>(wg_tile), make_coord(wg_n, _));

  auto copy_b = get_block_2d_copy_B<void>(mma, B);
  auto prefetch_b = make_block_2d_prefetch(copy_b);
  auto thr_prefetch_b = prefetch_b.get_slice(local_id);
  auto pBgB = thr_prefetch_b.partition_S(gB);
  prefetch(prefetch_b, pBgB(_, _, _, k_tile));
}

// Workspace views of one (head, tile). Every tile is fully written by K1'
// (tail rows are zero), so the views are always 16 rows tall.
template <typename T>
CUTE_DEVICE auto tile_rows_tensor(T* plane, int64_t tile) {
  // (N = 16 tokens, K = 128 channels), channel-contiguous.
  return make_tensor(
      make_gmem_ptr(plane + tile * kChunk * kHeadDim),
      make_layout(make_shape(kChunk, kHeadDim), make_stride(kHeadDim, _1{})));
}

template <typename T>
CUTE_DEVICE auto tile_rows_tensor_T(T* plane, int64_t tile) {
  // (N = 128 channels, K = 16 tokens) view of the same row-major tile.
  return make_tensor(
      make_gmem_ptr(plane + tile * kChunk * kHeadDim),
      make_layout(make_shape(kHeadDim, kChunk), make_stride(_1{}, kHeadDim)));
}

template <typename T>
CUTE_DEVICE auto tile_im_tensor(T* plane, int64_t tile) {
  // (N = 16 rows, K = 32): k tile 0 is INV', k tile 1 is M.
  return make_tensor(
      make_gmem_ptr(plane + tile * kChunk * kImWidth),
      make_layout(make_shape(kChunk, kImWidth), make_stride(kImWidth, _1{})));
}

// ---------------------------------------------------------------------------
// Tile prefix: one sub-group, lane L sums a contiguous block of sequences.
// Mirrors FlashKDA `_flash_kda_build_tile_prefix` (fwd_kernel1.cuh).
// ---------------------------------------------------------------------------
CUTE_DEVICE void
flashkda_tile_prefix_kernel(int* prefix, const int* query_start_loc, int n) {
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  auto sg = item.get_sub_group();
  const int lane = static_cast<int>(sg.get_local_linear_id());

  const int per_lane = (n + kSubGroupSize - 1) / kSubGroupSize;
  const int begin = sycl::min(n, lane * per_lane);
  const int end = sycl::min(n, begin + per_lane);

  int local = 0;
  for (int s = begin; s < end; ++s) {
    local += tiles_of(query_start_loc[s + 1] - query_start_loc[s]);
  }
  int offset = sycl::exclusive_scan_over_group(sg, local, sycl::plus<int>());
  for (int s = begin; s < end; ++s) {
    prefix[s] = offset;
    offset += tiles_of(query_start_loc[s + 1] - query_start_loc[s]);
  }
  // The last lane's block always ends at `n`.
  if (lane == kSubGroupSize - 1) {
    prefix[n] = offset;
  }
}

// ---------------------------------------------------------------------------
// Sub-group block I/O. Element e of lane L is ptr[16 * e + L], so a 128-channel
// row is one message and lane L owns channels {16 e + L}. Global pointers must
// be 16-byte aligned for stores (4 bytes for loads), SLM pointers 16 bytes.
// ---------------------------------------------------------------------------
#ifdef __SYCL_DEVICE_ONLY__
template <typename E, int N>
using DevVec = E __attribute__((ext_vector_type(N)));
#else
template <typename E, int N>
struct DevVec {
  E data[N];
  E& operator[](int i) { return data[i]; }
  const E& operator[](int i) const { return data[i]; }
};
#endif
using U16x8 = DevVec<uint16_t, 8>;
using U32x4 = DevVec<uint32_t, 4>;
using U32x8 = DevVec<uint32_t, 8>;

template <typename E>
CUTE_DEVICE auto as_global(E* ptr) {
  return sycl::ext::oneapi::experimental::static_address_cast<
             sycl::access::address_space::global_space>(ptr)
      .get_decorated();
}

CUTE_DEVICE U16x8 sg_load_u16x8(const uint16_t* ptr) {
#ifdef __SYCL_DEVICE_ONLY__
  return __spirv_SubgroupBlockReadINTEL<U16x8>(as_global(ptr));
#else
  (void)ptr;
  return U16x8{};
#endif
}

CUTE_DEVICE U32x8 sg_load_u32x8(const uint32_t* ptr) {
#ifdef __SYCL_DEVICE_ONLY__
  return __spirv_SubgroupBlockReadINTEL<U32x8>(as_global(ptr));
#else
  (void)ptr;
  return U32x8{};
#endif
}

CUTE_DEVICE void sg_store_u16x8(uint16_t* ptr, const U16x8& value) {
#ifdef __SYCL_DEVICE_ONLY__
  __spirv_SubgroupBlockWriteINTEL(as_global(ptr), value);
#else
  (void)ptr;
  (void)value;
#endif
}

// Workspace stores: L1 uncached, L3 write-back (K2 reads them from L3).
// The address must be a plain "rw" operand; with "rw.u" IGC can place it
// at a sub-register offset that the transposed send ignores.
CUTE_DEVICE void ws_store_u16x8(uint16_t* ptr, const U16x8& value) {
#ifdef __SYCL_DEVICE_ONLY__
  asm volatile("lsc_store.ugm.uc.wb (M1_NM, 1) flat[%0]:a64 %1:d64x32t"
               :
               : "rw"(reinterpret_cast<uint64_t>(ptr)), "rw"(value));
#else
  (void)ptr, (void)value;
#endif
}
CUTE_DEVICE void ws_store_u32x8(uint32_t* ptr, const U32x8& value) {
#ifdef __SYCL_DEVICE_ONLY__
  asm volatile("lsc_store.ugm.uc.wb (M1_NM, 1) flat[%0]:a64 %1:d64x64t"
               :
               : "rw"(reinterpret_cast<uint64_t>(ptr)), "rw"(value));
#else
  (void)ptr, (void)value;
#endif
}

CUTE_DEVICE void sg_store_u32x8(uint32_t* ptr, const U32x8& value) {
#ifdef __SYCL_DEVICE_ONLY__
  __spirv_SubgroupBlockWriteINTEL(as_global(ptr), value);
#else
  (void)ptr;
  (void)value;
#endif
}

// to DRAM so it does not displace the hot workspace planes (Kt/Qt/Kr/IM)
// and inputs in L2. Same block-write shape as sg_store_*, different policy:
// .uc.uc.uc = L1/L2/L3 all uncached (the three-segment form used by
// SYCL-TLA's XeStoreCachePolicy::kUC_UC_UC).
CUTE_DEVICE void state_store_u16x8(uint16_t* ptr, const U16x8& value) {
#ifdef __SYCL_DEVICE_ONLY__
  asm volatile("lsc_store.ugm.uc.uc.uc (M1_NM, 1) flat[%0]:a64 %1:d64x32t"
               :
               : "rw"(reinterpret_cast<uint64_t>(ptr)), "rw"(value));
#else
  (void)ptr, (void)value;
#endif
}

CUTE_DEVICE void state_store_u32x8(uint32_t* ptr, const U32x8& value) {
#ifdef __SYCL_DEVICE_ONLY__
  asm volatile("lsc_store.ugm.uc.uc.uc (M1_NM, 1) flat[%0]:a64 %1:d64x64t"
               :
               : "rw"(reinterpret_cast<uint64_t>(ptr)), "rw"(value));
#else
  (void)ptr, (void)value;
#endif
}

template <typename E>
CUTE_DEVICE auto as_local(E* ptr) {
  return sycl::ext::oneapi::experimental::static_address_cast<
             sycl::access::address_space::local_space>(ptr)
      .get_decorated();
}

template <class Vec>
CUTE_DEVICE void slm_store_vec(uint16_t* ptr, const Vec& value) {
#ifdef __SYCL_DEVICE_ONLY__
  __spirv_SubgroupBlockWriteINTEL(as_local(ptr), value);
#else
  (void)ptr, (void)value;
#endif
}

CUTE_DEVICE void slm_store_u16(uint16_t* ptr, uint16_t value) {
#ifdef __SYCL_DEVICE_ONLY__
  __spirv_SubgroupBlockWriteINTEL(as_local(ptr), value);
#else
  (void)ptr, (void)value;
#endif
}

template <class Vec>
CUTE_DEVICE Vec slm_load_vec(const uint32_t* ptr) {
#ifdef __SYCL_DEVICE_ONLY__
  return __spirv_SubgroupBlockReadINTEL<Vec>(as_local(ptr));
#else
  (void)ptr;
  return Vec{};
#endif
}

CUTE_DEVICE void slm_store_u16x8(uint16_t* ptr, const U16x8& value) {
#ifdef __SYCL_DEVICE_ONLY__
  __spirv_SubgroupBlockWriteINTEL(
      sycl::ext::oneapi::experimental::static_address_cast<
          sycl::access::address_space::local_space>(ptr)
          .get_decorated(),
      value);
#else
  (void)ptr;
  (void)value;
#endif
}

// Inverse of slm_store_u16x8: lane L reads ptr[16e + L] for e = 0..7.
// Same block-read semantics as the write, so a round trip is exact.
CUTE_DEVICE U16x8 slm_load_u16x8(const uint16_t* ptr) {
#ifdef __SYCL_DEVICE_ONLY__
  return __spirv_SubgroupBlockReadINTEL<U16x8>(as_local(ptr));
#else
  (void)ptr;
  return U16x8{};
#endif
}

CUTE_DEVICE uint16_t slm_load_u16(const uint16_t* ptr) {
  return *ptr;
}

CUTE_DEVICE float bf16_bits_to_float(uint16_t bits) {
  return static_cast<float>(
      sycl::bit_cast<sycl::ext::oneapi::bfloat16>(bits));
}

CUTE_DEVICE uint16_t float_to_bf16_bits(float x) {
  return cutlass::bfloat16_t(x).raw();
}

// S[kb][i] -> rows v0 .. v0 + R - 1 of a [V, K] state (key 16 * kb + lane).
template <int R, class StateT, class CVec>
CUTE_DEVICE void store_state_rows(StateT* const dst_state, int v0,
                                  const CVec (&S)[kKeyBlocks]) {
  CUTE_UNROLL
  for (int i = 0; i < R; ++i) {
    StateT* const row = dst_state + static_cast<int64_t>(v0 + i) * kHeadDim;
    if constexpr (std::is_same_v<StateT, float>) {
      U32x8 bits;
      CUTE_UNROLL
      for (int kb = 0; kb < kKeyBlocks; ++kb) {
        bits[kb] = sycl::bit_cast<uint32_t>(S[kb][i]);
      }
      state_store_u32x8(reinterpret_cast<uint32_t*>(row), bits);
    } else {
      U16x8 bits;
      CUTE_UNROLL
      for (int kb = 0; kb < kKeyBlocks; ++kb) {
        bits[kb] = float_to_bf16_bits(S[kb][i]);
      }
      state_store_u16x8(reinterpret_cast<uint16_t*>(row), bits);
    }
  }
}

// Element `i` of a DPAS A operand from raw bf16 bits (the host pass only
// needs this to compile).
template <class AVector>
CUTE_DEVICE void set_a_element(AVector& a, int i, uint16_t bits) {
#ifdef __SYCL_DEVICE_ONLY__
  a[i] = bits;
#else
  a[i] = cutlass::bfloat16_t::bitcast(bits);
#endif
}

// Block-2D address payload. Widths and pitches are in bytes; `x` is in
// elements of the message's data size.
CUTE_DEVICE int* block2d_payload(
    const void* base,
    int width_bytes,
    int height,
    int pitch_bytes,
    int x,
    int block_w,
    int block_h,
    int blocks) {
#ifdef __SYCL_DEVICE_ONLY__
  return __builtin_IB_subgroup_createBlock2DAddressPayload(
      reinterpret_cast<long>(base),
      width_bytes - 1,
      height - 1,
      pitch_bytes - 1,
      x,
      0,
      block_w,
      block_h,
      blocks);
#else
  (void)base, (void)width_bytes, (void)height, (void)pitch_bytes, (void)x;
  (void)block_w, (void)block_h, (void)blocks;
  return nullptr;
#endif
}

CUTE_DEVICE void block2d_set_base(int* payload, const void* base) {
#ifdef __SYCL_DEVICE_ONLY__
  __builtin_IB_subgroup_setBlock2DAddressPayloadBase(
      payload, reinterpret_cast<long>(base));
#else
  (void)payload, (void)base;
#endif
}

CUTE_DEVICE void block2d_set_y(int* payload, int y) {
#ifdef __SYCL_DEVICE_ONLY__
  __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(payload, y);
#else
  (void)payload, (void)y;
#endif
}

CUTE_DEVICE void block2d_set_x(int* payload, int x) {
#ifdef __SYCL_DEVICE_ONLY__
  __builtin_IB_subgroup_setBlock2DAddressPayloadBlockX(payload, x);
#else
  (void)payload, (void)x;
#endif
}

// SLM row pitch of K_hat in bf16 elements: 272 bytes keeps the 16 per-lane
// row reads of a B fragment on distinct banks.
static constexpr int kKhPitch = kHeadDim + 8;
static constexpr int kConvW = 4;

static constexpr int kK1SlmFloats = static_cast<int>(static_cast<size_t>(kChunk * kKhPitch * 2) / sizeof(float));

// ---------------------------------------------------------------------------
// K1': one sub-group per (tile, head). Lane L owns channels {16 e + L}.
// Mirrors FlashKDA fwd_kernel1.cuh:175-585.
//
// Every row is read and written with one block message. The DPAS A operands
// (lane = channel, element = row) of Kt and Qt are assembled in registers as
// the rows are produced, and K_hat goes to SLM once: lane n reads its own
// 16-channel row segment, which is exactly the VNNI B fragment of K_hat^T.
//
// LoadAhead rows have their q/k/g loads issued before any of them is used,
// and LoadAhead > 1 also issues all gate loads of the pre-pass up front; see
// use_k1_load_ahead.
// ---------------------------------------------------------------------------
// Per-head constants of the K1' tile body.
struct K1Ctx {
  float gate_scale;
  float gate_lb2;
  float q_scale;
  int64_t token_stride;
  int64_t head_off;
  int num_heads;
  int head_id;
  float gate_off[kLaneChannels];
  const uint16_t* q_in;
  const uint16_t* k_in;
  const uint16_t* g_in;
  uint16_t* kh_slm;
};

template <typename T, typename StateT>
CUTE_DEVICE K1Ctx
make_k1_ctx(const FlashKdaParams<T, StateT>& p, int head_id, uint16_t* kh_slm) {
  K1Ctx c;
  c.num_heads = p.num_heads;
  c.head_id = head_id;
  // Bounded sigmoid gate in the log2 domain (the host guarantees
  // lower_bound < 0):
  //   g2 = lb * log2(e) / (1 + 2^(-exp(A_log) * log2(e) * (x + b))).
  c.gate_scale = -sycl::native::exp(p.a_log[head_id]) * kLog2e;
  c.gate_lb2 = p.lower_bound * kLog2e;
  c.q_scale = sycl::native::rsqrt(static_cast<float>(kHeadDim));
  c.token_stride = static_cast<int64_t>(p.num_heads) * kHeadDim;
  c.head_off = static_cast<int64_t>(head_id) * kHeadDim;
  const U32x8 bias =
      sg_load_u32x8(reinterpret_cast<const uint32_t*>(p.dt_bias + c.head_off));
  CUTE_UNROLL
  for (int e = 0; e < kLaneChannels; ++e) {
    c.gate_off[e] = c.gate_scale * sycl::bit_cast<float>(bias[e]);
  }
  c.q_in = reinterpret_cast<const uint16_t*>(p.q);
  c.k_in = reinterpret_cast<const uint16_t*>(p.k);
  c.g_in = reinterpret_cast<const uint16_t*>(p.raw_gate);
  c.kh_slm = kh_slm;
  return c;
}

CUTE_DEVICE int* block2d_payload(
    const void* base,
    int width_bytes,
    int height,
    int pitch_bytes,
    int x,
    int block_w,
    int block_h,
    int blocks);
// One K1' tile: rows [t0, t0 + valid) of one head into workspace tile
// `ws_tile`. `bar` orders the K_hat SLM rows of this sub-group.
template <
    typename T,
    typename StateT,
    int LoadAhead,
    bool UseSlmKtQt,
    bool FusedConv,
    class Bar>
CUTE_DEVICE void k1_tile(
    const FlashKdaParams<T, StateT>& p,
    const K1Ctx& ctx,
    int t0,
    int valid,
    int64_t ws_tile,
    Bar&& bar,
    uint16_t* ktqt_slm = nullptr,
    int seq = -1,
    const FlashKdaConv<T>* conv = nullptr) {
  using Op = XE_DPAS_TT<8, float, T>;
  using AVec = typename Op::AVector;
  using CVec = typename Op::CVector;
  constexpr int V = kLaneChannels;
  constexpr int kAtomRows = 8;
  constexpr int kAtoms = kChunk / kAtomRows;
  auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
  const int lane = static_cast<int>(sg.get_local_linear_id());
  const int num_heads = ctx.num_heads;
  const int head_id = ctx.head_id;
  const float gate_scale = ctx.gate_scale;
  const float gate_lb2 = ctx.gate_lb2;
  const float q_scale = ctx.q_scale;
  const int64_t token_stride = ctx.token_stride;
  const int64_t head_off = ctx.head_off;
  const auto& gate_off = ctx.gate_off;
  const uint16_t* const q_in = ctx.q_in;
  const uint16_t* const k_in = ctx.k_in;
  const uint16_t* const g_in = ctx.g_in;
  uint16_t* const kh_slm = ctx.kh_slm;

  uint16_t* const qt_tile =
      reinterpret_cast<uint16_t*>(p.Qt + ws_tile * kChunk * kHeadDim);
  uint16_t* const kt_tile =
      reinterpret_cast<uint16_t*>(p.Kt + ws_tile * kChunk * kHeadDim);
  uint16_t* const kr_tile =
      reinterpret_cast<uint16_t*>(p.Kr + ws_tile * kChunk * kHeadDim);

  // beta for row `lane`. Row r's value is broadcast from lane r below.
  float beta_lane = 0.0f;
  if (lane < valid) {
    // The conv path reads row-strided beta (a slice of the projection).
    const int64_t bi =
        static_cast<int64_t>(t0 + sycl::min(lane, valid - 1)) *
            (FusedConv ? conv->beta_stride : num_heads) +
        head_id;
    // Only the fused conv path takes bf16 logits.
    const float raw = FusedConv && conv->beta_bf16
        ? sycl::bit_cast<float>(
              static_cast<uint32_t>(
                  reinterpret_cast<const uint16_t*>(p.raw_beta)[bi])
              << 16)
        : p.raw_beta[bi];
    beta_lane = kda_gate::kda_factor_sigmoid(raw);
  }

  // --- One pass: L2 norms, gate, cumsum G and the decayed operands.
  // Tail rows re-read row valid - 1 (so they never touch padding, which may
  // be uninitialized) and are zeroed through their scalar factors, so
  // every tail row and column of Qt/Kt/Kh/Kr/INV'/M is exactly zero and G
  // stops at the last valid row: cum == Gamma after the loop.
  // Gate step of row `r` in the log2 domain; zero for tail rows.
  auto gate_step = [&](float gv, int e, float row_lb2) {
    return row_lb2 * sycl::native::recip(
                         1.0f + sycl::native::exp2(
                                    sycl::fma(gate_scale, gv, gate_off[e])));
  };
  // Host-decided: prefetch the 16 gate rows into L2 before the main loop
  // only when the producer's cold-miss latency is exposed to the consumer.
  // The host sets p.gate_prefetch_enable from fused_parts, token_stride,
  // avg_tiles and state type; see flash_kda_xe3.cpp. The kernel only
  // refines the row count with the per-tile `valid` (the host does not
  // know the last tile's valid).
  if (p.gate_prefetch_enable) {
    const int g_prefetch_rows = sycl::min(kChunk, valid);
    if (g_prefetch_rows > 0) {
      int* const g_pf_pl = block2d_payload(
          g_in + static_cast<int64_t>(t0) * token_stride + head_off,
          kHeadDim * static_cast<int>(sizeof(uint16_t)),
          g_prefetch_rows,
          static_cast<int>(token_stride * sizeof(uint16_t)),
          0, 16, 16, 1);
      XE_PREFETCH_2D<32, 16, 16>::copy(g_pf_pl);
    }
  }

  float cum[V];
  CUTE_UNROLL
  for (int e = 0; e < V; ++e) {
    cum[e] = 0.0f;
  }
  AVec qt_a[kAtoms][kKeyBlocks];
  AVec kt_a[kAtoms][kKeyBlocks];
  constexpr int kLoadAhead = LoadAhead;
  // Fused conv pre-pass: convolve the tile's q/k rows into an SLM stash
  // (k at row r, q at row kChunk + r) so the main loop below keeps the
  // register footprint of the plain path. The fused paths stash in place
  // in their Kt/Qt ring slot, whose row r is only overwritten after it is
  // read; K1' gets 2 * kChunk extra rows after `kh_slm`. The kConvW - 1
  // rows before t0 come from this sequence, or at its start from the conv
  // state (zero without history).
  uint16_t* const conv_stash =
      ktqt_slm != nullptr ? ktqt_slm : kh_slm + kChunk * kKhPitch;
  if constexpr (FusedConv) {
    const FlashKdaConv<T>& cv = *conv;
    // Like the standalone causal_conv1d: each 2D block message loads the
    // halo'd window (rows t0 - 3 .. t0 + 16) of 32 channels, lane L holding
    // channels 32c + L and 32c + 16 + L. The surface spans this sequence
    // only, so rows before it and past its end read as zero; at the start of
    // a sequence with history the kConvW - 1 halo rows come from the state.
    constexpr int kWinRows = kChunk + 4;
    constexpr int kPairs = kHeadDim / 32;
    using LoadWin = XE_LOAD_2D<16, kWinRows, 32, 16>;
    using U16x2 = DevVec<uint16_t, 2>;
    U16x8 cw_q[kConvW];
    U16x8 cw_k[kConvW];
    const uint16_t* const w = reinterpret_cast<const uint16_t*>(cv.w);
    CUTE_UNROLL
    for (int i = 0; i < kConvW; ++i) {
      cw_q[i] = sg_load_u16x8(w + i * cv.w_stride + cv.wq_off + head_off);
      cw_k[i] = sg_load_u16x8(w + i * cv.w_stride + cv.wk_off + head_off);
    }
    const int bos = p.query_start_loc[seq];
    const int seq_len = p.query_start_loc[seq + 1] - bos;
    const bool halo_state = t0 - (kConvW - 1) < bos &&
        (cv.has_init != nullptr && cv.has_init[seq]);
    const uint16_t* const st =
        reinterpret_cast<const uint16_t*>(cv.state) +
        static_cast<int64_t>(p.state_indices[seq]) * cv.slot_stride +
        head_off + sg.get_local_linear_id();
    const int pitch = static_cast<int>(cv.x_stride * sizeof(T));
    const int y0 = t0 - bos - (kConvW - 1);
    auto win_payload = [&](const uint16_t* in) {
      const auto addr = reinterpret_cast<uintptr_t>(
          in + static_cast<int64_t>(bos) * cv.x_stride + head_off);
      const int mis = static_cast<int>(addr & 63);
      int* const pl = block2d_payload(
          reinterpret_cast<const void*>(addr - mis),
          (kHeadDim * static_cast<int>(sizeof(T)) + mis + 3) & ~3,
          seq_len,
          pitch,
          mis / 2,
          16,
          kWinRows,
          2);
      block2d_set_y(pl, y0);
      return pl;
    };
    int* const q_pl = win_payload(q_in);
    int* const k_pl = win_payload(k_in);
    const int x0q = (reinterpret_cast<uintptr_t>(
                         q_in + static_cast<int64_t>(bos) * cv.x_stride +
                         head_off) &
                     63) / 2;
    const int x0k = (reinterpret_cast<uintptr_t>(
                         k_in + static_cast<int64_t>(bos) * cv.x_stride +
                         head_off) &
                     63) / 2;
    auto conv_pair = [&](uint16_t (&x)[2 * kWinRows],
                         const U16x8 (&cw)[kConvW],
                         int c,
                         int64_t wo,
                         uint16_t* dst) {
      if (halo_state) {
        CUTE_UNROLL
        for (int i = 0; i < kConvW - 1; ++i) {
          const int row = t0 - (kConvW - 1) + i;
          if (row < bos) {
            const uint16_t* const s =
                st + static_cast<int64_t>(row - bos + kConvW - 1) *
                         cv.tap_stride +
                wo + 32 * c;
            x[i] = s[0];
            x[kWinRows + i] = s[16];
          }
        }
      }
      CUTE_UNROLL
      for (int r = 0; r < kChunk; ++r) {
        U16x2 out;
        CUTE_UNROLL
        for (int b = 0; b < 2; ++b) {
          float acc = 0.0f;
          CUTE_UNROLL
          for (int i = 0; i < kConvW; ++i) {
            acc += bf16_bits_to_float(x[b * kWinRows + r + i]) *
                bf16_bits_to_float(cw[i][2 * c + b]);
          }
          out[b] = float_to_bf16_bits(acc / (1.0f + sycl::native::exp(-acc)));
        }
        slm_store_vec(dst + r * kKhPitch + 32 * c, out);
      }
    };
    CUTE_UNROLL
    for (int c = 0; c < kPairs; ++c) {
      uint16_t qx[2 * kWinRows];
      uint16_t kx[2 * kWinRows];
      block2d_set_x(q_pl, x0q + 32 * c);
      block2d_set_x(k_pl, x0k + 32 * c);
      LoadWin::copy(q_pl, qx);
      LoadWin::copy(k_pl, kx);
      conv_pair(qx, cw_q, c, cv.wq_off, conv_stash + kChunk * kKhPitch);
      conv_pair(kx, cw_k, c, cv.wk_off, conv_stash);
    }
    // The stash rows are stored per lane and read back as block rows.
    bar();
  }
  CUTE_UNROLL
  for (int r0 = 0; r0 < kChunk; r0 += kLoadAhead) {
    U16x8 q_rows[kLoadAhead];
    U16x8 k_rows[kLoadAhead];
    U16x8 g_rows[kLoadAhead];
    CUTE_UNROLL
    for (int j = 0; j < kLoadAhead; ++j) {
      const int row = sycl::min(r0 + j, valid - 1);
      const int64_t in_off =
          static_cast<int64_t>(t0 + row) * token_stride + head_off;
      if constexpr (FusedConv) {
        q_rows[j] = slm_load_u16x8(conv_stash + (kChunk + row) * kKhPitch);
        k_rows[j] = slm_load_u16x8(conv_stash + row * kKhPitch);
      } else {
        q_rows[j] = sg_load_u16x8(q_in + in_off);
        k_rows[j] = sg_load_u16x8(k_in + in_off);
      }
      g_rows[j] = sg_load_u16x8(g_in + in_off);
    }
    CUTE_UNROLL
    for (int j = 0; j < kLoadAhead; ++j) {
      const int r = r0 + j;
      const bool row_valid = r < valid;
      const U16x8& q_row = q_rows[j];
      const U16x8& k_row = k_rows[j];
      const U16x8& g_row = g_rows[j];

      float qv[V];
      float kv[V];
      float q_sum = 0.0f;
      float k_sum = 0.0f;
      CUTE_UNROLL
      for (int e = 0; e < V; ++e) {
        qv[e] = bf16_bits_to_float(q_row[e]);
        kv[e] = bf16_bits_to_float(k_row[e]);
        q_sum += qv[e] * qv[e];
        k_sum += kv[e] * kv[e];
      }
      sycl::vec<float, 2> qk{q_sum, k_sum};
      qk = sycl::reduce_over_group(sg, qk, sycl::plus<>());
      const float q_inv = row_valid
          ? sycl::native::rsqrt(qk[0] + kL2NormEps) * q_scale
          : 0.0f;
      const float k_inv =
          row_valid ? sycl::native::rsqrt(qk[1] + kL2NormEps) : 0.0f;
      const float row_lb2 = row_valid ? gate_lb2 : 0.0f;

      U16x8 qt_row;
      U16x8 kt_row;
      U16x8 kh_row;
      CUTE_UNROLL
      for (int e = 0; e < V; ++e) {
        cum[e] += gate_step(bf16_bits_to_float(g_row[e]), e, row_lb2);
        const float decay = sycl::native::exp2(cum[e]);
        const float inv_decay = sycl::native::exp2(-cum[e]);
        const float kn = kv[e] * k_inv;
        const float kh = kn * inv_decay;
        qt_row[e] = float_to_bf16_bits(qv[e] * q_inv * decay);
        kt_row[e] = float_to_bf16_bits(kn * decay);
        kh_row[e] = float_to_bf16_bits(kh);
      }
      // Fused (persistent): write only SLM in loop.
      // Non-fused: write Kh directly to Global (no consumer contention).
      if constexpr (UseSlmKtQt) {
        slm_store_u16x8(ktqt_slm + static_cast<int64_t>(r * kKhPitch), kt_row);
        slm_store_u16x8(ktqt_slm + static_cast<int64_t>((kChunk + r) * kKhPitch), qt_row);
      } else {
        ws_store_u16x8(kr_tile + static_cast<int64_t>(r * kHeadDim), kh_row);
        ws_store_u16x8(qt_tile + static_cast<int64_t>(r * kHeadDim), qt_row);
        ws_store_u16x8(kt_tile + static_cast<int64_t>(r * kHeadDim), kt_row);
      }
      slm_store_u16x8(kh_slm + static_cast<int64_t>(r * kKhPitch), kh_row);
      CUTE_UNROLL
      for (int kb = 0; kb < kKeyBlocks; ++kb) {
        set_a_element(qt_a[r / kAtomRows][kb], r % kAtomRows, qt_row[kb]);
        set_a_element(kt_a[r / kAtomRows][kb], r % kAtomRows, kt_row[kb]);
      }
    }
  }

  // Compute final gamma (gm) from the last row's cumulative value.
  float gm[V];
  U32x8 gm_bits;
  CUTE_UNROLL
  for (int e = 0; e < V; ++e) {
    gm[e] = sycl::native::exp2(cum[e]);
    gm_bits[e] = sycl::bit_cast<uint32_t>(gm[e]);
  }
  ws_store_u32x8(
      reinterpret_cast<uint32_t*>(p.Gm + ws_tile * kHeadDim), gm_bits);

  // The K_hat rows are read back by other lanes.
  bar();

  // Fused (persistent): flush Kh from SLM to Global after gm is written.
  // Consumer is busy with the current window, so this write overlaps with
  // its computation and does not contend for LSC bandwidth.
  if constexpr (UseSlmKtQt) {
    for (int r = 0; r < kChunk; ++r) {
      U16x8 kh_row = slm_load_u16x8(kh_slm + static_cast<int64_t>(r * kKhPitch));
      ws_store_u16x8(kr_tile + static_cast<int64_t>(r * kHeadDim), kh_row);
    }
  }

  // --- Intra-chunk products: C1 = Kt Kh^T, C2 = Qt Kh^T. One B fragment
  // per key block serves both.
  CVec c1[kAtoms];
  CVec c2[kAtoms];
  const uint16_t* const kh_lane = kh_slm + static_cast<int64_t>(lane * kKhPitch);
  CUTE_UNROLL
  for (int kb = 0; kb < kKeyBlocks; ++kb) {
    const U32x4 b_lo = *reinterpret_cast<const U32x4*>(kh_lane + static_cast<int64_t>(kb * kChunk));
    const U32x4 b_hi =
        *reinterpret_cast<const U32x4*>(kh_lane + static_cast<int64_t>(kb * kChunk) + 8);
    U32x8 b;
    CUTE_UNROLL
    for (int j = 0; j < 4; ++j) {
      b[j] = b_lo[j];
      b[j + 4] = b_hi[j];
    }
    CUTE_UNROLL
    for (int a = 0; a < kAtoms; ++a) {
      if (kb == 0) {
        Op::fma(c1[a], kt_a[a][kb], b);
        Op::fma(c2[a], qt_a[a][kb], b);
      } else {
        Op::fma(c1[a], kt_a[a][kb], b, c1[a]);
        Op::fma(c2[a], qt_a[a][kb], b, c2[a]);
      }
    }
  }

  // Accumulator element i of atom a is row 8a + i, column `lane`. L keeps
  // i > j (scaled by the row's beta), M keeps i >= j
  // (fwd_kernel1.cuh:481-506).
  float a_col[kChunk];
  float m_col[kChunk];
  CUTE_UNROLL
  for (int i = 0; i < kChunk; ++i) {
    const float beta_row = sycl::group_broadcast(sg, beta_lane, i);
    a_col[i] = i > lane ? c1[i / kAtomRows][i % kAtomRows] * beta_row : 0.0f;
    m_col[i] = i >= lane ? c2[i / kAtomRows][i % kAtomRows] : 0.0f;
  }

  // Column `lane` of (I + L)^-1 by fp32 forward substitution:
  // x[r] = delta(r, lane) - sum_{e < r} L[r][e] x[e], with L[r][e] held by
  // lane e as a_col[r].
  float x[kChunk];
  CUTE_UNROLL
  for (int r = 0; r < kChunk; ++r) {
    float acc = r == lane ? 1.0f : 0.0f;
    CUTE_UNROLL
    for (int e = 0; e < r; ++e) {
      acc -= sycl::group_broadcast(sg, a_col[r], e) * x[e];
    }
    x[r] = acc;
  }

  // INV' = INV * Diag(beta): column `lane` scaled by that row's beta, which
  // also zeroes every tail column. One block store covers four IM rows:
  // element 2m is INV' row 4j + m and element 2m + 1 is M row 4j + m.
  uint16_t* const im_tile =
      reinterpret_cast<uint16_t*>(p.IM + ws_tile * kChunk * kImWidth);
  CUTE_UNROLL
  for (int j = 0; j < kChunk / 4; ++j) {
    U16x8 im_rows;
    CUTE_UNROLL
    for (int m = 0; m < 4; ++m) {
      im_rows[2 * m] = float_to_bf16_bits(x[4 * j + m] * beta_lane);
      im_rows[2 * m + 1] = float_to_bf16_bits(m_col[4 * j + m]);
    }
    ws_store_u16x8(im_tile + static_cast<int64_t>(4 * j * kImWidth), im_rows);
  }
}

template <typename T, typename StateT, int LoadAhead, bool FusedConv>
CUTE_DEVICE void flashkda_k1_kernel(
    float* slm_acc,
    const FlashKdaParams<T, StateT> p,
    const FlashKdaConv<T> conv) {
  static_assert(
      std::is_same_v<T, cutlass::bfloat16_t>, "K1' handles bf16 activations");
  using Op = XE_DPAS_TT<8, float, T>;
  using AVec = typename Op::AVector;
  using CVec = typename Op::CVector;
  constexpr int V = kLaneChannels;
  constexpr int kAtomRows = 8;
  constexpr int kAtoms = kChunk / kAtomRows;
  static_assert(V == kKeyBlocks, "lane element e is key block e");
  static_assert(kChunk % LoadAhead == 0, "LoadAhead divides the tile");
  constexpr int kGateBatch = LoadAhead > 1 ? kChunk : 1;

  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  auto sg = item.get_sub_group();
  const int lane = static_cast<int>(sg.get_local_linear_id());

  const int num_heads = p.num_heads;
  const int head_id = item.get_group(1) % num_heads;
  const int tile_range = item.get_group_range(1) / num_heads;

  uint16_t* const kh_slm = reinterpret_cast<uint16_t*>(slm_acc);

  const K1Ctx ctx = make_k1_ctx(p, head_id, kh_slm);
  const int64_t token_stride = ctx.token_stride;
  const int64_t head_off = ctx.head_off;

  const int batch_size = p.batch_size;
  const int num_tiles = sycl::min(p.prefix[batch_size], p.tile_end);

  // The output is allocated uninitialized: the first pass zeroes the rows
  // past the last sequence.
  if (p.tile_begin == 0) {
    for (int row = p.query_start_loc[batch_size] +
                   item.get_group(1) / num_heads;
         row < p.num_tokens;
         row += tile_range) {
      sg_store_u16x8(
          reinterpret_cast<uint16_t*>(
              p.core_attn_out + static_cast<int64_t>(row) * token_stride +
              head_off),
          U16x8{});
    }
  }

  for (int tile = p.tile_begin + item.get_group(1) / num_heads;
       tile < num_tiles;
       tile += tile_range) {
    // Largest s in [0, N) with prefix[s] <= tile (fwd_kernel1.cuh:175-179).
    // Because tile < prefix[N], that sequence is non-empty and owns the tile.
    int lo = 0;
    int hi = batch_size - 1;
    while (lo < hi) {
      const int mid = (lo + hi + 1) >> 1;
      if (p.prefix[mid] <= tile) {
        lo = mid;
      } else {
        hi = mid - 1;
      }
    }
    const int seq = lo;
    const int bos = p.query_start_loc[seq];
    const int seq_len = p.query_start_loc[seq + 1] - bos;
    const int local_tile = tile - p.prefix[seq];
    const int t0 = bos + local_tile * kChunk;
    const int valid = sycl::min(kChunk, seq_len - local_tile * kChunk);
    // K2' never reads a pad-slot sequence's tiles. The output is allocated
    // uninitialized, so zero this tile's rows here instead. `tile` is uniform
    // over this single-sub-group work-group, so skipping its barriers is safe.
    if (!slot_valid(p, p.state_indices[seq])) {
      uint16_t* const out_tile = reinterpret_cast<uint16_t*>(
          p.core_attn_out + static_cast<int64_t>(t0) * token_stride +
          head_off);
      for (int r = 0; r < valid; ++r) {
        sg_store_u16x8(out_tile + r * token_stride, U16x8{});
      }
      continue;
    }

    const int64_t ws_tile =
        static_cast<int64_t>(tile - p.tile_begin) * num_heads + head_id;
    k1_tile<T, StateT, LoadAhead, false, FusedConv>(
        p, ctx, t0, valid, ws_tile,
        [&] { sycl::group_barrier(item.get_group()); },
        nullptr, seq, &conv);

    // `kh_slm` is rewritten by the next tile of this work-group.
    sycl::group_barrier(item.get_group());
  }
}

// ---------------------------------------------------------------------------
// K2': one work-group per (sequence, head); sub-group g owns value rows
// [16 * VB * g, 16 * VB * (g + 1)). Mirrors FlashKDA fwd_kernel2.cuh:288-839.
// ---------------------------------------------------------------------------
template <typename T, typename StateT, int VB, int KrMode, bool Ckpt = false>
CUTE_DEVICE void flashkda_k2_kernel(const FlashKdaParams<T, StateT> p) {
  constexpr int kAtomRows = 8;
  constexpr int kAtoms = kChunk / kAtomRows;
  using Op = XE_DPAS_TT<kAtomRows, float, T>;
  using AVec = typename Op::AVector;
  using CVec = typename Op::CVector;
  // With Kr loaded after step 1, S is kept as native DPAS C vectors that
  // step 5 updates in place, and the decay is ordered after step 3. Otherwise
  // IGC copies all of S every chunk, and with a bf16 state cache it also
  // hoists the decay above step 1, which made K2' about 1.13x slower than
  // with an fp32 cache (CRI, 2026-09). With Kr loaded at chunk start the
  // scalar form is up to 5% faster.
  constexpr bool vec_state = KrMode == kKrAfterStep1;
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  auto sg = item.get_sub_group();
  const int lane = static_cast<int>(sg.get_local_linear_id());
  const int sg_id = static_cast<int>(sg.get_group_linear_id());

  const int num_heads = p.num_heads;
  const int head_id = item.get_group(1) % num_heads;
  const int seq = item.get_group(1) / num_heads;
  if (seq >= p.batch_size) {
    return;
  }
  auto ckpt = checkpoint_cursor<Ckpt>(p, seq, 0);
  const int slot = p.state_indices[seq];
  const int bos = p.query_start_loc[seq];
  const int seq_len = p.query_start_loc[seq + 1] - bos;
  if (!slot_valid(p, slot) || seq_len <= 0) {
    return;
  }
  const bool initial_state =
      p.has_initial_state == nullptr || p.has_initial_state[seq];
  const int tile0 = p.prefix[seq];
  const int n_tiles = p.prefix[seq + 1] - tile0;
  // Workspace index of (tile0 + lt, head) is ws_tile0 + lt * num_heads.
  const int64_t ws_tile0 = static_cast<int64_t>(tile0) * num_heads + head_id;
  const int64_t token_stride = static_cast<int64_t>(num_heads) * kHeadDim;
  const int64_t head_off = static_cast<int64_t>(head_id) * kHeadDim;

  MMA16<T> mma{};
  auto thr_mma = mma.get_slice(lane);
  auto wg_tile = mma.tile_mnk();
  Tensor cT = make_identity_tensor(make_shape(kChunk, kChunk));
  Tensor gA = local_tile(cT, select<0, 2>(wg_tile), make_coord(0, _));
  Tensor gC = local_tile(cT, wg_tile, make_coord(0, 0, 0), Step<_1, _1, X>{});

  auto tA = thr_mma.partition_sg_fragment_A(gA(_, _, 0));
  auto tC = thr_mma.partition_sg_fragment_C(gC);
  auto tX = thr_mma.partition_sg_fragment_C(gC);
  auto tY = thr_mma.partition_sg_fragment_C(gC);

  // State slot: base = slot * stride(0), then [head][value][key].
  StateT* const state_ptr = p.recurrent_state +
                            static_cast<int64_t>(slot) * p.state_stride_0 +
                            static_cast<int64_t>(head_id) * kHeadDim * kHeadDim;
  auto S_tensor = make_tensor(
      make_gmem_ptr(state_ptr),
      make_layout(make_shape(kHeadDim, kHeadDim), make_stride(kHeadDim, _1{})));
  Tensor cS = make_identity_tensor(S_tensor.shape());

  // S[vb][kb][i] (or SV[vb][kb][i / 8][i % 8]): value row
  // 16 * (VB * sg_id + vb) + i, key 16 * kb + lane.
  float S[VB][kKeyBlocks][kChunk];
  CVec SV[VB][kKeyBlocks][kAtoms];
  auto s_to_tC = [&](int vb, int kb) {
    if constexpr (vec_state) {
      CUTE_UNROLL
      for (int h = 0; h < kAtoms; ++h) {
        recast<CVec>(tC(_, h, 0))(0) = SV[vb][kb][h];
      }
    } else {
      CUTE_UNROLL
      for (int i = 0; i < kChunk; ++i) {
        tC(i) = S[vb][kb][i];
      }
    }
  };
  auto tC_to_s = [&](int vb, int kb) {
    if constexpr (vec_state) {
      CUTE_UNROLL
      for (int h = 0; h < kAtoms; ++h) {
        SV[vb][kb][h] = recast<CVec>(tC(_, h, 0))(0);
      }
    } else {
      CUTE_UNROLL
      for (int i = 0; i < kChunk; ++i) {
        S[vb][kb][i] = tC(i);
      }
    }
  };
  auto store_S = [&](StateT* dst) {
    auto D_tensor = make_tensor(make_gmem_ptr(dst), S_tensor.layout());
    auto copy_S_d = get_block_2d_copy_D<void>(mma, D_tensor);
    auto thr_copy_S_d = copy_S_d.get_slice(lane);
    CUTE_UNROLL
    for (int vb = 0; vb < VB; ++vb) {
      CUTE_UNROLL
      for (int kb = 0; kb < kKeyBlocks; ++kb) {
        Tensor gS_C = local_tile(
            cS, wg_tile, make_coord(VB * sg_id + vb, kb, 0), Step<_1, _1, X>{});
        auto tCrS_d = thr_copy_S_d.partition_sg_fragment_S(gS_C);
        auto tCgS_d = thr_copy_S_d.partition_D(gS_C);
        s_to_tC(vb, kb);
        reorder(tC, tCrS_d);
        copy(copy_S_d, tCrS_d, tCgS_d);
      }
    }
  };
  if (initial_state) {
    auto copy_S_c = get_block_2d_copy_C<void>(mma, S_tensor);
    auto thr_copy_S_c = copy_S_c.get_slice(lane);
    CUTE_UNROLL
    for (int vb = 0; vb < VB; ++vb) {
      CUTE_UNROLL
      for (int kb = 0; kb < kKeyBlocks; ++kb) {
        Tensor gS_C = local_tile(
            cS, wg_tile, make_coord(VB * sg_id + vb, kb, 0), Step<_1, _1, X>{});
        auto tCgS_c = thr_copy_S_c.partition_S(gS_C);
        auto tCrS_c = thr_copy_S_c.partition_sg_fragment_D(gS_C);
        copy(copy_S_c, tCgS_c, tCrS_c);
        reorder(tCrS_c, tC);
        tC_to_s(vb, kb);
      }
    }
  } else {
    CUTE_UNROLL
    for (int vb = 0; vb < VB; ++vb) {
      CUTE_UNROLL
      for (int kb = 0; kb < kKeyBlocks; ++kb) {
        clear(tC);
        tC_to_s(vb, kb);
      }
    }
  }

  // The sub-groups of a work-group read the same per-tile operands, so each
  // prefetches a disjoint share of them.
  constexpr int sub_groups = K2Shape<VB>::sub_groups;
  auto prefetch_tile = [&](int lt) {
    const int64_t ws_tile = ws_tile0 + static_cast<int64_t>(lt) * num_heads;
    for (int kb = sg_id; kb < kKeyBlocks; kb += sub_groups) {
      prefetch_B_ktile(tile_rows_tensor(p.Kt, ws_tile), 0, kb, mma);
      prefetch_B_ktile(tile_rows_tensor(p.Qt, ws_tile), 0, kb, mma);
      prefetch_B_ktile(tile_rows_tensor_T(p.Kr, ws_tile), kb, 0, mma);
    }
    if (sg_id == 0) {
      prefetch_B_ktile(tile_im_tensor(p.IM, ws_tile), 0, 0, mma);
      prefetch_B_ktile(tile_im_tensor(p.IM, ws_tile), 0, 1, mma);
    }
  };
  for (int lt = 0; lt < sycl::min(kK2PrefetchDistance, n_tiles); ++lt) {
    prefetch_tile(lt);
  }

  for (int lt = 0; lt < n_tiles; ++lt) {
    if (lt + kK2PrefetchDistance < n_tiles) {
      prefetch_tile(lt + kK2PrefetchDistance);
    }
    const int64_t ws_tile = ws_tile0 + static_cast<int64_t>(lt) * num_heads;
    const int t0 = bos + lt * kChunk;
    const int valid = sycl::min(kChunk, seq_len - lt * kChunk);

    auto kt_tensor = tile_rows_tensor(p.Kt, ws_tile);
    auto qt_tensor = tile_rows_tensor(p.Qt, ws_tile);
    auto kr_tensor_T = tile_rows_tensor_T(p.Kr, ws_tile);
    auto im_tensor = tile_im_tensor(p.IM, ws_tile);

    // The B operands of this chunk, issued before their first use.
    constexpr bool preload_kr = KrMode != kKrAtUse;
    using KtFrag = decltype(load_B_ktile(kt_tensor, 0, 0, mma));
    using KrFrag = decltype(load_B_ktile(kr_tensor_T, 0, 0, mma));
    using ImFrag = decltype(load_B_ktile(im_tensor, 0, 0, mma));
    KtFrag kt_f[kKeyBlocks];
    KtFrag qt_f[kKeyBlocks];
    ImFrag im_f[2];
    KrFrag kr_f[preload_kr ? kKeyBlocks : 1];
    CUTE_UNROLL
    for (int kb = 0; kb < kKeyBlocks; ++kb) {
      kt_f[kb] = load_B_ktile(kt_tensor, 0, kb, mma);
      qt_f[kb] = load_B_ktile(qt_tensor, 0, kb, mma);
    }
    im_f[0] = load_B_ktile(im_tensor, 0, 0, mma);
    im_f[1] = load_B_ktile(im_tensor, 0, 1, mma);
    if constexpr (KrMode == kKrAtChunkStart) {
      CUTE_UNROLL
      for (int kb = 0; kb < kKeyBlocks; ++kb) {
        kr_f[kb] = load_B_ktile(kr_tensor_T, kb, 0, mma);
      }
    }

    // 2^Gamma for key 16 * kb + lane.
    float gm[kKeyBlocks];
    const float* const gm_tile = p.Gm + ws_tile * kHeadDim;
    CUTE_UNROLL
    for (int kb = 0; kb < kKeyBlocks; ++kb) {
      gm[kb] = gm_tile[kb * kChunk + lane];
    }

    CUTE_UNROLL
    for (int vb = 0; vb < VB; ++vb) {
      const int v0 = (VB * sg_id + vb) * kChunk;

      // Token `t0 + lane`, values [v0, v0 + 16). Lanes past the end of the
      // sequence reread the last valid row (so the load needs no branch) and
      // then use 0; they are never written.
      float vv[kChunk];
      {
        const int row = sycl::min(lane, valid - 1);
        pack_to_float<T, kChunk>(
            load_pack<T, kChunk>(
                p.v + static_cast<int64_t>(t0 + row) * token_stride + head_off +
                v0),
            vv);
        CUTE_UNROLL
        for (int i = 0; i < kChunk; ++i) {
          vv[i] = lane < valid ? vv[i] : 0.0f;
        }
      }

      // Step 1: X^T = S Kt^T, Y^T = S Qt^T, one 16-key block at a time.
      clear(tX);
      clear(tY);
      CUTE_UNROLL
      for (int kb = 0; kb < kKeyBlocks; ++kb) {
        if constexpr (vec_state) {
          CUTE_UNROLL
          for (int h = 0; h < kAtoms; ++h) {
            AVec a;
            CUTE_UNROLL
            for (int i = 0; i < kAtomRows; ++i) {
              set_a_element(a, i, float_to_bf16_bits(SV[vb][kb][h][i]));
            }
            recast<AVec>(tA(_, h, 0))(0) = a;
          }
        } else {
          s_to_tC(vb, kb);
          reorder(tC, tA);
        }
        gemm_B_frag(tA, kt_tensor, kt_f[kb], tX, mma);
        gemm_B_frag(tA, qt_tensor, qt_f[kb], tY, mma);
      }

      if constexpr (KrMode == kKrAfterStep1) {
        CUTE_UNROLL
        for (int kb = 0; kb < kKeyBlocks; ++kb) {
          kr_f[kb] = load_B_ktile(kr_tensor_T, kb, 0, mma);
        }
      }

      // Step 2: D^T = V^T - X^T. beta is already folded into INV'.
      CUTE_UNROLL
      for (int i = 0; i < kChunk; ++i) {
        tC(i) = vv[i] - tX(i);
      }
      reorder(tC, tA);

      // Step 3: U^T = D^T INV'^T.
      clear(tX);
      gemm_B_frag(tA, im_tensor, im_f[0], tX, mma);
      reorder(tX, tA);
      if constexpr (vec_state) {
        CUTE_UNROLL
        for (int kb = 0; kb < kKeyBlocks; ++kb) {
          order_after(gm[kb], tX(0));
        }
      }

      // Step 4: O^T = Y^T + U^T M^T, stored for valid tokens only so a tail
      // chunk never overwrites the next sequence.
      gemm_B_frag(tA, im_tensor, im_f[1], tY, mma);

      // Step 5: S = S + U^T Kh, then S *= gm (Kh-direct: kr_f holds Kh).
      // Kh-direct: combines S and U^T Kh before scaling by gm, enabling
      // overlapping execution between DPAS and XVE vector scaling.
      CUTE_UNROLL
      for (int kb = 0; kb < kKeyBlocks; ++kb) {
        if constexpr (vec_state) {
          gemm_B_frag_vec<Op>(tA, kr_tensor_T, kr_f[kb], SV[vb][kb], mma);
          CUTE_UNROLL
          for (int h = 0; h < kAtoms; ++h) {
            CUTE_UNROLL
            for (int i = 0; i < kAtomRows; ++i) {
              SV[vb][kb][h][i] *= gm[kb];
            }
          }
        } else {
          CUTE_UNROLL
          for (int i = 0; i < kChunk; ++i) {
            tC(i) = S[vb][kb][i];
          }
          if constexpr (preload_kr) {
            gemm_B_frag(tA, kr_tensor_T, kr_f[kb], tC, mma);
          } else {
            gemm_STS_ktile(tA, kr_tensor_T, tC, kb, 0, mma);
          }
          CUTE_UNROLL
          for (int i = 0; i < kChunk; ++i) {
            S[vb][kb][i] = tC(i) * gm[kb];
          }
        }
      }

      // O is stored after step 5, off the S update's critical path.
      if (lane < valid) {
        float ov[kChunk];
        CUTE_UNROLL
        for (int i = 0; i < kChunk; ++i) {
          ov[i] = tY(i);
        }
        store_from_float<T, kChunk>(
            p.core_attn_out + static_cast<int64_t>(t0 + lane) * token_stride +
                head_off + v0,
            ov);
      }
    }
    if constexpr (Ckpt) {
      if (lt == ckpt.tile) {
        StateT* const dst = ckpt.dst(p, head_id);
        if (valid == kChunk && dst != nullptr) {
          store_S(dst);
        }
        ckpt.advance(p);
      }
    }
  }

  // Final state, in place.
  store_S(state_ptr);
}

// ---------------------------------------------------------------------------
// K2' with 8-row value slices (R8x). Same recurrence as `flashkda_k2_kernel`,
// but a sub-group owns 8 value rows, so every product is one M = 8 DPAS and a
// chunk's dependent DPAS chain is half as long. The 16 row blocks of a head
// are spread over `Parts` work-groups.
//
// The workspace operands go straight from wide block-2D loads into raw DPAS:
// per chunk a sub-group issues 4 transposed loads each for Kt and Qt, 4 VNNI
// loads for Kr (two key blocks per load, DPAS picks its block by byte
// offset), 1 transposed load for INV' | M and 1 load for 2^Gamma, about half
// the messages of a cute-partitioned copy. The operands of chunk c + 1 are
// loaded into the registers of chunk c as soon as those die (Kt/Qt after
// step 1, INV'|M after step 4, Kr and 2^Gamma after step 5); V is loaded two
// chunks ahead as a transposed block (one token per lane, so each value row
// widens with a single move and tokens past the sequence read as zero), and
// the chunk loop is unrolled twice so the two V buffers keep fixed registers
// instead of being rotated with moves. Step 1
// accumulates even and odd key blocks separately to halve its DPAS chain.
// ---------------------------------------------------------------------------
static constexpr int kSliceRows8 = 8;

template <int Parts>
struct K2R8Shape {
  static_assert(
      Parts == 1 || Parts == 2 || Parts == 4, "1, 2 or 4 work-groups per head");
  static constexpr int sub_groups = kHeadDim / kSliceRows8 / Parts;
  static constexpr int work_group_size = sub_groups * kSubGroupSize;
};

// Work-groups per head for the 8-row K2'.
static constexpr int kK2R8Parts = 2;
// Up to this many (sequence, head) pairs, a head's 16 row blocks are spread
// over four work-groups instead, so the few heads use more Xe-cores (CRI:
// TP8 / TP4 single sequences 2-6% faster; with more heads it is neutral).
static constexpr int64_t kK2R8QuarterMaxHeads = 16;

// A single-pass call uses R8x unless N * H exceeds this *and* the sequences
// are long (segmented calls always use it, see `flash_kda_launch`). Past
// three R8x work-groups per Xe-core (cores x 3 / 2 parts), the two
// work-groups of a head stop sharing the workspace through the device cache
// and K2' reads it about 1.6x from memory; that only costs more than the
// shorter DPAS chain saves when every work-group runs many chunks.
static constexpr int64_t kK2R8MaxHeadsLongSeq = 48;
// Average tiles per sequence from which a sequence counts as long (4k tokens).
static constexpr int64_t kK2R8LongSeqTiles = 256;

using U32x16 = DevVec<uint32_t, 16>;

template <int... Is, class F>
CUTE_DEVICE void static_for_impl(std::integer_sequence<int, Is...>, F&& f) {
  (f(std::integral_constant<int, Is>{}), ...);
}
template <int N, class F>
CUTE_DEVICE void static_for(F&& f) {
  static_for_impl(std::make_integer_sequence<int, N>{}, f);
}


template <class AVec, class CVec>
CUTE_DEVICE AVec c_to_a_bf16(const CVec& c) {
  AVec a;
  CUTE_UNROLL
  for (int i = 0; i < kSliceRows8; ++i) {
    set_a_element(a, i, float_to_bf16_bits(c[i]));
  }
  return a;
}

// Fused (Parts == 1): one work-group per (sequence, head) with
// kFusedProducers extra sub-groups that run K1' into a ring of kFusedRing
// workspace tiles private to the work-group, one window of kFusedWindow
// tiles ahead of the 16 recurrence sub-groups. One work-group barrier per
// window (at the start of the consumers' last chunk of the window, whose
// next-tile preload needs the next window) publishes it and retires the
// ring slots of the previous window.
static constexpr int kFusedWindow = 16;
static constexpr int kFusedRing = 2 * kFusedWindow;
// Dedicated K1' (prepare) sub-groups per fused work-group, after the 16
// recurrence sub-groups (FlashInfer-style producer/consumer split).
static constexpr int kFusedProducers = 16;
// Fused: keep Kt and Qt of the ring in SLM instead of the global workspace.
static constexpr bool kFusedSlmKtQt = true;
static_assert(kFusedWindow % kFusedProducers == 0);

template <typename T, typename StateT, int Parts, bool Fused = false,
          bool Ckpt = false>
CUTE_DEVICE void flashkda_k2_r8x_kernel(
    const FlashKdaParams<T, StateT> p, uint16_t* kh_slm_base = nullptr) {
  using Op = XE_DPAS_TT<8, float, T>;
  using AVec = typename Op::AVector;
  using CVec = typename Op::CVector;
  using LoadT = XE_LOAD_2D_TRANSPOSE<32, kChunk, 16>;
  using LoadKr = XE_LOAD_2D_VNNI<16, kChunk, 32, 16>;
  using LoadGm = XE_LOAD_2D<32, kKeyBlocks, 16>;
  using LoadV = XE_LOAD_2D_TRANSPOSE<32, kChunk, kSliceRows8 / 2>;
  using Prefetch = XE_PREFETCH_2D<32, 32, 16>;
  constexpr int R = kSliceRows8;
  constexpr int sub_groups = K2R8Shape<Parts>::sub_groups;
  // Wide loads per 16 x 128 workspace tile.
  constexpr int kWide = kKeyBlocks / 2;
  constexpr int kRowBytes = kHeadDim * static_cast<int>(sizeof(T));
  constexpr int64_t kTileElems = static_cast<int64_t>(kChunk * kHeadDim);
  constexpr int64_t kImElems = static_cast<int64_t>(kChunk * kImWidth);

  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  auto sg = item.get_sub_group();
  const int lane = static_cast<int>(sg.get_local_linear_id());
  const int sg_id = static_cast<int>(sg.get_group_linear_id());

  const int num_heads = p.num_heads;
  const int group = static_cast<int>(item.get_group(1));
  const int part = group % Parts;
  const int head_id = (group / Parts) % num_heads;
  const int seq = group / Parts / num_heads;
  if (seq >= p.batch_size) {
    return;
  }
  const int64_t token_stride = static_cast<int64_t>(num_heads) * kHeadDim;
  const int64_t head_off = static_cast<int64_t>(head_id) * kHeadDim;
  const int v0 = (part * sub_groups + sg_id) * R;
  if constexpr (Fused) {
    // The output is allocated uninitialized: zero the rows past the last
    // sequence and the rows of pad-slot sequences.
    if (part == 0 && sg_id == 0) {
      for (int row = p.query_start_loc[p.batch_size] + seq;
           row < p.num_tokens;
           row += p.batch_size) {
        sg_store_u16x8(
            reinterpret_cast<uint16_t*>(
                p.core_attn_out + static_cast<int64_t>(row) * token_stride +
                head_off),
            U16x8{});
      }
    }
    if (!slot_valid(p, p.state_indices[seq])) {
      if (sg_id >= sub_groups) {
        return;
      }
      const int b = p.query_start_loc[seq];
      const int e = p.query_start_loc[seq + 1];
      float zeros[R] = {};
      for (int t = b + lane; t < e; t += kSubGroupSize) {
        store_from_float<T, R>(
            p.core_attn_out + static_cast<int64_t>(t) * token_stride +
                head_off + v0,
            zeros);
      }
      return;
    }
  }
  const int slot = p.state_indices[seq];
  // This launch runs the sequence's tiles [tile_lo, tile_hi). An earlier
  // segment has already folded the tiles before tile_lo into the cached
  // state, so the launch resumes from it.
  const int seq_tile0 = p.prefix[seq];
  const int tile_lo = sycl::max(seq_tile0, p.tile_begin);
  const int tile_hi = sycl::min(p.prefix[seq + 1], p.tile_end);
  if (!slot_valid(p, slot) || tile_lo >= tile_hi) {
    return;
  }
  const int resumed_tiles = tile_lo - seq_tile0;
  auto ckpt = checkpoint_cursor<Ckpt>(p, seq, resumed_tiles);
  const int bos = p.query_start_loc[seq] + resumed_tiles * kChunk;
  // Tokens from bos to the end of the sequence.
  const int seq_len = p.query_start_loc[seq + 1] - bos;
  const bool initial_state = resumed_tiles > 0 ||
                             p.has_initial_state == nullptr ||
                             p.has_initial_state[seq];
  const int n_tiles = tile_hi - tile_lo;
  const int64_t ws_tile0 = Fused
      ? static_cast<int64_t>(group) * kFusedRing
      : static_cast<int64_t>(tile_lo - p.tile_begin) * num_heads + head_id;

  // Fused: Kt and Qt of the ring tiles live in SLM after the K_hat slots.
  uint16_t* const ktqt_ring =
      kh_slm_base + static_cast<int64_t>(kFusedProducers * kChunk * kKhPitch);
  if constexpr (Fused) {
    // Producers: window 0 first, then window w + 1 while the consumers run
    // window w; one work-group barrier per window (matching the consumers').
    if (sg_id >= sub_groups) {
      const int pid = sg_id - sub_groups;
      const K1Ctx ctx =
          make_k1_ctx(p, head_id, kh_slm_base + static_cast<int64_t>(pid * kChunk * kKhPitch));
      const int n_windows = (n_tiles + kFusedWindow - 1) / kFusedWindow;
      for (int w = 0; w < n_windows; ++w) {
        for (int i = pid; i < kFusedWindow; i += kFusedProducers) {
          const int lt = w * kFusedWindow + i;
          if (lt < n_tiles) {
            k1_tile<T, StateT, 4, kFusedSlmKtQt, false>(
                p,
                ctx,
                bos + lt * kChunk,
                sycl::min(kChunk, seq_len - lt * kChunk),
                ws_tile0 + lt % kFusedRing,
                [&] { sycl::group_barrier(sg); },
                kFusedSlmKtQt
                    ? ktqt_ring + static_cast<int64_t>((lt % kFusedRing) * 2 * kChunk * kKhPitch)
                    : nullptr);
            // Producer prefetches V to break L2 partition camping.
            // 16 producers, 4 in X (0,16,32,48) and 4 in Y (0,1,2,3).
            // Block width 16 (64B cache line) ensures max throughput.
            // Y offset via block2d_set_y so hardware clamps at seq_len.
            if (lt + kK2PrefetchDistance < n_tiles) {
              const int pf_lt = lt + kK2PrefetchDistance;
              const int64_t pf_stride = static_cast<int64_t>(p.num_heads) * kHeadDim;
              int* const v_pf_pl = block2d_payload(
                  p.v + static_cast<int64_t>(bos) * pf_stride + head_off,
                  kHeadDim * sizeof(T),
                  seq_len,
                  static_cast<int>(pf_stride * sizeof(T)),
                  16 * (pid % 4),
                  16,
                  2 * kChunk,
                  1);
              block2d_set_y(v_pf_pl, pf_lt * kChunk + (pid / 4));
              XE_PREFETCH_2D<32, 2 * kChunk, 16>::copy(v_pf_pl);
            }
          }
        }
        sycl::group_barrier(item.get_group());
      }
      return;
    }
  }
  // S[kb][i]: value row v0 + i, key 16 * kb + lane.
  StateT* const state_ptr = p.recurrent_state +
                            static_cast<int64_t>(slot) * p.state_stride_0 +
                            static_cast<int64_t>(head_id) * kHeadDim * kHeadDim;
  CVec S[kKeyBlocks];
  CUTE_UNROLL
  for (int i = 0; i < R; ++i) {
    StateT* const row = state_ptr + static_cast<int64_t>(v0 + i) * kHeadDim;
    if (!initial_state) {
      CUTE_UNROLL
      for (int kb = 0; kb < kKeyBlocks; ++kb) {
        S[kb][i] = 0.0f;
      }
    } else if constexpr (std::is_same_v<StateT, float>) {
      const U32x8 bits = sg_load_u32x8(reinterpret_cast<const uint32_t*>(row));
      CUTE_UNROLL
      for (int kb = 0; kb < kKeyBlocks; ++kb) {
        S[kb][i] = sycl::bit_cast<float>(bits[kb]);
      }
    } else {
      const U16x8 bits = sg_load_u16x8(reinterpret_cast<const uint16_t*>(row));
      CUTE_UNROLL
      for (int kb = 0; kb < kKeyBlocks; ++kb) {
        S[kb][i] = bf16_bits_to_float(bits[kb]);
      }
    }
  }

  auto ws_of = [&](int lt) -> int64_t {
    if constexpr (Fused) {
      return ws_tile0 + lt % kFusedRing;
    } else {
      return ws_tile0 + static_cast<int64_t>(lt) * num_heads;
    }
  };
  auto store_S = [&](StateT* const dst_state) {
    store_state_rows<R>(dst_state, v0, S);
  };
  auto clamp_tile = [&](int lt) { return sycl::min(lt, n_tiles - 1); };

  // One payload per message; only the base moves from chunk to chunk.
  int* kt_pl[kWide];
  int* qt_pl[kWide];
  int* kr_pl[kWide];
  CUTE_UNROLL
  for (int m = 0; m < kWide; ++m) {
    kt_pl[m] = block2d_payload(
        p.Kt, kRowBytes, kChunk, kRowBytes, 16 * m, 16, kChunk, 1);
    qt_pl[m] = block2d_payload(
        p.Qt, kRowBytes, kChunk, kRowBytes, 16 * m, 16, kChunk, 1);
    kr_pl[m] = block2d_payload(
        p.Kr, kRowBytes, kChunk, kRowBytes, 32 * m, 16, kChunk, 2);
  }
  int* const im_pl = block2d_payload(
      p.IM, kImWidth * 2, kChunk, kImWidth * 2, 0, 16, kChunk, 1);
  int* const gm_pl = block2d_payload(p.Gm, 64, kKeyBlocks, 64, 0, 16, 8, 1);

  // A chunk is prefetched in 8 pieces: the two 2 KB halves of Kt, Qt and
  // Kr, then INV' | M, then 2^Gamma, each as a 64-byte wide surface.
  // Sub-group g prefetches pieces g, g + sub_groups, ... below 8.
  constexpr int kPfPieces = 8;
  constexpr int kPfPerSg = (kPfPieces + sub_groups - 1) / sub_groups;
  const bool prefetcher = sg_id < kPfPieces;
  const char* pf_plane[kPfPerSg];
  int64_t pf_tile_bytes[kPfPerSg];
  int* pf_pl[kPfPerSg];
  CUTE_UNROLL
  for (int j = 0; j < kPfPerSg; ++j) {
    const int piece = (sg_id + j * sub_groups) & 7;
    const char* plane = reinterpret_cast<const char*>(p.Kt);
    int64_t tile_bytes = kTileElems * sizeof(T);
    int rows = 32;
    if (piece < 2) {
      plane = reinterpret_cast<const char*>(p.Kt) + static_cast<int64_t>(piece * 2048);
    } else if (piece < 4) {
      plane = reinterpret_cast<const char*>(p.Qt) + static_cast<int64_t>((piece - 2) * 2048);
    } else if (piece < 6) {
      plane = reinterpret_cast<const char*>(p.Kr) + static_cast<int64_t>((piece - 4) * 2048);
    } else if (piece == 6) {
      plane = reinterpret_cast<const char*>(p.IM);
      tile_bytes = kImElems * sizeof(T);
      rows = kChunk;
    } else {
      plane = reinterpret_cast<const char*>(p.Gm);
      tile_bytes = kHeadDim * sizeof(float);
      rows = kKeyBlocks;
    }
    pf_plane[j] = plane;
    pf_tile_bytes[j] = tile_bytes;
    pf_pl[j] = block2d_payload(plane, 64, rows, 64, 0, 16, 32, 1);
  }
  auto prefetch_tile = [&](int lt) {
    if (!Fused && prefetcher) {
      CUTE_UNROLL
      for (int j = 0; j < kPfPerSg; ++j) {
        block2d_set_base(pf_pl[j], pf_plane[j] + ws_of(lt) * pf_tile_bytes[j]);
        Prefetch::copy(pf_pl[j]);
      }
    }
  };
  for (int lt = 0; lt < sycl::min(kK2PrefetchDistance, n_tiles); ++lt) {
    prefetch_tile(lt);
  }

  U32x16 kt_f[kWide];
  U32x16 qt_f[kWide];
  U32x16 kr_f[kWide];
  U32x16 im_f;
  U32x8 gm_bits;
  auto load_kt_qt = [&](int lt) {
    if constexpr (Fused && kFusedSlmKtQt) {
      // Lane L: dwords 16m .. 16m + 15 of row L (keys 32m .. 32m + 31).
      const uint32_t* const kt = reinterpret_cast<const uint32_t*>(
          ktqt_ring + static_cast<int64_t>((lt % kFusedRing) * 2 * kChunk * kKhPitch) +
          static_cast<int64_t>(lane * kKhPitch));
      const uint32_t* const qt = kt + kChunk * kKhPitch / 2;
      CUTE_UNROLL
      for (int m = 0; m < kWide; ++m) {
#ifdef __SYCL_DEVICE_ONLY__
        const U32x8 k_lo = *as_local(reinterpret_cast<const U32x8*>(kt + static_cast<int64_t>(16 * m)));
        const U32x8 k_hi =
            *as_local(reinterpret_cast<const U32x8*>(kt + static_cast<int64_t>(16 * m) + 8));
        const U32x8 q_lo = *as_local(reinterpret_cast<const U32x8*>(qt + static_cast<int64_t>(16 * m)));
        const U32x8 q_hi =
            *as_local(reinterpret_cast<const U32x8*>(qt + static_cast<int64_t>(16 * m) + 8));
        kt_f[m] = __builtin_shufflevector(
            k_lo, k_hi, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        qt_f[m] = __builtin_shufflevector(
            q_lo, q_hi, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
#else
        (void)kt, (void)qt;
#endif
      }
      return;
    }
    const T* const kt = p.Kt + ws_of(lt) * kTileElems;
    const T* const qt = p.Qt + ws_of(lt) * kTileElems;
    CUTE_UNROLL
    for (int m = 0; m < kWide; ++m) {
      block2d_set_base(kt_pl[m], kt);
      LoadT::copy(kt_pl[m], reinterpret_cast<uint32_t*>(&kt_f[m]));
      block2d_set_base(qt_pl[m], qt);
      LoadT::copy(qt_pl[m], reinterpret_cast<uint32_t*>(&qt_f[m]));
    }
  };
  auto load_im = [&](int lt) {
    block2d_set_base(im_pl, p.IM + ws_of(lt) * kImElems);
    LoadT::copy(im_pl, reinterpret_cast<uint32_t*>(&im_f));
  };
  auto load_kr_gm = [&](int lt) {
    const T* const kr = p.Kr + ws_of(lt) * kTileElems;
    CUTE_UNROLL
    for (int m = 0; m < kWide; ++m) {
      block2d_set_base(kr_pl[m], kr);
      LoadKr::copy(kr_pl[m], reinterpret_cast<uint32_t*>(&kr_f[m]));
    }
    block2d_set_base(gm_pl, p.Gm + ws_of(lt) * kHeadDim);
    LoadGm::copy(gm_pl, reinterpret_cast<uint32_t*>(&gm_bits));
  };
  // V of chunk lt as a transposed 16 x 4 dword block: lane L holds token
  // t0 + L, dword c the values v0 + 2c, v0 + 2c + 1. The surface ends at the
  // end of the sequence, so tokens past it read as zero. The base is aligned
  // down to 64 bytes and the remainder moved into the block's x.
  const auto v_addr = reinterpret_cast<uintptr_t>(
      p.v + static_cast<int64_t>(bos) * token_stride + head_off + v0);
  const int v_mis = static_cast<int>(v_addr & 63);
  int* const v_pl = block2d_payload(
      reinterpret_cast<const void*>(v_addr - v_mis),
      128,
      seq_len,
      static_cast<int>(token_stride * sizeof(T)),
      v_mis / 4,
      R / 2,
      kChunk,
      1);
  auto load_v = [&](int lt) {
    U32x4 bits;
    block2d_set_y(v_pl, lt * kChunk);
    LoadV::copy(v_pl, reinterpret_cast<uint32_t*>(&bits));
    return bits;
  };

  if constexpr (Fused) {
    static_assert(Parts == 1 || Parts == 2 || Parts == 4);
    sycl::group_barrier(item.get_group());
  }
  load_kt_qt(0);
  load_im(0);
  load_kr_gm(0);

  // `v_buf` holds V of chunk lt on entry and V of chunk lt + 2 on exit.
  auto chunk = [&](int lt, U32x4& v_buf) {
    if constexpr (Fused) {
      if (lt % kFusedWindow == kFusedWindow - 1 && lt + 1 < n_tiles) {
        sycl::group_barrier(item.get_group());
      }
    }
    if (lt + kK2PrefetchDistance < n_tiles) {
      prefetch_tile(lt + kK2PrefetchDistance);
    }
    const int t0 = bos + lt * kChunk;
    const int valid = sycl::min(kChunk, seq_len - lt * kChunk);
    const int lt_next = clamp_tile(lt + 1);

    // Step 1: X^T = S Kt^T, Y^T = S Qt^T, even and odd key blocks in
    // separate accumulators.
    CVec x0, x1, y0, y1;
    static_for<kKeyBlocks>([&](auto kb_c) {
      constexpr int kb = decltype(kb_c)::value;
      constexpr int off = 32 * (kb % 2);
      const AVec a = c_to_a_bf16<AVec>(S[kb]);
      CVec& x = kb % 2 == 0 ? x0 : x1;
      CVec& y = kb % 2 == 0 ? y0 : y1;
      if constexpr (kb < 2) {
        Op::template fma<off>(x, a, kt_f[kb / 2]);
        Op::template fma<off>(y, a, qt_f[kb / 2]);
      } else {
        Op::template fma<off>(x, a, kt_f[kb / 2], x);
        Op::template fma<off>(y, a, qt_f[kb / 2], y);
      }
    });
    load_kt_qt(lt_next);

    // Step 2: D^T = V^T - X^T. beta is already folded into INV'.
    CVec d;
    const U16x8 v_bits = sycl::bit_cast<U16x8>(v_buf);
    CUTE_UNROLL
    for (int i = 0; i < R; ++i) {
      d[i] = bf16_bits_to_float(v_bits[i]) - (x0[i] + x1[i]);
      y0[i] += y1[i];
    }
    v_buf = load_v(clamp_tile(lt + 2));

    // Step 3: U^T = D^T INV'^T.
    CVec u;
    Op::fma(u, c_to_a_bf16<AVec>(d), im_f);
    const AVec au = c_to_a_bf16<AVec>(u);

    // Step 4: O^T = Y^T + U^T M^T.
    Op::template fma<32>(y0, au, im_f, y0);
    load_im(lt_next);

    // Step 5: S = S + U^T Kh, then S *= gm (Kh-direct: kr_f holds Kh).
    // S' = (S + U^T Kh) * gm is equivalent to S * gm + U^T * (Kh * gm).
    static_for<kKeyBlocks>([&](auto kb_c) {
      constexpr int kb = decltype(kb_c)::value;
      Op::template fma<32 * (kb % 2)>(S[kb], au, kr_f[kb / 2], S[kb]);
      scale_c8(S[kb], sycl::bit_cast<float>(gm_bits[kb]));
    });
    load_kr_gm(lt_next);
    if constexpr (Ckpt) {
      if (resumed_tiles + lt == ckpt.tile) {
        StateT* const dst = ckpt.dst(p, head_id);
        if (valid == kChunk && dst != nullptr) {
          store_S(dst);
        }
        ckpt.advance(p);
      }
    }

    // Valid tokens only, so a tail chunk never overwrites the next sequence.
    if (lane < valid) {
      float ov[R];
      CUTE_UNROLL
      for (int i = 0; i < R; ++i) {
        ov[i] = y0[i];
      }
      store_from_float<T, R>(
          p.core_attn_out + static_cast<int64_t>(t0 + lane) * token_stride +
              head_off + v0,
          ov);
    }
  };

  U32x4 v_a = load_v(0);
  U32x4 v_b = load_v(clamp_tile(1));
  for (int lt = 0; lt < n_tiles; lt += 2) {
    chunk(lt, v_a);
    if (lt + 1 < n_tiles) {
      chunk(lt + 1, v_b);
    }
  }

  store_S(state_ptr);
}

// Persistent fused: V of chunks lt + kVPrefetchAhead and the next one is
// prefetched into L1 at every even chunk lt, ahead of the two-chunk register
// double buffer: the recurrence is latency bound and V otherwise comes from
// DRAM on the critical path. Each message is 32 rows x 64 B, so 4 sub-groups
// cover a 256 B row. An L3-only prefetch or a longer distance is slower
// (CRI, 2026-10).
static constexpr int kVPrefetchAhead = 4;
// Persistent fused: fixed cost of an item (state load / store, pipeline
// fill) in tiles, for the work split over the work-groups.
static constexpr int kFusedItemCost = 4;

// Persistent fused FlashKDA (one launch, no tile prefix). Work-group g of G
// runs a
// contiguous run of the (sequence, head) items in head-major order
// (item = head * B + sequence), split over the work-groups by cost (tiles
// plus kFusedItemCost) so varlen batches stay balanced. Its
// kFusedProducers sub-groups run K1' into a ring of kFusedRing workspace
// tiles one window of kFusedWindow tiles ahead of the 16 recurrence
// sub-groups, and keep doing so across items: window 0 of the next item is
// produced while the consumers run the last window of the current one.
// The windows of all items of a work-group form one sequence; window gw uses
// ring slots (gw & 1) * kFusedWindow + i. One work-group barrier per window
// publishes it and retires the slots of window gw - 2; the consumers take it
// at the start of the chunk whose next-tile preload needs the window (the
// last chunk of the previous window, possibly of the previous item).
// Producers and consumers skip the same tile-less items (pad slots, empty
// sequences), so their barrier counts match.
template <typename T, typename StateT, bool FusedConv, bool Ckpt = false>
CUTE_DEVICE void flashkda_fused_persistent_kernel(
    const FlashKdaParams<T, StateT> p,
    uint16_t* kh_slm_base,
    const FlashKdaConv<T> conv) {
  static_assert(kFusedSlmKtQt);
  using Op = XE_DPAS_TT<8, float, T>;
  using AVec = typename Op::AVector;
  using CVec = typename Op::CVector;
  using LoadKr = XE_LOAD_2D_VNNI<16, kChunk, 32, 16>;
  using LoadGm = XE_LOAD_2D<32, kKeyBlocks, 16>;
  using LoadIm = XE_LOAD_2D_TRANSPOSE<32, kChunk, 16>;
  using LoadV = XE_LOAD_2D_TRANSPOSE<32, kChunk, kSliceRows8 / 2>;
  constexpr int R = kSliceRows8;
  constexpr int sub_groups = K2R8Shape<1>::sub_groups;
  constexpr int kWide = kKeyBlocks / 2;
  constexpr int kRowBytes = kHeadDim * static_cast<int>(sizeof(T));
  constexpr int64_t kTileElems = static_cast<int64_t>(kChunk * kHeadDim);
  constexpr int64_t kImElems = static_cast<int64_t>(kChunk * kImWidth);
  constexpr int kSlotHalves = 2 * kChunk * kKhPitch;

  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  auto sg = item.get_sub_group();
  const int lane = static_cast<int>(sg.get_local_linear_id());
  const int sg_id = static_cast<int>(sg.get_group_linear_id());

  const int num_heads = p.num_heads;
  const int batch_size = p.batch_size;
  const int group = static_cast<int>(item.get_group(1));
  const int groups = static_cast<int>(item.get_group_range(1));
  const int64_t token_stride = static_cast<int64_t>(num_heads) * kHeadDim;
  const int64_t ws_tile0 = static_cast<int64_t>(group) * kFusedRing;
  // Kt and Qt of the ring tiles live in SLM after the K_hat slots.
  uint16_t* const ktqt_ring =
      kh_slm_base + static_cast<int64_t>(kFusedProducers * kChunk * kKhPitch);
  // Items are head-major: item = head position * batch_size + seq. With G
  // dividing H (n = H / G heads per work-group), work-group g runs the heads
  // ((k + s) mod n) G + g, k = 0 .. n - 1 (positions g n + k), so concurrent
  // work-groups read adjacent heads of the same tokens. For n > 2 the order
  // is skewed by s = g n / G, spreading the concurrent runs of G / n heads
  // over all n G-head regions of the token rows: unskewed, all work-groups
  // read region k at once, which pins the address bits above it when n is a
  // power of two (2.2-2.4x slower at H128/H256 on CRI; H160/H192 4-8%).
  // n = 2 (H64) stays unskewed: there the skew costs 1.5-2.5%.
  const int heads_per_group = num_heads % groups == 0 ? num_heads / groups : 1;
  auto head_of = [&](int it) {
    const int pos = it / batch_size;
    const int g = pos / heads_per_group;
    const int skew = heads_per_group > 2 ? g * heads_per_group / groups : 0;
    return (pos % heads_per_group + skew) % heads_per_group * groups + g;
  };
  auto item_tiles = [&](int it) {
    const int seq = it % batch_size;
    return slot_valid(p, p.state_indices[seq])
        ? tiles_of(p.query_start_loc[seq + 1] - p.query_start_loc[seq])
        : 0;
  };
  auto windows_of = [](int n_tiles) {
    return (n_tiles + kFusedWindow - 1) / kFusedWindow;
  };
  auto ring_slot = [](int gw, int i) { return (gw & 1) * kFusedWindow + i; };

  // This work-group runs the items [item_lo, item_hi): the cost-balanced
  // contiguous split of the item order over the work-groups. An item costs
  // its tiles plus kFusedItemCost, and goes to the work-group whose share
  // [g T / G, (g + 1) T / G) of the total cost T holds the item's midpoint.
  // Every head has the same cost profile C, so work-group g starts at head
  // position h = g H / G, at the sequences s with
  // 2 * prefix_s + cost_s < 2 C r / G, r = g H - h G; with H dividing G that
  // splits each head's sequences into G / H runs of about equal cost.
  int item_lo = 0, item_hi = 0;
  {
    auto seq_cost = [&](int s) -> int64_t {
      if (s >= batch_size) {
        return 0;
      }
      return kFusedItemCost +
          (slot_valid(p, p.state_indices[s])
               ? tiles_of(p.query_start_loc[s + 1] - p.query_start_loc[s])
               : 0);
    };
    int64_t total = 0;
    for (int s0 = 0; s0 < batch_size; s0 += kSubGroupSize) {
      total += sycl::reduce_over_group(sg, seq_cost(s0 + lane), sycl::plus<>());
    }
    const int64_t lo_scaled = static_cast<int64_t>(group) * num_heads;
    const int64_t hi_scaled = lo_scaled + num_heads;
    const int64_t lo_bound = 2 * total * (lo_scaled % groups);
    const int64_t hi_bound = 2 * total * (hi_scaled % groups);
    int lo_n = 0, hi_n = 0;
    int64_t base = 0;
    for (int s0 = 0; s0 < batch_size; s0 += kSubGroupSize) {
      const int64_t cost = seq_cost(s0 + lane);
      const int64_t incl =
          sycl::inclusive_scan_over_group(sg, cost, sycl::plus<>());
      const int64_t mid2 = (2 * (base + incl - cost) + cost) * groups;
      const bool real = s0 + lane < batch_size;
      lo_n += sycl::reduce_over_group(
          sg, real && mid2 < lo_bound ? 1 : 0, sycl::plus<>());
      hi_n += sycl::reduce_over_group(
          sg, real && mid2 < hi_bound ? 1 : 0, sycl::plus<>());
      base += sycl::group_broadcast(sg, incl, kSubGroupSize - 1);
    }
    item_lo = static_cast<int>(lo_scaled / groups) * batch_size + lo_n;
    item_hi = static_cast<int>(hi_scaled / groups) * batch_size + hi_n;
  }

  if (sg_id >= sub_groups) {
    const int pid = sg_id - sub_groups;
    uint16_t* const kh_slm = kh_slm_base + static_cast<int64_t>(pid * kChunk * kKhPitch);
    int gw = 0;
    for (int it = item_lo; it < item_hi; ++it) {
      const int n_tiles = item_tiles(it);
      if (n_tiles == 0) {
        continue;
      }
      const int seq = it % batch_size;
      const int bos = p.query_start_loc[seq];
      const int seq_len = p.query_start_loc[seq + 1] - bos;
      const K1Ctx ctx = make_k1_ctx(p, head_of(it), kh_slm);
      const int n_windows = windows_of(n_tiles);
      for (int w = 0; w < n_windows; ++w, ++gw) {
        for (int i = pid; i < kFusedWindow; i += kFusedProducers) {
          const int lt = w * kFusedWindow + i;
          if (lt < n_tiles) {
            const int slot = ring_slot(gw, i);
            k1_tile<T, StateT, 4, kFusedSlmKtQt, FusedConv>(
                p,
                ctx,
                bos + lt * kChunk,
                sycl::min(kChunk, seq_len - lt * kChunk),
                ws_tile0 + slot,
                [&] { sycl::group_barrier(sg); },
                ktqt_ring + static_cast<int64_t>(slot * kSlotHalves),
                seq,
                &conv);
          }
        }
        sycl::group_barrier(item.get_group());
      }
    }
    return;
  }

  const int v0 = sg_id * R;
  int* kr_pl[kWide];
  CUTE_UNROLL
  for (int m = 0; m < kWide; ++m) {
    kr_pl[m] = block2d_payload(
        p.Kr, kRowBytes, kChunk, kRowBytes, 32 * m, 16, kChunk, 2);
  }
  int* const im_pl = block2d_payload(
      p.IM, kImWidth * 2, kChunk, kImWidth * 2, 0, 16, kChunk, 1);
  int* const gm_pl = block2d_payload(p.Gm, 64, kKeyBlocks, 64, 0, 16, 8, 1);

  U32x16 kt_f[kWide];
  U32x16 qt_f[kWide];
  U32x16 kr_f[kWide];
  U32x16 im_f;
  U32x8 gm_bits;
  auto load_kt_qt = [&](int slot) {
    // Lane L: dwords 16m .. 16m + 15 of row L (keys 32m .. 32m + 31).
    const uint32_t* const kt = reinterpret_cast<const uint32_t*>(
        ktqt_ring + static_cast<int64_t>(slot * kSlotHalves) + static_cast<int64_t>(lane * kKhPitch));
    const uint32_t* const qt = kt + kChunk * kKhPitch / 2;
    CUTE_UNROLL
    for (int m = 0; m < kWide; ++m) {
#ifdef __SYCL_DEVICE_ONLY__
      const U32x8 k_lo = *as_local(reinterpret_cast<const U32x8*>(kt + static_cast<int64_t>(16 * m)));
      const U32x8 k_hi =
          *as_local(reinterpret_cast<const U32x8*>(kt + static_cast<int64_t>(16 * m) + 8));
      const U32x8 q_lo = *as_local(reinterpret_cast<const U32x8*>(qt + static_cast<int64_t>(16 * m)));
      const U32x8 q_hi =
          *as_local(reinterpret_cast<const U32x8*>(qt + static_cast<int64_t>(16 * m) + 8));
      kt_f[m] = __builtin_shufflevector(
          k_lo, k_hi, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
      qt_f[m] = __builtin_shufflevector(
          q_lo, q_hi, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
#else
      (void)kt, (void)qt;
#endif
    }
  };
  auto load_im = [&](int slot) {
    block2d_set_base(im_pl, p.IM + (ws_tile0 + slot) * kImElems);
    LoadIm::copy(im_pl, reinterpret_cast<uint32_t*>(&im_f));
  };
  auto load_kr_gm = [&](int slot) {
    const T* const kr = p.Kr + (ws_tile0 + slot) * kTileElems;
    CUTE_UNROLL
    for (int m = 0; m < kWide; ++m) {
      block2d_set_base(kr_pl[m], kr);
      LoadKr::copy(kr_pl[m], reinterpret_cast<uint32_t*>(&kr_f[m]));
    }
    block2d_set_base(gm_pl, p.Gm + (ws_tile0 + slot) * kHeadDim);
    LoadGm::copy(gm_pl, reinterpret_cast<uint32_t*>(&gm_bits));
  };

  // Global window of the current item's window 0, and whether tile 0 of the
  // next item with tiles is already loaded (by the last chunk of the
  // previous one).
  int gw = 0;
  bool primed = false;
  for (int it = item_lo; it < item_hi; ++it) {
    const int seq = it % batch_size;
    const int head_id = head_of(it);
    const int64_t head_off = static_cast<int64_t>(head_id) * kHeadDim;
    auto ckpt = checkpoint_cursor<Ckpt>(p, seq, 0);
    // The output is allocated uninitialized: zero the rows past the last
    // sequence and the rows of pad-slot sequences.
    if (sg_id == 0) {
      for (int row = p.query_start_loc[p.batch_size] + seq;
           row < p.num_tokens;
           row += p.batch_size) {
        sg_store_u16x8(
            reinterpret_cast<uint16_t*>(
                p.core_attn_out + static_cast<int64_t>(row) * token_stride +
                head_off),
            U16x8{});
      }
    }
    const int bos = p.query_start_loc[seq];
    const int seq_len = p.query_start_loc[seq + 1] - bos;
    const int state_slot = p.state_indices[seq];
    if (!slot_valid(p, state_slot)) {
      float zeros[R] = {};
      for (int t = bos + lane; t < bos + seq_len; t += kSubGroupSize) {
        store_from_float<T, R>(
            p.core_attn_out + static_cast<int64_t>(t) * token_stride +
                head_off + v0,
            zeros);
      }
      continue;
    }
    const int n_tiles = tiles_of(seq_len);
    if (n_tiles == 0) {
      continue;
    }
    int next = it + 1;
    while (next < item_hi && item_tiles(next) == 0) {
      ++next;
    }
    const bool chained = next < item_hi;
    const int n_windows = windows_of(n_tiles);

    const bool initial_state =
        p.has_initial_state == nullptr || p.has_initial_state[seq];
    // S[kb][i]: value row v0 + i, key 16 * kb + lane.
    StateT* const state_ptr = p.recurrent_state +
        static_cast<int64_t>(state_slot) * p.state_stride_0 +
        static_cast<int64_t>(head_id) * kHeadDim * kHeadDim;
    CVec S[kKeyBlocks];
    CUTE_UNROLL
    for (int i = 0; i < R; ++i) {
      const StateT* const row =
          state_ptr + static_cast<int64_t>(v0 + i) * kHeadDim;
      if (!initial_state) {
        CUTE_UNROLL
        for (int kb = 0; kb < kKeyBlocks; ++kb) {
          S[kb][i] = 0.0f;
        }
      } else if constexpr (std::is_same_v<StateT, float>) {
        const U32x8 bits =
            sg_load_u32x8(reinterpret_cast<const uint32_t*>(row));
        CUTE_UNROLL
        for (int kb = 0; kb < kKeyBlocks; ++kb) {
          S[kb][i] = sycl::bit_cast<float>(bits[kb]);
        }
      } else {
        const U16x8 bits =
            sg_load_u16x8(reinterpret_cast<const uint16_t*>(row));
        CUTE_UNROLL
        for (int kb = 0; kb < kKeyBlocks; ++kb) {
          S[kb][i] = bf16_bits_to_float(bits[kb]);
        }
      }
    }

    // V of chunk lt as a transposed 16 x 4 dword block: lane L holds token
    // t0 + L, dword c the values v0 + 2c, v0 + 2c + 1. The surface ends at
    // the end of the sequence, so tokens past it read as zero. The base is
    // aligned down to 64 bytes and the remainder moved into the block's x.
    const auto v_addr = reinterpret_cast<uintptr_t>(
        p.v + static_cast<int64_t>(bos) * token_stride + head_off + v0);
    const int v_mis = static_cast<int>(v_addr & 63);
    int* const v_pl = block2d_payload(
        reinterpret_cast<const void*>(v_addr - v_mis),
        128,
        seq_len,
        static_cast<int>(token_stride * sizeof(T)),
        v_mis / 4,
        R / 2,
        kChunk,
        1);
    int* const v_pf_pl = block2d_payload(
        p.v + static_cast<int64_t>(bos) * token_stride + head_off,
        kHeadDim * sizeof(T),
        seq_len,
        static_cast<int>(token_stride * sizeof(T)),
        16 * (sg_id % 4),
        16,
        2 * kChunk,
        1);
    // Prefetch V ahead: hardware clamps out-of-bounds addresses.
    auto load_v = [&](int lt) {
      U32x4 bits;
      block2d_set_y(v_pl, sycl::min(lt, n_tiles - 1) * kChunk);
      LoadV::copy(v_pl, reinterpret_cast<uint32_t*>(&bits));
      return bits;
    };
    auto tile_slot = [&](int lt) {
      return ring_slot(gw + lt / kFusedWindow, lt % kFusedWindow);
    };
    // The last chunk preloads tile 0 of the next item (or itself again).
    const int last_next_slot =
        chained ? ring_slot(gw + n_windows, 0) : tile_slot(n_tiles - 1);

    if (!primed) {
      sycl::group_barrier(item.get_group());
      load_kt_qt(tile_slot(0));
      load_im(tile_slot(0));
      load_kr_gm(tile_slot(0));
    }

    auto store_S = [&](StateT* const dst_state) {
      store_state_rows<R>(dst_state, v0, S);
    };
    // `v_buf` holds V of chunk lt on entry and V of chunk lt + 2 on exit.
    auto chunk = [&](int lt, U32x4& v_buf) {
      const bool last = lt + 1 == n_tiles;
      if (last ? chained
               : lt % kFusedWindow == kFusedWindow - 1) {
        sycl::group_barrier(item.get_group());
      }
      const int t0 = bos + lt * kChunk;
      const int valid = sycl::min(kChunk, seq_len - lt * kChunk);
      const int next_slot = last ? last_next_slot : tile_slot(lt + 1);

      // Step 1: X^T = S Kt^T, Y^T = S Qt^T, even and odd key blocks in
      // separate accumulators.
      CVec x0, x1, y0, y1;
      static_for<kKeyBlocks>([&](auto kb_c) {
        constexpr int kb = decltype(kb_c)::value;
        constexpr int off = 32 * (kb % 2);
        const AVec a = c_to_a_bf16<AVec>(S[kb]);
        CVec& x = kb % 2 == 0 ? x0 : x1;
        CVec& y = kb % 2 == 0 ? y0 : y1;
        if constexpr (kb < 2) {
          Op::template fma<off>(x, a, kt_f[kb / 2]);
          Op::template fma<off>(y, a, qt_f[kb / 2]);
        } else {
          Op::template fma<off>(x, a, kt_f[kb / 2], x);
          Op::template fma<off>(y, a, qt_f[kb / 2], y);
        }
      });
      load_kt_qt(next_slot);

      // Step 2: D^T = V^T - X^T. beta is already folded into INV'.
      CVec d;
      const U16x8 v_bits = sycl::bit_cast<U16x8>(v_buf);
      CUTE_UNROLL
      for (int i = 0; i < R; ++i) {
        d[i] = bf16_bits_to_float(v_bits[i]) - (x0[i] + x1[i]);
        y0[i] += y1[i];
      }
      v_buf = load_v(lt + 2);
      // 4 SGs cover the full 256 B row (X=0,16,32,48, block_w=16).
      if ((lt & 1) == 0 && sg_id < 4) {
        block2d_set_y(v_pf_pl, (lt + kVPrefetchAhead) * kChunk);
        XE_PREFETCH_2D<32, 2 * kChunk, 16>::copy(v_pf_pl);
      }

      // Step 3: U^T = D^T INV'^T.
      CVec u;
      Op::fma(u, c_to_a_bf16<AVec>(d), im_f);
      const AVec au = c_to_a_bf16<AVec>(u);

      // Step 4: O^T = Y^T + U^T M^T.
      Op::template fma<32>(y0, au, im_f, y0);
      load_im(next_slot);

      // Step 5: S = S + U^T Kh, then S *= gm (Kh-direct: kr_f holds Kh).
      static_for<kKeyBlocks>([&](auto kb_c) {
        constexpr int kb = decltype(kb_c)::value;
        Op::template fma<32 * (kb % 2)>(S[kb], au, kr_f[kb / 2], S[kb]);
        scale_c8(S[kb], sycl::bit_cast<float>(gm_bits[kb]));
      });
      load_kr_gm(next_slot);
      if constexpr (Ckpt) {
        if (lt == ckpt.tile) {
          StateT* const dst = ckpt.dst(p, head_id);
          if (valid == kChunk && dst != nullptr) {
            store_S(dst);
          }
          ckpt.advance(p);
        }
      }

      // Valid tokens only, so a tail chunk never overwrites the next
      // sequence.
      if (lane < valid) {
        float ov[R];
        CUTE_UNROLL
        for (int i = 0; i < R; ++i) {
          ov[i] = y0[i];
        }
        store_from_float<T, R>(
            p.core_attn_out + static_cast<int64_t>(t0 + lane) * token_stride +
                head_off + v0,
            ov);
      }
    };

    U32x4 v_a = load_v(0);
    U32x4 v_b = load_v(1);
    for (int lt = 0; lt < n_tiles; lt += 2) {
      chunk(lt, v_a);
      if (lt + 1 < n_tiles) {
        chunk(lt + 1, v_b);
      }
    }

    store_S(state_ptr);
    gw += n_windows;
    primed = chained;
  }
}

// ---------------------------------------------------------------------------
// Launch
// ---------------------------------------------------------------------------
template <int Grf>
class FlashKdaTilePrefixKernel;
template <typename T, typename StateT, int Grf, int LoadAhead, bool FusedConv>
class FlashKdaK1Kernel;
template <typename T, typename StateT, int VB, int KrMode, bool Ckpt>
class FlashKdaK2Kernel;
template <typename T, typename StateT, int Parts, bool Ckpt>
class FlashKdaK2R8xKernel;

// The wide slice keeps 2x the state per lane; it only pays off once N * H is
// large enough that the halved XMX use per head is hidden.
inline bool use_wide_v_slice(int batch_size, int num_heads) {
  return kEnableWideVSlice &&
         static_cast<int64_t>(batch_size) * num_heads >= 256;
}

template <int GrfSize, bool Ckpt, typename T, typename StateT, int VB,
          int KrMode>
void launch_k2(sycl::queue& queue, const FlashKdaParams<T, StateT>& p) {
  namespace syclex = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;
  sycl::range<3> local(1, 1, K2Shape<VB>::work_group_size);
  sycl::range<3> global(1, static_cast<size_t>(p.batch_size) * p.num_heads, 1);
  struct Kernel {
    FlashKdaParams<T, StateT> p;

    auto get(syclex::properties_tag) const {
      return syclex::properties{
          syclex::sub_group_size<cute::detail::subgroup_size>,
          DEEPKLOX_GRF_PROP(GrfSize)};
    }

    void operator()(sycl::nd_item<3>) const {
          flashkda_k2_kernel<T, StateT, VB, KrMode, Ckpt>(p);
    }
  };
  deepklox::nd_launch<FlashKdaK2Kernel<T, StateT, VB, KrMode, Ckpt>>(
      queue, sycl::nd_range<3>{global * local, local}, Kernel{p});
}

// See kK2R8MaxHeadsLongSeq. `tile_bound / N` bounds the average number of
// tiles per sequence from above by one.
inline bool use_r8_slices(int batch_size, int num_heads, int tile_bound) {
  const int64_t heads = static_cast<int64_t>(batch_size) * num_heads;
  return heads <= kK2R8MaxHeadsLongSeq ||
         tile_bound / batch_size < kK2R8LongSeqTiles;
}

template <int GrfSize, bool Ckpt, typename T, typename StateT, int Parts>
void launch_k2_r8x_parts(
    sycl::queue& queue, const FlashKdaParams<T, StateT>& p) {
  namespace syclex = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;
  sycl::range<3> local(1, 1, K2R8Shape<Parts>::work_group_size);
  sycl::range<3> global(
      1, static_cast<size_t>(p.batch_size) * p.num_heads * Parts, 1);
  struct Kernel {
    FlashKdaParams<T, StateT> p;

    auto get(syclex::properties_tag) const {
      return syclex::properties{
          syclex::sub_group_size<cute::detail::subgroup_size>,
          DEEPKLOX_GRF_PROP(GrfSize)};
    }

    void operator()(sycl::nd_item<3>) const {
          flashkda_k2_r8x_kernel<T, StateT, Parts, false, Ckpt>(p);
    }
  };
  deepklox::nd_launch<FlashKdaK2R8xKernel<T, StateT, Parts, Ckpt>>(
      queue, sycl::nd_range<3>{global * local, local}, Kernel{p});
}

template <typename T, typename StateT, int Parts, bool Ckpt>
class FlashKdaFusedKernel;

// Single-launch FlashKDA: the R8x K2' work-groups run K1' themselves.
template <int GrfSize, bool Ckpt, typename T, typename StateT, int Parts>
void launch_fused_parts(
    sycl::queue& queue, const FlashKdaParams<T, StateT>& p) {
  namespace syclex = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;
  sycl::range<3> local(
      1,
      1,
      K2R8Shape<Parts>::work_group_size + kFusedProducers * kSubGroupSize);
  sycl::range<3> global(
      1, static_cast<size_t>(p.batch_size) * p.num_heads * Parts, 1);
  struct Kernel {
    FlashKdaParams<T, StateT> p;

    auto get(syclex::properties_tag) const {
      return syclex::properties{
          syclex::sub_group_size<cute::detail::subgroup_size>,
          DEEPKLOX_GRF_PROP(GrfSize),
          syclex::work_group_scratch_size(
              (kK1SlmFloats * kFusedProducers +
               (kFusedSlmKtQt ? kFusedRing * kChunk * kKhPitch : 0)) *
              sizeof(float))};
    }

    void operator()(sycl::nd_item<3>) const {
      float* slm = deepklox::scratch_ptr<float>();
      flashkda_k2_r8x_kernel<T, StateT, Parts, true, Ckpt>(
          p, reinterpret_cast<uint16_t*>(slm));
    }
  };
  deepklox::nd_launch<FlashKdaFusedKernel<T, StateT, Parts, Ckpt>>(
      queue, sycl::nd_range<3>{global * local, local}, Kernel{p});
}

template <typename T, typename StateT, bool FusedConv, bool Ckpt>
class FlashKdaFusedPersistentKernel;

// Single-launch FlashKDA on `groups` persistent work-groups, each running K1'
// and the R8 recurrence for its chain of (sequence, head) items.
template <int GrfSize, bool Ckpt, typename T, typename StateT>
void launch_fused_persistent(
    sycl::queue& queue,
    const FlashKdaParams<T, StateT>& p,
    int groups,
    const FlashKdaConv<T>* conv) {
  namespace syclex = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;
  sycl::range<3> local(
      1, 1, K2R8Shape<1>::work_group_size + kFusedProducers * kSubGroupSize);
  sycl::range<3> global(1, static_cast<size_t>(groups), 1);
  auto go = [&](auto conv_tag) {
    constexpr bool FusedConv = decltype(conv_tag)::value;
    struct Kernel : FlashKdaConvArg<T, FusedConv> {
      FlashKdaParams<T, StateT> p;

      auto get(syclex::properties_tag) const {
        return syclex::properties{
            syclex::sub_group_size<cute::detail::subgroup_size>,
            DEEPKLOX_GRF_PROP(GrfSize),
            syclex::work_group_scratch_size(
                (kK1SlmFloats * kFusedProducers +
                 kFusedRing * kChunk * kKhPitch) *
                sizeof(float))};
      }

      void operator()(sycl::nd_item<3>) const {
        float* slm = deepklox::scratch_ptr<float>();
        flashkda_fused_persistent_kernel<T, StateT, FusedConv, Ckpt>(
            p, reinterpret_cast<uint16_t*>(slm), this->conv());
      }
    };
    static_assert(FusedConv ||
                  sizeof(Kernel) == sizeof(FlashKdaParams<T, StateT>));
    Kernel kernel{};
    kernel.p = p;
    if constexpr (FusedConv) {
      kernel.conv_ = *conv;
    }
    deepklox::nd_launch<
        FlashKdaFusedPersistentKernel<T, StateT, FusedConv, Ckpt>>(
        queue, sycl::nd_range<3>{global * local, local}, kernel);
  };
  if (conv != nullptr) {
    go(std::true_type{});
  } else {
    go(std::false_type{});
  }
}

// Work-groups per head for the R8x K2': see kK2R8QuarterMaxHeads.
inline int k2_r8_parts(int batch_size, int num_heads) {
  return static_cast<int64_t>(batch_size) * num_heads <=
                 kK2R8QuarterMaxHeads
             ? 4
             : kK2R8Parts;
}

template <int GrfSize, bool Ckpt, typename T, typename StateT>
void launch_k2_r8x(sycl::queue& queue, const FlashKdaParams<T, StateT>& p) {
  if (k2_r8_parts(p.batch_size, p.num_heads) == 4) {
    launch_k2_r8x_parts<GrfSize, Ckpt, T, StateT, 4>(queue, p);
  } else {
    launch_k2_r8x_parts<GrfSize, Ckpt, T, StateT, kK2R8Parts>(queue, p);
  }
}

// Rows of K1' loads issued ahead. LoadAhead=4 does not spill (verified with
// unitrace), so registers are not the limit. The effect splits on num_heads:
//
//   num_heads <= 8  (tp8): the producer has few tiles per group, SEND slots
//     have slack, and 4 rows of lookahead cover the q/k/gate load latency.
//     Measured -1.1% to -3.6% vs LoadAhead=2.
//
//   num_heads >= 16 (tp1/tp2/tp4): the producer has many tiles per group,
//     SEND slots are already busy. Batching 4 loads before 4 rows of math
//     makes the SEND/compute interleave coarser and queues more SEND
//     traffic, which costs more than the latency it hides. Measured +1.2%
//     to +2.6% vs LoadAhead=2.
//
// Keep 4 for the few-head shapes and 2 for the rest.
inline int k1_load_ahead(int batch_size, int num_heads) {
  (void)batch_size;
  return num_heads <= 8 ? 4 : 2;
}

template <int GrfSize, int K1Grf, int LoadAhead, typename T, typename StateT>
void launch_k1_grf(
    sycl::queue& queue,
    const FlashKdaParams<T, StateT>& p,
    const FlashKdaConv<T>* conv) {
  namespace syclex = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;
  const int tile_groups = std::min(p.tile_end - p.tile_begin, kK1MaxTileGroups);
  sycl::range<3> local(1, 1, kSubGroupSize);
  sycl::range<3> global(1, static_cast<size_t>(tile_groups) * p.num_heads, 1);
  auto go = [&](auto conv_tag) {
    constexpr bool FusedConv = decltype(conv_tag)::value;
    struct Kernel : FlashKdaConvArg<T, FusedConv> {
      FlashKdaParams<T, StateT> p;

      auto get(syclex::properties_tag) const {
        return syclex::properties{
            syclex::sub_group_size<cute::detail::subgroup_size>,
            DEEPKLOX_GRF_PROP(K1Grf),
            syclex::work_group_scratch_size(
                kK1SlmFloats * (FusedConv ? 3 : 1) * sizeof(float))};
      }

      void operator()(sycl::nd_item<3>) const {
        float* slm = deepklox::scratch_ptr<float>();
        flashkda_k1_kernel<T, StateT, LoadAhead, FusedConv>(slm, p,
                                                            this->conv());
      }
    };
    static_assert(FusedConv ||
                  sizeof(Kernel) == sizeof(FlashKdaParams<T, StateT>));
    Kernel kernel{};
    kernel.p = p;
    if constexpr (FusedConv) {
      kernel.conv_ = *conv;
    }
    deepklox::nd_launch<FlashKdaK1Kernel<T, StateT, K1Grf, LoadAhead, FusedConv>>(
        queue, sycl::nd_range<3>{global * local, local}, kernel);
  };
  // The fused q/k conv is a separate instantiation so the plain K1' keeps
  // its registers.
  if (conv != nullptr) {
    go(std::true_type{});
  } else {
    go(std::false_type{});
  }
}

// K1' fits in 256 registers, which doubles its threads per XVE; `k1_grf`
// selects 256 or the library's GrfSize. 256 is opt-in: on CRI it runs 1-12%
// slower than 512 (more instructions outweigh the occupancy, 2026-09).
template <int GrfSize, int LoadAhead, typename T, typename StateT>
void launch_k1_ahead(
    sycl::queue& queue,
    const FlashKdaParams<T, StateT>& p,
    int k1_grf,
    const FlashKdaConv<T>* conv) {
  if constexpr (GrfSize > kK1GrfSize) {
    if (k1_grf == kK1GrfSize) {
      launch_k1_grf<GrfSize, kK1GrfSize, LoadAhead>(queue, p, conv);
      return;
    }
  }
  launch_k1_grf<GrfSize, GrfSize, LoadAhead>(queue, p, conv);
}

template <int GrfSize, typename T, typename StateT>
void launch_k1(
    sycl::queue& queue,
    const FlashKdaParams<T, StateT>& p,
    int k1_grf,
    const FlashKdaConv<T>* conv) {
  const int load_ahead = k1_load_ahead(p.batch_size, p.num_heads);
  if (load_ahead == 4) {
    launch_k1_ahead<GrfSize, 4>(queue, p, k1_grf, conv);
  } else if (load_ahead == 2) {
    launch_k1_ahead<GrfSize, 2>(queue, p, k1_grf, conv);
  } else {
    launch_k1_ahead<GrfSize, 1>(queue, p, k1_grf, conv);
  }
}
// K2' for a call that runs in one pass. The 16-row K2' has no tile range, so
// it only runs here.
template <int GrfSize, bool Ckpt, typename T, typename StateT>
void launch_k2_one_pass(
    sycl::queue& queue, const FlashKdaParams<T, StateT>& p) {
  if (use_r8_slices(p.batch_size, p.num_heads, p.tile_bound)) {
    launch_k2_r8x<GrfSize, Ckpt, T, StateT>(queue, p);
    return;
  }
  if constexpr (kWideVSliceBuilt<StateT>) {
    if (use_wide_v_slice(p.batch_size, p.num_heads)) {
      launch_k2<GrfSize, Ckpt, T, StateT, 2, kKrAtUse>(queue, p);
      return;
    }
  }
  if (static_cast<int64_t>(p.batch_size) * p.num_heads >=
      kK2SaturatedWorkGroups) {
    launch_k2<GrfSize, Ckpt, T, StateT, 1, kKrAtChunkStart>(queue, p);
  } else {
    launch_k2<GrfSize, Ckpt, T, StateT, 1, kKrAfterStep1>(queue, p);
  }
}

// The prefix does not depend on the element or state type, so it is compiled
// once rather than per kernel instantiation.
template <int GrfSize>
void launch_tile_prefix(
    sycl::queue& queue, int* prefix, const int* query_start_loc, int n) {
  namespace syclex = sycl::ext::oneapi::experimental;
  struct Kernel {
    int* prefix;
    const int* query_start_loc;
    int n;

    auto get(syclex::properties_tag) const {
      return syclex::properties{
          syclex::sub_group_size<cute::detail::subgroup_size>,
          DEEPKLOX_GRF_PROP(GrfSize)};
    }

    void operator()(sycl::nd_item<3>) const {
      flashkda_tile_prefix_kernel(prefix, query_start_loc, n);
    }
  };
  const sycl::range<3> local(1, 1, kSubGroupSize);
  deepklox::nd_launch<FlashKdaTilePrefixKernel<GrfSize>>(
      queue, sycl::nd_range<3>{local, local},
      Kernel{prefix, query_start_loc, n});
}

// Enqueues prefix, K1' and K2' on `queue` (in order), or with `fused` the
// fused kernel: on `persistent_groups` persistent work-groups when that is
// positive, else one work-group per (sequence, head) after the prefix.
//
// With 0 < p.segment_tiles < p.tile_bound (long prefills, see
// flash_kda_xe3.cpp), K1' and K2' run once per segment of that many global
// tiles. The workspace only holds one segment, which stays in the device
// cache from K1' to K2', so K2' no longer reads it back from memory. Each K2'
// segment resumes every sequence from the state the previous segment stored
// in its cache slot; with a bf16 cache that rounds the carried state at every
// segment boundary, like a chunked prefill split at those tokens. Segments
// always take the R8x K2': with the workspace in cache its shorter DPAS chain
// wins over the 16-row slice in every measured shape (CRI, 2026-09).
template <int GrfSize, bool Ckpt, typename T, typename StateT>
void flash_kda_launch_impl(
    sycl::queue& queue,
    const FlashKdaParams<T, StateT>& p,
    int k1_grf,
    bool fused,
    int persistent_groups,
    const FlashKdaConv<T>* conv) {
  static_assert(
      cute::detail::subgroup_size == kSubGroupSize,
      "FlashKDA kernels assume 16-lane sub-groups");
  namespace syclex = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;

  if (p.batch_size <= 0 || p.num_heads <= 0) {
    return;
  }

  if (fused && persistent_groups > 0) {
    launch_fused_persistent<GrfSize, Ckpt>(queue, p, persistent_groups, conv);
    return;
  }

  launch_tile_prefix<GrfSize>(queue, p.prefix, p.query_start_loc,
                              p.batch_size);

  FlashKdaParams<T, StateT> pass = p;
  if (fused) {
    pass.tile_begin = 0;
    pass.tile_end = p.tile_bound;
    const int64_t items = static_cast<int64_t>(p.batch_size) * p.num_heads;
    const int parts = fused_parts(items);
    if (parts == 4) {
      launch_fused_parts<GrfSize, Ckpt, T, StateT, 4>(queue, pass);
    } else if (parts == 2) {
      launch_fused_parts<GrfSize, Ckpt, T, StateT, 2>(queue, pass);
    } else {
      launch_fused_parts<GrfSize, Ckpt, T, StateT, 1>(queue, pass);
    }
    return;
  }
  if (p.segment_tiles <= 0 || p.segment_tiles >= p.tile_bound) {
    pass.tile_begin = 0;
    pass.tile_end = p.tile_bound;
    launch_k1<GrfSize>(queue, pass, k1_grf, conv);
    launch_k2_one_pass<GrfSize, Ckpt>(queue, pass);
    return;
  }
  for (int begin = 0; begin < p.tile_bound; begin += p.segment_tiles) {
    pass.tile_begin = begin;
    pass.tile_end = p.tile_bound - begin > p.segment_tiles
                        ? begin + p.segment_tiles
                        : p.tile_bound;
    launch_k1<GrfSize>(queue, pass, k1_grf, conv);
    launch_k2_r8x<GrfSize, Ckpt, T, StateT>(queue, pass);
  }
}

// Checkpoint stores are compiled in only when requested; a call without
// checkpoints instantiates the kernels without them.
template <int GrfSize, typename T, typename StateT>
void flash_kda_launch(
    sycl::queue& queue,
    const FlashKdaParams<T, StateT>& p,
    int k1_grf = GrfSize,
    bool fused = false,
    int persistent_groups = 0,
    const FlashKdaConv<T>* conv = nullptr) {
  if (p.checkpoint_every > 0) {
    flash_kda_launch_impl<GrfSize, true>(
        queue, p, k1_grf, fused, persistent_groups, conv);
  } else {
    flash_kda_launch_impl<GrfSize, false>(
        queue, p, k1_grf, fused, persistent_groups, conv);
  }
}

}  // namespace kda_flashkda_xe3
