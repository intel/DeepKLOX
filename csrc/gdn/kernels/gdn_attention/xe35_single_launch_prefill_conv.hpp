/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 * this list of conditions and the following disclaimer.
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
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/

#pragma once

/*! \file
 *  \brief The causal conv1d front end of the single-launch prefill's Conv
 *  instances. q and k: the producers convolve a chunk's tiles (32 channels x
 *  16 rows each, a share per producer) into a ring of chunk tiles per
 *  work-group, which the readers take in place of q and k. v: each consumer
 *  convolves its own 16 columns. The math is causal_conv1d_fn's: the same tap
 *  order in fp32, then bias and SiLU, rounded once to T. */

#include <cute/arch/conv_xe.hpp>
#include <cute/arch/copy_xe_2d.hpp>

#include "gdn/kernels/gdn_attention/xe35_single_launch_prefill_common.hpp"

namespace deepklox::gdn::single_launch::detail {

using namespace cute;

constexpr int kConvW = 4;
/* Chunks in flight in the ring: the producers run up to four chunks ahead of
 * the consumers that read a slot last. */
constexpr int kConvSlots = 4;
/* Channels per piece: lane l holds channels l and l + 16, one 64 B line per
 * token row. */
constexpr int kConvBlock = 32;
constexpr int kConvTile = 16; // output rows per conv1d atom call
constexpr int kConvRowTiles = kC / kConvTile;

/* A ring row holds one token's q (kDk) then k (kDk). */
constexpr int kRingRow = 2 * kDk;
constexpr int kRingSlotElems = kC * kRingRow;
constexpr int kConvBlocks = kRingRow / kConvBlock;
/* q/k tile n of a chunk: channel block n / kConvRowTiles, row tile
 * n % kConvRowTiles. */
constexpr int kConvUnits = kConvBlocks * kConvRowTiles;
/* Producers that share the tiles (ConvIn::split): K-side 0 .. 11, then the
 * head producers. */
constexpr int kConvProducers = 16;
/* Chunks ahead of their own that the head and K-side producers convolve. */
constexpr int kConvAhead = 2;
constexpr int kConvAheadK = 1;
/* Flag lines after the layout's: per ring slot the K-side count, then the
 * heads'. Per slot, so a producer that runs ahead cannot stand in for a
 * late one: it can refill a slot only once its chunk has been read. */
constexpr int kConvFlagLines = 2 * kConvSlots;

/* ConvIn::act */
constexpr int kConvActNone = 0;
constexpr int kConvActSilu = 1;

/* acc[0 .. N) after the bias: one uniform branch per tile. */
template <int N> CUTE_DEVICE void conv_act(float (&acc)[N], int act) {
#if defined(__SYCL_DEVICE_ONLY__)
  if (act == kConvActSilu) {
    CUTE_UNROLL
    for (int i = 0; i < N; ++i)
      acc[i] = acc[i] / (1.0f + sycl::native::exp(-acc[i]));
  }
#else
  (void)acc, (void)act;
#endif
}

/* Row tiles t_lo .. t_hi - 1 of channel block `block` of chunk c of (seq, hk)
 * into ring slot `slot`, zero past the sequence. Row tile 0's producer also
 * commits the block's conv history (the sequence's last kConvW - 1 inputs) on
 * the last chunk. A pad slot (-1 or outside the pool) gives zero rows and
 * keeps its history; causal_conv1d_fn leaves a pad sequence's rows unwritten. */
CUTE_DEVICE void conv_run(int lane, Problem const &p, int seq, int hk,
                          int64_t bos, int len, int c, T *slot, int block,
                          int t_lo, int t_hi) {
#if defined(__SYCL_DEVICE_ONLY__)
  constexpr int kTaps = kConvW - 1;
  const ConvIn &cv = p.conv;
  const int col = block * kConvBlock;
  const int xch = col < kDk ? hk * kDk + col : (p.hk + hk) * kDk + col - kDk;
  const int tok_lo = c * kC + t_lo * kConvTile;
  const int cslot = cv.slots != nullptr ? cv.slots[seq] : seq;
  const bool live = cslot >= 0 && cslot < cv.num_slots;
  const bool use_state = live && (cv.has_init == nullptr || cv.has_init[seq]);
  T *st = cv.state + int64_t(live ? cslot : 0) * cv.st_slot + xch + lane;
  auto st_at = [&](int j, int s) {
    return st + int64_t(j) * cv.st_tap + 16 * s;
  };
  const T *xc = cv.x + xch + lane;

  int *spl = __builtin_IB_subgroup_createBlock2DAddressPayload(
      reinterpret_cast<long>(slot + col), kConvBlock * 2 - 1, kC - 1,
      kRingRow * 2 - 1, 0, 0, kConvBlock, 8, 1);
  if (live && tok_lo < len) {
    T w[kConvW * 2];
    CUTE_UNROLL
    for (int j = 0; j < kConvW; ++j)
      CUTE_UNROLL
    for (int s = 0; s < 2; ++s)
      w[2 * j + s] = cv.w[int64_t(j) * cv.dim + xch + 16 * s + lane];
    float bias[2] = {0.0f, 0.0f};
    if (cv.bias != nullptr)
      CUTE_UNROLL
    for (int s = 0; s < 2; ++s)
      bias[s] = static_cast<float>(cv.bias[xch + 16 * s + lane]);

    /* Rows -3 .. -1 of the window: the history at the sequence start, else x;
     * then the tail of the tile before. */
    T halo[kTaps * 2];
    CUTE_UNROLL
    for (int j = 0; j < kTaps; ++j)
      CUTE_UNROLL
    for (int s = 0; s < 2; ++s)
      halo[2 * j + s] =
          tok_lo == 0 ? (use_state ? *st_at(j, s) : T(0.0f))
                      : xc[(bos + tok_lo - kTaps + j) * cv.x_row + 16 * s];
    int *pl = __builtin_IB_subgroup_createBlock2DAddressPayload(
        reinterpret_cast<long>(cv.x + xch), kConvBlock * 2 - 1, cv.x_rows - 1,
        int(cv.x_row * 2) - 1, 0, int(bos) + tok_lo, kConvBlock, kConvTile, 1);
    for (int t = t_lo; t < t_hi; ++t) {
      const int tok0 = c * kC + t * kConvTile;
      const int rows = sycl::min(kConvTile, len - tok0);
      /* Lane l holds channels xch + l (s = 0) and xch + 16 + l (s = 1). Rows
       * of the next sequence feed only rows past this one, which are zeroed;
       * rows past x read 0. */
      T body[kConvTile * 2];
      __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(pl, int(bos) + tok0);
      XE_LOAD_2D<16, kConvTile, kConvBlock>::copy(pl, body);
      T win[(kConvTile + kTaps) * 2];
      CUTE_UNROLL
      for (int i = 0; i < kTaps * 2; ++i)
        win[i] = halo[i];
      CUTE_UNROLL
      for (int i = 0; i < kConvTile * 2; ++i)
        win[kTaps * 2 + i] = body[i];
      float acc[kConvTile * 2];
      cute::Xe_Conv1D_Dw<T, float, kConvW, kConvTile, 2>::conv1d_dw(win, w,
                                                                    acc);
      /* Bias and SiLU in fp32, one rounding: causal_conv1d_fn's order. */
      CUTE_UNROLL
      for (int i = 0; i < kConvTile * 2; ++i)
        acc[i] += bias[i & 1];
      conv_act(acc, cv.act);
      T out[kConvTile * 2];
      CUTE_UNROLL
      for (int i = 0; i < kConvTile * 2; ++i)
        out[i] = i / 2 < rows ? static_cast<T>(acc[i]) : T(0.0f);
      CUTE_UNROLL
      for (int q = 0; q < kConvTile / 8; ++q) {
        __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(
            spl, t * kConvTile + 8 * q);
        XE_STORE_2D<16, 8, kConvBlock>::copy(spl, out + 16 * q);
      }
      CUTE_UNROLL
      for (int i = 0; i < kTaps * 2; ++i)
        halo[i] = body[(kConvTile - kTaps) * 2 + i];
    }
  } else {
    T zero[16];
    CUTE_UNROLL
    for (int i = 0; i < 16; ++i)
      zero[i] = T(0.0f);
    for (int y = t_lo * kConvTile; y < t_hi * kConvTile; y += 8) {
      __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(spl, y);
      XE_STORE_2D<16, 8, kConvBlock>::copy(spl, zero);
    }
  }

  if (t_lo == 0 && live && c * kC + kC >= len) {
    /* New tap j = input len - kTaps + j: x, or old tap len + j. All three
     * are read before any is written. */
    T nw[kTaps * 2];
    CUTE_UNROLL
    for (int j = 0; j < kTaps; ++j)
      CUTE_UNROLL
    for (int s = 0; s < 2; ++s) {
      const int pos = len - kTaps + j;
      nw[2 * j + s] = pos >= 0    ? xc[(bos + pos) * cv.x_row + 16 * s]
                      : use_state ? *st_at(len + j, s)
                                  : T(0.0f);
    }
    CUTE_UNROLL
    for (int j = 0; j < kTaps; ++j)
      CUTE_UNROLL
    for (int s = 0; s < 2; ++s)
      *st_at(j, s) = nw[2 * j + s];
  }
#else
  (void)lane, (void)p, (void)seq, (void)hk, (void)bos, (void)len, (void)c;
  (void)slot, (void)block, (void)t_lo, (void)t_hi;
#endif
}

/* A consumer's v tile in SLM: its 16 channels of the chunk's rows. */
constexpr int kVTileRow = 16;
constexpr int kVTileBytes = kC * kVTileRow * 2;

/* The conv of v channels ch0 .. ch0 + 15 for chunk c of a sequence, in the
 * consumers' v layout (lane = token 16 nb + lane, word j = channels 2 j and
 * 2 j + 1). As a q/k piece, lane = channel: two block loads and a sliding
 * window; then through this sub-group's SLM tile to lane = token. Padding
 * lanes
 * take row 0's value; a pad slot gives zeros. On the sequence's last chunk it
 * commits the 16 channels' history. */
template <class SubGroup>
CUTE_DEVICE void conv_v(SubGroup const &sg, int lane, Problem const &p, int seq,
                        int64_t bos, int len, int c, int ch0,
                        sycl::decorated_local_ptr<char>::pointer tile,
                        RawBVec (&v)[4]) {
#if defined(__SYCL_DEVICE_ONLY__)
  constexpr int kTaps = kConvW - 1;
  const ConvIn &cv = p.conv;
  const int tok0 = c * kC;
  const int rows = sycl::min(kC, len - tok0);
  const int cslot = cv.slots != nullptr ? cv.slots[seq] : seq;
  const bool live = cslot >= 0 && cslot < cv.num_slots;
  const bool use_state = live && (cv.has_init == nullptr || cv.has_init[seq]);
  T *st = cv.state + int64_t(live ? cslot : 0) * cv.st_slot + ch0 + lane;
  const T *xc = cv.x + ch0 + lane;
  int *pl = __builtin_IB_subgroup_createBlock2DAddressPayload(
      reinterpret_cast<long>(cv.x), int(cv.x_row * 2) - 1, cv.x_rows - 1,
      int(cv.x_row * 2) - 1, ch0, 0, 16, 32, 1);
  /* The next chunk's input rows into L1, a chunk ahead of their use. */
  if (live && tok0 + kC < len) {
    CUTE_UNROLL
    for (int y = 0; y < kC + kTaps; y += 32) {
      __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(
          pl, int(bos) + tok0 + kC - kTaps + y);
      XE_PREFETCH_2D<16, 32, 16>::copy(pl);
    }
  }
  if (live) {
    T w[kConvW];
    CUTE_UNROLL
    for (int j = 0; j < kConvW; ++j)
      w[j] = cv.w[int64_t(j) * cv.dim + ch0 + lane];
    const float bias =
        cv.bias != nullptr ? static_cast<float>(cv.bias[ch0 + lane]) : 0.0f;
    /* Rows -3 .. -1: the history on the first chunk, else x. */
    T halo[kTaps];
    CUTE_UNROLL
    for (int j = 0; j < kTaps; ++j)
      halo[j] = c == 0 ? (use_state ? st[int64_t(j) * cv.st_tap] : T(0.0f))
                       : xc[(bos + tok0 - kTaps + j) * cv.x_row];
    /* Rows 0 .. 63; rows past the sequence feed only padding rows. */
    T body[2][32];
    CUTE_UNROLL
    for (int h = 0; h < 2; ++h) {
      __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(pl, int(bos) + tok0 +
                                                                   32 * h);
      XE_LOAD_2D<16, 32, 16>::copy(pl, body[h]);
    }
    auto src = [&](auto r_) -> T {
      constexpr int r = decltype(r_)::value;
      if constexpr (r < kTaps)
        return halo[r];
      else
        return body[(r - kTaps) / 32][(r - kTaps) % 32];
    };
    auto ts = reinterpret_cast<sycl::decorated_local_ptr<T>::pointer>(tile);
    cute::for_each(make_int_sequence<kC / kConvTile>{}, [&](auto t_) {
      constexpr int t0 = decltype(t_)::value * kConvTile;
      T win[kConvTile + kTaps];
      cute::for_each(make_int_sequence<kConvTile + kTaps>{}, [&](auto r_) {
        constexpr int r = decltype(r_)::value;
        win[r] = src(Int<t0 + r>{});
      });
      float acc[kConvTile];
      cute::Xe_Conv1D_Dw<T, float, kConvW, kConvTile, 1>::conv1d_dw(win, w,
                                                                    acc);
      CUTE_UNROLL
      for (int i = 0; i < kConvTile; ++i)
        acc[i] += bias;
      conv_act(acc, cv.act);
      CUTE_UNROLL
      for (int i = 0; i < kConvTile; ++i)
        ts[(t0 + i) * kVTileRow + lane] = static_cast<T>(acc[i]);
    });
    /* The tile's stores before the loads of other lanes' values. */
    __spirv_MemoryBarrier(
        __spv::Scope::Workgroup,
        static_cast<uint32_t>(__spv::MemorySemanticsMask::AcquireRelease |
                              __spv::MemorySemanticsMask::WorkgroupMemory));
    CUTE_UNROLL
    for (int nb = 0; nb < 4; ++nb) {
      const int e = 16 * nb + lane;
      v[nb] =
          *reinterpret_cast<sycl::decorated_local_ptr<const RawBVec>::pointer>(
              tile + (e < rows ? e : 0) * kVTileRow * 2);
    }
    if (tok0 + kC >= len) {
      /* New tap j = input len - kTaps + j: x, or old tap len + j; this
       * lane's channel only, all three read before any is written. */
      T nw[kTaps];
      CUTE_UNROLL
      for (int j = 0; j < kTaps; ++j) {
        const int pos = len - kTaps + j;
        nw[j] = pos >= 0    ? xc[(bos + pos) * cv.x_row]
                : use_state ? st[int64_t(len + j) * cv.st_tap]
                            : T(0.0f);
      }
      CUTE_UNROLL
      for (int j = 0; j < kTaps; ++j)
        st[int64_t(j) * cv.st_tap] = nw[j];
    }
  } else {
    CUTE_UNROLL
    for (int nb = 0; nb < 4; ++nb)
      CUTE_UNROLL
    for (int i = 0; i < 8; ++i)
      v[nb][i] = 0u;
  }
#else
  (void)sg, (void)lane, (void)p, (void)seq, (void)bos, (void)len, (void)c;
  (void)ch0, (void)tile, (void)v;
#endif
}

/* Global writes before a flag release, global reads after a flag acquire:
 * the SLM-only flag fences do not order the ring. */
CUTE_DEVICE void ring_release() {
  sycl::atomic_fence(sycl::memory_order::release,
                     sycl::memory_scope::work_group);
}
CUTE_DEVICE void ring_acquire() {
  sycl::atomic_fence(sycl::memory_order::acquire,
                     sycl::memory_scope::work_group);
}

} // namespace deepklox::gdn::single_launch::detail
