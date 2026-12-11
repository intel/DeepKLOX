/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Shared block-sparse K iteration for FMHA-derived mainloops.
 *
 * Metadata contract (same as BSA): per (b, h_q, q_block) row, `count` route
 * blocks whose absolute ids are stored ascending in the first `count` entries
 * of `index`. A route block spans 2^tile_shift consecutive BLK_K tiles.
 * Mainloops walk logical tiles [0, num_tiles) and map them to physical tiles.
 *
 * The per-tile lookup is branch-free (clamp, one uniform load, shift, mask):
 * any branch here splits the mainloop body into basic blocks, which stops IGC
 * from interleaving the DPAS, block loads and softmax across them.
 **************************************************************************************************/
#pragma once

#include <cstdint>

#include "cutlass/cutlass.h"

namespace deepklox::block_sparse {

struct SparseKVParams {
  int const* index = nullptr;  // [B, Hq, num_q_blocks, max_blocks] int32
  int const* count = nullptr;  // [B, Hq, num_q_blocks] int32
  int max_blocks = 0;
  int num_q_blocks = 0;
  int tile_shift = 0;          // log2(route K block / BLK_K)
};

// log2(k_block / blk_k), or -1 unless k_block is blk_k times a power of two.
inline int tile_shift_of(int64_t k_block, int64_t blk_k) {
  if (k_block <= 0 || blk_k <= 0 || k_block % blk_k != 0) return -1;
  int64_t const tiles = k_block / blk_k;
  if ((tiles & (tiles - 1)) != 0) return -1;
  int shift = 0;
  while ((int64_t(1) << shift) < tiles) ++shift;
  return shift;
}

template <bool Sparse>
struct KTileWalk {
  int const* row = nullptr;
  int tile_shift = 0;
  int num_tiles = 0;

  // Binds the (b, h_q, q_block) row and clips the last route block to the
  // `total_tiles` that exist, so a partial final block never reads past K.
  CUTLASS_DEVICE int bind(SparseKVParams const& p, int b, int h_q,
                          int num_heads_q, int q_block, int total_tiles) {
    int64_t const r = (int64_t(b) * num_heads_q + h_q) * p.num_q_blocks + q_block;
    row = p.index + r * p.max_blocks;
    tile_shift = p.tile_shift;
    int const count = p.count[r];
    num_tiles = count << tile_shift;
    if (count > 0) {
      int const past = ((row[count - 1] + 1) << tile_shift) - total_tiles;
      if (past > 0) num_tiles -= past;
    }
    return num_tiles;
  }

  // Physical tile of logical tile k; past the end it repeats the last tile, so
  // speculative prefetches and one-ahead loads stay in bounds.
  CUTLASS_DEVICE int tile(int k) const {
    if constexpr (!Sparse) {
      return k;
    } else {
      int const last = num_tiles > 0 ? num_tiles - 1 : 0;
      int const kc = k < last ? k : last;
      return (row[kc >> tile_shift] << tile_shift) |
             (kc & ((1 << tile_shift) - 1));
    }
  }
};

// Physical tiles of logical K .. K + N - 1 kept in registers, so cursor steps
// in the mainloop body are register subtractions; advance() once per K. The
// newest entry is loaded N - 1 iterations before the body first reads it.
template <int N>
struct TileRing {
  KTileWalk<true> walk;
  int t[N] = {};
  int next = 0;

  CUTLASS_DEVICE void init(KTileWalk<true> const& w) {
    walk = w;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < N; ++i) t[i] = walk.tile(i);
    next = N;
  }
  CUTLASS_DEVICE void advance() {
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < N - 1; ++i) t[i] = t[i + 1];
    t[N - 1] = walk.tile(next++);
  }
  // Tiles from logical K + i to K + i + 1.
  CUTLASS_DEVICE int step(int i) const { return t[i + 1] - t[i]; }
};

}  // namespace deepklox::block_sparse
