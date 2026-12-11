/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include <algorithm>
#include <cstdint>

namespace deepklox {
namespace mhc {

enum class GemmAlgo {
    Bf16x2,
    Tf32,
};

// Production large-M mhc_pre and fused post-pre use BF16x2 Split-K GEMM.
// The standalone mhc_pre_gemm API continues to use its caller-provided algo
// and split count instead of this policy.
struct MhcPrePolicy {
    static constexpr GemmAlgo gemm_algo = GemmAlgo::Bf16x2;
    // Sizes the fused reduce+Stage2 SLM (25 floats per split per WG); must
    // cover the largest value gemm_n_splits returns.
    static constexpr int gemm_max_n_splits = 32;
    static constexpr int gemm_default_n_splits = 16;

    // A single M tile cannot fill Xe3P, so give it more K splits (64 splits
    // make the Stage2 reduction dominate). Tuned on Xe3P with hidden_size
    // 4096.
    static int gemm_n_splits(int num_wg_m, int total_k_tiles) {
        const int n_splits = num_wg_m <= 1 ? 32 : gemm_default_n_splits;
        return std::max(1, std::min(n_splits, total_k_tiles));
    }

    // Large-M token chunking (Xe3P). Stage2
    // re-reads the residual (8*H bytes per token) right after the split-K
    // GEMM; chunking over tokens keeps that re-read in the LLC, while too
    // small a chunk pays extra launches and underfills the GEMM. The two
    // paths have different working sets, so each has its own rule. Both were
    // chosen from a CRI sweep (H=4096..7168, M=256..8192), not a cache spec.
    static constexpr int kTokenAlign = 64;

    static int align_up(int64_t tokens) {
        return static_cast<int>(
            (tokens + kTokenAlign - 1) / kTokenAlign * kTokenAlign);
    }

    // mhc_pre: unchunked up to 26 MiB of residual (just past it, unchunked
    // is 1.26-1.39x slower), else equal chunks of <= 16 MiB (smaller ones
    // underfill the GEMM, larger ones miss the LLC again).
    static constexpr int64_t kPreUnchunkedMaxBytes = 26ll << 20;
    static constexpr int64_t kPreChunkBytes = 16ll << 20;
    static int pre_chunk_size(int M, int64_t hidden_size) {
        const int64_t residual_bytes =
            static_cast<int64_t>(M) * 4 * hidden_size * 2;
        if (residual_bytes <= kPreUnchunkedMaxBytes)
            return M;
        const int64_t n_chunks =
            (residual_bytes + kPreChunkBytes - 1) / kPreChunkBytes;
        return std::min(align_up((M + n_chunks - 1) / n_chunks), M);
    }

    // Fused post+pre: 16 MiB chunks aligned down to 64 tokens; unchunked up
    // to 1.75 chunks (28 MiB at H=4096), two halves below 2 chunks, then
    // fixed chunks. The fused path tolerates a larger unchunked working set
    // than mhc_pre (only 1.05x slower just past the limit), and byte-based
    // variants of this rule regressed large-M H=4096 by up to 12%.
    static constexpr int64_t kFusedChunkBytes = 16ll << 20;
    static constexpr int kFusedUnchunkedMaxNum = 7;  // 7/4 = 1.75 chunks
    static constexpr int kFusedUnchunkedMaxDen = 4;
    static int fused_chunk_size(int M, int64_t hidden_size) {
        const int64_t bytes_per_token = 4 * hidden_size * 2;
        const int chunk = static_cast<int>(std::max<int64_t>(
            kTokenAlign,
            kFusedChunkBytes / bytes_per_token / kTokenAlign * kTokenAlign));
        if (M <= chunk * kFusedUnchunkedMaxNum / kFusedUnchunkedMaxDen)
            return M;
        if (M >= 2 * chunk)
            return chunk;
        return align_up((M + 1) / 2);
    }
};

}  // namespace mhc
}  // namespace deepklox
