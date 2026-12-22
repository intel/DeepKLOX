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
    // make the Stage2 reduction dominate).
    static int gemm_n_splits(int num_wg_m, int total_k_tiles) {
        const int n_splits = num_wg_m <= 1 ? 32 : gemm_default_n_splits;
        return std::max(1, std::min(n_splits, total_k_tiles));
    }

    // Xe3P decode dispatch. Decode token counts underfill the GPU, so these
    // choices trade threads/workgroups in flight against per-workgroup work.

    // Fused RMSNorm reduce+Stage2 runs one workgroup per token; widen it
    // (128 -> 256 -> 512 threads, outputs bitwise identical) while the launch
    // stays within kStage2NormThreads: 512 threads for T <= 128, 256 for
    // T <= 256, 128 above.
    static constexpr int kStage2NormThreads = 64 * 1024;
    static int stage2_norm_wg_threads(int num_tokens) {
        int wg = 512;
        while (wg > 128 && num_tokens * wg > kStage2NormThreads)
            wg /= 2;
        return wg;
    }

    // Small-path (vector) vs split-K DPAS cutoffs for the non-fused ops: the
    // small path runs for T < the returned token count.
    //  - mhc_pre: a precomputed fn_split (mhc_prepare_fn) removes the
    //    per-call BF16 hi/lo split from the DPAS (split-K GEMM) path, so the
    //    crossover comes much earlier with it. Both paths read the same BF16
    //    residual.
    //  - mhc_pre_delayed (6 workgroups per token): T = 22 is the first launch
    //    past one wave.
    // The fused post+pre ops keep their own dispatch threshold.
    // SKUs with a different Xe core count need retuning.
    static int pre_small_max_tokens(bool has_fn_split) {
        return has_fn_split ? 5 : 24;
    }
    static int delayed_small_max_tokens() { return 22; }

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

    // mhc_pre: unchunked up to one 16 MiB chunk of residual, else equal
    // chunks of <= 16 MiB (smaller ones underfill the GEMM, larger ones miss
    // the LLC again).
    static constexpr int64_t kPreChunkBytes = 16ll << 20;
    static int pre_chunk_size(int M, int64_t hidden_size) {
        const int64_t residual_bytes =
            static_cast<int64_t>(M) * 4 * hidden_size * 2;
        if (residual_bytes <= kPreChunkBytes)
            return M;
        const int64_t n_chunks =
            (residual_bytes + kPreChunkBytes - 1) / kPreChunkBytes;
        return std::min(align_up((M + n_chunks - 1) / n_chunks), M);
    }

    // Fused post+pre: 16 MiB chunks aligned down to 64 tokens; unchunked up
    // to 1.75 chunks (28 MiB at H=4096), two halves below 2 chunks, then
    // fixed chunks. The fused path tolerates a larger unchunked working set
    // than mhc_pre.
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
