# Copyright (c) 2023 by FlashInfer team.
# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
# Adapted from FlashInfer tests/gdn/test_prefill_delta_rule.py (https://github.com/flashinfer-ai/flashinfer);
# modified by Intel to run on XPU. See third-party-programs.txt.
#
# Tests for GDN prefill (chunk_gated_delta_rule) on XPU.

from __future__ import annotations

import functools
import math
import os
import random
import re
import subprocess
import sys
import warnings

import torch
import pytest
from torch.distributions import Normal, Uniform

from .kernel_tiles import mtp_chunk_line_stores, mtp_chunk_shapes
from .reference_delta_rule import (
    blockwise_delta_rule,
    exclusive_cumsum,
    gdn_gates,
    qk_l2norm,
    verify_delta_rule_varlen,
)
from .test_gdn_prefill_exact_path import _rel_rmse
from ..utils import get_scope_params, get_test_scope
from deepklox.gdn_interface import (
    chunk_gated_delta_rule,
    fused_gdn_gating,
    _prefill_backend,
)
from deepklox import _C

# Skip, rather than fail, in a deepklox build without the gdn kernel group.
pytestmark = pytest.mark.skipif(
    not hasattr(_C, "chunk_gated_delta_rule"),
    reason="chunk_gated_delta_rule needs a deepklox build with the gdn kernel group",
)

# Chunk length of the prefill kernels; Xe3p takes partial chunks unpadded.
_CHUNK_SIZE = 64
# Chunks per segment of the Xe3p launch pair, mirroring ``kSegmentChunks`` in
# csrc/gdn/xe_3/xe35_chunk_gated_delta_rule.hpp. Only the ring-wrap test below
# reads it; sequences of at most this many chunks run one segment, which is the
# indexing the unsegmented kernels used.
_SEGMENT_CHUNKS = 32
# Largest batch launch 2 visits longest-first by default, mirroring
# ``kSeqOrderAutoMaxBatch`` in the Xe3p chunk kernels; larger batches run in
# grid order.
_SEQ_ORDER_AUTO_MAX_BATCH = 64
# Longest average chain, in chunks, that launch 2 prefetches the next chunk on
# when its grid is past one resident wave, mirroring ``kFwdOPrefetchMaxChunks``
# in the Xe3p chunk kernels.
_FWD_O_PREFETCH_MAX_CHUNKS = 20
# Launch-2 work-groups resident per Xe core, mirroring ``kFwdOWgsPerXeCore``;
# a grid of at most this many per Xe core is one resident wave.
_FWD_O_WGS_PER_XE_CORE = 4
# Launch 2's kernel and the positions of its DkTiles, StateOnly and PrefetchNext
# template arguments (``ChunkFwdOKernel<T, StateT, DkTiles, StateOnly,
# PrefetchNext, ...>``), read from the profiler's kernel names.
_FWD_O_KERNEL = "ChunkFwdOKernel<"
_FWD_O_DK_TILES_ARG = 2
_FWD_O_STATE_ONLY_ARG = 3
_FWD_O_PREFETCH_NEXT_ARG = 4


def _fwd_o_output_args(kernel_names) -> list[list[str]]:
    """Template arguments of every output-writing launch 2 in ``kernel_names``."""
    found = []
    for name in kernel_names:
        start = name.find(_FWD_O_KERNEL)
        if start < 0:
            continue
        args = [a.strip() for a in name[start + len(_FWD_O_KERNEL) :].split(",")]
        if args[_FWD_O_STATE_ONLY_ARG] in ("true", "1"):
            continue
        found.append(args)
    return found


def _fwd_o_prefetch_next(kernel_names) -> set[bool]:
    """PrefetchNext of every output-writing launch 2 in ``kernel_names``."""
    return {
        args[_FWD_O_PREFETCH_NEXT_ARG] in ("true", "1")
        for args in _fwd_o_output_args(kernel_names)
    }


def _fwd_o_dk_tiles(kernel_names) -> set[int]:
    """DkTiles of every output-writing launch 2 in ``kernel_names``."""
    return {
        int(args[_FWD_O_DK_TILES_ARG].rstrip("uUlL"))
        for args in _fwd_o_output_args(kernel_names)
    }


def _ragged_lens(batch: int) -> list[int]:
    """1 to 150 tokens per sequence, every seventh sequence (from the fourth) empty."""
    return [0 if b % 7 == 3 else 1 + (b * 37) % 150 for b in range(batch)]


# ============================================================================
# QKV generation helpers (previously provided by the ``qkv_factory`` fixture in
# conftest.py; inlined here so the gdn test package needs no conftest).
# ============================================================================


# validate_args=False: the argument checks would wait on the device.
def multidist_randn(
    num_dists, dim, mean_mean=0.0, mean_std=1.0, scale_lower=0.5, scale_upper=1.5
):
    means = Normal(mean_mean, mean_std, validate_args=False).sample((num_dists,))
    scales = Uniform(scale_lower, scale_upper, validate_args=False).sample((num_dists,))
    data = Normal(means, scales, validate_args=False).sample((dim,))
    return data.T.contiguous()


def multidist_randu(num_dists, dim, mean_mean=0.0, mean_std=1.0, lower=-1.0, upper=1.0):
    means = Normal(mean_mean, mean_std, validate_args=False).sample((num_dists,))
    data = Uniform(means + lower, means + upper, validate_args=False).sample((dim,))
    return data.T.contiguous()


def gen_qkv(
    seq_lens, num_q_heads, num_k_heads, num_v_heads, head_size, dtype=torch.float16
):
    # qkv_rng = functools.partial(multidist_randn, mean_std=0.1)
    qkv_rng = functools.partial(multidist_randu, mean_std=0.05, lower=-0.25, upper=0.25)

    total_seq_lens = sum(seq_lens)
    q = qkv_rng(total_seq_lens * num_q_heads, head_size)
    k = qkv_rng(total_seq_lens * num_k_heads, head_size)
    v = qkv_rng(total_seq_lens * num_v_heads, head_size)

    q = q.reshape(total_seq_lens, num_q_heads, head_size).to(dtype).contiguous()
    k = k.reshape(total_seq_lens, num_k_heads, head_size).to(dtype).contiguous()
    v = v.reshape(total_seq_lens, num_v_heads, head_size).to(dtype).contiguous()

    return q, k, v


# ============================================================================
# Test scope parameters
#
# ``full`` scope runs the complete case matrix below. ``ci`` scope is a minimal
# smoke subset (one runnable case per test). Select the scope with the
# DEEPKLOX_KERNEL_TEST_SCOPE=ci|full environment variable.
# ============================================================================

# Hq == Hk on every entry: no backend implements GQA prefill (see
# test_prefill_rejects_gqa), so a Hq != Hk case could only ever skip.
_PREFILL_HEADS = [
    (1, 1, 1),
    (3, 3, 3),
    (1, 1, 2),
    (2, 2, 4),
    (16, 16, 32),
    (16, 16, 64),
]

FULL_SCOPE_PARAMS = {
    "test_prefill_bf16_short_batch_takes_mtp_chunk_form": {
        "seq_lens": [
            pytest.param([1 + (5 * i) % 4 for i in range(64)], id="64x1to4"),
            pytest.param([6], id="1x6"),
            pytest.param([5, 6], id="5_6"),
            # Up to 8 tokens: the bf16 cutoff of prefill_recurrent_max_tokens.
            pytest.param([8, 8, 8, 8], id="4x8"),
            pytest.param([7, 8, 5], id="7_8_5"),
            # 256 heads: MTP's two-row-block tile is for slot-table launches only.
            pytest.param([8] * 8, id="8x8"),
            pytest.param([1 + (3 * i) % 8 for i in range(13)], id="13x1to8"),
            pytest.param([1 + i % 4 for i in range(5)], id="5x1to4"),
        ],
        "start": ["initial_state", "zeros"],
        "H, HV": [
            pytest.param(8, 32, id="hk8_hv32"),
            pytest.param(16, 128, id="hk16_hv128"),
        ],
    },
    "test_prefill_kernel_basic": {
        "dtype": ["float16", "bfloat16"],
        "block_size": [64],
        "seq_lens": [[64], [128], [256], [256, 256], [64, 128, 512]],
        "num_q_heads, num_k_heads, num_v_heads": _PREFILL_HEADS,
        "head_size": [128, 64, 192],
        "scale": [1.0, "auto"],
        # g and beta are required on every backend (see
        # test_prefill_rejects_missing_gate); False could only ever skip.
        "alpha": [True],
        "beta": [True],
    },
    "test_prefill_head_ratios_match_reference": {
        "num_q_heads, num_k_heads, num_v_heads": [
            (16, 16, 32),
            (16, 16, 48),
            (16, 16, 64),
            (16, 16, 128),
        ],
        "seq_lens": [[64, 65], [128, 1, 300, 64]],
    },
    "test_prefill_kernel_nonfull": {
        "dtype": ["float16", "bfloat16"],
        "block_size": [32],
        "seq_lens": [
            [31],
            [61],
            [91],
            [121],
            [251],
            [511, 501],
            [31, 63, 93, 123, 150, 500],
        ],
        "num_q_heads, num_k_heads, num_v_heads": _PREFILL_HEADS,
        "head_size": [128],
        "scale": [1.0, "auto"],
        # g and beta are required on every backend (see
        # test_prefill_rejects_missing_gate); False could only ever skip.
        "alpha": [True],
        "beta": [True],
    },
    "test_prefill_kernel_state_dtype": {
        "state_dtype": [torch.float32, torch.float16, torch.bfloat16],
        "dtype": ["float16", "bfloat16"],
        "num_q_heads, num_k_heads, num_v_heads": [(2, 2, 4), (16, 16, 32)],
        "seq_lens": [[128], [91], [256, 256], [61, 128, 200]],
    },
    "test_chunked_prefill": {
        "dtype": ["float16", "bfloat16"],
        "block_size": [64],
        "seq_lens1, seq_lens2": list(
            zip(
                [
                    [61],
                    [128],
                    [511, 501],
                    [256, 256],
                    [123, 150, 500],
                    [64, 128, 512],
                    # Chunk-aligned, so no partial chunk; every other pair
                    # has an unaligned length.
                    [128],
                    [256, 256],
                    # A carried state into a tiny single-sequence prefill: 6
                    # tokens take the recurrent (MTP) route, 7 the chunked one.
                    [61],
                    [61],
                ],
                [
                    [128],
                    [61],
                    [256, 256],
                    [511, 501],
                    [64, 128, 512],
                    [123, 150, 500],
                    [256],
                    [64, 128],
                    [6],
                    [7],
                ],
                strict=True,
            )
        ),
        "num_q_heads, num_k_heads, num_v_heads": [
            (2, 2, 4),
            (16, 16, 32),
            (16, 16, 64),
        ],
        "head_size": [128],
        "scale": [1.0, "auto"],
        # g and beta are required on every backend (see
        # test_prefill_rejects_missing_gate); False could only ever skip.
        "alpha": [True],
        "beta": [True],
    },
    "test_prefill_kernel_1token": {
        "num_q_heads, num_k_heads, num_v_heads": [(2, 2, 4), (16, 16, 32)],
        "dtype": ["float16", "bfloat16"],
        "seq_lens": [[1], [1, 1], [1, 64, 1], [64, 1, 128], [1, 127, 200]],
    },
    "test_prefill_kernel_tiny_batch_host_offsets": {
        "num_q_heads, num_k_heads, num_v_heads": [(2, 2, 4), (16, 16, 32)],
        "dtype": ["float16", "bfloat16"],
        "seq_lens": [
            [2],
            [5],
            [6],
            [7],
            [1, 1],
            [2, 3],
            [5, 6],
            [6, 7],
            [5, 1, 3],
            [4, 1, 3, 2],
            [1, 4, 2, 3, 1, 4, 2, 3],
        ],
    },
    "test_prefill_mixed_initial_state": {
        "num_q_heads, num_k_heads, num_v_heads": [(2, 2, 4), (16, 16, 32)],
        "dtype": ["float16", "bfloat16"],
        "warm_lens, main_lens, valid_mask": [
            ([64, 64], [1, 128], [True, False]),
            ([128, 96, 200], [64, 91, 128], [True, False, True]),
            ([64, 64], [128, 91], [False, False]),
            ([91, 128], [61, 200], [True, True]),
            ([64, 32, 128], [1, 1, 1], [True, False, True]),
            # Chunk-aligned, so no partial chunk; every other case has an
            # unaligned length.
            ([64, 64], [64, 128], [True, False]),
        ],
    },
    "test_prefill_tiny_batch_carries_initial_state": {
        "num_q_heads, num_k_heads, num_v_heads": [(2, 2, 4), (16, 16, 32)],
        "dtype": ["float16", "bfloat16"],
        "head_size": [64, 128],
        "warm_lens, main_lens, valid_mask": [
            ([64, 32, 128, 91], [1, 4, 2, 3], [True, True, True, True]),
            ([64, 32, 128, 91], [1, 4, 2, 3], [True, False, True, False]),
        ],
    },
    "test_checkpoint_correctness": {
        "checkpoint_every_n_tokens": [64, 128, 320],
        "head_size": [128],
        "num_q_heads, num_k_heads, num_v_heads": [(2, 2, 4), (8, 8, 24)],
        # Ragged lengths: partial last chunks, and sequences with no checkpoint.
        "seq_lens": [[256], [128, 256, 512], [1, 700, 63, 320]],
        "dtype": ["bfloat16"],
    },
    "test_checkpoint_row_bounds": {
        "case": [
            "negative-start",
            "fewer-rows",
            "no-rows",
            "short-buffer",
            "decreasing-starts",
        ],
    },
    "test_prefill_fused_gdn_gating_matches_two_step": {
        "param_dtype": [torch.float32, torch.bfloat16],
        "softplus_beta,softplus_threshold": [(1.0, 20.0), (0.5, 8.0)],
        # Tiny batches: test_prefill_fused_gdn_gating_tiny_batch.
        "seq_lens": [[64], [128], [61, 128, 200]],
        "num_q_heads, num_k_heads, num_v_heads": [(2, 2, 4), (16, 16, 32)],
    },
    # Only the default softplus pair can take the tiny route; any other pair
    # must stay on the chunk kernels even with host offsets. Without an initial
    # state two sequences route up to 10 tokens at Hv 4 and 11 at Hv 32 (fp32
    # state): [4, 3] runs MTP at both, at Hv 32 with B * Hv = 64 the vectorized
    # tile; [11, 10] sits on either side of the cutoff; [12, 11] is past it at
    # both and stays on the chunk kernels.
    "test_prefill_fused_gdn_gating_tiny_batch": {
        "param_dtype": [torch.float32, torch.bfloat16],
        "softplus_beta,softplus_threshold,routable": [
            (1.0, 20.0, True),
            (0.5, 8.0, False),
        ],
        "seq_lens": [[4, 3], [11, 10], [12, 11]],
        "num_q_heads, num_k_heads, num_v_heads": [(2, 2, 4), (16, 16, 32)],
    },
    "test_prefill_fused_gdn_gating_requires_params": {
        "missing": ["A_log", "dt_bias", "softplus_beta"],
    },
    "test_prefill_fused_gdn_gating_params_on_host_raise": {
        "on_host": ["A_log", "dt_bias"],
    },
    "test_prefill_fused_gdn_gating_matches_reference": {
        "softplus_beta,softplus_threshold": [(1.0, 20.0), (0.5, 8.0)],
    },
    "test_prefill_served_shape": {
        "seq_lens": [[1024], [512, 512]],
        "dtype": ["bfloat16", "float16"],
    },
    # Fewer heads than the served point: at 33+ chunks these are among the
    # longest sequences in the file, and the pure-torch reference is what costs.
    # kv_ratio 8 (Hk 16, Hv 128): launch 1 halves each k_head's v_head chain
    # for up to kLaunch1HalfSplitRounds rounds of items, so 2 x 1024 tokens
    # splits and 8 x 1024 does not.
    "test_prefill_kv_ratio_8": {
        "seq_lens": [[256], [1024, 1024], [1024] * 8],
    },
    "test_prefill_odd_kv_ratio": {
        "num_q_heads, num_k_heads, num_v_heads": [(4, 4, 20), (2, 2, 14)],
    },
    # launch1_k_norms_from_gemm: launch 1 takes K's row norms from the K.K^T
    # diagonal once the padded rows average two chunks per sequence and the
    # (chunk, k_head) items of the real tokens' fewest chunks, ceil(total /
    # chunk), fill one round of launch 1's groups; otherwise it
    # gathers them from K. The op sizes the padded rows by its bound, total +
    # batch * (chunk - 1) rounded down to a chunk. Hk 16.
    # The path also needs an unsplit launch: launch1_vhead_splits gives 2 at
    # kv_ratio 8 for up to 8 rounds of items, and those take the gathered path.
    # The last value is the path launch 1 takes on CRI, read from its kernel
    # name on any device with CRI's launch-1 grid.
    "test_prefill_k_norms_either_side_of_gemm_rule": {
        "seq_lens, num_v_heads, head_size, from_gemm_on_cri": [
            # Two chunks but 32 items, a part-filled round: gathered.
            ([2 * _CHUNK_SIZE], 32, 128, False),
            # Two chunks each over 6 sequences: the bound is 17 chunks, 272
            # items, but the tokens fill 12 chunks, 192 items, a part-filled
            # round: gathered.
            ([2 * _CHUNK_SIZE] * 6, 32, 128, False),
            # Empty sequences and partial chunks: the bound is 16 chunks, 256
            # items, but the tokens fill 12 chunks and the rule counts
            # ceil(520 / 64) = 9, 144 items, a part-filled round: gathered.
            ([0] * 4 + [2 * _CHUNK_SIZE + 2] * 4, 32, 128, False),
            # One-chunk sequences: the bound is 127 chunks for 64 sequences,
            # under two per sequence, so gathered.
            ([_CHUNK_SIZE] * 64, 32, 128, False),
            # One row more each: the bound reaches 128 chunks, 2048 items,
            # so from the GEMM.
            ([_CHUNK_SIZE + 1] * 64, 32, 128, True),
            # 16 chunks per sequence over 4 sequences: the bound is 67 chunks,
            # 1072 items, a full grid, from the GEMM.
            ([16 * _CHUNK_SIZE] * 4, 32, 128, True),
            # The same items at kv_ratio 8: two v_head splits, gathered.
            ([16 * _CHUNK_SIZE] * 4, 128, 128, False),
            # kv_ratio 8 past 8 rounds (271 chunks, 4336 items): one split,
            # from the GEMM.
            ([16 * _CHUNK_SIZE] * 16, 128, 128, True),
            # head_k_dim past kNormCacheHeadKDim: Q's norms take the
            # remainder loop while K's come from the GEMM.
            ([16 * _CHUNK_SIZE] * 4, 32, 192, True),
        ],
    },
    "test_prefill_repeats_bit_identical": {
        "num_q_heads, num_k_heads, num_v_heads": [(16, 16, 64), (16, 16, 128)],
        # [170, 1, 0, 64, 100, 63]: a serving batch, with an empty and a
        # 1-token sequence among full and partial chunks. With precomputed
        # gates and an fp32 initial state, two sequences route up to 10 tokens
        # at Hv 64 and up to 11 at Hv 128: [9, 8] runs MTP at both, [11, 10]
        # sits on either side of the cutoff, [12, 11] is past it at both.
        "seq_lens": [
            [1024],
            [61, 128, 200],
            [4, 3],
            [9, 8],
            [11, 10],
            [12, 11],
            [170, 1, 0, 64, 100, 63],
        ],
    },
    "test_prefill_multi_segment": {
        "num_q_heads, num_k_heads, num_v_heads": [(4, 4, 16), (16, 16, 64)],
        "seq_lens": [
            # One sequence, one chunk past a whole segment.
            [(_SEGMENT_CHUNKS + 1) * _CHUNK_SIZE],
            # Two sequences, the second starting mid-segment: the boundary
            # lands at chunk 16 of the second sequence rather than at a
            # sequence's own chunk 0, so chunk_lo > 0 for batch_id > 0.
            [
                _SEGMENT_CHUNKS // 2 * _CHUNK_SIZE,
                (_SEGMENT_CHUNKS // 2 + _SEGMENT_CHUNKS) * _CHUNK_SIZE,
            ],
        ],
    },
    # fwd_o_prefetch_next: launch 2 prefetches the next chunk on a grid of one
    # resident wave, and on a larger grid only while the average sequence has at
    # most _FWD_O_PREFETCH_MAX_CHUNKS chunks (the op's padded row bound adds
    # under one chunk per sequence). 4 sequences x 64 v_heads x 2 dv tiles is
    # 512 launch-2 work-groups, several resident waves on the tuning part.
    "test_prefill_large_grid_from_initial_state": {
        "main_len": [
            # 4 chunks per sequence: prefetch on past one wave.
            4 * _CHUNK_SIZE,
            # At the limit: prefetch on.
            _FWD_O_PREFETCH_MAX_CHUNKS * _CHUNK_SIZE,
            # One chunk past the limit: prefetch off.
            (_FWD_O_PREFETCH_MAX_CHUNKS + 1) * _CHUNK_SIZE,
        ],
    },
    "test_prefill_served_shape_long_is_finite": {
        "total_seqlen": [4096, 16384],
    },
    # The served benchmark's lengths; 131072 also needs _LONG_128K_ENV.
    "test_prefill_served_shape_long_matches_reference": {
        "total_seqlen": [4096, 8192, 16384, 131072],
        "A_log_offset": [-1.5, -4.0],
    },
    # Packed layouts that pass the modulo-64 check but break the contract: an
    # offset start, a short end, a negative length, and no sequence at all.
    "test_prefill_rejects_cu_seqlens_out_of_bounds": {
        "bounds, total_seqlen": [
            ([64, 128, 192], 192),
            ([0, 64, 128], 192),
            ([0, 128, 64, 192], 192),
            ([0], 64),
        ],
    },
    "test_prefill_rejects_fp16_state": {
        "which": ["initial_state", "output_state"],
    },
    # An empty sequence first, last, and between two others.
    "test_prefill_zero_length_sequence": {
        "seq_lens": [[0, 128], [128, 0], [64, 0, 64]],
    },
    # Ragged batches at Hk 4, Hv 16. Launch 1 finds each item's sequence with one
    # lane per sequence, a sub-group (16) per round, so 17, 33 and 64 sequences
    # put owners in later rounds and in a round's last lane. Launch 2 visits 2
    # to _SEQ_ORDER_AUTO_MAX_BATCH sequences longest-first and larger batches
    # in grid order. The op sizes the padded rows by its bound, total + batch *
    # (chunk - 1) rounded down to a chunk, past the exact padded total.
    "test_prefill_ragged_batch_matches_reference": {
        "seq_lens": [
            # Longest last, two sequences: the smallest batch that is ranked.
            [64, 700],
            # Longest in the middle, ties, an empty and a 1-token sequence.
            [64, 700, 1, 0, 300, 130, 64],
            # Past one and two rounds of lanes, every seventh one empty.
            _ragged_lens(17),
            _ragged_lens(33),
            # One past the ranked range: grid order.
            _ragged_lens(_SEQ_ORDER_AUTO_MAX_BATCH + 1),
            # Sequences 0-14 empty: every chunk belongs to lane 15 of round 0
            # or to round 1.
            [0] * 15 + [130, 0, 0, 0, 64],
        ],
    },
    # The same lookup and order from a carried state. 33 sequences, some
    # starting fresh; and 64 chunk-multiple sequences, the largest ranked
    # batch, whose bound lies past the exact total by 63 rows each.
    "test_prefill_ragged_batch_from_initial_state": {
        "warm_lens, main_lens, valid_mask": [
            (
                [1 + (b * 29) % 100 for b in range(33)],
                _ragged_lens(33),
                [b % 4 != 1 for b in range(33)],
            ),
            (
                [_CHUNK_SIZE] * _SEQ_ORDER_AUTO_MAX_BATCH,
                [(b % 3 + 1) * _CHUNK_SIZE for b in range(_SEQ_ORDER_AUTO_MAX_BATCH)],
                [True] * _SEQ_ORDER_AUTO_MAX_BATCH,
            ),
        ],
    },
    # One-sequence bounds that break the contract, over a 128-token q: an
    # offset start, an end of 0, and a short end.
    "test_prefill_single_sequence_spans_q": {
        "bounds": [[64, 192], [0, 0], [0, 64]],
    },
    # An empty q with right and with bogus bounds.
    "test_prefill_single_sequence_empty_q": {
        "bounds": [[0, 0], [64, 64]],
        "with_initial_state": [False, True],
    },
    # Per-token log-decay: a chunk span of e^32 (in domain), then e^128 and
    # e^768, both past the f[m] cap. d=128 runs launch 2 with resident S and
    # d=64 without it; the f[m] code is compiled into both.
    "test_prefill_negative_scale_past_decay_edge": {
        "log_decay": [0.5, 2.0, 12.0],
        "head_size": [128, 64],
    },
    # Exact-path chunks (span > 128 nats) under fused gating, which keeps the
    # per-element decay mask: constant steep decay, one steep block among mild ones,
    # and a decay that steepens along the chunk. The precomputed-gate exact path
    # (block pivots) is covered in test_gdn_prefill_exact_path.py.
    "test_prefill_fused_gating_exact_path_matches_reference": {
        "log_decay": [4.0, 6.0, "one_steep_block", "ramp"],
        "head_size": [128],
    },
}

CI_SCOPE_PARAMS = {
    # One case that the launch gate sends to the batch-blocked grid of the chunk-form
    # kernel (Hv 128, a partial block of 5 sequences; not asserted); the rest run at
    # full scope.
    "test_prefill_bf16_short_batch_takes_mtp_chunk_form": {
        "seq_lens": [pytest.param([1 + i % 4 for i in range(5)], id="5x1to4")],
        "start": ["initial_state"],
        "H, HV": [pytest.param(16, 128, id="hk16_hv128")],
    },
    # One chunk at small head counts that still have a v/k head ratio above 1,
    # to keep CI small. K = V = 128 keeps it on the
    # resident-state path.
    "test_prefill_kernel_basic": {
        "dtype": ["bfloat16"],
        "seq_lens": [[64]],
        "num_q_heads, num_k_heads, num_v_heads": [(2, 2, 4)],
        "head_size": [128],
        "scale": [1.0],
        "alpha": [True],
        "beta": [True],
    },
    # Short sequences at each V/K ratio the single launch takes.
    "test_prefill_head_ratios_match_reference": {"seq_lens": [[64, 65]]},
    "test_prefill_kernel_nonfull": {
        "dtype": ["bfloat16"],
        "seq_lens": [[61]],
        "num_q_heads, num_k_heads, num_v_heads": [(16, 16, 32)],
        "scale": [1.0],
        "alpha": [True],
        "beta": [True],
    },
    "test_prefill_kernel_state_dtype": {
        "state_dtype": [torch.bfloat16],
        "dtype": ["bfloat16"],
        "num_q_heads, num_k_heads, num_v_heads": [(16, 16, 32)],
        "seq_lens": [[128]],
    },
    "test_chunked_prefill": {
        "dtype": ["bfloat16"],
        "seq_lens1, seq_lens2": [([61], [128])],
        "num_q_heads, num_k_heads, num_v_heads": [(16, 16, 32)],
        "scale": [1.0],
        "alpha": [True],
        "beta": [True],
    },
    "test_prefill_kernel_1token": {
        "num_q_heads, num_k_heads, num_v_heads": [(16, 16, 32)],
        "dtype": ["bfloat16"],
        "seq_lens": [[1]],
    },
    "test_prefill_mixed_initial_state": {
        "num_q_heads, num_k_heads, num_v_heads": [(16, 16, 32)],
        "dtype": ["bfloat16"],
        "warm_lens, main_lens, valid_mask": [([64, 64], [1, 128], [True, False])],
    },
    "test_checkpoint_correctness": {
        "checkpoint_every_n_tokens": [64],
        "num_q_heads, num_k_heads, num_v_heads": [(2, 2, 4)],
        "seq_lens": [[256]],
        "dtype": ["bfloat16"],
    },
    # One case per path: the guard is a single compare for every bound.
    "test_checkpoint_row_bounds": {"case": ["negative-start"]},
    "test_prefill_fused_gdn_gating_matches_two_step": {
        "param_dtype": [torch.bfloat16],
        "softplus_beta,softplus_threshold": [(1.0, 20.0)],
        "seq_lens": [[64]],
        "num_q_heads, num_k_heads, num_v_heads": [(16, 16, 32)],
    },
    "test_prefill_fused_gdn_gating_tiny_batch": {
        "param_dtype": [torch.bfloat16],
        "softplus_beta,softplus_threshold,routable": [(1.0, 20.0, True)],
        "seq_lens": [[4, 3]],
        "num_q_heads, num_k_heads, num_v_heads": [(16, 16, 32)],
    },
    "test_prefill_fused_gdn_gating_requires_params": {
        "missing": ["A_log"],
    },
    "test_prefill_fused_gdn_gating_params_on_host_raise": {
        "on_host": ["A_log"],
    },
    "test_prefill_fused_gdn_gating_matches_reference": {
        "softplus_beta,softplus_threshold": [(1.0, 20.0)],
    },
    "test_prefill_served_shape": {
        "seq_lens": [[1024]],
        "dtype": ["bfloat16"],
    },
    # Both sides of the rule; 2 x 1024 tokens are a 33-chunk bound, 528 items:
    # one split at Hv32 (from the GEMM, also at head 192, the norm loop's
    # remainder), two at Hv128 (gathered).
    "test_prefill_k_norms_either_side_of_gemm_rule": {
        "seq_lens, num_v_heads, head_size, from_gemm_on_cri": [
            ([2 * _CHUNK_SIZE], 32, 128, False),
            ([16 * _CHUNK_SIZE] * 2, 32, 192, True),
            ([16 * _CHUNK_SIZE] * 2, 128, 128, False),
        ],
    },
    "test_prefill_multi_segment": {
        "num_q_heads, num_k_heads, num_v_heads": [(4, 4, 16)],
        # Keep CI to the single-sequence ring wrap; the multi-sequence
        # boundary case is FULL-scope only.
        "seq_lens": [[(_SEGMENT_CHUNKS + 1) * _CHUNK_SIZE]],
    },
    # The 16384-token point takes minutes; keep the depth guard out of CI.
    "test_prefill_served_shape_long_is_finite": {
        "total_seqlen": [4096],
    },
    "test_prefill_served_shape_long_matches_reference": {
        "total_seqlen": [4096],
        "A_log_offset": [-4.0],
    },
    "test_prefill_rejects_cu_seqlens_out_of_bounds": {
        "bounds, total_seqlen": [([64, 128, 192], 192)],
    },
    "test_prefill_rejects_fp16_state": {
        "which": ["initial_state"],
    },
    "test_prefill_zero_length_sequence": {
        "seq_lens": [[0, 128]],
    },
    "test_prefill_ragged_batch_matches_reference": {
        "seq_lens": [[64, 700, 1, 0, 300, 130, 64]],
    },
    "test_prefill_ragged_batch_from_initial_state": {
        "warm_lens, main_lens, valid_mask": [
            ([64, 1, 91], [130, 0, 300], [True, True, False]),
        ],
    },
    "test_prefill_single_sequence_spans_q": {
        "bounds": [[64, 192]],
    },
    "test_prefill_single_sequence_empty_q": {
        "bounds": [[64, 64]],
        "with_initial_state": [True],
    },
    "test_prefill_negative_scale_past_decay_edge": {
        "log_decay": [2.0],
        "head_size": [128],
    },
    "test_prefill_fused_gating_exact_path_matches_reference": {
        "log_decay": [6.0],
        "head_size": [128],
    },
}

# Xe3p implements bf16 q/k/v and fp32 or bf16 state only; gdn_interface rejects
# the rest (see test_prefill_xe3p_rejects_fp16 and test_prefill_rejects_fp16_state).
# On an Xe3p device those values are left out of these grids at collection
# instead of being collected only to skip. Without a device the full grids are
# collected.
_XE3P_UNSUPPORTED_GRIDS = (
    "test_prefill_kernel_basic",
    "test_prefill_kernel_nonfull",
    "test_prefill_kernel_state_dtype",
    "test_chunked_prefill",
    "test_prefill_kernel_1token",
    "test_prefill_mixed_initial_state",
    "test_prefill_tiny_batch_carries_initial_state",
    "test_prefill_served_shape",
)
if _prefill_backend(torch.device("xpu")) == "xe3p":
    for _name in _XE3P_UNSUPPORTED_GRIDS:
        _grid = FULL_SCOPE_PARAMS[_name]
        _grid["dtype"] = [d for d in _grid["dtype"] if d == "bfloat16"]
        if "state_dtype" in _grid:
            _grid["state_dtype"] = [
                t for t in _grid["state_dtype"] if t in (torch.float32, torch.bfloat16)
            ]

SCOPE_PARAMS = {
    name: get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS, name)
    for name in FULL_SCOPE_PARAMS
}


def _skip_if_no_xpu():
    """Skip test if no XPU device is available."""
    if not torch.xpu.is_available():
        pytest.skip("XPU device not available")


def _backend_or_skip() -> str:
    """Resolve which prefill specialization this device dispatches to.

    Tests are written against the op, not against one backend: they ask the
    interface which specialization will run and then skip only the
    configurations that specialization does not cover. Adding a backend means
    teaching _skip_unless_supported its constraints, not re-gating each test.
    """
    _skip_if_no_xpu()
    backend = _prefill_backend(torch.device("xpu"))
    if backend is None:
        pytest.skip(f"GDN prefill is not dispatched on {torch.xpu.get_device_name()}")
    return backend


def _skip_unless_supported(
    backend: str,
    *,
    dtype: str,
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    head_size: int,
    seq_lens: list[int],
    alpha: bool = True,
    beta: bool = True,
    state_dtype: torch.dtype = torch.float32,
    extra: bool = True,
):
    """Skip configurations the resolved backend's specialization does not cover.

    Mirrors the two ``can_run_chunk_gated_delta_rule`` predicates in csrc; keep
    this in step with them when a kernel's coverage changes.
    """
    ok = (
        extra
        and dtype in ("bfloat16", "float16")
        and num_q_heads == num_k_heads
        and num_v_heads % num_k_heads == 0
        and alpha
        and beta
    )
    ok = (
        ok
        and dtype == "bfloat16"
        and head_size % _CHUNK_SIZE == 0
        and head_size <= 3 * _CHUNK_SIZE
        and state_dtype in (torch.float32, torch.bfloat16)
    )
    if not ok:
        pytest.skip(
            f"configuration is outside the {backend} GDN prefill specialization"
        )


def _rand_gate(*shape: int) -> torch.Tensor:
    """``torch.rand`` forget gates, kept inside the Xe3p kernel's decay span.

    Xe3p pivots each chunk's output at its last cumulative gate, so a row's
    decay to the chunk end must stay short of about e^83 -- see "The supported
    decay span, measured" in csrc/gdn/xe_3/README.md. ``torch.rand`` gives each
    token an Exp(1) log-decay, so a 64-token chunk spans e^64 +- 8 and a few
    (chunk, head) pairs per multi-chunk test land past that edge. On Xe3p the
    gate is floored at e^-1, which caps the per-token decay at the README's
    real-model bound of 1 and the chunk span at e^64. Other backends keep the
    plain draw. Either way this consumes the RNG exactly as ``torch.rand`` does.
    """
    g = torch.rand(*shape)
    if _prefill_backend(torch.device("xpu")) == "xe3p":
        g = g.clamp_min(math.exp(-1.0))
    return g


def test_prefill_backend_probes_the_current_device(monkeypatch):
    """A device with no index resolves to the current XPU device, not to 0.

    Tensors made under a bare ``torch.device("xpu")`` land on the current
    device, and the C++ dispatch probes the device of ``q``, so probing device
    0 could pick the wrong backend on a multi-device host. The probe asks the
    C++ arch helpers, which resolve "no index" to the current device; it must
    pass an explicit index through and otherwise pass none. The bindings are
    faked, so this needs neither a second device nor an Xe3p one.
    """
    probed = []

    def is_xe3p(*index):
        probed.append(("xe3p", *index))
        return index != (2,)

    monkeypatch.setattr(torch.xpu, "is_available", lambda: True)
    monkeypatch.setattr(torch.ops.deepklox, "is_xe3p", is_xe3p, raising=False)

    assert _prefill_backend() == "xe3p"
    assert _prefill_backend(torch.device("xpu")) == "xe3p"
    assert _prefill_backend(torch.device("xpu", 1)) == "xe3p"
    assert _prefill_backend(torch.device("xpu", 2)) is None
    assert probed == [("xe3p",), ("xe3p",), ("xe3p", 1), ("xe3p", 2)]


def test_prefill_matches_reference():
    """Exercise the embedded K=V=128 specialization on whichever Xe backend the
    device dispatches to."""
    _backend_or_skip()

    torch.manual_seed(123)
    device = torch.device("xpu")
    tokens, heads, dim = 64, 16, 128
    q = torch.randn(tokens, heads, dim, dtype=torch.bfloat16, device=device)
    k = torch.randn_like(q)
    k = torch.nn.functional.normalize(k, dim=-1)
    v = torch.randn_like(q)
    # Public GDN gates are already exp/sigmoid-space float32 values.
    g = (0.8 + 0.2 * torch.rand(tokens, heads, device=device)).float()
    beta = torch.sigmoid(torch.randn(tokens, heads, device=device)).float()
    cu_seqlens = torch.tensor([0, tokens], dtype=torch.int64, device=device)

    output, state = chunk_gated_delta_rule(
        q,
        k,
        v,
        g,
        beta,
        scale=1.0,
        cu_seqlens=cu_seqlens,
        output_final_state=True,
    )

    ref_output, ref_state = blockwise_delta_rule(
        q.float().cpu(),
        k.float().cpu(),
        v.float().cpu(),
        [tokens],
        scale_factor=1.0,
        alpha=g.cpu(),
        beta=beta.cpu(),
        state_dtype=torch.float32,
    )
    torch.testing.assert_close(
        output,
        ref_output.to(device=device, dtype=torch.bfloat16),
        atol=3e-2,
        rtol=2e-2,
    )
    torch.testing.assert_close(
        state,
        ref_state.transpose(-1, -2).to(device),
        atol=1e-2,
        rtol=1e-2,
    )


@pytest.mark.parametrize("head_size", [64, 128, 192])
def test_prefill_l2norm_in_kernel_matches_prenormalized(head_size: int):
    """use_qk_l2norm_in_kernel=True equals normalizing q/k on the host first.

    Also checks the caller's q/k are left untouched: the Xe3p kernel
    normalizes in place, so the adapter hands it private copies.
    """
    if _backend_or_skip() != "xe3p":
        pytest.skip("in-kernel q/k L2 norm is Xe3p-only")
    torch.manual_seed(29)
    device = torch.device("xpu")
    H, HV, V = 2, 4, 128
    seq_lens = [128, 64]
    total = sum(seq_lens)
    q = torch.randn(total, H, head_size, dtype=torch.bfloat16, device=device)
    k = torch.randn_like(q)
    v = torch.randn(total, HV, V, dtype=torch.bfloat16, device=device)
    g = (0.8 + 0.2 * torch.rand(total, HV, device=device)).float()
    beta = torch.sigmoid(torch.randn(total, HV, device=device)).float()
    cu_seqlens = torch.tensor([0, seq_lens[0], total], dtype=torch.int64, device=device)
    scale = 1.0 / math.sqrt(head_size)
    q_in, k_in = q.clone(), k.clone()

    out, state = chunk_gated_delta_rule(
        q,
        k,
        v,
        g,
        beta,
        scale=scale,
        cu_seqlens=cu_seqlens,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    assert torch.equal(q, q_in) and torch.equal(k, k_in)

    def l2n(x):
        return qk_l2norm(x.float()).to(x.dtype)

    ref_out, ref_state = chunk_gated_delta_rule(
        l2n(q),
        l2n(k),
        v,
        g,
        beta,
        scale=scale,
        cu_seqlens=cu_seqlens,
        output_final_state=True,
    )
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(state, ref_state, atol=1e-2, rtol=1e-2)


def test_prefill_rejects_head_size_above_resident_state():
    """head_size 256 needs four resident state tiles; Xe3p holds three."""
    if _backend_or_skip() != "xe3p":
        pytest.skip("the K <= 192 bound is Xe3p-specific")
    device = torch.device("xpu")
    total, H, K, V = 64, 2, 256, 128
    q = torch.randn(total, H, K, dtype=torch.bfloat16, device=device)
    k = torch.randn_like(q)
    v = torch.randn(total, H, V, dtype=torch.bfloat16, device=device)
    g = torch.ones(total, H, device=device)
    beta = torch.ones(total, H, device=device)
    cu_seqlens = torch.tensor([0, total], dtype=torch.int64, device=device)
    with pytest.raises(NotImplementedError, match="head_size must be <= 192"):
        chunk_gated_delta_rule(q, k, v, g, beta, cu_seqlens=cu_seqlens)


@pytest.mark.parametrize("missing", ["g", "beta"])
def test_prefill_rejects_missing_gate(missing: str):
    """No backend implements the all-ones gate fallbacks (DeltaNet / GLA modes),
    so the case grids above only run with both gates and this checks the guard."""
    _backend_or_skip()
    device = torch.device("xpu")
    total, H, K = 64, 2, 128
    q = torch.randn(total, H, K, dtype=torch.bfloat16, device=device)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    gates = {
        "g": torch.ones(total, H, device=device),
        "beta": torch.ones(total, H, device=device),
    }
    gates[missing] = None
    cu_seqlens = torch.tensor([0, total], dtype=torch.int64, device=device)
    with pytest.raises(NotImplementedError, match="g and beta are required"):
        chunk_gated_delta_rule(
            q, k, v, gates["g"], gates["beta"], cu_seqlens=cu_seqlens
        )


def test_prefill_rejects_gqa():
    """No backend implements GQA prefill (num_q_heads != num_k_heads), so the
    case grids above only list Hq == Hk heads and this checks the guard."""
    _backend_or_skip()
    device = torch.device("xpu")
    total, K = 64, 128
    q = torch.randn(total, 4, K, dtype=torch.bfloat16, device=device)
    k = torch.randn(total, 1, K, dtype=torch.bfloat16, device=device)
    v = torch.randn(total, 4, K, dtype=torch.bfloat16, device=device)
    g = torch.ones(total, 4, device=device)
    beta = torch.ones(total, 4, device=device)
    cu_seqlens = torch.tensor([0, total], dtype=torch.int64, device=device)
    with pytest.raises(NotImplementedError, match="GQA is not implemented"):
        chunk_gated_delta_rule(q, k, v, g, beta, cu_seqlens=cu_seqlens)


def test_prefill_xe3p_rejects_fp16():
    """Xe3p implements bf16 q/k/v only, so fp16 is not collected in the case
    grids on an Xe3p device (see _XE3P_UNSUPPORTED_GRIDS); this checks the guard."""
    _backend_or_skip()
    device = torch.device("xpu")
    total, H, K = 64, 2, 128
    q = torch.randn(total, H, K, dtype=torch.float16, device=device)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    g = torch.ones(total, H, device=device)
    beta = torch.ones(total, H, device=device)
    cu_seqlens = torch.tensor([0, total], dtype=torch.int64, device=device)
    with pytest.raises(NotImplementedError, match="only bfloat16 q/k/v is implemented"):
        chunk_gated_delta_rule(q, k, v, g, beta, cu_seqlens=cu_seqlens)


# ============================================================================
# Core prefill test helper
# ============================================================================


def _test_prefill_kernel(
    qkv_factory,
    dtype: str,
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    head_size: int,
    block_size: int,
    seq_lens: list[int],
    scale: float,
    alpha: bool,
    beta: bool,
    seed: int | None = None,
    state_dtype: torch.dtype = torch.float32,
    host_offsets: bool = False,
):
    _skip_unless_supported(
        _backend_or_skip(),
        dtype=dtype,
        num_q_heads=num_q_heads,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_size=head_size,
        seq_lens=seq_lens,
        alpha=alpha,
        beta=beta,
        state_dtype=state_dtype,
    )

    random.seed(seed)
    torch.random.manual_seed(seed)

    num_seqs = len(seq_lens)
    total_seqlen = sum(seq_lens)
    num_o_heads = max(num_q_heads, num_v_heads)
    num_sab_heads = max(num_q_heads, num_v_heads)

    dtype_torch = getattr(torch, dtype)
    kv_dtype = torch.float32
    device = torch.device("xpu")
    with device:
        q, k, v = qkv_factory(
            seq_lens, num_q_heads, num_k_heads, num_v_heads, head_size, dtype_torch
        )
        # l2 norm k to avoid numerical instability
        k = torch.nn.functional.normalize(k, p=2.0, dim=-1)
        cu_seq_lens = torch.tensor(exclusive_cumsum(seq_lens), dtype=torch.int64)
        alpha_t = _rand_gate(total_seqlen, num_sab_heads) if alpha else None
        beta_t = torch.rand(total_seqlen, num_sab_heads) if beta else None

    our_o = torch.empty(
        [total_seqlen, num_o_heads, head_size], dtype=dtype_torch, device=device
    )
    our_state = torch.empty(
        (num_seqs, num_sab_heads, head_size, head_size),
        dtype=state_dtype,
        device=device,
    )
    our_o.fill_(float("nan"))
    our_state.fill_(float("nan"))

    result = chunk_gated_delta_rule(
        q,
        k,
        v,
        g=alpha_t,
        beta=beta_t,
        scale=scale,
        initial_state=None,
        output_final_state=True,
        cu_seqlens=cu_seq_lens,
        cu_seqlens_cpu=cu_seq_lens.cpu() if host_offsets else None,
        output=our_o,
        output_state=our_state,
    )

    our_o, our_state = result
    torch.xpu.synchronize()

    # Transpose state to match reference layout
    our_state = our_state.transpose(-1, -2).to(kv_dtype)

    ref_o, ref_state = blockwise_delta_rule(
        q.float().cpu(),
        k.float().cpu(),
        v.float().cpu(),
        seq_lens,
        scale_factor=scale,
        alpha=alpha_t.cpu() if alpha_t is not None else None,
        beta=beta_t.cpu() if beta_t is not None else None,
        state_dtype=torch.float32,
    )
    ref_o = ref_o.to(dtype_torch).to(device)
    ref_state = ref_state.to(kv_dtype).to(device)

    if dtype_torch == torch.bfloat16:
        ref_o = ref_o.to(dtype_torch)
        atol_o = 1e-2
        rtol_o = 1e-2
        atol_kv = 5e-3
        rtol_kv = 1e-3
    else:
        atol_o = 1e-3
        rtol_o = 1e-3
        atol_kv = 1e-3
        rtol_kv = 1e-4

    # Low-precision state storage adds quantization error on the final state.
    if state_dtype == torch.bfloat16:
        atol_kv = max(atol_kv, 1e-2)
        rtol_kv = max(rtol_kv, 1e-2)
    elif state_dtype == torch.float16:
        atol_kv = max(atol_kv, 2e-3)
        rtol_kv = max(rtol_kv, 2e-3)

    torch.testing.assert_close(our_o, ref_o, atol=atol_o, rtol=rtol_o)
    torch.testing.assert_close(our_state, ref_state, atol=atol_kv, rtol=rtol_kv)


# ============================================================================
# Basic prefill tests
# ============================================================================


_SP = SCOPE_PARAMS["test_prefill_kernel_basic"]


@pytest.mark.parametrize("beta", _SP["beta"])
@pytest.mark.parametrize("alpha", _SP["alpha"])
@pytest.mark.parametrize("scale", _SP["scale"])
@pytest.mark.parametrize("head_size", _SP["head_size"])
@pytest.mark.parametrize(
    "num_q_heads, num_k_heads, num_v_heads",
    _SP["num_q_heads, num_k_heads, num_v_heads"],
)
@pytest.mark.parametrize("seq_lens", _SP["seq_lens"])
@pytest.mark.parametrize("block_size", _SP["block_size"])
@pytest.mark.parametrize("dtype", _SP["dtype"])
def test_prefill_kernel_basic(
    dtype: str,
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    head_size: int,
    block_size: int,
    seq_lens: list[int],
    scale: float | str,
    alpha: bool,
    beta: bool,
    seed: int = int(os.environ.get("SEED", "0")),
):
    scale = 1.0 / math.sqrt(head_size) if scale == "auto" else scale
    _test_prefill_kernel(
        gen_qkv,
        dtype,
        num_q_heads,
        num_k_heads,
        num_v_heads,
        head_size,
        block_size,
        seq_lens,
        scale,
        alpha,
        beta,
        seed,
    )


_SP = SCOPE_PARAMS["test_prefill_head_ratios_match_reference"]


@pytest.mark.parametrize("seq_lens", _SP["seq_lens"])
@pytest.mark.parametrize(
    "num_q_heads, num_k_heads, num_v_heads",
    _SP["num_q_heads, num_k_heads, num_v_heads"],
)
def test_prefill_head_ratios_match_reference(
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    seq_lens: list[int],
    seed: int = int(os.environ.get("SEED", "0")),
):
    """K = V = 128 at the V/K ratios 2, 3, 4 and 8 of the single launch,
    against the reference. These calls have no initial state, so on Xe3p the
    adapter runs them on the two launches; test_gdn_prefill_single_launch.py
    holds the single launch to the reference at these ratios."""
    head_size = 128
    _test_prefill_kernel(
        gen_qkv,
        "bfloat16",
        num_q_heads,
        num_k_heads,
        num_v_heads,
        head_size,
        64,
        seq_lens,
        1.0 / math.sqrt(head_size),
        True,
        True,
        seed,
    )


# ============================================================================
# Non-full block prefill tests (tail block handling)
# ============================================================================


_SP = SCOPE_PARAMS["test_prefill_kernel_nonfull"]


@pytest.mark.parametrize("beta", _SP["beta"])
@pytest.mark.parametrize("alpha", _SP["alpha"])
@pytest.mark.parametrize("scale", _SP["scale"])
@pytest.mark.parametrize("head_size", _SP["head_size"])
@pytest.mark.parametrize(
    "num_q_heads, num_k_heads, num_v_heads",
    _SP["num_q_heads, num_k_heads, num_v_heads"],
)
@pytest.mark.parametrize("seq_lens", _SP["seq_lens"])
@pytest.mark.parametrize("block_size", _SP["block_size"])
@pytest.mark.parametrize("dtype", _SP["dtype"])
def test_prefill_kernel_nonfull(
    dtype: str,
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    head_size: int,
    block_size: int,
    seq_lens: list[int],
    scale: float | str,
    alpha: bool,
    beta: bool,
    seed: int = int(os.environ.get("SEED", "0")),
):
    scale = 1.0 / math.sqrt(head_size) if scale == "auto" else scale
    _test_prefill_kernel(
        gen_qkv,
        dtype,
        num_q_heads,
        num_k_heads,
        num_v_heads,
        head_size,
        block_size,
        seq_lens,
        scale,
        alpha,
        beta,
        seed,
    )


# ============================================================================
# State dtype tests (fp32 / fp16 / bf16 ssm_state storage)
# ============================================================================


_SP = SCOPE_PARAMS["test_prefill_kernel_state_dtype"]


@pytest.mark.parametrize("state_dtype", _SP["state_dtype"])
@pytest.mark.parametrize("dtype", _SP["dtype"])
@pytest.mark.parametrize(
    "num_q_heads, num_k_heads, num_v_heads",
    _SP["num_q_heads, num_k_heads, num_v_heads"],
)
@pytest.mark.parametrize("seq_lens", _SP["seq_lens"])
def test_prefill_kernel_state_dtype(
    dtype: str,
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    seq_lens: list[int],
    state_dtype: torch.dtype,
    seed: int = int(os.environ.get("SEED", "0")),
):
    _test_prefill_kernel(
        gen_qkv,
        dtype,
        num_q_heads,
        num_k_heads,
        num_v_heads,
        head_size=128,
        block_size=64,
        seq_lens=seq_lens,
        scale=1.0,
        alpha=True,
        beta=True,
        seed=seed,
        state_dtype=state_dtype,
    )


# ============================================================================
# Tiny-prefill route and the context-parallel split (csrc/gdn/xe_3)
# ============================================================================

_RECURRENT_MAX_T_ENV = "DEEPKLOX_GDN_PREFILL_RECURRENT_MAX_T"
_TINY_ROUTE_CHILD_ENV = "DEEPKLOX_GDN_TINY_ROUTE_CHILD"
# The op's default tiny-route cutoffs (prefill_recurrent_max_tokens in
# csrc/gdn/xe_3/gdn_prefill_xe3.cpp): up to _TINY_ROUTE_TOTAL_HEADS_BUCKETS[i]
# total v heads (sequences x v heads) take at most the i-th entry's tokens per
# sequence, the last entry every larger count. Keyed by (fused gating, chunked
# path takes the single launch, has an initial state), per state dtype.
_TINY_ROUTE_TOTAL_HEADS_BUCKETS = (32, 64, 128, 256, 512, 1024, 2048, 4096)
_TINY_ROUTE_FP32_STATE_MAX_TOKENS = {
    (True, True, True): (3, 3, 3, 6, 4, 4, 4, 4, 4),
    (True, False, True): (12, 7, 7, 9, 6, 2, 7, 8, 8),
    (True, False, False): (11, 6, 7, 10, 8, 6, 6, 5, 1),
    (False, False, True): (15, 8, 7, 9, 7, 7, 9, 9, 10),
    (False, False, False): (14, 8, 8, 10, 8, 6, 7, 6, 6),
}
_TINY_ROUTE_BF16_STATE_MAX_TOKENS = {
    (True, True, True): (8, 8, 8, 9, 8, 8, 8, 8, 8),
    (True, False, True): (14, 8, 8, 11, 9, 8, 8, 8, 8),
    (True, False, False): (13, 8, 8, 11, 8, 8, 8, 8, 8),
    (False, False, True): (14, 8, 8, 12, 10, 9, 9, 9, 9),
    (False, False, False): (14, 8, 8, 12, 9, 8, 8, 8, 8),
}


def _tiny_route_max_tokens(
    num_seqs,
    num_v_heads,
    fused_gating,
    single_launch,
    has_initial_state,
    state_dtype=torch.float32,
):
    """The default cutoff for this many sequences and v heads per sequence."""
    bucket = sum(num_seqs * num_v_heads > b for b in _TINY_ROUTE_TOTAL_HEADS_BUCKETS)
    tables = (
        _TINY_ROUTE_BF16_STATE_MAX_TOKENS
        if state_dtype == torch.bfloat16
        else _TINY_ROUTE_FP32_STATE_MAX_TOKENS
    )
    return tables[(fused_gating, single_launch, has_initial_state)][bucket]


def _known_max_seqlen(lengths, host_offsets: bool):
    """The longest sequence the op knows for tiny-prefill routing, or None:
    one sequence is its own length; a batch needs host offsets and no empty
    sequence."""
    if len(lengths) == 1:
        return lengths[0]
    if not host_offsets or min(lengths) < 1:
        return None
    return max(lengths)


# Kernel names of the tiny (MTP) route and of the prefill kernels, the v2
# prefill kernels (GdnPrefillFullChip / MidBatch / SmallBatch) included.
_TINY_ROUTE_KERNELS = ("RecurrentGdn", "MtpRowMajorKernel", "MtpChunkF32Kernel")
_PREFILL_ROUTE_KERNELS = (
    "ChunkFwdOKernel",
    "ChunkComputeAO2InvKernel",
    "SingleLaunchPrefillKernel",
    "GdnPrefill",
)


def _assert_took_route(run, takes_tiny_route: bool):
    """Check from the profiled XPU kernel names which route ``run`` (one prefill
    call) takes: an MTP kernel on the tiny route, the chunk or single-launch
    prefill kernels otherwise. Returns ``run``'s result. A build whose profiler
    records no XPU kernels leaves the route unchecked, with a warning."""
    if os.environ.get(_RECURRENT_MAX_T_ENV):
        return run()  # The cutoff is overridden; the expected route is unknown.
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.XPU]) as prof:
        result = run()
        torch.xpu.synchronize()
    names = {
        e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.XPU
    }
    if not names:
        warnings.warn("the profiler records no XPU kernels; the route is not checked")
        return result
    ran_tiny = any(k in n for n in names for k in _TINY_ROUTE_KERNELS)
    ran_prefill = any(k in n for n in names for k in _PREFILL_ROUTE_KERNELS)
    route = "the tiny (MTP) route" if takes_tiny_route else "the prefill kernels"
    assert (ran_tiny, ran_prefill) == (takes_tiny_route, not takes_tiny_route), (
        f"expected {route}; kernels: {sorted(names)}"
    )
    return result


def test_prefill_tiny_route_child():
    """The body of test_prefill_tiny_prefills_take_either_path, run only in its
    child process: the route cutoff is read once per process."""
    if os.environ.get(_TINY_ROUTE_CHILD_ENV) != "1":
        pytest.skip(
            "runs only as the child of test_prefill_tiny_prefills_take_either_path"
        )
    for seq_lens in ([3], [1, 4, 2, 3], [4, 4]):
        _test_prefill_kernel(
            gen_qkv,
            "bfloat16",
            4,
            4,
            8,
            128,
            64,
            seq_lens,
            128**-0.5,
            True,
            True,
            seed=0,
            host_offsets=True,
        )


def _run_child_test(child_test: str, env_var: str, value: str, child_env: str) -> None:
    """Run ``child_test`` from this file in a child process with ``env_var`` set
    to ``value``: the op reads such knobs once per process. A child that
    skipped skips the caller."""
    env = dict(os.environ, **{env_var: value, child_env: "1"})
    # The child imports deepklox as this process did: with -P (Python 3.11+) only
    # when this run has it, so the installed wheel stays ahead of the source tree.
    safe_path = ["-P"] if getattr(sys.flags, "safe_path", False) else []
    child = subprocess.run(
        [
            sys.executable,
            *safe_path,
            "-m",
            "pytest",
            "--import-mode=append",
            "-q",
            "-p",
            "no:cacheprovider",
            f"{os.path.abspath(__file__)}::{child_test}",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    if child.returncode == 0 and re.search(r"\b1 skipped\b", child.stdout):
        pytest.skip(f"child with {env_var}={value} skipped:\n{child.stdout[-1000:]}")
    assert child.returncode == 0 and re.search(r"\b1 passed\b", child.stdout), (
        f"child with {env_var}={value}:\n{child.stdout[-3000:]}\n{child.stderr[-2000:]}"
    )


@pytest.mark.parametrize("cutoff", ["0", "64"])
def test_prefill_tiny_prefills_take_either_path(cutoff: str):
    """Prefills of at most DEEPKLOX_GDN_PREFILL_RECURRENT_MAX_T tokens per
    sequence (default 4) run on the MTP kernel instead of the two chunk
    launches. The cutoff is read once per process, so each path runs in a child:
    0 keeps these tiny prefills on the chunk kernels, 64 sends them (K=128, fp32
    state, offsets on the host) through the MTP kernel. Both must match the
    reference."""
    _backend_or_skip()
    _run_child_test(
        "test_prefill_tiny_route_child",
        _RECURRENT_MAX_T_ENV,
        cutoff,
        _TINY_ROUTE_CHILD_ENV,
    )


def test_prefill_context_parallel_split_matches_reference():
    """Hk2/Hv4 over one 16K-token sequence: launch 2's grid (B * Hv * V/64 = 8
    work-groups) fills at most an eighth of a resident wave on any part with 16
    or more XeCores, and the sequence holds 256 chunks, so the adapter's
    automatic rule (fwd_o_segments with cp_segments 0) splits launch 2 in two on
    Xe3.5. The split result must still match the reference. (The served Hk4/Hv12
    shape, 24 work-groups, no longer splits: two segments are slower there.)"""
    _test_prefill_kernel(
        gen_qkv,
        "bfloat16",
        2,
        2,
        4,
        128,
        64,
        [16384],
        128**-0.5,
        True,
        True,
        seed=0,
    )


# ============================================================================
# Chunked prefill test (two-pass with state continuation)
# ============================================================================


def _test_chunked_prefill(
    qkv_factory,
    dtype: str,
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    head_size: int,
    block_size: int,
    seq_lens1: list[int],
    seq_lens2: list[int],
    scale: float,
    alpha: bool,
    beta: bool,
    seed: int | None = None,
):
    _skip_unless_supported(
        _backend_or_skip(),
        dtype=dtype,
        num_q_heads=num_q_heads,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_size=head_size,
        seq_lens=seq_lens1 + seq_lens2,
        alpha=alpha,
        beta=beta,
        extra=len(seq_lens1) == len(seq_lens2),
    )

    random.seed(seed)
    torch.random.manual_seed(seed)

    num_seqs = len(seq_lens1)
    assert num_seqs == len(seq_lens2)
    total_seqlen1 = sum(seq_lens1)
    total_seqlen2 = sum(seq_lens2)
    num_o_heads = max(num_q_heads, num_v_heads)
    num_sab_heads = max(num_q_heads, num_v_heads)

    dtype_torch = getattr(torch, dtype)
    kv_dtype = torch.float32
    device = torch.device("xpu")
    with device:
        q1, k1, v1 = qkv_factory(
            seq_lens1, num_q_heads, num_k_heads, num_v_heads, head_size, dtype_torch
        )
        q2, k2, v2 = qkv_factory(
            seq_lens2, num_q_heads, num_k_heads, num_v_heads, head_size, dtype_torch
        )
        k1 = torch.nn.functional.normalize(k1, p=2.0, dim=-1)
        k2 = torch.nn.functional.normalize(k2, p=2.0, dim=-1)
        cu_seq_lens1 = torch.tensor(exclusive_cumsum(seq_lens1), dtype=torch.int64)
        cu_seq_lens2 = torch.tensor(exclusive_cumsum(seq_lens2), dtype=torch.int64)
        alpha1 = _rand_gate(total_seqlen1, num_sab_heads) if alpha else None
        alpha2 = _rand_gate(total_seqlen2, num_sab_heads) if alpha else None
        beta1 = torch.rand(total_seqlen1, num_sab_heads) if beta else None
        beta2 = torch.rand(total_seqlen2, num_sab_heads) if beta else None

    our_o1 = torch.empty(
        [total_seqlen1, num_o_heads, head_size], dtype=dtype_torch, device=device
    )
    our_o2 = torch.empty(
        [total_seqlen2, num_o_heads, head_size], dtype=dtype_torch, device=device
    )
    our_state1 = torch.empty(
        (num_seqs, num_sab_heads, head_size, head_size),
        dtype=torch.float32,
        device=device,
    )
    our_state2 = torch.empty(
        (num_seqs, num_sab_heads, head_size, head_size),
        dtype=torch.float32,
        device=device,
    )

    # First pass
    chunk_gated_delta_rule(
        q1,
        k1,
        v1,
        g=alpha1,
        beta=beta1,
        scale=scale,
        initial_state=None,
        output_final_state=True,
        cu_seqlens=cu_seq_lens1,
        output=our_o1,
        output_state=our_state1,
    )
    # Second pass (using state from first pass as initial_state)
    chunk_gated_delta_rule(
        q2,
        k2,
        v2,
        g=alpha2,
        beta=beta2,
        scale=scale,
        initial_state=our_state1,
        output_final_state=True,
        cu_seqlens=cu_seq_lens2,
        output=our_o2,
        output_state=our_state2,
    )
    our_state = our_state2

    torch.xpu.synchronize()
    our_state = our_state.transpose(-1, -2)

    # Build concatenated reference
    def concat_varlen(t1, cu1, t2, cu2):
        output = []
        for i in range(cu1.size(0) - 1):
            s1, e1 = cu1[i], cu1[i + 1]
            s2, e2 = cu2[i], cu2[i + 1]
            output.append(t1[s1:e1])
            output.append(t2[s2:e2])
        return torch.concat(output)

    cu1_cpu = cu_seq_lens1.cpu()
    cu2_cpu = cu_seq_lens2.cpu()
    our_o = concat_varlen(our_o1, cu1_cpu, our_o2, cu2_cpu)

    q = concat_varlen(q1, cu1_cpu, q2, cu2_cpu)
    k = concat_varlen(k1, cu1_cpu, k2, cu2_cpu)
    v = concat_varlen(v1, cu1_cpu, v2, cu2_cpu)
    alpha_cat = concat_varlen(alpha1, cu1_cpu, alpha2, cu2_cpu) if alpha else None
    beta_cat = concat_varlen(beta1, cu1_cpu, beta2, cu2_cpu) if beta else None

    seq_lens = [a + b for a, b in zip(seq_lens1, seq_lens2, strict=True)]

    ref_o, ref_state = blockwise_delta_rule(
        q.float().cpu(),
        k.float().cpu(),
        v.float().cpu(),
        seq_lens,
        scale_factor=scale,
        alpha=alpha_cat.cpu() if alpha_cat is not None else None,
        beta=beta_cat.cpu() if beta_cat is not None else None,
        state_dtype=torch.float32,
    )
    ref_state = ref_state.to(kv_dtype).to(device)

    if dtype_torch == torch.bfloat16:
        ref_o = ref_o.to(dtype_torch).to(device)
        atol_o = 1e-2
        rtol_o = 1e-2
        atol_kv = 5e-3
        rtol_kv = 1e-3
    else:
        ref_o = ref_o.to(dtype_torch).to(device)
        atol_o = 2e-3
        rtol_o = 1e-3
        atol_kv = 1e-3
        rtol_kv = 1e-4

    torch.testing.assert_close(our_o, ref_o, atol=atol_o, rtol=rtol_o)
    torch.testing.assert_close(our_state, ref_state, atol=atol_kv, rtol=rtol_kv)


_SP = SCOPE_PARAMS["test_chunked_prefill"]


@pytest.mark.parametrize("beta", _SP["beta"])
@pytest.mark.parametrize("alpha", _SP["alpha"])
@pytest.mark.parametrize("scale", _SP["scale"])
@pytest.mark.parametrize("head_size", _SP["head_size"])
@pytest.mark.parametrize(
    "num_q_heads, num_k_heads, num_v_heads",
    _SP["num_q_heads, num_k_heads, num_v_heads"],
)
@pytest.mark.parametrize("seq_lens1, seq_lens2", _SP["seq_lens1, seq_lens2"])
@pytest.mark.parametrize("block_size", _SP["block_size"])
@pytest.mark.parametrize("dtype", _SP["dtype"])
def test_chunked_prefill(
    dtype: str,
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    head_size: int,
    block_size: int,
    seq_lens1: list[int],
    seq_lens2: list[int],
    scale: float | str,
    alpha: bool,
    beta: bool,
    seed: int = int(os.environ.get("SEED", "0")),
):
    scale = 1.0 / math.sqrt(head_size) if scale == "auto" else scale
    _test_chunked_prefill(
        gen_qkv,
        dtype,
        num_q_heads,
        num_k_heads,
        num_v_heads,
        head_size,
        block_size,
        seq_lens1,
        seq_lens2,
        scale,
        alpha,
        beta,
        seed,
    )


# ============================================================================
# 1-token prefill tests (decode-as-prefill path)
# ============================================================================


_SP = SCOPE_PARAMS["test_prefill_kernel_1token"]


@pytest.mark.parametrize(
    "num_q_heads, num_k_heads, num_v_heads",
    _SP["num_q_heads, num_k_heads, num_v_heads"],
)
@pytest.mark.parametrize("dtype", _SP["dtype"])
@pytest.mark.parametrize("seq_lens", _SP["seq_lens"])
def test_prefill_kernel_1token(
    dtype: str,
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    seq_lens: list[int],
    seed: int = int(os.environ.get("SEED", "0")),
):
    """Validate 1-token prefill sequences (used when vLLM reclassifies decodes
    as prefills under speculative decoding)."""
    _test_prefill_kernel(
        gen_qkv,
        dtype,
        num_q_heads,
        num_k_heads,
        num_v_heads,
        head_size=128,
        block_size=64,
        seq_lens=seq_lens,
        scale=1.0,
        alpha=True,
        beta=True,
        seed=seed,
    )


_SP = SCOPE_PARAMS["test_prefill_kernel_tiny_batch_host_offsets"]


@pytest.mark.parametrize(
    "num_q_heads, num_k_heads, num_v_heads",
    _SP["num_q_heads, num_k_heads, num_v_heads"],
)
@pytest.mark.parametrize("dtype", _SP["dtype"])
@pytest.mark.parametrize("seq_lens", _SP["seq_lens"])
def test_prefill_kernel_tiny_batch_host_offsets(
    dtype: str,
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    seq_lens: list[int],
    seed: int = int(os.environ.get("SEED", "0")),
):
    """1-7-token prefills with host offsets (cu_seqlens_cpu). On Xe3p up to 6
    tokens per sequence take the recurrent (MTP) route for one or two sequences,
    up to 4 for more. A batch needs the host lengths for it; without them it
    stays on the chunked path, so this is the batched route's only coverage."""
    _test_prefill_kernel(
        gen_qkv,
        dtype,
        num_q_heads,
        num_k_heads,
        num_v_heads,
        head_size=128,
        block_size=64,
        seq_lens=seq_lens,
        scale=1.0,
        alpha=True,
        beta=True,
        seed=seed,
        host_offsets=True,
    )


# ============================================================================
# Mixed-batch initial-state tests (per-sequence pool indices, some fresh)
# ============================================================================


def _test_prefill_mixed_initial_state(
    qkv_factory,
    dtype: str,
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    warm_lens: list[int],
    main_lens: list[int],
    valid_mask: list[bool],
    seed: int | None = None,
    main_kernel_names: set[str] | None = None,
    head_size: int = 128,
    host_offsets: bool = False,
):
    """A single prefill batch where some sequences carry an initial state from a
    pool (``initial_state_indices >= 0``) and others start fresh
    (``initial_state_indices == -1``). This is the FlashInfer/vLLM mixed-batch
    pattern: reclassified decodes read history, brand-new prefills do not.
    ``main_kernel_names``, when given, receives the names of the device kernels
    the main pass launches.
    ``host_offsets`` passes ``cu_seqlens_cpu`` to the main pass only."""
    _skip_unless_supported(
        _backend_or_skip(),
        dtype=dtype,
        num_q_heads=num_q_heads,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_size=head_size,
        seq_lens=warm_lens + main_lens,
    )

    num_seqs = len(main_lens)
    assert num_seqs == len(warm_lens) == len(valid_mask)
    num_o_heads = max(num_q_heads, num_v_heads)
    num_sab_heads = max(num_q_heads, num_v_heads)

    dtype_torch = getattr(torch, dtype)
    device = torch.device("xpu")
    random.seed(seed)
    torch.random.manual_seed(seed)

    with device:
        qw, kw, vw = qkv_factory(
            warm_lens, num_q_heads, num_k_heads, num_v_heads, head_size, dtype_torch
        )
        qm, km, vm = qkv_factory(
            main_lens, num_q_heads, num_k_heads, num_v_heads, head_size, dtype_torch
        )
        kw = torch.nn.functional.normalize(kw, p=2.0, dim=-1)
        km = torch.nn.functional.normalize(km, p=2.0, dim=-1)
        cu_w = torch.tensor(exclusive_cumsum(warm_lens), dtype=torch.int64)
        cu_m = torch.tensor(exclusive_cumsum(main_lens), dtype=torch.int64)
        total_w = sum(warm_lens)
        total_m = sum(main_lens)
        aw = _rand_gate(total_w, num_sab_heads)
        am = _rand_gate(total_m, num_sab_heads)
        bw = torch.rand(total_w, num_sab_heads)
        bm = torch.rand(total_m, num_sab_heads)

    # Warmup pass: produce a real per-sequence state to serve as the pool.
    pool = torch.empty(
        (num_seqs, num_sab_heads, head_size, head_size),
        dtype=torch.float32,
        device=device,
    )
    warm_o = torch.empty(
        (total_w, num_o_heads, head_size), dtype=dtype_torch, device=device
    )
    chunk_gated_delta_rule(
        qw,
        kw,
        vw,
        g=aw,
        beta=bw,
        scale=1.0,
        initial_state=None,
        output_final_state=True,
        cu_seqlens=cu_w,
        output=warm_o,
        output_state=pool,
    )

    # Main pass: seq i reads pool slot i when valid, else -1 (fresh).
    indices = torch.tensor(
        [i if valid_mask[i] else -1 for i in range(num_seqs)],
        dtype=torch.int32,
        device=device,
    )
    main_o = torch.empty(
        (total_m, num_o_heads, head_size), dtype=dtype_torch, device=device
    )
    main_state = torch.empty(
        (num_seqs, num_sab_heads, head_size, head_size),
        dtype=torch.float32,
        device=device,
    )

    def main_pass():
        chunk_gated_delta_rule(
            qm,
            km,
            vm,
            g=am,
            beta=bm,
            scale=1.0,
            initial_state=pool,
            initial_state_indices=indices,
            output_final_state=True,
            cu_seqlens=cu_m,
            cu_seqlens_cpu=cu_m.cpu() if host_offsets else None,
            output=main_o,
            output_state=main_state,
        )
        torch.xpu.synchronize()

    if main_kernel_names is None:
        main_pass()
    else:
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.XPU]) as prof:
            main_pass()
        main_kernel_names.update(e.name for e in prof.events())
    our_state = main_state.transpose(-1, -2)

    # Reference: for a valid seq, the ground truth is a single sequence formed by
    # concatenating (warmup tokens ++ main tokens); for a fresh seq it is just
    # the main tokens. Run the reference over the concatenation of all such
    # per-seq sequences, then slice out the main portion / final state.
    cu_w_cpu = cu_w.cpu()
    cu_m_cpu = cu_m.cpu()

    def wslice(t):
        return [t[cu_w_cpu[i] : cu_w_cpu[i + 1]] for i in range(num_seqs)]

    def mslice(t):
        return [t[cu_m_cpu[i] : cu_m_cpu[i + 1]] for i in range(num_seqs)]

    qw_s, kw_s, vw_s = wslice(qw), wslice(kw), wslice(vw)
    aw_s, bw_s = wslice(aw), wslice(bw)
    qm_s, km_s, vm_s = mslice(qm), mslice(km), mslice(vm)
    am_s, bm_s = mslice(am), mslice(bm)

    ref_q, ref_k, ref_v, ref_a, ref_b = [], [], [], [], []
    ref_lens: list[int] = []
    main_starts_in_ref: list[int] = []
    running = 0
    for i in range(num_seqs):
        if valid_mask[i]:
            ref_q.append(torch.cat([qw_s[i], qm_s[i]]))
            ref_k.append(torch.cat([kw_s[i], km_s[i]]))
            ref_v.append(torch.cat([vw_s[i], vm_s[i]]))
            ref_a.append(torch.cat([aw_s[i], am_s[i]]))
            ref_b.append(torch.cat([bw_s[i], bm_s[i]]))
            ref_lens.append(warm_lens[i] + main_lens[i])
            main_starts_in_ref.append(running + warm_lens[i])
        else:
            ref_q.append(qm_s[i])
            ref_k.append(km_s[i])
            ref_v.append(vm_s[i])
            ref_a.append(am_s[i])
            ref_b.append(bm_s[i])
            ref_lens.append(main_lens[i])
            main_starts_in_ref.append(running)
        running += ref_lens[-1]

    ref_q = torch.cat(ref_q).float().cpu()
    ref_k = torch.cat(ref_k).float().cpu()
    ref_v = torch.cat(ref_v).float().cpu()
    ref_a = torch.cat(ref_a).cpu()
    ref_b = torch.cat(ref_b).cpu()

    ref_o_full, ref_state = blockwise_delta_rule(
        ref_q,
        ref_k,
        ref_v,
        ref_lens,
        scale_factor=1.0,
        alpha=ref_a,
        beta=ref_b,
        state_dtype=torch.float32,
    )

    # Re-pack the main portion of the reference output into main-token order.
    ref_main_o = torch.empty((total_m, num_o_heads, head_size), dtype=torch.float32)
    for i in range(num_seqs):
        start = main_starts_in_ref[i]
        ref_main_o[cu_m_cpu[i] : cu_m_cpu[i + 1]] = ref_o_full[
            start : start + main_lens[i]
        ]

    ref_main_o = ref_main_o.to(dtype_torch).to(device)
    ref_state = ref_state.to(device)

    if dtype_torch == torch.bfloat16:
        atol_o, rtol_o, atol_kv, rtol_kv = 2e-2, 2e-2, 1e-2, 1e-2
    else:
        atol_o, rtol_o, atol_kv, rtol_kv = 2e-3, 2e-3, 2e-3, 2e-3

    torch.testing.assert_close(main_o, ref_main_o, atol=atol_o, rtol=rtol_o)
    torch.testing.assert_close(our_state, ref_state, atol=atol_kv, rtol=rtol_kv)


_SP = SCOPE_PARAMS["test_prefill_mixed_initial_state"]


@pytest.mark.parametrize(
    "num_q_heads, num_k_heads, num_v_heads",
    _SP["num_q_heads, num_k_heads, num_v_heads"],
)
@pytest.mark.parametrize("dtype", _SP["dtype"])
@pytest.mark.parametrize(
    "warm_lens, main_lens, valid_mask",
    _SP["warm_lens, main_lens, valid_mask"],
)
def test_prefill_mixed_initial_state(
    dtype: str,
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    warm_lens: list[int],
    main_lens: list[int],
    valid_mask: list[bool],
    seed: int = int(os.environ.get("SEED", "0")),
):
    _test_prefill_mixed_initial_state(
        gen_qkv,
        dtype,
        num_q_heads,
        num_k_heads,
        num_v_heads,
        warm_lens,
        main_lens,
        valid_mask,
        seed,
    )


_SP = SCOPE_PARAMS["test_prefill_tiny_batch_carries_initial_state"]


@pytest.mark.parametrize(
    "num_q_heads, num_k_heads, num_v_heads",
    _SP["num_q_heads, num_k_heads, num_v_heads"],
)
@pytest.mark.parametrize("dtype", _SP["dtype"])
@pytest.mark.parametrize("head_size", _SP["head_size"])
@pytest.mark.parametrize(
    "warm_lens, main_lens, valid_mask",
    _SP["warm_lens, main_lens, valid_mask"],
)
def test_prefill_tiny_batch_carries_initial_state(
    dtype: str,
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    head_size: int,
    warm_lens: list[int],
    main_lens: list[int],
    valid_mask: list[bool],
    seed: int = int(os.environ.get("SEED", "0")),
):
    """1-4-token prefills that continue a sequence from a state pool, with host
    offsets. On Xe3p this is the recurrent (MTP) route with an initial state,
    which no other prefill test reaches."""
    _test_prefill_mixed_initial_state(
        gen_qkv,
        dtype,
        num_q_heads,
        num_k_heads,
        num_v_heads,
        warm_lens,
        main_lens,
        valid_mask,
        seed,
        head_size=head_size,
        host_offsets=True,
    )


# ============================================================================
# State checkpoint tests
# ============================================================================


def _checkpoint_cu_starts(seq_lens: list[int], every: int) -> list[int]:
    """FlashInfer's layout: len // every checkpoint rows per sequence."""
    cu_starts = [0]
    for seq_len in seq_lens:
        cu_starts.append(cu_starts[-1] + seq_len // every)
    return cu_starts


def _chunked_final_state(q, k, v, g, beta, scale, **kwargs):
    """The final state of one sequence on the two chunked launches.

    A checkpoint at its last token keeps the call off the tiny-prefill route,
    and one sequence at these tests' head counts does not fill the device for
    the single launch; both round differently.
    """
    seq_len = q.size(0)
    assert seq_len % _CHUNK_SIZE == 0
    device = q.device
    row = torch.empty(
        1,
        max(q.size(1), v.size(1)),
        v.size(2),
        q.size(2),
        dtype=torch.float32,
        device=device,
    )
    _, state = chunk_gated_delta_rule(
        q,
        k,
        v,
        g=g,
        beta=beta,
        scale=scale,
        output_final_state=True,
        cu_seqlens=torch.tensor([0, seq_len], dtype=torch.int64, device=device),
        state_checkpoints=row,
        checkpoint_cu_starts=torch.tensor([0, 1], dtype=torch.int64, device=device),
        checkpoint_every_n_tokens=seq_len,
        **kwargs,
    )
    # The checkpoint at the last token is the final state, before its rounding.
    torch.testing.assert_close(row.to(state.dtype), state, atol=0, rtol=0)
    return row[0]


def _state_ref_atol(ref: torch.Tensor) -> float:
    # Each chunk rounds its product operands to bf16 (2^-9); the error scales
    # with max|S|.
    return 8 * 2**-9 * ref.abs().max().item()


def _test_checkpoint(
    qkv_factory,
    dtype: str,
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    head_size: int,
    seq_lens: list[int],
    scale: float,
    checkpoint_every_n_tokens: int,
    seed: int | None = None,
):
    """Every checkpoint matches its prefix's final state on the chunked
    kernels, and the fp32 reference's; the output and final state match an
    uncheckpointed call, and no other row is written."""
    _backend_or_skip()

    random.seed(seed)
    torch.random.manual_seed(seed)

    num_seqs = len(seq_lens)
    total_seqlen = sum(seq_lens)
    num_o_heads = max(num_q_heads, num_v_heads)
    num_sab_heads = max(num_q_heads, num_v_heads)

    dtype_torch = getattr(torch, dtype)
    device = torch.device("xpu")

    with device:
        q, k, v = qkv_factory(
            seq_lens, num_q_heads, num_k_heads, num_v_heads, head_size, dtype_torch
        )
        k = torch.nn.functional.normalize(k, p=2.0, dim=-1)
        cu_seq_lens = torch.tensor(exclusive_cumsum(seq_lens), dtype=torch.int64)
        alpha_t = _rand_gate(total_seqlen, num_sab_heads)
        beta_t = torch.rand(total_seqlen, num_sab_heads)

    ckpt_cu_starts = _checkpoint_cu_starts(seq_lens, checkpoint_every_n_tokens)
    checkpoint_cu_starts = torch.tensor(
        ckpt_cu_starts, dtype=torch.int64, device=device
    )

    our_o = torch.empty(
        [total_seqlen, num_o_heads, head_size], dtype=dtype_torch, device=device
    )
    our_state = torch.empty(
        (num_seqs, num_sab_heads, head_size, head_size),
        dtype=torch.float32,
        device=device,
    )
    # One spare row past the last checkpoint, which must stay unwritten.
    state_checkpoints = torch.full(
        (ckpt_cu_starts[-1] + 1, num_sab_heads, head_size, head_size),
        float("nan"),
        dtype=torch.float32,
        device=device,
    )

    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.XPU]) as prof:
        chunk_gated_delta_rule(
            q,
            k,
            v,
            g=alpha_t,
            beta=beta_t,
            scale=scale,
            initial_state=None,
            output_final_state=True,
            cu_seqlens=cu_seq_lens,
            output=our_o,
            output_state=our_state,
            state_checkpoints=state_checkpoints[:-1],
            checkpoint_cu_starts=checkpoint_cu_starts,
            checkpoint_every_n_tokens=checkpoint_every_n_tokens,
        )
        torch.xpu.synchronize()
    # The rows are held to their route's prefix states at 1e-5 below, so the
    # call must run either SmallBatch or the two launches (not single launch).
    names = {e.name for e in prof.events()}
    smallbatch = any("GdnPrefillSmallBatchP2Kernel" in n for n in names)
    assert smallbatch or any(_FWD_O_KERNEL in n for n in names), sorted(names)[:20]
    assert not any("SingleLaunchPrefillKernel" in n for n in names), sorted(names)[:20]
    plain_o, plain_state = chunk_gated_delta_rule(
        q,
        k,
        v,
        g=alpha_t,
        beta=beta_t,
        scale=scale,
        initial_state=None,
        output_final_state=True,
        cu_seqlens=cu_seq_lens,
    )
    torch.xpu.synchronize()

    assert not state_checkpoints[:-1].isnan().any()
    assert state_checkpoints[-1].isnan().all()
    if smallbatch:
        assert torch.equal(our_o, plain_o)
        assert torch.equal(our_state, plain_state)
    else:
        # The uncheckpointed call may take the single launch or v2 prefill,
        # which rounds to bf16 at other points.
        torch.testing.assert_close(our_o, plain_o, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(our_state, plain_state, atol=1e-3, rtol=1e-3)

    seq_offset = exclusive_cumsum(seq_lens)
    for seq_idx in range(num_seqs):
        seq_start = seq_offset[seq_idx]
        for ckpt_idx in range(ckpt_cu_starts[seq_idx + 1] - ckpt_cu_starts[seq_idx]):
            prefix_len = (ckpt_idx + 1) * checkpoint_every_n_tokens
            prefix = slice(seq_start, seq_start + prefix_len)
            actual_ckpt = state_checkpoints[ckpt_cu_starts[seq_idx] + ckpt_idx]
            msg = f"seq={seq_idx}, ckpt={ckpt_idx}"

            if not smallbatch or prefix_len >= 256:
                expected_ckpt = _chunked_final_state(
                    q[prefix],
                    k[prefix],
                    v[prefix],
                    alpha_t[prefix],
                    beta_t[prefix],
                    scale,
                    launch_mode="auto" if smallbatch else "two",
                )
                torch.testing.assert_close(
                    actual_ckpt, expected_ckpt, atol=1e-5, rtol=1e-5, msg=msg
                )

            _, ref_state = blockwise_delta_rule(
                q[prefix].float().cpu(),
                k[prefix].float().cpu(),
                v[prefix].float().cpu(),
                [prefix_len],
                scale_factor=scale,
                alpha=alpha_t[prefix].cpu(),
                beta=beta_t[prefix].cpu(),
                state_dtype=torch.float32,
            )
            torch.testing.assert_close(
                actual_ckpt,
                ref_state[0].transpose(-1, -2).to(device),
                atol=_state_ref_atol(ref_state[0]),
                rtol=0,
                msg=msg,
            )


_SP = SCOPE_PARAMS["test_checkpoint_correctness"]


@pytest.mark.parametrize("checkpoint_every_n_tokens", _SP["checkpoint_every_n_tokens"])
@pytest.mark.parametrize("head_size", _SP["head_size"])
@pytest.mark.parametrize(
    "num_q_heads, num_k_heads, num_v_heads",
    _SP["num_q_heads, num_k_heads, num_v_heads"],
)
@pytest.mark.parametrize("seq_lens", _SP["seq_lens"])
@pytest.mark.parametrize("dtype", _SP["dtype"])
def test_checkpoint_correctness(
    dtype: str,
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    head_size: int,
    seq_lens: list[int],
    checkpoint_every_n_tokens: int,
    seed: int = int(os.environ.get("SEED", "0")),
):
    scale = 1.0 / math.sqrt(head_size)
    _test_checkpoint(
        gen_qkv,
        dtype,
        num_q_heads,
        num_k_heads,
        num_v_heads,
        head_size,
        seq_lens,
        scale,
        checkpoint_every_n_tokens,
        seed,
    )


def test_checkpoint_serving_call():
    """The serving call: raw a/b gated in the kernel, in-kernel L2 norm, a
    pooled initial state per sequence (a negative index starts from zeros),
    and checkpoints on a 1600-token grid, the Qwen3.8 prefix-cache block.
    Each checkpoint matches its prefix started from the same state."""
    _backend_or_skip()
    torch.manual_seed(0)
    device = torch.device("xpu")
    num_k_heads, num_v_heads, head_size = 2, 6, 128
    seq_lens = [2976, 100, 3200, 1664]
    every = 1600
    total = sum(seq_lens)
    q = torch.randn(total, num_k_heads, head_size, dtype=torch.bfloat16, device=device)
    k = torch.randn_like(q)
    v = torch.randn(total, num_v_heads, head_size, dtype=torch.bfloat16, device=device)
    a = torch.randn(total, num_v_heads, dtype=torch.bfloat16, device=device)
    b = torch.randn_like(a)
    kwargs = dict(
        use_fused_gdn_gating=True,
        A_log=torch.randn(num_v_heads, device=device) * 0.2,
        dt_bias=torch.randn(num_v_heads, device=device) * 0.2,
        use_qk_l2norm_in_kernel=True,
    )
    scale = head_size**-0.5
    pool = torch.randn(8, num_v_heads, head_size, head_size, device=device) * 0.1
    indices = torch.tensor([5, -1, 2, 7], dtype=torch.int64, device=device)
    cu_seqlens = torch.tensor(
        exclusive_cumsum(seq_lens), dtype=torch.int64, device=device
    )
    cu_starts = _checkpoint_cu_starts(seq_lens, every)
    rows = torch.full(
        (cu_starts[-1] + 1, num_v_heads, head_size, head_size),
        float("nan"),
        device=device,
    )

    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.XPU]) as ckpt_prof:
        output, state = chunk_gated_delta_rule(
            q,
            k,
            v,
            g=a,
            beta=b,
            scale=scale,
            initial_state=pool,
            initial_state_indices=indices,
            output_final_state=True,
            cu_seqlens=cu_seqlens,
            state_checkpoints=rows[:-1],
            checkpoint_cu_starts=torch.tensor(
                cu_starts, dtype=torch.int64, device=device
            ),
            checkpoint_every_n_tokens=every,
            **kwargs,
        )
        torch.xpu.synchronize()
    ckpt_names = {
        e.name
        for e in ckpt_prof.events()
        if e.device_type == torch.autograd.DeviceType.XPU
    }
    assert ckpt_names, "the profiler records no XPU kernels; the route is unknown"
    ckpt_v2 = any("GdnPrefillSmallBatchP2Kernel" in n for n in ckpt_names)

    with profile(activities=[ProfilerActivity.XPU]) as prof:
        plain_output, plain_state = chunk_gated_delta_rule(
            q,
            k,
            v,
            g=a,
            beta=b,
            scale=scale,
            initial_state=pool,
            initial_state_indices=indices,
            output_final_state=True,
            cu_seqlens=cu_seqlens,
            **kwargs,
        )
        torch.xpu.synchronize()
    assert not rows[:-1].isnan().any()
    assert rows[-1].isnan().all()
    torch.testing.assert_close(output, plain_output, atol=2e-2, rtol=2e-2)
    # Without checkpoints the call may take a v2 prefill kernel, which sums in
    # another order than the checkpoint call's kernels: compare the two at the
    # tolerance used between kernels that do not sum alike.
    names = {
        e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.XPU
    }
    assert names, "the profiler records no XPU kernels; the route is unknown"
    plain_v2 = any("GdnPrefill" in n for n in names)
    state_tol = 1e-2 if plain_v2 != ckpt_v2 else 1e-3
    torch.testing.assert_close(state, plain_state, atol=state_tol, rtol=state_tol)

    starts = exclusive_cumsum(seq_lens)
    for seq, start in enumerate(starts[:-1]):
        for j in range(cu_starts[seq + 1] - cu_starts[seq]):
            prefix = slice(start, start + (j + 1) * every)
            expected = _chunked_final_state(
                q[prefix],
                k[prefix],
                v[prefix],
                a[prefix],
                b[prefix],
                scale,
                initial_state=pool,
                initial_state_indices=indices[seq : seq + 1],
                launch_mode="auto" if ckpt_v2 else "two",
                **kwargs,
            )
            torch.testing.assert_close(
                rows[cu_starts[seq] + j],
                expected,
                atol=1e-5,
                rtol=1e-5,
                msg=f"seq={seq}, ckpt={j}",
            )


def test_checkpoint_context_parallel_split():
    """Hk2/Hv4 over one 16K-token sequence: launch 2 splits in two segments of
    128 chunks (see test_prefill_context_parallel_split_matches_reference).
    Checkpoints every 4096 tokens fall in both segments, one on their boundary
    and one on the final state, and match their unsplit prefixes."""
    _backend_or_skip()
    torch.manual_seed(0)
    device = torch.device("xpu")
    seq_len, every = 16384, 4096
    with device:
        q, k, v = gen_qkv([seq_len], 2, 2, 4, 128, torch.bfloat16)
        k = torch.nn.functional.normalize(k, p=2.0, dim=-1)
        g = _rand_gate(seq_len, 4)
        beta = torch.rand(seq_len, 4)
    scale = 128**-0.5
    rows = torch.empty(seq_len // every, 4, 128, 128, device=device)

    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.XPU]) as prof:
        _, state = chunk_gated_delta_rule(
            q,
            k,
            v,
            g=g,
            beta=beta,
            scale=scale,
            output_final_state=True,
            cu_seqlens=torch.tensor([0, seq_len], dtype=torch.int64, device=device),
            state_checkpoints=rows,
            checkpoint_cu_starts=torch.tensor(
                [0, rows.size(0)], dtype=torch.int64, device=device
            ),
            checkpoint_every_n_tokens=every,
        )
        torch.xpu.synchronize()
    state_only = [
        name
        for name in {e.name for e in prof.events()}
        if _FWD_O_KERNEL in name
        and name[name.find(_FWD_O_KERNEL) + len(_FWD_O_KERNEL) :]
        .split(",")[_FWD_O_STATE_ONLY_ARG]
        .strip()
        in ("true", "1")
    ]
    assert state_only, "launch 2 did not split"

    torch.testing.assert_close(rows[-1], state[0], atol=0, rtol=0)
    for j in range(rows.size(0) - 1):
        prefix = slice(0, (j + 1) * every)
        expected = _chunked_final_state(
            q[prefix],
            k[prefix],
            v[prefix],
            g[prefix],
            beta[prefix],
            scale,
        )
        torch.testing.assert_close(
            rows[j], expected, atol=1e-5, rtol=1e-5, msg=f"ckpt={j}"
        )


def test_checkpoint_bf16_state():
    """A bf16 state: the checkpoints stay fp32, and each rounds to its
    prefix's bf16 final state on both the auto (SmallBatch) and two-launch
    routes."""
    _backend_or_skip()
    torch.manual_seed(0)
    device = torch.device("xpu")
    seq_lens, every = [384, 200], 128
    total = sum(seq_lens)
    with device:
        q, k, v = gen_qkv(seq_lens, 2, 2, 6, 128, torch.bfloat16)
        k = torch.nn.functional.normalize(k, p=2.0, dim=-1)
        g = _rand_gate(total, 6)
        beta = torch.rand(total, 6)
        initial_state = (torch.randn(len(seq_lens), 6, 128, 128) * 0.1).bfloat16()
    cu_starts = _checkpoint_cu_starts(seq_lens, every)
    cu_seqlens = torch.tensor(
        exclusive_cumsum(seq_lens), dtype=torch.int64, device=device
    )
    cu_seqlens_cpu = cu_seqlens.cpu()
    ck_starts_t = torch.tensor(cu_starts, dtype=torch.int64, device=device)
    starts = exclusive_cumsum(seq_lens)
    xe = torch.xpu.get_device_properties().gpu_subslice_count
    auto_takes_sb = _C.is_xe3p() and 3 * len(seq_lens) * 2 <= xe
    from torch.profiler import ProfilerActivity, profile

    for launch_mode in ("auto", "two"):
        is_sb = launch_mode == "auto" and auto_takes_sb
        rows = torch.empty(cu_starts[-1], 6, 128, 128, device=device)
        with profile(activities=[ProfilerActivity.XPU]) as prof:
            _, state = chunk_gated_delta_rule(
                q,
                k,
                v,
                g=g,
                beta=beta,
                scale=1.0,
                initial_state=initial_state,
                output_final_state=True,
                cu_seqlens=cu_seqlens,
                cu_seqlens_cpu=cu_seqlens_cpu if launch_mode == "auto" else None,
                state_checkpoints=rows,
                checkpoint_cu_starts=ck_starts_t,
                checkpoint_every_n_tokens=every,
                launch_mode=launch_mode,
            )
            torch.xpu.synchronize()
        if is_sb:
            names = {
                e.name
                for e in prof.events()
                if e.device_type == torch.autograd.DeviceType.XPU and e.name
            }
            assert any("GdnPrefillSmallBatchP2Kernel" in n for n in names), names
        assert state.dtype == torch.bfloat16
        # Sequence 0 ends on a checkpoint boundary (384 = 3 * 128).
        assert torch.equal(rows[cu_starts[0] + 2].to(torch.bfloat16), state[0])
        for seq, start in enumerate(starts[:-1]):
            ref_h = initial_state[seq].float().cpu()
            prev_end = 0
            for j in range(cu_starts[seq + 1] - cu_starts[seq]):
                prefix_len = (j + 1) * every
                prefix = slice(start, start + prefix_len)
                actual = rows[cu_starts[seq] + j]
                msg = f"mode={launch_mode}, seq={seq}, ckpt={j}"
                if not is_sb or prefix_len >= 256:
                    expected = _chunked_final_state(
                        q[prefix],
                        k[prefix],
                        v[prefix],
                        g[prefix],
                        beta[prefix],
                        1.0,
                        initial_state=initial_state[seq : seq + 1],
                        launch_mode="auto" if is_sb else "two",
                    )
                    torch.testing.assert_close(
                        actual, expected, atol=1e-5, rtol=1e-5, msg=msg
                    )
                for t in range(start + prev_end, start + prefix_len):
                    k_t = k[t].float().cpu().repeat_interleave(3, dim=0)
                    v_t = v[t].float().cpu()
                    g_t = g[t].float().cpu()[:, None, None]
                    b_t = beta[t].float().cpu()[:, None]
                    ref_h = ref_h * g_t
                    delta = b_t * (v_t - (ref_h * k_t[:, None, :]).sum(dim=-1))
                    ref_h = ref_h + delta[:, :, None] * k_t[:, None, :]
                prev_end = prefix_len
                torch.testing.assert_close(
                    actual,
                    ref_h.to(device),
                    atol=_state_ref_atol(ref_h),
                    rtol=0,
                    msg=msg,
                )


_ROW_BOUND_CASES = {
    # Row -1 would land just before the buffer.
    "negative-start": ([64], [-1, 0], 1),
    # Sequence 0 has 4 checkpoints but 2 rows; rows 2-3 belong to a
    # sequence too short for one and must stay empty.
    "fewer-rows": ([256, 32, 128], [0, 2, 4, 6], 6),
    "no-rows": ([256, 128], [0, 0, 2], 3),
    # The buffer ends after sequence 1's first checkpoint.
    "short-buffer": ([256, 128], [0, 4, 6], 5),
    # Decreasing starts break the contract: sequences 0 and 2 both reach
    # row 1, which is then unspecified, and nothing else is written.
    "decreasing-starts": ([128, 64, 128], [0, 2, 1, 3], 3),
}


@pytest.mark.parametrize("case", SCOPE_PARAMS["test_checkpoint_row_bounds"]["case"])
def test_checkpoint_row_bounds(case):
    """Only rows in [0, rows) below the next sequence's start are written, each
    with its prefix's state, or, where two sequences reach a row, with some
    finite state. Every other row, and a sentinel row on either side of the
    buffer, stays NaN."""
    _backend_or_skip()
    seq_lens, cu_starts, rows = _ROW_BOUND_CASES[case]
    torch.manual_seed(0)
    device = torch.device("xpu")
    every, total = 64, sum(seq_lens)
    with device:
        q, k, v = gen_qkv(seq_lens, 2, 2, 4, 128, torch.bfloat16)
        k = torch.nn.functional.normalize(k, p=2.0, dim=-1)
        g = _rand_gate(total, 4)
        beta = torch.rand(total, 4)
    scale = 128**-0.5
    padded = torch.full((rows + 2, 4, 128, 128), float("nan"), device=device)
    chunk_gated_delta_rule(
        q,
        k,
        v,
        g=g,
        beta=beta,
        scale=scale,
        output_final_state=True,
        cu_seqlens=torch.tensor(
            exclusive_cumsum(seq_lens), dtype=torch.int64, device=device
        ),
        state_checkpoints=padded[1:-1],
        checkpoint_cu_starts=torch.tensor(cu_starts, dtype=torch.int64, device=device),
        checkpoint_every_n_tokens=every,
    )
    torch.xpu.synchronize()

    written = {}
    for seq, start in enumerate(exclusive_cumsum(seq_lens)[:-1]):
        for j in range(seq_lens[seq] // every):
            row = cu_starts[seq] + j
            if 0 <= row < min(cu_starts[seq + 1], rows):
                written.setdefault(row, []).append(
                    slice(start, start + (j + 1) * every)
                )
    for row in range(-1, rows + 1):
        if row not in written:
            assert padded[row + 1].isnan().all(), f"row {row} was written"
        elif len(written[row]) > 1:
            assert padded[row + 1].isfinite().all(), f"row {row} was not written"
        else:
            prefix = written[row][0]
            expected = _chunked_final_state(
                q[prefix],
                k[prefix],
                v[prefix],
                g[prefix],
                beta[prefix],
                scale,
            )
            torch.testing.assert_close(
                padded[row + 1], expected, atol=1e-5, rtol=1e-5, msg=f"row {row}"
            )


def test_checkpoint_tiny_route_below_the_interval():
    """The tiny-prefill recurrent route stores no checkpoints, so it takes a
    checkpointed call only when no sequence is as long as the interval: a
    4-token prefill keeps it, with zero rows or one, writes no row and
    matches the call without checkpoints bit for bit; a 64-token prefill at an
    interval of 64 takes the chunk kernels and writes its row, the final
    state."""
    _backend_or_skip()
    torch.manual_seed(0)
    device = torch.device("xpu")

    from torch.profiler import ProfilerActivity, profile

    def call(seq_len, num_rows=None):
        with device:
            q, k, v = gen_qkv([seq_len], 2, 2, 4, 128, torch.bfloat16)
            k = torch.nn.functional.normalize(k, p=2.0, dim=-1)
            g = _rand_gate(seq_len, 4)
            beta = torch.rand(seq_len, 4)
        extra, rows = {}, None
        if num_rows is not None:
            rows = torch.full((num_rows, 4, 128, 128), float("nan"), device=device)
            extra = dict(
                state_checkpoints=rows,
                checkpoint_cu_starts=torch.tensor(
                    [0, num_rows], dtype=torch.int64, device=device
                ),
                checkpoint_every_n_tokens=64,
            )
        with profile(activities=[ProfilerActivity.XPU]) as prof:
            o, state = chunk_gated_delta_rule(
                q,
                k,
                v,
                g=g,
                beta=beta,
                scale=128**-0.5,
                output_final_state=True,
                cu_seqlens=torch.tensor([0, seq_len], dtype=torch.int64, device=device),
                **extra,
            )
            torch.xpu.synchronize()
        return o, state, rows, {e.name for e in prof.events()}

    torch.manual_seed(0)
    plain_o, plain_state, _, names = call(4)
    if not any("RecurrentGdn" in n for n in names):
        pytest.skip("this 4-token call does not take the recurrent route here")
    for num_rows in (0, 1):
        torch.manual_seed(0)
        o, state, rows, names = call(4, num_rows)
        assert any("RecurrentGdn" in n for n in names), sorted(names)[:20]
        assert not any(_FWD_O_KERNEL in n for n in names), sorted(names)[:20]
        assert rows.isnan().all()
        assert torch.equal(o, plain_o) and torch.equal(state, plain_state)

    _, state, rows, names = call(64, 1)
    assert any(_FWD_O_KERNEL in n for n in names), sorted(names)[:20]
    assert not any("RecurrentGdn" in n for n in names), sorted(names)[:20]
    torch.testing.assert_close(rows, state, atol=0, rtol=0)


@pytest.mark.parametrize("host_offsets", ["none", "exact", "below_longest"])
def test_checkpoint_tiny_route_batch(host_offsets: str):
    """A checkpointed batch takes the tiny-prefill route only when the call
    holds fewer tokens than the interval, whatever cu_seqlens_cpu says:
    [3, 5] at an interval of 64 writes no row and matches the call without
    checkpoints bit for bit; a batch with a 64-token or longer sequence takes
    the chunk kernels and writes that sequence's row, also when stale host
    offsets of the same shape and total give a longest length (2) below the
    interval."""
    _backend_or_skip()
    device = torch.device("xpu")
    every, num_v_heads, head_size = 64, 4, 128
    scale = head_size**-0.5

    from torch.profiler import ProfilerActivity, profile

    def call(seq_lens, host_lens, ckpt_cu_starts=None, num_rows=0):
        torch.manual_seed(0)
        total = sum(seq_lens)
        with device:
            q, k, v = gen_qkv(seq_lens, 2, 2, num_v_heads, head_size, torch.bfloat16)
            k = torch.nn.functional.normalize(k, p=2.0, dim=-1)
            g = _rand_gate(total, num_v_heads)
            beta = torch.rand(total, num_v_heads)
        cu = torch.tensor(exclusive_cumsum(seq_lens), dtype=torch.int64, device=device)
        cu_cpu = None
        if host_lens is not None:
            cu_cpu = torch.tensor(exclusive_cumsum(host_lens), dtype=torch.int64)
        extra, rows = {}, None
        if ckpt_cu_starts is not None:
            # One spare row past the last checkpoint, which must stay unwritten.
            rows = torch.full(
                (num_rows + 1, num_v_heads, head_size, head_size),
                float("nan"),
                device=device,
            )
            extra = dict(
                state_checkpoints=rows[:num_rows],
                checkpoint_cu_starts=torch.tensor(
                    ckpt_cu_starts, dtype=torch.int64, device=device
                ),
                checkpoint_every_n_tokens=every,
            )
        with profile(activities=[ProfilerActivity.XPU]) as prof:
            o, state = chunk_gated_delta_rule(
                q,
                k,
                v,
                g=g,
                beta=beta,
                scale=scale,
                output_final_state=True,
                cu_seqlens=cu,
                cu_seqlens_cpu=cu_cpu,
                **extra,
            )
            torch.xpu.synchronize()
        names = {e.name for e in prof.events()}
        return (q, k, v, g, beta), o, state, rows, names

    if host_offsets == "below_longest":
        # 64 + 62 * 1 tokens on the device, a stale host copy of 63 * 2: the
        # wrapper checks only the copy's shape, ends and order.
        seq_lens, host_lens = [every] + [1] * 62, [2] * 63
        _, _, _, _, names = call(host_lens, host_lens)
        if not any("RecurrentGdn" in n for n in names):
            pytest.skip("63 two-token sequences do not take the tiny route here")
    else:
        host = (lambda lens: lens) if host_offsets == "exact" else (lambda lens: None)
        _, plain_o, plain_state, _, _ = call([3, 5], host([3, 5]))
        _, o, state, rows, _ = call([3, 5], host([3, 5]), [0, 0, 0])
        assert rows.isnan().all()
        assert torch.equal(o, plain_o) and torch.equal(state, plain_state)
        seq_lens = [70, 2]
        host_lens = host(seq_lens)

    ckpt_cu_starts = [0] + [1] * len(seq_lens)
    (q, k, v, g, beta), _, _, rows, names = call(
        seq_lens, host_lens, ckpt_cu_starts, num_rows=1
    )
    assert not any("RecurrentGdn" in n for n in names), sorted(names)[:20]
    assert rows[-1].isnan().all()
    prefix = slice(0, every)
    _, ref_state = blockwise_delta_rule(
        q[prefix].float().cpu(),
        k[prefix].float().cpu(),
        v[prefix].float().cpu(),
        [every],
        scale_factor=scale,
        alpha=g[prefix].cpu(),
        beta=beta[prefix].cpu(),
        state_dtype=torch.float32,
    )
    torch.testing.assert_close(
        rows[0],
        ref_state[0].transpose(-1, -2).to(device),
        atol=_state_ref_atol(ref_state[0]),
        rtol=0,
    )


@pytest.mark.skipif(
    not hasattr(torch.xpu, "XPUGraph"), reason="torch.xpu graph capture unavailable"
)
def test_checkpoint_graph_replay():
    """A checkpointed call picks its kernels from host-known shapes only, so it
    captures in an XPU graph. After q/k/v, the gates, the initial states, the
    offsets and the checkpoint starts are rewritten in place (same batch and
    total, other lengths), a replay writes the output, final states,
    checkpoint rows and sentinel rows of an eager call."""
    _backend_or_skip()
    torch.manual_seed(0)
    device = torch.device("xpu")
    every, num_v_heads = 64, 4
    capture_lens, replay_lens = [192, 64, 128], [64, 256, 64]
    total = sum(capture_lens)
    num_rows = _checkpoint_cu_starts(capture_lens, every)[-1]
    assert sum(replay_lens) == total
    assert _checkpoint_cu_starts(replay_lens, every)[-1] == num_rows

    def inputs():
        with device:
            q, k, v = gen_qkv(capture_lens, 2, 2, num_v_heads, 128, torch.bfloat16)
            k = torch.nn.functional.normalize(k, p=2.0, dim=-1)
            g = _rand_gate(total, num_v_heads)
            beta = torch.rand(total, num_v_heads)
            initial = torch.randn(len(capture_lens), num_v_heads, 128, 128) * 0.1
        return q, k, v, g, beta, initial

    q, k, v, g, beta, initial = inputs()
    cu_seqlens = torch.tensor(
        exclusive_cumsum(capture_lens), dtype=torch.int64, device=device
    )
    cu_starts = torch.tensor(
        _checkpoint_cu_starts(capture_lens, every), dtype=torch.int64, device=device
    )

    def run(padded):
        return chunk_gated_delta_rule(
            q,
            k,
            v,
            g=g,
            beta=beta,
            scale=128**-0.5,
            initial_state=initial,
            output_final_state=True,
            cu_seqlens=cu_seqlens,
            state_checkpoints=padded[1:-1],
            checkpoint_cu_starts=cu_starts,
            checkpoint_every_n_tokens=every,
        )

    def sentinel_rows():
        return torch.full(
            (num_rows + 2, num_v_heads, 128, 128), float("nan"), device=device
        )

    side = torch.xpu.Stream()
    side.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(side):
        run(sentinel_rows())
    torch.xpu.current_stream().wait_stream(side)
    graph_rows = sentinel_rows()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph, stream=side):
        actual = run(graph_rows)

    def replay_matches_eager():
        graph_rows.fill_(float("nan"))
        graph.replay()
        eager_rows = sentinel_rows()
        expected = run(eager_rows)
        torch.xpu.synchronize()
        assert not eager_rows[1:-1].isnan().any()
        for got, ref in zip(actual, expected):
            torch.testing.assert_close(got, ref, atol=0, rtol=0)
        torch.testing.assert_close(
            graph_rows, eager_rows, atol=0, rtol=0, equal_nan=True
        )

    replay_matches_eager()
    for dst, src in zip((q, k, v, g, beta, initial), inputs()):
        dst.copy_(src)
    cu_seqlens.copy_(torch.tensor(exclusive_cumsum(replay_lens)))
    cu_starts.copy_(torch.tensor(_checkpoint_cu_starts(replay_lens, every)))
    replay_matches_eager()


# ============================================================================
# Input validation tests (these don't need XPU, just test Python-level checks)
# ============================================================================


def test_checkpoint_alignment_error():
    """Checkpoints land on chunk ends, so the interval is a multiple of 64."""
    with pytest.raises(ValueError, match="multiple of 64"):
        chunk_gated_delta_rule(
            torch.empty(1),  # dummy, won't reach kernel
            torch.empty(1),
            torch.empty(1),
            checkpoint_every_n_tokens=100,
        )


def test_checkpoint_negative_interval():
    with pytest.raises(ValueError, match="non-negative"):
        chunk_gated_delta_rule(
            torch.empty(1),
            torch.empty(1),
            torch.empty(1),
            checkpoint_every_n_tokens=-1,
        )


def test_checkpoint_missing_tensors():
    with pytest.raises(ValueError, match="requires state_checkpoints"):
        chunk_gated_delta_rule(
            torch.empty(1),
            torch.empty(1),
            torch.empty(1),
            checkpoint_every_n_tokens=64,
        )


def test_checkpoint_spurious_tensors():
    device = torch.device("xpu") if torch.xpu.is_available() else torch.device("cpu")
    with pytest.raises(ValueError, match="require checkpoint_every_n_tokens > 0"):
        chunk_gated_delta_rule(
            torch.empty(1, 1, 128, device=device),
            torch.empty(1, 1, 128, device=device),
            torch.empty(1, 1, 128, device=device),
            cu_seqlens=torch.tensor([0, 1], dtype=torch.int64, device=device),
            state_checkpoints=torch.empty(
                1, 1, 128, 128, dtype=torch.float32, device=device
            ),
            checkpoint_cu_starts=torch.tensor([0, 1], dtype=torch.int64, device=device),
            checkpoint_every_n_tokens=0,
        )


@pytest.mark.parametrize(
    "rows_dtype, match",
    [
        (torch.float16, "state_checkpoints must be float32/bfloat16"),
        # bfloat16 rows need a bfloat16 state; this call's is float32.
        (torch.bfloat16, "bfloat16 state_checkpoints need a bfloat16 state"),
    ],
)
def test_checkpoint_wrong_dtype(rows_dtype, match):
    _skip_if_no_xpu()
    device = torch.device("xpu")
    with pytest.raises(TypeError, match=match):
        chunk_gated_delta_rule(
            torch.empty(64, 1, 128, dtype=torch.bfloat16, device=device),
            torch.empty(64, 1, 128, dtype=torch.bfloat16, device=device),
            torch.empty(64, 1, 128, dtype=torch.bfloat16, device=device),
            cu_seqlens=torch.tensor([0, 64], dtype=torch.int64, device=device),
            state_checkpoints=torch.empty(
                1, 1, 128, 128, dtype=rows_dtype, device=device
            ),
            checkpoint_cu_starts=torch.tensor([0, 1], dtype=torch.int64, device=device),
            checkpoint_every_n_tokens=64,
        )


def test_checkpoint_wrong_cu_starts_size():
    _skip_if_no_xpu()
    device = torch.device("xpu")
    with pytest.raises(ValueError, match="shaped like cu_seqlens"):
        chunk_gated_delta_rule(
            torch.empty(64, 1, 128, dtype=torch.bfloat16, device=device),
            torch.empty(64, 1, 128, dtype=torch.bfloat16, device=device),
            torch.empty(64, 1, 128, dtype=torch.bfloat16, device=device),
            cu_seqlens=torch.tensor([0, 64], dtype=torch.int64, device=device),
            state_checkpoints=torch.empty(
                1, 1, 128, 128, dtype=torch.float32, device=device
            ),
            checkpoint_cu_starts=torch.tensor(
                [0, 1, 2], dtype=torch.int64, device=device
            ),
            checkpoint_every_n_tokens=64,
        )


@pytest.mark.parametrize("name", ["state_checkpoints", "checkpoint_cu_starts"])
def test_checkpoint_tensor_on_another_device(name):
    """The kernel runs on q's queue, so the checkpoint tensors must be on q's
    device, not just on an XPU."""
    _backend_or_skip()
    if torch.xpu.device_count() < 2:
        pytest.skip("needs two XPU devices")
    dev0, dev1 = torch.device("xpu:0"), torch.device("xpu:1")
    qkv = [torch.empty(64, 1, 128, dtype=torch.bfloat16, device=dev0) for _ in range(3)]
    checkpoint_args = dict(
        state_checkpoints=torch.empty(1, 1, 128, 128, device=dev0),
        checkpoint_cu_starts=torch.tensor([0, 1], dtype=torch.int64, device=dev0),
    )
    checkpoint_args[name] = checkpoint_args[name].to(dev1)
    with pytest.raises(RuntimeError, match=f"{name} must be on q's device"):
        chunk_gated_delta_rule(
            *qkv,
            g=torch.rand(64, 1, device=dev0),
            beta=torch.rand(64, 1, device=dev0),
            cu_seqlens=torch.tensor([0, 64], dtype=torch.int64, device=dev0),
            checkpoint_every_n_tokens=64,
            **checkpoint_args,
        )


def test_checkpoint_head_size():
    """The kernels that store checkpoints are compiled at head_size 128 only."""
    _skip_if_no_xpu()
    device = torch.device("xpu")
    with pytest.raises(ValueError, match="need head_size 128, got 64"):
        chunk_gated_delta_rule(
            torch.empty(64, 1, 64, dtype=torch.bfloat16, device=device),
            torch.empty(64, 1, 64, dtype=torch.bfloat16, device=device),
            torch.empty(64, 1, 64, dtype=torch.bfloat16, device=device),
            cu_seqlens=torch.tensor([0, 64], dtype=torch.int64, device=device),
            state_checkpoints=torch.empty(1, 1, 64, 64, device=device),
            checkpoint_cu_starts=torch.tensor([0, 1], dtype=torch.int64, device=device),
            checkpoint_every_n_tokens=64,
        )


@pytest.mark.parametrize(
    "alias", ["output_state", "initial_state", "partial", "pool", "gate", "strided"]
)
def test_checkpoint_rejects_shared_memory(alias):
    """A checkpoint row stored over a tensor the call reads or writes would be
    overwritten or corrupt the walk: with one 128-token sequence and interval
    64, the final state would land on the 64-token checkpoint. The caller's
    tensor counts where the op feeds the kernels a copy: a pool read through
    initial_state_indices ("pool"), a bf16 projection it converts ("gate"),
    a strided A_log inside the buffer, whose overlap ATen cannot decide
    ("strided")."""
    _backend_or_skip()
    device = torch.device("xpu")
    with device:
        q, k, v = gen_qkv([128], 2, 2, 4, 128, torch.bfloat16)
        states = torch.zeros(2, 4, 128, 128)
    rows = states if alias == "partial" else states[:1]
    state_arg = {
        "output_state": {"output_state": states[:1]},
        "initial_state": {"initial_state": states[:1]},
        "partial": {"output_state": states[1:]},
        "pool": {
            "initial_state": states,
            "initial_state_indices": torch.tensor(
                [1], dtype=torch.int32, device=device
            ),
        },
        "gate": {},
        "strided": {},
    }[alias]
    gating = dict(
        g=torch.rand(128, 4, device=device), beta=torch.rand(128, 4, device=device)
    )
    if alias in ("gate", "strided"):
        a = torch.zeros(128, 4, dtype=torch.bfloat16, device=device)
        A_log = torch.zeros(4, device=device)
        if alias == "gate":
            a = rows.view(-1).view(torch.bfloat16)[:512].view(128, 4)
        else:
            A_log = rows.view(-1)[:8:2]
        gating = dict(
            g=a,
            beta=torch.zeros(128, 4, dtype=torch.bfloat16, device=device),
            use_fused_gdn_gating=True,
            A_log=A_log,
            dt_bias=torch.zeros(4, device=device),
        )
    with pytest.raises(RuntimeError, match="must not share memory"):
        chunk_gated_delta_rule(
            q,
            k,
            v,
            output_final_state=True,
            cu_seqlens=torch.tensor([0, 128], dtype=torch.int64, device=device),
            state_checkpoints=rows,
            checkpoint_cu_starts=torch.tensor(
                [0, rows.size(0)], dtype=torch.int64, device=device
            ),
            checkpoint_every_n_tokens=64,
            **gating,
            **state_arg,
        )


def test_checkpoint_strided_gating_params():
    """Strided A_log and dt_bias in their own storage pass the shared-memory
    check, which compares storages where ATen cannot decide the overlap, and
    give the call's result with contiguous copies, bit for bit."""
    _backend_or_skip()
    device = torch.device("xpu")
    with device:
        q, k, v = gen_qkv([128], 2, 2, 4, 128, torch.bfloat16)
        a = torch.randn(128, 4, dtype=torch.bfloat16)
        b = torch.randn(128, 4, dtype=torch.bfloat16)
        params = torch.randn(2, 8) * 0.2
    A_log, dt_bias = params[0, ::2], params[1, ::2]
    assert not A_log.is_contiguous()

    def run(A_log, dt_bias):
        rows = torch.full((2, 4, 128, 128), float("nan"), device=device)
        out, state = chunk_gated_delta_rule(
            q,
            k,
            v,
            g=a,
            beta=b,
            use_fused_gdn_gating=True,
            A_log=A_log,
            dt_bias=dt_bias,
            output_final_state=True,
            cu_seqlens=torch.tensor([0, 128], dtype=torch.int64, device=device),
            state_checkpoints=rows,
            checkpoint_cu_starts=torch.tensor([0, 2], dtype=torch.int64, device=device),
            checkpoint_every_n_tokens=64,
        )
        return out, state, rows

    for got, want in zip(
        run(A_log, dt_bias), run(A_log.contiguous(), dt_bias.contiguous())
    ):
        torch.testing.assert_close(got, want, atol=0, rtol=0)


def test_checkpoint_noop():
    """Verify that checkpoint_every_n_tokens=0 produces same results as without checkpointing."""
    _skip_if_no_xpu()

    seed = 42
    random.seed(seed)
    torch.random.manual_seed(seed)

    seq_lens = [256]
    num_q_heads, num_k_heads, num_v_heads = 16, 16, 32
    head_size = 128
    num_seqs = len(seq_lens)
    total_seqlen = sum(seq_lens)
    num_o_heads = max(num_q_heads, num_v_heads)
    num_sab_heads = num_o_heads
    scale = 1.0
    device = torch.device("xpu")

    with device:
        q, k, v = gen_qkv(
            seq_lens, num_q_heads, num_k_heads, num_v_heads, head_size, torch.bfloat16
        )
        k = torch.nn.functional.normalize(k, p=2.0, dim=-1)
        cu_seq_lens = torch.tensor(exclusive_cumsum(seq_lens), dtype=torch.int64)
        alpha = torch.rand(total_seqlen, num_sab_heads)
        beta = torch.rand(total_seqlen, num_sab_heads)

    # Run without checkpointing
    o1 = torch.empty(
        [total_seqlen, num_o_heads, head_size], dtype=torch.bfloat16, device=device
    )
    s1 = torch.empty(
        (num_seqs, num_sab_heads, head_size, head_size),
        dtype=torch.float32,
        device=device,
    )
    chunk_gated_delta_rule(
        q,
        k,
        v,
        g=alpha,
        beta=beta,
        scale=scale,
        initial_state=None,
        output_final_state=True,
        cu_seqlens=cu_seq_lens,
        output=o1,
        output_state=s1,
    )

    # Run with checkpoint_every_n_tokens=0 (disabled)
    o2 = torch.empty_like(o1)
    s2 = torch.empty_like(s1)
    chunk_gated_delta_rule(
        q,
        k,
        v,
        g=alpha,
        beta=beta,
        scale=scale,
        initial_state=None,
        output_final_state=True,
        cu_seqlens=cu_seq_lens,
        output=o2,
        output_state=s2,
        checkpoint_every_n_tokens=0,
    )

    torch.xpu.synchronize()
    torch.testing.assert_close(o1, o2)
    torch.testing.assert_close(s1, s2)


# ============================================================================
# Fused GDN gating tests
# ============================================================================
#
# use_fused_gdn_gating=True lets the caller pass the raw a/b projections (plus
# A_log/dt_bias) in the g/beta slots. The delta-rule kernels form the gates
# where they are consumed, so no gate tensor is materialized. The fused result
# must match the two-step path: fused_gdn_gating() followed by the ordinary
# (non-fused) call.


_SP = SCOPE_PARAMS["test_prefill_fused_gdn_gating_matches_two_step"]


@pytest.mark.parametrize("param_dtype", _SP["param_dtype"])
@pytest.mark.parametrize(
    "softplus_beta,softplus_threshold", _SP["softplus_beta,softplus_threshold"]
)
@pytest.mark.parametrize("seq_lens", _SP["seq_lens"])
@pytest.mark.parametrize(
    "num_q_heads, num_k_heads, num_v_heads",
    _SP["num_q_heads, num_k_heads, num_v_heads"],
)
def test_prefill_fused_gdn_gating_matches_two_step(
    num_q_heads,
    num_k_heads,
    num_v_heads,
    seq_lens,
    softplus_beta,
    softplus_threshold,
    param_dtype,
):
    """In-op fused gating must match fused_gdn_gating + non-fused, and leave the raw
    projections and gating parameters as they were.

    The inputs decay steeply, so most chunks are exact: the fused launch applies the
    per-element decay mask there and the two-step launch (precomputed gates) uses block
    pivots when every block is within 80 nats. The two forms agree to the fp32
    reference error, not tightly to each other (a few elements differ by more than a
    1e-2 + 1e-2 |x| mutual bound), so each launch is held to the fp32 reference, per
    v-head and per element. The tight mutual bound stays in the tiny-batch test, where
    both launches run the same MTP kernel."""
    head_size = 128
    _skip_unless_supported(
        _backend_or_skip(),
        dtype="bfloat16",
        num_q_heads=num_q_heads,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_size=head_size,
        seq_lens=seq_lens,
    )

    q, k, v, a, b, A_log, dt_bias, cu_seqlens = _fused_gating_inputs(
        num_q_heads, num_k_heads, num_v_heads, head_size, seq_lens, param_dtype
    )
    gating_inputs = {"a": a, "b": b, "A_log": A_log, "dt_bias": dt_bias}
    gating_before = {name: t.clone() for name, t in gating_inputs.items()}
    fused_out, fused_state = _run_fused_gating(
        q, k, v, a, b, A_log, dt_bias, cu_seqlens, softplus_beta, softplus_threshold
    )
    for name, t in gating_inputs.items():
        assert torch.equal(t, gating_before[name]), f"the op wrote its input {name}"
    two_step_out, two_step_state = _run_two_step_gating(
        q, k, v, a, b, A_log, dt_bias, cu_seqlens, softplus_beta, softplus_threshold
    )
    # The two gating paths can run different exact-path code (the fused launch keeps
    # the per-element decay mask, the precomputed-gate launch uses block pivots), so
    # they agree to the fp32 reference's error, not to a tight mutual bound. Compare
    # each against the fp32 reference instead.
    ref_out, ref_state = _fp32_gating_reference(
        q, k, v, a, b, A_log, dt_bias, seq_lens, softplus_beta, softplus_threshold
    )
    _assert_close_to_fp32_reference("fused", fused_out, fused_state, ref_out, ref_state)
    _assert_close_to_fp32_reference(
        "two-step", two_step_out, two_step_state, ref_out, ref_state
    )


def _fp32_gating_reference(
    q, k, v, a, b, A_log, dt_bias, seq_lens, softplus_beta, softplus_threshold
):
    """fp32 CPU reference for raw gate projections: g = exp(-exp(A_log) *
    softplus(a + dt_bias)), beta = sigmoid(b), then the blockwise delta rule."""
    g, beta = gdn_gates(
        a.cpu(), b.cpu(), A_log.cpu(), dt_bias.cpu(), softplus_beta, softplus_threshold
    )
    ref_out, ref_state = blockwise_delta_rule(
        q.float().cpu(),
        k.float().cpu(),
        v.float().cpu(),
        list(seq_lens),
        scale_factor=1.0,
        alpha=g,
        beta=beta,
        state_dtype=torch.float32,
    )
    return ref_out, ref_state.transpose(-1, -2)


def _assert_close_to_fp32_reference(
    name, out, state, ref_out, ref_state, tol=2e-2, elem_tol=0.25
):
    """Two bounds against the fp32 reference, per v-head (output [T, HV, V] and V-major
    state [N, HV, V, K], v-heads at dim 1): the RMS error relative to the reference RMS
    (tol), and every element within elem_tol of the head's reference RMS. The first
    keeps one bad head from being averaged away; the second keeps a few bad elements,
    such as one zeroed token, from hiding in a head's RMS. The outputs are small (about
    3e-3), so both are relative, not absolute. On the steep-decay inputs of the fused-gating
    tests the worst element of a head is up to 0.12 of its RMS, on main as well, so 0.25
    leaves a 2x margin and still rejects a zeroed element (an error of up to 2.5 RMS)."""
    assert torch.isfinite(out).all(), f"{name} output is not finite"
    assert torch.isfinite(state).all(), f"{name} state is not finite"
    for what, got, ref in (("output", out, ref_out), ("state", state, ref_state)):
        got, ref = got.float().cpu(), ref.float().cpu()
        err = _rel_rmse(got, ref, head_dim=1)
        assert (err < tol).all(), f"{name} {what} relative RMSE per v-head: {err}"
        dims = tuple(d for d in range(got.dim()) if d != 1)
        shape = [1] * got.dim()
        shape[1] = -1
        scale = ref.pow(2).mean(dim=dims).sqrt().clamp_min(1e-6).reshape(shape)
        worst = ((got - ref).abs() / scale).amax(dim=dims)
        assert (worst < elem_tol).all(), (
            f"{name} {what} worst element error / head RMS per v-head: {worst}"
        )


def test_fp32_reference_check_catches_a_zeroed_token():
    """One token of one v-head zeroed, in 389 tokens x 32 v-heads (the [61, 128, 200] batch
    of the fused-gating tests): a global RMS ratio stays under 1e-2 and would pass it, the
    per-v-head RMS bound and the per-element bound each fail it."""
    torch.manual_seed(0)
    tokens, heads, dim, state_rows = 389, 32, 128, 3
    ref_out = torch.randn(tokens, heads, dim) * 3e-3
    ref_state = torch.randn(state_rows, heads, dim, dim) * 1e-2
    out = ref_out * (1 + 1e-3 * torch.randn_like(ref_out))
    state = ref_state.clone()

    _assert_close_to_fp32_reference("clean", out, state, ref_out, ref_state)

    bad = out.clone()
    bad[100, 7, :] = 0.0
    global_ratio = (
        (bad - ref_out).pow(2).mean().sqrt() / ref_out.pow(2).mean().sqrt()
    ).item()
    assert global_ratio < 1e-2, global_ratio
    with pytest.raises(AssertionError, match="relative RMSE per v-head"):
        _assert_close_to_fp32_reference("zeroed", bad, state, ref_out, ref_state)
    # The element bound rejects it on its own, with the RMS bound set out of the way.
    with pytest.raises(AssertionError, match="worst element error"):
        _assert_close_to_fp32_reference(
            "zeroed", bad, state, ref_out, ref_state, tol=1.0
        )


def _fused_gating_inputs(
    num_q_heads, num_k_heads, num_v_heads, head_size, seq_lens, param_dtype
):
    torch.manual_seed(7)
    device = torch.device("xpu")
    total = sum(seq_lens)
    num_sab_heads = max(num_q_heads, num_v_heads)

    q = torch.randn(total, num_q_heads, head_size, dtype=torch.bfloat16, device=device)
    k = torch.randn(total, num_k_heads, head_size, dtype=torch.bfloat16, device=device)
    k = torch.nn.functional.normalize(k, p=2.0, dim=-1)
    v = torch.randn(total, num_v_heads, head_size, dtype=torch.bfloat16, device=device)

    # Raw gate projections (pre-gating) and per-head gating parameters.
    a = torch.randn(total, num_sab_heads, dtype=torch.bfloat16, device=device) * 4.0
    b = torch.randn(total, num_sab_heads, dtype=torch.bfloat16, device=device) * 4.0
    A_log = (torch.randn(num_sab_heads, device=device) * 0.2).to(param_dtype)
    dt_bias = (torch.randn(num_sab_heads, device=device) * 0.2).to(param_dtype)
    cu_seqlens = torch.tensor(
        exclusive_cumsum(seq_lens), dtype=torch.int64, device=device
    )
    return q, k, v, a, b, A_log, dt_bias, cu_seqlens


def _run_fused_gating(
    q,
    k,
    v,
    a,
    b,
    A_log,
    dt_bias,
    cu_seqlens,
    softplus_beta,
    softplus_threshold,
    cu_seqlens_cpu=None,
):
    """Fused path: raw a/b in the g/beta slots, gating derived inside the op."""
    out, state = chunk_gated_delta_rule(
        q,
        k,
        v,
        g=a,
        beta=b,
        scale=1.0,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        output_final_state=True,
        use_fused_gdn_gating=True,
        A_log=A_log,
        dt_bias=dt_bias,
        softplus_beta=softplus_beta,
        softplus_threshold=softplus_threshold,
    )
    torch.xpu.synchronize()
    return out, state


def _run_two_step_gating(
    q,
    k,
    v,
    a,
    b,
    A_log,
    dt_bias,
    cu_seqlens,
    softplus_beta,
    softplus_threshold,
    cu_seqlens_cpu=None,
):
    """Reference: derive g/beta with the standalone kernel, then run non-fused."""
    g_ref, beta_ref = fused_gdn_gating(
        A_log, a, b, dt_bias, softplus_beta, softplus_threshold
    )
    out, state = chunk_gated_delta_rule(
        q,
        k,
        v,
        g=g_ref,
        beta=beta_ref,
        scale=1.0,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        output_final_state=True,
    )
    torch.xpu.synchronize()
    return out, state


def _assert_fused_gating_close(fused_out, fused_state, ref_out, ref_state):
    assert torch.isfinite(fused_out).all()
    assert torch.isfinite(fused_state).all()
    # The two paths are not bit-identical by construction: the fused kernels
    # form log(g) directly, where the two-step path exponentiates the gate and
    # the kernel takes its log back. The agreement is tight, so compare with a
    # tolerance rather than exact equality. A bf16 output element or two in
    # ~1.6M lands a few ulps past it, on aligned and unaligned batches alike, so
    # allow 1 in 1e5, and at least two on the small tiny-route batches, under a
    # hard bound.
    diff = (fused_out.float() - ref_out.float()).abs()
    far = diff > 1e-2 + 1e-2 * ref_out.float().abs()
    assert far.sum().item() <= max(2, fused_out.numel() // 100000), far.sum().item()
    assert diff.max().item() < 0.1, diff.max().item()
    torch.testing.assert_close(fused_state, ref_state, atol=1e-2, rtol=1e-2)


_SP = SCOPE_PARAMS["test_prefill_fused_gdn_gating_tiny_batch"]


@pytest.mark.parametrize("param_dtype", _SP["param_dtype"])
@pytest.mark.parametrize(
    "softplus_beta,softplus_threshold,routable",
    _SP["softplus_beta,softplus_threshold,routable"],
)
@pytest.mark.parametrize("seq_lens", _SP["seq_lens"])
@pytest.mark.parametrize(
    "num_q_heads, num_k_heads, num_v_heads",
    _SP["num_q_heads, num_k_heads, num_v_heads"],
)
def test_prefill_fused_gdn_gating_tiny_batch(
    num_q_heads,
    num_k_heads,
    num_v_heads,
    seq_lens,
    softplus_beta,
    softplus_threshold,
    routable,
    param_dtype,
):
    """A tiny batch with host offsets and fused gating takes the tiny (MTP)
    route under the default softplus pair up to the fused-gating cutoff and the
    chunk kernels otherwise, and matches fused_gdn_gating + non-fused on the
    same route."""
    head_size = 128
    _skip_unless_supported(
        _backend_or_skip(),
        dtype="bfloat16",
        num_q_heads=num_q_heads,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_size=head_size,
        seq_lens=seq_lens,
    )
    q, k, v, a, b, A_log, dt_bias, cu_seqlens = _fused_gating_inputs(
        num_q_heads, num_k_heads, num_v_heads, head_size, seq_lens, param_dtype
    )
    gating = (
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        cu_seqlens,
        softplus_beta,
        softplus_threshold,
    )
    cu_seqlens_cpu = cu_seqlens.cpu()
    # Without an initial state the chunked path takes the two launches.
    takes_tiny_route = routable and max(seq_lens) <= _tiny_route_max_tokens(
        len(seq_lens),
        num_v_heads,
        fused_gating=True,
        single_launch=False,
        has_initial_state=False,
    )
    fused_out, fused_state = _run_fused_gating(*gating, cu_seqlens_cpu=cu_seqlens_cpu)
    # The two-step call routes by the precomputed-gates cutoff; without host
    # offsets it stays on the chunk kernels, the fused call's route here.
    ref_out, ref_state = _run_two_step_gating(
        *gating, cu_seqlens_cpu=cu_seqlens_cpu if takes_tiny_route else None
    )
    _assert_fused_gating_close(fused_out, fused_state, ref_out, ref_state)
    _assert_took_route(
        lambda: _run_fused_gating(*gating, cu_seqlens_cpu=cu_seqlens_cpu),
        takes_tiny_route,
    )


@pytest.mark.parametrize(
    "missing",
    SCOPE_PARAMS["test_prefill_fused_gdn_gating_requires_params"]["missing"],
)
def test_prefill_fused_gdn_gating_requires_params(missing):
    """Enabling fused gating without A_log/dt_bias (or a bad beta) must raise."""
    _skip_if_no_xpu()

    device = torch.device("xpu")
    head_size = 128
    total, num_heads, num_v_heads = 64, 2, 4
    q = torch.randn(total, num_heads, head_size, dtype=torch.bfloat16, device=device)
    k = torch.nn.functional.normalize(
        torch.randn(total, num_heads, head_size, dtype=torch.bfloat16, device=device),
        p=2.0,
        dim=-1,
    )
    v = torch.randn(total, num_v_heads, head_size, dtype=torch.bfloat16, device=device)
    a = torch.randn(total, num_v_heads, dtype=torch.bfloat16, device=device)
    b = torch.randn(total, num_v_heads, dtype=torch.bfloat16, device=device)
    A_log = torch.randn(num_v_heads, device=device) * 0.2
    dt_bias = torch.randn(num_v_heads, device=device) * 0.2
    cu_seqlens = torch.tensor([0, total], dtype=torch.int64, device=device)

    kwargs = dict(
        g=a,
        beta=b,
        scale=1.0,
        cu_seqlens=cu_seqlens,
        output_final_state=True,
        use_fused_gdn_gating=True,
        A_log=A_log,
        dt_bias=dt_bias,
    )
    if missing == "A_log":
        kwargs["A_log"] = None
    elif missing == "dt_bias":
        kwargs["dt_bias"] = None
    else:
        kwargs["softplus_beta"] = 0.0

    with pytest.raises(ValueError):
        chunk_gated_delta_rule(q, k, v, **kwargs)


@pytest.mark.parametrize(
    "softplus_beta,softplus_threshold",
    SCOPE_PARAMS["test_prefill_fused_gdn_gating_matches_reference"][
        "softplus_beta,softplus_threshold"
    ],
)
def test_prefill_fused_gdn_gating_matches_reference(softplus_beta, softplus_threshold):
    """End-to-end: raw projections in, output matching the pure-torch gate chain
    followed by the pure-torch recurrence.

    matches_two_step pins fused gating against the standalone kernel, which would
    not catch the two agreeing on a wrong gate. This pins the gate math itself.
    """
    seq_lens = [64]
    num_q_heads = num_k_heads = 4
    num_v_heads = 16
    head_size = 64
    _skip_unless_supported(
        _backend_or_skip(),
        dtype="bfloat16",
        num_q_heads=num_q_heads,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_size=head_size,
        seq_lens=seq_lens,
    )

    torch.manual_seed(7)
    device = torch.device("xpu")
    total = sum(seq_lens)
    with device:
        q = torch.randn(total, num_q_heads, head_size, dtype=torch.bfloat16)
        k = torch.randn(total, num_k_heads, head_size, dtype=torch.bfloat16)
        q = torch.nn.functional.normalize(q.float(), p=2.0, dim=-1).bfloat16()
        k = torch.nn.functional.normalize(k.float(), p=2.0, dim=-1).bfloat16()
        v = torch.randn(total, num_v_heads, head_size, dtype=torch.bfloat16)
        # `a` and `A_log` together set the chunk's decay span, and the g_last
        # pivot loses accuracy once that span grows -- see "Why the pivot is at
        # g_last" in csrc/gdn/xe_3/README.md. `A_log` is the lever, since it
        # scales the per-token decay multiplicatively: the -1.5 offset puts the
        # span near e^12, well inside the accurate domain. Shrinking `a` alone
        # could not, because softplus(0) = 0.693 holds 64 tokens above e^40.
        # `b` only feeds sigmoid, which cannot overflow, so it keeps its range.
        a = torch.randn(total, num_v_heads, dtype=torch.float32) * 0.5
        b = torch.randn(total, num_v_heads, dtype=torch.float32) * 4.0
        A_log = torch.randn(num_v_heads, dtype=torch.float32) * 0.2 - 1.5
        dt_bias = torch.randn(num_v_heads, dtype=torch.float32) * 0.2
        cu_seqlens = torch.tensor(exclusive_cumsum(seq_lens), dtype=torch.int64)

    output, state = chunk_gated_delta_rule(
        q,
        k,
        v,
        a,
        b,
        scale=1.0,
        cu_seqlens=cu_seqlens,
        output_final_state=True,
        use_fused_gdn_gating=True,
        A_log=A_log,
        dt_bias=dt_bias,
        softplus_beta=softplus_beta,
        softplus_threshold=softplus_threshold,
    )
    torch.xpu.synchronize()

    ref_output, ref_state = _fp32_gating_reference(
        q, k, v, a, b, A_log, dt_bias, seq_lens, softplus_beta, softplus_threshold
    )
    torch.testing.assert_close(
        output,
        ref_output.to(device=device, dtype=torch.bfloat16),
        atol=3e-2,
        rtol=2e-2,
    )
    torch.testing.assert_close(state, ref_state.to(device), atol=1e-2, rtol=1e-2)


# ============================================================================
# Served deployment shape: Hk=16, Hv=64 (GQA 4), K=V=128, chunk-aligned lengths
# ============================================================================


@pytest.mark.parametrize(
    "seq_lens", SCOPE_PARAMS["test_prefill_served_shape"]["seq_lens"]
)
@pytest.mark.parametrize("dtype", SCOPE_PARAMS["test_prefill_served_shape"]["dtype"])
def test_prefill_served_shape(
    dtype: str,
    seq_lens: list[int],
    seed: int = int(os.environ.get("SEED", "0")),
):
    """The served GDN configuration, at a sequence long enough to exercise many
    chunks of state carry."""
    head_size = 128
    _test_prefill_kernel(
        gen_qkv,
        dtype,
        num_q_heads=16,
        num_k_heads=16,
        num_v_heads=64,
        head_size=head_size,
        block_size=64,
        seq_lens=seq_lens,
        scale=1.0 / math.sqrt(head_size),
        alpha=True,
        beta=True,
        seed=seed,
    )


@pytest.mark.parametrize(
    "seq_lens", SCOPE_PARAMS["test_prefill_kv_ratio_8"]["seq_lens"]
)
def test_prefill_kv_ratio_8(
    seq_lens: list[int], seed: int = int(os.environ.get("SEED", "0"))
):
    """kv_ratio 8, where launch 1 splits each k_head's v_heads over two items
    for mid-size prefills, against the reference."""
    head_size = 128
    _test_prefill_kernel(
        gen_qkv,
        "bfloat16",
        num_q_heads=16,
        num_k_heads=16,
        num_v_heads=128,
        head_size=head_size,
        block_size=64,
        seq_lens=seq_lens,
        scale=1.0 / math.sqrt(head_size),
        alpha=True,
        beta=True,
        seed=seed,
    )


@pytest.mark.parametrize(
    "num_q_heads, num_k_heads, num_v_heads",
    SCOPE_PARAMS["test_prefill_odd_kv_ratio"]["num_q_heads, num_k_heads, num_v_heads"],
)
def test_prefill_odd_kv_ratio(
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    seed: int = int(os.environ.get("SEED", "0")),
):
    """kv_ratio 5 and 7 over 2048 tokens, against the reference. A prime
    kv_ratio splits only into single v_heads, and 2048 tokens make too many
    (chunk, k_head) items for that, so each launch 1 item keeps all 5 or 7
    v_heads: its mask loop takes them two at a time, then the last one alone."""
    head_size = 128
    _test_prefill_kernel(
        gen_qkv,
        "bfloat16",
        num_q_heads=num_q_heads,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_size=head_size,
        block_size=64,
        seq_lens=[2048],
        scale=1.0 / math.sqrt(head_size),
        alpha=True,
        beta=True,
        seed=seed,
    )


# Launch 1's kernel; its 2nd template argument says whether it stores A^-1
# and o2 write-through, its last whether K's row norms come from the K.K^T
# diagonal.
_LAUNCH1_KERNEL = "ChunkComputeAO2InvKernel<"
# Launch 1's cooperative groups per Xe-core (kWgsPerXeCore work-groups of
# compute_A_o2_groups_per_wg groups each) and one round of them on CRI. The
# K-norm cases give the path launch 1 takes on CRI; a device whose round
# differs runs the same values but not the path check. Retuning either
# constant moves cases across the rule, and their expectations with it.
_LAUNCH1_GROUPS_PER_XE_CORE = 8
_CRI_LAUNCH1_GROUPS = 256
_K_NORM_PARAMS = "seq_lens, num_v_heads, head_size, from_gemm_on_cri"
# Hq = Hk of _profiled_l2norm_prefill.
_PROFILED_HEADS = 16


def _offset16(t: torch.Tensor) -> torch.Tensor:
    """A copy of t that starts 16 bytes into its allocation. The v2 prefill
    kernels decline such q/k/v (test_prefill_v2_16b_offset_qkv_falls_back_to_v1),
    so a test that checks the two-launch kernels' template arguments sees them
    run."""
    buf = torch.empty(t.numel() + 16 // t.element_size(), dtype=t.dtype, device=t.device)
    view = buf[16 // t.element_size() :].view(t.shape)
    view.copy_(t)
    return view


def _gen_qkv_offset16(*args, **kwargs):
    """gen_qkv with q, k and v 16 bytes into their allocations (_offset16)."""
    return tuple(_offset16(t) for t in gen_qkv(*args, **kwargs))


def _profiled_l2norm_prefill(
    seq_lens: list[int], num_v_heads: int, head_size: int, seed: int
) -> set[str]:
    """One bf16 prefill with the in-kernel q/k L2 norm (q and k go in
    unnormalized) under the profiler, checked against the reference. Returns
    the names of the kernels it ran.

    q, k and v start 16 bytes into their allocations. The v2 prefill kernels
    decline such inputs (test_prefill_v2_16b_offset_qkv_falls_back_to_v1), so
    launch 1, whose template arguments the callers check, runs on every shape.
    """
    num_heads = _PROFILED_HEADS
    _skip_unless_supported(
        _backend_or_skip(),
        dtype="bfloat16",
        num_q_heads=num_heads,
        num_k_heads=num_heads,
        num_v_heads=num_v_heads,
        head_size=head_size,
        seq_lens=seq_lens,
    )
    torch.random.manual_seed(seed)
    total = sum(seq_lens)
    device = torch.device("xpu")
    with device:
        q, k, v = gen_qkv(
            seq_lens, num_heads, num_heads, num_v_heads, head_size, torch.bfloat16
        )
        g = _rand_gate(total, num_v_heads)
        beta = torch.rand(total, num_v_heads)
        cu_seqlens = torch.tensor(exclusive_cumsum(seq_lens), dtype=torch.int64)
    scale = 1.0 / math.sqrt(head_size)

    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.XPU]) as prof:
        output, state = chunk_gated_delta_rule(
            _offset16(q),
            _offset16(k),
            _offset16(v),
            g=g,
            beta=beta,
            scale=scale,
            cu_seqlens=cu_seqlens,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        torch.xpu.synchronize()
    names = {e.name for e in prof.events()}

    def l2n(x):
        return qk_l2norm(x.float().cpu())

    ref_output, ref_state = blockwise_delta_rule(
        l2n(q),
        l2n(k),
        v.float().cpu(),
        seq_lens,
        scale_factor=scale,
        alpha=g.cpu(),
        beta=beta.cpu(),
        state_dtype=torch.float32,
    )
    torch.testing.assert_close(
        output,
        ref_output.to(device=device, dtype=torch.bfloat16),
        atol=3e-2,
        rtol=2e-2,
    )
    torch.testing.assert_close(
        state,
        ref_state.transpose(-1, -2).to(device),
        atol=1e-2,
        rtol=1e-2,
    )
    return names


def _launch1_kernel_name(names: set[str]) -> str:
    """The name of launch 1, which must have run once (the two-launch route).
    No recorded names skips the caller."""
    if not any("ChunkFwdOKernel" in n for n in names):
        pytest.skip("the profiler records no XPU kernel names in this build")
    launch1 = [n for n in names if _LAUNCH1_KERNEL in n]
    assert len(launch1) == 1, sorted(names)
    return launch1[0]


def _assert_launch1_k_norm_path(names: set[str], from_gemm_on_cri: bool) -> None:
    """Launch 1 ran once, and on CRI's grid with the expected K-norm path.

    The values match on either path, so the kernel name is what shows which
    one ran: no recorded names skips the check, a missing launch 1 fails it.
    """
    launch1 = _launch1_kernel_name(names)
    xe_cores = torch.xpu.get_device_properties().gpu_subslice_count
    if xe_cores * _LAUNCH1_GROUPS_PER_XE_CORE != _CRI_LAUNCH1_GROUPS:
        pytest.skip("the K-norm path expectations are for CRI's launch-1 grid")
    expected, other = ("true>", "false>") if from_gemm_on_cri else ("false>", "true>")
    assert f"NoConvPrologue, {expected}" in launch1, launch1
    assert f"NoConvPrologue, {other}" not in launch1, launch1


@pytest.mark.parametrize(
    _K_NORM_PARAMS,
    SCOPE_PARAMS["test_prefill_k_norms_either_side_of_gemm_rule"][_K_NORM_PARAMS],
)
def test_prefill_k_norms_either_side_of_gemm_rule(
    seq_lens: list[int],
    num_v_heads: int,
    head_size: int,
    from_gemm_on_cri: bool,
    seed: int = int(os.environ.get("SEED", "0")),
):
    """In-kernel q/k L2 norm against the reference, with K's row norms taken
    either from the K.K^T diagonal or gathered from K.

    The two sum K's squares in a different order, so they are not bit-identical
    to each other; each must stay within tolerance of the reference. Only the
    in-kernel norm reads them, so q and k go in unnormalized.
    """
    names = _profiled_l2norm_prefill(seq_lens, num_v_heads, head_size, seed)
    _assert_launch1_k_norm_path(names, from_gemm_on_cri)


# A ragged batch the op splits: one long sequence (at either end) and short
# ones, in the family the split is measured on (8 k heads, 24 v heads, fp32
# state, either gating).
_SPLIT_HEADS = (8, 8, 24)
_SPLIT_LONG, _SPLIT_SHORT, _SPLIT_NUM_SHORT = 16384, 1024, 15
_SINGLE_LAUNCH_KERNEL = "SingleLaunchPrefillKernel"
# Single-launch units per sequence: one per K head at V/K ratio 3.
_SPLIT_UNITS_PER_SEQ = _SPLIT_HEADS[1]
# The split runs only on the measured device size (kSplitXeCores in
# csrc/gdn/xe_3/gdn_prefill_xe3.cpp).
_SPLIT_XE_CORES = 32


def _skip_unless_split_runs() -> int:
    """Skip where the device is not the size the split runs on; returns the
    Xe-core count."""
    props = torch.xpu.get_device_properties()
    if not hasattr(props, "gpu_subslice_count"):
        pytest.skip("this torch build does not report the Xe-core count")
    xe = props.gpu_subslice_count
    if xe != _SPLIT_XE_CORES:
        pytest.skip(
            f"the split runs only on {_SPLIT_XE_CORES} Xe-cores, the device has {xe}"
        )
    return xe


def _skip_unless_split_fills(num_seqs: int) -> None:
    """The split takes a batch the single launch would fill the device with,
    and the per-part reference runs the rest on it too: skip where either
    count of units leaves Xe-cores idle (prefill_fills_device)."""
    xe = _skip_unless_split_runs()
    for units in (
        num_seqs * _SPLIT_UNITS_PER_SEQ,
        (num_seqs - 1) * _SPLIT_UNITS_PER_SEQ,
    ):
        rounds = -(-units // xe)
        if units < xe or 4 * units < 3 * xe * rounds:
            pytest.skip(f"{units} single-launch units do not fill {xe} Xe-cores")


def _split_inputs(
    seq_lens: list[int],
    initial_state: str | None = "random",
    fused_gating: bool = False,
):
    """Inputs of the split family; initial_state is "random", "zeros" or None.
    With fused_gating, g/beta hold the raw a/b projections, and A_log/dt_bias
    are set."""
    num_q_heads, num_k_heads, num_v_heads = _SPLIT_HEADS
    head_size = 128
    _skip_unless_supported(
        _backend_or_skip(),
        dtype="bfloat16",
        num_q_heads=num_q_heads,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_size=head_size,
        seq_lens=seq_lens,
    )
    torch.manual_seed(5)
    device = torch.device("xpu")
    q, k, v = (
        t.to(device)
        for t in gen_qkv(
            seq_lens, num_q_heads, num_k_heads, num_v_heads, head_size, torch.bfloat16
        )
    )
    k = torch.nn.functional.normalize(k, p=2.0, dim=-1)
    total = sum(seq_lens)
    if fused_gating:
        gates = {
            "g": torch.randn(total, num_v_heads, device=device).to(torch.bfloat16),
            "beta": torch.randn(total, num_v_heads, device=device).to(torch.bfloat16),
            "A_log": torch.randn(num_v_heads, device=device) * 0.2,
            "dt_bias": torch.randn(num_v_heads, device=device) * 0.2,
        }
    else:
        gates = {
            "g": _rand_gate(total, num_v_heads).float().to(device),
            "beta": torch.rand(total, num_v_heads).float().to(device),
        }
    return {
        "q": q,
        "k": k,
        "v": v,
        **gates,
        "initial_state": None
        if initial_state is None
        else (
            torch.randn(len(seq_lens), num_v_heads, head_size, head_size, device=device)
            * 0.1
            if initial_state == "random"
            else torch.zeros(
                len(seq_lens), num_v_heads, head_size, head_size, device=device
            )
        ),
        "scale": 1.0 / math.sqrt(head_size),
    }


def _run_seqs(
    inputs,
    seq_lens: list[int],
    first: int,
    last: int,
    host_offsets: bool = True,
    offsets_dtype=torch.int64,
    **op_kwargs,
):
    """The op on sequences [first, last) alone, with ``offsets_dtype`` host
    offsets (the device copy is int64) unless ``host_offsets`` is False, and
    ``op_kwargs`` passed on (with initial_state_indices, the initial state is
    the whole pool); returns the output, the final state and the
    kernel names it ran."""
    bounds = exclusive_cumsum(seq_lens)
    t0, t1 = bounds[first], bounds[last]
    cu_cpu = torch.tensor(
        [b - t0 for b in bounds[first : last + 1]], dtype=offsets_dtype
    )
    from torch.profiler import ProfilerActivity, profile

    init = inputs["initial_state"]
    if init is not None and "initial_state_indices" not in op_kwargs:
        init = init[first:last]
    with profile(activities=[ProfilerActivity.XPU]) as prof:
        out, state = chunk_gated_delta_rule(
            *(inputs[n][t0:t1] for n in ("q", "k", "v", "g", "beta")),
            scale=inputs["scale"],
            initial_state=init,
            cu_seqlens=cu_cpu.to(device="xpu", dtype=torch.int64),
            cu_seqlens_cpu=cu_cpu if host_offsets else None,
            output_final_state=True,
            **_split_gating_kwargs(inputs),
            **op_kwargs,
        )
        torch.xpu.synchronize()
    return out, state, {e.name for e in prof.events()}


def _split_gating_kwargs(inputs) -> dict:
    """The fused-gating arguments of _split_inputs(fused_gating=True)."""
    if "A_log" not in inputs:
        return {}
    return {
        "use_fused_gdn_gating": True,
        "A_log": inputs["A_log"],
        "dt_bias": inputs["dt_bias"],
    }


def _split_reference_gates(inputs):
    """g and beta on the host, formed from the raw projections under fused
    gating (softplus beta 1, threshold 20: the op's defaults)."""
    g, beta = inputs["g"].float().cpu(), inputs["beta"].float().cpu()
    if "A_log" not in inputs:
        return g, beta
    softplus = torch.nn.functional.softplus(
        g + inputs["dt_bias"].cpu(), beta=1.0, threshold=20.0
    )
    return torch.exp(-torch.exp(inputs["A_log"].cpu()) * softplus), torch.sigmoid(beta)


def _split_token_reference(inputs, seq_lens: list[int], first: int, last: int):
    """The fp32 token recurrence over sequences [first, last) of
    _split_inputs, each from its row of the initial state: their outputs
    [tokens, Hv, V] and final states [last - first, Hv, V, K], on the CPU.
    blockwise_delta_rule starts from zeros only."""
    bounds = exclusive_cumsum(seq_lens)
    g, beta = _split_reference_gates(inputs)
    q, k, v = (inputs[n].float().cpu() for n in ("q", "k", "v"))
    hv = v.size(1)
    q = q.repeat_interleave(hv // q.size(1), dim=1) * inputs["scale"]
    k = k.repeat_interleave(hv // k.size(1), dim=1)
    start = inputs["initial_state"].float().cpu()
    outs, finals = [], []
    for s in range(first, last):
        h = start[s].transpose(-1, -2).clone()  # [Hv, K, V]
        out = torch.empty(seq_lens[s], hv, v.size(2))
        for i, t in enumerate(range(bounds[s], bounds[s + 1])):
            h.mul_(g[t][:, None, None])
            delta = (v[t] - torch.matmul(k[t][:, None, :], h).squeeze(-2)) * beta[t][
                :, None
            ]
            h.add_(k[t][:, :, None] * delta[:, None, :])
            out[i] = torch.matmul(q[t][:, None, :], h).squeeze(-2)
        outs.append(out)
        finals.append(h.transpose(-1, -2))
    return torch.cat(outs), torch.stack(finals)


def _ran_split(names) -> bool:
    """Only a split call runs the single launch next to the two launches."""
    return any(_SINGLE_LAUNCH_KERNEL in n for n in names) and any(
        _FWD_O_KERNEL in n for n in names
    )


# Batches the op splits, with the long sequence first: each limit of
# find_ragged_split (csrc/gdn/xe_3/gdn_prefill_xe3.cpp), and the rest's own
# length balance (lengths_balanced), at its split side.
# test_prefill_ragged_batch_outside_split_runs_whole holds the other side of each.
_SPLIT_LIMIT_CASES = {
    "long_at_min": [_SPLIT_LONG] + [_SPLIT_SHORT] * _SPLIT_NUM_SHORT,
    "long_at_max_31_seqs": [2 * _SPLIT_LONG] + [_SPLIT_SHORT] * 31,
    "rest_7_seqs_mean_at_max": [_SPLIT_LONG] + [2048] * 7,
    "rest_31_seqs_mean_at_min": [_SPLIT_LONG] + [512] * 31,
    # Rest tokens one below twice the long sequence.
    "rest_tokens_at_max": [_SPLIT_LONG] + [1057] * 31,
    # Uneven rest, its longest sequence the most the rest's balance allows.
    "rest_longest_at_balance_max": [_SPLIT_LONG] + [1352] + [990] * 14,
}

# A rest with one 4096-token sequence among short ones: far from the rest's
# balance, so it runs whole.
_UNBALANCED_REST = [_SPLIT_LONG] + [_SPLIT_LONG // 4] + [768] * 14


@pytest.mark.parametrize(
    "seq_lens, long_first, offsets_dtype, fused_gating",
    [
        (_SPLIT_LIMIT_CASES["long_at_min"], True, torch.int64, False),
        (_SPLIT_LIMIT_CASES["long_at_min"], False, torch.int64, False),
        # Neither part ends on a chunk boundary.
        ([_SPLIT_LONG + 37] + [1000] * _SPLIT_NUM_SHORT, True, torch.int64, False),
        (_SPLIT_LIMIT_CASES["long_at_min"], False, torch.int32, False),
        (_SPLIT_LIMIT_CASES["long_at_max_31_seqs"], False, torch.int64, False),
        (_SPLIT_LIMIT_CASES["rest_7_seqs_mean_at_max"], True, torch.int64, False),
        (_SPLIT_LIMIT_CASES["rest_31_seqs_mean_at_min"], True, torch.int64, False),
        (_SPLIT_LIMIT_CASES["rest_tokens_at_max"], True, torch.int64, False),
        (_SPLIT_LIMIT_CASES["rest_longest_at_balance_max"], True, torch.int64, False),
        (_SPLIT_LIMIT_CASES["rest_longest_at_balance_max"], False, torch.int64, False),
        (_SPLIT_LIMIT_CASES["long_at_min"], True, torch.int64, True),
        ([_SPLIT_LONG + 37] + [1000] * _SPLIT_NUM_SHORT, False, torch.int64, True),
        # The long sequence starts at an odd token.
        ([_SPLIT_LONG] + [1001] * _SPLIT_NUM_SHORT, False, torch.int64, False),
    ],
    ids=[
        "long_first",
        "long_last",
        "chunk_tails",
        "int32_offsets",
        "long_at_max_31_seqs",
        "rest_7_seqs_mean_at_max",
        "rest_31_seqs_mean_at_min",
        "rest_tokens_at_max",
        "rest_balance_long_first",
        "rest_balance_long_last",
        "fused_gating_long_first",
        "fused_gating_chunk_tails_long_last",
        "long_last_odd_start",
    ],
)
def test_prefill_ragged_split_matches_per_part_calls(
    seq_lens: list[int], long_first: bool, offsets_dtype, fused_gating: bool
):
    """A ragged batch with host offsets runs its long sequence on a side
    stream and the short ones on the single launch, and gives the result of
    the two parts run as calls of their own, output and final state: bit for
    bit where the part's own call runs the kernels the split ran it on."""
    if not long_first:
        seq_lens = seq_lens[1:] + seq_lens[:1]
    inputs = _split_inputs(seq_lens, fused_gating=fused_gating)
    _skip_unless_split_fills(len(seq_lens))
    n = len(seq_lens)
    out, state, names = _run_seqs(inputs, seq_lens, 0, n, offsets_dtype=offsets_dtype)
    assert _ran_split(names), f"expected the split, ran {sorted(names)}"
    long_seq = (0, 1) if long_first else (n - 1, n)
    rest = (1, n) if long_first else (0, n - 1)
    bounds = exclusive_cumsum(seq_lens)

    # The long sequence: the split runs it on the two launches. On its own the
    # v2 prefill kernels would take it, so q, k and v go in 16 bytes into their
    # allocations: v2 and the single launch decline, the two launches run it
    # again, and the same kernels on the same input give the same bits.
    offset_inputs = {**inputs, **{t: _offset16(inputs[t]) for t in ("q", "k", "v")}}
    first, last = long_seq
    part_out, part_state, part_names = _run_seqs(offset_inputs, seq_lens, first, last)
    assert any(_FWD_O_KERNEL in name for name in part_names) and not any(
        _SINGLE_LAUNCH_KERNEL in name or "GdnPrefill" in name for name in part_names
    ), f"expected the two launches, ran {sorted(part_names)}"
    assert torch.equal(out[bounds[first] : bounds[last]], part_out), (
        "split output of the long sequence differs from its own call"
    )
    assert torch.equal(state[first:last], part_state), (
        "split state of the long sequence differs from its own call"
    )

    # The rest: the split runs it on the single launch. The single launch
    # needs every pointer on a 64-byte line and the v2 kernels take every such
    # call of this size first, so no input sends the rest's own call back to
    # the single launch.
    first, last = rest
    part_out, part_state, part_names = _run_seqs(inputs, seq_lens, first, last)
    assert not _ran_split(part_names)
    split_out, split_state = out[bounds[first] : bounds[last]], state[first:last]
    if any("GdnPrefill" in name for name in part_names):
        # Another kernel, another summation order: no bit-exact requirement.
        # Each side is held to the fp32 token recurrence from this test's
        # initial state, at the bound of
        # test_prefill_ragged_split_matches_reference.
        ref_out, ref_state = _split_token_reference(inputs, seq_lens, first, last)
        _assert_close_to_fp32_reference(
            "rest on its own", part_out, part_state, ref_out, ref_state
        )
        _assert_close_to_fp32_reference(
            "rest in the split", split_out, split_state, ref_out, ref_state
        )
    else:
        assert torch.equal(split_out, part_out), (
            "split output of the rest differs from its own call"
        )
        assert torch.equal(split_state, part_state), (
            "split state of the rest differs from its own call"
        )


@pytest.mark.parametrize("fresh_seq", [0, 5], ids=["long_fresh", "rest_seq_fresh"])
def test_prefill_ragged_split_reads_state_pool(fresh_seq: int):
    """A split call reading its initial states from a pool by
    initial_state_indices, one sequence starting fresh (-1), gives the bits of
    the same split call on those states gathered by hand."""
    seq_lens = _SPLIT_LIMIT_CASES["long_at_min"]
    n = len(seq_lens)
    inputs = _split_inputs(seq_lens)
    _skip_unless_split_fills(n)
    pool = torch.randn(n + 3, *inputs["initial_state"].shape[1:], device="xpu") * 0.1
    slots = torch.randperm(n + 3)[:n]
    slots[fresh_seq] = -1
    gathered = pool[slots.clamp(min=0).to("xpu")]
    gathered[fresh_seq] = 0
    want_out, want_state, names = _run_seqs(
        {**inputs, "initial_state": gathered}, seq_lens, 0, n
    )
    assert _ran_split(names), f"expected the split, ran {sorted(names)}"
    pool_before = pool.clone()
    out, state, names = _run_seqs(
        {**inputs, "initial_state": pool},
        seq_lens,
        0,
        n,
        initial_state_indices=slots.to("xpu"),
    )
    assert _ran_split(names), f"expected the split, ran {sorted(names)}"
    assert torch.equal(out, want_out), "pool output differs from gathered states"
    assert torch.equal(state, want_state), "pool state differs from gathered states"
    assert torch.equal(pool, pool_before), "the pool was written"


@pytest.mark.parametrize(
    "seq_lens, fused_gating",
    [
        (_SPLIT_LIMIT_CASES["long_at_min"], False),
        (
            _SPLIT_LIMIT_CASES["rest_longest_at_balance_max"][1:]
            + _SPLIT_LIMIT_CASES["rest_longest_at_balance_max"][:1],
            False,
        ),
        (_SPLIT_LIMIT_CASES["long_at_max_31_seqs"], False),
        (_SPLIT_LIMIT_CASES["long_at_min"], True),
        ([1001] * _SPLIT_NUM_SHORT + [_SPLIT_LONG], False),
    ],
    ids=[
        "long_first",
        "rest_balance_long_last",
        "long_at_max_31_seqs",
        "fused_gating_long_first",
        "long_last_odd_start",
    ],
)
def test_prefill_ragged_split_matches_reference(
    seq_lens: list[int], fused_gating: bool
):
    """A split call against the fp32 blockwise reference, from a zero
    initial state (the reference's), which still takes the split."""
    inputs = _split_inputs(seq_lens, initial_state="zeros", fused_gating=fused_gating)
    _skip_unless_split_fills(len(seq_lens))
    out, state, names = _run_seqs(inputs, seq_lens, 0, len(seq_lens))
    assert _ran_split(names), f"expected the split, ran {sorted(names)}"
    g, beta = _split_reference_gates(inputs)
    ref_out, ref_state = blockwise_delta_rule(
        inputs["q"].float().cpu(),
        inputs["k"].float().cpu(),
        inputs["v"].float().cpu(),
        seq_lens,
        scale_factor=inputs["scale"],
        alpha=g,
        beta=beta,
        state_dtype=torch.float32,
    )
    _assert_close_to_fp32_reference(
        "split", out, state, ref_out, ref_state.transpose(-1, -2)
    )


@pytest.mark.parametrize(
    "seq_lens",
    [
        # Short tokens below half the long sequence.
        [_SPLIT_LONG] + [512] * 7,
        # Long sequence below the split's minimum.
        [_SPLIT_LONG // 2] + [_SPLIT_SHORT] * _SPLIT_NUM_SHORT,
        # Two long sequences.
        [_SPLIT_LONG] * 2 + [_SPLIT_SHORT] * (_SPLIT_NUM_SHORT - 1),
        # Long sequence in the middle.
        [_SPLIT_SHORT] * 7 + [_SPLIT_LONG] + [_SPLIT_SHORT] * 8,
        # Long sequence above the split's maximum.
        [_SPLIT_LONG * 5 // 2] + [2048] * _SPLIT_NUM_SHORT,
        # Short tokens above half the long sequence but below the split's minimum.
        [_SPLIT_LONG * 5 // 4] + [_SPLIT_SHORT] * 13,
        # One past each limit of _SPLIT_LIMIT_CASES.
        [_SPLIT_LONG - 1] + [_SPLIT_SHORT] * _SPLIT_NUM_SHORT,
        [2 * _SPLIT_LONG + 1] + [_SPLIT_SHORT] * 31,
        # Six rest sequences of the largest mean also fall below the rest's
        # minimum tokens: no batch fails on the count alone.
        [_SPLIT_LONG] + [2048] * 6,
        [_SPLIT_LONG] + [512] * 32,
        [_SPLIT_LONG] + [511] * 31,
        [_SPLIT_LONG] + [2049] * 7,
        # Rest sequences one token past their balance, and far past it.
        [_SPLIT_LONG] + [1353] + [990] * 14,
        _UNBALANCED_REST,
        # Rest tokens above twice the long sequence.
        [_SPLIT_LONG] + [1058] * 31,
    ],
    ids=[
        "short_rest",
        "long_too_short",
        "two_long",
        "long_in_middle",
        "long_too_long",
        "rest_too_few_tokens",
        "long_below_min",
        "long_above_max",
        "rest_6_seqs",
        "rest_32_seqs",
        "rest_mean_below_min",
        "rest_mean_above_max",
        "rest_balance_above_max",
        "rest_unbalanced",
        "rest_tokens_above_max",
    ],
)
def test_prefill_ragged_batch_outside_split_runs_whole(seq_lens: list[int]):
    """A batch outside the split's range runs as one call even with host
    offsets."""
    inputs = _split_inputs(seq_lens)
    _skip_unless_split_runs()
    _, _, names = _run_seqs(inputs, seq_lens, 0, len(seq_lens))
    assert not _ran_split(names), f"expected no split, ran {sorted(names)}"


@pytest.mark.parametrize(
    "seq_lens",
    [_SPLIT_LIMIT_CASES["long_at_min"], _UNBALANCED_REST],
    ids=["split_lengths", "unbalanced_rest"],
)
def test_prefill_ragged_split_batch_without_initial_state_runs_whole(
    seq_lens: list[int],
):
    """Without an initial state the single launch is never taken, so a batch
    the op would split runs as one call; it matches the reference."""
    inputs = _split_inputs(seq_lens, initial_state=None)
    _skip_unless_split_runs()
    out, state, names = _run_seqs(inputs, seq_lens, 0, len(seq_lens))
    assert not _ran_split(names), f"expected no split, ran {sorted(names)}"
    ref_out, ref_state = blockwise_delta_rule(
        inputs["q"].float().cpu(),
        inputs["k"].float().cpu(),
        inputs["v"].float().cpu(),
        seq_lens,
        scale_factor=inputs["scale"],
        alpha=inputs["g"].cpu(),
        beta=inputs["beta"].cpu(),
        state_dtype=torch.float32,
    )
    _assert_close_to_fp32_reference(
        "no initial state", out, state, ref_out, ref_state.transpose(-1, -2)
    )


def test_prefill_ragged_split_batch_with_checkpoints_runs_whole():
    """With state checkpoints a batch the op would split runs as one call; it
    matches the reference, and the long sequence's checkpoint at its last
    token is its final state."""
    seq_lens = _SPLIT_LIMIT_CASES["long_at_min"]
    inputs = _split_inputs(seq_lens, initial_state="zeros")
    _skip_unless_split_fills(len(seq_lens))
    every = _SPLIT_LONG
    cu_starts = _checkpoint_cu_starts(seq_lens, every)
    # One spare row past the last checkpoint, which must stay unwritten.
    rows = torch.full(
        (cu_starts[-1] + 1, *inputs["initial_state"].shape[1:]),
        float("nan"),
        device="xpu",
    )
    out, state, names = _run_seqs(
        inputs,
        seq_lens,
        0,
        len(seq_lens),
        state_checkpoints=rows[:-1],
        checkpoint_cu_starts=torch.tensor(cu_starts, dtype=torch.int64, device="xpu"),
        checkpoint_every_n_tokens=every,
    )
    assert not _ran_split(names), f"expected no split, ran {sorted(names)}"
    assert cu_starts[-1] == 1 and rows[-1].isnan().all()
    torch.testing.assert_close(rows[0], state[0], atol=1e-3, rtol=1e-3)
    ref_out, ref_state = blockwise_delta_rule(
        inputs["q"].float().cpu(),
        inputs["k"].float().cpu(),
        inputs["v"].float().cpu(),
        seq_lens,
        scale_factor=inputs["scale"],
        alpha=inputs["g"].cpu(),
        beta=inputs["beta"].cpu(),
        state_dtype=torch.float32,
    )
    _assert_close_to_fp32_reference(
        "checkpoints", out, state, ref_out, ref_state.transpose(-1, -2)
    )


def test_prefill_ragged_split_batch_without_host_offsets_runs_whole():
    """Without host offsets a batch the op would split runs as one call."""
    seq_lens = [_SPLIT_LONG] + [_SPLIT_SHORT] * _SPLIT_NUM_SHORT
    inputs = _split_inputs(seq_lens)
    _skip_unless_split_runs()
    _, _, names = _run_seqs(inputs, seq_lens, 0, len(seq_lens), host_offsets=False)
    assert not _ran_split(names), f"expected no split, ran {sorted(names)}"


@pytest.mark.parametrize("launch_mode", ["single", "two"])
def test_prefill_ragged_split_skipped_by_forced_launch_mode(launch_mode: str):
    """A forced launch_mode never splits a batch that auto would split."""
    seq_lens = [_SPLIT_LONG] + [_SPLIT_SHORT] * _SPLIT_NUM_SHORT
    inputs = _split_inputs(seq_lens)
    _skip_unless_split_fills(len(seq_lens))
    _, _, names = _run_seqs(inputs, seq_lens, 0, len(seq_lens))
    assert _ran_split(names), f"expected the split, ran {sorted(names)}"
    _, _, names = _run_seqs(inputs, seq_lens, 0, len(seq_lens), launch_mode=launch_mode)
    assert not _ran_split(names), f"expected no split, ran {sorted(names)}"


@pytest.mark.skipif(
    not hasattr(torch.xpu, "XPUGraph"), reason="torch.xpu graph capture unavailable"
)
def test_prefill_ragged_split_batch_captures_in_graph(monkeypatch):
    """A batch the op would split captures in an XPU graph as one call (the
    parts' offsets would be baked into the graph): a replay matches the fp32
    reference, and after the offsets move the long sequence to the end it
    equals a graph captured on the moved offsets bit for bit."""
    monkeypatch.delenv("DEEPKLOX_GDN_VALIDATE", raising=False)
    seq_lens = [_SPLIT_LONG] + [_SPLIT_SHORT] * _SPLIT_NUM_SHORT
    inputs = _split_inputs(seq_lens, initial_state="zeros")
    _skip_unless_split_fills(len(seq_lens))
    _, _, names = _run_seqs(inputs, seq_lens, 0, len(seq_lens))
    assert _ran_split(names), f"expected the split, ran {sorted(names)}"
    cu_cpu = torch.tensor(exclusive_cumsum(seq_lens), dtype=torch.int64)
    cu = cu_cpu.to("xpu")

    def run():
        return chunk_gated_delta_rule(
            *(inputs[n] for n in ("q", "k", "v", "g", "beta")),
            scale=inputs["scale"],
            initial_state=inputs["initial_state"],
            cu_seqlens=cu,
            cu_seqlens_cpu=cu_cpu,
            output_final_state=True,
        )

    side = torch.xpu.Stream()
    side.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(side):
        run()
    torch.xpu.current_stream().wait_stream(side)

    def capture():
        graph = torch.xpu.XPUGraph()
        with torch.xpu.graph(graph, stream=side):
            out, state = run()
        return graph, out, state

    def replay(graph, out, state):
        # Capture may run work eagerly; NaNs make the replay recompute every value.
        out.fill_(float("nan"))
        state.fill_(float("nan"))
        graph.replay()
        torch.xpu.synchronize()
        return out.clone(), state.clone()

    graph, graph_out, graph_state = capture()
    out, state = replay(graph, graph_out, graph_state)
    ref_out, ref_state = blockwise_delta_rule(
        *(inputs[n].float().cpu() for n in ("q", "k", "v")),
        seq_lens,
        scale_factor=inputs["scale"],
        alpha=inputs["g"].float().cpu(),
        beta=inputs["beta"].float().cpu(),
        state_dtype=torch.float32,
    )
    _assert_close_to_fp32_reference(
        "replay", out, state, ref_out, ref_state.transpose(-1, -2)
    )

    moved = seq_lens[1:] + seq_lens[:1]
    _, _, names = _run_seqs(inputs, moved, 0, len(moved))
    assert _ran_split(names), f"expected the split, ran {sorted(names)}"
    cu_cpu.copy_(torch.tensor(exclusive_cumsum(moved), dtype=torch.int64))
    cu.copy_(cu_cpu)
    moved_out, moved_state = replay(graph, graph_out, graph_state)
    fresh_out, fresh_state = replay(*capture())
    torch.testing.assert_close(moved_out, fresh_out, atol=0, rtol=0)
    torch.testing.assert_close(moved_state, fresh_state, atol=0, rtol=0)


@pytest.mark.skipif(
    not hasattr(torch.xpu, "XPUGraph"), reason="torch.xpu graph capture unavailable"
)
def test_prefill_ragged_split_skips_recording_side_stream(monkeypatch):
    """An eager call whose side stream from the pool is recording a graph runs
    whole: none of its work goes into that graph, and it matches the fp32
    reference."""
    monkeypatch.delenv("DEEPKLOX_GDN_VALIDATE", raising=False)
    seq_lens = [_SPLIT_LONG] + [_SPLIT_SHORT] * _SPLIT_NUM_SHORT
    inputs = _split_inputs(seq_lens, initial_state="zeros")
    _skip_unless_split_fills(len(seq_lens))
    _, _, names = _run_seqs(inputs, seq_lens, 0, len(seq_lens))
    assert _ran_split(names), f"expected the split, ran {sorted(names)}"
    cu_cpu = torch.tensor(exclusive_cumsum(seq_lens), dtype=torch.int64)
    cu = cu_cpu.to("xpu")

    recording = torch.xpu.Stream()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph, stream=recording):
        torch.empty(1, device="xpu").zero_()  # the graph is not empty
        # The pool hands out its streams round-robin (capture start takes
        # some): draw up to the recording stream, take one full turn to learn
        # the pool size, then step it so the op's next pick is the recording
        # stream.
        for _ in range(64):
            if torch.xpu.Stream() == recording:
                break
        pool = [torch.xpu.Stream()]
        while pool[-1] != recording:
            assert len(pool) <= 64, "stream pool did not wrap"
            pool.append(torch.xpu.Stream())
        eager = pool[0]
        for _ in range(len(pool) - 1):
            torch.xpu.Stream()
        with torch.xpu.stream(eager):
            out, state = chunk_gated_delta_rule(
                *(inputs[n] for n in ("q", "k", "v", "g", "beta")),
                scale=inputs["scale"],
                initial_state=inputs["initial_state"],
                cu_seqlens=cu,
                cu_seqlens_cpu=cu_cpu,
                output_final_state=True,
            )
        assert torch.xpu.Stream() == eager, "the op did not pick the recording stream"
    torch.xpu.synchronize()
    ref_out, ref_state = blockwise_delta_rule(
        *(inputs[n].float().cpu() for n in ("q", "k", "v")),
        seq_lens,
        scale_factor=inputs["scale"],
        alpha=inputs["g"].float().cpu(),
        beta=inputs["beta"].float().cpu(),
        state_dtype=torch.float32,
    )
    _assert_close_to_fp32_reference(
        "eager", out, state, ref_out, ref_state.transpose(-1, -2)
    )


@pytest.mark.parametrize(
    "B_of_x, HK, HV, L, expected_kernel",
    [
        # B from the Xe-core count X: (num, den, off) = ceil(num * X / den) + off,
        # the first B on the passing side of a `den * B >= num * X` gate; a fourth
        # "floor" element rounds down instead, for the `2u > X` gate.
        # G=3 gate edges: B*HK X/2 - 1 / X/2 (SmallBatch vs MidBatch VS2), 3X/4 - 1 / 3X/4
        # (VS2 vs VS1), L 1023/1024 (MidBatch VS1 vs FullChip), and below L 256 MidBatch
        # VS1 up to one round (B*HK X) only.
        ((1, 2, -1), 1, 3, 256, "GdnPrefillSmallBatchP1Kernel"),
        ((1, 2, 0), 1, 3, 256, "GdnPrefillMidBatchKernel<float, 3, 2>"),
        ((3, 4, -1), 1, 3, 256, "GdnPrefillMidBatchKernel<float, 3, 2>"),
        ((3, 4, 0), 1, 3, 256, "GdnPrefillMidBatchKernel<float, 3, 1>"),
        ((3, 4, 0), 1, 3, 1023, "GdnPrefillMidBatchKernel<float, 3, 1>"),
        ((3, 4, 0), 1, 3, 1024, "GdnPrefillFullChipKernel<float, 3, 1>"),
        ((1, 1, 0), 1, 3, 128, "GdnPrefillMidBatchKernel<float, 3, 1>"),
        ((1, 1, 1), 1, 3, 128, None),
        # Even-G gate edges: u = B*(HV/2) = 3X/8 - 1 / 3X/8 and X/2 / X/2 + 1
        # (FullChip<2, VS2> vs VS1).
        ((3, 8, -1), 1, 2, 128, "GdnPrefillFullChipKernel<float, 2, 2>"),
        ((3, 8, 0), 1, 2, 128, "GdnPrefillFullChipKernel<float, 2, 2>"),
        ((1, 2, 0, "floor"), 1, 2, 128, "GdnPrefillFullChipKernel<float, 2, 2>"),
        ((1, 2, 1, "floor"), 1, 2, 128, "GdnPrefillFullChipKernel<float, 2, 1>"),
    ],
)
def test_prefill_v2_gate_boundaries_match_reference(B_of_x, HK, HV, L, expected_kernel):
    """Both sides of every v2 prefill dispatch gate hit the expected kernel (None: no v2
    prefill kernel) and match FP32 ref."""
    _check_v2_gate(B_of_x, HK, HV, L, expected_kernel, host_offsets=True)


@pytest.mark.parametrize(
    "B_of_x, HK, HV, L, expected_kernel",
    [
        # One round past X sequences of 64 tokens: the token count is past the
        # FullChip gate, the mean length takes no v2 kernel (as with host offsets).
        ((1, 1, 1), 1, 3, 64, None),
        # Mean length 256: MidBatch VS1, the kernel host offsets pick.
        ((1, 1, 1), 1, 3, 256, "GdnPrefillMidBatchKernel<float, 3, 1>"),
    ],
)
def test_prefill_v2_g3_gate_without_host_offsets_uses_mean_length(
    B_of_x, HK, HV, L, expected_kernel
):
    """Without host offsets the G=3 v2 gates read the mean
    sequence length, not the token count, so a batch of short sequences keeps
    the kernel it gets with host offsets."""
    _check_v2_gate(B_of_x, HK, HV, L, expected_kernel, host_offsets=False)


@pytest.mark.parametrize(
    "B_of_x, L, expected_kernel",
    [
        ((1, 2, -1), 256, "GdnPrefillSmallBatchP1Kernel"),
        ((3, 4, 0), 256, "GdnPrefillMidBatchKernel<float, 3, 1>"),
        ((3, 4, 0), 1024, "GdnPrefillFullChipKernel<float, 3, 1>"),
    ],
)
@pytest.mark.parametrize(
    "case",
    ["beta_2p-60", "beta_2p-120_key_2p39", "q_2p30_scale_2p30", "qk_2p39_scale_2p-80"],
)
def test_prefill_v2_factored_mask_keeps_tiny_beta_coupling(case, B_of_x, L, expected_kernel):
    """A chunk's decay span inside the factored masks' range, with operands at
    the edges of the fp32 range. Token 1 of each sequence decays by 70 (79)
    nats; tokens 2..63 do not decay, so their entries fall both within a
    16-token block and across blocks. Held per row on those outputs, relative
    to the fp32 reference.

    beta_2p-60: betas of 2^-60 after a v row of 2^60: e^{g} beta r_k is below
    the smallest fp32 denormal, but each L entry to that row is 2^-61 and adds
    0.5 to U against it. Token 1: k = e0, v = 2^60, beta 1. Tokens 2..63:
    k = (e0 + sqrt(3) e1) / 2, q = e1, beta 2^-60.

    beta_2p-120_key_2p39: the same coupling with beta 2^-120 after v = 2^120
    and keys 2^39 (e0 + e1) for tokens 2..63: beta r_k rounds to 0 from two
    nonzero factors, while the L entry is 2^-120 / sqrt(2).

    q_2p30_scale_2p30: k = e0 and q = 2^30 e0 with scale 2^30, beta 0.5, both
    cumulative decays at -79: K.Q^T times e^{-g_row} passes the fp32 range
    before e^{g_col} cancels it, while each M entry is about 2^30. Its 62
    equal keys make every output a long sum of U rows, which the bf16 chunk
    forms round at a few 1e-2 at scale 1 (ours too), so its rows are held to
    the same kernel's run at scale 1 instead.

    qk_2p39_scale_2p-80: random q and k directions of norm 2^39 for tokens
    1..63 with scale 2^-80, v of about 2^80, beta 0.5, no decay:
    r_k r_q e^{-g_row} e^{g_col} is about 2^-158 and rounds to 0 in the
    factored masks, while M entries are up to 2^-80 and add up to about 1 to an
    output."""
    if not torch.xpu.is_available() or not _C.is_xe3p():
        pytest.skip("Xe3P only")
    from torch.profiler import ProfilerActivity, profile

    num, den, off = B_of_x
    x = torch.xpu.get_device_properties().gpu_subslice_count
    B = -(-num * x // den) + off
    HK, HV, K = 1, 3, 128
    torch.manual_seed(31)
    seq_lens = [L] * B
    total = B * L
    q = torch.randn(total, HK, K) * 0.2
    k = torch.randn(total, HK, K) * 0.2
    v = torch.randn(total, HV, K) * 0.2
    g = torch.exp(-torch.rand(total, HV) * 0.1)
    beta = torch.sigmoid(torch.randn(total, HV))
    starts = torch.tensor(exclusive_cumsum(seq_lens)[:-1])
    first = starts + 1
    later = (starts[:, None] + torch.arange(2, 64)).reshape(-1)
    scale = K**-0.5
    k[first] = 0.0
    k[first, :, 0] = 1.0
    q[first] = 0.0
    q[first, :, 1] = 1.0
    k[later] = 0.0
    q[later] = 0.0
    g[later] = 1.0
    if case == "q_2p30_scale_2p30":
        scale = 2.0**30
        q[first, :, 1] = 0.0
        q[first, :, 0] = 2.0**30
        beta[first] = 0.5
        g[first] = math.exp(-79.0)
        k[later, :, 0] = 1.0
        q[later, :, 0] = 2.0**30
        beta[later] = 0.5
    elif case == "qk_2p39_scale_2p-80":
        scale = 2.0**-80
        rows = torch.cat([first, later])
        unit = torch.nn.functional.normalize(
            torch.randn(2, rows.numel(), HK, K), dim=-1
        )
        k[rows], q[rows] = unit[0] * 2.0**39, unit[1] * 2.0**39
        v[rows] *= 2.0**80
        beta[rows] = 0.5
        g[first] = 1.0
    else:
        big = 2.0**60 if case == "beta_2p-60" else 2.0**120
        v[first] = big
        beta[first] = 1.0
        g[first] = math.exp(-70.0)
        if case == "beta_2p-60":
            k[later, :, 0] = 0.5
            k[later, :, 1] = 0.75**0.5
        else:
            k[later, :, 0] = 2.0**39
            k[later, :, 1] = 2.0**39
        q[later, :, 1] = 1.0
        beta[later] = 1.0 / big
    q, k, v = (t.to(torch.bfloat16) for t in (q, k, v))
    cu_cpu = torch.tensor(exclusive_cumsum(seq_lens), dtype=torch.int64)

    def row_errors(run_scale):
        with profile(activities=[ProfilerActivity.XPU]) as prof:
            out, _ = chunk_gated_delta_rule(
                q.xpu(), k.xpu(), v.xpu(), g=g.xpu(), beta=beta.xpu(), scale=run_scale,
                cu_seqlens=cu_cpu.xpu(), cu_seqlens_cpu=cu_cpu,
                use_qk_l2norm_in_kernel=True, output_final_state=True,
            )
            torch.xpu.synchronize()
        names = {e.name for e in prof.events() if e.name}
        assert any(expected_kernel in n for n in names), f"expected {expected_kernel}, saw {sorted(names)}"
        ref_out, _ = blockwise_delta_rule(
            torch.nn.functional.normalize(q.float(), dim=-1, eps=1e-6),
            torch.nn.functional.normalize(k.float(), dim=-1, eps=1e-6),
            v.float(), seq_lens, scale_factor=run_scale, alpha=g, beta=beta,
            state_dtype=torch.float32,
        )
        got, ref = out.float().cpu()[later], ref_out.float()[later]
        assert torch.isfinite(got).all(), f"output is not finite at scale {run_scale}"
        return (got - ref).norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-6)

    row_err = row_errors(scale)
    if case == "q_2p30_scale_2p30":
        plain = row_errors(1.0)
        gap = (row_err - plain).abs().max()
        assert gap < 1e-3, f"scale 2^30 row errors differ from scale 1 by up to {gap:.3g}"
    else:
        assert row_err.max() < 2e-2, f"largest relative row error: {row_err.max():.3g}"


def _check_v2_gate(B_of_x, HK, HV, L, expected_kernel, host_offsets):
    if not torch.xpu.is_available() or not _C.is_xe3p():
        pytest.skip("Xe3P only")
    from torch.profiler import ProfilerActivity, profile

    num, den, off, *rounding = B_of_x
    x = torch.xpu.get_device_properties().gpu_subslice_count
    B = (num * x // den if rounding == ["floor"] else -(-num * x // den)) + off
    torch.manual_seed(19)
    K = V = 128
    seq_lens = [L] * B
    total = B * L
    q = torch.randn(total, HK, K, dtype=torch.bfloat16, device="xpu") * 0.2
    k = torch.randn(total, HK, K, dtype=torch.bfloat16, device="xpu") * 0.2
    v = torch.randn(total, HV, V, dtype=torch.bfloat16, device="xpu") * 0.2
    g = torch.exp(-torch.rand(total, HV, dtype=torch.float32, device="xpu") * 0.1)
    beta = torch.sigmoid(torch.randn(total, HV, dtype=torch.float32, device="xpu"))
    cu_cpu = torch.tensor(exclusive_cumsum(seq_lens), dtype=torch.int64)
    cu = cu_cpu.to("xpu")
    scale = K**-0.5
    with profile(activities=[ProfilerActivity.XPU]) as prof:
        out, state = chunk_gated_delta_rule(
            q, k, v, g=g, beta=beta, scale=scale, cu_seqlens=cu,
            cu_seqlens_cpu=cu_cpu if host_offsets else None,
            use_qk_l2norm_in_kernel=True, output_final_state=True,
        )
        torch.xpu.synchronize()
    names = {e.name for e in prof.events() if e.name}
    assert names, "the profiler saw no XPU kernel"
    if expected_kernel is None:
        assert not any("GdnPrefill" in n for n in names), f"a v2 prefill kernel ran: {sorted(names)}"
    else:
        assert any(expected_kernel in n for n in names), f"expected {expected_kernel}, saw {sorted(names)}"
    ref_out, ref_state = blockwise_delta_rule(
        torch.nn.functional.normalize(q.float().cpu(), dim=-1, eps=1e-6),
        torch.nn.functional.normalize(k.float().cpu(), dim=-1, eps=1e-6),
        v.float().cpu(),
        seq_lens, scale_factor=scale, alpha=g.float().cpu(), beta=beta.float().cpu(),
        state_dtype=torch.float32,
    )
    _assert_close_to_fp32_reference(
        f"v2_gate_B{B}_HK{HK}_HV{HV}_L{L}", out, state, ref_out, ref_state.transpose(-1, -2)
    )


def test_prefill_v2_16b_offset_qkv_falls_back_to_v1():
    """16 B-offset (non-64 B-aligned) Q/K/V falls back to v1 and matches the reference."""
    if not torch.xpu.is_available() or not _C.is_xe3p():
        pytest.skip("Xe3P only")
    from torch.profiler import ProfilerActivity, profile

    torch.manual_seed(23)
    B, HK, HV, L, K = 3, 8, 24, 1024, 128
    total = B * L
    seq_lens = [L] * B
    def make_off16(shape):
        n = 1
        for d in shape:
            n *= d
        buf = torch.empty(n + 8, dtype=torch.bfloat16, device="xpu")
        t = buf[8:].view(shape)  # +16 B offset
        t.normal_(0, 0.2)
        return t
    q, k, v = make_off16((total, HK, K)), make_off16((total, HK, K)), make_off16((total, HV, K))
    g = torch.exp(-torch.rand(total, HV, dtype=torch.float32, device="xpu") * 0.1)
    beta = torch.sigmoid(torch.randn(total, HV, dtype=torch.float32, device="xpu"))
    cu = torch.tensor(exclusive_cumsum(seq_lens), dtype=torch.int64, device="xpu")
    scale = K**-0.5
    with profile(activities=[ProfilerActivity.XPU]) as prof:
        out, state = chunk_gated_delta_rule(
            q, k, v, g=g, beta=beta, scale=scale, cu_seqlens=cu,
            use_qk_l2norm_in_kernel=True, output_final_state=True,
        )
        torch.xpu.synchronize()
    names = {e.name for e in prof.events() if e.name}
    assert not any("GdnPrefill" in n for n in names), f"expected v1 fallback, saw {sorted(names)}"
    ref_out, ref_state = blockwise_delta_rule(
        torch.nn.functional.normalize(q.float().cpu(), dim=-1, eps=1e-6),
        torch.nn.functional.normalize(k.float().cpu(), dim=-1, eps=1e-6),
        v.float().cpu(),
        seq_lens, scale_factor=scale, alpha=g.float().cpu(), beta=beta.float().cpu(),
        state_dtype=torch.float32,
    )
    _assert_close_to_fp32_reference("v2_off16", out, state, ref_out, ref_state.transpose(-1, -2))


def test_prefill_smallbatch_covers_sequences_past_the_mean_length():
    """Without host offsets the op knows no longest sequence: the G=3 gate
    picks SmallBatch by the mean length (512 for sequences of 768 and 256
    tokens), and the kernel sizes its chunk count from the token count, so
    every chunk of the 768-token sequence still runs and the result matches
    the fp32 reference."""
    if not torch.xpu.is_available() or not _C.is_xe3p():
        pytest.skip("Xe3P only")
    from torch.profiler import ProfilerActivity, profile

    torch.manual_seed(29)
    HK, HV, K = 1, 3, 128
    seq_lens = [768, 256]
    total = sum(seq_lens)
    q = torch.randn(total, HK, K, dtype=torch.bfloat16, device="xpu") * 0.2
    k = torch.randn(total, HK, K, dtype=torch.bfloat16, device="xpu") * 0.2
    v = torch.randn(total, HV, K, dtype=torch.bfloat16, device="xpu") * 0.2
    g = torch.exp(-torch.rand(total, HV, dtype=torch.float32, device="xpu") * 0.1)
    beta = torch.sigmoid(torch.randn(total, HV, dtype=torch.float32, device="xpu"))
    cu = torch.tensor(exclusive_cumsum(seq_lens), dtype=torch.int64, device="xpu")
    scale = K**-0.5
    with profile(activities=[ProfilerActivity.XPU]) as prof:
        out, state = chunk_gated_delta_rule(
            q,
            k,
            v,
            g=g,
            beta=beta,
            scale=scale,
            cu_seqlens=cu,
            use_qk_l2norm_in_kernel=True,
            output_final_state=True,
        )
        torch.xpu.synchronize()
    names = {e.name for e in prof.events() if e.name}
    assert any("GdnPrefillSmallBatchP1Kernel" in name for name in names), (
        f"expected the SmallBatch kernel, saw {sorted(names)}"
    )
    ref_out, ref_state = blockwise_delta_rule(
        torch.nn.functional.normalize(q.float().cpu(), dim=-1, eps=1e-6),
        torch.nn.functional.normalize(k.float().cpu(), dim=-1, eps=1e-6),
        v.float().cpu(),
        seq_lens,
        scale_factor=scale,
        alpha=g.float().cpu(),
        beta=beta.float().cpu(),
        state_dtype=torch.float32,
    )
    _assert_close_to_fp32_reference(
        "past_mean", out, state, ref_out, ref_state.transpose(-1, -2)
    )



@pytest.mark.skipif(
    not hasattr(torch.xpu, "XPUGraph"), reason="torch.xpu graph capture unavailable"
)
def test_prefill_smallbatch_graph_replay_with_a_longer_sequence(monkeypatch):
    """A SmallBatch call recorded in an XPU graph with host offsets does not
    bake the recording's longest sequence into its chunk count: recorded with
    two sequences of 256 tokens and replayed with 448 and 64 (the offsets
    rewritten in place, the same token count), every chunk of the longer
    sequence runs and the result matches the fp32 reference."""
    if not torch.xpu.is_available() or not _C.is_xe3p():
        pytest.skip("Xe3P only")
    from torch.profiler import ProfilerActivity, profile

    # The validate switch reads the offsets back, which capture rejects.
    monkeypatch.delenv("DEEPKLOX_GDN_VALIDATE", raising=False)
    torch.manual_seed(31)
    HK, HV, K = 1, 3, 128
    recorded, replayed = [256, 256], [448, 64]
    total = sum(recorded)
    q = torch.randn(total, HK, K, dtype=torch.bfloat16, device="xpu") * 0.2
    k = torch.randn(total, HK, K, dtype=torch.bfloat16, device="xpu") * 0.2
    v = torch.randn(total, HV, K, dtype=torch.bfloat16, device="xpu") * 0.2
    g = torch.exp(-torch.rand(total, HV, dtype=torch.float32, device="xpu") * 0.1)
    beta = torch.sigmoid(torch.randn(total, HV, dtype=torch.float32, device="xpu"))
    cu_cpu = torch.tensor(exclusive_cumsum(recorded), dtype=torch.int64)
    cu = cu_cpu.to("xpu")
    scale = K**-0.5
    out = torch.empty(total, HV, K, dtype=torch.bfloat16, device="xpu")
    state = torch.empty(len(recorded), HV, K, K, dtype=torch.float32, device="xpu")

    def call():
        out.fill_(float("nan"))
        state.fill_(float("nan"))
        chunk_gated_delta_rule(
            q,
            k,
            v,
            g=g,
            beta=beta,
            scale=scale,
            cu_seqlens=cu,
            cu_seqlens_cpu=cu_cpu,
            use_qk_l2norm_in_kernel=True,
            output_final_state=True,
            output=out,
            output_state=state,
        )

    with profile(activities=[ProfilerActivity.XPU]) as prof:
        call()
        torch.xpu.synchronize()
    names = {e.name for e in prof.events() if e.name}
    assert any("GdnPrefillSmallBatchP1Kernel" in name for name in names), (
        f"expected the SmallBatch kernel, saw {sorted(names)}"
    )
    side = torch.xpu.Stream()
    side.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(side):
        call()
    torch.xpu.current_stream().wait_stream(side)
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph, stream=side):
        call()

    for seq_lens in (recorded, replayed):
        cu_cpu.copy_(torch.tensor(exclusive_cumsum(seq_lens)))
        cu.copy_(cu_cpu.to(cu.device))
        graph.replay()
        torch.xpu.synchronize()
        ref_out, ref_state = blockwise_delta_rule(
            torch.nn.functional.normalize(q.float().cpu(), dim=-1, eps=1e-6),
            torch.nn.functional.normalize(k.float().cpu(), dim=-1, eps=1e-6),
            v.float().cpu(),
            seq_lens,
            scale_factor=scale,
            alpha=g.float().cpu(),
            beta=beta.float().cpu(),
            state_dtype=torch.float32,
        )
        _assert_close_to_fp32_reference(
            f"replay {seq_lens}", out, state, ref_out, ref_state.transpose(-1, -2)
        )


@pytest.mark.parametrize(
    "state_dtype, ckpt_dtype, seq_len, every, expected_p2",
    [
        # All four SmallBatch Ckpt=true P2 instances: single-window and
        # multi-window (multi_win_bf16 keeps inter-window state in float).
        (
            torch.float32,
            torch.float32,
            384,
            128,
            "GdnPrefillSmallBatchP2Kernel<float, 2, true, float>",
        ),
        (
            torch.bfloat16,
            torch.float32,
            384,
            128,
            "GdnPrefillSmallBatchP2Kernel<cutlass::bfloat16_t, 2, true, float>",
        ),
        (
            torch.bfloat16,
            torch.bfloat16,
            384,
            128,
            "GdnPrefillSmallBatchP2Kernel<cutlass::bfloat16_t, 2, true, cutlass::bfloat16_t>",
        ),
        (
            torch.float32,
            torch.float32,
            6400,
            1600,
            "GdnPrefillSmallBatchP2Kernel<float, 2, true, float>",
        ),
        (
            torch.bfloat16,
            torch.float32,
            6400,
            1600,
            "GdnPrefillSmallBatchP2Kernel<float, 2, true, float>",
        ),
        (
            torch.bfloat16,
            torch.bfloat16,
            6400,
            1600,
            "GdnPrefillSmallBatchP2Kernel<float, 2, true, cutlass::bfloat16_t>",
        ),
    ],
)
def test_prefill_smallbatch_checkpoints_all_instances(
    state_dtype: torch.dtype,
    ckpt_dtype: torch.dtype,
    seq_len: int,
    every: int,
    expected_p2: str,
):
    """Every SmallBatch checkpoint P2 instance (fp32/bf16 state x fp32/bf16
    rows, single-window and multi-window) writes exact checkpoints matching the
    fp32 reference, preserves plain SmallBatch output and final state bit for
    bit, and rounds bf16 rows once from the fp32 rows."""
    if not torch.xpu.is_available() or not _C.is_xe3p():
        pytest.skip("Xe3P only")
    from torch.profiler import ProfilerActivity, profile

    device = torch.device("xpu")
    xe = torch.xpu.get_device_properties().gpu_subslice_count
    hk = 8 if 3 * 8 <= xe else 2
    hv = 3 * hk
    if 3 * hk > xe:
        pytest.skip(f"device has too few Xe-cores ({xe}) for hk={hk}")

    torch.manual_seed(71)
    q = torch.randn(seq_len, hk, 128, dtype=torch.bfloat16, device=device) * 0.2
    k = torch.randn(seq_len, hk, 128, dtype=torch.bfloat16, device=device) * 0.2
    v = torch.randn(seq_len, hv, 128, dtype=torch.bfloat16, device=device) * 0.2
    a = torch.randn(seq_len, hv, dtype=torch.float32, device=device) * 0.5
    b = torch.randn(seq_len, hv, dtype=torch.float32, device=device) * 0.5
    A_log = torch.randn(hv, dtype=torch.float32, device=device) * 0.3
    dt_bias = torch.randn(hv, dtype=torch.bfloat16, device=device) * 0.3
    init_state = (
        torch.randn(1, hv, 128, 128, dtype=torch.float32, device=device) * 0.1
    ).to(state_dtype)
    cu = torch.tensor([0, seq_len], dtype=torch.int64, device=device)
    scale = 128**-0.5

    n_ck = seq_len // every
    ck_starts = torch.tensor([0, n_ck], dtype=torch.int64, device=device)
    # Leading and trailing NaN sentinel rows must remain untouched.
    padded_rows = torch.full(
        (n_ck + 2, hv, 128, 128), float("nan"), dtype=ckpt_dtype, device=device
    )
    out = torch.empty(seq_len, hv, 128, dtype=torch.bfloat16, device=device)
    state = torch.empty(1, hv, 128, 128, dtype=state_dtype, device=device)

    common = dict(
        g=a,
        beta=b,
        scale=scale,
        initial_state=init_state,
        output_final_state=True,
        cu_seqlens=cu,
        use_qk_l2norm_in_kernel=True,
        use_fused_gdn_gating=True,
        A_log=A_log,
        dt_bias=dt_bias,
    )
    with profile(activities=[ProfilerActivity.XPU]) as prof:
        chunk_gated_delta_rule(
            q,
            k,
            v,
            output=out,
            output_state=state,
            state_checkpoints=padded_rows[1:-1],
            checkpoint_cu_starts=ck_starts,
            checkpoint_every_n_tokens=every,
            **common,
        )
        torch.xpu.synchronize()
    xpu_names = [
        e.name
        for e in prof.events()
        if e.device_type == torch.autograd.DeviceType.XPU and e.name
    ]
    assert any("GdnPrefillSmallBatchP1Kernel" in n for n in xpu_names), xpu_names
    p1_count = sum("GdnPrefillSmallBatchP1Kernel" in n for n in xpu_names)
    if seq_len == 384 or p1_count >= 2:
        assert any(expected_p2 in n for n in xpu_names), (
            f"expected {expected_p2}, saw {sorted(set(xpu_names))}"
        )
    else:
        # Larger-L2 device kept 6400 tokens in one window.
        assert any("GdnPrefillSmallBatchP2Kernel" in n for n in xpu_names), xpu_names
    assert not any(_FWD_O_KERNEL in n for n in xpu_names), xpu_names
    assert not any("SingleLaunchPrefillKernel" in n for n in xpu_names), xpu_names

    # Output and final state must equal plain SmallBatch bit for bit.
    plain_out, plain_state = chunk_gated_delta_rule(q, k, v, **common)
    torch.xpu.synchronize()
    assert torch.equal(out, plain_out)
    assert torch.equal(state, plain_state)

    assert padded_rows[0].isnan().all() and padded_rows[-1].isnan().all()
    rows = padded_rows[1:-1]
    assert not rows.isnan().any()
    # Last checkpoint lands on seq_len, so it must match final_state bit for bit.
    assert torch.equal(rows[-1].to(state_dtype), state[0])

    if ckpt_dtype == torch.bfloat16:
        # bf16 checkpoint rows must be the fp32 rows rounded once, bit for bit.
        fp32_rows = torch.full(
            (n_ck, hv, 128, 128), float("nan"), dtype=torch.float32, device=device
        )
        fp32_out, fp32_state = chunk_gated_delta_rule(
            q,
            k,
            v,
            state_checkpoints=fp32_rows,
            checkpoint_cu_starts=ck_starts,
            checkpoint_every_n_tokens=every,
            **common,
        )
        torch.xpu.synchronize()
        assert torch.equal(out, fp32_out)
        assert torch.equal(state, fp32_state)
        assert torch.equal(rows, fp32_rows.to(torch.bfloat16))

    # Compare every checkpoint row against the independent fp32 token reference,
    # advancing the reference state segment by segment across intervals.
    ref_st = init_state.float().cpu()
    for j in range(n_ck):
        seg = slice(j * every, (j + 1) * every)
        _, ref_st, _ = verify_delta_rule_varlen(
            q[seg],
            k[seg],
            v[seg],
            a[seg],
            b[seg],
            A_log,
            dt_bias,
            [every],
            scale,
            start=ref_st,
            use_l2_norm=True,
        )
        torch.testing.assert_close(
            rows[j].float(),
            ref_st[0].to(device),
            atol=_state_ref_atol(ref_st[0]),
            rtol=0,
            msg=f"ckpt={j} (plen={(j + 1) * every})",
        )


def test_prefill_smallbatch_checkpoint_cutoffs_and_fallback():
    """Both sides of the SmallBatch checkpoint cutoffs (L 192 vs 256,
    3*B*HK <= X vs > X, B > 1 with vs without cu_seqlens_cpu, 64 B-aligned vs
    off-line checkpoint buffer, 0 rows, and forced launch_mode) route to the
    expected kernel and stay accurate."""
    if not torch.xpu.is_available() or not _C.is_xe3p():
        pytest.skip("Xe3P only")
    from torch.profiler import ProfilerActivity, profile

    device = torch.device("xpu")
    xe = torch.xpu.get_device_properties().gpu_subslice_count
    if xe < 6:
        pytest.skip(f"device has too few Xe-cores ({xe}) for SmallBatch checkpoints")
    torch.manual_seed(73)

    def run_and_profile(
        B: int,
        hk: int,
        L: int,
        every: int = 64,
        *,
        off_line: bool = False,
        zero_rows: bool = False,
        host_offsets: bool = False,
        launch_mode: str = "auto",
    ):
        hv = 3 * hk
        T = B * L
        q = torch.randn(T, hk, 128, dtype=torch.bfloat16, device=device) * 0.2
        k = torch.randn(T, hk, 128, dtype=torch.bfloat16, device=device) * 0.2
        v = torch.randn(T, hv, 128, dtype=torch.bfloat16, device=device) * 0.2
        g = torch.exp(-torch.rand(T, hv, dtype=torch.float32, device=device) * 0.1)
        beta = torch.sigmoid(torch.randn(T, hv, dtype=torch.float32, device=device))
        cu = torch.arange(0, (B + 1) * L, L, dtype=torch.int64, device=device)
        cu_cpu = cu.cpu() if host_offsets else None
        n_ck = 0 if zero_rows else (L // every)
        slot = hv * 128 * 128
        pad = 4 if off_line else 0
        raw = torch.full(
            (B * n_ck * slot + pad,), float("nan"), dtype=torch.float32, device=device
        )
        rows = raw[pad:].view(B * n_ck, hv, 128, 128)
        if not zero_rows:
            assert (rows.data_ptr() % 64 == 0) != off_line
        ck_starts = (
            torch.zeros(B + 1, dtype=torch.int64, device=device)
            if zero_rows
            else torch.arange(0, (B + 1) * n_ck, n_ck, dtype=torch.int64, device=device)
        )
        with profile(activities=[ProfilerActivity.XPU]) as prof:
            out, state = chunk_gated_delta_rule(
                q,
                k,
                v,
                g=g,
                beta=beta,
                scale=128**-0.5,
                output_final_state=True,
                cu_seqlens=cu,
                cu_seqlens_cpu=cu_cpu,
                use_qk_l2norm_in_kernel=True,
                state_checkpoints=rows,
                checkpoint_cu_starts=ck_starts,
                checkpoint_every_n_tokens=every,
                launch_mode=launch_mode,
            )
            torch.xpu.synchronize()
        names = {
            e.name
            for e in prof.events()
            if e.device_type == torch.autograd.DeviceType.XPU and e.name
        }
        return out, state, rows, names

    # L=192 stays off SmallBatch; L=256 takes SmallBatch Ckpt=true.
    _, _, _, names_192 = run_and_profile(1, 2, 192)
    assert not any("GdnPrefillSmallBatch" in n for n in names_192), names_192
    _, state_256, rows_256, names_256 = run_and_profile(1, 2, 256)
    assert any(
        "GdnPrefillSmallBatchP2Kernel<float, 2, true, float>" in n for n in names_256
    ), names_256
    assert torch.equal(rows_256[-1], state_256[0])

    # 3*B*HK <= X (floor(X/3)) with eager host offsets takes SmallBatch;
    # 3*B*HK > X stays off.
    b_below = xe // 3
    b_at = b_below + 1
    if b_below >= 1:
        _, _, _, names_below = run_and_profile(b_below, 1, 256, host_offsets=True)
        assert any(
            "GdnPrefillSmallBatchP2Kernel<float, 2, true, float>" in n
            for n in names_below
        ), names_below
    _, _, _, names_at = run_and_profile(b_at, 1, 256, host_offsets=True)
    assert not any("GdnPrefillSmallBatch" in n for n in names_at), names_at

    # B > 1 without cu_seqlens_cpu stays off SmallBatch; with cu_seqlens_cpu takes it.
    if xe >= 6:
        _, st_nohost, rows_nohost, names_nohost = run_and_profile(
            2, 1, 256, host_offsets=False
        )
        assert not any("GdnPrefillSmallBatch" in n for n in names_nohost), names_nohost
        assert torch.equal(rows_nohost[-1], st_nohost[-1])
        _, st_host, rows_host, names_host = run_and_profile(
            2, 1, 256, host_offsets=True
        )
        assert any(
            "GdnPrefillSmallBatchP2Kernel<float, 2, true, float>" in n
            for n in names_host
        ), names_host
        assert torch.equal(rows_host[-1], st_host[-1])

    # Off-64B-line state_checkpoints falls back to v1 two-launch cleanly.
    _, state_off, rows_off, names_off = run_and_profile(1, 2, 256, off_line=True)
    assert not any("GdnPrefillSmallBatch" in n for n in names_off), names_off
    assert any(_FWD_O_KERNEL in n for n in names_off), names_off
    assert torch.equal(rows_off[-1], state_off[0])

    # Zero-row checkpoint buffer takes plain SmallBatch P2 (Ckpt=false).
    _, _, _, names_zero = run_and_profile(1, 2, 256, zero_rows=True)
    assert any(
        "GdnPrefillSmallBatchP2Kernel<float, 2, false, float>" in n for n in names_zero
    ), names_zero

    # Forced launch_mode="two" bypasses SmallBatch even inside the gate.
    _, _, _, names_two = run_and_profile(1, 2, 256, launch_mode="two")
    assert not any("GdnPrefillSmallBatch" in n for n in names_two), names_two
    assert any(_FWD_O_KERNEL in n for n in names_two), names_two


@pytest.mark.parametrize(
    "case",
    ["negative-start", "fewer-rows", "no-rows", "short-buffer", "decreasing-starts"],
)
def test_prefill_smallbatch_checkpoint_row_bounds_and_ragged(case: str):
    """Row-bounds guards, empty sequences, partial last chunks and sequences
    shorter than checkpoint_every_n_tokens inside a SmallBatch-routed G=3
    batch write only valid in-bounds rows and never touch sentinels."""
    if not torch.xpu.is_available() or not _C.is_xe3p():
        pytest.skip("Xe3P only")
    from torch.profiler import ProfilerActivity, profile

    device = torch.device("xpu")
    hk, hv, every = 2, 6, 128
    # Mean length >= 256 and 3 * B * hk <= X so every case routes to SmallBatch.
    cases = {
        "negative-start": ([512, 0, 300], [-2, 3, 3, 5], 5),
        "fewer-rows": ([512, 64, 384], [0, 2, 4, 6], 6),
        "no-rows": ([384, 256], [0, 0, 2], 3),
        "short-buffer": ([384, 384], [0, 3, 6], 4),
        "decreasing-starts": ([384, 256, 384], [0, 3, 1, 4], 4),
    }
    seq_lens, cu_starts, n_rows = cases[case]
    xe = torch.xpu.get_device_properties().gpu_subslice_count
    if 3 * len(seq_lens) * hk > xe:
        pytest.skip(
            f"device has too few Xe-cores ({xe}) for B={len(seq_lens)}, hk={hk}"
        )
    total = sum(seq_lens)
    torch.manual_seed(79)
    q = torch.randn(total, hk, 128, dtype=torch.bfloat16, device=device) * 0.2
    k = torch.randn(total, hk, 128, dtype=torch.bfloat16, device=device) * 0.2
    v = torch.randn(total, hv, 128, dtype=torch.bfloat16, device=device) * 0.2
    g = torch.exp(-torch.rand(total, hv, dtype=torch.float32, device=device) * 0.1)
    beta = torch.sigmoid(torch.randn(total, hv, dtype=torch.float32, device=device))
    cu = torch.tensor(exclusive_cumsum(seq_lens), dtype=torch.int64, device=device)
    scale = 128**-0.5

    padded = torch.full(
        (n_rows + 2, hv, 128, 128), float("nan"), dtype=torch.float32, device=device
    )
    with profile(activities=[ProfilerActivity.XPU]) as prof:
        chunk_gated_delta_rule(
            q,
            k,
            v,
            g=g,
            beta=beta,
            scale=scale,
            output_final_state=True,
            cu_seqlens=cu,
            cu_seqlens_cpu=cu.cpu(),
            use_qk_l2norm_in_kernel=True,
            state_checkpoints=padded[1:-1],
            checkpoint_cu_starts=torch.tensor(
                cu_starts, dtype=torch.int64, device=device
            ),
            checkpoint_every_n_tokens=every,
        )
        torch.xpu.synchronize()
    names = {
        e.name
        for e in prof.events()
        if e.device_type == torch.autograd.DeviceType.XPU and e.name
    }
    assert any(
        "GdnPrefillSmallBatchP2Kernel<float, 2, true, float>" in n for n in names
    ), names

    assert padded[0].isnan().all() and padded[-1].isnan().all()
    rows = padded[1:-1]

    writers: list[list[tuple[int, int]]] = [[] for _ in range(n_rows)]
    for s, n in enumerate(seq_lens):
        end = max(0, min(cu_starts[s + 1], n_rows))
        for j in range(n // every):
            r = cu_starts[s] + j
            if 0 <= r < end:
                writers[r].append((s, (j + 1) * every))

    seq_starts = exclusive_cumsum(seq_lens)
    q_norm = torch.nn.functional.normalize(q.float().cpu(), dim=-1, eps=1e-6)
    k_norm = torch.nn.functional.normalize(k.float().cpu(), dim=-1, eps=1e-6)
    v_cpu = v.float().cpu()
    g_cpu = g.cpu()
    b_cpu = beta.cpu()
    for r, ws in enumerate(writers):
        if not ws:
            assert rows[r].isnan().all(), f"{case}: unwritten row {r} was modified"
        elif len(ws) > 1:
            assert torch.isfinite(rows[r]).all(), f"{case}: shared row {r} not finite"
        else:
            s, plen = ws[0]
            sl = slice(seq_starts[s], seq_starts[s] + plen)
            _, ref_state = blockwise_delta_rule(
                q_norm[sl],
                k_norm[sl],
                v_cpu[sl],
                [plen],
                scale_factor=scale,
                alpha=g_cpu[sl],
                beta=b_cpu[sl],
                state_dtype=torch.float32,
            )
            torch.testing.assert_close(
                rows[r],
                ref_state[0].transpose(-1, -2).to(device),
                atol=_state_ref_atol(ref_state[0]),
                rtol=0,
                msg=f"{case}: row {r} (seq {s}, plen {plen})",
            )


@pytest.mark.skipif(
    not hasattr(torch.xpu, "XPUGraph"), reason="torch.xpu graph capture unavailable"
)
def test_prefill_smallbatch_checkpoint_graph_replay(monkeypatch):
    """A single-sequence checkpointed SmallBatch call captures in an XPU graph;
    after rewriting q/k/v, gates, initial_state and checkpoint_cu_starts in
    place, a replay matches an eager call bit for bit on output, final state
    and checkpoint rows (including unwritten rows and sentinels). A B > 1
    recording call with cu_seqlens_cpu stays off SmallBatch."""
    if not torch.xpu.is_available() or not _C.is_xe3p():
        pytest.skip("Xe3P only")
    from torch.profiler import ProfilerActivity, profile

    monkeypatch.delenv("DEEPKLOX_GDN_VALIDATE", raising=False)
    device = torch.device("xpu")
    hk, hv, every = 2, 6, 64
    xe = torch.xpu.get_device_properties().gpu_subslice_count
    if 3 * hk > xe:
        pytest.skip(f"device has too few Xe-cores ({xe}) for hk={hk}")
    total = 384
    n_rows = total // every
    scale = 128**-0.5

    torch.manual_seed(83)
    q = torch.randn(total, hk, 128, dtype=torch.bfloat16, device=device) * 0.2
    k = torch.randn(total, hk, 128, dtype=torch.bfloat16, device=device) * 0.2
    v = torch.randn(total, hv, 128, dtype=torch.bfloat16, device=device) * 0.2
    g = torch.exp(-torch.rand(total, hv, dtype=torch.float32, device=device) * 0.1)
    beta = torch.sigmoid(torch.randn(total, hv, dtype=torch.float32, device=device))
    init = torch.randn(1, hv, 128, 128, dtype=torch.float32, device=device) * 0.05
    cu = torch.tensor([0, total], dtype=torch.int64, device=device)
    ck_starts = torch.tensor([0, n_rows], dtype=torch.int64, device=device)
    out = torch.empty(total, hv, 128, dtype=torch.bfloat16, device=device)
    state = torch.empty(1, hv, 128, 128, dtype=torch.float32, device=device)
    padded = torch.full(
        (n_rows + 2, hv, 128, 128), float("nan"), dtype=torch.float32, device=device
    )

    def call():
        chunk_gated_delta_rule(
            q,
            k,
            v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=init,
            output_final_state=True,
            cu_seqlens=cu,
            use_qk_l2norm_in_kernel=True,
            output=out,
            output_state=state,
            state_checkpoints=padded[1:-1],
            checkpoint_cu_starts=ck_starts,
            checkpoint_every_n_tokens=every,
        )

    with profile(activities=[ProfilerActivity.XPU]) as prof:
        call()
        torch.xpu.synchronize()
    names = {
        e.name
        for e in prof.events()
        if e.device_type == torch.autograd.DeviceType.XPU and e.name
    }
    assert any(
        "GdnPrefillSmallBatchP2Kernel<float, 2, true, float>" in n for n in names
    ), names

    side = torch.xpu.Stream()
    side.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(side):
        call()
    torch.xpu.current_stream().wait_stream(side)
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph, stream=side):
        call()

    # Rewrite inputs, initial state and checkpoint row bounds in place for replay.
    torch.manual_seed(97)
    q.copy_(torch.randn_like(q) * 0.2)
    k.copy_(torch.randn_like(k) * 0.2)
    v.copy_(torch.randn_like(v) * 0.2)
    g.copy_(torch.exp(-torch.rand_like(g) * 0.1))
    beta.copy_(torch.sigmoid(torch.randn_like(beta)))
    init.copy_(torch.randn_like(init) * 0.05)
    ck_starts.copy_(torch.tensor([2, 5], dtype=torch.int64, device=device))
    out.fill_(float("nan"))
    state.fill_(float("nan"))
    padded.fill_(float("nan"))

    with profile(activities=[ProfilerActivity.XPU]) as replay_prof:
        graph.replay()
        torch.xpu.synchronize()
    replay_names = {
        e.name
        for e in replay_prof.events()
        if e.device_type == torch.autograd.DeviceType.XPU and e.name
    }
    assert any(
        "GdnPrefillSmallBatchP2Kernel<float, 2, true, float>" in n for n in replay_names
    ), replay_names
    assert padded[0].isnan().all() and padded[-1].isnan().all()
    replay_out = out.clone()
    replay_state = state.clone()
    replay_rows = padded[1:-1].clone()

    # Eager call on the exact rewritten inputs must match bit for bit.
    eager_rows = torch.full_like(replay_rows, float("nan"))
    eager_out, eager_state = chunk_gated_delta_rule(
        q,
        k,
        v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=init,
        output_final_state=True,
        cu_seqlens=cu,
        use_qk_l2norm_in_kernel=True,
        state_checkpoints=eager_rows,
        checkpoint_cu_starts=ck_starts,
        checkpoint_every_n_tokens=every,
    )
    torch.xpu.synchronize()
    assert torch.equal(replay_out, eager_out)
    assert torch.equal(replay_state, eager_state)
    torch.testing.assert_close(
        replay_rows, eager_rows, atol=0, rtol=0, equal_nan=True
    )
    assert replay_rows[:2].isnan().all() and replay_rows[5:].isnan().all()
    assert not replay_rows[2:5].isnan().any()

    # A B > 1 recording call with cu_seqlens_cpu stays off SmallBatch.
    b2_lens = [256, 256]
    b2_total = sum(b2_lens)
    b2_rows = b2_total // every
    b2_q = torch.randn(b2_total, hk, 128, dtype=torch.bfloat16, device=device) * 0.2
    b2_k = torch.randn(b2_total, hk, 128, dtype=torch.bfloat16, device=device) * 0.2
    b2_v = torch.randn(b2_total, hv, 128, dtype=torch.bfloat16, device=device) * 0.2
    b2_g = torch.exp(-torch.rand(b2_total, hv, dtype=torch.float32, device=device) * 0.1)
    b2_beta = torch.sigmoid(torch.randn(b2_total, hv, dtype=torch.float32, device=device))
    b2_cu = torch.tensor(exclusive_cumsum(b2_lens), dtype=torch.int64, device=device)
    b2_cu_cpu = b2_cu.cpu()
    b2_ck_starts = torch.tensor(
        _checkpoint_cu_starts(b2_lens, every), dtype=torch.int64, device=device
    )
    b2_out = torch.empty(b2_total, hv, 128, dtype=torch.bfloat16, device=device)
    b2_state = torch.empty(2, hv, 128, 128, dtype=torch.float32, device=device)
    b2_pad = torch.full(
        (b2_rows + 2, hv, 128, 128), float("nan"), dtype=torch.float32, device=device
    )

    def b2_call():
        chunk_gated_delta_rule(
            b2_q,
            b2_k,
            b2_v,
            g=b2_g,
            beta=b2_beta,
            scale=scale,
            output_final_state=True,
            cu_seqlens=b2_cu,
            cu_seqlens_cpu=b2_cu_cpu,
            use_qk_l2norm_in_kernel=True,
            output=b2_out,
            output_state=b2_state,
            state_checkpoints=b2_pad[1:-1],
            checkpoint_cu_starts=b2_ck_starts,
            checkpoint_every_n_tokens=every,
        )

    b2_side = torch.xpu.Stream()
    b2_side.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(b2_side):
        b2_call()
    torch.xpu.current_stream().wait_stream(b2_side)
    b2_graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(b2_graph, stream=b2_side):
        b2_call()
    b2_pad.fill_(float("nan"))
    with profile(activities=[ProfilerActivity.XPU]) as b2_prof:
        b2_graph.replay()
        torch.xpu.synchronize()
    b2_names = {
        e.name
        for e in b2_prof.events()
        if e.device_type == torch.autograd.DeviceType.XPU and e.name
    }
    assert not any("GdnPrefillSmallBatch" in n for n in b2_names), b2_names
    assert b2_pad[0].isnan().all() and b2_pad[-1].isnan().all()
    assert not b2_pad[1:-1].isnan().any()
    assert torch.equal(b2_pad[-2], b2_state[-1])


# launch1_store_write_through: launch 1 stores A^-1 and o2 write-through while
# its (chunk, k_head) items fit in kLaunch1WriteThroughRounds rounds of its
# groups; DEEPKLOX_GDN_L1WT_MAX_ROUNDS overrides the bound, read once per
# process (empty = the default).
_L1WT_ENV = "DEEPKLOX_GDN_L1WT_MAX_ROUNDS"
_L1WT_CHILD_ENV = "DEEPKLOX_GDN_L1WT_CHILD"
_L1WT_DEFAULT_ROUNDS = 4
# One sequence: 64 chunks are 1024 items at Hk16, the default bound on the
# tuning part; one token more makes 65 chunks.
_L1WT_SEQ_LENS = (64 * _CHUNK_SIZE, 64 * _CHUNK_SIZE + 1)


def test_prefill_launch1_store_child():
    """The body of test_prefill_launch1_store_follows_rounds_bound, run only in
    its child process."""
    if os.environ.get(_L1WT_CHILD_ENV) != "1":
        pytest.skip(
            "runs only as the child of test_prefill_launch1_store_follows_rounds_bound"
        )
    max_rounds = max(0, int(os.environ.get(_L1WT_ENV) or _L1WT_DEFAULT_ROUNDS))
    for seq_len in _L1WT_SEQ_LENS:
        launch1 = _launch1_kernel_name(
            _profiled_l2norm_prefill([seq_len], 32, 128, seed=0)
        )
        groups = (
            torch.xpu.get_device_properties().gpu_subslice_count
            * _LAUNCH1_GROUPS_PER_XE_CORE
        )
        items = math.ceil(seq_len / _CHUNK_SIZE) * _PROFILED_HEADS
        store_wt = "true" if items <= max_rounds * groups else "false"
        assert re.search(
            rf"{re.escape(_LAUNCH1_KERNEL)}[^,<>]+, {store_wt}, ", launch1
        ), (
            f"{seq_len} tokens, {items} items, {_L1WT_ENV}={os.environ.get(_L1WT_ENV)!r}: {launch1}"
        )


@pytest.mark.parametrize("max_rounds", [pytest.param("", id="default"), "0", "8"])
def test_prefill_launch1_store_follows_rounds_bound(max_rounds: str):
    """Launch 1 stores A^-1 and o2 write-through up to DEEPKLOX_GDN_L1WT_MAX_ROUNDS
    rounds of items (default 4) and write-back past them. The values match
    either way, so launch 1's name shows which ran. The bound is read once per
    process, so each value runs in a child, on one sequence at the default bound
    on the tuning part and one just past: the default takes write-through on the
    first only, 0 on neither, 8 on both. Both must match the reference."""
    _backend_or_skip()
    _run_child_test(
        "test_prefill_launch1_store_child", _L1WT_ENV, max_rounds, _L1WT_CHILD_ENV
    )


# launch1_stagger_ticks: the WG slots of a XeCore start launch 1 that many
# clocks apart from four rounds of real (chunk, k_head) items up;
# DEEPKLOX_GDN_L1_STAGGER_TICKS overrides the offset, read once per process
# (empty = the default, 0 = no stagger, clamped to 100000).
_L1STAGGER_ENV = "DEEPKLOX_GDN_L1_STAGGER_TICKS"
_L1STAGGER_CHILD_ENV = "DEEPKLOX_GDN_L1_STAGGER_CHILD"
# Hk16: half a round, one round, just past four rounds, a ragged batch, and a
# batch whose padded rows reach four rounds while its chunks do not (64 vs 63).
_L1STAGGER_SEQ_LENS = (
    [8 * _CHUNK_SIZE],
    [16 * _CHUNK_SIZE],
    [64 * _CHUNK_SIZE + 1],
    [16 * _CHUNK_SIZE, 47 * _CHUNK_SIZE + 3, _CHUNK_SIZE],
    [32 * _CHUNK_SIZE, 31 * _CHUNK_SIZE],
)


def test_prefill_launch1_stagger_child():
    """The body of test_prefill_launch1_stagger_keeps_results, run only in its
    child process."""
    if os.environ.get(_L1STAGGER_CHILD_ENV) != "1":
        pytest.skip(
            "runs only as the child of test_prefill_launch1_stagger_keeps_results"
        )
    for seq_lens in _L1STAGGER_SEQ_LENS:
        names = _profiled_l2norm_prefill(list(seq_lens), 32, 128, seed=0)
        assert _launch1_kernel_name(names), f"{seq_lens}: launch 1 did not run"


@pytest.mark.parametrize(
    "ticks", [pytest.param("", id="default"), "0", "6300", "200000"]
)
def test_prefill_launch1_stagger_keeps_results(ticks: str):
    """The start offset only moves when work-groups start: with any
    DEEPKLOX_GDN_L1_STAGGER_TICKS (default, off, another offset, past the
    clamp), prefills below and past the four-round gate, a ragged batch and
    a padded batch at the gate, match the reference. The offset is read once per process, so each
    value runs in a child."""
    _backend_or_skip()
    _run_child_test(
        "test_prefill_launch1_stagger_child",
        _L1STAGGER_ENV,
        ticks,
        _L1STAGGER_CHILD_ENV,
    )


_REPEATS = 8


@pytest.mark.parametrize(
    "seq_lens", SCOPE_PARAMS["test_prefill_repeats_bit_identical"]["seq_lens"]
)
@pytest.mark.parametrize(
    "num_q_heads, num_k_heads, num_v_heads",
    SCOPE_PARAMS["test_prefill_repeats_bit_identical"][
        "num_q_heads, num_k_heads, num_v_heads"
    ],
)
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_prefill_repeats_bit_identical(
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    seq_lens: list[int],
    state_dtype: torch.dtype,
):
    """The same call gives the same bits every time: output and final state.

    A store that races another work-group's store to the same cache line
    shows up here as a run that differs from the first, before any tolerance
    check could see it. [4, 3] runs the tiny route on the MTP kernel, which
    needs the host offsets. A bf16 state stores 32 bytes per lane, half a cache
    line, so it is run here too. Every call leaves its inputs as they were: the
    gate cumsum and beta go to the op's workspaces, not back into g and beta,
    so the calls repeat with nothing restored in between.
    """
    head_size = 128
    _skip_unless_supported(
        _backend_or_skip(),
        dtype="bfloat16",
        num_q_heads=num_q_heads,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_size=head_size,
        seq_lens=seq_lens,
        state_dtype=state_dtype,
    )
    torch.manual_seed(11)
    device = torch.device("xpu")
    q, k, v = (
        t.to(device)
        for t in gen_qkv(
            seq_lens, num_q_heads, num_k_heads, num_v_heads, head_size, torch.bfloat16
        )
    )
    k = torch.nn.functional.normalize(k, p=2.0, dim=-1)
    total = sum(seq_lens)
    g = _rand_gate(total, num_v_heads).float().to(device)
    beta = torch.rand(total, num_v_heads).float().to(device)
    h0 = (
        torch.randn(len(seq_lens), num_v_heads, head_size, head_size, device=device)
        * 0.1
    ).to(state_dtype)
    cu_seqlens = torch.tensor(
        exclusive_cumsum(seq_lens), dtype=torch.int64, device=device
    )
    cu_seqlens_cpu = cu_seqlens.cpu()
    inputs = {
        "q": q,
        "k": k,
        "v": v,
        "g": g,
        "beta": beta,
        "initial_state": h0,
        "cu_seqlens": cu_seqlens,
    }
    inputs_before = {name: t.clone() for name, t in inputs.items()}

    def run(host_offsets=cu_seqlens_cpu):
        out, state = chunk_gated_delta_rule(
            q,
            k,
            v,
            g,
            beta,
            scale=1.0 / math.sqrt(head_size),
            initial_state=h0,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=host_offsets,
            output_final_state=True,
        )
        torch.xpu.synchronize()
        return out.clone(), state.clone()

    first_out, first_state = run()
    assert torch.isfinite(first_out).all() and torch.isfinite(first_state).all()
    for i in range(1, _REPEATS):
        out, state = run()
        assert torch.equal(out, first_out), f"output of run {i} differs from run 0"
        assert torch.equal(state, first_state), (
            f"final state of run {i} differs from run 0"
        )
    max_tokens = _tiny_route_max_tokens(
        len(seq_lens),
        num_v_heads,
        fused_gating=False,
        single_launch=False,
        has_initial_state=True,
        state_dtype=state_dtype,
    )
    _assert_took_route(run, max(seq_lens) <= max_tokens)
    # Without host offsets a batch runs the chunk kernels: the route above
    # gives their state, within the kernels' different summation order.
    if len(seq_lens) > 1:
        _, chunk_state = _assert_took_route(lambda: run(host_offsets=None), False)
        torch.testing.assert_close(first_state, chunk_state, atol=1e-2, rtol=1e-2)
    for name, t in inputs.items():
        assert torch.equal(t, inputs_before[name]), f"the op wrote its input {name}"


@pytest.mark.parametrize(
    "seq_lens", SCOPE_PARAMS["test_prefill_multi_segment"]["seq_lens"]
)
@pytest.mark.parametrize(
    "num_q_heads, num_k_heads, num_v_heads",
    SCOPE_PARAMS["test_prefill_multi_segment"]["num_q_heads, num_k_heads, num_v_heads"],
)
def test_prefill_multi_segment(
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    seq_lens: list[int],
    seed: int = int(os.environ.get("SEED", "0")),
):
    """Numerics past the first segment of the Xe3p launch pair.

    The short chunk-aligned shapes elsewhere in this file are at or below 16
    chunks, so they run the degenerate single segment and do not wrap the
    A/o2/g_cumsum ring. One chunk past a whole segment is the smallest single
    sequence that does, and being ragged it also exercises a short final
    segment. The second case is a two-sequence batch sized so the segment
    boundary falls inside the second sequence rather than at its start. There
    the sequence resuming after the wrap has a nonzero ``chunk_lo`` and also a
    nonzero ``pre_chunks``, and both feed the ring index. In the
    single-sequence case the resuming sequence is the first in the batch, so
    ``pre_chunks`` is 0. Both are derived from the constants rather than spelled as a
    literal, so they keep testing the boundary if ``kSegmentChunks`` moves. On
    other backends this is just one or two long sequences.
    """
    head_size = 128
    _test_prefill_kernel(
        gen_qkv,
        "bfloat16",
        num_q_heads=num_q_heads,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_size=head_size,
        block_size=64,
        seq_lens=seq_lens,
        scale=1.0 / math.sqrt(head_size),
        alpha=True,
        beta=True,
        seed=seed,
    )


@pytest.mark.parametrize(
    "main_len", SCOPE_PARAMS["test_prefill_large_grid_from_initial_state"]["main_len"]
)
def test_prefill_large_grid_from_initial_state(
    main_len: int, seed: int = int(os.environ.get("SEED", "0"))
):
    """A launch-2 grid past one wave, three sequences carrying a pooled state
    and one starting fresh, against the reference, with launch 2 prefetching
    the next chunk or not depending on the chain length."""
    batch, num_v_heads, head_size = 4, 64, 128
    names: set[str] = set()
    # q/k/v 16 bytes into their allocations, so a v2 prefill kernel declines
    # the call and launch 2's prefetch rule is checked on every length.
    _test_prefill_mixed_initial_state(
        _gen_qkv_offset16,
        "bfloat16",
        16,
        16,
        num_v_heads,
        [_CHUNK_SIZE] * batch,
        [main_len] * batch,
        [True, False, True, True],
        seed,
        main_kernel_names=names,
    )
    if any("SingleLaunchPrefillKernel" in n for n in names):
        pytest.skip(
            "the single launch replaced launch 2 for this batch, so its prefetch "
            "rule does not apply"
        )
    if any("GdnPrefill" in n for n in names):
        pytest.skip(
            "a v2 prefill kernel replaced launch 2 for this batch, so its "
            "prefetch rule does not apply"
        )
    prefetch_next = _fwd_o_prefetch_next(names)
    # A failure, not a skip: without the kernel name the rule goes unchecked.
    assert prefetch_next, (
        f"no launch-2 kernel name of the form '{_FWD_O_KERNEL}...>' among the "
        f"profiler's events: {sorted(names)}"
    )
    # fwd_o_prefetch_next on the same inputs: the grid against this device's
    # resident wave, then the chain (main_len is a chunk multiple, so the padded
    # row bound rounds down to it).
    wgs = batch * num_v_heads * (head_size // _CHUNK_SIZE)
    xe_cores = torch.xpu.get_device_properties().gpu_subslice_count
    one_wave = wgs <= xe_cores * _FWD_O_WGS_PER_XE_CORE
    expected = one_wave or main_len // _CHUNK_SIZE <= _FWD_O_PREFETCH_MAX_CHUNKS
    assert prefetch_next == {expected}, sorted(n for n in names if _FWD_O_KERNEL in n)
    # With prefetch on, DkTiles == 2 is the split-prefetch instance.
    assert _fwd_o_dk_tiles(names) == {head_size // _CHUNK_SIZE} == {2}, sorted(
        n for n in names if _FWD_O_KERNEL in n
    )


@pytest.mark.parametrize(
    "total_seqlen",
    SCOPE_PARAMS["test_prefill_served_shape_long_is_finite"]["total_seqlen"],
)
def test_prefill_served_shape_long_is_finite(total_seqlen: int):
    """Depth guard at the served sequence lengths with plain ``torch.rand`` gates.

    Those gates put some Xe3p chunks past the pivot's accurate edge (see
    ``_rand_gate``), where output is wrong by design, so this asserts only that
    the ``f[m]`` cap keeps everything finite over hundreds of chunks. Accuracy at
    these lengths is test_prefill_served_shape_long_matches_reference's job.
    """
    _skip_unless_supported(
        _backend_or_skip(),
        dtype="bfloat16",
        num_q_heads=16,
        num_k_heads=16,
        num_v_heads=64,
        head_size=128,
        seq_lens=[total_seqlen],
    )

    torch.random.manual_seed(0)
    device = torch.device("xpu")
    with device:
        q, k, v = gen_qkv([total_seqlen], 16, 16, 64, 128, torch.bfloat16)
        q = torch.nn.functional.normalize(q, p=2.0, dim=-1)
        k = torch.nn.functional.normalize(k, p=2.0, dim=-1)
        cu_seqlens = torch.tensor([0, total_seqlen], dtype=torch.int64)
        g = torch.rand(total_seqlen, 64)
        beta = torch.rand(total_seqlen, 64)

    output, state = chunk_gated_delta_rule(
        q,
        k,
        v,
        g=g,
        beta=beta,
        scale=1.0 / math.sqrt(128),
        cu_seqlens=cu_seqlens,
        output_final_state=True,
    )
    torch.xpu.synchronize()

    assert torch.isfinite(output).all(), "output is not finite"
    assert torch.isfinite(state).all(), "final state is not finite"


# The 131072-token point needs ~15 GB of host memory for the fp32 reference, so
# it is listed in the full scope but runs only when this is set to 1.
_LONG_128K_ENV = "DEEPKLOX_GDN_PREFILL_TEST_128K"


@pytest.mark.parametrize(
    "A_log_offset",
    SCOPE_PARAMS["test_prefill_served_shape_long_matches_reference"]["A_log_offset"],
)
@pytest.mark.parametrize(
    "total_seqlen",
    SCOPE_PARAMS["test_prefill_served_shape_long_matches_reference"]["total_seqlen"],
)
def test_prefill_served_shape_long_matches_reference(
    total_seqlen: int, A_log_offset: float
):
    """The benchmark's served lengths, checked against the reference.

    Same heads, fused-gating path and ``scale`` as the served benchmark cases,
    so every segment boundary of the Xe3p ring, the resident state and the
    persistent launch-1 loop are exercised at the depth that is timed. The
    gates are not the benchmark's: ``a * 4`` there puts a chunk's decay span
    near e^115, outside the accurate domain in csrc/gdn/xe_3/README.md, where
    output is wrong by design. ``A_log_offset`` picks one of two in-domain
    regimes. At -1.5 a chunk spans up to about e^21, working the g_last pivot.
    At -4 it spans about e^1, so state carries across many chunks and every
    segment boundary is on the output path.
    """
    if total_seqlen > 16384 and os.environ.get(_LONG_128K_ENV) != "1":
        pytest.skip(f"set {_LONG_128K_ENV}=1 to run the {total_seqlen}-token case")
    num_q_heads = num_k_heads = 16
    num_v_heads = 64
    head_size = 128
    seq_lens = [total_seqlen]
    _skip_unless_supported(
        _backend_or_skip(),
        dtype="bfloat16",
        num_q_heads=num_q_heads,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_size=head_size,
        seq_lens=seq_lens,
    )

    torch.manual_seed(0)
    device = torch.device("xpu")
    with device:
        q = torch.randn(total_seqlen, num_q_heads, head_size, dtype=torch.bfloat16)
        k = torch.randn(total_seqlen, num_k_heads, head_size, dtype=torch.bfloat16)
        q = torch.nn.functional.normalize(q.float(), p=2.0, dim=-1).bfloat16()
        k = torch.nn.functional.normalize(k.float(), p=2.0, dim=-1).bfloat16()
        v = torch.randn(total_seqlen, num_v_heads, head_size, dtype=torch.bfloat16)
        a = torch.randn(total_seqlen, num_v_heads, dtype=torch.float32) * 0.5
        b = torch.randn(total_seqlen, num_v_heads, dtype=torch.float32) * 4.0
        A_log = torch.randn(num_v_heads, dtype=torch.float32) * 0.2 + A_log_offset
        dt_bias = torch.randn(num_v_heads, dtype=torch.float32) * 0.2
        cu_seqlens = torch.tensor(exclusive_cumsum(seq_lens), dtype=torch.int64)

    output, state = chunk_gated_delta_rule(
        q,
        k,
        v,
        a,
        b,
        scale=1.0,
        cu_seqlens=cu_seqlens,
        output_final_state=True,
        use_fused_gdn_gating=True,
        A_log=A_log,
        dt_bias=dt_bias,
    )
    torch.xpu.synchronize()
    output, state = output.cpu(), state.cpu()

    ref_g = torch.exp(
        -torch.exp(A_log.cpu()) * torch.nn.functional.softplus(a.cpu() + dt_bias.cpu())
    )
    ref_beta = torch.sigmoid(b.cpu())
    ref_output, ref_state = blockwise_delta_rule(
        q.float().cpu(),
        k.float().cpu(),
        v.float().cpu(),
        seq_lens,
        scale_factor=1.0,
        alpha=ref_g,
        beta=ref_beta,
        state_dtype=torch.float32,
    )
    torch.testing.assert_close(
        output,
        ref_output.to(torch.bfloat16),
        atol=3e-2,
        rtol=2e-2,
    )
    torch.testing.assert_close(
        state,
        ref_state.transpose(-1, -2),
        atol=1e-2,
        rtol=1e-2,
    )


# ============================================================================
# Batch-layout edge cases
# ============================================================================


@pytest.mark.parametrize(
    "bounds, total_seqlen",
    SCOPE_PARAMS["test_prefill_rejects_cu_seqlens_out_of_bounds"][
        "bounds, total_seqlen"
    ],
)
def test_prefill_rejects_cu_seqlens_out_of_bounds(bounds: list[int], total_seqlen: int):
    """A packed cu_seqlens must be non-decreasing and span [0, q.size(0)] on Xe3p.

    A nonzero start leaves the leading output rows unwritten, a short end
    drops tokens, and a negative length overlaps sequences or runs one past
    the end. cu_seqlens is never read back to the host, so the op checks them from
    the caller's cu_seqlens_cpu, and must reject all of them, and an empty
    batch too. A single sequence is not read, so it cannot be rejected;
    test_prefill_single_sequence_spans_q covers what happens to it instead.
    """
    if _backend_or_skip() != "xe3p":
        pytest.skip("only the Xe3p specialization checks the cu_seqlens bounds")

    num_heads, num_v_heads, head_size = 2, 4, 128
    device = torch.device("xpu")
    with device:
        q, k, v = gen_qkv(
            [total_seqlen],
            num_heads,
            num_heads,
            num_v_heads,
            head_size,
            torch.bfloat16,
        )
        k = torch.nn.functional.normalize(k, p=2.0, dim=-1)
        g = _rand_gate(total_seqlen, num_v_heads)
        beta = torch.rand(total_seqlen, num_v_heads)
        cu_seqlens = torch.tensor(bounds, dtype=torch.int64)

    with pytest.raises(NotImplementedError, match="cu_seqlens must"):
        chunk_gated_delta_rule(
            q,
            k,
            v,
            g=g,
            beta=beta,
            scale=1.0,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens.cpu(),
            output_final_state=True,
        )


def test_prefill_batch_end_mismatch_runs_empty():
    """Without cu_seqlens_cpu, a batch whose last entry is not q.size(0) runs
    as empty sequences on Xe3p.

    cu_seqlens is never read back, so nothing rejects it on the host; launch 1
    checks the end on the device instead. Every sequence must then leave its
    output rows unwritten, NaN here, and its final state equal to its initial
    state, rather than read or write past either total.
    """
    if _backend_or_skip() != "xe3p":
        pytest.skip("only the Xe3p kernels guard cu_seqlens on the device")

    num_heads, num_v_heads, head_size, total_seqlen = 2, 4, 128, 192
    torch.random.manual_seed(0)
    device = torch.device("xpu")
    with device:
        q, k, v = gen_qkv(
            [total_seqlen],
            num_heads,
            num_heads,
            num_v_heads,
            head_size,
            torch.bfloat16,
        )
        k = torch.nn.functional.normalize(k, p=2.0, dim=-1)
        g = _rand_gate(total_seqlen, num_v_heads)
        beta = torch.rand(total_seqlen, num_v_heads)
        h0 = torch.randn(2, num_v_heads, head_size, head_size) * 0.01
        output = torch.full(
            (total_seqlen, num_v_heads, head_size),
            float("nan"),
            dtype=torch.bfloat16,
        )
        state = torch.full_like(h0, float("nan"))
        cu_seqlens = torch.tensor([0, 64, 128], dtype=torch.int64)

    chunk_gated_delta_rule(
        q,
        k,
        v,
        g=g,
        beta=beta,
        scale=1.0 / math.sqrt(head_size),
        initial_state=h0,
        cu_seqlens=cu_seqlens,
        output_final_state=True,
        output=output,
        output_state=state,
    )
    torch.xpu.synchronize()

    assert torch.isnan(output).all(), "output was written for a rejected batch"
    assert torch.equal(state, h0), "final_state is not the initial state"


@pytest.mark.parametrize(
    "seq_lens", SCOPE_PARAMS["test_prefill_zero_length_sequence"]["seq_lens"]
)
def test_prefill_zero_length_sequence(seq_lens: list[int]):
    """A zero-length sequence in a packed batch gets a zero final state.

    Such a sequence has no chunk to run, so no launch writes its slot; without
    an initial state the op must still return zeros there, not whatever the
    buffer held. ``output_state`` is pre-filled with NaN so an unwritten slot
    cannot pass by accident. The other sequences must match the same call with
    the empty ones dropped: an empty sequence adds no tokens, so the packed
    q/k/v/g/beta are the same tensors either way.
    """
    if _backend_or_skip() != "xe3p":
        pytest.skip("empty-sequence handling is only covered for Xe3p here")

    num_heads, num_v_heads, head_size = 2, 4, 128
    total_seqlen = sum(seq_lens)
    torch.random.manual_seed(0)
    device = torch.device("xpu")
    with device:
        q, k, v = gen_qkv(
            [total_seqlen],
            num_heads,
            num_heads,
            num_v_heads,
            head_size,
            torch.bfloat16,
        )
        k = torch.nn.functional.normalize(k, p=2.0, dim=-1)
        g = _rand_gate(total_seqlen, num_v_heads)
        beta = torch.rand(total_seqlen, num_v_heads)

    def run(lens: list[int]):
        cu_seqlens = torch.tensor(
            exclusive_cumsum(lens), dtype=torch.int64, device=device
        )
        state = torch.full(
            (len(lens), num_v_heads, head_size, head_size),
            float("nan"),
            dtype=torch.float32,
            device=device,
        )
        return chunk_gated_delta_rule(
            q,
            k,
            v,
            g=g,
            beta=beta,
            scale=1.0 / math.sqrt(head_size),
            cu_seqlens=cu_seqlens,
            output_final_state=True,
            output_state=state,
        )

    output, state = run(seq_lens)
    ref_output, ref_state = run([n for n in seq_lens if n])
    torch.xpu.synchronize()

    empty = [i for i, n in enumerate(seq_lens) if n == 0]
    filled = [i for i, n in enumerate(seq_lens) if n != 0]
    assert torch.equal(state[empty], torch.zeros_like(state[empty])), (
        "an empty sequence's state slot was not zeroed"
    )
    torch.testing.assert_close(output, ref_output)
    torch.testing.assert_close(state[filled], ref_state)


@pytest.mark.parametrize(
    "seq_lens", SCOPE_PARAMS["test_prefill_ragged_batch_matches_reference"]["seq_lens"]
)
def test_prefill_ragged_batch_matches_reference(
    seq_lens: list[int], seed: int = int(os.environ.get("SEED", "0"))
):
    """A ragged packed batch against the reference, without host offsets.

    Launch 2's visiting order is not selectable through the op: it runs the
    default, longest-first for 2 to _SEQ_ORDER_AUTO_MAX_BATCH sequences and
    grid order past that, so these cases check one order each against the
    reference; the sycl-tla unit tests compare the two orders bit for bit.
    """
    head_size = 128
    _test_prefill_kernel(
        gen_qkv,
        "bfloat16",
        num_q_heads=4,
        num_k_heads=4,
        num_v_heads=16,
        head_size=head_size,
        block_size=64,
        seq_lens=seq_lens,
        scale=1.0 / math.sqrt(head_size),
        alpha=True,
        beta=True,
        seed=seed,
    )


_SP = SCOPE_PARAMS["test_prefill_ragged_batch_from_initial_state"]


@pytest.mark.parametrize(
    "warm_lens, main_lens, valid_mask", _SP["warm_lens, main_lens, valid_mask"]
)
def test_prefill_ragged_batch_from_initial_state(
    warm_lens: list[int],
    main_lens: list[int],
    valid_mask: list[bool],
    seed: int = int(os.environ.get("SEED", "0")),
):
    """A ragged batch, some sequences carrying a pooled state, against the
    reference over the warm and main tokens of each sequence."""
    _test_prefill_mixed_initial_state(
        gen_qkv,
        "bfloat16",
        4,
        4,
        16,
        warm_lens,
        main_lens,
        valid_mask,
        seed,
    )


@pytest.mark.parametrize(
    "bounds", SCOPE_PARAMS["test_prefill_single_sequence_spans_q"]["bounds"]
)
def test_prefill_single_sequence_spans_q(bounds: list[int]):
    """A single sequence spans all of q, whatever its cu_seqlens holds.

    Its cu_seqlens is not read back, which would stall the host on every call,
    so nothing rejects a wrong one, and launch 2 places the output at its
    start. The Xe3p adapter therefore hands the kernels [0, q.size(0)] in its
    place, and the call must match the one with the right bounds. ``output``
    is the head of a NaN-filled buffer twice its length: an output placed at
    an offset start lands in that buffer's tail, where the test sees it,
    instead of past the end of the allocation. Every case here also reads only
    the rows of q that exist, so a build without the fix fails the asserts
    rather than faulting the device. A host copy (cu_seqlens_cpu) of the same
    bounds is accepted and ignored the same way.
    """
    if _backend_or_skip() != "xe3p":
        pytest.skip("only the Xe3p adapter is covered for a single sequence")

    num_heads, num_v_heads, head_size, total_seqlen = 2, 4, 128, 128
    torch.random.manual_seed(0)
    device = torch.device("xpu")
    with device:
        q, k, v = gen_qkv(
            [total_seqlen],
            num_heads,
            num_heads,
            num_v_heads,
            head_size,
            torch.bfloat16,
        )
        k = torch.nn.functional.normalize(k, p=2.0, dim=-1)
        g = _rand_gate(total_seqlen, num_v_heads)
        beta = torch.rand(total_seqlen, num_v_heads)

    def run(cu: list[int], host_copy: bool = False):
        buffer = torch.full(
            (2 * total_seqlen, num_v_heads, head_size),
            float("nan"),
            dtype=torch.bfloat16,
            device=device,
        )
        state = torch.full(
            (1, num_v_heads, head_size, head_size),
            float("nan"),
            dtype=torch.float32,
            device=device,
        )
        chunk_gated_delta_rule(
            q,
            k,
            v,
            g=g,
            beta=beta,
            scale=1.0 / math.sqrt(head_size),
            cu_seqlens=torch.tensor(cu, dtype=torch.int64, device=device),
            cu_seqlens_cpu=torch.tensor(cu, dtype=torch.int64) if host_copy else None,
            output_final_state=True,
            output=buffer[:total_seqlen],
            output_state=state,
        )
        return buffer, state

    buffer, state = run(bounds)
    host_buffer, host_state = run(bounds, host_copy=True)
    ref_buffer, ref_state = run([0, total_seqlen])
    torch.xpu.synchronize()

    for out, st in ((buffer, state), (host_buffer, host_state)):
        assert torch.isnan(out[total_seqlen:]).all(), "output was written past its end"
        torch.testing.assert_close(out[:total_seqlen], ref_buffer[:total_seqlen])
        torch.testing.assert_close(st, ref_state)


@pytest.mark.parametrize(
    "with_initial_state",
    SCOPE_PARAMS["test_prefill_single_sequence_empty_q"]["with_initial_state"],
)
@pytest.mark.parametrize(
    "bounds", SCOPE_PARAMS["test_prefill_single_sequence_empty_q"]["bounds"]
)
def test_prefill_single_sequence_empty_q(bounds: list[int], with_initial_state: bool):
    """An empty q is one empty sequence, whatever its cu_seqlens holds.

    The adapter builds this sequence's bounds with zeros, not with the
    arange(0, T + 1, T) of a nonempty q, whose step would be 0 here and raise.
    No kernel runs, so the state slot is the adapter's alone to write: zeros
    without an initial state, a copy of it with one. ``output_state`` is
    pre-filled with NaN so an unwritten slot cannot pass.
    """
    if _backend_or_skip() != "xe3p":
        pytest.skip("only the Xe3p adapter is covered for a single sequence")

    num_heads, num_v_heads, head_size = 2, 4, 128
    torch.random.manual_seed(0)
    device = torch.device("xpu")
    with device:
        q = torch.empty(0, num_heads, head_size, dtype=torch.bfloat16)
        k = torch.empty(0, num_heads, head_size, dtype=torch.bfloat16)
        v = torch.empty(0, num_v_heads, head_size, dtype=torch.bfloat16)
        g = torch.empty(0, num_v_heads)
        beta = torch.empty(0, num_v_heads)
        cu_seqlens = torch.tensor(bounds, dtype=torch.int64)
        state_shape = (1, num_v_heads, head_size, head_size)
        initial_state = torch.randn(state_shape) if with_initial_state else None
        state = torch.full(state_shape, float("nan"))

    output, state = chunk_gated_delta_rule(
        q,
        k,
        v,
        g=g,
        beta=beta,
        scale=1.0 / math.sqrt(head_size),
        cu_seqlens=cu_seqlens,
        initial_state=initial_state,
        output_final_state=True,
        output_state=state,
    )
    torch.xpu.synchronize()

    assert output.shape == (0, num_v_heads, head_size)
    expected = initial_state if with_initial_state else torch.zeros_like(state)
    assert torch.equal(state, expected), "the empty sequence's state is wrong"


@pytest.mark.parametrize(
    "head_size",
    SCOPE_PARAMS["test_prefill_negative_scale_past_decay_edge"]["head_size"],
)
@pytest.mark.parametrize(
    "log_decay",
    SCOPE_PARAMS["test_prefill_negative_scale_past_decay_edge"]["log_decay"],
)
def test_prefill_negative_scale_past_decay_edge(log_decay: float, head_size: int):
    """A negative scale gives the exact negation of the positive-scale output.

    The op accepts any nonzero scale. On Xe3p it rides f[m] = scale /
    g_multi[m], which is capped so that an underflowed g_multi cannot turn
    ``inf * 0`` into NaN -- see "The supported decay span, measured" in
    csrc/gdn/xe_3/README.md. The cap has to bound the magnitude: a cap on the
    signed quotient lets a negative scale's -inf through. A constant per-token
    log-decay ``c`` gives each 64-token chunk a span of e^(64c), past the cap
    for c >= 1.5. The scale enters only at that last diagonal, so ``output``
    must be finite and exactly negated, and the state must not move. Two
    chunks, so the second also carries the first one's state.
    """
    if _backend_or_skip() != "xe3p":
        pytest.skip("the f[m] cap is specific to the Xe3p pivot")

    num_heads, num_v_heads, total_seqlen = 2, 4, 128
    torch.random.manual_seed(0)
    device = torch.device("xpu")
    with device:
        q, k, v = gen_qkv(
            [total_seqlen],
            num_heads,
            num_heads,
            num_v_heads,
            head_size,
            torch.bfloat16,
        )
        q = torch.nn.functional.normalize(q, p=2.0, dim=-1)
        k = torch.nn.functional.normalize(k, p=2.0, dim=-1)
        g = torch.full((total_seqlen, num_v_heads), math.exp(-log_decay))
        beta = torch.rand(total_seqlen, num_v_heads)
        cu_seqlens = torch.tensor([0, total_seqlen], dtype=torch.int64)

    scale = 1.0 / math.sqrt(head_size)
    output, state = chunk_gated_delta_rule(
        q,
        k,
        v,
        g=g,
        beta=beta,
        scale=scale,
        cu_seqlens=cu_seqlens,
        output_final_state=True,
    )
    neg_output, neg_state = chunk_gated_delta_rule(
        q,
        k,
        v,
        g=g,
        beta=beta,
        scale=-scale,
        cu_seqlens=cu_seqlens,
        output_final_state=True,
    )
    torch.xpu.synchronize()

    assert torch.isfinite(output).all(), "positive-scale output is not finite"
    assert torch.isfinite(neg_output).all(), "negative-scale output is not finite"
    assert torch.equal(neg_output, -output), (
        "a negative scale did not exactly negate the output"
    )
    assert torch.equal(neg_state, state), "the scale's sign moved the state"


def _verify_reference(q, k, v, a, b, A_log, dt_bias, start, seq_lens, scale):
    """verify_delta_rule over each packed sequence from ``start`` (the kernels'
    [N, Hv, V, K] layout, any dtype): the fp32 outputs and final states."""
    out, final, _ = verify_delta_rule_varlen(
        q, k, v, a, b, A_log, dt_bias, seq_lens, scale, start=start
    )
    return out, final


@pytest.mark.parametrize(
    "head_size",
    SCOPE_PARAMS["test_prefill_fused_gating_exact_path_matches_reference"]["head_size"],
)
@pytest.mark.parametrize(
    "log_decay",
    SCOPE_PARAMS["test_prefill_fused_gating_exact_path_matches_reference"]["log_decay"],
)
def test_prefill_fused_gating_exact_path_matches_reference(log_decay, head_size: int):
    """Fused gating on chunks past the factored limit (128 nats) against the fp32 reference.

    A fused-gating launch keeps the per-element decay mask on exact chunks; block pivots
    are compiled only for precomputed gates (test_gdn_prefill_exact_path.py). A constant
    per-token log-decay ``c`` gives a chunk span of 63c. ``one_steep_block`` puts one
    90-nat block among mild ones, and ``ramp`` steepens the decay along the chunk. Two
    chunks, so the second carries the first one's state. The error is held per v-head,
    relative to the reference, because the outputs are small (about 3e-3) and an
    absolute tolerance alone would pass an all-zero output.
    """
    if _backend_or_skip() != "xe3p":
        pytest.skip("the exact decay path is specific to the Xe3p kernels")

    num_heads, num_v_heads, total_seqlen = 2, 4, 128
    torch.random.manual_seed(0)
    t = torch.arange(total_seqlen) % 64
    if log_decay == "one_steep_block":
        c = torch.where((t >= 16) & (t < 32), 6.0, 1.0)
    elif log_decay == "ramp":
        c = 6.0 * t / 63.0
    else:
        c = torch.full((total_seqlen,), float(log_decay))
    c = c[:, None].expand(total_seqlen, num_v_heads).contiguous()
    device = torch.device("xpu")
    with device:
        q, k, v = gen_qkv(
            [total_seqlen],
            num_heads,
            num_heads,
            num_v_heads,
            head_size,
            torch.bfloat16,
        )
        q = torch.nn.functional.normalize(q, p=2.0, dim=-1)
        k = torch.nn.functional.normalize(k, p=2.0, dim=-1)
        b_raw = torch.randn(total_seqlen, num_v_heads)
        cu_seqlens = torch.tensor([0, total_seqlen], dtype=torch.int64)
    beta = torch.sigmoid(b_raw)
    scale = 1.0 / math.sqrt(head_size)

    # g_log = -exp(A_log) * softplus(a + dt_bias) = -c at A_log = dt_bias = 0.
    a_raw = torch.log(torch.expm1(c)).to(device)
    zeros = torch.zeros(num_v_heads, device=device)
    output, state = chunk_gated_delta_rule(
        q,
        k,
        v,
        g=a_raw,
        beta=b_raw,
        scale=scale,
        cu_seqlens=cu_seqlens,
        output_final_state=True,
        use_fused_gdn_gating=True,
        A_log=zeros,
        dt_bias=zeros,
    )
    torch.xpu.synchronize()

    ref_output, ref_state = blockwise_delta_rule(
        q.float().cpu(),
        k.float().cpu(),
        v.float().cpu(),
        [total_seqlen],
        scale_factor=scale,
        alpha=torch.exp(-c),
        beta=beta.cpu(),
        state_dtype=torch.float32,
    )
    _assert_close_to_fp32_reference(
        "fused", output, state, ref_output, ref_state.transpose(-1, -2)
    )


def _check_state_continuation(
    seq_lens, H, HV, K, state_dtype, seed, final_depends_on_start=True
):
    """Prefill that continues from a saved, nonzero ``state_dtype`` state: the
    output and the final state against the token-by-token reference started
    from the same stored values. No output_state is passed, so the returned
    state's dtype comes from the initial state. The inputs keep the history
    alive (slow decay), so a prefill that ignored or misread the initial state
    would move the output by far more than the tolerance. With
    ``final_depends_on_start`` False (a sequence long enough for the history to
    decay away) only the output is held to that."""
    _backend_or_skip()
    torch.random.manual_seed(seed)
    device = torch.device("xpu")
    total = sum(seq_lens)
    q = torch.randn(total, H, K, device=device).to(torch.bfloat16)
    k = torch.randn(total, H, K, device=device).to(torch.bfloat16)
    v = torch.randn(total, HV, K, device=device).to(torch.bfloat16)
    a = (torch.randn(total, HV, device=device) * 0.5 - 3).to(
        torch.bfloat16
    )  # slow decay
    b = torch.randn(total, HV, device=device).to(torch.bfloat16)
    A_log = torch.randn(HV, device=device) * 0.1
    dt_bias = torch.randn(HV, device=device) * 0.1
    initial = (torch.randn(len(seq_lens), HV, K, K, device=device) * 0.5).to(
        state_dtype
    )
    cu = torch.tensor(exclusive_cumsum(seq_lens), dtype=torch.int64, device=device)
    scale = K**-0.5

    out, final = chunk_gated_delta_rule(
        q,
        k,
        v,
        a,
        b,
        scale=scale,
        initial_state=initial,
        output_final_state=True,
        cu_seqlens=cu,
        use_qk_l2norm_in_kernel=True,
        use_fused_gdn_gating=True,
        A_log=A_log,
        dt_bias=dt_bias,
    )
    torch.xpu.synchronize()
    assert final.dtype == state_dtype, (
        f"the final state should follow the {state_dtype} initial state, got {final.dtype}"
    )

    ref_out, ref_final = _verify_reference(
        q, k, v, a, b, A_log, dt_bias, initial, seq_lens, scale
    )
    cold_out, cold_final = _verify_reference(
        q, k, v, a, b, A_log, dt_bias, torch.zeros_like(initial), seq_lens, scale
    )
    tol = dict(atol=1e-2, rtol=1e-2)
    assert not torch.allclose(cold_out, ref_out, **tol), (
        "the initial state hardly matters for these inputs: the test could not catch a prefill that ignores it"
    )
    assert not final_depends_on_start or not torch.allclose(
        cold_final, ref_final, **tol
    ), "the final state hardly depends on the initial state for these inputs"
    torch.testing.assert_close(out.float().cpu(), ref_out, **tol)
    torch.testing.assert_close(final.float().cpu(), ref_final, **tol)


def test_prefill_continues_a_bf16_state():
    """Three sequences (40, 70 and 9 tokens, the last short enough that its
    final state still depends on where it started) continue from a nonzero bf16
    state."""
    _check_state_continuation([40, 70, 9], 4, 8, 128, torch.bfloat16, seed=7)


@pytest.mark.parametrize("head_size", [64])
def test_prefill_continues_a_bf16_state_head_sizes(head_size: int):
    """The K = V = 64 build of the chunk kernels, with a bf16 state (a bf16
    state takes head_k_dim up to 128)."""
    _check_state_continuation([40, 70, 9], 4, 8, head_size, torch.bfloat16, seed=9)


def test_prefill_bf16_state_rounds_once():
    """A bf16 state is held in fp32 and rounded once, at the final store: on a
    long sequence with almost no decay, the run from a bf16 state matches the
    run from the same values held as fp32, and its final state is that run's
    final state rounded to bf16. A kernel that rounded the state at each chunk
    boundary would drift away over the 128 chunks."""
    _backend_or_skip()
    torch.random.manual_seed(13)
    device = torch.device("xpu")
    seq_lens, H, HV, K = [8192], 4, 8, 128
    total = sum(seq_lens)
    q = torch.randn(total, H, K, device=device).to(torch.bfloat16)
    k = torch.randn(total, H, K, device=device).to(torch.bfloat16)
    v = torch.randn(total, HV, K, device=device).to(torch.bfloat16)
    a = (torch.randn(total, HV, device=device) * 0.1 - 10).to(
        torch.bfloat16
    )  # g is about 1
    b = torch.randn(total, HV, device=device).to(torch.bfloat16)
    A_log = torch.randn(HV, device=device) * 0.1
    dt_bias = torch.randn(HV, device=device) * 0.1
    initial = (torch.randn(1, HV, K, K, device=device) * 0.5).to(torch.bfloat16)
    cu = torch.tensor(exclusive_cumsum(seq_lens), dtype=torch.int64, device=device)

    def run(state):
        out, final = chunk_gated_delta_rule(
            q,
            k,
            v,
            a,
            b,
            scale=K**-0.5,
            initial_state=state,
            output_final_state=True,
            cu_seqlens=cu,
            use_qk_l2norm_in_kernel=True,
            use_fused_gdn_gating=True,
            A_log=A_log,
            dt_bias=dt_bias,
        )
        torch.xpu.synchronize()
        return out.float(), final

    out_bf16, final_bf16 = run(initial)
    out_fp32, final_fp32 = run(initial.float())
    # One bf16 step (2**-7 relative at most): rounding once lands within it, rounding at every chunk does not.
    one_ulp = dict(rtol=2**-7, atol=1e-6)
    torch.testing.assert_close(out_bf16, out_fp32, **one_ulp)
    torch.testing.assert_close(
        final_bf16.float(), final_fp32.to(torch.bfloat16).float(), **one_ulp
    )


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_prefill_context_parallel_split_continues_a_state(state_dtype: torch.dtype):
    """The 16K-token sequence of test_prefill_context_parallel_split_matches_reference
    (Hk4/Hv12, so the same split of launch 2), continuing from a nonzero state.
    The float32 case is the control for the bf16 one."""
    _check_state_continuation(
        [16384], 4, 12, 128, state_dtype, seed=11, final_depends_on_start=False
    )


_BF16_TINY_ROUTE_CHILD_ENV = "DEEPKLOX_GDN_BF16_TINY_ROUTE_CHILD"


def test_prefill_bf16_tiny_route_child():
    """The body of test_prefill_bf16_tiny_prefills_take_either_path, run only in
    its child process. Tiny prefills (host offsets, at most 4 tokens per
    sequence, K=128 and 64) that continue from a nonzero bf16 state, with raw a/b
    through the fused gating and with precomputed g/beta (a second build of the
    MTP kernel): the output and the bf16 final state against verify_delta_rule
    started from the same bf16 values. The parent's cutoff
    decides the path, and the profiled kernel names must show it: an MTP kernel
    (RecurrentGdnKernel, or RecurrentGdnMtpChunkKernel at K=128) when every
    sequence is within the cutoff, else the two chunk kernels."""
    if os.environ.get(_BF16_TINY_ROUTE_CHILD_ENV) != "1":
        pytest.skip(
            "runs only as the child of test_prefill_bf16_tiny_prefills_take_either_path"
        )
    _backend_or_skip()
    from torch.profiler import ProfilerActivity, profile

    device = torch.device("xpu")
    H, HV = 4, 8
    cutoff = int(os.environ[_RECURRENT_MAX_T_ENV])
    cases = [
        (seq_lens, fused, K)
        for K in (128, 64)
        for seq_lens in ([3], [1, 4, 2, 3], [4, 4])
        for fused in (True, False)
    ]
    for case, (seq_lens, fused, K) in enumerate(cases):
        torch.random.manual_seed(20 + case)
        total = sum(seq_lens)
        q = torch.randn(total, H, K, device=device).to(torch.bfloat16)
        k = torch.randn(total, H, K, device=device).to(torch.bfloat16)
        v = torch.randn(total, HV, K, device=device).to(torch.bfloat16)
        a = (torch.randn(total, HV, device=device) * 0.5 - 2).to(torch.bfloat16)
        b = torch.randn(total, HV, device=device).to(torch.bfloat16)
        A_log = torch.randn(HV, device=device) * 0.1
        dt_bias = torch.randn(HV, device=device) * 0.1
        if fused:
            gates = dict(
                g=a, beta=b, use_fused_gdn_gating=True, A_log=A_log, dt_bias=dt_bias
            )
        else:
            # The reference below starts from the raw a/b, so it stays independent of these.
            softplus = torch.nn.functional.softplus(a.float() + dt_bias)
            gates = dict(
                g=torch.exp(-torch.exp(A_log) * softplus), beta=torch.sigmoid(b.float())
            )
        initial = (torch.randn(len(seq_lens), HV, K, K, device=device) * 0.5).to(
            torch.bfloat16
        )
        cu = torch.tensor(exclusive_cumsum(seq_lens), dtype=torch.int64, device=device)
        scale = K**-0.5
        with profile(activities=[ProfilerActivity.XPU]) as prof:
            out, final = chunk_gated_delta_rule(
                q,
                k,
                v,
                scale=scale,
                initial_state=initial,
                output_final_state=True,
                cu_seqlens=cu,
                cu_seqlens_cpu=cu.cpu(),
                use_qk_l2norm_in_kernel=True,
                **gates,
            )
            torch.xpu.synchronize()
        assert final.dtype == torch.bfloat16
        names = [evt.name for evt in prof.events()]
        ran_mtp = any("RecurrentGdn" in n for n in names)
        ran_chunk = any(
            "ChunkFwdOKernel" in n or "ChunkComputeAO2InvKernel" in n for n in names
        )
        assert ran_mtp or ran_chunk, (
            f"the profiler saw no GDN kernel: {sorted(set(names))[:20]}"
        )
        expect_mtp = max(seq_lens) <= cutoff
        assert (ran_mtp, ran_chunk) == (expect_mtp, not expect_mtp), (
            f"{seq_lens} (fused gating {fused}, K={K}) with cutoff {cutoff}: "
            f"MTP kernel ran={ran_mtp}, chunk kernels ran={ran_chunk}"
        )

        ref_out, ref_final = _verify_reference(
            q, k, v, a, b, A_log, dt_bias, initial, seq_lens, scale
        )
        cold_out, _ = _verify_reference(
            q, k, v, a, b, A_log, dt_bias, torch.zeros_like(initial), seq_lens, scale
        )
        tol = dict(atol=1e-2, rtol=1e-2)
        assert not torch.allclose(cold_out, ref_out, **tol), (
            "the initial state hardly matters for these inputs"
        )
        torch.testing.assert_close(
            out.float().cpu(),
            ref_out,
            **tol,
            msg=lambda m: f"{seq_lens} (fused gating {fused}, K={K}): {m}",
        )
        torch.testing.assert_close(
            final.float().cpu(),
            ref_final,
            **tol,
            msg=lambda m: f"{seq_lens} (fused gating {fused}, K={K}): {m}",
        )


@pytest.mark.parametrize("cutoff", ["0", "64"])
def test_prefill_bf16_tiny_prefills_take_either_path(cutoff: str):
    """Tiny prefills with a bf16 state run on the MTP kernel when they are
    within DEEPKLOX_GDN_PREFILL_RECURRENT_MAX_T tokens per sequence, as fp32
    ones do. The cutoff is read once per process, so each path runs in a child:
    0 keeps them on the chunk kernels, 64 sends them through the MTP kernel.
    Both must match the reference."""
    _backend_or_skip()
    _run_child_test(
        "test_prefill_bf16_tiny_route_child",
        _RECURRENT_MAX_T_ENV,
        cutoff,
        _BF16_TINY_ROUTE_CHILD_ENV,
    )


def _tiny_route_edge_cases():
    """(fused gating, v heads, sequences, initial state, state dtype, tokens per
    sequence): for each table, state dtype and total-heads bucket, a batch at
    the cutoff and one token past it. Fused gating with an initial state reads
    its table from the chunked launch mode this card takes, which
    _chunk_single_launch_modes measures, so it gets the edges of both launch
    modes. CI scope checks the first, a middle and the last bucket."""
    num_v_heads = 32
    sizes = [max(1, b // num_v_heads) for b in _TINY_ROUTE_TOTAL_HEADS_BUCKETS]
    sizes.append(2 * sizes[-1])  # past the last bucket
    buckets = (
        range(len(sizes)) if get_test_scope() == "full" else (0, 3, len(sizes) - 1)
    )
    cases = []
    for state_dtype in (torch.float32, torch.bfloat16):
        for fused, has_initial_state in (
            (True, True),
            (True, False),
            (False, True),
            (False, False),
        ):
            modes = (False, True) if fused and has_initial_state else (False,)
            for i in buckets:
                num_seqs = sizes[i]
                cutoffs = {
                    _tiny_route_max_tokens(
                        num_seqs,
                        num_v_heads,
                        fused,
                        mode,
                        has_initial_state,
                        state_dtype,
                    )
                    for mode in modes
                }
                for seq_len in sorted({c + d for c in cutoffs for d in (0, 1)}):
                    cases.append(
                        (
                            fused,
                            num_v_heads,
                            num_seqs,
                            has_initial_state,
                            state_dtype,
                            seq_len,
                        )
                    )
    return cases


_TINY_ROUTE_KEY_CASES = _tiny_route_edge_cases()
_LAUNCH_MODE_CHILD_ENV = "DEEPKLOX_GDN_LAUNCH_MODE_CHILD"


def _tiny_route_key_case_id(case):
    fused, num_v_heads, num_seqs, has_initial_state, state_dtype, seq_len = case
    return (
        f"{'fused' if fused else 'pre'}-hv{num_v_heads}-b{num_seqs}-"
        f"{'init' if has_initial_state else 'noinit'}-{str(state_dtype)[6:]}-s{seq_len}"
    )


def _run_tiny_route_key_case(case, scale=None):
    """Runs one case under the profiler (scale defaults to K**-0.5). Returns
    the kernel names, the inputs the reference needs and the outputs."""
    from torch.profiler import ProfilerActivity, profile

    fused, num_v_heads, num_seqs, has_initial_state, state_dtype, seq_len = case
    H, K = 16, 128
    device = torch.device("xpu")
    torch.random.manual_seed(5)
    seq_lens = [seq_len] * num_seqs
    total = sum(seq_lens)
    q = torch.randn(total, H, K, device=device).to(torch.bfloat16)
    k = torch.randn(total, H, K, device=device).to(torch.bfloat16)
    v = torch.randn(total, num_v_heads, K, device=device).to(torch.bfloat16)
    a = (torch.randn(total, num_v_heads, device=device) * 0.5 - 2).to(torch.bfloat16)
    b = torch.randn(total, num_v_heads, device=device).to(torch.bfloat16)
    A_log = torch.randn(num_v_heads, device=device) * 0.1
    dt_bias = torch.randn(num_v_heads, device=device) * 0.1
    if fused:
        gates = dict(
            g=a, beta=b, use_fused_gdn_gating=True, A_log=A_log, dt_bias=dt_bias
        )
    else:
        softplus = torch.nn.functional.softplus(a.float() + dt_bias)
        gates = dict(
            g=torch.exp(-torch.exp(A_log) * softplus), beta=torch.sigmoid(b.float())
        )
    initial = (torch.randn(num_seqs, num_v_heads, K, K, device=device) * 0.1).to(
        state_dtype
    )
    cu = torch.tensor(exclusive_cumsum(seq_lens), dtype=torch.int64, device=device)
    if scale is None:
        scale = K**-0.5
    with profile(activities=[ProfilerActivity.XPU]) as prof:
        out, final = chunk_gated_delta_rule(
            q,
            k,
            v,
            scale=scale,
            initial_state=initial if has_initial_state else None,
            output_final_state=True,
            cu_seqlens=cu,
            cu_seqlens_cpu=cu.cpu(),
            output_state=torch.empty_like(initial),  # sets the state dtype
            use_qk_l2norm_in_kernel=True,
            **gates,
        )
        torch.xpu.synchronize()
    names = [evt.name for evt in prof.events()]
    start = initial if has_initial_state else torch.zeros_like(initial)
    return names, (q, k, v, a, b, A_log, dt_bias, start, seq_lens, scale), out, final


def test_prefill_chunk_launch_mode_child():
    """Run only as the child of _chunk_single_launch_modes, with the tiny route
    off: prints, for each case with an initial state, whether the chunked path
    took the single launch on this card."""
    if os.environ.get(_LAUNCH_MODE_CHILD_ENV) != "1":
        pytest.skip("runs only as the child of _chunk_single_launch_modes")
    _backend_or_skip()
    for case in _TINY_ROUTE_KEY_CASES:
        if case[3]:
            names = _run_tiny_route_key_case(case)[0]
            assert not any("RecurrentGdn" in n for n in names), (
                "the tiny route is not off"
            )
            single = any("SingleLaunch" in n for n in names)
            print(f"LAUNCH_MODE {_tiny_route_key_case_id(case)} {int(single)}")


@pytest.fixture(scope="module")
def _chunk_single_launch_modes():
    """Whether the chunked path takes the single launch for each case with an
    initial state. The launch mode depends on the card, so a child with the
    tiny route off (the cutoff is read once per process) runs them."""
    env = dict(os.environ, **{_RECURRENT_MAX_T_ENV: "0", _LAUNCH_MODE_CHILD_ENV: "1"})
    safe_path = ["-P"] if getattr(sys.flags, "safe_path", False) else []
    child = subprocess.run(
        [
            sys.executable,
            *safe_path,
            "-m",
            "pytest",
            "--import-mode=append",
            "-q",
            "-s",
            "-p",
            "no:cacheprovider",
            f"{os.path.abspath(__file__)}::test_prefill_chunk_launch_mode_child",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert child.returncode == 0 and re.search(r"\b1 passed\b", child.stdout), (
        f"launch-mode child:\n{child.stdout[-3000:]}\n{child.stderr[-2000:]}"
    )
    return {
        m[1]: m[2] == "1"
        for m in re.finditer(r"^LAUNCH_MODE (\S+) ([01])$", child.stdout, re.M)
    }


@pytest.mark.parametrize("case", _TINY_ROUTE_KEY_CASES, ids=_tiny_route_key_case_id)
def test_prefill_tiny_route_keys_on_launch_mode_and_initial_state(case, request):
    """At the same total v heads, the default tiny-route cutoff follows the
    chunked path's launch mode, whether there is an initial state and the state
    dtype: the profiled kernel names show MTP (a RecurrentGdn kernel), the single
    launch or the two chunk launches, and the result matches the reference."""
    if os.environ.get(_RECURRENT_MAX_T_ENV):
        pytest.skip("the cutoff is overridden; the default route is not under test")
    _backend_or_skip()
    fused, num_v_heads, num_seqs, has_initial_state, state_dtype, seq_len = case
    single_launch = False
    if has_initial_state:
        single_launch = request.getfixturevalue("_chunk_single_launch_modes")[
            _tiny_route_key_case_id(case)
        ]
    # Precomputed gates keep their two-launch cutoff in either launch mode.
    takes_tiny_route = seq_len <= _tiny_route_max_tokens(
        num_seqs,
        num_v_heads,
        fused,
        fused and single_launch,
        has_initial_state,
        state_dtype,
    )
    names, ref_args, out, final = _run_tiny_route_key_case(case)
    if not any(
        "RecurrentGdn" in n or "ChunkFwdOKernel" in n or "SingleLaunch" in n
        for n in names
    ):
        pytest.skip("the profiler records no XPU kernel names in this build")
    ran_mtp = any("RecurrentGdn" in n for n in names)
    ran_single_launch = any("SingleLaunch" in n for n in names)
    ran_two_launches = any("ChunkFwdOKernel" in n for n in names)
    expected = (
        takes_tiny_route,
        not takes_tiny_route and single_launch,
        not takes_tiny_route and not single_launch,
    )
    assert (ran_mtp, ran_single_launch, ran_two_launches) == expected, (
        f"MTP / single launch / two launches ran: {ran_mtp} / {ran_single_launch} / "
        f"{ran_two_launches}, expected {expected}: {sorted(set(names))[:20]}"
    )

    assert final.dtype == state_dtype
    ref_out, ref_final = _verify_reference(*ref_args)
    _assert_close_to_fp32_reference(
        _tiny_route_key_case_id(case), out, final, ref_out, ref_final
    )


@pytest.mark.parametrize("fused", [False, True], ids=["pre", "fused"])
def test_prefill_negative_scale_stays_on_chunk_path(fused):
    """MTP rejects a negative scale, so a tiny prefill with one stays on the
    chunk kernels and matches the reference."""
    if os.environ.get(_RECURRENT_MAX_T_ENV):
        pytest.skip("the cutoff is overridden; the default route is not under test")
    _backend_or_skip()
    # Within the default cutoff of every table at 32 total v heads.
    modes = (False, True) if fused else (False,)
    seq_len = min(_tiny_route_max_tokens(1, 32, fused, mode, True) for mode in modes)
    case = (fused, 32, 1, True, torch.float32, seq_len)
    names, ref_args, out, final = _run_tiny_route_key_case(case, scale=-(128**-0.5))
    assert not any("RecurrentGdn" in n for n in names), sorted(set(names))[:20]
    ref_out, ref_final = _verify_reference(*ref_args)
    _assert_close_to_fp32_reference("negative scale", out, final, ref_out, ref_final)


def _tiny_route_graph_cases():
    """A batch the default cutoff sends to MTP, and a fused-gating batch with an
    initial state between the single-launch and two-launch cutoffs, where the
    router builds the chunked path's launch plan."""
    mtp_len = _tiny_route_max_tokens(8, 32, False, False, True, torch.bfloat16)
    cases = [pytest.param((False, 32, 8, True, torch.bfloat16, mtp_len), id="pre-mtp")]
    sl, tl = (_tiny_route_max_tokens(2, 32, True, mode, True) for mode in (True, False))
    if sl != tl:
        cases.append(
            pytest.param(
                (True, 32, 2, True, torch.float32, min(sl, tl) + 1), id="fused-plan"
            )
        )
    return cases


@pytest.mark.skipif(
    not hasattr(torch.xpu, "XPUGraph"), reason="torch.xpu graph capture unavailable"
)
@pytest.mark.parametrize("case", _tiny_route_graph_cases())
def test_prefill_tiny_route_graph_replay(case):
    """The tiny-route decision and the chunked path's launch plan come from host
    data only, so the call captures in an XPU graph: after q, k, v, the gates
    and the initial state are rewritten in place, a replay matches an eager run
    bit for bit and the reference."""
    if os.environ.get(_RECURRENT_MAX_T_ENV):
        pytest.skip("the cutoff is overridden; the default route is not under test")
    _backend_or_skip()
    fused, num_v_heads, num_seqs, _, state_dtype, seq_len = case
    H, K = 16, 128
    device = torch.device("xpu")
    torch.random.manual_seed(7)
    seq_lens = [seq_len] * num_seqs
    total = sum(seq_lens)
    q = torch.randn(total, H, K, device=device).to(torch.bfloat16)
    k = torch.randn(total, H, K, device=device).to(torch.bfloat16)
    v = torch.randn(total, num_v_heads, K, device=device).to(torch.bfloat16)
    a = (torch.randn(total, num_v_heads, device=device) * 0.5 - 2).to(torch.bfloat16)
    b = torch.randn(total, num_v_heads, device=device).to(torch.bfloat16)
    A_log = torch.randn(num_v_heads, device=device) * 0.1
    dt_bias = torch.randn(num_v_heads, device=device) * 0.1
    g = torch.empty(total, num_v_heads, device=device)
    beta = torch.empty(total, num_v_heads, device=device)

    def set_gates():
        if fused:
            g.copy_(a.float())
            beta.copy_(b.float())
        else:
            g.copy_(
                torch.exp(
                    -torch.exp(A_log)
                    * torch.nn.functional.softplus(a.float() + dt_bias)
                )
            )
            beta.copy_(torch.sigmoid(b.float()))

    set_gates()
    initial = (torch.randn(num_seqs, num_v_heads, K, K, device=device) * 0.1).to(
        state_dtype
    )
    cu = torch.tensor(exclusive_cumsum(seq_lens), dtype=torch.int64, device=device)
    cu_cpu = cu.cpu()
    gating = (
        dict(use_fused_gdn_gating=True, A_log=A_log, dt_bias=dt_bias) if fused else {}
    )

    def run(out, state):
        chunk_gated_delta_rule(
            q,
            k,
            v,
            g=g,
            beta=beta,
            scale=K**-0.5,
            initial_state=initial,
            output_final_state=True,
            cu_seqlens=cu,
            cu_seqlens_cpu=cu_cpu,
            output=out,
            output_state=state,
            use_qk_l2norm_in_kernel=True,
            **gating,
        )

    graph_out = torch.empty_like(v)
    graph_state = torch.empty_like(initial)
    side = torch.xpu.Stream()
    side.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(side):
        run(graph_out, graph_state)
    torch.xpu.current_stream().wait_stream(side)
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph, stream=side):
        run(graph_out, graph_state)

    for step in range(2):
        if step:
            for t in (q, k, v):
                t.copy_(torch.randn_like(t, dtype=torch.float32).to(t.dtype))
            a.copy_((torch.randn_like(a, dtype=torch.float32) * 0.5 - 2).to(a.dtype))
            b.copy_(torch.randn_like(b, dtype=torch.float32).to(b.dtype))
            set_gates()
            initial.mul_(-0.5)
        graph_out.fill_(float("nan"))
        graph_state.fill_(float("nan"))
        graph.replay()
        eager_out = torch.empty_like(v)
        eager_state = torch.empty_like(initial)
        run(eager_out, eager_state)
        torch.xpu.synchronize()
        assert torch.equal(graph_out, eager_out), (
            f"step {step}: replayed output differs from eager"
        )
        assert torch.equal(graph_state, eager_state), (
            f"step {step}: replayed state differs from eager"
        )
        ref_out, ref_final = _verify_reference(
            q, k, v, a, b, A_log, dt_bias, initial, seq_lens, K**-0.5
        )
        _assert_close_to_fp32_reference(
            f"graph replay step {step}", graph_out, graph_state, ref_out, ref_final
        )


_SHORT_BATCH_PARAMS = SCOPE_PARAMS["test_prefill_bf16_short_batch_takes_mtp_chunk_form"]


@pytest.mark.parametrize("seq_lens", _SHORT_BATCH_PARAMS["seq_lens"])
@pytest.mark.parametrize("start", _SHORT_BATCH_PARAMS["start"])
# At Hv 128, 64x1to4 and 5x1to4 take the many-v-heads grid; 5 sequences fill part of a block.
@pytest.mark.parametrize("H, HV", _SHORT_BATCH_PARAMS["H, HV"])
def test_prefill_bf16_short_batch_takes_mtp_chunk_form(
    start: str, seq_lens: list[int], H: int, HV: int
):
    """Short prefills with a bf16 state take the recurrent (MTP) route, whose
    K = V = 128 launch runs the chunk-form kernel (RecurrentGdnMtpChunkKernel):
    ragged sequences of 1 to 4 tokens (the 4-token chunk; at Hv 128, 64 sequences
    fill whole 8-sequence blocks and 5 a partial one), and sequences of up to 8
    tokens (the 8-token chunk, past the last token of a shorter sequence). The output and final state match
    verify_delta_rule, from an initial state read from initial_state and written
    to a separate output_state, or from zeros, with output_state NaN-filled: the
    kernel must not read it. The kernel name is the same on the batch-blocked and
    the one-batch grid, so which grid ran is not asserted; the reference check
    covers both."""
    _backend_or_skip()
    if not _C.is_xe3p():
        pytest.skip("the chunk-form MTP kernel is Xe3p only")
    if os.environ.get(_RECURRENT_MAX_T_ENV):
        pytest.skip("the tiny-route cutoff is overridden")
    from torch.profiler import ProfilerActivity, profile

    torch.random.manual_seed(43)
    device = torch.device("xpu")
    K = 128
    total = sum(seq_lens)
    q = torch.randn(total, H, K, device=device).to(torch.bfloat16)
    k = torch.randn(total, H, K, device=device).to(torch.bfloat16)
    v = torch.randn(total, HV, K, device=device).to(torch.bfloat16)
    a = (torch.randn(total, HV, device=device) * 0.5 - 2).to(torch.bfloat16)
    b = torch.randn(total, HV, device=device).to(torch.bfloat16)
    A_log = torch.randn(HV, device=device) * 0.1
    dt_bias = torch.randn(HV, device=device) * 0.1
    shape = (len(seq_lens), HV, K, K)
    initial = (torch.randn(shape, device=device) * 0.5).to(torch.bfloat16)
    if start == "zeros":
        initial = torch.zeros_like(initial)
    output_state = torch.full(shape, float("nan"), dtype=torch.bfloat16, device=device)
    cu = torch.tensor(exclusive_cumsum(seq_lens), dtype=torch.int64, device=device)
    scale = K**-0.5
    with profile(activities=[ProfilerActivity.XPU]) as prof:
        out, final = chunk_gated_delta_rule(
            q,
            k,
            v,
            g=a,
            beta=b,
            scale=scale,
            initial_state=initial if start == "initial_state" else None,
            output_final_state=True,
            cu_seqlens=cu,
            cu_seqlens_cpu=cu.cpu(),
            use_qk_l2norm_in_kernel=True,
            output_state=output_state,
            use_fused_gdn_gating=True,
            A_log=A_log,
            dt_bias=dt_bias,
        )
        torch.xpu.synchronize()
    names = sorted({evt.name for evt in prof.events() if "Recurrent" in evt.name})
    if not names and not any(evt.name for evt in prof.events()):
        pytest.skip("the profiler records no XPU kernel names in this build")
    assert any("RecurrentGdnMtpChunkKernel" in n for n in names), names
    assert mtp_chunk_shapes(names) == {(128, 1, 256)}, names
    # Identity slots keep the default state stores (no L2-uncached line stores).
    assert mtp_chunk_line_stores(names) == {False}, names
    assert final.dtype == torch.bfloat16
    ref_out, ref_final = _verify_reference(
        q, k, v, a, b, A_log, dt_bias, initial, seq_lens, scale
    )
    tol = dict(atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(out.float().cpu(), ref_out, **tol)
    torch.testing.assert_close(final.float().cpu(), ref_final, **tol)


@pytest.mark.parametrize("past_cutoff", [False, True], ids=["at_cutoff", "past_cutoff"])
@pytest.mark.parametrize(
    "H, HV, single_launch",
    [
        # 16 K heads at ratio 2 with fused gating: a single-launch family.
        pytest.param(16, 32, True, id="hk16_hv32_single_launch"),
        # No single-launch family: the two launches would run it.
        pytest.param(8, 16, False, id="hk8_hv16_two_launches"),
    ],
)
def test_prefill_bf16_two_short_sequences_at_ratio_2(
    H: int, HV: int, single_launch: bool, past_cutoff: bool
):
    """Two sequences with a bf16 state at V/K ratio 2, at the cutoff of the
    launch mode the chunked path would take and one token past it: up to the
    cutoff they take MTP, past it the chunked path
    (prefill_recurrent_max_tokens). The output and final state match
    verify_delta_rule either way."""
    _backend_or_skip()
    if not _C.is_xe3p():
        pytest.skip("the chunk-form MTP kernel is Xe3p only")
    if os.environ.get(_RECURRENT_MAX_T_ENV):
        pytest.skip("the tiny-route cutoff is overridden")
    from torch.profiler import ProfilerActivity, profile

    torch.random.manual_seed(47)
    device = torch.device("xpu")
    cutoff = _tiny_route_max_tokens(2, HV, True, single_launch, True, torch.bfloat16)
    seq_len = cutoff + 1 if past_cutoff else cutoff
    K, seq_lens = 128, [seq_len, seq_len]
    total = sum(seq_lens)
    q = torch.randn(total, H, K, device=device).to(torch.bfloat16)
    k = torch.randn(total, H, K, device=device).to(torch.bfloat16)
    v = torch.randn(total, HV, K, device=device).to(torch.bfloat16)
    a = (torch.randn(total, HV, device=device) * 0.5 - 2).to(torch.bfloat16)
    b = torch.randn(total, HV, device=device).to(torch.bfloat16)
    A_log = torch.randn(HV, device=device) * 0.1
    dt_bias = torch.randn(HV, device=device) * 0.1
    initial = (torch.randn(len(seq_lens), HV, K, K, device=device) * 0.5).to(
        torch.bfloat16
    )
    cu = torch.tensor(exclusive_cumsum(seq_lens), dtype=torch.int64, device=device)
    scale = K**-0.5
    with profile(activities=[ProfilerActivity.XPU]) as prof:
        out, final = chunk_gated_delta_rule(
            q,
            k,
            v,
            g=a,
            beta=b,
            scale=scale,
            initial_state=initial,
            output_final_state=True,
            cu_seqlens=cu,
            cu_seqlens_cpu=cu.cpu(),
            use_qk_l2norm_in_kernel=True,
            use_fused_gdn_gating=True,
            A_log=A_log,
            dt_bias=dt_bias,
        )
        torch.xpu.synchronize()
    names = sorted({evt.name for evt in prof.events()})
    if not any(names):
        pytest.skip("the profiler records no XPU kernel names in this build")
    if not past_cutoff:
        assert any("RecurrentGdn" in n for n in names), names
    else:
        assert not any("RecurrentGdn" in n for n in names), names
    ref_out, ref_final = _verify_reference(
        q, k, v, a, b, A_log, dt_bias, initial, seq_lens, scale
    )
    tol = dict(atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(out.float().cpu(), ref_out, **tol)
    torch.testing.assert_close(final.float().cpu(), ref_final, **tol)


@pytest.mark.parametrize(
    "which", SCOPE_PARAMS["test_prefill_rejects_fp16_state"]["which"]
)
def test_prefill_rejects_fp16_state(which: str):
    """On Xe3p an fp16 state must raise NotImplementedError, not RuntimeError.

    fp16 state is valid input, but Xe3p instantiates fp32 and bf16 state only.
    Callers treat NotImplementedError as "fall back", so it has to come from
    the Python predicate, before the C++ adapter's TORCH_CHECK rejects the same
    thing as a RuntimeError.
    """
    if _backend_or_skip() != "xe3p":
        pytest.skip("only the Xe3p specialization rejects fp16 state")

    num_heads, num_v_heads, head_size, total_seqlen = 2, 4, 128, 64
    device = torch.device("xpu")
    with device:
        q, k, v = gen_qkv(
            [total_seqlen],
            num_heads,
            num_heads,
            num_v_heads,
            head_size,
            torch.bfloat16,
        )
        k = torch.nn.functional.normalize(k, p=2.0, dim=-1)
        g = _rand_gate(total_seqlen, num_v_heads)
        beta = torch.rand(total_seqlen, num_v_heads)
        cu_seqlens = torch.tensor([0, total_seqlen], dtype=torch.int64)
        state = torch.zeros(1, num_v_heads, head_size, head_size, dtype=torch.float16)

    with pytest.raises(NotImplementedError, match="only float32 and bfloat16 state"):
        chunk_gated_delta_rule(
            q,
            k,
            v,
            g=g,
            beta=beta,
            scale=1.0,
            cu_seqlens=cu_seqlens,
            output_final_state=True,
            **{which: state},
        )


@pytest.mark.parametrize(
    "initial_dtype, output_dtype",
    [(torch.float32, torch.bfloat16), (torch.bfloat16, torch.float32)],
)
def test_prefill_rejects_mismatched_state_dtypes(
    initial_dtype: torch.dtype, output_dtype: torch.dtype
):
    """Both fp32 and bf16 are valid states now, so an initial_state and an
    output_state of different dtypes must be refused before any kernel runs."""
    _backend_or_skip()
    num_heads, num_v_heads, head_size, total_seqlen = 2, 4, 128, 64
    device = torch.device("xpu")
    with device:
        q, k, v = gen_qkv(
            [total_seqlen],
            num_heads,
            num_heads,
            num_v_heads,
            head_size,
            torch.bfloat16,
        )
        k = torch.nn.functional.normalize(k, p=2.0, dim=-1)
        g = _rand_gate(total_seqlen, num_v_heads)
        beta = torch.rand(total_seqlen, num_v_heads)
        cu_seqlens = torch.tensor([0, total_seqlen], dtype=torch.int64)
        shape = (1, num_v_heads, head_size, head_size)
        initial_state = torch.zeros(shape, dtype=initial_dtype)
        output_state = torch.empty(shape, dtype=output_dtype)

    with pytest.raises(TypeError, match="same dtype"):
        chunk_gated_delta_rule(
            q,
            k,
            v,
            g=g,
            beta=beta,
            scale=1.0,
            cu_seqlens=cu_seqlens,
            initial_state=initial_state,
            output_state=output_state,
            output_final_state=True,
        )


# ============================================================================
# Last on purpose: without its fix, this test faults the device, which takes
# every later test in the run down with it.
# ============================================================================


@pytest.mark.parametrize(
    "on_host",
    SCOPE_PARAMS["test_prefill_fused_gdn_gating_params_on_host_raise"]["on_host"],
)
def test_prefill_fused_gdn_gating_params_on_host_raise(on_host):
    """A_log / dt_bias left on the host must raise, not be read on the device.

    The check runs before the pointers are handed to the in-kernel gating.
    The shape is inside the specialization, so the call reaches that check.
    """
    _backend_or_skip()

    device = torch.device("xpu")
    head_size = 128
    total, num_heads, num_v_heads = 64, 2, 4
    q = torch.randn(total, num_heads, head_size, dtype=torch.bfloat16, device=device)
    k = torch.nn.functional.normalize(
        torch.randn(total, num_heads, head_size, dtype=torch.bfloat16, device=device),
        p=2.0,
        dim=-1,
    )
    v = torch.randn(total, num_v_heads, head_size, dtype=torch.bfloat16, device=device)
    a = torch.randn(total, num_v_heads, dtype=torch.bfloat16, device=device)
    b = torch.randn(total, num_v_heads, dtype=torch.bfloat16, device=device)
    params = {
        "A_log": torch.randn(num_v_heads, device=device) * 0.2,
        "dt_bias": torch.randn(num_v_heads, device=device) * 0.2,
    }
    params[on_host] = params[on_host].cpu()
    cu_seqlens = torch.tensor([0, total], dtype=torch.int64, device=device)

    # The same-device check (all operands on q's device) runs before the
    # per-tensor XPU check, so either message means the call was refused.
    with pytest.raises(RuntimeError, match="must be on (XPU|q's device)"):
        chunk_gated_delta_rule(
            q,
            k,
            v,
            g=a,
            beta=b,
            scale=1.0,
            cu_seqlens=cu_seqlens,
            output_final_state=True,
            use_fused_gdn_gating=True,
            **params,
        )


# CI runs every collected case as its own process, so the
# tests below are dropped before collection and CI never spawns a process for
# them; the rest run, at their CI_SCOPE_PARAMS shapes where they have them.
if get_test_scope() == "ci":
    del test_prefill_backend_probes_the_current_device
    del test_prefill_batch_end_mismatch_runs_empty
    del test_prefill_matches_reference
    del test_prefill_l2norm_in_kernel_matches_prenormalized
    del test_prefill_rejects_head_size_above_resident_state
    del test_prefill_rejects_missing_gate
    del test_prefill_rejects_gqa
    del test_prefill_xe3p_rejects_fp16
    del test_prefill_tiny_route_child
    del test_prefill_tiny_prefills_take_either_path
    del test_prefill_launch1_store_child
    del test_prefill_launch1_store_follows_rounds_bound
    del test_prefill_launch1_stagger_child
    del test_prefill_launch1_stagger_keeps_results
    del test_prefill_context_parallel_split_matches_reference
    del test_prefill_kernel_nonfull
    del test_chunked_prefill
    del test_prefill_kernel_1token
    del test_prefill_kernel_tiny_batch_host_offsets
    del test_prefill_mixed_initial_state
    del test_prefill_tiny_batch_carries_initial_state
    del test_checkpoint_serving_call
    del test_checkpoint_context_parallel_split
    del test_checkpoint_bf16_state
    del test_checkpoint_graph_replay
    del test_checkpoint_noop
    del test_prefill_fused_gdn_gating_matches_two_step
    del test_prefill_fused_gdn_gating_tiny_batch
    del test_prefill_fused_gdn_gating_requires_params
    del test_prefill_fused_gdn_gating_matches_reference
    del test_prefill_served_shape
    del test_prefill_kv_ratio_8
    del test_prefill_large_grid_from_initial_state
    del test_prefill_odd_kv_ratio
    del test_prefill_repeats_bit_identical
    del test_prefill_multi_segment
    del test_prefill_served_shape_long_is_finite
    del test_prefill_served_shape_long_matches_reference
    del test_prefill_rejects_cu_seqlens_out_of_bounds
    del test_prefill_zero_length_sequence
    del test_prefill_ragged_batch_matches_reference
    del test_prefill_ragged_batch_from_initial_state
    del test_prefill_single_sequence_spans_q
    del test_prefill_single_sequence_empty_q
    del test_prefill_negative_scale_past_decay_edge
    del test_prefill_continues_a_bf16_state
    del test_prefill_context_parallel_split_continues_a_state
    del test_prefill_continues_a_bf16_state_head_sizes
    del test_prefill_bf16_state_rounds_once
    del test_prefill_rejects_mismatched_state_dtypes
    del test_prefill_bf16_tiny_route_child
    del test_prefill_bf16_tiny_prefills_take_either_path
    del test_prefill_rejects_fp16_state
    del test_prefill_fused_gdn_gating_params_on_host_raise
