# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Tests for GDN prefill (chunk_gated_delta_rule) on chunks that decay past the
# range of the kernel's factored path.
#
# The Xe3p chunk kernel factors the decay mask of a 64-token chunk about a pivot
# when the chunk decays by at most 128 nats (kFactoredDecayMax in
# csrc/gdn/kernels/gdn_attention/xe35_chunk_gated_delta_rule_kernels.hpp), and
# applies it element by element, or with one pivot per 16-token block, past that:
# the exact path. The other prefill tests draw gates whose chunks stay on the
# factored path (_rand_gate in test_gdn_prefill.py floors them), so this file is
# where the exact path is checked, with the precomputed gates that
# benchmarks/benchmark_gdn_prefill.py draws.
#
# From test_prefill_fused_gating_per_head_paths on, each test asserts every v-head's
# path by the kernel's rule on the host (_chunk_paths); the constants test guards that
# rule. Fused-gating launches compile only the per-element mask, so a "pivots" head
# runs it there.

from __future__ import annotations

import math
import re
from pathlib import Path

import pytest
import torch

from .reference_delta_rule import blockwise_delta_rule
from ..utils import get_scope_params
from deepklox import _C
from deepklox.gdn_interface import chunk_gated_delta_rule, _prefill_backend

# Skip, rather than fail, in a deepklox build without the gdn kernel group.
pytestmark = pytest.mark.skipif(
    not hasattr(_C, "chunk_gated_delta_rule"),
    reason="chunk_gated_delta_rule needs a deepklox build with the gdn kernel group",
)

# q/k heads, v heads (GVA) and head size. Few heads keep the CPU reference quick.
_H, _HV, _K = 2, 4, 128
# A chunk decays by a[0] - a[63], the log-gates of its last 63 tokens added up.
_CHUNK_DECAY_TOKENS = 63
# Output and state, per v-head, relative to the reference's norm: the elementwise
# tolerances alone pass an all-zero output wherever the reference is small.
_MAX_REL_RMSE = 2e-2
_CHUNK_SIZE = 64
# The chunk decay (nats) past which launch 2 takes the exact path.
_EXACT_DECAY_NATS = 128.0
# An exact chunk uses block pivots while none of its 16-token blocks decays by
# more than this, a[16j] - a[16j + 15] (kPivotBlock, kBlockSpanMax).
_BLOCK = 16
_BLOCK_SPAN_MAX = 80.0
# Launch 2 splits each sequence into two segments when the average sequence has
# at least twice this many chunks (kCpMinSegmentChunks) and its work-groups fill
# at most an eighth of the resident ones, this many per Xe core (kFwdOWgsPerXeCore).
_CP_MIN_SEGMENT_CHUNKS = 128
_FWD_O_WGS_PER_XE_CORE = 4
# Banded gates, g_log = -(lo + (hi - lo) * U[0, 1)), one path per v-head by the
# bounds: (0, 2) a chunk under 126 nats; (2.1, 5) past 132 with blocks under 75;
# (2.5, 3.5) past 157 with blocks under 53; (5.5, 11) every block past 82.
_BANDED_HEADS = [
    (0.0, 2.0, "factored"),
    (2.1, 5.0, "pivots"),
    (2.5, 3.5, "pivots"),
    (5.5, 11.0, "per_element"),
]
# Raw gates of test_prefill_fused_gating_per_head_paths per v-head, a uniform in
# [a_lo, a_hi): (a_lo, a_hi, A_log, dt_bias, path). The per-token decay
# exp(A_log) * softplus(a + dt_bias) is bounded, which fixes the path: at most 1.32
# nats (chunk under 83); 2.60 to 4.91 (chunk past 163, blocks under 74); 2.25 to
# 3.35 (chunk past 141, blocks under 51); 7.59 to 15.6 with exp(A_log) = 16, as a
# model's large A_log gives (every block past 113). bf16 rounding of a moves these
# by less than 1 %.
_FUSED_HEADS = [
    (-1.0, 1.0, 0.0, 0.0, "factored"),
    (1.5, 3.5, 0.2, 0.5, "pivots"),
    (3.0, 4.5, -0.3, 0.0, "pivots"),
    (-1.0, 0.0, math.log(16.0), 0.5, "per_element"),
]
# The kernel sources the constants above copy, and the op benchmark that copies
# two of them (test_prefill_exact_path_constants_match_kernel).
_REPO_DIR = Path(__file__).resolve().parents[2]
_KERNEL_DIR = _REPO_DIR / "csrc" / "gdn" / "kernels" / "gdn_attention"
_OP_BENCHMARK = _REPO_DIR / "benchmarks" / "benchmark_op_gdn.py"


# ============================================================================
# Test scope parameters (``ci`` is a smoke subset; see tests/utils.py)
# ============================================================================
FULL_SCOPE_PARAMS = {
    "test_prefill_steep_gates_match_reference": {
        # gate_scale 5 puts every chunk past 128 nats (about 157 each), 4 puts
        # about half of them there, 2 is the factored-path control.
        "seq_lens, gate_scale": [
            ([64], 5.0), ([256], 5.0), ([200, 129], 5.0),
            ([256], 4.0), ([200, 129], 4.0),
            ([256], 2.0), ([200, 129], 2.0),
        ],
    },
    "test_prefill_mixed_head_decay_matches_reference": {
        "seq_lens": [[256], [200, 129]],
    },
    "test_prefill_decay_around_the_factored_limit": {
        # Per-token log-decay c: a chunk decays by 63 c, so 126 and 129 straddle
        # the 128-nat limit and 189 is well past it. A 16-token block decays by
        # 15 c: 73.5 and 79.5 nats (4.9, 5.3) take the block-pivot O GEMM, 81, 90
        # and 120 (5.4, 6.0, 8.0) the per-element mask past kBlockSpanMax = 80.
        "per_token_decay": [2.0, 2.05, 3.0, 4.9, 5.3, 5.4, 6.0, 8.0],
    },
    "test_prefill_continued_state_on_exact_chunks": {
        "gate_scale": [5.0, 4.0, 6.0, 10.0],
    },
    "test_prefill_mixed_blocks_in_one_chunk": {
        # Four per-token log-decays, one per 16-token block of every chunk.
        "per_block": [
            [0.5, 6.0, 1.0, 5.0],   # one block past the limit, chunk decay ~200
            [6.0, 1.0, 1.0, 1.0],   # first block past the limit
            [1.0, 1.0, 1.0, 6.0],   # last block past the limit
            [2.0, 2.0, 2.0, 2.3],   # all blocks pivoted, chunk decay ~133
            [5.3, 5.3, 5.3, 5.3],   # all just under the limit
            [5.4, 5.4, 5.4, 5.4],   # all just over the limit
        ],
    },
    "test_prefill_very_steep_random_gates": {
        # -scale * U[0,1): at 8 to 12 the share of blocks past 80 nats goes from
        # a few percent to most.
        "seq_lens, gate_scale": [
            ([256], 8.0), ([200, 129], 8.0), ([256], 12.0), ([200, 129], 12.0),
            ([70, 1, 64, 65], 10.0),
        ],
    },
    "test_prefill_mixed_head_scales_across_block_limit": {
        "seq_lens": [[256]],
    },
    # The gating fused into the kernel, one v-head on each path (_FUSED_HEADS).
    "test_prefill_fused_gating_per_head_paths": {
        "seq_lens": [[320], [65, 130, 64, 257]],
        "head_size": [128, 192],
    },
    # Launch 2 in two segments per sequence: one sequence of 260 chunks, and two
    # of 257 and 258 (the split takes the average, at least 2 x 128 chunks).
    "test_prefill_long_sequence_two_segments": {
        "seq_lens": [[16613], [16400, 16450]],
    },
    # Head sizes 64 and 192 (128 is every other test's): DkTiles 1 and 3.
    "test_prefill_head_dims_per_head_paths": {
        "head_size, heads": [
            pytest.param(64, _BANDED_HEADS, id="64"),
            pytest.param(192, _BANDED_HEADS, id="192"),
        ],
    },
    "test_prefill_head_dim_192_steep_gates": {
        # Head size 192 has its own launch-2 kernels. 16 sequences of 21 chunks put
        # launch 2 past one resident wave on the tuning part, where it stops
        # prefetching the next chunk.
        "seq_lens, gate_scale": [
            ([200, 129], 5.0), ([256], 10.0), ([200, 129], 2.0), ([1344] * 16, 5.0),
        ],
    },
    "test_prefill_head_dim_192_continued_state": {
        "gate_scale": [5.0, 10.0],
    },
}

CI_SCOPE_PARAMS = {
    "test_prefill_steep_gates_match_reference": {
        "seq_lens, gate_scale": [([200, 129], 5.0)],
    },
    "test_prefill_mixed_head_decay_matches_reference": {
        "seq_lens": [[256]],
    },
    "test_prefill_decay_around_the_factored_limit": {
        "per_token_decay": [2.05, 5.4],
    },
    "test_prefill_continued_state_on_exact_chunks": {
        "gate_scale": [5.0],
    },
    "test_prefill_mixed_blocks_in_one_chunk": {
        "per_block": [[0.5, 6.0, 1.0, 5.0]],
    },
    "test_prefill_very_steep_random_gates": {
        "seq_lens, gate_scale": [([200, 129], 10.0)],
    },
    "test_prefill_mixed_head_scales_across_block_limit": {
        "seq_lens": [[256]],
    },
    "test_prefill_fused_gating_per_head_paths": {
        "seq_lens": [[192]],
        "head_size": [128],
    },
    "test_prefill_long_sequence_two_segments": {"seq_lens": [[16613]]},
    "test_prefill_head_dims_per_head_paths": {
        "head_size, heads": [pytest.param(64, _BANDED_HEADS, id="64")],
    },
    "test_prefill_head_dim_192_steep_gates": {
        "seq_lens, gate_scale": [([200, 129], 5.0), ([1344] * 16, 5.0)],
    },
    "test_prefill_head_dim_192_continued_state": {
        "gate_scale": [5.0],
    },
}

SCOPE_PARAMS = {
    name: get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS, name)
    for name in FULL_SCOPE_PARAMS
}


# ============================================================================
# Helpers
# ============================================================================
def _backend_or_skip() -> None:
    if not torch.xpu.is_available():
        pytest.skip("XPU device not available")
    if _prefill_backend(torch.device("xpu")) != "xe3p":
        pytest.skip("the exact decay path is in the Xe3p kernels only")


def _inputs(total: int, device: torch.device, head_dim: int = _K):
    """Random q/k normalized once outside the op, random v and beta."""
    q = torch.randn(total, _H, head_dim, device=device)
    k = torch.randn(total, _H, head_dim, device=device)
    q = torch.nn.functional.normalize(q, dim=-1).to(torch.bfloat16)
    k = torch.nn.functional.normalize(k, dim=-1).to(torch.bfloat16)
    v = torch.randn(total, _HV, head_dim, dtype=torch.bfloat16, device=device)
    beta = torch.rand(total, _HV, dtype=torch.float32, device=device)
    return q, k, v, beta


def _pregen_g(total: int, scale, device: torch.device) -> torch.Tensor:
    """exp-space float32 g from the log-decay -scale * U[0, 1): about 31.5 * scale
    nats per chunk. ``scale`` is a number, or one per v-head."""
    scale = torch.as_tensor(scale, dtype=torch.float32, device=device)
    return (-scale * torch.rand(total, _HV, device=device)).exp()


def _reference(q, k, v, seq_lens, g, beta, scale):
    return blockwise_delta_rule(
        q.float().cpu(), k.float().cpu(), v.float().cpu(), seq_lens,
        scale_factor=scale, alpha=g.cpu(), beta=beta.cpu(),
        state_dtype=torch.float32,
    )


def _rel_rmse(got: torch.Tensor, ref: torch.Tensor, head_dim: int) -> torch.Tensor:
    """Per v-head relative RMSE; head_dim is where ``got`` has its v-heads."""
    dims = tuple(d for d in range(got.dim()) if d != head_dim)
    diff = (got.float() - ref.float()).pow(2).sum(dim=dims).sqrt()
    return diff / ref.float().pow(2).sum(dim=dims).sqrt().clamp_min(1e-6)


def _assert_matches(output, state, ref_output, ref_state):
    """The op's output [T, HV, V] and V-major state [N, HV, V, K] against the
    reference's output and K-major state."""
    ref_output = ref_output.to(device=output.device, dtype=torch.bfloat16)
    ref_state = ref_state.transpose(-1, -2).to(state.device)
    torch.testing.assert_close(output, ref_output, atol=3e-2, rtol=2e-2)
    torch.testing.assert_close(state, ref_state, atol=1e-2, rtol=1e-2)
    out_err = _rel_rmse(output, ref_output, head_dim=1)
    state_err = _rel_rmse(state, ref_state, head_dim=1)
    assert (out_err < _MAX_REL_RMSE).all(), f"output relative RMSE per v-head: {out_err}"
    assert (state_err < _MAX_REL_RMSE).all(), f"state relative RMSE per v-head: {state_err}"


def _run(q, k, v, g, beta, seq_lens, scale, initial_state=None):
    device = q.device
    cu_seqlens = torch.tensor(
        [0, *torch.tensor(seq_lens).cumsum(0).tolist()], dtype=torch.int64, device=device)
    return chunk_gated_delta_rule(
        q, k, v, g=g, beta=beta, scale=scale, initial_state=initial_state,
        output_final_state=True, cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=False, use_fused_gdn_gating=False,
    )


def _run_fused(q, k, v, a, b, A_log, dt_bias, seq_lens, scale):
    """chunk_gated_delta_rule with the gating fused into the kernel: raw a and b
    in q's dtype, A_log and dt_bias in float32, as vLLM calls it."""
    cu_seqlens = torch.tensor(
        [0, *torch.tensor(seq_lens).cumsum(0).tolist()], dtype=torch.int64, device=q.device)
    return chunk_gated_delta_rule(
        q, k, v, g=a, beta=b, scale=scale, output_final_state=True,
        cu_seqlens=cu_seqlens, use_qk_l2norm_in_kernel=False,
        use_fused_gdn_gating=True, A_log=A_log, dt_bias=dt_bias,
    )


def _chunk_paths(g_log, seq_lens):
    """Per v-head, the set of decay paths its full chunks take by launch 2's rule:
    "factored", "pivots" or "per_element". A sequence is chunked from its own
    first token, and a short last chunk is left out."""
    paths = [set() for _ in range(g_log.shape[1])]
    start = 0
    for n in seq_lens:
        for c in range(n // _CHUNK_SIZE):
            g = g_log[start + c * _CHUNK_SIZE : start + (c + 1) * _CHUNK_SIZE]
            decay = -g[1:].sum(0)  # a[0] - g_last
            blocks = torch.stack(
                [-g[j + 1 : j + _BLOCK].sum(0) for j in range(0, _CHUNK_SIZE, _BLOCK)]
            )  # a[16j] - a[16j + 15]
            pivoted = (blocks <= _BLOCK_SPAN_MAX).all(0)
            for head, d in enumerate(decay.tolist()):
                if d <= _EXACT_DECAY_NATS:
                    paths[head].add("factored")
                else:
                    paths[head].add("pivots" if pivoted[head] else "per_element")
        start += n
    return paths


def _banded_g_log(total, heads):
    """g_log [total, num_v_heads]: head h uniform in (-hi, -lo] of heads[h]."""
    lo = torch.tensor([head[0] for head in heads])
    hi = torch.tensor([head[1] for head in heads])
    return -(lo + (hi - lo) * torch.rand(total, len(heads)))


def _check_banded(seq_lens, heads, head_size=_K):
    """One precomputed-gate launch over seq_lens on banded gates, each v-head on
    the path its band names, against the reference."""
    device = torch.device("xpu")
    total = sum(seq_lens)
    g_log = _banded_g_log(total, heads)
    paths = _chunk_paths(g_log, seq_lens)
    assert paths == [{head[2]} for head in heads], f"paths per v-head: {paths}"
    q, k, v, beta = _inputs(total, device, head_size)
    g = g_log.exp().to(device)
    scale = head_size ** -0.5
    output, state = _run(q, k, v, g, beta, seq_lens, scale)
    assert torch.isfinite(output).all() and torch.isfinite(state).all()
    _assert_matches(output, state, *_reference(q, k, v, seq_lens, g, beta, scale))


# ============================================================================
# Tests
# ============================================================================
@pytest.mark.parametrize(
    "seq_lens, gate_scale",
    SCOPE_PARAMS["test_prefill_steep_gates_match_reference"]["seq_lens, gate_scale"],
)
def test_prefill_steep_gates_match_reference(seq_lens: list[int], gate_scale: float):
    """Pregenerated gates at several decay strengths against the reference.

    Scale 5 sends every chunk down the exact path, 4 mixes both paths across the
    chunks of one launch, and 2 is the factored-path control. The sequences cover
    a single chunk, several chunks, partial last chunks and a varlen batch.
    """
    _backend_or_skip()
    torch.manual_seed(0)
    device = torch.device("xpu")
    total = sum(seq_lens)
    scale = _K ** -0.5
    q, k, v, beta = _inputs(total, device)
    g = _pregen_g(total, gate_scale, device)

    output, state = _run(q, k, v, g, beta, seq_lens, scale)
    ref_output, ref_state = _reference(q, k, v, seq_lens, g, beta, scale)
    _assert_matches(output, state, ref_output, ref_state)


@pytest.mark.parametrize(
    "seq_lens", SCOPE_PARAMS["test_prefill_mixed_head_decay_matches_reference"]["seq_lens"]
)
def test_prefill_mixed_head_decay_matches_reference(seq_lens: list[int]):
    """One launch with a different decay strength per v-head.

    A real model's heads decay at different rates, so one launch runs factored
    and exact chunks side by side. Heads 0 and 1 stay on the factored path
    (about 16 and 63 nats per chunk); heads 2 and 3 go past 128 (about 142 and
    157).
    """
    _backend_or_skip()
    torch.manual_seed(1)
    device = torch.device("xpu")
    total = sum(seq_lens)
    scale = _K ** -0.5
    q, k, v, beta = _inputs(total, device)
    g = _pregen_g(total, [0.5, 2.0, 4.5, 5.0], device)

    output, state = _run(q, k, v, g, beta, seq_lens, scale)
    ref_output, ref_state = _reference(q, k, v, seq_lens, g, beta, scale)
    _assert_matches(output, state, ref_output, ref_state)


@pytest.mark.parametrize(
    "per_token_decay",
    SCOPE_PARAMS["test_prefill_decay_around_the_factored_limit"]["per_token_decay"],
)
def test_prefill_decay_around_the_factored_limit(per_token_decay: float):
    """A constant decay per token, on both sides of the 128-nat and 80-nat limits.

    A chunk decays by 63 times the per-token log-decay: 126 for 2.0, which the
    factored path still takes, 129 for 2.05, the first value past it, and 189
    for 3.0. Past 128 nats a 16-token block decays by 15 times it: 73.5 and 79.5
    nats (4.9, 5.3) take the block-pivot O GEMM, and 81, 90 and 120 (5.4, 6.0,
    8.0) the per-element mask. Two chunks, so the second carries the first's
    state.
    """
    _backend_or_skip()
    torch.manual_seed(2)
    device = torch.device("xpu")
    seq_lens = [128]
    scale = _K ** -0.5
    q, k, v, beta = _inputs(sum(seq_lens), device)
    g = torch.full((sum(seq_lens), _HV), math.exp(-per_token_decay),
                   dtype=torch.float32, device=device)

    output, state = _run(q, k, v, g, beta, seq_lens, scale)
    ref_output, ref_state = _reference(q, k, v, seq_lens, g, beta, scale)
    _assert_matches(output, state, ref_output, ref_state)


@pytest.mark.parametrize(
    "gate_scale", SCOPE_PARAMS["test_prefill_continued_state_on_exact_chunks"]["gate_scale"]
)
def test_prefill_continued_state_on_exact_chunks(gate_scale: float):
    """The second half of a sequence, started from the first half's final state,
    against one reference pass over the whole sequence.

    This reaches the carried-state term of the exact path (the state's rows are
    scaled by exp(a) there), which a zero initial state does not. The split falls
    on a chunk boundary, so the chunks are the same as in the single pass.
    """
    _backend_or_skip()
    torch.manual_seed(3)
    device = torch.device("xpu")
    first, second = 128, 128
    total = first + second
    scale = _K ** -0.5
    q, k, v, beta = _inputs(total, device)
    g = _pregen_g(total, gate_scale, device)

    _, state1 = _run(q[:first], k[:first], v[:first], g[:first], beta[:first],
                     [first], scale)
    output2, state2 = _run(q[first:], k[first:], v[first:], g[first:], beta[first:],
                           [second], scale, initial_state=state1)

    ref_output, ref_state = _reference(q, k, v, [total], g, beta, scale)
    _assert_matches(output2, state2, ref_output[first:], ref_state)


def _block_decay_g(seq_len: int, per_block, device) -> torch.Tensor:
    """exp-space g with a constant per-token log-decay inside each 16-token block of a chunk
    (``per_block``: four values, repeated for every chunk), the same for every v-head."""
    c = torch.tensor(per_block, dtype=torch.float32, device=device).repeat_interleave(16)
    c = c.repeat(seq_len // 64 + 1)[:seq_len]
    return (-c[:, None].expand(seq_len, _HV)).exp().contiguous()


@pytest.mark.parametrize(
    "per_block", SCOPE_PARAMS["test_prefill_mixed_blocks_in_one_chunk"]["per_block"]
)
def test_prefill_mixed_blocks_in_one_chunk(per_block):
    """Steep and mild 16-token blocks in one chunk. The block-pivot O GEMM needs every
    block of the chunk within 80 nats, so a single block past it sends the whole chunk
    to the per-element mask."""
    _backend_or_skip()
    torch.manual_seed(11)
    device = torch.device("xpu")
    seq_lens = [192]
    scale = _K ** -0.5
    q, k, v, beta = _inputs(sum(seq_lens), device)
    g = _block_decay_g(seq_lens[0], per_block, device)
    output, state = _run(q, k, v, g, beta, seq_lens, scale)
    _assert_matches(output, state, *_reference(q, k, v, seq_lens, g, beta, scale))


@pytest.mark.parametrize(
    "seq_lens, gate_scale",
    SCOPE_PARAMS["test_prefill_very_steep_random_gates"]["seq_lens, gate_scale"],
)
def test_prefill_very_steep_random_gates(seq_lens: list[int], gate_scale: float):
    """Random gates -gate_scale * U[0, 1) in varlen batches, from a few percent of the
    blocks past 80 nats (8) to most of them (12)."""
    _backend_or_skip()
    torch.manual_seed(12)
    device = torch.device("xpu")
    total = sum(seq_lens)
    scale = _K ** -0.5
    q, k, v, beta = _inputs(total, device)
    g = _pregen_g(total, gate_scale, device)
    output, state = _run(q, k, v, g, beta, seq_lens, scale)
    _assert_matches(output, state, *_reference(q, k, v, seq_lens, g, beta, scale))


@pytest.mark.parametrize(
    "seq_lens",
    SCOPE_PARAMS["test_prefill_mixed_head_scales_across_block_limit"]["seq_lens"],
)
def test_prefill_mixed_head_scales_across_block_limit(seq_lens: list[int]):
    """One launch whose four v-heads decay at -3, -6, -9 and -12 times U[0, 1): the heads
    run factored, block-pivot and per-element exact chunks side by side."""
    _backend_or_skip()
    torch.manual_seed(13)
    device = torch.device("xpu")
    scale = _K ** -0.5
    q, k, v, beta = _inputs(sum(seq_lens), device)
    g = _pregen_g(sum(seq_lens), [3.0, 6.0, 9.0, 12.0], device)
    output, state = _run(q, k, v, g, beta, seq_lens, scale)
    _assert_matches(output, state, *_reference(q, k, v, seq_lens, g, beta, scale))


@pytest.mark.parametrize(
    "head_size", SCOPE_PARAMS["test_prefill_fused_gating_per_head_paths"]["head_size"]
)
@pytest.mark.parametrize(
    "seq_lens", SCOPE_PARAMS["test_prefill_fused_gating_per_head_paths"]["seq_lens"]
)
def test_prefill_fused_gating_per_head_paths(seq_lens: list[int], head_size: int):
    """The gating fused into the kernel (use_fused_gdn_gating=True): raw a and b
    in bf16 with A_log and dt_bias, g = -exp(A_log) * softplus(a + dt_bias) and
    beta = sigmoid(b) formed in the kernel. This runs launch 2's variant that
    rescales U in registers on exact chunks, which the precomputed-gate tests do
    not reach. One v-head on each path (_FUSED_HEADS), in one launch; K = V = 128
    and 192."""
    _backend_or_skip()
    assert len(_FUSED_HEADS) == _HV
    torch.manual_seed(0)
    device = torch.device("xpu")
    total = sum(seq_lens)
    a_lo, a_hi, A_log, dt_bias = (
        torch.tensor([head[i] for head in _FUSED_HEADS]) for i in range(4)
    )
    a = (a_lo + (a_hi - a_lo) * torch.rand(total, _HV)).to(torch.bfloat16)
    b = torch.randn(total, _HV).to(torch.bfloat16)
    # The gates the kernel forms, in float32 from the bf16 inputs it is given.
    g_log = -A_log.exp() * torch.nn.functional.softplus(a.float() + dt_bias)
    beta = b.float().sigmoid()
    paths = _chunk_paths(g_log, seq_lens)
    assert paths == [{head[4]} for head in _FUSED_HEADS], f"paths per v-head: {paths}"

    q, k, v, _ = _inputs(total, device, head_size)
    scale = head_size ** -0.5
    output, state = _run_fused(
        q, k, v, a.to(device), b.to(device), A_log.to(device), dt_bias.to(device),
        seq_lens, scale)
    assert torch.isfinite(output).all() and torch.isfinite(state).all()
    _assert_matches(
        output, state, *_reference(q, k, v, seq_lens, g_log.exp(), beta, scale))


@pytest.mark.parametrize(
    "seq_lens", SCOPE_PARAMS["test_prefill_long_sequence_two_segments"]["seq_lens"]
)
def test_prefill_long_sequence_two_segments(seq_lens: list[int]):
    """Sequences of at least 2 x 128 chunks on average, with few work-groups
    (B x Hv x V / 64 = 8 or 16): launch 2 runs each sequence in two segments
    (fwd_o_segments), its StateOnly pass carrying the state into the second
    segment's slot. The test checks both halves of fwd_o_segments' condition: a
    case whose lengths would run one segment fails, and a device with too few
    Xe cores for the split skips; the split itself is not visible from Python.
    Banded gates, one v-head on each path; output over every token and the final
    state match the reference."""
    _backend_or_skip()
    torch.manual_seed(0)
    batch = len(seq_lens)
    chunks = sum(-(-n // _CHUNK_SIZE) for n in seq_lens)  # chunk-padded, per sequence
    assert chunks // batch >= 2 * _CP_MIN_SEGMENT_CHUNKS, seq_lens
    # The op's Xe-core count (query_sm_count: gpu_slices x gpu_subslices_per_slice).
    xe_cores = torch.xpu.get_device_properties(torch.device("xpu")).gpu_subslice_count
    wgs = batch * _HV * (_K // _CHUNK_SIZE)
    if 8 * wgs > xe_cores * _FWD_O_WGS_PER_XE_CORE:
        pytest.skip(
            f"{wgs} work-groups need at least {-(-8 * wgs // _FWD_O_WGS_PER_XE_CORE)} Xe "
            f"cores for launch 2's two segments; this device has {xe_cores}"
        )
    _check_banded(seq_lens, _BANDED_HEADS)


@pytest.mark.parametrize(
    "head_size, heads",
    SCOPE_PARAMS["test_prefill_head_dims_per_head_paths"]["head_size, heads"],
)
def test_prefill_head_dims_per_head_paths(head_size: int, heads: list[tuple]):
    """K = V = 64 or 192: launch 2's DkTiles 1 and 3 instantiations on banded
    gates, each v-head on one path, against the reference."""
    _backend_or_skip()
    torch.manual_seed(0)
    _check_banded([320], heads, head_size)


def _kernel_constant(text, name):
    """The value of `static constexpr <type> <name> = <expression>;` in a kernel
    source, with the constants it names substituted (numbers and + - * / only)."""
    m = re.search(rf"constexpr\s+\w+\s+{name}\s*=\s*([^;]+);", text)
    assert m, f"{name} not found in the kernel sources"
    expr = m.group(1)
    for ref in set(re.findall(r"\bk[A-Z]\w*", expr)):
        expr = re.sub(rf"\b{ref}\b", repr(_kernel_constant(text, ref)), expr)
    expr = re.sub(r"(\d+(?:\.\d*)?(?:e[+-]?\d+)?)f\b", r"\1", expr)
    assert re.fullmatch(r"[\d.e\s()+\-*/]+", expr), f"{name} = {m.group(1)}"
    return float(eval(expr, {"__builtins__": {}}, {}))


def _without_whitespace(code):
    return re.sub(r"\s+", "", code)


# The kernel code this file's path rule and segment check copy, as it reads in
# the kernel sources (compared without whitespace).
_KERNEL_RULE_CODE = [
    (
        "chunk_is_exact: D = a[0] - g_last past the threshold",
        "return a_first - g_last > kFactoredDecayMax;",
    ),
    (
        "chunk_blocks_pivoted: every block's a[16j] - a[16j + 15] up to the limit",
        "for (int j = 0; j < chunk_size / kPivotBlock; ++j) {"
        " ok &= a_chunk[j * kPivotBlock] - a_chunk[j * kPivotBlock + kPivotBlock - 1]"
        " <= kBlockSpanMax;",
    ),
    ("block pivots only on exact chunks", "exact && chunk_blocks_pivoted("),
    (
        "fwd_o_segments' work-group and length terms",
        "const int wgs = batch_size * num_v_heads * (head_v_dim / chunk_size);"
        " const int resident = xe_core_count * kFwdOWgsPerXeCore;"
        " const int avg_chunks = total_virtual_seqlen / (batch_size * chunk_size);",
    ),
    (
        "fwd_o_segments' two-segment condition",
        "return (8 * wgs <= resident && avg_chunks >= 2 * kCpMinSegmentChunks) ? 2 : 1;",
    ),
]


def test_prefill_exact_path_constants_match_kernel():
    """The path rule this file applies on the host is the kernel's, read from the
    kernel sources: chunk size, the exact-path threshold, the pivot block and its
    span limit, the segment rule's constants; the expressions _chunk_paths and
    test_prefill_long_sequence_two_segments copy (exact past the threshold, a
    block's span a[16j] - a[16j + 15] up to the limit, block pivots only on exact
    chunks, the segment condition); the op benchmark's copies of the chunk size
    and the threshold; and its pregen gate-scale limit, which keeps every
    pregenerated gate at or above the kernel's floor for precomputed gates
    (kGateFloor)."""
    kernels = _KERNEL_DIR / "xe35_chunk_gated_delta_rule_kernels.hpp"
    api = _KERNEL_DIR / "xe35_chunk_gated_delta_rule.hpp"
    if not kernels.exists() or not api.exists() or not _OP_BENCHMARK.exists():
        pytest.skip(
            f"the kernel sources or the op benchmark are not in this checkout ({_REPO_DIR})"
        )
    text = kernels.read_text() + api.read_text()
    assert _kernel_constant(text, "kChunkSize") == _CHUNK_SIZE
    assert _kernel_constant(text, "kFactoredDecayMax") == _EXACT_DECAY_NATS
    assert _kernel_constant(text, "kPivotBlock") == _BLOCK
    assert _kernel_constant(text, "kBlockSpanMax") == _BLOCK_SPAN_MAX
    assert _kernel_constant(text, "kCpMinSegmentChunks") == _CP_MIN_SEGMENT_CHUNKS
    assert _kernel_constant(text, "kFwdOWgsPerXeCore") == _FWD_O_WGS_PER_XE_CORE
    flat = _without_whitespace(text)
    for what, code in _KERNEL_RULE_CODE:
        assert _without_whitespace(code) in flat, (
            f"the kernel no longer has {what}: {code}"
        )
    bench = _OP_BENCHMARK.read_text()
    for name, value in (
        ("CHUNK", _CHUNK_SIZE),
        ("EXACT_DECAY_NATS", _EXACT_DECAY_NATS),
    ):
        m = re.search(rf"^{name}\s*=\s*([\d.]+)\s*$", bench, re.M)
        assert m and float(m.group(1)) == value, (
            f"benchmark_op_gdn.py {name}: {m and m.group(1)}"
        )
    m = re.search(r"^MAX_PREGEN_GATE_SCALE\s*=\s*([\d.]+)\s*$", bench, re.M)
    assert m, "benchmark_op_gdn.py MAX_PREGEN_GATE_SCALE not found"
    floor = _kernel_constant(text, "kGateFloor")
    assert -float(m.group(1)) >= math.log(floor), (
        f"benchmark_op_gdn.py MAX_PREGEN_GATE_SCALE {m.group(1)}: pregen gates "
        f"reach below kGateFloor = {floor:g}"
    )


@pytest.mark.parametrize(
    "seq_lens, gate_scale",
    SCOPE_PARAMS["test_prefill_head_dim_192_steep_gates"]["seq_lens, gate_scale"],
)
def test_prefill_head_dim_192_steep_gates(seq_lens: list[int], gate_scale: float):
    """Head size 192 (three 64-wide k tiles) on exact chunks with block pivots (5), a
    mix of block pivots and the per-element mask (10), and the factored path (2)."""
    _backend_or_skip()
    torch.manual_seed(14)
    device = torch.device("xpu")
    total = sum(seq_lens)
    scale = 192 ** -0.5
    q, k, v, beta = _inputs(total, device, head_dim=192)
    g = _pregen_g(total, gate_scale, device)
    output, state = _run(q, k, v, g, beta, seq_lens, scale)
    _assert_matches(output, state, *_reference(q, k, v, seq_lens, g, beta, scale))


@pytest.mark.parametrize(
    "gate_scale", SCOPE_PARAMS["test_prefill_head_dim_192_continued_state"]["gate_scale"]
)
def test_prefill_head_dim_192_continued_state(gate_scale: float):
    """test_prefill_continued_state_on_exact_chunks at head size 192: the carried state
    meets Q from the first chunk on."""
    _backend_or_skip()
    torch.manual_seed(15)
    device = torch.device("xpu")
    first, second = 128, 192
    total = first + second
    scale = 192 ** -0.5
    q, k, v, beta = _inputs(total, device, head_dim=192)
    g = _pregen_g(total, gate_scale, device)

    _, state1 = _run(q[:first], k[:first], v[:first], g[:first], beta[:first],
                     [first], scale)
    output2, state2 = _run(q[first:], k[first:], v[first:], g[first:], beta[first:],
                           [second], scale, initial_state=state1)

    ref_output, ref_state = _reference(q, k, v, [total], g, beta, scale)
    _assert_matches(output2, state2, ref_output[first:], ref_state)
