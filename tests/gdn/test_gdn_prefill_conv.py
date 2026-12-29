# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Tests for chunk_gated_delta_rule_with_conv on XPU: the causal conv1d and the
# chunked GDN prefill in one call, checked against the two ops it replaces,
# causal_conv1d_fn then chunk_gated_delta_rule.

from __future__ import annotations

import functools

import pytest
import torch

from .test_gdn_prefill_exact_path import _rel_rmse
from deepklox import _C
from deepklox.gdn_interface import (
    causal_conv1d_fn,
    chunk_gated_delta_rule,
    chunk_gated_delta_rule_with_conv,
)

from ..utils import get_scope_params
from .reference_delta_rule import causal_conv1d_ref, verify_delta_rule_varlen
from .test_gdn_prefill import _assert_launch1_k_norm_path, _known_max_seqlen

pytestmark = pytest.mark.skipif(
    not hasattr(_C, "chunk_gated_delta_rule_with_conv"),
    reason="chunk_gated_delta_rule_with_conv needs a deepklox build with the gdn kernel group",
)

def _skip_unless_xe3p():
    if not torch.xpu.is_available():
        pytest.skip("XPU device not available")
    if not _C.is_xe3p():
        pytest.skip("chunk_gated_delta_rule_with_conv is implemented on Xe3p only")


def _make_problem(lengths, num_k_heads, num_v_heads, head_k_dim, head_v_dim,
                  pool, cache_indices, has_state, seed=0, width=4, row_pad=0,
                  conv_state_dtype=torch.bfloat16):
    """row_pad adds unread elements to each x row, as a wider in_proj does;
    conv_state_dtype float32 is the serving layout that keeps the conv cache in
    fp32, which both ops read rounded to bf16."""
    torch.manual_seed(seed)
    dev = "xpu"
    total = sum(lengths)
    dim = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim
    starts = [0]
    for n in lengths:
        starts.append(starts[-1] + n)
    rows = torch.randn(total, dim + row_pad, dtype=torch.bfloat16, device=dev)
    p = {
        # vLLM's mixed_qkv.transpose(0, 1): channels stride-1.
        "x": rows[:, :dim].transpose(0, 1),
        "weight": torch.randn(dim, width, dtype=torch.bfloat16, device=dev) * 0.3,
        "bias": torch.randn(dim, dtype=torch.bfloat16, device=dev) * 0.1,
        # [pool, dim, W - 1] with channel stride 1, as vLLM allocates it.
        "conv_states": torch.randn(
            pool, width - 1, dim, dtype=conv_state_dtype, device=dev
        ).transpose(1, 2),
        "query_start_loc": torch.tensor(starts, dtype=torch.int32, device=dev),
        # `a` and A_log keep the chunk decay span inside the kernels' range.
        "b": torch.randn(total, num_v_heads, device=dev) * 4.0,
        "a": torch.randn(total, num_v_heads, device=dev) * 0.5,
        "A_log": torch.randn(num_v_heads, device=dev) * 0.2 - 1.5,
        "dt_bias": torch.randn(num_v_heads, device=dev) * 0.2,
        "initial_state": torch.randn(
            len(lengths), num_v_heads, head_v_dim, head_k_dim, device=dev
        ) * 0.1,
        "cache_indices": torch.tensor(cache_indices, dtype=torch.int32, device=dev),
        "has_initial_state": torch.tensor(has_state, dtype=torch.bool, device=dev),
        "heads": (num_k_heads, num_v_heads, head_k_dim, head_v_dim),
    }
    # The kernels read the raw gates in bf16; both paths see the same values.
    p["b"] = p["b"].bfloat16()
    p["a"] = p["a"].bfloat16()
    p["mixed_ba"] = torch.cat([p["b"], p["a"]], dim=1).contiguous()
    return p


def _run_conv(p):
    """causal_conv1d_fn alone: q, k, v and the updated conv states."""
    nk, nv, dk, dv = p["heads"]
    states = p["conv_states"].clone()
    q, k, v = causal_conv1d_fn(
        p["x"], p["weight"], p["bias"], "silu", states, p["cache_indices"],
        p["has_initial_state"], p["query_start_loc"], apply_qkv_split=True,
        num_q_heads=nk, num_k_heads=nk, num_v_heads=nv,
        head_q_dim=dk, head_k_dim=dk, head_v_dim=dv,
    )
    return q, k, v, states


def _run_two_ops(p):
    """causal_conv1d_fn then chunk_gated_delta_rule in its two chunk launches:
    what the fused op replaces, and never the single launch or the recurrent
    kernel the fused op's auto route may run."""
    q, k, v, states = _run_conv(p)
    initial = p["initial_state"].clone()
    initial[~p["has_initial_state"]] = 0
    out, state = chunk_gated_delta_rule(
        q, k, v, g=p["a"].float(), beta=p["b"].float(), initial_state=initial,
        output_final_state=True, cu_seqlens=p["query_start_loc"].long(),
        use_qk_l2norm_in_kernel=True, use_fused_gdn_gating=True,
        A_log=p["A_log"], dt_bias=p["dt_bias"], launch_mode="two",
    )
    return out, state, states


def _run_fused(p, host_offsets=True, **kwargs):
    nk, nv, dk, dv = p["heads"]
    states = p["conv_states"].clone()
    out, state = chunk_gated_delta_rule_with_conv(
        p["x"], p["weight"], p["mixed_ba"], p["A_log"], p["dt_bias"], states,
        p["query_start_loc"], nk, nv, dk, dv, bias=p["bias"],
        cache_indices=p["cache_indices"], has_initial_state=p["has_initial_state"],
        initial_state=p["initial_state"],
        query_start_loc_cpu=p["query_start_loc"].cpu() if host_offsets else None,
        **kwargs,
    )
    return out, state, states


# The separate conv's kernels: the chunk kernels' own, or causal_conv1d_fn's
# where launch_mode="auto" runs the conv then the single launch or the
# recurrent kernel. The in-kernel conv runs inside launch 1 and 2, whose kernel
# names then carry the conv sources as template arguments.
_SEPARATE_CONV_KERNELS = ("ChunkConvQKVTiledKernel", "CausalConv1dFwdKernel")
# Qualified, since every non-conv launch 2 is named with NoConvVSource.
_IN_KERNEL_V_CONV = "detail::ConvVSource<"
# The recurrent part of each route.
_ROUTE_KERNELS = {
    "chunk": "ChunkFwdOKernel",
    "single": "SingleLaunchPrefillKernel",
    "fused": "SingleLaunchConvPrefillKernel",  # the conv inside the single launch
    "recurrent": (
        "RecurrentGdnKernel", "RecurrentGdnMtpChunkKernel", "MtpRowMajorKernel",
    ),
}


def _routes(names):
    """The routes whose recurrent kernel is among ``names``."""
    def ran(kernels):
        kernels = (kernels,) if isinstance(kernels, str) else kernels
        return any(k in n for n in names for k in kernels)
    return {route for route, kernels in _ROUTE_KERNELS.items() if ran(kernels)}


def _separate_conv_ran(names):
    return any(k in n for n in names for k in _SEPARATE_CONV_KERNELS)


def _device_kernel_names(fn):
    """Names of the device kernels ``fn`` launches, from the profiler."""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.XPU]) as prof:
        fn()
        torch.xpu.synchronize()
    names = {e.name for e in prof.events()}
    if not _routes(names):
        pytest.skip("the profiler records no XPU kernel names in this build")
    return names


_BATCH = dict(lengths=[300, 700, 64, 1, 129], nk=16, nv=32, pool=8,
              slots=[5, 0, 7, 2, 3], has_state=[True, False, True, True, False])


def _ragged_lengths(batch):
    """Lengths 1..150 with every seventh sequence empty; sequence 0 has 1 token."""
    return [0 if b % 7 == 3 else 1 + (b * 37) % 150 for b in range(batch)]


# 33 sequences: past two 16-lane rounds of the conv's per-tile sequence lookup,
# with owners in a round's last lane and behind empty sequences. 53 chunks x 16
# k-heads puts the conv inside the kernels. Slots 7b + 3 mod 40 are a
# permutation into a larger pool; every fourth sequence starts cold.
_RAGGED_33 = dict(lengths=_ragged_lengths(33), nk=16, nv=32, pool=40,
                  slots=[(7 * b + 3) % 40 for b in range(33)],
                  has_state=[b % 4 != 2 for b in range(33)])

# Each case's keyword arguments for _make_problem. Whether a supported size runs
# the conv in the kernels depends on the device's Xe-core count; the cases under
# _FALLS_BACK, _IN_KERNEL and _HOST_CUTS keep their placement from 19 to 45
# Xe-cores. _HOST_CUTS fall back only when the host offsets are given: without
# them the padded total is a bound and the longest length unknown.
_CASES = {
    "batch": _BATCH,
    "width_2": dict(_BATCH, width=2),
    "width_3": dict(_BATCH, width=3),
    "kv_ratio_4": dict(lengths=[2048] * 4, nk=16, nv=64, pool=5, slots=[1, 3, 4, 2],
                       has_state=[True, False, True, True]),
    "short": dict(lengths=[100], nk=16, nv=32, pool=2, slots=[1], has_state=[True]),
    "tiny_batch": dict(lengths=[3, 1, 64], nk=16, nv=32, pool=4, slots=[2, 0, 3],
                       has_state=[False, True, True]),
    # A float32 conv-state pool: both ops round its history to bf16 and write
    # the inputs back exactly, so the pools still match bit for bit.
    "f32_conv_state": dict(_BATCH, conv_state_dtype=torch.float32),
    "ragged_batch_33": _RAGGED_33,
    # Up to 3 tokens: with host offsets launch_mode="auto" takes the recurrent
    # kernel, which must start the cold sequence from zeros.
    "tiny_recurrent": dict(lengths=[3, 1, 2], nk=16, nv=32, pool=4, slots=[1, 3, 0],
                           has_state=[False, True, True]),
    # Few sequence x k_head pairs, but enough v_head chains to stay in-kernel.
    "few_pairs_many_chains": dict(lengths=[2048] * 3, nk=8, nv=32, pool=4, slots=[3, 1, 2],
                                  has_state=[True, False, True]),
    # Supported, but slower in-kernel, so they run the separate conv.
    "few_chunk_items": dict(lengths=[256, 256], nk=16, nv=32, pool=3, slots=[2, 1],
                            has_state=[True, False]),
    "half_chunk_batch": dict(lengths=[32] * 64, nk=16, nv=32, pool=65,
                             slots=[(7 * b + 1) % 65 for b in range(64)],
                             has_state=[b % 3 != 1 for b in range(64)]),
    # A quarter of the rows are padding: in-kernel, also when the bound is used.
    "quarter_chunk_batch": dict(lengths=[48] * 64, nk=16, nv=32, pool=65,
                                slots=[(11 * b + 2) % 65 for b in range(64)],
                                has_state=[b % 3 != 0 for b in range(64)]),
    "few_head_pairs": dict(lengths=[8192], nk=4, nv=8, pool=2, slots=[1], has_state=[True]),
    # Every sequence one conv tile (8 tokens) long: the separate conv runs its
    # tiles interleaved.
    "one_tile_sequences": dict(lengths=[8] * 5, nk=16, nv=32, pool=6, slots=[4, 0, 5, 2, 1],
                               has_state=[True, False, True, True, False]),
    "skewed": dict(lengths=[15360] + [256] * 16, nk=4, nv=12, pool=17,
                   slots=list(range(16, -1, -1)), has_state=[b % 2 == 0 for b in range(17)]),
    "skewed_many_chains": dict(lengths=[4096] + [64] * 4, nk=8, nv=64, pool=6,
                               slots=[5, 3, 1, 2, 4], has_state=[True, False, True, True, False]),
    # Short sequences in whole chunks over 16 K heads (fp32 state: the conv kernel
    # then the single launch), and short ones over 8: with host offsets "auto"
    # runs the conv inside the single launch at 8.
    "whole_chunk_batch": dict(lengths=[64] * 32, nk=16, nv=32, pool=33,
                              slots=[(5 * b + 1) % 33 for b in range(32)],
                              has_state=[b % 3 != 1 for b in range(32)]),
    "k8_short_batch": dict(lengths=[100, 37, 128, 64, 90, 1, 128, 77] * 2, nk=8, nv=16,
                           pool=17, slots=[(3 * b + 2) % 17 for b in range(16)],
                           has_state=[b % 4 != 3 for b in range(16)]),
    # Unsupported by the in-kernel conv: width above 4, head_k_dim above 128, and
    # an x row pitch that is not a multiple of 64 B (8200 bf16 = 16400 B).
    "width_6": dict(_BATCH, width=6),
    "head_k_dim_192": dict(lengths=[1024, 300], nk=16, nv=32, dk=192, pool=2,
                           slots=[1, 0], has_state=[True, False]),
    "row_pitch_16b": dict(_BATCH, row_pad=8),
}
_UNSUPPORTED = ("width_6", "head_k_dim_192", "row_pitch_16b")
_FALLS_BACK = ("few_chunk_items", "few_head_pairs", "one_tile_sequences")
_IN_KERNEL = ("kv_ratio_4", "ragged_batch_33", "few_pairs_many_chains", "skewed_many_chains",
              "quarter_chunk_batch")
_HOST_CUTS = ("skewed", "half_chunk_batch")
_FUSED = ("k8_short_batch",)  # with host offsets


def _case(name, seed=0, **overrides):
    c = dict(_CASES[name], **overrides)
    return _make_problem(
        c.pop("lengths"), c.pop("nk"), c.pop("nv"), c.pop("dk", 128), c.pop("dv", 128),
        c.pop("pool"), c.pop("slots"), c.pop("has_state"), seed=seed, **c,
    )


@pytest.mark.parametrize("host_offsets", [True, False])
@pytest.mark.parametrize("case", list(_CASES))
@pytest.mark.parametrize("conv_placement", ["chunk_kernels", "separate_kernel"])
def test_with_conv_runs_the_conv_where_expected(case, conv_placement, host_offsets):
    """The conv runs exactly once, in the kernels or as its own kernel, and
    falls back wherever the in-kernel conv cannot run or would be slower.
    "separate_kernel" always keeps the chunk kernels."""
    _skip_unless_xe3p()
    p = _case(case)
    names = _device_kernel_names(
        lambda: _run_fused(p, host_offsets=host_offsets, conv_placement=conv_placement)
    )
    separate = _separate_conv_ran(names)
    routes = _routes(names)
    in_kernel = any(_IN_KERNEL_V_CONV in n for n in names) or routes == {"fused"}
    assert separate != in_kernel and len(routes) == 1, sorted(names)
    if conv_placement == "separate_kernel":
        assert routes == {"chunk"}, sorted(names)
    if case in _FUSED and host_offsets and conv_placement == "chunk_kernels":
        assert routes == {"fused"}, sorted(names)
    elif (conv_placement == "separate_kernel" or case in _UNSUPPORTED + _FALLS_BACK
            or (case in _HOST_CUTS and host_offsets) or routes not in ({"chunk"}, {"fused"})):
        assert separate, sorted(names)
    elif case in _IN_KERNEL + _HOST_CUTS:
        assert in_kernel, sorted(names)


# Each route of launch_mode="auto" with conv_placement="chunk_kernels", and a
# problem it takes on CRI. One sequence of 2048 tokens at 16 K heads has too
# few units for the single launch, and batch's 700-token sequence is too long
# for its mean. Without host offsets a batch's longest sequence is unknown, and
# such a batch keeps the chunk kernels; ragged_batch_33's empty sequences also
# leave the longest unknown.
_AUTO_ROUTES = [
    ("tiny_recurrent", True, "recurrent"),
    ("one_tiny_cold", True, "recurrent"),
    ("tiny_recurrent", False, "chunk"),
    ("batch", True, "chunk"),
    ("batch", False, "chunk"),
    ("ragged_batch_33", True, "chunk"),
    ("long_sequence", True, "chunk"),
    ("kv_ratio_4", True, "chunk"),
    ("ratio_4_short", True, "single"),
    ("ratio_8_tiny", True, "single"),
    ("ratio_8_many_units", True, "single"),
    ("ratio_8_many_units", False, "chunk"),
    ("ratio_8_many_units_shorter", True, "chunk"),
    ("ratio_8_many_units_longer", True, "chunk"),
    ("ratio_8_many_units_short", True, "chunk"),
    ("ratio_8_many_units_one_longer", True, "chunk"),
    ("ratio_4_many_units", True, "chunk"),
    ("ratio_4_many_units_short", True, "chunk"),
    ("ratio_4_many_units_slow_chunks", True, "single"),
    ("ratio_3_tiny", True, "recurrent"),
    ("ratio_3_short", True, "single"),
    ("ratio_3_many_units_long_bf16_state", True, "chunk"),
    ("ratio_3_many_units_long", True, "chunk"),
    ("ratio_3_many_units_one_chunk_bf16_state", True, "chunk"),
    ("ratio_3_k8_mid_units_short_bf16_state", True, "chunk"),
    ("ratio_3_k8_mid_units_one_chunk_bf16_state", True, "single"),
    ("ratio_3_few_long", True, "chunk"),
    ("ratio_3_mid_band", True, "chunk"),
    ("ratio_3_mid_band_bf16_state", True, "chunk"),
    ("ratio_3_mid_band_below", True, "single"),
    ("ratio_3_mid_band_few_units", True, "single"),
    ("ratio_3_mid_band_long", True, "single"),
    ("ratio_8_mid_band_short_mean", True, "single"),
    ("ratio_8_mid_band_corner", True, "chunk"),
    ("ratio_4_b64_s64", True, "chunk"),
    ("ratio_8_b64_s64", True, "chunk"),
    ("ratio_3_whole_chunks", True, "chunk"),
    ("ratio_2_few_long", True, "single"),
    ("ratio_2_few_long_bf16_state", True, "chunk"),
    # The fused kernel's edges; where it is not taken, Hk16 takes the single
    # launch and Hk8 / Hk4 the chunk kernels.
    ("fused_k16_two_chunks", True, "single"),
    ("fused_k16_two_chunks_bf16_state", True, "single"),
    ("fused_k16_two_chunks_fill_out", True, "single"),
    ("fused_k16_three_chunks", True, "single"),
    ("fused_k16_one_chunk", True, "single"),
    ("fused_k16_one_chunk_bf16_state", True, "fused"),
    ("fused_k16_one_chunk_fill_out", True, "single"),
    ("fused_k16_one_chunk_fill_out_bf16_state", True, "single"),
    ("fused_k16_few_units", True, "single"),
    ("fused_k16_few_units_bf16_state", True, "single"),
    ("fused_k8_fill", True, "fused"),
    ("fused_k8_fill_bf16_state", True, "fused"),
    ("fused_k8_fill_out", True, "chunk"),
    ("fused_k8_fill_out_bf16_state", True, "chunk"),
    ("fused_k8_few_units_low_fill", True, "fused"),
    ("fused_k8_few_units_low_fill_bf16_state", True, "fused"),
    ("fused_k8_three_chunks", True, "chunk"),
    ("fused_k8_three_chunks_bf16_state", True, "chunk"),
    ("fused_k4_fill", True, "fused"),
    ("fused_k4_fill_bf16_state", True, "fused"),
    ("fused_k4_fill_out", True, "chunk"),
    ("fused_k4_fill_out_bf16_state", True, "chunk"),
    ("fused_k4_few_units_low_fill", True, "fused"),
    ("fused_k4_few_units_low_fill_bf16_state", True, "fused"),
    ("fused_k4_three_chunks", True, "chunk"),
    ("fused_k4_three_chunks_bf16_state", True, "chunk"),
]

# Problems only the route test uses: (lengths, nk, nv, pool, slots, has_state),
# with a float32 state unless the name ends in _bf16_state.
# At V/K ratios 4 and 8 short sequences take the single launch, tiny ones
# included: the recurrent route stays at ratios 2 and 3. Few units (N x Hk <=
# 16) of long sequences keep the chunk kernels, and a bf16 state at ratio 2
# keeps them for up to 32 units of 4096 tokens or more. At ratios 4 and 8, 256
# units or more keep them from a mean of 384 tokens on. Above ratio 2, units x
# mean of 16384 or more keep them for means below 2048 tokens and from 64
# tokens (ratio 3, 64 units or more) or 40 tokens (ratios 4 and 8). Neither
# bound applies to sequences of 577 to 640 tokens (by the mean, and by the
# longest where the host offsets show it). With a bf16 state at ratio 3, means
# of at most one chunk keep them from 256 units on, of two chunks from 512,
# and so on, and means of at most 32 tokens keep them from 33 to 127 units.
_ROUTE_PROBLEMS = {
    "long_sequence": ([2048], 16, 32, 2, [1], [False]),
    # One sequence: the recurrent kernel runs without sequence starts.
    "one_tiny_cold": ([3], 16, 32, 2, [1], [False]),
    "ratio_4_short": ([100, 60], 16, 64, 3, [2, 0], [True, False]),
    "ratio_8_tiny": ([3], 16, 128, 2, [1], [True]),
    "ratio_8_many_units": ([640] * 16, 16, 128, 16, list(range(16)), [True] * 16),
    "ratio_8_many_units_shorter": ([576] * 16, 16, 128, 16, list(range(16)), [True] * 16),
    "ratio_8_many_units_longer": ([704] * 16, 16, 128, 16, list(range(16)), [True] * 16),
    "ratio_8_many_units_short": ([320] * 16, 16, 128, 16, list(range(16)), [True] * 16),
    # Mean 616 tokens (10 chunks), but the longest is 11 chunks.
    "ratio_8_many_units_one_longer": (
        [704] + [610] * 15,
        16,
        128,
        16,
        list(range(16)),
        [True] * 16,
    ),
    "ratio_4_many_units": ([384] * 16, 16, 64, 16, list(range(16)), [True] * 16),
    "ratio_4_many_units_short": ([320] * 16, 16, 64, 16, list(range(16)), [True] * 16),
    "ratio_4_many_units_slow_chunks": ([640] * 16, 16, 64, 16, list(range(16)), [True] * 16),
    "ratio_3_many_units_long": ([1024] * 16, 16, 48, 16, list(range(16)), [True] * 16),
    "ratio_3_many_units_one_chunk": ([64] * 16, 16, 48, 16, list(range(16)), [True] * 16),
    "ratio_3_tiny": ([3, 1, 2], 16, 48, 3, [2, 0, 1], [True, False, True]),
    "ratio_3_short": ([100, 60], 16, 48, 3, [2, 0], [True, False]),
    "ratio_3_k8_mid_units_short": ([16] * 8, 8, 24, 8, list(range(8)), [True] * 8),
    "ratio_3_k8_mid_units_one_chunk": ([64] * 8, 8, 24, 8, list(range(8)), [True] * 8),
    "ratio_3_few_long": ([512], 16, 48, 2, [1], [True]),
    # 64 units x 256 tokens: the mid band's corner; 255 tokens fall short of it.
    "ratio_3_mid_band": ([256] * 4, 16, 48, 4, list(range(4)), [True] * 4),
    "ratio_3_mid_band_below": ([255] * 4, 16, 48, 4, list(range(4)), [True] * 4),
    "ratio_3_mid_band_few_units": ([512] * 2, 16, 48, 2, [0, 1], [True] * 2),
    "ratio_3_mid_band_long": ([2048] * 4, 16, 48, 4, list(range(4)), [True] * 4),
    # The mid band starts at a mean of 40 tokens: 432 units x 39 stay in the
    # single launch, 416 units x 40 (its corner) and B64 x S64 leave it.
    "ratio_8_mid_band_short_mean": ([39] * 27, 16, 128, 27, list(range(27)), [True] * 27),
    "ratio_8_mid_band_corner": ([40] * 26, 16, 128, 26, list(range(26)), [True] * 26),
    "ratio_4_b64_s64": ([64] * 64, 16, 64, 64, list(range(64)), [True] * 64),
    "ratio_8_b64_s64": ([64] * 64, 16, 128, 64, list(range(64)), [True] * 64),
    "ratio_3_whole_chunks": ([128] * 32, 16, 48, 32, list(range(32)), [True] * 32),
    "ratio_2_few_long": ([4096, 4096], 16, 32, 2, [1, 0], [True, True]),
}


def _fused_edge(lengths, nk):
    batch = len(lengths)
    return (lengths, nk, 2 * nk, batch, [(5 * b + 1) % batch for b in range(batch)],
            [b % 3 != 1 for b in range(batch)])


# Each side of every kFusedConvCells bound (fp32 / bf16 state): at 16 K heads
# 64 units, 2 chunks (fp32) or 1 (bf16) and a 90% fill; at 8 and 4 K heads 2
# chunks, and a 50% fill from 256 units on. Lengths fill 461 of 512 rows (90.04%)
# or 4097 of 8192 (50.01%) just inside, one row fewer outside.
_FUSED_EDGES = {
    "fused_k16_two_chunks": _fused_edge([128, 128, 128, 77], 16),
    "fused_k16_two_chunks_fill_out": _fused_edge([128, 128, 128, 76], 16),
    "fused_k16_three_chunks": _fused_edge([129, 128, 128, 128], 16),
    "fused_k16_one_chunk": _fused_edge([64, 64, 64, 39], 16),
    "fused_k16_one_chunk_fill_out": _fused_edge([64, 64, 64, 38], 16),
    "fused_k16_few_units": _fused_edge([64] * 3, 16),
    "fused_k8_fill": _fused_edge([65] + [64] * 31, 8),
    "fused_k8_fill_out": _fused_edge([65] + [63] * 31, 8),
    "fused_k8_few_units_low_fill": _fused_edge([65] + [63] * 30, 8),
    "fused_k8_three_chunks": _fused_edge([129] + [64] * 31, 8),
    "fused_k4_fill": _fused_edge([65] + [64] * 63, 4),
    "fused_k4_fill_out": _fused_edge([65] + [63] * 63, 4),
    "fused_k4_few_units_low_fill": _fused_edge([65] + [63] * 62, 4),
    "fused_k4_three_chunks": _fused_edge([129] + [64] * 63, 4),
}
_ROUTE_PROBLEMS.update(_FUSED_EDGES)
_BF16_STATE_SUFFIX = "_bf16_state"
# Route problems too small for the in-kernel conv: their chunk route runs the
# conv as its own kernel.
_CHUNK_ROUTE_SEPARATE_CONV = ("ratio_3_k8_mid_units_short", "tiny_recurrent")
# Too few work-groups once the host offsets give the exact padded total.
_CHUNK_ROUTE_SEPARATE_CONV_HOST = ("long_sequence", "ratio_3_few_long")


def _route_problem(case):
    name = case.removesuffix(_BF16_STATE_SUFFIX)
    if name in _ROUTE_PROBLEMS:
        lengths, nk, nv, pool, slots, has_state = _ROUTE_PROBLEMS[name]
        p = _make_problem(lengths, nk, nv, 128, 128, pool, slots, has_state)
    else:
        p = _case(name)
    if case != name:
        p["initial_state"] = p["initial_state"].bfloat16()
    return p


@pytest.mark.parametrize("case,host_offsets,route", _AUTO_ROUTES)
def test_with_conv_auto_picks_the_route(case, host_offsets, route):
    """launch_mode="auto" picks the recurrent kernel, the single launch or the
    chunk kernels by shape and state dtype, before the conv runs, and every
    route matches the separate conv then the two-launch prefill."""
    _skip_unless_xe3p()
    name = case.removesuffix(_BF16_STATE_SUFFIX)
    p = _route_problem(case)
    names = _device_kernel_names(lambda: _run_fused(p, host_offsets=host_offsets))
    assert _routes(names) == {route}, sorted(names)
    if route == "single":
        # has_initial_state is passed: the single launch's InitFlags instance
        # (its last template argument) runs.
        single = [n for n in names if _ROUTE_KERNELS["single"] in n]
        assert all(n.rstrip().endswith(", true>") for n in single), single
    separate_conv = (route not in ("chunk", "fused") or name in _CHUNK_ROUTE_SEPARATE_CONV
                     or (host_offsets and name in _CHUNK_ROUTE_SEPARATE_CONV_HOST))
    assert _separate_conv_ran(names) == separate_conv, sorted(names)

    ref_out, ref_state, ref_conv = _run_two_ops(p)
    out, state, conv = _run_fused(p, host_offsets=host_offsets)
    torch.xpu.synchronize()
    assert torch.equal(conv, ref_conv)
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(state, ref_state, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("launch_mode", ["auto", "two"])
def test_with_conv_single_sequence_ignores_a_short_host_copy(launch_mode):
    """One sequence spans all tokens whatever its host copy holds, so the
    chunk-padded workspace is sized from the token count."""
    _skip_unless_xe3p()
    p = _make_problem([4096], 16, 48, 128, 128, 1, [0], [False])
    nk, nv, dk, dv = p["heads"]

    def run(host_copy):
        states = p["conv_states"].clone()
        out, state = chunk_gated_delta_rule_with_conv(
            p["x"], p["weight"], p["mixed_ba"], p["A_log"], p["dt_bias"], states,
            p["query_start_loc"], nk, nv, dk, dv, bias=p["bias"],
            cache_indices=p["cache_indices"],
            has_initial_state=p["has_initial_state"],
            initial_state=p["initial_state"],
            query_start_loc_cpu=torch.tensor(host_copy, dtype=torch.int64),
            launch_mode=launch_mode,
        )
        torch.xpu.synchronize()
        return out, state

    ref_out, ref_state = run([0, 4096])
    out, state = run([0, 5])
    assert torch.equal(out, ref_out)
    assert torch.equal(state, ref_state)


@pytest.mark.parametrize("lengths, host_offsets", [
    ([3], False),
    ([3, 1, 2], True),
    ([3, 1, 2], False),
    ([3, 0, 2], True),
])
def test_with_conv_tiny_route_needs_a_known_longest_sequence(lengths, host_offsets):
    """The recurrent route runs only where the longest sequence is known
    (_known_max_seqlen), and every route matches the separate conv then the
    two-launch prefill."""
    _skip_unless_xe3p()
    n = len(lengths)
    p = _make_problem(lengths, 16, 48, 128, 128, n, list(range(n)),
                      [b % 2 == 0 for b in range(n)])
    names = _device_kernel_names(lambda: _run_fused(p, host_offsets=host_offsets))
    known = _known_max_seqlen(lengths, host_offsets) is not None
    assert ("recurrent" in _routes(names)) == known, sorted(names)
    ref_out, ref_state, ref_conv = _run_two_ops(p)
    out, state, conv = _run_fused(p, host_offsets=host_offsets)
    torch.xpu.synchronize()
    assert torch.equal(conv, ref_conv)
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(state, ref_state, atol=1e-2, rtol=1e-2)


def _run_fused_or_skip(p, launch_mode, conv_placement, case, **kwargs):
    """_run_fused, skipping launch_mode="two" where it cannot run: the
    separate placement, _UNSUPPORTED cases, and the device-dependent
    fall-back rules of the in-kernel conv."""
    if launch_mode == "two":
        if conv_placement != "chunk_kernels" or case in _UNSUPPORTED:
            pytest.skip("launch_mode='two' needs the in-kernel conv")
        try:
            return _run_fused(p, conv_placement=conv_placement, launch_mode="two", **kwargs)
        except RuntimeError as e:
            if "cannot run this problem in two launches" not in str(e):
                raise
            pytest.skip("the in-kernel conv falls back on this device")
    return _run_fused(p, conv_placement=conv_placement, **kwargs)


@pytest.mark.parametrize("launch_mode", ["auto", "two"])
@pytest.mark.parametrize("host_offsets", [True, False])
@pytest.mark.parametrize("case", list(_CASES))
@pytest.mark.parametrize("conv_placement", ["chunk_kernels", "separate_kernel"])
def test_with_conv_matches_conv_then_prefill(case, conv_placement, host_offsets, launch_mode):
    """Without host offsets the grid is a bound, with empty trailing chunks.
    launch_mode="two" keeps the in-kernel conv where "auto" routes around it."""
    _skip_unless_xe3p()
    p = _case(case)

    ref_out, ref_state, ref_conv = _run_two_ops(p)
    out, state, conv = _run_fused_or_skip(
        p, launch_mode, conv_placement, case, host_offsets=host_offsets
    )
    torch.xpu.synchronize()

    # round_v keeps q/k/v and the conv state bit-identical; only launch 1's
    # norm summation order may differ from the separate path's.
    assert torch.equal(conv, ref_conv)
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(state, ref_state, atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(
    not hasattr(torch.xpu, "XPUGraph"), reason="torch.xpu graph capture unavailable"
)
@pytest.mark.parametrize("host_offsets", [True, False])
@pytest.mark.parametrize("case,conv_placement,launch_mode", [
    ("kv_ratio_4", "chunk_kernels", "auto"),
    ("kv_ratio_4", "chunk_kernels", "two"),
    ("kv_ratio_4", "chunk_kernels", "single"),
    ("skewed", "chunk_kernels", "auto"),
    ("whole_chunk_batch", "chunk_kernels", "auto"),
    ("k8_short_batch", "chunk_kernels", "auto"),
    ("batch", "separate_kernel", "auto"),
])
def test_with_conv_graph_replay_matches_eager(case, conv_placement, launch_mode, host_offsets,
                                              monkeypatch):
    """The op captures in an XPU graph in both placements and both forced
    launch modes (skewed runs the separate conv only with host offsets,
    k8_short_batch the conv inside the single launch). After x, mixed_ba and
    the initial state are rewritten in place, a replay matches an eager run bit
    for bit."""
    _skip_unless_xe3p()
    # The validate switch reads the offsets back, which capture rejects.
    monkeypatch.delenv("DEEPKLOX_GDN_VALIDATE", raising=False)
    p = _case(case)
    nk, nv, dk, dv = p["heads"]
    offsets_cpu = p["query_start_loc"].cpu() if host_offsets else None

    def run(conv_states):
        return chunk_gated_delta_rule_with_conv(
            p["x"], p["weight"], p["mixed_ba"], p["A_log"], p["dt_bias"], conv_states,
            p["query_start_loc"], nk, nv, dk, dv, bias=p["bias"],
            cache_indices=p["cache_indices"], has_initial_state=p["has_initial_state"],
            initial_state=p["initial_state"], query_start_loc_cpu=offsets_cpu,
            conv_placement=conv_placement, launch_mode=launch_mode,
        )

    side = torch.xpu.Stream()
    side.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(side):
        run(p["conv_states"].clone())
    torch.xpu.current_stream().wait_stream(side)
    graph_states = p["conv_states"].clone()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph, stream=side):
        actual = run(graph_states)

    def replay_matches_eager():
        graph_states.copy_(p["conv_states"])
        graph.replay()
        torch.xpu.synchronize()
        eager_states = p["conv_states"].clone()
        expected = run(eager_states)
        torch.xpu.synchronize()
        for got, ref in zip(actual, expected):
            torch.testing.assert_close(got, ref, atol=0.0, rtol=0.0)
        torch.testing.assert_close(graph_states, eager_states, atol=0.0, rtol=0.0)

    replay_matches_eager()
    p["x"].copy_(torch.randn_like(p["x"]))
    p["mixed_ba"].copy_(torch.randn_like(p["mixed_ba"]))
    p["initial_state"].mul_(-0.5)
    replay_matches_eager()


# The problems whose launch_mode="auto" route runs another kernel for a bf16
# state than for an fp32 one: the recurrent route's chunk form, 2 to 8 tokens.
_BF16_STATE_OWN_KERNEL = ("tiny_recurrent", "one_tile_sequences")


# A bf16 state takes head_k_dim up to 128.
@pytest.mark.parametrize("launch_mode", ["auto", "two"])
@pytest.mark.parametrize("case", [name for name in _CASES if name != "head_k_dim_192"])
@pytest.mark.parametrize("conv_placement", ["chunk_kernels", "separate_kernel"])
def test_with_conv_bf16_state_matches_fp32_state(case, conv_placement, launch_mode):
    """A bf16 recurrent state through the fused op equals the same values held as
    fp32: the kernels keep the state in fp32 registers and round it once, at the
    final store. The output and the conv state are the fp32 run's, and the
    allocated final state is bf16 and is the fp32 run's rounded to bf16. The fp32
    run shares no code with the bf16 state loads and stores, so a fault in them
    cannot cancel out of the comparison. In _BF16_STATE_OWN_KERNEL the two runs
    take different kernels, and the state may differ by one bf16 ulp."""
    _skip_unless_xe3p()
    p = _case(case)
    initial = p["initial_state"].bfloat16()
    p["initial_state"] = initial.float()
    ref_out, ref_state, ref_conv = _run_fused_or_skip(p, launch_mode, conv_placement, case)
    p["initial_state"] = initial
    out, state, conv = _run_fused_or_skip(p, launch_mode, conv_placement, case)
    torch.xpu.synchronize()

    assert ref_state.dtype is torch.float32 and state.dtype is torch.bfloat16
    assert torch.equal(conv, ref_conv)
    half_ulp = dict(rtol=2 ** -8, atol=1e-6)
    own_kernel = (launch_mode == "auto" and conv_placement == "chunk_kernels"
                  and case in _BF16_STATE_OWN_KERNEL)
    out_tol = half_ulp
    if own_kernel:
        # Two kernels: one bf16 ulp of the output's scale.
        out_tol = dict(rtol=2 ** -7, atol=2 ** -7 * ref_out.float().abs().max().item())
    torch.testing.assert_close(out.float(), ref_out.float(), **out_tol)
    state_tol = half_ulp
    if own_kernel:
        state_tol = dict(rtol=2 ** -7, atol=2 ** -7 * ref_state.float().abs().max().item())
    torch.testing.assert_close(state.float(), ref_state.to(torch.bfloat16).float(), **state_tol)


# launch1_k_norms_from_gemm takes K's row norms from the K.K^T diagonal once the
# padded rows average two chunks per sequence and the (chunk, k_head) items of
# the real tokens' fewest chunks fill one round of launch 1's groups. The
# in-kernel conv publishes K's norms itself, so only the separate conv reaches
# that rule. Without host offsets the rows are the op's bound, total + batch *
# (chunk - 1) rounded down to a chunk: on CRI, 64 one-chunk sequences stay under
# two chunks each and gather, while 4 x 1024 tokens (64 chunks, 1024 items, one
# v_head split) take them from the GEMM.
_K_NORM_CASES = {
    "one_chunk_sequences": dict(lengths=[64] * 64, nk=16, nv=32, pool=64,
                                slots=list(range(64)),
                                has_state=[b % 2 == 0 for b in range(64)]),
    "full_grid": dict(lengths=[1024] * 4, nk=16, nv=32, pool=4, slots=[3, 2, 1, 0],
                      has_state=[True, False, True, True]),
}
# The path launch 1 takes on CRI for each case.
_K_NORM_FROM_GEMM_ON_CRI = {"one_chunk_sequences": False, "full_grid": True}


@torch.inference_mode()
def _reference_recurrence(p, q, k, v):
    """The gated delta rule token by token in fp32 on the CPU
    (verify_delta_rule_varlen), from the conv's q, k, v, the raw gates and the
    initial state: the outputs and final states, on q's device."""
    dk = p["heads"][2]
    start = p["initial_state"].clone()
    start[~p["has_initial_state"]] = 0
    starts = p["query_start_loc"].tolist()
    lens = [end - begin for begin, end in zip(starts, starts[1:])]
    out, final, _ = verify_delta_rule_varlen(
        q, k, v, p["a"], p["b"], p["A_log"], p["dt_bias"], lens, dk**-0.5, start=start
    )
    return out.to(q.device), final.to(q.device)


_BF16_U = 2.0**-8  # bf16's unit roundoff: 8 significand bits, round to nearest


def _host_ref_tol(ref):
    """assert_close bounds for the op's output or final state against the host
    reference: |got - ref| <= 2u |ref| + u max|ref|. One bf16 ulp of the element
    covers the output's bf16 store and the state's bf16 update terms; one
    rounding at the tensor's largest value covers the chunk form's bf16 GEMM
    operands (S, A^-1, O2, delta, U), which err at the scale of their summands
    rather than of each element."""
    return dict(atol=_BF16_U * ref.abs().max().item(), rtol=2 * _BF16_U)


def _host_conv(p):
    """The op's conv on the host, independent of the DeepKLOX kernels: fp32 from
    the bf16 inputs (a float pool's history read rounded to bf16, as the op
    reads it), SiLU, then q, k, v rounded to bf16, the op's output dtype. Also
    the conv-state pool after the op: each sequence's slot holds its last W - 1
    inputs (a float pool's old taps exactly), other slots stay as they were.
    Returns q, k, v and the pool on p's device."""
    nk, nv, dk, dv = p["heads"]
    x = p["x"].t().float().cpu()
    weight, bias = p["weight"].float().cpu(), p["bias"].float().cpu()
    taps = weight.size(1) - 1
    pool = p["conv_states"].to("cpu", copy=True)
    starts = p["query_start_loc"].tolist()
    slots = p["cache_indices"].tolist()
    has_state = p["has_initial_state"].tolist()
    ys = []
    for b, (begin, end) in enumerate(zip(starts, starts[1:])):
        seq = x[begin:end]
        old = (
            pool[slots[b]].t().float() if has_state[b] else torch.zeros(taps, x.size(1))
        )
        y, _ = causal_conv1d_ref(seq, old.bfloat16().float(), weight, bias, silu=True)
        ys.append(y)
        if end > begin:  # an empty sequence leaves its slot as it was
            pool[slots[b]] = torch.cat([old, seq])[-taps:].t().to(pool.dtype)
    y = torch.cat(ys).bfloat16()
    q, k, v = y.split([nk * dk, nk * dk, nv * dv], dim=1)
    dev = p["x"].device
    return (
        q.reshape(-1, nk, dk).to(dev),
        k.reshape(-1, nk, dk).to(dev),
        v.reshape(-1, nv, dv).to(dev),
        pool.to(dev),
    )


@functools.lru_cache(maxsize=None)
def _k_norm_problem(case):
    c = dict(_K_NORM_CASES[case])
    p = _make_problem(c.pop("lengths"), c.pop("nk"), c.pop("nv"), 128, 128,
                      c.pop("pool"), c.pop("slots"), c.pop("has_state"))
    q, k, v, conv = _host_conv(p)
    ref_out, ref_state = _reference_recurrence(p, q, k, v)
    return p, conv, ref_out, ref_state


# CI keeps the GEMM side; the gather side has a slow host reference.
@pytest.mark.parametrize(
    "case", get_scope_params({"default": list(_K_NORM_CASES)}, {"default": ["full_grid"]}))
@pytest.mark.parametrize("conv_placement", ["chunk_kernels", "separate_kernel"])
def test_with_conv_k_norms_either_side_of_gemm_rule(case, conv_placement):
    """Each way of taking K's norms matches a host-side recurrence within
    tolerance; the separate conv also takes the launch-1 path the rule picks."""
    _skip_unless_xe3p()
    p, ref_conv, ref_out, ref_state = _k_norm_problem(case)

    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.XPU]) as prof:
        out, state, conv = _run_fused(p, host_offsets=False, conv_placement=conv_placement)
        torch.xpu.synchronize()

    assert torch.equal(conv, ref_conv)
    torch.testing.assert_close(out.float(), ref_out, **_host_ref_tol(ref_out))
    torch.testing.assert_close(state.float(), ref_state, **_host_ref_tol(ref_state))

    if conv_placement == "separate_kernel":
        _assert_launch1_k_norm_path({e.name for e in prof.events()},
                                    _K_NORM_FROM_GEMM_ON_CRI[case])


@functools.lru_cache(maxsize=None)
def _host_problem(case):
    """A _CASES problem with its host reference (_host_conv, then the fp32 token
    recurrence): the conv-state pool, the outputs and the final states."""
    p = _case(case)
    q, k, v, conv = _host_conv(p)
    ref_out, ref_state = _reference_recurrence(p, q, k, v)
    return p, conv, ref_out, ref_state


# CI keeps the op's bound grid (no host offsets), which adds empty trailing chunks.
_HOST_OFFSETS = get_scope_params({"default": [True, False]}, {"default": [False]})
# CI runs a cold short sequence, a float32 pool and a width the in-kernel conv
# does not support; full runs every case.
_HOST_REF_CASES = get_scope_params(
    {"default": list(_CASES)},
    {"default": ["tiny_batch", "f32_conv_state", "width_6"]},
)


@pytest.mark.parametrize("host_offsets", _HOST_OFFSETS)
@pytest.mark.parametrize("case", _HOST_REF_CASES)
@pytest.mark.parametrize("conv_placement", ["chunk_kernels", "separate_kernel"])
def test_with_conv_matches_host_reference(case, conv_placement, host_offsets):
    """The fused op's output and final state against the host conv and the fp32
    token recurrence, with no DeepKLOX kernel on the reference side."""
    _skip_unless_xe3p()
    p, _, ref_out, ref_state = _host_problem(case)
    out, state, _ = _run_fused(
        p, host_offsets=host_offsets, conv_placement=conv_placement
    )
    torch.xpu.synchronize()

    torch.testing.assert_close(out.float(), ref_out, **_host_ref_tol(ref_out))
    torch.testing.assert_close(state.float(), ref_state, **_host_ref_tol(ref_state))


@pytest.mark.parametrize("host_offsets", _HOST_OFFSETS)
@pytest.mark.parametrize("case", _HOST_REF_CASES)
@pytest.mark.parametrize("conv_placement", ["chunk_kernels", "separate_kernel"])
def test_with_conv_conv_state_matches_host_conv(case, conv_placement, host_offsets):
    """The conv-state pool after the fused op equals the host conv's bit for bit."""
    _skip_unless_xe3p()
    p, ref_conv, _, _ = _host_problem(case)
    _, _, conv = _run_fused(p, host_offsets=host_offsets, conv_placement=conv_placement)
    torch.xpu.synchronize()

    assert torch.equal(conv, ref_conv)


def _count_exact_chunks(p, limit=128.0, chunk=64):
    """Chunks of the problem whose decay a[0] - a[63] passes `limit` nats on at least one
    v-head, from the raw gates: g_log = -exp(A_log) * softplus(a + dt_bias)."""
    per_token = torch.exp(p["A_log"].float()).cpu() * torch.nn.functional.softplus(
        p["a"].float().cpu() + p["dt_bias"].float().cpu()
    )
    starts = p["query_start_loc"].cpu().tolist()
    count = 0
    for begin, end in zip(starts[:-1], starts[1:]):
        for c0 in range(begin, end - chunk + 1, chunk):
            # a[0] - a[63] is the decay of tokens 1..63 of the chunk.
            if (per_token[c0 + 1:c0 + chunk].sum(dim=0) > limit).any():
                count += 1
    return count


@pytest.mark.parametrize("a_log", [1.3, 2.0])
@pytest.mark.parametrize("case", ["batch", "kv_ratio_4"])
@pytest.mark.parametrize("conv_placement", ["chunk_kernels", "separate_kernel"])
def test_with_conv_exact_decay_chunks_match_conv_then_prefill(case, conv_placement, a_log):
    """Chunks past the 128-nat factored limit through the fused op, against conv then prefill.

    The other conv tests decay about 10 nats per chunk, so none reaches the exact path.
    The fused op keeps the per-element decay mask there (block pivots are compiled only
    for precomputed gates). A_log of 1.3 and 2.0 give about 2.5 and 5 nats per token, so
    chunks decay by about 160 and 315 nats. The error is held per v-head, relative to the
    reference, so one bad head or token cannot hide in a global ratio.
    """
    _skip_unless_xe3p()
    p = _case(case)
    # Steepen the decay; a small spread keeps the heads on different decay strengths.
    p["A_log"] = a_log + 0.1 * torch.randn_like(p["A_log"])
    assert _count_exact_chunks(p) > 0, "the problem has no chunk past 128 nats"

    ref_out, ref_state, ref_conv = _run_two_ops(p)
    out, state, conv = _run_fused(p, conv_placement=conv_placement)
    torch.xpu.synchronize()

    assert torch.isfinite(out).all() and torch.isfinite(state).all()
    assert torch.equal(conv, ref_conv)
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(state, ref_state, atol=1e-2, rtol=1e-2)
    out_err = _rel_rmse(out.cpu(), ref_out.cpu(), head_dim=1)
    state_err = _rel_rmse(state.cpu(), ref_state.cpu(), head_dim=1)
    assert (out_err < 1e-2).all(), f"output relative RMSE per v-head: {out_err}"
    assert (state_err < 1e-2).all(), f"state relative RMSE per v-head: {state_err}"


@pytest.mark.parametrize("has_initial_state", [True, False])
def test_with_conv_empty_batch_returns_the_initial_state(has_initial_state):
    """T = 0 launches nothing: the state passes through, the conv state stays."""
    _skip_unless_xe3p()
    p = _make_problem([0, 0], 16, 32, 128, 128, 2, [1, 0], [has_initial_state, True])
    out, state, conv = _run_fused(p)
    torch.xpu.synchronize()

    expected = p["initial_state"].clone()
    expected[~p["has_initial_state"]] = 0
    assert out.shape == (0, 32, 128)
    assert torch.equal(state, expected)
    assert torch.equal(conv, p["conv_states"])


@pytest.mark.parametrize("empty", [True, False])
@pytest.mark.parametrize("state_dtype", [torch.float16, torch.int32])
def test_with_conv_rejects_an_unsupported_state_dtype(state_dtype, empty):
    """The state dtype is judged for an empty batch too: it launches nothing, but
    an fp16 or integer state is no more accepted there than in a real call."""
    _skip_unless_xe3p()
    lengths = [0, 0] if empty else [64, 32]
    p = _make_problem(lengths, 16, 32, 128, 128, 2, [1, 0], [True, True])
    p["initial_state"] = p["initial_state"].to(state_dtype)
    with pytest.raises(RuntimeError, match="takes a float32 or bf16 state"):
        _run_fused(p)


def test_with_conv_fp32_v_stays_within_tolerance():
    _skip_unless_xe3p()
    p = _case("batch", seed=1)

    ref_out, ref_state, ref_conv = _run_two_ops(p)
    out, state, conv = _run_fused(p, conv_placement="chunk_kernels", round_v=False)
    torch.xpu.synchronize()

    assert torch.equal(conv, ref_conv)
    torch.testing.assert_close(out, ref_out, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(state, ref_state, atol=2e-2, rtol=2e-2)


def test_with_conv_without_initial_state_starts_from_zeros():
    _skip_unless_xe3p()
    p = _case("batch", seed=2)
    p["initial_state"].zero_()

    ref_out, ref_state, _ = _run_two_ops(p)
    p["initial_state"] = None
    out, state, _ = _run_fused(p)
    torch.xpu.synchronize()

    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(state, ref_state, atol=1e-2, rtol=1e-2)


# 27 chunks x 16 k-heads = 432, past the in-kernel conv's size cut (256 on
# CRI), so "chunk_kernels" runs the conv inside the kernels there. Ragged, with
# a 1-token sequence and partial chunks.
_SLOT_PER_SEQ_LENGTHS = [17, 500, 300, 1, 768]


@pytest.mark.parametrize("conv_placement", ["chunk_kernels", "separate_kernel"])
def test_with_conv_without_cache_indices_uses_slot_per_sequence(conv_placement):
    """No cache_indices and no has_initial_state: sequence s continues its conv
    history and recurrent state from slot s and commits the conv history back
    to slot s. The pool has one slot more than the batch, which must stay as
    it was, and every sequence carries state, so a wrong slot shows in each.
    Reaches the null slot table: without cache_indices the adapter gives the
    conv and the chunk kernels slot s for sequence s."""
    _skip_unless_xe3p()
    n = len(_SLOT_PER_SEQ_LENGTHS)
    p = _make_problem(_SLOT_PER_SEQ_LENGTHS, 16, 32, 128, 128, n + 1,
                      list(range(n)), [True] * n, seed=3)

    ref_out, ref_state, ref_conv = _run_two_ops(p)
    out, state, conv = _run_fused(
        dict(p, cache_indices=None, has_initial_state=None),
        conv_placement=conv_placement,
    )
    torch.xpu.synchronize()

    assert torch.equal(conv, ref_conv)
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(state, ref_state, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("conv_placement", ["chunk_kernels", "separate_kernel"])
def test_with_conv_without_initial_state_still_carries_conv_history(conv_placement):
    """No initial_state with has_initial_state all true: the conv continues
    every sequence's history while the recurrent state starts from zeros. The
    output_state passed in is NaN, so a kernel that read it as a carried state
    fails, and the conv slots are reversed, so the conv history still goes
    through the slot table. Reaches the cold start: without initial_state the
    adapter starts every recurrent state from zeros, whatever
    has_initial_state says."""
    _skip_unless_xe3p()
    n = len(_SLOT_PER_SEQ_LENGTHS)
    p = _make_problem(_SLOT_PER_SEQ_LENGTHS, 16, 32, 128, 128, n + 1,
                      [n - s for s in range(n)], [True] * n, seed=4)
    p["initial_state"].zero_()

    ref_out, ref_state, ref_conv = _run_two_ops(p)
    output_state = torch.full_like(p["initial_state"], float("nan"))
    out, state, conv = _run_fused(
        dict(p, initial_state=None),
        conv_placement=conv_placement, output_state=output_state,
    )
    torch.xpu.synchronize()

    assert torch.equal(conv, ref_conv)
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(state, ref_state, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("num_v_heads", [32, 48])
def test_with_conv_single_launch_ignores_cold_slots(num_v_heads, state_dtype):
    """The single launch reads no initial state for a sequence whose
    has_initial_state is false: its slot is NaN, and the output and final
    state still match the reference that starts it from zeros."""
    _skip_unless_xe3p()
    has_state = [True, False, True, False]
    p = _make_problem([100, 60, 130, 64], 16, num_v_heads, 128, 128, 4,
                      [2, 0, 3, 1], has_state, seed=5)
    p["initial_state"] = p["initial_state"].to(state_dtype).float()
    ref_out, ref_state, ref_conv = _run_two_ops(p)
    cold = ~p["has_initial_state"]
    initial = p["initial_state"].to(state_dtype)
    initial[cold] = float("nan")
    out, state, conv = _run_fused(dict(p, initial_state=initial),
                                  conv_placement="chunk_kernels", launch_mode="single")
    torch.xpu.synchronize()

    assert torch.equal(conv, ref_conv)
    assert state.dtype is state_dtype
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(state.float(), ref_state, atol=1e-2, rtol=1e-2)


def test_with_conv_rejects_int64_query_start_loc():
    _skip_unless_xe3p()
    p = _make_problem([64], 16, 32, 128, 128, 1, [0], [True])
    nk, nv, dk, dv = p["heads"]
    with pytest.raises(TypeError, match="query_start_loc must be int32"):
        chunk_gated_delta_rule_with_conv(
            p["x"], p["weight"], p["mixed_ba"], p["A_log"], p["dt_bias"],
            p["conv_states"], p["query_start_loc"].long(), nk, nv, dk, dv,
        )


@pytest.mark.parametrize("name", ["A_log", "dt_bias"])
def test_with_conv_rejects_a_gate_parameter_of_another_dtype(name):
    _skip_unless_xe3p()
    p = _make_problem([64], 16, 32, 128, 128, 1, [0], [True])
    p[name] = p[name].to(torch.int32)
    with pytest.raises(RuntimeError, match=f"{name} must be float32, float16, or bfloat16"):
        _run_fused(p)


def test_with_conv_rejects_unknown_placement():
    _skip_unless_xe3p()
    p = _make_problem([64], 16, 32, 128, 128, 1, [0], [True])
    nk, nv, dk, dv = p["heads"]
    with pytest.raises(ValueError, match="conv_placement"):
        chunk_gated_delta_rule_with_conv(
            p["x"], p["weight"], p["mixed_ba"], p["A_log"], p["dt_bias"],
            p["conv_states"], p["query_start_loc"], nk, nv, dk, dv,
            conv_placement="fused",
        )


def test_with_conv_rejects_unaligned_conv_state_base():
    """The conv kernels read the pool through block2D, which needs a 64 B
    base: a pool with aligned strides that starts mid-line is rejected before
    anything is written."""
    _skip_unless_xe3p()
    p = _make_problem([64], 16, 32, 128, 128, 1, [0], [True])
    nk, nv, dk, dv = p["heads"]
    pool, dim, taps = p["conv_states"].shape
    base_pad_bytes = 32
    base_pad = base_pad_bytes // p["conv_states"].element_size()
    flat = torch.randn(pool * taps * dim + base_pad,
                       dtype=p["conv_states"].dtype, device="xpu")
    states = flat[base_pad:].view(pool, taps, dim).transpose(1, 2)
    assert states.data_ptr() % 64 != 0
    original_states = states.clone()
    with pytest.raises(
        RuntimeError, match="chunk_gated_delta_rule_with_conv on Xe3p supports"
    ):
        chunk_gated_delta_rule_with_conv(
            p["x"], p["weight"], p["mixed_ba"], p["A_log"], p["dt_bias"],
            states, p["query_start_loc"], nk, nv, dk, dv,
        )
    torch.xpu.synchronize()
    assert torch.equal(states, original_states)


# tiny_batch's lengths [3, 1, 64] with offsets that do not span x (68 tokens).
_BAD_BOUNDS = {
    "start": [2, 3, 4, 68],
    "end": [0, 3, 4, 60],
    "order": [0, 40, 4, 68],
}


@pytest.mark.parametrize("route", ["host_offsets", "validate_env"])
@pytest.mark.parametrize("bounds", list(_BAD_BOUNDS))
def test_with_conv_rejects_offsets_that_do_not_span_x(bounds, route, monkeypatch):
    """Offsets are checked from query_start_loc_cpu, or without it under
    DEEPKLOX_GDN_VALIDATE=1, before anything is written."""
    _skip_unless_xe3p()
    p = _case("tiny_batch")
    nk, nv, dk, dv = p["heads"]
    starts = torch.tensor(_BAD_BOUNDS[bounds], dtype=torch.int32, device="xpu")
    if route == "validate_env":
        monkeypatch.setenv("DEEPKLOX_GDN_VALIDATE", "1")
        starts_cpu = None
    else:
        # Only the host copy may catch these offsets.
        monkeypatch.delenv("DEEPKLOX_GDN_VALIDATE", raising=False)
        starts_cpu = starts.cpu()
    states = p["conv_states"].clone()
    out_state = torch.full_like(p["initial_state"], 7.0)
    with pytest.raises(
        RuntimeError,
        match="chunk_gated_delta_rule_with_conv on Xe3p supports.*"
        "query_start_loc from 0 to total_tokens, nondecreasing",
    ):
        chunk_gated_delta_rule_with_conv(
            p["x"], p["weight"], p["mixed_ba"], p["A_log"], p["dt_bias"], states,
            starts, nk, nv, dk, dv, bias=p["bias"],
            cache_indices=p["cache_indices"],
            has_initial_state=p["has_initial_state"],
            initial_state=p["initial_state"], output_state=out_state,
            query_start_loc_cpu=starts_cpu,
        )
    torch.xpu.synchronize()
    assert torch.equal(states, p["conv_states"])
    assert torch.equal(out_state, torch.full_like(out_state, 7.0))


# None of _IN_KERNEL is in CI's _HOST_REF_CASES; CI checks the short ragged
# batch (cold starts, empty sequences) against the host reference here.
_TWO_HOST_REF_CASES = get_scope_params(
    {"default": list(_IN_KERNEL)}, {"default": ["ragged_batch_33"]})


@pytest.mark.parametrize("case", list(_IN_KERNEL))
def test_with_conv_launch_mode_two_runs_the_conv_in_the_kernels(case):
    """launch_mode="two" runs the conv inside the two chunk kernels and matches
    the separate conv then the prefill, as conv_placement="chunk_kernels"."""
    _skip_unless_xe3p()
    host = _host_problem(case) if case in _TWO_HOST_REF_CASES else None
    p = host[0] if host else _case(case)
    names = _device_kernel_names(lambda: _run_fused(p, launch_mode="two"))
    assert any(_IN_KERNEL_V_CONV in n for n in names), sorted(names)
    assert not _separate_conv_ran(names), sorted(names)
    ref_out, ref_state, ref_conv = _run_two_ops(p)
    out, state, conv = _run_fused(p, launch_mode="two")
    torch.xpu.synchronize()
    assert torch.equal(conv, ref_conv)
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(state, ref_state, atol=1e-2, rtol=1e-2)
    if host:  # the host conv and recurrence share no DeepKLOX code
        _, host_conv, host_out, host_state = host
        assert torch.equal(conv, host_conv)
        torch.testing.assert_close(out.float(), host_out, **_host_ref_tol(host_out))
        torch.testing.assert_close(state.float(), host_state, **_host_ref_tol(host_state))


def test_with_conv_empty_sequence_keeps_the_skew_rule():
    """An empty sequence in the batch does not hide the longest length from the
    in-kernel conv's fallback rule: the skewed batch runs the separate conv."""
    _skip_unless_xe3p()
    p = _case("skewed", lengths=[15360, 0] + [256] * 16, pool=18,
              slots=list(range(17, -1, -1)),
              has_state=[b % 2 == 0 for b in range(18)])
    names = _device_kernel_names(lambda: _run_fused(p, host_offsets=True))
    assert _separate_conv_ran(names), sorted(names)
    with pytest.raises(RuntimeError, match="cannot run this problem in two launches"):
        _run_fused(p, host_offsets=True, launch_mode="two")


@pytest.mark.parametrize("case", list(_UNSUPPORTED))
def test_with_conv_launch_mode_two_rejects_a_conv_it_cannot_fuse(case):
    """launch_mode="two" raises, naming the reason, where the in-kernel conv
    cannot run and auto would run the conv as its own kernel."""
    _skip_unless_xe3p()
    p = _case(case)
    with pytest.raises(RuntimeError, match="cannot run this problem in two launches"):
        _run_fused(p, launch_mode="two")


# The single launch covers head_k_dim = head_v_dim = 128 only.
_SINGLE_UNCOVERED = ("head_k_dim_192",)


@pytest.mark.parametrize("host_offsets", [True, False])
@pytest.mark.parametrize("case", [c for c in _CASES if c not in _SINGLE_UNCOVERED])
def test_with_conv_launch_mode_single_runs_the_conv_then_one_launch(case, host_offsets):
    """launch_mode="single" runs the conv as its own kernel then the single
    launch, also where "auto" keeps the chunk kernels or takes the recurrent
    kernel, and matches the separate conv then the two-launch prefill."""
    _skip_unless_xe3p()
    host = _host_problem(case) if case in _HOST_REF_CASES else None
    p = host[0] if host else _case(case)
    names = _device_kernel_names(
        lambda: _run_fused(p, host_offsets=host_offsets, launch_mode="single"))
    assert _routes(names) == {"single"}, sorted(names)
    assert _separate_conv_ran(names), sorted(names)
    ref_out, ref_state, ref_conv = _run_two_ops(p)
    out, state, conv = _run_fused(p, host_offsets=host_offsets, launch_mode="single")
    torch.xpu.synchronize()
    assert torch.equal(conv, ref_conv)
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(state, ref_state, atol=1e-2, rtol=1e-2)
    if host:  # the host conv and recurrence share no DeepKLOX code
        _, host_conv, host_out, host_state = host
        assert torch.equal(conv, host_conv)
        torch.testing.assert_close(out.float(), host_out, **_host_ref_tol(host_out))
        torch.testing.assert_close(state.float(), host_state, **_host_ref_tol(host_state))


# Problems where the conv inside the single launch runs only when forced: ragged
# and long sequences, so its four-slot chunk ring wraps, at V/K ratio 2 over 16,
# 8 and 4 K heads. Each keeps the reference single launch at two V heads per
# work-group, as the fused kernel is.
_FORCED_FUSED = {
    "ragged_16": dict(lengths=[1, 2, 3, 5, 63, 64, 65, 127, 200, 31], nk=16, nv=32, pool=11,
                      slots=[(7 * b + 3) % 11 for b in range(10)],
                      has_state=[b % 3 != 0 for b in range(10)]),
    "long_16": dict(lengths=[2048] * 8, nk=16, nv=32, pool=9, slots=[8, 1, 3, 0, 5, 7, 2, 6],
                    has_state=[True, False, True, True, False, True, True, True]),
    "many_units_8": dict(lengths=[37] * 50, nk=8, nv=16, pool=51,
                         slots=list(range(50, 0, -1)), has_state=[b % 2 == 0 for b in range(50)]),
    "one_long_4": dict(lengths=[4096], nk=4, nv=8, pool=2, slots=[1], has_state=[True]),
    # Pad slots: -1, and one past the pool (11 slots): no state is read or written for them.
    "pad_slots_16": dict(lengths=[70, 64, 200, 31, 5], nk=16, nv=32, pool=11,
                         slots=[3, -1, 40, 7, 1], has_state=[True, True, True, False, True]),
    "pad_slots_8": dict(lengths=[37] * 50, nk=8, nv=16, pool=51,
                        slots=[-1 if b == 3 else 77 if b == 10 else 50 - b for b in range(50)],
                        has_state=[b % 2 == 0 for b in range(50)]),
}


# CI drops the two problems with a slow host reference; every K-head count,
# the ring wrap and the pad slots stay.
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("case", get_scope_params(
    {"default": list(_FORCED_FUSED)},
    {"default": ["ragged_16", "one_long_4", "pad_slots_16", "pad_slots_8"]}))
def test_with_conv_conv_in_single_launch_matches_conv_then_single_launch(
        case, state_dtype, monkeypatch):
    """Forced by DEEPKLOX_GDN_CONV_IN_SINGLE_LAUNCH=1, the conv inside the single
    launch matches causal_conv1d_fn then the single launch bit for bit: output,
    final state and conv states."""
    _skip_unless_xe3p()
    c = dict(_FORCED_FUSED[case])
    p = _make_problem(c.pop("lengths"), c.pop("nk"), c.pop("nv"), 128, 128, c.pop("pool"),
                      c.pop("slots"), c.pop("has_state"))
    p["initial_state"] = p["initial_state"].to(state_dtype)
    # The host conv and recurrence, where the host reads every slot; the state
    # starts from what the bf16 pool holds.
    host = None
    if min(p["cache_indices"].tolist()) >= 0 and max(
            p["cache_indices"].tolist()) < p["conv_states"].size(0):
        host_p = dict(p, initial_state=p["initial_state"].float())
        q, k, v, host_conv = _host_conv(host_p)
        host = (host_conv, *_reference_recurrence(host_p, q, k, v))
    runs = {}
    for env in ("0", "1"):
        monkeypatch.setenv("DEEPKLOX_GDN_CONV_IN_SINGLE_LAUNCH", env)
        names = _device_kernel_names(
            lambda: runs.__setitem__(env, _run_fused(p, launch_mode="single")))
        runs[env + "_names"] = names
    assert _routes(runs["0_names"]) == {"single"}, sorted(runs["0_names"])
    assert any("SingleLaunchPrefillKernel<2," in n for n in runs["0_names"]), sorted(runs["0_names"])
    assert _routes(runs["1_names"]) == {"fused"}, sorted(runs["1_names"])
    assert not _separate_conv_ran(runs["1_names"]), sorted(runs["1_names"])
    torch.xpu.synchronize()
    # A pad sequence's rows (slot -1 or past the pool) are zero in the fused kernel
    # and unwritten in the conv kernel's workspace: only the pool and the sequences
    # with an in-pool slot are compared.
    (out, state, conv), (ref_out, ref_state, ref_conv) = runs["1"], runs["0"]
    starts = p["query_start_loc"].tolist()
    for b, (lo, hi) in enumerate(zip(starts, starts[1:])):
        if 0 <= p["cache_indices"][b].item() < p["conv_states"].size(0):
            assert torch.equal(out[lo:hi], ref_out[lo:hi]), b
            assert torch.equal(state[b], ref_state[b]), b
    assert torch.equal(conv, ref_conv)
    if host is not None:
        out, state, conv = runs["1"]
        assert torch.equal(conv, host[0])
        torch.testing.assert_close(out.float(), host[1], **_host_ref_tol(host[1]))
        torch.testing.assert_close(state.float(), host[2], **_host_ref_tol(host[2]))


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("case", ["tiny_recurrent", "one_tiny_cold"])
def test_with_conv_auto_env_override_takes_the_fused_kernel(case, state_dtype, monkeypatch):
    """In auto, DEEPKLOX_GDN_CONV_IN_SINGLE_LAUNCH=1 tries the fused kernel before
    the recurrent route that tiny inputs take; =0 keeps the recurrent route. Both
    match the separate conv then the two-launch prefill."""
    _skip_unless_xe3p()
    p = _route_problem(case)
    p["initial_state"] = p["initial_state"].to(state_dtype)
    ref_out, ref_state, ref_conv = _run_two_ops(dict(p, initial_state=p["initial_state"].float()))
    for env, route in (("0", "recurrent"), ("1", "fused")):
        monkeypatch.setenv("DEEPKLOX_GDN_CONV_IN_SINGLE_LAUNCH", env)
        got = {}
        names = _device_kernel_names(lambda: got.update(r=_run_fused(p)))
        assert _routes(names) == {route}, (env, sorted(names))
        out, state, conv = got["r"]
        torch.xpu.synchronize()
        assert torch.equal(conv, ref_conv)
        torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(state.float(), ref_state, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_with_conv_fused_without_initial_state(state_dtype):
    """The fused route at 8 K heads with initial_state=None: every recurrent
    state starts from zeros (the passed-in output_state is NaN and must not be
    read), the conv history still comes from the slot table."""
    _skip_unless_xe3p()
    p = _case("k8_short_batch", seed=5)
    p["initial_state"].zero_()
    ref_out, ref_state, ref_conv = _run_two_ops(p)
    output_state = torch.full_like(p["initial_state"], float("nan")).to(state_dtype)
    got = {}
    names = _device_kernel_names(lambda: got.update(r=_run_fused(
        dict(p, initial_state=None), output_state=output_state)))
    assert _routes(names) == {"fused"}, sorted(names)
    out, state, conv = got["r"]
    torch.xpu.synchronize()
    assert torch.equal(conv, ref_conv)
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(state.float(), ref_state, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("case,kwargs", [
    ("head_k_dim_192", {}),
    ("short", {"round_v": False}),
])
def test_with_conv_launch_mode_single_rejects_uncovered(case, kwargs):
    """launch_mode="single" raises where the single launch cannot run: a head
    dim it does not cover, or round_v=False."""
    _skip_unless_xe3p()
    p = _case(case)
    with pytest.raises(RuntimeError, match="cannot run this problem in one launch"):
        _run_fused(p, launch_mode="single", **kwargs)


@pytest.mark.parametrize("launch_mode", ["single", "two"])
def test_with_conv_forced_launch_mode_needs_chunk_kernels(launch_mode):
    """A forced launch mode with conv_placement="separate_kernel" raises
    ValueError; so does an unknown launch_mode."""
    _skip_unless_xe3p()
    p = _case("short")
    with pytest.raises(ValueError, match="conv_placement='chunk_kernels'"):
        _run_fused(p, conv_placement="separate_kernel", launch_mode=launch_mode)
    with pytest.raises(ValueError, match="launch_mode"):
        _run_fused(p, launch_mode="one")


def test_with_conv_negative_scale_skips_the_recurrent_route():
    """A tiny prefill with a negative scale, which the recurrent kernel does not
    take, runs another route instead (the chunk kernels for these uneven
    lengths). The scale multiplies the output only, so the output is the
    positive scale's negated and the state the same."""
    _skip_unless_xe3p()
    p = _case("tiny_recurrent")
    scale = 128**-0.5
    assert _routes(_device_kernel_names(lambda: _run_fused(p, scale=scale))) == {"recurrent"}
    names = _device_kernel_names(lambda: _run_fused(p, scale=-scale))
    assert _routes(names) == {"chunk"}, sorted(names)
    pos_out, pos_state, pos_conv = _run_fused(p, scale=scale)
    out, state, conv = _run_fused(p, scale=-scale)
    torch.xpu.synchronize()
    assert torch.equal(conv, pos_conv)
    torch.testing.assert_close(out, -pos_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(state, pos_state, atol=1e-2, rtol=1e-2)


# A forced mode each that cannot run its problem: "single" an initial_state
# whose stride(0) differs from output_state's, "two" a conv width the chunk
# kernels do not take.
_FORCED_REJECTS = {
    "single": (dict(), "cannot run this problem in one launch"),
    "two": (dict(width=6), "cannot run this problem in two launches"),
}


@pytest.mark.parametrize("launch_mode", list(_FORCED_REJECTS))
def test_with_conv_forced_launch_mode_rejects_before_writing(launch_mode):
    """A forced launch mode that cannot run the problem raises before writing
    anything: output_state and conv_states keep what the caller passed, also
    where an initial_state with a padded stride(0) would first be copied into
    output_state."""
    _skip_unless_xe3p()
    extra, match = _FORCED_REJECTS[launch_mode]
    p = _make_problem([100], 16, 32, 128, 128, 2, [1], [True], **extra)
    nk, nv, dk, dv = p["heads"]
    slot_pad = 64
    slot = nv * dv * dk
    base = torch.zeros(slot + slot_pad, device="xpu")
    initial = base.as_strided(p["initial_state"].shape, (slot + slot_pad, dv * dk, dk, 1))
    initial.copy_(p["initial_state"])
    output_state = torch.full_like(p["initial_state"], 7.0)
    states = p["conv_states"].clone()
    with pytest.raises(RuntimeError, match=match):
        chunk_gated_delta_rule_with_conv(
            p["x"], p["weight"], p["mixed_ba"], p["A_log"], p["dt_bias"], states,
            p["query_start_loc"], nk, nv, dk, dv, bias=p["bias"],
            cache_indices=p["cache_indices"], has_initial_state=p["has_initial_state"],
            initial_state=initial, output_state=output_state,
            query_start_loc_cpu=p["query_start_loc"].cpu(), launch_mode=launch_mode,
        )
    torch.xpu.synchronize()
    assert torch.all(output_state == 7.0)
    assert torch.equal(states, p["conv_states"])


@pytest.mark.skipif(
    not hasattr(torch.xpu, "XPUGraph"), reason="torch.xpu graph capture unavailable"
)
@pytest.mark.parametrize("case,host_offsets,route", [
    ("tiny_recurrent", True, "recurrent"),
    ("ratio_8_many_units", True, "single"),
])
def test_with_conv_auto_route_graph_replay(case, host_offsets, route, monkeypatch):
    """The auto route depends on host data only, so the conv then the
    recurrent kernel or the single launch captures in an XPU graph. After x,
    the gates, the initial state and has_initial_state are rewritten in place,
    a replay matches a fresh eager run."""
    _skip_unless_xe3p()
    # The validate switch reads the offsets back, which capture rejects.
    monkeypatch.delenv("DEEPKLOX_GDN_VALIDATE", raising=False)
    p = _route_problem(case)
    names = _device_kernel_names(lambda: _run_fused(p, host_offsets=host_offsets))
    assert _routes(names) == {route}, sorted(names)
    nk, nv, dk, dv = p["heads"]
    host = p["query_start_loc"].cpu() if host_offsets else None
    conv0 = p["conv_states"].clone()

    def run(states):
        return chunk_gated_delta_rule_with_conv(
            p["x"], p["weight"], p["mixed_ba"], p["A_log"], p["dt_bias"], states,
            p["query_start_loc"], nk, nv, dk, dv, bias=p["bias"],
            cache_indices=p["cache_indices"], has_initial_state=p["has_initial_state"],
            initial_state=p["initial_state"], query_start_loc_cpu=host,
        )

    side = torch.xpu.Stream()
    side.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(side):
        run(conv0.clone())
    torch.xpu.current_stream().wait_stream(side)
    # Capture records the kernels without running them, so graph_conv still
    # holds the initial conv states at the first replay.
    graph_conv = conv0.clone()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph, stream=side):
        out, state = run(graph_conv)

    def replay_matches_eager():
        # Replay is not ordered after the current stream's writes to its inputs.
        torch.xpu.synchronize()
        graph.replay()
        torch.xpu.synchronize()
        eager_conv = conv0.clone()
        ref_out, ref_state = run(eager_conv)
        torch.xpu.synchronize()
        assert torch.equal(graph_conv, eager_conv)
        assert torch.equal(out, ref_out)
        assert torch.equal(state, ref_state)

    replay_matches_eager()

    gen = torch.Generator(device="xpu").manual_seed(3)
    p["x"].copy_(torch.randn(p["x"].shape, generator=gen, device="xpu"))
    p["mixed_ba"].copy_(p["mixed_ba"].flip(0))
    p["initial_state"].mul_(-1.0)
    p["has_initial_state"].logical_not_()
    graph_conv.copy_(conv0)
    replay_matches_eager()


# Conv-route problems, one per conv kernel that also writes the gates: the
# short-tile kernel (banded grid), the default kernel (unbanded grid) and the
# single-token kernel (every sequence one token, bf16 conv state). An _f32_conv
# case keeps a float32 conv-state pool, which the default kernel takes.
_GATE_COPY_PROBLEMS = {
    "tiny_recurrent": ("recurrent", "CausalConv1dFwdKernel"),
    "tiny_recurrent_f32_conv": ("recurrent", "CausalConv1dFwdKernel"),
    "ratio_3_short": ("single", "CausalConv1dFwdKernel"),
    "single_token_16": ("recurrent", "CausalConv1dFwdSingleTokenGatesKernel"),
    "single_token_16_f32_conv": ("recurrent", "CausalConv1dFwdKernel"),
    "single_token_64": ("recurrent", "CausalConv1dFwdSingleTokenGatesKernel"),
}


def _gate_copy_problem(case, seed):
    f32 = case.endswith("_f32_conv")
    case = case.removesuffix("_f32_conv")
    state = {"conv_state_dtype": torch.float32} if f32 else {}
    if case.startswith("single_token_"):
        n = int(case.removeprefix("single_token_"))
        return _make_problem([1] * n, 16, 32, 128, 128, n, list(range(n)),
                             [b % 3 != 1 for b in range(n)], seed=seed, **state)
    if case in _ROUTE_PROBLEMS:
        lengths, nk, nv, pool, slots, has_state = _ROUTE_PROBLEMS[case]
        return _make_problem(lengths, nk, nv, 128, 128, pool, slots, has_state, seed=seed, **state)
    return _case(case, seed=seed, **state)


@pytest.mark.parametrize("case", list(_GATE_COPY_PROBLEMS))
def test_with_conv_conv_launch_writes_the_gates(case):
    """On the conv route the conv launch copies b/a out of mixed_ba. Two
    problems of one shape run back to back, so the second may get the first's
    workspace: each must match the separate conv then the two-launch prefill."""
    _skip_unless_xe3p()
    route, conv_kernel = _GATE_COPY_PROBLEMS[case]
    problems = [_gate_copy_problem(case, seed) for seed in (0, 1)]
    names = _device_kernel_names(lambda: _run_fused(problems[0]))
    assert _routes(names) == {route}, sorted(names)
    assert any(conv_kernel + "<" in n for n in names), sorted(names)

    results = [_run_fused(p) for p in problems]
    for p, (out, state, conv) in zip(problems, results):
        ref_out, ref_state, ref_conv = _run_two_ops(p)
        torch.xpu.synchronize()
        assert torch.equal(conv, ref_conv)
        torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(state, ref_state, atol=1e-2, rtol=1e-2)


def test_with_conv_conv_route_unaligned_bias_matches_conv_then_prefill():
    """A bias that is not 64 B-aligned takes the GDN conv kernel, which leaves
    the gates to a separate copy."""
    _skip_unless_xe3p()
    p = _gate_copy_problem("ratio_3_short", 0)
    shifted = torch.empty(p["bias"].numel() + 1, dtype=p["bias"].dtype, device="xpu")
    shifted[1:].copy_(p["bias"])
    p["bias"] = shifted[1:]
    names = _device_kernel_names(lambda: _run_fused(p))
    assert _routes(names) == {"single"}, sorted(names)
    assert not any("CausalConv1dFwd" in n for n in names), sorted(names)

    ref_out, ref_state, ref_conv = _run_two_ops(p)
    out, state, conv = _run_fused(p)
    torch.xpu.synchronize()
    assert torch.equal(conv, ref_conv)
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(state, ref_state, atol=1e-2, rtol=1e-2)
