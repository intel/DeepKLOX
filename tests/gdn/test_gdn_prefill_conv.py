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
from .test_gdn_prefill import _assert_launch1_k_norm_path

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
    """causal_conv1d_fn then chunk_gated_delta_rule: what the fused op replaces."""
    q, k, v, states = _run_conv(p)
    initial = p["initial_state"].clone()
    initial[~p["has_initial_state"]] = 0
    out, state = chunk_gated_delta_rule(
        q, k, v, g=p["a"].float(), beta=p["b"].float(), initial_state=initial,
        output_final_state=True, cu_seqlens=p["query_start_loc"].long(),
        use_qk_l2norm_in_kernel=True, use_fused_gdn_gating=True,
        A_log=p["A_log"], dt_bias=p["dt_bias"],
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


# The separate conv's kernel; the in-kernel conv runs inside launch 1 and 2,
# whose kernel names then carry the conv sources as template arguments.
_SEPARATE_CONV_KERNEL = "ChunkConvQKVTiledKernel"
# Qualified, since every non-conv launch 2 is named with NoConvVSource.
_IN_KERNEL_V_CONV = "detail::ConvVSource<"


def _device_kernel_names(fn):
    """Names of the device kernels ``fn`` launches, from the profiler."""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.XPU]) as prof:
        fn()
        torch.xpu.synchronize()
    names = {e.name for e in prof.events()}
    if not any("ChunkFwdOKernel" in n for n in names):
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


def _case(name, seed=0):
    c = dict(_CASES[name])
    return _make_problem(
        c.pop("lengths"), c.pop("nk"), c.pop("nv"), c.pop("dk", 128), c.pop("dv", 128),
        c.pop("pool"), c.pop("slots"), c.pop("has_state"), seed=seed, **c,
    )


@pytest.mark.parametrize("host_offsets", [True, False])
@pytest.mark.parametrize("case", list(_CASES))
@pytest.mark.parametrize("conv_placement", ["chunk_kernels", "separate_kernel"])
def test_with_conv_runs_the_conv_where_expected(case, conv_placement, host_offsets):
    """The conv runs exactly once, in the kernels or as its own kernel, and
    falls back wherever the in-kernel conv cannot run or would be slower."""
    _skip_unless_xe3p()
    p = _case(case)
    names = _device_kernel_names(
        lambda: _run_fused(p, host_offsets=host_offsets, conv_placement=conv_placement)
    )
    separate = any(_SEPARATE_CONV_KERNEL in n for n in names)
    in_kernel = any(_IN_KERNEL_V_CONV in n for n in names)
    assert separate != in_kernel, sorted(names)
    if (conv_placement == "separate_kernel" or case in _UNSUPPORTED + _FALLS_BACK
            or (case in _HOST_CUTS and host_offsets)):
        assert separate, sorted(names)
    elif case in _IN_KERNEL + _HOST_CUTS:
        assert in_kernel, sorted(names)


@pytest.mark.parametrize("host_offsets", [True, False])
@pytest.mark.parametrize("case", list(_CASES))
@pytest.mark.parametrize("conv_placement", ["chunk_kernels", "separate_kernel"])
def test_with_conv_matches_conv_then_prefill(case, conv_placement, host_offsets):
    """Without host offsets the grid is a bound, with empty trailing chunks."""
    _skip_unless_xe3p()
    p = _case(case)

    ref_out, ref_state, ref_conv = _run_two_ops(p)
    out, state, conv = _run_fused(
        p, host_offsets=host_offsets, conv_placement=conv_placement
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
@pytest.mark.parametrize("case", ["kv_ratio_4", "skewed"])
def test_with_conv_graph_replay_matches_eager(case, host_offsets, monkeypatch):
    """The op captures in an XPU graph in both placements (skewed runs the
    separate conv only with host offsets). After x, mixed_ba and the initial
    state are rewritten in place, a replay matches an eager run bit for bit."""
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


# A bf16 state takes head_k_dim up to 128.
@pytest.mark.parametrize("case", [name for name in _CASES if name != "head_k_dim_192"])
@pytest.mark.parametrize("conv_placement", ["chunk_kernels", "separate_kernel"])
def test_with_conv_bf16_state_matches_fp32_state(case, conv_placement):
    """A bf16 recurrent state through the fused op equals the same values held as
    fp32: the kernels keep the state in fp32 registers and round it once, at the
    final store. The output and the conv state are the fp32 run's, and the
    allocated final state is bf16 and is the fp32 run's rounded to bf16. The fp32
    run shares no code with the bf16 state loads and stores, so a fault in them
    cannot cancel out of the comparison."""
    _skip_unless_xe3p()
    p = _case(case)
    initial = p["initial_state"].bfloat16()
    p["initial_state"] = initial.float()
    ref_out, ref_state, ref_conv = _run_fused(p, conv_placement=conv_placement)
    p["initial_state"] = initial
    out, state, conv = _run_fused(p, conv_placement=conv_placement)
    torch.xpu.synchronize()

    assert ref_state.dtype is torch.float32 and state.dtype is torch.bfloat16
    assert torch.equal(conv, ref_conv)
    half_ulp = dict(rtol=2 ** -8, atol=1e-6)
    torch.testing.assert_close(out.float(), ref_out.float(), **half_ulp)
    torch.testing.assert_close(state.float(), ref_state.to(torch.bfloat16).float(), **half_ulp)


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


@pytest.mark.parametrize("case", list(_K_NORM_CASES))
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


def test_with_conv_rejects_int64_query_start_loc():
    _skip_unless_xe3p()
    p = _make_problem([64], 16, 32, 128, 128, 1, [0], [True])
    nk, nv, dk, dv = p["heads"]
    with pytest.raises(TypeError, match="query_start_loc must be int32"):
        chunk_gated_delta_rule_with_conv(
            p["x"], p["weight"], p["mixed_ba"], p["A_log"], p["dt_bias"],
            p["conv_states"], p["query_start_loc"].long(), nk, nv, dk, dv,
        )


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
# Each keeps the host chunk-padded total valid, so the shape check passes and
# only the offsets check can reject the call.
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


@pytest.mark.parametrize("total_virtual", [-1, 192])
@pytest.mark.parametrize("hint", [69, 2**31, 2**32 + 64])
def test_with_conv_rejects_max_seqlen_hint_above_total_tokens(hint, total_virtual):
    """A longest length above x's 68 tokens is rejected before anything is
    written, also where an int32 cast would wrap it into range (192 is the
    exact padded total, the case that casts the hint)."""
    _skip_unless_xe3p()
    p = _case("tiny_batch")
    nk, nv, dk, dv = p["heads"]
    states = p["conv_states"].clone()
    out_state = torch.full_like(p["initial_state"], 7.0)
    with pytest.raises(RuntimeError, match="max_seqlen_hint must not exceed"):
        _C.chunk_gated_delta_rule_with_conv(
            p["x"], p["weight"], p["bias"], "silu", states, p["cache_indices"],
            p["has_initial_state"], p["query_start_loc"], p["mixed_ba"], p["A_log"],
            p["dt_bias"], p["initial_state"], None, out_state, nk, nv, dk, dv,
            0.0, 1.0, 20.0, True, True, total_virtual, hint, None, None,
        )
    torch.xpu.synchronize()
    assert torch.equal(states, p["conv_states"])
    assert torch.equal(out_state, torch.full_like(out_state, 7.0))
