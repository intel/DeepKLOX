# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Correctness tests for the standalone causal conv1d (Xe3P/CRI).

Reference: fp32 torch on the bf16-rounded inputs and weights. The kernels
accumulate in fp32 and round the output to bf16 once. Outputs are compared
with a bf16 tolerance and the committed conv state (a copy of inputs) must
match exactly.

Run:
    pytest -q tests/test_causal_conv1d.py
"""

import random

import pytest
import torch
import torch.nn.functional as F

import deepklox
from deepklox import (
    causal_conv1d_prepare_weight,
    causal_conv1d_varlen,
    causal_conv1d_varlen_update,
    kda_causal_conv1d,
)
from deepklox.causal_conv1d_interface import PAD_SLOT_ID

from .utils import get_scope_params, get_test_scope

DEVICE = "xpu"
ATOL = RTOL = 2e-2

STATE_DTYPES = [torch.bfloat16, torch.float32]

# More sequences than one sub-group lookup round covers: 40 of 1-40 tokens, and
# 200 of 1-7 tokens (the short-tile kernel).
MANY_SEQUENCES = [(7 * i) % 40 + 1 for i in range(40)]
MANY_SHORT_SEQUENCES = [i % 7 + 1 for i in range(200)]

# State modes of the single-token kernel: a pool read where has_initial_state
# says so, a pool with every sequence fresh (has_initial_state None), no pool.
SINGLE_TOKEN_STATES = ["load_store", "store", "none"]

# Batches as many sequences as tokens (or as num_tokens rows) that are not all
# one token at their own row: their sub-groups compute their own token rows,
# the others take the 8-sequence path.
NOT_ALL_ONE_TOKEN = {
    "empty_and_long": [0, 2] + [1] * 6,
    "middle_group_ragged": [1] * 8 + [0, 3, 0] + [1] * 5 + [1] * 8,
    "pairs": [2, 0] * 8,
    "one_long": [0] * 15 + [16],
    "padded_x": [1] * 20 + [0] * 4,  # x has 24 rows, 20 tokens
    # The first 3 positions of sequence 6 (rows 6, 7, 8) cross into the next sub-group.
    "head_across_groups": [1] * 6 + [3, 0, 0] + [1] * 7,
    # Sequence 3 is a pad slot over rows 3..15: zero rows in both sub-groups.
    "long_pad": [1, 1, 1, 13] + [0] * 12,
    "one_long_8_groups": [0] * 63 + [64],
    # The last, partial sub-group of 5 sequences is not all one token.
    "ragged_tail": [1] * 16 + [0, 2, 1, 1, 1],
}

FULL_SCOPE_PARAMS = {
    "test_varlen_single_tensor": {
        "width": [2, 3, 4, 8],
        "dim": [64, 1024, 3072],
        # Fewer than 8 tokens per sequence on average run the short-tile kernel,
        # at least 64 tiles per sequence the long-sequence one; the first tile of
        # each sequence writes its state in every kernel. A tile looks up its
        # sequence among up to total_tokens / 8 candidates, 16 per sub-group
        # round: the batches of 40 and 200 sequences take several rounds. The
        # 10-12 token sequences give short-tile second tiles of 2-4 valid rows.
        "lengths": [
            [1], [7], [300], [1, 5, 17, 64, 129, 1024], [2048, 3, 1, 600],
            [1] * 64, [1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17], [1, 3, 9, 2000, 700],
            MANY_SEQUENCES, MANY_SHORT_SEQUENCES, [0, 5, 0, 0, 17, 0], [3, 0] * 20,
            [10, 11, 12] + [1] * 20,
        ],
        "silu,state_dtype": [(s, d) for s in (True, False) for d in STATE_DTYPES],
    },
    "test_varlen_three_segments": {
        "width": [3, 4],
        "fused_input": [False, True],
        # Default, short-tile and long-sequence batches.
        "lengths": [[1, 33, 512, 7], [3, 1, 4, 1, 2, 6], [2, 1600]],
    },
    "test_update": {
        "width": [2, 3, 4, 8],
        "batch": [1, 16, 128],
        "segments": [1, 3],
        "state_dtype": STATE_DTYPES,
    },
    "test_kda_causal_conv1d": {
        "num_decodes,num_prefills": [(8, 0), (0, 3), (12, 4)],
        "prepared": [False, True],
        "max_prefill_len": [700],
    },
    "test_varlen_single_tokens": {
        # 8 sequences per sub-group: 5 and 203 leave a partial one; 3072
        # channels take several work-groups per sequence group.
        "batch": [1, 5, 64, 203],
        "dim": [64, 1024, 3072],
        "state": SINGLE_TOKEN_STATES,
        "silu": [True, False],
        "bias": [True, False],
    },
    "test_update_single_token_route": {
        # Around the batch from which a width-4 bf16-state update takes the
        # single-token kernel; 17 and 23 end in a partial 8-sequence group.
        "batch": [15, 16, 17, 23, 64],
        "slots_kind": ["indices", "indices_with_pads", "pad_past_pool", "none"],
        "state_dtype": STATE_DTYPES,
        "silu,bias": [(True, True), (False, False)],
    },
    "test_varlen_single_token_batch_not_all_one_token": {
        "lengths": list(NOT_ALL_ONE_TOKEN),
        "state": SINGLE_TOKEN_STATES,
        "silu": [True, False],
        "bias": [True, False],
    },
}

# CI runs every case as its own process, so it keeps one
# short case per kernel path: both state dtypes on the forward (default and
# short-tile) and update kernels, merged and separate q/k/v segments (each 1024-channel
# segment fills a work-group, so separate buffers take the multi-band kernel),
# and one mixed decode/prefill batch through the KDA wrapper.
CI_SCOPE_PARAMS = {
    "test_varlen_single_tensor": {
        "width": [4],
        "dim": [64],
        "lengths": [
            [1, 5, 17, 64], [1, 2, 3, 4, 5, 1, 1, 8, 2], MANY_SHORT_SEQUENCES, [1, 3, 1600],
        ],
        "silu,state_dtype": [(True, torch.bfloat16), (False, torch.float32)],
    },
    "test_varlen_three_segments": {"width": [4], "lengths": [[1, 33, 64, 7]]},
    "test_update": {"width": [4], "batch": [16], "segments": [3]},
    "test_kda_causal_conv1d": {
        "num_decodes,num_prefills": [(12, 4)],
        "prepared": [False],
        "max_prefill_len": [64],
    },
    "test_varlen_single_tokens": {
        "batch": [203], "dim": [1024], "state": ["load_store", "store"], "silu": [True],
        "bias": [True],
    },
    "test_update_single_token_route": {
        "batch": [15, 17], "slots_kind": ["pad_past_pool"], "state_dtype": [torch.bfloat16],
        "silu,bias": [(True, True)],
    },
    "test_varlen_single_token_batch_not_all_one_token": {
        "lengths": ["middle_group_ragged", "padded_x"], "state": ["load_store"], "silu": [True],
        "bias": [True],
    },
}


def _scope_params(test_name: str):
    return get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS, test_name)


SINGLE_TENSOR_SCOPE_PARAMS = _scope_params("test_varlen_single_tensor")
THREE_SEGMENTS_SCOPE_PARAMS = _scope_params("test_varlen_three_segments")
UPDATE_SCOPE_PARAMS = _scope_params("test_update")
KDA_SCOPE_PARAMS = _scope_params("test_kda_causal_conv1d")
SINGLE_TOKEN_SCOPE_PARAMS = _scope_params("test_varlen_single_tokens")
NOT_ALL_ONE_TOKEN_SCOPE_PARAMS = _scope_params("test_varlen_single_token_batch_not_all_one_token")
UPDATE_ROUTE_SCOPE_PARAMS = _scope_params("test_update_single_token_route")


def _built():
    return (
        hasattr(torch, "xpu")
        and torch.xpu.is_available()
        and hasattr(deepklox._C, "causal_conv1d_varlen_fwd")
    )


pytestmark = pytest.mark.skipif(
    not _built(), reason="requires an XPU device and the causal_conv1d kernel group (Xe3P)"
)


def _qsl(lengths):
    off = [0]
    for n in lengths:
        off.append(off[-1] + n)
    return torch.tensor(off, dtype=torch.int32, device=DEVICE)


def _reference(x, w, bias, states, lengths, slots, has_init, silu, pad=-1):
    """x [T, dim] float, w [dim, W] float, states [slots, W-1, dim] float (updated)."""
    width = w.size(1)
    taps = width - 1
    y = torch.zeros_like(x)
    start = 0
    for b, n in enumerate(lengths):
        seq = x[start : start + n]
        slot = slots[b]
        if slot != pad:
            if states is not None and has_init[b]:
                hist = states[slot]
            else:
                hist = torch.zeros(taps, x.size(1), device=x.device)
            xx = torch.cat([hist, seq], 0)
            acc = sum(xx[k : k + n] * w[:, k] for k in range(width))
            if bias is not None:
                acc = acc + bias
            y[start : start + n] = F.silu(acc) if silu else acc
            if states is not None and n > 0:  # an empty sequence leaves its slot as it was
                states[slot] = xx[-taps:]
        start += n
    return y


def _inputs(dim, width, lengths, slots_total=None, seed=0, bias=True):
    g = torch.Generator(device="cpu").manual_seed(seed)
    T = sum(lengths)
    x = (torch.randn(T, dim, generator=g) * 0.5).to(torch.bfloat16).to(DEVICE)
    w = (torch.randn(dim, width, generator=g) * 0.4).to(DEVICE)
    b = (torch.randn(dim, generator=g) * 0.1).to(torch.bfloat16).to(DEVICE) if bias else None
    nslots = slots_total or max(8, 2 * len(lengths))
    states = (torch.randn(nslots, width - 1, dim, generator=g) * 0.5).to(torch.bfloat16).to(DEVICE)
    rng = random.Random(seed)
    slots = rng.sample(range(nslots), len(lengths))
    has_init = [rng.random() < 0.5 for _ in lengths]
    return x, w, b, states, slots, has_init


def _wref(w):
    return w.to(torch.bfloat16).float()


@pytest.mark.parametrize("lengths", SINGLE_TENSOR_SCOPE_PARAMS["lengths"])
@pytest.mark.parametrize("dim", SINGLE_TENSOR_SCOPE_PARAMS["dim"])
@pytest.mark.parametrize("width", SINGLE_TENSOR_SCOPE_PARAMS["width"])
@pytest.mark.parametrize("silu,state_dtype", SINGLE_TENSOR_SCOPE_PARAMS["silu,state_dtype"])
def test_varlen_single_tensor(width, dim, lengths, silu, state_dtype):
    x, w, b, states, slots, has_init = _inputs(dim, width, lengths)
    states = states.to(state_dtype)  # bf16 values, so a float pool holds them exactly
    ref_states = states.float().clone()
    ref = _reference(x.float(), _wref(w), b.float(), ref_states, lengths, slots, has_init, silu)

    wt = causal_conv1d_prepare_weight(w)
    y = causal_conv1d_varlen(
        x, wt, _qsl(lengths), conv_states=states,
        cache_indices=torch.tensor(slots, dtype=torch.int32, device=DEVICE),
        has_initial_state=torch.tensor(has_init, dtype=torch.bool, device=DEVICE),
        bias=b, activation="silu" if silu else None,
    )
    torch.xpu.synchronize()
    torch.testing.assert_close(y.float(), ref, atol=ATOL, rtol=RTOL)
    torch.testing.assert_close(states.float(), ref_states, atol=0, rtol=0)


# A float state runs the 128-GRF short-tile kernel at width 3 and the 512-GRF
# one at widths 4 and 8.
@pytest.mark.parametrize("width", [3, 4, 8])
def test_varlen_float_state_keeps_old_taps(width):
    """A sequence shorter than width - 1 keeps some of its old taps; a float32
    pool must keep them exactly, though the convolution sees them rounded."""
    dim = 1024
    # Every length below width - 1, and one past it.
    lengths = list(range(1, width - 1)) + [width + 1]
    x, w, b, _, slots, _ = _inputs(dim, width, lengths)
    g = torch.Generator(device="cpu").manual_seed(1)
    nslots = max(8, 2 * len(lengths))
    states = (torch.randn(nslots, width - 1, dim, generator=g) * 0.5).to(DEVICE)
    exact_in_bf16 = torch.equal(states, states.to(torch.bfloat16).float())
    assert not exact_in_bf16, "the pool must hold values bf16 cannot"
    has_init = [True] * len(lengths)
    ref_states = states.clone()
    ref = _reference(x.float(), _wref(w), b.float(), ref_states, lengths, slots, has_init, True)
    y = causal_conv1d_varlen(
        x, causal_conv1d_prepare_weight(w), _qsl(lengths), conv_states=states,
        cache_indices=torch.tensor(slots, dtype=torch.int32, device=DEVICE),
        has_initial_state=torch.tensor(has_init, dtype=torch.bool, device=DEVICE), bias=b,
    )
    torch.xpu.synchronize()
    torch.testing.assert_close(y.float(), ref, atol=ATOL, rtol=RTOL)
    torch.testing.assert_close(states, ref_states, atol=0, rtol=0)


@pytest.mark.parametrize("lengths", THREE_SEGMENTS_SCOPE_PARAMS["lengths"])
@pytest.mark.parametrize("width", THREE_SEGMENTS_SCOPE_PARAMS["width"])
@pytest.mark.parametrize("fused_input", THREE_SEGMENTS_SCOPE_PARAMS["fused_input"])
def test_varlen_three_segments(width, fused_input, lengths):
    """KDA layout: q/k/v as three segments, either separate buffers or row-strided
    slices of one fused projection (which the op merges into one segment)."""
    hidden = 1024
    x, w, b, states, slots, has_init = _inputs(3 * hidden, width, lengths, bias=False)
    if fused_input:
        segs = list(x.split(hidden, dim=1))  # strided views of x
    else:
        segs = [s.contiguous() for s in x.split(hidden, dim=1)]
    ref_states = states.float().clone()
    ref = _reference(x.float(), _wref(w), None, ref_states, lengths, slots, has_init, True)

    wt = causal_conv1d_prepare_weight(list(w.split(hidden, dim=0)))
    ys = causal_conv1d_varlen(
        segs, wt, _qsl(lengths), conv_states=states,
        cache_indices=torch.tensor(slots, dtype=torch.int32, device=DEVICE),
        has_initial_state=torch.tensor(has_init, dtype=torch.bool, device=DEVICE),
    )
    torch.xpu.synchronize()
    assert len(ys) == 3 and all(t.is_contiguous() for t in ys)
    torch.testing.assert_close(torch.cat(ys, 1).float(), ref, atol=ATOL, rtol=RTOL)
    torch.testing.assert_close(states.float(), ref_states, atol=0, rtol=0)


# One batch per forward kernel: default, short-tile and long-sequence. 1024
# channels give each sub-group several channel blocks, so a kernel that keeps
# fewer blocks in flight than it owns runs more than one round.
@pytest.mark.parametrize("lengths", [[5, 40, 9], [1, 2, 1, 3, 1], [2, 1, 1600]])
def test_varlen_pad_slot_and_no_state(lengths):
    dim, width = 1024, 4
    x, w, b, states, slots, has_init = _inputs(dim, width, lengths)
    wt = causal_conv1d_prepare_weight(w)

    # pad: sequence 1 writes zero rows and leaves every slot untouched.
    slots[1] = -1
    before = states.clone()
    ref_states = states.float().clone()
    ref = _reference(x.float(), _wref(w), b.float(), ref_states, lengths, slots, has_init, True)
    y = causal_conv1d_varlen(
        x, wt, _qsl(lengths), conv_states=states,
        cache_indices=torch.tensor(slots, dtype=torch.int32, device=DEVICE),
        has_initial_state=torch.tensor(has_init, dtype=torch.bool, device=DEVICE), bias=b,
    )
    torch.xpu.synchronize()
    torch.testing.assert_close(y.float(), ref, atol=ATOL, rtol=RTOL)
    torch.testing.assert_close(states.float(), ref_states, atol=0, rtol=0)
    untouched = [s for s in range(states.size(0)) if s not in slots]
    assert torch.equal(states[untouched], before[untouched])

    # no pool: every sequence starts from zeros.
    n = len(lengths)
    ref = _reference(x.float(), _wref(w), b.float(), None, lengths, list(range(n)), [False] * n, True)
    y = causal_conv1d_varlen(x, wt, _qsl(lengths), bias=b)
    torch.xpu.synchronize()
    torch.testing.assert_close(y.float(), ref, atol=ATOL, rtol=RTOL)


# Fill for y rows a test expects the kernel to overwrite or leave alone.
UNWRITTEN = 7.0


def _row_slice(t, pad_bytes, fill):
    """t as the first t.size(1) columns of a tensor whose rows are pad_bytes longer."""
    if pad_bytes == 0:
        return t
    pad = pad_bytes // t.element_size()
    wide = torch.full((t.size(0), t.size(1) + pad), fill, dtype=t.dtype, device=t.device)
    wide[:, : t.size(1)] = t
    return wide[:, : t.size(1)]


def _run_single_token_batch(dim, lengths, rows, state, silu, bias, pads=(), pad_bytes=(0, 0),
                            y_split=None):
    """Runs a width-4, bf16-state batch with `rows` x rows (rows >= tokens) and
    checks y, the pool, every slot no live sequence owns, and the zero y rows
    past the last token. pad_bytes = (x, out) row padding: both as column slices of
    wider tensors. y_split = output segment widths: x is passed as column views
    of one tensor (one x segment), out as separate tensors (one y segment each)."""
    width = 4
    tokens = sum(lengths)
    x, w, b, states, slots, has_init = _inputs(dim, width, lengths + [rows - tokens], bias=bias)
    x = _row_slice(x, pad_bytes[0], 0.0)
    slots, has_init = slots[: len(lengths)], has_init[: len(lengths)]
    for i in pads:
        slots[i] = -1
    if state != "load_store":
        has_init = [False] * len(lengths)
    pool = None if state == "none" else states
    ref_states = None if pool is None else states.float().clone()
    before = states.clone()
    ref = _reference(x.float(), _wref(w), b.float() if bias else None, ref_states, lengths,
                     slots, has_init, silu)

    widths = [dim] if y_split is None else y_split
    assert sum(widths) == dim
    outs = [_row_slice(torch.full((rows, c), UNWRITTEN, dtype=torch.bfloat16, device=DEVICE),
                       pad_bytes[1], UNWRITTEN) for c in widths]
    cols = [sum(widths[:i]) for i in range(len(widths) + 1)]
    xs = [x[:, cols[i] : cols[i + 1]] for i in range(len(widths))]
    causal_conv1d_varlen(
        xs[0] if y_split is None else xs, causal_conv1d_prepare_weight(w), _qsl(lengths),
        conv_states=pool,
        cache_indices=torch.tensor(slots, dtype=torch.int32, device=DEVICE),
        has_initial_state=(torch.tensor(has_init, dtype=torch.bool, device=DEVICE)
                           if state == "load_store" else None),
        bias=b, activation="silu" if silu else None, out=outs[0] if y_split is None else outs,
    )
    torch.xpu.synchronize()
    out = torch.cat(outs, 1)
    torch.testing.assert_close(out[:tokens].float(), ref[:tokens], atol=ATOL, rtol=RTOL)
    assert torch.all(out[tokens:] == 0), "rows past the last token are not zero"
    if pool is not None:
        torch.testing.assert_close(states.float(), ref_states, atol=0, rtol=0)
        live = {s for s, n in zip(slots, lengths) if s != -1 and n > 0}
        untouched = [s for s in range(states.size(0)) if s not in live]
        assert torch.equal(states[untouched], before[untouched])


@pytest.mark.parametrize("batch", SINGLE_TOKEN_SCOPE_PARAMS["batch"])
@pytest.mark.parametrize("dim", SINGLE_TOKEN_SCOPE_PARAMS["dim"])
@pytest.mark.parametrize("state", SINGLE_TOKEN_SCOPE_PARAMS["state"])
@pytest.mark.parametrize("silu", SINGLE_TOKEN_SCOPE_PARAMS["silu"])
@pytest.mark.parametrize("bias", SINGLE_TOKEN_SCOPE_PARAMS["bias"])
def test_varlen_single_tokens(batch, dim, state, silu, bias):
    """One token per sequence: the single-token kernel's 8-row path. Every
    third sequence (from the second) is a pad slot: a zero row, no state."""
    pads = range(1, batch, 3)
    _run_single_token_batch(dim, [1] * batch, batch, state, silu, bias, pads)


# History, bias and exact sum of a conv whose taps cancel: a bf16 running sum
# loses the 1 (256 + 1 rounds to 256), and a bias added before the taps is lost
# in fp32 (2^24 + 1 rounds to 2^24).
CANCELLING_HISTORIES = {
    "taps": ([256.0, 1.0, -256.0], None),
    "bias": ([2.0**24, -(2.0**24), 0.0], 1.0),
}
# One token each (the single-token path), and an empty and a two-token sequence
# in the same number of rows (the per-row path).
CANCELLING_LENGTHS = {"single_tokens": [1] * 8, "not_all_one_token": [1] * 6 + [0, 2]}


@pytest.mark.parametrize("silu", [True, False])
@pytest.mark.parametrize("lengths", list(CANCELLING_LENGTHS))
@pytest.mark.parametrize("history", list(CANCELLING_HISTORIES))
def test_varlen_single_tokens_cancel_exactly(history, lengths, silu):
    """Unit weights, x = 0: each output is a sum of history taps and bias that
    the fp32 accumulator, with the bias added last, gets exactly."""
    dim, width = 64, 4
    taps = width - 1
    hist, bias = CANCELLING_HISTORIES[history]
    seqs = CANCELLING_LENGTHS[lengths]
    batch = len(seqs)
    states = torch.tensor(hist, device=DEVICE).view(1, taps, 1).expand(batch, taps, dim)
    states = states.to(torch.bfloat16).contiguous()
    x = torch.zeros(sum(seqs), dim, dtype=torch.bfloat16, device=DEVICE)
    w = torch.ones(dim, width, device=DEVICE)
    b = None if bias is None else torch.full((dim,), bias, dtype=torch.bfloat16, device=DEVICE)
    y = causal_conv1d_varlen(
        x, causal_conv1d_prepare_weight(w), _qsl(seqs), conv_states=states,
        cache_indices=torch.arange(batch, dtype=torch.int32, device=DEVICE),
        has_initial_state=torch.ones(batch, dtype=torch.bool, device=DEVICE),
        bias=b, activation="silu" if silu else None,
    )
    torch.xpu.synchronize()
    # Token t of a sequence sees history taps t.. and zero x rows.
    rows = [sum(hist[t:], 0.0 if bias is None else bias) for n in seqs for t in range(n)]
    exact = torch.tensor(rows, dtype=torch.float64).view(-1, 1).expand(-1, dim)
    if silu:
        exact = F.silu(exact)
    torch.testing.assert_close(y.double().cpu(), exact, atol=ATOL, rtol=RTOL)


# (x, out) row padding: a 64 B-aligned pitch, and a pitch that is not (unaligned y store).
STRIDED_PAD_BYTES = [(64, 64), (64, 16)]


@pytest.mark.parametrize("pad_bytes", STRIDED_PAD_BYTES)
@pytest.mark.parametrize("lengths", [[1] * 21, [1] * 6 + [0, 2] + [1] * 13])
def test_varlen_single_token_strided_rows(pad_bytes, lengths):
    """x and out as column slices of wider tensors: rows pitch apart, not dim."""
    _run_single_token_batch(1024, lengths, len(lengths), "load_store", True, True, pads=[3],
                            pad_bytes=pad_bytes)


@pytest.mark.parametrize("lengths", NOT_ALL_ONE_TOKEN_SCOPE_PARAMS["lengths"])
@pytest.mark.parametrize("state", NOT_ALL_ONE_TOKEN_SCOPE_PARAMS["state"])
@pytest.mark.parametrize("silu", NOT_ALL_ONE_TOKEN_SCOPE_PARAMS["silu"])
@pytest.mark.parametrize("bias", NOT_ALL_ONE_TOKEN_SCOPE_PARAMS["bias"])
def test_varlen_single_token_batch_not_all_one_token(lengths, state, silu, bias):
    """As many x rows as sequences, but empty, longer or missing tokens: the
    sub-groups holding them compute their own token rows. Sequence 3 is a pad slot."""
    seqs = NOT_ALL_ONE_TOKEN[lengths]
    _run_single_token_batch(1024, seqs, len(seqs), state, silu, bias, pads=[3])


# q, k, v widths of a GDN conv (Hq = Hk = 2, Hv = 6, head dim 128), and the
# smallest legal split: every 32-channel block is its own segment.
Y_SPLITS = {"gdn": [256, 256, 768], "one_block_each": [32, 32, 32]}


@pytest.mark.parametrize("pad_bytes", [(0, 0), (64, 16)])
@pytest.mark.parametrize("state", SINGLE_TOKEN_STATES)
@pytest.mark.parametrize("lengths", [[1] * 21, [1] * 6 + [0, 2] + [1] * 13, [0] * 20 + [21]])
@pytest.mark.parametrize("split", list(Y_SPLITS))
def test_varlen_single_token_three_y_segments(split, lengths, state, pad_bytes):
    """One x segment, three y segments: each channel block stores into its own
    segment, in both the single-token and the per-row path. (64, 16) pads the
    out rows to a pitch that is not 64 B-aligned."""
    widths = Y_SPLITS[split]
    _run_single_token_batch(sum(widths), lengths, len(lengths), state, True, True, pads=[3],
                            pad_bytes=pad_bytes, y_split=widths)


def _padded_pool(slots, taps, dim, slot_pad, tap_pad):
    """A [slots, taps, dim] view whose taps are tap_pad and whose slots are
    slot_pad elements further apart than packed, like vLLM's paged cache;
    returns it and the buffer under it."""
    tap = dim + tap_pad
    slot = taps * tap + slot_pad
    buf = (torch.randn(slots * slot) * 0.5).to(torch.bfloat16).to(DEVICE)
    return buf.as_strided((slots, taps, dim), (slot, tap, 1)), buf


@pytest.mark.parametrize("initial", ["mixed", "none"])
@pytest.mark.parametrize("lengths", [[1] * 21, [1] * 6 + [0, 2] + [1] * 13])
def test_varlen_single_token_padded_pool(lengths, initial):
    """Slot and tap pitches wider than packed (64 B and 16 B multiples): each
    sequence reads and writes only its own slot's taps, never the padding.
    initial = none: has_initial_state None, every sequence fresh."""
    dim, width = 1024, 4
    x, w, b, _, slots, flags = _inputs(dim, width, lengths)
    n = len(lengths)
    states, buf = _padded_pool(max(8, 2 * n), width - 1, dim, slot_pad=40, tap_pad=8)
    slots = slots[:n]
    slots[3] = -1
    flags = flags[:n] if initial == "mixed" else [False] * n
    before = buf.clone()
    ref_states = states.float().clone()
    ref = _reference(x.float(), _wref(w), b.float(), ref_states, lengths, slots, flags, True)
    y = causal_conv1d_varlen(
        x, causal_conv1d_prepare_weight(w), _qsl(lengths), conv_states=states,
        cache_indices=torch.tensor(slots, dtype=torch.int32, device=DEVICE),
        has_initial_state=(torch.tensor(flags, dtype=torch.bool, device=DEVICE)
                           if initial == "mixed" else None),
        bias=b,
    )
    torch.xpu.synchronize()
    tokens = sum(lengths)
    torch.testing.assert_close(y[:tokens].float(), ref[:tokens], atol=ATOL, rtol=RTOL)
    torch.testing.assert_close(states.float(), ref_states, atol=0, rtol=0)
    in_pool = torch.zeros(buf.numel(), dtype=torch.bool, device=DEVICE)
    in_pool.as_strided(states.shape, states.stride()).fill_(True)
    assert torch.equal(buf[~in_pool], before[~in_pool]), "the pool padding was written"


def test_varlen_single_token_batch_cut_off_by_num_tokens():
    """num_tokens == batch below query_start_loc[-1]: the per-row path writes no
    row at or past num_tokens, and the cut-off last sequence keeps its state."""
    dim, width = 1024, 4
    lengths = [1] * 6 + [0, 1, 1, 4]  # 10 sequences, 12 tokens; num_tokens = 10
    rows = len(lengths)
    x, w, b, states, slots, has_init = _inputs(dim, width, lengths)
    slots, has_init = slots[: len(lengths)], has_init[: len(lengths)]
    ref_states = states.float().clone()
    ref = _reference(x.float(), _wref(w), b.float(), ref_states, lengths, slots, has_init, True)
    before = states.clone()
    canary = torch.full((sum(lengths), dim), UNWRITTEN, dtype=torch.bfloat16, device=DEVICE)
    causal_conv1d_varlen(
        x, causal_conv1d_prepare_weight(w), _qsl(lengths), conv_states=states,
        cache_indices=torch.tensor(slots, dtype=torch.int32, device=DEVICE),
        has_initial_state=torch.tensor(has_init, dtype=torch.bool, device=DEVICE), bias=b,
        num_tokens=rows, out=canary[:rows],
    )
    torch.xpu.synchronize()
    torch.testing.assert_close(canary[:rows].float(), ref[:rows], atol=ATOL, rtol=RTOL)
    assert torch.all(canary[rows:] == UNWRITTEN)
    for i, n in enumerate(lengths[:-1]):
        if n > 0:
            torch.testing.assert_close(states[slots[i]].float(), ref_states[slots[i]], atol=0, rtol=0)
    assert torch.equal(states[slots[-1]], before[slots[-1]])


def test_kda_single_tokens_from_one_projection():
    """KDA decodes whose q, k, v are column views of one projection: one x
    segment, so the single-token kernel stores into the three outputs."""
    hidden, width, batch = 1024, 4, 21
    lengths = [1] * batch
    x, _, _, states, slots, has_init = _inputs(3 * hidden, width, lengths, slots_total=64, bias=False)
    g = torch.Generator(device="cpu").manual_seed(7)
    ws = [(torch.randn(hidden, width, generator=g) * 0.4).to(DEVICE) for _ in range(3)]
    q, k, v = x.split(hidden, dim=1)
    ref_states = states.float().clone()
    ref = _reference(
        x.float(), _wref(torch.cat(ws, 0)), None, ref_states, lengths, slots, has_init, True
    )
    out = kda_causal_conv1d(
        q, k, v, states, *ws, 0, batch, 0,
        torch.tensor(has_init, dtype=torch.bool, device=DEVICE),
        _qsl(lengths), None, torch.tensor(slots, dtype=torch.int32, device=DEVICE),
        None, None, None, None, batch,
    )
    torch.xpu.synchronize()
    torch.testing.assert_close(torch.cat(out, 1).float(), ref, atol=ATOL, rtol=RTOL)
    torch.testing.assert_close(states.float(), ref_states, atol=0, rtol=0)


# num_tokens below query_start_loc[-1] breaks the documented bound. Every
# output row inside num_tokens must still come out right, the cut-off
# sequence's rows included (they only need x rows below num_tokens), nothing may
# be written past num_tokens rows, and a sequence that does not end by
# num_tokens (cut off, or starting past it) must leave its slot as it was.
# The batches run the default, short-tile (with a multi-round sequence lookup)
# and long-sequence kernels.
@pytest.mark.parametrize("lengths", [[5, 40, 9, 30, 2], MANY_SHORT_SEQUENCES, [1100, 2000, 8]])
def test_varlen_num_tokens_below_last_offset(lengths):
    dim, width = 1024, 4
    x, w, b, states, slots, has_init = _inputs(dim, width, lengths)
    starts = [sum(lengths[:i]) for i in range(len(lengths))]
    rows = sum(lengths) // 2
    inside = [i for i, n in enumerate(lengths) if starts[i] + n <= rows]
    outside = [i for i in range(len(lengths)) if i not in inside]
    assert inside and any(starts[i] < rows for i in outside)  # one sequence is cut off
    ref_states = states.float().clone()
    ref = _reference(x.float(), _wref(w), b.float(), ref_states, lengths, slots, has_init, True)
    before = states.clone()
    canary = torch.full((sum(lengths), dim), 7.0, dtype=torch.bfloat16, device=DEVICE)
    causal_conv1d_varlen(
        x, causal_conv1d_prepare_weight(w), _qsl(lengths), conv_states=states,
        cache_indices=torch.tensor(slots, dtype=torch.int32, device=DEVICE),
        has_initial_state=torch.tensor(has_init, dtype=torch.bool, device=DEVICE), bias=b,
        num_tokens=rows, out=canary[:rows],
    )
    torch.xpu.synchronize()
    torch.testing.assert_close(canary[:rows].float(), ref[:rows], atol=ATOL, rtol=RTOL)
    assert torch.all(canary[rows:] == 7.0)
    for i in inside:
        torch.testing.assert_close(states[slots[i]].float(), ref_states[slots[i]], atol=0, rtol=0)
    for i in outside:
        assert torch.equal(states[slots[i]], before[slots[i]])


# A negative slot that is not the pad slot id.
NEGATIVE_SLOT = PAD_SLOT_ID - 1
# Slots on each side of a pool view, enough to hold NEGATIVE_SLOT and slot
# num_slots: an out-of-range slot that reached memory would read or write them.
GUARD_SLOTS = -NEGATIVE_SLOT


def _guarded_pool(states, num_slots, state_dtype):
    """A buffer of num_slots + 2 * GUARD_SLOTS slots and the num_slots view in its middle."""
    pool = states[: num_slots + 2 * GUARD_SLOTS].to(state_dtype).contiguous()
    return pool, pool[GUARD_SLOTS : GUARD_SLOTS + num_slots]


def _guards_untouched(pool, before, num_slots):
    outside = list(range(GUARD_SLOTS)) + list(range(GUARD_SLOTS + num_slots, pool.size(0)))
    return torch.equal(pool[outside], before[outside])


def _out_of_range_slots(num_slots, batch):
    """Distinct pool slots for batch sequences, with sequence 1 given slot num_slots
    and sequence 3 a negative one; also returns the indices of those two."""
    slots = random.Random(0).sample(range(num_slots), batch)
    slots[1], slots[3] = num_slots, NEGATIVE_SLOT
    return slots, [1, 3]


# Batches for the out-of-range slot test. With a bf16 pool and as many rows as
# sequences, width 4 runs the single-token kernel: all single tokens take its
# in-place path, a ragged batch its per-row path (sequence 3 has two tokens).
OUT_OF_RANGE_SLOT_LENGTHS = {
    "varlen": [5, 7, 3, 9, 4],
    "single_tokens": [1] * 16,
    "single_tokens_ragged": [1, 1, 0, 2] + [1] * 12,
}


# A slot that is negative or not below conv_states.size(0) is treated as padding:
# zero rows and no state read or write. The pool is a view into a larger buffer,
# whose slots on either side must come out untouched.
@pytest.mark.parametrize("state_dtype", STATE_DTYPES)
@pytest.mark.parametrize("lengths", list(OUT_OF_RANGE_SLOT_LENGTHS))
def test_varlen_out_of_range_slot_is_pad(lengths, state_dtype):
    lengths = OUT_OF_RANGE_SLOT_LENGTHS[lengths]
    dim, width, num_slots = 64, 4, len(lengths) + 1
    x, w, b, states, _, _ = _inputs(dim, width, lengths, slots_total=num_slots + 2 * GUARD_SLOTS)
    slots, bad = _out_of_range_slots(num_slots, len(lengths))
    pool, view = _guarded_pool(states, num_slots, state_dtype)
    before = pool.clone()
    has_init = [True] * len(lengths)
    ref_states = view.float().clone()
    ref_slots = [PAD_SLOT_ID if i in bad else s for i, s in enumerate(slots)]
    ref = _reference(
        x.float(), _wref(w), b.float(), ref_states, lengths, ref_slots, has_init, True
    )
    y = causal_conv1d_varlen(
        x, causal_conv1d_prepare_weight(w), _qsl(lengths), conv_states=view,
        cache_indices=torch.tensor(slots, dtype=torch.int32, device=DEVICE),
        has_initial_state=torch.tensor(has_init, dtype=torch.bool, device=DEVICE), bias=b,
    )
    torch.xpu.synchronize()
    torch.testing.assert_close(y.float(), ref, atol=ATOL, rtol=RTOL)
    torch.testing.assert_close(view.float(), ref_states, atol=0, rtol=0)
    assert _guards_untouched(pool, before, num_slots)


# query_start_loc vectors outside the contract, with num_tokens. A sequence b
# with qsl[b] < 0, qsl[b + 1] < qsl[b] or qsl[b] > num_tokens is skipped; one
# ending past num_tokens writes its rows below num_tokens and keeps its slot.
# Rows from qsl[batch] to num_tokens are zeros.
BAD_QUERY_START_LOC = {
    "not_monotone": ([0, 8, 4, 12], 12),  # sequence 1 ends before it starts
    "negative_entry": ([0, 4, -8, 16, 20], 20),  # sequences 1 and 2 skipped
    "nonzero_first_entry": ([4, 12, 20], 20),  # rows below 4 are not written
    "entries_past_num_tokens": ([0, 8, 30, 40], 16),  # 1 cut off, 2 past the end
    "last_entry_below_num_tokens": ([0, 5, 9], 20),  # rows 9..19 are zeros
    # The last sequence skipped: rows past qsl[batch] are still zeros.
    "negative_last_start_last_entry_below_num_tokens": ([-1, 3], 8),  # rows 3..7
    "short_tiles_skipped_last_sequence": ([0, 2, -1, 3], 12),  # rows 3..11
    # Fewer than 8 rows per sequence: the short-tile kernel; rows 5..11 are zeros.
    "short_tiles_last_entry_below_num_tokens": ([0, 2, 3, 5], 12),
    # As many rows as sequences: the single-token kernel.
    "single_tokens_negative_first_entry": ([-2, 1, 2, 3], 3),  # sequence 0 skipped
    "single_tokens_entries_past_num_tokens": ([0, 1, 5, 6], 3),  # 1 cut off, 2 past the end
    "single_tokens_last_entry_below_num_tokens": ([0, 1] + [2] * 8, 9),  # rows 2..8 are zeros
}
# Output rows past num_tokens; GUARD_SLOTS pool slots follow the view the op is given.
GUARD_ROWS = 8
CANARY = 7.0


# Extra out columns: 0 gives a 64 B-aligned out pitch, 8 one that is not (unaligned y store).
OUT_PAD_COLS = [0, 8]


@pytest.mark.parametrize("out_pad_cols", OUT_PAD_COLS)
@pytest.mark.parametrize("case", list(BAD_QUERY_START_LOC))
def test_varlen_out_of_range_query_start_loc(case, out_pad_cols):
    """No write leaves the in-range sequences' rows and slots: skipped
    sequences, guard slots and rows no sequence owns stay as they were (rows
    from qsl[batch] to num_tokens are zeros), and the in-range sequences match
    the reference. out may be a column slice of a wider tensor."""
    qsl, rows = BAD_QUERY_START_LOC[case]
    dim, width = 64, 4
    taps = width - 1
    batch = len(qsl) - 1
    g = torch.Generator(device="cpu").manual_seed(3)
    x = (torch.randn(rows, dim, generator=g) * 0.5).to(torch.bfloat16).to(DEVICE)
    w = (torch.randn(dim, width, generator=g) * 0.4).to(DEVICE)
    b = (torch.randn(dim, generator=g) * 0.1).to(torch.bfloat16).to(DEVICE)
    pool = (torch.randn(batch + GUARD_SLOTS, taps, dim, generator=g) * 0.5).to(torch.bfloat16)
    pool = pool.to(DEVICE)
    slots = list(reversed(range(batch)))
    before = pool.clone()

    xf, wf, bf = x.float(), _wref(w), b.float()
    ref = torch.zeros(rows, dim, device=DEVICE)
    owners = torch.zeros(rows, dtype=torch.int32)
    committed = {}
    for i in range(batch):
        start, end = qsl[i], qsl[i + 1]
        if start < 0 or end < start or start > rows:
            continue  # skipped
        kept = min(end, rows)
        xx = torch.cat([before[slots[i]].float(), xf[start:kept]], 0)
        n = kept - start
        acc = sum(xx[k : k + n] * wf[:, k] for k in range(width)) + bf
        ref[start:kept] = F.silu(acc)
        owners[start:kept] += 1
        if end <= rows and n > 0:
            committed[slots[i]] = xx[-taps:]

    wide = torch.full((rows + GUARD_ROWS, dim + out_pad_cols), CANARY, dtype=torch.bfloat16,
                      device=DEVICE)
    canary = wide[:, :dim]
    causal_conv1d_varlen(
        x, causal_conv1d_prepare_weight(w),
        torch.tensor(qsl, dtype=torch.int32, device=DEVICE), conv_states=pool[:batch],
        cache_indices=torch.tensor(slots, dtype=torch.int32, device=DEVICE),
        has_initial_state=torch.ones(batch, dtype=torch.bool, device=DEVICE), bias=b,
        num_tokens=rows, out=canary[:rows],
    )
    torch.xpu.synchronize()
    assert torch.all(wide[:, dim:] == CANARY), "a store left the out columns"
    # Rows two sequences overlap on are unspecified; every other row is checked.
    owned = (owners == 1).to(DEVICE)
    past_last = torch.arange(rows) >= max(qsl[-1], 0)
    unowned = ((owners == 0) & ~past_last).to(DEVICE)
    zeroed = ((owners == 0) & past_last).to(DEVICE)
    torch.testing.assert_close(canary[:rows][owned].float(), ref[owned], atol=ATOL, rtol=RTOL)
    assert torch.all(canary[:rows][unowned] == CANARY)
    assert torch.all(canary[:rows][zeroed] == 0)
    assert torch.all(canary[rows:] == CANARY)
    for s in range(pool.size(0)):
        if s in committed:
            torch.testing.assert_close(pool[s].float(), committed[s], atol=0, rtol=0)
        else:
            assert torch.equal(pool[s], before[s]), f"slot {s} was written"


# Offsets that are not non-decreasing, with as many rows as sequences (the
# single-token kernel). The outputs are unspecified; no write may land past
# num_tokens or outside the given pool.
UNORDERED_SINGLE_TOKEN_QUERY_START_LOC = {
    "negative_middle_entry": [0, 1, -2, 3, 4],
    "end_before_start": [0, 1, 3, 2, 4],
    "descending": [0, 3, 2, 1, 4],
}


@pytest.mark.parametrize("case", list(UNORDERED_SINGLE_TOKEN_QUERY_START_LOC))
def test_varlen_single_token_unordered_query_start_loc_stays_in_bounds(case):
    qsl = UNORDERED_SINGLE_TOKEN_QUERY_START_LOC[case]
    dim, width = 64, 4
    batch = rows = len(qsl) - 1
    x, w, b, states, _, _ = _inputs(dim, width, [1] * rows, slots_total=batch + GUARD_SLOTS)
    before = states.clone()
    canary = torch.full((rows + GUARD_ROWS, dim), CANARY, dtype=torch.bfloat16, device=DEVICE)
    causal_conv1d_varlen(
        x, causal_conv1d_prepare_weight(w),
        torch.tensor(qsl, dtype=torch.int32, device=DEVICE), conv_states=states[:batch],
        cache_indices=torch.arange(batch, dtype=torch.int32, device=DEVICE),
        has_initial_state=torch.ones(batch, dtype=torch.bool, device=DEVICE), bias=b,
        num_tokens=rows, out=canary[:rows],
    )
    torch.xpu.synchronize()
    assert torch.all(canary[rows:] == CANARY)
    assert torch.equal(states[batch:], before[batch:])


@pytest.mark.parametrize("state_dtype", UPDATE_SCOPE_PARAMS["state_dtype"])
@pytest.mark.parametrize("width", UPDATE_SCOPE_PARAMS["width"])
@pytest.mark.parametrize("batch", UPDATE_SCOPE_PARAMS["batch"])
@pytest.mark.parametrize("segments", UPDATE_SCOPE_PARAMS["segments"])
def test_update(width, batch, segments, state_dtype):
    dim = 3 * 512
    x, w, b, states, slots, _ = _inputs(dim, width, [1] * batch, slots_total=2 * batch + 4)
    states = states.to(state_dtype)
    ref_states = states.float().clone()
    ref = _reference(x.float(), _wref(w), b.float(), ref_states, [1] * batch, slots, [True] * batch, True)

    wt = causal_conv1d_prepare_weight(w)
    # At batch 1, contiguous() keeps the split views (size-1 rows are
    # contiguous), so this also covers merging adjacent single-row segments.
    xin = x if segments == 1 else [s.contiguous() for s in x.split(dim // 3, dim=1)]
    y = causal_conv1d_varlen_update(
        xin, states, wt, conv_state_indices=torch.tensor(slots, dtype=torch.int32, device=DEVICE),
        bias=b,
    )
    torch.xpu.synchronize()
    y = y if segments == 1 else torch.cat(y, 1)
    torch.testing.assert_close(y.float(), ref, atol=ATOL, rtol=RTOL)
    torch.testing.assert_close(states.float(), ref_states, atol=0, rtol=0)


# As test_varlen_out_of_range_slot_is_pad, for the decode step: an out-of-range
# slot writes a zero output row and no state, while a pad slot (sequence 4)
# writes neither output nor state.
# With a bf16 pool, width 4 runs the update kernel below batch 16 and the
# single-token kernel from 16 on (batch 17 leaves a one-row sub-group); width 3
# at batch 20 runs the update kernel with several sequences per sub-group. From
# batch 14 on, sequence 13 adds a rejected slot in a group without a pad.
@pytest.mark.parametrize("state_dtype", STATE_DTYPES)
@pytest.mark.parametrize("batch,width", [(5, 4), (15, 4), (16, 4), (17, 4), (20, 4), (20, 3)])
def test_update_out_of_range_slot_writes_zero_row(batch, width, state_dtype):
    dim = 64
    num_slots = batch + 1
    pad = 4
    x, w, b, states, _, _ = _inputs(
        dim, width, [1] * batch, slots_total=num_slots + 2 * GUARD_SLOTS
    )
    slots, bad = _out_of_range_slots(num_slots, batch)
    slots[pad] = PAD_SLOT_ID
    if batch > 13:
        slots[13] = num_slots + 1
        bad.append(13)
    good = [i for i in range(batch) if i not in bad and i != pad]
    pool, view = _guarded_pool(states, num_slots, state_dtype)
    before = pool.clone()
    ref_states = view.float().clone()
    ref_slots = [PAD_SLOT_ID if i in bad else s for i, s in enumerate(slots)]
    ref = _reference(
        x.float(), _wref(w), b.float(), ref_states, [1] * batch, ref_slots, [True] * batch, True
    )
    canary = torch.full((batch, dim), CANARY, dtype=torch.bfloat16, device=DEVICE)
    causal_conv1d_varlen_update(
        x, view, causal_conv1d_prepare_weight(w),
        conv_state_indices=torch.tensor(slots, dtype=torch.int32, device=DEVICE), bias=b,
        out=canary,
    )
    torch.xpu.synchronize()
    torch.testing.assert_close(canary[good].float(), ref[good], atol=ATOL, rtol=RTOL)
    assert torch.all(canary[bad] == 0)
    assert torch.all(canary[pad] == CANARY)
    torch.testing.assert_close(view.float(), ref_states, atol=0, rtol=0)
    assert _guards_untouched(pool, before, num_slots)


# Pad ids of the route test: the default -1, and an id past the pool, which a
# kernel that treated only negative slots as pads would address.
UPDATE_SLOTS = {"indices": None, "indices_with_pads": -1, "pad_past_pool": "past", "none": None}


@pytest.mark.parametrize("silu,bias", UPDATE_ROUTE_SCOPE_PARAMS["silu,bias"])
@pytest.mark.parametrize("state_dtype", UPDATE_ROUTE_SCOPE_PARAMS["state_dtype"])
@pytest.mark.parametrize("slots_kind", UPDATE_ROUTE_SCOPE_PARAMS["slots_kind"])
@pytest.mark.parametrize("batch", UPDATE_ROUTE_SCOPE_PARAMS["batch"])
def test_update_single_token_route(batch, slots_kind, state_dtype, silu, bias):
    """Width-4 updates on both sides of the single-token route (an fp32 state
    stays on the update kernel): a pad slot writes neither its out row nor any
    state, and no conv_state_indices means sequence b uses slot b."""
    dim, width = 3 * 512, 4
    nslots = 2 * batch + 4
    x, w, b, states, slots, _ = _inputs(dim, width, [1] * batch, slots_total=nslots, bias=bias)
    if slots_kind == "none":
        slots = list(range(batch))
    pad_kind = UPDATE_SLOTS[slots_kind]
    pad = nslots + 5 if pad_kind == "past" else -1
    pads = {0, 9, batch - 1} if pad_kind is not None else set()
    for i in pads:
        slots[i] = pad
    states = states.to(state_dtype)
    ref_states = states.float().clone()
    ref = _reference(
        x.float(), _wref(w), None if b is None else b.float(), ref_states, [1] * batch, slots,
        [True] * batch, silu, pad,
    )
    out = torch.full_like(x, UNWRITTEN)
    indices = None if slots_kind == "none" else torch.tensor(slots, dtype=torch.int32, device=DEVICE)
    causal_conv1d_varlen_update(
        x, states, causal_conv1d_prepare_weight(w), conv_state_indices=indices, bias=b,
        activation="silu" if silu else None, pad_slot_id=pad, out=out,
    )
    torch.xpu.synchronize()
    live = [i for i in range(batch) if i not in pads]
    torch.testing.assert_close(out[live].float(), ref[live], atol=ATOL, rtol=RTOL)
    assert torch.all(out[sorted(pads)] == UNWRITTEN), "a pad sequence wrote its out row"
    torch.testing.assert_close(states.float(), ref_states, atol=0, rtol=0)


@pytest.mark.skipif(
    not hasattr(torch.xpu, "XPUGraph"), reason="torch.xpu graph capture unavailable"
)
@pytest.mark.parametrize("widths", [(5120,), (2048, 3072), (1024, 1024, 3072)])
@pytest.mark.parametrize("with_history_flags", [False, True])
def test_short_prefill_outputs_graph_replay(widths, with_history_flags):
    lengths = [2] * 16
    split = len(widths) > 1
    dim = sum(widths)
    x, w, bias, initial, slots, flags = _inputs(dim, 4, lengths)
    proj = torch.empty((sum(lengths), dim + widths[-1]), dtype=x.dtype, device=DEVICE)
    proj[:, :dim].copy_(x)
    xs = proj[:, :dim].split(widths, dim=1) if split else proj[:, :dim]
    states = torch.empty((2 * initial.size(0), 3, dim), dtype=x.dtype, device=DEVICE)[
        ::2
    ]
    slots[-1] = -1
    indices = torch.tensor(slots, dtype=torch.int32, device=DEVICE)
    has_init = torch.tensor(flags, device=DEVICE) if with_history_flags else None
    offsets = _qsl(lengths)
    wt = causal_conv1d_prepare_weight(w)

    def run():
        return causal_conv1d_varlen(
            xs,
            wt,
            offsets,
            conv_states=states,
            cache_indices=indices,
            has_initial_state=has_init,
            bias=bias,
        )

    states.copy_(initial)
    side = torch.xpu.Stream()
    side.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(side):
        run()
    torch.xpu.current_stream().wait_stream(side)
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph, stream=side):
        out = run()
    ys = out if split else [out]

    for lens in (lengths, [0, 9, 1, 1, 1, 0, 2, 2] + [2] * 5 + [1] * 3):
        offsets.copy_(_qsl(lens))
        states.copy_(initial)
        for y in ys:
            y.fill_(UNWRITTEN)
        graph.replay()
        ref_state = initial.float()
        ref = _reference(
            x.float(),
            _wref(w),
            bias.float(),
            ref_state,
            lens,
            slots,
            flags if with_history_flags else [False] * len(lens),
            True,
        )
        actual = torch.cat(ys, dim=1)
        valid = sum(lens)
        torch.testing.assert_close(
            actual[:valid].float(), ref[:valid], atol=ATOL, rtol=RTOL
        )
        assert torch.count_nonzero(actual[valid:]).item() == 0
        torch.testing.assert_close(states.float(), ref_state, atol=0, rtol=0)


@pytest.mark.parametrize(
    "widths,lengths,with_state,short_grid",
    [
        ((5120,), [1], True, False),
        ((5120,), [2], True, True),
        ((5120,), [7] + [8] * 15, True, True),
        ((5120,), [8] * 16, True, False),
        ((5120,), [2] * 17, True, False),
        ((480,), [2], True, False),
        ((512,), [2], True, True),
        ((544,), [2], True, True),  # one active subgroup in the last work-group
        ((544,), [2], False, True),
        ((320, 224), [2], True, True),
        ((320, 224), [2], False, True),
        ((8192,), [7] + [8] * 15, True, True),  # 256 groups before splitting
        ((8224,), [7] + [8] * 15, True, False),
    ],
)
def test_short_prefill_dispatch_edges(widths, lengths, with_state, short_grid):
    x, w, bias, states, slots, flags = _inputs(sum(widths), 4, lengths)
    xs = x.split(widths, dim=1) if len(widths) > 1 else x
    ref_states = states.float() if with_state else None
    ref = _reference(
        x.float(), _wref(w), bias.float(), ref_states, lengths, slots, flags, True
    )
    wt = causal_conv1d_prepare_weight(w)
    starts = _qsl(lengths)
    ids = torch.tensor(slots, dtype=torch.int32, device=DEVICE)
    init = torch.tensor(flags, device=DEVICE)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.XPU]
    ) as prof:
        y = causal_conv1d_varlen(
            xs,
            wt,
            starts,
            states if with_state else None,
            ids,
            init if with_state else None,
            bias,
        )
        torch.xpu.synchronize()
    names = [e.name for e in prof.events() if "CausalConv1d" in e.name]
    assert len(names) == 1, names
    assert ("ShortGridKernel" in names[0]) == short_grid, names
    actual = torch.cat(y, dim=1) if len(widths) > 1 else y
    torch.testing.assert_close(actual.float(), ref, atol=ATOL, rtol=RTOL)
    if with_state:
        torch.testing.assert_close(states.float(), ref_states, atol=0, rtol=0)


@pytest.mark.skipif(
    not hasattr(torch.xpu, "XPUGraph"), reason="torch.xpu graph capture unavailable"
)
@pytest.mark.parametrize("batch", [15, 16])
def test_update_graph_replay(batch):
    """Width-4 bf16 updates on both sides of the single-token route capture in
    an XPU graph: after x, the state pool and the slot ids are rewritten in
    place, a replay matches an eager run on the same inputs bit-exactly."""
    dim, width = 3 * 512, 4
    x, w, b, initial, slots, _ = _inputs(
        dim, width, [1] * batch, slots_total=2 * batch + 4
    )
    slots[3] = -1
    indices = torch.tensor(slots, dtype=torch.int32, device=DEVICE)
    wt = causal_conv1d_prepare_weight(w)

    def run(states, out):
        causal_conv1d_varlen_update(
            x,
            states,
            wt,
            conv_state_indices=indices,
            bias=b,
            activation="silu",
            out=out,
        )

    side = torch.xpu.Stream()
    side.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(side):
        run(initial.clone(), torch.empty_like(x))
    torch.xpu.current_stream().wait_stream(side)
    graph_states, graph_out = initial.clone(), torch.empty_like(x)
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph, stream=side):
        run(graph_states, graph_out)

    for step in range(2):
        if step:
            x.mul_(-0.75)
            initial.mul_(0.5)
            indices.copy_(indices.roll(1))
        graph_states.copy_(initial)
        graph_out.fill_(UNWRITTEN)
        graph.replay()
        torch.xpu.synchronize()
        eager_states, eager_out = initial.clone(), torch.full_like(x, UNWRITTEN)
        run(eager_states, eager_out)
        torch.xpu.synchronize()
        assert not torch.equal(graph_states, initial), (
            "the replay did not update the state"
        )
        assert torch.equal(graph_out, eager_out)
        assert torch.equal(graph_states, eager_states)


@pytest.mark.parametrize("batch", [15, 16, 17])
def test_update_one_x_three_outputs(batch):
    """Width-4 bf16-state update with x given as adjacent views of one buffer
    (one input segment) and a separate output per view (three segments)."""
    dim, width = 3 * 512, 4
    x, w, b, states, slots, _ = _inputs(dim, width, [1] * batch, slots_total=2 * batch + 4)
    ref_states = states.float().clone()
    ref = _reference(x.float(), _wref(w), b.float(), ref_states, [1] * batch, slots, [True] * batch, True)
    y = causal_conv1d_varlen_update(
        list(x.split(dim // 3, dim=1)), states, causal_conv1d_prepare_weight(w),
        conv_state_indices=torch.tensor(slots, dtype=torch.int32, device=DEVICE), bias=b,
    )
    torch.xpu.synchronize()
    assert len(y) == 3 and all(t.is_contiguous() for t in y)
    torch.testing.assert_close(torch.cat(y, 1).float(), ref, atol=ATOL, rtol=RTOL)
    torch.testing.assert_close(states.float(), ref_states, atol=0, rtol=0)


def test_prefill_then_decode_matches_one_pass():
    """A prefill that commits state, then decode steps, equals one long fresh conv."""
    dim, width, n_pre, n_dec = 512, 4, 37, 5
    x, w, b, _, _, _ = _inputs(dim, width, [n_pre + n_dec])
    wt = causal_conv1d_prepare_weight(w)
    full = causal_conv1d_varlen(x, wt, _qsl([n_pre + n_dec]), bias=b)

    states = torch.zeros(4, width - 1, dim, dtype=torch.bfloat16, device=DEVICE)
    slot = torch.tensor([2], dtype=torch.int32, device=DEVICE)
    parts = [
        causal_conv1d_varlen(
            x[:n_pre], wt, _qsl([n_pre]), conv_states=states, cache_indices=slot,
            has_initial_state=torch.tensor([False], device=DEVICE), bias=b,
        )
    ]
    for t in range(n_pre, n_pre + n_dec):
        parts.append(causal_conv1d_varlen_update(x[t : t + 1], states, wt, slot, bias=b))
    torch.xpu.synchronize()
    torch.testing.assert_close(torch.cat(parts, 0).float(), full.float(), atol=ATOL, rtol=RTOL)


@pytest.mark.parametrize("max_prefill_len", KDA_SCOPE_PARAMS["max_prefill_len"])
@pytest.mark.parametrize("num_decodes,num_prefills", KDA_SCOPE_PARAMS["num_decodes,num_prefills"])
@pytest.mark.parametrize("prepared", KDA_SCOPE_PARAMS["prepared"])
def test_kda_causal_conv1d(num_decodes, num_prefills, prepared, max_prefill_len):
    """vLLM-call-compatible KDA wrapper: decodes first, then prefills, one pool."""
    hidden, width = 1024, 4
    rng = random.Random(1)
    lengths = [1] * num_decodes + [rng.randint(2, max_prefill_len) for _ in range(num_prefills)]
    x, _, _, states, slots, has_init = _inputs(3 * hidden, width, lengths, slots_total=64, bias=False)
    g = torch.Generator(device="cpu").manual_seed(7)
    ws = [(torch.randn(hidden, width, generator=g) * 0.4).to(DEVICE) for _ in range(3)]
    q, k, v = (s.contiguous() for s in x.split(hidden, dim=1))
    T = sum(lengths)

    ref_states = states.float().clone()
    ref = _reference(
        x.float(), _wref(torch.cat(ws, 0)), None, ref_states, lengths, slots, has_init, True
    )
    out = kda_causal_conv1d(
        q, k, v, states, *ws,
        num_prefills, num_decodes, 0,
        torch.tensor(has_init, dtype=torch.bool, device=DEVICE),
        _qsl(lengths), None, torch.tensor(slots, dtype=torch.int32, device=DEVICE),
        None, None, None, None, T,
        conv_weight_tap_major=causal_conv1d_prepare_weight(ws) if prepared else None,
    )
    torch.xpu.synchronize()
    torch.testing.assert_close(torch.cat(out, 1).float(), ref, atol=ATOL, rtol=RTOL)
    torch.testing.assert_close(states.float(), ref_states, atol=0, rtol=0)


# kda_causal_conv1d with non_spec_query_start_loc[batch] != num_actual_tokens.
# The pool is a view in front of guard slots that must stay untouched.
KDA_GUARD_SLOTS = 2


def _kda_offset_mismatch(lengths, num_actual_tokens):
    """Runs the wrapper; returns (out, ref, states, ref_states, guard, guard_before).

    The reference cuts the sequences at num_actual_tokens; a sequence that ends
    past it keeps its old state.
    """
    hidden, width = 64, 4
    rows = max(sum(lengths), num_actual_tokens)
    pool_slots = 2 * len(lengths)
    x, _, _, pool, slots, has_init = _inputs(3 * hidden, width, lengths, slots_total=pool_slots,
                                             bias=False)
    if rows > x.size(0):  # x rows past the last sequence, inside num_actual_tokens
        g = torch.Generator(device="cpu").manual_seed(3)
        extra = (torch.randn(rows - x.size(0), x.size(1), generator=g) * 0.5).to(x)
        x = torch.cat([x, extra], 0)
    full = torch.cat([pool, torch.randn_like(pool[:KDA_GUARD_SLOTS])], 0)
    states, guard = full[:pool_slots], full[pool_slots:]
    guard_before = guard.clone()
    g = torch.Generator(device="cpu").manual_seed(7)
    ws = [(torch.randn(hidden, width, generator=g) * 0.4).to(DEVICE) for _ in range(3)]
    q, k, v = (t.contiguous() for t in x.split(hidden, dim=1))
    starts = [sum(lengths[:i]) for i in range(len(lengths))]
    kept = [max(0, min(n, num_actual_tokens - s)) for s, n in zip(starts, lengths)]
    ref_states = states.float().clone()
    ref = _reference(x[:num_actual_tokens].float(), _wref(torch.cat(ws, 0)), None, ref_states,
                     kept, slots, has_init, True)
    for i, n in enumerate(kept):
        if n < lengths[i]:
            ref_states[slots[i]] = states[slots[i]].float()
    # Leave NaN in freed device memory of the outputs' size, so rows the kernel
    # skips would show it.
    nan_rows = [
        torch.full((num_actual_tokens, hidden), float("nan"), dtype=x.dtype, device=DEVICE)
        for _ in range(3)
    ]
    del nan_rows
    out = kda_causal_conv1d(
        q, k, v, states, *ws,
        len(lengths), 0, 0,
        torch.tensor(has_init, dtype=torch.bool, device=DEVICE),
        _qsl(lengths), None, torch.tensor(slots, dtype=torch.int32, device=DEVICE),
        None, None, None, None, num_actual_tokens,
    )
    torch.xpu.synchronize()
    return out, ref, states, ref_states, guard, guard_before


def test_kda_last_offset_below_num_actual_tokens():
    """Rows past the last sequence come back as zeros, not uninitialized memory."""
    # 17 tokens of sequences, 31 rows: the zero rows span the grid's last tile.
    lengths = [1, 1, 1, 5, 9]
    num_actual_tokens = 31
    out, ref, states, ref_states, guard, guard_before = _kda_offset_mismatch(lengths,
                                                                             num_actual_tokens)
    y = torch.cat(out, 1).float()
    assert y.size(0) == num_actual_tokens
    assert torch.all(y[sum(lengths):] == 0)
    torch.testing.assert_close(y, ref, atol=ATOL, rtol=RTOL)
    torch.testing.assert_close(states.float(), ref_states, atol=0, rtol=0)
    assert torch.equal(guard, guard_before)


def test_kda_last_offset_above_num_actual_tokens():
    """The last sequence's rows below num_actual_tokens are written; its state is kept."""
    # The last sequence keeps 17 of 30 rows, more than one tile.
    lengths = [1, 2, 30]
    num_actual_tokens = 20
    out, ref, states, ref_states, guard, guard_before = _kda_offset_mismatch(lengths,
                                                                             num_actual_tokens)
    y = torch.cat(out, 1).float()
    assert y.size(0) == num_actual_tokens
    torch.testing.assert_close(y, ref, atol=ATOL, rtol=RTOL)
    torch.testing.assert_close(states.float(), ref_states, atol=0, rtol=0)
    assert torch.equal(guard, guard_before)


def test_rejects_unsupported_layouts():
    dim, width = 64, 4
    x, w, _, _, _, _ = _inputs(dim, width, [8])
    wt = causal_conv1d_prepare_weight(w)
    ds_pool = torch.zeros(2, dim, width - 1, dtype=torch.bfloat16, device=DEVICE)
    with pytest.raises(RuntimeError, match="width - 1"):
        causal_conv1d_varlen(x, wt, _qsl([8]), conv_states=ds_pool)
    fp16_pool = torch.zeros(2, width - 1, dim, dtype=torch.float16, device=DEVICE)
    with pytest.raises(RuntimeError, match="bfloat16 or float32"):
        causal_conv1d_varlen(x, wt, _qsl([8]), conv_states=fp16_pool)
    with pytest.raises(RuntimeError, match="multiples of 32"):
        causal_conv1d_varlen(x[:, :48], wt[:, :48].contiguous(), _qsl([8]))
    with pytest.raises(NotImplementedError):
        kda_causal_conv1d(x, x, x, None, w, w, w, 0, 0, 1, None, None, None, None,
                          _qsl([8]), None, None, None, 8)


# Dropped before collection so CI never spawns a process for it: the layout
# checks are host-side and stay covered by the full scope.
if get_test_scope() == "ci":
    del test_rejects_unsupported_layouts
