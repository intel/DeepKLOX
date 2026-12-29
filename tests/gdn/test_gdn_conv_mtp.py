# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Xe3p Conv1D update state and normalization tests."""

import itertools

import pytest
import torch

from deepklox import _C
from deepklox.gdn_interface import (
    causal_conv1d_update,
    prepack_causal_conv1d_weight,
    gated_delta_rule_mtp,
)
from ..utils import get_scope_params
from .reference_delta_rule import causal_conv1d_ref, qk_l2norm

FULL_SCOPE_PARAMS = {
    "mixed_widths": [(64, 32), (128, 64), (64, 128), (128, 32), (32, 128), (32, 64)],
    "mixed_rectangular": [
        (*heads, width, dtype, split)
        for heads, width, dtype, split in itertools.product(
            [(128, 64), (64, 128)],
            [2, 4, 8],
            [torch.bfloat16, torch.float32],
            [False, True],
        )
    ],
    "graph_replay": list(
        itertools.product(
            [torch.bfloat16, torch.float32], [False, True], [False, True], [False, True]
        )
    ),
    # Around the batch from which split bf16 decode runs the shared single-token
    # kernel (width 4); below it the shared update kernel writes the q/k/v
    # segments. Width 2 runs the shared update below batch 8 and the MTP kernel
    # from 8 on.
    "split_route": list(
        itertools.product(
            [1, 7, 8, 15, 16, 17, 64],
            [2, 3, 4, 8],
            ["indices", "indices_with_pads", "none"],
            [(True, True), (False, False)],
        )
    ),
}
CI_SCOPE_PARAMS = {
    "mixed_widths": [(64, 32), (128, 64), (64, 128)],
    "mixed_rectangular": [
        (128, 64, 2, torch.bfloat16, False),
        (128, 64, 8, torch.bfloat16, True),
        (128, 64, 8, torch.float32, False),
        (128, 64, 2, torch.float32, True),
        (64, 128, 8, torch.bfloat16, False),
        (64, 128, 2, torch.bfloat16, True),
        (64, 128, 2, torch.float32, False),
        (64, 128, 8, torch.float32, True),
        (128, 64, 4, torch.float32, False),
        (64, 128, 4, torch.bfloat16, True),
    ],
    "graph_replay": list(
        itertools.product(
            [torch.bfloat16, torch.float32], [False, True], [False], [False]
        )
    )
    + [
        (torch.bfloat16, False, True, True),
        (torch.float32, True, True, True),
        (torch.bfloat16, True, True, False),
        (torch.float32, False, False, True),
    ],
    "split_route": list(
        itertools.product(
            [1, 7, 8, 15, 16, 17, 64], [2, 4], ["indices_with_pads"], [(True, True)]
        )
    )
    + [
        (16, 3, "indices", (False, False)),
        (17, 8, "none", (True, True)),
        (8, 2, "none", (False, False)),
        (1, 4, "indices", (False, False)),
    ],
}
SCOPE_PARAMS = {
    name: get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS, name)
    for name in FULL_SCOPE_PARAMS
}
OUTPUT_TOLERANCE = 2e-2

pytestmark = pytest.mark.skipif(
    not torch.xpu.is_available()
    or not hasattr(_C, "causal_conv1d_update")
    or not _C.is_xe3p(),
    reason="requires Xe3p GDN kernels",
)


def reference(
    x, original, weight, bias, lengths, slots, accepted, geom, norm, silu, eps
):
    """CPU reference with BF16-rounded history and raw state updates."""
    old = original.cpu()
    state = old.clone()
    inp, w = x.cpu().reshape(-1, x.size(-1)), weight.cpu().float()
    output = torch.zeros_like(inp)
    start = 0
    taps = weight.size(1) - 1
    for b, length in enumerate(lengths):
        slot = int(slots[b])
        if slot == -1 or length == 0:
            start += length
            continue
        rewind = int(accepted[b]) - 1 if accepted is not None else 0
        history = old[slot, :, rewind : rewind + taps].t().to(torch.bfloat16).float()
        seq = inp[start : start + length].float()
        u, _ = causal_conv1d_ref(
            seq, history, w, None if bias is None else bias.cpu().float(), silu
        )
        offset = 0
        for heads, width, normalize in zip(
            (geom["num_q_heads"], geom["num_k_heads"], geom["num_v_heads"]),
            (geom["head_q_dim"], geom["head_k_dim"], geom["head_v_dim"]),
            (norm, norm, False),
        ):
            count = heads * width
            if normalize:
                v = u[:, offset : offset + count].reshape(length, heads, width)
                v.copy_(qk_l2norm(v, eps))
            offset += count
        output[start : start + length] = u.to(torch.bfloat16)
        state[slot, :, : taps - 1] = old[slot, :, rewind + 1 : rewind + taps]
        state[slot, :, taps - 1 : taps - 1 + length] = seq.t().to(state.dtype)
        start += length
    return output, state


def fixture(width, dtype, lengths, dq=128, dv=128, nv=4, bias=True, slots=None):
    torch.manual_seed(17)
    geom = dict(
        num_q_heads=4,
        num_k_heads=4,
        num_v_heads=nv,
        head_q_dim=dq,
        head_k_dim=dq,
        head_v_dim=dv,
    )
    dim = 8 * dq + nv * dv
    cols = width - 1 + max(max(lengths) - 1, 3)
    # Include FP32 history with precision beyond BF16.
    state = torch.randn(8, cols + 3, dim, device="xpu", dtype=dtype).transpose(1, 2)
    x = torch.randn(sum(lengths), dim, device="xpu", dtype=torch.bfloat16) * 0.3
    weight = torch.randn(dim, width, device="xpu", dtype=torch.bfloat16) * 0.1
    b = torch.randn(dim, device="xpu", dtype=torch.bfloat16) * 0.1 if bias else None
    indices = torch.tensor(slots or [6, 2, 5, 1], device="xpu", dtype=torch.int32)
    accepted = torch.tensor([1, 2, 3, 4], device="xpu", dtype=torch.int32)
    return geom, x, state, weight, b, indices, accepted


@pytest.mark.parametrize(
    "width,dtype,split,norm,packed",
    itertools.product(
        [2, 3, 4, 5, 6, 7, 8],
        [torch.bfloat16, torch.float32],
        [False, True],
        [False, True],
        [False, True],
    ),
)
def test_rectangular_and_varlen_repro(
    width, dtype, split, norm, packed, head=128, lengths=(4, 4, 4, 4), with_bias=True
):
    lengths = list(lengths)
    geom, x, state, weight, bias, slots, accepted = fixture(
        width, dtype, lengths, dq=head, dv=head, bias=with_bias
    )
    original = state.clone()
    expected, state_ref = reference(
        x,
        original,
        weight,
        bias,
        lengths,
        slots.cpu(),
        accepted.cpu(),
        geom,
        norm,
        True,
        1e-6,
    )
    starts = [0] + list(itertools.accumulate(lengths))
    actual = causal_conv1d_update(
        x if packed else x.reshape(4, lengths[0], -1),
        state,
        weight,
        bias=bias,
        conv_state_indices=slots,
        num_accepted_tokens=accepted,
        query_start_loc=torch.tensor(starts, device="xpu", dtype=torch.int32)
        if packed
        else None,
        max_seq_len=max(lengths) if packed else None,
        apply_qkv_split=split,
        apply_l2norm=norm,
        weight_tap_major=prepack_causal_conv1d_weight(weight),
        **geom,
    )
    torch.xpu.synchronize()
    if split:
        assert all(t.is_contiguous() for t in actual)
        actual = torch.cat([t.reshape(x.size(0), -1) for t in actual], -1)
    else:
        actual = actual.reshape_as(x)
    torch.testing.assert_close(actual.cpu(), expected, atol=2e-2, rtol=2e-2)
    assert torch.equal(state.cpu(), state_ref)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "width,head,split,norm,with_bias",
    [
        (4, 128, False, False, False),
        (8, 32, True, True, True),
        (3, 256, False, True, True),
    ],
)
def test_rectangular_two_row_pass(dtype, width, head, split, norm, with_bias):
    test_rectangular_and_varlen_repro(
        width,
        dtype,
        split=split,
        norm=norm,
        packed=False,
        head=head,
        lengths=(2,) * 4,
        with_bias=with_bias,
    )


@pytest.mark.parametrize(
    "head,width,dtype,packed",
    itertools.product(
        [32, 64, 256], [2, 8], [torch.bfloat16, torch.float32], [False, True]
    ),
)
def test_extreme_speculative_head_widths(head, width, dtype, packed):
    test_rectangular_and_varlen_repro(width, dtype, True, True, packed, head=head)


@pytest.mark.parametrize(
    "dq,dv,nq,nv,norm",
    [
        (128, 128, 4, 4, False),
        (64, 64, 1, 1, True),
        (32, 64, 1, 3, True),
        (32, 64, 1, 3, False),
    ],
)
@pytest.mark.parametrize("length", [2, 4, 8])
@pytest.mark.parametrize("split,packed", [(False, False), (True, True)])
def test_large_batch_occupancy_route(dq, dv, nq, nv, norm, length, split, packed):
    # Enough sequences for BF16 width-4 passes with 64-wide heads to take the
    # two-sub-group launch; odd head counts leave the last sub-group idle.
    torch.manual_seed(23)
    geom = {
        "num_q_heads": nq,
        "num_k_heads": nq,
        "num_v_heads": nv,
        "head_q_dim": dq,
        "head_k_dim": dq,
        "head_v_dim": dv,
    }
    dim = 2 * nq * dq + nv * dv
    # Without normalization, heads of at least 64 channels run as 64-wide
    # slices; narrower heads keep one sub-group per head.
    uniform = not norm and min(dq, dv) >= 64
    heads = dim // 64 if uniform else 2 * nq + nv
    batch = -(-1024 // heads) + 1
    lengths = [length - i % 2 for i in range(batch)] if packed else [length] * batch
    width, cols = 4, 3 + max(length - 1, 3)
    state = torch.randn(
        batch + 2, cols + 3, dim, device="xpu", dtype=torch.bfloat16
    ).transpose(1, 2)
    x = torch.randn(sum(lengths), dim, device="xpu", dtype=torch.bfloat16) * 0.3
    weight = torch.randn(dim, width, device="xpu", dtype=torch.bfloat16) * 0.1
    bias = torch.randn(dim, device="xpu", dtype=torch.bfloat16) * 0.1
    slots = torch.randperm(batch + 2, dtype=torch.int32)[:batch]
    slots[1] = -1
    accepted = torch.tensor(
        [1 + i % lengths[i] for i in range(batch)], dtype=torch.int32
    )
    expected, state_ref = reference(
        x, state, weight, bias, lengths, slots, accepted, geom, norm, True, 1e-6
    )
    starts = torch.tensor(
        [0] + list(itertools.accumulate(lengths)), device="xpu", dtype=torch.int32
    )
    actual = causal_conv1d_update(
        x if packed else x.reshape(batch, length, -1),
        state,
        weight,
        bias=bias,
        conv_state_indices=slots.xpu(),
        num_accepted_tokens=accepted.xpu(),
        query_start_loc=starts if packed else None,
        max_seq_len=length if packed else None,
        apply_qkv_split=split,
        apply_l2norm=norm,
        weight_tap_major=prepack_causal_conv1d_weight(weight),
        **geom,
    )
    if split:
        actual = torch.cat([t.reshape(x.size(0), -1) for t in actual], -1)
    valid = torch.ones(x.size(0), dtype=torch.bool)
    valid[lengths[0] : sum(lengths[:2])] = False
    torch.testing.assert_close(
        actual.reshape_as(x).cpu()[valid], expected[valid], atol=2e-2, rtol=2e-2
    )
    assert torch.equal(state.cpu(), state_ref)


# BF16 width-4 batches of 64-wide heads at the edges of the occupancy gate:
# batch x (2 * nq + nv) sub-groups gives 1024, 1025 and 8192.
@pytest.mark.parametrize("nq,nv,batch", [(1, 14, 64), (1, 23, 41), (4, 8, 512)])
@pytest.mark.parametrize("length", [4, 5])
def test_occupancy_gate_boundaries(nq, nv, batch, length):
    torch.manual_seed(31)
    geom = {
        "num_q_heads": nq,
        "num_k_heads": nq,
        "num_v_heads": nv,
        "head_q_dim": 64,
        "head_k_dim": 64,
        "head_v_dim": 64,
    }
    dim = (2 * nq + nv) * 64
    state = torch.randn(
        batch + 2, 3 + length + 2, dim, device="xpu", dtype=torch.bfloat16
    ).transpose(1, 2)
    x = torch.randn(batch * length, dim, device="xpu", dtype=torch.bfloat16) * 0.3
    weight = torch.randn(dim, 4, device="xpu", dtype=torch.bfloat16) * 0.1
    bias = torch.randn(dim, device="xpu", dtype=torch.bfloat16) * 0.1
    slots = torch.randperm(batch + 2, dtype=torch.int32)[:batch]
    accepted = torch.tensor([1 + i % length for i in range(batch)], dtype=torch.int32)
    lengths = [length] * batch
    expected, state_ref = reference(
        x, state, weight, bias, lengths, slots, accepted, geom, False, True, 1e-6
    )
    actual = causal_conv1d_update(
        x.reshape(batch, length, -1),
        state,
        weight,
        bias=bias,
        conv_state_indices=slots.xpu(),
        num_accepted_tokens=accepted.xpu(),
        weight_tap_major=prepack_causal_conv1d_weight(weight),
        **geom,
    )
    torch.testing.assert_close(
        actual.reshape_as(x).cpu(),
        expected,
        atol=OUTPUT_TOLERANCE,
        rtol=OUTPUT_TOLERANCE,
    )
    assert torch.equal(state.cpu(), state_ref)


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("split,norm", [(False, False), (True, False)])
def test_small_batch_two_row_pass(batch, split, norm):
    """Rectangular 2-token BF16 width-4 64-wide heads below the 1024-subgroup
    occupancy gate (hits the 1-sub-group 2-row 128-GRF pass)."""
    torch.manual_seed(37)
    geom = {
        "num_q_heads": 8,
        "num_k_heads": 8,
        "num_v_heads": 8,
        "head_q_dim": 128,
        "head_k_dim": 128,
        "head_v_dim": 128,
    }
    dim = 3 * 8 * 128
    length = 2
    state = torch.randn(
        batch + 2, 3 + length + 1, dim, device="xpu", dtype=torch.bfloat16
    ).transpose(1, 2)
    x = torch.randn(batch * length, dim, device="xpu", dtype=torch.bfloat16) * 0.3
    weight = torch.randn(dim, 4, device="xpu", dtype=torch.bfloat16) * 0.1
    bias = torch.randn(dim, device="xpu", dtype=torch.bfloat16) * 0.1
    slots = torch.randperm(batch + 2, dtype=torch.int32)[:batch]
    accepted = torch.tensor([1 + i % length for i in range(batch)], dtype=torch.int32)
    lengths = [length] * batch
    expected, state_ref = reference(
        x, state, weight, bias, lengths, slots, accepted, geom, norm, True, 1e-6
    )
    actual = causal_conv1d_update(
        x.reshape(batch, length, -1),
        state,
        weight,
        bias=bias,
        conv_state_indices=slots.xpu(),
        num_accepted_tokens=accepted.xpu(),
        apply_qkv_split=split,
        apply_l2norm=norm,
        weight_tap_major=prepack_causal_conv1d_weight(weight),
        **geom,
    )
    if split:
        actual = torch.cat([t.reshape(x.size(0), -1) for t in actual], -1)
    torch.testing.assert_close(
        actual.reshape_as(x).cpu(),
        expected,
        atol=OUTPUT_TOLERANCE,
        rtol=OUTPUT_TOLERANCE,
    )
    assert torch.equal(state.cpu(), state_ref)


@pytest.mark.parametrize(
    "width,head,length", [(4, 128, 12), (4, 64, 17), (7, 128, 9), (2, 256, 6)]
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("split,norm", [(False, False), (True, True)])
@pytest.mark.parametrize("packed", [False, True])
def test_sequences_longer_than_one_pass(
    width, head, length, dtype, split, norm, packed
):
    # The kernel convolves up to 8 tokens per pass; these lengths need a second
    # (or third) pass, plus a short and an empty sequence in the varlen batch.
    lengths = [length, 1, length - 3, 0] if packed else [length] * 4
    test_rectangular_and_varlen_repro(
        width, dtype, split, norm, packed, head=head, lengths=lengths
    )


@pytest.mark.parametrize(
    "dtype,split,norm",
    itertools.product([torch.bfloat16, torch.float32], [False, True], [False, True]),
)
@pytest.mark.parametrize("lengths", [[1, 4, 2, 3], [4, 0, 1, 2], [1, 2, 7, 0]])
@pytest.mark.parametrize("dq,dv", SCOPE_PARAMS["mixed_widths"])
def test_changing_lengths_empty_pad_and_tail(dtype, split, norm, lengths, dq, dv):
    geom, x, state, weight, bias, slots, accepted = fixture(
        4, dtype, lengths, dq=dq, dv=dv, nv=8, slots=[6, 2, -1, 1]
    )
    for step_lengths in (lengths, [1, 1, 1, 1], [2, 0, 4, 1]):
        x = torch.randn(sum(step_lengths), x.size(-1), device="xpu", dtype=x.dtype)
        before = state.clone()
        ref, state_ref = reference(
            x,
            before,
            weight,
            bias,
            step_lengths,
            slots.cpu(),
            accepted.cpu(),
            geom,
            norm,
            False,
            1e-5,
        )
        starts = torch.tensor(
            [0] + list(itertools.accumulate(step_lengths)),
            device="xpu",
            dtype=torch.int32,
        )
        actual = causal_conv1d_update(
            x,
            state,
            weight,
            bias=bias,
            activation=None,
            conv_state_indices=slots,
            num_accepted_tokens=accepted,
            query_start_loc=starts,
            max_seq_len=max(step_lengths),
            apply_qkv_split=split,
            apply_l2norm=norm,
            l2norm_eps=1e-5,
            **geom,
        )
        if split:
            actual = torch.cat([t.reshape(x.size(0), -1) for t in actual], -1)
        valid = torch.ones(x.size(0), dtype=torch.bool)
        valid[sum(step_lengths[:2]) : sum(step_lengths[:3])] = False
        torch.testing.assert_close(
            actual.cpu()[valid], ref[valid], atol=2e-2, rtol=2e-2
        )
        assert torch.equal(state.cpu(), state_ref)


@pytest.mark.parametrize("dq,dv,width,dtype,split", SCOPE_PARAMS["mixed_rectangular"])
def test_no_norm_mixed_rectangular_preserves_storage(dq, dv, width, dtype, split):
    """Check S=4 retile outputs against CPU and preserve all padding exactly."""
    geom, x, old, weight, bias, slots, accepted = fixture(
        width, dtype, [4] * 4, dq=dq, dv=dv, nv=8
    )
    dim, cols = old.size(1), old.size(2)
    pitch = dim + 16 // old.element_size()
    stride = math_ceil(cols * pitch, 64 // old.element_size())
    storage = torch.full((8 * stride,), -3.125, device="xpu", dtype=dtype)
    state = storage.as_strided((8, dim, cols), (stride, 1, pitch))
    state.copy_(old)
    expected, raw = reference(
        x,
        state,
        weight,
        bias,
        [4] * 4,
        slots.cpu(),
        accepted.cpu(),
        geom,
        False,
        True,
        1e-6,
    )
    expected_storage = storage.cpu().clone()
    expected_storage.as_strided(state.shape, state.stride()).copy_(raw)
    actual = causal_conv1d_update(
        x.reshape(4, 4, -1),
        state,
        weight,
        bias=bias,
        conv_state_indices=slots,
        num_accepted_tokens=accepted,
        apply_qkv_split=split,
        apply_l2norm=False,
        weight_tap_major=prepack_causal_conv1d_weight(weight),
        **geom,
    )
    if split:
        actual = torch.cat([part.reshape(x.size(0), -1) for part in actual], -1)
    torch.testing.assert_close(
        actual.cpu().reshape_as(expected),
        expected,
        atol=OUTPUT_TOLERANCE,
        rtol=OUTPUT_TOLERANCE,
    )
    assert torch.equal(storage.cpu(), expected_storage)


@pytest.mark.parametrize("dtype,packed,split,norm", SCOPE_PARAMS["graph_replay"])
def test_graph_replay_reads_updated_metadata(dtype, packed, split, norm):
    geom, x, state, weight, bias, slots, accepted = fixture(4, dtype, [4] * 4)
    original = state.clone()
    starts = torch.arange(0, 17, 4, device="xpu", dtype=torch.int32)
    prepared = prepack_causal_conv1d_weight(weight)

    def update():
        return causal_conv1d_update(
            x if packed else x.reshape(4, 4, -1),
            state,
            weight,
            bias=bias,
            conv_state_indices=slots,
            num_accepted_tokens=accepted,
            query_start_loc=starts if packed else None,
            max_seq_len=7 if packed else None,
            apply_qkv_split=split,
            apply_l2norm=norm,
            weight_tap_major=prepared,
            **geom,
        )

    for _ in range(3):
        update()
    torch.xpu.synchronize()
    stream = torch.xpu.Stream()
    stream.wait_stream(torch.xpu.current_stream())
    graph = torch.xpu.XPUGraph()
    with torch.xpu.stream(stream), torch.xpu.graph(graph, stream=stream):
        actual = update()
    torch.xpu.current_stream().wait_stream(stream)

    for counts, slot_ids in [
        ([4, 3, 2, 1], [1, 5, 2, 6]),
        ([1, 2, 3, 4], [6, 2, 5, 1]),
    ]:
        lengths = [1, 6, 2, 7] if packed and counts[0] == 4 else [4] * 4
        state.copy_(original)
        x.copy_(torch.randn_like(x))
        slots.copy_(torch.tensor(slot_ids, device="xpu", dtype=torch.int32))
        accepted.copy_(torch.tensor(counts, device="xpu", dtype=torch.int32))
        starts.copy_(
            torch.tensor(
                [0] + list(itertools.accumulate(lengths)),
                device="xpu",
                dtype=torch.int32,
            )
        )
        expected, state_ref = reference(
            x,
            original,
            weight,
            bias,
            lengths,
            slot_ids,
            counts,
            geom,
            norm,
            True,
            1e-6,
        )
        graph.replay()
        output = (
            torch.cat([part.reshape(x.size(0), -1) for part in actual], -1)
            if split
            else actual.reshape_as(x)
        )
        torch.testing.assert_close(
            output.cpu().reshape_as(expected),
            expected,
            atol=OUTPUT_TOLERANCE,
            rtol=OUTPUT_TOLERANCE,
        )
        assert torch.equal(state.cpu(), state_ref)


@pytest.mark.parametrize(
    "dq,dv,nq,nv,norm", [(128, 128, 4, 4, False), (64, 64, 1, 1, True)]
)
@pytest.mark.parametrize("packed", [False, True])
def test_graph_replay_large_batch_occupancy_route(dq, dv, nq, nv, norm, packed):
    # A captured BF16 width-4 batch large enough for the two-sub-group launch;
    # each replay must read the slots, counts and starts written in place.
    torch.manual_seed(29)
    geom = {
        "num_q_heads": nq,
        "num_k_heads": nq,
        "num_v_heads": nv,
        "head_q_dim": dq,
        "head_k_dim": dq,
        "head_v_dim": dv,
    }
    dim = 2 * nq * dq + nv * dv
    # Without normalization, heads of at least 64 channels run as 64-wide
    # slices; narrower heads keep one sub-group per head.
    uniform = not norm and min(dq, dv) >= 64
    heads = dim // 64 if uniform else 2 * nq + nv
    batch = -(-1024 // heads) + 1
    length, most = 4, 7 if packed else 4
    state = torch.randn(
        batch + 2, 3 + most + 2, dim, device="xpu", dtype=torch.bfloat16
    ).transpose(1, 2)
    original = state.clone()
    x = torch.randn(batch * length, dim, device="xpu", dtype=torch.bfloat16)
    weight = torch.randn(dim, 4, device="xpu", dtype=torch.bfloat16) * 0.1
    bias = torch.randn(dim, device="xpu", dtype=torch.bfloat16) * 0.1
    slots = torch.arange(batch, device="xpu", dtype=torch.int32)
    accepted = torch.ones(batch, device="xpu", dtype=torch.int32)
    starts = torch.arange(
        0, batch * length + 1, length, device="xpu", dtype=torch.int32
    )
    prepared = prepack_causal_conv1d_weight(weight)

    def update():
        return causal_conv1d_update(
            x if packed else x.reshape(batch, length, -1),
            state,
            weight,
            bias=bias,
            conv_state_indices=slots,
            num_accepted_tokens=accepted,
            query_start_loc=starts if packed else None,
            max_seq_len=most if packed else None,
            apply_qkv_split=packed,
            apply_l2norm=norm,
            weight_tap_major=prepared,
            **geom,
        )

    for _ in range(3):
        update()
    torch.xpu.synchronize()
    stream = torch.xpu.Stream()
    stream.wait_stream(torch.xpu.current_stream())
    graph = torch.xpu.XPUGraph()
    with torch.xpu.stream(stream), torch.xpu.graph(graph, stream=stream):
        actual = update()
    torch.xpu.current_stream().wait_stream(stream)

    for step in range(2):
        if packed and step == 0:
            # Pairs of 1 and 7 tokens keep the packed total fixed.
            lengths = [1 + 6 * (i % 2) for i in range(batch)]
            if batch % 2:
                lengths[-1] = length
        else:
            lengths = [length] * batch
        slot_ids = torch.randperm(batch + 2, dtype=torch.int32)[:batch]
        slot_ids[step + 1] = -1
        counts = torch.tensor(
            [1 + (i + step) % length for i in range(batch)], dtype=torch.int32
        )
        state.copy_(original)
        x.copy_(torch.randn_like(x) * 0.3)
        slots.copy_(slot_ids)
        accepted.copy_(counts)
        starts.copy_(
            torch.tensor([0] + list(itertools.accumulate(lengths)), dtype=torch.int32)
        )
        expected, state_ref = reference(
            x, original, weight, bias, lengths, slot_ids, counts, geom, norm, True, 1e-6
        )
        graph.replay()
        output = (
            torch.cat([part.reshape(x.size(0), -1) for part in actual], -1)
            if packed
            else actual.reshape_as(x)
        )
        valid = torch.ones(x.size(0), dtype=torch.bool)
        pad = sum(lengths[: step + 1])
        valid[pad : pad + lengths[step + 1]] = False
        torch.testing.assert_close(
            output.cpu()[valid],
            expected[valid],
            atol=OUTPUT_TOLERANCE,
            rtol=OUTPUT_TOLERANCE,
        )
        assert torch.equal(state.cpu(), state_ref)


@pytest.mark.parametrize(
    "dtype,split,norm,head",
    itertools.product(
        [torch.bfloat16, torch.float32],
        [False, True],
        [False, True],
        [32, 64, 128, 256],
    ),
)
def test_single_token_decode(dtype, split, norm, head):
    geom, x, pool, weight, bias, slots, _ = fixture(4, dtype, [1] * 4, dq=head, dv=head)
    state = pool[..., :3]
    expected, state_ref = reference(
        x, state, weight, None, [1] * 4, slots.cpu(), None, geom, norm, True, 1e-6
    )
    actual = causal_conv1d_update(
        x,
        state,
        weight,
        conv_state_indices=slots,
        apply_qkv_split=split,
        apply_l2norm=norm,
        **geom,
    )
    if split:
        actual = torch.cat([t.reshape(4, -1) for t in actual], -1)
    torch.testing.assert_close(actual.cpu(), expected, atol=2e-2, rtol=2e-2)
    assert torch.equal(state.cpu(), state_ref)


@pytest.mark.parametrize("width", [2, 4])
def test_fp32_plain_decode_pad_slot(width):
    """FP32-state plain decode (the shared update launcher) skips a -1 slot.

    The padded sequence leaves every state slot untouched and the live
    sequences still match the reference. Its output row is not checked: the
    update launcher writes neither output nor state for a pad sequence.
    """
    geom, x, pool, weight, _, _, _ = fixture(width, torch.float32, [1] * 4)
    state = pool[..., : width - 1]
    slots = torch.tensor([6, -1, 5, 1], device="xpu", dtype=torch.int32)
    expected, state_ref = reference(
        x, state, weight, None, [1] * 4, slots.cpu(), None, geom, False, True, 1e-6
    )
    actual = causal_conv1d_update(x, state, weight, conv_state_indices=slots, **geom)
    live = [0, 2, 3]
    torch.testing.assert_close(actual.cpu()[live], expected[live], atol=2e-2, rtol=2e-2)
    assert torch.equal(state.cpu(), state_ref)


# Both sides of the shared single-token route of plain bf16 decode (width 4):
# batch 32 at any dim (33 ends in a partial 8-sequence group, 40 in a full
# one), and batch 16 on once batch * dim reaches 16 * 4608.
NARROW_GEOM = dict(
    num_q_heads=4,
    num_k_heads=4,
    num_v_heads=8,
    head_q_dim=64,
    head_k_dim=64,
    head_v_dim=64,
)
MID_GEOM = dict(
    num_q_heads=8,
    num_k_heads=8,
    num_v_heads=16,
    head_q_dim=128,
    head_k_dim=128,
    head_v_dim=128,
)
WIDE_GEOM = dict(
    num_q_heads=6,
    num_k_heads=6,
    num_v_heads=24,
    head_q_dim=128,
    head_k_dim=128,
    head_v_dim=128,
)
GEOMS = {"narrow": NARROW_GEOM, "mid": MID_GEOM, "wide": WIDE_GEOM}
PLAIN_ROUTE_CASES = [
    (31, "narrow"),
    (32, "narrow"),
    (33, "narrow"),
    (40, "narrow"),
    (15, "wide"),
    (16, "wide"),
    (17, "wide"),
    (16, "mid"),
    (18, "mid"),
]


@pytest.mark.parametrize(
    "prepacked,silu,bias", [(True, True, True), (False, False, False)]
)
@pytest.mark.parametrize("slots_kind", ["indices", "indices_with_pads", "none"])
@pytest.mark.parametrize("width", [3, 4])
@pytest.mark.parametrize("batch,geom_kind", PLAIN_ROUTE_CASES)
def test_plain_bf16_decode_large_batch(
    batch, geom_kind, width, slots_kind, prepacked, silu, bias
):
    """Plain bf16 decode on both sides of the shared single-token route (width
    3 stays on the plain kernel), packed and wider-slot pools: a -1 slot leaves every state slot untouched,
    no conv_state_indices means sequence b uses slot b. A pad sequence's output
    row is not checked: neither kernel writes it."""
    torch.manual_seed(batch)
    geom = GEOMS[geom_kind]
    dim = (2 * geom["num_k_heads"] + geom["num_v_heads"]) * geom["head_k_dim"]
    pool = batch + 7
    # Odd batches take vLLM's pool view: slots a tap wider than the state.
    slot_taps = width - 1 + batch % 2
    state = torch.randn(pool, slot_taps, dim, device="xpu", dtype=torch.bfloat16)[
        :, : width - 1
    ].transpose(1, 2)
    x = torch.randn(batch, dim, device="xpu", dtype=torch.bfloat16) * 0.3
    weight = torch.randn(dim, width, device="xpu", dtype=torch.bfloat16) * 0.1
    b = torch.randn(dim, device="xpu", dtype=torch.bfloat16) * 0.1 if bias else None
    if slots_kind == "none":
        slots, indices = torch.arange(batch, dtype=torch.int32), None
    else:
        slots = torch.randperm(pool)[:batch].to(torch.int32)
        if slots_kind == "indices_with_pads":
            slots[[0, 9, batch - 1]] = -1
        indices = slots.to("xpu")
    original = state.clone()
    expected, state_ref = reference(
        x, original, weight, b, [1] * batch, slots, None, geom, False, silu, 1e-6
    )
    actual = causal_conv1d_update(
        x,
        state,
        weight,
        bias=b,
        activation="silu" if silu else None,
        conv_state_indices=indices,
        weight_tap_major=prepack_causal_conv1d_weight(weight) if prepacked else None,
        **geom,
    )
    live = slots != -1
    torch.testing.assert_close(actual.cpu()[live], expected[live], atol=2e-2, rtol=2e-2)
    assert torch.equal(state.cpu(), state_ref)


@pytest.mark.parametrize("batch,width,slots_kind,act", SCOPE_PARAMS["split_route"])
def test_split_bf16_decode_batches(batch, width, slots_kind, act):
    """Split bf16 decode on both sides of the single-token route, with q, k
    and v of different widths: a -1 slot leaves every state slot untouched, no
    conv_state_indices means sequence b uses slot b. A pad sequence's outputs
    are not checked."""
    silu, bias = act
    torch.manual_seed(batch)
    geom = dict(
        num_q_heads=2,
        num_k_heads=2,
        num_v_heads=6,
        head_q_dim=64,
        head_k_dim=64,
        head_v_dim=32,
    )
    dim = 4 * 64 + 6 * 32
    pool = batch + 5
    state = torch.randn(
        pool, width - 1, dim, device="xpu", dtype=torch.bfloat16
    ).transpose(1, 2)
    x = torch.randn(batch, dim, device="xpu", dtype=torch.bfloat16) * 0.3
    weight = torch.randn(dim, width, device="xpu", dtype=torch.bfloat16) * 0.1
    b = torch.randn(dim, device="xpu", dtype=torch.bfloat16) * 0.1 if bias else None
    if slots_kind == "none":
        slots, indices = torch.arange(batch, dtype=torch.int32), None
    else:
        slots = torch.randperm(pool)[:batch].to(torch.int32)
        if slots_kind == "indices_with_pads":
            slots[[i for i in (0, 5, batch - 1) if i < batch]] = -1
        indices = slots.to("xpu")
    original = state.clone()
    expected, state_ref = reference(
        x, original, weight, b, [1] * batch, slots, None, geom, False, silu, 1e-6
    )
    q, k, v = causal_conv1d_update(
        x,
        state,
        weight,
        bias=b,
        activation="silu" if silu else None,
        conv_state_indices=indices,
        apply_qkv_split=True,
        **geom,
    )
    assert q.shape == (batch, 1, 2, 64) and k.shape == (batch, 1, 2, 64)
    assert v.shape == (batch, 1, 6, 32)
    actual = torch.cat([t.reshape(batch, -1) for t in (q, k, v)], -1)
    live = slots != -1
    torch.testing.assert_close(actual.cpu()[live], expected[live], atol=2e-2, rtol=2e-2)
    assert torch.equal(state.cpu(), state_ref)


# Split FP32-state decode below width 4 runs the shared update kernel up to
# batch * dim = 32768 and the MTP kernel above it (dim 8192: batch 4 vs 5).
@pytest.mark.parametrize("batch,width", itertools.product([4, 5], [2, 3]))
def test_split_fp32_decode_channel_cap(batch, width):
    torch.manual_seed(batch)
    geom = dict(
        num_q_heads=8,
        num_k_heads=8,
        num_v_heads=48,
        head_q_dim=128,
        head_k_dim=128,
        head_v_dim=128,
    )
    dim = 64 * 128
    pool = batch + 3
    state = torch.randn(
        pool, width - 1, dim, device="xpu", dtype=torch.float32
    ).transpose(1, 2)
    x = torch.randn(batch, dim, device="xpu", dtype=torch.bfloat16) * 0.3
    weight = torch.randn(dim, width, device="xpu", dtype=torch.bfloat16) * 0.1
    slots = torch.randperm(pool)[:batch].to(torch.int32)
    original = state.clone()
    expected, state_ref = reference(
        x, original, weight, None, [1] * batch, slots, None, geom, False, True, 1e-6
    )
    q, k, v = causal_conv1d_update(
        x,
        state,
        weight,
        activation="silu",
        conv_state_indices=slots.to("xpu"),
        apply_qkv_split=True,
        **geom,
    )
    actual = torch.cat([t.reshape(batch, -1) for t in (q, k, v)], -1)
    torch.testing.assert_close(actual.cpu(), expected, atol=2e-2, rtol=2e-2)
    assert torch.equal(state.cpu(), state_ref)


# The decode routes on the shared conv1d update kernels: split bf16 (the update
# kernel below batch 16 and at width 3, the single-token kernel from 16 at
# width 4), split fp32 below batch 8 and batch * dim <= 32768 below width 4
# (below batch 9 from width 4), plain bf16 from batch 32 at width 4 and plain
# fp32; the other split batches run the MTP kernel.
# pad_row 2 puts the -1 pad in the same group of 8 sequences as rejected rows
# 1 and 3; pad_row 9 keeps that group free of pads.
@pytest.mark.parametrize(
    "split,state_dtype,batch,width,pad_row",
    [
        (True, torch.bfloat16, 8, 4, 2),
        (True, torch.bfloat16, 17, 4, 2),
        (True, torch.bfloat16, 17, 4, 9),
        (True, torch.bfloat16, 17, 3, 9),
        (False, torch.bfloat16, 33, 4, 2),
        (False, torch.bfloat16, 33, 4, 9),
        (False, torch.float32, 8, 4, 2),
        (True, torch.float32, 8, 4, 2),
        (True, torch.float32, 17, 2, 9),
        (True, torch.float32, 7, 2, 2),
        (True, torch.float32, 8, 3, 2),
        (True, torch.float32, 9, 4, 2),
        (True, torch.bfloat16, 8, 2, 2),
    ],
)
def test_decode_slot_outside_pool_writes_zero_row(
    split, state_dtype, batch, width, pad_row
):
    """A conv_state_indices entry outside the pool (past its end or a negative
    other than -1) writes a zero output row and no state. A -1 entry writes no
    state, and every other sequence matches the reference."""
    torch.manual_seed(batch)
    geom = dict(
        num_q_heads=2,
        num_k_heads=2,
        num_v_heads=6,
        head_q_dim=64,
        head_k_dim=64,
        head_v_dim=32,
    )
    dim = 4 * 64 + 6 * 32
    pool = batch + 5
    state = torch.randn(
        pool, width - 1, dim, device="xpu", dtype=state_dtype
    ).transpose(1, 2)
    x = torch.randn(batch, dim, device="xpu", dtype=torch.bfloat16) * 0.3
    weight = torch.randn(dim, width, device="xpu", dtype=torch.bfloat16) * 0.1
    slots = torch.randperm(pool)[:batch].to(torch.int32)
    rejected = [1, 3, batch - 1]
    slots[rejected] = torch.tensor([pool, -2, pool + 1000], dtype=torch.int32)
    slots[pad_row] = -1
    ref_slots = slots.clone()
    ref_slots[rejected] = -1
    original = state.clone()
    expected, state_ref = reference(
        x, original, weight, None, [1] * batch, ref_slots, None, geom, False, True, 1e-6
    )
    out = causal_conv1d_update(
        x,
        state,
        weight,
        activation="silu",
        conv_state_indices=slots.to("xpu"),
        apply_qkv_split=split,
        **geom,
    )
    if split:
        actual = torch.cat([t.reshape(batch, -1) for t in out], -1).cpu()
    else:
        actual = out.reshape(batch, -1).cpu()
    live = ref_slots != -1
    torch.testing.assert_close(actual[live], expected[live], atol=2e-2, rtol=2e-2)
    assert torch.count_nonzero(actual[rejected]) == 0
    assert torch.equal(state.cpu(), state_ref)


@pytest.mark.parametrize(
    "dtype,split", itertools.product([torch.bfloat16, torch.float32], [False, True])
)
def test_mtp_slot_outside_pool_writes_zero_rows(dtype, split):
    """Multi-token: a slot outside the pool writes zero rows for all of its
    sequence's tokens and no state."""
    lengths = [2, 1, 3, 2]
    geom, x, state, weight, bias, slots, accepted = fixture(4, dtype, lengths)
    slots = slots.cpu()
    slots[[1, 2]] = torch.tensor([state.size(0), -2], dtype=torch.int32)
    ref_slots = slots.clone()
    ref_slots[[1, 2]] = -1
    original = state.clone()
    starts = torch.tensor([0, 2, 3, 6, 8], device="xpu", dtype=torch.int32)
    expected, state_ref = reference(
        x,
        original,
        weight,
        bias,
        lengths,
        ref_slots,
        accepted.cpu(),
        geom,
        False,
        True,
        1e-6,
    )
    out = causal_conv1d_update(
        x,
        state,
        weight,
        bias=bias,
        conv_state_indices=slots.to("xpu"),
        num_accepted_tokens=accepted,
        query_start_loc=starts,
        max_seq_len=3,
        apply_qkv_split=split,
        **geom,
    )
    if split:
        actual = torch.cat([t.reshape(8, -1) for t in out], -1).cpu()
    else:
        actual = out.reshape(8, -1).cpu()
    live = torch.tensor([0, 1, 6, 7])
    torch.testing.assert_close(actual[live], expected[live], atol=2e-2, rtol=2e-2)
    assert torch.count_nonzero(actual[2:6]) == 0
    assert torch.equal(state.cpu(), state_ref)


@pytest.mark.skipif(
    not hasattr(torch.xpu, "XPUGraph"), reason="torch.xpu graph capture unavailable"
)
@pytest.mark.parametrize(
    "split,batch,geom_kind,state_dtype",
    [
        (False, 31, "narrow", torch.bfloat16),
        (False, 32, "narrow", torch.bfloat16),
        (False, 16, "wide", torch.bfloat16),
        (True, 15, "narrow", torch.bfloat16),
        (True, 16, "narrow", torch.bfloat16),
        (True, 8, "narrow", torch.float32),
        (True, 9, "narrow", torch.float32),
    ],
)
def test_bf16_decode_graph_replay(split, batch, geom_kind, state_dtype):
    """Plain and split bf16 decode on both sides of the shared update routes
    (bf16 state: single-token, fp32 state: split batch gate) capture in an XPU
    graph: after x, the state pool and the slot ids are rewritten in place, a
    replay matches an eager run bit-exactly."""
    torch.manual_seed(batch)
    geom = GEOMS[geom_kind]
    dim = (2 * geom["num_k_heads"] + geom["num_v_heads"]) * geom["head_k_dim"]
    width, pool = 4, batch + 7
    initial = torch.randn(
        pool, width - 1, dim, device="xpu", dtype=state_dtype
    ).transpose(1, 2)
    x = torch.randn(batch, dim, device="xpu", dtype=torch.bfloat16) * 0.3
    weight = torch.randn(dim, width, device="xpu", dtype=torch.bfloat16) * 0.1
    b = torch.randn(dim, device="xpu", dtype=torch.bfloat16) * 0.1
    slots = torch.randperm(pool)[:batch].to(torch.int32)
    slots[3] = -1
    indices = slots.to("xpu")
    tap_major = prepack_causal_conv1d_weight(weight)

    def run(state):
        return causal_conv1d_update(
            x,
            state,
            weight,
            bias=b,
            activation="silu",
            conv_state_indices=indices,
            weight_tap_major=tap_major,
            apply_qkv_split=split,
            **geom,
        )

    def flat(out):
        if split:
            return torch.cat([t.reshape(batch, -1) for t in out], -1).cpu()
        return out.cpu()

    side = torch.xpu.Stream()
    side.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(side):
        run(initial.clone())
    torch.xpu.current_stream().wait_stream(side)
    graph_state = initial.clone()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph, stream=side):
        graph_out = run(graph_state)

    live = slots != -1
    for step in range(2):
        if step:
            x.mul_(-0.75)
            initial.mul_(0.5)
            indices.copy_(indices.roll(1))
            live = live.roll(1)
        graph_state.copy_(initial)
        graph.replay()
        torch.xpu.synchronize()
        eager_state = initial.clone()
        eager_out = run(eager_state)
        torch.xpu.synchronize()
        assert not torch.equal(graph_state, initial), (
            "the replay did not update the state"
        )
        assert torch.equal(flat(graph_out)[live], flat(eager_out)[live])
        assert torch.equal(graph_state, eager_state)


def test_capacity_rejected_without_mutation():
    geom, x, state, weight, _, slots, accepted = fixture(4, torch.float32, [4] * 4)
    state = state[..., :3]
    before = state.clone()
    with pytest.raises(ValueError, match="speculative mode needs"):
        causal_conv1d_update(
            x.reshape(4, 4, -1),
            state,
            weight,
            conv_state_indices=slots,
            num_accepted_tokens=accepted,
            **geom,
        )
    assert torch.equal(state, before)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_single_slot_stride_beyond_int32(dtype):
    """A one-slot state view with a slot stride past int32 runs like a dense one."""
    geom, x, pool, weight, bias, _, _ = fixture(4, dtype, [4])
    dim, cols = pool.size(1), pool.size(2)
    # Slot 0 only: the slot stride is never applied, so storage stays dim * cols.
    storage = pool[0].transpose(0, 1).contiguous().reshape(-1)
    dense = storage.clone().as_strided((1, dim, cols), (cols * dim, 1, dim))
    wide = storage.clone().as_strided((1, dim, cols), (1 << 31, 1, dim))
    accepted = torch.tensor([2], device="xpu", dtype=torch.int32)
    outs = [
        causal_conv1d_update(
            x.reshape(1, 4, -1),
            state,
            weight,
            bias=bias,
            num_accepted_tokens=accepted,
            **geom,
        )
        for state in (dense, wide)
    ]
    assert torch.equal(outs[0], outs[1])
    assert torch.equal(dense, wide)


@pytest.mark.parametrize("spec", [False, True])
def test_overlapping_fp32_slots_rejected(spec):
    geom, x, pool, weight, _, _, _ = fixture(4, torch.float32, [1] * 4)
    state = pool[..., :3].as_strided((4, pool.size(1), 3), (0, 1, pool.stride(2)))
    before = pool.clone()
    with pytest.raises(RuntimeError, match="nonoverlapping state slots"):
        causal_conv1d_update(
            x,
            state,
            weight,
            **geom,
            num_accepted_tokens=torch.ones(4, device="xpu", dtype=torch.int32)
            if spec
            else None,
        )
    assert torch.equal(pool, before)


@pytest.mark.parametrize("batch", [4, 16])
def test_overlapping_bf16_split_slots_rejected(batch):
    """Split bf16 decode with slots one tap apart is rejected, not run."""
    geom, x, pool, weight, _, slots, _ = fixture(
        4, torch.bfloat16, [1] * batch, slots=[6, 2, 5, 1] * (batch // 4)
    )
    dim = pool.size(1)
    state = pool.as_strided((pool.size(0), dim, 3), (dim, 1, dim))
    before = pool.clone()
    with pytest.raises(RuntimeError, match="nonoverlapping"):
        causal_conv1d_update(
            x, state, weight, conv_state_indices=slots, apply_qkv_split=True, **geom
        )
    assert torch.equal(pool, before)


@pytest.mark.parametrize(
    "dtype,split", itertools.product([torch.bfloat16, torch.float32], [False, True])
)
def test_all_empty_sequences_noop(dtype, split):
    geom, x, state, weight, _, slots, accepted = fixture(4, dtype, [0] * 4)
    original = state.clone()
    result = causal_conv1d_update(
        x,
        state,
        weight,
        conv_state_indices=slots,
        num_accepted_tokens=accepted,
        query_start_loc=torch.zeros(5, device="xpu", dtype=torch.int32),
        apply_qkv_split=split,
        apply_l2norm=True,
        **geom,
    )
    assert all(t.numel() == 0 for t in result) if split else result.numel() == 0
    assert torch.equal(state, original)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_decode_mtp_decode_cache_transition(dtype):
    geom, x, pool, weight, _, slots, _ = fixture(4, dtype, [4] * 4)
    # Accept MTP history, then resume decode through the aligned history view.
    for length, counts, ordinary in [
        (1, None, True),
        (4, [1] * 4, False),
        (1, [4] * 4, False),
        (1, None, True),
    ]:
        x = torch.randn(4 * length, pool.size(1), device="xpu", dtype=torch.bfloat16)
        accepted = (
            None
            if counts is None
            else torch.tensor(counts, device="xpu", dtype=torch.int32)
        )
        expected, raw = reference(
            x,
            pool,
            weight,
            None,
            [length] * 4,
            slots.cpu(),
            accepted.cpu() if accepted is not None else None,
            geom,
            False,
            True,
            1e-6,
        )
        actual = causal_conv1d_update(
            x.reshape(4, length, -1),
            pool[..., :3] if ordinary else pool,
            weight,
            conv_state_indices=slots,
            num_accepted_tokens=accepted,
            **geom,
        )
        torch.testing.assert_close(
            actual.cpu().reshape_as(expected), expected, atol=2e-2, rtol=2e-2
        )
        assert torch.equal(pool.cpu(), raw)


@pytest.mark.parametrize(
    "dtype,norm", itertools.product([torch.bfloat16, torch.float32], [False, True])
)
def test_plain_split_and_rectangular_packed_agree(dtype, norm):
    geom, x, state, weight, bias, slots, accepted = fixture(4, dtype, [4] * 4)
    original = state.clone()
    outputs, states = [], []
    for split, packed in itertools.product([False, True], repeat=2):
        state.copy_(original)
        result = causal_conv1d_update(
            x if packed else x.reshape(4, 4, -1),
            state,
            weight,
            bias=bias,
            conv_state_indices=slots,
            num_accepted_tokens=accepted,
            query_start_loc=torch.arange(0, 17, 4, device="xpu", dtype=torch.int32)
            if packed
            else None,
            max_seq_len=4 if packed else None,
            apply_qkv_split=split,
            apply_l2norm=norm,
            **geom,
        )
        if split:
            result = torch.cat([t.reshape(16, -1) for t in result], -1)
        outputs.append(result.reshape_as(x).cpu())
        states.append(state.cpu())
    assert all(torch.equal(outputs[0], y) for y in outputs[1:])
    assert all(torch.equal(states[0], s) for s in states[1:])


@pytest.mark.parametrize(
    "dtype,norm",
    list(itertools.product([torch.bfloat16, torch.float32], [False, True])),
)
def test_padded_pitch_preserves_storage_canaries(dtype, norm):
    geom, x, old, weight, bias, slots, accepted = fixture(8, dtype, [4] * 4)
    dim, cols = old.size(1), old.size(2)
    elem = old.element_size()
    pitch = dim + 16 // elem  # 16-byte aligned, not 64-byte aligned.
    stride = math_ceil(cols * pitch, 64 // elem)
    storage = torch.full((8 * stride,), -3.125, device="xpu", dtype=dtype)
    state = storage.as_strided((8, dim, cols), (stride, 1, pitch))
    state.copy_(old)
    expected, raw = reference(
        x,
        state,
        weight,
        bias,
        [4] * 4,
        slots.cpu(),
        accepted.cpu(),
        geom,
        norm,
        True,
        1e-6,
    )
    expected_storage = storage.cpu().clone()
    expected_storage.as_strided(state.shape, state.stride()).copy_(raw)
    actual = causal_conv1d_update(
        x.reshape(4, 4, -1),
        state,
        weight,
        bias=bias,
        conv_state_indices=slots,
        num_accepted_tokens=accepted,
        apply_qkv_split=False,
        apply_l2norm=norm,
        **geom,
    )
    torch.testing.assert_close(
        actual.cpu().reshape_as(expected), expected, atol=2e-2, rtol=2e-2
    )
    assert torch.equal(storage.cpu(), expected_storage)


def math_ceil(value, multiple):
    return (value + multiple - 1) // multiple * multiple


@pytest.mark.parametrize(
    "dtype,eps", itertools.product([torch.bfloat16, torch.float32], [1e-6, 1e-4])
)
def test_zero_and_small_heads(dtype, eps):
    geom, x, state, weight, _, slots, accepted = fixture(4, dtype, [4] * 4)
    x.zero_()
    state.zero_()
    # Small Q/K bias exercises epsilon-dominated normalization.
    bias = torch.full((x.size(-1),), 1e-5, device="xpu", dtype=x.dtype)
    bias[:128].zero_()
    expected, raw = reference(
        x,
        state,
        weight,
        bias,
        [4] * 4,
        slots.cpu(),
        accepted.cpu(),
        geom,
        True,
        True,
        eps,
    )
    actual = causal_conv1d_update(
        x.reshape(4, 4, -1),
        state,
        weight,
        bias=bias,
        conv_state_indices=slots,
        num_accepted_tokens=accepted,
        apply_l2norm=True,
        l2norm_eps=eps,
        **geom,
    )
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(
        actual.cpu().reshape_as(expected), expected, atol=1e-5, rtol=2e-2
    )
    assert torch.equal(state.cpu(), raw)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_split_normalized_outputs_feed_gdn_mtp(dtype):
    geom, x, state, weight, bias, slots, accepted = fixture(4, dtype, [4] * 4)
    expected, _ = reference(
        x,
        state,
        weight,
        bias,
        [4] * 4,
        slots.cpu(),
        accepted.cpu(),
        geom,
        True,
        True,
        1e-6,
    )
    actual = causal_conv1d_update(
        x.reshape(4, 4, -1),
        state,
        weight,
        bias=bias,
        conv_state_indices=slots,
        num_accepted_tokens=accepted,
        apply_qkv_split=True,
        apply_l2norm=True,
        **geom,
    )
    ref_qkv = tuple(
        t.reshape(4, 4, 4, 128).to("xpu").contiguous()
        for t in expected.split(512, dim=-1)
    )
    initial = torch.randn(8, 4, 128, 128, device="xpu", dtype=torch.float32) * 0.01
    gates = dict(
        A_log=torch.zeros(4, device="xpu", dtype=torch.float32),
        a=torch.zeros(4, 4, 4, device="xpu", dtype=torch.bfloat16),
        dt_bias=torch.zeros(4, device="xpu", dtype=torch.float32),
        b=torch.zeros(4, 4, 4, device="xpu", dtype=torch.bfloat16),
    )
    outputs = []
    for qkv in [actual, ref_qkv]:
        result, final = gated_delta_rule_mtp(
            *qkv,
            initial.clone(),
            slots,
            **gates,
            use_qk_l2norm=False,
            disable_state_update=False,
        )
        outputs.append((result.cpu(), final.cpu()))
    for a, b in zip(*outputs):
        torch.testing.assert_close(a, b, atol=2e-2, rtol=2e-2)
