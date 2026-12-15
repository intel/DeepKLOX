# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Tests for gated_delta_rule_verify (speculative verify with a replay log).
#
# A chain of verify steps runs against an fp64 sequential reference: after each
# step a random accepted length n in [1, len] is drawn and the next step replays
# n - 1 log entries, so every accepted length is exercised. The replay is also
# checked to be bit-exact against the optional per-token checkpoints.

from __future__ import annotations

import math

import pytest
import torch

from ..utils import get_scope_params
from .reference_delta_rule import qk_l2norm, verify_delta_rule
from deepklox import _C
from deepklox.gdn_interface import (
    gated_delta_rule_verify,
    gated_delta_rule_prepare_verify_tensor,
    gated_delta_rule_verify_state_size,
)

pytestmark = pytest.mark.skipif(
    not hasattr(_C, "gated_delta_rule_verify")
    or not torch.xpu.is_available()
    or not _C.is_xe3p(),
    reason="gated_delta_rule_verify needs an Xe3p device and a gdn build",
)

K = 128

# ``full`` runs the case matrix below; ``ci`` a subset that still reaches each
# launch (per-token widths 1-2, 3-4, 5-6, 7-8; the row-major 16-row tile at
# widths 1-2 and 3-4, the 32-row one at 3-4). DEEPKLOX_KERNEL_TEST_SCOPE=ci|full
# selects.
FULL_SCOPE_PARAMS = {
    "test_prepared_verify_tensor_preserves_accepted_state": {"width": [1, 4]},
    "test_verify_chain_matches_sequential_reference": {
        "width": [1, 2, 3, 4, 5, 6, 7, 8],
        "varlen": [False, True],
    },
    "test_verify_chain_shapes": {
        "V, H, HV": [(64, 4, 4), (128, 16, 32), (256, 2, 4), (64, 8, 32), (256, 8, 32)],
        "l2norm": [True, False],
    },
    # 176 x 24 heads >= 4096: an fp32 pool at 4 tokens takes the 32-row tile.
    "test_verify_batch_sizes": {"B": [1, 20, 64, 176]},
    "test_verify_many_heads": {
        "width, V": [(1, 64), (2, 64), (2, 256), (3, 128), (4, 256)]
    },
    # B = width at 24 v-heads takes the per-token kernel below 4 tokens, at 48
    # the row-major 16-row tile; 32 x 128 fp32 heads take the 32-row tile at 3
    # and 4 tokens.
    "test_replay_is_bitexact_with_checkpoints": {
        "width, B, HV": [
            (2, 2, 24),
            (3, 3, 24),
            (6, 6, 24),
            (8, 8, 24),
            (2, 2, 48),
            (3, 3, 48),
            (4, 4, 48),
            (2, 32, 128),
            (3, 32, 128),
            (4, 32, 128),
        ],
        "l2norm": [True, False],
    },
    "test_converted_dtypes_match_native": {
        "varlen": [False, True],
        "gate_dtype": [torch.bfloat16, torch.float16],
    },
    # A bf16 pool is the only one that takes the row-major kernel at width 1.
    "test_bf16_state_chain_matches_sequential_reference": {
        "width": [1, 2, 3, 4, 6, 8],
        "varlen": [False, True],
    },
}

CI_SCOPE_PARAMS = {
    "test_prepared_verify_tensor_preserves_accepted_state": {"width": [4]},
    "test_verify_chain_matches_sequential_reference": {
        "width": [4, 8],
        "varlen": [True],
    },
    "test_verify_chain_shapes": {
        "V, H, HV": [(256, 2, 4), (256, 8, 32)],
        "l2norm": [False],
    },
    "test_verify_batch_sizes": {"B": [20, 176]},
    "test_verify_many_heads": {"width, V": [(2, 64)]},
    "test_replay_is_bitexact_with_checkpoints": {
        "width, B, HV": [
            (2, 2, 24),
            (6, 6, 24),
            (8, 8, 24),
            (2, 2, 48),
            (3, 3, 48),
            (4, 32, 128),
        ],
        "l2norm": [True],
    },
    "test_converted_dtypes_match_native": {
        "varlen": [True],
        "gate_dtype": [torch.bfloat16],
    },
    "test_bf16_state_chain_matches_sequential_reference": {
        "width": [4],
        "varlen": [True],
    },
}

SCOPE_PARAMS = {
    name: get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS, name)
    for name in FULL_SCOPE_PARAMS
}


# B * HV picks the launch: below 96 heads the per-token kernel, from 96 the
# row-major one (up to 4 tokens, 2 to 4 on an fp32 pool), with 32 rows per
# sub-group for fp32 pools at 3-4 tokens from 4096. The small fixed-batch tests
# run both kernels.
HV_BOTH_KERNELS = pytest.mark.parametrize(
    "HV", [24, 48], ids=["per-token", "row-major"]
)
# The same at B 6: 48 or 144 heads.
HV_BOTH_KERNELS_B6 = pytest.mark.parametrize(
    "HV", [8, 24], ids=["per-token", "row-major"]
)

_SP = SCOPE_PARAMS["test_prepared_verify_tensor_preserves_accepted_state"]


@pytest.mark.parametrize("width", _SP["width"])
@HV_BOTH_KERNELS
def test_prepared_verify_tensor_preserves_accepted_state(width, HV):
    """A pool from the allocator matches a wider, strided one: outputs and state."""
    c = Chain(2, width, 8, HV, 128, seed=6)
    verify_state = gated_delta_rule_prepare_verify_tensor(
        c.log.shape[0],
        c.HV,
        c.V,
        device=c.state.device,
    )
    assert verify_state.dtype == torch.float32
    assert verify_state.is_contiguous()
    assert verify_state.shape == (c.log.shape[0], c.HV * (c.V + K // 2 + 1))
    assert gated_delta_rule_verify_state_size(c.HV, c.V) == (
        _C.gated_delta_rule_verify_state_size(c.HV, c.V)
    )
    states = [c.state.clone(), c.state.clone()]
    buffers = [verify_state, c.log.clone()]
    for accepted in (1, width, 1):
        q, k, v, a, b = c.inputs(c.B * width)
        outputs = []
        for state, buffer in zip(states, buffers):
            outputs.append(
                gated_delta_rule_verify(
                    q.view(c.B, width, c.H, K),
                    k.view(c.B, width, c.H, K),
                    v.view(c.B, width, c.HV, c.V),
                    state,
                    c.slots,
                    c.A_log,
                    a.view(c.B, width, c.HV),
                    c.dt_bias,
                    b.view(c.B, width, c.HV),
                    verify_state=buffer,
                    log_slots=c.log_slots,
                    num_replay=c.replay,
                    use_qk_l2norm=True,
                )
            )
        assert torch.equal(outputs[0], outputs[1])
        assert torch.equal(states[0], states[1])
        c.replay.fill_(accepted - 1)


def test_verify_tensor_rejects_invalid_allocation_contract():
    with pytest.raises(ValueError, match="non-negative"):
        gated_delta_rule_prepare_verify_tensor(-1, 24, 128, device="xpu")
    with pytest.raises(ValueError, match="XPU"):
        gated_delta_rule_prepare_verify_tensor(1, 24, 128, device="cpu")
    with pytest.raises(ValueError, match="positive"):
        gated_delta_rule_verify_state_size(0, 128)
    with pytest.raises(ValueError, match="64, 128 or 256"):
        gated_delta_rule_verify_state_size(24, 32)


def reference(S, q, k, v, a, b, A_log, dt_bias, scale, l2norm):
    """fp64 sequential delta rule from S [HV, V, K] on its device; returns
    outputs [n, HV, V] and the state after each token."""
    o, _, steps = verify_delta_rule(
        q[None],
        k[None],
        v[None],
        S.transpose(-1, -2)[None],
        A_log,
        a[None],
        dt_bias,
        b[None],
        scale_factor=scale,
        use_l2_norm=l2norm,
        cache_intermediate_states=True,
        state_dtype=torch.float64,
        compute_dtype=torch.float64,
    )
    return o[0], list(steps[0].transpose(-1, -2))


class Chain:
    """Pool, log and per-sequence reference state for a chain of verify steps."""

    def __init__(self, B, width, H, HV, V, seed, state_dtype=torch.float32):
        torch.manual_seed(seed)
        self.B, self.width, self.H, self.HV, self.V = B, width, H, HV, V
        stride = width + 2
        pool = B * stride + 3
        self.state = (torch.randn(pool, HV, V, K, device="xpu") * 0.05).to(state_dtype)
        floats = gated_delta_rule_verify_state_size(HV, V)
        entries = width - 1
        # One entry per row, rows wider than needed and strided like a paged cache;
        # NaN catches stray reads.
        self.log = torch.full(
            (B * entries + 3, floats + 40), float("nan"), device="xpu"
        )
        self.A_log = torch.randn(HV, device="xpu") * 0.5
        self.dt_bias = torch.randn(HV, device="xpu")
        base = torch.arange(B, dtype=torch.int32, device="xpu") * stride + 1
        self.slots = torch.full((B, width), -1, dtype=torch.int32, device="xpu")
        self.slots[:, 0] = base
        self.log_slots = (
            (
                torch.arange(B * entries, dtype=torch.int32, device="xpu").view(
                    B, entries
                )
                + 2
            )
            .flip(0)
            .contiguous()
        )
        self.ckpt = (
            base[:, None] + 2 + torch.arange(width, dtype=torch.int32, device="xpu")
        )
        self.truth = [self.state[int(s)].double().clone() for s in base]
        self.replay = torch.zeros(B, dtype=torch.int32, device="xpu")

    def inputs(self, n):
        def mk(*s, f=1.0):
            return (torch.randn(*s, device="xpu") * f).to(torch.bfloat16)

        return (
            mk(n, self.H, K),
            mk(n, self.H, K),
            mk(n, self.HV, self.V),
            mk(n, self.HV, f=2.0),
            mk(n, self.HV, f=2.0),
        )


def run_chain(
    B,
    width,
    H,
    HV,
    V,
    steps,
    varlen,
    l2norm,
    inactive,
    seed=0,
    state_dtype=torch.float32,
    rowwise=False,
):
    """Worst output and state error over the chain. By default relative to the
    tensor's largest reference value; ``rowwise`` divides each output element
    by |S row| * |q| and each state row's L2 error by that row's norm."""
    c = Chain(B, width, H, HV, V, seed, state_dtype)
    scale = 1.0 / math.sqrt(K) if l2norm else 0.02
    if inactive:
        c.slots[inactive] = -1
    worst_o = worst_s = 0.0
    gen = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        lens = [width] * B
        if varlen:
            lens = [int(x) for x in torch.randint(0, width + 1, (B,), generator=gen)]
        cu = (
            torch.tensor([0] + lens, dtype=torch.int32)
            .cumsum(0)
            .to(torch.int32)
            .to("xpu")
        )
        n = int(cu[-1])
        q, k, v, a, b = c.inputs(n)
        shape = (1, n) if varlen else (B, width)
        out = gated_delta_rule_verify(
            q.view(*shape, H, K),
            k.view(*shape, H, K),
            v.view(*shape, HV, V),
            c.state,
            c.slots,
            c.A_log,
            a.view(*shape, HV),
            c.dt_bias,
            b.view(*shape, HV),
            scale=scale,
            verify_state=c.log,
            log_slots=c.log_slots,
            num_replay=c.replay,
            cu_seqlens=cu if varlen else None,
            use_qk_l2norm=l2norm,
        ).view(n, HV, V)
        # A sequence without tokens this step keeps its pending replay.
        replay = c.replay.cpu().clone()
        for i in range(B):
            s0, L = int(cu[i]), lens[i]
            if int(c.slots[i, 0]) < 0:
                assert torch.all(out[s0 : s0 + L] == 0)
                continue
            if L == 0:
                continue
            assert torch.isfinite(out[s0 : s0 + L]).all()
            assert torch.isfinite(c.state[int(c.slots[i, 0])]).all()
            ref_o, ref_s = reference(
                c.truth[i],
                q[s0 : s0 + L],
                k[s0 : s0 + L],
                v[s0 : s0 + L],
                a[s0 : s0 + L],
                b[s0 : s0 + L],
                c.A_log,
                c.dt_bias,
                scale,
                l2norm,
            )
            got = c.state[int(c.slots[i, 0])].double()
            if rowwise:
                qh = q[s0 : s0 + L].double().repeat_interleave(HV // H, 1)
                if l2norm:
                    qh = qk_l2norm(qh)
                rows = (
                    torch.stack(ref_s).norm(dim=-1)
                    * (scale * qh.norm(dim=-1))[..., None]
                )
                err_o = (out[s0 : s0 + L].double() - ref_o).abs() / rows.clamp_min(
                    1e-30
                )
                err_s = (got - ref_s[0]).norm(dim=-1) / ref_s[0].norm(dim=-1).clamp_min(
                    1e-30
                )
            else:
                err_o = (
                    out[s0 : s0 + L].double() - ref_o
                ).abs() / ref_o.abs().max().clamp_min(1e-9)
                err_s = (got - ref_s[0]).abs() / ref_s[0].abs().max().clamp_min(1e-9)
            worst_o = max(worst_o, err_o.max().item())
            worst_s = max(worst_s, err_s.max().item())
            accepted = int(torch.randint(1, L + 1, (), generator=gen))
            c.truth[i] = ref_s[accepted - 1]
            replay[i] = accepted - 1
        c.replay = replay.to("xpu")
    return worst_o, worst_s


_SP = SCOPE_PARAMS["test_verify_chain_matches_sequential_reference"]


@pytest.mark.parametrize("width", _SP["width"])
@pytest.mark.parametrize("varlen", _SP["varlen"])
@pytest.mark.parametrize("HV", [8, 24])
def test_verify_chain_matches_sequential_reference(width, varlen, HV):
    # 6 x 8 heads keep the per-token kernel at every width, 6 x 24 take the
    # row-major one at 2 to 4 tokens (fp32 pool).
    worst_o, worst_s = run_chain(
        B=6,
        width=width,
        H=8,
        HV=HV,
        V=128,
        steps=5,
        varlen=varlen,
        l2norm=True,
        inactive=[2],
    )
    # bf16 outputs; fp32 state against fp64.
    assert worst_o < 1e-2
    assert worst_s < 1e-5


_SP = SCOPE_PARAMS["test_verify_chain_shapes"]


@pytest.mark.parametrize("V, H, HV", _SP["V, H, HV"])
@pytest.mark.parametrize("l2norm", _SP["l2norm"])
def test_verify_chain_shapes(V, H, HV, l2norm):
    worst_o, worst_s = run_chain(
        B=3, width=4, H=H, HV=HV, V=V, steps=4, varlen=False, l2norm=l2norm, inactive=[]
    )
    assert worst_o < 1e-2
    assert worst_s < 1e-5


def bf16_state_chain_tolerance(steps):
    """Row-wise bounds for a bf16 pool against the fp64 reference: (output, state).

    Each step stores the state once, rounding every row by at most u = 2^-8 of
    its norm, and the replay restarts from the rounded value. With |k| = 1,
    alpha <= 1 and beta in (0, 1) the update maps each V row's error by
    alpha * (I - beta k k^T), a contraction, so stored errors add up but do not
    grow: a state row is off by at most steps * u of the largest norm it had
    along the chain. An output element, a row times q, adds its own bf16
    rounding: (steps + 1) * u of |S row| * |q|. The test divides by the current
    row norm, so the bounds assume rows do not shrink much over a few steps.
    """
    u = 2.0**-8
    return (steps + 1) * u, steps * u


_SP = SCOPE_PARAMS["test_bf16_state_chain_matches_sequential_reference"]


@pytest.mark.parametrize("width", _SP["width"])
@pytest.mark.parametrize("varlen", _SP["varlen"])
@pytest.mark.parametrize("HV", [8, 24])
def test_bf16_state_chain_matches_sequential_reference(width, varlen, HV):
    steps = 5
    worst_o, worst_s = run_chain(
        B=6,
        width=width,
        H=8,
        HV=HV,
        V=128,
        steps=steps,
        varlen=varlen,
        l2norm=True,
        inactive=[2],
        state_dtype=torch.bfloat16,
        rowwise=True,
    )
    tol_o, tol_s = bf16_state_chain_tolerance(steps)
    assert worst_o < tol_o
    assert worst_s < tol_s


@pytest.mark.parametrize(
    "offset,pad",
    [(0, 0), (8, 0), (0, 8), (1, 0)],
    ids=["64B-slots", "16B-base", "16B-stride", "2B-base"],
)
@HV_BOTH_KERNELS_B6
@pytest.mark.parametrize("width", [2, 4])
def test_bf16_state_rounds_once_per_store(offset, pad, HV, width):
    """A bf16 pool against an fp32 pool holding the same values: equal output and
    every stored slot equal to the fp32 store rounded to bf16. The pool base
    offset and slot padding (bf16 elements) pick the L2-uncached, write-back or
    2-byte path; storage outside the slots must stay untouched."""
    B, H, V = 6, 8, 128
    c = Chain(B, width, H, HV, V, seed=3)
    c.slots[:, 1:] = c.ckpt[:, : width - 1]
    c.slots[2] = -1
    state32 = c.state.to(torch.bfloat16).float()
    pool, slot = state32.size(0), state32[0].numel()
    storage = torch.zeros(
        offset + pool * (slot + pad), dtype=torch.bfloat16, device="xpu"
    )
    state16 = storage.as_strided(
        state32.shape, (slot + pad, V * K, K, 1), storage_offset=offset
    )
    state16.copy_(state32)
    q, k, v, a, b = c.inputs(B * width)
    args = dict(
        q=q.view(B, width, H, K),
        k=k.view(B, width, H, K),
        v=v.view(B, width, HV, V),
        state_slots=c.slots,
        A_log=c.A_log,
        a=a.view(B, width, HV),
        dt_bias=c.dt_bias,
        b=b.view(B, width, HV),
        use_qk_l2norm=True,
    )
    out32 = gated_delta_rule_verify(state=state32, **args)
    expected = torch.zeros_like(storage)
    expected.as_strided(state32.shape, state16.stride(), offset).copy_(
        state32.to(torch.bfloat16)
    )
    out16 = gated_delta_rule_verify(state=state16, **args)
    torch.testing.assert_close(out16, out32, atol=0, rtol=0)
    torch.testing.assert_close(storage, expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "offset,pad",
    [(0, 0), (8, 0), (0, 8), (1, 0)],
    ids=["64B-slots", "32B-base", "32B-stride", "4B-base"],
)
@pytest.mark.parametrize(
    "B, HV", [(6, 8), (6, 24), (32, 128)], ids=["per-token", "row-major", "row-32"]
)
@pytest.mark.parametrize("width", [2, 4])
def test_fp32_state_layouts_match_contiguous(offset, pad, B, HV, width):
    """An fp32 pool against a contiguous one holding the same values: equal
    output and states. The pool base offset and slot padding (fp32 elements)
    pick the L2-uncached slice messages (64 B slots) or the 4-byte path; storage
    outside the slots must stay untouched."""
    H, V = 8, 128
    c = Chain(B, width, H, HV, V, seed=3)
    c.slots[:, 1:] = c.ckpt[:, : width - 1]
    c.slots[2] = -1
    ref = c.state.clone()
    pool, slot = ref.size(0), ref[0].numel()
    storage = torch.zeros(
        offset + pool * (slot + pad), dtype=torch.float32, device="xpu"
    )
    state = storage.as_strided(
        ref.shape, (slot + pad, V * K, K, 1), storage_offset=offset
    )
    state.copy_(ref)
    q, k, v, a, b = c.inputs(B * width)
    args = {
        "q": q.view(B, width, H, K),
        "k": k.view(B, width, H, K),
        "v": v.view(B, width, HV, V),
        "state_slots": c.slots,
        "A_log": c.A_log,
        "a": a.view(B, width, HV),
        "dt_bias": c.dt_bias,
        "b": b.view(B, width, HV),
        "use_qk_l2norm": True,
    }
    out_ref = gated_delta_rule_verify(state=ref, **args)
    expected = torch.zeros_like(storage)
    expected.as_strided(ref.shape, state.stride(), offset).copy_(ref)
    out = gated_delta_rule_verify(state=state, **args)
    torch.testing.assert_close(out, out_ref, atol=0, rtol=0)
    torch.testing.assert_close(storage, expected, atol=0, rtol=0)


_SP = SCOPE_PARAMS["test_verify_batch_sizes"]


@pytest.mark.parametrize("B", _SP["B"])
def test_verify_batch_sizes(B):
    worst_o, worst_s = run_chain(
        B=B,
        width=4,
        H=8,
        HV=24,
        V=128,
        steps=3,
        varlen=False,
        l2norm=True,
        inactive=[B - 1] if B > 1 else [],
    )
    assert worst_o < 1e-2
    assert worst_s < 1e-5


_SP = SCOPE_PARAMS["test_verify_many_heads"]


@pytest.mark.parametrize("width, V", _SP["width, V"])
def test_verify_many_heads(width, V):
    """32 x 128 = 4096 heads: an fp32 pool takes the 32-row tile at 3-4
    tokens."""
    worst_o, worst_s = run_chain(
        B=32,
        width=width,
        H=8,
        HV=128,
        V=V,
        steps=3,
        varlen=True,
        l2norm=True,
        inactive=[5],
    )
    assert worst_o < 1e-2
    assert worst_s < 1e-5


_SP = SCOPE_PARAMS["test_replay_is_bitexact_with_checkpoints"]


@pytest.mark.parametrize("width, B, HV", _SP["width, B, HV"])
@pytest.mark.parametrize("l2norm", _SP["l2norm"])
def test_replay_is_bitexact_with_checkpoints(width, B, HV, l2norm):
    """Replaying n log entries onto the stored state equals the checkpoint after token n."""
    # Sequence i replays i % width entries, so every count 0..width-1 occurs.
    H, V = 8, 128
    c = Chain(B, width, H, HV, V, seed=1)
    slots = c.slots.clone()
    slots[:, 1:] = c.ckpt[:, 1:]
    q, k, v, a, b = c.inputs(B * width)
    shape = (B, width)
    gated_delta_rule_verify(
        q.view(*shape, H, K),
        k.view(*shape, H, K),
        v.view(*shape, HV, V),
        c.state,
        slots,
        c.A_log,
        a.view(*shape, HV),
        c.dt_bias,
        b.view(*shape, HV),
        verify_state=c.log,
        log_slots=c.log_slots,
        use_qk_l2norm=l2norm,
    )
    replay = torch.arange(B, dtype=torch.int32, device="xpu") % width
    # Sequence i resumes from token replay[i]: once from the base slot plus the log, once
    # from a copy of the matching checkpoint with nothing to replay.
    resume = c.state.clone()
    from_ckpt = c.slots.clone()
    for i in range(B):
        r = int(replay[i])
        if r:
            resume[int(c.slots[i, 0])] = c.state[int(slots[i, r])]
    q, k, v, a, b = c.inputs(B * width)
    outs = []
    for state, rp in ((c.state, replay), (resume, torch.zeros_like(replay))):
        outs.append(
            gated_delta_rule_verify(
                q.view(*shape, H, K),
                k.view(*shape, H, K),
                v.view(*shape, HV, V),
                state,
                from_ckpt,
                c.A_log,
                a.view(*shape, HV),
                c.dt_bias,
                b.view(*shape, HV),
                verify_state=c.log.clone(),
                log_slots=c.log_slots,
                num_replay=rp,
                use_qk_l2norm=l2norm,
            )
        )
    assert torch.equal(outs[0], outs[1])
    base = c.slots[:, 0].long()
    assert torch.equal(c.state[base], resume[base])


@pytest.mark.parametrize(
    "B, HV", [(3, 24), (3, 48), (32, 128)], ids=["per-token", "row-major", "row-32"]
)
def test_checkpoint_columns_match_reference(B, HV):
    width, H, V = 4, 8, 128
    c = Chain(B, width, H, HV, V, seed=2)
    slots = c.slots.clone()
    slots[:, 1:] = c.ckpt[:, 1:]
    slots[1, 2] = -1  # a skipped checkpoint
    q, k, v, a, b = c.inputs(B * width)
    shape = (B, width)
    gated_delta_rule_verify(
        q.view(*shape, H, K),
        k.view(*shape, H, K),
        v.view(*shape, HV, V),
        c.state,
        slots,
        c.A_log,
        a.view(*shape, HV),
        c.dt_bias,
        b.view(*shape, HV),
        use_qk_l2norm=True,
    )
    for i in range(B):
        _, ref = reference(
            c.truth[i],
            q[i * width : (i + 1) * width],
            k[i * width : (i + 1) * width],
            v[i * width : (i + 1) * width],
            a[i * width : (i + 1) * width],
            b[i * width : (i + 1) * width],
            c.A_log,
            c.dt_bias,
            1.0 / math.sqrt(K),
            True,
        )
        for t in range(width):
            slot = int(slots[i, t])
            if slot < 0:
                continue
            got = c.state[slot].double()
            assert ((got - ref[t]).abs().max() / ref[t].abs().max()).item() < 1e-5


@HV_BOTH_KERNELS
def test_inactive_sequence_leaves_state_and_log(HV):
    B, width, H, V = 2, 4, 8, 128
    c = Chain(B, width, H, HV, V, seed=3)
    c.slots[0] = -1
    before_state, before_log = c.state.clone(), c.log.clone()
    q, k, v, a, b = c.inputs(B * width)
    shape = (B, width)
    out = gated_delta_rule_verify(
        q.view(*shape, H, K),
        k.view(*shape, H, K),
        v.view(*shape, HV, V),
        c.state,
        c.slots,
        c.A_log,
        a.view(*shape, HV),
        c.dt_bias,
        b.view(*shape, HV),
        verify_state=c.log,
        log_slots=c.log_slots,
        num_replay=torch.full((B,), 3, dtype=torch.int32, device="xpu"),
        use_qk_l2norm=True,
    )
    assert torch.all(out[0] == 0)
    other = [s for s in range(c.state.shape[0]) if s != int(c.slots[1, 0])]
    assert torch.equal(c.state[other], before_state[other])
    written = set(c.log_slots[1].tolist())
    keep = [s for s in range(c.log.shape[0]) if s not in written]
    assert torch.equal(c.log[keep].nan_to_num(7.0), before_log[keep].nan_to_num(7.0))


@pytest.mark.skipif(
    not hasattr(torch.xpu, "XPUGraph"), reason="torch.xpu graph capture unavailable"
)
@pytest.mark.parametrize("varlen", [False, True])
@pytest.mark.parametrize(
    "B, HV, state_dtype",
    [(2, 24, torch.float32), (4, 48, torch.bfloat16), (32, 128, torch.float32)],
    ids=["per-token", "row-major", "row-32"],
)
def test_verify_graph_replay(B, HV, state_dtype, varlen):
    """A captured verify, replayed after q, k, v, the gates, the slots, the
    replay counts and (varlen) the sequence lengths change in place, matches an
    eager call on the same inputs bit for bit: output, pool and log."""
    width, H, V = 4, 8, 128
    n = B * width
    shape = (1, n) if varlen else (B, width)
    c = Chain(B, width, H, HV, V, seed=11, state_dtype=state_dtype)
    c.slots[:, 1:] = c.ckpt[:, : width - 1]
    q, k, v, a, b = c.inputs(n)
    cu = torch.arange(B + 1, dtype=torch.int32, device="xpu") * width
    slots = c.slots.clone()
    replay = torch.zeros(B, dtype=torch.int32, device="xpu")

    def run(state, log, out):
        gated_delta_rule_verify(
            q.view(*shape, H, K),
            k.view(*shape, H, K),
            v.view(*shape, HV, V),
            state,
            slots,
            c.A_log,
            a.view(*shape, HV),
            c.dt_bias,
            b.view(*shape, HV),
            output=out.view(*shape, HV, V),
            verify_state=log,
            log_slots=c.log_slots,
            num_replay=replay,
            cu_seqlens=cu if varlen else None,
            use_qk_l2norm=True,
        )

    # A first eager step fills every log entry, so any replay count reads data.
    run(c.state, c.log, torch.empty(n, HV, V, dtype=torch.bfloat16, device="xpu"))
    state0, log0 = c.state, c.log
    g_state, g_log = state0.clone(), log0.clone()
    g_out = torch.zeros(n, HV, V, dtype=torch.bfloat16, device="xpu")
    side = torch.xpu.Stream()
    side.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(side):
        run(state0.clone(), log0.clone(), torch.zeros_like(g_out))
    torch.xpu.current_stream().wait_stream(side)
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph, stream=side):
        run(g_state, g_log, g_out)

    gen = torch.Generator().manual_seed(11)
    for step in range(3):
        if step:
            for x, y in zip((q, k, v, a, b), c.inputs(n)):
                x.copy_(y)
            slots.copy_(slots.roll(1, 0))
            replay.copy_(torch.randint(0, width, (B,), generator=gen))
            if varlen:
                lens = torch.randint(0, width + 1, (B,), generator=gen)
                cu[1:].copy_(lens.cumsum(0))
        g_state.copy_(state0)
        g_log.copy_(log0)
        g_out.zero_()
        graph.replay()
        e_state, e_log = state0.clone(), log0.clone()
        e_out = torch.zeros_like(g_out)
        run(e_state, e_log, e_out)
        torch.xpu.synchronize()
        assert torch.equal(g_out, e_out), f"replay {step}: outputs differ from eager"
        assert torch.equal(g_state, e_state), f"replay {step}: pools differ from eager"
        assert torch.equal(g_log.nan_to_num(7.0), e_log.nan_to_num(7.0)), (
            f"replay {step}: logs differ from eager"
        )


def test_rejects_bad_arguments():
    c = Chain(2, 4, 8, 24, 128, seed=4)
    q, k, v, a, b = c.inputs(8)

    def args(**kw):
        base = dict(
            q=q.view(2, 4, 8, K),
            k=k.view(2, 4, 8, K),
            v=v.view(2, 4, 24, 128),
            state=c.state,
            state_slots=c.slots,
            A_log=c.A_log,
            a=a.view(2, 4, 24),
            dt_bias=c.dt_bias,
            b=b.view(2, 4, 24),
        )
        return {**base, **kw}

    with pytest.raises(RuntimeError, match="int32 or int64"):
        gated_delta_rule_verify(**args(state_slots=c.slots.float()))
    with pytest.raises(RuntimeError, match="float32, float16 or bfloat16"):
        gated_delta_rule_verify(**args(A_log=c.A_log.long()))
    with pytest.raises(RuntimeError, match="verify_state_size"):
        gated_delta_rule_verify(
            **args(verify_state=c.log[:, :100], log_slots=c.log_slots)
        )
    with pytest.raises(TypeError, match="float32/bfloat16"):
        gated_delta_rule_verify(**args(state=c.state.to(torch.float16)))
    # The messages name the Python arguments.
    with pytest.raises(RuntimeError, match="verify_state requires log_slots"):
        gated_delta_rule_verify(**args(verify_state=c.log))
    with pytest.raises(RuntimeError, match="need verify_state"):
        gated_delta_rule_verify(**args(log_slots=c.log_slots))


_SP = SCOPE_PARAMS["test_converted_dtypes_match_native"]


@pytest.mark.parametrize("varlen", _SP["varlen"])
@pytest.mark.parametrize("gate_dtype", _SP["gate_dtype"])
def test_converted_dtypes_match_native(varlen, gate_dtype):
    """int64 and strided index tensors, fp16 / bf16 A_log and dt_bias: bitwise
    the run with int32 indices and the same gates in fp32.

    Two steps, so the second replays the log the first wrote.
    """
    B, width, H, HV, V = 5, 4, 2, 4, 128
    n = B * width
    shape = (1, n) if varlen else (B, width)
    cu = torch.arange(B + 1, dtype=torch.int32, device="xpu") * width
    results = []
    for native in (True, False):
        c = Chain(B, width, H, HV, V, seed=8)
        c.slots[1] = -1
        A_log, dt_bias = c.A_log.to(gate_dtype), c.dt_bias.to(gate_dtype)
        if native:
            A_log, dt_bias = A_log.float(), dt_bias.float()
        outs = []
        for step in range(2):
            q, k, v, a, b = c.inputs(n)
            index = dict(
                state_slots=c.slots,
                log_slots=c.log_slots,
                num_replay=c.replay.fill_(step * (width - 1)),
                cu_seqlens=cu if varlen else None,
            )
            if not native:
                index = {
                    name: None if t is None else t.long() for name, t in index.items()
                }
                # A column-major view: not contiguous.
                slots = torch.empty(width, B, dtype=torch.int64, device="xpu").t()
                index["state_slots"] = slots.copy_(c.slots)
            outs.append(
                gated_delta_rule_verify(
                    q.view(*shape, H, K),
                    k.view(*shape, H, K),
                    v.view(*shape, HV, V),
                    c.state,
                    A_log=A_log,
                    a=a.view(*shape, HV),
                    dt_bias=dt_bias,
                    b=b.view(*shape, HV),
                    verify_state=c.log,
                    use_qk_l2norm=True,
                    **index,
                )
            )
        results.append((*outs, c.state, c.log.nan_to_num(0.0)))
    for native, converted in zip(*results):
        assert torch.equal(native, converted)


def test_native_dtypes_launch_one_kernel():
    """Contiguous int32 indices and fp32 gates are not copied: one kernel per call."""
    from torch.profiler import ProfilerActivity, profile

    B, width, H, HV, V = 2, 4, 8, 24, 128
    c = Chain(B, width, H, HV, V, seed=9)
    q, k, v, a, b = c.inputs(B * width)
    shape = (B, width)

    def kernels(**kw):
        args = dict(
            state_slots=c.slots,
            A_log=c.A_log,
            dt_bias=c.dt_bias,
            verify_state=c.log,
            log_slots=c.log_slots,
            num_replay=c.replay,
        )
        args.update(kw)

        def call():
            gated_delta_rule_verify(
                q.view(*shape, H, K),
                k.view(*shape, H, K),
                v.view(*shape, HV, V),
                c.state,
                a=a.view(*shape, HV),
                b=b.view(*shape, HV),
                use_qk_l2norm=True,
                **args,
            )

        call()
        torch.xpu.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.XPU]) as prof:
            call()
            torch.xpu.synchronize()
        return [
            ev.key
            for ev in prof.key_averages()
            if ev.device_type.name == "XPU" and ev.self_device_time_total > 0
        ]

    native = kernels()
    assert len(native) == 1 and "GdnVerifyKernel" in native[0], native
    converted = kernels(state_slots=c.slots.long(), A_log=c.A_log.bfloat16())
    assert len(converted) > 1, converted


@HV_BOTH_KERNELS
def test_log_ends_at_first_negative_slot(HV):
    """A negative log slot truncates the log: nothing is written or replayed past it."""
    B, width, H, V = 2, 4, 8, 128
    c = Chain(B, width, H, HV, V, seed=5)
    # Sequence 0 records one entry; its later slot stays a valid, unwritten
    # (NaN) row, so a replay past the terminator would read it.
    c.log_slots[0, 1] = -1
    shape = (B, width)
    steps = [c.inputs(B * width) for _ in range(2)]
    state0, log0 = c.state.clone(), c.log.clone()

    def run(second_replay):
        state, log = state0.clone(), log0.clone()
        outs = []
        for (q, k, v, a, b), replay in zip(steps, ([0, 0], second_replay)):
            outs.append(
                gated_delta_rule_verify(
                    q.view(*shape, H, K),
                    k.view(*shape, H, K),
                    v.view(*shape, HV, V),
                    state,
                    c.slots,
                    c.A_log,
                    a.view(*shape, HV),
                    c.dt_bias,
                    b.view(*shape, HV),
                    verify_state=log,
                    log_slots=c.log_slots,
                    num_replay=torch.tensor(replay, dtype=torch.int32, device="xpu"),
                    use_qk_l2norm=True,
                )
            )
        return outs, state, log

    outs, state, log = run([3, 3])
    written = {int(c.log_slots[0, 0])} | set(c.log_slots[1].tolist())
    for row in range(log.shape[0]):
        if row not in written:
            assert torch.equal(log[row].nan_to_num(7.0), log0[row].nan_to_num(7.0))
    # Replaying 3 must stop at the terminator, matching a replay of exactly 1.
    ref_outs, ref_state, _ = run([1, 3])
    for out, ref in zip(outs, ref_outs):
        assert torch.equal(out, ref)
    seq0 = int(c.slots[0, 0])
    assert torch.isfinite(state[seq0]).all()
    assert torch.equal(state, ref_state)
