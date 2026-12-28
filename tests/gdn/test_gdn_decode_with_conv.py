# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""gated_delta_rule_decode_with_conv against causal_conv1d_update + gated_delta_rule_decode.

The op must match causal_conv1d_update(apply_qkv_split=True) followed by
gated_delta_rule_decode(use_qk_l2norm=True) bit for bit: the output, the GDN
state pool and the conv state pool, including the slots and padding it must
not touch.
"""

from __future__ import annotations

import pytest
import torch

from deepklox import _C
from deepklox.gdn_interface import (
    causal_conv1d_update,
    gated_delta_rule_decode,
    gated_delta_rule_decode_with_conv,
    prepack_causal_conv1d_weight,
)

from .reference_delta_rule import decode_delta_rule
from ..utils import get_scope_params

# Skip, rather than fail, in a deepklox build without the gdn kernel group.
pytestmark = pytest.mark.skipif(
    not hasattr(_C, "gated_delta_rule_decode_with_conv"),
    reason="gated_delta_rule_decode_with_conv needs a build with the gdn kernel group",
)

# Spare pool slots beyond the batch, so some slots are never selected.
kSpareSlots = 3
# Padding of the conv-state pool on each axis, as in vLLM's paged cache view. The channel pad
# keeps the tap stride 16 B and the slot stride 64 B aligned, as causal_conv1d_update requires.
kConvPad = (2, 3, 32)  # slots, taps, channels


def _skip_unless_xe3p():
    if not torch.xpu.is_available() or not _C.is_xe3p():
        pytest.skip("gated_delta_rule_decode_with_conv runs on Xe3p (CRI) only")


def _conv_pool(slots, dim, taps, dtype):
    """[slots, dim, taps] view with channel stride 1 into a padded buffer."""
    pad_slot, pad_tap, pad_dim = kConvPad
    buf = torch.randn(
        slots + pad_slot, taps + pad_tap, dim + pad_dim, dtype=dtype, device="xpu"
    )
    return buf, buf[:slots, :taps, :dim].transpose(1, 2)


class _Step:
    """Inputs of one decode step and two copies of the state pools."""

    def __init__(
        self,
        batch,
        heads,
        value_heads,
        head_k,
        head_v,
        width,
        state_dtype,
        conv_dtype,
        use_bias,
        pad_slot,
        seed=0,
        activation="silu",
        gate_dtype=torch.float32,
    ):
        g = torch.Generator(device="cpu").manual_seed(seed)

        def randn(*shape, dtype=torch.bfloat16, scale=1.0):
            return (torch.randn(*shape, generator=g) * scale).to(dtype).to("xpu")

        self.H, self.HV, self.K, self.V, self.W = (
            heads,
            value_heads,
            head_k,
            head_v,
            width,
        )
        self.dim = 2 * heads * head_k + value_heads * head_v
        self.x = randn(batch, self.dim)
        self.weight = randn(self.dim, width, scale=0.3)
        self.bias = randn(self.dim, scale=0.1) if use_bias else None
        self.a = randn(batch, 1, value_heads, scale=0.1)
        self.b = randn(batch, 1, value_heads)
        self.A_log = randn(value_heads, dtype=gate_dtype, scale=0.1)
        self.dt_bias = randn(value_heads, dtype=gate_dtype, scale=0.1)
        self.activation = activation
        pool = batch + kSpareSlots
        torch.manual_seed(seed)
        self.conv_buf, self.conv = _conv_pool(pool, self.dim, width - 1, conv_dtype)
        self.ssm = (
            torch.randn(pool, value_heads, head_v, head_k, device="xpu")
            .mul_(0.1)
            .to(state_dtype)
        )
        self.slots = torch.randperm(pool, generator=g)[:batch].to(torch.int32).to("xpu")
        if pad_slot and batch > 1:
            self.slots[batch // 2] = -1
        self.scale = head_k**-0.5

    def pools(self):
        conv_buf = self.conv_buf.clone()
        conv = conv_buf[: self.conv.size(0), : self.W - 1, : self.dim].transpose(1, 2)
        return conv_buf, conv, self.ssm.clone()

    def chain(self, conv, ssm, x=None):
        q, k, v = causal_conv1d_update(
            self.x if x is None else x,
            conv,
            self.weight,
            self.bias,
            self.activation,
            conv_state_indices=self.slots,
            apply_qkv_split=True,
            num_q_heads=self.H,
            num_k_heads=self.H,
            num_v_heads=self.HV,
            head_q_dim=self.K,
            head_k_dim=self.K,
            head_v_dim=self.V,
        )
        out, _ = gated_delta_rule_decode(
            q,
            k,
            v,
            None,
            self.A_log,
            self.a,
            self.dt_bias,
            self.b,
            scale=self.scale,
            use_qk_l2norm=True,
            initial_state=ssm,
            initial_state_indices=self.slots,
        )
        return out

    def op(self, conv, ssm, x=None, tap_major=True, output=None):
        return gated_delta_rule_decode_with_conv(
            self.x if x is None else x,
            self.weight,
            self.a,
            self.b,
            self.A_log,
            self.dt_bias,
            conv,
            ssm,
            self.slots,
            self.H,
            self.HV,
            self.K,
            self.V,
            bias=self.bias,
            activation=self.activation,
            scale=self.scale,
            output=output,
            weight_tap_major=prepack_causal_conv1d_weight(self.weight)
            if tap_major
            else None,
        )


def _assert_same(step, tap_major=True):
    chain_buf, chain_conv, chain_ssm = step.pools()
    op_buf, op_conv, op_ssm = step.pools()
    expected = step.chain(chain_conv, chain_ssm)
    actual = step.op(op_conv, op_ssm, tap_major=tap_major)
    torch.xpu.synchronize()
    active = step.slots >= 0
    assert torch.equal(actual[~active], torch.zeros_like(actual[~active])), (
        "pad slot output"
    )
    assert torch.equal(actual[active], expected[active]), (
        "output differs from the chain"
    )
    assert torch.equal(op_ssm, chain_ssm), "GDN state differs from the chain"
    assert torch.equal(op_buf, chain_buf), (
        "conv state (or its padding) differs from the chain"
    )


FULL_SCOPE_PARAMS = {
    "test_matches_chain": {
        "batch": [1, 2, 3, 4, 5, 8, 16, 33, 64],
        "heads": [(16, 48), (8, 24), (1, 1), (2, 6), (4, 16)],
        "state_dtype": [torch.float32, torch.bfloat16],
        "conv_dtype": [torch.bfloat16, torch.float32],
        "use_bias": [True, False],
    },
}
CI_SCOPE_PARAMS = {
    "test_matches_chain": {
        "batch": [1, 2, 4, 5, 16, 64],
        "heads": [(16, 48), (8, 24), (1, 1)],
        "use_bias": [True],
    },
}
_SP = get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS, "test_matches_chain")


@pytest.mark.parametrize("use_bias", _SP["use_bias"])
@pytest.mark.parametrize("conv_dtype", _SP["conv_dtype"], ids=str)
@pytest.mark.parametrize("state_dtype", _SP["state_dtype"], ids=str)
@pytest.mark.parametrize("heads", _SP["heads"], ids=lambda h: f"h{h[0]}v{h[1]}")
@pytest.mark.parametrize("batch", _SP["batch"])
def test_matches_chain(batch, heads, state_dtype, conv_dtype, use_bias):
    """Width 4, K = V = 128."""
    _skip_unless_xe3p()
    step = _Step(
        batch, *heads, 128, 128, 4, state_dtype, conv_dtype, use_bias, pad_slot=True
    )
    _assert_same(step)


@pytest.mark.parametrize(
    "variant",
    [
        dict(activation=None),
        dict(gate_dtype=torch.bfloat16),
        dict(gate_dtype=torch.float16),
        dict(use_bias=False),
    ],
    ids=["no_activation", "bf16_gate_params", "fp16_gate_params", "no_bias"],
)
def test_input_variants_match_chain(variant):
    """No activation, half-precision A_log / dt_bias, no bias."""
    _skip_unless_xe3p()
    kw = dict(use_bias=True) | variant
    use_bias = kw.pop("use_bias")
    step = _Step(
        4,
        8,
        24,
        128,
        128,
        4,
        torch.bfloat16,
        torch.bfloat16,
        use_bias,
        pad_slot=True,
        **kw,
    )
    _assert_same(step)


def _rejected_call(batch, head_k=128, **change):
    """The op on a valid step with one input replaced."""
    step = _Step(
        batch,
        16,
        48,
        head_k,
        128,
        4,
        torch.bfloat16,
        torch.bfloat16,
        True,
        pad_slot=False,
    )
    _, conv, ssm = step.pools()
    args = dict(
        x=step.x,
        weight=step.weight,
        a=step.a,
        b=step.b,
        A_log=step.A_log,
        dt_bias=step.dt_bias,
        conv_state=conv,
        initial_state=ssm,
        cache_indices=step.slots,
        num_k_heads=step.H,
        num_v_heads=step.HV,
        head_k_dim=step.K,
        head_v_dim=step.V,
        bias=step.bias,
    )
    args.update({k: v(step, args) for k, v in change.items()})
    conv_before, ssm_before = conv.clone(), ssm.clone()
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        gated_delta_rule_decode_with_conv(**args)
    assert torch.equal(conv, conv_before), "a rejected call rolled conv_state"
    assert torch.equal(ssm, ssm_before), "a rejected call wrote initial_state"


@pytest.mark.parametrize(
    "change",
    [
        {"x": lambda s, a: a["x"][:, :-8]},
        {"x": lambda s, a: torch.cat([a["x"], a["x"][:, :8]], dim=1)[:, :-8]},
        {"cache_indices": lambda s, a: a["cache_indices"].long()},
        {"activation": lambda s, a: "relu"},
        {"A_log": lambda s, a: a["A_log"].to(torch.int32)},
        {
            "output": lambda s, a: torch.empty(
                s.x.size(0), 1, s.HV, s.V, dtype=torch.float32, device="xpu"
            )
        },
        {
            "output": lambda s, a: a["x"]
            .reshape(-1)[: s.x.size(0) * s.HV * s.V]
            .view(s.x.size(0), 1, s.HV, s.V)
        },
        {
            "output": lambda s, a: a["initial_state"]
            .reshape(-1)[: s.x.size(0) * s.HV * s.V]
            .view(s.x.size(0), 1, s.HV, s.V)
        },
        {"scale": lambda s, a: -1.0},
        {"scale": lambda s, a: float("nan")},
        {"initial_state": lambda s, a: a["initial_state"].half()},
        {"initial_state": lambda s, a: a["initial_state"][..., :64]},
        {
            "initial_state": lambda s, a: torch.cat([a["initial_state"]] * 2, dim=-1)[
                ..., : s.K
            ]
        },
        {
            "initial_state": lambda s, a: a["initial_state"][:1].expand_as(
                a["initial_state"]
            )
        },
        {"x": lambda s, a: a["x"].unsqueeze(1).expand(-1, 2, -1)},
        {"a": lambda s, a: a["a"].float()},
        {"b": lambda s, a: a["b"][..., :-1]},
        {"A_log": lambda s, a: a["A_log"][:-1]},
        {
            "initial_state": lambda s, a: torch.cat(
                [a["initial_state"], a["initial_state"][:1]]
            )
        },
    ],
    ids=[
        "x_width",
        "strided_x",
        "int64_indices",
        "activation",
        "A_log_dtype",
        "output_dtype",
        "output_aliases_x",
        "output_aliases_state",
        "negative_scale",
        "nan_scale",
        "state_dtype",
        "state_shape",
        "state_rows_strided",
        "state_slots_overlap",
        "x_two_tokens",
        "a_dtype",
        "b_shape",
        "A_log_shape",
        "pool_sizes_differ",
    ],
)
def test_rejects_invalid_inputs(change):
    """Rejected before the conv runs: both pools stay untouched."""
    _skip_unless_xe3p()
    _rejected_call(4, **change)


@pytest.mark.parametrize("heads", [(16, 0), (0, 48), (16, 40)], ids=str)
def test_rejects_invalid_head_counts(heads):
    """Rejected before the conv runs: both pools stay untouched."""
    _skip_unless_xe3p()
    _rejected_call(
        4, num_k_heads=lambda s, a: heads[0], num_v_heads=lambda s, a: heads[1]
    )


def test_rejects_head_k_dim_the_decode_lacks():
    """head_k_dim 256 passes the conv but not the decode."""
    _skip_unless_xe3p()
    _rejected_call(4, head_k=256)


_OPTIONAL_OPERANDS = {
    "output": lambda s, a: torch.empty(
        s.x.size(0), 1, s.HV, s.V, dtype=torch.bfloat16, device="xpu"
    ),
    "weight_tap_major": lambda s, a: prepack_causal_conv1d_weight(s.weight),
}


@pytest.mark.parametrize(
    "name",
    [
        "weight",
        "A_log",
        "a",
        "b",
        "initial_state",
        "cache_indices",
        "conv_state",
        "dt_bias",
        "bias",
        "output",
        "weight_tap_major",
    ],
)
def test_rejects_operand_on_other_device(name):
    """An operand on another XPU than x is rejected before the conv runs."""
    _skip_unless_xe3p()
    if torch.xpu.device_count() < 2:
        pytest.skip("requires two Intel GPUs")
    base = _OPTIONAL_OPERANDS.get(name, lambda s, a: a[name])
    _rejected_call(
        4,
        **{
            name: lambda s, a: base(s, a).to(
                f"xpu:{(base(s, a).device.index + 1) % torch.xpu.device_count()}"
            )
        },
    )


def test_empty_batch():
    """B = 0: an empty output, both pools untouched."""
    _skip_unless_xe3p()
    step = _Step(
        1, 8, 24, 128, 128, 4, torch.bfloat16, torch.bfloat16, True, pad_slot=False
    )
    step.x, step.a, step.b, step.slots = (
        step.x[:0],
        step.a[:0],
        step.b[:0],
        step.slots[:0],
    )
    conv_buf, conv, ssm = step.pools()
    out = step.op(conv, ssm)
    torch.xpu.synchronize()
    assert out.shape == (0, 1, step.HV, step.V)
    assert torch.equal(conv_buf, step.conv_buf), "B = 0 wrote conv_state"
    assert torch.equal(ssm, step.ssm), "B = 0 wrote initial_state"


def test_three_dim_x_matches_chain():
    """x given as [B, 1, dim]."""
    _skip_unless_xe3p()
    step = _Step(
        4, 8, 24, 128, 128, 4, torch.bfloat16, torch.bfloat16, True, pad_slot=False
    )
    chain_buf, chain_conv, chain_ssm = step.pools()
    op_buf, op_conv, op_ssm = step.pools()
    expected = step.chain(chain_conv, chain_ssm)
    actual = step.op(op_conv, op_ssm, x=step.x.unsqueeze(1))
    assert torch.equal(actual, expected)
    assert torch.equal(op_ssm, chain_ssm)
    assert torch.equal(op_buf, chain_buf)


def test_untransposed_weight_matches_chain():
    _skip_unless_xe3p()
    step = _Step(
        4, 8, 24, 128, 128, 4, torch.float32, torch.bfloat16, True, pad_slot=False
    )
    _assert_same(step, tap_major=False)


@pytest.mark.parametrize("width, head_k", [(2, 128), (3, 128), (4, 64)])
def test_other_shapes_match_chain(width, head_k):
    """Other conv widths and head_k_dim."""
    _skip_unless_xe3p()
    step = _Step(
        6, 4, 8, head_k, 128, width, torch.bfloat16, torch.bfloat16, True, pad_slot=True
    )
    _assert_same(step)


def test_consecutive_steps_match_chain():
    """Five steps on the same pools: the rolled conv state feeds the next step."""
    _skip_unless_xe3p()
    step = _Step(
        2, 16, 48, 128, 128, 4, torch.bfloat16, torch.bfloat16, True, pad_slot=True
    )
    chain_buf, chain_conv, chain_ssm = step.pools()
    op_buf, op_conv, op_ssm = step.pools()
    for t in range(5):
        x = torch.randn_like(step.x.float()).to(step.x.dtype)
        expected = step.chain(chain_conv, chain_ssm, x=x)
        actual = step.op(op_conv, op_ssm, x=x)
        torch.xpu.synchronize()
        active = step.slots >= 0
        assert torch.equal(actual[active], expected[active]), (
            f"output differs at step {t}"
        )
        assert torch.equal(op_ssm, chain_ssm), f"GDN state differs at step {t}"
        assert torch.equal(op_buf, chain_buf), f"conv state differs at step {t}"


def _reference_tol(dtype):
    """assert_close bounds against the fp32 reference for a result stored in dtype.

    The kernels' exp, rsqrt and sum order differ from torch's by up to an fp32 compute floor; a
    bf16 result adds one unit in the last place. The floor stays below bf16 rounding, so an fp32
    state that went through bf16 fails.
    """
    floor = 1e-3
    return dict(atol=floor, rtol=max(torch.finfo(dtype).eps, floor))


@pytest.mark.parametrize(
    "state_dtype, pad_slot",
    [(torch.float32, False), (torch.bfloat16, True)],
    ids=["fp32", "bf16_pad_slot"],
)
def test_matches_reference(state_dtype, pad_slot):
    """Against an fp32 conv + delta-rule reference independent of the kernels."""
    _skip_unless_xe3p()
    step = _Step(
        4, 4, 12, 128, 128, 4, state_dtype, state_dtype, True, pad_slot=pad_slot
    )
    conv_before = step.conv.clone()
    ssm_before = step.ssm.clone()
    _, conv, ssm = step.pools()
    out = step.op(conv, ssm)
    torch.xpu.synchronize()

    active = step.slots >= 0
    assert torch.equal(out[~active], torch.zeros_like(out[~active])), "pad slot output"
    slots = step.slots[active].long()
    x = step.x[active]
    hist = torch.cat([conv_before[slots].float(), x.float().unsqueeze(-1)], dim=-1)
    # The conv reads its history in x's dtype.
    y = (hist.to(x.dtype).float() * step.weight.float()).sum(-1) + step.bias.float()
    y = torch.nn.functional.silu(y).to(torch.bfloat16).float()
    qs, ks = step.H * step.K, step.H * step.K
    q = y[:, :qs].view(-1, step.H, step.K)
    k = y[:, qs : qs + ks].view(-1, step.H, step.K)
    v = y[:, qs + ks :].view(-1, step.HV, step.V)
    ref_o, ref_state = decode_delta_rule(
        q.cpu(),
        k.cpu(),
        v.cpu(),
        ssm_before[slots].float().transpose(-2, -1).cpu(),
        A_log=step.A_log.cpu(),
        a=step.a[active].squeeze(1).float().cpu(),
        dt_bias=step.dt_bias.cpu(),
        b=step.b[active].squeeze(1).float().cpu(),
        scale_factor=step.scale,
        use_l2_norm=True,
    )
    torch.testing.assert_close(
        out[active].squeeze(1).float().cpu(), ref_o, **_reference_tol(out.dtype)
    )
    torch.testing.assert_close(
        ssm[slots].float().cpu(),
        ref_state.transpose(-2, -1),
        **_reference_tol(state_dtype),
    )
    torch.testing.assert_close(conv[slots].float(), hist[..., 1:], atol=0.0, rtol=0.0)


@pytest.mark.skipif(
    not hasattr(torch.xpu, "XPUGraph"), reason="torch.xpu graph capture unavailable"
)
def test_graph_replay_matches_eager():
    _skip_unless_xe3p()
    step = _Step(
        2, 16, 48, 128, 128, 4, torch.bfloat16, torch.bfloat16, True, pad_slot=False
    )
    tap_major = prepack_causal_conv1d_weight(step.weight)
    out = torch.empty(2, 1, step.HV, step.V, dtype=torch.bfloat16, device="xpu")

    def run(conv, ssm):
        return gated_delta_rule_decode_with_conv(
            step.x,
            step.weight,
            step.a,
            step.b,
            step.A_log,
            step.dt_bias,
            conv,
            ssm,
            step.slots,
            step.H,
            step.HV,
            step.K,
            step.V,
            bias=step.bias,
            scale=step.scale,
            output=out,
            weight_tap_major=tap_major,
        )

    side = torch.xpu.Stream()
    side.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(side):
        _, conv, ssm = step.pools()
        run(conv, ssm)
    torch.xpu.current_stream().wait_stream(side)
    graph_buf, graph_conv, graph_ssm = step.pools()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph, stream=side):
        run(graph_conv, graph_ssm)
    graph.replay()
    torch.xpu.synchronize()
    replayed = out.clone()
    eager_buf, eager_conv, eager_ssm = step.pools()
    expected = run(eager_conv, eager_ssm)
    torch.xpu.synchronize()
    assert torch.equal(replayed, expected)
    assert torch.equal(graph_ssm, eager_ssm)
    assert torch.equal(graph_buf, eager_buf)


def test_rejects_head_v_dim_the_conv_lacks():
    """head_v_dim 96 passes the decode's tile rule but not the conv's."""
    _skip_unless_xe3p()
    step = _Step(
        4, 4, 12, 128, 96, 4, torch.bfloat16, torch.bfloat16, True, pad_slot=False
    )
    _, conv, ssm = step.pools()
    conv_before, ssm_before = conv.clone(), ssm.clone()
    with pytest.raises(RuntimeError):
        step.op(conv, ssm)
    assert torch.equal(conv, conv_before), "a rejected call rolled conv_state"
    assert torch.equal(ssm, ssm_before), "a rejected call wrote initial_state"
