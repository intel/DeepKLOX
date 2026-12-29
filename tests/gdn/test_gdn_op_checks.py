# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Input checks of the GDN ops, called directly through deepklox._C (the Python
# wrappers check the pool layout before the op does). A state pool strided on
# dim 0 is accepted and matches the reference; a pool slot that is not
# row-major [HV, V, K] is rejected before any write. Every op listed in
# _CPU_CALLS rejects CPU tensors with its device-check message.

from __future__ import annotations

import math
import re

import pytest
import torch

from .reference_delta_rule import verify_delta_rule
from ..utils import get_scope_params
from deepklox import _C

_needs_gdn_xe3p = pytest.mark.skipif(
    not hasattr(_C, "gated_delta_rule_decode")
    or not torch.xpu.is_available()
    or not _C.is_xe3p(),
    reason="the GDN decode and MTP ops need an Xe3P (CRI) device and a "
    "deepklox build with the gdn kernel group",
)

B, K, V, SLOTS = 3, 128, 128, 6
SCALE = K**-0.5
OP_TOKENS = {"decode": 1, "mtp": 2}
_BF16_U, _FP32_U = 2.0**-8, 2.0**-24  # unit roundoffs, round to nearest


# fp32 roundings per state step, at the largest |state|: one each for the decay
# multiply, the beta update and the add, up to 4 ulps for the fp32 exp of the
# gate, and sqrt(K) for the k.S dot product, whose K terms the kernel may sum
# in any order.
_STEP_ROUNDINGS = 3 + 4 + math.sqrt(K)


def _tol(ref: torch.Tensor, tokens: int, rtol: float) -> dict:
    """assert_close bounds against the float64 reference: rtol of the element
    plus _STEP_ROUNDINGS fp32 roundings per token at the largest |ref|."""
    return dict(
        atol=_STEP_ROUNDINGS * tokens * _FP32_U * ref.abs().max().item(), rtol=rtol
    )


FULL_SCOPE_PARAMS = {
    "accepted": [(op, "slot_strided") for op in OP_TOKENS],
    "rejected": [
        (op, layout) for op in OP_TOKENS for layout in ("heads_outer", "k_padded")
    ],
}
CI_SCOPE_PARAMS = FULL_SCOPE_PARAMS  # small shapes; rejections launch nothing


def _pool(layout: str, HV: int):
    """Random fp32 storage on the device and a function that views it as the
    [SLOTS, HV, V, K] pool of the given layout."""
    if layout == "slot_strided":  # every other slot of a larger pool
        base, view = torch.randn(2 * SLOTS, HV, V, K), lambda t: t[::2]
    elif layout == "heads_outer":  # [HV, SLOTS, V, K] storage
        base, view = torch.randn(HV, SLOTS, V, K), lambda t: t.transpose(0, 1)
    elif layout == "k_padded":  # slot rows padded past K
        base, view = torch.randn(SLOTS, HV, V, K + 32), lambda t: t[..., :K]
    else:
        raise ValueError(layout)
    return base.to("xpu"), view


def _inputs(T: int, HV: int) -> dict:
    torch.manual_seed(0)
    k = torch.nn.functional.normalize(torch.randn(B, T, 1, K), dim=-1)
    x = {
        "q": torch.randn(B, T, 1, K).to(torch.bfloat16),
        "k": k.to(torch.bfloat16),
        "v": torch.randn(B, T, HV, V).to(torch.bfloat16),
        "a": (torch.randn(B, T, HV) * 0.1).to(torch.bfloat16),
        "b": torch.randn(B, T, HV).to(torch.bfloat16),
        "A_log": torch.randn(HV) * 0.1,
        "dt_bias": torch.randn(HV) * 0.1,
    }
    return {name: t.to("xpu") for name, t in x.items()}


def _run(op: str, x: dict, pool: torch.Tensor, slots: torch.Tensor):
    if op == "decode":
        return _C.gated_delta_rule_decode(
            x["q"],
            x["k"],
            x["v"],
            None,
            x["A_log"],
            x["a"],
            x["dt_bias"],
            x["b"],
            None,
            pool,
            slots,
            None,
            SCALE,
            True,
            False,
            None,
            None,
            1e-5,
            "silu",
        )[0]
    return _C.gated_delta_rule_mtp(
        x["q"],
        x["k"],
        x["v"],
        pool,
        slots,
        x["A_log"],
        x["a"],
        x["dt_bias"],
        x["b"],
        None,
        None,
        None,
        None,
        None,
        SCALE,
        True,
        False,
        False,
        None,
        None,
        1e-5,
        "silu",
    )[0]


@_needs_gdn_xe3p
@pytest.mark.parametrize(
    "op,layout",
    get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS, "accepted"),
)
def test_pool_layout_accepted(op, layout):
    HV = 2
    x = _inputs(OP_TOKENS[op], HV)
    base, view = _pool(layout, HV)
    base_before = base.clone()
    pool = view(base)
    slots = torch.tensor([4, 0, 2], dtype=torch.int32, device="xpu")
    idx = slots.long()

    ref_out, ref_state, _ = verify_delta_rule(
        q=x["q"].cpu(),
        k=x["k"].cpu(),
        v=x["v"].cpu(),
        state=pool[idx].transpose(-1, -2).cpu(),
        A_log=x["A_log"].cpu(),
        a=x["a"].cpu(),
        dt_bias=x["dt_bias"].cpu(),
        b=x["b"].cpu(),
        scale_factor=SCALE,
        use_l2_norm=True,
        state_dtype=torch.float64,
        compute_dtype=torch.float64,
    )
    out = _run(op, x, pool, slots)

    tokens = OP_TOKENS[op]
    # The bf16 output: one bf16 ulp of the element; the fp32 state: no rtol.
    torch.testing.assert_close(
        out.double().cpu(), ref_out, **_tol(ref_out, tokens, 2 * _BF16_U)
    )
    torch.testing.assert_close(
        pool[idx].cpu().double(),
        ref_state.transpose(-1, -2),
        **_tol(ref_state, tokens, 0.0),
    )
    view(base_before)[idx] = pool[idx]
    assert torch.equal(base, base_before), "the op wrote outside its slots"


@_needs_gdn_xe3p
@pytest.mark.parametrize(
    "op,layout",
    get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS, "rejected"),
)
def test_pool_slot_not_row_major_rejected(op, layout):
    HV = 2
    x = _inputs(OP_TOKENS[op], HV)
    base, view = _pool(layout, HV)
    base_before = base.clone()
    slots = torch.tensor([4, 0, 2], dtype=torch.int32, device="xpu")

    with pytest.raises(
        RuntimeError, match="row-major contiguous within each pool slot"
    ):
        _run(op, x, view(base), slots)
    assert torch.equal(base, base_before)


# Positional _C arguments, CPU standing for a CPU tensor. The device check runs
# first, so the other values only have to match the argument types.
CPU = object()
# fmt: off
_CPU_CALLS = {
    "chunk_gated_delta_rule": [
        CPU, CPU, CPU, CPU, *[None] * 8, 1.0, False, 0, False, False, None, None,
        1.0, 20.0, False, None, None, 1e-6, "silu", None, "auto"],
    "gated_delta_rule_decode": [
        CPU, CPU, CPU, None, None, CPU, None, CPU, None, None, None, None, 1.0,
        False, False, None, None, 1e-6, "silu"],
    "gated_delta_rule_decode_with_conv": [
        CPU, CPU, None, "silu", *[CPU] * 7, None, *[1] * 4, 1.0, None],
    "gated_delta_rule_mtp": [
        CPU, CPU, CPU, CPU, CPU, None, CPU, None, CPU, *[None] * 5, 1.0, False,
        False, False, None, None, 1e-6, "silu"],
    "gated_delta_rule_verify": [*[CPU] * 9, *[None] * 5, 1.0, False],
    "causal_conv1d_fn": [
        CPU, CPU, None, "silu", None, None, None, CPU, False, *[1] * 6, False,
        1e-6, None, None],
    "chunk_gated_delta_rule_with_conv": [
        CPU, CPU, None, "silu", CPU, None, None, CPU, CPU, CPU, CPU, None, None,
        None, *[1] * 4, 1.0, 1.0, 20.0, False, False, None, None, "auto"],
    "causal_conv1d_update": [
        CPU, CPU, CPU, None, "silu", None, None, None, False, *[1] * 6, False,
        1e-6, None],
}
# fmt: on


@pytest.mark.skipif(not torch.xpu.is_available(), reason="no XPU device")
@pytest.mark.parametrize("op", list(_CPU_CALLS))
def test_cpu_tensors_rejected_by_device_check(op):
    """The op rejects CPU tensors with its device-check message (this checks
    the error only, not where in the op the check runs)."""
    if not hasattr(_C, op):
        pytest.skip(f"{op} needs a deepklox build with the gdn kernel group")
    args = [torch.zeros(4) if a is CPU else a for a in _CPU_CALLS[op]]
    with pytest.raises(
        RuntimeError,
        match=(
            f"{re.escape(f'{op}: requires an Xe3P (CRI) device')}"
            f"|Could not run 'deepklox::{re.escape(op)}' with arguments from the 'CPU' backend"
        ),
    ):
        getattr(_C, op)(*args)
