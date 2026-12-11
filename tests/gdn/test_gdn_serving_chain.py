# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""One GDN layer's state pool through the calls of a vLLM serving step on Xe3p.

A prefill gathers its sequences' slots (zeros for a sequence without history)
and its final states are written back to them; an MTP verify step reads those
slots, leaves the state after every token in a slot of its own and commits
nothing; a decode step continues, in place, from the slot of each sequence's
last accepted token. The pool is float32 or bfloat16, the two dtypes of vLLM's
--mamba-ssm-cache-dtype. Each step is checked against the token-by-token
reference started from the values the pool holds, and every slot a step does not
write must stay bit for bit what it was.
"""

from __future__ import annotations

import pytest
import torch

from .reference_delta_rule import exclusive_cumsum, verify_delta_rule_varlen
from ..utils import get_scope_params
from deepklox.gdn_interface import (
    chunk_gated_delta_rule,
    gated_delta_rule_decode,
    gated_delta_rule_mtp,
    _prefill_backend,
)
from deepklox import _C

# Skip, rather than fail, in a deepklox build without the gdn kernel group.
pytestmark = pytest.mark.skipif(
    not all(
        hasattr(_C, op)
        for op in (
            "chunk_gated_delta_rule",
            "gated_delta_rule_mtp",
            "gated_delta_rule_decode",
        )
    ),
    reason="the serving chain needs a deepklox build with the gdn kernel group",
)

FULL_SCOPE_PARAMS = {
    "test_serving_chain_matches_reference": {
        "state_dtype": ["float32", "bfloat16"],
        "num_k_heads, num_v_heads": [(4, 12), (16, 32)],
        # Three sequences on the chunk kernels (one without history), and one
        # short sequence, which the prefill runs on the MTP kernel.
        "prefill_lens": [[70, 5, 130], [3]],
    },
}

CI_SCOPE_PARAMS = {
    "test_serving_chain_matches_reference": {
        "state_dtype": ["bfloat16"],
        "num_k_heads, num_v_heads": [(4, 12)],
        "prefill_lens": [[70, 5, 130]],
    },
}

SCOPE_PARAMS = {
    name: get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS, name)
    for name in FULL_SCOPE_PARAMS
}

# Tokens per sequence in the verify step: vLLM's three draft tokens plus one.
_MTP_TOKENS = 4


def _reference(q, k, v, a, b, A_log, dt_bias, start, seq_lens, scale):
    """verify_delta_rule over each packed sequence of q/k/v [total, heads, dim]
    from ``start`` [N, HV, V, K] (any dtype), in fp32: the outputs [total, HV,
    V], and per sequence the state after each token, [n, HV, V, K]."""
    out, _, steps = verify_delta_rule_varlen(
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        seq_lens,
        scale,
        start=start,
        cache_intermediate_states=True,
    )
    return out, steps


def _tokens(total, H, HV, K, device):
    """bf16 q/k/v and raw a/b gates, vLLM's dtypes; a slow decay keeps the
    state's history in the outputs."""
    q = torch.randn(total, H, K, device=device).to(torch.bfloat16)
    k = torch.randn(total, H, K, device=device).to(torch.bfloat16)
    v = torch.randn(total, HV, K, device=device).to(torch.bfloat16)
    a = (torch.randn(total, HV, device=device) * 0.5 - 3).to(torch.bfloat16)
    b = torch.randn(total, HV, device=device).to(torch.bfloat16)
    return q, k, v, a, b


_SP = SCOPE_PARAMS["test_serving_chain_matches_reference"]


@pytest.mark.parametrize("prefill_lens", _SP["prefill_lens"])
@pytest.mark.parametrize("num_k_heads, num_v_heads", _SP["num_k_heads, num_v_heads"])
@pytest.mark.parametrize("state_dtype", _SP["state_dtype"])
def test_serving_chain_matches_reference(
    state_dtype, num_k_heads, num_v_heads, prefill_lens
):
    if not torch.xpu.is_available():
        pytest.skip("XPU device not available")
    device = torch.device("xpu")
    if _prefill_backend(device) != "xe3p":
        pytest.skip("the chain runs the Xe3p kernels")
    torch.manual_seed(11)
    state_dtype = getattr(torch, state_dtype)
    H, HV, K = num_k_heads, num_v_heads, 128
    B = len(prefill_lens)
    scale = K**-0.5
    out_tol = dict(atol=1e-2, rtol=1e-2)
    state_tol = (
        dict(atol=5e-3, rtol=5e-3)
        if state_dtype is torch.float32
        else dict(atol=2e-2, rtol=2e-2)
    )
    A_log = torch.randn(HV, device=device) * 0.1
    dt_bias = torch.randn(HV, device=device) * 0.1

    # Prefill slots, then a verify slot per token and sequence, then spares no
    # step writes.
    pool_size = B + B * _MTP_TOKENS + 3
    order = torch.randperm(pool_size, device=device).to(torch.int32)
    prefill_slots = order[:B].contiguous()
    verify_slots = order[B : B + B * _MTP_TOKENS].reshape(B, _MTP_TOKENS).contiguous()
    pool = (torch.randn(pool_size, HV, K, K, device=device) * 0.5).to(state_dtype)

    def check_untouched(before, written, step):
        kept = [i for i in range(pool_size) if i not in written]
        assert torch.equal(pool[kept], before[kept]), (
            f"{step}: a slot it does not write was written"
        )

    # Prefill: gather (sequence 1 starts without history), run, write back.
    total = sum(prefill_lens)
    q, k, v, a, b = _tokens(total, H, HV, K, device)
    has_history = torch.tensor([s != 1 for s in range(B)], device=device)
    initial = pool.index_select(0, prefill_slots.long()).contiguous()
    initial.masked_fill_(~has_history.view(B, 1, 1, 1), 0)
    initial_before = initial.clone()
    cu = torch.tensor(exclusive_cumsum(prefill_lens), dtype=torch.int64, device=device)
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
        use_qk_l2norm_in_kernel=True,
        use_fused_gdn_gating=True,
        A_log=A_log,
        dt_bias=dt_bias,
    )
    torch.xpu.synchronize()
    assert final.dtype == state_dtype, (
        f"prefill: the final state is {final.dtype}, the pool {state_dtype}"
    )
    assert torch.equal(initial, initial_before), "prefill: initial_state was written"
    ref_out, ref_steps = _reference(
        q, k, v, a, b, A_log, dt_bias, initial, prefill_lens, scale
    )
    torch.testing.assert_close(
        out.float().cpu(), ref_out, **out_tol, msg=lambda m: f"prefill output: {m}"
    )
    for s in range(B):
        torch.testing.assert_close(
            final[s].float().cpu(),
            ref_steps[s][-1],
            **state_tol,
            msg=lambda m: f"prefill final state, sequence {s}: {m}",
        )
    pool.index_copy_(0, prefill_slots.long(), final)

    # MTP verify: varlen, sequences of 4, 2 and 3 tokens; the state after each
    # token goes to its verify slot, the read slots stay as they are.
    mtp_lens = [(_MTP_TOKENS, 2, 3)[s % 3] for s in range(B)]
    total = sum(mtp_lens)
    q, k, v, a, b = _tokens(total, H, HV, K, device)
    cu = torch.tensor(exclusive_cumsum(mtp_lens), dtype=torch.int32, device=device)
    before = pool.clone()
    out, _ = gated_delta_rule_mtp(
        q[None],
        k[None],
        v[None],
        initial_state=pool,
        initial_state_indices=prefill_slots,
        A_log=A_log,
        a=a[None],
        dt_bias=dt_bias,
        b=b[None],
        scale=scale,
        ssm_state_indices=verify_slots,
        cu_seqlens=cu,
        disable_state_update=True,
        use_qk_l2norm=True,
    )
    torch.xpu.synchronize()
    ref_out, ref_steps = _reference(
        q, k, v, a, b, A_log, dt_bias, before[prefill_slots.long()], mtp_lens, scale
    )
    torch.testing.assert_close(
        out[0].float().cpu(), ref_out, **out_tol, msg=lambda m: f"verify output: {m}"
    )
    written = set()
    for s, n in enumerate(mtp_lens):
        for t in range(n):
            slot = int(verify_slots[s, t])
            written.add(slot)
            torch.testing.assert_close(
                pool[slot].float().cpu(),
                ref_steps[s][t],
                **state_tol,
                msg=lambda m: f"verify state, sequence {s} token {t}: {m}",
            )
    check_untouched(before, written, "verify")

    # Decode: one token per sequence from its last accepted token's slot,
    # updated in place.
    accepted = [(2, 2, 1)[s % 3] for s in range(B)]
    slots = torch.tensor(
        [int(verify_slots[s, n - 1]) for s, n in enumerate(accepted)],
        dtype=torch.int32,
        device=device,
    )
    q, k, v, a, b = _tokens(B, H, HV, K, device)
    before = pool.clone()
    out, _ = gated_delta_rule_decode(
        q[:, None],
        k[:, None],
        v[:, None],
        None,
        A_log,
        a[:, None],
        dt_bias,
        b[:, None],
        scale=scale,
        use_qk_l2norm=True,
        initial_state=pool,
        initial_state_indices=slots,
        output_state_indices=slots,
    )
    torch.xpu.synchronize()
    start = before[slots.long()]
    ref_out, ref_steps = _reference(
        q, k, v, a, b, A_log, dt_bias, start, [1] * B, scale
    )
    cold_out, _ = _reference(
        q, k, v, a, b, A_log, dt_bias, torch.zeros_like(start), [1] * B, scale
    )
    assert not torch.allclose(cold_out, ref_out, **out_tol), (
        "the state hardly matters for these inputs: the test could not catch a step that misreads it"
    )
    torch.testing.assert_close(
        out[:, 0].float().cpu(), ref_out, **out_tol, msg=lambda m: f"decode output: {m}"
    )
    for s in range(B):
        torch.testing.assert_close(
            pool[int(slots[s])].float().cpu(),
            ref_steps[s][0],
            **state_tol,
            msg=lambda m: f"decode state, sequence {s}: {m}",
        )
    check_untouched(before, {int(x) for x in slots}, "decode")
