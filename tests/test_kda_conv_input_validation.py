# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Negative input-validation tests for the KDA and causal_conv1d ops (Xe3P)."""

import pytest
import torch

from deepklox import (
    _C,
    causal_conv1d_prepare_weight,
    causal_conv1d_varlen,
    causal_conv1d_varlen_update,
    kda_decode,
    kda_prefill,
)

pytestmark = pytest.mark.skipif(
    not (torch.xpu.is_available() and hasattr(_C, "is_xe3p") and _C.is_xe3p()),
    reason="KDA / causal_conv1d kernels are Xe3P-only",
)

DEV = "xpu"


def _kda_inputs(T=4, H=2, D=64):
    bf = dict(dtype=torch.bfloat16, device=DEV)
    q, k, v, g = (torch.randn(T, H, D, **bf) for _ in range(4))
    beta = torch.randn(T, H, **bf)
    cu = torch.tensor([0, T], dtype=torch.int32, device=DEV)
    a_log = torch.zeros(H, dtype=torch.float32, device=DEV)
    dt = torch.zeros(H, D, dtype=torch.float32, device=DEV)
    return q, k, v, g, beta, cu, a_log, dt


@pytest.mark.skipif(not hasattr(_C, "kda_prefill"), reason="kda not built")
def test_kda_prefill_zero_heads():
    q, k, v, g, beta, cu, a_log, dt = _kda_inputs(H=0)
    with pytest.raises(RuntimeError, match="heads must be > 0"):
        kda_prefill(q, k, v, g, beta, cu, a_log, dt)


@pytest.mark.skipif(not hasattr(_C, "kda_prefill"), reason="kda not built")
def test_kda_decode_zero_heads():
    q, k, v, g, beta, _, a_log, dt = _kda_inputs(H=0)
    state = torch.zeros(1, 0, 64, 64, dtype=torch.float32, device=DEV)
    idx = torch.zeros(4, dtype=torch.int32, device=DEV)
    with pytest.raises(RuntimeError, match="heads must be > 0"):
        kda_decode(q, k, v, g, beta, state, idx, a_log, dt)


@pytest.mark.skipif(not hasattr(_C, "kda_prefill"), reason="kda not built")
def test_kda_prefill_pool_requires_initial_state():
    q, k, v, g, beta, cu, a_log, dt = _kda_inputs()
    idx = torch.zeros(1, dtype=torch.int64, device=DEV)
    with pytest.raises(RuntimeError, match="initial_state is required"):
        kda_prefill(q, k, v, g, beta, cu, a_log, dt, state_indices=idx)


@pytest.mark.skipif(not hasattr(_C, "kda_prefill"), reason="kda not built")
@pytest.mark.parametrize("prefill", [False, True])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_kda_generic_d1_batch_head_indexing(prefill, state_dtype):
    batches, heads = 3, 4
    q = torch.ones(batches, heads, 1, device=DEV, dtype=torch.bfloat16)
    zero = torch.zeros_like(q)
    beta = torch.zeros(batches, heads, device=DEV, dtype=torch.bfloat16)
    a_log = torch.zeros(heads, device=DEV)
    dt = torch.zeros(heads, 1, device=DEV)
    initial = (
        torch.arange(1, batches * heads + 1, device=DEV)
        .to(state_dtype)
        .view(batches, heads, 1, 1)
    )
    expected_state = initial.float() * 0.5
    if prefill:
        cu = torch.arange(batches + 1, device=DEV, dtype=torch.int32)
        out, final = kda_prefill(
            q,
            zero,
            zero,
            zero,
            beta,
            cu,
            a_log,
            dt,
            initial_state=initial,
            scale=1.0,
            use_qk_l2norm=False,
        )
    else:
        indices = torch.arange(batches, device=DEV, dtype=torch.int32)
        out = kda_decode(
            q,
            zero,
            zero,
            zero,
            beta,
            initial,
            indices,
            a_log,
            dt,
            scale=1.0,
            use_qk_l2norm=False,
        )
        final = initial
    # With k=0 and gate input zero, each independent state decays by one half.
    torch.testing.assert_close(final.float(), expected_state, rtol=1e-6, atol=1e-6)
    assert torch.equal(out, expected_state.squeeze(-1).to(torch.bfloat16))


@pytest.mark.skipif(
    not hasattr(_C, "causal_conv1d_varlen_fwd"), reason="causal_conv1d not built"
)
class TestCausalConv1d:
    dim, width = 64, 4

    def _w(self):
        return causal_conv1d_prepare_weight(
            torch.randn(self.dim, self.width, dtype=torch.bfloat16, device=DEV)
        )

    def test_pad_slot_id_out_of_int32(self):
        x = torch.randn(8, self.dim, dtype=torch.bfloat16, device=DEV)
        qsl = torch.tensor([0, 8], dtype=torch.int32, device=DEV)
        with pytest.raises(RuntimeError, match="pad_slot_id must fit in int32"):
            causal_conv1d_varlen(x, self._w(), qsl, pad_slot_id=1 << 40)

    def test_negative_num_tokens(self):
        x = torch.randn(8, self.dim, dtype=torch.bfloat16, device=DEV)
        qsl = torch.tensor([0, 8], dtype=torch.int32, device=DEV)
        with pytest.raises(ValueError, match="num_tokens must be >= 0"):
            causal_conv1d_varlen(x, self._w(), qsl, num_tokens=-1)

    def test_state_pool_smaller_than_batch(self):
        x = torch.randn(8, self.dim, dtype=torch.bfloat16, device=DEV)
        qsl = torch.tensor([0, 4, 8], dtype=torch.int32, device=DEV)
        state = torch.zeros(
            1, self.width - 1, self.dim, dtype=torch.bfloat16, device=DEV
        )
        with pytest.raises(
            RuntimeError, match="conv_states needs at least batch slots"
        ):
            causal_conv1d_varlen(x, self._w(), qsl, conv_states=state)

    def test_update_state_pool_smaller_than_batch(self):
        x = torch.randn(2, self.dim, dtype=torch.bfloat16, device=DEV)
        state = torch.zeros(
            1, self.width - 1, self.dim, dtype=torch.bfloat16, device=DEV
        )
        with pytest.raises(RuntimeError, match="conv_state needs at least batch slots"):
            causal_conv1d_varlen_update(x, state, self._w())

    def test_update_pad_slot_id_out_of_int32(self):
        x = torch.randn(2, self.dim, dtype=torch.bfloat16, device=DEV)
        state = torch.zeros(
            2, self.width - 1, self.dim, dtype=torch.bfloat16, device=DEV
        )
        with pytest.raises(RuntimeError, match="pad_slot_id must fit in int32"):
            causal_conv1d_varlen_update(x, state, self._w(), pad_slot_id=-(1 << 40))
