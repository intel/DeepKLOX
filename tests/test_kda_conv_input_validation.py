# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Negative input-validation tests for the KDA and causal_conv1d ops (Xe3P)."""

import pytest
import torch
import torch.nn.functional as F

from deepklox import (
    _C,
    causal_conv1d_prepare_weight,
    causal_conv1d_varlen,
    causal_conv1d_varlen_update,
    kda_causal_conv1d,
    kda_decode,
    kda_prefill,
)

# The causal_conv1d suite's shared bf16 output tolerance (derivation in
# test_kda_longer_query_start_loc).
from .test_causal_conv1d import ATOL, RTOL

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

    def test_tap_stride_out_of_int32(self):
        # Width 2 has one tap, so the view needs only dim elements of storage.
        w = causal_conv1d_prepare_weight(
            torch.randn(self.dim, 2, dtype=torch.bfloat16, device=DEV)
        )
        x = torch.randn(8, self.dim, dtype=torch.bfloat16, device=DEV)
        qsl = torch.tensor([0, 8], dtype=torch.int32, device=DEV)
        slots = torch.zeros(1, dtype=torch.int32, device=DEV)
        state = torch.zeros(self.dim, dtype=torch.bfloat16, device=DEV).as_strided(
            (1, 1, self.dim), (self.dim, (1 << 32) + self.dim, 1)
        )
        with pytest.raises(
            RuntimeError,
            match=f"slot stride must be a multiple.*{(1 << 32) + self.dim}",
        ):
            causal_conv1d_varlen(x, w, qsl, conv_states=state, cache_indices=slots)
        with pytest.raises(
            RuntimeError,
            match=f"slot stride must be a multiple.*{(1 << 32) + self.dim}",
        ):
            causal_conv1d_varlen_update(x[:1], state, w, conv_state_indices=slots)

    def _kda_xw(self):
        g = torch.Generator(device="cpu").manual_seed(0)
        x = (torch.randn(8, self.dim, generator=g) * 0.5).to(torch.bfloat16).to(DEV)
        w = (
            (torch.randn(self.dim, self.width, generator=g) * 0.4)
            .to(torch.bfloat16)
            .to(DEV)
        )
        return x, w

    def _kda(self, num_prefills, num_decodes, qsl, tokens, num_spec_decodes=0):
        """Runs kda_causal_conv1d on _kda_xw() as q, k and v; returns (outputs, state)."""
        x, w = self._kda_xw()
        # q, k and v are one conv of 3 * dim channels, so the state holds 3 * dim.
        state = torch.zeros(
            2, self.width - 1, 3 * self.dim, dtype=torch.bfloat16, device=DEV
        )
        slots = torch.arange(2, dtype=torch.int32, device=DEV)
        out = kda_causal_conv1d(
            x,
            x,
            x,
            state,
            w,
            w,
            w,
            num_prefills,
            num_decodes,
            num_spec_decodes,
            None,
            qsl,
            None,
            slots,
            None,
            None,
            None,
            None,
            tokens,
        )
        return out, state

    def test_kda_empty_batch(self):
        qsl = torch.zeros(1, dtype=torch.int32, device=DEV)
        out, _ = self._kda(0, 0, qsl, 0)
        assert [tuple(t.shape) for t in out] == [(0, self.dim)] * 3

    def test_kda_longer_query_start_loc(self):
        # Entries past num_prefills + num_decodes + 1 are ignored.
        qsl = torch.tensor([0, 4, 8, 8, 8], dtype=torch.int32, device=DEV)
        out, state = self._kda(2, 0, qsl, 8)
        torch.xpu.synchronize()
        x, w = self._kda_xw()
        x, w, taps = x.float(), w.float(), self.width - 1
        for b in range(2):
            # No initial state: each sequence starts from zero history.
            xx = torch.cat([x.new_zeros(taps, self.dim), x[4 * b : 4 * b + 4]])
            ref = F.silu(sum(xx[k : k + 4] * w[:, k] for k in range(self.width)))
            # The reference is fp32 math on the same bf16 inputs, so the error is
            # the kernel's own: 4 fp32 products (~4 * 2^-24 relative) and one bf16
            # rounding of the SiLU output (<= 2^-8 * |y|, about 3.9e-3 * |y|).
            # A boundary or tap bug moves outputs by about one x * w product
            # (0.2 here), far above ATOL + RTOL * |y|.
            for y in out:
                torch.testing.assert_close(
                    y[4 * b : 4 * b + 4].float(), ref, atol=ATOL, rtol=RTOL
                )
            assert torch.equal(state[b], xx[-taps:].repeat(1, 3).to(state.dtype))

    def test_kda_bad_counts(self):
        qsl = torch.tensor([0, 8], dtype=torch.int32, device=DEV)
        with pytest.raises(ValueError, match="must be >= 0"):
            self._kda(-1, 1, qsl, 8)
        with pytest.raises(ValueError, match="must be >= 0"):
            self._kda(1, -1, qsl, 8)
        with pytest.raises(ValueError, match="must be >= 0"):
            self._kda(1, 0, qsl, 8, num_spec_decodes=-1)
        with pytest.raises(ValueError, match="must be >= 0"):
            self._kda(1, 0, qsl, -1)
        # Tokens with no sequence would return outputs that were never written.
        with pytest.raises(ValueError, match="num_prefills \\+ num_decodes = 0"):
            self._kda(0, 0, qsl, 8)
        # A short query_start_loc must not silently shorten the batch.
        with pytest.raises(ValueError, match="needs at least 3 entries"):
            self._kda(2, 0, qsl, 8)
