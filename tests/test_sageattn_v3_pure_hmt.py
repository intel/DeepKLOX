# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""HMT: Hadamard rotation fused into the V3 Pure Q/K quantizer.

Validates:
1. Opt-in contract: omitting hmt or passing hmt=False runs the original path.
2. HMT on changes the output and is deterministic.
3. Accuracy against FP32 reference on both random and outlier inputs.
4. HND and NHD agree bitwise.
5. Non-64-aligned sequence lengths are padded correctly.
6. Integration with phhybrid (main_head_method="v3_pure").
"""

from pathlib import Path
import sys

import pytest
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deepklox import (
    sageattn_phhybrid,
    sageattn_v3,
    sageattn_v3_quantize,
)
from deepklox.phhybrid_interface import _HAS_PHYBRID
from deepklox.sageattn_interface import _HAS_V3_PURE, _is_cri

_ACCURACY_TOL = 5e-3


def _available():
    return torch.xpu.is_available() and _is_cri() and _HAS_V3_PURE


pytestmark = pytest.mark.skipif(
    not _available(),
    reason="SageAttention V3 Pure requires a CRI build with DEEPKLOX_SAGEATTN_V3=1",
)


def _inputs(heads=2, seq=128, seq_kv=None, head_dim=128):
    torch.manual_seed(0)
    if seq_kv is None:
        seq_kv = seq
    return tuple(
        torch.randn(1, heads, length, head_dim, dtype=torch.bfloat16, device="xpu")
        for length in (seq, seq_kv, seq_kv)
    )


def _nhd(tensor):
    return tensor.transpose(1, 2).contiguous()


def _outlier_inputs(heads=2, seq=512, hot=(0, 37, 91), gain=30.0):
    q, k, v = _inputs(heads=heads, seq=seq)
    for c in hot:
        q[..., c] *= gain
        k[..., c] *= gain
    return q, k, v


def _ref_sdpa(q, k, v):
    qh = q.float()
    kh = k.float()
    vh = v.float()
    scale = 1.0 / (qh.shape[-1] ** 0.5)
    return torch.nn.functional.scaled_dot_product_attention(
        qh, kh, vh, scale=scale
    ).bfloat16()


def test_pure_hmt_is_off_by_default():
    q, k, v = _inputs()
    default = sageattn_v3(q, k, v)
    explicit_off = sageattn_v3(q, k, v, hmt=False)
    explicit_on = sageattn_v3(q, k, v, hmt=True)

    assert torch.equal(default, explicit_off)
    assert not torch.equal(default, explicit_on)


def test_pure_hmt_quantize_is_off_by_default():
    q, k, v = _inputs()
    default = sageattn_v3_quantize(q, k, v)
    explicit_off = sageattn_v3_quantize(q, k, v, hmt=False)
    explicit_on = sageattn_v3_quantize(q, k, v, hmt=True)

    # Q and K payloads must match off by default and differ with HMT on
    assert torch.equal(default[0], explicit_off[0])
    assert torch.equal(default[2], explicit_off[2])
    assert not torch.equal(default[0], explicit_on[0])
    assert not torch.equal(default[2], explicit_on[2])
    # V is untouched by HMT
    assert torch.equal(default[4], explicit_on[4])


def test_pure_hmt_is_deterministic():
    q, k, v = _inputs()
    out1 = sageattn_v3(q, k, v, hmt=True)
    out2 = sageattn_v3(q, k, v, hmt=True)
    assert torch.equal(out1, out2)


@pytest.mark.parametrize("seq", [1, 63, 64, 65, 127])
def test_pure_hmt_handles_non_aligned_sequence_lengths(seq):
    q, k, v = _inputs(seq=seq)
    out = sageattn_v3(q, k, v, hmt=True)
    assert out.shape == q.shape
    assert torch.isfinite(out).all()


def test_pure_hmt_does_not_lose_accuracy_on_random_inputs():
    q, k, v = _inputs(heads=4, seq=256)
    ref = _ref_sdpa(q, k, v)
    out_off = sageattn_v3(q, k, v, hmt=False)
    out_on = sageattn_v3(q, k, v, hmt=True)

    err_off = (out_off.float() - ref.float()).abs().mean().item()
    err_on = (out_on.float() - ref.float()).abs().mean().item()
    assert err_on < err_off + _ACCURACY_TOL


def test_pure_hmt_does_not_lose_accuracy_on_outliers():
    q, k, v = _outlier_inputs(heads=4, seq=256)
    ref = _ref_sdpa(q, k, v)
    out_off = sageattn_v3(q, k, v, hmt=False)
    out_on = sageattn_v3(q, k, v, hmt=True)

    err_off = (out_off.float() - ref.float()).abs().mean().item()
    err_on = (out_on.float() - ref.float()).abs().mean().item()
    assert err_on <= err_off + _ACCURACY_TOL


def test_pure_hmt_matches_between_hnd_and_nhd():
    q, k, v = _inputs(seq=128)
    out_hnd = sageattn_v3(q, k, v, tensor_layout="HND", hmt=True)
    out_nhd = sageattn_v3(_nhd(q), _nhd(k), _nhd(v), tensor_layout="NHD", hmt=True)
    assert torch.equal(out_hnd, out_nhd.transpose(1, 2).contiguous())


@pytest.mark.skipif(not _HAS_PHYBRID, reason="phhybrid was not built")
def test_pure_hmt_phhybrid_integration():
    q, k, v = _inputs(heads=8, seq=256)
    out_ph_default = sageattn_phhybrid(q, k, v, outlier_heads=1, main_head_method="v3_pure")
    out_ph_off = sageattn_phhybrid(q, k, v, outlier_heads=1, main_head_method="v3_pure", hmt=False)
    out_ph_on = sageattn_phhybrid(q, k, v, outlier_heads=1, main_head_method="v3_pure", hmt=True)

    assert torch.equal(out_ph_default, out_ph_on)
    assert not torch.equal(out_ph_off, out_ph_on)
    ref = _ref_sdpa(q, k, v)
    err = (out_ph_on.float() - ref.float()).abs().mean().item()
    assert err < 0.05
