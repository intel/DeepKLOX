# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Negative tests for the BSA entry-point contract.

``bsa_attention`` used to accept any ``sparsity`` (the C++ layer rejected it
later, or silently coerced), any truthy value for its three flags, and any
stride pattern whose head_dim step happened to be 1. Each case below must
fail in the wrapper with a message naming the offending argument, before the
router runs. The positive control at the end runs the real pipeline.
"""

import math

import pytest
import torch

from deepklox.bsa_interface import bsa_attention

import deepklox.bsa_interface as _bsa

requires_bsa = pytest.mark.skipif(
    not torch.xpu.is_available() or not _bsa._HAS_BSA64,
    reason="BSA FP8 Q64 is not built for this device",
)


def _qkv(seq=256, heads=1, dim=128):
    torch.manual_seed(0)
    return tuple(
        torch.randn(1, heads, seq, dim, device="xpu", dtype=torch.bfloat16)
        for _ in range(3)
    )


@requires_bsa
@pytest.mark.parametrize("sparsity", [-0.1, 1.0, 1.5, float("nan"), float("inf")])
def test_sparsity_range_is_checked(sparsity):
    q, k, v = _qkv()
    with pytest.raises(ValueError, match="sparsity must be a finite number"):
        bsa_attention(q, k, v, sparsity=sparsity)


@requires_bsa
@pytest.mark.parametrize("sparsity", ["0.5", True, object()])
def test_sparsity_type_is_checked(sparsity):
    q, k, v = _qkv()
    with pytest.raises(ValueError, match="sparsity must be a real number"):
        bsa_attention(q, k, v, sparsity=sparsity)


@requires_bsa
@pytest.mark.parametrize(
    "kwarg", ["optimize_runs", "route_optimized", "validate_metadata"]
)
@pytest.mark.parametrize("value", [1, 0, None, "yes"])
def test_flags_must_be_bool(kwarg, value):
    q, k, v = _qkv()
    with pytest.raises(ValueError, match=f"{kwarg} must be a bool"):
        bsa_attention(q, k, v, **{kwarg: value})


@requires_bsa
def test_head_dim_stride_is_checked():
    _, k, v = _qkv()
    # Same (1,H,S,D) shape, but the head_dim axis is the slow one: build the
    # transposed tensor first so D stays 128 and only the stride is wrong.
    q = torch.randn(1, 1, 128, 256, device="xpu", dtype=torch.bfloat16).transpose(2, 3)
    assert q.shape == (1, 1, 256, 128) and q.stride()[-1] != 1
    with pytest.raises(ValueError, match="contiguous head_dim"):
        bsa_attention(q, k, v)


@requires_bsa
def test_zero_stride_is_checked():
    q, k, v = _qkv()
    broadcast = q[:, :, :1, :].expand(1, 1, 256, 128)
    assert 0 in broadcast.stride()
    with pytest.raises(ValueError, match="strictly positive strides"):
        bsa_attention(broadcast, k, v)


@requires_bsa
def test_valid_inputs_still_run():
    q, k, v = _qkv()
    out = bsa_attention(q, k, v, sparsity=0.5)
    torch.xpu.synchronize()
    assert out.shape == q.shape
    assert torch.isfinite(out).all().item()
