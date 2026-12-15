# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Negative tests for the split API's operand contract.

``sageattn_v3_prequant_accumulate`` and its Hybrid twin take six opaque byte
buffers plus ``acc``/``acc_lse``/``out``. Before hardening only
``acc``/``acc_lse`` dtypes and ``kv_seq_len`` were checked in Python; every
other mistake reached the kernel entry as a generic ``TORCH_CHECK`` (or worse,
was accepted). Each case below must fail in the wrapper with a message that
names the offending argument, before any kernel is launched.

The positive control at the end runs the real kernel, so the tests also pin
that the validator does not reject valid operands.
"""

import pytest
import torch

from deepklox.sageattn_interface import (
    _HAS_V3_HYBRID,
    _HAS_V3_PURE,
    _is_cri,
    sageattn_v3_hybrid_prequant_accumulate,
    sageattn_v3_hybrid_quantize,
    sageattn_v3_prequant_accumulate,
    sageattn_v3_quantize,
)

requires_cri = pytest.mark.skipif(
    not torch.xpu.is_available() or not _is_cri(),
    reason="the split API runs on CRI (Xe3P) only",
)
requires_pure = pytest.mark.skipif(
    not _HAS_V3_PURE, reason="built without SageAttention V3 pure"
)
requires_hybrid = pytest.mark.skipif(
    not _HAS_V3_HYBRID, reason="built without SageAttention V3 Hybrid"
)

_HEADS = 1
_SEQ = 128
_DIM = 128


def _qkv(seq=_SEQ, heads=_HEADS, layout="HND"):
    shape = (1, seq, heads, _DIM) if layout == "NHD" else (1, heads, seq, _DIM)
    torch.manual_seed(0)
    return tuple(
        torch.randn(*shape, device="xpu", dtype=torch.bfloat16) for _ in range(3)
    )


def _acc(seq=_SEQ, heads=_HEADS, layout="HND"):
    shape = (1, seq, heads, _DIM) if layout == "NHD" else (1, heads, seq, _DIM)
    return torch.zeros(shape, dtype=torch.float32, device="xpu")


def _lse(seq=_SEQ, heads=_HEADS):
    return torch.zeros((1, heads, seq), dtype=torch.float32, device="xpu")


def _swap(packed, index, value):
    items = list(packed)
    items[index] = value
    return tuple(items)


def _pure():
    q, k, v = _qkv()
    return sageattn_v3_quantize(q, k, v)


def _hybrid():
    q, k, v = _qkv()
    return sageattn_v3_hybrid_quantize(q, k, v)


@requires_cri
@requires_pure
def test_pure_operand_dtype_is_checked():
    packed = _pure()
    bad = _swap(packed, 0, packed[0].to(torch.bfloat16))
    with pytest.raises(ValueError, match="q_quant must be uint8"):
        sageattn_v3_prequant_accumulate(*bad, _acc(), _lse(), first=True)


@requires_cri
@requires_pure
def test_pure_operand_device_is_checked():
    packed = _pure()
    bad = _swap(packed, 1, packed[1].cpu())
    with pytest.raises(ValueError, match="q_scale is on cpu"):
        sageattn_v3_prequant_accumulate(*bad, _acc(), _lse(), first=True)


@requires_cri
@requires_pure
def test_pure_operand_rank_is_checked():
    packed = _pure()
    bad = _swap(packed, 2, packed[2].view(1, -1))
    with pytest.raises(ValueError, match="k_quant must be a flat 1-D"):
        sageattn_v3_prequant_accumulate(*bad, _acc(), _lse(), first=True)


@requires_cri
@requires_pure
def test_pure_operand_contiguity_is_checked():
    packed = _pure()
    bad = _swap(packed, 3, packed[3][::2])
    with pytest.raises(ValueError, match="k_scale must be contiguous"):
        sageattn_v3_prequant_accumulate(*bad, _acc(), _lse(), first=True)


@requires_cri
@requires_pure
def test_pure_operand_empty_is_checked():
    packed = _pure()
    bad = _swap(packed, 4, torch.empty(0, dtype=torch.uint8, device="xpu"))
    with pytest.raises(ValueError, match="v_quant is empty"):
        sageattn_v3_prequant_accumulate(*bad, _acc(), _lse(), first=True)


@requires_cri
@requires_pure
def test_pure_acc_dtype_is_checked():
    packed = _pure()
    with pytest.raises(ValueError, match="needs float32 acc and acc_lse"):
        sageattn_v3_prequant_accumulate(
            *packed, _acc().to(torch.float16), _lse(), first=True
        )


@requires_cri
@requires_pure
def test_pure_acc_rank_is_checked():
    packed = _pure()
    with pytest.raises(ValueError, match=r"acc must be \[1,H,S,D\]"):
        sageattn_v3_prequant_accumulate(*packed, _acc()[0], _lse(), first=True)


@requires_cri
@requires_pure
def test_pure_acc_lse_shape_is_checked():
    packed = _pure()
    with pytest.raises(ValueError, match=r"acc_lse must be \[1,1,128\]"):
        sageattn_v3_prequant_accumulate(
            *packed, _acc(), _lse(seq=_SEQ + 1), first=True
        )


@requires_cri
@requires_pure
def test_pure_acc_lse_device_is_checked():
    packed = _pure()
    with pytest.raises(ValueError, match="acc_lse is on cpu"):
        sageattn_v3_prequant_accumulate(
            *packed, _acc(), _lse().cpu(), first=True
        )


@requires_cri
@requires_pure
def test_pure_out_shape_and_dtype_are_checked():
    packed = _pure()
    bad_shape = torch.empty(
        (1, _HEADS, _SEQ, _DIM + 1), dtype=torch.bfloat16, device="xpu"
    )
    with pytest.raises(ValueError, match="out shape"):
        sageattn_v3_prequant_accumulate(
            *packed, _acc(), _lse(), first=True, out=bad_shape
        )
    bad_dtype = torch.empty(
        (1, _HEADS, _SEQ, _DIM), dtype=torch.float16, device="xpu"
    )
    with pytest.raises(ValueError, match="out must be bfloat16"):
        sageattn_v3_prequant_accumulate(
            *packed, _acc(), _lse(), first=True, out=bad_dtype
        )


@requires_cri
@requires_pure
def test_pure_valid_operands_still_run():
    packed = _pure()
    acc = _acc()
    lse = _lse()
    out = torch.empty_like(_qkv()[0])
    returned = sageattn_v3_prequant_accumulate(
        *packed, acc, lse, first=True, out=out
    )
    torch.xpu.synchronize()
    assert returned is out


@requires_cri
@requires_hybrid
def test_hybrid_operand_dtype_is_checked():
    packed = _hybrid()
    bad = _swap(packed, 5, packed[5].to(torch.int32))
    with pytest.raises(ValueError, match="v_scale must be uint8"):
        sageattn_v3_hybrid_prequant_accumulate(
            *bad, _acc(), _lse(), first=True
        )


@requires_cri
@requires_hybrid
def test_hybrid_out_is_checked():
    packed = _hybrid()
    bad_dtype = torch.empty(
        (1, _HEADS, _SEQ, _DIM), dtype=torch.float16, device="xpu"
    )
    with pytest.raises(ValueError, match="out must be bfloat16"):
        sageattn_v3_hybrid_prequant_accumulate(
            *packed, _acc(), _lse(), first=True, out=bad_dtype
        )
    bad_shape = torch.empty(
        (1, _HEADS, _SEQ, _DIM + 1), dtype=torch.bfloat16, device="xpu"
    )
    with pytest.raises(ValueError, match="out shape"):
        sageattn_v3_hybrid_prequant_accumulate(
            *packed, _acc(), _lse(), first=True, out=bad_shape
        )


@requires_cri
@requires_hybrid
def test_hybrid_valid_operands_still_run():
    packed = _hybrid()
    acc = _acc()
    lse = _lse()
    out = torch.empty_like(_qkv()[0])
    returned = sageattn_v3_hybrid_prequant_accumulate(
        *packed, acc, lse, first=True, out=out
    )
    torch.xpu.synchronize()
    assert returned is out
