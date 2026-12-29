# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Negative input-validation tests for the QSA ops."""

import pytest
import torch

import deepklox
from deepklox import _C

pytestmark = pytest.mark.skipif(
    not (torch.xpu.is_available() and hasattr(_C, "qsa_mqa_paged")),
    reason="requires an XPU build with DEEPKLOX_ENABLED_KERNELS=qsa",
)


def _require_xe3p():
    if not _C.is_xe3p():
        pytest.skip("QSA requires a CRI (Xe3P) device")


def _mqa_inputs(page_size=64):
    dev = "xpu"
    q = torch.zeros(2, 4, 128, device=dev, dtype=torch.bfloat16)
    k = torch.zeros(2, page_size, 1, 128, device=dev, dtype=torch.bfloat16)
    pt = torch.zeros(1, 2, device=dev, dtype=torch.int32)
    t2r = torch.zeros(2, device=dev, dtype=torch.int32)
    vis = torch.full((2,), 8, device=dev, dtype=torch.int32)
    return q, k, pt, t2r, vis


def test_mqa_negative_columns_rejected():
    _require_xe3p()
    q, k, pt, t2r, vis = _mqa_inputs()
    with pytest.raises(RuntimeError, match="score width must be non-negative"):
        deepklox.qsa_mqa_paged(q, k, pt, t2r, vis, num_columns=-1)


def test_mqa_fp8_columns_above_capacity_rejected():
    _require_xe3p()
    q, k, pt, _, vis = _mqa_inputs()
    q = q.to(torch.float8_e4m3fn)
    k = k.to(torch.float8_e4m3fn)
    qsl = torch.tensor([0, 2], device="xpu", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="score width must be in"):
        deepklox.qsa_mqa_paged_fp8(q, k, pt, qsl, vis, 2, num_columns=129)


def test_mqa_nonpositive_score_scale_rejected():
    _require_xe3p()
    q, k, pt, t2r, vis = _mqa_inputs()
    with pytest.raises(RuntimeError, match="score scale must be positive"):
        deepklox.qsa_mqa_paged(q, k, pt, t2r, vis, score_scale=0.0)


def test_mqa_cross_device_operand_rejected():
    _require_xe3p()
    q, k, pt, t2r, vis = _mqa_inputs()
    with pytest.raises(RuntimeError, match="all operands must be on q's device"):
        deepklox.qsa_mqa_paged(q, k.cpu(), pt, t2r, vis)


def test_mqa_fp8_max_query_len_int32_headroom_rejected():
    _require_xe3p()
    q, k, pt, _, vis = _mqa_inputs()
    q = q.to(torch.float8_e4m3fn)
    k = k.to(torch.float8_e4m3fn)
    qsl = torch.tensor([0, 2], device="xpu", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="a dimension exceeds int32 range"):
        deepklox.qsa_mqa_paged_fp8(q, k, pt, qsl, vis, 2**31 - 1)


@pytest.mark.parametrize(
    "requests,width,page_size,max_query_len,columns,message",
    [
        (32, 1, 64, 2**30, 64, "launch tile count"),
        (32, 32, 64, 2**29, 2048, "launch tile count"),
        (0, (2**31 - 1) // 64 + 1, 64, 2, 2**31 - 1, "tile rounding"),
        (0, (2**31 - 1) // 128 + 1, 128, 2, 2**31 - 64, "tile rounding"),
        (0, 1, 2**31 - 1, 2, 1, "tile rounding"),
    ],
)
def test_mqa_fp8_rejects_derived_geometry_overflow(
    requests, width, page_size, max_query_len, columns, message
):
    _require_xe3p()
    q = torch.zeros(2, 4, 128, device="xpu").to(torch.float8_e4m3fn)
    # Empty caches/tables expose oversized dimensions without large storage.
    k = torch.empty(0, page_size, 1, 128, device="xpu", dtype=q.dtype)
    pt = torch.zeros(requests, width, device="xpu", dtype=torch.int32)
    qsl = torch.zeros(requests + 1, device="xpu", dtype=torch.int32)
    vis = torch.zeros(2, device="xpu", dtype=torch.int32)
    with pytest.raises(RuntimeError, match=f"{message} exceeds int32 range"):
        _C.qsa_mqa_paged_fp8(q, k, pt, qsl, vis, max_query_len, columns)


def test_mqa_fp8_cross_device_operand_rejected():
    _require_xe3p()
    q, k, pt, _, vis = _mqa_inputs()
    q = q.to(torch.float8_e4m3fn)
    k = k.to(torch.float8_e4m3fn).cpu()
    qsl = torch.tensor([0, 2], device="xpu", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="all operands must be on q's device"):
        deepklox.qsa_mqa_paged_fp8(q, k, pt, qsl, vis, 2)


def _sparse_fp8_inputs():
    dev = "xpu"
    q = torch.zeros(1, 12, 256, device=dev, dtype=torch.bfloat16)
    kv = torch.zeros(2, 64, 1, 256, device=dev).to(torch.float8_e4m3fn)
    idx = torch.zeros(1, 16, device=dev, dtype=torch.int32)
    bt = torch.zeros(1, 2, device=dev, dtype=torch.int32)
    t2r = torch.zeros(1, device=dev, dtype=torch.int32)
    return q, kv, kv.clone(), idx, bt, t2r


def test_sparse_fp8_cache_requires_scales():
    _require_xe3p()
    q, k, v, idx, bt, t2r = _sparse_fp8_inputs()
    with pytest.raises(RuntimeError, match="require finite positive"):
        deepklox.qsa_sparse_paged_attention(q, k, v, idx, bt, t2r)
    with pytest.raises(RuntimeError, match="require finite positive"):
        deepklox.qsa_sparse_paged_attention(q, k, v, idx, bt, t2r, k_scale=1.0)
    with pytest.raises(RuntimeError, match="require finite positive"):
        deepklox.qsa_sparse_paged_attention(
            q, k, v, idx, bt, t2r, k_scale=1.0, v_scale=float("nan")
        )


@pytest.mark.parametrize("blocks", [False, True])
@pytest.mark.parametrize(
    "k_scale,v_scale,sm_scale",
    [
        (1e40, 1.0, None),
        (1e-50, 1.0, None),
        (1.0, 1e40, None),
        (1.0, 1e-50, None),
        (1e30, 1.0, 1e20),
        (1e-30, 1.0, 1e-30),
        (2.5e38, 1.0, 1.0),
    ],
)
def test_sparse_fp8_rejects_unrepresentable_coefficients(
    blocks, k_scale, v_scale, sm_scale
):
    _require_xe3p()
    q, k, v, idx, bt, t2r = _sparse_fp8_inputs()
    kwargs = dict(k_scale=k_scale, v_scale=v_scale, sm_scale=sm_scale)
    with pytest.raises(
        RuntimeError,
        match="effective scales must be finite and must not underflow FP32",
    ):
        if blocks:
            deepklox.qsa_sparse_paged_attention_blocks(
                q,
                k,
                v,
                idx,
                torch.zeros(1, device="xpu", dtype=torch.int64),
                torch.full((1,), 64, device="xpu", dtype=torch.int32),
                torch.zeros(1, device="xpu", dtype=torch.int64),
                1,
                bt,
                t2r,
                **kwargs,
            )
        else:
            deepklox.qsa_sparse_paged_attention(q, k, v, idx, bt, t2r, **kwargs)


@pytest.mark.parametrize("k_scale,sm_scale", [(2.0, 0.0), (1e40, 1e-40)])
def test_sparse_fp8_accepts_representable_folded_coefficients(k_scale, sm_scale):
    _require_xe3p()
    q, k, v, idx, bt, t2r = _sparse_fp8_inputs()
    v.fill_(1.0)
    out = deepklox.qsa_sparse_paged_attention(
        q, k, v, idx, bt, t2r, k_scale=k_scale, v_scale=3.0, sm_scale=sm_scale
    )
    assert torch.equal(out, torch.full_like(q, 3.0))


def test_prepare_rejects_cpu_q():
    _require_xe3p()
    cpu = torch.zeros(1, 4, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match=r"q must be on XPU|from the 'CPU' backend"):
        deepklox.qsa_prepare_xpu(
            cpu,
            cpu,
            cpu,
            cpu,
            cpu,
            cpu,
            1e-6,
            cpu,
            cpu,
            cpu,
            cpu,
            cpu,
            cpu,
            cpu,
            cpu,
            cpu,
            4,
            None,
            None,
            cpu,
            cpu,
            cpu,
            1e-6,
            cpu,
            cpu,
            1.0,
            1.0,
        )


def test_prepare_rejects_cross_device_operand():
    _require_xe3p()
    cpu = torch.zeros(1, 4, dtype=torch.bfloat16)
    q = cpu.to("xpu")
    with pytest.raises(RuntimeError, match="all operands must be on q's device"):
        deepklox.qsa_prepare_xpu(
            q,
            cpu,
            cpu,
            cpu,
            cpu,
            cpu,
            1e-6,
            cpu,
            cpu,
            cpu,
            cpu,
            cpu,
            cpu,
            cpu,
            cpu,
            cpu,
            4,
            None,
            None,
            cpu,
            cpu,
            cpu,
            1e-6,
            cpu,
            cpu,
            1.0,
            1.0,
        )


def _prepare_args():
    def zeros(*shape, dtype=torch.bfloat16):
        return torch.zeros(*shape, device="xpu", dtype=dtype)

    slots = torch.full((1,), -1, device="xpu", dtype=torch.int64)
    return [
        torch.ones(1, 512, device="xpu", dtype=torch.bfloat16),
        torch.ones(1, 128, device="xpu", dtype=torch.bfloat16),
        zeros(1, dtype=torch.int64),
        torch.ones(1, 64, device="xpu", dtype=torch.bfloat16),
        zeros(128),
        zeros(128),
        1e-6,
        zeros(1, 4, 128),
        zeros(1, 4, 1, 128),
        slots,
        zeros(1, 1, dtype=torch.int32),
        torch.tensor([0, 1], device="xpu", dtype=torch.int32),
        zeros(1, dtype=torch.int64),
        zeros(1, 4, 1, 128),
        slots.clone(),
        zeros(0, 2, dtype=torch.int32),
        4,
        None,
        None,
        torch.ones(1, 1024, device="xpu", dtype=torch.bfloat16),
        zeros(256),
        zeros(256),
        1e-6,
        zeros(1, 1, 1, 512),
        zeros(1, dtype=torch.int64),
        1.0,
        1.0,
    ]


@pytest.mark.parametrize("operand", [6, 22], ids=["index_epsilon", "main_epsilon"])
@pytest.mark.parametrize("epsilon", [-1.0, float("nan"), float("inf")])
def test_prepare_rejects_invalid_epsilon(operand, epsilon):
    _require_xe3p()
    args = _prepare_args()
    args[operand] = epsilon
    with pytest.raises(RuntimeError, match="epsilon must be finite and non-negative"):
        _C.qsa_prepare_xpu(*args)


def test_prepare_accepts_zero_epsilon():
    _require_xe3p()
    args = _prepare_args()
    args[6] = args[22] = 0.0
    main_q, gate = _C.qsa_prepare_xpu(*args)
    expected = torch.ones_like(args[7])
    expected[..., :32] = 0
    expected[..., 32:64] = 2
    assert torch.equal(args[7], expected)
    assert torch.isfinite(main_q).all()
    assert torch.isfinite(gate).all()


@pytest.mark.parametrize("rows", [2**31, (2**31 - 1) // 2 + 1])
def test_prepare_rejects_oversized_compression_metadata(rows):
    _require_xe3p()
    args = _prepare_args()
    args[15] = torch.zeros(1, 2, device="xpu", dtype=torch.int32).expand(rows, 2)
    with pytest.raises(RuntimeError, match="total task count exceeds int32 range"):
        _C.qsa_prepare_xpu(*args)
