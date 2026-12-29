# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""V2 smooth-V and fused Q/K Hadamard rotation (interface-level).

Covers: the V2 MXFP8 defaults (rh128 rotation + smooth-V on), fused rh128
accuracy vs the legacy pre-rotated path, qk_rotation determinism / guards /
math check, and the removal of the dead smooth_q knob.

Usage:
    python -m pytest tests/test_sageattn_v2_split_smooth_rotation.py -v
"""

import math
import os

import pytest
import torch

from deepklox import sageattn
from deepklox.sageattn_interface import _HAS_V2, _is_cri, _rotation_signs

requires_xpu = pytest.mark.skipif(
    not torch.xpu.is_available(), reason="requires XPU (CRI for V2 MXFP8)"
)

KW = dict(precision="mxfp8", tensor_layout="NHD", is_causal=False)


def _rotate_qk_hadamard(x: torch.Tensor, seed: int = 42) -> torch.Tensor:
    """Reference randomized normalized Hadamard-128 along the last dim.

    R = D H / sqrt(128) with fixed random signs; exact arithmetic preserves
    Q R (K R)^T = Q K^T. Runs in FP32 and rounds back to the input dtype.
    Test-only oracle for the transform the V2 MXFP8 kernel fuses into Q/K
    quantization.
    """
    if x.shape[-1] != 128:
        raise ValueError("qk_rotation='rh128' requires head dimension 128")
    shape = x.shape
    z = x.float() * _rotation_signs(x.device, seed)
    step = 1
    while step < 128:
        pairs = z.reshape(*shape[:-1], -1, 2, step)
        a_, b_ = pairs[..., 0, :], pairs[..., 1, :]
        z = torch.cat((a_ + b_, a_ - b_), dim=-1).reshape(shape)
        step *= 2
    return (z / (128**0.5)).to(x.dtype).contiguous()


def _mk(seed=0, B=1, S=256, H=4, D=128):
    g = torch.Generator(device="cpu").manual_seed(seed)
    t = lambda n: torch.randn(B, n, H, D, generator=g).bfloat16().xpu()
    return t(S), t(S), t(S)


def _dense_ref(q, k, v):
    # NHD [B,S,H,D] -> head-batched [B,H,S,D] float32 reference
    qp, kp, vp = [t.permute(0, 2, 1, 3).float() for t in (q, k, v)]
    s = torch.softmax(qp @ kp.transpose(-1, -2) / math.sqrt(q.shape[-1]), -1)
    return (s @ vp).permute(0, 2, 1, 3)


@requires_xpu
def test_mxfp8_defaults_are_rotation_and_smooth_v():
    q, k, v = _mk()
    # "auto" resolves to rh128 on CRI V2 MXFP8 with D=128, and smooth_v is on.
    default = sageattn(q, k, v, **KW)
    assert torch.equal(default, sageattn(q, k, v, qk_rotation="rh128", smooth_v=True, **KW))
    assert not torch.equal(default, sageattn(q, k, v, qk_rotation=None, **KW))
    assert not torch.equal(default, sageattn(q, k, v, smooth_v=False, **KW))
    # Other backends keep the old defaults: rotation off, smooth-V off.
    fp8 = sageattn(q, k, v, precision="fp8", tensor_layout="NHD", is_causal=False)
    assert torch.equal(
        fp8,
        sageattn(q, k, v, precision="fp8", qk_rotation=None, smooth_v=False,
                 tensor_layout="NHD", is_causal=False),
    )
    with pytest.raises(ValueError):
        sageattn(q, k, v, smooth_k=True, **KW)
    with pytest.raises(TypeError):
        sageattn(q, k, v, smooth_q=True, **KW)


@requires_xpu
def test_smooth_v_on_and_off_are_accurate():
    q, k, v = _mk(seed=1)
    ref = _dense_ref(q, k, v)
    out_v = sageattn(q, k, v, smooth_v=True, **KW)
    out_none = sageattn(q, k, v, smooth_v=False, **KW)
    for out in (out_v, out_none):
        cos = torch.nn.functional.cosine_similarity(
            out.flatten().float().unsqueeze(0), ref.flatten().unsqueeze(0)).item()
        assert cos > 0.98
    assert not torch.equal(out_v, out_none)


@requires_xpu
def test_fused_hmt_matches_pre_rotated_path():
    q, k, v = _mk(seed=4)
    fused = sageattn(q, k, v, qk_rotation="rh128", **KW)
    qr = _rotate_qk_hadamard(q, 42)
    kr = _rotate_qk_hadamard(k, 42)
    legacy = sageattn(qr, kr, v, qk_rotation=None, **KW)
    # Both operands must be float32: cosine_similarity promotes to the common
    # dtype, and a bf16 operand rounds the metric at ~1e-3.
    cos = torch.nn.functional.cosine_similarity(
        fused.flatten().float().unsqueeze(0),
        legacy.flatten().float().unsqueeze(0)).item()
    assert cos > 0.9999, cos


@requires_xpu
@pytest.mark.parametrize("batch", [1, 2])
def test_rotated_mxfp8_gqa_batch_matches_fp32_reference(batch):
    if not _is_cri():
        pytest.skip("requires CRI (Xe3P)")
    if not _HAS_V2:
        pytest.skip("built without SageAttention V2")
    generator = torch.Generator(device="cpu").manual_seed(41)
    q = torch.randn(batch, 33, 4, 128, generator=generator).bfloat16().xpu()
    k = torch.randn(batch, 35, 2, 128, generator=generator).bfloat16().xpu()
    v = torch.randn(batch, 35, 2, 128, generator=generator).bfloat16().xpu()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.XPU]
    ) as profile:
        out = sageattn(q, k, v, qk_rotation="rh128", **KW)
        torch.xpu.synchronize()
    gemm_launches = sum("GemmHmt" in event.name for event in profile.events())
    use_gemm = batch == 1 and os.environ.get("DEEPKLOX_HMT_BACKEND", "gemm") == "gemm"
    assert gemm_launches == int(use_gemm)
    ref = _dense_ref(q, k.repeat_interleave(2, dim=2), v.repeat_interleave(2, dim=2))
    actual = out.float().transpose(1, 2).flatten(2)
    expected = ref.transpose(1, 2).flatten(2)
    error = actual - expected
    relative_l2 = (error.norm(dim=-1) / expected.norm(dim=-1)).max().item()
    max_abs = error.abs().max().item()
    # For these unit-scale inputs, budget one E4M3 half-ULP in relative L2
    # and two at magnitude 1 for isolated errors. These are regression
    # budgets, not worst-case bounds for quantized attention.
    e4m3_half_ulp_at_one = 2.0**-4
    assert relative_l2 <= e4m3_half_ulp_at_one, relative_l2
    assert max_abs <= 2 * e4m3_half_ulp_at_one, max_abs


@requires_xpu
def test_qk_rotation_runs_and_is_deterministic():
    q, k, v = _mk(seed=2)
    ref = _dense_ref(q, k, v)
    a = sageattn(q, k, v, qk_rotation="rh128", **KW)
    b = sageattn(q, k, v, qk_rotation="rh128", rotation_seed=42, **KW)
    assert torch.equal(a, b)  # seed 42 is the default
    c = sageattn(q, k, v, qk_rotation="rh128", rotation_seed=43, **KW)
    assert not torch.equal(a, c)
    cos = torch.nn.functional.cosine_similarity(
        a.flatten().float().unsqueeze(0), ref.flatten().float().unsqueeze(0)).item()
    assert cos > 0.98


@requires_xpu
def test_rotation_math_matches_matrix_form():
    # independent construction: R = D_signs H128 / sqrt(128); QR (KR)^T == QK^T
    x = torch.randn(32, 128, device="xpu", dtype=torch.float32)
    h = torch.ones(1, 1, device="xpu")
    for _ in range(7):
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    g = torch.Generator(device="cpu").manual_seed(42)
    signs = (torch.randint(0, 2, (128,), generator=g) * 2 - 1).float().xpu()
    rot_butterfly = _rotate_qk_hadamard(x.bfloat16(), 42).float()
    # row-vector form: x -> ((x * signs) @ H) / sqrt(128)
    rot_matrix = ((((x.bfloat16().float()) * signs) @ h) / math.sqrt(128)).bfloat16().float()
    err = (rot_butterfly - rot_matrix).norm() / rot_matrix.norm()
    assert err < 1e-4, err.item()


@requires_xpu
def test_rotation_guards():
    q, k, v = _mk(seed=3)
    with pytest.raises(ValueError):
        sageattn(q, k, v, qk_rotation="h64", **KW)
    q64, k64, v64 = [t[..., :64].contiguous() for t in (q, k, v)]
    with pytest.raises(ValueError):
        sageattn(q64, k64, v64, precision="fp8", qk_rotation="rh128",
                 tensor_layout="NHD", is_causal=False)
    with pytest.raises(ValueError):
        sageattn(q, k, v, smooth_v=False, tensor_layout="NHD", is_causal=False,
                 precision="v1")  # v1 cannot decouple: smooth_v False != smooth_k True


@requires_xpu
def test_auto_rotation_disables_when_unsupported():
    q, k, v = _mk(seed=5)
    q64, k64, v64 = [t[..., :64].contiguous() for t in (q, k, v)]
    # D=64 cannot take rh128: "auto" must fall back instead of raising.
    out = sageattn(q64, k64, v64, precision="mxfp8", tensor_layout="NHD")
    assert torch.isfinite(out).all()
    assert torch.equal(out, sageattn(q64, k64, v64, precision="mxfp8",
                                     tensor_layout="NHD", qk_rotation=None))
