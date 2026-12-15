# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Test fused residual add + RMSNorm + MXFP4 quant against a Torch reference.

The reference rounds the residual sum and the normed values to the input dtype
as vLLM's fused_add_rms_norm does, then quantizes each group of 32 with a
power-of-two E8M0 scale and round-to-nearest-even E2M1 (via BF16). The updated
residual is bit-exact and the normed rows are within one ulp (the FP32
sum-of-squares order differs). Scales and packed payload are bit-exact against
the reference quantization of the kernel's own normed rows.
"""

import pytest
import torch

import deepklox

from .utils import get_scope_params

pytestmark = [
    pytest.mark.skipif(not torch.xpu.is_available(), reason="requires XPU"),
    pytest.mark.skipif(
        not hasattr(deepklox._C, "add_rms_norm_mxfp4_quant"),
        reason="requires Xe3P and DEEPKLOX_ENABLED_KERNELS including norm",
    ),
]

QUANT_EPS = 1e-10
ULP = {torch.bfloat16: 2.0**-7, torch.float16: 2.0**-10}


def _e2m1_codes(v: torch.Tensor) -> torch.Tensor:
    a = v.abs().to(torch.bfloat16).double()
    code = (
        (a > 0.25).int() + (a >= 0.75).int() + (a > 1.25).int()
        + (a >= 1.75).int() + (a > 2.5).int() + (a >= 3.5).int()
        + (a > 5.0).int()
    )
    return code | ((v < 0).int() << 3)


def ref_add_rms_norm(x, residual, weight, eps):
    x = x.cpu()
    if residual is not None:
        s = (x.float() + residual.cpu().float()).to(x.dtype)
    else:
        s = x
    sf = s.float()
    inv_rms = torch.rsqrt(sf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return s, (sf * inv_rms * weight.cpu().float()).to(x.dtype)


def ref_mxfp4(normed):
    m, k = normed.shape
    g = normed.cpu().float().view(m, k // 32, 32)
    amax = g.abs().amax(dim=-1).clamp_min(QUANT_EPS)
    y = (amax.double() / 6.0).clamp_min(QUANT_EPS)
    mant, exp = torch.frexp(y)
    exp = torch.where(mant == 0.5, exp - 1, exp)  # ceil(log2(y))
    scale = torch.ldexp(torch.ones_like(y), exp)
    q = (g.double() / scale.unsqueeze(-1)).clamp(-6.0, 6.0)
    codes = _e2m1_codes(q).view(m, k)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8)
    return packed, (exp + 127).to(torch.uint8)


CASES = get_scope_params(
    full_scope_params={"default": [
        (m, k, dtype, has_res)
        for m in (1, 3, 17, 128, 1031)
        for k in (512, 2048, 6144, 7168, 2080, 12288)
        for dtype in (torch.bfloat16, torch.float16)
        for has_res in (True, False)
    ]},
    ci_scope_params={"default": [
        (1, 6144, torch.bfloat16, True),
        (17, 6144, torch.bfloat16, True),
        (128, 6144, torch.bfloat16, False),
        (33, 7168, torch.float16, True),
        (5, 2080, torch.bfloat16, True),
        (3, 12288, torch.bfloat16, True),
    ]},
)


@pytest.mark.parametrize("m,k,dtype,has_res", CASES)
@pytest.mark.parametrize("return_normed", [True, False])
def test_add_rms_norm_mxfp4_quant(m, k, dtype, has_res, return_normed):
    torch.manual_seed(m * 131 + k)
    device = "xpu"
    x = torch.randn(m, k, dtype=dtype, device=device) * 4
    residual = (torch.randn(m, k, dtype=dtype, device=device) * 4
                if has_res else None)
    weight = torch.rand(k, dtype=dtype, device=device) + 0.5
    eps = 1e-5

    x_before = x.clone()
    ref_res, ref_normed = ref_add_rms_norm(x, residual, weight, eps)
    res_probe = residual.clone() if has_res else None
    _, _, normed = deepklox.add_rms_norm_mxfp4_quant(
        x, res_probe, weight, eps, True)
    q, scale, normed_out = deepklox.add_rms_norm_mxfp4_quant(
        x, residual, weight, eps, return_normed)
    torch.xpu.synchronize()

    assert torch.equal(x, x_before)
    assert q.dtype == torch.uint8 and q.shape == (m, k // 2)
    assert scale.dtype == torch.float8_e8m0fnu and scale.shape == (m, k // 32)
    if has_res:
        assert torch.equal(residual.cpu(), ref_res)
    if return_normed:
        assert torch.equal(normed_out, normed)
    else:
        assert normed_out is None
    torch.testing.assert_close(normed.cpu().float(), ref_normed.float(),
                               rtol=ULP[dtype], atol=0.0)
    ref_q, ref_s = ref_mxfp4(normed)
    assert torch.equal(scale.view(torch.uint8).cpu(), ref_s)
    assert torch.equal(q.cpu(), ref_q)


def test_zero_tokens():
    x = torch.empty(0, 6144, dtype=torch.bfloat16, device="xpu")
    w = torch.ones(6144, dtype=torch.bfloat16, device="xpu")
    q, scale, _ = deepklox.add_rms_norm_mxfp4_quant(x, None, w, 1e-5)
    assert q.shape == (0, 3072) and scale.shape == (0, 192)
