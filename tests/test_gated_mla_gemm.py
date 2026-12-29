# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
import pytest
import torch

from deepklox.gated_mla_gemm_interface import gated_mla_gemm
from .utils import get_scope_params


FULL_SCOPE_PARAMS = {
    "default": {
        "m": [16, 32, 58, 144, 280, 16384],
        "n": [256, 256 * 64],
        "k": [6144, 10008],
    }
}

CI_SCOPE_PARAMS = {
    "default": {
        "m": [16],
        "n": [256],
        "k": [256],
    }
}
ACTIVE_SCOPE_PARAMS = get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS)


# reference impl: y = x2 * sigmoid(x @ w)
# where w is the transposed weight (weight.t()). Computed in fp32 for reference.
def gated_mla_gemm_ref(x, w, x2):
    return x2 * torch.sigmoid(torch.matmul(x.float(), w.float())).to(x2.dtype)


xpu_required = pytest.mark.skipif(
    not (hasattr(torch, "xpu") and torch.xpu.is_available()),
    reason="requires an XPU device",
)


@xpu_required
@pytest.mark.parametrize("m", ACTIVE_SCOPE_PARAMS["m"])
@pytest.mark.parametrize("n", ACTIVE_SCOPE_PARAMS["n"])
@pytest.mark.parametrize("k", ACTIVE_SCOPE_PARAMS["k"])
def test_gated_mla_gemm_bf16(m, n, k):
    dtype = torch.bfloat16

    assert n % 256 == 0, "n must be a multiple of 256 for the kernel to run"
    assert k % 8 == 0, "k must be a multiple of 8 for the kernel to run"

    x = torch.randn((m, k), dtype=torch.float, device="xpu").to(dtype)
    w = torch.randn((n, k), dtype=torch.float, device="xpu").to(dtype)
    x2 = torch.randn((m, n), dtype=torch.float, device="xpu").to(dtype)

    my = gated_mla_gemm(x, w, x2)
    gt = gated_mla_gemm_ref(x, w.t(), x2)

    assert my.shape == gt.shape, f"shape mismatch {my.shape} vs {gt.shape}"
    assert my.dtype == gt.dtype, f"dtype mismatch {my.dtype} vs {gt.dtype}"
    torch.testing.assert_close(
        my.to(torch.float32), gt.to(torch.float32), rtol=0.08, atol=0.01
    )


# Decode M runs on the GEMV path (M <= 7 by default), past it on DPAS.
@xpu_required
@pytest.mark.parametrize("m", [1, 2, 3, 7, 8])
@pytest.mark.parametrize("n,k", [(256, 256), (2048, 6144)])
@pytest.mark.parametrize("pitch_pad", [0, 64])
def test_gated_mla_gemm_small_m(m, n, k, pitch_pad):
    dtype = torch.bfloat16
    x = torch.randn((m, k), device="xpu").to(dtype)
    w = torch.randn((n, k + pitch_pad), device="xpu").to(dtype)[:, :k]
    x2 = torch.randn((m, n), device="xpu").to(dtype)

    my = gated_mla_gemm(x, w, x2)
    gt = gated_mla_gemm_ref(x, w.t(), x2)
    torch.testing.assert_close(
        my.to(torch.float32), gt.to(torch.float32), rtol=0.02, atol=0.01
    )


@xpu_required
def test_output_has_no_autograd_history():
    x = torch.randn(1, 256, device="xpu", dtype=torch.bfloat16)
    w = torch.nn.Parameter(torch.randn(256, 256, device="xpu", dtype=torch.bfloat16))
    x2 = torch.randn(1, 256, device="xpu", dtype=torch.bfloat16)

    out = gated_mla_gemm(x, w, x2)

    assert not out.requires_grad and out.grad_fn is None
    torch.library.opcheck(
        torch.ops.deepklox.gated_mla_gemm.default,
        (x, w, x2),
        test_utils=("test_autograd_registration",),
    )


@xpu_required
def test_rejects_non_multiple_of_256_n():
    x = torch.randn(16, 512, device="xpu", dtype=torch.bfloat16)
    w = torch.randn(128, 512, device="xpu", dtype=torch.bfloat16)
    x2 = torch.randn(16, 128, device="xpu", dtype=torch.bfloat16)
    with pytest.raises(Exception):
        gated_mla_gemm(x, w, x2)


@xpu_required
def test_rejects_mismatched_k():
    x = torch.randn(16, 512, device="xpu", dtype=torch.bfloat16)
    w = torch.randn(256, 256, device="xpu", dtype=torch.bfloat16)
    x2 = torch.randn(16, 256, device="xpu", dtype=torch.bfloat16)
    with pytest.raises(Exception):
        gated_mla_gemm(x, w, x2)


@xpu_required
def test_rejects_non_multiple_of_8_k():
    x = torch.randn(16, 260, device="xpu", dtype=torch.bfloat16)
    w = torch.randn(256, 260, device="xpu", dtype=torch.bfloat16)
    x2 = torch.randn(16, 256, device="xpu", dtype=torch.bfloat16)
    with pytest.raises(Exception):
        gated_mla_gemm(x, w, x2)
