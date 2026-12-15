# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Correctness test for the BF16x2 emulated-FP32 router GEMM.

The kernel emulates an FP32-precision GEMM (BF16 activation x FP32 weight)
by decomposing the FP32 weight into two BF16 matrices and running a dual
BF16 DPAS pass:

    out = A @ B_high + (A @ B_low) * scale

(B_high/B_low are already transposed to [K, N].)

The result is compared against the reference ``F.linear`` FP32 path:

    x_fp32 = x_bf16.float()
    out    = F.linear(x_fp32, W_fp32)

Run:
    pytest -q tests/test_router_gemm.py
"""

import pytest
import torch

from deepklox import router_gemm_bf16x2, split_fp32_to_bf16x2
from .utils import get_scope_params

DEVICE = "xpu"
SCALE = 1.0 / 256.0

FULL_SCOPE_PARAMS = {
    "default": {
        "m": [1, 2, 3, 4, 8, 16, 32, 64, 256, 1024, 4096, 8192],
        "n": [128, 192, 256],
        "k": [3072, 4096, 6144],
    }
}

CI_SCOPE_PARAMS = {
    # CI keeps MNK tiny: K=128 is two K-tiles (enough
    # to exercise the split-K reduction). N=64 takes the tiled path, N=128 and
    # N=256 take the GEMV path at its two lane widths. M=3 is the only small M
    # that is not its own power of two, so it covers the padded GEMV rows.
    "default": {
        "m": [1, 3, 32],
        "n": [64, 128, 256],
        "k": [128],
    }
}
ACTIVE_SCOPE_PARAMS = get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS)

xpu_required = pytest.mark.skipif(
    not (hasattr(torch, "xpu") and torch.xpu.is_available()),
    reason="requires an XPU device",
)


def _make_inputs(m, n, k, seed=1234):
    torch.manual_seed(seed)
    x_bf16 = torch.randn(m, k, dtype=torch.bfloat16, device=DEVICE) / 8.0
    w_fp32 = torch.randn(n, k, dtype=torch.float32, device=DEVICE) / 8.0
    return x_bf16, w_fp32


@xpu_required
@pytest.mark.parametrize("k", ACTIVE_SCOPE_PARAMS["k"])
@pytest.mark.parametrize("n", ACTIVE_SCOPE_PARAMS["n"])
@pytest.mark.parametrize("m", ACTIVE_SCOPE_PARAMS["m"])
def test_router_gemm_bf16x2_correctness(m, n, k):
    x_bf16, w_fp32 = _make_inputs(m, n, k)
    ref = torch.nn.functional.linear(x_bf16.float(), w_fp32)

    w_high, w_low = split_fp32_to_bf16x2(w_fp32, SCALE)
    out = router_gemm_bf16x2(x_bf16, w_high, w_low, SCALE)
    torch.xpu.synchronize()

    assert out.dtype == torch.float32
    torch.testing.assert_close(out, ref, rtol=1e-3, atol=1e-4)

    max_abs = (out - ref).abs().max().item()
    assert max_abs < 1e-4, f"max abs err {max_abs:.2e} exceeds 1e-4"

    def max_rel(t):
        return ((t - ref).abs() / (ref.abs() + 1e-6)).max().item()

    # The two-term split must beat a plain bf16 weight cast.
    naive = torch.nn.functional.linear(x_bf16, w_fp32.to(torch.bfloat16)).float()
    assert max_rel(out) <= max_rel(naive) + 1e-3, (
        f"bf16x2 rel err {max_rel(out):.4e} worse than naive bf16 {max_rel(naive):.4e}"
    )
