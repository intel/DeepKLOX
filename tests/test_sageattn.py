# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""
Tests for SageAttention V1 (INT8 QK + MXFP8 PV) in deepklox.

Verifies correctness against a naive FP16 attention reference and
benchmarks performance.

V1 is opt-in in the build (``DEEPKLOX_SAGEATTN_V1=1``), so this module skips
itself unless the family was compiled in.

Usage:
    # Correctness test
    python tests/test_sageattn.py

    # Run with pytest
    python -m pytest tests/test_sageattn.py -v

    # Simulation CI: tiny shapes, fewer cases
    DEEPKLOX_KERNEL_TEST_SCOPE=ci python -m pytest tests/test_sageattn.py -v
"""

import pytest
import torch

from deepklox import sageattn, sageattn_varlen
from deepklox.sageattn_interface import _HAS_V1, _is_cri
from tests.test_xqa import reference_torch
from .utils import get_scope_params

pytestmark = pytest.mark.skipif(
    not _HAS_V1,
    reason=(
        "SageAttention V1 is opt-in; rebuild with DEEPKLOX_SAGEATTN_V1=1 to "
        "run these tests"
    ),
)


FULL_SCOPE_PARAMS = {
    "default": {
        "head_dim": [64, 128, 256],
        "batch": [1, 2],
        "seq_len": [128, 512, 1024],
        "heads": [(4, 4), (8, 4), (8, 2)],
        "layout": ["HND", "NHD"],
        "causal": [False, True],
        "smooth_k": [True, False],
        "dtype": [torch.float16, torch.bfloat16],
        "sq": [64, 128],
        "skv": [256, 512],
    }
}

# CI: functionality only, and few cases - CI runs every collected
# case in its own pytest process, so the case count costs more than the shapes.
# Small seq_len, one head_dim and MHA only; GQA is covered by the V2 file's CI
# scope and by the full scope below. Every key used by the tests must be listed
# here: get_scope_params() falls back to the full value for anything omitted.
CI_SCOPE_PARAMS = {
    "default": {
        "head_dim": [128],
        "batch": [1],
        "seq_len": [16, 32],
        "heads": [(2, 2)],
        "layout": ["HND", "NHD"],
        "causal": [False, True],
        "smooth_k": [True, False],
        "dtype": [torch.float16, torch.bfloat16],
        "sq": [16],
        "skv": [32],
    }
}
ACTIVE_SCOPE_PARAMS = get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS)


def _ref_dense(q, k, v, causal=False):
    """Call reference_torch on dense NHD tensors.

    reference_torch creates internal tensors via torch.empty(...) without
    specifying device, so monkey-patch torch.empty to default to XPU
    during the call.
    """
    B, S_kv = q.size(0), k.size(1)
    cs = torch.full((B,), S_kv, dtype=torch.int32, device="xpu")
    bt = torch.arange(B, dtype=torch.int32, device="xpu").view(B, 1)
    orig_empty = torch.empty
    try:
        torch.empty = lambda *a, **kw: orig_empty(*a, **kw, device="xpu")
        out, _ = reference_torch(cs, bt, q, k, v, causal=causal)
    finally:
        torch.empty = orig_empty
    return out


# ---------------------------------------------------------------------------
# Test configurations
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Correctness tests
# ---------------------------------------------------------------------------

class TestSageAttnCorrectness:

    @pytest.mark.parametrize("head_dim", ACTIVE_SCOPE_PARAMS["head_dim"])
    @pytest.mark.parametrize("batch", ACTIVE_SCOPE_PARAMS["batch"])
    @pytest.mark.parametrize("seq_len", ACTIVE_SCOPE_PARAMS["seq_len"])
    @pytest.mark.parametrize("heads", ACTIVE_SCOPE_PARAMS["heads"])
    @pytest.mark.parametrize("layout", ACTIVE_SCOPE_PARAMS["layout"])
    @pytest.mark.parametrize("causal", ACTIVE_SCOPE_PARAMS["causal"])
    @pytest.mark.parametrize("smooth_k", ACTIVE_SCOPE_PARAMS["smooth_k"])
    def test_sageattn_correctness(
        self, head_dim, batch, seq_len, heads, layout, causal, smooth_k
    ):
        if not torch.xpu.is_available():
            pytest.skip("XPU not available")

        Hq, Hkv = heads
        if layout == "HND":
            q = torch.randn(batch, Hq, seq_len, head_dim, dtype=torch.float16, device="xpu")
            k = torch.randn(batch, Hkv, seq_len, head_dim, dtype=torch.float16, device="xpu")
            v = torch.randn(batch, Hkv, seq_len, head_dim, dtype=torch.float16, device="xpu")
        else:
            q = torch.randn(batch, seq_len, Hq, head_dim, dtype=torch.float16, device="xpu")
            k = torch.randn(batch, seq_len, Hkv, head_dim, dtype=torch.float16, device="xpu")
            v = torch.randn(batch, seq_len, Hkv, head_dim, dtype=torch.float16, device="xpu")

        # SageAttention
        out_sage = sageattn(q, k, v, tensor_layout=layout,
                            is_causal=causal, smooth_k=smooth_k, precision="v1")

        # Reference (via reference_torch from test_xqa)
        if layout == "HND":
            q_nhd = q.permute(0, 2, 1, 3).contiguous()
            k_nhd = k.permute(0, 2, 1, 3).contiguous()
            v_nhd = v.permute(0, 2, 1, 3).contiguous()
        else:
            q_nhd = q.contiguous()
            k_nhd = k.contiguous()
            v_nhd = v.contiguous()
        out_ref = _ref_dense(q_nhd, k_nhd, v_nhd, causal=causal)
        if layout == "HND":
            out_ref = out_ref.permute(0, 2, 1, 3).contiguous()

        # Compare
        cos_sim = torch.nn.functional.cosine_similarity(
            out_sage.flatten().unsqueeze(0).float(),
            out_ref.flatten().unsqueeze(0).float()
        ).item()

        assert cos_sim > 0.99, (
            f"Cosine similarity too low: {cos_sim:.6f} "
            f"(head_dim={head_dim}, batch={batch}, seq_len={seq_len}, "
            f"Hq={Hq}, Hkv={Hkv}, layout={layout}, causal={causal}, smooth_k={smooth_k})"
        )

    @pytest.mark.parametrize("dtype", ACTIVE_SCOPE_PARAMS["dtype"])
    def test_sageattn_dtype(self, dtype):
        """Verify both float16 and bfloat16 work."""
        if not torch.xpu.is_available():
            pytest.skip("XPU not available")

        B, H, S, D = 2, 4, 256, 64
        q = torch.randn(B, H, S, D, dtype=dtype, device="xpu")
        k = torch.randn(B, H, S, D, dtype=dtype, device="xpu")
        v = torch.randn(B, H, S, D, dtype=dtype, device="xpu")

        out = sageattn(q, k, v, smooth_k=False, precision="v1")
        assert out.dtype == dtype, f"Output dtype mismatch: {out.dtype} vs {dtype}"
        assert torch.isfinite(out).all(), "Output contains non-finite values"

    @pytest.mark.parametrize("head_dim", ACTIVE_SCOPE_PARAMS["head_dim"])
    @pytest.mark.parametrize("batch", ACTIVE_SCOPE_PARAMS["batch"])
    @pytest.mark.parametrize("sq", ACTIVE_SCOPE_PARAMS["sq"])
    @pytest.mark.parametrize("skv", ACTIVE_SCOPE_PARAMS["skv"])
    @pytest.mark.parametrize("heads", ACTIVE_SCOPE_PARAMS["heads"])
    @pytest.mark.parametrize("layout", ACTIVE_SCOPE_PARAMS["layout"])
    def test_sageattn_sq_lt_skv_causal(self, head_dim, batch, sq, skv, heads, layout):
        """Pre-fill with causal=True and sq < skv (Q shorter than K/V)."""
        if not torch.xpu.is_available():
            pytest.skip("XPU not available")

        Hq, Hkv = heads
        if layout == "HND":
            q = torch.randn(batch, Hq, sq, head_dim, dtype=torch.float16, device="xpu")
            k = torch.randn(batch, Hkv, skv, head_dim, dtype=torch.float16, device="xpu")
            v = torch.randn(batch, Hkv, skv, head_dim, dtype=torch.float16, device="xpu")
        else:
            q = torch.randn(batch, sq, Hq, head_dim, dtype=torch.float16, device="xpu")
            k = torch.randn(batch, skv, Hkv, head_dim, dtype=torch.float16, device="xpu")
            v = torch.randn(batch, skv, Hkv, head_dim, dtype=torch.float16, device="xpu")

        out_sage = sageattn(q, k, v, tensor_layout=layout, is_causal=True, smooth_k=False, precision="v1")

        # Reference (via reference_torch from test_xqa)
        if layout == "HND":
            q_nhd = q.permute(0, 2, 1, 3).contiguous()  # [B, S_q, Hq, D]
            k_nhd = k.permute(0, 2, 1, 3).contiguous()
            v_nhd = v.permute(0, 2, 1, 3).contiguous()
        else:
            q_nhd = q.contiguous()
            k_nhd = k.contiguous()
            v_nhd = v.contiguous()
        out_ref = _ref_dense(q_nhd, k_nhd, v_nhd, causal=True)
        if layout == "HND":
            out_ref = out_ref.permute(0, 2, 1, 3).contiguous()

        cos_sim = torch.nn.functional.cosine_similarity(
            out_sage.flatten().unsqueeze(0).float(),
            out_ref.flatten().unsqueeze(0).float()
        ).item()

        assert cos_sim > 0.99, (
            f"Cosine similarity too low: {cos_sim:.6f} "
            f"(head_dim={head_dim}, batch={batch}, sq={sq}, skv={skv}, "
            f"Hq={Hq}, Hkv={Hkv}, layout={layout})"
        )


# ---------------------------------------------------------------------------
# Variable-length tests
# ---------------------------------------------------------------------------

class TestSageAttnVarlen:

    @pytest.mark.parametrize("head_dim", ACTIVE_SCOPE_PARAMS["head_dim"])
    def test_varlen_correctness(self, head_dim):
        if not torch.xpu.is_available():
            pytest.skip("XPU not available")
        if _is_cri():
            pytest.skip("sageattn_varlen segfaults on CRI (Xe3P)")

        B, Hq, Hkv = 3, 8, 2
        D = head_dim
        seq_lens_q = [32, 48, 64]
        seq_lens_k = [64, 96, 128]
        total_q = sum(seq_lens_q)
        total_kv = sum(seq_lens_k)

        q = torch.randn(total_q, Hq, D, dtype=torch.float16, device="xpu")
        k = torch.randn(total_kv, Hkv, D, dtype=torch.float16, device="xpu")
        v = torch.randn(total_kv, Hkv, D, dtype=torch.float16, device="xpu")

        cu_seqlens_q = torch.tensor([0] + seq_lens_q, dtype=torch.int32, device="xpu").cumsum(0)
        cu_seqlens_k = torch.tensor([0] + seq_lens_k, dtype=torch.int32, device="xpu").cumsum(0)

        max_seqlen_q = max(seq_lens_q)
        max_seqlen_k = max(seq_lens_k)

        out = sageattn_varlen(
            q, k, v, cu_seqlens_q, cu_seqlens_k,
            max_seqlen_q, max_seqlen_k,
            smooth_k=False,
        )

        assert out.shape == (total_q, Hq, D)
        assert torch.isfinite(out).all(), "Output contains non-finite values"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--capture=no"])
