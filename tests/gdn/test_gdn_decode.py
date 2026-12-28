# Copyright (c) 2023 by FlashInfer team.
# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
# Adapted from FlashInfer tests/gdn/test_decode_delta_rule.py (https://github.com/flashinfer-ai/flashinfer);
# modified by Intel to run on XPU. See third-party-programs.txt.
#
# Tests for GDN decode APIs on XPU:
#   - gated_delta_rule_decode (V-major state)

from __future__ import annotations

import contextlib
import math
import os
import random
import re

import torch
import pytest

from .kernel_tiles import (
    DECODE_TILE_SMALL,
    last_bool_arguments,
    profiled_kernel_names,
    tiles_in,
)
from .reference_delta_rule import decode_delta_rule, gdn_gates
from ..utils import get_scope_params, get_test_scope
from deepklox.gdn_interface import (
    gated_delta_rule_decode,
)
from deepklox import _C

# Skip, rather than fail, in a deepklox build without the gdn kernel group.
pytestmark = pytest.mark.skipif(
    not hasattr(_C, "gated_delta_rule_decode"),
    reason="gated_delta_rule_decode needs a deepklox build with the gdn kernel group",
)


# ============================================================================
# Test scope parameters
#
# ``full`` scope runs the complete case matrix below. ``ci`` scope is a minimal
# smoke subset (one runnable case per test). Select the scope with the
# DEEPKLOX_KERNEL_TEST_SCOPE=ci|full environment variable.
# ============================================================================

FULL_SCOPE_PARAMS = {
    "test_decode_kernel_basic_pretranspose": {
        "dtype": ["bfloat16"],
        "batch_size": [1, 2, 4, 8, 16, 32, 64, 128, 256, 512],
        "num_q_heads, num_k_heads, num_v_heads": [(16, 16, 32)],
        # 64 and 128 are served by the Xe3p specialized kernel. 256 is not
        # (xe_3/gdn_decode_xe3.cpp only covers {32, 64, 128}): Xe3p rejects it.
        "head_size": [64, 128, 256],
        "scale": [1.0],
        "alpha": [True],
        "beta": [True],
    },
    "test_decode_kernel_pretranspose_pool": {
        "dtype": ["bfloat16"],
        "batch_size": [1, 4, 16, 32],
        "num_q_heads, num_k_heads, num_v_heads": [(16, 16, 32)],
        # Same split as test_decode_kernel_basic_pretranspose, for the
        # pool+indices path.
        "head_size": [64, 128, 256],
        "scale": [1.0],
        "state_dtype": ["bfloat16", "float32"],
    },
    "test_decode_kernel_pretranspose_pool_negative_indices": {
        "dtype": ["bfloat16"],
        "batch_size": [1, 4, 8, 32, 127],
        "num_q_heads, num_k_heads, num_v_heads": [(16, 16, 32)],
        "head_size": [128],
        "scale": [1.0],
    },
    "test_decode_kernel_pretranspose_pool_all_padding": {
        "dtype": ["bfloat16"],
        "batch_size": [1, 4, 16, 32],
        "num_q_heads, num_k_heads, num_v_heads": [(16, 16, 32)],
        "head_size": [128],
        "scale": [1.0],
    },
    "test_decode_kernel_bf16_padding_indices": {
        "batch_size": [1, 4, 16, 32],
        "num_q_heads, num_v_heads": [(16, 32)],
        "head_size": [128],
        "scale": [1.0],
    },
    "test_output_state_indices": {
        "batch_size": [1, 4, 16],
        "state_dtype": ["bfloat16", "float32"],
    },
    "test_output_state_indices_same_as_input": {
        "batch_size": [1, 4, 16],
        "state_dtype": ["bfloat16", "float32"],
    },
    "test_decode_precomputed_gates": {
        "batch_size": [1, 33],
        "H, HV": [(16, 32), (8, 24)],
        "head_size": [128, 64, 32],
        "state_mode": ["direct", "pool"],
        "state_dtype": ["float32", "bfloat16"],
        "use_qk_l2norm": [True, False],
    },
    "test_decode_calling_forms_match_bitwise": {
        "batch_size": [1, 2, 4, 33],
        "H, HV": [(8, 24), (16, 48)],
        "state_dtype": ["float32", "bfloat16"],
    },
}

CI_SCOPE_PARAMS = {
    "test_decode_kernel_basic_pretranspose": {"batch_size": [1], "head_size": [128]},
    "test_decode_kernel_pretranspose_pool": {
        "batch_size": [1],
        "head_size": [128],
        "state_dtype": ["float32"],
    },
    "test_decode_kernel_pretranspose_pool_negative_indices": {"batch_size": [4]},
    "test_decode_kernel_pretranspose_pool_all_padding": {"batch_size": [1]},
    "test_decode_kernel_bf16_padding_indices": {"batch_size": [1]},
    "test_output_state_indices": {"batch_size": [1], "state_dtype": ["float32"]},
    "test_output_state_indices_same_as_input": {
        "batch_size": [1],
        "state_dtype": ["float32"],
    },
    # B 43 at Hv 24 (1032 heads) below head_size 128: the 8-row tile's row sums.
    "test_decode_precomputed_gates": {
        "batch_size": [43],
        "H, HV": [(8, 24)],
        "head_size": [128, 64],
        "state_mode": ["pool"],
        "state_dtype": ["float32"],
        "use_qk_l2norm": [False],
    },
    "test_decode_calling_forms_match_bitwise": {
        "batch_size": [4],
        "H, HV": [(8, 24)],
        "state_dtype": ["float32"],
    },
}

SCOPE_PARAMS = {
    name: get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS, name)
    for name in FULL_SCOPE_PARAMS
}


def _skip_if_no_xpu():
    """Skip test if no XPU device is available."""
    if not torch.xpu.is_available():
        pytest.skip("XPU device not available")


# Only the Xe3p decode/MTP kernels exist (csrc/gdn/gdn_decode.cpp): a shape they
# do not cover raises.
_XE3P_HEAD_K_DIMS = (32, 64, 128)
_XE3P_MAX_SPEC_TOKENS = 64


def _xe3p_rejects(head_size: int, dtype=torch.bfloat16, num_tokens: int = 1) -> bool:
    return bool(_C.is_xe3p()) and (
        head_size not in _XE3P_HEAD_K_DIMS
        or dtype is not torch.bfloat16
        or not 1 <= num_tokens <= _XE3P_MAX_SPEC_TOKENS
    )


def _expect_xe3p_rejection(*args, **kwargs):
    """pytest.raises for a shape Xe3p rejects; a no-op context elsewhere."""
    if _xe3p_rejects(*args, **kwargs):
        return pytest.raises(RuntimeError, match="on Xe3p supports")
    return contextlib.nullcontext()


# ============================================================================
# Test decode kernel with pretranspose version (V-major state [B, HV, V, K])
# ============================================================================


def _test_decode_kernel_pretranspose(
    dtype: str,
    batch_size: int,
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    head_size: int,
    scale: float,
    alpha: bool,
    beta: bool,
    seed: int | None = None,
):
    """Test single decode step with pretranspose (V-major) state layout."""
    _skip_if_no_xpu()

    random.seed(seed)
    torch.random.manual_seed(seed)

    num_sab_heads = num_v_heads

    dtype_torch = getattr(torch, dtype)
    kv_dtype = torch.float32
    device = torch.device("xpu")

    with device:
        q = torch.randn(batch_size, 1, num_q_heads, head_size, dtype=dtype_torch)
        k = torch.randn(batch_size, 1, num_k_heads, head_size, dtype=dtype_torch)
        v = torch.randn(batch_size, 1, num_v_heads, head_size, dtype=dtype_torch)
        k = torch.nn.functional.normalize(k, p=2.0, dim=-1)

        # Initial state (K-major for reference: [B, HV, K, V])
        input_state_ref = torch.randn(
            batch_size, num_sab_heads, head_size, head_size, dtype=kv_dtype
        )
        # Kernel expects V-major [B, HV, V, K], so transpose
        input_state_kernel = input_state_ref.transpose(-2, -1).contiguous()

        A_log = torch.randn(num_sab_heads, dtype=torch.float32) * 0.1
        dt_bias = torch.randn(num_sab_heads, dtype=torch.float32) * 0.1
        a = torch.randn(batch_size, 1, num_sab_heads, dtype=dtype_torch) * 0.1

        if beta:
            b_tensor = torch.randn(
                batch_size, 1, num_sab_heads, dtype=dtype_torch
            )
        else:
            b_tensor = (
                torch.ones(batch_size, 1, num_sab_heads, dtype=dtype_torch) * 10.0
            )

    our_state = input_state_kernel.clone()
    our_o, our_state = gated_delta_rule_decode(
        q=q, k=k, v=v,
        state=our_state,
        A_log=A_log, a=a, dt_bias=dt_bias, b=b_tensor,
        scale=scale,
        use_qk_l2norm=True,
    )

    torch.xpu.synchronize()
    our_o = our_o.squeeze(1)

    # Reference
    ref_o, ref_state = decode_delta_rule(
        q.squeeze(1).float().cpu(),
        k.squeeze(1).float().cpu(),
        v.squeeze(1).float().cpu(),
        input_state_ref.cpu(),
        A_log=A_log.cpu(),
        a=a.squeeze(1).cpu(),
        dt_bias=dt_bias.cpu(),
        b=b_tensor.squeeze(1).cpu(),
        scale_factor=scale,
        softplus_beta=1.0,
        softplus_threshold=20.0,
        use_l2_norm=True,
    )

    ref_o = ref_o.to(dtype_torch).to(device)
    ref_state = ref_state.transpose(-2, -1).contiguous().to(kv_dtype).to(device)

    atol_o = 5e-3
    rtol_o = 5e-3
    atol_kv = 5e-3
    rtol_kv = 5e-3

    torch.testing.assert_close(our_o, ref_o, atol=atol_o, rtol=rtol_o)
    torch.testing.assert_close(our_state, ref_state, atol=atol_kv, rtol=rtol_kv)


_SP = SCOPE_PARAMS["test_decode_kernel_basic_pretranspose"]


@pytest.mark.parametrize("beta", _SP["beta"])
@pytest.mark.parametrize("alpha", _SP["alpha"])
@pytest.mark.parametrize("scale", _SP["scale"])
@pytest.mark.parametrize("head_size", _SP["head_size"])
@pytest.mark.parametrize(
    "num_q_heads, num_k_heads, num_v_heads",
    _SP["num_q_heads, num_k_heads, num_v_heads"],
)
@pytest.mark.parametrize("batch_size", _SP["batch_size"])
@pytest.mark.parametrize("dtype", _SP["dtype"])
def test_decode_kernel_basic_pretranspose(
    dtype: str,
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    head_size: int,
    batch_size: int,
    scale: float | str,
    alpha: bool,
    beta: bool,
    seed: int = int(os.environ.get("SEED", "0")),
):
    scale_val = 1.0 / math.sqrt(head_size) if scale == "auto" else scale
    with _expect_xe3p_rejection(head_size):
        _test_decode_kernel_pretranspose(
            dtype, batch_size, num_q_heads, num_k_heads, num_v_heads,
            head_size, scale_val, alpha, beta, seed,
        )


# ============================================================================
# Test pretranspose kernel with pool + indices path
# ============================================================================


def _test_decode_kernel_pretranspose_pool(
    dtype: str,
    batch_size: int,
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    head_size: int,
    scale: float,
    pool_multiplier: int = 3,
    state_dtype: str = "float32",
    seed: int | None = None,
):
    """Pool+indices path must match gather → direct-state → scatter reference."""
    _skip_if_no_xpu()

    random.seed(seed)
    torch.random.manual_seed(seed)

    num_sab_heads = num_v_heads
    pool_size = batch_size * pool_multiplier
    dtype_torch = getattr(torch, dtype)
    kv_dtype = getattr(torch, state_dtype)
    device = torch.device("xpu")

    with device:
        q = torch.randn(batch_size, 1, num_q_heads, head_size, dtype=dtype_torch)
        k = torch.nn.functional.normalize(
            torch.randn(batch_size, 1, num_k_heads, head_size, dtype=dtype_torch),
            p=2.0, dim=-1,
        )
        v = torch.randn(batch_size, 1, num_v_heads, head_size, dtype=dtype_torch)

        A_log = torch.randn(num_sab_heads, dtype=torch.float32) * 0.1
        dt_bias = torch.randn(num_sab_heads, dtype=torch.float32) * 0.1
        a = torch.randn(batch_size, 1, num_sab_heads, dtype=dtype_torch) * 0.1
        b = torch.randn(batch_size, 1, num_sab_heads, dtype=dtype_torch)

        # Pool in V-major [pool, HV, V, K] layout
        pool = torch.randn(
            pool_size, num_sab_heads, head_size, head_size, dtype=kv_dtype
        )

        # Non-trivial indices: every pool_multiplier-th slot
        indices = (
            torch.arange(batch_size, dtype=torch.int32, device=device) * pool_multiplier
        )

    # ── Pool path ──
    pool_under_test = pool.clone()
    out_pool, returned_pool = gated_delta_rule_decode(
        q=q, k=k, v=v,
        state=None,
        A_log=A_log, a=a, dt_bias=dt_bias, b=b,
        scale=scale, use_qk_l2norm=True,
        initial_state=pool_under_test,
        initial_state_indices=indices,
    )

    # Omitting output_state_indices must update and return the input pool
    # directly rather than exposing a gathered temporary state.
    assert returned_pool.data_ptr() == pool_under_test.data_ptr()

    # ── Direct-state reference ──
    gathered_state = pool[indices].clone()
    out_direct, updated_state = gated_delta_rule_decode(
        q=q, k=k, v=v,
        state=gathered_state,
        A_log=A_log, a=a, dt_bias=dt_bias, b=b,
        scale=scale, use_qk_l2norm=True,
    )

    atol = 5e-3
    rtol = 5e-3

    torch.testing.assert_close(out_pool, out_direct, atol=atol, rtol=rtol)
    torch.testing.assert_close(
        pool_under_test[indices], updated_state, atol=atol, rtol=rtol
    )

    # Non-selected pool slots must be exactly unchanged
    mask = torch.ones(pool_size, dtype=torch.bool, device=device)
    mask[indices] = False
    torch.testing.assert_close(pool_under_test[mask], pool[mask], atol=0.0, rtol=0.0)


_SP = SCOPE_PARAMS["test_decode_kernel_pretranspose_pool"]


@pytest.mark.parametrize("state_dtype", _SP["state_dtype"])
@pytest.mark.parametrize("scale", _SP["scale"])
@pytest.mark.parametrize("head_size", _SP["head_size"])
@pytest.mark.parametrize(
    "num_q_heads, num_k_heads, num_v_heads",
    _SP["num_q_heads, num_k_heads, num_v_heads"],
)
@pytest.mark.parametrize("batch_size", _SP["batch_size"])
@pytest.mark.parametrize("dtype", _SP["dtype"])
def test_decode_kernel_pretranspose_pool(
    dtype: str,
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    head_size: int,
    batch_size: int,
    scale: float,
    state_dtype: str,
    seed: int = int(os.environ.get("SEED", "0")),
):
    with _expect_xe3p_rejection(head_size):
        _test_decode_kernel_pretranspose_pool(
            dtype, batch_size, num_q_heads, num_k_heads, num_v_heads,
            head_size, scale, state_dtype=state_dtype, seed=seed,
        )


# ============================================================================
# Test pretranspose kernel pool + indices with negative indices (padding)
# ============================================================================


def _test_decode_kernel_pretranspose_pool_negative_indices(
    dtype: str,
    batch_size: int,
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    head_size: int,
    scale: float,
    pool_multiplier: int = 2,
    padding_fraction: float = 0.2,
    seed: int | None = None,
):
    """Pool+indices with negative indices must zero output for padding slots
    and match the Python reference for valid slots."""
    _skip_if_no_xpu()

    random.seed(seed)
    torch.random.manual_seed(seed)

    num_sab_heads = num_v_heads
    pool_size = batch_size * pool_multiplier
    dtype_torch = getattr(torch, dtype)
    device = torch.device("xpu")

    with device:
        q = torch.randn(batch_size, 1, num_q_heads, head_size, dtype=dtype_torch)
        k = torch.nn.functional.normalize(
            torch.randn(batch_size, 1, num_k_heads, head_size, dtype=dtype_torch),
            p=2.0,
            dim=-1,
        )
        v = torch.randn(batch_size, 1, num_v_heads, head_size, dtype=dtype_torch)

        A_log = torch.randn(num_sab_heads, dtype=torch.float32) * 0.1
        dt_bias = torch.randn(num_sab_heads, dtype=torch.float32) * 0.1
        a = torch.randn(batch_size, 1, num_sab_heads, dtype=dtype_torch) * 0.1
        b = torch.randn(batch_size, 1, num_sab_heads, dtype=dtype_torch)

        # Float32 state pool
        pool = torch.randn(
            pool_size, num_sab_heads, head_size, head_size, dtype=torch.float32
        )

        # Build indices with ~padding_fraction padding slots
        indices = torch.arange(batch_size, dtype=torch.int32, device=device)
        mask = torch.rand(batch_size, device=device) < padding_fraction
        # Ensure at least one valid and one padding slot when batch_size >= 2
        if batch_size >= 2:
            mask[0] = False  # first slot valid
            mask[-1] = True  # last slot padding
        indices[mask] = -1

        # Map valid indices to random non-contiguous pool slots
        valid_mask = indices >= 0
        num_valid = valid_mask.sum().item()
        if num_valid > 0:
            valid_slots = torch.randperm(pool_size, device=device)[:num_valid].to(
                torch.int32
            )
            indices[valid_mask] = valid_slots

    pool_under_test = pool.clone()
    out_pool, _ = gated_delta_rule_decode(
        q=q, k=k, v=v,
        state=None,
        A_log=A_log, a=a, dt_bias=dt_bias, b=b,
        scale=scale, use_qk_l2norm=True,
        initial_state=pool_under_test,
        initial_state_indices=indices,
    )
    torch.xpu.synchronize()

    # Padding slots must produce zero output
    invalid_mask = indices < 0
    if invalid_mask.any():
        padded_output = out_pool[invalid_mask]
        assert torch.all(padded_output == 0), (
            f"Padding slots must produce zero output, "
            f"but got max abs = {padded_output.abs().max().item()}"
        )

    # Valid slots: compare per-sample against Python reference
    valid_indices_local = torch.where(valid_mask)[0].cpu().numpy()
    pool_snapshot = pool.clone()

    for i in valid_indices_local:
        pool_idx = indices[i].item()
        ref_o, ref_s = decode_delta_rule(
            q[i].squeeze(0).unsqueeze(0).float().cpu(),
            k[i].squeeze(0).unsqueeze(0).float().cpu(),
            v[i].squeeze(0).unsqueeze(0).float().cpu(),
            pool_snapshot[pool_idx]
            .float()
            .transpose(-2, -1)
            .contiguous()
            .unsqueeze(0)
            .cpu(),
            A_log=A_log.cpu(),
            a=a[i].squeeze(0).unsqueeze(0).cpu(),
            dt_bias=dt_bias.float().cpu(),
            b=b[i].squeeze(0).unsqueeze(0).cpu(),
            scale_factor=scale,
            use_l2_norm=True,
        )
        torch.testing.assert_close(
            out_pool[i].float().squeeze(0).cpu(),
            ref_o.squeeze(0),
            atol=1e-2,
            rtol=1e-2,
        )
        torch.testing.assert_close(
            pool_under_test[pool_idx].float().cpu(),
            ref_s.squeeze(0).transpose(-2, -1),
            atol=1e-2,
            rtol=1e-2,
        )

    # Untouched pool slots must remain unchanged
    used_pool_indices = indices[valid_mask].unique()
    touched = torch.zeros(pool_size, dtype=torch.bool, device=device)
    if len(used_pool_indices) > 0:
        touched[used_pool_indices.long()] = True
    torch.testing.assert_close(
        pool_under_test[~touched], pool[~touched], atol=0.0, rtol=0.0
    )


def _test_decode_kernel_pretranspose_pool_all_padding(
    dtype: str,
    batch_size: int,
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    head_size: int,
    scale: float,
    pool_multiplier: int = 2,
    seed: int | None = None,
):
    """When ALL indices are negative (entire batch is padding), output must be
    all zeros and the pool must remain completely unchanged."""
    _skip_if_no_xpu()

    random.seed(seed)
    torch.random.manual_seed(seed)

    num_sab_heads = num_v_heads
    pool_size = batch_size * pool_multiplier
    dtype_torch = getattr(torch, dtype)
    device = torch.device("xpu")

    with device:
        q = torch.randn(batch_size, 1, num_q_heads, head_size, dtype=dtype_torch)
        k = torch.randn(batch_size, 1, num_k_heads, head_size, dtype=dtype_torch)
        v = torch.randn(batch_size, 1, num_v_heads, head_size, dtype=dtype_torch)

        A_log = torch.randn(num_sab_heads, dtype=torch.float32) * 0.1
        dt_bias = torch.randn(num_sab_heads, dtype=torch.float32) * 0.1
        a = torch.randn(batch_size, 1, num_sab_heads, dtype=dtype_torch) * 0.1
        b = torch.randn(batch_size, 1, num_sab_heads, dtype=dtype_torch)

        pool = torch.randn(
            pool_size, num_sab_heads, head_size, head_size, dtype=torch.float32
        )
        indices = torch.full((batch_size,), -1, dtype=torch.int32, device=device)

    pool_under_test = pool.clone()
    out, _ = gated_delta_rule_decode(
        q=q, k=k, v=v,
        state=None,
        A_log=A_log, a=a, dt_bias=dt_bias, b=b,
        scale=scale, use_qk_l2norm=True,
        initial_state=pool_under_test,
        initial_state_indices=indices,
    )
    torch.xpu.synchronize()

    assert torch.all(out == 0), (
        f"All-padding batch must produce zero output, "
        f"but got max abs = {out.abs().max().item()}"
    )
    torch.testing.assert_close(
        pool_under_test,
        pool,
        atol=0.0,
        rtol=0.0,
        msg="All-padding batch must not modify any pool state",
    )


_SP = SCOPE_PARAMS["test_decode_kernel_pretranspose_pool_negative_indices"]


@pytest.mark.parametrize("scale", _SP["scale"])
@pytest.mark.parametrize("head_size", _SP["head_size"])
@pytest.mark.parametrize(
    "num_q_heads, num_k_heads, num_v_heads",
    _SP["num_q_heads, num_k_heads, num_v_heads"],
)
@pytest.mark.parametrize("batch_size", _SP["batch_size"])
@pytest.mark.parametrize("dtype", _SP["dtype"])
def test_decode_kernel_pretranspose_pool_negative_indices(
    dtype: str,
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    head_size: int,
    batch_size: int,
    scale: float,
    seed: int = int(os.environ.get("SEED", "0")),
):
    _test_decode_kernel_pretranspose_pool_negative_indices(
        dtype, batch_size, num_q_heads, num_k_heads, num_v_heads,
        head_size, scale, seed=seed,
    )


_SP = SCOPE_PARAMS["test_decode_kernel_pretranspose_pool_all_padding"]


@pytest.mark.parametrize("scale", _SP["scale"])
@pytest.mark.parametrize("head_size", _SP["head_size"])
@pytest.mark.parametrize(
    "num_q_heads, num_k_heads, num_v_heads",
    _SP["num_q_heads, num_k_heads, num_v_heads"],
)
@pytest.mark.parametrize("batch_size", _SP["batch_size"])
@pytest.mark.parametrize("dtype", _SP["dtype"])
def test_decode_kernel_pretranspose_pool_all_padding(
    dtype: str,
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    head_size: int,
    batch_size: int,
    scale: float,
    seed: int = int(os.environ.get("SEED", "0")),
):
    _test_decode_kernel_pretranspose_pool_all_padding(
        dtype, batch_size, num_q_heads, num_k_heads, num_v_heads,
        head_size, scale, seed=seed,
    )


# ============================================================================
# Test bf16 decode kernel with negative (padding) indices
# ============================================================================


def _test_decode_kernel_bf16_padding_indices(
    batch_size: int,
    num_q_heads: int,
    num_v_heads: int,
    head_size: int,
    scale: float,
    padding_fraction: float = 0.5,
    seed: int = 0,
):
    """bf16 kernel with mixed negative/valid indices must not crash and must
    produce correct output and state updates for valid slots."""
    _skip_if_no_xpu()

    random.seed(seed)
    torch.random.manual_seed(seed)

    pool_size = batch_size * 2 + 1  # slot 0 = null buffer; real slots start at 1
    device = torch.device("xpu")

    with device:
        q = torch.randn(batch_size, 1, num_q_heads, head_size, dtype=torch.bfloat16)
        k = torch.nn.functional.normalize(
            torch.randn(batch_size, 1, num_q_heads, head_size, dtype=torch.bfloat16),
            p=2.0,
            dim=-1,
        )
        v = torch.randn(batch_size, 1, num_v_heads, head_size, dtype=torch.bfloat16)

        A_log = torch.randn(num_v_heads, dtype=torch.float32) * 0.1
        dt_bias = torch.randn(num_v_heads, dtype=torch.float32) * 0.1
        a = torch.randn(batch_size, 1, num_v_heads, dtype=torch.bfloat16) * 0.1
        b = torch.randn(batch_size, 1, num_v_heads, dtype=torch.bfloat16)

        # Slot 0 = null buffer (zeros); real slots start from 1
        pool = torch.zeros(
            pool_size, num_v_heads, head_size, head_size, dtype=torch.bfloat16
        )
        pool[1:] = torch.randn(
            pool_size - 1, num_v_heads, head_size, head_size, dtype=torch.bfloat16
        )

        # Build indices: some slots are padding (-1), others map to real slots [1, pool_size)
        indices = torch.arange(1, batch_size + 1, dtype=torch.int32, device=device)
        mask = torch.rand(batch_size, device=device) < padding_fraction
        if batch_size >= 2:
            mask[0] = False  # ensure at least one valid
            mask[-1] = True  # ensure at least one padding
        indices[mask] = -1

    valid_mask = indices >= 0

    # Pool path under test
    pool_under_test = pool.clone()
    out_pool, _ = gated_delta_rule_decode(
        q=q, k=k, v=v,
        state=None,
        A_log=A_log, a=a, dt_bias=dt_bias, b=b,
        scale=scale, use_qk_l2norm=True,
        initial_state=pool_under_test,
        initial_state_indices=indices,
    )
    torch.xpu.synchronize()

    # Direct-state reference for valid slots only
    if valid_mask.any():
        valid_indices = indices[valid_mask]
        gathered = pool[valid_indices].clone()
        out_direct, updated = gated_delta_rule_decode(
            q=q[valid_mask], k=k[valid_mask], v=v[valid_mask],
            state=gathered,
            A_log=A_log, a=a[valid_mask], dt_bias=dt_bias, b=b[valid_mask],
            scale=scale, use_qk_l2norm=True,
        )
        atol, rtol = 5e-3, 5e-3
        torch.testing.assert_close(
            out_pool[valid_mask], out_direct, atol=atol, rtol=rtol
        )
        torch.testing.assert_close(
            pool_under_test[valid_indices], updated, atol=atol, rtol=rtol
        )

    # Non-selected real slots must be untouched
    used = indices[valid_mask].to(device)
    unused_mask = torch.ones(pool_size, dtype=torch.bool, device=device)
    unused_mask[used] = False
    unused_mask[0] = False  # slot 0 may be modified (null buffer)
    torch.testing.assert_close(
        pool_under_test[unused_mask], pool[unused_mask], atol=0.0, rtol=0.0
    )


_SP = SCOPE_PARAMS["test_decode_kernel_bf16_padding_indices"]


@pytest.mark.parametrize("scale", _SP["scale"])
@pytest.mark.parametrize("head_size", _SP["head_size"])
@pytest.mark.parametrize("num_q_heads, num_v_heads", _SP["num_q_heads, num_v_heads"])
@pytest.mark.parametrize("batch_size", _SP["batch_size"])
def test_decode_kernel_bf16_padding_indices(
    batch_size: int,
    num_q_heads: int,
    num_v_heads: int,
    head_size: int,
    scale: float,
    seed: int = int(os.environ.get("SEED", "0")),
):
    _test_decode_kernel_bf16_padding_indices(
        batch_size, num_q_heads, num_v_heads, head_size, scale, seed=seed
    )


# ============================================================================
# Tests for output_state_indices (separate read/write pool indices)
# ============================================================================


_SP = SCOPE_PARAMS["test_output_state_indices"]


@pytest.mark.parametrize("state_dtype", _SP["state_dtype"])
@pytest.mark.parametrize("batch_size", _SP["batch_size"])
def test_output_state_indices(batch_size: int, state_dtype: str):
    """Test that output_state_indices writes to different pool slots than read."""
    _skip_if_no_xpu()

    num_q_heads: int = 16
    num_k_heads: int = 16
    num_v_heads: int = 32
    head_size: int = 128

    seed: int = 42
    random.seed(seed)
    torch.random.manual_seed(seed)

    num_sab_heads = num_v_heads
    pool_size = batch_size * 4
    dtype_torch = torch.bfloat16
    kv_dtype = getattr(torch, state_dtype)
    device = torch.device("xpu")

    with device:
        q = torch.randn(batch_size, 1, num_q_heads, head_size, dtype=dtype_torch)
        k = torch.nn.functional.normalize(
            torch.randn(batch_size, 1, num_k_heads, head_size, dtype=dtype_torch),
            p=2.0, dim=-1,
        )
        v = torch.randn(batch_size, 1, num_v_heads, head_size, dtype=dtype_torch)
        A_log = torch.randn(num_sab_heads, dtype=torch.float32) * 0.1
        dt_bias = torch.randn(num_sab_heads, dtype=torch.float32) * 0.1
        a = torch.randn(batch_size, 1, num_sab_heads, dtype=dtype_torch) * 0.1
        b = torch.randn(batch_size, 1, num_sab_heads, dtype=dtype_torch)

        pool = torch.randn(
            pool_size, num_sab_heads, head_size, head_size, dtype=kv_dtype
        )

        # Read from first batch_size slots, write to second batch_size slots
        read_indices = torch.arange(batch_size, dtype=torch.int32, device=device)
        write_indices = torch.arange(
            batch_size, 2 * batch_size, dtype=torch.int32, device=device
        )

    pool_orig = pool.clone()
    pool_under_test = pool.clone()

    out, _ = gated_delta_rule_decode(
        q=q, k=k, v=v,
        state=None,
        A_log=A_log, a=a, dt_bias=dt_bias, b=b,
        scale=1.0, use_qk_l2norm=True,
        initial_state=pool_under_test,
        initial_state_indices=read_indices,
        output_state_indices=write_indices,
    )

    # Reference: direct state path (gather from read slots)
    gathered = pool_orig[read_indices].clone()
    out_ref, updated_ref = gated_delta_rule_decode(
        q=q, k=k, v=v,
        state=gathered,
        A_log=A_log, a=a, dt_bias=dt_bias, b=b,
        scale=1.0, use_qk_l2norm=True,
    )

    atol = 1e-3
    rtol = 1e-3

    # Outputs must match
    torch.testing.assert_close(out, out_ref, atol=atol, rtol=rtol)

    # Write slots must contain updated state
    torch.testing.assert_close(
        pool_under_test[write_indices], updated_ref, atol=atol, rtol=rtol
    )

    # Read slots must be unchanged (we wrote to different slots)
    torch.testing.assert_close(
        pool_under_test[read_indices], pool_orig[read_indices], atol=atol, rtol=rtol
    )

    # Other slots must be unchanged
    used_mask = torch.zeros(pool_size, dtype=torch.bool, device=device)
    used_mask[read_indices] = True
    used_mask[write_indices] = True
    torch.testing.assert_close(
        pool_under_test[~used_mask], pool_orig[~used_mask], atol=atol, rtol=rtol
    )


_SP = SCOPE_PARAMS["test_output_state_indices_same_as_input"]


@pytest.mark.parametrize("state_dtype", _SP["state_dtype"])
@pytest.mark.parametrize("batch_size", _SP["batch_size"])
def test_output_state_indices_same_as_input(batch_size: int, state_dtype: str):
    """output_state_indices == initial_state_indices must match existing pool behavior."""
    _skip_if_no_xpu()

    torch.random.manual_seed(42)

    num_sab_heads = 32
    pool_size = batch_size * 3
    dtype_torch = torch.bfloat16
    kv_dtype = getattr(torch, state_dtype)
    device = torch.device("xpu")
    head_size = 128

    with device:
        q = torch.randn(batch_size, 1, 16, head_size, dtype=dtype_torch)
        k = torch.nn.functional.normalize(
            torch.randn(batch_size, 1, 16, head_size, dtype=dtype_torch),
            p=2.0, dim=-1,
        )
        v = torch.randn(batch_size, 1, num_sab_heads, head_size, dtype=dtype_torch)
        A_log = torch.randn(num_sab_heads, dtype=torch.float32) * 0.1
        dt_bias = torch.randn(num_sab_heads, dtype=torch.float32) * 0.1
        a = torch.randn(batch_size, 1, num_sab_heads, dtype=dtype_torch) * 0.1
        b = torch.randn(batch_size, 1, num_sab_heads, dtype=dtype_torch)
        pool = torch.randn(
            pool_size, num_sab_heads, head_size, head_size, dtype=kv_dtype
        )
        indices = torch.arange(batch_size, dtype=torch.int32, device=device) * 3

    # Without output_state_indices
    pool1 = pool.clone()
    out1, _ = gated_delta_rule_decode(
        q=q, k=k, v=v,
        state=None,
        A_log=A_log, a=a, dt_bias=dt_bias, b=b,
        scale=1.0, use_qk_l2norm=True,
        initial_state=pool1,
        initial_state_indices=indices,
    )

    # With output_state_indices == initial_state_indices
    pool2 = pool.clone()
    out2, _ = gated_delta_rule_decode(
        q=q, k=k, v=v,
        state=None,
        A_log=A_log, a=a, dt_bias=dt_bias, b=b,
        scale=1.0, use_qk_l2norm=True,
        initial_state=pool2,
        initial_state_indices=indices,
        output_state_indices=indices,
    )
    atol = 1e-3
    rtol = 1e-3

    torch.testing.assert_close(out1, out2, atol=atol, rtol=rtol)
    torch.testing.assert_close(pool1, pool2, atol=atol, rtol=rtol)


# CI runs every collected case as its own process, so it
# keeps only test_decode_kernel_basic_pretranspose, at its CI_SCOPE_PARAMS shape.
# Everything else is dropped before collection, so CI never spawns a process
# for it.
def _assert_output_matches(out, ref, atol=2e-3, rtol=1e-2):
    """out against ref, after checking that an all-zero out would fail."""
    assert not torch.allclose(torch.zeros_like(ref), ref, atol=atol, rtol=rtol), (
        "the reference output is too small for the tolerance to catch a wrong one")
    torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)


def _strided_pool(slots, num_v_heads, value_size, head_size, dtype, slot_pad, device, base_pad=0):
    """A [slots, HV, V, K] pool whose slots sit slot_pad elements apart beyond
    their size (vLLM's paged cache gives each slot one block), starting base_pad
    elements into its storage, the padding NaN. Returns (storage, pool view)."""
    slot = num_v_heads * value_size * head_size
    storage = torch.full((base_pad + slots * (slot + slot_pad),), float("nan"), dtype=dtype, device=device)
    pool = storage.as_strided(
        (slots, num_v_heads, value_size, head_size),
        (slot + slot_pad, value_size * head_size, head_size, 1),
        base_pad,
    )
    # Large enough that the decode output (max about 0.1) stands well above the
    # tests' tolerance: an all-zero output must fail.
    pool.copy_((torch.randn(slots, num_v_heads, value_size, head_size, device=device) * 0.5).to(dtype))
    return storage, pool


def _assert_padding_untouched(storage, slots, slot, slot_pad, base_pad=0):
    assert storage[:base_pad].isnan().all(), "padding before the pool written"
    if slot_pad:
        assert storage[base_pad:].view(slots, slot + slot_pad)[:, slot:].isnan().all(), "slot padding written"


@pytest.mark.parametrize("slot_pad", [0, 3, 8])
@pytest.mark.parametrize("state_dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("use_qk_l2norm", [False, True])
@pytest.mark.parametrize("value_size", [64, 128])
@pytest.mark.parametrize("num_k_heads, num_v_heads", [(4, 4), (2, 8)])
@pytest.mark.parametrize("head_size", [32, 64, 128])
def test_decode_layout_grid_matches_reference(
    head_size, num_k_heads, num_v_heads, value_size, use_qk_l2norm, state_dtype, slot_pad,
):
    """Decode against the reference over the shapes and pool layouts the Xe3p
    kernel serves: K 32/64/128, V != K, kv_ratio 1 and 4, q/k normalized by the
    caller or in the kernel, fp32 and bf16 state, and a pool read through
    permuted slots whose stride is padded (3: unaligned; 8: 32 B aligned, the
    fp32 K=128 fast path). Unread slots and the padding stay untouched."""
    _skip_if_no_xpu()
    torch.manual_seed(7)
    device = torch.device("xpu")
    dtype, sdtype = torch.bfloat16, getattr(torch, state_dtype)
    B, H, HV, K, V = 5, num_k_heads, num_v_heads, head_size, value_size
    q = torch.randn(B, 1, H, K, dtype=dtype, device=device)
    k = torch.randn(B, 1, H, K, dtype=dtype, device=device)
    if not use_qk_l2norm:   # the caller's normalization; the recurrence needs unit keys
        q = torch.nn.functional.normalize(q.float(), dim=-1).to(dtype)
        k = torch.nn.functional.normalize(k.float(), dim=-1).to(dtype)
    v = torch.randn(B, 1, HV, V, dtype=dtype, device=device)
    a = torch.randn(B, 1, HV, dtype=dtype, device=device) * 0.1
    b = torch.randn(B, 1, HV, dtype=dtype, device=device)
    A_log = torch.randn(HV, device=device) * 0.1
    dt_bias = torch.randn(HV, device=device) * 0.1
    slots = 2 * B
    storage, pool = _strided_pool(slots, HV, V, K, sdtype, slot_pad, device)
    before = pool.clone()
    read = torch.randperm(slots, device=device)[:B].to(torch.int32)
    scale = K ** -0.5

    out, returned = gated_delta_rule_decode(
        q, k, v, None, A_log, a, dt_bias, b, scale=scale, use_qk_l2norm=use_qk_l2norm,
        initial_state=pool, initial_state_indices=read,
    )
    torch.xpu.synchronize()
    assert returned.data_ptr() == pool.data_ptr()

    ref_o, ref_state = decode_delta_rule(
        q.squeeze(1).float().cpu(), k.squeeze(1).float().cpu(), v.squeeze(1).float().cpu(),
        before[read.long()].float().transpose(-2, -1).cpu(),
        A_log=A_log.cpu(), a=a.squeeze(1).cpu(), dt_bias=dt_bias.cpu(), b=b.squeeze(1).cpu(),
        scale_factor=scale, use_l2_norm=use_qk_l2norm,
    )
    state_tol = 5e-3 if sdtype is torch.float32 else 2e-2
    _assert_output_matches(out.squeeze(1).float().cpu(), ref_o)
    torch.testing.assert_close(
        pool[read.long()].float().cpu(), ref_state.transpose(-2, -1), atol=state_tol, rtol=state_tol,
    )
    unread = torch.ones(slots, dtype=torch.bool, device=device)
    unread[read.long()] = False
    assert torch.equal(pool[unread], before[unread]), "an unread slot was written"
    _assert_padding_untouched(storage, slots, HV * V * K, slot_pad)


@pytest.mark.parametrize("slot_pad, base_pad", [(8, 0), (0, 8)], ids=["slot_stride", "pool_base"])
def test_decode_pool_off_64b_lines_matches_reference(slot_pad, base_pad):
    """fp32 K=128 decode above 256 batch x value heads from a pool whose slots
    start 32 B past a 64 B line: a slot stride padded by 8 floats (every other
    slot) or a pool base 8 floats into its storage (every slot). Each state row
    then splits its 64 B lines between two lanes, which the L2-uncached state
    stores of large launches must not write. The updated slots match the
    reference; unread slots and the padding stay untouched."""
    _skip_if_no_xpu()
    torch.manual_seed(11)
    device = torch.device("xpu")
    dtype = torch.bfloat16
    B, H, HV, K, V = 32, 16, 32, 128, 128  # B * HV = 1024
    q = torch.randn(B, 1, H, K, dtype=dtype, device=device)
    k = torch.randn(B, 1, H, K, dtype=dtype, device=device)
    v = torch.randn(B, 1, HV, V, dtype=dtype, device=device)
    a = torch.randn(B, 1, HV, dtype=dtype, device=device) * 0.1
    b = torch.randn(B, 1, HV, dtype=dtype, device=device)
    A_log = torch.randn(HV, device=device) * 0.1
    dt_bias = torch.randn(HV, device=device) * 0.1
    slots = 2 * B
    storage, pool = _strided_pool(slots, HV, V, K, torch.float32, slot_pad, device, base_pad)
    before = pool.clone()
    read = torch.randperm(slots, device=device)[:B].to(torch.int32)
    scale = K ** -0.5

    out, _ = gated_delta_rule_decode(
        q, k, v, None, A_log, a, dt_bias, b, scale=scale, use_qk_l2norm=True,
        initial_state=pool, initial_state_indices=read,
    )
    torch.xpu.synchronize()

    ref_o, ref_state = decode_delta_rule(
        q.squeeze(1).float().cpu(), k.squeeze(1).float().cpu(), v.squeeze(1).float().cpu(),
        before[read.long()].float().transpose(-2, -1).cpu(),
        A_log=A_log.cpu(), a=a.squeeze(1).cpu(), dt_bias=dt_bias.cpu(), b=b.squeeze(1).cpu(),
        scale_factor=scale, use_l2_norm=True,
    )
    _assert_output_matches(out.squeeze(1).float().cpu(), ref_o)
    torch.testing.assert_close(
        pool[read.long()].float().cpu(), ref_state.transpose(-2, -1), atol=5e-3, rtol=5e-3,
    )
    unread = torch.ones(slots, dtype=torch.bool, device=device)
    unread[read.long()] = False
    assert torch.equal(pool[unread], before[unread]), "an unread slot was written"
    _assert_padding_untouched(storage, slots, HV * V * K, slot_pad, base_pad)


@pytest.mark.parametrize("state_dtype", ["float32", "bfloat16"])
def test_decode_split_write_slots_with_a_negative_entry(state_dtype):
    """Pool mode with separate write slots: each sequence's update lands in its
    write slot and its read slot is left as it was; a negative write slot
    discards that sequence's update while its output is still produced."""
    _skip_if_no_xpu()
    torch.manual_seed(9)
    device = torch.device("xpu")
    dtype, sdtype = torch.bfloat16, getattr(torch, state_dtype)
    B, H, HV, K, V = 4, 2, 4, 128, 128
    q = torch.randn(B, 1, H, K, dtype=dtype, device=device)
    k = torch.nn.functional.normalize(torch.randn(B, 1, H, K, device=device), dim=-1).to(dtype)
    v = torch.randn(B, 1, HV, V, dtype=dtype, device=device)
    a = torch.randn(B, 1, HV, dtype=dtype, device=device) * 0.1
    b = torch.randn(B, 1, HV, dtype=dtype, device=device)
    A_log = torch.randn(HV, device=device) * 0.1
    dt_bias = torch.randn(HV, device=device) * 0.1
    pool = (torch.randn(2 * B, HV, V, K, device=device) * 0.5).to(sdtype)
    before = pool.clone()
    read = torch.arange(B, dtype=torch.int32, device=device)
    write = torch.tensor([4, 5, -1, 7], dtype=torch.int32, device=device)

    out, _ = gated_delta_rule_decode(
        q, k, v, None, A_log, a, dt_bias, b, use_qk_l2norm=True,
        initial_state=pool, initial_state_indices=read, output_state_indices=write,
    )
    torch.xpu.synchronize()
    ref_o, ref_state = decode_delta_rule(
        q.squeeze(1).float().cpu(), k.squeeze(1).float().cpu(), v.squeeze(1).float().cpu(),
        before[:B].float().transpose(-2, -1).cpu(),
        A_log=A_log.cpu(), a=a.squeeze(1).cpu(), dt_bias=dt_bias.cpu(), b=b.squeeze(1).cpu(),
        scale_factor=K ** -0.5, use_l2_norm=True,
    )
    state_tol = 5e-3 if sdtype is torch.float32 else 2e-2
    _assert_output_matches(out.squeeze(1).float().cpu(), ref_o)
    for seq, slot in enumerate(write.tolist()):
        if slot >= 0:
            torch.testing.assert_close(
                pool[slot].float().cpu(), ref_state[seq].transpose(-2, -1), atol=state_tol, rtol=state_tol,
            )
    # read slots 0-3 and the spare slot 6: the discarded update went nowhere
    kept = [0, 1, 2, 3, 6]
    assert torch.equal(pool[kept], before[kept]), "a read slot or a slot no sequence writes was written"


_SP = SCOPE_PARAMS["test_decode_calling_forms_match_bitwise"]


@pytest.mark.parametrize("state_dtype", _SP["state_dtype"])
@pytest.mark.parametrize("H, HV", _SP["H, HV"])
@pytest.mark.parametrize("batch_size", _SP["batch_size"])
def test_decode_calling_forms_match_bitwise(batch_size, H, HV, state_dtype):
    """Every calling form gives the int32-slot, fp32-gate pool call's output
    and state bit for bit: direct mode, int64 slot tables (read and write,
    with negative entries), and bf16 / fp16 A_log and dt_bias against their
    fp32 upcast."""
    _skip_if_no_xpu()
    torch.manual_seed(13)
    device = torch.device("xpu")
    dtype, sdtype = torch.bfloat16, getattr(torch, state_dtype)
    B, K = batch_size, 128
    q = torch.randn(B, 1, H, K, dtype=dtype, device=device)
    k = torch.randn(B, 1, H, K, dtype=dtype, device=device)
    v = torch.randn(B, 1, HV, K, dtype=dtype, device=device)
    a = torch.randn(B, 1, HV, dtype=dtype, device=device) * 0.1
    b = torch.randn(B, 1, HV, dtype=dtype, device=device)
    A_log = torch.randn(HV, device=device) * 0.1
    dt_bias = torch.randn(HV, device=device) * 0.1
    slots = 2 * B + 1
    pool0 = (torch.randn(slots, HV, K, K, device=device) * 0.1).to(sdtype)
    perm = torch.randperm(slots, device=device)
    read = perm[:B].to(torch.int32)

    def run(states, A=A_log, dt=dt_bias):
        out, _ = gated_delta_rule_decode(
            q, k, v, A_log=A, a=a, dt_bias=dt, b=b, use_qk_l2norm=True, **states)
        return out

    def pool_run(read_slots, write_slots=None, **gates):
        pool = pool0.clone()
        out = run(dict(state=None, initial_state=pool, initial_state_indices=read_slots,
                       output_state_indices=write_slots), **gates)
        torch.xpu.synchronize()
        return out, pool

    def assert_same(got, want, form):
        for name, g, w in zip(("output", "state"), got, want):
            assert torch.equal(g, w), f"{form}: {name} differs from the int32 / fp32 call"

    want = pool_run(read)
    state = pool0[read.long()].clone()
    out = run(dict(state=state))
    assert_same((out, state), (want[0], want[1][read.long()]), "direct mode")
    assert_same(pool_run(read.long()), want, "int64 slots")
    for A, dt in ((A_log.bfloat16(), dt_bias.bfloat16()), (A_log.half(), dt_bias.half()),
                  (A_log, dt_bias.bfloat16())):
        assert_same(pool_run(read, A=A, dt=dt), pool_run(read, A=A.float(), dt=dt.float()),
                    f"A_log {A.dtype}, dt_bias {dt.dtype}")

    # Split write slots, none another sequence's read slot; a negative read
    # slot skips the sequence, a negative write slot discards its update.
    read_neg, write = read.clone(), perm[B:2 * B].to(torch.int32)
    write[0] = -1
    if B > 1:
        read_neg[-1] = -1
    want = pool_run(read_neg, write)
    assert (want[0][read_neg < 0] == 0).all(), "a skipped sequence has a nonzero output"
    for r, w in ((read_neg.long(), write.long()), (read_neg, write.long()), (read_neg.long(), write)):
        assert_same(pool_run(r, w), want, f"read {r.dtype}, write {w.dtype}")


def _precomputed_gates(A_log, a, dt_bias, b):
    """The gates the fused path forms in-kernel, in float32: g = exp(-exp(A_log) *
    softplus(a + dt_bias)) in exp space and beta = sigmoid(b)."""
    g, beta = gdn_gates(a, b, A_log, dt_bias)
    return g.contiguous(), beta.contiguous()


_SP = SCOPE_PARAMS["test_decode_precomputed_gates"]


@pytest.mark.parametrize("use_qk_l2norm", _SP["use_qk_l2norm"])
@pytest.mark.parametrize("state_dtype", _SP["state_dtype"])
@pytest.mark.parametrize("state_mode", _SP["state_mode"])
@pytest.mark.parametrize("head_size", _SP["head_size"])
@pytest.mark.parametrize("H, HV", _SP["H, HV"])
@pytest.mark.parametrize("batch_size", _SP["batch_size"])
def test_decode_precomputed_gates(batch_size, H, HV, head_size, state_mode, state_dtype,
                                  use_qk_l2norm):
    """use_fused_gdn_gating=False: a and b carry the float32 g (exp space) and
    beta, A_log and dt_bias are None, and the kernel runs the recurrence alone.
    Output and final state match the reference, which forms the same gates from
    the raw projections. B 33 at Hv 32 below head_size 128 runs the plain path's
    8-row tile, whose rows are summed together."""
    _skip_if_no_xpu()
    torch.manual_seed(11)
    device = torch.device("xpu")
    dtype, sdtype = torch.bfloat16, getattr(torch, state_dtype)
    K, V = head_size, 128
    q = torch.randn(batch_size, 1, H, K, dtype=dtype, device=device)
    k = torch.randn(batch_size, 1, H, K, dtype=dtype, device=device)
    if not use_qk_l2norm:                   # the caller normalizes q/k
        q = torch.nn.functional.normalize(q.float(), dim=-1).to(dtype)
        k = torch.nn.functional.normalize(k.float(), dim=-1).to(dtype)
    v = torch.randn(batch_size, 1, HV, V, dtype=dtype, device=device)
    a = torch.randn(batch_size, 1, HV, dtype=dtype, device=device) * 0.1
    b = torch.randn(batch_size, 1, HV, dtype=dtype, device=device)
    A_log = torch.randn(HV, device=device) * 0.1
    dt_bias = torch.randn(HV, device=device) * 0.1
    g, beta = _precomputed_gates(A_log, a, dt_bias, b)
    state0 = (torch.randn(batch_size, HV, V, K, device=device) * 0.1).to(sdtype)

    def run(**gates):
        if state_mode == "direct":
            st = state0.clone()
            out, _ = gated_delta_rule_decode(q, k, v, st, use_qk_l2norm=use_qk_l2norm, **gates)
            return out, st
        pool = torch.zeros(2 * batch_size, HV, V, K, dtype=sdtype, device=device)
        idx = torch.arange(batch_size, dtype=torch.int32, device=device) * 2 + 1
        pool[idx.long()] = state0
        out, _ = gated_delta_rule_decode(
            q, k, v, None, use_qk_l2norm=use_qk_l2norm, initial_state=pool,
            initial_state_indices=idx, **gates)
        return out, pool[idx.long()]

    unfused = dict(A_log=None, a=g, dt_bias=None, b=beta, use_fused_gdn_gating=False)
    if not _C.is_xe3p():
        with pytest.raises(RuntimeError, match="run on Xe3p only"):
            run(**unfused)
        return
    out, state = run(**unfused)
    torch.xpu.synchronize()
    ref_o, ref_state = decode_delta_rule(
        q.squeeze(1).float().cpu(), k.squeeze(1).float().cpu(), v.squeeze(1).float().cpu(),
        state0.float().transpose(-2, -1).cpu(),
        A_log=A_log.cpu(), a=a.squeeze(1).cpu(), dt_bias=dt_bias.cpu(), b=b.squeeze(1).cpu(),
        scale_factor=K ** -0.5, use_l2_norm=use_qk_l2norm,
    )
    state_tol = 5e-3 if sdtype is torch.float32 else 2e-2
    _assert_output_matches(out.squeeze(1).float().cpu(), ref_o)
    torch.testing.assert_close(state.float().cpu(), ref_state.transpose(-2, -1),
                               atol=state_tol, rtol=state_tol)
    # The fused path on the same raw projections gives the same result.
    fused_out, fused_state = run(A_log=A_log, a=a, dt_bias=dt_bias, b=b)
    torch.testing.assert_close(out, fused_out, atol=5e-3, rtol=5e-3)
    torch.testing.assert_close(state.float(), fused_state.float(), atol=state_tol, rtol=state_tol)


def test_decode_gate_arguments_are_checked():
    """Fused gating needs A_log and dt_bias and raw a/b in q's dtype; precomputed
    gates need float32 a/b and no A_log or dt_bias."""
    _skip_if_no_xpu()
    device = torch.device("xpu")
    B, H, HV, K = 2, 2, 4, 128
    q = torch.randn(B, 1, H, K, dtype=torch.bfloat16, device=device)
    v = torch.randn(B, 1, HV, K, dtype=torch.bfloat16, device=device)
    raw = torch.randn(B, 1, HV, dtype=torch.bfloat16, device=device)
    g = torch.rand(B, 1, HV, device=device)
    A_log = torch.zeros(HV, device=device)
    state = torch.zeros(B, HV, K, K, device=device)
    with pytest.raises(ValueError, match="A_log and dt_bias must be None"):
        gated_delta_rule_decode(q, q, v, state, A_log, g, A_log, g, use_fused_gdn_gating=False)
    with pytest.raises(TypeError, match="must be float32"):
        gated_delta_rule_decode(q, q, v, state, None, raw, None, raw, use_fused_gdn_gating=False)
    with pytest.raises(ValueError, match="A_log and dt_bias are required"):
        gated_delta_rule_decode(q, q, v, state, None, raw, None, raw)
    with pytest.raises(TypeError, match="use_fused_gdn_gating=False for those"):
        gated_delta_rule_decode(q, q, v, state, A_log, g, A_log, g)

_BF16_ROUNDS_ONCE_CASES = [
    (1, 32, 0, False),    # 32 heads: the four-row tile, L2 write-back stores
    (4, 32, 0, False),    # 128 heads: the eight-row tile, L2 write-back stores
    (16, 32, 0, False),   # 512 heads: L2 write-back stores past the fp32 state's 256 heads
    (40, 32, 0, False),   # 1280 heads, 64 B aligned slots: L2-uncached stores
    (40, 32, 8, False),   # 1280 heads, 16 B aligned slots: write-back, so no store writes half a line
    (100, 32, 0, False),  # 3200 heads, 64 B aligned slots: the lookahead prefetch, L2-uncached stores
    (100, 32, 0, True),   # the same with a padded sequence, whose slot the lookahead must skip
    (100, 32, 8, False),  # 3200 heads, 16 B aligned slots: the lookahead's write-back stores, no prefetch
    (16, 32, 3, False),   # unaligned slots: 2-byte accesses
]
if get_test_scope() == "ci":
    _BF16_ROUNDS_ONCE_CASES = _BF16_ROUNDS_ONCE_CASES[:1]    # one CI process per case


@pytest.mark.parametrize("batch_size, num_v_heads, slot_pad, padded", _BF16_ROUNDS_ONCE_CASES)
def test_decode_bf16_state_rounds_once(batch_size, num_v_heads, slot_pad, padded):
    """A bf16 pool is read into fp32 registers and rounded once per store, on every
    message path of the K=128 kernel: the output equals the run from the same
    values held as fp32, and each written slot is that run's state rounded to
    bf16. A padded sequence (negative index) gives a zero output. Unread slots
    and the padding stay untouched."""
    _skip_if_no_xpu()
    torch.manual_seed(5)
    device = torch.device("xpu")
    dtype = torch.bfloat16
    B, H, HV, K = batch_size, 16, num_v_heads, 128
    q = torch.randn(B, 1, H, K, dtype=dtype, device=device)
    k = torch.randn(B, 1, H, K, dtype=dtype, device=device)
    v = torch.randn(B, 1, HV, K, dtype=dtype, device=device)
    a = torch.randn(B, 1, HV, dtype=dtype, device=device) * 0.1
    b = torch.randn(B, 1, HV, dtype=dtype, device=device)
    A_log = torch.randn(HV, device=device) * 0.1
    dt_bias = torch.randn(HV, device=device) * 0.1
    slots = 2 * B
    read = torch.randperm(slots, device=device)[:B].to(torch.int32)
    if padded:
        # Mid-batch, so earlier work-groups' lookahead reaches it; the slot it held stays unread.
        read[B // 2] = -1
    live = read[read >= 0].long()

    def run(sdtype, values, pad):
        storage, pool = _strided_pool(slots, HV, K, K, sdtype, pad, device)
        pool.copy_(values)
        out, _ = gated_delta_rule_decode(
            q, k, v, None, A_log, a, dt_bias, b, use_qk_l2norm=True,
            initial_state=pool, initial_state_indices=read,
        )
        torch.xpu.synchronize()
        return storage, pool, out.float()

    initial = (torch.randn(slots, HV, K, K, device=device) * 0.5).to(torch.bfloat16)
    storage, pool, out_bf16 = run(torch.bfloat16, initial, slot_pad)
    # The float32 run on an unpadded pool, from the same values: only the bf16 layout is under test.
    _, pool_fp32, out_fp32 = run(torch.float32, initial.float(), 0)
    one_step = dict(rtol=2 ** -7, atol=1e-6)    # one bf16 rounding step
    torch.testing.assert_close(out_bf16, out_fp32, **one_step)
    if padded:
        assert not out_bf16[B // 2].any(), "a padded sequence's output is not zero"
    torch.testing.assert_close(pool[live].float(), pool_fp32[live].to(dtype).float(), **one_step)
    unread = torch.ones(slots, dtype=torch.bool, device=device)
    unread[live] = False
    assert torch.equal(pool[unread], initial[unread]), "an unread slot was written"
    _assert_padding_untouched(storage, slots, HV * K * K, slot_pad)


# B at Hv 32. bf16 state: 32, 64 and 128 heads (the three bf16 tiles), 512, 1280 and 3200 (the
# lookahead). fp32 state: 32 and 256 heads (one-message loads), 512 (2-byte loads only).
_QKV_OFFSET_CASES = [("bfloat16", b) for b in (1, 2, 4, 16, 40, 100)]
_QKV_OFFSET_CASES += [("float32", b) for b in (1, 8, 16)]
if get_test_scope() == "ci":
    _QKV_OFFSET_CASES = [("bfloat16", 16), ("float32", 8)]


@pytest.mark.parametrize("state_dtype, batch_size", _QKV_OFFSET_CASES)
def test_decode_qkv_offsets_match(state_dtype, batch_size):
    """The K-128 decode over a bf16 state, or an fp32 one of up to 256 heads, loads
    q, k and v in one message each from aligned bases and two bytes at a time
    otherwise. The same values from aligned tensors and from offset ones (all three,
    q and k, or v alone) give the same output and state bit for bit, and on CRI the
    kernel name shows which loads ran. The pool starts 32 B into its storage
    (slice aligned, off 64 B lines), so GdnDecodeSlmRmwKernel takes none of
    these calls."""
    _skip_if_no_xpu()
    torch.manual_seed(31)
    device = torch.device("xpu")
    dtype = torch.bfloat16
    B, H, HV, K = batch_size, 16, 32, 128
    q = torch.randn(B, 1, H, K, dtype=dtype, device=device)
    k = torch.randn(B, 1, H, K, dtype=dtype, device=device)
    v = torch.randn(B, 1, HV, K, dtype=dtype, device=device)
    a = torch.randn(B, 1, HV, dtype=dtype, device=device) * 0.1
    b = torch.randn(B, 1, HV, dtype=dtype, device=device)
    A_log = torch.randn(HV, device=device) * 0.1
    dt_bias = torch.randn(HV, device=device) * 0.1
    slots = 2 * B
    initial = (torch.randn(slots, HV, K, K, device=device) * 0.5).to(getattr(torch, state_dtype))
    read = torch.randperm(slots, device=device)[:B].to(torch.int32)
    pool_elems = 32 // initial.element_size()

    def at_offset(x, elems):
        # A contiguous copy of x that starts elems elements into its storage.
        storage = torch.empty(elems + x.numel(), dtype=x.dtype, device=x.device)
        view = storage[elems:].view(x.shape)
        view.copy_(x)
        return view

    def run(qk_elems, v_elems):
        pool = at_offset(initial, pool_elems)

        def call():
            out, _ = gated_delta_rule_decode(
                at_offset(q, qk_elems), at_offset(k, qk_elems), at_offset(v, v_elems), None, A_log,
                a, dt_bias, b, use_qk_l2norm=True, initial_state=pool, initial_state_indices=read,
            )
            return out

        names, out = profiled_kernel_names(call, "RecurrentGdnKernel", "GdnDecodeSlmRmwKernel")
        slm = {n for n in names if "GdnDecodeSlmRmwKernel" in n}
        assert not slm, f"GdnDecodeSlmRmwKernel took a pool off 64 B lines: {sorted(slm)}"
        # The recurrent kernel's last template argument is kAlignedQkv. No names: no check.
        aligned = last_bool_arguments(names) if _C.is_xe3p() else set()
        return out, pool, aligned

    out_vector, pool_vector, aligned = run(0, 0)
    one_message = state_dtype == "bfloat16" or B * HV <= 256
    assert aligned in (set(), {one_message}), f"aligned run: kAlignedQkv {aligned}"
    # q / k at 2 and 8 bytes (slices need 16), v alone at 2 bytes, and v at 8 bytes: whole rows
    # for the 4-row v tiles only, so its loads depend on the tile.
    for qk_elems, v_elems in ((1, 1), (1, 0), (4, 0), (0, 1), (0, 4)):
        out, pool, aligned = run(qk_elems, v_elems)
        where = f"q/k offset {qk_elems}, v offset {v_elems} elements"
        assert torch.equal(out_vector, out), f"{where}: the output differs from the aligned run"
        assert torch.equal(pool_vector, pool), f"{where}: the state differs from the aligned run"
        if v_elems != 4:
            assert aligned in (set(), {False}), f"{where}: took the one-message loads"


# (state dtype, slot padding bytes, B, head_v_dim) at Hv 64. B 17: 1088 heads. The bf16 launches
# below go past the lookahead's 6144 work-groups (head_v_dim / 64 per head), so its bucket ->
# head mapping runs at one, two and three buckets per head; 96 rows (a partial bucket) take the
# plain tile instead.
_LARGE_LAUNCH_CASES = [
    ("float32", 32, 17, 128), ("float32", 64, 17, 128),
    ("bfloat16", 0, 17, 128), ("bfloat16", 16, 17, 128), ("bfloat16", 64, 17, 128),
    ("bfloat16", 64, 97, 64),    # 6208 work-groups: the lookahead, L2-uncached stores
    ("bfloat16", 64, 49, 128),   # 6272
    ("bfloat16", 64, 33, 192),   # 6336
    ("bfloat16", 16, 33, 192),   # 6336, 16 B aligned slots: write-back stores, prefetch where 64 B aligned
    ("bfloat16", 64, 49, 96),    # 6272 with a partial bucket: no lookahead
]


@pytest.mark.parametrize("state_dtype, pad_bytes, batch_size, head_v_dim", _LARGE_LAUNCH_CASES)
def test_decode_large_launch_with_padded_slot_stride_matches_reference(
        state_dtype, pad_bytes, batch_size, head_v_dim):
    """K-128 decode past the L2 write-back head count, with the pool's slot
    stride contiguous or padded, against the reference. Unread slots and the
    padding stay untouched.

    Slice-aligned K-128 slots (32 B fp32, 16 B bf16) take the hinted state
    messages. Launches above the write-back head count (256 heads fp32, 128
    bf16) take the L2-bypass stores only on 64 B aligned slots, since a
    bypass store must write whole 64 B lines. Other fp32 slots take the plain
    path, other bf16 slots the write-back stores. bf16 launches past 6144
    work-groups add the lookahead when head_v_dim is whole 64-row buckets."""
    _skip_if_no_xpu()
    torch.manual_seed(29)
    device = torch.device("xpu")
    dtype, sdtype = torch.bfloat16, getattr(torch, state_dtype)
    B, H, HV, K, V = batch_size, 16, 64, 128, head_v_dim
    q = torch.randn(B, 1, H, K, dtype=dtype, device=device)
    k = torch.randn(B, 1, H, K, dtype=dtype, device=device)
    v = torch.randn(B, 1, HV, V, dtype=dtype, device=device)
    a = torch.randn(B, 1, HV, dtype=dtype, device=device) * 0.1
    b = torch.randn(B, 1, HV, dtype=dtype, device=device)
    A_log = torch.randn(HV, device=device) * 0.1
    dt_bias = torch.randn(HV, device=device) * 0.1
    slots = 2 * B
    slot_pad = pad_bytes // sdtype.itemsize
    storage, pool = _strided_pool(slots, HV, V, K, sdtype, slot_pad, device)
    before = pool.clone()
    read = torch.randperm(slots, device=device)[:B].to(torch.int32)
    scale = K ** -0.5

    out, _ = gated_delta_rule_decode(
        q, k, v, None, A_log, a, dt_bias, b, scale=scale, use_qk_l2norm=True,
        initial_state=pool, initial_state_indices=read,
    )
    torch.xpu.synchronize()

    ref_o, ref_state = decode_delta_rule(
        q.squeeze(1).float().cpu(), k.squeeze(1).float().cpu(), v.squeeze(1).float().cpu(),
        before[read.long()].float().transpose(-2, -1).cpu(),
        A_log=A_log.cpu(), a=a.squeeze(1).cpu(), dt_bias=dt_bias.cpu(), b=b.squeeze(1).cpu(),
        scale_factor=scale, use_l2_norm=True,
    )
    state_tol = 5e-3 if sdtype is torch.float32 else 2e-2
    _assert_output_matches(out.squeeze(1).float().cpu(), ref_o)
    torch.testing.assert_close(
        pool[read.long()].float().cpu(), ref_state.transpose(-2, -1),
        atol=state_tol, rtol=state_tol,
    )
    unread = torch.ones(slots, dtype=torch.bool, device=device)
    unread[read.long()] = False
    assert torch.equal(pool[unread], before[unread]), "an unread slot was written"
    _assert_padding_untouched(storage, slots, HV * V * K, slot_pad)


# bf16 decode tile choice: one wave is gpu_subslice_count * 64 sub-groups of the eight-row
# tile (one per 8 value rows); the four-row tile runs up to half a wave, past one wave up to
# 1.5 waves the sixteen-row tile, the eight-row tile otherwise.
_BF16_DECODE_SUBGROUPS_PER_XE_CORE = 64
_BF16_DECODE_EIGHT_ROW_V_ROWS = 8
_DECODE_TILE_BF16 = (128, 8, 128, 3)
_DECODE_TILE_BF16_ROWS16 = (128, 16, 128, 3)
_BF16_DECODE_ROWS16_GROUP_V_ROWS = 128
_BF16_GQA_NUM_K_HEADS = 16
# bf16 decode on 64 B aligned slots stores the state L2 write-back up to this many heads
# (B * Hv), L2-uncached above. StateMsg values, without and with the lookahead.
_BF16_L2_WRITE_BACK_MAX_HEADS = 128
# kDecodeSlmMinHeadsPerXeCore: GdnDecodeSlmRmwKernel takes a single-token decode with bf16
# q / k / v only from this many total v heads (batch x v heads) per Xe-core.
_DECODE_SLM_MIN_HEADS_PER_XE_CORE = 4
_STATE_MSG_L2_WRITE_BACK = {1, 4}
_STATE_MSG_L2_UNCACHED = {2, 5}

_BF16_GQA_CASES = [
    # (num_v_heads, wave fraction, extra batch): B * Hv just below and past each tile limit,
    # B = floor(fraction * one wave of heads / num_v_heads) + extra.
    (16, 0.5, 0), (16, 0.5, 1),
    (16, 1.0, 0), (16, 1.0, 1),
    (16, 1.5, 0), (16, 1.5, 1),
    # (num_v_heads, None, batch): GQA 3, and either side of the bf16 L2 write-back store limit
    # (128 heads: B 2 and 3).
    (48, None, 1), (48, None, 2), (48, None, 3), (48, None, 4),
]
if get_test_scope() == "ci":
    _BF16_GQA_CASES = [
        (16, 0.5, 0), (16, 1.0, 0), (16, 1.5, 0), (48, None, 2), (48, None, 3),
    ]
# (num_v_heads, wave fraction, extra batch, V): a thin second wave at a head_v_dim that fills
# only part of a sixteen-row work-group (4 and 6 of 8 sub-groups) keeps the other kernels.
_BF16_GQA_CASES = [c + (128,) for c in _BF16_GQA_CASES] + [(16, 1.5, 0, 64), (16, 1.5, 0, 96)]


def _bf16_decode_wave_subgroups():
    """Sub-groups of one wave of the eight-row bf16 decode tile on this device."""
    xe_cores = torch.xpu.get_device_properties().gpu_subslice_count
    return xe_cores * _BF16_DECODE_SUBGROUPS_PER_XE_CORE


def _expected_bf16_decode_tile(heads, value_size):
    """The tile of a single-token decode over an aligned bf16 pool at K = 128, when
    GdnDecodeSlmRmwKernel does not take it. The sixteen-row tile runs ahead of that kernel."""
    wave = _bf16_decode_wave_subgroups()
    subgroups = heads * -(-value_size // _BF16_DECODE_EIGHT_ROW_V_ROWS)
    thin = subgroups > wave and 2 * subgroups <= 3 * wave
    if thin and value_size % _BF16_DECODE_ROWS16_GROUP_V_ROWS == 0:
        return _DECODE_TILE_BF16_ROWS16
    if thin or 2 * subgroups <= wave:
        return DECODE_TILE_SMALL
    return _DECODE_TILE_BF16


def _decode_kernel_tiles(fn):
    """The DecodeTile arguments and the StateMsg values of every recurrent kernel ``fn``
    launches, from the profiler's kernel names (None, None when it records none), and
    ``fn``'s result. A launch of GdnDecodeSlmRmwKernel alone gives ("slm", None)."""
    names, result = profiled_kernel_names(fn, "RecurrentGdnKernel", "GdnDecodeSlmRmwKernel")
    if not names:
        return None, None, result
    slm = {n for n in names if "GdnDecodeSlmRmwKernel" in n}
    if slm:
        assert slm == names, f"both decode kernels ran: {sorted(names)}"
        return "slm", None, result
    tiles = tiles_in(names, "DecodeTile")
    assert tiles, f"no tile in the kernel names {sorted(names)}"
    msgs = {int(m) for n in names for m in re.findall(r"StateMsg\)(\d+)", n)}
    return tiles, msgs, result


def _decode_slm_floor():
    """The head floor (batch x v heads) from which GdnDecodeSlmRmwKernel takes a
    single-token bf16 decode on 64 B lines."""
    return _DECODE_SLM_MIN_HEADS_PER_XE_CORE * torch.xpu.get_device_properties().gpu_subslice_count


@pytest.mark.parametrize("layout", ["aligned", "misaligned_qkv", "pool_off_64b"])
@pytest.mark.parametrize("num_v_heads, wave_fraction, batch, value_size", _BF16_GQA_CASES)
def test_decode_bf16_state_gqa_matches_reference(
    num_v_heads, wave_fraction, batch, value_size, layout
):
    """K=128 decode over a bf16 pool with 16 key heads (GQA 1, 3), against the
    reference, at head counts on both sides of each tile and store limit of this
    device. q, k and v are 16 B aligned, or each starts one element into its
    storage (2 B aligned); the pool is on 64 B lines, or starts 16 B into its
    storage. A thin second wave at V a multiple of 128 runs the sixteen-row tile;
    other aligned calls from the head floor run GdnDecodeSlmRmwKernel; the rest
    take the tile the wave rule names and the state stores the head count names
    (write-back off 64 B lines). Unread slots stay untouched."""
    _skip_if_no_xpu()
    if not _C.is_xe3p():
        pytest.skip("the bf16 decode tiles run on Xe3P (CRI) only")
    torch.manual_seed(31)
    device = torch.device("xpu")
    dtype = torch.bfloat16
    K, V = 128, value_size
    H, HV = _BF16_GQA_NUM_K_HEADS, num_v_heads
    if wave_fraction is None:
        B = batch
    else:
        wave_heads = _bf16_decode_wave_subgroups() // -(-V // _BF16_DECODE_EIGHT_ROW_V_ROWS)
        B = max(1, int(wave_fraction * wave_heads) // HV) + batch
    offset = 1 if layout == "misaligned_qkv" else 0

    def activation(*shape):
        n = math.prod(shape)
        return torch.randn(n + offset, dtype=dtype, device=device)[offset:].view(*shape)

    q, k, v = activation(B, 1, H, K), activation(B, 1, H, K), activation(B, 1, HV, V)
    assert (q.data_ptr() % 16 != 0) == (layout == "misaligned_qkv")
    a = torch.randn(B, 1, HV, dtype=dtype, device=device) * 0.1
    b = torch.randn(B, 1, HV, dtype=dtype, device=device)
    A_log = torch.randn(HV, device=device) * 0.1
    dt_bias = torch.randn(HV, device=device) * 0.1
    slots = 2 * B
    base_pad = 8 if layout == "pool_off_64b" else 0
    _, pool = _strided_pool(slots, HV, V, K, torch.bfloat16, 0, device, base_pad=base_pad)
    before = pool.clone()
    read = torch.randperm(slots, device=device)[:B].to(torch.int32)
    scale = K ** -0.5

    tiles, msgs, (out, _) = _decode_kernel_tiles(lambda: gated_delta_rule_decode(
        q, k, v, None, A_log, a, dt_bias, b, scale=scale, use_qk_l2norm=True,
        initial_state=pool, initial_state_indices=read,
    ))
    # A build whose profiler records no XPU kernel names checks the results only.
    if tiles is not None:
        slm = (layout == "aligned" and B * HV >= _decode_slm_floor()
               and _expected_bf16_decode_tile(B * HV, V) != _DECODE_TILE_BF16_ROWS16)
        assert (tiles == "slm") == slm, f"B * Hv {B * HV}: GdnDecodeSlmRmwKernel {tiles == 'slm'}"
    if tiles not in (None, "slm"):
        assert tiles == {_expected_bf16_decode_tile(B * HV, V)}, f"B * Hv {B * HV}: tiles {tiles}"
        stores = (_STATE_MSG_L2_WRITE_BACK
                  if B * HV <= _BF16_L2_WRITE_BACK_MAX_HEADS or layout == "pool_off_64b"
                  else _STATE_MSG_L2_UNCACHED)
        assert msgs and msgs <= stores, f"B * Hv {B * HV}: StateMsg {msgs}"

    ref_o, ref_state = decode_delta_rule(
        q.squeeze(1).float().cpu(), k.squeeze(1).float().cpu(), v.squeeze(1).float().cpu(),
        before[read.long()].float().transpose(-2, -1).cpu(),
        A_log=A_log.cpu(), a=a.squeeze(1).cpu(), dt_bias=dt_bias.cpu(), b=b.squeeze(1).cpu(),
        scale_factor=scale, use_l2_norm=True,
    )
    _assert_output_matches(out.squeeze(1).float().cpu(), ref_o)
    torch.testing.assert_close(
        pool[read.long()].float().cpu(), ref_state.transpose(-2, -1), atol=2e-2, rtol=2e-2,
    )
    unread = torch.ones(slots, dtype=torch.bool, device=device)
    unread[read.long()] = False
    assert torch.equal(pool[unread], before[unread]), "an unread slot was written"


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("side", ["below", "at"])
def test_decode_slm_rmw_takes_calls_from_its_head_floor(side, state_dtype):
    """K = V = 128 decode with Hk 2 / Hv 8: one batch below the head floor runs
    RecurrentGdnKernel, the batch at the floor runs GdnDecodeSlmRmwKernel; both
    match the reference and leave unread slots untouched."""
    _skip_if_no_xpu()
    if not _C.is_xe3p():
        pytest.skip("GdnDecodeSlmRmwKernel runs on Xe3P (CRI) only")
    torch.manual_seed(7)
    device = torch.device("xpu")
    dtype = torch.bfloat16
    K, H, HV = 128, 2, 8
    floor = _decode_slm_floor()
    B = -(-floor // HV) - (1 if side == "below" else 0)
    q = torch.randn(B, 1, H, K, dtype=dtype, device=device)
    k = torch.randn(B, 1, H, K, dtype=dtype, device=device)
    v = torch.randn(B, 1, HV, K, dtype=dtype, device=device)
    a = torch.randn(B, 1, HV, dtype=dtype, device=device) * 0.1
    b = torch.randn(B, 1, HV, dtype=dtype, device=device)
    A_log = torch.randn(HV, device=device) * 0.1
    dt_bias = torch.randn(HV, device=device) * 0.1
    slots = 2 * B
    _, pool = _strided_pool(slots, HV, K, K, state_dtype, 0, device)
    before = pool.clone()
    read = torch.randperm(slots, device=device)[:B].to(torch.int32)
    scale = K ** -0.5

    names, (out, _) = profiled_kernel_names(lambda: gated_delta_rule_decode(
        q, k, v, None, A_log, a, dt_bias, b, scale=scale, use_qk_l2norm=True,
        initial_state=pool, initial_state_indices=read,
    ), "RecurrentGdnKernel", "GdnDecodeSlmRmwKernel")
    # The route is the point of this test: fail when the profiler records no decode kernel.
    assert names, f"B * Hv {B * HV} (floor {floor}): the profiler records no decode kernel"
    took_slm = any("GdnDecodeSlmRmwKernel" in n for n in names)
    assert took_slm == (side == "at"), f"B * Hv {B * HV} (floor {floor}): {sorted(names)}"

    ref_o, ref_state = decode_delta_rule(
        q.squeeze(1).float().cpu(), k.squeeze(1).float().cpu(), v.squeeze(1).float().cpu(),
        before[read.long()].float().transpose(-2, -1).cpu(),
        A_log=A_log.cpu(), a=a.squeeze(1).cpu(), dt_bias=dt_bias.cpu(), b=b.squeeze(1).cpu(),
        scale_factor=scale, use_l2_norm=True,
    )
    _assert_output_matches(out.squeeze(1).float().cpu(), ref_o)
    torch.testing.assert_close(
        pool[read.long()].float().cpu(), ref_state.transpose(-2, -1), atol=2e-2, rtol=2e-2,
    )
    unread = torch.ones(slots, dtype=torch.bool, device=device)
    unread[read.long()] = False
    assert torch.equal(pool[unread], before[unread]), "an unread slot was written"


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_decode_slm_rmw_qkv_offsets_match(state_dtype):
    """GdnDecodeSlmRmwKernel takes q and k from 16 B and v from 4 B alignment. At the head
    floor, on a pool on 64 B lines, the same values from aligned q / k / v and from offset
    ones (q and k at 16 B, v at 4, 8 and 16 B) run that kernel and give the same output and
    state bit for bit."""
    _skip_if_no_xpu()
    if not _C.is_xe3p():
        pytest.skip("GdnDecodeSlmRmwKernel runs on Xe3P (CRI) only")
    torch.manual_seed(37)
    device = torch.device("xpu")
    dtype = torch.bfloat16
    K, H, HV = 128, 2, 8
    B = -(-_decode_slm_floor() // HV)
    q = torch.randn(B, 1, H, K, dtype=dtype, device=device)
    k = torch.randn(B, 1, H, K, dtype=dtype, device=device)
    v = torch.randn(B, 1, HV, K, dtype=dtype, device=device)
    a = torch.randn(B, 1, HV, dtype=dtype, device=device) * 0.1
    b = torch.randn(B, 1, HV, dtype=dtype, device=device)
    A_log = torch.randn(HV, device=device) * 0.1
    dt_bias = torch.randn(HV, device=device) * 0.1
    slots = 2 * B
    _, initial = _strided_pool(slots, HV, K, K, state_dtype, 0, device)
    read = torch.randperm(slots, device=device)[:B].to(torch.int32)

    def at_offset(x, elems):
        # A contiguous copy of x that starts elems elements past a 64 B line.
        storage = torch.empty(x.numel() + elems + 64, dtype=x.dtype, device=x.device)
        start = (-storage.data_ptr() % 64) // x.element_size() + elems
        view = storage[start:start + x.numel()].view(x.shape)
        view.copy_(x)
        return view

    def run(qk_elems, v_elems):
        pool = initial.clone()
        assert pool.data_ptr() % 64 == 0

        def call():
            out, _ = gated_delta_rule_decode(
                at_offset(q, qk_elems), at_offset(k, qk_elems), at_offset(v, v_elems), None, A_log,
                a, dt_bias, b, use_qk_l2norm=True, initial_state=pool, initial_state_indices=read,
            )
            return out

        names, out = profiled_kernel_names(call, "RecurrentGdnKernel", "GdnDecodeSlmRmwKernel")
        where = f"q/k offset {qk_elems}, v offset {v_elems} elements"
        # The bit-exact checks below cover GdnDecodeSlmRmwKernel only if it ran.
        assert names, f"{where}: the profiler records no decode kernel"
        assert all("GdnDecodeSlmRmwKernel" in n for n in names), f"{where}: {sorted(names)}"
        return out, pool

    out_aligned, pool_aligned = run(0, 0)
    for qk_elems, v_elems in ((8, 0), (0, 2), (0, 4), (0, 8), (8, 2)):
        out, pool = run(qk_elems, v_elems)
        where = f"q/k offset {qk_elems}, v offset {v_elems} elements"
        assert torch.equal(out_aligned, out), f"{where}: the output differs from the aligned run"
        assert torch.equal(pool_aligned, pool), f"{where}: the state differs from the aligned run"


if get_test_scope() == "ci":
    del test_decode_gate_arguments_are_checked
    del test_decode_layout_grid_matches_reference
    del test_decode_pool_off_64b_lines_matches_reference
    del test_decode_large_launch_with_padded_slot_stride_matches_reference
    del test_decode_split_write_slots_with_a_negative_entry
    del test_decode_kernel_pretranspose_pool
    del test_decode_kernel_pretranspose_pool_negative_indices
    del test_decode_kernel_pretranspose_pool_all_padding
    del test_decode_kernel_bf16_padding_indices
    del test_output_state_indices
    del test_output_state_indices_same_as_input
