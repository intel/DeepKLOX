# Copyright (c) 2023 by FlashInfer team.
# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
# Adapted from FlashInfer tests/gdn/test_decode_delta_rule.py (https://github.com/flashinfer-ai/flashinfer);
# modified by Intel to run on XPU. See third-party-programs.txt.
#
# Tests for GDN MTP APIs on XPU:
#   - gated_delta_rule_mtp (multi-token processing)

from __future__ import annotations

import contextlib
import math
import os
import re

import torch
import pytest

from .kernel_tiles import (
    DECODE_TILE_SMALL,
    mtp_chunk_line_stores,
    mtp_chunk_shapes,
    profiled_kernel_names,
    tiles_in,
)
from .reference_delta_rule import gdn_gates, verify_delta_rule, verify_delta_rule_varlen
from ..utils import get_scope_params, get_test_scope
from deepklox.gdn_interface import (
    chunk_gated_delta_rule, gated_delta_rule_decode, gated_delta_rule_mtp,
)
from deepklox import _C

# Skip, rather than fail, in a deepklox build without the gdn kernel group.
pytestmark = pytest.mark.skipif(
    not hasattr(_C, "gated_delta_rule_mtp"),
    reason="gated_delta_rule_mtp needs a deepklox build with the gdn kernel group",
)


# Slot padding (fp32 elements) that leaves the slots 32 B but not 64 B aligned.
_MTP_ROW_MAJOR_OFF_SLOT_PAD = 8


# ============================================================================
# Test scope parameters
#
# ``full`` scope runs the complete case matrix below. ``ci`` scope is a minimal
# smoke subset (one runnable case per test). Select the scope with the
# DEEPKLOX_KERNEL_TEST_SCOPE=ci|full environment variable.
# ============================================================================

FULL_SCOPE_PARAMS = {
    "test_mtp_bf16_chunk_form_row_blocks_tile_boundary": {
        "batch_size": [7, 8],
        "num_tokens": [4, 5, 7, 8],
        "gates": ["fused", "precomputed"],
    },
    "test_mtp_varlen_matches_rectangular": {
        "dtype": [torch.bfloat16, torch.float16],
        "use_qk_l2norm": [True, False],
    },
    "test_verify_kernel_mtp": {
        "cache_intermediate_states": [True, False],
        "beta": [True],
        "alpha": [True],
        "scale": [1.0],
        "seq_len": [2, 4, 8],
        # 128 is served by the Xe3p specialized kernel. 256 is not
        # (xe_3/gdn_decode_xe3.cpp only covers head_k_dim in {32, 64, 128}):
        # Xe3p rejects it.
        "head_size": [128, 256],
        "num_q_heads, num_k_heads, num_v_heads": [(16, 16, 32)],
        "batch_size": [1, 2, 4, 8, 16],
        "dtype": ["bfloat16"],
    },
    "test_mtp_fp32_state_with_cache_and_state_update": {
        "seq_len": [2, 3, 4, 5, 6, 7, 8],
        "batch_size": [1, 2, 4, 8, 16, 32, 64, 128, 256, 512],
        "dtype": ["bfloat16"],
    },
    "test_mtp_bf16_chunk_form_many_v_heads_matches_reference": {
        "B, H, HV, num_tokens": [
            (*shape, num_tokens)
            for shape in [
                (1, 16, 128),
                (2, 16, 128),
                (7, 16, 128),
                (8, 16, 128),
                (13, 16, 128),
                (16, 16, 128),
                (2, 8, 64),
                (3, 8, 64),
                (4, 8, 64),
                (13, 8, 64),
                (63, 8, 64),
                (64, 8, 64),
                (67, 8, 64),
                (4, 16, 48),
            ]
            for num_tokens in (3, 4)
        ]
        + [(3, 8, 64, 2), (64, 8, 64, 2), (8, 16, 128, 8)],
    },
    "test_mtp_bf16_chunk_form_graph_replay": {"batch_size": [3, 67]},
    "test_mtp_chunk_f32_dpas_matches_reference": {
        "gates": ["fused", "precomputed"],
        "state_scale": [0.5, 20.0],
        "batch_size, num_tokens, slot_pad": [
            (4, 7, 0), (5, 7, 0), (6, 7, 0), (4, 6, 0), (4, 7, _MTP_ROW_MAJOR_OFF_SLOT_PAD),
        ],
    },
}

CI_SCOPE_PARAMS = {
    # One case on the two-row-block chunk-form tile (192 heads, 8 tokens).
    "test_mtp_bf16_chunk_form_row_blocks_tile_boundary": {
        "batch_size": [8],
        "num_tokens": [8],
        "gates": ["fused"],
    },
    "test_mtp_varlen_matches_rectangular": {
        "dtype": [torch.bfloat16],
        "use_qk_l2norm": [True],
    },
    "test_verify_kernel_mtp": {
        "cache_intermediate_states": [True],
        "seq_len": [2],
        "head_size": [128],
        "batch_size": [1],
    },
    "test_mtp_fp32_state_with_cache_and_state_update": {
        "seq_len": [2],
        "batch_size": [1],
    },
    "test_mtp_bf16_chunk_form_many_v_heads_matches_reference": {
        "B, H, HV, num_tokens": [(3, 8, 64, 4), (67, 8, 64, 4)],
    },
    "test_mtp_bf16_chunk_form_graph_replay": {"batch_size": [67]},
    # One launch on the fp32 DPAS chunk form (96 heads, 7 tokens).
    "test_mtp_chunk_f32_dpas_matches_reference": {
        "gates": ["fused"],
        "state_scale": [0.5],
        "batch_size, num_tokens, slot_pad": [(4, 7, 0)],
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


def _assert_close_large_tensor(
    actual: torch.Tensor,
    expected: torch.Tensor,
    atol: float,
    rtol: float,
    msg: str,
    timestep_dim: int | None = None,
):
    """Manual assert_close for large tensors that avoids RuntimeError in error formatting.

    torch.testing.assert_close crashes with RuntimeError when trying to format
    error messages for tensors with >1B elements. This function computes the
    comparison manually and reports per-timestep error diagnostics on failure.
    """

    def _diff_and_violations(a: torch.Tensor, e: torch.Tensor):
        # Same test as before, |a - e| > atol + rtol * |e|, in fewer full passes:
        # each operand is converted once and the temporaries are updated in place.
        e = e.float()
        diff = (a.float() - e).abs_()
        # Written as not (diff <= tol) so a NaN counts as a violation.
        return diff, diff.le(e.abs().mul_(rtol).add_(atol)).logical_not_()

    if timestep_dim is not None and actual.ndim > timestep_dim:
        T = actual.shape[timestep_dim]
        # Passing is the common case, so only the violation test runs per
        # timestep; the per-timestep statistics are computed on failure only.
        # Slicing by timestep still bounds the temporaries for >1B elements.
        # Each timestep's temporaries are released before the next one (or the
        # diagnostics) allocates, so the peak stays at one timestep's worth.
        failed = False
        for t in range(T):
            diff_t, violations_t = _diff_and_violations(
                actual.select(timestep_dim, t), expected.select(timestep_dim, t)
            )
            failed = bool(violations_t.any())
            del diff_t, violations_t
            if failed:
                break
        if not failed:
            return

        lines = [msg]
        for t in range(T):
            diff_t, violations_t = _diff_and_violations(
                actual.select(timestep_dim, t), expected.select(timestep_dim, t)
            )
            t_count = violations_t.sum().item()
            t_total = violations_t.numel()
            lines.append(
                f"  t={t}: max_abs={diff_t.max().item():.6f}, "
                f"mean={diff_t.mean().item():.6f}, "
                f"violations={t_count}/{t_total} ({100 * t_count / t_total:.4f}%)"
            )
            del diff_t, violations_t
        lines.append(f"  Tolerances: atol={atol}, rtol={rtol}")
        raise AssertionError("\n".join(lines))
    else:
        diff, violations = _diff_and_violations(actual, expected)
        if not violations.any():
            return
        num_violations = violations.sum().item()
        total = violations.numel()
        raise AssertionError(
            f"{msg}\n"
            f"  Max abs error: {diff.max().item():.6f}, "
            f"Violations: {num_violations}/{total} ({100 * num_violations / total:.4f}%), "
            f"Tolerances: atol={atol}, rtol={rtol}"
        )


# ============================================================================
# Test MTP (Multiple Token Processing) kernel
# ============================================================================


def _test_verify_kernel_mtp(
    dtype: str,
    batch_size: int,
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    head_size: int,
    seq_len: int,  # T > 1 for MTP
    scale: float,
    alpha: bool,
    beta: bool,
    cache_intermediate_states: bool = True,
    disable_state_update: bool = True,
    seed: int = 0,
):
    """Test gated_delta_rule_mtp API against reference."""
    _skip_if_no_xpu()

    torch.manual_seed(seed)

    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16}
    torch_dtype = dtype_map[dtype]

    B = batch_size
    T = seq_len
    H = num_q_heads
    HV = num_v_heads
    K = head_size
    V = head_size

    device = torch.device("xpu")

    q = torch.randn(B, T, H, K, dtype=torch_dtype, device=device) * 0.1
    k = torch.randn(B, T, num_k_heads, K, dtype=torch_dtype, device=device) * 0.1
    v = torch.randn(B, T, HV, V, dtype=torch_dtype, device=device) * 0.1

    A_log = (
        torch.randn(HV, dtype=torch.float32, device=device) * 0.1
        if alpha
        else torch.zeros(HV, dtype=torch.float32, device=device)
    )
    dt_bias = (
        torch.randn(HV, dtype=torch.float32, device=device) * 0.1
        if alpha
        else torch.zeros(HV, dtype=torch.float32, device=device)
    )
    a = (
        torch.randn(B, T, HV, dtype=torch_dtype, device=device) * 0.1
        if alpha
        else torch.zeros(B, T, HV, dtype=torch_dtype, device=device)
    )
    b_tensor = (
        torch.randn(B, T, HV, dtype=torch_dtype, device=device) * 0.1
        if beta
        else torch.zeros(B, T, HV, dtype=torch_dtype, device=device)
    )

    pool_size = B
    initial_state = (
        torch.randn(pool_size, HV, V, K, dtype=torch.float32, device=device) * 0.01
    )
    initial_state_indices = torch.arange(B, dtype=torch.int32, device=device)

    if cache_intermediate_states:
        intermediate_states_buffer = torch.zeros(
            pool_size, T, HV, V, K, dtype=torch.float32, device=device
        )
    else:
        intermediate_states_buffer = None

    scale_val = 1.0 / math.sqrt(K) if scale == "auto" else scale

    initial_state_kernel = initial_state.clone()
    initial_state_ref = initial_state.clone()

    # Run kernel
    output_kernel, final_state_kernel = gated_delta_rule_mtp(
        q=q, k=k, v=v,
        initial_state=initial_state_kernel,
        initial_state_indices=initial_state_indices,
        A_log=A_log, a=a, dt_bias=dt_bias, b=b_tensor,
        scale=scale_val,
        output=None,
        intermediate_states_buffer=intermediate_states_buffer,
        disable_state_update=disable_state_update,
        use_qk_l2norm=True,
    )

    # Run reference (expects K-major state: [B, HV, K, V])
    input_state_ref = initial_state_ref.transpose(-2, -1).contiguous()

    output_ref, final_state_ref, intermediate_states_ref = verify_delta_rule(
        q=q.cpu(), k=k.cpu(), v=v.cpu(),
        state=input_state_ref.cpu(),
        A_log=A_log.cpu(), a=a.cpu(),
        dt_bias=dt_bias.cpu(), b=b_tensor.cpu(),
        scale_factor=scale_val,
        softplus_beta=1.0,
        softplus_threshold=20.0,
        use_l2_norm=True,
        cache_intermediate_states=cache_intermediate_states,
    )

    if dtype == "bfloat16":
        atol_o = 1e-2
        rtol_o = 1e-2
        atol_s = 1e-2
        rtol_s = 1e-2
    else:
        atol_o = 1e-3
        rtol_o = 1e-3
        atol_s = 1e-3
        rtol_s = 1e-3

    torch.testing.assert_close(
        output_kernel.float().cpu(),
        output_ref.float(),
        atol=atol_o,
        rtol=rtol_o,
        msg=f"Output mismatch for MTP kernel (B={B}, T={T}, dtype={dtype})",
    )

    if cache_intermediate_states and intermediate_states_buffer is not None:
        # Kernel: [pool_size, T, HV, V, K] -> transpose to [pool_size, T, HV, K, V]
        intermediate_states_kernel = intermediate_states_buffer.transpose(-2, -1)

        # Use manual comparison to avoid RuntimeError from torch.testing.assert_close
        # when formatting error messages for tensors with >1B elements
        _assert_close_large_tensor(
            intermediate_states_kernel.float().cpu(),
            intermediate_states_ref.float(),
            atol=atol_s,
            rtol=rtol_s,
            msg=f"Intermediate states mismatch for MTP kernel (B={B}, T={T}, dtype={dtype})",
            timestep_dim=1,
        )

    if not disable_state_update:
        final_state_ref_transposed = final_state_ref.transpose(-2, -1).contiguous()
        torch.testing.assert_close(
            final_state_kernel.float().cpu(),
            final_state_ref_transposed.float(),
            atol=atol_s,
            rtol=rtol_s,
            msg=f"Final state mismatch (B={B}, T={T}, dtype={dtype})",
        )


def test_mtp_indexed_intermediate_and_final_states():
    _skip_if_no_xpu()
    torch.manual_seed(11)
    device = torch.device("xpu")
    B, T, H, HV, K, V = 2, 3, 2, 4, 32, 32
    dtype = torch.bfloat16
    q = torch.randn(B, T, H, K, dtype=dtype, device=device) * 0.1
    k = torch.randn(B, T, H, K, dtype=dtype, device=device) * 0.1
    v = torch.randn(B, T, HV, V, dtype=dtype, device=device) * 0.1
    a = torch.randn(B, T, HV, dtype=dtype, device=device) * 0.1
    b = torch.randn(B, T, HV, dtype=dtype, device=device) * 0.1
    A_log = torch.randn(HV, dtype=torch.float32, device=device) * 0.1
    dt_bias = torch.randn(HV, dtype=torch.float32, device=device) * 0.1
    initial_indices = torch.tensor([0, 1], dtype=torch.int32, device=device)
    step_indices = torch.tensor(
        [[2, 3, 4], [5, 6, 7]], dtype=torch.int32, device=device
    )
    final_indices = torch.tensor([8, 9], dtype=torch.int32, device=device)
    initial_pool = torch.randn(
        10, HV, V, K, dtype=torch.float32, device=device
    ) * 0.01
    original_pool = initial_pool.clone()

    _, _, intermediate_ref = verify_delta_rule(
        q=q.cpu(), k=k.cpu(), v=v.cpu(),
        state=original_pool[:B].transpose(-2, -1).contiguous().cpu(),
        A_log=A_log.cpu(), a=a.cpu(), dt_bias=dt_bias.cpu(), b=b.cpu(),
        scale_factor=1.0, softplus_beta=1.0, softplus_threshold=20.0,
        use_l2_norm=False, cache_intermediate_states=True,
    )
    intermediate_ref = intermediate_ref.transpose(-2, -1).contiguous().to(device)

    gated_delta_rule_mtp(
        q, k, v, initial_pool, initial_indices, A_log, a, dt_bias, b,
        scale=1.0, ssm_state_indices=step_indices,
        disable_state_update=True,
    )
    torch.testing.assert_close(initial_pool[:2], original_pool[:2])
    for batch_idx in range(B):
        for token in range(T):
            torch.testing.assert_close(
                initial_pool[int(step_indices[batch_idx, token])],
                intermediate_ref[batch_idx, token], atol=1e-2, rtol=1e-2,
            )

    commit_pool = original_pool.clone()
    gated_delta_rule_mtp(
        q, k, v, commit_pool, initial_indices, A_log, a, dt_bias, b,
        scale=1.0, output_state_indices=final_indices,
        disable_state_update=False,
    )
    torch.testing.assert_close(commit_pool[:2], original_pool[:2])
    for batch_idx in range(B):
        torch.testing.assert_close(
            commit_pool[int(final_indices[batch_idx])],
            intermediate_ref[batch_idx, -1], atol=1e-2, rtol=1e-2,
        )

    with pytest.raises(ValueError, match="mutually exclusive"):
        gated_delta_rule_mtp(
            q, k, v, commit_pool, initial_indices, A_log, a, dt_bias, b,
            scale=1.0,
            intermediate_states_buffer=torch.empty(
                B, T, HV, V, K, dtype=torch.float32, device=device
            ),
            ssm_state_indices=step_indices,
        )


@pytest.mark.parametrize("slot_pad", [0, 3])
@pytest.mark.parametrize("capture", ["none", "scatter", "dense_by_pool"])
@pytest.mark.parametrize("num_tokens", [1, 8, 64])
@pytest.mark.parametrize("head_size", [32, 128])
@pytest.mark.parametrize("state_dtype", ["float32", "bfloat16"])
def test_mtp_layout_grid_matches_reference(state_dtype, head_size, num_tokens, capture, slot_pad):
    """MTP against verify_delta_rule over what the Xe3p kernel serves: fp32 and
    bf16 state, K 32 and 128 (V 64), T up to the 64-token cap, per-token capture
    into pool slots (one entry negative: skipped) or into a dense buffer indexed
    by pool slot, a commit to separate slots (one negative: skipped), and a pool
    whose slot stride is padded (3: unaligned). Every slot no sequence writes and
    the padding stay untouched."""
    _skip_if_no_xpu()
    torch.manual_seed(13)
    device = torch.device("xpu")
    dtype, sdtype = torch.bfloat16, getattr(torch, state_dtype)
    B, T, H, HV, K, V = 3, num_tokens, 2, 4, head_size, 64
    q = torch.randn(B, T, H, K, dtype=dtype, device=device) * 0.1
    k = torch.randn(B, T, H, K, dtype=dtype, device=device) * 0.1
    # v and the state large enough that the output (max about 0.1) and the state
    # changes stand well above the tolerances: an all-zero result must fail.
    v = torch.randn(B, T, HV, V, dtype=dtype, device=device)
    a = torch.randn(B, T, HV, dtype=dtype, device=device) * 0.1
    b = torch.randn(B, T, HV, dtype=dtype, device=device) * 0.1
    A_log = torch.randn(HV, device=device) * 0.1
    dt_bias = torch.randn(HV, device=device) * 0.1

    # Slots: [0, B) initial states, [B, 2B) commits, then B * T scatter slots.
    slots = 2 * B + (B * T if capture == "scatter" else 0)
    slot = HV * V * K
    storage = torch.full((slots * (slot + slot_pad),), float("nan"), dtype=sdtype, device=device)
    pool = storage.as_strided((slots, HV, V, K), (slot + slot_pad, V * K, K, 1))
    pool.copy_((torch.randn(slots, HV, V, K, device=device) * 0.5).to(sdtype))
    before = pool.clone()
    read = torch.tensor([2, 0, 1], dtype=torch.int32, device=device)
    commit = torch.tensor([B, -1, B + 2], dtype=torch.int32, device=device)
    scatter = dense = None
    if capture == "scatter":
        scatter = (2 * B + torch.arange(B * T, dtype=torch.int32, device=device)).reshape(B, T).contiguous()
        scatter[1, T - 1] = -1
    elif capture == "dense_by_pool":
        dense = torch.full((slots, T, HV, V, K), float("nan"), dtype=sdtype, device=device)
    scale = K ** -0.5

    out, _ = gated_delta_rule_mtp(
        q, k, v, pool, read, A_log, a, dt_bias, b, scale=scale,
        intermediate_states_buffer=dense, ssm_state_indices=scatter,
        output_state_indices=commit, disable_state_update=False, use_qk_l2norm=True,
    )
    torch.xpu.synchronize()

    out_ref, final_ref, steps_ref = verify_delta_rule(
        q=q.cpu(), k=k.cpu(), v=v.cpu(),
        state=before[read.long()].float().transpose(-2, -1).cpu(),
        A_log=A_log.cpu(), a=a.cpu(), dt_bias=dt_bias.cpu(), b=b.cpu(),
        scale_factor=scale, use_l2_norm=True, cache_intermediate_states=True,
    )
    tol = 1e-3 if sdtype is torch.float32 else 2e-2
    out_atol, out_rtol = 2e-3, 1e-2
    assert not torch.allclose(torch.zeros_like(out_ref), out_ref, atol=out_atol, rtol=out_rtol), (
        "the reference output is too small for the tolerance to catch a wrong one")
    torch.testing.assert_close(out.float().cpu(), out_ref, atol=out_atol, rtol=out_rtol)
    written = set()
    for s in range(B):
        if commit[s] >= 0:
            written.add(int(commit[s]))
            torch.testing.assert_close(pool[int(commit[s])].float().cpu(), final_ref[s].transpose(-2, -1),
                                       atol=tol, rtol=tol, msg=lambda m: f"commit, sequence {s}: {m}")
        for t in range(T):
            want = steps_ref[s, t].transpose(-2, -1)
            if scatter is not None and scatter[s, t] >= 0:
                written.add(int(scatter[s, t]))
                torch.testing.assert_close(pool[int(scatter[s, t])].float().cpu(), want, atol=tol, rtol=tol,
                                           msg=lambda m: f"scatter, sequence {s} token {t}: {m}")
            if dense is not None:
                torch.testing.assert_close(dense[int(read[s]), t].float().cpu(), want, atol=tol, rtol=tol,
                                           msg=lambda m: f"dense row {int(read[s])}, token {t}: {m}")
    kept = [i for i in range(slots) if i not in written]
    assert torch.equal(pool[kept], before[kept]), "a slot no sequence writes was written"
    if slot_pad:
        assert storage.view(slots, slot + slot_pad)[:, slot:].isnan().all(), "slot padding written"
    if dense is not None:
        unread_rows = [i for i in range(slots) if i not in read.tolist()]
        assert dense[unread_rows].isnan().all(), "a dense row of no read slot was written"


def test_mtp_token_cap_on_xe3p():
    """64 tokens per sequence is the Xe3p MTP cap: 65 raises there, before any
    state is written, and runs on the other backends."""
    _skip_if_no_xpu()
    device = torch.device("xpu")
    B, T, H, HV, K = 1, 65, 1, 2, 128
    q = torch.randn(B, T, H, K, dtype=torch.bfloat16, device=device) * 0.1
    v = torch.randn(B, T, HV, K, dtype=torch.bfloat16, device=device) * 0.1
    a = torch.zeros(B, T, HV, dtype=torch.bfloat16, device=device)
    A_log = torch.zeros(HV, device=device)
    pool = torch.randn(B, HV, K, K, device=device) * 0.01
    before = pool.clone()
    with _expect_xe3p_rejection(K, num_tokens=T):
        gated_delta_rule_mtp(
            q, q, v, pool, torch.zeros(B, dtype=torch.int32, device=device), A_log, a, A_log, a,
            disable_state_update=False,
        )
    if _xe3p_rejects(K, num_tokens=T):
        assert torch.equal(pool, before)


# Launch-rule constants of the Xe3p recurrent kernel's MTP launcher, which the
# tests below size their shapes against.
# B * Hv at or below which MTP takes decode's small tile.
_MTP_SMALL_TILE_MAX_HEADS = 64
# Smallest fp32 state (B * Hv * V * K elements) that takes the vectorized MTP tile.
_MIN_VECTORIZED_MTP_STATE_ELEMENTS = 1024 * 1024
# Smallest T that takes the vectorized MTP tile.
_MIN_VECTORIZED_MTP_TOKENS = 4
# Vectorized-tile sub-groups resident per XeCore (8 vector engines x 4 at 512 GRF):
# one wave of the tile is gpu_subslice_count * 32 sub-groups.
_VECTORIZED_MTP_SUBGROUPS_PER_XE_CORE = 32
# V rows and sub-groups of one vectorized-tile work-group.
_VECTORIZED_MTP_GROUP_V_ROWS = 128
_VECTORIZED_MTP_GROUP_SUBGROUPS = 4
# Most tokens at which a launch just past one wave takes the small tile.
_MTP_THIN_WAVE_SMALL_TILE_MAX_TOKENS = 8
# DecodeTile<GroupSize, VDimPerSG, GrfSize, Prefetch> of the MTP tiles.
_DECODE_TILE_MTP = (256, 8, 128, 1)
_DECODE_TILE_MTP_512_GRF = (256, 8, 512, 1)  # fp32 state at T 1, K 128, over 128 heads
_DECODE_TILE_MTP_VECTORIZED = (64, 32, 512, 3)
_DECODE_TILE_MTP_VECTORIZED_BF16 = (64, 32, 512, 6)
# A derived tile, named in the kernel name without its DecodeTile arguments: a bf16 capture
# launch on the vectorized tile takes it from this many heads (B * Hv).
_DECODE_TILE_MTP_VECTORIZED_BF16_LARGE = "DecodeTileMtpVectorizedBf16Large"
_BF16_VECTORIZED_LARGE_MIN_HEADS = 3072
# The fp32 chunk-form MTP kernel: fp32 state, K = V = 128, T 2-8, no capture, a slot table,
# rectangular, 32 B aligned slots, at most this many heads (B * Hv) per T (None: any).
_MTP_CHUNK_F32_MAX_HEADS = {2: 1536, 3: 1536, 4: 2048, 5: 2048, 6: 4096, 7: None, 8: None}
# (GroupSize, GrfSize, KSplit, LineStores) of the chunk-form kernel's MtpChunkF32Tile; launches
# that commit a state, of at most _MTP_CHUNK_F32_K_SPLIT_MAX_HEADS heads, split each row block's K
# over two sub-groups; the other committing launches of _MTP_CHUNK_F32_LINE_STORE_TOKENS tokens to
# 64 B aligned slots store whole lines.
_MTP_CHUNK_F32_TILE = (128, 512, 1, 0)
_MTP_CHUNK_F32_TILE_K_SPLIT = (128, 512, 2, 0)
_MTP_CHUNK_F32_TILE_LINE_STORES = (128, 512, 1, 1)
_MTP_CHUNK_F32_K_SPLIT_MAX_HEADS = 48
_MTP_CHUNK_F32_LINE_STORE_TOKENS = 4


def _expected_mtp_chunk_f32_tile(heads, num_tokens, disable_state_update=False, slot_pad=0):
    """The chunk-form tile a launch of ``heads`` = B * Hv and ``num_tokens`` takes, its
    slots padded by ``slot_pad`` fp32 elements."""
    if disable_state_update:
        return _MTP_CHUNK_F32_TILE
    if heads <= _MTP_CHUNK_F32_K_SPLIT_MAX_HEADS:
        return _MTP_CHUNK_F32_TILE_K_SPLIT
    if (num_tokens == _MTP_CHUNK_F32_LINE_STORE_TOKENS
            and (slot_pad * _FP32_BYTES) % _STATE_LINE_BYTES == 0):
        return _MTP_CHUNK_F32_TILE_LINE_STORES
    return _MTP_CHUNK_F32_TILE


# The same launches at T 7 on at most this many heads (B * Hv), with 64 B aligned slots, run
# the chunk form on DPAS (MtpChunkTile<GroupSize, RowBlocks, GrfSize, ...>).
_MTP_CHUNK_DPAS_F32_MAX_HEADS = {7: 128}
# The chunk kernel of both state dtypes; which form ran follows from the state dtype and tile.
_MTP_CHUNK_DPAS_KERNEL = "RecurrentGdnMtpChunkKernel"
# _mtp_kernel_tiles tags its tile, so a launch that took the DPAS form where a test expects the
# vector one fails the chunk-tile assertion.
_MTP_CHUNK_DPAS_TILE = ("dpas", 128, 512)


# The row-major MTP kernel: the same launches at T 4-6 past the chunk form's head limit,
# 64 B aligned slots. MtpRowMajorTile<GroupSize, VDimPerSG, GrfSize, Window>.
_MTP_ROW_MAJOR_TOKENS = (4, 5, 6)
_MTP_ROW_MAJOR_TILE_WIDE = (128, 16, 512, 16)
# Slot padding (fp32 elements) that leaves the slots 16 B but not 32 B aligned: no
# hinted state messages, so no chunk-form or row-major kernel at any head count.
_MTP_UNHINTED_SLOT_PAD = 4
# Gate forms of the row-major tests: fused gates with l2norm in the kernel, and the
# caller's precomputed gates with q / k normalized by the caller or in the kernel.
_MTP_ROW_MAJOR_GATES = ["fused", "precomputed", "precomputed_l2norm"]


def _vectorized_mtp_subgroups(heads, value_size):
    """Sub-groups a vectorized-tile launch of ``heads`` = B * Hv runs."""
    groups_per_head = -(-value_size // _VECTORIZED_MTP_GROUP_V_ROWS)
    return heads * groups_per_head * _VECTORIZED_MTP_GROUP_SUBGROUPS


def _vectorized_mtp_wave_heads(value_size):
    """B * Hv of one full wave of the vectorized MTP tile on this device."""
    xe_cores = torch.xpu.get_device_properties().gpu_subslice_count
    wave = xe_cores * _VECTORIZED_MTP_SUBGROUPS_PER_XE_CORE
    return wave // _vectorized_mtp_subgroups(1, value_size)


def _expected_vectorized_mtp_launch_tile(heads, value_size, num_tokens):
    """The tile of a launch that clears every other vectorized-tile condition, for
    fp32 state with the hinted messages and no capture: DecodeTileMtp at most
    half a wave, DecodeTileSmall past one wave up to 1.25 waves at T <= 8, else
    the vectorized tile."""
    wave = _vectorized_mtp_wave_heads(value_size) * _vectorized_mtp_subgroups(1, value_size)
    subgroups = _vectorized_mtp_subgroups(heads, value_size)
    if 2 * subgroups <= wave:
        return _DECODE_TILE_MTP
    if (subgroups > wave and 4 * subgroups <= 5 * wave
            and num_tokens <= _MTP_THIN_WAVE_SMALL_TILE_MAX_TOKENS):
        return DECODE_TILE_SMALL
    return _DECODE_TILE_MTP_VECTORIZED


def _mtp_chunk_f32_takes(heads, num_tokens, capture, slot_pad=0):
    """Whether a rectangular fp32-state, K = V = 128 launch with a slot table and 32 B
    aligned slots takes the chunk-form kernel."""
    if (capture or num_tokens not in _MTP_CHUNK_F32_MAX_HEADS
            or (slot_pad * _FP32_BYTES) % _STATE_SLICE_BYTES != 0):
        return False
    limit = _MTP_CHUNK_F32_MAX_HEADS[num_tokens]
    return limit is None or heads <= limit


def _mtp_chunk_dpas_f32_takes(heads, num_tokens, slot_pad=0):
    """Whether a rectangular fp32-state, K = V = 128 launch with a slot table and no
    capture takes the DPAS chunk form."""
    limit = _MTP_CHUNK_DPAS_F32_MAX_HEADS.get(num_tokens)
    return (limit is not None and heads <= limit
            and (slot_pad * _FP32_BYTES) % _STATE_LINE_BYTES == 0)


def _mtp_kernel_tiles(fn):
    """The tiles of every recurrent kernel ``fn`` launches, from the profiler's
    kernel names: (DecodeTile arguments of the token-major kernels,
    MtpRowMajorTile arguments of the row-major kernels, (GroupSize, GrfSize, KSplit,
    LineStores) of the fp32 chunk-form kernels)."""
    names, _ = profiled_kernel_names(fn, "RecurrentGdnKernel", "MtpRowMajorKernel",
                                     "MtpChunkF32Kernel", "GdnStepDpasKernel",
                                     _MTP_CHUNK_DPAS_KERNEL)
    if not names:
        pytest.skip("the profiler records no XPU kernel names in this build")
    decode_tiles = tiles_in(names, "DecodeTile")
    row_major_tiles = tiles_in(names, "MtpRowMajorTile")
    decode_tiles |= {_DECODE_TILE_MTP_VECTORIZED_BF16_LARGE for n in names
                     if _DECODE_TILE_MTP_VECTORIZED_BF16_LARGE in n}
    chunk_tiles = {(int(g), int(grf), int(ks), int(line == "true")) for n in names
                   for g, grf, ks, line in re.findall(
                       r"MtpChunkF32Tile<(\d+), ?(\d+),[^<>]*?(\d+)(?:, ?(true|false))?>", n)}
    if any("GdnStepDpasKernel" in n for n in names):
        chunk_tiles.add(("StepDpas",))
    # MtpChunkTile serves both state dtypes; only the fp32 DPAS form's (DecodeTileMtpChunkF32,
    # the one MtpChunkTile<128, 1, 512>) counts as a chunk-form tile here, tagged.
    for n in names:
        for g, grf in re.findall(r"MtpChunkTile<(\d+), ?1, ?(\d+)", n):
            if (int(g), int(grf)) == _MTP_CHUNK_DPAS_TILE[1:]:
                chunk_tiles.add(_MTP_CHUNK_DPAS_TILE)
    assert decode_tiles or row_major_tiles or chunk_tiles, (
        f"no tile in the kernel names {sorted(names)}")
    return decode_tiles, row_major_tiles, chunk_tiles


def _recurrent_kernel_tiles(fn):
    """The DecodeTile arguments of every recurrent kernel ``fn`` launches; the
    launch takes neither the row-major nor the chunk-form kernel."""
    decode_tiles, row_major_tiles, chunk_tiles = _mtp_kernel_tiles(fn)
    assert not row_major_tiles and not chunk_tiles, (
        f"row-major tiles {row_major_tiles}, chunk-form tiles {chunk_tiles}")
    return decode_tiles


_FP32_BYTES = torch.float32.itemsize
# Slot alignment of the hinted fp32 state messages, and of L2-bypass state stores.
_STATE_SLICE_BYTES = 32
_STATE_LINE_BYTES = 64


def _mtp_inputs(batch, tokens, num_k_heads, num_v_heads, head_size, value_size, device):
    """bf16 q, k, v, a, b and fp32 A_log, dt_bias for a [batch, tokens] step."""
    dtype = torch.bfloat16
    q = torch.randn(batch, tokens, num_k_heads, head_size, dtype=dtype, device=device) * 0.1
    k = torch.randn(batch, tokens, num_k_heads, head_size, dtype=dtype, device=device) * 0.1
    # v and the state large enough that the output and the state changes stand
    # well above the tolerances: an all-zero result must fail.
    v = torch.randn(batch, tokens, num_v_heads, value_size, dtype=dtype, device=device)
    a = torch.randn(batch, tokens, num_v_heads, dtype=dtype, device=device) * 0.1
    b = torch.randn(batch, tokens, num_v_heads, dtype=dtype, device=device) * 0.1
    A_log = torch.randn(num_v_heads, device=device) * 0.1
    dt_bias = torch.randn(num_v_heads, device=device) * 0.1
    return q, k, v, a, b, A_log, dt_bias


def _nan_padded_pool(slots, num_v_heads, value_size, head_size, slot_pad, device):
    """A fp32 [slots, HV, V, K] pool whose slots sit slot_pad elements apart
    beyond their size, the padding NaN. Returns (storage, pool view)."""
    slot = num_v_heads * value_size * head_size
    storage = torch.full((slots * (slot + slot_pad),), float("nan"), device=device)
    pool = storage.as_strided(
        (slots, num_v_heads, value_size, head_size),
        (slot + slot_pad, value_size * head_size, head_size, 1),
    )
    pool.copy_(torch.randn(slots, num_v_heads, value_size, head_size, device=device) * 0.5)
    return storage, pool


_OUT_ATOL, _OUT_RTOL = 2e-3, 1e-2
_FP32_STATE_TOL = 1e-3


def _assert_mtp_output_matches(out, ref):
    assert not torch.allclose(torch.zeros_like(ref), ref, atol=_OUT_ATOL, rtol=_OUT_RTOL), (
        "the reference output is too small for the tolerance to catch a wrong one")
    torch.testing.assert_close(out.float().cpu(), ref, atol=_OUT_ATOL, rtol=_OUT_RTOL)


def _assert_states_match(actual, ref_k_major, what):
    """actual [..., V, K] on the device against a K-major [..., K, V] reference."""
    _assert_close_large_tensor(
        actual.float().cpu(), ref_k_major.transpose(-2, -1),
        atol=_FP32_STATE_TOL, rtol=_FP32_STATE_TOL, msg=what,
    )


@pytest.mark.parametrize("capture", ["dense", "scatter"])
@pytest.mark.parametrize("pad_bytes", [0, 32])
@pytest.mark.parametrize("batch_size, num_v_heads", [(5, 64), (9, 128)])
def test_mtp_capture_large_launch_matches_reference(batch_size, num_v_heads, pad_bytes, capture):
    """Per-token capture at T 2 with fp32 state and K 128, on launches well past
    the small-tile head count, against verify_delta_rule: outputs, every captured
    state, the committed state, and the slot padding left untouched.

    A capture launch with fp32 state, K 128 and 32 B aligned slots takes the
    small tile with hinted state messages at any B * Hv. B * Hv 320 (at most
    256 * T) keeps L2 write-back stores; B * Hv 1152 takes the L2-bypass stores
    on 64 B aligned slots (pad 0) and keeps write-back on slots only 32 B
    aligned (pad 32), since a bypass store must write whole 64 B lines."""
    _skip_if_no_xpu()
    torch.manual_seed(17)
    device = torch.device("xpu")
    B, T, H, HV, K, V = batch_size, 2, 16, num_v_heads, 128, 128
    q, k, v, a, b, A_log, dt_bias = _mtp_inputs(B, T, H, HV, K, V, device)

    # Slots: [0, B) initial and committed states, then B * T scatter slots.
    slots = B + (B * T if capture == "scatter" else 0)
    slot_pad = pad_bytes // _FP32_BYTES
    storage, pool = _nan_padded_pool(slots, HV, V, K, slot_pad, device)
    initial = pool[:B].clone()
    read = torch.arange(B, dtype=torch.int32, device=device)
    scatter = dense = None
    if capture == "scatter":
        scatter = (B + torch.arange(B * T, dtype=torch.int32, device=device)).reshape(B, T)
    else:
        dense = torch.full((B, T, HV, V, K), float("nan"), device=device)
    scale = K ** -0.5

    out, _ = gated_delta_rule_mtp(
        q, k, v, pool, read, A_log, a, dt_bias, b, scale=scale,
        intermediate_states_buffer=dense, ssm_state_indices=scatter,
        disable_state_update=False, use_qk_l2norm=True,
    )
    torch.xpu.synchronize()

    out_ref, final_ref, steps_ref = verify_delta_rule(
        q=q.cpu(), k=k.cpu(), v=v.cpu(), state=initial.transpose(-2, -1).cpu(),
        A_log=A_log.cpu(), a=a.cpu(), dt_bias=dt_bias.cpu(), b=b.cpu(),
        scale_factor=scale, use_l2_norm=True, cache_intermediate_states=True,
    )
    _assert_mtp_output_matches(out, out_ref)
    _assert_states_match(pool[:B], final_ref, "committed state")
    steps = dense if dense is not None else pool[B:].view(B, T, HV, V, K)
    _assert_states_match(steps, steps_ref, "captured states")
    if slot_pad:
        slot = HV * V * K
        assert storage.view(slots, slot + slot_pad)[:, slot:].isnan().all(), "slot padding written"


@pytest.mark.parametrize(
    "head_size, capture, num_tokens, batch",
    [(K, c, T, 8) for K in (32, 64) for c in ("none", "scatter") for T in (1, 2)]
    + [(128, "none", 1, 8), (128, "none", 1, 16)],
)
def test_mtp_eight_row_tile_matches_reference(head_size, capture, num_tokens, batch):
    """fp32 state on DecodeTileMtp, eight V rows per sub-group, against
    verify_delta_rule: the tile the profiler names, the outputs, the committed
    state and every captured state.

    B * Hv 128 and up is past the small-tile head count, and T 1 and 2 are below
    the vectorized tile's token count, so the launch takes DecodeTileMtp with or
    without capture at K 32 and 64, at 128 GRF. The K 128 cases here are
    no-capture, at 512 GRF for T 1 and more than 128 heads."""
    _skip_if_no_xpu()
    if not _C.is_xe3p():
        pytest.skip("DecodeTileMtp runs on Xe3p only")
    torch.manual_seed(29)
    device = torch.device("xpu")
    B, T, H, HV, K, V = batch, num_tokens, 4, 16, head_size, 128
    q, k, v, a, b, A_log, dt_bias = _mtp_inputs(B, T, H, HV, K, V, device)

    # Slots: [0, B) initial and committed states, then B * T scatter slots.
    slots = B + (B * T if capture == "scatter" else 0)
    _, pool = _nan_padded_pool(slots, HV, V, K, 0, device)
    initial = pool.clone()
    read = torch.arange(B, dtype=torch.int32, device=device)
    scatter = None
    if capture == "scatter":
        scatter = (B + torch.arange(B * T, dtype=torch.int32, device=device)).reshape(B, T)
    scale = K ** -0.5

    def launch():
        return gated_delta_rule_mtp(
            q, k, v, pool, read, A_log, a, dt_bias, b, scale=scale,
            ssm_state_indices=scatter, disable_state_update=False, use_qk_l2norm=True,
        )

    # The profiled launch commits its state; the checked one starts again from the
    # initial state.
    tiles = _recurrent_kernel_tiles(launch)
    big = T == 1 and K == 128 and B * HV > 128
    expected = _DECODE_TILE_MTP_512_GRF if big else _DECODE_TILE_MTP
    assert tiles == {expected}, f"K {K}, T {T}, capture {capture}: tiles {tiles}"
    pool.copy_(initial)
    out, _ = launch()
    torch.xpu.synchronize()

    out_ref, final_ref, steps_ref = verify_delta_rule(
        q=q.cpu(), k=k.cpu(), v=v.cpu(), state=initial[:B].transpose(-2, -1).cpu(),
        A_log=A_log.cpu(), a=a.cpu(), dt_bias=dt_bias.cpu(), b=b.cpu(),
        scale_factor=scale, use_l2_norm=True, cache_intermediate_states=True,
    )
    _assert_mtp_output_matches(out, out_ref)
    _assert_states_match(pool[:B], final_ref, "committed state")
    if scatter is not None:
        _assert_states_match(pool[B:].view(B, T, HV, V, K), steps_ref, "captured states")


def test_mtp_512_grf_unaligned_slot_capture_matches_reference():
    """fp32 state, K 128, T 1 and B * Hv 256 with scatter capture on slots only 4 B
    aligned: the hinted small tile does not apply, so the launch takes the 512 GRF
    tile. Outputs, the committed state and every captured state against
    verify_delta_rule, and the slot padding left untouched."""
    _skip_if_no_xpu()
    if not _C.is_xe3p():
        pytest.skip("DecodeTileMtp runs on Xe3p only")
    torch.manual_seed(37)
    device = torch.device("xpu")
    B, T, H, HV, K, V = 8, 1, 4, 32, 128, 128
    q, k, v, a, b, A_log, dt_bias = _mtp_inputs(B, T, H, HV, K, V, device)

    # Slots: [0, B) initial and committed states, then B scatter slots.
    slots = B + B * T
    storage, pool = _nan_padded_pool(slots, HV, V, K, 1, device)
    initial = pool[:B].clone()
    read = torch.arange(B, dtype=torch.int32, device=device)
    scatter = (B + torch.arange(B * T, dtype=torch.int32, device=device)).reshape(B, T)
    scale = K ** -0.5

    def launch():
        return gated_delta_rule_mtp(
            q, k, v, pool, read, A_log, a, dt_bias, b, scale=scale,
            ssm_state_indices=scatter, disable_state_update=False, use_qk_l2norm=True,
        )

    tiles = _recurrent_kernel_tiles(launch)
    assert tiles == {_DECODE_TILE_MTP_512_GRF}, f"tiles {tiles}"
    pool[:B].copy_(initial)
    out, _ = launch()
    torch.xpu.synchronize()

    out_ref, final_ref, steps_ref = verify_delta_rule(
        q=q.cpu(), k=k.cpu(), v=v.cpu(), state=initial.transpose(-2, -1).cpu(),
        A_log=A_log.cpu(), a=a.cpu(), dt_bias=dt_bias.cpu(), b=b.cpu(),
        scale_factor=scale, use_l2_norm=True, cache_intermediate_states=True,
    )
    _assert_mtp_output_matches(out, out_ref)
    _assert_states_match(pool[:B], final_ref, "committed state")
    _assert_states_match(pool[B:].view(B, T, HV, V, K), steps_ref, "captured states")
    slot = HV * V * K
    assert storage.view(slots, slot + 1)[:, slot:].isnan().all(), "slot padding written"


@pytest.mark.parametrize("with_initial_state", [False, True])
@pytest.mark.parametrize("batch, num_v_heads", [(1, 256), (8, 32)])
def test_prefill_one_token_per_sequence_512_grf_matches_reference(
    batch, num_v_heads, with_initial_state
):
    """A one-token-per-sequence fp32 prefill (K 128, B * Hv above 128) runs on the
    recurrent kernel with identity slots, and with zero-initialized state when
    there is no initial state, against verify_delta_rule_varlen: the tile the
    profiler names, the outputs and the final states.

    Both a single sequence and a batch (cu_seqlens as query_start_loc) take the
    512 GRF tile."""
    _skip_if_no_xpu()
    if not _C.is_xe3p():
        pytest.skip("DecodeTileMtp runs on Xe3p only")
    torch.manual_seed(41)
    device = torch.device("xpu")
    B, H, HV, K = batch, 4, num_v_heads, 128
    q = torch.randn(B, H, K, device=device).to(torch.bfloat16)
    k = torch.randn(B, H, K, device=device).to(torch.bfloat16)
    v = torch.randn(B, HV, K, device=device).to(torch.bfloat16)
    a = (torch.randn(B, HV, device=device) * 0.5 - 3).to(torch.bfloat16)
    b = torch.randn(B, HV, device=device).to(torch.bfloat16)
    A_log = torch.randn(HV, device=device) * 0.1
    dt_bias = torch.randn(HV, device=device) * 0.1
    initial = torch.randn(B, HV, K, K, device=device) * 0.5 if with_initial_state else None
    cu = torch.arange(B + 1, dtype=torch.int64, device=device)
    scale = K ** -0.5

    def launch():
        return chunk_gated_delta_rule(
            q, k, v, g=a, beta=b, scale=scale, initial_state=initial,
            output_final_state=True, cu_seqlens=cu, cu_seqlens_cpu=cu.cpu(),
            use_qk_l2norm_in_kernel=True,
            use_fused_gdn_gating=True, A_log=A_log, dt_bias=dt_bias,
        )

    tiles = _recurrent_kernel_tiles(launch)
    assert tiles == {_DECODE_TILE_MTP_512_GRF}, f"B {B}, Hv {HV}: tiles {tiles}"
    out, final = launch()
    torch.xpu.synchronize()

    out_ref, final_ref, _ = verify_delta_rule_varlen(
        q, k, v, a, b, A_log, dt_bias, [1] * B, scale, start=initial,
    )
    _assert_mtp_output_matches(out, out_ref)
    _assert_states_match(final, final_ref.transpose(-2, -1), "final state")


@pytest.mark.parametrize("batch_size", [64, 96])
def test_mtp_bf16_capture_vectorized_tile_matches_reference(batch_size):
    """vLLM's verify call on a bf16 state at K 128, T 4, past the eight-row tile's
    head count, against verify_delta_rule: the tile the profiler names, the outputs
    and every captured state.

    B * Hv 2048 takes the vectorized bf16 tile, and 3072 (from
    _BF16_VECTORIZED_LARGE_MIN_HEADS) its large-launch form."""
    _skip_if_no_xpu()
    if not _C.is_xe3p():
        pytest.skip("the vectorized MTP tile runs on Xe3p only")
    torch.manual_seed(31)
    device = torch.device("xpu")
    dtype = torch.bfloat16
    B, T, H, HV, K = batch_size, 4, 16, 32, 128
    q, k, v, a, b, A_log, dt_bias = _mtp_inputs(B, T, H, HV, K, K, device)

    # Slots: [0, B) initial states, then B * T scatter slots; no commit.
    slots = B + B * T
    pool = (torch.randn(slots, HV, K, K, device=device) * 0.5).to(dtype)
    initial = pool[:B].clone()
    read = torch.arange(B, dtype=torch.int32, device=device)
    scatter = (B + torch.arange(B * T, dtype=torch.int32, device=device)).reshape(B, T)
    scale = K ** -0.5

    def launch():
        return gated_delta_rule_mtp(
            q, k, v, pool, read, A_log, a, dt_bias, b, scale=scale,
            ssm_state_indices=scatter, disable_state_update=True, use_qk_l2norm=True,
        )

    want = (_DECODE_TILE_MTP_VECTORIZED_BF16_LARGE if B * HV >= _BF16_VECTORIZED_LARGE_MIN_HEADS
            else _DECODE_TILE_MTP_VECTORIZED_BF16)
    tiles = _recurrent_kernel_tiles(launch)
    assert tiles == {want}, f"B * Hv {B * HV}: tiles {tiles}"
    # The read slots are not written, so the checked launch starts from the same states.
    out, _ = launch()
    torch.xpu.synchronize()

    out_ref, _, steps_ref = verify_delta_rule(
        q=q.cpu(), k=k.cpu(), v=v.cpu(), state=initial.float().transpose(-2, -1).cpu(),
        A_log=A_log.cpu(), a=a.cpu(), dt_bias=dt_bias.cpu(), b=b.cpu(),
        scale_factor=scale, use_l2_norm=True, cache_intermediate_states=True,
    )
    torch.testing.assert_close(out.float().cpu(), out_ref, atol=2e-3, rtol=1e-2)
    torch.testing.assert_close(pool[B:].view(B, T, HV, K, K).float().cpu(),
                               steps_ref.transpose(-2, -1), atol=2e-2, rtol=2e-2)


# K 128 without capture is test_verify_kernel_mtp's cache-off case.
_LARGE_STATE_CASES = [(64, mode) for mode in ("none", "varlen", "dense", "scatter")] + [
    (128, mode) for mode in ("varlen", "dense", "scatter")
]


@pytest.mark.parametrize("num_tokens", [4, 8])
@pytest.mark.parametrize("head_size, mode", _LARGE_STATE_CASES)
def test_mtp_large_state_multi_token_matches_reference(head_size, mode, num_tokens):
    """T 4 and 8 on a state just past the vectorized-tile size, rectangular
    without capture, packed varlen with ragged lengths, dense capture and
    scatter capture, against verify_delta_rule.

    At most one full wave of the vectorized tile and more than half of one (B * Hv
    above the small-tile head count), at least _MIN_VECTORIZED_MTP_STATE_ELEMENTS state
    elements and T >= 4 take the vectorized MTP tile, which prefetches token
    t+1's gates and v; the ragged
    lengths end that prefetch at a different token per sequence. A K 128
    capture launch takes the hinted state messages and so stays on the small
    tile; K 64 has plain state messages and takes the vectorized tile in every
    mode. Varlen passes the packed token count as T, which is >= 4 here."""
    _skip_if_no_xpu()
    torch.manual_seed(19)
    device = torch.device("xpu")
    H, HV, K, V, T = 4, 64, head_size, 128, num_tokens
    # At most one full wave of the vectorized tile and more than half of one, so
    # the launch takes the vectorized tile.
    wave_heads = _vectorized_mtp_wave_heads(V)
    B = wave_heads // HV
    if (2 * B * HV <= wave_heads or B * HV <= _MTP_SMALL_TILE_MAX_HEADS
            or B * HV * V * K < _MIN_VECTORIZED_MTP_STATE_ELEMENTS):
        pytest.skip(f"no Hv {HV} batch fills one vectorized-tile wave of {wave_heads} heads")
    assert T >= _MIN_VECTORIZED_MTP_TOKENS
    scale = K ** -0.5

    if mode == "varlen":
        seq_lens = [T - s % 3 for s in range(B)]
        if sum(seq_lens) > _XE3P_MAX_SPEC_TOKENS:
            pytest.skip(f"{sum(seq_lens)} packed tokens are past the MTP token cap")
        cu = torch.tensor([0, *torch.tensor(seq_lens).cumsum(0).tolist()], dtype=torch.int32)
        q, k, v, a, b, A_log, dt_bias = _mtp_inputs(1, sum(seq_lens), H, HV, K, V, device)
    else:
        q, k, v, a, b, A_log, dt_bias = _mtp_inputs(B, T, H, HV, K, V, device)

    slots = B + (B * T if mode == "scatter" else 0)
    _, pool = _nan_padded_pool(slots, HV, V, K, 0, device)
    initial = pool[:B].clone()
    read = torch.arange(B, dtype=torch.int32, device=device)
    scatter = dense = None
    if mode == "scatter":
        scatter = (B + torch.arange(B * T, dtype=torch.int32, device=device)).reshape(B, T)
    elif mode == "dense":
        dense = torch.full((B, T, HV, V, K), float("nan"), device=device)

    out, _ = gated_delta_rule_mtp(
        q, k, v, pool, read, A_log, a, dt_bias, b, scale=scale,
        intermediate_states_buffer=dense, ssm_state_indices=scatter,
        cu_seqlens=cu.to(device) if mode == "varlen" else None,
        disable_state_update=False, use_qk_l2norm=True,
    )
    torch.xpu.synchronize()

    if mode == "varlen":
        for seq in range(B):
            bos, eos = int(cu[seq]), int(cu[seq + 1])
            out_ref, final_ref, _ = verify_delta_rule(
                q=q[:, bos:eos].cpu(), k=k[:, bos:eos].cpu(), v=v[:, bos:eos].cpu(),
                state=initial[seq:seq + 1].transpose(-2, -1).cpu(),
                A_log=A_log.cpu(), a=a[:, bos:eos].cpu(), dt_bias=dt_bias.cpu(),
                b=b[:, bos:eos].cpu(), scale_factor=scale, use_l2_norm=True,
            )
            _assert_mtp_output_matches(out[:, bos:eos], out_ref)
            _assert_states_match(pool[seq:seq + 1], final_ref, f"final state, sequence {seq}")
        return

    out_ref, final_ref, steps_ref = verify_delta_rule(
        q=q.cpu(), k=k.cpu(), v=v.cpu(), state=initial.transpose(-2, -1).cpu(),
        A_log=A_log.cpu(), a=a.cpu(), dt_bias=dt_bias.cpu(), b=b.cpu(),
        scale_factor=scale, use_l2_norm=True, cache_intermediate_states=True,
    )
    _assert_mtp_output_matches(out, out_ref)
    _assert_states_match(pool[:B], final_ref, "final state")
    if mode == "dense":
        _assert_states_match(dense, steps_ref, "dense captured states")
    elif mode == "scatter":
        _assert_states_match(pool[B:].view(B, T, HV, V, K), steps_ref, "scattered states")


# Launches around the vectorized tile's waves, as fractions of one wave of heads:
# half a wave (DecodeTileMtp), 0.75 (vectorized), 1.25 (vectorized past T 8) and 1.5
# (vectorized). T 12 and 16 are past the fp32 chunk form, which takes these launch
# sizes at T 2-8; T 8 at 1.25 checks that it does.
@pytest.mark.parametrize("gates", ["fused", "precomputed"])
@pytest.mark.parametrize("wave_fraction, num_tokens",
                         [(0.5, 12), (0.75, 12), (1.25, 12), (1.25, 8), (1.25, 16), (1.5, 12)])
def test_mtp_vectorized_wave_launches_match_reference(wave_fraction, num_tokens, gates):
    """fp32 state, K = V = 128, no capture, on the launch sizes where the MTP
    launcher picks DecodeTileMtp, the vectorized tile or the small tile by how
    full the vectorized tile's last wave is (or, up to 8 tokens and its head limit,
    the fp32 chunk-form kernel): the tile the profiler names, then the outputs and
    the committed state against verify_delta_rule."""
    _skip_if_no_xpu()
    if not _C.is_xe3p():
        pytest.skip("the vectorized MTP tile and precomputed gates run on Xe3p only")
    torch.manual_seed(23)
    device = torch.device("xpu")
    H, HV, K, V, T = 16, 64, 128, 128, num_tokens
    B = int(_vectorized_mtp_wave_heads(V) * wave_fraction) // HV
    if (B * HV <= _MTP_SMALL_TILE_MAX_HEADS
            or B * HV * V * K < _MIN_VECTORIZED_MTP_STATE_ELEMENTS):
        pytest.skip(f"{wave_fraction} of a wave is at most the small-tile head count here")
    q, k, v, a, b, A_log, dt_bias = _mtp_inputs(B, T, H, HV, K, V, device)
    slot_pad = _MTP_ROW_MAJOR_OFF_SLOT_PAD if T in _MTP_ROW_MAJOR_TOKENS else 0
    _, pool = _nan_padded_pool(B, HV, V, K, slot_pad, device)
    initial = pool.clone()
    read = torch.arange(B, dtype=torch.int32, device=device)
    scale = K ** -0.5

    if gates == "fused":
        def launch():
            return gated_delta_rule_mtp(
                q, k, v, pool, read, A_log, a, dt_bias, b, scale=scale,
                disable_state_update=False, use_qk_l2norm=True,
            )
    else:
        # The caller's float32 gates and normalized q/k, as benchmark_op_gdn.py --unfused.
        q = torch.nn.functional.normalize(q.float(), dim=-1).to(q.dtype)
        k = torch.nn.functional.normalize(k.float(), dim=-1).to(k.dtype)
        g = torch.exp(-torch.exp(A_log) * torch.nn.functional.softplus(a.float() + dt_bias))
        beta = torch.sigmoid(b.float())

        def launch():
            return gated_delta_rule_mtp(
                q, k, v, pool, read, None, g, None, beta, use_fused_gdn_gating=False,
                scale=scale, disable_state_update=False, use_qk_l2norm=False,
            )

    # The profiled launch commits its state; the checked one starts again from the
    # initial state.
    decode_tiles, row_major_tiles, chunk_tiles = _mtp_kernel_tiles(launch)
    assert not row_major_tiles, f"row-major tiles {row_major_tiles}"
    if chunk_tiles == {("StepDpas",)}:
        assert not decode_tiles, f"tiles {decode_tiles}, chunk-form {chunk_tiles}"
    elif _mtp_chunk_dpas_f32_takes(B * HV, T, slot_pad):
        assert not decode_tiles and chunk_tiles == {_MTP_CHUNK_DPAS_TILE}, (
            f"B * Hv {B * HV}, T {T}: tiles {decode_tiles}, chunk-form {chunk_tiles}")
    elif _mtp_chunk_f32_takes(B * HV, T, False):
        assert not decode_tiles and chunk_tiles == {
            _expected_mtp_chunk_f32_tile(B * HV, T, slot_pad=slot_pad)}, (
            f"B * Hv {B * HV}, T {T}: tiles {decode_tiles}, chunk-form {chunk_tiles}")
    else:
        assert not chunk_tiles and decode_tiles == {
            _expected_vectorized_mtp_launch_tile(B * HV, V, T)}, (
                f"B * Hv {B * HV}, T {T}: tiles {decode_tiles}, chunk-form {chunk_tiles}")
    pool.copy_(initial)
    out, _ = launch()
    torch.xpu.synchronize()

    out_ref, final_ref, _ = verify_delta_rule(
        q=q.cpu(), k=k.cpu(), v=v.cpu(), state=initial.transpose(-2, -1).cpu(),
        A_log=A_log.cpu(), a=a.cpu(), dt_bias=dt_bias.cpu(), b=b.cpu(),
        scale_factor=scale, use_l2_norm=gates == "fused",
    )
    _assert_mtp_output_matches(out, out_ref)
    _assert_states_match(pool, final_ref, "final state")


def _expected_mtp_row_major_tile(heads, num_tokens, slot_pad, capture):
    """The row-major tile of a rectangular fp32-state, K = V = 128 launch with a slot
    table that the chunk-form kernel does not take, or None where the launcher keeps
    the token-major kernels."""
    if (capture or num_tokens not in _MTP_ROW_MAJOR_TOKENS
            or (slot_pad * _FP32_BYTES) % _STATE_LINE_BYTES != 0):
        return None
    return _MTP_ROW_MAJOR_TILE_WIDE


# The chunk-form and row-major kernels' launch boundaries at Hv 24: the chunk form at
# T 2-8 up to its head limit (B * Hv 1536 / 1560 at T 3, 2040 / 2064 at T 4 and 5,
# 4080 / 4104 at T 6, none at T 7), on slots only 32 B aligned too; past the limit the
# row-major kernel (64 B aligned slots) or the token-major kernels; a capture launch,
# 16 B unhinted slots (token-major), and a commit to other slots than the ones read.
_MTP_ROW_MAJOR_LAUNCH_CASES = [
    (1, 4, 0, "in_place"), (1, 4, 0, "other_slots"), (1, 5, 0, "in_place"),
    (1, 4, _MTP_ROW_MAJOR_OFF_SLOT_PAD, "in_place"), (1, 4, _MTP_UNHINTED_SLOT_PAD, "in_place"),
    (1, 4, 0, "capture"),
    (3, 4, 0, "in_place"), (4, 4, 0, "other_slots"), (4, 2, 0, "in_place"),
    (4, 3, 0, "in_place"), (4, 5, 0, "in_place"), (4, 6, 0, "in_place"),
    (4, 7, 0, "in_place"), (4, 8, 0, "in_place"),
    (4, 4, _MTP_ROW_MAJOR_OFF_SLOT_PAD, "in_place"), (4, 4, 0, "capture"),
    (64, 3, 0, "in_place"), (65, 3, 0, "in_place"),
    (85, 4, 0, "in_place"), (86, 4, 0, "other_slots"),
    (86, 4, _MTP_ROW_MAJOR_OFF_SLOT_PAD, "in_place"),
    (85, 5, 0, "in_place"), (86, 5, 0, "in_place"),
    (170, 6, 0, "in_place"), (171, 6, 0, "in_place"), (86, 7, 0, "in_place"),
]
_MTP_ROW_MAJOR_LAUNCH_GATES = _MTP_ROW_MAJOR_GATES
if get_test_scope() == "ci":
    # One CI process: 4104 heads at six tokens, past the chunk form, on the row-major kernel.
    _MTP_ROW_MAJOR_LAUNCH_CASES = [(171, 6, 0, "in_place")]
    _MTP_ROW_MAJOR_LAUNCH_GATES = ["fused"]


@pytest.mark.parametrize("gates", _MTP_ROW_MAJOR_LAUNCH_GATES)
@pytest.mark.parametrize("batch_size, num_tokens, slot_pad, mode", _MTP_ROW_MAJOR_LAUNCH_CASES)
def test_mtp_row_major_launches_match_reference(batch_size, num_tokens, slot_pad, mode, gates):
    """fp32 state, K = V = 128, Hv 24, around every boundary of the chunk-form and
    row-major MTP kernels' launch rules: the kernel and tile the profiler names (the
    chunk form or the row-major kernel only where the rules say so, the token-major
    kernels elsewhere), then the outputs, the committed state, the read slots a commit to
    other slots must leave alone, and the slot padding, against verify_delta_rule."""
    _skip_if_no_xpu()
    if not _C.is_xe3p():
        pytest.skip("the row-major MTP kernel and precomputed gates run on Xe3p only")
    torch.manual_seed(31)
    device = torch.device("xpu")
    H, HV, K, V, B, T = 8, 24, 128, 128, batch_size, num_tokens
    q, k, v, a, b, A_log, dt_bias = _mtp_inputs(B, T, H, HV, K, V, device)
    slots = 2 * B if mode == "other_slots" else B
    storage, pool = _nan_padded_pool(slots, HV, V, K, slot_pad, device)
    initial = pool.clone()
    read = torch.arange(B, dtype=torch.int32, device=device)
    extra = {}
    if mode == "other_slots":
        extra["output_state_indices"] = read + B
    elif mode == "capture":
        extra["intermediate_states_buffer"] = torch.empty(B, T, HV, V, K, device=device)
    scale = K ** -0.5

    if gates == "fused":
        def launch():
            return gated_delta_rule_mtp(
                q, k, v, pool, read, A_log, a, dt_bias, b, scale=scale,
                disable_state_update=False, use_qk_l2norm=True, **extra,
            )
    else:
        kernel_l2norm = gates == "precomputed_l2norm"
        if not kernel_l2norm:
            q = torch.nn.functional.normalize(q.float(), dim=-1).to(q.dtype)
            k = torch.nn.functional.normalize(k.float(), dim=-1).to(k.dtype)
        g = torch.exp(-torch.exp(A_log) * torch.nn.functional.softplus(a.float() + dt_bias))
        beta = torch.sigmoid(b.float())

        def launch():
            return gated_delta_rule_mtp(
                q, k, v, pool, read, None, g, None, beta, use_fused_gdn_gating=False,
                scale=scale, disable_state_update=False, use_qk_l2norm=kernel_l2norm, **extra,
            )

    # The profiled launch commits its state; the checked one starts again from the
    # initial state.
    decode_tiles, row_major_tiles, chunk_tiles = _mtp_kernel_tiles(launch)
    got = (f"B * Hv {B * HV}, T {T}: tiles {decode_tiles}, row-major {row_major_tiles}, "
           f"chunk-form {chunk_tiles}")
    if chunk_tiles == {("StepDpas",)}:
        assert not decode_tiles and not row_major_tiles, got
    elif mode != "capture" and _mtp_chunk_dpas_f32_takes(B * HV, T, slot_pad):
        # T 7 within the DPAS form's head limit: the launcher offers it the launch before the
        # vector chunk form, so these take the DPAS tile (B 4, T 7 at Hv 24 is 96 heads).
        assert (not decode_tiles and not row_major_tiles
                and chunk_tiles == {_MTP_CHUNK_DPAS_TILE}), got
    elif _mtp_chunk_f32_takes(B * HV, T, mode == "capture", slot_pad):
        assert (not decode_tiles and not row_major_tiles
                and chunk_tiles == {_expected_mtp_chunk_f32_tile(B * HV, T, slot_pad=slot_pad)}), got
    else:
        expected = _expected_mtp_row_major_tile(B * HV, T, slot_pad, mode == "capture")
        if expected is None:
            assert decode_tiles and not row_major_tiles and not chunk_tiles, got
        else:
            assert not decode_tiles and not chunk_tiles and row_major_tiles == {expected}, got
    pool.copy_(initial)
    out, _ = launch()
    torch.xpu.synchronize()

    out_ref, final_ref, _ = verify_delta_rule(
        q=q.cpu(), k=k.cpu(), v=v.cpu(), state=initial[:B].transpose(-2, -1).cpu(),
        A_log=A_log.cpu(), a=a.cpu(), dt_bias=dt_bias.cpu(), b=b.cpu(),
        scale_factor=scale, use_l2_norm=gates != "precomputed",
    )
    _assert_mtp_output_matches(out, out_ref)
    if mode == "other_slots":
        assert torch.equal(pool[:B], initial[:B]), "the read slots changed"
        _assert_states_match(pool[B:], final_ref, "final state, other slots")
    else:
        _assert_states_match(pool, final_ref, "final state")
    if slot_pad:
        padding = storage.view(slots, -1)[:, HV * V * K:]
        assert torch.isnan(padding).all(), "the slot padding was written"


@pytest.mark.parametrize("gates", _MTP_ROW_MAJOR_GATES)
@pytest.mark.parametrize("num_tokens", [4, 5, 6])
@pytest.mark.parametrize("num_k_heads, num_v_heads, batch_size",
                         [(8, 24, 171), (32, 32, 129), (16, 64, 65)])
@pytest.mark.parametrize("mode", ["commit", "inactive", "discard", "no_commit"])
def test_mtp_row_major_matches_token_major(mode, num_k_heads, num_v_heads, batch_size,
                                           num_tokens, gates):
    """The row-major kernel (64 B aligned slots) against the vectorized token-major
    tile (the same launch on slots only 32 B aligned), which sums in the same order,
    bit for bit: outputs and the whole pool (to the reference tolerances when the
    64 B slots route to the step kernel, which sums in another order; each launch
    repeated is still bit exact), at 3, 1 and 4 value heads per key head, on
    launches past the chunk form's head limit. Modes: every sequence committed in
    place; a sequence with a negative read slot; a commit to other slots with one
    negative (discarded); disable_state_update."""
    _check_row_major_matches_token_major(mode, num_k_heads, num_v_heads, batch_size,
                                         num_tokens, gates)


@pytest.mark.skipif(
    not hasattr(torch.xpu, "XPUGraph"), reason="torch.xpu graph capture unavailable"
)
@pytest.mark.parametrize("num_tokens", [2, 4, 7])
@pytest.mark.parametrize("batch_size", [1, 3])
def test_mtp_chunk_f32_graph_replay(batch_size, num_tokens):
    """The fp32 chunk-form kernel (Hv 24, precomputed gates, 24 and 72 heads; the step kernel at
    T 2 and 4 where it takes the launch, the DPAS form at T 7) captured in an XPU graph: after q,
    k, v, the gates, the state pool and the slot ids are rewritten in place, each replay matches
    verify_delta_rule on the new inputs (outputs and committed state) and an eager run bit for
    bit."""
    _skip_if_no_xpu()
    if not _C.is_xe3p():
        pytest.skip("the chunk-form MTP kernel and precomputed gates run on Xe3p only")
    torch.manual_seed(41)
    device = torch.device("xpu")
    H, HV, K, V, B, T = 8, 24, 128, 128, batch_size, num_tokens
    q, k, v, a, b, A_log, dt_bias = _mtp_inputs(B, T, H, HV, K, V, device)

    def gates():
        return (torch.exp(-torch.exp(A_log) * torch.nn.functional.softplus(a.float() + dt_bias)),
                torch.sigmoid(b.float()))

    g, beta = gates()
    slots = 2 * B
    initial = torch.randn(slots, HV, V, K, device=device) * 0.5
    read = torch.arange(B, dtype=torch.int32, device=device)
    scale = K ** -0.5

    def run(pool):
        return gated_delta_rule_mtp(
            q, k, v, pool, read, None, g, None, beta, use_fused_gdn_gating=False,
            scale=scale, disable_state_update=False, use_qk_l2norm=True,
        )

    decode_tiles, row_major_tiles, chunk_tiles = _mtp_kernel_tiles(lambda: run(initial.clone()))
    want = (_MTP_CHUNK_DPAS_TILE if _mtp_chunk_dpas_f32_takes(B * HV, T)
            else _expected_mtp_chunk_f32_tile(B * HV, T))
    assert not decode_tiles and not row_major_tiles and chunk_tiles in (
        {want}, {("StepDpas",)}), (
        f"tiles {decode_tiles}, row-major {row_major_tiles}, chunk-form {chunk_tiles}")

    side = torch.xpu.Stream()
    side.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(side):
        run(initial.clone())
    torch.xpu.current_stream().wait_stream(side)
    graph_pool = initial.clone()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph, stream=side):
        graph_out, _ = run(graph_pool)

    for step in range(2):
        if step:
            for x in (q, k, v, a, b):
                x.mul_(-0.75)
            new_g, new_beta = gates()
            g.copy_(new_g)
            beta.copy_(new_beta)
            initial.mul_(0.5)
            read.copy_(read + B)
        graph_pool.copy_(initial)
        graph.replay()
        torch.xpu.synchronize()
        eager_pool = initial.clone()
        eager_out, _ = run(eager_pool)
        torch.xpu.synchronize()

        rows = read.long()
        out_ref, final_ref, _ = verify_delta_rule(
            q=q.cpu(), k=k.cpu(), v=v.cpu(), state=initial[rows].transpose(-2, -1).cpu(),
            A_log=A_log.cpu(), a=a.cpu(), dt_bias=dt_bias.cpu(), b=b.cpu(),
            scale_factor=scale, use_l2_norm=True,
        )
        _assert_mtp_output_matches(graph_out, out_ref)
        _assert_states_match(graph_pool[rows], final_ref, f"replay {step}: committed state")
        untouched = torch.ones(slots, dtype=torch.bool, device=device)
        untouched[rows] = False
        assert torch.equal(graph_pool[untouched], initial[untouched]), (
            f"replay {step}: a slot no sequence reads changed")
        assert torch.equal(graph_out, eager_out), f"replay {step}: outputs differ from eager"
        assert torch.equal(graph_pool, eager_pool), f"replay {step}: states differ from eager"


def _check_row_major_matches_token_major(mode, num_k_heads, num_v_heads, batch_size,
                                         num_tokens, gates):
    _skip_if_no_xpu()
    if not _C.is_xe3p():
        pytest.skip("the row-major MTP kernel and precomputed gates run on Xe3p only")
    torch.manual_seed(37)
    device = torch.device("xpu")
    H, HV, K, V, B, T = num_k_heads, num_v_heads, 128, 128, batch_size, num_tokens
    q, k, v, a, b, A_log, dt_bias = _mtp_inputs(B, T, H, HV, K, V, device)
    read = torch.arange(B, dtype=torch.int32, device=device)
    extra = {"disable_state_update": mode == "no_commit"}
    if mode == "inactive":
        read[2] = -1
    elif mode == "discard":
        extra["output_state_indices"] = read + B
        extra["output_state_indices"][1] = -1
    if gates == "fused":
        gate_args = (A_log, a, dt_bias, b)
        extra["use_qk_l2norm"] = True
    else:
        extra["use_qk_l2norm"] = gates == "precomputed_l2norm"
        if not extra["use_qk_l2norm"]:
            q = torch.nn.functional.normalize(q.float(), dim=-1).to(q.dtype)
            k = torch.nn.functional.normalize(k.float(), dim=-1).to(k.dtype)
        g = torch.exp(-torch.exp(A_log) * torch.nn.functional.softplus(a.float() + dt_bias))
        gate_args = (None, g, None, torch.sigmoid(b.float()))
        extra["use_fused_gdn_gating"] = False
    initial = torch.randn(2 * B, HV, V, K, device=device) * 0.5
    # Slots that keep the launch on the token-major kernels. Only their vectorized
    # tile sums as the row-major kernel does; the launch's wave fill picks the tile.
    off_pad = _MTP_ROW_MAJOR_OFF_SLOT_PAD
    if _expected_vectorized_mtp_launch_tile(B * HV, V, T) != _DECODE_TILE_MTP_VECTORIZED:
        pytest.skip("on this device the token-major launch takes a tile other than the "
                    "vectorized one, which sums in another order")

    results = {}
    step_dpas = False
    for slot_pad in (0, off_pad):
        _, pool = _nan_padded_pool(2 * B, HV, V, K, slot_pad, device)
        pool.copy_(initial)

        def launch():
            return gated_delta_rule_mtp(q, k, v, pool, read, *gate_args, scale=K ** -0.5, **extra)

        decode_tiles, row_major_tiles, chunk_tiles = _mtp_kernel_tiles(launch)
        if chunk_tiles == {("StepDpas",)}:
            assert slot_pad == 0 and not decode_tiles and not row_major_tiles
            step_dpas = True
        else:
            assert not _mtp_chunk_f32_takes(B * HV, T, False, slot_pad) and not chunk_tiles, (
                f"chunk-form tiles {chunk_tiles}")
            if slot_pad == 0:
                assert not decode_tiles and row_major_tiles == {
                    _expected_mtp_row_major_tile(B * HV, T, slot_pad, False)}, (
                        f"tiles {decode_tiles}, row-major {row_major_tiles}")
            else:
                assert decode_tiles == {_DECODE_TILE_MTP_VECTORIZED} and not row_major_tiles, (
                    f"tiles {decode_tiles}, row-major {row_major_tiles}")
        pool.copy_(initial)
        out, _ = launch()
        torch.xpu.synchronize()
        results[slot_pad] = (out.clone(), pool.clone())
        # The same launch on the same inputs is bit exact, whichever kernel runs.
        pool.copy_(initial)
        again, _ = launch()
        torch.xpu.synchronize()
        assert torch.equal(again, results[slot_pad][0]), "a repeated launch changed the outputs"
        assert torch.equal(pool, results[slot_pad][1]), "a repeated launch changed the states"

    (out, pool), (out_ref, pool_ref) = results[0], results[off_pad]
    assert out.float().abs().max() > 1e-2, "the outputs are too small to tell a wrong result"
    if step_dpas:
        # Another kernel on the 64 B slots sums in another order: it matches the
        # token-major kernels to the reference tolerances, not bit for bit.
        _assert_mtp_output_matches(out, out_ref.float().cpu())
        _assert_close_large_tensor(
            pool.float().cpu(), pool_ref.float().cpu(), atol=_FP32_STATE_TOL,
            rtol=_FP32_STATE_TOL, msg="states against the token-major kernels")
    else:
        assert torch.equal(out, out_ref), "outputs differ from the token-major kernels"
        assert torch.equal(pool, pool_ref), "states differ from the token-major kernels"
    if mode == "commit":
        assert not torch.equal(pool[:B], initial[:B]), "no state was committed"
    elif mode == "no_commit":
        assert torch.equal(pool, initial), "disable_state_update wrote a state"
    elif mode == "inactive":
        assert torch.equal(pool[2], initial[2]), "the inactive sequence's slot changed"
        assert not out[2].any(), "the inactive sequence's outputs are not zero"
    else:
        assert torch.equal(pool[:B], initial[:B]), "the read slots changed"
        assert torch.equal(pool[B + 1], initial[B + 1]), "the discarded commit was written"
        assert not torch.equal(pool[B], initial[B]), "no state was committed"


@pytest.mark.parametrize("gates", ["fused", "precomputed"])
@pytest.mark.parametrize("num_tokens", [2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("mode", ["commit", "inactive", "discard", "no_commit"])
# (B, Hv, Hk): 48 heads at 3 and at 1 value heads per key head (the K-split tile on a
# committing launch), 49 heads just past its limit, and 96 heads.
@pytest.mark.parametrize("batch_size, num_v_heads, num_k_heads",
                         [(2, 24, 8), (3, 16, 16), (7, 7, 7), (4, 24, 8)])
# Slots 64 B aligned (the line-store tile at 4 tokens past the K-split limit) and only 32 B.
@pytest.mark.parametrize("slot_pad", [0, _MTP_ROW_MAJOR_OFF_SLOT_PAD])
def test_mtp_chunk_f32_matches_reference(batch_size, num_v_heads, num_k_heads, mode,
                                         num_tokens, gates, slot_pad):
    """The fp32 chunk-form MTP kernel (K = V = 128), on both
    sides of the K-split tile's head limit (at 7 tokens on 64 B aligned slots, the DPAS
    chunk form instead): the kernel the profiler names, then the
    outputs and the whole pool against verify_delta_rule. Modes: every sequence
    committed in place; a sequence with a negative read slot (zero outputs, no state
    write); a commit to other slots with one negative (discarded);
    disable_state_update."""
    _skip_if_no_xpu()
    if not _C.is_xe3p():
        pytest.skip("the chunk-form MTP kernel and precomputed gates run on Xe3p only")
    torch.manual_seed(41)
    device = torch.device("xpu")
    H, HV, K, V, B, T = num_k_heads, num_v_heads, 128, 128, batch_size, num_tokens
    q, k, v, a, b, A_log, dt_bias = _mtp_inputs(B, T, H, HV, K, V, device)
    read = torch.arange(B, dtype=torch.int32, device=device)
    write = read
    extra = {"disable_state_update": mode == "no_commit"}
    inactive = min(2, B - 1)
    if mode == "inactive":
        read[inactive] = -1
    elif mode == "discard":
        write = read + B
        write[1] = -1
        extra["output_state_indices"] = write
    if gates == "fused":
        gate_args = (A_log, a, dt_bias, b)
        extra["use_qk_l2norm"] = True
    else:
        q = torch.nn.functional.normalize(q.float(), dim=-1).to(q.dtype)
        k = torch.nn.functional.normalize(k.float(), dim=-1).to(k.dtype)
        g = torch.exp(-torch.exp(A_log) * torch.nn.functional.softplus(a.float() + dt_bias))
        gate_args = (None, g, None, torch.sigmoid(b.float()))
        extra["use_fused_gdn_gating"] = False
    _, pool = _nan_padded_pool(2 * B, HV, V, K, slot_pad, device)
    initial = pool.clone()

    def launch():
        return gated_delta_rule_mtp(q, k, v, pool, read, *gate_args, scale=K ** -0.5, **extra)

    decode_tiles, row_major_tiles, chunk_tiles = _mtp_kernel_tiles(launch)
    want = (_MTP_CHUNK_DPAS_TILE if _mtp_chunk_dpas_f32_takes(B * HV, T, slot_pad)
            else _expected_mtp_chunk_f32_tile(B * HV, T, mode == "no_commit", slot_pad))
    assert not decode_tiles and not row_major_tiles and chunk_tiles in (
        {want}, {("StepDpas",)}), (
        f"tiles {decode_tiles}, row-major {row_major_tiles}, chunk-form {chunk_tiles}")
    pool.copy_(initial)
    out, _ = launch()
    torch.xpu.synchronize()

    active = [s for s in range(B) if int(read[s]) >= 0]
    out_ref, final_ref, _ = verify_delta_rule(
        q=q[active].cpu(), k=k[active].cpu(), v=v[active].cpu(),
        state=initial[active].transpose(-2, -1).cpu(),
        A_log=A_log.cpu(), a=a[active].cpu(), dt_bias=dt_bias.cpu(), b=b[active].cpu(),
        scale_factor=K ** -0.5, use_l2_norm=gates == "fused",
    )
    _assert_mtp_output_matches(out[active], out_ref)
    for i, s in enumerate(active):
        slot = int(write[s])
        if mode != "no_commit" and slot >= 0:
            _assert_states_match(pool[slot], final_ref[i], f"final state, sequence {s}")
    written = {int(write[s]) for s in active} if mode != "no_commit" else set()
    for slot in range(2 * B):
        if slot not in written:
            assert torch.equal(pool[slot], initial[slot]), f"slot {slot} changed"
    if mode == "inactive":
        assert not out[inactive].any(), "the inactive sequence's outputs are not zero"


_SP = SCOPE_PARAMS["test_mtp_chunk_f32_dpas_matches_reference"]


@pytest.mark.parametrize("gates", _SP["gates"])
@pytest.mark.parametrize("state_scale", _SP["state_scale"])
@pytest.mark.parametrize("batch_size, num_tokens, slot_pad", _SP["batch_size, num_tokens, slot_pad"])
def test_mtp_chunk_f32_dpas_matches_reference(batch_size, num_tokens, slot_pad, state_scale, gates):
    """The fp32 chunk form on DPAS (K = V = 128, Hv 24): which launches take it (T 7 on few
    heads, 64 B aligned slots) and, on every launch, the outputs and the committed pool against
    verify_delta_rule. A state 40 times larger makes the projections cancel against v, so a
    state operand rounded too coarsely shows."""
    _skip_unless_xe3p()
    torch.manual_seed(53)
    device = torch.device("xpu")
    H, HV, K, V, B, T = 8, 24, 128, 128, batch_size, num_tokens
    q, k, v, a, b, A_log, dt_bias = _mtp_inputs(B, T, H, HV, K, V, device)
    read = torch.arange(B, dtype=torch.int32, device=device)
    extra = {"disable_state_update": False}
    if gates == "fused":
        gate_args = (A_log, a, dt_bias, b)
        extra["use_qk_l2norm"] = True
    else:
        q = torch.nn.functional.normalize(q.float(), dim=-1).to(q.dtype)
        k = torch.nn.functional.normalize(k.float(), dim=-1).to(k.dtype)
        g = torch.exp(-torch.exp(A_log) * torch.nn.functional.softplus(a.float() + dt_bias))
        gate_args = (None, g, None, torch.sigmoid(b.float()))
        extra["use_fused_gdn_gating"] = False
    _, pool = _nan_padded_pool(B, HV, V, K, slot_pad, device)
    pool.mul_(state_scale / 0.5)
    initial = pool.clone()

    def launch():
        return gated_delta_rule_mtp(q, k, v, pool, read, *gate_args, scale=K ** -0.5, **extra)

    # Every recurrent kernel, not just the two chunk forms: with a narrower filter a routing
    # regression onto the token-major or row-major kernel leaves `names` empty and skips here
    # instead of failing.
    names, _ = profiled_kernel_names(launch, "RecurrentGdnKernel", "MtpRowMajorKernel",
                                     "MtpChunkF32Kernel", _MTP_CHUNK_DPAS_KERNEL)
    if not names:
        pytest.skip("the profiler records no XPU kernel names in this build")
    on_dpas = {n for n in names if _MTP_CHUNK_DPAS_KERNEL in n}
    assert bool(on_dpas) == _mtp_chunk_dpas_f32_takes(B * HV, T, slot_pad), sorted(names)
    pool.copy_(initial)
    out, _ = launch()
    torch.xpu.synchronize()

    out_ref, final_ref, _ = verify_delta_rule(
        q=q.cpu(), k=k.cpu(), v=v.cpu(), state=initial.transpose(-2, -1).cpu(),
        A_log=A_log.cpu(), a=a.cpu(), dt_bias=dt_bias.cpu(), b=b.cpu(),
        scale_factor=K ** -0.5, use_l2_norm=gates == "fused",
    )
    _assert_mtp_output_matches(out, out_ref)
    scale = state_scale / 0.5
    _assert_close_large_tensor(
        pool.float().cpu(), final_ref.transpose(-2, -1), atol=_FP32_STATE_TOL * scale,
        rtol=_FP32_STATE_TOL, msg="final state")


# How much of the vector chunk form's own error the DPAS form may add, on the outputs and on the
# committed state. The error both forms share comes from the bf16 q / k / v inputs, not from the
# state operands, so an absolute bound would track the inputs' scale instead of the readout.
_DPAS_F32_ERROR_MARGIN = 1.15
# The committed state's bound per state scale. W enters the update in three parts (~24 bits);
# S0 enters P = S0 [k; q] in two truncated ones (~15 bits): P's error grows with |S0| and reaches
# the state through w, so the committed state carries more error than the vector form's, the
# more the larger the state.
_DPAS_F32_STATE_MARGIN = {0.5: 1.5, 20.0: 4.0}


def _mtp_fp64_errors(batch_size, num_tokens, state_scale, device):
    """Max abs errors of the outputs and of the committed state of one fp32-state MTP launch
    against an fp64 CPU reference, on the DPAS chunk form (64 B aligned slots) and on the vector
    chunk form (32 B aligned slots), from the same inputs and initial state.
    Returns {form: (output error, state error)}; the profiler names which kernel ran each form."""
    torch.manual_seed(53)
    H, HV, K, V, B, T = 8, 24, 128, 128, batch_size, num_tokens
    q, k, v, a, b, A_log, dt_bias = _mtp_inputs(B, T, H, HV, K, V, device)
    read = torch.arange(B, dtype=torch.int32, device=device)
    initial = torch.randn(B, HV, V, K, device=device) * state_scale

    out_ref, final_ref, _ = verify_delta_rule(
        q=q.cpu().double(), k=k.cpu().double(), v=v.cpu().double(),
        state=initial.transpose(-2, -1).cpu().double(),
        A_log=A_log.cpu().double(), a=a.cpu().double(),
        dt_bias=dt_bias.cpu().double(), b=b.cpu().double(),
        scale_factor=K ** -0.5, use_l2_norm=True,
        state_dtype=torch.float64, compute_dtype=torch.float64,
    )
    state_ref = final_ref.transpose(-2, -1).double()
    # Not an all-zero reference, which would make the ratios meaningless.
    assert out_ref.abs().max() > 0.01, "the reference output is too small to bound an error against"

    errors = {}
    for form, slot_pad in (("dpas", 0), ("vector", _MTP_ROW_MAJOR_OFF_SLOT_PAD)):
        assert (form == "dpas") == _mtp_chunk_dpas_f32_takes(B * HV, T, slot_pad)
        _, pool = _nan_padded_pool(B, HV, V, K, slot_pad, device)

        def launch():
            return gated_delta_rule_mtp(
                q, k, v, pool, read, A_log, a, dt_bias, b, scale=K ** -0.5,
                disable_state_update=False, use_qk_l2norm=True)

        # The profiled launch commits its state; the measured one starts again from initial.
        pool.copy_(initial)
        decode_tiles, row_major_tiles, chunk_tiles = _mtp_kernel_tiles(launch)
        want = _MTP_CHUNK_DPAS_TILE if form == "dpas" else _expected_mtp_chunk_f32_tile(
            B * HV, T, slot_pad=slot_pad)
        assert not decode_tiles and not row_major_tiles and chunk_tiles == {want}, (
            f"{form}: tiles {decode_tiles}, row-major {row_major_tiles}, chunk-form {chunk_tiles}")
        pool.copy_(initial)
        out, _ = launch()
        torch.xpu.synchronize()
        got = out.float().cpu().double()
        out_err = (got - out_ref.reshape(got.shape).double()).abs().max().item()
        state_err = (pool.cpu().double() - state_ref).abs().max().item()
        errors[form] = (out_err, state_err)
    return errors


@pytest.mark.parametrize("state_scale", [0.5, 20.0])
@pytest.mark.parametrize("num_tokens, batch_size", [(7, 1), (7, 4), (7, 5)])
def test_mtp_chunk_f32_dpas_error_vs_fp64(num_tokens, batch_size, state_scale):
    """What the DPAS chunk form's split bf16 operands (S0 in P ~15 bits, W ~24) cost against
    the vector chunk form's fp32 ones (24): both forms in this build on the same launch and inputs
    (only the slot alignment picks the form), the outputs and the committed state each against an
    fp64 CPU reference. Which form takes each launch is asserted by
    test_mtp_chunk_f32_dpas_matches_reference. A state 40 times larger makes the projections
    cancel against v, where a state operand rounded too coarsely shows."""
    _skip_unless_xe3p()
    errors = _mtp_fp64_errors(batch_size, num_tokens, state_scale, torch.device("xpu"))
    (dpas_out, dpas_state), (vec_out, vec_state) = errors["dpas"], errors["vector"]
    assert dpas_out <= vec_out * _DPAS_F32_ERROR_MARGIN, (
        f"the DPAS form's max abs output error {dpas_out:.3e} is over {_DPAS_F32_ERROR_MARGIN} x "
        f"the vector form's {vec_out:.3e}")
    margin = _DPAS_F32_STATE_MARGIN[state_scale]
    assert dpas_state <= vec_state * margin, (
        f"the DPAS form's max abs committed-state error {dpas_state:.3e} is over {margin} x "
        f"the vector form's {vec_state:.3e}")


@pytest.mark.parametrize("num_tokens", [7])
@pytest.mark.parametrize("mode", ["commit", "inactive", "discard", "no_commit"])
def test_mtp_chunk_f32_dpas_matches_vector_form(mode, num_tokens):
    """The fp32 DPAS chunk form against the fp32 vector chunk form on the same launch, over the
    commit boundaries: every sequence committed in place; a sequence with a negative read slot; a
    commit to other slots with one of them negative (discarded); disable_state_update. Only the
    slot alignment differs between the two runs -- the DPAS form needs 64 B aligned slots, the
    vector form takes 32 B -- so the vector form is the reference on the same inputs. The two do
    not agree bit for bit (bf16 hi + lo operands against fp32 FMAs), so the outputs and the pool
    carry the MTP tolerances, while the slots a launch must not write are checked exactly. B 4
    at Hv 24 is 96 heads, inside the DPAS form's limit."""
    _skip_unless_xe3p()
    torch.manual_seed(37)
    device = torch.device("xpu")
    H, HV, K, V, B, T = 8, 24, 128, 128, 4, num_tokens
    q, k, v, a, b, A_log, dt_bias = _mtp_inputs(B, T, H, HV, K, V, device)
    read = torch.arange(B, dtype=torch.int32, device=device)
    extra = {"disable_state_update": mode == "no_commit", "use_qk_l2norm": True}
    if mode == "inactive":
        read[2] = -1
    elif mode == "discard":
        extra["output_state_indices"] = read + B
        extra["output_state_indices"][1] = -1
    initial = torch.randn(2 * B, HV, V, K, device=device) * 0.5

    results = {}
    for slot_pad in (0, _MTP_ROW_MAJOR_OFF_SLOT_PAD):
        storage, pool = _nan_padded_pool(2 * B, HV, V, K, slot_pad, device)
        pool.copy_(initial)

        def launch():
            return gated_delta_rule_mtp(q, k, v, pool, read, A_log, a, dt_bias, b,
                                        scale=K ** -0.5, **extra)

        decode_tiles, row_major_tiles, chunk_tiles = _mtp_kernel_tiles(launch)
        want = _MTP_CHUNK_DPAS_TILE if slot_pad == 0 else _expected_mtp_chunk_f32_tile(
            B * HV, T, extra["disable_state_update"], slot_pad)
        assert not decode_tiles and not row_major_tiles and chunk_tiles == {want}, (
            f"slot_pad {slot_pad}: tiles {decode_tiles}, row-major {row_major_tiles}, "
            f"chunk-form {chunk_tiles}")
        assert (slot_pad == 0) == _mtp_chunk_dpas_f32_takes(B * HV, T, slot_pad)
        pool.copy_(initial)
        out, _ = launch()
        torch.xpu.synchronize()
        results[slot_pad] = (out.clone(), pool.clone())
        if slot_pad:
            padding = storage.view(2 * B, -1)[:, HV * V * K:]
            assert torch.isnan(padding).all(), "the slot padding was written"

    (out, pool), (out_ref, pool_ref) = results[0], results[_MTP_ROW_MAJOR_OFF_SLOT_PAD]
    if mode == "inactive":
        assert not out[2].any(), "the inactive sequence's outputs are not zero"
    _assert_mtp_output_matches(out, out_ref.float().cpu())
    _assert_close_large_tensor(pool.cpu(), pool_ref.cpu(), atol=_FP32_STATE_TOL,
                              rtol=_FP32_STATE_TOL,
                              msg=f"{mode}: committed pool vs the vector form")
    if mode == "no_commit":
        assert torch.equal(pool, initial), "disable_state_update wrote the pool"
    elif mode in ("commit", "inactive"):
        # In place: only the active read slots are written; slots B .. 2B - 1 are no one's, and
        # the inactive sequence (read slot -1) writes nothing.
        untouched = torch.ones(2 * B, dtype=torch.bool, device=device)
        untouched[read[read >= 0].long()] = False
        assert torch.equal(pool[untouched], initial[untouched]), (
            "a slot that is no commit destination changed")
    elif mode == "discard":
        # Only the non-negative output_state_indices are written: the read slots are not
        # destinations, and the sequence whose destination is -1 is dropped.
        dest = extra["output_state_indices"]
        untouched = torch.ones(2 * B, dtype=torch.bool, device=device)
        untouched[dest[dest >= 0].long()] = False
        assert torch.equal(pool[untouched], initial[untouched]), (
            "a slot that is no commit destination changed")


@pytest.mark.parametrize("head_size", [32, 128])
def test_mtp_single_token_matches_decode(head_size):
    """MTP at T 1 against decode on the same inputs: the fp32 state to a few
    ulp and the bf16 output to one ulp (MTP prefetches and activates the gates
    ahead of the update, so the compiler may contract them differently, and an
    ulp-level state difference can flip the rounding of an output element).

    B * Hv 6 is at most the small-tile head count, so MTP takes decode's small
    tile (at 512 GRF on so few heads, decode's at 128), and at K 128 decode's
    hinted fp32 state messages too."""
    _skip_if_no_xpu()
    if not _C.is_xe3p():
        pytest.skip("decode and MTP share one kernel only on Xe3p")
    torch.manual_seed(23)
    device = torch.device("xpu")
    B, H, HV, K, V = 3, 1, 2, head_size, 32
    assert B * HV <= _MTP_SMALL_TILE_MAX_HEADS
    q, k, v, a, b, A_log, dt_bias = _mtp_inputs(B, 1, H, HV, K, V, device)
    _, pool_decode = _nan_padded_pool(B, HV, V, K, 0, device)
    before = pool_decode.clone()
    pool_mtp = pool_decode.clone()
    read = torch.arange(B, dtype=torch.int32, device=device)
    scale = K ** -0.5

    out_decode, _ = gated_delta_rule_decode(
        q, k, v, None, A_log, a, dt_bias, b, scale=scale, use_qk_l2norm=True,
        initial_state=pool_decode, initial_state_indices=read,
    )
    out_mtp, _ = gated_delta_rule_mtp(
        q, k, v, pool_mtp, read, A_log, a, dt_bias, b, scale=scale,
        disable_state_update=False, use_qk_l2norm=True,
    )
    torch.xpu.synchronize()

    out_ref, final_ref, _ = verify_delta_rule(
        q=q.cpu(), k=k.cpu(), v=v.cpu(), state=before.transpose(-2, -1).cpu(),
        A_log=A_log.cpu(), a=a.cpu(), dt_bias=dt_bias.cpu(), b=b.cpu(),
        scale_factor=scale, use_l2_norm=True,
    )
    _assert_mtp_output_matches(out_decode, out_ref)
    _assert_states_match(pool_decode, final_ref, "decode state")
    out_rel_tol = torch.finfo(out_decode.dtype).eps  # one bf16 ulp
    out_abs_tol = 1e-6  # outputs that round to near zero
    # Written as not (diff <= tol) so a NaN counts as a mismatch.
    out_mismatch = ~(
        (out_mtp.float() - out_decode.float()).abs()
        <= out_rel_tol * out_decode.float().abs() + out_abs_tol
    )
    assert not out_mismatch.any(), (
        f"MTP T 1 output differs from decode in {int(out_mismatch.sum())} of "
        f"{out_mismatch.numel()} elements"
    )
    state_rel_tol = 1e-6  # a few fp32 ulp
    mismatch = ~((pool_mtp - pool_decode).abs() <= state_rel_tol * pool_decode.abs().clamp(min=1.0))
    assert not mismatch.any(), (
        f"MTP T 1 state differs from decode in {int(mismatch.sum())} of {mismatch.numel()} elements")


_SP = SCOPE_PARAMS["test_mtp_varlen_matches_rectangular"]


@pytest.mark.parametrize("dtype", _SP["dtype"])
@pytest.mark.parametrize("use_qk_l2norm", _SP["use_qk_l2norm"])
def test_mtp_varlen_matches_rectangular(dtype, use_qk_l2norm):
    """Packed variable-length (cu_seqlens) mode must match per-sequence
    rectangular calls token-for-token, including per-token checkpoint writes.
    Xe3p rejects fp16."""
    _skip_if_no_xpu()
    with _expect_xe3p_rejection(32, dtype=dtype, num_tokens=4):
        _mtp_varlen_matches_rectangular(dtype, use_qk_l2norm)


def _mtp_varlen_matches_rectangular(dtype, use_qk_l2norm):
    torch.manual_seed(3)
    device = torch.device("xpu")
    H, HV, K, V = 2, 4, 32, 32
    seq_lens = [1, 3, 2, 4]
    B = len(seq_lens)
    T_max = max(seq_lens)
    total = sum(seq_lens)
    cu = torch.tensor(
        [0, *torch.tensor(seq_lens).cumsum(0).tolist()],
        dtype=torch.int32, device=device,
    )
    scale = 1.0 / math.sqrt(K)

    # Packed token tensors carry a leading batch of 1.
    q = torch.randn(1, total, H, K, dtype=dtype, device=device) * 0.1
    k = torch.randn(1, total, H, K, dtype=dtype, device=device) * 0.1
    v = torch.randn(1, total, HV, V, dtype=dtype, device=device) * 0.1
    a = torch.randn(1, total, HV, dtype=dtype, device=device) * 0.1
    b = torch.randn(1, total, HV, dtype=dtype, device=device) * 0.1
    A_log = torch.randn(HV, dtype=torch.float32, device=device) * 0.1
    dt_bias = torch.randn(HV, dtype=torch.float32, device=device) * 0.1

    # Distinct pool slots: 0..B-1 are per-sequence initial states, the rest are
    # per-token checkpoint destinations (row-major [B, T_max]).
    pool_size = B + B * T_max + 4
    pool = torch.randn(pool_size, HV, V, K, dtype=torch.float32, device=device) * 0.01
    init_indices = torch.arange(B, dtype=torch.int32, device=device)
    step_indices = (
        B + torch.arange(B * T_max, dtype=torch.int32, device=device)
    ).reshape(B, T_max).contiguous()

    # Varlen run (packed).
    pool_varlen = pool.clone()
    out_varlen, _ = gated_delta_rule_mtp(
        q=q, k=k, v=v,
        initial_state=pool_varlen,
        initial_state_indices=init_indices,
        A_log=A_log, a=a, dt_bias=dt_bias, b=b,
        scale=scale,
        ssm_state_indices=step_indices,
        cu_seqlens=cu,
        disable_state_update=True,
        use_qk_l2norm=use_qk_l2norm,
    )
    assert out_varlen.shape == (1, total, HV, V)

    # Reference: per-sequence rectangular calls with T = seq_len.
    for i, sl in enumerate(seq_lens):
        bos = int(cu[i])
        pool_ref = pool.clone()
        out_ref, _ = gated_delta_rule_mtp(
            q=q[:, bos:bos + sl].contiguous(),
            k=k[:, bos:bos + sl].contiguous(),
            v=v[:, bos:bos + sl].contiguous(),
            initial_state=pool_ref,
            initial_state_indices=init_indices[i:i + 1].contiguous(),
            A_log=A_log,
            a=a[:, bos:bos + sl].contiguous(),
            dt_bias=dt_bias,
            b=b[:, bos:bos + sl].contiguous(),
            scale=scale,
            ssm_state_indices=step_indices[i:i + 1, :sl].contiguous(),
            disable_state_update=True,
            use_qk_l2norm=use_qk_l2norm,
        )
        torch.testing.assert_close(
            out_varlen[:, bos:bos + sl].float(),
            out_ref.float(),
            atol=1e-2, rtol=1e-2,
            msg=f"varlen output mismatch for seq {i} (len={sl})",
        )
        # Per-token checkpoint writes must land at the same pool slots.
        for t in range(sl):
            slot = int(step_indices[i, t])
            torch.testing.assert_close(
                pool_varlen[slot], pool_ref[slot], atol=1e-2, rtol=1e-2,
            )


_SP = SCOPE_PARAMS["test_verify_kernel_mtp"]


@pytest.mark.parametrize(
    "cache_intermediate_states", _SP["cache_intermediate_states"]
)
@pytest.mark.parametrize("beta", _SP["beta"])
@pytest.mark.parametrize("alpha", _SP["alpha"])
@pytest.mark.parametrize("scale", _SP["scale"])
@pytest.mark.parametrize("seq_len", _SP["seq_len"])
@pytest.mark.parametrize("head_size", _SP["head_size"])
@pytest.mark.parametrize(
    "num_q_heads, num_k_heads, num_v_heads",
    _SP["num_q_heads, num_k_heads, num_v_heads"],
)
@pytest.mark.parametrize("batch_size", _SP["batch_size"])
@pytest.mark.parametrize("dtype", _SP["dtype"])
def test_verify_kernel_mtp(
    dtype: str,
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    head_size: int,
    batch_size: int,
    seq_len: int,
    scale: float | str,
    alpha: bool,
    beta: bool,
    cache_intermediate_states: bool,
    seed: int = int(os.environ.get("SEED", "0")),
):
    scale_val = 1.0 / math.sqrt(head_size) if scale == "auto" else scale
    with _expect_xe3p_rejection(head_size, num_tokens=seq_len):
        _test_verify_kernel_mtp(
            dtype, batch_size, num_q_heads, num_k_heads, num_v_heads,
            head_size, seq_len, scale_val, alpha, beta,
            cache_intermediate_states, seed=seed,
        )


# ============================================================================
# Comprehensive MTP test (production config)
# ============================================================================


_SP = SCOPE_PARAMS["test_mtp_fp32_state_with_cache_and_state_update"]


@pytest.mark.parametrize("seq_len", _SP["seq_len"])
@pytest.mark.parametrize("batch_size", _SP["batch_size"])
@pytest.mark.parametrize("dtype", _SP["dtype"])
def test_mtp_fp32_state_with_cache_and_state_update(
    dtype: str,
    batch_size: int,
    seq_len: int,
    seed: int = int(os.environ.get("SEED", "0")),
):
    """Comprehensive MTP test: FP32 state, cache ON, state update ON."""
    # The FP32 intermediate-states buffer is [batch, seq, 32, 128, 128] and
    # grows to multiple GB for large batch sizes (e.g. ~8.6 GB at batch=512),
    # which is slow and can OOM the device. Skip those heavy configurations.
    num_v_heads, head_size = 32, 128
    buffer_bytes = batch_size * seq_len * num_v_heads * head_size * head_size * 4
    if buffer_bytes > (2 * 1024**3):
        pytest.skip(
            f"skipping slow/large MTP config "
            f"(batch_size={batch_size}, seq_len={seq_len}, "
            f"intermediate buffer ~{buffer_bytes / 1024**3:.1f} GiB)"
        )
    scale_val = 1.0 / math.sqrt(128)
    _test_verify_kernel_mtp(
        dtype=dtype,
        batch_size=batch_size,
        num_q_heads=16,
        num_k_heads=16,
        num_v_heads=32,
        head_size=128,
        seq_len=seq_len,
        scale=scale_val,
        alpha=True,
        beta=True,
        cache_intermediate_states=True,
        disable_state_update=False,
        seed=seed,
    )


@pytest.mark.parametrize("use_qk_l2norm", [True, False])
@pytest.mark.parametrize("capture", ["none", "scatter"])
@pytest.mark.parametrize("state_dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("H, HV", [(16, 32), (8, 24)])
@pytest.mark.parametrize("num_tokens", [2, 4])
@pytest.mark.parametrize("batch_size", [1, 5])
def test_mtp_precomputed_gates(batch_size, num_tokens, H, HV, state_dtype, capture, use_qk_l2norm):
    """use_fused_gdn_gating=False: a and b carry the float32 g (exp space) and
    beta, A_log and dt_bias are None. Every token's output and the committed
    final state match the reference (and the per-token states, when captured);
    only the final state is written without a capture. B 1 keeps a capture
    launch at most 32 heads, B 5 above."""
    _skip_if_no_xpu()
    torch.manual_seed(13)
    device = torch.device("xpu")
    dtype, sdtype = torch.bfloat16, getattr(torch, state_dtype)
    B, T, K, V = batch_size, num_tokens, 128, 128
    q = torch.randn(B, T, H, K, dtype=dtype, device=device)
    k = torch.randn(B, T, H, K, dtype=dtype, device=device)
    if not use_qk_l2norm:                   # the caller normalizes q/k
        q = torch.nn.functional.normalize(q.float(), dim=-1).to(dtype)
        k = torch.nn.functional.normalize(k.float(), dim=-1).to(dtype)
    v = torch.randn(B, T, HV, V, dtype=dtype, device=device)
    a = torch.randn(B, T, HV, dtype=dtype, device=device) * 0.1
    b = torch.randn(B, T, HV, dtype=dtype, device=device)
    A_log = torch.randn(HV, device=device) * 0.1
    dt_bias = torch.randn(HV, device=device) * 0.1
    g = torch.exp(-torch.exp(A_log) * torch.nn.functional.softplus(a.float() + dt_bias))
    beta = torch.sigmoid(b.float())
    read = torch.arange(B, dtype=torch.int32, device=device)
    final = read + B
    steps = (2 * B + torch.arange(B * T, dtype=torch.int32, device=device)).view(B, T)
    pool0 = (torch.randn(2 * B + B * T, HV, V, K, device=device) * 0.1).to(sdtype)
    pool = pool0.clone()
    kwargs = dict(scale=K ** -0.5, use_qk_l2norm=use_qk_l2norm, disable_state_update=False,
                  output_state_indices=final, ssm_state_indices=steps if capture == "scatter" else None)
    if not _C.is_xe3p():
        with pytest.raises(RuntimeError, match="run on Xe3p only"):
            gated_delta_rule_mtp(q, k, v, pool, read, None, g, None, beta,
                                 use_fused_gdn_gating=False, **kwargs)
        return
    out, _ = gated_delta_rule_mtp(q, k, v, pool, read, None, g, None, beta,
                                  use_fused_gdn_gating=False, **kwargs)
    torch.xpu.synchronize()
    ref_o, _, ref_steps = verify_delta_rule(
        q=q.cpu(), k=k.cpu(), v=v.cpu(),
        state=pool0[:B].float().transpose(-2, -1).contiguous().cpu(),
        A_log=A_log.cpu(), a=a.cpu(), dt_bias=dt_bias.cpu(), b=b.cpu(),
        scale_factor=K ** -0.5, use_l2_norm=use_qk_l2norm, cache_intermediate_states=True,
    )
    ref_steps = ref_steps.transpose(-2, -1)            # [B, T, HV, V, K]
    tol = 5e-3 if sdtype is torch.float32 else 2e-2
    torch.testing.assert_close(out.float().cpu(), ref_o.float(), atol=5e-3, rtol=1e-2)
    torch.testing.assert_close(pool[final.long()].float().cpu(), ref_steps[:, -1], atol=tol, rtol=tol)
    assert torch.equal(pool[:B], pool0[:B]), "a read slot was written"
    if capture == "scatter":
        torch.testing.assert_close(pool[steps.long()].float().cpu(), ref_steps, atol=tol, rtol=tol)
    else:
        assert torch.equal(pool[2 * B:], pool0[2 * B:]), "a state other than the final one was written"
    # The fused path on the same raw projections gives the same result.
    fused_pool = pool0.clone()
    fused_out, _ = gated_delta_rule_mtp(q, k, v, fused_pool, read, A_log, a, dt_bias, b, **kwargs)
    torch.testing.assert_close(out, fused_out, atol=5e-3, rtol=5e-3)
    torch.testing.assert_close(pool.float(), fused_pool.float(), atol=tol, rtol=tol)


_BF16_ROUNDS_CASES = [
    (1, 32, 4, 0),    # 32 heads: the four-row sliced tile
    (4, 32, 4, 0),    # 128 heads: the eight-row sliced tile
    (16, 32, 4, 0),   # 512 heads, four tokens: the vectorized tile
    (6, 32, 4, 0),    # 192 heads, four tokens: the vectorized tile, with capture too
    (16, 32, 2, 0),   # 512 heads, two tokens: the eight-row sliced tile
    (16, 32, 6, 0),   # 512 heads, six tokens: the eight-row tile; commit: a partial eight-token chunk
    (16, 32, 8, 0),   # 512 heads, eight tokens: the eight-row tile; commit: a full eight-token chunk
    (16, 32, 4, 8),   # 16 B aligned slots: still one d32x4 per lane row slice
    (16, 32, 4, 3),   # unaligned slots: 2-byte accesses
]
if get_test_scope() == "ci":
    # One CI process per case: the four-token launch of 512 heads, which saving per-token
    # states ("scatter") sends to the eight-row tile and a committing one to the chunk form.
    _BF16_ROUNDS_CASES = [(16, 32, 4, 0)]


@pytest.mark.parametrize("capture", ["scatter", "commit"])
@pytest.mark.parametrize("batch_size, num_v_heads, num_tokens, slot_pad", _BF16_ROUNDS_CASES)
def test_mtp_bf16_state_rounds_at_each_store(batch_size, num_v_heads, num_tokens, slot_pad, capture):
    """A bf16 pool is rounded only where a state is stored, on every path of the
    K=128 kernels (with 64 B aligned slots the commit takes the chunk form, so
    the tile notes on the cases are for "scatter"): vLLM's verify (a state per
    token into its slot, no commit) and a commit to the read slot. The output
    equals the run from the same values held as fp32 and matches
    verify_delta_rule; every stored state is the fp32 run's state rounded to bf16.
    Slots no store targets and the padding stay untouched."""
    _skip_if_no_xpu()
    torch.manual_seed(17)
    device = torch.device("xpu")
    dtype = torch.bfloat16
    B, T, H, HV, K = batch_size, num_tokens, 16, num_v_heads, 128
    q = torch.randn(1, B * T, H, K, dtype=dtype, device=device)
    k = torch.randn(1, B * T, H, K, dtype=dtype, device=device)
    v = torch.randn(1, B * T, HV, K, dtype=dtype, device=device)
    a = torch.randn(1, B * T, HV, dtype=dtype, device=device) * 0.1
    b = torch.randn(1, B * T, HV, dtype=dtype, device=device)
    A_log = torch.randn(HV, device=device) * 0.1
    dt_bias = torch.randn(HV, device=device) * 0.1
    cu = torch.arange(0, B * T + 1, T, dtype=torch.int32, device=device)
    slots = B * (T + 1)
    read = torch.arange(B, dtype=torch.int32, device=device)
    steps = (B + torch.arange(B * T, dtype=torch.int32, device=device)).view(B, T).contiguous()
    slot = HV * K * K
    scale = K ** -0.5

    def run(sdtype, values, pad):
        storage = torch.full((slots * (slot + pad),), float("nan"), dtype=sdtype, device=device)
        pool = storage.as_strided((slots, HV, K, K), (slot + pad, K * K, K, 1))
        pool.copy_(values)
        if capture == "scatter":   # varlen, as vLLM calls it
            out, _ = gated_delta_rule_mtp(
                q, k, v, pool, read, A_log, a, dt_bias, b, scale=scale, cu_seqlens=cu,
                ssm_state_indices=steps, disable_state_update=True, use_qk_l2norm=True,
            )
        else:                      # rectangular [B, T, ...], committed to the read slot
            out, _ = gated_delta_rule_mtp(
                q.view(B, T, H, K), k.view(B, T, H, K), v.view(B, T, HV, K), pool, read, A_log,
                a.view(B, T, HV), dt_bias, b.view(B, T, HV), scale=scale,
                disable_state_update=False, use_qk_l2norm=True,
            )
        torch.xpu.synchronize()
        return storage, pool, out.float()

    initial = (torch.randn(slots, HV, K, K, device=device) * 0.5).to(dtype)
    step_names, (storage, pool, out_bf16) = profiled_kernel_names(
        lambda: run(dtype, initial, slot_pad), "GdnStepDpasKernel")
    # The float32 run on an unpadded pool, from the same values: only the bf16 layout is under test.
    _, pool_fp32, out_fp32 = run(torch.float32, initial.float(), 0)
    # The fp32 run is this test's reference: the output is one bf16 rounding step from it.
    one_step = dict(rtol=2 ** -7, atol=1e-6)
    torch.testing.assert_close(out_bf16.flatten(), out_fp32.flatten(), **one_step)
    written = steps.flatten().long() if capture == "scatter" else read.long()
    got, want = pool[written].float(), pool_fp32[written].to(dtype).float()
    if step_names and capture == "commit":
        # A different code flow from the fp32 run: GdnStepDpasKernel commits a bf16 state
        # by bf16 DPAS with w split into hi + lo (16 bits of w), the fp32 state by fp32
        # FMAs. Each update term is then off by up to 2^-17 of itself, so an entry that
        # cancels to near zero can miss the one-rounding bound by a few 2^-17 of the row's
        # largest value: the bound adds 2^-15 of that value to one bf16 rounding step.
        row = pool_fp32[written].abs().amax(dim=-1, keepdim=True)
        err = (got - want).abs() - (2 ** -7 * want.abs() + 2 ** -15 * row)
        assert (err <= 0).all(), f"{int((err > 0).sum())} state entries past the bound"
    else:
        torch.testing.assert_close(got, want, **one_step)
    kept = torch.ones(slots, dtype=torch.bool, device=device)
    kept[written] = False
    assert torch.equal(pool[kept], initial[kept]), "a slot no store targets was written"
    if slot_pad:
        assert storage.view(slots, slot + slot_pad)[:, slot:].isnan().all(), "slot padding written"

    out_ref, final_ref, steps_ref = verify_delta_rule(
        q=q.view(B, T, H, K).cpu(), k=k.view(B, T, H, K).cpu(), v=v.view(B, T, HV, K).cpu(),
        state=initial[read.long()].float().transpose(-2, -1).cpu(),
        A_log=A_log.cpu(), a=a.view(B, T, HV).cpu(), dt_bias=dt_bias.cpu(), b=b.view(B, T, HV).cpu(),
        scale_factor=scale, use_l2_norm=True, cache_intermediate_states=True,
    )
    torch.testing.assert_close(out_bf16.view(B, T, HV, K).cpu(), out_ref, atol=2e-3, rtol=1e-2)
    want = steps_ref.reshape(B * T, HV, K, K) if capture == "scatter" else final_ref
    torch.testing.assert_close(pool[written].float().cpu(), want.transpose(-2, -1), atol=2e-2, rtol=2e-2)


# The bf16-state chunk-form MTP kernel (xe35_recurrent_gated_delta_rule_mtp_chunk.hpp).
_MTP_CHUNK_KERNEL = "RecurrentGdnMtpChunkKernel"


def _gdn_mtp_kernel_names(fn):
    """fn's result and the names of the recurrent GDN kernels it launches."""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.XPU]) as prof:
        result = fn()
        torch.xpu.synchronize()
    events = prof.events()
    if not any(e.name for e in events):
        pytest.skip("the profiler records no XPU kernel names in this build")
    names = {e.name for e in events if "RecurrentGdn" in e.name or "GdnStepDpasKernel" in e.name}
    assert names, f"no recurrent GDN kernel ran: {sorted({e.name for e in events})[:20]}"
    return result, names


def _ran_mtp_chunk(names):
    return any(_MTP_CHUNK_KERNEL in n for n in names)


def _ran_mtp_chunk_or_v2(names):
    return any(_MTP_CHUNK_KERNEL in n or "GdnStepDpasKernel" in n for n in names)


def _mtp_chunk_ran_else_step_dpas(names) -> bool:
    """True when the chunk form ran, so the caller checks its tile. Otherwise the step
    kernel, which has no tile to check, must have run the launch."""
    if _ran_mtp_chunk(names):
        return True
    assert any("GdnStepDpasKernel" in n for n in names), sorted(names)
    return False


# XeLoadCachePolicy kDefault / kCA_UC_UC, by enumerator or value: the demangled name may show either.
_STATE_LOAD_DEFAULT = {"kDefault", "0"}
_STATE_LOAD_L1 = {"kCA_UC_UC", "2"}


def _mtp_chunk_state_load_policies(names):
    """The state load policy, the last MtpChunkTile argument, of every chunk-form kernel in names."""
    return {re.split(r"[:)]", m)[-1].strip()
            for n in names for m in re.findall(r"MtpChunkTile<\d+, ?\d+, ?\d+, ?([^<>]+)>", n)}


def _skip_unless_xe3p():
    _skip_if_no_xpu()
    if not _C.is_xe3p():
        pytest.skip("the chunk-form MTP kernel is Xe3p only")


def _mtp_chunk_inputs(B, T, H, HV, K, use_qk_l2norm, device, rows=None):
    """bf16 q, k, v and raw gates for [B, T] tokens (or [1, rows] packed)."""
    dtype = torch.bfloat16
    lead = (B, T) if rows is None else (1, rows)
    q = torch.randn(*lead, H, K, dtype=dtype, device=device)
    k = torch.randn(*lead, H, K, dtype=dtype, device=device)
    if not use_qk_l2norm:                   # the caller normalizes q/k
        q = torch.nn.functional.normalize(q.float(), dim=-1).to(dtype)
        k = torch.nn.functional.normalize(k.float(), dim=-1).to(dtype)
    v = torch.randn(*lead, HV, K, dtype=dtype, device=device)
    a = torch.randn(*lead, HV, dtype=dtype, device=device) * 0.5
    b = torch.randn(*lead, HV, dtype=dtype, device=device)
    A_log = torch.randn(HV, device=device) * 0.1
    dt_bias = torch.randn(HV, device=device) * 0.1
    return q, k, v, a, b, A_log, dt_bias


def _mtp_gate_args(gates, a, b, A_log, dt_bias):
    """The gate arguments of gated_delta_rule_mtp: raw projections or precomputed g/beta."""
    if gates == "fused":
        return dict(A_log=A_log, a=a, dt_bias=dt_bias, b=b)
    g, beta = gdn_gates(a, b, A_log, dt_bias)
    return dict(A_log=None, a=g, dt_bias=None, b=beta, use_fused_gdn_gating=False)


_CHUNK_STATE_TOL = 2e-2


def _check_mtp_chunk_form(B, H, HV, num_tokens, use_qk_l2norm, gates, slots, seed):
    """Runs gated_delta_rule_mtp on a bf16 state at K = V = 128 without per-token
    capture, asserts the chunk-form kernel ran, and checks outputs and stored states
    against verify_delta_rule. Slots: commit to the read slot; a separate write slot,
    negative for some sequences (no commit); negative read slots (zero output, no
    write); disable_state_update (no write). Slots no store targets stay untouched.
    The kernel name is the same on the batch-blocked and the one-batch grid, so
    which grid ran is not asserted; the reference check covers both."""
    _skip_unless_xe3p()
    torch.manual_seed(seed)
    device = torch.device("xpu")
    T, K = num_tokens, 128
    q, k, v, a, b, A_log, dt_bias = _mtp_chunk_inputs(B, T, H, HV, K, use_qk_l2norm, device)
    pool0 = (torch.randn(2 * B, HV, K, K, device=device) * 0.5).to(torch.bfloat16)
    read = torch.arange(B, dtype=torch.int32, device=device)
    write = None
    if slots == "inactive":
        read[::3] = -1
    if slots == "out_slot":
        write = B + torch.arange(B, dtype=torch.int32, device=device)
        write[1::4] = -1
    pool = pool0.clone()
    scale = K ** -0.5
    out, names = _gdn_mtp_kernel_names(lambda: gated_delta_rule_mtp(
        q, k, v, pool, read, scale=scale, output_state_indices=write,
        disable_state_update=slots == "no_update", use_qk_l2norm=use_qk_l2norm,
        **_mtp_gate_args(gates, a, b, A_log, dt_bias))[0])
    assert _ran_mtp_chunk_or_v2(names), sorted(names)

    active = read >= 0
    out_ref, final_ref, _ = verify_delta_rule(
        q=q.cpu(), k=k.cpu(), v=v.cpu(),
        state=pool0[read.clamp(min=0).long()].float().transpose(-2, -1).cpu(),
        A_log=A_log.cpu(), a=a.cpu(), dt_bias=dt_bias.cpu(), b=b.cpu(),
        scale_factor=scale, use_l2_norm=use_qk_l2norm,
    )
    out_ref = torch.where(active.cpu().view(-1, *[1] * (out_ref.dim() - 1)), out_ref, 0.0)
    torch.testing.assert_close(out.float().cpu(), out_ref, atol=5e-3, rtol=1e-2)

    dst = {"commit": read, "inactive": read, "out_slot": write}.get(slots)
    stored = torch.zeros(2 * B, dtype=torch.bool, device=device)
    if dst is not None:
        seqs = (active & (dst >= 0)).nonzero().flatten()
        stored[dst[seqs].long()] = True
        torch.testing.assert_close(
            pool[dst[seqs].long()].float().cpu(), final_ref[seqs.cpu()].transpose(-2, -1),
            atol=_CHUNK_STATE_TOL, rtol=_CHUNK_STATE_TOL)
    assert torch.equal(pool[~stored], pool0[~stored]), "a slot no store targets was written"
    return names


@pytest.mark.parametrize("slots", ["commit", "out_slot", "inactive", "no_update"])
@pytest.mark.parametrize("batch_size", [32, 33])
@pytest.mark.parametrize("num_tokens", [4, 6, 8])
def test_mtp_bf16_chunk_form_large_launch_matches_reference(num_tokens, batch_size, slots):
    """1024 and 1056 heads (32 v-heads), either side of the head cutoff of the 8-token
    state load policy: 4-token chunks load the state L1-only at both, 8-token chunks only
    at 1024; 4-token chunks write the state in whole L2-uncached lines; both chunk-form
    kernels match verify_delta_rule."""
    names = _check_mtp_chunk_form(batch_size, 8, 32, num_tokens, True, "fused", slots,
                                  seed=31 + num_tokens)
    if _mtp_chunk_ran_else_step_dpas(names):
        l1_only = num_tokens <= 4 or batch_size * 32 <= 1024
        policies = _mtp_chunk_state_load_policies(names)
        assert policies and policies <= (_STATE_LOAD_L1 if l1_only else _STATE_LOAD_DEFAULT), sorted(names)
        assert mtp_chunk_shapes(names) == {_mtp_chunk_tile(batch_size * 32, num_tokens)}, sorted(names)
        assert mtp_chunk_line_stores(names) == {num_tokens <= 4}, sorted(names)


# The chunk-form work-group shapes, MtpChunkTile<GroupSize, RowBlocks, GrfSize>: two row blocks
# per sub-group on the 5 to 8 token kernel from _MTP_CHUNK_ROW_BLOCKS_MIN_HEADS heads
# (kMtpChunkRowBlocksMinHeads), one row block elsewhere.
_MTP_CHUNK_TILE = (128, 1, 256)
_MTP_CHUNK_ROW_BLOCKS_TILE = (64, 2, 512)
_MTP_CHUNK_ROW_BLOCKS_MIN_HEADS = 192


def _mtp_chunk_tile(heads, num_tokens):
    """The chunk-form tile of a slot-table launch of num_tokens tokens (the packed total
    under varlen) on heads = sequences * Hv."""
    row_blocks = num_tokens > 4 and heads >= _MTP_CHUNK_ROW_BLOCKS_MIN_HEADS
    return _MTP_CHUNK_ROW_BLOCKS_TILE if row_blocks else _MTP_CHUNK_TILE


_SP = SCOPE_PARAMS["test_mtp_bf16_chunk_form_row_blocks_tile_boundary"]


@pytest.mark.parametrize("gates", _SP["gates"])
@pytest.mark.parametrize("num_tokens", _SP["num_tokens"])
@pytest.mark.parametrize("batch_size", _SP["batch_size"])
def test_mtp_bf16_chunk_form_row_blocks_tile_boundary(batch_size, num_tokens, gates):
    """Hv 24 on either side of the row-blocks tile's head count: 5 to 8 tokens on at least
    192 heads take the two-row-block tile, 4 tokens and 168 heads the one-row-block
    tile; outputs and committed states against verify_delta_rule on both."""
    _skip_unless_xe3p()
    torch.manual_seed(41 + num_tokens)
    device = torch.device("xpu")
    B, T, H, HV, K = batch_size, num_tokens, 8, 24, 128
    q, k, v, a, b, A_log, dt_bias = _mtp_chunk_inputs(B, T, H, HV, K, True, device)
    pool0 = (torch.randn(B, HV, K, K, device=device) * 0.5).to(torch.bfloat16)
    pool = pool0.clone()
    read = torch.arange(B, dtype=torch.int32, device=device)
    scale = K ** -0.5
    out, names = _gdn_mtp_kernel_names(lambda: gated_delta_rule_mtp(
        q, k, v, pool, read, scale=scale, disable_state_update=False, use_qk_l2norm=True,
        **_mtp_gate_args(gates, a, b, A_log, dt_bias))[0])
    tiles = mtp_chunk_shapes(names)
    if _mtp_chunk_ran_else_step_dpas(names):
        assert tiles == {_mtp_chunk_tile(B * HV, T)}, f"B * Hv {B * HV}, T {T}: {sorted(names)}"

    out_ref, final_ref, _ = verify_delta_rule(
        q=q.cpu(), k=k.cpu(), v=v.cpu(), state=pool0.float().transpose(-2, -1).cpu(),
        A_log=A_log.cpu(), a=a.cpu(), dt_bias=dt_bias.cpu(), b=b.cpu(),
        scale_factor=scale, use_l2_norm=True,
    )
    torch.testing.assert_close(out.float().cpu(), out_ref, atol=5e-3, rtol=1e-2)
    torch.testing.assert_close(pool.float().cpu(), final_ref.transpose(-2, -1),
                               atol=_CHUNK_STATE_TOL, rtol=_CHUNK_STATE_TOL)


@pytest.mark.parametrize("slots", ["commit", "out_slot", "inactive", "no_update"])
@pytest.mark.parametrize("gates", ["fused", "precomputed"])
@pytest.mark.parametrize("use_qk_l2norm", [True, False])
@pytest.mark.parametrize("num_tokens", [2, 4, 6, 8])
@pytest.mark.parametrize("batch_size", [4, 16])
def test_mtp_bf16_chunk_form_matches_reference(batch_size, num_tokens, use_qk_l2norm, gates, slots):
    """2 to 8 tokens on 128 and 512 heads (4 and 16 sequences x 32 v-heads; one and, past
    4 tokens, two row blocks per sub-group) take the chunk form and match verify_delta_rule; up
    to 4 tokens the state is stored in whole L2-uncached lines."""
    names = _check_mtp_chunk_form(batch_size, 8, 32, num_tokens, use_qk_l2norm, gates, slots,
                                  seed=31 + num_tokens)
    if _mtp_chunk_ran_else_step_dpas(names):
        assert mtp_chunk_shapes(names) == {_mtp_chunk_tile(batch_size * 32, num_tokens)}, sorted(names)
        assert mtp_chunk_line_stores(names) == {num_tokens <= 4}, sorted(names)


@pytest.mark.parametrize("slots", ["commit", "out_slot", "inactive", "no_update"])
@pytest.mark.parametrize("gates", ["fused", "precomputed"])
@pytest.mark.parametrize(
    "B, H, HV, num_tokens",
    SCOPE_PARAMS["test_mtp_bf16_chunk_form_many_v_heads_matches_reference"][
        "B, H, HV, num_tokens"
    ],
)
def test_mtp_bf16_chunk_form_many_v_heads_matches_reference(B, H, HV, num_tokens, gates, slots):
    """Around and above 64 v-heads, where 4-token work-groups are grouped over several
    sequences of a v-head at few or many sequences: counts on both sides of each cutoff and
    with a partial last group match the reference."""
    _check_mtp_chunk_form(B, H, HV, num_tokens, True, gates, slots, seed=7 * B + num_tokens)


@pytest.mark.skipif(
    not hasattr(torch.xpu, "XPUGraph"), reason="torch.xpu graph capture unavailable"
)
@pytest.mark.parametrize(
    "batch_size", SCOPE_PARAMS["test_mtp_bf16_chunk_form_graph_replay"]["batch_size"]
)
def test_mtp_bf16_chunk_form_graph_replay(batch_size):
    """The bf16 chunk-form kernel on its batch-blocked grid (Hv 64, T 4, a partial
    last block) captured in an XPU graph: after q, k, v, the gates, the state pool
    and the slot ids are rewritten in place, each replay matches verify_delta_rule
    on the new inputs (outputs and committed state) and an eager run bit for bit."""
    _skip_unless_xe3p()
    torch.manual_seed(43 + batch_size)
    device = torch.device("xpu")
    B, H, HV, T, K = batch_size, 8, 64, 4, 128
    q, k, v, a, b, A_log, dt_bias = _mtp_chunk_inputs(B, T, H, HV, K, True, device)
    slots = 2 * B
    initial = (torch.randn(slots, HV, K, K, device=device) * 0.5).to(torch.bfloat16)
    read = torch.arange(B, dtype=torch.int32, device=device)
    scale = K ** -0.5

    def run(pool):
        return gated_delta_rule_mtp(
            q, k, v, pool, read, A_log, a, dt_bias, b, scale=scale,
            disable_state_update=False, use_qk_l2norm=True,
        )[0]

    _, names = _gdn_mtp_kernel_names(lambda: run(initial.clone()))
    assert _ran_mtp_chunk_or_v2(names), sorted(names)

    side = torch.xpu.Stream()
    side.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(side):
        run(initial.clone())
    torch.xpu.current_stream().wait_stream(side)
    graph_pool = initial.clone()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph, stream=side):
        graph_out = run(graph_pool)

    for step in range(2):
        if step:
            for x in (q, k, v, a, b):
                x.mul_(-0.75)
            initial.mul_(0.5)
            read.copy_(read + B)
        graph_pool.copy_(initial)
        graph.replay()
        torch.xpu.synchronize()
        eager_pool = initial.clone()
        eager_out = run(eager_pool)
        torch.xpu.synchronize()

        rows = read.long()
        out_ref, final_ref, _ = verify_delta_rule(
            q=q.cpu(), k=k.cpu(), v=v.cpu(), state=initial[rows].float().transpose(-2, -1).cpu(),
            A_log=A_log.cpu(), a=a.cpu(), dt_bias=dt_bias.cpu(), b=b.cpu(),
            scale_factor=scale, use_l2_norm=True,
        )
        torch.testing.assert_close(graph_out.float().cpu(), out_ref, atol=5e-3, rtol=1e-2)
        torch.testing.assert_close(
            graph_pool[rows].float().cpu(), final_ref.transpose(-2, -1),
            atol=_CHUNK_STATE_TOL, rtol=_CHUNK_STATE_TOL)
        untouched = torch.ones(slots, dtype=torch.bool, device=device)
        untouched[rows] = False
        assert torch.equal(graph_pool[untouched], initial[untouched]), (
            f"replay {step}: a slot no store targets was written")
        assert torch.equal(graph_out, eager_out), f"replay {step}: outputs differ from eager"
        assert torch.equal(graph_pool, eager_pool), f"replay {step}: states differ from eager"


@pytest.mark.skipif(
    not hasattr(torch.xpu, "XPUGraph"), reason="torch.xpu graph capture unavailable"
)
@pytest.mark.parametrize("batch_size", [4, 8])
def test_mtp_bf16_chunk_form_row_blocks_graph_replay(batch_size):
    """The bf16 chunk-form kernel at Hv 24, 8 tokens, on 96 heads (one row block per
    sub-group) and 192 (two), captured in an XPU graph: after q, k, v, the gates, the
    state pool and the slot ids are rewritten in place, each replay matches
    verify_delta_rule on the new inputs (outputs and committed state) and an eager run
    bit for bit."""
    _skip_unless_xe3p()
    torch.manual_seed(43)
    device = torch.device("xpu")
    B, T, H, HV, K = batch_size, 8, 8, 24, 128
    q, k, v, a, b, A_log, dt_bias = _mtp_chunk_inputs(B, T, H, HV, K, True, device)
    slots = 2 * B
    initial = (torch.randn(slots, HV, K, K, device=device) * 0.5).to(torch.bfloat16)
    read = torch.arange(B, dtype=torch.int32, device=device)
    scale = K ** -0.5

    def run(pool):
        return gated_delta_rule_mtp(
            q, k, v, pool, read, A_log, a, dt_bias, b, scale=scale,
            disable_state_update=False, use_qk_l2norm=True,
        )[0]

    _, names = _gdn_mtp_kernel_names(lambda: run(initial.clone()))
    if _mtp_chunk_ran_else_step_dpas(names):
        assert mtp_chunk_shapes(names) == {_mtp_chunk_tile(B * HV, T)}, sorted(names)

    side = torch.xpu.Stream()
    side.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(side):
        run(initial.clone())
    torch.xpu.current_stream().wait_stream(side)
    graph_pool = initial.clone()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph, stream=side):
        graph_out = run(graph_pool)

    for step in range(2):
        if step:
            for x in (q, k, v, a, b):
                x.mul_(-0.75)
            initial.mul_(0.5)
            read.copy_(read + B)
        graph_pool.copy_(initial)
        graph.replay()
        torch.xpu.synchronize()
        eager_pool = initial.clone()
        eager_out = run(eager_pool)
        torch.xpu.synchronize()

        rows = read.long()
        out_ref, final_ref, _ = verify_delta_rule(
            q=q.cpu(), k=k.cpu(), v=v.cpu(), state=initial[rows].float().transpose(-2, -1).cpu(),
            A_log=A_log.cpu(), a=a.cpu(), dt_bias=dt_bias.cpu(), b=b.cpu(),
            scale_factor=scale, use_l2_norm=True,
        )
        torch.testing.assert_close(graph_out.float().cpu(), out_ref, atol=5e-3, rtol=1e-2)
        torch.testing.assert_close(
            graph_pool[rows].float().cpu(), final_ref.transpose(-2, -1),
            atol=_CHUNK_STATE_TOL, rtol=_CHUNK_STATE_TOL)
        untouched = torch.ones(slots, dtype=torch.bool, device=device)
        untouched[rows] = False
        assert torch.equal(graph_pool[untouched], initial[untouched]), (
            f"replay {step}: a slot no sequence reads changed")
        assert torch.equal(graph_out, eager_out), f"replay {step}: outputs differ from eager"
        assert torch.equal(graph_pool, eager_pool), f"replay {step}: states differ from eager"


@pytest.mark.parametrize("seq_lens", [[3, 0, 1, 4], [3, 0, 1]])
@pytest.mark.parametrize("num_v_heads", [32, 64])
def test_mtp_bf16_chunk_form_varlen_matches_reference(num_v_heads, seq_lens):
    """Packed varlen MTP with an empty sequence and a one-token one commits through
    the chunk-form kernel: 8 tokens in all (the chunk form's limit), with one row
    block per sub-group on 128 heads and two on 256, or 4 (whole-line state
    stores). Each sequence matches its own verify_delta_rule run, and the empty
    sequence writes neither output nor state."""
    _skip_unless_xe3p()
    torch.manual_seed(37)
    device = torch.device("xpu")
    B, H, HV, K = len(seq_lens), 16, num_v_heads, 128
    total = sum(seq_lens)
    q, k, v, a, b, A_log, dt_bias = _mtp_chunk_inputs(B, None, H, HV, K, True, device, rows=total)
    cu = torch.tensor([0, *torch.tensor(seq_lens).cumsum(0).tolist()], dtype=torch.int32, device=device)
    pool0 = (torch.randn(B, HV, K, K, device=device) * 0.5).to(torch.bfloat16)
    pool = pool0.clone()
    read = torch.arange(B, dtype=torch.int32, device=device)
    output = torch.full((1, total, HV, K), float("nan"), dtype=torch.bfloat16, device=device)
    scale = K ** -0.5
    _, names = _gdn_mtp_kernel_names(lambda: gated_delta_rule_mtp(
        q, k, v, pool, read, A_log, a, dt_bias, b, scale=scale, output=output, cu_seqlens=cu,
        disable_state_update=False, use_qk_l2norm=True))
    if _mtp_chunk_ran_else_step_dpas(names):
        assert mtp_chunk_shapes(names) == {_mtp_chunk_tile(B * HV, total)}, sorted(names)
        assert mtp_chunk_line_stores(names) == {total <= 4}, sorted(names)
    for i, n in enumerate(seq_lens):
        if n == 0:
            assert torch.equal(pool[i], pool0[i]), "an empty sequence committed a state"
            continue
        rows = slice(int(cu[i]), int(cu[i]) + n)
        out_ref, final_ref, _ = verify_delta_rule(
            q=q[:, rows].cpu(), k=k[:, rows].cpu(), v=v[:, rows].cpu(),
            state=pool0[i:i + 1].float().transpose(-2, -1).cpu(),
            A_log=A_log.cpu(), a=a[:, rows].cpu(), dt_bias=dt_bias.cpu(), b=b[:, rows].cpu(),
            scale_factor=scale, use_l2_norm=True,
        )
        torch.testing.assert_close(output[:, rows].float().cpu(), out_ref, atol=5e-3, rtol=1e-2)
        torch.testing.assert_close(pool[i:i + 1].float().cpu(), final_ref.transpose(-2, -1),
                                   atol=_CHUNK_STATE_TOL, rtol=_CHUNK_STATE_TOL)
    assert not output.isnan().any(), "an output row was not written"


@pytest.mark.parametrize("pad_bytes", [16, 32])
def test_mtp_bf16_chunk_form_needs_64_byte_slots(pad_bytes):
    """A bf16 pool whose slots are 16 or 32 B aligned but not 64 B takes another
    kernel, with the same result as the chunk form on an aligned pool."""
    _skip_unless_xe3p()
    torch.manual_seed(41)
    device = torch.device("xpu")
    B, T, H, HV, K = 16, 4, 8, 32, 128
    q, k, v, a, b, A_log, dt_bias = _mtp_chunk_inputs(B, T, H, HV, K, True, device)
    values = (torch.randn(B, HV, K, K, device=device) * 0.5).to(torch.bfloat16)
    read = torch.arange(B, dtype=torch.int32, device=device)
    slot = HV * K * K

    def run(pad):
        storage = torch.full((B * (slot + pad),), float("nan"), dtype=torch.bfloat16, device=device)
        pool = storage.as_strided((B, HV, K, K), (slot + pad, K * K, K, 1))
        pool.copy_(values)
        out, names = _gdn_mtp_kernel_names(lambda: gated_delta_rule_mtp(
            q, k, v, pool, read, A_log, a, dt_bias, b, scale=K ** -0.5,
            disable_state_update=False, use_qk_l2norm=True)[0])
        return out.float(), pool.float(), names

    out_pad, pool_pad, names_pad = run(pad_bytes // torch.bfloat16.itemsize)
    out, pool, names = run(0)
    assert _ran_mtp_chunk_or_v2(names), sorted(names)
    assert not _ran_mtp_chunk(names_pad), sorted(names_pad)
    torch.testing.assert_close(out_pad, out, atol=5e-3, rtol=1e-2)
    torch.testing.assert_close(pool_pad, pool, atol=_CHUNK_STATE_TOL, rtol=_CHUNK_STATE_TOL)


@pytest.mark.parametrize("operand", ["q", "k"])
@pytest.mark.parametrize("pad_bytes", [16, 32])
def test_mtp_bf16_chunk_form_needs_64_byte_qk_bases(operand, pad_bytes):
    """A contiguous q or k whose base is 16 or 32 B past a 64 B boundary takes
    another kernel, with the same result as the chunk form on aligned bases."""
    _skip_unless_xe3p()
    torch.manual_seed(43)
    device = torch.device("xpu")
    B, T, H, HV, K = 16, 4, 8, 32, 128
    q, k, v, a, b, A_log, dt_bias = _mtp_chunk_inputs(B, T, H, HV, K, True, device)
    values = (torch.randn(B, HV, K, K, device=device) * 0.5).to(torch.bfloat16)
    read = torch.arange(B, dtype=torch.int32, device=device)

    def run(pad):
        qk = {"q": q, "k": k}
        src = qk[operand]
        storage = torch.full((pad + src.numel(),), float("nan"), dtype=src.dtype, device=device)
        qk[operand] = storage[pad:].view(src.shape)
        qk[operand].copy_(src)
        pool = values.clone()
        out, names = _gdn_mtp_kernel_names(lambda: gated_delta_rule_mtp(
            qk["q"], qk["k"], v, pool, read, A_log, a, dt_bias, b, scale=K ** -0.5,
            disable_state_update=False, use_qk_l2norm=True)[0])
        return out.float(), pool.float(), names

    out_pad, pool_pad, names_pad = run(pad_bytes // torch.bfloat16.itemsize)
    out, pool, names = run(0)
    assert _ran_mtp_chunk_or_v2(names), sorted(names)
    assert not _ran_mtp_chunk(names_pad), sorted(names_pad)
    torch.testing.assert_close(out_pad, out, atol=5e-3, rtol=1e-2)
    torch.testing.assert_close(pool_pad, pool, atol=_CHUNK_STATE_TOL, rtol=_CHUNK_STATE_TOL)



@pytest.mark.parametrize("big_tokens", ["alternate", "last", "squares_overflow"])
@pytest.mark.parametrize("num_tokens", [2, 6])
@pytest.mark.parametrize("num_v_heads", [4, 96])
def test_mtp_bf16_chunk_form_large_qk_against_large_state(num_v_heads, num_tokens, big_tokens):
    """With use_qk_l2norm, q / k rows whose raw products with the state pass the
    float32 range while the normalized ones stay in it (one coordinate of 2^30
    on every other token, against 2^100 in that state column): the chunk form
    keeps them finite and matches verify_delta_rule, on the tokens between
    them (ordinary rows) too. "last" puts a 2^62 coordinate on the last token
    only, against 2^80: the chunk is partial, and the padded rows after it must
    leave no NaN in the output or the committed state. "squares_overflow" is
    "alternate" at 2^70 against 2^70: the squares of those rows pass the
    float32 range too, so their norms must be taken on rescaled rows (the
    fp64 reference keeps them). 8 heads, and 192: two row blocks per
    sub-group at 6 tokens."""
    _skip_unless_xe3p()
    torch.manual_seed(47 + num_tokens)
    device = torch.device("xpu")
    B, T, H, HV, K = 2, num_tokens, 2, num_v_heads, 128
    big_coord = 3
    big_qk, big_state = {
        "alternate": (2.0 ** 30, 2.0 ** 100),
        "last": (2.0 ** 62, 2.0 ** 80),
        "squares_overflow": (2.0 ** 70, 2.0 ** 70),
    }[big_tokens]
    big = slice(T - 1, T) if big_tokens == "last" else slice(None, None, 2)
    q, k, v, a, b, A_log, dt_bias = _mtp_chunk_inputs(B, T, H, HV, K, True, device)
    for x in (q, k):
        x[:, big] = 0
        x[:, big, :, big_coord] = big_qk
    pool0 = (torch.randn(B, HV, K, K, device=device) * 0.5).to(torch.bfloat16)
    pool0[..., big_coord] = big_state
    pool = pool0.clone()
    read = torch.arange(B, dtype=torch.int32, device=device)
    scale = K ** -0.5
    out, names = _gdn_mtp_kernel_names(lambda: gated_delta_rule_mtp(
        q, k, v, pool, read, A_log, a, dt_bias, b, scale=scale,
        disable_state_update=False, use_qk_l2norm=True)[0])
    if _mtp_chunk_ran_else_step_dpas(names):
        assert mtp_chunk_shapes(names) == {_mtp_chunk_tile(B * HV, T)}, sorted(names)
    if num_tokens == 2:
        # Two tokens run GdnStepDpasKernel: these cases hold its bf16 state update
        # to the chunk form's tolerance.
        assert any("GdnStepDpasKernel" in n for n in names), sorted(names)
    out_ref, final_ref, _ = verify_delta_rule(
        q=q.cpu(), k=k.cpu(), v=v.cpu(), state=pool0.float().transpose(-2, -1).cpu(),
        A_log=A_log.cpu(), a=a.cpu(), dt_bias=dt_bias.cpu(), b=b.cpu(),
        scale_factor=scale, use_l2_norm=True, compute_dtype=torch.float64,
    )
    assert out_ref.isfinite().all() and final_ref.isfinite().all()
    assert out.isfinite().all(), "an output overflowed"
    # The values reach 2^100: errors are taken relative to each row's largest value.
    def row_rel_err(got, want):
        return ((got - want).abs() / want.abs().amax(dim=-1, keepdim=True)).max().item()

    assert row_rel_err(out.float().cpu(), out_ref) < _CHUNK_STATE_TOL
    assert row_rel_err(pool.float().cpu(), final_ref.transpose(-2, -1)) < _CHUNK_STATE_TOL


@pytest.mark.parametrize("big_tokens", ["alternate", "last"])
@pytest.mark.parametrize("num_tokens", [7])
def test_mtp_chunk_f32_dpas_large_qk_against_large_state(num_tokens, big_tokens):
    """The q / k rows and state column of test_mtp_bf16_chunk_form_large_qk_against_large_state on
    an fp32 state, at the token counts the DPAS form takes: the raw products pass the float32
    range, so the overflow redo runs with scaled q / k rows against the split fp32 state operands,
    and outputs and committed state stay finite and match verify_delta_rule."""
    _skip_unless_xe3p()
    torch.manual_seed(47 + num_tokens)
    device = torch.device("xpu")
    B, T, H, HV, K = 2, num_tokens, 2, 4, 128
    big_coord = 3
    if big_tokens == "alternate":
        big_qk, big_state, big = 2.0 ** 30, 2.0 ** 100, slice(None, None, 2)
    else:
        big_qk, big_state, big = 2.0 ** 62, 2.0 ** 80, slice(T - 1, T)
    q, k, v, a, b, A_log, dt_bias = _mtp_chunk_inputs(B, T, H, HV, K, True, device)
    for x in (q, k):
        x[:, big] = 0
        x[:, big, :, big_coord] = big_qk
    _, pool = _nan_padded_pool(B, HV, K, K, 0, device)
    pool[..., big_coord] = big_state
    pool0 = pool.clone()
    read = torch.arange(B, dtype=torch.int32, device=device)
    scale = K ** -0.5
    out, names = _gdn_mtp_kernel_names(lambda: gated_delta_rule_mtp(
        q, k, v, pool, read, A_log, a, dt_bias, b, scale=scale,
        disable_state_update=False, use_qk_l2norm=True)[0])
    assert _ran_mtp_chunk(names), sorted(names)
    out_ref, final_ref, _ = verify_delta_rule(
        q=q.cpu(), k=k.cpu(), v=v.cpu(), state=pool0.transpose(-2, -1).cpu(),
        A_log=A_log.cpu(), a=a.cpu(), dt_bias=dt_bias.cpu(), b=b.cpu(),
        scale_factor=scale, use_l2_norm=True,
    )
    assert out_ref.isfinite().all() and final_ref.isfinite().all()
    assert out.isfinite().all() and pool.isfinite().all(), "an output or the state overflowed"

    # The values reach 2^100: errors are taken relative to each row's largest value.
    def row_rel_err(got, want):
        return ((got - want).abs() / want.abs().amax(dim=-1, keepdim=True)).max().item()

    assert row_rel_err(out.float().cpu(), out_ref) < _CHUNK_STATE_TOL
    assert row_rel_err(pool.cpu(), final_ref.transpose(-2, -1)) < _FP32_STATE_TOL


def _dpas_and_vector_form_runs(q, k, v, a, b, A_log, dt_bias, initial, use_qk_l2norm):
    """One fp32-state launch from ``initial`` on the DPAS form (slots 64 B aligned) and on the
    vector chunk form (slots only 32 B aligned), each checked by the tile the profiler names:
    {form: (outputs, committed state)}. Fused gates under use_qk_l2norm, else the caller's
    precomputed float32 gates (as benchmark_op_gdn.py --gdn-core)."""
    B, T, _, K = q.shape
    HV, V = initial.shape[1], initial.shape[2]
    device = q.device
    read = torch.arange(B, dtype=torch.int32, device=device)
    g = torch.exp(-torch.exp(A_log) * torch.nn.functional.softplus(a.float() + dt_bias))
    beta = torch.sigmoid(b.float())
    results = {}
    for form, slot_pad in (("dpas", 0), ("vector", _MTP_ROW_MAJOR_OFF_SLOT_PAD)):
        _, pool = _nan_padded_pool(B, HV, V, K, slot_pad, device)

        def launch():
            if use_qk_l2norm:
                return gated_delta_rule_mtp(q, k, v, pool, read, A_log, a, dt_bias, b,
                                            scale=K ** -0.5, disable_state_update=False,
                                            use_qk_l2norm=True)
            return gated_delta_rule_mtp(q, k, v, pool, read, None, g, None, beta,
                                        use_fused_gdn_gating=False, scale=K ** -0.5,
                                        disable_state_update=False, use_qk_l2norm=False)

        pool.copy_(initial)
        decode_tiles, row_major_tiles, chunk_tiles = _mtp_kernel_tiles(launch)
        want = _MTP_CHUNK_DPAS_TILE if form == "dpas" else _expected_mtp_chunk_f32_tile(
            B * HV, T, slot_pad=slot_pad)
        assert not decode_tiles and not row_major_tiles and chunk_tiles == {want}, (
            f"{form}: tiles {decode_tiles}, row-major {row_major_tiles}, chunk-form {chunk_tiles}")
        pool.copy_(initial)
        out, _ = launch()
        torch.xpu.synchronize()
        results[form] = (out.float().cpu(), pool.cpu().clone())
    return results


@pytest.mark.parametrize("k_at_big_coord", ["zero", "unit_row"])
@pytest.mark.parametrize("num_tokens", [7])
def test_mtp_chunk_f32_dpas_state_near_float_max(num_tokens, k_at_big_coord):
    """A state column at the largest finite fp32 value: the DPAS form splits it into bf16
    operands that stay finite and whose sum does too, so outputs and committed state stay finite
    and match the vector form on the same launch. "zero": q / k rows zero in that coordinate,
    fused gates (a hi rounded to nearest would be bf16 infinity, and its product with the zero
    coordinate NaN). "unit_row": the first token's k row is the unit vector of that coordinate,
    precomputed gates without use_qk_l2norm (no rescaled redo), so its raw product is the
    largest float itself (a lo rounded to nearest would carry hi + lo to infinity)."""
    _skip_unless_xe3p()
    torch.manual_seed(41)
    device = torch.device("xpu")
    H, HV, K, V, B, T = 8, 24, 128, 128, 1, num_tokens
    big_coord = 5
    unit_row = k_at_big_coord == "unit_row"
    q, k, v, a, b, A_log, dt_bias = _mtp_inputs(B, T, H, HV, K, V, device)
    if unit_row:                            # the caller normalizes q/k
        q = torch.nn.functional.normalize(q.float(), dim=-1).to(q.dtype)
        k = torch.nn.functional.normalize(k.float(), dim=-1).to(k.dtype)
    q[..., big_coord] = 0
    k[..., big_coord] = 0
    if unit_row:
        k[:, 0] = 0
        k[:, 0, :, big_coord] = 1
    initial = torch.randn(B, HV, V, K, device=device) * 0.5
    initial[..., big_coord] = torch.finfo(torch.float32).max

    results = _dpas_and_vector_form_runs(q, k, v, a, b, A_log, dt_bias, initial,
                                         use_qk_l2norm=not unit_row)
    (out, pool), (out_ref, pool_ref) = results["dpas"], results["vector"]
    assert out_ref.isfinite().all() and pool_ref.isfinite().all()
    assert out.isfinite().all() and pool.isfinite().all(), "a NaN or infinity from the state split"
    torch.testing.assert_close(out, out_ref, atol=_OUT_ATOL, rtol=_OUT_RTOL)
    torch.testing.assert_close(pool, pool_ref, atol=_FP32_STATE_TOL, rtol=_FP32_STATE_TOL)


@pytest.mark.parametrize("num_tokens", [7])
def test_mtp_chunk_f32_dpas_q_products_past_float_max(num_tokens):
    """Without use_qk_l2norm (precomputed gates, the caller's normalized q / k), q rows of 1 in
    two coordinates against state columns of 2^127 there: the raw q products pass the float32
    range while the scaled ones stay in it, so the DPAS form redoes them with scaled q rows, and
    outputs and committed state stay finite and match the vector form, which scales q first."""
    _skip_unless_xe3p()
    torch.manual_seed(59)
    device = torch.device("xpu")
    H, HV, K, V, B, T = 8, 24, 128, 128, 1, num_tokens
    big_coords = [3, 9]
    q, k, v, a, b, A_log, dt_bias = _mtp_inputs(B, T, H, HV, K, V, device)
    q = torch.nn.functional.normalize(q.float(), dim=-1).to(q.dtype)
    k = torch.nn.functional.normalize(k.float(), dim=-1).to(k.dtype)
    q[..., big_coords] = 1
    k[..., big_coords] = 0
    initial = torch.randn(B, HV, V, K, device=device) * 0.5
    initial[..., big_coords] = 2.0 ** 127

    results = _dpas_and_vector_form_runs(q, k, v, a, b, A_log, dt_bias, initial,
                                         use_qk_l2norm=False)
    (out, pool), (out_ref, pool_ref) = results["dpas"], results["vector"]
    assert out_ref.isfinite().all() and pool_ref.isfinite().all()
    assert out_ref.abs().max() > 2.0 ** 120, "the outputs do not reach the scaled q products"
    assert out.isfinite().all() and pool.isfinite().all(), "an output or the state overflowed"
    torch.testing.assert_close(out, out_ref, atol=_OUT_ATOL, rtol=_OUT_RTOL)
    torch.testing.assert_close(pool, pool_ref, atol=_FP32_STATE_TOL, rtol=_FP32_STATE_TOL)


@pytest.mark.parametrize("num_tokens", [7])
def test_mtp_chunk_f32_dpas_q_rows_of_ones_past_float_max(num_tokens):
    """Without use_qk_l2norm, q rows of 1 in every coordinate against a state of 2^125, decay
    and beta 0.5, the default q scale: the q products scaled by q_scale's power of two alone
    still reach 2^128, while the outputs (near 2^127.5) are finite. The DPAS form's redo scales
    each q row by its largest value, so outputs and committed state stay finite and match an fp64
    reference."""
    _skip_unless_xe3p()
    torch.manual_seed(61)
    device = torch.device("xpu")
    H, HV, K, V, B, T = 8, 24, 128, 128, 1, num_tokens
    q, k, v, a, b, A_log, dt_bias = _mtp_inputs(B, T, H, HV, K, V, device)
    q.fill_(1)
    k.zero_()
    a.zero_()
    b.zero_()
    A_log.zero_()
    dt_bias.zero_()                         # decay exp(-softplus(0)) = 0.5, beta sigmoid(0)
    initial = torch.full((B, HV, V, K), 2.0 ** 125, device=device)

    out, pool = _dpas_and_vector_form_runs(q, k, v, a, b, A_log, dt_bias, initial,
                                           use_qk_l2norm=False)["dpas"]
    out_ref, final_ref, _ = verify_delta_rule(
        q=q.cpu().double(), k=k.cpu().double(), v=v.cpu().double(),
        state=initial.transpose(-2, -1).cpu().double(),
        A_log=A_log.cpu().double(), a=a.cpu().double(),
        dt_bias=dt_bias.cpu().double(), b=b.cpu().double(),
        scale_factor=K ** -0.5, use_l2_norm=False,
        state_dtype=torch.float64, compute_dtype=torch.float64,
    )
    assert out_ref.abs().max() > 2.0 ** 126, "the outputs do not reach the float32 range"
    assert out.isfinite().all() and pool.isfinite().all(), "an output or the state overflowed"
    torch.testing.assert_close(out.double(), out_ref, atol=0, rtol=_OUT_RTOL)
    torch.testing.assert_close(pool.double(), final_ref.transpose(-2, -1), atol=0,
                               rtol=_FP32_STATE_TOL)


def test_mtp_chunk_f32_dpas_padded_token_prediction_past_float_max():
    """7 tokens on the 8-token DPAS form: the padded eighth token's prediction meets the
    chunk's last k row against the state change, here 2^128, which overflows although all 7
    real updates stay finite (k = e0, decay and beta 1, state column 0 at -2^127, v 0, 2^126,
    then 2^127). Its w must be 0, not 0 times infinity, so the committed state stays finite and
    matches the vector form."""
    _skip_unless_xe3p()
    torch.manual_seed(67)
    device = torch.device("xpu")
    H, HV, K, V, B, T = 8, 24, 128, 128, 1, 7
    big = 2.0 ** 127
    q, k, v, a, b, A_log, dt_bias = _mtp_inputs(B, T, H, HV, K, V, device)
    q.zero_()
    k.zero_()
    k[..., 0] = 1
    v[:, 0] = 0
    v[:, 1] = big / 2
    v[:, 2:] = big
    a.zero_()
    dt_bias.zero_()
    A_log.fill_(-200.0)                     # decay exp(-0 * softplus(0)) = 1
    b.fill_(100.0)                          # beta sigmoid(100) = 1
    initial = torch.zeros(B, HV, V, K, device=device)
    initial[..., 0] = -big

    results = _dpas_and_vector_form_runs(q, k, v, a, b, A_log, dt_bias, initial,
                                         use_qk_l2norm=False)
    (out, pool), (out_ref, pool_ref) = results["dpas"], results["vector"]
    assert out_ref.isfinite().all() and pool_ref.isfinite().all()
    assert (pool_ref[..., 0] == big).all(), "the state does not end at 2^127"
    assert out.isfinite().all() and pool.isfinite().all(), "an output or the state overflowed"
    torch.testing.assert_close(out, out_ref, atol=_OUT_ATOL, rtol=_OUT_RTOL)
    torch.testing.assert_close(pool, pool_ref, atol=_FP32_STATE_TOL, rtol=_FP32_STATE_TOL)


@pytest.mark.parametrize("operand", ["q", "k"])
def test_mtp_chunk_f32_dpas_needs_64_byte_qk_bases(operand):
    """An fp32-state launch the DPAS form would take, with q or k 32 B past a 64 B boundary:
    the vector chunk form runs it instead, and both match verify_delta_rule."""
    _skip_unless_xe3p()
    torch.manual_seed(43)
    device = torch.device("xpu")
    H, HV, K, V, B, T = 8, 24, 128, 128, 1, 7
    q, k, v, a, b, A_log, dt_bias = _mtp_inputs(B, T, H, HV, K, V, device)
    _, pool = _nan_padded_pool(B, HV, V, K, 0, device)
    initial = pool.clone()
    read = torch.arange(B, dtype=torch.int32, device=device)
    pad = 32 // torch.bfloat16.itemsize
    qk = {"q": q, "k": k}
    storage = torch.full((pad + qk[operand].numel(),), float("nan"), dtype=torch.bfloat16,
                         device=device)
    shifted = storage[pad:].view(qk[operand].shape)
    shifted.copy_(qk[operand])
    qk[operand] = shifted

    def launch():
        return gated_delta_rule_mtp(qk["q"], qk["k"], v, pool, read, A_log, a, dt_bias, b,
                                    scale=K ** -0.5, disable_state_update=False,
                                    use_qk_l2norm=True)

    decode_tiles, row_major_tiles, chunk_tiles = _mtp_kernel_tiles(launch)
    assert not decode_tiles and not row_major_tiles and chunk_tiles == {
        _expected_mtp_chunk_f32_tile(B * HV, T)}, (
        f"tiles {decode_tiles}, row-major {row_major_tiles}, chunk-form {chunk_tiles}")
    pool.copy_(initial)
    out, _ = launch()
    torch.xpu.synchronize()
    out_ref, final_ref, _ = verify_delta_rule(
        q=q.cpu(), k=k.cpu(), v=v.cpu(), state=initial.transpose(-2, -1).cpu(),
        A_log=A_log.cpu(), a=a.cpu(), dt_bias=dt_bias.cpu(), b=b.cpu(),
        scale_factor=K ** -0.5, use_l2_norm=True,
    )
    _assert_mtp_output_matches(out, out_ref)
    _assert_close_large_tensor(pool.float().cpu(), final_ref.transpose(-2, -1),
                              atol=_FP32_STATE_TOL, rtol=_FP32_STATE_TOL, msg="final state")


def test_mtp_bf16_chunk_form_needs_a_block_2d_qk_pitch():
    """65537 k heads put a token's q / k rows 16 MiB + 256 B apart, past the
    block-2D pitch field: another kernel runs, and the first and last heads
    match verify_delta_rule."""
    _skip_unless_xe3p()
    torch.manual_seed(53)
    device = torch.device("xpu")
    B, T, H, K = 1, 4, 65537, 128
    HV = H
    q, k, v, a, b, A_log, dt_bias = _mtp_chunk_inputs(B, T, H, HV, K, True, device)
    pool = torch.randn(B, HV, K, K, dtype=torch.bfloat16, device=device) * 0.5
    heads = [0, HV - 1]
    start = pool[:, heads].clone()
    read = torch.arange(B, dtype=torch.int32, device=device)
    scale = K ** -0.5
    out, names = _gdn_mtp_kernel_names(lambda: gated_delta_rule_mtp(
        q, k, v, pool, read, A_log, a, dt_bias, b, scale=scale,
        disable_state_update=False, use_qk_l2norm=True)[0])
    assert not _ran_mtp_chunk(names), sorted(names)
    out_ref, final_ref, _ = verify_delta_rule(
        q=q[:, :, heads].cpu(), k=k[:, :, heads].cpu(), v=v[:, :, heads].cpu(),
        state=start.float().transpose(-2, -1).cpu(), A_log=A_log[heads].cpu(),
        a=a[:, :, heads].cpu(), dt_bias=dt_bias[heads].cpu(), b=b[:, :, heads].cpu(),
        scale_factor=scale, use_l2_norm=True,
    )
    torch.testing.assert_close(out[:, :, heads].float().cpu(), out_ref, atol=5e-3, rtol=1e-2)
    torch.testing.assert_close(pool[:, heads].float().cpu(), final_ref.transpose(-2, -1),
                               atol=_CHUNK_STATE_TOL, rtol=_CHUNK_STATE_TOL)

# CI runs every collected case as its own process, so it
# keeps only the tests not deleted below, at their CI_SCOPE_PARAMS shapes.
# Everything else is dropped before collection, so CI never spawns a process
# for it.
if get_test_scope() == "ci":
    del test_mtp_precomputed_gates
    del test_mtp_indexed_intermediate_and_final_states
    del test_mtp_layout_grid_matches_reference
    del test_mtp_token_cap_on_xe3p
    del test_mtp_capture_large_launch_matches_reference
    del test_mtp_eight_row_tile_matches_reference
    del test_mtp_bf16_capture_vectorized_tile_matches_reference
    del test_mtp_large_state_multi_token_matches_reference
    del test_mtp_vectorized_wave_launches_match_reference
    del test_mtp_row_major_matches_token_major
    del test_mtp_chunk_f32_graph_replay
    del test_mtp_single_token_matches_decode
    del test_mtp_varlen_matches_rectangular
    del test_mtp_fp32_state_with_cache_and_state_update
    del test_mtp_bf16_chunk_form_matches_reference
    del test_mtp_bf16_chunk_form_row_blocks_graph_replay
    del test_mtp_bf16_chunk_form_varlen_matches_reference
    del test_mtp_bf16_chunk_form_large_launch_matches_reference
    del test_mtp_bf16_chunk_form_needs_64_byte_slots
    del test_mtp_bf16_chunk_form_needs_64_byte_qk_bases
    del test_mtp_bf16_chunk_form_large_qk_against_large_state
    del test_mtp_bf16_chunk_form_needs_a_block_2d_qk_pitch
    del test_mtp_chunk_f32_matches_reference
    del test_mtp_chunk_f32_dpas_error_vs_fp64
    del test_mtp_chunk_f32_dpas_matches_vector_form
    del test_mtp_chunk_f32_dpas_large_qk_against_large_state
    del test_mtp_chunk_f32_dpas_state_near_float_max
    del test_mtp_chunk_f32_dpas_q_products_past_float_max
    del test_mtp_chunk_f32_dpas_q_rows_of_ones_past_float_max
    del test_mtp_chunk_f32_dpas_padded_token_prediction_past_float_max
    del test_mtp_chunk_f32_dpas_needs_64_byte_qk_bases
