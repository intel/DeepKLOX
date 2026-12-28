# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Negative tests: GDN ops reject malformed inputs instead of running.

from __future__ import annotations

import pytest
import torch

from deepklox import _C
from deepklox.gdn_interface import (
    fused_gdn_gating,
    gated_delta_rule_verify_state_size,
)

from ..utils import get_test_scope

pytestmark = [
    pytest.mark.skipif(
        not hasattr(_C, "gated_delta_rule_decode"),
        reason="needs a deepklox build with the gdn kernel group",
    ),
    pytest.mark.skipif(
        not hasattr(torch, "xpu") or not torch.xpu.is_available() or not _C.is_xe3p(),
        reason="requires an Xe3P (CRI) XPU device",
    ),
]

BF16 = torch.bfloat16
INT32_OVERFLOW = 1 << 31


@pytest.mark.parametrize("heads, v_dim", [(0, 128), (-1, 128), (4, 0), (4, -8)])
def test_verify_state_size_python_rejects_nonpositive(heads, v_dim):
    with pytest.raises(ValueError, match="verify state requires positive"):
        gated_delta_rule_verify_state_size(heads, v_dim)


@pytest.mark.parametrize(
    "heads, v_dim",
    [(0, 128), (-1, 128), (4, 0), (4, -8), (INT32_OVERFLOW, 128), (4, INT32_OVERFLOW)],
)
def test_verify_state_size_op_rejects_nonpositive(heads, v_dim):
    with pytest.raises(RuntimeError, match="must be positive int32 values"):
        _C.gated_delta_rule_verify_state_size(heads, v_dim)


@pytest.mark.parametrize("v_dim", [1, 63, 65, 129, 257, INT32_OVERFLOW - 1])
def test_verify_state_size_op_rejects_unsupported_value_dim(v_dim):
    with pytest.raises(RuntimeError, match="head_v_dim must be 64, 128 or 256"):
        _C.gated_delta_rule_verify_state_size(4, v_dim)


@pytest.mark.parametrize("v_dim", [64, 128, 256])
@pytest.mark.parametrize("heads", [1, 4, INT32_OVERFLOW - 1])
def test_verify_state_size_op_supported_value_dims(heads, v_dim):
    # One decay, V updates and 128 packed BF16 keys per value head.
    assert _C.gated_delta_rule_verify_state_size(heads, v_dim) == heads * (v_dim + 65)


def test_fused_gdn_gating_rejects_empty_input():
    a = torch.empty(0, 4, device="xpu", dtype=BF16)
    p = torch.zeros(4, device="xpu", dtype=torch.float32)
    with pytest.raises(RuntimeError, match="a must be non-empty"):
        fused_gdn_gating(p, a, a.clone(), p.clone())


@pytest.mark.parametrize("operand, name", [(0, "A_log"), (2, "b"), (3, "dt_bias")])
def test_fused_gdn_gating_rejects_cpu_params(operand, name):
    a = torch.zeros(2, 4, device="xpu", dtype=BF16)
    p = torch.zeros(4, device=a.device, dtype=torch.float32)
    args = [p, a, a.clone(), p.clone()]
    args[operand] = torch.zeros(args[operand].shape, dtype=args[operand].dtype)
    with pytest.raises(RuntimeError, match=f"{name} must be on XPU"):
        _C.fused_gdn_gating(*args, 1.0, 20.0)


@pytest.mark.parametrize("operand", ["q", "v"])
def test_decode_op_rejects_wrong_rank(operand):
    q = torch.zeros(1, 8, 128, device="xpu", dtype=BF16)
    v = torch.zeros(1, 1, 8, 128, device="xpu", dtype=BF16)
    g = torch.zeros(1, 1, 8, device="xpu", dtype=torch.float32)
    state = torch.zeros(1, 8, 128, 128, device="xpu", dtype=torch.float32)
    if operand == "v":
        q, v = v, q
    with pytest.raises(RuntimeError, match="q and v must be 4D"):
        _C.gated_delta_rule_decode(
            q,
            q,
            v,
            state,
            None,
            g,
            None,
            g.clone(),
            None,
            None,
            None,
            None,
            1.0,
            False,
            False,
            None,
            None,
            1e-6,
            "silu",
        )


def test_decode_op_rejects_cross_device_gates():
    q = torch.zeros(1, 1, 8, 128, device="xpu", dtype=BF16)
    g = torch.zeros(1, 1, 8, dtype=torch.float32)
    state = torch.zeros(1, 8, 128, 128, device="xpu", dtype=torch.float32)
    with pytest.raises(RuntimeError, match="all tensors must be on q's device"):
        _C.gated_delta_rule_decode(
            q,
            q,
            q,
            state,
            None,
            g,
            None,
            g.clone(),
            None,
            None,
            None,
            None,
            1.0,
            False,
            False,
            None,
            None,
            1e-6,
            "silu",
        )


def _prefill_args(heads=2, tokens=4, cu=None, g=None):
    q = torch.zeros(tokens, heads, 128, device="xpu", dtype=BF16)
    if cu is None:
        cu = torch.tensor([0, tokens], device="xpu", dtype=torch.int64)
    return [
        q,
        q.clone(),
        q.clone(),
        cu,
        g,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        1.0,
        False,
        0,
        False,
        False,
        None,
        None,
        1.0,
        20.0,
        False,
        None,
        None,
        1e-6,
        "silu",
        None,
        "auto",
    ]


@pytest.mark.parametrize("operand", [0, 1, 2], ids=["q", "k", "v"])
def test_prefill_rejects_zero_heads(operand):
    args = _prefill_args()
    args[operand] = torch.empty(4, 0, 128, device="xpu", dtype=BF16)
    with pytest.raises(RuntimeError, match="head counts must be positive"):
        _C.chunk_gated_delta_rule(*args)


@pytest.mark.parametrize("entries", [0, 1])
def test_prefill_rejects_short_cu_seqlens(entries):
    cu = torch.zeros(entries, device="xpu", dtype=torch.int64)
    with pytest.raises(RuntimeError, match="cu_seqlens must have at least 2 entries"):
        _C.chunk_gated_delta_rule(*_prefill_args(cu=cu))


@pytest.mark.parametrize("bounds", [[1, 2, 4], [0, 2, 3], [0, 3, 2, 4]])
def test_prefill_op_rejects_bad_host_offsets(bounds):
    cu = torch.tensor(bounds, device="xpu", dtype=torch.int64)
    args = _prefill_args(cu=cu)
    args[-2] = cu.cpu()
    with pytest.raises(RuntimeError, match="cu_seqlens_cpu must run from 0"):
        _C.chunk_gated_delta_rule(*args)


@pytest.mark.parametrize(
    "bounds, dtype, device",
    [
        ([0, 2, 4], torch.float32, "cpu"),
        ([0, 2], torch.int64, "cpu"),
        ([0, 2, 4], torch.int64, "xpu"),
    ],
    ids=["float32", "short", "on_xpu"],
)
def test_prefill_rejects_bad_cu_seqlens_cpu(bounds, dtype, device):
    args = _prefill_args(cu=torch.tensor([0, 2, 4], device="xpu", dtype=torch.int64))
    args[-2] = torch.tensor(bounds, dtype=dtype, device=device)
    with pytest.raises(
        RuntimeError,
        match="host copy of the sequence offsets",
    ):
        _C.chunk_gated_delta_rule(*args)


@pytest.mark.parametrize("param", [17, 18], ids=["A_log", "dt_bias"])
def test_prefill_fused_gating_rejects_a_gate_parameter_of_another_dtype(param):
    a = torch.zeros(4, 2, device="xpu", dtype=torch.float32)
    args = _prefill_args(g=a)
    args[5] = a.clone()
    args[16] = True
    args[17] = torch.zeros(2, device="xpu", dtype=torch.float32)
    args[18] = torch.zeros(2, device="xpu", dtype=torch.float32)
    args[param] = torch.zeros(2, device="xpu", dtype=torch.int64)
    name = "A_log" if param == 17 else "dt_bias"
    with pytest.raises(
        RuntimeError, match=f"{name} must be float32, float16, or bfloat16"
    ):
        _C.chunk_gated_delta_rule(*args)


def test_prefill_rejects_cross_device_optional():
    g = torch.zeros(4, 2, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="all tensors must be on q's device"):
        _C.chunk_gated_delta_rule(*_prefill_args(g=g))


@pytest.mark.parametrize(
    "operand, shape, dimension",
    [
        (0, (INT32_OVERFLOW, 0, 128), "total_seq_len"),
        (0, (0, INT32_OVERFLOW, 128), "num_q_heads"),
        (1, (0, INT32_OVERFLOW, 128), "num_k_heads"),
        (2, (0, INT32_OVERFLOW, 128), "num_v_heads"),
        (0, (0, 2, INT32_OVERFLOW), "head_size"),
        (2, (0, 2, INT32_OVERFLOW), "value_size"),
    ],
)
def test_prefill_op_rejects_int32_overflow(operand, shape, dimension):
    args = _prefill_args(tokens=0)
    # Zero-element tensors exercise size checks without a large allocation.
    args[operand] = torch.empty(shape, device="xpu", dtype=BF16)
    with pytest.raises(RuntimeError, match=f"gdn: {dimension} exceeds int32 range"):
        _C.chunk_gated_delta_rule(*args)


def test_prefill_op_rejects_sequence_count_int32_overflow():
    cu = torch.zeros(1, device="xpu", dtype=torch.int64).expand(INT32_OVERFLOW + 2)
    with pytest.raises(RuntimeError, match="gdn: num_seqs exceeds int32 range"):
        _C.chunk_gated_delta_rule(*_prefill_args(cu=cu))


@pytest.mark.parametrize("batch, heads, v_heads", [(0, 2, 2), (1, 0, 2), (1, 2, 0)])
def test_decode_op_rejects_nonpositive_counts(batch, heads, v_heads):
    q = torch.empty(batch, 1, heads, 128, device="xpu", dtype=BF16)
    v = torch.empty(batch, 1, v_heads, 128, device="xpu", dtype=BF16)
    g = torch.empty(batch, 1, v_heads, device="xpu", dtype=torch.float32)
    state = torch.empty(batch, v_heads, 128, 128, device="xpu", dtype=torch.float32)
    with pytest.raises(RuntimeError, match="B, H and HV must be positive"):
        _C.gated_delta_rule_decode(
            q,
            q,
            v,
            state,
            None,
            g,
            None,
            g,
            None,
            None,
            None,
            None,
            1.0,
            False,
            False,
            None,
            None,
            1e-6,
            "silu",
        )


@pytest.mark.parametrize(
    "operand, shape, dimension",
    [
        ("q", (INT32_OVERFLOW, 1, 0, 128), "B_val"),
        ("q", (0, INT32_OVERFLOW, 2, 128), "T_val"),
        ("q", (0, 1, INT32_OVERFLOW, 128), "H"),
        ("q", (0, 1, 2, INT32_OVERFLOW), "K_val"),
        ("v", (0, 1, INT32_OVERFLOW, 128), "HV"),
        ("v", (0, 1, 2, INT32_OVERFLOW), "V_val"),
    ],
)
@pytest.mark.parametrize("mode", ["decode", "mtp"])
def test_decode_op_rejects_int32_overflow(operand, shape, dimension, mode):
    q = torch.empty(0, 1, 2, 128, device="xpu", dtype=BF16)
    v = torch.empty_like(q)
    oversized = torch.empty(shape, device="xpu", dtype=BF16)
    if operand == "q":
        q = oversized
    else:
        v = oversized
    g = torch.empty(0, 1, 2, device="xpu", dtype=torch.float32)
    with pytest.raises(RuntimeError, match=f"gdn: {dimension} exceeds int32 range"):
        if mode == "mtp":
            args = _mtp_args()
            args[:3] = [q, q, v]
            _C.gated_delta_rule_mtp(*args)
            return
        _C.gated_delta_rule_decode(
            q,
            q,
            v,
            None,
            None,
            g,
            None,
            g,
            None,
            None,
            None,
            None,
            1.0,
            False,
            False,
            None,
            None,
            1e-6,
            "silu",
        )


def _mtp_args():
    q = torch.zeros(1, 2, 2, 128, device="xpu", dtype=BF16)
    state = torch.zeros(1, 2, 128, 128, device="xpu", dtype=torch.float32)
    indices = torch.zeros(1, device="xpu", dtype=torch.int32)
    g = torch.zeros(1, 2, 2, device="xpu", dtype=torch.float32)
    return [
        q,
        q.clone(),
        q.clone(),
        state,
        indices,
        None,
        g,
        None,
        g.clone(),
        None,
        None,
        None,
        None,
        None,
        1.0,
        False,
        False,
        False,
        None,
        None,
        1e-6,
        "silu",
    ]


@pytest.mark.parametrize("operand", [0, 2, 3], ids=["q", "v", "initial_state"])
def test_mtp_op_rejects_wrong_rank(operand):
    args = _mtp_args()
    args[operand] = args[operand].squeeze(0)
    with pytest.raises(RuntimeError, match="q, v and initial_state must be 4D"):
        _C.gated_delta_rule_mtp(*args)


def test_mtp_op_rejects_cross_device_indices():
    args = _mtp_args()
    args[4] = torch.zeros(1, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="all tensors must be on q's device"):
        _C.gated_delta_rule_mtp(*args)


@pytest.mark.parametrize(
    "operand, shape, dimension",
    [
        (3, (INT32_OVERFLOW, 0, 128, 128), "pool_size"),
        (10, (INT32_OVERFLOW, 0, 2, 128, 128), "buffer_size"),
        (10, (0, INT32_OVERFLOW, 2, 128, 128), "cache_steps"),
    ],
)
def test_mtp_op_rejects_state_int32_overflow(operand, shape, dimension):
    args = _mtp_args()
    args[operand] = torch.empty(shape, device="xpu", dtype=torch.float32)
    with pytest.raises(RuntimeError, match=f"gdn: {dimension} exceeds int32 range"):
        _C.gated_delta_rule_mtp(*args)


def test_mtp_op_rejects_empty_cu_seqlens():
    args = _mtp_args()
    args[13] = torch.empty(0, device="xpu", dtype=torch.int32)
    with pytest.raises(RuntimeError, match=r"cu_seqlens must be 1D \[num_seqs \+ 1\]"):
        _C.gated_delta_rule_mtp(*args)


def _conv_shape_tensors():
    dim = 96
    x = torch.zeros(dim, 4, device="xpu", dtype=BF16)
    w = torch.zeros(dim, 4, device="xpu", dtype=BF16)
    return x, w


def test_conv_fn_rejects_cross_device_optional():
    x, w = _conv_shape_tensors()
    qsl = torch.tensor([0, 4], device="xpu", dtype=torch.int32)
    cache_idx = torch.zeros(1, dtype=torch.int32)
    state = torch.zeros(1, 96, 3, device="xpu", dtype=BF16)
    with pytest.raises(RuntimeError, match="causal_conv1d_fn: all tensors"):
        _C.causal_conv1d_fn(
            x,
            w,
            None,
            "",
            state,
            cache_idx,
            None,
            qsl,
            False,
            1,
            1,
            1,
            32,
            32,
            32,
            False,
            1e-6,
            None,
            None,
        )


def test_conv_update_rejects_cross_device_optional():
    dim = 96
    x = torch.zeros(1, dim, device="xpu", dtype=BF16)
    w = torch.zeros(dim, 4, device="xpu", dtype=BF16)
    state = torch.zeros(1, dim, 3, device="xpu", dtype=BF16)
    idx = torch.zeros(1, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="causal_conv1d_update: all tensors"):
        _C.causal_conv1d_update(
            x,
            state,
            w,
            None,
            "",
            idx,
            None,
            None,
            False,
            1,
            1,
            1,
            32,
            32,
            32,
            False,
            1e-6,
            None,
        )


def test_conv_update_rejects_channel_count_int32_overflow():
    # 2**30 value heads of 8 channels: v_size is formed in int by the kernels.
    dim = 96
    x = torch.zeros(1, dim, device="xpu", dtype=BF16)
    w = torch.zeros(dim, 4, device="xpu", dtype=BF16)
    state = torch.zeros(1, dim, 3, device="xpu", dtype=BF16)
    with pytest.raises(RuntimeError, match="gdn: v_size = .* exceeds int32 range"):
        _C.causal_conv1d_update(
            x,
            state,
            w,
            None,
            "",
            None,
            None,
            None,
            False,
            1,
            1,
            1 << 30,
            32,
            32,
            8,
            False,
            1e-6,
            None,
        )


def test_conv_update_rejects_total_groups_int32_overflow():
    batch = 32769
    hq = hk = 32768
    hv = 1
    dim = hq + hk + hv
    x = torch.zeros(1, dim, device="xpu", dtype=BF16)
    w = torch.zeros(dim, 4, device="xpu", dtype=BF16)
    state = torch.zeros(1, dim, 3, device="xpu", dtype=BF16)
    idx = torch.zeros(batch, device="xpu", dtype=torch.int32)
    accepted = torch.zeros(batch, device="xpu", dtype=torch.int32)
    qsl = torch.zeros(batch + 1, device="xpu", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="gdn: total_groups exceeds int32 range"):
        _C.causal_conv1d_update(
            x,
            state,
            w,
            None,
            "",
            idx,
            accepted,
            qsl,
            True,
            hq,
            hk,
            hv,
            1,
            1,
            1,
            False,
            1e-6,
            None,
        )


def test_conv_update_rejects_required_state_len_int32_overflow():
    dim = 96
    # Zero-batch tensor exercises the int64 rollback-window check without large storage.
    x = torch.empty(0, (1 << 31) - 1, dim, device="xpu", dtype=BF16)
    w = torch.zeros(dim, 4, device="xpu", dtype=BF16)
    state = torch.zeros(1, dim, 3, device="xpu", dtype=BF16)
    accepted = torch.empty(0, device="xpu", dtype=torch.int32)
    with pytest.raises(
        RuntimeError, match="gdn: required_state_len exceeds int32 range"
    ):
        _C.causal_conv1d_update(
            x,
            state,
            w,
            None,
            "",
            None,
            accepted,
            None,
            False,
            1,
            1,
            1,
            32,
            32,
            32,
            False,
            1e-6,
            None,
        )


def _native_spec_update(x, state):
    # FP16 x is declined by the MTP kernel, so a speculative varlen call runs
    # the native kernel.
    dim = x.size(-1)
    w = torch.zeros(dim, 4, device="xpu", dtype=x.dtype)
    qsl = torch.tensor([0, x.size(0)], device="xpu", dtype=torch.int32)
    accepted = torch.ones(1, device="xpu", dtype=torch.int32)
    return _C.causal_conv1d_update(
        x,
        state,
        w,
        None,
        "",
        None,
        accepted,
        qsl,
        False,
        1,
        1,
        1,
        32,
        32,
        32,
        False,
        1e-6,
        None,
    )


def test_conv_update_rejects_conv_state_len_int32_overflow():
    dim = 96
    x = torch.zeros(4, dim, device="xpu", dtype=torch.float16)
    # Tap stride 0 keeps the 2**31-column view on dim elements of storage.
    state = torch.zeros(dim, device="xpu", dtype=torch.float16).as_strided(
        (1, dim, INT32_OVERFLOW), (dim, 1, 0)
    )
    with pytest.raises(RuntimeError, match="gdn: conv_state_len exceeds int32 range"):
        _native_spec_update(x, state)


def test_conv_update_rejects_native_x_numel_int32_overflow():
    dim = 96
    tokens = INT32_OVERFLOW // dim + 1
    x_bytes = tokens * dim * 2
    if get_test_scope() != "full":
        pytest.skip("allocates a 2**31-element x; full scope only")
    free_bytes, _ = torch.xpu.mem_get_info()
    if free_bytes < 2 * x_bytes:
        pytest.skip("needs free device memory for a 2**31-element x")
    try:
        x = torch.empty(tokens, dim, device="xpu", dtype=torch.float16)
    except torch.OutOfMemoryError:
        pytest.skip("could not allocate a 2**31-element x")
    state = torch.zeros(1, dim, 3, device="xpu", dtype=torch.float16)
    torch.xpu.reset_peak_memory_stats()
    base = torch.xpu.memory_allocated()
    with pytest.raises(
        RuntimeError, match=r"gdn: x.numel\(\) = .* exceeds int32 range"
    ):
        _native_spec_update(x, state)
    # Rejected before the outputs (as large as x) are allocated.
    assert torch.xpu.max_memory_allocated() - base < x_bytes
