# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
import pytest
import torch

import deepklox
from deepklox.flash_mla_interface import flash_mla_sparse_fwd, flash_mla_with_kvcache


def _dense_decode_or_skip(args):
    try:
        return deepklox._C.fwd(*args)
    except RuntimeError as exc:
        if str(exc) == (
            "MLA decode kernel was not built. Rebuild with "
            "DEEPKLOX_ENABLED_KERNELS=mla_decode or all."
        ):
            pytest.skip("MLA decode kernel was not built")
        raise


@pytest.mark.parametrize("missing_kernel", [True, False])
def test_dense_decode_skip_only_unbuilt_kernel(monkeypatch, missing_kernel):
    message = (
        "MLA decode kernel was not built. Rebuild with "
        "DEEPKLOX_ENABLED_KERNELS=mla_decode or all."
        if missing_kernel
        else "dense_mla_decode: unexpected validation failure"
    )

    def fail(*args):
        raise RuntimeError(message)

    monkeypatch.setattr(deepklox._C, "fwd", fail, raising=False)
    if missing_kernel:
        with pytest.raises(
            pytest.skip.Exception, match="MLA decode kernel was not built"
        ):
            _dense_decode_or_skip([])
    else:
        with pytest.raises(RuntimeError, match=message):
            _dense_decode_or_skip([])


def _dense_decode_args():
    if not hasattr(deepklox._C, "fwd"):
        pytest.skip("MHA/MLA forward binding was not built")
    dev = _xe3p_device()
    q = torch.zeros(1, 16, 576, device=dev, dtype=torch.bfloat16)
    kv = torch.zeros(1, 64, 1, 576, device=dev, dtype=torch.bfloat16)
    return [
        q[..., 512:],
        kv[..., 512:],
        kv[..., :512],
        None,
        None,
        q[..., :512],
        None,
        torch.tensor([0, 1], device=dev, dtype=torch.int32),
        None,
        None,
        None,
        torch.tensor([64], device=dev, dtype=torch.int32),
        1,
        64,
        torch.zeros(1, 1, device=dev, dtype=torch.int32),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        False,
        -1,
        -1,
        0,
        0.0,
        True,
        None,
        1,
        None,
        0,
        False,
    ]


@pytest.mark.parametrize(
    "operand,message",
    [
        (7, "cu_seqlens_q_ must be on XPU"),
        (8, "cu_seqlens_k_ must be on XPU"),
        (11, "dense_mla_decode: all tensors must be on the same device"),
        (21, "k_descale_ must be on XPU"),
        (22, "v_descale_ must be on XPU"),
    ],
)
def test_dense_decode_rejects_cpu_optional(operand, message):
    args = _dense_decode_args()
    args[operand] = torch.zeros(1, dtype=torch.int32 if operand < 12 else torch.float32)
    with pytest.raises(RuntimeError, match=message):
        _dense_decode_or_skip(args)


def test_dense_decode_accepts_same_device_sequence_lengths():
    args = _dense_decode_args()
    out, _, _, _ = _dense_decode_or_skip(args)
    assert torch.equal(out, torch.zeros_like(out))


def test_dense_decode_rejects_missing_query_lengths():
    args = _dense_decode_args()
    args[0] = args[0].unsqueeze(0)
    args[5] = args[5].unsqueeze(0)
    args[7] = None
    with pytest.raises(
        RuntimeError, match="queries must be packed 3D tensors with cu_seqlens_q"
    ):
        _dense_decode_or_skip(args)


def _xe3p_device():
    if not hasattr(torch, "xpu") or not torch.xpu.is_available():
        pytest.skip("XPU not available")
    if not deepklox._C.is_xe3p():
        pytest.skip("requires an Xe3P (CRI) device")
    return "xpu"


def _prefill_inputs(dev, s_q=4, h_q=16, d_qk=576, s_kv=64, topk=32):
    q = torch.randn(s_q, h_q, d_qk, dtype=torch.bfloat16, device=dev)
    kv = torch.randn(s_kv, 1, d_qk, dtype=torch.bfloat16, device=dev)
    idx = torch.randint(0, s_kv, (s_q, 1, topk), dtype=torch.int32, device=dev)
    return q, kv, idx


@pytest.mark.skipif(
    not hasattr(deepklox._C, "sparse_prefill_fwd"),
    reason="sparse MLA prefill not built",
)
def test_sparse_prefill_rejects_bad_inputs():
    dev = _xe3p_device()
    q, kv, idx = _prefill_inputs(dev)
    s_q, h_q = q.shape[:2]
    msg = "flash_mla_sparse_attn_prefill: "
    with pytest.raises(RuntimeError, match=msg + "sm_scale must be finite"):
        flash_mla_sparse_fwd(q, kv, idx, float("nan"))
    with pytest.raises(RuntimeError, match=msg + "topk must be > 0"):
        flash_mla_sparse_fwd(q, kv, idx[:, :, :0], 1.0)
    with pytest.raises(RuntimeError, match=msg + "indices dim 0 must equal s_q"):
        flash_mla_sparse_fwd(q, kv, idx[: s_q - 1], 1.0)
    with pytest.raises(RuntimeError, match=msg + r"attn_sink must have shape \[h_q\]"):
        flash_mla_sparse_fwd(
            q, kv, idx, 1.0, attn_sink=torch.zeros(h_q + 1, device=dev)
        )
    with pytest.raises(RuntimeError, match="must hold one entry per query row"):
        flash_mla_sparse_fwd(
            q,
            kv,
            idx,
            1.0,
            topk_length=torch.zeros(s_q + 1, dtype=torch.int32, device=dev),
        )
    for bad_out in (
        torch.empty(s_q, h_q, 512, dtype=torch.float16, device=dev),
        torch.empty(s_q, h_q, 256, dtype=torch.bfloat16, device=dev),
    ):
        with pytest.raises(
            RuntimeError, match=msg + "output must be a contiguous bfloat16"
        ):
            flash_mla_sparse_fwd(q, kv, idx, 1.0, out=bad_out)
    for bad_lse in (
        torch.empty(s_q, h_q, dtype=torch.float16, device=dev),
        torch.empty(s_q + 1, h_q, dtype=torch.float32, device=dev),
    ):
        with pytest.raises((RuntimeError, ValueError), match="lse"):
            flash_mla_sparse_fwd(q, kv, idx, 1.0, lse=bad_lse)
    with pytest.raises(RuntimeError, match=msg + "kv must be"):
        flash_mla_sparse_fwd(q, kv[:, :, :512], idx, 1.0)


def _off_boundary(x, elems=1):
    """The values of x in a view that starts `elems` elements into its storage."""
    flat = torch.zeros(x.numel() + elems, dtype=x.dtype, device=x.device)
    flat[elems:] = x.reshape(-1)
    return flat[elems:].view(x.shape)


def _odd_row_stride(x):
    """The values of x with one spare element after every row."""
    wide = torch.zeros((*x.shape[:-1], x.shape[-1] + 1), dtype=x.dtype, device=x.device)
    wide[..., :-1] = x
    return wide[..., :-1]


@pytest.mark.skipif(
    not hasattr(deepklox._C, "sparse_prefill_fwd"),
    reason="sparse MLA prefill not built",
)
def test_sparse_prefill_bf16_rows_off_4_byte_boundary():
    """The kernels access bfloat16 rows as 32-bit pairs. q and out rows off a
    4-byte boundary are rejected; a kv off it runs the stride-aware path."""
    dev = _xe3p_device()
    q, kv, idx = _prefill_inputs(dev)
    s_q, h_q = q.shape[:2]
    sm_scale = q.shape[-1] ** -0.5
    msg = "flash_mla_sparse_attn_prefill: "
    for bad_q in (_off_boundary(q), _odd_row_stride(q)):
        with pytest.raises(RuntimeError, match=msg + "q rows must start on 4-byte"):
            flash_mla_sparse_fwd(bad_q, kv, idx, sm_scale)
    out = torch.empty(s_q, h_q, 512, dtype=torch.bfloat16, device=dev)
    with pytest.raises(RuntimeError, match=msg + "output must start on a 4-byte"):
        flash_mla_sparse_fwd(q, kv, idx, sm_scale, out=_off_boundary(out))
    expected = flash_mla_sparse_fwd(q, kv, idx, sm_scale).clone()
    # two elements into the storage is a 4-byte boundary again (off 64 B, so
    # block-2D paths fall back to the generic fused kernel: allow 1 BF16 ULP)
    got = flash_mla_sparse_fwd(
        _off_boundary(q, 2), kv, idx, sm_scale, out=_off_boundary(out, 2)
    )
    torch.testing.assert_close(got.float(), expected.float(), atol=5e-3, rtol=2**-7)
    got = flash_mla_sparse_fwd(q, _off_boundary(kv), idx, sm_scale)
    torch.testing.assert_close(got.float(), expected.float(), atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(
    not hasattr(deepklox._C, "sparse_prefill_fwd"),
    reason="sparse MLA prefill not built",
)
def test_sparse_prefill_bf16_kv_rows_past_int32_offset():
    """Rows of a bfloat16 kv off a 4-byte boundary that start 2^31 or more
    elements into the cache. The cache is the second half of its storage, so a
    row offset that wraps to a negative value reads the zeros in front of it."""
    dev = _xe3p_device()
    tail = 64
    q, rows, idx = _prefill_inputs(dev, s_kv=tail)
    d_qk = q.shape[-1]
    first = -(-(1 << 31) // d_qk)
    s_kv = first + tail
    sm_scale = d_qk**-0.5
    expected = flash_mla_sparse_fwd(q, rows, idx, sm_scale).clone()
    try:
        store = torch.zeros(2 * s_kv * d_qk + 1, dtype=torch.bfloat16, device=dev)
    except RuntimeError:
        pytest.skip("needs 8 GiB of device memory")
    kv = store[s_kv * d_qk + 1 :].view(s_kv, 1, d_qk)
    kv[first:] = rows
    got = flash_mla_sparse_fwd(q, kv, idx + first, sm_scale)
    torch.testing.assert_close(got.float(), expected.float(), atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(
    not hasattr(deepklox._C, "sparse_decode_fwd"), reason="sparse MLA decode not built"
)
def test_sparse_decode_rejects_bad_inputs():
    dev = _xe3p_device()
    b, h_q = 2, 16
    q = torch.randn(b, 1, h_q, 576, dtype=torch.bfloat16, device=dev)
    kv = torch.zeros(4, 64, 1, 656, dtype=torch.uint8, device=dev)
    idx = torch.zeros(b, 1, 32, dtype=torch.int32, device=dev)
    common = dict(indices=idx, is_fp8_kvcache=True)
    msg = "flash_mla_sparse_attn_decode: "
    with pytest.raises(RuntimeError, match=msg + "sm_scale must be finite"):
        flash_mla_with_kvcache(
            q, kv, None, None, 512, softmax_scale=float("inf"), **common
        )
    with pytest.raises(RuntimeError, match=msg + "topk must be > 0"):
        flash_mla_with_kvcache(
            q, kv, None, None, 512, indices=idx[:, :, :0], is_fp8_kvcache=True
        )
    with pytest.raises(RuntimeError, match=r"attn_sink must have shape \[h_q\]"):
        sink = torch.zeros(h_q + 1, device=dev)
        flash_mla_with_kvcache(q, kv, None, None, 512, attn_sink=sink, **common)
    with pytest.raises(RuntimeError, match="out must be bfloat16"):
        bad_out = torch.empty(b, 1, h_q, 512, dtype=torch.float16, device=dev)
        flash_mla_with_kvcache(q, kv, None, None, 512, out=bad_out, **common)
    for bad_lse in (
        torch.empty(b, 1, h_q, dtype=torch.float16, device=dev),
        torch.empty(b, 1, h_q + 1, dtype=torch.float32, device=dev),
        torch.empty(1, 1, h_q, dtype=torch.float32, device=dev).expand(b, 1, h_q),
    ):
        with pytest.raises((RuntimeError, ValueError), match="lse"):
            flash_mla_with_kvcache(q, kv, None, None, 512, lse=bad_lse, **common)
    for bad_q in (_off_boundary(q), _odd_row_stride(q)):
        with pytest.raises(RuntimeError, match=msg + "q rows must start on 4-byte"):
            flash_mla_with_kvcache(bad_q, kv, None, None, 512, **common)
    out = torch.empty(b, 1, h_q, 512, dtype=torch.bfloat16, device=dev)
    for bad_out in (_off_boundary(out), _odd_row_stride(out)):
        with pytest.raises(RuntimeError, match=msg + "out rows must start on 4-byte"):
            flash_mla_with_kvcache(q, kv, None, None, 512, out=bad_out, **common)


def test_flash_mla_with_kvcache_python_argument_errors():
    dev = _xe3p_device()
    q = torch.empty(2, 1, 16, 576, dtype=torch.bfloat16, device=dev)
    kv = torch.empty(4, 64, 1, 656, dtype=torch.uint8, device=dev)
    idx = torch.empty(2, 1, 32, dtype=torch.int32, device=dev)
    common = dict(indices=idx, is_fp8_kvcache=True)
    with pytest.raises(
        ValueError, match="causal must be False when sparse attention is enabled"
    ):
        flash_mla_with_kvcache(q, kv, None, None, 512, causal=True, **common)
    with pytest.raises(
        ValueError, match="is_fp8_kvcache must be True when sparse attention is enabled"
    ):
        flash_mla_with_kvcache(
            q, kv, None, None, 512, indices=idx, is_fp8_kvcache=False
        )
    with pytest.raises(
        ValueError, match="extra_k_cache must be provided when extra_topk is provided"
    ):
        flash_mla_with_kvcache(
            q, kv, None, None, 512, extra_indices_in_kvcache=idx, **common
        )
    with pytest.raises(ValueError, match="num_splits must be greater than 0"):
        flash_mla_with_kvcache(q, kv, None, None, 512, num_splits=0, **common)
    with pytest.raises(ValueError, match="topk_length must be of shape"):
        bad_len = torch.zeros(3, dtype=torch.int32)
        flash_mla_with_kvcache(q, kv, None, None, 512, topk_length=bad_len, **common)
    with pytest.raises(ValueError, match="extra_k_cache only with a V4.1 cache"):
        flash_mla_with_kvcache(
            q, kv, None, None, 512, is_prefill=True, extra_k_cache=kv, **common
        )
    with pytest.raises(ValueError, match="lse must be float32"):
        flash_mla_with_kvcache(
            q, kv, None, None, 512, lse=torch.empty(2, 1, 16, dtype=torch.float16), **common
        )
    with pytest.raises(ValueError, match="lse must have shape"):
        flash_mla_with_kvcache(
            q, kv, None, None, 512, lse=torch.empty(2, 1, 32, dtype=torch.float32), **common
        )
    with pytest.raises(ValueError, match="lse must be on the same device as q"):
        flash_mla_with_kvcache(
            q, kv, None, None, 512, lse=torch.empty(2, 1, 16, dtype=torch.float32, device="cpu"), **common
        )
    with pytest.raises(ValueError, match="lse must be contiguous"):
        flash_mla_with_kvcache(
            q, kv, None, None, 512, lse=torch.empty(2, 32, dtype=torch.float32, device=dev)[:, ::2], is_prefill=True, **common
        )
