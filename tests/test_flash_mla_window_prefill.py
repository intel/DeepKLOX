# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
import pytest
import torch

from .test_flash_mla_sparse_prefill import (
    FP8_ROW_BYTES,
    _dequant_fp8_ds_mla_fp32,
    _pack_fp8_ds_mla,
    reference_mla_sparse_prefill,
)
from .utils import get_scope_params

FULL_SCOPE_PARAMS = {
    "default": {
        "has_attn_sink": [False, True],
        "window": [1, 100, 512],
        "h_q": [8, 16, 32, 64, 128],
        "block_size": [32, 64, 128],
    }
}
CI_SCOPE_PARAMS = {
    "default": {
        "has_attn_sink": [True],
        "window": [100, 512],
        "h_q": [8, 16, 64],
        "block_size": [64],
    }
}
ACTIVE_SCOPE_PARAMS = get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS)

# (query tokens, cached context tokens) per request: odd lengths leave partial
# token tiles and contexts straddle the window start.
REQUESTS = [(1, 0), (37, 0), (300, 700), (129, 5), (64, 2000), (2, 511)]
# More requests than a subgroup scans at once.
MANY_REQUESTS = [(1 + (7 * r) % 23, (131 * r) % 900) for r in range(37)]
# e4m3 NaN; also huge fp32 scales and bf16 RoPE in unwritten cache rows.
UNSET_BYTE = 0x7F


def _xe3p_or_skip():
    import deepklox

    if not torch.xpu.is_available() or not deepklox._C.is_xe3p():
        pytest.skip("requires an Xe3P (CRI) device")


def _paged_window_case(
    h_q, window, device, requests=REQUESTS, lead=0, block_size=64, page_pad=0
):
    """`lead` query rows before the first request stand for decode rows.

    `page_pad` extra bytes between pages give a strided kv_cache view.
    """
    seq_lens = [q + c for q, c in requests]
    pages = [(s + block_size - 1) // block_size for s in seq_lens]
    max_pages = max(pages)
    num_blocks = sum(pages) + 3
    # Pages of all requests interleaved at random, as a block allocator would.
    perm = torch.randperm(num_blocks)
    block_table = torch.full((len(requests) + 1, max_pages), -1, dtype=torch.int32)
    used = 0
    for r, n in enumerate(pages):
        block_table[r, :n] = perm[used : used + n].to(torch.int32)
        used += n

    s_q = lead + sum(q for q, _ in requests)
    indices = torch.full((s_q, window), -1, dtype=torch.int32)
    written = torch.zeros(num_blocks * block_size, dtype=torch.bool)
    cu = [lead]
    for r, (q_len, ctx) in enumerate(requests):
        keys = torch.arange(seq_lens[r])
        written[block_table[r, keys // block_size] * block_size + keys % block_size] = (
            True
        )
        for i in range(q_len):
            pos = ctx + i
            keys = torch.arange(pos - window + 1, pos + 1)
            valid = keys >= 0
            keys = keys.clamp_min(0)
            slots = block_table[r, keys // block_size] * block_size + keys % block_size
            indices[cu[-1] + i] = torch.where(valid, slots, -1)
        cu.append(cu[-1] + q_len)

    s_kv = num_blocks * block_size
    kv = torch.randn((s_kv, 1, 576), device=device, dtype=torch.bfloat16)
    packed, _ = _pack_fp8_ds_mla(kv)
    packed[~written.to(device)] = UNSET_BYTE
    page_bytes = block_size * FP8_ROW_BYTES
    storage = torch.full(
        (num_blocks, page_bytes + page_pad),
        UNSET_BYTE,
        dtype=torch.uint8,
        device=device,
    )
    storage[:, :page_bytes] = packed.view(num_blocks, page_bytes)
    kv_cache = storage[:, :page_bytes].view(num_blocks, block_size, 1, FP8_ROW_BYTES)
    q = torch.randn((s_q, h_q, 576), device=device, dtype=torch.bfloat16)
    # Reference KV: unwritten rows are zero so masked gathers stay finite.
    ref_kv = _dequant_fp8_ds_mla_fp32(packed)
    ref_kv[~written.to(device)] = 0
    return (
        q,
        kv_cache,
        ref_kv,
        block_table.to(device),
        torch.tensor(cu, dtype=torch.int32, device=device),
        torch.tensor(seq_lens, dtype=torch.int32, device=device),
        indices.view(s_q, 1, window).to(device),
    )


@pytest.mark.parametrize("block_size", ACTIVE_SCOPE_PARAMS["block_size"])
@pytest.mark.parametrize("h_q", ACTIVE_SCOPE_PARAMS["h_q"])
@pytest.mark.parametrize("window", ACTIVE_SCOPE_PARAMS["window"])
@pytest.mark.parametrize("has_attn_sink", ACTIVE_SCOPE_PARAMS["has_attn_sink"])
def test_flash_mla_window_prefill(h_q, window, has_attn_sink, block_size):
    from deepklox import flash_mla_window_prefill

    _xe3p_or_skip()
    device = "xpu"
    torch.manual_seed(5)
    q, kv_cache, ref_kv, block_table, cu, seq_lens, indices = _paged_window_case(
        h_q, window, device, block_size=block_size
    )
    sm_scale = 576**-0.5
    attn_sink = (
        torch.randn((h_q,), device=device, dtype=torch.float32)
        if has_attn_sink
        else None
    )

    out, lse = flash_mla_window_prefill(
        q, kv_cache, block_table, cu, seq_lens, window, sm_scale, attn_sink=attn_sink
    )

    ref_out, _, _, ref_lse = reference_mla_sparse_prefill(
        q, ref_kv, indices, sm_scale, 512, attn_sink=attn_sink
    )
    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out.float(), ref_out.float(), atol=1e-2, rtol=1e-2)

    out_buf = torch.empty_like(out)
    flash_mla_window_prefill(
        q,
        kv_cache.view(torch.float8_e4m3fn),
        block_table,
        cu,
        seq_lens,
        window,
        sm_scale,
        attn_sink=attn_sink,
        out=out_buf,
    )
    torch.testing.assert_close(out_buf, out, atol=0, rtol=0)


@pytest.mark.parametrize("h_q", [8, 64])
def test_flash_mla_window_prefill_strided_pages(h_q):
    """Pages 64 bytes apart beyond their rows, as a page-outermost layout."""
    from deepklox import flash_mla_window_prefill

    _xe3p_or_skip()
    device, window = "xpu", 512
    torch.manual_seed(11)
    q, kv_cache, ref_kv, block_table, cu, seq_lens, indices = _paged_window_case(
        h_q, window, device, page_pad=64
    )
    assert not kv_cache.is_contiguous()
    sm_scale = 576**-0.5
    out, lse = flash_mla_window_prefill(
        q, kv_cache, block_table, cu, seq_lens, window, sm_scale
    )
    ref_out, _, _, ref_lse = reference_mla_sparse_prefill(
        q, ref_kv, indices, sm_scale, 512
    )
    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out.float(), ref_out.float(), atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("h_q", [8, 16, 32])
@pytest.mark.parametrize("window", [100, 512])
@pytest.mark.parametrize("as_3d", [True, False])
def test_flash_mla_window_prefill_layer_packed(h_q, window, as_3d):
    """Blocks inside a wider [num_blocks, rows, 656] buffer at a row offset, as
    BLHNC / BLNHC layer packing gives: page bases only 16-byte aligned."""
    from deepklox import flash_mla_window_prefill

    _xe3p_or_skip()
    device, block_size = "xpu", 64
    torch.manual_seed(11)
    q, kv_cache, _, block_table, cu, seq_lens, _ = _paged_window_case(
        h_q, window, device, block_size=block_size
    )
    sm_scale = 576**-0.5
    attn_sink = torch.randn((h_q,), device=device, dtype=torch.float32)

    num_blocks = kv_cache.shape[0]
    stride_rows = block_size + 37
    layer_offset_rows = 13
    backing = torch.full(
        (num_blocks, stride_rows, FP8_ROW_BYTES),
        UNSET_BYTE,
        device=device,
        dtype=torch.uint8,
    )
    backing[:, layer_offset_rows : layer_offset_rows + block_size] = (
        kv_cache.squeeze(2)
    )
    packed_kv = backing[:, layer_offset_rows : layer_offset_rows + block_size]
    if not as_3d:
        packed_kv = packed_kv.unsqueeze(2)
    assert packed_kv.data_ptr() % 64 != 0 and packed_kv.stride(0) % 64 != 0

    args = (block_table, cu, seq_lens, window, sm_scale)
    out, lse = flash_mla_window_prefill(q, kv_cache, *args, attn_sink=attn_sink)
    out_p, lse_p = flash_mla_window_prefill(q, packed_kv, *args, attn_sink=attn_sink)
    torch.testing.assert_close(lse_p, lse, atol=0, rtol=0)
    torch.testing.assert_close(out_p, out, atol=0, rtol=0)


def test_flash_mla_window_prefill_large_q():
    """|q| beyond the fp16 range must not overflow."""
    from deepklox import flash_mla_window_prefill

    _xe3p_or_skip()
    device, window, h_q = "xpu", 100, 16
    torch.manual_seed(13)
    q, kv_cache, ref_kv, block_table, cu, seq_lens, indices = _paged_window_case(
        h_q, window, device
    )
    q = q * 1.0e5
    sm_scale = 1.0e-6
    out, lse = flash_mla_window_prefill(
        q, kv_cache, block_table, cu, seq_lens, window, sm_scale
    )
    ref_out, _, _, ref_lse = reference_mla_sparse_prefill(
        q, ref_kv, indices, sm_scale, 512
    )
    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out.float(), ref_out.float(), atol=1e-2, rtol=1e-2)


def test_flash_mla_window_prefill_rejects():
    from deepklox import flash_mla_window_prefill

    _xe3p_or_skip()
    device = "xpu"
    q, kv_cache, _, block_table, cu, seq_lens, _ = _paged_window_case(8, 16, device)
    args = (block_table, cu, seq_lens, 16, 0.1)
    with pytest.raises(RuntimeError, match="h_q"):
        flash_mla_window_prefill(q[:, :4].contiguous(), kv_cache, *args)
    rows = kv_cache.reshape(-1, 1, FP8_ROW_BYTES)
    with pytest.raises(RuntimeError, match="power of 2"):
        n = rows.shape[0] // 48
        flash_mla_window_prefill(q, rows[: n * 48].view(n, 48, 1, FP8_ROW_BYTES), *args)
    with pytest.raises(RuntimeError, match="at least 32"):
        n = rows.shape[0] // 16
        flash_mla_window_prefill(q, rows[: n * 16].view(n, 16, 1, FP8_ROW_BYTES), *args)
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        shape = (kv_cache.shape[0] - 1,) + tuple(kv_cache.shape[1:])
        flash_mla_window_prefill(
            q, rows.view(-1)[8:].as_strided(shape, kv_cache.stride()), *args
        )
    with pytest.raises(RuntimeError, match="contiguous"):
        flash_mla_window_prefill(
            q.transpose(0, 1).contiguous().transpose(0, 1), kv_cache, *args
        )


@pytest.mark.parametrize("h_q", [16, 8])
def test_flash_mla_window_prefill_many_requests(h_q):
    """Many requests, after rows the kernel must leave untouched."""
    from deepklox import flash_mla_window_prefill

    _xe3p_or_skip()
    device, window, lead = "xpu", 512, 5
    torch.manual_seed(3)
    q, kv_cache, ref_kv, block_table, cu, seq_lens, indices = _paged_window_case(
        h_q, window, device, requests=MANY_REQUESTS, lead=lead
    )
    sm_scale = 576**-0.5
    attn_sink = torch.randn((h_q,), device=device, dtype=torch.float32)
    out = torch.full((q.shape[0], h_q, 512), 7.0, device=device, dtype=torch.bfloat16)
    _, lse = flash_mla_window_prefill(
        q,
        kv_cache,
        block_table,
        cu,
        seq_lens,
        window,
        sm_scale,
        attn_sink=attn_sink,
        out=out,
    )
    ref_out, _, _, ref_lse = reference_mla_sparse_prefill(
        q[lead:],
        ref_kv,
        indices[lead:],
        sm_scale,
        512,
        attn_sink=attn_sink,
    )
    assert bool((out[:lead] == 7.0).all())
    torch.testing.assert_close(lse[lead:], ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(
        out[lead:].float(), ref_out.float(), atol=1e-2, rtol=1e-2
    )
