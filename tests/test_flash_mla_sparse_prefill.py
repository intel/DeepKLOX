# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
import os
import torch
import pytest
from .utils import get_scope_params


FULL_SCOPE_PARAMS = {
    "default": {
        "has_attn_sink": [False, True],
        "has_topk_length": [False, True],
        "d_qk": [512, 576],
        "topk": [6, 512, 2048],
        "h_q": [6, 22, 64, 96],
        "s_q": [1, 32, 128],
    }
}

CI_SCOPE_PARAMS = {
    "default": {
        "has_attn_sink": [False, True],
        "has_topk_length": [False, True],
        "d_qk": [512, 576],
        "topk": [6, 512],
        "h_q": [6, 48],
        "s_q": [1, 128],
    }
}
ACTIVE_SCOPE_PARAMS = get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS)


def reference_mla_sparse_prefill(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int,
    topk_length: torch.Tensor | None = None,
    attn_sink: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """FP32 PyTorch reference for sparse MLA prefill with optional length mask and sink."""
    s_q, _, _ = q.shape
    s_kv = kv.shape[0]
    topk = indices.shape[-1]

    idx = indices.squeeze(1).to(torch.int64)
    valid = (idx >= 0) & (idx < s_kv)
    if topk_length is not None:
        positions = torch.arange(topk, device=idx.device).unsqueeze(0)
        valid = valid & (positions < topk_length.to(idx.device).unsqueeze(1))

    safe_idx = idx.clamp(0, s_kv - 1)
    gathered_kv = kv[:, 0, :].index_select(0, safe_idx.reshape(-1)).view(s_q, topk, -1).float()

    scores = torch.einsum("qhd,qkd->qhk", q.float(), gathered_kv) * sm_scale
    scores = scores.masked_fill(~valid.unsqueeze(1), float("-inf"))

    max_logits = scores.max(dim=-1).values
    raw_lse = torch.logsumexp(scores, dim=-1)

    denom_lse = (
        torch.logaddexp(raw_lse, torch.broadcast_to(attn_sink, raw_lse.shape))
        if attn_sink is not None
        else raw_lse
    )
    inf = torch.full_like(denom_lse, float("inf"))
    weights = torch.exp(scores - torch.where(torch.isneginf(denom_lse), inf, denom_lse).unsqueeze(-1))
    out_fp32 = torch.einsum("qhk,qkd->qhd", weights, gathered_kv[..., :d_v])

    lse = torch.where(torch.isneginf(raw_lse), inf, raw_lse)
    return out_fp32.to(kv.dtype), out_fp32, max_logits, lse


@pytest.mark.parametrize("has_attn_sink", ACTIVE_SCOPE_PARAMS["has_attn_sink"])
@pytest.mark.parametrize("has_topk_length", ACTIVE_SCOPE_PARAMS["has_topk_length"])
@pytest.mark.parametrize("topk", ACTIVE_SCOPE_PARAMS["topk"])
@pytest.mark.parametrize("d_qk", ACTIVE_SCOPE_PARAMS["d_qk"])
@pytest.mark.parametrize("h_q", ACTIVE_SCOPE_PARAMS["h_q"])
@pytest.mark.parametrize("s_q", ACTIVE_SCOPE_PARAMS["s_q"])
def test_flash_mla_sparse_prefill_fwd(s_q, h_q, d_qk, topk, has_topk_length, has_attn_sink):
    from deepklox import flash_mla_sparse_fwd
    device = "xpu"
    dtype = torch.bfloat16

    torch.manual_seed(88)

    s_kv = 16384
    h_kv = 1
    d_v = 512

    q = torch.randn((s_q, h_q, d_qk), device=device, dtype=dtype)
    kv = torch.randn((s_kv, h_kv, d_qk), device=device, dtype=dtype)
    indices = torch.full((s_q, h_kv, topk), s_kv, dtype=torch.int32, device=device)

    for t in range(s_q):
        for h in range(h_kv):
            i_i = torch.randperm(max(1, t))[:topk]
            indices[t, h, : len(i_i)] = i_i

    sm_scale = d_qk**-0.5

    topk_length = None
    if has_topk_length:
        topk_length = torch.randint(1, topk + 1, (s_q,), device=device, dtype=torch.int32)

    attn_sink = None
    if has_attn_sink:
        attn_sink = torch.randn((h_q,), device=device, dtype=torch.float32)

    ref_out, ref_out_fp32, ref_max_logits, ref_lse = reference_mla_sparse_prefill(
        q, kv, indices, sm_scale, d_v, topk_length=topk_length, attn_sink=attn_sink
    )

    out, max_logits, lse = flash_mla_sparse_fwd(
        q, kv, indices, sm_scale, d_v=d_v, attn_sink=attn_sink, topk_length=topk_length, return_softmax_lse=True
    )

    assert out.shape == (s_q, h_q, d_v)
    assert max_logits.shape == (s_q, h_q)
    assert lse.shape == (s_q, h_q)

    torch.testing.assert_close(max_logits, ref_max_logits, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out, ref_out, atol=1e-2, rtol=1e-2)

    out_tmp = torch.empty_like(out)
    res_no_lse = flash_mla_sparse_fwd(
        q, kv, indices, sm_scale, d_v=d_v, attn_sink=attn_sink, topk_length=topk_length, out=out_tmp, return_softmax_lse=False
    )
    assert res_no_lse is out_tmp
    torch.testing.assert_close(out_tmp, ref_out, atol=1e-2, rtol=1e-2)

    lse_tmp = torch.empty_like(lse)
    res_buf = flash_mla_sparse_fwd(
        q, kv, indices, sm_scale, d_v=d_v, attn_sink=attn_sink, topk_length=topk_length, out=out_tmp, lse=lse_tmp
    )
    out_with_buf, max_logits_with_buf, lse_with_buf = res_buf
    assert out_with_buf is out_tmp
    assert lse_with_buf is lse_tmp
    torch.testing.assert_close(out_tmp, ref_out, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(lse_tmp, ref_lse, atol=1e-3, rtol=1e-3)


# Token-parallel layout: BF16 workspace of compressed rows followed by SWA rows;
# each query takes causal compressed top-k plus its SWA window.
@pytest.mark.parametrize("h_q", [16, 64, 128])
def test_flash_mla_sparse_prefill_fwd_tpa_bf16(h_q):
    from deepklox import flash_mla_sparse_fwd
    device = "xpu"
    dtype = torch.bfloat16
    torch.manual_seed(7)

    s_q, d_qk, d_v = 128, 512, 512
    n_comp, n_swa, topk_comp, window, ratio = 1024, 2048, 512, 128, 4
    s_kv = n_comp + n_swa
    q = torch.randn((s_q, h_q, d_qk), device=device, dtype=dtype)
    kv = torch.randn((s_kv, 1, d_qk), device=device, dtype=dtype)

    pos = torch.arange(s_q) + (n_swa - s_q)
    indices = torch.full((s_q, topk_comp + window), -1, dtype=torch.int32)
    topk_length = torch.empty(s_q, dtype=torch.int32)
    for t in range(s_q):
        n_vis = min(n_comp, (int(pos[t]) + 1) // ratio)
        sel = torch.randperm(n_vis)[:topk_comp]
        indices[t, : len(sel)] = sel.to(torch.int32)
        w = torch.arange(int(pos[t]) - window + 1, int(pos[t]) + 1)
        indices[t, topk_comp:] = torch.where(w >= 0, n_comp + w, -1).to(torch.int32)
        topk_length[t] = topk_comp + window - (t % 7)
    indices = indices.view(s_q, 1, -1).to(device)
    topk_length = topk_length.to(device)
    attn_sink = torch.randn((h_q,), device=device, dtype=torch.float32)
    sm_scale = d_qk**-0.5

    ref_out, _, ref_max_logits, ref_lse = reference_mla_sparse_prefill(
        q, kv, indices, sm_scale, d_v, topk_length=topk_length, attn_sink=attn_sink
    )
    out, max_logits, lse = flash_mla_sparse_fwd(
        q, kv, indices, sm_scale, d_v=d_v, attn_sink=attn_sink, topk_length=topk_length, return_softmax_lse=True
    )
    torch.testing.assert_close(max_logits, ref_max_logits, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out, ref_out, atol=1e-2, rtol=1e-2)


# One length per group of consecutive query rows must match per-row lengths,
# on the fused path (kv_step 1) and the strided-KV fallback (kv_step 2).
@pytest.mark.parametrize("kv_step", [1, 2])
@pytest.mark.parametrize("h_q", [16, 64])
def test_flash_mla_sparse_prefill_fwd_grouped_topk_length(h_q, kv_step):
    from deepklox import flash_mla_sparse_fwd
    device = "xpu"
    dtype = torch.bfloat16
    torch.manual_seed(11)

    groups, rows, d_qk, d_v, topk, s_kv = 3, 5, 512, 512, 256, 4096
    s_q = groups * rows
    q = torch.randn((s_q, h_q, d_qk), device=device, dtype=dtype)
    kv = torch.randn((s_kv * kv_step, 1, d_qk), device=device, dtype=dtype)[::kv_step]
    indices = torch.randint(0, s_kv, (s_q, 1, topk), device=device, dtype=torch.int32)
    group_length = torch.tensor([topk, 1, 77], device=device, dtype=torch.int32)
    sm_scale = d_qk**-0.5

    expected = flash_mla_sparse_fwd(
        q, kv, indices, sm_scale, d_v=d_v,
        topk_length=group_length.repeat_interleave(rows), return_softmax_lse=True
    )
    actual = flash_mla_sparse_fwd(
        q, kv, indices, sm_scale, d_v=d_v, topk_length=group_length, return_softmax_lse=True
    )
    for a, e in zip(actual, expected):
        assert torch.equal(a, e)

    # A strided view of the lengths.
    padded = torch.stack((group_length, torch.zeros_like(group_length)), dim=1).flatten()
    strided = flash_mla_sparse_fwd(
        q, kv, indices, sm_scale, d_v=d_v, topk_length=padded[::2], return_softmax_lse=True
    )
    for a, e in zip(strided, expected):
        assert torch.equal(a, e)

    # Neither one entry per row nor a divisor of the rows: too short, too long.
    per_row = group_length.repeat_interleave(rows)
    for bad in (group_length[:2], torch.cat((per_row, group_length))):
        with pytest.raises(RuntimeError):
            flash_mla_sparse_fwd(q, kv, indices, sm_scale, d_v=d_v, topk_length=bad)


# V coordinates near the top of the BF16 range with scores that rise by 7 log2
# units per 32-key tile: the output stays finite only if the softmax weights
# never exceed 1 inside the kernel.
@pytest.mark.parametrize("h_q", [64, 128])
def test_flash_mla_sparse_prefill_large_v_rising_scores(h_q):
    from deepklox import flash_mla_sparse_fwd
    device = "xpu"
    dtype = torch.bfloat16

    s_q, d_qk, d_v, topk, tile = 128, 512, 512, 128, 32
    q = torch.zeros((s_q, h_q, d_qk), device=device, dtype=dtype)
    q[..., 0] = 1.0
    kv = torch.full((topk, 1, d_qk), 2.0**120, device=device, dtype=dtype)
    kv[:, 0, 0] = (torch.arange(topk, device=device) // tile) * (7 * 0.6931472)
    indices = (
        torch.arange(topk, dtype=torch.int32, device=device)
        .expand(s_q, 1, topk)
        .contiguous()
    )

    ref_out, _, ref_max_logits, ref_lse = reference_mla_sparse_prefill(
        q, kv, indices, 1.0, d_v
    )
    out, max_logits, lse = flash_mla_sparse_fwd(
        q, kv, indices, 1.0, d_v=d_v, return_softmax_lse=True
    )
    assert torch.isfinite(out).all()
    torch.testing.assert_close(max_logits, ref_max_logits, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out, ref_out, atol=1e-2, rtol=1e-2)


FP8_FULL_SCOPE_PARAMS = {
    "default": {
        "has_attn_sink": [False, True],
        "has_topk_length": [False, True],
        "topk": [88, 2048],
        "h_q": [8, 16, 64, 128],
        "s_q": [1, 64],
        "kv_view": ["flat", "paged"],
        # V32_NO_ROPE_RAW runs a smaller matrix, see
        # test_flash_mla_sparse_prefill_fp8_kvcache_raw512.
        "kv_format": ["v32"],
    }
}

FP8_CI_SCOPE_PARAMS = {
    "default": {
        "has_attn_sink": [True],
        "has_topk_length": [True],
        "topk": [88],
        "h_q": [8, 64],
        "s_q": [2],
        "kv_view": ["paged"],
        "kv_format": ["v32"],
    }
}
FP8_ACTIVE_SCOPE_PARAMS = get_scope_params(FP8_FULL_SCOPE_PARAMS, FP8_CI_SCOPE_PARAMS)

FP8_NOPE_DIM = 512
FP8_SCALE_GROUP = 128
FP8_ROW_BYTES = 656  # [512 e4m3 NoPE][4 float32 scales][64 bf16 RoPE]


def _to_bf16_ties_away(x: torch.Tensor) -> torch.Tensor:
    """fp32 -> bf16 rounding to nearest, ties away from zero (kernel dequant)."""
    bits = (x.contiguous().view(torch.int32) + 0x8000) & -0x10000
    return bits.view(torch.float32).to(torch.bfloat16)


def _pack_fp8_ds_mla(kv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize bf16 [s_kv, 1, 576] KV into fp8_ds_mla rows.

    Returns the packed [s_kv, 656] uint8 cache and the bf16 KV it dequantizes
    to (fp8 * scale rounded to bf16, as the kernel computes it).
    """
    s_kv = kv.shape[0]
    nope = kv[:, 0, :FP8_NOPE_DIM].float().view(s_kv, -1, FP8_SCALE_GROUP)
    scales = (nope.abs().amax(-1) / torch.finfo(torch.float8_e4m3fn).max).clamp_min(1e-6)
    nope_fp8 = (nope / scales.unsqueeze(-1)).to(torch.float8_e4m3fn)
    rope = kv[:, 0, FP8_NOPE_DIM:].contiguous()

    dequant = torch.empty_like(kv)
    dequant[:, 0, :FP8_NOPE_DIM] = _to_bf16_ties_away(
        (nope_fp8.float() * scales.unsqueeze(-1)).view(s_kv, FP8_NOPE_DIM)
    )
    dequant[:, 0, FP8_NOPE_DIM:] = rope

    packed = torch.empty((s_kv, FP8_ROW_BYTES), dtype=torch.uint8, device=kv.device)
    packed[:, :FP8_NOPE_DIM] = nope_fp8.view(s_kv, FP8_NOPE_DIM).view(torch.uint8)
    packed[:, FP8_NOPE_DIM:FP8_NOPE_DIM + 16] = scales.contiguous().view(torch.uint8)
    packed[:, FP8_NOPE_DIM + 16:] = rope.view(torch.uint8)
    return packed, dequant


# V32_NO_ROPE_RAW fp8 KV: 512 B/token, the first 512 bytes of a V3.2 row: 512
# unscaled e4m3 NoPE values, no scale bytes and no RoPE. "Raw" means no stored
# scales: the writer casts the 512-wide latent straight to e4m3, so the codes
# are the values. Used by GLM-5.3-Flash.
RAW_D_QK = 512
RAW_ROW_BYTES = RAW_D_QK  # [512 e4m3 NoPE] = 512, no scales
FP8_E4M3_MAX = torch.finfo(torch.float8_e4m3fn).max  # 448


def _pack_fp8_v32_no_rope_raw(kv: torch.Tensor) -> torch.Tensor:
    """Cast bf16 [s_kv, 1, 512] KV into packed [s_kv, 512] unscaled fp8 rows."""
    s_kv = kv.shape[0]
    assert kv.shape[-1] == RAW_D_QK
    # Bare cast; e4m3 has no inf, so clamp to its range as the writer must.
    nope_fp8 = (
        kv[:, 0, :].float().clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    )
    return nope_fp8.contiguous().view(s_kv, RAW_ROW_BYTES).view(torch.uint8)


def _dequant_fp8_v32_no_rope_raw_fp32(packed: torch.Tensor) -> torch.Tensor:
    """Exact fp32 [s_kv, 1, 512] KV from packed raw rows (the codes are values)."""
    raw = packed.view(torch.uint8)
    nope = raw[:, :RAW_D_QK].contiguous().view(torch.float8_e4m3fn).float()
    return nope.unsqueeze(1)


def _dequant_fp8_ds_mla_fp32(packed: torch.Tensor) -> torch.Tensor:
    """Exact fp32 [s_kv, 1, 576] KV from packed fp8_ds_mla rows."""
    s_kv = packed.shape[0]
    raw = packed.view(torch.uint8)
    nope = raw[:, :FP8_NOPE_DIM].contiguous().view(torch.float8_e4m3fn).float()
    scales = raw[:, FP8_NOPE_DIM:FP8_NOPE_DIM + 16].contiguous().view(torch.float32)
    rope = raw[:, FP8_NOPE_DIM + 16:].contiguous().view(torch.bfloat16).float()
    nope = (nope.view(s_kv, -1, FP8_SCALE_GROUP) * scales.unsqueeze(-1)).view(s_kv, -1)
    return torch.cat([nope, rope], dim=-1).unsqueeze(1)


@pytest.mark.parametrize("kv_format", FP8_ACTIVE_SCOPE_PARAMS["kv_format"])
@pytest.mark.parametrize("kv_view", FP8_ACTIVE_SCOPE_PARAMS["kv_view"])
@pytest.mark.parametrize("has_attn_sink", FP8_ACTIVE_SCOPE_PARAMS["has_attn_sink"])
@pytest.mark.parametrize("has_topk_length", FP8_ACTIVE_SCOPE_PARAMS["has_topk_length"])
@pytest.mark.parametrize("topk", FP8_ACTIVE_SCOPE_PARAMS["topk"])
@pytest.mark.parametrize("h_q", FP8_ACTIVE_SCOPE_PARAMS["h_q"])
@pytest.mark.parametrize("s_q", FP8_ACTIVE_SCOPE_PARAMS["s_q"])
def test_flash_mla_sparse_prefill_fp8_kvcache(
    s_q, h_q, topk, has_topk_length, has_attn_sink, kv_view, kv_format
):
    """The packed fp8 source must match attention on its exact dequantized KV.

    v32 is the DeepSeek V3.2 fp8_ds_mla cache (656 B rows, d_qk=576);
    v32_no_rope_raw is the 512 B row cache of unscaled e4m3 codes with no scale
    bytes and no RoPE (d_qk=512). The host infers both from the row width.
    """
    from deepklox import flash_mla_sparse_fwd, flash_mla_with_kvcache
    device = "xpu"
    dtype = torch.bfloat16
    torch.manual_seed(7)

    s_kv, block_size, d_v = 16384, 64, 512
    if kv_format == "v32_no_rope_raw":
        d_qk, row_bytes = RAW_D_QK, RAW_ROW_BYTES
    else:
        d_qk, row_bytes = 576, FP8_ROW_BYTES
    q = torch.randn((s_q, h_q, d_qk), device=device, dtype=dtype)
    kv = torch.randn((s_kv, 1, d_qk), device=device, dtype=dtype)
    if kv_format == "v32_no_rope_raw":
        packed = _pack_fp8_v32_no_rope_raw(kv)
    else:
        packed, _ = _pack_fp8_ds_mla(kv)
    if kv_view == "paged":
        packed = packed.view(s_kv // block_size, block_size, 1, row_bytes)
        packed = packed.view(torch.float8_e4m3fn)
    else:
        packed = packed.view(s_kv, 1, 1, row_bytes)

    # Random slots across the whole cache, with -1 and out-of-range padding.
    indices = torch.stack(
        [torch.randperm(s_kv, device=device)[:topk] for _ in range(s_q)]
    ).to(torch.int32).view(s_q, 1, topk)
    indices[:, :, ::7] = -1
    indices[:, :, 3::11] = s_kv

    sm_scale = d_qk**-0.5
    topk_length = (
        torch.randint(1, topk + 1, (s_q,), device=device, dtype=torch.int32)
        if has_topk_length else None
    )
    attn_sink = (
        torch.randn((h_q,), device=device, dtype=torch.float32)
        if has_attn_sink else None
    )

    # Each query token is one decode-interface request (b = s_q, s_q = 1).
    out, lse = flash_mla_with_kvcache(
        q.unsqueeze(1), packed, None, None, d_v, softmax_scale=sm_scale,
        is_fp8_kvcache=True, indices=indices, attn_sink=attn_sink,
        topk_length=topk_length, return_softmax_lse=True, is_prefill=True,
    )
    out, lse = out.squeeze(1), lse.squeeze(1)

    # The kernel applies scales in fp32, so compare to an fp32 dequant.
    flat_packed = packed.view(s_kv, row_bytes)
    ref_kv = (
        _dequant_fp8_v32_no_rope_raw_fp32(flat_packed)
        if kv_format == "v32_no_rope_raw"
        else _dequant_fp8_ds_mla_fp32(flat_packed)
    )
    ref_out, _, _, ref_lse = reference_mla_sparse_prefill(
        q,
        ref_kv,
        indices,
        sm_scale,
        d_v,
        topk_length=topk_length,
        attn_sink=attn_sink,
    )
    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out.float(), ref_out.float(), atol=1e-2, rtol=1e-2)

    # Test prefill with pre-allocated out and lse buffers
    out_buf = torch.empty((s_q, 1, h_q, d_v), dtype=torch.bfloat16, device=device)
    lse_buf = torch.empty((s_q, 1, h_q), dtype=torch.float32, device=device)
    out_with_buf, lse_with_buf = flash_mla_with_kvcache(
        q.unsqueeze(1), packed, None, None, d_v, softmax_scale=sm_scale,
        is_fp8_kvcache=True, indices=indices, attn_sink=attn_sink,
        topk_length=topk_length, is_prefill=True, out=out_buf, lse=lse_buf,
    )
    assert out_with_buf is out_buf
    assert lse_with_buf is lse_buf
    torch.testing.assert_close(lse_buf.squeeze(1), ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out_buf.squeeze(1).float(), ref_out.float(), atol=1e-2, rtol=1e-2)

    with pytest.raises(ValueError, match="is_prefill"):
        flash_mla_sparse_fwd(q, packed, indices, sm_scale, d_v=d_v)


# V32_NO_ROPE_RAW through the fp8 kvcache test above, on GLM-5.3-Flash sized
# shapes (h_q 16 and 64 per rank) instead of the full sweep.
RAW512_KVCACHE_FULL_SCOPE_PARAMS = {
    "default": {
        "has_attn_sink": [False, True],
        "has_topk_length": [False, True],
        "topk": [88],
        "h_q": [16, 64],
        "s_q": [1, 64],
        "kv_view": ["flat", "paged"],
    }
}

RAW512_KVCACHE_CI_SCOPE_PARAMS = {
    "default": {
        "has_attn_sink": [True],
        "has_topk_length": [True],
        "topk": [88],
        "h_q": [64],
        "s_q": [2],
        "kv_view": ["paged"],
    }
}
RAW512_KVCACHE_ACTIVE_SCOPE_PARAMS = get_scope_params(
    RAW512_KVCACHE_FULL_SCOPE_PARAMS, RAW512_KVCACHE_CI_SCOPE_PARAMS
)


@pytest.mark.parametrize("kv_view", RAW512_KVCACHE_ACTIVE_SCOPE_PARAMS["kv_view"])
@pytest.mark.parametrize(
    "has_attn_sink", RAW512_KVCACHE_ACTIVE_SCOPE_PARAMS["has_attn_sink"]
)
@pytest.mark.parametrize(
    "has_topk_length", RAW512_KVCACHE_ACTIVE_SCOPE_PARAMS["has_topk_length"]
)
@pytest.mark.parametrize("topk", RAW512_KVCACHE_ACTIVE_SCOPE_PARAMS["topk"])
@pytest.mark.parametrize("h_q", RAW512_KVCACHE_ACTIVE_SCOPE_PARAMS["h_q"])
@pytest.mark.parametrize("s_q", RAW512_KVCACHE_ACTIVE_SCOPE_PARAMS["s_q"])
def test_flash_mla_sparse_prefill_fp8_kvcache_raw512(
    s_q, h_q, topk, has_topk_length, has_attn_sink, kv_view
):
    test_flash_mla_sparse_prefill_fp8_kvcache(
        s_q, h_q, topk, has_topk_length, has_attn_sink, kv_view, "v32_no_rope_raw"
    )


RAW512_FULL_SCOPE_PARAMS = {
    "default": {
        "has_topk_length": [False, True],
        "h_q": [8, 64],
        "s_q_topk": [(1, 512), (48, 512), (4, 512), (48, 160)],
    }
}

RAW512_CI_SCOPE_PARAMS = {
    "default": {
        "has_topk_length": [True],
        "h_q": [64],
        "s_q_topk": [(1, 512), (48, 160)],
    }
}
RAW512_ACTIVE_SCOPE_PARAMS = get_scope_params(
    RAW512_FULL_SCOPE_PARAMS, RAW512_CI_SCOPE_PARAMS
)


@pytest.mark.parametrize(
    "has_topk_length", RAW512_ACTIVE_SCOPE_PARAMS["has_topk_length"]
)
@pytest.mark.parametrize("h_q", RAW512_ACTIVE_SCOPE_PARAMS["h_q"])
@pytest.mark.parametrize("s_q,topk", RAW512_ACTIVE_SCOPE_PARAMS["s_q_topk"])
def test_flash_mla_sparse_prefill_fp8_raw512_matches_bf16(
    s_q, topk, h_q, has_topk_length
):
    """Every e4m3 code is exactly representable in bf16, so fp8 prefill on
    unscaled V32_NO_ROPE_RAW rows must match the fp32 reference and bf16
    prefill on the same values. At h_q % 64 == 0 both run 64-head blocks:
    (s_q, topk) = (4, 512) splits the keys and (48, 160) does not.
    """
    from deepklox import flash_mla_sparse_fwd, flash_mla_with_kvcache

    device = "xpu"
    torch.manual_seed(13)

    s_kv, d_v = 8192, 512
    sm_scale = RAW_D_QK**-0.5
    q = torch.randn((s_q, h_q, RAW_D_QK), device=device, dtype=torch.bfloat16)
    kv_fp8 = torch.randn((s_kv, RAW_D_QK), device=device).to(torch.float8_e4m3fn)
    kv_bf16 = kv_fp8.to(torch.bfloat16).view(s_kv, 1, RAW_D_QK)  # exact
    packed = kv_fp8.view(torch.uint8).view(s_kv, 1, 1, RAW_ROW_BYTES)

    # Random slots plus -1 and out-of-range padding in every row.
    indices = torch.randint(0, s_kv, (s_q, 1, topk), device=device, dtype=torch.int32)
    indices[:, 0, -2] = -1
    indices[:, 0, -1] = s_kv + 5
    topk_length = None
    if has_topk_length:
        topk_length = torch.randint(
            1, topk + 1, (s_q,), device=device, dtype=torch.int32
        )

    bf16_out, _, bf16_lse = flash_mla_sparse_fwd(
        q,
        kv_bf16,
        indices,
        sm_scale,
        d_v=d_v,
        topk_length=topk_length,
        return_softmax_lse=True,
    )
    out, lse = flash_mla_with_kvcache(
        q.unsqueeze(1),
        packed,
        None,
        None,
        d_v,
        softmax_scale=sm_scale,
        is_fp8_kvcache=True,
        indices=indices,
        topk_length=topk_length,
        return_softmax_lse=True,
        is_prefill=True,
    )
    out, lse = out.squeeze(1), lse.squeeze(1)

    ref_out, _, _, ref_lse = reference_mla_sparse_prefill(
        q, kv_bf16, indices, sm_scale, d_v, topk_length=topk_length
    )
    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out.float(), ref_out.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(lse, bf16_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out, bf16_out, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize(
    "d_qk,row_bytes",
    [
        (576, RAW_ROW_BYTES),  # V3.2 query on 512-byte raw rows
        (512, FP8_ROW_BYTES),  # d_qk=512 query on fp8_ds_mla rows
        (512, 584),  # DeepSeek V4 decode cache has no prefill kernel
        (576, 528),  # V3.2 query on a V4.1 paged cache
        (576, 584),  # nor with a V3.2 query
        (512, 600),  # no layout packs 600 bytes per token
    ],
)
def test_flash_mla_sparse_prefill_fp8_rejects_layout_mismatch(d_qk, row_bytes):
    """Prefill serves (d_qk=576, 656 B) fp8_ds_mla rows, (d_qk=512, 512 B)
    unscaled V32_NO_ROPE_RAW rows and the (d_qk=512) V4.1 paged 528 B cache,
    all inferred from the width; a crossed pair, an unknown width or a
    decode-only cache must be refused, not misread."""
    from deepklox import _C, flash_mla_with_kvcache

    device = "xpu"
    s_q, h_q, s_kv, topk, d_v = 2, 8, 256, 16, 512
    q = torch.randn((s_q, h_q, d_qk), device=device, dtype=torch.bfloat16)
    packed = torch.zeros((s_kv, 1, 1, row_bytes), device=device, dtype=torch.uint8)
    indices = (
        torch.arange(topk, device=device, dtype=torch.int32)
        .expand(s_q, 1, topk)
        .contiguous()
    )
    sm_scale = d_qk**-0.5

    with pytest.raises((ValueError, RuntimeError)):
        flash_mla_with_kvcache(
            q.unsqueeze(1),
            packed,
            None,
            None,
            d_v,
            softmax_scale=sm_scale,
            is_fp8_kvcache=True,
            indices=indices,
            is_prefill=True,
        )
    # The op itself must hold the same line when called without the Python
    # guard.
    with pytest.raises(RuntimeError):
        _C.sparse_prefill_fwd(
            q,
            packed,
            indices,
            sm_scale,
            d_v,
            None,
            None,
            None,
            False,
            None,
            None,
            None,
        )


def test_flash_mla_sparse_prefill_fp8_raw512_rejects_strided_or_misaligned():
    """Flat packed rows are addressed as base + slot * 512 bytes, so a cache
    whose rows are not contiguous or whose base is not 16-byte aligned must be
    refused rather than gathered from the wrong bytes."""
    from deepklox import flash_mla_with_kvcache

    device = "xpu"
    s_q, h_q, s_kv, topk, d_v = 2, 8, 256, 16, 512
    q = torch.randn((s_q, h_q, RAW_D_QK), device=device, dtype=torch.bfloat16)
    indices = (
        torch.arange(topk, device=device, dtype=torch.int32)
        .expand(s_q, 1, topk)
        .contiguous()
    )

    def run(packed):
        return flash_mla_with_kvcache(
            q.unsqueeze(1),
            packed,
            None,
            None,
            d_v,
            softmax_scale=RAW_D_QK**-0.5,
            is_fp8_kvcache=True,
            indices=indices,
            is_prefill=True,
        )

    # Rows padded to 528 bytes and viewed as 512: the right width on the wrong
    # row stride.
    padded = torch.zeros(
        (s_kv, 1, 1, RAW_ROW_BYTES + 16), device=device, dtype=torch.uint8
    )
    strided = padded[..., :RAW_ROW_BYTES]
    assert strided.shape[-1] == RAW_ROW_BYTES and not strided.is_contiguous()
    with pytest.raises(RuntimeError, match="contiguous"):
        run(strided)

    # Contiguous rows that start 8 bytes into an aligned allocation.
    storage = torch.zeros(s_kv * RAW_ROW_BYTES + 16, device=device, dtype=torch.uint8)
    misaligned = storage[8 : 8 + s_kv * RAW_ROW_BYTES].view(s_kv, 1, 1, RAW_ROW_BYTES)
    assert misaligned.is_contiguous() and misaligned.data_ptr() % 16 == 8
    with pytest.raises(RuntimeError, match="aligned"):
        run(misaligned)


V4_BF16_FULL_SCOPE_PARAMS = {
    "cases": [
        (512, 16, 4, 512, 1),  # SplitK BF16_512 h_q=16
        (512, 32, 4, 512, 1),  # SplitK BF16_512 h_q=32
        (512, 64, 4, 512, 1),  # SplitK BF16_512
        (512, 128, 4, 512, 1),  # SplitK BF16_512 h_q=128
        (512, 16, 80, 512, 1),  # HSplit narrow h_q=16 BF16_512
        (512, 32, 80, 512, 2),  # HSplit narrow h_q=32 + strided BF16_512 KV
        (512, 64, 80, 512, 1),  # HSplit IntraCore32 BF16_512
        (512, 128, 40, 256, 2),  # HSplit h_q=128 + strided BF16_512 KV
        (576, 16, 4, 512, 1),  # SplitK BF16_576 h_q=16
        (576, 32, 4, 512, 1),  # SplitK BF16_576 h_q=32
        (576, 16, 160, 512, 1),  # HSplit narrow h_q=16 BF16_576
        (576, 32, 120, 512, 2),  # HSplit narrow h_q=32 + strided BF16_576 KV
    ],
    "reject_multi_kv": [
        (d_qk, h_q, s_q)
        for d_qk in (512, 576)
        for h_q, s_q in ((16, 4), (32, 4), (64, 4), (64, 80))
    ],
}
V4_BF16_CI_SCOPE_PARAMS = {
    "cases": [
        (512, 16, 4, 512, 1),  # SplitK BF16_512 h_q=16
        (512, 64, 80, 512, 1),  # HSplit IntraCore32 BF16_512
        (512, 128, 40, 256, 2),  # HSplit h_q=128 + strided BF16_512 KV
        (576, 16, 4, 512, 1),  # SplitK BF16_576 h_q=16
        (576, 16, 160, 512, 1),  # HSplit narrow h_q=16 BF16_576
        (576, 32, 120, 512, 2),  # HSplit narrow h_q=32 + strided BF16_576 KV
    ],
    "reject_multi_kv": [(512, 16, 4), (576, 16, 80)],
}
V4_BF16_ACTIVE_SCOPE_PARAMS = get_scope_params(
    {"default": V4_BF16_FULL_SCOPE_PARAMS},
    {"default": V4_BF16_CI_SCOPE_PARAMS},
)


@pytest.mark.parametrize(
    "d_qk,h_q,s_q,topk,kv_step",
    V4_BF16_ACTIVE_SCOPE_PARAMS["cases"],
)
def test_flash_mla_v4_bf16_hsplit_and_splitk(d_qk, h_q, s_q, topk, kv_step):
    """Flat BF16 d_qk in {512, 576} sparse prefill routed through bf16_hsplit
    (wide + narrow h_q=16/32) and Split-K with per-head attn_sink, topk_length
    (including 0 / lonely query), and strided 16-byte-aligned KV rows."""
    import deepklox
    from deepklox import flash_mla_sparse_fwd

    if not deepklox._C.is_xe3p():
        pytest.skip("V4 BF16 sparse prefill needs an Xe3P device")
    device = "xpu"
    torch.manual_seed(3601 + d_qk + h_q + s_q + kv_step)
    s_kv, d_v = 2048, 512
    sm_scale = d_qk**-0.5

    q = torch.randn((s_q, h_q, d_qk), device=device, dtype=torch.bfloat16) * 0.4
    kv_base = (
        torch.randn((s_kv * kv_step, 1, d_qk), device=device, dtype=torch.bfloat16)
        * 0.4
    )
    kv = kv_base[::kv_step]
    indices = torch.randint(0, s_kv, (s_q, 1, topk), device=device, dtype=torch.int32)
    topk_length = torch.randint(1, topk + 1, (s_q,), device=device, dtype=torch.int32)
    topk_length[0] = 0  # lonely query: out == 0, lse == +inf, max_logits == -inf
    attn_sink = torch.linspace(-1.5, 2.0, h_q, device=device, dtype=torch.float32)

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.XPU]
    ) as prof:
        out, max_logits, lse = flash_mla_sparse_fwd(
            q,
            kv,
            indices,
            sm_scale,
            d_v=d_v,
            attn_sink=attn_sink,
            topk_length=topk_length,
            return_softmax_lse=True,
        )
        torch.xpu.synchronize()
    kernel_names = [e.key for e in prof.key_averages()]
    disable_fused = os.environ.get(
        "DEEPKLOX_SPARSE_PREFILL_DISABLE_FUSED", ""
    ).startswith("1")
    disable_v4 = os.environ.get("DEEPKLOX_SPARSE_PREFILL_V4", "").startswith("0")
    disable_splitk = os.environ.get(
        "DEEPKLOX_SPARSE_PREFILL_V4_SPLITK", ""
    ).startswith("0")
    cores = torch.xpu.get_device_properties(device).gpu_subslice_count
    units = s_q * max(1, h_q // 64)
    tiles = (topk + 31) // 32
    splitk_fallback = (
        disable_splitk
        and 4 * units < 3 * cores
        and tiles > 4 * max(units - 1, 1)
    )
    ran_v4e = any(
        "FlashMlaBf16HSplit" in n or "FlashMlaSplitK1Kernel" in n
        for n in kernel_names
    )
    if not disable_v4 and not disable_fused and not splitk_fallback:
        assert ran_v4e, kernel_names

    ref_out, _, ref_max_logits, ref_lse = reference_mla_sparse_prefill(
        q, kv, indices, sm_scale, d_v, topk_length=topk_length, attn_sink=attn_sink
    )
    if not ran_v4e:
        # Legacy prefill fallbacks (used when V4, fused prefill, or V4 Split-K
        # small-grid dispatch is disabled) write a finite negative sentinel for
        # lonely rows (topk_length == 0); check non-empty rows for max_logits.
        torch.testing.assert_close(
            max_logits[1:], ref_max_logits[1:], atol=1e-3, rtol=1e-3
        )
    else:
        torch.testing.assert_close(max_logits, ref_max_logits, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out, ref_out, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("d_qk,h_q,s_q", V4_BF16_ACTIVE_SCOPE_PARAMS["reject_multi_kv"])
def test_flash_mla_v4_bf16_rejects_multi_kv_head(d_qk, h_q, s_q):
    """Flat BF16 V4 gate must require h_kv == 1 so multi-KV-head inputs reach
    the existing rejection instead of silently reading only KV head 0."""
    import deepklox
    from deepklox import flash_mla_sparse_fwd

    if not deepklox._C.is_xe3p():
        pytest.skip("V4 BF16 sparse prefill needs an Xe3P device")
    device = "xpu"
    h_kv, s_kv, topk = 2, 64, 32
    q = torch.randn((s_q, h_q, d_qk), device=device, dtype=torch.bfloat16)
    kv = torch.randn((s_kv, h_kv, d_qk), device=device, dtype=torch.bfloat16)
    indices = torch.randint(
        0, s_kv, (s_q, h_kv, topk), device=device, dtype=torch.int32
    )
    with pytest.raises(RuntimeError, match="h_kv"):
        flash_mla_sparse_fwd(q, kv, indices, d_qk**-0.5, d_v=512)
