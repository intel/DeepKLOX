# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unit tests for DeepKloX QSA sparse attention with OCP MXFP4 main KV cache
(144 B/head) and native head_group = 4, 8."""

import math

import pytest
import torch

import deepklox
from deepklox import _C

pytestmark = pytest.mark.skipif(
    not (torch.xpu.is_available() and hasattr(_C, "qsa_sparse_paged_attention")),
    reason="requires an XPU build with DEEPKLOX_ENABLED_KERNELS=qsa",
)


# Shared accuracy tolerances for OCP MXFP4 (E2M1 + UE8M0) attention vs FP32 reference:
# BF16 softmax weights P (~2^-8 rel step) accumulated in FP32 and rounded to BF16 output
# over up to 2048 tokens on unit-variance inputs.
MXFP4_ATOL = 0.03
MXFP4_PARITY_ATOL = 0.02


def _call_or_skip(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except RuntimeError as exc:
        msg = str(exc)
        if "was not built" in msg or "device is not Xe3P" in msg:
            pytest.skip(msg)
        raise


def _require_xe3p():
    if not _C.is_xe3p():
        pytest.skip("QSA requires a CRI (Xe3P) device")


E2M1_TABLE = torch.tensor(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=torch.float32,
)


def quantize_mxfp4_ref(x_bf16: torch.Tensor) -> torch.Tensor:
    """Quantize BF16 [..., 256] -> OCP MXFP4 inline uint8 [..., 144]
    (128 B packed E2M1 + 8 B UE8M0 scales + 8 B 16B-alignment pad)."""
    orig_shape = x_bf16.shape[:-1]
    x = x_bf16.float().reshape(-1, 8, 32)
    amax = x.abs().amax(dim=-1)
    is_zero = amax == 0.0
    exp = torch.ceil(
        torch.log2(torch.where(is_zero, torch.ones_like(amax), amax / 6.0))
    ).clamp(-126.0, 127.0)
    scale_e8m0 = torch.where(
        is_zero,
        torch.zeros_like(exp, dtype=torch.int32),
        exp.to(torch.int32) + 127,
    ).to(torch.uint8)
    inv_scale = torch.where(
        is_zero, torch.zeros_like(exp), torch.exp2(-exp)
    ).unsqueeze(-1)
    s = x * inv_scale
    a = s.abs()
    mag = (
        (a > 0.25).to(torch.int32)
        + (a >= 0.75).to(torch.int32)
        + (a > 1.25).to(torch.int32)
        + (a >= 1.75).to(torch.int32)
        + (a > 2.50).to(torch.int32)
        + (a >= 3.50).to(torch.int32)
        + (a > 5.00).to(torch.int32)
    )
    code = (torch.where(s < 0.0, 8, 0) | mag).to(torch.uint8).reshape(-1, 128, 2)
    packed = code[..., 0] | (code[..., 1] << 4)
    out = torch.zeros((packed.shape[0], 144), dtype=torch.uint8, device=x_bf16.device)
    out[:, :128] = packed
    out[:, 128:136] = scale_e8m0
    return out.reshape(*orig_shape, 144)


def dequantize_mxfp4_ref(packed144: torch.Tensor) -> torch.Tensor:
    """Dequantize uint8 [..., 144] -> float64 [..., 256] (rounded via bf16)."""
    orig_shape = packed144.shape[:-1]
    flat = packed144.reshape(-1, 144).cpu()
    data = flat[:, :128]
    scales = flat[:, 128:136].to(torch.int32)
    lo = (data & 0xF).to(torch.long)
    hi = (data >> 4).to(torch.long)
    vals = torch.stack([E2M1_TABLE[lo], E2M1_TABLE[hi]], dim=-1).reshape(-1, 8, 32)
    sf = torch.where(
        scales == 0,
        torch.zeros_like(scales, dtype=torch.float32),
        torch.exp2((scales - 127).float()),
    )
    out = (vals * sf.unsqueeze(-1)).to(torch.bfloat16).to(torch.float64)
    return out.reshape(*orig_shape, 256)


def ref_sparse_attn(q, k_deq_f64, v_deq_f64, indices, block_table, token_to_req, sm_scale, gate=None):
    rows, n_heads, head_dim = q.shape
    _, page_size, n_kv_heads, _ = k_deq_f64.shape
    group = n_heads // n_kv_heads
    q_f64 = q.cpu().to(torch.float64)
    idx_cpu = indices.cpu()
    bt_cpu = block_table.cpu()
    t2r_cpu = token_to_req.cpu()
    out = torch.zeros((rows, n_heads, head_dim), dtype=torch.float64)
    for r in range(rows):
        req = int(t2r_cpu[r].item())
        toks = idx_cpu[r]
        valid = toks >= 0
        if not valid.any():
            continue
        vtoks = toks[valid]
        pages = bt_cpu[req, vtoks // page_size]
        offs = vtoks % page_size
        k_sel = k_deq_f64[pages, offs]
        v_sel = v_deq_f64[pages, offs]
        for kvh in range(n_kv_heads):
            q_g = q_f64[r, kvh * group : (kvh + 1) * group]
            scores = (q_g @ k_sel[:, kvh].T) * sm_scale
            probs = torch.softmax(scores, dim=-1)
            out[r, kvh * group : (kvh + 1) * group] = probs @ v_sel[:, kvh]
    if gate is not None:
        out = out * torch.sigmoid(gate.cpu().to(torch.float64))
    return out.to(torch.bfloat16)


@pytest.mark.parametrize("head_group", [4, 8, 12])
@pytest.mark.parametrize("dtype_mode", ["bf16", "mxfp4"])
@pytest.mark.parametrize("override", ["prefill", "1x1", "1x4", "4x2"])
def test_qsa_mxfp4_and_head_groups(head_group, dtype_mode, override, monkeypatch):
    _require_xe3p()
    monkeypatch.setenv("DEEPKLOX_QSA_DECODE", override)
    torch.manual_seed(42 + head_group)
    rows = 16 if override == "prefill" else 8
    topk = 67
    num_kv_heads = 2
    num_heads = num_kv_heads * head_group
    page_size = 64
    num_pages = 16
    num_reqs = 4
    use_gate = override in ("prefill", "1x4")

    q = torch.randn((rows, num_heads, 256), dtype=torch.bfloat16, device="xpu") * 0.5
    k_bf16 = torch.randn((num_pages, page_size, num_kv_heads, 256), dtype=torch.bfloat16, device="xpu") * 0.5
    v_bf16 = torch.randn((num_pages, page_size, num_kv_heads, 256), dtype=torch.bfloat16, device="xpu") * 0.5
    block_table = torch.arange(num_pages, dtype=torch.int32, device="xpu").unsqueeze(0).repeat(num_reqs, 1)
    token_to_req = torch.arange(rows, dtype=torch.int32, device="xpu") % num_reqs
    indices = torch.randint(0, 512, (rows, topk), dtype=torch.int32, device="xpu")
    indices[:, -3:] = -1
    gate = torch.randn_like(q) if use_gate else None
    sm_scale = 1.0 / math.sqrt(256.0)

    if dtype_mode == "bf16":
        kc, vc = k_bf16, v_bf16
        k_deq, v_deq = k_bf16.cpu().to(torch.float64), v_bf16.cpu().to(torch.float64)
    else:
        kc = quantize_mxfp4_ref(k_bf16)
        vc = quantize_mxfp4_ref(v_bf16)
        k_deq, v_deq = dequantize_mxfp4_ref(kc), dequantize_mxfp4_ref(vc)

    out = torch.empty_like(q)
    _call_or_skip(deepklox.qsa_sparse_paged_attention, 
        q, kc, vc, indices, block_table, token_to_req,
        out=out, sm_scale=sm_scale, output_gate=gate,
    )
    torch.xpu.synchronize()
    ref = ref_sparse_attn(q, k_deq, v_deq, indices, block_table, token_to_req, sm_scale, gate)
    max_err = (out.cpu().float() - ref.float()).abs().max().item()
    assert max_err < MXFP4_ATOL, f"max_err={max_err}"


def test_qsa_mxfp4_blocks_and_non_pow2_page():
    """Verify non-power-of-2 page_size=3776 across the page boundary with a
    non-identity block table against the independent dequantized reference."""
    _require_xe3p()
    torch.manual_seed(7)
    num_kv_heads, g = 2, 8
    num_heads = num_kv_heads * g
    page_size = 3776  # 944 compression blocks of size 4
    num_pages = 3
    kv_buf = torch.zeros((num_pages, page_size, num_kv_heads, 288), dtype=torch.uint8, device="xpu").transpose(1, 2)
    kc, vc = kv_buf.transpose(1, 2).split(144, dim=-1)

    # Non-identity block table: logical page 0 -> physical page 2, logical page 1 -> physical page 0.
    # Populate tokens at the end of logical page 0 (3744..3775 -> phys 2, offs 3744..3775)
    # and start of logical page 1 (3776..3807 -> phys 0, offs 0..31).
    k_p0 = quantize_mxfp4_ref(torch.randn((32, num_kv_heads, 256), dtype=torch.bfloat16, device="xpu") * 0.5)
    v_p0 = quantize_mxfp4_ref(torch.randn((32, num_kv_heads, 256), dtype=torch.bfloat16, device="xpu") * 0.5)
    k_p1 = quantize_mxfp4_ref(torch.randn((32, num_kv_heads, 256), dtype=torch.bfloat16, device="xpu") * 0.5)
    v_p1 = quantize_mxfp4_ref(torch.randn((32, num_kv_heads, 256), dtype=torch.bfloat16, device="xpu") * 0.5)
    kc[2, 3744:3776].copy_(k_p0)
    vc[2, 3744:3776].copy_(v_p0)
    kc[0, 0:32].copy_(k_p1)
    vc[0, 0:32].copy_(v_p1)

    rows = 16
    q = torch.randn((rows, num_heads, 256), dtype=torch.bfloat16, device="xpu") * 0.5
    gate = torch.randn_like(q)
    bt = torch.tensor([[2, 0]], dtype=torch.int32, device="xpu")
    t2r = torch.zeros(rows, dtype=torch.int32, device="xpu")
    # Compression blocks 936..951 expand to tokens 3744..3807 (straddling 3776!)
    blk_idx = torch.arange(936, 952, dtype=torch.int32, device="xpu").unsqueeze(0).repeat(rows, 1)
    q_pos = torch.full((rows,), 3807, dtype=torch.int64, device="xpu")
    seq_lens = torch.tensor([3808], dtype=torch.int32, device="xpu")
    slot_map = torch.arange(rows, dtype=torch.int64, device="xpu")
    sm_scale = 1.0 / 16.0

    out_blk = torch.empty_like(q)
    _call_or_skip(deepklox.qsa_sparse_paged_attention_blocks, 
        q, kc, vc, blk_idx, q_pos, seq_lens, slot_map, 4, bt, t2r,
        out=out_blk, sm_scale=sm_scale, output_gate=gate,
    )
    tok_idx = torch.arange(3744, 3808, dtype=torch.int32, device="xpu").unsqueeze(0).repeat(rows, 1)
    out_tok = torch.empty_like(q)
    _call_or_skip(deepklox.qsa_sparse_paged_attention, 
        q, kc, vc, tok_idx, bt, t2r,
        out=out_tok, sm_scale=sm_scale, output_gate=gate,
    )
    torch.xpu.synchronize()
    assert (out_blk.float() - out_tok.float()).abs().max().item() == 0.0

    # Compare against independent reference
    k_deq = dequantize_mxfp4_ref(kc)
    v_deq = dequantize_mxfp4_ref(vc)
    ref = ref_sparse_attn(q, k_deq, v_deq, tok_idx, bt, t2r, sm_scale, gate)
    max_err = (out_blk.cpu().float() - ref.float()).abs().max().item()
    assert max_err < MXFP4_ATOL, f"cross-page max_err={max_err}"


@pytest.mark.parametrize("head_group", [8, 12])
def test_qsa_mxfp4_high_ue8m0_scale_241(head_group, monkeypatch):
    """UE8M0 scale 241 (2^114) must decode without saturating in both BDPAS
    (g=8) and software fallback (g=12) paths."""
    _require_xe3p()
    monkeypatch.setenv("DEEPKLOX_QSA_DECODE", "prefill")
    rows, num_kv_heads, page_size, num_pages, topk = 4, 1, 64, 1, 16
    num_heads = num_kv_heads * head_group
    q = torch.zeros((rows, num_heads, 256), dtype=torch.bfloat16, device="xpu")
    kc = torch.zeros((num_pages, page_size, num_kv_heads, 144), dtype=torch.uint8, device="xpu")
    vc = torch.zeros_like(kc)
    # E2M1 code 2 (+1.0) in every nibble (0x22) with UE8M0 scale 241 -> 2^(241-127) = 2^114
    vc[:, :, :, :128] = 0x22
    vc[:, :, :, 128:136] = 241
    bt = torch.zeros((1, 1), dtype=torch.int32, device="xpu")
    t2r = torch.zeros(rows, dtype=torch.int32, device="xpu")
    idx = torch.arange(topk, dtype=torch.int32, device="xpu").unsqueeze(0).repeat(rows, 1)

    out = torch.empty_like(q)
    _call_or_skip(deepklox.qsa_sparse_paged_attention, 
        q, kc, vc, idx, bt, t2r, out=out, sm_scale=1.0 / 16.0,
    )
    torch.xpu.synchronize()
    k_deq = dequantize_mxfp4_ref(kc)
    v_deq = dequantize_mxfp4_ref(vc)
    ref = ref_sparse_attn(q, k_deq, v_deq, idx, bt, t2r, 1.0 / 16.0)
    assert torch.isfinite(out.float()).all()
    rel_err = ((out.cpu().float() - ref.float()).abs() / ref.float().abs().clamp_min(1.0)).max().item()
    assert rel_err < MXFP4_PARITY_ATOL, f"g={head_group} scale=241 rel_err={rel_err}"


@pytest.mark.parametrize("head_group", [4, 8])
@pytest.mark.parametrize("sm_scale", [0.0, -0.1])
@pytest.mark.parametrize("override", ["prefill", "1x4", "4x2"])
def test_qsa_mxfp4_nonpositive_sm_scale_with_padding(head_group, sm_scale, override, monkeypatch):
    """Zero and negative sm_scale with -1 padded indices must not produce NaN/Inf."""
    _require_xe3p()
    monkeypatch.setenv("DEEPKLOX_QSA_DECODE", override)
    torch.manual_seed(99 + head_group)
    rows, num_kv_heads, page_size, num_pages, topk = 8, 2, 64, 4, 37
    num_heads = num_kv_heads * head_group
    q = torch.randn((rows, num_heads, 256), dtype=torch.bfloat16, device="xpu") * 0.5
    k_bf16 = torch.randn((num_pages, page_size, num_kv_heads, 256), dtype=torch.bfloat16, device="xpu") * 0.5
    v_bf16 = torch.randn((num_pages, page_size, num_kv_heads, 256), dtype=torch.bfloat16, device="xpu") * 0.5
    kc = quantize_mxfp4_ref(k_bf16)
    vc = quantize_mxfp4_ref(v_bf16)
    bt = torch.arange(num_pages, dtype=torch.int32, device="xpu").unsqueeze(0).repeat(2, 1)
    t2r = torch.arange(rows, dtype=torch.int32, device="xpu") % 2
    indices = torch.randint(0, 128, (rows, topk), dtype=torch.int32, device="xpu")
    indices[:, -5:] = -1

    out = torch.empty_like(q)
    _call_or_skip(deepklox.qsa_sparse_paged_attention, 
        q, kc, vc, indices, bt, t2r, out=out, sm_scale=sm_scale,
    )
    torch.xpu.synchronize()
    assert torch.isfinite(out.float()).all(), f"NaN/Inf for g={head_group} sm_scale={sm_scale} ovr={override}"
    k_deq, v_deq = dequantize_mxfp4_ref(kc), dequantize_mxfp4_ref(vc)
    ref = ref_sparse_attn(q, k_deq, v_deq, indices, bt, t2r, sm_scale)
    max_err = (out.cpu().float() - ref.float()).abs().max().item()
    assert max_err < MXFP4_ATOL, f"max_err={max_err}"


@pytest.mark.parametrize("head_group", [4, 8])
@pytest.mark.parametrize("seq_len", [256, 259])
@pytest.mark.parametrize("use_gate", [False, True])
def test_qsa_mxfp4_mtp3_shared_blocks(head_group, seq_len, use_gate, monkeypatch):
    """Verify MTP3 shared-block multi-row fused path with differing causal
    q_pos = S-4, S-3, S-2, S-1 (both g=4 and g=8) against ref_sparse_attn
    and against the unfused path."""
    _require_xe3p()
    monkeypatch.setenv("DEEPKLOX_QSA_DECODE", "")
    torch.manual_seed(123 + head_group + seq_len)

    bs = 32  # 128 rows -> exercises DecodeMultiKernel for both g=4 and g=8
    mtp = 4
    rows = bs * mtp
    num_kv_heads = 2
    num_heads = num_kv_heads * head_group
    ratio = 4
    page_size = 64
    pages_per_req = (seq_len + page_size - 1) // page_size
    num_pages = bs * pages_per_req
    block_topk = 64  # 256 tokens -> allows 16 local splits so g=4 & g=8 both fuse

    q = torch.randn((rows, num_heads, 256), dtype=torch.bfloat16, device="xpu") * 0.5
    k_bf16 = torch.randn((num_pages, page_size, num_kv_heads, 256), dtype=torch.bfloat16, device="xpu") * 0.5
    v_bf16 = torch.randn((num_pages, page_size, num_kv_heads, 256), dtype=torch.bfloat16, device="xpu") * 0.5
    kc = quantize_mxfp4_ref(k_bf16)
    vc = quantize_mxfp4_ref(v_bf16)
    gate = torch.randn_like(q) if use_gate else None

    bt = torch.arange(num_pages, dtype=torch.int32, device="xpu").reshape(bs, pages_per_req)
    t2r = torch.tensor([r for r in range(bs) for _ in range(mtp)], dtype=torch.int32, device="xpu")
    q_pos = torch.tensor(
        [seq_len - 4 + m for _ in range(bs) for m in range(mtp)],
        dtype=torch.int64,
        device="xpu",
    )
    seq_lens = torch.full((bs,), seq_len, dtype=torch.int32, device="xpu")
    slot_map = torch.arange(rows, dtype=torch.int64, device="xpu")

    max_blks = seq_len // ratio
    per_req_blks = torch.stack(
        [torch.randperm(max_blks)[:block_topk].to(torch.int32) for _ in range(bs)]
    ).to("xpu")
    # Force the last complete block (max_blks - 1) into column 0 for even requests
    # to specifically exercise per-row visible masking when seq_len % 4 == 0.
    per_req_blks[0::2, 0] = max_blks - 1
    blk_idx = per_req_blks[t2r.long()].contiguous()
    # Make the last request have non-shared indices to test mixed shared/non-shared batches.
    blk_idx[-1] = torch.randperm(max_blks, device="xpu")[:block_topk].to(torch.int32)

    sm_scale = 1.0 / math.sqrt(256.0)
    monkeypatch.setenv("DEEPKLOX_QSA_MXFP4_MTP_FUSE", "1")
    out_fused = torch.empty_like(q)
    _call_or_skip(deepklox.qsa_sparse_paged_attention_blocks, 
        q, kc, vc, blk_idx, q_pos, seq_lens, slot_map, ratio, bt, t2r,
        out=out_fused, sm_scale=sm_scale, output_gate=gate,
    )
    monkeypatch.setenv("DEEPKLOX_QSA_MXFP4_MTP_FUSE", "0")
    out_unfused = torch.empty_like(q)
    _call_or_skip(deepklox.qsa_sparse_paged_attention_blocks, 
        q, kc, vc, blk_idx, q_pos, seq_lens, slot_map, ratio, bt, t2r,
        out=out_unfused, sm_scale=sm_scale, output_gate=gate,
    )
    torch.xpu.synchronize()

    # Build exact expanded token indices per row matching BlockSelection semantics
    blk_cpu = blk_idx.cpu()
    qpos_cpu = q_pos.cpu()
    expanded_rows = []
    max_tok_cols = block_topk * ratio + (ratio - 1)
    for r in range(rows):
        pos = int(qpos_cpu[r].item())
        last = min(pos, seq_len - 1)
        groups = (pos + 1) // ratio
        complete = min(groups, seq_len // ratio, block_topk)
        first_tail = groups * ratio
        tails = min(pos + 1 - first_tail, ratio - 1, last - first_tail + 1)
        toks = []
        for c in range(complete * ratio):
            entry = int(blk_cpu[r, c // ratio].item())
            if entry < 0 or entry >= groups or entry > (last // ratio):
                toks.append(-1)
            else:
                t = entry * ratio + (c % ratio)
                toks.append(t if t <= last else -1)
        for t_off in range(max(0, tails)):
            toks.append(first_tail + t_off)
        while len(toks) < max_tok_cols:
            toks.append(-1)
        expanded_rows.append(toks)
    tok_idx = torch.tensor(expanded_rows, dtype=torch.int32)

    k_deq, v_deq = dequantize_mxfp4_ref(kc), dequantize_mxfp4_ref(vc)
    ref = ref_sparse_attn(q, k_deq, v_deq, tok_idx, bt, t2r, sm_scale, gate)

    max_err_ref = (out_fused.cpu().float() - ref.float()).abs().max().item()
    max_err_unfused = (out_fused.cpu().float() - out_unfused.cpu().float()).abs().max().item()
    assert max_err_ref < MXFP4_ATOL, f"g={head_group} S={seq_len} gate={use_gate} max_err_ref={max_err_ref}"
    assert max_err_unfused < MXFP4_PARITY_ATOL, f"g={head_group} S={seq_len} gate={use_gate} max_err_unfused={max_err_unfused}"


@pytest.mark.parametrize("rows", [2048, 2049])
@pytest.mark.parametrize("use_gate", [False, True])
@pytest.mark.parametrize("padded", [False, True])
def test_qsa_mxfp4_prefill_union_corr87(rows, use_gate, padded, monkeypatch):
    """Verify PrefillUnionKernel<8, 8> on corr87 blocks with causal q_pos=0..rows-1
    (crossing 4-token boundaries, differing tail_start, odd rows, and low-overlap
    fallback pairs) against DEEPKLOX_QSA_MXFP4_PREFILL_UNION=0 and ref_sparse_attn.
    padded: out and gate are views of a [rows, heads, 264] buffer (16 B but not
    32 B aligned rows), which takes the non-V^T union kernel."""
    _require_xe3p()
    monkeypatch.setenv("DEEPKLOX_QSA_DECODE", "")
    torch.manual_seed(2026 + rows + int(use_gate))

    num_kv_heads = 2
    head_group = 8
    num_heads = num_kv_heads * head_group
    ratio = 4
    page_size = 64
    seq_len = rows
    num_pages = (seq_len + page_size - 1) // page_size
    block_topk = 128

    q = torch.randn((rows, num_heads, 256), dtype=torch.bfloat16, device="xpu") * 0.5
    k_bf16 = torch.randn((num_pages, page_size, num_kv_heads, 256), dtype=torch.bfloat16, device="xpu") * 0.5
    v_bf16 = torch.randn((num_pages, page_size, num_kv_heads, 256), dtype=torch.bfloat16, device="xpu") * 0.5
    kc = quantize_mxfp4_ref(k_bf16)
    vc = quantize_mxfp4_ref(v_bf16)
    def padded_view():
        buf = torch.empty((rows, num_heads, 264), dtype=torch.bfloat16, device="xpu")
        return buf[..., :256]

    gate = None
    if use_gate:
        gate = padded_view() if padded else torch.empty_like(q)
        gate.copy_(torch.randn_like(q))

    bt = torch.arange(num_pages, dtype=torch.int32, device="xpu").unsqueeze(0)
    t2r = torch.zeros(rows, dtype=torch.int32, device="xpu")
    q_pos = torch.arange(rows, dtype=torch.int64, device="xpu")
    # Force a pair where both rows have tails with distinct tail_start
    q_pos[100] = 98   # tail_start=96, tails=3
    q_pos[101] = 101  # tail_start=100, tails=2
    seq_lens = torch.tensor([seq_len], dtype=torch.int32, device="xpu")
    slot_map = torch.arange(rows, dtype=torch.int64, device="xpu")

    max_blks = seq_len // ratio
    # Build corr87 blocks: each row shares ~87.5% of blocks with previous row
    # (unsorted order to exercise bitonic sort + 2-pointer merge).
    blk_cpu = torch.full((rows, block_topk), -1, dtype=torch.int32)
    cur = torch.randperm(max_blks)[:block_topk].to(torch.int32)
    n_replace = max(1, block_topk // 8)
    for r in range(rows):
        if r > 0:
            cur = cur.clone()
            # Replace ~12.5% of entries with fresh random block IDs
            pos_rep = torch.randperm(block_topk)[:n_replace]
            cur[pos_rep] = torch.randint(0, max_blks, (n_replace,), dtype=torch.int32)
            # Permute order so blocks are unsorted
            cur = cur[torch.randperm(block_topk)]
        blk_cpu[r] = cur
    # Make pair (200, 201) disjoint (<20% overlap) to exercise adaptive gate fallback
    blk_cpu[200] = torch.arange(0, block_topk, dtype=torch.int32)
    blk_cpu[201] = torch.arange(block_topk, min(2 * block_topk, max_blks), dtype=torch.int32)[:block_topk]
    blk_idx = blk_cpu.to("xpu")

    sm_scale = 1.0 / math.sqrt(256.0)
    monkeypatch.setenv("DEEPKLOX_QSA_MXFP4_PREFILL_UNION", "1")
    out_union = padded_view() if padded else torch.empty_like(q)
    _call_or_skip(deepklox.qsa_sparse_paged_attention_blocks, 
        q, kc, vc, blk_idx, q_pos, seq_lens, slot_map, ratio, bt, t2r,
        out=out_union, sm_scale=sm_scale, output_gate=gate,
    )
    monkeypatch.setenv("DEEPKLOX_QSA_MXFP4_PREFILL_UNION", "0")
    out_1row = torch.empty_like(q)
    _call_or_skip(deepklox.qsa_sparse_paged_attention_blocks, 
        q, kc, vc, blk_idx, q_pos, seq_lens, slot_map, ratio, bt, t2r,
        out=out_1row, sm_scale=sm_scale, output_gate=gate,
    )
    torch.xpu.synchronize()

    max_err_1row = (out_union.cpu().float() - out_1row.cpu().float()).abs().max().item()
    assert max_err_1row < MXFP4_PARITY_ATOL, f"rows={rows} gate={use_gate} max_err_1row={max_err_1row}"

    # Verify against independent fp64 ref_sparse_attn on sampled rows
    sample_rows = [0, 1, 2, 3, 4, 5, 6, 7, 100, 101, 200, 201, 511, 512, rows - 2, rows - 1]
    qpos_cpu = q_pos.cpu()
    max_tok_cols = block_topk * ratio + (ratio - 1)
    expanded_rows = []
    for r in sample_rows:
        pos = int(qpos_cpu[r].item())
        last = min(pos, seq_len - 1)
        groups = (pos + 1) // ratio
        complete = min(groups, seq_len // ratio, block_topk)
        first_tail = groups * ratio
        tails = min(pos + 1 - first_tail, ratio - 1, last - first_tail + 1)
        toks = []
        for c in range(complete * ratio):
            entry = int(blk_cpu[r, c // ratio].item())
            if entry < 0 or entry >= groups or entry > (last // ratio):
                toks.append(-1)
            else:
                t = entry * ratio + (c % ratio)
                toks.append(t if t <= last else -1)
        for t_off in range(max(0, tails)):
            toks.append(first_tail + t_off)
        while len(toks) < max_tok_cols:
            toks.append(-1)
        expanded_rows.append(toks)
    tok_idx_s = torch.tensor(expanded_rows, dtype=torch.int32)
    idx_t = torch.tensor(sample_rows, dtype=torch.long)
    k_deq, v_deq = dequantize_mxfp4_ref(kc), dequantize_mxfp4_ref(vc)
    gate_s = gate[idx_t.to("xpu")] if gate is not None else None
    ref_s = ref_sparse_attn(q[idx_t.to("xpu")], k_deq, v_deq, tok_idx_s, bt, t2r[idx_t.to("xpu")], sm_scale, gate_s)
    max_err_ref = (out_union.cpu()[idx_t].float() - ref_s.float()).abs().max().item()
    assert max_err_ref < MXFP4_ATOL, f"rows={rows} gate={use_gate} max_err_ref={max_err_ref}"


def test_qsa_mxfp4_mtp_shared_17cols(monkeypatch):
    """Verify DecodeMultiKernel sharing check with width not divisible by 16 (17 cols)."""
    _require_xe3p()
    monkeypatch.setenv("DEEPKLOX_QSA_DECODE", "")
    torch.manual_seed(777)
    bs, mtp, num_kv_heads, head_group = 64, 4, 2, 8
    rows = bs * mtp
    num_heads = num_kv_heads * head_group
    page_size, seq_len, block_topk = 64, 512, 17
    pages_per_req = seq_len // page_size
    num_pages = bs * pages_per_req

    q = torch.randn((rows, num_heads, 256), dtype=torch.bfloat16, device="xpu") * 0.5
    kc = quantize_mxfp4_ref(torch.randn((num_pages, page_size, num_kv_heads, 256), dtype=torch.bfloat16, device="xpu") * 0.5)
    vc = quantize_mxfp4_ref(torch.randn((num_pages, page_size, num_kv_heads, 256), dtype=torch.bfloat16, device="xpu") * 0.5)
    bt = torch.arange(num_pages, dtype=torch.int32, device="xpu").reshape(bs, pages_per_req)
    t2r = torch.tensor([r for r in range(bs) for _ in range(mtp)], dtype=torch.int32, device="xpu")
    q_pos = torch.tensor([seq_len - 4 + m for _ in range(bs) for m in range(mtp)], dtype=torch.int64, device="xpu")
    seq_lens = torch.full((bs,), seq_len, dtype=torch.int32, device="xpu")
    slot_map = torch.arange(rows, dtype=torch.int64, device="xpu")
    per_req = torch.stack([torch.randperm(seq_len // 4)[:block_topk].to(torch.int32) for _ in range(bs)]).to("xpu")
    blk_idx = per_req[t2r.long()].contiguous()
    blk_idx[-1, 16] = (blk_idx[-1, 16] + 1) % (seq_len // 4)

    sm_scale = 256 ** -0.5
    monkeypatch.setenv("DEEPKLOX_QSA_MXFP4_MTP_FUSE", "1")
    out_fused = _call_or_skip(deepklox.qsa_sparse_paged_attention_blocks, 
        q, kc, vc, blk_idx, q_pos, seq_lens, slot_map, 4, bt, t2r, sm_scale=sm_scale
    )
    monkeypatch.setenv("DEEPKLOX_QSA_MXFP4_MTP_FUSE", "0")
    out_unfused = _call_or_skip(deepklox.qsa_sparse_paged_attention_blocks, 
        q, kc, vc, blk_idx, q_pos, seq_lens, slot_map, 4, bt, t2r, sm_scale=sm_scale
    )
    torch.xpu.synchronize()
    assert (out_fused.cpu().float() - out_unfused.cpu().float()).abs().max().item() < MXFP4_PARITY_ATOL


def test_qsa_mxfp4_xpu_graph_replay(monkeypatch):
    """Verify XPUGraph capture/replay for MXFP4 decode (switching shared <-> unshared)."""
    _require_xe3p()
    if not hasattr(torch.xpu, "XPUGraph"):
        pytest.skip("XPUGraph unavailable")
    monkeypatch.setenv("DEEPKLOX_QSA_DECODE", "")
    monkeypatch.setenv("DEEPKLOX_QSA_MXFP4_MTP_FUSE", "1")
    torch.manual_seed(888)

    bs, mtp, num_kv_heads, head_group = 32, 4, 2, 8
    rows = bs * mtp
    num_heads = num_kv_heads * head_group
    page_size, seq_len, block_topk = 64, 512, 32
    pages_per_req = seq_len // page_size
    num_pages = bs * pages_per_req

    q = torch.randn((rows, num_heads, 256), dtype=torch.bfloat16, device="xpu") * 0.5
    kc = quantize_mxfp4_ref(torch.randn((num_pages, page_size, num_kv_heads, 256), dtype=torch.bfloat16, device="xpu") * 0.5)
    vc = quantize_mxfp4_ref(torch.randn((num_pages, page_size, num_kv_heads, 256), dtype=torch.bfloat16, device="xpu") * 0.5)
    bt = torch.arange(num_pages, dtype=torch.int32, device="xpu").reshape(bs, pages_per_req)
    t2r = torch.tensor([r for r in range(bs) for _ in range(mtp)], dtype=torch.int32, device="xpu")
    q_pos = torch.tensor([seq_len - 4 + m for _ in range(bs) for m in range(mtp)], dtype=torch.int64, device="xpu")
    seq_lens = torch.full((bs,), seq_len, dtype=torch.int32, device="xpu")
    slot_map = torch.arange(rows, dtype=torch.int64, device="xpu")
    per_req = torch.stack([torch.randperm(seq_len // 4)[:block_topk].to(torch.int32) for _ in range(bs)]).to("xpu")
    blk_idx = per_req[t2r.long()].contiguous()
    out = torch.empty_like(q)
    sm_scale = 256 ** -0.5

    _call_or_skip(deepklox.qsa_sparse_paged_attention_blocks, 
        q, kc, vc, blk_idx, q_pos, seq_lens, slot_map, 4, bt, t2r, out=out, sm_scale=sm_scale
    )
    torch.xpu.synchronize()

    g = torch.xpu.XPUGraph()
    with torch.xpu.graph(g):
        _call_or_skip(deepklox.qsa_sparse_paged_attention_blocks, 
            q, kc, vc, blk_idx, q_pos, seq_lens, slot_map, 4, bt, t2r, out=out, sm_scale=sm_scale
        )

    g.replay()
    torch.xpu.synchronize()
    eager1 = _call_or_skip(deepklox.qsa_sparse_paged_attention_blocks, 
        q, kc, vc, blk_idx, q_pos, seq_lens, slot_map, 4, bt, t2r, sm_scale=sm_scale
    )
    assert (out.cpu().float() - eager1.cpu().float()).abs().max().item() < 1e-3

    q.copy_(torch.randn_like(q) * 0.5)
    blk_idx.copy_(torch.stack([torch.randperm(seq_len // 4)[:block_topk].to(torch.int32) for _ in range(rows)]).to("xpu"))
    g.replay()
    torch.xpu.synchronize()
    eager2 = _call_or_skip(deepklox.qsa_sparse_paged_attention_blocks, 
        q, kc, vc, blk_idx, q_pos, seq_lens, slot_map, 4, bt, t2r, sm_scale=sm_scale
    )
    assert (out.cpu().float() - eager2.cpu().float()).abs().max().item() < 1e-3


def test_qsa_mxfp4_software_fallback_subprocess():
    """Verify DEEPKLOX_QSA_MXFP4_BDPAS=0 software path (M=4 prefill/decode for g=4/8)
    in a fresh subprocess so the cached BDPAS flag takes effect."""
    _require_xe3p()
    import os
    import subprocess
    import sys

    script = """
import os, sys, torch, deepklox
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else '.')
from test_qsa_mxfp4 import quantize_mxfp4_ref, dequantize_mxfp4_ref, ref_sparse_attn, MXFP4_ATOL
for g in (4, 8):
    for mode in ("prefill", "decode"):
        os.environ["DEEPKLOX_QSA_DECODE"] = "prefill" if mode == "prefill" else "1x2"
        torch.manual_seed(300 + g)
        rows, kvh, ps, npg, topk = 8, 2, 64, 4, 32
        q = torch.randn((rows, kvh * g, 256), dtype=torch.bfloat16, device="xpu") * 0.5
        kc = quantize_mxfp4_ref(torch.randn((npg, ps, kvh, 256), dtype=torch.bfloat16, device="xpu") * 0.5)
        vc = quantize_mxfp4_ref(torch.randn((npg, ps, kvh, 256), dtype=torch.bfloat16, device="xpu") * 0.5)
        bt = torch.arange(npg, dtype=torch.int32, device="xpu").unsqueeze(0)
        t2r = torch.zeros(rows, dtype=torch.int32, device="xpu")
        idx = torch.randint(0, npg * ps, (rows, topk), dtype=torch.int32, device="xpu")
        try:
            out = deepklox.qsa_sparse_paged_attention(q, kc, vc, idx, bt, t2r, sm_scale=256**-0.5)
        except RuntimeError as exc:
            if "was not built" in str(exc):
                continue
            raise
        ref = ref_sparse_attn(q, dequantize_mxfp4_ref(kc), dequantize_mxfp4_ref(vc), idx, bt, t2r, 256**-0.5)
        err = (out.cpu().float() - ref.float()).abs().max().item()
        assert err < MXFP4_ATOL, f"BDPAS=0 g={g} mode={mode} err={err}"
"""
    env = os.environ.copy()
    env["DEEPKLOX_QSA_MXFP4_BDPAS"] = "0"
    test_dir = os.path.dirname(os.path.abspath(__file__))
    env["PYTHONPATH"] = test_dir + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    res = subprocess.run([sys.executable, "-c", script], env=env, cwd="/tmp", capture_output=True, text=True)
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"


def _expand_blocks_ref(blk_idx, q_pos, seq_lens, t2r, ratio):
    """Token ids per row as BlockSelection expands them (see the MTP3 test)."""
    blk_cpu, qpos_cpu, sl_cpu, t2r_cpu = blk_idx.cpu(), q_pos.cpu(), seq_lens.cpu(), t2r.cpu()
    block_topk = blk_idx.shape[1]
    width = block_topk * ratio + ratio - 1
    rows = []
    for r in range(blk_idx.shape[0]):
        pos = int(qpos_cpu[r])
        seq_len = int(sl_cpu[int(t2r_cpu[r])])
        last = min(pos, seq_len - 1)
        groups = (pos + 1) // ratio
        complete = min(groups, seq_len // ratio, block_topk)
        first_tail = groups * ratio
        tails = min(pos + 1 - first_tail, ratio - 1, last - first_tail + 1)
        toks = []
        for c in range(complete * ratio):
            e = int(blk_cpu[r, c // ratio])
            ok = 0 <= e < groups and e <= last // ratio
            t = e * ratio + c % ratio
            toks.append(t if ok and t <= last else -1)
        toks += [first_tail + i for i in range(max(0, tails))]
        rows.append(toks + [-1] * (width - len(toks)))
    return torch.tensor(rows, dtype=torch.int32)


@pytest.mark.parametrize(
    "bs,mtp,block_topk",
    [
        (1, 4, 512),
        (4, 4, 512),
        (8, 4, 512),
        (16, 4, 512),
        (1, 1, 512),
        (16, 1, 512),
        (64, 1, 512),
        (17, 1, 512),
        (1, 4, 123),
        (1, 4, 124),
    ],
)
@pytest.mark.parametrize("use_gate", [False, True])
def test_qsa_mxfp4_decode_split_partitioning(
    bs, mtp, block_topk, use_gate, monkeypatch
):
    """Decode batches with at most 64 KV streams, at most 32 request x KV head
    streams and at least 32 tiles take the split-KV layout (no local SLM
    combine); check shapes on both sides of each limit (16x4 and 64x1: KV
    streams; 16 vs 17 requests; block_topk 124 vs 123: 32 vs 31 tiles) against
    the reference."""
    _require_xe3p()
    monkeypatch.setenv("DEEPKLOX_QSA_DECODE", "")
    torch.manual_seed(7 + bs * 4 + mtp + block_topk)
    num_kv_heads, head_group, ratio, page_size = 2, 8, 4, 64
    seq_len = 2600
    rows = bs * mtp
    num_heads = num_kv_heads * head_group
    pages_per_req = (seq_len + page_size - 1) // page_size
    num_pages = bs * pages_per_req + 3
    q = torch.randn((rows, num_heads, 256), dtype=torch.bfloat16, device="xpu") * 0.5
    kv_shape = (num_pages, page_size, num_kv_heads, 256)
    kc = quantize_mxfp4_ref(torch.randn(kv_shape, dtype=torch.bfloat16, device="xpu") * 0.5)
    vc = quantize_mxfp4_ref(torch.randn(kv_shape, dtype=torch.bfloat16, device="xpu") * 0.5)
    gate = torch.randn_like(q) if use_gate else None
    bt = (torch.randperm(num_pages)[: bs * pages_per_req].to(torch.int32)
          .reshape(bs, pages_per_req).to("xpu"))
    t2r = torch.tensor([r for r in range(bs) for _ in range(mtp)], dtype=torch.int32, device="xpu")
    q_pos = torch.tensor([seq_len - mtp + m for _ in range(bs) for m in range(mtp)],
                         dtype=torch.int64, device="xpu")
    seq_lens = torch.full((bs,), seq_len, dtype=torch.int32, device="xpu")
    slot_map = torch.arange(rows, dtype=torch.int64, device="xpu")
    if rows > 1:
        slot_map[-1] = -1  # a null row selects nothing
    max_blks = seq_len // ratio
    blk_idx = torch.stack([torch.randperm(max_blks)[:block_topk].to(torch.int32)
                           for _ in range(rows)]).to("xpu")
    blk_idx[0, -7:] = -1
    sm_scale = 1.0 / math.sqrt(256.0)

    def run():
        out = torch.empty_like(q)
        deepklox.qsa_sparse_paged_attention_blocks(
            q, kc, vc, blk_idx, q_pos, seq_lens, slot_map, ratio, bt, t2r,
            out=out, sm_scale=sm_scale, output_gate=gate)
        return out

    out_split = run()
    torch.xpu.synchronize()
    tok_idx = _expand_blocks_ref(blk_idx, q_pos, seq_lens, t2r, ratio)
    tok_idx[slot_map.cpu() < 0] = -1
    ref = ref_sparse_attn(q, dequantize_mxfp4_ref(kc), dequantize_mxfp4_ref(vc), tok_idx,
                          bt, t2r, sm_scale, gate)
    err_ref = (out_split.cpu().float() - ref.float()).abs().max().item()
    assert err_ref < 1e-3, (
        f"bs={bs} mtp={mtp} topk={block_topk} gate={use_gate} err_ref={err_ref}"
    )
    if rows > 1:
        assert out_split[-1].float().abs().max().item() == 0.0
