# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import copy
import math
import time

import pytest
import torch

import deepklox

HEAD_DIM = 256
PAGE_SIZE = 64
DTYPE = torch.bfloat16

pytestmark = pytest.mark.skipif(
    not hasattr(deepklox._C, "qsa_sparse_paged_attention"),
    reason="deepklox was built without DEEPKLOX_ENABLED_KERNELS=qsa",
)


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------
class QsaAttnInputs:
    """Paged BF16 KV plus a top-k token list in the layout stage 3 emits."""

    def __init__(
        self,
        *,
        num_reqs,
        ctx_len,
        query_len,
        num_heads,
        num_kv_heads,
        width,
        device,
        head_dim=HEAD_DIM,
        page_size=PAGE_SIZE,
        pad_rows=(),
        empty_rows=(),
        seed=0,
    ):
        gen = torch.Generator(device="cpu").manual_seed(seed)
        rows = num_reqs * query_len
        pages_per_req = math.ceil(ctx_len / page_size)
        total_pages = num_reqs * pages_per_req

        self.num_reqs = num_reqs
        self.ctx_len = ctx_len
        self.rows = rows
        self.width = width
        self.page_size = page_size
        self.device = device

        def rand(*shape):
            return torch.randn(*shape, generator=gen, dtype=torch.float32).to(
                device=device, dtype=DTYPE
            )

        self.q = rand(rows, num_heads, head_dim)
        self.k_cache = rand(total_pages, page_size, num_kv_heads, head_dim)
        self.v_cache = rand(total_pages, page_size, num_kv_heads, head_dim)

        # Shuffled page table: a bug that ignores the indirection and treats
        # token ids as physical offsets still passes with an identity table.
        perm = torch.randperm(total_pages, generator=gen).to(torch.int32)
        self.block_table = perm.view(num_reqs, pages_per_req).to(device)

        self.token_to_req = (
            torch.arange(num_reqs, dtype=torch.int32)
            .repeat_interleave(query_len)
            .to(device)
        )

        indices = torch.full((rows, width), -1, dtype=torch.int32)
        for row in range(rows):
            if row in empty_rows:
                continue
            n = min(ctx_len, width)
            if row in pad_rows:
                n = max(1, n // 3)
            indices[row, :n] = torch.randperm(ctx_len, generator=gen)[:n].to(
                torch.int32
            )
        self.logical_indices = indices.to(device)


def ref_qsa_sparse_paged_attention(
    data, *, q_scale=1.0, k_scale=1.0, v_scale=1.0
):
    """Dense per-row PyTorch reference in fp32."""
    rows, num_heads, head_dim = data.q.shape
    num_kv_heads = data.k_cache.shape[2]
    group = num_heads // num_kv_heads
    scale = head_dim**-0.5

    table = data.block_table.long()
    out_dtype = torch.float32 if data.q.dtype == torch.float8_e4m3fn else data.q.dtype
    out = torch.zeros(data.q.shape, dtype=out_dtype, device=data.q.device)

    for row in range(rows):
        req = int(data.token_to_req[row])
        idx = data.logical_indices[row].long()
        tokens = idx[idx >= 0]
        if tokens.numel() == 0:
            # No selected token: the kernel emits zeros rather than NaN.
            continue
        pages = table[req, tokens // data.page_size]
        offsets = tokens % data.page_size
        keys = data.k_cache[pages, offsets].float() * k_scale
        values = data.v_cache[pages, offsets].float() * v_scale
        query = (data.q[row].float() * q_scale).view(num_kv_heads, group, head_dim)
        logits = torch.einsum("kgd,tkd->kgt", query, keys) * scale
        probs = torch.softmax(logits, dim=-1)
        out[row] = (
            torch.einsum("kgt,tkd->kgd", probs, values)
            .reshape(num_heads, head_dim)
            .to(out_dtype)
        )
    return out


def _missing_kernel(exc):
    """A variant left out of the build, or a device other than Xe3P (the QSA
    kernels are Xe3P only; csrc/qsa/qsa_arch.h raises the second)."""
    msg = str(exc)
    return "was not built" in msg or "device is not Xe3P" in msg


def run_or_skip(data, **kwargs):
    try:
        return deepklox.qsa_sparse_paged_attention(
            data.q,
            data.k_cache,
            data.v_cache,
            data.logical_indices,
            data.block_table,
            data.token_to_req,
            **kwargs,
        )
    except RuntimeError as exc:
        if _missing_kernel(exc):
            pytest.skip(str(exc))
        raise


def assert_matches(out, data):
    assert data.q.dtype == torch.bfloat16
    assert data.k_cache.dtype == torch.bfloat16
    assert data.v_cache.dtype == torch.bfloat16
    assert out.dtype == torch.bfloat16
    expected = ref_qsa_sparse_paged_attention(data)
    torch.testing.assert_close(
        out.float().cpu(), expected.float().cpu(), rtol=2e-2, atol=2e-2
    )


# ---------------------------------------------------------------------------
# FP8 (e4m3 Q/K/V, bf16 output)
# ---------------------------------------------------------------------------
# Upstream's QSA attention tests use 2e-2 / 2e-2 for bf16 and fp8 alike.  The
# bf16 output's own rounding is at most 2^-8 ~ 3.9e-3 relative and the
# kernel's fp16 P / fp32 accumulation adds ~1e-3; every case passes at
# 5e-3 / 5e-3, and 1e-2 / 1e-2 leaves headroom for hardware or compiler
# changes in DPAS rounding without masking real bugs.
FP8_RTOL = 1e-2
FP8_ATOL = 1e-2


def quantize_fp8(tensor):
    """Per-tensor e4m3 with vLLM's one-float-scale contract; NaN stays NaN."""
    host = tensor.cpu().float()
    scale = max(host.nan_to_num(0.0).abs().max().item() / 448.0, 1e-6)
    quantized = (host / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    return quantized.to(tensor.device), scale


def quantize_inputs_fp8(data):
    """Quantize q/k/v in place; returns (q_scale, k_scale, v_scale)."""
    data.q, q_scale = quantize_fp8(data.q)
    data.k_cache, k_scale = quantize_fp8(data.k_cache)
    data.v_cache, v_scale = quantize_fp8(data.v_cache)
    return q_scale, k_scale, v_scale


def check_fp8(data, scales, rtol=None, atol=None):
    """Run the FP8 kernel into a bf16 `out` and compare with the fp32
    reference evaluated on the dequantized inputs."""
    q_scale, k_scale, v_scale = scales
    rtol = FP8_RTOL if rtol is None else rtol
    atol = FP8_ATOL if atol is None else atol
    assert data.q.dtype == torch.float8_e4m3fn
    assert data.k_cache.dtype == torch.float8_e4m3fn
    assert data.v_cache.dtype == torch.float8_e4m3fn
    scored = copy.copy(data)
    scored.q = data.q.float() * q_scale
    scored.k_cache = data.k_cache.float() * k_scale
    scored.v_cache = data.v_cache.float() * v_scale
    expected = ref_qsa_sparse_paged_attention(scored)

    out = torch.empty(data.q.shape, dtype=torch.bfloat16, device=device_of(data))
    actual = run_or_skip(
        data, out=out, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale
    )
    assert actual.data_ptr() == out.data_ptr()
    assert actual.dtype == torch.bfloat16
    assert torch.isfinite(actual.float()).all()
    torch.testing.assert_close(
        actual.float().cpu(), expected.float().cpu(), rtol=rtol, atol=atol
    )
    return actual


def device_of(data):
    return data.q.device


@pytest.mark.parametrize("num_heads", [6, 12])
@pytest.mark.parametrize("num_kv_heads", [1, 2])
@pytest.mark.parametrize("page_size", [64, 96])
@pytest.mark.parametrize("zero_query", [False, True])
def test_full_fp8_prefill(device, num_heads, num_kv_heads, page_size, zero_query):
    """FP8 Q/K/V must match a dequantized reference through paged selection.

    Random permutations select no 4-token groups, so every step takes the
    kernel's single-token V path; -1 holes inside a row, a short row and an
    empty row exercise its masking.
    """
    data = QsaAttnInputs(
        num_reqs=1,
        ctx_len=192,
        query_len=17,
        num_heads=num_heads * num_kv_heads,
        num_kv_heads=num_kv_heads,
        width=97,
        page_size=page_size,
        pad_rows=(1,),
        empty_rows=(0,),
        device=device,
    )

    if zero_query:
        # Uniform logits isolate the indexed PV path from QK operand layout.
        data.q.zero_()
    data.logical_indices[2, 5:11] = -1

    scales = quantize_inputs_fp8(data)
    out = check_fp8(data, scales)
    assert (out[0] == 0).all()


def noncausal_block_indices(ctx_len, query_len, gen, block_topk=512, ratio=4):
    """Non-causal selection: every row picks ``block_topk`` random
    compression groups out of the whole context (score order, no tail), so a
    row may attend to tokens after its own position."""
    width = block_topk * ratio + ratio - 1
    groups = max(ctx_len // ratio, 1)
    k = min(block_topk, groups)
    scores = torch.rand(query_len, groups, generator=gen)
    sel = torch.topk(scores, k, dim=-1).indices
    tok = (sel[:, :, None] * ratio + torch.arange(ratio)).reshape(query_len, -1)
    tok = tok.masked_fill(tok >= ctx_len, -1)
    out = torch.full((query_len, width), -1, dtype=torch.int64)
    out[:, : tok.shape[1]] = tok
    return out.to(torch.int32)


def grouped_fp8_inputs(
    device,
    lens,
    num_heads,
    num_kv_heads,
    page_size,
    *,
    causal=True,
    block_topk=512,
    head_dim=HEAD_DIM,
    seed=0,
    identity_table=False,
    indices=None,
):
    """Prefill-shaped batch of 4-token-group selections, fp32 before
    quantization.

    ``indices(ctx_len, query_len, gen)`` overrides the per-request selection
    builder; rows of different requests are padded with -1 to one width.

    ``lens`` is one (ctx_len, query_len) per request; query rows sit at the
    end of their request.  Request lengths need not be multiples of the
    kernel's rows per work-group.  Causal rows select score-ordered groups
    from their visible prefix plus the incomplete tail; non-causal rows select
    groups from the whole context.  Every cache slot no request has written
    is NaN, and one extra page is never written at all.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    data = QsaAttnInputs.__new__(QsaAttnInputs)
    rows = sum(q for _, q in lens)
    pages = [math.ceil(c / page_size) for c, _ in lens]
    total_pages = sum(pages) + 1
    kv_shape = (total_pages, page_size, num_kv_heads, head_dim)
    k_cache = torch.full(kv_shape, float("nan"), dtype=torch.float32)
    v_cache = torch.full(kv_shape, float("nan"), dtype=torch.float32)
    if identity_table:
        perm = torch.arange(total_pages, dtype=torch.int32)
    else:
        perm = torch.randperm(total_pages, generator=gen).to(torch.int32)
    table = torch.zeros(len(lens), max(pages), dtype=torch.int32)
    flat_k = k_cache.view(-1, num_kv_heads, head_dim)
    flat_v = v_cache.view(-1, num_kv_heads, head_dim)
    start = 0
    indices_list, t2r = [], []
    for r, ((ctx, qlen), npg) in enumerate(zip(lens, pages)):
        table[r, :npg] = perm[start : start + npg]
        start += npg
        tok = torch.arange(ctx)
        phys = table[r, tok // page_size].long() * page_size + tok % page_size
        flat_k[phys] = torch.randn(ctx, num_kv_heads, head_dim, generator=gen)
        flat_v[phys] = torch.randn(ctx, num_kv_heads, head_dim, generator=gen)
        if indices is not None:
            indices_list.append(indices(ctx, qlen, gen))
        else:
            build = causal_block_indices if causal else noncausal_block_indices
            indices_list.append(build(ctx, qlen, gen, block_topk=block_topk))
        t2r += [r] * qlen
    width = max(ix.shape[1] for ix in indices_list)
    padded = torch.full((rows, width), -1, dtype=torch.int32)
    start = 0
    for ix in indices_list:
        padded[start : start + ix.shape[0], : ix.shape[1]] = ix
        start += ix.shape[0]
    data.q = torch.randn(rows, num_heads, head_dim, generator=gen).to(device)
    data.k_cache = k_cache.to(device)
    data.v_cache = v_cache.to(device)
    data.block_table = table.to(device)
    data.logical_indices = padded.to(device)
    data.token_to_req = torch.tensor(t2r, dtype=torch.int32, device=device)
    data.page_size = page_size
    return data


def causal_fp8_inputs(device, lens, num_heads, num_kv_heads, page_size, seed=0):
    return grouped_fp8_inputs(
        device, lens, num_heads, num_kv_heads, page_size, causal=True, seed=seed
    )


# 832 is vLLM's XPU page for Qwen3.8 (TP=2 -> 12 heads, TP=4 -> 6).  130 is not
# a multiple of 4, so compression groups straddle pages and must fall back to
# the single-token path; 64 with two KV heads checks the per-head offsets.
@pytest.mark.parametrize(
    "num_heads,num_kv_heads,page_size",
    [(12, 1, 832), (6, 1, 832), (6, 1, 64), (24, 2, 64), (12, 1, 130)],
)
def test_fp8_prefill_causal_selection(device, num_heads, num_kv_heads, page_size):
    """FP8 production selection: grouped fast path, tails, padding, NaN slots."""
    lens = [(2500, 2500), (1400, 37), (3000, 403)]  # (ctx_len, query_len)
    data = causal_fp8_inputs(device, lens, num_heads, num_kv_heads, page_size)
    scales = quantize_inputs_fp8(data)
    assert torch.isnan(data.k_cache.float()).any()  # unwritten slots stay NaN
    check_fp8(data, scales)


def test_fp8_prefill_full_width_selection(device):
    """Rows that select the production width 2051 (512 groups + 3 tail)."""
    lens = [(4096, 64)]
    data = causal_fp8_inputs(device, lens, 12, 1, 832)
    assert (data.logical_indices >= 0).sum(dim=1).max().item() == 2051
    scales = quantize_inputs_fp8(data)
    check_fp8(data, scales)


@pytest.mark.parametrize("num_heads", [6, 12])
def test_fp8_prefill_sharp_logits(device, num_heads):
    """Logits ~8x wider than N(0,1)·d^-1/2: a step often exceeds the running
    row max by more than the lazy-softmax margin, so the kernel must rescale
    its O/l accumulators mid-row rather than only on the first step."""
    lens = [(2048, 300)]
    data = causal_fp8_inputs(device, lens, num_heads, 1, 64)
    data.q = data.q * 8.0
    scales = quantize_inputs_fp8(data)
    check_fp8(data, scales)


def test_fp8_prefill_single_token_rows(device):
    """Rows with one, two and three selected tokens (partial first quad)."""
    data = QsaAttnInputs(
        num_reqs=1,
        ctx_len=256,
        query_len=20,
        num_heads=12,
        num_kv_heads=1,
        width=19,
        page_size=64,
        device=device,
    )
    for row, keep in enumerate((1, 2, 3, 4, 5, 15, 16, 17)):
        data.logical_indices[row, keep:] = -1
    # Row 8 selects one aligned group out of order and row 9 a misaligned run.
    data.logical_indices[8, :4] = torch.tensor([7, 5, 6, 4], dtype=torch.int32)
    data.logical_indices[8, 4:] = -1
    data.logical_indices[9, :4] = torch.tensor([9, 10, 11, 12], dtype=torch.int32)
    data.logical_indices[9, 4:] = -1
    scales = quantize_inputs_fp8(data)
    check_fp8(data, scales)


def test_fp8_rejects_missing_scales(device):
    data = QsaAttnInputs(
        num_reqs=1,
        ctx_len=128,
        query_len=2,
        num_heads=12,
        num_kv_heads=1,
        width=19,
        device=device,
    )
    quantize_inputs_fp8(data)
    with pytest.raises(RuntimeError):
        run_or_skip(data)
    with pytest.raises(RuntimeError):
        run_or_skip(data, q_scale=1.0, k_scale=1.0, v_scale=0.0)


def test_fp8_query_rejects_gate_arguments(device):
    """Full-FP8 queries take no output gate, so round_before_gate must not be
    silently ignored either."""
    data = QsaAttnInputs(
        num_reqs=1,
        ctx_len=128,
        query_len=2,
        num_heads=12,
        num_kv_heads=1,
        width=19,
        device=device,
    )
    q_scale, k_scale, v_scale = quantize_inputs_fp8(data)
    scales = dict(q_scale=q_scale, k_scale=k_scale, v_scale=v_scale)
    with pytest.raises(RuntimeError, match="round_before_gate needs an output_gate"):
        run_or_skip(data, round_before_gate=True, **scales)
    gate = torch.zeros(data.q.shape, dtype=torch.bfloat16, device=data.q.device)
    with pytest.raises(RuntimeError, match="output_gate is not currently supported"):
        run_or_skip(data, output_gate=gate, **scales)


# ---------------------------------------------------------------------------
# FP8 prefill: shape, batch, ratio and selection sweeps
# ---------------------------------------------------------------------------
def check_grouped_fp8(device, lens, num_heads, num_kv_heads, page_size, **kw):
    data = grouped_fp8_inputs(device, lens, num_heads, num_kv_heads, page_size, **kw)
    return check_fp8(data, quantize_inputs_fp8(data))


# (num_heads, num_kv_heads): GQA ratios 3 / 6 / 12 / 16 with one or more KV
# heads; ratio 16 is the 16-wide sub-group limit, ratio 3 pads a 4-row DPAS.
GQA_SHAPES = [(3, 1), (6, 1), (12, 1), (16, 1), (6, 2), (24, 2), (32, 2), (12, 4)]


@pytest.mark.parametrize("num_heads,num_kv_heads", GQA_SHAPES)
def test_fp8_gqa_ratios(device, num_heads, num_kv_heads):
    lens = [(1200, 40), (700, 9)]
    check_grouped_fp8(device, lens, num_heads, num_kv_heads, 64)


# MQA: one KV head shared by every query head, several requests.
@pytest.mark.parametrize("num_heads", [3, 6, 12, 16])
@pytest.mark.parametrize("causal", [True, False])
def test_fp8_mqa(device, num_heads, causal):
    lens = [(2300, 300), (900, 1), (1700, 65)]
    check_grouped_fp8(device, lens, num_heads, 1, 832, causal=causal)


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("num_heads,num_kv_heads", [(6, 1), (12, 1), (24, 2)])
@pytest.mark.parametrize("causal", [True, False])
def test_fp8_head_dims(device, head_dim, num_heads, num_kv_heads, causal):
    """Upstream accepts any power-of-two head_dim >= 16; the FP8 kernel is
    instantiated for 64/128/256 (whole 64 B V blocks)."""
    lens = [(2500, 200), (1400, 37)]
    check_grouped_fp8(
        device, lens, num_heads, num_kv_heads, 832, head_dim=head_dim, causal=causal
    )


def test_fp8_rejects_unsupported_head_dim(device):
    data = QsaAttnInputs(
        num_reqs=1,
        ctx_len=128,
        query_len=2,
        num_heads=12,
        num_kv_heads=1,
        width=19,
        head_dim=32,
        device=device,
    )
    scales = quantize_inputs_fp8(data)
    with pytest.raises(RuntimeError):
        run_or_skip(data, q_scale=scales[0], k_scale=scales[1], v_scale=scales[2])


def batch_lens(num_reqs, seed):
    """num_reqs (ctx_len, query_len) pairs with mixed context lengths; about
    a third of the requests are full prefills (query_len == ctx_len)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    lens = []
    for r in range(num_reqs):
        ctx = int(torch.randint(1, 3000, (1,), generator=gen))
        qlen = (
            ctx
            if r % 3 == 0
            else int(torch.randint(1, min(ctx, 300) + 1, (1,), generator=gen))
        )
        lens.append((ctx, qlen))
    return lens


@pytest.mark.parametrize("num_reqs", [1, 2, 5, 17])
@pytest.mark.parametrize("causal", [True, False])
def test_fp8_batches(device, num_reqs, causal):
    """Different batch sizes: requests of mixed length and query count, with
    work-groups straddling request boundaries."""
    lens = batch_lens(num_reqs, seed=num_reqs)
    check_grouped_fp8(device, lens, 12, 1, 832, causal=causal, seed=num_reqs)


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("block_topk", [8, 100, 512])
def test_fp8_causal_and_noncausal(device, causal, block_topk):
    """Causal rows attend to a prefix (plus tail); non-causal rows may select
    groups anywhere in the context, including after their own position."""
    lens = [(4096, 48), (4000, 17)]
    check_grouped_fp8(device, lens, 12, 1, 832, causal=causal, block_topk=block_topk)


@pytest.mark.parametrize("ctx_len", [2**n for n in range(4, 17)])
@pytest.mark.parametrize("page_size", [64, 832])
def test_fp8_seqlen_pow2(device, ctx_len, page_size):
    """Context lengths 16 .. 65536; rows are the last min(ctx, 32)."""
    lens = [(ctx_len, min(ctx_len, 32))]
    check_grouped_fp8(device, lens, 12, 1, page_size)


SEQLEN_EDGES = [
    1,
    2,
    3,
    4,
    5,
    7,
    9,
    15,
    16,
    17,
    31,
    33,
    63,
    65,
    127,
    129,
    255,
    257,
    2051,
    2052,
    2053,
    4095,
    4097,
]


@pytest.mark.parametrize("ctx_len", SEQLEN_EDGES)
@pytest.mark.parametrize("page_size", [64, 832])
def test_fp8_seqlen_edges(device, ctx_len, page_size):
    """Context lengths around tile, group, page and selection-width
    boundaries, as full prefills (every position is a query row) up to 24
    rows."""
    lens = [(ctx_len, min(ctx_len, 24))]
    check_grouped_fp8(device, lens, 6, 1, page_size)


@pytest.mark.parametrize("rows", [1, 15, 16, 17, 255, 256, 257, 1000])
def test_fp8_row_count_edges(device, rows):
    """Row counts around the 16-rows-per-work-group boundary."""
    check_grouped_fp8(device, [(1024, rows)], 12, 1, 64)


@pytest.mark.parametrize("block_topk", [1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 100])
def test_fp8_group_count_edges(device, block_topk):
    """Selection widths 4k+3 around the 16-token step boundary."""
    lens = [(3000, 20), (100, 7)]
    check_grouped_fp8(device, lens, 12, 1, 64, block_topk=block_topk)


@pytest.mark.parametrize("width", [1, 3, 4, 5, 15, 16, 17, 31, 32, 33, 63, 64, 65])
def test_fp8_permuted_width_edges(device, width):
    """Arbitrary (ungrouped) selections of every width around the step size."""
    data = QsaAttnInputs(
        num_reqs=2,
        ctx_len=512,
        query_len=9,
        num_heads=12,
        num_kv_heads=1,
        width=width,
        page_size=96,
        device=device,
    )
    check_fp8(data, quantize_inputs_fp8(data))


def quantize_with_scale(tensor, scale):
    quantized = (tensor.cpu().float() / scale).clamp(-448, 448)
    return quantized.to(torch.float8_e4m3fn).to(tensor.device)


@pytest.mark.parametrize(
    "scales",
    [(1e-3, 1e-3, 1e-3), (1.0, 1.0, 1.0), (50.0, 0.01, 7.0), (0.5, 2.0, 0.25)],
)
@pytest.mark.parametrize("sm_scale", [None, 0.05])
def test_fp8_scales(device, scales, sm_scale):
    """Explicit dequant scales far from the amax/448 default (tiny scales
    saturate the e4m3 range) together with a custom softmax scale."""
    data = grouped_fp8_inputs(device, [(1500, 30)], 12, 1, 832)
    data.q = quantize_with_scale(data.q, scales[0])
    data.k_cache = quantize_with_scale(data.k_cache, scales[1])
    data.v_cache = quantize_with_scale(data.v_cache, scales[2])
    q_scale, k_scale, v_scale = scales
    scored = copy.copy(data)
    scored.q = data.q.float() * q_scale
    scored.k_cache = data.k_cache.float() * k_scale
    scored.v_cache = data.v_cache.float() * v_scale
    if sm_scale is not None:
        scored.q = scored.q * (sm_scale / HEAD_DIM**-0.5)
    expected = ref_qsa_sparse_paged_attention(scored)
    kwargs = {} if sm_scale is None else {"sm_scale": sm_scale}
    out = run_or_skip(data, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale, **kwargs)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(
        out.float().cpu(), expected.float().cpu(), rtol=FP8_RTOL, atol=FP8_ATOL
    )


def test_fp8_empty_batch(device):
    data = grouped_fp8_inputs(device, [(256, 4)], 12, 1, 64)
    scales = quantize_inputs_fp8(data)
    data.q = data.q[:0]
    data.logical_indices = data.logical_indices[:0]
    data.token_to_req = data.token_to_req[:0]
    out = run_or_skip(data, q_scale=scales[0], k_scale=scales[1], v_scale=scales[2])
    assert out.shape == (0, 12, HEAD_DIM) and out.dtype == torch.bfloat16


def test_fp8_all_rows_empty(device):
    data = grouped_fp8_inputs(device, [(256, 40)], 12, 1, 64)
    scales = quantize_inputs_fp8(data)
    data.logical_indices.fill_(-1)
    out = check_fp8(data, scales)
    assert (out == 0).all()


@pytest.mark.parametrize("grouped", [True, False])
def test_fp8_last_cache_rows(device, grouped):
    """Selections that include the very last tokens of the cache (identity
    page table, context filling the cache): the grouped path reads the last
    4-row block, the single-token path's 4-row loads run past the end of the
    surface and must read zeros there."""
    page_size = 64
    ctx = 5 * page_size
    data = grouped_fp8_inputs(
        device, [(ctx, 16)], 12, 1, page_size, block_topk=8, identity_table=True
    )
    # Drop the unwritten spare page so the request's last page is the cache's.
    data.k_cache = data.k_cache[:-1].contiguous()
    data.v_cache = data.v_cache[:-1].contiguous()
    assert data.block_table[0, -1].item() == data.k_cache.shape[0] - 1
    last = torch.arange(ctx - 16, ctx, dtype=torch.int32)
    if not grouped:
        last = last[torch.randperm(16, generator=torch.Generator().manual_seed(3))]
    data.logical_indices[:, :16] = last.to(device)
    data.logical_indices[:, 16:] = -1
    check_fp8(data, quantize_inputs_fp8(data))


def test_fp8_strided_q_out_and_split_kv_cache(device):
    """vLLM layouts: Q/out are head slices of wider tensors and K/V are the
    two halves of one [pages, page, kv_heads, 2*head_dim] cache (token pitch
    1024 B, V base offset 256 B)."""
    data = grouped_fp8_inputs(device, [(2000, 50), (300, 300)], 12, 1, 832)
    scales = quantize_inputs_fp8(data)
    kv = torch.cat([data.k_cache, data.v_cache], dim=-1)
    assert not kv.is_contiguous() or kv.stride(1) == 2 * HEAD_DIM
    data.k_cache, data.v_cache = kv.split(HEAD_DIM, dim=-1)
    wide_q = torch.zeros(
        data.q.shape[0], 24, HEAD_DIM, dtype=data.q.dtype, device=device
    )
    wide_q[:, 4:16] = data.q
    data.q = wide_q[:, 4:16]
    wide_out = torch.full(
        (data.q.shape[0], 24, HEAD_DIM), 7.0, dtype=torch.bfloat16, device=device
    )
    out = wide_out[:, 4:16]
    scored = copy.copy(data)
    scored.q = data.q.float() * scales[0]
    scored.k_cache = data.k_cache.float() * scales[1]
    scored.v_cache = data.v_cache.float() * scales[2]
    expected = ref_qsa_sparse_paged_attention(scored)
    run_or_skip(data, out=out, q_scale=scales[0], k_scale=scales[1], v_scale=scales[2])
    torch.testing.assert_close(
        out.float().cpu(), expected.float().cpu(), rtol=FP8_RTOL, atol=FP8_ATOL
    )
    assert (wide_out[:, :4] == 7.0).all() and (wide_out[:, 16:] == 7.0).all()


def test_fp8_rejects_unaligned_layouts(device):
    data = grouped_fp8_inputs(device, [(256, 4)], 12, 1, 64)
    scales = quantize_inputs_fp8(data)
    kwargs = dict(q_scale=scales[0], k_scale=scales[1], v_scale=scales[2])
    # Q base 16 bytes into the allocation.
    flat = torch.zeros(data.q.numel() + 64, dtype=data.q.dtype, device=device)
    misaligned = copy.copy(data)
    misaligned.q = flat.as_strided(data.q.shape, data.q.stride(), storage_offset=16)
    with pytest.raises(RuntimeError):
        run_or_skip(misaligned, **kwargs)
    # Pages that are not contiguous (every other page of a wider cache).
    paged = copy.copy(data)
    k2 = torch.cat([data.k_cache, data.k_cache], dim=1).view(
        -1, data.page_size, 1, HEAD_DIM
    )
    paged.k_cache = k2[::2]
    paged.v_cache = k2[::2]
    with pytest.raises(RuntimeError):
        run_or_skip(paged, **kwargs)


# ---------------------------------------------------------------------------
# FP8 prefill: sparsity, zero inputs and pairwise cross-dimension coverage
# ---------------------------------------------------------------------------
def dense_indices(ctx_len, query_len, causal):
    """Every token of the context (causal: every token up to the row's own
    position), in sequence order, width = ctx_len."""
    pos = torch.arange(ctx_len - query_len, ctx_len)
    cols = torch.arange(ctx_len)
    tok = cols[None, :].expand(query_len, -1).clone()
    if causal:
        tok = tok.masked_fill(cols[None, :] > pos[:, None], -1)
    return tok.to(torch.int32)


def random_token_indices(ctx_len, query_len, gen, count, causal):
    """``count`` distinct random tokens per row (no group structure), from
    the row's visible prefix when causal; width = count."""
    pos = torch.arange(ctx_len - query_len, ctx_len)
    out = torch.full((query_len, max(count, 1)), -1, dtype=torch.int32)
    for r in range(query_len):
        avail = int(pos[r]) + 1 if causal else ctx_len
        n = min(count, avail)
        out[r, :n] = torch.randperm(avail, generator=gen)[:n].to(torch.int32)
    return out


def selection_builder(kind, causal, ctx_len):
    """Selection builders by sparsity: none, 1/64, 1/8, 1/2 of the context
    as random tokens or 4-token groups, and the full context."""
    if kind == "empty":
        return lambda c, q, g: torch.full((q, 19), -1, dtype=torch.int32)
    if kind == "dense":
        return lambda c, q, g: dense_indices(c, q, causal)
    if kind == "groups512":
        build = causal_block_indices if causal else noncausal_block_indices
        return lambda c, q, g: build(c, q, g, block_topk=512)
    frac = {
        "tokens1/64": 64,
        "tokens1/8": 8,
        "tokens1/2": 2,
        "groups1/64": 64,
        "groups1/8": 8,
        "groups1/2": 2,
    }[kind]
    count = max(ctx_len // frac, 1)
    if kind.startswith("tokens"):
        return lambda c, q, g: random_token_indices(c, q, g, count, causal)
    build = causal_block_indices if causal else noncausal_block_indices
    return lambda c, q, g: build(c, q, g, block_topk=max(count // 4, 1))


SPARSITY_KINDS = [
    "empty",
    "tokens1/64",
    "groups1/64",
    "tokens1/8",
    "groups1/8",
    "tokens1/2",
    "groups1/2",
    "dense",
]


@pytest.mark.parametrize("kind", SPARSITY_KINDS)
@pytest.mark.parametrize("causal", [True, False])
def test_fp8_sparsity(device, kind, causal):
    """Selection density from nothing to the full context (ctx 4096)."""
    ctx = 4096
    data = grouped_fp8_inputs(
        device,
        [(ctx, 24), (1000, 9)],
        12,
        1,
        832,
        causal=causal,
        indices=selection_builder(kind, causal, ctx),
    )
    out = check_fp8(data, quantize_inputs_fp8(data))
    if kind == "empty":
        assert (out == 0).all()
    if kind == "dense" and not causal:
        assert (data.logical_indices[:24] >= 0).all()


@pytest.mark.parametrize("zeroed", ["q", "k", "v", "qk", "qkv"])
@pytest.mark.parametrize("kind", ["dense", "groups1/8"])
def test_fp8_zero_inputs(device, zeroed, kind):
    """All-zero operands: zero Q or K give a uniform softmax (the output is
    the mean of the selected V), zero V gives exactly zero output."""
    ctx = 2048
    data = grouped_fp8_inputs(
        device,
        [(ctx, 24)],
        12,
        1,
        64,
        indices=selection_builder(kind, True, ctx),
    )
    if "q" in zeroed:
        data.q.zero_()
    if "k" in zeroed:
        data.k_cache.zero_()
    if "v" in zeroed:
        data.v_cache.zero_()
    out = check_fp8(data, quantize_inputs_fp8(data))
    if "v" in zeroed:
        assert (out == 0).all()


def pairwise_cases(dims, seed=0, candidates=300):
    """Greedy all-pairs covering array over ``dims`` ({name: values}):
    every value pair of every two dimensions appears in at least one case.
    Deterministic; roughly (max |values|)^2 cases instead of the product."""
    import itertools
    import random

    names = list(dims)
    rng = random.Random(seed)
    uncovered = set()
    for a, b in itertools.combinations(range(len(names)), 2):
        for va in range(len(dims[names[a]])):
            for vb in range(len(dims[names[b]])):
                uncovered.add((a, va, b, vb))

    def pairs(case):
        return {
            (a, case[a], b, case[b])
            for a, b in itertools.combinations(range(len(names)), 2)
        }

    cases = []
    while uncovered:
        best, best_gain = None, -1
        for _ in range(candidates):
            case = tuple(rng.randrange(len(dims[n])) for n in names)
            gain = len(pairs(case) & uncovered)
            if gain > best_gain:
                best, best_gain = case, gain
        uncovered -= pairs(best)
        cases.append({n: dims[n][v] for n, v in zip(names, best)})
    return cases


PAIRWISE_DIMS = {
    "head_dim": [64, 128, 256],
    "heads": [(3, 1), (6, 1), (12, 1), (16, 1), (24, 2), (12, 4)],
    "page_size": [64, 130, 832, 1600],
    "causal": [True, False],
    "ctx_len": [5, 17, 2051, 4096, 32768],
    "sparsity": ["empty", "tokens1/8", "groups1/8", "groups512", "dense"],
    "num_reqs": [1, 3],
    "scales": ["amax", "fixed"],
}
PAIRWISE_CASES = pairwise_cases(PAIRWISE_DIMS)


def pairwise_id(case):
    return "_".join(
        f"{k}={v}".replace(" ", "").replace("/", "of") for k, v in case.items()
    )


@pytest.mark.parametrize("case", PAIRWISE_CASES, ids=pairwise_id)
def test_fp8_pairwise(device, case):
    """All-pairs combinations of head_dim x GQA shape x page size x
    causality x context length x sparsity x batch x scale mode."""
    ctx = case["ctx_len"]
    num_heads, num_kv_heads = case["heads"]
    qlen = min(ctx, 24)
    lens = [(ctx, qlen)]
    if case["num_reqs"] == 3:
        lens += [(max(ctx // 2 + 1, 1), min(ctx // 2 + 1, 17)), (37, 5)]
    causal = case["causal"]
    data = grouped_fp8_inputs(
        device,
        lens,
        num_heads,
        num_kv_heads,
        case["page_size"],
        head_dim=case["head_dim"],
        causal=causal,
        seed=sum(map(ord, pairwise_id(case))) % 1000,
        indices=selection_builder(case["sparsity"], causal, ctx),
    )
    if case["scales"] == "amax":
        scales = quantize_inputs_fp8(data)
    else:
        scales = (0.5, 2.0, 0.25)
        data.q = quantize_with_scale(data.q, scales[0])
        data.k_cache = quantize_with_scale(data.k_cache, scales[1])
        data.v_cache = quantize_with_scale(data.v_cache, scales[2])
    check_fp8(data, scales)


def test_fp8_padded_requests_and_out_of_range_tokens(device):
    """Upstream validity contract: rows whose token_to_req is -1 or beyond
    the page table (cudagraph padding) write zeros; tokens whose page lies
    outside the page table, or whose page-table entry is -1 or beyond the
    cache, are treated as unselected."""
    data = grouped_fp8_inputs(device, [(1500, 40), (900, 12)], 12, 1, 64)
    scales = quantize_inputs_fp8(data)
    data.token_to_req[3] = -1
    data.token_to_req[45] = 7  # only two requests
    # Row 5: a token past the page table (page >= width); row 6: tokens in a
    # page whose table entry is -1; row 7: a page-table entry past the cache.
    data.logical_indices[5, 0] = data.block_table.shape[1] * 64 + 3
    data.block_table = torch.cat(
        [data.block_table, torch.full((2, 1), -1, dtype=torch.int32, device=device)], 1
    )
    hole_page = data.block_table.shape[1] - 1
    data.logical_indices[6, :8] = torch.arange(
        hole_page * 64, hole_page * 64 + 8, dtype=torch.int32, device=device
    )
    data.block_table = torch.cat(
        [data.block_table, torch.full((2, 1), 10**6, dtype=torch.int32, device=device)],
        1,
    )
    far_page = data.block_table.shape[1] - 1
    data.logical_indices[7, 1] = far_page * 64 + 5
    data.logical_indices[7, 2] = far_page * 64 + 6

    # Reference: drop the invalid entries explicitly.
    ref_data = copy.copy(data)
    ref_data.logical_indices = data.logical_indices.clone()
    ref_data.logical_indices[5, 0] = -1
    ref_data.logical_indices[6, :8] = -1
    ref_data.logical_indices[7, 1:3] = -1
    ref_data.logical_indices[3] = -1
    ref_data.logical_indices[45] = -1
    ref_data.token_to_req = data.token_to_req.clamp(0, 1)
    ref_data.q = data.q.float() * scales[0]
    ref_data.k_cache = data.k_cache.float() * scales[1]
    ref_data.v_cache = data.v_cache.float() * scales[2]
    expected = ref_qsa_sparse_paged_attention(ref_data)
    out = run_or_skip(data, q_scale=scales[0], k_scale=scales[1], v_scale=scales[2])
    assert torch.isfinite(out.float()).all()
    assert (out[3] == 0).all() and (out[45] == 0).all()
    assert (out[5] != 0).any() and (out[6] != 0).any()
    torch.testing.assert_close(
        out.float().cpu(), expected.float().cpu(), rtol=FP8_RTOL, atol=FP8_ATOL
    )


def poison_unreferenced_slots(data, scales):
    """Overwrite the K/V of every physical token that no valid index of any
    valid row references with NaN / +448 / -448 (e4m3 has no inf: inf
    converts to NaN, 448 is the largest magnitude), and the Q of every row
    whose request is invalid with NaN.  Returns the clean copy of the
    indices the reference should use (invalid entries dropped)."""
    device = data.q.device
    rows, width = data.logical_indices.shape
    num_pages, page_size = data.k_cache.shape[:2]
    num_reqs, table_width = data.block_table.shape
    idx = data.logical_indices.clone()
    req = data.token_to_req.long()
    req_ok = (req >= 0) & (req < num_reqs)
    safe_req = req.clamp(0, num_reqs - 1)
    tok = idx.long()
    page = tok.clamp(min=0) // page_size
    page_ok = page < table_width
    entry = data.block_table[safe_req[:, None], page.clamp(max=table_width - 1)].long()
    entry_ok = (entry >= 0) & (entry < num_pages)
    valid = (tok >= 0) & req_ok[:, None] & page_ok & entry_ok
    idx[~valid] = -1
    phys = (entry * page_size + tok.clamp(min=0) % page_size)[valid]
    referenced = torch.zeros(num_pages * page_size, dtype=torch.bool, device=device)
    referenced[phys] = True
    poison = torch.tensor([float("nan"), 448.0, -448.0], device=device)
    n_bad = int((~referenced).sum())
    pattern = poison[torch.arange(n_bad, device=device) % 3]
    for cache in (data.k_cache, data.v_cache):
        flat = cache.view(num_pages * page_size, -1)
        flat[~referenced] = pattern[:, None].to(cache.dtype)
    data.q[~req_ok] = torch.tensor(float("nan"), device=device).to(data.q.dtype)
    assert torch.isnan(data.k_cache.float()).any()
    return idx, req_ok


@pytest.mark.parametrize("kind", ["groups512", "tokens1/8", "dense"])
@pytest.mark.parametrize("page_size", [64, 832])
def test_fp8_poisoned_unreferenced_slots(device, kind, page_size):
    """Every cache slot the kernel must not use holds NaN or +-448, including
    the tokens its clamped loads land on (page 0, the last page-table entry,
    the last cache page) and the neighbours inside each 4-row V block; padded
    rows carry NaN queries.  Any leak shows up as NaN/inf or a huge error."""
    data = grouped_fp8_inputs(
        device,
        [(1500, 40), (900, 12)],
        12,
        1,
        page_size,
        indices=selection_builder(kind, True, 1500),
    )
    scales = quantize_inputs_fp8(data)
    # The four invalidity cases of the upstream contract.
    data.token_to_req[3] = -1
    data.token_to_req[45] = 7
    data.logical_indices[5, 0] = data.block_table.shape[1] * page_size + 3
    data.block_table = torch.cat(
        [
            data.block_table,
            torch.tensor([[-1], [10**6]], dtype=torch.int32, device=device).repeat(
                1, 1
            ),
        ],
        1,
    )
    hole_page = data.block_table.shape[1] - 1  # -1 for request 0, 1e6 for request 1
    data.logical_indices[6, :4] = torch.arange(
        hole_page * page_size,
        hole_page * page_size + 4,
        dtype=torch.int32,
        device=device,
    )
    data.logical_indices[44, :2] = torch.arange(
        hole_page * page_size + 5,
        hole_page * page_size + 7,
        dtype=torch.int32,
        device=device,
    )

    clean_indices, req_ok = poison_unreferenced_slots(data, scales)
    ref_data = copy.copy(data)
    ref_data.logical_indices = clean_indices
    ref_data.token_to_req = torch.where(
        req_ok, data.token_to_req, torch.zeros_like(data.token_to_req)
    )
    ref_data.q = data.q.float().nan_to_num(0.0) * scales[0]
    ref_data.k_cache = data.k_cache.float() * scales[1]
    ref_data.v_cache = data.v_cache.float() * scales[2]
    expected = ref_qsa_sparse_paged_attention(ref_data)
    assert torch.isfinite(expected).all()

    out = run_or_skip(data, q_scale=scales[0], k_scale=scales[1], v_scale=scales[2])
    assert torch.isfinite(out.float()).all()
    assert (out[3] == 0).all() and (out[45] == 0).all()
    assert (out[5] != 0).any() and (out[6] != 0).any() and (out[44] != 0).any()
    torch.testing.assert_close(
        out.float().cpu(), expected.float().cpu(), rtol=FP8_RTOL, atol=FP8_ATOL
    )


# Upstream's kernel takes any page size (the cache layer only requires a
# multiple of the compress ratio); its tests use 784/800 (TP4) and 1568/1600
# (TP1/TP2) hybrid-cache blocks, 1024 on AMD, and 24/16/4 in the selection
# tests; vLLM's XPU block for Qwen3.8 is 832.  Pages below 4 or not a multiple
# of 4 split every compression group across pages (single-token path); 4096
# holds the whole 3000-token context in one page.
PAGE_SIZES = [
    1,
    2,
    3,
    4,
    5,
    7,
    8,
    13,
    16,
    24,
    32,
    48,
    50,
    96,
    128,
    256,
    512,
    784,
    800,
    832,
    1024,
    1568,
    1600,
    2048,
    4096,
]


@pytest.mark.parametrize("page_size", PAGE_SIZES)
def test_fp8_page_sizes(device, page_size):
    lens = [(3000, 24), (700, 9)]
    check_grouped_fp8(device, lens, 12, 1, page_size)


@pytest.mark.parametrize("page_size", [3, 24, 1600])
@pytest.mark.parametrize("num_kv_heads", [2, 4])
def test_fp8_page_sizes_multi_kv_head(device, page_size, num_kv_heads):
    lens = [(2600, 20)]
    check_grouped_fp8(device, lens, 6 * num_kv_heads, num_kv_heads, page_size)


def test_fp8_page_size_bound(device):
    """65536 is the largest page the token -> page magic division is exact
    for (and the kernel's declared limit); 65537 is rejected."""
    data = grouped_fp8_inputs(device, [(70000, 8)], 6, 1, 65536, head_dim=64)
    assert data.k_cache.shape[0] == 3  # two pages of context + the spare
    check_fp8(data, quantize_inputs_fp8(data))

    data = grouped_fp8_inputs(device, [(70000, 2)], 6, 1, 65537, head_dim=64)
    scales = quantize_inputs_fp8(data)
    with pytest.raises(RuntimeError):
        run_or_skip(data, q_scale=scales[0], k_scale=scales[1], v_scale=scales[2])


def _build_hybrid_cache_qsa_inputs(
    device,
    num_rows,
    num_query_heads,
    num_kv_heads,
    page_size,
    num_requests,
    fp8,
    seed=17,
):
    """Build large-page hybrid-cache QSA inputs with interleaved KV views and strided indices."""
    cpu_gen = torch.Generator().manual_seed(seed)
    dev_gen = torch.Generator(device=device).manual_seed(seed)
    block_topk = 512
    ratio = 4
    selection_width = block_topk * ratio + ratio - 1
    pages_per_req = 65
    total_pages = num_requests * pages_per_req

    q = torch.randn(
        num_rows,
        num_query_heads,
        HEAD_DIM,
        generator=dev_gen,
        device=device,
        dtype=torch.bfloat16,
    )
    kv_interleaved = torch.randn(
        total_pages,
        page_size,
        num_kv_heads,
        2 * HEAD_DIM,
        generator=dev_gen,
        device=device,
        dtype=torch.bfloat16,
    )
    k_cache, v_cache = kv_interleaved.split(HEAD_DIM, dim=-1)
    block_table = (
        torch.randperm(total_pages, generator=cpu_gen)
        .reshape(num_requests, pages_per_req)
        .to(device=device, dtype=torch.int32)
    )

    base_rows = math.ceil(num_rows / num_requests)
    row_counts = [base_rows] * (num_requests - 1) + [
        num_rows - base_rows * (num_requests - 1)
    ]
    token_to_req = torch.repeat_interleave(
        torch.arange(num_requests, dtype=torch.int32),
        torch.tensor(row_counts, dtype=torch.int64),
    ).to(device)

    max_ctx = pages_per_req * page_size - 1
    row_blocks = []
    for req_idx, req_rows in enumerate(row_counts):
        if req_rows == 0:
            continue
        ctx_len = req_rows + 8 if (req_idx % 3 == 1) else max_ctx
        row_blocks.append(
            causal_block_indices(ctx_len, req_rows, cpu_gen, block_topk=block_topk, ratio=ratio)
        )
    expanded = torch.cat(row_blocks, dim=0).to(device)

    # Pack an extra trailing count column and slice it off to exercise non-contiguous index rows.
    packed_indices = torch.empty(
        (num_rows, selection_width + 1), device=device, dtype=torch.int32
    )
    packed_indices[:, :selection_width] = expanded
    packed_indices[:, selection_width] = (expanded >= 0).sum(dim=1).to(torch.int32)
    indices = packed_indices[:, :selection_width]
    assert indices.stride(0) == selection_width + 1

    data = QsaAttnInputs.__new__(QsaAttnInputs)
    data.logical_indices = indices
    data.block_table = block_table
    data.token_to_req = token_to_req
    data.page_size = page_size

    if fp8:
        # Distinct non-unit scales verify independent K/V scale handling.
        k_scale, v_scale = 0.5, 2.0
        data.q, q_scale = quantize_fp8(q)
        data.k_cache = (k_cache / k_scale).to(torch.float8_e4m3fn)
        data.v_cache = (v_cache / v_scale).to(torch.float8_e4m3fn)
        return data, (q_scale, k_scale, v_scale)

    data.q, data.k_cache, data.v_cache = q, k_cache, v_cache
    return data, None


# Large hybrid-cache page sizes (784/800/1024/1568/1600) across TP1/TP2/TP4 head splits.
HYBRID_CACHE_QSA_CASES = [
    pytest.param(1, 24, 2, 1600, 2, False, id="tp1_r1"),
    pytest.param(16, 12, 1, 1600, 3, False, id="tp2_r16"),
    pytest.param(32, 6, 1, 800, 5, False, id="tp4_r32"),
    pytest.param(128, 24, 2, 1568, 7, False, id="tp1_r128"),
    pytest.param(257, 6, 1, 800, 13, False, id="tp4_r257"),
    pytest.param(513, 6, 1, 784, 17, False, id="tp4_r513"),
    pytest.param(700, 6, 1, 800, 23, False, id="tp4_r700"),
    pytest.param(1024, 24, 2, 1600, 33, False, id="tp1_r1024"),
    pytest.param(2048, 24, 2, 1600, 63, False, id="tp1_r2048"),
    pytest.param(1, 24, 2, 1600, 2, True, id="tp1_r1_fp8"),
    pytest.param(128, 24, 2, 1568, 7, True, id="tp1_r128_fp8"),
    pytest.param(2048, 24, 2, 1600, 63, True, id="tp1_r2048_fp8"),
    pytest.param(32, 6, 1, 1024, 2, False, id="tp4_p1024_r32"),
    pytest.param(257, 6, 1, 1024, 2, False, id="tp4_p1024_r257"),
    pytest.param(513, 6, 1, 1024, 2, False, id="tp4_p1024_r513"),
    pytest.param(257, 6, 1, 800, 13, True, id="tp4_r257_fp8"),
    pytest.param(513, 6, 1, 784, 17, True, id="tp4_r513_fp8"),
    pytest.param(1024, 12, 1, 1600, 33, True, id="tp2_r1024_fp8"),
]


@pytest.mark.parametrize(
    "num_rows,num_query_heads,num_kv_heads,page_size,num_requests,fp8",
    HYBRID_CACHE_QSA_CASES,
)
def test_qsa_hybrid_cache_large_page_correctness(
    device,
    num_rows,
    num_query_heads,
    num_kv_heads,
    page_size,
    num_requests,
    fp8,
):
    """Verify QSA sparse paged attention on large hybrid-cache pages in BF16 and FP8."""
    data, scales = _build_hybrid_cache_qsa_inputs(
        device, num_rows, num_query_heads, num_kv_heads, page_size, num_requests, fp8
    )
    if fp8:
        q_scale, k_scale, v_scale = scales
        out = run_or_skip(data, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale)
        expected = ref_qsa_sparse_paged_attention(
            data, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale
        )
    else:
        out = run_or_skip(data)
        expected = ref_qsa_sparse_paged_attention(data)

    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(
        out.float().cpu(), expected.float().cpu(), rtol=FP8_RTOL, atol=FP8_ATOL
    )


@pytest.fixture(scope="module")
def device():
    if not torch.xpu.is_available():
        pytest.skip("XPU is not available")
    return torch.device("xpu")


def causal_block_indices(ctx_len, query_len, gen, block_topk=512, ratio=4):
    """Index rows the way vLLM's qsa_expand_block_indices builds them.

    Query row i sits at position ctx_len - query_len + i and selects its top
    ``block_topk`` visible compression groups (all of them while they fit),
    expanded to ``ratio`` tokens each and in score order, then the incomplete
    causal tail.
    """
    width = block_topk * ratio + ratio - 1
    pos = torch.arange(ctx_len - query_len, ctx_len)
    groups = max(ctx_len // ratio, 1)
    visible = (pos + 1) // ratio
    col = torch.arange(groups)
    scores = torch.rand(query_len, groups, generator=gen)
    scores = scores.masked_fill(col[None, :] >= visible[:, None], -float("inf"))
    k = min(block_topk, groups)
    sel = torch.topk(scores, k, dim=-1).indices
    sel = torch.cat([sel, torch.zeros(query_len, block_topk - k, dtype=sel.dtype)], 1)
    complete = visible.clamp(max=block_topk)
    cols = torch.arange(width)
    expanded = complete[:, None] * ratio
    is_exp = cols[None, :] < expanded
    tok_exp = sel[:, (cols // ratio).clamp(max=block_topk - 1)] + 0
    tok_exp = tok_exp * ratio + (cols % ratio)[None, :]
    toff = cols[None, :] - expanded
    tail_start = visible * ratio
    is_tail = (~is_exp) & (toff < (pos + 1 - tail_start)[:, None]) & (toff < ratio - 1)
    tok = torch.where(is_exp, tok_exp, tail_start[:, None] + toff)
    return torch.where(is_exp | is_tail, tok, -1).to(torch.int32)
