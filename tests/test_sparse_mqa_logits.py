# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
import random

import pytest
import torch

from .utils import get_test_scope

NUM_HEADS = 32
HEAD_DIM = 128
GRAN_K = 32

_E2M1_VALUES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _is_xe3p() -> bool:
    if not hasattr(torch, "xpu") or not torch.xpu.is_available():
        return False
    from deepklox import _C

    return bool(_C.is_xe3p(0))


pytestmark = pytest.mark.skipif(not _is_xe3p(), reason="Xe3P XPU required")


def _ceil_to_ue8m0(x: torch.Tensor) -> torch.Tensor:
    return torch.pow(2.0, torch.ceil(torch.log2(x)))


def _pack_ue8m0(sf: torch.Tensor) -> torch.Tensor:
    """[..., 4] power-of-two float scales -> int32 with group g in byte g."""
    exp = (sf.contiguous().view(torch.int32) >> 23) & 0xFF
    packed = exp[..., 0] | (exp[..., 1] << 8) | (exp[..., 2] << 16) | (exp[..., 3] << 24)
    return packed.to(torch.int32)


def _quantize_e2m1(x: torch.Tensor) -> torch.Tensor:
    boundaries = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=x.device, dtype=x.dtype)
    idx = torch.bucketize(x.abs().clamp_max(6.0), boundaries)
    sign = (x < 0) & (idx != 0)
    return idx.to(torch.uint8) | (sign.to(torch.uint8) << 3)


def _decode_e2m1(codes: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(_E2M1_VALUES + [-v for v in _E2M1_VALUES], device=codes.device)
    return lut[codes.long()]


def cast_to_mx(x: torch.Tensor, is_fp4: bool):
    """Per-32 UE8M0 block scaling of [..., 128] -> (data, packed int32 scales, dequantized fp32)."""
    x = x.float()
    xg = x.view(*x.shape[:-1], HEAD_DIM // GRAN_K, GRAN_K)
    amax = xg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-4)
    sf = _ceil_to_ue8m0(amax / (6.0 if is_fp4 else 448.0))
    scaled = xg / sf
    if is_fp4:
        codes = _quantize_e2m1(scaled).view(*x.shape)
        deq = (_decode_e2m1(codes).view_as(xg) * sf).view_as(x)
        packed = (codes[..., 0::2] & 0x0F) | ((codes[..., 1::2] & 0x0F) << 4)
        data = packed.view(torch.int8).contiguous()
    else:
        data = scaled.to(torch.float8_e4m3fn).view(*x.shape).contiguous()
        deq = (data.float().view_as(xg) * sf).view_as(x)
    return data, _pack_ue8m0(sf.squeeze(-1)), deq


def make_contiguous_case(num_rows: int, avg_kv: int, sbk: int, unaligned: bool, seed: int):
    """DeepGEMM-like layout: a few requests, rows of one request share ks, ke grows per row."""
    rng = random.Random(seed)
    num_requests = min(num_rows, rng.randint(2, 4))
    cuts = sorted(rng.sample(range(1, num_rows), num_requests - 1)) if num_rows > 1 else []
    bounds = [0] + cuts + [num_rows]
    ks, ke = [], []
    kv_end = 0
    for r0, r1 in zip(bounds[:-1], bounds[1:]):
        start = -(-kv_end // sbk) * sbk + (rng.randint(1, sbk - 1) if unaligned else 0)
        length = max(1, avg_kv + rng.randint(-avg_kv // 4, avg_kv // 4))
        for r in range(r0, r1):
            ks.append(start)
            ke.append(start + length + (r - r0))
        kv_end = ke[-1]
    return ks, ke, kv_end


def make_sparse_kv_block_indices(ks, ke, num_max_sparse_blocks, sbk, seed):
    """Valid blocks first (sorted random subset if the row does not fit), random padding after."""
    rng = random.Random(seed)
    rows = []
    for s, e in zip(ks, ke):
        first = s // sbk
        avail = -(-max(0, e - s) // sbk)
        if avail <= num_max_sparse_blocks:
            blocks = list(range(first, first + avail))
        else:
            blocks = sorted(rng.sample(range(first, first + avail), num_max_sparse_blocks))
        blocks += [rng.randint(-5, 1 << 20) for _ in range(num_max_sparse_blocks - len(blocks))]
        rows.append(blocks)
    return torch.tensor(rows, dtype=torch.int32)


def reference_and_mask(q_deq, kv_deq, weights, indices, ks, ke, num_kv, sbk, unaligned):
    """fp32 reference [rows, S*sbk] and the mask of columns the kernel must produce."""
    rows, S = indices.shape
    ks_t = torch.tensor(ks, device=q_deq.device)
    ke_t = torch.tensor(ke, device=q_deq.device)
    kb = ks_t.clamp_max(num_kv)
    kend = torch.maximum(kb, ke_t.clamp_max(num_kv))
    n_valid = torch.div(kend - kb + sbk - 1, sbk, rounding_mode="floor").clamp_max(S)
    offset = ks_t % sbk if unaligned else torch.zeros_like(ks_t)

    idx = indices.to(q_deq.device).long()
    tok = idx[:, :, None] * sbk + offset[:, None, None] + torch.arange(sbk, device=q_deq.device)
    tok = tok.view(rows, S * sbk)
    col_block = torch.arange(S * sbk, device=q_deq.device) // sbk
    mask = (col_block[None, :] < n_valid[:, None]) & (tok >= ks_t[:, None]) & (tok < ke_t[:, None])
    mask &= tok < num_kv

    ref = torch.zeros(rows, S * sbk, device=q_deq.device)
    for r in range(rows):
        t = tok[r].clamp(0, num_kv - 1)
        score = torch.relu(q_deq[r] @ kv_deq[t].T)  # [H, S*sbk]
        ref[r] = (score * weights[r].float()[:, None]).sum(0)
    return ref, mask


def assert_close(got: torch.Tensor, exp: torch.Tensor, what: str = ""):
    """bf16 output rounding dominates; the fp32 dot products are exact up to accumulation order."""
    assert got.numel() > 0, f"{what}: nothing to check"
    assert torch.isfinite(got).all(), f"{what}: non-finite logits"
    tol = 1e-2 * exp.abs() + 1e-2 * exp.abs().mean() + 1e-3
    bad = (got - exp).abs() > tol
    assert not bad.any(), (
        f"{what}: {int(bad.sum())}/{got.numel()} mismatches, max abs err {(got - exp).abs().max().item():.4g}"
    )


def _qk_dtype(is_fp4: bool) -> torch.dtype:
    return torch.int8 if is_fp4 else torch.float8_e4m3fn


# ---------------------------------------------------------------------------
# Contiguous KV
# ---------------------------------------------------------------------------


def _run_case(num_rows, avg_kv, S, is_fp4, unaligned, seed=0, sbk=16, w_pad=0):
    from deepklox import fp8_fp4_sparse_mqa_logits, get_sparse_mqa_logits_metadata

    device = "xpu:0"
    torch.manual_seed(seed)
    ks, ke, num_kv = make_contiguous_case(num_rows, avg_kv, sbk, unaligned, seed)
    num_kv = max(num_kv, 1)
    indices = make_sparse_kv_block_indices(ks, ke, S, sbk, seed).to(device)

    q = torch.randn(num_rows, NUM_HEADS, HEAD_DIM, device=device)
    kv = torch.randn(num_kv, HEAD_DIM, device=device)
    weights_full = torch.randn(num_rows, NUM_HEADS + w_pad, device=device).to(torch.bfloat16)
    weights = weights_full[:, :NUM_HEADS]
    q_fp, q_sf, q_deq = cast_to_mx(q, is_fp4)
    kv_fp, kv_sf, kv_deq = cast_to_mx(kv, is_fp4)

    ks_t = torch.tensor(ks, dtype=torch.int32, device=device)
    ke_t = torch.tensor(ke, dtype=torch.int32, device=device)
    qk_dtype = _qk_dtype(is_fp4)
    metadata = get_sparse_mqa_logits_metadata(ks_t, ke_t, num_kv, indices, qk_dtype, sbk, unaligned)
    logits = fp8_fp4_sparse_mqa_logits((q_fp, q_sf), (kv_fp, kv_sf), weights, metadata, S, sbk, unaligned)
    torch.xpu.synchronize()
    assert logits.shape == (num_rows, S * sbk) and logits.dtype == torch.bfloat16

    ref, mask = reference_and_mask(q_deq, kv_deq, weights, indices, ks, ke, num_kv, sbk, unaligned)
    assert_close(logits.float()[mask], ref[mask])
    return logits, mask


CASES = [
    # num_rows, avg_kv, S
    (1, 40, 4),
    (7, 100, 8),
    (64, 1000, 64),
    (128, 3000, 128),
    (64, 5000, 512),
]
if get_test_scope() == "ci":
    CASES = CASES[:3]


@pytest.mark.parametrize("sbk", [8, 16])
@pytest.mark.parametrize("unaligned", [False, True])
@pytest.mark.parametrize("is_fp4", [True, False])
@pytest.mark.parametrize("num_rows, avg_kv, S", CASES)
def test_sparse_mqa_logits(num_rows, avg_kv, S, is_fp4, unaligned, sbk):
    _run_case(num_rows, avg_kv, S, is_fp4, unaligned, seed=num_rows * 7 + S, sbk=sbk)


@pytest.mark.parametrize("sbk", [8, 16])
@pytest.mark.parametrize("is_fp4", [True, False])
def test_sparse_mqa_logits_padded_weights_and_empty_rows(is_fp4, sbk):
    """Padded weight row stride, plus rows with zero valid blocks (ks == ke)."""
    from deepklox import fp8_fp4_sparse_mqa_logits, get_sparse_mqa_logits_metadata

    device = "xpu:0"
    S, rows = 32, 16
    num_kv = 700
    ks = [0, 5, 100, 100, 699, 700, 300, 17] * 2
    # Includes ke > num_kv, empty rows and odd valid-block counts.
    ke = [0, 5, 700, 101, 700, 700, 300 + 16 * 40, 17 + 3 * sbk] * 2
    indices = make_sparse_kv_block_indices(ks, ke, S, sbk, seed=3).to(device)
    torch.manual_seed(3)
    q_fp, q_sf, q_deq = cast_to_mx(torch.randn(rows, NUM_HEADS, HEAD_DIM, device=device), is_fp4)
    kv_fp, kv_sf, kv_deq = cast_to_mx(torch.randn(num_kv, HEAD_DIM, device=device), is_fp4)
    weights = torch.randn(rows, 48, device=device).to(torch.bfloat16)[:, :NUM_HEADS]
    for unaligned in (False, True):
        ks_t = torch.tensor(ks, dtype=torch.int32, device=device)
        ke_t = torch.tensor(ke, dtype=torch.int32, device=device)
        qk_dtype = _qk_dtype(is_fp4)
        metadata = get_sparse_mqa_logits_metadata(ks_t, ke_t, num_kv, indices, qk_dtype, sbk, unaligned)
        logits = fp8_fp4_sparse_mqa_logits((q_fp, q_sf), (kv_fp, kv_sf), weights, metadata, S, sbk, unaligned)
        ref, mask = reference_and_mask(q_deq, kv_deq, weights, indices, ks, ke, num_kv, sbk, unaligned)
        assert_close(logits.float()[mask], ref[mask], f"{unaligned=}")


@pytest.mark.skipif(get_test_scope() == "ci", reason="needs ~2 GB of KV")
@pytest.mark.parametrize("is_fp4", [True, False])
def test_sparse_mqa_logits_kv_beyond_2_pow_24(is_fp4):
    """Block-2D surfaces hold at most 2^24 rows: rows whose KV lies past that must still be right."""
    from deepklox import fp8_fp4_sparse_mqa_logits, get_sparse_mqa_logits_metadata

    device = "xpu:0"
    S, sbk = 16, 16
    num_kv = (1 << 24) + 1000
    torch.manual_seed(5)
    elem_dim = HEAD_DIM // 2 if is_fp4 else HEAD_DIM
    # Only the rows' own KV windows get real data; the rest of the pool is filler.
    kv_fp = torch.zeros(num_kv, elem_dim, device=device, dtype=torch.int8)
    kv_sf = torch.full((num_kv,), 0x7F7F7F7F, device=device, dtype=torch.int32)
    if not is_fp4:
        kv_fp = kv_fp.view(torch.float8_e4m3fn)
    ks = [0, (1 << 24) - 100, num_kv - S * sbk]  # below, straddling and past 2^24
    kv_deq = torch.zeros(num_kv, HEAD_DIM, device=device)
    for s in ks:
        d, sf, deq = cast_to_mx(torch.randn(S * sbk, HEAD_DIM, device=device), is_fp4)
        kv_fp[s : s + S * sbk] = d
        kv_sf[s : s + S * sbk] = sf
        kv_deq[s : s + S * sbk] = deq
    ke = [s + S * sbk for s in ks]
    rows = len(ks)
    q_fp, q_sf, q_deq = cast_to_mx(torch.randn(rows, NUM_HEADS, HEAD_DIM, device=device), is_fp4)
    weights = torch.randn(rows, NUM_HEADS, device=device).to(torch.bfloat16)
    for unaligned in (False, True):
        indices = make_sparse_kv_block_indices(ks, ke, S, sbk, seed=5).to(device)
        ks_t = torch.tensor(ks, dtype=torch.int32, device=device)
        ke_t = torch.tensor(ke, dtype=torch.int32, device=device)
        qk_dtype = _qk_dtype(is_fp4)
        metadata = get_sparse_mqa_logits_metadata(ks_t, ke_t, num_kv, indices, qk_dtype, sbk, unaligned)
        logits = fp8_fp4_sparse_mqa_logits((q_fp, q_sf), (kv_fp, kv_sf), weights, metadata, S, sbk, unaligned)
        ref, mask = reference_and_mask(q_deq, kv_deq, weights, indices, ks, ke, num_kv, sbk, unaligned)
        assert_close(logits.float()[mask], ref[mask], f"{unaligned=}")


@pytest.mark.skipif(get_test_scope() == "ci", reason="large reference computation")
@pytest.mark.parametrize("sbk", [8, 16])
@pytest.mark.parametrize("is_fp4", [True, False])
def test_sparse_mqa_logits_large(is_fp4, sbk):
    """Production-like shape: long contexts, S = 2048 sampled blocks per row."""
    _run_case(256, 32768, 2048, is_fp4, unaligned=True, seed=11, sbk=sbk)


@pytest.mark.parametrize("sbk", [8, 16])
@pytest.mark.parametrize("is_fp4", [True, False])
def test_sparse_mqa_logits_metadata_reuse_and_determinism(is_fp4, sbk):
    """One metadata tensor serves several indexer layers; repeated calls are bitwise identical."""
    from deepklox import fp8_fp4_sparse_mqa_logits, get_sparse_mqa_logits_metadata

    device = "xpu:0"
    rows, S = 24, 32
    ks, ke, num_kv = make_contiguous_case(rows, 400, sbk, True, seed=21)
    indices = make_sparse_kv_block_indices(ks, ke, S, sbk, seed=21).to(device)
    ks_t = torch.tensor(ks, dtype=torch.int32, device=device)
    ke_t = torch.tensor(ke, dtype=torch.int32, device=device)
    metadata = get_sparse_mqa_logits_metadata(ks_t, ke_t, num_kv, indices, _qk_dtype(is_fp4), sbk, True)
    torch.manual_seed(21)
    for layer in range(3):
        q_fp, q_sf, q_deq = cast_to_mx(torch.randn(rows, NUM_HEADS, HEAD_DIM, device=device), is_fp4)
        kv_fp, kv_sf, kv_deq = cast_to_mx(torch.randn(num_kv, HEAD_DIM, device=device), is_fp4)
        weights = torch.randn(rows, NUM_HEADS, device=device).to(torch.bfloat16)
        args = ((q_fp, q_sf), (kv_fp, kv_sf), weights, metadata, S, sbk, True)
        logits = fp8_fp4_sparse_mqa_logits(*args)
        ref, mask = reference_and_mask(q_deq, kv_deq, weights, indices, ks, ke, num_kv, sbk, True)
        assert_close(logits.float()[mask], ref[mask], f"{layer=}")
        again = fp8_fp4_sparse_mqa_logits(*args)
        assert torch.equal(logits[mask], again[mask]), f"{layer=}: not deterministic"


# ---------------------------------------------------------------------------
# Paged fused KV cache
# ---------------------------------------------------------------------------


def make_paged_case(context_lens_req, q_per_req, S, page_kv, is_fp4, sbk, seed=0,
                    stride_pad=0, bt_pad=0, w_pad=0, fp4_uint8=False, heads=NUM_HEADS):
    """Random page pool; request r has queries with context_len = context_lens_req[r] + i.

    stride_pad: extra 512 B units per page. bt_pad: extra block-table columns, and the
    table is a non-contiguous column slice. w_pad: extra weight columns (row stride).
    heads: real (unpadded) query heads; 4 is supported for MXFP4 only.
    """
    device = "xpu:0"
    torch.manual_seed(seed)
    elem_dim = HEAD_DIM // 2 if is_fp4 else HEAD_DIM
    ctx, req = [], []
    for r, (c, n) in enumerate(zip(context_lens_req, q_per_req)):
        ctx += [c + i for i in range(n)]
        req += [r] * n
    rows = len(ctx)
    pages_per_req = [max(1, -(-(c + n - 1) // page_kv)) for c, n in zip(context_lens_req, q_per_req)]
    num_pages = sum(pages_per_req) + 3  # a few unused pages
    max_pages = max(pages_per_req) + 1

    # Fused cache: per page page_kv*elem_dim value bytes, then page_kv int32 scales,
    # padded to a 512 B page stride; padding bytes are random.
    page_stride = (-(-page_kv * (elem_dim + 4) // 512) + stride_pad) * 512
    kv = torch.randn(num_pages, page_kv, HEAD_DIM, device=device)
    kv_fp, kv_sf, kv_deq = cast_to_mx(kv, is_fp4)
    storage = torch.randint(0, 256, (num_pages, page_stride), device=device, dtype=torch.uint8)
    storage[:, : page_kv * elem_dim] = kv_fp.view(torch.uint8).reshape(num_pages, -1)
    storage[:, page_kv * elem_dim : page_kv * (elem_dim + 4)] = kv_sf.view(torch.uint8).reshape(num_pages, -1)
    kv_cache = storage.as_strided((num_pages, page_kv, 1, elem_dim + 4), (page_stride, elem_dim + 4, elem_dim + 4, 1))

    perm = torch.randperm(num_pages).tolist()
    req_table = torch.full((len(q_per_req), max_pages + bt_pad), -1, dtype=torch.int32)
    p0 = 0
    for r, n in enumerate(pages_per_req):
        req_table[r, :n] = torch.tensor(perm[p0 : p0 + n], dtype=torch.int32)
        p0 += n
    block_table = req_table[torch.tensor(req)].to(device)
    if bt_pad:
        wide = torch.full((rows, max_pages + 2 * bt_pad), -1, dtype=torch.int32, device=device)
        wide[:, : max_pages + bt_pad] = block_table
        block_table = wide[:, : max_pages + bt_pad]
        assert not block_table.is_contiguous()

    indices = make_sparse_kv_block_indices([0] * rows, ctx, S, sbk, seed).to(device)
    q_fp, q_sf, q_deq = cast_to_mx(torch.randn(rows, heads, HEAD_DIM, device=device), is_fp4)
    if fp4_uint8:
        q_fp = q_fp.view(torch.uint8)
    q_fp, q_sf = q_fp.view(rows, 1, heads, -1), q_sf.view(rows, 1, heads)
    weights = torch.randn(rows, heads + w_pad, device=device).to(torch.bfloat16)[:, :heads]
    return dict(
        ctx=ctx, req=req, rows=rows, S=S, sbk=sbk, page_kv=page_kv, is_fp4=is_fp4,
        kv_cache=kv_cache, kv_deq=kv_deq, block_table=block_table, indices=indices,
        q=(q_fp, q_sf), q_deq=q_deq, weights=weights,
    )


def run_paged(c):
    from deepklox import fp8_fp4_paged_sparse_mqa_logits, get_paged_sparse_mqa_logits_metadata

    device = "xpu:0"
    ctx_t = torch.tensor(c["ctx"], dtype=torch.int32, device=device)
    req_t = torch.tensor(c["req"], dtype=torch.int32, device=device)
    metadata = get_paged_sparse_mqa_logits_metadata(
        ctx_t, c["block_table"], req_t, c["page_kv"], c["indices"], _qk_dtype(c["is_fp4"]), c["sbk"])
    logits = fp8_fp4_paged_sparse_mqa_logits(c["q"], c["kv_cache"], c["weights"], metadata, c["S"], c["sbk"])
    torch.xpu.synchronize()
    assert logits.shape == (c["rows"], c["S"] * c["sbk"]) and logits.dtype == torch.bfloat16
    return logits


def paged_reference_and_mask(c):
    """fp32 reference on each request's logical (context-ordered) KV, and the checked columns."""
    device = "xpu:0"
    rows, S, sbk, page_kv = c["rows"], c["S"], c["sbk"], c["page_kv"]
    ctx_t = torch.tensor(c["ctx"], device=device)
    kv_deq = c["kv_deq"].view(-1, page_kv, HEAD_DIM)
    bt = c["block_table"].long()
    tok = (c["indices"].long()[:, :, None] * sbk + torch.arange(sbk, device=device)).view(rows, -1)
    n_valid = torch.div(ctx_t + sbk - 1, sbk, rounding_mode="floor").clamp_max(S)
    col_block = torch.arange(S * sbk, device=device) // sbk
    mask = (col_block[None, :] < n_valid[:, None]) & (tok >= 0) & (tok < ctx_t[:, None])
    ref = torch.zeros(rows, S * sbk, device=device)
    for r in range(rows):
        t = tok[r].clamp(0, max(c["ctx"][r] - 1, 0))
        k = kv_deq[bt[r, t // page_kv], t % page_kv]
        ref[r] = (torch.relu(c["q_deq"][r] @ k.T) * c["weights"][r].float()[:, None]).sum(0)
    return ref, mask


def _run_paged_case(context_lens_req, q_per_req, S, page_kv, is_fp4, sbk, seed=0, **kw):
    c = make_paged_case(context_lens_req, q_per_req, S, page_kv, is_fp4, sbk, seed, **kw)
    logits = run_paged(c)
    ref, mask = paged_reference_and_mask(c)
    assert_close(logits.float()[mask], ref[mask])
    return c, logits, mask


PAGED_CASES = [
    # per-request base context lens, queries per request, S
    ([40], [1], 4),                   # partial first page, partial last block
    ([100, 7, 300], [3, 2, 4], 8),    # multi-request, partial pages
    ([0, 64, 129], [1, 2, 3], 12),    # empty context, exactly one page, page + 1
    ([1000, 3000], [5, 6], 64),       # S smaller than the context: sampled blocks
    ([5000, 2048], [4, 4], 512),
    ([20000, 16384], [4, 4], 2048),   # production candidate scoring: 2048 blocks x 8
]
if get_test_scope() == "ci":
    PAGED_CASES = PAGED_CASES[:4]


@pytest.mark.parametrize("sbk", [8, 16])
@pytest.mark.parametrize("page_kv", [64, 128])
# Native 4 heads (e.g. a 32-head indexer TP-sharded 8 ways) is MXFP4 only.
@pytest.mark.parametrize("is_fp4, heads", [(True, NUM_HEADS), (False, NUM_HEADS), (True, 4)])
@pytest.mark.parametrize("ctx_lens, q_per_req, S", PAGED_CASES)
def test_paged_sparse_mqa_logits(ctx_lens, q_per_req, S, heads, page_kv, is_fp4, sbk):
    _run_paged_case(ctx_lens, q_per_req, S, page_kv, is_fp4, sbk, seed=S + page_kv, heads=heads)


@pytest.mark.parametrize("sbk", [8, 16])
@pytest.mark.parametrize("is_fp4", [True, False])
@pytest.mark.parametrize(
    "page_kv, kw",
    [
        (16, {}),                                     # smallest page (one or two blocks)
        (32, {"stride_pad": 2}),                      # page stride with extra padding
        (64, {"bt_pad": 3}),                          # non-contiguous, wider block table
        (64, {"w_pad": 16}),                          # padded weight row stride
        (64, {"fp4_uint8": True}),                    # packed MXFP4 given as uint8
    ],
    ids=["page16", "stride_pad", "block_table_slice", "weights_pad", "uint8"],
)
def test_paged_sparse_mqa_logits_layouts(page_kv, kw, is_fp4, sbk):
    if kw.get("fp4_uint8") and not is_fp4:
        pytest.skip("uint8 input only applies to MXFP4")
    _run_paged_case([300, 45, 1000], [3, 2, 2], 32, page_kv, is_fp4, sbk, seed=page_kv + 7, **kw)


@pytest.mark.parametrize("sbk", [8, 16])
@pytest.mark.parametrize("is_fp4", [True, False])
def test_paged_matches_contiguous(is_fp4, sbk):
    """The same KV laid out as pages and contiguously gives bitwise identical logits."""
    from deepklox import fp8_fp4_sparse_mqa_logits, get_sparse_mqa_logits_metadata

    device = "xpu:0"
    c, paged, mask = _run_paged_case([500, 1300, 70], [3, 4, 2], 48, 64, is_fp4, sbk, seed=33)
    elem_dim = HEAD_DIM // 2 if is_fp4 else HEAD_DIM
    page_kv, cache = c["page_kv"], c["kv_cache"]
    page_bytes = cache.as_strided((cache.size(0), cache.stride(0)), (cache.stride(0), 1))
    # Copy each request's context out of its pages into one buffer, requests sbk-aligned.
    kv_vals, kv_sf, req_base, base = [], [], {}, 0
    for rq in sorted(set(c["req"])):
        row = c["req"].index(rq)
        n = -(-max(n for q, n in zip(c["req"], c["ctx"]) if q == rq) // sbk) * sbk
        t = torch.arange(n, device=device)
        pages, y = c["block_table"][row].long()[t // page_kv], t % page_kv
        kv_vals.append(page_bytes[pages[:, None], y[:, None] * elem_dim + torch.arange(elem_dim, device=device)])
        sf_off = page_kv * elem_dim + 4 * y[:, None] + torch.arange(4, device=device)
        kv_sf.append(page_bytes[pages[:, None], sf_off].contiguous().view(torch.int32).view(-1))
        req_base[rq] = base
        base += n
    kv_fp = torch.cat(kv_vals).view(_qk_dtype(is_fp4))
    kv_sf = torch.cat(kv_sf)
    ks = [req_base[rq] for rq in c["req"]]
    ke = [k + n for k, n in zip(ks, c["ctx"])]
    ks_t = torch.tensor(ks, dtype=torch.int32, device=device)
    ke_t = torch.tensor(ke, dtype=torch.int32, device=device)
    indices = c["indices"] + ks_t[:, None] // sbk
    metadata = get_sparse_mqa_logits_metadata(ks_t, ke_t, base, indices, _qk_dtype(is_fp4), sbk, False)
    q_fp, q_sf = c["q"]
    rows = c["rows"]
    contig = fp8_fp4_sparse_mqa_logits(
        (q_fp.view(rows, NUM_HEADS, -1), q_sf.view(rows, NUM_HEADS)), (kv_fp, kv_sf),
        c["weights"], metadata, c["S"], sbk, False)
    assert mask.any() and torch.equal(paged[mask], contig[mask])


# ---------------------------------------------------------------------------
# Argument validation
# ---------------------------------------------------------------------------


def _small_contiguous_args(is_fp4=True, sbk=16, S=8, rows=4, num_kv=256):
    from deepklox import get_sparse_mqa_logits_metadata

    device = "xpu:0"
    q_fp, q_sf, _ = cast_to_mx(torch.randn(rows, NUM_HEADS, HEAD_DIM, device=device), is_fp4)
    kv_fp, kv_sf, _ = cast_to_mx(torch.randn(num_kv, HEAD_DIM, device=device), is_fp4)
    weights = torch.randn(rows, NUM_HEADS, device=device).to(torch.bfloat16)
    ks = torch.zeros(rows, dtype=torch.int32, device=device)
    ke = torch.full((rows,), num_kv, dtype=torch.int32, device=device)
    idx = torch.arange(S, dtype=torch.int32, device=device).repeat(rows, 1)
    md = get_sparse_mqa_logits_metadata(ks, ke, num_kv, idx, _qk_dtype(is_fp4), sbk, False)
    return dict(q=(q_fp, q_sf), kv=(kv_fp, kv_sf), weights=weights, metadata=md, S=S, sbk=sbk,
                ks=ks, ke=ke, idx=idx, num_kv=num_kv)


def _call_contiguous(a):
    from deepklox import fp8_fp4_sparse_mqa_logits

    return fp8_fp4_sparse_mqa_logits(a["q"], a["kv"], a["weights"], a["metadata"], a["S"], a["sbk"], False)


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda a: a.update(sbk=32), "sparse_block_kv must be 8 or 16"),
        (lambda a: a.update(S=6), "multiple of 4"),
        (lambda a: a.update(S=12), "different num_max_sparse_blocks"),
        (lambda a: a.update(q=(a["q"][0][:, :16].contiguous(), a["q"][1][:, :16].contiguous())), "32 heads"),
        (lambda a: a.update(q=(a["q"][0], None)), "requires q scale factors"),
        (lambda a: a.update(kv=(a["kv"][0].view(torch.uint8), a["kv"][1])), "same dtype as q"),
        (lambda a: a.update(kv=(a["kv"][0], a["kv"][1][:-1])), "kv_sf must be"),
        (lambda a: a.update(weights=a["weights"].float()), "weights must be bf16"),
        (lambda a: a.update(weights=a["weights"].t().contiguous().t()), "stride\\(1\\) == 1"),
    ],
    ids=["sbk32", "S_not_mult4", "S_mismatch", "heads16", "no_q_sf", "kv_dtype", "kv_sf_len",
         "weights_fp32", "weights_col_major"],
)
def test_sparse_mqa_logits_rejects_bad_args(mutate, match):
    a = _small_contiguous_args()
    mutate(a)
    with pytest.raises(RuntimeError, match=match):
        _call_contiguous(a)


def test_sparse_mqa_logits_metadata_rejects_bad_args():
    from deepklox import get_sparse_mqa_logits_metadata

    a = _small_contiguous_args()
    with pytest.raises(RuntimeError, match="sparse_block_kv must be 8 or 16"):
        get_sparse_mqa_logits_metadata(a["ks"], a["ke"], a["num_kv"], a["idx"], torch.int8, 32, False)
    with pytest.raises(RuntimeError, match="cu_seq_len_k_start"):
        get_sparse_mqa_logits_metadata(a["ks"][:-1], a["ke"], a["num_kv"], a["idx"], torch.int8, 16, False)
    with pytest.raises(RuntimeError, match="int32"):
        get_sparse_mqa_logits_metadata(a["ks"], a["ke"], a["num_kv"], a["idx"].long(), torch.int8, 16, False)
    with pytest.raises(RuntimeError, match="qk_dtype"):
        get_sparse_mqa_logits_metadata(a["ks"], a["ke"], a["num_kv"], a["idx"], torch.bfloat16, 16, False)


def test_paged_sparse_mqa_logits_rejects_bad_args():
    from deepklox import fp8_fp4_paged_sparse_mqa_logits, get_paged_sparse_mqa_logits_metadata

    device = "xpu:0"
    c = make_paged_case([100, 200], [2, 2], 8, 64, True, 16, seed=1)
    ctx_t = torch.tensor(c["ctx"], dtype=torch.int32, device=device)
    req_t = torch.tensor(c["req"], dtype=torch.int32, device=device)
    bt, idx = c["block_table"], c["indices"]
    md = get_paged_sparse_mqa_logits_metadata(ctx_t, bt, req_t, 64, idx, torch.int8, 16)
    q_fp, q_sf = c["q"]
    cache, w = c["kv_cache"], c["weights"]

    def call(q=c["q"], cache=cache, w=w, md=md, S=8, sbk=16):
        return fp8_fp4_paged_sparse_mqa_logits(q, cache, w, md, S, sbk)

    call()  # the unmodified arguments are fine
    with pytest.raises(RuntimeError, match="next_n 1"):
        call(q=(q_fp.repeat(1, 2, 1, 1)[: c["rows"] // 2].contiguous(), q_sf))
    with pytest.raises(RuntimeError, match="q_sf must be"):
        call(q=(q_fp, q_sf.view(c["rows"], NUM_HEADS)))
    with pytest.raises(RuntimeError, match="multiple of 512"):
        # Page stride of exactly page_kv * (elem_dim + 4) bytes, not 512 B aligned.
        tight = torch.zeros(cache.size(0), 64, 1, 68, dtype=torch.uint8, device=device)
        call(cache=tight)
    with pytest.raises(RuntimeError, match="fused_kv_cache must be uint8"):
        call(cache=cache[..., :-4])
    with pytest.raises(RuntimeError, match="different num_max_sparse_blocks"):
        call(md=get_paged_sparse_mqa_logits_metadata(ctx_t, bt, req_t, 64, idx[:, :4].contiguous(), torch.int8, 16))
    with pytest.raises(RuntimeError, match="page_kv must be a positive multiple"):
        get_paged_sparse_mqa_logits_metadata(ctx_t, bt, req_t, 24, idx, torch.int8, 16)
    with pytest.raises(RuntimeError, match="block_table must be"):
        get_paged_sparse_mqa_logits_metadata(ctx_t, bt[:1], req_t, 64, idx, torch.int8, 16)
    with pytest.raises(RuntimeError, match="indices must be"):
        get_paged_sparse_mqa_logits_metadata(ctx_t, bt, req_t[:1], 64, idx, torch.int8, 16)



@pytest.mark.parametrize("md_sbk, md_unaligned, sbk, unaligned", [(16, False, 8, False), (8, False, 16, False),
                                                                   (16, False, 16, True), (16, True, 16, False)],
                         ids=["sbk16_as_8", "sbk8_as_16", "aligned_as_unaligned", "unaligned_as_aligned"])
def test_sparse_mqa_logits_mismatched_metadata_gives_nan(md_sbk, md_unaligned, sbk, unaligned):
    from deepklox import fp8_fp4_sparse_mqa_logits, get_sparse_mqa_logits_metadata

    a = _small_contiguous_args(sbk=md_sbk)
    md = get_sparse_mqa_logits_metadata(a["ks"], a["ke"], a["num_kv"], a["idx"], torch.int8, md_sbk, md_unaligned)
    logits = fp8_fp4_sparse_mqa_logits(a["q"], a["kv"], a["weights"], md, a["S"], sbk, unaligned)
    torch.xpu.synchronize()
    assert logits.isnan().all()


def test_sparse_mqa_logits_metadata_clamps_negative_ks():
    from deepklox import get_sparse_mqa_logits_metadata

    a = _small_contiguous_args()
    for unaligned in (False, True):
        md = get_sparse_mqa_logits_metadata(a["ks"] - 5, a["ke"], a["num_kv"], a["idx"], torch.int8, 16, unaligned)
        ref = get_sparse_mqa_logits_metadata(a["ks"], a["ke"], a["num_kv"], a["idx"], torch.int8, 16, unaligned)
        assert torch.equal(md, ref)


def test_sparse_mqa_logits_metadata_past_kv_gives_nan():
    """Metadata built for a longer KV than the one passed: rows starting past the KV are NaN."""
    from deepklox import get_sparse_mqa_logits_metadata

    a = _small_contiguous_args(num_kv=256)
    device = "xpu:0"
    ks = torch.tensor([0, 0, 512, 512], dtype=torch.int32, device=device)
    ke = torch.tensor([256, 256, 640, 640], dtype=torch.int32, device=device)
    a["metadata"] = get_sparse_mqa_logits_metadata(ks, ke, 1024, a["idx"], torch.int8, 16, False)
    logits = _call_contiguous(a)
    torch.xpu.synchronize()
    assert logits[:2].isfinite().all()
    assert logits[2:].isnan().all()


@pytest.mark.parametrize("bad", ["short_table", "missing_page"])
def test_paged_sparse_mqa_logits_bad_block_table_gives_nan(bad):
    """Blocks whose page is past the block table or -1 come out NaN; the other blocks are unchanged."""
    from deepklox import fp8_fp4_paged_sparse_mqa_logits, get_paged_sparse_mqa_logits_metadata

    device = "xpu:0"
    page_kv, sbk, S = 64, 16, 8
    c = make_paged_case([100, 200], [2, 2], S, page_kv, True, sbk, seed=1)
    ctx_t = torch.tensor(c["ctx"], dtype=torch.int32, device=device)
    req_t = torch.tensor(c["req"], dtype=torch.int32, device=device)
    good = run_paged(c)
    if bad == "short_table":
        bt = c["block_table"][:, :1]
    else:
        bt = c["block_table"].clone()
        bt[:, 1] = -1
    md = get_paged_sparse_mqa_logits_metadata(ctx_t, bt, req_t, page_kv, c["indices"], torch.int8, sbk)
    logits = fp8_fp4_paged_sparse_mqa_logits(c["q"], c["kv_cache"], c["weights"], md, S, sbk)
    torch.xpu.synchronize()

    ctx = torch.tensor(c["ctx"])
    n_valid = ((ctx + sbk - 1) // sbk).clamp(max=S)
    num_blocks = (ctx + sbk - 1) // sbk
    logical = torch.minimum(c["indices"].cpu().clamp(min=0), (num_blocks - 1).clamp(min=0)[:, None])
    slot = logical * sbk // page_kv
    bad_blk = slot >= 1 if bad == "short_table" else slot == 1
    valid = torch.arange(S)[None, :] < n_valid[:, None]
    got, ref = logits.float().cpu().view(c["rows"], S, sbk), good.float().cpu().view(c["rows"], S, sbk)
    assert (bad_blk & valid).any() and (~bad_blk & valid).any()
    assert got[bad_blk & valid].isnan().all()
    assert torch.equal(got[~bad_blk & valid], ref[~bad_blk & valid])
