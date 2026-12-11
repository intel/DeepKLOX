# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Sparge router, block-sparse metadata and block-sparse backends (CRI).

Router tests run on CPU through the torch reference; device tests skip when the
matching op was not built or no Xe3P device is present.

    ZE_FLAT_DEVICE_HIERARCHY=FLAT ONEAPI_DEVICE_SELECTOR=level_zero:gpu \
        pytest -q tests/test_sparge.py

DEEPKLOX_KERNEL_TEST_SCOPE=ci (set by ci/ci_env.sh) shrinks the device cases
for CI; the default full scope runs the large shapes.
"""

import math

import pytest
import torch

from deepklox import _C
from deepklox import sparge_interface as sp
from deepklox.sageattn_interface import _is_cri
from .utils import get_scope_params

FULL_SCOPE_PARAMS = {
    "pool_sim": {
        "layout": ["HND", "NHD"],
        "D": [64, 128, 256],
        "dtype": [torch.bfloat16, torch.float16],
        "S,block": [(1000, 128), (2048, 512), (77, 64)],
    },
    "hybrid": {
        "H,S,D": [(2, 1024, 128), (3, 1536 + 37, 128), (2, 2048, 256), (1, 700, 128)],
        "k_block": [64, 128, 256],
        "layout": ["HND", "NHD"],
        "keep": [0.2, 0.6],
        "nhd_vs_hnd H,S": (2, 1536),
        "api H,S": (2, 2048),
    },
    "pure": {
        "H,Sq,Skv": [(2, 1024, 1024), (3, 1536 + 37, 1536 + 37), (1, 700, 1300), (2, 2048, 640)],
        "k_block": [64, 128, 256],
        "layout": ["HND", "NHD"],
        "keep": [0.2, 0.6],
        "nhd_vs_hnd H,S": (2, 1536),
        "api H,S": (2, 2048),
    },
    "fa": {
        # B, Hq, Hkv, Sq, Sk, D
        "shapes": [
            (1, 4, 4, 1024, 1024, 128),
            (2, 8, 2, 1000, 1000, 128),
            (2, 4, 4, 777, 1200, 64),
        ],
        "dtype": [torch.bfloat16, torch.float16],
        "keep": [0.3, 1.0],
        "e2e H,S": (4, 2048),
        # GQA and a K tail, so NHD vs HND exercises both varlen paths.
        "nhd_vs_hnd B,Hq,Hkv,Sq,Sk,D": (2, 4, 2, 777, 1200, 64),
    },
}

# CI runs every case as its own process: H <= 2 and a few
# hundred tokens, still with Q/K tails and more than one Q block (BLK_Q is 512
# for D=128, 256 for D=256 / causal FA). CI builds MHA for D=128 only, which
# the dense FA comparison needs.
CI_SCOPE_PARAMS = {
    "pool_sim": {
        "D": [128],
        "dtype": [torch.bfloat16],
        "S,block": [(300, 128), (77, 64)],
    },
    "hybrid": {
        "H,S,D": [(1, 640, 128), (1, 300, 256)],
        "k_block": [64, 256],
        "layout": ["NHD"],
        "keep": [0.3],
        "nhd_vs_hnd H,S": (1, 640),
        # Six 128-wide K blocks, so topk=0.5 keeps exactly half.
        "api H,S": (1, 768),
    },
    "pure": {
        "H,Sq,Skv": [(1, 640, 640), (1, 300, 700)],
        "k_block": [256],
        "layout": ["NHD"],
        "keep": [0.3],
        "nhd_vs_hnd H,S": (1, 640),
        "api H,S": (1, 768),
    },
    "fa": {
        "shapes": [(1, 2, 1, 600, 600, 128)],
        "dtype": [torch.bfloat16],
        "keep": [0.3],
        "e2e H,S": (2, 640),
        "nhd_vs_hnd B,Hq,Hkv,Sq,Sk,D": (1, 2, 1, 600, 600, 128),
    },
}

POOL_SIM_PARAMS = get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS, "pool_sim")
HYBRID_PARAMS = get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS, "hybrid")
PURE_PARAMS = get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS, "pure")
FA_PARAMS = get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS, "fa")


def _xpu_cri() -> bool:
    return torch.xpu.is_available() and _is_cri(torch.device("xpu"))


requires_pool = pytest.mark.skipif(
    not (sp._HAS_POOL_SIM and _xpu_cri()), reason="sparge_pool_sim not built or no CRI")
requires_hybrid = pytest.mark.skipif(
    not (sp._HAS_HYBRID_SPARSE and _xpu_cri()), reason="block-sparse v3_hybrid not built or no CRI")
requires_pure = pytest.mark.skipif(
    not (sp._HAS_PURE_SPARSE and _xpu_cri()), reason="block-sparse v3_pure not built or no CRI")
requires_fa = pytest.mark.skipif(
    not (sp._HAS_FA_SPARSE and _xpu_cri()), reason="block-sparse XE3 prefill not built or no CRI")


def _cos(a, b):
    a = a.reshape(-1).double()
    b = b.reshape(-1).double()
    return float((a @ b) / (a.norm() * b.norm()).clamp_min(1e-30))


def _clustered(B, H, S, D, block, seed, device, dtype=torch.bfloat16, layout="HND"):
    """Tokens near a per-block centroid, so pooled scores are informative."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    nb = -(-S // block)
    cent = torch.randn(B, H, nb, D, generator=g) * 2.0
    x = cent.repeat_interleave(block, dim=2)[:, :, :S] + 0.3 * torch.randn(B, H, S, D, generator=g)
    x = x.to(dtype)
    if layout == "NHD":
        x = x.transpose(1, 2).contiguous()
    return x.to(device)


# ---------------------------------------------------------------------------
# Python twin of SpargeAttn's get_block_map_meansim (Gram-matrix form)
# ---------------------------------------------------------------------------
def _twin_pool_sim(x, block, mean=None):
    B, H, S, D = x.shape
    x = x.float()
    centered = x - mean.view(B, H, 1, D) if mean is not None else x
    pooled, sims = [], []
    for start in range(0, S, block):
        pooled.append(x[:, :, start:start + block].mean(2))
        blk = centered[:, :, start:start + block]
        unit = blk / blk.norm(dim=-1, keepdim=True)
        sims.append((unit @ unit.transpose(-1, -2)).mean((-1, -2)))
    return torch.stack(pooled, 2), torch.stack(sims, 2)


def _twin_lut_to_metadata(lut, valid_block_num):
    """Inverse of SpargeAttn's delta LUT (``block_map_lut_triton``) -> metadata.

    Interop only, so it lives with the tests rather than in the public API.
    """
    index = lut.to(torch.int32).cumsum(-1, dtype=torch.int32)
    return index.contiguous(), valid_block_num.to(torch.int32).contiguous()


def _twin_block_map(q, k, q_block, k_block, topk, simthreshd1, is_causal, smooth_k):
    B, H, Sq, D = q.shape
    Sk = k.shape[2]
    km = k.float().mean(2) if smooth_k else None
    pq, sq = _twin_pool_sim(q, q_block)
    pk, sk = _twin_pool_sim(k, k_block, km)
    nq, nk = pq.shape[2], pk.shape[2]
    q_force = ~(sq > simthreshd1)
    k_force = ~(sk > simthreshd1)
    score = pq @ pk.transpose(-1, -2) * D ** -0.5
    score[k_force[:, :, None, :].expand_as(score)] = -math.inf
    causal = None
    if is_causal:
        causal = torch.zeros(nq, nk, dtype=torch.bool)
        for i in range(nq):
            last = min((i + 1) * q_block, Sq) - 1 + Sk - Sq
            for j in range(nk):
                causal[i, j] = j * k_block <= last
        score = score.masked_fill(~causal, -math.inf)
    prob = score.softmax(-1).nan_to_num(0.0)
    order = prob.sort(-1, descending=True).indices
    num = max(1, min(nk, int(topk * nk)))
    bm = torch.zeros(B, H, nq, nk, dtype=torch.bool)
    for b in range(B):
        for h in range(H):
            for i in range(nq):
                bm[b, h, i, order[b, h, i, :num]] = True
    bm |= k_force[:, :, None, :]
    bm |= q_force[..., None]
    if causal is not None:
        bm &= causal
        bm[..., 0] = True
    return bm


# ---------------------------------------------------------------------------
# Router (CPU, torch reference path)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("S,block", [(256, 64), (300, 128), (77, 64)])
def test_pool_sim_reference_matches_gram(S, block):
    x = torch.randn(2, 3, S, 64).to(torch.bfloat16)
    mean = torch.randn(2, 3, 64)
    pooled, sim = sp._pool_sim_reference(x, "HND", block, mean)
    tp, ts = _twin_pool_sim(x, block, mean)
    torch.testing.assert_close(pooled, tp, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(sim, ts, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("simthreshd1", [-0.1, 0.6])
@pytest.mark.parametrize("Sq,Sk", [(1024, 1024), (700, 1300)])
def test_route_matches_twin(is_causal, simthreshd1, Sq, Sk):
    q = _clustered(1, 2, Sq, 64, 64, 1, "cpu")
    k = _clustered(1, 2, Sk, 64, 64, 2, "cpu")
    index, count, bm = sp.sparge_route(
        q, k, q_block=256, k_block=128, topk=0.4, simthreshd1=simthreshd1,
        is_causal=is_causal, return_block_map=True)
    twin = _twin_block_map(q, k, 256, 128, 0.4, simthreshd1, is_causal, True)
    assert torch.equal(bm, twin)
    ri, rc = sp.block_map_to_metadata(twin)
    assert torch.equal(index, ri) and torch.equal(count, rc)
    sp.validate_metadata(index, count, tuple(count.shape), bm.shape[-1])


def test_route_cdf_and_per_head_topk():
    q = _clustered(1, 4, 1024, 64, 64, 3, "cpu")
    k = _clustered(1, 4, 1024, 64, 64, 4, "cpu")
    _, count = sp.sparge_route(q, k, q_block=256, k_block=64, topk=torch.tensor([0.1, 0.2, 0.5, 1.0]))
    assert count[0, :, 0].tolist() == [1, 3, 8, 16]
    _, c_lo = sp.sparge_route(q, k, q_block=256, k_block=64, topk=None, cdfthreshd=0.5)
    _, c_hi = sp.sparge_route(q, k, q_block=256, k_block=64, topk=None, cdfthreshd=0.99)
    assert (c_lo <= c_hi).all() and (c_lo >= 1).all()
    with pytest.raises(ValueError):
        sp.sparge_route(q, k, q_block=256, k_block=64, topk=0.5, cdfthreshd=0.9)


@pytest.mark.parametrize("thr,expected", [(0.8, 2), (0.6, 1), (0.9, 2), (1.0, 3), (0.1, 1)])
def test_cdf_threshold_keeps_the_block_that_reaches_it(thr, expected):
    """``num`` is a block count, not an insertion index.

    ``searchsorted`` returns a zero-based index, so a kept count of
    ``index + 1`` is needed to include the block that reaches the threshold.
    With ``prob = [0.6, 0.3, 0.1]`` the CDF is ``[0.6, 0.9, 1.0]``: ``thr=0.8``
    must keep two blocks (0.9 of the mass), not the single 0.6 block.
    """
    prob = torch.tensor([[[[0.6, 0.3, 0.1]]]])  # [B, H, nq, nk]
    cdf = prob.cumsum(-1).contiguous()
    num = sp._cdf_block_count(cdf, prob.new_full((1, 1, 1, 1), thr))
    assert num.item() == expected
    assert float(prob[..., :num].sum()) >= min(thr, 1.0) - 1e-6


def test_route_cdf_mass_is_at_least_the_threshold():
    """End to end: the kept mass reaches ``cdfthreshd`` with no redundant block."""
    q = _clustered(1, 2, 1024, 64, 64, 5, "cpu")
    k = _clustered(1, 2, 1024, 64, 64, 6, "cpu")
    index, count, bm = sp.sparge_route(q, k, q_block=256, k_block=64, topk=None,
                                       cdfthreshd=0.8, return_block_map=True)
    nk = bm.shape[-1]
    # Rebuild the probability the router ranks, then replay the selection.
    pq, _ = sp._pool_sim(q, "HND", 256, with_sim=False)
    pk, _ = sp._pool_sim(k, "HND", 64, with_sim=False)
    pk = pk - sp._sequence_mean(pk, 1024, 64).unsqueeze(2)
    prob = torch.softmax((pq @ pk.transpose(-1, -2)) * 64 ** -0.5, -1)
    sorted_prob = prob.sort(-1, descending=True).values
    cdf = sorted_prob.cumsum(-1)
    assert torch.equal(count, sp._cdf_block_count(cdf, cdf.new_full((1, 2, 1, 1), 0.8))
                       .squeeze(-1).clamp(1, nk).to(torch.int32))
    kept = (prob * bm).sum(-1)
    assert (kept >= 0.8 - 1e-5).all(), kept.min().item()
    # Dropping the smallest kept block must fall short, else it was redundant.
    drop_last = kept - sorted_prob.gather(-1, (count.long() - 1).unsqueeze(-1)).squeeze(-1)
    assert (drop_last < 0.8 + 1e-5).all(), drop_last.max().item()


@pytest.mark.parametrize("rows,count,kept,attendable", [
    # Sq > Sk: the leading blocks have no key at all and only carry the forced
    # block-0 placeholder, which must not count as an attended block. Two heads.
    ([0, 0, 0, 1], [1, 1, 1, 1], 2.0, 2),
    # Fully attendable rows keep their real count: 12 of 14 blocks per head.
    ([2, 4, 4, 4], [2, 2, 4, 4], 24.0, 28),
])
def test_causal_attended_drops_empty_row_placeholders(rows, count, kept, attendable):
    c = torch.tensor(count, dtype=torch.int32).view(1, 1, -1).expand(1, 2, -1).contiguous()
    kept_got, attendable_got = sp._causal_attended(c, torch.tensor(rows))
    assert (kept_got, attendable_got) == (kept, attendable)
    assert 0.0 <= 1.0 - kept_got / attendable_got <= 1.0


@pytest.mark.parametrize("layout", ["HND", "NHD"])
def test_mask_tail_rows_are_validated_before_padding(monkeypatch, layout):
    q = torch.zeros(1, 2, 600, 128)
    k = v = torch.zeros(1, 1, 600, 128)
    if layout == "NHD":
        q, k, v = (tensor.transpose(1, 2) for tensor in (q, k, v))
    monkeypatch.setattr(sp, "block_shape", lambda *args: (512, 64))

    def capture_metadata(q, k, v, index, count, *args):
        return index, count

    monkeypatch.setattr(sp, "_run_fa", capture_metadata)
    mask = torch.zeros(1, 2, 5, 5, dtype=torch.bool)
    mask[..., :4, 0] = True
    mask[..., 3, 2] = True
    mask[..., 4, 4] = True
    index, count = sp.block_sparse_attn(
        q, k, v, block_mask=mask, mask_q_block=128, backend="fa", tensor_layout=layout)
    assert count.tolist() == [[[2, 1], [2, 1]]]
    assert index[0, 0, 0, :2].tolist() == [0, 2]
    assert index[0, 0, 1, 0].item() == 4
    for rows in (4, 6, 8):
        with pytest.raises(ValueError, match="exactly.*5 query rows"):
            sp.block_sparse_attn(
                q, k, v, block_mask=torch.ones(1, 2, rows, 5, dtype=torch.bool),
                mask_q_block=128, backend="fa", tensor_layout=layout)
    for block in (0, -128):
        with pytest.raises(ValueError, match="positive divisor"):
            sp.block_sparse_attn(
                q, k, v, block_mask=mask, mask_q_block=block,
                backend="fa", tensor_layout=layout)


@pytest.mark.parametrize("k_shape,v_shape", [
    ((2, 2, 600, 128), (2, 2, 600, 128)),
    ((1, 2, 600, 128), (2, 2, 600, 128)),
    ((1, 2, 600, 128), (1, 2, 599, 128)),
    ((1, 2, 600, 64), (1, 2, 600, 64)),
    ((1, 2, 600, 128), (1, 1, 600, 128)),
    ((1, 3, 600, 128), (1, 3, 600, 128)),
])
def test_qkv_shape_validation_precedes_dispatch(monkeypatch, k_shape, v_shape):
    def unexpected_geometry(*args):
        pytest.fail("invalid Q/K/V shapes must be rejected before backend dispatch")

    monkeypatch.setattr(sp, "block_shape", unexpected_geometry)
    with pytest.raises(ValueError):
        sp.block_sparse_attn(
            torch.zeros(1, 4, 600, 128), torch.zeros(k_shape), torch.zeros(v_shape),
            backend="fa", validate=False)


@pytest.mark.parametrize("scale", [0.0, -1.0, float("nan"), float("inf"), -float("inf")])
def test_fa_rejects_invalid_scale_before_routing(monkeypatch, scale):
    monkeypatch.setattr(sp, "block_shape", lambda *args: (512, 64))

    def unexpected_route(*args, **kwargs):
        pytest.fail("invalid scale must be rejected before routing")

    monkeypatch.setattr(sp, "sparge_route", unexpected_route)
    q = torch.zeros(1, 2, 600, 128)
    with pytest.raises(ValueError, match="positive finite sm_scale"):
        sp.sparge_attn(q, q, q, backend="fa", sm_scale=scale)


def test_metadata_converters_roundtrip():
    bm = torch.rand(2, 3, 5, 9) < 0.4
    bm[..., 0] = True
    index, count = sp.block_map_to_metadata(bm)
    rebuilt = torch.zeros_like(bm)
    for b, h, i in torch.cartesian_prod(torch.arange(2), torch.arange(3), torch.arange(5)).tolist():
        rebuilt[b, h, i, index[b, h, i, :count[b, h, i]].long()] = True
    assert torch.equal(rebuilt, bm)
    lut = index.clone()
    lut[..., 1:] = index[..., 1:] - index[..., :-1]
    li, lc = _twin_lut_to_metadata(lut, count)
    active = torch.arange(9).view(1, 1, 1, -1) < count.unsqueeze(-1)
    assert torch.equal(li[active], index[active]) and torch.equal(lc, count)


@pytest.mark.parametrize("bad", ["zero_count", "descending", "out_of_range"])
def test_validate_metadata_rejects(bad):
    index = torch.arange(4, dtype=torch.int32).view(1, 1, 1, 4).repeat(1, 2, 3, 1)
    count = torch.full((1, 2, 3), 4, dtype=torch.int32)
    if bad == "zero_count":
        count[0, 1, 2] = 0
    elif bad == "descending":
        index[0, 0, 1, 2] = 0
    else:
        index[0, 1, 0, 3] = 4
    with pytest.raises(ValueError):
        sp.validate_metadata(index, count, (1, 2, 3), 4)


# ---------------------------------------------------------------------------
# Device router kernel
# ---------------------------------------------------------------------------
@requires_pool
@pytest.mark.parametrize("layout", POOL_SIM_PARAMS["layout"])
@pytest.mark.parametrize("D", POOL_SIM_PARAMS["D"])
@pytest.mark.parametrize("dtype", POOL_SIM_PARAMS["dtype"])
@pytest.mark.parametrize("S,block", POOL_SIM_PARAMS["S,block"])
def test_pool_sim_kernel_matches_reference(layout, D, dtype, S, block):
    x = _clustered(2, 3, S, D, 64, 5, "xpu", dtype, layout)
    seq_dim = 1 if layout == "NHD" else 2
    mean = x.mean(dim=seq_dim, dtype=torch.float32)
    empty = torch.empty(0, dtype=torch.float32, device="xpu")
    for m in (None, mean):
        pooled, sim = _C.sparge_pool_sim(x, layout == "NHD", block, empty if m is None else m)
        rp, rs = sp._pool_sim_reference(x, layout, block, m)
        torch.testing.assert_close(pooled, rp, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(sim, rs, rtol=1e-3, atol=1e-4)


# ---------------------------------------------------------------------------
# Block-sparse oracle
# ---------------------------------------------------------------------------
def _masked_reference(q, k, v, bm, blk_q, k_block, is_causal, scale):
    """fp32 attention over the token mask a block map implies (HND, GQA ok)."""
    B, H, Sq, D = q.shape
    Hk, Sk = k.shape[1], k.shape[2]
    k = k.float().repeat_interleave(H // Hk, 1)
    v = v.float().repeat_interleave(H // Hk, 1)
    tok = bm.repeat_interleave(blk_q, 2)[:, :, :Sq].repeat_interleave(k_block, 3)[..., :Sk]
    s = q.float() @ k.transpose(-1, -2) * scale
    s = s.masked_fill(~tok, -math.inf)
    if is_causal:
        rows = torch.arange(Sq, device=q.device).view(-1, 1)
        cols = torch.arange(Sk, device=q.device).view(1, -1)
        s = s.masked_fill(cols > rows + Sk - Sq, -math.inf)
    return torch.softmax(s, -1) @ v


def _random_block_map(B, H, nq, nk, keep, seed, device, force_first=False):
    g = torch.Generator(device="cpu").manual_seed(seed)
    bm = torch.rand(B, H, nq, nk, generator=g) < keep
    empty = ~bm.any(-1)
    bm[..., 0] |= empty
    if force_first:
        bm[..., 0] = True
    return bm.to(device)


def _full_metadata(B, H, nq, nk, device):
    index = torch.arange(nk, dtype=torch.int32, device=device).view(1, 1, 1, nk).repeat(B, H, nq, 1)
    count = torch.full((B, H, nq), nk, dtype=torch.int32, device=device)
    return index.contiguous(), count


# ---------------------------------------------------------------------------
# sage_v3_hybrid backend
# ---------------------------------------------------------------------------
@requires_hybrid
@pytest.mark.parametrize("H,S,D", HYBRID_PARAMS["H,S,D"])
@pytest.mark.parametrize("k_block", HYBRID_PARAMS["k_block"])
@pytest.mark.parametrize("layout", HYBRID_PARAMS["layout"])
def test_hybrid_all_selected_is_bitwise_dense(H, S, D, k_block, layout):
    from deepklox import sageattn_v3_hybrid

    q, k, v = (_clustered(1, H, S, D, 64, s, "xpu", layout=layout) for s in (10, 11, 12))
    blk_q, _ = sp.block_shape("sage_v3_hybrid", D)
    nq, nk = -(-S // blk_q), -(-S // k_block)
    index, count = _full_metadata(1, H, nq, nk, "xpu")
    dense, dense_lse = sageattn_v3_hybrid(q, k, v, tensor_layout=layout, return_lse=True, sparsity=0.0)
    out, lse = sp.block_sparse_attn(q, k, v, index, count, k_block_size=k_block,
                                    tensor_layout=layout, return_lse=True)
    assert torch.equal(out, dense)
    assert torch.equal(lse, dense_lse)


@requires_hybrid
@pytest.mark.parametrize("H,S,D", HYBRID_PARAMS["H,S,D"])
@pytest.mark.parametrize("keep", HYBRID_PARAMS["keep"])
def test_hybrid_sparse_matches_masked_oracle(H, S, D, keep):
    from deepklox import sageattn_v3_hybrid

    k_block = 128
    q, k, v = (_clustered(1, H, S, D, 64, s, "xpu") for s in (20, 21, 22))
    blk_q, _ = sp.block_shape("sage_v3_hybrid", D)
    nq, nk = -(-S // blk_q), -(-S // k_block)
    bm = _random_block_map(1, H, nq, nk, keep, 7, "xpu")
    out = sp.block_sparse_attn(q, k, v, block_mask=bm, k_block_size=k_block)
    ref = _masked_reference(q, k, v, bm, blk_q, k_block, False, D ** -0.5)
    # Gate relative to the dense kernel's own MXFP4/MXFP8 error vs fp32; the
    # quantization error varies by ~0.01 cosine with the selected block set.
    full = torch.ones_like(bm)
    dense_cos = _cos(sageattn_v3_hybrid(q, k, v, sparsity=0.0),
                     _masked_reference(q, k, v, full, blk_q, k_block, False, D ** -0.5))
    assert _cos(out, ref) >= dense_cos - 0.02


@requires_hybrid
def test_hybrid_nhd_equals_hnd_sparse():
    H, S = HYBRID_PARAMS["nhd_vs_hnd H,S"]
    D = 128
    q, k, v = (_clustered(1, H, S, D, 64, s, "xpu") for s in (30, 31, 32))
    index, count = sp.sparge_route(q, k, q_block=512, k_block=128, topk=0.3)
    hnd = sp.block_sparse_attn(q, k, v, index, count)
    nhd = sp.block_sparse_attn(*(t.transpose(1, 2).contiguous() for t in (q, k, v)),
                               index, count, tensor_layout="NHD")
    assert torch.equal(nhd.transpose(1, 2), hnd)


@requires_hybrid
def test_hybrid_sparsity_api_and_rejections():
    from deepklox import sageattn_v3_hybrid

    H, S = HYBRID_PARAMS["api H,S"]
    q, k, v = (_clustered(1, H, S, 128, 64, s, "xpu") for s in (40, 41, 42))
    out = sageattn_v3_hybrid(q, k, v, sparsity=0.5)
    ref, sparsity = sp.sparge_attn(q, k, v, topk=0.5, smooth_k=False, return_sparsity=True)
    assert torch.equal(out, ref)
    assert abs(sparsity - 0.5) < 1e-6
    for bad in (-0.1, 1.0):
        with pytest.raises(ValueError):
            sageattn_v3_hybrid(q, k, v, sparsity=bad)
    blk_q, _ = sp.block_shape("sage_v3_hybrid", 128)
    index, count = _full_metadata(1, H, -(-S // blk_q), -(-S // 128), "xpu")
    count[0, 0, 0] = 0
    with pytest.raises(ValueError):
        sp.block_sparse_attn(q, k, v, index, count)
    with pytest.raises(ValueError):
        sp.sparge_attn(q, k, v, k_block_size=192)


# ---------------------------------------------------------------------------
# sage_v3_pure backend
# ---------------------------------------------------------------------------
@requires_pure
@pytest.mark.parametrize("H,Sq,Skv", PURE_PARAMS["H,Sq,Skv"])
@pytest.mark.parametrize("k_block", PURE_PARAMS["k_block"])
@pytest.mark.parametrize("layout", PURE_PARAMS["layout"])
def test_pure_all_selected_is_bitwise_dense(H, Sq, Skv, k_block, layout):
    from deepklox import sageattn_v3

    q = _clustered(1, H, Sq, 128, 64, 10, "xpu", layout=layout)
    k, v = (_clustered(1, H, Skv, 128, 64, s, "xpu", layout=layout) for s in (11, 12))
    blk_q, _ = sp.block_shape("sage_v3_pure", 128)
    index, count = _full_metadata(1, H, -(-Sq // blk_q), -(-Skv // k_block), "xpu")
    kw = dict(k_block_size=k_block, tensor_layout=layout, backend="sage_v3_pure")
    # With and without the LSE store: the two select different Q-scale variants.
    dense, dense_lse = sageattn_v3(q, k, v, tensor_layout=layout, return_lse=True, sparsity=0.0)
    out, lse = sp.block_sparse_attn(q, k, v, index, count, return_lse=True, **kw)
    assert torch.equal(out, dense)
    assert torch.equal(lse, dense_lse)
    dense = sageattn_v3(q, k, v, tensor_layout=layout, sparsity=0.0)
    assert torch.equal(sp.block_sparse_attn(q, k, v, index, count, **kw), dense)


@requires_pure
@pytest.mark.parametrize("H,Sq,Skv", PURE_PARAMS["H,Sq,Skv"])
@pytest.mark.parametrize("keep", PURE_PARAMS["keep"])
def test_pure_sparse_matches_masked_oracle(H, Sq, Skv, keep):
    from deepklox import sageattn_v3

    k_block = 128
    q = _clustered(1, H, Sq, 128, 64, 20, "xpu")
    k, v = (_clustered(1, H, Skv, 128, 64, s, "xpu") for s in (21, 22))
    blk_q, _ = sp.block_shape("sage_v3_pure", 128)
    nq, nk = -(-Sq // blk_q), -(-Skv // k_block)
    bm = _random_block_map(1, H, nq, nk, keep, 7, "xpu")
    out = sp.block_sparse_attn(q, k, v, block_mask=bm, k_block_size=k_block, backend="sage_v3_pure")
    ref = _masked_reference(q, k, v, bm, blk_q, k_block, False, 128 ** -0.5)
    # Gate relative to the dense kernel's own MXFP4 error vs fp32.
    dense_cos = _cos(sageattn_v3(q, k, v, sparsity=0.0),
                     _masked_reference(q, k, v, torch.ones_like(bm), blk_q, k_block, False, 128 ** -0.5))
    assert _cos(out, ref) >= dense_cos - 0.02


@requires_pure
def test_pure_nhd_equals_hnd_sparse():
    H, S = PURE_PARAMS["nhd_vs_hnd H,S"]
    q, k, v = (_clustered(1, H, S, 128, 64, s, "xpu") for s in (30, 31, 32))
    blk_q, _ = sp.block_shape("sage_v3_pure", 128)
    index, count = sp.sparge_route(q, k, q_block=blk_q, k_block=128, topk=0.3)
    hnd = sp.block_sparse_attn(q, k, v, index, count, backend="sage_v3_pure")
    nhd = sp.block_sparse_attn(*(t.transpose(1, 2).contiguous() for t in (q, k, v)),
                               index, count, tensor_layout="NHD", backend="sage_v3_pure")
    assert torch.equal(nhd.transpose(1, 2), hnd)


@requires_pure
def test_pure_sparsity_api_and_rejections():
    from deepklox import sageattn_v3

    H, S = PURE_PARAMS["api H,S"]
    q, k, v = (_clustered(1, H, S, 128, 64, s, "xpu") for s in (40, 41, 42))
    out = sageattn_v3(q, k, v, sparsity=0.5)
    ref, sparsity = sp.sparge_attn(q, k, v, topk=0.5, smooth_k=False, backend="sage_v3_pure",
                                   return_sparsity=True)
    assert torch.equal(out, ref)
    assert abs(sparsity - 0.5) < 1e-6
    for bad in (-0.1, 1.0):
        with pytest.raises(ValueError):
            sageattn_v3(q, k, v, sparsity=bad)
    with pytest.raises(ValueError):
        sp.sparge_attn(q, k, v, backend="sage_v3_pure", is_causal=True)
    with pytest.raises(ValueError):
        sp.sparge_attn(q, k, v, backend="sage_v3_pure", k_block_size=192)
    # The pure sparse backend has no Q/K rotation, so the dense entry point must
    # reject the combination instead of silently dropping hmt.
    with pytest.raises(ValueError, match="hmt"):
        sageattn_v3(q, k, v, sparsity=0.5, hmt=True)
    # Same for bf16_scores: the block-sparse path does not implement BF16
    # scores at all, so both the dense entry point and the C++ binding refuse
    # the combination rather than honouring half of it.
    with pytest.raises(ValueError, match="bf16_scores"):
        sageattn_v3(q, k, v, sparsity=0.5, bf16_scores=True)
    # The C++ boundary has its own guard, because the binding is callable
    # directly -- the Python check is not the only way in. `pure_prep` honours
    # BF16S (it prepacks V for the dense BF16-score PV fragment order) while the
    # sparse mainloop has no such kernel and reads V in the FP32 order, so an
    # unguarded call returns scrambled output rather than failing.
    from deepklox import _C

    o = torch.empty_like(q)
    empty = torch.empty(0, dtype=torch.float32, device=q.device)
    nk = S // sp.DEFAULT_K_BLOCK_SIZE
    nq = -(-S // sp.block_shape("sage_v3_pure", q.shape[-1], False)[0])
    index = torch.arange(nk, dtype=torch.int32, device=q.device).repeat(1, H, nq, 1).contiguous()
    count = torch.full((1, H, nq), nk, dtype=torch.int32, device=q.device)
    with pytest.raises(RuntimeError, match="does not implement BF16 scores"):
        _C.sageattn_v3_block_sparse(q, k, v, o, False, empty, index, count,
                                    sp.DEFAULT_K_BLOCK_SIZE, True)
    # bf16_scores=False is still accepted at the same boundary.
    _C.sageattn_v3_block_sparse(q, k, v, o, False, empty, index, count,
                                sp.DEFAULT_K_BLOCK_SIZE, False)
    torch.xpu.synchronize()
    # The combinations that do work must keep working.
    assert torch.equal(sageattn_v3(q, k, v, sparsity=0.5, bf16_scores=False), out)
    assert sageattn_v3(q, k, v, bf16_scores=True).shape == q.shape


# ---------------------------------------------------------------------------
# fa backend
# ---------------------------------------------------------------------------
def _fa_sdpa_reference(q, k, v):
    repeats = q.shape[1] // k.shape[1]
    return torch.nn.functional.scaled_dot_product_attention(
        q.float(), k.float().repeat_interleave(repeats, dim=1),
        v.float().repeat_interleave(repeats, dim=1))


@requires_fa
@pytest.mark.parametrize("B,Hq,Hkv,Sq,Sk,D", FA_PARAMS["shapes"])
@pytest.mark.parametrize("dtype", FA_PARAMS["dtype"])
def test_fa_all_selected_matches_sdpa(B, Hq, Hkv, Sq, Sk, D, dtype):
    q = _clustered(B, Hq, Sq, D, 64, 50, "xpu", dtype)
    k = _clustered(B, Hkv, Sk, D, 64, 51, "xpu", dtype)
    v = _clustered(B, Hkv, Sk, D, 64, 52, "xpu", dtype)
    blk_q, _ = sp.block_shape("fa", D)
    nq, nk = -(-Sq // blk_q), -(-Sk // 128)
    index, count = _full_metadata(B, Hq, nq, nk, "xpu")
    out = sp.block_sparse_attn(q, k, v, index, count, backend="fa")
    torch.testing.assert_close(out.float(), _fa_sdpa_reference(q, k, v),
                               rtol=2e-2, atol=2e-2)


@requires_fa
@pytest.mark.parametrize("B,Hq,Hkv,Sq,Sk,D", FA_PARAMS["shapes"])
@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("keep", FA_PARAMS["keep"])
def test_fa_sparse_matches_masked_oracle(B, Hq, Hkv, Sq, Sk, D, is_causal, keep):
    if is_causal and Sq > Sk:
        pytest.skip("rows without keys")
    q = _clustered(B, Hq, Sq, D, 64, 60, "xpu")
    k = _clustered(B, Hkv, Sk, D, 64, 61, "xpu")
    v = _clustered(B, Hkv, Sk, D, 64, 62, "xpu")
    k_block = 128
    blk_q, _ = sp.block_shape("fa", D, is_causal)
    nq, nk = -(-Sq // blk_q), -(-Sk // k_block)
    bm = _random_block_map(B, Hq, nq, nk, keep, 8, "xpu", force_first=is_causal)
    if is_causal:
        bm &= sp._causal_block_mask(nq, nk, blk_q, k_block, Sq, Sk, "xpu")
    out = sp.block_sparse_attn(q, k, v, block_mask=bm, k_block_size=k_block,
                               backend="fa", is_causal=is_causal)
    ref = _masked_reference(q, k, v, bm, blk_q, k_block, is_causal, D ** -0.5)
    torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)


@requires_fa
def test_fa_sparge_attn_end_to_end():
    H, S = FA_PARAMS["e2e H,S"]
    q, k, v = (_clustered(1, H, S, 128, 64, s, "xpu") for s in (70, 71, 72))
    out, sparsity = sp.sparge_attn(q, k, v, topk=0.25, backend="fa", is_causal=True,
                                   return_sparsity=True)
    assert out.shape == q.shape and torch.isfinite(out).all()
    assert 0.0 < sparsity < 1.0


@requires_fa
@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("topk", [1.0, 0.3])
def test_fa_nhd_equals_hnd(is_causal, topk):
    """``_to_varlen`` and the output-layout reconstruction must agree on both
    layouts, for the all-selected and the sparse metadata."""
    B, Hq, Hkv, Sq, Sk, D = FA_PARAMS["nhd_vs_hnd B,Hq,Hkv,Sq,Sk,D"]
    if is_causal and Sq > Sk:
        pytest.skip("rows without keys")
    q = _clustered(B, Hq, Sq, D, 64, 80, "xpu")
    k, v = (_clustered(B, Hkv, Sk, D, 64, s, "xpu") for s in (81, 82))
    blk_q, _ = sp.block_shape("fa", D, is_causal)
    index, count = sp.sparge_route(q, k, q_block=blk_q, k_block=128, topk=topk,
                                   is_causal=is_causal)
    hnd = sp.block_sparse_attn(q, k, v, index, count, backend="fa", is_causal=is_causal)
    nhd = sp.block_sparse_attn(*(t.transpose(1, 2).contiguous() for t in (q, k, v)),
                               index, count, tensor_layout="NHD", backend="fa",
                               is_causal=is_causal)
    assert torch.equal(nhd.transpose(1, 2), hnd)


@requires_fa
def test_fa_rejects_bad_qkv_scale_and_mask_rows():
    D, blk_k, S = 128, 128, 512
    q = _clustered(1, 4, S, D, 64, 90, "xpu")
    k = _clustered(1, 2, S, D, 64, 91, "xpu")  # GQA: Hq=4, Hkv=2
    v = _clustered(1, 2, S, D, 64, 92, "xpu")
    blk_q, _ = sp.block_shape("fa", D)
    nq, nk = -(-S // blk_q), -(-S // blk_k)
    index, count = _full_metadata(1, 4, nq, nk, "xpu")
    with pytest.raises(ValueError):  # K/V batch differs from Q
        sp.block_sparse_attn(q, k.repeat(2, 1, 1, 1), v.repeat(2, 1, 1, 1), index, count, backend="fa")
    with pytest.raises(ValueError):  # K/V sequence lengths differ
        sp.block_sparse_attn(q, k, v[:, :, :S - blk_k], index, count, backend="fa")
    with pytest.raises(ValueError):  # head_dim differs
        sp.block_sparse_attn(q, k[..., :D // 2], v[..., :D // 2], index, count, backend="fa")
    with pytest.raises(ValueError):  # Hq is not a multiple of Hkv
        sp.block_sparse_attn(q, k.repeat_interleave(3, 1), v.repeat_interleave(3, 1),
                             index, count, backend="fa")
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            sp.block_sparse_attn(q, k, v, index, count, backend="fa", sm_scale=bad)
    full = torch.ones(1, 4, nq, nk, dtype=torch.bool, device="xpu")
    with pytest.raises(ValueError):  # a short mask would pad the tail query tile
        sp.block_sparse_attn(q, k, v, block_mask=full[:, :, :1], backend="fa", mask_q_block=256)
    with pytest.raises(ValueError):  # mask_q_block must be a positive divisor
        sp.block_sparse_attn(q, k, v, block_mask=full, backend="fa", mask_q_block=0)


@requires_fa
def test_fa_causal_rows_without_keys_are_zero_and_neg_inf_lse():
    """``Sq > Sk``: the leading ``Sq - Sk`` causal rows see no key at all.

    Those query rows must come back as an exact zero output with a ``-inf``
    LSE, not as whatever ``torch.empty`` held: the kernel has to reach its
    epilogue for them instead of skipping the subgroup.
    """
    B, Hq, Hkv, Sq, Sk, D = FA_PARAMS["nhd_vs_hnd B,Hq,Hkv,Sq,Sk,D"]
    Sq, Sk = Sk + 512, Sk  # Sq > Sk by more than one BLK_Q block
    q = _clustered(B, Hq, Sq, D, 64, 100, "xpu")
    k = _clustered(B, Hkv, Sk, D, 64, 101, "xpu")
    v = _clustered(B, Hkv, Sk, D, 64, 102, "xpu")
    blk_q, blk_k = sp.block_shape("fa", D, True)
    nq, nk = -(-Sq // blk_q), -(-Sk // blk_k)
    bm = sp._causal_block_mask(nq, nk, blk_q, blk_k, Sq, Sk, "xpu").expand(B, Hq, nq, nk).clone()
    # The metadata contract needs count >= 1, so keep the block-0 placeholder the
    # router also keeps; the kernel's own causal mask still blocks every key.
    bm[..., 0] = True
    out, lse = sp.block_sparse_attn(q, k, v, block_mask=bm, k_block_size=blk_k,
                                    backend="fa", is_causal=True, return_lse=True)
    seen = min(Sq - Sk, Sq)
    assert seen > 0
    assert torch.equal(out[:, :, :seen], torch.zeros_like(out[:, :, :seen]))
    assert torch.isinf(lse[:, :, :seen]).all() and (lse[:, :, :seen] < 0).all()
    # Every other row has a key, so it must be finite.
    assert torch.isfinite(lse[:, :, seen:]).all()


@requires_fa
@pytest.mark.parametrize("layout", ["HND", "NHD"])
def test_fa_lse_matches_reference_per_row(layout):
    """Every LSE row must be the log-sum-exp of ITS own scores.

    A store that writes the wrong row (or only lane 0's row per subgroup) shows
    up here as a mixture of stale and swapped values.
    """
    B, Hq, Hkv, Sq, Sk, D = FA_PARAMS["nhd_vs_hnd B,Hq,Hkv,Sq,Sk,D"]
    q = _clustered(B, Hq, Sq, D, 64, 120, "xpu")
    k = _clustered(B, Hkv, Sk, D, 64, 121, "xpu")
    v = _clustered(B, Hkv, Sk, D, 64, 122, "xpu")
    blk_q, blk_k = sp.block_shape("fa", D)
    bm = torch.ones(B, Hq, -(-Sq // blk_q), -(-Sk // blk_k), dtype=torch.bool, device="xpu")
    if layout == "NHD":
        q, k, v = (t.transpose(1, 2).contiguous() for t in (q, k, v))
    out, lse = sp.block_sparse_attn(q, k, v, block_mask=bm, k_block_size=blk_k,
                                    tensor_layout=layout, backend="fa", return_lse=True)
    if layout == "NHD":
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    ref = torch.logsumexp(q.float() @ k.float().repeat_interleave(Hq // Hkv, 1)
                          .transpose(-1, -2) * D ** -0.5, -1)
    assert lse.shape == ref.shape
    torch.testing.assert_close(lse, ref, rtol=2e-2, atol=2e-2)
    assert torch.isfinite(out).all()


@requires_fa
@pytest.mark.parametrize("layout", ["HND", "NHD"])
def test_fa_strided_varlen_batches_match_contiguous(layout):
    """Strided views must not corrupt later batches.

    ``_to_varlen`` flattens to packed rows and the kernel derives a sequence's
    offset from the caller's row stride, so a view that keeps a wider token
    stride (here every other token of a doubled sequence) must give the same
    result as the contiguous copy.
    """
    B, Hq, Hkv, Sq, Sk, D = FA_PARAMS["nhd_vs_hnd B,Hq,Hkv,Sq,Sk,D"]
    if B < 2:
        pytest.skip("needs more than one batch to exercise the batch offset")
    q = _clustered(B, Hq, 2 * Sq, D, 64, 110, "xpu")[:, :, ::2]
    k = _clustered(B, Hkv, 2 * Sk, D, 64, 111, "xpu")[:, :, ::2]
    v = _clustered(B, Hkv, 2 * Sk, D, 64, 112, "xpu")[:, :, ::2]
    if layout == "NHD":
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    blk_q, _ = sp.block_shape("fa", D)
    k_block = sp.DEFAULT_K_BLOCK_SIZE
    index, count = _full_metadata(B, Hq, -(-Sq // blk_q), -(-Sk // k_block), "xpu")
    got = sp.block_sparse_attn(q, k, v, index, count, k_block_size=k_block,
                               tensor_layout=layout, backend="fa")
    ref = sp.block_sparse_attn(*(t.contiguous() for t in (q, k, v)), index, count,
                               k_block_size=k_block, tensor_layout=layout, backend="fa")
    assert torch.equal(got, ref)
