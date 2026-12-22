# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Transposed-QK dense BF16-score path of the fused sageattn_v3 call.

The path stores K and V^T in its own panel order, so a wrong layout, tail or tile choice shows up as a wrong
attention result. Every case is compared with an FP32 attention computed independently on the host-visible
tensors (output and LSE), and the NHD / HND outputs must agree bitwise. Shapes cover both Q tile sizes, aligned and
non-64-aligned lengths, rectangular Q / KV and the shortest length the path runs.
"""

import math

import pytest
import torch

import deepklox
from deepklox import (
    sageattn_v3,
    sageattn_v3_prequant_accumulate,
    sageattn_v3_quantize,
)

D = 128
KV_MIN = 1024  # shortest K/V length that takes the transposed-QK path


def _available():
    return (
        torch.xpu.is_available()
        and deepklox._C.is_xe3p()
        and hasattr(deepklox._C, "sageattn_v3")
    )


pytestmark = pytest.mark.skipif(
    not _available(),
    reason="needs an Xe3P (CRI) device and a DEEPKLOX_SAGEATTN_V3 build",
)


def _reference(q, k, v):
    """q,k,v: bf16 [H, S, D] -> (out fp32 [H, Sq, D], lse2 fp32 [H, Sq])."""
    scale = 1.0 / math.sqrt(D)
    qf, kf, vf = q.float(), k.float(), v.float()
    logits = torch.einsum("hqd,hkd->hqk", qf, kf) * scale
    m = logits.amax(-1, keepdim=True)
    p = (logits - m).exp()
    s = p.sum(-1, keepdim=True)
    out = torch.einsum("hqk,hkd->hqd", p / s, vf)
    return out, ((m + s.log()) / math.log(2.0)).squeeze(-1)


def _inputs(heads, sq, skv, seed):
    g = torch.Generator(device="xpu").manual_seed(seed)

    def mk(s):
        return torch.randn((heads, s, D), generator=g, device="xpu").to(torch.bfloat16)

    return mk(sq), mk(skv), mk(skv)


@pytest.mark.parametrize(
    "heads,sq,skv",
    [
        (2, 1024, 1024),
        (3, 1000, 1531),  # tails in Q and K/V, Q128 tile
        (2, 130, 1100),  # few query rows
        (1, 4096, 1025),
        (2, 3600, 3600),  # S % 64 = 16
        (1, 20000, 17000),  # Q256 tile (K/V past the Q128 limit)
    ],
)
def test_fused_matches_float_reference_and_layouts_agree(heads, sq, skv):
    q, k, v = _inputs(heads, sq, skv, seed=heads * 7919 + sq * 31 + skv)
    ref, ref_lse = _reference(q, k, v)
    o_hnd, lse = sageattn_v3(
        q[None],
        k[None],
        v[None],
        tensor_layout="HND",
        return_lse=True,
        bf16_scores=True,
    )
    o_nhd = sageattn_v3(
        q.transpose(0, 1)[None].contiguous(),
        k.transpose(0, 1)[None].contiguous(),
        v.transpose(0, 1)[None].contiguous(),
        tensor_layout="NHD",
        bf16_scores=True,
    )
    o = o_hnd[0].float()
    cos = torch.nn.functional.cosine_similarity(o.flatten(), ref.flatten(), dim=0)
    rel = (o - ref).norm() / ref.norm()
    # MXFP4 operands: the error floor on Gaussian inputs is ~4% relative L2.
    assert cos > 0.95 and rel < 0.30, (cos.item(), rel.item())
    assert torch.equal(o_hnd[0], o_nhd[0].transpose(0, 1)), "NHD and HND outputs differ"
    assert (lse[0] - ref_lse).abs().max() < 0.25
    row_cos = torch.nn.functional.cosine_similarity(
        o.reshape(-1, D), ref.reshape(-1, D), dim=-1
    )
    assert row_cos.min() > 0.5


@pytest.mark.parametrize("layout", ["HND", "NHD"])
def test_fused_extreme_magnitudes_stay_finite(layout):
    for scale in (1e-30, 16.0):
        q, k, v = _inputs(2, 1100, 1200, seed=5)

        def shape(t):
            return t[None] if layout == "HND" else t.transpose(0, 1)[None].contiguous()

        o = sageattn_v3(
            shape(q * scale),
            shape(k * scale),
            shape(v * scale),
            tensor_layout=layout,
            bf16_scores=True,
        )
        assert torch.isfinite(o.float()).all()


def test_short_kv_and_fp32_scores_take_the_other_kernels():
    # Below KV_MIN and with FP32 scores the path is not used; the results are still correct.
    for skv, b16 in [(KV_MIN - 64, True), (2048, False)]:
        q, k, v = _inputs(2, 1024, skv, seed=11)
        ref, _ = _reference(q, k, v)
        o = sageattn_v3(
            q[None], k[None], v[None], tensor_layout="HND", bf16_scores=b16
        )[0].float()
        assert (
            torch.nn.functional.cosine_similarity(o.flatten(), ref.flatten(), dim=0)
            > 0.95
        )


def _eight_byte_aligned(*tensors):
    """Copies whose base address is only 8-byte aligned: the fused call runs the long-KV kernels on them."""
    out = []
    for t in tensors:
        flat = torch.empty(t.numel() + 4, dtype=t.dtype, device=t.device)
        view = flat[4:].view(t.shape)
        view.copy_(t)
        out.append(view)
    return tuple(out)


def _scaled_inputs(amplitude, heads, sq, skv, seed):
    """N(0, 1) Q, K and V scaled by `amplitude` (row max scores grow as amplitude ** 2)."""
    g = torch.Generator(device="xpu").manual_seed(seed)

    def randn(*shape):
        return torch.randn(shape, generator=g, device="xpu") * amplitude

    return tuple(
        t.to(torch.bfloat16)
        for t in (randn(heads, sq, D), randn(heads, skv, D), randn(heads, skv, D))
    )


@pytest.mark.parametrize(
    "amplitude", [4.0, 12.0, 20.0]
)  # largest row scores up to ~3000 log2 units
@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("sq,skv", [(1024, 1024), (1100, 1531)])
def test_large_scores_finite_and_as_accurate_as_long_kv(amplitude, layout, sq, skv):
    # Inside the supported score range the output and LSE must be finite and as
    # close to the FP32 reference as the long-KV kernels get (both are far from
    # exact at these magnitudes: the softmax is one-hot and the E2M1 operands
    # flip the argmax).
    q, k, v = _scaled_inputs(amplitude, 2, sq, skv, seed=sq + skv)
    ref, ref_lse = _reference(q.cpu().double(), k.cpu().double(), v.cpu().double())
    assert ref_lse.max() < 4000

    def prepare(*ts):
        return tuple(
            t[None] if layout == "HND" else t.transpose(0, 1)[None].contiguous()
            for t in ts
        )

    def call(operands):
        o, lse = sageattn_v3(
            *operands, tensor_layout=layout, return_lse=True, bf16_scores=True
        )
        o = o[0] if layout == "HND" else o[0].transpose(0, 1)
        return o.float().cpu(), lse[0].cpu().double()

    operands = prepare(q, k, v)
    o_tqk, lse_tqk = call(operands)
    o_long_kv, lse_long_kv = call(_eight_byte_aligned(*operands))
    assert torch.isfinite(o_tqk).all() and torch.isfinite(lse_tqk).all()
    cos = torch.nn.functional.cosine_similarity(
        o_tqk.flatten().double(), ref.flatten(), dim=0
    )
    cos_long_kv = torch.nn.functional.cosine_similarity(
        o_long_kv.flatten().double(), ref.flatten(), dim=0
    )
    assert cos >= cos_long_kv - 0.02, (cos.item(), cos_long_kv.item())
    err = (lse_tqk - ref_lse.double().cpu()).abs().mean()
    err_long_kv = (lse_long_kv - ref_lse.double().cpu()).abs().mean()
    assert err <= err_long_kv * 1.1 + 0.01, (err.item(), err_long_kv.item())


def test_long_kv_route_runs_other_kernel_with_matching_results():
    q, k, v = _inputs(2, 1100, 1531, seed=3)
    operands = (q[None], k[None], v[None])
    a = sageattn_v3(*operands, tensor_layout="HND", bf16_scores=True)
    b = sageattn_v3(
        *_eight_byte_aligned(*operands), tensor_layout="HND", bf16_scores=True
    )
    assert not torch.equal(a, b)  # different kernels, different roundings
    cos = torch.nn.functional.cosine_similarity(
        a.float().flatten(), b.float().flatten(), dim=0
    )
    assert cos > 0.95


def _k_scale_exponents(k):
    """UE8M0 group scales of K bf16 [H, S, D] on the host (floor(log2 amax) - 2 + (mantissa > 104)), [H, S, 4]."""
    bits = k.cpu().contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    amax = (bits & 0x7FFF).reshape(*bits.shape[:-1], -1, 32).amax(-1)
    exp, man = amax >> 7, amax & 0x7F
    se = torch.where(
        amax == 0, torch.zeros_like(exp), exp - 127 - 2 + (man > 104).to(torch.int32)
    )
    return (se + 127).to(torch.uint8)


def _plain_k_scale(scales, padded):
    """[H, S, 4] -> the row-fastest [H][group][padded key] layout of the plain format."""
    out = torch.full((scales.shape[0], 4, padded), 127, dtype=torch.uint8)
    out[:, :, : scales.shape[1]] = scales.permute(0, 2, 1)
    return out.reshape(-1)


def _panel_k_scale(scales, padded):
    """[H, S, 4] -> the per-panel A-scale layout of the transposed-QK format."""
    heads = scales.shape[0]
    full = torch.full((heads, padded, 4), 127, dtype=torch.uint8)
    full[:, : scales.shape[1]] = scales
    key = torch.arange(padded).view(padded, 1)
    g = torch.arange(4).view(1, 4)
    idx = (
        (key // 64) * 256
        + ((g // 2) * 2 + (key % 64) // 32) * 64
        + (g % 2) * 32
        + key % 32
    )
    out = torch.empty(heads, padded * 4, dtype=torch.uint8)
    out[:, idx.reshape(-1)] = full.reshape(heads, -1)
    return out.reshape(-1)


@pytest.mark.parametrize(
    "kv,bf16_scores,hmt,panels",
    [
        (1024, True, False, True),
        (1100, True, False, True),
        (1024, True, True, True),  # the rotated Q/K are repacked into the panels
        (1000, True, False, False),  # below 1024 keys: the long-KV format
        (2048, False, False, False),  # FP32 scores: the plain format
    ],
)
def test_quantize_k_scale_layout_follows_the_format_rule(kv, bf16_scores, hmt, panels):
    q, k, v = _inputs(2, 1024, kv, seed=kv)
    packed = sageattn_v3_quantize(
        q[None], k[None], v[None], tensor_layout="HND", hmt=hmt, bf16_scores=bf16_scores
    )
    padded = (kv + 63) // 64 * 64
    k_scale = packed[3].cpu()
    if hmt:
        # K is rotated before quantization: the panel layout is checked through the attention below.
        assert k_scale.numel() == 2 * padded * 4
        return
    expected = _k_scale_exponents(k)
    ref = (
        _panel_k_scale(expected, padded) if panels else _plain_k_scale(expected, padded)
    )
    assert torch.equal(k_scale, ref)


def _ring(q, k, v, layout, shards, final_out, bf16_scores=True, hmt=False):
    """Quantize every shard once and accumulate block by block; returns (out fp32, lse)."""
    heads, sq = q.shape[1], q.shape[2]
    xq = q if layout == "HND" else q.transpose(1, 2).contiguous()
    acc = torch.empty(xq.shape, dtype=torch.float32, device="xpu")
    lse = torch.empty((1, heads, sq), dtype=torch.float32, device="xpu")
    out = torch.empty(xq.shape, dtype=torch.bfloat16, device="xpu")
    n = len(shards)
    for i, (a, b) in enumerate(shards):
        xk, xv = k[:, :, a:b], v[:, :, a:b]
        if layout == "NHD":
            xk, xv = xk.transpose(1, 2).contiguous(), xv.transpose(1, 2).contiguous()
        packed = sageattn_v3_quantize(
            xq, xk, xv, tensor_layout=layout, hmt=hmt, bf16_scores=bf16_scores
        )
        last = i == n - 1
        sageattn_v3_prequant_accumulate(
            *packed,
            acc,
            lse,
            first=i == 0,
            tensor_layout=layout,
            out=out if (last and final_out) else None,
            kv_seq_len=b - a,
            bf16_scores=bf16_scores,
        )
    res = out if final_out else acc
    res = res.float() if layout == "HND" else res.float().transpose(1, 2)
    return res, lse


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("final_out", [True, False])
@pytest.mark.parametrize("shards", [4, 5])
def test_ring_emulation_through_the_transposed_qk_format(layout, final_out, shards):
    heads, sq, skv = 2, 1536, 1024 * shards + 100 * (shards - 4)
    q, k, v = (t[None] for t in _inputs(heads, sq, skv, seed=shards))
    bounds = [(i * skv // shards, (i + 1) * skv // shards) for i in range(shards)]
    assert all(b - a >= 1024 for a, b in bounds)
    ring, ring_lse = _ring(q, k, v, layout, bounds, final_out)
    ref, ref_lse = _reference(q[0], k[0], v[0])
    fused, fused_lse = sageattn_v3(
        q if layout == "HND" else q.transpose(1, 2).contiguous(),
        k if layout == "HND" else k.transpose(1, 2).contiguous(),
        v if layout == "HND" else v.transpose(1, 2).contiguous(),
        tensor_layout=layout,
        return_lse=True,
        bf16_scores=True,
    )
    fused = fused.float() if layout == "HND" else fused.float().transpose(1, 2)
    rel = lambda a: ((a[0].double() - ref).norm() / ref.norm()).item()  # noqa: E731
    # Shards are quantized with their own scales and merged in FP32: close to the single fused call and as
    # accurate against the FP32 reference.
    assert (
        torch.nn.functional.cosine_similarity(ring.flatten(), fused.flatten(), dim=0)
        > 0.97
    )
    assert rel(ring) <= rel(fused) * 1.05 + 0.01, (rel(ring), rel(fused))
    assert (ring_lse[0].double() - ref_lse).abs().mean() <= (
        fused_lse[0].double() - ref_lse
    ).abs().mean() * 1.2 + 0.02
    assert torch.isfinite(ring).all() and torch.isfinite(ring_lse).all()


def test_ring_hmt_and_short_shards_keep_working():
    heads, sq = 2, 1024
    q, k, v = (t[None] for t in _inputs(heads, sq, 4096, seed=2))
    ref, ref_lse = _reference(q[0], k[0], v[0])
    for shards, kwargs in (
        (4, {"hmt": True}),
        (8, {}),
    ):  # 8 shards of 512 keys: the long-KV format
        bounds = [(i * 4096 // shards, (i + 1) * 4096 // shards) for i in range(shards)]
        out, lse = _ring(q, k, v, "HND", bounds, True, **kwargs)
        assert torch.isfinite(out).all()
        cos = torch.nn.functional.cosine_similarity(
            out[0].flatten().double(), ref.flatten(), dim=0
        )
        assert cos > 0.9, (shards, kwargs, cos.item())
