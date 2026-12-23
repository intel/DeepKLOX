# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Folded transposed-QK path of the fused sageattn_v3 call (BF16 scores, K/V longer than 16384 keys).

The fused call quantizes Q with the score scale folded in and runs a first pass that skips the rows it cannot
finish exactly (window check, peaky rows, a Cauchy-Schwarz wrap guard, and heads a sampling pre-pass predicts to
fail); a second pass recomputes those rows with the unfolded kernel. Each case is compared with an FP32 attention
computed independently, and must be as accurate as the unfolded kernel on the same inputs (a one-shard
quantize + prequant_accumulate, which never folds) and the long-KV kernels (operands that are only 8-byte aligned).
Families with wide score distributions send part or all of the rows to the second pass.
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
KV_FOLD = 16385  # shortest K/V length of the folded path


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
    """q,k,v: bf16 [H, S, D] -> (out fp32 [H, Sq, D], lse2 fp32 [H, Sq]), one head at a time."""
    scale = 1.0 / math.sqrt(D)
    outs, lses = [], []
    for h in range(q.shape[0]):
        logits = (q[h].float() @ k[h].float().T) * scale
        m = logits.amax(-1, keepdim=True)
        p = (logits - m).exp()
        s = p.sum(-1, keepdim=True)
        outs.append((p / s) @ v[h].float())
        lses.append(((m + s.log()) / math.log(2.0)).squeeze(-1))
    return torch.stack(outs), torch.stack(lses)


def _rope(x, base=10000.0):
    """Rotary embedding over the sequence positions of x [H, S, D] (pairs of channels)."""
    s = x.shape[1]
    pos = torch.arange(s, device=x.device, dtype=torch.float32)[:, None]
    freq = base ** (-torch.arange(0, D, 2, device=x.device, dtype=torch.float32) / D)
    ang = pos * freq[None]
    c, sn = ang.cos(), ang.sin()
    a, b = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = a * c - b * sn
    out[..., 1::2] = a * sn + b * c
    return out


def _family(name, heads, sq, skv, seed):
    """Q, K, V bf16 [H, S, D] of one input family."""
    g = torch.Generator(device="xpu").manual_seed(seed)

    def randn(*shape):
        return torch.randn(shape, generator=g, device="xpu")

    q, k, v = randn(heads, sq, D), randn(heads, skv, D), randn(heads, skv, D)
    if name == "scale1.5":
        q, k = q * 1.5, k * 1.5
    elif name == "scale2":
        q, k = q * 2.0, k * 2.0
    elif name == "mixed_heads":
        # Head 1 wide, head 0 Gaussian: the pre-pass flags one head of the call.
        f = torch.ones(heads, 1, 1, device="xpu")
        f[1:] = 2.0
        q, k = q * f, k * f
    elif name == "outlier_channels":
        for c in (3, 77):
            q[..., c] *= 8.0
            k[..., c] *= 8.0
    elif name == "mean_shift":
        mu = randn(1, 1, D)
        q, k = q + mu, k + 0.5 * mu
    elif name == "rope":
        mu = randn(1, 1, D)
        q, k = _rope(q + mu), _rope(k + mu)
    elif name == "outlier_keys":
        idx = torch.randint(0, skv, (16,), generator=g, device="xpu")
        k[:, idx] *= 6.0
    else:
        assert name == "gaussian"
    return tuple(t.to(torch.bfloat16) for t in (q, k, v))


def _hnd(*ts):
    return tuple(t[None] for t in ts)


def _nhd(*ts):
    return tuple(t.transpose(0, 1)[None].contiguous() for t in ts)


def _fused(q, k, v, layout, return_lse=True):
    operands = _hnd(q, k, v) if layout == "HND" else _nhd(q, k, v)
    res = sageattn_v3(
        *operands, tensor_layout=layout, return_lse=return_lse, bf16_scores=True
    )
    o, lse = res if return_lse else (res, None)
    o = o[0] if layout == "HND" else o[0].transpose(0, 1)
    return o, (lse[0] if return_lse else None)


def _unfolded(q, k, v):
    """The unfolded transposed-QK kernel on the same inputs: one shard through the split API."""
    packed = sageattn_v3_quantize(*_hnd(q, k, v), tensor_layout="HND", bf16_scores=True)
    acc = torch.empty((1, *q.shape), dtype=torch.float32, device="xpu")
    lse = torch.empty((1, q.shape[0], q.shape[1]), dtype=torch.float32, device="xpu")
    out = torch.empty((1, *q.shape), dtype=torch.bfloat16, device="xpu")
    sageattn_v3_prequant_accumulate(
        *packed,
        acc,
        lse,
        first=True,
        tensor_layout="HND",
        out=out,
        kv_seq_len=k.shape[1],
        bf16_scores=True,
    )
    return out[0], lse[0]


def _long_kv(q, k, v):
    """The long-KV kernels: operands whose base address is only 8-byte aligned."""
    views = []
    for t in _hnd(q, k, v):
        flat = torch.empty(t.numel() + 4, dtype=t.dtype, device=t.device)
        view = flat[4:].view(t.shape)
        view.copy_(t)
        views.append(view)
    o, lse = sageattn_v3(*views, tensor_layout="HND", return_lse=True, bf16_scores=True)
    return o[0], lse[0]


def _errors(o, lse, ref, ref_lse):
    o = o.float()
    rel = ((o - ref).norm() / ref.norm()).item()
    row_cos = torch.nn.functional.cosine_similarity(
        o.reshape(-1, D), ref.reshape(-1, D), dim=-1
    )
    return rel, row_cos.mean().item(), (lse - ref_lse).abs().mean().item()


FAMILIES = [
    "gaussian",
    "scale1.5",
    "scale2",
    "mixed_heads",
    "outlier_channels",
    "mean_shift",
    "rope",
    "outlier_keys",
]


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("sq,skv", [(1500, 16400), (512, 20000)])
def test_folded_call_as_accurate_as_the_unfolded_kernels(family, sq, skv):
    heads = 2
    q, k, v = _family(family, heads, sq, skv, seed=sq + skv + len(family))
    ref, ref_lse = _reference(q, k, v)
    o, lse = _fused(q, k, v, "HND")
    assert torch.isfinite(o.float()).all() and torch.isfinite(lse).all()
    rel, cos, lse_err = _errors(o, lse, ref, ref_lse)
    for name, (o2, lse2) in (
        ("unfolded", _unfolded(q, k, v)),
        ("long_kv", _long_kv(q, k, v)),
    ):
        rel2, cos2, lse_err2 = _errors(o2, lse2, ref, ref_lse)
        assert rel <= rel2 * 1.03 + 0.005, (name, rel, rel2)
        assert cos >= cos2 - 0.005, (name, cos, cos2)
        assert lse_err <= lse_err2 * 1.1 + 0.01, (name, lse_err, lse_err2)


@pytest.mark.parametrize("family", ["gaussian", "mixed_heads", "outlier_keys"])
def test_folded_call_is_deterministic_and_layouts_agree(family):
    q, k, v = _family(family, 3, 1300, 17000, seed=7)
    o_hnd, lse_hnd = _fused(q, k, v, "HND")
    o_again, lse_again = _fused(q, k, v, "HND")
    o_nolse, _ = _fused(q, k, v, "HND", return_lse=False)
    o_nhd, lse_nhd = _fused(q, k, v, "NHD")
    # The rows each pass computes depend on the data only, not on the order the passes list them in.
    assert torch.equal(o_hnd, o_again) and torch.equal(lse_hnd, lse_again)
    assert torch.equal(o_hnd, o_nolse)
    assert torch.equal(o_hnd, o_nhd) and torch.equal(lse_hnd, lse_nhd)


def test_shortest_folded_length_and_q_tail():
    # 16384 keys still run the unfolded Q128 kernel; one key more runs the folded passes.
    for skv in (KV_FOLD - 1, KV_FOLD):
        q, k, v = _family("gaussian", 2, 333, skv, seed=skv)
        ref, ref_lse = _reference(q, k, v)
        o, lse = _fused(q, k, v, "NHD")
        rel, _, lse_err = _errors(o, lse, ref, ref_lse)
        assert rel < 0.30 and lse_err < 0.1, (skv, rel, lse_err)


@pytest.mark.parametrize("layout", ["HND", "NHD"])
def test_ring_of_long_shards_matches_the_folded_call(layout):
    # The split API never folds: a ring of two shards above 16384 keys merges unfolded blocks, the fused call
    # folds; both must agree and be equally accurate.
    heads, sq, skv = 2, 1024, 2 * 16448
    q, k, v = _family("rope", heads, sq, skv, seed=3)
    ref, ref_lse = _reference(q, k, v)
    xq, xk, xv = _hnd(q, k, v) if layout == "HND" else _nhd(q, k, v)
    acc = torch.empty(xq.shape, dtype=torch.float32, device="xpu")
    lse = torch.empty((1, heads, sq), dtype=torch.float32, device="xpu")
    out = torch.empty(xq.shape, dtype=torch.bfloat16, device="xpu")
    seq_dim = 2 if layout == "HND" else 1
    half = skv // 2
    for i in range(2):
        packed = sageattn_v3_quantize(
            xq,
            xk.narrow(seq_dim, i * half, half).contiguous(),
            xv.narrow(seq_dim, i * half, half).contiguous(),
            tensor_layout=layout,
            bf16_scores=True,
        )
        sageattn_v3_prequant_accumulate(
            *packed,
            acc,
            lse,
            first=i == 0,
            tensor_layout=layout,
            out=out if i == 1 else None,
            kv_seq_len=half,
            bf16_scores=True,
        )
    ring = out[0] if layout == "HND" else out[0].transpose(0, 1)
    fused, fused_lse = _fused(q, k, v, layout)
    assert (
        torch.nn.functional.cosine_similarity(
            ring.float().flatten(), fused.float().flatten(), dim=0
        )
        > 0.97
    )
    rel_ring, _, lse_ring = _errors(ring, lse[0], ref, ref_lse)
    rel_fused, _, lse_fused = _errors(fused, fused_lse, ref, ref_lse)
    assert rel_fused <= rel_ring * 1.05 + 0.01, (rel_fused, rel_ring)
    assert lse_fused <= lse_ring * 1.2 + 0.02, (lse_fused, lse_ring)
