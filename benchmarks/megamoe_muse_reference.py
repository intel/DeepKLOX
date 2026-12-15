# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Independent torch reference for Muse Spark Open W4A4 expert decode.

Semantics: SGLang a0f2a227 ``srt/xpu_muse_spark`` and sgl-kernel-xpu
64550bd8. Checkpoint dimensions are model-specific; M and routing are runtime
inputs, and local I depends on expert TP. The reference runs on the CPU.
"""

import torch
import torch.nn.functional as F

# Muse Spark Open (config.json).
MUSE_E, MUSE_TOPK, MUSE_HE, MUSE_I = 256, 8, 4096, 4096
MUSE_MULTIPLIER, MUSE_ROUTE_SCALE, MUSE_ROUTE_EPS = 0.17677669529663687, 1.0, 1e-15
MUSE_POST_NORM_EPS = 1e-8
BLOCK = 32
PAIR_TOL = 1e-2

E2M1_GRID = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)


# --- reference (extracted) ---------------------------------------------------


def muse_routing(
    logits,
    bias,
    topk,
    route_scale=MUSE_ROUTE_SCALE,
    multiplier=MUSE_MULTIPLIER,
    eps=MUSE_ROUTE_EPS,
    device="cpu",
):
    """FP32 logits [M, E] to CPU weights/ids [M, topk]. Rank biased sigmoid
    scores, normalize unbiased scores in rank order, then apply route_scale."""
    logits, bias = logits.to(device), bias.to(device)
    w_all = 1.0 / (1.0 + torch.exp(-(logits.float() * multiplier)))
    ids = torch.topk(w_all + bias, topk, dim=-1).indices
    w = w_all.gather(1, ids)
    total = torch.zeros(w.shape[0], 1, device=device)
    for k in range(topk):
        total = total + w[:, k : k + 1]
    return (w * (route_scale / (total + eps))).cpu(), ids.to(torch.int32).cpu()


def _e2m1_rne(a):
    """microxcaling ``_quantize_elemwise_core`` for E2M1 (ebits 2, mbits 3,
    min exponent 0), round half to even, saturating to +-6."""
    private_exp = torch.floor(torch.log2(a.abs() + (a == 0).to(a.dtype))).clamp(min=0)
    step = torch.exp2(private_exp) / 2.0  # 2^(mbits - 2) mantissa steps
    return (torch.round(a / step) * step).clamp(-6.0, 6.0)


def mxfp4_qdq_ocp(v, eps=1e-10):
    """Rows of v [.., K] to MXFP4 and back, as ``sgl_per_token_group_quant_fp4``:
    shared exponent floor(log2(max(absmax, eps))) - 2, E2M1 RNE in fp32."""
    g = v.float().unflatten(-1, (-1, BLOCK))
    absmax = g.abs().amax(-1, keepdim=True).clamp(min=eps)
    e = (torch.frexp(absmax).exponent - 1 - 2).clamp(-127, 127).float()
    return (_e2m1_rne(g / torch.exp2(e)) * torch.exp2(e)).flatten(-2)


def mxfp4_qdq_megamoe(v):
    """MegaMOE's in-kernel MXFP4 rule (``megamoe_helpers.hpp`` ``pow2_scale``,
    tests/test_megamoe.py ``mxfp4_qdq``): scale 2^ceil(log2(absmax / 6)), x / s
    rounded to bf16, then E2M1 nearest with ties to the even code."""
    g = v.float().unflatten(-1, (-1, BLOCK))
    amax = g.abs().amax(-1, keepdim=True)
    s = torch.exp2(torch.ceil(torch.log2(torch.clamp(amax / 6.0, min=1e-10))))
    a = (g / s).clamp(-6, 6).to(torch.bfloat16).float()
    grid = E2M1_GRID.to(v.device)
    d = (a.abs().unsqueeze(-1) - grid).abs()
    best = d.min(-1, keepdim=True).values
    cand = (d == best) & (torch.arange(8, device=v.device) % 2 == 0)
    code = torch.where(cand.any(-1), cand.float().argmax(-1), d.argmin(-1))
    return (grid[code] * torch.sign(a) * s).flatten(-2)


def dequant_e2m1(w, s):
    """Checkpoint uint8 [.., N, K/2] (low nibble = even K) and e8m0
    [.., N, K/32] to FP32 [.., N, K]."""
    lut = torch.cat([E2M1_GRID, -E2M1_GRID]).to(w.device)
    v = torch.stack([lut[(w & 0xF).long()], lut[(w >> 4).long()]], -1).flatten(-2)
    return v * torch.exp2(s.float() - 127).repeat_interleave(BLOCK, -1)


def expert_pair_rows(x, ids, w13, s13, w2, s2, quant=mxfp4_qdq_ocp, i_slice=None):
    """The W4A4 expert chain per (token, slot): bf16 [M, topk, H_e]; rows of ids
    < 0 are zero. i_slice = (lo, hi) keeps that part of I only (one expert-TP
    rank's partial rows: its gate/up rows and its w2 columns)."""
    m, topk = ids.shape
    i_full = w13.shape[1] // 2
    lo, hi = i_slice or (0, i_full)
    rows = torch.zeros(m, topk, w2.shape[1], dtype=torch.bfloat16)
    xq = quant(x.float())
    deq = {}
    for t in range(m):
        for k in range(topk):
            e = int(ids[t, k])
            if e < 0:
                continue
            if e not in deq:
                deq[e] = (
                    dequant_e2m1(w13[e], s13[e]),
                    dequant_e2m1(w2[e], s2[e])[:, lo:hi],
                )
            w13e, w2e = deq[e]
            gate = (xq[t] @ w13e[lo:hi].T).to(torch.bfloat16)
            up = (xq[t] @ w13e[i_full + lo : i_full + hi].T).to(torch.bfloat16)
            g = gate.float()
            act = (g / (1.0 + torch.exp(-g)) * up.float()).to(torch.bfloat16)
            rows[t, k] = (quant(act.float()) @ w2e.T).to(torch.bfloat16)
    return rows


def finalize(
    rows,
    weights,
    idx,
    gain,
    eps=MUSE_POST_NORM_EPS,
    weight_first=True,
    out_dtype=torch.bfloat16,
):
    """rows [M * topk, H_e], weights [M, topk], idx [M * topk] (-1: skip), gain
    [H_e] with 1.0 added -> [M, H_e]: sum_k w * rms_norm(gain * row) (weight
    first) or w * rms_norm(row) * gain, summed over k in fp32 and rounded once,
    as sgl-kernel ``moe_finalize_with_rmsnorm`` (the XPU path of
    ``XpuFusedPostExpertNormWeightedSum`` at hidden 4096). ``forward_native``
    rounds each k's term to the output dtype before adding it."""
    m, topk = weights.shape
    idx2 = idx.view(m, topk)
    w2d = weights.view(m, topk).float()
    acc = torch.zeros(m, rows.shape[1])
    for k in range(topk):
        valid = idx2[:, k] >= 0
        g = rows[idx2[:, k].clamp(min=0)].float()
        if weight_first:
            sc = g * gain.float()
            n = sc * torch.rsqrt(sc.pow(2).mean(-1, keepdim=True) + eps)
        else:
            n = g * torch.rsqrt(g.pow(2).mean(-1, keepdim=True) + eps) * gain.float()
        acc += torch.where(valid[:, None], w2d[:, k : k + 1] * n, torch.zeros_like(n))
    return acc.to(out_dtype)


def expert_loop(x, weights, ids, expert_fn, gain, eps=MUSE_POST_NORM_EPS):
    """The BF16 expert loop's combine: per expert, its rows through expert_fn,
    the weight-first norm (bf16 gain * x, rms_norm, back to bf16), times the
    weight, index_add into a bf16 output."""
    out = torch.zeros(x.shape[0], gain.shape[0], dtype=torch.bfloat16)
    for e in torch.unique(ids[ids >= 0]).tolist():
        tok, slot = (ids == e).nonzero(as_tuple=True)
        o = expert_fn(e, x[tok])
        o = F.rms_norm(gain.to(o.dtype) * o, (o.shape[-1],), None, eps).to(o.dtype)
        o = o * weights[tok, slot].unsqueeze(-1)
        out.index_add_(0, tok, o.to(out.dtype))
    return out


def pair_index(ids):
    """expanded_idx_to_permuted_idx for pair rows in [t][k] order."""
    flat = torch.arange(ids.numel(), dtype=torch.int32)
    return torch.where(ids.flatten() < 0, torch.full_like(flat, -1), flat)


# --- helpers -----------------------------------------------------------------


def random_mxfp4(e, n, k, gen):
    """Random checkpoint-layout MXFP4 weights [e, n, k/2] and e8m0 [e, n, k/32]."""
    w = torch.randint(0, 256, (e, n, k // 2), dtype=torch.uint8, generator=gen)
    s = torch.randint(118, 124, (e, n, k // BLOCK), dtype=torch.uint8, generator=gen)
    return w, s


def layer(e, he, i, seed):
    gen = torch.Generator().manual_seed(seed)
    w13, s13 = random_mxfp4(e, 2 * i, he, gen)
    w2, s2 = random_mxfp4(e, he, i, gen)
    # The norm's effective gain (weight + 1) in the bf16 the finalize op takes.
    gain = (1.0 + 0.1 * torch.randn(he, generator=gen)).to(torch.bfloat16)
    bias = 0.01 * torch.randn(e, generator=gen)
    return dict(w13=w13, s13=s13, w2=w2, s2=s2, gain=gain, bias=bias, gen=gen)


def inputs(m, e, he, topk, L, routing="random"):
    gen = L["gen"]
    x = torch.randn(m, he, generator=gen).to(torch.bfloat16)
    logits = torch.randn(m, e, generator=gen) * 4
    if routing == "hot":  # every token on the same experts
        logits[:, :topk] += 100.0
    w, ids = muse_routing(logits, L["bias"], topk)
    return x, w, ids


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-30)).item()


SMALL = dict(e=16, he=256, i=128, topk=4)


def check_pair_rows(got, ref, ids):
    """Check every pair separately: FP32 reduction order can move a BF16
    gate/up rounding boundary and hence an OCP activation quantization bin."""
    assert torch.isfinite(got).all()
    assert torch.count_nonzero(got[ids < 0]) == 0
    for t, k in (ids >= 0).nonzero():
        err = rel(got[t, k], ref[t, k])
        assert err < PAIR_TOL, (int(t), int(k), err)
