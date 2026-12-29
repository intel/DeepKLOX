# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""MegaMOE against an independent torch reference of the same W4A4 math."""

import pytest
import torch

import deepklox
from deepklox import _C

from .mha_test_utils import is_xe3
from .utils import get_scope_params

pytestmark = pytest.mark.skipif(
    not (is_xe3() and hasattr(_C, "megamoe_decode")),
    reason="megamoe_decode requires a CRI build with the moe kernel group",
)

DEV = "xpu"
LUT = torch.tensor(
    [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
    dtype=torch.float32,
)
GRID = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)


def dequant(w, s):
    """[.., N, K/2] e2m1 bytes and [.., N, K/32] e8m0 -> [.., N, K] fp32."""
    lut = LUT.to(w.device)
    v = torch.stack([lut[(w & 0xF).long()], lut[(w >> 4).long()]], -1).flatten(-2)
    return v * torch.exp2(s.float() - 127).repeat_interleave(32, -1)


def mxfp4_qdq(v):
    """Quantize-dequantize rows of v [.., K] to MXFP4 the way the kernel does."""
    g = v.float().unflatten(-1, (-1, 32))
    amax = g.abs().amax(-1, keepdim=True)
    s = torch.exp2(torch.ceil(torch.log2(torch.clamp(amax / 6.0, min=1e-10))))
    a = (g / s).clamp(-6, 6).to(torch.bfloat16).float()
    grid = GRID.to(v.device)
    d = (a.abs().unsqueeze(-1) - grid).abs()
    best = d.min(-1, keepdim=True).values
    # Ties to the even code.
    cand = (d == best) & (torch.arange(8, device=v.device) % 2 == 0)
    code = torch.where(cand.any(-1), cand.float().argmax(-1), d.argmin(-1))
    q = grid[code] * torch.sign(a)
    return (q * s).flatten(-2)


def mxfp4_quant(v):
    """Rows of v [M, K] to packed e2m1 [M, K/2] (low nibble first) and e8m0 [M, K/32], as mxfp4_qdq rounds."""
    g = v.float().unflatten(-1, (-1, 32))
    amax = g.abs().amax(-1, keepdim=True)
    e = torch.ceil(torch.log2(torch.clamp(amax / 6.0, min=1e-10)))
    a = (g / torch.exp2(e)).clamp(-6, 6).to(torch.bfloat16).float()
    grid = GRID.to(v.device)
    d = (a.abs().unsqueeze(-1) - grid).abs()
    best = d.min(-1, keepdim=True).values
    cand = (d == best) & (torch.arange(8, device=v.device) % 2 == 0)
    code = torch.where(cand.any(-1), cand.float().argmax(-1), d.argmin(-1))
    code = (code + 8 * (a < 0)).flatten(-2).to(torch.uint8)
    packed = code[..., 0::2] | (code[..., 1::2] << 4)
    return packed.contiguous(), (e.squeeze(-1) + 127).to(torch.uint8).contiguous()


def silu_mul(g, u, limit=None):
    gb, ub = g.to(torch.bfloat16).float(), u.to(torch.bfloat16).float()
    if limit:
        lim = float(torch.tensor(limit, dtype=torch.bfloat16))
        gb, ub = gb.clamp(max=lim), ub.clamp(-lim, lim)
    sg = (gb / (1 + torch.exp(-gb))).to(torch.bfloat16).float()
    return (sg * ub).to(torch.bfloat16).float()


def reference(x, ids, wts, w13, s13, w2, s2, shared=None, limit=None):
    # GEMMs in float64 on the CPU: XPU fp32 [1024, 4096] @ [4096] has returned zeros.

    def cpu(v):
        return v.double().cpu()

    xq = cpu(mxfp4_qdq(x))
    y = torch.zeros(x.shape, dtype=torch.float64)
    i = w13.shape[1] // 2
    for t in range(x.shape[0]):
        for e, wk in zip(ids[t].tolist(), wts[t].tolist()):
            gu = cpu(dequant(w13[e], s13[e])) @ xq[t]
            act = cpu(mxfp4_qdq(silu_mul(gu[:i], gu[i:], limit)))
            y[t] += wk * (cpu(dequant(w2[e], s2[e])) @ act)
    if shared is not None:
        gate_up, down, gate = shared
        gu = cpu(x) @ cpu(gate_up).t()
        isz = gate_up.shape[0] // 2
        act = cpu(silu_mul(gu[:, :isz], gu[:, isz:], limit).to(torch.bfloat16))
        g = 1.0 if gate is None else torch.sigmoid(cpu(x) @ cpu(gate)).unsqueeze(-1)
        y += g * (act @ cpu(down).t())
    return y.float().to(x.device)


def weights(e, h, i, gen):
    def r(shape, lo, hi):
        return torch.randint(
            lo, hi, shape, dtype=torch.uint8, device=DEV, generator=gen
        )

    return (
        r((e, 2 * i, h // 2), 0, 256),
        r((e, 2 * i, h // 32), 118, 126),
        r((e, h, i // 2), 0, 256),
        r((e, h, i // 32), 120, 128),
    )


def vllm_prepack(moe):
    """Prepack XpuFusedMoe's weights in place, as vLLM does before MegaMOE reads
    them. Newer vllm_xpu_kernels prepack only on prepack_weights(); older ones
    already did in __init__."""
    if hasattr(moe, "prepack_weights"):
        moe.prepack_weights()


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def max_rel_abs(a, b):
    af, bf = a.float(), b.float()
    return (af - bf).abs().max().item() / max(bf.abs().max().item(), 1e-12)


# An MXFP4 code can flip at a rounding boundary.
TOL = 1e-2


@pytest.mark.parametrize("m", [1, 3, 8, 12, 16])
@pytest.mark.parametrize("down_n_contiguous", [False, True])
def test_megamoe_router_shared(m, down_n_contiguous):
    """512 experts top-10 routed in the kernel, plus a shared expert (Qwen3.8-Next tp2 shape)."""
    h, i, e, isz = 2560, 320, 512, 320
    gen = torch.Generator(device=DEV).manual_seed(m)
    w13, s13, w2, s2 = weights(e, h, i, gen)

    def bf(*shape, s):
        return (torch.randn(*shape, device=DEV, generator=gen) * s).to(torch.bfloat16)

    x, router = bf(m, h, s=0.5), bf(e, h, s=0.04)
    gate_up, down, gate = bf(2 * isz, h, s=0.02), bf(h, isz, s=0.05), bf(h, s=0.02)
    if down_n_contiguous:
        down = down.t().contiguous().t()
    ws = deepklox.megamoe_workspace(DEV, h, isz)
    logits = torch.empty(m, e, dtype=torch.bfloat16, device=DEV)
    out = deepklox.megamoe_decode(
        x,
        deepklox.prepack_moe_weights_xe3(w13),
        s13,
        deepklox.prepack_moe_weights_xe3(w2),
        s2,
        ws,
        router_weight=router,
        shared_gate_up=gate_up,
        shared_down=down,
        shared_gate=gate,
        logits=logits,
    )
    assert rel(logits, (x.float() @ router.float().t()).to(torch.bfloat16)) < 1e-2
    # Softmax top-10 of the kernel's logits, lower index first on ties.
    lf = logits.float()
    ids = torch.sort(lf, dim=-1, descending=True, stable=True).indices[:, :10]
    sel = lf.gather(-1, ids)
    wts = torch.softmax(sel, -1)
    ref = reference(x, ids, wts, w13, s13, w2, s2, (gate_up, down, gate))
    assert rel(out, ref.to(torch.bfloat16)) < TOL


def test_megamoe_router_workspace_reuse():
    """In-kernel routing over one workspace: the few-token (M <= 4) and main kernels in turn."""
    h, i, e, isz = 2560, 320, 512, 320
    gen = torch.Generator(device=DEV).manual_seed(11)
    w13, s13, w2, s2 = weights(e, h, i, gen)
    p13, p2 = (
        deepklox.prepack_moe_weights_xe3(w13),
        deepklox.prepack_moe_weights_xe3(w2),
    )

    def bf(*shape, s):
        return (torch.randn(*shape, device=DEV, generator=gen) * s).to(torch.bfloat16)

    router = bf(e, h, s=0.04)
    gate_up, down, gate = bf(2 * isz, h, s=0.02), bf(h, isz, s=0.05), bf(h, s=0.02)
    ws = deepklox.megamoe_workspace(DEV, h, isz)
    for m in (2, 4, 8, 2):
        x = bf(m, h, s=0.5)
        logits = torch.empty(m, e, dtype=torch.bfloat16, device=DEV)
        out = deepklox.megamoe_decode(
            x,
            p13,
            s13,
            p2,
            s2,
            ws,
            router_weight=router,
            shared_gate_up=gate_up,
            shared_down=down,
            shared_gate=gate,
            logits=logits,
        )
        lf = logits.float()
        ids = torch.sort(lf, dim=-1, descending=True, stable=True).indices[:, :10]
        wts = torch.softmax(lf.gather(-1, ids), -1)
        ref = reference(x, ids, wts, w13, s13, w2, s2, (gate_up, down, gate))
        assert rel(out, ref.to(torch.bfloat16)) < TOL, m
        assert sync_clean(ws), m


@pytest.mark.parametrize("m", [1, 3])
def test_megamoe_given_ids_ungated_shared(m):
    """Given top-k with a shared expert that has no gate weight."""
    h, i, e, k, isz = 1024, 512, 64, 4, 256
    gen = torch.Generator(device=DEV).manual_seed(200 + m)
    w13, s13, w2, s2 = weights(e, h, i, gen)

    def bf(*shape, s):
        return (torch.randn(*shape, device=DEV, generator=gen) * s).to(torch.bfloat16)

    x = bf(m, h, s=0.5)
    gate_up, down = bf(2 * isz, h, s=0.02), bf(h, isz, s=0.05)
    ids = torch.stack(
        [torch.randperm(e, device=DEV, generator=gen)[:k] for _ in range(m)]
    ).int()
    wts = torch.rand(m, k, device=DEV, generator=gen)
    ws = deepklox.megamoe_workspace(DEV, h, isz)
    out = deepklox.megamoe_decode(
        x,
        deepklox.prepack_moe_weights_xe3(w13),
        s13,
        deepklox.prepack_moe_weights_xe3(w2),
        s2,
        ws,
        shared_gate_up=gate_up,
        shared_down=down,
        topk_ids=ids,
        topk_weights=wts,
    )
    ref = reference(x, ids, wts, w13, s13, w2, s2, (gate_up, down, None))
    assert rel(out, ref.to(torch.bfloat16)) < TOL


@pytest.mark.parametrize("m", [1, 8, 16])
def test_megamoe_prequantized_x(m):
    """Given top-k with x already in MXFP4, as the generic MoE path hands it over."""
    h, i, e, k = 1024, 512, 64, 4
    gen = torch.Generator(device=DEV).manual_seed(300 + m)
    w13, s13, w2, s2 = weights(e, h, i, gen)
    p13, p2 = (
        deepklox.prepack_moe_weights_xe3(w13),
        deepklox.prepack_moe_weights_xe3(w2),
    )
    x = (torch.randn(m, h, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    xq, xs = mxfp4_quant(x)
    ids = torch.stack(
        [torch.randperm(e, device=DEV, generator=gen)[:k] for _ in range(m)]
    ).int()
    wts = torch.rand(m, k, device=DEV, generator=gen)
    ws = deepklox.megamoe_workspace(DEV, h)
    out = deepklox.megamoe_decode(
        xq, p13, s13, p2, s2, ws, topk_ids=ids, topk_weights=wts, x_scale=xs
    )
    ref = reference(x, ids, wts, w13, s13, w2, s2)
    assert rel(out, ref.to(torch.bfloat16)) < TOL
    out_bf16 = deepklox.megamoe_decode(
        x, p13, s13, p2, s2, ws, topk_ids=ids, topk_weights=wts
    )
    assert rel(out, out_bf16) < 1e-4


@pytest.mark.parametrize(
    "m,h,i,e,k",
    [
        (1, 1024, 2048, 64, 3),
        (2, 1024, 2048, 64, 3),
        (2, 2560, 320, 64, 10),
        (2, 2560, 320, 64, 3),
        (5, 1024, 2048, 64, 3),
        (8, 512, 640, 16, 1),
        (13, 1024, 2048, 64, 3),
    ],
)
def test_megamoe_given_ids(m, h, i, e, k):
    """Top-k given by the caller: any expert count, odd unit counts, more than 8 slices of 64 per expert."""
    gen = torch.Generator(device=DEV).manual_seed(100 + m)
    w13, s13, w2, s2 = weights(e, h, i, gen)
    x = (torch.randn(m, h, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    ids = torch.stack(
        [torch.randperm(e, device=DEV, generator=gen)[:k] for _ in range(m)]
    ).int()
    wts = torch.rand(m, k, device=DEV, generator=gen)
    ws = deepklox.megamoe_workspace(DEV, h)
    out = deepklox.megamoe_decode(
        x,
        deepklox.prepack_moe_weights_xe3(w13),
        s13,
        deepklox.prepack_moe_weights_xe3(w2),
        s2,
        ws,
        topk_ids=ids,
        topk_weights=wts,
    )
    ref = reference(x, ids, wts, w13, s13, w2, s2)
    assert rel(out, ref.to(torch.bfloat16)) < TOL


# GLM-5.3-Flash at TP8 (I 256): at most 16 two-unit tasks, so one unit a task;
# M = 2 puts two tokens on one expert. Several 64-column slices, odd ids order.
@pytest.mark.parametrize(
    "m,limit,given_x",
    [(1, None, False), (2, 10.0, False), (1, None, True), (2, None, True)],
)
def test_megamoe_one_unit_tasks(m, limit, given_x):
    """MXFP4 calls with few routed tasks and no shared expert: one unit a task on all sub-groups."""
    h, i, e, k = 4096, 256, 288, 8
    gen = torch.Generator(device=DEV).manual_seed(900 + m)
    w13, s13, w2, s2 = weights(e, h, i, gen)
    x = (torch.randn(m, h, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    ids = torch.stack(
        [torch.randperm(e, device=DEV, generator=gen)[:k] for _ in range(m)]
    ).int()
    if m == 2:
        ids[1, 0] = ids[0, 3]
    wts = torch.rand(m, k, device=DEV, generator=gen)
    ws = deepklox.megamoe_workspace(DEV, h)
    p13, p2 = (
        deepklox.prepack_moe_weights_xe3(w13),
        deepklox.prepack_moe_weights_xe3(w2),
    )
    kw = dict(topk_ids=ids, topk_weights=wts, swiglu_limit=limit)
    if given_x:
        xq, xs = mxfp4_quant(x)
        out = deepklox.megamoe_decode(xq, p13, s13, p2, s2, ws, x_scale=xs, **kw)
    else:
        out = deepklox.megamoe_decode(x, p13, s13, p2, s2, ws, **kw)
    ref = reference(x, ids, wts, w13, s13, w2, s2, None, limit)
    assert rel(out, ref.to(torch.bfloat16)) < TOL
    assert sync_clean(ws)


# GLM-5.x router: sigmoid + e_score_correction_bias, top-8 of 256 experts, weights the unbiased sigmoid of
# the picks renormalized and scaled; selection is on a fixed-point key.
@pytest.mark.parametrize("m", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("limit", [None, 10.0])
@pytest.mark.parametrize("h,i", [(1024, 256), (6144, 256)])
@pytest.mark.parametrize("given_x", [False, True])
def test_megamoe_sigmoid_router(m, limit, h, i, given_x):
    """The block with the sigmoid router matches a reference that selects with fp32 scores."""
    e, k, scale = 256, 8, 2.5
    gen = torch.Generator(device=DEV).manual_seed(3000 + m + h)
    w13, s13, w2, s2 = weights(e, h, i, gen)
    x = (torch.randn(m, h, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    router = (torch.randn(e, h, device=DEV, generator=gen) * 0.04).to(torch.bfloat16)
    # GLM-5.3's e_score_correction_bias: fp32, level 3.7 to 35 over the layers, spread 0.3 to 0.6 in a layer.
    bias = 3.7 + torch.rand(e, device=DEV, generator=gen) * 0.3 + 30.0 * (m % 2)
    ws = deepklox.megamoe_workspace(DEV, h)
    p13, p2 = (
        deepklox.prepack_moe_weights_xe3(w13),
        deepklox.prepack_moe_weights_xe3(w2),
    )
    for _ in range(2):
        if given_x:
            if limit:
                pytest.skip("MXFP4 x takes no swiglu_limit")
            xq, xs = mxfp4_quant(x)
            xargs, xkw = xq, dict(x_scale=xs, router_x=x)
        else:
            xargs, xkw = x, {}
        out = deepklox.megamoe_decode(
            xargs,
            p13,
            s13,
            p2,
            s2,
            ws,
            router_weight=router,
            router_bias=bias,
            routed_scaling_factor=scale,
            swiglu_limit=limit,
            **xkw,
        )
        sig = torch.sigmoid(x.float() @ router.float().T)
        ids = (sig + bias).topk(k, dim=1).indices.int()
        picked = sig.gather(1, ids.long())
        wts = picked / picked.sum(1, keepdim=True) * scale
        ref = reference(x, ids, wts, w13, s13, w2, s2, None, limit).to(torch.bfloat16)
        assert rel(out, ref) < TOL
        assert sync_clean(ws)


# The sigmoid router with expert parallelism: this rank holds experts
# [expert_start, expert_start + 64) of 256; the other picks add nothing, and a
# token with no pick here gets a zero row.
@pytest.mark.parametrize("m", [1, 2, 4, 16])
@pytest.mark.parametrize("rank,all_remote", [(0, False), (3, False), (1, True)])
@pytest.mark.parametrize("given_x", [False, True])
def test_megamoe_sigmoid_router_ep(m, rank, all_remote, given_x):
    """Local picks match the reference; the counters stay clean."""
    h, i, e, k, scale, ep = 1024, 256, 256, 8, 2.5, 4
    n_local = e // ep
    start = rank * n_local
    gen = torch.Generator(device=DEV).manual_seed(4000 + m + rank)
    w13, s13, w2, s2 = weights(n_local, h, i, gen)
    x = (torch.randn(m, h, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    router = (torch.randn(e, h, device=DEV, generator=gen) * 0.04).to(torch.bfloat16)
    bias = 3.7 + torch.rand(e, device=DEV, generator=gen) * 0.3
    if all_remote:
        other = (rank + 1) % ep
        bias[other * n_local : (other + 1) * n_local] += 2.0
    ws = deepklox.megamoe_workspace(DEV, h)
    p13, p2 = (
        deepklox.prepack_moe_weights_xe3(w13),
        deepklox.prepack_moe_weights_xe3(w2),
    )
    for _ in range(2):
        if given_x:
            xq, xs = mxfp4_quant(x)
            xargs, xkw = xq, dict(x_scale=xs, router_x=x)
        else:
            xargs, xkw = x, {}
        out = deepklox.megamoe_decode(
            xargs,
            p13,
            s13,
            p2,
            s2,
            ws,
            router_weight=router,
            router_bias=bias,
            routed_scaling_factor=scale,
            expert_start=start,
            **xkw,
        )
        sig = torch.sigmoid(x.float() @ router.float().T)
        ids = (sig + bias).topk(k, dim=1).indices
        picked = sig.gather(1, ids)
        wts = picked / picked.sum(1, keepdim=True) * scale
        absent = (ids < start) | (ids >= start + n_local)
        if all_remote:
            assert absent.all()
            assert not out.any()
        else:
            ref = reference(
                x,
                (ids - start).masked_fill(absent, 0).int(),
                wts.masked_fill(absent, 0.0),
                w13,
                s13,
                w2,
                s2,
            ).to(torch.bfloat16)
            assert rel(out, ref) < TOL
        assert sync_clean(ws)


# The shared expert (same shape and quantization as the routed ones) is a buffer
# of its own; the token t gets it on the rank with t % shared_mod == shared_rem.
@pytest.mark.parametrize("m", [1, 2, 3, 4, 8, 16])
@pytest.mark.parametrize(
    "h,i,ep,rank",
    [(1024, 256, 1, 0), (1024, 256, 4, 0), (1024, 256, 4, 3), (6144, 512, 8, 5)],
)
def test_megamoe_sigmoid_shared_expert(m, h, i, ep, rank):
    """Local picks plus the shared expert on its tokens match the reference; the other tokens get routed output only."""
    e, k, scale = 256, 8, 2.5
    n_local = e // ep
    start = rank * n_local
    gen = torch.Generator(device=DEV).manual_seed(5100 + m + rank + h)
    w13, s13, w2, s2 = weights(n_local + 1, h, i, gen)  # the last one is shared
    x = (torch.randn(m, h, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    router = (torch.randn(e, h, device=DEV, generator=gen) * 0.04).to(torch.bfloat16)
    bias = 3.7 + torch.rand(e, device=DEV, generator=gen) * 0.3
    ws = deepklox.megamoe_workspace(DEV, h)
    p13 = deepklox.prepack_moe_weights_xe3(w13[:n_local])
    p2 = deepklox.prepack_moe_weights_xe3(w2[:n_local])
    shared = deepklox.megamoe_pack_shared_expert(
        w13[n_local],
        s13[n_local],
        w2[n_local],
        s2[n_local],
        s13[:n_local],
        s2[:n_local],
    )
    for _ in range(2):
        xq, xs = mxfp4_quant(x)
        out = deepklox.megamoe_decode(
            xq,
            p13,
            s13[:n_local],
            p2,
            s2[:n_local],
            ws,
            x_scale=xs,
            router_x=x,
            router_weight=router,
            router_bias=bias,
            routed_scaling_factor=scale,
            expert_start=start,
            shared_mod=ep,
            shared_rem=rank,
            shared_expert=shared,
        )
        sig = torch.sigmoid(x.float() @ router.float().T)
        ids = (sig + bias).topk(k, dim=1).indices
        picked = sig.gather(1, ids)
        wts = picked / picked.sum(1, keepdim=True) * scale
        absent = (ids < start) | (ids >= start + n_local)
        ids = (ids - start).masked_fill(absent, 0).int()
        wts = wts.masked_fill(absent, 0.0)
        own = (torch.arange(m, device=DEV) % ep == rank).float()
        ids = torch.cat(
            [ids, torch.full((m, 1), n_local, dtype=torch.int32, device=DEV)], 1
        )
        wts = torch.cat([wts, own[:, None]], 1)
        ref = reference(x, ids, wts, w13, s13, w2, s2).to(torch.bfloat16)
        assert rel(out, ref) < TOL if ref.any() else not out.any()
        assert sync_clean(ws)


# Every token picks the same 8 experts (their bias wins), so the routed task
# count is known: fewer tasks than work-groups, a full round plus a short
# tail, and a tail of more than half a round.
@pytest.mark.parametrize(
    "i,ep,local_picks",
    [(256, 4, 3), (512, 1, 8), (256, 1, 8)],
    ids=["tail_only", "round_and_tail", "long_tail"],
)
def test_megamoe_sigmoid_shared_task_rounds(i, ep, local_picks):
    m, h, e, k, scale, rank = 4, 1024, 256, 8, 2.5, 0
    n_local = e // ep
    gen = torch.Generator(device=DEV).manual_seed(5300 + i + ep)
    w13, s13, w2, s2 = weights(n_local + 1, h, i, gen)  # the last one is shared
    router = (torch.randn(e, h, device=DEV, generator=gen) * 0.04).to(torch.bfloat16)
    picks = list(range(1, 1 + local_picks)) + list(
        range(n_local + 1, n_local + 1 + k - local_picks)
    )
    bias = torch.full((e,), 3.7, device=DEV)
    bias[picks] += 2.0
    ws = deepklox.megamoe_workspace(DEV, h)
    p13 = deepklox.prepack_moe_weights_xe3(w13[:n_local])
    p2 = deepklox.prepack_moe_weights_xe3(w2[:n_local])
    shared = deepklox.megamoe_pack_shared_expert(
        w13[n_local],
        s13[n_local],
        w2[n_local],
        s2[n_local],
        s13[:n_local],
        s2[:n_local],
    )
    for _ in range(3):
        x = (torch.randn(m, h, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
        xq, xs = mxfp4_quant(x)
        out = deepklox.megamoe_decode(
            xq,
            p13,
            s13[:n_local],
            p2,
            s2[:n_local],
            ws,
            x_scale=xs,
            router_x=x,
            router_weight=router,
            router_bias=bias,
            routed_scaling_factor=scale,
            shared_mod=ep,
            shared_rem=rank,
            shared_expert=shared,
        )
        sig = torch.sigmoid(x.float() @ router.float().T)
        ids = (sig + bias).topk(k, dim=1).indices
        assert sorted(ids[0].tolist()) == picks
        picked = sig.gather(1, ids)
        wts = picked / picked.sum(1, keepdim=True) * scale
        absent = ids >= n_local
        ids = ids.masked_fill(absent, 0).int()
        wts = wts.masked_fill(absent, 0.0)
        own = (torch.arange(m, device=DEV) % ep == rank).float()
        ids = torch.cat(
            [ids, torch.full((m, 1), n_local, dtype=torch.int32, device=DEV)], 1
        )
        wts = torch.cat([wts, own[:, None]], 1)
        ref = reference(x, ids, wts, w13, s13, w2, s2).to(torch.bfloat16)
        assert rel(out, ref) < TOL
        assert sync_clean(ws)


@pytest.mark.parametrize(
    "kw,ok",
    [
        # GLM-5.3 block: sigmoid router, MXFP4 x, MXFP4 shared expert of the routed size.
        (dict(num_experts=256, shared="mxfp4", shared_intermediate=256), True),
        # An EP rank: a part of the experts.
        (dict(num_experts=32, shared="mxfp4", shared_intermediate=256), True),
        (dict(num_experts=0, shared="mxfp4", shared_intermediate=256), False),
        (dict(num_experts=257, shared="mxfp4", shared_intermediate=256), False),
        (dict(num_experts=256, shared="mxfp4", shared_intermediate=512), False),
        (dict(num_experts=256), True),
        (dict(num_experts=256, swiglu_limit=10.0), False),
        (dict(num_experts=256, swiglu_limit=10.0, quantized_x=False), True),
        (dict(num_experts=256, shared="mxfp8", shared_intermediate=256), False),
        (
            dict(
                num_experts=256,
                shared="bf16",
                shared_intermediate=256,
                quantized_x=False,
            ),
            False,
        ),
        (
            dict(
                num_experts=256,
                shared="bf16_gated",
                shared_intermediate=256,
                quantized_x=False,
            ),
            False,
        ),
        (dict(num_experts=256, top_k=6), False),
    ],
)
def test_megamoe_supported_sigmoid(kw, ok):
    """The sigmoid router with MXFP4 x: shared expert, EP ranks and the limits."""
    args = dict(
        top_k=8, hidden=1024, intermediate=256, router=True, router_scoring="sigmoid"
    )
    args.update(kw)
    args.setdefault("quantized_x", True)
    assert deepklox.megamoe_supported(**args)[0] == ok


def test_check_router_bias():
    """A bias within the key's range passes whatever its level; a wider spread raises."""
    deepklox.check_router_bias(torch.full((256,), 34.6, device=DEV))
    deepklox.check_router_bias(3.7 + torch.rand(256, device=DEV) * 0.5)
    bad = torch.zeros(256, device=DEV)
    bad[5] = 12.0
    with pytest.raises(ValueError):
        deepklox.check_router_bias(bad)
    with pytest.raises(ValueError):
        deepklox.check_router_bias(bad.view(1, -1))


@pytest.mark.parametrize("shared_mod,rank", [(0, 0), (64, 0), (64, 7)])
def test_megamoe_sigmoid_one_token_repeated(shared_mod, rank):
    """One token with few or no picks on this rank: many calls neither hang nor leave counters set."""
    h, i, e, ep = 1024, 256, 256, 64
    n_local = e // ep
    start = 11 * n_local
    gen = torch.Generator(device=DEV).manual_seed(6000 + rank)
    w13, s13, w2, s2 = weights(n_local + 1, h, i, gen)
    x = (torch.randn(1, h, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    router = (torch.randn(e, h, device=DEV, generator=gen) * 0.04).to(torch.bfloat16)
    bias = 3.7 + torch.rand(e, device=DEV, generator=gen) * 0.3
    ws = deepklox.megamoe_workspace(DEV, h)
    p13 = deepklox.prepack_moe_weights_xe3(w13[:n_local])
    p2 = deepklox.prepack_moe_weights_xe3(w2[:n_local])
    shared = (
        deepklox.megamoe_pack_shared_expert(
            w13[n_local],
            s13[n_local],
            w2[n_local],
            s2[n_local],
            s13[:n_local],
            s2[:n_local],
        )
        if shared_mod
        else None
    )
    xq, xs = mxfp4_quant(x)
    first = None
    for _ in range(100):
        out = deepklox.megamoe_decode(
            xq,
            p13,
            s13[:n_local],
            p2,
            s2[:n_local],
            ws,
            x_scale=xs,
            router_x=x,
            router_weight=router,
            router_bias=bias,
            expert_start=start,
            shared_mod=shared_mod,
            shared_rem=rank,
            shared_expert=shared,
        )
        assert sync_clean(ws)
        first = out if first is None else first
        # The slice contributions add up in an unspecified order.
        assert rel(out, first) < TOL if first.any() else not out.any()


def test_megamoe_sigmoid_shared_strided_scales():
    """Routed scales that are an expert-strided view, and swiglu_limit = 0: the shared expert is the same."""
    h, i, e, ep, rank, m, k, scale = 1024, 256, 256, 4, 0, 3, 8, 2.5
    n_local = e // ep
    gen = torch.Generator(device=DEV).manual_seed(8100)
    w13, s13, w2, s2 = weights(n_local + 1, h, i, gen)
    x = (torch.randn(m, h, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    router = (torch.randn(e, h, device=DEV, generator=gen) * 0.04).to(torch.bfloat16)
    bias = 3.7 + torch.rand(e, device=DEV, generator=gen) * 0.3
    ws = deepklox.megamoe_workspace(DEV, h)
    p13 = deepklox.prepack_moe_weights_xe3(w13[:n_local])
    p2 = deepklox.prepack_moe_weights_xe3(w2[:n_local])

    def every_other(t):
        # The same experts, each followed by a gap: stride(0) is twice the expert size.
        wide = torch.zeros(2 * t.shape[0], *t.shape[1:], dtype=t.dtype, device=DEV)
        wide[::2] = t
        return wide[::2]

    r13, r2 = every_other(s13[:n_local]), every_other(s2[:n_local])
    assert r13.stride(0) == 2 * s13[:1].stride(0)
    shared = deepklox.megamoe_pack_shared_expert(
        w13[n_local], s13[n_local], w2[n_local], s2[n_local], r13, r2
    )
    xq, xs = mxfp4_quant(x)
    out = deepklox.megamoe_decode(
        xq,
        p13,
        r13,
        p2,
        r2,
        ws,
        x_scale=xs,
        router_x=x,
        router_weight=router,
        router_bias=bias,
        routed_scaling_factor=scale,
        swiglu_limit=0.0,
        shared_mod=ep,
        shared_rem=rank,
        shared_expert=shared,
    )
    sig = torch.sigmoid(x.float() @ router.float().T)
    ids = (sig + bias).topk(k, dim=1).indices
    picked = sig.gather(1, ids)
    wts = picked / picked.sum(1, keepdim=True) * scale
    absent = ids >= n_local
    ids = ids.masked_fill(absent, 0).int()
    wts = wts.masked_fill(absent, 0.0)
    own = (torch.arange(m, device=DEV) % ep == rank).float()
    ids = torch.cat(
        [ids, torch.full((m, 1), n_local, dtype=torch.int32, device=DEV)], 1
    )
    wts = torch.cat([wts, own[:, None]], 1)
    ref = reference(x, ids, wts, w13, s13, w2, s2).to(torch.bfloat16)
    assert rel(out, ref) < TOL
    assert sync_clean(ws)


def test_megamoe_kernel_check():
    """Every kernel instance compiles without register spill, with the expected register file."""
    rows = deepklox.megamoe_kernel_check()
    assert rows and all(r["ok"] for r in rows), [r for r in rows if not r["ok"]]


def test_megamoe_workspace_across_token_counts():
    """One workspace serves the 8- and 16-token kernels in any order."""
    h, i, e, k = 512, 128, 32, 6
    gen = torch.Generator(device=DEV).manual_seed(7)
    w13, s13, w2, s2 = weights(e, h, i, gen)
    p13, p2 = (
        deepklox.prepack_moe_weights_xe3(w13),
        deepklox.prepack_moe_weights_xe3(w2),
    )
    ws = deepklox.megamoe_workspace(DEV, h)
    for m in (1, 9, 3, 16, 8):
        x = (torch.randn(m, h, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
        ids = torch.stack(
            [torch.randperm(e, device=DEV, generator=gen)[:k] for _ in range(m)]
        ).int()
        wts = torch.rand(m, k, device=DEV, generator=gen)
        out = deepklox.megamoe_decode(
            x, p13, s13, p2, s2, ws, topk_ids=ids, topk_weights=wts
        )
        ref = reference(x, ids, wts, w13, s13, w2, s2)
        assert rel(out, ref.to(torch.bfloat16)) < TOL, m


def sync_clean(ws):
    """Counters, ready[], done[] and the expert masks are zero after a call."""
    return not (ws.sync[: 6 + 2 * 16].any() or ws.sync[4096 : 4096 + 16 + 1024].any())


@pytest.mark.parametrize(
    "m,e,k,hot",
    [
        (16, 4, 2, False),
        (12, 8, 2, False),
        (16, 16, 16, False),
        (16, 8, 1, True),
        (9, 8, 3, True),
    ],
)
def test_megamoe_crowded_experts(m, e, k, hot):
    """More than 8 tokens on one expert: the expert's second group."""
    h, i = 1024, 512
    gen = torch.Generator(device=DEV).manual_seed(900 + m * e + k)
    w13, s13, w2, s2 = weights(e, h, i, gen)
    x = (torch.randn(m, h, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    if hot:
        ids = torch.arange(k, device=DEV).repeat(m, 1).int()
    else:
        ids = torch.stack(
            [torch.randperm(e, device=DEV, generator=gen)[:k] for _ in range(m)]
        ).int()
    wts = torch.rand(m, k, device=DEV, generator=gen)
    p13, p2 = (
        deepklox.prepack_moe_weights_xe3(w13),
        deepklox.prepack_moe_weights_xe3(w2),
    )
    ws = deepklox.megamoe_workspace(DEV, h)
    ref = reference(x, ids, wts, w13, s13, w2, s2).to(torch.bfloat16)
    for _ in range(2):
        out = deepklox.megamoe_decode(
            x, p13, s13, p2, s2, ws, topk_ids=ids, topk_weights=wts
        )
        assert rel(out, ref) < TOL
        assert sync_clean(ws)


@pytest.mark.parametrize("m", [1, 2, 4])
def test_megamoe_absent_ids(m):
    """An id < 0 (another rank's expert) adds nothing, even if expert 0 (computed in
    its place) gives NaN. I 320: tasks with an absent and a local unit."""
    h, i, e = 1024, 320, 8
    gen = torch.Generator(device=DEV).manual_seed(950 + m)
    w13, s13, w2, s2 = weights(e, h, i, gen)
    x = (torch.randn(m, h, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    ids = torch.tensor([[3, 5, 6]] * m, dtype=torch.int32, device=DEV)
    ids[m - 1] = torch.tensor([3, -1, 6], dtype=torch.int32)
    if m > 1:
        ids[0] = torch.tensor([-1, 5, -1], dtype=torch.int32)
    wts = torch.rand(m, 3, device=DEV, generator=gen)
    p13, p2 = (
        deepklox.prepack_moe_weights_xe3(w13),
        deepklox.prepack_moe_weights_xe3(w2),
    )
    ws = deepklox.megamoe_workspace(DEV, h)
    absent = ids < 0
    ref = reference(
        x, ids.masked_fill(absent, 0), wts.masked_fill(absent, 0.0), w13, s13, w2, s2
    ).to(torch.bfloat16)
    s2_nan = s2.clone()
    s2_nan[0] = 255  # e8m0 NaN; expert 0 is no token's local expert
    for _ in range(2):
        out = deepklox.megamoe_decode(
            x, p13, s13, p2, s2_nan, ws, topk_ids=ids, topk_weights=wts
        )
        assert rel(out, ref) < TOL
        assert sync_clean(ws)


@pytest.mark.parametrize("m", [2, 4])
def test_megamoe_token_without_a_local_expert(m):
    """A token whose ids are all of other ranks (-1) gives a zero output."""
    h, i, e = 1024, 512, 8
    gen = torch.Generator(device=DEV).manual_seed(960)
    w13, s13, w2, s2 = weights(e, h, i, gen)
    x = (torch.randn(m, h, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    ids = torch.tensor(
        [[3, 5, 6], [-1, -1, -1], [1, 4, 7], [-1, 2, -1]], dtype=torch.int32, device=DEV
    )[:m]
    wts = torch.rand(m, 3, device=DEV, generator=gen)
    p13, p2 = (
        deepklox.prepack_moe_weights_xe3(w13),
        deepklox.prepack_moe_weights_xe3(w2),
    )
    ws = deepklox.megamoe_workspace(DEV, h)
    absent = ids < 0
    ref = reference(
        x, ids.masked_fill(absent, 0), wts.masked_fill(absent, 0.0), w13, s13, w2, s2
    ).to(torch.bfloat16)
    for _ in range(2):
        out = deepklox.megamoe_decode(
            x, p13, s13, p2, s2, ws, topk_ids=ids, topk_weights=wts
        )
        assert rel(out, ref) < TOL
        assert not out[1].any()
        assert sync_clean(ws)


@pytest.mark.parametrize("kind", ["mxfp4", "mxfp4_given_x", "bf16"])
@pytest.mark.parametrize("ids_row", [[3, -1, 5, -1, 6, -1], [-1] * 6])
def test_megamoe_one_token_ids_of_other_ranks(kind, ids_row):
    """One token with ids of other ranks (-1): only the local pairs are tasks; none gives zero."""
    h, i, e = 1024, 256, 8
    gen = torch.Generator(device=DEV).manual_seed(970)
    x = (torch.randn(1, h, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    ids = torch.tensor([ids_row], dtype=torch.int32, device=DEV)
    wts = torch.rand(1, len(ids_row), device=DEV, generator=gen)
    absent = ids < 0
    ws = deepklox.megamoe_workspace(DEV, h)
    kw = dict(topk_ids=ids, topk_weights=wts)
    if kind == "bf16":
        w13 = (torch.randn(e, 2 * i, h, device=DEV, generator=gen) * 0.03).to(
            torch.bfloat16
        )
        w2 = (torch.randn(e, h, i, device=DEV, generator=gen) * 0.03).to(torch.bfloat16)
        ref = reference_w16(
            x, ids.masked_fill(absent, 0), wts.masked_fill(absent, 0.0), w13, w2
        ).to(torch.bfloat16)
        args = (x, prepack_kn(w13), None, prepack_kn(w2), None, ws)
        tol = 1e-2
    else:
        w13, s13, w2, s2 = weights(e, h, i, gen)
        ref = reference(
            x,
            ids.masked_fill(absent, 0),
            wts.masked_fill(absent, 0.0),
            w13,
            s13,
            w2,
            s2,
        ).to(torch.bfloat16)
        p13, p2 = (
            deepklox.prepack_moe_weights_xe3(w13),
            deepklox.prepack_moe_weights_xe3(w2),
        )
        if kind == "mxfp4_given_x":
            xq, xs = mxfp4_quant(x)
            args, kw["x_scale"] = (xq, p13, s13, p2, s2, ws), xs
        else:
            args = (x, p13, s13, p2, s2, ws)
        tol = TOL
    for _ in range(2):
        out = deepklox.megamoe_decode(*args, **kw)
        if absent.all():
            assert not out.any()
        else:
            assert rel(out, ref) < tol
        assert sync_clean(ws)


@pytest.mark.parametrize("m,limit", [(1, 0.5), (8, 0.5), (4, 10.0), (16, 0.5)])
def test_megamoe_swiglu_limit(m, limit):
    """GLM-5.3-Flash shape: 288 experts top-8, H 4096, I 512, ungated shared expert, swiglu_limit."""
    h, i, e, k, isz = 4096, 512, 288, 8, 512
    gen = torch.Generator(device=DEV).manual_seed(500 + m)
    w13, s13, w2, s2 = weights(e, h, i, gen)
    x = (torch.randn(m, h, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    ids = torch.stack(
        [torch.randperm(e, device=DEV, generator=gen)[:k] for _ in range(m)]
    ).int()
    wts = torch.rand(m, k, device=DEV, generator=gen)
    gate_up = (torch.randn(2 * isz, h, device=DEV, generator=gen) * 0.02).to(
        torch.bfloat16
    )
    down = (torch.randn(h, isz, device=DEV, generator=gen) * 0.05).to(torch.bfloat16)
    ws = deepklox.megamoe_workspace(DEV, h, isz)
    p13, p2 = (
        deepklox.prepack_moe_weights_xe3(w13),
        deepklox.prepack_moe_weights_xe3(w2),
    )

    def call(lim):
        return deepklox.megamoe_decode(
            x,
            p13,
            s13,
            p2,
            s2,
            ws,
            topk_ids=ids,
            topk_weights=wts,
            shared_gate_up=gate_up,
            shared_down=down,
            swiglu_limit=lim,
        )

    out = call(limit)
    ref = reference(x, ids, wts, w13, s13, w2, s2, (gate_up, down, None), limit)
    assert rel(out, ref.to(torch.bfloat16)) < TOL
    if limit < 1.0:
        # The limit must bind here, or the test proves nothing.
        free = reference(x, ids, wts, w13, s13, w2, s2, (gate_up, down, None))
        assert rel(free, ref) > 10 * TOL
    # 0 disables the limit like None; fp32 atomics leave the last bits run-dependent.
    assert rel(call(None), call(0.0)) < 1e-3


def mxfp8_qdq(v):
    """Rows of v to MXFP8 and back, as per-token-group fp8 quant with e8m0 scales does."""
    g = v.float().unflatten(-1, (-1, 32))
    amax = g.abs().amax(-1, keepdim=True).clamp(min=1e-10)
    s = torch.exp2(
        torch.ceil(torch.log2(torch.clamp(amax / 448.0, min=1.0 / (448.0 * 512.0))))
    )
    return ((g / s).to(torch.float8_e4m3fn).float() * s).flatten(-2)


def mxfp8_weight(n, k, gen):
    """Random finite e4m3 [n, k] codes and e8m0 [n, k / 32] scales, and the dequantized weight."""
    codes = torch.randint(0, 256, (n, k), dtype=torch.uint8, device=DEV, generator=gen)
    codes[(codes & 0x7F) == 0x7F] = 0x7E
    scales = torch.randint(
        112, 118, (n, k // 32), dtype=torch.uint8, device=DEV, generator=gen
    )
    deq = codes.view(torch.float8_e4m3fn).float() * torch.exp2(
        scales.float() - 127
    ).repeat_interleave(32, -1)
    return codes, scales, deq


@pytest.mark.parametrize(
    "m,limit,k_major",
    [
        (1, 10.0, True),
        (8, 10.0, True),
        (13, 10.0, True),
        (16, 10.0, True),
        (4, None, False),
        (8, 10.0, False),
    ],
)
def test_megamoe_mxfp8_shared(m, limit, k_major):
    """GLM-5.3-Flash: MXFP4 routed experts plus an ungated MXFP8 (W8A8) shared expert, swiglu_limit."""
    h, i, e, k, isz = 4096, 512, 288, 8, 512
    gen = torch.Generator(device=DEV).manual_seed(700 + m)
    w13, s13, w2, s2 = weights(e, h, i, gen)
    x = (torch.randn(m, h, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    ids = torch.stack(
        [torch.randperm(e, device=DEV, generator=gen)[:k] for _ in range(m)]
    ).int()
    wts = torch.rand(m, k, device=DEV, generator=gen)
    gu_q, gu_s, gu_w = mxfp8_weight(2 * isz, h, gen)
    dn_q, dn_s, dn_w = mxfp8_weight(h, isz, gen)
    if k_major:
        # vLLM's layout: [N, K/32] views of [K/32, N] storage.
        gu_s, dn_s = gu_s.t().contiguous().t(), dn_s.t().contiguous().t()
    ws = deepklox.megamoe_workspace(DEV, h, isz)
    out = deepklox.megamoe_decode(
        x,
        deepklox.prepack_moe_weights_xe3(w13),
        s13,
        deepklox.prepack_moe_weights_xe3(w2),
        s2,
        ws,
        topk_ids=ids,
        topk_weights=wts,
        shared_gate_up=gu_q.view(torch.float8_e4m3fn),
        shared_down=dn_q.view(torch.float8_e4m3fn),
        shared_gate_up_scale=gu_s.view(torch.float8_e8m0fnu),
        shared_down_scale=dn_s.view(torch.float8_e8m0fnu),
        swiglu_limit=limit,
    )
    ref = reference(x, ids, wts, w13, s13, w2, s2, limit=limit).double().cpu()
    gu = mxfp8_qdq(x).double().cpu() @ gu_w.double().cpu().t()
    act = silu_mul(gu[:, :isz], gu[:, isz:], limit).to(torch.bfloat16)
    ref += mxfp8_qdq(act).double() @ dn_w.double().cpu().t()
    assert rel(out, ref.float().to(DEV).to(torch.bfloat16)) < TOL


def test_megamoe_repeat_and_graph():
    """Back-to-back calls and a graph replay reuse the self-resetting workspaces."""
    h, i, e, k, m = 1024, 512, 64, 4, 4
    gen = torch.Generator(device=DEV).manual_seed(7)
    w13, s13, w2, s2 = weights(e, h, i, gen)
    p13, p2 = (
        deepklox.prepack_moe_weights_xe3(w13),
        deepklox.prepack_moe_weights_xe3(w2),
    )
    x = (torch.randn(m, h, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    ids = torch.stack(
        [torch.randperm(e, device=DEV, generator=gen)[:k] for _ in range(m)]
    ).int()
    wts = torch.rand(m, k, device=DEV, generator=gen)
    ws = deepklox.megamoe_workspace(DEV, h)

    def run(o):
        return deepklox.megamoe_decode(
            x, p13, s13, p2, s2, ws, topk_ids=ids, topk_weights=wts, out=o
        )

    first = run(None).clone()
    for _ in range(3):
        assert rel(run(None), first) < 1e-4
    o = torch.empty_like(x)
    s = torch.xpu.Stream()
    s.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(s):
        run(o)
        torch.xpu.synchronize()
        g = torch.xpu.XPUGraph()
        with torch.xpu.graph(g):
            run(o)
    torch.xpu.current_stream().wait_stream(s)
    g.replay()
    torch.xpu.synchronize()
    assert rel(o, first) < 1e-4


def test_megamoe_needs_routing():
    """Without router_weight, logits or topk_ids there is nothing to route by."""
    h, i, e = 512, 128, 16
    gen = torch.Generator(device=DEV).manual_seed(3)
    w13, s13, w2, s2 = weights(e, h, i, gen)
    x = torch.zeros(1, h, dtype=torch.bfloat16, device=DEV)
    ws = deepklox.megamoe_workspace(DEV, h)
    with pytest.raises(ValueError):
        deepklox.megamoe_decode(
            x,
            deepklox.prepack_moe_weights_xe3(w13),
            s13,
            deepklox.prepack_moe_weights_xe3(w2),
            s2,
            ws,
        )


@pytest.mark.parametrize(
    "kw",
    [
        dict(
            num_experts=512,
            top_k=10,
            hidden=2560,
            intermediate=320,
            router=True,
            shared="bf16_gated",
            shared_intermediate=320,
            num_tokens=16,
        ),
        dict(
            num_experts=288,
            top_k=8,
            hidden=4096,
            intermediate=512,
            shared="mxfp8",
            shared_intermediate=512,
            swiglu_limit=10.0,
            num_tokens=8,
        ),
        dict(num_experts=384, top_k=6, hidden=5120, intermediate=576),
        dict(
            num_experts=384,
            top_k=6,
            hidden=5120,
            intermediate=576,
            shared="mxfp8",
            shared_intermediate=576,
            swiglu_limit=10.0,
            num_tokens=8,
        ),
        dict(
            num_experts=384,
            top_k=6,
            hidden=5120,
            intermediate=576,
            router=True,
            router_scoring="sqrtsoftplus",
            shared="mxfp8",
            shared_intermediate=576,
            swiglu_limit=10.0,
            num_tokens=16,
        ),
        dict(
            num_experts=256,
            top_k=6,
            hidden=4096,
            intermediate=512,
            router=True,
            router_scoring="sqrtsoftplus",
            shared="mxfp8",
            shared_intermediate=512,
            swiglu_limit=10.0,
            num_tokens=16,
        ),
        dict(
            num_experts=512, top_k=10, hidden=2560, intermediate=320, quantized_x=True
        ),
    ],
)
def test_megamoe_supported(kw):
    """The served configurations are reported as supported."""
    ok, reason = deepklox.megamoe_supported(**kw)
    assert ok, reason


def test_megamoe_supported_matches_the_kernel():
    """Rejected configurations are rejected by the call as well."""
    h, i, e, k, m = 512, 128, 16, 2, 2
    gen = torch.Generator(device=DEV).manual_seed(11)
    w13, s13, w2, s2 = weights(e, h, i, gen)
    p13, p2 = (
        deepklox.prepack_moe_weights_xe3(w13),
        deepklox.prepack_moe_weights_xe3(w2),
    )
    x = (torch.randn(m, h, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    ids = torch.stack(
        [torch.randperm(e, device=DEV, generator=gen)[:k] for _ in range(m)]
    ).int()
    wts = torch.rand(m, k, device=DEV, generator=gen)
    ws = deepklox.megamoe_workspace(DEV, h)
    # In-kernel router with 16 experts.
    ok, _ = deepklox.megamoe_supported(e, k, h, i, router=True)
    assert not ok
    with pytest.raises(RuntimeError):
        deepklox.megamoe_decode(
            x,
            p13,
            s13,
            p2,
            s2,
            ws,
            router_weight=torch.zeros(e, h, dtype=torch.bfloat16, device=DEV),
        )
    # More experts than the expert table holds.
    ok, _ = deepklox.megamoe_supported(1025, k, h, i)
    assert not ok
    # Too many tokens.
    big = deepklox.MEGAMOE_MAX_TOKENS + 1
    ok, _ = deepklox.megamoe_supported(e, k, h, i, num_tokens=big)
    assert not ok
    xb = x.repeat(big, 1)[:big]
    with pytest.raises(RuntimeError):
        deepklox.megamoe_decode(
            xb,
            p13,
            s13,
            p2,
            s2,
            ws,
            topk_ids=ids.repeat(big, 1)[:big],
            topk_weights=wts.repeat(big, 1)[:big],
        )
    # A supported one runs.
    ok, reason = deepklox.megamoe_supported(e, k, h, i, num_tokens=m)
    assert ok, reason
    deepklox.megamoe_decode(x, p13, s13, p2, s2, ws, topk_ids=ids, topk_weights=wts)


def prepack_kn(w):
    """Checkpoint [E, N, K] BF16 / FP16 / e4m3 weights as the Xe3 grouped GEMM's DPAS B image of [E, K, N]
    (2 K atoms a group), as XpuFusedMoe prepacks them."""
    kn = w.transpose(1, 2).contiguous()
    e, k, n = kn.shape
    p = 4 // kn.element_size()
    return (
        kn.view(torch.int16 if p == 2 else torch.uint8)
        .view(e, k // (16 * p), 2, 8, p, n // 16, 16)
        .permute(0, 1, 5, 2, 3, 6, 4)
        .contiguous()
        .view(e, k, n)
        .view(w.dtype)
    )


def reference_w16(x, ids, wts, w13, w2, limit=None):
    """16-bit routed experts: fp32 GEMMs, gate / up and the activation rounded to x's type."""
    dt, xf = x.dtype, x.double().cpu()
    y = torch.zeros(x.shape, dtype=torch.float64)
    i = w13.shape[1] // 2
    for t in range(x.shape[0]):
        for e, wk in zip(ids[t].tolist(), wts[t].tolist()):
            if e < 0:
                continue
            gu = (w13[e].double().cpu() @ xf[t]).to(dt).double()
            g, u = gu[:i], gu[i:]
            if limit:
                g, u = g.clamp(max=limit), u.clamp(-limit, limit)
            act = (torch.nn.functional.silu(g).to(dt).double() * u).to(dt).double()
            y[t] += wk * (w2[e].double().cpu() @ act)
    return y.to(x.device)


@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "m,e,k,h,i,hot,limit",
    [
        (1, 64, 8, 1024, 256, False, None),
        (3, 64, 8, 1024, 288, False, None),
        (4, 32, 8, 2560, 320, False, None),
        (4, 16, 4, 512, 128, True, None),
        (4, 1, 1, 512, 128, False, None),
        (4, 32, 8, 1024, 256, False, 10.0),
        # Fewer tasks than work-groups: one unit a task (32 or 16 columns).
        (1, 64, 8, 1024, 64, False, None),
        (3, 64, 8, 1024, 64, False, None),
        (2, 64, 8, 1024, 64, False, None),
        (1, 64, 6, 1024, 384, False, None),
        (2, 64, 8, 2048, 64, True, 10.0),
        (2, 64, 4, 1024, 64, False, None),
        (4, 16, 2, 512, 64, True, None),
    ],
)
def test_megamoe_w16_routed(dt, m, e, k, h, i, hot, limit):
    """BF16 / FP16 routed experts with caller top-k, M <= 4."""
    gen = torch.Generator(device=DEV).manual_seed(1200 + m * e + i)
    w13 = (torch.randn(e, 2 * i, h, device=DEV, generator=gen) * 0.03).to(dt)
    w2 = (torch.randn(e, h, i, device=DEV, generator=gen) * 0.03).to(dt)
    x = (torch.randn(m, h, device=DEV, generator=gen) * 0.5).to(dt)
    if hot:
        ids = torch.arange(k, device=DEV).repeat(m, 1).int()
    else:
        ids = torch.stack(
            [torch.randperm(e, device=DEV, generator=gen)[:k] for _ in range(m)]
        ).int()
    wts = torch.rand(m, k, device=DEV, generator=gen)
    ws = deepklox.megamoe_workspace(DEV, h)
    p13, p2 = prepack_kn(w13), prepack_kn(w2)
    ref = reference_w16(x, ids, wts, w13, w2, limit).to(dt)
    for _ in range(2):
        out = deepklox.megamoe_decode(
            x,
            p13,
            None,
            p2,
            None,
            ws,
            topk_ids=ids,
            topk_weights=wts,
            swiglu_limit=limit,
        )
        assert out.dtype == dt
        assert rel(out, ref) < (1e-2 if dt == torch.bfloat16 else 2e-3)
        assert sync_clean(ws)


@pytest.mark.parametrize("m", [1, 4])
def test_megamoe_w16_block(m):
    """BF16 routed experts with the in-kernel router and the BF16 gated shared expert."""
    dt, e, k, h, i, isz = torch.bfloat16, 512, 10, 2560, 320, 320
    gen = torch.Generator(device=DEV).manual_seed(1300 + m)

    def bf(*s, sc):
        return (torch.randn(*s, device=DEV, generator=gen) * sc).to(dt)

    w13, w2 = bf(e, 2 * i, h, sc=0.03), bf(e, h, i, sc=0.03)
    router, gate_up, down, gate = (
        bf(e, h, sc=0.04),
        bf(2 * isz, h, sc=0.02),
        bf(h, isz, sc=0.05),
        bf(h, sc=0.02),
    )
    x = bf(m, h, sc=0.5)
    logits = (x.float() @ router.float().t()).to(dt).float()
    ids = torch.sort(logits, dim=-1, descending=True, stable=True).indices[:, :k].int()
    wts = torch.softmax(logits.gather(-1, ids.long()), -1)
    ref = reference_w16(x, ids, wts, w13, w2)
    s = x.double().cpu() @ gate_up.double().cpu().t()
    sg, su = s[:, :isz].to(dt).double(), s[:, isz:].to(dt).double()
    act = (torch.nn.functional.silu(sg).to(dt).double() * su).to(dt).double()
    g = torch.sigmoid(x.double().cpu() @ gate.double().cpu()).unsqueeze(-1)
    ref = (ref.cpu() + g * (act @ down.double().cpu().t())).to(DEV).to(dt)
    ws = deepklox.megamoe_workspace(DEV, h, isz)
    out = deepklox.megamoe_decode(
        x,
        prepack_kn(w13),
        None,
        prepack_kn(w2),
        None,
        ws,
        router_weight=router,
        shared_gate_up=gate_up,
        shared_down=down,
        shared_gate=gate,
    )
    assert rel(out, ref) < 1e-2
    assert sync_clean(ws)


@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16])
def test_megamoe_workers_must_run_at_the_same_time(dt, monkeypatch):
    """More persistent work-groups than can run at the same time are refused; fewer run."""
    m, e, k, h, i = 1, 64, 8, 1024, 256
    gen = torch.Generator(device=DEV).manual_seed(1400)
    w13 = (torch.randn(e, 2 * i, h, device=DEV, generator=gen) * 0.03).to(dt)
    w2 = (torch.randn(e, h, i, device=DEV, generator=gen) * 0.03).to(dt)
    x = (torch.randn(m, h, device=DEV, generator=gen) * 0.5).to(dt)
    ids = torch.randperm(e, device=DEV, generator=gen)[:k].int().unsqueeze(0)
    wts = torch.rand(m, k, device=DEV, generator=gen)
    ws = deepklox.megamoe_workspace(DEV, h)
    p13, p2 = prepack_kn(w13), prepack_kn(w2)
    ref = reference_w16(x, ids, wts, w13, w2).to(dt)
    real = torch.ops.deepklox.megamoe_decode
    workers = 12

    def with_workers(*args):
        return real(*args[:12], workers, *args[13:])

    monkeypatch.setattr(torch.ops.deepklox, "megamoe_decode", with_workers)
    out = deepklox.megamoe_decode(
        x, p13, None, p2, None, ws, topk_ids=ids, topk_weights=wts
    )
    assert rel(out, ref) < (1e-2 if dt == torch.bfloat16 else 2e-3)
    assert sync_clean(ws)
    workers = 1000
    with pytest.raises(RuntimeError, match="cannot all run at the same time"):
        deepklox.megamoe_decode(
            x, p13, None, p2, None, ws, topk_ids=ids, topk_weights=wts
        )


def test_megamoe_w16_rejects_odd_w13_width():
    """A W16 w13 whose last dimension is not 2 I would be read with the wrong strides."""
    e, h, i = 2, 64, 32
    w13 = torch.zeros(e, h, 2 * i + 1, device=DEV, dtype=torch.bfloat16)
    w2 = torch.zeros(e, i, h, device=DEV, dtype=torch.bfloat16)
    x = torch.zeros(1, h, device=DEV, dtype=torch.bfloat16)
    ids = torch.zeros(1, 1, device=DEV, dtype=torch.int32)
    wts = torch.ones(1, 1, device=DEV)
    ws = deepklox.megamoe_workspace(DEV, h)
    with pytest.raises(RuntimeError):
        deepklox.megamoe_decode(
            x, w13, None, w2, None, ws, topk_ids=ids, topk_weights=wts
        )


def test_megamoe_fp16_limit_is_not_rounded_to_bf16():
    """Gate and up sit far above the limit, so the result follows the limit exactly."""
    dt, m, e, h, i = torch.float16, 1, 8, 1024, 64
    limit = 1.00390625  # fp16 1 + 2**-8; bf16 rounds it to 1.0
    gen = torch.Generator(device=DEV).manual_seed(1500)
    w13 = torch.full((e, 2 * i, h), 8.0 / h, device=DEV).to(dt)
    w2 = (torch.randn(e, h, i, device=DEV, generator=gen) * 0.03).to(dt)
    x = torch.ones(m, h, device=DEV, dtype=dt)
    ids = torch.tensor([[1, 5]], device=DEV, dtype=torch.int32)
    wts = torch.tensor([[0.6, 0.4]], device=DEV)
    ws = deepklox.megamoe_workspace(DEV, h)
    ref = reference_w16(x, ids, wts, w13, w2, limit).to(dt)
    out = deepklox.megamoe_decode(
        x,
        prepack_kn(w13),
        None,
        prepack_kn(w2),
        None,
        ws,
        topk_ids=ids,
        topk_weights=wts,
        swiglu_limit=limit,
    )
    assert rel(out, ref) < 2e-3


@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16])
def test_megamoe_w16_ids_of_other_ranks(dt):
    """Expert parallelism: ids of experts on other ranks are -1 and add nothing; a token without a local expert gives 0."""
    m, e, k, h, i = 4, 16, 6, 1024, 256
    gen = torch.Generator(device=DEV).manual_seed(1600)
    w13 = (torch.randn(e, 2 * i, h, device=DEV, generator=gen) * 0.03).to(dt)
    w2 = (torch.randn(e, h, i, device=DEV, generator=gen) * 0.03).to(dt)
    x = (torch.randn(m, h, device=DEV, generator=gen) * 0.5).to(dt)
    ids = torch.tensor(
        [
            [0, 3, -1, -1, 5, -1],
            [-1] * 6,
            [2, 7, 9, 11, 12, 15],
            [-1, -1, -1, 4, -1, -1],
        ],
        device=DEV,
        dtype=torch.int32,
    )
    wts = torch.rand(m, k, device=DEV, generator=gen)
    ws = deepklox.megamoe_workspace(DEV, h)
    ref = reference_w16(x, ids, wts, w13, w2).to(dt)
    for _ in range(2):
        out = deepklox.megamoe_decode(
            x,
            prepack_kn(w13),
            None,
            prepack_kn(w2),
            None,
            ws,
            topk_ids=ids,
            topk_weights=wts,
        )
        assert rel(out, ref) < (1e-2 if dt == torch.bfloat16 else 2e-3)
        assert not out[1].any()
        assert sync_clean(ws)


def test_megamoe_decode_former_name():
    assert deepklox.megamoe_decode_mxfp4 is deepklox.megamoe_decode
    if hasattr(_C, "megamoe_decode"):
        assert _C.megamoe_decode_mxfp4 is _C.megamoe_decode


def mxfp8_routed_weights(e, n, k, gen):
    """Random finite e4m3 [e, n, k] codes and e8m0 [e, n, k / 32] scales of routed experts."""
    codes = torch.randint(
        0, 256, (e, n, k), dtype=torch.uint8, device=DEV, generator=gen
    )
    codes[(codes & 0x7F) == 0x7F] = 0x7E
    scales = torch.randint(
        112, 118, (e, n, k // 32), dtype=torch.uint8, device=DEV, generator=gen
    )
    return codes, scales


def mxfp8_dequant(codes, scales):
    """e4m3 [.., N, K] and e8m0 [.., N, K / 32] -> float64 [.., N, K] on the CPU."""
    return codes.view(torch.float8_e4m3fn).double().cpu() * torch.exp2(
        scales.double().cpu() - 127
    ).repeat_interleave(32, -1)


def reference_mxfp8(
    x,
    ids,
    wts,
    w13,
    s13,
    w2,
    s2,
    limit=None,
    shared=None,
    shared_rows=None,
    cache=None,
):
    """W8A8 MoE on the CPU with the kernel's BF16 output rounding.

    FP64 GEMMs keep FP32 accumulation error from moving gate/up values across BF16
    rounding boundaries before MXFP8 quantization. The cache keeps dequantized experts.
    """
    cache = {} if cache is None else cache
    xq = mxfp8_qdq(x).double().cpu()
    y = torch.zeros(x.shape, dtype=torch.float64)
    i = w13.shape[1] // 2
    for t in range(x.shape[0]):
        for e, wk in zip(ids[t].tolist(), wts[t].tolist()):
            if e < 0:
                continue
            if e not in cache:
                cache[e] = (
                    mxfp8_dequant(w13[e], s13[e]),
                    mxfp8_dequant(w2[e], s2[e]),
                )
            gu = cache[e][0] @ xq[t]
            act = mxfp8_qdq(silu_mul(gu[:i], gu[i:], limit)).double()
            y[t] += wk * (cache[e][1] @ act)
    if shared is not None:
        gu_w, dn_w = (w.double().cpu() for w in shared)
        gu = xq @ gu_w.t()
        isz = gu_w.shape[0] // 2
        act = silu_mul(gu[:, :isz], gu[:, isz:], limit).to(torch.bfloat16)
        ys = mxfp8_qdq(act).double() @ dn_w.t()
        if shared_rows is not None:
            keep = torch.zeros(x.shape[0], 1, dtype=torch.float64)
            keep[shared_rows] = 1.0
            ys = ys * keep
        y += ys
    return y.float().to(x.device).to(torch.bfloat16)


# MXFP8 math matches its reference to fp32 accumulation order; unquantized activations are ~5e-2 off.
MX8_TOL = 1e-3

# GLM-5.3-Flash per rank (H 4096, 288 experts top-8, moe_intermediate_size 2048, one shared expert of that
# size, swiglu_limit 10): TP1 / TP4 / TP8 intermediate sizes, with and without the shared expert.
MX8_ROUTED_CASES = [
    # m, i, shared, limit, k_major scales
    (1, 512, True, 10.0, True),
    (2, 512, True, 10.0, True),
    (4, 512, True, 10.0, False),
    (8, 512, True, 10.0, True),
    (13, 512, True, 10.0, True),
    (16, 512, True, 10.0, True),
    (1, 256, False, None, False),
    (3, 256, False, 10.0, True),
    (8, 256, True, None, False),
    (16, 256, False, None, True),
    (1, 2048, True, 10.0, True),
    (8, 2048, True, 10.0, True),
]


@pytest.mark.parametrize("m,i,shared,limit,k_major", MX8_ROUTED_CASES)
def test_megamoe_mxfp8_routed(m, i, shared, limit, k_major):
    """MXFP8 (W8A8) routed experts, optionally with an MXFP8 shared expert, at GLM-5.3-Flash shapes."""
    h, e, k = 4096, 288, 8
    gen = torch.Generator(device=DEV).manual_seed(1300 + 7 * m + i)
    w13, s13 = mxfp8_routed_weights(e, 2 * i, h, gen)
    w2, s2 = mxfp8_routed_weights(e, h, i, gen)
    if k_major:
        # [E, N, K/32] views of [E, K/32, N] storage, as vLLM keeps MXFP8 scales.
        s13 = s13.transpose(1, 2).contiguous().transpose(1, 2)
        s2 = s2.transpose(1, 2).contiguous().transpose(1, 2)
    x = (torch.randn(m, h, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    ids = torch.stack(
        [torch.randperm(e, device=DEV, generator=gen)[:k] for _ in range(m)]
    ).int()
    if m >= 2:
        ids[1, 0] = ids[0, 3]  # two tokens on one expert
    wts = torch.rand(m, k, device=DEV, generator=gen)
    kw = dict(
        topk_ids=ids, topk_weights=wts, swiglu_limit=limit, routed_scaling_factor=2.5
    )
    sh = None
    isz = i
    if shared:
        gu_q, gu_s, gu_w = mxfp8_weight(2 * isz, h, gen)
        dn_q, dn_s, dn_w = mxfp8_weight(h, isz, gen)
        if k_major:
            gu_s, dn_s = gu_s.t().contiguous().t(), dn_s.t().contiguous().t()
        kw.update(
            shared_gate_up=gu_q.view(torch.float8_e4m3fn),
            shared_down=dn_q.view(torch.float8_e4m3fn),
            shared_gate_up_scale=gu_s.view(torch.float8_e8m0fnu),
            shared_down_scale=dn_s.view(torch.float8_e8m0fnu),
        )
        sh = (gu_w, dn_w)
    ws = deepklox.megamoe_workspace(DEV, h, isz if shared else 0)
    p13 = prepack_kn(w13.view(torch.float8_e4m3fn))
    p2 = prepack_kn(w2.view(torch.float8_e4m3fn))
    ref = reference_mxfp8(x, ids, wts * 2.5, w13, s13, w2, s2, limit, sh)
    for _ in range(2):
        out = deepklox.megamoe_decode(
            x,
            p13,
            s13.view(torch.float8_e8m0fnu),
            p2,
            s2.view(torch.float8_e8m0fnu),
            ws,
            **kw,
        )
        assert rel(out, ref) < MX8_TOL
        assert sync_clean(ws)


@pytest.mark.parametrize("m", [1, 2, 8])
def test_megamoe_mxfp8_routed_ids_of_other_ranks(m):
    """Expert parallelism: ids < 0 (other ranks' experts) add nothing; a token with none of this rank's
    experts comes out zero."""
    h, i, e, k = 4096, 512, 72, 8
    gen = torch.Generator(device=DEV).manual_seed(1400 + m)
    w13, s13 = mxfp8_routed_weights(e, 2 * i, h, gen)
    w2, s2 = mxfp8_routed_weights(e, h, i, gen)
    x = (torch.randn(m, h, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    ids = torch.stack(
        [torch.randperm(e, device=DEV, generator=gen)[:k] for _ in range(m)]
    ).int()
    ids[:, ::2] = -1
    if m > 1:
        ids[-1] = -1
    wts = torch.rand(m, k, device=DEV, generator=gen)
    ws = deepklox.megamoe_workspace(DEV, h)
    out = deepklox.megamoe_decode(
        x,
        prepack_kn(w13.view(torch.float8_e4m3fn)),
        s13,
        prepack_kn(w2.view(torch.float8_e4m3fn)),
        s2,
        ws,
        topk_ids=ids,
        topk_weights=wts,
    )
    ref = reference_mxfp8(x, ids, wts, w13, s13, w2, s2)
    if m > 1:
        assert not out[-1].any()
        assert rel(out[:-1], ref[:-1]) < MX8_TOL
    else:
        assert rel(out, ref) < MX8_TOL
    assert sync_clean(ws)


def test_megamoe_mxfp8_routed_rejects():
    """MXFP8 routed experts take bf16 x, caller ids, no BF16 shared expert, and H, I multiples of 64."""
    h, i, e, k, m = 1024, 128, 16, 2, 2
    gen = torch.Generator(device=DEV).manual_seed(15)
    w13, s13 = mxfp8_routed_weights(e, 2 * i, h, gen)
    w2, s2 = mxfp8_routed_weights(e, h, i, gen)
    p13 = prepack_kn(w13.view(torch.float8_e4m3fn))
    p2 = prepack_kn(w2.view(torch.float8_e4m3fn))
    x = (torch.randn(m, h, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    ids = torch.stack(
        [torch.randperm(e, device=DEV, generator=gen)[:k] for _ in range(m)]
    ).int()
    wts = torch.rand(m, k, device=DEV, generator=gen)
    ws = deepklox.megamoe_workspace(DEV, h, 256)
    args = (p13, s13, p2, s2, ws)
    with pytest.raises(RuntimeError):  # in-kernel router
        deepklox.megamoe_decode(
            x,
            *args,
            router_weight=torch.zeros(512, h, dtype=torch.bfloat16, device=DEV),
        )
    with pytest.raises(RuntimeError):  # MXFP4 x
        xq, xs = mxfp4_quant(x)
        deepklox.megamoe_decode(xq, *args, x_scale=xs, topk_ids=ids, topk_weights=wts)
    with pytest.raises(RuntimeError):  # BF16 shared expert
        deepklox.megamoe_decode(
            x,
            *args,
            topk_ids=ids,
            topk_weights=wts,
            shared_gate_up=torch.zeros(512, h, dtype=torch.bfloat16, device=DEV),
            shared_down=torch.zeros(h, 256, dtype=torch.bfloat16, device=DEV),
        )
    with pytest.raises(RuntimeError):  # w2 not e4m3
        deepklox.megamoe_decode(
            x, p13, s13, p2.view(torch.uint8), s2, ws, topk_ids=ids, topk_weights=wts
        )
    # H or I not a multiple of the 64-K group of the grouped GEMM's image.
    for hh, ii in ((h, 96), (h + 32, i)):
        bw13 = torch.zeros(e, hh, 2 * ii, dtype=torch.float8_e4m3fn, device=DEV)
        bw2 = torch.zeros(e, ii, hh, dtype=torch.float8_e4m3fn, device=DEV)
        bs13 = torch.full((e, 2 * ii, hh // 32), 127, dtype=torch.uint8, device=DEV)
        bs2 = torch.full((e, hh, ii // 32), 127, dtype=torch.uint8, device=DEV)
        bx = torch.zeros(m, hh, dtype=torch.bfloat16, device=DEV)
        with pytest.raises(RuntimeError, match="multiple of 64"):
            deepklox.megamoe_decode(
                bx,
                bw13,
                bs13,
                bw2,
                bs2,
                deepklox.megamoe_workspace(DEV, hh, 256),
                topk_ids=ids,
                topk_weights=wts,
            )
    for kw in (
        dict(router=True),
        dict(quantized_x=True),
        dict(shared="bf16", shared_intermediate=256),
    ):
        ok, _ = deepklox.megamoe_supported(
            e, k, h, i, num_tokens=m, routed="mxfp8", **kw
        )
        assert not ok
    ok, reason = deepklox.megamoe_supported(
        288,
        8,
        4096,
        512,
        num_tokens=8,
        routed="mxfp8",
        shared="mxfp8",
        shared_intermediate=512,
        swiglu_limit=10.0,
    )
    assert ok, reason
    deepklox.megamoe_decode(x, *args, topk_ids=ids, topk_weights=wts)


def test_megamoe_mxfp8_routed_graph():
    """XPUGraph replay of the MXFP8 routed kernel reuses its self-resetting workspaces."""
    h, i, e, k, m = 4096, 512, 288, 8, 4
    gen = torch.Generator(device=DEV).manual_seed(17)
    w13, s13 = mxfp8_routed_weights(e, 2 * i, h, gen)
    w2, s2 = mxfp8_routed_weights(e, h, i, gen)
    p13 = prepack_kn(w13.view(torch.float8_e4m3fn))
    p2 = prepack_kn(w2.view(torch.float8_e4m3fn))
    x = (torch.randn(m, h, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    ids = torch.stack(
        [torch.randperm(e, device=DEV, generator=gen)[:k] for _ in range(m)]
    ).int()
    wts = torch.rand(m, k, device=DEV, generator=gen)
    ws = deepklox.megamoe_workspace(DEV, h)

    def run(o):
        return deepklox.megamoe_decode(
            x,
            p13,
            s13,
            p2,
            s2,
            ws,
            topk_ids=ids,
            topk_weights=wts,
            out=o,
            swiglu_limit=10.0,
        )

    first = run(None).clone()
    o = torch.empty_like(x)
    s = torch.xpu.Stream()
    s.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(s):
        run(o)
        torch.xpu.synchronize()
        g = torch.xpu.XPUGraph()
        with torch.xpu.graph(g):
            run(o)
    torch.xpu.current_stream().wait_stream(s)
    g.replay()
    torch.xpu.synchronize()
    assert rel(o, first) < 1e-4
    assert sync_clean(ws)


# Every token count of the kernel (8- and 16-token instances, one token, groups of more than 8 rows) at the
# GLM-5.3-Flash per-rank shapes; the CI scope keeps the boundaries.
MX8_SWEEP = get_scope_params(
    {
        "default": [
            (tp, shared, m)
            for tp in (1, 2, 4, 8)
            for shared in (True, False)
            for m in range(1, 17)
        ]
    },
    {
        "default": [(4, True, m) for m in (1, 2, 7, 8, 9, 15, 16)]
        + [(tp, False, m) for tp in (1, 8) for m in (1, 8, 16)]
    },
)


# Every token on the same 8 experts: 9..16 rows an expert, two row groups.
MX8_HOT = [(4, True, 9), (4, True, 16), (1, False, 16), (8, False, 13)]


@pytest.fixture(scope="module", params=[1, 2, 4, 8], ids=lambda tp: f"tp{tp}")
def mx8_layer(request):
    """One TP rank of a GLM-5.3-Flash MXFP8 MoE layer (E 288, H 4096, I = Is = 2048 / TP), random, with a
    cache of the dequantized experts the reference used."""
    tp = request.param
    h, e, i = 4096, 288, 2048 // tp
    gen = torch.Generator(device=DEV).manual_seed(2000 + tp)
    w13, s13 = mxfp8_routed_weights(e, 2 * i, h, gen)
    w2, s2 = mxfp8_routed_weights(e, h, i, gen)
    # K-major scales, as vLLM keeps them.
    s13 = s13.transpose(1, 2).contiguous().transpose(1, 2)
    s2 = s2.transpose(1, 2).contiguous().transpose(1, 2)
    gu_q, gu_s, gu_w = mxfp8_weight(2 * i, h, gen)
    dn_q, dn_s, dn_w = mxfp8_weight(h, i, gen)
    yield dict(
        tp=tp,
        h=h,
        e=e,
        i=i,
        raw=(w13, s13, w2, s2),
        packed=(
            prepack_kn(w13.view(torch.float8_e4m3fn)),
            s13.view(torch.float8_e8m0fnu),
            prepack_kn(w2.view(torch.float8_e4m3fn)),
            s2.view(torch.float8_e8m0fnu),
        ),
        shared=dict(
            shared_gate_up=gu_q.view(torch.float8_e4m3fn),
            shared_down=dn_q.view(torch.float8_e4m3fn),
            shared_gate_up_scale=gu_s.t().contiguous().t().view(torch.float8_e8m0fnu),
            shared_down_scale=dn_s.t().contiguous().t().view(torch.float8_e8m0fnu),
        ),
        shared_ref=(gu_w.float().cpu(), dn_w.float().cpu()),
        shared_buf=deepklox.megamoe_pack_shared_expert(
            gu_q.view(torch.float8_e4m3fn),
            gu_s.view(torch.float8_e8m0fnu),
            dn_q.view(torch.float8_e4m3fn),
            dn_s.view(torch.float8_e8m0fnu),
            s13,
            s2,
        ),
        cache={},
    )
    torch.xpu.empty_cache()


def mx8_sweep_reference(L, x, ids, wts, limit, shared, shared_rows=None):
    """Reference for the layer, with dequantized experts cached across cases."""
    return reference_mxfp8(
        x,
        ids,
        wts,
        *L["raw"],
        limit,
        L["shared_ref"] if shared else None,
        shared_rows,
        L["cache"],
    )


@pytest.mark.parametrize("routing", ["uniform", "hot"])
@pytest.mark.parametrize("m", range(1, 17))
@pytest.mark.parametrize(
    "shared", ["dense", "packed", None], ids=["mx8shared", "packed", "noshared"]
)
def test_megamoe_mxfp8_routed_m_sweep(mx8_layer, shared, m, routing):
    """MXFP8 routed experts at every token count 1..16 and TP 1 / 2 / 4 / 8 of GLM-5.3-Flash, swiglu_limit
    10, routed_scaling_factor 2.5. hot: every token picks from the same 8 experts, so experts hold up to 16
    rows (two row groups)."""
    L = mx8_layer
    case = (L["tp"], shared is not None, m)
    if case not in MX8_SWEEP or (routing == "hot" and case not in MX8_HOT):
        pytest.skip("not in this test scope")
    e, k, h, limit = L["e"], 8, L["h"], 10.0
    gen = torch.Generator(device=DEV).manual_seed(3000 + 31 * m + L["tp"])
    x = (torch.randn(m, h, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    if routing == "hot":
        pool = torch.randperm(e, device=DEV, generator=gen)[:k]
        ids = torch.stack(
            [pool[torch.randperm(k, device=DEV, generator=gen)] for _ in range(m)]
        ).int()
    else:
        ids = torch.stack(
            [torch.randperm(e, device=DEV, generator=gen)[:k] for _ in range(m)]
        ).int()
    wts = torch.rand(m, k, device=DEV, generator=gen)
    ws = deepklox.megamoe_workspace(DEV, h, L["i"] if shared == "dense" else 0)
    kw = {}
    if shared == "dense":
        kw = L["shared"]
    elif shared == "packed":
        kw = dict(shared_expert=L["shared_buf"], shared_mod=1)
    out = deepklox.megamoe_decode(
        x,
        *L["packed"],
        ws,
        topk_ids=ids,
        topk_weights=wts,
        routed_scaling_factor=2.5,
        swiglu_limit=limit,
        **kw,
    )
    ref = mx8_sweep_reference(L, x, ids, wts * 2.5, limit, shared is not None)
    assert rel(out, ref) < MX8_TOL
    assert sync_clean(ws)


@pytest.mark.parametrize(
    "m,mod,rem,remote",
    [
        (1, 1, 0, False),
        (1, 2, 1, False),
        (1, 1, 0, True),
        (3, 2, 1, False),
        (5, 3, 2, True),
        (16, 4, 0, True),
    ],
)
def test_megamoe_mxfp8_packed_shared_owner(mx8_layer, m, mod, rem, remote):
    """Packed MXFP8 shared expert on the tokens t % shared_mod == shared_rem only (expert parallelism); with
    remote, some tokens have none of this rank's routed experts (ids -1)."""
    L = mx8_layer
    if L["tp"] != 4:
        pytest.skip("one TP size is enough")
    e, k, h = L["e"], 8, L["h"]
    gen = torch.Generator(device=DEV).manual_seed(4000 + 17 * m + mod)
    x = (torch.randn(m, h, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    ids = torch.stack(
        [torch.randperm(e, device=DEV, generator=gen)[:k] for _ in range(m)]
    ).int()
    if remote:
        ids[::2] = -1  # tokens 0, 2, ...: no local routed expert
        ids[:, 1::3] = -1
    wts = torch.rand(m, k, device=DEV, generator=gen)
    ws = deepklox.megamoe_workspace(DEV, h)
    for _ in range(2):
        out = deepklox.megamoe_decode(
            x,
            *L["packed"],
            ws,
            topk_ids=ids,
            topk_weights=wts,
            routed_scaling_factor=2.5,
            swiglu_limit=10.0,
            shared_expert=L["shared_buf"],
            shared_mod=mod,
            shared_rem=rem,
        )
        rows = [t for t in range(m) if t % mod == rem]
        ref = mx8_sweep_reference(L, x, ids, wts * 2.5, 10.0, True, rows)
        dead = [t for t in range(m) if t not in rows and not (ids[t] >= 0).any()]
        if dead:
            assert not out[dead].any()
        live = [t for t in range(m) if t not in dead]
        assert rel(out[live], ref[live]) < MX8_TOL
        assert sync_clean(ws)


def test_megamoe_mxfp8_packed_shared_rejects():
    """The packed MXFP8 shared expert takes MXFP8 routed experts with caller ids, top_k <= 15, a buffer of
    the routed expert's size, and 0 <= shared_rem < shared_mod."""
    h, i, e, m = 1024, 128, 16, 2
    gen = torch.Generator(device=DEV).manual_seed(19)
    w13, s13 = mxfp8_routed_weights(e, 2 * i, h, gen)
    w2, s2 = mxfp8_routed_weights(e, h, i, gen)
    gu_q, gu_s, _ = mxfp8_weight(2 * i, h, gen)
    dn_q, dn_s, _ = mxfp8_weight(h, i, gen)
    buf = deepklox.megamoe_pack_shared_expert(
        gu_q.view(torch.float8_e4m3fn),
        gu_s,
        dn_q.view(torch.float8_e4m3fn),
        dn_s,
        s13,
        s2,
    )
    p13 = prepack_kn(w13.view(torch.float8_e4m3fn))
    p2 = prepack_kn(w2.view(torch.float8_e4m3fn))
    x = (torch.randn(m, h, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    ws = deepklox.megamoe_workspace(DEV, h)

    def call(k=4, sbuf=buf, mod=1, rem=0):
        ids = torch.stack(
            [torch.randperm(e, device=DEV, generator=gen)[:k] for _ in range(m)]
        ).int()
        wts = torch.rand(m, k, device=DEV, generator=gen)
        return deepklox.megamoe_decode(
            x,
            p13,
            s13,
            p2,
            s2,
            ws,
            topk_ids=ids,
            topk_weights=wts,
            shared_expert=sbuf,
            shared_mod=mod,
            shared_rem=rem,
        )

    call()  # accepted
    with pytest.raises(RuntimeError):
        call(k=16)  # top_k + 1 > 16
    with pytest.raises(RuntimeError):
        call(sbuf=buf[:-64])  # wrong buffer size
    with pytest.raises(RuntimeError):
        call(mod=2, rem=2)
    for top_k in (16, 0):
        ok, _ = deepklox.megamoe_supported(
            e,
            top_k,
            h,
            i,
            num_tokens=m,
            routed="mxfp8",
            shared="mxfp8_packed",
            shared_intermediate=i,
        )
        assert not ok
    with pytest.raises(ValueError):  # e5m2 weights are not the e4m3 the kernel reads
        deepklox.megamoe_pack_shared_expert(
            gu_q.view(torch.float8_e5m2),
            gu_s,
            dn_q.view(torch.float8_e5m2),
            dn_s,
            s13,
            s2,
        )
    ok, reason = deepklox.megamoe_supported(
        288,
        8,
        4096,
        512,
        num_tokens=16,
        routed="mxfp8",
        shared="mxfp8_packed",
        shared_intermediate=512,
        swiglu_limit=10.0,
    )
    assert ok, reason


@pytest.mark.parametrize("h,m", [(192, 3), (64, 5), (320, 16)])
def test_megamoe_mxfp8_routed_hidden_tail(h, m):
    """H whose 32-groups are not a multiple of 4 (a partial step of the x quantization): each token's MXFP8 x
    stays in its own row."""
    i, e, k = 64, 16, 4
    gen = torch.Generator(device=DEV).manual_seed(5000 + h + m)
    w13, s13 = mxfp8_routed_weights(e, 2 * i, h, gen)
    w2, s2 = mxfp8_routed_weights(e, h, i, gen)
    x = (torch.randn(m, h, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    ids = torch.stack(
        [torch.randperm(e, device=DEV, generator=gen)[:k] for _ in range(m)]
    ).int()
    wts = torch.rand(m, k, device=DEV, generator=gen)
    ws = deepklox.megamoe_workspace(DEV, h)
    p13 = prepack_kn(w13.view(torch.float8_e4m3fn))
    p2 = prepack_kn(w2.view(torch.float8_e4m3fn))
    ref = reference_mxfp8(x, ids, wts, w13, s13, w2, s2, 10.0)
    for _ in range(2):
        out = deepklox.megamoe_decode(
            x, p13, s13, p2, s2, ws, topk_ids=ids, topk_weights=wts, swiglu_limit=10.0
        )
        assert rel(out, ref) < MX8_TOL
        assert sync_clean(ws)


@pytest.mark.parametrize(
    "m,shared,limit,k_major",
    [
        (1, True, 10.0, True),
        (4, True, 10.0, True),
        (8, True, 10.0, True),
        (16, True, 10.0, True),
        (8, True, 10.0, False),
        (4, True, None, True),
        (8, False, 10.0, True),
    ],
)
def test_megamoe_dsv41_sqrtsoftplus_full(m, shared, limit, k_major):
    """DSv4.1 TP4 block: sqrtsoftplus + bias top-6 router (E=384, scale=1.5),
    MXFP4 routed experts (H=5120, I=576) and optional ungated MXFP8 shared expert (Is=576)."""
    h, i, e, k, isz = 5120, 576, 384, 6, 576
    scale = 1.5
    gen = torch.Generator(device=DEV).manual_seed(6000 + m + (100 if shared else 0))
    w13, s13, w2, s2 = weights(e, h, i, gen)
    x = (torch.randn(m, h, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    rw = (torch.randn(e, h, device=DEV, generator=gen) * 0.04).to(torch.bfloat16)
    # Include a large bias offset to verify full fp32 key ordering without saturation.
    bias = (torch.randn(e, device=DEV, generator=gen) * 0.1 + 25.0).to(torch.float32)

    kw = dict(
        router_weight=rw,
        router_bias=bias,
        routed_scaling_factor=scale,
        swiglu_limit=limit,
    )
    if shared:
        gu_q, gu_s, gu_w = mxfp8_weight(2 * isz, h, gen)
        dn_q, dn_s, dn_w = mxfp8_weight(h, isz, gen)
        if k_major:
            gu_s, dn_s = gu_s.t().contiguous().t(), dn_s.t().contiguous().t()
        kw.update(
            shared_gate_up=gu_q.view(torch.float8_e4m3fn),
            shared_down=dn_q.view(torch.float8_e4m3fn),
            shared_gate_up_scale=gu_s.view(torch.float8_e8m0fnu),
            shared_down_scale=dn_s.view(torch.float8_e8m0fnu),
        )

    ws = deepklox.megamoe_workspace(DEV, h, isz if shared else 0)
    out = deepklox.megamoe_decode(
        x,
        deepklox.prepack_moe_weights_xe3(w13),
        s13,
        deepklox.prepack_moe_weights_xe3(w2),
        s2,
        ws,
        **kw,
    )
    assert sync_clean(ws)

    # Independent PyTorch reference: router -> routed -> unweighted shared.
    logits = (x.float() @ rw.float().t()).float()
    scores = torch.sqrt(torch.nn.functional.softplus(logits))
    ids = torch.topk(scores + bias.unsqueeze(0), k, dim=-1).indices.int()
    wts = scores.gather(1, ids.long())
    wts = wts / wts.sum(dim=-1, keepdim=True) * scale
    ref = reference(x, ids, wts, w13, s13, w2, s2, limit=limit).double().cpu()
    if shared:
        gu = mxfp8_qdq(x).double().cpu() @ gu_w.double().cpu().t()
        act = silu_mul(gu[:, :isz], gu[:, isz:], limit).to(torch.bfloat16)
        ref += mxfp8_qdq(act).double() @ dn_w.double().cpu().t()
    assert rel(out, ref.float().to(DEV).to(torch.bfloat16)) < TOL


def test_megamoe_dsv41_mxfp8_shared_given_topk():
    """DSv4.1 TP4 shape with caller-supplied top-6 and MXFP8 shared expert (H=5120, Is=576)."""
    h, i, e, k, isz, m = 5120, 576, 384, 6, 576, 8
    gen = torch.Generator(device=DEV).manual_seed(6500)
    w13, s13, w2, s2 = weights(e, h, i, gen)
    x = (torch.randn(m, h, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    ids = torch.stack(
        [torch.randperm(e, device=DEV, generator=gen)[:k] for _ in range(m)]
    ).int()
    wts = torch.rand(m, k, device=DEV, generator=gen)
    wts = wts / wts.sum(dim=-1, keepdim=True) * 1.5
    gu_q, gu_s, gu_w = mxfp8_weight(2 * isz, h, gen)
    dn_q, dn_s, dn_w = mxfp8_weight(h, isz, gen)
    gu_s, dn_s = gu_s.t().contiguous().t(), dn_s.t().contiguous().t()
    ws = deepklox.megamoe_workspace(DEV, h, isz)
    out = deepklox.megamoe_decode(
        x,
        deepklox.prepack_moe_weights_xe3(w13),
        s13,
        deepklox.prepack_moe_weights_xe3(w2),
        s2,
        ws,
        topk_ids=ids,
        topk_weights=wts,
        shared_gate_up=gu_q.view(torch.float8_e4m3fn),
        shared_down=dn_q.view(torch.float8_e4m3fn),
        shared_gate_up_scale=gu_s.view(torch.float8_e8m0fnu),
        shared_down_scale=dn_s.view(torch.float8_e8m0fnu),
        swiglu_limit=10.0,
    )
    assert sync_clean(ws)
    ref = reference(x, ids, wts, w13, s13, w2, s2, limit=10.0).double().cpu()
    gu = mxfp8_qdq(x).double().cpu() @ gu_w.double().cpu().t()
    act = silu_mul(gu[:, :isz], gu[:, isz:], 10.0).to(torch.bfloat16)
    ref += mxfp8_qdq(act).double() @ dn_w.double().cpu().t()
    assert rel(out, ref.float().to(DEV).to(torch.bfloat16)) < TOL


def test_megamoe_dsv41_rejects():
    """sqrtsoftplus router and MXFP8 shared boundary rejections."""
    # Wrong expert count / top-k for sqrtsoftplus router.
    assert not deepklox.megamoe_supported(
        128, 6, 4096, 512, router=True, router_scoring="sqrtsoftplus"
    )[0]
    assert not deepklox.megamoe_supported(
        256, 8, 4096, 512, router=True, router_scoring="sqrtsoftplus"
    )[0]
    assert not deepklox.megamoe_supported(
        384, 8, 5120, 576, router=True, router_scoring="sqrtsoftplus"
    )[0]
    # Non-multiple-of-64 shared_intermediate or hidden > MX8_MAX_HIDDEN.
    assert not deepklox.megamoe_supported(
        384, 6, 5120, 576, shared="mxfp8", shared_intermediate=96
    )[0]
    assert not deepklox.megamoe_supported(
        384,
        6,
        deepklox.MEGAMOE_MX8_MAX_HIDDEN + 256
        if hasattr(deepklox, "MEGAMOE_MX8_MAX_HIDDEN")
        else 6400,
        576,
        shared="mxfp8",
        shared_intermediate=576,
    )[0]
    # sqrtsoftplus router rejects BF16 shared expert.
    assert not deepklox.megamoe_supported(
        384,
        6,
        5120,
        576,
        router=True,
        router_scoring="sqrtsoftplus",
        shared="bf16",
        shared_intermediate=576,
    )[0]


@pytest.mark.parametrize("m", [1, 4, 8, 16])
def test_megamoe_dsv41_matches_vllm(m):
    """Fused DSv4.1 MegaMOE matches vllm_xpu_kernels and the PyTorch reference on
    router top-6 IDs/weights and final TP-local output."""
    try:
        import vllm_xpu_kernels._C  # noqa: F401
        import vllm_xpu_kernels._moe_C  # noqa: F401
        import vllm_xpu_kernels._xpu_C  # noqa: F401
        from vllm_xpu_kernels.fused_moe_interface import XpuFusedMoe
    except ImportError:
        pytest.skip("vllm_xpu_kernels not installed")

    h, i, e, k, isz = 5120, 576, 384, 6, 576
    scale, limit = 1.5, 10.0
    gen = torch.Generator(device=DEV).manual_seed(6700 + m)
    w13, s13, w2, s2 = weights(e, h, i, gen)
    x = (torch.randn(m, h, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    rw = (torch.randn(e, h, device=DEV, generator=gen) * 0.04).to(torch.bfloat16)
    bias = (torch.randn(e, device=DEV, generator=gen) * 0.1).to(torch.float32)
    gu_q, gu_s, gu_w = mxfp8_weight(2 * isz, h, gen)
    dn_q, dn_s, dn_w = mxfp8_weight(h, isz, gen)
    gu_s_km, dn_s_km = gu_s.t().contiguous().t(), dn_s.t().contiguous().t()

    p = lambda t, d: torch.nn.Parameter(t.view(d), requires_grad=False)  # noqa: E731
    moe = XpuFusedMoe(
        w13=p(w13, torch.float4_e2m1fn_x2),
        w13_scales=p(s13, torch.float8_e8m0fnu),
        w13_bias=None,
        w2=p(w2, torch.float4_e2m1fn_x2),
        w2_scales=p(s2, torch.float8_e8m0fnu),
        w2_bias=None,
        n_experts_per_token=k,
        activation="silu",
        num_experts=e,
        gemm1_clamp_limit=limit,
    )
    vllm_prepack(moe)

    # 1. Router: vLLM topk_softplus_sqrt vs independent PyTorch reference.
    logits = torch.mm(x, rw.t(), out_dtype=torch.float32)
    vllm_w = torch.empty(m, k, dtype=torch.float32, device=DEV)
    vllm_ids = torch.empty(m, k, dtype=torch.int32, device=DEV)
    vllm_src = torch.empty(m, k, dtype=torch.int32, device=DEV)
    torch.ops._moe_C.topk_softplus_sqrt(
        vllm_w, vllm_ids, vllm_src, logits, True, scale, bias, None, None, None, None, 0
    )
    ref_logits = (x.float() @ rw.float().t()).float()
    ref_scores = torch.sqrt(torch.nn.functional.softplus(ref_logits))
    ref_ids = torch.topk(ref_scores + bias.unsqueeze(0), k, dim=-1).indices.int()
    ref_w = ref_scores.gather(1, ref_ids.long())
    ref_w = ref_w / ref_w.sum(dim=-1, keepdim=True) * scale
    assert torch.equal(vllm_ids, ref_ids)
    torch.testing.assert_close(vllm_w, ref_w, rtol=1e-4, atol=1e-4)

    # 2. Unfused vLLM-XPU pipeline (routed + ungated MXFP8 shared).
    xq = torch.empty(m, h // 2, dtype=torch.uint8, device=DEV)
    xs = torch.empty(m, h // 32, dtype=torch.float8_e8m0fnu, device=DEV)
    torch.ops._C.per_token_group_quant_mxfp4(x, xq, xs, 32, 1e-10)
    vllm_out = torch.empty_like(x)
    moe.apply(
        output=vllm_out,
        hidden_states=xq.view(torch.float4_e2m1fn_x2),
        topk_weights=vllm_w,
        topk_ids=vllm_ids,
        a1q_scale=xs,
        a2_scale=None,
    )
    q_x = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    s_x = torch.empty(m, h // 32, device=DEV, dtype=torch.float8_e8m0fnu)
    torch.ops._C.per_token_group_fp8_quant(
        x, q_x, s_x, 32, 1e-10, -448.0, 448.0, True, False, False
    )
    vllm_gu = torch.ops._xpu_C.fp8_gemm(
        q_x,
        gu_q.view(torch.float8_e4m3fn).t(),
        torch.bfloat16,
        s_x,
        gu_s_km.view(torch.float8_e8m0fnu).t(),
        None,
    )
    vllm_act = torch.empty(m, isz, dtype=torch.bfloat16, device=DEV)
    torch.ops._C.silu_and_mul_with_clamp(vllm_act, vllm_gu, limit, 1.0, 0.0)
    q_a = torch.empty_like(vllm_act, dtype=torch.float8_e4m3fn)
    s_a = torch.empty(m, isz // 32, device=DEV, dtype=torch.float8_e8m0fnu)
    torch.ops._C.per_token_group_fp8_quant(
        vllm_act, q_a, s_a, 32, 1e-10, -448.0, 448.0, True, False, False
    )
    vllm_out.add_(
        torch.ops._xpu_C.fp8_gemm(
            q_a,
            dn_q.view(torch.float8_e4m3fn).t(),
            torch.bfloat16,
            s_a,
            dn_s_km.view(torch.float8_e8m0fnu).t(),
            None,
        )
    )

    # 3. Fused MegaMOE using the same prepacked weights.
    ws = deepklox.megamoe_workspace(DEV, h, isz)
    out = deepklox.megamoe_decode(
        x,
        moe.w13.data.view(torch.uint8),
        moe.gemm1_wei_scales.view(torch.uint8),
        moe.w2.data.view(torch.uint8),
        moe.gemm2_wei_scales.view(torch.uint8),
        ws,
        router_weight=rw,
        router_bias=bias,
        routed_scaling_factor=scale,
        swiglu_limit=limit,
        shared_gate_up=gu_q.view(torch.float8_e4m3fn),
        shared_down=dn_q.view(torch.float8_e4m3fn),
        shared_gate_up_scale=gu_s_km.view(torch.float8_e8m0fnu),
        shared_down_scale=dn_s_km.view(torch.float8_e8m0fnu),
    )
    assert sync_clean(ws)

    # Compare fused MegaMOE against both vLLM-XPU and independent PyTorch reference.
    ref = reference(x, ref_ids, ref_w, w13, s13, w2, s2, limit=limit).double().cpu()
    gu = mxfp8_qdq(x).double().cpu() @ gu_w.double().cpu().t()
    act = silu_mul(gu[:, :isz], gu[:, isz:], limit).to(torch.bfloat16)
    ref += mxfp8_qdq(act).double() @ dn_w.double().cpu().t()
    assert rel(out, ref.float().to(DEV).to(torch.bfloat16)) < TOL
    assert rel(out, vllm_out) < TOL


@pytest.mark.parametrize("rank", [0, 1, 3])
def test_megamoe_dsv41_strided_shared_down(rank):
    """Strided MXFP8 shared_down view (narrow along K from a replicated [H, 4*Is] tensor,
    matching TP-shard fallback) matches contiguous shared_down bit-for-bit."""
    h, i, e, isz, m = 5120, 576, 384, 576, 8
    gen = torch.Generator(device=DEV).manual_seed(7000 + rank)
    w13, s13, w2, s2 = weights(e, h, i, gen)
    p13 = deepklox.prepack_moe_weights_xe3(w13)
    p2 = deepklox.prepack_moe_weights_xe3(w2)
    x = (torch.randn(m, h, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    rw = (torch.randn(e, h, device=DEV, generator=gen) * 0.04).to(torch.bfloat16)
    bias = (torch.randn(e, device=DEV, generator=gen) * 0.1).to(torch.float32)
    gu_q, gu_s, _ = mxfp8_weight(2 * isz, h, gen)
    dn_full_q, dn_full_s, _ = mxfp8_weight(h, 4 * isz, gen)
    dn_strided_q = dn_full_q.narrow(1, rank * isz, isz)
    dn_contig_q = dn_strided_q.contiguous()
    assert not dn_strided_q.is_contiguous() and dn_strided_q.stride() == (4 * isz, 1)
    gu_s_km = gu_s.t().contiguous().t()
    dn_s_km = dn_full_s.narrow(1, rank * (isz // 32), isz // 32).t().contiguous().t()

    ws = deepklox.megamoe_workspace(DEV, h, isz)
    common = dict(
        router_weight=rw,
        router_bias=bias,
        routed_scaling_factor=1.5,
        swiglu_limit=10.0,
        shared_gate_up=gu_q.view(torch.float8_e4m3fn),
        shared_gate_up_scale=gu_s_km.view(torch.float8_e8m0fnu),
        shared_down_scale=dn_s_km.view(torch.float8_e8m0fnu),
    )
    out_contig = deepklox.megamoe_decode(
        x,
        p13,
        s13,
        p2,
        s2,
        ws,
        shared_down=dn_contig_q.view(torch.float8_e4m3fn),
        **common,
    )
    out_strided = deepklox.megamoe_decode(
        x,
        p13,
        s13,
        p2,
        s2,
        ws,
        shared_down=dn_strided_q.view(torch.float8_e4m3fn),
        **common,
    )
    assert sync_clean(ws)
    assert rel(out_strided, out_contig) < 1e-4

    # Unaligned base (offset by 32 bytes) must be rejected.
    if rank == 0:
        dn_unaligned = dn_full_q.narrow(1, 32, isz)
        with pytest.raises(RuntimeError):
            deepklox.megamoe_decode(
                x,
                p13,
                s13,
                p2,
                s2,
                ws,
                shared_down=dn_unaligned.view(torch.float8_e4m3fn),
                **common,
            )


@pytest.mark.parametrize(
    "m,shared,limit,k_major",
    [
        (1, True, 10.0, True),
        (4, True, 10.0, True),
        (8, True, 10.0, True),
        (16, True, 10.0, True),
        (8, True, 10.0, False),
        (4, True, None, True),
        (8, False, 10.0, True),
    ],
)
def test_megamoe_dsv4_sqrtsoftplus_full(m, shared, limit, k_major):
    """DSv4 Flash TP4 block: explicit router_scoring='sqrtsoftplus' (E=256, top-6,
    disambiguated from E=256 sigmoid top-8), MXFP4 routed (H=4096, I=512), and
    optional ungated MXFP8 shared expert (Is=512)."""
    h, i, e, k, isz = 4096, 512, 256, 6, 512
    scale = 1.5
    gen = torch.Generator(device=DEV).manual_seed(8000 + m + (100 if shared else 0))
    w13, s13, w2, s2 = weights(e, h, i, gen)
    x = (torch.randn(m, h, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    rw = (torch.randn(e, h, device=DEV, generator=gen) * 0.04).to(torch.bfloat16)
    bias = (torch.randn(e, device=DEV, generator=gen) * 0.1 + 25.0).to(torch.float32)

    kw = dict(
        router_weight=rw,
        router_bias=bias,
        router_scoring="sqrtsoftplus",
        routed_scaling_factor=scale,
        swiglu_limit=limit,
    )
    if shared:
        gu_q, gu_s, gu_w = mxfp8_weight(2 * isz, h, gen)
        dn_q, dn_s, dn_w = mxfp8_weight(h, isz, gen)
        if k_major:
            gu_s, dn_s = gu_s.t().contiguous().t(), dn_s.t().contiguous().t()
        kw.update(
            shared_gate_up=gu_q.view(torch.float8_e4m3fn),
            shared_down=dn_q.view(torch.float8_e4m3fn),
            shared_gate_up_scale=gu_s.view(torch.float8_e8m0fnu),
            shared_down_scale=dn_s.view(torch.float8_e8m0fnu),
        )

    ws = deepklox.megamoe_workspace(DEV, h, isz if shared else 0)
    out = deepklox.megamoe_decode(
        x,
        deepklox.prepack_moe_weights_xe3(w13),
        s13,
        deepklox.prepack_moe_weights_xe3(w2),
        s2,
        ws,
        **kw,
    )
    assert sync_clean(ws)

    logits = (x.float() @ rw.float().t()).float()
    scores = torch.sqrt(torch.nn.functional.softplus(logits))
    ids = torch.topk(scores + bias.unsqueeze(0), k, dim=-1).indices.int()
    wts = scores.gather(1, ids.long())
    wts = wts / wts.sum(dim=-1, keepdim=True) * scale
    ref = reference(x, ids, wts, w13, s13, w2, s2, limit=limit).double().cpu()
    if shared:
        gu = mxfp8_qdq(x).double().cpu() @ gu_w.double().cpu().t()
        act = silu_mul(gu[:, :isz], gu[:, isz:], limit).to(torch.bfloat16)
        ref += mxfp8_qdq(act).double() @ dn_w.double().cpu().t()
    assert rel(out, ref.float().to(DEV).to(torch.bfloat16)) < TOL


@pytest.mark.parametrize("m", [1, 4, 8, 16])
def test_megamoe_dsv4_matches_vllm(m):
    """End-to-end DSv4 Flash TP4 check against vllm_xpu_kernels and PyTorch reference."""
    try:
        import vllm_xpu_kernels._C  # noqa: F401
        import vllm_xpu_kernels._moe_C  # noqa: F401
        import vllm_xpu_kernels._xpu_C  # noqa: F401
        from vllm_xpu_kernels.fused_moe_interface import XpuFusedMoe
    except ImportError:
        pytest.skip("vllm_xpu_kernels not installed")

    h, i, e, k, isz = 4096, 512, 256, 6, 512
    scale, limit = 1.5, 10.0
    gen = torch.Generator(device=DEV).manual_seed(8500 + m)
    w13, s13, w2, s2 = weights(e, h, i, gen)
    x = (torch.randn(m, h, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    rw = (torch.randn(e, h, device=DEV, generator=gen) * 0.04).to(torch.bfloat16)
    bias = (torch.randn(e, device=DEV, generator=gen) * 0.1).to(torch.float32)
    gu_q, gu_s, gu_w = mxfp8_weight(2 * isz, h, gen)
    dn_q, dn_s, dn_w = mxfp8_weight(h, isz, gen)
    gu_s_km = gu_s.t().contiguous().t()
    dn_s_km = dn_s.t().contiguous().t()

    # 1. Verify vLLM topk_softplus_sqrt matches independent PyTorch reference.
    logits = torch.mm(x, rw.t(), out_dtype=torch.float32)
    ref_scores = torch.sqrt(torch.nn.functional.softplus(logits))
    ref_ids = torch.topk(ref_scores + bias.unsqueeze(0), k, dim=-1).indices.int()
    ref_w = ref_scores.gather(1, ref_ids.long())
    ref_w = ref_w / ref_w.sum(dim=-1, keepdim=True) * scale

    v_w = torch.empty(m, k, dtype=torch.float32, device=DEV)
    v_ids = torch.empty(m, k, dtype=torch.int32, device=DEV)
    v_src = torch.empty(m, k, dtype=torch.int32, device=DEV)
    torch.ops._moe_C.topk_softplus_sqrt(
        v_w, v_ids, v_src, logits, True, scale, bias, None, None, None, None, 0
    )
    assert torch.equal(v_ids, ref_ids)
    assert (v_w - ref_w).abs().max().item() < 1e-5

    # 2. Unfused vLLM-XPU path.
    p = lambda t, d: torch.nn.Parameter(t.clone().view(d), requires_grad=False)  # noqa: E731
    moe = XpuFusedMoe(
        w13=p(w13, torch.float4_e2m1fn_x2),
        w13_scales=p(s13, torch.float8_e8m0fnu),
        w13_bias=None,
        w2=p(w2, torch.float4_e2m1fn_x2),
        w2_scales=p(s2, torch.float8_e8m0fnu),
        w2_bias=None,
        n_experts_per_token=k,
        activation="silu",
        num_experts=e,
        gemm1_clamp_limit=limit,
    )
    vllm_prepack(moe)
    xq = torch.empty(m, h // 2, dtype=torch.uint8, device=DEV)
    xs = torch.empty(m, h // 32, dtype=torch.float8_e8m0fnu, device=DEV)
    torch.ops._C.per_token_group_quant_mxfp4(x, xq, xs, 32, 1e-10)
    vllm_out = torch.empty(m, h, dtype=torch.bfloat16, device=DEV)
    moe.apply(
        output=vllm_out,
        hidden_states=xq.view(torch.float4_e2m1fn_x2),
        topk_weights=v_w,
        topk_ids=v_ids,
        a1q_scale=xs,
        a2_scale=None,
    )
    q_x = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    s_x = torch.empty(m, h // 32, dtype=torch.float8_e8m0fnu, device=DEV)
    torch.ops._C.per_token_group_fp8_quant(
        x, q_x, s_x, 32, 1e-10, -448.0, 448.0, True, False, False
    )
    v_gu = torch.ops._xpu_C.fp8_gemm(
        q_x,
        gu_q.view(torch.float8_e4m3fn).t(),
        torch.bfloat16,
        s_x,
        gu_s_km.view(torch.float8_e8m0fnu).t(),
        None,
    )
    v_act = torch.empty(m, isz, dtype=torch.bfloat16, device=DEV)
    torch.ops._C.silu_and_mul_with_clamp(v_act, v_gu, limit, 1.0, 0.0)
    q_a = torch.empty_like(v_act, dtype=torch.float8_e4m3fn)
    s_a = torch.empty(m, isz // 32, dtype=torch.float8_e8m0fnu, device=DEV)
    torch.ops._C.per_token_group_fp8_quant(
        v_act, q_a, s_a, 32, 1e-10, -448.0, 448.0, True, False, False
    )
    vllm_out.add_(
        torch.ops._xpu_C.fp8_gemm(
            q_a,
            dn_q.view(torch.float8_e4m3fn).t(),
            torch.bfloat16,
            s_a,
            dn_s_km.view(torch.float8_e8m0fnu).t(),
            None,
        )
    )

    # 3. Fused MegaMOE with explicit router_scoring="sqrtsoftplus".
    ws = deepklox.megamoe_workspace(DEV, h, isz)
    out = deepklox.megamoe_decode(
        x,
        moe.w13.data.view(torch.uint8),
        moe.gemm1_wei_scales.view(torch.uint8),
        moe.w2.data.view(torch.uint8),
        moe.gemm2_wei_scales.view(torch.uint8),
        ws,
        router_weight=rw,
        router_bias=bias,
        router_scoring="sqrtsoftplus",
        routed_scaling_factor=scale,
        swiglu_limit=limit,
        shared_gate_up=gu_q.view(torch.float8_e4m3fn),
        shared_down=dn_q.view(torch.float8_e4m3fn),
        shared_gate_up_scale=gu_s_km.view(torch.float8_e8m0fnu),
        shared_down_scale=dn_s_km.view(torch.float8_e8m0fnu),
    )
    assert sync_clean(ws)

    ref = reference(x, ref_ids, ref_w, w13, s13, w2, s2, limit=limit).double().cpu()
    gu = mxfp8_qdq(x).double().cpu() @ gu_w.double().cpu().t()
    act = silu_mul(gu[:, :isz], gu[:, isz:], limit).to(torch.bfloat16)
    ref += mxfp8_qdq(act).double() @ dn_w.double().cpu().t()
    assert rel(out, ref.float().to(DEV).to(torch.bfloat16)) < TOL
    assert rel(out, vllm_out) < TOL


@pytest.mark.parametrize("h, i", [(4096, 512), (5120, 576)])
def test_megamoe_prepack_matches_vllm(h, i):
    """vLLM feeds MegaMOE the weights XpuFusedMoe.prepack_weights() wrote, not
    prepack_moe_weights_xe3's. The two prepacks live in separate repos and
    MegaMOE cannot tell a wrong layout from a right one (same shape and bytes
    count), so they must stay byte-identical. CI skips this without
    vllm_xpu_kernels; run it locally when bumping either side."""
    try:
        from vllm_xpu_kernels.fused_moe_interface import XpuFusedMoe
    except ImportError:
        pytest.skip("vllm_xpu_kernels not installed")

    e = 8
    gen = torch.Generator(device=DEV).manual_seed(6900 + h)
    w13, s13, w2, s2 = weights(e, h, i, gen)
    p = lambda t, d: torch.nn.Parameter(t.clone().view(d), requires_grad=False)  # noqa: E731
    moe = XpuFusedMoe(
        w13=p(w13, torch.float4_e2m1fn_x2),
        w13_scales=p(s13, torch.float8_e8m0fnu),
        w13_bias=None,
        w2=p(w2, torch.float4_e2m1fn_x2),
        w2_scales=p(s2, torch.float8_e8m0fnu),
        w2_bias=None,
        n_experts_per_token=6,
        activation="silu",
        num_experts=e,
        gemm1_clamp_limit=10.0,
    )
    vllm_prepack(moe)
    assert moe.b_prepacked
    assert torch.equal(
        moe.w13.data.view(torch.uint8), deepklox.prepack_moe_weights_xe3(w13)
    )
    assert torch.equal(
        moe.w2.data.view(torch.uint8), deepklox.prepack_moe_weights_xe3(w2)
    )
    # Scales keep their values; vLLM only switches them to a K-major view,
    # which MegaMOE also accepts.
    assert torch.equal(moe.gemm1_wei_scales.view(torch.uint8), s13)
    assert torch.equal(moe.gemm2_wei_scales.view(torch.uint8), s2)


@pytest.fixture(scope="module")
def vllm_mx8_layer():
    """A GLM-5.3-Flash TP8 MXFP8 layer (E 288, H 4096, I = Is = 256) whose routed weights XpuFusedMoe has
    rewritten in place: the tensors MegaMOE reads in vLLM."""
    pytest.importorskip("vllm_xpu_kernels._moe_C")
    pytest.importorskip("vllm_xpu_kernels._xpu_C")
    from vllm_xpu_kernels.fused_moe_interface import (
        XpuFusedMoe,
        xe3_grouped_gemm_b_prepack_group,
    )

    h, e, i = 4096, 288, 256
    gen = torch.Generator(device=DEV).manual_seed(6000)
    w13, s13 = mxfp8_routed_weights(e, 2 * i, h, gen)
    w2, s2 = mxfp8_routed_weights(e, h, i, gen)
    gu_q, gu_s, gu_w = mxfp8_weight(2 * i, h, gen)
    dn_q, dn_s, dn_w = mxfp8_weight(h, i, gen)
    p = lambda t: torch.nn.Parameter(t.clone(), requires_grad=False)  # noqa: E731
    gu_raw = (gu_q.view(torch.float8_e4m3fn), gu_s.view(torch.float8_e8m0fnu))
    dn_raw = (dn_q.view(torch.float8_e4m3fn), dn_s.view(torch.float8_e8m0fnu))
    moe = XpuFusedMoe(
        w13=p(w13.view(torch.float8_e4m3fn)),
        w13_scales=p(s13),
        w13_bias=None,
        w2=p(w2.view(torch.float8_e4m3fn)),
        w2_scales=p(s2),
        w2_bias=None,
        n_experts_per_token=8,
        activation="silu",
        num_experts=e,
        gemm1_clamp_limit=10.0,
    )
    vllm_prepack(moe)
    yield dict(
        h=h,
        e=e,
        i=i,
        moe=moe,
        group=xe3_grouped_gemm_b_prepack_group("mxfp8"),
        raw=(w13, s13, w2, s2),
        shared=dict(
            shared_gate_up=gu_q.view(torch.float8_e4m3fn),
            shared_down=dn_q.view(torch.float8_e4m3fn),
            shared_gate_up_scale=gu_s.t().contiguous().t().view(torch.float8_e8m0fnu),
            shared_down_scale=dn_s.t().contiguous().t().view(torch.float8_e8m0fnu),
        ),
        shared_raw=(gu_raw, dn_raw),
        shared_buf=deepklox.megamoe_pack_shared_expert(
            *gu_raw, *dn_raw, moe.gemm1_wei_scales, moe.gemm2_wei_scales
        ),
        shared_ref=(gu_w.float().cpu(), dn_w.float().cpu()),
        cache={},
    )
    torch.xpu.empty_cache()


def test_megamoe_mxfp8_packed_shared_vllm_layout(vllm_mx8_layer):
    """megamoe_pack_shared_expert lays the MXFP8 shared expert out as XpuFusedMoe lays out one routed expert:
    vLLM's prepack_xe3_grouped_gemm_weight image of [K, N] and N-dense e8m0 scales, byte for byte."""
    from vllm_xpu_kernels.fused_moe_interface import prepack_xe3_grouped_gemm_weight

    parts = []
    for w, s in vllm_mx8_layer["shared_raw"]:
        img = prepack_xe3_grouped_gemm_weight(w.t().contiguous()[None], "mxfp8")
        parts += [
            img.view(torch.uint8).view(-1),
            s.view(torch.uint8).t().contiguous().view(-1),
        ]
    assert torch.equal(vllm_mx8_layer["shared_buf"], torch.cat(parts))


def test_megamoe_mxfp8_vllm_layout(vllm_mx8_layer):
    """XpuFusedMoe leaves the MXFP8 routed weights as the grouped GEMM's prepacked [E, K, N] (2 K atoms a
    group) with N-dense e8m0 scales: the layout MegaMOE reads."""
    L = vllm_mx8_layer
    moe, e, h, i = L["moe"], L["e"], L["h"], L["i"]
    assert L["group"] == 2 and moe.recipe == "mxfp8" and moe.b_prepacked
    assert moe.w13.shape == (e, h, 2 * i) and moe.w13.is_contiguous()
    assert moe.w2.shape == (e, i, h) and moe.w2.is_contiguous()
    assert moe.w13.dtype == moe.w2.dtype == torch.float8_e4m3fn
    w13, _, w2, _ = L["raw"]
    assert torch.equal(
        moe.w13.view(torch.uint8),
        prepack_kn(w13.view(torch.float8_e4m3fn)).view(torch.uint8),
    )
    assert torch.equal(
        moe.w2.view(torch.uint8),
        prepack_kn(w2.view(torch.float8_e4m3fn)).view(torch.uint8),
    )
    for s, n, k in ((moe.gemm1_wei_scales, 2 * i, h), (moe.gemm2_wei_scales, h, i)):
        assert s.shape == (e, n, k // 32) and s.dtype == torch.float8_e8m0fnu
        assert s.stride(1) == 1


@pytest.mark.parametrize("shared", ["dense", "packed"])
@pytest.mark.parametrize("routing", ["random", "hot"])
@pytest.mark.parametrize("m", [1, 4, 16])
def test_megamoe_mxfp8_on_vllm_weights(vllm_mx8_layer, m, routing, shared):
    """MegaMOE on the very tensors XpuFusedMoe holds (no copy), with a dense or packed MXFP8 shared expert,
    swiglu_limit 10 and routed_scaling_factor 2.5, against the W8A8 reference of the checkpoint weights.
    hot: every token on the same 8 experts (up to 16 rows an expert)."""
    L = vllm_mx8_layer
    moe, e, k, h = L["moe"], L["e"], 8, L["h"]
    gen = torch.Generator(device=DEV).manual_seed(6100 + m)
    x = (torch.randn(m, h, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    if routing == "hot":
        ids = torch.arange(k, device=DEV, dtype=torch.int32).repeat(m, 1)
    else:
        ids = torch.stack(
            [torch.randperm(e, device=DEV, generator=gen)[:k] for _ in range(m)]
        ).int()
    wts = torch.rand(m, k, device=DEV, generator=gen) + 0.1
    if shared == "dense":
        ws, kw = deepklox.megamoe_workspace(DEV, h, L["i"]), L["shared"]
    else:
        ws = deepklox.megamoe_workspace(DEV, h)
        kw = dict(shared_expert=L["shared_buf"], shared_mod=1)
    out = deepklox.megamoe_decode(
        x,
        moe.w13,
        moe.gemm1_wei_scales,
        moe.w2,
        moe.gemm2_wei_scales,
        ws,
        topk_ids=ids,
        topk_weights=wts,
        routed_scaling_factor=2.5,
        swiglu_limit=10.0,
        **kw,
    )
    ref = reference_mxfp8(
        x,
        ids,
        wts * 2.5,
        *L["raw"],
        10.0,
        L["shared_ref"],
        None,
        L["cache"],
    )
    assert rel(out, ref) < MX8_TOL
    assert sync_clean(ws)


# HY4 MoE block per rank: H 6144, 256 experts top-8, sigmoid + e_score_correction_bias router
# (BF16 weight, fp32 scores), routed_scaling_factor 2.827, MXFP8 routed experts with swiglu_limit 10 and a
# packed MXFP8 shared expert of the routed size that is not clamped; I = Is = 2048 / TP.
HY4_H, HY4_E, HY4_K, HY4_SCALE, HY4_LIMIT = 6144, 256, 8, 2.827, 10.0
# Against the reference: at H 6144 an activation group's e8m0 scale can flip at a rounding boundary (one
# row ~5e-3 off; a missing expert is ~1e-1). Against the caller-ids path: fp32 atomic order and unit widths,
# which can move a bf16 output by one ulp.
HY4_TOL, HY4_IDS_TOL = 1e-2, 1e-3


@pytest.fixture(scope="module", params=[8, 1], ids=["tp8", "tp1"])
def hy4_layer(request):
    """One TP rank of an HY4 MXFP8 MoE layer (random weights; table entry E is the shared expert) and a cache
    of the dequantized experts the reference used."""
    tp = request.param
    h, e, i = HY4_H, HY4_E, 2048 // tp
    gen = torch.Generator(device=DEV).manual_seed(6000 + tp)
    w13, s13 = mxfp8_routed_weights(e + 1, 2 * i, h, gen)
    w2, s2 = mxfp8_routed_weights(e + 1, h, i, gen)
    # K-major scales, as vLLM keeps them.
    s13 = s13.transpose(1, 2).contiguous().transpose(1, 2)
    s2 = s2.transpose(1, 2).contiguous().transpose(1, 2)
    router = (torch.randn(e, h, device=DEV, generator=gen) * 0.04).to(torch.bfloat16)
    # HY4's biases lie in [-0.25, 0.06].
    bias = torch.rand(e, device=DEV, generator=gen) * 0.3 - 0.25
    e4 = torch.float8_e4m3fn
    yield dict(
        tp=tp,
        i=i,
        raw=(w13, s13, w2, s2),
        router=router,
        bias=bias,
        packed=(
            prepack_kn(w13[:e].view(e4)),
            s13[:e].view(torch.float8_e8m0fnu),
            prepack_kn(w2[:e].view(e4)),
            s2[:e].view(torch.float8_e8m0fnu),
        ),
        shared=deepklox.megamoe_pack_shared_expert(
            w13[e].view(e4), s13[e], w2[e].view(e4), s2[e], s13[:e], s2[:e]
        ),
        cache={},
    )
    torch.xpu.empty_cache()


def hy4_route(x, router, bias, scale=HY4_SCALE, k=HY4_K):
    """HYV4TopkRouter in float64: top-k of sigmoid(x . router^T) + bias, the picks' sigmoid renormalized."""
    sig = torch.sigmoid(x.double().cpu() @ router.double().cpu().T)
    ids = (sig + bias.double().cpu()).topk(k, dim=1).indices
    w = sig.gather(1, ids)
    return ids, w / w.sum(1, keepdim=True) * scale


def hy4_reference(L, x, ids, wts, shared_rows, limit=HY4_LIMIT, shared_limit=None):
    """W8A8 block in float32 on the CPU: the routed pairs (global ids, -1: none) clamped by limit, the shared
    expert (entry E, weight 1) on shared_rows clamped by shared_limit."""
    w13, s13, w2, s2 = L["raw"]
    i = L["i"]
    xq = mxfp8_qdq(x).cpu()
    y = torch.zeros(x.shape, dtype=torch.float32)
    for t in range(x.shape[0]):
        pairs = [(e, w, limit) for e, w in zip(ids[t].tolist(), wts[t].tolist())]
        if t in shared_rows:
            pairs.append((HY4_E, 1.0, shared_limit))
        for e, wk, lim in pairs:
            if e < 0:
                continue
            if e not in L["cache"]:
                L["cache"][e] = (
                    mxfp8_dequant(w13[e], s13[e]).float(),
                    mxfp8_dequant(w2[e], s2[e]).float(),
                )
            gu = L["cache"][e][0] @ xq[t]
            act = mxfp8_qdq(silu_mul(gu[:i], gu[i:], lim))
            y[t] += wk * (L["cache"][e][1] @ act)
    return y.to(x.device).to(torch.bfloat16)


def hy4_ids_call(L, x, ws, ids, wts, limit=HY4_LIMIT, clamp_shared=False):
    """The same block through caller ids (global ids; weights already scaled) on the same packed tables."""
    return deepklox.megamoe_decode(
        x,
        *L["packed"],
        ws,
        topk_ids=ids.int().to(DEV),
        topk_weights=(wts / HY4_SCALE).float().to(DEV),
        routed_scaling_factor=HY4_SCALE,
        swiglu_limit=limit,
        shared_expert=L["shared"],
        shared_mod=1,
        clamp_shared=clamp_shared,
    )


def hy4_call(L, x, ws, **kw):
    kw.setdefault("shared_mod", 1)
    return deepklox.megamoe_decode(
        x,
        *L["packed"],
        ws,
        router_weight=L["router"],
        router_bias=kw.pop("bias", L["bias"]),
        routed_scaling_factor=HY4_SCALE,
        swiglu_limit=kw.pop("limit", HY4_LIMIT),
        shared_expert=L["shared"] if kw["shared_mod"] else None,
        clamp_shared=kw.pop("clamp_shared", False),
        **kw,
    )


# Decode batch sizes: both token-count instances, one token, and experts with more than 8 rows (hot).
HY4_MS = get_scope_params(
    {"default": list(range(1, 17))}, {"default": [1, 2, 3, 8, 9, 16]}
)


@pytest.mark.parametrize("routing", ["random", "hot"])
@pytest.mark.parametrize("m", HY4_MS)
def test_megamoe_hy4_block(hy4_layer, m, routing):
    """The whole HY4 block in one call (router, MXFP8 routed experts clamped, unclamped packed MXFP8 shared
    expert) matches a reference that routes with float64 scores; hot: 8 experts' bias wins on every token, so
    each holds up to 16 rows (two row groups)."""
    L = hy4_layer
    if routing == "hot" and m not in (1, 9, 16):
        pytest.skip("not in this test scope")
    gen = torch.Generator(device=DEV).manual_seed(6100 + 31 * m + L["tp"])
    x = (torch.randn(m, HY4_H, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    bias = L["bias"].clone()
    if routing == "hot":
        bias[torch.randperm(HY4_E, device=DEV, generator=gen)[:HY4_K]] += 2.0
    ws = deepklox.megamoe_workspace(DEV, HY4_H)
    ids, wts = hy4_route(x, L["router"], bias)
    ref = hy4_reference(L, x, ids, wts, range(m))
    for _ in range(2):
        out = hy4_call(L, x, ws, bias=bias)
        assert rel(out, ref) < HY4_TOL
        assert sync_clean(ws)
    assert rel(out, hy4_ids_call(L, x, ws, ids, wts)) < HY4_IDS_TOL
    assert sync_clean(ws)


def test_megamoe_hy4_router_fp32_order(hy4_layer):
    """The router orders the experts by fp32 scores: choice values 3e-5 apart (bf16 logits are ~8e-3 apart
    near 1) pick the reference's experts."""
    L = hy4_layer
    if L["tp"] != 8:
        pytest.skip("one TP size is enough")
    m = 4
    gen = torch.Generator(device=DEV).manual_seed(6200)
    x = (torch.randn(m, HY4_H, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    sig = torch.sigmoid(x[0].double().cpu() @ L["router"].double().cpu().T)
    # Token 0: sigmoid + bias is a permutation of 0, 3e-5, 6e-5, ...
    target = torch.randperm(HY4_E, generator=torch.Generator().manual_seed(1)).double()
    bias = (target * 3e-5 - sig).float().to(DEV)
    ws = deepklox.megamoe_workspace(DEV, HY4_H)
    ids, wts = hy4_route(x, L["router"], bias)
    assert set(ids[0].tolist()) == set(target.topk(HY4_K).indices.tolist())
    out = hy4_call(L, x, ws, bias=bias)
    assert rel(out, hy4_reference(L, x, ids, wts, range(m))) < HY4_TOL
    assert rel(out, hy4_ids_call(L, x, ws, ids, wts)) < HY4_IDS_TOL
    assert sync_clean(ws)


@pytest.mark.parametrize("m", [1, 4, 12])
@pytest.mark.parametrize("clamp_shared", [False, True])
def test_megamoe_hy4_shared_clamp(hy4_layer, m, clamp_shared):
    """swiglu_limit on the routed experts only (clamp_shared False, HY4) or on both; a small limit makes the
    difference visible."""
    L = hy4_layer
    if L["tp"] != 8:
        pytest.skip("one TP size is enough")
    limit = 0.02
    gen = torch.Generator(device=DEV).manual_seed(6300 + m)
    x = (torch.randn(m, HY4_H, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    ws = deepklox.megamoe_workspace(DEV, HY4_H)
    ids, wts = hy4_route(x, L["router"], L["bias"])
    ref = hy4_reference(
        L, x, ids, wts, range(m), limit, limit if clamp_shared else None
    )
    other = hy4_reference(
        L, x, ids, wts, range(m), limit, None if clamp_shared else limit
    )
    assert rel(other, ref) > 10 * HY4_TOL
    out = hy4_call(L, x, ws, limit=limit, clamp_shared=clamp_shared)
    assert rel(out, ref) < HY4_TOL
    ids_out = hy4_ids_call(L, x, ws, ids, wts, limit, clamp_shared)
    assert rel(out, ids_out) < HY4_IDS_TOL
    assert sync_clean(ws)


@pytest.mark.parametrize("m", [1, 2, 5, 16])
@pytest.mark.parametrize("shared", [True, False])
def test_megamoe_hy4_expert_parallel(hy4_layer, m, shared):
    """Rank 3 of EP 8 holds experts [96, 128); the shared expert goes to the tokens t % 8 == 3 (or none); a
    token with nothing on this rank gets a zero row."""
    L = hy4_layer
    if L["tp"] != 8:
        pytest.skip("one TP size is enough")
    ep, rank = 8, 3
    n_local = HY4_E // ep
    start = rank * n_local
    w13, s13, w2, s2 = L["packed"]
    # This rank's slice of the routed tables.
    sl = slice(start, start + n_local)
    gen = torch.Generator(device=DEV).manual_seed(6400 + m)
    x = (torch.randn(m, HY4_H, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    ws = deepklox.megamoe_workspace(DEV, HY4_H)
    ids, wts = hy4_route(x, L["router"], L["bias"])
    rows = [t for t in range(m) if shared and t % ep == rank]
    local = torch.where((ids >= start) & (ids < start + n_local), ids, -1)
    ref = hy4_reference(L, x, local, wts, rows)
    for _ in range(2):
        out = deepklox.megamoe_decode(
            x,
            w13[sl],
            s13[sl],
            w2[sl],
            s2[sl],
            ws,
            router_weight=L["router"],
            router_bias=L["bias"],
            routed_scaling_factor=HY4_SCALE,
            swiglu_limit=HY4_LIMIT,
            expert_start=start,
            shared_mod=ep if shared else 0,
            shared_rem=rank,
            shared_expert=L["shared"] if shared else None,
            clamp_shared=False,
        )
        dead = [t for t in range(m) if t not in rows and not (local[t] >= 0).any()]
        if dead:
            assert not out[dead].any()
        live = [t for t in range(m) if t not in dead]
        if live:
            assert rel(out[live], ref[live]) < HY4_TOL
        assert sync_clean(ws)


def test_megamoe_hy4_graph(hy4_layer):
    """The HY4 block replays in an XPU graph with the same result as eager calls."""
    L = hy4_layer
    if L["tp"] != 8:
        pytest.skip("one TP size is enough")
    m = 3
    gen = torch.Generator(device=DEV).manual_seed(6500)
    x = (torch.randn(m, HY4_H, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    ws = deepklox.megamoe_workspace(DEV, HY4_H)
    out = torch.empty(m, HY4_H, dtype=torch.bfloat16, device=DEV)
    eager = hy4_call(L, x, ws).clone()
    g = torch.xpu.XPUGraph()
    with torch.xpu.graph(g):
        hy4_call(L, x, ws, out=out)
    for _ in range(3):
        out.zero_()
        g.replay()
        torch.xpu.synchronize()
        assert rel(out, eager) < 1e-4
        assert sync_clean(ws)


def test_megamoe_supported_hy4():
    """megamoe_supported takes the HY4 block (sigmoid router, MXFP8 routed, packed MXFP8 shared) at TP 8 and
    TP 1, and rejects the dense MXFP8 shared expert with the router."""
    for i in (256, 2048):
        for m in (1, 16):
            ok, why = deepklox.megamoe_supported(
                HY4_E,
                HY4_K,
                HY4_H,
                i,
                num_tokens=m,
                router=True,
                router_scoring="sigmoid",
                routed="mxfp8",
                shared="mxfp8_packed",
                shared_intermediate=i,
                swiglu_limit=HY4_LIMIT,
            )
            assert ok, why
    ok, _ = deepklox.megamoe_supported(
        HY4_E,
        HY4_K,
        HY4_H,
        256,
        router=True,
        router_scoring="sigmoid",
        routed="mxfp8",
        shared="mxfp8",
        shared_intermediate=256,
    )
    assert not ok


@pytest.mark.parametrize(
    "m,pad_mask,shared,use_router",
    [
        (16, [False] * 12 + [True] * 4, True, True),
        (8, [False, True, False, True, False, True, False, True], True, True),
        (16, [True] * 16, True, True),
        (16, [True] * 16, False, True),
        (1, [True], True, True),
        (1, [True], False, True),
        (8, [False] * 5 + [True] * 3, False, False),
        (1, [True], False, False),
    ],
)
def test_megamoe_is_padding(m, pad_mask, shared, use_router):
    """is_padding skips routed experts for padded rows, zeroes padded outputs,
    matches unpadded execution on active rows, and resets sync counters."""
    h, i, e, k, isz = 4096, 512, 256, 6, 512
    scale, limit = 1.5, 10.0
    gen = torch.Generator(device=DEV).manual_seed(9100 + m + (10 if shared else 0))
    w13, s13, w2, s2 = weights(e, h, i, gen)
    p13 = deepklox.prepack_moe_weights_xe3(w13)
    p2 = deepklox.prepack_moe_weights_xe3(w2)
    x = (torch.randn(m, h, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    is_pad = torch.tensor(pad_mask, dtype=torch.bool, device=DEV)
    pad_idx = [idx for idx, flag in enumerate(pad_mask) if flag]
    if pad_idx:
        # Inject non-finite values in padded rows to ensure they never leak into output.
        x[pad_idx[0], :16] = float("nan")
        if len(pad_idx) > 1:
            x[pad_idx[-1], :16] = float("inf")

    kw = dict(routed_scaling_factor=scale, swiglu_limit=limit)
    if use_router:
        rw = (torch.randn(e, h, device=DEV, generator=gen) * 0.04).to(torch.bfloat16)
        bias = (torch.randn(e, device=DEV, generator=gen) * 0.1).to(torch.float32)
        kw.update(router_weight=rw, router_bias=bias, router_scoring="sqrtsoftplus")
    else:
        ids = torch.stack(
            [torch.randperm(e, device=DEV, generator=gen)[:k] for _ in range(m)]
        ).int()
        wts = torch.rand(m, k, device=DEV, generator=gen)
        kw.update(topk_ids=ids, topk_weights=wts)
    if shared:
        gu_q, gu_s, gu_w = mxfp8_weight(2 * isz, h, gen)
        dn_q, dn_s, dn_w = mxfp8_weight(h, isz, gen)
        kw.update(
            shared_gate_up=gu_q.view(torch.float8_e4m3fn),
            shared_down=dn_q.view(torch.float8_e4m3fn),
            shared_gate_up_scale=gu_s.t().contiguous().t().view(torch.float8_e8m0fnu),
            shared_down_scale=dn_s.t().contiguous().t().view(torch.float8_e8m0fnu),
        )

    ws = deepklox.megamoe_workspace(DEV, h, isz if shared else 0)
    out = deepklox.megamoe_decode(x, p13, s13, p2, s2, ws, is_padding=is_pad, **kw)
    assert sync_clean(ws)

    # Padded rows must be exact zero (even with NaN/Inf inputs).
    if pad_idx:
        assert torch.equal(out[pad_idx], torch.zeros_like(out[pad_idx]))

    # Active rows must match both independent PyTorch reference and unpadded MegaMOE.
    act_idx = [idx for idx, flag in enumerate(pad_mask) if not flag]
    if act_idx:
        x_act = x[act_idx].contiguous()
        kw_act = dict(kw)
        if use_router:
            logits = (x_act.float() @ rw.float().t()).float()
            scores = torch.sqrt(torch.nn.functional.softplus(logits))
            ref_ids = torch.topk(scores + bias.unsqueeze(0), k, dim=-1).indices.int()
            ref_wts = scores.gather(1, ref_ids.long())
            ref_wts = ref_wts / ref_wts.sum(dim=-1, keepdim=True) * scale
        else:
            ref_ids = kw["topk_ids"][act_idx].contiguous()
            ref_wts = kw["topk_weights"][act_idx].contiguous() * scale
            kw_act["topk_ids"] = ref_ids
            kw_act["topk_weights"] = kw["topk_weights"][act_idx].contiguous()
        ref_pt = (
            reference(x_act, ref_ids, ref_wts, w13, s13, w2, s2, limit=limit)
            .double()
            .cpu()
        )
        if shared:
            gu = mxfp8_qdq(x_act).double().cpu() @ gu_w.double().cpu().t()
            act = silu_mul(gu[:, :isz], gu[:, isz:], limit).to(torch.bfloat16)
            ref_pt += mxfp8_qdq(act).double() @ dn_w.double().cpu().t()
        assert rel(out[act_idx], ref_pt.float().to(DEV).to(torch.bfloat16)) < TOL

        ref_mega = deepklox.megamoe_decode(x_act, p13, s13, p2, s2, ws, **kw_act)
        assert sync_clean(ws)
        assert rel(out[act_idx], ref_mega) < 1e-3


def test_megamoe_is_padding_xpugraph_and_rejects():
    """is_padding works across XPUGraph replays with mutated mask and rejects invalid inputs."""
    h, i, e, isz, m = 4096, 512, 256, 512, 16
    gen = torch.Generator(device=DEV).manual_seed(9200)
    w13, s13, w2, s2 = weights(e, h, i, gen)
    p13 = deepklox.prepack_moe_weights_xe3(w13)
    p2 = deepklox.prepack_moe_weights_xe3(w2)
    x = (torch.randn(m, h, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    rw = (torch.randn(e, h, device=DEV, generator=gen) * 0.04).to(torch.bfloat16)
    bias = (torch.randn(e, device=DEV, generator=gen) * 0.1).to(torch.float32)
    gu_q, gu_s, gu_w = mxfp8_weight(2 * isz, h, gen)
    dn_q, dn_s, dn_w = mxfp8_weight(h, isz, gen)
    ws = deepklox.megamoe_workspace(DEV, h, isz)

    kw = dict(
        router_weight=rw,
        router_bias=bias,
        router_scoring="sqrtsoftplus",
        routed_scaling_factor=1.5,
        swiglu_limit=10.0,
        shared_gate_up=gu_q.view(torch.float8_e4m3fn),
        shared_down=dn_q.view(torch.float8_e4m3fn),
        shared_gate_up_scale=gu_s.t().contiguous().t().view(torch.float8_e8m0fnu),
        shared_down_scale=dn_s.t().contiguous().t().view(torch.float8_e8m0fnu),
    )

    # Capture graph with 12 active + 4 padded, then mutate mask to 6 active + 10 padded and replay.
    is_pad = torch.tensor([False] * 12 + [True] * 4, dtype=torch.bool, device=DEV)
    out = torch.empty_like(x)
    s = torch.xpu.Stream()
    s.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(s):
        deepklox.megamoe_decode(
            x, p13, s13, p2, s2, ws, out=out, is_padding=is_pad, **kw
        )
        torch.xpu.synchronize()
        g = torch.xpu.XPUGraph()
        with torch.xpu.graph(g):
            deepklox.megamoe_decode(
                x, p13, s13, p2, s2, ws, out=out, is_padding=is_pad, **kw
            )
    torch.xpu.current_stream().wait_stream(s)

    is_pad[:6] = False
    is_pad[6:] = True
    g.replay()
    torch.xpu.synchronize()
    assert sync_clean(ws)
    assert torch.equal(out[6:], torch.zeros_like(out[6:]))
    x6 = x[:6].contiguous()
    logits6 = (x6.float() @ rw.float().t()).float()
    scores6 = torch.sqrt(torch.nn.functional.softplus(logits6))
    ids6 = torch.topk(scores6 + bias.unsqueeze(0), 6, dim=-1).indices.int()
    wts6 = scores6.gather(1, ids6.long())
    wts6 = wts6 / wts6.sum(dim=-1, keepdim=True) * 1.5
    ref6_pt = reference(x6, ids6, wts6, w13, s13, w2, s2, limit=10.0).double().cpu()
    gu6 = mxfp8_qdq(x6).double().cpu() @ gu_w.double().cpu().t()
    act6 = silu_mul(gu6[:, :isz], gu6[:, isz:], 10.0).to(torch.bfloat16)
    ref6_pt += mxfp8_qdq(act6).double() @ dn_w.double().cpu().t()
    assert rel(out[:6], ref6_pt.float().to(DEV).to(torch.bfloat16)) < TOL
    ref6 = deepklox.megamoe_decode(x6, p13, s13, p2, s2, ws, **kw)
    assert rel(out[:6], ref6) < 1e-3

    # Rejections: wrong dtype, wrong length, 2D tensor.
    with pytest.raises(RuntimeError):
        deepklox.megamoe_decode(
            x, p13, s13, p2, s2, ws, is_padding=is_pad.to(torch.int32), **kw
        )
    with pytest.raises(RuntimeError):
        deepklox.megamoe_decode(
            x, p13, s13, p2, s2, ws, is_padding=is_pad[:8].contiguous(), **kw
        )
    with pytest.raises(RuntimeError):
        deepklox.megamoe_decode(
            x, p13, s13, p2, s2, ws, is_padding=is_pad.view(1, m), **kw
        )


def test_softmax256_router():
    """256-expert top-8 softmax router across few-token, 8-token, and 16-token paths."""
    if not (hasattr(deepklox._C, "is_xe3p") and deepklox._C.is_xe3p()):
        pytest.skip("MegaMOE requires Xe3P")
    assert deepklox.megamoe_supported(256, 8, 2048, 512, router=True) == (True, "")
    assert deepklox.megamoe_supported(
        256, 8, 2048, 512, router=True, shared="mxfp8", shared_intermediate=512
    ) == (True, "")
    # BF16 routed experts query contract (w16 up to W16_MAX_TOKENS=4, caller router).
    assert deepklox.megamoe_supported(
        256,
        8,
        2048,
        512,
        num_tokens=4,
        router=False,
        routed="bf16",
        shared="bf16_gated",
        shared_intermediate=512,
    ) == (True, "")
    assert not deepklox.megamoe_supported(
        256,
        8,
        2048,
        512,
        num_tokens=5,
        router=False,
        routed="bf16",
        shared="bf16_gated",
        shared_intermediate=512,
    )[0]
    assert not deepklox.megamoe_supported(
        256, 8, 2048, 512, router=True, routed="bf16"
    )[0]
    # The existing 512-expert BF16 softmax router (test_megamoe_w16_block).
    assert deepklox.megamoe_supported(
        512,
        10,
        2560,
        320,
        num_tokens=4,
        router=True,
        routed="bf16",
        shared="bf16_gated",
        shared_intermediate=320,
    ) == (True, "")
    # megamoe_supported rejects the same invalid BF16 inputs as megamoe_decode.
    assert not deepklox.megamoe_supported(256, 8, 0, 512, routed="bf16")[0]
    assert not deepklox.megamoe_supported(0, 8, 2048, 512, routed="bf16")[0]
    assert not deepklox.megamoe_supported(
        256, 8, 2048, 512, router=False, router_scoring="invalid", routed="bf16"
    )[0]
    assert not deepklox.megamoe_supported(
        256, 8, 2048, 512, router=False, router_scoring="sigmoid", routed="bf16"
    )[0]

    e, k, h, inter, isz = 256, 8, 2048, 512, 512
    g = torch.Generator(device=DEV).manual_seed(91)
    w13, s13, w2, s2 = weights(e, h, inter, g)
    p13 = deepklox.prepack_moe_weights_xe3(w13)
    p2 = deepklox.prepack_moe_weights_xe3(w2)
    rw = (torch.randn(e, h, device=DEV, generator=g) * 0.04).to(torch.bfloat16)
    gu = (torch.randn(2 * isz, h, device=DEV, generator=g) * 0.02).to(torch.bfloat16)
    dn = (torch.randn(h, isz, device=DEV, generator=g) * 0.04).to(torch.bfloat16)
    gate = (torch.randn(h, device=DEV, generator=g) * 0.02).to(torch.bfloat16)
    gu_q, gu_s, gu_w = mxfp8_weight(2 * isz, h, g)
    dn_q, dn_s, dn_w = mxfp8_weight(h, isz, g)
    ws = deepklox.megamoe_workspace(DEV, h, isz)

    def ref_softmax256(
        x,
        logits_bf16,
        *,
        shared=None,
        limit=None,
        scale=1.0,
        w13=w13,
        s13=s13,
        w2=w2,
        s2=s2,
        gu=gu,
        dn=dn,
        gate=gate,
        gu_w=gu_w,
        dn_w=dn_w,
        isz=isz,
    ):
        lf = logits_bf16.float()
        ids = torch.sort(lf, dim=-1, descending=True, stable=True).indices[:, :k]
        wts = torch.softmax(lf.gather(-1, ids), dim=-1) * scale
        sh_arg = (gu, dn, gate) if shared == "bf16_gated" else None
        out = reference(x, ids.int(), wts, w13, s13, w2, s2, sh_arg, limit=limit)
        if shared == "mxfp8":
            s_gu = mxfp8_qdq(x).double().cpu() @ gu_w.double().cpu().t()
            s_act = silu_mul(s_gu[:, :isz], s_gu[:, isz:], limit).to(torch.bfloat16)
            s_dn = mxfp8_qdq(s_act).double() @ dn_w.double().cpu().t()
            out = out + s_dn.float().to(DEV)
        return out.to(torch.bfloat16)

    # M=1..4 (megamoe_small), M=8 (OneUnitTasks and TailSplit), M=15..16 (16-token persistent barrier).
    softmax256_ms = get_scope_params(
        {"default": (1, 2, 3, 4, 5, 8, 15, 16)},
        {"default": (1, 4, 8, 16)},
    )
    for m in softmax256_ms:
        x = (torch.randn(m, h, device=DEV, generator=g) * 0.5).to(torch.bfloat16)
        logits_out = torch.empty(m, e, dtype=torch.bfloat16, device=DEV)

        # Routed only + caller logits buffer + caller-provided logits without router_weight.
        out = deepklox.megamoe_decode(
            x, p13, s13, p2, s2, ws, router_weight=rw, logits=logits_out
        )
        ref_logits = x.double().cpu() @ rw.double().cpu().t()
        ref_logits_bf16 = ref_logits.float().to(DEV).to(torch.bfloat16)
        ref = ref_softmax256(x, logits_out)
        assert sync_clean(ws)
        # The FP32 router GEMM can differ from the float64 reference by one
        # bf16 ulp (relative ulp <= 2^-7 ~= 7.8e-3); measured max 3.81e-5.
        assert max_rel_abs(logits_out, ref_logits_bf16) < 1e-2
        logits_sorted = torch.sort(ref_logits_bf16.float(), dim=-1, descending=True)
        # bf16 rounding can tie the 8th/9th logits; compare the indices only
        # when they are separated.
        if (logits_sorted.values[:, k - 1] - logits_sorted.values[:, k]).min() > 1e-3:
            ids_kernel = torch.topk(logits_out.float(), k, dim=-1).indices
            assert torch.equal(ids_kernel, logits_sorted.indices[:, :k])
        assert rel(out, ref) < TOL
        assert max_rel_abs(out, ref) < 1.5e-2

        out_from_logits = deepklox.megamoe_decode(
            x, p13, s13, p2, s2, ws, logits=logits_out
        )
        assert sync_clean(ws)
        assert rel(out_from_logits, ref) < TOL
        assert max_rel_abs(out_from_logits, ref) < 1.5e-2

        # BF16 gated shared expert + SwiGLU clamp + routed_scaling_factor.
        logits_sh = torch.empty(m, e, dtype=torch.bfloat16, device=DEV)
        out_sh = deepklox.megamoe_decode(
            x,
            p13,
            s13,
            p2,
            s2,
            ws,
            router_weight=rw,
            logits=logits_sh,
            shared_gate_up=gu,
            shared_down=dn,
            shared_gate=gate,
            swiglu_limit=7.0,
            clamp_shared=True,
            routed_scaling_factor=1.25,
        )
        assert sync_clean(ws)
        lf = logits_sh.float()
        ids = torch.sort(lf, dim=-1, descending=True, stable=True).indices[:, :k].int()
        wts = torch.softmax(lf.gather(-1, ids.long()), dim=-1)
        out_sh_given = deepklox.megamoe_decode(
            x,
            p13,
            s13,
            p2,
            s2,
            ws,
            topk_ids=ids,
            topk_weights=wts,
            shared_gate_up=gu,
            shared_down=dn,
            shared_gate=gate,
            swiglu_limit=7.0,
            clamp_shared=True,
            routed_scaling_factor=1.25,
        )
        assert sync_clean(ws)
        assert rel(out_sh, out_sh_given) < 1e-3
        assert max_rel_abs(out_sh, out_sh_given) < 2e-2
        ref_sh = ref_softmax256(
            x, logits_sh, shared="bf16_gated", limit=7.0, scale=1.25
        )
        assert rel(out_sh, ref_sh) < 1.5e-2
        assert max_rel_abs(out_sh, ref_sh) < 2e-2

        # MXFP8 shared expert on both 8-token and 16-token persistent paths.
        out_mx8 = deepklox.megamoe_decode(
            x,
            p13,
            s13,
            p2,
            s2,
            ws,
            router_weight=rw,
            shared_gate_up=gu_q.view(torch.float8_e4m3fn),
            shared_down=dn_q.view(torch.float8_e4m3fn),
            shared_gate_up_scale=gu_s.view(torch.float8_e8m0fnu),
            shared_down_scale=dn_s.view(torch.float8_e8m0fnu),
        )
        ref_mx8 = ref_softmax256(x, logits_out, shared="mxfp8")
        assert sync_clean(ws)
        assert rel(out_mx8, ref_mx8) < TOL
        assert max_rel_abs(out_mx8, ref_mx8) < 1.5e-2

        # The same with the routed and shared SwiGLU clamp (mx8_clamp_8/16).
        out_mx8_clamp = deepklox.megamoe_decode(
            x,
            p13,
            s13,
            p2,
            s2,
            ws,
            router_weight=rw,
            shared_gate_up=gu_q.view(torch.float8_e4m3fn),
            shared_down=dn_q.view(torch.float8_e4m3fn),
            shared_gate_up_scale=gu_s.view(torch.float8_e8m0fnu),
            shared_down_scale=dn_s.view(torch.float8_e8m0fnu),
            swiglu_limit=7.0,
        )
        ref_mx8_clamp = ref_softmax256(x, logits_out, shared="mxfp8", limit=7.0)
        assert sync_clean(ws)
        # Clamp + MXFP8 activation quantize: measured rel 1.13e-2 (bf16
        # shared clamp uses the same 1.5e-2 / 2e-2 bounds).
        assert rel(out_mx8_clamp, ref_mx8_clamp) < 1.5e-2
        assert max_rel_abs(out_mx8_clamp, ref_mx8_clamp) < 2e-2

        # Caller-supplied logits are rejected with the 256-expert softmax
        # router and an MXFP8 shared expert (the shared scale aliases the
        # logits output in Args).
        with pytest.raises(ValueError):
            deepklox.megamoe_decode(
                x,
                p13,
                s13,
                p2,
                s2,
                ws,
                router_weight=rw,
                logits=torch.empty(m, e, dtype=torch.bfloat16, device=DEV),
                shared_gate_up=gu_q.view(torch.float8_e4m3fn),
                shared_down=dn_q.view(torch.float8_e4m3fn),
                shared_gate_up_scale=gu_s.view(torch.float8_e8m0fnu),
                shared_down_scale=dn_s.view(torch.float8_e8m0fnu),
            )

    # I=128 keeps the routed task count low: M=1 with is_padding reaches
    # OneUnitTasks<SoftmaxRouter256<...>> (one_8) with its in-kernel router
    # GEMM; M=1 with swiglu_limit takes the clamp TailSplit path (there is
    # no OneUnitTasks<SwigluClamp<...>> instance).
    h_s, i_s = 2048, 128
    w13_s, s13_s, w2_s, s2_s = weights(e, h_s, i_s, g)
    p13_s = deepklox.prepack_moe_weights_xe3(w13_s)
    p2_s = deepklox.prepack_moe_weights_xe3(w2_s)
    rw_s = (torch.randn(e, h_s, device=DEV, generator=g) * 0.04).to(torch.bfloat16)
    ws_s = deepklox.megamoe_workspace(DEV, h_s, 0)
    x1 = (torch.randn(1, h_s, device=DEV, generator=g) * 0.5).to(torch.bfloat16)
    lg1 = (x1.double().cpu() @ rw_s.double().cpu().t()).float().to(torch.bfloat16)
    ids1 = torch.sort(lg1, dim=-1, descending=True, stable=True).indices[:, :k]
    wts1 = torch.softmax(lg1.gather(-1, ids1), dim=-1)
    ref1 = reference(x1, ids1.int(), wts1, w13_s, s13_s, w2_s, s2_s, limit=7.0)
    out_c = deepklox.megamoe_decode(
        x1, p13_s, s13_s, p2_s, s2_s, ws_s, router_weight=rw_s, swiglu_limit=7.0
    )
    assert sync_clean(ws_s)
    assert rel(out_c, ref1) < TOL
    assert max_rel_abs(out_c, ref1) < 1.5e-2
    ref1_nc = reference(x1, ids1.int(), wts1, w13_s, s13_s, w2_s, s2_s)
    out_p = deepklox.megamoe_decode(
        x1,
        p13_s,
        s13_s,
        p2_s,
        s2_s,
        ws_s,
        router_weight=rw_s,
        is_padding=torch.zeros(1, dtype=torch.bool, device=DEV),
    )
    assert sync_clean(ws_s)
    assert rel(out_p, ref1_nc) < TOL
    assert max_rel_abs(out_p, ref1_nc) < 1.5e-2

    # H=2560 / 3072, I=192, M=5 (partial batch): routed-only TailSplit with
    # non-power-of-two tail shapes.
    for h_np, i_np in ((2560, 192), (3072, 192)):
        w13_np, s13_np, w2_np, s2_np = weights(e, h_np, i_np, g)
        p13_np = deepklox.prepack_moe_weights_xe3(w13_np)
        p2_np = deepklox.prepack_moe_weights_xe3(w2_np)
        rw_np = (torch.randn(e, h_np, device=DEV, generator=g) * 0.04).to(
            torch.bfloat16
        )
        ws_np = deepklox.megamoe_workspace(DEV, h_np, 0)
        x5 = (torch.randn(5, h_np, device=DEV, generator=g) * 0.5).to(torch.bfloat16)
        lg5 = (x5.double().cpu() @ rw_np.double().cpu().t()).float().to(torch.bfloat16)
        ids5 = torch.sort(lg5, dim=-1, descending=True, stable=True).indices[:, :k]
        wts5 = torch.softmax(lg5.gather(-1, ids5), dim=-1)
        ref5 = reference(x5, ids5.int(), wts5, w13_np, s13_np, w2_np, s2_np)
        out5 = deepklox.megamoe_decode(
            x5,
            p13_np,
            s13_np,
            p2_np,
            s2_np,
            ws_np,
            router_weight=rw_np,
            is_padding=torch.zeros(5, dtype=torch.bool, device=DEV),
        )
        assert sync_clean(ws_np)
        assert rel(out5, ref5) < TOL
        assert max_rel_abs(out5, ref5) < 1.5e-2

    # H=2560 / I=192 / Is=320, M=5: MXFP8 shared expert (K-major scales),
    # SwiGLU clamp and is_padding together.
    h_mx, i_mx, is_mx = 2560, 192, 320
    w13_mx, s13_mx, w2_mx, s2_mx = weights(e, h_mx, i_mx, g)
    p13_mx = deepklox.prepack_moe_weights_xe3(w13_mx)
    p2_mx = deepklox.prepack_moe_weights_xe3(w2_mx)
    rw_mx = (torch.randn(e, h_mx, device=DEV, generator=g) * 0.04).to(torch.bfloat16)
    gu_q_mx, gu_s_mx, gu_w_mx = mxfp8_weight(2 * is_mx, h_mx, g)
    dn_q_mx, dn_s_mx, dn_w_mx = mxfp8_weight(h_mx, is_mx, g)
    ws_mx = deepklox.megamoe_workspace(DEV, h_mx, is_mx)
    x5m = (torch.randn(5, h_mx, device=DEV, generator=g) * 0.5).to(torch.bfloat16)
    lg5m = (x5m.double().cpu() @ rw_mx.double().cpu().t()).float().to(torch.bfloat16)
    ref5m = ref_softmax256(
        x5m,
        lg5m,
        shared="mxfp8",
        limit=7.0,
        w13=w13_mx,
        s13=s13_mx,
        w2=w2_mx,
        s2=s2_mx,
        gu_w=gu_w_mx,
        dn_w=dn_w_mx,
        isz=is_mx,
    )
    out5m = deepklox.megamoe_decode(
        x5m,
        p13_mx,
        s13_mx,
        p2_mx,
        s2_mx,
        ws_mx,
        router_weight=rw_mx,
        shared_gate_up=gu_q_mx.view(torch.float8_e4m3fn),
        shared_down=dn_q_mx.view(torch.float8_e4m3fn),
        shared_gate_up_scale=gu_s_mx.t().contiguous().t().view(torch.float8_e8m0fnu),
        shared_down_scale=dn_s_mx.t().contiguous().t().view(torch.float8_e8m0fnu),
        swiglu_limit=7.0,
        is_padding=torch.zeros(5, dtype=torch.bool, device=DEV),
    )
    assert sync_clean(ws_mx)
    assert rel(out5m, ref5m) < 1.5e-2
    assert max_rel_abs(out5m, ref5m) < 2e-2

    # Persistent work-group stress under XPUGraph at M=16 (exercises unified dense_task barrier).
    x16 = (torch.randn(16, h, device=DEV, generator=g) * 0.5).to(torch.bfloat16)
    logits16 = torch.empty(16, e, dtype=torch.bfloat16, device=DEV)
    out16 = torch.empty_like(x16)
    s = torch.xpu.Stream()
    s.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(s):
        deepklox.megamoe_decode(
            x16, p13, s13, p2, s2, ws, router_weight=rw, logits=logits16, out=out16
        )
        torch.xpu.synchronize()
        gr = torch.xpu.XPUGraph()
        with torch.xpu.graph(gr):
            deepklox.megamoe_decode(
                x16, p13, s13, p2, s2, ws, router_weight=rw, logits=logits16, out=out16
            )
    torch.xpu.current_stream().wait_stream(s)
    for _ in range(64):
        gr.replay()
    torch.xpu.synchronize()
    assert sync_clean(ws)
    ref16 = ref_softmax256(x16, logits16)
    assert rel(out16, ref16) < TOL
    assert max_rel_abs(out16, ref16) < 1.5e-2

    # Rejections: mismatched logits width, expert_start != 0, MXFP8 shared without router_weight.
    with pytest.raises(RuntimeError):
        deepklox.megamoe_decode(
            x16,
            p13,
            s13,
            p2,
            s2,
            ws,
            router_weight=rw,
            logits=torch.empty(16, 512, dtype=torch.bfloat16, device=DEV),
        )
    with pytest.raises(RuntimeError):
        deepklox.megamoe_decode(
            x16, p13, s13, p2, s2, ws, router_weight=rw, expert_start=16
        )
    with pytest.raises(RuntimeError):
        deepklox.megamoe_decode(
            x16,
            p13,
            s13,
            p2,
            s2,
            ws,
            logits=torch.empty(16, 256, dtype=torch.bfloat16, device=DEV),
            shared_gate_up=gu_q.view(torch.float8_e4m3fn),
            shared_down=dn_q.view(torch.float8_e4m3fn),
            shared_gate_up_scale=gu_s.view(torch.float8_e8m0fnu),
            shared_down_scale=dn_s.view(torch.float8_e8m0fnu),
        )
    with pytest.raises((RuntimeError, ValueError)):
        deepklox.megamoe_decode(
            x16,
            p13,
            s13,
            p2,
            s2,
            ws,
            router_weight=rw,
            router_bias=torch.zeros(e, device=DEV),
            router_scoring="softmax",
        )
    # router_w must be 2-D; 0-D / 3-D tensors are rejected before the row
    # stride can be misread.
    with pytest.raises(ValueError):
        deepklox.megamoe_decode(x16, p13, s13, p2, s2, ws, router_weight=rw[0, 0])
    with pytest.raises(ValueError):
        deepklox.megamoe_decode(
            x16, p13, s13, p2, s2, ws, router_weight=rw.unsqueeze(-1)
        )
    # A 1-byte view of the MXFP8 shared gate_up is still MXFP8; caller logits
    # are rejected by the Python check and by the C++ op.
    with pytest.raises(ValueError):
        deepklox.megamoe_decode(
            x16,
            p13,
            s13,
            p2,
            s2,
            ws,
            router_weight=rw,
            logits=torch.empty(16, e, dtype=torch.bfloat16, device=DEV),
            shared_gate_up=gu_q.view(torch.uint8),
            shared_down=dn_q.view(torch.uint8),
            shared_gate_up_scale=gu_s.view(torch.float8_e8m0fnu),
            shared_down_scale=dn_s.view(torch.float8_e8m0fnu),
        )
