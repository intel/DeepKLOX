# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Muse Spark Open per-pair MegaMOE against independent torch math."""

import pytest
import torch

from benchmarks.megamoe_muse_reference import (
    BLOCK,
    MUSE_E,
    MUSE_HE,
    MUSE_I,
    MUSE_ROUTE_EPS,
    MUSE_ROUTE_SCALE,
    MUSE_MULTIPLIER,
    MUSE_TOPK,
    SMALL,
    check_pair_rows as _check_pair_rows,
    dequant_e2m1,
    expert_loop,
    expert_pair_rows,
    finalize,
    inputs,
    layer,
    muse_routing,
    mxfp4_qdq_megamoe,
    mxfp4_qdq_ocp,
    pair_index,
    rel,
)


# --- self-checks of the reference (CPU) ---------------------------------------


def test_routing():
    e, topk = 32, 8
    gen = torch.Generator().manual_seed(1)
    logits = torch.randn(5, e, generator=gen)
    bias = torch.zeros(e)
    bias[:topk] = 10.0  # the bias picks the experts, not the weights
    w, ids = muse_routing(logits, bias, topk)
    assert sorted(ids[0].tolist()) == list(range(topk))
    expect = torch.sigmoid(logits * MUSE_MULTIPLIER).gather(1, ids.long())
    expect = expect / (expect.sum(-1, keepdim=True) + MUSE_ROUTE_EPS) * MUSE_ROUTE_SCALE
    torch.testing.assert_close(w, expect)  # the native formula, to fp32 rounding
    torch.testing.assert_close(w.sum(-1), torch.full((5,), MUSE_ROUTE_SCALE))


@pytest.mark.parametrize("m,routing", [(3, "random"), (16, "hot")])
def test_pair_rows_and_finalize_equal_expert_loop(m, routing):
    """Pair rows + the finalize op compute what the expert loop computes."""
    c = SMALL
    L = layer(c["e"], c["he"], c["i"], seed=10 + m)
    x, w, ids = inputs(m, c["e"], c["he"], c["topk"], L, routing)
    rows = expert_pair_rows(x, ids, L["w13"], L["s13"], L["w2"], L["s2"])
    out = finalize(rows.view(-1, c["he"]), w, pair_index(ids), L["gain"])

    def expert_fn(e, xs):
        one = torch.full((xs.shape[0], 1), e, dtype=torch.int32)
        return expert_pair_rows(xs, one, L["w13"], L["s13"], L["w2"], L["s2"])[:, 0]

    ref = expert_loop(x, w, ids, expert_fn, L["gain"])
    assert rel(out, ref) < 1e-2  # bf16 sums in a different order


def test_ep_split_sums_to_whole():
    """EP: each rank's pair rows hold its experts only (other ids -1); the sum
    of the ranks' finalize outputs is the whole (the norm is per row)."""
    c, ep, m = SMALL, 4, 6
    L = layer(c["e"], c["he"], c["i"], seed=3)
    x, w, ids = inputs(m, c["e"], c["he"], c["topk"], L)
    whole = finalize(
        expert_pair_rows(x, ids, L["w13"], L["s13"], L["w2"], L["s2"]).view(
            -1, c["he"]
        ),
        w,
        pair_index(ids),
        L["gain"],
        out_dtype=torch.float32,
    )
    per = c["e"] // ep
    total = torch.zeros_like(whole)
    for r in range(ep):
        local = torch.where((ids >= r * per) & (ids < (r + 1) * per), ids, -1)
        rows = expert_pair_rows(x, local, L["w13"], L["s13"], L["w2"], L["s2"])
        total += finalize(
            rows.view(-1, c["he"]),
            w,
            pair_index(local),
            L["gain"],
            out_dtype=torch.float32,
        )
    assert rel(total, whole) < 1e-5


def test_expert_tp_needs_all_reduce_before_norm():
    """Expert TP: the ranks' partial rows (slices of I) must be summed before
    the norm; normalizing each rank's partial rows gives another result."""
    c, tp, m = SMALL, 2, 4
    L = layer(c["e"], c["he"], c["i"], seed=4)
    x, w, ids = inputs(m, c["e"], c["he"], c["topk"], L)
    idx = pair_index(ids)
    full = finalize(
        expert_pair_rows(x, ids, L["w13"], L["s13"], L["w2"], L["s2"]).view(
            -1, c["he"]
        ),
        w,
        idx,
        L["gain"],
        out_dtype=torch.float32,
    )
    step = c["i"] // tp
    parts = [
        expert_pair_rows(
            x,
            ids,
            L["w13"],
            L["s13"],
            L["w2"],
            L["s2"],
            i_slice=(r * step, (r + 1) * step),
        ).float()
        for r in range(tp)
    ]
    reduced = sum(parts).to(torch.bfloat16)  # all-reduce of the pair rows
    ar_first = finalize(
        reduced.view(-1, c["he"]), w, idx, L["gain"], out_dtype=torch.float32
    )
    assert rel(ar_first, full) < 2e-2  # one more bf16 rounding of the rows
    norm_first = sum(
        finalize(
            p.to(torch.bfloat16).view(-1, c["he"]),
            w,
            idx,
            L["gain"],
            out_dtype=torch.float32,
        )
        for p in parts
    )
    assert rel(norm_first, full) > 0.1


def test_mxfp4_rules_differ():
    """SGLang's OCP rule and MegaMOE's in-kernel rule quantize some groups
    differently (RFC 6.3): absmax 7 takes scale 1 and saturates under OCP,
    scale 2 under MegaMOE's."""
    g = torch.zeros(1, BLOCK)
    g[0, 0], g[0, 1] = 7.0, 0.75
    ocp, mega = mxfp4_qdq_ocp(g), mxfp4_qdq_megamoe(g)
    assert ocp[0, 0] == 6.0 and mega[0, 0] == 8.0
    # A group whose absmax is a power of two times 6 or less agrees.
    h = torch.linspace(-6, 6, BLOCK).view(1, BLOCK)
    torch.testing.assert_close(mxfp4_qdq_ocp(h), mxfp4_qdq_megamoe(h))


# --- MegaMOE against the reference (XPU) ---------------------------------------


def _megamoe_pair_out():
    try:
        import deepklox
        from deepklox import _C
    except ImportError:
        return None
    if not (
        torch.xpu.is_available() and hasattr(_C, "megamoe_decode") and _C.is_xe3p()
    ):
        return None
    return deepklox


@pytest.mark.parametrize(
    "tp,m,routing",
    [(1, 1, "random"), (8, 16, "hot")],  # tp=1: expert offsets past 2^31
)
def test_megamoe_pair_rows(tp, m, routing):
    """Full checkpoint expert counts with sharded intermediate dimensions."""
    dk = _megamoe_pair_out()
    if dk is None:
        pytest.skip("needs an Xe3P device and megamoe_decode(pair_out=...)")
    i = MUSE_I // tp
    L = layer(MUSE_E, MUSE_HE, i, seed=100 + m)
    x, w, ids = inputs(m, MUSE_E, MUSE_HE, MUSE_TOPK, L, routing)
    if tp == 1 and m == 1:
        ids[0] = torch.arange(MUSE_E - MUSE_TOPK, MUSE_E, dtype=torch.int32)
        assert int(ids[0, 0]) * L["w13"].stride(0) > 2**31
    ref = expert_pair_rows(x, ids, L["w13"], L["s13"], L["w2"], L["s2"])
    dev = "xpu"
    ws = dk.megamoe_workspace(dev, MUSE_HE, pair_topk=MUSE_TOPK)
    pair_out = torch.empty(m, MUSE_TOPK, MUSE_HE, dtype=torch.bfloat16, device=dev)
    dk.megamoe_decode(
        x.to(dev),
        L["w13"].to(dev),
        L["s13"].to(dev),
        L["w2"].to(dev),
        L["s2"].to(dev),
        ws,
        topk_ids=ids.to(dev),
        topk_weights=w.to(dev),
        pair_out=pair_out,
    )
    got = pair_out.cpu()
    _check_pair_rows(got, ref, ids)
    _check_workspace(ws, m, MUSE_TOPK, MUSE_HE)


@pytest.mark.parametrize(
    "m,routing,h",
    [(1, r, 256) for r in ("random", "hot", "ep", "remote")]
    + [(16, r, 4096) for r in ("random", "hot", "ep", "remote")]
    + [(8, "random", 256), (9, "hot", 4096)],
)
def test_megamoe_pair_rows_boundaries(m, routing, h):
    dk = _megamoe_pair_out()
    if dk is None:
        pytest.skip("needs an Xe3P device and the moe group")
    c = {**SMALL, "he": h, "i": 512 if h == 4096 else SMALL["i"]}
    L = layer(c["e"], c["he"], c["i"], seed=400 + m)
    x, w, ids = inputs(m, c["e"], c["he"], c["topk"], L, routing)
    if routing == "ep":
        ids[ids >= c["e"] // 2] = -1
        ids[0] = -1
    elif routing == "remote":
        ids.fill_(-1)
    ref = expert_pair_rows(x, ids, L["w13"], L["s13"], L["w2"], L["s2"])
    args = [x, L["w13"], L["s13"], L["w2"], L["s2"]]
    args = [t.to("xpu") for t in args]
    ws = dk.megamoe_workspace("xpu", c["he"], pair_topk=c["topk"])
    out = torch.full_like(ref, float("nan"), device="xpu")
    got = dk.megamoe_decode(
        *args,
        ws,
        topk_ids=ids.to("xpu"),
        topk_weights=w.to("xpu"),
        pair_out=out,
        routed_scaling_factor=7.0,  # pair rows ignore it
    )
    assert got is out
    _check_pair_rows(got.cpu(), ref, ids)
    _check_workspace(ws, m, c["topk"], c["he"])
    torch.xpu.synchronize()


def _check_workspace(ws, m, topk, h):
    assert not ws.sync[:38].any()
    assert not ws.sync[4096:5136].any()
    assert not ws.y[: m * topk * h].any()


def test_megamoe_pair_rows_input_quantization():
    dk = _megamoe_pair_out()
    if dk is None:
        pytest.skip("needs an Xe3P device and the moe group")
    h, i = 256, 64
    L = layer(1, h, i, seed=414)
    maxima = torch.tensor([0.0, 1e-12, 0.75, 1.0, 2.0, 6.0, 7.0, 12.0])
    x = (maxima[:, None] * torch.linspace(-1, 1, 32)).reshape(1, h).bfloat16()
    ws = dk.megamoe_workspace("xpu", h, pair_topk=1)
    dk.megamoe_decode(
        x.to("xpu"),
        *[L[n].to("xpu") for n in ("w13", "s13", "w2", "s2")],
        ws,
        topk_ids=torch.zeros(1, 1, dtype=torch.int32, device="xpu"),
        topk_weights=torch.ones(1, 1, device="xpu"),
        pair_out=torch.empty(1, 1, h, dtype=torch.bfloat16, device="xpu"),
    )
    act = ws.act.view(torch.uint8).cpu()
    q = act[: h // 2].reshape(1, h // 2)
    scales = act[8 * h // 2 : 8 * h // 2 + h // 32].reshape(1, h // 32)
    torch.testing.assert_close(
        dequant_e2m1(q, scales), mxfp4_qdq_ocp(x), rtol=0, atol=0
    )


_PAIR_SHAPES = [
    (64, 64, 1),
    (64, 128, 1),
    (192, 192, 16),
    (192, 256, 16),
    (256, 320, 8),
    (4032, 256, 8),
    (4096, 256, 8),
    (4160, 256, 8),
    (4096, 768, 8),
    (4096, 1024, 8),
    (4096, 1280, 8),
    (4096, 3072, 8),
]
_SCALE_LAYOUTS = ["n_dense", "n_offset", "n_padded", "k_dense"]
_SCALE_DTYPES = [torch.uint8, torch.float8_e8m0fnu]


# Every shape once; m, the scale layouts and the scale dtypes rotate over them.
@pytest.mark.parametrize(
    "h,i,topk,scale_dtype,scale_layout,m",
    [
        (
            *shape,
            _SCALE_DTYPES[n // 4 % 2],
            _SCALE_LAYOUTS[n % 4],
            (1, 8)[(n + n // 4) % 2],
        )
        for n, shape in enumerate(_PAIR_SHAPES)
    ],
)
def test_megamoe_pair_rows_shapes(h, i, topk, scale_dtype, scale_layout, m):
    dk = _megamoe_pair_out()
    if dk is None:
        pytest.skip("needs an Xe3P device and the moe group")
    e = MUSE_E if h == MUSE_HE and i >= 768 and topk == MUSE_TOPK else 16
    L = layer(e, h, i, seed=410)
    x, w, ids = inputs(m, e, h, topk, L, "hot")
    ref = expert_pair_rows(x, ids, L["w13"], L["s13"], L["w2"], L["s2"])
    scales = []
    for key in ("s13", "s2"):
        src = L[key]
        if scale_layout == "k_dense":
            dst = src.to("xpu")
        elif scale_layout == "n_padded":
            ne, nn, nk = src.shape
            dst = torch.empty(ne, nk, nn + 1, dtype=torch.uint8, device="xpu")
            dst = dst[:, :, :nn].transpose(1, 2)
            dst.copy_(src)
        else:
            src = src.transpose(1, 2).contiguous()
            offset = int(scale_layout == "n_offset")
            dst = torch.empty(src.numel() + offset, dtype=torch.uint8, device="xpu")
            dst = dst[offset:].view(src.shape)
            dst.copy_(src)
            dst = dst.transpose(1, 2)
        scales.append(dst.view(scale_dtype))
    ws = dk.megamoe_workspace("xpu", h, pair_topk=topk)
    out = torch.empty_like(ref, device="xpu")
    dk.megamoe_decode(
        x.to("xpu"),
        L["w13"].to("xpu"),
        scales[0],
        L["w2"].to("xpu"),
        scales[1],
        ws,
        topk_ids=ids.to("xpu"),
        topk_weights=w.to("xpu"),
        pair_out=out,
    )
    _check_pair_rows(out.cpu(), ref, ids)
    _check_workspace(ws, m, topk, h)
    torch.xpu.synchronize()


@pytest.mark.parametrize(
    "i,act_offset,h", [(192, 0, 256), (512, 2, 256), (256, 4, 4096), (1024, 16, 4096)]
)
def test_megamoe_pair_rows_graph_and_reuse(i, act_offset, h):
    dk = _megamoe_pair_out()
    if dk is None:
        pytest.skip("needs an Xe3P device and the moe group")
    e, topk = MUSE_E if h == MUSE_HE and i == 1024 else 16, 8
    L = layer(e, h, i, seed=412)
    w13, s13, w2, s2 = (L[n].to("xpu") for n in ("w13", "s13", "w2", "s2"))
    ws = dk.megamoe_workspace("xpu", h, pair_topk=topk)
    if act_offset:
        arena = torch.empty(
            ws.act.numel() + act_offset, dtype=ws.act.dtype, device="xpu"
        )
        ws.act = arena[act_offset:]
    for m in (1, 9, 16, 3, 1):
        x, w, ids = inputs(m, e, h, topk, L, "hot")
        xd, wd, idd = (t.to("xpu") for t in (x, w, ids))
        out = torch.empty(m, topk, h, device="xpu", dtype=torch.bfloat16)

        def call():
            return dk.megamoe_decode(
                xd,
                w13,
                s13,
                w2,
                s2,
                ws,
                topk_ids=idd,
                topk_weights=wd,
                pair_out=out,
            )

        call()
        graph = torch.xpu.XPUGraph()
        with torch.xpu.graph(graph):
            call()
        for routing in ("random", "hot", "remote", "ep"):
            x, w, ids = inputs(m, e, h, topk, L, routing)
            if routing == "remote":
                ids.fill_(-1)
            elif routing == "ep":
                ids[ids >= e // 2] = -1
            xd.copy_(x)
            wd.copy_(w)
            idd.copy_(ids)
            graph.replay()
            ref = expert_pair_rows(x, ids, L["w13"], L["s13"], L["w2"], L["s2"])
            _check_pair_rows(out.cpu(), ref, ids)
            _check_workspace(ws, m, topk, h)
        torch.xpu.synchronize()


@pytest.mark.parametrize("m,topk,i", [(1, 1, 512), (16, 8, 1024), (16, 16, 512)])
def test_megamoe_pair_rows_workspace_capacity_and_graph(m, topk, i):
    dk = _megamoe_pair_out()
    if dk is None:
        pytest.skip("needs an Xe3P device and the moe group")
    e, h = MUSE_E if i == 1024 and topk == MUSE_TOPK else 16, MUSE_HE
    L = layer(e, h, i, seed=414)
    x, w, ids = inputs(m, e, h, topk, L, "random")
    xd, wd, idd = (t.to("xpu") for t in (x, w, ids))
    weights = [L[n].to("xpu") for n in ("w13", "s13", "w2", "s2")]
    ws = dk.megamoe_workspace("xpu", h, pair_topk=topk)
    full_act = ws.act
    minimum_act = full_act[: 16 * (h // 2 + h // 32) // full_act.element_size()]
    outputs = [
        torch.empty(m, topk, h, dtype=torch.bfloat16, device="xpu") for _ in range(3)
    ]

    def call():
        for act, out in zip((full_act, minimum_act, full_act), outputs):
            ws.act = act
            dk.megamoe_decode(
                xd,
                *weights,
                ws,
                topk_ids=idd,
                topk_weights=wd,
                pair_out=out,
            )

    call()
    torch.xpu.synchronize()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        call()
    for routing in ("random", "hot", "ep", "remote"):
        x, w, ids = inputs(m, e, h, topk, L, routing)
        if routing == "ep":
            ids[ids >= e // 2] = -1
        elif routing == "remote":
            ids.fill_(-1)
        xd.copy_(x)
        wd.copy_(w)
        idd.copy_(ids)
        graph.replay()
        ref = expert_pair_rows(x, ids, L["w13"], L["s13"], L["w2"], L["s2"])
        for out in outputs:
            _check_pair_rows(out.cpu(), ref, ids)
        _check_workspace(ws, m, topk, h)
    torch.xpu.synchronize()


# Every rejected input, grouped; each group runs its cases in turn.
_PAIR_REJECTS = {
    "pair_out": ["dtype", "shape", "ndim", "stride"],
    "alignment": ["w13_alignment", "w2_alignment", "x_alignment", "act_alignment"],
    "inputs": [
        "weights",
        "scales",
        "workspace",
        "tokens",
        "empty",
        "hidden",
        "fp16",
        "topk_weights",
        "topk",
    ],
    # Arguments pair_out does not take.
    "incompatible": [
        "out",
        "logits",
        "router_weight",
        "router_bias",
        "router_x",
        "router_scoring",
        "shared_gate_up",
        "shared_down",
        "shared_gate",
        "shared_gate_up_scale",
        "shared_down_scale",
        "shared_expert",
        "swiglu_limit",
        "x_scale",
    ],
}


@pytest.mark.parametrize("group", list(_PAIR_REJECTS))
def test_megamoe_pair_rows_rejects(group):
    dk = _megamoe_pair_out()
    if dk is None:
        pytest.skip("needs an Xe3P device and the moe group")
    e, h, i, m, topk = 4, 256, 128, 2, 4
    L = layer(e, h, i, seed=413)
    x, w, ids = inputs(m, e, h, topk, L)
    for bad in _PAIR_REJECTS[group]:
        args = [t.to("xpu") for t in (x, L["w13"], L["s13"], L["w2"], L["s2"])]
        ws = dk.megamoe_workspace("xpu", h, pair_topk=topk)
        out = torch.empty(m, topk, h, dtype=torch.bfloat16, device="xpu")
        kw = dict(topk_ids=ids.to("xpu"), topk_weights=w.to("xpu"), pair_out=out)
        if bad == "dtype":
            kw["pair_out"] = out.float()
        elif bad == "shape":
            kw["pair_out"] = out[:, :, :-1].contiguous()
        elif bad == "ndim":
            kw["pair_out"] = out[:, 0].contiguous()
        elif bad == "stride":
            kw["pair_out"] = out.transpose(0, 1)
        elif bad == "weights":
            args[1] = args[1].to(torch.float8_e4m3fn)
        elif bad in ("w13_alignment", "w2_alignment", "x_alignment"):
            n = {"x_alignment": 0, "w13_alignment": 1, "w2_alignment": 3}[bad]
            src = args[n]
            args[n] = torch.empty(src.numel() + 1, dtype=src.dtype, device=src.device)[
                1:
            ].reshape(src.shape)
            args[n].copy_(src)
        elif bad == "act_alignment":
            ws.act = torch.empty(
                ws.act.numel() + 1, dtype=ws.act.dtype, device=ws.act.device
            )[1:]
        elif bad == "scales":
            args[2] = args[2].float()
        elif bad == "workspace":
            ws.y = ws.y[:1]
        elif bad == "tokens":
            args[0] = args[0][:1].expand(17, h).contiguous()
        elif bad == "empty":
            args[0] = args[0][:0]
        elif bad == "hidden":
            args[0] = args[0][:, :-1].contiguous()
        elif bad == "fp16":
            args[0] = args[0].half()
        elif bad == "topk_weights":
            kw["topk_weights"] = None
        elif bad == "topk":
            kw["topk_ids"] = kw["topk_ids"][:, :0]
            kw["topk_weights"] = kw["topk_weights"][:, :0]
        else:
            kw[bad] = {"router_scoring": "sigmoid", "swiglu_limit": 1.0}.get(
                bad, args[0]
            )
        try:
            dk.megamoe_decode(*args, ws, **kw)
        except (ValueError, RuntimeError):
            continue
        pytest.fail(f"{bad} was not rejected")


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
