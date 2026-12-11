# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""MegaMOE decode: one MoE block (M <= 16 tokens) in a single persistent kernel.

  router   MXFP4, router GEMM + softmax top-10 in the kernel (512 experts), optional
           shared expert. Default: the Qwen3.8-Next tp2 shape (H 2560, I 320).
  ids      MXFP4, caller-supplied top-k ids / weights, any expert count. Default:
           Qwen3 30B-A3B experts (H 2048, I 768, 128 experts, top-8).
  hy4      the HY4 block: sigmoid + bias router (256 experts, top-8) in the kernel, MXFP8
           (W8A8) routed experts with swiglu_limit 10 and an unclamped packed MXFP8 shared
           expert of the routed size, routed_scaling_factor 2.827. Default: TP8 (H 6144,
           I 256); --inter 2048 is the PP8 rank.

Weights are random MXFP4 / MXFP8 bytes with e8m0 scales; the references are the torch
W4A4 / W8A8 math of tests/test_megamoe.py.

    python -P -m benchmarks.benchmark_megamoe_regression --mode router --tokens 1,8
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

try:
    from benchmarks.kernel_bench_common import Case, add_args, need, run_all
except ModuleNotFoundError:
    from kernel_bench_common import Case, add_args, need, run_all

from deepklox import _C

LUT = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])
GRID = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
TOL = 1e-2  # an MXFP4 code can flip at a rounding boundary
_CACHE = {}  # last weight set, shared by the cases of one shape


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
    cand = (d == best) & (
        torch.arange(8, device=v.device) % 2 == 0
    )  # ties to the even code
    code = torch.where(cand.any(-1), cand.float().argmax(-1), d.argmin(-1))
    return (grid[code] * torch.sign(a) * s).flatten(-2)


def silu_mul(g, u):
    gb, ub = g.to(torch.bfloat16).float(), u.to(torch.bfloat16).float()
    sg = (gb / (1 + torch.exp(-gb))).to(torch.bfloat16).float()
    return (sg * ub).to(torch.bfloat16).float()


def reference(x, ids, wts, w13, s13, w2, s2, shared=None):
    xq = mxfp4_qdq(x)
    y = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    i = w13.shape[1] // 2
    for t in range(x.shape[0]):
        for e, wk in zip(ids[t].tolist(), wts[t].tolist()):
            gu = dequant(w13[e], s13[e]) @ xq[t]
            y[t] += wk * (dequant(w2[e], s2[e]) @ mxfp4_qdq(silu_mul(gu[:i], gu[i:])))
    if shared is not None:
        gate_up, down, gate = shared
        gu = x.float() @ gate_up.float().t()
        isz = gate_up.shape[0] // 2
        act = silu_mul(gu[:, :isz], gu[:, isz:]).to(torch.bfloat16).float()
        y += torch.sigmoid(x.float() @ gate.float()).unsqueeze(-1) * (
            act @ down.float().t()
        )
    return y


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def weights(dev, e, h, i):
    """Random packed weights and scales (raw and prepacked), cached per shape."""
    key = (dev, e, h, i)
    if _CACHE.get("key") != key:
        from deepklox import prepack_moe_weights_xe3

        _CACHE.clear()
        gen = torch.Generator(device=dev).manual_seed(1234)

        def r(shape, lo, hi):
            return torch.randint(
                lo, hi, shape, dtype=torch.uint8, device=dev, generator=gen
            )

        w13, s13 = r((e, 2 * i, h // 2), 0, 256), r((e, 2 * i, h // 32), 118, 126)
        w2, s2 = r((e, h, i // 2), 0, 256), r((e, h, i // 32), 120, 128)
        _CACHE.update(
            key=key,
            raw=(w13, s13, w2, s2),
            packed=(prepack_moe_weights_xe3(w13), prepack_moe_weights_xe3(w2)),
        )
    return _CACHE["raw"], _CACHE["packed"]


def megamoe_case(args, mode, m):
    h, i, e, isz = args.hidden, args.inter, args.experts, args.shared_inter
    k = 10 if mode == "router" else args.topk

    def build():
        # The name every build has, so both arms of an A/B run load.
        from deepklox import megamoe_decode_mxfp4 as megamoe_decode
        from deepklox import megamoe_workspace

        need(_C, "megamoe_decode_mxfp4")
        dev = args.device
        (w13, s13, w2, s2), (p13, p2) = weights(dev, e, h, i)
        gen = torch.Generator(device=dev).manual_seed(m)

        def bf(*shape, s):
            return (torch.randn(*shape, device=dev, generator=gen) * s).to(
                torch.bfloat16
            )

        x = bf(m, h, s=0.5)
        ws = megamoe_workspace(dev, h, isz)
        out = torch.empty_like(x)
        kw, shared = {}, None
        if isz:
            gate_up, down, gate = (
                bf(2 * isz, h, s=0.02),
                bf(h, isz, s=0.05),
                bf(h, s=0.02),
            )
            kw.update(shared_gate_up=gate_up, shared_down=down, shared_gate=gate)
            shared = (gate_up, down, gate)
        if mode == "router":
            router = bf(e, h, s=0.04)
            logits = torch.empty(m, e, dtype=torch.bfloat16, device=dev)
            kw.update(router_weight=router, logits=logits)
        else:
            ids = torch.stack(
                [torch.randperm(e, device=dev, generator=gen)[:k] for _ in range(m)]
            ).int()
            wts = torch.rand(m, k, device=dev, generator=gen)
            kw.update(topk_ids=ids, topk_weights=wts)

        def fn():
            megamoe_decode(x, p13, s13, p2, s2, ws, out=out, **kw)

        def check():
            if mode == "router":
                assert (
                    rel(logits, (x.float() @ router.float().t()).to(torch.bfloat16))
                    < TOL
                ), "router logits differ"
                lf = logits.float()
                sel_ids = torch.sort(lf, dim=-1, descending=True, stable=True).indices[
                    :, :k
                ]
                sel_w = torch.softmax(lf.gather(-1, sel_ids), -1)
            else:
                sel_ids, sel_w = ids, wts
            ref = reference(x, sel_ids, sel_w, w13, s13, w2, s2, shared)
            err = rel(out, ref.to(torch.bfloat16))
            assert err < TOL, f"relative error {err:.2e}"

        return fn, check

    active = min(m * k, e)
    nbytes = active * (2 * i * (h // 2 + h // 32) + h * (i // 2 + i // 32))
    nbytes += isz * h * 6 if isz else 0
    return f"megamoe/{mode}_M{m}_H{h}_I{i}_E{e}_k{k}_S{isz}", build, nbytes


def mxfp8_qdq(v):
    """Rows of v to MXFP8 (e8m0 scale per 32, e4m3 RNE) and back."""
    g = v.float().unflatten(-1, (-1, 32))
    amax = g.abs().amax(-1, keepdim=True).clamp(min=1e-10)
    sc = torch.exp2(
        torch.ceil(torch.log2(torch.clamp(amax / 448.0, min=1.0 / (448.0 * 512.0))))
    )
    return ((g / sc).to(torch.float8_e4m3fn).float() * sc).flatten(-2)


def hy4_case(args, m):
    """The HY4 block per rank; table entry E is the shared expert."""
    h, i, e, k, scale, limit = args.hidden, args.inter, args.experts, 8, 2.827, 10.0

    def build():
        import inspect

        import deepklox

        try:
            from benchmarks.benchmark_megamoe import prepack_kn
        except ModuleNotFoundError:
            from benchmark_megamoe import prepack_kn

        need(_C, "megamoe_decode")
        if "clamp_shared" not in inspect.signature(deepklox.megamoe_decode).parameters:
            raise NotImplementedError("this build has no HY4 MegaMOE path")
        dev = args.device
        key = ("hy4", dev, e, h, i)
        if _CACHE.get("key") != key:
            _CACHE.clear()
            gen = torch.Generator(device=dev).manual_seed(4321)

            def mx8(n, kk):
                codes = torch.randint(
                    0, 256, (e + 1, n, kk), dtype=torch.uint8, device=dev, generator=gen
                )
                codes[(codes & 0x7F) == 0x7F] = 0x7E
                sc = torch.randint(
                    112,
                    118,
                    (e + 1, kk // 32, n),
                    dtype=torch.uint8,
                    device=dev,
                    generator=gen,
                )
                return codes, sc.transpose(1, 2)  # K-major scales, as vLLM keeps them

            w13, s13 = mx8(2 * i, h)
            w2, s2 = mx8(h, i)
            e4 = torch.float8_e4m3fn
            _CACHE.update(
                key=key,
                raw=(w13, s13, w2, s2),
                packed=(
                    prepack_kn(w13[:e].view(e4)),
                    s13[:e],
                    prepack_kn(w2[:e].view(e4)),
                    s2[:e],
                ),
                shared=deepklox.megamoe_pack_shared_expert(
                    w13[e].view(e4), s13[e], w2[e].view(e4), s2[e], s13[:e], s2[:e]
                ),
                router=(torch.randn(e, h, device=dev, generator=gen) * 0.04).to(
                    torch.bfloat16
                ),
                bias=torch.rand(e, device=dev, generator=gen) * 0.3 - 0.25,
            )
        c = _CACHE
        gen = torch.Generator(device=dev).manual_seed(m)
        x = (torch.randn(m, h, device=dev, generator=gen) * 0.5).to(torch.bfloat16)
        ws = deepklox.megamoe_workspace(dev, h)
        out = torch.empty_like(x)
        # Routing in float64, as HYV4TopkRouter in fp32 (BF16 weight and x).
        sig = torch.sigmoid(x.double().cpu() @ c["router"].double().cpu().T)
        ids = (sig + c["bias"].double().cpu()).topk(k, dim=1).indices
        wts = sig.gather(1, ids)
        wts = wts / wts.sum(1, keepdim=True) * scale

        def fn():
            deepklox.megamoe_decode(
                x,
                *c["packed"],
                ws,
                out=out,
                router_weight=c["router"],
                router_bias=c["bias"],
                routed_scaling_factor=scale,
                swiglu_limit=limit,
                shared_expert=c["shared"],
                shared_mod=1,
                clamp_shared=False,
            )

        def check():
            w13, s13, w2, s2 = c["raw"]

            def deq(codes, sc):
                return codes.view(torch.float8_e4m3fn).float().cpu() * torch.exp2(
                    sc.float().cpu() - 127
                ).repeat_interleave(32, -1)

            xq = mxfp8_qdq(x).cpu()
            y = torch.zeros(m, h)
            cache = c.setdefault(
                "deq", {}
            )  # dequantized experts, kept for the shape's other cases
            for t in range(m):
                pairs = [
                    (ee, ww, limit) for ee, ww in zip(ids[t].tolist(), wts[t].tolist())
                ]
                for ee, ww, lim in pairs + [(e, 1.0, None)]:
                    if ee not in cache:
                        cache[ee] = (deq(w13[ee], s13[ee]), deq(w2[ee], s2[ee]))
                    gu = cache[ee][0] @ xq[t]
                    g, u = gu[:i].bfloat16().float(), gu[i:].bfloat16().float()
                    if lim:
                        g, u = g.clamp(max=lim), u.clamp(-lim, lim)
                    act = (
                        ((g / (1 + torch.exp(-g))).bfloat16().float() * u)
                        .bfloat16()
                        .float()
                    )
                    y[t] += ww * (cache[ee][1] @ mxfp8_qdq(act))
            err = rel(out.cpu(), y.bfloat16())
            # An activation group's e8m0 scale can flip at a rounding boundary.
            assert err < TOL, f"relative error {err:.2e}"

        used = int(ids.unique().numel()) + 1  # and the shared expert
        nbytes = used * 3 * i * h * 33 // 32 + e * h * 2  # MXFP8 experts + the router
        return fn, check, nbytes

    return f"megamoe/hy4_M{m}_H{h}_I{i}_E{e}", build


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--mode", choices=("router", "ids", "hy4"), default="router")
    p.add_argument("--tokens", default="1,8", help="M values, each <= 8 (hy4: <= 16)")
    p.add_argument("--hidden", type=int)
    p.add_argument("--inter", type=int, help="expert intermediate size I")
    p.add_argument("--experts", type=int, help="router mode needs 512")
    p.add_argument("--shared-inter", type=int, help="shared expert size, 0 = none")
    p.add_argument("--topk", type=int, default=8, help="ids mode")
    add_args(p, warmup=5, iters=20)
    args = p.parse_args()
    d = {
        "router": {"hidden": 2560, "inter": 320, "experts": 512, "shared_inter": 320},
        "ids": {"hidden": 2048, "inter": 768, "experts": 128, "shared_inter": 0},
        "hy4": {"hidden": 6144, "inter": 256, "experts": 256, "shared_inter": 0},
    }[args.mode]
    for k, v in d.items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    cases = []
    for m in args.tokens.split(","):
        if args.mode == "hy4":
            name, build = hy4_case(args, int(m))
            cases.append(Case(name, build, needs_xe3p=True))
            continue
        name, build, nbytes = megamoe_case(args, args.mode, int(m))
        cases.append(Case(name, lambda build=build, n=nbytes: (*build(), n)))
    run_all(cases, args)


if __name__ == "__main__":
    main()
