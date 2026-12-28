# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""MegaMOE decode benchmark and regression check over the model shapes it serves.

Cases (per-rank shapes):
  qwen38_block     Qwen3.8-Flash-Next tp2: E 512, top-10, H 2560, I 320; in-kernel router, BF16 shared Is 320
                   with sigmoid gate (row-major and N-contiguous shared down).
  qwen4_routed     Qwen4-35B-A3B tp1: E 256, top-8, H 2048, I 512; in-kernel router, no shared expert.
  qwen36_block     Qwen3.6-35B-A3B tp1: E 256, top-8, H 2048, I 512; in-kernel router, BF16 shared Is 512
                   with sigmoid gate.
  qwen38_experts   same routed experts, caller top-k and caller-quantized MXFP4 x.
  glm53_routed     GLM-5.3-Flash tp4: E 288, top-8, H 4096, I 512; caller top-k, swiglu_limit 10.
  glm53_block      glm53_routed + ungated MXFP8 (W8A8) shared expert Is 512, vLLM's K-major scales.
  glm53_block_noclamp  glm53_block without swiglu_limit.
  glm53_block_tp1/tp2/tp8  glm53_block at the other TP sizes: I and Is 2048 / 1024 / 256 (the TP8 one has few
                   routed tasks); glm53_block_noclamp_tp8 and glm53_routed_tp8 likewise.
  glm53_mx8_tp<T>  GLM-5.3-Flash MXFP8 checkpoint (W8A8 routed and shared experts) per TP rank: E 288, top-8,
                   H 4096, I = Is = 2048 / T, swiglu_limit 10, caller top-k, K-major e8m0 scales;
                   glm53_mx8p_tp<T> with the shared expert packed (megamoe_pack_shared_expert, one more
                   routed expert); glm53_mx8_routed_tp<T> without the shared expert. Group mx8routed.
  hy4_tp<T>        the whole HY4 block in one call per TP rank (TP 8, and TP 1 for PP 8): H 6144, 256
                   experts top-8, in-kernel sigmoid + bias router (BF16 weight), MXFP8 (W8A8) routed experts with
                   swiglu_limit 10, the MXFP8 shared expert (I = Is = 2048 / T) packed and not clamped,
                   routed_scaling_factor 2.827. The vLLM baseline is the fp32 router GEMM + grouped_topk +
                   XpuFusedMoe + the shared expert's MXFP8 GEMMs. Group hy4.
  dsv41_tp4        DeepSeek-V4.1 tp4: E 384, top-6, H 5120, I 576; caller top-k.
  <shape>_bf16 / <shape>_fp16  BF16 / FP16 routed experts (M <= 4), caller top-k, no shared expert; the shapes
                   are the decode TP shapes of the BF16 MoE comparison: qwen38_tp1/tp2, qwen36_tp1/tp2/tp8,
                   glm53_tp8, dsv4f_tp2/tp8, dsv4p_tp2/tp8, qwen38l_tp8 (Qwen3.8-2.4T), dsv41f_tp8.
  qwen38_block_bf16  Qwen3.8 tp2 block with BF16 routed experts, in-kernel router and BF16 gated shared.
  <model>_tp<T>[_ep<E>]_mxfp4  the same (model, TP, EP) grid with MXFP4 routed experts, caller top-k, no shared
                   expert; a shape whose I per rank is not a multiple of 64 is skipped.
  glm53_sigmoid_tp<T>[_ep<E>]  the whole GLM-5.3 block in one call (TP 1/2/4/8, EP 1/8/64): H 6144, 256 experts
                   top-8, I 2048 / TP, in-kernel sigmoid + bias router on a BF16 router_x, caller-quantized MXFP4 x, an
                   MXFP4 shared expert of the routed size (the last table entry; rank 0 of EP takes the tokens
                   t % EP == 0), routed_scaling_factor 2.5. The vLLM baseline is router GEMM + grouped_topk +
                   XpuFusedMoe + the shared expert's FP4 GEMMs. Group glm53.
  <model>_tp<T>[_ep<E>]_bf16  every (model, TP, EP) of the BF16 MoE comparison: models qwen36, dsv4f, dsv4p, glm53,
                   dsv41f, qwen38l, qwen38 (Qwen3.8-Flash-Next), TP 1/2/8, EP 1/8/64. With EP > 1 the experts are
                   those of rank 0 (E / EP of them); the caller's global top-k ids of other ranks are passed as -1,
                   and half of the experts of a token are local. A shape whose I per rank is not a multiple of 32
                   (qwen38 TP8: 80) or whose weights do not fit the device is skipped with a message.
Groups for --cases: mxfp4 (default), glm53 (the sigmoid-router block grid), mxfp8 (the MXFP8 shared expert cases),
mx8routed (MXFP8 routed experts), w16 (EP 1 shapes MegaMOE runs), w16_ep (EP > 1), jira (all of the BF16
comparison), mx4grid (the MXFP4 grid), all; names and shell-style patterns work too.

Routing of the caller top-k cases (--routing): randperm (distinct uniform experts a token), balanced (the
aiconfigurator collector's balanced_logits, softmax weights), skew:<alpha> (experts drawn with probability
~ 1 / rank^alpha over a fixed random order).

Timing: weight sets run back to back in one XPU graph (benchmarks.utils.bench_gpu_time_with_xpugraph),
cycled to at least --min-calls (32) calls a replay (a replay has a fixed cost of tens of us that fewer calls
would add to each), per-call median of REPS replays. With --nsets > 1 the sets are cold: a case uses at least
--nsets sets, and more when needed so that one replay reads at least four L2 (--l2-mb, default the device's) of
weights; large cases are capped to bound the weight memory. --nsets 1 times warm weights. The sets are the
script's own rotation (the vLLM arm holds its weights in an object the API cannot clone), so the API's
cold_l2_cache is off.
With vllm_xpu_kernels installed, each case also times the unfused vLLM XPU path and reports the speedup
(vLLM time / MegaMOE time) and the relative difference of the outputs. Every call must leave the
workspace sync counters zero.

Regression: --save base.json stores the MegaMOE times; --compare base.json fails (exit 1) when a case is
slower than the stored time by more than --tol, when its output differs from the vLLM path by more than
1e-2 (the case's rel_tol if set), or when the sync counters are left non-zero.

usage: python benchmark_megamoe.py [--cases mxfp4|w16|all|qwen38_block,...] [--ms 1,2,4,8,12,16] [--nsets 3]
                                   [--routing randperm|balanced|skew:1.2]
                                   [--save base.json | --compare base.json [--tol 0.05]]
"""

import argparse
import fnmatch
import json
import math
import statistics
import sys

import torch
import torch.nn.functional as F

import deepklox

try:
    from benchmarks.utils import bench_gpu_time_with_xpugraph, get_l2_cache_size
except ModuleNotFoundError:
    from utils import bench_gpu_time_with_xpugraph, get_l2_cache_size

try:
    import vllm_xpu_kernels._C  # noqa: F401
    import vllm_xpu_kernels._moe_C  # noqa: F401
    import vllm_xpu_kernels._xpu_C  # noqa: F401
    from vllm_xpu_kernels.fused_moe_interface import XpuFusedMoe
except ImportError:
    XpuFusedMoe = None

DEV = "xpu"
# Xe-cores (subslices) the persistent kernel fills one work-group each; the
# task layout (OneUnitTasks vs TailSplit) is chosen from this count.
_WORKERS = None


def workers():
    global _WORKERS
    if _WORKERS is None:
        try:
            _WORKERS = torch.xpu.get_device_properties(DEV).gpu_subslice_count
        except (AttributeError, RuntimeError):
            _WORKERS = 0
    return _WORKERS


SYNC_COUNTERS = 6 + 2 * 16  # claim .. sh2_claim, ready[16], done[16]
L2_BYTES = None  # set in main(): --l2-mb or the device's last-level cache
TABLE = slice(4096, 4096 + 16 + 1024)  # rt_done, expert masks
CASES = {
    "qwen38_block": dict(
        E=512, K=10, H=2560, I=320, Is=320, router=True, shared="bf16_gated"
    ),
    "qwen38_block_nk": dict(
        E=512,
        K=10,
        H=2560,
        I=320,
        Is=320,
        router=True,
        shared="bf16_gated",
        down_nk=True,
    ),
    "qwen4_routed": dict(E=256, K=8, H=2048, I=512, Is=0, router=True),
    "qwen36_block": dict(
        E=256, K=8, H=2048, I=512, Is=512, router=True, shared="bf16_gated"
    ),
    "qwen38_experts": dict(E=512, K=10, H=2560, I=320, Is=0, given_x=True),
    "glm53_routed": dict(E=288, K=8, H=4096, I=512, Is=0, limit=10.0),
    "glm53_block": dict(E=288, K=8, H=4096, I=512, Is=512, limit=10.0, shared="mxfp8"),
    "glm53_block_noclamp": dict(E=288, K=8, H=4096, I=512, Is=512, shared="mxfp8"),
    "glm53_block_tp1": dict(
        E=288, K=8, H=4096, I=2048, Is=2048, limit=10.0, shared="mxfp8"
    ),
    "glm53_block_tp2": dict(
        E=288, K=8, H=4096, I=1024, Is=1024, limit=10.0, shared="mxfp8"
    ),
    "glm53_block_tp8": dict(
        E=288, K=8, H=4096, I=256, Is=256, limit=10.0, shared="mxfp8"
    ),
    "glm53_block_noclamp_tp8": dict(E=288, K=8, H=4096, I=256, Is=256, shared="mxfp8"),
    "glm53_routed_tp8": dict(E=288, K=8, H=4096, I=256, Is=0, limit=10.0),
    "dsv41_tp4": dict(E=384, K=6, H=5120, I=576, Is=0),
}
MXFP4_CASES = list(CASES)
MX8_ROUTED = []
for _tp in (1, 2, 4, 8):
    for _sh in ("mxfp8", "mxfp8_packed", None):
        _n = {
            "mxfp8": f"glm53_mx8_tp{_tp}",
            "mxfp8_packed": f"glm53_mx8p_tp{_tp}",
            None: f"glm53_mx8_routed_tp{_tp}",
        }[_sh]
        CASES[_n] = dict(
            E=288,
            K=8,
            H=4096,
            I=2048 // _tp,
            Is=2048 // _tp if _sh else 0,
            limit=10.0,
            routed="mxfp8",
            # vLLM quantizes the fp32 SwiGLU output, MegaMOE the bf16-rounded one;
            # tests/test_megamoe.py checks MegaMOE against its W8A8 reference.
            rel_tol=3e-2,
            **({"shared": _sh} if _sh else {}),
        )
        MX8_ROUTED.append(_n)
# HY4 block per TP rank (TP 1 is the PP 8 layout).
HY4 = []
for _tp in (8, 1):
    CASES[f"hy4_tp{_tp}"] = dict(
        E=256,
        Eg=256,
        ep=1,
        K=8,
        H=6144,
        I=2048 // _tp,
        Is=2048 // _tp,
        limit=10.0,
        clamp_shared=False,
        scale=2.827,
        sigmoid=True,
        routed="mxfp8",
        shared="mxfp8_packed",
        rel_tol=3e-2,
    )
    HY4.append(f"hy4_tp{_tp}")
# BF16 MoE comparison models: H, I (all ranks), top-k, experts (all ranks)
JIRA_MODELS = {
    "qwen36": (2048, 512, 8, 256),  # Qwen3.6-35B-A3B
    "dsv4f": (4096, 2048, 6, 256),  # DeepSeek-V4-Flash
    "dsv4p": (7168, 3072, 6, 384),  # DeepSeek-V4-Pro
    "glm53": (6144, 2048, 8, 256),  # GLM-5.3
    "dsv41f": (5120, 2304, 6, 384),  # DeepSeek-V4.1-Flash
    "qwen38l": (8192, 2048, 10, 512),  # Qwen3.8-2.4T-A95B
    "qwen38": (2560, 640, 10, 512),  # Qwen3.8-Flash-Next
}
JIRA_TP, JIRA_EP = (1, 2, 8), (1, 8, 64)
WEIGHT_BYTES_MAX = 0.8  # of the device memory, for one weight set


def w16_name(model, tp, ep):
    return f"{model}_tp{tp}" + (f"_ep{ep}" if ep > 1 else "") + "_bf16"


# Every (model, TP, EP) of the comparison: per-rank I = I / TP, local experts = E / EP (rank 0 of an
# expert-parallel group; the caller's top-k ids are global, the ones of other ranks are passed as -1).
W16_SHAPES = {}  # EP = 1: name -> (H, I per rank, top-k, experts)
for _m, (_h, _i, _k, _e) in JIRA_MODELS.items():
    for _tp in JIRA_TP:
        for _ep in JIRA_EP:
            _c = dict(
                E=_e // _ep, Eg=_e, ep=_ep, K=_k, H=_h, I=_i // _tp, Is=0, w16="bf16"
            )
            if _c["I"] % 32:
                _c["skip"] = f"I per rank is {_c['I']}, not a multiple of 32"
            CASES[w16_name(_m, _tp, _ep)] = _c
            if _ep == 1 and "skip" not in _c:
                W16_SHAPES[f"{_m}_tp{_tp}"] = (_h, _i // _tp, _k, _e)
for _n in ("qwen38_tp2", "dsv4f_tp8"):
    _h, _i, _k, _e = W16_SHAPES[_n]
    CASES[_n + "_fp16"] = dict(E=_e, Eg=_e, ep=1, K=_k, H=_h, I=_i, Is=0, w16="fp16")
CASES["qwen38_block_bf16"] = dict(
    E=512, K=10, H=2560, I=320, Is=320, router=True, shared="bf16_gated", w16="bf16"
)
# MXFP4 routed experts over the same (model, TP, EP) grid, caller top-k, no shared expert.
MX4GRID = []
for _m, (_h, _i, _k, _e) in JIRA_MODELS.items():
    for _tp in JIRA_TP:
        for _ep in JIRA_EP:
            _c = dict(E=_e // _ep, Eg=_e, ep=_ep, K=_k, H=_h, I=_i // _tp, Is=0)
            if _c["I"] % 64:
                _c["skip"] = f"I per rank is {_c['I']}, not a multiple of 64"
            _n = f"{_m}_tp{_tp}" + (f"_ep{_ep}" if _ep > 1 else "") + "_mxfp4"
            CASES[_n] = _c
            MX4GRID.append(_n)
# GLM-5.3 block: sigmoid router, MXFP4 x and shared expert; E is the routed experts of this rank (the
# shared expert is one more table entry), Eg all of them.
GLM53_BLOCK = []
for _tp in (1, 2, 4, 8):
    for _ep in JIRA_EP:
        _h, _i, _k, _e = JIRA_MODELS["glm53"]
        _n = f"glm53_sigmoid_tp{_tp}" + (f"_ep{_ep}" if _ep > 1 else "")
        CASES[_n] = dict(
            E=_e // _ep,
            Eg=_e,
            ep=_ep,
            K=_k,
            H=_h,
            I=_i // _tp,
            Is=0,
            sigmoid=True,
            given_x=True,
            shared="mxfp4",
        )
        GLM53_BLOCK.append(_n)
SCALE = 2.5  # routed_scaling_factor of the sigmoid cases
GROUPS = {
    "glm53": GLM53_BLOCK,
    "mxfp4": MXFP4_CASES,
    "mxfp8": [n for n in MXFP4_CASES if CASES[n].get("shared") == "mxfp8"],
    "mx8routed": MX8_ROUTED,
    "hy4": HY4,
    "w16": [
        n
        for n, c in CASES.items()
        if c.get("w16") and c.get("ep", 1) == 1 and "skip" not in c
    ],
    "w16_ep": [n for n, c in CASES.items() if c.get("ep", 1) > 1],
    "jira": [
        n
        for n, c in CASES.items()
        if c.get("w16") and n != "qwen38_block_bf16" and not n.endswith("_fp16")
    ],
    "mx4grid": MX4GRID,
    "all": list(CASES),
}
ROUTING = "randperm"
WEIGHT_BUDGET = 64e9  # bytes of routed weights over all sets of a case


def prepack_kn(w):
    """e4m3 [E, N, K] as XpuFusedMoe prepacks it for the Xe3 grouped GEMM: [E, K, N], dwords
    [K / 64][N / 16][2][8][16] an expert; one expert at a time to bound memory."""
    e, n, k = w.shape
    out = torch.empty(e, k, n, dtype=w.dtype, device=w.device)
    for i in range(e):
        out[i] = (
            w[i]
            .t()
            .contiguous()
            .view(torch.uint8)
            .view(k // 64, 2, 8, 4, n // 16, 16)
            .permute(0, 4, 1, 2, 5, 3)
            .reshape(k, n)
            .view(w.dtype)
        )
    return out


def mxfp8_weight(n, k, g):
    w = (torch.randn(n, k, device=DEV, generator=g) * 0.02).to(torch.float8_e4m3fn)
    s = torch.randint(
        122, 130, (k // 32, n), dtype=torch.uint8, device=DEV, generator=g
    )
    return w, s.view(torch.float8_e8m0fnu).t()


def mxfp4_linear(xq, xs, w, ws):
    """vLLM's MXFP4 linear on a quantized input: w [K, N] view of [N, K/2], ws [K/32, N] contiguous."""
    return torch.ops._xpu_C.fp4_gemm(
        xq.view(torch.float4_e2m1fn_x2), w, xs, ws, torch.bfloat16, None
    )


def dtype_of(c):
    return {"bf16": torch.bfloat16, "fp16": torch.float16}.get(
        c.get("w16"), torch.bfloat16
    )


def extra_weights(c, st, bf16, g):
    """Router and shared expert weights."""
    E, H, inter_s = c["E"], c["H"], c["Is"]
    if c.get("router"):
        st["router"] = bf16(E, H, s=0.04)
    if c.get("sigmoid") and c.get("routed") == "mxfp8":
        st["router"] = bf16(c["Eg"], H, s=0.04)
        st["bias"] = torch.rand(c["Eg"], device=DEV, generator=g) * 0.3 - 0.25
    if c.get("shared") == "bf16_gated":
        st.update(
            gu=bf16(2 * inter_s, H, s=0.02),
            dn=bf16(H, inter_s, s=0.05),
            gate=bf16(H, s=0.02),
        )
        if c.get("down_nk"):
            st["dn"] = st["dn"].t().contiguous().t()
    elif c.get("shared") in ("mxfp8", "mxfp8_packed"):
        st["gu"], st["gu_s"] = mxfp8_weight(2 * inter_s, H, g)
        st["dn"], st["dn_s"] = mxfp8_weight(H, inter_s, g)
        if c["shared"] == "mxfp8_packed":
            st["shared_buf"] = deepklox.megamoe_pack_shared_expert(
                st["gu"], st["gu_s"], st["dn"], st["dn_s"], st["s13"], st["s2"]
            )
    return st


def make_set(c, seed):
    """One weight set: routed MXFP4 experts (prepacked for XPU), router and shared weights."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    E, H, inter = c["E"], c["H"], c["I"]

    def codes(shape, lo, hi):
        return torch.randint(lo, hi, shape, dtype=torch.uint8, device=DEV, generator=g)

    def bf16(*shape, s):
        return (torch.randn(*shape, device=DEV, generator=g) * s).to(torch.bfloat16)

    def make_moe(**kw):
        moe = XpuFusedMoe(**kw)
        if hasattr(moe, "prepack_weights"):
            moe.prepack_weights()
        return moe

    st = {}
    if c.get("w16"):
        # XpuFusedMoe prepacks the checkpoint-layout weights for the Xe3 grouped GEMM.
        dt = dtype_of(c)
        p = lambda t: torch.nn.Parameter(t, requires_grad=False)  # noqa: E731

        def w(*shape):
            return torch.randn(*shape, device=DEV, generator=g, dtype=dt).mul_(0.03)

        moe = make_moe(
            w13=p(w(E, 2 * inter, H)),
            w13_scales=None,
            w13_bias=None,
            w2=p(w(E, H, inter)),
            w2_scales=None,
            w2_bias=None,
            n_experts_per_token=c["K"],
            activation="silu",
            num_experts=E,
            **({"ep_rank": 0, "ep_size": c["ep"]} if c.get("ep", 1) > 1 else {}),
        )
        st.update(moe=moe, w13=moe.w13.data, s13=None, w2=moe.w2.data, s2=None)
        return extra_weights(c, st, bf16, g)
    if c.get("routed") == "mxfp8":
        # Checkpoint layout: e4m3 [E, N, K], e8m0 [E, N, K / 32] kept K-major as vLLM keeps them.
        def mx8(n, k):
            w = torch.empty(E, n, k, device=DEV, dtype=torch.float8_e4m3fn)
            for e in range(E):  # one expert at a time: no [E, N, K] fp32 temporary
                w[e] = torch.randn(n, k, device=DEV, generator=g) * 0.02
            sc = codes((E, k // 32, n), 122, 130).transpose(1, 2)
            return w, sc.view(torch.float8_e8m0fnu)

        w13, s13 = mx8(2 * inter, H)
        w2, s2 = mx8(H, inter)
        if XpuFusedMoe is None:
            st.update(w13=prepack_kn(w13), s13=s13, w2=prepack_kn(w2), s2=s2)
        else:
            # MegaMOE reads the tensors XpuFusedMoe rewrites in place, as in vLLM.
            p = lambda t: torch.nn.Parameter(t.contiguous(), requires_grad=False)  # noqa: E731
            moe = make_moe(
                w13=p(w13),
                w13_scales=p(s13),
                w13_bias=None,
                w2=p(w2),
                w2_scales=p(s2),
                w2_bias=None,
                n_experts_per_token=c["K"],
                activation="silu",
                num_experts=E,
                **({"gemm1_clamp_limit": c["limit"]} if c.get("limit") else {}),
            )
            st.update(
                moe=moe,
                w13=moe.w13.data,
                s13=moe.gemm1_wei_scales,
                w2=moe.w2.data,
                s2=moe.gemm2_wei_scales,
            )
        del w13, w2
        return extra_weights(c, st, bf16, g)
    n_tab = E + 1 if c.get("sigmoid") else E  # the last one is the shared expert
    w13, s13 = (
        codes((n_tab, 2 * inter, H // 2), 0, 256),
        codes((n_tab, 2 * inter, H // 32), 118, 126),
    )
    w2, s2 = (
        codes((n_tab, H, inter // 2), 0, 256),
        codes((n_tab, H, inter // 32), 120, 128),
    )
    if c.get("sigmoid"):
        # MegaMOE reads the table with the shared expert; vLLM the routed experts and a linear.
        st.update(
            w13=deepklox.prepack_moe_weights_xe3(w13[:E]),
            s13=s13[:E],
            w2=deepklox.prepack_moe_weights_xe3(w2[:E]),
            s2=s2[:E],
            shared=deepklox.megamoe_pack_shared_expert(
                w13[E], s13[E], w2[E], s2[E], s13[:E], s2[:E]
            ),
            router=bf16(c["Eg"], H, s=0.04),
            bias=torch.rand(c["Eg"], device=DEV, generator=g) * 0.1,
        )
        if XpuFusedMoe is not None:
            p = lambda t, d: torch.nn.Parameter(t.view(d), requires_grad=False)  # noqa: E731
            st["moe"] = make_moe(
                w13=p(w13[:E].contiguous(), torch.float4_e2m1fn_x2),
                w13_scales=p(s13[:E].contiguous(), torch.float8_e8m0fnu),
                w13_bias=None,
                w2=p(w2[:E].contiguous(), torch.float4_e2m1fn_x2),
                w2_scales=p(s2[:E].contiguous(), torch.float8_e8m0fnu),
                w2_bias=None,
                n_experts_per_token=c["K"],
                activation="silu",
                num_experts=E,
                **({"ep_rank": 0, "ep_size": c["ep"]} if c.get("ep", 1) > 1 else {}),
            )
            st["sgu"] = w13[E].view(torch.float4_e2m1fn_x2).t()
            st["sgu_s"] = s13[E].view(torch.float8_e8m0fnu).t().contiguous()
            st["sdn"] = w2[E].view(torch.float4_e2m1fn_x2).t()
            st["sdn_s"] = s2[E].view(torch.float8_e8m0fnu).t().contiguous()
        return st
    if XpuFusedMoe is not None:
        p = lambda t, d: torch.nn.Parameter(t.view(d), requires_grad=False)  # noqa: E731
        moe = make_moe(
            w13=p(w13, torch.float4_e2m1fn_x2),
            w13_scales=p(s13, torch.float8_e8m0fnu),
            w13_bias=None,
            w2=p(w2, torch.float4_e2m1fn_x2),
            w2_scales=p(s2, torch.float8_e8m0fnu),
            w2_bias=None,
            n_experts_per_token=c["K"],
            activation="silu",
            num_experts=E,
            **({"gemm1_clamp_limit": c["limit"]} if c.get("limit") else {}),
            **({"ep_rank": 0, "ep_size": c["ep"]} if c.get("ep", 1) > 1 else {}),
        )
        st.update(
            moe=moe,
            w13=moe.w13.data.view(torch.uint8),
            s13=moe.gemm1_wei_scales.view(torch.uint8),
            w2=moe.w2.data.view(torch.uint8),
            s2=moe.gemm2_wei_scales.view(torch.uint8),
        )
    else:
        st.update(
            w13=deepklox.prepack_moe_weights_xe3(w13),
            s13=s13,
            w2=deepklox.prepack_moe_weights_xe3(w2),
            s2=s2,
        )
    return extra_weights(c, st, bf16, g)


def quant_mxfp4(x):
    xq = torch.empty(x.shape[0], x.shape[1] // 2, dtype=torch.uint8, device=DEV)
    xs = torch.empty(
        x.shape[0], x.shape[1] // 32, dtype=torch.float8_e8m0fnu, device=DEV
    )
    torch.ops._C.per_token_group_quant_mxfp4(x, xq, xs, 32, 1e-10)
    return xq, xs


def quant_mxfp8(x):
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    s = torch.empty(
        x.shape[0], x.shape[1] // 32, device=DEV, dtype=torch.float8_e8m0fnu
    )
    torch.ops._C.per_token_group_fp8_quant(
        x, q, s, 32, 1e-10, -448.0, 448.0, True, False, False
    )
    return q, s


def mxfp8_linear(x, w, ws):
    q, s = quant_mxfp8(x)
    return torch.ops._xpu_C.fp8_gemm(q, w.t(), torch.bfloat16, s, ws.t(), None)


def balanced_logits(num_tokens, num_experts, topk):
    """The aiconfigurator collector's balanced routing logits."""
    stride = math.ceil(num_experts / topk)
    token_indices = torch.arange(num_tokens).unsqueeze(1)
    topk_indices = torch.arange(topk).unsqueeze(0)
    if num_tokens >= stride:
        h = (token_indices + topk_indices * stride) % num_experts
    else:
        h = (token_indices * stride / num_tokens + topk_indices * stride) % num_experts
    expert_map = F.one_hot(h.long(), num_classes=num_experts).sum(1)
    return F.softmax(expert_map.bfloat16(), dim=1)


def inputs(c, m):
    """x, global expert ids and weights. With expert parallelism (rank 0 holds experts [0, E)) half of the
    experts of a token (at least one) are local, so that the output is not empty."""
    g = torch.Generator(device=DEV).manual_seed(1000 + m)
    E, K = c.get("Eg", c["E"]), c["K"]
    x = (torch.randn(m, c["H"], device=DEV, generator=g) * 0.5).to(dtype_of(c))
    if c.get("ep", 1) > 1:
        nl = min(max(K // 2, 1), c["E"])
        ids = torch.stack(
            [
                torch.cat(
                    [
                        torch.randperm(c["E"], device=DEV, generator=g)[:nl],
                        c["E"]
                        + torch.randperm(E - c["E"], device=DEV, generator=g)[: K - nl],
                    ]
                )
                for _ in range(m)
            ]
        ).int()
        w = torch.rand(m, K, device=DEV, generator=g)
        return x, ids, w / w.sum(-1, keepdim=True)
    if ROUTING == "balanced":
        top, ids = torch.topk(balanced_logits(m, E, K).to(DEV).float(), K, dim=-1)
        return x, ids.int(), F.softmax(top, dim=-1)
    if ROUTING.startswith("skew:"):
        order = torch.randperm(E, device=DEV, generator=g)
        prob = torch.empty(E, device=DEV)
        prob[order] = 1.0 / torch.arange(1, E + 1, device=DEV).float() ** float(
            ROUTING[5:]
        )
        ids = torch.multinomial(
            prob.expand(m, E), K, replacement=False, generator=g
        ).int()
    else:
        ids = torch.stack(
            [torch.randperm(E, device=DEV, generator=g)[:K] for _ in range(m)]
        ).int()
    w = torch.rand(m, K, device=DEV, generator=g)
    return x, ids, w / w.sum(-1, keepdim=True)


def run_mega(c, s, x, ids, w, out, ws, xq):
    kw = dict(out=out)
    if c.get("sigmoid") and c.get("routed") == "mxfp8":
        kw.update(
            router_weight=s["router"],
            router_bias=s["bias"],
            routed_scaling_factor=c["scale"],
            clamp_shared=c.get("clamp_shared", True),
        )
    elif c.get("sigmoid"):
        kw.update(
            router_x=x,
            router_weight=s["router"],
            router_bias=s["bias"],
            routed_scaling_factor=SCALE,
            shared_mod=c["ep"],
            shared_expert=s["shared"],
        )

    elif c.get("router"):
        kw["router_weight"] = s["router"]
    else:
        kw.update(topk_ids=ids, topk_weights=w)
    if c.get("limit"):
        kw["swiglu_limit"] = c["limit"]
    if c.get("shared") == "bf16_gated":
        kw.update(shared_gate_up=s["gu"], shared_down=s["dn"], shared_gate=s["gate"])
    elif c.get("shared") == "mxfp8_packed":
        kw.update(shared_expert=s["shared_buf"], shared_mod=1)
    elif c.get("shared") == "mxfp8":
        kw.update(
            shared_gate_up=s["gu"],
            shared_down=s["dn"],
            shared_gate_up_scale=s["gu_s"],
            shared_down_scale=s["dn_s"],
        )
    if c.get("given_x"):
        deepklox.megamoe_decode(
            xq[0], s["w13"], s["s13"], s["w2"], s["s2"], ws, x_scale=xq[1], **kw
        )
    else:
        deepklox.megamoe_decode(x, s["w13"], s["s13"], s["w2"], s["s2"], ws, **kw)


def run_vllm_sigmoid(c, s, x, out, xq):
    """The ops vLLM runs for the GLM-5.3 block, the shared expert on the tokens t % EP == 0."""
    logits = torch.mm(x, s["router"].T, out_dtype=torch.float32)
    w, ids = torch.ops._moe_C.grouped_topk(
        logits, 1, 1, c["K"], True, 1.0, s["bias"], 1
    )
    q, qs = xq
    s["moe"].apply(
        output=out,
        hidden_states=q.view(torch.float4_e2m1fn_x2),
        topk_weights=w.float(),
        topk_ids=ids.to(torch.int32),
        a1q_scale=qs,
        a2_scale=None,
    )
    out.mul_(SCALE)
    ep = c["ep"]
    q, qs = q[::ep].contiguous(), qs[::ep].contiguous()
    act = torch.empty(q.shape[0], c["I"], dtype=torch.bfloat16, device=DEV)
    torch.ops._C.silu_and_mul(act, mxfp4_linear(q, qs, s["sgu"], s["sgu_s"]))
    aq, as_ = quant_mxfp4(act)
    out[::ep] += mxfp4_linear(aq, as_, s["sdn"], s["sdn_s"])


def run_vllm_hy4(c, s, x, out):
    """The ops vLLM runs for the HY4 block: fp32 router GEMM, grouped_topk, the MXFP8 experts, the shared
    expert's MXFP8 GEMMs without the clamp."""
    logits = torch.mm(x, s["router"].T, out_dtype=torch.float32)
    w, ids = torch.ops._moe_C.grouped_topk(
        logits, 1, 1, c["K"], True, 1.0, s["bias"], 1
    )
    q, qs = quant_mxfp8(x)
    s["moe"].apply(
        output=out,
        hidden_states=q,
        topk_weights=w.float(),
        topk_ids=ids.to(torch.int32),
        a1q_scale=qs,
        a2_scale=None,
    )
    out.mul_(c["scale"])
    act = torch.empty(x.shape[0], c["Is"], dtype=torch.bfloat16, device=DEV)
    torch.ops._C.silu_and_mul(act, mxfp8_linear(x, s["gu"], s["gu_s"]))
    out.add_(mxfp8_linear(act, s["dn"], s["dn_s"]))


def run_vllm(c, s, x, ids, w, out, ws, xq):
    if c.get("sigmoid") and c.get("routed") == "mxfp8":
        return run_vllm_hy4(c, s, x, out)
    if c.get("sigmoid"):
        return run_vllm_sigmoid(c, s, x, out, xq)
    if c.get("router"):
        logits = F.linear(x, s["router"])
        m = x.shape[0]
        w = torch.empty(m, c["K"], dtype=torch.float32, device=DEV)
        ids = torch.empty(m, c["K"], dtype=torch.int32, device=DEV)
        src = torch.empty(m, c["K"], dtype=torch.int32, device=DEV)
        torch.ops._moe_C.topk_softmax(w, ids, src, logits, True, None, None)
    if c.get("w16"):
        s["moe"].apply(output=out, hidden_states=x, topk_weights=w, topk_ids=ids)
    elif c.get("routed") == "mxfp8":
        q, qs = quant_mxfp8(x)
        s["moe"].apply(
            output=out,
            hidden_states=q,
            topk_weights=w,
            topk_ids=ids,
            a1q_scale=qs,
            a2_scale=None,
        )
    else:
        q, qs = xq if c.get("given_x") else quant_mxfp4(x)
        s["moe"].apply(
            output=out,
            hidden_states=q.view(torch.float4_e2m1fn_x2),
            topk_weights=w,
            topk_ids=ids,
            a1q_scale=qs,
            a2_scale=None,
        )
    Is = c["Is"]
    if c.get("shared") == "bf16_gated":
        act = torch.empty(x.shape[0], Is, dtype=x.dtype, device=DEV)
        torch.ops._C.silu_and_mul(act, F.linear(x, s["gu"]))
        out.add_(
            torch.sigmoid(F.linear(x, s["gate"].view(1, -1))) * F.linear(act, s["dn"])
        )
    elif c.get("shared") in ("mxfp8", "mxfp8_packed"):
        act = torch.empty(x.shape[0], Is, dtype=torch.bfloat16, device=DEV)
        gu = mxfp8_linear(x, s["gu"], s["gu_s"])
        if c.get("limit"):
            torch.ops._C.silu_and_mul_with_clamp(act, gu, c["limit"], 1.0, 0.0)
        else:
            torch.ops._C.silu_and_mul(act, gu)
        out.add_(mxfp8_linear(act, s["dn"], s["dn_s"]))


MIN_CALLS = 32  # calls per graph replay, so that the replay's fixed cost is spread thin


def graph_time(fn, sets, args, reps):
    """Median per-call us over `reps` graph replays; one replay cycles the sets to MIN_CALLS calls."""
    outs = [torch.empty_like(args[0]) for _ in sets]
    # The weight sets cycled in whole cycles; one replay launches at least MIN_CALLS calls.
    order = [i % len(sets) for i in range(-(-MIN_CALLS // len(sets)) * len(sets))]

    def body():
        for i in order:
            fn(sets[i], outs[i])

    body()
    torch.xpu.synchronize()
    ms = bench_gpu_time_with_xpugraph(
        body,
        dry_run_iters=3,
        repeat_iters=reps,
        num_iters_within_graph=1,
        cold_l2_cache=False,
    )
    return statistics.median(ms) * 1e3 / len(order), outs[0]


def task_mode(pairs, intermediate, slice_, workers, max_mode, more):
    """Task layout of megamoe_config.hpp::task_mode."""
    tasks = (pairs * (intermediate // slice_) + 1) // 2
    if tasks > workers:
        return 1 if more and tasks <= workers + workers // 2 else 0
    if 2 * tasks > workers:
        return 0
    return 2 if max_mode >= 2 and 4 * tasks <= workers else 1


def variant(c, m):
    """Kernel instance the call dispatches to."""
    if c.get("w16"):
        return f"RoutedW16<{c['w16']}>"
    if c.get("sigmoid") and c.get("routed") == "mxfp8":
        return f"SharedApart<SwigluClamp<SigmoidBiasRouter<RoutedMxfp8<{8 if m <= 8 else 16}>>>>"
    if c.get("sigmoid"):
        return f"GivenX<SigmoidBiasRouter<Mxfp4Moe<{8 if m <= 8 else 16}>>>"
    if c.get("router") and c["E"] == 256:
        if m <= 4 and c.get("shared") != "mxfp8" and not c.get("limit"):
            return "megamoe_small::SoftmaxRouter256<8>"
        base = f"SoftmaxRouter256<Mxfp4Moe<{8 if m <= 8 else 16}>>"
        # megamoe.cpp: with M <= 8, no shared expert and no bias, the main
        # kernel takes task_mode(pairs, I, 64, workers, 1, false); clamp
        # calls force mode 0 (TailSplit + SwigluClamp).
        mode = 0
        if m <= 8 and not c.get("shared") and not c.get("limit"):
            mode = task_mode(m * c["K"], c["I"], 64, workers(), 1, False)
        if c.get("shared") == "mxfp8":
            base = f"SharedMxfp8<TailSplit<{base}>>"
            if c.get("limit"):
                base = f"SwigluClamp<{base}>"
        elif c.get("limit"):
            base = f"SwigluClamp<TailSplit<{base}>>"
        elif mode == 1:
            base = f"OneUnitTasks<{base}>"
        else:
            base = f"TailSplit<{base}>"
        return base
    name = (
        "GivenX"
        if c.get("given_x")
        else "SharedMxfp8"
        if c.get("shared") == "mxfp8"
        else "Mxfp4Moe"
    )
    if c.get("routed") == "mxfp8":
        name = {
            "mxfp8": "SharedMxfp8<RoutedMxfp8",
            "mxfp8_packed": "SharedApart<RoutedMxfp8",
        }.get(c.get("shared"), "RoutedMxfp8") + "<Mxfp4Moe"
        if c.get("limit"):
            name = "SwigluClamp<" + name
        return f"{name}<{8 if m <= 8 else 16}>" + ">" * name.count("<")
    if c.get("limit") and not c.get("given_x"):
        name = "SwigluClamp<" + name + ">"
    return f"{name}<{8 if m <= 8 else 16}>"


def weight_bytes(c, ids):
    E, H, inter, inter_s = c["E"], c["H"], c["I"], c["Is"]
    per_expert = (
        3 * inter * H * 2
        if c.get("w16")
        else 3 * inter * H * 33 // 32
        if c.get("routed") == "mxfp8"
        else 3 * inter * H // 2 + 3 * inter * H // 32
    )
    shared = {
        "mxfp4": per_expert,
        "bf16_gated": (3 * inter_s * H + H) * 2,
        "mxfp8": 3 * inter_s * H * 33 // 32,
        "mxfp8_packed": 3 * inter_s * H * 33 // 32,
    }.get(c.get("shared"), 0)
    router = c.get("Eg", E) * H * 2 if c.get("router") or c.get("sigmoid") else 0
    used = ids[(ids >= 0) & (ids < E)]
    return int(used.unique().numel()) * per_expert + shared + router


def call_bytes(c, m):
    """Weight bytes of a call with m tokens on distinct experts."""
    ids = torch.arange(min(c["E"], m * c["K"])).view(1, -1)
    return weight_bytes(c, ids)


def run_case(name, c, ms, nsets, reps):
    if c.get("skip"):
        print(f"{name}: skipped, {c['skip']}")
        return []
    if c.get("w16") and not hasattr(deepklox, "MEGAMOE_W16_MAX_TOKENS"):
        print(f"{name}: skipped, this deepklox has no BF16 / FP16 MegaMOE")
        return []
    if c.get("w16") and XpuFusedMoe is None:
        print(f"{name}: skipped, BF16 / FP16 weights are prepacked by vllm_xpu_kernels")
        return []
    if nsets > 1:
        nsets = max(nsets, math.ceil(4 * L2_BYTES / call_bytes(c, min(ms))))
    per_set = (
        c["E"]
        * 3
        * c["H"]
        * c["I"]
        * (2 if c.get("w16") else 2.1 if c.get("routed") == "mxfp8" else 0.53)
    )
    if c.get("sigmoid"):
        per_set *= 2.5  # the table and vLLM's copy of the experts, and the raw codes while building
    if per_set > WEIGHT_BYTES_MAX * torch.xpu.get_device_properties(DEV).total_memory:
        print(
            f"{name}: skipped, the weights of one set ({per_set / 1e9:.1f} GB) do not fit the device"
        )
        return []
    nsets = max(1, min(nsets, int(WEIGHT_BUDGET // per_set)))
    try:
        sets = [make_set(c, s) for s in range(nsets)]
    except (RuntimeError, torch.OutOfMemoryError) as err:
        print(
            f"{name}: skipped, the weights could not be set up: {str(err).splitlines()[0][:110]}"
        )
        torch.xpu.empty_cache()
        return []
    ws = deepklox.megamoe_workspace(DEV, c["H"], c["Is"])
    rows = []
    for m in ms:
        cap = (
            getattr(deepklox, "MEGAMOE_W16_MAX_TOKENS", 4)
            if c.get("w16")
            else deepklox.MEGAMOE_MAX_TOKENS
        )
        if m > cap:
            continue
        x, ids, w = inputs(c, m)
        xq = quant_mxfp4(x) if c.get("given_x") else None
        # With expert parallelism the caller maps the ids of other ranks to -1 (not timed here).
        kids = torch.where(ids < c["E"], ids, -1) if c.get("ep", 1) > 1 else ids
        tm, om = graph_time(
            lambda st, o: run_mega(c, st, x, kids, w, o, ws, xq), sets, (x,), reps
        )
        torch.xpu.synchronize()
        # Counters, ready[], done[] and the expert masks must be zero again.
        sync_clean = not (ws.sync[:SYNC_COUNTERS].any() or ws.sync[TABLE].any())
        row = dict(
            case=name,
            sets=nsets,
            m=m,
            variant=variant(c, m),
            mega_us=round(tm, 2),
            sync_clean=sync_clean,
        )
        # In-kernel routing picks other experts in every set (its own router): the bytes are the sets' mean.
        nbytes = weight_bytes(c, ids)
        if c.get("sigmoid") or c.get("router"):
            per_set = []
            for st in sets:
                if c.get("sigmoid"):
                    logits = torch.mm(x, st["router"].T, out_dtype=torch.float32)
                    sc = torch.sigmoid(logits) + st["bias"]
                else:
                    sc = F.linear(x, st["router"]).float()
                per_set.append(
                    weight_bytes(c, torch.topk(sc, c["K"], dim=-1).indices.int())
                )
            nbytes = sum(per_set) / len(per_set)
            ids = torch.topk(sc, c["K"], dim=-1).indices.int()  # last set, for vLLM
        row["gbps"] = round(nbytes / tm / 1e3, 0)
        if XpuFusedMoe is not None and "moe" in sets[0]:
            tv, ov = graph_time(
                lambda st, o: run_vllm(c, st, x, ids, w, o, ws, xq), sets, (x,), reps
            )
            row.update(
                vllm_us=round(tv, 2),
                speedup=round(tv / tm, 3),
                rel=float(
                    (om.double() - ov.double()).norm() / (ov.double().norm() + 1e-12)
                ),
            )
        rows.append(row)
        print(
            f"{name:19} M={m:2} {row['variant']:32} | {nsets:2} sets | MegaMOE {tm:8.2f} us {row['gbps']:6.0f} GB/s"
            + (
                f" | vLLM {row['vllm_us']:8.2f} us | speedup {row['speedup']:5.3f}x | rel {row['rel']:.1e}"
                if "vllm_us" in row
                else ""
            )
            + ("" if sync_clean else " | SYNC NOT RESET"),
            flush=True,
        )
    del sets
    torch.xpu.empty_cache()
    return rows


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--cases", default="mxfp4", help="names, patterns or groups: mxfp4, w16, all"
    )
    ap.add_argument(
        "--routing", default="randperm", help="randperm, balanced or skew:<alpha>"
    )
    ap.add_argument("--ms", default="1,2,4,8,12,16")
    ap.add_argument(
        "--nsets",
        type=int,
        default=3,
        help="weight sets cycled per graph replay (cold weights)",
    )
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument(
        "--min-calls",
        type=int,
        default=32,
        help="calls per graph replay (a replay has a fixed cost of tens of us)",
    )
    ap.add_argument(
        "--l2-mb",
        type=float,
        default=None,
        help="L2 size for the cold-set count (default: the device's last-level cache)",
    )
    ap.add_argument("--save", help="write the results to this JSON file")
    ap.add_argument(
        "--compare", help="baseline JSON from --save; exit 1 on a regression"
    )
    ap.add_argument(
        "--tol", type=float, default=0.05, help="allowed slowdown vs the baseline"
    )
    a = ap.parse_args()
    ms = [int(v) for v in a.ms.split(",")]
    global L2_BYTES, MIN_CALLS
    MIN_CALLS = a.min_calls
    L2_BYTES = int(a.l2_mb * 2**20) if a.l2_mb else get_l2_cache_size()
    print(
        f"device {torch.xpu.get_device_name()} | deepklox {getattr(deepklox, '__version__', '?')} | "
        f"vLLM baseline {'on' if XpuFusedMoe is not None else 'off (vllm_xpu_kernels missing)'} | {a.nsets} weight sets"
    )
    rows = []
    global ROUTING
    ROUTING = a.routing
    names = []
    for pat in a.cases.split(","):
        hit = GROUPS.get(pat) or [n for n in CASES if fnmatch.fnmatchcase(n, pat)]
        if not hit:
            sys.exit(f"no case matches {pat}")
        names += [n for n in hit if n not in names]
    # Every kernel instance: no register spill, the expected register file.
    kbad = []
    if hasattr(deepklox, "megamoe_kernel_check"):
        for k in deepklox.megamoe_kernel_check():
            if not k["ok"]:
                kbad.append(k)
                print(f"KERNEL CHECK FAIL {k}")
        print("kernel check: " + ("ok" if not kbad else f"{len(kbad)} failures"))
    for name in names:
        rows += run_case(name, CASES[name], ms, a.nsets, a.reps)
    if a.save:
        json.dump(rows, open(a.save, "w"), indent=1)
        print(f"saved {len(rows)} rows to {a.save}")
    bad = [
        r
        for r in rows
        if not r["sync_clean"]
        or r.get("rel", 0) > CASES[r["case"]].get("rel_tol", 1e-2)
    ]
    if a.compare:
        base = {(r["case"], r["m"]): r for r in json.load(open(a.compare))}
        for r in rows:
            b = base.get((r["case"], r["m"]))
            if b and r["mega_us"] > b["mega_us"] * (1 + a.tol):
                bad.append(r)
                print(
                    f"REGRESSION {r['case']} M={r['m']}: {r['mega_us']} us vs baseline {b['mega_us']} us"
                )
    for r in bad:
        print(f"FAIL {r['case']} M={r['m']}: {r}")
    print("PASS" if not bad and not kbad else f"{len(bad) + len(kbad)} failures")
    sys.exit(1 if bad or kbad else 0)


if __name__ == "__main__":
    main()
