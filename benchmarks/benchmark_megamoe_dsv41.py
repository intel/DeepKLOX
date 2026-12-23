# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""DeepSeek-V4.1 TP4 decode MegaMOE vs unfused vLLM-XPU benchmark.

Shape (per TP4 rank, no EP):
  E = 384 routed experts, top-6, H = 5120, I = 576 (MXFP4, UE8M0 block-32)
  1 shared expert, Is = 576, no gate (MXFP8, UE8M0 block-32)
  SwiGLU clamp limit = 10.0
  Router: BF16 [M, 5120] x [5120, 384] -> FP32 logits, sqrtsoftplus + noaux_tc bias
          for top-6 selection, unbiased sqrtsoftplus weights renormalized * 1.5

Modes (--modes):
  routed  Caller-supplied top-6 + MXFP4 routed experts (clamp=10.0)
  shared  Caller-supplied top-6 + MXFP4 routed experts + MXFP8 shared expert
  full    In-kernel sqrtsoftplus router/top-6 + MXFP4 routed + MXFP8 shared expert

The unfused vLLM-XPU baseline replicates the exact kernel sequence from vLLM-XPU:
  - Router: torch.mm(..., out_dtype=fp32) + _moe_C.topk_softplus_sqrt
  - Routed: _C.per_token_group_quant_mxfp4 + XpuFusedMoe (remap -> grouped GEMM1
            -> clamped SwiGLU + MXFP4 quant -> grouped GEMM2 -> gather/combine)
  - Shared: _C.per_token_group_fp8_quant + _xpu_C.fp8_gemm (gate_up)
            + _C.silu_and_mul_with_clamp + _C.per_token_group_fp8_quant
            + _xpu_C.fp8_gemm (down) + add_
For modes with a shared expert, both sequential (single-stream) and overlapped
(aux-stream with XPU events, matching vLLM-XPU's MULTI_STREAM_OVERLAPPED path)
unfused timings are reported.

Usage:
  python benchmarks/benchmark_megamoe_dsv41.py [--modes routed,shared,full]
      [--ms 1,4,8,16] [--nsets 3] [--reps 20] [--routing randperm|balanced|skew:1.2]
      [--no-breakdown] [--save out.json]
"""

import argparse
import json
import math
import statistics
import sys

import torch
import torch.nn.functional as F

import deepklox

try:
    from benchmarks.utils import (
        bench_gpu_time_with_xpugraph,
        get_l2_cache_size,
        settle_device,
    )
except ModuleNotFoundError:
    from utils import (
        bench_gpu_time_with_xpugraph,
        get_l2_cache_size,
        settle_device,
    )

try:
    import vllm_xpu_kernels._C  # noqa: F401
    import vllm_xpu_kernels._moe_C  # noqa: F401
    import vllm_xpu_kernels._xpu_C  # noqa: F401
    from vllm_xpu_kernels.fused_moe_interface import XpuFusedMoe
except ImportError:
    XpuFusedMoe = None

DEV = "xpu"
E = 384
K = 6
H = 5120
INTER = 576
SHARED_INTER = 576
SWIGLU_LIMIT = 10.0
ROUTED_SCALING_FACTOR = 1.5

SYNC_COUNTERS = 6 + 2 * 16
TABLE = slice(4096, 4096 + 16 + 1024)
MIN_CALLS = 32
WEIGHT_BUDGET = 64e9
WEIGHT_BYTES_MAX = 0.8
L2_BYTES = None
ROUTING = "randperm"
TIMER = "xpugraph"
TARGET_ACTIVE = None


def mxfp8_weight(n: int, k: int, g: torch.Generator):
    w = (torch.randn(n, k, device=DEV, generator=g) * 0.02).to(torch.float8_e4m3fn)
    s = torch.randint(
        122, 130, (k // 32, n), dtype=torch.uint8, device=DEV, generator=g
    )
    return w, s.view(torch.float8_e8m0fnu).t()


def quant_mxfp4(x: torch.Tensor):
    xq = torch.empty(x.shape[0], x.shape[1] // 2, dtype=torch.uint8, device=DEV)
    xs = torch.empty(
        x.shape[0], x.shape[1] // 32, dtype=torch.float8_e8m0fnu, device=DEV
    )
    torch.ops._C.per_token_group_quant_mxfp4(x, xq, xs, 32, 1e-10)
    return xq, xs


def quant_mxfp8(x: torch.Tensor):
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    s = torch.empty(
        x.shape[0], x.shape[1] // 32, device=DEV, dtype=torch.float8_e8m0fnu
    )
    torch.ops._C.per_token_group_fp8_quant(
        x, q, s, 32, 1e-10, -448.0, 448.0, True, False, False
    )
    return q, s


def mxfp8_linear(x: torch.Tensor, w: torch.Tensor, ws: torch.Tensor):
    q, s = quant_mxfp8(x)
    return torch.ops._xpu_C.fp8_gemm(q, w.t(), torch.bfloat16, s, ws.t(), None)


def balanced_logits(num_tokens: int, num_experts: int, topk: int):
    stride = math.ceil(num_experts / topk)
    token_indices = torch.arange(num_tokens).unsqueeze(1)
    topk_indices = torch.arange(topk).unsqueeze(0)
    if num_tokens >= stride:
        h = (token_indices + topk_indices * stride) % num_experts
    else:
        h = (token_indices * stride / num_tokens + topk_indices * stride) % num_experts
    expert_map = F.one_hot(h.long(), num_classes=num_experts).sum(1)
    return F.softmax(expert_map.bfloat16(), dim=1)


def make_inputs(m: int):
    g = torch.Generator(device=DEV).manual_seed(1000 + m)
    x = (torch.randn(m, H, device=DEV, generator=g) * 0.5).to(torch.bfloat16)
    if ROUTING == "balanced":
        top, ids = torch.topk(balanced_logits(m, E, K).to(DEV).float(), K, dim=-1)
        w = F.softmax(top, dim=-1) * ROUTED_SCALING_FACTOR
        return x, ids.int(), w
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
    w = w / w.sum(-1, keepdim=True) * ROUTED_SCALING_FACTOR
    return x, ids, w


def make_set(seed: int, need_shared: bool, need_router: bool):
    g = torch.Generator(device=DEV).manual_seed(seed)

    def codes(shape, lo, hi):
        return torch.randint(lo, hi, shape, dtype=torch.uint8, device=DEV, generator=g)

    w13 = codes((E, 2 * INTER, H // 2), 0, 256)
    s13 = codes((E, 2 * INTER, H // 32), 118, 126)
    w2 = codes((E, H, INTER // 2), 0, 256)
    s2 = codes((E, H, INTER // 32), 120, 128)

    st = {}
    if XpuFusedMoe is not None:
        p = lambda t, d: torch.nn.Parameter(t.view(d), requires_grad=False)  # noqa: E731
        moe = XpuFusedMoe(
            w13=p(w13, torch.float4_e2m1fn_x2),
            w13_scales=p(s13, torch.float8_e8m0fnu),
            w13_bias=None,
            w2=p(w2, torch.float4_e2m1fn_x2),
            w2_scales=p(s2, torch.float8_e8m0fnu),
            w2_bias=None,
            n_experts_per_token=K,
            activation="silu",
            num_experts=E,
            gemm1_clamp_limit=SWIGLU_LIMIT,
        )
        if hasattr(moe, "prepack_weights"):
            moe.prepack_weights()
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

    if need_shared:
        st["gu"], st["gu_s"] = mxfp8_weight(2 * SHARED_INTER, H, g)
        st["dn"], st["dn_s"] = mxfp8_weight(H, SHARED_INTER, g)
    if need_router:
        st["router"] = (torch.randn(E, H, device=DEV, generator=g) * 0.04).to(
            torch.bfloat16
        )
        st["bias"] = (torch.randn(E, device=DEV, generator=g) * 0.1).to(torch.float32)
    return st


def weight_bytes(mode: str, ids: torch.Tensor) -> int:
    per_expert = 3 * INTER * H // 2 + 3 * INTER * H // 32
    shared = 3 * SHARED_INTER * H * 33 // 32 if mode in ("shared", "full") else 0
    router = E * H * 2 if mode == "full" else 0
    used = ids[(ids >= 0) & (ids < E)]
    return int(used.unique().numel()) * per_expert + shared + router


def call_bytes(mode: str, m: int) -> int:
    ids = torch.arange(min(E, m * K)).view(1, -1)
    return weight_bytes(mode, ids)


def run_vllm_router(st, x, w_buf, ids_buf, src_buf):
    logits = torch.mm(x, st["router"].T, out_dtype=torch.float32)
    torch.ops._moe_C.topk_softplus_sqrt(
        w_buf,
        ids_buf,
        src_buf,
        logits,
        True,
        ROUTED_SCALING_FACTOR,
        st["bias"],
        None,
        None,
        None,
        None,
        0,
    )
    return w_buf, ids_buf


def run_vllm_routed(st, x, ids, w, out):
    xq, xs = quant_mxfp4(x)
    st["moe"].apply(
        output=out,
        hidden_states=xq.view(torch.float4_e2m1fn_x2),
        topk_weights=w,
        topk_ids=ids,
        a1q_scale=xs,
        a2_scale=None,
    )


def run_vllm_shared(st, x, act_buf):
    gu = mxfp8_linear(x, st["gu"], st["gu_s"])
    torch.ops._C.silu_and_mul_with_clamp(act_buf, gu, SWIGLU_LIMIT, 1.0, 0.0)
    return mxfp8_linear(act_buf, st["dn"], st["dn_s"])


def run_vllm_seq(mode, st, x, ids, w, out, bufs):
    if mode == "full":
        w, ids = run_vllm_router(st, x, bufs["w"], bufs["ids"], bufs["src"])
    run_vllm_routed(st, x, ids, w, out)
    if mode in ("shared", "full"):
        out.add_(run_vllm_shared(st, x, bufs["act"]))


def run_vllm_overlapped(mode, st, x, ids, w, out, bufs, aux_stream, ev_in, ev_out):
    main = torch.xpu.current_stream()
    ev_in.record(main)
    with torch.xpu.stream(aux_stream):
        aux_stream.wait_event(ev_in)
        sh_out = run_vllm_shared(st, x, bufs["act"])
        ev_out.record(aux_stream)
    if mode == "full":
        w, ids = run_vllm_router(st, x, bufs["w"], bufs["ids"], bufs["src"])
    run_vllm_routed(st, x, ids, w, out)
    main.wait_event(ev_out)
    out.add_(sh_out)


def check_mega_supported(mode: str, m: int) -> tuple[bool, str]:
    if mode == "routed":
        return deepklox.megamoe_supported(
            E, K, H, INTER, num_tokens=m, swiglu_limit=SWIGLU_LIMIT
        )
    if mode == "shared":
        return deepklox.megamoe_supported(
            E,
            K,
            H,
            INTER,
            num_tokens=m,
            shared="mxfp8",
            shared_intermediate=SHARED_INTER,
            swiglu_limit=SWIGLU_LIMIT,
        )
    return deepklox.megamoe_supported(
        E,
        K,
        H,
        INTER,
        num_tokens=m,
        router=True,
        router_scoring="sqrtsoftplus",
        shared="mxfp8",
        shared_intermediate=SHARED_INTER,
        swiglu_limit=SWIGLU_LIMIT,
    )


def run_mega(mode, st, x, ids, w, out, ws):
    kw = dict(out=out, swiglu_limit=SWIGLU_LIMIT)
    if mode == "full":
        kw.update(
            router_weight=st["router"],
            router_bias=st["bias"],
            routed_scaling_factor=ROUTED_SCALING_FACTOR,
            router_scoring="sqrtsoftplus",
        )
    else:
        kw.update(topk_ids=ids, topk_weights=w)
    if mode in ("shared", "full"):
        kw.update(
            shared_gate_up=st["gu"],
            shared_down=st["dn"],
            shared_gate_up_scale=st["gu_s"],
            shared_down_scale=st["dn_s"],
        )
    deepklox.megamoe_decode(x, st["w13"], st["s13"], st["w2"], st["s2"], ws, **kw)


def graph_time(fn, sets, shape_like, reps: int):
    outs = [torch.empty_like(shape_like) for _ in sets]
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


def _interval_union_us(intervals: list[tuple[int, int]]) -> float:
    """Total union length (us) of device kernel [start, end] intervals (excludes host gaps)."""
    if not intervals:
        return 0.0
    intervals.sort()
    total = 0
    cur_s, cur_e = intervals[0]
    for s, e in intervals[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return float(total)


def eager_time(fn, sets, shape_like, reps: int):
    """Pure GPU kernel execution time (us) in eager mode via torch.profiler.

    Computes the median per-call union of device kernel [start, end] intervals,
    which removes host dispatch bubbles while accurately accounting for
    multi-stream overlap.
    """
    outs = [torch.empty_like(shape_like) for _ in sets]
    settle_device(lambda: fn(sets[0], outs[0]))
    for i in range(max(3, len(sets))):
        fn(sets[i % len(sets)], outs[i % len(sets)])
    torch.xpu.synchronize()

    n_iters = max(reps, len(sets) * 4)
    us_list = []
    for i in range(n_iters):
        idx = i % len(sets)
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.XPU]
        ) as prof:
            fn(sets[idx], outs[idx])
            torch.xpu.synchronize()
        intervals = [
            (e.time_range.start, e.time_range.end)
            for e in prof.events()
            if e.device_type == torch.autograd.DeviceType.XPU and e.device_time > 0
        ]
        us_list.append(_interval_union_us(intervals))
    return statistics.median(us_list), outs[0]


def bench_time(fn, sets, shape_like, reps: int):
    if TIMER == "eager":
        return eager_time(fn, sets, shape_like, reps)
    return graph_time(fn, sets, shape_like, reps)


def tune_router_bias(sets, x: torch.Tensor, target_active: int) -> float:
    """Tune router_bias slope so avg active experts across sets matches target_active."""
    g = torch.Generator(device=DEV).manual_seed(42)
    order = torch.randperm(E, device=DEV, generator=g)
    lo, hi = 0.0, 4.0
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        for st in sets:
            st["bias"][order] = torch.linspace(mid, -mid, E, device=DEV)
        avg = sum(
            ref_router(x, st["router"], st["bias"])[1].unique().numel() for st in sets
        ) / len(sets)
        if avg > target_active:
            lo = mid
        else:
            hi = mid
    return sum(
        ref_router(x, st["router"], st["bias"])[1].unique().numel() for st in sets
    ) / len(sets)


def ref_router(x: torch.Tensor, router: torch.Tensor, bias: torch.Tensor):
    logits = torch.mm(x, router.T, out_dtype=torch.float32)
    scores = torch.sqrt(F.softplus(logits))
    choice = scores + bias.unsqueeze(0)
    ids = torch.topk(choice, K, dim=-1).indices.int()
    w = scores.gather(1, ids.long())
    w = w / w.sum(dim=-1, keepdim=True) * ROUTED_SCALING_FACTOR
    return w, ids


def run_mode(mode: str, ms: list[int], nsets: int, reps: int, breakdown: bool):
    need_shared = mode in ("shared", "full")
    need_router = mode == "full"

    if nsets > 1:
        nsets = max(nsets, math.ceil(4 * L2_BYTES / call_bytes(mode, min(ms))))
    per_set = E * 3 * H * INTER * 0.53
    if per_set > WEIGHT_BYTES_MAX * torch.xpu.get_device_properties().total_memory:
        print(
            f"{mode}: skipped, one weight set ({per_set / 1e9:.1f} GB) exceeds memory"
        )
        return []
    nsets = max(1, min(nsets, int(WEIGHT_BUDGET // per_set)))

    sets = [make_set(s, need_shared, need_router) for s in range(nsets)]
    ws = deepklox.megamoe_workspace(DEV, H, SHARED_INTER if need_shared else 0)
    aux_stream = torch.xpu.Stream() if need_shared else None
    ev_in = torch.xpu.Event() if need_shared else None
    ev_out = torch.xpu.Event() if need_shared else None

    rows = []
    print(
        f"\n=== DSv4.1 TP4 [{mode}] (E={E}, K={K}, H={H}, I={INTER}, Is={SHARED_INTER if need_shared else 0}, sets={nsets}) ==="
    )
    for m in ms:
        x, ids, w = make_inputs(m)
        bufs = dict(
            w=torch.empty(m, K, dtype=torch.float32, device=DEV),
            ids=torch.empty(m, K, dtype=torch.int32, device=DEV),
            src=torch.empty(m, K, dtype=torch.int32, device=DEV),
            act=torch.empty(m, SHARED_INTER, dtype=torch.bfloat16, device=DEV),
        )
        row = dict(mode=mode, m=m, sets=nsets)

        # Tune router bias if --target-active is requested in full mode
        if need_router and TARGET_ACTIVE is not None:
            avg_act = tune_router_bias(sets, x, min(TARGET_ACTIVE, m * K))
            row["avg_active_experts"] = round(avg_act, 2)

        # Effective expert IDs for bandwidth calculation
        eff_ids = (
            ref_router(x, sets[0]["router"], sets[0]["bias"])[1] if need_router else ids
        )
        wbytes = weight_bytes(mode, eff_ids)

        # 1. Unfused vLLM-XPU baseline
        ov_seq = None
        if XpuFusedMoe is not None:
            tv_seq, ov_seq = bench_time(
                lambda st, o: run_vllm_seq(mode, st, x, ids, w, o, bufs), sets, x, reps
            )
            row["vllm_seq_us"] = round(tv_seq, 2)
            row["vllm_seq_gbps"] = round(wbytes / tv_seq / 1e3, 0)

            if need_shared:
                tv_ovl, ov_ovl = bench_time(
                    lambda st, o: run_vllm_overlapped(
                        mode, st, x, ids, w, o, bufs, aux_stream, ev_in, ev_out
                    ),
                    sets,
                    x,
                    reps,
                )
                row["vllm_ovl_us"] = round(tv_ovl, 2)
                row["vllm_ovl_gbps"] = round(wbytes / tv_ovl / 1e3, 0)
                ovl_diff = float(
                    (ov_ovl.double() - ov_seq.double()).norm()
                    / (ov_seq.double().norm() + 1e-12)
                )
                if ovl_diff > 1e-4:
                    print(
                        f"  WARNING: vLLM overlapped vs sequential diff = {ovl_diff:.2e}"
                    )

            if breakdown and mode == "full":
                t_rt, _ = bench_time(
                    lambda st, o: run_vllm_router(
                        st, x, bufs["w"], bufs["ids"], bufs["src"]
                    ),
                    sets,
                    bufs["w"],
                    reps,
                )
                rw, rids = ref_router(x, sets[0]["router"], sets[0]["bias"])
                t_routed, _ = bench_time(
                    lambda st, o: run_vllm_routed(st, x, rids, rw, o), sets, x, reps
                )
                t_sh, _ = bench_time(
                    lambda st, o: o.copy_(run_vllm_shared(st, x, bufs["act"])),
                    sets,
                    x,
                    reps,
                )
                row["vllm_router_us"] = round(t_rt, 2)
                row["vllm_routed_us"] = round(t_routed, 2)
                row["vllm_shared_us"] = round(t_sh, 2)

        # 2. Fused MegaMOE
        ok, reason = check_mega_supported(mode, m)
        row["mega_supported"] = ok
        if ok:
            tm, om = bench_time(
                lambda st, o: run_mega(mode, st, x, ids, w, o, ws), sets, x, reps
            )
            torch.xpu.synchronize()
            sync_clean = not (ws.sync[:SYNC_COUNTERS].any() or ws.sync[TABLE].any())
            row["mega_us"] = round(tm, 2)
            row["mega_gbps"] = round(wbytes / tm / 1e3, 0)
            row["sync_clean"] = sync_clean
            if ov_seq is not None:
                row["speedup_vs_seq"] = round(row["vllm_seq_us"] / tm, 3)
                if "vllm_ovl_us" in row:
                    row["speedup_vs_ovl"] = round(row["vllm_ovl_us"] / tm, 3)
                row["rel_err"] = float(
                    (om.double() - ov_seq.double()).norm()
                    / (ov_seq.double().norm() + 1e-12)
                )
                row["max_abs_err"] = float((om.float() - ov_seq.float()).abs().max())
        else:
            row["mega_skip_reason"] = reason

        # Format output line
        parts = [f"M={m:2d}"]
        if ok:
            parts.append(
                f"MegaMOE {row['mega_us']:7.2f} us ({row['mega_gbps']:5.0f} GB/s)"
            )
        else:
            parts.append(f"MegaMOE N/A ({reason})")
        if "vllm_seq_us" in row:
            parts.append(f"vLLM-seq {row['vllm_seq_us']:7.2f} us")
        if "vllm_ovl_us" in row:
            parts.append(f"vLLM-ovl {row['vllm_ovl_us']:7.2f} us")
        if "speedup_vs_seq" in row:
            sp = f"{row['speedup_vs_seq']:.3f}x seq"
            if "speedup_vs_ovl" in row:
                sp += f" / {row['speedup_vs_ovl']:.3f}x ovl"
            parts.append(f"speedup {sp}")
        if "rel_err" in row:
            parts.append(f"rel {row['rel_err']:.2e}")
        if ok and not row["sync_clean"]:
            parts.append("SYNC NOT RESET")
        print(" | ".join(parts), flush=True)

        if "vllm_router_us" in row:
            print(
                f"     breakdown: router {row['vllm_router_us']:6.2f} us | "
                f"routed {row['vllm_routed_us']:6.2f} us | "
                f"shared {row['vllm_shared_us']:6.2f} us | "
                f"sum {row['vllm_router_us'] + row['vllm_routed_us'] + row['vllm_shared_us']:6.2f} us",
                flush=True,
            )

        rows.append(row)

    del sets
    torch.xpu.empty_cache()
    return rows


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--model",
        choices=("dsv41", "dsv4", "both"),
        default="dsv41",
        help="target TP4 shape: dsv41 (H=5120,E=384,I=576), dsv4 (H=4096,E=256,I=512), or both",
    )
    ap.add_argument(
        "--modes",
        default="routed,shared,full",
        help="comma-separated subset of: routed, shared, full",
    )
    ap.add_argument("--ms", default="1,4,8,16", help="comma-separated token counts")
    ap.add_argument("--nsets", type=int, default=3, help="min weight sets (cold L2)")
    ap.add_argument("--reps", type=int, default=20, help="XPUGraph replay count")
    ap.add_argument(
        "--routing", default="randperm", help="randperm, balanced, or skew:<alpha>"
    )
    ap.add_argument("--min-calls", type=int, default=32, help="calls per graph replay")
    ap.add_argument("--l2-mb", type=float, default=None, help="override device L2 MiB")
    ap.add_argument(
        "--timer",
        choices=("xpugraph", "eager"),
        default="xpugraph",
        help="timing backend: xpugraph (default) or eager (torch.profiler GPU kernel time)",
    )
    ap.add_argument(
        "--target-active",
        type=int,
        default=None,
        help="in full mode, tune router bias so avg active experts matches this count",
    )
    ap.add_argument(
        "--no-breakdown",
        action="store_true",
        help="skip per-component vLLM timing breakdown in full mode",
    )
    ap.add_argument("--save", help="write JSON results to this path")
    ap.add_argument("--tol", type=float, default=1e-2, help="max relative L2 error")
    a = ap.parse_args()

    modes = [m.strip() for m in a.modes.split(",") if m.strip()]
    valid = {"routed", "shared", "full"}
    for m in modes:
        if m not in valid:
            sys.exit(f"unknown mode {m!r}; choose from {sorted(valid)}")

    ms = [int(v) for v in a.ms.split(",")]
    global L2_BYTES, MIN_CALLS, ROUTING, TIMER, TARGET_ACTIVE
    global E, H, INTER, SHARED_INTER
    MIN_CALLS = a.min_calls
    ROUTING = a.routing
    TIMER = a.timer
    TARGET_ACTIVE = a.target_active
    L2_BYTES = int(a.l2_mb * 2**20) if a.l2_mb else get_l2_cache_size()

    print(
        f"device {torch.xpu.get_device_name()} | "
        f"L2 {L2_BYTES / 2**20:.1f} MiB | "
        f"timer {TIMER} | "
        f"vLLM baseline {'on' if XpuFusedMoe is not None else 'off (vllm_xpu_kernels missing)'} | "
        f"routing {ROUTING}"
        + (f" | target_active {TARGET_ACTIVE}" if TARGET_ACTIVE else "")
    )

    model_shapes = {
        "dsv41": (384, 5120, 576, 576),
        "dsv4": (256, 4096, 512, 512),
    }
    models = ["dsv41", "dsv4"] if a.model == "both" else [a.model]
    rows = []
    for model_name in models:
        E, H, INTER, SHARED_INTER = model_shapes[model_name]
        for mode in modes:
            mode_rows = run_mode(
                mode, ms, a.nsets, a.reps, breakdown=not a.no_breakdown
            )
            for r in mode_rows:
                r["model"] = model_name
            rows += mode_rows

    if a.save:
        with open(a.save, "w") as f:
            json.dump(rows, f, indent=2)
        print(f"\nsaved {len(rows)} rows to {a.save}")

    bad = [
        r
        for r in rows
        if r.get("mega_supported")
        and (not r.get("sync_clean", True) or r.get("rel_err", 0.0) > a.tol)
    ]
    if bad:
        for r in bad:
            print(f"FAIL {r['mode']} M={r['m']}: {r}")
        sys.exit(1)


if __name__ == "__main__":
    main()
