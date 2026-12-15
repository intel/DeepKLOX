#!/usr/bin/env python
# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""
Causal depthwise conv1d + SiLU on the standalone ops (deepklox.causal_conv1d_varlen /
causal_conv1d_varlen_update). Weights are prepared once, untimed, with
causal_conv1d_prepare_weight.

Phases (--phase):
    prefill   x BF16 [T, D] (default 32768 x 5120), W = 4, no bias, SiLU. cc1d: no state;
              cc1d_state: a 1-slot pool written back; torch_ref: F.conv1d (in T chunks).
    decode    one token for each of B sequences (default num_seqs * spec_tokens = 40);
              state [B + 1, W - 1, D] in vLLM SD layout, --state-dtype fp32 (default) or bf16.
              --state-len and --num-accepted are accepted for CLI compatibility and ignored.
    kda       GLM-5.3-Flash linear attention: hidden 4096, 64 heads x 128, W = 4.
              --kda-proj fused: one qkv_proj GEMM, the conv reads strided q|k|v slices;
              --kda-proj split: three GEMMs into separate buffers. --tp splits the heads.
    gdn       Qwen3.8-Flash-Next GDN: hidden 2560, D from --D (5120 = 8 k / 24 v heads).
              --gdn-proj qkvz: merged in_proj_qkvz, the conv reads the first D columns;
              --gdn-proj qkv: in_proj_qkv only.
    both      prefill and decode.
Sweeps: --Ts runs prefill over several T, --batches decode over several B.

Timing: benchmarks.utils.bench_gpu_time (--timer event: an event pair around one eager call;
profiler: the device span of the conv kernels, --kernel-name, no event or launch overhead).
Both report median / p20 / p80 after a cold-L2 sweep before each call (--l2-flush; see
docs/benchmarking.md). With --l2-flush clean the wb column is what a call left dirty in L2 (the
median over untimed calls after the timed ones); "-" with the dirty sweep.
For kda and gdn the conv is also reported inside its chain ("cc1d after gemm"): the producer GEMM
and the conv are timed as one call, the GEMM alone as another, and the difference is the conv as it
runs in a model, with the GEMM's output partly in L2 and dirty. That row measures the pair, not a
cache option.

Usage:
    python benchmarks/benchmark_conv1d_silu_cc1d.py --phase prefill --Ts 2048 32768 --timer profiler
    python benchmarks/benchmark_conv1d_silu_cc1d.py --phase decode --batches 1 40 128
    python benchmarks/benchmark_conv1d_silu_cc1d.py --phase gdn
"""

import argparse

import torch
import torch.nn.functional as F

try:
    from benchmarks.regression import reporter
    from benchmarks.utils import (
        add_bench_args,
        bench_gpu_time,
        bench_kwargs,
        bench_mode_line,
        quantiles,
        writeback_calls,
        writeback_cell,
        writeback_median,
    )
except ModuleNotFoundError:
    from regression import reporter
    from utils import (
        add_bench_args,
        bench_gpu_time,
        bench_kwargs,
        bench_mode_line,
        quantiles,
        writeback_calls,
        writeback_cell,
        writeback_median,
    )
import deepklox
from deepklox import causal_conv1d_prepare_weight, causal_conv1d_varlen, causal_conv1d_varlen_update

DEVICE = 'xpu'
DTYPES = {'fp32': torch.float32, 'bf16': torch.bfloat16}
PREFILL_PROVIDERS = ['cc1d', 'cc1d_state', 'torch_ref']
PHASE_DEFAULTS = {
    'prefill': {'weight_dtype': 'fp32', 'warmup': 25, 'iters': 100},
    'decode': {'weight_dtype': 'bf16', 'warmup': 50, 'iters': 200},
}
REF_CHUNK = 4096


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--phase', choices=['prefill', 'decode', 'both', 'kda', 'gdn'], default='both',
                   help="'both' = prefill + decode; 'kda' and 'gdn' run only when selected")

    g = p.add_argument_group('common')
    g.add_argument('--D', type=int, default=5120, help='channels (conv_dim)')
    g.add_argument('--W', type=int, default=4, help='kernel width')
    g.add_argument('--weight-dtype', choices=list(DTYPES), default=None,
                   help='default: fp32 for prefill, bf16 for decode (rounded to BF16)')
    add_bench_args(g, warmup=None, iters=None)
    g.add_argument(
        "--kernel-name", default="CausalConv1d",
                   help="--timer profiler: time only kernels whose name contains this"
    )
    g.add_argument('--no-check', action='store_true', help='skip correctness check')
    g.add_argument('--seed', type=int, default=0)

    g = p.add_argument_group('XPU')
    g.add_argument('--show-kernels', action='store_true', help='print the device kernels each provider launches')

    g = p.add_argument_group('prefill')
    g.add_argument('--T', type=int, default=32768, help='sequence length (tokens)')
    g.add_argument('--Ts', type=int, nargs='+', default=None, help='prefill T sweep (overrides --T)')
    g.add_argument('--prefill-providers', nargs='+', default=PREFILL_PROVIDERS, choices=PREFILL_PROVIDERS)

    g = p.add_argument_group('decode')
    g.add_argument('--num-seqs', type=int, default=10, help='decode sequences (N)')
    g.add_argument('--spec-tokens', type=int, default=4, help='decode batch = num_seqs * spec_tokens single-token sequences')
    g.add_argument('--state-len', type=int, default=6, help='ignored (state width is W - 1)')
    g.add_argument('--state-dtype', choices=list(DTYPES), default='fp32', help='conv-state pool element type')
    g.add_argument('--batches', type=int, nargs='+', default=None,
                   help='decode batch sweep (overrides num_seqs * spec_tokens)')
    g.add_argument('--num-accepted', default='all', help='ignored (no MTP rollback)')

    g = p.add_argument_group('kda (uses --T, --W, --warmup/--iters prefill defaults)')
    g.add_argument('--kda-hidden', type=int, default=4096, help='model hidden size')
    g.add_argument('--kda-heads', type=int, default=64)
    g.add_argument('--kda-head-dim', type=int, default=128)
    g.add_argument('--tp', type=int, default=1, help='tensor-parallel degree (heads per rank = heads / tp)')
    g.add_argument('--kda-proj', choices=['fused', 'split'], default='fused')

    g = p.add_argument_group('gdn (uses --D, --T, --W, --warmup/--iters prefill defaults)')
    g.add_argument('--gdn-hidden', type=int, default=2560, help='model hidden size')
    g.add_argument('--gdn-head-dim', type=int, default=128)
    g.add_argument('--gdn-proj', choices=['qkvz', 'qkv'], default='qkvz')
    return p.parse_args()


def phase_opt(args, phase, name):
    v = getattr(args, name)
    return PHASE_DEFAULTS[phase][name] if v is None else v


def list_kernels(fn):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.XPU]) as prof:
        fn()
        torch.xpu.synchronize()
    names = {e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.XPU}
    return sorted(n[:90] for n in names)


def show_kernels(args, fns):
    if not args.show_kernels:
        return
    for name, fn in fns.items():
        print(f'[kernels] {name}')
        for k in list_kernels(fn):
            print(f'          {k}')
    print()


def bench(args, fn, warmup, iters, **overrides):
    """Selected-backend timing: median / p20 / p80 in ms through bench_gpu_time."""
    ms = bench_gpu_time(
        fn,
        **bench_kwargs(
            args,
            dry_run_iters=warmup or None,
            repeat_iters=iters or None,
            **overrides
        ),
    )
    return list(quantiles(ms))


def kernel_calls(args, fn, iters, name='CausalConv1d', warmup=5):
    """Per-call device span (ms) of the kernels whose name contains `name` (bench_gpu_time,
    profiler timer, cold L2 before each call). Excludes event and launch overhead."""
    return bench_gpu_time(fn,
        **bench_kwargs(
            args,
            dry_run_iters=warmup or None,
            repeat_iters=iters or None,
            enable_profiler=True,
            use_xpu_graph=False,
            kernel_names=[name]
        )
    )


def writeback_ms(args, fn, iters):
    """Median write-back per call (ms) of `fn`, or None unless --l2-flush clean."""
    wb = writeback_median(writeback_calls(fn, args, iters=iters))
    return None if wb is None else wb / 1e3


def kernel_time(args, fn, iters, name='CausalConv1d'):
    """Median per-call kernel device time (ms); see kernel_calls()."""
    t = sorted(kernel_calls(args, fn, iters, name))
    return t[len(t) // 2] if t else float('nan')


def record(case, med_ms, metric, bytes_moved, status='OK'):
    """Hand one finished case to the regression harness (no-op outside it)."""
    reporter.record(case, med_ms * 1e3, metric=metric, status=status,
                    bw_gbs=bytes_moved / (med_ms * 1e-3) / 1e9)


def timed(args, fn, warmup, iters):
    """(median, p20, p80, write-back median or None) in ms with the selected --timer."""
    if args.timer == 'profiler':
        med, p20, p80 = (
            v / 1e3
            for v in quantiles(
                v * 1e3
                for v in kernel_calls(args, fn, iters, args.kernel_name, warmup=warmup))
        )
    else:
        med, p20, p80 = bench(args, fn, warmup, iters)
    return med, p20, p80, writeback_ms(args, fn, iters)


# ============================================================================
# Prefill
# ============================================================================

def prefill_reference(x, w, chunk=None):
    """FP32 reference. x: [T, D] bf16, w: [D, W] -> [T, D] bf16. chunk: T tile (W-1 halo)."""
    D, W = w.shape
    T = x.size(0)
    chunk = chunk or T
    wf = w.float().unsqueeze(1)
    y = torch.empty_like(x)
    for t0 in range(0, T, chunk):
        t1 = min(t0 + chunk, T)
        h0 = max(t0 - (W - 1), 0)
        xt = x[h0:t1].float().t().unsqueeze(0)  # [1, D, halo + rows]
        yt = F.conv1d(F.pad(xt, (W - 1 - (t0 - h0), 0)), wf, groups=D)
        y[t0:t1] = F.silu(yt).squeeze(0).t().to(torch.bfloat16)
    return y


def run_prefill(args):
    torch.manual_seed(args.seed)
    T, D, W = args.T, args.D, args.W
    wdt_name = phase_opt(args, 'prefill', 'weight_dtype')
    warmup, iters = phase_opt(args, 'prefill', 'warmup'), phase_opt(args, 'prefill', 'iters')
    providers = args.prefill_providers

    x = torch.randn(T, D, device=DEVICE, dtype=torch.bfloat16)
    w_gen = (torch.randn(D, W, device=DEVICE) / W).to(DTYPES[wdt_name])
    w = w_gen.to(torch.bfloat16).contiguous()  # the values the kernel uses
    w_tap = causal_conv1d_prepare_weight(w_gen.contiguous())
    qsl = torch.tensor([0, T], dtype=torch.int32, device=DEVICE)

    bytes_moved = 2 * T * D * x.element_size() + w_gen.numel() * w_gen.element_size()

    print('=' * 30 + ' Prefill ' + '=' * 30)
    print(f'Scenario : x=BF16[{T},{D}]  w={wdt_name.upper()}[{D},{W}] (used as BF16)  bias=None  '
          f'state=None  act=SiLU  out=BF16')
    print(f'Min HBM traffic: {bytes_moved / 1e9:.3f} GB\n')

    y = torch.empty_like(x)
    fns = {}
    if 'cc1d' in providers:
        fns['cc1d'] = lambda: causal_conv1d_varlen(x, w_tap, qsl, activation='silu', out=y)
    if 'cc1d_state' in providers:
        pool = torch.zeros(1, W - 1, D, device=DEVICE, dtype=torch.bfloat16)
        fns['cc1d_state'] = lambda: causal_conv1d_varlen(
            x, w_tap, qsl, conv_states=pool, activation='silu', out=y)
    if 'torch_ref' in providers:
        fns['torch_ref'] = lambda: prefill_reference(x, w, REF_CHUNK)

    if not fns:
        print('No provider available.')
        return

    failed = set()
    if not args.no_check:
        y_ref = prefill_reference(x, w, REF_CHUNK).float()
        for name, fn in fns.items():
            got = fn()
            assert got.shape == (T, D) and got.dtype == torch.bfloat16, f'{name}: got {got.shape} {got.dtype}'
            err = (got.float() - y_ref).abs()
            rel = err.max().item() / y_ref.abs().max().clamp_min(1e-6).item()
            ok = torch.allclose(got.float(), y_ref, atol=2e-2, rtol=2e-2)
            print(f'[check] {name:<11} max_abs_err={err.max().item():.3e}  max_rel_err={rel:.3e}  '
                  f'{"PASS" if ok else "FAIL"}')
            if not ok:
                failed.add(name)
        if 'cc1d_state' in fns:
            serr = (pool[0].float() - x[T - (W - 1):].float()).abs().max().item()
            print(f'[check] cc1d_state  state max_abs_err={serr:.3e}  {"PASS" if serr == 0 else "FAIL"}')
            if serr != 0:
                failed.add('cc1d_state')
        del y_ref
        print()

    show_kernels(args, fns)

    side = args.timer == 'event'
    metric = 'device' if args.timer == 'profiler' else 'e2e'
    print(f'timer    : {args.timer}' + (' (kernel device time)' if args.timer == 'profiler' else ' (device events)'))
    print(f'{"provider":<12}{"median(ms)":>12}{"p20(ms)":>10}{"p80(ms)":>10}{"wb(ms)":>9}{"eff BW(GB/s)":>15}'
          + (f'{"kernel(ms)":>12}{"kernel BW":>11}' if side else ''))
    for name, fn in fns.items():
        if args.timer == 'profiler' and name == 'torch_ref':
            continue
        try:
            med, p20, p80, wb = timed(args, fn, warmup, iters)
            kt = (
                kernel_time(args, fn, iters, args.kernel_name) if side and name != 'torch_ref' else None
            )
        except Exception as e:  # noqa: BLE001
            print(f'{name:<12} failed: {e}')
            if isinstance(e, torch.OutOfMemoryError):
                reporter.record(f'prefill/{name}/T{T}_D{D}_W{W}_w{wdt_name}', None,
                                metric=metric, status='OOM')
            continue
        record(f'prefill/{name}/T{T}_D{D}_W{W}_w{wdt_name}', med, metric, bytes_moved,
               'CHECK_FAIL' if name in failed else 'OK')
        bw = bytes_moved / (med * 1e-3) / 1e9
        extra = f'{kt:>12.4f}{bytes_moved / (kt * 1e-3) / 1e9:>11.1f}' if kt else ''
        print(f'{name:<12}{med:>12.4f}{p20:>10.4f}{p80:>10.4f}{writeback_cell(wb, ">9.4f")}{bw:>15.1f}{extra}')
    print(f"\nNote: {bench_mode_line(args)}; eff BW = minimal traffic / median.\n")


# ============================================================================
# Decode (plain single-token step)
# ============================================================================

def decode_reference(x, state, idx, w):
    """FP32 reference of one plain decode step.  Updates state[idx] in place, returns y [B, D] bf16.

    x: [B, D]; state: [cache, W-1, D]; idx: [B]; w: [D, W].
    y = silu(sum(cat(state, x) * w));  new state = cat(state[:, 1:], x)
    """
    st = state[idx.long()].float()                                  # [B, W-1, D]
    full = torch.cat([st, x.float().unsqueeze(1)], dim=1)           # [B, W, D]
    y = F.silu((full * w.float().t().unsqueeze(0)).sum(1)).to(x.dtype)
    state[idx.long()] = full[:, 1:].to(state.dtype)
    return y


def run_decode(args, B=None):
    torch.manual_seed(args.seed)
    D, W = args.D, args.W
    B = B or args.num_seqs * args.spec_tokens  # every token is an independent single-token sequence
    taps, cache = W - 1, B + 1                 # slot 0 is vLLM's null block
    sdt = DTYPES[args.state_dtype]
    wdt_name = phase_opt(args, 'decode', 'weight_dtype')
    warmup, iters = phase_opt(args, 'decode', 'warmup'), phase_opt(args, 'decode', 'iters')

    ignored = [f'--{n.replace("_", "-")}={getattr(args, n)}'
               for n, d in (('state_len', 6), ('num_accepted', 'all'))
               if getattr(args, n) != d]
    x = torch.randn(B, D, device=DEVICE, dtype=torch.bfloat16)
    w_gen = (torch.randn(D, W, device=DEVICE) / W).to(DTYPES[wdt_name])
    w = w_gen.to(torch.bfloat16).contiguous()
    w_tap = causal_conv1d_prepare_weight(w_gen.contiguous())
    # SD layout; bf16-representable values, as a pool written from bf16 inputs holds.
    state0 = torch.randn(cache, taps, D, device=DEVICE).to(torch.bfloat16).to(sdt)
    idx = torch.arange(1, B + 1, dtype=torch.int32, device=DEVICE)

    bytes_moved = 2 * B * D * 2 + D * W * 2 + 2 * B * D * taps * state0.element_size()

    print('=' * 30 + ' Decode (cc1d_update) ' + '=' * 30)
    print(f'Scenario : x=BF16[{B},{D}] ({B} single-token sequences)  '
          f'w={wdt_name.upper()}[{D},{W}] (used as BF16)  '
          f'conv_state={args.state_dtype.upper()}[{cache},{taps},{D}]  act=SiLU  out=BF16')
    print('Note     : --state-len / --num-accepted are ignored (state width W-1, no MTP)'
          f'{"; given: " + ", ".join(ignored) if ignored else ""}')
    print(f'Nominal HBM traffic (x + y + w + state r/w): {bytes_moved / 1e6:.3f} MB\n')

    st = state0.clone()
    y_out = torch.empty_like(x)

    def f_update():
        return causal_conv1d_varlen_update(x, st, w_tap, conv_state_indices=idx, activation='silu', out=y_out)
    fns = {'cc1d_update': f_update}

    check_ok = True
    if not args.no_check:
        ref_state = state0.clone()
        y_ref = decode_reference(x, ref_state, idx, w).float()
        st.copy_(state0)
        y = f_update()
        torch.xpu.synchronize()
        assert y.shape == (B, D) and y.dtype == torch.bfloat16, f'cc1d_update: {y.shape} {y.dtype}'
        err = (y.float() - y_ref).abs().max().item()
        serr = (st.float() - ref_state.float()).abs().max().item()
        ok = torch.allclose(y.float(), y_ref, atol=2e-2, rtol=2e-2) and serr == 0
        check_ok = bool(ok)
        print(f'[check] cc1d_update vs torch_ref  y max_abs_err={err:.3e}  state max_abs_err={serr:.3e}  '
              f'{"PASS" if ok else "FAIL"}\n')

    show_kernels(args, fns)

    side = args.timer == 'event'
    metric = 'device' if args.timer == 'profiler' else 'e2e'
    case = f'decode/cc1d_update/B{B}_D{D}_W{W}_w{wdt_name}_s{args.state_dtype}'
    print(f'timer    : {args.timer}' + (' (kernel device time)' if args.timer == 'profiler' else ' (device events)'))
    print(f'{"provider":<12}{"median(us)":>12}{"p20(us)":>10}{"p80(us)":>10}{"wb(us)":>9}{"BW(GB/s)":>12}'
          + (f'{"kernel(us)":>12}{"kernel BW":>11}' if side else ''))
    for name, fn in fns.items():
        try:
            med, p20, p80, wb = timed(args, fn, warmup, iters)
            med, p20, p80 = med * 1e3, p20 * 1e3, p80 * 1e3
            wb = None if wb is None else wb * 1e3
            kt = kernel_time(args, fn, iters, args.kernel_name) * 1e3 if side else None
        except Exception as e:  # noqa: BLE001
            print(f'{name:<12} failed: {e}')
            if isinstance(e, torch.OutOfMemoryError):
                reporter.record(case, None, metric=metric, status='OOM')
            continue
        record(case, med / 1e3, metric, bytes_moved, 'OK' if check_ok else 'CHECK_FAIL')
        bw = bytes_moved / (med * 1e-6) / 1e9
        extra = f'{kt:>12.2f}{bytes_moved / (kt * 1e-6) / 1e9:>11.1f}' if kt else ''
        print(f'{name:<12}{med:>12.2f}{p20:>10.2f}{p80:>10.2f}{writeback_cell(wb, ">9.2f")}{bw:>12.1f}{extra}')
    print(f"\nNote: {bench_mode_line(args)}; BW = traffic / median.\n")


# ============================================================================
# KDA: projection GEMM -> conv1d + SiLU (GLM-5.3-Flash linear attention)
# ============================================================================

def run_kda(args):
    torch.manual_seed(args.seed)
    T, W = args.T, args.W
    if args.kda_heads % args.tp:
        raise SystemExit(f'--kda-heads {args.kda_heads} is not divisible by --tp {args.tp}')
    H, C = args.kda_hidden, args.kda_heads // args.tp * args.kda_head_dim  # C: channels of q, k and v
    D = 3 * C

    h = (torch.randn(T, H, device=DEVICE) * 0.5).to(torch.bfloat16)
    w_proj = (torch.randn(D, H, device=DEVICE) / H ** 0.5).to(torch.bfloat16)  # [q; k; v] rows
    if args.kda_proj == 'fused':
        qkv = torch.empty(T, D, device=DEVICE, dtype=torch.bfloat16)
        segs = list(qkv.split(C, dim=1))  # row-strided views, merged into one segment by the op

        def gemm():
            torch.matmul(h, w_proj.t(), out=qkv)
    else:
        w_q, w_k, w_v = (t.t() for t in w_proj.split(C, dim=0))
        segs = [torch.empty(T, C, device=DEVICE, dtype=torch.bfloat16) for _ in range(3)]

        def gemm():
            for wt, o in zip((w_q, w_k, w_v), segs):
                torch.matmul(h, wt, out=o)
    w_conv = [(torch.randn(C, W, device=DEVICE) / W) for _ in range(3)]  # q/k/v_conv1d, fp32
    print('=' * 30 + ' KDA: projection GEMM -> conv1d + SiLU ' + '=' * 30)
    print(f'Model    : GLM-5.3-Flash linear attention, hidden {H}, {args.kda_heads} heads x {args.kda_head_dim}, '
          f'TP={args.tp} -> q/k/v {C} channels each, conv width {W}')
    print(f'GEMM     : {args.kda_proj}: [{T},{H}] x [{H},{D if args.kda_proj == "fused" else C}]'
          f'{"" if args.kda_proj == "fused" else " x3"}  BF16')
    print(f'Conv     : x=BF16 3 x [{T},{C}]  w=BF16 tap-major [{W},{D}]  bias=None  state=None  act=SiLU')
    run_producer_conv(args, gemm, segs, w_conv, 2 * T * H * D, 'kda',
                      f'T{T}_hid{H}_C{C}_{args.kda_proj}_W{W}')


def run_gdn(args):
    torch.manual_seed(args.seed)
    T, D, W, hd = args.T, args.D, args.W, args.gdn_head_dim
    per = 5 * hd  # 2 k-sized heads (q, k) + 3 v heads per k head
    if D % per:
        raise SystemExit(f'--D {D} is not 2*nk*{hd} + 3*nk*{hd}')
    nk = D // per
    nv, H = 3 * nk, args.gdn_hidden
    Z = nv * hd
    N = D + Z if args.gdn_proj == 'qkvz' else D

    h = (torch.randn(T, H, device=DEVICE) * 0.5).to(torch.bfloat16)
    w_proj = (torch.randn(N, H, device=DEVICE) / H ** 0.5).to(torch.bfloat16)
    proj = torch.empty(T, N, device=DEVICE, dtype=torch.bfloat16)
    segs = [proj[:, :D]]  # q|k|v; with qkvz the rows are strided by D + z

    def gemm():
        torch.matmul(h, w_proj.t(), out=proj)

    w_conv = [torch.randn(D, W, device=DEVICE) / W]
    print('=' * 30 + ' GDN: projection GEMM -> conv1d + SiLU ' + '=' * 30)
    print(f'Model    : Qwen3.8-Flash-Next GDN, hidden {H}, {nk} k heads / {nv} v heads x {hd} per rank '
          f'-> conv_dim {D}, z {Z}, conv width {W}')
    print(f'GEMM     : {"in_proj_qkvz" if args.gdn_proj == "qkvz" else "in_proj_qkv"}: [{T},{H}] x [{H},{N}]  BF16')
    print(f'Conv     : x=BF16 [{T},{D}] row pitch {N}  w=BF16 tap-major [{W},{D}]  bias=None  state=None  act=SiLU')
    run_producer_conv(args, gemm, segs, w_conv, 2 * T * H * N, 'gdn',
                      f'T{T}_hid{H}_D{D}_N{N}_{args.gdn_proj}_W{W}')


def run_producer_conv(args, gemm, segs, w_conv, gemm_flop, phase, shape):
    """Time cc1d over segs (written by gemm) alone and right after gemm; conv time only."""
    T, W = args.T, args.W
    D = sum(t.size(1) for t in segs)
    warmup, iters = phase_opt(args, 'prefill', 'warmup'), phase_opt(args, 'prefill', 'iters')
    w_tap = causal_conv1d_prepare_weight(w_conv)
    qsl = torch.tensor([0, T], dtype=torch.int32, device=DEVICE)
    single = len(segs) == 1

    def conv():
        return causal_conv1d_varlen(segs[0] if single else segs, w_tap, qsl, activation='silu')

    bytes_moved = 2 * T * D * 2 + D * W * 2
    print(f'Min conv HBM traffic: {bytes_moved / 1e9:.3f} GB\n')

    gemm()
    torch.xpu.synchronize()
    check_ok = True
    if not args.no_check:
        x = torch.cat(segs, dim=1)
        chunk = max(256, REF_CHUNK * 5120 // D)  # keep F.conv1d inside the int SYCL id range
        y_ref = prefill_reference(x, torch.cat(w_conv, 0).to(torch.bfloat16), chunk).float()
        y = (conv() if single else torch.cat(conv(), dim=1)).float()
        err = (y - y_ref).abs()
        rel = err.max().item() / y_ref.abs().max().clamp_min(1e-6).item()
        ok = torch.allclose(y, y_ref, atol=2e-2, rtol=2e-2)
        check_ok = bool(ok)
        print(f'[check] cc1d        max_abs_err={err.max().item():.3e}  max_rel_err={rel:.3e}  '
              f'{"PASS" if ok else "FAIL"}\n')
        del x, y, y_ref, err

    show_kernels(args, {'gemm': gemm, 'cc1d': conv})

    print(f'{"op":<22}{"median(ms)":>12}{"p20(ms)":>10}{"p80(ms)":>10}{"wb(ms)":>9}{"eff BW(GB/s)":>15}')

    # cc1d: the conv alone, cold. cc1d after gemm: the conv inside its chain, as the difference
    # between the (gemm, conv) pair and the gemm alone, each timed cold; the conv then starts with
    # the GEMM's output partly in L2 and dirty, as in a model. A measurement of the pair, not a
    # cache option. Its wb is what the pair leaves dirty.
    def pair():
        gemm()
        conv()

    g_med = None
    for label, fn in (('cc1d', conv), ("gemm alone", gemm), ('cc1d after gemm', pair)):
        try:
            med, p20, p80 = bench(args, fn, warmup, iters)
        except Exception as e:  # noqa: BLE001
            print(f'{label:<22} failed: {e}')
            if isinstance(e, torch.OutOfMemoryError):
                reporter.record(f'{phase}/{label.replace(" ", "_")}/{shape}', None,
                                metric='e2e', status='OOM')
            continue
        if label == "gemm alone":
            g_med = med
            print(
                f"{label:<22}{med:>12.4f}{p20:>10.4f}{p80:>10.4f}{'-':>9}"
                f"{'':>15}  {gemm_flop / (med * 1e-3) / 1e12:.1f} TFLOP/s"
            )
            continue
        if label == "cc1d after gemm":
            if g_med is None:
                continue
            med, p20, p80 = med - g_med, float("nan"), float("nan")
        wb = writeback_ms(args, fn, iters)
        record(f'{phase}/{label.replace(" ", "_")}/{shape}', med, 'e2e', bytes_moved,
               'OK' if check_ok else 'CHECK_FAIL')
        bw = bytes_moved / (med * 1e-3) / 1e9
        print(f'{label:<22}{med:>12.4f}{p20:>10.4f}{p80:>10.4f}{writeback_cell(wb, ">9.4f")}{bw:>15.1f}')
    print(
        "\nNote: conv time only; cc1d cold, cc1d after gemm = (gemm, conv) pair minus gemm alone.\n"
    )


def main():
    args = parse_args()
    assert torch.xpu.is_available(), 'Intel XPU required'
    print(f'XPU      : {torch.xpu.get_device_name()}')
    print(f'torch    : {torch.__version__}')
    print(f'deepklox : {getattr(deepklox, "__version__", "unknown")}\n')
    if args.phase in ('prefill', 'both'):
        for T in args.Ts or [args.T]:
            args.T = T
            run_prefill(args)
    if args.phase in ('decode', 'both'):
        for B in args.batches or [None]:
            run_decode(args, B)
    if args.phase == 'kda':
        run_kda(args)
    if args.phase == 'gdn':
        run_gdn(args)


if __name__ == '__main__':
    main()
