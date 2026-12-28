# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""GDN model benchmark: the GDN layer (causal conv1d front-end, then the gated
delta rule) over the model's layers, back to back, each layer with its own
buffers as in a real model, so nothing stays cache resident from one layer to
the next. One row per case: time per model pass and per layer.

  phase       op     call, per layer
  prefill     layer  chunk_gated_delta_rule_with_conv (--prefill-op fused), or
                     causal_conv1d_fn (q/k/v split), then chunk_gated_delta_rule
              conv   causal_conv1d_fn (q/k/v split)
              gdn    chunk_gated_delta_rule
  decode      layer  conv, then gdn
              conv   causal_conv1d_update (plain [B, dim] + q/k/v copies, or
                     --decode-conv split)
              gdn    gated_delta_rule_decode
  decode_mtp  layer  conv, then gdn
              conv   causal_conv1d_update, speculative (B sequences x T tokens,
                     plain + q/k/v copies)
              gdn    gated_delta_rule_mtp

  any phase  stream per layer: in_proj GEMM, conv, GDN (decode, verify or chunk
                     prefill), gated RMSNorm, out_proj GEMM; each layer's state
                     in a pool of --pool-mult x B slots (--ops stream; decode
                     uses the varlen update, prefill fresh sequences)

"gdn" runs on q/k/v the conv made beforehand. Gating is fused into the GDN
kernels (raw a/b in). The q/k L2 norm runs in the GDN kernel (--l2norm gdn) or
in the conv (--l2norm conv; both: each). The fused prefill op takes only the L2
norm in GDN, so the "l2norm conv" rows run the two split ops (layer_op says
which ran); the fused op runs the conv inside the chunk kernels where its size
rule allows, else as its own kernel. MTP runs the L2 norm in GDN. The conv state
is vLLM's [pool, taps, dim] storage. The decode and MTP GDN state is a pool
addressed by slot, as in vLLM: decode reads and writes each sequence's slot;
MTP (the speculative verify) reads the accepted token's slot, writes each
token's state to a slot of its own and commits no final state.

conv_backend says which conv kernel ran: on Xe3p the sycl-tla conv front-end,
except an MTP call its MTP kernel declines, which takes the native kernel.

Shapes: a named set of benchmarks/gdn_shapes.py (--shape-set, default tp4: one
card at TP4), every list overridable; --layers model layers (default 36).

Timing: one pass over the layers is one timed call, through
``benchmarks.utils.bench_gpu_time`` (``--timer profiler`` by default: the device
span of every kernel of every layer), median / p20 / p80 of --iters passes, each
after a cold-L2 sweep (``--l2-flush``; the first layer's data cold): median_us
per model pass, per_layer_us = median_us / layers; the kernels column is the
per-layer attribution of one profiled pass. Opt-in --e2e adds the host-clock
round trip (e2e_us) and issue time (host_us) of --e2e-iters passes, measured for
every case before the first profile. Inside a pass each layer pays for what the
layer before it left dirty. With ``--l2-flush clean``, writeback_us is what the
pass leaves dirty at its end (the last layers' lines, which the kernels after GDN
pay in a model): the median over untimed passes after the timed ones
(``benchmarks.utils.writeback_calls``); empty with the dirty sweep.

No reference checks here: benchmark_op_gdn.py checks each op. A row whose
estimated footprint (all its layers; a "gdn" row also the q/k/v of every layer)
exceeds --mem-fraction of device memory is SKIP_MEM.

Usage:
  python benchmarks/benchmark_model_gdn.py
  python benchmarks/benchmark_model_gdn.py --shape-set tp2 --csv tp2.csv
  python benchmarks/benchmark_model_gdn.py --shape-set fused --scenario decode --num-v-heads 32
  python benchmarks/benchmark_model_gdn.py --scenario prefill --prefill-seq-lens 4096,8192
  python benchmarks/benchmark_model_gdn.py --prefill-op split --l2norm both
"""

from __future__ import annotations

import argparse
import csv
import importlib
import os
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    # Appended, not prepended: an installed deepklox stays ahead of the source
    # tree's (no _C in a wheel install); "benchmarks." still resolves.
    sys.path.append(str(Path(__file__).resolve().parents[1]))

import torch

try:
    from benchmarks.gdn_bench_common import (
        SMALL_TENSOR_BYTES,
        XE3P_CONV_KERNELS,
        Shape,
        blocks,
        conv_backend,
        device_memory,
        e2e_calls,
        int_list,
        is_oom,
        profile_kernels,
        quantiles,
        str_list,
        xe3p_prefill_workspace_bytes,
    )
    from benchmarks.gdn_shapes import SHAPE_SETS
    from benchmarks.utils import (
        add_bench_args,
        bench_gpu_time,
        bench_kwargs,
        bench_mode_line,
        get_l2_flush_size,
        l2_state,
        writeback_bytes,
        writeback_calls,
        writeback_cell,
        writeback_median,
    )
except ModuleNotFoundError:
    from gdn_bench_common import (
        SMALL_TENSOR_BYTES,
        XE3P_CONV_KERNELS,
        Shape,
        blocks,
        conv_backend,
        device_memory,
        e2e_calls,
        int_list,
        is_oom,
        profile_kernels,
        quantiles,
        str_list,
        xe3p_prefill_workspace_bytes,
    )
    from gdn_shapes import SHAPE_SETS
    from utils import (
        add_bench_args,
        bench_gpu_time,
        bench_kwargs,
        bench_mode_line,
        get_l2_flush_size,
        l2_state,
        writeback_bytes,
        writeback_calls,
        writeback_cell,
        writeback_median,
    )
import deepklox
from deepklox import causal_conv1d_varlen, causal_conv1d_varlen_update
from deepklox.gdn_interface import (
    _prefill_backend,
    causal_conv1d_fn,
    causal_conv1d_update,
    chunk_gated_delta_rule,
    chunk_gated_delta_rule_with_conv,
    gated_delta_rule_decode,
    gated_delta_rule_mtp,
    gated_delta_rule_prepare_verify_tensor,
    gated_delta_rule_verify_state_size,
    gated_delta_rule_verify,
    prepack_causal_conv1d_weight,
)

# The serving stack's gated RMSNorm kernel; without it the stream has no norm.
RMSNormGated = None
NORM_SOURCE = "none"
for _module in (
    "vllm.third_party.flash_linear_attention.ops.layernorm_guard",
    "vllm.model_executor.layers.fla.ops.layernorm_guard",
):
    try:
        RMSNormGated = importlib.import_module(_module).RMSNormGated
    except ImportError:
        continue
    NORM_SOURCE = _module
    break


def gated_norm(width, dtype, device):
    """The serving stack's gated RMSNorm over rows of width, or None without it."""
    if RMSNormGated is None:
        return None
    return RMSNormGated(
        width,
        eps=1e-6,
        norm_before_gate=True,
        device=device,
        dtype=dtype,
        activation="silu",
    )


def norm_bytes(n, s, e):
    """The gated RMSNorm's output and fp32 rstd for n tokens, when it runs."""
    if RMSNormGated is None:
        return 0
    return blocks(n * s.HV * s.V * e, n * s.HV * 4)


# The capability check of an Xe3p kernel with no fallback ("causal_conv1d_update
# on Xe3p supports bf16 x, ..."), a RuntimeError from its TORCH_CHECK.
_XE3P_CAPABILITY = " on Xe3p supports "
_DEEPKLOX_DIR = os.path.dirname(os.path.realpath(deepklox.__file__)) + os.sep


def _in_deepklox(exc):
    """Whether exc was raised in deepklox's code (its checks, or a kernel's
    under its calls), not in a call that never entered it."""
    tb = exc.__traceback__
    while tb is not None:
        if os.path.realpath(tb.tb_frame.f_code.co_filename).startswith(_DEEPKLOX_DIR):
            return True
        tb = tb.tb_next
    return False


def failure(exc):
    """(status, note) of an OOM or of deepklox's verdict on its inputs; None
    for any other error. UNSUPPORTED: a NotImplementedError, ValueError or
    TypeError raised in deepklox, or an Xe3p kernel's capability check. The
    same errors raised before deepklox was entered (a renamed keyword, a wrong
    argument count) are the benchmark's own and propagate."""
    first = (str(exc).splitlines() or [type(exc).__name__])[0][:200]
    if isinstance(exc, (RuntimeError, MemoryError)) and is_oom(exc):
        return "OOM", first
    if not _in_deepklox(exc):
        return None
    if isinstance(exc, NotImplementedError):
        return "UNSUPPORTED", first
    if isinstance(exc, (ValueError, TypeError)):
        return "UNSUPPORTED", f"{type(exc).__name__}: {first}"
    if isinstance(exc, RuntimeError) and _XE3P_CAPABILITY in str(exc):
        return "UNSUPPORTED", first
    return None


# ----------------------------------------------------------------------------
# Timing
# ----------------------------------------------------------------------------
# The gdn group's native conv update, taken for configs the sycl-tla conv kernels
# do not serve.
_NATIVE_CONV_KERNEL = "CausalConvUpdateKernel"


def _is_conv_kernel(name):
    return (
        any(h in name for h in XE3P_CONV_KERNELS)
        or "CausalConv1d" in name
        or _NATIVE_CONV_KERNEL in name
    )


def _is_gdn_kernel(name):
    """The GDN kernels of a stream row: the GDN namespace's, less the conv kernels
    that live in it."""
    return "deepklox::gdn::" in name and not _is_conv_kernel(name)


def finish(row, fn, args, ntok, timing):
    """Time one pass over the layers: "device" times it with bench_gpu_time into
    median_us / p20_us / p80_us, and per layer per_layer_us / _p20_us / _p80_us;
    "e2e" (the --e2e pass) fills e2e_us / e2e_p20_us / e2e_p80_us and host_us."""
    fn()  # a shape's first pass stays untimed
    torch.xpu.synchronize(args.device)
    if timing == "e2e":
        e2e, host = e2e_calls(
            fn, args.e2e_iters, args.device, args.l2_flush, cold_l2=not args.hot_l2
        )
        med, p20, p80 = quantiles(e2e)
        row.update(
            e2e_us=med, e2e_p20_us=p20, e2e_p80_us=p80, host_us=quantiles(host)[0]
        )
        return row
    med, p20, p80 = (
        ms * 1e3 for ms in quantiles(bench_gpu_time(fn, **bench_kwargs(args)))
    )
    writeback = writeback_calls(fn, args, args.device, args.iters)
    n = row["layers"]
    kernels = profile_kernels(fn, args.device, args.l2_flush)
    row.update(
        timer=args.timer,
        status="OK",
        median_us=med,
        p20_us=p20,
        p80_us=p80,
        writeback_us=writeback_median(writeback),
        per_layer_us=med / n,
        per_layer_p20_us=p20 / n,
        per_layer_p80_us=p80 / n,
        mtok_s=ntok / med,
        kernels="; ".join(f"{k}={us / n:.1f}" for k, us in kernels[: args.top_kernels]),
    )
    if row["op"] != "gdn":
        row["conv_backend"] = conv_backend(kernels)
    if row["op"] == "stream":
        convs = [k for k, _ in kernels if _is_conv_kernel(k)]
        if convs and not any(_NATIVE_CONV_KERNEL in k for k in convs):
            row["conv_backend"] = "sycl-tla"
    if row["op"] == "stream":
        row["gdn_kernel_us"] = sum(us for k, us in kernels if _is_gdn_kernel(k)) / n
        row["conv_kernel_us"] = sum(us for k, us in kernels if _is_conv_kernel(k)) / n
    return row


def time_row(row, fn, args, ntok, timing):
    try:
        finish(row, fn, args, ntok, timing)
    except Exception as exc:
        f = failure(exc)
        if f is None:
            raise
        row.update(status=f[0], note=f[1])


def time_rows(rows, fns, args, ntok, timing, prepare=None):
    """Time rows (fns[op] is the pass), after prepare() when given; a capability
    or OOM failure in prepare() marks them all. The device pass also records
    each row's peak (peak_gib): what was allocated when it started (the layers'
    buffers), its own temporaries and, for the first row, what prepare() made."""
    if not rows:
        return
    device = args.device

    def peak():
        return torch.xpu.max_memory_allocated(device) / 2**30

    torch.xpu.reset_peak_memory_stats(device)
    if prepare is not None:
        try:
            prepare()
        except Exception as exc:
            f = failure(exc)
            if f is None:
                raise
            for r in rows:
                r.update(status=f[0], note=f[1])
                if timing == "device" and f[0] == "OOM":
                    r["peak_gib"] = peak()
            return
    for i, r in enumerate(rows):
        if i:
            torch.xpu.reset_peak_memory_stats(device)
        time_row(r, fns[r["op"]], args, ntok, timing)
        if timing == "device" and r.get("status") in ("OK", "OOM"):
            r["peak_gib"] = peak()


def run_norms(rows, layers, conv, gdn, args, ntok, timing, fused=None):
    """Time one shape's rows, by L2 norm placement. "layer" runs each layer's
    conv(p, conv_norm), then gdn(p, qkv, conv_norm), or fused(p) when given (one
    op, L2 norm in GDN); "conv" runs the conv alone; "gdn" runs GDN alone on the
    q/k/v the conv made beforehand, for every layer, made after the other rows
    ran so they do not hold it."""
    for conv_norm in (False, True):
        todo = [r for r in rows if r["l2norm"] == ("conv" if conv_norm else "gdn")]
        if not todo:
            continue
        one_op = fused is not None and not conv_norm

        def layer():
            for p in layers:
                if one_op:
                    fused(p)
                else:
                    gdn(p, conv(p, conv_norm), conv_norm)

        def conv_only():
            for p in layers:
                conv(p, conv_norm)

        pre = []

        def make_pre():
            pre.extend(conv(p, conv_norm) for p in layers)
            torch.xpu.synchronize(args.device)

        def gdn_only():
            for p, qkv in zip(layers, pre):
                gdn(p, qkv, conv_norm)

        for r in todo:
            if r["op"] == "layer":
                r["layer_op"] = "fused" if one_op else "split"
        fns = {"layer": layer, "conv": conv_only, "gdn": gdn_only}
        others = [r for r in todo if r["op"] != "gdn"]
        time_rows(others, fns, args, ntok, timing)
        gdn_rows = [r for r in todo if r["op"] == "gdn"]
        time_rows(gdn_rows, fns, args, ntok, timing, prepare=make_pre)
        pre.clear()  # frees this placement's q/k/v


# ----------------------------------------------------------------------------
# Shapes, tensors and memory
# ----------------------------------------------------------------------------
def conv_state(pool, s, cols, dtype, device):
    """Conv state viewed as [pool, dim, cols], stored as vLLM's [pool, cols, dim]."""
    return torch.zeros(pool, cols, s.dim, dtype=dtype, device=device).transpose(1, 2)


def prefill_layer(s, B, T, dtype, state_dtype, initial_state, device):
    proj = torch.randn(T, s.dim, dtype=dtype, device=device)
    w = torch.randn(s.dim, s.W, dtype=dtype, device=device).mul_(0.3)
    a = torch.randn(T, s.HV, dtype=dtype, device=device).mul_(0.1)
    b = torch.randn(T, s.HV, dtype=dtype, device=device)
    return dict(
        # vLLM's mixed_qkv view: logical [dim, T], feature-contiguous.
        x=proj.transpose(0, 1),
        # The conv weight and its tap-major copy, prepacked once at load.
        w=w,
        w_tm=prepack_causal_conv1d_weight(w),
        cstate=conv_state(B, s, s.W - 1, dtype, device),
        # The fused op's gate input is vLLM's in_proj_ba output: b, then a.
        a=a,
        b=b,
        ba=torch.cat((b, a), dim=1),
        A_log=torch.randn(s.HV, device=device).mul_(0.1),
        # fp32, as A_log: a bf16 one costs a cast kernel per call.
        dt_bias=torch.randn(s.HV, device=device).mul_(0.1),
        out=torch.empty(T, s.HV, s.V, dtype=dtype, device=device),
        st=torch.empty(B, s.HV, s.V, s.K, dtype=state_dtype, device=device),
        # The state a continued (chunked) prefill reads, one slot per sequence.
        st0=torch.randn(B, s.HV, s.V, s.K, dtype=state_dtype, device=device).mul_(0.1)
        if initial_state
        else None,
    )


def decode_layer(s, B, T, dtype, state_dtype, device):
    """T == 1: decode, x [B, dim], a state pool of B slots; T > 1: MTP, x
    [B, T, dim], the conv state widened to taps + T - 1 columns and a state
    pool of B x T slots, the room to roll back rejected drafts."""
    w = torch.randn(s.dim, s.W, dtype=dtype, device=device).mul_(0.3)
    x_shape = (B, s.dim) if T == 1 else (B, T, s.dim)
    return dict(
        x=torch.randn(*x_shape, dtype=dtype, device=device),
        w=w,
        w_tm=prepack_causal_conv1d_weight(w),
        cstate=conv_state(B, s, s.W - 2 + T, dtype, device),
        a=torch.randn(B, T, s.HV, dtype=dtype, device=device).mul_(0.1),
        b=torch.randn(B, T, s.HV, dtype=dtype, device=device),
        A_log=torch.randn(s.HV, device=device).mul_(0.1),
        dt_bias=torch.randn(s.HV, device=device).mul_(0.1),
        out=torch.empty(B, T, s.HV, s.V, dtype=dtype, device=device),
        # Scaled in place: one pool per layer, as decode_mem_bytes counts.
        st=torch.randn(B * T, s.HV, s.V, s.K, dtype=state_dtype, device=device).mul_(
            0.01
        ),
    )


def qkv_bytes(ntok, s, e):
    return blocks(ntok * s.H * s.K * e, ntok * s.H * s.K * e, ntok * s.HV * s.V * e)


def prefill_workspace_bytes(T, B, s, e, fused, state_dtype):
    """At most what one prefill GDN call allocates on Xe3p while it runs: the
    chunk workspace (gdn_bench_common.xe3p_prefill_workspace_bytes: none where
    chunk_gated_delta_rule routes a short prefill to the recurrent kernel, a
    route the fused op never takes) and two fp32 copies of the raw a/b gates
    (chunk_gated_delta_rule upcasts bf16 a/b; the fused op's separate conv
    writes them head-major)."""
    return xe3p_prefill_workspace_bytes(
        T, B, s, e, recurrent=not fused, state_dtype=state_dtype
    ) + blocks(T * s.HV * 4, T * s.HV * 4)


def prefill_mem_bytes(L, B, S, s, e, state_dtype, op, fused=False, initial_state=False):
    """Peak device bytes of one prefill row: L layers of prefill_layer, plus
    the q/k/v a conv call returns ("layer", "conv") or the q/k/v of every layer
    ("gdn"), plus one GDN call's workspace ("layer", "gdn"; fused: the layer
    row runs the fused op)."""
    T = B * S
    state = B * s.HV * s.K * s.V * (torch.finfo(state_dtype).bits // 8)
    layer = blocks(
        T * s.dim * e,
        s.dim * s.W * e,
        s.dim * s.W * e,
        B * (s.W - 1) * s.dim * e,
        T * s.HV * e,
        T * s.HV * e,
        2 * T * s.HV * e,
        T * s.HV * s.V * e,
        state,
        *((state,) if initial_state else ()),
    )
    need = L * layer + (L if op == "gdn" else 1) * qkv_bytes(T, s, e)
    if op != "conv":
        need += prefill_workspace_bytes(
            T, B, s, e, fused and op == "layer", state_dtype
        )
    return need + SMALL_TENSOR_BYTES + get_l2_flush_size()


def decode_mem_bytes(L, B, T, s, e, se, op, plain):
    """Peak device bytes of one decode / MTP row: L layers of decode_layer
    (state pool of `se` bytes), plus the q/k/v a conv call returns ("layer",
    "conv") or the q/k/v of every layer ("gdn"), and a conv call's [B, dim]
    output (`plain`)."""
    n = B * T
    layer = blocks(
        n * s.dim * e,
        s.dim * s.W * e,
        s.dim * s.W * e,
        B * (s.W - 2 + T) * s.dim * e,
        n * s.HV * e,
        n * s.HV * e,
        n * s.HV * s.V * e,
        n * s.HV * s.K * s.V * se,
    )
    need = L * layer + (L if op == "gdn" else 1) * qkv_bytes(n, s, e)
    if plain:
        need += blocks(n * s.dim * e)
    return need + SMALL_TENSOR_BYTES + get_l2_flush_size()


def skip_mem(rows, need_of, args):
    """Mark SKIP_MEM the rows whose estimate (need_of(row), bytes) exceeds
    --mem-fraction of device memory; return the others."""
    total = device_memory(args.device)
    left = []
    for r in rows:
        need = need_of(r)
        r["est_gib"] = need / 2**30
        if need <= args.mem_fraction * total:
            left.append(r)
            continue
        r.update(
            status="SKIP_MEM",
            note=f"needs ~{need / 2**30:.1f} GiB > {args.mem_fraction:.2f} x "
            f"{total / 2**30:.1f} GiB device memory",
        )
    return left


# ----------------------------------------------------------------------------
# Prefill and decode shapes
# ----------------------------------------------------------------------------
def prefill_shape(rows, args, dtype, s, B, S, timing):
    """B sequences of S tokens through every layer."""
    stream_rows = [r for r in rows if r["op"] == "stream"]
    rows = [r for r in rows if r["op"] != "stream"]
    if stream_rows:
        run_shape(stream_rows, prefill_stream, (args, dtype, s, B, S), timing)
    device = args.device
    T = B * S
    e = torch.finfo(dtype).bits // 8
    state_dtype = getattr(torch, args.state_dtype)

    def need_of(r):
        fused = args.prefill_op == "fused" and r["l2norm"] == "gdn"
        need = prefill_mem_bytes(
            args.layers,
            B,
            S,
            s,
            e,
            state_dtype,
            r["op"],
            fused,
            args.prefill_initial_state,
        )
        return need + writeback_bytes(args)

    rows = skip_mem(rows, need_of, args)
    if not rows:
        return
    torch.manual_seed(0)
    qsl = torch.arange(0, T + 1, S, dtype=torch.int32, device=device)
    cu = qsl.to(torch.int64)
    # Host copies of the offsets, as vLLM passes them.
    qsl_cpu, cu_cpu = qsl.cpu(), cu.cpu()
    layers = [
        prefill_layer(s, B, T, dtype, state_dtype, args.prefill_initial_state, device)
        for _ in range(args.layers)
    ]
    scale = s.K**-0.5

    def conv(p, conv_norm):
        return causal_conv1d_fn(
            p["x"],
            p["w"],
            None,
            activation="silu",
            conv_states=p["cstate"],
            query_start_loc=qsl,
            query_start_loc_cpu=qsl_cpu,
            apply_qkv_split=True,
            apply_l2norm=conv_norm,
            weight_tap_major=p["w_tm"],
            **s.head_kwargs(),
        )

    def gdn(p, qkv, conv_norm):
        q, k, v = qkv
        chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=p["a"],
            beta=p["b"],
            scale=scale,
            initial_state=p["st0"],
            output_final_state=True,
            cu_seqlens=cu,
            cu_seqlens_cpu=cu_cpu,
            use_qk_l2norm_in_kernel=not conv_norm,
            output=p["out"],
            output_state=p["st"],
            use_fused_gdn_gating=True,
            A_log=p["A_log"],
            dt_bias=p["dt_bias"],
        )

    def fused(p):
        chunk_gated_delta_rule_with_conv(
            p["x"],
            p["w"],
            p["ba"],
            p["A_log"],
            p["dt_bias"],
            p["cstate"],
            qsl,
            s.H,
            s.HV,
            s.K,
            s.V,
            initial_state=p["st0"],
            output=p["out"],
            output_state=p["st"],
            scale=scale,
            query_start_loc_cpu=qsl_cpu,
            weight_tap_major=p["w_tm"],
        )

    use_fused = args.prefill_op == "fused"
    run_norms(rows, layers, conv, gdn, args, T, timing, fused if use_fused else None)


def decode_shape(rows, args, dtype, s, B, T, timing):
    """B sequences x T tokens through every layer: T == 1 decode, T > 1 an MTP
    step (the speculative verify after a step that accepted one token). The GDN
    state is a pool addressed by slot, as vLLM keeps it: decode reads and writes
    each sequence's slot; MTP reads the accepted token's slot, writes every
    token's state to a slot of its own and commits no final state."""
    device = args.device
    e = torch.finfo(dtype).bits // 8
    state_dtype = getattr(torch, args.state_dtype)
    se = torch.finfo(state_dtype).bits // 8
    plain = T > 1 or args.decode_conv == "plain"
    stream_rows = [r for r in rows if r["op"] == "stream"]
    rows = [r for r in rows if r["op"] != "stream"]
    if stream_rows:
        run_shape(stream_rows, decode_stream, (args, dtype, s, B, T), timing)
    rows = skip_mem(
        rows,
        lambda r: decode_mem_bytes(args.layers, B, T, s, e, se, r["op"], plain)
        + writeback_bytes(args),
        args,
    )
    if not rows:
        return
    torch.manual_seed(0)
    idx = torch.arange(B, dtype=torch.int32, device=device)
    accepted = torch.ones(B, dtype=torch.int32, device=device)
    # MTP: sequence b owns state slots b*T .. b*T + T - 1, one per token; it
    # reads the slot of the token the previous step accepted (the first).
    slots = torch.arange(B * T, dtype=torch.int32, device=device).view(B, T)
    read = slots[:, 0].contiguous()
    layers = [
        decode_layer(s, B, T, dtype, state_dtype, device) for _ in range(args.layers)
    ]
    scale = s.K**-0.5
    split_out = T == 1 and args.decode_conv == "split"

    def conv(p, conv_norm):
        kw = dict(weight_tap_major=p["w_tm"], **s.head_kwargs())
        if T > 1:
            kw.update(conv_state_indices=idx, num_accepted_tokens=accepted)
        else:
            kw.update(apply_qkv_split=split_out, apply_l2norm=conv_norm)
        y = causal_conv1d_update(p["x"], p["cstate"], p["w"], None, "silu", **kw)
        if split_out:
            return tuple(t.reshape(B, 1, t.size(-2), t.size(-1)) for t in y)
        return s.split(y)

    def gdn(p, qkv, conv_norm):
        q, k, v = qkv
        gates = dict(A_log=p["A_log"], a=p["a"], dt_bias=p["dt_bias"], b=p["b"])
        if T > 1:
            gated_delta_rule_mtp(
                q,
                k,
                v,
                initial_state=p["st"],
                initial_state_indices=read,
                scale=scale,
                output=p["out"],
                ssm_state_indices=slots,
                disable_state_update=True,
                use_qk_l2norm=True,
                **gates,
            )
        else:
            gated_delta_rule_decode(
                q=q,
                k=k,
                v=v,
                state=None,
                scale=scale,
                output=p["out"],
                use_qk_l2norm=not conv_norm,
                initial_state=p["st"],
                initial_state_indices=idx,
                **gates,
            )

    run_norms(rows, layers, conv, gdn, args, B * T, timing)


def in_cols_of(args, s):
    """The in_proj width of a stream row: --in-cols, else the shape's q, k, v,
    z, b and a columns rounded up to a multiple of 8."""
    if args.in_cols is not None:
        return args.in_cols
    width = 2 * s.H * s.K + 2 * s.HV * s.V + 2 * s.HV
    return -(-width // 8) * 8  # the conv reads q/k/v rows at a 16-byte stride


def prefill_stream_mem_bytes(L, B, S, s, e, se, hidden, in_cols, pool_mult):
    """Peak device bytes of one prefill stream row: L layers of the gates, the
    in/out projection weights, the conv and state pools; plus the shared
    activations, the q/k/v the conv returns, one GDN call's workspace and the
    gathered initial and final states; the gated RMSNorm's output when it runs."""
    T = B * S
    slots = B * pool_mult
    layer = blocks(
        T * s.HV * e,
        T * s.HV * e,
        T * s.HV * s.V * e,
        (hidden * in_cols + s.HV * s.V * hidden) * e,
        s.dim * s.W * e,
        slots * (s.W - 1) * s.dim * e,
        slots * s.HV * s.K * s.V * se,
    )
    shared = blocks(T * hidden * e, T * in_cols * e, T * hidden * e, T * s.HV * s.V * e)
    return (
        L * layer
        + shared
        + norm_bytes(T, s, e)
        + qkv_bytes(T, s, e)
        + prefill_workspace_bytes(
            T, B, s, e, False, torch.bfloat16 if se == 2 else torch.float32
        )
        + 2 * blocks(B * s.HV * s.K * s.V * se)
        + SMALL_TENSOR_BYTES
        + get_l2_flush_size()
    )


def prefill_stream(rows, args, dtype, s, B, S, timing):
    """The prefill "stream" row: per layer what the model runs around the
    chunked delta rule: in_proj GEMM, the varlen conv on the q/k/v slices of its
    output, the gathered (here zero) initial state, chunk_gated_delta_rule
    with the final state, its write back into the layer's state pool, the gated
    RMSNorm when the serving stack's kernel is installed and out_proj GEMM. Each
    layer has its own weights and conv and state pools of pool_mult x B slots,
    sequence b in slot b x pool_mult. gdn_kernel_us is the chunk kernels' time
    per layer, conv_kernel_us the conv kernels'."""
    device = args.device
    T = B * S
    e = torch.finfo(dtype).bits // 8
    state_dtype = getattr(torch, args.state_dtype)
    se = torch.finfo(state_dtype).bits // 8
    rows = skip_mem(
        rows,
        lambda r: prefill_stream_mem_bytes(
            args.layers,
            B,
            S,
            s,
            e,
            se,
            args.hidden,
            in_cols_of(args, s),
            args.pool_mult,
        )
        + writeback_bytes(args),
        args,
    )
    if not rows:
        return
    torch.manual_seed(0)
    mult = args.pool_mult
    qsl = torch.arange(0, T + 1, S, dtype=torch.int32, device=device)
    cu = qsl.to(torch.int64)
    cu_cpu = cu.cpu()
    slot = torch.arange(B, dtype=torch.int32, device=device) * mult
    slot_long = slot.to(torch.int64)
    fresh = torch.zeros(B, dtype=torch.bool, device=device)
    scale = s.K**-0.5
    key_width, value_width = s.H * s.K, s.HV * s.V
    layers = []
    for _ in range(args.layers):
        w = torch.randn(s.dim, s.W, dtype=dtype, device=device).mul_(0.3)
        layers.append(
            dict(
                w_tm=prepack_causal_conv1d_weight(w),
                cstate=conv_state(B * mult, s, s.W - 1, dtype, device),
                a=torch.randn(T, s.HV, dtype=dtype, device=device).mul_(0.1),
                b=torch.randn(T, s.HV, dtype=dtype, device=device),
                A_log=torch.randn(s.HV, device=device).mul_(0.1),
                dt_bias=torch.randn(s.HV, device=device).mul_(0.1),
                out=torch.empty(T, s.HV, s.V, dtype=dtype, device=device),
                pool=torch.zeros(
                    B * mult, s.HV, s.V, s.K, dtype=state_dtype, device=device
                ),
                w_in=torch.randn(
                    args.hidden, in_cols_of(args, s), dtype=dtype, device=device
                ).mul_(0.02),
                w_out=torch.randn(
                    s.HV * s.V, args.hidden, dtype=dtype, device=device
                ).mul_(0.02),
            )
        )
    x = torch.randn(T, args.hidden, dtype=dtype, device=device)
    y_in = torch.empty(T, in_cols_of(args, s), dtype=dtype, device=device)
    y_out = torch.empty(T, args.hidden, dtype=dtype, device=device)
    norm = gated_norm(s.V, dtype, device)
    z = None if norm is None else torch.randn(T * s.HV, s.V, dtype=dtype, device=device)

    def stream():
        for p in layers:
            torch.mm(x, p["w_in"], out=y_in)
            q, k, v = causal_conv1d_varlen(
                [
                    y_in[:, :key_width],
                    y_in[:, key_width : 2 * key_width],
                    y_in[:, 2 * key_width : 2 * key_width + value_width],
                ],
                p["w_tm"],
                qsl,
                conv_states=p["cstate"].transpose(-1, -2),
                cache_indices=slot,
                has_initial_state=fresh,
                activation="silu",
            )
            init = p["pool"].index_select(0, slot_long).contiguous()
            init.masked_fill_(~fresh[:, None, None, None], 0)
            _, final = chunk_gated_delta_rule(
                q=q.view(T, s.H, s.K),
                k=k.view(T, s.H, s.K),
                v=v.view(T, s.HV, s.V),
                g=p["a"],
                beta=p["b"],
                scale=scale,
                initial_state=init,
                output_final_state=True,
                cu_seqlens=cu,
                cu_seqlens_cpu=cu_cpu,
                use_qk_l2norm_in_kernel=True,
                output=p["out"],
                use_fused_gdn_gating=True,
                A_log=p["A_log"],
                dt_bias=p["dt_bias"],
            )
            p["pool"].index_copy_(0, slot_long, final)
            o = p["out"]
            if norm is not None:
                o = norm(o.view(T * s.HV, s.V), z=z)
            torch.mm(o.view(T, s.HV * s.V), p["w_out"], out=y_out)

    for r in rows:
        r["layer_op"] = "stream" if norm is not None else "stream-nonorm"
    time_rows(rows, {"stream": stream}, args, T, timing)


def stream_mem_bytes(L, B, T, s, e, se, hidden, in_cols, pool_mult):
    """Peak device bytes of one stream row: L layers of the decode layer's
    buffers without its state, the in/out projection weights, the scattered
    conv and state pools and, for MTP, the replay log; plus the shared
    activations, the q/k/v a conv call returns, its [B, dim] output and the
    gated RMSNorm's output when it runs."""
    n = B * T
    layer = blocks(
        n * s.dim * e,
        s.dim * s.W * e,
        s.dim * s.W * e,
        B * pool_mult * (s.W - 2 + T) * s.dim * e,
        n * s.HV * e,
        n * s.HV * e,
        n * s.HV * s.V * e,
        (hidden * in_cols + s.HV * s.V * hidden) * e,
        B * pool_mult * s.HV * s.K * s.V * se,
        B * (T - 1) * gated_delta_rule_verify_state_size(s.HV, s.V) * 4 if T > 1 else 0,
    )
    shared = blocks(n * hidden * e, n * in_cols * e, n * hidden * e, n * s.HV * s.V * e)
    return (
        L * layer
        + shared
        + norm_bytes(n, s, e)
        + qkv_bytes(n, s, e)
        + blocks(n * s.dim * e)
        + SMALL_TENSOR_BYTES
        + get_l2_flush_size()
    )


def decode_stream(rows, args, dtype, s, B, T, timing):
    """The "stream" row: each layer is what the model runs around GDN, so the
    GDN kernel sees the cache state the model gives it: in_proj GEMM, the conv
    update (decode: the varlen update on the q/k/v slices; MTP: the update with
    the q/k/v split), GDN
    (decode, or the replay-log verify for T > 1), the gated RMSNorm when the
    serving stack's kernel is installed, out_proj GEMM. Each layer has its own
    weights and conv and state pools of pool_mult x B slots with sequence b in
    slot b * pool_mult, as a serving pool scatters them. gdn_kernel_us is the GDN
    kernel's own time per layer."""
    device = args.device
    e = torch.finfo(dtype).bits // 8
    state_dtype = getattr(torch, args.state_dtype)
    se = torch.finfo(state_dtype).bits // 8
    rows = skip_mem(
        rows,
        lambda r: stream_mem_bytes(
            args.layers,
            B,
            T,
            s,
            e,
            se,
            args.hidden,
            in_cols_of(args, s),
            args.pool_mult,
        )
        + writeback_bytes(args),
        args,
    )
    if not rows:
        return
    torch.manual_seed(0)
    M, mult = B * T, args.pool_mult
    scale = s.K**-0.5
    idx = torch.arange(B, dtype=torch.int32, device=device) * mult
    # One accepted count per MTP step: the conv rolls back to it, the verify
    # replays its accepted updates (count - 1).
    accepted = torch.full((B,), min(3, T), dtype=torch.int32, device=device)
    layers = []
    for _ in range(args.layers):
        p = decode_layer(s, B, T, dtype, state_dtype, device)
        p["cstate"] = conv_state(B * mult, s, s.W - 2 + T, dtype, device)
        p["st"] = torch.empty(
            B * mult, s.HV, s.V, s.K, dtype=state_dtype, device=device
        ).normal_(0, 0.01)
        p["w_in"] = torch.randn(
            args.hidden, in_cols_of(args, s), dtype=dtype, device=device
        ).mul_(0.02)
        p["w_out"] = torch.randn(
            s.HV * s.V, args.hidden, dtype=dtype, device=device
        ).mul_(0.02)
        if T > 1:
            p["vst"] = gated_delta_rule_prepare_verify_tensor(
                B * (T - 1), s.HV, s.V, device=device
            )
        layers.append(p)
    x = torch.randn(M, args.hidden, dtype=dtype, device=device)
    y_in = torch.empty(M, in_cols_of(args, s), dtype=dtype, device=device)
    y_out = torch.empty(M, args.hidden, dtype=dtype, device=device)
    norm = gated_norm(s.V, dtype, device)
    z = None if norm is None else torch.randn(M * s.HV, s.V, dtype=dtype, device=device)
    slots = torch.full((B, T), -1, dtype=torch.int32, device=device)
    slots[:, 0] = idx
    log_slots = torch.arange(B * max(T - 1, 1), dtype=torch.int32, device=device).view(
        B, -1
    )
    fill = torch.zeros(B, dtype=torch.int32, device=device)
    replay = accepted - 1

    key_width, value_width = s.H * s.K, s.HV * s.V
    qkvz = y_in  # the in_proj output the conv reads
    q_out = torch.empty(B, 1, s.H, s.K, dtype=dtype, device=device)
    k_out = torch.empty_like(q_out)
    v_out = torch.empty(B, 1, s.HV, s.V, dtype=dtype, device=device)

    def conv(p):
        # As vLLM calls them: decode, the varlen update on the three q/k/v
        # slices of the projection, writing q/k/v in place; MTP, the update with
        # the q/k/v split.
        if T == 1:
            causal_conv1d_varlen_update(
                [
                    qkvz[:, :key_width],
                    qkvz[:, key_width : 2 * key_width],
                    qkvz[:, 2 * key_width : 2 * key_width + value_width],
                ],
                p["cstate"].transpose(-1, -2),
                p["w_tm"],
                conv_state_indices=idx,
                activation="silu",
                out=[q_out.view(B, -1), k_out.view(B, -1), v_out.view(B, -1)],
            )
            return q_out, k_out, v_out
        return causal_conv1d_update(
            qkvz[:, : 2 * key_width + value_width].contiguous().view(B, T, -1),
            p["cstate"],
            p["w"],
            None,
            "silu",
            conv_state_indices=idx,
            num_accepted_tokens=accepted,
            apply_qkv_split=True,
            weight_tap_major=p["w_tm"],
            **s.head_kwargs(),
        )

    def gdn(p, qkv, num_replay):
        q, k, v = qkv
        if T > 1:
            gated_delta_rule_verify(
                q,
                k,
                v,
                p["st"],
                slots,
                p["A_log"],
                p["a"],
                p["dt_bias"],
                p["b"],
                output=p["out"],
                verify_state=p["vst"],
                log_slots=log_slots,
                num_replay=num_replay,
                use_qk_l2norm=True,
            )
        else:
            gated_delta_rule_decode(
                q=q,
                k=k,
                v=v,
                state=None,
                scale=scale,
                output=p["out"],
                use_qk_l2norm=True,
                initial_state=p["st"],
                initial_state_indices=idx,
                A_log=p["A_log"],
                a=p["a"],
                dt_bias=p["dt_bias"],
                b=p["b"],
            )

    def stream():
        for p in layers:
            torch.mm(x, p["w_in"], out=y_in)
            gdn(p, conv(p), replay)
            o = p["out"]
            if norm is not None:
                o = norm(o.view(M * s.HV, s.V), z=z)
            torch.mm(o.view(M, s.HV * s.V), p["w_out"], out=y_out)

    if T > 1:  # fill each layer's replay log; the timed passes replay it
        for p in layers:
            torch.mm(x, p["w_in"], out=y_in)
            gdn(p, conv(p), fill)
        torch.xpu.synchronize(device)
    for r in rows:
        r["layer_op"] = "stream" if norm is not None else "stream-nonorm"
    time_rows(rows, {"stream": stream}, args, M, timing)


# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------
CSV_FIELDS = [
    "shape_set",
    "phase",
    "op",
    "gating",
    "layers",
    "batch_size",
    "seq_len",
    "num_tokens",
    "d_conv",
    "num_k_heads",
    "num_v_heads",
    "head_k_dim",
    "head_v_dim",
    "dim",
    "l2norm",
    "layer_op",
    "state_layout",
    "state_dtype",
    "initial_state",
    "decode_conv",
    "conv_backend",
    "timer",
    "l2_flush",
    "status",
    "median_us",
    "p20_us",
    "p80_us",
    "writeback_us",
    "per_layer_us",
    "per_layer_p20_us",
    "per_layer_p80_us",
    "mtok_s",
    "e2e_us",
    "e2e_p20_us",
    "e2e_p80_us",
    "host_us",
    "est_gib",
    "peak_gib",
    "gdn_kernel_us",
    "conv_kernel_us",
    "kernels",
    "note",
]


def base_row(args, phase, op, B, S, s, l2norm):
    return dict(
        shape_set=args.shape_set,
        phase=phase,
        op=op,
        gating="fused",
        l2_flush=l2_state(args),
        layers=args.layers,
        batch_size=B,
        seq_len=S,
        num_tokens=B * S,
        d_conv=s.W,
        num_k_heads=s.H,
        num_v_heads=s.HV,
        head_k_dim=s.K,
        head_v_dim=s.V,
        dim=s.dim,
        l2norm=l2norm,
        layer_op="-",
        state_layout="vllm",
        state_dtype=args.state_dtype,
        initial_state=(
            args.prefill_initial_state if phase == "prefill" and op != "stream" else "-"
        ),
        decode_conv=args.decode_conv if phase == "decode" and op != "stream" else "-",
        conv_backend="-",
    )


def build_shapes(args, dtype):
    """Yield (shape_fn, shape_args, rows): one shape's rows, per L2 norm placement
    and op; the shape fn fills them in."""
    norms = {"gdn": ["gdn"], "conv": ["conv"], "both": ["gdn", "conv"]}[args.l2norm]
    for HV in args.num_v_heads:
        s = Shape(args.num_k_heads, HV, args.head_k_dim, args.head_v_dim, args.d_conv)
        if args.scenario in ("prefill", "all"):
            for B in args.prefill_batch_sizes:
                for S in args.prefill_seq_lens:
                    rows = [
                        base_row(args, "prefill", op, B, S, s, n)
                        for n in norms
                        for op in args.ops
                        if op != "stream" or n == "gdn"
                    ]
                    if rows:
                        yield prefill_shape, (args, dtype, s, B, S), rows
        if args.scenario in ("decode", "all"):
            for T in args.decode_tokens:
                for B in args.decode_batch_sizes:
                    phase, nn = ("decode", norms) if T == 1 else ("decode_mtp", ["gdn"])
                    rows = [
                        base_row(args, phase, op, B, T, s, n)
                        for n in nn
                        for op in args.ops
                        if op != "stream" or n == "gdn"
                    ]
                    if rows:
                        yield decode_shape, (args, dtype, s, B, T), rows


def finished(row, timing):
    """A row this pass has done: it has a status (any pass), or its --e2e
    timing (the e2e pass, which sets no status)."""
    return bool(row.get("status")) or (timing == "e2e" and "e2e_us" in row)


def run_shape(rows, shape_fn, shape_args, timing):
    """Run one shape's rows not already failed; a capability or OOM failure
    while building the layers marks the rows it left unfinished. The peak of
    each row (peak_gib) includes the cache step's buffer, as est_gib does."""
    todo = [r for r in rows if not r.get("status")]
    if not todo:
        return
    try:
        shape_fn(todo, *shape_args, timing)
    except Exception as exc:
        f = failure(exc)
        if f is None:
            raise
        for r in todo:
            if not finished(r, timing):
                r.update(status=f[0], note=f[1])
    finally:
        torch.xpu.synchronize()
        torch.xpu.empty_cache()


def _head(row):
    return (
        f"[{row['phase']:<10} {row['op']:<5}] L={row['layers']} "
        f"B={row['batch_size']:>5} S={row['seq_len']:>6} tok={row['num_tokens']:>8} "
        f"Hk={row['num_k_heads']} Hv={row['num_v_heads']:>3} l2norm={row['l2norm']}"
    )


def _e2e(row):
    return f"e2e {row['e2e_us']:10.1f} us | host {row['host_us']:9.1f} us"


def fmt(row):
    head = _head(row)
    if row.get("status") != "OK":
        return f"{head} | {row.get('status')}: {row.get('note', '')}"
    op = f" | {row['layer_op']}" if row["layer_op"] != "-" else ""
    conv = f" | conv {row['conv_backend']}" if row["conv_backend"] != "-" else ""
    e2e = f" | {_e2e(row)}" if "e2e_us" in row else ""
    gk = (
        f" | gdn kernel {row['gdn_kernel_us']:.2f} us, conv kernel "
        f"{row['conv_kernel_us']:.2f} us"
        if "gdn_kernel_us" in row
        else ""
    )
    mem = (
        f" | mem {row['peak_gib']:.1f}/{row['est_gib']:.1f} GiB"
        if "peak_gib" in row and "est_gib" in row
        else ""
    )
    return (
        f"{head}{op} | model {row['median_us']:10.1f} us (p20 {row['p20_us']:.1f}, "
        f"p80 {row['p80_us']:.1f}) | wb {writeback_cell(row['writeback_us'], '7.1f')} us | "
        f"layer {row['per_layer_us']:8.2f} us | "
        f"{row['mtok_s']:9.3f} Mtok/s{conv}{gk}{e2e}{mem}"
    )


def fmt_e2e(row):
    """One --e2e pass line, before the case's profiled row."""
    head = "e2e  " + _head(row)
    if row.get("status"):
        return f"{head} | {row['status']}: {row.get('note', '')}"
    return f"{head} | {_e2e(row)}"


def main():
    fused_sets = [n for n, ss in SHAPE_SETS.items() if ss.gating == "fused"]
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--shape-set",
        choices=fused_sets,
        default="tp4",
        help="shape set of benchmarks/gdn_shapes.py",
    )
    p.add_argument(
        "--scenario",
        choices=["prefill", "decode", "all"],
        default="all",
        help="decode: decode and MTP, by the set's --decode-tokens",
    )
    p.add_argument(
        "--ops",
        type=str_list,
        default=["layer", "conv", "gdn"],
        help="subset of layer,conv,gdn,stream (stream: decode, MTP and prefill rows)",
    )
    p.add_argument("--layers", type=int, default=36, help="model layers")
    p.add_argument("--hidden", type=int, default=2560, help="stream op: model width")
    p.add_argument(
        "--in-cols",
        type=int,
        default=None,
        help="stream op: in_proj output width (default: the shape's q, k, v, z, b, a)",
    )
    p.add_argument(
        "--pool-mult",
        type=int,
        default=8,
        help="stream op: state pool = B x this many slots, sequence b in slot b x this",
    )
    p.add_argument("--device", default="xpu")
    p.add_argument("--num-k-heads", type=int, default=None)
    p.add_argument("--num-v-heads", type=int_list, default=None, help="Hv list")
    p.add_argument("--head-k-dim", type=int, default=None)
    p.add_argument("--head-v-dim", type=int, default=None)
    p.add_argument("--d-conv", type=int, default=None, help="conv width W")
    p.add_argument(
        "--prefill-batch-sizes",
        type=int_list,
        default=None,
        help="prefill sequences, equal length",
    )
    p.add_argument(
        "--prefill-seq-lens",
        type=int_list,
        default=None,
        help="prefill tokens per sequence",
    )
    p.add_argument("--decode-batch-sizes", type=int_list, default=None)
    p.add_argument(
        "--decode-tokens",
        type=int_list,
        default=None,
        help="tokens per sequence: 1 = decode, > 1 = MTP",
    )
    p.add_argument(
        "--l2norm",
        choices=["gdn", "conv", "both"],
        default="gdn",
        help="where the q/k L2 norm runs (MTP: gdn)",
    )
    p.add_argument(
        "--prefill-op",
        choices=["fused", "split"],
        default="fused",
        help="prefill layer: one chunk_gated_delta_rule_with_conv call, or "
        "causal_conv1d_fn then chunk_gated_delta_rule",
    )
    p.add_argument(
        "--decode-conv",
        choices=["plain", "split"],
        default="plain",
        help="decode conv output: plain [B, dim] plus q/k/v copies, or "
        "the fused q/k/v split",
    )
    p.add_argument(
        "--state-dtype",
        choices=["float32", "bfloat16"],
        default="float32",
        help="GDN state dtype (prefill, decode and MTP)",
    )
    p.add_argument(
        "--prefill-initial-state",
        action="store_true",
        help="prefill GDN calls read a carried state per sequence (chunked "
        "prefill); default: the GDN state starts at zero (the conv history is "
        "read either way)",
    )
    p.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    add_bench_args(p, warmup=1, iters=20)
    p.set_defaults(timer="profiler")
    p.add_argument(
        "--e2e",
        action="store_true",
        help="also time each case end to end on the host clock (e2e_us, host_us)",
    )
    p.add_argument(
        "--e2e-iters", type=int, default=20, help="--e2e: timed passes per case"
    )
    p.add_argument(
        "--top-kernels",
        type=int,
        default=4,
        help="kernel names kept in the 'kernels' column",
    )
    p.add_argument(
        "--mem-fraction",
        type=float,
        default=0.95,
        help="SKIP_MEM above this fraction of device memory (est_gib)",
    )
    p.add_argument(
        "--csv", default=None, help="write one row per case to this CSV file"
    )
    args = p.parse_args()

    ss = SHAPE_SETS[args.shape_set]
    for name in (
        "num_k_heads",
        "num_v_heads",
        "head_k_dim",
        "head_v_dim",
        "d_conv",
        "prefill_batch_sizes",
        "prefill_seq_lens",
        "decode_batch_sizes",
        "decode_tokens",
    ):
        if getattr(args, name) is None:
            value = getattr(ss, name)
            setattr(args, name, list(value) if isinstance(value, tuple) else value)
    if not args.ops:
        p.error("--ops needs at least one of layer,conv,gdn,stream")
    bad = set(args.ops) - {"layer", "conv", "gdn", "stream"}
    if bad:
        p.error(f"unknown --ops {sorted(bad)}")
    if "stream" in args.ops and args.l2norm == "conv":
        p.error("--ops stream needs the L2 norm in GDN: --l2norm gdn or both")
    if "stream" in args.ops and args.dtype != "bfloat16":
        p.error("--ops stream runs the model's bf16 conv: --dtype bfloat16")
    for name in (
        "layers",
        "hidden",
        "pool_mult",
        "e2e_iters",
        "num_k_heads",
        "head_k_dim",
        "head_v_dim",
        "d_conv",
    ):
        if getattr(args, name) < 1:
            p.error(f"--{name.replace('_', '-')} must be at least 1")
    for name in (
        "num_v_heads",
        "prefill_batch_sizes",
        "prefill_seq_lens",
        "decode_batch_sizes",
        "decode_tokens",
    ):
        if min(getattr(args, name), default=1) < 1:
            p.error(f"--{name.replace('_', '-')} values must be at least 1")
    if args.in_cols is not None:
        qkv = max(
            2 * args.num_k_heads * args.head_k_dim + hv * args.head_v_dim
            for hv in args.num_v_heads
        )
        if args.in_cols < qkv or args.in_cols % 8:
            p.error(f"--in-cols must be a multiple of 8 and at least the q/k/v {qkv}")
    if not torch.xpu.is_available():
        raise RuntimeError("XPU device is required")

    dtype = getattr(torch, args.dtype)
    device = torch.device(args.device)
    if device.index is not None:
        torch.xpu.set_device(device)  # the calls without a device argument follow it
    props = torch.xpu.get_device_properties(device)
    print(
        f"device={args.device} ({props.name}, {props.total_memory / 2**30:.1f} GiB) "
        f"dtype={args.dtype} torch={torch.__version__} gdn_backend={_prefill_backend()} "
        f"shape_set={args.shape_set} layers={args.layers} gating=fused l2norm={args.l2norm} "
        f"prefill_op={args.prefill_op} "
        f"decode_conv={args.decode_conv} state_dtype={args.state_dtype} "
        f"prefill_initial_state={args.prefill_initial_state} norm={NORM_SOURCE} "
        f"{bench_mode_line(args)}"
        + (f" e2e_iters={args.e2e_iters}" if args.e2e else "")
    )

    shapes = list(build_shapes(args, dtype))
    rows = []
    writer = csv_file = None
    if args.csv:
        csv_file = open(args.csv, "w", newline="")
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
    try:
        with torch.inference_mode():
            if args.e2e:
                # Before the first profile: once the profiler has run in a
                # process, every later call pays more host time.
                print(
                    f"e2e pass: {sum(len(r) for _, _, r in shapes)} cases", flush=True
                )
                for shape_fn, shape_args, shape_rows in shapes:
                    run_shape(shape_rows, shape_fn, shape_args, "e2e")
                    for r in shape_rows:
                        print(fmt_e2e(r), flush=True)
                print("device pass", flush=True)
            for shape_fn, shape_args, shape_rows in shapes:
                print(
                    f"{_head(shape_rows[0])} | RUNNING {len(shape_rows)} cases",
                    flush=True,
                )
                run_shape(shape_rows, shape_fn, shape_args, "device")
                for r in shape_rows:
                    rows.append(r)
                    print(fmt(r), flush=True)
                    if writer is not None:
                        writer.writerow(r)
                if csv_file is not None:
                    csv_file.flush()
    finally:
        if csv_file is not None:
            csv_file.close()

    counts = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print("summary: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))


if __name__ == "__main__":
    main()
