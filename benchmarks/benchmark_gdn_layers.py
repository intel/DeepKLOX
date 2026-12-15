# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Multi-layer GDN benchmark: causal conv1d front-end + gated delta rule.

Runs ``--layers`` GDN layers back to back, each owning distinct buffers so
nothing stays cache resident across layers, as in a real model. Per layer:

  prefill: chunk_gated_delta_rule_with_conv (conv inside the chunk kernels
           where the op's size rule allows, else as its own kernel),
           or with --prefill-op split:
           causal_conv1d_fn (q/k/v split)   -> chunk_gated_delta_rule
  decode:  causal_conv1d_update             -> gated_delta_rule_decode
           (the SSM state a pool with int32 slot ids made once, as a serving
           engine passes it; --decode-state direct: the dense state= form)

Each phase is timed three ways -- conv + GDN, conv only, GDN only (on q/k/v the
conv produced beforehand) -- with the q/k L2 norm either in the conv or in the
GDN kernel. The fused prefill op takes only the L2 norm in GDN and a
``[pool, taps, dim]`` conv state, so the "l2norm in conv" row and
``--state-layout dense`` stay on the two split ops. Latency is a pass over the
layers through ``benchmarks.utils.bench_gpu_time``, two ways: the profiler span
(first kernel start to last kernel end, so it includes the launch gaps between
the small per-layer kernels) and the XPU-event elapsed time, each the median of
--iters passes. Before each timed pass a cold-L2 sweep (``--l2-flush``) leaves
the first layer's data cold; the layers inside a pass run back to back, so each
layer's dirty state is written back by the layers after it. With ``--l2-flush
clean``, ``write-back us`` is what the pass left dirty in L2 at its end, which
the next sweep pays outside the pass: the median over untimed passes after the
timed ones (``benchmarks.utils.writeback_calls``; "-" with the dirty sweep), at
most one L2 of dirty lines, not the sum over the layers. Rules:
``docs/benchmarking.md``.

The top kernels per layer are listed so the conv backend is visible: on Xe3p
the sycl-tla kernels (``ChunkConvQKVTiledKernel``, ``ConvUpdatePlainKernel``)
run only when the conv state uses vLLM's ``[pool, taps, dim]`` storage
(``--state-layout vllm``) and, for prefill, every sequence is a multiple of 64
tokens. ``--state-layout dense`` (``[pool, dim, taps]``) always takes the
native kernel, which makes it the native baseline.

Defaults are Qwen3.8-Flash-Next per card at TP4 (Hk=4, Hv=12, D=128, W=4,
36 layers).

Usage:
  python benchmarks/benchmark_gdn_layers.py
  python benchmarks/benchmark_gdn_layers.py --phase prefill --tokens 4096 8192
  python benchmarks/benchmark_gdn_layers.py --phase decode --batch-size 1 64 256
  python benchmarks/benchmark_gdn_layers.py --state-layout dense   # native conv
  python benchmarks/benchmark_gdn_layers.py --prefill-op split     # two ops
"""

import argparse
import math
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

try:
    from benchmarks.gdn_bench_common import profile_kernels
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
    from gdn_bench_common import profile_kernels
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
from deepklox.gdn_interface import (
    causal_conv1d_fn,
    causal_conv1d_update,
    chunk_gated_delta_rule,
    chunk_gated_delta_rule_with_conv,
    gated_delta_rule_decode,
    prepack_causal_conv1d_weight,
)


def make_conv_state(pool, dim, taps, layout, device):
    """Conv state viewed as [pool, dim, taps], in either storage order."""
    if layout == "vllm":
        return torch.zeros(pool, taps, dim, dtype=torch.bfloat16,
                           device=device).transpose(1, 2)
    return torch.zeros(pool, dim, taps, dtype=torch.bfloat16, device=device)


class Shape:
    def __init__(self, args):
        self.hk, self.hv, self.d, self.w = (
            args.num_k_heads, args.num_v_heads, args.head_dim, args.conv_width)
        self.dim = 2 * self.hk * self.d + self.hv * self.d

    def head_kwargs(self):
        return dict(num_q_heads=self.hk, num_k_heads=self.hk,
                    num_v_heads=self.hv, head_q_dim=self.d,
                    head_k_dim=self.d, head_v_dim=self.d)


def make_prefill_layers(s, n_layers, tokens, num_seqs, layout, device):
    layers = []
    for _ in range(n_layers):
        proj = torch.randn(tokens, s.dim, dtype=torch.bfloat16, device=device)
        w = torch.randn(s.dim, s.w, dtype=torch.bfloat16, device=device) * 0.3
        layers.append(dict(
            # vLLM's mixed_qkv view: logical [dim, T], feature-contiguous.
            x=proj.transpose(0, 1),
            # The conv weight and its tap-major copy, prepacked once at load.
            w=w, w_tm=prepack_causal_conv1d_weight(w),
            cstate=make_conv_state(num_seqs, s.dim, s.w - 1, layout, device),
            a=torch.randn(tokens, s.hv, dtype=torch.bfloat16, device=device) * 0.1,
            b=torch.randn(tokens, s.hv, dtype=torch.bfloat16, device=device),
            A_log=torch.randn(s.hv, device=device) * 0.1,
            dt_bias=torch.randn(s.hv, dtype=torch.bfloat16, device=device) * 0.1,
            out=torch.empty(tokens, s.hv, s.d, dtype=torch.bfloat16, device=device),
            st=torch.empty(num_seqs, s.hv, s.d, s.d, dtype=torch.float32,
                           device=device),
        ))
        # The fused op's gate input: vLLM's in_proj_ba output, b then a.
        layers[-1]["ba"] = torch.cat((layers[-1]["b"], layers[-1]["a"]), dim=1)
    return layers


def make_decode_layers(s, n_layers, batch, layout, state_dtype, device):
    layers = []
    for _ in range(n_layers):
        w = torch.randn(s.dim, s.w, dtype=torch.bfloat16, device=device) * 0.3
        layers.append(dict(
            x=torch.randn(batch, s.dim, dtype=torch.bfloat16, device=device),
            w=w, w_tm=prepack_causal_conv1d_weight(w),
            cstate=make_conv_state(batch, s.dim, s.w - 1, layout, device),
            a=torch.randn(batch, 1, s.hv, dtype=torch.bfloat16, device=device) * 0.1,
            b=torch.randn(batch, 1, s.hv, dtype=torch.bfloat16, device=device),
            A_log=torch.randn(s.hv, device=device) * 0.1,
            dt_bias=torch.randn(s.hv, device=device) * 0.1,
            out=torch.empty(batch, 1, s.hv, s.d, dtype=torch.bfloat16, device=device),
            st=torch.randn(batch, s.hv, s.d, s.d, dtype=state_dtype,
                           device=device) * 0.01,
        ))
    return layers


def split_plain(s, y):
    """[B, dim] plain-conv output -> contiguous [B, 1, H, D] q/k/v."""
    qd = s.hk * s.d
    q, k, v = y.split([qd, qd, s.hv * s.d], dim=-1)
    return (q.reshape(-1, 1, s.hk, s.d).contiguous(),
            k.reshape(-1, 1, s.hk, s.d).contiguous(),
            v.reshape(-1, 1, s.hv, s.d).contiguous())


def measure(tag, fn, n_layers, args):
    dev_ms = quantiles(
        bench_gpu_time(
        fn, **bench_kwargs(args, enable_profiler=True, use_xpu_graph=False)
        )
    )[0]
    elapsed = sorted(
        bench_gpu_time(fn, **bench_kwargs(args, enable_profiler=False, use_xpu_graph=False)
        ))
    writeback = writeback_median(writeback_calls(fn, args, iters=args.iters))
    # One more profiled pass, for the per-kernel breakdown only.
    kernels = profile_kernels(fn, "xpu", args.l2_flush)
    med = elapsed[len(elapsed) // 2]
    print(f"| {tag} | {dev_ms:.3f} | {dev_ms / n_layers * 1e3:.1f} | "
          f"{elapsed[0]:.3f} | {med:.3f} | {writeback_cell(writeback, '.1f')} |")
    detail = [f"      {us / n_layers:8.1f} us/layer  {k[:80]}"
              for k, us in kernels[: args.top_kernels]]
    sys.stdout.flush()
    return detail


def print_header(title):
    print(f"\n## {title}\n")
    print(
        "| case | profiler median ms | profiler us/layer | event min ms | event median ms "
        "| write-back us |"
    )
    print(
        "|------|--------------------|-------------------|--------------|-----------------"
        "|---------------|"
    )


def run_prefill(args, s, device):
    for tokens in args.tokens:
        if tokens % args.num_seqs:
            raise ValueError(f"--tokens {tokens} not divisible by --num-seqs")
        seq = tokens // args.num_seqs
        qsl = torch.arange(0, tokens + 1, seq, dtype=torch.int32, device=device)
        cu = qsl.to(torch.int64)
        # Host copies of the offsets, as vLLM passes them: the conv checks the
        # offsets from them and the fused op sizes its work from them exactly.
        qsl_cpu, cu_cpu = qsl.cpu(), cu.cpu()
        layers = make_prefill_layers(s, args.layers, tokens, args.num_seqs,
                                     args.state_layout, device)

        def conv(p, conv_norm):
            return causal_conv1d_fn(
                p["x"], p["w"], None, activation="silu", conv_states=p["cstate"],
                query_start_loc=qsl, query_start_loc_cpu=qsl_cpu,
                apply_qkv_split=True, apply_l2norm=conv_norm,
                weight_tap_major=p["w_tm"],
                **s.head_kwargs())

        def gdn(p, qkv, conv_norm):
            q, k, v = qkv
            chunk_gated_delta_rule(
                q=q, k=k, v=v, g=p["a"], beta=p["b"], scale=1.0 / math.sqrt(s.d),
                output_final_state=True, cu_seqlens=cu, cu_seqlens_cpu=cu_cpu,
                use_qk_l2norm_in_kernel=not conv_norm, output=p["out"],
                output_state=p["st"], use_fused_gdn_gating=True,
                A_log=p["A_log"], dt_bias=p["dt_bias"])

        def fused(p):
            chunk_gated_delta_rule_with_conv(
                p["x"], p["w"], p["ba"], p["A_log"], p["dt_bias"],
                p["cstate"], qsl, s.hk, s.hv, s.d, s.d,
                output=p["out"], output_state=p["st"],
                scale=1.0 / math.sqrt(s.d), query_start_loc_cpu=qsl_cpu,
                weight_tap_major=p["w_tm"])

        use_fused = args.prefill_op == "fused" and args.state_layout == "vllm"
        print_header(f"prefill: {args.layers} layers, T={tokens} "
                     f"({args.num_seqs} seq), state={args.state_layout}, "
                     f"op={'fused' if use_fused else 'split'}")
        run_cases(args, layers, conv, gdn, fused if use_fused else None)
        del layers


def run_decode(args, s, device):
    state_dtype = getattr(torch, args.state_dtype)
    for batch in args.batch_size:
        layers = make_decode_layers(s, args.layers, batch, args.state_layout,
                                    state_dtype, device)
        # Sequence b's state is row b of each layer's state in both forms.
        slots = torch.arange(batch, dtype=torch.int32, device=device)
        # A comprehension, so no loop variable keeps the last layer alive
        # while the next batch allocates.
        layers = [dict(p, ssm=dict(state=p["st"]) if args.decode_state == "direct"
                       else dict(state=None, initial_state=p["st"],
                                 initial_state_indices=slots))
                  for p in layers]

        def conv(p, conv_norm):
            if args.decode_conv == "split":
                return causal_conv1d_update(
                    p["x"], p["cstate"], p["w"], None, activation="silu",
                    apply_qkv_split=True, apply_l2norm=conv_norm,
                    weight_tap_major=p["w_tm"], **s.head_kwargs())
            y = causal_conv1d_update(
                p["x"], p["cstate"], p["w"], None, activation="silu",
                apply_l2norm=conv_norm, weight_tap_major=p["w_tm"],
                **s.head_kwargs())
            return split_plain(s, y)

        def gdn(p, qkv, conv_norm):
            q, k, v = (t.reshape(t.size(0), 1, t.size(-2), t.size(-1)) for t in qkv)
            gated_delta_rule_decode(
                q=q, k=k, v=v, **p["ssm"], A_log=p["A_log"], a=p["a"],
                dt_bias=p["dt_bias"], b=p["b"], scale=1.0 / math.sqrt(s.d),
                output=p["out"], use_qk_l2norm=not conv_norm)

        print_header(f"decode: {args.layers} layers, B={batch}, "
                     f"state={args.state_layout}, conv={args.decode_conv}, "
                     f"ssm={args.state_dtype} {args.decode_state}")
        run_cases(args, layers, conv, gdn)
        del layers


def run_cases(args, layers, conv, gdn, fused=None):
    """``fused(p)``, when given, runs one layer's conv + GDN as one op; it
    replaces the two split ops in the "l2norm in GDN" full row."""
    n = len(layers)
    norms = {"conv": (True,), "gdn": (False,), "both": (False, True)}[args.l2norm]
    details = []
    for conv_norm in norms:
        where = "l2norm in conv" if conv_norm else "l2norm in GDN"

        one_op = fused is not None and not conv_norm

        def full():
            for p in layers:
                if one_op:
                    fused(p)
                else:
                    gdn(p, conv(p, conv_norm), conv_norm)

        def conv_only():
            for p in layers:
                conv(p, conv_norm)

        pre = [conv(p, conv_norm) for p in layers]
        torch.xpu.synchronize()

        def gdn_only():
            for p, qkv in zip(layers, pre):
                gdn(p, qkv, conv_norm)

        full_tag = "conv + GDN fused" if one_op else "conv + GDN"
        for tag, fn in ((f"{full_tag}, {where}", full),
                        (f"conv only, {where}", conv_only),
                        (f"GDN only, {where}", gdn_only)):
            details.append((tag, measure(tag, fn, n, args)))
        pre = None  # release the q/k/v of this layout before the next
    if args.top_kernels:
        print("\nTop kernels (device time per layer):")
        for tag, lines in details:
            print(f"  {tag}")
            print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--phase", choices=("prefill", "decode", "both"),
                        default="both")
    parser.add_argument("--layers", type=int, default=36)
    parser.add_argument("--num-k-heads", type=int, default=4)
    parser.add_argument("--num-v-heads", type=int, default=12)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--conv-width", type=int, default=4)
    parser.add_argument("--tokens", type=int, nargs="+", default=[4096],
                        help="prefill total tokens")
    parser.add_argument("--num-seqs", type=int, default=1,
                        help="prefill sequences, equal length")
    parser.add_argument("--batch-size", type=int, nargs="+",
                        default=[1, 64, 256], help="decode batch sizes")
    parser.add_argument("--state-layout", choices=("vllm", "dense"),
                        default="vllm",
                        help="conv state storage: vllm [pool, taps, dim] or "
                        "dense [pool, dim, taps]")
    parser.add_argument("--decode-conv", choices=("plain", "split"),
                        default="plain",
                        help="decode conv output: plain [B, dim] (+ split "
                        "copies) or the fused q/k/v split")
    parser.add_argument("--prefill-op", choices=("fused", "split"),
                        default="fused",
                        help="prefill conv + GDN: one chunk_gated_delta_rule_"
                        "with_conv call, or causal_conv1d_fn then "
                        "chunk_gated_delta_rule")
    parser.add_argument("--state-dtype", choices=("float32", "bfloat16"),
                        default="float32", help="decode SSM state dtype")
    parser.add_argument("--decode-state", choices=("pool", "direct"),
                        default="pool",
                        help="decode SSM state: a pool with int32 slot ids "
                        "made once, or the dense state= form")
    parser.add_argument("--l2norm", choices=("conv", "gdn", "both"),
                        default="both", help="where the q/k L2 norm runs")
    add_bench_args(parser, warmup=3, iters=20)
    parser.add_argument("--top-kernels", type=int, default=8)
    args = parser.parse_args()

    torch.manual_seed(0)
    device = torch.device("xpu")
    s = Shape(args)
    print(f"{torch.xpu.get_device_name(0)}: Hk={s.hk} Hv={s.hv} D={s.d} "
          f"W={s.w} dim={s.dim}")
    print(bench_mode_line(args))
    if args.phase in ("prefill", "both"):
        run_prefill(args, s, device)
    if args.phase in ("decode", "both"):
        run_decode(args, s, device)


if __name__ == "__main__":
    main()
