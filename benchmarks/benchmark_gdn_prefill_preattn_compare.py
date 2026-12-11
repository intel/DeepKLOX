# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Compare the GDN prefill pre-attention pipeline: deepklox vs vLLM Triton.

Both pipelines produce the same five outputs (l2-normalized q/k, v, g, beta)
from the same inputs using two kernel launches, so the comparison is
apples-to-apples:

  * dk:     causal_conv1d_fn (conv + SiLU + split + q/k L2norm)
            + fused_gdn_gating (g, beta)
  * triton: causal_conv1d_fn (conv + SiLU)
            + fused_post_conv_prep (split + q/k L2norm + gating)

When vLLM (and its Triton kernels) are not importable, only the dk numbers are
reported and the Triton columns show ``N/A``.

Latency is each pipeline call's device time through
``benchmarks.utils.bench_gpu_time`` (``--timer profiler`` by default: the span
of the kernels it launches), the median of --iters calls, each after a cold-L2
sweep (``--l2-flush``). With ``--l2-flush clean`` the write-back column is what a
dk pipeline call left dirty in L2 (the median over untimed calls after the timed
ones); "-" with the dirty sweep. Rules: ``docs/benchmarking.md``.

Examples:
  python benchmarks/benchmark_gdn_prefill_preattn_compare.py
  python benchmarks/benchmark_gdn_prefill_preattn_compare.py --tokens 4096 \
      --batch-size 1 --num-q-heads 16 --num-k-heads 16 --num-v-heads 32 \
      --head-q-dim 128 --head-k-dim 128 --head-v-dim 128 --conv-width 4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from deepklox.gdn_interface import causal_conv1d_fn, fused_gdn_gating

try:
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

try:
    from benchmarks.benchmark_gdn_conv1d import (
        HEAD_CONFIGS,
        PREFILL_TOKENS,
        channel_dim,
        make_state_inputs,
    )
except ModuleNotFoundError:
    from benchmark_gdn_conv1d import (
        HEAD_CONFIGS,
        PREFILL_TOKENS,
        channel_dim,
        make_state_inputs,
    )


def _load_triton_ops():
    """Lazily import the vLLM Triton/FLA GDN prefill ops.

    Returns ``(triton_causal_conv1d_fn, fused_post_conv_prep)`` or ``None`` when
    vLLM (and its Triton kernels) are not importable in this environment.
    """
    try:
        from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
            causal_conv1d_fn as triton_causal_conv1d_fn,
        )
        from vllm.third_party.flash_linear_attention.ops.fused_gdn_prefill_post_conv import (  # noqa: E501
            fused_post_conv_prep,
        )
    except Exception as exc:  # noqa: BLE001 - report and disable gracefully
        print(f"[compare] Triton GDN ops unavailable, skipping: {exc}")
        return None
    return triton_causal_conv1d_fn, fused_post_conv_prep


def benchmark_prefill_compare(
    batch_size: int,
    tokens: int,
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    head_q_dim: int,
    head_k_dim: int,
    head_v_dim: int,
    conv_width: int,
    dtype: torch.dtype,
    activation: str | None,
    with_bias: bool,
    state_mode: str,
    bench_args: argparse.Namespace,
    triton_ops,
    channel_last: bool = True,
) -> tuple[float, float | None, float | None]:
    """Benchmark the full prefill pre-attention pipeline for dk vs Triton:
    (dk median ms, dk median write-back us or None, Triton median ms or None).

    L2norm is forced on for the dk conv so both paths do identical work.
    """
    # q and k must share dim for the fused_post_conv_prep qkv_dim contract
    # (2*H*K + HV*V); this always holds for GDN (num_q==num_k, dq==dk).
    if num_q_heads * head_q_dim != num_k_heads * head_k_dim:
        raise ValueError(
            "compare mode requires num_q_heads*head_q_dim == "
            "num_k_heads*head_k_dim (GDN q/k symmetry)"
        )

    dim = channel_dim(
        num_q_heads, num_k_heads, num_v_heads, head_q_dim, head_k_dim, head_v_dim
    )
    total_tokens = batch_size * tokens
    # The kernel always sees logical shape [dim, total_tokens] (conv1d
    # semantics). ``channel_last`` selects the physical layout:
    #   * True (default) -> feature-contiguous view: physically token-major
    #     [tokens, dim] (strides [1, dim]), i.e. mixed_qkv.transpose(0, 1) as
    #     vLLM produces it in _forward_core; adjacent channels are contiguous.
    #   * False -> contiguous channel-major [dim, tokens] (strides [tokens, 1]);
    #     one channel's tokens are contiguous.
    if channel_last:
        x = torch.randn(
            total_tokens, dim, dtype=dtype, device="xpu"
        ).transpose(0, 1)
    else:
        x = torch.randn(dim, total_tokens, dtype=dtype, device="xpu")
    weight = torch.randn(dim, conv_width, dtype=dtype, device="xpu")
    bias = torch.randn(dim, dtype=dtype, device="xpu") if with_bias else None
    state, indices = make_state_inputs(
        batch_size, dim, conv_width, dtype, state_mode
    )
    has_initial_state = None
    if state is not None:
        has_initial_state = torch.ones(batch_size, dtype=torch.bool, device="xpu")
    query_start_loc = torch.arange(
        0, total_tokens + 1, tokens, dtype=torch.int32, device="xpu"
    )

    # Shared gating inputs (a/b bypass the conv; fed raw to the gating kernel).
    A_log = torch.randn(num_v_heads, dtype=torch.float32, device="xpu")
    dt_bias = torch.randn(num_v_heads, dtype=torch.float32, device="xpu")
    a = torch.randn(total_tokens, num_v_heads, dtype=dtype, device="xpu")
    b = torch.randn(total_tokens, num_v_heads, dtype=dtype, device="xpu")

    def dk_fn():
        q, k, v = causal_conv1d_fn(
            x=x,
            weight=weight,
            bias=bias,
            activation=activation,
            conv_states=state,
            cache_indices=indices,
            has_initial_state=has_initial_state,
            query_start_loc=query_start_loc,
            num_q_heads=num_q_heads,
            num_k_heads=num_k_heads,
            num_v_heads=num_v_heads,
            head_q_dim=head_q_dim,
            head_k_dim=head_k_dim,
            head_v_dim=head_v_dim,
            apply_qkv_split=True,
            apply_l2norm=True,
        )
        g, beta = fused_gdn_gating(A_log, a, b, dt_bias)
        return q, k, v, g, beta

    dk_median = quantiles(bench_gpu_time(dk_fn, **bench_kwargs(bench_args)))[0]
    dk_writeback = writeback_median(
        writeback_calls(dk_fn, bench_args, iters=bench_args.iters)
    )

    if triton_ops is None:
        return dk_median, dk_writeback, None

    triton_causal_conv1d_fn, fused_post_conv_prep = triton_ops
    # Triton conv needs a state tensor; reuse the dk pool (or allocate one).
    triton_state = state
    if triton_state is None:
        triton_state = torch.zeros(
            batch_size, dim, conv_width - 1, dtype=dtype, device="xpu"
        )

    def triton_fn():
        conv_out = triton_causal_conv1d_fn(
            x,
            weight,
            bias,
            triton_state,
            query_start_loc,
            cache_indices=indices,
            has_initial_state=has_initial_state,
            activation=activation or None,
        ).transpose(0, 1)
        q, k, v, g, beta = fused_post_conv_prep(
            conv_output=conv_out,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            num_k_heads=num_k_heads,
            head_k_dim=head_k_dim,
            head_v_dim=head_v_dim,
            apply_l2norm=True,
            output_g_exp=False,
        )
        return q, k, v, g, beta

    triton_median = quantiles(bench_gpu_time(
        triton_fn, **bench_kwargs(bench_args)))[0]
    return dk_median, dk_writeback, triton_median


def print_compare_header() -> None:
    print("\n## GDN prefill pre-attention pipeline: dk vs Triton\n")
    print(
        "dk = causal_conv1d_fn (conv+SiLU+split+L2norm) + fused_gdn_gating; "
        "triton = causal_conv1d_fn (conv+SiLU) + fused_post_conv_prep "
        "(split+L2norm+gating)\n"
    )
    print(
        "| batch | tokens/seq | h_q | h_k | h_v | dq | dk | dv | W | "
        "dk (us) | dk write-back (us) | triton (us) | speedup (triton/dk) |"
    )
    print(
        "|-------|------------|-----|-----|-----|----|----|----|---|"
        "---------|--------------------|-------------|---------------------|"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--tokens", type=int, default=None, help="tokens per sequence")
    parser.add_argument("--num-q-heads", type=int, default=None)
    parser.add_argument("--num-k-heads", type=int, default=None)
    parser.add_argument("--num-v-heads", type=int, default=None)
    parser.add_argument("--head-q-dim", type=int, default=None)
    parser.add_argument("--head-k-dim", type=int, default=None)
    parser.add_argument("--head-v-dim", type=int, default=None)
    parser.add_argument("--conv-width", type=int, default=None)
    parser.add_argument(
        "--dtype", choices=("float32", "float16", "bfloat16"), default="bfloat16"
    )
    parser.add_argument(
        "--activation", choices=("none", "silu", "swish"), default="silu"
    )
    parser.add_argument("--no-bias", action="store_true")
    parser.add_argument(
        "--state-mode", choices=("none", "direct", "pool"), default="pool"
    )
    parser.add_argument(
        "--channel-major",
        action="store_true",
        help="feed the conv a contiguous [dim, tokens] tensor instead of the "
        "default feature-contiguous [tokens, dim].transpose(0, 1) view that "
        "vLLM passes as mixed_qkv",
    )
    add_bench_args(parser, warmup=10, iters=20)
    parser.set_defaults(timer="profiler")
    args = parser.parse_args()

    if not torch.xpu.is_available():
        raise RuntimeError("XPU device is required")
    if args.batch_size is not None and args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if args.tokens is not None and args.tokens <= 0:
        raise ValueError("--tokens must be positive")
    if args.conv_width is not None and not 2 <= args.conv_width <= 16:
        raise ValueError("--conv-width must be in [2, 16]")

    dtype = getattr(torch, args.dtype)
    activation = None if args.activation == "none" else args.activation
    with_bias = not args.no_bias
    shape_override = any(
        value is not None
        for value in (
            args.batch_size,
            args.tokens,
            args.num_q_heads,
            args.num_k_heads,
            args.num_v_heads,
            args.head_q_dim,
            args.head_k_dim,
            args.head_v_dim,
            args.conv_width,
        )
    )

    if shape_override:
        cases = [
            (
                args.batch_size if args.batch_size is not None else 1,
                args.tokens if args.tokens is not None else 4096,
                args.num_q_heads if args.num_q_heads is not None else 16,
                args.num_k_heads if args.num_k_heads is not None else 16,
                args.num_v_heads if args.num_v_heads is not None else 32,
                args.head_q_dim if args.head_q_dim is not None else 128,
                args.head_k_dim if args.head_k_dim is not None else 128,
                args.head_v_dim if args.head_v_dim is not None else 128,
                args.conv_width if args.conv_width is not None else 4,
            )
        ]
    else:
        cases = [
            (1, tokens, nq, nk, nv, d, d, d, 4)
            for nq, nk, nv, d, _ in HEAD_CONFIGS
            for tokens in PREFILL_TOKENS
        ]

    triton_ops = _load_triton_ops()
    channel_last = not args.channel_major
    layout = "channel-major (contiguous)" if args.channel_major \
        else "channel-last (feature-contiguous)"
    print(f"\ninput layout: {layout}")
    print(bench_mode_line(args))
    print_compare_header()
    for batch, tokens, nq, nk, nv, dq, dk, dv, width in cases:
        dk_median, dk_writeback, triton_median = benchmark_prefill_compare(
            batch,
            tokens,
            nq,
            nk,
            nv,
            dq,
            dk,
            dv,
            width,
            dtype,
            activation,
            with_bias,
            args.state_mode,
            args,
            triton_ops,
            channel_last,
        )
        if triton_median is None:
            tri_cell = "N/A"
            speedup_cell = "N/A"
        else:
            tri_cell = f"{triton_median * 1e3:.3f}"
            speedup_cell = f"{triton_median / dk_median:.2f}x"
        print(
            f"| {batch} | {tokens} | {nq} | {nk} | {nv} | {dq} | {dk} "
            f"| {dv} | {width} | {dk_median * 1e3:.3f} "
            f"| {writeback_cell(dk_writeback, '.3f')} "
            f"| {tri_cell} | {speedup_cell} |"
        )
        torch.xpu.empty_cache()


if __name__ == "__main__":
    main()
