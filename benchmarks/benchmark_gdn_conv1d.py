# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Benchmark the fused GDN causal Conv1d prefill and update kernels.

Latency is the device time of each call through ``benchmarks.utils.bench_gpu_time``
(``--timer profiler`` by default: the span of the kernels the call launches, so
host launch overhead is excluded), after a cold-L2 sweep (``--l2-flush``). With
``--l2-flush clean``, ``Write-back (us)`` is what a call left dirty in L2 (the
median over untimed calls after the timed ones); "-" with the dirty sweep. The
reported FLOPs, bandwidth, and arithmetic intensity use an algorithmic roofline
model. Use the shape arguments to run one case for external profiling.

Examples:
  python benchmarks/benchmark_gdn_conv1d.py
  python benchmarks/benchmark_gdn_conv1d.py --op prefill --tokens 4096 \
      --batch-size 1 --num-q-heads 16 --num-k-heads 16 --num-v-heads 32 \
      --head-q-dim 128 --head-k-dim 128 --head-v-dim 128 --conv-width 4
  python benchmarks/benchmark_gdn_conv1d.py --op update --batch-size 16 \
      --tokens 1 --state-mode pool --warmup 10 --iters 100
  python benchmarks/benchmark_gdn_conv1d.py --backend triton --op prefill \
      --channel-major --tokens 4096
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

try:
    from benchmarks.utils import (
        add_bench_args,
        bench_gpu_time,
        bench_kwargs,
        bench_mode_line,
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
        writeback_calls,
        writeback_cell,
        writeback_median,
    )
from deepklox.gdn_interface import (
    _prefill_backend,
    causal_conv1d_fn,
    causal_conv1d_update,
    prepack_causal_conv1d_weight,
)


_BENCH_ARGS = None  # the --l2-flush / --timer options, set by main()


def kernel_mean_ms(fn, warmup_iters: int, repeat_iters: int) -> tuple[float, float | None]:
    """(Mean device time per call in ms through bench_gpu_time, median write-back
    per call in us or None). The profiler span is the default timer: an event pair
    around each call carries a fixed launch cost that hides these microsecond
    kernels. A count of 0 sizes from time. The write-back is measured with
    --l2-flush clean only (benchmarks/utils.py writeback_calls)."""
    counts = dict(dry_run_iters=warmup_iters or None, repeat_iters=repeat_iters or None)
    kw = dict(enable_profiler=True, **counts)
    if _BENCH_ARGS is not None:
        kw = bench_kwargs(_BENCH_ARGS, **counts)
    times = bench_gpu_time(fn, **kw)
    writeback = []
    if _BENCH_ARGS is not None:
        writeback = writeback_calls(fn, _BENCH_ARGS, iters=repeat_iters)
    return sum(times) / len(times), writeback_median(writeback)


# (num_q_heads, num_k_heads, num_v_heads, head_dim, label)
HEAD_CONFIGS = [
    (16, 16, 32, 128, "35B/9B/4B TP1"),
    (16, 16, 16, 128, "2B/0.8B TP1"),
]
PREFILL_TOKENS = (2048, 4096, 8192)
UPDATE_BATCH_SIZES = (1, 4, 16, 64)


def channel_dim(
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    head_q_dim: int,
    head_k_dim: int,
    head_v_dim: int,
) -> int:
    return (
        num_q_heads * head_q_dim + num_k_heads * head_k_dim + num_v_heads * head_v_dim
    )


def workload_metrics(
    batch_size: int,
    tokens: int,
    dim: int,
    conv_width: int,
    element_size: int,
    with_bias: bool,
    with_state: bool,
    latency_ms: float,
) -> tuple[float, float, float]:
    """Return TFLOPS, algorithmic bandwidth, and arithmetic intensity."""
    total_tokens = batch_size * tokens
    # W multiplies and approximately W adds per output channel.
    flops = 2.0 * total_tokens * dim * conv_width
    bytes_moved = (
        total_tokens * dim * element_size  # x
        + dim * conv_width * element_size  # weight
        + (dim * element_size if with_bias else 0)
        + total_tokens * dim * element_size  # q/k/v outputs
    )
    if with_state:
        # Algorithmic lower bound: initial history read and final history write.
        bytes_moved += 2 * batch_size * dim * (conv_width - 1) * element_size

    latency_s = latency_ms / 1e3
    return (
        flops / latency_s / 1e12,
        bytes_moved / latency_s / 1e9,
        flops / bytes_moved,
    )


def make_state_inputs(
    batch_size: int,
    dim: int,
    conv_width: int,
    dtype: torch.dtype,
    state_mode: str,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if state_mode == "none":
        return None, None
    pool_size = batch_size if state_mode == "direct" else max(2 * batch_size, 1)
    # Logical [pool, dim, W - 1] over tap-major storage (channel stride 1), the
    # vLLM conv-state layout, which Xe3p requires.
    state = torch.randn(
        pool_size, conv_width - 1, dim, dtype=dtype, device="xpu"
    ).transpose(1, 2)
    indices = None
    if state_mode == "pool":
        indices = torch.arange(batch_size - 1, -1, -1, dtype=torch.int32, device="xpu")
    return state, indices


def benchmark_prefill(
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
    apply_l2norm: bool,
    apply_qkv_split: bool,
    state_mode: str,
    warmup: int,
    iters: int,
    channel_last: bool = True,
) -> tuple[float, float | None]:
    dim = channel_dim(
        num_q_heads,
        num_k_heads,
        num_v_heads,
        head_q_dim,
        head_k_dim,
        head_v_dim,
    )
    total_tokens = batch_size * tokens
    # The kernel always sees logical shape [dim, total_tokens] (conv1d
    # semantics). ``channel_last`` selects the physical layout:
    #   * False -> contiguous channel-major [dim, tokens] (strides [tokens, 1]);
    #     one channel's tokens are contiguous.
    #   * True  -> feature-contiguous view: physically token-major
    #     [tokens, dim] (strides [1, dim]), i.e. mixed_qkv.transpose(0, 1) as
    #     vLLM produces it; adjacent channels are contiguous.
    if channel_last:
        x = torch.randn(total_tokens, dim, dtype=dtype, device="xpu").transpose(0, 1)
    else:
        x = torch.randn(dim, total_tokens, dtype=dtype, device="xpu")
    weight = torch.randn(dim, conv_width, dtype=dtype, device="xpu")
    # Prepacked once, as a production caller does, so the per-call [W, dim]
    # transpose is not counted in the kernel time.
    weight_tap_major = prepack_causal_conv1d_weight(weight)
    bias = torch.randn(dim, dtype=dtype, device="xpu") if with_bias else None
    state, indices = make_state_inputs(batch_size, dim, conv_width, dtype, state_mode)
    has_initial_state = None
    if state is not None:
        has_initial_state = torch.ones(batch_size, dtype=torch.bool, device="xpu")
    query_start_loc = torch.arange(
        0,
        total_tokens + 1,
        tokens,
        dtype=torch.int32,
        device="xpu",
    )

    def fn():
        return causal_conv1d_fn(
            x=x,
            weight=weight,
            weight_tap_major=weight_tap_major,
            bias=bias,
            activation=activation,
            conv_states=state,
            cache_indices=indices,
            has_initial_state=has_initial_state,
            query_start_loc=query_start_loc,
            apply_qkv_split=apply_qkv_split,
            num_q_heads=num_q_heads,
            num_k_heads=num_k_heads,
            num_v_heads=num_v_heads,
            head_q_dim=head_q_dim,
            head_k_dim=head_k_dim,
            head_v_dim=head_v_dim,
            apply_l2norm=apply_l2norm,
        )

    return kernel_mean_ms(fn, warmup_iters=warmup, repeat_iters=iters)


def benchmark_update(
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
    apply_l2norm: bool,
    apply_qkv_split: bool,
    state_mode: str,
    warmup: int,
    iters: int,
) -> tuple[float, float | None]:
    if state_mode == "none":
        raise ValueError("causal_conv1d_update requires --state-mode direct or pool")
    dim = channel_dim(
        num_q_heads,
        num_k_heads,
        num_v_heads,
        head_q_dim,
        head_k_dim,
        head_v_dim,
    )
    x_shape = (batch_size, dim) if tokens == 1 else (batch_size, tokens, dim)
    x = torch.randn(x_shape, dtype=dtype, device="xpu")
    weight = torch.randn(dim, conv_width, dtype=dtype, device="xpu")
    # Prepacked once, as a production caller does, so the per-call [W, dim]
    # transpose is not counted in the kernel time.
    weight_tap_major = prepack_causal_conv1d_weight(weight)
    bias = torch.randn(dim, dtype=dtype, device="xpu") if with_bias else None
    state, indices = make_state_inputs(batch_size, dim, conv_width, dtype, state_mode)
    assert state is not None

    def fn():
        return causal_conv1d_update(
            x=x,
            conv_state=state,
            weight=weight,
            weight_tap_major=weight_tap_major,
            bias=bias,
            activation=activation,
            conv_state_indices=indices,
            apply_qkv_split=apply_qkv_split,
            num_q_heads=num_q_heads,
            num_k_heads=num_k_heads,
            num_v_heads=num_v_heads,
            head_q_dim=head_q_dim,
            head_k_dim=head_k_dim,
            head_v_dim=head_v_dim,
            apply_l2norm=apply_l2norm,
        )

    return kernel_mean_ms(fn, warmup_iters=warmup, repeat_iters=iters)


def _load_triton_kernels():
    """Import vLLM's reference Triton causal-conv1d kernels (lazy)."""
    try:
        from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
            causal_conv1d_fn as triton_causal_conv1d_fn,
            causal_conv1d_update as triton_causal_conv1d_update,
        )
    except ImportError as e:
        raise RuntimeError(
            "--backend triton requires vLLM to be installed "
            "(vllm.model_executor.layers.mamba.ops.causal_conv1d). "
            "Install vLLM or use --backend deepklox."
        ) from e

    return triton_causal_conv1d_fn, triton_causal_conv1d_update


def benchmark_prefill_triton(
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
    apply_l2norm: bool,
    apply_qkv_split: bool,
    state_mode: str,
    warmup: int,
    iters: int,
    channel_last: bool = True,
) -> tuple[float, float | None]:
    """vLLM Triton ``causal_conv1d_fn`` (conv + activation only; no fused
    split/L2norm -- ``apply_l2norm``/``apply_qkv_split`` are ignored)."""
    triton_fn, _ = _load_triton_kernels()
    dim = channel_dim(
        num_q_heads, num_k_heads, num_v_heads, head_q_dim, head_k_dim, head_v_dim
    )
    total_tokens = batch_size * tokens
    if channel_last:
        x = torch.randn(total_tokens, dim, dtype=dtype, device="xpu").transpose(0, 1)
    else:
        x = torch.randn(dim, total_tokens, dtype=dtype, device="xpu")
    weight = torch.randn(dim, conv_width, dtype=dtype, device="xpu")
    bias = torch.randn(dim, dtype=dtype, device="xpu") if with_bias else None
    # The Triton kernel always requires a conv_states cache.
    pool_size = batch_size if state_mode != "pool" else max(2 * batch_size, 1)
    conv_states = torch.randn(pool_size, dim, conv_width - 1, dtype=dtype, device="xpu")
    cache_indices = None
    has_initial_state = None
    if state_mode == "pool":
        cache_indices = torch.arange(
            batch_size - 1, -1, -1, dtype=torch.int32, device="xpu"
        )
    if state_mode != "none":
        has_initial_state = torch.ones(batch_size, dtype=torch.bool, device="xpu")
    query_start_loc = torch.arange(
        0, total_tokens + 1, tokens, dtype=torch.int32, device="xpu"
    )

    def fn():
        return triton_fn(
            x,
            weight,
            bias,
            conv_states,
            query_start_loc,
            cache_indices=cache_indices,
            has_initial_state=has_initial_state,
            activation=activation,
        )

    return kernel_mean_ms(fn, warmup_iters=warmup, repeat_iters=iters)


def benchmark_update_triton(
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
    apply_l2norm: bool,
    apply_qkv_split: bool,
    state_mode: str,
    warmup: int,
    iters: int,
) -> tuple[float, float | None]:
    """vLLM Triton ``causal_conv1d_update`` (conv + activation only; no fused
    split/L2norm -- ``apply_l2norm``/``apply_qkv_split`` are ignored)."""
    if state_mode == "none":
        raise ValueError("causal_conv1d_update requires --state-mode direct or pool")
    _, triton_update = _load_triton_kernels()
    dim = channel_dim(
        num_q_heads, num_k_heads, num_v_heads, head_q_dim, head_k_dim, head_v_dim
    )
    # Triton update expects [batch, dim] (single token) or [batch, dim, seqlen].
    x_shape = (batch_size, dim) if tokens == 1 else (batch_size, dim, tokens)
    x = torch.randn(x_shape, dtype=dtype, device="xpu")
    weight = torch.randn(dim, conv_width, dtype=dtype, device="xpu")
    bias = torch.randn(dim, dtype=dtype, device="xpu") if with_bias else None
    pool_size = batch_size if state_mode == "direct" else max(2 * batch_size, 1)
    conv_state = torch.randn(pool_size, dim, conv_width - 1, dtype=dtype, device="xpu")
    conv_state_indices = None
    if state_mode == "pool":
        conv_state_indices = torch.arange(
            batch_size - 1, -1, -1, dtype=torch.int32, device="xpu"
        )

    def fn():
        return triton_update(
            x,
            conv_state,
            weight,
            bias=bias,
            activation=activation,
            conv_state_indices=conv_state_indices,
            # Disable null-block skipping so slot 0 is still processed
            # (NULL_BLOCK_ID defaults to 0 and would skip our reversed indices).
            null_block_id=-1,
        )

    return kernel_mean_ms(fn, warmup_iters=warmup, repeat_iters=iters)


def print_header(op: str, fusion_label: str, backend: str) -> None:
    print(f"\n## GDN causal Conv1d {op} \u2014 {backend} \u2014 {fusion_label}\n")
    print(
        "| batch | tokens/seq | h_q | h_k | h_v | dq | dk | dv | W | "
        "Latency (us) | Write-back (us) | TFLOPS | BW (GB/s) | "
        "AI (FLOP/byte) |"
    )
    print(
        "|-------|------------|-----|-----|-----|----|----|----|---|"
        "--------------|-----------------|--------|-----------|"
        "-----------------|"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--op", choices=("prefill", "update", "all"), default="all")
    parser.add_argument(
        "--backend",
        choices=("deepklox", "triton"),
        default="deepklox",
        help="which conv1d implementation to bench: 'deepklox' (fused XPU "
        "kernel) or 'triton' (vLLM reference causal_conv1d Triton kernel). "
        "The Triton kernel is conv+activation only, so it is benched in the "
        "'without fusion' table only (split/L2norm are not supported).",
    )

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
        "--fusion",
        choices=("both", "on", "off"),
        default="both",
        help="which fusion mode(s) to bench, each in its own table: 'on' = "
        "with fusion (per-head q/k/v split + q/k L2norm fused into the "
        "kernel, returns q, k, v), 'off' = without fusion (single conv-output "
        "tensor, no split, no L2norm), 'both' (default) benches each in a "
        "separate table",
    )
    parser.add_argument(
        "--channel-major",
        action="store_true",
        help="feed prefill a contiguous [dim, tokens] tensor instead of the "
        "default feature-contiguous [tokens, dim].transpose(0, 1) view that "
        "vLLM passes as mixed_qkv",
    )
    parser.add_argument(
        "--state-mode", choices=("none", "direct", "pool"), default="pool"
    )
    add_bench_args(parser, warmup=10, iters=100)
    parser.set_defaults(timer="profiler")
    args = parser.parse_args()
    global _BENCH_ARGS
    _BENCH_ARGS = args
    print(bench_mode_line(args))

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

    operations = ("prefill", "update") if args.op == "all" else (args.op,)
    # Each fusion mode is (apply_qkv_split, apply_l2norm, label) and is
    # reported in its own table.
    if args.fusion == "both":
        fusion_modes = (
            (True, True, "with fusion (split + l2norm)"),
            (False, False, "without fusion"),
        )
    elif args.fusion == "on":
        fusion_modes = ((True, True, "with fusion (split + l2norm)"),)
    else:
        fusion_modes = ((False, False, "without fusion"),)
    for op in operations:
        if shape_override:
            cases = [
                (
                    args.batch_size if args.batch_size is not None else 1,
                    args.tokens
                    if args.tokens is not None
                    else (4096 if op == "prefill" else 1),
                    args.num_q_heads if args.num_q_heads is not None else 16,
                    args.num_k_heads if args.num_k_heads is not None else 16,
                    args.num_v_heads if args.num_v_heads is not None else 32,
                    args.head_q_dim if args.head_q_dim is not None else 128,
                    args.head_k_dim if args.head_k_dim is not None else 128,
                    args.head_v_dim if args.head_v_dim is not None else 128,
                    args.conv_width if args.conv_width is not None else 4,
                )
            ]
        elif op == "prefill":
            cases = [
                (1, tokens, nq, nk, nv, d, d, d, 4)
                for nq, nk, nv, d, _ in HEAD_CONFIGS
                for tokens in PREFILL_TOKENS
            ]
        else:
            cases = [
                (batch, 1, nq, nk, nv, d, d, d, 4)
                for nq, nk, nv, d, _ in HEAD_CONFIGS
                for batch in UPDATE_BATCH_SIZES
            ]

        channel_last = not args.channel_major
        if op == "prefill":
            layout = (
                "channel-major (contiguous)"
                if args.channel_major
                else "channel-last (feature-contiguous)"
            )
            print(f"\ninput layout: {layout}")
        if args.backend == "triton":
            bench = (
                benchmark_prefill_triton if op == "prefill" else benchmark_update_triton
            )
        else:
            bench = benchmark_prefill if op == "prefill" else benchmark_update
        extra = {"channel_last": channel_last} if op == "prefill" else {}
        for apply_qkv_split, apply_l2norm, fusion_label in fusion_modes:
            if args.backend == "triton" and (apply_qkv_split or apply_l2norm):
                print(
                    f"\n[skip] backend=triton does not support fused "
                    f"'{fusion_label}' (conv+activation only)"
                )
                continue
            if (
                args.backend == "deepklox"
                and op == "prefill"
                and not apply_qkv_split
                and _prefill_backend() == "xe3p"
            ):
                print(
                    f"\n[skip] Xe3p causal_conv1d_fn requires apply_qkv_split; "
                    f"no '{fusion_label}' prefill path"
                )
                continue
            print_header(op, fusion_label, args.backend)
            for batch, tokens, nq, nk, nv, dq, dk, dv, width in cases:
                mean_ms, writeback_us = bench(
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
                    apply_l2norm,
                    apply_qkv_split,
                    args.state_mode,
                    args.warmup,
                    args.iters,
                    **extra,
                )
                dim = channel_dim(nq, nk, nv, dq, dk, dv)
                tflops, bandwidth, intensity = workload_metrics(
                    batch,
                    tokens,
                    dim,
                    width,
                    torch.empty((), dtype=dtype).element_size(),
                    with_bias,
                    args.state_mode != "none",
                    mean_ms,
                )
                print(
                    f"| {batch} | {tokens} | {nq} | {nk} | {nv} | {dq} | {dk} "
                    f"| {dv} | {width} "
                    f"| {mean_ms * 1e3:.3f} | {writeback_cell(writeback_us, '.3f')} "
                    f"| {tflops:.6f} "
                    f"| {bandwidth:.3f} | {intensity:.3f} |"
                )
                torch.xpu.empty_cache()


if __name__ == "__main__":
    main()
