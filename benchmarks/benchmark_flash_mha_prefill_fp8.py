# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Benchmark XE3 full-FP8 MHA prefill with model-derived attention cases.

Examples:
    python benchmarks/benchmark_flash_mha_prefill_fp8.py
    python benchmarks/benchmark_flash_mha_prefill_fp8.py --model hy3-fp8-tp2
    python benchmarks/benchmark_flash_mha_prefill_fp8.py --model custom \
        --seq-lens 2048 --batch-size 1 --num-attention-heads 32 \
        --num-key-value-heads 4 --head-dim 128 \
        --q-quant-type per_token_per_head --kv-quant-type per_tensor
"""

import argparse
import csv
import gc
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

from deepklox import flash_attn_varlen_func

try:
    from benchmarks.regression import reporter
    from benchmarks.utils import (
        add_bench_args,
        bench_gpu_time,
        bench_kwargs,
        bench_mode_line
    )
except ModuleNotFoundError:
    from regression import reporter
    from utils import add_bench_args, bench_gpu_time, bench_kwargs, bench_mode_line

FP8_QUANT_RANGE = 200.0
MIN_DESCALE = 1e-6
DTYPE_BY_NAME = {
    "float8_e4m3fn": torch.float8_e4m3fn,
    "float8_e5m2": torch.float8_e5m2,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


@dataclass(frozen=True)
class Fp8AttnConfig:
    q_quant_type: str  # per_tensor or per_token_per_head
    kv_quant_type: str  # per_tensor
    batch_size: int
    seq_len: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    q_dtype: torch.dtype = torch.float8_e4m3fn
    kv_dtype: torch.dtype = torch.float8_e4m3fn
    output_dtype: torch.dtype = torch.bfloat16
    page_size: int = 64
    causal: bool = True
    fast_exp: bool = False


# Hy3-FP8 source shape is Hq=64, Hkv=8, D=128. Each case stores the local
# attention shape seen by one TP rank, not the global model configuration.
FP8_ATTN_CONFIGS: dict[str, tuple[Fp8AttnConfig, ...]] = {
    "hy3-fp8-tp2": tuple(
        Fp8AttnConfig(
            q_quant_type="per_token_per_head",
            kv_quant_type="per_tensor",
            batch_size=1,
            seq_len=seq_len,
            num_attention_heads=32,
            num_key_value_heads=4,
            head_dim=128,
        )
        for seq_len in (1024, 4096, 8192)
    ),
    "hy3-fp8-tp4": tuple(
        Fp8AttnConfig(
            q_quant_type="per_token_per_head",
            kv_quant_type="per_tensor",
            batch_size=1,
            seq_len=seq_len,
            num_attention_heads=16,
            num_key_value_heads=2,
            head_dim=128,
        )
        for seq_len in (1024, 4096, 8192)
    ),
}


def quantize_per_tensor(
    tensor: torch.Tensor,
    fp8_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize once with one FP32 descale scalar per tensor."""
    descale = (tensor.abs().max() / FP8_QUANT_RANGE).float()
    quantized = (tensor / descale).to(fp8_dtype)
    return quantized, descale


def quantize_per_token_per_head(
    tensor: torch.Tensor,
    config: Fp8AttnConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize Q rows and return the padded 3D scale layout for prefill."""
    descale_flat = (
        (tensor.float().abs().amax(dim=-1) / FP8_QUANT_RANGE)
        .clamp(min=MIN_DESCALE)
        .float()
    )
    quantized = (tensor / descale_flat.unsqueeze(-1).to(tensor.dtype)).to(
        config.q_dtype
    )

    padded_seq_len = math.ceil(config.seq_len / 128) * 128
    descale = torch.zeros(
        config.batch_size,
        config.num_attention_heads,
        padded_seq_len,
        dtype=torch.float32,
        device=tensor.device,
    )
    descale[:, :, : config.seq_len] = descale_flat.view(
        config.batch_size, config.seq_len, config.num_attention_heads
    ).transpose(1, 2)
    return quantized, descale


def make_inputs(
    config: Fp8AttnConfig,
) -> tuple[Callable[[], torch.Tensor], int, int]:
    if config.kv_quant_type != "per_tensor":
        raise ValueError(f"Unsupported KV quant type: {config.kv_quant_type}")

    batch_size = config.batch_size
    seq_len = config.seq_len
    num_query_heads = config.num_attention_heads
    num_kv_heads = config.num_key_value_heads
    total_query_tokens = batch_size * seq_len
    blocks_per_seq = math.ceil(seq_len / config.page_size)
    total_blocks = batch_size * blocks_per_seq

    query_input = torch.randn(
        total_query_tokens,
        num_query_heads,
        config.head_dim,
        dtype=config.output_dtype,
        device="xpu",
    )
    key_input = torch.randn(
        total_blocks,
        config.page_size,
        num_kv_heads,
        config.head_dim,
        dtype=config.output_dtype,
        device="xpu",
    )
    value_input = torch.randn_like(key_input)

    if config.q_quant_type == "per_tensor":
        query, q_descale = quantize_per_tensor(query_input, config.q_dtype)
    elif config.q_quant_type == "per_token_per_head":
        query, q_descale = quantize_per_token_per_head(query_input, config)
    else:
        raise ValueError(f"Unsupported Q quant type: {config.q_quant_type}")
    key_cache, k_descale = quantize_per_tensor(key_input, config.kv_dtype)
    value_cache, v_descale = quantize_per_tensor(value_input, config.kv_dtype)
    del query_input, key_input, value_input

    cu_query_lens = torch.arange(
        0,
        total_query_tokens + 1,
        seq_len,
        dtype=torch.int32,
        device="xpu",
    )
    block_table = torch.arange(total_blocks, dtype=torch.int32, device="xpu").view(
        batch_size, blocks_per_seq
    )
    output = torch.empty(
        total_query_tokens,
        num_query_heads,
        config.head_dim,
        dtype=config.output_dtype,
        device="xpu",
    )

    def run() -> torch.Tensor:
        return flash_attn_varlen_func(
            query,
            key_cache,
            value_cache,
            cu_query_lens,
            cu_query_lens,
            seq_len,
            seq_len,
            softmax_scale=config.head_dim**-0.5,
            causal=config.causal,
            block_table=block_table,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            out=output,
            fast_exp=config.fast_exp,
        )

    return run, num_query_heads, num_kv_heads


def benchmark_op(fn: Callable[[], torch.Tensor], args) -> float:
    """Mean per-call time (ms) through bench_gpu_time, cold L2 before each call."""
    ms = bench_gpu_time(fn, **bench_kwargs(args))
    return sum(ms) / len(ms)


def case_name(config: Fp8AttnConfig) -> str:
    def short(d):
        return str(d).split(".")[-1]

    return (
        f"B{config.batch_size}_S{config.seq_len}_Hq{config.num_attention_heads}"
        f"_Hkv{config.num_key_value_heads}_D{config.head_dim}"
        f"_q-{short(config.q_dtype)}-{config.q_quant_type}"
        f"_kv-{short(config.kv_dtype)}-{config.kv_quant_type}"
        f"_o-{short(config.output_dtype)}_P{config.page_size}"
        f"_{'causal' if config.causal else 'full'}"
    )


def dtype_size(dtype: torch.dtype) -> int:
    if dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        return 1
    if dtype in (torch.float16, torch.bfloat16):
        return 2
    raise ValueError(f"Unsupported dtype for traffic calculation: {dtype}")


def attention_flops(config: Fp8AttnConfig) -> float:
    if config.causal:
        valid_pairs_per_seq = config.seq_len * (config.seq_len + 1) // 2
    else:
        valid_pairs_per_seq = config.seq_len * config.seq_len
    return (
        4.0
        * config.batch_size
        * config.num_attention_heads
        * valid_pairs_per_seq
        * config.head_dim
    )


def effective_bytes(config: Fp8AttnConfig) -> int:
    """Return ideal Q/K/V/output and scale traffic in bytes."""
    query_elements = (
        config.batch_size
        * config.seq_len
        * config.num_attention_heads
        * config.head_dim
    )
    blocks_per_seq = math.ceil(config.seq_len / config.page_size)
    kv_elements = (
        config.batch_size
        * blocks_per_seq
        * config.page_size
        * config.num_key_value_heads
        * config.head_dim
    )

    tensor_bytes = (
        query_elements * dtype_size(config.q_dtype)
        + 2 * kv_elements * dtype_size(config.kv_dtype)
        + query_elements * dtype_size(config.output_dtype)
    )
    if config.q_quant_type == "per_token_per_head":
        padded_seq_len = math.ceil(config.seq_len / 128) * 128
        q_scale_elements = (
            config.batch_size * config.num_attention_heads * padded_seq_len
        )
    else:
        q_scale_elements = 1
    scale_bytes = (q_scale_elements + 2) * 4
    return tensor_bytes + scale_bytes


def performance_metrics(
    config: Fp8AttnConfig,
    latency_ms: float,
) -> tuple[float, float, float]:
    flops = attention_flops(config)
    bytes_moved = effective_bytes(config)
    latency_seconds = latency_ms * 1e-3
    tflops = flops / latency_seconds / 1e12
    bandwidth_gbps = bytes_moved / latency_seconds / 1e9
    arithmetic_intensity = flops / bytes_moved
    return tflops, bandwidth_gbps, arithmetic_intensity


def build_configs(
    args: argparse.Namespace,
) -> tuple[tuple[str, Fp8AttnConfig], ...]:
    if args.model != ["custom"]:
        return tuple(
            (model_name, config)
            for model_name in args.model
            for config in FP8_ATTN_CONFIGS[model_name]
        )

    return tuple(
        (
            "custom",
            Fp8AttnConfig(
                q_quant_type=args.q_quant_type,
                kv_quant_type=args.kv_quant_type,
                batch_size=args.batch_size,
                seq_len=seq_len,
                num_attention_heads=args.num_attention_heads,
                num_key_value_heads=args.num_key_value_heads,
                head_dim=args.head_dim,
                q_dtype=(
                    DTYPE_BY_NAME[args.q_dtype] if args.q_dtype else torch.float8_e4m3fn
                ),
                kv_dtype=(
                    DTYPE_BY_NAME[args.kv_dtype]
                    if args.kv_dtype
                    else torch.float8_e4m3fn
                ),
                output_dtype=(
                    DTYPE_BY_NAME[args.output_dtype]
                    if args.output_dtype
                    else torch.bfloat16
                ),
                page_size=args.page_size if args.page_size is not None else 64,
                causal=args.causal if args.causal is not None else True,
                fast_exp=args.fast_exp,
            ),
        )
        for seq_len in args.seq_lens
    )


def has_config_overrides(args: argparse.Namespace) -> bool:
    return any(
        getattr(args, name) is not None
        for name in (
            "seq_lens",
            "q_dtype",
            "kv_dtype",
            "q_quant_type",
            "kv_quant_type",
            "output_dtype",
            "batch_size",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "page_size",
            "causal",
        )
    )


def run_benchmarks(args: argparse.Namespace) -> list[dict[str, object]]:
    if not torch.xpu.is_available():
        raise RuntimeError("XPU is required for this benchmark")

    torch.manual_seed(args.seed)
    torch.xpu.set_device(f"xpu:{args.device}")

    print(f"Device: {torch.xpu.get_device_name(args.device)}")
    print(f"Case groups: {', '.join(args.model)}")
    print(bench_mode_line(args))
    print()
    print(
        "| Model | B | Hq | Hkv | Sq | Skv | D | Latency (ms) "
        "| TFLOPS | Eff. BW (GB/s) | AI (F/B) |"
    )
    print(
        "|-------|---|----|-----|----|-----|---|--------------"
        "|--------|-----------------|----------|"
    )

    rows: list[dict[str, object]] = []
    for config_name, config in build_configs(args):
        num_query_heads = config.num_attention_heads
        num_kv_heads = config.num_key_value_heads
        try:
            run, _, _ = make_inputs(config)
            latency_ms = benchmark_op(run, args)
        except RuntimeError as exc:
            # Shapes/modes the kernel rejects on purpose are UNSUPPORTED, not a crash.
            status = reporter.status_for(exc) or (
                "UNSUPPORTED" if "does not support" in str(exc) else None
            )
            if status is None:
                raise
            reporter.record(case_name(config), None, metric="device", status=status)
            print(f"| {config_name} | {case_name(config)} | {status}: {exc}")
            torch.xpu.empty_cache()
            gc.collect()
            continue
        tflops, bandwidth_gbps, arithmetic_intensity = performance_metrics(
            config, latency_ms
        )
        row = {
            "model": config_name,
            "q_dtype": str(config.q_dtype),
            "kv_dtype": str(config.kv_dtype),
            "q_quant_type": config.q_quant_type,
            "kv_quant_type": config.kv_quant_type,
            "output_dtype": str(config.output_dtype),
            "batch": config.batch_size,
            "num_query_heads": num_query_heads,
            "num_kv_heads": num_kv_heads,
            "query_len": config.seq_len,
            "kv_len": config.seq_len,
            "head_dim": config.head_dim,
            "page_size": config.page_size,
            "causal": config.causal,
            "latency_ms": latency_ms,
            "tflops": tflops,
            "effective_bandwidth_gbps": bandwidth_gbps,
            "arithmetic_intensity_flops_per_byte": arithmetic_intensity,
        }
        rows.append(row)
        if reporter.enabled():
            # Compare the profiler device span to exclude per-call host work.
            device_us = (
                statistics.median(
                    bench_gpu_time(run,
                        **bench_kwargs(args, enable_profiler=True, use_xpu_graph=False)
                    )
                )
                * 1e3
            )
            dev_tflops, dev_bw, _ = performance_metrics(config, device_us / 1e3)
            reporter.record(
                case_name(config),
                device_us,
                metric="device",
                e2e_us=latency_ms * 1e3,
                tflops=dev_tflops,
                bw_gbs=dev_bw,
            )
        print(
            f"| {config_name} | {config.batch_size} "
            f"| {num_query_heads} | {num_kv_heads} "
            f"| {config.seq_len} | {config.seq_len} | {config.head_dim} "
            f"| {latency_ms:.3f} | {tflops:.2f} "
            f"| {bandwidth_gbps:.2f} | {arithmetic_intensity:.2f} |"
        )
        del run
        torch.xpu.empty_cache()
        gc.collect()

    return rows


def write_csv(path: str, rows: list[dict[str, object]]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nResults saved to {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark model-derived full-FP8 MHA prefill cases on XPU"
    )
    parser.add_argument(
        "--model",
        choices=(*FP8_ATTN_CONFIGS, "custom"),
        nargs="+",
        default=list(FP8_ATTN_CONFIGS),
        help=(
            "Builtin case groups to run, or 'custom' to enable config "
            "overrides; defaults to all builtin groups"
        ),
    )
    parser.add_argument(
        "--seq-lens",
        type=int,
        nargs="+",
        help="Override the model's default sequence-length cases",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        help="Override batch size",
    )
    parser.add_argument(
        "--q-dtype", choices=DTYPE_BY_NAME, help="Override Q storage dtype"
    )
    parser.add_argument(
        "--kv-dtype", choices=DTYPE_BY_NAME, help="Override K/V storage dtype"
    )
    parser.add_argument(
        "--q-quant-type",
        choices=("per_tensor", "per_token_per_head"),
        help="Override Q quantization granularity",
    )
    parser.add_argument(
        "--kv-quant-type",
        choices=("per_tensor",),
        help="Override K/V quantization granularity",
    )
    parser.add_argument(
        "--output-dtype", choices=DTYPE_BY_NAME, help="Override output dtype"
    )
    parser.add_argument(
        "--num-attention-heads", type=int, help="Override local Q head count"
    )
    parser.add_argument(
        "--num-key-value-heads", type=int, help="Override local KV head count"
    )
    parser.add_argument("--head-dim", type=int, help="Override head dimension")
    parser.add_argument("--page-size", type=int, help="Override KV page size")
    parser.add_argument(
        "--causal",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override causal mode with --causal or --no-causal",
    )
    add_bench_args(parser, warmup=20, iters=200)
    parser.add_argument(
        "--fast-exp",
        action="store_true",
        help="Use the Schraudolph 2^x approximation for the fp8 softmax P producer",
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--csv", help="Optional output CSV path")
    args = parser.parse_args()
    if args.warmup < 0 or args.iters < 0:
        parser.error("--warmup must be non-negative and --iters must be positive")
    if "custom" in args.model and args.model != ["custom"]:
        parser.error("custom mode cannot be combined with builtin models")
    if args.model == ["custom"]:
        required_custom_args = (
            "seq_lens",
            "batch_size",
            "q_quant_type",
            "kv_quant_type",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
        )
        missing_args = [
            f"--{name.replace('_', '-')}"
            for name in required_custom_args
            if getattr(args, name) is None
        ]
        if missing_args:
            parser.error(
                "custom mode requires explicit values for: " + ", ".join(missing_args)
            )
    if args.batch_size is not None and args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.seq_lens is not None and any(length <= 1 for length in args.seq_lens):
        parser.error("FP8 prefill sequence lengths must be greater than 1")
    for name in (
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "page_size",
    ):
        value = getattr(args, name)
        if value is not None and value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.model != ["custom"] and has_config_overrides(args):
        parser.error(
            "config overrides require '--model custom'; builtin models use "
            "their registered configs unchanged"
        )
    return args


if __name__ == "__main__":
    parsed_args = parse_args()
    benchmark_rows = run_benchmarks(parsed_args)
    if benchmark_rows and parsed_args.csv:
        write_csv(parsed_args.csv, benchmark_rows)
