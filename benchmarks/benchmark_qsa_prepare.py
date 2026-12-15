# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Benchmark the fused Qwen3.8 QSA prepare kernel (deepklox.qsa_prepare_xpu).

Examples:
    python benchmarks/benchmark_qsa_prepare.py
    python benchmarks/benchmark_qsa_prepare.py --case qwen38_tp2_prefill_32k --iters 100
"""
from __future__ import annotations

import argparse
import statistics
from dataclasses import dataclass

import torch

import deepklox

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

DEVICE = "xpu"
DTYPE = torch.bfloat16
INDEX_HEADS = 4
INDEX_DIM = 128
# Qwen3.8 TP2: each rank owns 12 of 24 Q heads and 1 of 2 KV heads; the indexer is replicated.
MAIN_Q_HEADS = 12
MAIN_KV_HEADS = 1
MAIN_DIM = 256
ROTARY_DIM = 64
RATIO = 4
MAIN_PAGE = 16
MROPE_SECTION = [11, 11, 10]
EPS = 1e-6
MAX_POSITION = 32768
DECODE_BATCH = 10
DECODE_QUERY_LEN = 4
DECODE_CONTEXT = 32768
DECODE_CASE = "qwen38_tp2_decode_b10_q4_ctx32k"
CASE_WIDTH = 35


@dataclass(frozen=True)
class Case:
    name: str
    tokens: int
    mrope: bool


CASES = [
    Case("text_prefill_128", 128, False),
    Case("mrope_prefill_2k", 2048, True),
    Case("text_prefill_8k", 8192, False),
    Case("qwen38_tp2_prefill_32k", 32768, True),
]


def make_cos_sin(max_position: int = MAX_POSITION) -> torch.Tensor:
    inv_freq = 1.0 / (10_000_000.0 ** (
        torch.arange(0, ROTARY_DIM, 2, device=DEVICE) / ROTARY_DIM))
    freqs = torch.outer(torch.arange(max_position, device=DEVICE), inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(DTYPE)


def make_inputs(case: Case) -> dict:
    torch.manual_seed(2026 + case.tokens)
    tokens = case.tokens
    base = torch.arange(tokens, device=DEVICE, dtype=torch.int64) % MAX_POSITION
    positions = (torch.stack((base, (base * 3 + 7) % MAX_POSITION,
                                    (base * 5 + 11) % MAX_POSITION))
                 if case.mrope else base)
    groups = tokens // RATIO
    state_slots = torch.full((tokens,), -1, device=DEVICE, dtype=torch.int64)
    state_slots[-RATIO:] = torch.arange(RATIO, device=DEVICE)
    compressed_slots = torch.full_like(state_slots, -1)
    compressed_slots[RATIO - 1::RATIO] = torch.arange(groups, device=DEVICE)
    metadata = torch.stack((torch.zeros(groups, dtype=torch.int32, device=DEVICE),
                            torch.arange(groups, dtype=torch.int32, device=DEVICE)), dim=1)
    return {
        "q": torch.randn(tokens, INDEX_HEADS * INDEX_DIM, device=DEVICE, dtype=DTYPE),
        "k": torch.randn(tokens, INDEX_DIM, device=DEVICE, dtype=DTYPE),
        "positions": positions,
        "cos_sin": make_cos_sin(),
        "q_weight": torch.randn(INDEX_DIM, device=DEVICE, dtype=DTYPE) * 0.1,
        "k_weight": torch.randn(INDEX_DIM, device=DEVICE, dtype=DTYPE) * 0.1,
        "q_out": torch.empty(tokens, INDEX_HEADS, INDEX_DIM, device=DEVICE, dtype=DTYPE),
        "state_cache": torch.zeros(1, RATIO, 1, 140, device=DEVICE, dtype=DTYPE),
        "state_slots": state_slots,
        "state_table": torch.zeros(1, 1, device=DEVICE, dtype=torch.int32),
        "query_starts": torch.tensor([0, tokens], device=DEVICE, dtype=torch.int32),
        "logical_positions": torch.arange(tokens, device=DEVICE, dtype=torch.int64),
        "compressed_cache": torch.zeros((groups + 3) // 4, 4, 1, INDEX_DIM,
                                        device=DEVICE, dtype=DTYPE),
        "compressed_slots": compressed_slots,
        "metadata": metadata,
        "main_qkv": torch.randn(tokens, 2 * (MAIN_Q_HEADS + MAIN_KV_HEADS) * MAIN_DIM,
                                device=DEVICE, dtype=DTYPE),
        "main_q_weight": torch.randn(MAIN_DIM, device=DEVICE, dtype=DTYPE) * 0.1,
        "main_k_weight": torch.randn(MAIN_DIM, device=DEVICE, dtype=DTYPE) * 0.1,
        "main_cache": torch.zeros((tokens + MAIN_PAGE - 1) // MAIN_PAGE,
                                  MAIN_PAGE, MAIN_KV_HEADS, 2 * MAIN_DIM,
                                  device=DEVICE, dtype=DTYPE),
        "main_slots": torch.arange(tokens, device=DEVICE, dtype=torch.int64),
        "sections": MROPE_SECTION if case.mrope else None,
        "rope_pos_offset": INDEX_DIM if case.mrope else None,
    }


def make_decode_inputs() -> dict:
    """TP2 decode: B=10, q=4 after a 32K context."""
    torch.manual_seed(3804)
    batch = DECODE_BATCH
    query_len = DECODE_QUERY_LEN
    tokens = batch * query_len
    logical = torch.arange(
        DECODE_CONTEXT, DECODE_CONTEXT + query_len,
        device=DEVICE, dtype=torch.int64).repeat(batch)
    state_slots = torch.empty(tokens, device=DEVICE, dtype=torch.int64)
    compressed_slots = torch.full_like(state_slots, -1)
    for request in range(batch):
        start = request * query_len
        state_slots[start:start + query_len] = (
            request * RATIO + logical[start:start + query_len].remainder(RATIO))
        compressed_slots[start + query_len - 1] = request
    metadata = torch.stack((
        torch.arange(batch, device=DEVICE, dtype=torch.int32),
        torch.zeros(batch, device=DEVICE, dtype=torch.int32)), dim=1)
    return {
        "q": torch.randn(tokens, INDEX_HEADS * INDEX_DIM, device=DEVICE, dtype=DTYPE),
        "k": torch.randn(tokens, INDEX_DIM, device=DEVICE, dtype=DTYPE),
        "positions": logical,
        "cos_sin": make_cos_sin(DECODE_CONTEXT + query_len),
        "q_weight": torch.randn(INDEX_DIM, device=DEVICE, dtype=DTYPE) * 0.1,
        "k_weight": torch.randn(INDEX_DIM, device=DEVICE, dtype=DTYPE) * 0.1,
        "q_out": torch.empty(tokens, INDEX_HEADS, INDEX_DIM, device=DEVICE, dtype=DTYPE),
        "state_cache": torch.zeros(batch, RATIO, 1, INDEX_DIM + 12,
                                   device=DEVICE, dtype=DTYPE),
        "state_slots": state_slots,
        "state_table": torch.arange(batch, device=DEVICE, dtype=torch.int32)[:, None],
        "query_starts": torch.arange(0, tokens + 1, query_len,
                                     device=DEVICE, dtype=torch.int32),
        "logical_positions": logical,
        "compressed_cache": torch.zeros((batch + RATIO - 1) // RATIO, RATIO, 1,
                                        INDEX_DIM, device=DEVICE, dtype=DTYPE),
        "compressed_slots": compressed_slots,
        "metadata": metadata,
        "main_qkv": torch.randn(tokens, 2 * (MAIN_Q_HEADS + MAIN_KV_HEADS) * MAIN_DIM,
                                device=DEVICE, dtype=DTYPE),
        "main_q_weight": torch.randn(MAIN_DIM, device=DEVICE, dtype=DTYPE) * 0.1,
        "main_k_weight": torch.randn(MAIN_DIM, device=DEVICE, dtype=DTYPE) * 0.1,
        "main_cache": torch.zeros((tokens + MAIN_PAGE - 1) // MAIN_PAGE, MAIN_PAGE,
                                  MAIN_KV_HEADS, 2 * MAIN_DIM, device=DEVICE, dtype=DTYPE),
        "main_slots": torch.arange(tokens, device=DEVICE, dtype=torch.int64),
        "sections": MROPE_SECTION,
        "rope_pos_offset": INDEX_DIM,
    }


def invoke(x: dict):
    return deepklox.qsa_prepare_xpu(
        x["q"], x["k"], x["positions"], x["cos_sin"], x["q_weight"],
        x["k_weight"], EPS, x["q_out"], x["state_cache"], x["state_slots"],
        x["state_table"], x["query_starts"], x["logical_positions"],
        x["compressed_cache"], x["compressed_slots"], x["metadata"], RATIO,
        x["sections"], x["rope_pos_offset"], x["main_qkv"],
        x["main_q_weight"], x["main_k_weight"], EPS, x["main_cache"],
        x["main_slots"], 1.0, 1.0)


def benchmark(x: dict, args) -> float:
    """Returns median device microseconds per call (bench_gpu_time), L2 cold."""
    return (
        statistics.median(bench_gpu_time(lambda: invoke(x), **bench_kwargs(args))) * 1e3
    )


def traffic_bytes(tokens: int) -> int:
    # Dominant mandatory tensor traffic: all QSA inputs and observable outputs.
    per_token_bf16 = (
        INDEX_HEADS * INDEX_DIM + INDEX_DIM + INDEX_HEADS * INDEX_DIM +
        2 * (MAIN_Q_HEADS + MAIN_KV_HEADS) * MAIN_DIM +
        MAIN_Q_HEADS * MAIN_DIM + MAIN_Q_HEADS * MAIN_DIM +
        2 * MAIN_KV_HEADS * MAIN_DIM)
    return tokens * (2 * per_token_bf16 + 8 * 4)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_bench_args(parser, warmup=10, iters=50)
    parser.set_defaults(timer="profiler")
    parser.add_argument("--case",
                        choices=[case.name for case in CASES] +
                        [DECODE_CASE, "all"],
                        default="all")
    args = parser.parse_args()
    if not torch.xpu.is_available():
        raise RuntimeError("XPU device is required")
    if args.warmup < 0 or args.iters < 0:
        raise ValueError("--warmup and --iters must not be negative")
    case_names = ([case.name for case in CASES] + [DECODE_CASE]
                  if args.case == "all" else [args.case])
    print(bench_mode_line(args))
    print(f"{'case':<{CASE_WIDTH}}  {'tokens':>6}  {'latency_us':>10}  "
          f"{'effective_GB/s':>14}")
    print(f"{'-' * CASE_WIDTH}  {'-' * 6}  {'-' * 10}  {'-' * 14}")
    for case_name in case_names:
        if case_name == DECODE_CASE:
            x = make_decode_inputs()
        else:
            case = next(case for case in CASES if case.name == case_name)
            x = make_inputs(case)
        tokens = x["q"].shape[0]
        latency = benchmark(x, args)
        bandwidth = traffic_bytes(tokens) / (latency * 1e3)
        reporter.record(case_name, latency, metric="device", bw_gbs=bandwidth)
        print(f"{case_name:<{CASE_WIDTH}}  {tokens:>6}  {latency:>10.3f}  {bandwidth:>14.3f}")


if __name__ == "__main__":
    main()
