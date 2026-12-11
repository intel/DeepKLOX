# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Profile QSA kernels and aggregate XPU time by pipeline stage.

Examples:
        python benchmarks/profile_qsa.py --stage attn --batch 8 --tp 4 --ctx 8192
        python benchmarks/profile_qsa.py --stage all --batch 1 --tp 1

The trace can be opened with Perfetto or chrome://tracing. Attention time is
split into the attention kernel (prefill or decode instance) and the decode
split-KV merge.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch

import deepklox
from benchmark_qsa import (
	INDEXER_HEAD_DIM,
	INDEXER_N_HEADS,
	QSA_OUTPUT_WIDTH,
	TP_SHARDS,
	make_inputs,
	make_mqa_inputs,
)
from utils import bench_gpu_time, bench_kwargs


@dataclass
class KernelStats:
	time_us: float = 0.0
	launches: int = 0


STAGE_PATTERNS = (
	("splitkv_merge", ("qsa_merge_splitkv", "qsa_merge_splitkv_kernel")),
	("sparse_attn", ("qsa_attn_kernel", "qsa_attn_kernel_t")),
	("mqa_indexer", ("qsa_mqa_paged_kernel", "qsa_mqa_paged_kernel_t")),
)


def stage_for(name: str) -> str:
	lowered = name.lower()
	for stage, patterns in STAGE_PATTERNS:
		if any(pattern in lowered for pattern in patterns):
			return stage
	return "other_device"


def device_time_us(event: object) -> float:
	"""Read device time across PyTorch/XPU profiler API versions."""
	for field in (
		"self_device_time_total",
		"self_xpu_time_total",
		"device_time_total",
		"xpu_time_total",
	):
		value = getattr(event, field, None)
		if value is not None and float(value) > 0:
			return float(value)
	return 0.0


def profile_activities() -> list[torch.profiler.ProfilerActivity]:
	xpu = getattr(torch.profiler.ProfilerActivity, "XPU", None)
	if xpu is None:
		raise RuntimeError("This PyTorch build has no ProfilerActivity.XPU")
	return [torch.profiler.ProfilerActivity.CPU, xpu]


def run_profile(fn, warmup: int, iterations: int):
    """Latency through bench_gpu_time (event timer, cold L2 before each call), then
    one separate unswept profiler session over ``iterations`` calls for attribution."""
    ms = bench_gpu_time(
        fn, **bench_kwargs(argparse.Namespace(warmup=warmup, iters=iterations))
    )
    wall_us = sum(ms) / len(ms) * 1e3

    with torch.profiler.profile(
		activities=profile_activities(),
		record_shapes=False,
		profile_memory=False,
		with_stack=False,
	) as profiler:
        for _ in range(iterations):
            fn()
        torch.xpu.synchronize()

    return profiler, wall_us


def summarize(profiler, iterations: int, wall_us: float, top: int) -> None:
    stages: dict[str, KernelStats] = defaultdict(KernelStats)
    kernels: list[tuple[float, int, str, str]] = []

    for event in profiler.key_averages():
        time_us = device_time_us(event)
        if time_us <= 0:
            continue
        name = event.key
        stage = stage_for(name)
        count = int(event.count)
        stages[stage].time_us += time_us
        stages[stage].launches += count
        kernels.append((time_us, count, stage, name))

    order = ("sparse_attn", "splitkv_merge", "mqa_indexer")
    classified_total = sum(stages[name].time_us for name in order)
    device_total = sum(stats.time_us for stats in stages.values())

    print(f"\nEnd-to-end device time (bench_gpu_time, cold L2): {wall_us:,.2f} us/call")
    print("\nQSA stage breakdown (separate unswept run; not a breakdown of cold-L2 latency)")
    print(f"{'stage':<18} {'us/call':>12} {'share':>9} {'launch/call':>13}")
    print("-" * 56)
    for name in order:
        stats = stages[name]
        if stats.launches == 0:
            continue
        share = 100.0 * stats.time_us / classified_total if classified_total else 0.0
        print(
			f"{name:<18} {stats.time_us / iterations:12.2f} "
			f"{share:8.2f}% {stats.launches / iterations:13.2f}"
		)

    other = stages["other_device"]
    if other.launches:
        print(
			f"{'other_device':<18} {other.time_us / iterations:12.2f} "
			f"{'-':>9} {other.launches / iterations:13.2f}"
		)
    print("-" * 56)
    print(f"{'classified total':<18} {classified_total / iterations:12.2f}")
    print(f"{'all device events':<18} {device_total / iterations:12.2f}")

    print(f"\nTop {top} device events (separate unswept run)")
    print(f"{'us/call':>12} {'launch/call':>13} {'stage':<16} kernel")
    print("-" * 100)
    for time_us, count, stage, name in sorted(kernels, reverse=True)[:top]:
        print(
			f"{time_us / iterations:12.2f} {count / iterations:13.2f} "
			f"{stage:<16} {name}"
		)


def make_attn_call(args, device):
	num_heads, num_kv_heads = TP_SHARDS[args.tp]
	data = make_inputs(
		args.batch,
		args.ctx,
		num_heads,
		num_kv_heads,
		args.width,
		device,
		seed=args.seed,
	)
	out = torch.empty_like(data["q"])
	op_args = (
		data["q"],
		data["k_cache"],
		data["v_cache"],
		data["logical_indices"],
		data["block_table"],
		data["token_to_req"],
	)

	def run():
		deepklox.qsa_sparse_paged_attention(*op_args, out=out)

	shape = (
		f"stage=attn tp={args.tp} batch={args.batch} ctx={args.ctx} "
		f"heads={num_heads}/{num_kv_heads} dim=256 topk={args.width}"
	)
	return run, data, shape


def make_mqa_call(args, device):
	data = make_mqa_inputs(args.batch, args.ctx, device, seed=args.seed)
	op_args = (
		data["q"],
		data["k_cache"],
		data["page_table"],
		data["token_to_req"],
		data["visible_blocks"],
	)

	def run():
		deepklox.qsa_mqa_paged(*op_args)

	shape = (
		f"stage=mqa batch={args.batch} ctx={args.ctx} "
		f"heads={INDEXER_N_HEADS}/1 dim={INDEXER_HEAD_DIM}"
	)
	return run, data, shape


def main() -> None:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--stage", choices=("attn", "mqa", "all"), default="all")
	parser.add_argument("--batch", type=int, default=8)
	parser.add_argument("--ctx", type=int, default=1500)
	parser.add_argument("--tp", type=int, choices=sorted(TP_SHARDS), default=4)
	parser.add_argument("--width", type=int, default=QSA_OUTPUT_WIDTH)
	parser.add_argument("--warmup", type=int, default=5)
	parser.add_argument("--iters", type=int, default=20)
	parser.add_argument("--top", type=int, default=20)
	parser.add_argument("--seed", type=int, default=0)
	parser.add_argument(
		"--trace",
		type=Path,
		default=Path("qsa_profile.json"),
		help="Chrome/Perfetto trace path; --stage all adds a stage suffix",
	)
	args = parser.parse_args()
	if args.batch <= 0 or args.ctx <= 0 or args.width <= 0:
		parser.error("--batch, --ctx and --width must be positive")
	if args.warmup < 0 or args.iters <= 0:
		parser.error("--warmup must be non-negative and --iters must be positive")

	device = torch.device("xpu")
	stages = ("mqa", "attn") if args.stage == "all" else (args.stage,)
	for stage in stages:
		factory = make_attn_call if stage == "attn" else make_mqa_call
		run, keepalive, shape = factory(args, device)
		print(f"\nProfiling {shape}")
		profiler, wall_us = run_profile(run, args.warmup, args.iters)
		summarize(profiler, args.iters, wall_us, args.top)

		trace = args.trace
		if len(stages) > 1:
			trace = trace.with_name(f"{trace.stem}_{stage}{trace.suffix}")
		trace.parent.mkdir(parents=True, exist_ok=True)
		profiler.export_chrome_trace(str(trace))
		print(f"Trace: {trace.resolve()}")
		del profiler, keepalive
		torch.xpu.empty_cache()


if __name__ == "__main__":
	main()
