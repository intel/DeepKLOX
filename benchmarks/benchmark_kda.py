# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Correctness and performance benchmark for XPU KDA prefill, decode and MTP.

Case sets:
    smoke         small prefill shapes, decode B256 H16, MTP B64 H16 (default)
    applications  applications-reference prefill shapes
    flashkda      MoonshotAI/FlashKDA's published D128 prefill shapes
    glm5.3-flash  GLM-5.3-Flash: 64 heads, D128, at TP1/2/4/8
    kimi-linear   Kimi-Linear: 32 heads, D128, at TP1/2/4/8
The smoke, applications and flashkda sets share the decode and MTP cases.
Model sets run a prefill seqlen x batch grid plus decode and MTP over a batch
grid; --tp, --seqlen and --batch narrow it. Giving both --seqlen and --batch
(or --batch for decode/MTP) runs exactly those values. --mode all runs
prefill, decode and MTP, or prefill only when --seqlen is given. MTP runs
kda_mtp (speculative-decode verify): each sequence runs num_spec + 1 tokens
from its last accepted state and stores one state per token.

Examples:
    python benchmarks/benchmark_kda.py --check
    python benchmarks/benchmark_kda.py --case-set applications --mode prefill
    python benchmarks/benchmark_kda.py --case-set flashkda --mode prefill \
        --prefill-backends default no_flashkda hierarchical flashkda_fused flashkda_decomp
    python benchmarks/benchmark_kda.py --case-set glm5.3-flash
    python benchmarks/benchmark_kda.py --case-set glm5.3-flash --mode mtp \
        --num-spec 3 --tp 8
    python benchmarks/benchmark_kda.py --case-set glm5.3-flash --mode mtp \
        --num-spec 4
    python benchmarks/benchmark_kda.py --case-set kimi-linear --mode prefill \
        --tp 4 --seqlen 4096 --batch 2

Prefill backends (each prefill case runs once per selected backend; decode
and MTP ignore them):
    default          DEEPKLOX_KDA_PREFILL_BACKEND unset (the shipped dispatch):
                     FlashKDA when the call is eligible, else no_flashkda
    no_flashkda      DEEPKLOX_KDA_PREFILL_BACKEND=default (dispatcher
                     defaults, never FlashKDA)
    hierarchical     no_flashkda plus DEEPKLOX_KDA_FORCE_FAST_PREFILL=1 (Xe3P
                     hierarchical C16)
    flashkda         DEEPKLOX_KDA_PREFILL_BACKEND=flashkda (Xe3P FlashKDA,
                     currently the fused kernel for every shape)
    flashkda_fused   DEEPKLOX_KDA_PREFILL_BACKEND=flashkda_fused
    flashkda_decomp  DEEPKLOX_KDA_PREFILL_BACKEND=flashkda_decomp
An explicit FlashKDA backend never falls back; an ineligible case raises.

Inputs are bf16 q/k/v/g, fp32 beta logits (sigmoid applied in-kernel), and
state slots drawn at random from a shared pool. With --check, each case first
checks the output and every stored state against a token-serial fp32 torch
reference and reports the max absolute errors; the reference is slow for long
model sequences, so it is off by default.

Latency: benchmarks.utils.bench_gpu_time; --timer profiler (default) is the
device span from the first kernel start to the last kernel end of each call,
including inter-kernel gaps caused by host launches; --timer event is the median
of per-call XPU event pairs, which includes launch overhead.
L2 is cold by default (--hot-l2 disables sweeping; docs/benchmarking.md). --rotate-mb > 0
additionally cycles distinct input sets spanning that much traffic. For a
per-kernel breakdown run the benchmark under unitrace, e.g.
    unitrace --device-timing python benchmarks/benchmark_kda.py ...

TFLOPS is effective throughput from T*H*(7*D^2 + 2*D) FLOPs per call (decay,
prediction, state update and output per token and head) for every mode and
backend. FlashInfer reports 6*T*H*D^2 for prefill and 8*T*H*D^2 for decode;
scale TFLOPS by 6/7 or 8/7 to compare (its MTP numbers already use
T*H*(7*D^2 + 2*D)). Effective GB/s and AI (FLOP/byte) use
compulsory traffic at the actual dtypes: q/k/v/g/beta/output, A_log/dt_bias,
one state read per sequence and one state write per sequence (per token for
MTP).
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import os
import random
import statistics
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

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
from deepklox import kda_decode, kda_mtp, kda_prefill


PREFILL_BACKEND_ENV = {
    # Leaves DEEPKLOX_KDA_PREFILL_BACKEND unset: the shipped default dispatch.
    "default": {},
    "no_flashkda": {"DEEPKLOX_KDA_PREFILL_BACKEND": "default"},
    "hierarchical": {
        "DEEPKLOX_KDA_PREFILL_BACKEND": "default",
        "DEEPKLOX_KDA_FORCE_FAST_PREFILL": "1",
    },
    "flashkda": {"DEEPKLOX_KDA_PREFILL_BACKEND": "flashkda"},
    "flashkda_fused": {"DEEPKLOX_KDA_PREFILL_BACKEND": "flashkda_fused"},
    "flashkda_decomp": {"DEEPKLOX_KDA_PREFILL_BACKEND": "flashkda_decomp"},
}
BACKEND_ENV_KEYS = sorted({key for env in PREFILL_BACKEND_ENV.values() for key in env})


@contextmanager
def prefill_backend(backend: str):
    """Apply one backend's overrides; KDA reads them on every call."""
    saved = {key: os.environ.get(key) for key in BACKEND_ENV_KEYS}
    for key in BACKEND_ENV_KEYS:
        os.environ.pop(key, None)
    os.environ.update(PREFILL_BACKEND_ENV[backend])
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@dataclass(frozen=True)
class Case:
    name: str
    mode: str  # "prefill", "decode" or "mtp"
    heads: int
    seq_lens: tuple[int, ...]
    head_dim: int = 128
    model: str | None = None


PREFILL_CASE_SETS = {
    "smoke": (
        Case("fixed128_h4", "prefill", 4, (128,)),
        Case("chunk_boundaries_h2", "prefill", 2, (15, 16, 17, 63, 64, 65)),
    ),
    "applications": (
        Case("b4_t1024_h16", "prefill", 16, (1024,) * 4),
        Case("b1_t8192_h96", "prefill", 96, (8192,)),
    ),
    "flashkda": (
        Case("flashkda_t16_h1", "prefill", 1, (16,)),
        Case("flashkda_t64_h4", "prefill", 4, (64,)),
        Case("flashkda_t256_h32", "prefill", 32, (256,)),
        Case("flashkda_t4096_h1", "prefill", 1, (4096,)),
        Case("flashkda_b2_t64_h4", "prefill", 4, (64,) * 2),
        Case("flashkda_b4_t256_h4", "prefill", 4, (256,) * 4),
        Case("flashkda_short_varlen_h4", "prefill", 4, (4, 8, 12)),
        Case("flashkda_odd_varlen_h4", "prefill", 4, (17, 33, 65)),
        Case("flashkda_power2_varlen_h4", "prefill", 4, (64, 128, 256)),
        Case("h96_fixed8192", "prefill", 96, (8192,)),
        Case("h96_mixed_varlen", "prefill", 96, (1300, 547, 2048, 963, 271, 3063)),
        Case("h96_uniform_varlen", "prefill", 96, (1024,) * 8),
        Case("h64_fixed8192", "prefill", 64, (8192,)),
        Case("h64_mixed_varlen", "prefill", 64, (1300, 547, 2048, 963, 271, 3063)),
        Case("h64_uniform_varlen", "prefill", 64, (1024,) * 8),
    ),
}
SMALL_DECODE_HEADS = 16
SMALL_DECODE_BATCH = 256
SMALL_MTP_BATCH = 64

# Model case sets: KDA heads before tensor parallelism; head_dim is 128.
MODEL_HEADS = {"glm5.3-flash": 64, "kimi-linear": 32}
TP_SIZES = (1, 2, 4, 8)
# Model prefill grid: seqlen (tokens) -> batch sizes.
PREFILL_GRID = {
    512: (1,),
    1024: (1, 2, 4, 8),
    1536: (1, 2, 4, 8),
    2048: (1, 2, 4, 8),
    4096: (1, 2, 4),
    8192: (1, 2),
    16384: (1,),
    32768: (1,),
    51200: (1,),
}
# Model decode and MTP batch sizes.
DECODE_BATCHES = (1, 8, 32, 128, 256)

INPUT_DTYPE = torch.bfloat16
BETA_DTYPE = torch.float32
STATE_DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32}


def build_cases(args) -> list[Case]:
    if args.mode == "all":
        modes = ("prefill",) if args.seqlen else ("prefill", "decode", "mtp")
    else:
        modes = (args.mode,)
    spec_len = args.num_spec + 1

    if args.case_set not in MODEL_HEADS:
        cases = []
        if "prefill" in modes:
            cases += PREFILL_CASE_SETS[args.case_set]
        if "decode" in modes:
            cases.append(
                Case(
                    f"b{SMALL_DECODE_BATCH}_h{SMALL_DECODE_HEADS}",
                    "decode",
                    SMALL_DECODE_HEADS,
                    (1,) * SMALL_DECODE_BATCH,
                )
            )
        if "mtp" in modes:
            cases.append(
                Case(
                    f"b{SMALL_MTP_BATCH}_t{spec_len}_h{SMALL_DECODE_HEADS}",
                    "mtp",
                    SMALL_DECODE_HEADS,
                    (spec_len,) * SMALL_MTP_BATCH,
                )
            )
        return cases

    if args.seqlen:
        prefill_grid = [
            (length, batch)
            for length in args.seqlen
            for batch in args.batch or PREFILL_GRID.get(length, (1,))
        ]
    else:
        prefill_grid = [
            (length, batch)
            for length, batches in PREFILL_GRID.items()
            for batch in batches
            if not args.batch or batch in args.batch
        ]
    grid = []
    if "prefill" in modes:
        grid += [("prefill", batch, length) for length, batch in prefill_grid]
    for mode, length in (("decode", 1), ("mtp", spec_len)):
        if mode in modes:
            grid += [(mode, batch, length) for batch in args.batch or DECODE_BATCHES]

    cases = []
    for tp in args.tp or TP_SIZES:
        heads = MODEL_HEADS[args.case_set] // tp
        cases += [
            Case(
                f"tp{tp}_b{batch}_t{length}",
                mode,
                heads,
                (length,) * batch,
                model=args.case_set,
            )
            for mode, batch, length in grid
        ]
    return cases


def make_inputs(tokens: int, heads: int, head_dim: int, strided: bool = False):
    shape = (tokens, heads, head_dim)
    if strided:
        # Row-strided views into one fused [q|k|v|g|beta] bf16 projection
        # buffer, as a serving caller passes them (no copies, bf16 beta).
        width = heads * head_dim
        # Pad beta to 8 columns so every row stays 16-byte aligned and the
        # fast kernels (not the copy fallback) are timed for any H.
        fused = torch.randn(
            (tokens, 4 * width + (heads + 7) // 8 * 8),
            device="xpu", dtype=INPUT_DTYPE,
        )
        inputs = {
            name: fused[:, i * width:(i + 1) * width].view(shape)
            for i, name in enumerate(("q", "k", "v", "g"))
        }
        inputs["beta"] = fused[:, 4 * width:4 * width + heads]
    else:
        inputs = {
            name: torch.randn(shape, device="xpu", dtype=INPUT_DTYPE)
            for name in ("q", "k", "v", "g")
        }
        inputs["beta"] = torch.randn(
            (tokens, heads), device="xpu", dtype=BETA_DTYPE
        )
    inputs["out"] = torch.empty(shape, device="xpu", dtype=INPUT_DTYPE)
    return inputs


def kda_reference(
    inputs,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    seq_lens: tuple[int, ...],
    initial_state: torch.Tensor,
    lower_bound: float | None,
    scale: float,
    keep_steps: bool = False,
):
    """Token-serial fp32 reference, vectorized across sequences.

    ``initial_state`` is [N, H, V, K]. Returns the output, the final state and,
    with ``keep_steps``, the state after each token position.
    """
    q = F.normalize(inputs["q"].float(), dim=-1, eps=1e-6)
    k = F.normalize(inputs["k"].float(), dim=-1, eps=1e-6)
    v = inputs["v"].float()
    gate_input = inputs["g"].float() + dt_bias.unsqueeze(0)
    coefficient = A_log.exp().view(1, -1, 1)
    if lower_bound is None:
        log_decay = -coefficient * F.softplus(gate_input)
    else:
        log_decay = lower_bound * torch.sigmoid(coefficient * gate_input)
    decay = log_decay.exp()
    beta = inputs["beta"].float().sigmoid()

    starts = [0, *itertools.accumulate(seq_lens)][:-1]
    state = initial_state.float().clone()
    output = torch.empty_like(inputs["q"])
    steps = []
    live = None
    for position in range(max(seq_lens)):
        now_live = [n for n, length in enumerate(seq_lens) if length > position]
        if now_live != live:
            live = now_live
            sequences = torch.tensor(live, device=q.device)
            base = torch.tensor([starts[n] for n in live], device=q.device)
        tokens = base + position
        decayed = state[sequences] * decay[tokens].unsqueeze(-2)
        prediction = torch.einsum("nhvk,nhk->nhv", decayed, k[tokens])
        residual = beta[tokens].unsqueeze(-1) * (v[tokens] - prediction)
        updated = decayed + residual.unsqueeze(-1) * k[tokens].unsqueeze(-2)
        state[sequences] = updated
        output[tokens] = (scale * torch.einsum("nhvk,nhk->nhv", updated, q[tokens])).to(
            output.dtype
        )
        if keep_steps:
            steps.append(updated)
    return output, state, steps


def max_abs_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return float((actual.float() - expected.float()).abs().max().item())


def time_calls(run, first: int, args) -> float:
    """Median per-call time in us through bench_gpu_time with the --timer backend;
    call i uses input set (first + i), cycling the rotation if there is one."""
    counter = itertools.count(first)
    return (
        statistics.median(
            bench_gpu_time(lambda: run(next(counter)), **bench_kwargs(args))
        )
        * 1e3
    )


def compulsory_bytes(
    case: Case,
    state_dtype: torch.dtype,
    beta_dtype: torch.dtype = BETA_DTYPE,
) -> tuple[int, int]:
    """(DRAM traffic, distinct storage) of one call at the actual dtypes.

    Traffic counts every read and write; storage counts each byte once.
    """
    tokens = sum(case.seq_lens)
    sequences = len(case.seq_lens)
    heads, dim = case.heads, case.head_dim
    activations = (
        tokens * heads * (5 * dim * INPUT_DTYPE.itemsize + beta_dtype.itemsize)
    )
    parameters = heads * (1 + dim) * 4
    one_state = heads * dim * dim * state_dtype.itemsize
    # MTP keeps a state per draft token.
    state_writes = tokens if case.mode == "mtp" else sequences
    traffic = activations + parameters + (sequences + state_writes) * one_state
    slots = max(sequences, state_writes)
    storage = activations + parameters + slots * one_state
    return traffic, storage


def benchmark_case(
    case: Case,
    backend: str,
    state_dtype: torch.dtype,
    lower_bound: float | None,
    args,
    seed: int,
):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    heads, dim = case.heads, case.head_dim
    tokens = sum(case.seq_lens)
    sequences = len(case.seq_lens)
    # MTP stores one state per token, so each sequence owns seq_len slots.
    columns = case.seq_lens[0] if case.mode == "mtp" else 1
    strided = args.strided and case.mode != "prefill"
    moved, footprint = compulsory_bytes(
        case, state_dtype, INPUT_DTYPE if strided else BETA_DTYPE
    )
    rotate_bytes = args.rotate_mb * 1024 * 1024
    sets = max(1, math.ceil(rotate_bytes / footprint)) if rotate_bytes else 1

    # Each input set reads and writes its own random slots of a shared pool,
    # as distinct requests would in a serving state cache.
    span = sequences * columns
    pool_slots = max(256, 2 * span, sets * span)
    slots = rng.sample(range(pool_slots), sets * span)
    state = (torch.randn((pool_slots, heads, dim, dim), device="xpu") * 0.05).to(
        state_dtype
    )
    a_log = torch.randn(heads, device="xpu") * 0.1
    dt_bias = torch.randn((heads, dim), device="xpu") * 0.1
    cu_seqlens = torch.tensor(
        [0, *itertools.accumulate(case.seq_lens)], dtype=torch.int32, device="xpu"
    )
    scale = dim**-0.5
    input_sets = []
    for index in range(sets):
        inputs = make_inputs(tokens, heads, dim, strided)
        indices = torch.tensor(
            slots[index * span : (index + 1) * span], dtype=torch.int32, device="xpu"
        )
        inputs["indices"] = (
            indices.view(sequences, columns) if case.mode == "mtp" else indices
        )
        input_sets.append(inputs)

    def run(i):
        x = input_sets[i % sets]
        if case.mode == "prefill":
            return kda_prefill(
                x["q"],
                x["k"],
                x["v"],
                x["g"],
                x["beta"],
                cu_seqlens,
                a_log,
                dt_bias,
                lower_bound=lower_bound,
                scale=scale,
                initial_state=state,
                state_indices=x["indices"],
            )[0]
        if case.mode == "decode":
            return kda_decode(
                x["q"],
                x["k"],
                x["v"],
                x["g"],
                x["beta"],
                state,
                x["indices"],
                a_log,
                dt_bias,
                lower_bound=lower_bound,
                scale=scale,
                out=x["out"],
            )
        # Uniform draft length: [B, T, H, D] views; column 0 of the indices
        # is the last accepted state.
        shape = (sequences, columns, heads, dim)
        return kda_mtp(
            x["q"].view(shape),
            x["k"].view(shape),
            x["v"].view(shape),
            x["g"].view(shape),
            x["beta"].view(sequences, columns, heads),
            state,
            x["indices"],
            a_log,
            dt_bias,
            lower_bound=lower_bound,
            scale=scale,
            out=x["out"].view(shape),
        )

    output_error = state_error = None
    if args.check:
        x = input_sets[0]
        slot_table = x["indices"].view(sequences, columns).long()
        initial_state = state[slot_table[:, 0]].float()
        actual = run(0).reshape(tokens, heads, dim)
        expected, final_state, steps = kda_reference(
            x,
            a_log,
            dt_bias,
            case.seq_lens,
            initial_state,
            lower_bound,
            scale,
            keep_steps=case.mode == "mtp",
        )
        output_error = max_abs_error(actual, expected)
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
        # MTP stores the state after token t in column t.
        expected_states = steps if case.mode == "mtp" else [final_state]
        state_error = 0.0
        for column, expected_state in enumerate(expected_states):
            actual_state = state[slot_table[:, column]].float()
            state_error = max(state_error, max_abs_error(actual_state, expected_state))
            torch.testing.assert_close(
                actual_state, expected_state, rtol=2e-2, atol=2e-2
            )
        del actual, expected, final_state, steps, expected_states, actual_state

    # Touch every set once before timing when inputs rotate.
    for i in range(sets):
        run(i)
    torch.xpu.synchronize()
    latency_us = time_calls(run, sets, args)

    seconds = latency_us * 1e-6
    flops = tokens * heads * (7 * dim * dim + 2 * dim)
    return {
        "mode": case.mode,
        "backend": backend,
        "case": case.name,
        "tokens": tokens,
        "sequences": sequences,
        "heads": heads,
        "head_dim": dim,
        "state_dtype": str(state_dtype).removeprefix("torch."),
        "latency_us": latency_us,
        "tflops": flops / seconds / 1e12,
        "effective_gbps": moved / seconds / 1e9,
        "ai": flops / moved,
        **(
            {"output_max_abs": output_error, "state_max_abs": state_error}
            if args.check
            else {}
        ),
    }


def record(row, case_set: str, timer: str, status: str = "OK"):
    """Hand one finished case to the regression harness (no-op outside it)."""
    name = (
        f"{case_set}/{row['mode']}/{row['backend']}/{row['case']}/{row['state_dtype']}"
    )
    reporter.record(
        name,
        row.get("latency_us"),
        metric="device" if timer == "profiler" else "e2e",
        status=status,
        tflops=row.get("tflops"),
        bw_gbs=row.get("effective_gbps"),
    )


def print_markdown(rows, check: bool):
    header = [
        "mode",
        "backend",
        "case",
        "tokens",
        "seqs",
        "H",
        "D",
        "state",
        "latency us",
        "TFLOPS",
        "eff GB/s",
        "AI",
    ]
    if check:
        header += ["out max abs", "state max abs"]
    text_columns = {"mode", "backend", "case", "state"}
    print("| " + " | ".join(header) + " |")
    print("|" + "|".join("---" if h in text_columns else "---:" for h in header) + "|")
    for row in rows:
        cells = [
            row["mode"],
            row["backend"],
            row["case"],
            str(row["tokens"]),
            str(row["sequences"]),
            str(row["heads"]),
            str(row["head_dim"]),
            row["state_dtype"],
            f"{row['latency_us']:.3f}",
            f"{row['tflops']:.3f}",
            f"{row['effective_gbps']:.1f}",
            f"{row['ai']:.2f}",
        ]
        if check:
            cells += [f"{row['output_max_abs']:.3e}", f"{row['state_max_abs']:.3e}"]
        print("| " + " | ".join(cells) + " |")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--mode",
        choices=("prefill", "decode", "mtp", "all"),
        default="all",
        help="all runs prefill, decode and MTP (prefill only with --seqlen)",
    )
    parser.add_argument(
        "--case-set", choices=(*PREFILL_CASE_SETS, *MODEL_HEADS), default="smoke"
    )
    parser.add_argument(
        "--tp",
        type=int,
        nargs="+",
        choices=TP_SIZES,
        help="Model sets: TP sizes (default: all of 1 2 4 8)",
    )
    parser.add_argument(
        "--seqlen",
        type=int,
        nargs="+",
        help="Model sets: prefill sequence lengths (default: the grid)",
    )
    parser.add_argument(
        "--batch",
        type=int,
        nargs="+",
        help="Model sets: batch sizes; with --seqlen (or for decode/MTP) run "
        "exactly these, otherwise filter the prefill grid",
    )
    parser.add_argument(
        "--num-spec",
        type=int,
        default=3,
        help="MTP speculative tokens per sequence (tokens = num_spec + 1)",
    )
    parser.add_argument(
        "--strided", action="store_true",
        help="Decode/MTP: pass q/k/v/g/beta as row-strided views into one "
             "fused bf16 buffer (bf16 beta) instead of contiguous tensors",
    )
    parser.add_argument(
        "--state-dtype", choices=tuple(STATE_DTYPES), default="bfloat16"
    )
    gate = parser.add_mutually_exclusive_group()
    gate.add_argument(
        "--lower-bound",
        type=float,
        default=-5.0,
        help="Bounded sigmoid gate lower bound (default: -5.0)",
    )
    gate.add_argument(
        "--softplus",
        action="store_true",
        help="Use the softplus gate instead of the bounded sigmoid gate",
    )
    parser.add_argument(
        "--prefill-backends",
        nargs="+",
        choices=tuple(PREFILL_BACKEND_ENV),
        default=["default"],
        help="Prefill backends to compare; every prefill case runs on each "
        "(default: default, the unset DEEPKLOX_KDA_PREFILL_BACKEND).",
    )
    add_bench_args(parser, warmup=5, iters=25)
    parser.set_defaults(timer="profiler")
    parser.add_argument(
        "--rotate-mb",
        type=int,
        default=0,
        help="0 (default): cold L2 comes from bench_gpu_time's sweep; >0 additionally "
        "cycles distinct input sets spanning this much traffic",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check against the torch reference before timing and report "
        "max abs errors (slow for long sequences)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()

    if args.warmup < 0 or args.rotate_mb < 0 or args.num_spec < 0 or args.iters < 0:
        parser.error(
            "--warmup, --iters, --rotate-mb and --num-spec must be non-negative "
            "(0 iters/warmup: time-based sizing)"
        )
    lower_bound = None if args.softplus else args.lower_bound
    if lower_bound is not None and lower_bound >= 0:
        parser.error("--lower-bound must be negative")
    if args.case_set not in MODEL_HEADS and (args.tp or args.seqlen or args.batch):
        parser.error("--tp, --seqlen and --batch only apply to model case sets")
    if args.seqlen and args.mode in ("decode", "mtp"):
        parser.error("--seqlen only applies to prefill")
    if min(args.seqlen or [1]) <= 0 or min(args.batch or [1]) <= 0:
        parser.error("--seqlen and --batch must be positive")
    state_dtype = STATE_DTYPES[args.state_dtype]
    cases = build_cases(args)
    if not cases:
        parser.error("no case matches the given filters")
    print(bench_mode_line(args), file=sys.stderr)

    rows = []
    for ordinal, case in enumerate(cases):
        prefill = case.mode == "prefill"
        for backend in args.prefill_backends if prefill else ["default"]:
            shown = backend if prefill else "-"
            try:
                with prefill_backend(backend):
                    row = benchmark_case(
                        case,
                        shown,
                        state_dtype,
                        lower_bound,
                        args,
                        args.seed + ordinal,
                    )
            except (AssertionError, torch.OutOfMemoryError) as e:
                if not reporter.enabled():
                    raise
                status = (
                    "OOM" if isinstance(e, torch.OutOfMemoryError) else "CHECK_FAIL"
                )
                record(
                    {
                        "mode": case.mode,
                        "backend": shown,
                        "case": case.name,
                        "state_dtype": str(state_dtype).removeprefix("torch."),
                    },
                    args.case_set,
                    args.timer,
                    status,
                )
                print(f"{status}: {case.mode} {case.name}: {e}", file=sys.stderr)
                torch.xpu.empty_cache()
                continue
            record(row, args.case_set, args.timer)
            rows.append(row)
            print(
                f"done: {case.mode} {row['backend']} {case.name} "
                f"{row['latency_us']:.3f} us",
                file=sys.stderr,
                flush=True,
            )
        torch.xpu.empty_cache()

    print_markdown(rows, args.check)
    gate_label = (
        "softplus gate"
        if lower_bound is None
        else f"sigmoid gate, lower_bound={lower_bound}"
    )
    timer_label = bench_mode_line(args)
    if args.timer == "profiler":
        timer_label += "; first-kernel-start to last-kernel-end span, including inter-kernel gaps"
    rotate_label = (
        f"inputs rotated over {args.rotate_mb} MB"
        if args.rotate_mb
        else "one input set"
    )
    print(f"\nCase set {args.case_set}; {gate_label}.")
    print(f"Latency: {timer_label}; {rotate_label}.")
    print(
        "TFLOPS counts T*H*(7*D^2 + 2*D); scale by 6/7 (prefill) or 8/7 "
        "(decode) for FlashInfer's 6*T*H*D^2 / 8*T*H*D^2."
    )
    print("Effective GB/s and AI use compulsory traffic, not measured bytes.")

    if args.csv:
        with args.csv.open("w", newline="") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
