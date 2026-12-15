# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Input generation and checking for the XPU FP8 QSA prefill benchmark.

Every tensor is built on the CPU with an explicit ``torch.Generator`` seed and
only then copied to the device. Q/K/V are e4m3 with one host-float scale
per tensor, and output is bf16.

Shapes follow a representative deployment prefill case for Qwen3.8-Flash-Next at TP2,
batch=1, 32K context::

    Q       [32768, 12, 256]  e4m3
    K/V     [40, 832, 1, 256] e4m3   (40 * 832 = 33280 cached tokens)
    indices [32768, 2051]     int32  (-1 padded)
    seq_len 32768

The selection buffer is built the way vLLM's ``qsa_expand_block_indices`` does
for a causal prefill: each row at position ``p`` picks the top ``BLOCK_TOPK``
visible compression groups, expands each to ``RATIO`` tokens, and appends the
incomplete causal tail.  2051 = 512 * 4 + 3 is exactly the widest row that can
occur.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass

import torch

HEAD_DIM = 256
BLOCK_TOPK = 512
RATIO = 4
WIDTH = BLOCK_TOPK * RATIO + RATIO - 1  # 2051

# Fixed so the generator draw order does not depend on host memory.
INDEX_CHUNK_ROWS = 2048

# Q/K/V use e4m3; 448 is its finite max.
FP8_DTYPE = getattr(torch, "float8_e4m3fn", None)
FP8_MAX = 448.0

# Populated by the report_* helpers for machine-readable output.
RESULT: dict[str, object] = {}


@dataclass(frozen=True)
class PrefillCase:
    """Qwen3.8-Flash-Next QSA prefill, TP2, batch=1, 32K context."""

    ctx: int = 32768
    num_reqs: int = 1
    num_q_heads: int = 12
    num_kv_heads: int = 1
    page_size: int = 832
    head_dim: int = HEAD_DIM
    seed: int = 0

    @property
    def rows(self) -> int:
        return self.ctx * self.num_reqs

    @property
    def pages_per_req(self) -> int:
        return math.ceil(self.ctx / self.page_size)

    @property
    def num_blocks(self) -> int:
        return self.pages_per_req * self.num_reqs

    @property
    def sm_scale(self) -> float:
        return self.head_dim**-0.5

    def describe(self) -> str:
        return (
            f"ctx={self.ctx} reqs={self.num_reqs} rows={self.rows} "
            f"heads={self.num_q_heads}/{self.num_kv_heads} "
            f"head_dim={self.head_dim} page={self.page_size} "
            f"blocks={self.num_blocks} width={WIDTH} seed={self.seed}"
        )


@dataclass
class QsaInputs:
    q: torch.Tensor
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    indices: torch.Tensor
    block_table: torch.Tensor
    token_to_req: torch.Tensor


def emit_result() -> None:
    """Print the collected metrics as one scrapable line."""
    if RESULT:
        print("##RESULT## " + json.dumps(RESULT, sort_keys=True))


def _row_indices(ctx: int, pos: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """[len(pos), WIDTH] int32 logical token ids, -1 where unselected."""
    groups = ctx // RATIO
    rows = pos.numel()
    col = torch.arange(groups)
    scores = torch.rand(rows, groups, generator=gen)
    visible = (pos + 1) // RATIO
    scores = scores.masked_fill(col[None, :] >= visible[:, None], -float("inf"))
    k = min(BLOCK_TOPK, groups)
    sel = torch.topk(scores, k, dim=-1, sorted=True).indices.to(torch.int32)
    if k < BLOCK_TOPK:
        sel = torch.cat(
            [sel, torch.zeros(rows, BLOCK_TOPK - k, dtype=torch.int32)], dim=1
        )

    complete = visible.clamp(max=BLOCK_TOPK)
    cols = torch.arange(WIDTH)
    expanded = complete[:, None] * RATIO
    is_exp = cols[None, :] < expanded
    rank = (cols // RATIO).clamp(max=BLOCK_TOPK - 1)
    tok_exp = sel[:, rank].long() * RATIO + (cols % RATIO)[None, :]
    tail_start = visible * RATIO
    tail_count = pos + 1 - tail_start
    toff = cols[None, :] - expanded
    is_tail = (~is_exp) & (toff < tail_count[:, None]) & (toff < RATIO - 1)
    tok = torch.where(is_exp, tok_exp, tail_start[:, None] + toff)
    valid = (is_exp | is_tail) & (tok >= 0) & (tok < ctx)
    return torch.where(valid, tok, torch.full_like(tok, -1)).to(torch.int32)


def build_inputs(case: PrefillCase) -> QsaInputs:
    """Deterministic CPU tensors; identical on every host for a given seed."""
    gen = torch.Generator().manual_seed(case.seed)

    def randn_bf16(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=gen, dtype=torch.float32).to(
            torch.bfloat16
        )

    q = randn_bf16(case.rows, case.num_q_heads, case.head_dim)
    k_cache = randn_bf16(
        case.num_blocks, case.page_size, case.num_kv_heads, case.head_dim
    )
    v_cache = randn_bf16(
        case.num_blocks, case.page_size, case.num_kv_heads, case.head_dim
    )
    block_table = (
        torch.randperm(case.num_blocks, generator=gen)
        .to(torch.int32)
        .view(case.num_reqs, case.pages_per_req)
        .contiguous()
    )

    rows_per_req = case.ctx
    chunks = []
    for _ in range(case.num_reqs):
        for start in range(0, rows_per_req, INDEX_CHUNK_ROWS):
            stop = min(start + INDEX_CHUNK_ROWS, rows_per_req)
            chunks.append(_row_indices(case.ctx, torch.arange(start, stop), gen))
    indices = torch.cat(chunks)

    token_to_req = (
        torch.arange(case.num_reqs, dtype=torch.int32)
        .repeat_interleave(rows_per_req)
        .contiguous()
    )
    return QsaInputs(q, k_cache, v_cache, indices, block_table, token_to_req)


def quantize_fp8(tensor: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Per-tensor e4m3 quantization, returning the tensor and its host scale.

    Matches vLLM's KV-cache quantization contract: one float scale per cache
    tensor, applied at dequant time as ``fp8.float() * scale``.  Done on the
    CPU so the FP8 input remains deterministic.
    """
    if FP8_DTYPE is None:
        raise RuntimeError("this PyTorch build has no float8_e4m3fn dtype")
    amax = tensor.detach().float().abs().max().item()
    scale = amax / FP8_MAX if amax > 0 else 1.0
    quantized = (tensor.float() / scale).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)
    return quantized.contiguous(), scale


def dequantize_fp8(tensor: torch.Tensor, scale: float) -> torch.Tensor:
    return tensor.float() * scale


def checksum(tensor: torch.Tensor) -> str:
    raw = tensor.detach().cpu().contiguous().flatten().view(torch.uint8)
    return hashlib.blake2b(raw.numpy().tobytes(), digest_size=8).hexdigest()


def print_checksums(inputs: QsaInputs) -> None:
    print("input checksums (must match across platforms):")
    for name in ("q", "k_cache", "v_cache", "indices", "block_table", "token_to_req"):
        tensor = getattr(inputs, name)
        print(f"  {name:<13} {tuple(tensor.shape)!s:<24} {checksum(tensor)}")


def to_device(inputs: QsaInputs, device: torch.device) -> QsaInputs:
    return QsaInputs(
        *(
            getattr(inputs, f).to(device, non_blocking=False)
            for f in (
                "q",
                "k_cache",
                "v_cache",
                "indices",
                "block_table",
                "token_to_req",
            )
        )
    )


def sample_rows(num_rows: int, count: int, seed: int = 1) -> torch.Tensor:
    """Deterministic row sample, always including the causal edge rows."""
    if count <= 0:
        return torch.empty(0, dtype=torch.long)
    gen = torch.Generator().manual_seed(seed)
    picked = torch.randperm(num_rows, generator=gen)[:count]
    edges = torch.tensor([0, 1, 2, 3, num_rows // 2, num_rows - 1])
    return torch.cat([picked, edges]).unique()


def reference_rows(
    inputs: QsaInputs,
    rows: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    """FP32 sparse-GQA reference for the given rows, on the inputs' device."""
    q, k_cache, v_cache = inputs.q, inputs.k_cache, inputs.v_cache
    page_size, num_kv, head_dim = k_cache.shape[1], k_cache.shape[2], k_cache.shape[3]
    group = q.shape[1] // num_kv
    flat_k = k_cache.reshape(-1, num_kv, head_dim)
    flat_v = v_cache.reshape(-1, num_kv, head_dim)
    out = torch.zeros(
        rows.numel(), q.shape[1], head_dim, dtype=torch.float32, device=q.device
    )
    for i, row in enumerate(rows.tolist()):
        selection = inputs.indices[row]
        token = selection[selection >= 0].long()
        if token.numel() == 0:
            continue
        req = int(inputs.token_to_req[row])
        physical = (
            inputs.block_table[req, token // page_size].long() * page_size
            + token % page_size
        )
        keys = flat_k[physical].float()
        values = flat_v[physical].float()
        query = q[row].float().view(num_kv, group, head_dim)
        logits = torch.einsum("kgd,tkd->kgt", query, keys) * sm_scale
        probabilities = torch.softmax(logits, dim=-1)
        out[i] = torch.einsum("kgt,tkd->kgd", probabilities, values).reshape(
            -1, head_dim
        )
    return out


def report_accuracy(
    out: torch.Tensor,
    inputs: QsaInputs,
    rows: torch.Tensor,
    sm_scale: float,
    rtol: float = 2e-2,
) -> bool:
    reference = reference_rows(inputs, rows.to(out.device), sm_scale)
    actual = out[rows.to(out.device)].float()
    delta = (actual - reference).abs()
    max_abs = delta.max().item()
    scale = reference.abs().max().clamp(min=1e-6)
    max_rel = (max_abs / scale).item()
    cosine = torch.nn.functional.cosine_similarity(
        actual.flatten(), reference.flatten(), dim=0
    ).item()
    ok = max_rel <= rtol and cosine >= 1.0 - rtol
    RESULT.update(
        check_rows=rows.numel(),
        max_abs=max_abs,
        max_rel=max_rel,
        cosine=cosine,
        accuracy="PASS" if ok else "FAIL",
    )
    print(
        f"accuracy over {rows.numel()} rows: max_abs_err={max_abs:.3e} "
        f"max_rel_err={max_rel:.3e} cosine={cosine:.6f} "
        f"-> {'PASS' if ok else 'FAIL'}"
    )
    return ok


def time_op(fn, args: argparse.Namespace) -> float:
    """Mean milliseconds per call through ``benchmarks.utils.bench_gpu_time``
    (cold L2 before each call; ``--l2-flush`` / ``--timer`` of :func:`_add_run_args`)."""
    try:
        from benchmarks.utils import bench_gpu_time, bench_kwargs
    except ModuleNotFoundError:
        from utils import bench_gpu_time, bench_kwargs

    ms = bench_gpu_time(fn, **bench_kwargs(args))
    return sum(ms) / len(ms)


def _self_device_us(event) -> float:
    """Self device time in microseconds, across torch profiler naming eras."""
    for attr in (
        "self_device_time_total",
        "self_xpu_time_total",
    ):
        value = getattr(event, attr, None)
        if value:
            return float(value)
    return 0.0


def report_profile(
    fn, device_module, activity, iters: int, measured_ms: float
) -> dict[str, float]:
    """Cross-check the event-timed latency against profiled device time.

    Sums the self time of every non-CPU profiler event, so the total is real
    kernel occupancy rather than wall time around the launch.  Returns the
    per-kernel ms/iter so callers can group kernels into pipeline stages.
    """
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile

    fn()
    device_module.synchronize()
    with profile(activities=[ProfilerActivity.CPU, activity]) as prof:
        for _ in range(iters):
            fn()
        device_module.synchronize()

    kernels: dict[str, list[float]] = {}
    for event in prof.events():
        if event.device_type == DeviceType.CPU:
            continue
        micros = _self_device_us(event)
        if micros:
            kernels.setdefault(event.name, []).append(micros)

    total_us = sum(sum(v) for v in kernels.values())
    if not total_us:
        print("profile: no device events captured")
        return {}

    print(f"profile over {iters} iters -- device kernels:")
    for name, times in sorted(kernels.items(), key=lambda kv: -sum(kv[1])):
        total = sum(times)
        print(
            f"  {name[:56]:<56} calls={len(times) // iters:>3}/iter "
            f"{total / iters / 1000:8.3f} ms/iter  {100 * total / total_us:5.1f}%"
        )
    device_ms = total_us / iters / 1000
    drift = (device_ms - measured_ms) / measured_ms * 100
    print(
        f"profile: device={device_ms:.3f} ms/iter  measured={measured_ms:.3f} ms/iter"
        f"  delta={drift:+.1f}%"
    )
    return {name: sum(times) / iters / 1000 for name, times in kernels.items()}


def report_performance(
    label: str,
    ms: float,
    case: PrefillCase,
    pairs: int,
    selection_width: int,
    kv_elem_bytes: int = 1,
) -> None:
    """pairs = total (row, selected token) attended entries.

    ``kv_elem_bytes`` is 1 for an fp8-e4m3 cache.
    """
    kv_bytes = pairs * case.num_kv_heads * case.head_dim * 2 * kv_elem_bytes  # K and V
    # QK^T and PV, 2 flops each per (query head, head_dim) element.
    flops = pairs * case.num_q_heads * case.head_dim * 4
    RESULT.update(
        label=label,
        ms=ms,
        pairs=pairs,
        selection_width=selection_width,
        tb_s=kv_bytes / ms / 1e9,
        tflop_s=flops / ms / 1e9,
        rows=case.rows,
        num_q_heads=case.num_q_heads,
        num_kv_heads=case.num_kv_heads,
        page_size=case.page_size,
        num_blocks=case.num_blocks,
    )
    print(
        f"{label}: {ms:.3f} ms  "
        f"sel_width={selection_width} pairs={pairs / 1e6:.2f}M  "
        f"{kv_bytes / ms / 1e9:.2f} TB/s sel-KV  "
        f"{flops / ms / 1e9:.1f} TFLOP/s"
    )


def _add_run_args(parser: argparse.ArgumentParser, check_rows: int) -> None:
    try:
        from benchmarks.utils import add_bench_args
    except ModuleNotFoundError:
        from utils import add_bench_args

    parser.add_argument("--seed", type=int, default=0)
    add_bench_args(parser, warmup=3, iters=10)
    parser.add_argument(
        "--check-rows",
        type=int,
        default=check_rows,
        help="rows sampled for the fp32 accuracy check; 0 disables it",
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=2e-2,
        help="relative tolerance for the accuracy check",
    )
    parser.add_argument("--profile", action="store_true")


def base_arg_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--ctx", type=int, default=32768)
    parser.add_argument("--num-reqs", type=int, default=1)
    parser.add_argument("--heads", type=int, default=12)
    parser.add_argument("--kv-heads", type=int, default=1)
    parser.add_argument("--page-size", type=int, default=832)
    _add_run_args(parser, check_rows=64)
    return parser


def case_from_args(args: argparse.Namespace) -> PrefillCase:
    return PrefillCase(
        ctx=args.ctx,
        num_reqs=args.num_reqs,
        num_q_heads=args.heads,
        num_kv_heads=args.kv_heads,
        page_size=args.page_size,
        seed=args.seed,
    )
