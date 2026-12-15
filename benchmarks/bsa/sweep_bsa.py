#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import argparse
import csv
import gc
import math
import os
import statistics
from pathlib import Path

import torch

try:
    from benchmarks.regression import reporter
    from benchmarks.utils import bench_gpu_time, bench_kwargs
except ModuleNotFoundError:
    from regression import reporter
    from utils import bench_gpu_time, bench_kwargs
from deepklox import BSA, _C
from deepklox.bsa_interface import _HAS_BSA64, _HAS_BSA_BF16


SHAPES = (
    ("720P_5s", 1, 29696, 30080),
    ("720P_5s", 2, 59520, 60160),
    ("720P_10s", 1, 117120, 117824),
    ("720P_10s", 2, 234240, 235712),
    ("720P_15s", 1, 174720, 175552),
    ("720P_15s", 2, 349440, 351168),
    ("720P_20s", 1, 232320, 233280),
    ("720P_20s", 2, 464640, 466560),
    ("720P_25s", 1, 289920, 290944),
    ("720P_25s", 2, 579840, 581952),
    ("720P_30s", 1, 347520, 348672),
    ("720P_30s", 2, 695040, 697408),
)
HEADS = 40
HEAD_DIM = 128
DEFAULT_BLOCK_SIZES = {"fp8": 64, "bf16": 128}


def _csv_values(value: str) -> tuple[str, ...]:
    values = tuple(item.strip() for item in value.split(",") if item.strip())
    if not values:
        raise argparse.ArgumentTypeError("expected at least one value")
    return values


def _sparsities(value: str) -> tuple[float, ...]:
    try:
        values = tuple(float(item) for item in _csv_values(value))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "sparsities must be comma-separated numbers"
        ) from error
    if any(not 0.0 <= item < 1.0 for item in values):
        raise argparse.ArgumentTypeError("sparsities must be in [0, 1)")
    return values


def _pairs(value: str) -> tuple[int, ...]:
    if value == "all":
        return (1, 2)
    try:
        values = tuple(int(item) for item in _csv_values(value))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "pairs must be comma-separated integers"
        ) from error
    if any(item not in (1, 2) for item in values):
        raise argparse.ArgumentTypeError("pairs must contain only 1 or 2")
    return values


def _pairs_hw(value: str) -> tuple[int, int]:
    try:
        height, width = (int(item) for item in _csv_values(value))
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected H,W integers") from error
    if height <= 0 or width <= 0:
        raise argparse.ArgumentTypeError("H and W must be positive")
    return height, width


def _corr(value: str) -> tuple[float, float, float]:
    try:
        values = tuple(float(item) for item in _csv_values(value))
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected T,H,W numbers") from error
    if len(values) != 3 or any(item < 1.0 for item in values):
        raise argparse.ArgumentTypeError(
            "expected three correlation lengths >= 1"
        )
    return values


def _tile(value: str) -> tuple[int, int, int]:
    try:
        values = tuple(int(item) for item in _csv_values(value))
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected T,H,W integers") from error
    if len(values) != 3 or any(item <= 0 for item in values):
        raise argparse.ArgumentTypeError("expected three positive integers")
    return values


def _cases(value: str) -> tuple[tuple[str, int], ...] | None:
    if value == "all":
        return None
    cases = []
    for item in _csv_values(value):
        try:
            scenario, pair = item.rsplit(":", 1)
            pair = int(pair)
        except ValueError as error:
            raise argparse.ArgumentTypeError(
                "cases must use SCENARIO:PAIR entries"
            ) from error
        if pair not in (1, 2):
            raise argparse.ArgumentTypeError("case pairs must be 1 or 2")
        cases.append((scenario, pair))
    return tuple(cases)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sweep the public Xe3P BSA FP8 or BF16 implementation."
    )
    parser.add_argument(
        "--precision", choices=("fp8", "bf16"), required=True
    )
    parser.add_argument("--block-size", type=int, choices=(64, 128))
    parser.add_argument(
        "--tensor-layout", choices=("hnd", "nhd"), default="hnd"
    )
    parser.add_argument(
        "--scenarios",
        type=_csv_values,
        default=("all",),
        help="comma-separated scenario names or all",
    )
    parser.add_argument("--pairs", type=_pairs, default=(1, 2))
    parser.add_argument(
        "--cases",
        type=_cases,
        default=None,
        help="exact SCENARIO:PAIR entries; overrides --scenarios and --pairs",
    )
    parser.add_argument(
        "--sparsities",
        type=_sparsities,
        default=_sparsities("0.5,0.6,0.7,0.8,0.9"),
    )
    parser.add_argument(
        "--index-mode",
        choices=("route", "random_rows"),
        default="route",
        help=(
            "route (default): indices from the real BSA router on the generated Q/K; "
            "random_rows: an independent sorted unique random mask per row "
            "(cudnn-bsa ref/bench_bsa_ref.py)"
        ),
    )
    parser.add_argument(
        "--qkv-mode",
        choices=("iid", "video"),
        default="iid",
        help=(
            "iid: independent N(0,1) Q/K/V; video: Q and K share a smooth "
            "3D (t,h,w) content field plus iid noise, emulating DiT video "
            "activations so the router sees spatio-temporal structure"
        ),
    )
    parser.add_argument(
        "--video-hw",
        type=_pairs_hw,
        default=(45, 80),
        help="latent tokens per frame as H,W in raster order (default 45,80)",
    )
    parser.add_argument(
        "--video-corr",
        type=_corr,
        default=(4.0, 8.0, 8.0),
        help=(
            "content correlation lengths T,H,W in latent frames/tokens; "
            "larger values give smoother content and longer selected runs"
        ),
    )
    parser.add_argument(
        "--video-noise",
        type=float,
        default=1.0,
        help=(
            "std of per-token iid noise relative to the unit content field; "
            "route-block pooling averages it down by sqrt(block), so values "
            "around sqrt(block) and above approach random routing"
        ),
    )
    parser.add_argument(
        "--video-tile",
        type=_tile,
        default=None,
        help=(
            "T,H,W 3D token tile (product == --block-size); reorders video "
            "Q/K/V tile-major, zero-pads edge tiles, and passes the KV "
            "valid counts as cuDNN block_sizes"
        ),
    )
    parser.add_argument(
        "--no-block-sizes",
        action="store_true",
        help="with --video-tile, keep the padding but omit block_sizes (A/B)",
    )
    parser.add_argument(
        "--index-seed", type=int, default=11000, help="random-index seed base"
    )
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.block_size is None:
        args.block_size = DEFAULT_BLOCK_SIZES[args.precision]
    valid_blocks = (64,) if args.precision == "fp8" else (128,)
    if args.block_size not in valid_blocks:
        parser.error(
            f"--block-size must be one of {valid_blocks} for "
            f"{args.precision}"
        )
    if args.warmup < 0 or args.iterations <= 0:
        parser.error("--warmup must be non-negative and --iterations positive")
    if args.video_noise < 0.0:
        parser.error("--video-noise must be non-negative")
    if args.video_tile is not None:
        if args.qkv_mode != "video":
            parser.error("--video-tile requires --qkv-mode video")
        if math.prod(args.video_tile) != args.block_size:
            parser.error(
                f"--video-tile product must equal --block-size "
                f"({args.block_size})"
            )
    if args.output is None and reporter.enabled():
        args.output = Path(os.devnull)  # the harness reads records, not the CSV
    elif args.output is None:
        args.output = Path(__file__).with_name(
            f"bsa_{args.precision}_{args.tensor_layout}_results.csv"
        )
    return args


def _random_tensor(
    sequence: int, seed: int, tensor_layout: str
) -> torch.Tensor:
    shape = (
        (1, HEADS, sequence, HEAD_DIM)
        if tensor_layout == "hnd"
        else (1, sequence, HEADS, HEAD_DIM)
    )
    tensor = torch.empty(shape, dtype=torch.bfloat16, device="xpu")
    generator = torch.Generator(device="xpu").manual_seed(seed)
    chunk_dim = 1 if tensor_layout == "nhd" else 2
    chunk = 8192
    for start in range(0, sequence, chunk):
        slices = [slice(None)] * 4
        slices[chunk_dim] = slice(start, min(start + chunk, sequence))
        tensor[tuple(slices)].normal_(generator=generator)
    return tensor


def _empty_tensor(sequence: int, tensor_layout: str) -> torch.Tensor:
    shape = (
        (1, HEADS, sequence, HEAD_DIM)
        if tensor_layout == "hnd"
        else (1, sequence, HEADS, HEAD_DIM)
    )
    return torch.empty(shape, dtype=torch.bfloat16, device="xpu")


def _head_view(tensor: torch.Tensor, head: int, tensor_layout: str):
    return tensor[0, head] if tensor_layout == "hnd" else tensor[0, :, head]


def _tile_order(
    sequence: int,
    frames: int,
    hw: tuple[int, int],
    tile: tuple[int, int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tile-major token order for a t-major raster ``(t, h, w)`` grid.

    Returns ``perm`` (raster token id per padded slot, ``-1`` for padding)
    and the int32 valid-token count per block. Each block is one 3D tile
    with its valid tokens first, matching cuDNN ``block_sizes``; edge tiles
    are short and fully empty tiles are dropped.
    """
    height, width = hw
    tt, th, tw = tile
    grid = (
        math.ceil(frames / tt) * tt,
        math.ceil(height / th) * th,
        math.ceil(width / tw) * tw,
    )
    ids = torch.full(grid, -1, dtype=torch.long)
    raster = torch.arange(frames * height * width).view(frames, height, width)
    raster[raster >= sequence] = -1
    ids[:frames, :height, :width] = raster
    tiles = (
        ids.view(grid[0] // tt, tt, grid[1] // th, th, grid[2] // tw, tw)
        .permute(0, 2, 4, 1, 3, 5)
        .reshape(-1, tt * th * tw)
    )
    order = (tiles < 0).to(torch.int8).argsort(dim=1, stable=True)
    tiles = tiles.gather(1, order)
    sizes = (tiles >= 0).sum(dim=1)
    keep = sizes > 0
    return tiles[keep].reshape(-1), sizes[keep].to(torch.int32)


def _video_qkv(
    sq: int,
    skv: int,
    seed: int,
    tensor_layout: str,
    hw: tuple[int, int],
    corr: tuple[float, float, float],
    noise: float,
    tile: tuple[int, int, int] | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Q/K sharing a smooth per-head (t,h,w) content field plus iid noise.

    Tokens are laid out t-major, raster (h,w) within a frame. Each head draws
    a coarse Gaussian field and upsamples it trilinearly, so tokens close in
    space or time carry similar content. Q and K both see that content, so
    pooled Q.K scores favour nearby blocks and similar-content regions the
    way DiT video attention does. Per-head correlation lengths are jittered
    in [0.5x, 2x] so heads differ in how local their routing is.

    With ``tile``, Q/K/V are reordered tile-major and edge tiles are padded
    with zeros; the per-block KV valid counts are returned as ``block_sizes``.
    """
    height, width = hw
    frame = height * width
    sequence = max(sq, skv)
    frames = math.ceil(sequence / frame)
    perms = [None, None]
    block_sizes = None
    if tile is not None:
        perms = [
            _tile_order(length, frames, hw, tile)[0].to("xpu")
            for length in (sq, skv)
        ]
        block_sizes = _tile_order(skv, frames, hw, tile)[1].to("xpu")
    lengths = [sq if perms[0] is None else perms[0].numel(),
               skv if perms[1] is None else perms[1].numel()]
    q = _empty_tensor(lengths[0], tensor_layout)
    k = _empty_tensor(lengths[1], tensor_layout)
    generator = torch.Generator(device="xpu").manual_seed(seed)
    jitter = torch.Generator().manual_seed(seed)
    for head in range(HEADS):
        scale = 2.0 ** (torch.rand((), generator=jitter).item() * 2.0 - 1.0)
        coarse = tuple(
            max(2, math.ceil(extent / (length * scale)) + 1)
            for extent, length in zip((frames, height, width), corr)
        )
        field = torch.randn(
            (1, HEAD_DIM, *coarse), generator=generator, device="xpu"
        )
        content = torch.nn.functional.interpolate(
            field,
            size=(frames, height, width),
            mode="trilinear",
            align_corners=True,
        ).reshape(HEAD_DIM, -1)[:, :sequence]
        content = (content / content.std()).t()
        del field
        for tensor, length, perm in zip((q, k), (sq, skv), perms):
            values = torch.randn(
                (length, HEAD_DIM), generator=generator, device="xpu"
            )
            values.mul_(noise).add_(content[:length])
            if perm is not None:
                values = values[perm.clamp(min=0)]
                values[perm < 0] = 0
            _head_view(tensor, head, tensor_layout).copy_(values)
            del values
        del content
    v = _random_tensor(lengths[1], seed + 2, tensor_layout)
    if perms[1] is not None:
        if tensor_layout == "hnd":
            v[:, :, perms[1] < 0] = 0
        else:
            v[:, perms[1] < 0] = 0
    return q, k, v, block_sizes


def _route_metadata(
    q: torch.Tensor,
    k: torch.Tensor,
    sq: int,
    skv: int,
    block: int,
    sparsity: float,
    precision: str,
    tensor_layout: str,
) -> tuple[torch.Tensor, int, float]:
    routing = _C.bsa64_routing if precision == "fp8" else _C.bsa_bf16_routing
    # CI runs this harness with baseline wheels that only support the defaults.
    route_args = (q, k, tensor_layout == "nhd", float(sparsity))
    if block == DEFAULT_BLOCK_SIZES[precision]:
        counts, indices = routing(*route_args)
    else:
        counts, indices = routing(*route_args, route_block_size=block)
    q_blocks = math.ceil(sq / block)
    kv_blocks = math.ceil(skv / block)
    selected = int(indices.shape[-1])
    if not bool((counts == selected).all().item()):
        raise RuntimeError("router returned ragged counts")
    indices = indices.view(1, HEADS, q_blocks, selected)
    return indices, selected, selected / kv_blocks


def _mask_stats(indices: torch.Tensor, kv_blocks: int) -> dict[str, str]:
    """Shape of the selection: contiguity, row-to-row reuse, diversity."""
    _, heads, q_blocks, selected = indices.shape
    flat = indices.reshape(heads * q_blocks, selected)
    runs = 1 + (flat.diff(dim=-1) != 1).sum(dim=-1).float()
    sample = min(q_blocks - 1, 256)
    overlap = float("nan")
    unique = float("nan")
    if sample > 0:
        starts = torch.linspace(0, q_blocks - 2, sample).long()
        jaccard = []
        rows = []
        for head in range(0, heads, max(1, heads // 8)):
            current = indices[0, head, starts].cpu()
            following = indices[0, head, starts + 1].cpu()
            rows.append(current)
            for left, right in zip(current, following):
                mask = torch.zeros(kv_blocks, dtype=torch.bool)
                mask[left.long()] = True
                jaccard.append(mask[right.long()].float().mean().item())
        overlap = statistics.fmean(jaccard)
        stacked = torch.cat(rows)
        unique = len({tuple(row.tolist()) for row in stacked}) / len(stacked)
    return {
        "mask_runs_mean": f"{runs.mean().item():.1f}",
        "mask_run_len": f"{selected / runs.mean().item():.2f}",
        "mask_adjacent_overlap": f"{overlap:.3f}",
        "mask_unique_fraction": f"{unique:.3f}",
    }


def _random_row_metadata(
    sq: int,
    skv: int,
    block: int,
    sparsity: float,
    seed: int,
) -> tuple[torch.Tensor, int, float]:
    q_blocks = math.ceil(sq / block)
    kv_blocks = math.ceil(skv / block)
    selected = max(1, math.floor((1.0 - sparsity) * kv_blocks))
    rows = HEADS * q_blocks
    # Generate sorted per-row top-k of uniform noise on CPU in bounded chunks.
    # The current XPU top-k/sort can return invalid indices on wide rows.
    generator = torch.Generator().manual_seed(seed)
    flat = torch.empty((rows, selected), dtype=torch.int32)
    step = max(1, (256 << 20) // (kv_blocks * 4))
    for start in range(0, rows, step):
        end = min(rows, start + step)
        noise = torch.rand((end - start, kv_blocks), generator=generator)
        top = noise.topk(selected, dim=-1).indices
        flat[start:end] = top.sort(dim=-1).values.to(torch.int32)
        del noise, top
    indices = flat.view(1, HEADS, q_blocks, selected).to("xpu")
    return indices, selected, selected / kv_blocks


def _run(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    selected: int,
    precision: str,
    tensor_layout: str,
    block_size: int,
    block_sizes: torch.Tensor | None = None,
) -> tuple[torch.Tensor, str]:
    if precision == "fp8":
        block_kwargs = (
            {} if block_size == DEFAULT_BLOCK_SIZES["fp8"]
            else {"sparse_block_size": block_size}
        )
        result = BSA.block_sparse_attention_fp8_forward(
            q,
            k,
            v,
            indices,
            block_sparse_num=selected,
            layout="bshd" if tensor_layout == "nhd" else "bhsd",
            block_sizes=block_sizes,
            **block_kwargs,
        )
    else:
        result = BSA.block_sparse_attention_forward(
            q,
            k,
            v,
            indices,
            block_sparse_num=selected,
            sparse_block_size=block_size,
            layout="bshd" if tensor_layout == "nhd" else "bhsd",
            block_sizes=block_sizes,
        )
    api_surface = (
        "BSA.block_sparse_attention_fp8_forward"
        if precision == "fp8"
        else "BSA.block_sparse_attention_forward"
    )
    return result["o_tensor"], api_surface


def _finite_sample(output: torch.Tensor, tensor_layout: str) -> bool:
    sequence_dim = 1 if tensor_layout == "nhd" else 2
    sequence = output.shape[sequence_dim]
    positions = sorted({0, sequence // 2, sequence - 1})
    sample = (
        output[:, positions]
        if tensor_layout == "nhd"
        else output[:, :, positions]
    )
    return bool(torch.isfinite(sample).all().item())


def _case(args, scenario, pair, sq, skv, sparsity) -> str:
    return (f"{args.precision}/{args.tensor_layout}/{args.index_mode}/"
            f"{scenario}_p{pair}_Sq{sq}_Skv{skv}"
            f"/sp{sparsity:.2f}")


def _record(case, ms, status="OK", **extra) -> None:
    """Hand one finished case to the regression harness (no-op outside it)."""
    reporter.record(case, None if ms is None else ms * 1000.0, metric="e2e",
                    status=status, **extra)


def main() -> None:
    args = parse_args()
    known_scenarios = {shape[0] for shape in SHAPES}
    scenarios = (
        known_scenarios
        if args.scenarios == ("all",)
        else set(args.scenarios)
    )
    unknown = scenarios - known_scenarios
    if unknown:
        raise SystemExit(f"unknown scenarios: {sorted(unknown)}")
    known_cases = {(shape[0], shape[1]) for shape in SHAPES}
    if args.cases is not None:
        unknown_cases = set(args.cases) - known_cases
        if unknown_cases:
            raise SystemExit(f"unknown cases: {sorted(unknown_cases)}")

    block = args.block_size
    built = _HAS_BSA64 if args.precision == "fp8" else _HAS_BSA_BF16
    fields = (
        "scenario",
        "pair",
        "q",
        "kv",
        "tokens_q",
        "tokens_kv",
        "short_kv_blocks",
        "block_sizes_passed",
        "heads",
        "precision",
        "block_size",
        "tensor_layout",
        "api_layout",
        "api_surface",
        "sparsity",
        "selected_blocks",
        "selected_fraction",
        "index_mode",
        "index_masks",
        "index_seed",
        "qkv_mode",
        "mask_runs_mean",
        "mask_run_len",
        "mask_adjacent_overlap",
        "mask_unique_fraction",
        "api_ms",
        "selected_tops",
        "sampled_output_finite",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fields)
        writer.writeheader()
        selected_shapes = (
            shape
            for shape in SHAPES
            if (
                (shape[0], shape[1]) in args.cases
                if args.cases is not None
                else shape[0] in scenarios and shape[1] in args.pairs
            )
        )
        for shape_index, (scenario, pair, sq, skv) in enumerate(
            selected_shapes
        ):
            # BSA kernels exist only in a CRI build with DEEPKLOX_BSA=1. Under the
            # harness a build without them reports UNSUPPORTED; by hand the call
            # fails as before.
            if not built and reporter.enabled():
                for sparsity in args.sparsities:
                    _record(_case(args, scenario, pair, sq, skv, sparsity), None,
                            "UNSUPPORTED", note=f"{args.precision} BSA not built")
                continue
            tokens_q, tokens_kv = sq, skv
            block_sizes = None
            if args.qkv_mode == "video":
                q, k, v, block_sizes = _video_qkv(
                    sq,
                    skv,
                    7000 + shape_index * 3,
                    args.tensor_layout,
                    args.video_hw,
                    args.video_corr,
                    args.video_noise,
                    args.video_tile,
                )
                sequence_dim = 2 if args.tensor_layout == "hnd" else 1
                sq, skv = q.shape[sequence_dim], k.shape[sequence_dim]
            else:
                q = _random_tensor(
                    sq, 7000 + shape_index * 3, args.tensor_layout
                )
                k = _random_tensor(
                    skv, 7001 + shape_index * 3, args.tensor_layout
                )
                v = _random_tensor(
                    skv, 7002 + shape_index * 3, args.tensor_layout
                )
            run_block_sizes = None if args.no_block_sizes else block_sizes
            short_blocks = (
                0
                if block_sizes is None
                else int((block_sizes < block).sum().item())
            )
            api_layout = args.tensor_layout
            try:
                for sparsity in args.sparsities:
                    index_seed = (
                        args.index_seed + shape_index * 37 + round(sparsity * 1000)
                    )
                    if args.index_mode == "route":
                        indices, selected, fraction = _route_metadata(
                            q,
                            k,
                            sq,
                            skv,
                            block,
                            sparsity,
                            args.precision,
                            args.tensor_layout,
                        )
                    else:
                        indices, selected, fraction = _random_row_metadata(
                            sq,
                            skv,
                            block,
                            sparsity,
                            index_seed,
                        )
                    stats = _mask_stats(indices, math.ceil(skv / block))
                    last = []

                    def call():
                        last[:] = _run(
                            q, k, v, indices, selected, args.precision,
                            args.tensor_layout,
                            block,
                            run_block_sizes,
                        )

                    case = _case(args, scenario, pair, tokens_q, tokens_kv, sparsity)
                    try:
                        # bench_gpu_time, cold L2 (dirty flush) before each call; ms.
                        samples = bench_gpu_time(
                            call,
                            **bench_kwargs(
                                argparse.Namespace(
                                    warmup=args.warmup, iters=args.iterations
                                )
                            ),
                        )
                    except torch.OutOfMemoryError:
                        if not reporter.enabled():
                            raise
                        _record(case, None, "OOM")
                        del indices
                        gc.collect()
                        torch.xpu.empty_cache()
                        continue
                    result, api_surface = last
                    api_ms = statistics.median(samples)
                    tops = (
                        4
                        * HEADS
                        * sq
                        * skv
                        * HEAD_DIM
                        * fraction
                        / (api_ms / 1000.0)
                        / 1e12
                    )
                    row = {
                        "scenario": scenario,
                        "pair": pair,
                        "q": sq,
                        "kv": skv,
                        "tokens_q": tokens_q,
                        "tokens_kv": tokens_kv,
                        "short_kv_blocks": short_blocks,
                        "block_sizes_passed": run_block_sizes is not None,
                        "heads": HEADS,
                        "precision": args.precision,
                        "block_size": block,
                        "tensor_layout": args.tensor_layout.upper(),
                        "api_layout": api_layout.upper(),
                        "api_surface": api_surface,
                        "sparsity": f"{sparsity:.3f}",
                        "selected_blocks": selected,
                        "selected_fraction": f"{fraction:.6f}",
                        "index_mode": args.index_mode,
                        "index_masks": (
                            0
                            if args.index_mode == "route"
                            else HEADS * math.ceil(sq / block)
                        ),
                        "index_seed": index_seed,
                        "qkv_mode": (
                            args.qkv_mode
                            if args.qkv_mode == "iid"
                            else "video:hw={}x{}:corr={}:noise={}".format(
                                *args.video_hw,
                                "x".join(f"{c:g}" for c in args.video_corr),
                                f"{args.video_noise:g}",
                            )
                            + (
                                ""
                                if args.video_tile is None
                                else ":tile="
                                + "x".join(map(str, args.video_tile))
                            )
                        ),
                        **stats,
                        "api_ms": f"{api_ms:.3f}",
                        "selected_tops": f"{tops:.1f}",
                        "sampled_output_finite": _finite_sample(
                            result, api_layout
                        ),
                    }
                    _record(
                        case, api_ms,
                        "OK" if row["sampled_output_finite"] else "CHECK_FAIL",
                        tops=tops,
                    )
                    writer.writerow(row)
                    output_file.flush()
                    print(row)
                    del result, indices
                    gc.collect()
                    torch.xpu.empty_cache()
            finally:
                del q, k, v
                gc.collect()
                torch.xpu.empty_cache()


if __name__ == "__main__":
    main()
