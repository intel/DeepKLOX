# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import argparse
import itertools
import random

import torch

from deepklox.mqa_logits_interface import (
    fp8_fp4_mqa_logits,
    fp8_fp4_paged_mqa_logits,
    get_paged_mqa_logits_metadata,
)

try:
    from benchmarks.regression import reporter
    from benchmarks.utils import bench_gpu_time
except ModuleNotFoundError:
    from regression import reporter
    from utils import bench_gpu_time

# ---------------------------------------------------------------------------
# Preset shapes
# ---------------------------------------------------------------------------

# Non-paged: (seq_len, seq_len_kv, num_heads, head_dim)
NONPAGED_PRESETS = [
    (512, 1024, 32, 128),
    (1024, 2048, 32, 128),
    (2048, 4096, 32, 128),
    (3500, 3500, 32, 128),
    (4096, 8192, 32, 128),
    (1024, 1024, 32, 128),
    (2048, 2048, 32, 128),
    (4096, 4096, 32, 128),
    (8192, 8192, 32, 128),
    (2730, 49152, 32, 128),
    (512, 1024, 64, 128),
    (1024, 2048, 64, 128),
    (2048, 4096, 64, 128),
    (3500, 3500, 64, 128),
    (4096, 8192, 64, 128),
    (1024, 1024, 64, 128),
    (2048, 2048, 64, 128),
    (4096, 4096, 64, 128),
    (8192, 8192, 64, 128),
    (2730, 49152, 64, 128),
]

# Paged: (batch_size, next_n, context_len, heads, index_dim, block_size, max_model_len)
PAGED_PRESETS = [
    (1, 1, 2048, 64, 128, 64, 4096),
    (1, 2, 2048, 64, 128, 64, 4096),
    (2, 1, 2048, 64, 128, 64, 4096),
    (4, 1, 2048, 64, 128, 64, 4096),
    (4, 2, 2048, 64, 128, 64, 4096),
    (8, 1, 4096, 64, 128, 64, 8192),
    (8, 2, 4096, 64, 128, 64, 8192),
    (16, 1, 8192, 64, 128, 64, 8192),
    (64, 8, 8192, 64, 128, 64, 8192),
    (128, 1, 8192, 64, 128, 64, 8192),
    # block_size(page size)=128 variants (Xe3P), same batch/context/dim combos as above.
    (1, 1, 2048, 64, 128, 128, 4096),
    (1, 2, 2048, 64, 128, 128, 4096),
    (2, 1, 2048, 64, 128, 128, 4096),
    (4, 1, 2048, 64, 128, 128, 4096),
    (4, 2, 2048, 64, 128, 128, 4096),
    (8, 1, 4096, 64, 128, 128, 8192),
    (8, 2, 4096, 64, 128, 128, 8192),
    (16, 1, 8192, 64, 128, 128, 8192),
    (64, 8, 8192, 64, 128, 128, 8192),
    (128, 1, 8192, 64, 128, 128, 8192),
    # GLM-5.3 indexer decode: 32 heads, long context.
    (16, 1, 16384, 32, 128, 64, 16384),
    (64, 1, 102400, 32, 128, 64, 102400),
]

BLOCK_LAYOUTS = ("shuffled", "contiguous")


# ---------------------------------------------------------------------------
# Data preparation helpers
# ---------------------------------------------------------------------------


def _ceil_to_ue8m0(x: torch.Tensor) -> torch.Tensor:
    return torch.pow(2.0, torch.ceil(torch.log2(x.abs())))


def per_custom_dims_cast_to_fp8(
    x: torch.Tensor,
    dims: tuple[int, ...],
    use_ue8m0: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    excluded_dims = tuple(i for i in range(x.dim()) if i not in set(dims))
    x_amax = x.abs().float().amax(dim=excluded_dims, keepdim=True).clamp(1e-4)
    sf = x_amax / 448.0
    sf = _ceil_to_ue8m0(sf) if use_ue8m0 else sf
    x_scaled = (x * (1.0 / sf)).to(torch.float8_e4m3fn)
    return x_scaled, sf.squeeze()


def kv_cache_cast_to_fp8(x: torch.Tensor) -> torch.Tensor:
    num_blocks, block_size, num_heads, head_dim = x.shape
    assert num_heads == 1
    x_amax = x.abs().float().amax(dim=3, keepdim=True).clamp(1e-4)
    sf = x_amax / 448.0
    x_scaled = (x * (1.0 / sf)).to(torch.float8_e4m3fn)

    x_fp8 = torch.empty(
        (num_blocks, block_size * (head_dim + 4)),
        device=x.device,
        dtype=torch.uint8,
    )
    x_fp8[:, : block_size * head_dim] = x_scaled.view(
        num_blocks, block_size * head_dim
    ).view(dtype=torch.uint8)
    x_fp8[:, block_size * head_dim :] = sf.view(num_blocks, block_size).view(
        dtype=torch.uint8
    )
    return x_fp8.view(num_blocks, block_size, num_heads, head_dim + 4)


def _float_to_ue8m0_byte(scales: torch.Tensor) -> torch.Tensor:
    exponents = torch.ceil(torch.log2(scales.abs().clamp(1e-8)))
    return (exponents + 127.0).clamp(1, 254).to(torch.uint8)


def _e2m1_values(device) -> torch.Tensor:
    return torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        device=device,
        dtype=torch.float32,
    )


def _cast_to_bdpas_mxfp4(tensor: torch.Tensor):
    *prefix_shape, index_dim = tensor.shape
    assert index_dim % 32 == 0

    scale_groups = index_dim // 32
    grouped = tensor.float().view(*prefix_shape, scale_groups, 32)
    amax = grouped.abs().amax(dim=-1).clamp(1e-8)
    scale_bytes = _float_to_ue8m0_byte(amax / 6.0).contiguous()
    scales = torch.pow(2.0, scale_bytes.float() - 127.0).unsqueeze(-1)

    normalized = grouped / scales
    fp4_values = _e2m1_values(tensor.device)
    fp4_indices = (normalized.abs().unsqueeze(-1) - fp4_values).abs().argmin(dim=-1)
    signs = (normalized < 0).to(torch.uint8) << 3
    codes = (fp4_indices.to(torch.uint8) | signs).view(*prefix_shape, index_dim)

    packed = (
        codes[..., 0::2].to(torch.int16) | (codes[..., 1::2].to(torch.int16) << 4)
    ).to(torch.uint8)
    return packed.contiguous(), scale_bytes


def kv_cache_cast_to_mxfp4(x: torch.Tensor) -> torch.Tensor:
    num_blocks, block_size, num_heads, index_dim = x.shape
    assert num_heads == 1
    assert index_dim % 32 == 0
    packed_dim = index_dim // 2
    scale_groups = index_dim // 32

    fused = torch.empty(
        (num_blocks, block_size * (packed_dim + scale_groups)),
        device=x.device,
        dtype=torch.uint8,
    )
    # Quantization broadcasts each value against eight FP4 levels. Converting
    # 65536 B64/D128 blocks at once creates 2**32 FP32 distances (16 GiB),
    # with additional equally large temporaries. Bound each distance tensor
    # to 64 MiB; this preparation is outside timing. Keep the original random
    # input, final fused layout, physical block pool and rotation unchanged.
    distance_bytes_per_block = block_size * num_heads * index_dim * 8 * 4
    blocks_per_chunk = max(1, (64 * 1024 * 1024) // distance_bytes_per_block)
    for begin in range(0, num_blocks, blocks_per_chunk):
        end = min(begin + blocks_per_chunk, num_blocks)
        packed, scale_bytes = _cast_to_bdpas_mxfp4(x[begin:end])
        fused[begin:end, : block_size * packed_dim] = packed.view(
            end - begin, block_size * packed_dim
        )
        fused[begin:end, block_size * packed_dim :] = scale_bytes.view(
            end - begin, block_size * scale_groups
        )
    return fused.view(num_blocks, block_size, num_heads, packed_dim + scale_groups)


def _pack_scale_bytes_to_int32(scale_bytes: torch.Tensor) -> torch.Tensor:
    return scale_bytes.contiguous().view(torch.int32).squeeze(-1).contiguous()


# ---------------------------------------------------------------------------
# Benchmarking helper
# ---------------------------------------------------------------------------


# Rotation working-set target in bytes. Each timed call reads a fresh copy of
# the inputs so that, over the rotation, more than this many bytes are cycled
# through the cache hierarchy. Sized well above the device L2 so a small KV
# working set cannot stay L2-resident across iterations and inflate bandwidth.
# Set from --rotate-mb in main().
_ROTATE_BYTES = 0  # --rotate-mb; cold L2 comes from bench_gpu_time's sweep


def rotation_count(bytes_per_call: int) -> int:
    """Number of distinct input copies needed to exceed the rotation target."""
    if _ROTATE_BYTES <= 0 or bytes_per_call <= 0:
        return 1
    return max(1, -(-_ROTATE_BYTES // bytes_per_call))


def benchmark_op(fn, warmup: int, iters: int, rotate: int = 1) -> float:
    """Mean device us per call of *fn(i)* through ``benchmarks.utils.bench_gpu_time``
    (profiler span of the call's kernels, cold L2 by a dirty sweep before each
    call). *fn* takes an iteration index; with ``rotate > 1`` (``--rotate-mb``)
    consecutive calls additionally select input copy ``i % rotate``. All kernels
    of the call count, not just MQA: output initialization and FP4 repacks inside
    fn contribute."""
    counter = itertools.count()
    ms = bench_gpu_time(
        lambda: fn(next(counter) % rotate),
        dry_run_iters=warmup,
        repeat_iters=iters,
        enable_profiler=True
    )
    return sum(ms) / len(ms) * 1e3


# ---------------------------------------------------------------------------
# Non-paged benchmark runners
# ---------------------------------------------------------------------------


def run_nonpaged_fp8(
    seq_len: int,
    seq_len_kv: int,
    num_heads: int,
    head_dim: int,
    full_kv_range: bool,
    warmup: int,
    iters: int,
    clean_logits: bool = False,
) -> tuple[float, float, float]:
    if full_kv_range:
        effective_kv = float(seq_len_kv)
    else:
        # Causal: token i attends to (seq_len_kv - seq_len + i) positions on average
        effective_kv = seq_len_kv - (seq_len + 1) / 2.0
    flops = 2.0 * seq_len * effective_kv * num_heads * head_dim
    input_bytes = (
        seq_len * num_heads * head_dim  # q (fp8)
        + seq_len_kv * head_dim  # kv (fp8)
        + seq_len_kv * 4  # kv scales (f32)
        + seq_len * num_heads * 4  # weights (f32)
        + seq_len * 4  # ks (i32)
        + seq_len * 4  # ke (i32)
    )
    # Minimum semantic traffic: write each required output once, regardless
    # of whether the implementation initializes and overwrites valid entries.
    output_bytes = seq_len * (seq_len_kv if clean_logits else effective_kv) * 4
    bytes_moved = input_bytes + output_bytes

    n = rotation_count(input_bytes)

    if full_kv_range:
        ks = torch.zeros(seq_len, dtype=torch.int32, device="xpu")
        ke = torch.full((seq_len,), seq_len_kv, dtype=torch.int32, device="xpu")
    else:
        ks = torch.zeros(seq_len, dtype=torch.int32, device="xpu")
        ke = torch.arange(seq_len, dtype=torch.int32, device="xpu") + (
            seq_len_kv - seq_len
        )

    q_pool = []
    kv_pool = []
    weights_pool = []
    for _ in range(n):
        q = torch.randn(
            seq_len, num_heads, head_dim, device="xpu", dtype=torch.bfloat16
        )
        kv = torch.randn(seq_len_kv, head_dim, device="xpu", dtype=torch.bfloat16)
        weights = torch.randn(seq_len, num_heads, device="xpu", dtype=torch.float32)
        q_pool.append(q.to(torch.float8_e4m3fn))
        kv_pool.append(per_custom_dims_cast_to_fp8(kv, (0,), False))
        weights_pool.append(weights)

    def run(i):
        j = i % n
        kv_fp8, kv_scales = kv_pool[j]
        return fp8_fp4_mqa_logits(
            q=(q_pool[j], None),
            kv=(kv_fp8, kv_scales),
            weights=weights_pool[j],
            cu_seqlen_ks=ks,
            cu_seqlen_ke=ke,
            clean_logits=clean_logits,
        )

    avg_us = benchmark_op(run, warmup, iters, n)
    return avg_us, flops, bytes_moved


def run_nonpaged_fp4(
    seq_len: int,
    seq_len_kv: int,
    num_heads: int,
    head_dim: int,
    full_kv_range: bool,
    warmup: int,
    iters: int,
    clean_logits: bool = False,
) -> tuple[float, float, float]:
    if full_kv_range:
        effective_kv = float(seq_len_kv)
    else:
        effective_kv = seq_len_kv - (seq_len + 1) / 2.0
    flops = 2.0 * seq_len * effective_kv * num_heads * head_dim
    input_bytes = (
        seq_len * num_heads * head_dim // 2  # q packed (4-bit)
        + seq_len * num_heads * (head_dim // 32)  # packed UE8M0 scale bytes
        + seq_len_kv * head_dim // 2  # kv packed
        + seq_len_kv * (head_dim // 32)  # packed UE8M0 scale bytes
        + seq_len * num_heads * 4  # weights
        + seq_len * 4  # ks
        + seq_len * 4  # ke
    )
    # Do not reward redundant initialization/repack traffic in effective BW.
    output_bytes = seq_len * (seq_len_kv if clean_logits else effective_kv) * 4
    bytes_moved = input_bytes + output_bytes

    n = rotation_count(input_bytes)

    if full_kv_range:
        ks = torch.zeros(seq_len, dtype=torch.int32, device="xpu")
        ke = torch.full((seq_len,), seq_len_kv, dtype=torch.int32, device="xpu")
    else:
        ks = torch.zeros(seq_len, dtype=torch.int32, device="xpu")
        ke = torch.arange(seq_len, dtype=torch.int32, device="xpu") + (
            seq_len_kv - seq_len
        )

    q_pool = []
    kv_pool = []
    weights_pool = []
    for _ in range(n):
        q = torch.randn(
            seq_len, num_heads, head_dim, device="xpu", dtype=torch.bfloat16
        )
        kv = torch.randn(seq_len_kv, head_dim, device="xpu", dtype=torch.bfloat16)
        weights = torch.randn(seq_len, num_heads, device="xpu", dtype=torch.float32)
        q_packed, q_scales_u8 = _cast_to_bdpas_mxfp4(q)
        kv_packed, kv_scales_u8 = _cast_to_bdpas_mxfp4(kv)
        q_pool.append((q_packed, _pack_scale_bytes_to_int32(q_scales_u8)))
        kv_pool.append((kv_packed, _pack_scale_bytes_to_int32(kv_scales_u8)))
        weights_pool.append(weights)

    def run(i):
        j = i % n
        q_packed, q_scales_packed = q_pool[j]
        kv_packed, kv_scales_packed = kv_pool[j]
        return fp8_fp4_mqa_logits(
            q=(q_packed, q_scales_packed),
            kv=(kv_packed, kv_scales_packed),
            weights=weights_pool[j],
            cu_seqlen_ks=ks,
            cu_seqlen_ke=ke,
            clean_logits=clean_logits,
        )

    avg_us = benchmark_op(run, warmup, iters, n)
    return avg_us, flops, bytes_moved


# ---------------------------------------------------------------------------
# Paged benchmark runners
# ---------------------------------------------------------------------------


def _paged_output_bytes(
    batch_size: int,
    next_n: int,
    context_len: int,
    max_model_len: int,
    clean_logits: bool,
) -> int:
    """Minimum FP32 output traffic required by the requested clean semantics.

    Benchmark contexts are uniform and block tables contain valid, distinct
    blocks. Count valid entries once without cleaning, or all entries once
    with cleaning. Implementation-specific initialization/overwrite traffic
    is excluded from effective BW, but its device time remains measured.
    """
    if batch_size <= 0 or not 1 <= next_n <= context_len <= max_model_len:
        raise ValueError(
            "Paged benchmark requires batch_size > 0 and "
            "1 <= next_n <= context_len <= max_model_len"
        )
    valid_elements = batch_size * (next_n * context_len - next_n * (next_n - 1) // 2)
    output_elements = (
        batch_size * next_n * max_model_len if clean_logits else valid_elements
    )
    return output_elements * 4


def _make_block_tables_pool(
    num_blocks: int,
    rotations: int,
    batch_size: int,
    max_blocks: int,
    block_layout: str,
) -> list[torch.Tensor]:
    """Build one block table per rotation over disjoint physical blocks.

    ``shuffled`` maps logical blocks to a random permutation of the physical
    pool. ``contiguous`` maps them in order, so each request occupies a
    consecutive physical range (as a fresh paged allocator typically does).
    """
    footprint_blocks = batch_size * max_blocks
    if block_layout == "shuffled":
        block_idx_pool = list(range(num_blocks))
        random.shuffle(block_idx_pool)
        block_idx_pool = torch.tensor(block_idx_pool, dtype=torch.int32, device="xpu")
    elif block_layout == "contiguous":
        block_idx_pool = torch.arange(num_blocks, dtype=torch.int32, device="xpu")
    else:
        raise ValueError(f"Unknown block layout: {block_layout}")

    return [
        block_idx_pool[k * footprint_blocks : (k + 1) * footprint_blocks]
        .reshape(batch_size, max_blocks)
        .contiguous()
        for k in range(rotations)
    ]


def run_paged_fp8(
    batch_size: int,
    next_n: int,
    context_len: int,
    heads: int,
    index_dim: int,
    block_size: int,
    max_model_len: int,
    warmup: int,
    iters: int,
    clean_logits: bool = False,
    block_layout: str = "shuffled",
) -> tuple[float, float, float]:
    max_blocks = (context_len + block_size - 1) // block_size

    effective_kv = context_len - (next_n - 1) / 2.0
    flops = 2.0 * batch_size * next_n * effective_kv * heads * index_dim
    input_bytes = (
        batch_size * next_n * heads * index_dim  # q (fp8)
        + batch_size * max_blocks * block_size * (index_dim + 4)  # kv cache
        + batch_size * next_n * heads * 4  # weights
        + batch_size * 4  # context_lens
        + batch_size * max_blocks * 4  # block_tables
    )
    bytes_moved = input_bytes + _paged_output_bytes(
        batch_size, next_n, context_len, max_model_len, clean_logits
    )

    # Rotate over distinct physical KV blocks so each timed call reads cold from
    # HBM instead of a small L2-resident working set. Size the block pool to hold
    # ``n`` disjoint per-call footprints.
    footprint_blocks = batch_size * max_blocks
    # Cleaning must not change the input rotation/cache experiment.
    n = rotation_count(input_bytes)
    num_blocks = max(max_model_len * 2, n * footprint_blocks)

    kv_cache = torch.randn(
        (num_blocks, block_size, 1, index_dim), device="xpu", dtype=torch.bfloat16
    )
    kv_cache_fp8 = kv_cache_cast_to_fp8(kv_cache)

    context_lens = torch.full(
        (batch_size,), context_len, device="xpu", dtype=torch.int32
    )
    num_sms = 16
    schedule_metadata = get_paged_mqa_logits_metadata(
        context_lens, block_size, num_sms, None
    )

    block_tables_pool = _make_block_tables_pool(
        num_blocks, n, batch_size, max_blocks, block_layout
    )

    q_pool = []
    weights_pool = []
    for _ in range(n):
        q = torch.randn(
            (batch_size, next_n, heads, index_dim),
            device="xpu",
            dtype=torch.bfloat16,
        )
        weights = torch.randn(
            (batch_size * next_n, heads), device="xpu", dtype=torch.float32
        )
        q_pool.append(q.to(torch.float8_e4m3fn))
        weights_pool.append(weights)

    def run(i):
        j = i % n
        return fp8_fp4_paged_mqa_logits(
            q=(q_pool[j], None),
            kv_cache=kv_cache_fp8,
            weights=weights_pool[j],
            context_lens=context_lens,
            block_tables=block_tables_pool[j],
            schedule_metadata=schedule_metadata,
            max_model_len=max_model_len,
            clean_logits=clean_logits,
        )

    avg_us = benchmark_op(run, warmup, iters, n)
    return avg_us, flops, bytes_moved


def run_paged_fp4(
    batch_size: int,
    next_n: int,
    context_len: int,
    heads: int,
    index_dim: int,
    block_size: int,
    max_model_len: int,
    warmup: int,
    iters: int,
    clean_logits: bool = False,
    block_layout: str = "shuffled",
) -> tuple[float, float, float]:
    max_blocks = (context_len + block_size - 1) // block_size

    packed_dim = index_dim // 2
    scale_groups = index_dim // 32
    effective_kv = context_len - (next_n - 1) / 2.0
    flops = 2.0 * batch_size * next_n * effective_kv * heads * index_dim
    input_bytes = (
        batch_size * next_n * heads * packed_dim  # q packed
        + batch_size * next_n * heads * scale_groups  # q scales
        + batch_size * max_blocks * block_size * (packed_dim + scale_groups)  # kv
        + batch_size * next_n * heads * 4  # weights
        + batch_size * 4  # context_lens
        + batch_size * max_blocks * 4  # block_tables
    )
    bytes_moved = input_bytes + _paged_output_bytes(
        batch_size, next_n, context_len, max_model_len, clean_logits
    )

    # Rotate over distinct physical KV blocks so each timed call reads cold from
    # HBM instead of a small L2-resident working set.
    footprint_blocks = batch_size * max_blocks
    n = rotation_count(input_bytes)
    num_blocks = max(max_model_len * 2, n * footprint_blocks)

    try:
        kv_cache = torch.randn(
            (num_blocks, block_size, 1, index_dim), device="xpu", dtype=torch.bfloat16
        )
        kv_cache_fused = kv_cache_cast_to_mxfp4(kv_cache)
        torch.xpu.synchronize()
    except RuntimeError as exc:
        raise RuntimeError(
            f"Paged FP4 KV preparation failed (rotations={n}, blocks={num_blocks}): {exc}"
        ) from exc

    context_lens = torch.full(
        (batch_size,), context_len, device="xpu", dtype=torch.int32
    )
    num_sms = 16
    schedule_metadata = get_paged_mqa_logits_metadata(
        context_lens, block_size, num_sms, None
    )

    block_tables_pool = _make_block_tables_pool(
        num_blocks, n, batch_size, max_blocks, block_layout
    )

    q_pool = []
    weights_pool = []
    for _ in range(n):
        q = torch.randn(
            (batch_size, next_n, heads, index_dim),
            device="xpu",
            dtype=torch.bfloat16,
        )
        weights = torch.randn(
            (batch_size * next_n, heads), device="xpu", dtype=torch.float32
        )
        q_pool.append(_cast_to_bdpas_mxfp4(q))
        weights_pool.append(weights)

    try:
        torch.xpu.synchronize()
    except RuntimeError as exc:
        raise RuntimeError(f"Paged FP4 Q/metadata preparation failed: {exc}") from exc

    def run(i):
        j = i % n
        q_packed, q_scales_u8 = q_pool[j]
        return fp8_fp4_paged_mqa_logits(
            q=(q_packed, q_scales_u8),
            kv_cache=kv_cache_fused,
            weights=weights_pool[j],
            context_lens=context_lens,
            block_tables=block_tables_pool[j],
            schedule_metadata=schedule_metadata,
            max_model_len=max_model_len,
            clean_logits=clean_logits,
        )

    try:
        avg_us = benchmark_op(run, warmup, iters, n)
    except RuntimeError as exc:
        raise RuntimeError(f"Paged FP4 warmup/profiling failed: {exc}") from exc
    return avg_us, flops, bytes_moved


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------


def compute_metrics(
    latency_us: float, flops: float, bytes_moved: float
) -> tuple[float, float, float, float]:
    avg_s = latency_us / 1e6
    tflops = flops / avg_s / 1e12 if avg_s > 0 else 0.0
    bandwidth = bytes_moved / avg_s / 1e9 if avg_s > 0 else 0.0
    arith_intensity = flops / bytes_moved if bytes_moved > 0 else 0.0
    return latency_us, tflops, bandwidth, arith_intensity


def print_md_table(op_name: str, headers: list[str], rows: list[list[str]]) -> None:
    print(f"\n### {op_name}\n")
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        print("| " + " | ".join(row) + " |")
    print()


# ---------------------------------------------------------------------------
# Top-level benchmark drivers
# ---------------------------------------------------------------------------


def bench_nonpaged(args) -> None:
    if args.seq_len is not None:
        shapes = [(args.seq_len, args.seq_len_kv, args.num_heads, args.head_dim)]
    else:
        shapes = NONPAGED_PRESETS

    for kernel in args.kernel:
        headers = [
            "seq_len",
            "seq_len_kv",
            "heads",
            "head_dim",
            "clean",
            "latency (µs)",
            "TFLOPS",
            "effective BW (GB/s)",
            "AI (FLOP/B)",
        ]
        rows = []
        for seq_len, seq_len_kv, num_heads, head_dim in shapes:
            runner = run_nonpaged_fp8 if kernel == "fp8" else run_nonpaged_fp4
            case = (
                f"nonpaged/{kernel}/S{seq_len}_KV{seq_len_kv}_H{num_heads}"
                f"_D{head_dim}_{'fullkv' if args.full_kv_range else 'causal'}"
                f"_clean{int(args.clean_logits)}"
            )
            try:
                avg_us, flops, bytes_moved = runner(
                    seq_len,
                    seq_len_kv,
                    num_heads,
                    head_dim,
                    args.full_kv_range,
                    args.warmup,
                    args.iters,
                    clean_logits=args.clean_logits,
                )
            except RuntimeError as exc:
                if (
                    "device_lost" in str(exc).lower()
                    or "device lost" in str(exc).lower()
                ):
                    raise RuntimeError(
                        f"XPU device lost; aborting benchmark. Retry in a fresh "
                        f"process after the device has recovered. Original error: {exc}"
                    ) from exc
                rows.append(
                    [
                        str(seq_len),
                        str(seq_len_kv),
                        str(num_heads),
                        str(head_dim),
                        str(args.clean_logits),
                        f"SKIP ({exc})",
                        "-",
                        "-",
                        "-",
                    ]
                )
                reporter.record(
                    case, None, metric="device", status=reporter.status_for(exc) or "SKIP", note=str(exc)
                )
                continue
            lat, tflops, bw, ai = compute_metrics(avg_us, flops, bytes_moved)
            reporter.record(
                case, lat, metric="device", tflops=tflops, bw_gbs=bw
            )
            rows.append(
                [
                    str(seq_len),
                    str(seq_len_kv),
                    str(num_heads),
                    str(head_dim),
                    str(args.clean_logits),
                    f"{lat:.1f}",
                    f"{tflops:.3f}",
                    f"{bw:.1f}",
                    f"{ai:.1f}",
                ]
            )
        print_md_table(f"Non-paged MQA logits ({kernel.upper()})", headers, rows)
        print(
            "Effective BW/AI count input footprint once + required output once "
            "(valid entries if clean=False, all entries if clean=True). Redundant "
            "initialization and FP4 repack/zero bytes are excluded, but their "
            "event-measured device time is included. Not measured HBM traffic. "
            "Input rotation is independent of clean.\n"
        )


def bench_paged(args) -> None:
    if args.batch_size is not None:
        shapes = [
            (
                args.batch_size,
                args.next_n,
                args.context_len,
                args.heads,
                args.index_dim,
                args.block_size,
                args.max_model_len,
            )
        ]
    else:
        shapes = PAGED_PRESETS

    for kernel in args.kernel:
        headers = [
            "bs",
            "next_n",
            "ctx_len",
            "heads",
            "dim",
            "blk",
            "max_len",
            "clean",
            "layout",
            "latency (µs)",
            "TFLOPS",
            "effective BW (GB/s)",
            "AI (FLOP/B)",
        ]
        rows = []
        for (bs, nn, ctx, hd, dim, blk, mml), layout in itertools.product(
            shapes, args.block_layout
        ):
            runner = run_paged_fp8 if kernel == "fp8" else run_paged_fp4
            case = (
                f"paged/{kernel}/B{bs}_N{nn}_C{ctx}_H{hd}_D{dim}_P{blk}"
                f"_M{mml}_{layout}_clean{int(args.clean_logits)}"
            )
            try:
                avg_us, flops, bytes_moved = runner(
                    bs,
                    nn,
                    ctx,
                    hd,
                    dim,
                    blk,
                    mml,
                    args.warmup,
                    args.iters,
                    clean_logits=args.clean_logits,
                    block_layout=layout,
                )
            except RuntimeError as exc:
                if (
                    "device_lost" in str(exc).lower()
                    or "device lost" in str(exc).lower()
                ):
                    raise RuntimeError(
                        f"XPU device lost; aborting benchmark. Retry in a fresh "
                        f"process after the device has recovered. Original error: {exc}"
                    ) from exc
                rows.append(
                    [
                        str(bs),
                        str(nn),
                        str(ctx),
                        str(hd),
                        str(dim),
                        str(blk),
                        str(mml),
                        str(args.clean_logits),
                        layout,
                        f"SKIP ({exc})",
                        "-",
                        "-",
                        "-",
                    ]
                )
                reporter.record(
                    case, None, metric="device", status=reporter.status_for(exc) or "SKIP", note=str(exc)
                )
                continue
            lat, tflops, bw, ai = compute_metrics(avg_us, flops, bytes_moved)
            reporter.record(
                case, lat, metric="device", tflops=tflops, bw_gbs=bw
            )
            rows.append(
                [
                    str(bs),
                    str(nn),
                    str(ctx),
                    str(hd),
                    str(dim),
                    str(blk),
                    str(mml),
                    str(args.clean_logits),
                    layout,
                    f"{lat:.1f}",
                    f"{tflops:.3f}",
                    f"{bw:.1f}",
                    f"{ai:.1f}",
                ]
            )
        print_md_table(f"Paged MQA logits ({kernel.upper()})", headers, rows)
        print(
            "Effective BW/AI count input footprint once + required output once "
            "(valid entries if clean=False, all entries if clean=True), not "
            "implementation-specific or measured HBM traffic. Latency sums "
            "all recorded XPU events, including redundant initialization. "
            "Input rotation is independent of clean.\n"
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark MQA logits kernels (paged & non-paged) on XPU."
    )
    sub = parser.add_subparsers(dest="mode", required=True)

    # --- shared args ---
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--seed", type=int, default=0)
    shared.add_argument("--warmup", type=int, default=20)
    shared.add_argument("--iters", type=int, default=200)
    shared.add_argument(
        "--clean-logits",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Require invalid output positions to be -inf (default: False for "
        "both paged and non-paged). Effective BW counts required output once: "
        "all entries with --clean-logits, valid entries with --no-clean-logits. "
        "Timing still includes all recorded XPU work of the implementation.",
    )
    shared.add_argument(
        "--kernel",
        nargs="+",
        choices=["fp8", "fp4"],
        default=["fp8"],
        help="Kernel variant(s) to benchmark (default: fp8).",
    )
    shared.add_argument(
        "--rotate-mb",
        type=int,
        default=0,
        help="0 (default): cold L2 comes from bench_gpu_time's sweep; >0 additionally "
        "cycles distinct input copies spanning this much traffic",
    )

    # --- non-paged sub-command ---
    np_parser = sub.add_parser(
        "non-paged",
        parents=[shared],
        help="Benchmark non-paged MQA logits.",
    )
    np_parser.add_argument(
        "--seq-len",
        type=int,
        default=None,
        help="Query sequence length (omit for presets).",
    )
    np_parser.add_argument("--seq-len-kv", type=int, default=4096)
    np_parser.add_argument("--num-heads", type=int, default=64)
    np_parser.add_argument("--head-dim", type=int, default=128)
    np_parser.add_argument("--full-kv-range", action="store_true")

    # --- paged sub-command ---
    pg_parser = sub.add_parser(
        "paged",
        parents=[shared],
        help="Benchmark paged MQA logits.",
    )
    pg_parser.add_argument(
        "--batch-size", type=int, default=None, help="Batch size (omit for presets)."
    )
    pg_parser.add_argument("--next-n", type=int, default=2)
    pg_parser.add_argument("--context-len", type=int, default=2048)
    pg_parser.add_argument("--heads", type=int, default=64)
    pg_parser.add_argument("--index-dim", type=int, default=128)
    pg_parser.add_argument("--block-size", type=int, default=64)
    pg_parser.add_argument("--max-model-len", type=int, default=8192)
    pg_parser.add_argument(
        "--block-layout",
        nargs="+",
        choices=BLOCK_LAYOUTS,
        default=["shuffled"],
        help="Physical KV block placement in block_tables: 'shuffled' (random "
        "permutation) and/or 'contiguous' (each request occupies a consecutive "
        "physical range). Default: shuffled.",
    )

    args = parser.parse_args()

    global _ROTATE_BYTES
    _ROTATE_BYTES = args.rotate_mb * 1024 * 1024

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_default_device("xpu")

    if args.mode == "non-paged":
        bench_nonpaged(args)
    else:
        bench_paged(args)


if __name__ == "__main__":
    main()
