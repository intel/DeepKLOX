# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Sparse MLA benchmarks: the prefill kernel (flash_mla_sparse_fwd) and the
fp8-KV entry (flash_mla_with_kvcache), including the GLM-5.3-Flash deployment
cases on the V32_NO_ROPE_RAW (512 B/token) layout.

Case set (--case-set glm5.3-flash, 20 runs; --case D4 P1 ... picks a subset):
    D1-D8  decode and MTP-verify rows at an 8K context: TP4 (16 heads) sweep
           over 1..256 rows, TP2 (32 heads) spot checks, TP1 (64 heads, the
           token-parallel vLLM-XPU layout) at 64 rows
    L1-L3  gather locality at a 128K context (L2: a 4 GiB pool, one layer)
           and at the 1M-token maximum context (L3)
    S1     short-context rows: 64 requests at a 512-token context
    P1-P4  prefill chunks of a 32K-token request on both entry points, on
           identical tensors: `a` is is_prefill=True, `b` the decode kernel
The case set runs 256-token pages, bf16 queries, the model's softmax scale
1/16, the kpool index pattern and the index width 2051; --page-size,
--sparse-indices and --h-q override or narrow it. --entry decode|prefill|both
overrides each case's entry points; the regression harness runs the set with
--entry decode in the sparse_mla_decode group and P1-P4 with --entry prefill
in sparse_mla_prefill, so each group needs only its own kernel build.

Index patterns (--sparse-indices): random (default), random_sorted,
random_with_replacement, shared_random, contiguous, and kpool. kpool builds
rows as kpool_expand_pools_and_append_tail writes them for GLM-5.3-Flash: pool
slot g (columns 4g..4g+3) holds the 4 consecutive, 4-aligned slots of the g-th
of up to 512 groups chosen from the request's history in score order, -1 where
no group fills the slot; the 0-3 newest tokens always sit at columns
2048..2050; over a random page table per request. topk_length is the prefix
the kernel scans (2048 + tail when there is a tail); the valid count is
reported separately and drives the TFLOPS / GB/s figures. --context sets the
tokens each request has seen (default: s_kv / rows for the decode entry, s_kv
for the prefill entry); --custom-topk-length picks the valid count (2048..2051,
or a short context).

Examples:
    python benchmarks/benchmark_flash_mla.py --case-set glm5.3-flash
    python benchmarks/benchmark_flash_mla.py --case-set glm5.3-flash \
        --case D4 P1 --xpu-graph
    python benchmarks/benchmark_flash_mla.py --target flash_mla_with_kvcache \
        --kv-format v32_no_rope_raw --page-size 256 --sparse-indices kpool \
        --bs 64 --s-kv 524288 --context 8192 --h-q 16 --topk 2051 \
        --extra-topk 0 --custom-topk-length 2051 --entry both
"""

import argparse
import random
import statistics
from itertools import product
from typing import Any

import torch

from deepklox import (
    flash_attn_with_kvcache,
    flash_mla_sparse_fwd,
    flash_mla_with_kvcache,
)

try:
    from benchmarks.regression import reporter
    from benchmarks.utils import bench_gpu_time, bench_kwargs
except ModuleNotFoundError:
    from regression import reporter
    from utils import bench_gpu_time, bench_kwargs

# The regression harness runs this script against the base build as well. A
# build without the V32_NO_ROPE_RAW layout rejects its 512-byte rows in the
# Python wrapper (AssertionError); a v2 decode build rejects the 528/512-byte
# layouts in the op (RuntimeError). Both are UNSUPPORTED there, not a crash.
_LAYOUT_REJECTIONS = ("layouts are supported", "is_prefill supports")
_V1_ONLY_REJECTIONS = ("only supported by the XE3P v1", "requires XE3P v1")


def _bench_status(exc: BaseException):
    status = reporter.status_for(exc)
    if status is not None:
        return status
    if isinstance(exc, AssertionError) and any(
        k in str(exc) for k in _LAYOUT_REJECTIONS
    ):
        return "UNSUPPORTED"
    if isinstance(exc, RuntimeError) and any(
        k in str(exc) for k in _V1_ONLY_REJECTIONS
    ):
        return "UNSUPPORTED"
    return None


NOPE_DIM = 448
ROPE_DIM = 64
DATA_BYTES_PER_TOKEN = NOPE_DIM + ROPE_DIM * 2
SCALE_BYTES_PER_TOKEN = 8
HEAD_BYTES = DATA_BYTES_PER_TOKEN + SCALE_BYTES_PER_TOKEN

# DeepSeek V3/V3.1/V3.2 fp8 sparse layout: per-token contiguous 656B payload
# [512B NoPE fp8][16B scale = 4 float32][128B RoPE = 64 bf16].
V32_NOPE_DIM = 512
V32_ROPE_DIM = 64
V32_D_QK = V32_NOPE_DIM + V32_ROPE_DIM
V32_NUM_SCALES = 4
V32_SCALE_BYTES_PER_TOKEN = V32_NUM_SCALES * 4
V32_HEAD_BYTES = V32_NOPE_DIM + V32_SCALE_BYTES_PER_TOKEN + V32_ROPE_DIM * 2

# DeepSeek V4.1: 512 fp8 values + 16 ue8m0 scales (one per 32 values) per token
V41_D_QK = 512
V41_SCALE_GROUP = 32
V41_NUM_SCALES = V41_D_QK // V41_SCALE_GROUP
V41_HEAD_BYTES = V41_D_QK + V41_NUM_SCALES  # 528
# V4.1 MXFP4 extra cache: 256B packed E2M1 + 16 ue8m0 scales per token
V41_MXFP4_DATA_BYTES = V41_D_QK // 2
V41_MXFP4_HEAD_BYTES = V41_MXFP4_DATA_BYTES + V41_NUM_SCALES  # 272

# V32_NO_ROPE_RAW: 512 B/token, the first 512 bytes of a V3.2 row: 512
# unscaled fp8 e4m3 NoPE values, no scale bytes and no RoPE.
RAW_D_QK = 512
RAW_HEAD_BYTES = RAW_D_QK  # 512
FP8_E4M3_MAX = torch.finfo(torch.float8_e4m3fn).max  # 448

KV_FORMATS = ("v4", "v41", "v32_no_rope_raw", "v32")
KV_FORMAT_D_QK = {
    "v4": NOPE_DIM + ROPE_DIM,
    "v41": V41_D_QK,
    "v32_no_rope_raw": RAW_D_QK,
    "v32": V32_D_QK,
}
KV_FORMAT_HEAD_BYTES = {
    "v4": HEAD_BYTES,
    "v41": V41_HEAD_BYTES,
    "v32_no_rope_raw": RAW_HEAD_BYTES,
    "v32": V32_HEAD_BYTES,
}

# Packed fp8 KV layouts with a prefill kernel, selected by d_qk: 576 is the
# DeepSeek V3.2 fp8_ds_mla cache, 512 is V32_NO_ROPE_RAW (unscaled, no RoPE).
PREFILL_FP8_KV_FORMATS = {V32_D_QK: "v32", RAW_D_QK: "v32_no_rope_raw"}
PREFILL_FP8_KV_NAMES = {"v32": "fp8_ds_mla", "v32_no_rope_raw": "fp8_v32_no_rope_raw"}


def prefill_fp8_kv_format(d: int) -> str:
    try:
        return PREFILL_FP8_KV_FORMATS[d]
    except KeyError as exc:
        raise ValueError(
            "fp8 prefill KV requires d_qk=576 (fp8_ds_mla) or d_qk=512 "
            "(V32_NO_ROPE_RAW)"
        ) from exc


def prefill_kv_name(d: int, dtype: torch.dtype, kv_fp8: bool) -> str:
    if kv_fp8:
        return PREFILL_FP8_KV_NAMES[prefill_fp8_kv_format(d)]
    return dtype_name(dtype)


SPARSE_INDICES_MODE = "random"
DECODE_XPU_GRAPH = False
# Extra-KV cache layout for sparse decode: "same" as --kv-format, or "mxfp4"
# (272-byte V4.1 MXFP4 rows; requires --kv-format v41).
DECODE_EXTRA_KV_FORMAT = "same"
DECODE_COMPRESS_RATIO = 1
PREFILL_EXTRA_TOPK = 0
# Tokens per KV page. GLM-5.3-Flash serves with 256; 64 is the historical default.
PAGE_SIZE = 64
# kpool pattern: tokens each request has seen; None derives it from the shape.
KPOOL_CONTEXT = None
# Logical bf16 KV is drawn and packed this many tokens at a time, so a
# multi-GiB pool never needs its bf16 and fp32 temporaries all at once.
PACK_CHUNK_TOKENS = 1 << 20

# GLM-5.3-Flash kpool indexer geometry: the indexer scores groups of 4
# consecutive tokens and selects up to 512 of them (2048 tokens) into pool
# slots; the 0-3 newest tokens that do not complete a group yet are always
# appended at column 2048, so an index row is 2051 entries wide, -1 where a
# slot is unfilled.
KPOOL_INDEX_TOPK = 2048
KPOOL_SIZE = 4
KPOOL_INDEX_WIDTH = KPOOL_INDEX_TOPK + KPOOL_SIZE - 1  # 2051
KPOOL_MAX_GROUPS = KPOOL_INDEX_TOPK // KPOOL_SIZE  # 512

# Entry points of flash_mla_with_kvcache for sparse fp8 rows. In the case IDs
# of the deployment plan `a` is the is_prefill=True kernel, `b` the decode one.
ENTRY_CHOICES = {
    "decode": ("decode",),
    "prefill": ("prefill",),
    "both": ("prefill", "decode"),
}
ENTRY_NAMES = {
    "decode": "flash_mla_with_kvcache",
    "prefill": "flash_mla_with_kvcache(is_prefill)",
}
ENTRY_CASE_SUFFIX = {"prefill": "a", "decode": "b"}


def dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).replace("torch.", "")


def _pack_sparse_fp8_kv_deepseek_v4(kv: torch.Tensor) -> torch.Tensor:
    """Pack logical bf16 KV into DeepSeek V4 sparse fp8 cache layout.

    Physical block layout is:
      [block_size * 576B token data][block_size * 8B token scales]

    The returned tensor mirrors vLLM's logical wrapper view over those packed
    bytes: [num_blocks, block_size, 1, 584].
    """
    num_blocks, block_size, num_heads, d_qk = kv.shape
    assert num_heads == 1
    assert d_qk == NOPE_DIM + ROPE_DIM

    packed_storage = torch.empty(
        (num_blocks, block_size * HEAD_BYTES), device=kv.device, dtype=torch.uint8
    )

    nope = kv[:, :, 0, :NOPE_DIM].float()
    rope = kv[:, :, 0, NOPE_DIM:].contiguous()
    scale_bytes = torch.full(
        (num_blocks, block_size, SCALE_BYTES_PER_TOKEN),
        127,
        device=kv.device,
        dtype=torch.uint8,
    )
    scale_bytes[..., 7] = 0

    nope_fp8 = nope.to(torch.float8_e4m3fn)

    data_region = packed_storage[:, : block_size * DATA_BYTES_PER_TOKEN].view(
        num_blocks, block_size, DATA_BYTES_PER_TOKEN
    )
    scale_region = packed_storage[:, block_size * DATA_BYTES_PER_TOKEN :].view(
        num_blocks, block_size, SCALE_BYTES_PER_TOKEN
    )

    data_region[..., :NOPE_DIM] = nope_fp8.contiguous().view(torch.uint8)
    data_region[..., NOPE_DIM:] = rope.view(torch.uint8).view(
        num_blocks, block_size, ROPE_DIM * 2
    )
    scale_region.copy_(scale_bytes)

    packed = (
        packed_storage.view(num_blocks, block_size, HEAD_BYTES)
        .unsqueeze(-2)
        .view(torch.float8_e4m3fn)
    )
    return packed


def _pack_sparse_fp8_kv_deepseek_v32(kv: torch.Tensor) -> torch.Tensor:
    """Pack logical bf16 KV into DeepSeek V3.2 sparse fp8 cache layout.

    Each token is a contiguous 656B payload:
      [512B NoPE fp8][16B scale = 4 float32][128B RoPE = 64 bf16]

    Returns the same logical wrapper view used by the vLLM integration,
    [num_blocks, block_size, 1, 656].
    """
    num_blocks, block_size, num_heads, d_qk = kv.shape
    assert num_heads == 1
    assert d_qk == V32_D_QK

    packed_storage = torch.empty(
        (num_blocks, block_size * V32_HEAD_BYTES),
        device=kv.device,
        dtype=torch.uint8,
    )

    nope = kv[:, :, 0, :V32_NOPE_DIM].float()
    rope = kv[:, :, 0, V32_NOPE_DIM:].contiguous()
    scales = torch.ones(
        (num_blocks, block_size, V32_NUM_SCALES),
        device=kv.device,
        dtype=torch.float32,
    )

    nope_fp8 = nope.to(torch.float8_e4m3fn)

    token_region = packed_storage.view(num_blocks, block_size, V32_HEAD_BYTES)
    token_region[..., :V32_NOPE_DIM] = nope_fp8.contiguous().view(torch.uint8)
    token_region[..., V32_NOPE_DIM : V32_NOPE_DIM + V32_SCALE_BYTES_PER_TOKEN] = (
        scales.view(torch.uint8).view(num_blocks, block_size, V32_SCALE_BYTES_PER_TOKEN)
    )
    token_region[..., V32_NOPE_DIM + V32_SCALE_BYTES_PER_TOKEN :] = rope.view(
        torch.uint8
    ).view(num_blocks, block_size, V32_ROPE_DIM * 2)

    packed = (
        packed_storage.view(num_blocks, block_size, V32_HEAD_BYTES)
        .unsqueeze(-2)
        .view(torch.float8_e4m3fn)
    )
    return packed


def _pack_sparse_fp8_kv_deepseek_v41(kv: torch.Tensor) -> torch.Tensor:
    """Pack logical bf16 KV into DeepSeek V4.1 sparse fp8 cache layout.

    Mirrors upstream FlashMLA tests/quant.py (V41_FP8Sparse).
    """
    num_blocks, block_size, num_heads, d_qk = kv.shape
    assert num_heads == 1
    assert d_qk == V41_D_QK

    block_bytes = block_size * V41_HEAD_BYTES
    padded_block_bytes = (block_bytes + 511) // 512 * 512
    packed_storage = torch.empty(
        (num_blocks, padded_block_bytes), device=kv.device, dtype=torch.uint8
    )[:, :block_bytes]

    tiles = (
        kv[:, :, 0, :]
        .float()
        .view(num_blocks, block_size, V41_NUM_SCALES, V41_SCALE_GROUP)
    )
    scale_inv = tiles.abs().amax(dim=-1) / 448.0
    scale_inv = torch.pow(2, torch.clamp_min(scale_inv, 1e-4).log2().ceil())
    q_fp8 = (tiles / scale_inv.unsqueeze(-1)).to(torch.float8_e4m3fn)

    records = packed_storage.view(num_blocks, block_size, V41_HEAD_BYTES)
    records[..., :V41_D_QK].copy_(
        q_fp8.view(num_blocks, block_size, V41_D_QK).view(torch.uint8)
    )
    records[..., V41_D_QK:].copy_(scale_inv.to(torch.float8_e8m0fnu).view(torch.uint8))

    return packed_storage.view(num_blocks, block_size, 1, V41_HEAD_BYTES).view(
        torch.float8_e4m3fn
    )


def _make_sparse_mxfp4_kv_deepseek_v41(
    num_blocks: int, block_size: int, device
) -> torch.Tensor:
    """Random V4.1 MXFP4 cache: [block_size * 256B E2M1][block_size * 16B ue8m0].

    Every E2M1 nibble is a finite value, so random bytes are a valid payload;
    scale byte 127 encodes 1.0.
    """
    storage = torch.empty(
        (num_blocks, block_size * V41_MXFP4_HEAD_BYTES),
        device=device,
        dtype=torch.uint8,
    )
    storage[:, : block_size * V41_MXFP4_DATA_BYTES].random_(0, 256)
    storage[:, block_size * V41_MXFP4_DATA_BYTES :].fill_(127)
    return storage.view(num_blocks, block_size, 1, V41_MXFP4_HEAD_BYTES)


def _pack_sparse_fp8_kv_v32_no_rope_raw(kv: torch.Tensor) -> torch.Tensor:
    """Pack logical bf16 KV into the V32_NO_ROPE_RAW sparse fp8 cache layout.

    Each token is a contiguous 512B payload of 512 unscaled float8_e4m3
    values: no scale bytes, no RoPE.
    """
    num_blocks, block_size, num_heads, d_qk = kv.shape
    assert num_heads == 1
    assert d_qk == RAW_D_QK

    nope_fp8 = (
        kv[:, :, 0, :]
        .float()
        .clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
        .to(torch.float8_e4m3fn)
    )
    return nope_fp8.contiguous().view(num_blocks, block_size, 1, RAW_HEAD_BYTES)


def _pack_sparse_fp8_kv(kv: torch.Tensor, kv_format: str) -> torch.Tensor:
    """Dispatch to the V4, V4.1, V32_NO_ROPE_RAW or V3.2 packer."""
    if kv_format == "v32":
        return _pack_sparse_fp8_kv_deepseek_v32(kv)
    if kv_format == "v41":
        return _pack_sparse_fp8_kv_deepseek_v41(kv)
    if kv_format == "v32_no_rope_raw":
        return _pack_sparse_fp8_kv_v32_no_rope_raw(kv)
    return _pack_sparse_fp8_kv_deepseek_v4(kv)


def _make_packed_fp8_kv_pool(num_blocks, block_size, h_kv, d, kv_format, device):
    """A packed fp8 KV pool [num_blocks, block_size, h_kv, head_bytes] of random
    tokens, drawn and packed PACK_CHUNK_TOKENS at a time."""
    blocks_per_chunk = max(1, PACK_CHUNK_TOKENS // block_size)
    packed = None
    for b0 in range(0, num_blocks, blocks_per_chunk):
        n = min(blocks_per_chunk, num_blocks - b0)
        logical = (
            torch.randn((n, block_size, h_kv, d), dtype=torch.bfloat16, device=device)
            * 0.5
        )
        chunk = _pack_sparse_fp8_kv(logical, kv_format)
        if n == num_blocks:
            return chunk
        if packed is None:
            packed = torch.empty(
                (num_blocks, *chunk.shape[1:]), dtype=chunk.dtype, device=device
            )
        packed[b0 : b0 + n].copy_(chunk)
    return packed


def sparse_decode_fp8_metrics(
    batch,
    seq_q,
    h_q,
    h_kv,
    d,
    dv,
    topk,
    extra_topk,
    q_dtype,
    kv_format,
    extra_head_bytes=None,
):
    q_elem_bytes = torch.finfo(q_dtype).bits // 8
    total_topk = topk + extra_topk
    head_bytes = KV_FORMAT_HEAD_BYTES[kv_format]
    if extra_head_bytes is None:
        extra_head_bytes = head_bytes
    flops = batch * seq_q * h_q * total_topk * (d + dv) * 2
    bytes_moved = (
        batch * seq_q * h_q * d * q_elem_bytes
        + batch * seq_q * h_kv * (topk * head_bytes + extra_topk * extra_head_bytes)
        + batch * seq_q * h_q * dv * (torch.finfo(torch.bfloat16).bits // 8)
        + batch * seq_q * total_topk * 4
        + batch * 8
    )
    return flops, bytes_moved


@torch.inference_mode()
def run_flash_mla_sparse_decode_fp8_one(
    b,
    seq_q,
    s_kv,
    h_q,
    h_kv,
    d,
    dv,
    topk,
    extra_topk,
    custom_topk_length,
    custom_extra_topk_length,
    q_dtype,
    kv_format,
    entries=("decode",),
    context=None,
    sm_scale=None,
):
    """Times flash_mla_with_kvcache on one sparse fp8 shape, for every entry in
    `entries` ("decode": the decode kernel, "prefill": is_prefill=True) on the
    same tensors. `context` is the kpool history per request (None: derived);
    `sm_scale` None means d**-0.5."""
    assert h_kv == 1, "sparse decode fp8 currently only supports h_kv=1"
    assert d == KV_FORMAT_D_QK[kv_format], (
        f"kv_format={kv_format} requires d={KV_FORMAT_D_QK[kv_format]}"
    )
    if seq_q != 1 and any(entry != "prefill" for entry in entries):
        raise ValueError(
            "flash_mla_with_kvcache sparse decode expects seq_q=1 "
            "(use --entry prefill for seq_q > 1)"
        )
    for entry in entries:
        if entry not in ENTRY_NAMES:
            raise ValueError(f"unknown entry {entry}")
    if "prefill" in entries and extra_topk > 0 and kv_format != "v41":
        raise ValueError(
            "is_prefill=True supports extra_k_cache only with --kv-format v41"
        )
    if SPARSE_INDICES_MODE == "kpool" and extra_topk > 0:
        raise ValueError("kpool indices do not model an extra cache")
    if DECODE_EXTRA_KV_FORMAT == "mxfp4" and kv_format != "v41":
        raise ValueError("--extra-kv-format mxfp4 requires --kv-format v41")

    device = torch.device("xpu")
    torch.manual_seed(0)
    random.seed(0)

    sm_scale = d**-0.5 if sm_scale is None else sm_scale
    block_size = PAGE_SIZE
    num_blocks = (s_kv + block_size - 1) // block_size
    rows = b * seq_q

    q = torch.randn((b, seq_q, h_q, d), dtype=torch.float32, device=device) * 0.5
    q = q.to(q_dtype)

    packed_kv = _make_packed_fp8_kv_pool(
        num_blocks, block_size, h_kv, d, kv_format, device
    )

    bench_iters = 20

    kpool = None
    if SPARSE_INDICES_MODE == "kpool":
        # The index width is a property of the indexer, not of the pool size.
        active_topk = topk
        if context is None:
            context = KPOOL_CONTEXT
        if context is None:
            context = max(1, s_kv // rows)
        if custom_topk_length is None:
            visible = context
            valid_topk = kpool_topk_length(visible)
        else:
            visible = kpool_visible_length(context, custom_topk_length)
            valid_topk = custom_topk_length
        # The kernel scans up to the tail at column 2048.
        topk_length_value = kpool_prefix_length(visible)
        if topk_length_value > topk:
            raise ValueError(
                f"kpool: the tail at column {KPOOL_INDEX_TOPK} needs an index "
                f"width of {topk_length_value}, got {topk}"
            )
        kpool = (visible, context, block_size)
    else:
        context = None
        active_topk = min(topk, s_kv)
        topk_length_value = (
            active_topk if custom_topk_length is None else custom_topk_length
        )
        valid_topk = topk_length_value
    if not 0 <= topk_length_value <= active_topk:
        raise ValueError(
            f"custom top-k length must be in [0, {active_topk}], "
            f"got {topk_length_value}"
        )
    if SPARSE_INDICES_MODE == "causal":
        indices = make_causal_window_indices(b, seq_q, s_kv, active_topk, device)
    else:
        indices = make_sparse_indices(
            rows, s_kv, h_kv, active_topk, device, kpool=kpool
        ).view(b, seq_q, active_topk)
    topk_length = torch.full((b,), topk_length_value, dtype=torch.int32, device=device)

    # The extra (compressed) cache holds one token per compress_ratio tokens.
    extra_s_kv = max(1, s_kv // DECODE_COMPRESS_RATIO)
    extra_num_blocks = (extra_s_kv + block_size - 1) // block_size
    active_extra_topk = max(0, min(extra_topk, extra_s_kv))
    extra_topk_length_value = (
        active_extra_topk
        if custom_extra_topk_length is None
        else custom_extra_topk_length
    )
    if not 0 <= extra_topk_length_value <= active_extra_topk:
        raise ValueError(
            f"custom extra top-k length must be in [0, {active_extra_topk}], "
            f"got {extra_topk_length_value}"
        )

    packed_extra_kv = None
    extra_indices = None
    extra_topk_length = None
    if active_extra_topk > 0:
        if DECODE_EXTRA_KV_FORMAT == "mxfp4":
            packed_extra_kv = _make_sparse_mxfp4_kv_deepseek_v41(
                extra_num_blocks, block_size, device
            )
        else:
            packed_extra_kv = _make_packed_fp8_kv_pool(
                extra_num_blocks, block_size, h_kv, d, kv_format, device
            )
        if SPARSE_INDICES_MODE == "causal":
            extra_indices = make_causal_compressed_indices(
                b, seq_q, s_kv, DECODE_COMPRESS_RATIO, active_extra_topk, device
            )
        else:
            extra_indices = make_sparse_indices(
                rows, extra_s_kv, h_kv, active_extra_topk, device
            ).view(b, seq_q, active_extra_topk)
        extra_topk_length = torch.full(
            (b,), extra_topk_length_value, dtype=torch.int32, device=device
        )

    # Tensors are arguments, not captured, so the graph timer can rotate cloned
    # copies for a cold L2.
    def flash_sparse_decode(
        q, packed_kv, indices, packed_extra_kv, extra_indices, is_prefill
    ):
        return flash_mla_with_kvcache(
            q,
            packed_kv,
            block_table=None,
            cache_seqlens=None,
            head_dim_v=dv,
            tile_scheduler_metadata=None,
            # Match production dispatch: let the sparse decode heuristic pick
            # the SplitKV degree from the complete runtime shape.
            num_splits=None,
            softmax_scale=sm_scale,
            causal=False,
            is_fp8_kvcache=True,
            indices=indices,
            topk_length=topk_length,
            extra_k_cache=packed_extra_kv,
            extra_indices_in_kvcache=extra_indices,
            extra_topk_length=extra_topk_length,
            return_softmax_lse=False,
            is_prefill=is_prefill,
        )

    bench = argparse.Namespace(warmup=5, iters=bench_iters)
    perf_ms = {}
    # An entry the build rejects is reported on its own; the others still run.
    errors = {}
    for entry in entries:
        try:
            times_ms = bench_gpu_time(
                flash_sparse_decode,
                **bench_kwargs(
                    bench,
                    input_args=(
                        q,
                        packed_kv,
                        indices,
                        packed_extra_kv,
                        extra_indices,
                        entry == "prefill",
                    ),
                    enable_profiler=True,
                    use_xpu_graph=DECODE_XPU_GRAPH,
                ),
            )
        except (RuntimeError, AssertionError) as exc:
            status = _bench_status(exc)
            if status is None or not reporter.enabled():
                raise
            errors[entry] = (status, exc)
            torch.xpu.empty_cache()
            continue
        perf_ms[entry] = statistics.median(times_ms)

    return {
        "perf_ms": perf_ms,
        "errors": errors,
        "topk": active_topk,
        "extra_topk": active_extra_topk,
        "topk_length": topk_length_value,
        "valid_topk": valid_topk,
        "extra_topk_length": extra_topk_length_value,
        "context": context,
    }


SPARSE_DECODE_COLUMNS = [
    "case",
    "name",
    "kv_format",
    "extra_kv_format",
    "batch",
    "seq_q",
    "s_kv",
    "page_size",
    "context",
    "head",
    "topk",
    "extra_topk",
    "topk_length",
    "valid_topk",
    "extra_topk_length",
    "indices",
    "q_dtype",
    "kv_dtype",
    "latency_ms",
    "bw",
    "tflops",
]


@torch.inference_mode()
def benchmark_dense_decode_one(shape):
    """Dense MLA decode (paged bf16 cache, d_qk=576) via flash_attn_with_kvcache."""
    b, s_q, s_k, h_q = shape["b"], shape["seq_q"], shape["s_kv"], shape["h_q"]
    h_kv, d, dv = shape["h_kv"], shape["d"], shape["dv"]
    block_size = 64
    print(f"dense_decode: {b=}, {s_q=}, {s_k=}, {h_q=}, {h_kv=}, {d=}, {dv=}")
    device = torch.device("xpu")
    torch.manual_seed(0)

    cache_seqlens = torch.full((b,), s_k, dtype=torch.int32, device=device)
    pages = (s_k + 255) // 256 * 256 // block_size
    block_table = torch.randperm(b * pages, dtype=torch.int32, device=device).view(
        b, pages
    )
    blocked_k = (
        (torch.randn((b * pages, block_size, h_kv, d), device=device) / 10)
        .clamp_(-1.0, 1.0)
        .to(torch.bfloat16)
    )
    q = (
        (torch.randn((b, s_q, h_q, d), device=device) / 10)
        .clamp_(-1.0, 1.0)
        .to(torch.bfloat16)
    )
    cu_seqlens_q = torch.arange(0, b + 1, dtype=torch.int32, device=device)

    nope = 512 if d == 576 else 448
    q_rope = q[..., nope:]
    qv = q[..., :dv]
    k_cache = blocked_k[..., nope:]
    v_cache = blocked_k[..., :dv]

    def run():
        return flash_attn_with_kvcache(
            q_rope.reshape(-1, h_q, q_rope.size(-1)),
            k_cache,
            v_cache,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=s_q,
            max_seqlen_k=s_k,
            num_splits=0,
            qv=qv.reshape(-1, h_q, dv),
            page_table=block_table,
            causal=True,
            scheduler_metadata=None,
            return_softmax_lse=True,
        )

    times_ms = bench_gpu_time(run,
        **bench_kwargs(argparse.Namespace(warmup=5, iters=20), enable_profiler=True)
    )
    perf_ms = statistics.median(times_ms)
    flops = b * s_q * h_q * s_k * (d + dv) * 2
    bytes_moved = b * s_k * h_kv * d * 2 + b * s_q * h_q * (d + dv) * 2
    tflops = flops / 10**9 / perf_ms
    bw = bytes_moved / 10**6 / perf_ms
    print(f"perf dense_decode: {perf_ms:.3f} ms, {tflops:.2f} TFLOPS, {bw:.2f} GB/s")
    reporter.record(
        f"dense_decode/B{b}_Q{s_q}_KV{s_k}_Hq{h_q}_Hkv{h_kv}_D{d}_Dv{dv}",
        perf_ms * 1e3,
        metric="device",
        tflops=tflops,
        bw_gbs=bw,
    )
    return {
        "name": "dense_decode",
        "batch": b,
        "seq_q": s_q,
        "s_kv": s_k,
        "head": h_q,
        "d_qk": d,
        "d_v": dv,
        "latency_ms": float(f"{perf_ms:.3f}"),
        "bw": float(f"{bw:.2f}"),
        "tflops": float(f"{tflops:.2f}"),
    }


def sparse_decode_case(shape, entry="decode"):
    """Regression case name, from the shape alone so failures match successes.
    The default page size, index pattern and decode entry keep the base name."""
    kv_format = shape.get("kv_format", "v4")
    b = shape["b"] if "b" in shape else shape["s_q"]
    lens = "".join(
        f"_{tag}{shape[key]}"
        for tag, key in (
            ("L", "custom_topk_length"),
            ("XL", "custom_extra_topk_length"),
        )
        if shape.get(key) is not None
    )
    context = shape.get("context") if SPARSE_INDICES_MODE == "kpool" else None
    return (
        f"decode/{kv_format}/B{b}_Q{shape.get('seq_q', 1)}_KV{shape['s_kv']}"
        f"_Hq{shape['h_q']}_Hkv{shape['h_kv']}_D{KV_FORMAT_D_QK[kv_format]}_Dv{shape['dv']}"
        f"_T{shape['topk']}_X{shape.get('extra_topk', 0)}{lens}"
        + (f"_R{DECODE_COMPRESS_RATIO}" if DECODE_COMPRESS_RATIO != 1 else "")
        + ("_xmxfp4" if DECODE_EXTRA_KV_FORMAT == "mxfp4" else "")
        + f"_{dtype_name(shape.get('q_dtype', torch.bfloat16))}_{SPARSE_INDICES_MODE}"
        + ("" if PAGE_SIZE == 64 else f"_P{PAGE_SIZE}")
        + ("" if context is None else f"_C{context}")
        + ("_graph" if DECODE_XPU_GRAPH else "")
        + ("_is_prefill" if entry == "prefill" else "")
    )


def benchmark_sparse_decode_fp8_one(target, shape):
    """Runs one sparse fp8 shape and returns one summary row per entry."""
    b = shape["b"] if "b" in shape else shape["s_q"]
    seq_q = shape.get("seq_q", 1)
    s_kv = shape["s_kv"]
    h_q = shape["h_q"]
    h_kv = shape["h_kv"]
    kv_format = shape.get("kv_format", "v4")
    d = KV_FORMAT_D_QK[kv_format]
    dv = shape["dv"]
    topk = shape["topk"]
    extra_topk = shape.get("extra_topk", 0)
    custom_topk_length = shape.get("custom_topk_length")
    custom_extra_topk_length = shape.get("custom_extra_topk_length")
    q_dtype = shape.get("q_dtype", torch.bfloat16)
    kv_dtype = shape.get("kv_dtype", torch.float8_e4m3fn)
    entries = tuple(shape.get("entries") or ("decode",))
    context = shape.get("context")
    softmax_scale = shape.get("softmax_scale")
    case = shape.get("case") or "-"
    assert kv_dtype == torch.float8_e4m3fn, (
        "sparse decode fp8 expects kv_dtype=torch.float8_e4m3fn"
    )

    print(
        f"{target}: case={case}, {b=}, {seq_q=}, {s_kv=}, page_size={PAGE_SIZE}, "
        f"{h_q=}, {h_kv=}, {d=}, {dv=}, "
        f"{topk=}, {extra_topk=}, {custom_topk_length=}, "
        f"{custom_extra_topk_length=}, "
        f"extra_kv_format={DECODE_EXTRA_KV_FORMAT}, "
        f"q_dtype={dtype_name(q_dtype)}, kv_dtype={dtype_name(kv_dtype)}, "
        f"sparse_indices={SPARSE_INDICES_MODE}, context={context}, "
        f"softmax_scale={softmax_scale}, entries={'+'.join(entries)}"
    )

    result = run_flash_mla_sparse_decode_fp8_one(
        b,
        seq_q,
        s_kv,
        h_q,
        h_kv,
        d,
        dv,
        topk,
        extra_topk,
        custom_topk_length,
        custom_extra_topk_length,
        q_dtype,
        kv_format,
        entries=entries,
        context=context,
        sm_scale=softmax_scale,
    )

    flops, bytes_moved = sparse_decode_fp8_metrics(
        b,
        seq_q,
        h_q,
        h_kv,
        d,
        dv,
        result["valid_topk"],
        result["extra_topk_length"],
        q_dtype,
        kv_format,
        V41_MXFP4_HEAD_BYTES if DECODE_EXTRA_KV_FORMAT == "mxfp4" else None,
    )
    rows = []
    for entry in entries:
        if entry in result["errors"]:
            status, exc = result["errors"][entry]
            reporter.record(
                sparse_decode_case(shape, entry),
                None,
                metric="device",
                status=status,
                note=str(exc),
            )
            continue
        perf_ms = result["perf_ms"][entry]
        tflops = flops / 10**9 / perf_ms
        bw = bytes_moved / 10**6 / perf_ms
        name = ENTRY_NAMES[entry]
        print(f"perf {name}: {perf_ms:.3f} ms, {tflops:.2f} TFLOPS, {bw:.2f} GB/s")
        reporter.record(
            sparse_decode_case(shape, entry),
            perf_ms * 1e3,
            metric="device",
            tflops=tflops,
            bw_gbs=bw,
        )
        row_case = case
        if case != "-" and len(entries) > 1:
            row_case = case + ENTRY_CASE_SUFFIX[entry]
        rows.append(
            {
                "case": row_case,
                "name": name,
                "kv_format": kv_format,
                "extra_kv_format": DECODE_EXTRA_KV_FORMAT,
                "batch": b,
                "seq_q": seq_q,
                "s_kv": s_kv,
                "page_size": PAGE_SIZE,
                "context": "-" if result["context"] is None else result["context"],
                "head": h_q,
                "topk": result["topk"],
                "extra_topk": result["extra_topk"],
                "topk_length": result["topk_length"],
                "valid_topk": result["valid_topk"],
                "extra_topk_length": result["extra_topk_length"],
                "indices": SPARSE_INDICES_MODE,
                "q_dtype": dtype_name(q_dtype),
                "kv_dtype": dtype_name(kv_dtype),
                "latency_ms": float(f"{perf_ms:.3f}"),
                "bw": float(f"{bw:.2f}"),
                "tflops": float(f"{tflops:.2f}"),
            }
        )
    return rows


def print_sparse_decode_perf_summary_table(
    rows: list[dict[str, Any]], columns: list[str]
) -> None:
    if not rows:
        print("No benchmark rows to summarize.")
        return

    widths = [len(col) for col in columns]
    for row in rows:
        for i, col in enumerate(columns):
            widths[i] = max(widths[i], len(str(row[col])))

    separator = "|-" + "-|-".join("-" * w for w in widths) + "-|"
    header = (
        "| " + " | ".join(col.ljust(widths[i]) for i, col in enumerate(columns)) + " |"
    )
    print(header)
    print(separator)
    for row in rows:
        line = (
            "| "
            + " | ".join(
                str(row[col]).ljust(widths[i]) for i, col in enumerate(columns)
            )
            + " |"
        )
        print(line)


def sparse_metrics(s_q, s_kv, h_q, h_kv, d, dv, topk, dtype, kv_fp8=False):
    elem_bytes = torch.finfo(dtype).bits // 8
    flops = s_q * h_q * topk * (d + dv) * 2
    kv_bytes = (
        s_q * h_kv * topk * KV_FORMAT_HEAD_BYTES[prefill_fp8_kv_format(d)]
        if kv_fp8
        else s_q * h_kv * topk * (d + dv) * elem_bytes
    )
    bytes_moved = (
        (s_q * h_q * d + s_q * h_q * dv) * elem_bytes
        + kv_bytes
        + s_q * h_kv * topk * 4
        + s_q * h_q * 2 * 4
    )
    return flops, bytes_moved


def make_contiguous_sparse_indices(s_q, s_kv, h_kv, topk, device):
    assert topk <= s_kv, "topk must be <= s_kv"
    indices = torch.empty((s_q, h_kv, topk), dtype=torch.int32, device=device)
    max_start = s_kv - topk
    for i in range(s_q):
        for kv_head in range(h_kv):
            start = ((i * h_kv + kv_head) * topk) % (max_start + 1)
            indices[i, kv_head] = torch.arange(
                start, start + topk, dtype=torch.int32, device=device
            )
    return indices


def make_random_sparse_indices(s_q, s_kv, h_kv, topk, device):
    # Unique random tokens per row; rows are drawn in chunks so long prefill
    # shapes (tens of thousands of rows) are generated in a few kernels.
    rows = s_q * h_kv
    indices = torch.empty((rows, topk), dtype=torch.int32, device=device)
    chunk = max(1, (1 << 24) // max(1, s_kv))
    for start in range(0, rows, chunk):
        end = min(rows, start + chunk)
        keys = torch.rand((end - start, s_kv), device=device)
        indices[start:end] = keys.topk(topk, dim=-1, sorted=False).indices.to(
            torch.int32
        )
    return indices.view(s_q, h_kv, topk)


def make_random_with_replacement_sparse_indices(s_q, s_kv, h_kv, topk, device):
    # This reproduces the old sparse-decode benchmark. Unlike a true top-k
    # result it can contain duplicate tokens, creating artificial source-cache
    # reuse (about 11.5% duplicates for topk=2048, s_kv=8192).
    return torch.randint(0, s_kv, (s_q, h_kv, topk), device=device, dtype=torch.int32)


def make_shared_random_sparse_indices(s_q, s_kv, h_kv, topk, device):
    # Isolates cross-request reuse: every row selects the same unique tokens,
    # while preserving random token order within the row.
    row = torch.randperm(s_kv, device=device)[:topk].to(torch.int32)
    return row.view(1, 1, topk).expand(s_q, h_kv, topk).clone()


def make_random_sorted_sparse_indices(s_q, s_kv, h_kv, topk, device):
    indices = make_random_sparse_indices(s_q, s_kv, h_kv, topk, device)
    return torch.sort(indices, dim=-1).values


def make_causal_window_indices(b, seq_q, s_kv, window, device):
    """SWA indices: query i sits at position s_kv - seq_q + i and attends to
    the window of tokens ending at itself; positions before 0 are -1."""
    pos = torch.arange(s_kv - seq_q, s_kv, device=device)
    win = pos.unsqueeze(1) - torch.arange(window - 1, -1, -1, device=device)
    win = torch.where(win >= 0, win, -1).to(torch.int32)
    return win.unsqueeze(0).expand(b, seq_q, window).contiguous()


def make_causal_compressed_indices(b, seq_q, s_kv, ratio, topk, device):
    """Compressed top-k indices: query at position pos picks unique random
    entries among the (pos + 1) // ratio compressed tokens it can see; the
    remaining slots are -1."""
    extra_s_kv = s_kv // ratio
    pos = torch.arange(s_kv - seq_q, s_kv, device=device)
    visible = ((pos + 1) // ratio).clamp_max(extra_s_kv)
    indices = torch.full((seq_q, topk), -1, dtype=torch.int32, device=device)
    picked = min(topk, extra_s_kv)
    if picked == 0:
        return indices.unsqueeze(0).expand(b, seq_q, topk).contiguous()
    cols = torch.arange(extra_s_kv, device=device)
    chunk = max(1, (1 << 24) // extra_s_kv)
    for start in range(0, seq_q, chunk):
        end = min(seq_q, start + chunk)
        keys = torch.rand((end - start, extra_s_kv), device=device)
        keys.masked_fill_(cols >= visible[start:end].unsqueeze(1), -1.0)
        vals, idx = keys.topk(picked, dim=-1, sorted=False)
        indices[start:end, :picked] = torch.where(vals >= 0, idx, -1).to(
            torch.int32
        )
    return indices.unsqueeze(0).expand(b, seq_q, topk).contiguous()


def kpool_topk_length(length: int) -> int:
    """Valid entries of a kpool row for a request that has seen `length` tokens:
    all of them up to 2051, beyond that 512 groups of 4 plus the 0-3 newest
    tokens that do not complete a group yet."""
    return (
        KPOOL_SIZE * min(length // KPOOL_SIZE, KPOOL_MAX_GROUPS) + length % KPOOL_SIZE
    )


def kpool_prefix_length(length: int) -> int:
    """Entries the kernel scans for a row that has seen `length` tokens: the
    selected history when the length is a multiple of 4, else up to the tail
    at column 2048 (2049..2051)."""
    tail = length % KPOOL_SIZE
    if tail:
        return KPOOL_INDEX_TOPK + tail
    return KPOOL_SIZE * min(length // KPOOL_SIZE, KPOOL_MAX_GROUPS)


def kpool_visible_length(context: int, topk_length: int) -> int:
    """Tokens a request must have seen for its kpool row to carry `topk_length`
    valid entries within a `context`-token history. For 2048..2051 the sparse
    regime (a history beyond 2051 tokens, 512 of its groups selected) is used
    when the context allows it; otherwise the row is the dense prefix."""
    if not 0 <= topk_length <= KPOOL_INDEX_WIDTH:
        raise ValueError(
            f"kpool: topk_length must be in [0, {KPOOL_INDEX_WIDTH}], got {topk_length}"
        )
    if topk_length >= KPOOL_INDEX_TOPK and context > KPOOL_INDEX_WIDTH:
        tail = topk_length - KPOOL_INDEX_TOPK
        visible = context - (context - tail) % KPOOL_SIZE
        if visible > KPOOL_INDEX_WIDTH:
            return visible
    if topk_length > context:
        raise ValueError(
            f"kpool: topk_length {topk_length} needs a context of at least "
            f"{topk_length} tokens, got {context}"
        )
    return topk_length


def make_kpool_sparse_indices(
    num_rows, s_kv, h_kv, topk, visible, context, page_size, device
):
    """Index rows [num_rows, 1, topk] as kpool_expand_pools_and_append_tail
    writes them for GLM-5.3-Flash.

    The pool's pages are dealt to requests in a random order (a random,
    non-monotonic page table per request, as sglang hands pages out); each
    request owns the ceil(context / page_size) pages of its history and rows
    are assigned to requests round-robin. For a request that has seen
    `visible` tokens, pool slot g (columns 4g..4g+3) holds the 4 consecutive
    slots of the g-th selected group (every group while there are at most 512,
    else 512 of them in score order), -1 where no group fills the slot; the
    `visible mod 4` newest tokens sit at columns 2048..2050; -1 elsewhere.
    """
    if h_kv != 1:
        raise ValueError("kpool indices need h_kv=1")
    if visible > context:
        raise ValueError(f"kpool: visible {visible} exceeds context {context}")
    num_groups = visible // KPOOL_SIZE
    num_selected = min(num_groups, KPOOL_MAX_GROUPS)
    tail_count = visible % KPOOL_SIZE
    if topk < KPOOL_INDEX_TOPK + tail_count:
        raise ValueError(
            f"kpool: a {tail_count}-token tail at column {KPOOL_INDEX_TOPK} does "
            f"not fit the index width {topk}"
        )
    num_pages = (s_kv + page_size - 1) // page_size
    pages_per_request = max(1, (context + page_size - 1) // page_size)
    num_requests = num_pages // pages_per_request
    if num_requests == 0:
        raise ValueError(f"kpool: context {context} exceeds the pool of {s_kv} tokens")
    tables = torch.randperm(num_pages, device=device)[
        : num_requests * pages_per_request
    ].view(num_requests, pages_per_request)
    row_tables = tables[torch.arange(num_rows, device=device) % num_requests]

    def to_slots(pos):
        # Groups are 4-aligned, so each one lies inside a single page.
        slots = row_tables.gather(1, pos // page_size) * page_size + pos % page_size
        return slots.to(torch.int32)

    indices = torch.full((num_rows, 1, topk), -1, dtype=torch.int32, device=device)
    if num_selected:
        if num_groups > KPOOL_MAX_GROUPS:
            # The indexer's top-k: 512 distinct groups of the history, in
            # score order (not sorted by position).
            groups = torch.topk(
                torch.rand((num_rows, num_groups), device=device),
                KPOOL_MAX_GROUPS,
                dim=1,
            ).indices
        else:
            groups = torch.arange(num_groups, device=device).expand(
                num_rows, num_groups
            )
        group_pos = (
            groups[:, :, None] * KPOOL_SIZE + torch.arange(KPOOL_SIZE, device=device)
        ).reshape(num_rows, -1)
        indices[:, 0, : num_selected * KPOOL_SIZE] = to_slots(group_pos)
    if tail_count:
        tail_pos = torch.arange(num_groups * KPOOL_SIZE, visible, device=device).expand(
            num_rows, -1
        )
        indices[:, 0, KPOOL_INDEX_TOPK : KPOOL_INDEX_TOPK + tail_count] = to_slots(
            tail_pos
        )
    return indices


def make_sparse_indices(s_q, s_kv, h_kv, topk, device, kpool=None):
    """Indices [s_q, h_kv, topk] in the SPARSE_INDICES_MODE pattern; `kpool` is
    (visible, context, page_size) for the kpool pattern."""
    if SPARSE_INDICES_MODE == "contiguous":
        return make_contiguous_sparse_indices(s_q, s_kv, h_kv, topk, device)
    if SPARSE_INDICES_MODE == "random":
        return make_random_sparse_indices(s_q, s_kv, h_kv, topk, device)
    if SPARSE_INDICES_MODE == "random_with_replacement":
        return make_random_with_replacement_sparse_indices(
            s_q, s_kv, h_kv, topk, device
        )
    if SPARSE_INDICES_MODE == "random_sorted":
        return make_random_sorted_sparse_indices(s_q, s_kv, h_kv, topk, device)
    if SPARSE_INDICES_MODE == "shared_random":
        return make_shared_random_sparse_indices(s_q, s_kv, h_kv, topk, device)
    if SPARSE_INDICES_MODE == "kpool":
        if kpool is None:
            raise ValueError("kpool indices need (visible, context, page_size)")
        visible, context, page_size = kpool
        return make_kpool_sparse_indices(
            s_q, s_kv, h_kv, topk, visible, context, page_size, device
        )
    raise ValueError(f"unsupported sparse indices mode: {SPARSE_INDICES_MODE}")


@torch.inference_mode()
def run_flash_mla_sparse_fwd_impl(
    q, kv, indices, sm_scale, d_v, attn_sink=None, topk_length=None, out=None
):
    def flash_sparse():
        return flash_mla_sparse_fwd(
            q,
            kv,
            indices,
            sm_scale,
            d_v=d_v,
            topk_length=topk_length,
            return_softmax_lse=False,
        )

    out_val = flash_sparse()

    ms = bench_gpu_time(
        flash_sparse, **bench_kwargs(argparse.Namespace(warmup= 5, iters= 20))
    )

    t = sum(ms) / len(ms)

    max_logits = torch.empty(
        q.shape[0], q.shape[1], dtype=torch.float32, device=q.device
    )
    lse = torch.empty(q.shape[0], q.shape[1], dtype=torch.float32, device=q.device)
    return out_val, max_logits, lse, t


@torch.inference_mode()
def run_flash_mla_with_kvcache_prefill_impl(
    q, kv, indices, sm_scale, d_v, attn_sink=None, topk_length=None, out=None
):
    """FP8-KV prefill through the decode interface, one request per token."""
    q_batched = q.unsqueeze(1)
    # The host infers the layout from the row width: 656-byte rows are the
    # V3.2 fp8_ds_mla cache, 512-byte rows V32_NO_ROPE_RAW.

    def flash_sparse():
        return flash_mla_with_kvcache(
            q_batched,
            kv,
            None,
            None,
            d_v,
            softmax_scale=sm_scale,
            is_fp8_kvcache=True,
            indices=indices,
            topk_length=topk_length,
            is_prefill=True,
        )[0]

    out_val = flash_sparse()

    ms = bench_gpu_time(
        flash_sparse, **bench_kwargs(argparse.Namespace(warmup= 5, iters= 20))
    )

    t = sum(ms) / len(ms)
    return out_val.squeeze(1), None, None, t


SPARSE_FUNC_TABLE = {
    "flash_mla_sparse_fwd": run_flash_mla_sparse_fwd_impl,
    "flash_mla_with_kvcache": run_flash_mla_with_kvcache_prefill_impl,
}


def prefill_case(kv_name, s_q, s_kv, h_q, h_kv, d, dv, topk):
    """Regression case name, from the shape alone so failures match successes."""
    name = f"prefill/{kv_name}/Sq{s_q}_KV{s_kv}_Hq{h_q}_Hkv{h_kv}_D{d}_Dv{dv}_T{topk}"
    if SPARSE_INDICES_MODE == "causal":
        name += f"_X{PREFILL_EXTRA_TOPK}_R{DECODE_COMPRESS_RATIO}_causal"
    return name


def compare_sparse_a(target, s_q, s_kv, h_q, h_kv, d, dv, topk, dtype, kv_fp8=False):
    kv_name = prefill_kv_name(d, dtype, kv_fp8)
    print(
        f"{target}: {s_q=}, {s_kv=}, {h_q=}, {h_kv=}, {d=}, {dv=}, {topk=}, {dtype=}, kv={kv_name}, sparse_indices={SPARSE_INDICES_MODE}"
    )
    device = torch.device("xpu")
    torch.manual_seed(0)
    random.seed(0)
    assert target in SPARSE_FUNC_TABLE

    q = torch.randn((s_q, h_q, d), dtype=dtype, device=device)
    if SPARSE_INDICES_MODE == "causal":
        # DSv4.1 prefill workspace as vLLM builds it: s_kv // ratio compressed
        # tokens followed by s_kv SWA tokens; per query the compressed top-k
        # (PREFILL_EXTRA_TOPK) then the SWA window (topk) in one index row.
        assert not kv_fp8 and h_kv == 1
        n_c = s_kv // DECODE_COMPRESS_RATIO
        kv = torch.randn((n_c + s_kv, h_kv, d), dtype=dtype, device=device)
        win = make_causal_window_indices(1, s_q, s_kv, topk, device)[0]
        win = torch.where(win >= 0, win + n_c, win)
        parts = [win]
        if PREFILL_EXTRA_TOPK > 0:
            parts.insert(0, make_causal_compressed_indices(
                1, s_q, s_kv, DECODE_COMPRESS_RATIO, PREFILL_EXTRA_TOPK, device
            )[0])
        indices = torch.cat(parts, dim=-1).unsqueeze(1).contiguous()
    elif kv_fp8:
        if h_kv != 1:
            raise ValueError("fp8 prefill KV requires h_kv=1")
        num_blocks = (s_kv + PAGE_SIZE - 1) // PAGE_SIZE
        kv = _make_packed_fp8_kv_pool(
            num_blocks, PAGE_SIZE, 1, d, prefill_fp8_kv_format(d), device
        )
    else:
        kv = torch.randn((s_kv, h_kv, d), dtype=dtype, device=device)
    case = prefill_case(kv_name, s_q, s_kv, h_q, h_kv, d, dv, topk)
    valid_topk = prefix_topk = topk
    if SPARSE_INDICES_MODE == "kpool":
        # One request that has seen the whole pool, all rows on its page table.
        if not kv_fp8 and s_kv % PAGE_SIZE:
            raise ValueError("kpool rows over an unpaged KV need s_kv % page_size == 0")
        context = KPOOL_CONTEXT if KPOOL_CONTEXT is not None else s_kv
        valid_topk = kpool_topk_length(context)
        prefix_topk = kpool_prefix_length(context)
        indices = make_sparse_indices(
            s_q, s_kv, h_kv, topk, device, kpool=(context, context, PAGE_SIZE)
        )
    elif SPARSE_INDICES_MODE == "causal":
        # The index row carries the compressed top-k and then the SWA window.
        valid_topk = prefix_topk = indices.shape[-1]
    else:
        indices = make_sparse_indices(s_q, s_kv, h_kv, topk, device)
    topk_length = torch.full((s_q,), prefix_topk, dtype=torch.int32, device=device)

    sm_scale = d**-0.5
    _, _, _, perf = SPARSE_FUNC_TABLE[target](
        q, kv, indices, sm_scale, dv, topk_length=topk_length
    )
    torch.xpu.empty_cache()

    flops, bytes_moved = sparse_metrics(
        s_q, s_kv, h_q, h_kv, d, dv, valid_topk, dtype, kv_fp8=kv_fp8
    )
    tflops = flops / 10**9 / perf
    bw = bytes_moved / 10**6 / perf
    print(f"perf {target}: {perf:.3f} ms, {tflops:.0f} TFLOPS, {bw:.0f} GB/s")
    reporter.record(
        case,
        perf * 1e3,
        metric="e2e",
        tflops=tflops,
        bw_gbs=bw,
    )
    return perf, bw, tflops


sparse_available_targets = [
    "flash_mla_sparse_fwd",
    "flash_mla_with_kvcache",
]


DEFAULT_PREFILL_SHAPES = {
    "s_q": [8192],
    "s_kv": [8192],
    "h_q": [16],
    "h_kv": [1],
    "d": [512],
    "dv": [512],
    "topk": [512],
    "dtype": [torch.bfloat16],
}


DEFAULT_SPARSE_DECODE_FP8_SHAPES = {
    "b": [16],
    "seq_q": [1],
    "s_kv": [8192],  # typical seqlen: 3500, long-context: 1M
    "h_q": [16],  # v4-flash + TP4: 16, v4-pro + TP8: 16
    "h_kv": [1],
    "d": [512],  # 512: DeepSeek V4, 576: DeepSeek V3.2
    "dv": [512],
    "topk": [128],  # SWA: 128
    "extra_topk": [
        512
    ],  # v4-flash CSA: 512, v4-pro CSA: 1024, long-context 1M + HCA: 7.8k
    "custom_topk_length": [None],
    "custom_extra_topk_length": [None],
    "q_dtype": [torch.bfloat16],
    "kv_dtype": [torch.float8_e4m3fn],
}

# GLM-5.3-Flash deployment cases (see the module docstring): 64 query heads,
# whole at TP1 or split over TP2 / TP4, a single latent KV head so every card
# reads the same rows, 512 B/token, kpool rows 2051 wide. Row counts follow the sglang recipe
# (64 running requests, 4 MTP verify rows per request, 8192-token prefill
# chunks). Fields: id, h_q, rows, s_kv, context per request, topk_length,
# entries.
GLM53_SOFTMAX_SCALE = 1.0 / 16  # qk_head_dim 256
GLM53_FLASH_CASES = (
    # D: decode and MTP-verify rows at an 8K context, s_kv = rows x 8192.
    ("D1", 16, 1, 8192, 8192, 2051, ("decode",)),
    ("D2", 16, 4, 32768, 8192, 2051, ("decode",)),
    ("D3", 16, 16, 131072, 8192, 2051, ("decode",)),
    ("D4", 16, 64, 524288, 8192, 2051, ("decode",)),
    ("D5", 16, 256, 2097152, 8192, 2051, ("decode",)),
    ("D6", 32, 16, 131072, 8192, 2051, ("decode",)),
    ("D7", 32, 256, 2097152, 8192, 2051, ("decode",)),
    ("D8", 64, 64, 524288, 8192, 2051, ("decode",)),
    # L: gather locality at a 128K context (L2 is a 4 GiB pool) and at the
    # 1M-token maximum context.
    ("L1", 16, 1, 131072, 131072, 2051, ("decode",)),
    ("L2", 16, 64, 8388608, 131072, 2051, ("decode",)),
    ("L3", 16, 1, 1048576, 1048576, 2051, ("decode",)),
    # S: short-context rows, 64 requests at 512 tokens.
    ("S1", 16, 64, 32768, 512, 512, ("decode",)),
    # P: prefill chunks of one 32K-token request on both entry points.
    ("P1", 16, 1024, 32768, 32768, 2051, ("prefill", "decode")),
    ("P2", 16, 8192, 32768, 32768, 2051, ("prefill", "decode")),
    ("P3", 32, 8192, 32768, 32768, 2051, ("prefill", "decode")),
    ("P4", 64, 8192, 32768, 32768, 2051, ("prefill", "decode")),
)
CASE_SETS = {"glm5.3-flash": GLM53_FLASH_CASES}


def build_case_set_shape_configs(args: argparse.Namespace) -> list[dict[str, Any]]:
    cases = CASE_SETS[args.case_set]
    if args.case:
        known = {case[0] for case in cases}
        unknown = sorted(set(args.case) - known)
        if unknown:
            raise ValueError(
                f"unknown case id(s) {unknown}; choices: {', '.join(sorted(known))}"
            )
        cases = [case for case in cases if case[0] in set(args.case)]
    shape_configs: list[dict[str, Any]] = []
    for case_id, h_q, rows, s_kv, context, topk_length, entries in cases:
        if args.h_q and h_q not in args.h_q:
            continue
        shape_configs.append(
            {
                "case": case_id,
                "b": rows,
                "seq_q": 1,
                "s_kv": s_kv,
                "h_q": h_q,
                "h_kv": 1,
                "d": RAW_D_QK,
                "dv": RAW_D_QK,
                "topk": KPOOL_INDEX_WIDTH,
                "extra_topk": 0,
                "custom_topk_length": topk_length,
                "custom_extra_topk_length": None,
                "q_dtype": torch.bfloat16,
                "kv_dtype": torch.float8_e4m3fn,
                "kv_format": "v32_no_rope_raw",
                "softmax_scale": GLM53_SOFTMAX_SCALE,
                "context": context,
                "entries": ENTRY_CHOICES[args.entry] if args.entry else entries,
            }
        )
    return shape_configs


DEFAULT_DENSE_DECODE_SHAPES = {
    "b": [1],
    "seq_q": [1],
    "s_kv": [8192],
    "h_q": [128],  # TP1; TP8 would be 16
    "h_kv": [1],
    "d": [576],
    "dv": [512],
}


DTYPE_CHOICES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
    "float8_e4m3fn": torch.float8_e4m3fn,
}


def _dtype_arg(value: str) -> torch.dtype:
    try:
        return DTYPE_CHOICES[value]
    except KeyError as exc:
        raise argparse.ArgumentTypeError(
            f"unsupported dtype '{value}', choices: {', '.join(DTYPE_CHOICES)}"
        ) from exc


def _shape_values(values: list[Any] | None, default: list[Any]) -> list[Any]:
    return values if values is not None else default


def build_sparse_prefill_shape_configs(
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    dtype_values = _shape_values(args.dtype, DEFAULT_PREFILL_SHAPES["dtype"])
    shape_configs: list[dict[str, Any]] = []
    for s_q, s_kv, h_q, h_kv, d, dv, topk, dtype in product(
        _shape_values(args.s_q, DEFAULT_PREFILL_SHAPES["s_q"]),
        _shape_values(args.s_kv, DEFAULT_PREFILL_SHAPES["s_kv"]),
        _shape_values(args.h_q, DEFAULT_PREFILL_SHAPES["h_q"]),
        _shape_values(args.h_kv, DEFAULT_PREFILL_SHAPES["h_kv"]),
        _shape_values(args.d_qk, DEFAULT_PREFILL_SHAPES["d"]),
        _shape_values(args.d_v, DEFAULT_PREFILL_SHAPES["dv"]),
        _shape_values(args.topk, DEFAULT_PREFILL_SHAPES["topk"]),
        dtype_values,
    ):
        shape_configs.append(
            {
                "s_q": s_q,
                "s_kv": s_kv,
                "h_q": h_q,
                "h_kv": h_kv,
                "d": d,
                "dv": dv,
                "topk": topk,
                "dtype": dtype,
            }
        )
    return shape_configs


def build_sparse_decode_fp8_shape_configs(
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    q_dtype_values = _shape_values(
        args.q_dtype, DEFAULT_SPARSE_DECODE_FP8_SHAPES["q_dtype"]
    )
    kv_dtype_values = _shape_values(
        args.kv_dtype, DEFAULT_SPARSE_DECODE_FP8_SHAPES["kv_dtype"]
    )

    shape_configs: list[dict[str, Any]] = []
    for (
        b,
        seq_q,
        s_kv,
        h_q,
        h_kv,
        d,
        dv,
        topk,
        extra_topk,
        custom_topk_length,
        custom_extra_topk_length,
        q_dtype,
        kv_dtype,
    ) in product(
        _shape_values(args.bs, DEFAULT_SPARSE_DECODE_FP8_SHAPES["b"]),
        _shape_values(args.seq_q, DEFAULT_SPARSE_DECODE_FP8_SHAPES["seq_q"]),
        _shape_values(args.s_kv, DEFAULT_SPARSE_DECODE_FP8_SHAPES["s_kv"]),
        _shape_values(args.h_q, DEFAULT_SPARSE_DECODE_FP8_SHAPES["h_q"]),
        _shape_values(args.h_kv, DEFAULT_SPARSE_DECODE_FP8_SHAPES["h_kv"]),
        _shape_values(args.d_qk, DEFAULT_SPARSE_DECODE_FP8_SHAPES["d"]),
        _shape_values(args.d_v, DEFAULT_SPARSE_DECODE_FP8_SHAPES["dv"]),
        _shape_values(args.topk, DEFAULT_SPARSE_DECODE_FP8_SHAPES["topk"]),
        _shape_values(args.extra_topk, DEFAULT_SPARSE_DECODE_FP8_SHAPES["extra_topk"]),
        _shape_values(
            args.custom_topk_length,
            DEFAULT_SPARSE_DECODE_FP8_SHAPES["custom_topk_length"],
        ),
        _shape_values(
            args.custom_extra_topk_length,
            DEFAULT_SPARSE_DECODE_FP8_SHAPES["custom_extra_topk_length"],
        ),
        q_dtype_values,
        kv_dtype_values,
    ):
        shape_configs.append(
            {
                "b": b,
                "seq_q": seq_q,
                "s_kv": s_kv,
                "h_q": h_q,
                "h_kv": h_kv,
                "d": d,
                "dv": dv,
                "topk": topk,
                "extra_topk": extra_topk,
                "custom_topk_length": custom_topk_length,
                "custom_extra_topk_length": custom_extra_topk_length,
                "q_dtype": q_dtype,
                "kv_dtype": kv_dtype,
                "entries": ENTRY_CHOICES[args.entry or "decode"],
                "context": args.context,
            }
        )
    return shape_configs


def build_dense_decode_shape_configs(args: argparse.Namespace) -> list[dict[str, Any]]:
    d = DEFAULT_DENSE_DECODE_SHAPES
    return [
        {
            "b": b,
            "seq_q": seq_q,
            "s_kv": s_kv,
            "h_q": h_q,
            "h_kv": h_kv,
            "d": dq,
            "dv": dv,
        }
        for b, seq_q, s_kv, h_q, h_kv, dq, dv in product(
            _shape_values(args.bs, d["b"]),
            _shape_values(args.seq_q, d["seq_q"]),
            _shape_values(args.s_kv, d["s_kv"]),
            _shape_values(args.h_q, d["h_q"]),
            _shape_values(args.h_kv, d["h_kv"]),
            _shape_values(args.d_qk, d["d"]),
            _shape_values(args.d_v, d["dv"]),
        )
    ]


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=str, default="torch")
    parser.add_argument(
        "--target",
        type=str,
        default="flash_mla_sparse_fwd",
        choices=sparse_available_targets,
    )
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--one", action="store_true")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--sparse", action="store_true")
    parser.add_argument(
        "--dense-decode",
        action="store_true",
        help=(
            "Dense MLA decode (flash_attn_with_kvcache, paged bf16 cache); "
            "shape options: --bs --seq-q --s-kv --h-q --h-kv --d-qk --d-v."
        ),
    )
    parser.add_argument(
        "--case-set",
        dest="case_set",
        choices=tuple(CASE_SETS),
        help=(
            "run a deployment case set on the fp8 decode entry (see the module "
            "docstring); implies --target flash_mla_with_kvcache, "
            "--kv-format v32_no_rope_raw, --page-size 256, --sparse-indices kpool"
        ),
    )
    parser.add_argument(
        "--case",
        type=str,
        nargs="+",
        help="case id(s) of the --case-set to run, e.g. D4 P1 (default: all)",
    )
    parser.add_argument(
        "--entry",
        choices=tuple(ENTRY_CHOICES),
        help=(
            "flash_mla_with_kvcache entry for sparse decode fp8 shapes: the "
            "decode kernel (default), is_prefill=True, or both on identical "
            "tensors"
        ),
    )
    parser.add_argument(
        "--page-size",
        dest="page_size",
        type=int,
        help="tokens per KV page (default 64; 256 with --case-set)",
    )
    parser.add_argument(
        "--context",
        type=int,
        help=(
            "kpool pattern: tokens each request has seen (default: s_kv / rows "
            "for the decode entry, s_kv for the prefill benchmark)"
        ),
    )
    parser.add_argument(
        "--kv-format",
        choices=KV_FORMATS,
        help=(
            "sparse decode KV cache format; d_qk follows the format (default "
            "v4; v32_no_rope_raw with --case-set)"
        ),
    )
    parser.add_argument(
        "--extra-kv-format",
        choices=("same", "mxfp4"),
        default="same",
        help=(
            "sparse decode extra-KV cache format: same as --kv-format, or the "
            "272-byte V4.1 MXFP4 layout (requires --kv-format v41)"
        ),
    )
    parser.add_argument(
        "--compress-ratio",
        type=int,
        default=1,
        help=(
            "sparse decode/prefill: the extra (compressed) KV cache holds "
            "s_kv // compress_ratio tokens (DeepSeek V4.1 CSA: 1 or 2)"
        ),
    )
    parser.add_argument(
        "--is-prefill",
        action="store_true",
        help=(
            "alias for --entry prefill: pass is_prefill=True so --seq-q may "
            "exceed 1 (V4.1 and V32_NO_ROPE_RAW run the fused sparse prefill "
            "kernel)"
        ),
    )
    parser.add_argument(
        "--prefill-kv",
        choices=("bf16", "fp8", "both"),
        default="bf16",
        help=(
            "sparse prefill KV source: the --dtype tensor, the packed fp8 "
            "cache selected by d_qk (576: V3.2 fp8_ds_mla, 512: "
            "V32_NO_ROPE_RAW; via flash_mla_with_kvcache is_prefill=True), "
            "or both"
        ),
    )
    parser.add_argument(
        "--sparse-indices",
        choices=(
            "random",
            "random_with_replacement",
            "random_sorted",
            "shared_random",
            "contiguous",
            "causal",
            "kpool",
        ),
        help=(
            "index pattern (default random; kpool with --case-set). causal (sparse "
            "decode/prefill): queries are the last seq_q of s_kv tokens, SWA = window "
            "of --topk ending at the query, extra = random top-k among the compressed "
            "tokens it can see. kpool is the GLM-5.3-Flash indexer output, see the "
            "module docstring"
        ),
    )
    parser.add_argument(
        "--bs",
        type=int,
        nargs="+",
        help="Batch size(s) for sparse decode fp8 benchmark.",
    )
    parser.add_argument(
        "--seq-q",
        dest="seq_q",
        type=int,
        nargs="+",
        help="Query sequence length(s) for sparse decode fp8 benchmark.",
    )
    parser.add_argument(
        "--s-q",
        dest="s_q",
        type=int,
        nargs="+",
        help="Query token count(s) for sparse prefill benchmark.",
    )
    parser.add_argument(
        "--s-kv",
        dest="s_kv",
        type=int,
        nargs="+",
        help="KV sequence length(s).",
    )
    parser.add_argument(
        "--h-q",
        dest="h_q",
        type=int,
        nargs="+",
        help="Query head count(s).",
    )
    parser.add_argument(
        "--h-kv",
        dest="h_kv",
        type=int,
        nargs="+",
        help="KV head count(s).",
    )
    parser.add_argument(
        "--d-qk",
        dest="d_qk",
        type=int,
        nargs="+",
        help="Q/K head dimension(s).",
    )
    parser.add_argument(
        "--d-v",
        dest="d_v",
        type=int,
        nargs="+",
        help="V head dimension(s).",
    )
    parser.add_argument(
        "--topk",
        type=int,
        nargs="+",
        help="Top-k value(s).",
    )
    parser.add_argument(
        "--extra-topk",
        dest="extra_topk",
        type=int,
        nargs="+",
        help="Extra top-k value(s) for sparse decode fp8 benchmark.",
    )
    parser.add_argument(
        "--custom-topk-length",
        dest="custom_topk_length",
        type=int,
        nargs="+",
        help=(
            "Active main top-k length(s) for sparse decode; overrides the "
            "default full top-k length without changing indices capacity."
        ),
    )
    parser.add_argument(
        "--custom-extra-topk-length",
        dest="custom_extra_topk_length",
        type=int,
        nargs="+",
        help=(
            "Active extra top-k length(s) for sparse decode; overrides the "
            "default full extra-top-k length without changing indices capacity."
        ),
    )
    parser.add_argument(
        "--dtype",
        type=_dtype_arg,
        nargs="+",
        choices=tuple(DTYPE_CHOICES.values()),
        help="Input dtype(s) for sparse prefill benchmark.",
    )
    parser.add_argument(
        "--q-dtype",
        dest="q_dtype",
        type=_dtype_arg,
        nargs="+",
        choices=tuple(DTYPE_CHOICES.values()),
        help="Q dtype(s) for sparse decode fp8 benchmark.",
    )
    parser.add_argument(
        "--kv-dtype",
        dest="kv_dtype",
        type=_dtype_arg,
        nargs="+",
        choices=tuple(DTYPE_CHOICES.values()),
        help="KV dtype(s) for sparse decode fp8 benchmark.",
    )
    parser.add_argument(
        "--xpu-graph",
        action="store_true",
        help="Time sparse decode under XPU graph replay, as vLLM runs it.",
    )
    return parser.parse_args()


def print_sparse_prefill_perf_summary_table(
    rows: list[dict[str, Any]], columns: list[str]
) -> None:
    if not rows:
        print("No benchmark rows to summarize.")
        return

    widths = [len(col) for col in columns]
    for row in rows:
        for i, col in enumerate(columns):
            widths[i] = max(widths[i], len(str(row[col])))

    header = (
        "| " + " | ".join(col.ljust(widths[i]) for i, col in enumerate(columns)) + " |"
    )
    separator = "|-" + "-|-".join("-" * w for w in widths) + "-|"
    print(header)
    print(separator)
    for row in rows:
        line = (
            "| "
            + " | ".join(
                str(row[col]).ljust(widths[i]) for i, col in enumerate(columns)
            )
            + " |"
        )
        print(line)


if __name__ == "__main__":
    args = get_args()

    if args.compare:
        raise ValueError(
            "--compare is no longer supported after removing Triton baseline"
        )

    case_set = args.case_set
    if case_set is not None:
        # Deployment cases run the fp8 entry on the GLM-5.3-Flash layout with
        # its 256-token pages and kpool index rows unless overridden.
        args.target = "flash_mla_with_kvcache"
    kv_format = args.kv_format or ("v32_no_rope_raw" if case_set else "v4")
    SPARSE_INDICES_MODE = args.sparse_indices or ("kpool" if case_set else "random")
    PAGE_SIZE = args.page_size or (256 if case_set else 64)
    KPOOL_CONTEXT = args.context
    DECODE_XPU_GRAPH = args.xpu_graph
    DECODE_EXTRA_KV_FORMAT = args.extra_kv_format
    DECODE_COMPRESS_RATIO = args.compress_ratio
    PREFILL_EXTRA_TOPK = args.extra_topk[0] if args.extra_topk else 0
    if args.is_prefill:
        # Compatibility alias for --entry prefill.
        args.entry = "both" if args.entry == "both" else "prefill"

    sparse_prefill_shape_configs = build_sparse_prefill_shape_configs(args)
    if case_set is not None:
        sparse_decode_fp8_shape_configs = build_case_set_shape_configs(args)
    else:
        sparse_decode_fp8_shape_configs = build_sparse_decode_fp8_shape_configs(args)

    if not args.one and not args.all:
        args.one = True

    benchmark_type = "all" if args.all else args.target
    benchmark_type = f"sparse_{case_set or benchmark_type}"
    if args.dense_decode:
        benchmark_type = "dense_decode"
    csv_path = f"{benchmark_type}_perf.csv"

    with open(csv_path, "w") as fout:
        if args.dense_decode:
            fout.write("name,batch,seq_q,s_kv,head,d_qk,d_v,latency_ms,bw,tflops\n")
            for shape in build_dense_decode_shape_configs(args):
                try:
                    row = benchmark_dense_decode_one(shape)
                except RuntimeError as exc:
                    status = reporter.status_for(exc)
                    if status is None or not reporter.enabled():
                        raise
                    reporter.record(
                        f"dense_decode/B{shape['b']}_Q{shape['seq_q']}_KV{shape['s_kv']}"
                        f"_Hq{shape['h_q']}_Hkv{shape['h_kv']}_D{shape['d']}_Dv{shape['dv']}",
                        None,
                        metric="device",
                        status=status,
                        note=str(exc),
                    )
                    torch.xpu.empty_cache()
                    continue
                fout.write(
                    f"{row['name']},{row['batch']},{row['seq_q']},{row['s_kv']},{row['head']},"
                    f"{row['d_qk']},{row['d_v']},{row['latency_ms']:.3f},{row['bw']:.0f},"
                    f"{row['tflops']:.0f}\n"
                )
        elif args.target == "flash_mla_with_kvcache":
            if args.all:
                raise ValueError("sparse decode fp8 benchmark only supports --one mode")

            columns = SPARSE_DECODE_COLUMNS
            rows: list[dict[str, Any]] = []
            fout.write(",".join(columns) + "\n")
            for shape in sparse_decode_fp8_shape_configs:
                shape = {**shape, "kv_format": shape.get("kv_format", kv_format)}
                try:
                    shape_rows = benchmark_sparse_decode_fp8_one(args.target, shape)
                except (RuntimeError, AssertionError) as exc:
                    status = _bench_status(exc)
                    if status is None or not reporter.enabled():
                        raise
                    for entry in shape.get("entries") or ("decode",):
                        reporter.record(
                            sparse_decode_case(shape, entry),
                            None,
                            metric="device",
                            status=status,
                            note=str(exc),
                        )
                    torch.xpu.empty_cache()
                    continue
                for row in shape_rows:
                    rows.append(row)
                    fout.write(",".join(str(row[col]) for col in columns) + "\n")
                    fout.flush()

            print("\nSummary table (sparse decode fp8):")
            print_sparse_decode_perf_summary_table(rows, columns)
            print(f"perf metrics saved to {csv_path}")
        else:
            rows: list[dict[str, Any]] = []
            fout.write("name,kv,s_q,s_kv,head_q,topk,d_qk,d_v,latency_ms,bw,tflops\n")

            kv_fp8_modes = {"bf16": [False], "fp8": [True], "both": [False, True]}[
                args.prefill_kv
            ]
            targets = ["flash_mla_sparse_fwd"]
            for shape in sparse_prefill_shape_configs:
                for target, kv_fp8 in product(targets, kv_fp8_modes):
                    # FP8 KV prefill is served by flash_mla_with_kvcache(is_prefill=True).
                    if kv_fp8:
                        target = "flash_mla_with_kvcache"
                    kv_name = prefill_kv_name(shape["d"], shape["dtype"], kv_fp8)
                    try:
                        latency, bw, tflops = compare_sparse_a(
                            target,
                            shape["s_q"],
                            shape["s_kv"],
                            shape["h_q"],
                            shape["h_kv"],
                            shape["d"],
                            shape["dv"],
                            shape["topk"],
                            shape["dtype"],
                            kv_fp8=kv_fp8,
                        )
                    except (RuntimeError, AssertionError) as exc:
                        status = _bench_status(exc)
                        if status is None or not reporter.enabled():
                            raise
                        reporter.record(
                            prefill_case(
                                kv_name, shape["s_q"], shape["s_kv"], shape["h_q"],
                                shape["h_kv"], shape["d"], shape["dv"], shape["topk"],
                            ),
                            None,
                            metric="e2e",
                            status=status,
                            note=str(exc),
                        )
                        torch.xpu.empty_cache()
                        continue
                    rows.append(
                        {
                            "name": target,
                            "kv": kv_name,
                            "s_q": shape["s_q"],
                            "s_kv": shape["s_kv"],
                            "head_q": shape["h_q"],
                            "topk": shape["topk"],
                            "d_qk": shape["d"],
                            "d_v": shape["dv"],
                            "latency_ms": f"{latency:.3f}",
                            "bw": f"{bw:.0f}",
                            "tflops": f"{tflops:.0f}",
                        }
                    )
                    fout.write(
                        f"{target},{kv_name},{shape['s_q']},{shape['s_kv']},{shape['h_q']},"
                        f"{shape['topk']},{shape['d']},{shape['dv']},"
                        f"{latency:.3f},{bw:.0f},{tflops:.0f}\n"
                    )

            print("\nSummary table (sparse prefill):")
            print_sparse_prefill_perf_summary_table(
                rows,
                [
                    "name",
                    "kv",
                    "s_q",
                    "s_kv",
                    "head_q",
                    "topk",
                    "d_qk",
                    "d_v",
                    "latency_ms",
                    "bw",
                    "tflops",
                ],
            )
            print(f"perf metrics saved to {csv_path}")
