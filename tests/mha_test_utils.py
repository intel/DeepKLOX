# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Shared reference and device utilities for XE3 MHA tests."""

import contextlib
import math
import re
from typing import Callable, Optional

import pytest
import torch

FP8_DTYPE = torch.float8_e4m3fn

# Cross both the BF16 (128 rows) and FP8 (256 rows) Q-tile boundaries.
D256_VARLEN_GQA_CASE = ((64, 4), ([129, 257] + [17] * 6, [161, 321] + [31] * 6))

# Causal mixed-format hdim128 prefill with a 256-row Q tile (split group 3 of the generated TUs).
# Query lengths stay <= 1024: longer ones take the KV dequant pre-pass. The Q-tile heuristic needs
# ceil(q / 256) * batch * hq >= 4 * (number of XeCores); both shapes leave room for large Xe-core counts.
MIXED_CAUSAL_LARGE_Q_SHAPE = (2, 1024, 4096, 32, 4)  # (batch, q, kv, hq, hk)
MIXED_CAUSAL_LARGE_Q_VARLEN_CASE = ((32, 4), ([1024] * 4, [4096] * 4))


def _gqa8_heads(min_heads):
    """Query heads (a multiple of 8, GQA 8) of at least min_heads."""
    return 8 * max(1, math.ceil(min_heads / 8))


def d256_bf16_mono_case(causal, tile_rows):
    """(query_len, kv_len, hq, hk) of one sequence for which xe35_bf16_d256_mono_tile_rows picks
    tile_rows; heads scale with the XeCore count. Causal tile_rows 0 is the short shape that
    falls back to the low-wave Q64xK64xSG8 CuTe tile instead."""
    cores = torch.xpu.get_device_properties().gpu_subslice_count
    if causal:
        q, kv, hq = {
            0: (1024, 1024, 8),
            64: (1024, 2048, 8),
            128: (1024, 2048, _gqa8_heads(cores / 2)),
            256: (4096, 4096, _gqa8_heads(cores / 4)),
        }[tile_rows]
    else:
        q, kv, hq = {
            64: (512, 512, 8),
            128: (512, 512, _gqa8_heads(cores / 2)),
            256: (512, 2048, _gqa8_heads(cores)),
            512: (512, 4096, _gqa8_heads(2 * cores)),
        }[tile_rows]
    return q, kv, hq, hq // 8


def h128_mono_varlen_case(causal):
    """(query_len, kv_len, hq, hk) of one varlen sequence that the hdim128 FP8 E4M3 (and, on CRI
    SKU1, BF16) monolithic kernels take; heads scale with the XeCore count."""
    cores = torch.xpu.get_device_properties().gpu_subslice_count
    if causal:
        q = kv = 2048
        hq = _gqa8_heads(3 * cores / 4)
    else:
        # Non-causal varlen takes the mono kernels above 2048 query rows only.
        q = kv = 2560
        hq = _gqa8_heads(2 * cores / 5)
    return q, kv, hq, hq // 8


MHA_PREFILL_FULL_SCOPE_PARAMS = {
    "default": {
        "dtype": [torch.float16, torch.bfloat16],
        "head_size": [64, 128],
        "causal": [False, True],
        "block_size": [16, 32, 64, 128],
    },
}

MHA_PREFILL_CI_SCOPE_PARAMS = {
    "default": {
        "dtype": [torch.bfloat16],
        "head_size": [128],
        "causal": [False, True],
        "block_size": [64],
    },
}

MHA_DECODE_FULL_SCOPE_PARAMS = {
    "default": {
        "dtype": [torch.float16, torch.bfloat16],
        "head_size": [64, 128],
        "num_splits": [1, 2],
        "block_size": [16, 32, 64, 128],
    },
}

MHA_DECODE_CI_SCOPE_PARAMS = {
    "default": {
        "dtype": [torch.bfloat16],
        "head_size": [128],
        "num_splits": [1],
        "block_size": [64],
    },
}

MHA_FP8_PREFILL_FULL_SCOPE_PARAMS = {
    "default": {
        "fp8_dtype": [torch.float8_e4m3fn, torch.float8_e5m2],
        "o_dtype": [torch.float16, torch.bfloat16],
        "is_causal": [False, True],
        "window_left,use_sink": [(None, False), (16, False), (None, True)],
        "block_size": [64, 128],
    },
}

MHA_FP8_PREFILL_CI_SCOPE_PARAMS = {
    "default": {
        "fp8_dtype": [torch.float8_e4m3fn],
        "o_dtype": [torch.bfloat16],
        "is_causal": [False, True],
        "window_left,use_sink": [(None, False)],
        "block_size": [64],
    },
}

MHA_FP8_DECODE_FULL_SCOPE_PARAMS = {
    "default": {
        "fp8_dtype": [torch.float8_e4m3fn, torch.float8_e5m2],
        "o_dtype": [torch.float16, torch.bfloat16],
        "window_left,use_sink": [(None, False), (16, False), (None, True)],
        "block_size": [32, 64, 128],
    },
}

MHA_FP8_DECODE_CI_SCOPE_PARAMS = {
    "default": {
        "fp8_dtype": [torch.float8_e4m3fn],
        "o_dtype": [torch.bfloat16],
        "window_left,use_sink": [(None, False)],
        "block_size": [64],
    },
}

WINDOW_SINK_IDS = ["plain", "sliding_window", "sink"]
NUM_SPLITS_IDS = ["direct", "split_kv"]

# Q/K/V formats of the XE3 kernels: (q dtype, kv dtype); every kind writes bf16 output.
MHA_KINDS = {
    "bf16": (torch.bfloat16, torch.bfloat16),
    "fp8_e4m3": (torch.float8_e4m3fn, torch.float8_e4m3fn),
    "fp8_e5m2": (torch.float8_e5m2, torch.float8_e5m2),
    "fp16q_fp8kv": (torch.float16, torch.float8_e4m3fn),
    # bf16 Q passed as is with an E4M3 KV cache; runs the bf16 MMA.
    "bf16q_fp8kv": (torch.bfloat16, torch.float8_e4m3fn),
    # Packed E2M1 Q/K (two values per byte) with BF16 V; no scales.
    "fp4_e2m1": (torch.float4_e2m1fn_x2, torch.float4_e2m1fn_x2),
}

_E2M1_VALUES = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def quantize_e2m1(x: torch.Tensor):
    """Round to the nearest E2M1 value; returns (packed float4_e2m1fn_x2, dequantized)."""
    values = _E2M1_VALUES.to(x.device)
    mag = x.float().abs().clamp(max=6.0)
    code = (mag.unsqueeze(-1) - values).abs().argmin(-1).to(torch.uint8)
    code = code | ((x < 0) & (code != 0)).to(torch.uint8) << 3
    deq = values[code.long() & 7] * torch.where(code >= 8, -1.0, 1.0)
    packed = code[..., 0::2] | (code[..., 1::2] << 4)
    return packed.view(torch.float4_e2m1fn_x2), deq


class QuantizedMha:
    """Kernel inputs of one MHA kind plus the dequantized tensors the reference reads."""

    def __init__(self, kind: str, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        q_dtype, kv_dtype = MHA_KINDS[kind]
        self.kind = kind
        self.kwargs = {}
        self.intermediate_dtype = None
        if kind == "bf16":
            self.q, self.k, self.v = q.to(q_dtype), k.to(kv_dtype), v.to(kv_dtype)
            self.ref_q, self.ref_k, self.ref_v = self.q, self.k, self.v
            return
        if kind == "fp4_e2m1":
            # Scale into the E2M1 range; the kernel reads no scales, so the reference uses the
            # same quantized values.
            self.q, self.ref_q = quantize_e2m1(q * 4)
            self.k, self.ref_k = quantize_e2m1(k * 4)
            self.v = v.to(torch.bfloat16)
            self.ref_v = self.v
            return

        def per_tensor(x, dtype):
            scale = (x.float().abs().amax() / 200).clamp(min=1e-6).float()
            xq = (x.float() / scale).to(dtype)
            return xq, scale, xq.float() * scale

        if q_dtype in (torch.float16, torch.bfloat16):
            # 16-bit Q with an fp8 KV cache: Q is not quantized and the 16-bit MMA rounds P to
            # the Q type.
            self.q = q.to(q_dtype)
            self.ref_q = self.q.float()
            self.intermediate_dtype = q_dtype
        else:
            self.q, q_scale, self.ref_q = per_tensor(q, q_dtype)
            self.kwargs["q_descale"] = q_scale
            self.intermediate_dtype = q_dtype
        self.k, k_scale, self.ref_k = per_tensor(k, kv_dtype)
        self.v, v_scale, self.ref_v = per_tensor(v, kv_dtype)
        self.kwargs["k_descale"] = k_scale
        self.kwargs["v_descale"] = v_scale

    @property
    def tolerance(self) -> float:
        return 2e-2 if self.kind in ("bf16", "fp4_e2m1") else 1.5e-1

    # bf16 Q with fp8 K/V: the reference rounds P to bf16 like the kernel's bf16 MMA, so only
    # accumulation order differs and the bound must stay below the small outputs on long KV.
    @property
    def atol(self) -> float:
        return 2e-3 if self.kind == "bf16q_fp8kv" else self.tolerance

    @property
    def rtol(self) -> float:
        return 2e-2 if self.kind == "bf16q_fp8kv" else self.tolerance


def check_decode_replay(
    run: Callable[[], torch.Tensor], v_cache: torch.Tensor, expected: torch.Tensor,
    *, atol: float, rtol: float,
) -> None:
    side = torch.xpu.Stream()
    side.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(side):
        run()
    torch.xpu.current_stream().wait_stream(side)
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph, stream=side):
        static_out = run()
    # Negating V preserves the attention weights and negates the reference.
    if v_cache.dtype == FP8_DTYPE:
        v_cache.view(torch.uint8).bitwise_xor_(0x80)
    else:
        v_cache.neg_()
    static_out.fill_(float("nan"))
    graph.replay()
    torch.xpu.synchronize()
    torch.testing.assert_close(static_out.float().cpu(), -expected.float(), atol=atol, rtol=rtol)


def fp16q_fp8kv_bf16_tolerance(max_v_scale: float, min_kv: int) -> dict[str, float]:
    # BF16 output rounding plus FP16 P rounding. Near cancellation, budget
    # two FP16 epsilons at the RMS of a mean of unit-variance V samples.
    eps = torch.finfo(torch.float16).eps
    return {
        "atol": 2 * eps * max_v_scale / math.sqrt(min_kv),
        "rtol": torch.finfo(torch.bfloat16).eps / 2 + eps,
    }


def mha_varlen_ref(q, k, v, cu_q, cu_k, causal, intermediate_dtype=None):
    """Per-sequence reference over packed [tokens, heads, dim] tensors."""
    outs = []
    for b in range(len(cu_q) - 1):
        outs.append(mha_attention_ref(
            q[cu_q[b]:cu_q[b + 1]].unsqueeze(0),
            k[cu_k[b]:cu_k[b + 1]].unsqueeze(0),
            v[cu_k[b]:cu_k[b + 1]].unsqueeze(0),
            causal=causal,
            intermediate_dtype=intermediate_dtype,
        )[0].float())
    return torch.cat(outs)


def pack_paged_kv(k: torch.Tensor, v: torch.Tensor, lens, page_size: int,
                  spare_pages: int = 3):
    """Scatter packed [tokens, heads, dim] K/V of each sequence into shuffled pages."""
    pages_per_seq = [(n + page_size - 1) // page_size for n in lens]
    total_pages = sum(pages_per_seq) + spare_pages
    perm = torch.randperm(total_pages, device="cpu").tolist()
    table = torch.zeros(len(lens), max(pages_per_seq), dtype=torch.int32)
    nxt = 0
    for b in range(len(lens)):
        for p in range(pages_per_seq[b]):
            table[b, p] = perm[nxt]
            nxt += 1

    def scatter(x):
        # Packed fp4 supports few ops; move its bytes as uint8.
        fp4 = x.dtype == torch.float4_e2m1fn_x2
        src_x = x.view(torch.uint8) if fp4 else x
        cache = torch.zeros(total_pages, page_size, *x.shape[1:], dtype=src_x.dtype,
                            device=x.device)
        start = 0
        for b, n in enumerate(lens):
            for p in range(pages_per_seq[b]):
                rows = min(page_size, n - p * page_size)
                cache[int(table[b, p]), :rows] = src_x[start + p * page_size:
                                                       start + p * page_size + rows]
            start += n
        return cache.view(torch.float4_e2m1fn_x2) if fp4 else cache

    return scatter(k), scatter(v), table.to(k.device)


def hnd_copy(x: torch.Tensor) -> torch.Tensor:
    """[tokens, heads, dim] view of a head-major copy of x (packed fp4 is moved as bytes)."""
    fp4 = x.dtype == torch.float4_e2m1fn_x2
    src = x.view(torch.uint8) if fp4 else x
    out = src.transpose(0, 1).contiguous().transpose(0, 1)
    return out.view(torch.float4_e2m1fn_x2) if fp4 else out


def pack_paged_kv_hnd(k: torch.Tensor, v: torch.Tensor, lens, page_size: int,
                      spare_pages: int = 3):
    """Like pack_paged_kv, but the pages live in one head-major [heads, rows, dim] pool.

    The returned caches are [num_pages, page_size, heads, dim] views of that pool.
    """
    k_nhd, v_nhd, table = pack_paged_kv(k, v, lens, page_size, spare_pages)
    num_pages, _, heads, dim = k_nhd.shape

    def to_pool(cache):
        fp4 = cache.dtype == torch.float4_e2m1fn_x2
        src = cache.view(torch.uint8) if fp4 else cache
        dim = src.shape[-1]
        pool = src.reshape(num_pages * page_size, heads, dim).transpose(0, 1).contiguous()
        pool = pool.view(torch.float4_e2m1fn_x2) if fp4 else pool
        return pool.view(heads, num_pages, page_size, dim).permute(1, 2, 0, 3)

    return to_pool(k_nhd), to_pool(v_nhd), table


def construct_local_mask(
    seqlen_q: int,
    seqlen_k: int,
    window_size: tuple = (None, None),
    sink_token_length: int = 0,
    device=None,
) -> torch.Tensor:
    row_idx = torch.arange(seqlen_q, device=device, dtype=torch.long).unsqueeze(1)
    col_idx = torch.arange(seqlen_k, device=device, dtype=torch.long)
    sk = seqlen_k
    sq = seqlen_q
    if window_size[0] is None:
        return col_idx > row_idx + sk - sq + window_size[1]
    if window_size[1] is None:
        local_mask_left = col_idx > sk
    else:
        local_mask_left = col_idx > min(
            row_idx + sk - sq + window_size[1], sk)
    return torch.logical_or(
        local_mask_left,
        torch.logical_and(col_idx < row_idx + sk - sq - window_size[0],
                          col_idx >= sink_token_length),
    )


def mha_attention_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = False,
    window_size: tuple = (None, None),
    learnable_sink: Optional[torch.Tensor] = None,
    intermediate_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Float32 MHA/GQA reference with optional intermediate rounding.

    Inputs and output use shape ``(batch, seqlen, heads, dim)``.
    """
    if causal:
        window_size = (window_size[0], 0)
    dtype_og = q.dtype
    q, k, v = q.float(), k.float(), v.float()

    seqlen_q, seqlen_k = q.shape[1], k.shape[1]
    k = k.repeat_interleave(q.shape[2] // k.shape[2], dim=2)
    v = v.repeat_interleave(q.shape[2] // v.shape[2], dim=2)
    softmax_scale = 1.0 / math.sqrt(q.shape[-1])
    scores = torch.einsum("bthd,bshd->bhts", q * softmax_scale, k)

    local_mask = None
    if window_size[0] is not None or window_size[1] is not None:
        local_mask = construct_local_mask(
            seqlen_q, seqlen_k, window_size, device=q.device)
    if local_mask is not None:
        scores.masked_fill_(local_mask, float("-inf"))

    if learnable_sink is None:
        attention = torch.softmax(scores, dim=-1).to(v.dtype)
    else:
        scores_fp32 = scores.to(torch.float32)
        logits_max = torch.amax(scores_fp32, dim=-1, keepdim=True)
        learnable_sink = learnable_sink[:, None, None]
        logits_or_sinks_max = torch.maximum(learnable_sink, logits_max)
        unnormalized_scores = torch.exp(scores_fp32 - logits_or_sinks_max)
        normalizer = unnormalized_scores.sum(dim=-1, keepdim=True) + torch.exp(
            learnable_sink - logits_or_sinks_max)
        attention = (unnormalized_scores / normalizer).to(v.dtype)

    if local_mask is not None:
        attention = attention.masked_fill(
            torch.all(local_mask, dim=-1, keepdim=True), 0.0)
    if intermediate_dtype is not None:
        attention = attention.to(intermediate_dtype).to(attention.dtype)

    output = torch.einsum("bhts,bshd->bthd", attention, v)
    return output.to(dtype=dtype_og)


def fp8_attention_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = False,
    window_size: tuple = (None, None),
    learnable_sink: Optional[torch.Tensor] = None,
    intermediate_dtype: Optional[torch.dtype] = FP8_DTYPE,
) -> torch.Tensor:
    """MHA/GQA reference that rounds softmax probabilities through FP8."""
    return mha_attention_ref(
        q,
        k,
        v,
        causal=causal,
        window_size=window_size,
        learnable_sink=learnable_sink,
        intermediate_dtype=intermediate_dtype,
    )


def skip_if_xe3_mha_unsupported(
    out_dtype: Optional[torch.dtype] = None,
    window_left: Optional[int] = None,
    use_sink: bool = False,
    per_token_q_scale: bool = False,
) -> None:
    """Skip cases the XE3 MHA interface rejects (same scope as the SYCL-TLA baseline)."""
    reasons = []
    if out_dtype is not None and out_dtype != torch.bfloat16:
        reasons.append(f"{out_dtype} output")
    if window_left is not None:
        reasons.append("sliding window")
    if use_sink:
        reasons.append("attention sink")
    if per_token_q_scale:
        reasons.append("per-token Q scales")
    if reasons:
        pytest.skip("XE3 MHA does not support " + ", ".join(reasons))


def skip_if_head_dim_unsupported(kind: str, head_size: int, varlen: bool = False,
                                 num_splits: int = 1, seqused_k: bool = False) -> None:
    """Skip formats and modes the XE3 MHA kernels do not build for a head dimension."""
    if head_size == 72 and kind != "bf16":
        pytest.skip("hdim72 has BF16 kernels only")
    if head_size == 72 and num_splits > 1:
        pytest.skip("hdim72 has prefill kernels only, without split-KV")
    if head_size == 72 and varlen and seqused_k:
        pytest.skip("hdim72 has prefill kernels only, which take no seqused_k with varlen")
    if head_size == 512 and varlen:
        pytest.skip("hdim512 has no varlen kernels")
    if kind == "fp4_e2m1" and head_size in (96, 512):
        pytest.skip(f"hdim{head_size} has no E2M1 kernels")


@contextlib.contextmanager
def skip_if_head_dim_not_built(head_size):
    """Skip when the head dim was left out of the build (DEEPKLOX_MHA_HEAD_DIMS; CI builds 128,256)."""
    try:
        yield
    except RuntimeError as e:
        message = str(e)
        if f"MHA head_dim {head_size} was not built" in message:
            pytest.skip(message.splitlines()[0])
        raise


@contextlib.contextmanager
def skip_if_page_size_not_built(page_size):
    try:
        yield
    except RuntimeError as e:
        message = str(e)
        if (
            page_size is not None and f"MHA page size {page_size} was not built" in message
        ):
            pytest.skip(message.splitlines()[0])
        raise


@contextlib.contextmanager
def skip_if_page_size_unsupported():
    """Skip when the selected XE3 kernel config needs a larger page (KV tile) size, or the page
    size was left out of the build (DEEPKLOX_MHA_PAGE_SIZES; CI omits 1024)."""
    try:
        yield
    except RuntimeError as e:
        message = str(e)
        if "KV tile size" in message or re.search(r"MHA page size \d+ was not built", message):
            pytest.skip(message.splitlines()[0])
        raise


def is_xe3() -> bool:
    try:
        from deepklox import _C

        return bool(_C.is_xe3p())
    except Exception:
        return False
