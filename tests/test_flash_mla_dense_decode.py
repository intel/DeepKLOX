# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Correctness tests for paged dense MLA decode via flash_attn_with_kvcache."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import List, Tuple

import pytest
import torch

from deepklox import _C
from deepklox.flash_attn_interface import flash_attn_with_kvcache

from .utils import get_scope_params


@dataclass(frozen=True)
class DenseMlaCase:
    batch_size: int
    q_len: int
    kv_len: int
    varlen: bool
    causal: bool
    num_q_heads: int = 128
    num_kv_heads: int = 1
    qk_dim: int = 576
    v_dim: int = 512
    page_size: int = 64
    num_splits: int = 0
    zero_kv_prob: float = 0.0
    seed: int = 0


def _build_full_cases() -> List[DenseMlaCase]:
    return [
        DenseMlaCase(
            batch_size=bs,
            q_len=1,
            kv_len=sk,
            varlen=varlen,
            causal=causal,
            num_q_heads=hq,
            num_kv_heads=1,
            page_size=64,
            num_splits=0,
        )
        for bs in (1, 2, 6, 64)
        for sk in (64, 140, 4096)
        for hq in (1, 3, 22, 63, 64, 126, 128)
        for varlen in (False, True)
        for causal in (False, True)
    ]


def _build_ci_cases() -> List[DenseMlaCase]:
    return [
        DenseMlaCase(
            batch_size=1,
            q_len=1,
            kv_len=8192,
            varlen=True,
            causal=False,
            num_q_heads=128,
            num_kv_heads=1,
            page_size=64,
            num_splits=0,
        ),
    ]


FULL_SCOPE_PARAMS = {"test_flash_mla_dense_decode": {"cases": _build_full_cases()}}
CI_SCOPE_PARAMS = {"test_flash_mla_dense_decode": {"cases": _build_ci_cases()}}
ACTIVE_SCOPE_PARAMS = get_scope_params(
    FULL_SCOPE_PARAMS,
    CI_SCOPE_PARAMS,
    "test_flash_mla_dense_decode",
)


def _sample_kv_lengths(case: DenseMlaCase, gen: torch.Generator) -> torch.Tensor:
    if not case.varlen:
        lens = torch.full((case.batch_size,), case.kv_len, dtype=torch.int32)
    else:
        jitter = torch.randn(case.batch_size, generator=gen) * (case.kv_len * 0.5)
        lens = (case.kv_len + jitter).round().clamp(min=case.q_len).to(torch.int32)
    if case.zero_kv_prob > 0.0:
        drop = torch.rand(case.batch_size, generator=gen) < case.zero_kv_prob
        lens[drop] = 0
    return lens


def _make_paged_mla_inputs(
    case: DenseMlaCase,
    dtype: torch.dtype,
    device: torch.device,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    int,
    torch.Tensor,
    torch.Tensor,
]:
    """Generate shuffled paged KV cache and query tensors on ``device``."""
    gen = torch.Generator(device="cpu").manual_seed(case.seed)
    kv_lens_cpu = _sample_kv_lengths(case, gen)
    max_kv_len = int(kv_lens_cpu.max().item())
    # Pad table width to a multiple of 256 tokens so every sequence has headroom.
    padded_kv = max(((max_kv_len + 255) // 256) * 256, case.page_size)
    pages_per_seq = padded_kv // case.page_size
    total_pages = case.batch_size * pages_per_seq

    q = (
        torch.randn(
            case.batch_size,
            case.q_len,
            case.num_q_heads,
            case.qk_dim,
            generator=gen,
            dtype=torch.float32,
        )
        .mul(0.1)
        .clamp(-1.0, 1.0)
        .to(dtype=dtype)
    )
    paged_kv = (
        torch.randn(
            total_pages,
            case.page_size,
            case.num_kv_heads,
            case.qk_dim,
            generator=gen,
            dtype=torch.float32,
        )
        .mul(0.1)
        .clamp(-1.0, 1.0)
        .to(dtype=dtype)
    )
    page_table = torch.randperm(total_pages, generator=gen, dtype=torch.int32).reshape(
        case.batch_size, pages_per_seq
    )

    # Zero trailing slots and mark unused page entries with an invalid sentinel.
    invalid_page_id = 2_147_480_000
    for idx in range(case.batch_size):
        seq_len = int(kv_lens_cpu[idx].item())
        used_pages = (seq_len + case.page_size - 1) // case.page_size
        if used_pages < pages_per_seq:
            unused = page_table[idx, used_pages:]
            paged_kv[unused.long()] = 0
            page_table[idx, used_pages:] = invalid_page_id
        tail = seq_len % case.page_size
        if used_pages > 0 and tail != 0:
            last_page = int(page_table[idx, used_pages - 1].item())
            paged_kv[last_page, tail:] = 0

    cu_seqlens_q = torch.arange(
        0, (case.batch_size + 1) * case.q_len, case.q_len, dtype=torch.int32
    )
    return (
        kv_lens_cpu.to(device),
        q.to(device),
        cu_seqlens_q.to(device),
        max_kv_len,
        page_table.to(device),
        paged_kv.to(device),
    )


def _dense_mla_reference(
    q: torch.Tensor,
    paged_kv: torch.Tensor,
    page_table: torch.Tensor,
    kv_lens: torch.Tensor,
    v_dim: int,
    causal: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """FP32 PyTorch reference for paged dense MLA attention."""
    bs, q_len, num_q_heads, qk_dim = q.shape
    page_size = paged_kv.size(1)
    num_kv_heads = paged_kv.size(2)
    head_group = num_q_heads // num_kv_heads
    scale = qk_dim**-0.5

    q_cpu = q.detach().cpu().float()
    kv_cpu = paged_kv.detach().cpu().float()
    table_cpu = page_table.detach().cpu().long()
    lens_cpu = kv_lens.detach().cpu().tolist()

    out_ref = torch.zeros((bs, q_len, num_q_heads, v_dim), dtype=torch.float32)
    lse_ref = torch.full((bs, num_q_heads, q_len), float("inf"), dtype=torch.float32)

    for idx, seq_len in enumerate(lens_cpu):
        if seq_len == 0:
            continue
        used_pages = (seq_len + page_size - 1) // page_size
        phys_pages = table_cpu[idx, :used_pages]
        kv_seq = kv_cpu[phys_pages].reshape(-1, num_kv_heads, qk_dim)[:seq_len]
        if head_group > 1:
            kv_seq = kv_seq.repeat_interleave(head_group, dim=1)

        scores = torch.einsum("qhd,khd->hqk", q_cpu[idx], kv_seq) * scale
        if causal and q_len > 1:
            row = torch.arange(q_len).unsqueeze(1)
            col = torch.arange(seq_len).unsqueeze(0)
            allowed = col <= (seq_len - q_len + row)
            scores = scores.masked_fill(~allowed.unsqueeze(0), float("-inf"))

        lse = torch.logsumexp(scores, dim=-1)
        probs = torch.softmax(scores, dim=-1)
        ctx = torch.einsum("hqk,khd->qhd", probs, kv_seq[..., :v_dim])

        empty_q = torch.isneginf(lse)
        if empty_q.any():
            ctx = ctx.masked_fill(empty_q.transpose(0, 1).unsqueeze(-1), 0.0)
            lse = lse.masked_fill(empty_q, float("inf"))

        out_ref[idx] = ctx
        lse_ref[idx] = lse

    return out_ref.to(dtype=q.dtype), lse_ref


@torch.inference_mode()
def _verify_dense_mla_case(
    case: DenseMlaCase,
    dtype: torch.dtype = torch.bfloat16,
) -> None:
    device = torch.device("xpu")
    kv_lens, q, cu_seqlens_q, max_kv_len, page_table, paged_kv = _make_paged_mla_inputs(
        case, dtype=dtype, device=device
    )

    rope_offset = 512 if case.qk_dim == 576 else 448
    q_rope = q[..., rope_offset:].reshape(
        -1, case.num_q_heads, case.qk_dim - rope_offset
    )
    q_nope = q[..., : case.v_dim].reshape(-1, case.num_q_heads, case.v_dim)
    k_rope_cache = paged_kv[..., rope_offset:]
    v_cache = paged_kv[..., : case.v_dim]

    out, lse = flash_attn_with_kvcache(
        q_rope,
        k_rope_cache,
        v_cache,
        cache_seqlens=kv_lens,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=case.q_len,
        max_seqlen_k=max_kv_len,
        num_splits=case.num_splits,
        qv=q_nope,
        page_table=page_table,
        causal=True,
        scheduler_metadata=None,
        return_softmax_lse=True,
    )

    out = out.reshape(case.batch_size, case.q_len, case.num_q_heads, case.v_dim)
    lse = lse.reshape(case.batch_size, case.q_len, case.num_q_heads).transpose(1, 2)

    out_ref, lse_ref = _dense_mla_reference(
        q, paged_kv, page_table, kv_lens, v_dim=case.v_dim, causal=case.causal
    )

    torch.testing.assert_close(out.cpu(), out_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(lse.cpu(), lse_ref, atol=1e-3, rtol=1e-3)


def test_flash_mla(case: DenseMlaCase | None = None) -> None:
    if not torch.xpu.is_available() or not _C.is_xe3p():
        pytest.skip("Dense MLA decode test requires an Xe3P (CRI) XPU device")
    cases = ACTIVE_SCOPE_PARAMS["cases"] if case is None else [case]
    for item in cases:
        _verify_dense_mla_case(item)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dtype",
        type=str,
        choices=["bf16", "fp16"],
        default="bf16",
        help="Input precision for standalone verification.",
    )
    args = parser.parse_args()
    run_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    for item in _build_ci_cases():
        _verify_dense_mla_case(item, dtype=run_dtype)
