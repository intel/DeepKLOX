# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Fixed-length paged MHA prefill tests for the SYCL-TLA backend."""

import pytest
import torch

from deepklox.flash_attn_interface import _flash_attn_forward

from .mha_test_utils import fp8_attention_ref, mha_attention_ref

@torch.inference_mode()
def test_flash_mha_prefill_two_seqs_fix_len() -> None:
    """Fixed-length BF16 prefill with distinct page-table rows."""
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(42)

    dtype = torch.bfloat16
    block_size, query_len, kv_len = 64, 16, 128
    num_query_heads, num_kv_heads, head_size = 4, 2, 128
    pages_per_seq = kv_len // block_size

    k_cache = (torch.randn(
        4 * pages_per_seq, block_size, num_kv_heads, head_size) / 5).to(dtype)
    v_cache = (torch.randn_like(k_cache) / 5).to(dtype)
    q = (torch.randn(2, query_len, num_query_heads, head_size) / 5).to(dtype)
    block_table = torch.arange(
        2 * pages_per_seq, dtype=torch.int32).view(2, pages_per_seq)

    expected = torch.cat([
        mha_attention_ref(
            q[b:b + 1].cpu(),
            k_cache[block_table[b]].reshape(
                -1, num_kv_heads, head_size).cpu().unsqueeze(0),
            v_cache[block_table[b]].reshape(
                -1, num_kv_heads, head_size).cpu().unsqueeze(0),
            causal=True,
        ).to(dtype)
        for b in range(2)
    ])

    output, _, _, _ = _flash_attn_forward(
        q,
        k_cache,
        v_cache,
        max_seqlen_q=query_len,
        max_seqlen_k=kv_len,
        page_table=block_table,
        causal=True,
        softmax_scale=head_size**-0.5,
    )

    torch.testing.assert_close(
        output.cpu(), expected, atol=2e-2, rtol=2e-2)
    torch.xpu.empty_cache()


@torch.inference_mode()
def test_flash_mha_prefill_two_seqs_fix_len_fp8() -> None:
    """Fixed-length E4M3 prefill with BF16 output."""
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(42)

    fp8_dtype, output_dtype = torch.float8_e4m3fn, torch.bfloat16
    block_size, query_len, kv_len = 64, 16, 128
    num_query_heads, num_kv_heads, head_size = 4, 2, 128
    pages_per_seq = kv_len // block_size

    q_source = torch.randn(
        2, query_len, num_query_heads, head_size, dtype=torch.float16) / 5
    k_source = torch.randn(
        4 * pages_per_seq, block_size, num_kv_heads, head_size,
        dtype=torch.float16) / 5
    v_source = torch.randn_like(k_source) / 5
    q_scale = (q_source.float().abs().amax() / 200).clamp(min=1e-6)
    k_scale = (k_source.float().abs().amax() / 200).clamp(min=1e-6)
    v_scale = (v_source.float().abs().amax() / 200).clamp(min=1e-6)
    q = (q_source / q_scale).to(fp8_dtype)
    k_cache = (k_source / k_scale).to(fp8_dtype)
    v_cache = (v_source / v_scale).to(fp8_dtype)
    out = torch.empty(
        2, query_len, num_query_heads, head_size, dtype=output_dtype)
    block_table = torch.arange(
        2 * pages_per_seq, dtype=torch.int32).view(2, pages_per_seq)

    expected = torch.cat([
        fp8_attention_ref(
            q[b:b + 1].cpu().float() * q_scale.cpu(),
            (k_cache[block_table[b]].reshape(
                -1, num_kv_heads, head_size).cpu().float() * k_scale.cpu()
            ).unsqueeze(0),
            (v_cache[block_table[b]].reshape(
                -1, num_kv_heads, head_size).cpu().float() * v_scale.cpu()
            ).unsqueeze(0),
            intermediate_dtype=fp8_dtype,
        ).to(output_dtype)
        for b in range(2)
    ])

    output, _, _, _ = _flash_attn_forward(
        q,
        k_cache,
        v_cache,
        out_=out,
        max_seqlen_q=query_len,
        max_seqlen_k=kv_len,
        page_table=block_table,
        q_descale=q_scale,
        k_descale=k_scale,
        v_descale=v_scale,
        causal=False,
        softmax_scale=head_size**-0.5,
    )

    torch.testing.assert_close(
        output.float().cpu(), expected.float().cpu(), atol=1.5e-1, rtol=1.5e-1)
    torch.xpu.empty_cache()

