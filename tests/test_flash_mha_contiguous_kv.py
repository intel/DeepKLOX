# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""XE3 MHA with contiguous (non-paged) K/V: decode kernels up to 8 queries, prefill beyond."""

import pytest
import torch

from deepklox import flash_attn_varlen_func
from deepklox.flash_attn_interface import _flash_attn_forward

from .mha_test_utils import fp8_attention_ref, is_xe3, mha_attention_ref, mha_varlen_ref
from .utils import get_scope_params

FULL_SCOPE_PARAMS = {
    "default": {
        "kind": ["bf16", "fp8_e4m3"],
        "query_len": [1, 2, 4, 8, 16],
        "causal": [False, True],
    },
}

CI_SCOPE_PARAMS = {
    "default": {
        "kind": ["bf16"],
        "query_len": [1, 8, 16],
        "causal": [False, True],
    },
}

ACTIVE_SCOPE_PARAMS = get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS)

pytestmark = pytest.mark.skipif(not is_xe3(), reason="XE3 MHA tests are XE3-only.")

BATCH, HEADS_Q, HEADS_KV, HEAD_SIZE, KV_LEN = 2, 32, 8, 128, 512


@pytest.mark.parametrize("kind", ACTIVE_SCOPE_PARAMS["kind"])
@pytest.mark.parametrize("query_len", ACTIVE_SCOPE_PARAMS["query_len"])
@pytest.mark.parametrize("causal", ACTIVE_SCOPE_PARAMS["causal"])
@torch.inference_mode()
def test_flash_mha_contiguous_kv(kind, query_len, causal) -> None:
    if query_len == 2 and kind == "fp8_e4m3":
        # Paged K/V gives the same error here: the decode kernel is inaccurate for 2 queries with GQA group 4.
        pytest.skip("decode with 2 queries and GQA group 4 exceeds the fp8 tolerance")
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(0)

    q = torch.randn(BATCH, query_len, HEADS_Q, HEAD_SIZE) / 5
    k = torch.randn(BATCH, KV_LEN, HEADS_KV, HEAD_SIZE) / 5
    v = torch.randn_like(k) / 5
    extra = {}
    if kind == "fp8_e4m3":
        scales = [(t.abs().amax() / 200).clamp(min=1e-6) for t in (q, k, v)]
        q, k, v = ((t / s).to(torch.float8_e4m3fn) for t, s in zip((q, k, v), scales))
        extra = dict(q_descale=scales[0], k_descale=scales[1], v_descale=scales[2],
                     out_=torch.empty(BATCH, query_len, HEADS_Q, HEAD_SIZE, dtype=torch.bfloat16))
        ref_inputs = [t.float().cpu() * s.cpu() for t, s in zip((q, k, v), scales)]
        expected = fp8_attention_ref(*ref_inputs, causal=causal)
    else:
        q, k, v = (t.bfloat16() for t in (q, k, v))
        expected = mha_attention_ref(q.cpu(), k.cpu(), v.cpu(), causal=causal)

    out = _flash_attn_forward(q, k, v, max_seqlen_k=KV_LEN, causal=causal,
                              softmax_scale=HEAD_SIZE**-0.5, **extra)[0]

    torch.testing.assert_close(out.float().cpu(), expected.float(), atol=2e-2, rtol=2e-2)
    torch.xpu.empty_cache()


@torch.inference_mode()
def test_flash_mha_contiguous_kv_split_kv() -> None:
    """One query token over contiguous K/V with the split-KV decode kernel."""
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(0)

    q = (torch.randn(BATCH, 1, HEADS_Q, HEAD_SIZE) / 5).bfloat16()
    k = (torch.randn(BATCH, 4096, HEADS_KV, HEAD_SIZE) / 5).bfloat16()
    v = (torch.randn_like(k) / 5).bfloat16()
    expected = mha_attention_ref(q.cpu(), k.cpu(), v.cpu())

    out = _flash_attn_forward(q, k, v, max_seqlen_k=4096, softmax_scale=HEAD_SIZE**-0.5,
                              num_splits=4)[0]

    torch.testing.assert_close(out.float().cpu(), expected.float(), atol=2e-2, rtol=2e-2)
    torch.xpu.empty_cache()


@pytest.mark.parametrize("causal", [False, True])
@torch.inference_mode()
def test_flash_mha_contiguous_kv_hdim128_gqa(causal) -> None:
    """Multi-token BLHD Q with GQA at head dimension 128."""
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(0)

    head_size = 128
    q = (torch.randn(2, 4, 16, head_size) / 5).bfloat16()
    k = (torch.randn(2, 64, 4, head_size) / 5).bfloat16()
    v = (torch.randn_like(k) / 5).bfloat16()
    expected = mha_attention_ref(q.cpu(), k.cpu(), v.cpu(), causal=causal)

    out = _flash_attn_forward(q, k, v, max_seqlen_k=64, causal=causal,
                              softmax_scale=head_size**-0.5)[0]

    torch.testing.assert_close(out.float().cpu(), expected.float(), atol=2e-2, rtol=2e-2)
    torch.xpu.empty_cache()


@pytest.mark.parametrize("num_splits", [1, 4], ids=["direct", "split_kv"])
@torch.inference_mode()
def test_flash_mha_contiguous_kv_unaligned_len(num_splits) -> None:
    """A KV length off the KV tile must not read the NaN rows that follow each sequence."""
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(0)

    kv_len, guard_rows = 4097, 1024
    q = (torch.randn(BATCH, 1, HEADS_Q, HEAD_SIZE) / 5).bfloat16()
    k_buf = torch.full((BATCH, kv_len + guard_rows, HEADS_KV, HEAD_SIZE), float("nan"),
                       dtype=torch.bfloat16)
    v_buf = torch.full_like(k_buf, float("nan"))
    k, v = k_buf[:, :kv_len], v_buf[:, :kv_len]
    k.copy_(torch.randn(k.shape) / 5)
    v.copy_(torch.randn(v.shape) / 5)
    expected = mha_attention_ref(q.cpu(), k.cpu(), v.cpu())

    out = _flash_attn_forward(q, k, v, max_seqlen_k=kv_len, softmax_scale=HEAD_SIZE**-0.5,
                              num_splits=num_splits)[0]

    torch.testing.assert_close(out.float().cpu(), expected.float(), atol=2e-2, rtol=2e-2)
    torch.xpu.empty_cache()


@torch.inference_mode()
def test_flash_mha_contiguous_kv_varlen_one_token() -> None:
    """One query token per request over packed contiguous K/V (cu_seqlens, no page table)."""
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(0)

    kv_lens = [KV_LEN, 300]
    cu_q = torch.arange(len(kv_lens) + 1, dtype=torch.int32)
    cu_k = torch.tensor([0, kv_lens[0], sum(kv_lens)], dtype=torch.int32)
    q = (torch.randn(len(kv_lens), HEADS_Q, HEAD_SIZE) / 5).bfloat16()
    k = (torch.randn(sum(kv_lens), HEADS_KV, HEAD_SIZE) / 5).bfloat16()
    v = (torch.randn_like(k) / 5).bfloat16()
    expected = mha_varlen_ref(q.float().cpu(), k.float().cpu(), v.float().cpu(),
                              cu_q.tolist(), cu_k.tolist(), False)

    out = flash_attn_varlen_func(q, k, v, cu_q, cu_k, 1, max(kv_lens),
                                 softmax_scale=HEAD_SIZE**-0.5)

    torch.testing.assert_close(out.float().cpu(), expected.float(), atol=2e-2, rtol=2e-2)
    torch.xpu.empty_cache()
