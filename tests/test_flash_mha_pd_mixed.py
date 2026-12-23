# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""XE3 paged MHA: prefill and decode requests mixed in one flash_attn_varlen_func batch."""

import pytest
import torch

from deepklox import flash_attn_varlen_func, flash_attn_with_kvcache

from .mha_test_utils import (
    QuantizedMha,
    is_xe3,
    mha_varlen_ref,
    pack_paged_kv,
    skip_if_page_size_unsupported,
)

pytestmark = pytest.mark.skipif(not is_xe3(), reason="XE3 MHA tests are XE3-only.")

# (query lengths, KV lengths) of one batch. A query length of 1 is a decode request; a prefill
# request's KV length counts its own tokens.
CASES = [
    ([1, 1, 1, 300], [17, 128, 1000, 300]),          # decode requests first
    ([513, 1, 1], [600, 1, 900]),                    # prefill request first
    ([1, 64, 1, 200, 1], [300, 64, 17, 456, 1000]),  # interleaved
    ([100, 33], [200, 33]),                          # prefill requests only
    ([300, 1, 1], [300, 8192, 4000]),                # prefill request first, long-KV decode splits
    # 16 requests with long KV take the flat FP8 decode launch, which skips the prefill request.
    ([300] + [1] * 15, [300] + [8192] * 15),         # prefill request first
    ([1] * 8 + [300] + [1] * 7, [8192] * 8 + [300] + [8192] * 7),  # prefill request in the middle
    # A short prefill request after many decode requests: the batch the head-packed scheduler matches.
    ([1] * 31 + [64], [1000] * 31 + [64]),
]


def cumulative(lens):
    return torch.tensor([0] + torch.tensor(lens).cumsum(0).tolist(), dtype=torch.int32)


def take(x, rows):
    """x[rows]; fp8 supports few ops, so its bytes are moved as uint8."""
    return x.view(torch.uint8)[rows].view(x.dtype) if x.dtype.itemsize == 1 else x[rows]


@pytest.mark.parametrize("kv_lens", ["seqused_k", "cu_seqlens_k"])
@pytest.mark.parametrize("kind", ["bf16", "fp8_e4m3"])
@pytest.mark.parametrize("case", CASES, ids=lambda c: "q" + "-".join(map(str, c[0])))
@torch.inference_mode()
def test_flash_mha_pd_mixed(kind, case, kv_lens) -> None:
    head_size, (num_query_heads, num_kv_heads), page_size = 128, (32, 4), 128
    lens_q, lens_k = case
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(0)
    cu_q, cu_k = cumulative(lens_q).tolist(), cumulative(lens_k).tolist()

    q = torch.randn(cu_q[-1], num_query_heads, head_size) / 5
    k = torch.randn(cu_k[-1], num_kv_heads, head_size) / 5
    v = torch.randn(cu_k[-1], num_kv_heads, head_size) / 5
    data = QuantizedMha(kind, q, k, v)
    k_cache, v_cache, table = pack_paged_kv(data.k, data.v, lens_k, page_size)
    seqlens_k = torch.tensor(lens_k, dtype=torch.int32)
    common = dict(max_seqlen_k=max(lens_k), softmax_scale=head_size**-0.5, **data.kwargs)

    out = torch.empty(cu_q[-1], num_query_heads, head_size, dtype=torch.bfloat16)
    kv_lens_args = (
        dict(cu_seqlens_k=None, seqused_k=seqlens_k) if kv_lens == "seqused_k"
        else dict(cu_seqlens_k=cumulative(lens_k).to("xpu")))
    with skip_if_page_size_unsupported():
        flash_attn_varlen_func(
            data.q, k_cache, v_cache, torch.tensor(cu_q, dtype=torch.int32),
            max_seqlen_q=max(lens_q), causal=True, out=out, block_table=table,
            **kv_lens_args, **common)

    expected = mha_varlen_ref(
        data.ref_q.float().cpu(), data.ref_k.float().cpu(), data.ref_v.float().cpu(),
        cu_q, cu_k, True, data.intermediate_dtype)
    tol = data.tolerance
    torch.testing.assert_close(out.float().cpu(), expected, atol=tol, rtol=tol)

    # Each kind of request must match a batch of its own on the decode / prefill path. The tile
    # configuration and decode split-KV partitions follow the launch's batch, so rows may round differently.
    for decode in (True, False):
        reqs = [b for b, n in enumerate(lens_q) if (n == 1) == decode]
        if not reqs:
            continue
        rows = torch.tensor([r for b in reqs for r in range(cu_q[b], cu_q[b + 1])])
        req_index = torch.tensor(reqs)
        sub_cu_q = cumulative([lens_q[b] for b in reqs]).to("xpu")
        sub_out = torch.empty(len(rows), num_query_heads, head_size, dtype=torch.bfloat16)
        if decode:
            flash_attn_with_kvcache(
                take(data.q, rows), k_cache, v_cache, out=sub_out,
                cache_seqlens=seqlens_k[req_index], page_table=table[req_index],
                cu_seqlens_q=sub_cu_q, max_seqlen_q=1, **common)
        else:
            flash_attn_varlen_func(
                take(data.q, rows), k_cache, v_cache, sub_cu_q,
                cumulative([lens_k[b] for b in reqs]).to("xpu"), max(lens_q),
                causal=True, out=sub_out, block_table=table[req_index], **common)
        torch.testing.assert_close(out[rows], sub_out, atol=tol, rtol=tol)
    torch.xpu.empty_cache()


@pytest.mark.parametrize("kv_lens", ["seqused_k", "cu_seqlens_k"])
@pytest.mark.parametrize("layout", ["group32", "strided_q"])
@torch.inference_mode()
def test_flash_mha_pd_mixed_decode_incompatible(layout, kv_lens) -> None:
    # The decode launch takes a GQA group of at most 16 and packed Q rows; other batches run on prefill.
    head_size, page_size = 128, 128
    lens_q, lens_k = [1, 64, 33], [100, 64, 200]
    num_query_heads, num_kv_heads = (32, 1) if layout == "group32" else (8, 2)
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(0)
    cu_q, cu_k = cumulative(lens_q).tolist(), cumulative(lens_k).tolist()
    q_heads = num_query_heads if layout == "group32" else 2 * num_query_heads
    q = (torch.randn(cu_q[-1], q_heads, head_size, dtype=torch.bfloat16) / 5)[:, :num_query_heads]
    k = torch.randn(cu_k[-1], num_kv_heads, head_size, dtype=torch.bfloat16) / 5
    v = torch.randn_like(k)
    k_cache, v_cache, table = pack_paged_kv(k, v, lens_k, page_size)
    out = torch.empty(cu_q[-1], num_query_heads, head_size, dtype=torch.bfloat16)
    kv_lens_args = (
        dict(cu_seqlens_k=None, seqused_k=torch.tensor(lens_k, dtype=torch.int32))
        if kv_lens == "seqused_k" else dict(cu_seqlens_k=cumulative(lens_k).to("xpu")))
    with skip_if_page_size_unsupported():
        flash_attn_varlen_func(
            q, k_cache, v_cache, torch.tensor(cu_q, dtype=torch.int32),
            max_seqlen_q=max(lens_q), max_seqlen_k=max(lens_k), softmax_scale=head_size**-0.5,
            causal=True, out=out, block_table=table, **kv_lens_args)
    expected = mha_varlen_ref(q.float().cpu(), k.float().cpu(), v.float().cpu(), cu_q, cu_k, True)
    torch.testing.assert_close(out.float().cpu(), expected, atol=2e-2, rtol=2e-2)
    torch.xpu.empty_cache()


@torch.inference_mode()
def test_flash_mha_pd_mixed_requires_kv_lengths() -> None:
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    lens_q, lens_k, page_size = [1, 64], [100, 64], 128
    q = torch.randn(sum(lens_q), 32, 128, dtype=torch.bfloat16)
    kv = torch.randn(sum(lens_k), 4, 128, dtype=torch.bfloat16)
    k_cache, v_cache, table = pack_paged_kv(kv, kv, lens_k, page_size)
    with pytest.raises(RuntimeError, match="requires cu_seqlens_k or seqused_k"):
        flash_attn_varlen_func(
            q, k_cache, v_cache, cumulative(lens_q).to("xpu"), None, max(lens_q), max(lens_k),
            causal=True, block_table=table)


@torch.inference_mode()
def test_flash_mha_pd_mixed_rejects_block_scales() -> None:
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    lens_q, lens_k, page_size = [1, 64], [100, 64], 128
    q = torch.randn(sum(lens_q), 32, 128, dtype=torch.bfloat16)
    kv = torch.randn(sum(lens_k), 4, 128, dtype=torch.bfloat16)
    k_cache, v_cache, table = pack_paged_kv(kv, kv, lens_k, page_size)
    block_scale = torch.zeros(sum(lens_q), 32, 4, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    with pytest.raises(RuntimeError, match="does not support MX block scales"):
        flash_attn_varlen_func(
            q, k_cache, v_cache, cumulative(lens_q).to("xpu"), cumulative(lens_k).to("xpu"),
            max(lens_q), max(lens_k), causal=True, block_table=table, q_descale=block_scale)
