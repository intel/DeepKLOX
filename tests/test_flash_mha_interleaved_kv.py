# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""XE3 paged MHA with K/V pages interleaved in one [num_pages, 2, page_size, heads, dim] cache."""

import pytest
import torch

from deepklox.flash_attn_interface import _flash_attn_forward

from .mha_test_utils import (
    is_xe3,
    mha_varlen_ref,
    pack_paged_kv,
    skip_if_page_size_unsupported,
)

DTYPE = torch.bfloat16
NUM_QUERY_HEADS, NUM_KV_HEADS, HEAD_SIZE = 8, 2, 128

pytestmark = pytest.mark.skipif(not is_xe3(), reason="XE3 MHA tests are XE3-only.")


def _interleaved_kv(k, v, lens, page_size):
    """Shuffled pages of K/V, with K and V of each page side by side as vLLM lays them out."""
    k_pages, v_pages, table = pack_paged_kv(k, v, lens, page_size)
    kv = torch.stack((k_pages, v_pages), dim=1)
    k_cache, v_cache = kv[:, 0], kv[:, 1]
    assert k_cache.stride(0) == 2 * k_pages.stride(0)
    return k_cache, v_cache, table


@pytest.mark.parametrize(
    "query_len,causal,varlen,num_splits",
    [
        (1, False, False, 1),
        (1, False, False, 2),
        (1, False, True, 1),
        (64, True, False, 1),
        (64, False, False, 1),
        (64, True, True, 1),
    ],
    ids=["decode", "decode_split", "decode_varlen", "prefill_causal", "prefill",
         "prefill_varlen_causal"],
)
@pytest.mark.parametrize("page_size", [64, 128])
@torch.inference_mode()
def test_flash_mha_interleaved_kv(query_len, causal, varlen, num_splits, page_size) -> None:
    torch.set_default_device("xpu")
    torch.manual_seed(0)

    batch, kv_len = 2, 320
    lens = [kv_len] * batch
    q = (torch.randn(batch * query_len, NUM_QUERY_HEADS, HEAD_SIZE) / 5).to(DTYPE)
    k = (torch.randn(batch * kv_len, NUM_KV_HEADS, HEAD_SIZE) / 5).to(DTYPE)
    v = (torch.randn_like(k) / 5).to(DTYPE)
    k_cache, v_cache, table = _interleaved_kv(k, v, lens, page_size)

    cu_q = list(range(0, (batch + 1) * query_len, query_len))
    cu_k = list(range(0, (batch + 1) * kv_len, kv_len))
    expected = mha_varlen_ref(q.cpu(), k.cpu(), v.cpu(), cu_q, cu_k, causal)

    if varlen:
        q_in = q
        extra = dict(
            cu_seqlens_q=torch.tensor(cu_q, dtype=torch.int32),
            cu_seqlens_k=torch.tensor(cu_k, dtype=torch.int32),
            max_seqlen_q=query_len,
        )
    else:
        q_in = q.view(batch, query_len, NUM_QUERY_HEADS, HEAD_SIZE)
        extra = {}

    with skip_if_page_size_unsupported():
        output, _, _, _ = _flash_attn_forward(
            q_in,
            k_cache,
            v_cache,
            page_table=table,
            max_seqlen_k=kv_len,
            causal=causal,
            softmax_scale=HEAD_SIZE**-0.5,
            num_splits=num_splits,
            **extra,
        )

    torch.testing.assert_close(
        output.reshape(-1, NUM_QUERY_HEADS, HEAD_SIZE).float().cpu(), expected,
        atol=2e-2, rtol=2e-2)
    torch.xpu.empty_cache()
