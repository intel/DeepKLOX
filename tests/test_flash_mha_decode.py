# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Non-FP8 XE3 paged MHA decode tests."""

import pytest
import torch

from deepklox.flash_attn_interface import _flash_attn_forward

from .mha_test_utils import (
    MHA_DECODE_CI_SCOPE_PARAMS,
    MHA_DECODE_FULL_SCOPE_PARAMS,
    NUM_SPLITS_IDS,
    mha_attention_ref,
    skip_if_page_size_unsupported,
    skip_if_xe3_mha_unsupported,
)
from .utils import get_scope_params

ACTIVE_SCOPE_PARAMS = get_scope_params(
    MHA_DECODE_FULL_SCOPE_PARAMS,
    MHA_DECODE_CI_SCOPE_PARAMS,
)


def _run_mha_decode(
    dtype: torch.dtype,
    block_size: int,
    num_splits: int,
    kv_len: int = 64,
    num_query_heads: int = 4,
    num_kv_heads: int = 2,
    head_size: int = 128,
) -> None:
    skip_if_xe3_mha_unsupported(out_dtype=dtype)
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(42)

    query_len = 1
    num_pages = (kv_len + block_size - 1) // block_size
    q = (torch.randn(query_len, num_query_heads, head_size) / 5).to(dtype)
    k_cache = (torch.randn(
        num_pages, block_size, num_kv_heads, head_size) / 5).to(dtype)
    v_cache = (torch.randn_like(k_cache) / 5).to(dtype)
    block_table = torch.arange(num_pages, dtype=torch.int32).view(1, -1)

    k = k_cache[block_table[0]].reshape(
        -1, num_kv_heads, head_size)[:kv_len].cpu()
    v = v_cache[block_table[0]].reshape(
        -1, num_kv_heads, head_size)[:kv_len].cpu()
    expected = mha_attention_ref(
        q.cpu().unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0))[0].to(dtype)

    output, _, _, _ = _flash_attn_forward(
        q.unsqueeze(0),
        k_cache,
        v_cache,
        page_table=block_table,
        max_seqlen_q=query_len,
        max_seqlen_k=kv_len,
        softmax_scale=head_size**-0.5,
        num_splits=num_splits,
    )

    torch.testing.assert_close(
        output[0].cpu(), expected, atol=2e-2, rtol=2e-2)
    torch.xpu.empty_cache()


@pytest.mark.parametrize("dtype", ACTIVE_SCOPE_PARAMS["dtype"],
                         ids=lambda x: str(x).split(".")[-1])
@pytest.mark.parametrize("head_size", ACTIVE_SCOPE_PARAMS["head_size"])
@pytest.mark.parametrize(
    "num_splits",
    ACTIVE_SCOPE_PARAMS["num_splits"],
    ids=NUM_SPLITS_IDS[: len(ACTIVE_SCOPE_PARAMS["num_splits"])],
)
@pytest.mark.parametrize("block_size", ACTIVE_SCOPE_PARAMS["block_size"])
@torch.inference_mode()
def test_flash_mha_decode(
    dtype: torch.dtype,
    head_size: int,
    num_splits: int,
    block_size: int,
) -> None:
    with skip_if_page_size_unsupported():
        _run_mha_decode(
            dtype=dtype,
            head_size=head_size,
            num_splits=num_splits,
            block_size=block_size,
        )
