# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""XE3 fixed-length MHA prefill across batch, length, GQA and KV-layout shapes."""

import pytest
import torch

from deepklox.flash_attn_interface import _flash_attn_forward

from .mha_test_utils import (
    MIXED_CAUSAL_LARGE_Q_SHAPE,
    QuantizedMha,
    is_xe3,
    mha_attention_ref,
    pack_paged_kv,
    skip_if_head_dim_unsupported,
    skip_if_page_size_unsupported,
)
from .utils import get_scope_params, get_test_scope

FULL_SCOPE_PARAMS = {
    "default": {
        "kind": ["bf16", "fp8_e4m3", "fp8_e5m2", "fp16q_fp8kv", "bf16q_fp8kv", "fp4_e2m1"],
        "head_size": [64, 72, 128, 512],
        "causal": [False, True],
        # (batch, query_len, kv_len, num_query_heads, num_kv_heads)
        "shape": [
            (2, 17, 17, 8, 8),
            (3, 33, 200, 16, 2),
            (2, 100, 1000, 8, 1),
            (2, 256, 256, 8, 2),
            (1, 513, 777, 32, 4),
        ],
        "paged": [False, True],
    },
}

CI_SCOPE_PARAMS = {
    "default": {
        "kind": ["bf16", "fp8_e4m3"],
        "head_size": [128],
        "shape": [(3, 33, 200, 16, 2), (2, 256, 256, 8, 2)],
    },
}

ACTIVE_SCOPE_PARAMS = get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS)

pytestmark = pytest.mark.skipif(not is_xe3(), reason="XE3 MHA tests are XE3-only.")


def shape_id(shape):
    return "b{}_q{}_k{}_h{}x{}".format(*shape)


def _run_prefill_shape(kind, head_size, causal, shape, paged, page_size=128) -> None:
    skip_if_head_dim_unsupported(kind, head_size)
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(0)
    batch, query_len, kv_len, num_query_heads, num_kv_heads = shape

    q = torch.randn(batch, query_len, num_query_heads, head_size) / 5
    k = torch.randn(batch, kv_len, num_kv_heads, head_size) / 5
    v = torch.randn(batch, kv_len, num_kv_heads, head_size) / 5
    data = QuantizedMha(kind, q, k, v)
    out = torch.empty(batch, query_len, num_query_heads, head_size, dtype=torch.bfloat16)

    kv_args = {}
    if paged:
        k_in, v_in, table = pack_paged_kv(
            data.k.reshape(-1, num_kv_heads, data.k.shape[-1]),
            data.v.reshape(-1, num_kv_heads, data.v.shape[-1]),
            [kv_len] * batch, page_size=page_size)
        kv_args["page_table"] = table
    else:
        k_in, v_in = data.k, data.v

    expected = mha_attention_ref(
        data.ref_q.float().cpu(), data.ref_k.float().cpu(), data.ref_v.float().cpu(),
        causal=causal, intermediate_dtype=data.intermediate_dtype)

    with skip_if_page_size_unsupported():
        output, _, _, _ = _flash_attn_forward(
            data.q, k_in, v_in,
            out_=out,
            max_seqlen_q=query_len,
            max_seqlen_k=kv_len,
            causal=causal,
            softmax_scale=head_size**-0.5,
            **kv_args,
            **data.kwargs,
        )

    torch.testing.assert_close(output.float().cpu(), expected.float(),
                               atol=data.atol, rtol=data.rtol)
    torch.xpu.empty_cache()


@pytest.mark.parametrize("kind", ACTIVE_SCOPE_PARAMS["kind"])
@pytest.mark.parametrize("head_size", ACTIVE_SCOPE_PARAMS["head_size"])
@pytest.mark.parametrize("causal", ACTIVE_SCOPE_PARAMS["causal"])
@pytest.mark.parametrize("shape", ACTIVE_SCOPE_PARAMS["shape"], ids=shape_id)
@pytest.mark.parametrize("paged", ACTIVE_SCOPE_PARAMS["paged"], ids=["dense", "paged"])
@torch.inference_mode()
def test_flash_mha_prefill_shapes(kind, head_size, causal, shape, paged) -> None:
    _run_prefill_shape(kind, head_size, causal, shape, paged)


@pytest.mark.parametrize("kind", ["fp16q_fp8kv", "bf16q_fp8kv"])
@pytest.mark.parametrize("paged", [False, True], ids=["dense", "paged"])
@torch.inference_mode()
def test_flash_mha_prefill_mixed_causal_large_q(kind, paged) -> None:
    _run_prefill_shape(kind, 128, True, MIXED_CAUSAL_LARGE_Q_SHAPE, paged)


# (batch, query_len, kv_len, num_query_heads, num_kv_heads): the KV crosses a 1024-row page
# boundary into a partial last page (1 row, and 952 of 1024 rows) on shuffled pages.
PAGE_SIZE_1024_SHAPES = [(2, 33, 1025, 16, 2), (1, 100, 3000, 8, 1)]


@pytest.mark.skipif(get_test_scope() == "ci", reason="CI does not build page size 1024")
@pytest.mark.parametrize("kind", ACTIVE_SCOPE_PARAMS["kind"])
@pytest.mark.parametrize("head_size", ACTIVE_SCOPE_PARAMS["head_size"])
@pytest.mark.parametrize("causal", ACTIVE_SCOPE_PARAMS["causal"])
@pytest.mark.parametrize("shape", PAGE_SIZE_1024_SHAPES, ids=shape_id)
@torch.inference_mode()
def test_flash_mha_prefill_page_size_1024(kind, head_size, causal, shape) -> None:
    _run_prefill_shape(kind, head_size, causal, shape, paged=True, page_size=1024)
