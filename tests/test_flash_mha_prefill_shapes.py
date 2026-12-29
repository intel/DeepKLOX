# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""XE3 fixed-length MHA prefill across batch, length, GQA and KV-layout shapes."""

import pytest
import torch

from deepklox.flash_attn_interface import _flash_attn_forward

from .mha_test_utils import (
    MIXED_CAUSAL_LARGE_Q_SHAPE,
    QuantizedMha,
    d256_bf16_mono_case,
    is_xe3,
    mha_attention_ref,
    pack_paged_kv,
    skip_if_head_dim_not_built,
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


# (causal, Q tile rows) of the BF16 hdim256 monolithic kernels; causal 0 is the CuTe fallback.
D256_MONO_TILES = [(False, 64), (True, 0), (True, 64)]
if get_test_scope() != "ci":
    D256_MONO_TILES += [(False, 128), (False, 256), (False, 512), (True, 128), (True, 256)]


@pytest.mark.parametrize(
    "causal,tile_rows",
    D256_MONO_TILES,
    ids=[f"{'causal' if c else 'noncausal'}_q{t}" for c, t in D256_MONO_TILES],
)
@pytest.mark.parametrize("paged", [False, True], ids=["dense", "paged"])
@torch.inference_mode()
def test_flash_mha_prefill_d256_bf16_mono(causal, tile_rows, paged) -> None:
    q, kv, hq, hk = d256_bf16_mono_case(causal, tile_rows)
    with skip_if_head_dim_not_built(256):
        _run_prefill_shape("bf16", 256, causal, (1, q, kv, hq, hk), paged)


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


@pytest.mark.parametrize(
    "causal,paged,shape",
    [
        (False, False, (1, 1025, 1027, 32, 4)),
        (True, True, (1, 2049, 2049, 32, 4)),
    ],
    ids=["dense_noncausal_tail", "paged_causal_tail"],
)
@torch.inference_mode()
def test_flash_mha_prefill_d128_bf16_mono_reference(causal, paged, shape) -> None:
    _run_prefill_shape("bf16", 128, causal, shape, paged)


@torch.inference_mode()
def test_flash_mha_prefill_bf16_mono_numerical_guards() -> None:
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    # 1) Extreme negative finite logits below -1e30f: causal row 0 must return 1.0 (not 0.0).
    queries, keys, heads, head_dim = 4096, 4096, 16, 128
    q = torch.full((1, queries, heads, head_dim), -(2.0**50), dtype=torch.bfloat16)
    k = torch.full((1, keys, 1, head_dim), 2.0**50, dtype=torch.bfloat16)
    v = torch.ones((1, keys, 1, head_dim), dtype=torch.bfloat16)
    out, _, _, _ = _flash_attn_forward(
        q, k, v, max_seqlen_q=queries, max_seqlen_k=keys,
        softmax_scale=head_dim**-0.5, causal=True,
    )
    torch.testing.assert_close(
        out[0, 0].float().cpu(),
        torch.ones(heads, head_dim, dtype=torch.float32, device="cpu"),
        atol=1e-2, rtol=0.0,
    )

    # 2) Output accumulator overflow in Loop 1 while denominator passes 1e20f guard:
    #    must detect non-finite O and restart in Loop 2, returning finite 2^80.
    v_val = 2.0**80
    q2 = torch.ones((1, queries, heads, head_dim), dtype=torch.bfloat16)
    k2 = torch.full((1, keys, 1, head_dim), 5.0, dtype=torch.bfloat16)
    k2[:, :32, :, :] = 0.0
    v2 = torch.full((1, keys, 1, head_dim), v_val, dtype=torch.bfloat16)
    out2, _, _, _ = _flash_attn_forward(
        q2, k2, v2, max_seqlen_q=queries, max_seqlen_k=keys,
        softmax_scale=head_dim**-0.5, causal=False,
    )
    out2_cpu = out2.float().cpu()
    assert torch.isfinite(out2_cpu).all()
    torch.testing.assert_close(out2_cpu / v_val, torch.ones_like(out2_cpu), atol=2e-2, rtol=0.0)
    torch.xpu.empty_cache()
