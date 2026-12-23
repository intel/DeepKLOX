# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""XE3 variable-length paged MHA decode: one query token per request, per-request KV lengths."""

import pytest
import torch

from deepklox import flash_attn_varlen_func, flash_attn_with_kvcache
from deepklox.flash_attn_interface import _flash_attn_forward

from .mha_test_utils import (
    QuantizedMha,
    is_xe3,
    mha_varlen_ref,
    pack_paged_kv,
    pack_paged_kv_hnd,
    skip_if_head_dim_unsupported,
    skip_if_page_size_unsupported,
)
from .utils import get_scope_params

FULL_SCOPE_PARAMS = {
    "default": {
        "kind": ["bf16", "fp8_e4m3", "fp8_e5m2", "fp16q_fp8kv", "fp4_e2m1"],
        "head_size": [64, 72, 128],
        # (num_query_heads, num_kv_heads): GQA groups 1, 8 and 16
        "heads": [(8, 8), (16, 2), (16, 1)],
        # KV length of every request; short, tile-unaligned and long requests in one batch
        "kv_lens": [[1, 17, 300], [128, 1000, 64, 5000, 3], [16384]],
        "page_size": [64, 256],
        # Paged KV cache: one head-major pool, or NHD [pages, page_size, heads, dim] pages
        "kv_layout": ["hnd", "nhd"],
    },
}

CI_SCOPE_PARAMS = {
    "default": {
        "kind": ["bf16", "fp8_e4m3"],
        "head_size": [128],
        "heads": [(16, 2)],
        "kv_lens": [[128, 1000, 64, 5000, 3]],
        "page_size": [256],
        "kv_layout": ["hnd", "nhd"],
    },
}

ACTIVE_SCOPE_PARAMS = get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS)

pytestmark = pytest.mark.skipif(not is_xe3(), reason="XE3 MHA tests are XE3-only.")


def cumulative(lens):
    return torch.tensor([0] + torch.tensor(lens).cumsum(0).tolist(), dtype=torch.int32)


def _make_inputs(kind, head_size, heads, kv_lens):
    num_query_heads, num_kv_heads = heads
    batch = len(kv_lens)
    q = torch.randn(batch, num_query_heads, head_size) / 5
    k = torch.randn(sum(kv_lens), num_kv_heads, head_size) / 5
    v = torch.randn(sum(kv_lens), num_kv_heads, head_size) / 5
    return QuantizedMha(kind, q, k, v)


@pytest.mark.parametrize("kind", ACTIVE_SCOPE_PARAMS["kind"])
@pytest.mark.parametrize("head_size", ACTIVE_SCOPE_PARAMS["head_size"])
@pytest.mark.parametrize("heads", ACTIVE_SCOPE_PARAMS["heads"], ids=lambda h: f"h{h[0]}x{h[1]}")
@pytest.mark.parametrize("kv_lens", ACTIVE_SCOPE_PARAMS["kv_lens"],
                         ids=lambda lens: "k" + "-".join(map(str, lens)))
@pytest.mark.parametrize("page_size", ACTIVE_SCOPE_PARAMS["page_size"])
@pytest.mark.parametrize("kv_layout", ACTIVE_SCOPE_PARAMS["kv_layout"])
@torch.inference_mode()
def test_flash_mha_decode_varlen(kind, head_size, heads, kv_lens, page_size, kv_layout) -> None:
    run_decode_varlen(kind, head_size, heads, kv_lens, page_size, kv_layout)


# Full-FP8 hdim128 decode with 4 KV heads, GQA groups 4, 8 and 16, batch >= 16 and KV >= 512 on NHD
# pages: the shapes of the flattened-SLM BLHD decode kernel. Group 2 and batch 8 keep the regular kernel.
FLAT_DECODE_HEADS = [(16, 4), (32, 4), (64, 4), (8, 4)]
FLAT_DECODE_KV_LENS = [[512 + 61 * i for i in range(16)], [2048] * 16, [700 + 37 * i for i in range(8)]]


@pytest.mark.parametrize("heads", FLAT_DECODE_HEADS, ids=lambda h: f"h{h[0]}x{h[1]}")
@pytest.mark.parametrize("kv_lens", FLAT_DECODE_KV_LENS, ids=lambda lens: f"b{len(lens)}k{max(lens)}")
@pytest.mark.parametrize("page_size", [64, 256])
@pytest.mark.parametrize("use_seqused_k", [False, True], ids=["cu_seqlens_k", "seqused_k"])
@torch.inference_mode()
def test_flash_mha_decode_varlen_blhd_flat_fp8(heads, kv_lens, page_size, use_seqused_k) -> None:
    run_decode_varlen("fp8_e4m3", 128, heads, kv_lens, page_size, "nhd", use_seqused_k)


def run_decode_varlen(kind, head_size, heads, kv_lens, page_size, kv_layout,
                      use_seqused_k=False) -> None:
    skip_if_head_dim_unsupported(kind, head_size, varlen=True)
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(0)
    batch = len(kv_lens)
    data = _make_inputs(kind, head_size, heads, kv_lens)
    pack = pack_paged_kv_hnd if kv_layout == "hnd" else pack_paged_kv
    k_cache, v_cache, table = pack(data.k, data.v, kv_lens, page_size)
    cu_q = cumulative([1] * batch)
    cu_k = cumulative(kv_lens)
    out = torch.empty(batch, heads[0], head_size, dtype=torch.bfloat16)

    expected = mha_varlen_ref(
        data.ref_q.float().cpu(), data.ref_k.float().cpu(), data.ref_v.float().cpu(),
        cu_q.tolist(), cu_k.tolist(), False, data.intermediate_dtype)

    with skip_if_page_size_unsupported():
        if use_seqused_k:
            flash_attn_with_kvcache(
                data.q, k_cache, v_cache, out=out, cache_seqlens=torch.tensor(kv_lens, dtype=torch.int32),
                page_table=table, cu_seqlens_q=cu_q.to("xpu"), max_seqlen_q=1, max_seqlen_k=max(kv_lens),
                softmax_scale=head_size**-0.5, **data.kwargs)
        else:
            flash_attn_varlen_func(
                data.q, k_cache, v_cache, cu_q.to("xpu"), cu_k.to("xpu"), 1, max(kv_lens),
                softmax_scale=head_size**-0.5, out=out, block_table=table, **data.kwargs)

    tol = data.tolerance
    torch.testing.assert_close(out.float().cpu(), expected, atol=tol, rtol=tol)
    torch.xpu.empty_cache()


# flash_attn_with_kvcache passes cache_seqlens as seqused_k, with a [tokens, heads, dim] Q plus
# cu_seqlens_q (SGLang) or a [batch, 1, heads, dim] Q.
@pytest.mark.parametrize("kind", ACTIVE_SCOPE_PARAMS["kind"])
@pytest.mark.parametrize("kv_layout", ACTIVE_SCOPE_PARAMS["kv_layout"])
@pytest.mark.parametrize("q_rank", [3, 4])
@torch.inference_mode()
def test_flash_mha_decode_seqused_k(kind, kv_layout, q_rank) -> None:
    head_size, heads, kv_lens, page_size = 128, (32, 8), [512, 300, 1, 1000], 128
    skip_if_head_dim_unsupported(kind, head_size, varlen=True)
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(0)
    batch = len(kv_lens)
    data = _make_inputs(kind, head_size, heads, kv_lens)
    pack = pack_paged_kv_hnd if kv_layout == "hnd" else pack_paged_kv
    k_cache, v_cache, table = pack(data.k, data.v, kv_lens, page_size)
    cu_q = cumulative([1] * batch)
    expected = mha_varlen_ref(
        data.ref_q.float().cpu(), data.ref_k.float().cpu(), data.ref_v.float().cpu(),
        cu_q.tolist(), cumulative(kv_lens).tolist(), False, data.intermediate_dtype)

    q, varlen_q = data.q, {"cu_seqlens_q": cu_q.to("xpu"), "max_seqlen_q": 1}
    if q_rank == 4:
        q, varlen_q = q.unsqueeze(1), {}
    out = torch.empty(*q.shape[:-1], head_size, dtype=torch.bfloat16)
    with skip_if_page_size_unsupported():
        _flash_attn_forward(
            q, k_cache, v_cache, out_=out, seqused_k=torch.tensor(kv_lens, dtype=torch.int32),
            max_seqlen_k=max(kv_lens), page_table=table, softmax_scale=head_size**-0.5,
            **varlen_q, **data.kwargs)

    tol = data.tolerance
    torch.testing.assert_close(out.float().cpu().view(expected.shape), expected, atol=tol, rtol=tol)
    torch.xpu.empty_cache()


@pytest.mark.parametrize("bad_seqused_k", [
    lambda: torch.tensor([512, 300], dtype=torch.int64),
    lambda: torch.tensor([512, 300, 100], dtype=torch.int32),
], ids=["int64", "wrong_batch"])
@torch.inference_mode()
def test_flash_mha_decode_seqused_k_rejected(bad_seqused_k) -> None:
    head_size, heads, kv_lens, page_size = 128, (32, 8), [512, 300], 128
    skip_if_head_dim_unsupported("bf16", head_size, varlen=True)
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    data = _make_inputs("bf16", head_size, heads, kv_lens)
    k_cache, v_cache, table = pack_paged_kv(data.k, data.v, kv_lens, page_size)
    out = torch.empty(len(kv_lens), heads[0], head_size, dtype=torch.bfloat16)
    with skip_if_page_size_unsupported(), pytest.raises(RuntimeError, match="seqused_k must be int32"):
        flash_attn_with_kvcache(
            data.q, k_cache, v_cache, out=out, cache_seqlens=bad_seqused_k(), page_table=table,
            cu_seqlens_q=cumulative([1, 1]).to("xpu"), max_seqlen_q=1, max_seqlen_k=max(kv_lens),
            softmax_scale=head_size**-0.5, **data.kwargs)
