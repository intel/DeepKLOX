# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""XE3 variable-length MHA prefill: packed NHD (dense and paged) and HND layouts."""

import pytest
import torch

from deepklox import flash_attn_varlen_func

from .mha_test_utils import (
    D256_VARLEN_GQA_CASE,
    MIXED_CAUSAL_LARGE_Q_VARLEN_CASE,
    QuantizedMha,
    d256_bf16_mono_case,
    h128_mono_varlen_case,
    hnd_copy,
    is_xe3,
    mha_varlen_ref,
    pack_paged_kv,
    skip_if_head_dim_not_built,
    skip_if_head_dim_unsupported,
    skip_if_page_size_not_built,
    skip_if_page_size_unsupported,
)
from .utils import get_scope_params

FULL_SCOPE_PARAMS = {
    "default": {
        "kind": ["bf16", "fp8_e4m3", "fp8_e5m2", "fp16q_fp8kv", "fp4_e2m1"],
        "head_size": [64, 72, 128],
        "causal": [False, True],
        # ((num_query_heads, num_kv_heads), (query lengths, kv lengths)) of one batch
        "case": [
            ((8, 8), ([17, 128, 300], [17, 128, 300])),
            ((16, 2), ([1, 513, 64], [1, 513, 64])),
            ((32, 4), ([33, 100, 7], [200, 1000, 90])),
            ((16, 1), ([256], [2048])),
        ],
        "kv_layout": ["dense", "paged"],
        # (heads, (query length, kv length)) of the single HND sequence
        "hnd_case": [((8, 8), (17, 17)), ((16, 2), (128, 512))],
    },
}

CI_SCOPE_PARAMS = {
    "default": {
        "kind": ["bf16", "fp8_e4m3"],
        "head_size": [128],
        "case": [((32, 4), ([33, 100, 7], [200, 1000, 90]))],
        "hnd_case": [((16, 2), (128, 512))],
    },
}

ACTIVE_SCOPE_PARAMS = get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS)

pytestmark = pytest.mark.skipif(not is_xe3(), reason="XE3 MHA tests are XE3-only.")


def case_id(case):
    (hq, hk), (lens_q, lens_k) = case
    if isinstance(lens_q, int):
        return f"h{hq}x{hk}_q{lens_q}_k{lens_k}"
    return "h{}x{}_q{}_k{}".format(
        hq, hk, "-".join(map(str, lens_q)), "-".join(map(str, lens_k)))


def cumulative(lens):
    return torch.tensor([0] + torch.tensor(lens).cumsum(0).tolist(), dtype=torch.int32)


@pytest.mark.parametrize("kind", ACTIVE_SCOPE_PARAMS["kind"])
@pytest.mark.parametrize("head_size", ACTIVE_SCOPE_PARAMS["head_size"])
@pytest.mark.parametrize("causal", ACTIVE_SCOPE_PARAMS["causal"])
@pytest.mark.parametrize("case", ACTIVE_SCOPE_PARAMS["case"], ids=case_id)
@pytest.mark.parametrize("kv_layout", ACTIVE_SCOPE_PARAMS["kv_layout"])
@torch.inference_mode()
def test_flash_mha_prefill_varlen_nhd(kind, head_size, causal, case, kv_layout) -> None:
    skip_if_head_dim_unsupported(kind, head_size, varlen=True)
    with skip_if_page_size_unsupported():
        _check_varlen_nhd(
            kind,
            head_size,
            causal,
            case,
            page_size=128 if kv_layout == "paged" else None,
        )


def _check_varlen_nhd(kind, head_size, causal, case, page_size):
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(0)
    (num_query_heads, num_kv_heads), (lens_q, lens_k) = case
    cu_q, cu_k = cumulative(lens_q), cumulative(lens_k)

    q = torch.randn(int(cu_q[-1]), num_query_heads, head_size) / 5
    k = torch.randn(int(cu_k[-1]), num_kv_heads, head_size) / 5
    v = torch.randn(int(cu_k[-1]), num_kv_heads, head_size) / 5
    data = QuantizedMha(kind, q, k, v)
    out = torch.empty(int(cu_q[-1]), num_query_heads, head_size, dtype=torch.bfloat16)

    kv_args = {}
    k_in, v_in = data.k, data.v
    if page_size is not None:
        k_in, v_in, kv_args["block_table"] = pack_paged_kv(
            data.k, data.v, lens_k, page_size=page_size
        )

    expected = mha_varlen_ref(
        data.ref_q.float().cpu(), data.ref_k.float().cpu(), data.ref_v.float().cpu(),
        cu_q.tolist(), cu_k.tolist(), causal, data.intermediate_dtype)

    flash_attn_varlen_func(
        data.q,
        k_in,
        v_in,
        cu_q.to("xpu"),
        cu_k.to("xpu"),
        max(lens_q),
        max(lens_k),
        softmax_scale=head_size**-0.5,
        causal=causal,
        out=out,
        **kv_args,
        **data.kwargs,
    )

    tol = data.tolerance
    torch.testing.assert_close(out.float().cpu(), expected, atol=tol, rtol=tol)
    torch.xpu.empty_cache()


@torch.inference_mode()
def test_flash_mha_prefill_varlen_fp16q_fp8kv_dequant_prefix():
    # max query length > 1024 selects the KV dequant pre-pass; ragged K lengths exercise its prefix.
    skip_if_head_dim_unsupported("fp16q_fp8kv", 128, varlen=True)
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(0)
    num_query_heads, num_kv_heads, head_size = 8, 2, 128
    lens_q = [1100, 64, 1030]
    lens_k = [1129, 193, 1065]
    cu_q, cu_k = cumulative(lens_q), cumulative(lens_k)

    q = torch.randn(int(cu_q[-1]), num_query_heads, head_size) / 5
    k = torch.randn(int(cu_k[-1]), num_kv_heads, head_size) / 5
    v = torch.randn(int(cu_k[-1]), num_kv_heads, head_size) / 5
    data = QuantizedMha("fp16q_fp8kv", q, k, v)
    out = torch.empty(int(cu_q[-1]), num_query_heads, head_size, dtype=torch.bfloat16)
    expected = mha_varlen_ref(
        data.ref_q.float().cpu(), data.ref_k.float().cpu(), data.ref_v.float().cpu(),
        cu_q.tolist(), cu_k.tolist(), False, data.intermediate_dtype)

    flash_attn_varlen_func(
        data.q,
        data.k,
        data.v,
        cu_q.to("xpu"),
        cu_k.to("xpu"),
        max(lens_q),
        max(lens_k),
        softmax_scale=head_size**-0.5,
        out=out,
        **data.kwargs,
    )

    torch.testing.assert_close(out.float().cpu(), expected, atol=data.atol, rtol=data.rtol)
    torch.xpu.empty_cache()


@pytest.mark.parametrize("kv_layout", ["dense", "paged"])
@torch.inference_mode()
def test_flash_mha_prefill_varlen_fp16q_fp8kv_causal_large_q(kv_layout):
    skip_if_head_dim_unsupported("fp16q_fp8kv", 128, varlen=True)
    with skip_if_page_size_unsupported():
        _check_varlen_nhd(
            "fp16q_fp8kv",
            128,
            True,
            MIXED_CAUSAL_LARGE_Q_VARLEN_CASE,
            page_size=128 if kv_layout == "paged" else None,
        )


@torch.inference_mode()
def test_flash_mha_prefill_varlen_rejects_block_scales():
    skip_if_head_dim_unsupported("fp8_e4m3", 128, varlen=True)
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    num_query_heads, num_kv_heads, head_size = 2, 2, 128
    groups = head_size // 32
    lens_q = [128, 128]
    lens_k = [129, 193]
    cu_q, cu_k = cumulative(lens_q), cumulative(lens_k)
    total_q, total_k = int(cu_q[-1]), int(cu_k[-1])
    q = torch.randn(total_q, num_query_heads, head_size).to(torch.float8_e4m3fn)
    k = torch.randn(total_k, num_kv_heads, head_size).to(torch.float8_e4m3fn)
    v = torch.randn(total_k, num_kv_heads, head_size).to(torch.float8_e4m3fn)

    def e8m0(*shape):
        return torch.full(shape, 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)

    # Compact scales: the varlen kernels would read them page-padded, past their end.
    out = torch.empty(total_q, num_query_heads, head_size, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="does not support block scales with varlen"):
        flash_attn_varlen_func(
            q, k, v,
            cu_q.to("xpu"), cu_k.to("xpu"),
            max(lens_q), max(lens_k),
            softmax_scale=head_size**-0.5,
            out=out,
            q_descale=e8m0(num_query_heads, groups, total_q),
            k_descale=e8m0(num_kv_heads, groups, total_k),
            v_descale=e8m0(num_kv_heads, (total_k + 31) // 32, head_size),
        )
    torch.xpu.empty_cache()


@pytest.mark.parametrize("kind", ["bf16", "fp8_e4m3", "fp8_e5m2"])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("page_size", [None, 256], ids=["dense", "paged"])
@torch.inference_mode()
def test_flash_mha_prefill_varlen_d256_gqa(kind, causal, page_size):
    with skip_if_page_size_not_built(page_size):
        _check_varlen_nhd(kind, 256, causal, D256_VARLEN_GQA_CASE, page_size)


@torch.inference_mode()
def test_flash_mha_prefill_varlen_d256_small_pages():
    with (
        skip_if_page_size_unsupported(),
        skip_if_page_size_not_built(32),
    ):
        _check_varlen_nhd("bf16", 256, False, D256_VARLEN_GQA_CASE, page_size=32)


# Single-sequence varlen prefill that the monolithic kernels take (lengths read from cu_seqlens).
@pytest.mark.parametrize("kind", ["bf16", "fp8_e4m3"])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("kv_layout", ["dense", "paged"])
@torch.inference_mode()
def test_flash_mha_prefill_varlen_batch1_mono(kind, causal, kv_layout):
    q, kv, hq, hk = h128_mono_varlen_case(causal)
    _check_varlen_nhd(kind, 128, causal, ((hq, hk), ([q], [kv])),
                      page_size=128 if kv_layout == "paged" else None)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("kv_layout", ["dense", "paged"])
@torch.inference_mode()
def test_flash_mha_prefill_varlen_d256_batch1_mono(causal, kv_layout):
    q, kv, hq, hk = d256_bf16_mono_case(causal, 64)
    with skip_if_head_dim_not_built(256):
        _check_varlen_nhd("bf16", 256, causal, ((hq, hk), ([q], [kv])),
                          page_size=128 if kv_layout == "paged" else None)


@torch.inference_mode()
def test_flash_mha_prefill_varlen_batch1_seqused_kv_respects_used_prefix():
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(0)
    q_len, full_k, hq, hk = h128_mono_varlen_case(False)
    head_size, used_k = 128, 256
    q = torch.randn(q_len, hq, head_size, dtype=torch.bfloat16) / 5
    k = torch.randn(full_k, hk, head_size, dtype=torch.bfloat16) / 5
    v = torch.randn(full_k, hk, head_size, dtype=torch.bfloat16) / 5
    v[used_k:] = 1
    k_paged, v_paged, table = pack_paged_kv(k, v, [full_k], page_size=128)
    cu_q = torch.tensor([0, q_len], dtype=torch.int32, device="xpu")
    cu_k = torch.tensor([0, full_k], dtype=torch.int32, device="xpu")
    seqused_k = torch.tensor([used_k], dtype=torch.int32, device="xpu")
    out = torch.empty(q_len, hq, head_size, dtype=torch.bfloat16)

    expected = mha_varlen_ref(
        q.float().cpu(), k[:used_k].float().cpu(), v[:used_k].float().cpu(),
        [0, q_len], [0, used_k], False, torch.bfloat16)

    flash_attn_varlen_func(
        q, k_paged, v_paged,
        cu_q, cu_k,
        q_len, full_k,
        softmax_scale=head_size**-0.5,
        causal=False,
        block_table=table,
        seqused_k=seqused_k,
        out=out,
    )
    torch.testing.assert_close(out.float().cpu(), expected, atol=2e-2, rtol=2e-2)
    torch.xpu.empty_cache()


@pytest.mark.parametrize("kind", ACTIVE_SCOPE_PARAMS["kind"])
@pytest.mark.parametrize("head_size", ACTIVE_SCOPE_PARAMS["head_size"])
@pytest.mark.parametrize("causal", ACTIVE_SCOPE_PARAMS["causal"])
@pytest.mark.parametrize("case", ACTIVE_SCOPE_PARAMS["hnd_case"], ids=case_id)
@torch.inference_mode()
def test_flash_mha_prefill_varlen_hnd(kind, head_size, causal, case) -> None:
    # One sequence is the only HND batch fixed strides can describe.
    skip_if_head_dim_unsupported(kind, head_size, varlen=True)
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(0)
    (num_query_heads, num_kv_heads), (len_q, len_k) = case

    q = torch.randn(len_q, num_query_heads, head_size) / 5
    k = torch.randn(len_k, num_kv_heads, head_size) / 5
    v = torch.randn(len_k, num_kv_heads, head_size) / 5
    data = QuantizedMha(kind, q, k, v)
    hnd = [hnd_copy(x) for x in (data.q, data.k, data.v)]
    out = torch.empty(num_query_heads, len_q, head_size, dtype=torch.bfloat16).transpose(0, 1)
    cu_q = torch.tensor([0, len_q], dtype=torch.int32, device="xpu")
    cu_k = torch.tensor([0, len_k], dtype=torch.int32, device="xpu")

    expected = mha_varlen_ref(
        data.ref_q.float().cpu(), data.ref_k.float().cpu(), data.ref_v.float().cpu(),
        [0, len_q], [0, len_k], causal, data.intermediate_dtype)

    flash_attn_varlen_func(
        *hnd, cu_q, cu_k, len_q, len_k,
        softmax_scale=head_size**-0.5, causal=causal, out=out, **data.kwargs)

    tol = data.tolerance
    torch.testing.assert_close(out.float().cpu(), expected, atol=tol, rtol=tol)
    torch.xpu.empty_cache()
