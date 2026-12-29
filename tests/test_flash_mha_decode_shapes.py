# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""XE3 paged MHA decode across batch, query length, GQA ratio and KV length."""

import pytest
import torch

from deepklox.flash_attn_interface import _flash_attn_forward

from .mha_test_utils import (
    FP8_DTYPE,
    NUM_SPLITS_IDS,
    QuantizedMha,
    check_decode_replay,
    hnd_copy,
    is_xe3,
    mha_attention_ref,
    mha_varlen_ref,
    pack_paged_kv,
    pack_paged_kv_hnd,
    skip_if_head_dim_not_built,
    skip_if_head_dim_unsupported,
    skip_if_page_size_unsupported,
)
from .utils import get_scope_params, get_test_scope

FULL_SCOPE_PARAMS = {
    "default": {
        "kind": [
            "bf16",
            "fp8_e4m3",
            "fp8_e5m2",
            "fp16q_fp8kv",
            "bf16q_fp8kv",
            "fp4_e2m1",
        ],
        "head_size": [64, 72, 128, 512],
        # (query_len, num_splits). Query lengths above 1 reach decode through the prefill entry
        # with a causal mask; split-KV is requested only through the decode entry.
        "mode": [(1, 1), (1, 2), (2, 1), (4, 1), (8, 1)],
        # (batch, num_query_heads, num_kv_heads, kv_len, page_size)
        "shape": [
            (1, 8, 8, 100, 64),
            (3, 16, 2, 777, 256),
            (2, 64, 8, 5000, 256),
            (16, 8, 1, 384, 128),
            (1, 16, 1, 16384, 256),
            # Every sequence's KV fits in one page.
            (4, 16, 2, 200, 256),
            # Page size 1024: KV crosses a page boundary into a partial last page (1 row, and
            # 952 of 1024 rows) on shuffled pages.
            (2, 16, 2, 1025, 1024),
            (1, 8, 1, 3000, 1024),
        ],
    },
}

CI_SCOPE_PARAMS = {
    "default": {
        "kind": ["bf16", "fp8_e4m3"],
        "head_size": [128],
        "mode": [(1, 1), (4, 1)],
        "shape": [(3, 16, 2, 777, 256), (2, 64, 8, 5000, 256)],
    },
}

ACTIVE_SCOPE_PARAMS = get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS)

pytestmark = pytest.mark.skipif(not is_xe3(), reason="XE3 MHA tests are XE3-only.")


def shape_id(shape):
    return "b{}_h{}x{}_k{}_p{}".format(*shape)


def mode_id(mode):
    return f"q{mode[0]}_{NUM_SPLITS_IDS[mode[1] - 1]}"


def _run_decode_shape(
    kind,
    head_size,
    mode,
    shape,
    kv_layout="nhd",
    q_layout="nhd",
    *,
    replay=False,
    spare_pages=3,
    tail_sentinel=False,
    per_sequence_ref=False,
) -> None:
    query_len, num_splits = mode
    batch, num_query_heads, num_kv_heads, kv_len, page_size = shape
    skip_if_head_dim_unsupported(kind, head_size, num_splits=num_splits)
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(0)
    causal = query_len > 1

    q = torch.randn(batch, query_len, num_query_heads, head_size) / 5
    k = torch.randn(batch, kv_len, num_kv_heads, head_size) / 5
    v = torch.randn(batch, kv_len, num_kv_heads, head_size) / 5
    if tail_sentinel:
        # Keep a visible tail contribution in each V64 tile.
        v[..., ::64] = 0
        v[:, -1, :, ::64] = kv_len
    data = QuantizedMha(kind, q, k, v)
    q_in = data.q
    if q_layout == "hnd":
        q_in = hnd_copy(data.q.flatten(0, 1)).unflatten(0, (batch, query_len))
    pack = pack_paged_kv_hnd if kv_layout == "hnd" else pack_paged_kv
    k_cache, v_cache, table = pack(
        data.k.reshape(-1, num_kv_heads, data.k.shape[-1]),
        data.v.reshape(-1, num_kv_heads, data.v.shape[-1]),
        [kv_len] * batch,
        page_size=page_size,
        spare_pages=spare_pages,
    )
    if kv_layout == "padded_hnd":

        def padded_pool(cache):
            pages, rows, heads, dim = cache.shape
            pool = cache.new_empty((heads, pages * rows + 256, dim))
            view = pool[:, :-256].unflatten(1, (pages, rows)).permute(1, 2, 0, 3)
            return view.copy_(cache)

        k_cache, v_cache = padded_pool(k_cache), padded_pool(v_cache)
    out = torch.empty(
        batch, query_len, num_query_heads, head_size, dtype=torch.bfloat16
    )

    if per_sequence_ref:
        # One sequence at a time: the batched reference repeats K/V for every query head.
        expected = mha_varlen_ref(
            data.ref_q.float().cpu().flatten(0, 1),
            data.ref_k.float().cpu().flatten(0, 1),
            data.ref_v.float().cpu().flatten(0, 1),
            [b * query_len for b in range(batch + 1)],
            [b * kv_len for b in range(batch + 1)],
            causal,
            data.intermediate_dtype,
        ).unflatten(0, (batch, query_len))
    else:
        expected = mha_attention_ref(
            data.ref_q.float().cpu(),
            data.ref_k.float().cpu(),
            data.ref_v.float().cpu(),
            causal=causal,
            intermediate_dtype=data.intermediate_dtype,
        )

    def run():
        output, _, _, _ = _flash_attn_forward(
            q_in,
            k_cache,
            v_cache,
            out_=out,
            page_table=table,
            max_seqlen_q=query_len,
            max_seqlen_k=kv_len,
            causal=causal,
            softmax_scale=head_size**-0.5,
            num_splits=num_splits,
            **data.kwargs,
        )
        return output

    with skip_if_page_size_unsupported():
        output = run()
    torch.testing.assert_close(
        output.float().cpu(), expected.float(), atol=data.atol, rtol=data.rtol
    )
    if replay:
        check_decode_replay(run, v_cache, expected, atol=data.atol, rtol=data.rtol)
    torch.xpu.empty_cache()


@pytest.mark.parametrize("kind", ACTIVE_SCOPE_PARAMS["kind"])
@pytest.mark.parametrize("head_size", ACTIVE_SCOPE_PARAMS["head_size"])
@pytest.mark.parametrize("mode", ACTIVE_SCOPE_PARAMS["mode"], ids=mode_id)
@pytest.mark.parametrize("shape", ACTIVE_SCOPE_PARAMS["shape"], ids=shape_id)
@torch.inference_mode()
def test_flash_mha_decode_shapes(kind, head_size, mode, shape) -> None:
    _run_decode_shape(kind, head_size, mode, shape)


# BF16 hdim256 GQA-8 NHD decode with batch x KV heads >= 128 and KV >= 4096 takes the 16-row tile.
@torch.inference_mode()
def test_flash_mha_decode_d256_bf16_high_batch() -> None:
    with skip_if_head_dim_not_built(256):
        _run_decode_shape("bf16", 256, (1, 1), (128, 8, 1, 4096, 256), per_sequence_ref=True)


_PACKED_GQA_CASES = [
    ((16, 32, 4, 513, 512), "nhd"),
    ((16, 32, 4, 513, 512), "padded_hnd"),
    ((16, 32, 4, 1024, 512), "nhd"),
    ((16, 32, 4, 1024, 512), "hnd"),
    ((16, 32, 4, 1024, 512), "padded_hnd"),
    ((16, 32, 4, 1025, 512), "padded_hnd"),
    ((16, 128, 8, 512, 512), "padded_hnd"),
    ((16, 128, 8, 513, 512), "padded_hnd"),
    ((16, 128, 8, 1024, 256), "nhd"),
    ((16, 128, 8, 1025, 256), "nhd"),
]
if get_test_scope() == "full":
    _PACKED_GQA_CASES += [
        ((16, 32, 4, 2048, 256), "nhd"),
        ((16, 32, 4, 2049, 256), "nhd"),
        ((15, 32, 4, 384, 512), "padded_hnd"),
        ((15, 128, 8, 512, 512), "padded_hnd"),
        ((16, 128, 8, 513, 512), "hnd"),
        ((16, 128, 8, 512, 512), "nhd"),
    ]


@pytest.mark.parametrize(
    "shape,layout",
    _PACKED_GQA_CASES,
    ids=[f"{shape_id(shape)}_{layout}" for shape, layout in _PACKED_GQA_CASES],
)
@torch.inference_mode()
def test_flash_mha_decode_bf16_packed_gqa(shape, layout) -> None:
    _run_decode_shape(
        "bf16",
        128,
        (1, 1),
        shape,
        kv_layout=layout,
        q_layout="nhd" if layout == "nhd" else "hnd",
        replay=hasattr(torch.xpu, "XPUGraph"),
        tail_sentinel=True,
        # Keep the tight HND pitch a multiple of 256 KiB before adding any gap.
        spare_pages=0,
    )


# Small bf16 Q + fp8 KV split-KV decode cases that also run in CI scope (hdim 128 is built there):
# 1 query token, 8/2 heads on shuffled pages. The kernel picks split-KV on its own
# (fmha_mixed_precision_decode_use_split) for a head-major KV pool long enough to split; an NHD KV
# cache takes the BLHD configuration instead. With the 128-row KV tile both KV lengths give
# 2 (batch, KV head) units x 16 or 24 KV blocks, above the 16 saturation cores, so both split.
# The page-1024 case ends on a partial page (952 of 1024 rows).
@pytest.mark.parametrize(
    "shape", [(1, 8, 2, 2000, 256), (1, 8, 2, 3000, 1024)], ids=shape_id
)
@torch.inference_mode()
def test_flash_mha_decode_bf16q_fp8kv_split_kv(shape) -> None:
    _run_decode_shape("bf16q_fp8kv", 128, (1, 2), shape, kv_layout="hnd")


# Head-major Q with a contiguous O: 2 query tokens x 8 heads fused into one 16-row GQA tile.
@pytest.mark.parametrize("kind", ["bf16", "bf16q_fp8kv"])
@torch.inference_mode()
def test_flash_mha_decode_head_major_q(kind) -> None:
    _run_decode_shape(kind, 128, (2, 1), (1, 8, 1, 128, 128), q_layout="hnd")


@pytest.mark.parametrize("query_len", [1, 4])
@torch.inference_mode()
def test_flash_mha_decode_long_bf16_gqa(query_len) -> None:
    _run_decode_shape(
        "bf16", 128, (query_len, 1), (4, 32, 4, 16385, 512),
        kv_layout="hnd", q_layout="hnd", tail_sentinel=True,
        replay=hasattr(torch.xpu, "XPUGraph"),
    )


def _e8m0(shape, low, high):
    return torch.randint(low, high, shape, dtype=torch.uint8).view(torch.float8_e8m0fnu)


# MXFP8 head-major Q with nonuniform scales: the layout of O must not change how Q's block scales
# are read, so a contiguous O gets exactly what a head-major O gets.
# (batch, query_len, num_query_heads, num_kv_heads)
@pytest.mark.parametrize(
    "shape", [(1, 2, 2, 2), (2, 4, 8, 2)], ids=lambda s: "b{}_q{}_h{}x{}".format(*s)
)
@torch.inference_mode()
def test_flash_mha_decode_head_major_q_block_scales(shape) -> None:
    batch, query_len, num_query_heads, num_kv_heads = shape
    head_size, kv_len, page_size = 128, 300, 256
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(0)

    q = hnd_copy(
        (torch.randn(batch * query_len, num_query_heads, head_size) * 50).to(FP8_DTYPE)
    ).unflatten(0, (batch, query_len))
    k = (torch.randn(batch * kv_len, num_kv_heads, head_size) * 50).to(FP8_DTYPE)
    v = (torch.randn(batch * kv_len, num_kv_heads, head_size) * 50).to(FP8_DTYPE)
    k_cache, v_cache, table = pack_paged_kv(k, v, [kv_len] * batch, page_size=page_size)
    # Sized for the GQA-packed scale rows (64-aligned) and the K/V pool; scales 2^-3 .. 2^2.
    group_rows = num_query_heads // num_kv_heads * query_len
    q_scale = _e8m0(
        (batch, num_kv_heads, head_size // 32, -(-group_rows // 64) * 64), 124, 130
    )
    kv_rows = -(-k_cache.shape[0] * page_size // 64) * 64
    kv_scale = _e8m0((1, num_kv_heads, head_size, kv_rows), 127, 128)

    def run(out):
        with skip_if_page_size_unsupported():
            _flash_attn_forward(
                q,
                k_cache,
                v_cache,
                out_=out,
                page_table=table,
                max_seqlen_q=query_len,
                max_seqlen_k=kv_len,
                causal=True,
                softmax_scale=head_size**-0.5,
                q_descale=q_scale,
                k_descale=kv_scale,
                v_descale=kv_scale,
            )
        return out

    contiguous = run(
        torch.empty(batch, query_len, num_query_heads, head_size, dtype=torch.bfloat16)
    )
    head_major = run(
        torch.empty(
            batch, num_query_heads, query_len, head_size, dtype=torch.bfloat16
        ).transpose(1, 2)
    )
    assert torch.isfinite(head_major).all()
    assert torch.equal(contiguous, head_major)
    torch.xpu.empty_cache()


@torch.inference_mode()
def test_flash_mha_decode_page64_block_scale_reference() -> None:
    batch, query_len, num_query_heads, num_kv_heads = 1, 1, 8, 2
    head_size, kv_len, page_size = 128, 300, 64
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(7)

    q = (torch.randn(batch, query_len, num_query_heads, head_size) / 5).half()
    k = (torch.randn(batch * kv_len, num_kv_heads, head_size) * 50).to(FP8_DTYPE)
    v = (torch.randn(batch * kv_len, num_kv_heads, head_size) * 50).to(FP8_DTYPE)
    k_cache, v_cache, table = pack_paged_kv(k, v, [kv_len] * batch, page_size=page_size)
    logical_pages = torch.arange(table.shape[1], device="cpu")
    assert not torch.equal(table[0].cpu(), logical_pages)

    pool_rows = k_cache.shape[0] * page_size
    scale_rows = -(-pool_rows // 64) * 64

    def e8m0_pattern(shape, offset):
        count = torch.tensor(shape).prod().item()
        codes = (offset + torch.arange(count, dtype=torch.int32) % 5).to(torch.uint8)
        return codes.reshape(shape).view(torch.float8_e8m0fnu)

    k_scale = e8m0_pattern((1, num_kv_heads, head_size // 32, scale_rows), 126)
    v_scale = e8m0_pattern((1, num_kv_heads, -(-scale_rows // 32), head_size), 124)

    k_ref = torch.empty(batch, kv_len, num_kv_heads, head_size)
    v_ref = torch.empty_like(k_ref)
    k_wrong_scale_ref = torch.empty_like(k_ref)
    v_wrong_scale_ref = torch.empty_like(v_ref)
    for batch_idx in range(batch):
        for logical_page in range(-(-kv_len // page_size)):
            physical_page = int(table[batch_idx, logical_page])
            rows = min(page_size, kv_len - logical_page * page_size)
            physical_rows = physical_page * page_size + torch.arange(rows)
            logical_rows = logical_page * page_size + torch.arange(rows)
            k_rows_scale = k_scale[0].index_select(2, physical_rows).permute(2, 0, 1)
            k_rows_scale = k_rows_scale.repeat_interleave(32, dim=-1)
            v_rows_scale = (
                v_scale[0].index_select(1, physical_rows // 32).permute(1, 0, 2)
            )
            k_ref[batch_idx, logical_rows] = (
                k_cache[physical_page, :rows].float() * k_rows_scale.float()
            )
            v_ref[batch_idx, logical_rows] = (
                v_cache[physical_page, :rows].float() * v_rows_scale.float()
            )
            k_wrong_rows_scale = (
                k_scale[0].index_select(2, logical_rows).permute(2, 0, 1)
            )
            k_wrong_rows_scale = k_wrong_rows_scale.repeat_interleave(32, dim=-1)
            v_wrong_rows_scale = (
                v_scale[0].index_select(1, logical_rows // 32).permute(1, 0, 2)
            )
            k_wrong_scale_ref[batch_idx, logical_rows] = (
                k_cache[physical_page, :rows].float() * k_wrong_rows_scale.float()
            )
            v_wrong_scale_ref[batch_idx, logical_rows] = (
                v_cache[physical_page, :rows].float() * v_wrong_rows_scale.float()
            )

    expected = mha_attention_ref(
        q.float().cpu(),
        k_ref.float().cpu(),
        v_ref.float().cpu(),
        intermediate_dtype=torch.float16,
    )
    wrong_scale_expected = mha_attention_ref(
        q.float().cpu(),
        k_wrong_scale_ref.float().cpu(),
        v_wrong_scale_ref.float().cpu(),
        intermediate_dtype=torch.float16,
    )
    with skip_if_page_size_unsupported():
        output, _, _, _ = _flash_attn_forward(
            q,
            k_cache,
            v_cache,
            out_=torch.empty_like(q, dtype=torch.bfloat16),
            page_table=table,
            max_seqlen_q=query_len,
            max_seqlen_k=kv_len,
            causal=False,
            softmax_scale=head_size**-0.5,
            k_descale=k_scale,
            v_descale=v_scale,
        )
    actual = output.float().cpu()
    expected = expected.float()
    wrong_scale_expected = wrong_scale_expected.float()
    tolerance = QuantizedMha("fp16q_fp8kv", q, k.float(), v.float()).tolerance
    max_abs_error = (actual - expected).abs().max()
    max_scaled_error = (
        (actual - expected).abs() / (tolerance + tolerance * expected.abs())
    ).max()
    wrong_scale_max_scaled_error = (
        (actual - wrong_scale_expected).abs()
        / (tolerance + tolerance * wrong_scale_expected.abs())
    ).max()
    print(
        "page64 block-scale errors: "
        f"max_abs={max_abs_error.item():.6g} "
        f"max_scaled={max_scaled_error.item():.6g} "
        f"wrong_scale_max_scaled={wrong_scale_max_scaled_error.item():.6g}"
    )
    assert max_scaled_error <= 1, max_scaled_error.item()
    assert wrong_scale_max_scaled_error > 1, wrong_scale_max_scaled_error.item()
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    torch.xpu.empty_cache()


# (batch, num_heads, kv_len, page_size): MHA, so the group size is 1 and no GQA packing is involved.
FEW_QUERY_SHAPES = [
    (1, 32, 512, 128),
    (8, 32, 4096, 128),
    (8, 8, 512, 128),
    (1, 2, 512, 128),
]
UNUSED_ROW_SENTINEL = 7.0


def few_query_shape_id(shape):
    return "b{}_h{}_k{}_p{}".format(*shape)


@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("query_len", [2, 3, 4, 7])
@pytest.mark.parametrize("shape", FEW_QUERY_SHAPES, ids=few_query_shape_id)
@torch.inference_mode()
def test_flash_mha_decode_few_query_tokens(shape, query_len, causal) -> None:
    """A few query tokens per sequence (below the 8-row Q tile), MHA without GQA.

    Accurate, repeatable, and nothing stored past the queries. Rows of the Q tile past query_len must
    be dropped by the O store.
    """
    batch, num_heads, kv_len, page_size = shape
    head_size, tile_rows = 128, 8
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(0)

    q = (torch.randn(batch, query_len, num_heads, head_size) / 5).bfloat16()
    k = (torch.randn(batch, kv_len, num_heads, head_size) / 5).bfloat16()
    v = (torch.randn_like(k) / 5).bfloat16()
    k_cache, v_cache, table = pack_paged_kv(
        k.reshape(-1, num_heads, head_size),
        v.reshape(-1, num_heads, head_size),
        [kv_len] * batch,
        page_size=page_size,
    )
    expected = mha_attention_ref(
        q.float().cpu(), k.float().cpu(), v.float().cpu(), causal=causal
    )

    outputs = []
    for _ in range(3):
        # The output is a view of a taller buffer, so a store past the queries is visible in it.
        buffer = torch.full(
            (batch, tile_rows, num_heads, head_size), UNUSED_ROW_SENTINEL
        ).bfloat16()
        with skip_if_page_size_unsupported():
            _flash_attn_forward(
                q,
                k_cache,
                v_cache,
                out_=buffer[:, :query_len],
                page_table=table,
                max_seqlen_q=query_len,
                max_seqlen_k=kv_len,
                causal=causal,
                softmax_scale=head_size**-0.5,
            )
        torch.xpu.synchronize()
        assert (buffer[:, query_len:] == UNUSED_ROW_SENTINEL).all(), (
            "rows past query_len were written"
        )
        outputs.append(buffer[:, :query_len].clone())

    for output in outputs[1:]:
        assert torch.equal(outputs[0], output), "identical calls gave different outputs"
    torch.testing.assert_close(
        outputs[0].float().cpu(), expected.float(), atol=2e-3, rtol=2e-3
    )
    torch.xpu.empty_cache()
