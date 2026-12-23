# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""XE3 hdim128 BLHD decode with 16-bit Q and fp8 / mxfp8 KV: GQA row layouts, query lengths, masks."""

import pytest
import torch

from deepklox.flash_attn_interface import _flash_attn_forward

from .mha_test_utils import (
    FP8_DTYPE,
    QuantizedMha,
    is_xe3,
    mha_attention_ref,
    pack_paged_kv,
    skip_if_page_size_unsupported,
)

pytestmark = pytest.mark.skipif(not is_xe3(), reason="XE3 MHA decode tests are XE3-only.")

HEAD_SIZE = 128
BATCH = 2
TILE_ROWS = 8
SENTINEL = 7.0
KINDS = ["fp16q_fp8kv", "bf16q_fp8kv", "fp16q_mxfp8kv"]
KV_HEADS = 2
# Group sizes: multiples of the 4-row Q atom (4, 8, 12), not (1, 2, 3, 10).
GROUPS = [1, 2, 3, 4, 8, 10, 12]
Q_LENS = [1, 2, 3, 4, 5, 6, 7, 8]
KV_LENS = [2, 9, 2000]  # shorter than q_len, one page or less, and several tiles

CASES = [(512, kv, g, q) for kv in KV_LENS for g in GROUPS for q in Q_LENS]
CASES += [(256, 2000, g, q) for g in (4, 10) for q in (1, 3, 8)]


# (atol, rtol) from the measured error of the 16-bit-MMA kernels: the output rounds to bf16, so the
# error is about 0.5% of the value at most (worst measured 0.49% of the row maximum).
TOLERANCES = {"fp16q_fp8kv": (3e-4, 2e-2), "bf16q_fp8kv": (1e-3, 2e-2), "fp16q_mxfp8kv": (3e-4, 2e-2)}


def _e8m0_ones(shape):
    return torch.full(shape, 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)


def _inputs(kind, q, k, v):
    """Kernel inputs, extra kwargs, and the reference tensors of one kind."""
    if kind != "fp16q_mxfp8kv":
        data = QuantizedMha(kind, q, k, v)
        return data.q, data.k, data.v, data.kwargs, data.ref_q, data.ref_k, data.ref_v, \
            data.intermediate_dtype
    q16 = q.half()
    k8, v8 = k.to(FP8_DTYPE), v.to(FP8_DTYPE)
    return q16, k8, v8, {}, q16.float(), k8.float(), v8.float(), torch.float16


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("causal", [True, False], ids=["causal", "full"])
@pytest.mark.parametrize("page_size,kv_len,group,q_len", CASES,
                         ids=lambda v: str(v))
@torch.inference_mode()
def test_flash_mha_decode_blhd_gqa(kind, causal, page_size, kv_len, group, q_len) -> None:
    hq = group * KV_HEADS
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(0)

    q = torch.randn(BATCH, q_len, hq, HEAD_SIZE) / 5
    k = torch.randn(BATCH, kv_len, KV_HEADS, HEAD_SIZE) / 5
    v = torch.randn(BATCH, kv_len, KV_HEADS, HEAD_SIZE) / 5
    q_in, k_in, v_in, kwargs, ref_q, ref_k, ref_v, intermediate = _inputs(kind, q, k, v)
    atol, rtol = TOLERANCES[kind]
    k_cache, v_cache, table = pack_paged_kv(
        k_in.reshape(-1, KV_HEADS, HEAD_SIZE), v_in.reshape(-1, KV_HEADS, HEAD_SIZE),
        [kv_len] * BATCH, page_size=page_size)
    if kind == "fp16q_mxfp8kv":
        # Unit E8M0 block scales in the oversized (head, d, pool rows) layout the tests use.
        rows = -(-k_cache.shape[0] * page_size // 64) * 64
        kwargs = dict(k_descale=_e8m0_ones((1, KV_HEADS, HEAD_SIZE, rows)),
                      v_descale=_e8m0_ones((1, KV_HEADS, HEAD_SIZE, rows)))

    expected = mha_attention_ref(
        ref_q.float().cpu(), ref_k.float().cpu(), ref_v.float().cpu(),
        causal=causal, intermediate_dtype=intermediate)

    # O is a view of a taller buffer: a store past the queries, or into another head, shows up in it.
    buffer = torch.full((BATCH, TILE_ROWS, hq, HEAD_SIZE), SENTINEL).bfloat16()
    with skip_if_page_size_unsupported():
        _flash_attn_forward(
            q_in, k_cache, v_cache, out_=buffer[:, :q_len], page_table=table,
            max_seqlen_q=q_len, max_seqlen_k=kv_len, causal=causal,
            softmax_scale=HEAD_SIZE**-0.5, **kwargs)
    torch.xpu.synchronize()

    assert (buffer[:, q_len:] == SENTINEL).all(), "rows past q_len were written"
    got = buffer[:, :q_len].float().cpu()
    expected = expected.float()
    torch.testing.assert_close(got, expected, atol=atol, rtol=rtol)

    # The tolerance must reject zeroed and reordered rows, or a row-mapping error would pass.
    zeroed = got.clone()
    zeroed[:, 0, 0] = 0
    # Heads 0 and hq - 1 use different KV heads; heads of one group have near-equal outputs on long KV.
    swapped = got.clone()
    swapped[:, :, [0, hq - 1]] = got[:, :, [hq - 1, 0]]
    for name, bad in (("zeroed", zeroed), ("swapped", swapped)):
        if torch.equal(bad, got):
            continue  # the corruption changed nothing (an all-zero row, or two equal heads)
        with pytest.raises(AssertionError):
            torch.testing.assert_close(bad, expected, atol=atol, rtol=rtol)
    torch.xpu.empty_cache()


# Causal Q longer than KV fully masks the leading query rows, which must come out zero. Full MXFP8
# (unit E8M0 scales) runs the hdim128 MX decode; bf16 Q with fp8 K/V the hdim256 bf16-MMA decode.
@pytest.mark.parametrize("kind,head_size", [("mxfp8", 128), ("bf16q_fp8kv", 256)],
                         ids=["mxfp8_h128", "bf16q_fp8kv_h256"])
@pytest.mark.parametrize("paged", [False, True], ids=["contiguous_kv", "paged_kv"])
@torch.inference_mode()
def test_flash_mha_decode_blhd_causal_q_longer_than_kv(kind, head_size, paged) -> None:
    group, q_len, kv_len, page_size = 4, 4, 1, 256
    hq = group * KV_HEADS
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(0)

    q = torch.randn(BATCH, q_len, hq, head_size) / 5
    k = torch.randn(BATCH, kv_len, KV_HEADS, head_size) / 5
    v = torch.randn(BATCH, kv_len, KV_HEADS, head_size) / 5
    if kind == "mxfp8":
        q_in, k_in, v_in = (t.to(FP8_DTYPE) for t in (q, k, v))
        ref_q, ref_k, ref_v = (t.float() for t in (q_in, k_in, v_in))
        intermediate = FP8_DTYPE
        # Unit scales, sized to cover the packed and the per-head scale layouts.
        kwargs = dict(q_descale=_e8m0_ones((BATCH, hq, head_size, 64)))
    else:
        data = QuantizedMha(kind, q, k, v)
        q_in, k_in, v_in, kwargs = data.q, data.k, data.v, data.kwargs
        ref_q, ref_k, ref_v, intermediate = data.ref_q, data.ref_k, data.ref_v, data.intermediate_dtype
    if paged:
        k_cache, v_cache, table = pack_paged_kv(
            k_in.reshape(-1, KV_HEADS, head_size), v_in.reshape(-1, KV_HEADS, head_size),
            [kv_len] * BATCH, page_size=page_size)
        kv_scale_shape = (1, KV_HEADS, head_size, -(-k_cache.shape[0] * page_size // 64) * 64)
    else:
        k_cache, v_cache, table = k_in, v_in, None
        kv_scale_shape = (BATCH, KV_HEADS, head_size, 64)
    if kind == "mxfp8":
        kwargs.update(k_descale=_e8m0_ones(kv_scale_shape), v_descale=_e8m0_ones(kv_scale_shape))

    expected = mha_attention_ref(
        ref_q.float().cpu(), ref_k.float().cpu(), ref_v.float().cpu(),
        causal=True, intermediate_dtype=intermediate).float()
    assert (expected[:, :q_len - kv_len] == 0).all()

    buffer = torch.full((BATCH, TILE_ROWS, hq, head_size), SENTINEL).bfloat16()
    with skip_if_page_size_unsupported():
        _flash_attn_forward(
            q_in, k_cache, v_cache, out_=buffer[:, :q_len], page_table=table,
            max_seqlen_q=q_len, max_seqlen_k=kv_len, causal=True,
            softmax_scale=head_size**-0.5, **kwargs)
    torch.xpu.synchronize()

    assert (buffer[:, q_len:] == SENTINEL).all(), "rows past q_len were written"
    torch.testing.assert_close(buffer[:, :q_len].float().cpu(), expected, atol=1e-3, rtol=2e-2)
    torch.xpu.empty_cache()
