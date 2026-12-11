# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Negative tests: mqa_logits, kpool and gated_mla_gemm reject invalid inputs."""

import pytest
import torch

import deepklox
from deepklox import (
    kpool_compress_and_write_cache,
    kpool_compress_prefill_and_write_cache,
    kpool_decode_update_and_write_cache,
    kpool_expand_pools_and_append_tail,
    kpool_fwht_quant_fp8,
    kpool_seed_tail_cache,
)
from deepklox.gated_mla_gemm_interface import gated_mla_gemm
from deepklox.mqa_logits_interface import (
    fp8_fp4_mqa_logits,
    fp8_fp4_paged_mqa_logits,
    fp8_paged_mqa_logits,
    get_paged_mqa_logits_metadata,
)

pytestmark = pytest.mark.skipif(
    not torch.xpu.is_available() or not deepklox._C.is_xe3p(),
    reason="requires an Xe3P (CRI) XPU",
)

DEV = "xpu"


def _kv_cache(blocks=4, bs=64):
    return torch.zeros(blocks, bs, 132, dtype=torch.uint8, device=DEV)


def _tail(blocks=4, pool=4):
    return torch.zeros(blocks, 2, pool, 128, dtype=torch.bfloat16, device=DEV)


@pytest.mark.skipif(
    not hasattr(deepklox._C, "gated_mla_gemm"), reason="gated_mla_gemm not built"
)
def test_gated_mla_gemm_cpu_tensor():
    x = torch.zeros(16, 256, dtype=torch.bfloat16, device=DEV)
    w = torch.zeros(256, 256, dtype=torch.bfloat16, device=DEV)
    a = torch.zeros(16, 256, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="atten_out must be an XPU tensor"):
        gated_mla_gemm(x, w, a)


@pytest.mark.skipif(
    not hasattr(deepklox._C, "gated_mla_gemm"), reason="gated_mla_gemm not built"
)
def test_gated_mla_gemm_zero_k():
    x = torch.zeros(16, 0, dtype=torch.bfloat16, device=DEV)
    w = torch.zeros(256, 0, dtype=torch.bfloat16, device=DEV)
    a = torch.zeros(16, 256, dtype=torch.bfloat16, device=DEV)
    with pytest.raises(RuntimeError, match="k must be positive"):
        gated_mla_gemm(x, w, a)


@pytest.mark.skipif(
    not hasattr(deepklox._C, "gated_mla_gemm"), reason="gated_mla_gemm not built"
)
def test_gated_mla_gemm_empty_m():
    x = torch.zeros(0, 256, dtype=torch.bfloat16, device=DEV)
    w = torch.zeros(256, 256, dtype=torch.bfloat16, device=DEV)
    a = torch.zeros(0, 256, dtype=torch.bfloat16, device=DEV)
    assert gated_mla_gemm(x, w, a).shape == (0, 256)


@pytest.mark.skipif(
    not hasattr(deepklox._C, "kpool_fwht_quant_fp8"), reason="kpool not built"
)
def test_kpool_fwht_wrong_dtype():
    with pytest.raises(RuntimeError, match="q must be bfloat16"):
        kpool_fwht_quant_fp8(torch.zeros(4, 128, dtype=torch.float32, device=DEV))


@pytest.mark.skipif(
    not hasattr(deepklox._C, "kpool_compress_and_write_cache"), reason="kpool not built"
)
def test_kpool_compress_empty_kv_cache():
    slot_k = torch.zeros(2, 4, 128, dtype=torch.bfloat16, device=DEV)
    ape = torch.zeros(4, 128, dtype=torch.float32, device=DEV)
    loc = torch.zeros(2, dtype=torch.int64, device=DEV)
    empty = torch.zeros(0, 64, 132, dtype=torch.uint8, device=DEV)
    with pytest.raises(RuntimeError, match="kv_cache must have at least one block"):
        kpool_compress_and_write_cache(empty, slot_k, slot_k, ape, loc, 4)
    k_fp8, k_scale = kpool_compress_and_write_cache(
        empty,
        slot_k,
        slot_k,
        ape,
        loc,
        4,
        return_compressed=True,
        write_cache=False,
    )
    assert k_fp8.shape == (2, 128) and k_scale.shape == (2,)


@pytest.mark.skipif(
    not hasattr(deepklox._C, "kpool_compress_prefill_and_write_cache"),
    reason="kpool not built",
)
def test_kpool_compress_prefill_zero_pool_size():
    key = torch.zeros(8, 128, dtype=torch.bfloat16, device=DEV)
    ape = torch.zeros(0, 128, dtype=torch.float32, device=DEV)
    sm = torch.zeros(8, dtype=torch.int32, device=DEV)
    with pytest.raises(RuntimeError, match="pool_size must be positive"):
        kpool_compress_prefill_and_write_cache(_kv_cache(), key, key, ape, sm, 0)


@pytest.mark.skipif(
    not hasattr(deepklox._C, "kpool_seed_tail_cache"), reason="kpool not built"
)
def test_kpool_seed_tail_float_tslot():
    key = torch.zeros(8, 128, dtype=torch.bfloat16, device=DEV)
    tslot = torch.zeros(8, dtype=torch.float32, device=DEV)
    with pytest.raises(RuntimeError, match="tslot must be int32 or int64"):
        kpool_seed_tail_cache(_tail(), key, key, tslot, 4)


@pytest.mark.skipif(
    not hasattr(deepklox._C, "kpool_decode_update_and_write_cache"),
    reason="kpool not built",
)
def test_kpool_decode_float_positions():
    key = torch.zeros(2, 1, 128, dtype=torch.bfloat16, device=DEV)
    ape = torch.zeros(4, 128, dtype=torch.float32, device=DEV)
    i32 = torch.zeros(2, 1, dtype=torch.int32, device=DEV)
    pos = torch.zeros(2, 1, dtype=torch.float32, device=DEV)
    with pytest.raises(RuntimeError, match="positions must be int32 or int64"):
        kpool_decode_update_and_write_cache(
            _kv_cache(), _tail(), i32, key, key, ape, i32, pos, 4
        )


@pytest.mark.skipif(
    not hasattr(deepklox._C, "kpool_expand_pools_and_append_tail"),
    reason="kpool not built",
)
def test_kpool_expand_float_seq_lens():
    pool_ids = torch.zeros(2, 3, dtype=torch.int32, device=DEV)
    seq_lens = torch.zeros(2, dtype=torch.float32, device=DEV)
    with pytest.raises(RuntimeError, match="seq_lens must be int32 or int64"):
        kpool_expand_pools_and_append_tail(pool_ids, seq_lens, 4)


@pytest.mark.skipif(
    not hasattr(deepklox._C, "kpool_expand_pools_and_append_tail"),
    reason="kpool not built",
)
def test_kpool_expand_zero_pool_size():
    pool_ids = torch.zeros(2, 3, dtype=torch.int32, device=DEV)
    seq_lens = torch.zeros(2, dtype=torch.int32, device=DEV)
    with pytest.raises(RuntimeError, match="pool_size must be positive"):
        kpool_expand_pools_and_append_tail(pool_ids, seq_lens, 0)


def _fp8_mqa_args(seq=8, kvn=16, heads=4, dim=128):
    q = torch.zeros(seq, heads, dim, device=DEV).to(torch.float8_e4m3fn)
    kv = torch.zeros(kvn, dim, device=DEV).to(torch.float8_e4m3fn)
    ks = torch.zeros(seq, dtype=torch.int32, device=DEV)
    ke = torch.full((seq,), kvn, dtype=torch.int32, device=DEV)
    return dict(
        q=(q, None),
        kv=(kv, torch.ones(kvn, device=DEV)),
        weights=torch.ones(seq, heads, device=DEV),
        cu_seqlen_ks=ks,
        cu_seqlen_ke=ke,
    )


@pytest.mark.skipif(
    not hasattr(deepklox._C, "fp8_fp4_mqa_logits"), reason="mqa_logits not built"
)
def test_mqa_logits_non_contiguous_weights():
    a = _fp8_mqa_args()
    a["weights"] = torch.ones(4, 8, device=DEV).t()
    with pytest.raises(RuntimeError, match="input tensors must be contiguous"):
        fp8_fp4_mqa_logits(**a)


@pytest.mark.skipif(
    not hasattr(deepklox._C, "fp8_fp4_mqa_logits"), reason="mqa_logits not built"
)
def test_mqa_logits_2d_q():
    a = _fp8_mqa_args()
    a["q"] = (a["q"][0][:, 0], None)
    with pytest.raises(RuntimeError, match="q must be 3D"):
        fp8_fp4_mqa_logits(**a)


@pytest.mark.skipif(
    not hasattr(deepklox._C, "fp8_fp4_mqa_logits"), reason="mqa_logits not built"
)
def test_mqa_logits_bad_logits_dtype():
    with pytest.raises(RuntimeError, match="logits_dtype is supported"):
        fp8_fp4_mqa_logits(**_fp8_mqa_args(), logits_dtype=torch.bfloat16)


@pytest.mark.skipif(
    not hasattr(deepklox._C, "fp8_fp4_paged_mqa_logits"), reason="mqa_logits not built"
)
def test_paged_mqa_logits_non_contiguous_block_tables():
    q = torch.zeros(2, 1, 4, 128, device=DEV).to(torch.float8_e4m3fn)
    kv = torch.zeros(4, 64, 1, 132, dtype=torch.uint8, device=DEV)
    w = torch.ones(2, 4, device=DEV)
    ctx = torch.ones(2, dtype=torch.int32, device=DEV)
    bt = torch.zeros(8, 2, dtype=torch.int32, device=DEV).t()[:, :2]
    with pytest.raises(RuntimeError, match="input tensors must be contiguous"):
        fp8_paged_mqa_logits(q, kv, w, ctx, bt, None, 128)


@pytest.mark.skipif(
    not hasattr(deepklox._C, "fp8_fp4_paged_mqa_logits"), reason="mqa_logits not built"
)
def test_paged_mqa_logits_wrong_rank():
    q = torch.zeros(2, 4, 128, device=DEV).to(torch.float8_e4m3fn)
    kv = torch.zeros(4, 64, 1, 132, dtype=torch.uint8, device=DEV)
    w = torch.ones(2, 4, device=DEV)
    ctx = torch.ones(2, dtype=torch.int32, device=DEV)
    bt = torch.zeros(2, 2, dtype=torch.int32, device=DEV)
    with pytest.raises(RuntimeError, match="q and kv_cache must be 4D"):
        fp8_paged_mqa_logits(q, kv, w, ctx, bt, None, 128)


@pytest.mark.skipif(
    not hasattr(deepklox._C, "get_paged_mqa_logits_metadata"),
    reason="mqa_logits not built",
)
def test_paged_mqa_metadata_zero_num_sms():
    ctx = torch.ones(2, dtype=torch.int32, device=DEV)
    with pytest.raises(RuntimeError, match="num_sms must be > 0"):
        get_paged_mqa_logits_metadata(ctx, 64, 0)


@pytest.mark.skipif(
    not hasattr(deepklox._C, "fp8_fp4_paged_mqa_logits"), reason="mqa_logits not built"
)
@pytest.mark.parametrize("scale_dtype", [torch.uint8, torch.int32])
@pytest.mark.parametrize("padded_batch", [False, True])
def test_fp4_paged_query_batch_stride(scale_dtype, padded_batch):
    q = torch.full((2, 2, 4, 64), 0x22, dtype=torch.uint8, device=DEV)
    q[1].fill_(0x44)
    q = q[:, :1]
    if not padded_batch:
        q = q.contiguous()
    scales = torch.full((2, 1, 4, 4), 127, dtype=torch.uint8, device=DEV)
    if scale_dtype == torch.int32:
        scales = scales.view(torch.int32).squeeze(-1)
    cache = torch.full((1, 64 * 68), 0x22, dtype=torch.uint8, device=DEV)
    cache[:, 64 * 64 :] = 127
    cache = cache.view(1, 64, 1, 68)
    weights = torch.ones(2, 4, device=DEV)
    ctx = torch.full((2,), 64, dtype=torch.int32, device=DEV)
    bt = torch.zeros(2, 1, dtype=torch.int32, device=DEV)
    actual = fp8_fp4_paged_mqa_logits(
        (q, scales), cache, weights, ctx, bt, None, 64, clean_logits=True
    )
    # E2M1 codes 2/4 are 1/2; UE8M0 byte 127 gives scale one.
    expected = torch.tensor([512.0, 1024.0], device=DEV)[:, None].expand(2, 64)
    assert torch.equal(actual, expected)
    bad_q = torch.empty(2, 1, 8, 64, dtype=torch.uint8, device=DEV)[:, :, ::2]
    with pytest.raises(RuntimeError, match="q inner dimensions must be contiguous"):
        fp8_fp4_paged_mqa_logits((bad_q, scales), cache, weights, ctx, bt, None, 64)
