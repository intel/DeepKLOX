# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""TP8 rank-local QSA: three query heads per replicated KV head.

Reference attention runs entirely on CPU in FP32, using the exact stored BF16
queries or dequantized FP8 KV values. No eight-GPU model launch is required.
"""

import copy
import pytest
import torch

import deepklox
from .test_qsa import HEAD_DIM, QsaAttnInputs, quantize_kv_fp8


pytestmark = pytest.mark.skipif(
    not hasattr(deepklox._C, "qsa_sparse_paged_attention"),
    reason="deepklox was built without DEEPKLOX_ENABLED_KERNELS=qsa",
)


@pytest.fixture(scope="module")
def device():
    if not torch.xpu.is_available():
        pytest.skip("XPU is not available")
    return torch.device("xpu")


def cpu_reference(data, *, sm_scale=HEAD_DIM**-0.5):
    """Mask request, logical page and physical page before CPU FP32 attention."""
    assert data.q.device.type == "cpu"
    rows, heads, dim = data.q.shape
    kv_heads = data.k_cache.shape[2]
    group = heads // kv_heads
    result = torch.zeros((rows, heads, dim), dtype=torch.float32)
    for row in range(rows):
        req = int(data.token_to_req[row])
        if req < 0 or req >= data.block_table.shape[0]:
            continue
        tokens = data.logical_indices[row].long()
        valid = tokens >= 0
        pages = tokens.clamp_min(0) // data.page_size
        valid &= pages < data.block_table.shape[1]
        tokens, pages = tokens[valid], pages[valid]
        physical = data.block_table[req, pages].long()
        valid = (physical >= 0) & (physical < data.k_cache.shape[0])
        physical, tokens = physical[valid], tokens[valid]
        if not tokens.numel():
            continue
        offsets = tokens % data.page_size
        keys = data.k_cache[physical, offsets].float()
        values = data.v_cache[physical, offsets].float()
        query = data.q[row].float().reshape(kv_heads, group, dim)
        scores = torch.einsum("kgd,tkd->kgt", query, keys) * sm_scale
        probs = scores.softmax(-1)
        result[row] = torch.einsum("kgt,tkd->kgd", probs, values).reshape(heads, dim)
    return result


def to_device(data, device):
    result = copy.copy(data)
    for name, value in vars(data).items():
        if isinstance(value, torch.Tensor):
            setattr(result, name, value.to(device))
    result.device = device
    return result


def make_inputs(*, page_size, kv_heads=1, requests=3, query_len=3,
                ctx_len=None, width=67, invalid=True):
    data = QsaAttnInputs(
        num_reqs=requests, ctx_len=ctx_len or 3 * page_size + 3,
        query_len=query_len, num_heads=3 * kv_heads, num_kv_heads=kv_heads,
        width=width, page_size=page_size, device=torch.device("cpu"),
        pad_rows=(1,), empty_rows=(3,),
    )
    # Cache slots outside the context are uninitialized in real serving.
    for req in range(requests):
        tail = data.ctx_len % page_size
        if tail:
            physical = int(data.block_table[req, -1])
            data.k_cache[physical, tail:] = float("nan")
            data.v_cache[physical, tail:] = float("nan")
    if invalid:
        data.token_to_req[2] = -1
        data.token_to_req[4] = requests
        data.logical_indices[0, :8] = torch.tensor(
            [0, page_size - 1, page_size, 2 * page_size - 1,
             2 * page_size, 3 * page_size, 2**31 - 1, -(2**31)],
            dtype=torch.int32,
        )
        data.block_table[0, -1] = -1
        data.block_table[1, -1] = data.k_cache.shape[0]
    return data


def prepare(data, device, kv_dtype):
    kwargs = {}
    reference = data
    if kv_dtype == "fp8":
        data, reference, (ks, vs) = quantize_kv_fp8(data)
        kwargs = {"k_scale": ks, "v_scale": vs}
    return to_device(data, device), reference, kwargs


def call(data, **kwargs):
    return deepklox.qsa_sparse_paged_attention(
        data.q, data.k_cache, data.v_cache, data.logical_indices,
        data.block_table, data.token_to_req, **kwargs,
    )


def check(actual, reference, *, sm_scale=HEAD_DIM**-0.5):
    # This copy also waits for native execution before checking on CPU.
    actual = actual.float().cpu()
    expected = cpu_reference(reference, sm_scale=sm_scale)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize(
    "config", ["auto", "prefill", "1x1", "1x2", "1x4", "1x8",
               "2x1", "2x4", "3x8", "16x8", "64x1"],
)
@pytest.mark.parametrize("page_size", [64, 832, 1664])
@pytest.mark.parametrize("kv_heads", [1, 2])
def test_tp8_bf16_splits_masking(device, monkeypatch, config, page_size, kv_heads):
    """Odd three-head groups, merge head tails, empty/invalid and NaN slots."""
    if config == "auto":
        monkeypatch.delenv("DEEPKLOX_QSA_DECODE", raising=False)
    else:
        monkeypatch.setenv("DEEPKLOX_QSA_DECODE", config)
    host = make_inputs(page_size=page_size, kv_heads=kv_heads)
    data = to_device(host, device)
    # Preserve non-unit head strides and place sentinel heads around output.
    q_buffer = data.q.new_empty((data.rows, 6 * kv_heads, HEAD_DIM))
    data.q = q_buffer[:, ::2].copy_(data.q)
    out_buffer = data.q.new_full((data.rows, 3 * kv_heads + 2, HEAD_DIM), 9)
    out = out_buffer[:, 1:-1]
    returned = call(data, out=out)
    assert returned.data_ptr() == out.data_ptr()
    assert (out_buffer[:, 0] == 9).all() and (out_buffer[:, -1] == 9).all()
    assert (out[[2, 3, 4]] == 0).all()
    check(out, host)


@pytest.mark.parametrize("page_size", [64, 832, 1664])
@pytest.mark.parametrize("kv_heads", [1, 2])
def test_tp8_legacy_fp8_kv(device, monkeypatch, page_size, kv_heads):
    # BF16 query + FP8 KV follows prefill regardless of the decode override.
    monkeypatch.setenv("DEEPKLOX_QSA_DECODE", "16x8")
    data, ref, kwargs = prepare(
        make_inputs(page_size=page_size, kv_heads=kv_heads), device, "fp8",
    )
    actual = call(data, **kwargs)
    assert (actual[[2, 3, 4]] == 0).all()
    check(actual, ref)


@pytest.mark.parametrize("kv_dtype", ["bf16", "fp8"])
@pytest.mark.parametrize("page_size", [832, 1664])
def test_tp8_actual_40_rows(device, monkeypatch, kv_dtype, page_size):
    monkeypatch.delenv("DEEPKLOX_QSA_DECODE", raising=False)
    host = make_inputs(
        requests=10, query_len=4, ctx_len=32768, width=2051,
        page_size=page_size, invalid=False,
    )
    data, ref, kwargs = prepare(host, device, kv_dtype)
    check(call(data, **kwargs), ref)


@pytest.mark.parametrize("kv_dtype", ["bf16", "fp8"])
@pytest.mark.parametrize("config", ["prefill", "1x8", "2x4"])
def test_tp8_graph_changed_inputs(device, monkeypatch, kv_dtype, config):
    monkeypatch.setenv("DEEPKLOX_QSA_DECODE", config)
    data, ref, kwargs = prepare(make_inputs(page_size=1664), device, kv_dtype)
    out = torch.empty_like(data.q)
    # Warm allocations before capture; keep inputs/output addresses fixed.
    for _ in range(3):
        call(data, out=out, **kwargs)
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        call(data, out=out, **kwargs)
    for _ in range(3):
        data.q.neg_()
        ref.q = -ref.q
        graph.replay()
        check(out, ref)


@pytest.mark.parametrize("config", ["prefill", "2x4"])
def test_tp8_custom_scale_and_zero_rows(device, monkeypatch, config):
    monkeypatch.setenv("DEEPKLOX_QSA_DECODE", config)
    host = make_inputs(page_size=7)
    data = to_device(host, device)
    check(call(data, sm_scale=.05), host, sm_scale=.05)
    data.q = data.q[:0]
    data.logical_indices = data.logical_indices[:0]
    data.token_to_req = data.token_to_req[:0]
    assert call(data).shape == (0, 3, HEAD_DIM)


@pytest.mark.parametrize("kv_dtype", ["bf16", "fp8"])
@pytest.mark.parametrize("config", ["1x8", "2x4"])
def test_tp8_reconstructed_rank_slices(device, monkeypatch, kv_dtype, config):
    """Eight local slices reproduce global24Q/2KV with KV rank map0000/1111.

    All eight simulated ranks execute on the current card. Their Q/K/V views
    share one global input allocation and identical selection/page metadata.
    """
    monkeypatch.setenv("DEEPKLOX_QSA_DECODE", config)
    host = make_inputs(page_size=832, kv_heads=2)
    gen = torch.Generator(device="cpu").manual_seed(17)
    host.q = torch.randn(host.rows, 24, HEAD_DIM, generator=gen).to(torch.bfloat16)
    data, reference, kwargs = prepare(host, device, kv_dtype)
    ranks, outputs = [], []
    for rank in range(8):
        local = copy.copy(data)
        local.q = data.q[:, rank * 3:(rank + 1) * 3]
        kv_head = rank // 4
        local.k_cache = data.k_cache[:, :, kv_head:kv_head + 1]
        local.v_cache = data.v_cache[:, :, kv_head:kv_head + 1]
        ranks.append(local)
        outputs.append(torch.empty_like(local.q))

    def run():
        for local, out in zip(ranks, outputs):
            call(local, out=out, **kwargs)

    run()
    check(torch.cat(outputs, dim=1), reference)
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        run()
    for _ in range(3):
        data.q.neg_()
        reference.q = -reference.q
        graph.replay()
        check(torch.cat(outputs, dim=1), reference)
