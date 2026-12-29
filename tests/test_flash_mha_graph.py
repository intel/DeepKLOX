# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""XE3 MHA forward under XPU graph capture.

Every supported feature is captured once; before each replay its inputs, descales and metadata
(page table rows, varlen boundaries with the same totals and maxima) are rewritten in place, and
the replay must match an eager run on the same tensors bit-exactly.
"""

import pytest
import torch

from deepklox import flash_attn_varlen_func, flash_attn_with_kvcache
from deepklox.flash_attn_interface import _flash_attn_forward

from .mha_test_utils import (
    D256_VARLEN_GQA_CASE,
    MIXED_CAUSAL_LARGE_Q_SHAPE,
    MIXED_CAUSAL_LARGE_Q_VARLEN_CASE,
    QuantizedMha,
    hnd_copy,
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
        "head_size": [64, 72, 128, 512],
    },
}

CI_SCOPE_PARAMS = {
    "default": {
        "kind": ["bf16", "fp8_e4m3"],
        "head_size": [128],
    },
}

ACTIVE_SCOPE_PARAMS = get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS)

pytestmark = [
    pytest.mark.skipif(not is_xe3(), reason="XE3 MHA tests are XE3-only."),
    pytest.mark.skipif(
        not hasattr(torch.xpu, "XPUGraph"), reason="torch.xpu graph capture unavailable"
    ),
]


def _cumulative(lens):
    return torch.tensor([0] + torch.tensor(lens).cumsum(0).tolist(), dtype=torch.int32)


def _roll_rows(table):
    def update():
        table.copy_(table.roll(1, dims=0))

    return update


def _roll_lens(cu, lens, table=None, seqused=None):
    # Rolls the per-sequence lengths (and their page-table rows) together: the totals and the
    # maximum the launch was sized with stay the same. With seqused, the per-sequence lengths
    # buffer is rewritten instead of (or besides) the cumulative one.
    lens = list(lens)

    def update():
        lens.insert(0, lens.pop())
        if cu is not None:
            cu.copy_(_cumulative(lens))
        if seqused is not None:
            seqused.copy_(torch.tensor(lens, dtype=torch.int32))
        if table is not None:
            table.copy_(table.roll(1, dims=0))

    return update


def _decode_fixed(kind, head_size, query_len, num_splits):
    batch, hq, hk, kv_len, page_size = 3, 16, 2, 777, 256
    if query_len > 1 and head_size == 64:
        # Wrong results in the same cases on SYCL-TLA.
        pytest.skip("hdim64 decode with multi-token BLHD Q and GQA is incorrect")
    causal = query_len > 1
    data = QuantizedMha(
        kind,
        torch.randn(batch, query_len, hq, head_size) / 5,
        torch.randn(batch, kv_len, hk, head_size) / 5,
        torch.randn(batch, kv_len, hk, head_size) / 5,
    )
    k_cache, v_cache, table = pack_paged_kv(
        data.k.reshape(-1, hk, data.k.shape[-1]),
        data.v.reshape(-1, hk, data.v.shape[-1]),
        [kv_len] * batch,
        page_size=page_size,
    )
    out = torch.empty(batch, query_len, hq, head_size, dtype=torch.bfloat16)

    def run():
        _flash_attn_forward(
            data.q,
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
        return out

    return run, data, (data.q, k_cache, v_cache), [_roll_rows(table)]


def _decode_varlen_run(data, head_size, k_cache, v_cache, table, kv_lens, direct):
    # direct: per-sequence lengths (cache_seqlens) read by the kernel instead of cumulative ones.
    batch, hq = data.q.shape[:2]
    cu_q = _cumulative([1] * batch).to("xpu")
    out = torch.empty(batch, hq, head_size, dtype=torch.bfloat16)
    if direct:
        seqused = torch.tensor(kv_lens, dtype=torch.int32).to("xpu")

        def run():
            flash_attn_with_kvcache(
                data.q,
                k_cache,
                v_cache,
                out=out,
                cache_seqlens=seqused,
                page_table=table,
                cu_seqlens_q=cu_q,
                max_seqlen_q=1,
                max_seqlen_k=max(kv_lens),
                softmax_scale=head_size**-0.5,
                **data.kwargs,
            )
            return out

        update = _roll_lens(None, kv_lens, table, seqused)
    else:
        cu_k = _cumulative(kv_lens).to("xpu")

        def run():
            flash_attn_varlen_func(
                data.q,
                k_cache,
                v_cache,
                cu_q,
                cu_k,
                1,
                max(kv_lens),
                softmax_scale=head_size**-0.5,
                out=out,
                block_table=table,
                **data.kwargs,
            )
            return out

        update = _roll_lens(cu_k, kv_lens, table)

    return run, data, (data.q, k_cache, v_cache), [update]


def _decode_varlen(kind, head_size, kv_layout="hnd", direct=False):
    hq, hk, page_size = 16, 2, 256
    kv_lens = [128, 1000, 64, 5000, 3]
    batch = len(kv_lens)
    data = QuantizedMha(
        kind,
        torch.randn(batch, hq, head_size) / 5,
        torch.randn(sum(kv_lens), hk, head_size) / 5,
        torch.randn(sum(kv_lens), hk, head_size) / 5,
    )
    # Page pool (head-major or NHD pages): the varlen decode launch then reads no lengths on the host.
    pack = pack_paged_kv_hnd if kv_layout == "hnd" else pack_paged_kv
    k_cache, v_cache, table = pack(data.k, data.v, kv_lens, page_size)
    return _decode_varlen_run(data, head_size, k_cache, v_cache, table, kv_lens, direct)


def _decode_varlen_blhd_flat(kind, head_size, direct=False):
    # Eligible for the flattened-SLM BLHD decode kernel (full FP8, 4 KV heads, batch >= 16, KV >= 512,
    # NHD pages of 64 rows); with fewer work-groups than SMs it splits KV and uses its workspaces.
    if kind != "fp8_e4m3" or head_size != 128:
        pytest.skip("the flat decode kernel is full-FP8 hdim128 only")
    hq, hk, page_size = 32, 4, 64
    kv_lens = [512 + 61 * i for i in range(16)]
    batch = len(kv_lens)
    data = QuantizedMha(
        kind,
        torch.randn(batch, hq, head_size) / 5,
        torch.randn(sum(kv_lens), hk, head_size) / 5,
        torch.randn(sum(kv_lens), hk, head_size) / 5,
    )
    k_cache, v_cache, table = pack_paged_kv(data.k, data.v, kv_lens, page_size)
    return _decode_varlen_run(data, head_size, k_cache, v_cache, table, kv_lens, direct)


def _prefill_fixed(kind, head_size, paged, causal, shape=(3, 33, 200, 16, 2)):
    batch, query_len, kv_len, hq, hk = shape
    data = QuantizedMha(
        kind,
        torch.randn(batch, query_len, hq, head_size) / 5,
        torch.randn(batch, kv_len, hk, head_size) / 5,
        torch.randn(batch, kv_len, hk, head_size) / 5,
    )
    kv_args, updates = {}, []
    k_in, v_in = data.k, data.v
    if paged:
        k_in, v_in, table = pack_paged_kv(
            data.k.reshape(-1, hk, data.k.shape[-1]),
            data.v.reshape(-1, hk, data.v.shape[-1]),
            [kv_len] * batch,
            page_size=128,
        )
        kv_args["page_table"] = table
        updates.append(_roll_rows(table))
    out = torch.empty(batch, query_len, hq, head_size, dtype=torch.bfloat16)

    def run():
        _flash_attn_forward(
            data.q,
            k_in,
            v_in,
            out_=out,
            max_seqlen_q=query_len,
            max_seqlen_k=kv_len,
            causal=causal,
            softmax_scale=head_size**-0.5,
            **kv_args,
            **data.kwargs,
        )
        return out

    return run, data, (data.q, k_in, v_in), updates


def _prefill_varlen(kind, head_size, paged, causal, case=None):
    if case is not None:
        (hq, hk), (lens_q, lens_k) = case
    elif head_size == 256:
        (hq, hk), (lens_q, lens_k) = D256_VARLEN_GQA_CASE
    else:
        hq, hk = 32, 4
        lens_q, lens_k = [33, 100, 7], [200, 1000, 90]
    data = QuantizedMha(
        kind,
        torch.randn(sum(lens_q), hq, head_size) / 5,
        torch.randn(sum(lens_k), hk, head_size) / 5,
        torch.randn(sum(lens_k), hk, head_size) / 5,
    )
    cu_q = _cumulative(lens_q).to("xpu")
    cu_k = _cumulative(lens_k).to("xpu")
    kv_args, table = {}, None
    k_in, v_in = data.k, data.v
    if paged:
        k_in, v_in, table = pack_paged_kv(data.k, data.v, lens_k, page_size=128)
        kv_args["block_table"] = table
    out = torch.empty(sum(lens_q), hq, head_size, dtype=torch.bfloat16)

    def run():
        flash_attn_varlen_func(
            data.q,
            k_in,
            v_in,
            cu_q,
            cu_k,
            max(lens_q),
            max(lens_k),
            softmax_scale=head_size**-0.5,
            causal=causal,
            out=out,
            **kv_args,
            **data.kwargs,
        )
        return out

    updates = [_roll_lens(cu_q, lens_q), _roll_lens(cu_k, lens_k, table)]
    return run, data, (data.q, k_in, v_in), updates


def _prefill_varlen_hnd(kind, head_size):
    # One sequence is the only HND batch fixed strides can describe.
    hq, hk, len_q, len_k = 16, 2, 128, 512
    data = QuantizedMha(
        kind,
        torch.randn(len_q, hq, head_size) / 5,
        torch.randn(len_k, hk, head_size) / 5,
        torch.randn(len_k, hk, head_size) / 5,
    )
    q, k, v = (hnd_copy(x) for x in (data.q, data.k, data.v))
    out = torch.empty(hq, len_q, head_size, dtype=torch.bfloat16).transpose(0, 1)
    cu_q = torch.tensor([0, len_q], dtype=torch.int32, device="xpu")
    cu_k = torch.tensor([0, len_k], dtype=torch.int32, device="xpu")

    def run():
        flash_attn_varlen_func(
            q,
            k,
            v,
            cu_q,
            cu_k,
            len_q,
            len_k,
            softmax_scale=head_size**-0.5,
            causal=True,
            out=out,
            **data.kwargs,
        )
        return out

    return run, data, (q, k, v), []


FEATURES = {
    "decode_q1_direct": lambda kind, hd: _decode_fixed(kind, hd, 1, 1),
    "decode_q1_split_kv": lambda kind, hd: _decode_fixed(kind, hd, 1, 2),
    "decode_q4_causal": lambda kind, hd: _decode_fixed(kind, hd, 4, 1),
    "decode_varlen_hnd_pool": _decode_varlen,
    "decode_varlen_nhd_pages": lambda kind, hd: _decode_varlen(kind, hd, "nhd"),
    "decode_varlen_blhd_flat": _decode_varlen_blhd_flat,
    "decode_varlen_hnd_pool_seqused": lambda kind, hd: _decode_varlen(kind, hd, direct=True),
    "decode_varlen_blhd_flat_seqused": lambda kind, hd: _decode_varlen_blhd_flat(kind, hd, True),
    "prefill_dense": lambda kind, hd: _prefill_fixed(kind, hd, False, False),
    "prefill_dense_causal": lambda kind, hd: _prefill_fixed(kind, hd, False, True),
    "prefill_paged": lambda kind, hd: _prefill_fixed(kind, hd, True, False),
    "prefill_paged_causal": lambda kind, hd: _prefill_fixed(kind, hd, True, True),
    "prefill_varlen_dense": lambda kind, hd: _prefill_varlen(kind, hd, False, False),
    "prefill_varlen_dense_causal": lambda kind, hd: _prefill_varlen(
        kind, hd, False, True
    ),
    "prefill_varlen_paged": lambda kind, hd: _prefill_varlen(kind, hd, True, False),
    "prefill_varlen_paged_causal": lambda kind, hd: _prefill_varlen(
        kind, hd, True, True
    ),
    "prefill_varlen_hnd_causal": _prefill_varlen_hnd,
}

# Long prefill (batch, query_len, kv_len, hq, hk) that selects the monolithic vISA kernels for
# hdim128 FP8 E4M3 (and BF16 on CRI SKU1) and hdim256 BF16, which launch a zebin-patched kernel
# when the patch applies.
MONO_PREFILL_SHAPE = (2, 4096, 4096, 16, 2)
MONO_FEATURES = {
    "prefill_mono_dense": lambda kind, hd: _prefill_fixed(
        kind, hd, False, False, MONO_PREFILL_SHAPE
    ),
    "prefill_mono_paged_causal": lambda kind, hd: _prefill_fixed(
        kind, hd, True, True, MONO_PREFILL_SHAPE
    ),
}
FEATURES.update(MONO_FEATURES)

# Causal mixed-format hdim128 prefill with the 256-row Q tile.
MIXED_CAUSAL_LARGE_Q_FEATURES = {
    "prefill_dense_causal_large_q": lambda kind, hd: _prefill_fixed(
        kind, hd, False, True, MIXED_CAUSAL_LARGE_Q_SHAPE
    ),
    "prefill_paged_causal_large_q": lambda kind, hd: _prefill_fixed(
        kind, hd, True, True, MIXED_CAUSAL_LARGE_Q_SHAPE
    ),
    "prefill_varlen_dense_causal_large_q": lambda kind, hd: _prefill_varlen(
        kind, hd, False, True, MIXED_CAUSAL_LARGE_Q_VARLEN_CASE
    ),
    "prefill_varlen_paged_causal_large_q": lambda kind, hd: _prefill_varlen(
        kind, hd, True, True, MIXED_CAUSAL_LARGE_Q_VARLEN_CASE
    ),
}


def _check_graph_replay(kind, head_size, feature, factory):
    skip_if_head_dim_unsupported(kind, head_size, varlen="varlen" in feature,
                                 num_splits=2 if "split_kv" in feature else 1,
                                 seqused_k=feature.endswith("_seqused"))
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(0)
    run, data, tensors, updates = factory(kind, head_size)

    side = torch.xpu.Stream()
    side.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(side), skip_if_page_size_unsupported():
        run()
    torch.xpu.current_stream().wait_stream(side)

    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph, stream=side):
        static_out = run()

    for step in range(3):
        # The captured kernels must read inputs, descales and metadata at replay time.
        factor = 0.5 if step % 2 else -0.75
        for x in tensors:
            if x.dtype == torch.float4_e2m1fn_x2:
                # Negate both packed E2M1 values (sign bits 3 and 7).
                x.view(torch.uint8).bitwise_xor_(0x88)
            else:
                x.copy_((x.float() * factor).to(x.dtype))
        for scale in data.kwargs.values():
            scale.mul_(1.25)
        for update in updates:
            update()
        graph.replay()
        torch.xpu.synchronize()
        got = static_out.clone()
        expected = run().clone()
        torch.testing.assert_close(got, expected, atol=0.0, rtol=0.0)
    torch.xpu.empty_cache()


@pytest.mark.parametrize(
    "head_size,feature",
    [
        (head_size, feature)
        for head_size in ACTIVE_SCOPE_PARAMS["head_size"]
        for feature in FEATURES
        if not feature.startswith("decode_varlen_blhd_flat")
        and feature not in MONO_FEATURES
    ]
    + [
        pytest.param(128, feature, id=feature)
        for feature in ("decode_varlen_blhd_flat", "decode_varlen_blhd_flat_seqused")
    ]
    + [pytest.param(128, feature, id=feature) for feature in MONO_FEATURES]
    + [pytest.param(256, "prefill_mono_paged_causal", id="prefill_mono_d256_paged_causal")]
    + [pytest.param(256, "prefill_varlen_paged_causal", id="prefill_varlen_d256_gqa")],
)
@pytest.mark.parametrize("kind", ACTIVE_SCOPE_PARAMS["kind"])
@torch.inference_mode()
def test_flash_mha_graph_replay(kind, head_size, feature):
    _check_graph_replay(kind, head_size, feature, FEATURES[feature])


@pytest.mark.parametrize("feature", MIXED_CAUSAL_LARGE_Q_FEATURES)
@pytest.mark.parametrize("kind", ["fp16q_fp8kv", "bf16q_fp8kv"])
@torch.inference_mode()
def test_flash_mha_graph_replay_mixed_causal_large_q(kind, feature):
    if kind == "bf16q_fp8kv" and "varlen" in feature:
        pytest.skip("bf16 Q with fp8 K/V has no varlen prefill format")
    _check_graph_replay(kind, 128, feature, MIXED_CAUSAL_LARGE_Q_FEATURES[feature])


@torch.inference_mode()
def test_flash_mha_graph_replay_kv_dequant_prepass():
    # FP16 Q / FP8 K/V with max query length > 1024 selects the KV dequant pre-pass.
    kind, head_size, hq, hk = "fp16q_fp8kv", 128, 8, 2
    skip_if_head_dim_unsupported(kind, head_size, varlen=True)
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(0)
    lens_q, lens_k = [1100, 64, 1030], [1129, 193, 1065]
    data = QuantizedMha(
        kind,
        torch.randn(sum(lens_q), hq, head_size) / 5,
        torch.randn(sum(lens_k), hk, head_size) / 5,
        torch.randn(sum(lens_k), hk, head_size) / 5,
    )
    cu_q = _cumulative(lens_q).to("xpu")
    cu_k = _cumulative(lens_k).to("xpu")
    out = torch.empty(sum(lens_q), hq, head_size, dtype=torch.bfloat16)
    max_q, max_k = max(lens_q), max(lens_k)

    def run():
        flash_attn_varlen_func(
            data.q,
            data.k,
            data.v,
            cu_q,
            cu_k,
            max_q,
            max_k,
            softmax_scale=head_size**-0.5,
            out=out,
            **data.kwargs,
        )
        return out

    side = torch.xpu.Stream()
    side.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(side):
        run()
    torch.xpu.current_stream().wait_stream(side)

    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph, stream=side):
        static_out = run()

    for step in range(3):
        factor = 0.5 if step % 2 else -0.75
        for x in (data.q, data.k, data.v):
            x.copy_((x.float() * factor).to(x.dtype))
        data.kwargs["k_descale"].mul_(1.25)
        data.kwargs["v_descale"].mul_(0.8)
        # Ragged lengths move between sequences; totals and maxima stay as captured.
        lens_q.insert(0, lens_q.pop())
        lens_k.insert(0, lens_k.pop())
        cu_q.copy_(_cumulative(lens_q))
        cu_k.copy_(_cumulative(lens_k))
        side.wait_stream(torch.xpu.current_stream())
        with torch.xpu.stream(side):
            graph.replay()
        torch.xpu.synchronize()
        expected = mha_varlen_ref(
            data.q.float().cpu(),
            (data.k.float() * data.kwargs["k_descale"]).cpu(),
            (data.v.float() * data.kwargs["v_descale"]).cpu(),
            _cumulative(lens_q).tolist(),
            _cumulative(lens_k).tolist(),
            False,
            data.intermediate_dtype,
        )
        torch.testing.assert_close(
            static_out.float().cpu(), expected, atol=data.atol, rtol=data.rtol
        )
    torch.xpu.empty_cache()
