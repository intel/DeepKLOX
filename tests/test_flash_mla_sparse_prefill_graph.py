# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Sparse MLA fused prefill under XPU graph capture.

The 64-head prefill shapes reach the B_H=64 fused kernel, whose head-block
choice and scratch-slot mapping depend on the shape. Before each replay the
query, indices and lengths are rewritten in place; the replay must match an
eager run on the same tensors bit-exactly.
"""

import pytest
import torch

from .test_flash_mla_sparse_decode_fp8 import (
    D_V,
    V41_D_QK,
    _make_logical_kv,
    _pack_sparse_fp8_kv_deepseek_v41,
    _pack_sparse_mxfp4_kv_deepseek_v41,
)


def _is_xe3p() -> bool:
    if not hasattr(torch, "xpu") or not torch.xpu.is_available():
        return False
    from deepklox import _C

    return bool(_C.is_xe3p())


pytestmark = [
    pytest.mark.skipif(
        not _is_xe3p(), reason="sparse MLA prefill requires an Xe3P device"
    ),
    pytest.mark.skipif(
        not hasattr(torch.xpu, "XPUGraph"), reason="torch.xpu graph capture unavailable"
    ),
]

S_Q = 96  # enough query rows for the direct (non-SplitKV) prefill kernel


def _roll(*tensors):
    def update():
        for t in tensors:
            t.copy_(t.roll(1, dims=0))

    return update


def _bf16(h_q):
    from deepklox import flash_mla_sparse_fwd

    s_kv, topk = 1024 + 2048, 512 + 128
    q = torch.randn((S_Q, h_q, 512), dtype=torch.bfloat16)
    kv = torch.randn((s_kv, 1, 512), dtype=torch.bfloat16)
    indices = (
        torch.stack([torch.randperm(s_kv)[:topk] for _ in range(S_Q)])
        .to(torch.int32)
        .view(S_Q, 1, topk)
    )
    indices[::5, :, :3] = -1
    indices[1::7, :, 3:5] = s_kv
    topk_length = torch.randint(topk // 2, topk + 1, (S_Q,), dtype=torch.int32)
    attn_sink = torch.randn((h_q,), dtype=torch.float32)
    out = torch.empty((S_Q, h_q, 512), dtype=torch.bfloat16)

    def run():
        flash_mla_sparse_fwd(
            q,
            kv,
            indices,
            512**-0.5,
            d_v=512,
            attn_sink=attn_sink,
            topk_length=topk_length,
            out=out,
            return_softmax_lse=False,
        )
        return out

    return run, (q,), [_roll(indices, topk_length)]


def _v41(h_q, extra_fmt):
    from deepklox import flash_mla_with_kvcache

    block_size, num_blocks, extra_num_blocks = 64, 32, 16
    topk, extra_topk = 128, 512
    q = torch.randn((1, S_Q, h_q, V41_D_QK), dtype=torch.bfloat16) * 0.5
    packed_kv, _ = _pack_sparse_fp8_kv_deepseek_v41(
        _make_logical_kv((num_blocks, block_size, 1, V41_D_QK), "v41", "xpu")
    )
    logical_extra = _make_logical_kv(
        (extra_num_blocks, block_size, 1, V41_D_QK), "v41", "xpu"
    )
    pack_extra = (
        _pack_sparse_mxfp4_kv_deepseek_v41
        if extra_fmt == "mxfp4"
        else _pack_sparse_fp8_kv_deepseek_v41
    )
    packed_extra, _ = pack_extra(logical_extra)
    n_main, n_extra = num_blocks * block_size, extra_num_blocks * block_size
    indices = torch.randint(0, n_main, (1, S_Q, topk), dtype=torch.int32)
    extra_indices = torch.randint(0, n_extra, (1, S_Q, extra_topk), dtype=torch.int32)
    indices[:, ::5, :2] = -1
    extra_indices[:, 1::7, 2:4] = n_extra
    # Per-token rows are rolled along the query dimension between replays.
    indices_rows, extra_rows = (
        indices.view(S_Q, topk),
        extra_indices.view(S_Q, extra_topk),
    )
    topk_length = torch.tensor([topk - 7], dtype=torch.int32)
    extra_topk_length = torch.tensor([extra_topk - 50], dtype=torch.int32)
    attn_sink = torch.randn((h_q,), dtype=torch.float32) * 0.25
    out = torch.empty((1, S_Q, h_q, D_V), dtype=torch.bfloat16)

    def run():
        flash_mla_with_kvcache(
            q,
            packed_kv,
            None,
            None,
            D_V,
            out=out,
            softmax_scale=V41_D_QK**-0.5,
            is_fp8_kvcache=True,
            indices=indices,
            attn_sink=attn_sink,
            extra_k_cache=packed_extra,
            extra_indices_in_kvcache=extra_indices,
            topk_length=topk_length,
            extra_topk_length=extra_topk_length,
            is_prefill=True,
        )
        return out

    def shrink_lengths():
        topk_length.sub_(1)
        extra_topk_length.sub_(3)

    return run, (q,), [_roll(indices_rows, extra_rows), shrink_lengths]


def _v41_splitk(b, topk, extra_topk, is_prefill):
    from deepklox import flash_mla_with_kvcache

    block_size, num_blocks, extra_num_blocks = 64, 64, 32
    h_q = 64
    q_shape = (1, b, h_q, V41_D_QK) if is_prefill else (b, 1, h_q, V41_D_QK)
    idx_shape = (1, b, topk) if is_prefill else (b, 1, topk)
    q = torch.randn(q_shape, dtype=torch.bfloat16) * 0.5
    packed_kv, _ = _pack_sparse_fp8_kv_deepseek_v41(
        _make_logical_kv((num_blocks, block_size, 1, V41_D_QK), "v41", "xpu")
    )
    n_main = num_blocks * block_size
    indices = torch.randint(0, n_main, idx_shape, dtype=torch.int32)
    indices[..., :2] = -1

    packed_extra = extra_indices = extra_topk_length = None
    if extra_topk > 0:
        packed_extra, _ = _pack_sparse_fp8_kv_deepseek_v41(
            _make_logical_kv((extra_num_blocks, block_size, 1, V41_D_QK), "v41", "xpu")
        )
        n_extra = extra_num_blocks * block_size
        xidx_shape = (1, b, extra_topk) if is_prefill else (b, 1, extra_topk)
        extra_indices = torch.randint(0, n_extra, xidx_shape, dtype=torch.int32)
        extra_indices[..., 2:4] = n_extra

    len_b = 1 if is_prefill else b
    topk_length = torch.full((len_b,), topk - 7, dtype=torch.int32)
    if extra_topk > 0:
        extra_topk_length = torch.full((len_b,), extra_topk - 35, dtype=torch.int32)
    attn_sink = torch.randn((h_q,), dtype=torch.float32) * 0.25
    out = torch.empty(
        (1, b, h_q, D_V) if is_prefill else (b, 1, h_q, D_V),
        dtype=torch.bfloat16,
    )

    def run():
        flash_mla_with_kvcache(
            q,
            packed_kv,
            None,
            None,
            D_V,
            out=out,
            softmax_scale=V41_D_QK**-0.5,
            is_fp8_kvcache=True,
            indices=indices,
            attn_sink=attn_sink,
            extra_k_cache=packed_extra,
            extra_indices_in_kvcache=extra_indices,
            topk_length=topk_length,
            extra_topk_length=extra_topk_length,
            is_prefill=is_prefill,
        )
        return out

    def shrink_lengths():
        topk_length.sub_(5)
        if extra_topk_length is not None:
            extra_topk_length.sub_(17)

    roll_targets = [indices.view(b, topk)]
    if extra_indices is not None:
        roll_targets.append(extra_indices.view(b, extra_topk))
    return run, (q,), [_roll(*roll_targets), shrink_lengths]


FEATURES = {
    "bf16_h64": lambda: _bf16(64),
    "bf16_h128": lambda: _bf16(128),
    "v41_mxfp8_h64": lambda: _v41(64, "fp8"),
    "v41_mxfp4_h64": lambda: _v41(64, "mxfp4"),
    "v41_mxfp8_h16": lambda: _v41(16, "fp8"),
    "v41_mxfp8_h64_splitk_decode_b1": lambda: _v41_splitk(1, 128, 512, False),
    "v41_mxfp8_h64_splitk_decode_b4_k2048": lambda: _v41_splitk(4, 2048, 0, False),
    "v41_mxfp8_h64_splitk_prefill_b2": lambda: _v41_splitk(2, 128, 512, True),
}


@pytest.mark.parametrize("feature", list(FEATURES))
@torch.inference_mode()
def test_flash_mla_sparse_prefill_graph_replay(feature):
    torch.set_default_device("xpu")
    torch.manual_seed(0)
    run, tensors, updates = FEATURES[feature]()

    side = torch.xpu.Stream()
    side.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(side):
        run()
    torch.xpu.current_stream().wait_stream(side)

    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph, stream=side):
        static_out = run()

    for step in range(3):
        # The captured kernels must read the query, indices and lengths at replay time.
        factor = 0.5 if step % 2 else -0.75
        for x in tensors:
            x.copy_((x.float() * factor).to(x.dtype))
        for update in updates:
            update()
        graph.replay()
        torch.xpu.synchronize()
        got = static_out.clone()
        expected = run().clone()
        torch.testing.assert_close(got, expected, atol=0.0, rtol=0.0)
        if feature == "v41_mxfp8_h64_splitk_decode_b4_k2048":
            # Repeat with fixed inputs to catch intermittent multi-tile scale errors.
            for _ in range(32):
                graph.replay()
                torch.testing.assert_close(static_out, expected, atol=0.0, rtol=0.0)
    torch.set_default_device("cpu")
    torch.xpu.empty_cache()
