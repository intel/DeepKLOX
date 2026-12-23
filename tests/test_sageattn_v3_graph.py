# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""SageAttention V3 pure-MXFP4 under XPU graph capture.

The K/V length selects the kernels: one launch below 512 keys, the fixed-max
pass from 512 keys, and its two-panel trips from 1024 keys where
DEEPKLOX_SAGE_V3_PAIR enables them. Each case is captured once; before every
replay Q, K and V are rewritten in place, and the replay must match an eager
run on the same tensors bit-exactly.
"""

import pytest
import torch

from deepklox import sageattn_v3
from deepklox.sageattn_interface import _HAS_V3_PURE, _is_cri

pytestmark = pytest.mark.skipif(
    not (torch.xpu.is_available() and _is_cri() and _HAS_V3_PURE),
    reason="SageAttention V3 pure requires a CRI build with "
    "DEEPKLOX_SAGEATTN_V3=1",
)


@pytest.mark.parametrize("return_lse", [False, True])
@pytest.mark.parametrize("pair", ["0", "1"])
@pytest.mark.parametrize("seq_kv", [448, 512, 576, 1024, 1088])
@torch.inference_mode()
def test_sageattn_v3_graph_replay(seq_kv, pair, return_lse, monkeypatch):
    monkeypatch.setenv("DEEPKLOX_SAGE_V3_PAIR", pair)
    torch.manual_seed(seq_kv)
    q = torch.randn(1, 2, 200, 128, dtype=torch.bfloat16, device="xpu")
    k = torch.randn(1, 2, seq_kv, 128, dtype=torch.bfloat16, device="xpu")
    v = torch.randn(1, 2, seq_kv, 128, dtype=torch.bfloat16, device="xpu")

    def run():
        result = sageattn_v3(q, k, v, return_lse=return_lse, bf16_scores=True)
        return result if return_lse else (result,)

    side = torch.xpu.Stream()
    side.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(side):
        run()
    torch.xpu.current_stream().wait_stream(side)

    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph, stream=side):
        static_out = run()

    for step in range(3):
        # The captured kernels must read the operands at replay time.
        factor = 0.5 if step % 2 else -0.75
        for x in (q, k, v):
            x.copy_((x.float() * factor).to(x.dtype))
        graph.replay()
        torch.xpu.synchronize()
        got = [t.clone() for t in static_out]
        expected = run()
        for g, e in zip(got, expected):
            torch.testing.assert_close(g, e, atol=0.0, rtol=0.0)
    torch.xpu.empty_cache()


@pytest.mark.parametrize("return_lse", [False, True])
@torch.inference_mode()
def test_sageattn_v3_graph_replay_folded(return_lse):
    # Past 16384 keys the fused call runs the folded passes, whose recompute lists depend on the data: the
    # replays widen and narrow the scores (factor 2.5 sends most rows to the second pass).
    torch.manual_seed(17000)
    q0 = torch.randn(1, 2, 300, 128, dtype=torch.bfloat16, device="xpu")
    k0 = torch.randn(1, 2, 17000, 128, dtype=torch.bfloat16, device="xpu")
    v0 = torch.randn(1, 2, 17000, 128, dtype=torch.bfloat16, device="xpu")
    q, k, v = q0.clone(), k0.clone(), v0.clone()

    def run():
        result = sageattn_v3(q, k, v, return_lse=return_lse, bf16_scores=True)
        return result if return_lse else (result,)

    side = torch.xpu.Stream()
    side.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(side):
        run()
    torch.xpu.current_stream().wait_stream(side)

    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph, stream=side):
        static_out = run()

    for factor in (2.5, 1.0, 0.5):
        for x, x0 in ((q, q0), (k, k0)):
            x.copy_((x0.float() * factor).to(x.dtype))
        graph.replay()
        torch.xpu.synchronize()
        got = [t.clone() for t in static_out]
        expected = run()
        for g, e in zip(got, expected):
            torch.testing.assert_close(g, e, atol=0.0, rtol=0.0)
    torch.xpu.empty_cache()
