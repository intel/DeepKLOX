# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""GLM-5.3 MoE block (decode) in one MegaMOE call, against a torch reference.

GLM-5.3: H 6144, 256 routed experts top-8 with moe_intermediate_size 2048 and one shared expert of the same
size; sigmoid scores plus e_score_correction_bias select the experts, the weights are the unbiased scores
renormalized and scaled by routed_scaling_factor 2.5. Routed and shared experts are MXFP4 (W4A4); the fused
norm before the block writes x as BF16 (router) and as MXFP4 (experts). Per rank, TP splits both intermediate
sizes; all 256 experts are on every rank, the shared expert is a buffer of its own.

Reference, in torch: fp32 router GEMM, sigmoid + bias top-8, dequantized MXFP4 weights in float64 on the CPU,
the activation re-quantized as the kernel does. The shared expert is one more expert of weight 1.
"""

import pytest
import torch

import deepklox
from deepklox import _C

from .mha_test_utils import is_xe3
from .test_megamoe import mxfp4_quant, reference

pytestmark = pytest.mark.skipif(
    not (is_xe3() and hasattr(_C, "megamoe_decode")),
    reason="megamoe_decode requires a CRI build with the moe kernel group",
)

DEV = "xpu"
H, E, TOP_K, I_ALL = 6144, 256, 8, 2048
SCALE = 2.5
TPS = [4, 8]
MS = [1, 2, 4, 8, 16]
# An MXFP4 code can flip at a rounding boundary.
TOL = 1e-2


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


@pytest.fixture(scope="module", params=TPS, ids=lambda tp: f"tp{tp}")
def layer(request):
    """One rank's weights of a GLM-5.3 MoE layer, random."""
    tp = request.param
    inter = I_ALL // tp
    g = torch.Generator(device=DEV).manual_seed(53 + tp)

    def codes(shape, lo, hi):
        return torch.randint(lo, hi, shape, dtype=torch.uint8, device=DEV, generator=g)

    # The routed experts and the shared expert (the last entry of the raw tensors).
    w13 = codes((E + 1, 2 * inter, H // 2), 0, 256)
    s13 = codes((E + 1, 2 * inter, H // 32), 118, 126)
    w2 = codes((E + 1, H, inter // 2), 0, 256)
    s2 = codes((E + 1, H, inter // 32), 120, 128)
    yield dict(
        raw=(w13, s13, w2, s2),
        packed=(
            deepklox.prepack_moe_weights_xe3(w13[:E]),
            s13[:E],
            deepklox.prepack_moe_weights_xe3(w2[:E]),
            s2[:E],
        ),
        shared=deepklox.megamoe_pack_shared_expert(
            w13[E], s13[E], w2[E], s2[E], s13[:E], s2[:E]
        ),
        router=(torch.randn(E, H, device=DEV, generator=g) * 0.04).to(torch.bfloat16),
        bias=torch.rand(E, device=DEV, generator=g) * 0.1,
    )
    torch.xpu.empty_cache()


def block_reference(x, L):
    """Per-rank output of the block: routed experts by the sigmoid router, plus the shared expert."""
    w13, s13, w2, s2 = L["raw"]
    scores = torch.sigmoid(x.float() @ L["router"].float().T)
    ids = (scores + L["bias"]).topk(TOP_K, dim=1).indices
    picked = scores.gather(1, ids)
    wts = picked / picked.sum(1, keepdim=True) * SCALE
    m = x.shape[0]
    ids = torch.cat([ids, torch.full((m, 1), E, device=DEV)], 1).int()
    wts = torch.cat([wts, torch.ones(m, 1, device=DEV)], 1)
    return reference(x, ids, wts, w13, s13, w2, s2).to(torch.bfloat16)


@pytest.mark.parametrize("m", MS)
def test_glm53_block_megamoe(layer, m):
    """Router, routed and shared experts of the block in one MegaMOE call match the torch reference."""
    L = layer
    g = torch.Generator(device=DEV).manual_seed(1000 + m)
    x = (torch.randn(m, H, device=DEV, generator=g) * 0.5).to(torch.bfloat16)
    xq, xs = mxfp4_quant(x)
    ws = deepklox.megamoe_workspace(DEV, H)
    w13, s13, w2, s2 = L["packed"]
    out = deepklox.megamoe_decode(
        xq,
        w13,
        s13,
        w2,
        s2,
        ws,
        x_scale=xs,
        router_x=x,
        router_weight=L["router"],
        router_bias=L["bias"],
        routed_scaling_factor=SCALE,
        shared_mod=1,
        shared_expert=L["shared"],
    )
    assert rel(out, block_reference(x, L)) < TOL
