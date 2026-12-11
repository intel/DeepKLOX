# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""DeepSeek-V4.1 Q RoPE + KV RoPE + MXFP8 cache insert (apply_q_norm=False).

The pure PyTorch reference mirrors the kernel arithmetic (fp32 GPT-J RoPE
without FMA, bf16 rounding, power-of-2 block scale, fp32 -> fp16 -> e4m3),
so q_out and the paged cache are compared bit-exactly.
"""

from __future__ import annotations

import pytest
import torch

import deepklox

from .utils import get_scope_params


def _is_xe3p() -> bool:
    return torch.xpu.is_available() and bool(deepklox._C.is_xe3p())


pytestmark = [
    pytest.mark.skipif(not _is_xe3p(), reason="requires an Xe3P (CRI) device"),
    pytest.mark.skipif(
        not hasattr(deepklox._C, "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert"),
        reason="requires DEEPKLOX_ENABLED_KERNELS including norm",
    ),
]

DEVICE = torch.device("xpu")
HEAD_DIM = 512
ROPE_DIM = 64
NOPE_DIM = HEAD_DIM - ROPE_DIM
QBLOCK = 32
NUM_QBLOCKS = HEAD_DIM // QBLOCK
# V4.1 cache record per token: [512 B e4m3 data][16 B e8m0 scales].
RECORD_BYTES = HEAD_DIM + NUM_QBLOCKS
CACHE_BLOCK = 32
MAX_POS = 4096
FP8_MAX = 448.0

_SHAPES = get_scope_params(
    {
        "default": [
            (1, 16, 16),
            (8, 16, 16),
            (8, 64, 64),
            (33, 16, 20),
            (64, 64, 64),
            (512, 16, 16),
            (2048, 16, 16),
            (2048, 64, 64),
        ]
    },
    {"default": [(1, 16, 16), (8, 16, 20), (64, 64, 64), (2048, 16, 16)]},
)


def _rope_gptj(x: torch.Tensor, pos: torch.Tensor, cs: torch.Tensor) -> torch.Tensor:
    """x: [..., T, ROPE_DIM] bf16 viewed per token on dim -2; returns bf16."""
    v = x.float()
    v0, v1 = v[..., 0::2], v[..., 1::2]
    c = cs[pos, : ROPE_DIM // 2]
    s = cs[pos, ROPE_DIM // 2 :]
    if v.dim() == 3:
        c, s = c[:, None], s[:, None]
    r0 = v0 * c - v1 * s
    r1 = v0 * s + v1 * c
    return torch.stack((r0, r1), dim=-1).flatten(-2).to(torch.bfloat16)


def _mxfp8_blocks(x: torch.Tensor):
    """x: [T, 512] bf16 -> (fp8 bytes [T, 512], scale exponents [T, 16])."""
    v = x.float().view(-1, NUM_QBLOCKS, QBLOCK)
    amax = v.abs().amax(-1).clamp_min(1e-4)
    t = amax * torch.tensor(1.0 / FP8_MAX, dtype=torch.float32)
    bits = t.view(torch.int32)
    bits = torch.where((bits & 0x7FFFFF) != 0, (bits + 0x800000) & ~0x7FFFFF, bits)
    exp = bits >> 23
    inv_scale = ((254 - exp) << 23).view(torch.float32)
    q = (v * inv_scale[..., None]).clamp(-FP8_MAX, FP8_MAX)
    q = q.half().to(torch.float8_e4m3fn).view(torch.uint8)
    return q.view(-1, HEAD_DIM), exp.to(torch.uint8)


def _reference(q, kv, cache, slots, pos, cs, heads_padded, apply_q_rope):
    q, kv, cache, slots, pos, cs = (t.cpu() for t in (q, kv, cache, slots, pos, cs))
    T, H, _ = q.shape
    q_out = torch.zeros(T, heads_padded, HEAD_DIM, dtype=torch.bfloat16)
    q_out[:, :H] = q
    if apply_q_rope:
        q_out[:, :H, NOPE_DIM:] = _rope_gptj(q[..., NOPE_DIM:], pos, cs)
    kv_r = kv.clone()
    kv_r[:, NOPE_DIM:] = _rope_gptj(kv[:, NOPE_DIM:], pos[: kv.shape[0]], cs)
    data, scales = _mxfp8_blocks(kv_r)
    cache = cache.clone()
    for t in range(slots.shape[0]):
        s = int(slots[t])
        if s < 0:
            continue
        blk, off = divmod(s, CACHE_BLOCK)
        base = off * RECORD_BYTES
        cache[blk, base : base + HEAD_DIM] = data[t]
        cache[blk, base + HEAD_DIM : base + RECORD_BYTES] = scales[t]
    return q_out, cache


@pytest.mark.parametrize("apply_q_rope", [True, False])
@pytest.mark.parametrize("tokens,heads,heads_padded", _SHAPES)
@pytest.mark.parametrize("kv_range", ["randn", "wide"])
def test_qrope_kv_insert_mxfp8_bit_exact(
    tokens, heads, heads_padded, apply_q_rope, kv_range
):
    torch.manual_seed(tokens * 131 + heads)
    q = torch.randn(tokens, heads, HEAD_DIM, device=DEVICE).bfloat16() * 3
    kv = torch.randn(tokens, HEAD_DIM, device=DEVICE).bfloat16()
    if kv_range == "wide":
        kv = kv * torch.logspace(-3, 2, HEAD_DIM, device=DEVICE).bfloat16()
    kv[0, :QBLOCK] = 0  # all-zero block hits the 1e-4 scale floor
    cs = torch.randn(MAX_POS, ROPE_DIM, device=DEVICE)
    pos = torch.randint(0, MAX_POS, (tokens,), device=DEVICE)
    pos[0] = 0
    pos[-1] = MAX_POS - 1
    nblk = max(4, (tokens + CACHE_BLOCK - 1) // CACHE_BLOCK * 2)
    slots = torch.randperm(nblk * CACHE_BLOCK, device=DEVICE)[:tokens]
    slots[-1] = nblk * CACHE_BLOCK - 1  # last slot of the last cache block
    if tokens > 1:
        slots[tokens // 2] = -1  # padded token: no insert
    # Fewer insert tokens than Q tokens.
    n_insert = tokens - 1 if tokens > 2 else tokens
    slots = slots[:n_insert].contiguous()
    cache = torch.randint(
        0,
        256,
        (nblk, CACHE_BLOCK * RECORD_BYTES),
        device=DEVICE,
        dtype=torch.uint8,
    )
    ref_q, ref_cache = _reference(
        q, kv[:n_insert], cache, slots, pos, cs, heads_padded, apply_q_rope
    )
    q_out = deepklox.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
        q,
        kv,
        cache,
        slots,
        pos,
        cs,
        heads_padded,
        1e-6,
        CACHE_BLOCK,
        False,
        True,
        apply_q_rope,
        False,
    )
    torch.xpu.synchronize()
    assert q_out.shape == (tokens, heads_padded, HEAD_DIM)
    assert torch.equal(q_out.cpu().view(torch.int16), ref_q.view(torch.int16))
    assert torch.equal(cache.cpu(), ref_cache)


@pytest.mark.skipif(
    not hasattr(torch.xpu, "XPUGraph"), reason="torch.xpu graph capture unavailable"
)
@pytest.mark.parametrize("tokens,heads,heads_padded", [(33, 16, 20), (512, 64, 64)])
def test_qrope_kv_insert_mxfp8_graph_replay(tokens, heads, heads_padded):
    """Captured once, replayed after rewriting q, kv, positions, slots and the
    cache in place: every replay matches the reference on the new inputs."""
    torch.manual_seed(tokens + heads)
    nblk = max(4, (tokens + CACHE_BLOCK - 1) // CACHE_BLOCK * 2)
    q = torch.empty(tokens, heads, HEAD_DIM, device=DEVICE, dtype=torch.bfloat16)
    kv = torch.empty(tokens, HEAD_DIM, device=DEVICE, dtype=torch.bfloat16)
    pos = torch.empty(tokens, device=DEVICE, dtype=torch.int64)
    slots = torch.empty(tokens, device=DEVICE, dtype=torch.int64)
    cache = torch.empty(
        nblk, CACHE_BLOCK * RECORD_BYTES, device=DEVICE, dtype=torch.uint8
    )
    cs = torch.randn(MAX_POS, ROPE_DIM, device=DEVICE)

    def fill():
        q.copy_(torch.randn_like(q, dtype=torch.float32) * 3)
        kv.copy_(torch.randn_like(kv, dtype=torch.float32))
        pos.copy_(torch.randint(0, MAX_POS, (tokens,), device=DEVICE))
        slots.copy_(torch.randperm(nblk * CACHE_BLOCK, device=DEVICE)[:tokens])
        slots[tokens // 2] = -1
        cache.copy_(
            torch.randint(0, 256, cache.shape, device=DEVICE, dtype=torch.uint8)
        )

    def run():
        return deepklox.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
            q,
            kv,
            cache,
            slots,
            pos,
            cs,
            heads_padded,
            1e-6,
            CACHE_BLOCK,
            False,
            True,
            True,
            False,
        )

    fill()
    side = torch.xpu.Stream()
    side.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(side):
        run()
    torch.xpu.current_stream().wait_stream(side)
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph, stream=side):
        q_out = run()

    for _ in range(2):
        fill()
        ref_q, ref_cache = _reference(q, kv, cache, slots, pos, cs, heads_padded, True)
        graph.replay()
        torch.xpu.synchronize()
        assert torch.equal(q_out.cpu().view(torch.int16), ref_q.view(torch.int16))
        assert torch.equal(cache.cpu(), ref_cache)
