# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""moe_a_scale_desc / moe_pack_a_scales and swiglu_dynamic_quant's padded
scale output against moe_scales.pack_moe_scales_xe3 (the host packer, an
independent build of the same surface), and moe_gemm fed the device surface
against moe_gemm fed the host one."""

import pytest
import torch

from deepklox import _C, moe_a_scale_desc, moe_pack_a_scales
from deepklox.moe_scales import (
    pack_moe_scales_xe3,
    scale_a_block_elems,
    scale_a_max_elems,
)

from .test_moe_permute import _is_tensor_scale, _quant_gemm1, _quant_x, _rand_scale
from .utils import get_scope_params


def _available():
    if not (torch.xpu.is_available() and hasattr(_C, "moe_pack_a_scales")):
        return False
    return bool(_C.is_xe3p(0))


pytestmark = pytest.mark.skipif(
    not _available(),
    reason="moe_pack_a_scales requires an Xe3P XPU and the moe kernel group",
)

DEV = "xpu"
_E8M0 = torch.float8_e8m0fnu


def _counts(e, routing, total, seed):
    """int32 [e] counts summing to `total`."""
    g = torch.Generator().manual_seed(seed)
    if routing == "hot":
        c = torch.zeros(e, dtype=torch.long)
        c[3] = total
        return c.int()
    w = torch.rand(e, generator=g)
    if routing == "half_empty":
        w[1::2] = 0
    c = torch.floor(w / w.sum() * total).long()
    c[int(torch.argmax(w))] += total - int(c.sum())
    return c.int()


FULL_SCOPE_PARAMS = {
    "test_pack_matches_host_pack": {
        "m,extra,e,scale_k,routing,sdtype": [
            (1, 0, 8, 1, "random", torch.float32),
            (617, 0, 64, 7, "random", torch.float32),  # many counts not a multiple of 4
            (300, 0, 16, 3, "hot", torch.float32),  # one expert, the rest empty
            (300, 0, 16, 2, "half_empty", torch.float32),
            (200, 37, 16, 2, "random", torch.float32),  # rows past sum(m_counts) unread
            (617, 0, 64, 5, "random", torch.float16),  # int4 x int8 fp16 scales
            (617, 0, 64, 90, "random", _E8M0),  # MX, K = 2880
            (300, 0, 64, 0, "random", _E8M0),  # per-token fp8: 1-D, duplicated
            (300, 0, 64, 0, "random", torch.float32),  # int4 x int8 fp32, 1-D
            (128, 0, 1100, 2, "random", torch.float32),  # scan carry past 1024 experts
        ],
    },
    "swiglu": {"in_dtype": [torch.bfloat16, torch.float16]},
}
CI_SCOPE_PARAMS = {
    "test_pack_matches_host_pack": {
        "m,extra,e,scale_k,routing,sdtype": [
            (617, 0, 64, 7, "random", torch.float32),
            (300, 0, 16, 3, "hot", torch.float32),
            (617, 0, 64, 5, "random", torch.float16),
            (617, 0, 64, 90, "random", _E8M0),
            (300, 0, 64, 0, "random", _E8M0),
        ],
    },
    "swiglu": {"in_dtype": [torch.bfloat16]},
}


def _params(test_name, key):
    return get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS, test_name)[key]


def _ref(scale, m_counts, sks):
    """(host-packed A surface, descriptor) for grouped `scale` rows."""
    counts = m_counts.cpu().long()
    e = counts.numel()
    total = int(counts.sum())
    tensor = _is_tensor_scale(scale)
    rows = scale[:total]
    g = 64  # not fp8_block's 128 x 128, which pack_moe_scales_xe3 leaves unpadded
    b = torch.ones(e if tensor else (e, 1, sks), device=DEV).to(scale.dtype)
    ref_a, _ = pack_moe_scales_xe3(
        rows,
        b,
        m_counts,
        n=g,
        k=g * sks,
        num_experts=e,
        is_tensor=tensor,
        group_k=g,
        group_n=g,
    )
    blocks = torch.tensor(
        [scale_a_block_elems(int(c), sks, scale.element_size()) for c in counts]
    )
    zero = torch.zeros(1, dtype=torch.long)
    desc = torch.stack(
        [torch.cat([zero, counts.cumsum(0)]), torch.cat([zero, blocks.cumsum(0)])]
    ).int()
    return ref_a.reshape(-1), desc


_PACK_ROW = "m,extra,e,scale_k,routing,sdtype"


@pytest.mark.parametrize(_PACK_ROW, _params("test_pack_matches_host_pack", _PACK_ROW))
def test_pack_matches_host_pack(m, extra, e, scale_k, routing, sdtype):
    """The surface byte for byte, its padding zeroed by the op (out starts as
    0xAB bytes), and the descriptor."""
    counts = _counts(e, routing, m, seed=m + e).to(DEV)
    scale = _rand_scale((m + extra, scale_k) if scale_k else (m + extra,), sdtype)
    sks = 2 if _is_tensor_scale(scale) else max(scale_k, 1)
    n = scale_a_max_elems(m + extra, e, sks, scale.element_size())
    out = torch.empty(n, dtype=sdtype, device=DEV)
    out.view(torch.uint8).fill_(0xAB)
    desc = torch.full((2, e + 1), -7, dtype=torch.int32, device=DEV)
    packed, got_desc = moe_pack_a_scales(scale, counts, out=out, expert_scale_desc=desc)
    ref_a, ref_desc = _ref(scale, counts, sks)
    assert got_desc is desc and torch.equal(desc.cpu(), ref_desc), "expert_scale_desc"
    assert packed.dtype == sdtype and packed.numel() == n
    assert packed.dim() == (1 if _is_tensor_scale(scale) else 2)
    got = packed.reshape(-1)[: ref_a.numel()]
    assert torch.equal(got.view(torch.uint8), ref_a.view(torch.uint8)), "padded surface"

    # The standalone descriptor of the same geometry.
    alone = moe_a_scale_desc(counts, m + extra, sks, sdtype)
    assert torch.equal(alone, desc)


def test_empty_rows():
    e = 8
    counts = torch.zeros(e, dtype=torch.int32, device=DEV)
    packed, desc = moe_pack_a_scales(torch.empty(0, 3, device=DEV), counts)
    assert torch.all(desc == 0)
    assert packed.shape == (1, scale_a_max_elems(0, e, 3, 4))


def test_rejects():
    e = 4
    counts = torch.tensor([1, 2, 0, 1], dtype=torch.int32, device=DEV)
    scale = torch.rand(4, 2, device=DEV)
    with pytest.raises(ValueError, match="a_scale must be"):
        moe_pack_a_scales(scale.bfloat16(), counts)
    with pytest.raises(ValueError, match="a_scale must be"):
        moe_pack_a_scales(scale.view(4, 2, 1), counts)
    with pytest.raises(RuntimeError, match="m_counts must be contiguous int32"):
        moe_pack_a_scales(scale, counts.long())
    with pytest.raises(RuntimeError, match="m_counts must be contiguous int32"):
        moe_pack_a_scales(scale, counts.repeat_interleave(2)[::2])
    with pytest.raises(RuntimeError, match="m_counts must be on a_scale's device"):
        moe_pack_a_scales(scale, counts.cpu())
    with pytest.raises(RuntimeError, match="a_scale must be contiguous"):
        moe_pack_a_scales(torch.rand(2, 4, device=DEV).t(), counts)
    with pytest.raises(RuntimeError, match="scale_k must be positive"):
        moe_pack_a_scales(torch.empty(4, 0, device=DEV), counts)
    with pytest.raises(
        RuntimeError, match="expert_scale_desc must be contiguous int32"
    ):
        moe_pack_a_scales(
            scale,
            counts,
            expert_scale_desc=torch.empty(2, e, dtype=torch.int32, device=DEV),
        )
    with pytest.raises(
        RuntimeError, match="out must be contiguous, of a_scale's dtype"
    ):
        moe_pack_a_scales(scale, counts, out=torch.empty(8, device=DEV))
    with pytest.raises(
        RuntimeError, match="out must be contiguous, of a_scale's dtype"
    ):
        moe_pack_a_scales(scale, counts, out=torch.empty(4096, device=DEV).half())
    base = torch.rand(4096, device=DEV)
    with pytest.raises(RuntimeError, match="unsupported operation"):
        moe_pack_a_scales(base[:8].view(4, 2), counts, out=base)
    with pytest.raises(RuntimeError, match="scale_bytes must be"):
        _C.moe_a_scale_desc(
            counts, 4, 1, 8, torch.empty(2, e + 1, dtype=torch.int32, device=DEV)
        )
    with pytest.raises(RuntimeError, match="scale_k must be"):
        moe_a_scale_desc(counts, 4, 0, torch.float32)
    with pytest.raises(ValueError, match="dtype must be one of"):
        moe_a_scale_desc(counts, 4, 1, torch.bfloat16)


_needs_moe_gemm = pytest.mark.skipif(
    not hasattr(_C, "moe_gemm"), reason="needs moe_gemm"
)


@_needs_moe_gemm
@pytest.mark.parametrize(
    "recipe", ["int4_int8", "int4_int8_fp16", "mxfp8", "fp8_tensor"]
)
def test_pack_feeds_moe_gemm(recipe, monkeypatch):
    """gemm2-style: grouped quantized rows with logical scales, packed on the
    device, give moe_gemm the host-packed surface's result."""
    monkeypatch.setenv("DEEPKLOX_MOE_VALIDATE", "1")
    from deepklox import moe_gemm

    n, k, e, m = 128, 256, 16, 301
    a_dtype, w_p, b_scale, scale_k, sdt = _quant_gemm1(recipe, n, k, e)
    torch.manual_seed(m)
    a, scale = _quant_x(m, k, a_dtype, scale_k, sdt)
    counts = _counts(e, "half_empty", m, seed=7).to(DEV)
    packed, _ = moe_pack_a_scales(scale, counts)
    ref_a, _ = _ref(scale, counts, 2 if _is_tensor_scale(scale) else max(scale_k, 1))
    ref_a = ref_a if _is_tensor_scale(scale) else ref_a.view(1, -1)
    out = moe_gemm(a, w_p, a_scale=packed, b_scale=b_scale, m_counts=counts)
    ref = moe_gemm(a, w_p, a_scale=ref_a, b_scale=b_scale, m_counts=counts)
    assert torch.equal(out, ref)


def test_pack_in_xpu_graph():
    """Captured once, replayed with new scales and counts: no host sync."""
    m, e, sk = 256, 16, 4
    scale = torch.rand(m, sk, device=DEV)
    counts = _counts(e, "random", m, seed=1).to(DEV)
    out = torch.empty(scale_a_max_elems(m, e, sk, 4), device=DEV)
    desc = torch.empty(2, e + 1, dtype=torch.int32, device=DEV)
    s = torch.xpu.Stream()
    s.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(s):
        moe_pack_a_scales(scale, counts, out=out, expert_scale_desc=desc)
        torch.xpu.synchronize()
        g = torch.xpu.XPUGraph()
        with torch.xpu.graph(g):
            moe_pack_a_scales(scale, counts, out=out, expert_scale_desc=desc)
    torch.xpu.current_stream().wait_stream(s)
    for seed in (2, 3):
        scale.copy_(torch.rand(m, sk, device=DEV))
        counts.copy_(
            _counts(e, "half_empty" if seed == 2 else "hot", m, seed=seed).to(DEV)
        )
        g.replay()
        ref_a, ref_desc = _ref(scale, counts, sk)
        assert torch.equal(desc.cpu(), ref_desc), f"replay {seed} desc"
        assert torch.equal(out[: ref_a.numel()], ref_a), f"replay {seed} surface"


# -- swiglu_dynamic_quant writing gemm2's padded fp32 per-token surface.

_needs_swiglu = pytest.mark.skipif(
    not hasattr(_C, "swiglu_dynamic_quant"), reason="needs the activation kernel group"
)


@_needs_swiglu
@pytest.mark.parametrize("hidden", [2048, 1000])  # vectorized, scalar fallback
@pytest.mark.parametrize("out_dtype", [torch.int8, torch.float8_e4m3fn])
@pytest.mark.parametrize("in_dtype", _params("swiglu", "in_dtype"))
def test_swiglu_padded_scales_match_pack(hidden, out_dtype, in_dtype):
    """Grouped rows (expert e's rows desc[0][e]..), trailing rows with id -1:
    the padded surface is moe_pack_a_scales of the plain per-token scales, and
    the quantized rows are the plain call's."""
    from deepklox import swiglu_dynamic_quant

    m, extra, e = 301, 11, 16
    counts = _counts(e, "half_empty", m, seed=5)
    ids = (
        torch.cat(
            [
                torch.repeat_interleave(torch.arange(e), counts.long()),
                torch.full((extra,), -1),
            ]
        )
        .int()
        .to(DEV)
    )
    counts = counts.to(DEV)
    tokens = torch.randn(m + extra, 2 * hidden, device=DEV, dtype=in_dtype)
    smooth = torch.rand(e, hidden, device=DEV) + 0.5
    plain_q = torch.zeros(m + extra, hidden, device=DEV).to(out_dtype)
    plain_s = torch.zeros(m + extra, device=DEV)
    swiglu_dynamic_quant(
        tokens, smooth, ids, quant_tokens=plain_q, per_token_scale=plain_s
    )

    desc = moe_a_scale_desc(counts, m + extra, 1, torch.float32)
    surface = torch.empty(1, scale_a_max_elems(m + extra, e, 1, 4), device=DEV)
    surface.view(torch.uint8).fill_(0xAB)
    q = torch.zeros_like(plain_q)
    q_out, s_out = swiglu_dynamic_quant(
        tokens,
        smooth,
        ids,
        quant_tokens=q,
        per_token_scale=surface,
        expert_scale_desc=desc,
    )
    assert s_out is surface
    assert torch.equal(q.view(torch.uint8), plain_q.view(torch.uint8))
    ref_a, _ = _ref(plain_s, counts, 1)
    assert torch.equal(surface.view(-1)[: ref_a.numel()], ref_a)

    # Allocated by the wrapper: [1, N].
    _, s_alloc = swiglu_dynamic_quant(
        tokens, smooth, ids, out_dtype=out_dtype, expert_scale_desc=desc
    )
    assert s_alloc.shape == surface.shape
    assert torch.equal(s_alloc.view(-1)[: ref_a.numel()], ref_a)


@_needs_swiglu
@pytest.mark.parametrize("in_dtype", _params("swiglu", "in_dtype"))
def test_swiglu_mxfp8_padded_scales_match_pack(in_dtype):
    """group_size=32 with expert_scale_desc: the e8m0 surface is
    moe_pack_a_scales of the plain [rows, hidden / 32] scales."""
    from deepklox import swiglu_dynamic_quant

    m, extra, e, hidden = 301, 11, 16, 2048
    scale_k = hidden // 32
    counts = _counts(e, "half_empty", m, seed=7)
    ids = (
        torch.cat(
            [
                torch.repeat_interleave(torch.arange(e), counts.long()),
                torch.full((extra,), -1),
            ]
        )
        .int()
        .to(DEV)
    )
    counts = counts.to(DEV)
    tokens = torch.randn(m + extra, 2 * hidden, device=DEV, dtype=in_dtype)
    smooth = torch.rand(e, hidden, device=DEV) + 0.5
    plain_q = torch.zeros(m + extra, hidden, device=DEV).to(torch.float8_e4m3fn)
    plain_s = torch.zeros(m + extra, scale_k, dtype=torch.uint8, device=DEV).view(_E8M0)
    swiglu_dynamic_quant(
        tokens,
        smooth,
        ids,
        quant_tokens=plain_q,
        per_token_scale=plain_s,
        group_size=32,
    )

    desc = moe_a_scale_desc(counts, m + extra, scale_k, _E8M0)
    n = scale_a_max_elems(m + extra, e, scale_k, 1)
    surface = torch.full((1, n), 0xAB, dtype=torch.uint8, device=DEV).view(_E8M0)
    q = torch.zeros_like(plain_q)
    _, s_out = swiglu_dynamic_quant(
        tokens,
        smooth,
        ids,
        quant_tokens=q,
        per_token_scale=surface,
        expert_scale_desc=desc,
        group_size=32,
    )
    assert s_out is surface
    assert torch.equal(q.view(torch.uint8), plain_q.view(torch.uint8))
    ref_a, _ = _ref(plain_s, counts, scale_k)
    got = surface.view(-1)[: ref_a.numel()]
    assert torch.equal(got.view(torch.uint8), ref_a.view(torch.uint8))

    _, s_alloc = swiglu_dynamic_quant(
        tokens, smooth, ids, expert_scale_desc=desc, group_size=32
    )
    assert s_alloc.shape == surface.shape and s_alloc.dtype == _E8M0
    got = s_alloc.view(-1)[: ref_a.numel()]
    assert torch.equal(got.view(torch.uint8), ref_a.view(torch.uint8))


@_needs_swiglu
def test_swiglu_padded_scales_rejects():
    from deepklox import swiglu_dynamic_quant

    e, m, h = 4, 8, 256
    tokens = torch.randn(m, 2 * h, device=DEV, dtype=torch.bfloat16)
    smooth = torch.rand(e, h, device=DEV)
    ids = torch.zeros(m, dtype=torch.int32, device=DEV)
    desc = torch.zeros(2, e + 1, dtype=torch.int32, device=DEV)
    with pytest.raises(RuntimeError, match="expert_scale_desc needs expert_ids"):
        swiglu_dynamic_quant(tokens, smooth[0], expert_scale_desc=desc)
    with pytest.raises(
        RuntimeError, match="expert_scale_desc must be contiguous int32"
    ):
        swiglu_dynamic_quant(
            tokens, smooth, ids, expert_scale_desc=desc[:, :e].contiguous()
        )
    with pytest.raises(RuntimeError, match="per_token_scale must have at least"):
        swiglu_dynamic_quant(
            tokens,
            smooth,
            ids,
            expert_scale_desc=desc,
            per_token_scale=torch.empty(m, device=DEV),
        )
    with pytest.raises(RuntimeError, match="per_token_scale must have at least"):
        swiglu_dynamic_quant(
            tokens,
            smooth,
            ids,
            expert_scale_desc=desc,
            per_token_scale=torch.empty(m, h // 32, dtype=_E8M0, device=DEV),
            group_size=32,
        )
    n_mx = scale_a_max_elems(m, e, h // 32, 1)
    with pytest.raises(RuntimeError, match=r"must be \[1, N\] for the padded MXFP8"):
        swiglu_dynamic_quant(
            tokens,
            smooth,
            ids,
            expert_scale_desc=desc,
            per_token_scale=torch.empty(n_mx, dtype=_E8M0, device=DEV),
            group_size=32,
        )
    n_fp32 = scale_a_max_elems(m, e, 1, 4)
    buf = torch.zeros(n_fp32 + 2 * (e + 1), device=DEV)
    with pytest.raises(RuntimeError, match="unsupported operation"):
        swiglu_dynamic_quant(
            tokens,
            smooth,
            ids,
            expert_scale_desc=buf.view(torch.int32)[: 2 * (e + 1)].view(2, e + 1),
            per_token_scale=buf[:n_fp32],
        )
    q = torch.empty(m, h, dtype=torch.float8_e4m3fn, device=DEV)
    with pytest.raises(RuntimeError, match="unsupported operation"):
        swiglu_dynamic_quant(
            tokens,
            smooth,
            ids,
            quant_tokens=q,
            expert_scale_desc=q.view(-1)
            .view(torch.int32)[: 2 * (e + 1)]
            .view(2, e + 1),
        )
