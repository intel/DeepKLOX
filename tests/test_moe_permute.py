# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""moe_permute / moe_unpermute against a PyTorch reference, and
the fused MoE layer permute -> moe_gemm(W13) -> SiLU-and-mul -> moe_gemm(W2)
-> unpermute against an fp32 per-expert reference.

The permute checks go through the returned mapping (the row order inside one
expert is not part of the contract); test_route_order_is_stable pins the
current kernel's route order as an implementation property.
"""

import functools
import math

import pytest
import torch

from deepklox import _C
from deepklox import MoEPermuteWorkspace, moe_permute, moe_unpermute
from deepklox.moe_probe import MidTiling, _moe_gemm_probe

from .utils import get_scope_params


def _available():
    if not (torch.xpu.is_available() and hasattr(_C, "moe_permute")):
        return False
    return bool(_C.is_xe3p(0))


# Both ops are Xe3P only: another device skips rather than fails.
pytestmark = pytest.mark.skipif(
    not _available(), reason="moe_permute requires an Xe3P XPU and the moe kernel group")

DEV = "xpu"

FULL_SCOPE_PARAMS = {
    "test_permute_matches_reference": {
        "dtype": [torch.bfloat16, torch.float16],
        "id_dtype": [torch.int32, torch.int64],
        "tokens,hidden,experts,topk": [
            (1, 128, 8, 1),
            (33, 256, 8, 2),
            (1000, 2880, 64, 4),
            (517, 4096, 128, 8),
            (64, 129, 16, 2),    # odd row bytes: byte-copy path
            (300, 1002, 256, 8),  # row bytes % 4 == 0, % 16 != 0: 4-byte copy path
        ],
    },
    "test_unpermute_matches_reference": {
        "dtype": [torch.bfloat16, torch.float16, torch.float32],
        "w_dtype": [torch.float32, torch.bfloat16, torch.float16],
        "tokens,hidden,topk": [(1, 128, 1), (257, 2880, 4), (64, 4100, 8), (33, 129, 2),
                               (9, 256, 20)],  # topk > kMaxVecTopk: scalar fallback
    },
}
CI_SCOPE_PARAMS = {
    "test_permute_matches_reference": {
        "dtype": [torch.bfloat16],
        "id_dtype": [torch.int32, torch.int64],
        "tokens,hidden,experts,topk": [(33, 256, 8, 2), (64, 129, 16, 2)],
    },
    "test_unpermute_matches_reference": {
        "dtype": [torch.bfloat16],
        "w_dtype": [torch.float32],
        "tokens,hidden,topk": [(33, 129, 2), (64, 1024, 8)],
    },
}


def _params(test_name, key):
    return get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS, test_name)[key]


def _random_topk(tokens, experts, topk, id_dtype=torch.int32):
    """Distinct experts per token, like a real router."""
    scores = torch.rand(tokens, experts, device=DEV)
    return scores.topk(topk, dim=1).indices.to(id_dtype)


def _check_permute(hidden, ids, outs, num_experts, num_local, expert_map=None):
    """Every route lands once, in its expert's segment, carrying its token row."""
    permuted, _, m_counts, inv, perm = outs
    t, topk = ids.shape
    g = ids.long().cpu()
    if expert_map is not None:
        local = torch.where((g >= 0) & (g < num_experts),
                            expert_map.long().cpu()[g.clamp(0, num_experts - 1)],
                            torch.full_like(g, -1))
    else:
        local = torch.where((g >= 0) & (g < num_local), g, torch.full_like(g, -1))
    valid = local >= 0
    ref_counts = torch.bincount(local[valid], minlength=num_local)
    assert torch.equal(m_counts.cpu().long(), ref_counts), "m_counts"

    starts = torch.cumsum(ref_counts, 0) - ref_counts
    inv_c, perm_c = inv.cpu().long(), perm.cpu().long()
    assert torch.all(inv_c[~valid] == -1), "dropped route must map to -1"
    rows = inv_c[valid]
    e = local[valid]
    assert torch.all((rows >= starts[e]) & (rows < starts[e] + ref_counts[e])), \
        "route outside its expert segment"
    assert rows.unique().numel() == rows.numel(), "two routes share a row"
    route_ids = torch.arange(t * topk).view(t, topk)[valid]
    assert torch.equal(perm_c[rows], route_ids), "permuted_idx"
    total = int(ref_counts.sum())
    assert torch.all(perm_c[total:t * topk] == -1), "permuted_idx tail"

    if total:
        tok = route_ids // topk
        assert torch.equal(permuted[rows.to(DEV)], hidden[tok.to(DEV)]), "rows"


@pytest.mark.parametrize("dtype", _params("test_permute_matches_reference", "dtype"))
@pytest.mark.parametrize("id_dtype", _params("test_permute_matches_reference", "id_dtype"))
@pytest.mark.parametrize("tokens,hidden,experts,topk",
                         _params("test_permute_matches_reference", "tokens,hidden,experts,topk"))
def test_permute_matches_reference(dtype, id_dtype, tokens, hidden, experts, topk):
    torch.manual_seed(0)
    x = torch.randn(tokens, hidden, device=DEV, dtype=dtype)
    ids = _random_topk(tokens, experts, topk, id_dtype)
    outs = moe_permute(x, ids, num_experts=experts)
    _check_permute(x, ids, outs, experts, experts)


def test_route_order_is_stable():
    """Implementation property, not contract: rows of an expert keep route order."""
    torch.manual_seed(1)
    t, topk, e = 700, 4, 8
    ids = _random_topk(t, e, topk)
    _, _, m_counts, inv, perm = moe_permute(
        torch.randn(t, 64, device=DEV, dtype=torch.bfloat16), ids, num_experts=e)
    flat = ids.flatten().cpu()
    order = torch.argsort(flat, stable=True)
    assert torch.equal(perm.cpu().long(), order)
    again = moe_permute(torch.randn(t, 64, device=DEV, dtype=torch.bfloat16), ids,
                        num_experts=e)[3]
    assert torch.equal(again, inv)


def test_empty_batch():
    x = torch.empty(0, 256, device=DEV, dtype=torch.bfloat16)
    ids = torch.empty(0, 4, device=DEV, dtype=torch.int32)
    permuted, _, m_counts, inv, perm = moe_permute(x, ids, num_experts=16)
    assert permuted.shape == (0, 256) and inv.shape == (0, 4) and perm.numel() == 0
    assert torch.all(m_counts == 0)
    (out,) = moe_unpermute(permuted, torch.empty(0, 4, device=DEV), inv)
    assert out.shape == (0, 256)


@pytest.mark.parametrize("routing", ["one_expert", "half_empty", "zipf"])
def test_imbalanced_routing(routing):
    torch.manual_seed(2)
    t, h, e, topk = 2048, 512, 128, 8
    if routing == "one_expert":
        # topk 1 to stay distinct per token: every token goes to expert 5.
        topk = 1
        ids = torch.full((t, 1), 5, device=DEV, dtype=torch.int32)
    elif routing == "half_empty":
        ids = _random_topk(t, e // 2, topk) * 2  # odd experts get nothing
    else:
        p = 1.0 / torch.arange(1, e + 1, dtype=torch.float32) ** 1.2
        ids = torch.multinomial(p.expand(t, e), topk).to(DEV, torch.int32)
    x = torch.randn(t, h, device=DEV, dtype=torch.bfloat16)
    _check_permute(x, ids, moe_permute(x, ids, num_experts=e), e, e)


def test_invalid_and_remote_routes():
    torch.manual_seed(3)
    t, h, e, topk = 400, 256, 32, 4
    ids = _random_topk(t, e, topk)
    ids[::7, 0] = -1   # padded routes
    ids[::11, 1] = e + 3  # out-of-range ids are dropped too
    x = torch.randn(t, h, device=DEV, dtype=torch.bfloat16)

    # Local experts = global [0, 12) without a map.
    _check_permute(x, ids, moe_permute(x, ids, num_experts=e, num_local_experts=12), e, 12)

    # EP-style map: this rank owns the odd global experts, local id = g // 2.
    emap = torch.full((e,), -1, dtype=torch.int32)
    emap[1::2] = torch.arange(e // 2, dtype=torch.int32)
    emap = emap.to(DEV)
    outs = moe_permute(x, ids, num_experts=e, num_local_experts=e // 2, expert_map=emap)
    _check_permute(x, ids, outs, e, e // 2, expert_map=emap)

    # Unpermute skips the dropped routes.
    w = torch.rand(t, topk, device=DEV)
    permuted, _, _, inv, _ = outs
    (out,) = moe_unpermute(permuted, w, inv)
    torch.testing.assert_close(out.float(), _unpermute_ref(permuted, w, inv).float(),
                               atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("scale_shape", ["scalar", "per_token", "per_token_group"])
def test_a_scale_moves_with_its_token(scale_shape):
    torch.manual_seed(4)
    t, h, e, topk = 129, 256, 8, 2
    x = torch.randn(t, h, device=DEV, dtype=torch.bfloat16)
    ids = _random_topk(t, e, topk)
    scale = {"scalar": torch.tensor(0.5, device=DEV),
             "per_token": torch.rand(t, device=DEV),
             "per_token_group": torch.rand(t, 2, device=DEV)}[scale_shape]
    permuted, p_scale, m_counts, inv, perm = moe_permute(x, ids, num_experts=e, a_scale=scale)
    if scale_shape == "scalar":
        assert p_scale is scale
        return
    tok = perm.long() // topk
    assert torch.equal(p_scale, scale[tok])


def _is_tensor_scale(scale):
    return scale.dtype == torch.float8_e8m0fnu and scale.dim() == 1


def _block_elems(m, sks, itemsize):
    """One expert's padded A-scale block: rows to 4, block to 64 bytes."""
    align = 64 // itemsize
    return ((m + 3) // 4 * 4 * sks + align - 1) // align * align


def _surface_elems(routes, e, sks, itemsize):
    """The worst-case surface moe_permute allocates for `routes` routes."""
    align = 64 // itemsize
    return ((routes + 3 * e) * sks + (align - 1) * e) // align * align


def _padded_scale_ref(scale, perm, m_counts, topk, scale_k):
    """pack_moe_scales_xe3's A surface for the grouped rows' scales, and the
    descriptor: an independent build of what pad_a_scale writes."""
    from deepklox.moe_scales import pack_moe_scales_xe3
    counts = m_counts.cpu().long()
    e = counts.numel()
    total = int(counts.sum())
    tensor = _is_tensor_scale(scale)
    idx = perm[:total].long() // topk
    if scale.dtype == torch.float8_e8m0fnu:  # gather the raw bytes
        rows = scale.view(torch.uint8).reshape(scale.shape[0], -1)[idx].view(scale.dtype)
    else:
        rows = scale.reshape(scale.shape[0], -1)[idx]
    # one K group per scale column, so scale_k_store == scale_k; not fp8_block's
    # 128 x 128, which pack_moe_scales_xe3 leaves unpadded
    g = 64
    b = torch.ones(e if tensor else (e, 1, scale_k), device=DEV).to(scale.dtype)
    ref_a, _ = pack_moe_scales_xe3(
        rows, b, m_counts, n=g, k=g * scale_k, num_experts=e, is_tensor=tensor,
        group_k=g, group_n=g)
    sks = 2 if tensor else scale_k
    blocks = torch.tensor([_block_elems(int(c), sks, scale.element_size()) for c in counts],
                          dtype=torch.long)
    zero = torch.zeros(1, dtype=torch.long)
    desc = torch.stack([torch.cat([zero, counts.cumsum(0)]),
                        torch.cat([zero, blocks.cumsum(0)])]).int()
    return ref_a.view(-1), desc


def _rand_scale(shape, dtype):
    if dtype == torch.float8_e8m0fnu:
        return torch.randint(120, 135, shape, dtype=torch.uint8, device=DEV).view(dtype)
    return torch.rand(shape, device=DEV).to(dtype)


_E8M0 = torch.float8_e8m0fnu


@pytest.mark.parametrize("shape,sdtype", [
    ("t", torch.float16), ("t", _E8M0), ("t_sk", _E8M0)])
def test_unpadded_a_scale_moves_with_its_token(shape, sdtype):
    t, h, e, topk, sk = 129, 64, 8, 2, 5
    x = torch.randn(t, h, device=DEV, dtype=torch.bfloat16)
    ids = _random_topk(t, e, topk)
    scale = _rand_scale((t,) if shape == "t" else (t, sk), sdtype)
    _, p_scale, _, _, perm = moe_permute(x, ids, num_experts=e, a_scale=scale)
    assert p_scale.dtype == sdtype and p_scale.shape == (t * topk,) + scale.shape[1:]
    tok = perm.long() // topk
    ref = scale.view(torch.uint8).reshape(t, -1)[tok]
    assert torch.equal(p_scale.view(torch.uint8).reshape(t * topk, -1), ref)


@pytest.mark.parametrize("t,e,topk,scale_k,routing,sdtype", [
    (1, 8, 1, 1, "random", torch.float32),
    (300, 64, 8, 7, "random", torch.float32),     # many counts not a multiple of 4
    (257, 16, 4, 3, "hot", torch.float32),        # one hot expert, most empty
    (96, 16, 2, 2, "expert_map", torch.float32),  # dropped routes: rows past sum(m_counts)
    (300, 64, 8, 5, "random", torch.float16),     # int4 x int8 fp16 scales
    (300, 64, 8, 90, "random", _E8M0),            # MX, K = 2880
    (96, 16, 2, 1, "expert_map", _E8M0),          # MX [T, 1]
    (300, 64, 8, 0, "random", _E8M0),             # per-token fp8: 1-D, duplicated
    (64, 1100, 2, 2, "random", torch.float32),    # the scan's carry past 1024 experts
])
def test_pad_a_scale_matches_pack(t, e, topk, scale_k, routing, sdtype):
    """pad_a_scale writes pack_moe_scales_xe3's surface byte for byte, zeroes the
    padding itself (the workspace starts filled with 0xAB bytes) and publishes the descriptor.
    scale_k 0 is a 1-D a_scale."""
    torch.manual_seed(t + e + scale_k)
    x = torch.randn(t, 64, device=DEV, dtype=torch.bfloat16)
    ids = _random_topk(t, e, topk)
    num_local, emap = e, None
    if routing == "hot":
        ids[: t // 2, 0] = 3
        ids = torch.where(ids >= e // 2, ids % 4, ids).sort(dim=1).values
        ids[:, 1:] = torch.where(ids[:, 1:] == ids[:, :-1], -1, ids[:, 1:])
    elif routing == "expert_map":
        num_local = e // 2
        emap = torch.full((e,), -1, dtype=torch.int32, device=DEV)
        emap[1::2] = torch.arange(num_local, dtype=torch.int32, device=DEV)
    scale = _rand_scale((t, scale_k) if scale_k > 0 else (t,), sdtype)
    sk = max(scale_k, 1)
    ws = MoEPermuteWorkspace(max_tokens=t, topk=topk, num_local_experts=num_local,
                             hidden_size=64, dtype=torch.bfloat16, device=DEV,
                             scale_k=sk, scale_dtype=sdtype, pad_a_scale=True)
    ws.permuted_a_scale.view(torch.uint8).fill_(0xAB)
    ws.expert_scale_desc.fill_(-7)
    _, p_scale, m_counts, _, perm = moe_permute(
        x, ids, num_experts=e, num_local_experts=num_local, expert_map=emap,
        a_scale=scale, workspace=ws, pad_a_scale=True)
    ref_a, ref_desc = _padded_scale_ref(scale, perm, m_counts, topk, sk)
    tensor = _is_tensor_scale(scale)
    assert p_scale.dtype == sdtype
    assert p_scale.dim() == (1 if tensor else 2) and (tensor or p_scale.shape[0] == 1)
    assert p_scale.numel() == _surface_elems(t * topk, num_local, 2 if tensor else sk,
                                             scale.element_size())
    got = p_scale.reshape(-1)[: ref_a.numel()]
    assert torch.equal(got.view(torch.uint8), ref_a.view(torch.uint8)), "padded surface"
    assert torch.equal(ws.expert_scale_desc.cpu(), ref_desc), "expert_scale_desc"
    start = ref_desc[1].long() * scale.element_size()
    assert torch.all(start % 64 == 0), "expert blocks 64-byte aligned"


def test_pad_a_scale_rejects():
    t, e, topk = 16, 8, 2
    x = torch.randn(t, 64, device=DEV, dtype=torch.bfloat16)
    ids = _random_topk(t, e, topk)
    # No per-token scale: pad_a_scale has no effect.
    assert moe_permute(x, ids, num_experts=e, pad_a_scale=True)[1] is None
    scalar = torch.tensor(0.5, device=DEV)
    assert moe_permute(x, ids, num_experts=e, a_scale=scalar)[1] is scalar
    desc = torch.empty(2, e + 1, dtype=torch.int32, device=DEV)
    with pytest.raises(ValueError, match="output of pad_a_scale"):
        moe_permute(x, ids, num_experts=e, a_scale=torch.rand(t, device=DEV),
                    pad_a_scale=False, expert_scale_desc=desc)
    with pytest.raises(ValueError, match="output of pad_a_scale"):
        moe_permute(x, ids, num_experts=e, a_scale=scalar, expert_scale_desc=desc)
    for bad in (torch.empty(2, e, dtype=torch.int32, device=DEV),
                torch.empty(e + 1, 2, dtype=torch.int32, device=DEV)):
        with pytest.raises(RuntimeError, match="expert_scale_desc must be contiguous int32"):
            moe_permute(x, ids, num_experts=e, a_scale=torch.rand(t, device=DEV),
                        pad_a_scale=True, expert_scale_desc=bad)
    with pytest.raises(ValueError, match="scale_dtype must be one of"):
        MoEPermuteWorkspace(max_tokens=t, topk=topk, num_local_experts=e, hidden_size=64,
                            dtype=torch.bfloat16, device=DEV, scale_k=1,
                            scale_dtype=torch.bfloat16)
    ws = MoEPermuteWorkspace(max_tokens=t, topk=topk, num_local_experts=e, hidden_size=64,
                             dtype=torch.bfloat16, device=DEV, scale_k=1)
    with pytest.raises(ValueError, match="built with pad_a_scale=False"):
        moe_permute(x, ids, num_experts=e, a_scale=torch.rand(t, device=DEV), workspace=ws,
                    pad_a_scale=True)
    with pytest.raises(ValueError, match="a_scale must be one of"):
        moe_permute(x, ids, num_experts=e,
                    a_scale=torch.rand(t, device=DEV, dtype=torch.bfloat16))
    ws32 = MoEPermuteWorkspace(max_tokens=t, topk=topk, num_local_experts=e, hidden_size=64,
                               dtype=torch.bfloat16, device=DEV, scale_k=1)
    with pytest.raises(ValueError, match="no a_scale buffer"):
        moe_permute(x, ids, num_experts=e, a_scale=torch.rand(t, device=DEV).half(),
                    workspace=ws32)


def test_pad_a_scale_op_rejects():
    """The C++ op's own checks, reached by calling _C.moe_permute directly."""
    t, e, topk, h = 8, 4, 2, 64
    routes = t * topk
    x = torch.randn(t, h, device=DEV, dtype=torch.bfloat16)
    ids = _random_topk(t, e, topk)

    def call(a_scale, scale_out, desc):
        _C.moe_permute(
            x, ids, None, a_scale, e, e,
            torch.empty(routes, h, dtype=x.dtype, device=DEV), scale_out,
            torch.empty(e, dtype=torch.int32, device=DEV),
            torch.empty(t, topk, dtype=torch.int32, device=DEV),
            torch.empty(routes, dtype=torch.int32, device=DEV),
            torch.empty(_C.moe_permute_workspace_size(routes, e), dtype=torch.int32,
                        device=DEV),
            desc)

    scale = torch.rand(t, 2, device=DEV)
    surface = torch.empty(1, 4096, device=DEV)
    desc = torch.empty(2, e + 1, dtype=torch.int32, device=DEV)
    call(scale, surface, desc)
    with pytest.raises(RuntimeError, match="expert_scale_desc needs a per-token a_scale"):
        call(None, None, desc)
    with pytest.raises(RuntimeError, match="expert_scale_desc must be contiguous int32"):
        call(scale, surface, torch.empty(2 * (e + 1), dtype=torch.int32, device=DEV))
    with pytest.raises(RuntimeError, match="permuted_a_scale must be contiguous, of a_scale"):
        call(scale, surface.half(), desc)
    with pytest.raises(RuntimeError, match="permuted_a_scale must be contiguous, of a_scale"):
        call(scale, torch.empty(1, 8, device=DEV), desc)


def test_pad_a_scale_empty_batch():
    e = 8
    x = torch.empty(0, 64, device=DEV, dtype=torch.bfloat16)
    ids = torch.empty(0, 2, device=DEV, dtype=torch.int32)
    desc = torch.full((2, e + 1), -7, dtype=torch.int32, device=DEV)
    _, p_scale, m_counts, _, _ = moe_permute(
        x, ids, num_experts=e, a_scale=torch.empty(0, device=DEV), pad_a_scale=True,
        expert_scale_desc=desc)
    assert torch.all(m_counts == 0) and torch.all(desc == 0)
    assert p_scale.numel() == _surface_elems(0, e, 1, 4)


def test_workspace_reused_without_allocation():
    torch.manual_seed(5)
    e, topk, h = 16, 4, 512
    ws = MoEPermuteWorkspace(max_tokens=256, topk=topk, num_local_experts=e,
                             hidden_size=h, dtype=torch.bfloat16, device=DEV)
    for t in (256, 17, 1):
        x = torch.randn(t, h, device=DEV, dtype=torch.bfloat16)
        ids = _random_topk(t, e, topk)
        outs = moe_permute(x, ids, num_experts=e, workspace=ws)
        permuted, _, m_counts, inv, perm = outs
        assert permuted.data_ptr() == ws.permuted_hidden_states.data_ptr()
        assert m_counts.data_ptr() == ws.m_counts.data_ptr()
        assert inv.data_ptr() == ws.inv_permuted_idx.data_ptr()
        assert perm.data_ptr() == ws.permuted_idx.data_ptr()
        _check_permute(x, ids, outs, e, e)
    with pytest.raises(ValueError):
        moe_permute(torch.randn(257, h, device=DEV, dtype=torch.bfloat16),
                    _random_topk(257, e, topk), num_experts=e, workspace=ws)


def _unpermute_ref(permuted, w, inv):
    t, topk = inv.shape
    acc = torch.zeros(t, permuted.shape[1], dtype=torch.float32, device=permuted.device)
    for s in range(topk):
        rows = inv[:, s].long()
        ok = (rows >= 0).unsqueeze(1)
        acc += torch.where(ok, w[:, s:s + 1].float() * permuted[rows.clamp(min=0)].float(), 0.0)
    return acc.to(permuted.dtype)


@pytest.mark.parametrize("dtype", _params("test_unpermute_matches_reference", "dtype"))
@pytest.mark.parametrize("w_dtype", _params("test_unpermute_matches_reference", "w_dtype"))
@pytest.mark.parametrize("tokens,hidden,topk",
                         _params("test_unpermute_matches_reference", "tokens,hidden,topk"))
def test_unpermute_matches_reference(dtype, w_dtype, tokens, hidden, topk):
    torch.manual_seed(6)
    rows = tokens * topk
    permuted = torch.randn(rows, hidden, device=DEV, dtype=dtype)
    inv = torch.randperm(rows, device=DEV).to(torch.int32).view(tokens, topk)
    # Every shape here also exercises a dropped (-1) route, on both the
    # vector path (topk <= kMaxVecTopk) and the scalar fallback (topk = 20).
    dropped = torch.rand(tokens, topk, device=DEV) < 0.2
    inv = torch.where(dropped, torch.full_like(inv, -1), inv)
    w = torch.rand(tokens, topk, device=DEV).to(w_dtype)
    (out,) = moe_unpermute(permuted, w, inv)
    ref = _unpermute_ref(permuted, w, inv)
    torch.testing.assert_close(out.float(), ref.float(), atol=2e-2, rtol=2e-2)

    base = torch.randn(tokens, hidden, device=DEV, dtype=dtype)
    acc = base.clone()
    moe_unpermute(permuted, w, inv, out=acc, accumulate=True)
    torch.testing.assert_close(acc.float(), (base.float() + ref.float()),
                               atol=3e-2, rtol=2e-2)


def test_permute_unpermute_roundtrip():
    """Weights summing to 1 over identical expert outputs give the input back."""
    torch.manual_seed(7)
    t, h, e, topk = 300, 1024, 32, 8
    x = torch.randn(t, h, device=DEV, dtype=torch.bfloat16)
    ids = _random_topk(t, e, topk)
    permuted, _, _, inv, _ = moe_permute(x, ids, num_experts=e)
    w = torch.full((t, topk), 1.0 / topk, device=DEV)
    (out,) = moe_unpermute(permuted, w, inv)
    torch.testing.assert_close(out, x, atol=1e-2, rtol=1e-2)


def test_oversized_out_returns_route_rows():
    """A larger caller buffer keeps its storage; the result is [T * topk, H]."""
    ids = _random_topk(10, 8, 2)
    x = torch.randn(10, 64, device=DEV, dtype=torch.bfloat16)
    buf = torch.empty(100, 64, device=DEV, dtype=torch.bfloat16)
    outs = moe_permute(x, ids, num_experts=8, out=buf)
    assert outs[0].shape == (20, 64) and outs[0].data_ptr() == buf.data_ptr()
    _check_permute(x, ids, outs, 8, 8)


def test_overlapping_buffers_are_rejected():
    """An output sharing memory with an input would be overwritten while other
    work-groups still read it (out = hidden_states at top-K 1, routes [1, 0])."""
    x = torch.randn(2, 64, device=DEV, dtype=torch.bfloat16)
    ids = torch.tensor([[1], [0]], device=DEV, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="single memory location"):
        moe_permute(x, ids, num_experts=2, out=x)
    permuted, _, _, inv, _ = moe_permute(x, ids, num_experts=2)
    w = torch.ones(2, 1, device=DEV)
    with pytest.raises(RuntimeError, match="single memory location"):
        moe_unpermute(permuted, w, inv, out=permuted)


def test_permute_rejects_row_strided_hidden_states_overlapping_out():
    """hidden_states may be row-strided (only stride(1) == 1 is required), and
    at::assert_no_overlap gives up on any non-dense tensor (TooHard, which
    passes silently) instead of rejecting it. buf[::2] and buf[:2] share
    buf's row 0: out's work-group for one token can overwrite that row while
    another token's work-group still reads it as its source row."""
    buf = torch.tensor([[0], [1], [2], [3]], device=DEV, dtype=torch.int32)
    hidden_states = buf[::2]  # rows 0, 2; stride(0) = 2, not dense
    out = buf[:2]  # rows 0, 1; overlaps hidden_states at row 0
    ids = torch.tensor([[1], [0]], device=DEV, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="single memory location"):
        moe_permute(hidden_states, ids, num_experts=2, out=out)


def test_permute_rejects_out_overlapping_topk_ids():
    """`out` sharing memory with topk_ids would be overwritten while other
    work-groups still read topk_ids to find their own destination row."""
    ids = torch.tensor([[1], [0]], device=DEV, dtype=torch.int32)
    x = torch.zeros(2, 1, device=DEV, dtype=torch.int32)  # any dtype is copied as bytes
    with pytest.raises(RuntimeError, match="single memory location"):
        moe_permute(x, ids, num_experts=2, out=ids)


def test_permute_rejects_a_scale_overlapping_workspace_scale():
    """a_scale reusing the workspace's own permuted_a_scale buffer would be
    overwritten by the scale gather while another work-group still reads it."""
    t, h, e, topk = 2, 8, 2, 1
    x = torch.randn(t, h, device=DEV, dtype=torch.bfloat16)
    ids = torch.tensor([[1], [0]], device=DEV, dtype=torch.int32)
    ws = MoEPermuteWorkspace(max_tokens=t, topk=topk, num_local_experts=e,
                             hidden_size=h, dtype=torch.bfloat16, device=DEV, scale_k=1)
    a_scale = ws.permuted_a_scale[:t]
    with pytest.raises(RuntimeError, match="single memory location"):
        moe_permute(x, ids, num_experts=e, a_scale=a_scale, workspace=ws)


def test_permute_rejects_out_overlapping_workspace_index_buffers():
    """`out` sharing memory with the workspace's own index/count/scratch
    buffers would be overwritten mid-gather while another work-group still
    reads its saved rank or destination (here, out = ws.inv_permuted_idx)."""
    t, h, e, topk = 2, 1, 2, 1
    x = torch.tensor([[10], [20]], device=DEV, dtype=torch.int32)
    ids = torch.tensor([[1], [0]], device=DEV, dtype=torch.int32)
    ws = MoEPermuteWorkspace(max_tokens=t, topk=topk, num_local_experts=e,
                             hidden_size=h, dtype=torch.int32, device=DEV)
    out = ws.inv_permuted_idx[: t * topk].view(t, topk)
    with pytest.raises(RuntimeError, match="single memory location"):
        moe_permute(x, ids, num_experts=e, workspace=ws, out=out)


def test_permute_rejects_out_overlapping_permuted_a_scale():
    """The row and scale outputs can't alias either: the gather writes
    activation bytes and the fp32 scale into the same storage otherwise."""
    t, h, e, topk = 1, 2, 1, 1
    x = torch.randn(t, h, device=DEV, dtype=torch.bfloat16)
    ids = torch.zeros(t, topk, device=DEV, dtype=torch.int32)
    ws = MoEPermuteWorkspace(max_tokens=t, topk=topk, num_local_experts=e,
                             hidden_size=h, dtype=torch.bfloat16, device=DEV, scale_k=1)
    scale = torch.rand(t, device=DEV)
    out = ws.permuted_a_scale.view(torch.bfloat16)[: t * topk * h].view(t * topk, h)
    with pytest.raises(RuntimeError, match="single memory location"):
        moe_permute(x, ids, num_experts=e, a_scale=scale, workspace=ws, out=out)


def test_unpermute_rejects_output_overlapping_topk_weights():
    """output sharing memory with topk_weights would be overwritten while
    another token's work-group still reads its weight (partial overlap)."""
    buf = torch.zeros(3, device=DEV, dtype=torch.float32)
    topk_weights = buf[:2].view(2, 1)
    out = buf[1:3].view(2, 1)
    permuted = torch.randn(2, 1, device=DEV, dtype=torch.float32)
    inv = torch.tensor([[0], [1]], device=DEV, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="single memory location"):
        moe_unpermute(permuted, topk_weights, inv, out=out)


def test_unpermute_rejects_output_overlapping_inv_permuted_idx():
    """output sharing bytes with inv_permuted_idx would be overwritten while
    other work-groups still read it to find their own source rows."""
    t, topk = 2, 1
    buf = torch.zeros(t * topk, device=DEV, dtype=torch.int32)
    inv = buf.view(t, topk)
    inv.copy_(torch.tensor([[0], [1]], device=DEV, dtype=torch.int32))
    out = buf.view(torch.float32).view(t, 1)  # int32 and float32 are both 4 bytes
    permuted = torch.randn(t, 1, device=DEV, dtype=torch.float32)
    w = torch.ones(t, topk, device=DEV)
    with pytest.raises(RuntimeError, match="single memory location"):
        moe_unpermute(permuted, w, inv, out=out)


def test_zero_dim_a_scale_validation():
    """A 0-dim a_scale never reaches the native op, so the Python wrapper must
    reject a wrong dtype, a wrong device and an alias of the written `out`."""
    t, h, e, topk = 2, 8, 2, 1
    x = torch.randn(t, h, device=DEV, dtype=torch.bfloat16)
    ids = _random_topk(t, e, topk)
    with pytest.raises(ValueError, match="float32"):
        moe_permute(x, ids, num_experts=e,
                   a_scale=torch.tensor(0.5, device=DEV, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="must be on"):
        moe_permute(x, ids, num_experts=e, a_scale=torch.tensor(0.5, device="cpu"))
    out = torch.empty(t * topk, h, device=DEV, dtype=torch.bfloat16)
    scale = out.view(torch.float32)[0, 0]  # aliases out's first 4 bytes
    with pytest.raises(ValueError, match="overlap"):
        moe_permute(x, ids, num_experts=e, a_scale=scale, out=out)


def test_zero_dim_a_scale_overlapping_workspace_buffers():
    """A 0-dim a_scale is never passed to the native op, so the native
    overlap checks never see it either: aliasing it with a workspace's own
    write buffer (m_counts, inv/permuted_idx, scratch) must still be caught
    in Python, or the scan/rank/gather would silently clobber the caller's
    scale instead of raising."""
    t, h, e, topk = 2, 8, 2, 1
    x = torch.randn(t, h, device=DEV, dtype=torch.bfloat16)
    ids = _random_topk(t, e, topk)
    ws = MoEPermuteWorkspace(max_tokens=t, topk=topk, num_local_experts=e,
                             hidden_size=h, dtype=torch.bfloat16, device=DEV)
    for buf in (ws.m_counts, ws.inv_permuted_idx, ws.permuted_idx, ws.scratch):
        scale = buf.view(torch.float32)[0]
        with pytest.raises(ValueError, match="overlap"):
            moe_permute(x, ids, num_experts=e, a_scale=scale, workspace=ws)


def test_expert_map_needs_num_local_experts():
    ids = _random_topk(4, 8, 2)
    x = torch.randn(4, 64, device=DEV, dtype=torch.bfloat16)
    emap = torch.arange(8, device=DEV, dtype=torch.int32)
    with pytest.raises(ValueError, match="num_local_experts"):
        moe_permute(x, ids, num_experts=8, expert_map=emap)


def test_num_experts_bound_checked_before_allocating():
    """A huge num_experts must be rejected before any m_counts / scratch
    allocation sized from it, not surfaced as an OOM."""
    ids = _random_topk(1, 8, 2)
    x = torch.randn(1, 64, device=DEV, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="num_experts"):
        moe_permute(x, ids, num_experts=2**31)
    with pytest.raises(ValueError, match="num_local_experts"):
        moe_permute(x, ids, num_experts=8, num_local_experts=2**31)
    with pytest.raises(ValueError, match="num_local_experts"):
        moe_permute(x, ids, num_experts=8, num_local_experts=0)


def test_one_element_a_scale_is_per_token():
    """Only a 0-dim scale is per tensor, at any T; [1] is a per-token [T] scale."""
    ids = _random_topk(2, 8, 2)
    x = torch.randn(2, 64, device=DEV, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="first dim must be T"):
        moe_permute(x, ids, num_experts=8, a_scale=torch.rand(1, device=DEV))
    one = _random_topk(1, 8, 2)
    scale = torch.rand(1, device=DEV)
    _, p_scale, _, _, _ = moe_permute(x[:1], one, num_experts=8, a_scale=scale)
    assert p_scale.shape == (2,) and torch.all(p_scale == scale)


def test_zero_hidden_still_writes_indices():
    ids = _random_topk(40, 8, 2)
    x = torch.empty(40, 0, device=DEV, dtype=torch.bfloat16)
    _check_permute(x, ids, moe_permute(x, ids, num_experts=8), 8, 8)


def test_workspace_refuses_to_allocate():
    """With a workspace a call that would need a new buffer raises instead."""
    e, topk, h = 8, 2, 256
    ws = MoEPermuteWorkspace(max_tokens=64, topk=topk, num_local_experts=e,
                             hidden_size=h, dtype=torch.bfloat16, device=DEV)
    x = torch.randn(32, h, device=DEV, dtype=torch.bfloat16)
    ids = _random_topk(32, e, topk)
    with pytest.raises(ValueError, match="contiguous"):
        moe_permute(x, ids.t().contiguous().t(), num_experts=e, workspace=ws)
    with pytest.raises(ValueError, match="a_scale"):
        moe_permute(x, ids, num_experts=e, workspace=ws,
                    a_scale=torch.rand(32, device=DEV))
    with pytest.raises(ValueError, match="pass `out`"):
        moe_permute(x.half(), ids, num_experts=e, workspace=ws)


def test_permute_and_unpermute_allocate_nothing_with_buffers():
    stats = getattr(torch.xpu, "memory_stats", None)
    if stats is None or "allocation.all.allocated" not in stats():
        pytest.skip("this torch has no XPU allocator statistics")
    e, topk, h = 16, 4, 512
    ws = MoEPermuteWorkspace(max_tokens=128, topk=topk, num_local_experts=e,
                             hidden_size=h, dtype=torch.bfloat16, device=DEV, scale_k=1)
    out = torch.empty(128, h, device=DEV, dtype=torch.bfloat16)
    for t in (128, 9):
        x = torch.randn(t, h, device=DEV, dtype=torch.bfloat16)
        ids = _random_topk(t, e, topk)
        w = torch.rand(t, topk, device=DEV)
        scale = torch.rand(t, device=DEV)
        torch.xpu.synchronize()
        before = stats()["allocation.all.allocated"]
        permuted, _, _, inv, _ = moe_permute(x, ids, num_experts=e, a_scale=scale, workspace=ws)
        moe_unpermute(permuted, w, inv, out=out[:t])
        torch.xpu.synchronize()
        assert stats()["allocation.all.allocated"] == before, f"T={t} allocated"


# -- Fused MoE layer: permute -> moe_gemm(W13) -> SiLU-and-mul -> moe_gemm(W2)
# -> unpermute against an fp32 per-expert reference, modelled on vllm-xpu-kernels
# tests/fused_moe/test_fused_moe_xe3.py (its shapes, 1/sqrt(K) data, bf16
# tolerance 2e-2). bf16 only: the Xe3 moe_gemm writes bf16 and takes no bias;
# a quantized layer also needs W2's activation scales packed on the device
# (W1's come from pad_a_scale, tested below).

_needs_moe_gemm = pytest.mark.skipif(
    not _available() or not hasattr(_C, "moe_gemm"), reason="needs the Xe3 bf16 moe_gemm")

# vllm-xpu-kernels' (5120, 8192, 16) shape's fp32 reference GEMMs hit a oneDNN
# XPU fp32 matmul bug on older oneDNN builds (`jit:gemm:any` returned wrong
# rows for products with fewer than 16 rows at large K; fixed by oneDNN
# v3.14.0 commit e30ded459c47537fbafb2c8331c0e4b5fd0b512e, torch
# 2.16.0a0+git564c8ec or newer). A mismatch there on an older build is the
# reference, not moe_gemm.
_FUSED_FULL_SHAPES = [(5120, 8192, 16), (256, 512, 8), (512, 1024, 16), (768, 2048, 64)]
_FUSED_FULL_M = [1, 4, 16, 8192]
FULL_SCOPE_PARAMS.update({
    # Grouped by weight shape so _fused_weights' cache holds for a whole group.
    "test_fused_moe": {
        "m,n,k,e,topk": [(m, n, k, e, t) for n, k, e in _FUSED_FULL_SHAPES
                         for m in _FUSED_FULL_M for t in (1, 2, 4, 8)],
    },
    "test_fused_moe_tile_overrides": {
        "m,n,k,e,topk": [(16, 512, 1024, 16, 2), (1024, 768, 2048, 64, 8)],
        "mid_tiling": [MidTiling.FORCE_ON, MidTiling.FORCE_OFF],
    },
    "test_fused_moe_expert_parallel": {"ep_rank": [0, 1, 2, 3]},
})
CI_SCOPE_PARAMS.update({
    "test_fused_moe": {"m,n,k,e,topk": [(16, 512, 1024, 16, 1), (128, 512, 1024, 16, 4)]},
    "test_fused_moe_tile_overrides": {
        "m,n,k,e,topk": [(16, 512, 1024, 16, 2)], "mid_tiling": [MidTiling.FORCE_OFF]},
    "test_fused_moe_expert_parallel": {"ep_rank": [0, 3]},
})


@functools.lru_cache(maxsize=1)
def _fused_weights(n, k, e):
    """bf16 W13 [E, 2N, K] and W2 [E, K, N], plain and prepacked once (as at load)."""
    from deepklox import prepack_moe_weights_xe3
    g = torch.Generator(device=DEV).manual_seed(n * 31 + k * 7 + e)
    f = 1.0 / math.sqrt(k)
    w13 = (torch.randn(e, 2 * n, k, device=DEV, generator=g) * f).to(torch.bfloat16)
    w2 = (torch.randn(e, k, n, device=DEV, generator=g) * f).to(torch.bfloat16)
    return w13, w2, prepack_moe_weights_xe3(w13), prepack_moe_weights_xe3(w2)


def _router(m, k, e, topk, seed):
    torch.manual_seed(seed)
    x = (torch.randn(m, k, device=DEV) / math.sqrt(k)).to(torch.bfloat16)
    topk_w, ids = torch.softmax(torch.randn(m, e, device=DEV), -1).topk(topk, dim=-1)
    return x, topk_w, ids.to(torch.int32)


def _silu_and_mul(h, inter):
    return (torch.nn.functional.silu(h[:, :inter].float()) * h[:, inter:].float()).to(h.dtype)


def _fused_moe(x, w13_p, w2_p, topk_w, ids, num_experts, inter, *, num_local_experts=None,
               expert_map=None, workspace=None, out=None, mid_tiling=None):
    # The whole T * topk buffer goes to moe_gemm, also with dropped routes:
    # it reads only the first sum(m_counts) rows.
    permuted, _, m_counts, inv, _ = moe_permute(
        x, ids, num_experts=num_experts, num_local_experts=num_local_experts,
        expert_map=expert_map, workspace=workspace)
    if mid_tiling is None:
        from deepklox import moe_gemm as gemm
    else:
        # The public moe_gemm has no tile override; the probe entry point does.
        gemm = functools.partial(_moe_gemm_probe, mid_tiling=mid_tiling)
    t = x.shape[0]
    h1 = gemm(permuted, w13_p, m_counts=m_counts, num_tokens=t)
    h2 = gemm(_silu_and_mul(h1, inter), w2_p, m_counts=m_counts, num_tokens=t)
    return moe_unpermute(h2, topk_w, inv, out=out)[0]


def _fused_moe_ref(x, w13, w2, topk_w, ids, first_expert=0):
    """fp32 per-expert MoE over the experts in w13 (global ids first_expert + e),
    rounding to bf16 where the kernels store: GEMM1, act, GEMM2.

    Each expert's two GEMMs run on at least 16 rows, zero-padded and sliced
    back off before accumulating: this repo's requirements.txt still pins
    torch==2.15.0+xpu, older than the oneDNN build above the comment's
    reference-GEMM bug needs, and at _FUSED_FULL_M's smallest M (1, 4) with
    _FUSED_FULL_SHAPES' large K (up to 8192) an expert routinely gets fewer
    than 16 tokens. The extra rows are zero, so SiLU-and-mul and the second
    GEMM leave them zero too; slicing them off before index_add_ is exact."""
    inter = w2.shape[2]
    ref = torch.zeros(x.shape, device=DEV, dtype=torch.float32)
    for e in range(w13.shape[0]):
        tok, slot = (ids == first_expert + e).nonzero(as_tuple=True)
        n = tok.numel()
        if n == 0:
            continue
        rows = x[tok].float()
        if n < 16:
            rows = torch.cat([rows, rows.new_zeros(16 - n, rows.shape[1])], dim=0)
        h = (rows @ w13[e].float().T).to(x.dtype)
        y = (_silu_and_mul(h, inter).float() @ w2[e].float().T).to(x.dtype)[:n]
        ref.index_add_(0, tok, topk_w[tok, slot].float().unsqueeze(1) * y.float())
    return ref


def _assert_fused_close(out, ref):
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)
    rel = ((out.float() - ref).norm() / ref.norm().clamp(min=1e-12)).item()
    assert rel < 1e-2, f"relative error {rel:.3e}"


@_needs_moe_gemm
@pytest.mark.parametrize("m,n,k,e,topk", _params("test_fused_moe", "m,n,k,e,topk"))
def test_fused_moe(m, n, k, e, topk):
    w13, w2, w13_p, w2_p = _fused_weights(n, k, e)
    x, topk_w, ids = _router(m, k, e, topk, seed=m + topk)
    out = _fused_moe(x, w13_p, w2_p, topk_w, ids, e, n)
    _assert_fused_close(out, _fused_moe_ref(x, w13, w2, topk_w, ids))


@_needs_moe_gemm
@pytest.mark.parametrize("m,n,k,e,topk",
                         _params("test_fused_moe_tile_overrides", "m,n,k,e,topk"))
@pytest.mark.parametrize("mid_tiling", _params("test_fused_moe_tile_overrides", "mid_tiling"),
                         ids=lambda v: v.name.lower())
def test_fused_moe_tile_overrides(m, n, k, e, topk, mid_tiling):
    w13, w2, w13_p, w2_p = _fused_weights(n, k, e)
    x, topk_w, ids = _router(m, k, e, topk, seed=m + topk)
    out = _fused_moe(x, w13_p, w2_p, topk_w, ids, e, n, mid_tiling=mid_tiling)
    _assert_fused_close(out, _fused_moe_ref(x, w13, w2, topk_w, ids))


@_needs_moe_gemm
@pytest.mark.parametrize("ep_rank", _params("test_fused_moe_expert_parallel", "ep_rank"))
def test_fused_moe_expert_parallel(ep_rank):
    """One rank of 4: expert_map keeps this rank's 4 of 16 experts, the other
    routes drop to -1 and the output holds only this rank's contribution."""
    m, n, k, e, topk, ep_size = 64, 512, 1024, 16, 2, 4
    local = e // ep_size
    w13, w2, _, _ = _fused_weights(n, k, e)
    first = ep_rank * local
    w13_l, w2_l = w13[first:first + local], w2[first:first + local]
    from deepklox import prepack_moe_weights_xe3
    w13_p, w2_p = prepack_moe_weights_xe3(w13_l), prepack_moe_weights_xe3(w2_l)
    x, topk_w, ids = _router(m, k, e, topk, seed=11)
    emap = torch.full((e,), -1, dtype=torch.int32, device=DEV)
    emap[first:first + local] = torch.arange(local, dtype=torch.int32, device=DEV)
    out = _fused_moe(x, w13_p, w2_p, topk_w, ids, e, n,
                     num_local_experts=local, expert_map=emap)
    _assert_fused_close(out, _fused_moe_ref(x, w13_l, w2_l, topk_w, ids, first_expert=first))


@_needs_moe_gemm
def test_fused_moe_with_workspace():
    """The hot-path form: one workspace and one output buffer reused across
    batch sizes, as a serving loop would."""
    n, k, e, topk = 512, 1024, 16, 4
    w13, w2, w13_p, w2_p = _fused_weights(n, k, e)
    ws = MoEPermuteWorkspace(max_tokens=256, topk=topk, num_local_experts=e,
                             hidden_size=k, dtype=torch.bfloat16, device=DEV)
    out_buf = torch.empty(256, k, device=DEV, dtype=torch.bfloat16)
    for m in (256, 5, 1, 100):
        x, topk_w, ids = _router(m, k, e, topk, seed=m)
        out = _fused_moe(x, w13_p, w2_p, topk_w, ids, e, n, workspace=ws, out=out_buf[:m])
        assert out.data_ptr() == out_buf.data_ptr()
        _assert_fused_close(out, _fused_moe_ref(x, w13, w2, topk_w, ids))


# -- pad_a_scale feeding the quantized moe_gemm: permute -> moe_gemm(W1) with
# the padded surface moe_permute wrote, against the same GEMM fed
# pack_moe_scales_xe3's surface (same bytes read, so bit-identical outputs).

def _pow2(shape):
    return 2.0 ** torch.randint(-3, 4, shape, device=DEV).float()


@functools.lru_cache(maxsize=2)
def _quant_gemm1(recipe, n, k, e):
    """(activation dtype, prepacked W1, packed B scale, A scale columns, A scale dtype);
    A scale columns 0 is a 1-D a_scale."""
    from deepklox import prepack_moe_weights_xe3
    from deepklox.moe_scales import (XE3_FP8_BLOCK_GROUP, XE3_INT4_INT8_GROUP_K,
                                     XE3_MX_GROUP_K, pack_moe_scales_xe3)
    g = torch.Generator(device=DEV).manual_seed(n + k + e)
    dummy_counts = torch.zeros(e, dtype=torch.int32, device=DEV)
    fp8 = torch.float8_e4m3fn
    if recipe in ("fp8_block", "mxfp8", "fp8_tensor"):
        w = (torch.randn(e, n, k, device=DEV, generator=g) * 0.1).to(fp8)
        if recipe == "fp8_block":
            grp = XE3_FP8_BLOCK_GROUP
            b_scale, sk, sdt, kw = _pow2((e, n // grp, k // grp)), k // grp, torch.float32, \
                dict(is_tensor=False, group_k=grp, group_n=grp)
        elif recipe == "mxfp8":
            sk, sdt = k // XE3_MX_GROUP_K, torch.float8_e8m0fnu
            b_scale, kw = _pow2((e, n, sk)).to(sdt), dict(is_tensor=False)
        else:
            sk, sdt = 0, torch.float8_e8m0fnu
            b_scale, kw = _pow2((e,)).to(sdt), dict(is_tensor=True)
        _, b_packed = pack_moe_scales_xe3(
            torch.empty(0, max(sk, 1), device=DEV).to(sdt), b_scale, dummy_counts, n, k, e,
            **kw)
        return fp8, prepack_moe_weights_xe3(w), b_packed, sk, sdt
    sdt = torch.float16 if recipe == "int4_int8_fp16" else torch.float32
    w = torch.randint(0, 256, (e, n, k // 2), dtype=torch.uint8, device=DEV, generator=g)
    _, b_packed = pack_moe_scales_xe3(
        torch.empty(0, 1, device=DEV).to(sdt), _pow2((e, n, 1)).to(sdt), dummy_counts, n, k,
        e, is_tensor=False, group_k=XE3_INT4_INT8_GROUP_K, group_n=1)
    return torch.int8, prepack_moe_weights_xe3(w, activation_dtype=torch.int8), b_packed, 0, sdt


def _quant_x(t, k, a_dtype, scale_k, scale_dtype=torch.float32):
    if a_dtype == torch.int8:
        x = torch.randint(-128, 128, (t, k), dtype=torch.int8, device=DEV)
    else:
        x = (torch.randn(t, k, device=DEV) * 0.1).to(a_dtype)
    scale = _pow2((t, scale_k)) if scale_k > 0 else _pow2((t,))
    return x, scale.to(scale_dtype)


def _ref_a_scale(ref_a, scale):
    """The packed surface in the rank moe_gemm dispatches on (1-D: per-token fp8)."""
    return ref_a if _is_tensor_scale(scale) else ref_a.view(1, -1)


def _pads(recipe):
    """moe_gemm reads fp8_block's A scales unpadded, every other recipe's padded."""
    return recipe != "fp8_block"


def _a_scale_ref(recipe, scale, perm, m_counts, topk, scale_k):
    """moe_gemm's a_scale for the first sum(m_counts) permuted rows, built on the
    host: the gathered rows (fp8_block) or pack_moe_scales_xe3's surface."""
    if not _pads(recipe):
        return scale[perm[: int(m_counts.sum())].long() // topk]
    ref_a, _ = _padded_scale_ref(scale, perm, m_counts, topk, max(scale_k, 1))
    return _ref_a_scale(ref_a, scale)


@_needs_moe_gemm
@pytest.mark.parametrize("recipe", ["fp8_block", "int4_int8", "int4_int8_fp16", "mxfp8",
                                    "fp8_tensor"])
def test_pad_a_scale_feeds_moe_gemm(recipe, monkeypatch):
    # The host count check also runs, on the worst-case-sized surface.
    monkeypatch.setenv("DEEPKLOX_MOE_VALIDATE", "1")
    from deepklox import moe_gemm
    n, k, e, t, topk = 128, 256, 16, 77, 4
    a_dtype, w_p, b_scale, scale_k, sdt = _quant_gemm1(recipe, n, k, e)
    torch.manual_seed(t)
    x, scale = _quant_x(t, k, a_dtype, scale_k, sdt)
    ids = _random_topk(t, e, topk)
    permuted, p_scale, m_counts, _, perm = moe_permute(
        x, ids, num_experts=e, a_scale=scale, pad_a_scale=_pads(recipe))
    out = moe_gemm(permuted, w_p, a_scale=p_scale, b_scale=b_scale, m_counts=m_counts)
    ref = moe_gemm(permuted, w_p,
                   a_scale=_a_scale_ref(recipe, scale, perm, m_counts, topk, scale_k),
                   b_scale=b_scale, m_counts=m_counts)
    assert torch.equal(out, ref)


def _half_expert_map(e):
    """EP-style map: this rank owns the odd global experts, local id = g // 2."""
    emap = torch.full((e,), -1, dtype=torch.int32, device=DEV)
    emap[1::2] = torch.arange(e // 2, dtype=torch.int32, device=DEV)
    return emap


def _off_rank_topk(tokens, experts, topk):
    """Routing to even experts only, none of which _half_expert_map keeps."""
    return _random_topk(tokens, experts // 2, topk) * 2


@_needs_moe_gemm
@pytest.mark.parametrize("recipe", ["mxfp8"])
def test_pad_a_scale_dropped_routes_feed_moe_gemm(recipe, monkeypatch):
    """With dropped routes, permuted[:M] and the first scale_a_max_elems(M, E, ...)
    elements of the padded surface give moe_gemm the packed surface's result."""
    monkeypatch.setenv("DEEPKLOX_MOE_VALIDATE", "1")
    from deepklox import moe_gemm
    from deepklox.moe_scales import scale_a_max_elems
    n, k, e, t, topk = 128, 256, 16, 77, 4
    local = e // 2
    a_dtype, w_p, b_scale, scale_k, sdt = _quant_gemm1(recipe, n, k, local)
    x, scale = _quant_x(t, k, a_dtype, scale_k, sdt)
    emap = torch.full((e,), -1, dtype=torch.int32, device=DEV)
    emap[1::2] = torch.arange(local, dtype=torch.int32, device=DEV)
    permuted, p_scale, m_counts, _, perm = moe_permute(
        x, _random_topk(t, e, topk), num_experts=e, num_local_experts=local,
        expert_map=emap, a_scale=scale, pad_a_scale=True)
    m = int(m_counts.sum())
    assert 0 < m < t * topk
    a_scale = p_scale[:, : scale_a_max_elems(m, local, scale_k, p_scale.element_size())]
    ref_a, _ = _padded_scale_ref(scale, perm, m_counts, topk, scale_k)
    out = moe_gemm(permuted[:m], w_p, a_scale=a_scale, b_scale=b_scale, m_counts=m_counts)
    ref = moe_gemm(permuted[:m], w_p, a_scale=_ref_a_scale(ref_a, scale), b_scale=b_scale,
                   m_counts=m_counts)
    assert torch.equal(out, ref)


@_needs_moe_gemm
def test_pad_a_scale_for_another_k_is_rejected(monkeypatch):
    """A surface padded for another scale_k is in the size bounds but matches
    neither the counts' size nor moe_permute's, so the host count check rejects it."""
    monkeypatch.setenv("DEEPKLOX_MOE_VALIDATE", "1")
    from deepklox import moe_gemm
    n, k, e, t, topk = 128, 512, 64, 2, 4
    a_dtype, w_p, b_scale, scale_k, sdt = _quant_gemm1("mxfp8", n, k, e)
    x, scale = _quant_x(t, k, a_dtype, scale_k // 2, sdt)
    permuted, p_scale, m_counts, _, _ = moe_permute(
        x, _random_topk(t, e, topk), num_experts=e, a_scale=scale, pad_a_scale=True)
    with pytest.raises(RuntimeError, match="moe_permute's"):
        moe_gemm(permuted, w_p, a_scale=p_scale, b_scale=b_scale, m_counts=m_counts)


@_needs_moe_gemm
def test_pad_a_scale_feeds_uniform_m():
    """With uniform_m, moe_gemm takes moe_permute's worst-case surface too."""
    from deepklox import moe_gemm
    n, k, e = 128, 256, 16
    a_dtype, w_p, b_scale, scale_k, sdt = _quant_gemm1("mxfp8", n, k, e)
    x, scale = _quant_x(2 * e, k, a_dtype, scale_k, sdt)
    ids = (torch.arange(2 * e, device=DEV, dtype=torch.int32) % e).view(-1, 1)
    permuted, p_scale, m_counts, _, perm = moe_permute(
        x, ids, num_experts=e, a_scale=scale, pad_a_scale=True)
    ref_a, _ = _padded_scale_ref(scale, perm, m_counts, 1, scale_k)
    out = moe_gemm(permuted, w_p, a_scale=p_scale, b_scale=b_scale, m_counts=m_counts,
                   uniform_m=2)
    ref = moe_gemm(permuted, w_p, a_scale=_ref_a_scale(ref_a, scale), b_scale=b_scale,
                   m_counts=m_counts, uniform_m=2)
    assert torch.equal(out, ref)


@_needs_moe_gemm
@pytest.mark.parametrize("dropped", [False, True], ids=["all_local", "expert_map"])
def test_pad_a_scale_moe_gemm_in_xpu_graph(dropped):
    """permute -> moe_gemm(W1) on the padded surface is captured once and
    replayed with new tokens and routing: no host sync in the step, also with
    dropped routes (the whole buffer goes to moe_gemm)."""
    from deepklox import moe_gemm
    t, topk, n, k, e = 64, 4, 128, 256, 16
    local, emap = (e // 2, _half_expert_map(e)) if dropped else (e, None)
    a_dtype, w_p, b_scale, scale_k, sdt = _quant_gemm1("mxfp8", n, k, local)
    ws = MoEPermuteWorkspace(max_tokens=t, topk=topk, num_local_experts=local, hidden_size=k,
                             dtype=a_dtype, device=DEV, scale_k=scale_k, scale_dtype=sdt,
                             pad_a_scale=True)
    x, scale = _quant_x(t, k, a_dtype, scale_k, sdt)
    ids = _random_topk(t, e, topk)
    out = torch.empty(t * topk, n, device=DEV, dtype=torch.bfloat16)

    def step():
        permuted, p_scale, m_counts, _, _ = moe_permute(
            x, ids, num_experts=e, num_local_experts=local, expert_map=emap, a_scale=scale,
            workspace=ws, pad_a_scale=True)
        moe_gemm(permuted, w_p, a_scale=p_scale, b_scale=b_scale, m_counts=m_counts, out=out,
                 num_tokens=t)

    s = torch.xpu.Stream()
    s.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(s):
        step()
        torch.xpu.synchronize()
        g = torch.xpu.XPUGraph()
        with torch.xpu.graph(g):
            step()
    torch.xpu.current_stream().wait_stream(s)

    # With dropped routes, replay 3 sends every token off this rank: out stays untouched.
    for seed in (1, 2, 3):
        torch.manual_seed(seed)
        new_x, new_scale = _quant_x(t, k, a_dtype, scale_k, sdt)
        x.copy_(new_x)
        scale.copy_(new_scale)
        all_dropped = dropped and seed == 3
        ids.copy_(_off_rank_topk(t, e, topk) if all_dropped else _random_topk(t, e, topk))
        out.fill_(7.0)
        g.replay()
        permuted, _, m_counts, _, perm = moe_permute(
            x, ids, num_experts=e, num_local_experts=local, expert_map=emap)
        m = int(m_counts.sum())
        if all_dropped:
            assert m == 0
            assert torch.all(out == 7.0), "every route dropped, but out was written"
            continue
        ref_a, _ = _padded_scale_ref(scale, perm, m_counts, topk, scale_k)
        ref = moe_gemm(permuted[:m], w_p, a_scale=ref_a.view(1, -1), b_scale=b_scale,
                       m_counts=m_counts)
        assert torch.equal(out[:m], ref), f"replay {seed}"


@_needs_moe_gemm
@pytest.mark.parametrize("recipe", ["fp8_block", "int4_int8", "mxfp8", "fp8_tensor"])
def test_dropped_routes_full_buffer_moe_gemm(recipe, monkeypatch):
    """With expert_map dropping routes, moe_gemm on moe_permute's whole buffer
    and padded surface equals moe_gemm on the valid rows alone, and leaves
    out's rows past sum(m_counts) untouched."""
    # The host count check runs too: the counts sum to fewer than a's rows.
    monkeypatch.setenv("DEEPKLOX_MOE_VALIDATE", "1")
    from deepklox import moe_gemm
    n, k, e, t, topk = 128, 256, 32, 77, 4
    local, emap = e // 2, _half_expert_map(e)
    a_dtype, w_p, b_scale, scale_k, sdt = _quant_gemm1(recipe, n, k, local)
    torch.manual_seed(t)
    x, scale = _quant_x(t, k, a_dtype, scale_k, sdt)
    ids = _random_topk(t, e, topk)
    permuted, p_scale, m_counts, _, perm = moe_permute(
        x, ids, num_experts=e, num_local_experts=local, expert_map=emap, a_scale=scale,
        pad_a_scale=_pads(recipe))
    m = int(m_counts.sum())
    assert 0 < m < t * topk
    out = torch.full((t * topk, n), 7.0, device=DEV, dtype=torch.bfloat16)
    moe_gemm(permuted, w_p, a_scale=p_scale, b_scale=b_scale, m_counts=m_counts, out=out,
             num_tokens=t)
    ref = moe_gemm(permuted[:m], w_p,
                   a_scale=_a_scale_ref(recipe, scale, perm, m_counts, topk, scale_k),
                   b_scale=b_scale, m_counts=m_counts)
    assert torch.equal(out[:m], ref)
    assert torch.all(out[m:] == 7.0), "rows past sum(m_counts) were written"


@_needs_moe_gemm
@pytest.mark.parametrize("recipe", ["fp8_block", "int4_int8", "mxfp8", "fp8_tensor"])
@pytest.mark.parametrize("t", [16, 77], ids=lambda t: f"t{t}")
def test_all_routes_dropped_moe_gemm(recipe, t):
    """Every route maps off this rank: sum(m_counts) == 0 on a non-empty a, and
    moe_gemm writes nothing (t16: a fits the decode kernel, t77: it does not)."""
    from deepklox import moe_gemm
    n, k, e, topk = 128, 256, 32, 4
    local, emap = e // 2, _half_expert_map(e)
    a_dtype, w_p, b_scale, scale_k, sdt = _quant_gemm1(recipe, n, k, local)
    torch.manual_seed(t)
    x, scale = _quant_x(t, k, a_dtype, scale_k, sdt)
    permuted, p_scale, m_counts, _, _ = moe_permute(
        x, _off_rank_topk(t, e, topk), num_experts=e, num_local_experts=local,
        expert_map=emap, a_scale=scale, pad_a_scale=_pads(recipe))
    assert int(m_counts.sum()) == 0
    out = torch.full((t * topk, n), 7.0, device=DEV, dtype=torch.bfloat16)
    for hints in (dict(), dict(num_tokens=t, decode=True)):
        moe_gemm(permuted, w_p, a_scale=p_scale, b_scale=b_scale, m_counts=m_counts, out=out,
                 **hints)
        assert torch.all(out == 7.0), hints


def _hints(t):
    return (dict(), dict(num_tokens=t), dict(decode=True), dict(decode=False),
            dict(num_tokens=t, decode=True), dict(num_tokens=t, decode=False))


def _hint_routing(t, e, topk, skewed):
    """Random distinct experts per token; skewed: expert 1 (local, also under
    _half_expert_map) is in every token's top-k, so it holds t rows."""
    scores = torch.rand(t, e, device=DEV)
    if skewed:
        scores[:, 1] = 2.0
    return scores.topk(topk, dim=1).indices.to(torch.int32)


@_needs_moe_gemm
@pytest.mark.parametrize("t,k", [(16, 512), (512, 512), (512, 2048)],
                         ids=["t16", "t512", "t512_k2048"])
@pytest.mark.parametrize("dropped", [False, True], ids=["all_local", "expert_map"])
@pytest.mark.parametrize("skewed", [False, True], ids=["random", "skewed"])
def test_moe_gemm_schedule_hints_keep_results(t, k, dropped, skewed):
    """num_tokens and decode only pick the schedule: every value gives the
    same output, on decode-sized (T <= 128 < T * topk) and prefill-sized
    batches, with and without dropped routes. 64 local experts so the decode
    plan can apply; skewed t512 forces it with decode=True on a 512-row expert.
    k2048 is past the work-stealing K threshold."""
    from deepklox import moe_gemm
    n, topk = 256, 8
    e = 128 if dropped else 64
    local, emap = (e // 2, _half_expert_map(e)) if dropped else (e, None)
    _, _, w13_p, _ = _fused_weights(n // 2, k, local)
    x, _, _ = _router(t, k, e, topk, seed=t)
    permuted, _, m_counts, _, _ = moe_permute(
        x, _hint_routing(t, e, topk, skewed), num_experts=e, num_local_experts=local,
        expert_map=emap)
    m = int(m_counts.sum())
    if skewed:
        assert int(m_counts.max()) == t
    ref = moe_gemm(permuted[:m], w13_p, m_counts=m_counts)
    for hints in _hints(t):
        out = moe_gemm(permuted, w13_p, m_counts=m_counts, **hints)
        assert torch.equal(out[:m], ref), hints


@_needs_moe_gemm
@pytest.mark.parametrize("recipe", ["fp8_block", "mxfp8"])
@pytest.mark.parametrize("t", [16, 512], ids=lambda t: f"t{t}")
def test_moe_gemm_schedule_hints_keep_results_scaled(recipe, t):
    """The hint check on scaled recipes: 64 local of 128 experts (the decode
    plan applies), one expert in every token's top-k, moe_permute's full
    buffer and its A scales."""
    from deepklox import moe_gemm
    n, k, e, topk = 128, 256, 128, 8
    local, emap = e // 2, _half_expert_map(e)
    a_dtype, w_p, b_scale, scale_k, sdt = _quant_gemm1(recipe, n, k, local)
    torch.manual_seed(t)
    x, scale = _quant_x(t, k, a_dtype, scale_k, sdt)
    permuted, p_scale, m_counts, _, _ = moe_permute(
        x, _hint_routing(t, e, topk, skewed=True), num_experts=e, num_local_experts=local,
        expert_map=emap, a_scale=scale, pad_a_scale=_pads(recipe))
    m = int(m_counts.sum())
    assert int(m_counts.max()) == t
    ref = moe_gemm(permuted, w_p, a_scale=p_scale, b_scale=b_scale, m_counts=m_counts)
    for hints in _hints(t):
        out = moe_gemm(permuted, w_p, a_scale=p_scale, b_scale=b_scale, m_counts=m_counts,
                       **hints)
        assert torch.equal(out[:m], ref[:m]), hints


@_needs_moe_gemm
def test_moe_gemm_rejects_bad_hints():
    from deepklox import moe_gemm
    _, _, w13_p, _ = _fused_weights(64, 128, 4)
    a = torch.randn(8, 128, device=DEV, dtype=torch.bfloat16)
    counts = torch.tensor([2, 2, 2, 2], dtype=torch.int32, device=DEV)
    with pytest.raises(RuntimeError, match="num_tokens must be >= 0"):
        moe_gemm(a, w13_p, m_counts=counts, num_tokens=-2)
    with pytest.raises(RuntimeError, match="decode must be -1"):
        moe_gemm(a, w13_p, m_counts=counts, decode=2)
