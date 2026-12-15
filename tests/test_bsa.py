# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""FP8, BF16, routed, and formal BSA API tests."""

import inspect
import math
import os

import pytest
import torch

import deepklox.bsa_interface as bsa_interface
from deepklox import (
    BSA,
    bsa_attention,
)
from deepklox.bsa_interface import (
    _bsa_bf16_head_chunk_size,
    _bsa_long_head_chunk_size,
    _bsa_requires_head_chunking,
)
from deepklox import _C
from deepklox.sageattn_interface import _is_cri

try:
    from .utils import get_scope_params
except ImportError:
    from utils import get_scope_params

_HAS_BSA64 = hasattr(_C, "bsa64_attn")
FP8_BLOCK = 64
E4M3_MAX = 448.0

_FP8_ORACLE_PARAMS = get_scope_params(
    {"default": {
        "ratios": [0.0, 0.5, 0.75],
        "shapes": [(300, 420), (257, 64), (64, 257), (512, 640), (200, 200)],
    }},
    {"default": {
        "ratios": [0.5],
        "shapes": [(96, 160)],
    }},
)


def _scale_exp(t):
    amax = float(t.abs().max())
    return math.ceil(math.log2(max(amax, 1e-30) / E4M3_MAX))


def _quantize(t):
    e = _scale_exp(t)
    return (t.float().cpu() / (2.0 ** e)).to(torch.float8_e4m3fn) \
        .float() * (2.0 ** e)


def _pool(t, s):
    tf = t.float().cpu()
    full, tail = s // FP8_BLOCK, s % FP8_BLOCK
    parts = []
    if full:
        parts.append(tf[:, :full * FP8_BLOCK].view(
            tf.shape[0], full, FP8_BLOCK, tf.shape[2]).mean(2))
    if tail:
        parts.append(tf[:, full * FP8_BLOCK:].mean(1, keepdim=True))
    return torch.cat(parts, dim=1)


def _fp8_clustered(heads, sq, skv, seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    def make(s):
        nb = -(-s // FP8_BLOCK)
        cent = torch.randn(heads, nb, 128, generator=g, device=device) * 6.0
        noise = torch.randn(1, heads, s, 128, generator=g, device=device) * 0.05
        return (noise + cent.repeat_interleave(FP8_BLOCK, dim=1)[:, :s, :]
                ).to(torch.bfloat16)
    return make(sq), make(skv), make(skv)


def _fp8_cos(a, b):
    a = a.reshape(-1).double()
    b = b.reshape(-1).double()
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


def _sage_quantize(q, k, v):
    qf, kf, vf = (x.float().cpu().squeeze(0) for x in (q, k, v))
    q_scale = (qf.abs().amax(-1) / E4M3_MAX).clamp_min(1e-8)
    groups = -(-kf.shape[1] // 16)
    k_pad = torch.zeros(kf.shape[0], groups * 16, 128)
    k_pad[:, :kf.shape[1]] = kf
    k_scale = (k_pad.view(kf.shape[0], groups, 16, 128)
               .abs().amax((2, 3)) / E4M3_MAX).clamp_min(1e-8)
    v_scale = (vf.abs().amax(1) / E4M3_MAX).clamp_min(1e-8)
    q8 = (qf / q_scale[..., None]).to(torch.float8_e4m3fn)
    k_rows = k_scale.repeat_interleave(16, 1)[:, :kf.shape[1]]
    k8 = (kf / k_rows[..., None]).to(torch.float8_e4m3fn)
    v8 = (vf / v_scale[:, None, :]).to(torch.float8_e4m3fn)

    def pack(x, rows):
        padded = -(-rows // FP8_BLOCK) * FP8_BLOCK
        out = torch.zeros(x.shape[0], padded, 128, dtype=torch.uint8)
        out[:, :rows] = x.view(torch.uint8)
        return out.flatten().to("xpu")

    dequant = (
        q8.float() * q_scale[..., None],
        k8.float() * k_rows[..., None],
        v8.float() * v_scale[:, None, :],
    )
    return (
        pack(q8, qf.shape[1]), pack(k8, kf.shape[1]), pack(v8, vf.shape[1]),
        q_scale.to("xpu"), k_scale.to("xpu"), v_scale.to("xpu"), dequant,
    )


def _prepared_fp8_oracle(q, k, v, counts, indices, block_size=FP8_BLOCK):
    heads, sq, _ = q.shape
    skv = k.shape[1]
    counts, indices = counts.cpu(), indices.cpu()
    out = torch.empty(heads, sq, 128)
    row = 0
    for h in range(heads):
        for qb in range(-(-sq // block_size)):
            begin, end = qb * block_size, min((qb + 1) * block_size, sq)
            mask = torch.zeros(skv, dtype=torch.bool)
            for block in indices[row, :int(counts[row])]:
                block = int(block)
                mask[block * block_size:min((block + 1) * block_size, skv)] = True
            scores = q[h, begin:end] @ k[h].T / math.sqrt(128)
            scores[:, ~mask] = float("-inf")
            out[h, begin:end] = torch.softmax(scores, -1) @ v[h]
            row += 1
    return out.unsqueeze(0)


def _cudnn_fp8_reference(q, k, v):
    q, k, v = (x.cpu().squeeze(0) for x in (q, k, v))
    qs = q.float().abs().amax(-1).clamp_min(1e-3) / E4M3_MAX
    qi = (torch.ones_like(qs).bfloat16() / qs.bfloat16()).bfloat16()
    q8 = (q * qi[..., None]).bfloat16().to(torch.float8_e4m3fn)
    # Match the upstream sequential 256-token partial sums.
    chunks = []
    for start in range(0, k.shape[1], 256):
        partial = torch.zeros_like(k[:, 0], dtype=torch.float32)
        for token in range(start, min(start + 256, k.shape[1])):
            partial += k[:, token].float()
        chunks.append(partial)
    mean = torch.zeros_like(chunks[0])
    for partial in chunks:
        mean += partial
    mean /= k.shape[1]
    kp = torch.nn.functional.pad(k.float(), (0, 0, 0, (-k.shape[1]) % 16))
    kc = kp - mean[:, None]
    ks = kc.reshape(k.shape[0], -1, 16, 128).abs().amax((2, 3))
    ks = ks.clamp_min(1e-3) / E4M3_MAX
    k8 = (kc / ks.repeat_interleave(16, dim=1)[..., None]).to(torch.float8_e4m3fn)
    vs = v.float().abs().amax(1).clamp_min(1e-3) / E4M3_MAX
    v8 = (v * (1.0 / vs).bfloat16()[:, None]).bfloat16().to(torch.float8_e4m3fn)
    return q8, k8[:, :k.shape[1]], v8, qs, ks, vs


def _assert_cudnn_quantization(q, k, v, layout, storage_offset=0):
    expected = _cudnn_fp8_reference(q, k, v)
    inputs = tuple(
        (x if layout == "HND" else x.transpose(1, 2).contiguous()).to("xpu")
        for x in (q, k, v)
    )
    if storage_offset:
        inputs = tuple(
            torch.empty(
                x.numel() + storage_offset, dtype=x.dtype, device=x.device
            )[storage_offset:].view(x.shape).copy_(x)
            for x in inputs
        )
        assert all(x.is_contiguous() for x in inputs)
        assert all(x.storage_offset() == storage_offset for x in inputs)
    actual = _C.bsa64_prepare_sage_qrow_k16(*inputs, layout == "NHD")
    for result, reference in zip(actual[3:], expected[3:]):
        torch.testing.assert_close(result.cpu(), reference, rtol=1e-6, atol=0)
    for result, reference, seq in zip(
        actual[:3], expected[:3], (q.shape[2], k.shape[2], v.shape[2])
    ):
        unpacked = result.cpu().reshape(q.shape[1], -1, 128)
        torch.testing.assert_close(
            unpacked[:, :seq], reference.view(torch.uint8), rtol=0, atol=0
        )
        assert torch.count_nonzero(unpacked[:, seq:]) == 0


def _requires_bsa64():
    if not (_HAS_BSA64 and torch.xpu.is_available() and _is_cri()):
        pytest.skip("needs the BSA64 backend on an Xe3P device")


def _metadata_only_runs_inputs(sq, skv, ratio, selection):
    """Independent exact ranks cover dense, encodable and generic routes."""
    heads = 5
    kv_blocks = math.ceil(skv / FP8_BLOCK)
    ranks = list(range(kv_blocks))
    if selection == "two-runs":
        ranks = [5, 6, 0, 1, 2, 3, 4]  # Top three IDs: [0, 1, 6].
    elif selection == "generic":
        ranks = [4, 0, 5, 1, 2, 6, 3]  # [0, 2, 5]: neither two runs nor stride.
    assert len(ranks) == kv_blocks
    q = torch.zeros((1, heads, sq, 128), dtype=torch.bfloat16)
    k = torch.zeros((1, heads, skv, 128), dtype=torch.bfloat16)
    q[..., 0] = torch.arange(1, heads + 1).view(1, heads, 1)
    block_ids = torch.arange(skv) // FP8_BLOCK
    k[..., 0] = torch.tensor(ranks, dtype=torch.bfloat16)[block_ids]
    generator = torch.Generator().manual_seed(7471 + sq + skv)
    v = (torch.randint(
        -8, 9, (1, heads, skv, 128), generator=generator
    ).float() / 16).bfloat16()
    selected = max(1, math.floor((1.0 - ratio) * kv_blocks))
    keep = sorted(sorted(
        range(kv_blocks), key=lambda block: ranks[block], reverse=True
    )[:selected])
    rows = heads * math.ceil(sq / FP8_BLOCK)
    counts = torch.full((rows,), selected, dtype=torch.int32)
    indices = torch.tensor(keep, dtype=torch.int32).expand(rows, -1).contiguous()
    return (q, k, v), counts, indices


@pytest.mark.parametrize("layout,sq,skv,selection,ratio", [
    ("HND", 128, 448, "two-runs", 0.5),
    ("NHD", 131, 385, "generic", 0.5),
])
@pytest.mark.parametrize("policy", ["0", "1"])
def test_metadata_only_prepare_chains_to_native_attention(
    layout, sq, skv, selection, ratio, policy
):
    _requires_bsa64()
    route_optimized = policy == "1"
    cpu_inputs, expected_counts, expected_indices = _metadata_only_runs_inputs(
        sq, skv, ratio, selection
    )
    nhd = layout == "NHD"
    stream = torch.xpu.Stream()
    with torch.xpu.stream(stream):
        inputs = tuple(
            (tensor.transpose(1, 2).contiguous() if nhd else tensor).to("xpu")
            for tensor in cpu_inputs
        )
        q8, k8, v8, counts, indices, scales = _C.bsa64_prepare(
            *inputs, nhd, ratio, route_optimized
        )
        assert counts.dtype == indices.dtype == torch.int32
        assert counts.is_contiguous() and indices.is_contiguous()
        snapshots = (counts.clone(), indices.clone(), indices.sum(-1))
        out = torch.empty_like(inputs[0])
        # Consume preparation's async metadata without an intervening host
        # read or explicit wait. This prepared entry uses generic traversal.
        _C.bsa64_attn_prepared(
            q8, k8, v8, counts, indices, out, nhd, skv, *scales.tolist()
        )
        del q8, k8, v8, counts, indices, scales
        # Allocation churn after releasing preparation buffers also checks
        # lifetimes. Native forward must retain its CPU runs policy/gate.
        native_out = torch.empty_like(inputs[0])
        _C.bsa64_attn(*inputs, native_out, nhd, ratio, 2)
        consumed = out.clone()
        del out, inputs
    stream.synchronize()  # Final drain only, after both consumers are queued.
    for actual, expected in zip(snapshots, (
        expected_counts, expected_indices, expected_indices.sum(-1),
    )):
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    actual = consumed.cpu()
    torch.testing.assert_close(actual, native_out.cpu(), rtol=0, atol=0)
    assert torch.isfinite(actual).all().item()
    reference = _prepared_fp8_oracle(
        *(_quantize(tensor).squeeze(0) for tensor in cpu_inputs),
        expected_counts, expected_indices,
    )
    if nhd:
        actual = actual.transpose(1, 2)
    assert _fp8_cos(actual, reference) > 0.995


@pytest.mark.parametrize("layout,sq,skv,selection,ratio", [
    ("HND", 128, 448, "two-runs", 0.5),
    ("NHD", 131, 385, "generic", 0.5),
])
@pytest.mark.parametrize("policy", ["0", "1"])
def test_metadata_only_routing_chains_to_sage_attention(
    layout, sq, skv, selection, ratio, policy
):
    _requires_bsa64()
    route_optimized = policy == "1"
    cpu_inputs, expected_counts, expected_indices = _metadata_only_runs_inputs(
        sq, skv, ratio, selection
    )
    nhd = layout == "NHD"
    stream = torch.xpu.Stream()
    with torch.xpu.stream(stream):
        inputs = tuple(
            (tensor.transpose(1, 2).contiguous() if nhd else tensor).to("xpu")
            for tensor in cpu_inputs
        )
        counts, indices = _C.bsa64_routing(*inputs[:2], nhd, ratio, route_optimized)
        snapshots = (counts.clone(), indices.clone(), indices.sum(-1))
        # Keep the real route -> Sage preparation -> attention chain, with
        # no host metadata read or extra drain between these operations.
        prepared = bsa_interface._prepare_sage_qrow_k16(
            *inputs, counts, indices, layout
        )
        optimized = bsa_interface._attention_sage_prepared(
            prepared, optimize_runs=True, head_chunk_size=2
        )
        generic = bsa_interface._attention_sage_prepared(
            prepared, optimize_runs=False, head_chunk_size=2
        )
        del prepared, counts, indices, inputs
        consumed = optimized + generic
    stream.synchronize()
    for actual, expected in zip(snapshots, (
        expected_counts, expected_indices, expected_indices.sum(-1),
    )):
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    actual = optimized.cpu()
    torch.testing.assert_close(actual, generic.cpu(), rtol=0, atol=0)
    assert torch.isfinite(consumed).all().item()
    q8, k8, v8, qs, ks, vs = _cudnn_fp8_reference(*cpu_inputs)
    reference = _prepared_fp8_oracle(
        q8.float() * qs[..., None],
        k8.float() * ks.repeat_interleave(16, dim=1)[:, :skv, None],
        v8.float() * vs[:, None], expected_counts, expected_indices,
    )
    if nhd:
        actual = actual.transpose(1, 2)
    assert _fp8_cos(actual, reference) > 0.995


def _fp8_oracle(q, k, v, ratio, block_size=FP8_BLOCK):
    """Attention over the kernel router's OWN emitted metadata, on the
    BF16 operands (the suite's selected-set oracle at 64 granularity)."""
    heads = q.shape[1]
    sq, skv = q.shape[2], k.shape[2]
    qb = -(-sq // block_size)
    counts, indices = _C.bsa64_routing(
        q, k, False, float(ratio), True, block_size
    )
    counts, indices = counts.cpu(), indices.cpu()
    q_ref, k_ref, v_ref = q.float().cpu(), k.float().cpu(), v.float().cpu()
    scale = 1.0 / math.sqrt(128)
    out = torch.empty(heads, sq, 128, dtype=torch.float32)
    row = 0
    for h in range(heads):
        for b in range(qb):
            qs, qe = b * block_size, min((b + 1) * block_size, sq)
            n = int(counts[row])
            allowed = sorted(int(x) for x in indices[row, :n])
            mask = torch.zeros(skv, dtype=torch.bool)
            for rb in allowed:
                mask[rb * block_size:min((rb + 1) * block_size, skv)] = True
            scores = (
                q_ref[0, h, qs:qe] @ k_ref[0, h].transpose(0, 1) * scale
            )
            scores[:, ~mask] = float("-inf")
            weights = torch.softmax(scores, dim=-1)
            out[h, qs:qe] = weights @ v_ref[0, h]
            row += 1
    return out.unsqueeze(0)


@pytest.mark.parametrize("ratio", _FP8_ORACLE_PARAMS["ratios"])
@pytest.mark.parametrize("sq,skv", _FP8_ORACLE_PARAMS["shapes"])
def test_kernel_matches_selected_fp8_oracle(sq, skv, ratio):
    _requires_bsa64()
    dev = torch.device("xpu")
    q, k, v = _fp8_clustered(2, sq, skv, 1000 + sq + skv + int(ratio * 100), dev)
    out = bsa_attention(q, k, v, sparsity=ratio, block_size=64)
    assert torch.isfinite(out).all()
    q8, k8, v8, qs, ks, vs = _cudnn_fp8_reference(q, k, v)
    counts, indices = _C.bsa64_routing(q, k, False, float(ratio), True)
    ref = _prepared_fp8_oracle(
        q8.float() * qs[..., None],
        k8.float() * ks.repeat_interleave(16, dim=1)[:, :skv, None],
        v8.float() * vs[:, None], counts, indices,
    )
    assert _fp8_cos(out.float().cpu(), ref) > 0.995, (sq, skv, ratio)


@pytest.mark.parametrize("cols,pattern", [
    (33, "all-equal"), (4097, "repeated"), (8192, "boundary-ties"),
    (8193, "all-equal"), (10897, "boundary-ties"),
    (16384, "boundary-ties"), (16385, "all-equal"), (16385, "boundary-ties"),
    (32768, "boundary-ties"), (32769, "all-equal"), (32769, "boundary-ties"),
])
def test_fp8_routing_boundary_ties_prefer_lower_ids(cols, pattern):
    _requires_bsa64()
    route_optimized = True
    heads = 2 if cols > 16385 else 5
    rows = 2 * heads
    scores = [1] * cols
    if pattern == "boundary-ties":
        scores[3] = scores[-1] = 2
    elif pattern == "repeated":
        scores = [col % 17 for col in range(cols)]
    ranked = sorted(range(cols), key=lambda col: (-scores[col], col))
    q = torch.zeros(
        (1, heads, 2 * FP8_BLOCK, 128), dtype=torch.bfloat16, device="xpu"
    )
    k = torch.zeros(
        (1, heads, cols * FP8_BLOCK, 128), dtype=torch.bfloat16, device="xpu"
    )
    q[..., 0] = 1
    k[..., 0] = torch.tensor(
        scores, dtype=torch.bfloat16, device="xpu"
    ).repeat_interleave(FP8_BLOCK)
    for selected in (1, cols // 2 + 2, cols - 1):
        # Stay inside the intended floor interval, without taking the dense path.
        ratio = 1.0 - (selected + 0.25) / cols
        assert math.floor((1.0 - ratio) * cols) == selected
        counts, indices = _C.bsa64_routing(q, k, False, ratio, route_optimized)
        # Independent CPU ordering: larger score first, lower ID breaks ties.
        expected = torch.tensor(
            sorted(ranked[:selected]), dtype=torch.int32
        ).expand(rows, -1)
        assert counts.dtype == indices.dtype == torch.int32
        assert counts.device == indices.device == q.device
        assert counts.is_contiguous() and indices.is_contiguous()
        torch.testing.assert_close(
            counts.cpu(), torch.full((rows,), selected, dtype=torch.int32),
            rtol=0, atol=0,
        )
        torch.testing.assert_close(indices.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("layout,cols,ratio", [
    ("HND", 5487, 0.5), ("NHD", 8192, 0.9),
    ("HND", 10897, 0.5),
])
def test_routing_policies_wide_metadata_chains_to_native_and_sage(
    layout, cols, ratio
):
    _requires_bsa64()
    heads, sq, skv = 5, 65, cols * FP8_BLOCK - 7
    selected = max(1, math.floor((1.0 - ratio) * cols))
    all_ids = torch.arange(cols, dtype=torch.int32)
    expected_ids = []
    for head in range(heads):
        ranks = (all_ids + 37 * head) % cols
        for qb in range(2):
            positive = (head + qb) % 2 == 0
            keep = ranks >= cols - selected if positive else ranks < selected
            expected_ids.append(all_ids[keep])
    expected_ids = torch.stack(expected_ids)
    nhd = layout == "NHD"
    snapshots, native_outputs, sage_outputs = [], [], []
    stream = torch.xpu.Stream()
    with torch.xpu.stream(stream):
        q = torch.zeros((1, heads, sq, 128), dtype=torch.bfloat16, device="xpu")
        k = torch.zeros((1, heads, skv, 128), dtype=torch.bfloat16, device="xpu")
        for head in range(heads):
            sign = 1 if head % 2 == 0 else -1
            q[0, head, :, 0] = sign
        q[:, :, 64:].neg_()
        blocks = torch.arange(skv, dtype=torch.int32, device="xpu") // FP8_BLOCK
        for head in range(heads):
            ranks = (blocks + 37 * head) % cols
            # Keep distinct BF16 ranks below 2: this exercises wide metadata,
            # not extreme attention logits. Score rounding is tested separately.
            k[0, head, :, 0] = (
                ranks + 0x4000 - cols
            ).to(torch.int16).view(torch.bfloat16)
        v = torch.randn(
            k.shape, dtype=torch.bfloat16, device="xpu",
            generator=torch.Generator(device="xpu").manual_seed(7597 + cols),
        )
        if nhd:
            q, k, v = (tensor.transpose(1, 2).contiguous() for tensor in (q, k, v))
        for flag_value in ("0", "1"):
            route_optimized = flag_value == "1"
            counts, ids = _C.bsa64_routing(q, k, nhd, ratio, route_optimized)
            snapshots.append((counts.clone(), ids.clone()))
            native = torch.empty_like(q)
            _C.bsa64_metadata_fwd(q, k, v, ids, counts, native, nhd, 1)
            prepared = bsa_interface._prepare_sage_qrow_k16(q, k, v, counts, ids, layout)
            sage = bsa_interface._attention_sage_prepared(
                prepared, optimize_runs=False, head_chunk_size=1
            )
            native_outputs.append(native.clone())
            sage_outputs.append(sage.clone())
            del prepared, counts, ids, native, sage
        del q, k, v
    stream.synchronize()
    for counts, ids in snapshots:
        torch.testing.assert_close(ids.cpu(), expected_ids, rtol=0, atol=0)
        assert torch.all(counts == selected).item()
    for consumer, (before, after) in zip(
        ("native", "sage"), (native_outputs, sage_outputs)
    ):
        assert torch.isfinite(before).all().item(), f"{consumer}: legacy output"
        assert torch.isfinite(after).all().item(), f"{consumer}: optimized output"
        torch.testing.assert_close(after, before, rtol=0, atol=0)


@pytest.mark.parametrize("block_size", [64])
def test_fp8_metadata_route_blocks_and_tails(block_size):
    _requires_bsa64()
    device = torch.device("xpu")
    heads, sq, skv = 2, 257, 513
    q, k, v = _fp8_clustered(
        heads, sq, skv, 6100 + block_size, device
    )
    q_blocks = math.ceil(sq / block_size)
    kv_blocks = math.ceil(skv / block_size)
    selected = min(2, kv_blocks)
    indices = torch.arange(
        selected, dtype=torch.int32, device=device
    ).view(1, 1, 1, selected).expand(
        1, heads, q_blocks, selected
    ).contiguous()
    sizes = torch.full(
        (kv_blocks,), block_size, dtype=torch.int32, device=device
    )
    sizes[-1] = skv - (kv_blocks - 1) * block_size
    out = BSA.block_sparse_attention_fp8_forward(
        q,
        k,
        v,
        indices,
        block_sparse_num=selected,
        block_sizes=sizes,
        sparse_block_size=block_size,
    )["o_tensor"]
    q8, k8, v8, qs, ks, vs = _cudnn_fp8_reference(q, k, v)
    counts = torch.full(
        (heads * q_blocks,), selected, dtype=torch.int32
    )
    ref = _prepared_fp8_oracle(
        q8.float() * qs[..., None],
        k8.float() * ks.repeat_interleave(16, dim=1)[:, :skv, None],
        v8.float() * vs[:, None],
        counts,
        indices.view(heads * q_blocks, selected),
        block_size,
    )
    assert torch.isfinite(out).all()
    assert _fp8_cos(out.float().cpu(), ref) > 0.995


@pytest.mark.parametrize("block_size", [64])
@pytest.mark.parametrize("layout", ["HND", "NHD"])
def test_fp8_routed_route_blocks_and_layouts(block_size, layout):
    _requires_bsa64()
    device = torch.device("xpu")
    q, k, v = _fp8_clustered(2, 257, 513, 6200 + block_size, device)
    q_hnd, k_hnd, v_hnd = q, k, v
    if layout == "NHD":
        q = q.transpose(1, 2).contiguous()
        k = k.transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()
    out = bsa_attention(
        q,
        k,
        v,
        tensor_layout=layout,
        sparsity=0.5,
        block_size=block_size,
        head_chunk_size=1,
    )
    if layout == "NHD":
        out = out.transpose(1, 2).contiguous()
    counts, indices = _C.bsa64_routing(
        q_hnd, k_hnd, False, 0.5, True, block_size
    )
    q8, k8, v8, qs, ks, vs = _cudnn_fp8_reference(q_hnd, k_hnd, v_hnd)
    ref = _prepared_fp8_oracle(
        q8.float() * qs[..., None],
        k8.float() * ks.repeat_interleave(16, dim=1)[:, :513, None],
        v8.float() * vs[:, None],
        counts,
        indices,
        block_size,
    )
    assert torch.isfinite(out).all()
    assert _fp8_cos(out.float().cpu(), ref) > 0.995


@pytest.mark.parametrize("sparsity", [0.0, 0.5])
def test_dense_fp8_random_input_uses_cudnn_sage_scales(sparsity):
    _requires_bsa64()
    dev = torch.device("xpu")
    generator = torch.Generator(device=dev).manual_seed(20261007)
    shape = (1, 2, 512, 128)
    q, k, v = (
        torch.randn(
            shape, generator=generator, device=dev, dtype=torch.bfloat16
        )
        for _ in range(3)
    )
    out = bsa_attention(q, k, v, sparsity=sparsity, block_size=64)
    ref = _fp8_oracle(q, k, v, sparsity)
    assert _fp8_cos(out.float().cpu(), ref) > 0.995


def test_interleaved_dense_and_sparse_phases():
    """Regression: the flaky H40 DEVICE_LOST needed dense and sparse phases
    interleaved in one process (allocation churn). Runs that pattern at mid
    size; with the all-encodable gate the router data uses the list walk, so
    every call must simply survive and stay finite."""
    _requires_bsa64()
    dev = torch.device("xpu")
    q, k, v = _fp8_clustered(8, 1500, 1568, 77, dev)
    for r in range(3):
        for ratio in (0.0, 0.5, 0.0, 0.75):
            out = bsa_attention(q, k, v, sparsity=ratio, block_size=64)
            torch.xpu.synchronize(dev)
            assert torch.isfinite(out).all(), (r, ratio)


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("sq,skv,ratio", [(300, 420, 0.5), (257, 64, 0.75)])
def test_vllm_api_matches_routed_cudnn_api(layout, sq, skv, ratio):
    _requires_bsa64()
    dev = torch.device("xpu")
    q_hnd, k_hnd, v_hnd = _fp8_clustered(
        4, sq, skv, 2468 + sq + skv, dev
    )
    _, indices = _C.bsa64_routing(q_hnd, k_hnd, False, ratio, True)
    metadata = indices.view(
        1, q_hnd.shape[1], math.ceil(sq / FP8_BLOCK), indices.shape[1]
    )
    if layout == "NHD":
        q = q_hnd.transpose(1, 2).contiguous()
        k = k_hnd.transpose(1, 2).contiguous()
        v = v_hnd.transpose(1, 2).contiguous()
    else:
        q, k, v = q_hnd, k_hnd, v_hnd
    direct = BSA.block_sparse_attention_fp8_forward(
        q,
        k,
        v,
        metadata,
        block_sparse_num=metadata.shape[-1],
        layout="bhsd" if layout == "HND" else "bshd",
    )["o_tensor"]
    actual = bsa_attention(
        q,
        k,
        v,
        tensor_layout=layout,
        sparsity=ratio,
        block_size=FP8_BLOCK,
        head_chunk_size=2,
    )
    assert torch.equal(actual, direct)


@pytest.mark.parametrize("optimize_runs", [False, True])
def test_direct_qrow_k16_sage_matches_reference(optimize_runs):
    _requires_bsa64()
    q, k, v = _fp8_clustered(2, 131, 145, 4246, torch.device("xpu"))
    counts, indices = _C.bsa64_routing(q, k, False, 0.5, True)
    prepared = bsa_interface._prepare_sage_qrow_k16(
        q, k, v, counts, indices
    )
    assert tuple(prepared.q_scale.shape) == (2, 131)
    expected_q_scale = (
        q[0].float().abs().amax(dim=-1).clamp_min(1.0e-3) / E4M3_MAX
    )
    torch.testing.assert_close(
        prepared.q_scale.cpu(), expected_q_scale.cpu(), rtol=1e-6, atol=0
    )
    _, _, _, _, expected_k_scale, _ = _cudnn_fp8_reference(q, k, v)
    torch.testing.assert_close(
        prepared.k_scale.cpu(), expected_k_scale.cpu(), rtol=2e-5, atol=0
    )
    out = bsa_interface._attention_sage_prepared(
        prepared, optimize_runs=optimize_runs
    )
    ref = _prepared_fp8_oracle(
        q.float().cpu().squeeze(0), k.float().cpu().squeeze(0),
        v.float().cpu().squeeze(0), counts, indices,
    )
    assert torch.isfinite(out).all()
    assert _fp8_cos(out.float().cpu(), ref) > 0.999


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("sq,skv", [(64, 64), (131, 145), (65, 257)])
def test_cudnn_quantizer_matches_reference(layout, sq, skv):
    _requires_bsa64()
    generator = torch.Generator().manual_seed(913)
    q, k, v = (
        (torch.randint(-32, 33, (1, 2, seq, 128), generator=generator).float() / 16)
        .bfloat16()
        for seq in (sq, skv, skv)
    )
    k += torch.arange(128).remainder(7).bfloat16()
    v[..., 0] = 0
    v[..., 1] *= 1e-5
    _assert_cudnn_quantization(q, k, v, layout)


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("storage_offset", [1, 8, 32])
def test_cudnn_quantizer_storage_offsets(layout, storage_offset):
    _requires_bsa64()
    generator = torch.Generator().manual_seed(7401)
    q, k, v = (
        torch.randn((1, 2, seq, 128), generator=generator).bfloat16()
        for seq in (65, 257, 257)
    )
    k += torch.arange(128).remainder(7).bfloat16()
    _assert_cudnn_quantization(q, k, v, layout, storage_offset)


@pytest.mark.parametrize("layout", ["HND", "NHD"])
def test_cudnn_quantizer_all_finite_q_maxima(layout):
    _requires_bsa64()
    maxima = torch.arange(0x7F80, dtype=torch.int16).view(torch.bfloat16)
    fractions = torch.arange(-64, 64, dtype=torch.float32) / 64
    q = (maxima.float()[:, None] * fractions).bfloat16()
    q = q.reshape(1, 2, -1, 128)
    generator = torch.Generator().manual_seed(8913)
    k, v = (
        torch.randn((1, 2, 16, 128), generator=generator).bfloat16()
        for _ in range(2)
    )
    _assert_cudnn_quantization(q, k, v, layout)


@pytest.mark.parametrize("layout", ["HND", "NHD"])
def test_cudnn_quantizer_e4m3_midpoints(layout):
    _requires_bsa64()
    values = torch.arange(127, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    midpoints = ((values[1:] + values[:-1]) * 0.5).bfloat16()
    patterns = torch.stack((
        torch.nextafter(midpoints, torch.full_like(midpoints, -float("inf"))),
        midpoints,
        torch.nextafter(midpoints, torch.full_like(midpoints, float("inf"))),
    ))
    patterns = torch.cat((
        patterns, torch.tensor([[448, -448]]).bfloat16().expand(3, -1)
    ), dim=1)
    tokens = torch.arange(48)
    signs = torch.where(tokens.remainder(16) < 8, 1, -1)
    k = (patterns[tokens // 16] * signs[:, None]).unsqueeze(0)
    k = (k * torch.tensor([2.0 ** -8, 1.0, 2.0 ** 8])[:, None, None])
    k = k.bfloat16().unsqueeze(0)
    # Opposite row pairs keep the K mean zero and each block scale a power of two.
    _assert_cudnn_quantization(k[:, :, :32].contiguous(), k, k.clone(), layout)


def test_cudnn_large_orthogonal_qk_scales():
    _requires_bsa64()
    q = torch.full((1, 1, 64, 128), 2.0 ** 100, dtype=torch.bfloat16)
    k = q.clone()
    k[..., 64:] *= -1
    k[:, :, 1::2] *= -1
    generator = torch.Generator().manual_seed(117)
    v = torch.randn(q.shape, generator=generator).bfloat16()
    _, _, v8, _, _, vs = _cudnn_fp8_reference(q, k, v)
    expected = (v8.float() * vs[:, None]).mean(1)[None, :, None]
    counts = torch.ones(1, dtype=torch.int32, device="xpu")
    indices = torch.zeros((1, 1), dtype=torch.int32, device="xpu")
    prepared = bsa_interface._prepare_sage_qrow_k16(
        q.to("xpu"), k.to("xpu"), v.to("xpu"), counts, indices
    )
    actual = bsa_interface._attention_sage_prepared(prepared, optimize_runs=True)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(
        actual.cpu(), expected.expand_as(q).bfloat16(), rtol=0, atol=0
    )


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("partitions", [1, 8])
def test_cudnn_late_extreme_logits(monkeypatch, sign, partitions):
    _requires_bsa64()
    monkeypatch.setenv("DEEPKLOX_BSA64_DEBUG_KV_PARTITIONS", str(partitions))
    q = torch.ones((1, 2, 128, 128), dtype=torch.bfloat16, device="xpu")
    k = torch.zeros((1, 2, 192, 128), dtype=torch.bfloat16, device="xpu")
    k[:, :, 64:128] = sign * 16
    k[:, :, 128:] = -sign * 16
    v = torch.ones_like(k)
    v[:, :, 64:128] = 5 if sign > 0 else -2
    v[:, :, 128:] = 5 if sign < 0 else -2
    indices = torch.arange(3, dtype=torch.int32, device="xpu").repeat(4, 1)
    counts = torch.full((4,), 3, dtype=torch.int32, device="xpu")
    prepared = bsa_interface._prepare_sage_qrow_k16(q, k, v, counts, indices)
    actual = bsa_interface._attention_sage_prepared(prepared, optimize_runs=True)
    torch.testing.assert_close(actual, torch.full_like(q, 5), rtol=0, atol=0)


@pytest.mark.parametrize("magnitude", [0.25, 1.0])
def test_cudnn_random_attention_quantized_oracle(magnitude):
    _requires_bsa64()
    generator = torch.Generator().manual_seed(119)
    q = (torch.randn((1, 3, 128, 128), generator=generator) * magnitude).bfloat16()
    k = (torch.randn((1, 3, 256, 128), generator=generator) * magnitude).bfloat16()
    v = torch.randn(k.shape, generator=generator).bfloat16()
    q8, k8, v8, qs, ks, vs = _cudnn_fp8_reference(q, k, v)
    q_ref = q8.float() * qs[..., None]
    k_ref = k8.float() * ks.repeat_interleave(16, dim=1)[..., None]
    v_ref = v8.float() * vs[:, None]
    scores = q_ref @ k_ref.transpose(-1, -2) / math.sqrt(128)
    assert scores.min() > math.log(1 / 512)
    assert scores.max() < math.log(400)
    indices = torch.tensor([0, 2], dtype=torch.int32, device="xpu").repeat(6, 1)
    counts = torch.full((6,), 2, dtype=torch.int32, device="xpu")
    prepared = bsa_interface._prepare_sage_qrow_k16(
        q.to("xpu"), k.to("xpu"), v.to("xpu"), counts, indices
    )
    actual = bsa_interface._attention_sage_prepared(prepared, optimize_runs=True)
    expected = _prepared_fp8_oracle(q_ref, k_ref, v_ref, counts, indices)
    assert torch.isfinite(actual).all()
    assert _fp8_cos(actual.cpu().float(), expected) > 0.995


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("seed", [17, 109])
def test_cudnn_quantizer_wide_dynamic_range(layout, seed):
    _requires_bsa64()
    generator = torch.Generator().manual_seed(seed)
    inputs = []
    for seq in (129, 513, 513):
        values = torch.randn(1, 4, seq, 128, generator=generator)
        powers = torch.randint(
            -24, 25, (1, 4, math.ceil(seq / 16), 1), generator=generator
        ).repeat_interleave(16, dim=2)[:, :, :seq]
        inputs.append(torch.ldexp(values, powers).bfloat16())
    _assert_cudnn_quantization(*inputs, layout)


@pytest.mark.parametrize("layout", ["HND", "NHD"])
def test_cudnn_preparation_respects_stream_ordering(layout):
    _requires_bsa64()
    heads, sq, skv = 3, 131, 145
    cpu_inputs = _fp8_clustered(heads, sq, skv, 629, torch.device("cpu"))
    inputs = tuple(
        (x if layout == "HND" else x.transpose(1, 2).contiguous()).to("xpu")
        for x in cpu_inputs
    )
    rows = heads * math.ceil(sq / FP8_BLOCK)
    indices = torch.tensor([0, 2], dtype=torch.int32, device="xpu").repeat(rows, 1)
    counts = torch.full((rows,), 2, dtype=torch.int32, device="xpu")
    prepared = bsa_interface._prepare_sage_qrow_k16(
        *inputs, counts, indices, layout
    )
    reference = bsa_interface._attention_sage_prepared(prepared).cpu()
    del prepared

    producer, worker, consumer = (torch.xpu.Stream() for _ in range(3))
    producer.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(producer):
        produced = tuple(x.clone() for x in inputs)
    worker.wait_stream(producer)
    with torch.xpu.stream(worker):
        for tensor in produced:
            tensor.record_stream(worker)
        prepared = bsa_interface._prepare_sage_qrow_k16(
            *produced, counts, indices, layout
        )
        output = bsa_interface._attention_sage_prepared(prepared)
        del prepared, produced
        # Reuse released preparation storage before the consumer synchronizes.
        for _ in range(8):
            for size, dtype in (
                (heads * 128, torch.float32),
                (heads * math.ceil(skv / 64) * 64 * 128, torch.uint8),
            ):
                torch.empty(size, dtype=dtype, device="xpu").fill_(37)
    consumer.wait_stream(worker)
    with torch.xpu.stream(consumer):
        output.record_stream(consumer)
        actual = output.clone().cpu()
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("mask", ["one", "two", "mixed", "scattered", "single"])
def test_sage_run_encoding_matches_generic(layout, mask):
    _requires_bsa64()
    torch.manual_seed(811)
    heads, sq, skv = 9, 131, 529
    q = torch.randn(1, heads, sq, 128, dtype=torch.bfloat16, device="xpu") * .25
    k = torch.randn(1, heads, skv, 128, dtype=torch.bfloat16, device="xpu") * .25
    v = torch.randn_like(k)
    choices = {
        "one": [5, 6, 7, 8], "two": [0, 1, 7, 8],
        "mixed": [0, 1, 7, 8], "scattered": [0, 2, 4, 8], "single": [8],
    }
    rows = heads * math.ceil(sq / FP8_BLOCK)
    indices = torch.tensor(choices[mask], dtype=torch.int32, device="xpu")
    indices = indices[None, :].expand(rows, -1).contiguous()
    counts = torch.full((rows,), indices.shape[1], dtype=torch.int32, device="xpu")
    if mask == "mixed":
        indices[-1] = torch.tensor([0, 2, 4, 8], dtype=torch.int32, device="xpu")
    p = bsa_interface._prepare_sage_qrow_k16(
        q, k, v, counts, indices
    )._replace(layout=layout)
    expected = bsa_interface._attention_sage_prepared(p)
    actual = bsa_interface._attention_sage_prepared(p, optimize_runs=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    ref = _prepared_fp8_oracle(
        q[0].float().cpu(), k[0].float().cpu(), v[0].float().cpu(), counts, indices
    )
    if layout == "NHD":
        ref = ref.transpose(1, 2).contiguous()
    assert torch.isfinite(actual).all()
    assert _fp8_cos(actual.float().cpu(), ref) > .999
    # Detection must follow changed caller-owned metadata, not cached contents.
    indices.copy_(torch.arange(indices.shape[1], device="xpu", dtype=torch.int32))
    torch.testing.assert_close(
        bsa_interface._attention_sage_prepared(p, optimize_runs=True),
        bsa_interface._attention_sage_prepared(p), rtol=0, atol=0,
    )


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("partitions", [2, 8])
@pytest.mark.parametrize("mask", ["scattered", "two", "stride"])
def test_sage_kv_partitions_match_oracle(monkeypatch, layout, partitions, mask):
    _requires_bsa64()
    torch.manual_seed(812)
    heads, sq, skv = 3, 131, 529
    q = torch.randn(1, heads, sq, 128, dtype=torch.bfloat16, device="xpu") * 0.25
    k = torch.randn(1, heads, skv, 128, dtype=torch.bfloat16, device="xpu") * 0.25
    v = torch.randn_like(k)
    rows = heads * math.ceil(sq / FP8_BLOCK)
    choices = {
        "scattered": [0, 2, 4, 8],
        "two": [0, 1, 7, 8],
        "stride": [0, 2, 4, 6],
    }
    indices = torch.tensor(choices[mask], dtype=torch.int32, device="xpu")
    indices = indices[None, :].expand(rows, -1).contiguous()
    counts = torch.full((rows,), 4, dtype=torch.int32, device="xpu")
    counts[-1] = 1
    indices[-1, 0] = 8
    p = bsa_interface._prepare_sage_qrow_k16(q, k, v, counts, indices)
    p = p._replace(layout=layout)
    monkeypatch.setenv("DEEPKLOX_BSA64_DEBUG_KV_PARTITIONS", str(partitions))
    actual = bsa_interface._attention_sage_prepared(p, optimize_runs=True)
    ref = _prepared_fp8_oracle(
        q[0].float().cpu(), k[0].float().cpu(), v[0].float().cpu(), counts, indices
    )
    if layout == "NHD":
        ref = ref.transpose(1, 2).contiguous()
    assert torch.isfinite(actual).all()
    assert _fp8_cos(actual.float().cpu(), ref) > 0.999


@pytest.mark.parametrize("value", ["0", "65", "invalid"])
def test_sage_rejects_invalid_partition_count(monkeypatch, value):
    _requires_bsa64()
    q = torch.ones((1, 1, 64, 128), dtype=torch.bfloat16, device="xpu")
    indices = torch.zeros((1, 1), dtype=torch.int32, device="xpu")
    counts = torch.ones(1, dtype=torch.int32, device="xpu")
    prepared = bsa_interface._prepare_sage_qrow_k16(q, q, q, counts, indices)
    monkeypatch.setenv("DEEPKLOX_BSA64_DEBUG_KV_PARTITIONS", value)
    with pytest.raises(RuntimeError, match="DEEPKLOX_BSA64_DEBUG_KV_PARTITIONS must be"):
        bsa_interface._attention_sage_prepared(prepared)


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("partitions", [1, 6])
def test_sage_mask_order_preserves_rows(monkeypatch, layout, partitions):
    _requires_bsa64()
    torch.manual_seed(913)
    heads, sq, skv = 3, 269, 769
    q = torch.randn(1, heads, sq, 128, dtype=torch.bfloat16, device="xpu") * 0.25
    k = torch.randn(1, heads, skv, 128, dtype=torch.bfloat16, device="xpu") * 0.25
    v = torch.randn_like(k)
    rows = heads * math.ceil(sq / FP8_BLOCK)
    indices = torch.tensor(
        [list(range(8)) + [8 + row % 4, 12] for row in range(rows)],
        dtype=torch.int32,
        device="xpu",
    )
    counts = torch.full((rows,), 10, dtype=torch.int32, device="xpu")
    counts[::4] = 3
    prepared = bsa_interface._prepare_sage_qrow_k16(q, k, v, counts, indices)
    prepared = prepared._replace(layout=layout)
    monkeypatch.setenv("DEEPKLOX_BSA64_DEBUG_KV_PARTITIONS", str(partitions))
    for _ in range(2):
        actual = bsa_interface._attention_sage_prepared(prepared)
        expected = _prepared_fp8_oracle(
            q[0].float().cpu(), k[0].float().cpu(), v[0].float().cpu(), counts, indices
        )
        if layout == "NHD":
            expected = expected.transpose(1, 2).contiguous()
        assert torch.isfinite(actual).all()
        assert _fp8_cos(actual.float().cpu(), expected) > 0.999
        counts.copy_(counts.roll(1))


def test_sage_prepared_rejects_wrong_scale_shape():
    _requires_bsa64()
    q, k, v = _fp8_clustered(1, 64, 128, 4343, torch.device("xpu"))
    counts, indices = _C.bsa64_routing(q, k, False, 0.5, True)
    q8, k8, v8, qs, ks, vs, _ = _sage_quantize(q, k, v)
    prepared = bsa_interface._BsaSagePrepared(
        q8, k8, v8, qs[:, :-1], ks, vs, counts, indices, 1, 64, 128, "HND",
        64,
    )
    with pytest.raises(RuntimeError, match="Q scale"):
        bsa_interface._attention_sage_prepared(prepared)


def test_dense_cosine_vs_fp32_fp8_oracle():
    _requires_bsa64()
    dev = torch.device("xpu")
    q, k, v = _fp8_clustered(2, 640, 768, 91, dev)
    dense = bsa_attention(q, k, v, block_size=64)
    scale = 1.0 / math.sqrt(128)
    scores = q.float().cpu() @ k.float().cpu().transpose(-1, -2) * scale
    fp32 = torch.softmax(scores, dim=-1) @ v.float().cpu()
    assert _fp8_cos(dense.float().cpu(), fp32) > 0.99


@pytest.mark.parametrize("layout", ["HND", "NHD"])
def test_two_head_chunking_matches_single_dispatch(layout):
    _requires_bsa64()
    dev = torch.device("xpu")
    q, k, v = _fp8_clustered(4, 320, 448, 31415, dev)
    if layout == "NHD":
        q = q.transpose(1, 2).contiguous()
        k = k.transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()
        q[0, 0, 0, 0] = 400
        k[0, 0, 0, 0] = 400
        v[0, 0, 0, 0] = 400
    else:
        q[0, 0, 0, 0] = 400
        k[0, 0, 0, 0] = 400
        v[0, 0, 0, 0] = 400
    single = bsa_attention(
        q, k, v, tensor_layout=layout, sparsity=0.5, block_size=64
    )
    chunked = bsa_attention(
        q, k, v, tensor_layout=layout, sparsity=0.5, block_size=64,
        head_chunk_size=2,
    )
    assert torch.isfinite(chunked).all()
    assert _fp8_cos(single.float().cpu(), chunked.float().cpu()) > 0.999


def test_high_sparsity_full_head_window_matches_chunked():
    _requires_bsa64()
    dev = torch.device("xpu")
    q, k, v = _fp8_clustered(16, 320, 640, 31416, dev)
    full = bsa_attention(
        q, k, v, sparsity=0.9, block_size=64
    )
    chunked = bsa_attention(
        q, k, v, sparsity=0.9, block_size=64, head_chunk_size=8
    )
    assert torch.equal(full, chunked)


@pytest.mark.parametrize("layout", ["HND", "NHD"])
def test_fp8_accepts_unused_wide_batch_stride(layout):
    _requires_bsa64()
    dev = torch.device("xpu")
    q, k, v = _fp8_clustered(2, 256, 384, 1618, dev)
    if layout == "NHD":
        q = q.transpose(1, 2).contiguous()
        k = k.transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()

    def wide_batch_stride(tensor):
        strides = list(tensor.stride())
        strides[0] = 2**31 + 128
        return torch.as_strided(tensor, tensor.shape, strides)

    reference = bsa_attention(
        q, k, v, tensor_layout=layout, sparsity=0.5, block_size=64
    )
    actual = bsa_attention(
        wide_batch_stride(q),
        wide_batch_stride(k),
        wide_batch_stride(v),
        tensor_layout=layout,
        sparsity=0.5,
        block_size=64,
    )
    assert torch.equal(reference, actual)


@pytest.mark.parametrize("chunk_size", [0, -1, True, 1.5])
def test_invalid_head_chunk_size(chunk_size):
    _requires_bsa64()
    dev = torch.device("xpu")
    q, k, v = _fp8_clustered(2, 64, 64, 2718, dev)
    with pytest.raises(ValueError, match="head_chunk_size"):
        bsa_attention(q, k, v, block_size=64, head_chunk_size=chunk_size)


def test_invalid_precision():
    _requires_bsa64()
    q, k, v = _fp8_clustered(1, 64, 64, 2719, torch.device("xpu"))
    with pytest.raises(ValueError, match="precision"):
        bsa_attention(q, k, v, precision="fp16")


def test_long_head_chunk_policy_tracks_packed_working_set():
    assert _bsa_long_head_chunk_size(464640, 466560, 64) == 6
    assert _bsa_long_head_chunk_size(579840, 581952, 64) == 4
    assert _bsa_long_head_chunk_size(695040, 697408, 64) == 4
    assert _bsa_requires_head_chunking(40, 349440, 351168, 64)
    assert _bsa_requires_head_chunking(40, 464640, 466560, 64)
    assert not _bsa_requires_head_chunking(40, 29696, 30080, 64)
    assert not _bsa_requires_head_chunking(2, 320, 448, 64)


@pytest.mark.parametrize("skv", [65536, 65537])
def test_sparse_bitmap_boundary_matches_selected_fp8_oracle(skv):
    _requires_bsa64()
    dev = torch.device("xpu")
    q, k, v = _fp8_clustered(1, 64, skv, 2718 + skv, dev)
    out = bsa_attention(q, k, v, sparsity=0.5, block_size=64)
    assert torch.isfinite(out).all()
    assert _fp8_cos(out.float().cpu(), _fp8_oracle(q, k, v, 0.5)) > 0.85


def test_two_run_encoding_engages():
    """Contiguous-window selections must route through the encoded-run walk.
    Selections are internal; probe indirectly: a single-dominant-block dataset
    (every row picks its own block => 1 run) matches the oracle bitwise in
    structure, and half-drop on alternating-block datasets (2 runs) does too."""
    _requires_bsa64()
    dev = torch.device("xpu")
    # blocks alternate between two centroids -> topk(1/2) keeps exactly 2 runs
    g = torch.Generator(device=dev).manual_seed(5)
    heads, s = 2, 512
    base_a = torch.randn(heads, 1, 128, generator=g, device=dev) * 6.0
    base_b = base_a + 0.4 * torch.randn(heads, 1, 128, generator=g,
                                        device=dev)  # correlated => both kept
    pair = torch.stack([base_a[:, 0], base_b[:, 0]], dim=1)   # [heads,2,d]
    pat = torch.arange(s // FP8_BLOCK, device=dev) % 2
    tiled = pair[:, pat, :].repeat_interleave(FP8_BLOCK, dim=1)   # [heads,s,d]
    q = (tiled.unsqueeze(0) + 0.01 * torch.randn(
            1, heads, s, 128, generator=g, device=dev)).to(torch.bfloat16)
    k = q.clone()
    v = torch.randn(1, heads, s, 128, generator=g, device=dev).to(
        torch.bfloat16)
    out = bsa_attention(q, k, v, sparsity=0.5, block_size=64)
    assert torch.isfinite(out).all()
    assert _fp8_cos(out.float().cpu(), _fp8_oracle(q, k, v, 0.5)) > 0.95


_HAS_BF = hasattr(_C, "bsa_bf16_attn")
BF16_BLOCK = 128

_BF16_ORACLE_PARAMS = get_scope_params(
    {"default": {
        "ratios": [0.0, 0.5, 0.75],
        "shapes": [(300, 420), (1500, 1568), (129, 128), (128, 257)],
    }},
    {"default": {
        "ratios": [0.5],
        "shapes": [(129, 257)],
    }},
)


def _requires():
    if not (_HAS_BF and torch.xpu.is_available() and _is_cri()):
        pytest.skip("needs the BF16 BSA backend on an Xe3P device")


def _bf16_clustered(heads, sq, skv, seed, device, block_size=BF16_BLOCK):
    g = torch.Generator(device=device).manual_seed(seed)
    def make(s):
        nb = -(-s // block_size)
        cent = torch.randn(heads, nb, 128, generator=g, device=device) * 6.0
        noise = torch.randn(1, heads, s, 128, generator=g, device=device) * 0.05
        return (noise + cent.repeat_interleave(block_size, dim=1)[:, :s, :]
                ).to(torch.bfloat16)
    return make(sq), make(skv), make(skv)


def _bf16_cos(a, b):
    a = a.reshape(-1).double()
    b = b.reshape(-1).double()
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


def _bf16_oracle(q, k, v, ratio, block_size=BF16_BLOCK):
    """fp32 attention over exactly the metadata blocks, on RAW bf16 operands."""
    heads = q.shape[1]
    sq, skv = q.shape[2], k.shape[2]
    qb = -(-sq // block_size)
    counts, indices = _C.bsa_bf16_routing(
        q, k, False, float(ratio), block_size
    )
    counts, indices = counts.cpu(), indices.cpu()
    qf, kf, vf = (x.float().cpu() for x in (q, k, v))
    scale = 1.0 / math.sqrt(128)
    out = torch.empty(heads, sq, 128, dtype=torch.float32)
    row = 0
    for h in range(heads):
        for b in range(qb):
            qs, qe = b * block_size, min((b + 1) * block_size, sq)
            n = int(counts[row])
            allowed = sorted(int(x) for x in indices[row, :n])
            mask = torch.zeros(skv, dtype=torch.bool)
            for rb in allowed:
                mask[rb * block_size:min((rb + 1) * block_size, skv)] = True
            scores = qf[0, h, qs:qe] @ kf[0, h].transpose(0, 1) * scale
            scores[:, ~mask] = float("-inf")
            out[h, qs:qe] = torch.softmax(scores, dim=-1) @ vf[0, h]
            row += 1
    return out.unsqueeze(0)


def _bf16_metadata_oracle(q, k, v, counts, indices, block_size):
    heads = q.shape[1]
    sq, skv = q.shape[2], k.shape[2]
    qf, kf, vf = (x.float().cpu() for x in (q, k, v))
    counts, indices = counts.reshape(-1).cpu(), indices.reshape(
        heads * math.ceil(sq / block_size), -1
    ).cpu()
    scale = 1.0 / math.sqrt(128)
    out = torch.empty(heads, sq, 128, dtype=torch.float32)
    row = 0
    for head in range(heads):
        for q_block in range(math.ceil(sq / block_size)):
            begin = q_block * block_size
            end = min(begin + block_size, sq)
            mask = torch.zeros(skv, dtype=torch.bool)
            for route_block in indices[row, :int(counts[row])]:
                route_block = int(route_block)
                mask[
                    route_block * block_size:
                    min((route_block + 1) * block_size, skv)
                ] = True
            scores = qf[0, head, begin:end] @ kf[0, head].T * scale
            scores[:, ~mask] = float("-inf")
            out[head, begin:end] = torch.softmax(scores, -1) @ vf[0, head]
            row += 1
    return out.unsqueeze(0)


@pytest.mark.parametrize("ratio", _BF16_ORACLE_PARAMS["ratios"])
@pytest.mark.parametrize("sq,skv", _BF16_ORACLE_PARAMS["shapes"])
def test_matches_metadata_bf16_oracle(sq, skv, ratio):
    _requires()
    dev = torch.device("xpu")
    q, k, v = _bf16_clustered(2, sq, skv, 7 * sq + skv + int(ratio * 10), dev)
    out = bsa_attention(q, k, v, sparsity=ratio, precision="bf16")
    assert torch.isfinite(out).all()
    # bf16 out rounding + fp32-vs-accumulation diffs only: tight threshold
    assert _bf16_cos(out.float().cpu(), _bf16_oracle(q, k, v, ratio)) > 0.9999


@pytest.mark.parametrize("block_size", [128])
@pytest.mark.parametrize("layout", ["bhsd", "bshd"])
def test_bf16_metadata_route_blocks_and_tails(block_size, layout):
    _requires()
    device = torch.device("xpu")
    heads, sq, skv = 2, 257, 513
    q, k, v = _bf16_clustered(
        heads, sq, skv, 5100 + block_size, device, block_size
    )
    q_blocks = math.ceil(sq / block_size)
    kv_blocks = math.ceil(skv / block_size)
    selected = min(2, kv_blocks)
    indices = torch.arange(
        selected, dtype=torch.int32, device=device
    ).view(1, 1, 1, selected).expand(
        1, heads, q_blocks, selected
    ).contiguous()
    sizes = torch.full(
        (kv_blocks,), block_size, dtype=torch.int32, device=device
    )
    sizes[-1] = skv - (kv_blocks - 1) * block_size
    if layout == "bshd":
        q = q.transpose(1, 2).contiguous()
        k = k.transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()

    out = BSA.block_sparse_attention_forward(
        q,
        k,
        v,
        indices,
        block_sparse_num=selected,
        block_sizes=sizes,
        sparse_block_size=block_size,
        layout=layout,
    )["o_tensor"]
    q_hnd = q if layout == "bhsd" else q.transpose(1, 2)
    k_hnd = k if layout == "bhsd" else k.transpose(1, 2)
    v_hnd = v if layout == "bhsd" else v.transpose(1, 2)
    out_hnd = out if layout == "bhsd" else out.transpose(1, 2)
    counts = torch.full(
        (heads * q_blocks,), selected, dtype=torch.int32
    )
    ref = _bf16_metadata_oracle(
        q_hnd, k_hnd, v_hnd, counts, indices, block_size
    )
    assert torch.isfinite(out).all()
    assert _bf16_cos(out_hnd.float().cpu(), ref) > 0.9999


def test_dense_vs_fp32_bf16_oracle():
    _requires()
    dev = torch.device("xpu")
    q, k, v = _bf16_clustered(2, 640, 768, 91, dev)
    dense = bsa_attention(q, k, v, precision="bf16")
    scores = q.float().cpu() @ k.float().cpu().transpose(-1, -2) / math.sqrt(128)
    ref = torch.softmax(scores, dim=-1) @ v.float().cpu()
    assert _bf16_cos(dense.float().cpu(), ref.unsqueeze(0)) > 0.9995


def test_zero_sparsity_selects_every_block():
    _requires()
    dev = torch.device("xpu")
    q, k, v = _bf16_clustered(2, 257, 640, 31, dev)
    c, ix = _C.bsa_bf16_routing(q, k, False, 0.0)
    assert int(c.min()) == -(-640 // BF16_BLOCK)


@pytest.mark.parametrize(
    "precision,block_size",
    [("fp8", 128), ("fp8", 256), ("fp8", 32), ("bf16", 64), ("bf16", 256)],
)
def test_rejects_invalid_route_block_size(precision, block_size):
    if not _HAS_BF:
        pytest.skip("no BF16 backend")
    dev = torch.device("xpu")
    q, k, v = _bf16_clustered(1, 256, 256, 3, dev)
    with pytest.raises(ValueError):
        bsa_attention(
            q, k, v, block_size=block_size, precision=precision
        )


@pytest.mark.parametrize(
    "sq,skv,expected",
    [
        (29696, 30080, 17),
        (59520, 60160, 8),
        (117120, 117824, 4),
        (234240, 235712, 2),
        (174720, 175552, 2),
        (349440, 351168, 1),
        (695040, 697408, 1),
    ],
)
def test_bf16_head_chunk_policy(sq, skv, expected):
    assert _bsa_bf16_head_chunk_size(sq, skv, BF16_BLOCK) == expected


@pytest.mark.parametrize("layout", ["HND", "NHD"])
def test_bf16_head_chunking_matches_single_dispatch(layout):
    _requires()
    dev = torch.device("xpu")
    q, k, v = _bf16_clustered(4, 320, 448, 31415, dev)
    if layout == "NHD":
        q = q.transpose(1, 2).contiguous()
        k = k.transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()
    automatic = bsa_attention(
        q, k, v, tensor_layout=layout, sparsity=0.5, precision="bf16"
    )
    chunked = bsa_attention(
        q, k, v, tensor_layout=layout, sparsity=0.5, precision="bf16",
        head_chunk_size=2,
    )
    assert torch.equal(automatic, chunked)


def test_bf16_aligned_hnd_nhd_match():
    _requires()
    dev = torch.device("xpu")
    q, k, v = _bf16_clustered(4, 256, 384, 31416, dev)
    hnd = bsa_attention(
        q, k, v, tensor_layout="HND", sparsity=0.5, precision="bf16"
    )
    nhd = bsa_attention(
        q.transpose(1, 2).contiguous(),
        k.transpose(1, 2).contiguous(),
        v.transpose(1, 2).contiguous(),
        tensor_layout="NHD",
        sparsity=0.5,
        precision="bf16",
    )
    assert torch.equal(hnd, nhd.transpose(1, 2))


@pytest.mark.parametrize("layout", ["HND", "NHD"])
def test_bf16_accepts_unused_wide_batch_stride(layout):
    _requires()
    dev = torch.device("xpu")
    q, k, v = _bf16_clustered(2, 256, 384, 1618, dev)
    if layout == "NHD":
        q = q.transpose(1, 2).contiguous()
        k = k.transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()

    def wide_batch_stride(tensor):
        strides = list(tensor.stride())
        strides[0] = 2**31 + 128
        return torch.as_strided(tensor, tensor.shape, strides)

    reference = bsa_attention(
        q, k, v, tensor_layout=layout, sparsity=0.5, precision="bf16"
    )
    actual = bsa_attention(
        wide_batch_stride(q),
        wide_batch_stride(k),
        wide_batch_stride(v),
        tensor_layout=layout,
        sparsity=0.5,
        precision="bf16",
    )
    assert torch.equal(reference, actual)


@pytest.mark.skipif(
    os.getenv("DEEPKLOX_TEST_BSA_LONG", "0") != "1",
    reason="set DEEPKLOX_TEST_BSA_LONG=1 for the exact 720P_30s case",
)
def test_30s_pair2_two_heads_native_matches_one_head_launches():
    _requires()
    dev = torch.device("xpu")
    sq, skv, heads = 695040, 697408, 2
    generator = torch.Generator(device=dev).manual_seed(1234)
    q = torch.randn(
        (1, heads, sq, 128), dtype=torch.bfloat16, device=dev,
        generator=generator,
    )
    k = torch.randn(
        (1, heads, skv, 128), dtype=torch.bfloat16, device=dev,
        generator=generator,
    )
    v = torch.randn(
        (1, heads, skv, 128), dtype=torch.bfloat16, device=dev,
        generator=generator,
    )

    combined = bsa_attention(q, k, v, sparsity=0.5, precision="bf16")
    positions = torch.tensor(
        [0, 1, 127, 128, sq // 2, sq - 2, sq - 1], device=dev
    )
    assert torch.isfinite(combined[:, :, positions, :]).all()

    for head in range(heads):
        separate = bsa_attention(
            q[:, head:head + 1],
            k[:, head:head + 1],
            v[:, head:head + 1],
            sparsity=0.5,
            precision="bf16",
        )
        assert torch.equal(
            combined[:, head:head + 1, positions, :],
            separate[:, :, positions, :],
        )


_BSA_API_SHAPES = get_scope_params(
    {"default": {
        "bf16": (2, 192, 320, 2),
        "fp8": (2, 128, 192),
        "fp8_tail": (3, 131, 257),
    }},
    {"default": {
        "bf16": (1, 128, 256, 1),
        "fp8": (1, 64, 192),
        "fp8_tail": (1, 65, 129),
    }},
)


def _requires_bsa():
    if not (
        torch.xpu.is_available()
        and _is_cri()
        and hasattr(_C, "bsa64_metadata_fwd")
        and hasattr(_C, "bsa_bf16_metadata_fwd")
    ):
        pytest.skip("needs both BSA metadata backends on Xe3P")


def _metadata(heads, sq, skv, block, selected, device):
    q_blocks = math.ceil(sq / block)
    kv_blocks = math.ceil(skv / block)
    indices = torch.arange(
        selected, dtype=torch.int32, device=device
    ).view(1, 1, 1, selected).expand(1, heads, q_blocks, selected).contiguous()
    sizes = torch.full(
        (kv_blocks,), block, dtype=torch.int32, device=device
    )
    sizes[-1] = skv - (kv_blocks - 1) * block
    return indices, sizes


def _cosine(a, b):
    a = a.reshape(-1).double()
    b = b.reshape(-1).double()
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


def test_public_api_signatures_match_cudnn_frontend():
    assert tuple(
        inspect.signature(BSA.block_sparse_attention_forward).parameters
    ) == (
        "q_tensor",
        "k_tensor",
        "v_tensor",
        "q2k_block_index",
        "block_sparse_num",
        "block_sizes",
        "q2k_block_nums",
        "sparse_block_size",
        "allow_empty_block_nums",
        "softmax_scale",
        "pack_gqa",
        "layout",
        "kv_splits",
        "use_clc",
    )
    assert tuple(
        inspect.signature(BSA.block_sparse_attention_fp8_forward).parameters
    ) == (
        "q_tensor",
        "k_tensor",
        "v_tensor",
        "q2k_block_index",
        "block_sparse_num",
        "block_sizes",
        "q2k_block_nums",
        "sparse_block_size",
        "softmax_scale",
        "layout",
    )


def test_native_benchmark_helpers_are_not_exposed():
    benchmark_helpers = (
        "bsa64_kernel_benchmark",
        "bsa64_qkv_benchmark",
        "bsa64_prepared_benchmark",
        "bsa64_prepare_sage_qrow_k16_benchmark",
        "bsa64_prepared_sage_benchmark",
        "bsa_bf16_kernel_benchmark",
        "bsa_bf16_qkv_benchmark",
    )
    assert not any(hasattr(_C, name) for name in benchmark_helpers)


@pytest.mark.parametrize("layout", ["bhsd", "bshd"])
def test_bf16_forward_matches_selected_reference(layout):
    _requires_bsa()
    device = torch.device("xpu")
    heads, sq, skv, selected = _BSA_API_SHAPES["bf16"]
    generator = torch.Generator(device=device).manual_seed(2026)
    q = torch.randn(
        (1, heads, sq, 128), dtype=torch.bfloat16,
        device=device, generator=generator,
    )
    k = torch.randn(
        (1, heads, skv, 128), dtype=torch.bfloat16,
        device=device, generator=generator,
    )
    v = torch.randn(
        (1, heads, skv, 128), dtype=torch.bfloat16,
        device=device, generator=generator,
    )
    indices, sizes = _metadata(heads, sq, skv, 128, selected, device)
    if layout == "bshd":
        q = q.transpose(1, 2).contiguous()
        k = k.transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()

    result = BSA.block_sparse_attention_forward(
        q, k, v, indices, block_sparse_num=selected,
        block_sizes=sizes, sparse_block_size=128, layout=layout,
    )
    out, lse = result
    assert out is result["o_tensor"]
    assert lse is result["lse_tensor"]
    assert out.shape == q.shape
    assert lse is None
    assert torch.isfinite(out).all()
    q_hnd = q if layout == "bhsd" else q.transpose(1, 2)
    k_hnd = k if layout == "bhsd" else k.transpose(1, 2)
    v_hnd = v if layout == "bhsd" else v.transpose(1, 2)
    scores = (
        q_hnd.float().cpu()
        @ k_hnd[:, :, : selected * 128].float().cpu().transpose(-1, -2)
        / math.sqrt(128)
    )
    reference = torch.softmax(scores, dim=-1) @ (
        v_hnd[:, :, : selected * 128].float().cpu()
    )
    out_hnd = out if layout == "bhsd" else out.transpose(1, 2)
    assert _cosine(out_hnd.float().cpu(), reference) > 0.999


def test_fp8_forward_tupledict_and_variable_counts():
    _requires_bsa()
    device = torch.device("xpu")
    heads, sq, skv = _BSA_API_SHAPES["fp8"]
    generator = torch.Generator(device=device).manual_seed(2027)
    q = torch.randn(
        (1, heads, sq, 128), dtype=torch.bfloat16,
        device=device, generator=generator,
    )
    k = torch.randn(
        (1, heads, skv, 128), dtype=torch.bfloat16,
        device=device, generator=generator,
    )
    v = torch.randn(
        (1, heads, skv, 128), dtype=torch.bfloat16,
        device=device, generator=generator,
    )
    indices, sizes = _metadata(heads, sq, skv, 64, 2, device)
    counts = torch.full(
        (1, heads, math.ceil(sq / 64)),
        2,
        dtype=torch.int32,
        device=device,
    )
    result = BSA.block_sparse_attention_fp8_forward(
        q, k, v, indices, q2k_block_nums=counts,
        block_sizes=sizes,
    )
    assert result[0] is result["o_tensor"]
    assert tuple(result) == (result["o_tensor"],)
    assert result["o_tensor"].shape == q.shape
    assert torch.isfinite(result["o_tensor"]).all()
    reference = torch.empty_like(result["o_tensor"])
    for head in range(heads):
        for q_block in range(math.ceil(sq / 64)):
            start = q_block * 64
            end = min(start + 64, sq)
            selected = indices[0, head, q_block, :counts[0, head, q_block]]
            selected = torch.cat([
                torch.arange(
                    int(block) * 64,
                    min((int(block) + 1) * 64, skv),
                )
                for block in selected.cpu()
            ])
            scores = (
                q[0, head, start:end].float().cpu()
                @ k[0, head, selected].float().cpu().T
                / math.sqrt(128)
            )
            reference[0, head, start:end] = (
                torch.softmax(scores, dim=-1)
                @ v[0, head, selected].float().cpu()
            ).to(device=device, dtype=torch.bfloat16)
    # Random, unstructured inputs exercise the complete Sage FP8 scale path.
    assert _cosine(result["o_tensor"].float().cpu(), reference.float().cpu()) > 0.98


def test_nondefault_softmax_scale_is_rejected():
    _requires_bsa()
    device = torch.device("xpu")
    q = torch.zeros((1, 1, 128, 128), dtype=torch.bfloat16, device=device)
    indices, _ = _metadata(1, 128, 128, 64, 1, device)
    with pytest.raises(NotImplementedError, match="softmax_scale"):
        BSA.block_sparse_attention_fp8_forward(
            q,
            q,
            q,
            indices,
            block_sparse_num=1,
            softmax_scale=0.5,
        )


def test_fp8_forward_uses_sage_path_and_preserves_output():
    _requires_bsa()
    device = torch.device("xpu")
    heads, sq, skv = _BSA_API_SHAPES["fp8_tail"]
    generator = torch.Generator(device=device).manual_seed(2028)
    q = torch.randn(
        (1, heads, sq, 128), dtype=torch.bfloat16,
        device=device, generator=generator,
    )
    k = torch.randn(
        (1, heads, skv, 128), dtype=torch.bfloat16,
        device=device, generator=generator,
    )
    v = torch.randn(
        (1, heads, skv, 128), dtype=torch.bfloat16,
        device=device, generator=generator,
    )
    indices, sizes = _metadata(heads, sq, skv, 64, 2, device)
    result = BSA.block_sparse_attention_fp8_forward(
        q, k, v, indices, block_sparse_num=2, block_sizes=sizes,
    )
    out = result["o_tensor"]
    counts = torch.full(
        (heads * math.ceil(sq / 64),), 2, dtype=torch.int32, device=device
    )
    prepared = bsa_interface._prepare_sage_qrow_k16(
        q, k, v, counts, indices.view(-1, 2)
    )
    expected = bsa_interface._attention_sage_prepared(
        prepared, optimize_runs=True
    )
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


def test_fp8_forward_native_nhd_matches_hnd():
    _requires_bsa()
    device = torch.device("xpu")
    heads, sq, skv = _BSA_API_SHAPES["fp8_tail"]
    generator = torch.Generator(device=device).manual_seed(2029)
    q = torch.randn(
        (1, heads, sq, 128), dtype=torch.bfloat16,
        device=device, generator=generator,
    )
    k = torch.randn(
        (1, heads, skv, 128), dtype=torch.bfloat16,
        device=device, generator=generator,
    )
    v = torch.randn(
        (1, heads, skv, 128), dtype=torch.bfloat16,
        device=device, generator=generator,
    )
    indices, sizes = _metadata(heads, sq, skv, 64, 2, device)
    sparsity = 1.0 - 2 / math.ceil(skv / 64)
    hnd = bsa_attention(
        q, k, v, tensor_layout="HND", sparsity=sparsity, precision="fp8"
    )
    nhd = bsa_attention(
        q.transpose(1, 2).contiguous(),
        k.transpose(1, 2).contiguous(),
        v.transpose(1, 2).contiguous(),
        tensor_layout="NHD",
        sparsity=sparsity,
        precision="fp8",
    )
    torch.testing.assert_close(nhd.transpose(1, 2), hnd, rtol=0, atol=0)


def test_fp8_forward_native_nhd_h40_matches_hnd():
    _requires_bsa()
    device = torch.device("xpu")
    heads, sq, skv = 40, 131, 257
    generator = torch.Generator(device=device).manual_seed(2030)
    q, k, v = (
        torch.randn(
            (1, heads, seq, 128), dtype=torch.bfloat16,
            device=device, generator=generator,
        )
        for seq in (sq, skv, skv)
    )
    indices, sizes = _metadata(heads, sq, skv, FP8_BLOCK, 2, device)
    hnd = BSA.block_sparse_attention_fp8_forward(
        q, k, v, indices, block_sparse_num=2,
        block_sizes=sizes, layout="bhsd",
    )["o_tensor"]
    nhd = BSA.block_sparse_attention_fp8_forward(
        q.transpose(1, 2).contiguous(),
        k.transpose(1, 2).contiguous(),
        v.transpose(1, 2).contiguous(),
        indices,
        block_sparse_num=2,
        block_sizes=sizes,
        layout="bshd",
    )["o_tensor"]
    assert torch.isfinite(nhd).all()
    torch.testing.assert_close(nhd, hnd.transpose(1, 2), rtol=0, atol=0)


def _padded_blocks_case(heads, sq, skv, block, selected, seed, device):
    """3D-tiling style metadata: per-head block_sizes with interior padding."""
    generator = torch.Generator().manual_seed(seed)
    q_blocks = math.ceil(sq / block)
    kv_blocks = math.ceil(skv / block)
    sizes = torch.randint(
        1, block + 1, (heads, kv_blocks), generator=generator
    )
    sizes[:, ::3] = block
    sizes[:, -1] = sizes[:, -1].clamp(max=skv - (kv_blocks - 1) * block)
    indices = torch.stack([
        torch.randperm(kv_blocks, generator=generator)[:selected].sort().values
        for _ in range(heads * q_blocks)
    ]).view(1, heads, q_blocks, selected)
    return (
        indices.to(device=device, dtype=torch.int32).contiguous(),
        sizes.to(torch.int32),
    )


def _padded_blocks_oracle(q, k, v, indices, sizes, block):
    heads, sq, _ = q.shape
    skv = k.shape[1]
    out = torch.empty(heads, sq, 128)
    indices = indices.cpu()
    for head in range(heads):
        for q_block in range(math.ceil(sq / block)):
            begin, end = q_block * block, min((q_block + 1) * block, sq)
            mask = torch.zeros(skv, dtype=torch.bool)
            for kv_block in indices[0, head, q_block].tolist():
                first = kv_block * block
                mask[first:min(first + int(sizes[head, kv_block]), skv)] = True
            scores = q[head, begin:end] @ k[head, mask].T / math.sqrt(128)
            out[head, begin:end] = torch.softmax(scores, -1) @ v[head, mask]
    return out.unsqueeze(0)


@pytest.mark.parametrize("block_size", [64])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("partitions", [1, 8])
@pytest.mark.parametrize("short_tiles_last", [None, "0"])
def test_fp8_interior_block_sizes_mask_padding(
    monkeypatch, block_size, shared, partitions, short_tiles_last
):
    _requires_bsa()
    device = torch.device("xpu")
    heads, sq, skv = 3, 257, 1537
    q, k, v = _fp8_clustered(heads, sq, skv, 7300 + block_size, device)
    indices, sizes = _padded_blocks_case(
        heads, sq, skv, block_size, 4, 7400 + block_size, device
    )
    if shared:
        sizes = sizes[:1].expand(heads, -1).contiguous()
    # Q-aligned padded keys would dominate the softmax if they leaked.
    leak = (q[0].float().mean(1) * 2).to(k.dtype)
    for head in range(heads):
        for kv_block, size in enumerate(sizes[head].tolist()):
            first = kv_block * block_size + size
            k[0, head, first:(kv_block + 1) * block_size] = leak[head]
            v[0, head, first:(kv_block + 1) * block_size] = -5.0
    block_sizes = (
        sizes[0].to(device) if shared else sizes.unsqueeze(0).to(device)
    )
    monkeypatch.setenv("DEEPKLOX_BSA64_DEBUG_KV_PARTITIONS", str(partitions))
    # Unset sorts short tiles last only when the walk is KV-partitioned.
    if short_tiles_last is None:
        monkeypatch.delenv("DEEPKLOX_BSA64_DEBUG_SHORT_TILES_LAST", raising=False)
    else:
        monkeypatch.setenv("DEEPKLOX_BSA64_DEBUG_SHORT_TILES_LAST", short_tiles_last)
    out = BSA.block_sparse_attention_fp8_forward(
        q, k, v, indices, block_sizes=block_sizes,
        sparse_block_size=block_size,
    )["o_tensor"]
    q8, k8, v8, qs, ks, vs = _cudnn_fp8_reference(q, k, v)
    ref = _padded_blocks_oracle(
        q8.float() * qs[..., None],
        k8.float() * ks.repeat_interleave(16, dim=1)[:, :skv, None],
        v8.float() * vs[:, None],
        indices, sizes, block_size,
    )
    assert torch.isfinite(out).all()
    assert _fp8_cos(out.float().cpu(), ref) > 0.995


@pytest.mark.parametrize("block_size", [128])
@pytest.mark.parametrize("layout", ["bhsd", "bshd"])
def test_bf16_interior_block_sizes_mask_padding(block_size, layout):
    _requires_bsa()
    device = torch.device("xpu")
    heads, sq, skv = 2, 257, 1537
    q, k, v = _bf16_clustered(
        heads, sq, skv, 7500 + block_size, device, block_size
    )
    indices, sizes = _padded_blocks_case(
        heads, sq, skv, block_size, 3, 7600 + block_size, device
    )
    leak = (q[0].float().mean(1) * 2).to(k.dtype)
    for head in range(heads):
        for kv_block, size in enumerate(sizes[head].tolist()):
            first = kv_block * block_size + size
            k[0, head, first:(kv_block + 1) * block_size] = leak[head]
            v[0, head, first:(kv_block + 1) * block_size] = -5.0
    ref = _padded_blocks_oracle(
        q[0].float().cpu(), k[0].float().cpu(), v[0].float().cpu(),
        indices, sizes, block_size,
    )
    if layout == "bshd":
        q, k, v = (x.transpose(1, 2).contiguous() for x in (q, k, v))
    out = BSA.block_sparse_attention_forward(
        q, k, v, indices, block_sizes=sizes.unsqueeze(0).to(device),
        sparse_block_size=block_size, layout=layout,
    )["o_tensor"]
    out_hnd = out if layout == "bhsd" else out.transpose(1, 2)
    assert torch.isfinite(out).all()
    assert _bf16_cos(out_hnd.float().cpu(), ref) > 0.9999


@pytest.mark.parametrize("inference_tensor", [False, True])
def test_block_sizes_cache_tracks_updates(inference_tensor):
    _requires_bsa()
    device = torch.device("xpu")
    block = 128
    q = torch.zeros((1, 1, block, 128), dtype=torch.bfloat16, device=device)
    k = torch.zeros((1, 1, 2 * block, 128), dtype=q.dtype, device=device)
    v = torch.zeros_like(k)
    v[:, :, 64:128] = 2
    indices, _ = _metadata(1, block, 2 * block, block, 1, device)
    with torch.inference_mode(inference_tensor):
        sizes = torch.full((2,), block, dtype=torch.int32, device=device)

        def forward():
            return BSA.block_sparse_attention_forward(
                q, k, v, indices, block_sizes=sizes
            )["o_tensor"]

        full = forward()
        sizes.view(-1)[0] = 64
        padded = forward()
        torch.testing.assert_close(full, torch.ones_like(full))
        torch.testing.assert_close(padded, torch.zeros_like(padded))
        torch.testing.assert_close(forward(), padded)
        sizes[0] = -1
        with pytest.raises(ValueError, match="block_sizes values"):
            forward()
        sizes[0] = block
        torch.testing.assert_close(forward(), full)


def test_block_sizes_cache_reuses_same_stream_and_geometry():
    _requires_bsa()
    q = torch.empty(1, device="xpu")
    sizes = torch.tensor([40, 60], dtype=torch.int32, device=q.device)
    lower = bsa_interface._cudnn_block_sizes_tile_valid
    first = lower(sizes, q, 128, 1, 64)
    assert first is not None
    assert lower(sizes, q, 128, 1, 64) is first
    clamped = lower(sizes, q, 100, 1, 64)
    assert clamped.tolist() == [[40, 36]]
    stream = torch.xpu.Stream(device=q.device)
    stream.wait_stream(torch.xpu.current_stream(q.device))
    with torch.xpu.stream(stream):
        other_stream = lower(sizes, q, 128, 1, 64)
        assert other_stream is not first
        assert other_stream.tolist() == [[40, 60]]


@pytest.mark.parametrize("precision", ["fp8", "bf16"])
@pytest.mark.parametrize("value", [-1, 1000])
def test_rejects_out_of_range_block_sizes(precision, value):
    _requires_bsa()
    device = torch.device("xpu")
    block = 64 if precision == "fp8" else 128
    q = torch.zeros((1, 1, block, 128), dtype=torch.bfloat16, device=device)
    k = torch.zeros((1, 1, 2 * block, 128), dtype=torch.bfloat16, device=device)
    v = torch.zeros_like(k)
    indices, sizes = _metadata(1, block, 2 * block, block, 1, device)
    sizes[0] = value
    forward = (
        BSA.block_sparse_attention_fp8_forward
        if precision == "fp8"
        else BSA.block_sparse_attention_forward
    )
    with pytest.raises(ValueError, match="block_sizes values"):
        forward(
            q, k, v, indices, block_sparse_num=1,
            block_sizes=sizes, sparse_block_size=block,
        )


@pytest.mark.parametrize("precision", ["fp8", "bf16"])
@pytest.mark.parametrize("invalid", ["negative", "out_of_range", "duplicate"])
def test_rejects_invalid_active_metadata(precision, invalid):
    _requires_bsa()
    device = torch.device("xpu")
    block = 64 if precision == "fp8" else 128
    q = torch.zeros((1, 1, block, 128), dtype=torch.bfloat16, device=device)
    k = torch.zeros((1, 1, 2 * block, 128), dtype=torch.bfloat16, device=device)
    v = torch.zeros_like(k)
    values = {
        "negative": [-1, 1],
        "out_of_range": [0, 2],
        "duplicate": [0, 0],
    }[invalid]
    indices = torch.tensor(
        values, dtype=torch.int32, device=device
    ).view(1, 1, 1, 2)
    with pytest.raises(RuntimeError, match="invalid sparse metadata"):
        if precision == "fp8":
            BSA.block_sparse_attention_fp8_forward(
                q, k, v, indices, block_sparse_num=2
            )
        else:
            BSA.block_sparse_attention_forward(
                q, k, v, indices, block_sparse_num=2
            )


@pytest.mark.parametrize("precision", ["fp8", "bf16"])
def test_inactive_metadata_suffix_is_not_validated(precision):
    _requires_bsa()
    device = torch.device("xpu")
    block = 64 if precision == "fp8" else 128
    q = torch.zeros((1, 1, block, 128), dtype=torch.bfloat16, device=device)
    k = torch.zeros((1, 1, 2 * block, 128), dtype=torch.bfloat16, device=device)
    v = torch.zeros_like(k)
    indices = torch.tensor(
        [0, -1], dtype=torch.int32, device=device
    ).view(1, 1, 1, 2)
    counts = torch.ones((1, 1, 1), dtype=torch.int32, device=device)
    if precision == "fp8":
        out = BSA.block_sparse_attention_fp8_forward(
            q, k, v, indices, q2k_block_nums=counts
        )["o_tensor"]
    else:
        out = BSA.block_sparse_attention_forward(
            q, k, v, indices, q2k_block_nums=counts
        )["o_tensor"]
    assert torch.isfinite(out).all()


def test_fp8_metadata_mutation_is_revalidated():
    _requires_bsa()
    device = torch.device("xpu")
    q = torch.zeros((1, 1, 64, 128), dtype=torch.bfloat16, device=device)
    k = torch.zeros((1, 1, 128, 128), dtype=torch.bfloat16, device=device)
    v = torch.zeros_like(k)
    indices = torch.tensor(
        [0, 1], dtype=torch.int32, device=device
    ).view(1, 1, 1, 2)
    BSA.block_sparse_attention_fp8_forward(
        q, k, v, indices, block_sparse_num=2
    )
    indices[..., 1] = 0
    with pytest.raises(RuntimeError, match="invalid sparse metadata"):
        BSA.block_sparse_attention_fp8_forward(
            q, k, v, indices, block_sparse_num=2
        )


@pytest.mark.parametrize("surface", ["routed", "fp8", "bf16"])
def test_public_apis_reject_autograd_inputs(surface):
    _requires_bsa()
    device = torch.device("xpu")
    block = 128 if surface == "bf16" else 64
    q = torch.zeros(
        (1, 1, block, 128), dtype=torch.bfloat16, device=device,
        requires_grad=True,
    )
    indices, _ = _metadata(1, block, block, block, 1, device)
    with pytest.raises(ValueError, match="forward/inference-only"):
        if surface == "routed":
            bsa_attention(q, q.detach(), q.detach(), precision="fp8")
        elif surface == "fp8":
            BSA.block_sparse_attention_fp8_forward(
                q, q.detach(), q.detach(), indices, block_sparse_num=1
            )
        else:
            BSA.block_sparse_attention_forward(
                q, q.detach(), q.detach(), indices, block_sparse_num=1
            )


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("irregular", [False, True])
def test_cudnn_strided_routing_tails_and_mixed_rows(layout, irregular):
    _requires_bsa64()
    q, k, v = _fp8_clustered(2, 131, 385, 12501, torch.device("xpu"))
    rows = [[0, 2, 4, 6], [1, 3, 5], [0, 1, 2], [0, 3, 6], [2, 4, 6], [4]]
    if irregular:
        rows[1] = [0, 1, 4, 6]
    counts = torch.tensor([len(row) for row in rows], dtype=torch.int32, device="xpu")
    indices = torch.tensor([row + [0] * (4 - len(row)) for row in rows],
                           dtype=torch.int32, device="xpu")
    inputs = (q, k, v) if layout == "HND" else tuple(
        t.transpose(1, 2).contiguous() for t in (q, k, v))
    prepared = bsa_interface._prepare_sage_qrow_k16(*inputs, counts, indices, layout)
    actual = bsa_interface._attention_sage_prepared(prepared, optimize_runs=True)
    generic = bsa_interface._attention_sage_prepared(prepared, optimize_runs=False)
    torch.testing.assert_close(actual, generic, rtol=0, atol=0)
    q8, k8, v8, qs, ks, vs = _cudnn_fp8_reference(q, k, v)
    ref = _prepared_fp8_oracle(
        q8.float() * qs[..., None],
        k8.float() * ks.repeat_interleave(16, dim=1)[:, :385, None],
        v8.float() * vs[:, None], counts, indices,
    )
    if layout == "NHD":
        actual = actual.transpose(1, 2)
    assert _fp8_cos(actual.float().cpu(), ref) > 0.999


# Routing metadata correctness, independent of the attention consumers.
_ROUTING_PARAMS = get_scope_params(
    {"default": {
        "widths": [
            33, 512, 513, 1024, 1025, 2048, 2049, 4096, 4097, 8192, 8193,
            10897, 16384, 16385, 32767, 32768, 32769,
        ],
        "budget_shapes": [
            ("0", False, 4096, 4097, 1), ("0", True, 5487, 765, 2),
            ("1", True, 8192, 5461, 5), ("1", False, 32768, 4097, 1),
            ("1", False, 32769, 129, 1),
        ],
    }},
    {"default": {
        "widths": [33, 4097, 8192, 8193, 10897, 16384, 16385, 32768, 32769],
        "budget_shapes": [
            ("0", False, 4096, 4097, 1), ("1", False, 32769, 129, 1),
        ],
    }},
)


def _requires_routing(router="bsa64_routing"):
    if not hasattr(_C, router):
        pytest.skip(f"needs {router}")
    if not (torch.xpu.is_available() and _is_cri()):
        pytest.skip("needs an Xe3P device")


def _routing_ranked_inputs(heads, sq, skv, block=64, nhd=False):
    """Finite positive BF16 scores; wider fixtures include deterministic ties."""
    cols = math.ceil(skv / block)
    rank_divisor = math.ceil(cols / 16385)
    q = torch.zeros((1, heads, sq, 128), dtype=torch.bfloat16)
    k = torch.zeros((1, heads, skv, 128), dtype=torch.bfloat16)
    token_blocks = torch.arange(skv) // block
    query_blocks = torch.arange(sq) // block
    for head in range(heads):
        ranks = (token_blocks + 37 * head) % cols
        # Bound BF16 encodings instead of wrapping through infinities/NaNs.
        k[0, head, :, 0] = (
            ranks // rank_divisor + 0x3000
        ).to(torch.int16).view(torch.bfloat16)
        signs = 1 - 2 * ((query_blocks + head) % 2)
        q[0, head, :, 0] = signs
    if nhd:
        q, k = (tensor.transpose(1, 2).contiguous() for tensor in (q, k))
    return q, k


def _routing_expected(heads, sq, cols, ratio, block=64, negate=False):
    selected = max(1, math.floor((1.0 - ratio) * cols))
    rank_divisor = math.ceil(cols / 16385)
    rows = []
    for head in range(heads):
        ranks = [
            ((col + 37 * head) % cols) // rank_divisor for col in range(cols)
        ]
        positive_ids = sorted(sorted(
            range(cols), key=lambda col: (-ranks[col], col)
        )[:selected])
        negative_ids = sorted(sorted(
            range(cols), key=lambda col: (ranks[col], col)
        )[:selected])
        for qb in range(math.ceil(sq / block)):
            positive = ((head + qb) % 2 == 0) != negate
            rows.append(positive_ids if positive else negative_ids)
    return (
        torch.full((len(rows),), selected, dtype=torch.int32),
        torch.tensor(rows, dtype=torch.int32),
    )


def _assert_routing_metadata(actual, expected, device):
    for tensor, oracle in zip(actual, expected):
        assert tensor.device == device
        assert tensor.dtype == torch.int32 and tensor.is_contiguous()
        torch.testing.assert_close(tensor.cpu(), oracle, rtol=0, atol=0)


def test_native_bsa_api_surface():
    fp8 = {
        "bsa64_attn", "bsa64_attn_scaled", "bsa64_metadata_fwd", "bsa64_routing",
        "bsa64_prepare", "bsa64_attn_prepared", "bsa64_prepare_sage_qrow_k16",
        "bsa64_attn_prepared_sage", "bsa64_encode_runs",
        "bsa64_short_tiles_last",
        "bsa64_short_tiles_remap",
    }
    bf16 = {"bsa_bf16_attn", "bsa_bf16_metadata_fwd", "bsa_bf16_routing"}
    expected = (fp8 if hasattr(_C, "bsa64_attn") else set()) | (
        bf16 if hasattr(_C, "bsa_bf16_attn") else set()
    )
    actual = {
        name for name in dir(_C)
        if name.startswith(("bsa64_", "bsa_bf16_", "_bsa64_", "_bsa_routing_"))
    }
    assert actual == expected


@pytest.mark.parametrize("policy", ["0", "1"])
@pytest.mark.parametrize("nhd", [False, True])
@pytest.mark.parametrize("sq,skv,ratio", [
    (1, 1, 0.9), (131, 257, 0.5), (65, 641, 0.9), (256, 512, 0.0),
])
def test_routing_matches_independent_ranks(policy, nhd, sq, skv, ratio):
    _requires_routing()
    route_optimized = policy == "1"
    q, k = (
        tensor.to("xpu")
        for tensor in _routing_ranked_inputs(5, sq, skv, nhd=nhd)
    )
    actual = _C.bsa64_routing(q, k, nhd, ratio, route_optimized)
    sums = actual[1].sum(-1)
    expected = _routing_expected(5, sq, math.ceil(skv / FP8_BLOCK), ratio)
    _assert_routing_metadata(actual, expected, q.device)
    torch.testing.assert_close(sums.cpu(), expected[1].sum(-1), rtol=0, atol=0)


@pytest.mark.parametrize("cols", _ROUTING_PARAMS["widths"])
def test_fp8_routing_selector_boundaries(cols):
    _requires_routing()
    route_optimized = True
    heads = 9 if cols <= 1024 else (5 if cols <= 8192 else 1)
    sq, skv = 131, cols * 64 - 7
    q, k = (
        tensor.to("xpu")
        for tensor in _routing_ranked_inputs(heads, sq, skv)
    )
    for ratio in (0.5, 0.9):
        _assert_routing_metadata(
            _C.bsa64_routing(q, k, False, ratio, route_optimized),
            _routing_expected(heads, sq, cols, ratio), q.device,
        )


@pytest.mark.parametrize(
    "policy,nhd,cols,q_blocks,heads", _ROUTING_PARAMS["budget_shapes"]
)
def test_routing_score_budget_and_head_boundaries(
    policy, nhd, cols, q_blocks, heads
):
    _requires_routing()
    route_optimized = policy == "1"
    # Cover legacy 4096/764-row chunks, native 3+2 head groups, and native
    # 4096+1 / padded BF16 bisection 127+2 query chunks without a cross-product.
    sq, skv = q_blocks * 64 - 7, cols * 64 - 7
    q, k = (
        tensor.to("xpu")
        for tensor in _routing_ranked_inputs(heads, sq, skv, nhd=nhd)
    )
    _assert_routing_metadata(
        _C.bsa64_routing(q, k, nhd, 0.5, route_optimized),
        _routing_expected(heads, sq, cols, 0.5), q.device,
    )


@pytest.mark.parametrize("policy_request", [None, "", "0", "1"])
def test_fp8_routing_default_and_override(policy_request):
    _requires_routing()
    # Legacy routing is selected only by an explicit "0"; None, "" and "1" all
    # mean "use the default optimized router", matching `bsa_attention`'s
    # parameter contract now that the environment override is gone.
    route_optimized = policy_request != "0"
    q, k = (
        torch.zeros((1, 1, seq, 128), dtype=torch.bfloat16, device="xpu")
        for seq in (64, 128)
    )
    # Scores [1, 1 + 1/512] tie in BF16, but not FP32: check actual dispatch.
    q[..., :2] = 1
    k[..., 0] = 1
    k[:, :, 64:, 1] = 2**-9
    expected_id = 1 if policy_request == "0" else 0
    _assert_routing_metadata(
        _C.bsa64_routing(q, k, False, 0.5, route_optimized),
        (torch.ones(1, dtype=torch.int32),
         torch.tensor([[expected_id]], dtype=torch.int32)), q.device,
    )


@pytest.mark.parametrize("policy", ["0", "1"])
@pytest.mark.parametrize("nhd", [False, True])
@pytest.mark.parametrize("sq,skv", [(128, 640), (129, 641)])
def test_fp8_routing_matches_independent_pooling(
    policy, nhd, sq, skv
):
    _requires_routing()
    route_optimized = policy == "1"
    generator = torch.Generator().manual_seed(7717)
    q, k = (torch.randint(
        -8, 9, (1, 5, seq, 128), generator=generator
    ).bfloat16() for seq in (sq, skv))
    pooled_dtype = torch.bfloat16 if policy == "1" else torch.float32

    def pool(tensor):
        return torch.stack([
            tensor[0, :, start:start + 64].double().mean(1).to(pooled_dtype).double()
            for start in range(0, tensor.shape[2], 64)
        ], dim=1)

    scores = pool(q) @ pool(k).transpose(1, 2)
    cols, rows = math.ceil(skv / 64), 5 * math.ceil(sq / 64)
    selected = math.floor(0.5 * cols)
    ranked = scores.sort(-1, descending=True).values
    # Score independently in FP64 after policy-specific pooling. Check the
    # unrounded gap, then include BF16 score ties in the optimized reference.
    assert (ranked[..., selected - 1] - ranked[..., selected]).min() > 1e-3
    if policy == "1":
        scores = scores.bfloat16().double()
    expected = torch.tensor([
        sorted(sorted(range(cols), key=lambda col: (-float(row[col]), col))[:selected])
        for head in scores for row in head
    ], dtype=torch.int32)
    inputs = tuple(
        (tensor.transpose(1, 2).contiguous() if nhd else tensor).to("xpu")
        for tensor in (q, k)
    )
    _assert_routing_metadata(
        _C.bsa64_routing(*inputs, nhd, 0.5, route_optimized),
        (torch.full((rows,), selected, dtype=torch.int32), expected), inputs[0].device,
    )


@pytest.mark.parametrize("policy", ["0", "1"])
@pytest.mark.parametrize("nhd", [False, True])
@pytest.mark.parametrize("sq,skv", [(128, 128), (3, 121)])
@pytest.mark.parametrize("stage", ["pooling", "scores"])
def test_fp8_routing_pooling_and_score_dtypes(
    policy, nhd, sq, skv, stage
):
    _requires_routing()
    route_optimized = policy == "1"
    heads = 5
    q, k = (torch.zeros(
        (1, heads, seq, 128), dtype=torch.bfloat16
    ) for seq in (sq, skv))
    q[..., 0] = 1
    k[..., 0] = 1
    if stage == "pooling":
        # Cancellation preserves the small FP32 mean difference even with
        # BF16 score output; BF16 pooling instead makes both scores zero.
        q[..., 1] = -1
        k[..., 1] = 1
        k[:, :, -1, 0] = 1.125
    else:
        # Exactly representable BF16 operands yield scores [1, 1 + 1/512].
        # BF16 score output ties at 1; FP32 retains the difference.
        q[..., 1] = 1
        k[:, :, 64:, 1] = 2**-9
    expected_id = 0 if policy == "1" else 1
    inputs = tuple(
        (tensor.transpose(1, 2).contiguous() if nhd else tensor).to("xpu")
        for tensor in (q, k)
    )
    rows = heads * math.ceil(sq / 64)
    _assert_routing_metadata(
        _C.bsa64_routing(*inputs, nhd, 0.5, route_optimized),
        (torch.ones(rows, dtype=torch.int32),
         torch.full((rows, 1), expected_id, dtype=torch.int32)), inputs[0].device,
    )


@pytest.mark.parametrize("nhd", [False, True])
@pytest.mark.parametrize("cols", [33, 5487, 10897, 32767, 32769])
def test_optimized_routing_excludes_bmm_padding(nhd, cols):
    _requires_routing()
    route_optimized = True
    heads = 2 if cols > 16385 else 5
    sq, skv = 131, cols * 64 - 7
    rank_divisor = math.ceil(cols / 16385)
    cpu_q, cpu_k = _routing_ranked_inputs(heads, sq, skv, nhd=nhd)
    # Every real score is negative. The padded zero column would win Top-K
    # if it participated; multiple query rows/heads also expose a wrong pitch.
    cpu_q[..., 0] = -1
    q, k = (tensor.to("xpu") for tensor in (cpu_q, cpu_k))
    q_blocks = math.ceil(sq / 64)
    for selected in (1, cols // 2, cols - 1):
        ratio = 1.0 - (selected + 0.25) / cols
        assert math.floor((1.0 - ratio) * cols) == selected
        expected = []
        for head in range(heads):
            keep = sorted(sorted(
                range(cols), key=lambda col: ((col + 37 * head) % cols) // rank_divisor
            )[:selected])
            expected.extend([keep] * q_blocks)
        _assert_routing_metadata(
            _C.bsa64_routing(q, k, nhd, ratio, route_optimized),
            (torch.full((heads * q_blocks,), selected, dtype=torch.int32),
             torch.tensor(expected, dtype=torch.int32)), q.device,
        )


@pytest.mark.parametrize("policy", ["0", "1"])
@pytest.mark.parametrize("nhd", [False, True])
def test_routing_storage_offsets_and_strides(policy, nhd):
    _requires_routing()
    route_optimized = policy == "1"
    cpu = _routing_ranked_inputs(5, 131, 641, nhd=nhd)
    expected = _routing_expected(5, 131, 11, 0.5)
    for strided in (False, True):
        inputs = []
        for tensor in cpu:
            source = tensor.to("xpu")
            if strided:
                shape = list(source.shape)
                axis = 1 if nhd else 2
                shape[axis] *= 2
                owner = torch.empty(shape, device="xpu", dtype=source.dtype)
                source = owner[:, ::2] if nhd else owner[:, :, ::2]
                source.copy_(tensor.to("xpu"))
                assert not source.is_contiguous()
            else:
                owner = torch.empty(
                    source.numel() + 8, device="xpu", dtype=source.dtype
                )
                source = owner[8:].view(source.shape).copy_(source)
                assert source.storage_offset() == 8
            inputs.append(source)
        _assert_routing_metadata(
            _C.bsa64_routing(*inputs, nhd, 0.5, route_optimized), expected, inputs[0].device
        )
        for actual, original in zip(inputs, cpu):
            torch.testing.assert_close(actual.cpu(), original, rtol=0, atol=0)


@pytest.mark.parametrize("nhd,cols", [
    (False, 4097), (True, 16385), (True, 32769),
])
def test_routing_queued_calls_and_temporary_lifetimes(nhd, cols):
    _requires_routing()
    route_optimized = True
    heads = 2 if cols > 16385 else 5
    cpu_q, cpu_k = _routing_ranked_inputs(heads, 131, cols * 64 - 7, nhd=nhd)
    stream = torch.xpu.Stream()
    snapshots = []
    with torch.xpu.stream(stream):
        q, k = cpu_q.to("xpu"), cpu_k.to("xpu")
        for _ in range(4):
            operands = q.clone(), k.clone()
            metadata = _C.bsa64_routing(*operands, nhd, 0.5, route_optimized)
            snapshots.append(tuple(tensor.clone() for tensor in metadata))
            del operands, metadata
            q.neg_()
            churn = torch.empty_like(k).fill_(123)
            del churn
    stream.synchronize()
    for step, actual in enumerate(snapshots):
        _assert_routing_metadata(
            actual,
            _routing_expected(heads, 131, cols, 0.5, negate=bool(step % 2)), q.device,
        )


@pytest.mark.parametrize("invalid", [
    "cpu", "mixed_dtype", "mixed_dtype_reverse",
    "fp32_dtype", "rank", "last_stride", "batch", "heads",
    "head_dim", "empty_q", "empty_k", "int32_rows",
])
def test_routing_rejects_invalid_inputs(invalid):
    _requires_routing()
    q, k = (tensor.to("xpu") for tensor in _routing_ranked_inputs(2, 64, 128))
    if invalid == "cpu":
        q, k = q.cpu(), k.cpu()
    elif invalid == "mixed_dtype":
        q = q.float()
    elif invalid == "mixed_dtype_reverse":
        k = k.float()
    elif invalid == "fp32_dtype":
        q, k = q.float(), k.float()
    elif invalid == "rank":
        q = q.squeeze(0)
    elif invalid == "last_stride":
        q = q[..., ::2]
    elif invalid == "batch":
        q, k = q.expand(2, -1, -1, -1), k.expand(2, -1, -1, -1)
    elif invalid == "heads":
        k = k[:, :1]
    elif invalid == "head_dim":
        q = q[..., :64].contiguous()
    elif invalid == "empty_q":
        q = q[:, :, :0]
    elif invalid == "empty_k":
        k = k[:, :, :0]
    else:
        # Expanded views validate integer bounds without allocating huge inputs.
        q = q[:, :1, :1].expand(1, 2**31 - 1, 65, 128)
        k = k[:, :1, :1].expand(1, 2**31 - 1, 64, 128)
    match = "BF16" if "dtype" in invalid else "bsa64_routing"
    with pytest.raises(RuntimeError, match=match):
        _C.bsa64_routing(q, k, False, 0.5, True)


@pytest.mark.parametrize("ratio", [1.0, -2.0, float("nan"), float("inf")])
def test_routing_rejects_invalid_sparsity(ratio):
    _requires_routing()
    q, k = (tensor.to("xpu") for tensor in _routing_ranked_inputs(1, 64, 128))
    with pytest.raises(RuntimeError, match="sparsity"):
        _C.bsa64_routing(q, k, False, ratio, True)


def test_bf16_routing_ignores_fp8_policy():
    _requires_routing("bsa_bf16_routing")
    q, k = (
        tensor.to("xpu") for tensor in _routing_ranked_inputs(2, 129, 385, block=128)
    )
    _assert_routing_metadata(
        _C.bsa_bf16_routing(q, k, False, 0.5),
        _routing_expected(2, 129, 4, 0.5, block=128), q.device,
    )


