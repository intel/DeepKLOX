# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import math

import pytest
import torch

import deepklox

from .utils import get_scope_params

HEAD_DIM = 256
PAGE_SIZE = 64
DTYPE = torch.bfloat16

pytestmark = pytest.mark.skipif(
    not hasattr(deepklox._C, "qsa_sparse_paged_attention"),
    reason="deepklox was built without DEEPKLOX_ENABLED_KERNELS=qsa",
)


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------
class QsaAttnInputs:
    """Paged BF16 KV plus a top-k token list in the layout stage 3 emits."""

    def __init__(
        self,
        *,
        num_reqs,
        ctx_len,
        query_len,
        num_heads,
        num_kv_heads,
        width,
        device,
        head_dim=HEAD_DIM,
        page_size=PAGE_SIZE,
        pad_rows=(),
        empty_rows=(),
        seed=0,
    ):
        gen = torch.Generator(device="cpu").manual_seed(seed)
        rows = num_reqs * query_len
        pages_per_req = math.ceil(ctx_len / page_size)
        total_pages = num_reqs * pages_per_req

        self.num_reqs = num_reqs
        self.ctx_len = ctx_len
        self.rows = rows
        self.width = width
        self.page_size = page_size
        self.device = device

        def rand(*shape):
            return torch.randn(*shape, generator=gen, dtype=torch.float32).to(
                device=device, dtype=DTYPE
            )

        self.q = rand(rows, num_heads, head_dim)
        self.k_cache = rand(total_pages, page_size, num_kv_heads, head_dim)
        self.v_cache = rand(total_pages, page_size, num_kv_heads, head_dim)

        # Shuffled page table: a bug that ignores the indirection and treats
        # token ids as physical offsets still passes with an identity table.
        perm = torch.randperm(total_pages, generator=gen).to(torch.int32)
        self.block_table = perm.view(num_reqs, pages_per_req).to(device)

        self.token_to_req = (
            torch.arange(num_reqs, dtype=torch.int32)
            .repeat_interleave(query_len)
            .to(device)
        )

        indices = torch.full((rows, width), -1, dtype=torch.int32)
        for row in range(rows):
            if row in empty_rows:
                continue
            n = min(ctx_len, width)
            if row in pad_rows:
                n = max(1, n // 3)
            indices[row, :n] = torch.randperm(ctx_len, generator=gen)[:n].to(
                torch.int32
            )
        self.logical_indices = indices.to(device)


def ref_qsa_sparse_paged_attention(data, sm_scale=None):
    """Dense per-row PyTorch reference in fp32."""
    rows, num_heads, head_dim = data.q.shape
    num_kv_heads = data.k_cache.shape[2]
    group = num_heads // num_kv_heads
    scale = head_dim**-0.5 if sm_scale is None else sm_scale

    flat_k = data.k_cache.reshape(-1, num_kv_heads, head_dim)
    flat_v = data.v_cache.reshape(-1, num_kv_heads, head_dim)
    table = data.block_table.long()
    out = torch.zeros_like(data.q)

    for row in range(rows):
        req = int(data.token_to_req[row])
        idx = data.logical_indices[row].long()
        tokens = idx[idx >= 0]
        if tokens.numel() == 0:
            # No selected token: the kernel emits zeros rather than NaN.
            continue
        physical = table[req, tokens // data.page_size] * data.page_size + (
            tokens % data.page_size
        )
        keys = flat_k[physical].float()
        values = flat_v[physical].float()
        query = data.q[row].float().view(num_kv_heads, group, head_dim)
        logits = torch.einsum("kgd,tkd->kgt", query, keys) * scale
        probs = torch.softmax(logits, dim=-1)
        out[row] = (
            torch.einsum("kgt,tkd->kgd", probs, values)
            .reshape(num_heads, head_dim)
            .to(out.dtype)
        )
    return out


def _missing_kernel(exc):
    """A variant left out of the build, or a device other than Xe3P (the QSA
    kernels are Xe3P only; csrc/qsa/qsa_arch.h raises the second)."""
    msg = str(exc)
    return "was not built" in msg or "device is not Xe3P" in msg


def run_or_skip(data, **kwargs):
    try:
        return deepklox.qsa_sparse_paged_attention(
            data.q,
            data.k_cache,
            data.v_cache,
            data.logical_indices,
            data.block_table,
            data.token_to_req,
            **kwargs,
        )
    except RuntimeError as exc:
        if _missing_kernel(exc):
            pytest.skip(str(exc))
        raise


def require_attention(device):
    """Skip on builds or devices without the QSA attention kernels (Xe3P only)."""
    data = QsaAttnInputs(
        num_reqs=1,
        ctx_len=64,
        query_len=1,
        num_heads=12,
        num_kv_heads=1,
        width=16,
        device=device,
    )
    run_or_skip(data)


def assert_matches(out, data):
    expected = ref_qsa_sparse_paged_attention(data)
    torch.testing.assert_close(
        out.float().cpu(), expected.float().cpu(), rtol=2e-2, atol=2e-2
    )


@pytest.fixture(scope="module")
def device():
    if not torch.xpu.is_available():
        pytest.skip("XPU is not available")
    return torch.device("xpu")


# bf16 KV runs one of two kernels: prefill (one pass per row) or decode
# (local partitions combined in SLM, optionally global splits + merge), picked
# from the grid size.  DEEPKLOX_QSA_DECODE forces either; "decode" here uses
# both partition levels.
@pytest.fixture(params=["prefill", "decode"])
def kernel(request, monkeypatch):
    monkeypatch.setenv(
        "DEEPKLOX_QSA_DECODE", "prefill" if request.param == "prefill" else "2x4"
    )
    return request.param


# ---------------------------------------------------------------------------
# correctness
# ---------------------------------------------------------------------------
# Qwen3.8-Flash-Next at TP1 / TP2 / TP4 / TP8: (num_heads, num_kv_heads) ->
# HEAD_GROUP_NUM 12 / 12 / 6 / 3. TP8 replicates the two global KV heads.
HEAD_SHAPES = [(24, 2), (12, 1), (6, 1), (3, 1)]


@pytest.mark.parametrize("num_heads,num_kv_heads", HEAD_SHAPES)
def test_head_group_ratios(device, kernel, num_heads, num_kv_heads):
    data = QsaAttnInputs(
        num_reqs=3,
        ctx_len=1024,
        query_len=1,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        width=259,
        device=device,
    )
    assert_matches(run_or_skip(data), data)


# 128 exercises an exactly-tiled width, 100/259/2051 the zero-padded tail,
# and 2051 is the production INDEXER_BUDGET + COMPRESS_RATIO - 1.
@pytest.mark.parametrize("width", [100, 128, 259, 2051])
def test_selection_widths(device, kernel, width):
    data = QsaAttnInputs(
        num_reqs=2,
        ctx_len=4096,
        query_len=1,
        num_heads=24,
        num_kv_heads=2,
        width=width,
        device=device,
    )
    assert_matches(run_or_skip(data), data)


@pytest.mark.parametrize("query_len", [1, 8])
def test_query_len(device, kernel, query_len):
    data = QsaAttnInputs(
        num_reqs=2,
        ctx_len=2048,
        query_len=query_len,
        num_heads=24,
        num_kv_heads=2,
        width=515,
        device=device,
    )
    assert_matches(run_or_skip(data), data)


# 832 is vLLM's XPU block size for Qwen3.8; the gather kernel must not assume a
# power-of-two page.
@pytest.mark.parametrize("page_size", [64, 96, 130, 832])
def test_page_sizes(device, kernel, page_size):
    data = QsaAttnInputs(
        num_reqs=2,
        ctx_len=2048,
        query_len=1,
        num_heads=24,
        num_kv_heads=2,
        width=515,
        page_size=page_size,
        device=device,
    )
    assert_matches(run_or_skip(data), data)


def test_short_and_empty_rows(device, kernel):
    """Rows whose -1 padding starts early, including one with no tokens."""
    data = QsaAttnInputs(
        num_reqs=6,
        ctx_len=1024,
        query_len=1,
        num_heads=24,
        num_kv_heads=2,
        width=259,
        device=device,
        pad_rows=(1, 4),
        empty_rows=(3,),
    )
    out = run_or_skip(data)
    assert torch.isfinite(out.float()).all()
    assert (out[3] == 0).all()
    assert_matches(out, data)


def test_invalid_indices_inside_full_tile(device, kernel):
    data = QsaAttnInputs(
        num_reqs=2,
        ctx_len=512,
        query_len=1,
        num_heads=12,
        num_kv_heads=1,
        width=259,
        device=device,
    )
    data.logical_indices[0, 8:40] = -1
    data.logical_indices[1, :128] = -1
    actual = run_or_skip(data).float()
    expected = ref_qsa_sparse_paged_attention(data).float()
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=2e-3)


@pytest.mark.parametrize("page_size", [1, 3, 7, 64, 96, 130, 832, 1664])
@pytest.mark.parametrize("config", ["prefill", "1x8", "2x4"])
def test_page_boundaries_and_invalid_requests(device, monkeypatch, page_size, config):
    """Exercise reciprocal/shift addressing and masking at int32 extremes."""
    monkeypatch.setenv("DEEPKLOX_QSA_DECODE", config)
    data = QsaAttnInputs(
        num_reqs=10,
        ctx_len=3 * page_size + 1,
        query_len=4,
        num_heads=12,
        num_kv_heads=1,
        width=35,
        page_size=page_size,
        device=device,
    )
    tokens = sorted(
        {
            0,
            page_size - 1,
            page_size,
            2 * page_size - 1,
            2 * page_size,
            3 * page_size - 1,
            3 * page_size,
        }
    )
    data.logical_indices.fill_(-1)
    data.logical_indices[:, : len(tokens)] = torch.tensor(
        tokens, dtype=torch.int32, device=device
    )
    data.logical_indices[:, len(tokens) : len(tokens) + 2] = torch.tensor(
        [2**31 - 1, -(2**31)], dtype=torch.int32, device=device
    )
    data.token_to_req[2] = -1
    data.token_to_req[3] = data.num_reqs
    actual = run_or_skip(data)
    # The reference receives only valid selections and request IDs.
    data.logical_indices[:, len(tokens) :] = -1
    data.logical_indices[2:4] = -1
    data.token_to_req[2:4] = 0
    assert torch.isfinite(actual.float()).all()
    assert (actual[2:4] == 0).all()
    assert_matches(actual, data)


def test_rejects_page_size_outside_int32(device):
    data = QsaAttnInputs(
        num_reqs=1,
        ctx_len=64,
        query_len=1,
        num_heads=12,
        num_kv_heads=1,
        width=16,
        device=device,
    )
    # Zero pages permit checking shape validation without a huge allocation.
    oversized = data.k_cache.new_empty((0, 2**31, 1, HEAD_DIM))
    with pytest.raises(RuntimeError, match="page_size must fit positive int32"):
        deepklox.qsa_sparse_paged_attention(
            data.q,
            oversized,
            oversized,
            data.logical_indices,
            data.block_table,
            data.token_to_req,
        )


def run_default(data, kv):
    """The default dispatch over bf16 or fp8 caches: (output, reference inputs)."""
    if kv == "fp8":
        return run_fp8(data)
    return run_or_skip(data), data


# Every regime of the default decode partitioning (choose_bf16_kernel /
# choose_fp8_kernel), 4 query rows per request; ctx_len 4096 makes the
# 515-wide selection sparse and ctx_len 512 dense.
@pytest.mark.parametrize("kv", ["bf16", "fp8"])
@pytest.mark.parametrize(
    "num_reqs,num_heads,num_kv_heads,ctx_len",
    [
        (3, 12, 1, 4096),  # 12 pairs: 8x4 for 12 heads (8x8 takes two waves)
        (4, 12, 1, 4096),  # 16 pairs: 8x4 for 12 heads
        (5, 12, 1, 4096),  # 20 pairs: 4x4 for 12 heads
        (3, 24, 2, 4096),  # TP1, 24 pairs: 4x4
        (5, 6, 1, 4096),  # 20 pairs: 4x8 for 6-head sub-groups
        (10, 12, 1, 4096),  # 40 pairs: 2x4 for 12 heads; fp8 1x8
        (10, 6, 1, 4096),  # 40 pairs: 1x8 for 6-head sub-groups
        (12, 12, 1, 4096),  # 48 pairs: 2x4 for 12 heads
        (12, 3, 1, 4096),  # 48 pairs: 1x8 for 3-head sub-groups
        (12, 24, 2, 4096),  # TP1, 96 pairs: 1x4 with 4 K loads in flight
        (16, 12, 1, 512),  # dense 64 pairs: 8 partitions
        (20, 12, 1, 4096),  # 80 pairs: 1x4
        (40, 12, 1, 4096),  # 160 pairs: 1x2; fp8 1x2
        (40, 24, 2, 4096),  # TP1, 320 pairs: 1x1; fp8 1x1
        (40, 3, 1, 512),  # dense 160 pairs, 3 heads: 1x16; fp8 1x8
        (100, 12, 1, 4096),  # 400 rows: 1x8 for 12 heads; fp8 1x4
        (100, 6, 1, 4096),  # 400 rows: 1x16 for 6 heads; fp8 1x4
        (160, 12, 1, 4096),  # fp8 640 pairs, 12 heads, sparse: 1x2
        (160, 3, 1, 4096),  # fp8 640 pairs, 3 heads: 1x8
    ],
)
def test_default_decode_partitions(
    device, kv, num_reqs, num_heads, num_kv_heads, ctx_len
):
    data = QsaAttnInputs(
        num_reqs=num_reqs,
        ctx_len=ctx_len,
        query_len=4,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        width=515,
        device=device,
        pad_rows=(1,),
        empty_rows=(2,),
    )
    out, ref = run_default(data, kv)
    assert (out[2] == 0).all()
    assert_matches(out, ref)


@pytest.mark.parametrize("kv", ["bf16", "fp8"])
@pytest.mark.parametrize(
    "num_reqs,width",
    [
        (1, 128),  # 4 pairs, 8 tiles: 1x8, no merge
        (3, 128),  # 12 pairs, 8 tiles: 1x8, no merge
        (5, 256),  # 20 pairs, 16 tiles: 4x4
    ],
)
def test_default_short_selection_12_heads(device, kv, num_reqs, width):
    """12 heads below 32 pairs with a short selection."""
    data = QsaAttnInputs(
        num_reqs=num_reqs,
        ctx_len=4096,
        query_len=4,
        num_heads=12,
        num_kv_heads=1,
        width=width,
        device=device,
    )
    assert_matches(*run_default(data, kv))


@pytest.mark.parametrize("kv", ["bf16", "fp8"])
@pytest.mark.parametrize("width", [16, 35, 100, 131])
def test_default_local_partitions_small_width(device, kv, width):
    """More than 320 rows with 1-9 tiles: the default local partition count
    is rounded down to a power of two no larger than the tile count."""
    data = QsaAttnInputs(
        num_reqs=600,
        ctx_len=256,
        query_len=1,
        num_heads=12,
        num_kv_heads=1,
        width=width,
        device=device,
    )
    assert_matches(*run_default(data, kv))


@pytest.mark.parametrize("kv", ["bf16", "fp8"])
@pytest.mark.parametrize("num_reqs,num_kv_heads", [(1025, 2), (2100, 1)])
def test_default_prefill_path(device, kv, num_reqs, num_kv_heads):
    """rows > 1024 or rows*kv_heads > 2048 takes the prefill kernel by
    default."""
    data = QsaAttnInputs(
        num_reqs=num_reqs,
        ctx_len=128,
        query_len=1,
        num_heads=12 * num_kv_heads,
        num_kv_heads=num_kv_heads,
        width=67,
        device=device,
    )
    assert_matches(*run_default(data, kv))


def test_custom_sm_scale(device, kernel):
    data = QsaAttnInputs(
        num_reqs=2,
        ctx_len=1024,
        query_len=1,
        num_heads=24,
        num_kv_heads=2,
        width=259,
        device=device,
    )
    scale = 0.05
    out = run_or_skip(data, sm_scale=scale)

    scaled = QsaAttnInputs.__new__(QsaAttnInputs)
    scaled.__dict__.update(data.__dict__)
    # Fold the scale change into Q so the default-scale reference applies.
    scaled.q = (data.q.float() * (scale / HEAD_DIM**-0.5)).to(DTYPE)
    torch.testing.assert_close(
        out.float().cpu(),
        ref_qsa_sparse_paged_attention(scaled).float().cpu(),
        rtol=3e-2,
        atol=3e-2,
    )


@pytest.mark.parametrize("num_heads,num_kv_heads", HEAD_SHAPES)
def test_prefill_scores_near_lowest_float(device, monkeypatch, num_heads, num_kv_heads):
    """The bf16 prefill kernel's running max starts below every finite score:
    log2-domain scores below -3e38 (sm_scale 1, q.k near -FLT_MAX) still take
    their softmax weight."""
    monkeypatch.setenv("DEEPKLOX_QSA_DECODE", "prefill")
    data = QsaAttnInputs(
        num_reqs=1,
        ctx_len=64,
        query_len=1,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        width=64,
        device=device,
    )
    # q.k = k[0] on the even heads and 0.75 * k[0] on the odd ones.
    q = torch.zeros(data.q.shape, dtype=DTYPE)
    q[:, :, 0] = 1.0
    q[:, 1::2, 0] = 0.75
    data.q = q.to(device)
    # bf16 k[0] bits 0xff20 .. 0xff31 = -2.13e38 .. -2.35e38: times log2(e),
    # the even heads' scores lie in [-3.40e38, -3.07e38].  The max, 0xff20,
    # is a tie of two tokens in different tiles.
    tokens = data.logical_indices[0].long().cpu()
    bits = 0xFF21 + torch.arange(tokens.numel()) * 7 % 17
    bits[[5, 40]] = 0xFF20
    k0 = (bits - 0x10000).to(torch.int16).view(DTYPE)
    physical = data.block_table[0].long().cpu()[tokens // data.page_size]
    k_cache = torch.zeros(data.k_cache.shape, dtype=DTYPE)
    k_cache[physical, tokens % data.page_size, :, 0] = k0[:, None]
    data.k_cache = k_cache.to(device)

    out = run_or_skip(data, sm_scale=1.0)
    expected = ref_qsa_sparse_paged_attention(data, sm_scale=1.0)
    assert expected.abs().amax() > 0.1
    torch.testing.assert_close(
        out.float().cpu(), expected.float().cpu(), rtol=2e-2, atol=2e-2
    )


def test_out_argument_is_written_in_place(device, kernel):
    data = QsaAttnInputs(
        num_reqs=2,
        ctx_len=1024,
        query_len=1,
        num_heads=24,
        num_kv_heads=2,
        width=259,
        device=device,
    )
    out = torch.empty_like(data.q)
    returned = run_or_skip(data, out=out)
    assert returned.data_ptr() == out.data_ptr()
    assert_matches(out, data)


def test_single_row_odd_stride_query(device, kernel):
    """A size-1 row dimension's stride is unconstrained, also for the output."""
    data = QsaAttnInputs(
        num_reqs=1,
        ctx_len=1024,
        query_len=1,
        num_heads=12,
        num_kv_heads=1,
        width=259,
        device=device,
    )
    q = torch.empty_strided(
        (1, 12, HEAD_DIM), (1, HEAD_DIM, 1), dtype=DTYPE, device=device
    )
    data.q = q.copy_(data.q)
    assert data.q.stride(0) == 1
    assert_matches(run_or_skip(data), data)


def test_output_gate_correctness(device, kernel):
    """Test output_gate with sigmoid activation across prefill and decode kernels."""
    data = QsaAttnInputs(
        num_reqs=2,
        ctx_len=1024,
        query_len=2,
        num_heads=12,
        num_kv_heads=1,
        width=259,
        device=device,
    )
    # Test 1: gate with 30.0 (sigmoid(30.0) == 1.0) matches no-gate
    gate_noop = torch.full_like(data.q, 30.0)
    out_nogate = run_or_skip(data)
    out_gate_noop = run_or_skip(data, output_gate=gate_noop)
    torch.testing.assert_close(
        out_gate_noop.float().cpu(), out_nogate.float().cpu(), rtol=1e-3, atol=1e-3
    )

    # Test 2: random gate matches ref * sigmoid(gate)
    torch.manual_seed(42)
    gate_rand = torch.randn_like(data.q)
    out_gated = run_or_skip(data, output_gate=gate_rand)
    expected_ungated = ref_qsa_sparse_paged_attention(data)
    expected_gated = (expected_ungated.float() * torch.sigmoid(gate_rand.float())).to(
        DTYPE
    )
    torch.testing.assert_close(
        out_gated.float().cpu(), expected_gated.float().cpu(), rtol=2e-2, atol=2e-2
    )


@pytest.mark.parametrize("config", ["prefill", "1x1", "1x8", "2x4", "3x4"])
def test_output_gate_split_configs(device, monkeypatch, config):
    """Test output_gate under different decode split and merge configurations."""
    monkeypatch.setenv("DEEPKLOX_QSA_DECODE", config)
    data = QsaAttnInputs(
        num_reqs=2,
        ctx_len=512,
        query_len=2,
        num_heads=12,
        num_kv_heads=1,
        width=128,
        device=device,
    )
    gate = torch.randn_like(data.q)
    out = run_or_skip(data, output_gate=gate)
    expected_ungated = ref_qsa_sparse_paged_attention(data)
    expected_gated = (expected_ungated.float() * torch.sigmoid(gate.float())).to(DTYPE)
    torch.testing.assert_close(
        out.float().cpu(), expected_gated.float().cpu(), rtol=2e-2, atol=2e-2
    )


def test_output_gate_rejects_bad_shapes_and_dtypes(device):
    require_attention(device)
    data = QsaAttnInputs(
        num_reqs=1,
        ctx_len=256,
        query_len=1,
        num_heads=12,
        num_kv_heads=1,
        width=64,
        device=device,
    )
    # Wrong dtype (float32 instead of bf16)
    with pytest.raises(RuntimeError, match="output_gate must be bfloat16"):
        run_or_skip(data, output_gate=torch.randn_like(data.q, dtype=torch.float32))

    # Wrong shape
    with pytest.raises(RuntimeError, match="output_gate must match q's shape"):
        run_or_skip(data, output_gate=torch.randn_like(data.q[:1, :6]))

    with pytest.raises(RuntimeError, match="round_before_gate needs an output_gate"):
        run_or_skip(data, round_before_gate=True)


def every_bf16_gate(rows_per_value=1):
    """Every bf16 bit pattern, padded to whole [12, 256] rows."""
    bits = torch.arange(1 << 16, dtype=torch.int32).to(torch.int16)
    gate = bits.view(DTYPE).repeat(rows_per_value)
    row = 12 * HEAD_DIM
    rows = -(-gate.numel() // row)
    padded = torch.zeros(rows * row, dtype=DTYPE)
    padded[: gate.numel()] = gate
    return padded.view(rows, 12, HEAD_DIM)


def kernel_sigmoid(device, gate, config, monkeypatch):
    """The bf16 sigmoid the rounded gate applies, read through the kernel.

    A row whose only selected token has an all-ones V row attends to exactly
    1.0, so its gated output is the rounded sigmoid itself.
    """
    monkeypatch.setenv("DEEPKLOX_QSA_DECODE", config)
    data = QsaAttnInputs(
        num_reqs=gate.shape[0],
        ctx_len=64,
        query_len=1,
        num_heads=12,
        num_kv_heads=1,
        width=16,
        device=device,
    )
    data.v_cache.fill_(1)
    data.logical_indices.fill_(-1)
    data.logical_indices[:, 0] = 5
    assert (run_or_skip(data) == 1).all()
    return run_or_skip(data, output_gate=gate.to(device), round_before_gate=True)


@pytest.mark.parametrize("config", ["prefill", "1x1", "1x8", "3x4"])
def test_rounded_gate_sigmoid_is_close_to_torch(device, monkeypatch, config):
    """Within one bf16 ulp of torch.sigmoid, or 1e-6 where the hardware
    sigmoid loses relative accuracy and then flushes (gates below about -14)."""
    gate = every_bf16_gate()
    sig = kernel_sigmoid(device, gate, config, monkeypatch).cpu()
    expected = torch.sigmoid(gate.float()).to(DTYPE)
    finite = torch.isfinite(gate)
    ulps = (sig.view(torch.int16).int() - expected.view(torch.int16).int()).abs()
    close = (ulps <= 1) | ((sig.float() - expected.float()).abs() <= 1e-6)
    assert close[finite].all()
    assert (ulps[finite & (gate > -14)] <= 1).all()
    assert torch.equal(sig[~finite].isnan(), gate[~finite].isnan())


try:
    import triton
    import triton.language as tl

    @triton.jit
    def _triton_sigmoid_kernel(x, y, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        g = tl.load(x + offs, mask=offs < n).to(tl.float32)
        tl.store(
            y + offs, (1.0 / (1.0 + tl.exp(-g))).to(y.dtype.element_ty), mask=offs < n
        )
except ImportError:
    triton = None


@pytest.mark.skipif(triton is None, reason="Triton is not installed")
def test_rounded_gate_sigmoid_matches_triton(device, monkeypatch):
    """Bit-identical to Triton's fp32 exp2/fdiv sigmoid; on older toolchains
    where Triton lowers 1 / (1 + exp(-g)) to SPV_INTEL_sigmoid (hardware
    math.sigm), verify the kernel still matches torch.sigmoid bit-for-bit on
    finite inputs and stays within the math.sigm tolerance against Triton."""
    gate = every_bf16_gate()
    sig = kernel_sigmoid(device, gate, "1x8", monkeypatch)
    flat = gate.to(device).flatten()
    expected = torch.empty_like(flat)
    compiled = _triton_sigmoid_kernel[(triton.cdiv(flat.numel(), 1024),)](
        flat, expected, flat.numel(), BLOCK=1024
    )
    spv = compiled.asm.get("spv", b"")
    llir = compiled.asm.get("llir", "")
    triton_uses_hw_sigmoid = (
        b"SPV_INTEL_sigmoid" in spv
        or b"FSigmoidINTEL" in spv
        or "FSigmoidINTEL" in llir
    )
    sig_flat = sig.flatten()
    if not triton_uses_hw_sigmoid:
        assert torch.equal(sig_flat.view(torch.int16), expected.view(torch.int16))
    else:
        finite = torch.isfinite(flat)
        torch_ref = torch.sigmoid(flat.float()).to(DTYPE)
        ulps = (
            sig_flat.view(torch.int16).int() - expected.view(torch.int16).int()
        ).abs()
        close = (ulps <= 1) | ((sig_flat.float() - expected.float()).abs() <= 1e-6)
        assert close[finite].all()
        assert (ulps[finite & (flat > -14)] <= 1).all()
        assert torch.equal(sig_flat[~finite].isnan(), expected[~finite].isnan())
        assert torch.equal(
            sig_flat[finite].view(torch.int16), torch_ref[finite].view(torch.int16)
        )


@pytest.mark.parametrize("kv", ["bf16", "fp8"])
@pytest.mark.parametrize("config", ["prefill", "1x1", "1x8", "2x4", "3x4", "4x1"])
@pytest.mark.parametrize("query_len", [1, 4])
def test_rounded_gate_matches_separate_bf16_gate(
    device, monkeypatch, kv, config, query_len
):
    """Bit-identical to gating the stored bf16 output with the bf16 sigmoid."""
    monkeypatch.setenv("DEEPKLOX_QSA_DECODE", config)
    data = QsaAttnInputs(
        num_reqs=3,
        ctx_len=3000,
        query_len=query_len,
        num_heads=12,
        num_kv_heads=1,
        width=2051,
        device=device,
        pad_rows=(1,),
        empty_rows=(2,),
    )
    scales = {}
    if kv == "fp8":
        data, _, (k_scale, v_scale) = quantize_kv_fp8(data)
        scales = {"k_scale": k_scale, "v_scale": v_scale}
    sig_table = kernel_sigmoid(device, every_bf16_gate(), "1x1", monkeypatch)
    monkeypatch.setenv("DEEPKLOX_QSA_DECODE", config)
    sig_table = sig_table.flatten()[: 1 << 16].float()
    torch.manual_seed(0)
    gate = (torch.randn_like(data.q, dtype=torch.float32) * 4).to(DTYPE)
    gate[0, 0, :4] = torch.tensor([-100.0, 100.0, float("inf"), -float("inf")])
    ungated = run_or_skip(data, **scales)
    gated = run_or_skip(data, output_gate=gate, round_before_gate=True, **scales)
    sig = sig_table[gate.view(torch.int16).long() & 0xFFFF]
    expected = (ungated.float() * sig).to(DTYPE)
    assert torch.equal(gated.view(torch.int16), expected.view(torch.int16))


def causal_block_indices(ctx_len, query_len, gen, block_topk=512, ratio=4):
    """Index rows the way vLLM's qsa_expand_block_indices builds them.

    Query row i sits at position ctx_len - query_len + i and selects its top
    ``block_topk`` visible compression groups (all of them while they fit),
    expanded to ``ratio`` tokens each and in score order, then the incomplete
    causal tail.
    """
    width = block_topk * ratio + ratio - 1
    pos = torch.arange(ctx_len - query_len, ctx_len)
    groups = max(ctx_len // ratio, 1)
    visible = (pos + 1) // ratio
    col = torch.arange(groups)
    scores = torch.rand(query_len, groups, generator=gen)
    scores = scores.masked_fill(col[None, :] >= visible[:, None], -float("inf"))
    k = min(block_topk, groups)
    sel = torch.topk(scores, k, dim=-1).indices
    sel = torch.cat([sel, torch.zeros(query_len, block_topk - k, dtype=sel.dtype)], 1)
    complete = visible.clamp(max=block_topk)
    cols = torch.arange(width)
    expanded = complete[:, None] * ratio
    is_exp = cols[None, :] < expanded
    tok_exp = sel[:, (cols // ratio).clamp(max=block_topk - 1)] + 0
    tok_exp = tok_exp * ratio + (cols % ratio)[None, :]
    toff = cols[None, :] - expanded
    tail_start = visible * ratio
    is_tail = (~is_exp) & (toff < (pos + 1 - tail_start)[:, None]) & (toff < ratio - 1)
    tok = torch.where(is_exp, tok_exp, tail_start[:, None] + toff)
    return torch.where(is_exp | is_tail, tok, -1).to(torch.int32)


def expand_selected_blocks(selected, positions, seq_lens, token_to_req, slots, ratio):
    """vLLM's qsa_expand_mask_block_indices (masked output), on CPU."""
    selected, positions = selected.cpu().long(), positions.cpu().long()
    seq_lens, token_to_req = seq_lens.cpu().long(), token_to_req.cpu().long()
    rows, block_topk = selected.shape
    width = block_topk * ratio + ratio - 1
    num_seqs = seq_lens.shape[0]
    cols = torch.arange(width)[None, :]
    req = token_to_req[:, None]
    req_ok = (req >= 0) & (req < num_seqs)
    pos = positions[:, None]
    seq_len = torch.where(req_ok, seq_lens[req.clamp(0, num_seqs - 1)], 0)
    visible = torch.div(pos + 1, ratio, rounding_mode="trunc")
    groups = torch.minimum(
        torch.minimum(visible, torch.div(seq_len, ratio, rounding_mode="trunc")),
        torch.tensor(block_topk),
    )
    expanded = groups * ratio
    is_exp = cols < expanded
    rank = (cols // ratio).clamp(max=block_topk - 1).expand(rows, -1)
    chosen = torch.where(is_exp, selected.gather(1, rank), -1)
    toff = cols - expanded
    tail_start = visible * ratio
    is_tail = ~is_exp & (toff < pos + 1 - tail_start) & (toff < ratio - 1)
    tok = torch.where(is_exp, chosen * ratio + cols % ratio, tail_start + toff)
    valid = (
        req_ok
        & (pos >= 0)
        & (is_exp | is_tail)
        & (~is_exp | ((chosen >= 0) & (chosen < visible)))
        & (tok >= 0)
        & (tok <= pos)
        & (tok < seq_len)
        & (slots.cpu()[:rows, None] >= 0)
    )
    return torch.where(valid, tok, -1).to(torch.int32)


def prefill_block_order(selected, positions, seq_lens, token_to_req, ratio):
    """The order the prefill kernels (bf16 and fp8 K/V) walk a block selection
    in: in a batch of more rows than sequences, a row whose first block_topk
    entries are all
    complete blocks, min(visible, seq_len // ratio) >= block_topk <= 512, walks
    them sorted ascending as unsigned (negative ids last); every other row is
    walked as given."""
    selected = selected.cpu().clone()
    positions, seq_lens = positions.cpu().long(), seq_lens.cpu().long()
    token_to_req = token_to_req.cpu().long()
    block_topk = selected.shape[1]
    if not 1 < block_topk <= 512 or selected.shape[0] <= seq_lens.shape[0]:
        return selected
    for row in range(selected.shape[0]):
        req = int(token_to_req[row])
        if not 0 <= req < seq_lens.shape[0] or positions[row] < 0:
            continue
        visible = (int(positions[row]) + 1) // ratio
        if min(visible, int(seq_lens[req]) // ratio) < block_topk:
            continue
        head = selected[row].long() & 0xFFFFFFFF
        selected[row] = head.sort().values.to(torch.int32)
    return selected


# Last query position and sequence length per request of block_selection_case:
# every tail length, short contexts with fewer complete groups than
# block_topk, a sequence length below the position, an empty sequence and full
# budgets.
BLOCK_CASE_LAST = [2999, 2998, 37, 6, 1500, 2, 2051, 1023, 4, 2999]
BLOCK_CASE_SEQ_LENS = [3000, 2999, 38, 7, 1200, 3, 2052, 1024, 0, 3000]


def block_selection_case(
    device,
    ratio,
    block_topk,
    seed=0,
    *,
    num_heads=12,
    num_kv_heads=1,
    page_size=PAGE_SIZE,
    num_reqs=6,
):
    """Decode/verify rows whose selected blocks hit every expansion rule."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    data = QsaAttnInputs(
        num_reqs=num_reqs,
        ctx_len=3000,
        query_len=4,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        width=16,
        device=device,
        page_size=page_size,
        seed=seed,
    )
    rows = data.rows
    # Consecutive positions per request.
    last = torch.tensor(BLOCK_CASE_LAST[:num_reqs]).repeat_interleave(4)
    positions = last - torch.arange(4).flip(0).repeat(num_reqs)
    seq_lens = torch.tensor(BLOCK_CASE_SEQ_LENS[:num_reqs], dtype=torch.int32)
    slots = torch.arange(rows, dtype=torch.int64)
    token_to_req = data.token_to_req.cpu().clone()
    positions[21] = -1
    slots[5] = -1
    token_to_req[9] = -1
    token_to_req[10] = num_reqs  # past the last sequence
    groups = 3000 // ratio
    selected = torch.stack(
        [
            torch.randperm(groups + 40, generator=gen)[:block_topk] - 20
            for _ in range(rows)
        ]
    ).to(torch.int32)
    selected[selected < 0] = -1
    data.token_to_req = token_to_req.to(device)
    return data, dict(
        selected_blocks=selected.to(device),
        query_positions=positions.to(device),
        seq_lens=seq_lens.to(device),
        slot_mapping=slots.to(device),
        compress_ratio=ratio,
    )


def kv_inputs(data, kv):
    """(inputs, fp32 reference inputs, scale kwargs) over a bf16 or fp8 cache;
    set data.logical_indices first."""
    if kv == "bf16":
        return data, data, {}
    fp8, ref, (k_scale, v_scale) = quantize_kv_fp8(data)
    return fp8, ref, {"k_scale": k_scale, "v_scale": v_scale}


def run_blocks_or_skip(data, blocks, **kwargs):
    try:
        return deepklox.qsa_sparse_paged_attention_blocks(
            data.q,
            data.k_cache,
            data.v_cache,
            blocks["selected_blocks"],
            blocks["query_positions"],
            blocks["seq_lens"],
            blocks["slot_mapping"],
            blocks["compress_ratio"],
            data.block_table,
            data.token_to_req,
            **kwargs,
        )
    except RuntimeError as exc:
        if _missing_kernel(exc):
            pytest.skip(str(exc))
        raise


# 8 (row, KV head) pairs of a 12-head group, one row per request, 2051-wide
# bf16 selection: the default dispatch takes 8x4 (8x8 would fill the whole
# wave).
@pytest.mark.parametrize("num_reqs,num_heads,num_kv_heads", [(8, 12, 1), (4, 24, 2)])
def test_sparse_eight_pairs_graph_replay(
    device, monkeypatch, num_reqs, num_heads, num_kv_heads
):
    """Default dispatch at 8 pairs: an empty selection tail, graph replay."""
    monkeypatch.delenv("DEEPKLOX_QSA_DECODE", raising=False)
    data = QsaAttnInputs(
        num_reqs=num_reqs,
        ctx_len=4096,
        query_len=1,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        width=2051,
        page_size=1600,
        device=device,
    )
    generator = torch.Generator(device="cpu").manual_seed(19)
    selected = torch.stack(
        [torch.randperm(1024, generator=generator)[:512] for _ in range(num_reqs)]
    ).to(device=device, dtype=torch.int32)
    selected[1, 100:] = -1
    blocks = {
        "selected_blocks": selected,
        "query_positions": torch.full(
            (num_reqs,), 4095, dtype=torch.int64, device=device
        ),
        "seq_lens": torch.full((num_reqs,), 4096, dtype=torch.int32, device=device),
        "slot_mapping": torch.arange(num_reqs, dtype=torch.int64, device=device),
        "compress_ratio": 4,
    }
    data.logical_indices = expand_selected_blocks(
        selected,
        blocks["query_positions"],
        blocks["seq_lens"],
        data.token_to_req,
        blocks["slot_mapping"],
        4,
    ).to(device)
    assert_matches(run_blocks_or_skip(data, blocks), data)

    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        actual = run_blocks_or_skip(data, blocks)
    data.q.mul_(0.5)
    graph.replay()
    assert_matches(actual, data)


@pytest.mark.parametrize("kv", ["bf16", "fp8"])
@pytest.mark.parametrize("config", [None, "prefill", "1x1", "1x8", "2x4", "3x4", "4x1"])
@pytest.mark.parametrize("ratio,block_topk", [(4, 512), (4, 100), (1, 300), (8, 64)])
def test_block_selection_matches_expanded_indices(
    device, monkeypatch, kv, config, ratio, block_topk
):
    """Expanding blocks in the index read == attending to expanded indices."""
    if config is not None:
        monkeypatch.setenv("DEEPKLOX_QSA_DECODE", config)
    data, blocks = block_selection_case(device, ratio, block_topk)
    selected = blocks["selected_blocks"]
    if config == "prefill":
        selected = prefill_block_order(
            selected,
            blocks["query_positions"],
            blocks["seq_lens"],
            data.token_to_req,
            ratio,
        )
    data.logical_indices = expand_selected_blocks(
        selected,
        blocks["query_positions"],
        blocks["seq_lens"],
        data.token_to_req,
        blocks["slot_mapping"],
        ratio,
    ).to(device)
    scales = {}
    if kv == "fp8":
        data, _, (k_scale, v_scale) = quantize_kv_fp8(data)
        scales = {"k_scale": k_scale, "v_scale": v_scale}
    gate = torch.randn_like(data.q)
    for kwargs in ({}, {"output_gate": gate, "round_before_gate": True}):
        expected = run_or_skip(data, **scales, **kwargs)
        actual = run_blocks_or_skip(data, blocks, **scales, **kwargs)
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    assert (actual[[5, 9, 10, 21]] == 0).all()
    assert actual[0].any()


def check_blocks_match_expanded(data, blocks, ratio, sorted_walk=False, kv="bf16"):
    """Both entry points, ungated / fp32 gate / rounded gate, bit for bit, and
    the token-id result against the fp32 reference.  sorted_walk: the blocks
    run on a prefill kernel, which walks them in prefill_block_order."""
    selected = blocks["selected_blocks"]
    if sorted_walk:
        selected = prefill_block_order(
            selected,
            blocks["query_positions"],
            blocks["seq_lens"],
            data.token_to_req,
            ratio,
        )
    data.logical_indices = expand_selected_blocks(
        selected,
        blocks["query_positions"],
        blocks["seq_lens"],
        data.token_to_req,
        blocks["slot_mapping"],
        ratio,
    ).to(data.device)
    data, ref, scales = kv_inputs(data, kv)
    gen = torch.Generator(device="cpu").manual_seed(1)
    gate = torch.randn(data.q.shape, generator=gen).to(DTYPE).to(data.device)
    for kwargs in (
        {},
        {"output_gate": gate},
        {"output_gate": gate, "round_before_gate": True},
    ):
        expected = run_or_skip(data, **scales, **kwargs)
        actual = run_blocks_or_skip(data, blocks, **scales, **kwargs)
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
        if not kwargs:
            # Rows 9 and 10 have invalid requests; the reference never reads
            # their (empty) selection's request.
            assert_matches(expected, ref)
    masked = [5, 9, 10, 21] + ([32, 33, 34, 35] if data.rows > 32 else [])
    assert (actual[masked] == 0).all()
    assert actual[0].any()


# TP1 / TP2 / TP4 / TP8 head groups and the three page addressing modes
# (shift, generic division, the 832 / 1664 constants) for the blocks entry
# point; test_block_selection_matches_expanded_indices covers 12:1 at page 64.
@pytest.mark.parametrize("num_heads,num_kv_heads", HEAD_SHAPES)
@pytest.mark.parametrize("page_size", [64, 96, 832])
@pytest.mark.parametrize("config", [None, "prefill", "1x1", "1x8", "2x4", "1x16"])
def test_block_selection_head_groups(
    device, monkeypatch, num_heads, num_kv_heads, page_size, config
):
    if config is not None:
        monkeypatch.setenv("DEEPKLOX_QSA_DECODE", config)
    data, blocks = block_selection_case(
        device,
        4,
        512,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        page_size=page_size,
    )
    check_blocks_match_expanded(data, blocks, 4, sorted_walk=config == "prefill")


# 40 rows at 12:1 with a non-power-of-two page size takes the FastDiv decode
# specialization (launch_decode), which the 24-row cases never reach.
@pytest.mark.parametrize("num_heads,num_kv_heads", [(12, 1), (6, 1)])
@pytest.mark.parametrize("page_size", [96, 130])
@pytest.mark.parametrize("config", [None, "1x1", "1x8", "2x4"])
def test_block_selection_40_rows(
    device, monkeypatch, num_heads, num_kv_heads, page_size, config
):
    if config is not None:
        monkeypatch.setenv("DEEPKLOX_QSA_DECODE", config)
    data, blocks = block_selection_case(
        device,
        4,
        512,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        page_size=page_size,
        num_reqs=10,
    )
    assert data.rows == 40
    check_blocks_match_expanded(data, blocks, 4, sorted_walk=config == "prefill")


# With one row per sequence (decode) the prefill kernels walk the selection
# as given: the rows share no KV, so they do not sort them.
@pytest.mark.parametrize("kv", ["bf16", "fp8"])
@pytest.mark.parametrize("num_heads,num_kv_heads", [(12, 1), (24, 2)])
def test_block_selection_prefill_one_row_per_sequence_keeps_order(
    device, monkeypatch, kv, num_heads, num_kv_heads
):
    monkeypatch.setenv("DEEPKLOX_QSA_DECODE", "prefill")
    ratio, block_topk, num_reqs, ctx_len = 4, 512, 24, 3000
    data = QsaAttnInputs(
        num_reqs=num_reqs,
        ctx_len=ctx_len,
        query_len=1,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        width=16,
        device=device,
    )
    gen = torch.Generator(device="cpu").manual_seed(5)
    positions = torch.full((num_reqs,), ctx_len - 1, dtype=torch.int64)
    seq_lens = torch.full((num_reqs,), ctx_len, dtype=torch.int32)
    slots = torch.arange(num_reqs, dtype=torch.int64)
    selected = torch.stack(
        [
            torch.randperm(ctx_len // ratio, generator=gen)[:block_topk]
            for _ in range(num_reqs)
        ]
    ).to(torch.int32)
    blocks = dict(
        selected_blocks=selected.to(device),
        query_positions=positions.to(device),
        seq_lens=seq_lens.to(device),
        slot_mapping=slots.to(device),
        compress_ratio=ratio,
    )
    assert torch.equal(
        prefill_block_order(selected, positions, seq_lens, data.token_to_req, ratio),
        selected,
    )
    data.logical_indices = expand_selected_blocks(
        selected, positions, seq_lens, data.token_to_req, slots, ratio
    ).to(device)
    data, ref, scales = kv_inputs(data, kv)
    expected = run_or_skip(data, **scales)
    actual = run_blocks_or_skip(data, blocks, **scales)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    assert_matches(expected, ref)


# Below 32 (row, KV head) pairs the default dispatch also takes the prefill
# kernel for a selection whose expanded width, block_topk * ratio + ratio - 1,
# fits in one 16-token tile, so it walks those rows sorted too; one block more
# takes the decode kernels, which keep the input order.
@pytest.mark.parametrize("kv", ["bf16", "fp8"])
@pytest.mark.parametrize("num_heads,num_kv_heads", [(12, 1), (6, 1)])
@pytest.mark.parametrize(
    "ratio,block_topk,sorted_walk",
    [(4, 3, True), (2, 7, True), (1, 16, True), (4, 4, False), (2, 8, False), (1, 17, False)],
)
def test_block_selection_one_tile_small_batch(
    device, monkeypatch, kv, num_heads, num_kv_heads, ratio, block_topk, sorted_walk
):
    monkeypatch.delenv("DEEPKLOX_QSA_DECODE", raising=False)
    data, blocks = block_selection_case(
        device, ratio, block_topk, num_heads=num_heads, num_kv_heads=num_kv_heads
    )
    assert data.rows * num_kv_heads < 32
    check_blocks_match_expanded(data, blocks, ratio, sorted_walk=sorted_walk, kv=kv)


# Above 1024 rows the default dispatch takes the prefill kernel, which walks
# the blocks of a row with block_topk complete ones in ascending order: the
# result equals the token-id entry point over the sorted selection, bit for
# bit, whatever the input order, and block_topk above kQsaSortMaxBlocks keeps
# the input order.  Request 0 has fewer complete groups than block_topk in its
# first rows, which are walked as given.
@pytest.mark.parametrize("kv", ["bf16", "fp8"])
@pytest.mark.parametrize("num_heads,num_kv_heads", HEAD_SHAPES)
@pytest.mark.parametrize("block_topk", [512, 520])
def test_block_selection_prefill_walks_sorted_blocks(
    device, kv, num_heads, num_kv_heads, block_topk
):
    query_len, ctx_len, ratio = 544, 6000, 4
    data = QsaAttnInputs(
        num_reqs=2,
        ctx_len=ctx_len,
        query_len=query_len,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        width=16,
        device=device,
    )
    rows = data.rows
    gen = torch.Generator(device="cpu").manual_seed(3)
    arange = torch.arange(query_len)
    positions = torch.cat([arange, ctx_len - query_len + arange])
    seq_lens = torch.tensor([query_len, ctx_len], dtype=torch.int32)
    groups = ctx_len // ratio
    selected = torch.stack(
        [
            torch.randperm(groups + 40, generator=gen)[:block_topk] - 20
            for _ in range(rows)
        ]
    ).to(torch.int32)
    selected[selected < 0] = -1
    blocks = dict(
        selected_blocks=selected.to(device),
        query_positions=positions.to(device),
        seq_lens=seq_lens.to(device),
        slot_mapping=torch.arange(rows, dtype=torch.int64, device=device),
        compress_ratio=ratio,
    )
    walked = selected
    if block_topk <= 512:
        walked = prefill_block_order(
            selected, positions, seq_lens, data.token_to_req, ratio
        )
    data.logical_indices = expand_selected_blocks(
        walked,
        positions,
        seq_lens,
        data.token_to_req,
        blocks["slot_mapping"],
        ratio,
    ).to(device)
    data, ref, scales = kv_inputs(data, kv)
    gate = torch.randn(data.q.shape, generator=gen).to(DTYPE).to(device)
    kwargs = {"output_gate": gate, "round_before_gate": True, **scales}
    expected = run_or_skip(data, **kwargs)
    actual = run_blocks_or_skip(data, blocks, **kwargs)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    if block_topk <= 512:
        presorted = run_blocks_or_skip(
            data,
            dict(blocks, selected_blocks=walked.to(device)),
            blocks_ascending=True,
            **kwargs,
        )
        assert torch.equal(actual.view(torch.int16), presorted.view(torch.int16))
    assert_matches(run_or_skip(data, **scales), ref)


def sorted_walk_case(
    device, block_topk, counts, *, num_heads=12, num_kv_heads=1, seed=5
):
    """One row per entry of counts, holding that many complete blocks (the
    kernel takes at most block_topk) and a two-token tail, then four invalid
    rows (position, slot_mapping, token_to_req below and above range).
    Selections hold negative, oversized and extreme ids."""
    ratio, ctx_len = 4, 2200
    rows = len(counts) + 4
    gen = torch.Generator(device="cpu").manual_seed(seed)
    data = QsaAttnInputs(
        num_reqs=1,
        ctx_len=ctx_len,
        query_len=rows,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        width=16,
        device=device,
        seed=seed,
    )
    positions = torch.tensor([ratio * c + 1 for c in counts] + [100] * 4)
    positions[len(counts)] = -1
    slots = torch.arange(rows, dtype=torch.int64)
    slots[len(counts) + 1] = -1
    token_to_req = torch.zeros(rows, dtype=torch.int32)
    token_to_req[len(counts) + 2] = -1
    token_to_req[len(counts) + 3] = 1
    selected = torch.stack(
        [
            torch.randperm(ctx_len // ratio + 40, generator=gen)[:block_topk] - 20
            for _ in range(rows)
        ]
    ).to(torch.int32)
    selected[selected < 0] = -1
    if block_topk > 2:
        selected[::3, 0] = -(2**31)
        selected[1::3, 1] = 2**31 - 1
    data.token_to_req = token_to_req.to(device)
    blocks = dict(
        selected_blocks=selected.to(device),
        query_positions=positions.to(device),
        seq_lens=torch.tensor([ctx_len], dtype=torch.int32, device=device),
        slot_mapping=slots.to(device),
        compress_ratio=ratio,
    )
    return data, blocks, list(range(len(counts), rows))


def walked_blocks(data, blocks):
    """The token ids of the order the prefill kernels walk the blocks in."""
    walked = prefill_block_order(
        blocks["selected_blocks"],
        blocks["query_positions"],
        blocks["seq_lens"],
        data.token_to_req,
        blocks["compress_ratio"],
    )
    return expand_selected_blocks(
        walked,
        blocks["query_positions"],
        blocks["seq_lens"],
        data.token_to_req,
        blocks["slot_mapping"],
        blocks["compress_ratio"],
    ).to(data.device)


def boundary_counts(block_topk):
    """Complete-block counts below, at and above block_topk."""
    counts = {0, 1, 2, 3, block_topk - 1, block_topk, block_topk + 1}
    return sorted(c for c in counts if 0 <= c <= 549) * 2


# The prefill kernel sorts a row's ids into its (KV head, row) slice of a
# [KV heads, rows, block_topk] scratch when it has block_topk complete blocks: rows just below, at and above that count,
# block_topk below, at and above the sorter's 512-id limit (and 1, which has
# nothing to sort), rows that do not fill the last 16-row work-group, invalid
# rows and ids of every sign.  The result equals the token-id entry point over
# the torch-sorted selection, bit for bit, whatever the order of the selection.
@pytest.mark.parametrize("kv", ["bf16", "fp8"])
@pytest.mark.parametrize("num_heads,num_kv_heads", HEAD_SHAPES)
@pytest.mark.parametrize("block_topk", [1, 2, 16, 17, 100, 512, 513])
def test_block_selection_sorted_walk_boundaries(
    device, monkeypatch, kv, num_heads, num_kv_heads, block_topk
):
    monkeypatch.setenv("DEEPKLOX_QSA_DECODE", "prefill")
    data, blocks, invalid = sorted_walk_case(
        device,
        block_topk,
        boundary_counts(block_topk),
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
    )
    data.logical_indices = walked_blocks(data, blocks)
    data, ref, scales = kv_inputs(data, kv)
    gate = torch.randn(data.q.shape, dtype=torch.float32).to(DTYPE).to(device)
    kwargs = {"output_gate": gate, "round_before_gate": True, **scales}
    expected = run_or_skip(data, **kwargs)
    actual = run_blocks_or_skip(data, blocks, **kwargs)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    again = run_blocks_or_skip(data, blocks, **kwargs)
    assert torch.equal(actual.view(torch.int16), again.view(torch.int16))
    assert (actual[invalid] == 0).all()
    assert actual[len(blocks["selected_blocks"]) - 5].any()
    assert_matches(run_or_skip(data, **scales), ref)


GRAPH_HEAD_SHAPES = get_scope_params(
    {"default": HEAD_SHAPES}, {"default": [(24, 2), (12, 1)]}
)


# The prefill kernel sorts the selection into a scratch allocated by the op: a
# graph captures that allocation, and every replay must sort the selection and
# the metadata it finds in place, with other allocations of the scratch's size
# in between and next to a second graph.
@pytest.mark.skipif(
    not hasattr(torch.xpu, "XPUGraph"), reason="torch.xpu graph capture unavailable"
)
@pytest.mark.parametrize("num_heads,num_kv_heads", GRAPH_HEAD_SHAPES)
def test_block_selection_prefill_graph_replay(
    device, monkeypatch, num_heads, num_kv_heads
):
    monkeypatch.setenv("DEEPKLOX_QSA_DECODE", "prefill")
    counts = [0, 1, 2, 3, 100, 256, 511, 512, 549] * 3
    make = lambda seed: sorted_walk_case(  # noqa: E731
        device, 512, counts, num_heads=num_heads, num_kv_heads=num_kv_heads, seed=seed
    )
    data, blocks, _ = make(5)
    other = make(6)[1]["selected_blocks"]
    rows = data.rows
    gate = torch.randn(data.q.shape, dtype=torch.float32).to(DTYPE).to(device)

    def call(sel, pos, seq, out=None):
        return run_blocks_or_skip(
            data,
            dict(blocks, selected_blocks=sel, query_positions=pos, seq_lens=seq),
            out=out,
            output_gate=gate,
            round_before_gate=True,
        )

    def check(out, sel, pos, seq):
        torch.xpu.synchronize()
        eager = call(sel, pos, seq)
        assert torch.equal(out.view(torch.int16), eager.view(torch.int16))
        # The token-id entry point over the torch-sorted selection.
        walked = dict(blocks, selected_blocks=sel, query_positions=pos, seq_lens=seq)
        data.logical_indices = walked_blocks(data, walked)
        independent = run_or_skip(data, output_gate=gate, round_before_gate=True)
        assert torch.equal(out.view(torch.int16), independent.view(torch.int16))

    sel = blocks["selected_blocks"].clone()
    pos = blocks["query_positions"].clone()
    seq = blocks["seq_lens"].clone()
    out = torch.empty_like(data.q)
    for _ in range(3):  # warm the allocator and the kernels before capture
        call(sel, pos, seq, out)
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        call(sel, pos, seq, out)

    out.zero_()
    graph.replay()
    check(out, sel, pos, seq)

    sel.copy_(other)  # selection rewritten in place
    out.zero_()
    graph.replay()
    check(out, sel, pos, seq)

    junk = [
        torch.full((rows, 512), 0x7FFFFFFF, dtype=torch.int32, device=device)
        for _ in range(4)
    ]
    out.zero_()
    graph.replay()
    check(out, sel, pos, seq)
    del junk

    seq.fill_(1500)  # fewer complete blocks per row
    pos.clamp_(max=1499)
    out.zero_()
    graph.replay()
    check(out, sel, pos, seq)

    out2 = torch.empty_like(data.q)
    sel2 = blocks["selected_blocks"].clone()
    graph2 = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph2):
        call(sel2, blocks["query_positions"], blocks["seq_lens"], out2)
    for _ in range(3):
        graph.replay()
        graph2.replay()
    check(out, sel, pos, seq)
    check(out2, sel2, blocks["query_positions"], blocks["seq_lens"])


@pytest.mark.parametrize("num_heads,num_kv_heads", HEAD_SHAPES)
def test_block_selection_empty_batch(device, num_heads, num_kv_heads):
    require_attention(device)
    q = torch.empty(0, num_heads, HEAD_DIM, dtype=DTYPE, device=device)
    kv = torch.zeros(2, PAGE_SIZE, num_kv_heads, HEAD_DIM, dtype=DTYPE, device=device)
    i32 = dict(dtype=torch.int32, device=device)
    i64 = dict(dtype=torch.int64, device=device)
    out = deepklox.qsa_sparse_paged_attention_blocks(
        q,
        kv,
        kv,
        torch.empty(0, 512, **i32),
        torch.empty(0, **i64),
        torch.ones(1, **i32),
        torch.empty(0, **i64),
        4,
        torch.zeros(1, 2, **i32),
        torch.empty(0, **i32),
        output_gate=torch.empty_like(q),
        round_before_gate=True,
    )
    assert out.shape == q.shape


# round_before_gate and the reorganized fp32 gate path (gate loaded before the
# tiles with local partitions) at every head group; the tests above cover 12:1.
@pytest.mark.parametrize("num_heads,num_kv_heads", HEAD_SHAPES)
@pytest.mark.parametrize("config", ["prefill", "1x1", "1x8", "2x4", "3x4", "1x16"])
def test_rounded_gate_head_groups(device, monkeypatch, num_heads, num_kv_heads, config):
    sig_table = kernel_sigmoid(device, every_bf16_gate(), "1x1", monkeypatch)
    sig_table = sig_table.flatten()[: 1 << 16].float()
    monkeypatch.setenv("DEEPKLOX_QSA_DECODE", config)
    data = QsaAttnInputs(
        num_reqs=3,
        ctx_len=3000,
        query_len=4,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        width=2051,
        device=device,
        pad_rows=(1,),
        empty_rows=(2,),
    )
    gen = torch.Generator(device="cpu").manual_seed(0)
    gate = (torch.randn(data.q.shape, generator=gen) * 4).to(DTYPE).to(device)
    ungated = run_or_skip(data)
    assert_matches(ungated, data)
    gated = run_or_skip(data, output_gate=gate, round_before_gate=True)
    sig = sig_table[gate.view(torch.int16).long() & 0xFFFF]
    expected = (ungated.float() * sig).to(DTYPE)
    assert torch.equal(gated.view(torch.int16), expected.view(torch.int16))
    plain = run_or_skip(data, output_gate=gate)
    ref = ref_qsa_sparse_paged_attention(data).float() * torch.sigmoid(gate.float())
    torch.testing.assert_close(
        plain.float().cpu(), ref.to(DTYPE).float().cpu(), rtol=2e-2, atol=2e-2
    )


def test_block_selection_rejects_bad_metadata(device):
    data, blocks = block_selection_case(device, 4, 512)
    with pytest.raises(RuntimeError, match="compress_ratio must be a power of two"):
        run_blocks_or_skip(data, dict(blocks, compress_ratio=3))
    with pytest.raises(RuntimeError, match="query_positions must be contiguous int64"):
        run_blocks_or_skip(
            data, dict(blocks, query_positions=blocks["query_positions"].int())
        )
    with pytest.raises(RuntimeError, match="seq_lens must be contiguous int32"):
        run_blocks_or_skip(data, dict(blocks, seq_lens=blocks["seq_lens"].long()))
    with pytest.raises(RuntimeError, match="slot_mapping must be contiguous int64"):
        run_blocks_or_skip(data, dict(blocks, slot_mapping=blocks["slot_mapping"][:3]))


@pytest.mark.parametrize("kv", ["bf16", "fp8"])
@pytest.mark.parametrize(
    "num_heads,num_kv_heads,page_size",
    [(6, 1, 832), (6, 1, 64), (24, 2, 64), (12, 1, 832)],
)
def test_prefill_causal_selection(
    device, kernel, kv, num_heads, num_kv_heads, page_size
):
    """Prefill-shaped batch: causal top-k groups, several requests.

    Request lengths are not multiples of the fused kernel's rows-per-work-group,
    so work-groups straddle request boundaries, and every cache slot past a
    request's last token is NaN: a masked-out token must never reach the
    output through 0 * NaN.
    """
    gen = torch.Generator(device="cpu").manual_seed(0)
    lens = [(2500, 2500), (1400, 37), (3000, 403)]  # (ctx_len, query_len)
    data = QsaAttnInputs.__new__(QsaAttnInputs)
    rows = sum(q for _, q in lens)
    pages = [math.ceil(c / page_size) for c, _ in lens]
    total_pages = sum(pages) + 1
    kv_shape = (total_pages, page_size, num_kv_heads, HEAD_DIM)
    k_cache = torch.full(kv_shape, float("nan"), dtype=DTYPE)
    v_cache = torch.full(kv_shape, float("nan"), dtype=DTYPE)
    perm = torch.randperm(total_pages, generator=gen).to(torch.int32)
    table = torch.zeros(len(lens), max(pages), dtype=torch.int32)
    flat_k = k_cache.view(-1, num_kv_heads, HEAD_DIM)
    flat_v = v_cache.view(-1, num_kv_heads, HEAD_DIM)
    start = 0
    indices, t2r = [], []
    for r, ((ctx, qlen), npg) in enumerate(zip(lens, pages)):
        table[r, :npg] = perm[start : start + npg]
        start += npg
        tok = torch.arange(ctx)
        phys = table[r, tok // page_size].long() * page_size + tok % page_size
        flat_k[phys] = torch.randn(ctx, num_kv_heads, HEAD_DIM, generator=gen).to(DTYPE)
        flat_v[phys] = torch.randn(ctx, num_kv_heads, HEAD_DIM, generator=gen).to(DTYPE)
        indices.append(causal_block_indices(ctx, qlen, gen))
        t2r += [r] * qlen
    data.q = torch.randn(rows, num_heads, HEAD_DIM, generator=gen).to(DTYPE).to(device)
    data.k_cache = k_cache.to(device)
    data.v_cache = v_cache.to(device)
    data.block_table = table.to(device)
    data.logical_indices = torch.cat(indices).to(device)
    data.token_to_req = torch.tensor(t2r, dtype=torch.int32, device=device)
    data.page_size = page_size

    if kv == "fp8":
        out, ref = run_fp8(data)
    else:
        out, ref = run_or_skip(data), data
    assert torch.isfinite(out.float()).all()
    assert_matches(out, ref)


@pytest.mark.parametrize("num_heads,num_kv_heads", [(2, 1), (16, 1), (5, 1)])
def test_rejects_unsupported_head_ratios(device, num_heads, num_kv_heads):
    require_attention(device)
    data = QsaAttnInputs(
        num_reqs=1,
        ctx_len=256,
        query_len=1,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        width=64,
        device=device,
    )
    with pytest.raises(RuntimeError, match="query heads per KV head"):
        run_or_skip(data)


def test_rejects_bad_shapes(device):
    require_attention(device)
    data = QsaAttnInputs(
        num_reqs=2,
        ctx_len=1024,
        query_len=1,
        num_heads=24,
        num_kv_heads=2,
        width=259,
        device=device,
    )
    with pytest.raises(RuntimeError):
        deepklox.qsa_sparse_paged_attention(
            data.q.float(),
            data.k_cache,
            data.v_cache,
            data.logical_indices,
            data.block_table,
            data.token_to_req,
        )
    with pytest.raises(RuntimeError):
        deepklox.qsa_sparse_paged_attention(
            data.q,
            data.k_cache,
            data.v_cache,
            data.logical_indices.long(),
            data.block_table,
            data.token_to_req,
        )


@pytest.mark.parametrize(
    "config", ["1x1", "1x2", "1x8", "3x1", "8x1", "4x4", "16x8", "64x1"]
)
def test_decode_splits_ragged_rows(device, monkeypatch, config):
    """Local and global partitions cover padding, empty rows and partitions
    with no tiles (16x8 and 64x1 leave most of them empty)."""
    monkeypatch.setenv("DEEPKLOX_QSA_DECODE", config)
    data = QsaAttnInputs(
        num_reqs=3,
        ctx_len=2500,
        query_len=3,
        num_heads=12,
        num_kv_heads=1,
        width=515,
        device=device,
        page_size=832,
        pad_rows=(1, 4),
        empty_rows=(3, 8),
    )
    out = run_or_skip(data)
    assert torch.isfinite(out.float()).all()
    assert (out[[3, 8]] == 0).all()
    assert_matches(out, data)


# ---------------------------------------------------------------------------
# fp8 e4m3 K/V cache
# ---------------------------------------------------------------------------
FP8_MAX = 448.0


def quantize_kv_fp8(data):
    """Returns (fp8 inputs, dequantized bf16-free reference inputs, scales).

    Per-tensor scales, as vLLM's layer._k_scale_float / _v_scale_float.  The
    reference attends over the exact dequantized values in fp32.
    """
    fp8 = QsaAttnInputs.__new__(QsaAttnInputs)
    fp8.__dict__.update(data.__dict__)
    ref = QsaAttnInputs.__new__(QsaAttnInputs)
    ref.__dict__.update(data.__dict__)
    scales = []
    for name in ("k_cache", "v_cache"):
        src = getattr(data, name).float()
        finite = src[torch.isfinite(src)]
        scale = float(finite.abs().amax().clamp_min(1e-4)) / FP8_MAX
        quant = (src / scale).to(torch.float8_e4m3fn)
        setattr(fp8, name, quant)
        setattr(ref, name, quant.float() * scale)
        scales.append(scale)
    return fp8, ref, scales


def run_fp8(data, **kwargs):
    fp8, ref, (k_scale, v_scale) = quantize_kv_fp8(data)
    out = run_or_skip(fp8, k_scale=k_scale, v_scale=v_scale, **kwargs)
    return out, ref


# Small fp8 batches run the decode kernel, prefill-sized ones the prefill fp8
# kernel, as for bf16 (see test_fp8_decode_partitions).
@pytest.mark.parametrize("num_heads,num_kv_heads", HEAD_SHAPES)
@pytest.mark.parametrize("width", [100, 128, 2051])
def test_fp8_kv(device, num_heads, num_kv_heads, width):
    data = QsaAttnInputs(
        num_reqs=2,
        ctx_len=4096,
        query_len=2,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        width=width,
        page_size=832,
        device=device,
        pad_rows=(1,),
        empty_rows=(2,),
    )
    out, ref = run_fp8(data)
    assert torch.isfinite(out.float()).all()
    assert (out[2] == 0).all()
    assert_matches(out, ref)


@pytest.mark.parametrize(
    "config",
    [None, "prefill", "1x1", "1x2", "1x4", "1x8", "1x16", "2x4", "3x4", "16x8", "64x1"],
)
@pytest.mark.parametrize("num_heads,num_kv_heads", HEAD_SHAPES)
def test_fp8_decode_partitions(device, monkeypatch, config, num_heads, num_kv_heads):
    """Every fp8 partitioning: padding, empty rows, partitions with no tiles
    (16x8, 64x1), the split-KV merge and the SLM combine of 4-dim units."""
    if config is not None:
        monkeypatch.setenv("DEEPKLOX_QSA_DECODE", config)
    data = QsaAttnInputs(
        num_reqs=3,
        ctx_len=2500,
        query_len=3,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        width=515,
        page_size=96,
        device=device,
        pad_rows=(1, 4),
        empty_rows=(3, 8),
    )
    out, ref = run_fp8(data)
    assert torch.isfinite(out.float()).all()
    assert (out[[3, 8]] == 0).all()
    assert_matches(out, ref)


def test_fp8_many_rows(device):
    """A prefill-sized fp8 batch, several requests sharing a cache."""
    data = QsaAttnInputs(
        num_reqs=2,
        ctx_len=2048,
        query_len=160,
        num_heads=12,
        num_kv_heads=1,
        width=515,
        page_size=832,
        device=device,
    )
    out, ref = run_fp8(data)
    assert_matches(out, ref)


def test_fp8_scales_and_sm_scale(device):
    """Large, unequal k/v scales and a custom sm_scale compose correctly."""
    data = QsaAttnInputs(
        num_reqs=2,
        ctx_len=1024,
        query_len=1,
        num_heads=24,
        num_kv_heads=2,
        width=259,
        device=device,
    )
    data.k_cache = (data.k_cache.float() * 0.25).to(DTYPE)
    data.v_cache = (data.v_cache.float() * 40.0).to(DTYPE)
    scale = 0.08
    out, ref = run_fp8(data, sm_scale=scale)
    ref.q = (data.q.float() * (scale / HEAD_DIM**-0.5)).to(DTYPE)
    torch.testing.assert_close(
        out.float().cpu(),
        ref_qsa_sparse_paged_attention(ref).float().cpu(),
        rtol=3e-2,
        atol=3e-2 * 40.0,
    )


def test_fp8_rejects_bad_dtypes(device):
    require_attention(device)
    data = QsaAttnInputs(
        num_reqs=1,
        ctx_len=512,
        query_len=1,
        num_heads=12,
        num_kv_heads=1,
        width=64,
        device=device,
    )
    fp8, _, _ = quantize_kv_fp8(data)
    with pytest.raises(RuntimeError):  # mixed K/V dtypes
        deepklox.qsa_sparse_paged_attention(
            data.q,
            fp8.k_cache,
            data.v_cache,
            data.logical_indices,
            data.block_table,
            data.token_to_req,
        )
    with pytest.raises(RuntimeError):  # scales on a bf16 cache
        deepklox.qsa_sparse_paged_attention(
            data.q,
            data.k_cache,
            data.v_cache,
            data.logical_indices,
            data.block_table,
            data.token_to_req,
            k_scale=2.0,
            v_scale=2.0,
        )


# ---------------------------------------------------------------------------
# indexer scoring (qsa_mqa_paged)
# ---------------------------------------------------------------------------
INDEXER_HEAD_DIM = 128
INDEXER_N_HEADS = 4
COMPRESS_RATIO = 4

requires_mqa = pytest.mark.skipif(
    not hasattr(deepklox._C, "qsa_mqa_paged"),
    reason="deepklox build predates qsa_mqa_paged",
)


class QsaMqaInputs:
    """Paged compressed-key cache plus the per-row indexer scoring metadata."""

    def __init__(
        self,
        *,
        num_reqs,
        compressed_len,
        device,
        query_len=1,
        num_heads=INDEXER_N_HEADS,
        head_dim=INDEXER_HEAD_DIM,
        page_size=PAGE_SIZE,
        compress_ratio=COMPRESS_RATIO,
        num_columns=None,
        index_dtype=torch.int32,
        invalid_rows=(),
        short_rows=(),
        short_blocks=3,
        seed=0,
    ):
        gen = torch.Generator(device="cpu").manual_seed(seed)
        rows = num_reqs * query_len
        pages_per_req = math.ceil(compressed_len / page_size)
        total_pages = num_reqs * pages_per_req
        # Raw token counts; visible_blocks below is these divided by
        # compress_ratio, which is what the kernel now consumes.
        seq_len = compressed_len * compress_ratio

        self.rows = rows
        self.page_size = page_size
        self.compress_ratio = compress_ratio

        def rand(*shape):
            return torch.randn(*shape, generator=gen, dtype=torch.float32).to(
                device=device, dtype=DTYPE
            )

        self.q = rand(rows, num_heads, head_dim)
        self.k_cache = rand(total_pages, page_size, 1, head_dim)

        # Shuffled page table: a bug that ignores the indirection and treats
        # column ids as physical offsets still passes with an identity table.
        perm = torch.randperm(total_pages, generator=gen).to(torch.int32)
        self.page_table = perm.view(num_reqs, pages_per_req).to(device)

        token_to_req = torch.arange(num_reqs, dtype=torch.int32).repeat_interleave(
            query_len
        )
        for row in invalid_rows:
            token_to_req[row] = -1
        self.token_to_req = token_to_req.to(device)

        positions = torch.full((rows,), seq_len - 1, dtype=index_dtype)
        for row in short_rows:
            positions[row] = short_blocks * compress_ratio - 1
        self.query_positions = positions.to(device)
        self.sequence_lengths = torch.full((num_reqs,), seq_len, dtype=index_dtype).to(
            device
        )

        self.arg_num_columns = num_columns
        self.num_columns = (
            pages_per_req * page_size if num_columns is None else num_columns
        )

    @property
    def visible_blocks(self):
        """The kernel input upstream derives when it builds attention metadata.

        Recomputed on access so tests can mutate the metadata it comes from.
        """
        req = self.token_to_req.to(torch.int64).clamp(min=0)
        seq = self.sequence_lengths.to(torch.int64)[req]
        return (
            torch.minimum(
                (self.query_positions.to(torch.int64) + 1) // self.compress_ratio,
                seq // self.compress_ratio,
            )
            .clamp(min=0)
            .to(torch.int32)
        )


def ref_qsa_mqa_paged(data, score_scale=None):
    """Per-row PyTorch reference in fp32."""
    rows, _, head_dim = data.q.shape
    divisor = math.sqrt(head_dim) if score_scale is None else score_scale
    columns = data.num_columns
    num_reqs = data.page_table.shape[0]

    logits = torch.full((rows, columns), float("-inf"), dtype=torch.float32)

    flat_k = data.k_cache.reshape(-1, head_dim).float().cpu()
    num_pages = data.k_cache.shape[0]
    table = data.page_table.long().cpu()
    q = data.q.float().cpu()
    token_to_req = data.token_to_req.cpu()
    visible_blocks = data.visible_blocks.cpu()

    for row in range(rows):
        req = int(token_to_req[row])
        valid_req = 0 <= req < num_reqs
        n = min(max(int(visible_blocks[row]), 0), columns)
        if not valid_req or n == 0:
            continue
        cols = torch.arange(n)
        logical = cols // data.page_size
        in_table = logical < table.shape[1]
        page = table[req, logical.clamp(max=table.shape[1] - 1)]
        page_ok = in_table & (page >= 0) & (page < num_pages)
        physical = page.clamp(0, num_pages - 1) * data.page_size + (
            cols % data.page_size
        )
        scores = flat_k[physical] @ q[row].T
        row_logits = torch.relu(scores).sum(dim=-1) / divisor
        # Unaddressable columns (page table too narrow, or an invalid page
        # entry) score -inf like masked ones.
        row_logits[~page_ok] = float("-inf")
        logits[row, :n] = row_logits
    return logits


def run_mqa_or_skip(data, score_scale=None):
    try:
        return deepklox.qsa_mqa_paged(
            data.q,
            data.k_cache,
            data.page_table,
            data.token_to_req,
            data.visible_blocks,
            data.arg_num_columns,
            score_scale,
        )
    except RuntimeError as exc:
        if _missing_kernel(exc):
            pytest.skip(str(exc))
        raise


def assert_mqa_matches(logits, data, score_scale=None):
    torch.testing.assert_close(
        logits.float().cpu(),
        ref_qsa_mqa_paged(data, score_scale),
        rtol=2e-2,
        atol=2e-2,
    )


@requires_mqa
@pytest.mark.parametrize("num_heads,head_dim", [(2, 128), (8, 128), (4, 64), (4, 256)])
def test_mqa_rejects_unbuilt_shapes(device, num_heads, head_dim):
    """Only Qwen3.8-Flash-Next's indexer shape (4 heads x 128) is built."""
    data = QsaMqaInputs(
        num_reqs=1,
        compressed_len=64,
        num_heads=num_heads,
        head_dim=head_dim,
        device=device,
    )
    with pytest.raises(RuntimeError, match="built for num_heads=4"):
        run_mqa_or_skip(data)


@requires_mqa
@pytest.mark.parametrize("query_len", [1, 8])
def test_mqa_query_len(device, query_len):
    data = QsaMqaInputs(
        num_reqs=3,
        compressed_len=320,
        query_len=query_len,
        device=device,
    )
    assert_mqa_matches(run_mqa_or_skip(data), data)


# 128 is one whole work-group tile, 200/300 leave a partial tail, and 64 is
# narrower than a single tile.
@requires_mqa
@pytest.mark.parametrize("num_columns", [None, 64, 128, 200, 300])
def test_mqa_column_widths(device, num_columns):
    data = QsaMqaInputs(
        num_reqs=2,
        compressed_len=256,
        num_columns=num_columns,
        device=device,
    )
    assert_mqa_matches(run_mqa_or_skip(data), data)


@requires_mqa
@pytest.mark.parametrize("page_size", [16, 48, 64, 96])
def test_mqa_page_sizes(device, page_size):
    """48 and 96 take the integer-division path instead of shift/mask."""
    data = QsaMqaInputs(
        num_reqs=3,
        compressed_len=288,
        page_size=page_size,
        device=device,
    )
    assert_mqa_matches(run_mqa_or_skip(data), data)


@requires_mqa
def test_mqa_rejects_non_int32_visible(device):
    data = QsaMqaInputs(num_reqs=3, compressed_len=256, device=device)
    with pytest.raises(RuntimeError, match="visible blocks must be int32"):
        deepklox.qsa_mqa_paged(
            data.q,
            data.k_cache,
            data.page_table,
            data.token_to_req,
            data.visible_blocks.long(),
        )


@requires_mqa
def test_mqa_partially_visible_rows(device):
    """Columns past a row's visible compressed length must be -inf."""
    data = QsaMqaInputs(
        num_reqs=4,
        compressed_len=256,
        device=device,
        short_rows=(1, 2),
        short_blocks=5,
    )
    logits = run_mqa_or_skip(data)
    assert data.visible_blocks[1].item() == 5
    assert torch.isinf(logits[1, 5:]).all() and (logits[1, 5:] < 0).all()
    assert torch.isfinite(logits[1, :5]).all()
    assert_mqa_matches(logits, data)


@requires_mqa
def test_mqa_invalid_requests(device):
    """token_to_req == -1 scores nothing, even with visible blocks reported."""
    data = QsaMqaInputs(
        num_reqs=4,
        compressed_len=192,
        device=device,
        invalid_rows=(2,),
    )
    logits = run_mqa_or_skip(data)
    assert data.visible_blocks[2].item() > 0
    assert torch.isinf(logits[2]).all() and (logits[2] < 0).all()
    assert_mqa_matches(logits, data)


@requires_mqa
def test_mqa_visible_beyond_num_columns_is_clamped(device):
    """A visible length wider than the score width scores every column."""
    data = QsaMqaInputs(
        num_reqs=2,
        compressed_len=256,
        num_columns=100,
        device=device,
    )
    logits = run_mqa_or_skip(data)
    assert logits.shape == (data.rows, 100)
    assert (data.visible_blocks == 256).all()
    assert torch.isfinite(logits.float()).all()
    assert_mqa_matches(logits, data)


@requires_mqa
def test_mqa_custom_score_scale(device):
    data = QsaMqaInputs(
        num_reqs=2,
        compressed_len=256,
        device=device,
    )
    assert_mqa_matches(run_mqa_or_skip(data, score_scale=0.5), data, score_scale=0.5)


@requires_mqa
def test_mqa_empty_inputs(device):
    data = QsaMqaInputs(num_reqs=2, compressed_len=128, device=device)

    logits = deepklox.qsa_mqa_paged(
        data.q[:0],
        data.k_cache,
        data.page_table,
        data.token_to_req[:0],
        data.visible_blocks[:0],
    )
    assert logits.shape[0] == 0

    logits = deepklox.qsa_mqa_paged(
        data.q,
        data.k_cache,
        data.page_table,
        data.token_to_req,
        data.visible_blocks,
        0,
    )
    assert logits.shape == (data.rows, 0)


@requires_mqa
def test_mqa_rejects_bad_shapes(device):
    data = QsaMqaInputs(num_reqs=2, compressed_len=128, device=device)
    args = (
        data.k_cache,
        data.page_table,
        data.token_to_req,
        data.visible_blocks,
    )
    with pytest.raises(RuntimeError):
        deepklox.qsa_mqa_paged(data.q.float(), *args)
    with pytest.raises(RuntimeError):
        deepklox.qsa_mqa_paged(data.q[:, 0], *args)
    with pytest.raises(RuntimeError):
        deepklox.qsa_mqa_paged(
            data.q,
            data.k_cache,
            data.page_table.long(),
            data.token_to_req,
            data.visible_blocks,
        )
    with pytest.raises(RuntimeError):
        # Visible blocks must have one entry per query row.
        deepklox.qsa_mqa_paged(
            data.q,
            data.k_cache,
            data.page_table,
            data.token_to_req,
            data.visible_blocks[:1],
        )
    with pytest.raises(RuntimeError):
        # Visible blocks must be contiguous.
        deepklox.qsa_mqa_paged(
            data.q,
            data.k_cache,
            data.page_table,
            data.token_to_req,
            data.visible_blocks.repeat_interleave(2)[::2],
        )


# ---------------------------------------------------------------------------
# qsa_mqa_paged: production shape and the Xe3P DPAS kernel's edge cases
# ---------------------------------------------------------------------------
# The Xe3P kernel (csrc/qsa/xe_3/qsa_mqa_paged_kernel.hpp) picks its K cache
# policy from the K footprint: above ~24 MB it streams K past the L2 in
# 256-GRF mode, below it keeps K L2-cached in 128-GRF mode.  Every test above
# is small, so this block adds the streaming regime (the decode production
# shape: 40 rows x 20 pages x 416), tiles that end mid-row, visibility edges
# inside a 16-column group, invalid page entries, shared page tables, large
# row counts and the unaligned operands copied into aligned DPAS storage.

PROD_PAGE_SIZE = 416
PROD_PAGES_PER_REQ = 20  # 8320 columns = 32.5 tiles of 256


def _prod_inputs(device, num_reqs, **kw):
    return QsaMqaInputs(
        num_reqs=num_reqs,
        compressed_len=PROD_PAGES_PER_REQ * PROD_PAGE_SIZE,
        page_size=PROD_PAGE_SIZE,
        device=device,
        **kw,
    )


@requires_mqa
def test_mqa_production_shape_streaming(device):
    """40 x 8320 with private pages: 85 MB of K, the L2-bypass policy."""
    data = _prod_inputs(device, 40, short_rows=(3, 17), short_blocks=8000)
    logits = run_mqa_or_skip(data)
    assert data.visible_blocks[3].item() == 8000
    assert torch.isinf(logits[3, 8000:]).all()
    assert_mqa_matches(logits, data)


@requires_mqa
def test_mqa_production_shape_cached(device):
    """Few rows: K footprint below the L2, cached policy, same shape."""
    data = _prod_inputs(device, 4)
    assert_mqa_matches(run_mqa_or_skip(data), data)


@requires_mqa
def test_mqa_shared_prefix_page_table(device):
    """Requests sharing physical pages (prefix cache hit) score identically."""
    data = _prod_inputs(device, 8)
    # Pairs of requests reuse one page row (the cache keeps its extra pages)
    # and ask the same query, so their rows must come out identical.
    data.page_table = data.page_table[::2].repeat_interleave(2, dim=0)
    data.q[1::2] = data.q[0::2]
    logits = run_mqa_or_skip(data)
    torch.testing.assert_close(logits[0::2], logits[1::2])
    assert_mqa_matches(logits, data)


@requires_mqa
@pytest.mark.parametrize(
    "visible_blocks", [0, 1, 15, 16, 17, 63, 64, 65, 250, 255, 256, 257]
)
def test_mqa_visibility_edges(device, visible_blocks):
    """visible ending at every edge: group (16), page (64) and tile (256)."""
    data = QsaMqaInputs(
        num_reqs=3,
        compressed_len=320,
        device=device,
        short_rows=(1,),
        short_blocks=visible_blocks,
    )
    logits = run_mqa_or_skip(data)
    assert data.visible_blocks[1].item() == visible_blocks
    assert torch.isfinite(logits[1, :visible_blocks]).all()
    assert torch.isinf(logits[1, visible_blocks:]).all()
    assert_mqa_matches(logits, data)


@requires_mqa
def test_mqa_zero_sequence_length(device):
    """sequence_lengths == 0 masks the whole row even with a far position."""
    data = QsaMqaInputs(num_reqs=3, compressed_len=256, device=device)
    data.sequence_lengths[1] = 0
    logits = run_mqa_or_skip(data)
    assert data.visible_blocks[1].item() == 0
    assert torch.isinf(logits[1]).all()
    assert_mqa_matches(logits, data)


@requires_mqa
@pytest.mark.parametrize("bad_page", [-1, 10**6])
def test_mqa_invalid_page_entries(device, bad_page):
    """Negative / out-of-range page ids inside the visible range give -inf
    for exactly those columns and leave their neighbours intact."""
    data = QsaMqaInputs(num_reqs=3, compressed_len=320, device=device)
    data.page_table[1, 2] = bad_page  # columns 128..191 of request 1
    logits = run_mqa_or_skip(data)
    assert torch.isinf(logits[1, 128:192]).all()
    assert torch.isfinite(logits[1, :128]).all()
    assert torch.isfinite(logits[1, 192:]).all()
    assert_mqa_matches(logits, data)


@requires_mqa
def test_mqa_many_rows(device):
    """rows > 128 (the old Xe3P row-count dispatch boundary) and > 256."""
    data = QsaMqaInputs(num_reqs=37, compressed_len=128, query_len=8, device=device)
    assert data.rows == 296
    assert_mqa_matches(run_mqa_or_skip(data), data)


@requires_mqa
def test_mqa_production_page_size_mixed_rows(device):
    """page 416 with int64 metadata, an invalid row and a short row together."""
    data = _prod_inputs(
        device,
        6,
        index_dtype=torch.int64,
        invalid_rows=(4,),
        short_rows=(2,),
        short_blocks=417,
    )
    logits = run_mqa_or_skip(data)
    assert data.visible_blocks[2].item() == 417
    assert torch.isinf(logits[4]).all()
    assert_mqa_matches(logits, data)


@requires_mqa
def test_mqa_unaligned_q_head_stride_falls_back(device):
    """Q head rows that are not 16 B aligned are copied before DPAS loads."""
    data = QsaMqaInputs(num_reqs=3, compressed_len=256, device=device)
    padded = torch.randn(
        data.rows, INDEXER_N_HEADS, INDEXER_HEAD_DIM + 4, device=device, dtype=DTYPE
    )
    data.q = padded[:, :, :INDEXER_HEAD_DIM]
    assert data.q.stride(1) == INDEXER_HEAD_DIM + 4 and data.q.stride(2) == 1
    assert_mqa_matches(run_mqa_or_skip(data), data)


@requires_mqa
def test_mqa_strided_q_rows(device):
    """Q rows interleaved with other data (non-contiguous row stride)."""
    data = QsaMqaInputs(num_reqs=4, compressed_len=256, device=device)
    wide = torch.randn(
        data.rows, 2, INDEXER_N_HEADS, INDEXER_HEAD_DIM, device=device, dtype=DTYPE
    )
    data.q = wide[:, 1]
    assert not data.q.is_contiguous()
    assert_mqa_matches(run_mqa_or_skip(data), data)


@requires_mqa
def test_mqa_misaligned_k_cache_falls_back(device):
    """A K cache whose base is only 2 B aligned cannot use dword gathers."""
    data = QsaMqaInputs(num_reqs=3, compressed_len=256, device=device)
    n = data.k_cache.numel()
    storage = torch.randn(n + 8, device=device, dtype=DTYPE)
    data.k_cache = storage[1 : 1 + n].view_as(data.k_cache)
    assert data.k_cache.data_ptr() % 4 == 2
    assert_mqa_matches(run_mqa_or_skip(data), data)


@requires_mqa
def test_mqa_padded_k_position_stride(device):
    """K rows padded to 144 elements: pitch != head_dim, still contiguous dims."""
    data = QsaMqaInputs(num_reqs=3, compressed_len=256, device=device)
    pages = data.k_cache.shape[0]
    padded = torch.randn(pages, data.page_size, 1, 144, device=device, dtype=DTYPE)
    data.k_cache = padded[..., :INDEXER_HEAD_DIM]
    assert data.k_cache.stride(1) == 144
    assert_mqa_matches(run_mqa_or_skip(data), data)


@requires_mqa
@pytest.mark.parametrize("query_len", [1, 8])
@pytest.mark.parametrize("layout", ["q-offset", "k-stride", "both"])
def test_mqa_alignment_copy(device, query_len, layout):
    """Realign offset Q and odd-stride K in decode and progressive prefill."""
    data = QsaMqaInputs(
        num_reqs=3, compressed_len=256, query_len=query_len, device=device
    )
    if layout in ("q-offset", "both"):
        storage = torch.empty(data.q.numel() + 1, device=device, dtype=data.q.dtype)
        q = storage[1:].view_as(data.q)
        q.copy_(data.q)
        data.q = q
        assert data.q.is_contiguous() and data.q.data_ptr() % 16 == 2
    if layout in ("k-stride", "both"):
        shape = list(data.k_cache.shape)
        shape[-1] += 1
        storage = torch.empty(shape, device=device, dtype=data.k_cache.dtype)
        k = storage[..., :-1]
        k.copy_(data.k_cache)
        data.k_cache = k
        assert data.k_cache.stride(1) % 2 == 1
    assert_mqa_matches(run_mqa_or_skip(data), data)
