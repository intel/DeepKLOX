# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for the kpool (key-pooling) sparse-indexer kernels.

These kernels back the GLM-5.3-Flash indexer, whose cache stores POOLS (one
entry per ``pool_size`` consecutive tokens) instead of individual tokens.

The references here are written in plain torch and are deliberately
independent of the Triton originals, so the suite has no Triton dependency and
still pins the numerics. Index-only kernels are required to match exactly;
quantizing kernels are checked on the scale (exact -- it is a power of two) and
on the dequantized values (tight tolerance, since the pool softmax is the one
step whose transcendental is not bit-defined).
"""

import pytest
import torch

from deepklox import (
    kpool_compress_and_write_cache,
    kpool_compress_prefill_and_write_cache,
    kpool_decode_update_and_write_cache,
    kpool_expand_pools_and_append_tail,
    kpool_fwht_quant_fp8,
    kpool_seed_tail_cache,
)

HEAD_DIM = 128
BLOCK_SIZE = 64
NUM_BLOCKS = 64

pytestmark = pytest.mark.skipif(
    not torch.xpu.is_available(), reason="requires an Intel GPU"
)


def _dev():
    return torch.device("xpu")


def _bf16(shape, gen, scale=1.0):
    return (
        torch.randn(shape, dtype=torch.float32, device=_dev(), generator=gen) * scale
    ).to(torch.bfloat16)


def _hadamard128(x: torch.Tensor) -> torch.Tensor:
    """Reference FWHT-128 ladder in fp32, matching the kernel's stage order."""
    n = x.shape[0]
    v = x.clone()
    stride = 1
    while stride < HEAD_DIM:
        v = v.view(n, HEAD_DIM // (2 * stride), 2, stride)
        a = v[:, :, 0, :].clone()
        b = v[:, :, 1, :].clone()
        v[:, :, 0, :] = a + b
        v[:, :, 1, :] = a - b
        v = v.reshape(n, HEAD_DIM)
        stride *= 2
    return v * (1.0 / 128.0**0.5)


def _quantize(v: torch.Tensor):
    """Per-row absmax quantization with a power-of-two (ue8m0) scale."""
    absmax = v.abs().max(dim=1).values.clamp(min=1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(absmax / 448.0)))
    q = (v / scale.unsqueeze(1)).clamp(-448.0, 448.0)
    return q.to(torch.float8_e4m3fn), scale


def _cache_view(kv_cache):
    """Split the paged uint8 indexer cache into its fp8 values and fp32 scales."""
    n_blocks, block_size, _ = kv_cache.shape
    flat = kv_cache.view(n_blocks, -1)
    values = flat[:, : block_size * HEAD_DIM].view(torch.float8_e4m3fn)
    scales = flat[:, block_size * HEAD_DIM :].view(torch.float32)
    return values.view(n_blocks, block_size, HEAD_DIM), scales


def _read_pool(kv_cache, loc):
    values, scales = _cache_view(kv_cache)
    page = loc // kv_cache.shape[1]
    off = loc % kv_cache.shape[1]
    return values[page, off], scales[page, off]


# fwht128 + fp8 quant


@pytest.mark.parametrize("rows", [1, 16, 64, 2048])
def test_fwht_quant_fp8_matches_torch_reference(rows):
    """The fused rotate+quantize must agree with an unfused torch pipeline."""
    gen = torch.Generator(device=_dev()).manual_seed(0)
    q = _bf16((rows, HEAD_DIM), gen)

    q_fp8, q_scale = kpool_fwht_quant_fp8(q)
    assert q_fp8.shape == (rows, HEAD_DIM)
    assert q_fp8.dtype == torch.float8_e4m3fn
    assert q_scale.shape == (rows, 1)

    rotated = _hadamard128(q.to(torch.float32)).to(torch.bfloat16).to(torch.float32)
    want_q, want_s = _quantize(rotated)

    # The scale is a power of two derived from an exact absmax: require equality.
    torch.testing.assert_close(q_scale.flatten(), want_s, rtol=0, atol=0)
    torch.testing.assert_close(
        q_fp8.to(torch.float32), want_q.to(torch.float32), rtol=0, atol=0
    )


def test_fwht_quant_fp8_empty_input():
    """Zero rows must not launch or fault, and must keep the output shapes."""
    q = torch.empty((0, HEAD_DIM), dtype=torch.bfloat16, device=_dev())
    q_fp8, q_scale = kpool_fwht_quant_fp8(q)
    assert q_fp8.shape == (0, HEAD_DIM)
    assert q_scale.shape == (0, 1)


# pool compression + cache write


def _compress_reference(slot_k, slot_score, ape):
    k = slot_k.to(torch.float32)
    s = slot_score.to(torch.float32) + ape.unsqueeze(0)
    # Softmax runs across pool SLOTS, independently per head dimension.
    w = torch.softmax(s, dim=1)
    x = (k * w).sum(dim=1).to(torch.bfloat16).to(torch.float32)
    x = _hadamard128(x).to(torch.bfloat16).to(torch.float32)
    return _quantize(x)


@pytest.mark.parametrize("pool_size", [4, 16])
@pytest.mark.parametrize("n_pools", [1, 37, 256])
def test_compress_and_write_cache(pool_size, n_pools):
    """Pooled, rotated, quantized vectors must land at the right cache slots."""
    gen = torch.Generator(device=_dev()).manual_seed(1)
    kv_cache = torch.zeros(
        (NUM_BLOCKS, BLOCK_SIZE, HEAD_DIM + 4), dtype=torch.uint8, device=_dev()
    )
    slot_k = _bf16((n_pools, pool_size, HEAD_DIM), gen)
    slot_score = _bf16((n_pools, pool_size, HEAD_DIM), gen)
    ape = torch.randn(
        (pool_size, HEAD_DIM), dtype=torch.float32, device=_dev(), generator=gen
    )
    loc = torch.randperm(
        NUM_BLOCKS * BLOCK_SIZE, device=_dev(), generator=gen, dtype=torch.int64
    )[:n_pools].contiguous()

    kpool_compress_and_write_cache(kv_cache, slot_k, slot_score, ape, loc, pool_size)

    want_q, want_s = _compress_reference(slot_k, slot_score, ape)
    got_q, got_s = _read_pool(kv_cache, loc)

    torch.testing.assert_close(got_s, want_s, rtol=0, atol=0)
    # One FP8 code of slack absorbs the softmax's transcendental, which is the
    # only step of the pipeline that is not exactly specified.
    delta = (
        got_q.view(torch.uint8).to(torch.int16)
        - want_q.view(torch.uint8).to(torch.int16)
    ).abs()
    assert int(delta.max()) <= 1, f"max FP8 code delta {int(delta.max())}"


@pytest.mark.parametrize("pool_size", [4])
def test_compress_write_mask_skips_masked_pools(pool_size):
    """A masked-off pool must leave its cache slot untouched."""
    gen = torch.Generator(device=_dev()).manual_seed(2)
    n_pools = 64
    kv_cache = torch.full(
        (NUM_BLOCKS, BLOCK_SIZE, HEAD_DIM + 4), 7, dtype=torch.uint8, device=_dev()
    )
    slot_k = _bf16((n_pools, pool_size, HEAD_DIM), gen)
    slot_score = _bf16((n_pools, pool_size, HEAD_DIM), gen)
    ape = torch.randn(
        (pool_size, HEAD_DIM), dtype=torch.float32, device=_dev(), generator=gen
    )
    loc = torch.randperm(
        NUM_BLOCKS * BLOCK_SIZE, device=_dev(), generator=gen, dtype=torch.int64
    )[:n_pools].contiguous()
    mask = torch.zeros(n_pools, dtype=torch.bool, device=_dev())
    mask[::2] = True

    kpool_compress_and_write_cache(
        kv_cache, slot_k, slot_score, ape, loc, pool_size, write_mask=mask
    )

    values, _ = _cache_view(kv_cache)
    page = loc // BLOCK_SIZE
    off = loc % BLOCK_SIZE
    written = values[page, off].view(torch.uint8)
    untouched = written[~mask]
    assert torch.all(untouched == 7), "masked-off pools were written"
    assert not torch.all(written[mask] == 7), "unmasked pools were not written"


def test_compress_return_compressed_matches_cache():
    """`return_compressed` must hand back exactly what was cached."""
    gen = torch.Generator(device=_dev()).manual_seed(3)
    pool_size, n_pools = 4, 64
    kv_cache = torch.zeros(
        (NUM_BLOCKS, BLOCK_SIZE, HEAD_DIM + 4), dtype=torch.uint8, device=_dev()
    )
    slot_k = _bf16((n_pools, pool_size, HEAD_DIM), gen)
    slot_score = _bf16((n_pools, pool_size, HEAD_DIM), gen)
    ape = torch.randn(
        (pool_size, HEAD_DIM), dtype=torch.float32, device=_dev(), generator=gen
    )
    loc = torch.randperm(
        NUM_BLOCKS * BLOCK_SIZE, device=_dev(), generator=gen, dtype=torch.int64
    )[:n_pools].contiguous()

    out = kpool_compress_and_write_cache(
        kv_cache,
        slot_k,
        slot_score,
        ape,
        loc,
        pool_size,
        return_compressed=True,
    )
    assert out is not None
    got_k, got_s = out
    cache_k, cache_s = _read_pool(kv_cache, loc)
    torch.testing.assert_close(
        got_k.to(torch.float32), cache_k.to(torch.float32), rtol=0, atol=0
    )
    torch.testing.assert_close(got_s, cache_s, rtol=0, atol=0)


def test_compress_write_cache_false_leaves_cache_untouched():
    """With `write_cache=False` only the returned tensors are produced."""
    gen = torch.Generator(device=_dev()).manual_seed(4)
    pool_size, n_pools = 4, 32
    kv_cache = torch.zeros(
        (NUM_BLOCKS, BLOCK_SIZE, HEAD_DIM + 4), dtype=torch.uint8, device=_dev()
    )
    slot_k = _bf16((n_pools, pool_size, HEAD_DIM), gen)
    slot_score = _bf16((n_pools, pool_size, HEAD_DIM), gen)
    ape = torch.randn(
        (pool_size, HEAD_DIM), dtype=torch.float32, device=_dev(), generator=gen
    )
    loc = torch.arange(n_pools, device=_dev(), dtype=torch.int64)

    out = kpool_compress_and_write_cache(
        kv_cache,
        slot_k,
        slot_score,
        ape,
        loc,
        pool_size,
        return_compressed=True,
        write_cache=False,
    )
    assert out is not None
    assert torch.all(kv_cache == 0)


# prefill window compression (flat inputs, pools built in-kernel)


def _prefill_batch(n, pool_size, gen, slot_dtype=torch.int64, row_pad=0):
    """A flat prefill batch whose slot_mapping marks every pool-completing token.

    The first token is placed mid-pool, so the leading tokens complete a pool
    that started before the batch and carry a valid slot the kernel must drop.
    ``row_pad`` > 0 makes key/gate strided views of wider rows.
    """
    width = HEAD_DIM + row_pad
    key = _bf16((n, width), gen)[:, :HEAD_DIM]
    gate = _bf16((n, width), gen)[:, :HEAD_DIM]
    ape = torch.randn(
        (pool_size, HEAD_DIM), dtype=torch.float32, device=_dev(), generator=gen
    )
    start = pool_size // 2
    completes = (torch.arange(n, device=_dev()) + start) % pool_size == pool_size - 1
    slots = torch.randperm(
        NUM_BLOCKS * BLOCK_SIZE, device=_dev(), generator=gen, dtype=torch.int64
    )[:n]
    slot_mapping = torch.where(completes, slots, -1).to(slot_dtype)
    return key, gate, ape, slot_mapping


def _prefill_via_pooled(kv_cache, key, gate, ape, slot_mapping, pool_size):
    """The host-side gather the window entry point replaces, run as-is."""
    n = key.shape[0]
    pos = torch.arange(n, device=_dev())
    write_mask = (slot_mapping >= 0) & (pos >= pool_size - 1)
    offs = torch.arange(pool_size, device=_dev())
    idx = (pos - (pool_size - 1)).clamp_min(0)[:, None] + offs[None, :]
    kpool_compress_and_write_cache(
        kv_cache,
        key[idx],
        gate[idx],
        ape,
        slot_mapping.to(torch.int64),
        pool_size,
        write_mask=write_mask,
    )


@pytest.mark.parametrize("slot_dtype", [torch.int64, torch.int32])
@pytest.mark.parametrize("row_pad", [0, 64])
@pytest.mark.parametrize("pool_size", [4, 16])
@pytest.mark.parametrize("n", [3, 17, 512, 2051])
def test_compress_prefill_matches_host_gather(n, pool_size, row_pad, slot_dtype):
    """In-kernel windowing must reproduce the host gather + mask bit-for-bit.

    Both paths run the same pooling body, so the cache must match exactly --
    including slots dropped for pools that start before the batch, strided
    rows, int32 slot mappings and batches shorter than one pool.
    """
    gen = torch.Generator(device=_dev()).manual_seed(10)
    key, gate, ape, slot_mapping = _prefill_batch(
        n, pool_size, gen, slot_dtype, row_pad
    )
    want = torch.full(
        (NUM_BLOCKS, BLOCK_SIZE, HEAD_DIM + 4), 7, dtype=torch.uint8, device=_dev()
    )
    got = want.clone()

    if n >= pool_size:
        _prefill_via_pooled(want, key, gate, ape, slot_mapping, pool_size)
    kpool_compress_prefill_and_write_cache(got, key, gate, ape, slot_mapping, pool_size)

    assert torch.equal(got, want)


def test_compress_prefill_drops_pools_starting_before_batch():
    """A valid slot on a token whose pool began before the batch is not written.

    The window would reach before token 0; the caller relies on the kernel to
    skip it rather than read out of bounds or write a partial pool.
    """
    gen = torch.Generator(device=_dev()).manual_seed(11)
    pool_size, n = 4, 64
    key, gate, ape, slot_mapping = _prefill_batch(n, pool_size, gen)
    early = slot_mapping[: pool_size - 1]
    assert (early >= 0).any(), "fixture must put a completion in the first pool"
    kv_cache = torch.full(
        (NUM_BLOCKS, BLOCK_SIZE, HEAD_DIM + 4), 7, dtype=torch.uint8, device=_dev()
    )

    kpool_compress_prefill_and_write_cache(
        kv_cache, key, gate, ape, slot_mapping, pool_size
    )

    got_q, _ = _read_pool(kv_cache, early[early >= 0])
    assert torch.all(got_q.view(torch.uint8) == 7)
    later = slot_mapping[pool_size - 1 :]
    got_q, _ = _read_pool(kv_cache, later[later >= 0])
    assert not torch.all(got_q.view(torch.uint8) == 7)


def test_compress_empty_pool_set():
    """Zero pools must be a no-op that still returns correctly shaped tensors."""
    pool_size = 4
    kv_cache = torch.zeros(
        (NUM_BLOCKS, BLOCK_SIZE, HEAD_DIM + 4), dtype=torch.uint8, device=_dev()
    )
    out = kpool_compress_and_write_cache(
        kv_cache,
        torch.empty((0, pool_size, HEAD_DIM), dtype=torch.bfloat16, device=_dev()),
        torch.empty((0, pool_size, HEAD_DIM), dtype=torch.bfloat16, device=_dev()),
        torch.zeros((pool_size, HEAD_DIM), dtype=torch.float32, device=_dev()),
        torch.empty((0,), dtype=torch.int64, device=_dev()),
        pool_size,
        return_compressed=True,
    )
    assert out is not None
    assert out[0].shape[0] == 0
    assert torch.all(kv_cache == 0)


# prefill tail seeding


@pytest.mark.parametrize("pool_size", [4, 16])
def test_seed_tail_cache_writes_only_trailing_pool(pool_size):
    """Only each request's last `pool_size` tokens may reach the tail ring."""
    gen = torch.Generator(device=_dev()).manual_seed(5)
    num_requests = 8
    per_req = 4 * pool_size
    n_tokens = num_requests * per_req

    tok = torch.arange(n_tokens, device=_dev())
    req = tok // per_req
    tslot = (req * pool_size + (tok - req * per_req) % pool_size).to(torch.int32)

    tail = torch.zeros(
        (NUM_BLOCKS, 2, pool_size, HEAD_DIM), dtype=torch.bfloat16, device=_dev()
    )
    key = _bf16((n_tokens, HEAD_DIM), gen)
    score = _bf16((n_tokens, HEAD_DIM), gen)

    kpool_seed_tail_cache(tail, key, score, tslot, pool_size)

    for r in range(num_requests):
        for j in range(pool_size):
            tok_idx = r * per_req + (per_req - pool_size) + j
            phase = int(tslot[tok_idx]) % pool_size
            torch.testing.assert_close(tail[r, 0, phase], key[tok_idx], rtol=0, atol=0)
            torch.testing.assert_close(
                tail[r, 1, phase], score[tok_idx], rtol=0, atol=0
            )

    # Blocks belonging to no request must stay untouched.
    assert torch.all(tail[num_requests:] == 0)


def test_seed_tail_cache_ignores_negative_slots():
    """A negative tail slot marks padding and must be skipped entirely."""
    pool_size = 4
    n_tokens = 32
    tail = torch.zeros(
        (NUM_BLOCKS, 2, pool_size, HEAD_DIM), dtype=torch.bfloat16, device=_dev()
    )
    gen = torch.Generator(device=_dev()).manual_seed(6)
    key = _bf16((n_tokens, HEAD_DIM), gen)
    score = _bf16((n_tokens, HEAD_DIM), gen)
    tslot = torch.full((n_tokens,), -1, dtype=torch.int32, device=_dev())

    kpool_seed_tail_cache(tail, key, score, tslot, pool_size)
    assert torch.all(tail == 0)


# batched decode update


@pytest.mark.parametrize("pool_size", [4, 16])
@pytest.mark.parametrize("next_n", [1, 4])
def test_decode_update_stashes_every_token(pool_size, next_n):
    """Every valid token must reach the ring, not just pool-completing ones.

    Gating the stash on the pool-granular `slot_mapping` instead of the
    token-granular tail slot would silently drop intra-pool tokens, so a pool
    built during decode would compress stale prefill-seeded entries.
    """
    gen = torch.Generator(device=_dev()).manual_seed(7)
    num_requests = 4
    kv_cache = torch.zeros(
        (NUM_BLOCKS, BLOCK_SIZE, HEAD_DIM + 4), dtype=torch.uint8, device=_dev()
    )
    tail = torch.zeros(
        (NUM_BLOCKS, 2, pool_size, HEAD_DIM), dtype=torch.bfloat16, device=_dev()
    )
    key = _bf16((num_requests, next_n, HEAD_DIM), gen)
    score = _bf16((num_requests, next_n, HEAD_DIM), gen)
    ape = torch.randn(
        (pool_size, HEAD_DIM), dtype=torch.float32, device=_dev(), generator=gen
    )

    # Start every request mid-pool so no completion fires; this isolates the
    # stash behaviour from the compression path.
    base = torch.zeros((num_requests, 1), dtype=torch.int32, device=_dev())
    positions = base + torch.arange(next_n, device=_dev(), dtype=torch.int32).unsqueeze(
        0
    )
    blocks = torch.arange(num_requests, device=_dev(), dtype=torch.int32).unsqueeze(1)
    tail_slot = blocks * pool_size + (positions % pool_size)
    slot_mapping = torch.full(
        (num_requests, next_n), -1, dtype=torch.int32, device=_dev()
    )

    kpool_decode_update_and_write_cache(
        kv_cache,
        tail,
        tail_slot,
        key,
        score,
        ape,
        slot_mapping,
        positions,
        pool_size,
    )

    for r in range(num_requests):
        for t in range(next_n):
            phase = int(positions[r, t]) % pool_size
            torch.testing.assert_close(tail[r, 0, phase], key[r, t], rtol=0, atol=0)
            torch.testing.assert_close(tail[r, 1, phase], score[r, t], rtol=0, atol=0)
    # No pool completed, so nothing may have been written to the value cache.
    assert torch.all(kv_cache == 0)


@pytest.mark.parametrize("pool_size", [4, 16])
def test_decode_update_completion_uses_ring_and_current_token(pool_size):
    """A completing token must pool the ring's history plus its own K."""
    gen = torch.Generator(device=_dev()).manual_seed(8)
    kv_cache = torch.zeros(
        (NUM_BLOCKS, BLOCK_SIZE, HEAD_DIM + 4), dtype=torch.uint8, device=_dev()
    )
    tail = torch.zeros(
        (NUM_BLOCKS, 2, pool_size, HEAD_DIM), dtype=torch.bfloat16, device=_dev()
    )
    ape = torch.randn(
        (pool_size, HEAD_DIM), dtype=torch.float32, device=_dev(), generator=gen
    )

    # Seed the ring with the pool's first pool_size-1 tokens, then feed the
    # last one as a single decode token so it completes the pool.
    ring_k = _bf16((pool_size, HEAD_DIM), gen)
    ring_s = _bf16((pool_size, HEAD_DIM), gen)
    tail[0, 0, : pool_size - 1] = ring_k[: pool_size - 1]
    tail[0, 1, : pool_size - 1] = ring_s[: pool_size - 1]

    key = ring_k[pool_size - 1].view(1, 1, HEAD_DIM).contiguous()
    score = ring_s[pool_size - 1].view(1, 1, HEAD_DIM).contiguous()
    positions = torch.tensor([[pool_size - 1]], dtype=torch.int32, device=_dev())
    tail_slot = torch.tensor([[pool_size - 1]], dtype=torch.int32, device=_dev())
    loc = 5
    slot_mapping = torch.tensor([[loc]], dtype=torch.int32, device=_dev())

    kpool_decode_update_and_write_cache(
        kv_cache,
        tail,
        tail_slot,
        key,
        score,
        ape,
        slot_mapping,
        positions,
        pool_size,
    )

    want_q, want_s = _compress_reference(
        ring_k.view(1, pool_size, HEAD_DIM),
        ring_s.view(1, pool_size, HEAD_DIM),
        ape,
    )
    got_q, got_s = _read_pool(kv_cache, torch.tensor([loc], device=_dev()))

    torch.testing.assert_close(got_s, want_s, rtol=0, atol=0)
    delta = (
        got_q.view(torch.uint8).to(torch.int16)
        - want_q.view(torch.uint8).to(torch.int16)
    ).abs()
    assert int(delta.max()) <= 1, f"max FP8 code delta {int(delta.max())}"


def test_decode_update_respects_padded_rows():
    """Padded (-1) entries in a ragged batch must be skipped, not written."""
    pool_size, num_requests, next_n = 4, 3, 4
    gen = torch.Generator(device=_dev()).manual_seed(9)
    kv_cache = torch.zeros(
        (NUM_BLOCKS, BLOCK_SIZE, HEAD_DIM + 4), dtype=torch.uint8, device=_dev()
    )
    tail = torch.zeros(
        (NUM_BLOCKS, 2, pool_size, HEAD_DIM), dtype=torch.bfloat16, device=_dev()
    )
    key = _bf16((num_requests, next_n, HEAD_DIM), gen)
    score = _bf16((num_requests, next_n, HEAD_DIM), gen)
    ape = torch.randn(
        (pool_size, HEAD_DIM), dtype=torch.float32, device=_dev(), generator=gen
    )

    positions = torch.full((num_requests, next_n), -1, dtype=torch.int32, device=_dev())
    tail_slot = torch.full((num_requests, next_n), -1, dtype=torch.int32, device=_dev())
    slot_mapping = torch.full(
        (num_requests, next_n), -1, dtype=torch.int32, device=_dev()
    )
    # Only request 0 token 0 is real.
    positions[0, 0] = 0
    tail_slot[0, 0] = 0

    kpool_decode_update_and_write_cache(
        kv_cache,
        tail,
        tail_slot,
        key,
        score,
        ape,
        slot_mapping,
        positions,
        pool_size,
    )

    torch.testing.assert_close(tail[0, 0, 0], key[0, 0], rtol=0, atol=0)
    assert torch.all(tail[0, 0, 1:] == 0)
    assert torch.all(tail[1:] == 0)
    assert torch.all(kv_cache == 0)


def test_decode_update_empty_batch():
    """An empty batch must return without launching."""
    pool_size = 4
    kv_cache = torch.zeros(
        (NUM_BLOCKS, BLOCK_SIZE, HEAD_DIM + 4), dtype=torch.uint8, device=_dev()
    )
    tail = torch.zeros(
        (NUM_BLOCKS, 2, pool_size, HEAD_DIM), dtype=torch.bfloat16, device=_dev()
    )
    empty_i = torch.empty((0, 0), dtype=torch.int32, device=_dev())
    kpool_decode_update_and_write_cache(
        kv_cache,
        tail,
        empty_i,
        torch.empty((0, 0, HEAD_DIM), dtype=torch.bfloat16, device=_dev()),
        torch.empty((0, 0, HEAD_DIM), dtype=torch.bfloat16, device=_dev()),
        torch.zeros((pool_size, HEAD_DIM), dtype=torch.float32, device=_dev()),
        empty_i,
        empty_i,
        pool_size,
    )
    assert torch.all(kv_cache == 0)


# index expansion + tail append


@pytest.mark.parametrize("pool_size", [4, 16])
@pytest.mark.parametrize("rows", [1, 8, 129])
def test_expand_pools_and_append_tail(pool_size, rows):
    """Expansion and the appended tail must match torch index arithmetic."""
    gen = torch.Generator(device=_dev()).manual_seed(10)
    n_groups = 2048 // pool_size
    pool_ids = torch.randint(
        0, 4096, (rows, n_groups), device=_dev(), generator=gen, dtype=torch.int64
    )
    holes = torch.rand((rows, n_groups), device=_dev(), generator=gen) < 0.1
    pool_ids = torch.where(holes, torch.full_like(pool_ids, -1), pool_ids)
    seq_lens = torch.randint(
        1, 65536, (rows,), device=_dev(), generator=gen, dtype=torch.int32
    )

    out = kpool_expand_pools_and_append_tail(pool_ids, seq_lens, pool_size)

    topk = n_groups * pool_size
    assert out.shape == (rows, topk + pool_size - 1)
    assert out.dtype == torch.int32

    offs = torch.arange(pool_size, device=_dev(), dtype=torch.int64)
    want_hist = (pool_ids.unsqueeze(-1) * pool_size + offs).reshape(rows, topk)
    valid = (pool_ids >= 0).unsqueeze(-1).expand(-1, -1, pool_size).reshape(rows, topk)
    want_hist = torch.where(
        valid, want_hist.to(torch.int32), torch.full_like(want_hist, -1).to(torch.int32)
    )
    torch.testing.assert_close(out[:, :topk], want_hist, rtol=0, atol=0)

    tail_start = (seq_lens // pool_size) * pool_size
    tail_count = seq_lens - tail_start
    tail_off = torch.arange(pool_size - 1, device=_dev(), dtype=torch.int32)
    want_tail = tail_start.unsqueeze(1) + tail_off.unsqueeze(0)
    want_tail = torch.where(
        tail_off.unsqueeze(0) < tail_count.unsqueeze(1),
        want_tail,
        torch.full_like(want_tail, -1),
    )
    torch.testing.assert_close(out[:, topk:], want_tail, rtol=0, atol=0)


def test_expand_pools_short_sequence_has_no_tail():
    """A sequence that ends exactly on a pool boundary appends no tail."""
    pool_size = 4
    pool_ids = torch.zeros((1, 8), dtype=torch.int64, device=_dev())
    seq_lens = torch.tensor([pool_size * 3], dtype=torch.int32, device=_dev())
    out = kpool_expand_pools_and_append_tail(pool_ids, seq_lens, pool_size)
    assert torch.all(out[:, 8 * pool_size :] == -1)


def _expand_reference(pool_ids, seq_lens, pool_size):
    """Plain-torch reference for expansion + tail append."""
    rows, n_groups = pool_ids.shape
    topk = n_groups * pool_size
    offs = torch.arange(pool_size, device=pool_ids.device, dtype=torch.int64)
    hist = (pool_ids.unsqueeze(-1) * pool_size + offs).reshape(rows, topk)
    valid = (pool_ids >= 0).unsqueeze(-1).expand(-1, -1, pool_size).reshape(rows, topk)
    hist = torch.where(valid, hist, torch.full_like(hist, -1)).to(torch.int32)

    tail_start = (seq_lens // pool_size) * pool_size
    tail_count = seq_lens - tail_start
    tail_off = torch.arange(pool_size - 1, device=pool_ids.device, dtype=torch.int32)
    tail = tail_start.unsqueeze(1) + tail_off.unsqueeze(0)
    tail = torch.where(
        tail_off.unsqueeze(0) < tail_count.unsqueeze(1),
        tail,
        torch.full_like(tail, -1),
    )
    return torch.cat([hist, tail], dim=1)


def test_expand_pools_no_groups_still_writes_tail():
    """n_groups == 0 must still initialize the tail columns, not leak memory.

    The history grid is sized from topk, which is 0 here; if the tail were
    written only by that grid the output would be returned uninitialized.
    """
    pool_size = 4
    rows = 4
    seq_lens = torch.full((rows,), 10, dtype=torch.int32, device=_dev())
    pool_ids = torch.zeros((rows, 0), dtype=torch.int64, device=_dev())

    # Dirty the allocator so a missed write shows up as stale data, not zeros.
    for _ in range(3):
        torch.full((rows * (pool_size - 1),), 12345, dtype=torch.int32, device=_dev())

    out = kpool_expand_pools_and_append_tail(pool_ids, seq_lens, pool_size)
    assert out.shape == (rows, pool_size - 1)
    want = _expand_reference(pool_ids, seq_lens, pool_size)
    torch.testing.assert_close(out, want, rtol=0, atol=0)


@pytest.mark.parametrize("pool_size", [257, 258, 300])
def test_expand_pools_pool_size_exceeding_workgroup(pool_size):
    """A pool_size larger than the work-group must still write every tail column."""
    rows = 2
    pool_ids = torch.zeros((rows, 1), dtype=torch.int64, device=_dev())
    seq_lens = torch.full((rows,), 1000, dtype=torch.int32, device=_dev())

    out = kpool_expand_pools_and_append_tail(pool_ids, seq_lens, pool_size)
    want = _expand_reference(pool_ids, seq_lens, pool_size)
    torch.testing.assert_close(out, want, rtol=0, atol=0)


@pytest.mark.parametrize("n_groups", [1, 3, 300, 513])
def test_expand_pools_partial_column_tile(n_groups):
    """topk that is not a multiple of the column tile must still be exact."""
    pool_size = 4
    rows = 5
    gen = torch.Generator(device=_dev()).manual_seed(11)
    pool_ids = torch.randint(
        -1, 4096, (rows, n_groups), device=_dev(), generator=gen, dtype=torch.int64
    )
    seq_lens = torch.randint(
        1, 65536, (rows,), device=_dev(), generator=gen, dtype=torch.int32
    )
    out = kpool_expand_pools_and_append_tail(pool_ids, seq_lens, pool_size)
    want = _expand_reference(pool_ids, seq_lens, pool_size)
    torch.testing.assert_close(out, want, rtol=0, atol=0)


@pytest.mark.parametrize("pool_size", [3, 5, 6])
def test_expand_pools_non_power_of_two_pool_size(pool_size):
    """Non-power-of-two pool sizes take the integer-division fallback path."""
    rows = 4
    gen = torch.Generator(device=_dev()).manual_seed(12)
    pool_ids = torch.randint(
        -1, 500, (rows, 7), device=_dev(), generator=gen, dtype=torch.int64
    )
    seq_lens = torch.randint(
        1, 4096, (rows,), device=_dev(), generator=gen, dtype=torch.int32
    )
    out = kpool_expand_pools_and_append_tail(pool_ids, seq_lens, pool_size)
    want = _expand_reference(pool_ids, seq_lens, pool_size)
    torch.testing.assert_close(out, want, rtol=0, atol=0)


# strided (block-interleaved) cache layouts


def _strided_kv_cache(pad_bytes=64):
    """A kv_cache view whose blocks are strided by a wider page, as in vLLM.

    Returns ``(view, pad)``: ``pad`` aliases the bytes between pages, which the
    kernels must never touch.
    """
    page = BLOCK_SIZE * (HEAD_DIM + 4)
    buf = torch.full(
        (NUM_BLOCKS, page + pad_bytes), 7, dtype=torch.uint8, device=_dev()
    )
    view = buf[:, :page].unflatten(1, (BLOCK_SIZE, HEAD_DIM + 4))
    assert not view.is_contiguous()
    return view, buf[:, page:]


def _strided_tail(pool_size):
    """A tail view carved out of a wider block, with a non-zero base offset."""
    buf = torch.zeros(
        (NUM_BLOCKS, 3, pool_size, HEAD_DIM), dtype=torch.bfloat16, device=_dev()
    )
    view = buf[:, 1:]
    assert not view.is_contiguous()
    return view, buf[:, 0]


@pytest.mark.parametrize("pool_size", [4, 16])
def test_strided_caches_match_dense(pool_size):
    """Prefill compress, tail seeding and decode on strided cache views must
    produce exactly what they produce on dense caches, and leave the bytes
    between blocks untouched."""
    gen = torch.Generator(device=_dev()).manual_seed(13)
    num_requests = 4
    prefill_len = 2 * pool_size + pool_size // 2 + 1
    n = num_requests * prefill_len

    dense_kv = torch.full(
        (NUM_BLOCKS, BLOCK_SIZE, HEAD_DIM + 4), 7, dtype=torch.uint8, device=_dev()
    )
    dense_tail = torch.zeros(
        (NUM_BLOCKS, 2, pool_size, HEAD_DIM), dtype=torch.bfloat16, device=_dev()
    )
    strided_kv, kv_pad = _strided_kv_cache()
    strided_tail, tail_pad = _strided_tail(pool_size)

    # Prefill: strided key/gate rows (slices of wider projections).
    key, gate, ape, slot_mapping = _prefill_batch(n, pool_size, gen, row_pad=64)
    tok = torch.arange(n, device=_dev())
    req = tok // prefill_len
    tslot = (req * pool_size + (tok - req * prefill_len) % pool_size).to(torch.int32)

    # Decode: one more pool_size tokens per request, so each request completes
    # exactly one pool from ring history plus the tokens of this launch.
    pos = prefill_len + torch.arange(pool_size, device=_dev(), dtype=torch.int32)
    positions = pos.unsqueeze(0).expand(num_requests, -1).contiguous()
    reqs = torch.arange(num_requests, device=_dev(), dtype=torch.int32).unsqueeze(1)
    tail_slot = reqs * pool_size + positions % pool_size
    dec_slots = (
        1000
        + reqs * pool_size
        + torch.arange(pool_size, device=_dev(), dtype=torch.int32)
    )
    dec_slot_mapping = torch.where(
        positions % pool_size == pool_size - 1, dec_slots, -1
    ).to(torch.int32)
    dec_key = _bf16((num_requests, pool_size, HEAD_DIM), gen)
    dec_score = _bf16((num_requests, pool_size, HEAD_DIM), gen)

    for kv, tail in ((dense_kv, dense_tail), (strided_kv, strided_tail)):
        kpool_compress_prefill_and_write_cache(
            kv, key, gate, ape, slot_mapping, pool_size
        )
        kpool_seed_tail_cache(tail, key, gate, tslot, pool_size)
        kpool_decode_update_and_write_cache(
            kv,
            tail,
            tail_slot,
            dec_key,
            dec_score,
            ape,
            dec_slot_mapping,
            positions,
            pool_size,
        )

    assert torch.equal(strided_kv, dense_kv)
    assert torch.equal(strided_tail, dense_tail)
    assert torch.all(kv_pad == 7)
    assert torch.all(tail_pad == 0)
    # Guard against a vacuous pass: every stage must actually have written.
    assert not torch.all(dense_tail == 0)
    got_q, _ = _read_pool(dense_kv, dec_slot_mapping[dec_slot_mapping >= 0].long())
    assert not torch.all(got_q.view(torch.uint8) == 7)


# argument validation


def test_rejects_host_tensors():
    """A host tensor must raise instead of being dereferenced on the device."""
    pool_size = 4
    pool_ids = torch.zeros((2, 8), dtype=torch.int64, device=_dev())
    with pytest.raises(RuntimeError, match="must be on"):
        kpool_expand_pools_and_append_tail(
            pool_ids, torch.full((2,), 10, dtype=torch.int32), pool_size
        )

    kv_cache = torch.zeros(
        (NUM_BLOCKS, BLOCK_SIZE, HEAD_DIM + 4), dtype=torch.uint8, device=_dev()
    )
    tail = torch.zeros(
        (NUM_BLOCKS, 2, pool_size, HEAD_DIM), dtype=torch.bfloat16, device=_dev()
    )
    gen = torch.Generator(device=_dev()).manual_seed(14)
    key = _bf16((1, 1, HEAD_DIM), gen)
    idx = torch.zeros((1, 1), dtype=torch.int32, device=_dev())
    ape = torch.zeros((pool_size, HEAD_DIM), dtype=torch.float32, device=_dev())
    with pytest.raises(RuntimeError, match="must be on"):
        kpool_decode_update_and_write_cache(
            kv_cache, tail, idx, key, key, ape, idx, idx.cpu(), pool_size
        )


def test_compress_rejects_short_loc():
    """`loc` shorter than the pool count would be read out of bounds."""
    pool_size, n_pools = 4, 8
    gen = torch.Generator(device=_dev()).manual_seed(15)
    kv_cache = torch.zeros(
        (NUM_BLOCKS, BLOCK_SIZE, HEAD_DIM + 4), dtype=torch.uint8, device=_dev()
    )
    slot_k = _bf16((n_pools, pool_size, HEAD_DIM), gen)
    ape = torch.zeros((pool_size, HEAD_DIM), dtype=torch.float32, device=_dev())
    loc = torch.arange(n_pools - 1, dtype=torch.int64, device=_dev())
    with pytest.raises(RuntimeError, match="loc must be"):
        kpool_compress_and_write_cache(kv_cache, slot_k, slot_k, ape, loc, pool_size)


@pytest.mark.skipif(
    not torch.xpu.is_available() or torch.xpu.device_count() < 2,
    reason="requires two Intel GPUs",
)
def test_non_current_device():
    """Tensors on a non-current device must run on that device's queue."""
    gen = torch.Generator(device="xpu:0").manual_seed(16)
    q = (torch.randn((256, HEAD_DIM), device="xpu:0", generator=gen)).to(torch.bfloat16)
    with torch.xpu.device(0):
        want_q, want_s = kpool_fwht_quant_fp8(q)
        got_q, got_s = kpool_fwht_quant_fp8(q.to("xpu:1"))
    assert got_q.device == torch.device("xpu:1")
    assert torch.equal(got_q.cpu().view(torch.uint8), want_q.cpu().view(torch.uint8))
    assert torch.equal(got_s.cpu(), want_s.cpu())
