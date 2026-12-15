# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import pytest
import torch

from deepklox import _C, qsa_prepare_xpu

from .utils import get_scope_params


def _available():
    return torch.xpu.is_available() and hasattr(_C, "qsa_prepare_xpu")


pytestmark = pytest.mark.skipif(
    not _available(),
    reason="qsa_prepare_xpu requires a build with DEEPKLOX_ENABLED_KERNELS=qsa",
)

DEVICE = "xpu"
DTYPE = torch.bfloat16
INDEX_HEADS = 4
INDEX_DIM = 128
# Qwen3.8 TP2: each rank owns 12 of 24 Q heads and 1 of 2 KV heads; the indexer is replicated.
MAIN_Q_HEADS = 12
MAIN_KV_HEADS = 1
MAIN_DIM = 256
ROTARY_DIM = 64
RATIO = 4
MAIN_PAGE = 16
MROPE_SECTION = [11, 11, 10]
EPS = 1e-6
MAX_POSITION = 32768
DECODE_BATCH = 10
DECODE_QUERY_LEN = 4
DECODE_CONTEXT = 32768

FULL_SCOPE_PARAMS = {
    "test_qsa_prepare_prefill": {
        "tokens,mrope": [
            (128, False),
            (2048, True),
            (8192, False),
            (32768, True),
        ],
    },
}

CI_SCOPE_PARAMS = {
    "test_qsa_prepare_prefill": {"tokens,mrope": [(128, False), (2048, True)]},
}

SCOPE_PARAMS = {
    name: get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS, name)
    for name in FULL_SCOPE_PARAMS
}


def _make_cos_sin(max_position=MAX_POSITION):
    inv_freq = 1.0 / (10_000_000.0 ** (
        torch.arange(0, ROTARY_DIM, 2, device=DEVICE) / ROTARY_DIM))
    freqs = torch.outer(torch.arange(max_position, device=DEVICE), inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(DTYPE)


def _make_inputs(tokens, mrope):
    torch.manual_seed(2026 + tokens)
    base = torch.arange(tokens, device=DEVICE, dtype=torch.int64) % MAX_POSITION
    positions = (torch.stack((base, (base * 3 + 7) % MAX_POSITION,
                                    (base * 5 + 11) % MAX_POSITION))
                 if mrope else base)
    q = torch.randn(tokens, INDEX_HEADS * INDEX_DIM, device=DEVICE, dtype=DTYPE)
    k = torch.randn(tokens, INDEX_DIM, device=DEVICE, dtype=DTYPE)
    q_weight = torch.randn(INDEX_DIM, device=DEVICE, dtype=DTYPE) * 0.1
    k_weight = torch.randn(INDEX_DIM, device=DEVICE, dtype=DTYPE) * 0.1
    main_qkv = torch.randn(tokens, 2 * (MAIN_Q_HEADS + MAIN_KV_HEADS) * MAIN_DIM,
                           device=DEVICE, dtype=DTYPE)
    main_q_weight = torch.randn(MAIN_DIM, device=DEVICE, dtype=DTYPE) * 0.1
    main_k_weight = torch.randn(MAIN_DIM, device=DEVICE, dtype=DTYPE) * 0.1

    groups = tokens // RATIO
    state_slots = torch.full((tokens,), -1, device=DEVICE, dtype=torch.int64)
    state_slots[-RATIO:] = torch.arange(RATIO, device=DEVICE)
    compressed_slots = torch.full_like(state_slots, -1)
    compressed_slots[RATIO - 1::RATIO] = torch.arange(groups, device=DEVICE)
    main_slots = torch.arange(tokens, device=DEVICE, dtype=torch.int64)
    metadata = torch.stack((torch.zeros(groups, dtype=torch.int32, device=DEVICE),
                            torch.arange(groups, dtype=torch.int32, device=DEVICE)), dim=1)
    return {
        "q": q, "k": k, "positions": positions, "cos_sin": _make_cos_sin(),
        "q_weight": q_weight, "k_weight": k_weight, "q_out": torch.empty(
            tokens, INDEX_HEADS, INDEX_DIM, device=DEVICE, dtype=DTYPE),
        "state_cache": torch.zeros(1, RATIO, 1, 140, device=DEVICE, dtype=DTYPE),
        "state_slots": state_slots,
        "state_table": torch.zeros(1, 1, device=DEVICE, dtype=torch.int32),
        "query_starts": torch.tensor([0, tokens], device=DEVICE, dtype=torch.int32),
        "logical_positions": torch.arange(tokens, device=DEVICE, dtype=torch.int64),
        "compressed_cache": torch.zeros((groups + 3) // 4, 4, 1, INDEX_DIM,
                                        device=DEVICE, dtype=DTYPE),
        "compressed_slots": compressed_slots, "metadata": metadata,
        "main_qkv": main_qkv, "main_q_weight": main_q_weight,
        "main_k_weight": main_k_weight,
        "main_cache": torch.zeros((tokens + MAIN_PAGE - 1) // MAIN_PAGE,
                                  MAIN_PAGE, MAIN_KV_HEADS, 2 * MAIN_DIM,
                                  device=DEVICE, dtype=DTYPE),
        "main_slots": main_slots,
        "sections": MROPE_SECTION if mrope else [],
        "rope_pos_offset": INDEX_DIM if mrope else None,
    }


def _make_decode_inputs():
    """TP2 decode inputs for B=10, q=4 after a 32K context."""
    torch.manual_seed(3804)
    batch = DECODE_BATCH
    query_len = DECODE_QUERY_LEN
    tokens = batch * query_len
    logical = torch.arange(
        DECODE_CONTEXT, DECODE_CONTEXT + query_len,
        device=DEVICE, dtype=torch.int64).repeat(batch)
    positions = logical
    q = torch.randn(tokens, INDEX_HEADS * INDEX_DIM,
                    device=DEVICE, dtype=DTYPE)
    k = torch.randn(tokens, INDEX_DIM, device=DEVICE, dtype=DTYPE)
    q_weight = torch.randn(INDEX_DIM, device=DEVICE, dtype=DTYPE) * 0.1
    k_weight = torch.randn(INDEX_DIM, device=DEVICE, dtype=DTYPE) * 0.1
    main_qkv = torch.randn(
        tokens, 2 * (MAIN_Q_HEADS + MAIN_KV_HEADS) * MAIN_DIM,
        device=DEVICE, dtype=DTYPE)
    main_q_weight = torch.randn(MAIN_DIM, device=DEVICE, dtype=DTYPE) * 0.1
    main_k_weight = torch.randn(MAIN_DIM, device=DEVICE, dtype=DTYPE) * 0.1

    query_starts = torch.arange(
        0, tokens + 1, query_len, device=DEVICE, dtype=torch.int32)
    state_table = torch.arange(batch, device=DEVICE, dtype=torch.int32)[:, None]
    state_slots = torch.empty(tokens, device=DEVICE, dtype=torch.int64)
    compressed_slots = torch.full_like(state_slots, -1)
    main_slots = torch.arange(tokens, device=DEVICE, dtype=torch.int64)
    for request in range(batch):
        start = request * query_len
        state_slots[start:start + query_len] = (
            request * RATIO + logical[start:start + query_len].remainder(RATIO))
        compressed_slots[start + query_len - 1] = request
    metadata = torch.stack((
        torch.arange(batch, device=DEVICE, dtype=torch.int32),
        torch.zeros(batch, device=DEVICE, dtype=torch.int32)), dim=1)
    compressed_blocks = (batch + RATIO - 1) // RATIO
    return {
        "q": q, "k": k, "positions": positions,
        "cos_sin": _make_cos_sin(DECODE_CONTEXT + query_len),
        "q_weight": q_weight, "k_weight": k_weight,
        "q_out": torch.empty(tokens, INDEX_HEADS, INDEX_DIM,
                             device=DEVICE, dtype=DTYPE),
        "state_cache": torch.zeros(batch, RATIO, 1, INDEX_DIM + 12,
                                   device=DEVICE, dtype=DTYPE),
        "state_slots": state_slots, "state_table": state_table,
        "query_starts": query_starts, "logical_positions": logical,
        "compressed_cache": torch.zeros(
            compressed_blocks, RATIO, 1, INDEX_DIM,
            device=DEVICE, dtype=DTYPE),
        "compressed_slots": compressed_slots, "metadata": metadata,
        "main_qkv": main_qkv, "main_q_weight": main_q_weight,
        "main_k_weight": main_k_weight,
        "main_cache": torch.zeros(
            (tokens + MAIN_PAGE - 1) // MAIN_PAGE, MAIN_PAGE,
            MAIN_KV_HEADS, 2 * MAIN_DIM, device=DEVICE, dtype=DTYPE),
        "main_slots": main_slots, "sections": MROPE_SECTION,
        "rope_pos_offset": INDEX_DIM,
    }


def _run(x):
    main_q, gate = qsa_prepare_xpu(
        x["q"], x["k"], x["positions"], x["cos_sin"], x["q_weight"],
        x["k_weight"], EPS, x["q_out"], x["state_cache"], x["state_slots"],
        x["state_table"], x["query_starts"], x["logical_positions"],
        x["compressed_cache"], x["compressed_slots"], x["metadata"], RATIO,
        x["sections"] or None, x.get("rope_pos_offset", INDEX_DIM), x["main_qkv"],
        x["main_q_weight"], x["main_k_weight"], EPS, x["main_cache"],
        x["main_slots"], x.get("main_k_scale", 1.0),
        x.get("main_v_scale", 1.0))
    torch.xpu.synchronize()
    return x["q_out"], main_q, gate


def _rms_norm(value, weight):
    value_float = value.float()
    inv = torch.rsqrt(value_float.square().mean(-1, keepdim=True) + EPS)
    return (value_float * inv * (weight.float() + 1.0)).to(DTYPE)


def _apply_rope(value, positions, cache):
    tokens = value.shape[0]
    pairs = torch.arange(ROTARY_DIM // 2, device=DEVICE)
    if positions.ndim == 2:
        selected = positions[0, :, None].expand(tokens, pairs.numel()).clone()
        h_mask = (pairs % 3 == 1) & (pairs < 3 * MROPE_SECTION[1])
        w_mask = (pairs % 3 == 2) & (pairs < 3 * MROPE_SECTION[2])
        selected[:, h_mask] = positions[1, :, None]
        selected[:, w_mask] = positions[2, :, None]
    else:
        selected = positions[:, None].expand(tokens, pairs.numel())
    cos = cache[selected, pairs].float()
    sin = cache[selected, pairs + ROTARY_DIM // 2].float()
    while cos.ndim < value.ndim:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    first = value[..., :ROTARY_DIM // 2].float()
    second = value[..., ROTARY_DIM // 2:ROTARY_DIM].float()
    rotated = torch.cat((first * cos - second * sin,
                         second * cos + first * sin), dim=-1).to(DTYPE)
    return torch.cat((rotated, value[..., ROTARY_DIM:]), dim=-1)


def _reference(x):
    tokens = x["q"].shape[0]
    positions, cache = x["positions"], x["cos_sin"]
    index_q = x["q"].view(tokens, INDEX_HEADS, INDEX_DIM)
    expected_index_q = _apply_rope(_rms_norm(index_q, x["q_weight"]), positions, cache)
    pooled = x["k"].view(-1, RATIO, INDEX_DIM).float().mean(1).to(DTYPE)
    first_positions = positions[..., ::RATIO]
    expected_compressed = _apply_rope(
        _rms_norm(pooled, x["k_weight"]), first_positions, cache)

    flat = x["main_qkv"].view(tokens, -1, MAIN_DIM)
    main_q = flat[:, :2 * MAIN_Q_HEADS].view(
        tokens, MAIN_Q_HEADS, 2, MAIN_DIM)[:, :, 0]
    gate = flat[:, :2 * MAIN_Q_HEADS].view(
        tokens, MAIN_Q_HEADS, 2, MAIN_DIM)[:, :, 1]
    main_k = flat[:, 2 * MAIN_Q_HEADS:2 * MAIN_Q_HEADS + MAIN_KV_HEADS]
    main_v = flat[:, 2 * MAIN_Q_HEADS + MAIN_KV_HEADS:]
    expected_main_q = _apply_rope(
        _rms_norm(main_q, x["main_q_weight"]), positions, cache)
    expected_main_k = _apply_rope(
        _rms_norm(main_k, x["main_k_weight"]), positions, cache)
    return (expected_index_q, expected_compressed, expected_main_q, gate,
            expected_main_k, main_v)


def _assert_fp8_close(actual, expected):
    code_diff = (actual.view(torch.uint8).int() -
                 expected.view(torch.uint8).int()).abs()
    abs_diff = (actual.float() - expected.float()).abs()
    assert bool(((code_diff <= 1) | (abs_diff <= 2**-8)).all())


@pytest.mark.parametrize(
    "tokens,mrope", SCOPE_PARAMS["test_qsa_prepare_prefill"]["tokens,mrope"]
)
def test_qsa_prepare_prefill(tokens, mrope):
    x = _make_inputs(tokens, mrope)
    expected = _reference(x)

    index_q, main_q, gate = _run(x)

    compressed = x["compressed_cache"].view(-1, INDEX_DIM)[:tokens // 4]
    main_cache = x["main_cache"].view(-1, 1, 2 * MAIN_DIM)[:tokens]
    torch.testing.assert_close(index_q, expected[0], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(compressed, expected[1], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(main_q, expected[2], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(gate, expected[3], atol=0, rtol=0)
    torch.testing.assert_close(main_cache[..., :MAIN_DIM], expected[4],
                               atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(main_cache[..., MAIN_DIM:], expected[5],
                               atol=0, rtol=0)
    torch.testing.assert_close(x["state_cache"][0, :, 0, :INDEX_DIM],
                               x["k"][-4:], atol=0, rtol=0)


def test_qsa_prepare_fp8_caches():
    tokens = 128
    x = _make_inputs(tokens, True)
    expected = _reference(x)
    x["q_out"] = torch.empty_like(x["q_out"], dtype=torch.float8_e4m3fn)
    x["compressed_cache"] = torch.zeros_like(
        x["compressed_cache"], dtype=torch.float8_e4m3fn)
    x["main_cache"] = torch.zeros_like(
        x["main_cache"], dtype=torch.float8_e4m3fn)
    x["main_k_scale"] = 0.5
    x["main_v_scale"] = 2.0

    index_q, main_q, gate = _run(x)

    groups = tokens // 4
    compressed = x["compressed_cache"].view(-1, INDEX_DIM)[:groups]
    main_cache = x["main_cache"].view(-1, 1, 2 * MAIN_DIM)[:tokens]
    _assert_fp8_close(index_q, expected[0].to(torch.float8_e4m3fn))
    _assert_fp8_close(compressed, expected[1].to(torch.float8_e4m3fn))
    torch.testing.assert_close(main_q, expected[2], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(gate, expected[3], atol=0, rtol=0)
    _assert_fp8_close(
        main_cache[..., :MAIN_DIM],
        (expected[4].float() / x["main_k_scale"]).to(torch.float8_e4m3fn))
    _assert_fp8_close(
        main_cache[..., MAIN_DIM:],
        (expected[5].float() / x["main_v_scale"]).to(torch.float8_e4m3fn))


def test_qsa_prepare_tp2_decode_b10_q4_ctx32k():
    x = _make_decode_inputs()
    expected = _reference(x)

    index_q, main_q, gate = _run(x)

    tokens = x["q"].shape[0]
    batch = x["query_starts"].numel() - 1
    compressed = x["compressed_cache"].view(-1, INDEX_DIM)[:batch]
    main_cache = x["main_cache"].view(-1, MAIN_KV_HEADS,
                                      2 * MAIN_DIM)[:tokens]
    torch.testing.assert_close(index_q, expected[0], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(compressed, expected[1], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(main_q, expected[2], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(gate, expected[3], atol=0, rtol=0)
    torch.testing.assert_close(main_cache[..., :MAIN_DIM], expected[4],
                               atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(main_cache[..., MAIN_DIM:], expected[5],
                               atol=0, rtol=0)
    state_keys = x["state_cache"][..., :INDEX_DIM].reshape(
        batch, RATIO, INDEX_DIM)
    torch.testing.assert_close(
        state_keys, x["k"].reshape(batch, RATIO, INDEX_DIM), atol=0, rtol=0)
    cached_positions = x["state_cache"][..., INDEX_DIM:].view(
        torch.int64).reshape(batch, RATIO, 3)
    expected_positions = x["logical_positions"].reshape(
        batch, RATIO, 1).expand_as(cached_positions)
    assert torch.equal(cached_positions, expected_positions)


@pytest.mark.parametrize("positions_2d", [False, True], ids=["1d", "3d"])
def test_qsa_prepare_chunked_mixed(positions_2d):
    torch.manual_seed(3100 + int(positions_2d))
    seq_lens = [260, 259, 138]
    query_lens = [1, 1, 37]
    chunk_starts = [seq - query for seq, query in zip(seq_lens, query_lens)]
    logical = torch.cat([
        torch.arange(start, seq, device=DEVICE, dtype=torch.int64)
        for start, seq in zip(chunk_starts, seq_lens)
    ])
    tokens = logical.numel()
    starts = torch.tensor([0, 1, 2, tokens], device=DEVICE, dtype=torch.int32)
    axes = torch.stack((logical, logical // 7 + 3, logical // 13 + 11))
    positions = axes if positions_2d else logical
    cos_sin = _make_cos_sin()

    q = torch.randn(tokens, INDEX_HEADS * INDEX_DIM, device=DEVICE, dtype=DTYPE)
    k = torch.randn(tokens, INDEX_DIM, device=DEVICE, dtype=DTYPE)
    q_weight = torch.randn(INDEX_DIM, device=DEVICE, dtype=DTYPE) * 0.1
    k_weight = torch.randn(INDEX_DIM, device=DEVICE, dtype=DTYPE) * 0.1
    main_qkv = torch.randn(
        tokens, 2 * (MAIN_Q_HEADS + MAIN_KV_HEADS) * MAIN_DIM,
        device=DEVICE, dtype=DTYPE)
    main_q_weight = torch.randn(MAIN_DIM, device=DEVICE, dtype=DTYPE) * 0.1
    main_k_weight = torch.randn(MAIN_DIM, device=DEVICE, dtype=DTYPE) * 0.1

    state_size = 8
    state_table = torch.tensor([[2], [0], [1]], device=DEVICE,
                               dtype=torch.int32)
    raw_width = INDEX_DIM + 12
    state_storage = torch.zeros(
        3, state_size * raw_width + 16, device=DEVICE, dtype=DTYPE)
    state_cache = torch.as_strided(
        state_storage, (3, state_size, 1, raw_width),
        (state_size * raw_width + 16, raw_width, raw_width, 1))
    for request, chunk_start in enumerate(chunk_starts):
        block = int(state_table[request, 0])
        for position in range(chunk_start - state_size, chunk_start):
            row = state_cache[block, position % state_size, 0]
            row[:INDEX_DIM] = torch.randn(
                INDEX_DIM, device=DEVICE, dtype=DTYPE)
            cached_axes = ([position, position // 7 + 3, position // 13 + 11]
                           if positions_2d else [position] * 3)
            row[INDEX_DIM:].view(torch.int64).copy_(
                torch.tensor(cached_axes, device=DEVICE, dtype=torch.int64))
    initial_state = state_cache.clone()

    state_slots = torch.full((tokens,), -1, device=DEVICE, dtype=torch.int64)
    compressed_slots = torch.full_like(state_slots, -1)
    metadata_rows = []
    compressed_groups = []
    next_slot = 0
    for request, (query_start, query_len, chunk_start, seq_len) in enumerate(
            zip(starts[:-1].tolist(), query_lens, chunk_starts, seq_lens)):
        query_end = query_start + query_len
        rows = min(query_len, state_size)
        block = int(state_table[request, 0])
        for token in range(query_end - rows, query_end):
            state_slots[token] = block * state_size + int(logical[token]) % state_size
        num_groups = seq_len // RATIO - chunk_start // RATIO
        for work in range(max(num_groups, 1)):
            metadata_rows.append((request, work))
        first_boundary = ((chunk_start + RATIO) // RATIO) * RATIO - 1
        for work in range(num_groups):
            end_position = first_boundary + work * RATIO
            boundary_token = query_start + end_position - chunk_start
            compressed_slots[boundary_token] = next_slot
            compressed_groups.append(
                (request, query_start, query_end, chunk_start, end_position,
                 next_slot))
            next_slot += 1
    metadata = torch.tensor(metadata_rows, device=DEVICE, dtype=torch.int32)
    compressed_cache = torch.zeros(
        (next_slot + 3) // 4, 4, 1, INDEX_DIM,
        device=DEVICE, dtype=DTYPE)
    expected_compressed = torch.zeros_like(compressed_cache)
    for request, query_start, query_end, chunk_start, end_position, slot in compressed_groups:
        source_rows = []
        for source_position in range(end_position - RATIO + 1,
                                     end_position + 1):
            if source_position >= chunk_start:
                token = query_start + source_position - chunk_start
                source_rows.append(k[token])
            else:
                block = int(state_table[request, 0])
                source_rows.append(
                    initial_state[block, source_position % state_size, 0,
                                  :INDEX_DIM])
        pooled = torch.stack(source_rows).float().mean(0).to(DTYPE)
        first_position = end_position - RATIO + 1
        if first_position >= chunk_start:
            token = query_start + first_position - chunk_start
            group_positions = axes[:, token:token + 1]
        else:
            block = int(state_table[request, 0])
            cached = initial_state[
                block, first_position % state_size, 0, INDEX_DIM:].view(torch.int64)
            group_positions = cached[:, None]
        if not positions_2d:
            group_positions = group_positions[0]
        result = _apply_rope(
            _rms_norm(pooled[None], k_weight), group_positions, cos_sin)[0]
        expected_compressed.view(-1, INDEX_DIM)[slot] = result

    main_slots = torch.arange(tokens, device=DEVICE, dtype=torch.int64)
    main_slots[-1] = -1
    main_cache = torch.zeros(
        (tokens + MAIN_PAGE - 1) // MAIN_PAGE, MAIN_PAGE, MAIN_KV_HEADS,
        2 * MAIN_DIM, device=DEVICE, dtype=DTYPE)
    x = {
        "q": q, "k": k, "positions": positions, "cos_sin": cos_sin,
        "q_weight": q_weight, "k_weight": k_weight,
        "q_out": torch.empty(tokens, INDEX_HEADS, INDEX_DIM,
                             device=DEVICE, dtype=DTYPE),
        "state_cache": state_cache, "state_slots": state_slots,
        "state_table": state_table, "query_starts": starts,
        "logical_positions": logical, "compressed_cache": compressed_cache,
        "compressed_slots": compressed_slots, "metadata": metadata,
        "main_qkv": main_qkv, "main_q_weight": main_q_weight,
        "main_k_weight": main_k_weight, "main_cache": main_cache,
        "main_slots": main_slots, "sections": MROPE_SECTION,
    }

    index_q, main_q, gate = _run(x)

    expected_index_q = _apply_rope(
        _rms_norm(q.view(tokens, INDEX_HEADS, INDEX_DIM), q_weight),
        positions, cos_sin)
    torch.testing.assert_close(index_q, expected_index_q, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(compressed_cache, expected_compressed,
                               atol=2e-2, rtol=2e-2)
    expected_state = initial_state.clone()
    for token, slot in enumerate(state_slots.tolist()):
        if slot < 0:
            continue
        row = expected_state[slot // state_size, slot % state_size, 0]
        row[:INDEX_DIM] = k[token]
        cached_axes = axes[:, token] if positions_2d else logical[token].expand(3)
        row[INDEX_DIM:].view(torch.int64).copy_(cached_axes)
    assert torch.equal(state_cache.view(torch.int16),
                       expected_state.view(torch.int16))

    flat = main_qkv.view(tokens, -1, MAIN_DIM)
    source_q = flat[:, :2 * MAIN_Q_HEADS].view(
        tokens, MAIN_Q_HEADS, 2, MAIN_DIM)[:, :, 0]
    source_gate = flat[:, :2 * MAIN_Q_HEADS].view(
        tokens, MAIN_Q_HEADS, 2, MAIN_DIM)[:, :, 1]
    source_k = flat[:, 2 * MAIN_Q_HEADS:2 * MAIN_Q_HEADS + MAIN_KV_HEADS]
    source_v = flat[:, 2 * MAIN_Q_HEADS + MAIN_KV_HEADS:]
    expected_main_q = _apply_rope(
        _rms_norm(source_q, main_q_weight), positions, cos_sin)
    expected_main_k = _apply_rope(
        _rms_norm(source_k, main_k_weight), positions, cos_sin)
    torch.testing.assert_close(main_q, expected_main_q, atol=2e-2, rtol=2e-2)
    assert torch.equal(gate, source_gate)
    for token, slot in enumerate(main_slots.tolist()):
        if slot < 0:
            continue
        row = main_cache[slot // MAIN_PAGE, slot % MAIN_PAGE, 0]
        torch.testing.assert_close(row[:MAIN_DIM], expected_main_k[token, 0],
                                   atol=2e-2, rtol=2e-2)
        assert torch.equal(row[MAIN_DIM:], source_v[token, 0])
