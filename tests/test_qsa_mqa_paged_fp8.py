# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Xe3P FP8 paged QSA scoring tests."""

import pytest
import torch

from deepklox import qsa_mqa_paged_fp8

# from .mha_test_utils import is_xe3

# pytestmark = pytest.mark.skipif(
#     not is_xe3(),
#     reason="FP8 paged QSA scoring requires an Xe3P/CRI build.",
# )


@pytest.mark.parametrize("page_size", [63, 64, 200, 416])
def test_qsa_mqa_paged_fp8_dynamic_page_size(page_size: int) -> None:
    """Check cache-page crossings independently of 64-column score tiles."""
    device = torch.device("xpu:0")
    torch.xpu.set_device(device)
    torch.manual_seed(42 + page_size)

    rows, heads, head_dim = 19, 4, 128
    num_columns = page_size + 13
    q = torch.randn(rows, heads, head_dim, device=device).to(
        torch.float8_e4m3fn
    )
    k_cache = torch.randn(6, page_size, 1, head_dim, device=device).to(
        torch.float8_e4m3fn
    )
    page_table = torch.tensor(
        [[4, 1], [3, 5]], dtype=torch.int32, device=device
    )
    token_to_req = torch.tensor(
        [0] * 7 + [1] * 12, dtype=torch.int32, device=device
    )
    query_base = 37
    query_start_loc = torch.tensor(
        [query_base, query_base + 7, query_base + rows],
        dtype=torch.int32,
        device=device,
    )
    visible = torch.tensor(
        [num_columns - (row * 17) % num_columns for row in range(rows)],
        dtype=torch.int32,
        device=device,
    )

    actual = qsa_mqa_paged_fp8(
        q,
        k_cache,
        page_table,
        query_start_loc,
        visible,
        12,
        num_columns,
        1.0,
    )

    q_ref = q.float().cpu().double()
    k_ref = k_cache.float().cpu().double()
    table_ref = page_table.cpu().long()
    request_ref = token_to_req.cpu().long()
    expected = torch.empty(rows, num_columns, dtype=torch.float64)
    for row in range(rows):
        logical_k = k_ref[table_ref[request_ref[row]]].reshape(-1, head_dim)
        dots = q_ref[row] @ logical_k[:num_columns].T
        expected[row] = dots.clamp_min_(0).sum(0)

    actual = actual.cpu().double()
    visible_cpu = visible.cpu()
    mask = torch.arange(num_columns)[None, :] < visible_cpu[:, None]
    torch.testing.assert_close(
        actual[mask], expected[mask], rtol=2e-4, atol=2e-3
    )


def test_qsa_mqa_paged_fp8_page416_crossing_block_store() -> None:
    """Exercise a fully visible 32+32 crossing with 16 uniform rows."""
    device = torch.device("xpu:0")
    torch.xpu.set_device(device)
    torch.manual_seed(416)

    rows, heads, head_dim = 16, 4, 128
    page_size, num_columns = 416, 832
    q = torch.randn(rows, heads, head_dim, device=device).to(
        torch.float8_e4m3fn
    )
    k_cache = torch.randn(4, page_size, 1, head_dim, device=device).to(
        torch.float8_e4m3fn
    )
    page_table = torch.tensor([[3, 1]], dtype=torch.int32, device=device)
    query_start_loc = torch.tensor(
        [0, rows], dtype=torch.int32, device=device
    )
    visible = torch.full(
        (rows,), num_columns, dtype=torch.int32, device=device
    )

    actual = qsa_mqa_paged_fp8(
        q, k_cache, page_table, query_start_loc, visible, rows,
        num_columns, 1.0
    )

    q_ref = q.float().cpu().double()
    k_ref = k_cache.float().cpu().double()
    logical_k = k_ref[page_table.cpu().long()[0]].reshape(-1, head_dim)
    expected = torch.empty(rows, num_columns, dtype=torch.float64)
    for row in range(rows):
        dots = q_ref[row] @ logical_k.T
        expected[row] = dots.clamp_min_(0).sum(0)

    torch.testing.assert_close(
        actual.cpu().double(), expected, rtol=2e-4, atol=2e-3
    )


@pytest.mark.parametrize(
    ("rows", "page_size", "num_columns", "score_divisor"),
    [
        (1, 64, 1, 1.0),
        (15, 64, 63, 128**0.5),
        (16, 64, 64, 0.5),
        (32, 400, 401, 128**0.5),
        (33, 400, 801, 0.25),
        (48, 416, 417, 128**0.5),
        (65, 416, 833, 4.0),
    ],
)
def test_qsa_mqa_paged_fp8_shape_and_visibility_edges(
    rows: int,
    page_size: int,
    num_columns: int,
    score_divisor: float,
) -> None:
    """Cover query-row tails and score/page boundary visibility values."""
    device = torch.device("xpu:0")
    torch.xpu.set_device(device)
    torch.manual_seed(rows * 1000 + page_size + num_columns)

    heads, head_dim = 4, 128
    table_width = (num_columns + page_size - 1) // page_size
    num_pages = table_width + 3
    q = torch.randn(rows, heads, head_dim, device=device).to(
        torch.float8_e4m3fn
    )
    k_cache = torch.randn(
        num_pages, page_size, 1, head_dim, device=device
    ).to(torch.float8_e4m3fn)
    permutation = torch.randperm(num_pages, device=device, dtype=torch.int64)
    page_table = permutation[:table_width].to(torch.int32).view(1, -1)
    query_start_loc = torch.tensor(
        [0, rows], dtype=torch.int32, device=device
    )

    # Include zero visibility and values immediately around 64-column and
    # cache-page boundaries. Remaining rows use a deterministic ragged suffix.
    edge_values = [
        0,
        1,
        63,
        64,
        65,
        page_size - 1,
        page_size,
        page_size + 1,
        num_columns,
    ]
    visible_cpu = torch.tensor(
        [
            min(num_columns, max(0, edge_values[row % len(edge_values)]))
            if row < len(edge_values)
            else (row * 37 + 11) % (num_columns + 1)
            for row in range(rows)
        ],
        dtype=torch.int32,
    )
    visible = visible_cpu.to(device)

    actual = qsa_mqa_paged_fp8(
        q,
        k_cache,
        page_table,
        query_start_loc,
        visible,
        rows,
        num_columns,
        score_divisor,
    ).cpu().double()

    q_ref = q.float().cpu().double()
    k_ref = k_cache.float().cpu().double()
    logical_k = k_ref[page_table.cpu().long()[0]].reshape(-1, head_dim)
    expected = torch.empty(rows, num_columns, dtype=torch.float64)
    for row in range(rows):
        dots = q_ref[row] @ logical_k[:num_columns].T
        expected[row] = dots.clamp_min_(0).sum(0) / score_divisor

    mask = torch.arange(num_columns)[None, :] < visible_cpu[:, None]
    torch.testing.assert_close(
        actual[mask], expected[mask], rtol=2e-4, atol=2e-3
    )


def test_qsa_mqa_paged_fp8_relu_before_head_sum() -> None:
    """Verify per-head ReLU and the unscaled NVIDIA-compatible default."""
    device = torch.device("xpu:0")
    torch.xpu.set_device(device)

    q = torch.zeros(1, 4, 128, dtype=torch.float8_e4m3fn, device=device)
    k_cache = torch.zeros(
        1, 64, 1, 128, dtype=torch.float8_e4m3fn, device=device
    )
    q_values = torch.tensor(
        [1.0, -2.0, 3.0, -4.0], dtype=torch.float8_e4m3fn, device=device
    )
    q[:, :, 0] = q_values
    k_cache[:, :, :, 0] = 1.0
    page_table = torch.zeros(1, 1, dtype=torch.int32, device=device)
    query_start_loc = torch.tensor([0, 1], dtype=torch.int32, device=device)
    visible = torch.full((1,), 64, dtype=torch.int32, device=device)

    actual = qsa_mqa_paged_fp8(
        q, k_cache, page_table, query_start_loc, visible, 1, 64, 1.0
    )
    expected = torch.full((1, 64), 4.0, dtype=torch.float32, device=device)
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)

    actual_default = qsa_mqa_paged_fp8(
        q, k_cache, page_table, query_start_loc, visible, 1, 64
    )
    torch.testing.assert_close(actual_default, expected, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("page_size", [64, 208, 272, 416])
def test_qsa_mqa_paged_fp8_padded_stride(page_size: int) -> None:
    """Verify padded k_cache.stride(0) (e.g. vLLM V1 page_size_padded) across
    both specialized (64/208/416) and generic (272) page sizes."""
    device = torch.device("xpu:0")
    torch.xpu.set_device(device)
    torch.manual_seed(42 + page_size)

    rows, head_dim, num_pages = 20, 128, 8
    padded_stride = (page_size + 64) * head_dim  # 64-byte aligned, > page_size * 128
    q = torch.randn(rows, 4, head_dim, dtype=torch.bfloat16, device=device).to(
        torch.float8_e4m3fn
    )
    k_src = torch.randn(
        num_pages, page_size, 1, head_dim, dtype=torch.bfloat16, device=device
    ).to(torch.float8_e4m3fn)
    buf = torch.zeros(num_pages, padded_stride, dtype=torch.float8_e4m3fn, device=device)
    k_padded = buf[:, : page_size * head_dim].view(num_pages, page_size, 1, head_dim)
    k_padded.copy_(k_src)
    assert k_padded.stride(0) == padded_stride

    page_table = torch.tensor([[5, 2]], dtype=torch.int32, device=device)
    query_start_loc = torch.tensor([0, rows], dtype=torch.int32, device=device)
    num_columns = page_size * 2
    visible_cpu = torch.tensor(
        [min(num_columns, (r + 1) * (page_size // 5 + 1)) for r in range(rows)],
        dtype=torch.int32,
    )
    visible = visible_cpu.to(device)
    score_divisor = 128.0 ** 0.5

    actual = qsa_mqa_paged_fp8(
        q, k_padded, page_table, query_start_loc, visible, rows, num_columns, score_divisor
    ).cpu().double()

    q_ref = q.float().cpu().double()
    k_ref = k_src.float().cpu().double()
    logical_k = k_ref[page_table.cpu().long()[0]].reshape(-1, head_dim)
    expected = torch.empty(rows, num_columns, dtype=torch.float64)
    for row in range(rows):
        dots = q_ref[row] @ logical_k[:num_columns].T
        expected[row] = dots.clamp_min_(0).sum(0) / score_divisor

    mask = torch.arange(num_columns)[None, :] < visible_cpu[:, None]
    torch.testing.assert_close(actual[mask], expected[mask], rtol=2e-4, atol=2e-3)


def test_qsa_mqa_paged_fp8_misaligned_stride_rejected() -> None:
    """Block2D surface rebasing requires 64-byte aligned page strides."""
    device = torch.device("xpu:0")
    torch.xpu.set_device(device)
    page_size, head_dim, num_pages = 64, 128, 2
    bad_stride = page_size * head_dim + 16  # 16-byte aligned, NOT 64-byte aligned
    buf = torch.zeros(num_pages, bad_stride, dtype=torch.float8_e4m3fn, device=device)
    k_bad = buf[:, : page_size * head_dim].view(num_pages, page_size, 1, head_dim)
    q = torch.zeros(1, 4, head_dim, dtype=torch.float8_e4m3fn, device=device)
    pt = torch.zeros(1, 1, dtype=torch.int32, device=device)
    qsl = torch.tensor([0, 1], dtype=torch.int32, device=device)
    vis = torch.tensor([64], dtype=torch.int32, device=device)
    with pytest.raises(RuntimeError, match="64-byte aligned"):
        qsa_mqa_paged_fp8(q, k_bad, pt, qsl, vis, 1, 64, 1.0)


@pytest.mark.skipif(
    __import__("os").getenv("DEEPKLOX_RUN_LARGE_QSA_TEST") != "1",
    reason="Opt-in large allocation (~2.7 GiB) test; set DEEPKLOX_RUN_LARGE_QSA_TEST=1",
)
def test_qsa_mqa_paged_fp8_large_cache_over_24bit() -> None:
    """Verify >= 2^24 total cache rows and > 2^31 FP8 element offset."""
    device = torch.device("xpu:0")
    torch.xpu.set_device(device)
    torch.manual_seed(0)

    page_size, head_dim, num_pages = 17408, 128, 1200  # 20.89M rows > 2^24
    k_cache = torch.empty(
        num_pages, page_size, 1, head_dim, dtype=torch.float8_e4m3fn, device=device
    )
    p_idx = 1100  # byte offset = 1100 * 17408 * 128 = 2.45B > 2^31
    k_page = torch.randn(
        1, page_size, 1, head_dim, dtype=torch.bfloat16, device=device
    ).to(torch.float8_e4m3fn)
    k_cache[p_idx].copy_(k_page[0])

    q = torch.randn(16, 4, head_dim, dtype=torch.bfloat16, device=device).to(
        torch.float8_e4m3fn
    )
    pt = torch.tensor([[p_idx]], dtype=torch.int32, device=device)
    qsl = torch.tensor([0, 16], dtype=torch.int32, device=device)
    vis = torch.full((16,), 128, dtype=torch.int32, device=device)
    score_divisor = 128.0 ** 0.5

    actual = qsa_mqa_paged_fp8(
        q, k_cache, pt, qsl, vis, 16, 256, score_divisor
    )[:, :128].cpu().double()
    q_ref = q.float().cpu().double()
    k_ref = k_page[0, :128, 0, :].float().cpu().double()
    expected = torch.empty(16, 128, dtype=torch.float64)
    for row in range(16):
        expected[row] = (q_ref[row] @ k_ref.T).clamp_min_(0).sum(0) / score_divisor
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-3)


def test_qsa_mqa_paged_fp8_oversized_page_size_rejected() -> None:
    """Single-page Block2D surface height must be < 2^24."""
    device = torch.device("xpu:0")
    torch.xpu.set_device(device)
    head_dim = 128
    bad_page_size = 1 << 24
    # Empty cache exposes oversized page_size without huge storage.
    k_bad = torch.empty(0, bad_page_size, 1, head_dim, dtype=torch.float8_e4m3fn, device=device)
    q = torch.zeros(1, 4, head_dim, dtype=torch.float8_e4m3fn, device=device)
    pt = torch.zeros(1, 1, dtype=torch.int32, device=device)
    qsl = torch.tensor([0, 1], dtype=torch.int32, device=device)
    vis = torch.tensor([1], dtype=torch.int32, device=device)
    with pytest.raises(RuntimeError, match="24-bit Block2D"):
        qsa_mqa_paged_fp8(q, k_bad, pt, qsl, vis, 1, 1, 1.0)


def test_qsa_mqa_paged_fp8_padded_xpu_graph_replay() -> None:
    """Verify padded fallback under XPUGraph capture/replay when page_table and
    k_cache contents mutate between replays."""
    device = torch.device("xpu:0")
    torch.xpu.set_device(device)
    torch.manual_seed(7)

    page_size, head_dim, num_pages = 272, 128, 8
    rows, num_columns = 16, page_size * 2
    padded_stride = (page_size + 64) * head_dim

    q = torch.randn(rows, 4, head_dim, dtype=torch.bfloat16, device=device).to(
        torch.float8_e4m3fn
    )
    buf = torch.zeros(num_pages, padded_stride, dtype=torch.float8_e4m3fn, device=device)
    k_padded = buf[:, : page_size * head_dim].view(num_pages, page_size, 1, head_dim)
    k_src1 = torch.randn(
        num_pages, page_size, 1, head_dim, dtype=torch.bfloat16, device=device
    ).to(torch.float8_e4m3fn)
    k_padded.copy_(k_src1)

    page_table = torch.tensor([[1, 4]], dtype=torch.int32, device=device)
    query_start_loc = torch.tensor([0, rows], dtype=torch.int32, device=device)
    visible = torch.full((rows,), 400, dtype=torch.int32, device=device)
    score_divisor = 128.0 ** 0.5

    # Warmup before capture
    _ = qsa_mqa_paged_fp8(
        q, k_padded, page_table, query_start_loc, visible, rows, num_columns, score_divisor
    )
    torch.xpu.synchronize()

    g = torch.xpu.XPUGraph()
    with torch.xpu.graph(g):
        out = qsa_mqa_paged_fp8(
            q, k_padded, page_table, query_start_loc, visible, rows, num_columns, score_divisor
        )
    torch.xpu.synchronize()

    # Mutate both page_table and k_cache contents before replay
    k_src2 = torch.randn(
        num_pages, page_size, 1, head_dim, dtype=torch.bfloat16, device=device
    ).to(torch.float8_e4m3fn)
    k_padded.copy_(k_src2)
    page_table.copy_(torch.tensor([[6, 2]], dtype=torch.int32, device=device))

    g.replay()
    torch.xpu.synchronize()

    actual = out[:, :400].cpu().double()
    q_ref = q.float().cpu().double()
    logical_k = k_src2.float().cpu().double()[page_table.cpu().long()[0]].reshape(-1, head_dim)
    expected = torch.empty(rows, 400, dtype=torch.float64)
    for row in range(rows):
        expected[row] = (q_ref[row] @ logical_k[:400].T).clamp_min_(0).sum(0) / score_divisor
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-3)


@pytest.mark.parametrize("page_size", [64, 272, 416])
def test_qsa_mqa_paged_fp8_mixed_decode_prefill_compact(page_size: int):
    """Verify compact row-tile dispatch on mixed decode+prefill batches,
    including empty requests and a non-zero query_start_loc base."""
    device = torch.device("xpu")
    torch.manual_seed(123 + page_size)
    head_dim = 128
    # 19 decode requests (4 rows) + 1 empty request (0 rows) + 1 prefill request (513 rows)
    q_lens = [4] * 19 + [0, 513]
    num_requests = len(q_lens)
    rows = sum(q_lens)
    max_query_len = max(q_lens)
    num_columns = 1024
    pt_width = (num_columns + page_size - 1) // page_size
    num_pages = pt_width * num_requests

    q = torch.randn(rows, 4, head_dim, dtype=torch.bfloat16, device=device).to(
        torch.float8_e4m3fn
    )
    k_cache = torch.randn(
        num_pages, page_size, 1, head_dim, dtype=torch.bfloat16, device=device
    ).to(torch.float8_e4m3fn)
    page_table = torch.arange(
        num_pages, dtype=torch.int32, device=device
    ).reshape(num_requests, pt_width)
    query_base = 17
    cu = [query_base]
    for l in q_lens:
        cu.append(cu[-1] + l)
    query_start_loc = torch.tensor(cu, dtype=torch.int32, device=device)
    visible = torch.full((rows,), num_columns, dtype=torch.int32, device=device)
    visible[-513:] = torch.linspace(400, num_columns, 513, dtype=torch.int32, device=device)
    score_divisor = 128.0 ** 0.5

    out = qsa_mqa_paged_fp8(
        q, k_cache, page_table, query_start_loc, visible, max_query_len, num_columns, score_divisor
    )
    torch.xpu.synchronize()

    # Check decode rows and sampled prefill rows against FP64 reference
    q_ref = q.float().cpu().double()
    k_ref = k_cache.float().cpu().double()
    pt_cpu = page_table.cpu().long()
    vis_cpu = visible.cpu().tolist()
    check_reqs = [0, 7, 18, 20]
    for req in check_reqs:
        s = cu[req] - query_base
        e = cu[req + 1] - query_base
        logical_k = k_ref[pt_cpu[req]].reshape(-1, head_dim)
        sample_rows = list(range(s, e)) if (e - s) <= 8 else [s, s + 15, s + 16, s + 250, e - 1]
        for r in sample_rows:
            v = vis_cpu[r]
            expected = (q_ref[r] @ logical_k[:v].T).clamp_min_(0).sum(0) / score_divisor
            actual = out[r, :v].cpu().double()
            torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-3)


@pytest.mark.parametrize("page_size", [64, 272, 416])
@pytest.mark.parametrize("num_columns", [515, 3500, 3501, 3502])
def test_qsa_mqa_paged_fp8_unaligned_num_columns_padded_output_stride(
    page_size: int, num_columns: int
) -> None:
    """Verify non-16-aligned num_columns pads logits.stride(0) to 64B (16 FP32)
    while returning exact shape (rows, num_columns) and accurate values."""
    device = torch.device("xpu:0")
    torch.xpu.set_device(device)
    torch.manual_seed(page_size * 10000 + num_columns)

    rows, head_dim = 20, 128
    padded_columns = (num_columns + 15) & ~15
    pt_width = (padded_columns + page_size - 1) // page_size
    num_pages = pt_width + 2
    padded_stride = (page_size + 64) * head_dim

    q = torch.randn(rows, 4, head_dim, dtype=torch.bfloat16, device=device).to(
        torch.float8_e4m3fn
    )
    k_src = torch.randn(
        num_pages, page_size, 1, head_dim, dtype=torch.bfloat16, device=device
    ).to(torch.float8_e4m3fn)
    buf = torch.zeros(num_pages, padded_stride, dtype=torch.float8_e4m3fn, device=device)
    k_padded = buf[:, : page_size * head_dim].view(num_pages, page_size, 1, head_dim)
    k_padded.copy_(k_src)

    page_table = torch.randperm(num_pages, device=device)[:pt_width].to(torch.int32).view(1, -1)
    query_start_loc = torch.tensor([0, rows], dtype=torch.int32, device=device)
    # Keep the first 16-row tile fully visible so Block2D stores execute on
    # aligned 64-col tiles with the padded output pitch; retain partial
    # visibility on the trailing 4 rows to cover masked scalar stores too.
    visible_cpu = torch.full((rows,), num_columns, dtype=torch.int32)
    visible_cpu[16:] = torch.tensor(
        [17, 63, 64, num_columns - 1], dtype=torch.int32
    )
    visible = visible_cpu.to(device)
    score_divisor = 128.0 ** 0.5

    actual = qsa_mqa_paged_fp8(
        q, k_padded, page_table, query_start_loc, visible, rows, num_columns, score_divisor
    )
    assert actual.shape == (rows, num_columns)
    assert actual.stride(0) % 16 == 0
    assert actual.stride(0) == padded_columns
    assert actual.stride(1) == 1

    # Bitwise match against calling with 16-aligned padded_columns and slicing
    aligned_ref = qsa_mqa_paged_fp8(
        q, k_padded, page_table, query_start_loc, visible, rows, padded_columns, score_divisor
    )
    mask_xpu = torch.arange(num_columns, device=device)[None, :] < visible[:, None]
    torch.testing.assert_close(
        actual[mask_xpu], aligned_ref[:, :num_columns][mask_xpu], rtol=0.0, atol=0.0
    )

    # Accuracy vs FP64 reference
    q_ref = q.float().cpu().double()
    k_ref = k_src.float().cpu().double()
    logical_k = k_ref[page_table.cpu().long()[0]].reshape(-1, head_dim)
    expected = torch.empty(rows, num_columns, dtype=torch.float64)
    for row in range(rows):
        dots = q_ref[row] @ logical_k[:num_columns].T
        expected[row] = dots.clamp_min_(0).sum(0) / score_divisor

    mask = torch.arange(num_columns)[None, :] < visible_cpu[:, None]
    torch.testing.assert_close(
        actual.cpu().double()[mask], expected[mask], rtol=2e-4, atol=2e-3
    )


def test_qsa_mqa_paged_fp8_compact_dispatch_xpu_graph_replay() -> None:
    """Capture and replay compact dispatch inside an XPUGraph, mutating
    query_start_loc in place while preserving shapes and max_query_len, with an
    unaligned output width to also cover narrowed padded-pitch allocation."""
    device = torch.device("xpu:0")
    torch.xpu.set_device(device)
    torch.manual_seed(2026)

    page_size = 272
    head_dim = 128
    num_columns = 515  # unaligned (% 16 == 3)
    padded_columns = (num_columns + 15) & ~15
    q_lens_cap = [4] * 19 + [257]
    q_lens_rep = [4] * 3 + [257] + [4] * 16  # same rows, num_requests, max_query_len
    num_requests = len(q_lens_cap)
    rows = sum(q_lens_cap)
    max_query_len = max(q_lens_cap)
    pt_width = (num_columns + page_size - 1) // page_size
    num_pages = pt_width * num_requests
    padded_stride = (page_size + 64) * head_dim

    q = torch.randn(rows, 4, head_dim, dtype=torch.bfloat16, device=device).to(
        torch.float8_e4m3fn
    )
    k_src = torch.randn(
        num_pages, page_size, 1, head_dim, dtype=torch.bfloat16, device=device
    ).to(torch.float8_e4m3fn)
    buf = torch.zeros(num_pages, padded_stride, dtype=torch.float8_e4m3fn, device=device)
    k_padded = buf[:, : page_size * head_dim].view(num_pages, page_size, 1, head_dim)
    k_padded.copy_(k_src)
    page_table = torch.arange(num_pages, dtype=torch.int32, device=device).reshape(
        num_requests, pt_width
    )

    def make_qsl(lens):
        cu = [0]
        for l in lens:
            cu.append(cu[-1] + l)
        return cu

    cu_cap = make_qsl(q_lens_cap)
    cu_rep = make_qsl(q_lens_rep)
    query_start_loc = torch.tensor(cu_cap, dtype=torch.int32, device=device)
    visible = torch.full((rows,), num_columns, dtype=torch.int32, device=device)
    score_divisor = 128.0 ** 0.5

    # Warmup before capture
    _ = qsa_mqa_paged_fp8(
        q, k_padded, page_table, query_start_loc, visible, max_query_len, num_columns, score_divisor
    )
    torch.xpu.synchronize()

    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        out_graph = qsa_mqa_paged_fp8(
            q,
            k_padded,
            page_table,
            query_start_loc,
            visible,
            max_query_len,
            num_columns,
            score_divisor,
        )
    assert out_graph.shape == (rows, num_columns)
    assert out_graph.stride(0) == padded_columns

    # Mutate query_start_loc in place and replay
    query_start_loc.copy_(torch.tensor(cu_rep, dtype=torch.int32, device=device))
    graph.replay()
    torch.xpu.synchronize()

    # Verify replayed output against independent FP64 reference
    q_ref = q.float().cpu().double()
    k_ref = k_src.float().cpu().double()
    pt_cpu = page_table.cpu().long()
    for req in [0, 3, 4, 19]:
        s, e = cu_rep[req], cu_rep[req + 1]
        logical_k = k_ref[pt_cpu[req]].reshape(-1, head_dim)
        sample_rows = list(range(s, e)) if (e - s) <= 8 else [s, s + 15, s + 16, s + 128, e - 1]
        for r in sample_rows:
            expected = (q_ref[r] @ logical_k[:num_columns].T).clamp_min_(0).sum(0) / score_divisor
            torch.testing.assert_close(
                out_graph[r, :num_columns].cpu().double(), expected, rtol=2e-4, atol=2e-3
            )


def test_qsa_mqa_paged_fp8_compact_large_batch() -> None:
    """Verify O(1) compact tile map across >16 requests (multi-iteration subgroup scan)."""
    device = torch.device("xpu:0")
    torch.xpu.set_device(device)
    torch.manual_seed(2027)

    page_size = 64
    head_dim = 128
    num_columns = 131
    q_lens = [33] + [16] * 511
    num_requests = len(q_lens)
    rows = sum(q_lens)
    max_query_len = max(q_lens)
    pt_width = (num_columns + page_size - 1) // page_size
    num_pages = 32

    q = torch.randn(rows, 4, head_dim, dtype=torch.bfloat16, device=device).to(
        torch.float8_e4m3fn
    )
    k_cache = torch.randn(
        num_pages, page_size, 1, head_dim, dtype=torch.bfloat16, device=device
    ).to(torch.float8_e4m3fn)
    page_table = (
        torch.arange(num_requests * pt_width, dtype=torch.int32, device=device) % num_pages
    ).reshape(num_requests, pt_width)
    cu = [0]
    for l in q_lens:
        cu.append(cu[-1] + l)
    query_start_loc = torch.tensor(cu, dtype=torch.int32, device=device)
    visible = torch.full((rows,), num_columns, dtype=torch.int32, device=device)
    score_divisor = 128.0 ** 0.5

    out = qsa_mqa_paged_fp8(
        q, k_cache, page_table, query_start_loc, visible, max_query_len, num_columns, score_divisor
    )
    torch.xpu.synchronize()

    q_ref = q.float().cpu().double()
    k_ref = k_cache.float().cpu().double()
    pt_cpu = page_table.cpu().long()
    for req in [0, 1, 15, 16, 17, 255, 511]:
        s, e = cu[req], cu[req + 1]
        logical_k = k_ref[pt_cpu[req]].reshape(-1, head_dim)
        for r in (s, e - 1):
            expected = (q_ref[r] @ logical_k[:num_columns].T).clamp_min_(0).sum(0) / score_divisor
            torch.testing.assert_close(
                out[r, :num_columns].cpu().double(), expected, rtol=2e-4, atol=2e-3
            )
