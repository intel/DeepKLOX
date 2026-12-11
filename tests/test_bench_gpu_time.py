# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for ``benchmarks.utils.bench_gpu_time`` (XPU)."""

import statistics

import pytest
import torch

from benchmarks.utils import (
    _calculate_storage_bytes,
    _clone_structure,
    _create_rotated_buffer_copies,
    _storage_span_numel,
    bench_gpu_time,
    bench_gpu_time_with_xpugraph,
    calculate_rotation_count,
    get_flush_buffer,
    get_l2_cache_size,
)

pytestmark = pytest.mark.skipif(not torch.xpu.is_available(), reason="XPU required")


def _add(a, out):
    torch.add(a, 1, out=out)


def _median_us(times_ms):
    return statistics.median(times_ms) * 1e3


@pytest.fixture(scope="module")
def l2():
    return get_l2_cache_size()


def test_l2_size_and_flush_buffer(l2):
    assert l2 >= 1 << 20
    buf = get_flush_buffer()
    assert buf.dtype == torch.float32
    assert buf.numel() * 4 >= 2 * l2
    assert get_flush_buffer() is buf  # one allocation per device


def test_returns_per_iteration_ms(l2):
    x = torch.randn(l2 // 4, device="xpu")
    y = torch.empty_like(x)
    t = bench_gpu_time(_add, input_args=(x, y), dry_run_iters=2, repeat_iters=7)
    assert len(t) == 7 and all(v > 0 for v in t)
    # time-derived counts: at least one iteration, all positive
    t = bench_gpu_time(_add, input_args=(x, y), dry_run_time_ms=5, repeat_time_ms=20)
    assert len(t) >= 1 and all(v > 0 for v in t)


def test_time_derived_count_excludes_flush(l2):
    """The 5-call estimate must not include the L2 sweep. GPU-bound kernel (4x L2):
    the sweep (2x L2) would inflate the estimate by ~1/3. Read the estimate back
    and compare it with the timed calls themselves. Needs a quiet device: on a
    contended one the event time carries queue stalls the profiler span does not,
    and the check is skipped rather than loosened."""
    from benchmarks.utils import _estimate_call_ms, _flush_closure

    x = torch.randn(4 * l2 // 4, device="xpu")
    y = torch.empty_like(x)
    call = lambda: _add(x, y)  # noqa: E731
    flush = _flush_closure(True, "dirty", x.device)
    t = bench_gpu_time(_add, input_args=(x, y), repeat_iters=40)
    span = bench_gpu_time(
        _add, input_args=(x, y), repeat_iters=20, enable_profiler=True
    )
    if statistics.mean(t) > 1.2 * statistics.median(span):
        pytest.skip("device is contended (event time >> kernel span)")
    est = statistics.median(_estimate_call_ms(call, flush, max) for _ in range(5))
    assert est / statistics.mean(t) < 1.15, (est, statistics.mean(t))


def test_closure_call_convention(l2):
    x = torch.randn(l2 // 4, device="xpu")
    y = torch.empty_like(x)
    t = bench_gpu_time(lambda: _add(x, y), repeat_iters=5)
    assert len(t) == 5


def test_cold_slower_than_hot_for_l2_resident_kernel(l2):
    """Footprint half an L2: hot replays hit L2, cold must go to memory."""
    n = l2 // 4 // 4  # read n*4 + write n*4 = L2 / 2
    x = torch.randn(n, device="xpu")
    y = torch.empty_like(x)
    cold = _median_us(
        bench_gpu_time(_add, input_args=(x, y), enable_profiler=True, repeat_iters=40)
    )
    hot = _median_us(
        bench_gpu_time(
            _add,
            input_args=(x, y),
            enable_profiler=True,
            repeat_iters=40,
            cold_l2_cache=False,
        )
    )
    assert cold > hot * 1.3, (cold, hot)


def test_dirty_differs_from_clean_for_l2_resident_kernel(l2):
    """With dirty residue the kernel's misses pay write-back; with clean residue they don't."""
    n = l2 // 4 // 4
    x = torch.randn(n, device="xpu")
    y = torch.empty_like(x)
    kw = dict(input_args=(x, y), enable_profiler=True, repeat_iters=40)
    dirty = _median_us(bench_gpu_time(_add, l2_flush_mode="dirty", **kw))
    clean = _median_us(bench_gpu_time(_add, l2_flush_mode="clean", **kw))
    assert dirty > clean * 1.1, (dirty, clean)


def test_dirty_matches_triton_do_bench(l2):
    triton_testing = pytest.importorskip("triton.testing")
    x = torch.randn(2 * l2 // 4, device="xpu")
    y = torch.empty_like(x)
    ours = _median_us(bench_gpu_time(_add, input_args=(x, y), repeat_iters=60))
    ref = triton_testing.do_bench(lambda: _add(x, y), return_mode="median") * 1e3
    assert abs(ours - ref) / ref < 0.1, (ours, ref)


def test_profiler_path_matches_event_path_for_long_kernel(l2):
    x = torch.randn(4 * l2 // 4, device="xpu")
    y = torch.empty_like(x)
    ev = _median_us(bench_gpu_time(_add, input_args=(x, y), repeat_iters=30))
    pr = _median_us(
        bench_gpu_time(_add, input_args=(x, y), repeat_iters=30, enable_profiler=True)
    )
    assert abs(ev - pr) / ev < 0.1, (ev, pr)


def test_profiler_kernel_names_filter(l2):
    x = torch.randn(l2 // 4, device="xpu")
    y = torch.empty_like(x)
    acc = torch.empty((), device="xpu")

    def two_kernels(a, out, s):
        torch.add(a, 1, out=out)  # elementwise kernel
        torch.sum(out, dim=0, out=s)  # reduce kernel

    kw = dict(input_args=(x, y, acc), enable_profiler=True, repeat_iters=20)
    both = _median_us(bench_gpu_time(two_kernels, **kw))
    # torch 2.9 names it ReduceKernel<...>, 2.16 reduce_kernel<...>; either matches
    reduce_only = _median_us(
        bench_gpu_time(
            two_kernels, kernel_names=["ReduceKernel<", "reduce_kernel<"], **kw
        )
    )
    assert reduce_only < both * 0.8, (reduce_only, both)
    with pytest.raises(RuntimeError, match="no XPU kernel"):
        bench_gpu_time(
            two_kernels,
            input_args=(x, y, acc),
            enable_profiler=True,
            repeat_iters=3,
            kernel_names=["NoSuchKernel"],
        )


def test_invalid_flush_mode(l2):
    x = torch.randn(1 << 16, device="xpu")
    with pytest.raises(ValueError):
        bench_gpu_time(
            lambda a: a.add_(1), input_args=(x,), l2_flush_mode="hot", repeat_iters=2
        )


def test_kernel_names_without_profiler_warns(l2):
    x = torch.randn(1 << 16, device="xpu")
    with pytest.warns(UserWarning, match="kernel_names"):
        bench_gpu_time(
            lambda a: a.add_(1), input_args=(x,), kernel_names=["x"], repeat_iters=2
        )


def test_rotation_count(l2):
    assert calculate_rotation_count([torch.empty(6 * l2 // 4, device="xpu")]) == 1
    n = calculate_rotation_count([torch.empty(1 << 18, device="xpu")])  # 1 MiB
    assert n >= 2
    assert calculate_rotation_count([]) == 1


def test_clone_structure_preserves_strides_and_scalars():
    v = torch.randn(64, 64, device="xpu").t()
    args, kwargs = _create_rotated_buffer_copies((v, 3), {"k": v, "flag": True}, 3)[2]
    assert (
        args[0] is not v and args[0].stride() == v.stride() and torch.equal(args[0], v)
    )
    assert args[1] == 3 and kwargs["flag"] is True
    assert args[0] is kwargs["k"]  # one tensor passed twice stays one buffer
    assert _clone_structure(torch.zeros(2), {}) is not None  # CPU tensor passes through
    copies = _create_rotated_buffer_copies((v,), {}, 2)
    assert copies[0][0][0] is v  # copy 0 is the caller's own tensor


def test_clone_structure_handles_expanded_and_strided_views():
    base = torch.randn(1024, 1024, device="xpu")
    col = base[:, :1]  # [1024, 1], stride (1024, 1): 4 KiB logical, 4 MiB span
    exp = torch.randn(1, 8, device="xpu").expand(16, 8)  # zero stride
    (c, e), _ = _create_rotated_buffer_copies((col, exp), {}, 2)[1]
    assert c.stride() == col.stride() and torch.equal(c, col)
    assert e.stride() == exp.stride() and torch.equal(e, exp)
    assert _storage_span_numel(col) == 1023 * 1024 + 1
    assert _storage_span_numel(exp) == 8
    assert _calculate_storage_bytes([col]) == 4 * (1023 * 1024 + 1)


def test_timer_lives_in_the_checkout_not_the_build():
    """The regression A/B driver runs this checkout's benchmarks against several
    deepklox builds; the timer must come from the checkout so both arms use one."""
    import benchmarks.utils as bu

    assert bu.bench_gpu_time.__module__ == "benchmarks.utils"


def _graph_supported():
    # Evaluated at import by the skipif below, before the module-level XPU skip.
    if not torch.xpu.is_available() or not hasattr(torch.xpu, "XPUGraph"):
        return False
    x = torch.ones(1024, device="xpu")
    try:
        g = torch.xpu.XPUGraph()
        with torch.xpu.graph(g):
            x.add_(1)
        g.replay()
        torch.xpu.synchronize()
        return True
    except RuntimeError:
        return False


@pytest.mark.skipif(
    not _graph_supported(), reason="XPUGraph capture unsupported on this device/driver"
)
def test_graph_path(l2):
    x = torch.randn(l2 // 4 // 4, device="xpu")
    y = torch.empty_like(x)
    t = bench_gpu_time(
        _add,
        input_args=(x, y),
        use_xpu_graph=True,
        repeat_iters=5,
        num_iters_within_graph=4,
    )
    assert len(t) == 5 and all(v > 0 for v in t)
    with pytest.warns(UserWarning, match="no XPU tensors"):
        bench_gpu_time_with_xpugraph(lambda: _add(x, y), repeat_iters=2)
    with pytest.warns(UserWarning, match="l2_flush_mode is ignored"):
        bench_gpu_time(
            _add,
            input_args=(x, y),
            use_xpu_graph=True,
            l2_flush_mode="clean",
            repeat_iters=2,
        )


@pytest.mark.skipif(
    not _graph_supported(), reason="XPUGraph capture unsupported on this device/driver"
)
def test_graph_path_captures_whole_rotation_cycle(l2):
    """An L2-resident footprint needs n > num_iters_within_graph copies. The capture
    must cover all n, or replays reuse the first few and time a warm cache."""
    x = torch.randn(l2 // 4 // 8, device="xpu")  # 1/8 L2 -> ~41 copies
    y = torch.empty_like(x)
    n = calculate_rotation_count([x, y])
    assert n > 4
    kw = dict(input_args=(x, y), use_xpu_graph=True, repeat_iters=10)
    cold_small = _median_us(bench_gpu_time(_add, num_iters_within_graph=4, **kw))
    cold_full = _median_us(bench_gpu_time(_add, num_iters_within_graph=n, **kw))
    hot = _median_us(bench_gpu_time(_add, cold_l2_cache=False, **kw))
    # per-call time is normalized by the captured count, so both are the same cold
    assert abs(cold_small - cold_full) / cold_full < 0.15, (cold_small, cold_full)
    assert cold_full > hot * 1.1, (cold_full, hot)


@pytest.mark.skipif(_graph_supported(), reason="only meaningful where capture fails")
def test_graph_path_unsupported_raises_with_hint(l2):
    x = torch.randn(1 << 16, device="xpu")
    with pytest.raises(RuntimeError, match="XPUGraph (capture|is not available)"):
        bench_gpu_time(
            lambda a: a.add_(1), input_args=(x,), use_xpu_graph=True, repeat_iters=2
        )


def test_graph_path_missing_api_raises_with_hint(monkeypatch, l2):
    monkeypatch.delattr(torch.xpu, "XPUGraph", raising=False)
    test_graph_path_unsupported_raises_with_hint(l2)
