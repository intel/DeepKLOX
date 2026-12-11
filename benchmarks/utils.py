# Copyright (c) 2023 by FlashInfer team.
# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
# Adapted from flashinfer/testing/utils.py (https://github.com/flashinfer-ai/flashinfer);
# modified by Intel to port the timing API to XPU. See third-party-programs.txt.
"""Timing API and CLI glue for the DeepKLOX kernel benchmarks.

``bench_gpu_time`` has the signature and semantics of FlashInfer's
``flashinfer.testing.bench_gpu_time``; this module is the port of
``flashinfer/testing/utils.py`` to XPU plus the options every script shares.
It lives with the benchmarks, not in the ``deepklox`` package, so the regression
A/B driver (``benchmarks/regression/run.py``) times every build under test with
this one copy. Rules and rationale: ``docs/benchmarking.md``.

Timing backends, one calling convention, one cold-L2 rule set:

``bench_gpu_time_with_xpu_event``  -- ``torch.xpu.Event`` pair around each call
                                      (FlashInfer ``bench_gpu_time_with_cuda_event``).
``bench_gpu_time_with_profiler``   -- device-side span of the kernels each call launches,
                                      from one ``torch.profiler`` session
                                      (FlashInfer ``bench_gpu_time_with_cupti``).
``bench_gpu_time_with_xpugraph``   -- ``torch.xpu.XPUGraph`` replay of several calls
                                      (FlashInfer ``bench_gpu_time_with_cudagraph``).

``bench_gpu_time`` dispatches between them. All return per-iteration times in ms.

Cold L2 (``cold_l2_cache=True``, the default): the event and profiler paths sweep a
buffer of twice the device L2 by default before every call, dry runs included; the graph path
rotates cloned copies of the tensors in ``input_args`` / ``input_kwargs`` instead,
because a flush cannot sit inside a replayed graph. The sweep is outside the timed
region. Dirty lines of the call's own output that are still in L2 when it ends are
written back by the next sweep, also outside the timed region.

CLI glue: ``add_bench_args(parser)`` registers ``--warmup --iters --l2-flush --timer
--hot-l2``; ``bench_kwargs(args, **overrides)`` maps them onto ``bench_gpu_time``'s
keywords, so a script times with ``bench_gpu_time(fn, **bench_kwargs(args))``.
"""

from __future__ import annotations

import argparse
import inspect
import math
import os
import time
import warnings
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

os.environ.setdefault(
    "KINETO_LOG_LEVEL", "6"
)  # silence kineto/PTI chatter before torch loads it

import torch

__all__ = [
    "add_bench_args",
    "bench_gpu_time",
    "bench_gpu_time_with_profiler",
    "bench_gpu_time_with_xpu_event",
    "bench_gpu_time_with_xpugraph",
    "bench_kwargs",
    "bench_mode_line",
    "calculate_rotation_count",
    "flush_l2_cache",
    "get_l2_cache_size",
    "get_l2_flush_size",
    "quantiles",
    "settle_device"
]


# ---------------------------------------------------------------------------
# L2 cache size, flush buffers and input rotation
# ---------------------------------------------------------------------------

# Fraction of the free device memory that rotated input copies may occupy.
ROTATION_MEMORY_BUDGET = 0.8

_FLUSH_BUFFERS: Dict[int, torch.Tensor] = {}


def _device_index(device) -> int:
    if device is None:
        return torch.xpu.current_device()
    if isinstance(device, int):
        return device
    dev = torch.device(device)
    return torch.xpu.current_device() if dev.index is None else dev.index


def get_l2_cache_size(device=None) -> int:
    """Last-level (L2) cache size in bytes of an XPU device.

    Read from ``torch.xpu.get_device_properties().last_level_cache_size``; older
    torch builds do not expose it, in which case ``DEEPKLOX_BENCHMARK_L2_BYTES``
    must be set.
    """
    env = os.environ.get("DEEPKLOX_BENCHMARK_L2_BYTES")
    if env is not None:
        size = int(env)
        if size <= 0:
            raise ValueError("DEEPKLOX_BENCHMARK_L2_BYTES must be a positive integer")
        return size
    props = torch.xpu.get_device_properties(_device_index(device))
    size = getattr(props, "last_level_cache_size", None)
    if not size:
        raise RuntimeError(
            "torch.xpu.get_device_properties() does not report last_level_cache_size "
            "on this torch build; set DEEPKLOX_BENCHMARK_L2_BYTES to the device L2 size in bytes."
        )
    return int(size)


def get_l2_flush_size(device=None) -> int:
    """Configured sweep size in bytes, rounded up for float32 and at least 1 MiB."""
    multiplier = float(os.environ.get("DEEPKLOX_BENCHMARK_L2_SIZE_MULTIPLIER", "2"))
    if not math.isfinite(multiplier) or multiplier < 2:
        raise ValueError(
            "DEEPKLOX_BENCHMARK_L2_SIZE_MULTIPLIER must be finite and at least 2"
        )
    return max(math.ceil(multiplier * get_l2_cache_size(device) / 4) * 4, 1 << 20)


def get_flush_buffer(device=None) -> torch.Tensor:
    """A float32 sweep buffer, reused per device while its configured size is unchanged.

    float32 so that the clean flush (``buf.sum()``) is one reduce kernel with no
    integer-promotion temporary, and the dirty flush (``buf.zero_()``) is one fill.
    """
    index = _device_index(device)
    numel = get_l2_flush_size(index) // 4
    buf = _FLUSH_BUFFERS.get(index)
    if buf is None or buf.numel() != numel:
        buf = torch.empty(numel, dtype=torch.float32, device=torch.device("xpu", index)
        )
        _FLUSH_BUFFERS[index] = buf
    return buf


def flush_l2(buf: torch.Tensor, mode: str) -> None:
    """Evict everything from L2 by sweeping ``buf``; enqueued, not synchronized.

    ``"dirty"``: a store sweep leaves L2 full of dirty lines, so the next kernel pays
    the write-back of every line it evicts (Triton ``do_bench`` / FlashInfer).
    ``"clean"``: a load sweep leaves L2 full of clean lines; the next kernel pays only
    for its own traffic.
    """
    if mode == "dirty":
        buf.zero_()
    elif mode == "clean":
        buf.sum()
    else:
        raise ValueError(f"l2_flush_mode must be 'dirty' or 'clean', got {mode!r}")


# ---------------------------------------------------------------------------
# Input rotation (graph path)
# ---------------------------------------------------------------------------


def _is_device_tensor(t) -> bool:
    return isinstance(t, torch.Tensor) and t.device.type == "xpu"


def _calculate_tensor_bytes(tensors: List[torch.Tensor]) -> int:
    return sum(t.numel() * t.element_size() for t in tensors if _is_device_tensor(t))


def _storage_span_numel(t: torch.Tensor) -> int:
    """Elements from ``t``'s storage offset to its last addressed element, inclusive:
    the allocation a stride-preserving clone needs. Equals ``numel`` for contiguous
    tensors; larger for strided views, smaller for expanded (zero-stride) ones."""
    if t.numel() == 0:
        return 0
    return 1 + sum((s - 1) * st for s, st in zip(t.size(), t.stride()) if s > 1)


def _calculate_storage_bytes(tensors: List[torch.Tensor]) -> int:
    return sum(
        _storage_span_numel(t) * t.element_size()
        for t in tensors
        if _is_device_tensor(t)
    )


def _extract_gpu_tensors(obj) -> List[torch.Tensor]:
    tensors: List[torch.Tensor] = []
    if _is_device_tensor(obj):
        tensors.append(obj)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            tensors.extend(_extract_gpu_tensors(item))
    elif isinstance(obj, dict):
        for v in obj.values():
            tensors.extend(_extract_gpu_tensors(v))
    return tensors


def _infer_device_from_tensors(input_args, input_kwargs, default="xpu"):
    gpu_tensors = _extract_gpu_tensors(input_args) + _extract_gpu_tensors(
        input_kwargs or {}
    )
    return gpu_tensors[0].device if gpu_tensors else default


def calculate_rotation_count(
    tensors: List[torch.Tensor], device=None, min_rotations: int = 2
) -> int:
    """Number of input copies so that consecutive uses of one copy are separated
    by at least 5x L2 of other data (FlashInfer rule), capped by free memory.

    The cache rule uses the logical footprint (bytes the kernel touches); the
    memory cap uses the storage span each clone allocates, which differs for
    strided or expanded views.

    Returns 1 when no rotation is needed (tensors already >= 5x L2) or possible.
    """
    l2_size = get_l2_cache_size(device)
    total_bytes = _calculate_tensor_bytes(tensors)
    if total_bytes == 0:
        return 1
    safe_cache_threshold = l2_size * 5
    if total_bytes >= safe_cache_threshold:
        return 1
    num_rotations = max(
        min_rotations, math.ceil(safe_cache_threshold / total_bytes) + 1
    )

    clone_bytes = max(1, _calculate_storage_bytes(tensors))
    free_bytes, _ = torch.xpu.mem_get_info(_device_index(device))
    affordable = 1 + int(free_bytes * ROTATION_MEMORY_BUDGET) // clone_bytes
    if affordable < num_rotations:
        warnings.warn(
            f"cold L2 rotation wants {num_rotations} input copies "
            f"({(num_rotations - 1) * clone_bytes / 2**20:.0f} MiB of clones) but free "
            f"memory allows {affordable}; cold L2 is not guaranteed for this case.",
            category=UserWarning,
            stacklevel=2
        )
        num_rotations = max(1, affordable)
    return num_rotations


def _clone_tensor(t: torch.Tensor) -> torch.Tensor:
    """A copy of ``t`` with the same size and stride in a fresh allocation of its
    storage span. Works for expanded (zero-stride) views, where ``empty_strided`` +
    ``copy_`` would write overlapping elements and raise."""
    t = t.detach()
    if t.is_contiguous():
        return t.clone()
    span = _storage_span_numel(t)
    flat = torch.as_strided(t, (span,), (1,), t.storage_offset())
    return flat.clone().as_strided(t.size(), t.stride())


def _clone_structure(obj, memo: dict):
    """Deep-copy ``obj``, cloning device tensors. ``memo`` maps ``id(tensor)`` to its
    clone so a tensor passed twice (e.g. ``x`` and ``out=x``) stays one buffer within
    a copy set. Distinct view objects over one storage become separate buffers."""
    if isinstance(obj, torch.Tensor):
        if not _is_device_tensor(obj):
            return obj
        key = id(obj)
        if key not in memo:
            memo[key] = _clone_tensor(obj)
        return memo[key]
    if isinstance(obj, list):
        return [_clone_structure(item, memo) for item in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_structure(item, memo) for item in obj)
    if isinstance(obj, dict):
        return {k: _clone_structure(v, memo) for k, v in obj.items()}
    return obj


def _create_rotated_buffer_copies(
    input_args: Tuple, input_kwargs: dict, num_rotations: int
) -> List[Tuple[Tuple, dict]]:
    """Copy 0 is the caller's own args; copies 1.. clone every device tensor."""
    copies = [(input_args, input_kwargs)]
    for _ in range(max(0, num_rotations - 1)):
        memo: dict = {}
        copies.append(
            (_clone_structure(input_args, memo), _clone_structure(input_kwargs, memo))
        )
    return copies


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------

PROCESS_SETTLE_MS = 200.0
_PROCESS_SETTLED = [False]

_ESTIMATION_ITERS = 5

L2_FLUSH_MODE_DOC = """
l2_flush_mode : {"dirty", "clean"}, default "dirty"
    How the cold L2 is constructed before each timed call (event and profiler paths;
    the graph path rotates inputs and ignores this argument).

    Both modes sweep a scratch buffer of twice the device's last-level cache size by default so
    that none of ``fn``'s inputs or outputs are resident when the timed region starts.
    They differ in what the sweep leaves behind:

    "dirty"  -- the sweep is a store (``buf.zero_()``). L2 is left full of dirty
                lines. Each miss of ``fn`` must first write one of them back to
                memory before the line can be reused, so the timed region includes
                up to min(fn footprint, L2 size) bytes of write-back that ``fn`` did
                not generate. This is what a kernel pays inside a model when its
                predecessor left its output in L2, and it is the behaviour of Triton
                ``do_bench``, FlashInfer ``bench_gpu_time`` and the vLLM / SGLang
                kernel benchmarks. Use it for headline numbers and for any
                comparison with CUDA results.

    "clean"  -- the sweep is a load (``buf.sum()``). L2 is left full of clean lines,
                which are dropped on eviction at no cost. The timed region contains
                only the traffic ``fn`` itself generates. Use it as an auxiliary
                number when comparing two implementations of the same op, where the
                write-back term is identical and only compresses the speed-up ratio;
                label it as "clean" in any report. It is not comparable with
                community numbers.

    Expect ``t_dirty ~= t_clean + min(footprint, L2) / write_bandwidth``.
"""


# ---------------------------------------------------------------------------
# Shared pieces
# ---------------------------------------------------------------------------


def _make_call(
    fn: Callable, input_args: Tuple, input_kwargs: dict
) -> Callable[[], None]:
    if input_args or input_kwargs:
        return lambda: fn(*input_args, **input_kwargs)
    return lambda: fn()


def settle_device(
    call: Callable[[], None], flush: Optional[Callable[[], None]] = None,
    warmup_ms: float = PROCESS_SETTLE_MS
) -> None:
    """Once per process, keep the device busy for ``warmup_ms`` before
    anything is timed. ``bench_gpu_time`` does this itself; host-clock loops that
    bypass it (``--e2e``) call it first so their first samples are not taken on a
    cold clock."""
    if _PROCESS_SETTLED[0] or warmup_ms <= 0:
        return
    _PROCESS_SETTLED[0] = True
    call()
    torch.xpu.synchronize()
    t0 = time.perf_counter()
    if flush:
        flush()
    call()
    torch.xpu.synchronize()
    per_call = max(time.perf_counter() - t0, 1e-6)
    for _ in range(max(1, int(warmup_ms / 1e3 / per_call))):
        if flush:
            flush()
        call()
    torch.xpu.synchronize()


_settle_device = settle_device


def _iteration_counts(
    estimated_ms: float,
    dry_run_iters: Optional[int],
    repeat_iters: Optional[int],
    dry_run_time_ms: float,
    repeat_time_ms: float
) -> Tuple[int, int]:
    # XPU event resolution can report 0.0 for microsecond kernels.
    estimated_ms = max(estimated_ms, 1e-4)
    if dry_run_iters is None:
        dry_run_iters = max(1, int(dry_run_time_ms / estimated_ms))
    if repeat_iters is None:
        repeat_iters = max(1, int(repeat_time_ms / estimated_ms))
    return dry_run_iters, repeat_iters


def _estimate_call_ms(
    runner: Callable[[], None],
    flush: Optional[Callable[[], None]],
    aggregate_op: Callable
) -> float:
    """Mean per-call time (ms) over ``_ESTIMATION_ITERS`` event-timed calls.

    The L2 sweep is enqueued between the event pairs, so the estimate (and the
    iteration counts derived from it) reflects the call alone. FlashInfer wraps the
    sweep inside one event pair here, which inflates the estimate by the sweep time.
    """
    starts = [torch.xpu.Event(enable_timing=True) for _ in range(_ESTIMATION_ITERS)]
    ends = [torch.xpu.Event(enable_timing=True) for _ in range(_ESTIMATION_ITERS)]
    torch.xpu.synchronize()
    runner()
    torch.xpu.synchronize()
    for s, e in zip(starts, ends):
        if flush:
            flush()
        s.record()
        runner()
        e.record()
    torch.xpu.synchronize()
    ms = sum(s.elapsed_time(e) for s, e in zip(starts, ends)) / _ESTIMATION_ITERS
    return aggregate_gpu_time_across_ranks(ms, aggregate_op)


def sleep_after_kernel_run(execution_time_ms: float) -> None:
    """Sleep up to 1 s, scaled by the estimated per-call time, to limit thermal drift."""
    if math.isinf(execution_time_ms):
        time.sleep(0.01)
    else:
        time.sleep(min(execution_time_ms / 200, 1.0))


def aggregate_gpu_time_across_ranks(x, op: Callable):
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        world_size = torch.distributed.get_world_size()
        if world_size > 1:
            x_all = [None] * world_size
            torch.distributed.all_gather_object(x_all, x)
            if isinstance(x, list):
                return [op(vals) for vals in zip(*x_all, strict=True)]
            return op(x_all)
    return x


def _flush_closure(
    cold_l2_cache: bool, l2_flush_mode: str, device) -> Optional[Callable[[], None]]:
    if not cold_l2_cache:
        return None
    if l2_flush_mode not in ("dirty", "clean"):
        raise ValueError(
            f"l2_flush_mode must be 'dirty' or 'clean', got {l2_flush_mode!r}"
        )
    buf = get_flush_buffer(device)
    return lambda: flush_l2(buf, l2_flush_mode)


def flush_l2_cache(l2_flush_mode: str = "dirty", device=None) -> None:
    """Enqueue one cold-L2 sweep (see ``l2_flush_mode``) on the current stream.

    For timing loops that cannot use ``bench_gpu_time`` (e.g. host round-trip
    timing); the sweep is not synchronized.
    """
    flush_l2(get_flush_buffer(device), l2_flush_mode)


def _profiler_available() -> bool:
    try:
        from torch.profiler import ProfilerActivity, supported_activities
    except ImportError:
        return False
    return ProfilerActivity.XPU in supported_activities()


# ---------------------------------------------------------------------------
# Event path
# ---------------------------------------------------------------------------


def bench_gpu_time_with_xpu_event(
    fn: Callable,
    dry_run_iters: Optional[int] = None,
    repeat_iters: Optional[int] = None,
    dry_run_time_ms: float = 25,
    repeat_time_ms: float = 100,
    sleep_after_run: bool = False,
    input_args: Tuple = (),
    input_kwargs: Optional[dict] = None,
    cold_l2_cache: bool = True,
    l2_flush_mode: str = "dirty",
    aggregate_op: Callable = max
) -> List[float]:
    """Per-call time (ms) from a ``torch.xpu.Event`` pair around each call.

    Protocol (FlashInfer ``bench_gpu_time_with_cuda_event``): one untimed call, five
    timed calls to estimate the per-call time, ``dry_run_iters`` untimed calls, then
    ``repeat_iters`` timed calls with one synchronize before the loop and one after.
    Iteration counts are derived from ``*_time_ms`` unless given. The L2 sweep is
    enqueued before each call (dry runs and estimate included) and is never inside
    an event pair, so no host synchronize separates the sweep from the start event.
    """
    input_kwargs = input_kwargs or {}
    call = _make_call(fn, input_args, input_kwargs)
    device = _infer_device_from_tensors(input_args, input_kwargs)
    flush = _flush_closure(cold_l2_cache, l2_flush_mode, device)
    _settle_device(call, flush)

    estimated_ms = _estimate_call_ms(call, flush, aggregate_op)
    dry_run_iters, repeat_iters = _iteration_counts(
        estimated_ms, dry_run_iters, repeat_iters, dry_run_time_ms, repeat_time_ms
    )
    torch.xpu.synchronize()
    for _ in range(dry_run_iters):
        if flush:
            flush()
        call()
    torch.xpu.synchronize()

    starts = [torch.xpu.Event(enable_timing=True) for _ in range(repeat_iters)]
    ends = [torch.xpu.Event(enable_timing=True) for _ in range(repeat_iters)]
    torch.xpu.synchronize()
    for i in range(repeat_iters):
        if flush:
            flush()
        starts[i].record()
        call()
        ends[i].record()
        if sleep_after_run:
            sleep_after_kernel_run(estimated_ms)
    torch.xpu.synchronize()
    times = [s.elapsed_time(e) for s, e in zip(starts, ends)]
    return aggregate_gpu_time_across_ranks(times, aggregate_op)


# ---------------------------------------------------------------------------
# Profiler path
# ---------------------------------------------------------------------------

_ITER_PREFIX = "deepklox_bench_iter_"
# Runtime launch events share their correlation id with the XPU kernel they enqueue.
# aten ops and other CPU events use a separate id counter and must not be matched.
_LAUNCH_PREFIXES = ("urEnqueue", "zeCommandListAppend", "piEnqueue", "piext")


def _kernel_spans_from_profile(
    prof, repeat_iters: int, kernel_names: Optional[Sequence[str]]
) -> List[float]:
    """Per-iteration span (ms) of the kernels launched inside each ``record_function`` range.

    GPU activities carry the correlation id of the runtime launch that enqueued them;
    launches are attributed to an iteration by their timestamp inside that
    iteration's CPU annotation. The L2 sweep is enqueued before the annotation and so
    never counted.
    """
    from torch.autograd import DeviceType

    events = prof.events()
    annotations: Dict[int, object] = {}
    host_events = []
    kernels = []
    for ev in events:
        if ev.device_type == DeviceType.CPU:
            if ev.name.startswith(_ITER_PREFIX):
                annotations[int(ev.name[len(_ITER_PREFIX) :])] = ev
            elif ev.name.startswith(_LAUNCH_PREFIXES):
                host_events.append(ev)
        elif not ev.name.startswith(
            _ITER_PREFIX
        ):  # skip the device-side copy of the annotation
            kernels.append(ev)
    if len(annotations) != repeat_iters:
        raise RuntimeError(
            f"profiler recorded {len(annotations)} iteration annotations, expected {repeat_iters}"
        )
    kernels_by_id: Dict[int, list] = {}
    for k in kernels:
        kernels_by_id.setdefault(k.id, []).append(k)

    spans_ms: List[float] = []
    expected_names = None
    for i in range(repeat_iters):
        ann = annotations[i]
        lo, hi = ann.time_range.start, ann.time_range.end
        ids = {h.id for h in host_events if lo <= h.time_range.start <= hi}
        iter_kernels = [k for cid in ids for k in kernels_by_id.get(cid, ())]
        if kernel_names:
            iter_kernels = [
                k for k in iter_kernels if any(n in k.name for n in kernel_names)
            ]
        if not iter_kernels:
            what = f" matching {list(kernel_names)}" if kernel_names else ""
            raise RuntimeError(f"no XPU kernel{what} recorded for iteration {i}")
        names = frozenset(k.name for k in iter_kernels)
        if expected_names is None:
            expected_names = names
        elif names != expected_names:
            raise RuntimeError(
                f"kernel set changed between iterations: {sorted(expected_names)} != {sorted(names)}"
            )
        start = min(k.time_range.start for k in iter_kernels)
        end = max(k.time_range.end for k in iter_kernels)
        spans_ms.append((end - start) / 1e3)
    return spans_ms


def bench_gpu_time_with_profiler(
    fn: Callable,
    dry_run_iters: Optional[int] = None,
    repeat_iters: Optional[int] = None,
    dry_run_time_ms: float = 25,
    repeat_time_ms: float = 100,
    sleep_after_run: bool = False,
    use_xpu_graph: bool = False,
    input_args: Tuple = (),
    input_kwargs: Optional[dict] = None,
    cold_l2_cache: bool = True,
    l2_flush_mode: str = "dirty",
    kernel_names: Optional[Sequence[str]] = None,
    aggregate_op: Callable = max
) -> List[float]:
    """Per-call device time (ms): first kernel start to last kernel end of each call.

    One ``torch.profiler`` session covers all measured calls; each call is wrapped in
    a ``record_function`` range and its kernels are found through the runtime launch
    correlation ids inside that range. Host gaps between the kernels of one call are
    included (the call's real cost); the L2 sweep is not. The kernel set must be the
    same in every iteration.

    ``kernel_names``: substrings; when given, only kernels whose name contains one of
    them define the span (e.g. to time the attention kernel of an op that also
    launches a conversion). DeepKLOX extension; FlashInfer has no equivalent.

    ``use_xpu_graph``: capture one call in an ``XPUGraph`` and replay it as the unit
    of work (FlashInfer CUPTI + ``use_cuda_graph``); the L2 sweep still runs before
    each replay. Falls back to the event or graph path with a warning when the torch
    profiler has no XPU activity support.
    """
    input_kwargs = input_kwargs or {}
    if not _profiler_available():
        warnings.warn(
            "torch.profiler has no XPU activity support in this build; "
            "falling back to " + ("graph" if use_xpu_graph else "event") + " timing.",
            category=UserWarning,
            stacklevel=2
        )
        common = dict(
            fn=fn,
            dry_run_iters=dry_run_iters,
            repeat_iters=repeat_iters,
            dry_run_time_ms=dry_run_time_ms,
            repeat_time_ms=repeat_time_ms,
            sleep_after_run=sleep_after_run,
            input_args=input_args,
            input_kwargs=input_kwargs,
            cold_l2_cache=cold_l2_cache,
            aggregate_op=aggregate_op
        )
        if use_xpu_graph:
            return bench_gpu_time_with_xpugraph(**common)
        return bench_gpu_time_with_xpu_event(l2_flush_mode=l2_flush_mode, **common)

    from torch.profiler import ProfilerActivity, profile, record_function

    call = _make_call(fn, input_args, input_kwargs)
    device = _infer_device_from_tensors(input_args, input_kwargs)
    flush = _flush_closure(cold_l2_cache, l2_flush_mode, device)
    _settle_device(call, flush)

    runner = call
    if use_xpu_graph:
        torch.xpu.synchronize()
        side = torch.xpu.Stream()
        side.wait_stream(torch.xpu.current_stream())
        with torch.xpu.stream(side):
            for _ in range(3):
                call()
        torch.xpu.current_stream().wait_stream(side)
        graph = torch.xpu.XPUGraph()
        with torch.xpu.graph(graph):
            call()
        runner = graph.replay

    estimated_ms = _estimate_call_ms(runner, flush, aggregate_op)
    dry_run_iters, repeat_iters = _iteration_counts(
        estimated_ms, dry_run_iters, repeat_iters, dry_run_time_ms, repeat_time_ms
    )

    torch.xpu.synchronize()
    for _ in range(dry_run_iters):
        if flush:
            flush()
        runner()
    torch.xpu.synchronize()

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.XPU]) as prof:
        for i in range(repeat_iters):
            if flush:
                flush()
            torch.xpu.synchronize()
            with record_function(f"{_ITER_PREFIX}{i}"):
                runner()
            torch.xpu.synchronize()
            if sleep_after_run:
                sleep_after_kernel_run(estimated_ms)
    times = _kernel_spans_from_profile(prof, repeat_iters, kernel_names)
    return aggregate_gpu_time_across_ranks(times, aggregate_op)


# ---------------------------------------------------------------------------
# Graph path
# ---------------------------------------------------------------------------


def bench_gpu_time_with_xpugraph(
    fn: Callable,
    dry_run_iters: Optional[int] = None,
    repeat_iters: Optional[int] = None,
    dry_run_time_ms: float = 25,
    repeat_time_ms: float = 100,
    num_iters_within_graph: int = 10,
    sleep_after_run: bool = False,
    input_args: Tuple = (),
    input_kwargs: Optional[dict] = None,
    cold_l2_cache: bool = True,
    aggregate_op: Callable = max
) -> List[float]:
    """Per-call time (ms) from replaying an ``XPUGraph`` of ``num_iters_within_graph`` calls.

    Protocol (FlashInfer ``bench_gpu_time_with_cudagraph``): three warm-up calls on a
    side stream, capture, five untimed replays to estimate, ``dry_run_iters`` replays,
    then ``repeat_iters`` timed replays; each time is the replay time divided by
    the number of captured calls. Iteration counts are in replays.

    Cold L2 is obtained by rotation: the device tensors in ``input_args`` /
    ``input_kwargs`` are cloned into as many copies as needed for consecutive uses
    of one copy to be separated by 5x L2 of other data (capped by free memory, with
    a warning), and call ``k`` inside the graph uses copy ``k % n``. The capture is
    rounded up to a whole number of rotation cycles (at least
    ``num_iters_within_graph`` calls) so that every replay walks every copy and the
    reuse distance holds across replay boundaries. Tensors captured by closure
    cannot be rotated; pass them as arguments. With no device tensors in the
    arguments, or tensors already >= 5x L2, nothing is rotated (a warning in the
    first case). Capture errors from unsupported operations in ``fn`` are re-raised
    with a hint.
    """
    input_kwargs = input_kwargs or {}
    if not hasattr(torch.xpu, "XPUGraph"):
        raise RuntimeError("torch.xpu.XPUGraph is not available in this torch build")
    call = _make_call(fn, input_args, input_kwargs)
    device = _infer_device_from_tensors(input_args, input_kwargs)

    rotated = None
    if cold_l2_cache:
        gpu_tensors = _extract_gpu_tensors(input_args) + _extract_gpu_tensors(
            input_kwargs
        )
        if not gpu_tensors:
            warnings.warn(
                "cold_l2_cache=True but no XPU tensors found in input_args/input_kwargs; "
                "cold L2 benchmarking disabled (pass tensors as arguments, not by closure).",
                category=UserWarning,
                stacklevel=2
            )
        else:
            n = calculate_rotation_count(gpu_tensors, device)
            if n > 1:
                rotated = _create_rotated_buffer_copies(input_args, input_kwargs, n)

    _settle_device(call, None)

    torch.xpu.synchronize()
    side = torch.xpu.Stream()
    side.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(side):
        for _ in range(3):
            call()
    torch.xpu.current_stream().wait_stream(side)

    graph = torch.xpu.XPUGraph()
    captured = num_iters_within_graph
    if rotated is not None:
        n = len(rotated)
        captured = math.ceil(num_iters_within_graph / n) * n
    try:
        with torch.xpu.graph(graph):
            for k in range(captured):
                if rotated is not None:
                    args, kwargs = rotated[k % len(rotated)]
                    fn(*args, **kwargs)
                else:
                    call()
    except RuntimeError as e:
        raise RuntimeError(
            f"XPUGraph capture of {getattr(fn, '__name__', fn)!r} failed: {e}. "
            "The op may synchronize, allocate, or the driver may not support graphs; "
            "use the event or profiler path instead."
        ) from e
    torch.xpu.synchronize()

    estimated_ms = _estimate_call_ms(graph.replay, None, aggregate_op)
    dry_run_iters, repeat_iters = _iteration_counts(
        estimated_ms, dry_run_iters, repeat_iters, dry_run_time_ms, repeat_time_ms
    )

    torch.xpu.synchronize()
    for _ in range(dry_run_iters):
        graph.replay()
    torch.xpu.synchronize()

    starts = [torch.xpu.Event(enable_timing=True) for _ in range(repeat_iters)]
    ends = [torch.xpu.Event(enable_timing=True) for _ in range(repeat_iters)]
    torch.xpu.synchronize()
    for i in range(repeat_iters):
        starts[i].record()
        graph.replay()
        ends[i].record()
        if sleep_after_run:
            sleep_after_kernel_run(estimated_ms)
    torch.xpu.synchronize()
    times = [s.elapsed_time(e) / captured for s, e in zip(starts, ends)]
    return aggregate_gpu_time_across_ranks(times, aggregate_op)


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------


def bench_gpu_time(
    fn: Callable,
    dry_run_iters: Optional[int] = None,
    repeat_iters: Optional[int] = None,
    dry_run_time_ms: float = 25,
    repeat_time_ms: float = 100,
    sleep_after_run: bool = False,
    enable_profiler: bool = False,
    use_xpu_graph: bool = False,
    num_iters_within_graph: int = 10,
    input_args: Tuple = (),
    input_kwargs: Optional[dict] = None,
    cold_l2_cache: bool = True,
    l2_flush_mode: str = "dirty",
    kernel_names: Optional[Sequence[str]] = None,
    aggregate_op: Callable = max
) -> List[float]:
    (
        """Benchmark ``fn`` on XPU; returns per-iteration GPU time in ms.

    Mirrors ``flashinfer.testing.bench_gpu_time``: ``enable_profiler`` is FlashInfer's
    ``enable_cupti`` and ``use_xpu_graph`` its ``use_cuda_graph``.

    Backend precedence: ``enable_profiler`` -> ``use_xpu_graph`` -> XPU events.

    Parameters
    ----------
    fn : callable
        The op to time. Called as ``fn(*input_args, **input_kwargs)``, or ``fn()``
        when both are empty.
    dry_run_iters, repeat_iters : int, optional
        Untimed and timed iteration counts. When None they are derived from
        ``dry_run_time_ms`` / ``repeat_time_ms`` and a 5-call estimate. For the
        graph path the unit is one replay of at least ``num_iters_within_graph``
        calls (a whole number of input-rotation cycles).
    sleep_after_run : bool
        Sleep ``min(estimate / 200, 1 s)`` after each timed iteration.
    enable_profiler : bool
        Time the device-side span of the kernels each call launches, from one
        ``torch.profiler`` session, instead of an event pair.
    use_xpu_graph : bool
        Capture calls in a ``torch.xpu.XPUGraph`` and time replays.
    cold_l2_cache : bool
        Evict ``fn``'s data from L2 before every call (sweep) or every replay
        (rotation). ``False`` times a hot cache.
    kernel_names : sequence of str, optional
        Profiler path only: only kernels whose name contains one of these define
        the span.
    aggregate_op : callable
        Reduction across ``torch.distributed`` ranks (default ``max``).
    """
        + L2_FLUSH_MODE_DOC
    )
    common = dict(
        fn=fn,
        dry_run_iters=dry_run_iters,
        repeat_iters=repeat_iters,
        dry_run_time_ms=dry_run_time_ms,
        repeat_time_ms=repeat_time_ms,
        sleep_after_run=sleep_after_run,
        input_args=input_args,
        input_kwargs=input_kwargs,
        cold_l2_cache=cold_l2_cache,
        aggregate_op=aggregate_op
    )
    if enable_profiler:
        return bench_gpu_time_with_profiler(
            use_xpu_graph=use_xpu_graph,
            l2_flush_mode=l2_flush_mode,
            kernel_names=kernel_names,
            **common
        )
    if kernel_names:
        warnings.warn(
            "kernel_names is only used with enable_profiler=True",
            UserWarning,
            stacklevel=2
        )
    if use_xpu_graph:
        if l2_flush_mode != "dirty":
            warnings.warn(
                "l2_flush_mode is ignored with use_xpu_graph=True (cold L2 by input rotation)",
                UserWarning,
                stacklevel=2
            )
        return bench_gpu_time_with_xpugraph(
            num_iters_within_graph=num_iters_within_graph, **common
        )
    return bench_gpu_time_with_xpu_event(l2_flush_mode=l2_flush_mode, **common)


# ---------------------------------------------------------------------------
# CLI glue
# ---------------------------------------------------------------------------

QUANTILES = (0.5, 0.2, 0.8)
L2_FLUSH_MODES = ("dirty", "clean")
TIMERS = ("event", "profiler", "graph")


def add_bench_args(
    parser: argparse.ArgumentParser, warmup: int = 10, iters: int = 30
) -> None:
    """``--warmup``, ``--iters``, ``--l2-flush``, ``--timer``, ``--hot-l2``.

    ``--warmup`` / ``--iters`` are ``dry_run_iters`` / ``repeat_iters``; pass 0 to
    size them from time (FlashInfer defaults of 25 ms / 100 ms).
    """
    parser.add_argument(
        "--warmup",
        type=int,
        default=warmup,
        help="untimed calls per case (0: time-based)"
    )
    parser.add_argument(
        "--iters", type=int, default=iters, help="timed calls per case (0: time-based)"
    )
    parser.add_argument(
        "--l2-flush",
        choices=L2_FLUSH_MODES,
        default="dirty",
        help="cold-L2 sweep before each call: dirty (store, Triton/FlashInfer convention) or clean (load)"
    )
    parser.add_argument(
        "--timer",
        choices=TIMERS,
        default="event",
        help="event: XPU event pair; profiler: device span of the call's kernels; graph: XPUGraph replay"
    )
    parser.add_argument(
        "--hot-l2", action="store_true", help="no cold-L2 step (hot cache)"
    )


def bench_kwargs(args: argparse.Namespace, **overrides) -> dict:
    """``bench_gpu_time`` keyword arguments from the options of :func:`add_bench_args`."""
    kw = dict(
        dry_run_iters=args.warmup or None,
        repeat_iters=args.iters or None,
        cold_l2_cache=not getattr(args, "hot_l2", False),
        l2_flush_mode=getattr(args, "l2_flush", "dirty"),
        enable_profiler=getattr(args, "timer", "event") == "profiler",
        use_xpu_graph=getattr(args, "timer", "event") == "graph"
    )
    kw.update(overrides)
    return kw


def supported_kwargs(fn: Callable, **candidate) -> dict:
    """Drop keyword arguments ``fn`` does not accept.

    The microbench A/B harness runs one checkout's benchmark scripts against two
    wheels: this PR's, and a ``main`` baseline built before it. A parameter that
    this PR introduced exists on only one of them, so passing it unconditionally
    makes every baseline invocation die with ``TypeError: ... unexpected keyword
    argument`` and the whole entry drops out of the comparison -- no timings at
    all, on either side.

    Filtering by the callee's signature keeps the call working on both. The
    parameters this currently covers all default to "off" (``bf16_scores=False``,
    ``dynamic_ratio=0.0``), so dropping them reproduces exactly what the baseline
    ran, which is the point of comparing against it.

    Prefer an explicit feature probe over this when the parameter changes
    *semantics* rather than just being absent; silently dropping such a flag
    would make two different configurations look comparable.
    """
    if not candidate:
        return {}
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        # Signature unavailable (builtin, some C extensions): pass everything
        # and let the call fail loudly rather than silently changing the config.
        return dict(candidate)
    accepts_any = any(p.kind is p.VAR_KEYWORD for p in params.values())
    if accepts_any:
        return dict(candidate)
    return {k: v for k, v in candidate.items() if k in params}


def quantiles(
    values: Iterable[float], q: Sequence[float] = QUANTILES
) -> Tuple[float, ...]:
    """Default: median, p20, p80."""
    return tuple(
        torch.quantile(
            torch.tensor(list(values), dtype=torch.float64),
            torch.tensor(q, dtype=torch.float64)
        ).tolist()
    )


def bench_mode_line(args: argparse.Namespace) -> str:
    """One line stating the timing mode, for the head of a report.

    The graph timer gets cold L2 only by rotating device tensors passed as
    ``input_args`` / ``input_kwargs``; ``bench_gpu_time`` warns when a call has none
    and times a hot cache instead.
    """
    if getattr(args, "hot_l2", False):
        l2 = "hot L2"
    else:
        l2 = (
            "cold L2 (input rotation; hot if the call has no tensor arguments)"
            if args.timer == "graph"
            else f"cold L2 ({args.l2_flush} flush)"
        )
    return f"timer={args.timer}, {l2}, warmup={args.warmup or 'auto'}, iters={args.iters or 'auto'}"


# ---------------------------------------------------------------------------
# Write-back column (--l2-flush clean only)
# ---------------------------------------------------------------------------

# The most untimed calls writeback_calls makes after a timed loop; the column is
# their median.
WRITEBACK_CALLS = 20
# The probe buffer of writeback_us: far larger than L2, separate from the sweep
# buffer, so its first read starts with none of its lines resident.
WRITEBACK_PROBE_BYTES = 512 << 20
_PROBE_BUFFERS: Dict[int, torch.Tensor] = {}


def writeback_measured(args: argparse.Namespace) -> bool:
    """Whether the write-back column is measured: with ``--l2-flush clean`` only, on
    a cold L2 (no ``--hot-l2``), not with the graph timer, and only when the torch
    profiler records XPU kernels (:func:`writeback_us` times the probe reads with
    it). With the dirty sweep the timed call already pays for the dirty lines it
    evicts, so there is no column.
    """
    return (
        getattr(args, "l2_flush", "dirty") == "clean"
        and not getattr(args, "hot_l2", False)
        and getattr(args, "timer", "event") != "graph"
        and _profiler_available()
    )


def l2_state(args: argparse.Namespace, rotates_inputs: bool = False) -> str:
    """The cache state of the timed calls, for a CSV column: ``hot`` (``--hot-l2``),
    the ``--l2-flush`` sweep (dirty / clean), or with the graph timer ``rotation``
    when the call's tensors are passed as arguments (``rotates_inputs``) and
    ``hot`` when the call is a closure, which the graph timer cannot rotate."""
    if getattr(args, "hot_l2", False):
        return "hot"
    if getattr(args, "timer", "event") == "graph":
        return "rotation" if rotates_inputs else "hot"
    return getattr(args, "l2_flush", "dirty")


def writeback_bytes(args: argparse.Namespace) -> int:
    """Device memory the write-back probe allocates (once per card), for memory estimates."""
    return WRITEBACK_PROBE_BYTES if writeback_measured(args) else 0


def _probe_buffer(device=None) -> torch.Tensor:
    index = _device_index(device)
    if index not in _PROBE_BUFFERS:
        _PROBE_BUFFERS[index] = torch.zeros(
            WRITEBACK_PROBE_BYTES // 4,
            dtype=torch.float32,
            device=torch.device("xpu", index),
        )
    return _PROBE_BUFFERS[index]


def writeback_us(device=None) -> float:
    """The write-back of what the call that just finished left dirty in L2, in us.

    Call it right after that call has synchronized, before anything else touches
    memory. It enqueues two reads of the probe buffer back to back under one
    profiler session, each as row sums over 16384-element rows (one kernel at the
    DRAM rate, writing only 32 KB of sums). The first writes the call's dirty lines
    back as it evicts them; the second runs on the then-clean L2. The result is the
    first's device time minus the second's. One sample is noisy and can be
    negative, so the scripts report a median (docs/benchmarking.md).
    """
    from torch.profiler import ProfilerActivity, profile

    buf = _probe_buffer(device)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.XPU]) as prof:
        buf.view(-1, 16384).sum(dim=1)
        buf.view(-1, 16384).sum(dim=1)
        torch.xpu.synchronize(device)
    kernels = sorted(
        (e for e in prof.events() if e.device_type == torch.autograd.DeviceType.XPU),
        key=lambda e: e.time_range.start,
    )
    if not kernels or len(kernels) % 2:
        raise RuntimeError(
            f"the torch profiler recorded {len(kernels)} XPU kernels for two L2 reads"
        )
    half = len(kernels) // 2
    drain = sum(e.time_range.elapsed_us() for e in kernels[:half])
    clean = sum(e.time_range.elapsed_us() for e in kernels[half:])
    return drain - clean


def writeback_calls(
    fn: Callable,
    args: argparse.Namespace,
    device=None,
    iters: int = WRITEBACK_CALLS,
    pre: Optional[Callable] = None,
) -> List[float]:
    """Per-call write-back (us, :func:`writeback_us`) of up to ``iters`` (at most
    :data:`WRITEBACK_CALLS`) untimed calls of ``fn``, each after ``pre`` and a
    synchronize; [] unless :func:`writeback_measured`. The default ``pre`` is a
    read of the probe buffer: it leaves L2 clean like the clean sweep, and it puts
    the two probe reads on the same footing (each follows a read of the probe
    buffer), which the sweep of a different buffer would not. Run it after the
    timed loop, never inside it, so the timed calls run as without the column.
    The calls reuse the timed call's buffers, so they leave the same lines dirty.
    """
    if not writeback_measured(args):
        return []
    with torch.xpu.device(_device_index(device)):
        pre = pre or (lambda: _probe_buffer(device).sum())
        out = []
        for _ in range(min(iters or WRITEBACK_CALLS, WRITEBACK_CALLS)):
            pre()
            torch.xpu.synchronize(device)
            fn()
            torch.xpu.synchronize(device)
            out.append(writeback_us(device))
    return out


def writeback_median(values: Sequence[float]) -> Optional[float]:
    """The median of :func:`writeback_calls` values, or None when not measured."""
    if not values:
        return None
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def writeback_cell(value: Optional[float], spec: str = ".2f") -> str:
    """A write-back value formatted with ``spec``, or "-" (same width) when not measured."""
    if value is None:
        width = spec.split(".")[0] if "." in spec else spec.rstrip("fdeg")
        if width and width[0] not in "<>^":
            width = ">" + width
        return format("-", width)
    return format(value, spec)
