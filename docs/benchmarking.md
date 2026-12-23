# Benchmarking kernels

All DeepKLOX kernel benchmarks time through one API, `benchmarks.utils.bench_gpu_time`,
which has the signature and semantics of FlashInfer's `flashinfer.testing.bench_gpu_time`.
It lives with the benchmarks, not in the `deepklox` package: the regression A/B driver
runs this checkout's scripts against several builds, and every build must be timed by
one copy of the timer. This page is the rule set; the API docstrings are the reference.

The [L2 cache RFC](rfc/benchmark_l2_cache.md) records the cache-state rationale,
alternatives, and decision behind the default dirty-L2 policy.

## The API

```python
from benchmarks.utils import bench_gpu_time

times_ms = bench_gpu_time(
    fn,                          # called as fn(*input_args, **input_kwargs), or fn()
    input_args=(q, k, v, out),   # pass tensors here, not by closure (see graph path)
    dry_run_iters=None,          # untimed calls; None: sized from dry_run_time_ms (25 ms)
    repeat_iters=None,           # timed calls;   None: sized from repeat_time_ms (100 ms)
    cold_l2_cache=True,          # evict fn's data from L2 before every call
    l2_flush_mode="dirty",       # "dirty" (default) | "clean"; event and profiler paths
    enable_profiler=False,       # time the device span of the call's kernels
    use_xpu_graph=False,         # time XPUGraph replays
    kernel_names=None,           # profiler path: only kernels whose name contains one of these
)
```

Returns per-iteration times in **milliseconds**. Compute the statistic yourself
(`statistics.median`, `benchmarks.utils.quantiles`); the regression reporter records
median / p20 / p80 in microseconds.

| FlashInfer | DeepKLOX | Backend |
|---|---|---|
| `bench_gpu_time_with_cuda_event` | `bench_gpu_time_with_xpu_event` | `torch.xpu.Event` pair around each call (default) |
| `bench_gpu_time_with_cupti` | `bench_gpu_time_with_profiler` (`enable_profiler=True`) | one `torch.profiler` session; per call, first kernel start to last kernel end |
| `bench_gpu_time_with_cudagraph` | `bench_gpu_time_with_xpugraph` (`use_xpu_graph=True`) | `torch.xpu.XPUGraph` replay of `num_iters_within_graph` calls |

Precedence: `enable_profiler` > `use_xpu_graph` > event. `enable_profiler=True,
use_xpu_graph=True` captures one call in a graph and profiles its replays (FlashInfer
CUPTI + `use_cuda_graph`).

Protocol in every path (FlashInfer's): one untimed call, five timed calls to estimate
the per-call time, `dry_run_iters` untimed calls, `repeat_iters` timed calls; one
synchronize before the timed loop and one after. The first call in a process extends
its dry run to at least 200 ms, which covers the device clock / power ramp measured
on Intel GPUs: the first ~70 ms of device work in a fresh process run
4–7 % slow.

## Cold L2

**Cold cache** means none of the op's inputs or outputs are resident in L2, so every
first access misses. It does not mean L2 is empty: before each call a *sweep* over a
buffer of **twice the device's last-level cache size by default** (`last_level_cache_size`,
queried, never hard-coded) fills L2 with unrelated lines. The sweep is enqueued before
the start event and is never inside the timed region.

`DEEPKLOX_BENCHMARK_L2_BYTES` overrides the queried L2 size in bytes; use it for
torch builds that do not expose `last_level_cache_size`. It must be a positive
integer. `DEEPKLOX_BENCHMARK_L2_SIZE_MULTIPLIER` controls the sweep-buffer size
relative to L2 (default `2`); it must be finite and at least `2` so the sweep
is at least twice L2. The buffer is rounded up to a float32 element boundary, with a 1 MiB
minimum. For example, `DEEPKLOX_BENCHMARK_L2_SIZE_MULTIPLIER=2.5` sweeps 2.5 times
the L2 size. Changing either setting resizes the cached buffer on its next use;
GDN memory estimates use the same size calculation. The multiplier does not change
the graph-event backend's input-rotation policy. Record nondefault settings with
benchmark results.

What the sweep leaves behind decides what the op pays for the lines it evicts:

| `l2_flush_mode` | Sweep | L2 at op start | Write-back charged to the op |
|---|---|---|---|
| `"dirty"` (default) | store, `buf.zero_()` | full of dirty lines | one write-back per miss, up to min(op footprint, L2 size) |
| `"clean"` | load, `buf.sum()` | full of clean lines | none |

`"dirty"` is what a kernel pays inside a model when its predecessor left its output
in L2, and it is the behaviour of Triton `do_bench`, FlashInfer's event and CUPTI
paths, and the vLLM kernel benchmarks: use it for every headline number and every
comparison with CUDA results. `"clean"` measures only the op's own traffic; use it as
an auxiliary number when comparing two implementations of the same op (the write-back
term is identical for both and only compresses the speed-up ratio) and label it as
`clean` in the report. Expect `t_dirty ≈ t_clean + min(footprint, L2) / write BW`.

The graph path cannot sweep inside a replayed graph. It rotates instead: the device
tensors in `input_args` / `input_kwargs` are cloned into enough copies that consecutive
uses of one copy are separated by 5× L2 of other data (capped by free memory, with a
warning), and call *k* of the graph uses copy *k mod n*. Tensors captured by closure
cannot be rotated — pass them as arguments. `l2_flush_mode` is ignored on this path.

Profiler-plus-graph timing instead sweeps before each single-call replay, outside
the measured device span. Sparse decode in `benchmark_flash_mla.py --xpu-graph`
uses this path: its active rows can fit in L2 even when the full KV allocation is
large. The sweep covers primary and extra KV accesses without relying on index-set
rotation or active-length estimates, including when both active lengths are zero.

### What is inside the timed region

| | Counted |
|---|---|
| The sweep (or the rotation's extra copies) | no |
| Write-back of the sweep's dirty lines that the op evicts | yes with `"dirty"`, none with `"clean"` |
| Write-back of the op's own output evicted *during* the call (output larger than L2) | yes — the op's own traffic |
| Write-back of the op's output still dirty in L2 when the call ends | no — written back by the next sweep or the next kernel, as in a model; charging it would double-count under `"dirty"` |
| Host gaps between the kernels of one call (profiler path) | yes — the call's real cost; FlashInfer CUPTI does the same |
| Host launch latency before the first kernel | no (event path: the start event is enqueued behind the sweep, so the queue is never empty) |

### The write-back column (`"clean"` only)

With `--l2-flush clean`, the GDN and conv1d benchmarks also report the write-back of
what the op left dirty in L2 when it ended, the last row of the table above:
`writeback_us` in CSVs, `wb` or `Write-back (us)` in tables (`benchmarks/utils.py`
`writeback_calls`). After the timed loop, up to 20 untimed calls each run after a read
of a 512 MiB probe buffer, which leaves L2 clean. Right after each call, two more reads
of that buffer are timed, and the call's write-back is the first read minus the second.
The column is the median.
Under `"dirty"`, and when the torch profiler has no XPU support, there is no column
(`-`, empty in CSVs). Under `"dirty"` the next timed call already pays for those
lines, so the column would count them twice. Measured serially, with nothing to
overlap it, the column is about the most the following kernels pay: the op
costs a model between its `"clean"` latency and that latency plus the write-back. One
sample is noisy and can be negative, so the scripts report the median. That median
still moves between processes, by up to about 12 µs on Intel GPU D-Series (formerly Crescent Island) (GDN, six processes), so
read a value that small as no write-back.

`cold_l2_cache=False` times a hot cache and is only for ops that are hot in the
model too (a small activation consumed right after it is produced). Report it as
hot. Effective bandwidth above the DRAM peak means the data was resident: the number
is invalid.

## Which backend

- **Event** (default): any kernel ≥ ~20 µs. Includes the kernel launch of a
  single call only in so far as the queue runs dry; with the sweep ahead of it, it
  does not.
- **Profiler** (`--timer profiler`): microsecond kernels (GDN decode, HC, conv1d),
  and every number the regression harness compares (`kernel_bench_common` sets it as
  the default). Use `kernel_names=` to time one kernel of a multi-kernel op.
  Per-kernel *attribution* (which kernels ran, each one's share) is not a timing
  method and must never produce a reported latency: use
  `gdn_bench_common.profile_kernels` or one `torch.profiler` session after the
  shared sweep, and label the output as a breakdown.
- **Graph** (`--timer graph`): ops whose launch overhead is comparable to their run
  time and that the model replays from a graph (MoE few-token, sparse decode).
  Capture fails for ops that synchronize or allocate; the error says so.

## Writing a benchmark script

Call `bench_gpu_time` directly, as a FlashInfer benchmark does. `benchmarks.utils`
also carries the options every script shares: `add_bench_args(parser)` registers
`--warmup --iters --l2-flush --timer --hot-l2`, and `bench_kwargs(args, **overrides)`
maps them onto the API's keywords (a count of 0 becomes `None`, i.e. time-based
sizing). Nothing else sits between a script and the timer.

```python
from benchmarks.utils import add_bench_args, bench_gpu_time, bench_kwargs, bench_mode_line, quantiles

add_bench_args(parser, warmup=10, iters=30)   # --warmup --iters --l2-flush --timer --hot-l2
args = parser.parse_args()
print(bench_mode_line(args))                   # state the mode at the top of the output
times_ms = bench_gpu_time(fn, input_args=(q, k, v, out), **bench_kwargs(args))
med, p20, p80 = quantiles(times_ms)            # milliseconds
```

A number that needs a fixed backend passes the API's keywords through the
overrides, e.g. `bench_gpu_time(fn, **bench_kwargs(args, enable_profiler=True,
kernel_names=["Fmha"]))`. `flush_l2_cache` / `get_l2_cache_size` come from the same
module.

`--warmup 0` / `--iters 0` switch to FlashInfer's time-based sizing. Single-op
scripts should go through `kernel_bench_common.run_all`, which also feeds
`benchmarks/regression/reporter.py`.

Do not write Event / `zero_()` / `profile()` timing loops in a script. If the API
cannot express a measurement, extend the API. The single-use randomized arm
sampling in `bench_sageattn_phhybrid._measure` is a deliberate exception: it stays
private to that benchmark, using the shared cache sweep and device settling
helpers, with settling and warmup performed once per arm set.

## Comparing with other libraries

Name the tool the other number came from. vLLM's kernel benchmarks use
`triton.testing.do_bench` (= `"dirty"`, event timer); SGLang's GDN benchmark uses
`triton.testing.do_bench_cudagraph` (no flush: a hot-cache number); FlashInfer's
default is `"dirty"` with events, its graph path rotates.

## Tests

`tests/test_bench_gpu_time.py` checks, on the device: `"dirty"` agrees with
`triton.testing.do_bench`; cold is slower than hot and `"dirty"` slower than `"clean"`
for an L2-resident footprint; the profiler and event paths agree for a long kernel;
`kernel_names` filters; the graph path rotates and captures whole rotation cycles
(skipped where capture is unsupported); the timer is the checkout's, not the build's.
