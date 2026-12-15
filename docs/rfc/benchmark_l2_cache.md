# RFC: L2 cache rules for DeepKLOX kernel benchmarks

## Background

Kernel benchmark numbers should be reproducible and comparable across devices. A cold-cache measurement alone does not fully
specify the benchmark: the state of the unrelated cache lines displaced by the
op also affects its measured latency. In general, an L2 cache has 3 states that impact our discussion: clean, dirty, and invalid.

### Cache-line states

| State | Meaning | Cost when evicted by new data |
|---|---|---|
| Invalid | Contents are not valid | No write-back |
| Clean | Contents match global memory | No write-back |
| Dirty | Contents are newer than global memory | Write-back |

A write-back cache can leave lines dirty after a store. When the next op
displaces those lines, their write-back can consume memory bandwidth.

### Cold cache

Cold cache means the op's inputs and outputs are unlikely to be resident in
L2, so their first accesses miss. It does not mean L2 is empty. L2 may be full
of unrelated lines, and the cost of evicting those lines depends on whether
they are clean or dirty.

## Options

Before each timed call, sweep an unrelated buffer to evict the op's data.
The sweep itself is outside the timed region. The sweep method determines
the cache state inherited by the op.

| | Option 1: clean and valid | Option 2: dirty and valid |
|---|---|---|
| Method | Read-only sweep, such as `buf.sum()` | Write sweep, such as `buf.zero_()` |
| Buffer size | At least twice the device's L2 size | At least twice the device's L2 size |
| Inherited write-back charged to the op | None | Dirty lines displaced by the op, up to `min(footprint, L2 size)` |
| Interpretation | Optimistic: excludes a predecessor's residual write-back | Pessimistic: models an entirely dirty L2 |
| Advantages | Isolates the op's own traffic; avoids dependence on background write-back | Comparable with common Triton and FlashInfer measurements; simple implementation |
| Limitations | Summing isolated op times can underestimate pipeline time | Inherited write-back depends on footprint and L2 size, not only kernel quality |

An entirely dirty L2 is an extreme case. In a real pipeline, the predecessor's
output bounds the residual dirty data it leaves behind. Neither option alone
guarantees that summing isolated kernel latencies reproduces model latency.

### Rules common to both options

- Never include the sweep itself in the timed region.
- Query the cache size per device; do not hard-code the flush-buffer size.
- Use a flush buffer at least twice the queried cache size.
- Do not charge the current call for its output that remains dirty in L2 at
  completion. That data is written back by a later sweep or consumer. 

## Community practice

| Tool/path | Method observed in the RFC | Classification |
|---|---|---|
| Triton `do_bench` | Zero a 256 MB integer buffer before each timed iteration | Option 2 |
| FlashInfer event and CUPTI paths | Zero a buffer sized to twice L2 before each timed iteration | Option 2 |
| FlashInfer CUDA Graph path | Rotate cloned inputs/outputs using a five-times-L2 threshold; no per-call sweep | Rotation: a mixture of clean inputs and dirty outputs |
| DeepGEMM-style `bench_kineto` in FlashInfer's utility module | Zero an 8 GB buffer before profiling the target kernel | Option 2 |

The RFC found both read-only and write sweeps in DeepKLOX, with inconsistent
buffer sizes. Its historical observation about insufficient flush sizes on
PVC is motivation for querying cache size, not a statement of current device
support.

### Upstream evidence

- [Triton testing utilities](https://github.com/triton-lang/triton/blob/main/python/triton/testing.py):
  `do_bench` invokes cache clearing before the timed call.
- [Triton NVIDIA driver](https://github.com/triton-lang/triton/blob/main/third_party/nvidia/backend/driver.py):
  `get_empty_cache_for_benchmark` and `clear_cache` provide the write sweep.
- [FlashInfer testing utilities](https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/testing/utils.py):
  the default dispatch uses `bench_gpu_time_with_cuda_event`; its event and
  CUPTI paths place `buffer.zero_()` before timing the target call.
- In the same FlashInfer module, `bench_gpu_time_with_cudagraph` uses
  `calculate_rotation_count` rather than a write sweep, while `bench_kineto`
  performs a large write sweep before the target function.

## Decisions

| Item | Decision |
|---|---|
| Default cache policy for KPI numbers | Option 2: dirty and valid |
| Automatically report the other option or the difference | No |

Use the dirty sweep for headline performance numbers and cross-device
comparisons. The decision favors a consistent community-comparable policy
that accounts for inherited write-back, rather than reporting only an op's
isolated traffic.
