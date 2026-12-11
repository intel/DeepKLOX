# Block-sparse attention benchmarks

`sweep_bsa.py` is the reproducible FP8/BF16 benchmark for the public Xe3P BSA
APIs. Benchmark results are local artifacts and are not versioned.

## Build

Build both BSA precisions from the repository root:

```bash
DEEPKLOX_BSA=1 \
MAX_JOBS=1 \
python setup.py build_ext --inplace
```

Run the benchmark with this checkout first on `PYTHONPATH`:

```bash
export PYTHONPATH=.
export ZE_FLAT_DEVICE_HIERARCHY=FLAT
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu
```

## Run

Use `--precision fp8|bf16`, `--tensor-layout hnd|nhd`, and `--block-size`.
`--index-mode random_rows` draws an
independent sorted, unique random mask for every metadata row (per-row top-k
of uniform noise, as in cudnn-bsa `ref/bench_bsa_ref.py`); it has no mask reuse
and is the cache worst case. Use `--index-seed` to reproduce or vary this run.

`--index-mode route` (the default, also used by `bsa.sweep` in the regression
harness) takes indices from the real router (`bsa64_routing` for
FP8, `bsa_bf16_routing` for BF16; block mean-pooling, pooled Q.K scores,
per-row top-k) on the generated Q/K, outside the timed region. With the
default `--qkv-mode iid` the pooled scores are noise, so routed masks match
`random_rows` statistically. Regression case IDs include the mask mode;
regenerate older uniform-mask baselines before comparing. `--qkv-mode video`
gives Q and K a shared smooth
per-head content field over a t-major `(t, h, w)` token grid plus iid noise,
which yields clustered, row-to-row similar routed masks like DiT video
attention. Knobs: `--video-hw H,W` (tokens per frame, default `45,80`),
`--video-corr T,H,W` (correlation lengths, default `4,8,8`; per-head jitter
0.5x-2x), and `--video-noise` (default `1`; values near `sqrt(block)` approach
random routing). `--video-tile T,H,W` (product must equal `--block-size`,
for example `1,8,8` for 64 or `4,8,8` for 256) reorders the video Q/K/V
tile-major so each route block is one 3D tile, zero-pads short edge tiles with
valid tokens first, and passes the KV valid counts as cuDNN `block_sizes`;
`--no-block-sizes` keeps the padded layout but omits them for an A/B. Rows
then report padded `q`/`kv`, the real `tokens_q`/`tokens_kv`, and
`short_kv_blocks`. The router still mean-pools whole blocks, so zero padding
scales a short tile's pooled score down. Every row also reports mask statistics: `mask_runs_mean`
(contiguous runs per row), `mask_run_len`, `mask_adjacent_overlap` (fraction of
a row's blocks shared with the next Q block, sampled) and
`mask_unique_fraction` (distinct masks among sampled rows).

```bash
python benchmarks/bsa/sweep_bsa.py --precision fp8 \
  --cases 720P_10s:2 --sparsities 0.5,0.7,0.9 --index-mode route \
  --qkv-mode video --video-corr 4,8,8 --video-noise 1 --output result.csv
```

For large FP8 random masks, the default policy can split the walk into
cache-sized KV ranges and merge FP32 partial outputs with stable softmax
weights. For debugging, `DEEPKLOX_BSA64_DEBUG_KV_PARTITIONS` overrides the
automatic count (`1` for no partitioning, up to `64`). Splitting preserves the
selected blocks but may change FP8 rounding and can slow uniform masks.
`DEEPKLOX_BSA64_DEBUG_HEAD_GROUP` overrides the automatic head group size
with a positive integer capped at the head count.
Scratch memory is approximately
`partitions * query_length * (128 * 4 + 8)` bytes, reused across heads.

The FP8 Q64 defaults target routed, per-row unique masks: the build enables
the Schraudolph fast-exp Sage softmax and the sparse index walk.
BF16 keeps the hardware exp2.
With a shared `block_sizes` row, the default sorts short KV tiles after the
full ones when the policy already partitions the walk;
`0` disables the reorder.

The FP8 Q64 scheduler sorts Q tiles within each head by the median selected
KV block, breaking ties with a mask prefix fingerprint. This changes dispatch
order, not the selected masks. Keys and the permutation are rebuilt inside
each timed API call from current metadata.

The FP8 default policy prefetches both K and V only when the K surface
is at most 32 MiB and rows select fewer than 15% of KV blocks; denser
unique rows stream past the prefetched tile and double L3 traffic. With KV
partitions the size rule applies to each partition's share of the surface.
FP8 Sage also narrows the head window and, by default, auto-selects KV
partitions: 4 for heads whose K/V is 128-160 MiB, one per 32 MiB of K/V for
larger heads unless rows select at least
45% of blocks, one per 32 MiB of K/V for 64-128 MiB K/V heads whose rows select
at least 18% of blocks, and 8 otherwise (dense rows at Skv >= 256K, or at least
1280 blocks on heads above 100 MiB). Sparser rows on heads above 160 MiB whose
K/V is at most 128 MiB use 2 partitions, or one per 32 MiB of K/V when the
partitioned walk prefetches. Heads whose K/V
stays cache-resident are not split at all (K/V up to 100 MiB; up to 128 MiB
when rows select under 25% of blocks; up to 160 MiB under 15%). Walks that do
not prefetch K and V issue the first V load before the QK product; unsplit ones
also prefetch K alone,
and KV-partitioned walks use the base-rescale mainloop. The fast-exp build
also uses base rescaling for unsplit K-only Q64 walks with 128-160 MiB of K/V
(exclusive lower bound) and under 15% of blocks selected.
The sparse walk (on with fast exp) carries the
next physical block number in the Sage 64-token index-list loop. The policy
selects base rescaling on unsplit Q64 rows below 15% density, with
or without a tile-valid mask. These rows use K-only prefetch when the
combined K/V head exceeds 32 MiB.
On these sparse unsplit walks, medium heads (over 64 MiB of Q/K/V) use four
heads per launch when their combined K/V fits in 288 MiB; larger heads keep the
narrower window.
For six-partition Q64 walks below the same density, with or without a
tile-valid mask, the scheduler uses the original Q row order. The selected KV indices,
partition edges, and reduction order do not change. With base rescaling, K+V
prefetch and precomputed partition offsets, those six partitions launch in a
single grid per head, each writing its own partial output as before.
With short tiles sorted last, full-tile partitions still launch separately on
the unchecked kernel instead of joining that grid.

```bash
python benchmarks/bsa/sweep_bsa.py --precision fp8 --block-size 64 \
  --cases 720P_10s:2 --sparsities 0.5,0.9 --index-mode random_rows \
  --warmup 2 --iterations 5 --output result.csv
```

FP8 uses paired 64-token Q/KV route blocks; BF16 uses 128-token blocks.

This focused command covers the formal regression shapes and sparsities:

```bash
python benchmarks/bsa/sweep_bsa.py \
  --precision fp8 \
  --block-size 64 \
  --tensor-layout hnd \
  --cases 720P_5s:1,720P_15s:2,720P_30s:2 \
  --sparsities 0.5,0.9 \
  --warmup 3 \
  --iterations 7 \
  --output benchmarks/bsa/fp8_hnd_xpu2.csv
```

Repeat for the other API surfaces:

```bash
python benchmarks/bsa/sweep_bsa.py \
  --precision fp8 --tensor-layout nhd \
  --block-size 64 \
  --cases 720P_5s:1 --sparsities 0.5,0.9 \
  --warmup 3 --iterations 7 \
  --output benchmarks/bsa/fp8_nhd_xpu2.csv

python benchmarks/bsa/sweep_bsa.py \
  --precision bf16 --tensor-layout hnd \
  --block-size 128 \
  --cases 720P_5s:1,720P_15s:2,720P_30s:2 \
  --sparsities 0.5,0.9 \
  --warmup 3 --iterations 7 \
  --output benchmarks/bsa/bf16_hnd_xpu2.csv

python benchmarks/bsa/sweep_bsa.py \
  --precision bf16 --tensor-layout nhd \
  --block-size 128 \
  --cases 720P_5s:1 --sparsities 0.5,0.9 \
  --warmup 3 --iterations 7 \
  --output benchmarks/bsa/bf16_nhd_xpu2.csv
```

To sweep every predefined shape, pair, and default sparsity:

```bash
python benchmarks/bsa/sweep_bsa.py \
  --precision fp8 \
  --block-size 64 \
  --tensor-layout hnd \
  --cases all \
  --warmup 3 \
  --iterations 7
```

`--scenarios` and `--pairs` provide broader filters when `--cases` is not
specified. Run `python benchmarks/bsa/sweep_bsa.py --help` for all options.

## Timing methodology

The sweep measures the formal forward APIs, not routed end-to-end attention:

| Work | FP8 formal timing | BF16 formal timing |
| --- | --- | --- |
| Q/K/V quantization | Included | Not applicable |
| Block-sparse attention | Included | Included |
| KV-block selection and metadata generation | Excluded | Excluded |
| Input allocation and initialization | Excluded | Excluded |

- Shapes use `B=1`, `H=40`, and `D=128`.
- Inputs are deterministic BF16 random tensors generated once per shape.
- Each CSV latency is the median of `--iterations` API calls timed with
  `benchmarks.utils.bench_gpu_time` (cold L2 before each call, see
  `docs/benchmarking.md`) after `--warmup` calls.
- Every timed call uses the cuDNN-compatible `BSA` method with deterministic
  caller-owned metadata; routing is never part of API latency. By default the
  metadata contains sorted unique random KV masks cycled across metadata rows,
  not the legacy evenly spaced pattern.
- HND and NHD are both timed natively. Both FP8 and BF16 use
  `layout="bhsd"` (HND) or `layout="bshd"` (NHD) on their formal forward APIs.
  FP8 requires contiguous Q/K/V in either layout.
- FP8 API latency includes dynamic Q/K/V quantization.
- Opt-in Q scheduling includes fingerprint generation and sorting in API latency.
- `selected_tops` is
  `4 * H * Sq * Skv * D * selected_fraction / latency`.
- At the same requested sparsity, different route sizes can select slightly
  different fractions after block rounding. Compare `selected_tops`, which
  normalizes by the actual selected fraction, and retain `api_ms` as the raw
  latency for diagnostics.
- `sampled_output_finite` checks the first, middle, and last output rows.

The routed `bsa_attention` API uses a replaceable Sparge-style selector: it
pools Q and K by route block, scores pooled blocks, and retains the top-k KV
blocks requested by `sparsity`. `sweep_bsa.py` intentionally bypasses that
selector with deterministic random caller-owned metadata so its latency
isolates the formal forward API. Random masks avoid the encoded-run bias of
the old constant-stride pattern, but cycling a finite mask table is not a
replacement for routed end-to-end measurement. A routed benchmark must report
selection and metadata generation separately from the formal API number.

For regression checks, compare runs with the same precision, layout, shape,
sparsity, metadata policy, warmup count, and iteration count. Re-run any
apparent slowdown greater than 2% with at least 11 iterations before treating
it as a regression.

## Output

The CSV records:

| Column | Meaning |
| --- | --- |
| `scenario`, `pair`, `q`, `kv`, `heads` | Workload identity |
| `precision`, `tensor_layout` | Selected backend and requested source layout |
| `block_size` | Paired Q/KV route block size |
| `api_layout` | Layout seen by the timed formal API |
| `api_surface` | Timed public API |
| `sparsity` | Requested fraction of KV blocks omitted |
| `selected_blocks`, `selected_fraction` | Actual block selection after rounding |
| `index_mode` | `random` or legacy `uniform` mask generation |
| `index_masks` | Number of random masks cycled across rows (`0` for uniform) |
| `index_seed` | Deterministic seed used for the cell's random masks |
| `api_ms` | Median synchronized API latency |
| `selected_tops` | Throughput over selected attention work |
| `sampled_output_finite` | Sampled output sanity check |

When `--output` is omitted, the script writes
`benchmarks/bsa/bsa_<precision>_<layout>_results.csv`. CSV and profiling files
under `benchmarks/bsa/` are intentionally kept local.

## Routing benchmark

`benchmark_bsa_routing.py` measures FP8 Route, cached-route Attention and E2E
through the original APIs. A single `--routing-policy` flag selects the
implementation: `optimized` (the default) or `legacy`.

Rebuild BSA first, then run from the repository root on the same idle XPU.
Each policy should use a fresh Python process:

```bash
for policy in legacy optimized; do
  python -m benchmarks.bsa.benchmark_bsa_routing --routing-policy "$policy" \
    --tensor-layout nhd --cases 720P_5s:1,720P_15s:2 \
    --sparsities 0.5,0.9 --warmup 5 --iterations 21 \
    --skip-without-route --skip-e2e \
    --output "/tmp/bsa_routing_${policy}.csv"
done
```
