# xe_3_phhybrid — per-head hybrid FlashAttention (Intel GPU D-Series (formerly Crescent Island) / Xe3)

Decouples the head dimension into two subsets: a small set of $K$ **outlier heads**
that stay in uncompressed **BF16**, and the remaining $H-K$ **main heads** that run
through a high-density low-precision FMHA engine (**FP8 E4M3**, **Pure-MXFP4**, or
**Hybrid-MXFP4/MXFP8**), writing directly into **one** unified output tensor:

| path | heads | operands | kernel engine options |
| --- | --- | --- | --- |
| main | $H-K$ heads (arbitrary indices) | Quantized to FP8, Pure-MXFP4, or MXFP4/MXFP8 | FP8 DPAS, V3 Pure (`pure_forward_packed`), or V3 Hybrid (`hybrid_forward_packed`) |
| outlier | $K$ heads (arbitrary indices) | Untouched BF16 | Native BF16 DPAS (`launch_bf16_outlier`) |

Outlier heads are determined dynamically at runtime based on $K$-amax ($\text{amax}(K_h)$). The Amax scan reads only $K$, minimizing memory traffic and kernel latency.

The chosen outlier heads are **not** restricted to a trailing range `[H-K, H)`; they can be any arbitrary, non-contiguous subset of heads in `[0, H)`.

## Input contract

The public `sageattn_phhybrid` API accepts packed BF16 HND or NHD tensors with
`B=1`, `Hq=Hkv`, and `D=128`. Q may use query length `Sq` while K and V share a
different KV length `Skv`; outlier selection scans K over `Skv`, and the BF16
output has Q's sequence length and layout. This supports non-causal
cross-attention as well as self-attention. K and V must have identical shapes,
and each operand must be contiguous in the selected HND/NHD layout.

## Main-head execution architectures

All three `main_head_method` choices use a single main FMHA launch with a
device-side `head_map`; BF16 outliers are dispatched per contiguous run.

### 1. V3 Pure & V3 Hybrid: Single-Main-Launch with in-kernel `head_map`

For `main_head_method="v3_pure"` (Pure-MXFP4) and `main_head_method="v3_hybrid"` (MXFP4 Q/K + MXFP8 P/V):

- **In-Place Quantization Compaction**: The $H-K$ main heads are packed densely into compact slot order $s \in [0, H-K)$ in device MXFP4 / MXFP8 buffers. The quantizers read directly from original source heads via device-side `head_map[s]` (`slot_to_head` mapping), eliminating any intermediate BF16 gather buffers.
- **Single FMHA Launch**: Dispatches **exactly one** unified FMHA launch for all $H-K$ main heads (`num_heads_q = H-K`), regardless of whether the main heads form contiguous blocks or arbitrary scattered slots.
- **Direct Output Scattering**: The FMHA epilogue maps scheduled slot `head_q` directly to original head `o_head = head_map ? head_map[head_q] : head_q`:
  - In **NHD** (`[B, S, H, D]`): Block-2D stores write directly into strided global memory at `n * (H*D) + o_head * D + d` with zero staging copy and zero secondary scatter kernel.
  - In **HND** (`[B, H, S, D]`): The crop epilogue kernel maps slot index $s$ to original head `head_map[s]` and scatters directly into the output tensor.
- **Outlier Heads**: Dispatched via `launch_bf16_outlier` for each contiguous run of outlier heads (or single outlier heads), writing directly to original head offsets in the same output buffer.

### 2. FP8: Single-Main-Launch with in-kernel `head_map`

For `main_head_method="fp8"` (E4M3, `fp8_scale_mode="per_head"` by default;
`"per_tensor"` is also supported):

- **Quantization**: Raw K-only calibration selects outliers and seeds Q/K/V
  scales; three operand quantization launches pack the main heads into compact
  FP8 buffers. This is not independent calibration of all three operands.
- **Single FMHA Launch**: `launch_fp8_main` covers all main slots, including
  arbitrary non-contiguous original heads. Its `head_map` maps each compact slot
  back to the original output head.
- **Outliers**: `launch_bf16_outlier` handles each contiguous run directly in
  the same output buffer.

## Zero-copy output

None of the paths uses intermediate full-tensor gather buffers or host-side recombine passes:
- **V3 Pure / V3 Hybrid**: Zero-copy is achieved in-kernel per tile via `head_map` indirection during the block-2D store (NHD) or the parallel crop pass (HND).
- **FP8**: The main FMHA uses `head_map` to write original head positions in
  the caller's output layout; BF16 outlier runs write their assigned positions
  in that same tensor.
`tests/test_sageattn_phhybrid.py` verifies non-contiguous outlier head preservation and accuracy across all methods and layouts.

## Layout

Both `HND` (`[B,H,S,D]`) and `NHD` (`[B,S,H,D]`) are fully supported and validated across all precision modes (`fp8`, `v3_pure`, `v3_hybrid`):
- For **V3 Pure** and **V3 Hybrid**, the direct NHD 16-bit block-2D store completely bypasses FP32 staging and crop passes: it is the highest-throughput NHD path.
- For **FP8**, the FP8 operand layout is an independent knob (`Options::fp8_nhd`), because those tensors are freshly written by the quantizer and need not match the input layout:

| input/output | FP8 operands | FP8 path | BF16 path |
| --- | --- | --- | --- |
| HND | HND | passes the gate | passes the gate |
| NHD | **HND** | **passes the gate** | passes the gate |
| NHD | NHD | misses the gate | passes the gate |

In NHD the K/V rows step by `H*D` elements instead of `D`, turning each K panel
into scattered cache lines. The FP8 path — 39 heads, bandwidth-bound — loses
~2% to that and drops below the 500 gate; the BF16 path is unaffected because a
single head's K/V is reused across every Q tile. So an NHD caller clears both
gates by quantizing to HND. The output always stays in the caller's layout.

## Quantizer (`phhybrid_quant.hpp`)

FP8 uses E4M3 (RNE + saturate), with per-head scales by default or optional
per-tensor scales:

1. **`HeadAmax`** — one raw K-only scan writes per-head partial maxima.
   Host reduction and top-K selection produce the compact slot map. K's
   main-head calibration seeds the Q, K, and V scales: per slot in
   `"per_head"` mode, or shared across main heads in `"per_tensor"` mode.
   Q and V do not receive independent amax scans.
2. **`QuantMain`** × 3 — separate streaming reads of Q, K, and V convert only
   mapped main heads to compact FP8. HMT-off conversion uses vec8 with
   `grf_size<512>`; HMT Q/K conversion is described below.

Historical measured pipeline (amax + 3×quant), `B=1 H=40 K=1 S=18000 D=128`:
effective bandwidth comfortably over the pipeline gate; `kSeqChunk=128`
wins over 64 and 256 on the test device, so it stays the default.

## Per-call HMT

The `hmt: Optional[bool] = None` argument to `sageattn_phhybrid` defaults to
`True` for `main_head_method="fp8"` and `main_head_method="v3_pure"`, and
`False` for `main_head_method="v3_hybrid"`. Even when enabled, HMT is
automatically disabled if `head_dim` is not supported by HMT for the selected
method. The public interface requires packed BF16 Q/K/V of
identical shape on the same XPU, B=1, D=128, S>0, and `1 <= H <= 128`:
HND `[1,H,S,128]` or NHD `[1,S,H,128]`, with `0 <= outlier_heads < H`.
Output is BF16 in the input layout.

For **FP8**, each main-head Q/K row receives a normalized full-row FP32
Walsh–Hadamard transform (FWHT), fused into its existing quantization launch.
Both the transform and FP8 conversion use **vec32 / WG256 / GRF512 / SG32**.
HMT-off quantization and V retain vec8; V and BF16 outliers are not rotated.
At the supported D=128, only Q/K dequantization scales receive a conservative
**16× margin**, with reciprocal adjustment during quantization; V's scale is
unchanged. There is no extra calibration pass, launch, or intermediate HMT
tensor.

Calibration and outlier ranking remain based on **raw K only**. The margin
covers normalized FWHT peak growth relative to that range, not arbitrary Q
values exceeding K's calibration range. It is not a guarantee against clipping
or an accuracy guarantee. No-extra-launch fusion is not a claim that HMT is
universally free, and V3 Hybrid performance/accuracy results do not establish
FP8 results. See [Phhybrid FP8 HMT](../../../docs/sageattn_v3.md#phhybrid-fp8-hmt)
for details and off/on comparisons.

## Files

- `phhybrid_fwd.cpp` — the forward bridge and dispatcher. Implements the
  single-main-launch architecture with device-side `head_map` for `fp8`,
  `v3_pure`, and `v3_hybrid`.
- `phhybrid_quant.hpp` — K-only `HeadAmax` for the public FP8 path +
  `QuantMain` kernels, host `select_outliers` (top-K by K, Q, or QK amax), and
  the `run_partition_*` helpers + `Partition`.
- `phhybrid_fmha.hpp` — the standalone launcher for FP8 main and BF16 outlier tiles.
  `FmhaCore<Tile, ElementQ, K, V, O, Causal>` builds one fully typed FMHA instantiation;
  `launch_fp8_main` / `launch_bf16_outlier` / `launch_hybrid` are the entry points.
- Python user interface: `deepklox.sageattn_phhybrid` in `deepklox/phhybrid_interface.py`,
  validated by `tests/test_sageattn_phhybrid.py` and benchmarked by
  `benchmarks/bench_sageattn_phhybrid.py`.

## Build & run

Build with `phhybrid` enabled and run the Python test suite and benchmark:

```shell
DEEPKLOX_ENABLED_KERNELS=sageattn DEEPKLOX_SAGEATTN_PHYBRID=1 \
  uv pip install --no-build-isolation -e .

# Correctness and HMT / cross-attention regressions
python -m pytest tests/test_sageattn_phhybrid.py -q

# End-to-end and per-phase breakdown benchmark (FP8, v3_pure, v3_hybrid)
ZE_AFFINITY_MASK=0 python benchmarks/bench_sageattn_phhybrid.py \
  --heads 40 --seq-length 75600 --tensor-layout NHD \
  --main-head-method fp8 --compare-hmt --breakdown

ZE_AFFINITY_MASK=0 python benchmarks/bench_sageattn_phhybrid.py \
  --heads 40 --seq-length 75600 --tensor-layout NHD \
  --main-head-method v3_pure --compare-hmt --breakdown
```

## Tile selection

The hybrid split makes the main head count `H-K`, frequently odd (39 for
`H=40, K=1`), which quantizes badly against the device's concurrent-WG count.
Grid = `ceil(S/BLK_Q) * heads` WGs, so a smaller Q tile buys more waves and a
shorter tail. Four kinds are swept at runtime: 512 / 256 / 128 / 64 rows.

A 512-row tile with a 128-wide K panel (the `xe_3` SageAttention tiling) was
tried and measured far slower — it does not fit the 512-GRF budget here and
spills. It is deliberately not offered.

## Performance

Absolute throughput is not quoted here: it depends on the device, its clock
state and how many other work groups are resident, and it is tracked with the
internal benchmark suite instead. The design points above are covered by
`tests/test_sageattn_phhybrid.py` (accuracy and outlier-head preservation across
`fp8` / `v3_pure` / `v3_hybrid`, HND and NHD).

## Numerics

`--check` compares against an independent CPU fp32 SDPA on the BF16-rounded
inputs, using whole-head relative L2. Per-element relative error is useless
here: softmax outputs are near zero almost everywhere and FP8 noise dominates
the ratio.

| path | relL2 |
| --- | ---: |
| BF16 outlier head | 0.0017 |
| FP8 main heads | 0.091–0.095 |

The historical FP8 figure is for the per-tensor path, not an FP8 HMT accuracy
claim or a measurement of the current per-head default:
P is stored directly as E4M3, whose smallest normal is 2⁻⁶ and whose subnormals
reach 2⁻⁹ with one or two significant bits. Test inputs are therefore amplified
so the softmax is reasonably peaked — with unit-variance inputs over 1024 keys,
`P ≈ 1/S ≈ 0.001` lands in that subnormal band and makes *any* E4M3-P
implementation look broken.
