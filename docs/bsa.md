# Block Sparse Attention (BSA)

**This is an experimental Xe3P API and is subject to change.**

## Overview

Block Sparse Attention computes non-causal scaled dot-product attention over a
block-level sparse pattern. Each query block supplies the key/value blocks that
participate in its softmax:

```math
O_i = \mathrm{softmax}_{j \in K_m}
\left(\frac{Q_i K_j^T}{\sqrt{D}}\right)V_j,
\qquad m = \left\lfloor i / \mathrm{block\_size} \right\rfloor.
```

DeepKloX provides:

- `BSA.block_sparse_attention_forward`: cuDNN-compatible BF16 forward API.
- `BSA.block_sparse_attention_fp8_forward`: cuDNN-compatible Sage FP8 forward
  API.
- `bsa_attention`: routed FP8/BF16 API for vLLM-Omni.

## Selection and execution

The formal `BSA` methods consume caller-owned sparse metadata and execute only
the selected attention work. They do not select KV blocks. FP8 quantizes BF16
Q/K/V internally using one FP32 Q scale per row, one scale per centered
16-token K block, and one V scale per channel; BF16 dispatches the input
tensors directly.

The routed `bsa_attention` API first creates metadata with a replaceable
Sparge-style policy. Q and K are pooled by route block, pooled blocks are
scored, and the top-k KV blocks implied by `sparsity` are retained for each
query block. This policy is separate from the native attention kernel and can
be replaced without changing the formal metadata contract.

FP8 routing and metadata use 64-token blocks. BF16 uses 128-token blocks. Both
backends are forward-only, non-causal MHA implementations for Xe3P.

FP8 routing keeps the original APIs. `route_optimized=True` (the default)
selects optimized routing; `False` selects
legacy pooling, scoring and selection. Optimized routing keeps pooled Q/K in
BF16 and uses BF16-input/output BMM and BF16 Top-K; legacy pooling/scoring
remain FP32. Optimized score ties prefer lower block IDs. Selected blocks can
differ between these precision policies. Odd KV-block counts are padded to an
even BMM width internally; padding is excluded from selection.
Metadata-only routing skips CPU runs in both modes, so `0` is not a full
historical-build baseline. See the
[routing benchmark](../benchmarks/bsa/README.md#routing-benchmark) for A/B
commands.

### Public integration surfaces

The `BSA` class is the cuDNN-frontend-compatible integration surface for
callers that already own sparse metadata. `bsa_attention` is the routed
vLLM-Omni integration surface for callers that want DeepKloX to select KV
blocks. Native `_C` functions are implementation details; benchmark-only
native helpers are not public APIs.

## Build

BSA is enabled by default. Both FP8 and BF16 are controlled by
the same switch:

```bash
DEEPKLOX_BSA=1 \
MAX_JOBS=1 \
python setup.py build_ext --inplace
```

Set `DEEPKLOX_BSA=0` to exclude both BSA backends.

To build only the BSA kernel group (both FP8 and BF16 backends):

```bash
DEEPKLOX_ENABLED_KERNELS=bsa \
MAX_JOBS=32 \
python setup.py build_ext --inplace
```

With the default CMake backend, the BSA backends are emitted into
`libdeepklox_sparse_attn.so`. SageAttention kernels remain in
`libdeepklox_sage_attn.so`.

Changing build configuration requires rebuilding the extension before running
tests.

## cuDNN-compatible forward

```python
import torch
from deepklox import BSA

q = torch.randn(1, 8, 1024, 128, device="xpu", dtype=torch.bfloat16)
k = torch.randn(1, 8, 2048, 128, device="xpu", dtype=torch.bfloat16)
v = torch.randn_like(k)

# BF16 uses 128-token blocks: 8 query blocks and 16 KV blocks.
q2k_block_index = torch.arange(4, device="xpu", dtype=torch.int32)
q2k_block_index = (
    q2k_block_index.view(1, 1, 1, 4).expand(1, 8, 8, 4).contiguous()
)

result = BSA.block_sparse_attention_forward(
    q,
    k,
    v,
    q2k_block_index,
    block_sparse_num=4,
)
output = result["o_tensor"]
```

Both formal APIs accept `layout="bhsd"` (default, `[B,H,S,D]` / HND) or
`layout="bshd"` (`[B,S,H,D]` / NHD). BF16 uses 128-token sparse blocks. Its
result contains `o_tensor` and `lse_tensor`; `lse_tensor` is currently `None`.

Sage FP8 uses the same metadata contract with 64-token blocks:

```python
# FP8 requires contiguous Q/K/V and metadata for 16 query blocks.
fp8_index = torch.arange(4, device="xpu", dtype=torch.int32)
fp8_index = fp8_index.view(1, 1, 1, 4).expand(1, 8, 16, 4).contiguous()

fp8_result = BSA.block_sparse_attention_fp8_forward(
    q,
    k,
    v,
    fp8_index,
    block_sparse_num=4,
)
output_fp8 = fp8_result["o_tensor"]
```

FP8 requires each Q/K/V tensor to be contiguous in the selected layout.
For native SHD inputs, create contiguous tensors in `[B, S, H, D]` order
and use the same sparse metadata:

```python
q_shd = torch.randn(1, 1024, 8, 128, device="xpu", dtype=torch.bfloat16)
k_shd = torch.randn(1, 2048, 8, 128, device="xpu", dtype=torch.bfloat16)
v_shd = torch.randn_like(k_shd)

output_shd = BSA.block_sparse_attention_fp8_forward(
    q_shd,
    k_shd,
    v_shd,
    fp8_index,
    block_sparse_num=4,
    layout="bshd",
)["o_tensor"]
```

The FP8 wrapper quantizes BF16 inputs internally using one FP32 Q scale per
query row, one scale per mean-centered 16-token K block, and one V scale per
channel. It returns a contiguous BF16 `o_tensor` in the input layout.

Contiguous inputs with nonzero storage offsets are supported. Preparation
selects scalar reads when input alignment does not satisfy vector or
block-2D load requirements; normally aligned inputs retain the fast path.

Every scale is stored as FP32 and uses `max(absmax, 1e-3) / 448`.
Q normalization rounds the scale, reciprocal, and product to BF16 before
E4M3 conversion. K is centered by its FP32 sequence mean per head/channel;
its normalized values are rounded from FP32 to E4M3. V normalization rounds
the reciprocal and product to BF16 before E4M3 conversion. For a partial K16
block, the absmax includes zero-filled raw rows after mean subtraction;
the packed output padding itself remains zero.

K centering changes each query's logits by a row-constant offset, so the
softmax needs no mean-correction term. This scaling recipe differs from the
previous shared-Q-tile/common-K approximation. Quantization accuracy depends
on the inputs; matching the scaling contract does not imply identical output
to attention on the original BF16 inputs.

The FP8 Sage softmax evaluates `2^x` with the Schraudolph exponent-field
approximation: exact at each row maximum and up to 6% high elsewhere, which
largely cancels in the normalization. BF16 always uses the hardware `exp2`.

Q, K, and V preparation runs on coordinated SYCL queues so independent
quantization stages can overlap. Event dependencies preserve the caller's
stream ordering before the sparse attention kernel consumes the results.
The FP8 mainloop can also use a compact representation of uniformly strided
KV-block indices; callers still provide the same sparse metadata.

### Sparse metadata

| Argument | Shape | Dtype | Meaning |
| --- | --- | --- | --- |
| `q2k_block_index` | `(1, H, N_q, K_max)` | `int32` | KV-block IDs; only each active prefix is read |
| `block_sparse_num` | scalar | Python `int` | Fixed active-prefix length for every query block |
| `q2k_block_nums` | `(1, H, N_q)` | `int32` | Per-query-block active-prefix lengths |
| `block_sizes` | `(N_kv,)`, `(1, N_kv)`, or `(1, H, N_kv)` | `int32` | Valid tokens in each physical KV block |

Here `N_q = ceil(S_q / block_size)` and
`N_kv = ceil(S_kv / block_size)`. Provide at most one of
`block_sparse_num` and `q2k_block_nums`; when both are omitted, all `K_max`
entries are active. Active block IDs must be unique and in `[0, N_kv)`.

`block_sizes` follows the cuDNN contract: block `b` keeps its first
`block_sizes[b]` keys and the rest are padding, e.g. edge tiles of a 3D
(t, h, w) token tiling. Values must be in `[0, block_size]`; referenced blocks
should have at least one valid key, and a query row whose referenced keys are
all padding is undefined. When `block_sizes` is omitted or describes only full
blocks plus the natural sequence tail, the default kernel runs unchanged.
Otherwise a separate kernel instantiation loads one valid count per visited
64-key tile and masks the padded keys, which costs roughly 2-25% depending on
density. On the FP8 block-64 path, when one `block_sizes` row is shared by all
heads and the launch policy already splits the KV walk into partitions, K/V
tiles are reordered internally as [full..., short..., last] so full-only
partitions run the default kernel; this changes low-order output bits only.
For debugging, `DEEPKLOX_BSA64_DEBUG_SHORT_TILES_LAST=0` disables the reorder.
On the FP8 path, padded K/V rows still enter the Sage K mean and the K/V
scales, so zero padding preserves the most precision. Reusing the
same `block_sizes` tensor on the same XPU stream can reuse prepared counts;
version-tracked in-place writes invalidate them. Tensors created in
`torch.inference_mode()` lack a version counter and are not cached. Empty rows,
GQA, custom softmax scales, split-K, and CLC are not supported.

## Routed vLLM-Omni API

```python
from deepklox import bsa_attention

output = bsa_attention(
    q_nhd,
    k_nhd,
    v_nhd,
    tensor_layout="NHD",
    sparsity=0.5,
    precision="fp8",  # "fp8" or "bf16"
)
```

`bsa_attention` creates sparse metadata and executes attention in the input
layout. Unlike the formal APIs, it uses `tensor_layout="HND"` or `"NHD"`
rather than `layout="bhsd"` or `"bshd"`. FP8 uses 64-token blocks; BF16 uses
128-token blocks. `block_size` may be omitted and is inferred from `precision`.

## Current support

| Feature | FP8 | BF16 |
| --- | --- | --- |
| Input/output dtype | BF16 | BF16 |
| Head dimension | 128 | 128 |
| Sparse block size | 64 | 128 |
| Direct API layout | BHSD or BSHD | BHSD or BSHD |
| Routed API layout | HND or NHD | HND or NHD |
| Batch | 1 | 1 |
| Attention type | MHA | MHA |
| Backward | No | No |

All Q/K/V tensors must be rank 4, reside on the same XPU, and have matching
batch, head, and K/V sequence dimensions.

## Benchmark and tests

Set `PYTHONPATH` to this checkout when using an editable installation, and
select the intended XPU before running either command. A full sweep of the
formal FP8/HND API covers both pairs of each 5s-30s scenario at sparsities
0.5-0.9:

```bash
PYTHONPATH=. ZE_AFFINITY_MASK=1 \
ZE_FLAT_DEVICE_HIERARCHY=FLAT ONEAPI_DEVICE_SELECTOR=level_zero:gpu \
python benchmarks/bsa/sweep_bsa.py \
  --precision fp8 --tensor-layout hnd \
  --warmup 3 --iterations 11 \
  --output benchmarks/bsa/fp8_hnd_all.csv
```

For BF16/HND, change `--precision bf16` and the output filename. For NHD with
either precision, use `--tensor-layout nhd` and update the output filename.
To isolate the two 5s pairs, add `--scenarios 720P_5s`; for selected sparsities,
add `--sparsities 0.5,0.9`. The CSV reports median synchronized API latency and
TOPS over selected attention work. It includes dynamic Q/K/V quantization for
FP8, but excludes sparse-block selection and input generation. Both precisions
time HND and NHD inputs natively via `layout="bhsd"` and `layout="bshd"`,
respectively, without NHD-to-HND conversion. See
[`benchmarks/bsa/README.md`](../benchmarks/bsa/README.md). Compare runs only on
the same physical device with the same shapes, metadata, and timing options.

```bash
PYTHONPATH=. ZE_AFFINITY_MASK=1 \
ZE_FLAT_DEVICE_HIERARCHY=FLAT \
ONEAPI_DEVICE_SELECTOR=level_zero:gpu \
pytest -q tests/test_bsa.py
```

