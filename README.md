<h1 align="center">Deep Kernel Library Optimized for XPU (DeepKLOX)</h1>

<p align="center"><b>Optimized kernels for Intel XPU, inspired by FlashAttention and FlashMLA.</b></p>

<p align="center">
  <a href="#overview"><b>Overview</b></a> |
  <a href="#core-features"><b>Core Features</b></a> |
  <a href="#quick-start"><b>Quick Start</b></a> |
  <a href="#build-from-source"><b>Build</b></a> |
  <a href="docs/advanced_build_options.md"><b>Advanced Options</b></a> |
  <a href="docs/configuration.md"><b>Configuration</b></a> |
  <a href="#test"><b>Test</b></a> |
  <a href="#security"><b>Security</b></a>
</p>

## Overview

DeepKLOX extends FlashAttention-style interfaces for Intel XPU and focuses on
production-oriented attention kernels including MHA/GQA/MQA, MoE Gemm, sparse attention like
DSA/QSA/BSA (Block Sparse Attention), SageAttention, GDN, KDA and other kernels.

## Core Features

All kernels are optimized for Intel GPU D-Series (formerly Crescent Island) (Xe3P).

### Attention

- **MHA / GQA / MQA** (BF16; FP8/MXFP8 Q/K/V; FP16 Q with FP8 KV cache; BF16
  output): prefill and decode with varlen,
  paged KV cache (page size 16-512) and causal mask, split-KV decode, head dims
  64/72/96/128/192/256/512.
- **Sparse MLA Prefill** (`bfloat16` Q, BF16 or FP8 KV cache): DSA (DeepSeek
  Sparse Attention) prefill for DeepSeek V3.2 and V4/V4.1 with BF16 KV; packed
  KV-cache prefill supports V3.2 FP8, V4.1 MXFP8 and `V32_NO_ROPE_RAW` layouts.
- **Sparse MLA Decode** (`bfloat16` Q, FP8 KV cache): DSA decode for the
  DeepSeek V3.2, V4 and V4.1 KV-cache layouts and `V32_NO_ROPE_RAW` (512 B/token
  of unscaled e4m3, no scales, no RoPE), with attention sink, extra KV cache and
  per-batch top-k length.
- **MQA Logits** (`fp8`, `mxfp8`, `mxfp4`): DSA indexer logits, in dense,
  paged and sparse variants.
- **Gated MLA GEMM** (`bfloat16`): MLA output projection with the sigmoid gate
  fused into the GEMM epilogue.

### SageAttention

- **SageAttention V1** (INT8 QK + MXFP8 PV): opt-in `sageattn` prefill backend
  selected with `precision="int8"`/`"v1"`, the `fmt="int8_mxfp8"` quant/attend
  split, and the `sageattn_varlen` backend.
- **SageAttention V2** (FP8 / MXFP8): default `sageattn` prefill backend
  (MXFP8 on Intel GPU D-Series), FP16/BF16 inputs,
  optional V smoothing, Hadamard Q/K rotation and `return_lse`.
- **SageAttention V3 Hybrid** (MXFP4 Q/K + MXFP8 P/V): `sageattn_v3_hybrid`,
  BF16 in/out, B=1, D=128/256, non-causal, any sequence length.
- **SageAttention V3 pure-MXFP4** (MXFP4 QK and PV): `sageattn_v3`, BF16
  in/out, B=1, D=128, non-causal, any sequence length, optional `return_lse`.
- **Per-head hybrid SageAttention** (FP8 / MXFP4 + BF16 outlier heads):
  `sageattn_phhybrid` keeps the outlier heads in BF16 or MXFP8 and quantizes
  the rest.

See [docs/sageattn_v3.md](docs/sageattn_v3.md).

### Sparse attention

- **BSA** (FP8 64-token blocks, BF16 128-token blocks; BF16 in/out):
  block-sparse attention with a cuDNN-frontend-compatible API, B=1, D=128,
  non-causal. See [docs/bsa.md](docs/bsa.md).
- **Sparge** (`bfloat16`/`float16`): SpargeAttn router plus block-sparse
  execution on the MHA prefill and SageAttention V3 backends.
- **QSA** (BF16 Q with BF16 or FP8 KV cache, or full FP8 Q/K/V): Qwen sparse
  paged attention (head_dim 256) for prefill and decode, plus BF16 and FP8
  paged indexer scoring.

### Linear attention

- **GDN** (`bfloat16`, FP32/BF16 state): Gated DeltaNet prefill, decode, MTP
  and verify, with the fused causal conv1d front end and gating. See
  [docs/gdn.md](docs/gdn.md).
- **KDA** (`bfloat16`, FP32/BF16 state): Kimi Delta Attention prefill, decode
  and MTP, with FlashKDA as the default prefill backend. See
  [docs/kda.md](docs/kda.md).
- **Causal Conv1d** (`bfloat16`, BF16/FP32 state): standalone varlen depthwise
  causal conv1d (+ SiLU) for linear-attention front ends.

### MoE

- **MoE GEMM** (BF16, FP8, MXFP4, W4A8, INT4 x INT8): grouped GEMM for MoE
  experts. FP8 supports per-tensor, 128x128 block and MX block scales. Expert
  weights are prepacked with `deepklox.prepack_moe_weights_xe3`.
- **Fused MoE** (MXFP4 or BF16/FP16 experts): a whole MoE block decode in one
  persistent kernel (up to 16 tokens for MXFP4, 4 for BF16/FP16), with
  in-kernel softmax or sigmoid routing and an optional shared expert.
- **Router GEMM** (BF16 activations, BF16x2 weights): FP32-accurate router GEMM
  from a BF16 high/low weight split.

### Hyper-connections

- **mHC** (`bfloat16`): DeepSeek V4 Manifold-Constrained Hyper-Connections
  (`pre`/`post`/`head_fused`/`fused_post_pre`).
- **iHC** (`bfloat16`): hyper-connection `pre`/`post`/`head`/`fused_post_pre`.
- **HC** (`bfloat16`): hyper-connection SiLU, gate mix, combine and
  combine + norm.

### Norm and quantization

- **Fused norm**: RMSNorm/LayerNorm fused with residual add, RoPE and INT8,
  FP8, MXFP8 or MXFP4 quantization, including the DeepSeek V4
  Q-norm/RoPE/KV-insert path and grouped Gemma RMSNorm.
- **PLE Gate** (`bfloat16`): fused gate and normalization.
- **K-pool** (FP8): Hadamard-128 rotation with FP8 quantization, and pooled-K
  compression into the paged KV cache for prefill and decode.

### Convolution

- **Conv3d** (`bfloat16`, FP32 accumulation): 3x3 spatial with a temporal size
  of 3 or 1 (and batched 2-D), stride 1, zero padding 0 or 1 inside the op,
  cached causal frames read in place. `conv3d_cl` for channels-last inputs
  (optional fused bias + residual), `conv3d_cf` for channels-first inputs in
  oneDNN's summation order (bit-identical on the Wan2.2 VAE decoder shapes).
  See [docs/conv3d.md](docs/conv3d.md).

## System requirements

| Component | Requirement |
|---|---|
| GPU | Intel GPU D-Series (Xe3P) |
| OS | Linux x86_64 |
| GPU driver | Intel GPU driver with Xe3P support |
| Compiler / runtime | Intel oneAPI DPC++ >= 2026.2 (Intel OMIX 0.5), IGC >= 2.43.9, matching the PyTorch XPU runtime |
| Python | 3.14 |
| PyTorch | `torch==2.16.0+xpu` (see [requirements.txt](requirements.txt)) |
| Build tools | CMake >= 3.26, Ninja |

> **Note:** Intel OMIX 0.5.0 ships IGC 2.41, which crashes or miscompiles some
> Xe3P kernels (e.g.,
> `mqa_logits`, `sageattn` v2). Overlay the public IGC 2.43.9
> (`intel-igc-core-2`, `intel-igc-opencl-2`) packages as shown in
> [Dockerfile.xpu](Dockerfile.xpu).

## Quick start

### Install dependencies

```shell
uv pip install -r requirements.txt
```

### Prepare oneAPI environment

```shell
# Make sure oneAPI version is compatible with the installed PyTorch XPU package
source /opt/intel/oneapi/setvars.sh
```

### Dockerfile usage

```shell
docker build -t deepklox:xpu -f Dockerfile.xpu .
docker run --rm -it \
  --device /dev/dri:/dev/dri \
  --group-add "$(getent group render | cut -d: -f3)" \
  -v /dev/dri/by-path:/dev/dri/by-path \
  --ipc=host \
  --entrypoint /bin/bash \
  deepklox:xpu
# inside the container, from a checkout of this repository
uv pip install -r requirements.txt
```

### Build from source

```shell
uv pip install --no-build-isolation -e . -v
```

### Build wheel

```shell
uv build --no-build-isolation --wheel -v
```

## Advanced build options

Detailed build switches and examples, including `GPU_ARCHS`,
`DEEPKLOX_ENABLED_KERNELS`, MHA specialization filters, and
`MAX_JOBS` / `SYCL_THREADS` tuning, are documented in
[docs/advanced_build_options.md](docs/advanced_build_options.md).

## Runtime configuration

DeepKLOX works with no runtime configuration. The defaults are the tested and
secure configuration, and production deployments do not need to set any
environment variable. The optional `DEEPKLOX_*` and kernel tuning variables,
with their defaults and security impact, are listed in
[docs/configuration.md](docs/configuration.md).

## Secure deployment

- DeepKLOX runs with the privileges of the calling process (vLLM, SGLang,
  PyTorch). Run that process as a non-root user with only the access it needs
  to the GPU (`/dev/dri`, `render` group).
- In production containers, do not use `--privileged`, `--network=host` or
  `--ipc=host` unless the deployment requires them.
- Only the operator should be able to set the environment of the inference
  process. Do not set variables marked **Debug** in
  [docs/configuration.md](docs/configuration.md), and keep the **Validation**
  checks at their defaults.
- Kernels expect well-formed tensors (shapes, dtypes, devices, block tables,
  sequence lengths, top-k indices). Validate untrusted input in the calling
  framework before passing it to DeepKLOX.
- Install DeepKLOX and its dependencies only from trusted sources.

## Unit tests

```shell
# GQA
python -m pytest tests/test_flash_mha_prefill_fp8.py -v
python -m pytest tests/test_flash_mha_decode_fp8.py -v

# Sparse MLA
python -m pytest tests/test_flash_mla_sparse_prefill.py -v
python -m pytest tests/test_flash_mla_sparse_decode_fp8.py -v

# MQA logits
python -m pytest tests/test_mqa_logits.py -v

# MHC (DeepSeek V4 Manifold-Constrained Hyper-Connections)
python -m pytest tests/test_mhc.py -v

# KDA
python -m pytest tests/test_kda.py -v
python benchmarks/benchmark_kda.py --check
```

See [docs/kda.md](docs/kda.md) for KDA prefill backends and benchmarks.

## Security

To report a security vulnerability, follow [SECURITY.md](SECURITY.md). Do not
open a public issue for it.