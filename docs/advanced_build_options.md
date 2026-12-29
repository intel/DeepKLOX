# Advanced Build Options

The XPU build path supports architecture-specific builds and kernel-group
selection through environment variables.

Unless noted otherwise, examples below use `uv pip install --no-build-isolation -e . -v`.

## 1. XPU architecture selection

`GPU_ARCHS` accepted values:

- `native` (default, resolves to `cri`)
- `cri`

Notes:

- DeepKLOX only builds for Intel GPU D-Series (formerly Crescent Island) (Xe3P). The former Xe2 targets (`pvc`, `bmg`,
  `bmg-g21-a0`, `bmg-g31-a0`) are no longer accepted.
- The resolved arch sets `TORCH_XPU_ARCH_LIST`.

Examples:

```shell
# Default: AOT build for Intel GPU D-Series
uv pip install --no-build-isolation -e . -v

# Explicit
GPU_ARCHS=cri uv pip install --no-build-isolation -e . -v
```

## 2. Intel GPU D-Series build flow

Notes:

- Builds use the pinned sycl-tla submodule under `third-party/` (path in `.gitmodules`).
- `XPU_BUILD_WITH_XE3P` used to select between the Xe2 and the Xe3P build. It
  is now ignored when unset or `1`, and rejected for any other value because
  the Xe2 build no longer exists.

```shell
uv pip install --no-build-isolation -e . -v
```

## 3. Selectively compile kernel groups

`DEEPKLOX_ENABLED_KERNELS` allows building only specific kernel groups,
which can reduce build time and binary size.

### Command-line aliases

A direct `python setup.py ...` invocation also accepts these flags. Each one
sets the corresponding variable and is then consumed, so the environment form
stays authoritative and a flag can never do something the variable cannot:

> **Why this table still exists.** This change set removes the *runtime*
> `DEEPKLOX_*` switches (`DEEPKLOX_BSA_*`, `DEEPKLOX_SAGE_V3_PURE_*`,
> `DEEPKLOX_SAGEATTN_PHYBRID_*`, the V2 kernel-variant switches, ...) and
> replaces them with call parameters, so the documentation for those is gone.
> The variables below are a different class: they are **build-time** selection
> consumed by `setup.py` while it generates and compiles sources. The kernel
> generators run as `subprocess` children, which inherit the parent
> environment, so these must remain environment variables -- a Python argument
> cannot cross that process boundary. The alias column is a convenience layer
> on top, not a second mechanism.

| flag | variable |
| --- | --- |
| `--kernels=a,b` | `DEEPKLOX_ENABLED_KERNELS` |
| `--sageattn-head-dims=64,128` | `DEEPKLOX_SAGEATTN_HEAD_DIMS` |
| `--sageattn-dtypes=bf16` | `DEEPKLOX_SAGEATTN_DTYPES` |
| `--sageattn-v2-head-dims=128` | `DEEPKLOX_SAGEATTN_V2_HEAD_DIMS` |
| `--sageattn-v2-backends=mxfp8` | `DEEPKLOX_SAGEATTN_V2_BACKENDS` |
| `--sageattn-only=v3-hybrid` | `DEEPKLOX_SAGEATTN_V3_HYBRID_ONLY=1` |
| `--sageattn-only=none` | `DEEPKLOX_SAGEATTN_V3_HYBRID_ONLY=0` |

```shell
python setup.py build_ext --inplace --kernels=sageattn,bsa \
    --sageattn-head-dims=128 --sageattn-dtypes=bf16
```

Two constraints, both deliberate:

- **Only `setup.py` sees these flags.** `pip install .` consumes its own
  arguments, so through pip the environment variable remains the only way to
  select kernels. Use the env form in any script that installs a wheel.
- **A conflicting value is an error**, not an override. If the environment
  already exports the variable with a different value, the build stops and
  names both, because silently picking one would produce a binary that does not
  match what was asked for.

Supported groups:

- `gdn`
- `kda`
- `sparse_mla_prefill`
- `sparse_mla_decode`
- `mqa_logits`
- `mla_decode`
- `mha_decode`
- `mha_prefill`
- `mhc`
- `ihc`
- `norm` (includes grouped Gemma RMSNorm)
- `hc` (HyperConnection SiLU, gate mix, combine, and fused combine/norm)
- `ple` (PLE gate and output normalization)
- `kpool`
- `moe_gemm`
- `moe`
- `gated_mla_gemm`
- `router_gemm`
- `sageattn`
- `activation`
- `bsa`
- `causal_conv1d`
- `conv3d`
- `qsa`

Special values:

- `all` (default)
- `none`

Examples:

```shell
# Build only MHA decode + prefill
DEEPKLOX_ENABLED_KERNELS='mha_decode,mha_prefill' \
uv pip install --no-build-isolation -e . -v

# Build only MLA decode
DEEPKLOX_ENABLED_KERNELS=mla_decode \
uv pip install --no-build-isolation -e . -v

# Build sparse MLA prefill + decode
DEEPKLOX_ENABLED_KERNELS='sparse_mla_prefill,sparse_mla_decode' \
uv pip install --no-build-isolation -e . -v

# Build only the SageAttention kernel group (select families below)
DEEPKLOX_ENABLED_KERNELS=sageattn \
uv pip install --no-build-isolation -e . -v

# SageAttention V2 MXFP8, D128, BF16 only (Intel GPU D-Series)
DEEPKLOX_ENABLED_KERNELS=sageattn DEEPKLOX_SAGEATTN_V1=0 DEEPKLOX_SAGEATTN_V2=1 \
  DEEPKLOX_SAGEATTN_V3=0 DEEPKLOX_SAGEATTN_V3_HYBRID=0 DEEPKLOX_SAGEATTN_PHYBRID=0 \
  DEEPKLOX_SAGEATTN_V2_BACKENDS=mxfp8 DEEPKLOX_SAGEATTN_V2_HEAD_DIMS=128 \
  DEEPKLOX_SAGEATTN_DTYPES=bf16 GPU_ARCHS=cri \
  uv pip install --no-build-isolation -e . -v

# Build only GDN
DEEPKLOX_ENABLED_KERNELS=gdn \
uv pip install --no-build-isolation -e . -v
```

### QSA head-group selection

For host toolchain discovery, isolated builds, device mapping checks, and
`op_bench` validation, see [QSA build and validation](qsa_build_validation.md).

The QSA sparse-attention kernels (`qsa_sparse_paged_attention`) are
specialized on the exact query-heads per KV-head ratio and sized for
Qwen3.8-Flash-Next (head_dim 256).  `DEEPKLOX_QSA_HEAD_GROUP_NUMS` picks which
ratios to build, from `3`, `4` (TP4), `6` (TP4), `8` (TP1/TP2), `12` (TP1/TP2), `16`, `all` (default)
or `none`. BF16 queries support ratios 4/6/8/12 with head_dim 256 (including
native OCP MXFP4 KV caches for 4/8/12). Full-FP8
Q/K/V additionally supports ratios 3/16 and head_dim 64/128/256.

```shell
# Build only QSA, for Qwen3.8-Flash-Next on Intel GPU D-Series at TP2
DEEPKLOX_ENABLED_KERNELS=qsa DEEPKLOX_QSA_HEAD_GROUP_NUMS=12 \
uv pip install --no-build-isolation -e . -v
```

`qsa_sparse_paged_attention` is Xe3P only (other builds raise at call time;
`qsa_mqa_paged` builds for both).  It runs one of three kernels, each for a
bf16 or a `float8_e4m3fn` KV cache (fp8 with host `k_scale` / `v_scale`):
prefill bf16 / fp8 and decode (each row's selection is split over up to 8
local partitions combined in SLM and, for the smallest batches, global splits
plus a merge). The dispatch picks decode or prefill and the decode
partitioning from the number of rows; `DEEPKLOX_QSA_DECODE=prefill` or
`DEEPKLOX_QSA_DECODE=<global>x<local>` (global 1-64, local 1/2/4/8/16)
overrides it at run time for either KV dtype.

PR #244 adds a separate full-FP8 path: pass `float8_e4m3fn` Q/K/V and
positive host `q_scale`, `k_scale`, `v_scale` values. It reads the paged cache
in place and returns BF16. BF16 queries with FP8 KV caches retain the existing
API and kernel. The full-FP8 path requires contiguous pages and 64-byte
aligned Q/output rows, with page_size at most 65536.

### SageAttention kernel-level selection

The `sageattn` group is split into per-(head_dim, dtype) translation units that
live under `csrc/sageattn/{,v2/}instantiations/`. Each one compiles a single
kernel (V2 FP8, V2 MXFP8), so they build in parallel and are only
recompiled when their own headers change. The kernel bodies are no longer
instantiated inside the big interface TUs (`sageattn_fwd.cpp`,
`sageattn_v2_fwd.cpp`), which removes the ~9-minute monolithic compile.

These variables control exactly which SageAttention kernels a build contains:
one shortcut (`..._V3_HYBRID_ONLY`), the family switches (`..._V2`, `..._V3`,
`..._V3_HYBRID`, `..._PHYBRID`), and the per-family selectors (`..._HEAD_DIMS`,
`..._V2_HEAD_DIMS`, `..._DTYPES`, `..._V2_BACKENDS`). Unbuilt configs get a tiny
stub TU (still linked, raises at runtime if called), so the extension always
links:

- `DEEPKLOX_SAGEATTN_V3_HYBRID_ONLY` — convenience build mode (`1`/`0`,
  default `0`) for rapid V3 Hybrid iteration. When enabled, it restricts
  `DEEPKLOX_ENABLED_KERNELS` to `sageattn`, enables V3 Hybrid, and disables
  V2 regardless of its own default. It also disables pure V3 and overrides the
  individual family switches.
- `DEEPKLOX_SAGEATTN_V2` — build the V2 family (`1`/`0`, default `1`). When
  off, `sageattn_v2_fwd.cpp` and all `sageattn_v2_*.cpp` TUs are skipped and
  `sageattn_v2` is not registered.
- `DEEPKLOX_SAGEATTN_PHYBRID` — build the per-head BF16-outlier hybrid
  interface (`1`/`0`, default `0`). It adds
  only `csrc/sageattn/xe_3_phhybrid/phhybrid_fwd.cpp`, and registers
  `deepklox.sageattn_phhybrid`.

  The public API
  `sageattn_phhybrid(q, k, v, tensor_layout="HND", outlier_heads=1,
  main_head_method="fp8", fp8_scale_mode="per_head", hmt=None)` accepts **packed** BF16 HND
  (`[1, H, Sq/Skv, 128]`) or NHD (`[1, Sq/Skv, H, 128]`) Q/K/V. Q may have a
  different sequence length from K/V; K and V must have identical shapes.
  Batch is `1`, head counts must match, `head_dim=128`, `1 <= H <= 128`, and
  `0 <= outlier_heads < H`, on the same XPU. It returns BF16 with Q's sequence
  length and layout. The top `outlier_heads` heads stay uncompressed BF16 ranked
  by `amax(K_h)` over the KV sequence; the remaining `H - outlier_heads` main heads run through a
  low-precision FMHA engine selected by `main_head_method`. Outlier heads may
  be any non-contiguous subset of `[0, H)`, not a trailing range.

  `main_head_method` picks the engine for the remaining heads:
  - `"fp8"` (default): E4M3 with `fp8_scale_mode="per_head"` by default
    (`"per_tensor"` is also supported). NHD input is quantized into compact
    HND FP8 buffers. Raw K-only calibration seeds Q/K/V scales; it does not
    independently calibrate all three operands.
  - `"v3_pure"`: pure-MXFP4 Q/K/V (`deepklox.sageattn_v3`), so the build must
    also set `DEEPKLOX_SAGEATTN_V3=1`.
  - `"v3_hybrid"`: MXFP4 Q/K + MXFP8 P/V (`deepklox.sageattn_v3_hybrid`), so
    the build must also set `DEEPKLOX_SAGEATTN_V3_HYBRID=1`.

  For `fp8`, `v3_pure`, and `v3_hybrid`, the main heads are packed densely into a
  compact slot buffer by a device-side `head_map` (slot → original head) and a
  **single** FMHA launch covers all `H - outlier_heads` main heads regardless
  of whether those slots are contiguous. The epilogue scatters slot `s`
  directly to its original head position (`head_map[s]`), so there is no
  intermediate gather or recombine pass; outlier heads are then dispatched per
  contiguous run directly into the same output buffer.

  `hmt: Optional[bool] = None` defaults to `True` for `main_head_method="fp8"`
  and `main_head_method="v3_pure"`, and `False` for `main_head_method="v3_hybrid"`;
  even when enabled, HMT is automatically disabled if `head_dim` is not
  supported by HMT for the selected method.
  For FP8, normalized full-row FP32 Q/K FWHT is fused into the existing
  quantization launches; both HMT and FP8 conversion use
  **vec32 / WG256 / GRF512 / SG32**. HMT-off and V conversion remain vec8.
  At the supported D=128, Q/K scales alone receive a conservative 16× margin
  (reciprocally applied during quantization); V and BF16 outliers are unrotated.
  HMT adds no calibration pass, launch, or intermediate HMT tensor. Raw K-only
  calibration is unchanged: the margin covers transform peak growth, not Q
  exceeding K's calibration range. This is neither a universal zero-cost nor
  an accuracy guarantee; V3 Hybrid measurements do not establish FP8 results.
  See [Phhybrid FP8 HMT](sageattn_v3.md#phhybrid-fp8-hmt) and
  [the phhybrid README](../csrc/sageattn/xe_3_phhybrid/README.md).

  `main_head_method="v3_pure"` raises at call time if V3 pure was not built
  (`DEEPKLOX_SAGEATTN_V3=1`), and `"v3_hybrid"` raises if V3 hybrid was not
  built (`DEEPKLOX_SAGEATTN_V3_HYBRID=1`).
- `DEEPKLOX_SAGEATTN_V3_HYBRID` — build the SageAttention V3 **Hybrid** prefill
  variant (`1`/`0`). Default `1`.
  Standalone path (never selected
  by `sageattn()`), adds `deepklox.sageattn_v3_hybrid`.
  The variant runs an Intel GPU D-Series MXFP4 Q/K + MXFP8 E4M3 P/V hybrid FMHA: BF16
  HND/NHD in and out, B=1, Hq=Hkv, D=128/256, non-causal, arbitrary positive
  S (non-64-aligned tails are padded and masked internally). Q/K/V tensors
  must have equal physical lengths; `valid_kv_len` can mask a shorter logical
  K/V extent. Throughput is measured end-to-end (quantization + attention)
  by `benchmarks/bench_sageattn_v3_hybrid_tops.py`. It
  compiles as its own `v3_hybrid/` group of TUs, independent of V2. See
  `docs/sageattn_v3.md`.
- `DEEPKLOX_SAGEATTN_V3` — build the SageAttention V3 **pure-MXFP4** prefill
  variant (`1`/`0`). Default `1`.
  Standalone path (never selected
  by `sageattn()`), adds `deepklox.sageattn_v3`.
  E2M1 QK **and** E2M1 PV with the dequantized-P XMX softmax
  denominator, compiled as its own `v3_pure/` TU group. BF16 HND/NHD,
  B=1, Hq=Hkv, D=128, non-causal, independent positive
  Q and K/V lengths (K and V must match; non-64-aligned lengths are padded
  independently and K/V remainders are masked) and optional
  `return_lse`. The hard gate is on FMHA-only throughput (tightened for
  H40/S75600 via a per-shape table; in-pipeline profiler self-time; gate
  values and derivation in `benchmarks/bench_sageattn_v3_tops.py`). See `docs/sageattn_v3.md`.
- `DEEPKLOX_SAGEATTN_HEAD_DIMS` — head dims to compile. `64`, `128`, `256`,
  `all`, `none` (default `all`).
- `DEEPKLOX_SAGEATTN_V2_HEAD_DIMS` — V2-only override of the above. Same
  values.
- `DEEPKLOX_SAGEATTN_DTYPES` — output dtypes to compile. `fp16`, `bf16`, `all`, `none` (default `all`).
- `DEEPKLOX_SAGEATTN_V2_BACKENDS` — V2 kernel family to compile. `fp8`, `mxfp8`, `all` (default `all`).

`DEEPKLOX_SAGEATTN_V2_BACKENDS` is what tells FP8 apart from MXFP8 at build
time. Without it, the build compiles *both* `sageattn_v2_fp8_k*.cpp` and
`sageattn_v2_mxfp8_k*.cpp`; the runtime Python API then picks one via the
`precision` argument (Intel GPU D-Series defaults to MXFP8). The generated filename prefix
(`_fp8_` vs `_mxfp8_`) is the marker for which kernel each TU is.

SageAttention V1 (INT8 QK + MXFP8 PV) is a Xe3P engine that is **off by default**
(opt in with `DEEPKLOX_SAGEATTN_V1=1`). CI builds it so the V1 unit tests have a
kernel to exercise; other builds leave it out. Being built only makes it
available; it is selected by `precision="int8"`/`"v1"` or by the
`fmt="int8_mxfp8"` quant/attend split, and is never what `precision="auto"`
resolves to (that is V2 MXFP8).

Examples:

```shell
# Default SageAttention surface (V2 + both V3 variants on Xe3P)
DEEPKLOX_ENABLED_KERNELS=sageattn \
uv pip install --no-build-isolation -e . -v

# ONLY V2 MXFP8 (head_dim=128, bf16)
DEEPKLOX_ENABLED_KERNELS=sageattn \
DEEPKLOX_SAGEATTN_V3=0 DEEPKLOX_SAGEATTN_V3_HYBRID=0 \
DEEPKLOX_SAGEATTN_HEAD_DIMS=128 DEEPKLOX_SAGEATTN_DTYPES=bf16 \
DEEPKLOX_SAGEATTN_V2_BACKENDS=mxfp8 \
uv pip install --no-build-isolation -e . -v

# ONLY Sage V3 Hybrid (also disables pure V3)
DEEPKLOX_SAGEATTN_V3_HYBRID_ONLY=1 \
uv pip install --no-build-isolation -e . -v

# ONLY Sage V3 pure-MXFP4 on Intel GPU D-Series
DEEPKLOX_ENABLED_KERNELS=sageattn \
DEEPKLOX_SAGEATTN_V2=0 DEEPKLOX_SAGEATTN_V3_HYBRID=0 \
DEEPKLOX_SAGEATTN_V3=1 \
uv pip install --no-build-isolation -e . -v

# ONLY per-head hybrid (Intel GPU D-Series; BF16 Q/K/V -> per-tensor FP8 main + BF16 outliers)
DEEPKLOX_ENABLED_KERNELS=sageattn \
DEEPKLOX_SAGEATTN_V2=0 DEEPKLOX_SAGEATTN_V3_HYBRID=0 \
DEEPKLOX_SAGEATTN_PHYBRID=1 \
uv pip install --no-build-isolation -e . -v

# ONLY V2 FP8 (all head dims/dtypes)
DEEPKLOX_ENABLED_KERNELS=sageattn \
DEEPKLOX_SAGEATTN_V3=0 DEEPKLOX_SAGEATTN_V3_HYBRID=0 \
DEEPKLOX_SAGEATTN_V2_BACKENDS=fp8 \
uv pip install --no-build-isolation -e . -v

# head_dim=64 only (V2), all dtypes/families
DEEPKLOX_ENABLED_KERNELS=sageattn \
DEEPKLOX_SAGEATTN_HEAD_DIMS=64 \
uv pip install --no-build-isolation -e . -v
```

Note: `DEEPKLOX_SAGEATTN_HEAD_DIMS` / `DEEPKLOX_SAGEATTN_DTYPES` set the
head-dim and dtype sets for the V2 instantiation generator
(`DEEPKLOX_SAGEATTN_V2_HEAD_DIMS` overrides the head-dim set for V2 only);
`DEEPKLOX_SAGEATTN_V2` and `..._V2_BACKENDS` only affect which family TUs are
built. The unbuilt kernel paths raise a `TORCH_CHECK`/`runtime_error` explaining
how to rebuild, matching the MHA head-dim behavior.

The V2 kernels are instantiated per `(head_dim, dtype, backend)`, so any config
a narrowed build left out is a generated stub that raises "was not compiled"
when it is called. `tests/test_sageattn_v2.py` skips exactly that error, which
keeps the suite valid for any build scope - only the coverage narrows.

## 4. Selectively compile MHA head-dim specializations

XE3P MHA prefill/decode is built from the local Flash Attention V2 API under
`csrc/mha/xe_3/kernel`.

The MHA interface rejects local-attention and attention-sink requests at
runtime; varlen is supported by prefill only.

`DEEPKLOX_MHA_HEAD_DIMS` controls which MHA decode/prefill `HEAD_DIM`
instantiations are compiled into the XPU extension.

Supported values:

- `64`
- `72`
- `96`
- `128`
- `192`
- `256`
- `512`

Special values:

- `all`
- `none`

Notes:

- This option only affects XPU MHA decode/prefill kernels.
- The local MHA backend implements all listed head dimensions, with these limits:
  `72` is BF16 prefill only (fixed length and varlen); its single-token queries
  also run the prefill kernel. `512` has no varlen kernels and no E2M1 (FP4) data.
  Unsupported runtime requests are rejected.
- Prefill and decode support scalar-scaled E4M3/E5M2 FP8 Q/K/V at every
  implemented head dimension except `72`, not just `128`. Omitted scalar scales default to `1`.
  Page size must be a multiple of the selected KV tile; the runtime rejects
  incompatible page sizes.
- The default is `all`, so all supported head dimensions are compiled unless the variable is set.
- MHA instantiation sources are generated under `build/generated/mha/`. The legacy backend
  removes generated sources after the build; the CMake backend preserves them
  and their mtimes for Ninja incremental builds.
- Each MHA prefill entry point (`base`, `mxfp`, `mixed_precision`, `varlen`) is
  compiled as one translation unit per data format
  (`prefill_<family>_h<head_dim>_f<i>.cpp`) plus a small dispatcher
  (`prefill_<family>_h<head_dim>.cpp`). Compiling all data formats of a head
  dimension in one translation unit needs several times the per-job memory that
  the `MAX_JOBS` heuristic assumes.
- If runtime requests an MHA `head_dim` that was not compiled, the extension
  raises runtime error with a clear `TORCH_CHECK` message.

Examples:

```shell
# Default behavior: build all supported MHA head dimensions
uv pip install --no-build-isolation -e . -v

# Build MHA kernels only for head_dim 128 and 192
DEEPKLOX_MHA_HEAD_DIMS='128,192' \
uv pip install --no-build-isolation -e . -v

# Build all supported MHA head_dim specializations
DEEPKLOX_MHA_HEAD_DIMS=all \
uv pip install --no-build-isolation -e . -v

# Combine with kernel-group filtering
DEEPKLOX_ENABLED_KERNELS='mha_decode,mha_prefill' \
DEEPKLOX_MHA_HEAD_DIMS='128,192,256' \
uv pip install --no-build-isolation -e . -v
```

## 5. Selectively compile MHA data-format specializations

`DEEPKLOX_MHA_DTYPES` controls which MHA decode/prefill data-format
instantiations are compiled into the XPU extension.

Supported values:

- `bf16`
- `fp8_e5m2`
- `fp8_e4m3`
- `fp4_e2m1`
- `mxfp8_e5m2`
- `mxfp8_e4m3`
- `mxfp4_e2m1`
- `qfp16_kvfp8_e4m3_mmafp16`
- `qfp16_kvmxfp8_e4m3_mmafp16`
- `qbf16_kvfp8_e4m3_mmabf16`
- `qbf16_kvfp8_e5m2_mmabf16`

Special values:

- `all`

Notes:

- This option only affects XPU MHA decode/prefill kernels.
- The values are the data-format names of `dtype::<Format>::name` in
  `csrc/mha/xe_3/device/mha_fwd_dispatch.hpp`.
- The default is `all`, so all data formats are compiled unless the variable is set.
  Multiple values may be separated by commas, semicolons, or spaces.
- The selection only narrows the data formats each entry point supports; the
  formats a family and head dimension support are unchanged.
- The data format of each per-format translation unit (see the head dimension
  notes) is read from `mha_fwd_dispatch.hpp` and the entry point headers; the
  translation units of unselected formats are not generated.
- If runtime requests an MHA data format that was not compiled, the extension
  raises runtime error with a clear `TORCH_CHECK` message.

Examples:

```shell
# Default behavior: build all MHA data formats
uv pip install --no-build-isolation -e . -v

# Build MHA kernels only for bf16 and head_dim 128
DEEPKLOX_ENABLED_KERNELS='mha_decode,mha_prefill' \
DEEPKLOX_MHA_HEAD_DIMS=128 \
DEEPKLOX_MHA_DTYPES=bf16 \
uv pip install --no-build-isolation -e . -v

# Build MHA kernels only for scalar-scaled FP8
DEEPKLOX_MHA_DTYPES='fp8_e4m3,fp8_e5m2' \
uv pip install --no-build-isolation -e . -v
```

## 6. Selectively compile XE3 MHA page-size specializations

`DEEPKLOX_MHA_PAGE_SIZES` controls which XE3 MHA page-size
instantiations are compiled into the XPU extension.

Supported values are `16`, `32`, `64`, `128`, `256`, `512`, and `1024`. The special values `all` and
`none` are also supported. The default is `all`. Paged versus nonpaged
specializations are selected separately with `DEEPKLOX_MHA_PAGED`; page-size
filtering applies only to paged specializations.

Multiple values may be separated by commas, semicolons, or spaces. A runtime
request for a specialization omitted from the build raises a clear error.
For prefill, the selected kernel additionally requires the page size to be at
least its KV tile size and a multiple of it. A configured page size is not
necessarily supported by every dtype/head-dimension combination.
For BF16 and full FP8 D=256 varlen prefill, packed NHD GQA can select a smaller
KV tile at high work-group counts. This does not lower the existing 64-token
minimum page size for these formats.

```shell
# Build XE3 MHA only for page size 64 and head dimension 128
DEEPKLOX_ENABLED_KERNELS='mha_decode,mha_prefill' \
DEEPKLOX_MHA_HEAD_DIMS=128 \
DEEPKLOX_MHA_PAGED=true \
DEEPKLOX_MHA_PAGE_SIZES=64 \
uv pip install --no-build-isolation -e . -v

# Build nonpaged (contiguous K/V) kernels only; page-size selection is irrelevant here
DEEPKLOX_MHA_PAGED=false \
DEEPKLOX_MHA_PAGE_SIZES=none \
uv pip install --no-build-isolation -e . -v
```

## 7. Selectively compile MHA varlen and paged variants

`DEEPKLOX_MHA_PAGED` controls whether the paged and/or non-paged MHA
specializations are compiled.

`DEEPKLOX_MHA_VARLEN` independently selects variable-length (`true`) and/or
fixed-length (`false`) MHA specializations. It accepts `true`, `false`, `all`,
and `none`, with `all` as the default. Variable-length kernels are currently
supported by prefill only; decode requires `false` or `all`. Selecting `true`
does not add variable-length decode support.

Disabled prefill families and fixed-length decode kernels are omitted from
source generation. Requests for disabled variants raise a `TORCH_CHECK` error.

Supported values:

- `true`
- `false`
- `all`
- `none`

Notes:

- The default for both variables is `all`, so both true and false variants are compiled unless the variable is set.
- `all` compiles both true and false variants.
- If runtime requests a variant path that was not built, the extension raises
  a clear `TORCH_CHECK` message.
- A paged `flash_attn_varlen_func` batch with `seqused_k` that mixes prefill
  and decode requests (`max_seqlen_q > 1`) needs both `mha_decode` and
  `mha_prefill`, built with the variable-length and paged variants.

Examples:

```shell
# Default behavior: build both varlen/non-varlen and paged/non-paged MHA variants
uv pip install --no-build-isolation -e . -v

# Build both varlen and non-varlen MHA variants, paged-only
DEEPKLOX_MHA_VARLEN=all \
DEEPKLOX_MHA_PAGED=true \
uv pip install --no-build-isolation -e . -v

# Build paged and non-paged MHA variants
DEEPKLOX_MHA_PAGED=all \
uv pip install --no-build-isolation -e . -v

# Build a small MHA surface: head_dim=128, non-varlen, paged only
DEEPKLOX_MHA_HEAD_DIMS=128 \
DEEPKLOX_MHA_VARLEN=false \
DEEPKLOX_MHA_PAGED=true \
DEEPKLOX_ENABLED_KERNELS='mha_decode,mha_prefill' \
uv pip install --no-build-isolation -e . -v
```

## 8. KDA build options

Build KDA for Intel GPU D-Series (Xe3P) with:

```shell
DEEPKLOX_ENABLED_KERNELS=kda \
uv pip install --no-build-isolation -e . -v
```

Builds also compile the FlashKDA prefill backend
(`csrc/kda/xe_3/flash_kda_*`), used by default for eligible calls. Build with
`DEEPKLOX_KDA_DISABLE_FLASHKDA=1` to skip compiling it; prefill then uses the
default dispatch, and explicitly selecting FlashKDA raises
`flashkda unavailable:`.

See [kda.md](kda.md) for the API, runtime prefill backend selection, tests
and benchmarks.

## 9. Native build backend and ccache

`DEEPKLOX_BUILD_BACKEND` selects the native build implementation:

- `cmake` (default) builds `libdeepklox_ops.so` and the kernel-family libraries
  selected by `DEEPKLOX_ENABLED_KERNELS`. On import, `deepklox/_C.py` calls
  `torch.ops.load_library` to register the operators under `torch.ops.deepklox`.
  The wheel uses the `cp310-abi3` tag for CPython 3.10 and newer. The native
  libraries still require compatible PyTorch and SYCL runtimes.
- `legacy`: use PyTorch `SyclExtension`, compile one monolithic
  `deepklox._C`, perform one SYCL device-link, and then perform the final host
  shared-library link.

The possible CMake family libraries are:

- `libdeepklox_mha.so`
- `libdeepklox_sparse_attn.so`
- `libdeepklox_sage_attn.so`
- `libdeepklox_linear.so`
- `libdeepklox_moe_gemm.so`
- `libdeepklox_core.so`

CMake places `libdeepklox_ops.so` and the enabled family libraries in the
`deepklox/` package directory. Their `$ORIGIN` runtime search path lets the
loader resolve sibling libraries without an additional library-path setting.
A leftover native `_C` extension can shadow the Python loader. The CMake
build checks for this conflict during in-place builds and wheel packaging.

BSA FP8/BF16 kernels are emitted into `libdeepklox_sparse_attn.so`, alongside
sparse MLA/QSA when those groups are enabled. SageAttention remains in
`libdeepklox_sage_attn.so`, so a BSA-only build does not compile the
SageAttention backends.

```shell
# Build the split-library backend
DEEPKLOX_BUILD_BACKEND=cmake \
uv pip install --no-build-isolation -e . -v

# Build only the core family (MHC and PLE both map to core)
DEEPKLOX_BUILD_BACKEND=cmake \
DEEPKLOX_ENABLED_KERNELS='mhc,ple' \
uv pip install --no-build-isolation -e . -v
```

`DEEPKLOX_USE_CCACHE` controls the `icpx` ccache launcher:

- `auto` (default): use ccache when both `ccache` and `icpx` are available.
- `1`: require ccache; fail if it cannot be enabled.
- `0`: disable ccache.

The launcher enables ccache depend mode for compile commands and bypasses
ccache for device-link commands. The default cache size is 20 GB unless
`CCACHE_MAXSIZE` is already set. `CCACHE_DIR` can select a custom cache.

## 10. Build parallelism and memory pressure

`setup.py` uses these knobs to control build parallelism:

- `MAX_JOBS`: maximum number of parallel Ninja compile jobs. If unset,
  `setup.py` selects the minimum of 64, the logical CPU count, and
  available memory divided by approximately 16 GB per compile job.
- `DEEPKLOX_MHA_MAX_JOBS`: CMake-backend-only. MHA kernel sources compile before
  the other families in two Ninja pools, `N` light (< 6 GB) and `N / 2` heavy
  (< 10 GB) jobs, where `N` is this value (`N = 1` compiles both tiers one at a
  time). Default: the larger of `MAX_JOBS`
  and the minimum of 64, the logical CPU count, and available memory divided by
  11 GB. Set it to change MHA compile parallelism without changing the other
  families.
- `DEEPKLOX_HEAVY_JOBS`: CMake-backend-only cap on concurrent high-memory
  non-MHA SYCL translation units (`sageattn_v2_mxfp8_k{128,256}`,
  `sageattn_v3_pure_fwd`, `gdn_decode_xe3`, `gdn_chunk_conv_state_*`,
  `gdn_conv_mtp_state_*`). Default: `1` (bounded by `MAX_JOBS`; at `MAX_JOBS=1`
  all compiles share `deepklox_compile`).
- `DEEPKLOX_LINK_JOBS`: total SYCL device post-link/AOT job budget. Default:
  `64`, independent of `MAX_JOBS`. Reduce it if device-link causes memory pressure.
- `DEEPKLOX_PARALLEL_LINKS`: CMake-backend-only maximum number of family
  device links allowed to run concurrently. Default: `2`.

The legacy backend has one device-link command and gives it the full
`DEEPKLOX_LINK_JOBS` internal job budget. `DEEPKLOX_PARALLEL_LINKS` has no
effect on the legacy backend.

The CMake backend computes the active outer link count as the minimum of:

- `DEEPKLOX_PARALLEL_LINKS`
- the number of enabled kernel families
- `DEEPKLOX_LINK_JOBS`

Each active family link receives
`DEEPKLOX_LINK_JOBS / active_parallel_links` internal jobs, rounded down. For
example, the default budget gives one enabled family `1 x 64` jobs and two or
more enabled families up to `2 x 32` jobs. The `libdeepklox_ops.so` host link is not a
SYCL device link.

Examples:

```shell
# Conservative compile and device-link settings
MAX_JOBS=1 DEEPKLOX_LINK_JOBS=1 \
uv pip install --no-build-isolation -e . -v

# Allow up to 16 internal post-link/AOT jobs
DEEPKLOX_LINK_JOBS=16 \
uv pip install --no-build-isolation -e . -v

# CMake: at most three concurrent family links sharing a 24-job budget
DEEPKLOX_BUILD_BACKEND=cmake \
DEEPKLOX_PARALLEL_LINKS=3 DEEPKLOX_LINK_JOBS=24 \
uv pip install --no-build-isolation -e . -v
```

## 11. Faster edit/build/test loop

For an edit/build/test loop, skip the pip packaging steps and pin `MAX_JOBS`
(the auto heuristic drops to `1` when free memory is low — check the
`Auto set MAX_JOBS to ...` line in the build log):

```shell
# First build (installs the package in editable mode)
DEEPKLOX_ENABLED_KERNELS=sageattn \
MAX_JOBS=10 \
pip install --no-build-isolation -e . -v

# Subsequent rebuilds after editing csrc/: no pip, no metadata, no submodule sync
DEEPKLOX_ENABLED_KERNELS=sageattn \
MAX_JOBS=10 \
python setup.py build_ext --inplace

# CMake incremental rebuild
DEEPKLOX_BUILD_BACKEND=cmake \
DEEPKLOX_ENABLED_KERNELS=sageattn \
MAX_JOBS=10 python setup.py build_ext --inplace
```

Notes:

- `MAX_JOBS` is the peak number of concurrent compile commands. The automatic
  value budgets approximately 16 GB of available memory per compile job. Free
  memory before building or set a lower value if compilation causes pressure.
- Editing a header under `csrc/` or in `third-party/*sycl-tla` invalidates every
  translation unit that includes it, so narrowing the SageAttention instantiation
  TUs (`csrc/sageattn/{,v2/}instantiations/`) with `DEEPKLOX_SAGEATTN_HEAD_DIMS`
  and `DEEPKLOX_SAGEATTN_DTYPES` is the main lever for reducing that fan-out.
- The legacy backend removes generated build sources after each build. The
  CMake backend compiles generated `.cpp` files directly and preserves them and
  their mtimes, allowing Ninja to skip unchanged translation units.
- Device-link is ahead-of-time (`-fsycl-targets=spir64_gen`). The legacy
  backend relinks all device code in one command; the CMake backend relinks
  only affected family libraries according to Ninja dependencies.

## 12. Notes

- `setup.py` sets `TORCH_XPU_ARCH_LIST` from resolved `GPU_ARCHS` internally.
- MHA instantiation files are generated under `csrc/mha/instantiations` during
  build. Legacy cleanup removes them; the CMake backend preserves them for
  incremental builds.
