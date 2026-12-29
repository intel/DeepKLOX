# Runtime Configuration

DeepKLOX reads a set of environment variables at runtime. They let you override
kernel selection, tuning parameters, and validation checks. If a variable is
unset, DeepKLOX uses its default, and the defaults are the tested and supported
configuration.

Build-time options, which pick the kernels compiled into the wheel, are covered
in [advanced_build_options.md](advanced_build_options.md).

## General rules

- **Set variables before the first DeepKLOX call.** Many variables are read once
  and cached for the rest of the process, so changing them later may have no
  effect.
- **Values are parsed per variable.** For flags, check the *Values* column.
  - Some flags turn on for any non-empty value other than `0`.
  - Some flags only check the first character.
  - `DEEPKLOX_KDA_FORCE_FAST_PREFILL` turns on as soon as it is set, even
    when set to `0`.
- **No variable takes a file path, URL, or command.** None of them causes
  DeepKLOX to open files, open network connections, or run processes. They only
  choose between code paths and numeric parameters that are already compiled in.

## Security guidance

Treat the environment of the inference process as trusted configuration. Only
the operator who deploys the service should be able to set it.

| Class | Meaning | Production recommendation |
|---|---|---|
| **Validation** | Turns host-side input checks on or off | Turn on `DEEPKLOX_GDN_VALIDATE` and `DEEPKLOX_MOE_VALIDATE` if the inputs are not fully trusted |
| **Debug / benchmark** | Used only for profiling. Can produce wrong or uninitialized output | **Never set** |
| **Numerics** | Changes accuracy or skips a numerical safeguard | Leave unset unless the model owner has validated the accuracy |
| **Resource** | Changes scratch-buffer size or launch geometry | Leave unset. Very large values increase device memory use |
| **Performance** | Picks between equivalent kernels or tunes tile sizes. Results stay within the kernel's normal tolerance | Leave unset unless you are tuning |

Each table below lists the default, the accepted values, what the variable does,
and its security class.

## GDN

| Variable | Default | Values | Effect | Class |
|---|---|---|---|---|
| `DEEPKLOX_GDN_VALIDATE` | off | non-empty and not `0` turns it on | Host-side check of `query_start_loc`. Costs one sync per call | **Validation** |
| `DEEPKLOX_GDN_PREFILL_RECURRENT_MAX_T` | built-in cutoff | integer, clamped to `[0, 64]` | Longest sequence that uses the recurrent prefill path | Performance |
| `DEEPKLOX_GDN_L1_STAGGER_TICKS` | `8400` | integer, clamped to `[0, 100000]`; empty means the default; `0` turns it off. Read once per process | Start offset, in clocks, between the 4 work-group slots of a XeCore in prefill launch 1. Applies only from four rounds of (chunk, k_head) items; shorter launches, and a launch 1 with the in-kernel conv, start at once. See [gdn.md](gdn.md) | Performance |
| `DEEPKLOX_GDN_CONV_IN_SINGLE_LAUNCH` | built-in rule | `0` off; any other non-empty value on; empty means unset | For tests: whether `chunk_gated_delta_rule_with_conv` runs its conv inside the single-launch prefill wherever that kernel can, also under `launch_mode="single"`. Read per call | Performance |

## Gated MLA GEMM

| Variable | Default | Values | Effect | Class |
|---|---|---|---|---|
| `DEEPKLOX_GATED_MLA_GEMV_MAX_M` | `7` | integer, capped at `8`. `0` or less forces the DPAS path | Largest M that uses the GEMV path | Performance |

## KDA

| Variable | Default | Values | Effect | Class |
|---|---|---|---|---|
| `DEEPKLOX_KDA_PREFILL_BACKEND` | unset: streaming recurrent kernel for short D=128 batches (`total_tokens <= batches * 16`, default scale, no checkpoints), FlashKDA for other eligible calls, else `default` | `default`, `flashkda`, `flashkda_fused`, `flashkda_decomp`. Empty means unset. Other values are rejected | Prefill backend. Short D=128 batches without checkpoints use the streaming kernel under unset (default scale, aligned, non-aliasing) and under `flashkda` (when FlashKDA-eligible); explicit FlashKDA values never fall back for ineligible calls. See [kda.md](kda.md) | Performance |
| `DEEPKLOX_KDA_FORCE_FAST_PREFILL` | off | on as soon as it is set, **including `0`** | Uses the fast prefill path instead of the exact FP32 path for FP32 state | Numerics |
| `DEEPKLOX_KDA_XE3_CHUNK_SKIP_DECAY_GUARD` | off | `1`/`true`/`on`/`yes` and similar turn it on. `0`/`false`/`off`/`no` or empty keep it off | Skips the decay-range guard when the lower bound is not proven safe | **Numerics: never set** |
| `DEEPKLOX_KDA_XE3_CHUNK_STRICT` | off | same as above | Always applies the decay guard. Overrides `..._SKIP_DECAY_GUARD` | Numerics (safer) |
| `DEEPKLOX_KDA_XE3_CHUNK_DEBUG_STAGE_SYNC` | off | same as above | Adds synchronization between chunk stages for debugging | **Debug** |
| `DEEPKLOX_KDA_XE3_CHUNK_WORKGROUP_CAP` | `2048` | positive integer. Empty, non-numeric or `<= 0` values keep the default. No upper limit | Maximum number of chunk work-groups per head when the fused Xe3 chunk pipeline is not used | **Resource** |
| `DEEPKLOX_KDA_XE3_DISABLE_FUSED_PIPELINE` | off | same as above | Turns off the fused Xe3 chunk pipeline. Overrides `..._FORCE_FUSED_PIPELINE` | Performance |
| `DEEPKLOX_KDA_XE3_FORCE_FUSED_PIPELINE` | off | same as above | Turns on the fused Xe3 chunk pipeline when no host decay decision is needed | Performance |
| `DEEPKLOX_KDA_XE3_FUSE_PREPARE_WU` | on | unset or a true value: on. A false value: off | Fuses the prepare and WU stages | Performance |
| `DEEPKLOX_KDA_XE3_FACTOR_G_BLOCK_LOAD` | on | unset or a true value: on. A false value: off | Block loads for the gate in the factor kernel | Performance |
| `DEEPKLOX_KDA_XE3_FACTOR_FULL_CHUNK_SCAN` | off | true value turns it on | Specialized scan for full chunks | Performance |
| `DEEPKLOX_KDA_DISABLE_XE3_RESIDENT_PREFILL` | resident prefill **off** | unset or a true value: off. A false value (for example `0`): on | Resident Xe3 prefill kernel | Performance |
| `DEEPKLOX_KDA_DISABLE_XE3_RESIDENT_K2_STATE` | resident K2 state **off** | unset or a true value: off. A false value: on | Resident K2 state | Performance |
| `DEEPKLOX_KDA_XE3_K2_STRIPES_PER_GROUP` | built-in | `1`, `2`, `4`, `8`. Other values are rejected | K2 stripes per group. Only used when the resident K2 state is off | Performance |
| `DEEPKLOX_KDA_XE3_PAIR_C16_CARRY` | off | true value turns it on | Paired C16 carry variant of the K2 kernel | Performance |
| `DEEPKLOX_KDA_DISABLE_XE3_STRIPED_FACTOR_PREFETCH` | off | true value turns it on | Turns off the striped factor prefetch | Performance |
| `DEEPKLOX_KDA_DISABLE_UPDATE_FRAGMENT_PIPELINE` | off | true value turns it on | Turns off the update-fragment pipeline, which is normally used when `H >= 64` | Performance |
| `DEEPKLOX_KDA_FORCE_TWO_ROW_GRAM_INVERSE` | off | true value turns it on | Forces the two-row Gram inverse. Only has an effect when built with `DEEPKLOX_KDA_GRAM_TWO_ROW_INVERSE=1` | Performance |
| `DEEPKLOX_KDA_DISABLE_TWO_ROW_GRAM_INVERSE` | off | true value turns it on | Turns off the two-row Gram inverse. Overrides `..._FORCE_...` | Performance |
| `DEEPKLOX_KDA_DV_GROUP_ELEMS` | auto (`128` if `dv >= 128`, `64` if `dv >= 64`) | positive integer, clamped to `[1, dv]`. Values `<= 0` are ignored | Dv elements per work group | Performance |
| `DEEPKLOX_KDA_GATE_PREFETCH` | auto | `0` off, `> 0` on. Negative values or unset: auto | Gate prefetch in FlashKDA Xe3 | Performance |
| `DEEPKLOX_KDA_MTP_FORCE_GENERIC` | off | non-empty and not `0` turns it on | Forces the generic MTP kernel | Performance |
| `DEEPKLOX_KDA_MTP_LAYOUT` | auto (sequences averaging >4 tokens: `2x16` up to 32 (sequence, head) pairs, else `4x8`; FP32 state up to 4 tokens/seq: `2x16` up to 32 pairs, `4x16` for 33..64 pairs or 65..128 pairs with >2 tokens/seq, else `2x16`; BF16 state up to 4 tokens/seq: `2x16` up to 32 pairs, else `4x4`) | `4x8`, `2x16`, `4x4`, `4x16`. Other non-empty values are rejected | MTP thread layout | Performance |
| `DEEPKLOX_KDA_MTP_STORE` | auto (`stuc` for BF16 state; for FP32 state: `ucwb` if total state writes are at most 16 MiB, else `mixed` if final-token state is at most 16 MiB, else `stuc`) | `ucuc`, `ucwb`, `stuc`, `mixed`. Other non-empty values are rejected | Cache policy for the MTP state store | Performance |

A "true value" is any value except an empty string, `0`, `false`, `off`, or
`no` (not case-sensitive).

## MoE grouped GEMM

| Variable | Default | Values | Effect | Class |
|---|---|---|---|---|
| `DEEPKLOX_MOE_VALIDATE` | off | non-empty and not `0` turns it on | Host-side validation of device token counts. Costs one stream sync per call | **Validation** |

## QSA

| Variable | Default | Values | Effect | Class |
|---|---|---|---|---|
| `DEEPKLOX_QSA_DECODE` | auto | `prefill`, or `<global>x<local>` with `global` in `[1, max_splits]` and `local` in `{1, 2, 4, 8, 16}`. Other values are rejected | Overrides the decode kernel and how its work is partitioned | Performance |
| `DEEPKLOX_QSA_MXFP4_BDPAS` | on | `0` disables; any other value (or unset) keeps enabled. Cached on first use | Controls whether MXFP4 KV caches with `head_group` 4 or 8 use the in-register XMX `bdpas` kernel (`0` falls back to the software-dequant path) | Performance |
| `DEEPKLOX_QSA_MXFP4_MTP_FUSE` | on | `0` disables; any other value (or unset) keeps enabled. Read on each dispatch | Controls whether MXFP4 decode with `head_group` 4 or 8 fuses consecutive same-request rows sharing identical top-k indices (`kRowsPerSg = 16 / head_group`) to share K/V loads and `bdpas` dequant | Performance |
| `DEEPKLOX_QSA_MXFP4_PREFILL_UNION` | on | `0` disables; any other value (or unset) keeps enabled. Read on each dispatch | Controls whether MXFP4 block prefill (`head_group=8`, `rows >= 2048`, `block_topk <= 512`, `compress_ratio == 4`) uses the 3-stage 2-row sorted-union kernel (`0` uses the 1-row prefill kernel) | Performance |

## Router GEMM

| Variable | Default | Values | Effect | Class |
|---|---|---|---|---|
| `DEEPKLOX_ROUTER_GEMM_GEMV_MAX_M` | `4` | integer. `0` keeps the default. A negative value turns the GEMV path off | Largest M that uses the GEMV path | Performance |
| `DEEPKLOX_ROUTER_GEMM_GEMV_SGS_PER_CORE` | `32` | positive integer. `0` or less keeps the default | Target number of subgroups per Xe core for GEMV | Performance |
| `DEEPKLOX_ROUTER_GEMM_SPLITS` | `0` (auto) | must split K into multiples of 64. Other values are rejected | Split-K factor | Performance |
| `DEEPKLOX_ROUTER_GEMM_STAGES` | `0` (auto) | `2` or `4`. Other values are rejected | Number of decode pipeline stages | Performance |

## SageAttention

| Variable | Default | Values | Effect | Class |
|---|---|---|---|---|
| `DEEPKLOX_SAGE_V3_BF16_SCORES` | off | exactly `1` turns it on | **Deprecated**: pass `bf16_scores=` instead. Read only when a V3 entry point is called without `bf16_scores`, and warns once per process. Accumulates QK scores in BF16 for V3 pure MXFP4 | Numerics |
| `DEEPKLOX_HMT_BACKEND` | `gemm` | `fwht`, `gemm` | Selects the backend for supported D128 HMT-enabled Q/K producers. V2 MXFP8 calls with more than one batch always use FWHT. Read once per process; does not enable HMT or change plain quantization. | Numerics |
| `SAGE_V2_FP8_TILE` | `512` | `128`, `256`, `256m`, `512d64`. Other values are ignored | Q tile of the V2 FP8 kernel | Performance |
| `SAGE_V2_MXFP8_TILE` | auto | `128`, `256`, `256m`, `512d64`. Other values are ignored | Q tile of the V2 MXFP8 kernel | Performance |
| `SAGE_V2_D256_TILE` | `0` (default geometry) | integer tile ID. Unknown IDs use the default geometry | Tile geometry for `head_dim=256` | Performance |

## Sparse MLA

| Variable | Default | Values | Effect | Class |
|---|---|---|---|---|
| `DEEPKLOX_SPARSE_PREFILL_CHUNK_MB` | `16` | positive integer (MiB). Values `<= 0` are ignored. No upper limit | Size limit of the gathered-K scratch buffer for prefill | **Resource** |
| `DEEPKLOX_SPARSE_DECODE_CHUNK_MB` | `64` | positive integer (MiB). Values `<= 0` are ignored. No upper limit | Size limit of the gathered-KV scratch buffer for decode | **Resource** |
| `DEEPKLOX_SPARSE_PREFILL_DISABLE_FUSED` | off | a value starting with `1` turns it on | Turns off the fused prefill kernel | Performance |
| `DEEPKLOX_SPARSE_DECODE_DISABLE_FUSED` | off | a value starting with `1` turns it on | Turns off the fused decode kernel | Performance |
| `DEEPKLOX_SPARSE_PREFILL_PERSISTENT` | off | a value starting with `1` turns it on | Persistent scheduling for fused prefill | Performance |
| `DEEPKLOX_SPARSE_DECODE_PERSISTENT` | off | a value starting with `1` turns it on | Persistent scheduling for fused decode | Performance |
| `DEEPKLOX_SPARSE_PREFILL_PERSISTENT_WAVES` | `4` | positive integer. **Not range-checked** | Waves per Xe core for persistent prefill. Only used when `..._PREFILL_PERSISTENT=1` | **Resource** |
| `DEEPKLOX_SPARSE_DECODE_PERSISTENT_WAVES` | `4` | positive integer. **Not range-checked** | Waves per Xe core for persistent decode. Only used when `..._DECODE_PERSISTENT=1` | **Resource** |
| `DEEPKLOX_SPARSE_PREFILL_SPLIT_H64` | on | a value starting with `0` turns it off. Read once | Key split of fused prefill with 64-head blocks (`h_q` a multiple of 64, `d_qk=512`). When off, shapes that split their keys use the 32-head split policy instead. The unsplit 64-head kernel and its numerics are not affected | Performance |
| `DEEPKLOX_SPARSE_PREFILL_SPLIT_TARGET` | `4 * Xe cores` | positive integer. Unset or values `<= 0` use the default. Read once | Work-group target of the 64-head key split: the split count is about `target / (s_q * h_q / 64)`, at most 32. The partial-output workspace and the scratch slots grow with the split count | **Resource** |
| `DEEPKLOX_SPARSE_PREFILL_LEAN_REDUCE` | on | a value starting with `0` turns it off. Read once | Barrier-free reducer of the prefill key split, used with at most 8 splits and `s_q * h_q >= 512`. When off or not eligible, the other split-KV reducers merge the splits | Performance |
| `DEEPKLOX_SPARSE_REDUCE_DV_SPLITS` | auto | positive integer. Values that do not divide `d_v` fall back to `1` | Dv splits in the wide split-KV reducer | Performance |
| `DEEPKLOX_SPARSE_PREFILL_V4` | on | a value starting with `0` turns it off. Read once | Enables V4E (`bf16_dsplit`, `bf16_hsplit`, `bf16_splitk`) ahead of the V4 (`sparse_mla_prefill_v4.hpp`) fallback in prefill (`is_v4_enabled -> is_v4e_supported -> else is_v4_supported -> else generic prefill`). Off keeps the generic fused kernels everywhere and also disables `DEEPKLOX_SPARSE_DECODE_V4` | Performance |
| `DEEPKLOX_SPARSE_PREFILL_V4_TEAMS` | on | a value starting with `0` turns it off. Read once | Lets the 64-head unsplit V4E (`bf16_dsplit`, `bf16_hsplit`) and V4 (`sparse_mla_prefill_v4.hpp`) kernels run two teams of 16 sub-groups per Xe core (32-SG `IntraCore32`) to split the trailing odd token per core through SLM. Off keeps one team per work-group | Performance |
| `DEEPKLOX_SPARSE_PREFILL_V4_SPLITK` | on | a value starting with `0` turns it off. Read once | Enables automatic Split-K partitioning for V4E and V4 (both prefill and V4-routed decode), allocating partial-output and LSE workspaces and merging splits in a reduction kernel. Off forces unsplit execution (`split_wgs=1`) and restores the small-grid fallback to the generic fused kernels | Performance |
| `DEEPKLOX_SPARSE_PREFILL_V4_SPLITS` | auto | positive integer, clamped to `<= 64` and normalized to the reducer's active partition count for the tile count. Unset or values `<= 0` use the automatic heuristic. Read once | Overrides the Split-K partition count in the retained `sparse_mla_prefill_v4.hpp` fallback when `..._V4_SPLITK` is on. Partial-output and LSE workspace sizes grow linearly with the effective split count | **Resource** |
| `DEEPKLOX_SPARSE_DECODE_V4` | on | a value starting with `0` turns it off. Read once | Routes eligible sparse decode calls (when `..._PREFILL_V4` is also on, `num_splits` is unset, `h_q` is 16/32/multiple of 64) to V4E when supported, else V4 fallback (`topk + extra_topk >= 32` and `b * s_q` meeting the V4 minimum row threshold). Off keeps all sparse decode calls on the generic decode path | Performance |

## Not runtime options

The following names show up in the source tree, but setting them in the
environment of a running process has no effect:

- `BSA_SATURATION_CORES` and `FMHA_SATURATION_CORES` are only mentioned in
  commented-out code and are never read.
- `MOE_DEBUG_PRINT` is a compile-time macro. Release builds do not define it.
- `DEEPKLOX_KERNEL_TEST_SCOPE` is read only by the test suite.
- The `DEEPKLOX_*` build options listed in
  [advanced_build_options.md](advanced_build_options.md) (for example
  `DEEPKLOX_ENABLED_KERNELS`, `DEEPKLOX_SAGEATTN_*`, `DEEPKLOX_MHA_*`,
  `DEEPKLOX_BSA`, `DEEPKLOX_SPARGE`) are only read by `setup.py` while building.
