# KDA (Kimi Delta Attention)

Recurrent gated delta-rule attention for prefill, decode and speculative
decode verify (MTP). Optimized kernels cover BF16 head dim 128 on
Intel GPU D-Series (formerly Crescent Island) (Xe3P); other head dims (up to 256) use a generic recurrent kernel.

## Build

```shell
# Intel GPU D-Series (Xe3P)
DEEPKLOX_ENABLED_KERNELS=kda \
uv pip install --no-build-isolation -e . -v
```

Builds also compile the FlashKDA prefill backend, used by default for
eligible calls. Add `DEEPKLOX_KDA_DISABLE_FLASHKDA=1` to skip it; prefill then
uses the default dispatch, and explicitly selecting FlashKDA raises
`flashkda unavailable:`.

## API

```python
from deepklox import kda_prefill, kda_decode, kda_mtp

# kda_prefill(q, k, v, g, beta, cu_seqlens, A_log, dt_bias, *,
#             lower_bound=None, scale=None, initial_state=None,
#             state_indices=None, use_qk_l2norm=True, out=None,
#             checkpoint_state=None, checkpoint_cu_starts=None,
#             checkpoint_indices=None, checkpoint_every_n_tokens=0)
#   -> (out, state)
out, state = kda_prefill(q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
                         lower_bound=-5.0, initial_state=state_pool,
                         state_indices=state_indices)

# kda_decode(q, k, v, g, beta, state, state_indices, A_log, dt_bias, *,
#            lower_bound=None, scale=None, use_qk_l2norm=True, out=None)
out = kda_decode(q, k, v, g, beta, state_pool, state_indices, A_log, dt_bias,
                 lower_bound=-5.0)

# kda_mtp(q, k, v, g, beta, state, state_indices, A_log, dt_bias, *,
#         cu_seqlens=None, num_accepted_tokens=None, lower_bound=None,
#         scale=None, use_qk_l2norm=True, null_block_id=None, out=None)
out = kda_mtp(q, k, v, g, beta, state_pool, spec_state_indices, A_log,
              dt_bias, cu_seqlens=cu_seqlens,
              num_accepted_tokens=num_accepted_tokens, lower_bound=-5.0)
```

- `q/k/v/g`: BF16. Prefill uses packed contiguous `[T, H, D]` with
  `cu_seqlens` (`[B+1]`, int32/int64); decode uses `[B, H, D]`. See the
  `kda_mtp` docstring for its layouts.
- Decode with D = 128 reads views directly: `q/k/v/g/beta/out`
  may have a token (row) stride as long as heads and features are dense per
  token, and the state pool may be page-strided like in prefill pool mode
  (each slot a contiguous `[H, V, K]` block, `stride(0) >= H * V * K`).
  The no-copy path needs 16-byte aligned `q/k/g` rows and `dt_bias`, dense
  heads and features per token for `v/out` (a row stride is fine), `beta`
  dense over heads (any stride with a single head), and a 16-byte aligned
  state base and slot stride; other layouts take a slower path that copies.
  `out` must not overlap itself. Other head sizes and devices need
  contiguous inputs and state.
- `beta`: raw logits (sigmoid is applied in-kernel), BF16 or FP32, shape of
  `q` without `D`. `A_log`: FP32 `[H]`. `dt_bias`: FP32 `[H, D]`.
- Gate: `lower_bound=None` uses `-exp(A_log) * softplus(g + dt_bias)`; a
  negative `lower_bound` uses `lower_bound * sigmoid(exp(A_log) * (g + dt_bias))`.
- `scale` defaults to `D**-0.5`; `use_qk_l2norm` defaults to `True`.
- State: FP32 or BF16 `[pool, H, V, K]`, updated in place through
  `state_indices` (int32/int64). Decode and MTP treat int64 values outside
  int32 as invalid slots; prefill raises for them. Decode requires `state_indices` `[B]`; a
  negative slot yields zero output and leaves the pool unchanged. MTP requires
  `[N, num_spec + 1]`: it reads slot `[n, num_accepted_tokens[n] - 1]`
  (column 0 when `num_accepted_tokens` is None) and stores the state after
  token `i` to `[n, i]`; slots outside the pool or equal to `null_block_id`
  are skipped. Prefill takes `state_indices`
  `[B]` (negative slots as in decode) together with the pool as
  `initial_state`; without `state_indices` it takes an optional dense
  `[B, H, V, K]` `initial_state` and returns a new final state.
  In prefill pool mode each slot must be a contiguous `[H, V, K]` block, but
  the pool itself may be strided (`stride(0) >= H * V * K`, e.g. a view into a
  larger per-slot cache page). Each valid slot is always read as the initial
  state, so the caller must zero the slots of new sequences beforehand.
- `out` (decode/MTP): optional preallocated BF16 output.
- Prefill checkpoints (FlashInfer / SGLang layout): `checkpoint_state`
  `[N, H, V, K]` typed like the state, `checkpoint_cu_starts` int32 `[B+1]`,
  `checkpoint_indices` int32 `[M]` and `checkpoint_every_n_tokens` (a
  positive multiple of 16). For every `j >= 1` with `j * every <= len_b`,
  the state after the first `j * every` tokens of sequence `b` goes to row
  `checkpoint_indices[checkpoint_cu_starts[b] + j - 1]` when that entry lies
  before `checkpoint_cu_starts[b + 1]` and in `[0, N)`; `-1` skips it.
  Destination rows must be distinct and must not overlap the state slot of
  any sequence in the batch; `out` and the inputs must lie outside the
  memory span of `checkpoint_state`. Requesting checkpoints always runs
  FlashKDA (Intel GPU D-Series), regardless of `DEEPKLOX_KDA_PREFILL_BACKEND`, and needs its
  configuration (see below).

### Prefill with fused short conv (Xe3P)

```python
from deepklox import kda_prefill_with_conv

# kda_prefill_with_conv(qkv, g, beta, cu_seqlens, A_log, dt_bias,
#                       conv_weight_tap_major, conv_state, has_initial_state,
#                       initial_state, state_indices, *, lower_bound,
#                       v_conv_weight_tap_major=None, out=None,
#                       checkpoint_state=None, checkpoint_cu_starts=None,
#                       checkpoint_indices=None, checkpoint_every_n_tokens=0)
#     -> out
```

Equivalent to `causal_conv1d_varlen` (q/k/v, SiLU, no bias) followed by
`kda_prefill(..., use_qk_l2norm=True)`, but the q/k conv runs inside FlashKDA's
K1. `qkv` is the BF16 `[T, 3 * H * D]` projection (rows may be strided, with
`stride(0)` a multiple of 8, `stride(1) == 1` and a 64-byte aligned base, as
`causal_conv1d_varlen` requires on both routes; FlashKDA also needs a row
pitch of at most 16 MiB);
`beta` (BF16 or FP32 `[T, H]`) may be a column slice of the projection: the
fused route reads row-strided beta in place, other layouts are copied;
`conv_weight_tap_major` comes from `causal_conv1d_prepare_weight` (it and a
separate `v_conv_weight_tap_major` need a 64-byte aligned base on both routes);
`conv_state` is BF16 `[slots, 3, >= 3 * H * D]` (a tap stride of at least
its last dimension, so padded tap rows do not overlap; as `causal_conv1d_varlen`
requires, a 64-byte aligned base, a slot stride that is a multiple of 32
elements and a tap stride that is a multiple of 8). `H * D` must be a
multiple of 32, the conv's channel block. `conv_state` and `initial_state`
may interleave in one allocation, also with unequal slot pitches, as long as
no tap row touches a state slot; `initial_state` holds at most INT32_MAX
slots. Both pools are updated in place through `state_indices`; slots that are negative or outside either pool
are skipped. Live sequences need distinct slots, since each launch reads
and writes the same slot. `has_initial_state` (`[B]` bool, `None`: all
False) gates only the conv history: the recurrent state is always read from
the slot, so zero the slots of new sequences first (as vLLM does).
`out` must not overlap any other tensor, `conv_state` and `initial_state`
must not overlap any input, and `lower_bound` must be in `[-5, 0)` after rounding to FP32 on every route.
All inputs, including the shapes
FlashKDA would decline (e.g. a workspace over 2 GiB), are validated before
any state is written.

- Needs an Xe3P device and a build with both the `kda` and `causal_conv1d`
  kernels. The op picks the route in C++: the fused route runs FlashKDA with
  the q/k conv in K1, the unfused route runs the conv and then `kda_prefill`
  with its own backend dispatch. The fused route therefore always rounds
  like FlashKDA (BF16 GEMM operands): with the backend unset, a small
  FP32-state prefill (`T * H <= 4096`) that `kda_prefill` would run on its
  exact FP32 recurrence differs by that rounding when it fuses.
- `flashkda_fused` / `flashkda_decomp` always take the fused route, and
  `default` (no FlashKDA) never does. With the backend unset or `flashkda`
  the op picks the route from the shape: sequences averaging
  at least 512 tokens (2048 with fewer than 64 (sequence, head) pairs, 256
  with at least 512 pairs), and at least 128 pairs of sequences of at most
  64 tokens (with more than 16 heads: up to 2048 pairs, or any number of
  sequences of at most 32 tokens), fuse;
  batches with fewer than 32 pairs and mid-length sequences run unfused,
  where the conv inside K1 costs more than it saves.
- With the backend unset, calls FlashKDA declines (e.g. D != 128 or a
  build without the FlashKDA kernels) run unfused; with a `flashkda*` backend
  they raise before any state is written. The route never depends on which
  Xe3P device runs the call.
- The `checkpoint_*` arguments store prefix-cache checkpoints in the same
  FlashInfer / SGLang layout as `kda_prefill`, on both routes: the fused
  route writes them inside FlashKDA, the unfused route passes them to
  `kda_prefill`. They need the same FlashKDA configuration as
  `kda_prefill`: with the backend unset, a call the fused route declines
  runs unfused, and one plain FlashKDA declines raises before any state is
  written. As in `kda_prefill`, `checkpoint_state` may be the
  `initial_state` pool itself (destination rows distinct and not a slot of
  the batch); it must not overlap `conv_state` (row by row, so the pools
  may interleave in one cache page), `out` or any input, and the grid
  tensors must not overlap either pool or `out`. Checkpoints hold the
  recurrent state only: the conv window to resume from a checkpoint is the
  last `W - 1` raw `qkv` rows before it, which the op does not modify. Near
  a chunk's start the older rows come from `conv_state`, which the op
  updates in place, so the caller must save them before the call (vLLM's
  `MambaPrefillCheckpointExporter` runs before it).

## Prefill backends

Default dispatch:

1. FP32 state with `T * H <= 4096`, head dim other than 128, or a device
   other than Xe3P: generic recurrent kernel (exact FP32 accumulation).
   Calls with prefix-cache checkpoints skip this dispatch and run FlashKDA.
2. Xe3P with Q/K L2 normalization, the default scale and either gate:
   hierarchical C16 backend. It falls back to step 3 if gate decay saturation
   is detected.
3. Otherwise: standalone C16 chunk path (BF16 state is converted to FP32 for
   this call only).

`DEEPKLOX_KDA_FORCE_FAST_PREFILL=1` skips step 1 for D128 calls.

`DEEPKLOX_KDA_PREFILL_BACKEND` selects the prefill backend:

| Value | Backend |
| --- | --- |
| unset | Short D=128 batches with default scale and no checkpoints (`total_tokens <= batches * 16`) use the single-pass streaming recurrent kernel; other eligible calls use FlashKDA (as `flashkda`), falling back to the default dispatch above. Only build and input eligibility fall back. |
| `default` | Default dispatch above (exact FP32 for small FP32-state prefills, else hierarchical C16 on Xe3P when eligible). |
| `flashkda` | Short D=128 FlashKDA-eligible batches without checkpoints (`total_tokens <= batches * 16`) use the single-pass streaming recurrent kernel; all other shapes use the FlashKDA single fused kernel. |
| `flashkda_fused` | FlashKDA single fused kernel. |
| `flashkda_decomp` | FlashKDA two-stage kernels. |

An explicit FlashKDA selection never falls back: an ineligible call raises
`flashkda unavailable:` (build, dtype, head dim, gate) or
`flashkda declined:` (per-call reasons). Any other value raises.
Every backend runs on any Xe3P device; the device is checked once at entry.
Requirements: BF16 Q/K/V/gate, head dim 128, bounded gate with
`-5 <= lower_bound < 0`, Q/K L2 normalization, the default scale, FP32 or BF16
state, 64-byte aligned state slots and activations, and a workspace under
2 GiB.

## Tests

```shell
python -m pytest tests/test_kda.py -v
DEEPKLOX_KERNEL_TEST_SCOPE=ci python -m pytest tests/test_kda.py -v
python -m pytest tests/test_kda.py -k flashkda_backend -v
```

The CI scope runs only the D128 prefill, FlashKDA prefill, decode and MTP
smoke tests.

## Benchmarks

`benchmarks/benchmark_kda.py` reports kernel latency, TFLOPS and effective
bandwidth; `--check` also verifies outputs and states against a torch
reference. `--help` lists all options.

```shell
python benchmarks/benchmark_kda.py --check
python benchmarks/benchmark_kda.py --case-set glm5.3-flash --tp 8
python benchmarks/benchmark_kda.py --case-set flashkda --mode prefill \
  --prefill-backends default no_flashkda hierarchical flashkda_fused flashkda_decomp
```

| Case set | Shapes |
| --- | --- |
| `smoke` (default) | Small prefill, decode B256 H16, MTP B64 H16. |
| `applications` | Applications-reference prefill shapes. |
| `flashkda` | MoonshotAI/FlashKDA published D128 prefill shapes. |
| `glm5.3-flash` / `kimi-linear` | Model heads (64 / 32) at TP1/2/4/8; narrow with `--tp`, `--seqlen`, `--batch`. |

`benchmarks/benchmark_kda_prefill_with_conv.py` compares
`kda_prefill_with_conv` against `causal_conv1d_varlen` + `kda_prefill` on the
same fused qkv buffer, after a bit-exact output/state check against
`causal_conv1d_varlen` + `kda_prefill` with the FlashKDA backend.

```shell
python benchmarks/benchmark_kda_prefill_with_conv.py --heads 32
python benchmarks/benchmark_kda_prefill_with_conv.py --cases 1x512,4x1024
```

`--prefill-backends` runs each prefill case once per backend: `default` (the
default; `DEEPKLOX_KDA_PREFILL_BACKEND` unset, the shipped dispatch),
`no_flashkda` (`DEEPKLOX_KDA_PREFILL_BACKEND=default`), `hierarchical`
(`no_flashkda` plus `DEEPKLOX_KDA_FORCE_FAST_PREFILL=1`), and `flashkda*`
(`DEEPKLOX_KDA_PREFILL_BACKEND=<value>`). `--state-dtype` selects FP32 or BF16
state.
