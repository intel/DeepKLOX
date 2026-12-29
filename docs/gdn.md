# GDN (Gated DeltaNet)

Gated delta-rule linear attention for prefill, decode and speculative decode
verify (MTP), plus the depthwise causal conv1d that feeds it and the gate
activation. The API names and parameter conventions follow FlashInfer's
`gdn_prefill.py` and `gdn_decode.py`.

The optimized kernels target Intel GPU D-Series (formerly Crescent Island) (Xe3P). Which kernel a call reaches depends on
the device, and the choice is made by the same `is_xe3p` check in Python and C++:

| Op | Xe3P | Other XPU devices |
| --- | --- | --- |
| `chunk_gated_delta_rule`, `chunk_gated_delta_rule_with_conv` | Xe3P chunk kernels | Not supported; raises |
| `gated_delta_rule_decode`, `gated_delta_rule_mtp` | Xe3P recurrent kernel; an unsupported shape raises | Generic recurrent kernel |
| `gated_delta_rule_verify` | Xe3P verify kernel; an unsupported shape raises | Not supported; raises |
| `causal_conv1d_fn`, `causal_conv1d_update` | Xe3P conv kernels (see [Limitations](#limitations)) | Generic conv kernels |
| `fused_gdn_gating`, `prepack_causal_conv1d_weight` | Generic | Generic |
| `causal_conv1d_varlen`, `causal_conv1d_varlen_update` | Xe3P standalone conv1d | Not supported; raises |

## Build

```shell
DEEPKLOX_ENABLED_KERNELS=gdn,causal_conv1d \
uv pip install --no-build-isolation -e . -v
```

The `gdn` group holds the GDN ops and their conv front-end. The
`causal_conv1d` group holds only the standalone `causal_conv1d_varlen*` ops.
See [advanced build options](advanced_build_options.md) for the other build
settings.

## Data flow

A GDN layer's mixed QKV projection feeds the causal conv1d, which emits per-head
q/k/v. A separate projection gives the raw `a`/`b` gates. The gated delta rule
consumes the convolved q/k/v and the gates:

```
mixed_qkv --causal_conv1d_fn--> q, k, v --+
                                          +--> chunk_gated_delta_rule --> out, state
mixed_ba (raw a, b) ---------------------+    (gating fused, or fused_gdn_gating first)

mixed_qkv + mixed_ba --chunk_gated_delta_rule_with_conv--> out, state   (one call)

decode:  causal_conv1d_update --> gated_delta_rule_decode / gated_delta_rule_mtp
```

The conv `dim` axis carries only q/k/v channels, laid out `[q | k | v]`. The
gates never pass through the conv ops.

## API

### Prefill

```python
from deepklox import (chunk_gated_delta_rule, chunk_gated_delta_rule_with_conv,
                      causal_conv1d_fn, fused_gdn_gating,
                      prepack_causal_conv1d_weight)

# chunk_gated_delta_rule(q, k, v, g=None, beta=None, scale=None,
#     initial_state=None, initial_state_indices=None, output_final_state=False,
#     cu_seqlens=None, use_qk_l2norm_in_kernel=False, output=None,
#     output_state=None, state_checkpoints=None, checkpoint_cu_starts=None,
#     checkpoint_every_n_tokens=0, use_fused_gdn_gating=False, A_log=None,
#     dt_bias=None, softplus_beta=1.0, softplus_threshold=20.0,
#     use_fused_gated_rmsnorm=False, output_gate=None, norm_weight=None,
#     norm_eps=1e-5, norm_activation="silu", cu_seqlens_cpu=None,
#     launch_mode="auto")
#   -> output, or (output, output_state) if output_final_state

# chunk_gated_delta_rule_with_conv(x, weight, mixed_ba, A_log, dt_bias,
#     conv_states, query_start_loc, num_k_heads, num_v_heads, head_k_dim,
#     head_v_dim, bias=None, activation="silu", cache_indices=None,
#     has_initial_state=None, initial_state=None, output=None,
#     output_state=None, scale=None, softplus_beta=1.0,
#     softplus_threshold=20.0, conv_placement="chunk_kernels", round_v=True,
#     query_start_loc_cpu=None, weight_tap_major=None, launch_mode="auto")
#   -> (output, output_state)

# causal_conv1d_fn(x, weight, bias=None, activation="silu", conv_states=None,
#     cache_indices=None, has_initial_state=None, query_start_loc=None,
#     apply_qkv_split=False, num_q_heads=0, num_k_heads=0, num_v_heads=0,
#     head_q_dim=0, head_k_dim=0, head_v_dim=0, apply_l2norm=False,
#     l2norm_eps=1e-6, query_start_loc_cpu=None, weight_tap_major=None)
#   -> (q, k, v) if apply_qkv_split, else one tensor shaped and strided like x

# fused_gdn_gating(A_log, a, b, dt_bias, softplus_beta=1.0,
#     softplus_threshold=20.0) -> (g, beta)

# prepack_causal_conv1d_weight(weight) -> weight.t().contiguous()
```

- `chunk_gated_delta_rule`: packed varlen only. `q`/`k` are
  `[total_seq_len, H, K]`, `v` is `[total_seq_len, HV, V]`, all contiguous.
  `cu_seqlens` (`[num_seqs + 1]`, **int64**) is required, starts at 0 and ends
  at `q.size(0)`. The output is `[total_seq_len, HV, V]` in `q`'s dtype.
- Gates: `g` and `beta` are required, `[total_seq_len, HV]` float32, with `g`
  in **exp (decay) space**, values in `(0, 1]`. Callers with log-space `g`
  (FLA, vLLM) pass `torch.exp(g)`. With `use_fused_gdn_gating=True`, `g`/`beta`
  carry the raw `a`/`b` projections instead, and the kernel computes
  `g = exp(-exp(A_log) * softplus(a + dt_bias))` and `beta = sigmoid(b)` from
  `A_log`/`dt_bias` (`[HV]`).
- State: `[num_seqs, HV, V, K]` (V-major, K-last), or a `[pool_size, ...]`
  pool with `initial_state_indices` (`[num_seqs]`, int32/int64; a negative
  entry starts that sequence from zeros). `initial_state` is read only and must
  be contiguous. `output_state` is always written, indexed by sequence
  position, not by pool slot: scatter it back into a paged pool yourself.
  `output_final_state` only selects the return arity.
- `use_qk_l2norm_in_kernel` normalizes q and k per head inside the kernel; the
  caller's q/k are left untouched. `scale` defaults to `1/sqrt(K)`; `0.0` is
  rejected.
- `cu_seqlens_cpu`: a host copy of `cu_seqlens`. With it, the op checks the
  bounds of a packed batch and can route a batch of short sequences to the
  recurrent kernel (see [Design](#design)). `cu_seqlens` is never read back
  to the host.
- `chunk_gated_delta_rule_with_conv` computes `causal_conv1d_fn`
  (`apply_qkv_split=True`, no L2 norm) followed by `chunk_gated_delta_rule`
  (`use_qk_l2norm_in_kernel=True`, `use_fused_gdn_gating=True`) in one call.
  `x` is vLLM's `mixed_qkv.transpose(0, 1)`, logical `[dim, total_tokens]`
  with channels stride-1, where `dim = 2 * num_k_heads * head_k_dim +
  num_v_heads * head_v_dim`. `mixed_ba` is `[total_tokens, 2 * num_v_heads]`,
  bf16, contiguous: `b` for every v-head, then `a` (vLLM's `in_proj_ba`
  output). `query_start_loc` is int32. `has_initial_state[s] = False` starts
  sequence `s` from zeros for both the conv history and the recurrent state;
  `None` continues both. `initial_state`, if given, is
  `[num_seqs, HV, V, K]` float32, contiguous (not a pool).
- `causal_conv1d_fn`: depthwise causal conv of width `W = weight.size(1)`
  (`taps = W - 1`), optional SiLU (`"silu"`/`"swish"`; `None` or `""` for
  none), optional per-head q/k L2 norm (`apply_l2norm`), optional q/k/v split.
  `x` is logical `[dim, total_tokens]` with any strides; `weight` is
  `[dim, W]`. `query_start_loc` (`[num_seqs + 1]`, int32) is required.
  The head geometry (`num_*_heads`, `head_*_dim`) is always required, because
  it defines the channel split of `dim`; `apply_qkv_split` selects only the
  output layout. With the split, `q`/`k`/`v` are token-major
  `[total_tokens, num_*_heads, head_*_dim]`.
- Conv state: `conv_states` is a pool, logical `[pool_size, dim, taps]`, in
  `x`'s dtype, or float32 next to bf16 `x` on Xe3p (the history is read
  rounded to bf16, as `causal_conv1d_update` reads it; the inputs are written
  back exactly), slot per sequence from `cache_indices` (int32; default slot
  `s`). It is **updated in place**: each sequence's last `taps` inputs are
  written back, so `causal_conv1d_update` can continue the stream.
  `has_initial_state[s]` (bool) reads the slot's history; otherwise the start
  is zero-padded.
- `fused_gdn_gating`: `a`/`b` are `[total_tokens, num_heads]`
  float32/float16/bfloat16, same dtype; `A_log`/`dt_bias` are `[num_heads]`.
  Returns new float32 `g` (exp space) and `beta`. `chunk_gated_delta_rule`
  takes these by default. Decode, MTP and verify take the raw `a`/`b`, or these
  with `use_fused_gdn_gating=False`, reshaped to their `a`/`b`.
- `prepack_causal_conv1d_weight` returns the tap-major `[W, dim]` weight the
  Xe3P conv kernels read. Compute it once at load time and pass it as
  `weight_tap_major` next to `weight`; recompute it whenever `weight` changes.

### Decode and MTP

```python
from deepklox import (gated_delta_rule_decode, gated_delta_rule_mtp,
                      causal_conv1d_update)

# gated_delta_rule_decode(q, k, v, state, A_log, a, dt_bias, b, scale=None,
#     output=None, use_qk_l2norm=False, initial_state=None,
#     initial_state_indices=None, output_state_indices=None,
#     use_fused_gated_rmsnorm=False, output_gate=None, norm_weight=None,
#     norm_eps=1e-5, norm_activation="silu", use_fused_gdn_gating=True)
#   -> (output, updated_state)

# gated_delta_rule_mtp(q, k, v, initial_state, initial_state_indices, A_log,
#     a, dt_bias, b, scale=None, output=None, intermediate_states_buffer=None,
#     ssm_state_indices=None, output_state_indices=None, cu_seqlens=None,
#     disable_state_update=True, use_qk_l2norm=False,
#     use_fused_gated_rmsnorm=False, output_gate=None, norm_weight=None,
#     norm_eps=1e-5, norm_activation="silu", use_fused_gdn_gating=True)
#   -> (output, initial_state)

# causal_conv1d_update(x, conv_state, weight, bias=None, activation="silu",
#     conv_state_indices=None, num_accepted_tokens=None, query_start_loc=None,
#     max_seq_len=None, apply_qkv_split=False, num_q_heads=0, num_k_heads=0,
#     num_v_heads=0, head_q_dim=0, head_k_dim=0, head_v_dim=0,
#     apply_l2norm=False, l2norm_eps=1e-6, weight_tap_major=None)
#   -> (q, k, v) if apply_qkv_split, else one tensor shaped like x
```

- Decode advances each of `B` sequences by one token: `q`/`k` are
  `[B, 1, H, K]`, `v` and the output `[B, 1, HV, V]`. Gating is fused by
  default: pass the raw `a`/`b` (`[B, 1, HV]`, **`q`'s dtype**) and
  `A_log`/`dt_bias` (`[HV]`), not the output of `fused_gdn_gating`. With
  `use_fused_gdn_gating=False` (decode, MTP and verify), `a` carries the
  precomputed decay `g` in exp space and `b` the post-sigmoid `beta`, both
  float32, and `A_log`/`dt_bias` are `None`: the kernel runs the recurrence alone.
- Decode state, exactly one of two modes. Direct: `state`, dense
  `[B, HV, V, K]`, contiguous, updated in place. Pool: `initial_state`
  `[pool_size, HV, V, K]` with `initial_state_indices` (`[B]`, int32/int64);
  the pool axis may be strided (a paged `as_strided` view works), but each
  slot must be row-major inside. A negative read index starts from zeros.
  `output_state_indices` writes to other slots (negative entries discard the
  update); duplicate write slots race. On Xe3P a write slot must not also be
  another sequence's read slot in the same call.
- MTP advances each sequence by `T` tokens, for speculative-decode verify.
  Rectangular layout: `q`/`k` `[B, T, H, K]`, `v` `[B, T, HV, V]`, `a`/`b`
  `[B, T, HV]`. Packed varlen (`cu_seqlens` given, `[B + 1]`): a leading
  batch axis of 1, e.g. `q` `[1, total, H, K]`. The state is always a pool,
  updated in place. Per-token states can be captured for rollback, in one of
  two exclusive forms: `intermediate_states_buffer`
  (`[B or pool_size, cache_steps, HV, V, K]`, rectangular only) or
  `ssm_state_indices` (`[B, T]`, or `[B, T_max]` in varlen mode; the state
  after token `t` goes to pool slot `[s, t]`, negative entries skip it).
  `disable_state_update=True` (default) skips only the final commit; then
  `output_state_indices` must be `None`.
- `causal_conv1d_update` resumes from a cached conv state. Two independent
  switches select the mode: `num_accepted_tokens` (int32, `[batch]`) turns on
  speculative mode, and `query_start_loc` (int32) turns on packed varlen
  mode. `x` is contiguous: `[batch, dim]` or `[batch, num_tokens, dim]`, or
  `[total_tokens, dim]` in varlen mode. In decode mode the state is exactly
  `taps` wide. In speculative mode it is at least `taps + (seq_len - 1)` wide,
  and the read start rolls back to `num_accepted_tokens[s] - 1`, discarding
  rejected drafts. `conv_state_indices[s] = -1` skips that sequence's state
  and output writes. Pass `max_seq_len` (host int) for an exact width check in
  varlen speculative mode. With the split, the outputs are
  `[batch, num_tokens, num_*_heads, head_*_dim]` (`num_tokens == 1` for 2D
  `x`), the decode/MTP `q`/`k`/`v` layout, or
  `[total_tokens, num_*_heads, head_*_dim]` in varlen mode.
  On Xe3P, rectangular two-token MTP updates use a two-row pass in place
  of the generic four-row pass. The BF16 occupancy path keeps priority.
  Packed updates and configurations that fall back to one row are unchanged.

### Speculative verify

```python
from deepklox import (gated_delta_rule_verify,
                      gated_delta_rule_prepare_verify_tensor,
                      gated_delta_rule_verify_state_size)

# gated_delta_rule_verify(q, k, v, state, state_slots, A_log, a, dt_bias, b,
#     scale=None, output=None, verify_state=None, log_slots=None,
#     num_replay=None, cu_seqlens=None, use_qk_l2norm=False,
#     use_fused_gdn_gating=True) -> output

# gated_delta_rule_prepare_verify_tensor(num_slots, num_v_heads, head_v_dim,
#     *, device) -> uninitialized float32
#     [num_slots, gated_delta_rule_verify_state_size(num_v_heads, head_v_dim)]

# gated_delta_rule_verify_state_size(num_v_heads, head_v_dim) -> int
```

- `gated_delta_rule_verify` is the verify step of speculative decode with one
  state per sequence instead of MTP's checkpoint per token. Token 0 of each
  sequence is the already committed input token, tokens 1 onward are drafts.
  The op writes every output and the state after token 0 (to
  `state_slots[s, 0]`), and records each later token `t` (its decay, per-row
  update and raw key) in row `log_slots[s, t - 1]` of `verify_state`. The next
  call passes `num_replay[s] = accepted - 1`, and the kernel re-applies those
  records before its own tokens, which reproduces the state after the accepted
  prefix bit for bit on the sequential kernels with a float32 pool; the chunk
  kernels sum in another order and match to rounding. Use `gated_delta_rule_mtp`
  when token 0 may be rejected.
- Layouts as in MTP: rectangular `[B, width, ...]` with `state_slots`
  `[B, width]`, or packed varlen with `cu_seqlens` (`[B + 1]`, at most `width`
  tokens per sequence). bf16 `q`/`k`/`v`/`a`/`b` (raw gate logits, gated in
  the kernel), or, with `use_fused_gdn_gating=False`, float32 `a` = decay `g`
  in exp space, values in `(0, 1]`, and `b` = post-sigmoid `beta`, with
  `A_log`/`dt_bias` None, as in decode and MTP. `K = 128`, `V` in
  {64, 128, 256}, `1 <= width <= 8`, float32 or bfloat16 state (the recurrence
  runs in float32; a bfloat16 pool rounds the state on every store). With fused
  gating, as in MTP, `A_log`/`dt_bias` may be float32, float16 or bfloat16.
  Index tensors may be int32 or int64; float32 and contiguous int32 reach the
  kernel without a copy. Columns `t >= 1` of
  `state_slots` optionally checkpoint the state after token `t` (negative
  entries skip it). A negative
  `state_slots[s, 0]` marks an inactive sequence: zero outputs, no state or log
  access. The records of a sequence end at its first negative log slot.
- An inactive sequence, or one with no tokens in a call, keeps its records
  pending: its next call passes the same `num_replay` again. The replay count is
  clamped to the call's leading non-negative log slots (at most `width - 1`).
- `gated_delta_rule_prepare_verify_tensor` allocates the `verify_state` pool,
  normally `B * (width - 1)` rows. Allocate it once, outside graph capture.

### Standalone causal conv1d

```python
from deepklox import (causal_conv1d_prepare_weight, causal_conv1d_varlen,
                      causal_conv1d_varlen_update)

# causal_conv1d_prepare_weight(weight) -> [W, dim] bfloat16
# causal_conv1d_varlen(x, weight_tap_major, query_start_loc, conv_states=None,
#     cache_indices=None, has_initial_state=None, bias=None, activation="silu",
#     pad_slot_id=-1, num_tokens=None, out=None)
# causal_conv1d_varlen_update(x, conv_state, weight_tap_major,
#     conv_state_indices=None, bias=None, activation="silu", pad_slot_id=-1,
#     out=None)
```

A plain depthwise causal conv1d (+ SiLU) on token-major activations, with no
q/k/v split or L2 norm. The KDA layers use it through `kda_causal_conv1d`.
`x` is `[T, dim]` bf16, or up to three `[T, c_i]` channel segments (for
example separate q/k/v projections, or strided slices of one projection).
`weight_tap_major` comes from `causal_conv1d_prepare_weight`, which takes
`[dim, W]` (or one tensor per segment) in float32 or bf16. The state pool uses
vLLM's `[slots, W - 1, dim]` layout, bf16 or float32. A sequence whose slot is
`pad_slot_id` writes zero output rows and no state in `causal_conv1d_varlen`,
and neither output nor state in `causal_conv1d_varlen_update`. The update op
always reads each slot's history; use `causal_conv1d_varlen` when some
sequences have none.

For small width-4 bf16 prefills, Xe3P can distribute the conv channels across
more work-groups, with or without a bf16 state pool. This supports a single
input surface (including adjacent q/k/v views) and one to three aligned outputs.

### Example: prefill, then one decode step

```python
import torch
import deepklox as dk

Hk, Hv, D, W, pool = 16, 32, 128, 4, 8
dim = 2 * Hk * D + Hv * D
dev, bf16 = "xpu", torch.bfloat16

weight = torch.randn(dim, W, device=dev, dtype=bf16)
weight_tm = dk.prepack_causal_conv1d_weight(weight)          # once, at load
A_log = torch.randn(Hv, device=dev)
dt_bias = torch.randn(Hv, device=dev)
# Conv state stored [pool, taps, dim], passed as the logical [pool, dim, taps].
conv_states = torch.zeros(pool, W - 1, dim, device=dev, dtype=bf16).transpose(1, 2)
ssm_states = torch.zeros(pool, Hv, D, D, device=dev)         # fp32 [pool, HV, V, K]
slots = torch.tensor([3, 5], device=dev, dtype=torch.int32)

# Prefill two new sequences of 300 and 700 tokens.
qsl_cpu = torch.tensor([0, 300, 1000], dtype=torch.int32)
mixed_qkv = torch.randn(1000, dim, device=dev, dtype=bf16)
mixed_ba = torch.randn(1000, 2 * Hv, device=dev, dtype=bf16)
out, final_state = dk.chunk_gated_delta_rule_with_conv(
    mixed_qkv.t(), weight, mixed_ba, A_log, dt_bias, conv_states,
    qsl_cpu.to(dev), num_k_heads=Hk, num_v_heads=Hv, head_k_dim=D,
    head_v_dim=D, cache_indices=slots,
    has_initial_state=torch.zeros(2, device=dev, dtype=torch.bool),
    query_start_loc_cpu=qsl_cpu, weight_tap_major=weight_tm)
ssm_states[slots.long()] = final_state   # output_state is per sequence

# One decode step for both sequences.
x = torch.randn(2, dim, device=dev, dtype=bf16)
q, k, v = dk.causal_conv1d_update(
    x, conv_states, weight, conv_state_indices=slots, apply_qkv_split=True,
    num_q_heads=Hk, num_k_heads=Hk, num_v_heads=Hv,
    head_q_dim=D, head_k_dim=D, head_v_dim=D, weight_tap_major=weight_tm)
a = torch.randn(2, 1, Hv, device=dev, dtype=bf16)
b = torch.randn(2, 1, Hv, device=dev, dtype=bf16)
out, _ = dk.gated_delta_rule_decode(
    q, k, v, None, A_log, a, dt_bias, b, use_qk_l2norm=True,
    initial_state=ssm_states, initial_state_indices=slots)
```

## Design

**Chunked prefill.** `chunk_gated_delta_rule` splits each sequence into
64-token chunks and runs as two device launches on one queue, with no host
wait between them. The first launch works on all chunks in parallel. The
second walks each sequence's chunks in order, carrying the recurrent state.
Sequences of any length are supported; the last chunk may be partial.

**Short first launches write through L1.** A round is as many (chunk, k_head)
items as the device holds resident at once (256 on a 32-XeCore part). When the
first launch runs at most 4 rounds, it stores `A^-1` and `o2` with L1
write-through instead of write-back, so its end does not wait for the dirty L1
lines to drain. Longer first launches, and the second launch, keep write-back,
which is faster there. `DEEPKLOX_GDN_L1WT_MAX_ROUNDS` overrides the bound (0 =
always write-back).

**The first launch staggers its start.** The 4 work-groups that share a XeCore
would issue their first Q/K loads together and jam L1 and L2. So work-group
slot `s` of each XeCore waits `s` times a built-in offset of about one Q.K^T
GEMM before its first item. Launches of less than four rounds of (chunk, k_head)
items start at once: when the kernel before them left q/k in L2, as the conv1d does
in a model, a short launch does not win the delay back. A first launch that
convolves q/k (`conv_placement="chunk_kernels"`, below) does not stagger.
`DEEPKLOX_GDN_L1_STAGGER_TICKS` overrides the offset (0 = no stagger; see
[configuration.md](configuration.md)).

**Decode and MTP.** `gated_delta_rule_decode` is a single recurrent launch that
keeps the state slice in registers. `gated_delta_rule_mtp` is the same kernel
with a loop over `T` tokens: it reads the state once, steps it `T` times and
writes it once, instead of paying the state round trip per token.

**Tiny prefills go through the MTP kernel.** A chunk is 64 tokens, so a very
short prefill is mostly padding and still pays two launches. On Xe3P,
`chunk_gated_delta_rule` runs prefills whose longest sequence is at most 6
tokens (batches of 1 or 2 sequences) or 4 tokens (larger batches) through the
MTP kernel instead. The route needs the sequence lengths on the host: a single
sequence always has them, a batch only when `cu_seqlens_cpu` is passed. It also
needs `K` in {32, 64, 128}, float32 state and the default softplus
parameters. `DEEPKLOX_GDN_PREFILL_RECURRENT_MAX_T` overrides the cutoff (0
disables the route, 64 is the maximum).

**Fusions.**

- **Gating.** Decode, MTP and verify form `g` and `beta` in the kernel from the
  raw `a`/`b` unless `use_fused_gdn_gating=False`, which takes them precomputed.
  In prefill, `use_fused_gdn_gating=True` forms them in the kernel: the chunk
  kernels form the gates where they consume them, so no gate tensor is written
  and no gating kernel runs. `fused_gdn_gating` remains for callers that need
  `g`/`beta` as tensors.
- **q/k L2 norm.** Normalize once, either in the conv
  (`causal_conv1d_fn(apply_l2norm=True)`) or in the delta-rule kernel
  (`use_qk_l2norm_in_kernel=True` / `use_qk_l2norm=True`), not both.
- **Conv front-end.** `causal_conv1d_fn` and `causal_conv1d_update` consume
  vLLM's `mixed_qkv` layout directly and write per-head `q`/`k`/`v`
  (`apply_qkv_split=True`), so no transpose or split kernel runs between the
  conv and the delta rule.
- **Conv inside the chunk kernels.** `chunk_gated_delta_rule_with_conv` takes
  the projection output and runs the conv in one of two places:
  - `conv_placement="chunk_kernels"` (default): the first chunk launch
    convolves q/k and reads the raw gates from `mixed_ba`; the second convolves
    v per chunk straight from `x` and commits the conv state. That is two
    launches in all, and v is never written to memory.
  - `conv_placement="separate_kernel"`: the conv runs as its own kernel ahead
    of the two chunk launches.

  With `round_v=True` (default) the in-kernel v is rounded to bf16 exactly as
  the separate conv stores it, so q, k, v and the conv state match
  `"separate_kernel"` bit for bit. `round_v=False` keeps v in fp32: one
  rounding fewer, still within bf16 tolerance.

**`launch_mode`.** Both prefill ops take `"auto"` (default), `"single"` (the
single-launch kernel) or `"two"` (exactly two chunk launches). A forced mode
raises, before any side effect, on a problem its route cannot run. Under
`"auto"`, `chunk_gated_delta_rule_with_conv` with `"chunk_kernels"` and
`round_v=True` may instead run `causal_conv1d_fn` and then the recurrent
kernel or the single launch, or, for short sequences at `HV = 2 x H_k` with
4, 8 or 16 k-heads and a bf16 `conv_states` (16 k-heads: a bf16 state too), the
conv inside the single launch: one launch in all. The choice reads only shapes, dtypes and
`query_start_loc_cpu`, so a captured XPU graph keeps it.

**Fallback from `"chunk_kernels"`.** The launcher runs the conv as a separate
kernel, with the same results and never as an error, wherever the in-kernel
conv cannot run or would be slower:

- conv width above 4;
- `head_k_dim` above 128;
- an `x` row pitch that is not a multiple of 64 bytes;
- fewer `chunks x num_k_heads` work items than the first launch holds resident
  at once, where the in-kernel conv would run on too few sub-groups;
- half or more of the chunk rows padding (short sequences), counted only when
  the chunk total is exact: with `query_start_loc_cpu` or a single sequence;
- both fewer `sequences x num_k_heads` pairs than Xe-cores and fewer
  `sequences x num_v_heads` chains than 1.5 per Xe-core, where the second
  launch's serial chunk walk runs on too few of them.

The chunk count comes from `query_start_loc_cpu` when given. Without it, a
batch is sized by an upper bound (up to one chunk more per sequence).

With `query_start_loc_cpu`, one long sequence among short ones also falls back:
the second launch's walk is as long as the longest sequence, so the sequences
are counted as total chunks / longest sequence's chunks. The conv then moves
when that count times `num_k_heads` is under 3/8 of the Xe-cores and times
`num_v_heads` under 1.5 per Xe-core.

## Performance

- **Conv in the chunk kernels.** It saves the conv launch and the v round trip
  through memory, which made the measured prefill shapes faster end to end
  overall than either separate-conv configuration. Small grids gain little or
  lose, which is why the fallback rule sends them to the separate conv.
- **`round_v=False`** is slightly faster than `round_v=True`.
- **Fused gating** in prefill removes the gating kernel and the `g`/`beta`
  tensors. Decode, MTP and verify fuse it unless `use_fused_gdn_gating=False`.
- **Tiny prefills** run one recurrent launch instead of two chunk launches
  over mostly padded chunks. Larger batches fill more of the GPU on the chunked
  path, so the cutoff is lower for them.
- **MTP vs repeated decode.** Decode is bound by the latency of the state
  bytes. MTP reads and writes the state once for `T` tokens, where `T`
  decode calls pay that round trip `T` times. Compare the two per token.
- **Host syncs.** Pass `cu_seqlens_cpu` / `query_start_loc_cpu` when you have
  them. Offsets must run from 0 to the token count without decreasing. The
  kernels read only the device offsets, and the checks read only the host
  copy, so the host copy must hold the same values on every call, XPU graph
  replays included. `chunk_gated_delta_rule_with_conv` also sizes its
  workspaces from the host copy, so a stale one can under-size them. A single
  sequence is never checked; it is taken to span all the tokens. For a
  multi-sequence batch on Xe3P:
  - `causal_conv1d_fn` and `chunk_gated_delta_rule_with_conv` check the
    offsets from `query_start_loc_cpu`, or, without it and with
    `DEEPKLOX_GDN_VALIDATE=1`, from a host copy of `query_start_loc` (one
    stream sync per call, which XPU graph capture rejects). Any value other
    than empty or `0` turns the check on, `false` and `off` included; leave
    the variable unset to turn it off. A failed check raises `RuntimeError`.
    `chunk_gated_delta_rule_with_conv` skips the check on empty input, where
    it launches nothing.
  - `chunk_gated_delta_rule` checks `cu_seqlens` only from `cu_seqlens_cpu`
    (`DEEPKLOX_GDN_VALIDATE` does not apply) and raises `NotImplementedError`
    on a failed check. Without the host copy a batch also cannot take the
    tiny-prefill route.
  - Unchecked malformed offsets give all three ops undefined output and state,
    with no error: they can read or write out of bounds or leave output rows
    unwritten.
- **Prepacked weights.** Without `weight_tap_major`, the Xe3P conv ops
  transpose `weight` on every call.

## Limitations

Python-side checks raise `ValueError` / `TypeError`; shapes the Xe3P prefill
cannot run raise `NotImplementedError` from `chunk_gated_delta_rule`; the other
Xe3P rejections raise `RuntimeError` from the C++ op before it launches a
kernel. An unsupported decode or MTP shape is an error, not a fallback to
another kernel.

| Op (Xe3P) | Supported |
| --- | --- |
| `chunk_gated_delta_rule` | bf16 q/k/v; float32 `g`/`beta` (with fused gating, raw `a`/`b` in any float dtype); float32 state; `K` and `V` multiples of 64 with `K <= 192`; `H_q == H_k` (no GQA); `HV` a multiple of `H_k`. |
| `chunk_gated_delta_rule_with_conv` | bf16 `x`, weight, bias and `mixed_ba`; `conv_states` bf16 or float32; conv width 2 to 8; `head_k_dim` and `head_v_dim` multiples of 64 with `head_k_dim <= 192`; `HV` a multiple of `H_k`; float32 state; `x` and `conv_states` layouts and the `query_start_loc` rule as for `causal_conv1d_fn`, except that empty input is accepted and its offsets are not checked; no `PAD_SLOT_ID` in `cache_indices`. |
| `gated_delta_rule_decode` | bf16 q; `K` 32, 64 or 128; float32 or bf16 state; fused gating, or precomputed float32 `g`/`beta` (`use_fused_gdn_gating=False`). |
| `gated_delta_rule_mtp` | As decode, with 1 to 64 tokens per sequence. |
| `causal_conv1d_fn` | bf16 `x`; `apply_qkv_split=True`; `conv_states` given, channel stride 1, tap stride a multiple of 16 bytes, slot stride a multiple of 64 bytes; width 2 to 8; `H_q == H_k`, `head_q_dim == head_k_dim`, `HV` a multiple of `H_k`; `head_k_dim` and `(HV / H_k) * head_v_dim` multiples of 32; channel-contiguous `x` with a 16-byte row pitch and a 64-byte aligned base; contiguous weight and bias; nonempty input; `query_start_loc` from 0 to `total_tokens`, nondecreasing, checked only as described in Host syncs. Fused L2 norm also needs width other than 8, `l2norm_eps = 1e-6` and `head_k_dim <= 256`. |
| `causal_conv1d_update` | bf16 `x`; bf16 or float32 state (speculative calls the Xe3P MTP kernel declines need state in `x`'s dtype); width 2 to 8; the head rules of `causal_conv1d_fn`; head dims 32, 64, 128 or 256 for the split, normalized, speculative and float32-state paths; state with channel stride 1, 16-byte tap stride and 64-byte slot stride. A speculative call outside these, with state in `x`'s dtype, runs the generic kernel instead. |
| `causal_conv1d_varlen*` | Xe3P only. bf16 activations; bf16 or float32 state in `[slots, W - 1, dim]` (the `[slots, dim, W - 1]` layout is not supported); each segment a multiple of 32 channels, 64-byte aligned base, row stride a multiple of 8 elements (32 for the streaming output store); width 2 to 8. |

On every device:

- Prefill takes only the packed varlen layout; `cu_seqlens` /
  `query_start_loc` is required. `chunk_gated_delta_rule` takes int64
  `cu_seqlens`, the conv ops and `chunk_gated_delta_rule_with_conv` take int32
  `query_start_loc`.
- `chunk_gated_delta_rule` cannot read a strided or paged state pool: gather
  the slots into a contiguous tensor first. The decode and MTP pools may be
  strided along the pool axis.
- float16 state is accepted by the prefill op's type check but not by decode
  or MTP, so it cannot be carried end to end; on Xe3P prefill needs float32.
- Decode and MTP: `K` is 32, 64 or 128; `V` is a
  multiple of 32 and `HV` a multiple of `H`.
- The conv ops accept widths 2 to 16 at the Python check; the Xe3P kernels
  take 2 to 8 and the in-kernel conv of `chunk_gated_delta_rule_with_conv`
  only up to 4 (wider runs the separate conv).
- `use_fused_gated_rmsnorm=True` is not implemented in any kernel yet and
  raises; apply `RMSNormGated` to the output yourself.
- State checkpoints (`state_checkpoints`, `checkpoint_cu_starts`,
  `checkpoint_every_n_tokens`) follow FlashInfer's layout and are stored at
  chunk ends: the interval must be a multiple of 64, `head_size` must be 128,
  the rows are float32 (or bfloat16 with a bfloat16 state: the buffer's dtype
  picks), and a checkpointed call takes the tiny-prefill route, which stores
  none, only when the call holds fewer tokens than the interval. The
  SmallBatch v2 prefill (`G = 3`, `3 * B * HK <= X`, `L >= 256`, single
  sequence or eager `cu_seqlens_cpu`, fp32 or bfloat16 rows) and the single
  launch store checkpoints only when `state_checkpoints` starts on a 64-byte
  boundary, and the single launch stores bfloat16 rows only at V/K ratios 2, 4
  and 8 when it puts two v heads in a work-group (a call too small to fill the
  device may get one); otherwise the two chunk launches run where they would.
  `checkpoint_cu_starts` must be non-decreasing (it is not read back; a row
  two sequences reach is unspecified), and `state_checkpoints` must not share
  memory with the call's other tensors.
  `chunk_gated_delta_rule_with_conv` takes no checkpoints.
- `scale=0.0` is rejected; pass `None` for `1/sqrt(K)`.

## Tests

```shell
python -m pytest tests/gdn -v
DEEPKLOX_KERNEL_TEST_SCOPE=ci python -m pytest tests/gdn -v
python -m pytest tests/test_causal_conv1d.py -v
```

| File | Covers |
| --- | --- |
| `tests/gdn/test_gdn_prefill.py` | `chunk_gated_delta_rule` |
| `tests/gdn/test_gdn_prefill_conv.py` | `chunk_gated_delta_rule_with_conv` against `causal_conv1d_fn` + `chunk_gated_delta_rule` |
| `tests/gdn/test_gdn_decode.py` | `gated_delta_rule_decode` |
| `tests/gdn/test_gdn_mtp.py` | `gated_delta_rule_mtp` |
| `tests/gdn/test_gdn_verify.py` | `gated_delta_rule_verify` chains against an fp64 sequential reference, the bit-exact replay, and its allocator |
| `tests/gdn/test_gdn_aux.py` | `fused_gdn_gating`, `causal_conv1d_fn`, `causal_conv1d_update`, `prepack_causal_conv1d_weight` |
| `tests/gdn/test_gdn_conv_mtp.py` | Xe3P conv update state and normalization paths |
| `tests/gdn/test_gdn_bench_memory.py` | The memory estimate of `benchmarks/benchmark_op_gdn.py` |
| `tests/gdn/test_gdn_kernel_sources.py` | Kernel include paths (no GPU) |
| `tests/test_causal_conv1d.py` | `causal_conv1d_varlen`, `causal_conv1d_varlen_update` |

The reference recurrence is `tests/gdn/reference_delta_rule.py`. The default
scope is `full`; `ci` runs a smoke subset.

## Benchmarks

`--help` lists every script's options. Each takes `--warmup`, `--iters` and
`--l2-flush` (`docs/benchmarking.md`), with the dirty sweep by default. All but
`benchmark_gdn_prefill_conv.py` also take the shared `--timer`: `profiler` by default,
`event` in `benchmark_conv1d_silu_cc1d.py`. With
`--l2-flush clean` each also reports the write-back of what a call left dirty in L2
(`docs/benchmarking.md`, "The write-back column").

```shell
python benchmarks/benchmark_gdn_prefill_conv.py --csv out.csv
python benchmarks/benchmark_gdn_verify.py --V 128 --widths 4 --batch-sizes 20
python benchmarks/benchmark_op_gdn.py
python benchmarks/benchmark_op_gdn.py --gdn-core --sweep
python benchmarks/benchmark_op_gdn.py --sweep --scenario decode --ops verify --decode-tokens 4
python benchmarks/benchmark_model_gdn.py
python benchmarks/benchmark_causal_conv1d.py
```

| Script | Measures |
| --- | --- |
| `benchmark_gdn_prefill_conv.py` | Median E2E of `causal_conv1d_fn` + `chunk_gated_delta_rule` vs `chunk_gated_delta_rule_with_conv` in both placements and with `round_v=False` |
| `benchmark_gdn_verify.py` | `gated_delta_rule_verify` against `gated_delta_rule_mtp` with a checkpoint per token (device time) |
| `benchmark_op_gdn.py` | Conv, GDN and the composed layer for prefill, decode and MTP with fused gating; with `--gdn-core` (alias `--unfused`), the GDN op alone with precomputed float32 gates and pre-normalized q/k; with `--ops verify`, `gated_delta_rule_verify` on the MTP rows as vLLM calls it, with fused gating or, with `--gdn-core`, precomputed float32 gates; with `--no-host-offsets` and `--conv-history`, prefill without host offsets and with a conv history in the slot pool, as vLLM calls it (device time, reference check) |
| `benchmark_model_gdn.py` | The GDN layer over the model's layers, each with its own buffers (device time per pass and per layer) |
| `benchmark_causal_conv1d.py`, `benchmark_conv1d_silu_cc1d.py` | The standalone `causal_conv1d_varlen*` ops |

## Kernel internals

The chunked prefill's stage design, numerics and work mapping are in
[csrc/gdn/kernels/README.md](../csrc/gdn/kernels/README.md). The launch rules and the
remaining kernel details are in the source comments under `csrc/gdn/kernels/` and
`csrc/causal_conv1d/kernels/`.
