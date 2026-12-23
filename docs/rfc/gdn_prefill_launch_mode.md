# RFC: `launch_mode` for the GDN prefill ops

Status: draft. Owner: @nizkovich. Code owners: `/csrc/gdn/`.

## Problem

`chunk_gated_delta_rule` picks its kernels (recurrent, single launch, two
chunk launches) internally. `chunk_gated_delta_rule_with_conv` has none of
these routes: it always runs the two chunk kernels, with the causal conv
either inside them or in its own kernel first. A caller cannot force a route,
so tests and benchmarks cannot compare the routes on the same problem, and a
regression in one route cannot be isolated.

The with-conv op loses time on short and medium prefills, where the conv
kernel followed by the single launch (or the recurrent kernel for a few
tokens) is faster than the chunk kernels. Across a sweep of serving shapes
(1 to 64 sequences, 1 to 8192 tokens per sequence, fp32 and bf16 state), an
auto route that takes it where it pays off is faster overall than the chunk
kernels alone. Tuning that route and keeping it correct needs both routes
runnable on the same input.

## Goals / non-goals

Goals: an optional `launch_mode` argument on both ops that lets a caller (a
test, a benchmark, a debugging session) force the route; the default keeps
the automatic choice. `chunk_gated_delta_rule_with_conv` gains the conv
kernel + single launch and conv kernel + recurrent routes under `"auto"`,
and the conv kernel + single launch under `"single"`.

Non-goals: new GDN kernels; changing the results of `chunk_gated_delta_rule`'s
auto route; a public tuning interface for the route thresholds.

## API and semantics

Both ops gain `launch_mode: str = "auto"` as the last argument
(`deepklox/gdn_interface.py`, `_C` op declarations in
`csrc/gdn/gdn_interface.h`).

`chunk_gated_delta_rule`:

| Value | Behavior |
|---|---|
| `"auto"` (default) | Unchanged: recurrent kernel for prefills of a few tokens, single launch on its covered shapes, two chunk launches otherwise. |
| `"single"` | Always the single-launch kernel. Raises where it does not cover the problem (`head_size == value_size == 128`, `num_v_heads / num_k_heads` in {2, 3, 4, 8}, bf16 q/k/v, T below 2^24, `initial_state` and `output_state` with the same `stride(0)`). |
| `"two"` | Always exactly the two chunk launches (no context-parallel split of a long sequence). An `initial_state` of another `stride(0)` is first copied into `output_state`. |

`chunk_gated_delta_rule_with_conv`:

| Value | Behavior |
|---|---|
| `"auto"` (default) | New, with `conv_placement="chunk_kernels"` and `round_v=True`: the conv kernel, then the recurrent kernel or the single launch, on the shapes where that is faster; the two chunk kernels with the conv inside them elsewhere, as today. With `"separate_kernel"` or `round_v=False`: unchanged. |
| `"single"` | New. Accepts only `conv_placement="chunk_kernels"` with `round_v=True`. The conv runs as its own kernel, then the single launch; raises where the single launch does not cover the problem (same conditions as above). |
| `"two"` | Accepts only `conv_placement="chunk_kernels"`. The conv runs inside the two chunk kernels; raises where they would hand it to its own kernel. |

`conv_placement` names where the conv runs on the chunk route; under
`"single"` the conv always runs as its own kernel. `"separate_kernel"` is
rejected for a forced mode because it already fixes the route.

Any other `launch_mode` value raises `ValueError` before any side effect. An
empty batch launches no GDN or conv kernel in any mode. Outputs are
allocated per call as before. The single-launch kernel takes a per-sequence
`has_initial_state`, which the with-conv route passes through.

## Preconditions and boundaries

A forced mode never silently falls back: it raises with the reason when its
route cannot run the problem, before any side effect, so the with-conv op
leaves `conv_states` and `output_state` unchanged when it rejects a call. The host sequence offsets, when given
(`cu_seqlens_cpu` on `chunk_gated_delta_rule`, `query_start_loc_cpu` on
`chunk_gated_delta_rule_with_conv`), are read as int64 and range-checked on
the host before use: they must start at 0, be non-decreasing and end at the
token count, so offsets past 2^31 cannot overflow the check. The caller
must pass host offsets equal to the device offsets element for element: the
host copy sets the route and launch bounds while the kernels read the device
copy, and comparing them would need a device-to-host sync, so equality is a
documented precondition, not a check. With one sequence the host copy's
values are ignored: the sequence spans the token count. Without them a
batch of several sequences is routed from shapes only, and with-conv
`"auto"` keeps it on the chunk kernels; one sequence spans the token count
either way.

## Design

- Route and conv placement are chosen on the host from shapes, dtypes,
  `launch_mode` and the optional host offsets; no host-device sync (OP-1) and
  the choice is capture-safe (OP-2). Tests cover graph replay of the auto
  route.
- Xe3P only, one code path; the only device check is the existing reject-only
  `is_xe3p_arch()` at op entry.
- No new state across calls. Synchronization is new only in the fused route
  (below). The with-conv conv-then-
  prefill route allocates a per-call torch workspace for q, k, v and the
  gates: the conv kernel writes it and the recurrent or single-launch kernel
  reads it, in order on the current queue.
- Accumulation and state dtypes are unchanged; `launch_mode` never changes a
  dtype.

## Fused route (amendment)

Under `"auto"`, short sequences at V/K ratio 2 (4, 8 or 16 k-heads, bf16
`conv_states`, longest sequence known) run the conv inside the single launch,
so the conv-then-single-launch pair costs one launch. The cells it covers are
the `kFusedConvCells` table in `gdn_prefill_single_launch_conv_xe3.cpp`.

- **Ring.** 16 producer sub-groups convolve q and k into a ring of four
  chunk slots per work-group (torch `at::empty`, alive for the launch).
  Consumers convolve their own v through a private SLM tile.
- **Ordering.** A producer fences (release, work-group), then bumps the
  slot's SLM count; a consumer waits for the count, then acquires. A slot is
  refilled only after every chain's done flag for the chunk four back.
- **Validation.** The fused route is bit-exact against conv-then-single-launch
  (output, state, conv states; with and without `initial_state`), tested in
  `tests/gdn/test_gdn_prefill_conv.py`.
- **Cost.** About 4 MB more library size; one more kernel family for the GDN
  owners to keep passing.

## Alternatives

- **Environment variable.** It is process-wide, so one process cannot run
  two routes on the same input side by side, and a captured XPU graph keeps
  whatever value was set at capture.
- **One op per route.** Three entry points per op, each repeating the
  argument checks and conv handling, for one string of difference.
- **No override (auto only).** Tests could cover each route only on the
  shapes auto sends there, and moving a threshold would silently move a
  shape out of a route's coverage.
- **Route table in sycl-tla.** The routes are DeepKLOX op dispatch (conv
  placement, host offsets, the recurrent kernel); sycl-tla has none of them.

## Costs

One new single-launch kernel (the fused route, below); two causal-conv
instantiations (bf16 and fp32 conv state) that also copy the gates for the
with-conv route. One extra
string argument on two ops. Each
forced route needs its own CI-scope tests in `tests/gdn/`; the GDN code
owners keep them passing when a route or threshold changes.

## Validation plan

- Each route (auto and forced) against the host reference in
  `tests/gdn/test_gdn_prefill_conv.py` (host conv plus the fp32 token-by-token
  recurrence, no DeepKLOX kernel): output, final state and conv states, at CI
  scope. Route against route (`causal_conv1d_fn` followed by the chunk op) is
  a supplementary check only.
- Rejected inputs: unknown value, forced mode outside its coverage,
  forced mode with `conv_placement="separate_kernel"`; each also checks that
  `conv_states` and `output_state` are unchanged.
- XPUGraph capture/replay of the auto route against eager.
- Performance: the with-conv A/B against main on one card (median device
  time, E2E beside it), reported in the implementing PR.

## Rollout

One implementing PR that lands after this RFC is accepted.

## Open questions

- Should `"single"` and `"two"` stay public, or be documented as test and
  benchmark controls only? Proposed: public, documented as test and
  benchmark controls. The GDN code owners decide when they accept this RFC,
  before the implementing PR merges.
