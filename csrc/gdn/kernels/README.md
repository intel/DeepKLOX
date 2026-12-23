# GDN kernel internals

Developer notes for the Xe3p chunked prefill kernels in this directory: the stage
decomposition, the numerics, the work mapping and the helper naming. For the Python
API, the fusions, performance and limitations, see [docs/gdn.md](../../../docs/gdn.md).

## The four-stage pipeline

Each call to
[`deepklox::gdn::chunk_gated_delta_rule_launch<T, StateT>`](gdn_attention/xe35_chunk_gated_delta_rule.hpp)
submits two device kernels on one in-order SYCL queue — no host wait between
stages. Stage 2 has no launch of its own: each group inverts the `L` matrices it
just built, at the end of stage 1.

**How the four stages map onto two launches.** `detail::kernel_launcher` in
[`xe35_chunk_gated_delta_rule_kernels.hpp`](gdn_attention/xe35_chunk_gated_delta_rule_kernels.hpp)
submits launch 1 (stages 1–2) and launch 2 (stages 3–4); both kernels live in
that same header. Stage 3 has no launch of its own because the
reassociation of `U - W.S^T` lets stage 4 consume `W` and `U` where it produces
them, so they live and die in SLM inside one chunk. The stage table below is the
math; the launch boundary is noted per row.

| # | Stage | What it computes |
|---|---|---|
| 1 | `chunk_compute_A_o2` | **(a) Cumulative gate (fused, was `chunk_prepare`):** compute `a[t] = cumsum(softplus(a + dt_bias) * -exp(A_log))` into `g_cumsum_workspace` (the `a` of the later stages) — hoisted ahead of the norm, the `kv_ratio` v-heads of this k-head striped one-per-sub-group so each whole-chunk scan stays inside one sub-group. **(b) Row norms:** reduce each Q and K row of the chunk to the factors `r_k = 1/‖K‖` and `r_q = scale/‖Q‖` (`scale` defaults to `1/sqrt(D)`) and publish them to `qk_norm_workspace`; Q and K are never written. **(c) Fused dual GEMM** on the raw rows, sharing the `K` operand: build the lower-triangular transition matrix `L[m,n] = (K_m·K_n) * r_k[m] * r_k[n] * exp(a[m] - a[n]) * b[m]` into `A_workspace`, **and** the intra-chunk score `O2[m,n] = Q_m·K_n` (causal: `m<n` zeroed, no row factors) into `o2_workspace`; launch 2 applies `r_q` to the output rows and folds `r_k` into `U` and the state update. `O2` carries no per-v_head decay factor — `exp(a[m] - a[n])` is separable and launch 2 reapplies it around this shared base, which is why `o2` is stored once per **k_head**. |
| 2 | `invert_chunk_matrix` (fused into stage 1's launch) | Invert `L` in place, one 64×64 chunk matrix per sub-group: a 2×2 grid of 32×32 quadrants over a 4×4 grid of 16×16 blocks. Diagonal blocks are inverted in registers, the diagonal quadrants' off-diagonal blocks by 16×16×16 DPAS, and the whole bottom-left quadrant by two 32×32×32 DPAS GEMMs. See [§ Stage 2: the block inversion](#stage-2-the-block-inversion). |
| 3 | `U` / `W` solves (no launch: fused into launch 2) | `U = L^-1 * V * diag(b)` and `W = L^-1 * K * diag(exp(a) * b)`. The reassociation folds these into stage 4, so `W` and `U` are consumed where they are produced, staged in SLM and never written to gmem. |
| 4 | `chunk_fwd_o_kernel` (launch 2) | `O = Q * S^T * exp(g) + O2 * U` (reads the precomputed `O2`); update SSM state `S_out = exp(g_last) * S_prev + U^T * K_scaled`. |

**Workspaces.** The caller supplies the intermediates that cross the launch
boundary: `A_workspace`, `o2_workspace`, `qk_norm_workspace` and `g_cumsum_workspace` always, and
`seq_info_workspace` (launch 2's per-sequence table, written by launch 1) whenever `query_start_loc` or
`query_start_loc_i64` is set or `total_seqlen != total_virtual_seqlen`.
`beta_workspace` is optional, but `packed_inputs` requires it; see the
`GDNArguments` comments. Element counts come from
[`deepklox::gdn::get_workspace_sizes()`](gdn_attention/xe35_chunk_gated_delta_rule.hpp).
`seq_info_workspace` holds `detail::kSeqInfoArrays + 1` int32 arrays of
`batch_size + 1`: the per-sequence table (the first `detail::kSeqInfoArrays`)
and launch 2's visiting order (array `detail::kSeqOrderArray`); the constants
and the array layout are in
[`xe35_chunk_gated_delta_rule_kernels.hpp`](gdn_attention/xe35_chunk_gated_delta_rule_kernels.hpp).
Launch 1 writes the table for launch 2 whenever the workspace is set; the
visiting order is written by launch 1 and read by launch 2 only when the
longest-first order is used (`kLongestFirst`, or `kAuto` with
2 ≤ `batch_size` ≤ `detail::kSeqOrderAutoMaxBatch`). All workspaces except
`seq_info_workspace` and `cp_state_workspace` are sized by
`total_virtual_seqlen` (the chunk-padded extent), **not** `total_seqlen` (real
tokens), because that is the stride the kernels use when indexing them.
`cp_state_workspace` holds one fp32 state slice per (batch, segment, v_head);
see
[§ The `cp_state` workspace](#the-cp_state-workspace).

### The `U - W.S^T` reassociation

Stage 3 dissolves into stage 4 because the correction it computes can be
regrouped so neither `W` nor `U` is ever needed on its own:

```
  U - W . S^T  =  Ainv (V b) - Ainv (K b e^a) S^T
               =  Ainv diag(b) (V - e^a . K S^T)
```

So per chunk, one work-group owning `(batch, v_head, dv tile)` runs

```
  KS, QS = shareB(K, Q, S)            two GEMMs, one S load
  delta  = V - exp(a) . KS            -> SLM, bf16
  U      = Ainv . diag(b) . delta^T   -> SLM, bf16
  O      = exp(a) . QS + O2 . U^T     -> gmem
  S      = exp(g_last) . S + U^T . diag(exp(g_last - a)) . K
```

with `S` the only intermediate that touches memory at all.

Three shape choices are deliberate:

- **Tiles stay token-major.** Xe gets both SLM views of a buffer for free, where
  a transpose would otherwise be forced.
- **The work-group is sequential, not warp-specialized.** Xe has no
  sub-work-group barrier scope (so a producer/consumer split inside a work-group
  cannot synchronize without stalling every sub-group).
- **`Ainv` and `O2` arrive from launch 1, computed once per k-head**, rather than
  recomputed per v-head. The bill around the DPAS is the row L2 norm and the
  inverse, and on Xe neither is close to free.

**The reassociation is exact in real arithmetic but not in bf16.** Materializing
`U` and `W . S^T` separately rounds each to bf16 before subtracting; this form
subtracts in fp32 and rounds once. So the unit gate against the host oracle is a
tolerance, not an exact compare.

### The decay mask

`o2` is stored once per **k-head**, not once per v-head. The only
v-head-dependent part of launch 2's output term is the decay mask:

```
  o2_v[m,n] = o2_base[m,n] * exp(a_v[m] - a_v[n])    for m >= n, else 0
```

`a` is the chunk-local cumsum of the log-gates: non-increasing, `a[t] <= 0`.
Write `g_last = a[63]` and `D = a[0] - g_last` for the chunk's decay. Launch 2
handles a chunk one of two ways, chosen per chunk and v-head
([`kernels.hpp`](gdn_attention/xe35_chunk_gated_delta_rule_kernels.hpp),
`kFactoredDecayMax`, `chunk_is_exact`):

- **Factored, `D <= 128`.** `exp(a[m]-a[n]) = f[m] * g_multi[n]` with
  `g_multi[n] = exp(P - a[n])` and `f[m] = 1 / g_multi[m]`, about a pivot
  `P = max(g_last, a[0] - 64)` (`chunk_pivot`, `kPivotSpan`): `P = g_last` up to
  64 nats, slid toward `a[0]` past that so that `a[0] - P <= 64`. `g_multi` is
  folded into `U` (one scale that the O GEMM and the state GEMM share) and `f`
  into the output's row factor, so the mask costs no per-element work. The
  carried-state term `exp(a[m]) Q[m] S` is loaded on `exp(P)` and gets the rest
  from `f[m]`. Both factors lie in `[e^-64, e^64]`, so `U * g_multi` stays a
  normal, finite bf16 for any `e^-23 <= |U| <= e^24`.
- **Exact, `D > 128`.** No factoring. `U` carries `r_k` only, the O GEMM's `o2`
  operand is multiplied element by element by `exp(min(a[m]-a[n], 0))`
  (`mask_A_exact`), the carried-state rows by `exp(a[m])` (`scale_C_rows_exp`),
  and the output's row factor is `r_q` alone. The state GEMM needs `U` scaled per
  token by `exp(g_last - a[n])` while the O GEMM needs it unscaled. By default the
  packed `U` operand in registers is rescaled after the O GEMM
  (`scale_B_rows_raw`). With `GDNArguments::exact_decay_u2` the producer instead
  writes a second, pre-scaled copy to SLM that the state GEMM loads: faster on
  exact chunks, for 8 KiB more SLM per work-group on every chunk (the
  path is chosen per chunk on the device, so the tile cannot be allocated only
  when needed), which slows factored chunks slightly. The adapter sets it when
  the gates are precomputed (the steep-gate contract) and leaves it off under fused
  gating. Every factor is at most 1, so
  nothing can overflow; an entry that underflows is one the decay has
  already erased.

  With `exact_decay_u2` an exact chunk whose 16-token blocks each decay by at most
  80 nats (`chunk_blocks_pivoted`) also skips the per-element mask: one pivot per
  block (the middle of its decay) puts the column factor `exp(p_J - a[n])` into `U`,
  the row factor `exp(a[m] - p_I)` into the output scale, and one scalar
  `exp(p_J - p_(J-1))` rescales the O accumulator between 16-column blocks
  (`gemm_O_block_pivots`); blocks above the diagonal are skipped. Steeper chunks keep
  `mask_A_exact`. The flag that says which form a chunk uses is one of 16 extra floats
  per gate set, so only `exact_decay_u2` launches allocate them; the others compile
  the per-element mask alone. The two forms agree to the fp32 reference error, not
  bit for bit.

The state update is the same in both: `S' = exp(g_last) S + K^T diag(exp(g_last - a)) U`.
A factored chunk computes it as `exp(g_last - P) (exp(P) S + K^T diag(g_multi) U)`:
the carried state loads on `exp(P)`, and one scalar after the state GEMM puts the
sum back on `g_last` (skipped when `P = g_last`). An exact chunk has `P = g_last`.

The split pass (`chunk_fwd_o_state_pass_kernel`) runs the same per-chunk
arithmetic, so split runs stay bit-identical to unsplit ones.

**Why not factor every chunk.** fp32 holds a normal number over about 87 nats of
exponent, so any factoring `exp(a[m]-P) * exp(P-a[n])` about a single `P` covers
at most about 174 nats, and less once `U` needs headroom in bf16 on both sides.
The earlier form slid `P` off `g_last` by up to 85 nats to reach 170, but only
past 85 nats of decay, and it failed four ways:
- past 170 nats both factors saturated, so pairs in the chunk's leading tokens
  read a mask of 1 instead of `exp(a[m]-a[n])`;
- the carried-state term was loaded on `exp(P)`, which flushes to 0 once
  `P < -87`;
- from 155 nats, with the pivot slid by up to 85, `U` carried up to `e^85`,
  which overflows bf16 once `|U| > 41` (NaN output and state);
- below 85 nats, with `P = g_last`, `U` carried down to `e^-85`, which flushes a
  `|U|` below about 0.1 to 0 (up to 30% output error at small values).

Capping both factors at `e^64` keeps 23 nats of headroom on each side and still
factors everything up to 128 nats. That covers every chunk of the DeepKlox
prefill benchmarks (about 40 to 95 nats); only strongly decaying heads reach the
exact path.

With unit `q = k`, `v = 1`, `beta = 0.5` and a decay of `e^-18` per token
(`D = 63 · 18 = 1134` nats per chunk) the output's relative RMSE was 28. `test_prefill_negative_scale_past_decay_edge` checks
that case, both paths and both pivot cases against the oracle, with values scaled
by 60 on both the slid-pivot and the exact path and by `1e-3` and `1e-6` on the
factored one.

**Cost and precision.** The exact path adds about 64 `exp` and a widen/narrow per
`o2` value, on those chunks only, plus the `U` rescale: a widen/multiply/narrow of
all 128 packed values per lane by default, or, with `exact_decay_u2`, a 64-value
scale of the fp32 `U` per lane where it is stored. It rounds the masked `o2` to
bf16 a second time, at most bf16's unit roundoff `2^-8` (about 0.4%) relative.
By default the rescaled `U` is a second rounding too; with `exact_decay_u2` `U` is
rounded once, from fp32, into each of its two tiles, so the state update sees the
same single rounding as the factored path's `U`. `test_prefill_negative_scale_past_decay_edge` bounds
the end-to-end effect against the fp32 oracle, per v-head, for output and state.
The gate set grows from 4 to 6 arrays of 64 floats (1 KB more SLM per
work-group, double-buffered), and `exact_decay_u2` adds the second `U` tile, 8 KiB.

> **History.** Two earlier forms were wrong. First, `P` was pinned to `g_last`
> with an unbounded `f[m]`, which became `+Inf` past 88.7 nats of chunk decay:
> some output rows across the shipped benchmark legs, concentrated in the
> 3 of 64 v-heads whose `A_log`/`dt_bias` make the decay structural. Second, the
> sliding pivot bounded every factor to `e^85`, which saturated past 170 nats and
> left `U` no bf16 headroom at large or small values (above). This section once
> called that regime "degrades in accuracy but never Inf/NaN"; both halves were
> wrong. A third form pinned `P = g_last` up to 64 nats and sent every steeper
> chunk to the exact path: correct, but chunks of 64 to 85 nats, common in real
> gates, paid the exact path's cost.

### Data flow through the stages

Each stage reads the tensors produced upstream and writes the next. `q`/`k`/`a`
are read-only; the gate cumsum goes to `g_cumsum_workspace` (see the
`GDNArguments` comments). The `A`, `o2` and `qk_norm`
workspaces are scratch, written by launch 1 and read by launch 2.

```
  STAGE              READS                          WRITES
  ─────              ─────                          ──────
  1 compute_A_o2     a, A_log, dt_bias              g_cumsum           [workspace]
    (incl. fused     q, k, a, b                     qk_norm (r_k, r_q) [workspace]
     prepare gate)                                  A  (L, lower-tri)  [workspace]
        │                                           o2 (Q.K^T, causal) [workspace, per k_head]
        ▼
  2 inverse          A                              A  (L^-1)          [workspace, in place]
        │
        ▼
  3 U / W solves     A, k, v, b, g_cumsum           delta, U           [SLM, no launch]
        │            (fused into stage 4)
        ▼
  4 fwd_o            o2, A, U, q, k, g_cumsum,      core_attn_out  [total_seqlen, n_vh, hv]
                     b, qk_norm, v, ssm_state       ssm_state      (recurrent state, in place)

  Legend:  in place = mutates a caller tensor   ·   workspace = A/o2/qk_norm/g_cumsum gmem scratch
           SLM = never reaches memory
```

### The recurrent oracle

The chunkwise form above is validated against an independent reference that
derives the same math a completely different way: `verify_delta_rule` in
[`tests/gdn/reference_delta_rule.py`](../../../tests/gdn/reference_delta_rule.py)
walks tokens one at a time in fp32, with no `C x C` inverse anywhere — one
`O(seq * H_v * D_k * D_v)` sweep.

Per v-head, per token `t` in order, with `S` shaped `[head_v_dim, head_k_dim]`:

```
  alpha = exp(-exp(A_log) * softplus(a_raw[t] + dt_bias))   gated decay, <= 1
  beta  = sigmoid(b_raw[t])                                 delta-rule strength
  S    <- alpha * S
  pred  = S @ k_t                                           (kv_mem in vLLM)
  S    <- S + beta * outer(v_t - pred, k_t)
  o_t   = S @ q_t                                           (q pre-scaled)
```

GQA: v-head `vh` reads k-head `vh / (H_v / H_k)`, i.e. vLLM's
`repeat_interleave`. The Python conv1d front-end, qkvz extraction and
spec-decode scatter are all out of scope — the reference takes `q`/`k`/`v`
already extracted.

It shares neither code nor the chunk decomposition with the kernels, so a
mistake in that decomposition cannot show up on both sides and cancel out. The
pytest suites check the ops against it, with tolerances that cover the two
algorithms' different bf16/fp32 rounding order.

### Stage 2: the block inversion

`L` is unit lower triangular, so its inverse is computed by block forward
substitution rather than by a solve. One sub-group owns one 64×64 matrix and
sees it as a 4×4 grid of 16×16 blocks, grouped into a 2×2 grid of 32×32
quadrants:

```
  [ L(0,0)    0    |    0       0    ]
  [ L(1,0)  L(1,1) |    0       0    ]
  [ ---------------+---------------- ]
  [ L(2,0)  L(2,1) |  L(2,2)    0    ]
  [ L(3,0)  L(3,1) |  L(3,2)  L(3,3) ]
```

The same 2×2 closed form applies at both levels:

```
  L = [ P   0 ]        Inv = [  P^-1           0    ]
      [ C   Q ]              [ -Q^-1 C P^-1   Q^-1  ]
```

**Step 1 — diagonal blocks, in registers.** DPAS multiplies; it cannot invert,
so the recursion has to bottom out in substitution. It stops at 16×16 because
a DPAS A fragment hands lane `l` column `l` of the block indexed by row, which
is exactly what column-wise forward substitution wants — the substitution is
then pure `sycl::group_broadcast` arithmetic with no SLM and no barriers. The
fragment also arrives with its identity elements already in place: stage 1
writes `L`'s diagonal as an exact `1.0f` and its upper part as an exact `0.0f`,
both exact in bf16, so nothing needs seeding. Masking the fragment to its
strictly-lower part instead would cost a 16-way divergent branch per block,
because the mask is monotone in the lane id.

**Step 2 — the two diagonal quadrants.** Quadrant `(q,q)` spans blocks
`b0 = 2q` and `b1 = b0 + 1`, and the closed form leaves one block to compute:

```
  Inv(b1,b0) = -Inv(b1,b1) * L(b1,b0) * Inv(b0,b0)
```

Both diagonal inverses are in registers, but a DPAS **B** operand has to come
from gmem — its VNNI layout is a cross-lane shuffle away from any register
form. The product is therefore split at the one point where an operand is
already there:

```
  M          = -Inv(b1,b1) * L(b1,b0)     B is untouched input
  Inv(b1,b0) =  M * Inv(b0,b0)            B was stored just above
```

Reassociating like this is what keeps the intermediate off gmem. Taken in the
written order, the product of the last two factors would be the B operand and
would have to be stored and read straight back.

`Inv(b1,b0)` is not stored on its own. It goes into the quadrant fragment,
which already holds the two diagonal inverses stage 1 published, and the
finished quadrant is stored whole. Block `(b1,b0)` shares each of its rows'
64 B lines with `(b1,b1)`, so the quadrant store writes those lines with one
message each instead of a lone half-line store of `(b1,b0)`.

**Step 3 — the bottom-left quadrant.** The same reassociation one level up, at
32×32, with both B operands already in gmem (`C` is untouched input and `P^-1`
was stored by step 2), so the intermediate never leaves registers:

```
  U = -Q^-1 * C     B is quadrant (1,0) of the input
  R =  U * P^-1     B is quadrant (0,0) of the output
```

**Why the bottom-left quadrant is taken whole.** Against four separate 16×16
blocks, one 32×32 quadrant costs 8 more DPAS — 2 GEMMs of 16 against 10 of 2 —
and pays for it in B loads, which drop from 16 to 6: a 32×32 B tile is a single
message, and the ten-term 16×16 recurrence it replaces needed ten. The trade is
worth making because this kernel is bound by memory messages, not by DPAS. One
32×32 quadrant is also the widest 2D load message the atom can issue (32 rows ×
64 bytes; see `max_h` / `load_width` in
[`copy_traits_xe_2d.hpp`](../../../third-party/sycl-tla/include/cute/atom/copy_traits_xe_2d.hpp)),
so the two quadrants on the diagonal carry all four diagonal blocks in two
messages where one block at a time would cost four.

Stores are one 64 B line wide. A store message is capped at 8 rows and at
64 bytes per row (32 bf16, `Bits * Width <= 512`), and on Xe3p every bf16
prefill store (A, o2, the output) uses that full width through
`get_line_copy_D`, where the default selector would issue 16-wide, 32 B
messages, two per line. Each 64 B line is then written by exactly one message,
and a stage-1 A tile costs 12 store messages instead of 24: the first two
16-row sub-groups store 32 columns (the zero upper-right quadrant is clipped)
and the last two 64, i.e. 2 + 2 + 4 + 4 messages of 8 x 32 where 8 x 16 took
4 + 4 + 8 + 8.

## Work hierarchy & GPU mapping

GDN decomposes the problem along three nested axes, and the kernels map them
onto the Xe execution hierarchy. Understanding this mapping explains the launch
geometry of each stage.

```
  PROBLEM DECOMPOSITION                         Xe EXECUTION HIERARCHY
  ─────────────────────                         ──────────────────────

  batch (variable-length sequences)
   └─ v_head           (num_v_heads)            sycl::nd_range<3>
       └─ chunk        (seq padded to kChunkSize)│
           └─ token    (kChunkSize = 64)         ├─ work-group  (Xe-core)
               └─ head_dim element               │   └─ co-resident group¹ (size(mma) lanes)
                                                 │       └─ sub-group (16 lanes, 1 DPAS row)
                                                 │           └─ work-item (SIMD lane)
  Tile math per chunk: kChunkSize×kChunkSize (64x64) transition matrix,
  inverted by one sub-group as a 4×4 grid of 16×16 DPAS blocks.
```

> ¹ **Stage 1 only.** Each of its work-groups is subdivided into
> `GroupsPerWg = (MaxThreadsPerXeCore / kWgsPerXeCore) / size(mma)` co-resident
> cooperative groups — 2 at the shipping geometry — each `size(mma)` lanes and
> each owning one `(chunk, k_head)` pair per persistent iteration. Stage 2 runs inside that group, one sub-group per
> `(chunk, v_head)`; stages 3–4 map one work-group directly onto the DPAS tile
> with no intermediate group level.

**How each stage is launched.** All four stages share one in-order queue, across
two launches: stage 2 rides in stage 1's launch, and stage 3 in stage 4's. The
launch boundary therefore falls between stages 2 and 3 — everything before it
hands off through registers and SLM, and only `A`/`o2` cross it in memory.
`xe_core_count` is the device Xe-core count; `MaxThreadsPerXeCore == 512`,
`kWgsPerXeCore == 4`, `sub_group_size == 16`.

```
  Stage               grid (global, dim-1 axis)        work-group   work split
  ──────────────────  ───────────────────────────────  ───────────  ─────────────────────────
  1 chunk_compute_A_o2 xe_core_count · kWgsPerXeCore    MaxThreads-  GroupsPerWg co-resident groups of
                       (4 WGs per Xe-core)              PerXeCore /  size(mma) lanes; each group ↦ one
                                                        kWgsPerXeCore (chunk,k_head) pair per persistent
                                                        (= 128)      iteration; fused cumsum gate +
                                                                      per-k_head L2-norm + L + O2 dual
                                                                      GEMM
  2 invert_chunk_matrix (no launch: runs at the end of stage 1, on the group's own
                          A tiles)                                    1 sub-group ↦ (chunk,v_head);
                                                                      4×4 block forward-substitution
  3 U / W solves    (no launch: fused into stage 4, staged in SLM)   W and U from the Ainv this
                                                                      work-group just loaded
  4 chunk_fwd_o_kernel
                    grid = (batch, num_v_heads,       MMA wg_size  1 work-group ↦ (batch,v_head,dv);
                             head_v_dim / kChunkSize)                 sequential scan over chunks
```

Stage 1 — which now carries stage 2 — launches a *persistent* grid (sized
to fill the device) and uses an internal grid-stride loop to stride over all its
work units, so a short grid still covers every unit of work. It is indexed by
work-group rather than by head: instead of a 2D per-k_head grid it launches
`kWgsPerXeCore` **independent work-groups per Xe-core**
(`global(1, xe_core_count · kWgsPerXeCore, 1)`), each of
`MaxThreadsPerXeCore / kWgsPerXeCore` = 128 lanes, and fills each with
`GroupsPerWg = 128 / size(mma)` **co-resident cooperative groups** of
`size(mma)` lanes each (the WG size is the group-aligned
`GroupsPerWg · size(mma)`, so there are never remainder lanes whose `group_id`
would index past the SLM — enforced by a `static_assert` on divisibility).
Four work-groups rather than one is deliberate: a single work-group would
phase-lock all of a core's cooperative groups on the same barrier, whereas four
independent ones drift and fill each other's stalls.
Every group independently pulls one `(chunk, k_head)` pair per persistent
iteration from a single flat work-list of every such pair
(`w % num_k_heads → k_head`, `w / num_k_heads → chunk`); a `has_work` guard
lets trailing groups with no pair left idle through the shared barriers while
their busy siblings finish. Any group can pull any pair, so none idles behind
its own head's exhausted chunk list; and because consecutive `w` share a chunk
across heads, co-resident groups reuse that chunk's K/Q rows in L1. Each group
owns its own `launch1_slm_rows(kv_ratio / vh_splits) · kChunkSize`-float SLM
slot: one `beta` row per v-head of its item, the chunk's `r_k` and `r_q` rows,
then a cumsum-gate row for as many of the item's v-heads as fit in
`kLaunch1SlmRows` (16 rows: 4 KiB per group, 8 KiB per work-group), so
co-resident groups never alias each other's gate scratch. The mask reads
those v-heads' cumsum gate from SLM and the others' back from `g_cumsum`
(at `kv_ratio` 8, 6 of the 8 from SLM; up to 7 v-heads per item, all of
them). A work-group's SLM rounds up to a power of two and takes the XeCore's
storage from L1: one row more makes a 16 KiB work-group, and launch 1 loses
more to the smaller L1 than the cumsum rows save its mask loop (at `kv_ratio`
8, both 9 KiB and 16 KiB per work-group were slower than 8 KiB, and a cumsum
row for every v-head was slower on small Hv128 problems). The shared-B GEMM
runs through the barrier-free `gemm_TTS_shareB_multi_tile` (register-private
per lane) so idle groups skip it cleanly. The fused cumsum gate runs at the
top of each chunk iteration: the `kv_ratio` v-heads of the chunk's k-head are
striped one-per-sub-group so each whole-chunk prefix-sum stays inside a single
sub-group, and the gate's fence folds into the normalization barrier (no added
barrier). Stage 4 instead launches one work-group per `(batch, v_head, dv)`
tile: its chunk loop must walk that head's chunks **in order** (the SSM-state
recurrence carries `S` across chunks), but the `head_v_dim` tiling axis (`dv`,
one 64-wide `head_v_dim` slice per tile) is independent across tiles because the
recurrence only touches `S[dv, :]`, so it is mapped to the third grid dimension
(`head_v_dim / kChunkSize` tiles) instead of an in-kernel loop.

### GEMM helper naming

Every helper in
[`xe35_chunk_gated_delta_rule_kernels.hpp`](gdn_attention/xe35_chunk_gated_delta_rule_kernels.hpp)
computes `C += op(A) * op(B)` on Xe 2D-block loads and DPAS, accumulating into
the caller's register fragment so calls chain (`C += A1*B1 + A2*B2 ...`) with no
round trip through memory. The name carries one letter per operand, in A B C
order:

| Letter | Operand lives in |
|---|---|
| `T` | a **t**ensor in gmem, loaded tile by tile |
| `Q` | a tensor in SLM |
| `S` | a **s**ub-group fragment already in registers |

So `gemm_TTS` is gmem × gmem into registers, and `gemm_TQS` takes its B operand
from SLM. The suffixes say what a variant adds:

| Suffix | Adds |
|---|---|
| `_k_multi` | pre-scales each k-slice of A by a per-lane float from SLM, folding a per-token diagonal weight into the multiply |
| `_shareB` | two GEMMs share one B operand in one k-loop, so B loads and reorders once per k-tile |
| `_multi_tile` | slices by a caller-supplied `tile_local_id` rather than the WG-local id, for work-groups hosting several independent MMA tiles |

The three groups, in file order:

- **`TTS`**, gmem × gmem → registers, for launch 1. `gemm_TTS_k_multi` carries
  the k-loop WG barrier and the prefetch pipeline; `gemm_TTS_shareB_multi_tile`
  carries neither, because a work-group whose tiles are independent must not
  synchronize them.
- **Sub-group-scoped tile load / store**, serving the block inverse, where one
  sub-group owns a whole matrix and there is no k-loop to pipeline.
- **`TQS` / `QTS`**, one operand in SLM, for launch 2 — that is how `W` and `U`
  stay out of gmem. An SLM operand spans exactly one `BLK_K`, so these helpers
  have no k-loop and no prefetch at all, and the caller owns the barrier that
  publishes it.

## The single-launch prefill

[`xe35_single_launch_prefill*.hpp`](gdn_attention/xe35_single_launch_prefill.hpp)
in `gdn_attention/` hold a second chunked prefill that runs in one launch. A work-group of 32
sub-groups takes one (sequence, K head, group of two or three V heads) unit at
a time and walks its chunks in order, with the state on chip and every
per-chunk matrix handed between its sub-groups through SLM. It covers
K = V = 128, V/K head ratios 2, 3, 4 and 8, and an fp32 or a bf16 state (a
bf16 one held in fp32 on chip, its final state rounded once, at its store).

The Xe3p adapter of `chunk_gated_delta_rule` alone decides, on every call: a
problem runs there when the kernel covers it and lies in a shape class where
the single launch was measured faster than the two launches
(`prefill_pays_off` in `xe35_single_launch_prefill.hpp`): it fills the device,
starts from an initial state, belongs to one of the measured (state dtype,
K heads, V/K ratio, gating) families, and is none of the classes carved out of
them, where the two launches tie or were not measured (sequences shorter than
the family's shortest measured mean or, where it has one, longer than its
longest, many short sequences, many short-to-medium sequences with an fp32
state, many very short sequences with a bf16 state at Hk 8 and V/K ratio 3,
calls of 131072 tokens or more at V/K ratio 8 unless they hold at most 524288
tokens, the caller passes `cu_seqlens_cpu`, no sequence is empty and the
longest sequence has at most 4096 tokens, many longer sequences with a bf16
state at V/K ratio 8, and batches of very uneven lengths: where the caller
passes `cu_seqlens_cpu` and no sequence is empty, a longest sequence more than
a third longer than the mean keeps the two launches; without `cu_seqlens_cpu`,
or with an empty sequence in the batch, the mean length alone decides).
Everything else runs the two launches above.
The tiny-prefill recurrent route keeps priority, and
`chunk_gated_delta_rule_with_conv` is not affected. With state checkpoints
the consumers also store the fp32 state after every chunk that ends a
multiple of `checkpoint_every` tokens into its sequence, in separate instances
(`Ckpt`; bf16 rows with a bf16 state in the `Bf16Rows` instance, G = 2
only, as whole lines). A checkpointed call takes the recurrent route
only when the call holds fewer tokens than the interval, and otherwise takes the
route one without checkpoints would, unless its checkpoint rows are off a
64 B line, are bf16 at V/K ratio 3, or the device does not load the
checkpoint instances: then it runs the two launches. The full rule list is at
`chunk_gated_delta_rule` in [`csrc/gdn/xe_3/gdn_prefill_xe3.h`](../xe_3/gdn_prefill_xe3.h).

# Appendix A: Chunk Algorithm Reference

This reference maps each step of the chunkwise Gated DeltaNet recurrence onto
the two Xe35 prefill launches. For every step it gives the computation, the
hardware unit, the data type and storage, and the code that implements it. It
also shows how the launches order their work and where loads overlap math.

The kernels are in
[`xe35_chunk_gated_delta_rule_kernels.hpp`](gdn_attention/xe35_chunk_gated_delta_rule_kernels.hpp).
Related documents:

- [the four-stage pipeline](#the-four-stage-pipeline): stage design and data flow.
- [Appendix B](#appendix-b-context-parallel-launch-2): the context-parallel split of launch 2.

## Contents

- [Notation](#notation)
- [Algorithm step map](#algorithm-step-map)
- [Data placement](#data-placement)
- [Actual algorithm implemented and possible deviation](#actual-algorithm-implemented-and-possible-deviation)
- [Execution flow and overlap](#execution-flow-and-overlap)
- [Code reference](#code-reference)

## Notation

| symbol | shape | meaning |
|---|---|---|
| `C` | 64 | chunk length (`kChunkSize`) |
| `Q, K` | `[C, Dk]` | per k-head, L2-normalized (Q also scaled by `1/sqrt(Dk)`) |
| `V` | `[C, Dv]` | per v-head |
| `a[t]` | `[C]` | cumulative log-decay inside the chunk (non-increasing), `g_last = a[C-1]` |
| `β[t]` | `[C]` | write strength, `sigmoid(b)` |
| `S` | `[Dk, Dv]` | recurrent state entering the chunk, carried as `S^T`, fp32 |
| `D` | scalar | the chunk's decay `a[0] − g_last`: factored path for `D ≤ 128`, exact path past it |
| `P` | scalar | a factored chunk's pivot `max(g_last, a[0] − 64)`; an exact chunk's is `g_last` |

## Algorithm step map

Steps are numbered as in the reference chunkwise algorithm; the order of rows
is the order in which the kernels run them. Legend for the **unit · dtype ·
storage** column:
- **DPAS**: `XE_DPAS_TT<8, float, bf16>` systolic MMA, with bf16 operands and an fp32 accumulator.
- **EU**: SIMD16 vector ALU work per sub-group (scalar math, reductions, masks).
- **GRF**: data held in registers. Both launches run at 512 GRF on Intel GPU D-Series (formerly Crescent Island).
- **SLM**: shared local memory of the work-group.
- **gmem**: global memory, loaded and stored with block-2D messages. Prefill stores use cache policy `WB.UC.UC`, except launch 1's A store before the inverse, `WB.WB.UC` (it is read back after the mask loop, when eight groups' A tiles can outgrow L1).

| # | reference step | implemented as | deviation | unit · dtype · storage | launch |
|---|---|---|---|---|---|
| 1 | cumulative α decay | `a[t] = cumsum(softplus(a + dt_bias) · −exp(A_log))` → `g_cumsum` | log-space cumsum, not a product | **EU**: one v-head per sub-group, whole-chunk scan inside the sub-group · **fp32** · result → **SLM** gate slot (`kv_ratio × 64` floats per group) and **gmem** `g_cumsum` (fp32) | launch 1 |
| — | *(not in the reference)* | L2-norm q, k in place, q · `1/sqrt(Dk)` | skipped if `qk_prenormalized` | **EU**: one sub-group per row, fp32 sum-of-squares + `rsqrt` · reads/writes **bf16** q/k in **gmem** (in place) | launch 1 |
| 2 | `KK = K Kᵀ` | `KK = K Kᵀ` **and** `QK = Q Kᵀ` in one GEMM sharing K | fused with step 9a | **DPAS**, WG tile 64×64×32, 4×1 sub-groups · bf16 K/Q from **gmem** (block-2D) · two **fp32** C fragments in **GRF** | launch 1 |
| 3 | keep causal lower triangle | zero `m < n` in both bases | none | **EU**: per-lane compare-and-zero on the C fragments · **fp32** · **GRF** | launch 1 |
| 4 | apply β / gate | `L[m,n] = β[m] · exp(a[m]−a[n]) · KK[m,n]` (m > n), `L[m,m] = 1` | **pairwise decay** in L, unit diagonal | **EU**: `native::exp`, multiply on a per-v-head copy of the base · **fp32** in **GRF** · gates read from **SLM** | launch 1 |
| 5 | build / solve WY | `A_inv = L⁻¹`, explicit 64×64 block inversion → `A_workspace` | **inverse once per chunk**, no per-step solve; no W | (a) 16×16 diagonal blocks: **EU**, in registers, no DPAS, fp32 · (b) off-diagonal blocks: **DPAS** 16×16×16 / 16×16×32 · (c) bottom-left quadrant: **DPAS** 32×32×32 · L stored **bf16** to **gmem** (`A_workspace`), inverted in place there (L1-resident) | launch 1 |
| 9a | `A = tril(Q Kᵀ)` | `O2 = tril(Q Kᵀ)` stored **once per k-head, undecayed** | decay mask applied later, per v-head | fp32 **GRF** → reorder → **bf16** block-2D store to **gmem** `o2_workspace` | launch 1 |
| 6 | `P = K S_in` | `KS = K · Sᵀ` (and `QS = Q · Sᵀ` for step 8) | shares the S operand with step 8 | **DPAS**, WG tile 64×64×64, 4×2 sub-groups · A = bf16 K/Q from **gmem**, issued ahead of barrier [1] (`stage_A_tile_into`) · B = **bf16 S shadow in SLM** (lane-blocked, `load_B_raw_slm`) · C = fp32 **GRF** | launch 2 |
| 7 | `Δ = solve(V − P, KK)` | `δ = β · (V − exp(a) · KS)`, then `U = A_inv · δ` | **decayed** prediction; solve = GEMM with `A_inv`; reassociated `U_wy − W·S` | δ: **EU** fp32 in **GRF** (V bf16 from gmem, gates from SLM) → **bf16 to SLM** · U: **DPAS**, A = bf16 `A_inv` from **gmem**, B = δ from **SLM** → fp32 **GRF** · `× exp(P − a)` on **EU** (`r_k` only on the exact path) → **bf16 to SLM**. SLM stores narrow fp32 → bf16 with `narrow_from_float` (`store_C_frag_slm_B` in the gemm header). Barriers [3], [4] publish δ, U | launch 2 |
| 8 | `O_hist = Q S_in` | `exp(a) · Q · Sᵀ` | **decayed** to each token | **DPAS** (shared with step 6) → fp32 **GRF** · `× exp(P)` (factored) or per-row `× exp(a[m])` (exact) on **EU** | launch 2 |
| 9b | `O_local = A Δ` | `(exp(a[m]−a[n]) ⊙ O2) · U` | **decay mask** around the shared O2 | **DPAS**: A = bf16 `O2` from **gmem**, B = U from **SLM**, accumulating into the same fp32 **GRF** O fragment · factored: decay split as `g_multi` (already in U) and a per-row `f[m]` on **EU**; exact: `exp(min(a[m]−a[n],0))` applied to the O2 operand element by element on **EU** (`mask_A_exact`) | launch 2 |
| 10 | `O = O_hist + O_local` | one accumulator, one store to `core_attn_out` | none | fp32 **GRF** → `reorder` into the copy fragment (fp32 → bf16) → **bf16** block-2D store to **gmem** | launch 2 |
| 11 | `S_out = decay · S_in + Kᵀ Δ` | `Sᵀ = exp(g_last) · Sᵀ + Kᵀ · diag(exp(g_last − a)) · U` | **per-row decay** `exp(g_last − a[t])` on Kᵀ | **DPAS**: A = bf16 Kᵀ tiles from **gmem** (staged ahead), B = U from **SLM** · state = **fp32 C fragments in GRF** (one per dk tile, never spilled) · factored chunks load the state on `exp(P)` and multiply by `exp(g_last − P)` after the GEMM when `P ≠ g_last`; exact chunks rescale the U operand per token by `exp(g_last − a)` on **EU**: in registers after the O GEMM (`scale_B_rows_raw`, the default), or, with `exact_decay_u2`, by the producer, which stores a second pre-scaled U tile that the state GEMM loads · bf16 **shadow rewritten to SLM** for the next chunk · fp32 → **gmem** `ssm_state` (or `cp_state`) once at the end | launch 2 |

## Data placement

| data | dtype | storage | lifetime |
|---|---|---|---|
| q, k (normalized), v | bf16 | gmem (q, k rewritten in place by launch 1) | whole call |
| `g_cumsum` | fp32 | gmem `[Hv, T]`; also SLM per chunk | launch 1 → launch 2 |
| `A_inv` (L⁻¹) | bf16 | gmem `A_workspace [Hv, T, 64]` | launch 1 → launch 2 |
| `O2` | bf16 | gmem `o2_workspace [Hk, T, 64]` | launch 1 → launch 2 |
| gate set (`kGateU` … `kGateState`): U and output factors, `exp(a) · r_k`, `β`, and `a`, `exp(g_last − a)` for exact chunks | fp32 | SLM, double-buffered by chunk parity (`2 × 6 × 64` floats) | one chunk |
| δ, U | bf16 | SLM, one 64×64 tile each | one chunk (never reach gmem) |
| S shadow | bf16 | SLM, `64 × Dk` per WG | one chunk (B operand of KS/QS) |
| S (state) | fp32 | GRF, C fragments per dk tile | the WG's whole walk |
| O | fp32 → bf16 | GRF → gmem `core_attn_out` | one chunk |
| `ssm_state` / `cp_state` | fp32 (`StateT`) | gmem | across calls / across CP passes |

SLM per launch-2 WG is `2·6·64·4 B` for the gates plus `(2·64·64 + 64·Dk)·2 B`
for δ, U and the S shadow: 3 KB + 32 KB at Dk = 128, plus 8 KB for the second U tile with `exact_decay_u2`.

## Actual algorithm implemented and possible deviation

The kernels compute the gated chunkwise recurrence, up to bf16 operand rounding
and native `exp` precision. They differ from a textbook chunkwise DeltaNet in
five places.

1. **Per-token decay.** A gated recurrence has no single `chunk_decay`. Token
   `t` sees the incoming state decayed by `exp(a[t])`, a token pair `(m, n)`
   is weighted by `exp(a[m] − a[n])`, and token `t`'s write to the outgoing
   state by `exp(g_last − a[t])`. Steps 4, 7, 8, 9b and 11 carry these
   factors; dropping them gives the ungated DeltaNet.
2. **Explicit inverse instead of a solve.** `L` is unit lower-triangular and
   local to the chunk. Launch 1 inverts it once per (chunk, v-head), in
   parallel across chunks, so the serial launch 2 only multiplies
   (`U = A_inv · δ`).
3. **No W matrix.** The WY form `U_wy − W·S` is evaluated as
   `A_inv · β · (V − exp(a)·K·S)`. W is never formed, and δ and U exist only
   in SLM within one chunk.
4. **`Q Kᵀ` shared per k-head.** `exp(a[m] − a[n])` is separable, so the
   undecayed `tril(Q Kᵀ)` is computed once per k-head and shared by all
   `kv_ratio` v-heads; each v-head applies its own decay mask in launch 2.
5. **Two paths for the decay mask.** A chunk whose decay `D = a[0] − g_last`
   is at most 128 nats factors the mask about a pivot
   `P = max(g_last, a[0] − 64)`: `g_multi[t] = exp(P − a[t])` is folded into U
   once and `f[m] = 1/g_multi[m]` scales the output rows, both within `e^±64`.
   A steeper chunk takes the exact path: U carries `r_k` only, the mask goes onto
   the O2 operand element by element, and the state's diagonal onto the U
   operand after the O GEMM. Every factor on the exact path is at most 1. See
   [The decay mask](#the-decay-mask).

## Execution flow and overlap

The two launches run back to back on one in-order queue, and inside launch 2
each work-group's math is one serial chain. Loads are issued ahead of their use
so they overlap that chain, and several resident work-groups per XeCore hide
each other's stalls.

### Launch sequence

```
time ──────────────────────────────────────────────────────────────────────────▶

 launch 1  ████████████  (all chunks in parallel; writes A_inv, O2, g_cumsum to gmem)
 launch 2a              ░░░░░░░░░░░░░  (CP only: state-only pass, writes cp_state)
 launch 2b                            ████████████████████████  (O, ssm_state)

 in-order queue: each launch starts only after the previous one fully finishes
```

### Launch 1 schedule

```
 persistent WG (4 per XeCore), loop over (chunk, k_head) items:
   gates/cumsum (EU) ─▶ L2-norm q,k (EU) ─▶ K·Kᵀ & Q·Kᵀ (DPAS) ─▶ mask (EU) ─▶ store O2
                                                                  ─▶ inverse L⁻¹ (EU + DPAS) ─▶ store A_inv
   items are independent: 4 WGs per XeCore drift apart and fill each other's stalls
```

Everything is parallel across chunks. Overlap comes from many independent
items in flight, not from software pipelining.

### Launch 2 chunk schedule

Within one work-group, chunk `c` → `c+1`, each math step needs the previous
one, published through SLM by a barrier:

```
 KS = K·Sᵀ ──▶ δ = β(V − e^a·KS) ──▶ U = A_inv·δ ──▶ O = …+O2·U ──▶ Sᵀ += Kᵀ·U ──▶ (next chunk)
```

Loads are issued early, so they are in flight when the math reaches them:

```
          ┌──────────── chunk c ─────────────────────────────────────────────┐┌─ chunk c+1 ─
 math     │ KS,QS ─[3]─▶ δ ─────▶ U ─[4]─▶ O epilogue ─▶ Sᵀ update ─▶ shadow ││ KS,QS ─ …
          │   ▲               ▲  ▲          ▲             ▲                  ││   ▲
 loads    │   │ K,Q,V         │  │ A_inv,O2 │             │ Kᵀ tiles         ││   │
 (gmem)   │ issued before [1] │  issued before [3]        issued in [3] window ││ already in L1
          │                   │                                              ││
 in the   │                   │                [4] window: ─────────────────────────────▶
 [4]      │                   │                  • gates for c+1 → SLM (other buffer)  │
 window   │                   │                  • L2/L1 prefetch of c+1's Q,K,V,A_inv,O2
          │                   │                  • g_last, pivot and path for c+1      │
 SLM      │ S shadow(c) ──▶ B operand     δ ──▶ B    U ──▶ B (O and Sᵀ)   Sᵀ ──▶ shadow(c+1)
          └──────────────────────────────────────────────────────────────────┘└────────────
```

### Latency hiding

| overlapped | mechanism |
|---|---|
| this chunk's **K, Q, V loads** with barrier [1]'s latency | issued before `barrier_arrive` [1] (`stage_A_tile_into`) |
| **A_inv, O2 loads** with the δ computation | issued right after the KS GEMM, consumed after barrier [3] |
| **Kᵀ tiles** with barrier [3] | staged inside the [3] arrive/wait window |
| **next chunk's gates, prefetch and path** with this chunk's O and state update | done in the [4] window (`fill_gates`, `prefetch_chunk`, `stage_chunk`); gates double-buffered by chunk parity |
| one work-group's **stalls** with another's | 4 FwdO WGs resident per XeCore at 512 GRF (`kFwdOWgsPerXeCore`) |

### Serial dependencies

- **The chain `KS → δ → U → O/S`.** It is latency-bound: barrier and
  scoreboard (SBID) waits dominate each chunk step.
- **Chunk `c+1` with chunk `c` in the same work-group.** Its first GEMM needs
  chunk `c`'s updated S.

The context-parallel split does not shorten a chain; it adds chains. Launch
2b runs `N` segments of the same (batch, head) concurrently, after the 2a
prefix pass. See [Appendix B](#appendix-b-context-parallel-launch-2).

## Code reference

Excerpts per step, abridged. The comment anchors (`Cumsum gate`, `delta = beta`,
`U = Ainv`, `O[m] = f[m]`, `S^T = exp(g_last)`) are stable search targets in the
kernel file.

### Launch 1: `chunk_compute_A_o2_kernel`, parallel over chunks

**Step 1: cumulative decay**
```cpp
/* Cumsum gate  g[t] = cumsum_{i<=t} log_gate(a[i]), one v_head per
 * sub-group; raw, log_gate is softplus(a[i]+dt_bias)*(-exp(A_log)). */
...
g_cumsum[(chunk_start_offset + tok) + vh * total_virtual_seqlen] = ...;   // also to SLM
```
`log_gate` is `GateSource`: `act_softplus(x, …) * coeff_h`.

**Steps 2 + 9a: one GEMM sharing K**
```cpp
gemm_TTS_shareB_multi_tile(local_id, K_tensor, Q_tensor, K_tensor,
                           tSrA_base, tSrO2_base, 0, 0, mma);   // K.K^T, Q.K^T
```

**Step 3: causal triangle**
```cpp
if (m_idx < n_idx) {
  tSrA_base(idx)  = 0.0f;
  tSrO2_base(idx) = 0.0f;
}
```

**Step 9a: O2 stored once per k-head**
```cpp
auto O2_ptr = o2 + static_cast<int64_t>(kv_head_id) * total_virtual_seqlen * chunk_size
                 + chunk_start_offset * chunk_size;
reorder(tSrO2_base, tCrO2_c);
copy(copy_O2_c, tCrO2_c, tCgO2_c);
```

**Step 4: β and pairwise decay, per v-head**
```cpp
float e = sycl::native::exp(sycl::fmin(g_slm_ptr[m_idx] - g_slm_ptr[n_idx], 0.0f));
tSrA_c(idx) *= e * beta_value;
if (m_idx == n_idx) tSrA_c(idx) = 1.0f;
```

**Step 5: inverse**
```cpp
invert_diag_block(sg, sg_local_id, diag);            // 16x16 diagonal blocks in registers
copy(copy_A_c, tCrA_c, tCgA_c);                      // L -> A_workspace
...
invert_chunk_matrix<T, TiledMMAInv>(A_ptr, sg_local_id);   // full 64x64 L^-1 in place
```

### Launch 2: `chunk_fwd_o_kernel`, serial over chunks

**Per-chunk gates, pivot and path**
```cpp
const bool exact = exact_next;          // chunk_is_exact(a[0], g_last), staged a chunk early
const float pivot_value = pivot_next;   // chunk_pivot(a[0], g_last): max(g_last, a[0] - 64)
const float pivot_value_exp = sycl::native::exp(pivot_value);
const bool pivot_shifted = (pivot_value != g_last_value);
const float last_over_pivot_exp = pivot_shifted ? sycl::native::exp(g_last_value - pivot_value) : 1.0f;
```
SLM gate set (`kGateU` … `kGateState`): the U factor (`g_multi[t] · r_k = exp(P − a[t]) · r_k`,
or `r_k` on the exact path), `exp(a[t]) · r_k`, `beta[t]`, the output factor
(`r_q / g_multi[t]`, or `r_q`), and for exact chunks `a[t]` and `exp(g_last − a[t])`.
The K/Q/V loads are issued before barrier [1].

**Steps 6 + 8 (QS part): `K·Sᵀ` and `Q·Sᵀ`**
```cpp
gemm_staged_raw(local_id, tArK, B_op, tSrKS, mma);    // KS
if constexpr (!StateOnly)
  gemm_staged_raw(local_id, tArQ, B_op, tSrO, mma);   // Q.S^T seeds O
```

**Step 7: δ then U**
```cpp
tSrDelta(i) -= g_exp_slm_ptr[m_idx] * tSrKS(i);       // V - exp(a).KS
tSrDelta(i) *= beta_slm_ptr[m_sg_start + sm];         // * beta
store_C_frag_slm_B<T>(tSrDelta, delta_tile, ...);     // SLM; barrier [3] publishes it

cute::gemm(mma, tCrAinv, B_op, tSrU);                 // U = A_inv . delta
tSrU(i) *= g_multi_slm_ptr[m_sg_start + sm];          // fold exp(P - a) r_k (exact: r_k)
store_C_frag_slm_B<T>(tSrU, u_tile, ...);             // SLM; barrier [4] publishes it
```

**Steps 8, 9b, 10: output**
```cpp
/* factored: O[m] = f[m] * ( exp(P) QS[m] + sum_n O2b[m,n] g_multi[n] U[n] )
 * exact:     O[m] = exp(a[m]) QS[m] + sum_n exp(a[m]-a[n]) O2b[m,n] U[n] */
if (exact) scale_C_rows_exp(tSrO, ga + m_sg_start);   // O_hist, per row
else       tSrO(i) *= pivot_value_exp;
if (exact) mask_A_exact(local_id, tCrO2, ga, mma);
cute::gemm(mma, tCrO2, B_op, tSrO);                   // + O_local
copy(copy_O_d, tCrO, tCgO);                           // -> core_attn_out
```

**Step 11: state update**
```cpp
/* S^T = exp(g_last) . S^T + K^T . diag(exp(g_last - a)) . U */
if (exact) {                                          // U x exp(g_last - a)
  if constexpr (ExactU2) load_B_raw_slm<T>(B_op, u2_tile, sg_n, lane);  // scaled by the producer
  else scale_B_rows_raw<T>(B_op, ...);                                   // scaled in registers
}
tSrS(i) *= pivot_value_exp;                           // exp(P); exact: P = g_last
gemm_staged_raw(local_id, tArA_KT, B_op, tSrS, mma);  // += K^T . U
if (pivot_shifted) tSrS(i) *= last_over_pivot_exp;    // back onto g_last
store_C_frag_slm_B<T>(tSrS, s_tiles + d * kSlmBTileBytes, ...);  // bf16 shadow for next chunk
...
if (seg == last_seg) store_state(ssm_state_ptr);      // CP pass A writes cp_state instead
```

# Appendix B: Context-Parallel Launch 2

Launch 2 of the chunkwise GDN prefill (`chunk_fwd_o_kernel`, stages 3–4) walks
each sequence's chunks serially. This document describes how that walk is
split for small batches and how each part is scheduled:

- **Context-parallel (CP) split**: each sequence is cut into `N` chunk-aligned
  segments that run concurrently, after a state-only pass that hands each
  segment its starting state.
- **Per-pass schedules**: the full pass uses the barrier-window schedule, and
  the state-only pass uses the in-order walk.

It assumes the stage decomposition, the `U - W.S^T` reassociation and the `A` /
`o2` workspaces described in [the four-stage pipeline](#the-four-stage-pipeline).
The per-step algorithm is in
[Appendix A](#appendix-a-chunk-algorithm-reference).

Code: [`xe35_chunk_gated_delta_rule_kernels.hpp`](gdn_attention/xe35_chunk_gated_delta_rule_kernels.hpp).

## Contents

- [Motivation](#motivation)
- [Pipeline overview](#pipeline-overview)
- [Launch 2 chunk step](#launch-2-chunk-step)
- [Segment split](#segment-split)
- [Data movement](#data-movement)
- [Pass schedules](#pass-schedules)
- [Segment count selection](#segment-count-selection)
- [Code map](#code-map)
- [Limitations and future work](#limitations-and-future-work)

## Motivation

Launch 2 runs one work-group (WG) per `(batch, v_head, dv tile)`. Each WG walks
**every chunk of its sequence in order**, because chunk `c` needs the state `S`
left by chunk `c - 1`. The work per WG is therefore one long serial chain
(512 chunks for S = 32768), and the grid is only `B · Hv · (Dv/64)` WGs.

At small batch that grid is far below what the GPU can hold. For example,
B = 1, Hv = 24, Dv = 128 is 48 WGs, with 4 resident per XeCore. The chain is
latency-bound, dominated by barrier and scoreboard waits rather than DRAM, so
extra WGs are nearly free until the GPU is full.
Splitting each chain into `N` shorter ones fills that idle capacity.

## Pipeline overview

```
 host: chunk_gated_delta_rule_launch -> detail::kernel_launcher   (one in-order queue)

 launch 1  launch_stage_compute_A_o2      persistent, kWgsPerXeCore WGs / XeCore
           a     -> g_cumsum (cumsum gate)
           q,k   -> L2-norm (unless qk_prenormalized)
           K.K^T -> A = L, inverted in place -> L^-1     [A_workspace]
           Q.K^T -> o2 (causal, per k_head)              [o2_workspace]
                          |
                          v
 launch 2a launch_stage_fwd_o<StateOnly=true>   only if N > 1      (pass A)
           grid (B, Hv, Dv/64)  ->  cp_state slots 0..N-1
                          |
                          v
 launch 2b launch_stage_fwd_o<StateOnly=false>                     (pass B)
           grid (B*N, Hv, Dv/64) ->  core_attn_out, ssm_state
```

With `N = 1`, launch 2a is skipped and launch 2b is the unsplit walk.
It reads and writes `ssm_state` directly, and `cp_state` is unused.

## Launch 2 chunk step

Both passes repeat the same per-chunk recurrence. For chunk `c` with tokens
`t ∈ [64c, 64c + 64)`, gate cumsum `a[t]`, `g_last = a[last]`, and incoming
state `S` (held transposed in registers as `S^T(dk, dv)`, fp32):

```
 KS    = K . S^T                         (64 x dv)
 delta = beta . (V - exp(a) . KS)        -> SLM (bf16)
 U     = Ainv . delta                    -> SLM (bf16)      Ainv from launch 1
 O     = exp(a) . Q.S^T + (mask . O2) . U                    O2 from launch 1   [full pass only]
 S^T   = exp(g_last) . S^T + K^T . diag(exp(g_last - a)) . U                    [state update]
```

Inside a WG this is ordered by four barriers:

| barrier | publishes | work around it |
|---|---|---|
| [1] | the previous chunk's S shadow (bf16, SLM) and this chunk's gates | K, Q, V loads for this chunk are issued **before** [1]'s arrive, so its latency hides them (`stage_A_tile_into`) |
| — | — | `KS` and `Q.S^T` GEMMs (`gemm_staged_raw`); Ainv / O2 loads issued ahead |
| [3] | `delta` | K^T tiles staged and relayouts done inside the arrive/wait window |
| [3b] | — | WAR fence: every lane has loaded delta, so U may overwrite it (delta and U share one SLM tile) |
| [4] | `U` | next chunk's gates and path, and its L1 prefetch when `PrefetchNext`, inside the window; then the O epilogue (`O` store), the state update `S^T += K^T . U'` and the S shadow rewrite (skipped after a WG's last chunk) |

A WG reads its chunk offset as `query_start_loc[b] / 64` instead of summing
the chunks of the earlier batches. Its first chunk is never L1-prefetched. The
next-chunk prefetch is the compile-time `PrefetchNext`, chosen by
`fwd_o_prefetch_next`: on when the pass's own grid fits in one resident wave
(`wgs <= xe_cores · kFwdOWgsPerXeCore`; a split's full pass counts
`B · N · Hv · Dv/64` WGs), and on larger grids only while the WG's chain has
at most `kFwdOPrefetchMaxChunks` (20) chunks. The chain is the average
sequence's (the offsets are device-only), cut by a split to what the pass
walks: one segment in the full pass, all but the last in the state-only pass.
On a short chain the first-chunk latency is a large part of each WG's walk, so
the prefetch pays even at many waves; on a long chain over a full grid it only
adds sends to a send-bound loop.

The state-only pass runs the same steps **without** `Q`, `O2` and the `O`
store. It still needs `KS → delta → U → S^T`, which is the critical chain, so
a state-only step is only modestly cheaper than a full step.

## Segment split

### Segment ranges

```
 current_chunks = ceil(seq_len / 64)
 seg_chunks     = max(ceil(current_chunks / N), 1)
 last_seg       = (current_chunks - 1) / seg_chunks     # trailing segments may be empty
 segment s      = chunks [s*seg_chunks, min((s+1)*seg_chunks, current_chunks))
```

`last_seg`, not `N - 1`, owns the final state. A short sequence can leave
trailing segments empty, and those WGs return immediately.

### State-only and full passes

```
 sequence chunks:  | seg 0 | seg 1 | seg 2 | seg 3 |        (N = 4)

 pass A (StateOnly, 1 WG per (b, vh, dv)), serial over segments 0..N-2:
   load S0 = ssm_state[cache_indices[b]] (if has_initial_state)
   slot[0] <- S0
   walk seg 0  -> slot[1] <- S entering seg 1
   walk seg 1  -> slot[2] <- S entering seg 2
   walk seg 2  -> slot[3] <- S entering seg 3          (seg 3 is not walked)

 pass B (full, 1 WG per (b, s, vh, dv)), all segments concurrently:
   seg s: S <- slot[s]; walk seg s writing O for its tokens
   seg last_seg only: ssm_state[cache_indices[b]] <- S
```

### Correctness invariants


- **Pass B never reads `ssm_state` when split.** Slot 0 is a copy of the
  initial state, so the last segment can overwrite `ssm_state` while segment 0
  is still starting.
- **Slot 0 is only written when there is an initial state.** Segment 0 of pass B
  checks the same `has_initial_state` flag and starts from zero otherwise. Every
  later slot always holds a state.
- **Bit-identical to unsplit.** Both passes use the unsplit walk's chunk
  arithmetic, and the slots are fp32 like the register state, so no rounding
  is introduced at segment boundaries.
  `test_prefill_context_parallel_split_matches_reference` checks a split call
  against the reference.

### Grid mapping

| pass | `global_range` dim 0 | WGs | decoding in the kernel |
|---|---|---|---|
| A (`StateOnly=true`) | `batch_size` | `B · Hv · Dv/64` | `seg = 0`, `batch = group(0)` |
| B (`StateOnly=false`) | `batch_size * N` | `N · B · Hv · Dv/64` | `seg = group(0) % N`, `batch = group(0) / N` |

## Data movement

### Full pass (and unsplit)

```
            gmem                                 SLM (per WG)                 registers (per SG)
            ----                                 ------------                 ------------------
 start   ssm_state / cp_state[s] --------------------------------------------> S^T  (fp32, dk tiles)
                                                 S shadow (bf16) <----------- S^T
 per chunk:
         q, k, v  (block-2D, staged ahead of [1]) -------------------------> tArQ, tArK, V
         A_inv, o2 (launch 1 workspaces) ----------------------------------> Ainv, O2 frags
         g_cumsum, beta -----------> gate buf (fp32, double-buffered)
                                                 S shadow --(B operand)-----> KS, Q.S^T
                                                 delta (bf16) <-------------- beta.(V - exp(a).KS)
                                                 delta ------(B operand)----> U = Ainv.delta
                                                 U (bf16, over delta) <------ U
                                                 U -----------(B operand)---> O, S^T update
         core_attn_out <---------------------------------------------------- O  (block-2D store)
                                                 S shadow <------------------ S^T (rewrite)
 end     ssm_state (last segment only) <------------------------------------- S^T
```

W and U never reach gmem. The only gmem traffic per chunk is the chunk's
q/k/v tiles, its `A_inv` / `o2` tiles, the gates and the `O` store. The state
touches gmem twice per WG: once at the start and once at the end. With state
checkpoints (`GDNArguments::checkpoint_every`), pass B runs separate
instances (`Ckpt`, head_k_dim 128 only) that also store the fp32 state after
every chunk that ends `checkpoint_every` real tokens into the sequence; bf16
rows (a bf16 state only) are stored by `ChunkFwdOBf16RowsKernel`:

```
 checkpoint chunk:  checkpoint_state[cu_starts[b] + j, vh] <------ S^T   (fp32 or bf16)
```

### State-only pass

Pass A follows the same path minus `q`, `o2` and `core_attn_out`. At every
segment boundary it adds one fp32 state store into `cp_state`:

```
 every seg_chunks chunks:  cp_state[b, s+1, vh] <------ S^T   (fp32, head_v_dim x head_k_dim)
```

### The `cp_state` workspace

```
 layout   [batch_size, max(N, 2), num_v_heads, head_v_dim, head_k_dim]   fp32
 size     GDNWorkspaceSizes::cp_state_elems
 example  B=1, N=4, Hv=24, 128x128  ->  6.3 MB, written once (pass A) and read once (pass B)
```

It is allocated only when the caller sets `GDNArguments::cp_state_workspace`.
With a null workspace the split is off, and a forced `N ≥ 2` is rejected.

## Pass schedules

Two launch-2 walks are compiled, and `launch_stage_fwd_o` picks one per pass:

| pass | kernel | schedule |
|---|---|---|
| A (`StateOnly=true`) | `chunk_fwd_o_state_pass_kernel` | in-order walk: each load at its point of use, gate fill after the O store |
| B / unsplit | `chunk_fwd_o_kernel` | barrier-window schedule: K/Q/V staged before [1], Ainv / O2 / K^T issued ahead of [3]/[4], relayouts inside arrive/wait windows, gate fill and path staging in the [4] window |

The barrier-window schedule shortens the full step but lengthens the
state-only step, most likely through a longer send-wait chain on the critical
sub-group once the Q/O path is absent. Each pass therefore runs the schedule it
is faster under. Both walks share the chunk arithmetic and the fp32 slot format,
so split output stays bit-identical to unsplit.

## Segment count selection

`fwd_o_segments()` resolves `GDNArguments::cp_segments`:

| `cp_segments` | result |
|---|---|
| `1`, no `cp_state_workspace`, or a target other than Xe3.5 | 1 (no split); off Xe3.5 the launcher rejects a forced `N` with `kErrorNotSupported` |
| `N ≥ 2` | N (forced) |
| `0` (auto) | 2 if `8 · WGs ≤ xe_cores · kFwdOWgsPerXeCore` and the average sequence has ≥ 2 · `kCpMinSegmentChunks` (256) chunks, else 1 |

The auto rule picks at most 2. The best `N` is usually the largest with
`N · WGs` at about ¾ of the resident WGs; once the split grid exceeds one
resident wave, a larger `N` gets slower. Force `N` with `cp_segments` to use
more segments.

## Code map

| what | where |
|---|---|
| kernel doc comment (CP contract), `chunk_fwd_o_kernel<…, StateOnly>` | `xe35_chunk_gated_delta_rule_kernels.hpp` |
| segment ranges, `last_seg`, early returns; `cp_slot(s)`, `store_state`, `load_from_slot` | same, inside both walks |
| `chunk_fwd_o_state_pass_kernel` (in-order walk, pass A) | same |
| `launch_stage_fwd_o` (grid, StateOnly dispatch), `fwd_o_segments`, `kernel_launcher` | same |
| `GDNArguments::cp_segments`, `cp_state_workspace`, `cp_state_elems` | `xe35_chunk_gated_delta_rule.hpp` |
| `cp_segments` validation | `xe35_chunk_gated_delta_rule_kernels.hpp` |
| staged-A GEMM helpers (`stage_A_tile_into`, `reorder_A_staged`, `gemm_staged_raw`) | `xe35_chunk_gated_delta_rule_kernels.hpp` |

## Limitations and future work

- **Auto rule:** it picks at most 2 segments. Widening it to "largest `N` with
  `N · WGs ≤ ¾` of the resident WGs" also needs `cp_state_elems`, which sizes
  the workspace for `max(cp_segments, 2)` slots, to follow the chosen `N`.
- **Duplicated walk:** the two schedules are separate functions. One template
  with a schedule parameter would remove the duplicate.
- **State-only step under the barrier-window schedule:** barrier stalls drop
  but scoreboard waits rise; the cause is not isolated.
- **Serial prefix:** the state-only pass is a serial prefix of `N − 1`
  segments. A shorter state-only step, or a scheme without the prefix pass,
  would raise the split's ceiling.
