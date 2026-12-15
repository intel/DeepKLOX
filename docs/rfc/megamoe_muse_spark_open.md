# RFC: MegaMOE for Muse Spark Open (per-pair expert output)

## 1. Status

Draft implementation, rebased onto main (`4aa5687b`). Maintainer acceptance is
pending. Code owners: the `/csrc/`, `/deepklox/` and `/docs/` entries in
`CODEOWNERS`. <!-- AUTHOR: name the owner and confirm the public API. -->

## 2. Problem

Muse Spark Open applies a weight-first RMSNorm to each expert output before
combining top-k contributions. MegaMOE's combined token output cannot supply
those rows. Its prepacked MXFP4 weights and activation quantization also differ
from the Muse XPU path.

Sources: SGLang `a0f2a227`, `srt/xpu_muse_spark/mxfp4_w4a4_moe.py`,
`mxfp4_moe.py` and `fused_ops.py`; sgl-kernel-xpu `64550bd8`. Checkpoint
`Muse-Spark-Open-816B-A42B-MXFP4` has expert hidden 4096, intermediate 4096,
256 experts, top-8, no shared expert. Local intermediate depends on expert TP;
the per-forward token count is runtime-variable. The surrounding model hidden
size is 8192; the projections to/from expert hidden stay outside this op.

<!-- AUTHOR: attach production decode frequency and the fraction of step time
spent in the expert block for the target serving configuration. -->

## 3. Goals / non-goals

Produce unweighted, unnormalized BF16 rows in original `(token, top-k slot)`
order. Read checkpoint MXFP4 weights directly and use SGLang's OCP W4A4 math.
Reuse MegaMOE's persistent scheduling and the caller's existing finalizer.

Routing, pre/post projections, RMSNorm, weighted sum, communication, and prefill
remain outside this op. There is no model-specific architecture dispatch.

## 4. API and semantics

```python
workspace = deepklox.megamoe_workspace(device, hidden, pair_topk=topk)
pairs = torch.empty(M, topk, hidden, dtype=torch.bfloat16, device=device)
deepklox.megamoe_decode(
    x, w13, s13, w2, s2, workspace,
    topk_ids=ids, topk_weights=weights, pair_out=pairs,
)
```

`pair_out` is returned as supplied. It must be contiguous BF16 `[M, topk, H]`.
For local expert `e = ids[t, k]`, row `[t, k]` is
`down_e(quant(swiglu(gate_up_e(quant(x_t)))))`. Negative ids write zero.
Mixture weights and `routed_scaling_factor` are ignored in this mode.

Inputs: BF16 `x [M, H]`; uint8 checkpoint weights `w13 [E, 2I, H/2]`
(gate rows followed by up rows), `w2 [E, H, I/2]`; e8m0 scales
`[E, 2I, H/32]` / `[E, H, I/32]` as uint8 or float8_e8m0fnu, with arbitrary
strides. Weights and x are contiguous. There is no prepack or second weight
image. Caller ids are contiguous int32 `[M, topk]`; weights are contiguous
FP32 of the same shape. As in the existing given-ids API, nonnegative ids
must be distinct per token and below E.

Reject metadata/dtype mismatches, insufficient workspace, or combination with
`out`, logits, an in-kernel router, a shared expert, `x_scale`, or
`swiglu_limit`. The native binding keeps its signature: a rank-3 `out`
selects this mode; the Python interface requires the explicit `pair_out` keyword.
Existing rank-2 output calls retain their semantics.

The caller feeds `pairs.flatten(0, 1)` to its existing finalizer using an
identity expanded-to-permuted index (negative ids mapped to -1). With expert
TP, all-reduce the BF16 partial rows **before** post-expert normalization.
With EP, combine local rows before all-reducing the token output.

## 5. Preconditions and boundaries

- Xe3P only, checked on the operand's device before allocation/launch.
- M 1..16, topk 1..16, E 1..1024; empty batches are rejected.
- H and I are positive multiples of 64, each at most 2^20. Packed K extents
  equal H and I exactly. The bounds keep inner counters and block-2D surface
  dimensions representable; expert bases and scale strides stay int64.
- Weight bases are 64-byte aligned, x is 16-byte aligned, and activation
  workspace is 4-byte aligned; offset views that violate these are rejected.
- Finite inputs and weights/scales in the declared formats.
- BF16 is the supported activation/output dtype for this W4A4 mode; FP16
  is outside its scope, matching the Muse checkpoint's XPU expert chain.

## 6. Design

`PairRows` is a compile-time policy on the common kernel. The existing expert
mask groups still batch up to eight tokens. Their otherwise-unused mixture
weight stores the exact top-k slot, so down partials address distinct FP32
workspace rows. The original token completion counter completes all its pair
rows together; there are no new per-pair counters.

The CuTe public transposed block-2D copy reads plain e2m1 weights into the DPAS
B image. OCP activation scale is `2^(floor(log2(max(amax, 1e-10)))-2)` per
32 elements. GEMM1 rounds gate/up to BF16; SiLU and multiplication execute in
FP32 and round once to BF16 before activation quantization. GEMM2 and slice
sums accumulate in FP32, followed by one BF16 conversion per output element.
The existing modes keep their quantization and SiLU rounding policy.

All workspace uses torch allocation. Kernel choice depends only on host-known
shapes and output rank, runs on the current XPU stream, and keeps no device
state across calls. SYCL-TLA source and the submodule pin are unchanged.

Synchronization and reuse:
1. Routed tasks produce atomic FP32 down partials into per-slot rows.
2. The release fence and acq_rel token completion counter order these writes.
3. The last producer acquires, writes the BF16 rows and clears their FP32
   accumulators; token flags and expert masks use the existing reset protocol.
4. The next op consumes rows on the same stream, after the kernel completes.
5. Workspace may then be reused for another token count or graph replay;
   concurrent calls must have separate workspaces.

## 7. Alternatives

The implementation extends the existing op with a compile-time combine policy.
A new model-specific kernel would duplicate scheduling. In-kernel normalization
would prevent expert-TP all-reduce from preceding the norm. Repacking all
weights would require changing the prefill reader or retaining a second image.
The copy primitive already exists in sycl-tla's public API.

<!-- AUTHOR: confirm these trade-offs and the choice of an optional keyword
rather than a separate public op; compare improving grouped-GEMM decode. -->

## 8. Costs

Ten new compiled instances: token capacities 8/16, 64-column one/two-unit
tasks, 128-column one-unit tasks, fixed-H=4096 128-column tasks, and
fixed-H=4096 256-column tasks with serialized Down loads. Intermediate
dimensions divisible by 128 use at least 128 columns; other supported
dimensions use 64 columns. The 256-column path requires E=256, topk=8,
I divisible by 256, and `topk * (I / 256)` tasks filling complete worker
waves. Other cases retain the smaller slices. FP32 pair workspace reserves
`16 * topk * H` elements, plus existing scratch. No new environment flags
or submodule changes.

<!-- AUTHOR: assess maintenance cost and record incremental build time and
binary-size impact from comparable builds. -->

## 9. Validation plan

`tests/test_megamoe_muse_spark.py` uses the independent torch equations in
`benchmarks/megamoe_muse_reference.py`. Cases cover OCP quantization, per-pair
rows, post-expert combine semantics, M 1..16, hot/random routing, negative
ids and empty local tokens, I/H tails aligned to 64, strided scales, expert TP
1/2/4/8, graph replay, workspace reuse, rejected arguments, and weight offsets
past 2^31 bytes. The existing `tests/test_megamoe.py` checks untargeted modes
and kernel resource constraints.

`benchmarks/benchmark_megamoe_muse_spark.py` measures pair output with the shared
device timer; `--backend megamoe` includes SGLang's production finalize, and
`--backend sglang` measures the original production expert wrapper with that
same finalizer. Local I is configurable through `--expert-tp`; routing and M
remain variable. These measurements exclude projections, routing and
collectives and cannot establish model-level speedup. Regression entry
`moe.megamoe_muse` covers smoke/full matrices; compare all `moe` smoke entries
against clean main on the same device for existing modes. Compare the Muse
pair path against its implementation before optimization with matching inputs.

## 10. Rollout

The worktree contains the policy, Python API, independent reference, unit tests
and benchmark entries together. SGLang can adopt the explicit pair output for
eligible decode calls while keeping its existing finalizer and prefill path.
No existing API is deprecated. Keep this RFC draft until maintainer acceptance.

## 11. Open questions

<!-- AUTHOR: confirm ownership, API acceptance, target expert TP/EP deployment,
and the production workload used to judge performance before submitting a PR. -->
