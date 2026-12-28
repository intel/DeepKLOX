# SageAttention V3 (Intel GPU D-Series (formerly Crescent Island) / Xe3P) — Hybrid & pure-MXFP4

Two standalone prefill variants, both BF16 in / BF16 out, both Xe3P only,
both never selected by `sageattn()`, and both coexisting
in the single `_C*.so` (an ODR-coexistence smoke test by construction):

| | `sageattn_v3_hybrid` | `sageattn_v3` (pure) |
| --- | --- | --- |
| Q/K | MXFP4 E2M1 + UE8M0 | MXFP4 E2M1 + UE8M0 |
| P / V | MXFP8 E4M3 + UE8M0 | MXFP4 E2M1 (V prepacked) + UE8M0 |
| softmax denominator | FP32 / E4M3-sum | XMX sum of dequantized E2M1 P |
| `head_dim` | 128, 256 | 128 |

## Build

```shell
# both V3 variants are ON BY DEFAULT on Intel GPU D-Series builds
DEEPKLOX_ENABLED_KERNELS=sageattn pip install --no-build-isolation -e .
# opt out of either: DEEPKLOX_SAGEATTN_V3=0 / DEEPKLOX_SAGEATTN_V3_HYBRID=0
```

Without the variant flag the
entry points are simply not registered (the Python layer raises a clear error).
Header edits do not retrigger the kernel TU in incremental builds: after
editing v3_pure or v3_hybrid headers, `touch
csrc/sageattn/v3_pure/sageattn_v3_pure_fwd.cpp` (resp. the v3_hybrid bridge)
before rebuilding.

## API contract (shared)

```python
out = sageattn_v3_hybrid(q, k, v, tensor_layout="HND", return_lse=False, hmt=False)
out = sageattn_v3(q, k, v, tensor_layout="HND", return_lse=False, hmt=False)
```

- Pure only: BF16 scores are opt-in per call via the `bf16_scores` argument.
  `bf16_scores=True` accumulates BF16 scores and runs the SIMD32
  BF16 probability producer on them; `False` keeps FP32 scores.
  Both kernels are compiled; pass the same value to
  `sageattn_v3`, `sageattn_v3_quantize` and `sageattn_v3_prequant_accumulate`
  alike - it must not change between a quantize call and the accumulate calls
  consuming its operands, because the prepacked V key order depends on it.
  `bf16_scores=True` is dense-only: the block-sparse mainloop has no
  BF16-score instantiation while the V pack order still reacts to the flag, so
  combining it with `sparsity` raises rather than returning permuted output.

  The argument defaults to `None`, meaning "not passed": the call then reads
  the deprecated `DEEPKLOX_SAGE_V3_BF16_SCORES` variable (`"1"` enables,
  anything else disables, unset disables) and emits a `DeprecationWarning`,
  once per process. That keeps deployments written against the
  pre-parameter interface on the kernel they were already running. An explicit
  `True`/`False` always wins over the variable and warns nothing, so passing it
  is the migration path. Because the variable is process-wide, leaving it unset
  on both a quantize call and the accumulate calls that consume its operands
  keeps their V key order in agreement automatically.

  With BF16 scores and a dense KV length of at least 512, long-KV kernels run:
  K and V are prepared in the byte order of the MMA registers and read with
  16-row block loads, and the K loop starts with a pass whose running max is
  fixed at the first panel's, in calls with and without `return_lse`. A 16-row
  sub-group restarts with the general steps when a row's largest score
  exceeds 64 log2 units, rises more than 96 above that max, or a numerator
  overflows (it then costs the pass on top of the general steps), and skips
  the pass when its first panel is already outside ±64.
  On Intel GPU D-Series, from 1024 keys, the pass runs two KV panels per
  loop trip: one row max block, the scalar chains and the eight-wide exp
  chains of both panels, then both panels' PV per output atom. The values
  are those of the one-panel steps (bit-equal output);
  `DEEPKLOX_SAGE_V3_PAIR=1` / `=0`, read on every call, forces the two-panel
  trips on / off on any device.

  With BF16 scores and a K / V length of at least 1024 the fused `sageattn_v3`
  call runs a transposed-QK kernel instead (`sage_v3_tqk_*.hpp`; the fused call
  needs `hmt=False`, no head map and 16-byte aligned operand rows): S^T = K Q^T
  with one query row per lane, a lazily rescaled running max with a BF16
  centre, and O^T = V^T P^T. Its operands are stored in its own panel order:
  K and V^T in 64-key panels of 4 KB (the register image of the MMA operand, in
  VNNI order, one block load per panel), the K and V group scales in the
  matching per-panel order; Q and its scales keep the plain layout. The public
  split API uses the same format: `sageattn_v3_quantize`, the attend entry
  and `sageattn_v3_prequant_accumulate` (and so ring attention) run this
  kernel for every call whose `bf16_scores` is true and whose K / V length (the
  shard's, `kv_seq_len` on the accumulate side) is at least 1024, with or
  without `hmt` (rotated K is repacked into the panels). Every other call
  keeps the formats above. The six buffers have the same sizes in all formats,
  so nothing in them tells the formats apart: producer and consumer must be the
  same deepklox build, and quantize and accumulate must see the same
  `bf16_scores` and K / V length (as they already must for the long-KV format).
  `sageattn_quantize` / `sageattn_attention` with `fmt="mxfp4"` use FP32 scores
  and keep their format.
  Output and LSE semantics are those of the other kernels.

  Folded passes (fused call only, K / V longer than 16384 keys, the range
  where the kernel uses 256-row Q tiles): the Q quantizer multiplies Q by the
  score scale (sign and mantissa; the power of two goes into the Q scales) and
  the QK accumulator starts at a per-row window base, so the BDPAS output is
  already the producer's operand u = da - CA s and P comes from one integer
  mad per GRF. The window is W = 32 log2 units wide, placed above the running
  max and moved only between two-panel trips. Pass 1 runs this loop and hands
  a sub-group (16 query rows) to pass 2 instead of storing it when a panel's
  row minimum of u left the window, when the row's softmax mass sits on fewer
  than 32 keys, or when its sum is not finite. A wrap guard then adds every
  sub-group whose Cauchy-Schwarz bound on |s| (squared row-norm bounds taken
  from the E2M1 codes in the quantizer) reaches 240 log2 units. A pre-pass
  before pass 1 samples 64 query rows x 256 keys per head and sends whole
  heads with a wide score distribution to pass 2 directly (pass 1 skips them;
  a speed decision only). It also scores the sampled rows exactly against the
  few 16-key blocks whose K norm bound is far above the head's mean
  (attention-sink-like keys that even sampling misses) and sends the head to
  pass 2 when at least half the rows would hold their softmax mass on a few
  keys. Pass 2 quantizes the listed rows of Q without the fold and recomputes
  them with the unfolded kernel, one sub-group per listed entry, overwriting
  what pass 1 wrote for them. Every row is therefore computed either by the
  folded loop inside its window or by the unfolded kernel, so the supported
  score range below is unchanged; the output is deterministic (it does not
  depend on the order in which the passes list sub-groups) and NHD / HND agree
  bitwise; the rows pass 1 keeps differ in rounding from the split API, which
  never folds. Extra per-call workspace (torch allocations, released after the
  call): the list (H x ceil(Sq / 256) x 16 ints), a second Q buffer and its
  scales for the listed rows, and the row-norm bounds (one float per 16 rows
  of Q and of K).

  Supported score range: rows whose largest scaled score
  M (the logit times 1/sqrt(128) in log2 units; the row LSE is M plus at most
  log2 of the key count) is below about 4000 give finite output and LSE as
  accurate against an FP32 reference as the other kernels'. Rows with M of
  about 6000 and more can come out NaN: when the running max jumps far above
  the BF16 centre inside a trip, the producer's BF16 operand DA' is too coarse
  and the P of the row's largest key underflows (row sum 0). The other
  kernels return finite but equally wrong values there (the softmax is
  one-hot and the E2M1 operands flip the argmax).

- BF16 XPU tensors, `B=1`, MHA (`Hq == Hkv`), non-causal. Both fused variants accept rectangular prefill with positive
  independent `Sq` and `Skv` (K and V must share `Skv`).
  Non-64-aligned lengths are padded inside the quantizers and the remainder K
  panel is coordinate-masked in the kernel; no caller-side alignment.
- Both variants permit physically unequal Q and K/V lengths (`Sq != Skv`).
  Q and K/V have independent padded extents; output and LSE have `Sq` rows,
  and the Q256/Q512 cutoff uses `Sq`. Hybrid also accepts `valid_kv_len`
  in `[1, Skv]` to mask a logical K/V tail while computing every Q row.
  Equal padded Q/KV extents retain the fused Q/K quantizer; unequal padded
  extents use separate Q and K quantizer launches.
- Layout `HND` (`[B,H,S,D]`) or `NHD` (`[B,S,H,D]`); `stride(-1) == 1` plus
  8-byte-aligned row starts, so a sliced fused-QKV view is accepted without
  staging. Hybrid and pure use 64-bit element offsets for source reads; pure
  still requires the padded Q/KV per-head layout strides to fit 32-bit kernel
  indices.
- `return_lse=True` adds an FP32 `[B,H,S]` log2-domain
  `lse = log2(sum_j exp(scale·q_i·k_j))`, reconstructed from the same running
  max and denominator that normalize O. Pure's LSE carries only the E2M1
  P-quantization error (≤ ~0.1 log2 units, no Schraudolph offset); hybrid's
  carries the Schraudolph construction. In the long-KV BF16-score kernels the
  fixed-max pass rounds the dominant weights relative to a fixed basis instead
  of holding the largest at exactly 1: a row dominated by one key, or with
  constant scores, can be off by up to 0.41 log2 units. On a Wan 2.2
  self-attention call split into 8 ring shards and merged by LSE, the merged
  output is as close to FP32 attention over all keys as with the general
  steps (mean relative error within 1 % of theirs).
- Hybrid D=256 runs the full-head tile policy: two 128-wide QK d-tiles per
  256-row block (one row-complete softmax), two sequential PV tiles into one
  accumulator; the row tile halves from 512 because the doubled accumulator
  cannot fit the 512-dword GRF budget (512-row spills catastrophically).

## Quant / compute split

Every backend is really two steps: turn BF16/FP16 Q/K/V into quantized
operands, then run one attention launch over them. The per-variant functions
above keep doing both, so existing callers are unaffected; the split exposes
the seam for callers that want to reuse the operands.

```python
from deepklox import sageattn_quantize, sageattn_attention, sageattn_formats

operands = sageattn_quantize(q, k, v, fmt="mxfp4",
                             tensor_layout="HND", hmt=False)
out = sageattn_attention(operands)                    # no re-quantization
out, lse = sageattn_attention(operands, return_lse=True)
```

`sageattn_quantize` returns a `sageattn_quantized` holding the same six flat
`uint8` buffers the `*_quantize` calls return, plus the metadata those six
tensors cannot carry (`fmt`, layout, extents). It is cacheable and sendable to
another rank. `sageattn_attention` takes only that object and never sees BF16
Q/K/V, so
attention costs one launch regardless of how expensive quantization was.
`tensor_layout` on the second call sets the *output* layout, which is
independent of the layout the payloads were written in — a quantizer may write
HND even when it read NHD, because NHD K/V panels scatter cache lines.

### Formats

A format is the quadruple (QK payload, PV payload, QK scale scheme, PV scale
scheme), and each legal quadruple maps to exactly one engine — which is why
`sageattn_attention` takes no backend argument. The operands carry the choice.

| `fmt` | QK | PV | QK scale | PV scale | engine | splittable |
|---|---|---|---|---|---|---|
| `mxfp4_mxfp8` | E2M1 | E4M3 | MX group-32 | MX group-32 | V3 Hybrid | ✅ |
| `mxfp4` | E2M1 | E2M1 | MX group-32 | MX group-32 | V3 pure | ✅ |
| `mxfp8` | E4M3 | E4M3 | MX group-32 | MX group-32 | V2 MXFP8 | ✅ |
| `fp8_block64_fp8v` | E4M3 | E4M3 | per-64-token | per-channel | V2 FP8 | deprecated |
| `int8_mxfp8` | INT8 | E4M3 | per-64-token | MX group-32 | V1 | opt-in |

`sageattn_formats()` lists them; `sageattn_format_info(fmt)` returns the
contract (engine, payloads, scale schemes, alignment, head dims).

All three MX formats are splittable, and every format exposes the same six
independent payload/scale buffers, so operands can be cached, moved to another
rank, or produced by a matching quantize call there.

Both precisions expose **one** entry with the same shape of signature, so
`kind` means the same thing everywhere:

```python
sageattn_mxfp8_quantize(x, kind, nhd, batch, heads, seq_len, head_dim,
                        rotate, rot_signs, rot_mask, smooth_v, pad_to,
                        partner, partner_heads, partner_seq_len)
sageattn_mxfp4_quantize(x, kind, nhd, batch, heads, seq_len, head_dim,
                        transform, partner, partner_seq_len)
```

| `kind` | MXFP8 returns | MXFP4 returns |
| --- | --- | --- |
| `0` (Q) / `1` (K) | `{payload, scale, v_mean}` | `{q_payload, q_scale, k_payload, k_scale}` |
| `2` (V) | `{payload, scale, v_mean}` | `{payload, scale}` |
| `3` (Q+K fused) | `{q_payload, q_scale, k_payload, k_scale}` | — |

`v_mean` is empty for Q/K, and only V consumes `smooth_v`.

**Q and K travel together.** For MXFP4 they are *atomic*: `kind` 0 and 1 both
return all four Q/K buffers, and `kind=1` merely swaps which argument is Q,
because the fused entry has two Q/K paths (hmt and plain) that need both tensors
to reproduce byte-identical payloads. For MXFP8 they are separate (`kind` 0 and
1 are genuine single-operand calls), but `kind=3` fuses them into ONE launch
through the dispatcher's existing multi-job array.

`partner` / `partner_heads` / `partner_seq_len` carry the other operand of the
pair. Each job keeps its own head count and sequence length, so GQA and unequal
Sq/Skv both work without a second launch.

Q and K travel together through `sageattn_mx_qk_quantize`, which is shared by
every MX engine: Hybrid's Q/K are MXFP4, and pure's are the same bytes, so one
entry serves both and `head_map` selects a head subset for PHHYBRID.

**Hybrid's V is its own entry: `sageattn_mx_v_quantize(v, ..., pad_to=64)`.**
Do not build Hybrid's V with V2's `sageattn_mxfp8_quantize(kind=2)`. The two
produce the same *scale grid* — so mixing them looks plausible — but a different
intra-row operand order inside the first group-32 block, so the V2 payload is
**not** interchangeable with the buffer Hybrid's FMHA reads. Anything that caches
one and feeds it to the other returns garbage rather than failing. Pure's V is
different again: MXFP4 E2M1 prepacked in the PV BDPAS fragment order, from
`sageattn_mxfp4_quantize(kind=2)`.

`pad_to` is not cosmetic for Hybrid. Its block-2D V loads address 64-aligned
rows, so any `Skv` that is not a multiple of 64 must be padded and the whole
padded buffer written. `pad_to=64` is what the fused path does; passing
`pad_to=1` with a non-multiple-of-64 `Skv` produces operands the FMHA will read
past the end of.

The MXFP4 kernels live once, in `csrc/sageattn/sageattn_mx_quant.hpp`, which
both engines include, so the two previously duplicated copies can no longer
drift apart.

`transform` is `0` (none) or `1` (hmt). Both are reproduced faithfully because
the fused dispatch picks a *different* Q/K kernel for each and they do not emit
the same bytes — reproducing only one would silently change results for the
other setting. hmt only exists at `head_dim=128`; requesting it elsewhere raises
rather than silently quantizing without the transform.

V is deliberately **not** one parameterized path, because the two formats are
genuinely different buffers: pure stores V as prepacked E2M1 in the PV BDPAS
fragment order (`sageattn_mxfp4_quantize(kind=2)`), Hybrid as plain MXFP8 E4M3
(`sageattn_mx_v_quantize`). A layout flag would only ever have one caller.

Q and K may be **rotated** (`qk_rotation='rh128'`): a random ±1 sign flip
followed by a normalized Hadamard transform, fused into the same quantization
launch. This is not the same transform as V3's `hmt`, which is a pure FWHT with
no sign flips; the two are kept distinct so each engine's numerics are
unchanged.

The three `deprecated` formats still quantize inside their own entry point:
`sageattn_quantize(fmt=...)` raises `NotImplementedError` naming a format that
does work, and `sageattn_format_info()` reports `deprecated: True` for them.

### V2 MXFP8 differences

Splitting V2 exposes three contract differences the V3 formats do not have:

- **dtype is preserved.** fp16 in gives fp16 out; the V3 engines always emit
  BF16. `sageattn_attention` therefore allocates from the operands' recorded
  dtype, not a hardcoded BF16.
- **GQA is allowed.** `Hq` may be any multiple of `Hkv`, where V3 requires
  `Hq == Hkv`. The KV head count travels with the operands.
- **`smooth_v` defaults to True**, matching the fused MXFP8 numerics default,
  and the epilogue must apply the same correction. Both the flag and the
  `v_mean` buffer cross the split boundary.

`sageattn_quantize` also accepts `qk_rotation` (default `"auto"`), because the
V2 quantizer fuses the rh128 Hadamard transform into Q/K quantization.

### Relationship to the ring-attention API

`sageattn_attention` is the `*_prequant_accumulate` merge path with
`first=True`: the merge entry overwrites its accumulator instead of reading it,
and writes the final row into `out`, which for a single block is exactly a full
attention. Using one kernel entry for both keeps the two from drifting.
`..._prequant_accumulate` remains the entry for multi-block rings, where a
caller holds `acc`/`acc_lse` across blocks.

## Ring attention (prequantized operands, both variants)

`{sageattn_v3, sageattn_v3_hybrid}_quantize(q, k, v, tensor_layout=...)`
returns the six flat `uint8` MX buffers `(q_quant, q_scale, k_quant, k_scale,
v_quant, v_scale)` — self-contained device bytes, so the K/V four rotate
around a ring as MXFP4 cache (~4× smaller than BF16) instead of being
re-quantized per hop. `..._prequant_accumulate(q_quant, q_scale, kv_buffers,
acc, acc_lse, first=, out=)` attends one shard against prequantized Q and
folds the block into a caller-held FP32 running output + log2 LSE with the
online-softmax rescale (`first=True` initializes; passing a BF16 `out` on the
last block writes the merged row there directly). For the V3 pure variant with
`bf16_scores=True` and shards of at least 1024 keys the buffers are in the
transposed-QK format (see above): a ring built from shards of at least 1024 keys
uses that kernel for every block, shards below 1024 keys use the long-KV format,
and a ring must not mix classes between quantize and accumulate or between
deepklox builds. Merge weights use the same
denominator that normalized the block output, so weights and O stay a matched
pair; blocks merge in FP32 and round once at the end.
For either variant, pass `kv_seq_len=Skv` to its `*_prequant_accumulate`
when the K/V shard length differs from the Q/`acc` length; omitted means
`Skv=Sq` for backward compatibility. Each packed buffer is checked against
the corresponding padded length before launch. This also allows K/V from
another matching-variant quantize call with the same head count.

Both `*_prequant_accumulate` wrappers validate the operand contract before any
launch: the six buffers must be flat `uint8`, contiguous and on
`acc`'s device, `acc_lse` must be `[1,H,Sq]` float32, and `out` BF16 with
`acc`'s shape. Length consistency against `kv_seq_len` stays enforced by the
kernel entry, which is the single source of truth for the packed sizes.

## Pipeline (both variants)

1. **Quantize** — one pass per operand writes the packed MX payload plus the
   UE8M0 scale grid over the *padded* extent (the pad tail is written as the
   zero-row code+scale pair; no separate pad kernel). Pure's V is additionally
   prepacked in PV BDPAS fragment order so block-2D loads hand the B operand
   to the MMA without register reorders.
2. **FMHA** — 64-row K panels, one grid over all heads, online per-panel max
   with accumulator rescale, all-integer exp (Schraudolph) probability path.
   Hybrid: E2M1 QK + E4M3 PV BDPAS at `grf_size<512>`; Q scales stay in
   registers; K/V scale loads run one panel ahead with block-2D descriptors
   advanced in place; the output accumulator and denominator share one
   conditional rescale; panel/rescale factors `2^e` are built from exact
   exponent bits (range tests collapse to shifts and masks; the first panel
   falls out as `2^0` without a branch).
   Pure: M=256/16 subgroups through **Sq=351,168 inclusive**, and M=512/32
   subgroups above
   that cutoff, SIMD16, 512 GRF/thread, zero spill;
   E2M1 QK and PV BDPAS; the denominator is `bdpas.e2m1.e2m1.8.8` against a
   hoisted all-ones operand, accumulating the sum of the *dequantized packed*
   probabilities in persistent registers. Two template splits, both
   ISA-neutral for the aligned path: `AssumeAlignedK` compiles the remainder
   mask out for aligned **Skv**, and `CacheQScale` selects the cached Q-block-scale
   producer — but only for no-LSE calls (the cached build deterministically
   wedges the NHD+LSE epilogue schedule on Xe3P), so `return_lse` and ring
   calls run the classic path. The bridge emits eight pure FMHA kernels
   (2 × {NHD,HND} × {aligned,remainder}).
3. **Output** — NHD converts to BF16 inside the epilogue and stores directly
   to `[B,S,H,D]` (no staging buffer, no crop; bounded by the logical
   sequence extent even at unaligned S). HND keeps FP32 staging + a BF16 crop
   in both variants. Ring calls replace the per-block store with the merge
   pass described above.

## Hybrid & Pure HMT (Q/K Hadamard rotation)

The Python argument `hmt: bool = False` is an opt-in switch on standalone
`sageattn_v3_hybrid`, `sageattn_v3_hybrid_quantize`, `sageattn_v3`, and
`sageattn_v3_quantize`. In `sageattn_phhybrid`, `hmt: Optional[bool] = None`
defaults to `True` for `main_head_method` in `("fp8", "v3_pure")` and `False`
for `"v3_hybrid"`. Even when `hmt=True` is passed, HMT checks whether the
tensor's `head_dim` is supported (e.g. `D=128` for `v3_pure` and `v3_hybrid`)
and automatically disables HMT if `head_dim` is not supported.
Main-head HMT does not affect fallback heads. Phhybrid requires packed BF16
Q/K/V on the same XPU, B=1, D=128, 1 <= H <= 128, and positive Sq/Skv, in
HND `[1,H,Sq/Skv,128]` or NHD `[1,Sq/Skv,H,128]` layout. K and V must
have identical shapes. BF16 fallback supports rectangular `Sq != Skv`;
MXFP8 fallback requires self-attention (`Sq == Skv`). Phhybrid does **not**
inherit standalone V3's sliced-view support.
All Q/K shards in a prequantized ring must use the same HMT setting.
Sage builds with D128 support default to GEMM for eligible HMT calls. To use the
[Fast Walsh-Hadamard Transform](https://en.wikipedia.org/wiki/Fast_Walsh%E2%80%93Hadamard_transform)
(FWHT) instead, start the process with `DEEPKLOX_HMT_BACKEND=fwht`. This selects
**how** to rotate, not **whether** to rotate: use `hmt=True` on standalone
V3, `qk_rotation="rh128"` on V2 MXFP8, and the independent `hmt` (main heads)
and `fallback_qk_rotation` (MXFP8 fallback heads) controls on PhHybrid.

V2 MXFP8 with more than one batch keeps the single FWHT quantization launch,
even when GEMM is requested. For eligible single-batch, multi-head V2 MXFP8
NHD Q/K pairs,
the GEMM epilogue exchanges rotated values within each subgroup before
quantization. The scale format, rounding and output layout do not change.

For V3 MXFP4 unmapped Q/K pairs with more than one head each, the GEMM
epilogue rounds to BF16 and encodes MXFP4 in pairs when either padded
token length is at least 65536. For these pairs, dense NHD inputs use
token-major traversal; other input pitches use head-major traversal with
subgroup exchange before quantization. Pairs below the cutoff and mapped
heads keep the threshold encoder. This does not enable rotation when
`hmt=False`.

For example, to benchmark GEMM with rotation enabled:

```shell
python benchmarks/bench_sageattn_v3_hybrid_tops.py \
  --heads 8 --seq-length 8192 --head-dim 128 --hmt
```

- `False` (default): the upstream fused Q/K launch using the unrotated MXFP4 quantizer.
  Q and K share a launch but retain separate source lengths and outputs.
- `True`: rotate each full D=128 row of both Q and K by a normalized Sylvester
  Hadamard matrix, fused into their MXFP4 quantizers. In the FWHT implementation, four work-items own the
  four 32-element groups; five butterfly stages stay in registers and two
  exchange values across sub-group lanes. Normalization uses the exact FP32
  `1/sqrt(128)` literal `0x1.6a09e6p-4f`. Rotating both operands preserves
  their dot product before quantization: `(QH)(KH)^T = QK^T`.

The rotation spreads channel outliers before each group's E8M0 scale is
selected. Rotated groups use a composite-threshold encoder (one BF16 rounding
for the group maximum instead of one per element); groups outside its exact
domain fall back to the rotated-BF16 two-step encoder. Like `hmt=False`, Q and K
share one launch (Q groups first, then K, each with its own source length);
the cooperative launch masks padded lanes rather than returning before
sub-group collectives, and a row's four work-items never straddle Q and K.

**Scope and numerics:** HMT is supported only for hybrid D=128; with D=256,
`hmt=True` automatically falls back to `hmt=False`. HMT deliberately changes the MXFP4 bytes and is not bit-identical
to `hmt=False`; omitting the argument selects the baseline quantizer.
The HMT tests cover output change, FP32-reference accuracy on random and
outlier inputs, determinism, non-64-aligned lengths, and bitwise HND/NHD
agreement. Existing stress floors were recorded with HMT off and are not
an HMT accuracy claim.

## Per-head hybrid: optional MXFP8 fallback

`sageattn_phhybrid` keeps BF16 fallback by default. To use SageV2 MXFP8
only for the selected heads (K-amax by default; `outlier_mode="Q"` or
`"QK"` selects the alternative upstream selectors):

```python
from deepklox import sageattn_phhybrid

out = sageattn_phhybrid(
    q, k, v, tensor_layout="HND", outlier_heads=2,
    main_head_method="v3_hybrid", hmt=False, outlier_mode="K",
    fallback_backend="mxfp8",
    fallback_qk_rotation="rh128", fallback_rotation_seed=42,
    fallback_smooth_v=True,
)
```

Fallback Q/K HMT (`rh128`, or `none`) and V-mean smoothing are independent
of `hmt`, which controls **ordinary FP8/V3 heads only**. Omitting `hmt`
retains the upstream defaults described above. Head selection,
ordinary-head computation and output head order are unchanged. Only selected
heads are read through an internal device head map, quantized into compact
MXFP8 buffers and evaluated by the existing V2 kernel. Output and V-mean
correction write directly to the original heads: no BF16 Q/K/V gather or
output scatter is needed. The mapped route uses V2's generic Q/K and V
quantizers to handle arbitrary head indices; ordinary unmapped V2 calls
retain their optimized quantizer dispatch and public API.

Requires Intel GPU D-Series, packed BF16 HND/NHD Q/K/V with identical shape (`Sq == Skv`),
B=1, D=128, non-causal MHA and `0 <= outlier_heads < H`.
MXFP8 rectangular input is explicitly rejected, not routed to BF16.
Non-aligned S is accepted like ordinary V2. Other unsupported configurations
raise rather than silently switching backend. Zero selected heads skip fallback.

**Q/K scale storage:** ordinary V2 MXFP8 and mapped fallback pad only internal
Q/K scales to satisfy load alignment; Q/K/V and the logical sequence length
are unchanged. There is no implicit BF16 fallback. This storage fix does not
eliminate MXFP8 quantization error or establish model quality; validate target
shapes and models.

Enable the V2 dependency as well as phhybrid (keep the needed V3 variant):

```shell
DEEPKLOX_ENABLED_KERNELS=sageattn DEEPKLOX_SAGEATTN_PHYBRID=1 \
DEEPKLOX_SAGEATTN_V2=1 DEEPKLOX_SAGEATTN_V2_BACKENDS=mxfp8 \
DEEPKLOX_SAGEATTN_V2_HEAD_DIMS=128 DEEPKLOX_SAGEATTN_DTYPES=bf16 \
uv pip install --no-build-isolation -e . -v
```

Run inside the configured GPU development container, after checking device
availability and explicitly selecting an idle GPU:

```shell
python benchmarks/bench_sageattn_phhybrid.py --heads 16 --seq-length 8192 \
  --outlier-heads 2 --outlier-indices 1 9 --tensor-layout NHD \
  --main-head-method v3_hybrid --compare-fallbacks \
  --fallback-qk-rotation rh128 --fallback-rotation-seed 42 \
  --fallback-smooth-v --outlier-amplitude 2 --seed 42 \
  --warmup-iterations 10 --iterations 30 --repeats 3 --check-accuracy \
  --reference-rows 128 --reference-chunk 32
```

`--json-output <path>` persists every timing sample, randomized repeat order
and accuracy metrics. Timings are synchronized wall-clock **Python API**
latencies including partition, head-map preparation, quantization, smoothing,
attention and mapped output correction, with warm caches; the oracle is outside
timing. The reported median is the median of repeat medians, with their
min/max. `BF16/MXFP8 > 1` means
MXFP8 is faster for that case, not a model-level speedup. Defaults retain the
original single-backend BF16 command; `--fallback-backend mxfp8` selects one
route. `--hmt` remains separate from `--fallback-qk-rotation`.
`--compare-hmt` can be combined with `--compare-fallbacks`; ordinary heads
are compared between fallback routes at the **same** main-head HMT setting.
Use `--no-hmt` for an explicit unrotated main path.
`--outlier-mode K|Q|QK` selects the partition criterion; synthetic amplitude
scaling follows that selector. BF16 rectangular runs use
`--seq-length Sq --kv-seq-length Skv` without MXFP8 or `--compare-fallbacks`.
`--breakdown` is BF16-only; MXFP8 comparisons use complete API timings.

Accuracy uses independent CPU FP32 attention, one head and bounded query
chunks at a time, attending all keys. For long sequences the default 128
evenly spaced query rows are a **sample**, not a full-output accuracy check;
set `--reference-rows Sq` for all rows. It reports selected, ordinary and all
head relative L2/cosine separately, checks all outputs finite, and checks
ordinary heads bitwise unchanged between fallback routes. Unset dynamic
head-selection overrides for this fixed-K benchmark. Synthetic Gaussian
inputs with explicit selector-amplitude scaling are not model-quality evidence:
MXFP8 remains lossy and neither BF16-equivalent accuracy nor faster execution
is guaranteed. Block fallback, Omni integration and model-quality evaluation
are outside this change.

### Phhybrid FP8 HMT

For `sageattn_phhybrid(..., main_head_method="fp8", hmt=True)`, a full-row
normalized FP32 FWHT is fused into FP8 Q/K quantization: one launch per
operand, with no additional launches or intermediate tensors for HMT.
The HMT path uses vec32 / WG256 / GRF512 / SG32 throughout the transform
and FP8 conversion, rather than switching back to the existing HMT-off vec8
conversion. V, the BF16 outlier path, and the head partition are unchanged.
The explicit `hmt=False` path is unchanged; independently tuning pure
quantization to vec32 is outside this change's scope.

At D=128, Q/K dequantization scales receive a conservative 16× margin, with
the inverse adjustment applied inside the quantization kernel. This bounds
normalized FWHT peak growth without another calibration pass. Calibration
uses the original K; the default `outlier_mode="K"` also selects heads
before rotation. Q exceeding the original K calibration range is **not**
guaranteed safe by this margin. FP8 scaling
supports `fp8_scale_mode="per_head"` (default) or `"per_tensor"`.
The MX quantization oracle and numerical contract above are unchanged and
are not an FP8 accuracy guarantee.

Compare HMT off/on explicitly, first with a small accuracy check and then at
the H40/S75600 baseline shape (both B1/D128, packed HND):

```shell
python benchmarks/bench_sageattn_phhybrid.py \
  --heads 4 --seq-length 512 --head-dim 128 --tensor-layout HND \
  --main-head-method fp8 --fp8-scale-mode per_head --compare-hmt \
  --seed 2026 --check-accuracy --channel-outlier-gain 6

python benchmarks/bench_sageattn_phhybrid.py \
  --heads 40 --seq-length 75600 --head-dim 128 --tensor-layout HND \
  --main-head-method fp8 --fp8-scale-mode per_head --compare-hmt \
  --seed 2026 --channel-outlier-gain 1
```

Optionally replace `--tensor-layout HND` with `--tensor-layout NHD`, or
`--fp8-scale-mode per_head` with `--fp8-scale-mode per_tensor`. Unset the
scale-mode environment override to compare the requested CLI choices.
The benchmark accepts `--use-hmt` (alias `--hmt`) and `--compare-hmt` for
all three `--main-head-method` choices: `fp8`, `v3_pure`, and `v3_hybrid`.
`--compare-hmt` includes the unchanged `hmt=False` baseline; use `--use-hmt`
for an HMT-only run, `--no-hmt` for baseline only, or omit both to retain
the method-dependent upstream default. For example:

```shell
python benchmarks/bench_sageattn_phhybrid.py \
  --heads 4 --seq-length 512 --head-dim 128 --tensor-layout HND \
  --main-head-method v3_pure --use-hmt --check-accuracy
```

Replace `v3_pure` with `fp8` or `v3_hybrid` to select the other methods.
Add `--reference-rows 512` for a full reference on these small examples;
the default checks 128 sampled rows.

Python phhybrid regressions:

```shell
python -m pytest tests/test_sageattn_phhybrid.py -q
```

## Numerics

Not bitwise-equal to each other or to an FP32-softmax baseline (different PV
format and denominator semantics); each variant is layout-consistent: an NHD
call is bitwise identical to the HND call. Measured vs the FP32 reference on
BF16 inputs:

| | hybrid | pure |
| --- | --- | --- |
| S256 gate shape | cosine 0.9999 (dequantized-input basis) | 0.962 |
| long shape | S76800/H40 within gate | S76800/H1 0.956–0.964 band (gated ≥ 0.95) |

The validated envelope is uniform + Gaussian-amplitude-1 inputs plus the
gated shapes; on high-amplitude Gaussian inputs both variants degrade toward
the quantization floor (pure: cos ~0.961 / rel ~0.2 at S960/H1 scale ≥ 2 —
this is inherent to E2M1-P quantization at that amplitude). Pure's exact-denominator check is
the constant-V cancellation test (uniform rows reproduce V bitwise to ≤ 0.004
relative; `lse = log2(S)` exactly on uniform logits).

## Tests

```shell
python -m pytest tests/test_sageattn_v3_hybrid.py -q      # + DEEPKLOX_RUN_SAGE_V3_HYBRID_LONG=1
python -m pytest tests/test_sageattn_v3_hybrid_hmt.py -q  # hybrid D=128 HMT switch and accuracy
python -m pytest tests/test_sageattn_v3.py -q             # + DEEPKLOX_RUN_SAGE_V3_LONG=1
DEEPKLOX_RUN_SAGE_V3_BSA_SHAPES=1 \
  python -m pytest tests/test_sageattn_v3.py -q -k bsa_rectangular_shapes
DEEPKLOX_RUN_SAGE_V3{,_HYBRID}_STRESS=1 DEEPKLOX_SAGE_V3{,_HYBRID}_RECORD=1 \
  python -m pytest tests/test_sageattn_v3{,_hybrid}.py -q -k stress -s
```

Short tiers: aligned + non-aligned small shapes, both layouts, sliced-view and
stride-rejection paths, multi-panel K loops (320/640/1280 — the payload-advance
stride tripwire), pure adds the constant-V exact-cancellation probe and the
full LSE contract (exact `log2 S`, per-row/random bounds, layout parity,
`return_lse` invariance). Long tiers add peak-shape checks (hybrid: H40 at
S75600/76800; pure: S1024 amplitude-16 finiteness, S76800/H1 accuracy). The
stress tiers' recorded floors are **regression guards, not accuracy claims** —
re-record with the env above and paste over `_STRESS_BASELINE`.

Pure quantization regressions also cover the S128 quantize-only path and
byte-exact payload/scale checks for zero and +/-one inputs in both HND and
NHD layouts.

## Prerequisites / known issues

- The pinned sycl-tla submodule under `third-party/` (path in `.gitmodules`) must provide
  `cutlass/gemm/collective/xe_mma_blockscaled_scale_traits.hpp`
  (`MXFP_SCALE_LOAD_2D`/`ScaleCopyTraits`/`make_scaled_*`),
  `cute/atom/copy_traits_xe_2d.hpp` (counting-tensor `prepare_payloads`,
  multi-payload `copy`/`prefetch`), `cute/algorithm/subgroup_algorithms.hpp`,
  `cute/arch/reorder_xe35.hpp`, and the `cute/util/compat/launch_policy.hpp`
  private-tag launch-range init (oneAPI 2026.3+ removed the `nd_range`
  default constructor). The Intel GPU D-Series guard is the global `-DSYCL_INTEL_TARGET=35`
  (v0.9.3-cri switched it from `SYCL_TARGET_INTEL_GPU_CRI`; since the same
  bump, no-accumulate MMAs select `mma.without_acc()` — the
  `cute::gemm<true>` form and `explode_mma`'s bool parameter are gone, the
  marker rides the `MMA_Traits` pack as `bool_constant<true>`).
- Advancing prepared payloads across K panels must use the **coordinate form**
  `payload += make_coord(n, _0{})` (both variants). The `operator+=(int)`
  overload compiles but steps the wrong units — silent: single-panel shapes
  stay exact and only long sequences diverge.
- The fused PV block-2D descriptors must be sized to the padded panel extent,
  not the logical `seq_len` — the pure variant's historical
  "arbitrary-S is corrupt" bug was exactly this (upper 32 head_dim lanes of
  the last partial panel mis-addressed; denominator stayed clean because it
  is `ones × P`, which is why the symptom looked like a rescale bug).
- Host compilation needs C++20 (torch 2.15 headers);
  `torch.utils.cpp_extension` appends `-std=c++20` itself, so these
  extensions deliberately do not set one.
- The pure path keeps the `sage_v3_online_p*` namespaces and
  `PureXeFMHAFwdKernel`/`PureFwdEpilogue` class names so hybrid and pure
  coexist in one `_C*.so` without ODR collisions. The pure bridge TU defines
  only `PREFILL` and `CUTLASS_TEST_FOR_CRI` around its includes (undefined
  again after — a global `-D` would leak into every other TU).

## Known limitations

- B=1, MHA, non-causal only; quantization runs as separate device kernels (no
  overlap/fusion).
- D=128 for pure (256 for hybrid); pure is fixed at D=128 end to end.
- LSE inherits each variant's quantized-softmax denominator (consistent with
  the O the kernel produced, not a full-precision logsumexp).
- Ring results merge in FP32 and round once — slightly *more* accurate than
  the per-hop BF16 path, not bitwise-equal to it.
- Folded passes: a head the pre-pass sends to pass 2 quantizes Q twice
  (folded, then plain), so inputs with wide score distributions run slightly
  slower than the unfolded kernel would; a head it misses is computed by both
  passes.


### Hybrid rectangular example

For B1/H40/D128 with Sq=29,696 and Skv=30,080:

```bash
ZE_FLAT_DEVICE_HIERARCHY=FLAT ONEAPI_DEVICE_SELECTOR=level_zero:gpu \
ZE_AFFINITY_MASK=3 python benchmarks/bench_sageattn_v3_hybrid_tops.py \
  --heads 40 --seq-length 29696 --kv-seq-length 30080 --head-dim 128 \
  --warmup-iterations 5 --iterations 20
```

TOPS use `4 * B * H * Sq * Skv * D` FLOPs. Rectangular shapes are record-only
unless an explicit `--gate-topss` is supplied. The hybrid regression tests cover
this length pair and its reverse with sampled FP32 reference rows, plus small
rectangular HND/NHD, D128/D256, key-padding masks, and prequantized ring merges.

This example, and the S=75,600 equal-length regression check, both pass their
gates; the reported times and throughputs are recorded by the benchmark run
and depend on the device and its clock state.
