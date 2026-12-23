# V4E Pure-BF16 Sparse MLA Kernels (Intel GPU D-Series (formerly Crescent Island) / Xe3P)

Developer architecture and execution-flow guide for the V4E pure-BF16 SYCL /
CuTe warp-specialized sparse MLA kernels in this directory:

- **`bf16_dsplit`** — D-split FP8-SLM persistent kernel (`bf16_dsplit/`, selected on high-systolic-headroom Xe3P devices)
- **`bf16_hsplit`** — H-split BF16-SLM persistent kernel (`bf16_hsplit/`, default persistent schedule for other Xe3P devices and for narrow/wide-D/BF16 regimes)
- **`bf16_splitk`** — Cross-XeCore 2-kernel Split-K (`splitk/`, tiny-batch prefill & decode on all Xe3P devices)

All three kernels serve `flash_mla_with_kvcache(..., is_fp8_kvcache=True, is_prefill=True|False)`
and `flash_mla_sparse_fwd(...)` for:
- DeepSeek V4.1 MXFP8 (`528 B/token` = `512` E4M3 + `16` UE8M0 scales, optional
  second V4.1 MXFP8 `528 B` or V4.1 MXFP4 `272 B` `extra_k_cache`)
- `V32_NO_ROPE_RAW` unscaled FP8 (`512 B/token`, unit scale `1.0`, no scale load)
- DeepSeek V3.2 `fp8_ds_mla` (`656 B/token` = `512` E4M3 + `16 B` 4×FP32 scales + `128 B` BF16 RoPE, `d_qk=576, d_v=512`, via `bf16_hsplit` & Split-K2)
- Flat BF16 (`bf16_512` `1024 B/token` for all supported `h_q`, and `bf16_576` `1152 B/token` for `h_q ∈ {16, 32}`, `d_v=512`, via `bf16_hsplit` & Split-K2; `bf16_576` with `h_q >= 64` falls back to `sparse_mla_prefill_v4`)

across arbitrary power-of-2 `page_block_size <= 65,536` (`kMaxPageShift = 16`,
including flat `page_block_size == 1`), `h_q ∈ {16, 32}` (via narrow
`bf16_hsplit` + `bf16_splitk` K2) and `h_q = 64 * 2^k <= 2048` (e.g. `64`,
`128`, `256`), `h_kv = 1`, `d_qk ∈ {512, 576}`, and `d_v = 512`. All kernels keep `q` in exact
**BF16** (`dpas.8x8.bf.bf` QK, pure-FP32 tile/intra-core accumulators and
softmax reductions; Split-K stores BF16 `o_part` partials to match `main`'s
Split-KV `o_accum` contract) and compile inside the existing `sparse_attn` CMake family
with zero `CMakeLists.txt` / IGC `VISAOptions` overrides and `0` GRF spills
across all **93** kernel instantiations, coexisting cleanly with
`sparse_mla_prefill_v4.{h,hpp,cpp}` and the generic fused / SplitKV fallbacks
(used when `DEEPKLOX_SPARSE_PREFILL_V4=0` / `DEEPKLOX_SPARSE_DECODE_V4=0` or
for layouts outside the gate).

---

## 1. Entry Dispatch & Preconditions

Both `flash_mla_sparse_attn_prefill_interface` and `flash_mla_sparse_attn_decode_interface`
in [`csrc/sparse_mla_fwd.cpp`](../../sparse_mla_fwd.cpp) check `is_xe3p_arch(q.device().index())`
first, validate inputs, and follow
`is_v4_enabled -> (is_v4e_supported else is_v4_supported) -> global fallback`,
dispatching V4E through [`flash_mla_v4e_dispatch.hpp`](flash_mla_v4e_dispatch.hpp):

```text
flash_mla_sparse_attn_{prefill,decode}_interface (Xe3P-only)
  │  Host preconditions (flash_mla_v4e_dispatch.hpp):
  │    - V4.1 MXFP8 (528 B/row, opt MXFP8 or MXFP4 272 B extra_kv),
  │      V32_NO_ROPE_RAW (512 B/row), V3.2 fp8_ds_mla (656 B/row), or
  │      flat BF16 d_qk == 512 (1024 B/row) or d_qk == 576 with h_q in {16, 32} (1152 B/row)
  │    - power-of-2 page_block_size <= 65536 (incl. flat 1), 16 B aligned base & page stride
  │    - h_q in {16, 32} (non-MXFP4-extra; decode h_q=16 requires rows * tiles > cores) or
  │      h_q = 64 * 2^k (64 <= h_q <= 2048), h_kv == 1, d_v == 512
  │    - sm_scale >= 1e-6f && isfinite(sm_scale * log2(e))   [v4e_sm_scale_valid]
  │    - topk + extra_topk <= 2^17 (131,072 slots/token)     [v4e_key_slots_valid]
  │    - contiguous BF16 q/out (64 B aligned), no explicit num_splits
  │    - enabled by DEEPKLOX_SPARSE_PREFILL_V4 != 0 (prefill) or
  │      DEEPKLOX_SPARSE_DECODE_V4 != 0 (decode); when DEEPKLOX_SPARSE_PREFILL_V4_SPLITK=0,
  │      small grids with long key lists fall back to generic fused kernels
  ▼
mla_v4e::sparse_mla_v4e_launch()
  ├── row_bytes == 1152 (bf16_576, h_q in {16, 32})                       ──► launch_flash_mla_bf16_hsplit_576 (+ Split-K K2 when split_wgs > 1)
  ├── row_bytes == 656  (fp8_ds_mla V3.2)                                 ──► launch_flash_mla_bf16_hsplit_v32 (+ Split-K K2 when split_wgs > 1)
  ├── h_q in {16, 32} (d_qk == 512)                                       ──► launch_flash_mla_bf16_hsplit_narrow (+ Split-K K2 when split_wgs > 1)
  ├── plan_flash_mla_splitk(...) returns split_wgs > 1:
  │    ├── cores/4 < units <= cores/2 or units * tiles <= cores           ──► launch_flash_mla_bf16_hsplit_narrow (16-SG Split-K + K2)
  │    └── otherwise (tiny batch, units <= cores/4)                       ──► launch_flash_mla_bf16_splitk (32-SG Split-K1 + K2)
  ├── else if high-systolic-headroom device && row_bytes != 1024          ──► launch_flash_mla_bf16_dsplit
  │     └── (extra_kv_mxfp4 && IntraCore32 delegates to bf16_hsplit)
  └── else [other Xe3P devices, or bf16_512]                              ──► launch_flash_mla_bf16_hsplit
```

Any call outside the V4E gate falls through to `sparse_mla_prefill_v4` (when V4
is enabled and supported, e.g., `bf16_576` with `h_q >= 64` or odd multiples of
64 heads), and then to the generic fused & SplitKV kernels (also used when
`DEEPKLOX_SPARSE_PREFILL_V4=0` / `DEEPKLOX_SPARSE_DECODE_V4=0`). All dispatch
decisions use host-known dimensions and cached device properties only (no
host-device sync, 100% XPUGraph compatible).

---

## 2. Selecting Between `bf16_dsplit` and `bf16_hsplit`

Both `bf16_dsplit` and `bf16_hsplit` are Xe3P-only kernels that execute correctly
on every Xe3P device. The device capability check in [`csrc/utils.h`](../../utils.h)
selects between the two persistent schedules based on the
trade-off between SLM footprint/traffic and per-consumer dequantization work:

- **`bf16_dsplit` (packed FP8/MXFP4 SLM, per-consumer dequantization):**
  Keeps each 32-key KV tile packed in SLM as raw MXFP8 + scales (`16.5 KiB/slot`)
  instead of expanded BF16 (`32.25 KiB/slot`), halving the KV SLM footprint
  (`96 KiB` per 16-SG half) and reducing per-tile SLM traffic. QK and PV each
  dequantize their own FP8 slice in registers via `cute::XE_BDPAS_TT`.
- **`bf16_hsplit` (single-pass LD dequantization into a BF16 SLM ring):**
  Dequantizes each KV tile once in the 4 LD sub-groups (`cute::XE_BDPAS_TT`) into
  a BF16 SLM ring (`32.25 KiB/slot`, 4-slot ring in `WholeTok` / 3-slot ring per
  half in `IntraCore32`). QK and PV read BF16 directly without repeating
  dequantization, and softmax is spread across the PV sub-groups so LD stays
  dedicated to gather and single-pass dequantization.

---

## 3. Side-by-Side Comparison of the Three BF16 Kernels

| Property | `bf16_dsplit` | `bf16_hsplit` | `bf16_splitk` (`K1` + `K2`) |
| :--- | :--- | :--- | :--- |
| **Target regime** | Persistent prefill & MTP (`d_qk=512` FP8/MXFP4, `h_q >= 64`) on high-systolic-headroom Xe3P devices | Persistent prefill & MTP on other Xe3P devices, plus narrow/`576`/BF16 regimes on all Xe3P | Tiny-batch prefill & decode (`s_q <= cores / 2`, `split_wgs >= 2`) on all Xe3P |
| **Launch geometry** | `WholeTok`: `min(2*cores, total_units)` × 16 SG (2 WGs/core)<br>`IntraCore32`: `min(cores, total_units)` × 32 SG (1 WG/core) | `WholeTok`: `min(2*cores, total_units)` × 16 SG (2 WGs/core)<br>`IntraCore32`: `min(cores, total_units)` × 32 SG (1 WG/core) | `K1`: `total_units * split_wgs` × 32 SG × 512 GRF (1 WG/core)<br>`K2`: `total_units * h_blocks * (16 / ChunksPerSg)` × 16 SG × 128 GRF |
| **Role split (per 16-SG half)** | `4` LD+SMX / `4` D-split QK / `8` PV | `4` LD (dequant-once) / `4` H-split QK / `8` PV+SMX | `K1`: `4` LD+SMX / `4` H-split QK / `8` PV<br>`K2`: `16` homogeneous reduction SGs |
| **SLM KV ring** | 2 slots × `16.5 KiB` FP8+scale (or `8.5 KiB` raw MXFP4+scale in `WholeTok`, `96 KiB/half`, `192 KiB` total in `IntraCore32`) | `WholeTok`: 4 slots × `32.25 KiB` BF16 (`185.1 KiB/WG`)<br>`IntraCore32`: 3 slots/half (`277.6 KiB/WG`) | `K1`: 2 slots × `32 KiB` BF16 (`96 KiB/half`, `192 KiB` total) |
| **MXFP8/4→BF16 dequant** | In-register `cute::XE_BDPAS_TT` (`hf8` / `e2m1`) in QK (K) and PV (V) | Single-pass `cute::XE_BDPAS_TT` in LD → BF16 SLM | Single-pass `cute::XE_BDPAS_TT` in LD+SMX → BF16 SLM (`0` inline `asm` in `splitk/`) |
| **QK partitioning** | **D-split**: each QK SG owns `128` of `D=512` across all `64` heads → 1-slot FP32 `S_partial` reduced by LD+SMX | **H-split**: each QK SG owns `16` of `H=64` across full `D=512` → full `S` + row max | **H-split**: each QK SG owns `16` of `H=64` across full `D=512` → full `S` |
| **Global workspace** | None | None | Per-call `torch::empty` (`65 KiB/slot` BF16 `o_part` + `256 B/slot` FP32 metadata), never cached across calls |
| **KV / O cache policy** | KV: L1C/L2C (`.ca.ca.uc`)<br>O: `.uc.uc.uc` | KV: hardware default (L1C/L2C); streaming single-token `raw512` decode (`>= 2×` LLC, low reuse) uses compile-time L1C/L2UC (`.ca.uc.uc`)<br>O: `.uc.wb.uc` | `K1` KV: L1C/L2C (`.ca.ca.uc`)<br>`K2` O: `.uc.wb.uc` |
| **Instantiations (93 total)** | **6**: `WideKv(2) × IntraCore32(2)` FP8 + `WideKv(2) × WholeTok` raw MXFP4 | **16** wide (`d=512, H=64`) + **40** narrow/Split-K (`d=512, H∈{16,32}` incl. `BypassL2` `raw512` decode + `H=64` Split-K) + **8** `bf16_576` (`H∈{16,32}`) + **14** `fp8_v32_576` | **6** `K1` (`WideKv(2) × Mode(3)`) + **3** `K2` (`ChunksPerSg ∈ {2,4,8}`, shared by `H ∈ {16,32,64}`) |

`attn_sink` is handled at runtime in all three kernels (`bf16_dsplit`,
`bf16_hsplit`, and `SplitK2`), avoiding any `WithSink` instantiation doubling.

---

## 4. Per-Kernel Architecture & Execution Flow

### 4.1 `bf16_dsplit` (D-Split FP8-SLM Persistent Kernel)

**Files:** [`bf16_dsplit/slm.hpp`](bf16_dsplit/slm.hpp),
[`bf16_dsplit/kv_repack.hpp`](bf16_dsplit/kv_repack.hpp),
[`bf16_dsplit/roles.hpp`](bf16_dsplit/roles.hpp),
[`bf16_dsplit/kernel.hpp`](bf16_dsplit/kernel.hpp),
[`flash_mla_bf16_dsplit.cpp`](flash_mla_bf16_dsplit.cpp).

#### Scheduling (`WholeTok` vs `IntraCore32`)
- `plan_dsplit_schedule` chooses `WholeTok` (`16` SGs, `2` WGs/XeCore, `96 KiB`
  SLM/WG) when tokens pair cleanly across `2 * cores` persistent work-groups.
- When `DEEPKLOX_SPARSE_PREFILL_V4_TEAMS` is enabled (default), `total_blocks > 1`,
  and `ceil(s_q / cores)` is odd, `plan_dsplit_schedule` compares the solo-WG tail
  penalty of `WholeTok` against `IntraCore32` (`32` SGs, `1` WG/XeCore = two
  independent `16`-SG halves in `192 KiB` SLM). In `IntraCore32`, each half
  processes whole tokens in pairs, then both halves split the final odd token's
  `total_blocks` (`[0, mid)` and `[mid, total_blocks)`) and merge in SLM.
- **EU role rotation:** in `WholeTok`, `sr0 & 4` flips `sg_id 8..11 ↔ 12..15` on
  the second WG per XeCore (`IntraCore32` flips Half 1 deterministically) so every
  EU mixes `2 PV + 1 LD+SMX + 1 QK` threads rather than stacking two identical
  roles on the same EU pipes.

#### SLM Layout (`96 KiB` per 16-SG half)

```text
0 .. 32,767       kv_fp8   [2 slots × 16 chunks × 32 keys × 32 B FP8]   (32 KiB)
32,768 .. 33,791  ksc      [2 slots × 16 chunks × 32 B UE8M0 scales]    ( 1 KiB)
33,792 .. 33,919  mask     [2 slots × 4 LD SGs invalid-row bitmasks]    (128 B)
33,920 .. 67,711  s_part   [4 head_blocks × 4 d_ids × 2,112 B] 1-slot   (33.0 KiB)
67,712 .. 76,415  p_tile   [2 slots × 4 head_blocks × 1,088 B BF16]     ( 8.5 KiB)
76,416 .. 76,927  f_scale  [2 slots × 64 heads FP32 rescale factors]    (512 B)
76,928 .. 77,183  n_norm   [64 heads FP32 1/l_sum]                      (256 B)
77,184 .. 77,311  fflag    [2 slots × 4 head_blocks rescale-active bit] (128 B)
77,312 .. 94,207  epi_priv [8 PV SGs × 2,112 B BF16 16×64 transpose]    (16.5 KiB, >= 64 KiB)
94,208 .. 97,279  prologue_hdr + seg_tab (up to 95 segs in IntraCore32 / 127 in WholeTok)
97,280 .. 98,303  psum / pmref / pmax / n_split (4 × 256 B, IntraCore32 merge stats)
```

In `IntraCore32` merge mode, `PoSplitF32` (`64 KiB/half` = `8 PV × 2 hb × 2 chunks × 2 KiB`
FP32) overlays `[0 .. 65,535]` after the tile loop finishes, strictly disjoint
from `epi_priv` (`>= 77,312`) and merge stats (`>= 97,280`).

#### Data & Named-Barrier Flow (per 16-SG half, 14 barriers/half: `1..14` Half 0, `17..30` Half 1)

```text
  [4 LD+SMX SGs: sg 8..11]           [4 D-split QK SGs: sg 12..15]          [8 PV SGs: sg 0..7]
  (owns 8 of 32 keys &               (owns 128 of D=512 across              (owns 64 of Dv=512
   16 of 64 heads for SMX)            all 64 heads; Q resident)              across all 64 heads)
           │                                      │                                   │
   1. Gather 8 MXFP8 rows + scales                │                                   │
      from kv/extra_kv (.ca.ca.uc)                │                                   │
      Repack FP8 + scales -> SLM[slot]            │                                   │
      lsc_fence.slm                               │                                   │
      ── B1/B2 (KV_READY_QK) ────────────────────►│                                   │
      ── B9/B10 (KV_READY_PV) ────────────────────┼──────────────────────────────────►│
                                          2. Wait B1/B2 (KV_READY_QK)         3. Wait B9/B10 (KV_READY_PV)
                                             Load 4 FP8 chunks + scales          Load 2 FP8 V chunks + scales
                                             Dequant K via XE_BDPAS_TT           ── B5/B6 (SLOT_FREE_PV) ─► LD
                                             4× BF16 Q·K via XE_DPAS_TT          Dequant V via XE_BDPAS_TT
                                             Wait B12 (S_FREE)                   Wait B3/B4 (PF_READY)
                                             Store FP32 S_partial[hb,d_id]       Load P, F, FFlag
                                             lsc_fence.slm                       Rescale O (if FFlag != 0)
      ◄── B11 (S_READY, 1-slot) ───────────  Signal B11                          Accumulate P·V (FP32)
   4. Wait B11 (S_READY)                                                         ── B7/B8 (PF_FREE) ──────► LD
      Sum 4 d_id FP32 partials
      ── B12 (S_FREE) ───────────────────────────► (QK starts next tile)
      Wait B7/B8 (PF_FREE, t >= 2)
      Online softmax (dynamic smx_tau_for_tiles)
      Write P, F, FFlag -> SLM[slot]
      ── B3/B4 (PF_READY) ───────────────────────────────────────────────────────────►│
      Wait B5/B6 (SLOT_FREE_PV) & overlap next KV gather
           │                                      │                                   │
   5. Token epilogue:                             │                           6. Wait B13 (N_READY)
      Apply runtime attn_sink via                 │                              WholeTok: scale O by n_norm,
      compute_merge_inv_den -> n_norm             │                              pack FP32→BF16 via epi_priv,
      ── B13 (N_READY) ───────────────────────────┼─────────────────────────────► 2D store out (.uc.uc.uc),
      Write lse / max_logits                      │                              ── B14 (SEG_DONE) ───────► LD
                                                  │
   7. IntraCore32 odd-tail merge (all 32 SGs, 2 passes: hb=0..1 then hb=2..3):
      PV stages FP32 O/half into PoSplitF32 [0..65535]; LD+SMX writes (pmref, psum, pmax);
      group_barrier -> all 32 SGs combine (m_ref_log2, l_sum, max) + runtime attn_sink ->
      single FP32→BF16 pack + 2D store out; B16 (MERGE_PASS0) before Pass 1 reuses [0..65535].
```

---

### 4.2 `bf16_hsplit` (H-Split BF16-SLM Persistent Kernel)

**Files:** [`bf16_hsplit/slm.hpp`](bf16_hsplit/slm.hpp),
[`bf16_hsplit/roles.hpp`](bf16_hsplit/roles.hpp),
[`bf16_hsplit/kernel.hpp`](bf16_hsplit/kernel.hpp),
[`flash_mla_bf16_hsplit.cpp`](flash_mla_bf16_hsplit.cpp),
[`flash_mla_bf16_hsplit_narrow.cpp`](flash_mla_bf16_hsplit_narrow.cpp),
[`flash_mla_bf16_hsplit_576.cpp`](flash_mla_bf16_hsplit_576.cpp),
[`flash_mla_bf16_hsplit_v32.cpp`](flash_mla_bf16_hsplit_v32.cpp).

#### Scheduling & SLM Ring
- Uses the same `16-SG WholeTok` (2 WGs/core) and `32-SG IntraCore32` (1 WG/core)
  model, with a deterministic role flip (`flip = IntraCore32 ? half_id : (wg >= cores)`)
  requiring neither `sr0` nor a prologue work-group barrier.
- **SLM budget (`HSplitLayout<IntraCore32>`):**
  - `WholeTok` (`4`-slot ring): `4 × (32.25 KiB KV + 14 KiB P/S) = 185.1 KiB`
    per WG, using `14` named barriers.
  - `IntraCore32` (`3`-slot ring per half): `2 × 3 × (32.25 + 14 KiB) = 277.6 KiB`
    per WG, using `2 × 11 + 1 = 23` named barriers. On the final split token,
    Half 1 overlays the `128 KiB` FP32 O merge buffer + `1 KiB` reduction
    metadata onto its finished `142 KiB` SLM region (`kMergeBar` synchronizes
    all 32 SGs).
- `launch_flash_mla_bf16_hsplit` enables `IntraCore32` when `per_core = ceil(s_q / cores)`
  is odd, `tiles >= 4`, `DEEPKLOX_SPARSE_PREFILL_V4_TEAMS` is on, and the
  eliminated solo-WG tail beats the 3-slot per-tile cost + SLM merge cost.

#### Data & Named-Barrier Flow (per 16-SG half)

Unlike `bf16_dsplit`, **`bf16_hsplit` separates LD from SMX**: LD only gathers and
dequantizes KV once into BF16 SLM, QK owns `16` heads across full `D=512` (H-split)
and computes tile row maxima, and **all 8 PV SGs co-execute split softmax + PV**:

```text
  [4 LD SGs: rs 8..11]                 [4 H-split QK SGs: rs 12..15]        [8 PV+SMX SGs: rs 0..7]
  (owns 8 of 32 keys;                  (owns 16 of 64 heads ×               (each owns 64 of Dv=512;
   bdpas-dequant ONCE to BF16)          full D=512 Q resident in GRFs)       co-executes split softmax)
           │                                      │                                   │
   1. Gather 8 MXFP8 rows + scales                │                                   │
      (hardware-default cache hint)               │                                   │
      Transpose scales, run native                │                                   │
      XE_BDPAS_TT once -> BF16 SLM                │                                   │
      Write per-key bias (0 / -inf)               │                                   │
      lsc_fence.slm                               │                                   │
      ── kKReady[slot] (4→4) ────────────────────►│                                   │
                                          2. Wait kKReady[slot]                       │
                                             Load BF16 K + bias from SLM              │
                                             Chunked BF16 XE_DPAS_TT (D=512)          │
                                             Binary-tree row max, update ref          │
                                             Store S, rescale factors, moved          │
                                             flag -> P/S slot; lsc_fence.slm          │
                                             ── kPReady[slot] (4→8) ─────────────────►│
                                                                              3. Wait kPReady[slot]
                                                                                 Each PV SG computes 1/8 of
                                                                                 exp2(S - ref) → P in SLM
                                                                                 ── kPShared[slot&1] (8↔8) ─
                                                                                 Load full P + BF16 V from
                                                                                 SLM[slot] (zero V bdpas!)
                                                                                 ── kKDone[slot] (8→4) ──► LD
                                                                                 Rescale O (if moved),
                                                                                 accumulate BF16 P·V (FP32)
                                                                              4. Epilogue:
                                                                                 Final row sum + runtime
                                                                                 attn_sink via
                                                                                 compute_merge_inv_den;
                                                                                 direct 2D BF16 O store
                                                                                 (.uc.wb.uc) + lse / max_logits
                                                                              5. IntraCore32 tail token:
                                                                                 Half 1 writes FP32 O + meta
                                                                                 into Half 1 SLM overlay ->
                                                                                 kMergeBar (32↔32) -> Half 0
                                                                                 blends in FP32 and writes out
```

---

### 4.3 `bf16_splitk` (Cross-XeCore 2-Kernel Split-K for Tiny `s_q`)

**Files:** [`splitk/bf16_kv_ring.hpp`](splitk/bf16_kv_ring.hpp),
[`splitk/kernel.hpp`](splitk/kernel.hpp),
[`flash_mla_bf16_splitk.cpp`](flash_mla_bf16_splitk.cpp).

When `total_units` is small (decode `b = 1..16` or tiny-batch prefill), persistent 1-token-per-WG
execution leaves XeCores idle. `plan_flash_mla_splitk()` chooses `split_wgs > 1`
strictly from host-known parameters (disabled when `DEEPKLOX_SPARSE_PREFILL_V4_SPLITK=0`):
- **H-split Split-K mode** (`heads_per_unit < 64` or `use_hsplit_splitk` — `bf16_576`, `fp8_v32_576`, `cores/4 < units <= cores/2`, or `units * total_blocks <= cores`): searches `s ∈ [2, min(total_blocks, 32)]` minimizing wave-rounded tile + reduction cost across `2/3/4` WGs/core (`H=64/32/16`).
- **32-SG `Split-K1` mode** (`heads_per_unit == 64`, `total_units <= cores / 2`, `total_blocks >= 4`): picks `s = min(cores / total_units, total_blocks / 2, 32)` and enables Split-K when `ceil(total_blocks / (2 * s)) + 4 < ceil(total_blocks / 2)`.
- Allocates a single per-call `torch::empty` workspace (`o_part` + `lse_part` +
  `sum_part` + optional `max_part`); both kernels submit sequentially on the
  caller's in-order SYCL queue with zero host sync and zero persistent device state.

#### Stage 1 — `FlashMlaSplitK1Kernel<WideKv, Mode>` (`s_q * split_wgs` WGs × 32 SGs × 512 GRF)

Each WG owns one `(tok, swg)` split and runs two 16-SG halves in `192 KiB` SLM
(`96 KiB/half`, `1` WG/XeCore), partitioning `total_blocks` evenly across all
`2 * split_wgs` halves:

```text
  [Half 0: sg 0..15, tiles [t0..t1)]          [Half 1: sg 16..31, tiles [t1..t2)]
  (96 KiB SLM: 2 × 32 KiB BF16 KV ring)       (96 KiB SLM, flipped LD/QK roles)
    • 4 LD+SMX SGs: gather MXFP8/MXFP4/BF16 KV (.ca.ca.uc),
      dequant ONCE via native cute::XE_BDPAS_TT -> BF16 SLM ring (0 inline asm in splitk/),
      run online softmax -> P/F/FFlag
    • 4 H-split QK SGs: hold 16 heads × 512 D BF16 Q resident, BF16 XE_DPAS_TT -> S
    • 8 PV SGs: read BF16 V + P from SLM, accumulate FP32 O (no attn_sink yet)
                         │                                       │
                         ▼                                       ▼
          2-Pass Pure-FP32 Cross-Half SLM 2→1 Merge (all 32 SGs, Pass 0: hb=0..1, Pass 1: hb=2..3)
            • PV stages FP32 O/half into PoSplitF32 [0..65535]; LD+SMX writes (pmref, psum, pmax)
            • BarSplitKMerge (bar 30) -> all 32 SGs merge Half 0 + Half 1 in FP32
            • Store BF16 o_part[tok, swg] (65 KiB/slot odd-KiB stride -> avoids L2 set aliasing)
              and FP32 (lse_part, sum_part, max_part) [256 B/slot each] to L2-hot workspace
            • BarMergePass0Done (bar 16) between Pass 0 and Pass 1
```

#### Stage 2 — `FlashMlaSplitK2Kernel<ChunksPerSg ∈ {2, 4, 8}>` (`16` SGs × `128` GRF)

- Grid: `total_units * h_blocks * (16 / ChunksPerSg)` WGs (`ChunksPerSg = 2` for
  `total_units * h_blocks <= 16`, `4` for `<= 32`, `8` for `> 32`), each WG
  owning `(unit, hb, db)` across all `split_wgs <= 32` L2-resident partials.
- Flow:
  1. Coalesced 64 B loads of `(lse_part, sum_part, optional max_part)` across splits
     (lanes `0..15` cover splits `0..15` and `16..31` in two registers).
  2. Subgroup reduction computes global `(m_ref_log2, l_sum, max_val)` in FP32 and
     applies runtime `attn_sink` via overflow-safe `common::compute_merge_inv_den`,
     producing normalized per-split weights `w0`, `w1`.
  3. Unrolled 64 B vector loads of BF16 `o_part` widen to FP32, accumulate
     `O_final = sum_s w_s * o_part[s]` in FP32, convert FP32→BF16, and store to
     `out` with fixed `.uc.wb.uc`
     (plus `lse` / `max_logits` from the first `db` WG).

---

## 5. Shared Infrastructure, Numerics & Safety Invariants

- **Module layering:**
  - [`cute_ext/`](cute_ext/) — Reusable Xe3P CuTe extensions (`barrier_xe.hpp`, `pipeline_xe.hpp`, `copy_xe_2d_ext.hpp`, `copy_xe_block.hpp`, `xe_reg_util.hpp`); `XE_SLM_STORE_SCATTERED<32, 0>` delegates to native `cute::XE_1D_STSM`.
  - [`common/`](common/) — Shared geometry/args (`types.hpp`, `slm.hpp`, `launch.hpp`), CuTe MMA/store atoms (`xe3p_atoms.hpp`), pure-SYCL `make_fp8_selectors` and overflow-safe `compute_merge_inv_den` (`utils.hpp`), shared persistent/Split-K collectives (`collective_roles.hpp`), and the 3 fused vISA helpers (`detail/xe3p_visa_kernels.hpp`: `gmem_load_kv8_and_scales`, `gmem_load_kv8_fence_and_signal_kv`, `smx_tile_compute`).
- **Numerics (`OP-7` & `CONTRIBUTING.md`):**
  - Exact BF16 QK compute; all QK/PV accumulators, softmax statistics, and cross-half SLM merges stay in **FP32**; Split-K `o_part` uses explicit FP32→BF16 storage (matching `main`'s Split-KV `o_accum` contract) while `lse`/`sum_part`/`max_logits` and K2 reduction stay in **FP32**.
  - `(m_ref_log2, l_sum)` are stored separately across merges so `ln(N)` mass is preserved even when common logits exceed `1e8`.
  - `compute_merge_inv_den` shifts by `max(m_ref_log2, sink_log2)` before `exp2` so dominant sinks (`sink_gap > 80`) never overflow `exp2`.
  - Dynamic softmax headroom (`common::smx_tau_for_tiles`, `8.0f + max(keys_log2 - 10, 0)`) keeps deferred-rescale weights `P <= 1` and FP32 `P V` accumulation within range for long key lists.
- **64-bit stride safety (`SO-1`..`SO-4`):**
  - All tensor strides are `int64_t` from PyTorch through `FlashMlaPersistentParams` and `ProblemArgs` to device code.
  - `page_offsets_fit_u32()` checks exact maximum byte offset (including the `+512 B` scale tail) without overflow; caches exceeding `4 GiB` automatically dispatch `WideKv=true` with 64-bit address arithmetic.
- **Runtime configuration (`docs/configuration.md`):**
  - `DEEPKLOX_SPARSE_PREFILL_V4=0`: disable V4E and V4 kernels in prefill (also disables `DEEPKLOX_SPARSE_DECODE_V4`; falls back to generic fused prefill).
  - `DEEPKLOX_SPARSE_DECODE_V4=0`: disable V4E and V4 kernels in decode (falls back to generic fused / SplitKV decode).
  - `DEEPKLOX_SPARSE_PREFILL_V4_TEAMS=0`: disable 32-SG `IntraCore32` two-team scheduling in V4E (`bf16_dsplit`, `bf16_hsplit`) and V4 (`sparse_mla_prefill_v4.hpp`).
  - `DEEPKLOX_SPARSE_PREFILL_V4_SPLITK=0`: disable Split-K partitioning in V4E and V4 (forces unsplit execution and falls back to generic fused kernels on small grids with long key lists).
  - `DEEPKLOX_SPARSE_PREFILL_V4_SPLITS`: overrides the Split-K partition count in the retained `sparse_mla_prefill_v4.hpp` fallback when `DEEPKLOX_SPARSE_PREFILL_V4_SPLITK` is on.
